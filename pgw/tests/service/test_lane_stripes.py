"""Striping of the TCP+TLS trip lane (``rust/pgw-lane/src/stripe.rs``; opt-in on both ends): one lane session's
message bodies over several TLS connections at once.

Covers, with the native listener and the native client channel: striped calls and multi calls are byte-identical
to the unstriped ones for odd sizes, one part, many parts, with every wait mode and with zero-copy replies; small
bodies stay on one connection; a listener without striping (or a client that does not ask) keeps one connection;
the further connections authenticate (a wrong join secret, a missing or different client certificate and a
second use of an index are refused); a dropped connection fails the trip and closes the whole session (no reply
is returned); the service's ticket offers ``stripes`` only when ``PGW_SERVICE_LANE_STRIPES`` is set and the lane
client asks only then; the settings' environment values.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import secrets
import socket
import ssl
import struct
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from pgw.service.lane import lane_native_available

from .conftest import running_app
from .test_lane_tls import _ca, _der, _leaf, _open, _pem, _settings

fast = pytest.importorskip("pgw_fast")
pytestmark = pytest.mark.skipif(
    not lane_native_available() or not hasattr(fast.LaneService, "stripes")
    or not hasattr(fast.TripChannel, "stripes"),
    reason="pgw_fast without lane striping (rebuild it: python rust/tools/build_fast.py)")

#: (n, m) of the test linears: a 7B gate_up, a 7B down, a wide reply, a tiny one, odd sizes
WIDTHS = [(3584, 37888), (18944, 3584), (64, 59136), (896, 64), (333, 1001), (17, 5)]
REQ = struct.Struct("<4sHH16sIHHIIQ")
REP = struct.Struct("<4sHH16sIIII")
HAS_THREADS = hasattr(fast.LaneService, "stripe_threads")


@pytest.fixture(autouse=True, params=["one-thread", "client-threads", "service-threads", "both-threads"])
def part_threads(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Every test of this file runs with the session's parts handled by one thread on each end (the default) and
    with a thread per further connection on the client (``PGW_LANE_STRIPE_THREADS``), on the service
    (``PGW_SERVICE_LANE_STRIPE_THREADS``) and on both: the same bytes on the wire and the same failure rules, so
    either end interoperates with either kind of peer (the hand-written TLS clients below are one-thread peers)."""
    mode = str(request.param)
    if mode != "one-thread" and not HAS_THREADS:
        pytest.skip("pgw_fast without stripe threads")
    for var, on in (("PGW_LANE_STRIPE_THREADS", mode in ("client-threads", "both-threads")),
                    ("PGW_SERVICE_LANE_STRIPE_THREADS", mode in ("service-threads", "both-threads"))):
        if on:
            monkeypatch.setenv(var, "1")
        else:
            monkeypatch.delenv(var, raising=False)
    return mode


@pytest.fixture(scope="module")
def pki(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    d = tmp_path_factory.mktemp("lane-stripe-pki")
    ca, clients = _ca("svc-ca"), _ca("client-ca")
    server_pem, server_key = _leaf(ca, "127.0.0.1", server=True)
    out: dict[str, Any] = {"ca_pem": _pem(ca[0]), "client_ca_pem": _pem(clients[0]), "server_pem": server_pem,
                           "server_key": server_key, "a": _leaf(clients, "gw-a", server=False),
                           "b": _leaf(clients, "gw-b", server=False)}
    for name in ("ca_pem", "client_ca_pem", "server_pem", "server_key"):
        (d / name).write_bytes(out[name])
        out[name + "_file"] = d / name
    for who in ("a", "b"):
        (d / f"{who}.pem").write_bytes(out[who][0])
        (d / f"{who}.key").write_bytes(out[who][1])
        out[who + "_files"] = (str(d / f"{who}.pem"), str(d / f"{who}.key"))
    return out


def _reply(linear: int, rows: int, body: bytes) -> bytes:
    m = WIDTHS[linear][1]
    seed = hashlib.sha256(bytes([linear, rows]) + body).digest()
    out = bytearray()
    i = 0
    while len(out) < rows * m * 4:
        out += hashlib.sha256(seed + i.to_bytes(4, "little")).digest()
        i += 1
    return bytes(out[: rows * m * 4])


def _execute(_model: int, linear: int, _ring: int, rows: int, body: bytes, _tenant: str, _left: float) -> bytes:
    return _reply(linear, rows, bytes(body))


def _service(pki: dict[str, Any], **kw: Any) -> Any:
    kw.setdefault("executor", _execute)
    svc = fast.LaneService("", max_rows=8, tls_addr="127.0.0.1:0", tls_cert_pem=pki["server_pem"],
                           tls_key_pem=pki["server_key"], **kw)
    svc.set_model(0, [(n, m, f"k{i}") for i, (n, m) in enumerate(WIDTHS)], [("K32A12C27", 4)])
    return svc


def _channel(svc: Any, pki: dict[str, Any], *, stripes: int = 0, threshold: int = 0, port: int | None = None,
             client: tuple[bytes, bytes] | None = None, cert_der: bytes | None = None, spin_us: int = 50) -> Any:
    ticket = secrets.token_bytes(32)
    svc.add_ticket(ticket, "t", 0, 60.0, cert_der)
    cert, key = client if client is not None else (None, None)
    return fast.TripChannel.connect_service_tls("127.0.0.1", int(port or svc.port), "127.0.0.1", pki["ca_pem"], ticket,
                                                10.0, 8, spin_us, cert, key, stripes=stripes,
                                                stripe_threshold=threshold)


def _wait(cond: Any, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return bool(cond())


CALLS = [(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (0, 4), (1, 8), (2, 8), (3, 3), (4, 7), (5, 8), (0, 2)]


@pytest.mark.parametrize(("stripes", "threshold", "read_spin_us", "spin_auto_us"), [
    (4, 0, 0, 0), (2, 0, 2000, 4000), (3, 4096, 0, 400), (8, 64, 1000, 0), (4, 1 << 30, 0, 0)])
def test_striped_calls_are_byte_identical(pki: dict[str, Any], stripes: int, threshold: int, read_spin_us: int,
                                          spin_auto_us: int, part_threads: str) -> None:
    """Requests and replies of 20 bytes to 1.9 MB over 2 to 8 connections, back to back, in every wait mode: the
    executor sees the request's bytes and the client the reply's, exactly as on one connection. A threshold
    above every body (the last case) keeps every body on the first connection of a striped session."""
    kw: dict[str, Any] = {"read_spin_us": read_spin_us} if read_spin_us else {}
    svc = _service(pki, stripes=8, **kw)
    try:
        ch = _channel(svc, pki, stripes=stripes, threshold=threshold)
        try:
            assert ch.stripes == stripes and svc.connections() == stripes
            if HAS_THREADS:  # a thread per further connection exactly on the ends that asked for it
                assert ch.stripe_threads == (stripes - 1 if part_threads in ("client-threads", "both-threads") else 0)
                assert svc.stripe_threads == (part_threads in ("service-threads", "both-threads"))
            thr = ch.stripe_threshold
            assert thr == (threshold or fast.LaneService.stripe_default_threshold())
            if spin_auto_us:
                ch.set_spin_auto(spin_auto_us)
            up = down = 0
            for k, (li, rows) in enumerate(CALLS * 3):
                n, m = WIDTHS[li]
                body = secrets.token_bytes(rows * n * 4)
                out = bytearray(b"\xa5" * (rows * m * 4))
                st, _cu = ch.trip(0, li, rows, secrets.token_bytes(16), 0, body, out, 10.0)
                assert st == 0, k
                assert bytes(out) == _reply(li, rows, body), k
                up += len(body) >= thr
                down += len(out) >= thr
            stats = ch.stats()
            assert stats["trips"] == len(CALLS) * 3
            # a body goes over several connections exactly when it reaches the threshold
            assert (stats["striped_up"], stats["striped_down"]) == (up, down)
            assert (up > 0) == (threshold < 1 << 30)
        finally:
            ch.close()
        assert ch.stripes == 0 and ch.closed
        assert _wait(lambda: svc.connections() == 0)  # every connection of the session ended with it
        d = svc.drain_stats()
        assert sum(c for _t, status, _b, _s, c in d["requests"] if status == "ok") == len(CALLS) * 3
    finally:
        svc.stop(2.0)


def test_striped_multi_calls_and_zero_copy_replies(pki: dict[str, Any]) -> None:
    """A lane-format-2 multi call in a striped session (the item table and the items' bodies cut as one body)
    answers with the items' replies in order; zero-copy replies (encrypted from the device's buffer, sent after
    the device is released) arrive whole over the connections."""
    svc = _service(pki, stripes=4, max_items=64)
    try:
        ch = _channel(svc, pki, stripes=4, threshold=1024)
        try:
            for linears, rows in [([0, 1, 4], [1, 2, 3]), ([5, 5, 3], [1, 1, 1]), ([2, 0, 1, 4, 5], [2, 1, 1, 5, 8])]:
                bodies = [secrets.token_bytes(r * WIDTHS[li][0] * 4) for li, r in zip(linears, rows, strict=True)]
                # same-linear neighbours run as one executor call: the reply is the per-row concatenation
                want = b"".join(_reply(li, r, b) for li, r, b in zip(linears, rows, bodies, strict=True))
                out = bytearray(len(want))
                st, _cu = ch.trip_multi(0, linears, rows, secrets.token_bytes(16), 0, bodies, out, 10.0)
                assert st == 0
                if len(set(linears)) == len(linears):
                    assert bytes(out) == want
                else:  # [5, 5, 3]: the two one-row items of linear 5 are one two-row call
                    assert bytes(out) == _reply(5, 2, bodies[0] + bodies[1]) + _reply(3, 1, bodies[2])
            assert ch.stats()["striped_up"] >= 2
        finally:
            ch.close()
    finally:
        svc.stop(2.0)
    svc = _service(pki, stripes=4, executor=None, zero_copy=True, bench_stub_us=[5] * len(WIDTHS))
    try:
        ch = _channel(svc, pki, stripes=4, spin_us=0)
        try:
            for li, rows in CALLS:
                n, m = WIDTHS[li]
                out = bytearray(b"\xff" * (rows * m * 4))
                st, cu = ch.trip(0, li, rows, secrets.token_bytes(16), 0, secrets.token_bytes(rows * n * 4), out, 10.0)
                assert st == 0 and cu >= 1
                assert bytes(out) == bytes(rows * m * 4)  # the stand-in device answers zeros from its buffer
            assert ch.stats()["striped_down"] > 0
        finally:
            ch.close()
    finally:
        svc.stop(2.0)


def test_striping_is_negotiated(pki: dict[str, Any]) -> None:
    """A listener without striping answers the request with a non-closing refusal and the session stays on one
    connection; a client that does not ask is served as before by a listener that offers it; the listener grants
    at most its own maximum."""
    for srv, cli, want in [(0, 4, 1), (4, 0, 1), (2, 8, 2), (8, 3, 3), (1, 4, 1)]:
        svc = _service(pki, stripes=srv)
        try:
            assert svc.stripes == (srv if srv >= 2 else 0)
            ch = _channel(svc, pki, stripes=cli)
            try:
                assert ch.stripes == want and svc.connections() == want
                body = secrets.token_bytes(WIDTHS[0][0] * 4)
                out = bytearray(WIDTHS[0][1] * 4)
                assert ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, out, 10.0)[0] == 0
                assert bytes(out) == _reply(0, 1, body)
                assert (ch.stats()["striped_down"] > 0) == (want > 1)
            finally:
                ch.close()
        finally:
            svc.stop(2.0)
    with pytest.raises(ValueError, match="stripes"):
        _service(pki, stripes=9)
    # a Unix-socket listener never offers it
    assert not hasattr(fast.TripChannel.connect_service_uds, "stripes")


# ---- the further connections authenticate --------------------------------------------------------------
def _raw(port: int, pki: dict[str, Any], cert: tuple[str, str] | None = None) -> ssl.SSLSocket:
    ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cadata=pki["ca_pem"].decode())
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_alpn_protocols(["pgw-lane/1"])
    if cert is not None:
        ctx.load_cert_chain(*cert)
    s = ctx.wrap_socket(socket.create_connection(("127.0.0.1", port), timeout=5), server_hostname="127.0.0.1")
    s.settimeout(5)
    return s


def _frame(kind: int, linear: int = 0, deadline: int = 0, body: bytes = b"") -> bytes:
    return REQ.pack(b"PGWL", 1, kind, bytes(16), linear, 0, 0, deadline, len(body), 0) + body


def _read(s: ssl.SSLSocket, n: int) -> bytes:
    out = b""
    while len(out) < n:
        try:
            got = s.recv(n - len(out))
        except (ssl.SSLError, OSError):
            break
        if not got:
            break
        out += got
    return out


def _status(s: ssl.SSLSocket) -> tuple[int, int]:
    raw = _read(s, REP.size)
    assert len(raw) == REP.size and raw[:4] == b"PGWR"
    _magic, _version, status, _id, _q, _c, _r, body_len = REP.unpack(raw)
    return int(status), int(body_len)


def _session(svc: Any, pki: dict[str, Any], want: int, cert: tuple[str, str] | None = None,
             cert_der: bytes | None = None) -> tuple[ssl.SSLSocket, bytes, int]:
    """Open a session by hand and ask for ``want`` connections: the primary, the join secret, the grant."""
    ticket = secrets.token_bytes(32)
    svc.add_ticket(ticket, "t", 0, 60.0, cert_der)
    s = _raw(svc.port, pki, cert)
    s.sendall(_frame(1, body=ticket))
    assert _status(s) == (0, 0)
    s.sendall(_frame(5, linear=want))
    assert _status(s) == (0, 40)
    body = _read(s, 40)
    granted, reserved, threshold = struct.unpack("<HHI", body[32:])
    assert reserved == 0 and threshold == fast.LaneService.stripe_default_threshold()
    return s, body[:32], granted


def test_joining_connections_must_authenticate(pki: dict[str, Any]) -> None:
    svc = fast.LaneService("", max_rows=8, executor=_execute, tls_addr="127.0.0.1:0",
                           tls_cert_pem=pki["server_pem"], tls_key_pem=pki["server_key"],
                           tls_client_ca_pem=pki["client_ca_pem"], stripes=4, open_timeout_s=3.0)
    svc.set_model(0, [(n, m, f"k{i}") for i, (n, m) in enumerate(WIDTHS)], [("K32A12C27", 4)])
    try:
        # a session whose primary presented certificate a (the ticket is bound to it)
        prim, secret, granted = _session(svc, pki, 3, pki["a_files"], _der(pki["a"][0]))
        assert granted == 3
        for cert, sec, index, why in [
                (pki["a_files"], secrets.token_bytes(32), 1, "a wrong secret"),
                (None, secret, 1, "no client certificate"),
                (pki["b_files"], secret, 1, "another client certificate"),
                (pki["a_files"], secret, 3, "an index beyond the grant")]:
            j = _raw(svc.port, pki, cert)
            j.sendall(_frame(6, linear=index, body=sec))
            assert _status(j) == (19, 0), why  # unauthenticated, fatal
            assert _read(j, 1) == b"", why  # and closed
            j.close()
        # a stripe frame as a connection's first frame (no session yet) is refused like any call before open
        j = _raw(svc.port, pki, pki["a_files"])
        j.sendall(_frame(5, linear=2))
        assert _status(j) == (22, 0)
        j.close()
        # the right secret and certificate join; the same index a second time ends the session
        j1 = _raw(svc.port, pki, pki["a_files"])
        j1.sendall(_frame(6, linear=1, body=secret))
        assert _status(j1) == (0, 0)
        dup = _raw(svc.port, pki, pki["a_files"])
        dup.sendall(_frame(6, linear=1, body=secret))
        assert _status(dup) == (0, 0)  # accepted as a connection, refused by the session:
        assert _read(prim, 1) == b"" and _read(j1, 1) == b"" and _read(dup, 1) == b""  # everything closes
        for s in (prim, j1, dup):
            s.close()
        assert _wait(lambda: svc.connections() == 0)
        # a session whose further connections never come is closed after the open timeout; its secret is dead
        prim, secret, granted = _session(svc, pki, 2)
        assert granted == 2
        t0 = time.monotonic()
        assert _read(prim, 1) == b"" and 1.0 < time.monotonic() - t0 < 10.0
        j = _raw(svc.port, pki)
        j.sendall(_frame(6, linear=1, body=secret))
        assert _status(j) == (19, 0)
        j.close()
        prim.close()
        # the native client with the bound certificate: every connection presents it
        ch = _channel(svc, pki, stripes=4, client=pki["a"], cert_der=_der(pki["a"][0]))
        try:
            assert ch.stripes == 4
            body = secrets.token_bytes(WIDTHS[1][0] * 4)
            out = bytearray(WIDTHS[1][1] * 4)
            assert ch.trip(0, 1, 1, secrets.token_bytes(16), 0, body, out, 10.0)[0] == 0
            assert bytes(out) == _reply(1, 1, body) and ch.stats()["striped_up"] == 1
        finally:
            ch.close()
    finally:
        svc.stop(2.0)


PART = struct.Struct("<4sBBHII16s")


def _part(rid: bytes, total: int, count: int, index: int, size: int) -> bytes:
    return PART.pack(b"PGWP", index, count, 0, total, size, rid)


def _two_connections(svc: Any, pki: dict[str, Any]) -> tuple[ssl.SSLSocket, ssl.SSLSocket]:
    prim, secret, granted = _session(svc, pki, 2)
    assert granted == 2
    j = _raw(svc.port, pki)
    j.sendall(_frame(6, linear=1, body=secret))
    assert _status(j) == (0, 0)
    return prim, j


def test_wire_format_of_striped_frames(pki: dict[str, Any]) -> None:
    """The frames of a striped session written and read by hand (``rust/pgw-lane/src/stripe.rs``): the request
    header and part 0 on the first connection, part 1 on the second, each part behind its 32-byte header; the
    reply likewise, a body below the threshold as one part on the first connection. A part header that does not
    belong to the frame (another request id, a wrong part length, a count beyond the session's connections)
    closes the whole session without a reply."""
    svc = _service(pki, stripes=2)
    try:
        prim, j = _two_connections(svc, pki)
        # linear 1: a 75776-byte request (two parts of 37888), a 14336-byte reply (below the threshold: one part)
        body, rid = secrets.token_bytes(75776), secrets.token_bytes(16)
        prim.sendall(REQ.pack(b"PGWL", 1, 2, rid, 1, 1, 0, 0, len(body), 0) + _part(rid, len(body), 2, 0, 37888)
                     + body[:37888])
        j.sendall(_part(rid, len(body), 2, 1, 37888) + body[37888:])
        assert _status(prim) == (0, 14336)
        assert _read(prim, 32) == _part(rid, 14336, 1, 0, 14336)
        assert _read(prim, 14336) == _reply(1, 1, body)
        # linear 0: a 14336-byte request (one part), a 151552-byte reply (two parts of 75776)
        body, rid = secrets.token_bytes(14336), secrets.token_bytes(16)
        prim.sendall(REQ.pack(b"PGWL", 1, 2, rid, 0, 1, 0, 0, len(body), 0) + _part(rid, len(body), 1, 0, 14336) + body)
        assert _status(prim) == (0, 151552)
        assert _read(prim, 32) == _part(rid, 151552, 2, 0, 75776)
        first = _read(prim, 75776)
        assert _read(j, 32) == _part(rid, 151552, 2, 1, 75776)
        assert first + _read(j, 75776) == _reply(0, 1, body)
        # an odd length: linear 4 (n = 333: 1332 bytes, m = 1001: 4004 bytes), sent in two parts although it is
        # below the threshold (the receiver takes any count up to its connections with the right sizes)
        body, rid = secrets.token_bytes(1332 * 3), secrets.token_bytes(16)  # 3 rows: 3996 bytes -> parts of 1998
        prim.sendall(REQ.pack(b"PGWL", 1, 2, rid, 4, 3, 0, 0, len(body), 0) + _part(rid, len(body), 2, 0, 1998)
                     + body[:1998])
        j.sendall(_part(rid, len(body), 2, 1, 1998) + body[1998:])
        assert _status(prim) == (0, 3 * 4004)
        assert _read(prim, 32) == _part(rid, 3 * 4004, 1, 0, 3 * 4004)
        assert _read(prim, 3 * 4004) == _reply(4, 3, body)
        for s_ in (prim, j):
            s_.close()
        assert _wait(lambda: svc.connections() == 0)
        # parts that do not belong to the frame
        body, rid, other = secrets.token_bytes(75776), secrets.token_bytes(16), secrets.token_bytes(16)
        hdr = REQ.pack(b"PGWL", 1, 2, rid, 1, 1, 0, 0, len(body), 0)
        for why, p0, p1 in [
                ("another request id on the second connection", _part(rid, len(body), 2, 0, 37888),
                 _part(other, len(body), 2, 1, 37888)),
                ("another total length", _part(rid, len(body), 2, 0, 37888), _part(rid, len(body) - 2, 2, 1, 37887)),
                ("a wrong part length", _part(rid, len(body), 2, 0, 37000), _part(rid, len(body), 2, 1, 38776)),
                ("more parts than connections", _part(rid, len(body), 3, 0, 25259), _part(rid, len(body), 3, 1, 25259)),
                ("the second connection claims part 0", _part(rid, len(body), 2, 0, 37888),
                 _part(rid, len(body), 2, 0, 37888))]:
            prim, j = _two_connections(svc, pki)
            prim.sendall(hdr + p0 + body[:37888])
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, ssl.SSLError):
                j.sendall(p1 + body[37888:])  # a bad part 0 may already have closed the session
            assert _read(prim, 1) == b"" and _read(j, 1) == b"", why  # no reply: both connections closed
            for s_ in (prim, j):
                s_.close()
            assert _wait(lambda: svc.connections() == 0), why
        assert not any(status == "ok" and c > 3 for _t, status, _b, _s, c in svc.drain_stats()["requests"])
    finally:
        svc.stop(2.0)


# ---- a dropped connection ------------------------------------------------------------------------------
class _Relay:
    """A TCP relay in front of the listener that can cut one of the connections it carries."""

    def __init__(self, port: int) -> None:
        self.target = port
        self.lsock = socket.socket()
        self.lsock.bind(("127.0.0.1", 0))
        self.lsock.listen(16)
        self.port = self.lsock.getsockname()[1]
        self.pairs: list[tuple[socket.socket, socket.socket]] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                a, _ = self.lsock.accept()
            except OSError:
                return
            b = socket.create_connection(("127.0.0.1", self.target))
            self.pairs.append((a, b))
            for src, dst in ((a, b), (b, a)):
                threading.Thread(target=self._pump, args=(src, dst), daemon=True).start()

    @staticmethod
    def _pump(src: socket.socket, dst: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := src.recv(1 << 16):
                dst.sendall(data)
        for s in (src, dst):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def cut(self, index: int) -> None:
        for s in self.pairs[index]:
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.lsock.close()
        for i in range(len(self.pairs)):
            self.cut(i)


@pytest.mark.parametrize("victim", [0, 2, 3])
def test_a_dropped_connection_fails_the_trip_and_closes_the_session(pki: dict[str, Any], victim: int) -> None:
    """Cut the primary or one further connection of a striped session: the next trip raises (as a dropped
    single connection does), the channel is closed as a whole and is not usable again, even for a body that
    would have needed only the surviving connections, and the service drops every connection of the session."""
    svc = _service(pki, stripes=4)
    relay = _Relay(int(svc.port))
    try:
        ch = _channel(svc, pki, stripes=4, port=relay.port)
        try:
            assert ch.stripes == 4 and len(relay.pairs) == 4

            def trip(li: int, rows: int = 1) -> tuple[int, bytes, bytes]:
                n, m = WIDTHS[li]
                body = secrets.token_bytes(rows * n * 4)
                out = bytearray(b"\x5a" * (rows * m * 4))
                st, _cu = ch.trip(0, li, rows, secrets.token_bytes(16), 0, body, out, 5.0)
                return st, bytes(out), _reply(li, rows, body)

            for li in (0, 1, 5):
                st, got, want = trip(li)
                assert st == 0 and got == want
            relay.cut(victim)
            time.sleep(0.2)
            with pytest.raises(OSError):
                trip(0, 4)  # 600 KB down: every connection is needed
            assert ch.closed and ch.stripes == 0
            with pytest.raises(OSError):
                trip(5)  # a tiny body, which only ever used the first connection: the session is gone
        finally:
            ch.close()
        assert _wait(lambda: svc.connections() == 0)
        # a single (unstriped) connection fails the same way
        relay2 = _Relay(int(svc.port))
        try:
            one = _channel(svc, pki, port=relay2.port)
            relay2.cut(0)
            time.sleep(0.2)
            with pytest.raises(OSError):
                one.trip(0, 0, 1, secrets.token_bytes(16), 0, bytes(WIDTHS[0][0] * 4), bytearray(WIDTHS[0][1] * 4), 5.0)
            assert one.closed
        finally:
            relay2.close()
    finally:
        relay.close()
        svc.stop(2.0)


# ---- the service's ticket and the lane client ------------------------------------------------------------
async def test_ticket_offers_stripes_only_when_enabled(tiny_pack_dir: Path, pack_fp: str,
                                                      tmp_path_factory: pytest.TempPathFactory,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    d = tmp_path_factory.mktemp("stripe-app-pki")
    ca = _ca("svc-ca")
    server_pem, server_key = _leaf(ca, "127.0.0.1", server=True)
    (d / "server.pem").write_bytes(server_pem)
    (d / "server.key").write_bytes(server_key)
    files = {"server_pem_file": d / "server.pem", "server_key_file": d / "server.key"}
    monkeypatch.delenv("PGW_SERVICE_LANE_STRIPES", raising=False)
    for value in (None, 0, 1):  # the default, and the two ways to say "one connection"
        kw = {} if value is None else {"lane_stripes": value}
        async with running_app(_settings(tiny_pack_dir, files, **kw)) as app:
            info = await _open(app, pack_fp)
            assert "stripes" not in info and app.state.pgw.lane.svc.stripes == 0
    for value, want in [("on", 4), (3, 3), ("8", 8)]:
        async with running_app(_settings(tiny_pack_dir, files, lane_stripes=value)) as app:
            info = await _open(app, pack_fp)
            assert info["stripes"] == want == app.state.pgw.lane.svc.stripes
            assert json.dumps(info)  # plain JSON
    # the environment variable of the setting
    from pgw.service import ServiceSettings

    for raw, want in [("on", 4), ("off", 0), ("0", 0), ("1", 1), ("6", 6)]:
        monkeypatch.setenv("PGW_SERVICE_LANE_STRIPES", raw)
        assert ServiceSettings(packs=[tiny_pack_dir], allow_unauthenticated=True).lane_stripes == want
    for raw in ("9", "-1", "many"):
        monkeypatch.setenv("PGW_SERVICE_LANE_STRIPES", raw)
        with pytest.raises(ValueError):
            ServiceSettings(packs=[tiny_pack_dir], allow_unauthenticated=True)


def test_client_stripe_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.options import SDKOptions
    from pgw.wire.service_lane import lane_stripes_from_env

    name = "PGW_LANE_STRIPES"
    monkeypatch.delenv(name, raising=False)
    assert lane_stripes_from_env() == 0 and SDKOptions.from_env().lane_stripes == 0
    for raw, want in [("0", 0), ("off", 0), ("1", 0), ("on", 4), ("2", 2), ("8", 8), (" 4 ", 4)]:
        monkeypatch.setenv(name, raw)
        assert lane_stripes_from_env() == want, raw
        assert SDKOptions.from_env().lane_stripes == want, raw
        assert SDKOptions.from_env(lane_stripes=3).lane_stripes == 3  # an explicit option wins
    for raw in ("9", "-1", "many"):
        monkeypatch.setenv(name, raw)
        with pytest.raises(ValueError):
            lane_stripes_from_env()
    monkeypatch.delenv(name)
    with pytest.raises(ValueError, match="lane_stripes"):
        SDKOptions.from_env(lane_stripes=9)


def test_lane_client_falls_back_to_one_connection_when_striping_cannot_be_set_up(pki: dict[str, Any]) -> None:
    """A provider that offers striping but has no room for a session's further connections (its connection
    limit): the striped set-up fails as a whole, and the lane client opens this and every later session on one
    connection, on a fresh ticket."""
    from types import SimpleNamespace

    from pgw.wire.lane import LaneConfig
    from pgw.wire.messages import LaneTicket, LinearInfo
    from pgw.wire.service_lane import ServiceLaneOpener

    svc = _service(pki, stripes=4, max_connections=2)
    try:
        cfg = SimpleNamespace(base_url=f"https://127.0.0.1:{svc.port}", verify_tls=True, ca_file=pki["ca_pem_file"],
                              client_cert_file=None, client_key_file=None, client_key_password=None)

        def ticket() -> LaneTicket:
            secret = secrets.token_bytes(32)
            svc.add_ticket(secret, "t", 0, 60.0, None)
            return LaneTicket("r", 1, "tcp", secret, 30_000, 4, 8, "fp", ("K32A12C27",),
                              (LinearInfo("k0", WIDTHS[0][1], WIDTHS[0][0]),), port=int(svc.port), stripes=4)

        opener = ServiceLaneOpener(SimpleNamespace(config=cfg), LaneConfig(stripes=4, transports=("tcp",)))
        fresh: list[LaneTicket] = []

        def lane_open_sync(_fp: str, _ring: str, **_kw: Any) -> LaneTicket:
            fresh.append(ticket())
            return fresh[-1]

        opener.lane_open_sync = lane_open_sync  # type: ignore[method-assign]
        first = ticket()
        ch = opener.channel(first, bytearray(first.ticket))
        try:
            assert ch.stripes == 1 and len(fresh) == 1 and opener._stripes_off
            body = secrets.token_bytes(WIDTHS[0][0] * 4)
            out = bytearray(WIDTHS[0][1] * 4)
            assert ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, out, 10.0)[0] == 0
            assert bytes(out) == _reply(0, 1, body)
        finally:
            ch.close()
        assert _wait(lambda: svc.connections() == 0)
        second = ticket()
        ch = opener.channel(second, bytearray(second.ticket))  # no striping attempt any more
        try:
            assert ch.stripes == 1 and len(fresh) == 1
        finally:
            ch.close()
    finally:
        svc.stop(2.0)


def test_lane_client_asks_for_stripes_only_when_offered(pki: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """``_connect_tls`` (what the lane client opens TCP connections with): a striped session only when the ticket
    offers it and the client asked, at most the smaller of the two counts."""
    from types import SimpleNamespace

    from pgw.wire.messages import LaneTicket, LinearInfo
    from pgw.wire.service_lane import _connect_tls

    svc = _service(pki, stripes=4)
    try:
        cfg = SimpleNamespace(base_url=f"https://127.0.0.1:{svc.port}", verify_tls=True, ca_file=pki["ca_pem_file"],
                              client_cert_file=None, client_key_file=None, client_key_password=None)
        for offered, asked, want in [(0, 4, 1), (4, 0, 1), (4, 4, 4), (2, 4, 2), (4, 3, 3)]:
            secret = secrets.token_bytes(32)
            svc.add_ticket(secret, "t", 0, 60.0, None)
            ticket = LaneTicket("r", 1, "tcp", secret, 30_000, 4, 8, "fp", ("K32A12C27",),
                                (LinearInfo("k0", WIDTHS[0][1], WIDTHS[0][0]),), port=int(svc.port), stripes=offered)
            ch = _connect_tls(fast.TripChannel, cfg, ticket, secret, 5.0, 50, asked, 2048)
            try:
                assert ch.stripes == want
                if want > 1:
                    assert ch.stripe_threshold == 2048
            finally:
                ch.close()
    finally:
        svc.stop(2.0)


def test_striping_is_not_given_up_when_the_provider_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """A striped set-up that fails while the provider is down (its single-connection retry fails too) says
    nothing about striping: the next lane session asks for it again. Only a single connection that then works
    turns striping off for this client."""
    from types import SimpleNamespace

    import pgw.wire.service_lane as SL
    from pgw.wire.lane import LaneConfig
    from pgw.wire.messages import LaneTicket, LinearInfo

    def ticket() -> LaneTicket:
        return LaneTicket("r", 1, "tcp", secrets.token_bytes(32), 30_000, 4, 8, "fp", ("K32A12C27",),
                          (LinearInfo("k0", 4, 4),), port=1, stripes=4)

    calls: list[int] = []
    up = False

    def connect(_native: Any, _config: Any, _ticket: Any, _secret: Any, _timeout: float, _spin: int,
                stripes: int = 0, _threshold: int = 0) -> Any:
        calls.append(stripes)
        if stripes >= 2 or not up:
            raise ConnectionRefusedError("down")
        return SimpleNamespace(stripes=1)

    monkeypatch.setattr(SL, "_connect_tls", connect)
    monkeypatch.setattr(SL.time, "sleep", lambda _s: None)
    opener = SL.ServiceLaneOpener(SimpleNamespace(config=SimpleNamespace()), LaneConfig(stripes=4, transports=("tcp",)))
    opener.lane_open_sync = lambda _fp, _ring, **_kw: ticket()  # type: ignore[method-assign]
    first = ticket()
    with pytest.raises(ConnectionRefusedError):
        opener.channel(first, bytearray(first.ticket))
    assert calls == [4, 0] and not opener._stripes_off  # the provider is down: striping is asked for again
    up = True
    second = ticket()
    assert opener.channel(second, bytearray(second.ticket)).stripes == 1
    assert calls == [4, 0, 4, 0] and opener._stripes_off  # one connection works where four did not
