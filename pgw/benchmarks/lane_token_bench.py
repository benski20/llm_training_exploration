#!/usr/bin/env python3
"""One decode token's sequential trips over the TCP+TLS trip lane at 7B message sizes, without the model.

A token on the standard schedule is ``4 x layers + 1`` trips, one after the other: per layer qkv, o, gate_up and
down, then the masked LM head (Qwen2.5-7B: 113 trips, mean 29.6 KB up and 54.6 KB down for one row). This bench
sends exactly those messages through the real lane code on both ends:

* provider: the native listener (``pgw_fast.LaneService``, ``rust/pgw-lane``: TLS 1.3, ticket check, admission,
  framing, reply path) in a child process, with the listener's benchmark executor in place of the GPU (it holds
  the device lock and busy-waits ``--stub-us`` per call, default 100: the live RTX 4090's ``compute_us``);
* client: ``pgw_fast.TripChannel.connect_service_tls`` (rustls, GIL released for the trip, adaptive reply spin
  as the client library sets it: ``PGW_LANE_SPIN_AUTO_US=400``), with ``--gap-us`` of busy work between trips
  standing in for the client's own work (masks, unmasking, checks);
* link: plain loopback; ``shaped_link.py --precise`` between the two (``--link shaped``: 0.09 ms one way and
  2 Gbit/s each way by default; a TCP relay, so each side's kernel talks to the relay); or ``--link wan``: the
  packet-level emulator of ``wan_emu.py`` between two network namespaces (needs root; same delay and rates), where
  both kernels run real TCP end to end (windows, ACKs, segmentation: MTU ``--mtu``).

For the split it also times, over the same link and in the same run,

* ``plain``: the same bytes as a plain TCP exchange (no TLS, no lane: 48 bytes + request up, the stub wait, 40
  bytes + reply down; Python sockets with the same spin-then-block wait), and
* ``ping``: a header-only exchange with no stub wait (the round trip),

and prints per trip: GPU (the stub, as the provider reports ``compute_us``), network round trip (ping), the
trip's bytes on the wire (plain - ping - stub), and the lane beyond a plain exchange (tls - plain). Compare with
the live table in ``benchmarks/results/lane-20261201/README.md``.

``--lane-stripes N`` (the lane itself, ``rust/pgw-lane/src/stripe.rs``): the lane session runs over N TLS
connections and bodies of at least ``--stripe-threshold`` bytes (0 = the lane's default) are cut into parts sent
over them at once. ``--stripes N`` does the same for the plain exchange only (a measurement of the path). Both
show whether a path that carries more over several connections than over one (a per-connection limit) delivers
a trip's bytes sooner that way. The shaped link and the wan link model such a path with ``--flow-up-mbps`` /
``--flow-down-mbps`` (per connection) under the aggregate ``--up-mbps`` / ``--down-mbps``.

Two machines (the real path between a client pod and a provider pod, no model and no GPU needed)::

    provider$ python benchmarks/lane_token_bench.py --serve-remote --bind 0.0.0.0 --port 9443 \
                  --plain-port 9444 --bundle /tmp/lane-bench.json [--stub-us 100] [--read-spin-us 1000]
    client$   python benchmarks/lane_token_bench.py --remote /tmp/lane-bench.json --host <provider address> \
                  [--gap-us 162] [--spin-auto-us 4000] [--lane-stripes 4] [--stripes 4] [--sockbuf 4194304]

The bundle holds the bench's throwaway CA certificate and its single-use tickets (copy it to the client; it
is of no use outside this bench). The split printed for ``remote`` is the live path's.

Numbers from a shared 4-vCPU box: medians of ``--repeat`` interleaved runs; three processes are busy during a
trip over the shaped link (client, relay, provider), so a loaded host shows up as scatter.

Usage::

    python benchmarks/lane_token_bench.py [--link loopback,shaped] [--tokens 12] [--repeat 5] [--rows 1]
        [--stub-us 100] [--gap-us 0] [--read-spin-us 0] [--spin-us 50] [--spin-auto-us 400] [--out FILE]
    python benchmarks/lane_token_bench.py --sweep [--remote BUNDLE --host ADDRESS]   # cost of a message by size
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import select
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

#: (m, n) of Qwen2.5-7B's per-layer linears and of the masked LM head; 28 layers.
SHAPES_7B = {"qkv": (4608, 3584), "o": (3584, 3584), "gate_up": (37888, 3584), "down": (3584, 18944)}
HEAD_7B = (152064, 3584)
LAYERS_7B = 28
#: ``--model 32b``: Qwen2.5-32B's message sizes (64 layers: 257 trips, mean 42.9 KB up and 74.8 KB down per row;
#: the ``gate_up`` reply is 221 KB). The child processes read the model from ``PGW_LANE_BENCH_MODEL``.
MODELS = {"7b": (SHAPES_7B, HEAD_7B, LAYERS_7B),
          "32b": ({"qkv": (7168, 5120), "o": (5120, 5120), "gate_up": (55296, 5120), "down": (5120, 27648)},
                  (152064, 5120), 64)}
MODEL_ENV = "PGW_LANE_BENCH_MODEL"


def set_model(name: str) -> int:
    """Use ``name``'s message sizes in this process and its children; returns its layer count."""
    global SHAPES_7B, HEAD_7B, LAYERS_7B
    if name not in MODELS:
        raise SystemExit(f"unknown --model {name!r}; known: {sorted(MODELS)}")
    SHAPES_7B, HEAD_7B, LAYERS_7B = MODELS[name]
    os.environ[MODEL_ENV] = name
    return LAYERS_7B


if os.environ.get(MODEL_ENV, "7b") != "7b":
    set_model(os.environ[MODEL_ENV])
BPE = 4  # K = 32
PLAIN_REQ = struct.Struct("<4sIII32x")  # magic, body bytes, reply bytes, stub us (48 bytes, as the lane's header)
PLAIN_REP = 40


def token_linears(layers: int = LAYERS_7B) -> list[tuple[str, int, int]]:
    """``(kind, m, n)`` of one token's trips in order (``4 x layers + 1``)."""
    out = [(k, m, n) for _layer in range(layers) for k, (m, n) in SHAPES_7B.items()]
    out.append(("lm_head", *HEAD_7B))
    return out


def token_bytes(rows: int = 1, layers: int = LAYERS_7B) -> tuple[int, int]:
    """Request and reply bytes of one token's trips, ``(up, down)``."""
    lins = token_linears(layers)
    return sum(rows * n * BPE for _k, _m, n in lins), sum(rows * m * BPE for _k, m, _n in lins)


# ---- provider process --------------------------------------------------------------------------------
def _recv_exact(s: socket.socket, view: memoryview, spin_s: float) -> bool:
    """Fill ``view``: non-blocking polls for ``spin_s``, then blocking reads. False at end of stream."""
    got = 0
    until = time.perf_counter() + spin_s if spin_s > 0 else 0.0
    while got < len(view):
        if until:
            try:
                n = s.recv_into(view[got:], 0, socket.MSG_DONTWAIT)
            except (BlockingIOError, InterruptedError):
                if time.perf_counter() >= until:
                    until = 0.0
                continue
        else:
            n = s.recv_into(view[got:])
        if n == 0:
            return False
        got += n
    return True


def stripe_sizes(n: int, stripes: int) -> list[int]:
    """Bytes of each of ``stripes`` contiguous parts of ``n`` bytes (the first parts take the remainder)."""
    q, r = divmod(n, stripes)
    return [q + (1 if i < r else 0) for i in range(stripes)]


def _recv_striped(socks: list[socket.socket], views: list[memoryview], spin_s: float) -> bool:
    """Fill ``views[i]`` from ``socks[i]``, all at once: non-blocking polls of every socket, at most ``spin_s``
    past the last byte, then ``select``. False at end of stream."""
    got = [0] * len(socks)
    left = sum(len(v) for v in views)
    last = time.perf_counter()
    while left:
        progress = False
        for i, sock in enumerate(socks):
            if got[i] == len(views[i]):
                continue
            try:
                n = sock.recv_into(views[i][got[i]:], 0, socket.MSG_DONTWAIT)
            except (BlockingIOError, InterruptedError):
                continue
            if n == 0:
                return False
            got[i] += n
            left -= n
            progress = True
        if progress:
            last = time.perf_counter()
        elif time.perf_counter() - last >= spin_s:
            select.select([sk for i, sk in enumerate(socks) if got[i] < len(views[i])], [], [], 1.0)
            last = time.perf_counter()
    return True


_GROUPS: dict[int, dict[int, socket.socket]] = {}
_GROUPS_CV = threading.Condition()


def _plain_serve(conn: socket.socket, read_spin_s: float) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    hdr = bytearray(PLAIN_REQ.size)
    body = bytearray(1 << 20)
    reply = bytearray(PLAIN_REP + (4 << 20))
    socks = [conn]
    try:
        while _recv_exact(conn, memoryview(hdr), read_spin_s):
            magic, nbody, nreply, stub_us = PLAIN_REQ.unpack(hdr)
            if magic == b"PLNJ":  # a stripe joins group `nbody` as its connection `nreply`: its owner serves it
                with _GROUPS_CV:
                    _GROUPS.setdefault(nbody, {})[nreply] = conn
                    _GROUPS_CV.notify_all()
                socks = []
                return
            if magic == b"PLNG":  # this connection leads group `nbody` of `nreply` connections
                with _GROUPS_CV:
                    if not _GROUPS_CV.wait_for(lambda g=nbody, k=nreply: len(_GROUPS.get(g, {})) >= k - 1, 10.0):
                        return
                    members = _GROUPS.pop(nbody)
                socks = [conn] + [members[i] for i in sorted(members)]
                continue
            if len(socks) == 1:
                if nbody and not _recv_exact(conn, memoryview(body)[:nbody], read_spin_s):
                    return
            else:
                views, at = [], 0
                for size in stripe_sizes(nbody, len(socks)):
                    views.append(memoryview(body)[at:at + size])
                    at += size
                if not _recv_striped(socks, views, read_spin_s):
                    return
            if stub_us:
                end = time.perf_counter() + stub_us * 1e-6
                while time.perf_counter() < end:
                    pass
            if len(socks) == 1:
                conn.sendall(memoryview(reply)[:PLAIN_REP + nreply])
            else:
                at = PLAIN_REP
                for i, size in enumerate(stripe_sizes(nreply, len(socks))):
                    lo = 0 if i == 0 else at
                    socks[i].sendall(memoryview(reply)[lo:at + size])
                    at += size
    except OSError:
        pass
    finally:
        for sk in socks:
            sk.close()


def _serve(args: argparse.Namespace) -> None:
    import pgw_fast as fast

    lins = token_linears(args.layers)
    td = Path(args.serve_dir)
    kw: dict[str, Any] = {"max_rows": 8, "bench_stub_us": [int(args.stub_us)] * len(lins),
                          "tls_addr": f"{args.bind}:{args.port}", "tls_cert_pem": (td / "server.pem").read_bytes(),
                          "tls_key_pem": (td / "server.key").read_bytes()}
    if args.read_spin_us:
        kw["read_spin_us"] = int(args.read_spin_us)
    if args.zero_copy:  # as the live provider: replies sealed straight from the device's buffer
        kw["zero_copy"] = True
    if hasattr(fast.LaneService, "stripes"):
        kw["stripes"] = 8  # offered; a client that does not ask (--lane-stripes) keeps one connection
    svc = fast.LaneService("", **kw)
    svc.set_model(0, [(n, m, kind) for kind, m, n in lins], [("K32A12C27", BPE)])
    tickets = []
    for _ in range(256 if args.serve_remote else 16):
        t = secrets.token_bytes(32)
        svc.add_ticket(t, "bench", 0, 86400.0 if args.serve_remote else 3600.0, None)
        tickets.append(t.hex())
    plain = socket.socket()
    plain.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if args.sockbuf:  # before listen: accepted sockets inherit it (and the window scale is negotiated from it)
        plain.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, args.sockbuf)
        plain.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, args.sockbuf)
    plain.bind((args.bind, args.plain_port))
    plain.listen(64)

    def accept() -> None:
        while True:
            try:
                conn, _ = plain.accept()
            except OSError:
                return
            threading.Thread(target=_plain_serve, args=(conn, args.read_spin_us * 1e-6), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    info = {"port": svc.port, "plain_port": plain.getsockname()[1], "tickets": tickets}
    if args.serve_remote:  # the other machine needs the CA and the tickets: the bundle file
        bundle = {**info, "ca_pem": (td / "ca.pem").read_text(), "stub_us": int(args.stub_us),
                  "layers": int(args.layers), "read_spin_us": int(args.read_spin_us),
                  "model": os.environ.get(MODEL_ENV, "7b"), "zero_copy": bool(args.zero_copy),
                  "env": {k: v for k, v in os.environ.items() if k.startswith("PGW_LANE")}}
        fd = os.open(args.bundle, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(bundle, f)
        print(f"serving on {args.bind}: lane (TLS) port {info['port']}, plain port {info['plain_port']}; "
              f"bundle written to {args.bundle} (copy it to the client). Ctrl-C to stop.", flush=True)
        try:
            signal.sigwait({signal.SIGINT, signal.SIGTERM})
        except KeyboardInterrupt:
            pass
    else:
        print(json.dumps(info), flush=True)
        sys.stdin.read()  # until the client closes the pipe
    plain.close()
    svc.stop(2.0)


# ---- client ------------------------------------------------------------------------------------------
class _Plain:
    """The plain-TCP exchange of a trip's bytes, with the lane client's spin-then-block wait."""

    def __init__(self, host: str, port: int, spin_us: int, sockbuf: int = 0, stripes: int = 1):
        self.socks: list[socket.socket] = []
        if stripes > 1 and not sockbuf:
            sockbuf = 4 << 20  # every part is handed to the kernel at once (no blocking send between parts)
        for _ in range(max(1, stripes)):
            sk = socket.socket()
            if sockbuf:  # before connect: the window scale is negotiated from it
                sk.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, sockbuf)
                sk.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sockbuf)
            sk.connect((host, port))
            sk.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socks.append(sk)
        self.s = self.socks[0]
        self.spin_s = spin_us * 1e-6
        self.hdr = bytearray(PLAIN_REP)
        if stripes > 1:
            group = secrets.randbits(31)
            for i, sk in enumerate(self.socks[1:], start=1):
                sk.sendall(PLAIN_REQ.pack(b"PLNJ", group, i, 0))
            self.s.sendall(PLAIN_REQ.pack(b"PLNG", group, stripes, 0))

    def trip(self, body: bytes | memoryview, out: memoryview, stub_us: int) -> None:
        k = len(self.socks)
        hdr = PLAIN_REQ.pack(b"PLNQ", len(body), len(out), stub_us)
        if k == 1 or not len(out):
            self.s.sendmsg([hdr, body])
        else:
            mv, at = memoryview(body), 0
            for i, size in enumerate(stripe_sizes(len(body), k)):
                if i == 0:
                    self.s.sendmsg([hdr, mv[:size]])
                else:
                    self.socks[i].sendall(mv[at:at + size])
                at += size
        if not _recv_exact(self.s, memoryview(self.hdr), self.spin_s + stub_us * 1e-6):
            raise SystemExit("plain server closed")
        if not len(out):
            return
        if k == 1:
            ok = _recv_exact(self.s, out, self.spin_s)
        else:
            views, at = [], 0
            for size in stripe_sizes(len(out), k):
                views.append(out[at:at + size])
                at += size
            ok = _recv_striped(self.socks, views, self.spin_s)
        if not ok:
            raise SystemExit("plain server closed")

    def close(self) -> None:
        for sk in self.socks:
            sk.close()


def _busy(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def _measure(args: argparse.Namespace, mode: str, port: int, td: Path, ticket: str,
             host: str = "127.0.0.1") -> dict[str, Any]:
    """Time ``args.tokens`` tokens in ``mode`` (tls | plain | ping) against ``host:port``."""
    import numpy as np
    import pgw_fast as fast

    lins = token_linears(args.layers)
    rows = args.rows
    rng = np.random.default_rng(0)
    bodies = {n: rng.integers(0, 1 << 32, size=rows * n, dtype=np.uint64).astype("<u4").tobytes()
              for n in {n for _k, _m, n in lins}}
    outs = {m: bytearray(rows * m * BPE) for m in {m for _k, m, _n in lins}}
    gap = args.gap_us * 1e-6
    ch: Any = None
    pl: _Plain | None = None
    if mode == "tls":
        skw = ({"stripes": int(args.lane_stripes), "stripe_threshold": int(args.stripe_threshold)}
               if args.lane_stripes > 1 else {})
        ch = fast.TripChannel.connect_service_tls(host, port, "127.0.0.1", (td / "ca.pem").read_bytes(),
                                                  bytes.fromhex(ticket), 10.0, 8, args.spin_us, None, None, **skw)
        if args.lane_stripes > 1 and ch.stripes != args.lane_stripes:
            raise SystemExit(f"the lane granted {ch.stripes} connections, not {args.lane_stripes}")
        if args.spin_auto_us:
            ch.set_spin_auto(args.spin_auto_us)
    else:
        pl = _Plain(host, port, args.spin_us + (args.spin_auto_us or 0), args.sockbuf,
                    args.stripes if mode == "plain" else 1)
    compute = 0
    empty = memoryview(bytearray(0))

    def token() -> list[float]:
        nonlocal compute
        lat = []
        for li, (_kind, m, n) in enumerate(lins):
            if gap:
                _busy(gap)
            t0 = time.perf_counter()
            if ch is not None:
                st, cu = ch.trip(0, li, rows, secrets.token_bytes(16), 10_000, bodies[n], outs[m], 10.0)
                if st != 0:
                    raise SystemExit(f"lane refused a trip (status {st})")
                compute += cu
            elif mode == "plain":
                assert pl is not None
                pl.trip(bodies[n], memoryview(outs[m]), int(args.stub_us))
            else:
                assert pl is not None
                pl.trip(b"", empty, 0)
            lat.append(time.perf_counter() - t0)
        return lat

    for _ in range(args.warm_tokens):
        token()
    compute = 0
    per_token: list[float] = []
    by_kind: dict[str, list[float]] = {}
    for _ in range(args.tokens):
        lat = token()
        per_token.append(sum(lat))
        for (kind, _m, _n), v in zip(lins, lat, strict=True):
            by_kind.setdefault(kind, []).append(v)
    stats = ch.stats() if ch is not None else {}
    if ch is not None:
        ch.close()
    if pl is not None:
        pl.close()
    trips = len(lins)
    out = {"mode": mode, "token_ms": round(statistics.median(per_token) * 1e3, 3),
           "trip_us": round(statistics.median(per_token) / trips * 1e6, 1),
           "trip_us_mean": round(statistics.fmean(per_token) / trips * 1e6, 1),
           "kind_us": {k: round(statistics.median(v) * 1e6, 1) for k, v in by_kind.items()}}
    if stats:
        out["compute_us"] = round(compute / (args.tokens * trips), 1)
        out["blocked_frac"] = round(stats["blocked"] / max(1, stats["trips"]), 3)
        out["body_blocked_frac"] = round(stats.get("body_blocked", 0) / max(1, stats["trips"]), 3)
        out["striped_up_frac"] = round(stats.get("striped_up", 0) / max(1, stats["trips"]), 3)
        out["striped_down_frac"] = round(stats.get("striped_down", 0) / max(1, stats["trips"]), 3)
    return out


#: ``--sweep``: body sizes of the plain exchange, one direction at a time (the other carries 64 bytes).
SWEEP_SIZES = (64, 2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288)


def fit_line(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares ``(intercept, slope)`` of ``y = a + b x``."""
    n = len(points)
    mx = sum(x for x, _y in points) / n
    my = sum(y for _x, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _y in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else 0.0
    return my - slope * mx, slope


def sweep(host: str, port: int, spin_us: int, count: int = 300, sockbuf: int = 0,
          sizes: tuple[int, ...] = SWEEP_SIZES) -> dict[str, Any]:
    """What a message's size costs on this path, each direction on its own, on the plain exchange (no TLS, no
    device time): median microseconds of ``count`` exchanges per size (taken in three interleaved passes, so
    a busy moment of the host does not land on one size), minus the 64-byte exchange, and a line through the
    sizes of 16 KB and more: ``fixed_us`` (what any multi-packet message costs) and ``us_per_kb`` (``gbit_s`` =
    the rate that slope is). A rate near the instance's bandwidth limit means the bytes are bound by the link;
    a large fixed part means something waits once per message (try ``sysctl net.ipv4.tcp_autocorking=0`` and
    the NIC's transmit interrupt moderation on both machines, and compare)."""
    pl = _Plain(host, port, spin_us, sockbuf)
    out: dict[str, Any] = {"count": count, "sizes": list(sizes)}
    try:
        small = b"\x5a" * 64
        reply64 = memoryview(bytearray(64))
        bodies = {n: os.urandom(n) for n in sizes}
        replies = {n: memoryview(bytearray(n)) for n in sizes}

        passes = 3
        lat: dict[tuple[str, int], list[float]] = {(d, n): [] for d in ("up", "down") for n in sizes}
        for _ in range(passes):
            for direction in ("up", "down"):
                for n in sizes:
                    body, reply = (bodies[n], reply64) if direction == "up" else (small, replies[n])
                    for _ in range(10):
                        pl.trip(body, reply, 0)
                    got = lat[direction, n]
                    for _ in range(max(1, count // passes)):
                        t0 = time.perf_counter()
                        pl.trip(body, reply, 0)
                        got.append(time.perf_counter() - t0)
        for direction in ("up", "down"):
            rows = [(n, statistics.median(lat[direction, n]) * 1e6) for n in sizes]
            base = rows[0][1]
            fixed, slope = fit_line([(n / 1024.0, us - base) for n, us in rows if n >= 16384])
            out[direction] = {"us": {str(n): round(us, 1) for n, us in rows},
                              "over_64B_us": {str(n): round(us - base, 1) for n, us in rows},
                              "fixed_us": round(fixed, 1), "us_per_kb": round(slope, 4),
                              "gbit_s": round(8.192 / slope, 2) if slope > 0 else None}
    finally:
        pl.close()
    return out


def _sweep_run(args: argparse.Namespace) -> dict[str, Any]:
    """``--sweep`` against a ``--serve-remote`` provider (``--remote``) or a provider process on this machine."""
    spin = args.spin_us + (args.spin_auto_us or 0)
    if args.remote:
        bundle = json.loads(Path(args.remote).read_text())
        return sweep(args.host, int(bundle["plain_port"]), spin, args.sweep_count, args.sockbuf)
    from wire_overhead_bench import _make_tls

    with tempfile.TemporaryDirectory(prefix="pgwlt") as tds:
        _make_tls(Path(tds))
        cmd = [sys.executable, __file__, "--serve", "--serve-dir", tds, "--stub-us", "0", "--read-spin-us",
               str(args.read_spin_us), "--layers", "1", "--sockbuf", str(args.sockbuf)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603
        try:
            assert proc.stdout is not None
            info = json.loads(proc.stdout.readline())
            return sweep("127.0.0.1", int(info["plain_port"]), spin, args.sweep_count, args.sockbuf)
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def _remote_run(args: argparse.Namespace) -> dict[str, Any]:
    """The modes against a ``--serve-remote`` provider on another machine (its bundle file)."""
    bundle = json.loads(Path(args.remote).read_text())
    set_model(str(bundle.get("model", "7b")))  # the provider's message sizes
    args.stub_us, args.layers = int(bundle["stub_us"]), int(bundle["layers"])
    args.read_spin_us = int(bundle.get("read_spin_us", 0))
    args.zero_copy = bool(bundle.get("zero_copy", False))
    args.provider_env = dict(bundle.get("env", {}))
    used = Path(args.remote + ".used")
    n_used = int(used.read_text()) if used.exists() else 0
    res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="pgwlt") as tds:
        td = Path(tds)
        (td / "ca.pem").write_text(bundle["ca_pem"])
        for mode in args.modes:
            ticket = bundle["tickets"][n_used % len(bundle["tickets"])]
            if mode == "tls":  # tickets are single use
                n_used += 1
                used.write_text(str(n_used))
            res[mode] = _measure(args, mode, int(bundle["port"] if mode == "tls" else bundle["plain_port"]), td,
                                 ticket, args.host)
    return res


def _wan_link(args: argparse.Namespace) -> Any:
    """The packet-level link of ``wan_emu.py`` under this bench's own namespace names (another bench may be
    using the default ones on a shared box)."""
    import wan_emu

    wan_emu.CLIENT_NS, wan_emu.SERVER_NS = "pgwltc", "pgwlts"
    wan_emu._TUN_C, wan_emu._TUN_S = "pgwltc0", "pgwlts0"
    wan_emu.CLIENT_IP, wan_emu.SERVER_IP = "10.79.0.1", "10.79.0.2"
    w = wan_emu.WanLink(cc=args.cc, ssai=1, mtu=args.mtu)
    w.up()
    w.set(rtt_ms=2 * args.delay_ms, rate_mbit=args.down_mbps, up_mbit=args.up_mbps, queue_kb=args.queue_kb,
          flow_mbit=args.flow_down_mbps, flow_up_mbit=args.flow_up_mbps)
    for kv in args.ns_sysctl:  # e.g. net.ipv4.tcp_moderate_rcvbuf=0: a path whose receive windows do not grow
        key, _, value = kv.partition("=")
        for ns in (wan_emu.CLIENT_NS, wan_emu.SERVER_NS):
            wan_emu._sysctl(ns, key, value)
    return w


def _one_run(args: argparse.Namespace, link: str) -> dict[str, Any]:
    from shaped_link import ShapedLink
    from wire_overhead_bench import _make_tls

    with tempfile.TemporaryDirectory(prefix="pgwlt") as tds:
        td = Path(tds)
        _make_tls(td)
        wan = _wan_link(args) if link == "wan" else None
        proc = None
        try:
            bind = "127.0.0.1"
            if wan is not None:
                import wan_emu

                bind = wan_emu.SERVER_IP
            cmd = [sys.executable, __file__, "--serve", "--serve-dir", tds, "--stub-us", str(args.stub_us),
                   "--read-spin-us", str(args.read_spin_us), "--layers", str(args.layers), "--bind", bind,
               "--sockbuf", str(args.sockbuf)]
            if args.zero_copy:
                cmd.append("--zero-copy")
            if wan is not None:
                cmd = wan.server_cmd(cmd)
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603
            assert proc.stdout is not None
            info = json.loads(proc.stdout.readline())
            res: dict[str, Any] = {}
            tickets = iter(info["tickets"])
            for mode in args.modes:
                target = int(info["port"] if mode == "tls" else info["plain_port"])
                if wan is not None:  # the client runs in the client namespace
                    job = {"args": vars(args), "mode": mode, "port": target, "td": tds, "ticket": next(tickets),
                           "host": bind}
                    out = subprocess.run(wan.client_cmd([sys.executable, __file__, "--client", json.dumps(job)]),  # noqa: S603
                                         capture_output=True, text=True, check=False)
                    if out.returncode != 0:
                        raise SystemExit(f"client in the namespace failed: {out.stderr[-2000:]}")
                    res[mode] = json.loads(out.stdout.strip().splitlines()[-1])
                elif link == "shaped":
                    with ShapedLink(("127.0.0.1", target), delay_ms=args.delay_ms, up_mbps=args.up_mbps,
                                    down_mbps=args.down_mbps, precise=True, flow_up_mbps=args.flow_up_mbps,
                                    flow_down_mbps=args.flow_down_mbps) as port:
                        res[mode] = _measure(args, mode, port, td, next(tickets))
                else:
                    res[mode] = _measure(args, mode, target, td, next(tickets))
            if wan is not None:
                res["_link_stats"] = wan.stats()
        finally:
            if proc is not None:
                if proc.stdin is not None:
                    proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if wan is not None:
                wan.down()
    return res


def split(res: dict[str, dict[str, Any]], stub_us: float, gap_us: float) -> dict[str, float]:
    """The per-trip split (microseconds) of one run's tls / plain / ping results."""
    tls, plain, ping = res["tls"]["trip_us"], res["plain"]["trip_us"], res["ping"]["trip_us"]
    gpu = float(res["tls"].get("compute_us", stub_us))
    return {"gpu_us": round(gpu, 1), "round_trip_us": round(ping, 1), "bytes_us": round(plain - ping - stub_us, 1),
            "lane_beyond_plain_us": round(tls - plain, 1), "client_gap_us": round(gap_us, 1),
            "trip_us": round(tls + gap_us, 1), "plain_trip_us": round(plain, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--link", default="loopback,shaped")
    ap.add_argument("--modes", default="tls,plain,ping")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--warm-tokens", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--layers", type=int, default=0, help="default: the model's (7b: 28, 32b: 64)")
    ap.add_argument("--model", default=os.environ.get(MODEL_ENV, "7b"), choices=sorted(MODELS),
                    help="whose message sizes to send (with --remote: the provider's bundle decides)")
    ap.add_argument("--stub-us", type=int, default=100, help="device time per call (the benchmark executor)")
    ap.add_argument("--gap-us", type=float, default=0.0, help="client busy-waits this long before each trip")
    ap.add_argument("--read-spin-us", type=int, default=0, help="provider: poll for the next request this long")
    ap.add_argument("--zero-copy", action="store_true",
                    help="provider: replies sealed from the device's buffer (LaneService(zero_copy=True), as live)")
    ap.add_argument("--spin-us", type=int, default=50)
    ap.add_argument("--spin-auto-us", type=int, default=400, help="client adaptive reply spin cap (0 = fixed)")
    ap.add_argument("--delay-ms", type=float, default=0.09, help="shaped link: one way")
    ap.add_argument("--up-mbps", type=float, default=2000.0)
    ap.add_argument("--down-mbps", type=float, default=2000.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", help="append the summary as one JSON line to this file")
    ap.add_argument("--mtu", type=int, default=1500, help="wan link: MTU of the path")
    ap.add_argument("--cc", default="cubic", help="wan link: congestion control in both namespaces")
    ap.add_argument("--queue-kb", type=float, default=4096.0, help="wan link: bottleneck queue")
    ap.add_argument("--stripes", type=int, default=1,
                    help="plain exchange: cut each request and reply over this many TCP connections")
    ap.add_argument("--lane-stripes", type=int, default=1,
                    help="tls mode: TLS connections of the lane session (striping; 1 = one connection)")
    ap.add_argument("--stripe-threshold", type=int, default=0,
                    help="tls mode with --lane-stripes: bodies below this many bytes use one connection (0 = default)")
    ap.add_argument("--flow-up-mbps", type=float, default=0.0,
                    help="shaped and wan links: limit per connection (0 = none)")
    ap.add_argument("--flow-down-mbps", type=float, default=0.0)
    ap.add_argument("--serve-remote", action="store_true",
                    help="provider side of a two-machine run: serve until interrupted and write --bundle")
    ap.add_argument("--bundle", default="lane-bench.json", help="--serve-remote: the file the client needs")
    ap.add_argument("--port", type=int, default=0, help="--serve-remote: the lane's TLS port")
    ap.add_argument("--plain-port", type=int, default=0, help="--serve-remote: the plain exchange's port")
    ap.add_argument("--remote", help="client side of a two-machine run: the provider's bundle file")
    ap.add_argument("--host", default="", help="--remote: the provider's address")
    ap.add_argument("--sweep", action="store_true",
                    help="instead of a token: the plain exchange by message size, each direction on its own "
                         "(fixed cost and microseconds per KB of this path); with --remote on the real path")
    ap.add_argument("--sweep-count", type=int, default=300, help="--sweep: exchanges per size")
    ap.add_argument("--sockbuf", type=int, default=0,
                    help="SO_RCVBUF / SO_SNDBUF of the plain exchange's sockets on both ends (0 = the kernel's "
                         "autotuning); the lane's own sockets take PGW_LANE_SOCKBUF")
    ap.add_argument("--ns-sysctl", action="append", default=[],
                    help="wan link: KEY=VALUE set in both namespaces (repeatable)")
    ap.add_argument("--bind", default="127.0.0.1", help=argparse.SUPPRESS)
    ap.add_argument("--client", help=argparse.SUPPRESS)
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--serve-dir", help=argparse.SUPPRESS)
    args = ap.parse_args()
    model_layers = set_model(args.model)
    if args.layers <= 0:
        args.layers = model_layers
    if args.serve_remote:
        from wire_overhead_bench import _make_tls

        with tempfile.TemporaryDirectory(prefix="pgwlt") as tds:
            _make_tls(Path(tds))
            args.serve_dir = tds
            _serve(args)
        return
    if args.serve:
        _serve(args)
        return
    if args.client:
        job = json.loads(args.client)
        print(json.dumps(_measure(argparse.Namespace(**job["args"]), job["mode"], job["port"], Path(job["td"]),
                                  job["ticket"], job["host"])))
        return
    if args.sweep:
        if args.remote and not args.host:
            raise SystemExit("--remote needs --host (the provider's address)")
        res = {"label": args.label, "sweep": _sweep_run(args), "spin_us": args.spin_us,
               "spin_auto_us": args.spin_auto_us, "sockbuf": args.sockbuf, "remote": bool(args.remote),
               "loadavg_1m": round(os.getloadavg()[0], 2)}
        print(json.dumps(res, indent=1))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(res) + "\n")
        return
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    links = [x.strip() for x in args.link.split(",") if x.strip()]
    if args.remote:
        if not args.host:
            raise SystemExit("--remote needs --host (the provider's address)")
        links = ["remote"]
    runs: dict[str, list[dict[str, Any]]] = {x: [] for x in links}
    load0 = os.getloadavg()[0]  # a shared box: other jobs show up here (and as scatter)
    for i in range(args.repeat):
        for link in links:  # interleaved: drifts of the shared host hit every link alike
            r = _remote_run(args) if link == "remote" else _one_run(args, link)
            runs[link].append(r)
            print(json.dumps({"run": i, "link": link, **{m: v["trip_us"] for m, v in r.items() if m in args.modes}}),
                  flush=True)
    up, down = token_bytes(args.rows, args.layers)
    trips = 4 * args.layers + 1
    summary: dict[str, Any] = {"label": args.label, "rows": args.rows, "trips": trips, "stub_us": args.stub_us,
                               "stripes": args.stripes, "sockbuf": args.sockbuf,
                               "lane_stripes": args.lane_stripes, "stripe_threshold": args.stripe_threshold,
                               "zero_copy": bool(args.zero_copy),
                               "provider_env": getattr(args, "provider_env", None),
                               "gap_us": args.gap_us, "read_spin_us": args.read_spin_us, "spin_us": args.spin_us,
                               "spin_auto_us": args.spin_auto_us, "repeat": args.repeat, "tokens": args.tokens,
                               "mean_up_bytes": up // trips, "mean_down_bytes": down // trips,
                               "env": {k: v for k, v in os.environ.items() if k.startswith("PGW_LANE")},
                               "loadavg_1m": [round(load0, 2), round(os.getloadavg()[0], 2)],
                               "links": {}}
    for link in links:
        med = {m: {"trip_us": round(statistics.median(r[m]["trip_us"] for r in runs[link]), 1),
                   "token_ms": round(statistics.median(r[m]["token_ms"] for r in runs[link]), 2),
                   "kind_us": {k: round(statistics.median(r[m]["kind_us"][k] for r in runs[link]), 1)
                               for k in runs[link][0][m]["kind_us"]}}
               for m in args.modes}
        if "tls" in med:
            med["tls"]["compute_us"] = round(statistics.median(r["tls"]["compute_us"] for r in runs[link]), 1)
            med["tls"]["blocked_frac"] = round(statistics.median(r["tls"]["blocked_frac"] for r in runs[link]), 3)
            med["tls"]["body_blocked_frac"] = round(
                statistics.median(r["tls"]["body_blocked_frac"] for r in runs[link]), 3)
            for k in ("striped_up_frac", "striped_down_frac"):
                med["tls"][k] = round(statistics.median(r["tls"].get(k, 0.0) for r in runs[link]), 3)
        entry: dict[str, Any] = {"median": med}
        if {"tls", "plain", "ping"} <= set(args.modes):
            entry["split_us"] = split(med, args.stub_us, args.gap_us)
            entry["tokens_per_s"] = round(1e6 / (entry["split_us"]["trip_us"] * trips), 2)
        if link == "remote":
            entry["link"] = {"host": "(the provider)"}
        elif link != "loopback":
            entry["link"] = {"delay_ms": args.delay_ms, "up_mbps": args.up_mbps, "down_mbps": args.down_mbps}
        if link in ("shaped", "wan") and (args.flow_up_mbps or args.flow_down_mbps):
            entry["link"].update(flow_up_mbps=args.flow_up_mbps, flow_down_mbps=args.flow_down_mbps)
        if link == "wan":
            entry["link"].update(mtu=args.mtu, cc=args.cc, emulator=runs[link][-1].get("_link_stats"))
        summary["links"][link] = entry
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
