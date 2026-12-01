#!/usr/bin/env python3
"""What the network path between two machines gives a chain of trips: bulk TCP throughput each way and the time of
request / reply exchanges of trip-like sizes, on plain TCP (no TLS, no model, random bytes; stdlib only).

A masked 7B token moves about 3.3 MB up and 6.2 MB down in 113 sequential round trips (docs/sdk/wan.md), so a path
is fast enough only if it has both a small round-trip time and several Gbit/s. This probe measures the two on the
real path, apart from the lane, the provider and the GPU:

    python net_probe.py serve --port 8445 --nonce-file nonce.hex [--seconds 300]      # on the provider's machine
    python net_probe.py client --host 203.0.113.7 --port 41235 --nonce-file nonce.hex --json out.json

``serve`` answers only connections that start with the 16-byte nonce (so a stranger who finds the port gets
nothing) and stops after ``--seconds``. ``client`` reports:

* ``down_mbit`` / ``up_mbit``: one connection, ``--bulk-mb`` each way; ``down4_mbit`` / ``up4_mbit``: four
  connections at once (a per-connection limit shows as 4 connections carrying more than one);
* ``exchanges``: for each ``(up bytes, down bytes)`` of ``EXCHANGES`` the p50 / p90 time of one request / reply on a
  warm connection with ``TCP_NODELAY`` (64 / 64: the path's round trip; the others: 7B's mean trip, its largest
  request and its largest decoder-layer reply);
* ``token_ms_7b``: 113 times the mean-trip exchange: what the path alone costs a 7B token, before the GPU and the
  client do anything.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import struct
import sys
import threading
import time
from pathlib import Path

NONCE_LEN = 16
#: (name, request bytes, reply bytes): the round trip; 7B's mean trip (3.3 MB up, 6.2 MB down over 113 trips); its
#: largest request (``down``: 74 KB up) and its largest decoder-layer reply (``gate_up``: 148 KB down).
EXCHANGES = (("rtt_64B", 64, 64), ("mean_trip_7b", 29_000, 55_000), ("down_7b", 74_000, 14_500),
             ("gate_up_7b", 14_500, 148_000))
CHUNK = os.urandom(1 << 16)


def _recv_exact(s: socket.socket, n: int) -> bool:
    buf = bytearray(min(n, 1 << 20))
    view = memoryview(buf)
    while n > 0:
        got = s.recv_into(view[: min(n, len(buf))])
        if got == 0:
            return False
        n -= got
    return True


def _send_n(s: socket.socket, n: int) -> None:
    view = memoryview(CHUNK)
    while n > 0:
        k = min(n, len(CHUNK))
        s.sendall(view[:k])
        n -= k


def _serve_one(conn: socket.socket, nonce: bytes) -> None:
    with conn:
        conn.settimeout(60)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            head = bytearray(NONCE_LEN + 25)
            view = memoryview(head)
            got = 0
            while got < len(head):
                k = conn.recv_into(view[got:])
                if k == 0:
                    return
                got += k
            if bytes(head[:NONCE_LEN]) != nonce:
                return
            mode, up, down, count = struct.unpack("!cQQQ", head[NONCE_LEN:])
            if max(up, down) > (4 << 30) or count > 100_000:
                return
            if mode == b"D":
                _send_n(conn, down)
            elif mode == b"U":
                if _recv_exact(conn, up):
                    conn.sendall(b"k")
            elif mode == b"P":
                for _ in range(count):
                    if not _recv_exact(conn, up):
                        return
                    _send_n(conn, down)
        except OSError:
            return


def serve(port: int, nonce: bytes, seconds: float, bind: str = "0.0.0.0") -> None:  # noqa: S104 - nonce-gated
    srv = socket.create_server((bind, port), backlog=64)
    srv.settimeout(1.0)
    end = time.monotonic() + seconds
    with srv:
        while time.monotonic() < end:
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            threading.Thread(target=_serve_one, args=(conn, nonce), daemon=True).start()


def _open(host: str, port: int, nonce: bytes, mode: bytes, up: int, down: int, count: int) -> socket.socket:
    s = socket.create_connection((host, port), timeout=60)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(nonce + struct.pack("!cQQQ", mode, up, down, count))
    return s


def _bulk(host: str, port: int, nonce: bytes, mode: bytes, n: int, streams: int) -> float:
    """Mbit/s of ``streams`` connections each moving ``n`` bytes (``D``: to here, ``U``: from here)."""
    socks = [_open(host, port, nonce, mode, n, n, 0) for _ in range(streams)]
    ok = [False] * streams

    def one(i: int) -> None:
        s = socks[i]
        if mode == b"D":
            ok[i] = _recv_exact(s, n)
        else:
            _send_n(s, n)
            ok[i] = _recv_exact(s, 1)

    t0 = time.perf_counter()
    ts = [threading.Thread(target=one, args=(i,)) for i in range(streams)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.perf_counter() - t0
    for s in socks:
        s.close()
    if not all(ok):
        raise OSError("a bulk stream ended early")
    return round(8e-6 * n * streams / dt, 1)


def _exchange(host: str, port: int, nonce: bytes, up: int, down: int, count: int) -> dict[str, float]:
    with _open(host, port, nonce, b"P", up, down, count) as s:
        xs = []
        for _ in range(count):
            t0 = time.perf_counter()
            _send_n(s, up)
            if not _recv_exact(s, down):
                raise OSError("the exchange ended early")
            xs.append((time.perf_counter() - t0) * 1e3)
    xs = sorted(xs[count // 10:])  # the first tenth warms the connection (the congestion window)
    q = statistics.quantiles(xs, n=10)
    return {"up_bytes": up, "down_bytes": down, "n": len(xs), "p50_ms": round(statistics.median(xs), 3),
            "p90_ms": round(q[8], 3), "mean_ms": round(statistics.fmean(xs), 3), "min_ms": round(xs[0], 3)}


def client(host: str, port: int, nonce: bytes, bulk_mb: int = 300, count: int = 400) -> dict[str, object]:
    n = bulk_mb << 20
    out: dict[str, object] = {"host": host, "port": port, "bulk_mb": bulk_mb}
    _bulk(host, port, nonce, b"D", 8 << 20, 1)  # warm the path
    for name, mode, streams in (("down_mbit", b"D", 1), ("up_mbit", b"U", 1), ("down4_mbit", b"D", 4),
                                ("up4_mbit", b"U", 4)):
        out[name] = _bulk(host, port, nonce, mode, n // streams if streams > 1 else n, streams)
    out["exchanges"] = {name: _exchange(host, port, nonce, up, down, count) for name, up, down in EXCHANGES}
    ex = out["exchanges"]["mean_trip_7b"]  # type: ignore[index]
    out["token_ms_7b"] = round(113 * float(ex["mean_ms"]), 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--seconds", type=float, default=300.0)
    c = sub.add_parser("client")
    c.add_argument("--host", required=True)
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--bulk-mb", type=int, default=300)
    c.add_argument("--count", type=int, default=400)
    c.add_argument("--json", default="")
    for p in (s, c):
        p.add_argument("--nonce-file", required=True, help="a file with the shared nonce in hex (16 bytes)")
    a = ap.parse_args(argv)
    nonce = bytes.fromhex(Path(a.nonce_file).read_text().strip())
    if len(nonce) != NONCE_LEN:
        raise SystemExit("the nonce is 16 bytes of hex")
    if a.cmd == "serve":
        serve(a.port, nonce, a.seconds)
        return 0
    res = client(a.host, a.port, nonce, a.bulk_mb, a.count)
    text = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
