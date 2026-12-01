#!/usr/bin/env python3
"""Time of one request / reply exchange on plain TCP against its size, with socket options to toggle (stdlib only).

The lane path test at 32B sizes showed that an exchange of 20 KB up and 25 KB down costs about 110 us more than a
64-byte one, while 608 KB adds only 310 us: a fixed cost per multi-segment exchange. This probe measures the
exchange alone so that kernel and NIC settings can be toggled around it (``jobs/nettoggle.sh``):

    xchg_probe.py serve --port 8446 --nonce-file nonce.hex [--seconds 3600]
    xchg_probe.py client --host 10.0.0.5 --port 8446 --nonce-file nonce.hex --sizes 64,1000,20480:25600 \
        [--count 800] [--stub-us 158] [--gap-us 308] [--no-spin] [--no-server-spin] [--quickack] [--busy-poll 50]
        [--sockbuf 4194304] [--label base] [--out file.jsonl]

``--sizes``: ``N`` (N bytes each way) or ``UP:DOWN``. The client sends the request in one ``send`` call where the
kernel takes it, then reads the reply (polling without sleeping unless ``--no-spin``). The server reads the request
(polling unless ``--no-server-spin``), busy-waits ``--stub-us`` (the GPU's time) and writes the reply in one call.
``--gap-us``: the client busy-waits that long between exchanges (its own work between two trips). ``--quickack``
sets ``TCP_QUICKACK`` after every read on both ends; ``--busy-poll`` sets ``SO_BUSY_POLL`` on both sockets (root).
The server answers only connections that start with the 16-byte nonce.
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
HEAD = struct.Struct("!QQQIIII")  # up, down, count, flags, stub us, sockbuf, busy poll us
F_SPIN, F_QUICKACK = 1, 2
SO_BUSY_POLL = getattr(socket, "SO_BUSY_POLL", 46)
PAYLOAD = os.urandom(1 << 20)


def _setup(s: socket.socket, sockbuf: int, busy_poll: int) -> None:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    if sockbuf:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sockbuf)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, sockbuf)
    if busy_poll:
        s.setsockopt(socket.SOL_SOCKET, SO_BUSY_POLL, busy_poll)


def _recv(s: socket.socket, view: memoryview, n: int, spin: bool, quickack: bool) -> bool:
    got = 0
    flags = socket.MSG_DONTWAIT if spin else 0
    while got < n:
        try:
            k = s.recv_into(view[got:n], 0, flags)
        except (BlockingIOError, InterruptedError):
            continue
        if k == 0:
            return False
        got += k
        if quickack:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
    return True


def _send(s: socket.socket, n: int) -> None:
    view = memoryview(PAYLOAD)[:n]
    sent = 0
    while sent < n:
        try:
            sent += s.send(view[sent:])
        except (BlockingIOError, InterruptedError):
            continue


def _serve_one(conn: socket.socket, nonce: bytes) -> None:
    with conn:
        conn.settimeout(120)
        try:
            head = bytearray(NONCE_LEN + HEAD.size)
            if not _recv(conn, memoryview(head), len(head), False, False) or bytes(head[:NONCE_LEN]) != nonce:
                return
            up, down, count, flags, stub_us, sockbuf, busy_poll = HEAD.unpack(head[NONCE_LEN:])
            if max(up, down) > len(PAYLOAD) or count > 200_000:
                return
            _setup(conn, sockbuf, busy_poll)
            buf = memoryview(bytearray(max(up, 1)))
            spin, quick = bool(flags & F_SPIN), bool(flags & F_QUICKACK)
            for _ in range(count):
                if not _recv(conn, buf, up, spin, quick):
                    return
                if stub_us:
                    end = time.perf_counter_ns() + stub_us * 1000
                    while time.perf_counter_ns() < end:
                        pass
                _send(conn, down)
        except OSError:
            return


def serve(port: int, nonce: bytes, seconds: float) -> None:
    srv = socket.create_server(("0.0.0.0", port), backlog=16)  # noqa: S104 - nonce-gated, private subnet
    srv.settimeout(1.0)
    end = time.monotonic() + seconds
    with srv:
        while time.monotonic() < end:
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            threading.Thread(target=_serve_one, args=(conn, nonce), daemon=True).start()


def exchange(a: argparse.Namespace, nonce: bytes, up: int, down: int) -> dict[str, object]:
    s = socket.create_connection((a.host, a.port), timeout=120)
    with s:
        flags = (0 if a.no_server_spin else F_SPIN) | (F_QUICKACK if a.quickack else 0)
        _setup(s, a.sockbuf, a.busy_poll)
        s.sendall(nonce + HEAD.pack(up, down, a.count, flags, a.stub_us, a.sockbuf, a.busy_poll))
        buf = memoryview(bytearray(max(down, 1)))
        xs = []
        spin = not a.no_spin
        for _ in range(a.count):
            t0 = time.perf_counter_ns()
            _send(s, up)
            if not _recv(s, buf, down, spin, a.quickack):
                raise OSError("the exchange ended early")
            t1 = time.perf_counter_ns()
            xs.append((t1 - t0) / 1e3 - a.stub_us)
            if a.gap_us:
                end = t1 + int(a.gap_us * 1000)
                while time.perf_counter_ns() < end:
                    pass
    xs = sorted(xs[a.count // 10:])
    q = statistics.quantiles(xs, n=10)
    return {"label": a.label, "up": up, "down": down, "n": len(xs), "stub_us": a.stub_us, "gap_us": a.gap_us,
            "p10_us": round(q[0], 1), "p50_us": round(statistics.median(xs), 1),
            "mean_us": round(statistics.fmean(xs), 1), "p90_us": round(q[8], 1), "spin": spin,
            "server_spin": not a.no_server_spin, "quickack": a.quickack,
            "busy_poll": a.busy_poll, "sockbuf": a.sockbuf}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--seconds", type=float, default=3600.0)
    c = sub.add_parser("client")
    c.add_argument("--host", required=True)
    c.add_argument("--sizes", default="64,1000,1400,3000,9000,18000,36000,72000")
    c.add_argument("--count", type=int, default=800)
    c.add_argument("--stub-us", type=int, default=0)
    c.add_argument("--gap-us", type=float, default=0.0)
    c.add_argument("--no-spin", action="store_true")
    c.add_argument("--no-server-spin", action="store_true")
    c.add_argument("--quickack", action="store_true")
    c.add_argument("--busy-poll", type=int, default=0)
    c.add_argument("--sockbuf", type=int, default=0)
    c.add_argument("--label", default="")
    c.add_argument("--out", default="")
    for p in (s, c):
        p.add_argument("--port", type=int, required=True)
        p.add_argument("--nonce-file", required=True)
    a = ap.parse_args(argv)
    nonce = bytes.fromhex(Path(a.nonce_file).read_text().strip())
    if len(nonce) != NONCE_LEN:
        raise SystemExit("the nonce is 16 bytes of hex")
    if a.cmd == "serve":
        serve(a.port, nonce, a.seconds)
        return 0
    rows = []
    for item in a.sizes.split(","):
        up, _, down = item.partition(":")
        rows.append(exchange(a, nonce, int(up), int(down or up)))
    print(f"{a.label:<26} " + "  ".join(f"{r['up']}:{r['down']}={r['p50_us']:.0f}" for r in rows), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
