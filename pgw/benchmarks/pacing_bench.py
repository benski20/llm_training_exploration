#!/usr/bin/env python3
# ruff: noqa: S602, S603, S607, S110, E501
"""Bufferbloat and upload pacing on an emulated home line (Linux network namespaces + tc; needs root).

Two namespaces, ``pgwc`` (the client) and ``pgwp`` (the provider), each with a TUN device; a user-space delay line
moves packets between them with ``--rtt-ms`` / 2 each way (this container has no ``netem``). The client TUN's egress
is the uplink, the provider's the downlink: each a kernel ``tbf`` shaper with a deep FIFO (``--queue-ms`` of buffer
at the link rate, the typical modem/CMTS). Or, with
``--policer``, the uplink is an ISP-style ingress policer (drops above the rate, small burst) instead of a shaper.

Workload: a lane-shaped trip loop (one TCP connection, TCP_NODELAY; per trip the client sends ``--up-kb`` and
waits for ``--down-kb``, the per-trip bytes of 7B fused2: 5.8 MB up / 10.8 MB down over 57 trips -> ~102 / ~190 KB),
plus a UDP echo probe every 10 ms on the same link: its RTT is what every other packet of the household sees, and
what a trip's own small messages see behind a standing queue.

Variants: no pacing (CUBIC, the default of Windows, macOS and most Linux), ``pgw.wire.pacing`` with
``PGW_LANE_PACE_UP_MBIT`` = the shaped uplink (kernel pacing at 0.95x) and the receive-window clamp, BBR alone.

    sudo python benchmarks/pacing_bench.py --up-mbit 20 --down-mbit 100 --rtt-ms 10 --queue-ms 300
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time

NS_C, NS_P = "pgwc", "pgwp"
IP_C, IP_P = "10.77.0.1", "10.77.0.2"
PORT, UPORT = 47011, 47012


def sh(cmd: str, check: bool = True) -> None:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}: {r.stderr.strip()}")


def teardown() -> None:
    for ns in (NS_C, NS_P):
        sh(f"ip netns del {ns}", check=False)


def setup(a: argparse.Namespace) -> None:
    """Namespaces (the TUN devices come from the delay line, :func:`delay_line`, a separate process)."""
    teardown()
    sh(f"ip netns add {NS_C}")
    sh(f"ip netns add {NS_P}")
    for ns in (NS_C, NS_P):
        sh(f"ip -n {ns} link set lo up")
        sh(f"ip netns exec {ns} sysctl -qw net.ipv4.tcp_slow_start_after_idle=0", check=False)


def shape(a: argparse.Namespace) -> None:
    """tbf (deep FIFO of ``--queue-ms`` at the rate) on each TUN's egress: the uplink on the client's, the downlink
    on the provider's. The kernel queues there; the delay line reads only what the shaper releases."""

    def shaper(ns: str, dev: str, mbit: float, qbytes: int | None = None) -> None:
        qbytes = qbytes or max(30_000, int(mbit * 1e6 / 8 * a.queue_ms / 1e3))
        sh(f"tc -n {ns} qdisc replace dev {dev} root tbf rate {mbit}mbit burst 15kb limit {qbytes}")

    for ns, dev, ip, peer in ((NS_C, "tc0", IP_C, IP_P), (NS_P, "tp0", IP_P, IP_C)):
        sh(f"ip -n {ns} addr add {ip} peer {peer} dev {dev}")
        sh(f"ip -n {ns} link set {dev} mtu 1500 txqueuelen 100000 up")
    # --policer: a shallow drop-tail uplink buffer of --policer-burst-kb (what an ISP policer or a small-buffer
    # switch does to a burst; this kernel has no tc police action)
    shaper(NS_C, "tc0", a.up_mbit, a.policer_burst_kb * 1000 if a.policer else None)
    shaper(NS_P, "tp0", a.down_mbit)


def _tun(ns: str, name: str) -> int:
    import fcntl

    fd_ns = os.open(f"/var/run/netns/{ns}", os.O_RDONLY)
    os.setns(fd_ns, os.CLONE_NEWNET)
    os.close(fd_ns)
    fd = os.open("/dev/net/tun", os.O_RDWR)
    fcntl.ioctl(fd, 0x400454CA, struct.pack("16sH", name.encode(), 0x0001 | 0x1000))  # TUNSETIFF, IFF_TUN|NO_PI
    return fd


def delay_line(a: argparse.Namespace) -> None:
    """User-space wire: packets the client's TUN releases appear at the provider's TUN ``rtt/2`` later, and back
    (constant delay, FIFO, no loss; the queueing is the kernel shapers')."""
    import collections

    fc = _tun(NS_C, "tc0")
    fp = _tun(NS_P, "tp0")
    half = a.rtt_ms / 2e3

    def pump(src: int, dst: int) -> None:
        q: collections.deque[tuple[float, bytes]] = collections.deque()
        cv = threading.Condition()

        def writer() -> None:
            while True:
                with cv:
                    while not q:
                        cv.wait()
                    due, pkt = q[0]
                d = due - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                with cv:
                    q.popleft()
                os.write(dst, pkt)

        threading.Thread(target=writer, daemon=True).start()
        while True:
            pkt = os.read(src, 65536)
            with cv:
                q.append((time.perf_counter() + half, pkt))
                cv.notify()

    threading.Thread(target=pump, args=(fc, fp), daemon=True).start()
    threading.Thread(target=pump, args=(fp, fc), daemon=True).start()
    print("ready", flush=True)
    while True:
        time.sleep(3600)


# ---- in-namespace roles ------------------------------------------------------------------------------
def serve(a: argparse.Namespace) -> None:
    us = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    us.bind((IP_P, UPORT))
    threading.Thread(target=lambda: [us.sendto(*us.recvfrom(64)) for _ in iter(int, 1)], daemon=True).start()
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((IP_P, PORT))
    ls.listen(4)
    print("ready", flush=True)
    while True:
        c, _ = ls.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, b"cubic")  # a stock provider sender
        threading.Thread(target=_serve_conn, args=(c,), daemon=True).start()


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    v = memoryview(buf)
    got = 0
    while got < n:
        k = s.recv_into(v[got:])
        if k == 0:
            raise ConnectionError("closed")
        got += k
    return bytes(buf)


def _serve_conn(c: socket.socket) -> None:
    try:
        while True:
            up, down = struct.unpack("!II", _recv_exact(c, 8))
            body = _recv_exact(c, up)
            # a deterministic reply derived from the request (the client checks it byte for byte)
            seed = sum(body[::4096]) & 0xFF
            c.sendall(bytes([seed]) * down)
    except (ConnectionError, OSError, struct.error):
        c.close()


def client(a: argparse.Namespace) -> None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    os.environ["PGW_LANE_CC"] = a.cc or "cubic"  # the baseline: CUBIC, whatever this host's default is
    from pgw.wire.pacing import Pacer, apply_pacing, pacing_settings

    s = socket.create_connection((IP_P, PORT))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    done = apply_pacing(s, pacing_settings())
    pacer = Pacer(done["userspace_pacing"]) if done.get("userspace_pacing") else None
    us = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    us.settimeout(2.0)
    rtts: list[float] = []
    stop = threading.Event()

    def probe() -> None:
        seq = 0
        while not stop.is_set():
            seq += 1
            t0 = time.perf_counter()
            us.sendto(struct.pack("!Q", seq), (IP_P, UPORT))
            try:
                while True:
                    d, _ = us.recvfrom(64)
                    if struct.unpack("!Q", d)[0] == seq:
                        break
                rtts.append((time.perf_counter() - t0) * 1e3)
            except TimeoutError:
                rtts.append(2000.0)
            time.sleep(0.01)

    # idle RTT first
    th = threading.Thread(target=probe, daemon=True)
    th.start()
    time.sleep(1.0)
    idle = list(rtts)
    rtts.clear()
    up, down = a.up_kb * 1000, a.down_kb * 1000
    trip_ms: list[float] = []
    ok = True
    t_end = time.monotonic() + a.seconds
    i = 0
    while time.monotonic() < t_end:
        body = bytes([(i * 7 + 3) & 0xFF]) * up  # varying content: timing must not depend on it
        msg = struct.pack("!II", up, down) + body
        t0 = time.perf_counter()
        if pacer is not None:
            pacer.sendall(s, msg)
        else:
            s.sendall(msg)
        rep = _recv_exact(s, down)
        trip_ms.append((time.perf_counter() - t0) * 1e3)
        ok &= rep == bytes([sum(body[::4096]) & 0xFF]) * down
        i += 1
    stop.set()
    th.join(3)
    info = {}
    try:
        info = {k: v for k, v in (x.split(":", 1) for x in subprocess.run(
            ["ss", "-tin", "dst", IP_P], capture_output=True, text=True).stdout.split() if ":" in x)
            if k in ("retrans", "cwnd", "rtt", "pacing_rate", "delivery_rate")}
    except Exception:
        pass
    q = statistics.quantiles

    def pct(xs: list[float], p: int) -> float:
        return q(xs, n=100)[p - 1] if len(xs) > 2 else (xs[0] if xs else float("nan"))

    print(json.dumps({"applied": done, "trips": len(trip_ms), "bytes_ok": ok,
                      "trip_ms_mean": statistics.mean(trip_ms), "trip_ms_p50": pct(trip_ms, 50),
                      "trip_ms_p95": pct(trip_ms, 95), "idle_rtt_ms_p50": pct(idle, 50),
                      "loaded_rtt_ms_p50": pct(rtts, 50), "loaded_rtt_ms_p95": pct(rtts, 95), "ss": info}))


def run(a: argparse.Namespace) -> None:
    me = os.path.abspath(__file__)
    base = [sys.executable, me, "--up-mbit", str(a.up_mbit), "--down-mbit", str(a.down_mbit), "--rtt-ms",
            str(a.rtt_ms), "--queue-ms", str(a.queue_ms), "--up-kb", str(a.up_kb), "--down-kb", str(a.down_kb), "--seconds", str(a.seconds)]
    variants = [
        ("cubic, no pacing", {}, ""),
        ("cubic + pacing (kernel, 0.95 x up) + rx clamp",
         {"PGW_LANE_PACE_UP_MBIT": str(a.up_mbit), "PGW_LANE_PACE_DOWN_MBIT": str(a.down_mbit),
          "PGW_LANE_RTT_MS": str(a.rtt_ms), "PGW_LANE_NOTSENT_LOWAT": "1"}, ""),
        ("cubic + user-space pacer (0.95 x up)",
         {"PGW_LANE_PACE_UP_MBIT": str(a.up_mbit), "PGW_LANE_PACE_USERSPACE": "1"}, ""),
        ("bbr, no explicit pacing", {}, "bbr"),
    ]
    results = []
    try:
        setup(a)
        wire = subprocess.Popen([*base, "--role", "wire"], stdout=subprocess.PIPE, text=True)
        assert wire.stdout is not None and wire.stdout.readline().strip() == "ready"
        shape(a)
        srv = subprocess.Popen(["ip", "netns", "exec", NS_P, *base, "--role", "serve"], stdout=subprocess.PIPE,
                               text=True)
        assert srv.stdout is not None and srv.stdout.readline().strip() == "ready"
        for name, env, cc in variants:
            e = {k: v for k, v in os.environ.items() if not k.startswith("PGW_LANE_")}
            e.update(env)
            cmd = ["ip", "netns", "exec", NS_C, *base, "--role", "client"] + (["--cc", cc] if cc else [])
            out = subprocess.run(cmd, env=e, capture_output=True, text=True, timeout=a.seconds + 30)
            line = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "{}"
            r = json.loads(line) if line.startswith("{") else {"error": out.stderr[-400:]}
            r["variant"] = name
            if "trip_ms_mean" in r:  # 7B fused2: 57 trips per pass (56 layer trips + head, same bytes per trip)
                r["tok_s_7b_fused2_est"] = 1e3 / (57 * r["trip_ms_mean"])
            results.append(r)
            print(json.dumps(r), flush=True)
        srv.kill()
        wire.kill()
    finally:
        teardown()
    print("\n| variant | trip ms mean / p95 | idle RTT | loaded RTT p50 / p95 | retrans | est. 7B tok/s | bytes ok |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        if "trip_ms_mean" not in r:
            print(f"| {r['variant']} | error | | | | | |")
            continue
        print(f"| {r['variant']} | {r['trip_ms_mean']:.1f} / {r['trip_ms_p95']:.1f} | {r['idle_rtt_ms_p50']:.1f} | "
              f"{r['loaded_rtt_ms_p50']:.1f} / {r['loaded_rtt_ms_p95']:.1f} | {r['ss'].get('retrans', '0')} | "
              f"{r['tok_s_7b_fused2_est']:.2f} | {r['bytes_ok']} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--role", choices=["run", "serve", "client", "wire"], default="run")
    ap.add_argument("--up-mbit", type=float, default=20)
    ap.add_argument("--down-mbit", type=float, default=100)
    ap.add_argument("--rtt-ms", type=float, default=10)
    ap.add_argument("--queue-ms", type=float, default=300)
    ap.add_argument("--policer", action="store_true")
    ap.add_argument("--policer-burst-kb", type=int, default=32)
    ap.add_argument("--up-kb", type=int, default=102)
    ap.add_argument("--down-kb", type=int, default=190)
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--cc", default="")
    a = ap.parse_args()
    {"run": run, "serve": serve, "client": client, "wire": delay_line}[a.role](a)


if __name__ == "__main__":
    main()
