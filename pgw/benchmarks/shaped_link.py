"""A home-like network link for local tests: a TCP relay with a one-way delay and a rate limit per direction.

    python benchmarks/shaped_link.py --listen 127.0.0.1:9443 --target 127.0.0.1:8443 \
        --delay-ms 13 --up-mbps 20 --down-mbps 100

Point the client at ``--listen`` instead of the provider: every byte the client sends ("up") is paced to
``--up-mbps`` and every byte back ("down") to ``--down-mbps``, each delayed by ``--delay-ms`` (one way, so the round
trip gains twice that). TLS passes through untouched (the relay never terminates it), so certificate pinning still
works. :class:`ShapedLink` runs the same relay inside a test (``with ShapedLink(...) as port:``).

``--precise`` (``ShapedLink(..., precise=True)`` runs it as a child process): the same link with threads and
busy-waited release times instead of asyncio timers, for data-centre paths (0.09 ms one way, 2 Gbit/s) where the
event loop's 1 ms timer granularity would swamp the link: every chunk leaves within a few microseconds of its due
time (serialisation at the direction's rate, then the one-way delay), at the cost of one busy core while bytes
are in flight. It is still a TCP relay (each side's kernel talks to the relay), so use it to compare exchanges
over the same link, not as an absolute model of a path's TCP behaviour.

Why: the laptop's pks-v3 masks moved ~13 MB per mask and were network bound live, which no loopback test could
show (``research/plans/lessons-2026-11-30.md``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import threading
import time
from typing import Any

CHUNK = 16384


class _Pacer:
    """A token bucket over bytes; ``rate_bps`` 0 means unlimited. One pacer per direction, shared by all
    connections (a household uplink is shared too)."""

    def __init__(self, rate_bps: float):
        self.rate = float(rate_bps)
        self.next_t = 0.0
        self.lock = asyncio.Lock()

    async def take(self, n: int) -> None:
        if self.rate <= 0:
            return
        async with self.lock:
            now = time.monotonic()
            start = max(now, self.next_t)
            self.next_t = start + n * 8.0 / self.rate
            wait = self.next_t - now
        if wait > 0:
            await asyncio.sleep(wait)


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, pacer: _Pacer, delay_s: float,
                counter: list[int]) -> None:
    q: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()

    async def deliver() -> None:
        while True:
            due, data = await q.get()
            if not data:
                break
            dt = due - time.monotonic()
            if dt > 0:
                await asyncio.sleep(dt)
            writer.write(data)
            await writer.drain()
        with contextlib.suppress(Exception):
            writer.write_eof()

    task = asyncio.create_task(deliver())
    try:
        while True:
            data = await reader.read(CHUNK)
            if not data:
                break
            await pacer.take(len(data))  # serialisation on the link, then propagation
            counter[0] += len(data)
            await q.put((time.monotonic() + delay_s, data))
    finally:
        await q.put((0.0, b""))
        with contextlib.suppress(Exception):
            await task


class Relay:
    def __init__(self, target: tuple[str, int], delay_ms: float, up_mbps: float, down_mbps: float):
        self.target = target
        self.delay_s = delay_ms / 1000.0
        self.up = _Pacer(up_mbps * 1e6)
        self.down = _Pacer(down_mbps * 1e6)
        self.bytes_up = [0]
        self.bytes_down = [0]

    async def handle(self, cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        try:
            sr, sw = await asyncio.open_connection(*self.target)
        except OSError:
            cw.close()
            return
        await asyncio.gather(_pipe(cr, sw, self.up, self.delay_s, self.bytes_up),
                             _pipe(sr, cw, self.down, self.delay_s, self.bytes_down), return_exceptions=True)
        for w in (sw, cw):
            with contextlib.suppress(Exception):
                w.close()


class _PreciseDirection:
    """Serialisation clock of one direction of the precise relay, shared by its connections."""

    def __init__(self, rate_bps: float):
        self.rate = float(rate_bps)
        self.free_at = 0.0  # when the link has serialised everything accepted so far
        self.lock = threading.Lock()
        self.bytes = 0

    def accept(self, n: int, arrived: float) -> float:
        """The time the last of ``n`` bytes that reached the link at ``arrived`` has been serialised."""
        with self.lock:
            start = max(arrived, self.free_at)
            self.free_at = start + (n * 8.0 / self.rate if self.rate > 0 else 0.0)
            self.bytes += n
            return self.free_at


def _wait_until(due: float) -> None:
    """Sleep until shortly before ``due`` (perf_counter time), then spin: a few microseconds of error."""
    while True:
        left = due - time.perf_counter()
        if left <= 0:
            return
        if left > 300e-6:
            time.sleep(left - 200e-6)
        else:
            time.sleep(0)  # yields the GIL to the other direction's thread


def _precise_pipe(src: socket.socket, dst: socket.socket, link: _PreciseDirection, delay_s: float,
                  flow: _PreciseDirection | None = None) -> None:
    buf = bytearray(CHUNK)
    view = memoryview(buf)
    queued_behind: float | None = None  # serialisation end of the previous chunk when more was already waiting
    try:
        while True:
            n = src.recv_into(view)
            if n == 0:
                break
            # bytes that were already waiting when the previous chunk left arrived while the link was busy:
            # they queue right behind it (the sender is faster than the link), not after its propagation delay
            arrived = time.perf_counter() if queued_behind is None else queued_behind
            done = link.accept(n, arrived)
            if flow is not None:  # this connection's own limit under the shared one: the later of the two
                done = max(done, flow.accept(n, arrived))
            _wait_until(done + delay_s)
            dst.sendall(view[:n])
            try:
                waiting = src.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            except (BlockingIOError, InterruptedError):
                queued_behind = None
            else:
                queued_behind = done if waiting else None
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            dst.shutdown(socket.SHUT_WR)


class PreciseRelay:
    """The threaded relay behind ``--precise``: two threads per connection, release times busy-waited."""

    def __init__(self, target: tuple[str, int], delay_ms: float, up_mbps: float, down_mbps: float,
                 flow_up_mbps: float = 0.0, flow_down_mbps: float = 0.0):
        self.target = target
        self.delay_s = delay_ms / 1000.0
        self.up = _PreciseDirection(up_mbps * 1e6)
        self.down = _PreciseDirection(down_mbps * 1e6)
        #: per-connection limits (0 = none): a path that carries more over several connections than over one
        self.flow_up, self.flow_down = flow_up_mbps * 1e6, flow_down_mbps * 1e6

    def handle(self, client: socket.socket) -> None:
        try:
            server = socket.create_connection(self.target, timeout=10.0)
        except OSError:
            client.close()
            return
        server.settimeout(None)
        for s in (client, server):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        fd = _PreciseDirection(self.flow_down) if self.flow_down > 0 else None
        fu = _PreciseDirection(self.flow_up) if self.flow_up > 0 else None
        t = threading.Thread(target=_precise_pipe, args=(server, client, self.down, self.delay_s, fd), daemon=True)
        t.start()
        _precise_pipe(client, server, self.up, self.delay_s, fu)
        t.join()
        for s in (client, server):
            with contextlib.suppress(OSError):
                s.close()

    def serve(self, listener: socket.socket) -> None:
        while True:
            try:
                client, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=self.handle, args=(client,), daemon=True).start()


def _precise_main(target: tuple[str, int], listen: tuple[str, int], delay_ms: float, up_mbps: float,
                  down_mbps: float, flow_up_mbps: float = 0.0, flow_down_mbps: float = 0.0) -> None:
    """Child process of ``ShapedLink(precise=True)`` and ``--precise``: prints ``{"port": n}``, then relays until
    stdin closes; a line on stdin is answered with the byte counters."""
    sys.setswitchinterval(1e-4)
    relay = PreciseRelay(target, delay_ms, up_mbps, down_mbps, flow_up_mbps, flow_down_mbps)
    listener = socket.create_server(listen)
    print(json.dumps({"port": listener.getsockname()[1]}), flush=True)
    threading.Thread(target=relay.serve, args=(listener,), daemon=True).start()
    for _line in sys.stdin:
        print(json.dumps({"bytes_up": relay.up.bytes, "bytes_down": relay.down.bytes}), flush=True)
    listener.close()


class ShapedLink:
    """The relay on a background thread: ``with ShapedLink(("127.0.0.1", port), delay_ms=13, up_mbps=20) as p:``
    gives the local port to connect to; ``.relay.bytes_up[0]`` / ``bytes_down[0]`` count what crossed it.

    ``precise=True``: the threaded, busy-waiting relay in a child process (module docstring), for links whose
    delay or per-chunk serialisation time is far below a millisecond; ``counters()`` gives the bytes of either."""

    def __init__(self, target: tuple[str, int], *, delay_ms: float = 0.0, up_mbps: float = 0.0,
                 down_mbps: float = 0.0, host: str = "127.0.0.1", precise: bool = False,
                 flow_up_mbps: float = 0.0, flow_down_mbps: float = 0.0):
        self.relay = Relay(target, delay_ms, up_mbps, down_mbps)
        self.precise = precise
        if (flow_up_mbps or flow_down_mbps) and not precise:
            raise ValueError("per-connection limits need precise=True")
        self._flow = (flow_up_mbps, flow_down_mbps)
        self._proc: subprocess.Popen[str] | None = None
        self.host = host
        self.port = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._server: Any = None

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        # the pacers' locks belong to this loop
        self.relay.up.lock = asyncio.Lock()
        self.relay.down.lock = asyncio.Lock()
        self._server = loop.run_until_complete(asyncio.start_server(self.relay.handle, self.host, 0))
        self.port = self._server.sockets[0].getsockname()[1]
        self._ready.set()
        loop.run_forever()
        self._server.close()
        loop.run_until_complete(self._server.wait_closed())
        loop.close()

    def counters(self) -> tuple[int, int]:
        """Bytes relayed so far, ``(up, down)``."""
        if self._proc is None:
            return self.relay.bytes_up[0], self.relay.bytes_down[0]
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write("\n")
        self._proc.stdin.flush()
        c = json.loads(self._proc.stdout.readline())
        return int(c["bytes_up"]), int(c["bytes_down"])

    def __enter__(self) -> int:
        if self.precise:
            r = self.relay
            cmd = [sys.executable, __file__, "--precise", "--listen", f"{self.host}:0",
                   "--target", f"{r.target[0]}:{r.target[1]}", "--delay-ms", str(r.delay_s * 1e3),
                   "--up-mbps", str(r.up.rate / 1e6), "--down-mbps", str(r.down.rate / 1e6),
                   "--flow-up-mbps", str(self._flow[0]), "--flow-down-mbps", str(self._flow[1])]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603
            assert self._proc.stdout is not None
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("precise shaped link did not start")
            self.port = int(json.loads(line)["port"])
            return self.port
        self._thread = threading.Thread(target=self._run, name="shaped-link", daemon=True)
        self._thread.start()
        if not self._ready.wait(10.0):
            raise RuntimeError("shaped link did not start")
        return self.port

    def __exit__(self, *exc: Any) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                with contextlib.suppress(OSError):
                    self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            self._proc = None
            return
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(10.0)


def _hostport(s: str) -> tuple[str, int]:
    host, _, port = s.rpartition(":")
    return host or "127.0.0.1", int(port)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--listen", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--delay-ms", type=float, default=13.0, help="one way (the round trip gains twice this)")
    ap.add_argument("--up-mbps", type=float, default=20.0, help="client to provider, Mbit/s (0: unlimited)")
    ap.add_argument("--down-mbps", type=float, default=100.0, help="provider to client, Mbit/s (0: unlimited)")
    ap.add_argument("--precise", action="store_true",
                    help="threaded relay with busy-waited release times (sub-millisecond links); prints the port "
                         "as JSON and runs until stdin closes")
    ap.add_argument("--flow-up-mbps", type=float, default=0.0,
                    help="--precise: limit per connection, client to provider (0: none)")
    ap.add_argument("--flow-down-mbps", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.precise:
        _precise_main(_hostport(a.target), _hostport(a.listen), a.delay_ms, a.up_mbps, a.down_mbps,
                      a.flow_up_mbps, a.flow_down_mbps)
        return
    relay = Relay(_hostport(a.target), a.delay_ms, a.up_mbps, a.down_mbps)

    async def serve() -> None:
        relay.up.lock = asyncio.Lock()
        relay.down.lock = asyncio.Lock()
        host, port = _hostport(a.listen)
        server = await asyncio.start_server(relay.handle, host, port)
        print(f"shaped link {a.listen} -> {a.target}: {a.delay_ms} ms one way, up {a.up_mbps} / down "
              f"{a.down_mbps} Mbit/s", flush=True)
        async with server:
            await server.serve_forever()

    asyncio.run(serve())


if __name__ == "__main__":
    main()
