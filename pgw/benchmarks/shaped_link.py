"""A home-like network link for local tests: a TCP relay with a one-way delay and a rate limit per direction.

    python benchmarks/shaped_link.py --listen 127.0.0.1:9443 --target 127.0.0.1:8443 \
        --delay-ms 13 --up-mbps 20 --down-mbps 100

Point the client at ``--listen`` instead of the provider: every byte the client sends ("up") is paced to
``--up-mbps`` and every byte back ("down") to ``--down-mbps``, each delayed by ``--delay-ms`` (one way, so the round
trip gains twice that). TLS passes through untouched (the relay never terminates it), so certificate pinning still
works. :class:`ShapedLink` runs the same relay inside a test (``with ShapedLink(...) as port:``).

Why: the laptop's pks-v3 masks moved ~13 MB per mask and were network bound live, which no loopback test could
show (``research/plans/lessons-2026-11-30.md``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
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


class ShapedLink:
    """The relay on a background thread: ``with ShapedLink(("127.0.0.1", port), delay_ms=13, up_mbps=20) as p:``
    gives the local port to connect to; ``.relay.bytes_up[0]`` / ``bytes_down[0]`` count what crossed it."""

    def __init__(self, target: tuple[str, int], *, delay_ms: float = 0.0, up_mbps: float = 0.0,
                 down_mbps: float = 0.0, host: str = "127.0.0.1"):
        self.relay = Relay(target, delay_ms, up_mbps, down_mbps)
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

    def __enter__(self) -> int:
        self._thread = threading.Thread(target=self._run, name="shaped-link", daemon=True)
        self._thread.start()
        if not self._ready.wait(10.0):
            raise RuntimeError("shaped link did not start")
        return self.port

    def __exit__(self, *exc: Any) -> None:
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
    a = ap.parse_args(argv)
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
