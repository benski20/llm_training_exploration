"""The home-like link used for network-shaped local tests: rate and delay are applied, bytes pass unchanged."""

from __future__ import annotations

import socket
import socketserver
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.shaped_link import ShapedLink


class _Echo(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        while True:
            data = self.request.recv(65536)
            if not data:
                return
            self.request.sendall(data)


def _server() -> socketserver.ThreadingTCPServer:
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Echo)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _roundtrip(port: int, payload: bytes) -> tuple[bytes, float]:
    t0 = time.monotonic()
    with socket.create_connection(("127.0.0.1", port)) as s:
        s.sendall(payload)
        s.shutdown(socket.SHUT_WR)
        got = b""
        while True:
            d = s.recv(65536)
            if not d:
                break
            got += d
    return got, time.monotonic() - t0


def test_bytes_pass_unchanged_and_delay_applies() -> None:
    srv = _server()
    try:
        with ShapedLink(srv.server_address, delay_ms=50) as port:
            got, dt = _roundtrip(port, b"hello")
        assert got == b"hello"
        assert dt >= 0.1  # one way each direction
    finally:
        srv.shutdown()


def test_uplink_rate_limits_and_counts() -> None:
    srv = _server()
    payload = bytes(range(256)) * 2048  # 512 KB
    try:
        link = ShapedLink(srv.server_address, up_mbps=8.0)  # 1 MB/s up, unlimited down
        with link as port:
            got, dt = _roundtrip(port, payload)
        assert got == payload
        assert dt >= 0.4  # ~0.5 s at 1 MB/s
        assert link.relay.bytes_up[0] == len(payload) and link.relay.bytes_down[0] == len(payload)
    finally:
        srv.shutdown()
