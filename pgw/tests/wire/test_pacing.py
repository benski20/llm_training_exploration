"""Opt-in upload pacing and queue-friendly socket options (pgw.wire.pacing): settings from the environment only,
the same bytes on the wire, and a send schedule that depends on the byte count and the configured rate only."""

from __future__ import annotations

import socket
import sys
import threading

import pytest

from pgw.wire import pacing as P

_ENV = ("PGW_LANE_PACE_UP_MBIT", "PGW_LANE_PACE_FRACTION", "PGW_LANE_PACE_DOWN_MBIT", "PGW_LANE_RTT_MS",
        "PGW_LANE_CC", "PGW_LANE_NOTSENT_LOWAT", "PGW_LANE_PACE_USERSPACE")


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)


def _pair() -> tuple[socket.socket, socket.socket, socket.socket]:
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.create_connection(srv.getsockname())
    a, _ = srv.accept()
    return srv, c, a


def test_default_is_off() -> None:
    s = P.pacing_settings()
    assert not s.active and s.env() == {}
    srv, c, a = _pair()
    try:
        assert P.apply_pacing(c) == {} and P.pacer_for(c) is None
    finally:
        for x in (srv, c, a):
            x.close()


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_LANE_PACE_UP_MBIT", "40")
    monkeypatch.setenv("PGW_LANE_PACE_DOWN_MBIT", "500")
    monkeypatch.setenv("PGW_LANE_RTT_MS", "10")
    monkeypatch.setenv("PGW_LANE_CC", "BBR")
    monkeypatch.setenv("PGW_LANE_NOTSENT_LOWAT", "1")
    s = P.pacing_settings()
    assert s.pace_bytes_per_s == int(40e6 * 0.95 / 8)
    assert s.window_clamp == int(2 * 500e6 / 8 * 0.010)  # 2 x BDP
    assert s.cc == "bbr" and s.notsent_lowat == 128 << 10
    assert P.PacingSettings(**{**s.__dict__}).env()["PGW_LANE_PACE_UP_MBIT"] == "40"
    # junk and hostile values are ignored or clamped
    monkeypatch.setenv("PGW_LANE_PACE_UP_MBIT", "nan")
    monkeypatch.setenv("PGW_LANE_CC", "bbr; rm -rf /")
    monkeypatch.setenv("PGW_LANE_PACE_FRACTION", "7")
    monkeypatch.setenv("PGW_LANE_RTT_MS", "0.001")
    s = P.pacing_settings()
    assert s.up_mbit is None and s.cc is None and s.fraction == 1.0
    assert s.window_clamp == 256 << 10  # floor


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux socket options")
def test_apply_sets_kernel_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_LANE_PACE_UP_MBIT", "80")
    monkeypatch.setenv("PGW_LANE_PACE_DOWN_MBIT", "1000")
    monkeypatch.setenv("PGW_LANE_RTT_MS", "4")
    monkeypatch.setenv("PGW_LANE_NOTSENT_LOWAT", "65536")
    monkeypatch.setenv("PGW_LANE_CC", "auto")
    srv, c, a = _pair()
    try:
        done = P.apply_pacing(c)
        rate = int(80e6 * 0.95 / 8)
        assert done.get("kernel_pacing") == rate
        assert c.getsockopt(socket.SOL_SOCKET, P.SO_MAX_PACING_RATE) == rate
        assert c.getsockopt(socket.IPPROTO_TCP, P.TCP_NOTSENT_LOWAT) == 65536
        assert done.get("window_clamp") == 1_000_000
        if "bbr" in P.available_cc() or "prague" in P.available_cc():
            got = c.getsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, 16).rstrip(b"\x00").decode()
            assert got == done["cc"] and got in ("bbr", "prague")
        c.sendall(b"same bytes")
        assert a.recv(64) == b"same bytes"
        # a congestion control the kernel lacks is skipped silently
        monkeypatch.setenv("PGW_LANE_CC", "nosuchcc")
        assert "cc" not in P.apply_pacing(c)
        monkeypatch.setenv("PGW_LANE_PACE_USERSPACE", "1")
        assert isinstance(P.pacer_for(c), P.Pacer)
    finally:
        for x in (srv, c, a):
            x.close()


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, d: float) -> None:
        self.slept.append(d)
        self.t += d


class _Sink:
    def __init__(self) -> None:
        self.data = bytearray()
        self.calls: list[int] = []

    def sendall(self, b: memoryview) -> None:
        self.data += b
        self.calls.append(len(b))


@pytest.mark.parametrize("fill", [0x00, 0xFF, None])
def test_pacer_schedule_depends_on_length_and_rate_only(fill: int | None) -> None:
    import os

    n = 1_000_003
    data = os.urandom(n) if fill is None else bytes([fill]) * n
    clk = _Clock()
    p = P.Pacer(10_000_000, clock=clk.now, sleep=clk.sleep)
    sink = _Sink()
    p.sendall(sink, data)
    assert bytes(sink.data) == data  # the same bytes, in order
    assert sink.calls[0] == p.chunk == 20_000 and sum(sink.calls) == n
    # the schedule is the same for every content: (slices - 1) waits of chunk / rate, total ~ n / rate
    assert clk.slept == pytest.approx([p.chunk / p.rate] * (len(sink.calls) - 1))
    assert clk.t == pytest.approx((n - sink.calls[-1]) / p.rate)


def test_pacer_real_socket_rate() -> None:
    srv, c, a = _pair()
    got = bytearray()

    def rx() -> None:
        while len(got) < 400_000:
            b = a.recv(65536)
            if not b:
                break
            got.extend(b)

    th = threading.Thread(target=rx)
    th.start()
    import time

    data = bytes(range(256)) * 1563  # 400_128 bytes
    t0 = time.perf_counter()
    P.Pacer(4_000_000).sendall(c, data)  # 4 MB/s -> ~0.1 s
    dt = time.perf_counter() - t0
    th.join(5)
    try:
        assert bytes(got[: len(data)]) == data[: len(got)] and len(got) >= 400_000
        assert 0.08 < dt < 1.0
    finally:
        for x in (srv, c, a):
            x.close()


def test_pacer_rejects_zero_rate() -> None:
    with pytest.raises(ValueError):
        P.Pacer(0)
