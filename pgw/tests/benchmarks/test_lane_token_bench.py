"""``benchmarks/lane_token_bench.py``: one token's round trips over the real lane at 7B message sizes."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

import lane_token_bench as ltb  # noqa: E402


def test_token_messages_are_the_7b_schedule() -> None:
    lins = ltb.token_linears()
    assert len(lins) == 113 and lins[-1][0] == "lm_head"
    up, down = ltb.token_bytes()
    assert (up // 113, down // 113) == (29560, 54607)  # the live run's 29 KB up, 55 KB down per round trip
    assert ltb.token_bytes(3) == (3 * up, 3 * down)
    assert ltb.stripe_sizes(10, 3) == [4, 3, 3] and sum(ltb.stripe_sizes(151552, 4)) == 151552


def test_split_adds_up() -> None:
    res = {"tls": {"trip_us": 750.0, "compute_us": 100.2}, "plain": {"trip_us": 715.0}, "ping": {"trip_us": 255.0}}
    s = ltb.split(res, 100, 162.0)
    assert s == {"gpu_us": 100.2, "round_trip_us": 255.0, "bytes_us": 360.0, "lane_beyond_plain_us": 35.0,
                 "client_gap_us": 162.0, "trip_us": 912.0, "plain_trip_us": 715.0}


def test_fit_line_and_size_sweep() -> None:
    """``--sweep``: the line through (KB, microseconds) and one sweep of the plain exchange on loopback."""
    a, b = ltb.fit_line([(16.0, 13.0), (32.0, 21.0), (64.0, 37.0)])
    assert abs(a - 5.0) < 1e-9 and abs(b - 0.5) < 1e-9
    assert ltb.fit_line([(1.0, 2.0)]) == (2.0, 0.0)
    listener = socket.create_server(("127.0.0.1", 0))

    def accept() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=ltb._plain_serve, args=(conn, 0.0), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    try:
        res = ltb.sweep("127.0.0.1", listener.getsockname()[1], 50, count=5, sizes=(64, 16384, 65536, 262144))
    finally:
        listener.close()
    for direction in ("up", "down"):
        d = res[direction]
        assert set(d["us"]) == {"64", "16384", "65536", "262144"} and d["over_64B_us"]["64"] == 0.0
        assert all(v > 0 for v in d["us"].values())
        assert isinstance(d["fixed_us"], float) and isinstance(d["us_per_kb"], float)


@pytest.mark.parametrize("stripes", [1, 2, 3])
def test_plain_exchange_over_several_connections(stripes: int) -> None:
    """The plain exchange (the bench's baseline) completes every message whole, over one connection or cut
    over several."""
    listener = socket.create_server(("127.0.0.1", 0))

    def accept() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=ltb._plain_serve, args=(conn, 0.0), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    try:
        pl = ltb._Plain("127.0.0.1", listener.getsockname()[1], 50, 0, stripes)
        try:
            for nbody, nreply in [(14336, 18432), (75776, 14336), (14336, 608256), (0, 0), (7, 5)]:
                out = memoryview(bytearray(b"\x01" * nreply))
                pl.trip(os.urandom(nbody), out, 0)
                assert bytes(out) == bytes(nreply)  # the whole reply arrived (the stand-in answers zeros)
        finally:
            pl.close()
    finally:
        listener.close()


@pytest.mark.parametrize("lane_stripes", [1, 3])
def test_one_token_over_loopback(lane_stripes: int) -> None:
    """The bench end to end on loopback with a 2-layer token: the real lane on both ends, the split printed;
    with ``--lane-stripes`` the lane session runs over several connections and the larger bodies are cut."""
    fast = pytest.importorskip("pgw_fast")
    if not hasattr(fast, "LaneService") or not hasattr(fast.TripChannel, "connect_service_tls"):
        pytest.skip("pgw_fast without the TCP+TLS trip lane")
    if lane_stripes > 1 and not hasattr(fast.TripChannel, "stripes"):
        pytest.skip("pgw_fast without lane striping")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "lane_token_bench.py"), "--link", "loopback",  # noqa: S603
                          "--layers", "2", "--tokens", "2", "--warm-tokens", "1", "--repeat", "1", "--stub-us", "50",
                          "--lane-stripes", str(lane_stripes)],
                         capture_output=True, text=True, timeout=300, env=env, check=True)
    summary = json.loads(out.stdout[out.stdout.index("{\n"):])
    entry = summary["links"]["loopback"]
    assert summary["lane_stripes"] == lane_stripes
    # of the 9 trips, the 76 KB request (down) and the 152 KB and 608 KB replies (gate_up, head) reach the threshold
    tls = entry["median"]["tls"]
    assert (tls["striped_up_frac"], tls["striped_down_frac"]) == ((0.222, 0.333) if lane_stripes > 1 else (0.0, 0.0))
    assert summary["trips"] == 9 and summary["mean_up_bytes"] > 20000
    s = entry["split_us"]
    assert s["gpu_us"] >= 45  # the stand-in's device time (50 us busy wait), as the provider reports it
    assert s["round_trip_us"] > 0 and s["plain_trip_us"] > s["gpu_us"]
    # the parts add up to the trip; the bytes are taken net of the configured 50 us, the device time is the one
    # the provider reported (a loaded host reports a few microseconds more)
    assert abs(50 + s["round_trip_us"] + s["bytes_us"] + s["lane_beyond_plain_us"]
               - (s["trip_us"] - s["client_gap_us"])) < 1.0
    assert set(entry["median"]["tls"]["kind_us"]) == {"qkv", "o", "gate_up", "down", "lm_head"}
    assert "body_blocked_frac" in entry["median"]["tls"]

