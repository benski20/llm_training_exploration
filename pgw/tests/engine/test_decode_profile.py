"""The decode path's lap timer (``PGW_DECODE_PROFILE``, ``pgw.engine.decode_profile``): the laps cover the whole
wall time, the account adds up, and switching it on changes no byte and no logit."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import pytest
import torch

from pgw.core import native
from pgw.engine import InMemoryPack
from pgw.engine import decode_profile as dp
from tests.engine.test_decode_native import _Lane, _run, ref_native  # noqa: F401  (fixture)
from tests.engine.test_trip_engine import _same
from tests.engine.test_trip_native import store_template  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(not native.native_available("TripLease", "trip_prepare_into", "chunk_open_into"),
                                reason="pgw_fast native trip lease not built")


@pytest.fixture(autouse=True)
def _off_afterwards() -> object:
    yield
    dp.enable(False)
    dp.start()


def test_laps_cover_the_time_between_marks_and_split_by_pass_kind() -> None:
    dp.enable(True)
    dp.start()
    t0 = time.perf_counter_ns()
    dp.new_pass(40)  # a prompt pass: the first mark, nothing charged yet
    time.sleep(0.002)
    dp.lap("async_pass")
    dp.new_pass(1)  # the gap before a decode pass is that pass's
    time.sleep(0.001)
    dp.lap("driver_before_run")
    time.sleep(0.003)
    dp.lap("driver_run")
    dp.sub("driver_run.native_local", 1_000_000)
    dp.sub("driver_run.lane", 1_500_000)
    dp.lap("pass_python")
    total = (time.perf_counter_ns() - t0) / 1e6
    rep = dp.report()
    dec, pro = rep["decode"], rep["prompt"]
    assert (dec["passes"], pro["passes"]) == (1, 1)
    assert pro["wall_ms_per_pass"] >= 2.0 and "async_pass" in pro["client_parts_ms_per_pass"]
    assert dec["wall_ms_per_pass"] + pro["wall_ms_per_pass"] == pytest.approx(total, abs=0.5)
    assert dec["lane_ms_per_pass"] == pytest.approx(1.5)
    parts = dec["client_parts_ms_per_pass"]
    assert parts["driver_run.native_local"] == pytest.approx(1.0)
    assert parts["driver_run.unaccounted"] >= 0.4  # 3 ms of driver_run less the 2.5 ms it accounts for
    assert sum(parts.values()) == pytest.approx(dec["client_ms_per_pass"], abs=1e-3)
    assert dec["client_ms_per_pass"] + dec["lane_ms_per_pass"] == pytest.approx(dec["wall_ms_per_pass"], abs=1e-3)
    dp.enable(False)
    dp.lap("pass_python")  # off: the callers do not mark; a stray mark after a restart charges nothing
    assert dp.report()["decode"]["passes"] == 1


def test_driver_passes_are_accounted_and_nothing_changes(qwen_pack: InMemoryPack, store_template: Path,  # noqa: F811
                                                         monkeypatch: pytest.MonkeyPatch,
                                                         ref_native: dict[str, torch.Tensor]) -> None:  # noqa: F811
    from pgw.wire.lane import native_channel_class

    if native_channel_class() is None:
        pytest.skip("pgw_fast without the native lane channel")
    runs = []
    for on in (False, True):
        dp.enable(on)
        dp.start()
        with tempfile.TemporaryDirectory(prefix="pgwd") as d:
            lane = _Lane(qwen_pack, d)
            try:
                out, _, stats, (passes, snap) = _run(qwen_pack, store_template, monkeypatch, True, client=lane.client)
                rep = dp.report(lane.client)
                runs.append((lane.payloads(), [x.numpy().tobytes() for _, x in lane.local.received], stats))
            finally:
                lane.client.close()
        _same(ref_native, out)
        assert passes and snap["integrity_failures"] == 0
        dec = rep["decode"]
        if not on:
            assert dec["passes"] == 0 and not dec["calls_per_pass"]
            continue
        assert dec["passes"] >= len(passes)
        parts = dec["client_parts_ms_per_pass"]
        for label in ("pass_python", "driver_before_run", "driver_after_run", "driver_run.native_local",
                      "driver_run.around_lane_calls", "driver_run.unaccounted"):
            assert label in parts, label
        assert parts["driver_run.native_local"] > 0 and dec["lane_ms_per_pass"] > 0
        assert sum(parts.values()) == pytest.approx(dec["client_ms_per_pass"], abs=1e-2)
        assert dec["client_ms_per_pass"] + dec["lane_ms_per_pass"] == pytest.approx(dec["wall_ms_per_pass"], abs=1e-2)
        ch = rep["lane_channel_ms"]
        assert ch["trips"] > 0 and ch["send"] > 0 and ch["total"] >= ch["send"] + ch["wait_for_reply_header"]
        assert {"qkv", "o", "gate_up", "down"} <= set(rep["native_ms"])
    assert runs[0] == runs[1]  # the same bytes in the same order, the same noise statistics
