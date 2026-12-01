"""Request-aware pacing of the factory (:mod:`pgw.factory.pacing`): the directive files, the gate between two
weight chunks of a segment, bit-identical segments whatever the pacing, write-once commits, and the scheduler's
rate that a paced segment does not distort."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core import RING_K40_A12
from pgw.factory import FactoryScheduler, FactorySettings, FactoryState, MaskGenerator, Throttle
from pgw.factory.governor import FactoryStopped
from pgw.factory.pacing import (
    Directive,
    YieldGate,
    attach_gate,
    clear_directive,
    read_directive,
    read_stats,
    share_of,
    write_directive,
)

from .conftest import FakeMaskStore, FakePack, reference_segment

SEED = bytes(range(32))


# ---- the channel -----------------------------------------------------------------------------------------------
def test_directives_combine_to_the_most_production_and_expire(tmp_path: Path) -> None:
    d = tmp_path / "yield"
    assert read_directive(d) is None  # no directory: no request, full rate
    write_directive(d, 0, pid=11, mode="pause")
    assert read_directive(d) == Directive(0, 1)
    write_directive(d, 3, pid=12)
    assert read_directive(d) == Directive(3, 2)  # the most any process asks for
    write_directive(d, None, pid=13)
    assert read_directive(d) == Directive(None, 3)  # one needs the factory at full rate
    clear_directive(d, pid=13)
    clear_directive(d, pid=12)
    assert read_directive(d) == Directive(0, 1)
    # a writer that stopped refreshing (a crash, a stuck process) is obeyed only until its expiry
    assert read_directive(d, now=time.time() + 10.0) is None
    write_directive(d, 0, pid=11, ttl_s=-100.0)  # long expired: removed by the reader
    assert read_directive(d) is None and not (d / "11.json").exists()
    # junk, a file from the far future and the gates' own counters are never obeyed
    (d / "junk.json").write_text("{not json")
    (d / "99.json").write_text(json.dumps({"threads": 0, "until": time.time() + 3600}))
    (d / "stats-w0.json").write_text(json.dumps({"threads": 0, "until": time.time() + 1}))
    assert read_directive(d) is None
    clear_directive(d, pid=4242)  # nothing there: no error


def test_thread_budget_is_dealt_over_the_fleet() -> None:
    assert share_of(None, 0, 1, 12) == 12 and share_of(0, 0, 1, 12) == 0 and share_of(5, 0, 1, 12) == 5
    assert share_of(40, 0, 1, 12) == 12  # never more than its own
    assert [share_of(5, k, 4, 3) for k in range(4)] == [2, 1, 1, 1]
    assert [share_of(2, k, 4, 3) for k in range(4)] == [1, 1, 0, 0]  # the others pause
    assert [share_of(0, k, 4, 3) for k in range(4)] == [0, 0, 0, 0]


def test_gate_pauses_until_released_and_counts(tmp_path: Path) -> None:
    d = tmp_path / "yield"
    threads: list[int] = []
    gate = YieldGate(d, full_threads=8, set_threads=threads.append, poll_s=0.005)
    assert gate.pace(0.1, 1.0) == 0.0 and threads == []  # no request: nothing changes
    write_directive(d, 0)
    time.sleep(0.01)  # the gate looks at the directory every poll_s
    threading.Timer(0.25, clear_directive, args=(d,)).start()
    t0 = time.monotonic()
    waited = gate.pace(0.1, 2.0)
    assert 0.2 <= waited <= 2.0 and time.monotonic() - t0 >= 0.2
    st = read_stats(d)
    assert st["pauses"] == 1 and st["paused_s"] == pytest.approx(waited, abs=0.01)
    assert st["slots_total"] == 3.0 and st["slots_during_requests"] == 2.0  # the chunk that ended under a request
    assert gate.segment_held and gate.segment_paused_s == pytest.approx(waited)
    # slow: the following chunks run on the budget, and full threads return with the request's end
    write_directive(d, 3)
    time.sleep(0.01)
    assert gate.pace(0.1, 1.0) == 0.0 and threads == [3]
    assert gate.pace(0.5, 1.0) == 0.0 and threads == [3]
    clear_directive(d)
    time.sleep(0.01)
    assert gate.pace(0.1, 1.0) == 0.0 and threads == [3, 8]
    gate.end_segment()
    st = read_stats(d)
    assert st["slowed_s"] == pytest.approx(0.6) and st["slots_slowed"] == 2.0 and st["slots_during_requests"] == 4.0
    # "full" while a request runs: counted as made during a request, never held back
    write_directive(d, None)
    time.sleep(0.01)
    assert gate.pace(0.1, 1.0) == 0.0 and threads == [3, 8]
    # the counters continue across a restart of the factory process
    gate.end_segment()
    again = YieldGate(d, full_threads=8, set_threads=threads.append)
    assert again.stats["pauses"] == 1 and again.stats["slots_total"] == 7.0


def test_a_running_pause_shows_in_the_counters_and_a_stop_ends_it(tmp_path: Path) -> None:
    d = tmp_path / "yield"
    gate = YieldGate(d, full_threads=2, set_threads=lambda n: None, poll_s=0.005)
    stop = threading.Event()
    thr = Throttle(stop_event=stop)
    thr.gate = gate
    write_directive(d, 0, ttl_s=30.0)
    err: list[BaseException] = []

    def run() -> None:
        try:
            thr.account(0.01, 1.0)
        except BaseException as exc:  # the stop
            err.append(exc)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)
    st = read_stats(d)
    assert st["paused_now"] == 1 and st["paused_s"] >= 0.2  # visible while it lasts
    stop.set()
    t.join(5)
    assert not t.is_alive() and isinstance(err[0], FactoryStopped)
    assert thr.slept_s >= 0.25


def test_an_abandoned_directive_stops_holding_the_factory(tmp_path: Path) -> None:
    d = tmp_path / "yield"
    gate = YieldGate(d, full_threads=2, set_threads=lambda n: None, poll_s=0.005)
    write_directive(d, 0, ttl_s=0.3)  # written once, never refreshed: its writer died
    t0 = time.monotonic()
    waited = gate.pace(0.0, 0.0)
    assert 0.2 <= waited <= 1.5 and time.monotonic() - t0 < 2.0


# ---- segments are the same segments ----------------------------------------------------------------------------
def _segment(pack: FakePack, gate: YieldGate | None, slots: int = 10) -> tuple[Any, FakeMaskStore, MaskGenerator]:
    store = FakeMaskStore()
    thr = Throttle()
    thr.gate = gate
    gen = MaskGenerator(pack, RING_K40_A12, throttle=thr)
    seg_id = gen.generate_into_store(store, slots, checks=2, chunk_slots=4, factory_id="t", seed=SEED,
                                     store_chunk_slots=4)
    return store.segments[seg_id], store, gen


def test_paced_segments_are_bit_identical_and_written_once(tmp_path: Path, fake_pack: FakePack) -> None:
    """A segment made with pauses between its chunks and on changing thread counts holds the same values, in the
    same order, as one made without (and as the independent reference), and is committed exactly once."""
    plain, _, _ = _segment(fake_pack, None)
    d = tmp_path / "yield"
    seen: list[int] = []
    gate = YieldGate(d, full_threads=max(2, torch.get_num_threads()), poll_s=0.002)
    before = torch.get_num_threads()
    calls = {"n": 0}
    real_pace = gate.pace

    def pace(work: float, slots: float, stop: Any = None) -> float:
        # every third chunk: a pause that another thread ends; in between: one thread, then full again
        calls["n"] += 1
        k = calls["n"] % 3
        if k == 0:
            write_directive(d, 0)
            threading.Timer(0.02, write_directive, args=(d, 1)).start()
        elif k == 2:
            clear_directive(d)
        gate._next_scan = 0.0
        out = real_pace(work, slots, stop)
        seen.append(torch.get_num_threads())
        return out

    gate.pace = pace  # type: ignore[method-assign]
    try:
        paced, store, gen = _segment(fake_pack, gate)
    finally:
        clear_directive(d)
        torch.set_num_threads(before)
    assert calls["n"] >= 12 and gate.stats["pauses"] >= 4 and 1 in seen and gate.stats["paused_s"] > 0.05
    assert gen.last_stats.throttle_seconds == pytest.approx(gate.stats["paused_s"], abs=0.05)
    ref = reference_segment(fake_pack, RING_K40_A12, SEED, 10, 2)
    for key, (wr_ref, uw_ref) in ref.items():
        assert torch.cat(paced.wr[key]).tolist() == wr_ref.tolist() == torch.cat(plain.wr[key]).tolist()
        assert paced.uw[key].tolist() == uw_ref.tolist() == plain.uw[key].tolist()
        assert [t.shape[0] for t in paced.wr[key]] == [t.shape[0] for t in plain.wr[key]]  # the same writes
    assert len(store.segments) == 1 and store.aborted == 0
    assert [w.committed for w in store.writers] == [True]
    # every slot-equivalent of the segment was accounted, once
    assert gate.stats["slots_total"] == pytest.approx(10.0)


def test_a_stop_during_a_pause_abandons_the_segment(tmp_path: Path, fake_pack: FakePack) -> None:
    d = tmp_path / "yield"
    store = FakeMaskStore()
    stop = threading.Event()
    thr = Throttle(stop_event=stop)
    thr.gate = YieldGate(d, full_threads=2, set_threads=lambda n: None, poll_s=0.005)
    gen = MaskGenerator(fake_pack, RING_K40_A12, throttle=thr)
    write_directive(d, 0, ttl_s=60.0)
    threading.Timer(0.2, stop.set).start()
    with pytest.raises(FactoryStopped):
        gen.generate_into_store(store, 10, checks=2, chunk_slots=4, seed=SEED)
    assert not store.segments and store.aborted == 1  # nothing partial is ever visible


# ---- the scheduler ----------------------------------------------------------------------------------------------
def _sched(tmp_path: Path, store: Any, pack: FakePack, **kw: Any) -> FactoryScheduler:
    base: dict[str, Any] = {"pack_path": tmp_path / "pack", "segment_slots": 20, "chunk_slots": 4,
                            "low_water_slots": 20, "target_slots": 20, "poll_interval_s": 0.05,
                            "state_dir": tmp_path / "state", "error_backoff_s": 0.05,
                            "yield_dir": tmp_path / "state" / "yield"}
    base.update(kw)
    s = FactorySettings(**base)
    thr = Throttle()
    gate = attach_gate(thr, s)
    assert (gate is not None) == (s.yield_dir is not None)
    if gate is not None:
        gate.poll_s, gate._set_threads = 0.005, lambda n: None
    g = MaskGenerator(pack, RING_K40_A12, throttle=thr)
    return FactoryScheduler(s, store, {g.key: g}, throttle=thr, metrics=False)


def test_settings_carry_the_directory_and_no_directory_means_no_gate(tmp_path: Path, fake_store: FakeMaskStore,
                                                                    fake_pack: FakePack,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_FACTORY_YIELD_DIR", str(tmp_path / "y"))
    monkeypatch.setenv("PGW_FACTORY_PACK_PATH", str(tmp_path / "pack"))
    assert FactorySettings().yield_dir == tmp_path / "y"
    sch = _sched(tmp_path, fake_store, fake_pack, yield_dir=None)
    assert sch.throttle.gate is None
    assert len(sch.run_once()) == 1
    sch.close()


def test_a_segment_is_not_begun_into_a_pause_and_its_rate_is_not_distorted(tmp_path: Path, fake_store: FakeMaskStore,
                                                                         fake_pack: FakePack) -> None:
    sch = _sched(tmp_path, fake_store, fake_pack)
    d = tmp_path / "state" / "yield"
    key = FactoryState.key(fake_pack.fingerprint, RING_K40_A12.name)
    # an unhindered segment sets the rate
    assert len(sch.run_once()) == 1
    rate0 = sch.state.throughput[key]
    assert rate0 > 0 and not sch.throttle.gate.segment_held
    fake_store.consume(fake_pack.fingerprint, 20)
    # a pause is on: the next segment waits before it starts, then is made and committed once
    write_directive(d, 0, ttl_s=30.0)
    threading.Timer(0.4, clear_directive, args=(d,)).start()
    t0 = time.monotonic()
    ids = sch.run_once()
    took = time.monotonic() - t0
    assert len(ids) == 1 and took >= 0.35 and len(fake_store.segments) == 2
    assert sch.throttle.gate.stats["paused_s"] >= 0.3
    # the rate a waiting request's ETA is computed from is an unhindered one: the wait before the segment is not
    # part of it (20 slots / 0.4 s would be 50 slots/s)
    rate1 = sch.state.throughput[key]
    assert rate1 > 4 * 20 / took and rate1 > rate0 / 10
    saved = json.loads((tmp_path / "state" / "factory-state.json").read_text())
    assert saved["throughput"][key] == rate1 and saved["in_progress"] is None
    assert int(saved["totals"][key]["slots"]) == 40
    sch.close()


def test_the_first_segment_ever_reports_its_rate_without_the_pause(tmp_path: Path, fake_store: FakeMaskStore,
                                                                  fake_pack: FakePack) -> None:
    sch = _sched(tmp_path, fake_store, fake_pack)
    d = tmp_path / "state" / "yield"
    key = FactoryState.key(fake_pack.fingerprint, RING_K40_A12.name)
    gate = sch.throttle.gate
    real = gate.pace
    n = {"calls": 0}

    def pace(work: float, slots: float, stop: Any = None) -> float:
        n["calls"] += 1
        if n["calls"] == 3:  # in the middle of the segment
            write_directive(d, 0, ttl_s=30.0)
            threading.Timer(0.5, clear_directive, args=(d,)).start()
            gate._next_scan = 0.0
        return real(work, slots, stop)

    gate.pace = pace
    assert len(sch.run_once()) == 1
    assert gate.segment_paused_s >= 0.4
    assert sch.state.throughput[key] > 20 / 0.4  # 20 slots in well under the pause's half second of work
    sch.close()


def test_stats_files_of_several_workers_are_summed(tmp_path: Path) -> None:
    d = tmp_path / "yield"
    for k in range(3):
        g = YieldGate(d, worker=k, workers=3, full_threads=2, set_threads=lambda n: None)
        g.stats["paused_s"] = 1.5
        g.stats["slots_total"] = 10
        g._dirty = True
        g.end_segment()
    st = read_stats(d)
    assert st["paused_s"] == pytest.approx(4.5) and st["slots_total"] == 30 and st["paused_now"] == 0
    assert sorted(p.name for p in d.iterdir()) == ["stats-w0.json", "stats-w1.json", "stats-w2.json"]
    assert all(oct(os.stat(p).st_mode & 0o777) == "0o600" for p in d.iterdir())
