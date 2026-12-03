"""The automatic layout of the plain mask factory (``pgw.sdk.sizing.plain_layout``): processes and threads from the
cores, the memory and the stock disk's write rate; what the factory keeps to while a request decodes
(``pgw.sdk.maskyield``); the fleet's state as one; and the bench's split of a request's time."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pgw.sdk import sizing as z
from pgw.sdk.sizing import MachineInfo

S7 = z.REF_7B
GB = 1 << 30
ROOT = Path(__file__).resolve().parents[2]


def _m(cpus: int, cores: int | None = None, mem_gb: float = 64.0, **kw: Any) -> MachineInfo:
    return MachineInfo(cpus, "amx", int(mem_gb * GB), 500 * GB, cores=cores, **kw)


def _layout(*a: Any, **kw: Any) -> Any:
    kw.setdefault("per_core", True)  # the mask_per_core option; the default layout: tests/sdk/test_sizing.py
    return z.plain_layout(*a, **kw)


def test_layout_is_a_process_per_core_and_keeps_the_decode_cores() -> None:
    lay = _layout(S7, _m(8, 4))  # 4 cores, 8 hyperthreads: cores count
    assert (lay.workers, lay.threads, lay.limit) == (3, 1, "cpu") and lay.reason == "3 of 4 core(s) for masks"
    assert lay.decode_threads == 2 and lay.max_slots_per_s == 0 and lay.disk_slots_per_s is None
    assert lay.slots_per_s == pytest.approx(3 * 24.75 * z.WORKER_EFFICIENCY, abs=0.1)
    # the same-zone profile's split: 12 of 16 cores for masks, the decode's 4 are never touched
    aws = _layout(S7, _m(32, 16, mem_gb=64), budget=12)
    assert (aws.workers, aws.threads, aws.decode_threads) == (12, 1, 12)
    # more processes than one beats more threads in one: the model's own numbers say so
    assert z.layout_slots_per_s(S7, "amx", 4, 1) > 1.4 * z.layout_slots_per_s(S7, "amx", 1, 4)


def test_layout_never_outruns_the_disk() -> None:
    slot_mb = S7.slot_bytes() / 1e6
    lay = _layout(S7, _m(32, 16, mem_gb=61, disk_write_mbps=750.0), budget=12, model_bytes=15 * GB)
    cap = 0.9 * 750.0 / slot_mb
    assert lay.limit == "disk" and lay.max_slots_per_s == pytest.approx(cap, abs=0.01) == lay.slots_per_s
    assert 105 < cap < 115 and lay.workers < 12 and "the disk takes" in lay.reason
    # the fewest processes that still reach the disk's rate; one fewer would not
    assert z.layout_slots_per_s(S7, "amx", lay.workers, 1) >= cap > z.layout_slots_per_s(S7, "amx", lay.workers - 1, 1)
    fast = _layout(S7, _m(32, 16, mem_gb=61, disk_write_mbps=1000.0), budget=12, model_bytes=15 * GB)
    assert fast.workers > lay.workers and fast.max_slots_per_s == pytest.approx(0.9 * 1000.0 / slot_mb, abs=0.01)
    # a disk faster than the cores: all the cores, the limit stays as a guard
    nvme = _layout(S7, _m(32, 16, mem_gb=128, disk_write_mbps=5000.0), budget=12, model_bytes=15 * GB)
    assert (nvme.workers, nvme.limit) == (12, "cpu") and nvme.max_slots_per_s > nvme.slots_per_s
    # 0: no limit
    assert _layout(S7, _m(32, 16, disk_write_mbps=750.0), budget=12, disk_mbps=0).max_slots_per_s == 0


def test_layout_memory_and_explicit() -> None:
    tight = _layout(S7, _m(8, 4, mem_gb=16), budget=2, model_bytes=15 * GB)
    assert (tight.workers, tight.threads, tight.limit) == (1, 2, "memory")
    lay = _layout(S7, _m(32, 16), budget=12)
    one = lay.explicit(S7, "amx", 1, None, True)
    assert (one.workers, one.threads, one.limit) == (1, 12, "explicit") and one.reason == "mask_workers set explicitly"
    both = lay.explicit(S7, "amx", 2, 3, True)
    assert (both.workers, both.threads, both.decode_threads) == (2, 3, 6)
    assert lay.explicit(S7, "amx", None, 4, True).workers == 3
    line = z.layout_line(3, 1, slots_per_s=63.9, decode_threads=2, max_slots_per_s=109.4, reason="3 of 4 core(s)")
    assert line == ("3 worker(s) x 1 thread(s) (3 of 4 core(s)); expected fill while idle about 63.9 slots/s, never "
                    "more than 109 slots/s (the disk's rate); while a request decodes at most 2 thread(s) make masks")


def test_disk_probe(tmp_path: Path) -> None:
    got = z.measure_disk_mbps(tmp_path, size_mb=8, max_s=1.0)
    assert got is None or got > 0  # None where direct writes are not possible: no limit is derived from it
    assert not [f for f in tmp_path.rglob("*") if f.is_file()]  # the probe file is gone


def test_decode_cap_in_the_yield_decision() -> None:
    from pgw.sdk.maskyield import YieldController, decide

    kw: dict[str, Any] = {"need": 100, "rate": 10.0, "lead_s": 5.0, "reserve": 50, "slow_threads": 3}
    # a request that waits for masks: the whole factory, the cap never applies
    assert decide(active=1, waiting=1, stock=0, decode_threads=2, **kw) == ("full", None)
    assert decide(active=1, waiting=0, stock=0, decode_threads=2, **kw) == ("full", 2)
    assert decide(active=1, waiting=0, stock=0, **kw) == ("full", None)
    assert decide(active=1, waiting=0, stock=100, decode_threads=2, **kw) == ("slow", 2)
    assert decide(active=1, waiting=0, stock=100, decode_threads=8, **kw) == ("slow", 3)
    assert decide(active=1, waiting=0, stock=10_000, decode_threads=2, **kw) == ("pause", 0)
    assert decide(active=0, waiting=0, stock=0, decode_threads=2, **kw) == ("idle", None)
    cap = YieldController._decode_cap
    assert cap(SimpleNamespace(workers=3, threads=1, decode_threads=2)) == 2
    assert cap(SimpleNamespace(workers=12, threads=1, decode_threads=12)) is None  # takes nothing away
    assert cap(SimpleNamespace(workers=1, threads=3, decode_threads=None)) is None


def test_fleet_state_is_read_as_one(tmp_path: Path) -> None:
    from pgw.sdk.factory import merge_worker_states, read_factory_state

    a = {"totals": {"fp/K": {"segments": 2, "slots": 256, "seconds": 10.0}}, "throughput": {"fp/K": 25.0},
         "in_progress": {"slots": 128, "started_at": 5.0}, "last_run_at": 100.0, "last_error": "old"}
    b = {"totals": {"fp/K": {"segments": 1, "slots": 128, "seconds": 5.0}}, "throughput": {"fp/K": 24.0},
         "in_progress": {"slots": 128, "started_at": 3.0}, "last_run_at": 120.0}
    m = merge_worker_states([(1.0, a), (2.0, b)])
    assert m["totals"]["fp/K"] == {"segments": 3, "slots": 384, "seconds": 15.0}
    assert m["throughput"] == {"fp/K": 49.0} and m["in_progress"]["started_at"] == 3.0
    assert (m["workers_busy"], m["workers_reporting"], m["last_run_at"], m["last_error"]) == (2, 2, 120.0, None)
    for k, st in enumerate((a, b)):
        d = tmp_path / "fleet" / f"w{k}"
        d.mkdir(parents=True)
        (d / "factory-state.json").write_text(json.dumps(st))
    got = read_factory_state(tmp_path)
    assert got["totals"]["fp/K"]["slots"] == 384 and got["throughput"]["fp/K"] == 49.0


def test_factory_env_carries_the_disk_rate(tmp_path: Path) -> None:
    from pgw.sdk.factory import factory_env
    from tests.sdk.test_local_masks import _plan_for

    p = _plan_for(tmp_path / "a", mask_target_slots=1000)
    assert p.max_slots_per_s == 0 and "PGW_FACTORY_MAX_SLOTS_PER_HOUR" not in factory_env(p)
    import dataclasses

    env = factory_env(dataclasses.replace(p, max_slots_per_s=109.4))
    assert env["PGW_FACTORY_MAX_SLOTS_PER_HOUR"] == "393840"


def test_bench_splits_a_request_into_wait_prefill_and_decode() -> None:
    spec = importlib.util.spec_from_file_location("he_masks_bench", ROOT / "deploy" / "aws" / "he_masks_bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["he_masks_bench"] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("he_masks_bench", None)
    # [seconds, state, waiting, stock, mode, threads, workers, wthreads]
    rows = [[0.0, "loading", 0, None, None, None, None, None], [0.5, "loading", 0, None, None, None, None, None],
            [1.0, "ready", 1, 0, "full", None, 3, 1], [1.5, "ready", 1, 0, "full", None, 3, 1],
            [2.0, "ready", 1, 128, "full", None, 3, 1], [3.0, "ready", 1, 384, "full", None, 3, 1],
            [4.0, "ready", 1, 640, "full", None, 3, 1], [4.5, "ready", 0, 40, "slow", 2, 3, 1],
            [6.0, "ready", 0, 168, "slow", 2, 3, 1], [8.0, "ready", 0, 424, "pause", 0, 3, 1],
            [9.0, "ready", 0, 424, "pause", 0, 3, 1]]
    times = [6.0 + 0.25 * i for i in range(12)]
    ph = mod.phases(rows, {"ttft_s": 6.0, "seconds": 9.0}, {"seconds": 3.4, "waited": True}, times)
    assert (ph["start_s"], ph["mask_wait_s"], ph["prefill_s"], ph["decode_s"]) == (1.0, 3.4, 1.6, 3.0)
    assert ph["waited"] and ph["fill_slots_per_s"] == pytest.approx(640 / 3.0, abs=0.01)
    assert ph["first_masks_after_s"] == 1.0 and ph["stock_when_admitted"] == 640
    assert ph["factory_layouts"] == [[1.0, 3, 1]]
    assert ph["factory_mode_seconds"] == {"start": {"none": 1.0}, "mask_wait": {"full": 3.5},
                                          "prefill": {"slow:2": 1.5}, "decode": {"slow:2": 2.0, "pause": 1.0}}
    assert ph["decode_tokens_per_s_by_quarter"] == [4.0, 4.0, 4.0, 4.0]
    later = [[x[0] - 4.5, *x[1:]] for x in rows[7:]]  # the same request with its masks in stock
    warm = mod.phases(later, {"ttft_s": 1.5, "seconds": 4.0}, {"seconds": 0.01, "waited": False}, [])
    assert (warm["start_s"], warm["mask_wait_s"], warm["waited"], warm["prefill_s"]) == (0.0, 0.01, False, 1.49)


# ---- end to end: several mask processes change no bit of an answer -------------------------------------------------
@pytest.mark.timeout(900)
def test_answers_are_bit_identical_with_one_and_with_four_mask_processes(provider: Any, tmp_path: Path) -> None:
    """A cold client (empty stock) per layout against a real provider on loopback (tiny model): the answer made
    with masks from four factory processes equals the one made with masks from one, log-probability by
    log-probability, and both equal the reference; the stock was made by several of the four, every segment
    checked."""
    import time

    from pgw import OpenAI
    from pgw.modelpack import ModelPack
    from tests.sdk.conftest import MODEL
    from tests.sdk.test_e2e_cpu import GREEDY, PROMPT, _reference

    with ModelPack.open(provider.pack_dir) as pk:
        fp = pk.fingerprint
    ref = _reference(provider.pack_dir, GREEDY)["choices"][0]["logprobs"]["content"]
    got: dict[int, Any] = {}
    for workers in (1, 4):
        root = tmp_path / f"w{workers}"
        c = OpenAI(api_key=provider.new_key(), cache_dir=root / "cache", state_dir=root / "state",
                   model_fingerprints={MODEL: fp}, mask_scheme="plain", mask_workers=workers, mask_threads=1,
                   mask_target_slots=1024, mask_segment_slots=64, mask_autoscale=False, timeout=300,
                   ready_timeout_s=600)
        try:
            out = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
            got[workers] = out.to_dict()["choices"][0]["logprobs"]["content"]
            again = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
            assert again.to_dict()["choices"][0]["logprobs"]["content"] == got[workers]
            deadline = time.monotonic() + 120
            st: dict[str, Any] = {}
            while time.monotonic() < deadline:  # the stock fills to its low-water mark with every process at work
                st = c.status()["models"][MODEL]
                fac = st.get("factory") or {}
                if (st.get("masks_available") or 0) >= 1024 - 2 * 64 and (
                        workers == 1 or int(fac.get("workers_reporting") or 0) >= 2):
                    break
                time.sleep(0.5)
            fac = st["factory"]
            assert fac["scheme"] == "plain" and (fac["workers"], fac["threads"]) == (workers, 1)
            assert st["integrity_failures"] == 0 and not fac.get("halted") and st["last_mask_wait"]["seconds"] >= 0
            made = sum(int(t.get("slots") or 0) for t in (fac.get("totals") or {}).values())
            assert made >= (st.get("masks_available") or 0) > 0  # the fleet's totals are read as one
            if workers > 1:  # (a process that found the stock full before its first segment reports nothing)
                assert 2 <= fac["workers_reporting"] <= workers
        finally:
            c.close()
    assert got[1] == got[4] == ref
