"""The automatic mask-supply rule (``pgw.sdk.sizing``): pure functions, no provider.

The numbers asserted here are the ones docs/sdk/onboarding.md states.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from pgw.sdk import sizing as z
from pgw.sdk.sizing import LinkInfo, MachineInfo, ModelShape

S7 = z.REF_7B
S32 = ModelShape.from_arch("qwen2.5-32b", 64, 5120, 27648, 40, 8, 128, 152064)
SAME_DC = LinkInfo(0.2, 25_000, 25_000)
GB = 1 << 30


def _machine(cpus: int, kernel: str = "amx", disk_gb: float = 500.0, mem_gb: float = 64.0,
             **kw: Any) -> MachineInfo:
    return MachineInfo(cpus, kernel, int(mem_gb * GB), int(disk_gb * GB), **kw)


def _plan(*a: Any, **kw: Any) -> Any:
    """``plan_masks`` with a mask process per core (``mask_per_core``; the default, one process with a thread per
    core, is covered by ``test_default_layout_is_one_process_with_a_thread_per_core``)."""
    kw.setdefault("per_core", True)
    return z.plan_masks(*a, **kw)


#: one single-thread plain factory process at 7B with AMX: 0.00314 ms x 7,070 MB of weights + 11.8 ms x 1.543
#: million output elements = 40.4 ms per slot, 24.75 slots/s
W7 = 1e3 / (0.00314 * S7.weight_bytes() / 1e6 + 11.8 * S7.out_elements() / 1e6)


def test_shapes_come_from_the_linears_not_the_name() -> None:
    lin = []
    for layer in range(28):
        lin += [(f"{layer}.qkv", 4608, 3584), (f"{layer}.o", 3584, 3584), (f"{layer}.gate_up", 37888, 3584),
                (f"{layer}.down", 3584, 18944)]
    lin.append(("28.lm_head", 152064, 3584))
    got = ModelShape.from_linears("anything", lin)
    assert (got.layers, got.sum_n, got.sum_m, got.sum_mn, got.head_n, got.head_m) == (
        S7.layers, S7.sum_n, S7.sum_m, S7.sum_mn, S7.head_n, S7.head_m)
    assert round(S7.slot_bytes() / 1e6, 2) == 6.17 and round(S32.slot_bytes() / 1e6, 1) == 19.2  # docs/sdk/scaling.md
    assert round(S7.weight_bytes() / 1e9, 1) == 7.1 and round(S32.weight_bytes() / 1e9, 1) == 32.0


def test_network_model_matches_the_benchmark_script() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import wan_model

    for model, shape in (("7B", S7), ("32B", S32)):
        for fused in (False, True):
            a = wan_model.pass_ms(model, 2.0, 1000, 600, rows=3, fused=fused)
            b = z.pass_ms(shape, 2.0, 1000, 600, rows=3, fused=fused)
            assert a == b
    p = z.pass_ms(S7, 0.2, 25_000, 25_000)
    assert p["trips"] == 113 and 44 < p["pass_ms"] < 49  # docs/sdk/wan.md: co-located, 7B today
    assert 16.5 < z.tok_s(S7, SAME_DC) < 17.5  # with the client's own 10.8 ms per pass


def test_kernel_detection() -> None:
    assert z.kernel_of(["avx2", "avx512_vnni", "amx_tile", "amx_int8"]) == "amx"
    assert z.kernel_of(["avx2", "avx512_vnni", "amx_tile"]) == "avx512_vnni"
    assert z.kernel_of(["avx2", "avx_vnni"]) == "avx_vnni"
    assert z.kernel_of(["avx2", "sse4_2"]) == "avx2" and z.kernel_of(["asimd"]) == "none"
    m = z.detect_machine(Path("/nonexistent/dir/for/pgw"))
    assert m.cpus >= 1 and m.kernel in z.PLAIN_7B_SLOTS_PER_THREAD and (m.disk_free_bytes or 0) > 0


def test_plain_when_local_masks_cover_the_demand() -> None:
    p = _plan(S7, _machine(4, "amx"), SAME_DC)
    # 3 processes x 24.75 x 0.86 = 63.9 slots/s; demand 16.9 passes/s x 1.25 = 21.2
    assert 24.7 < W7 < 24.8 and z.worker_ms_per_slot(S7, "amx") == pytest.approx(40.4, abs=0.05)
    assert p.scheme == "plain" and (p.workers, p.threads) == (3, 1) and p.keeps_up
    assert p.supply_slots_per_s == pytest.approx(3 * W7 * 0.86, abs=0.01) == pytest.approx(63.9, abs=0.1)
    assert 21 < p.demand_slots_per_s < 23 and p.fill_slots_per_s == p.supply_slots_per_s
    assert p.sustained_tok_s == p.link_tok_s and not p.warnings
    assert p.stock_slots == 528 and p.target_slots == max(4 * 528, round(p.demand_slots_per_s * 120 + 0.5))
    assert p.options() == {"mask_scheme": "plain", "mask_workers": 3, "mask_threads": 1,
                           "mask_target_slots": p.target_slots}
    # while a request decodes: 2 of the 4 cores stay the decode's, so 2 of the 3 processes go on
    assert p.decode_threads == 2 and p.max_slots_per_s == 0 and p.layout_reason == "3 of 4 core(s) for masks"


def test_short_cpu_budget_keeps_plain_unless_assist_is_allowed_and_the_link_is_fast() -> None:
    # AVX2 alone covers one stream now: 3 processes x 24.75 / 2.6 x 0.86 = 24.6 slots/s of 21.2 needed
    assert _plan(S7, _machine(4, "avx2"), SAME_DC).supply_slots_per_s == pytest.approx(24.6, abs=0.1)
    weak = _machine(4, "none")  # no AVX2: 3 x 24.75 / 8.7 x 0.86 = 7.3 slots/s of 21.2 needed
    p = _plan(S7, weak, SAME_DC)
    assert p.scheme == "plain" and not p.keeps_up and "are not allowed" in p.reason
    assert p.supply_slots_per_s == pytest.approx(7.34, abs=0.02)
    assert p.sustained_tok_s == pytest.approx(7.34 / 1.25, abs=0.1)  # the masks bound the answer
    (w,) = [x for x in p.warnings if x.startswith("mask demand")]
    assert "pgw maskbox serve" in w and "PGW_MASK_ASSIST=auto" in w and "machine with about" in w
    assert "PGW_MASK_WORKERS=4" in w
    a = _plan(S7, weak, SAME_DC, allow_assist=True)
    # pks-v3: 3 cores / 35 ms = 85.7 slots/s; the link (25 Gbit/s) is not the bound
    assert a.scheme == "pks-v3" and (a.workers, a.threads) == (3, 1) and a.keeps_up
    assert a.supply_slots_per_s == pytest.approx(85.7, abs=0.1)
    # a slow link: 100 Mbit/s carries 0.5 x 100 / (6.6 x 8) = 0.95 slots/s: plain stays
    slow = _plan(S7, weak, LinkInfo(0.2, 100, 100), allow_assist=True)
    assert slow.scheme == "plain" and slow.alternatives["pks-v3"] == pytest.approx(0.95, abs=0.01)
    # an unmeasured link never justifies provider-assisted masks
    blind = _plan(S7, _machine(2, "none"), LinkInfo(0.2), allow_assist=True)
    assert blind.scheme == "plain" and "not measured" in blind.reason


def test_sizes_follow_the_model_32b() -> None:
    m = _machine(16, "amx")
    p7, p32 = _plan(S7, m, SAME_DC), _plan(S32, m, SAME_DC)
    assert p7.scheme == "plain" and (p7.workers, p7.threads) == (14, 1)
    assert p7.supply_slots_per_s == pytest.approx(14 * W7 * 0.86, abs=0.01) and p7.decode_threads == 12
    # 32B: 157 ms per slot and process (measured 160); 64 GiB hold 3 processes of 1.8 GiB beside the 30 GiB of
    # weights and the stock, so the 14 cores become 3 processes x 4 threads: 3 x 6.36 x 2.37 x 0.86 = 38.9 slots/s;
    # the link allows 6.3 passes/s -> 7.9 slots/s needed
    assert z.worker_ms_per_slot(S32, "amx") == pytest.approx(157.1, abs=0.1)
    assert (p32.workers, p32.threads) == (3, 4) and "memory holds 3 mask process(es)" in p32.layout_reason
    assert p32.supply_slots_per_s == pytest.approx(3 * (1e3 / 157.13) / (0.23 + 0.77 / 4) * 0.86, abs=0.05)
    assert p32.keeps_up and 6 < p32.link_tok_s < 7.5 and p32.link_tok_s < p7.link_tok_s / 2
    # the disk bounds the stock by the model's own slot size (19.2 MB at 32B)
    small = _plan(S32, _machine(16, "amx", disk_gb=20), SAME_DC)
    assert small.target_slots == int(20 * GB * 0.5 // S32.slot_bytes()) and any("free disk" in w
                                                                                 for w in small.warnings)
    # memory: the int8 weights must fit beside the client
    tight = _plan(S32, _machine(16, "amx", mem_gb=16), SAME_DC)
    assert any("memory" in w for w in tight.warnings)
    # big machines: a process per core where memory holds them, never more than 16 threads in one
    big = _plan(S32, _machine(66, "avx512_vnni"), SAME_DC)
    assert (big.workers, big.threads) == (3, 16)
    assert _plan(S32, _machine(66, "avx512_vnni", mem_gb=512), SAME_DC).workers == 64


def test_speculation_streams_and_fixed_schemes() -> None:
    m = _machine(8, "amx")
    one = _plan(S7, m, SAME_DC)
    spec = _plan(S7, m, SAME_DC, rows=4, tau=2.8)
    assert spec.link_tok_s > 1.5 * one.link_tok_s and spec.demand_slots_per_s > 2 * one.demand_slots_per_s
    assert spec.stock_slots == 256 + 4 * 256 + 16
    two = _plan(S7, m, SAME_DC, streams=2)
    assert two.demand_slots_per_s == pytest.approx(2 * one.demand_slots_per_s, rel=0.01)
    fixed = _plan(S7, _machine(4, "avx2"), SAME_DC, scheme="plain", allow_assist=True)
    assert fixed.scheme == "plain" and "explicitly" in fixed.reason
    fused = _plan(S7, m, SAME_DC, fused=True)
    assert fused.scheme == "pks-v3" and not fused.keeps_up  # about 1 s of a core per slot


def test_supply_tracker_and_scale_steps() -> None:
    t = z.SupplyTracker(window_s=60, sustain_s=20)
    # production 10 slots/s, the stock falls by 5 slots/s: demand 15 slots/s, stock low
    for i in range(0, 31, 5):
        t.observe(float(i), 400 - 5 * i, 10 * i, 0, target=2000)
    made, demand = t.rates()
    assert made == pytest.approx(10.0) and demand == pytest.approx(15.0) and t.short
    # a full stock is never short, whatever the rates; a waiting request is, after the sustain time
    t2 = z.SupplyTracker()
    for i in range(0, 31, 5):
        t2.observe(float(i), 1900 - 5 * i, 10 * i, 0, target=2000)
    assert not t2.short
    t3 = z.SupplyTracker()
    t3.observe(0.0, 0, 0, 1, target=2000)
    t3.observe(10.0, 0, 0, 1, target=2000)
    assert not t3.short
    t3.observe(21.0, 0, 0, 1, target=2000)
    assert t3.short
    t3.observe(26.0, 64, 64, 0, target=2000)  # served: the shortage is over
    assert not t3.short
    t3.observe(30.0, 0, 0, 0, target=2000)  # the factory's counters restarted: no negative rates
    assert t3.rates() == (0.0, 0.0)

    assert z.scale_step("plain", 1, 3, 4) == ("plain", 1, 4, "1 x 3 -> 1 x 4 worker(s) x thread(s) (every CPU)")
    assert z.scale_step("plain", 1, 4, 4) is None
    assert z.scale_step("plain", 1, 4, 4, assist_ok=True)[:3] == ("pks-v3", 4, 1)
    # every CPU as threads of the processes it has (their number was set by the cores, the memory or the disk)
    assert z.scale_step("plain", 12, 1, 24)[:3] == ("plain", 12, 2) and z.scale_step("plain", 3, 1, 4) is None
    assert z.scale_step("plain", 1, 12, 16)[:3] == ("plain", 1, 16)
    assert z.scale_step("plain", 1, 12, 31)[:3] == ("plain", 2, 15)  # 16 threads in one do not cover 31 CPUs
    assert z.scale_step("plain", 1, 16, 40)[:3] == ("plain", 3, 13)
    assert z.scale_step("pks-v3", 1, 1, 8)[:3] == ("pks-v3", 2, 1)
    assert z.scale_step("pks-v3", 8, 1, 8) is None
    assert z.assist_ok(S7, _machine(4, "none"), SAME_DC) and not z.assist_ok(S7, _machine(4, "none"), LinkInfo(0.2))
    assert not z.assist_ok(S7, _machine(4, "amx"), LinkInfo(0.2, 100, 100))


def test_same_zone_speed_matches_what_aws_measured() -> None:
    """The same-zone figure is calibrated on the AWS split of 2026-12-01 (device 8.5 ms, network and lane 22-26 ms,
    client 18 ms per 7B token: 19-21 tokens/s in the benchmarks, 17-19 through the served endpoints): a same-zone
    c8i shows 18 to 20 at the round trips it measures with its CPUs awake, never more than was measured."""
    for rtt in (0.08, 0.10, 0.12):
        assert 18.0 <= z.same_zone_tok_s(S7, rtt) <= 20.0, rtt
    at = z.same_zone_tok_s(S7, 0.10)
    assert 1e3 / at == pytest.approx(8.5 + 113 * (0.10 + z.SAME_ZONE_LANE_MS_PER_TRIP) + 18.0, rel=1e-6)
    assert 22.0 <= 113 * (0.10 + z.SAME_ZONE_LANE_MS_PER_TRIP) <= 26.0
    # sleeping CPUs (0.38 ms measured before the hold) cost a third of the speed; more rows and 32B are slower
    assert 11.0 < z.same_zone_tok_s(S7, 0.38) < 13.0
    assert z.same_zone_tok_s(S7, 0.10, rows=4) < at / 2 and z.same_zone_tok_s(S32, 0.10) < at / 2
    assert z.tok_s(S7, LinkInfo(0.10, 5000, 5000), same_zone=True) == at
    assert z.tok_s(S7, LinkInfo(0.10, 5000, 5000)) != at  # the network model stays what it was elsewhere
    p = _plan(S7, _machine(32, "amx"), LinkInfo(0.10, 4000, 4900), threads_budget=12, same_zone=True)
    assert p.link_tok_s == pytest.approx(at, abs=0.01) and p.sustained_tok_s == p.link_tok_s and p.keeps_up
    assert (p.workers, p.threads) == (12, 1) and p.decode_threads == 12  # the split's 12 cores, a process on each


# ---- the stock must fit the machine -------------------------------------------------------------------------------
def test_stock_target_fits_memory_beside_the_model_files() -> None:
    """Live on AWS, 2026-12-01: a 61 GB client with 33 GB of 32B model files got "target 2112" slots of 19.2 MB
    (40 GB); the page cache was squeezed and the chat fell from 6.75 to 4.66 tokens/s. The 16 GB that ran well is
    what the guard now chooses by itself."""
    link = LinkInfo(0.12, 9000, 9000)
    kw: dict[str, Any] = {"threads_budget": 12, "same_zone": True, "model_bytes": 33 * GB}
    live = _plan(S32, _machine(32, "amx", disk_gb=400, mem_gb=61), link, **kw)
    # memory holds two mask processes there (a third of the 14.9 GiB left; 1.8 GiB each): 2 x 6 threads, and the
    # second one's memory comes off the stock: 829 slots (the 16 GB that ran well) less 102
    assert (live.workers, live.threads) == (2, 6) and z.worker_bytes(S32) == pytest.approx(1.83 * GB, rel=0.01)
    assert live.target_slots == 727 and live.target_bytes == 727 * S32.slot_bytes()
    assert 13.5e9 < live.target_bytes < 16.5e9
    assert live.target_reason == "limited by memory: 61 GB RAM, 33 GB model"
    # 33 (model) + 4 (client) + the second mask process + the stock stay under 85 % of the memory
    assert 33 * GB + z.CLIENT_WORK_BYTES + z.worker_bytes(S32) + live.target_bytes <= 61 * GB * (
        1 - z.STOCK_MEM_MARGIN)
    assert live.stock_slots == 528 and not any("memory" in w for w in live.warnings)  # still several requests
    # a machine with room keeps the size the demand asks for, and says so
    big = _plan(S32, _machine(32, "amx", disk_gb=400, mem_gb=256), link, **kw)
    assert big.target_slots == 2112 and big.target_reason == "4 typical requests per answer at once"
    # the disk is the tighter one here
    disk = _plan(S32, _machine(32, "amx", disk_gb=20, mem_gb=256), link, **kw)
    assert disk.target_slots == int(20 * GB * 0.5 // S32.slot_bytes())
    assert disk.target_reason == "limited by the disk: 20 GB free, 50% of it for masks"
    # never under one typical request: a machine that small is told, and requests still work
    small = _plan(S7, _machine(8, "amx", mem_gb=16), LinkInfo(0.12, 9000, 9000))
    assert small.target_slots == 528 and small.target_reason == "limited by memory: 16 GB RAM, 7 GB model"
    assert any("the stock is kept at one request" in w for w in small.warnings)
    # memory unknown (a container without the figure): the demand's size, as before
    blind = _plan(S32, MachineInfo(32, "amx"), link, **kw)
    assert blind.target_slots == 2112


def test_stock_fit_and_its_cap() -> None:
    slot = S32.slot_bytes()
    fit = z.stock_fit(slot, mem_bytes=61 * GB, model_bytes=33 * GB, disk_free_bytes=400 * GB)
    assert (fit.slots, fit.limit) == (829, "memory") and fit.cap(2112, floor=528) == (829, fit.reason)
    assert fit.cap(600) == (600, "")  # a smaller wish is not touched
    tiny = z.stock_fit(slot, mem_bytes=40 * GB, model_bytes=33 * GB)
    assert tiny.slots == 0 and tiny.cap(2112, floor=528)[0] == 528 and tiny.cap(100, floor=528)[0] == 100
    # a stock already on the disk counts as room: a full stock does not halve its own target at the next start
    full = z.stock_fit(slot, disk_free_bytes=10 * GB, stock_bytes_on_disk=30 * GB)
    assert (full.slots, full.limit) == (int(40 * GB * 0.5 // slot), "disk")
    assert z.stock_fit(slot).slots is None and z.stock_fit(slot).cap(2112) == (2112, "")


def test_a_smaller_budget_asked_for_later_wins_over_the_size_setup_saved(
        caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    """The live case: ``pgw setup`` saved 2112 slots; the run after it asked for 16 GB and got 40."""
    monkeypatch.delenv("PGW_MASK_STORE_GB", raising=False)
    import logging
    from types import SimpleNamespace

    from pgw.sdk.engine import Engine
    from pgw.sdk.options import SDKOptions

    slot = S32.slot_bytes()

    def levels(opts: SDKOptions, saved: Any, mem_gb: float | None = 256) -> tuple[int, int]:
        fit = z.stock_fit(slot, mem_bytes=None if mem_gb is None else int(mem_gb * GB), model_bytes=33 * GB,
                          disk_free_bytes=400 * GB)
        eng = SimpleNamespace(options=opts, _slot_bytes=lambda rt: slot, _stock_fit=lambda rt, s: fit)
        return Engine._mask_levels(eng, None, "plain", saved_target=saved)  # type: ignore[arg-type]

    with caplog.at_level(logging.INFO, logger="pgw.sdk.engine"):
        assert levels(SDKOptions(), 2112)[0] == 2112  # no budget asked for: what setup sized
        target, low = levels(SDKOptions(mask_store_gb=16.0), 2112)
    assert target == int(16e9 // slot) == 832 and low < target
    assert any("mask stock target: 832 slots (16.0 GB): the mask_store_gb budget of 16 GB, smaller than the 2112 "
               "slots pgw setup sized" in r.getMessage() for r in caplog.records)
    assert levels(SDKOptions(mask_store_gb=64.0), 600)[0] == 600  # a larger budget does not grow setup's size
    assert levels(SDKOptions(mask_target_slots=3000), 2112, mem_gb=61)[0] == 3000  # explicit slots: the user's
    # without a setup: the default budget (8 GB), and in every case the machine's memory
    assert levels(SDKOptions(), None)[0] == int(8e9 // slot)
    assert levels(SDKOptions(), 2112, mem_gb=61)[0] == 829  # a record from a larger machine, or an older setup
    assert levels(SDKOptions(mask_store_gb=64.0), None, mem_gb=61)[0] == 829
    assert z.budget_set(SDKOptions(mask_store_gb=16.0), {}) and not z.budget_set(SDKOptions(), {})
    assert z.budget_set(SDKOptions(), {"PGW_MASK_STORE_GB": "8"})  # asked for, even at the default's value


# ---- the stock on disk (mask_store_on_disk: the managed endpoint) --------------------------------------------
S14 = ModelShape.from_arch("qwen2.5-14b", 48, 5120, 13824, 40, 8, 128, 152064)
CTX = 32768  # Qwen2.5's context


def test_on_disk_stock_holds_one_request_of_the_whole_context_up_to_its_cap() -> None:
    """The numbers of docs/sdk/scaling.md and deploy/aws/customer/README.md: slot bytes x context."""
    assert [round(x.slot_bytes() / 1e6, 2) for x in (S7, S14, S32)] == [6.17, 9.26, 19.22]
    assert [round(CTX * x.slot_bytes() / 1e9) for x in (S7, S14, S32)] == [202, 303, 630]
    t7, why7 = z.on_disk_target(S7.slot_bytes(), CTX)
    t14, _ = z.on_disk_target(S14.slot_bytes(), CTX)
    t32, why32 = z.on_disk_target(S32.slot_bytes(), CTX)
    assert (t7, t14) == (CTX, CTX) and "whole context (32768 tokens)" in why7
    # 32B: the cap, about half the context, and the limit is said
    assert t32 == int(z.ON_DISK_MAX_GB * 1e9 // S32.slot_bytes()) == 16648
    assert "16648 of the 32768 tokens" in why32 and "mask_store_gb" in why32
    # a budget asked for wins in both directions
    assert z.on_disk_target(S32.slot_bytes(), CTX, budget_gb=640.0)[0] == CTX + 529  # 640 GB: the whole context
    small, why = z.on_disk_target(S7.slot_bytes(), CTX, budget_gb=32.0)
    assert small == int(32e9 // S7.slot_bytes()) == 5185 and "budget of 32 GB" in why
    # the disk limits it (90 % of what is free without the stock), never under one typical request
    disk = z.stock_fit(S7.slot_bytes(), disk_free_bytes=100 * GB, disk_share=z.ON_DISK_DISK_SHARE)
    got, why = z.on_disk_target(S7.slot_bytes(), CTX, disk=disk)
    assert got == int(100 * GB * 0.9 // S7.slot_bytes()) == 15660 and why.startswith("limited by the disk: 100 GB")
    full = z.stock_fit(S7.slot_bytes(), disk_free_bytes=0, disk_share=z.ON_DISK_DISK_SHARE)
    assert z.on_disk_target(S7.slot_bytes(), CTX, disk=full, floor=528)[0] == 528
    # what pgw setup sized for the demand is never undercut; an unknown context gets the cap
    assert z.on_disk_target(S32.slot_bytes(), 1024, at_least=2112) == (2112, "sized by pgw setup")
    assert z.on_disk_target(S7.slot_bytes(), None)[0] == int(320e9 // S7.slot_bytes())
    assert z.on_disk_target(1, CTX, budget_gb=1000.0)[0] == z.ON_DISK_MAX_SLOTS


def test_prompt_room_of_a_stock() -> None:
    # overcommit: the prompt and two chunks; the default admission: also max_tokens (in whole chunks) and a chunk
    assert z.prompt_room(2603, "overcommit") == 2587 and z.prompt_room(2603, "overcommit", 1024) == 2587
    assert z.prompt_room(2603, "entitled", 1024) == 2603 - 1024 - 24
    assert z.prompt_room(2603, "entitled", 1021) == 2603 - 1024 - 24
    assert z.prompt_room(10, "overcommit") == 0 and z.prompt_room(100, "entitled", 512) == 0


def test_the_engine_sizes_an_on_disk_stock_by_the_context_and_the_disk_not_by_memory(
        caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_MASK_STORE_GB", raising=False)
    import logging
    from types import SimpleNamespace

    from pgw.sdk.engine import Engine
    from pgw.sdk.options import SDKOptions

    slot = S7.slot_bytes()
    mem = z.stock_fit(slot, mem_bytes=61 * GB, model_bytes=8 * GB)  # what memory holds beside the model
    assert mem.slots == 6934

    def engine(opts: SDKOptions, disk_gb: float = 400) -> Any:
        both = z.stock_fit(slot, mem_bytes=61 * GB, model_bytes=8 * GB, disk_free_bytes=int(disk_gb * GB))
        disk = z.stock_fit(slot, disk_free_bytes=int(disk_gb * GB), disk_share=z.ON_DISK_DISK_SHARE)
        eng = SimpleNamespace(options=opts, _slot_bytes=lambda rt: slot)
        eng._stock_fit = lambda rt, s, on_disk=False: (disk, mem) if on_disk else both
        return eng

    rt = SimpleNamespace(max_context=CTX)
    off = engine(SDKOptions())
    assert Engine._mask_levels(off, rt, "plain", saved_target=2475)[0] == 2475  # as before: what setup sized
    assert Engine._cold_above(off, rt, 2475) is None
    on = engine(SDKOptions(mask_store_on_disk=True))
    with caplog.at_level(logging.INFO, logger="pgw.sdk.engine"):
        target, low = Engine._mask_levels(on, rt, "plain", saved_target=2475)
    assert target == CTX and low == CTX - 128  # the factory tops it up whenever a segment fits
    assert any("mask stock target: 32768 slots (202.2 GB): one request of the model's whole context" in
               r.getMessage() for r in caplog.records)
    # more than memory holds beside the model: the segments above that level are kept on disk only
    assert Engine._cold_above(on, rt, target) == 6934
    assert Engine._cold_above(on, rt, 5000) is None
    # a budget asked for (the template's MaskStoreGB) wins over setup's size, upward too
    asked = engine(SDKOptions(mask_store_on_disk=True, mask_store_gb=64.0))
    assert Engine._mask_levels(asked, rt, "plain", saved_target=2475)[0] == int(64e9 // slot) == 10371
    # a small disk limits it, and says so
    tight = engine(SDKOptions(mask_store_on_disk=True), disk_gb=100)
    assert Engine._mask_levels(tight, rt, "plain", saved_target=2475)[0] == 15660
    assert tight._stock_note[1].startswith("limited by the disk")
    # explicit slots stay the user's, and are never made cold
    explicit = engine(SDKOptions(mask_store_on_disk=True, mask_target_slots=3000))
    assert Engine._mask_levels(explicit, rt, "plain")[0] == 3000 and Engine._cold_above(explicit, rt, 3000) is None


def test_on_disk_option_from_the_environment_and_the_factory_gets_the_cold_level(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import dataclasses

    from pgw.sdk.factory import FactoryPlan, factory_env
    from pgw.sdk.options import SDKOptions

    assert SDKOptions().mask_store_on_disk is False
    monkeypatch.setenv("PGW_MASK_STORE_ON_DISK", "1")
    monkeypatch.setenv("PGW_MASK_ADMISSION", "overcommit")
    o = SDKOptions.from_env()
    assert o.mask_store_on_disk is True and o.mask_admission == "overcommit"
    monkeypatch.setenv("PGW_MASK_STORE_ON_DISK", "0")
    assert SDKOptions.from_env().mask_store_on_disk is False
    plan = FactoryPlan(model="m", pack_path=tmp_path, ring="K32A8", state_dir=tmp_path, store_root=tmp_path,
                       kek_file=tmp_path / "k", counter_file=tmp_path / "c", scheme="plain", check_field="ring",
                       masked_head=True, workers=1, threads=1, nice=19, target_slots=32768, low_water_slots=32640,
                       segment_slots=128, first_segment_slots=32)
    assert "PGW_MASKSTORE_COLD_ABOVE_SLOTS" not in factory_env(plan)
    cold = dataclasses.replace(plan, cold_above_slots=6935)
    env = factory_env(cold)
    assert env["PGW_MASKSTORE_COLD_ABOVE_SLOTS"] == "6935" and env["PGW_FACTORY_TARGET_SLOTS"] == "32768"
    from pgw.maskstore.config import MaskStoreSettings

    for k, v in env.items():
        if k.startswith("PGW_MASKSTORE_"):
            monkeypatch.setenv(k, v)
    assert MaskStoreSettings().cold_above_slots == 6935  # the factory child's store reads it


def test_default_layout_is_one_process_with_a_thread_per_core() -> None:
    """Without ``mask_per_core``: one process, a thread per mask core (one process per 16 threads). Twelve
    processes filled an empty 7B stock faster on a 32-vCPU client but slowed the requests themselves."""
    p = z.plan_masks(S7, _machine(4, "amx"), SAME_DC)
    assert (p.workers, p.threads, p.decode_threads) == (1, 3, 3) and p.layout_reason == "3 of 4 core(s) for masks"
    assert p.supply_slots_per_s == pytest.approx(W7 / (0.23 + 0.77 / 3), abs=0.05) and p.keeps_up
    aws = z.plan_masks(S7, _machine(32, "amx", cores=16, disk_write_mbps=750.0), LinkInfo(0.10, 4000, 4900),
                       threads_budget=12, same_zone=True)
    assert (aws.workers, aws.threads, aws.decode_threads) == (1, 12, 12)
    assert aws.max_slots_per_s == pytest.approx(0.9 * 750e6 / S7.slot_bytes(), abs=0.01)  # the disk's rate
    big = z.plan_masks(S7, _machine(40, "amx", mem_gb=256), SAME_DC)
    assert (big.workers, big.threads) == (3, 12)  # 38 mask cores: never more than 16 threads in one process
    # an explicit number of processes shares the mask cores
    four = z.plan_masks(S7, _machine(32, "amx", cores=16), SAME_DC, threads_budget=12, workers=4)
    assert (four.workers, four.threads) == (4, 3) and four.layout_reason == "mask_workers set explicitly"
