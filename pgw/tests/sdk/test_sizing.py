"""The automatic mask-supply rule (``pgw.sdk.sizing``): pure functions, no provider.

The numbers asserted here are the ones docs/sdk/onboarding.md states.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from pgw.sdk import sizing as z
from pgw.sdk.sizing import LinkInfo, MachineInfo, ModelShape

S7 = z.REF_7B
S32 = ModelShape.from_arch("qwen2.5-32b", 64, 5120, 27648, 40, 8, 128, 152064)
SAME_DC = LinkInfo(0.2, 25_000, 25_000)
GB = 1 << 30


def _machine(cpus: int, kernel: str = "amx", disk_gb: float = 500.0, mem_gb: float = 64.0) -> MachineInfo:
    return MachineInfo(cpus, kernel, int(mem_gb * GB), int(disk_gb * GB))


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
    p = z.plan_masks(S7, _machine(4, "amx"), SAME_DC)
    # 3 threads x 7.8 = 23.4 slots/s; demand 16.9 passes/s x 1.25 = 21.2
    assert p.scheme == "plain" and (p.workers, p.threads) == (1, 3) and p.keeps_up
    assert p.supply_slots_per_s == pytest.approx(23.4, abs=0.1) and 21 < p.demand_slots_per_s < 23
    assert p.sustained_tok_s == p.link_tok_s and not p.warnings
    assert p.stock_slots == 528 and p.target_slots == max(4 * 528, round(p.demand_slots_per_s * 120 + 0.5))
    assert p.options() == {"mask_scheme": "plain", "mask_workers": 1, "mask_threads": 3,
                           "mask_target_slots": p.target_slots}


def test_short_cpu_budget_keeps_plain_unless_assist_is_allowed_and_the_link_is_fast() -> None:
    weak = _machine(4, "avx2")  # 3 x 4.0 = 12 slots/s of 22 needed
    p = z.plan_masks(S7, weak, SAME_DC)
    assert p.scheme == "plain" and not p.keeps_up and "are not allowed" in p.reason
    assert p.sustained_tok_s == pytest.approx(12.0 / 1.25, abs=0.1)  # the masks bound the answer
    (w,) = [x for x in p.warnings if x.startswith("mask demand")]
    assert "pgw maskbox serve" in w and "PGW_MASK_ASSIST=auto" in w and "machine with about" in w
    a = z.plan_masks(S7, weak, SAME_DC, allow_assist=True)
    # pks-v3: 3 cores / 35 ms = 85.7 slots/s; the link (25 Gbit/s) is not the bound
    assert a.scheme == "pks-v3" and (a.workers, a.threads) == (3, 1) and a.keeps_up
    assert a.supply_slots_per_s == pytest.approx(85.7, abs=0.1)
    # a slow link: 100 Mbit/s carries 0.5 x 100 / (6.6 x 8) = 0.95 slots/s: plain stays
    slow = z.plan_masks(S7, weak, LinkInfo(0.2, 100, 100), allow_assist=True)
    assert slow.scheme == "plain" and slow.alternatives["pks-v3"] == pytest.approx(0.95, abs=0.01)
    # an unmeasured link never justifies provider-assisted masks
    blind = z.plan_masks(S7, _machine(2, "avx2"), LinkInfo(0.2), allow_assist=True)
    assert blind.scheme == "plain" and "not measured" in blind.reason


def test_sizes_follow_the_model_32b() -> None:
    m = _machine(16, "amx")
    p7, p32 = z.plan_masks(S7, m, SAME_DC), z.plan_masks(S32, m, SAME_DC)
    assert p7.scheme == "plain" and (p7.workers, p7.threads) == (1, 14)
    # 32B: 14 threads x 7.8 x 7.07 / 32.0 = 24.1 slots/s; the link allows 6.6 passes/s -> 8.3 slots/s needed
    assert p32.supply_slots_per_s == pytest.approx(14 * 7.8 * S7.weight_bytes() / S32.weight_bytes(), abs=0.01)
    assert p32.keeps_up and 6 < p32.link_tok_s < 7.5 and p32.link_tok_s < p7.link_tok_s / 2
    # the disk bounds the stock by the model's own slot size (19.2 MB at 32B)
    small = z.plan_masks(S32, _machine(16, "amx", disk_gb=20), SAME_DC)
    assert small.target_slots == int(20 * GB * 0.5 // S32.slot_bytes()) and any("free disk" in w
                                                                                 for w in small.warnings)
    # memory: the int8 weights must fit beside the client
    tight = z.plan_masks(S32, _machine(16, "amx", mem_gb=16), SAME_DC)
    assert any("memory" in w for w in tight.warnings)
    # big machines: one plain worker per 16 threads
    big = z.plan_masks(S32, _machine(66, "avx512_vnni"), SAME_DC)
    assert (big.workers, big.threads) == (4, 16)


def test_speculation_streams_and_fixed_schemes() -> None:
    m = _machine(8, "amx")
    one = z.plan_masks(S7, m, SAME_DC)
    spec = z.plan_masks(S7, m, SAME_DC, rows=4, tau=2.8)
    assert spec.link_tok_s > 1.5 * one.link_tok_s and spec.demand_slots_per_s > 2 * one.demand_slots_per_s
    assert spec.stock_slots == 256 + 4 * 256 + 16
    two = z.plan_masks(S7, m, SAME_DC, streams=2)
    assert two.demand_slots_per_s == pytest.approx(2 * one.demand_slots_per_s, rel=0.01)
    fixed = z.plan_masks(S7, _machine(4, "avx2"), SAME_DC, scheme="plain", allow_assist=True)
    assert fixed.scheme == "plain" and "explicitly" in fixed.reason
    fused = z.plan_masks(S7, m, SAME_DC, fused=True)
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
    assert z.scale_step("plain", 1, 16, 40)[:3] == ("plain", 3, 13)
    assert z.scale_step("pks-v3", 1, 1, 8)[:3] == ("pks-v3", 2, 1)
    assert z.scale_step("pks-v3", 8, 1, 8) is None
    assert z.assist_ok(S7, _machine(4, "avx2"), SAME_DC) and not z.assist_ok(S7, _machine(4, "avx2"), LinkInfo(0.2))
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
    p = z.plan_masks(S7, _machine(32, "amx"), LinkInfo(0.10, 4000, 4900), threads_budget=12, same_zone=True)
    assert p.link_tok_s == pytest.approx(at, abs=0.01) and p.sustained_tok_s == p.link_tok_s and p.keeps_up
    assert (p.workers, p.threads) == (1, 12)
