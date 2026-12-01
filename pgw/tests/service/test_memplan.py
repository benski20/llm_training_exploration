"""The provider memory plan (:mod:`pgw.service.memplan`): it reproduces the Kaggle 7B out-of-memory start-up from
shapes alone, its parts match what the code allocates, and the targets fit (7B on a 16 GB T4 and 24 GB cards,
32B on one 80 GB H100, 72B on one or two H100/H200)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from pgw.core.ringmm import offset_byte_rows, pad_weight_cuda, padded_shape
from pgw.service import memplan as mp
from pgw.service.memplan import GIB, GPUS, MODELS, MemConfig, plan_model


def test_run1_reproduces_the_kaggle_t4_oom() -> None:
    """results/kaggle/sdk-7b-validation/run1_7b: 'Tried to allocate 4.06 GiB ... 14.56 GiB total ... 13.23 GiB
    allocated by PyTorch' while warming up Qwen2.5-7B with the masked head on a T4."""
    p = plan_model("qwen2.5-7b", "t4", MemConfig(rev="run1"))
    d = p.devices[0]
    assert abs(d.steady["weights"] / GIB - 13.23) < 0.1  # both weight copies of every linear incl. the head
    assert abs(d.load["rowsum_int64_weight_copy"] / GIB - 4.06) < 0.01  # the head's int64 copy
    free_at_failure = GPUS["t4"].total_bytes - 13.53 * GIB
    assert d.load["rowsum_int64_weight_copy"] > free_at_failure
    assert not p.fits and d.peak_load > GPUS["t4"].total_bytes


def test_current_fits_the_targets() -> None:
    cfg = MemConfig()
    assert plan_model("qwen2.5-7b", "t4", cfg).fits
    for g in ("l4", "a10g", "rtx4090"):
        assert plan_model("qwen2.5-7b", g, cfg).fits, g
    assert plan_model("qwen2.5-32b", "h100-80", cfg).fits
    assert plan_model("qwen2.5-72b", "h100-80", cfg).fits
    assert plan_model("qwen2.5-72b", "h200", cfg).fits
    assert plan_model("qwen2.5-72b", "h100-80", MemConfig(tp=2)).fits
    assert plan_model("qwen2.5-72b", "h100-80", MemConfig(pipeline=2)).fits
    # and not where it cannot: 32B on one 24 GB card
    assert not plan_model("qwen2.5-32b", "l4", cfg).fits


def test_bfee514_still_fails_serving() -> None:
    """The first fix (one resident weight copy) still let one prefill-sized eager call take tens of GB: a
    4096-row call on 7B's gate_up alone needed ~15 GB, so the 7B plan does not fit a T4 or even an H100."""
    p = plan_model("qwen2.5-7b", "t4", MemConfig(rev="bfee514", masked_head=False))
    assert p.devices[0].serving["eager_call"] > 14 * GIB
    assert not p.fits
    assert not plan_model("qwen2.5-72b", "h100-80", MemConfig(rev="bfee514")).fits
    cur = plan_model("qwen2.5-7b", "t4", MemConfig(masked_head=False))
    assert cur.devices[0].serving["eager_call"] <= MemConfig().eager_work_bytes


def test_weights_match_the_padded_tensors() -> None:
    """The plan's weight bytes are the padded tensors the CUDA path allocates (pad_weight_cuda, run on CPU)."""
    shape = MODELS["qwen2.5-0.5b"]
    lins = shape.linears(True)
    sizes = {}
    for _, m, n in lins:
        if (m, n) not in sizes:
            sizes[(m, n)] = pad_weight_cuda(torch.zeros((m, n), dtype=torch.int8), "cpu").numel()
            assert sizes[(m, n)] == padded_shape(m, n)[0] * padded_shape(m, n)[1]
    want = sum(sizes[(m, n)] for _, m, n in lins)
    p = plan_model("qwen2.5-0.5b", "t4", MemConfig())
    assert p.devices[0].steady["weights"] == want
    # the published sizes: 7B's linears + head ~6.6 GiB int8, 72B's ~66.6 GiB
    assert abs(plan_model("qwen2.5-7b", "h100-80").devices[0].steady["weights"] / GIB - 6.58) < 0.02
    assert abs(plan_model("qwen2.5-72b", "h100-80").devices[0].steady["weights"] / GIB - 66.55) < 0.05


def test_tensor_parallel_splits_rows_and_keeps_the_head_on_the_first_device() -> None:
    one = plan_model("qwen2.5-72b", "h100-80", MemConfig(tp=1, masked_head=False)).devices[0].steady["weights"]
    two = plan_model("qwen2.5-72b", "h100-80", MemConfig(tp=2, masked_head=True))
    head = 152064 * 8192
    w0, w1 = (d.steady["weights"] for d in two.devices)
    assert abs(w1 - one / 2) < 0.01 * one and abs(w0 - w1 - head) < 0.01 * one


def test_legacy_core_model_matches_measured_allocations() -> None:
    """The model of the old combine (used for the bfee514/run1 plans) is checked like the current one."""
    from pgw.core.ringmm import cpu_int8_available
    from tests.core.alloc_tracker import AllocPeak
    from tests.core.test_ringmm_memory import _legacy_offset_byte_core

    if not cpu_int8_available():
        pytest.skip("CPU torch._int_mm unavailable or inexact")
    for k, b, m, n in [(32, 9, 160, 64), (40, 40, 96, 288), (56, 3, 64, 32)]:
        w = torch.randint(-128, 128, (m, n), dtype=torch.int8)
        x = torch.randint(0, 1 << k, (b, n))
        rs = w.to(torch.int64).sum(1)
        with AllocPeak(exclude=[x, w, rs]) as t:
            _legacy_offset_byte_core(x, k, w, rs, offset_byte_rows(k, b))
        model = mp._legacy_core_bytes(k, b, n, n, m)
        assert 0.8 * model <= t.peak <= 1.25 * model, (k, b, t.peak, model)


def test_check_fit_message() -> None:
    """The registry's advisory pre-load check: None when the plan fits, else the shortfall and the breakdown."""
    lins = MODELS["qwen2.5-7b"].linears(True)
    assert mp.check_fit("7b", lins, GPUS["t4"], MemConfig()) is None
    msg = mp.check_fit("7b", lins, GPUS["t4"], MemConfig(), resident=[int(10 * GIB)])
    assert msg is not None and "short" in msg and "weights" in msg and "Tesla T4" in msg
    assert mp.check_fit("7b", lins, GPUS["t4"], MemConfig(rev="run1")) is not None


def test_cli_table_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert mp.main(["--model", "qwen2.5-7b", "--gpu", "t4", "--gpu", "h100-80", "--tp", "1,2"]) == 0
    out = capsys.readouterr().out
    assert "| qwen2.5-7b | t4 | 1 |" in out and "| qwen2.5-7b | h100-80 | 2 |" in out
    assert mp.main(["--model", "qwen2.5-72b", "--gpu", "h100-80", "--json", "--rev", "bfee514"]) == 0
    d = json.loads(capsys.readouterr().out.splitlines()[0])
    assert d["fits"] is False and d["rev"] == "bfee514" and "eager_call" in d["serving"]


# ---- the whole service: base model plus fused lane entries / model variants (RunPod 2026-12-01, runs 2 and 3) ----
def test_fused_entry_shape_is_the_served_item_table() -> None:
    """7B's fused entry as the service derives it: 58 items (the run's log: 'K56A12C53, 58 items')."""
    e = mp.fused_entry_shape("qwen2.5-7b")
    assert len(e.items) == 58
    assert e.items[0] == (3584, 4608, 0)  # layer 0's qkv, single
    assert e.items[1] == (3584, 3584, 37888)  # (o, gate_up)
    assert e.items[2] == (18944, 3584, 4608)  # (down, next qkv)
    assert e.items[-2] == (18944, 3584, 0) and e.items[-1] == (18944, 3584, 152064)  # last down; with the head
    assert len(mp.fused_entry_shape("qwen2.5-7b", head=False).items) == 57


def _kernel_copy(m: int, n: int) -> int:
    mpad, npad = padded_shape(m, n)
    return mpad * npad + 8 * mpad + 16 * m


def test_lane_entry_bytes_arithmetic() -> None:
    """Every part by hand on a two-item entry: a single (n=64, m=32) and a pair (n=64, m1=32, m2=96)."""
    cfg = MemConfig(lane_max_rows=4, fused_split=2, lane_graph_bytes=1000)
    e = mp.LaneEntryShape("t", ((64, 32, 0), (64, 32, 96)), k=56, maskgen=True)
    p = mp.lane_entry_bytes(e, cfg)
    assert p["weights"] == 32 * 64 + (32 * 64 + 96 * 32)  # one unpadded int8 copy per item and stage
    assert p["multipliers"] == 8 * 32  # int64 per first-stage row, pairs only
    r, bpe = 4, 7
    single = r * 64 * bpe + r * 64 * 8 + r * 32 * 8 + r * 32 * bpe + 2 * r * 8 * 32 + 2 * r * 8 * 1
    pair = r * 96 * bpe + r * 96 * 8 + r * 32 * 8 + r * 128 * bpe + 2 * r * 8 * 32 + 2 * r * 8 * 96
    assert p["row_buffers"] == single + pair
    assert p["lane_graphs"] == 2 * 4 * 1000  # one graph per item and row count
    # maskgen kernels: one padded copy per LINEAR (the first stage is the same linear in both items), with its
    # row sums and two int64 per-row constants
    assert p["maskgen_weight_copies"] == _kernel_copy(32, 64) + _kernel_copy(96, 32)
    assert "maskgen_weight_copies" not in mp.lane_entry_bytes(mp.LaneEntryShape("t", e.items, maskgen=False), cfg)
    assert mp.lane_entry_bytes(e, MemConfig(lane=False))["lane_graphs"] == 0
    # a long stage gets one split-K partial, a short one several
    long = mp.lane_entry_bytes(mp.LaneEntryShape("l", ((64, 32, 32768),), maskgen=False),
                               MemConfig(lane_max_rows=1, fused_split=8))
    assert long["row_buffers"] == 96 * 7 + 96 * 8 + 32 * 8 + 32800 * 7 + 8 * 8 * 32 + 1 * 8 * 32768


def test_reserve_and_hint_job_arithmetic() -> None:
    cfg = MemConfig()
    lins = MODELS["qwen2.5-7b"].linears(True)
    # per linear, ring and row count (run 2 captured 4,274 of 4,472 graphs: these 3,616 plus 8 per fused item)
    assert mp.lane_graph_count(lins, cfg) == 113 * 4 * 8
    assert mp.lane_graph_count(lins, MemConfig(cuda_graphs=False)) == 0
    assert mp.hint_job_bytes(1000, MemConfig(hint_block_rows=100), cols=10) == (
        100 * 1000 + 1000 * 10 * 12 + 100 * 10 * 36)
    res = mp.service_reserve_bytes(lins, GPUS["rtx4090"], cfg)
    d = plan_model("qwen2.5-7b", "rtx4090", cfg).devices[0]
    assert res["eager_call"] == d.serving["eager_call"] and res["maskgen_items"] == d.serving["maskgen_items"]
    assert res["lane_graphs"] == 3616 * cfg.lane_graph_bytes
    assert res["hint_job"] == mp.hint_job_bytes(18944, cfg)
    assert "hint_job" not in mp.service_reserve_bytes(lins, GPUS["rtx4090"], MemConfig(provision_hint=False))


def test_service_plan_refuses_the_variant_on_24gb_and_fits_48gb() -> None:
    """Run 2 (RTX 4090, 24 GB): the 7B, its fused entry and the variant filled the card (23.5 of 23.5 GiB) while the
    old plan, which looked at the base model only, said it fits. Run 3 (L40S, 48 GB) started cleanly."""
    lins = MODELS["qwen2.5-7b"].linears(True)
    ents = [mp.fused_entry_shape("qwen2.5-7b", name="fused"),
            mp.fused_entry_shape("qwen2.5-7b", name="qwen2.5-7b-instruct-fast", variant=True)]
    assert plan_model("qwen2.5-7b", "rtx4090").fits  # all the service checked before
    small = mp.plan_service(lins, GPUS["rtx4090"], ents)
    assert not small.fits and [e.name for e in small.refused] == ["fused", "qwen2.5-7b-instruct-fast"]
    assert small.peak <= GPUS["rtx4090"].total_bytes  # what is served fits
    # what was resident at start-up alone (three weight sets, buffers, graphs; no maskgen copy, no request yet)
    # already exceeds the card: the run's out-of-memory during the lane's graph capture
    at_start = (sum(v for k, v in small.base.items() if k not in ("eager_call", "maskgen_items", "hint_job"))
                + sum(v for e in small.entries for k, v in e.parts.items() if k != "maskgen_weight_copies"))
    assert at_start > GPUS["rtx4090"].total_bytes
    # the variant alone (without the base's fused entry) does not fit 24 GB either
    assert not mp.plan_service(lins, GPUS["rtx4090"], ents[1:]).fits
    big = mp.plan_service(lins, GPUS["l40s"], ents)
    assert big.fits and 0 < big.headroom < 6 * GIB and not big.refused
    msg = small.refused[1].message("RTX 4090 24GB")
    assert "does not fit" in msg and "GiB short" in msg and "maskgen_weight_copies" in msg
    assert any("refused: fused, qwen2.5-7b-instruct-fast" in ln for ln in small.lines())
    s = big.summary()
    assert s["fits"] is True and s["entries"][1]["variant"] is True  # type: ignore[index]


def test_admit_entries_in_order_and_live() -> None:
    cfg = MemConfig(lane=False)
    a = mp.LaneEntryShape("a", ((1024, 1024, 0),), maskgen=False)
    need = sum(mp.lane_entry_bytes(a, cfg).values())
    big = mp.LaneEntryShape("big", ((4096, 4096, 4096),), maskgen=False)
    ds = mp.admit_entries(10_000_000, 10_000_000 - 2 * need, [a, big, a, a], cfg)
    assert [d.fits for d in ds] == [True, False, True, False]  # a refused entry takes nothing
    assert ds[2].free_before == need and ds[3].free_before == 0
    # live: capacity - resident - reserve - pending
    assert mp.admit_live(100 + need, 40, 30, 30, a, cfg).fits
    d = mp.admit_live(100 + need, 40, 30, 31, a, cfg)
    assert not d.fits and d.free_before == need - 1
    # resident given: it replaces the planned resident tensors, the reserve is added
    lins = MODELS["qwen2.5-7b"].linears(True)
    sp = mp.plan_service(lins, GPUS["l40s"], [], resident=int(7 * GIB))
    assert sp.base["resident"] == 7 * GIB and "weights" not in sp.base and sp.base["lane_graphs"] > 0


def test_cli_service_plan(capsys: pytest.CaptureFixture[str]) -> None:
    assert mp.main(["--model", "qwen2.5-7b", "--gpu", "rtx4090", "--gpu", "l40s", "--fused-entries", "2"]) == 0
    out = capsys.readouterr().out
    assert "does not fit RTX 4090 24GB" in out and "L40S 48GB" in out and "planned peak" in out
    assert mp.main(["--model", "qwen2.5-7b", "--gpu", "l40s", "--fused-entries", "2", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["fits"] is True


class _Reg:
    rings = ("K32A12C27", "K40A12")
    cuda_graphs = True
    cuda_graph_buckets = (32, 64, 128)

    def __init__(self, models: list[object]):
        self._m = models

    def models(self) -> list[object]:
        return self._m


def _gate_state() -> SimpleNamespace:
    specs = tuple(SimpleNamespace(id=SimpleNamespace(key=k), out_features=m, in_features=n)
                  for k, m, n in MODELS["qwen2.5-7b"].linears(False))
    head = SimpleNamespace(id=SimpleNamespace(key="28.lm_head"), out_features=152064, in_features=3584)
    base = SimpleNamespace(fingerprint="aa", base_fingerprint=None, specs=specs)
    with_head = SimpleNamespace(fingerprint="bb", base_fingerprint="aa", specs=(*specs, head))
    return SimpleNamespace(registry=_Reg([base, with_head]), settings=SimpleNamespace(provision=True), refused={})


def _weights_7b() -> SimpleNamespace:
    """A stand-in with the 7B fused item table's shapes (the gate reads shapes only)."""
    n_layers = MODELS["qwen2.5-7b"].layers

    def lin(key: str, m: int, n: int) -> SimpleNamespace:
        return SimpleNamespace(key=key, m=m, n=n)

    return SimpleNamespace(
        num_layers=n_layers, qkv=[lin(f"{i}.qkv/f2", 4608, 3584) for i in range(n_layers)],
        o=[lin(f"{i}.o", 3584, 3584) for i in range(n_layers)],
        gu=[lin(f"{i}.gate_up/f2", 37888, 3584) for i in range(n_layers)],
        down=[lin(f"{i}.down", 3584, 18944) for i in range(n_layers)],
        head=lin(f"{n_layers}.lm_head/f2", 152064, 3584))


def test_memory_gate_refuses_records_and_logs(monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    """The live gate with the device's numbers injected: after the 7B and its head loaded (7.1 GiB allocated) a
    24 GB card takes neither the variant nor the fused entry; a 48 GB card takes both. A refusal lands in
    ``state.refused`` (what /readyz and the client's error show) and in the log, with the plan."""
    import logging

    from pgw.service import fused2_lane as fl

    w = _weights_7b()
    monkeypatch.setenv(fl.ENV_MASKGEN, "1")
    monkeypatch.delenv(fl.ENV_MEMPLAN, raising=False)
    monkeypatch.setattr(fl, "_device_memory", lambda dev: ("RTX 4090", GPUS["rtx4090"].total_bytes, int(7.1 * GIB)))
    st = _gate_state()
    g = fl.MemoryGate(st, "cpu", max_rows=8)
    with caplog.at_level(logging.INFO, logger="pgw.service.fused2_lane"):
        why = g.admit(w, "qwen2.5-7b-instruct-fast", variant=True)
    assert why is not None and "does not fit RTX 4090" in why and "GiB short" in why
    assert st.refused == {"qwen2.5-7b-instruct-fast": why}
    assert "memory plan:" in caplog.text and "reserved for the loaded models' serving" in caplog.text
    assert g.pending == 0  # a refused entry reserves nothing
    # the reserve counts the base's linears once and the head once: 113 linears x 2 rings x 8 rows of lane graphs
    cfg, lins = g._config()
    assert len(lins) == 113 and cfg.rings_k == (32, 40) and mp.lane_graph_count(lins, cfg) == 113 * 2 * 8

    monkeypatch.setattr(fl, "_device_memory", lambda dev: ("L40S", GPUS["l40s"].total_bytes, int(7.1 * GIB)))
    st2 = _gate_state()
    g2 = fl.MemoryGate(st2, "cpu", max_rows=8)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pgw.service.fused2_lane"):
        assert g2.admit(w, "qwen2.5-7b-instruct-fast", variant=True) is None
    assert "needs" in caplog.text and "GiB of GPU memory" in caplog.text  # the plan is logged when it fits too
    assert g2.pending > 6 * GIB  # its lane graphs and maskgen copies come later: kept reserved
    # the next entry sees the first one's weights as allocated (14.3 GiB now) and its later parts as pending
    monkeypatch.setattr(fl, "_device_memory", lambda dev: ("L40S", GPUS["l40s"].total_bytes, int(14.3 * GIB)))
    assert g2.admit(w, "the fused schedule of qwen2.5-7b-instruct") is None
    assert st2.refused == {}


def test_memory_gate_modes_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.core.errors import ConfigError
    from pgw.service import fused2_lane as fl

    w = _weights_7b()
    st = _gate_state()
    monkeypatch.setenv(fl.ENV_MASKGEN, "1")
    assert fl.MemoryGate(st, "cpu").admit(w, "v") is None  # the CPU has no plan: everything loads
    monkeypatch.setattr(fl, "_device_memory", lambda dev: ("RTX 4090", GPUS["rtx4090"].total_bytes, int(7.1 * GIB)))
    monkeypatch.setenv(fl.ENV_MEMPLAN, "warn")
    assert fl.MemoryGate(st, "cpu").admit(w, "v") is None and st.refused == {}
    monkeypatch.setenv(fl.ENV_MEMPLAN, "strict")
    with pytest.raises(ConfigError, match="the service does not start"):
        fl.MemoryGate(st, "cpu").admit(w, "v")
    monkeypatch.setenv(fl.ENV_MEMPLAN, "sometimes")
    with pytest.raises(ConfigError, match="enforce, strict or warn"):
        fl.MemoryGate(st, "cpu")
    # a plan that cannot be computed never stops the service
    monkeypatch.setenv(fl.ENV_MEMPLAN, "enforce")

    def broken(dev: object) -> None:
        raise RuntimeError("no device")

    monkeypatch.setattr(fl, "_device_memory", broken)
    assert fl.MemoryGate(st, "cpu").admit(w, "v") is None
