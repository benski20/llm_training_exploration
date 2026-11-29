"""Hybrid fused schedule: sequential layers (2 trips) and converted parallel layers with closed-form surrogate tables
(1 trip) in one model (prototype, default off; ``research/reviews/parallel-conversion.md``).

Proven on tiny 4-layer Qwen2 / Llama packs with random surrogate tables: masked == plain bit for bit for mixed
plans (every transition seq -> par, par -> seq, par -> par, a parallel last layer with the folded head); trips per
pass ``1 + L + sequential layers``; every returned value passes range + Freivalds (2 checks per pair trip, 1 per
single) and tampering raises on both trip kinds; the provider sees only uniform ring elements, no payload row twice;
all-parallel without a surrogate equals the existing parallel schedule bit for bit; close to the float64 hybrid
reference; the surrogate file's manifest is verified at load (hashes, fingerprint, base pack, shapes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core.errors import ConfigError, IntegrityError
from pgw.core.ring import RingParams
from pgw.engine import InMemoryPack, SequenceInput, TransformerModel
from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2PlainBackend, Fused2Provider
from pgw.engine.fused_parallel import (
    HybridWeights,
    ParallelWeights,
    enable_fused_hybrid,
    enable_fused_parallel,
    hybrid_float_reference,
)
from pgw.modelpack.parallel_surrogate import (
    LayerSurrogate,
    ParallelSurrogate,
    from_tables,
    load_surrogate,
    save_surrogate,
)

from .conftest import save_tiny_variant

RING = RingParams(56, 12, 53)
L4 = 4


@pytest.fixture(scope="module", params=["qwen2", "llama"])
def pack4(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> InMemoryPack:
    d = save_tiny_variant(tmp_path_factory.mktemp(f"h4{request.param}"), request.param, 11, num_hidden_layers=L4)
    return InMemoryPack.from_hf(d, name=f"tiny-{request.param}-4")


def _surrogate(pack: InMemoryPack, parallel: list[int], *, down: bool = True, seed: int = 3,
               stale: tuple[int, ...] = (), seq_down: tuple[int, ...] = ()) -> ParallelSurrogate:
    """Random but plausible tables: G = W_gu diag(g2) + noise (+ bias), down = W_down + noise; ``stale`` layers
    (form T) keep gate_up and refit down; ``seq_down`` sequential layers refit only down."""
    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear

    g = torch.Generator().manual_seed(seed)
    layers = {}

    def noisy_down(i: int) -> torch.Tensor:
        wd, _ = _float_linear(pack, i, LinearKind.DOWN)
        return (wd + 0.05 * torch.randn(wd.shape, generator=g, dtype=torch.float64) * wd.abs().mean()).float()

    for i in parallel:
        D = noisy_down(i) if down else None
        if i in stale:
            layers[i] = LayerSurrogate(None, None, D, stale=True)
            continue
        wg, _ = _float_linear(pack, i, LinearKind.GATE_UP)
        g2 = pack.load_plain(f"layers.{i}.post_attn_norm", dtype=torch.float32).to(torch.float64)
        G = wg * g2[None, :] + 0.05 * torch.randn(wg.shape, generator=g, dtype=torch.float64) * wg.abs().mean()
        b = 0.02 * torch.randn(wg.shape[0], generator=g, dtype=torch.float64)
        layers[i] = LayerSurrogate(G.float(), b.float(), D)
    for i in seq_down:
        layers[i] = LayerSurrogate(None, None, noisy_down(i))
    return ParallelSurrogate(L4, parallel, layers, form="GD" if down else "G",
                             base_fingerprint=str(getattr(pack, "fingerprint", "")))


def _model(pack: InMemoryPack, be: Any, w: HybridWeights, head_fold: bool) -> TransformerModel:
    m = TransformerModel(pack, be)
    enable_fused_hybrid(m, w, RING, head_fold=head_fold)
    return m


def _run(model: TransformerModel) -> list[Any]:
    g = torch.Generator().manual_seed(5)
    v = model.vocab_size
    caches = [model.new_cache(48), model.new_cache(48)]
    prompts = [torch.randint(0, v, (5,), generator=g), torch.randint(0, v, (2,), generator=g)]
    out: list[Any] = model.forward_batch([SequenceInput(p, c, all_logits=True)
                                          for p, c in zip(prompts, caches, strict=True)])
    last = [o[-1] for o in out]
    for _ in range(3):
        nxt = [torch.tensor([int(lg.argmax())]) for lg in last]
        last = model.forward_batch([SequenceInput(t, c) for t, c in zip(nxt, caches, strict=True)])
        out += last
    c3 = model.new_cache(16)
    out += model.forward_batch([SequenceInput(torch.randint(0, v, (4,), generator=g), c3)])
    return out


#: (parallel layers, stale-attention layers among them, sequential layers with a refit down)
PLANS = [([0, 2], (), ()), ([1, 2], (), (0,)), ([3], (), ()), ([0, 1, 2, 3], (), ()), ([], (), ()),
         ([1, 2, 3], (2, 3), (0,)), ([1, 3], (1,), ()), ([0, 2, 3], (3,), (1,))]


def _pid(p: Any) -> str:
    par, stale, sd = p
    return ("par" + "".join(map(str, par)) if par else "allseq") + ("_t" + "".join(map(str, stale)) if stale else "") \
        + ("_d" + "".join(map(str, sd)) if sd else "")


@pytest.mark.parametrize("plan_", PLANS, ids=_pid)
@pytest.mark.parametrize("head_fold", [True, False], ids=["head_fold", "gateway_head"])
def test_masked_equals_plain_hybrid(pack4: InMemoryPack, plan_: Any, head_fold: bool) -> None:
    plan, stale, sd = plan_
    sur = _surrogate(pack4, plan, stale=stale, seq_down=sd) if plan or sd else None
    w = HybridWeights(pack4, parallel=plan, surrogate=sur, head=True)
    ref = _run(_model(pack4, Fused2PlainBackend(RING), w, head_fold))
    prov = Fused2Provider(w, RING.k)  # type: ignore[arg-type]
    prov.record = True
    be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(w, RING))  # type: ignore[arg-type]
    m = _model(pack4, be, w, head_fold)
    got = _run(m)
    for a, b in zip(ref, got, strict=True):
        assert torch.equal(a, b)
    n_seq = L4 - len(plan)
    assert w.trips_per_pass() == 1 + L4 + n_seq
    assert m._trip_plan() == (1 + L4 + n_seq, False)
    rows: set[bytes] = set()
    for _k, arr in prov.seen:
        assert int(arr.min()) >= 0 and int(arr.max()) < (1 << RING.k)
        if arr.shape[-1] >= 32:
            assert int((arr >> (RING.k - 4)).max()) > 0
        for r in arr.reshape(-1, arr.shape[-1]):
            key = r.numpy().tobytes()
            assert key not in rows  # one-time masks: no payload row ever repeats
            rows.add(key)
    # one decode pass: every trip's outputs checked (2 per pair, 1 per single)
    c = m.new_cache(8)
    m.forward(torch.tensor([3]), c)
    be.f2.trips = be.f2.checks = 0
    m.forward(torch.tensor([4]), c)
    trips = 1 + L4 + n_seq
    assert be.f2.trips == trips
    singles = 1 + (0 if head_fold else 1)  # layer 0's input; the last trip without the folded head
    assert be.f2.checks == 2 * (trips - singles) + singles


def test_prefilled_masks_equal_lazy(pack4: InMemoryPack) -> None:
    plan = [1, 2]
    w = HybridWeights(pack4, surrogate=_surrogate(pack4, plan), head=True)
    ref = _run(_model(pack4, Fused2PlainBackend(RING), w, True))
    src = Fused2MaskSource(w, RING)
    assert [(a.key, None if b is None else b.key) for a, b in src.trip_plan()] == \
        [(a.key, None if b is None else b.key) for a, b in w.trip_plan()]
    src.prefill(64)
    be = Fused2MaskedBackend(RING, Fused2Provider(w, RING.k), src)  # type: ignore[arg-type]
    got = _run(_model(pack4, be, w, True))
    for a, b in zip(ref, got, strict=True):
        assert torch.equal(a, b)
    assert src.stock_hits > 0


def test_all_parallel_equals_parallel_schedule(pack4: InMemoryPack) -> None:
    hw = HybridWeights(pack4, head=True)
    pw = ParallelWeights(pack4, bits=8, head=True)
    for a, b in zip(hw.all_linears(), pw.all_linears(), strict=True):
        assert a.key == b.key and torch.equal(a.w8, b.w8) and torch.equal(a.scale, b.scale)
        assert (a.hmul is None) == (b.hmul is None) and (a.hmul is None or torch.equal(a.hmul, b.hmul))
    mh = TransformerModel(pack4, Fused2PlainBackend(RING))
    enable_fused_hybrid(mh, hw, RING, head_fold=True)
    mp = TransformerModel(pack4, Fused2PlainBackend(RING))
    enable_fused_parallel(mp, pw, RING, head_fold=True)
    for a, b in zip(_run(mh), _run(mp), strict=True):
        assert torch.equal(a, b)


class _Evil(Fused2Provider):
    def __init__(self, w: Any, k: int, target: str, what: str):
        super().__init__(w, k)
        self.target, self.what = target, what

    def pair(self, k1: str, k2: str, r_hat: torch.Tensor, x_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, z = super().pair(k1, k2, r_hat, x_hat)
        if self.target not in k1:
            return h, z
        mk = (1 << self.k) - 1
        if self.what == "H":
            h = h.clone()
            h.view(-1)[1] = (h.view(-1)[1] + 1) & mk
        elif self.what == "Z":
            z = z.clone()
            z.view(-1)[-1] = (z.view(-1)[-1] + (1 << 30)) & mk
        elif self.what == "H_consistent":
            h = h.clone()
            h.view(-1)[0] = (h.view(-1)[0] - 7) & mk
            z = self._w[k2].matmul(h, self.k)
        return h, z


@pytest.mark.parametrize("target", ["1.o/h", "2.o+down/s", "0.o+down/s"])
@pytest.mark.parametrize("what", ["H", "Z", "H_consistent"])
def test_tamper_detected(pack4: InMemoryPack, target: str, what: str) -> None:
    plan = [0, 2]
    w = HybridWeights(pack4, surrogate=_surrogate(pack4, plan), head=True)
    assert any(lin.key == target for lin in w.all_linears())
    be = Fused2MaskedBackend(RING, _Evil(w, RING.k, target, what), Fused2MaskSource(w, RING))  # type: ignore[arg-type]
    m = _model(pack4, be, w, True)
    with pytest.raises(IntegrityError):
        m.forward(torch.tensor([1, 2, 3]), m.new_cache(8))


@pytest.mark.parametrize("plan_", [([0, 2], ()), ([1, 2, 3], ()), ([], ()), ([1, 2, 3], (1, 3))],
                         ids=["p02", "p123", "allseq", "p123_t13"])
def test_close_to_float_hybrid_reference(pack4: InMemoryPack, plan_: Any) -> None:
    plan, stale = plan_
    sur = _surrogate(pack4, plan, stale=stale) if plan else None
    w = HybridWeights(pack4, parallel=plan, surrogate=sur, head=True)
    ids = torch.arange(1, 9)
    m = _model(pack4, Fused2PlainBackend(RING), w, True)
    a = m.forward(ids, m.new_cache(16), all_logits=True).double()
    b = hybrid_float_reference(pack4, ids, plan, sur)
    err = float((a - b).abs().max())
    assert 0 < err < 0.03 * float(b.abs().max()), err
    assert float((a.argmax(-1) == b.argmax(-1)).float().mean()) >= 0.75


def test_surrogate_changes_the_model(pack4: InMemoryPack) -> None:
    ids = torch.arange(1, 9)
    plain = hybrid_float_reference(pack4, ids, [1, 2])
    sur = hybrid_float_reference(pack4, ids, [1, 2], _surrogate(pack4, [1, 2]))
    assert float((plain - sur).abs().max()) > 1e-3
    w0 = HybridWeights(pack4, parallel=[1, 2], head=True)
    w1 = HybridWeights(pack4, surrogate=_surrogate(pack4, [1, 2]), head=True)
    assert w0.fingerprint != w1.fingerprint
    assert w0.trips_per_pass() == w1.trips_per_pass() == 1 + L4 + 2
    # the surrogate adds no provider weights or wire elements: identical shapes, trip by trip
    assert [(a.n, a.m, None if b is None else (b.n, b.m)) for a, b in w0.trip_plan()] == \
        [(a.n, a.m, None if b is None else (b.n, b.m)) for a, b in w1.trip_plan()]


def test_surrogate_file_roundtrip_and_checks(pack4: InMemoryPack, tmp_path: Path) -> None:
    s = _surrogate(pack4, [1, 2])
    m = save_surrogate(tmp_path / "s", s)
    t = load_surrogate(tmp_path / "s", base_fingerprint=s.base_fingerprint)
    assert t.fingerprint == s.fingerprint == m["fingerprint"] and t.parallel == [1, 2]
    for i in (1, 2):
        assert torch.equal(t.layers[i].gate_up, s.layers[i].gate_up)
        assert torch.equal(t.layers[i].down, s.layers[i].down)
    a = HybridWeights(pack4, surrogate=s, head=True)
    b = HybridWeights(pack4, surrogate=t, head=True)
    assert a.fingerprint == b.fingerprint
    with pytest.raises(ConfigError):
        load_surrogate(tmp_path / "s", base_fingerprint="other")
    # manifest edited: fingerprint mismatch
    mf = json.loads((tmp_path / "s" / "surrogate.json").read_text())
    mf["parallel"] = [1]
    (tmp_path / "s" / "surrogate.json").write_text(json.dumps(mf))
    with pytest.raises(ConfigError):
        load_surrogate(tmp_path / "s")
    # tensor edited: hash mismatch
    save_surrogate(tmp_path / "s2", s)
    from safetensors.torch import load_file, save_file

    tens = load_file(str(tmp_path / "s2" / "surrogate.safetensors"))
    tens["layers.1.down"][0, 0] += 1.0
    save_file(tens, str(tmp_path / "s2" / "surrogate.safetensors"))
    with pytest.raises(ConfigError):
        load_surrogate(tmp_path / "s2")


def test_bad_surrogates_refused(pack4: InMemoryPack) -> None:
    s = _surrogate(pack4, [1])
    s.layers[1].down = s.layers[1].down[:, :-1]
    with pytest.raises(ConfigError):
        HybridWeights(pack4, surrogate=s)
    s = _surrogate(pack4, [1])
    s.layers[1].gate_up[0, 0] = float("nan")
    with pytest.raises(ConfigError):
        HybridWeights(pack4, surrogate=s)
    with pytest.raises(ConfigError):
        HybridWeights(pack4, parallel=[0], surrogate=_surrogate(pack4, [1]))
    with pytest.raises(ConfigError):
        ParallelSurrogate(L4, [5])
    with pytest.raises(ConfigError):
        ParallelSurrogate(L4, [1], {2: LayerSurrogate(torch.zeros(1, 1))})  # gate_up on a sequential layer
    ParallelSurrogate(L4, [1], {2: LayerSurrogate(down=torch.zeros(1, 1))})  # a sequential refit down is fine
    with pytest.raises(ConfigError):
        ParallelSurrogate(L4, [0], {0: LayerSurrogate(stale=True)})  # no stale attention before layer 0
    with pytest.raises(ConfigError):
        ParallelSurrogate(L4, [1], {1: LayerSurrogate(torch.zeros(1, 1), stale=True)})


def test_from_tables_layout(pack4: InMemoryPack) -> None:
    s = _surrogate(pack4, [2])
    G = torch.cat([s.layers[2].gate_up, s.layers[2].gate_up_bias[:, None]], 1)
    t = from_tables(L4, [2], {2: {"G": G, "down": s.layers[2].down}})
    assert torch.equal(t.layers[2].gate_up, s.layers[2].gate_up)
    assert torch.equal(t.layers[2].gate_up_bias, s.layers[2].gate_up_bias)


def test_defaults_unchanged(pack4: InMemoryPack) -> None:
    from pgw.engine import PlainBackend

    m = TransformerModel(pack4, PlainBackend(pack4, RingParams(32, 12, 27)))
    assert m.schedule is None and m.head_mode is None
    assert m._trip_plan() == (4 * L4, False)


STALE = ([1, 2, 3], (2, 3), (0,))


def test_stale_attention_is_pass_independent(pack4: InMemoryPack) -> None:
    """A prompt in one pass or split over passes (prefill chunks, decode) gives the same logits bit for bit: the
    stale attention reads only earlier layers' values of the same and earlier positions (stale KV cache)."""
    plan, stale, sd = STALE
    w = HybridWeights(pack4, surrogate=_surrogate(pack4, plan, stale=stale, seq_down=sd), head=True)
    m = _model(pack4, Fused2PlainBackend(RING), w, True)
    ids = torch.tensor([5, 9, 2, 7, 1, 4, 8])
    whole = m.forward(ids, m.new_cache(16), all_logits=True)
    c = m.new_cache(16)
    parts = [m.forward(ids[:3], c, all_logits=True), m.forward(ids[3:5], c, all_logits=True)]
    parts += [m.forward(ids[j : j + 1], c, all_logits=True) for j in (5, 6)]
    assert torch.equal(whole, torch.cat([p.reshape(-1, whole.shape[-1]) for p in parts]))


def test_stale_wire_and_provider_cost(pack4: InMemoryPack) -> None:
    plan, stale, sd = STALE
    w0 = HybridWeights(pack4, surrogate=_surrogate(pack4, plan, seq_down=sd), head=True)
    w1 = HybridWeights(pack4, surrogate=_surrogate(pack4, plan, stale=stale, seq_down=sd), head=True)
    assert w0.trips_per_pass() == w1.trips_per_pass()
    ex = w1.extra_elements()
    a = pack4.arch
    nq, nk = a.num_heads * a.head_dim, a.num_kv_heads * a.head_dim
    assert ex["up"] == 2 * (nq + a.hidden_size) and ex["down"] == 2 * (a.hidden_size + nq + 2 * nk)
    assert w0.extra_elements() == {"up": 0, "down": 0, "provider_macs": 0}
    up, down = [], []
    for w in (w0, w1):
        be = Fused2MaskedBackend(RING, Fused2Provider(w, RING.k), Fused2MaskSource(w, RING))  # type: ignore[arg-type]
        m = _model(pack4, be, w, True)
        c = m.new_cache(8)
        m.forward(torch.tensor([3]), c)
        be.f2.bytes_up = be.f2.bytes_down = 0
        m.forward(torch.tensor([4]), c)
        up.append(be.f2.bytes_up)
        down.append(be.f2.bytes_down)
    bpe = RING.k // 8
    assert up[1] - up[0] == ex["up"] * bpe and down[1] - down[0] == ex["down"] * bpe


@pytest.mark.parametrize("target", ["1.o+down/s+sa", "2.o+down/s+sa", "0.down/s"])
@pytest.mark.parametrize("what", ["H", "Z", "H_consistent"])
def test_stale_tamper_detected(pack4: InMemoryPack, target: str, what: str) -> None:
    plan, stale, sd = STALE
    w = HybridWeights(pack4, surrogate=_surrogate(pack4, plan, stale=stale, seq_down=sd), head=True)
    assert any(lin.key == target for lin in w.all_linears())
    be = Fused2MaskedBackend(RING, _Evil(w, RING.k, target, what), Fused2MaskSource(w, RING))  # type: ignore[arg-type]
    m = _model(pack4, be, w, True)
    with pytest.raises(IntegrityError):
        m.forward(torch.tensor([1, 2, 3]), m.new_cache(8))


@pytest.mark.parametrize("plan", [[1, 2], [0, 3], [2], []], ids=["spps", "pssp", "ssps", "ssss"])
def test_without_surrogate_equals_mixed_schedule(pack4: InMemoryPack, plan: list[int]) -> None:
    """With no surrogate tables the hybrid weights compute angle 1's mixed layer map (fused_mixed) bit for bit."""
    from pgw.engine.fused_mixed import MixedWeights, enable_fused_mixed

    mp = "".join("p" if i in plan else "s" for i in range(L4))
    a = _model(pack4, Fused2PlainBackend(RING), HybridWeights(pack4, parallel=plan, head=True), True)
    b = TransformerModel(pack4, Fused2PlainBackend(RING))
    enable_fused_mixed(b, MixedWeights(pack4, mp, head=True), RING, head_fold=True)
    for x, y in zip(_run(a), _run(b), strict=True):
        assert torch.equal(x, y)


def _exact_past(pack: InMemoryPack, stale_past: str) -> HybridWeights:
    plan, stale, sd = STALE
    s = _surrogate(pack, plan, stale=stale, seq_down=sd)
    s.stale_past = stale_past
    return HybridWeights(pack, surrogate=s, head=True)


def test_exact_past_stale_attention(pack4: InMemoryPack) -> None:
    """Form S (``stale_past="exact"``): earlier passes' k, v from the real KV cache. Masked == plain; a single prompt
    pass equals form T bit for bit (every earlier row is in the pass); a later decode row differs from T (it reads the
    exact cache); the logits depend on the pass split (the client must fix it)."""
    we, wt = _exact_past(pack4, "exact"), _exact_past(pack4, "stale")
    assert we.fingerprint != wt.fingerprint
    ref = _run(_model(pack4, Fused2PlainBackend(RING), we, True))
    be = Fused2MaskedBackend(RING, Fused2Provider(we, RING.k), Fused2MaskSource(we, RING))  # type: ignore[arg-type]
    for a, b in zip(ref, _run(_model(pack4, be, we, True)), strict=True):
        assert torch.equal(a, b)
    me, mt = _model(pack4, Fused2PlainBackend(RING), we, True), _model(pack4, Fused2PlainBackend(RING), wt, True)
    ids = torch.tensor([5, 9, 2, 7, 1])
    ce, ct = me.new_cache(16), mt.new_cache(16)
    assert torch.equal(me.forward(ids, ce, all_logits=True), mt.forward(ids, ct, all_logits=True))
    assert not torch.equal(me.forward(torch.tensor([4]), ce), mt.forward(torch.tensor([4]), ct))
    whole = me.forward(ids, me.new_cache(16), all_logits=True)
    c = me.new_cache(16)
    split = torch.cat([me.forward(ids[:2], c, all_logits=True), me.forward(ids[2:], c, all_logits=True)])
    assert not torch.equal(whole, split)
