"""The native fused2 driver on hybrid weights (a model variant: sequential and converted layers with closed-form
surrogate tables, stale-attention extra inputs): bit for bit the Python hybrid schedule on the native float ops.

A tiny 4-layer Qwen2 pack with the layer map ``s p t s`` (layer 1 converted with a refit G and down, layer 2 a
stale-attention layer, so every trip kind occurs: the input single, a sequential layer's trip A, a sequential
layer's end, a converted layer's end extended by the next layer's stale output, a stale layer's end, the folded
head's pair) over a real ``LaneManager``: native == Python masked == plain bit for bit (both ``stale_past`` forms,
with and without the local layer-0 input stage), the same payload bytes in the same order, ``L + 1 + S`` trips
per pass (one less with ``local_qkv0``), no payload row twice, tampering with any trip kind raises.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

import tests.engine.test_fused2_lane as f2lane
from pgw.core.errors import IntegrityError
from pgw.engine import InMemoryPack, SequenceInput, TransformerModel
from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2PlainBackend
from pgw.engine.fused2_lane import LaneFused2Provider, items_of, single_multipliers
from pgw.engine.fused2_native import Fused2NativeDecode, enable_fused2_native, hybrid_program
from pgw.engine.fused_parallel import HybridWeights, enable_fused_hybrid
from pgw.service.fused2_lane import Fused2LaneEntry
from tests.engine.test_fused2_lane import RING, _Lane, sock_dir  # noqa: F401  (fixture)
from tests.engine.test_fused_hybrid import L4, _surrogate

from .conftest import save_tiny_variant

_REAL_TAMPER = f2lane._tamper

fast = pytest.importorskip("pgw_fast")
if not hasattr(fast, "Fused2Driver") or not hasattr(fast.Fused2Driver, "set_program"):
    pytest.skip("pgw_fast without the hybrid Fused2Driver program (rebuild rust/pgw-fast)", allow_module_level=True)


@pytest.fixture(scope="module")
def pack4(tmp_path_factory: pytest.TempPathFactory) -> InMemoryPack:
    d = save_tiny_variant(tmp_path_factory.mktemp("h4native"), "qwen2", 11, num_hidden_layers=L4)
    return InMemoryPack.from_hf(d, name="tiny-qwen2-4")


def _weights(pack: InMemoryPack, stale_past: str = "stale") -> HybridWeights:
    s = _surrogate(pack, [1, 2], stale=(2,), seq_down=(3,))
    s.stale_past = stale_past
    return HybridWeights(pack, surrogate=s, head=True)


@pytest.fixture(scope="module", params=["stale", "exact"])
def hw(request: pytest.FixtureRequest, pack4: InMemoryPack) -> HybridWeights:
    return _weights(pack4, request.param)


@pytest.fixture(scope="module")
def entry(hw: HybridWeights) -> Fused2LaneEntry:
    return Fused2LaneEntry.from_weights(hw, RING, device="cpu", max_rows=8)


def _provider(lane: _Lane, w: Any) -> LaneFused2Provider:
    t = lane.mgr.open_ticket(None, lane.entry.fingerprint)
    ch = fast.TripChannel.connect_service_uds(t["socket"], bytes.fromhex(t["ticket"]), 30.0, 8, 0)
    return LaneFused2Provider(ch, t["linears"], items_of(w), RING.k, max_rows=8, hmul=single_multipliers(w))


def _model(pack: InMemoryPack, be: Any, w: HybridWeights, *, native: bool, local0: bool) -> TransformerModel:
    m = TransformerModel(pack, be)
    m.set_float_ops("native")
    enable_fused_hybrid(m, w, RING, head_fold=True, local_qkv0=local0)
    if native:
        enable_fused2_native(m)
    return m


def _gen(model: TransformerModel, steps: int = 4, prompt_len: int = 5, seed: int = 7) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    v = model.vocab_size
    cache = model.new_cache(64)
    out = model.forward_batch([SequenceInput(torch.randint(0, v, (prompt_len,), generator=g), cache,
                                             all_logits=True)])
    for _ in range(steps):
        tok = torch.tensor([int(out[-1].reshape(-1, v)[-1].argmax())])
        out += model.forward_batch([SequenceInput(tok, cache)])
    return out


def test_program_covers_every_trip_kind(hw: HybridWeights) -> None:
    plan, prog = hybrid_program(hw, True)
    assert hw.kinds == ["seq", "par", "par", "seq"] and hw.stale == [False, False, True, False]
    assert len(plan) == hw.trips_per_pass() == 1 + L4 + 2
    kinds = [p[3] for p in prog]
    assert kinds == [0, 1, 0, 0, 0, 1, 2]  # input, A, end(0), end(1)+stale, end(2), A, last + head
    assert prog[2][13] == 1 and prog[3][11] == 1  # layer 1 carries layer 2's stale output; layer 2 reads [h | e]


@pytest.mark.parametrize("local0", [False, True], ids=["trip0", "local_qkv0"])
def test_native_equals_python_hybrid_bit_for_bit(pack4: InMemoryPack, hw: HybridWeights, entry: Fused2LaneEntry,
                                                 sock_dir: Path, local0: bool) -> None:  # noqa: F811
    w = hw  # (the plain mask source derives its corrections from the weights it is handed)
    ref = _gen(_model(pack4, Fused2PlainBackend(RING), hw, native=False, local0=local0))
    outs, bodies = [], []
    trips = hw.trips_per_pass(local_qkv0=local0)
    for native in (False, True):
        d = sock_dir / ("n" if native else "p")
        d.mkdir()
        lane = _Lane(entry, d, shm=False)
        try:
            prov = _provider(lane, w)
            be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(hw, RING, seed=bytes(range(32))))
            model = _model(pack4, be, w, native=native, local0=local0)
            outs.append(_gen(model))
            bodies.append(list(lane.bodies))
            if native:
                nd = model.schedule.native_decode
                assert isinstance(nd, Fused2NativeDecode) and nd.hybrid
                assert nd.totals[0] == 5 and nd.totals[2] == 5 * trips  # every pass native (prompt <= 8 rows)
            assert prov.calls == 5 * trips
            prov.close()
        finally:
            lane.close()
    for a, b, c in zip(ref, outs[0], outs[1], strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert bodies[0] == bodies[1] and len(bodies[0]) == 5 * trips
    rows = [b[i:i + 7 * 16] for _, _, b in bodies[1] for i in range(0, len(b), 7 * 64)]
    assert len(rows) == len(set(rows))  # no masked payload row twice


def _tamper_one(target: int, what: str) -> Any:
    """``_tamper`` of the fused2 lane tests restricted to the lane item ``target`` (also single items: their
    first output element)."""
    real = _REAL_TAMPER

    def tamper(entry: Fused2LaneEntry, evil: str, li: int, rows: int, body: bytes, out: bytes) -> bytes:
        if li != target:
            return out
        if entry.items[li].k2 is None:
            b = bytearray(out)
            b[0] ^= 1
            return bytes(b)
        if li < 2:  # the lane tests' _tamper skips the first items: modify H directly
            b = bytearray(out)
            b[7] ^= 1
            return bytes(b)
        return real(entry, what, li, rows, body, out)

    return tamper


@pytest.mark.parametrize("what", ["H", "H_consistent", "Z"])
def test_native_tamper_every_trip_kind(pack4: InMemoryPack, hw: HybridWeights, entry: Fused2LaneEntry,
                                       sock_dir: Path, what: str, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    names = entry.names()
    plan, _ = hybrid_program(hw, True)
    used = [names.index(a.key + ("+" + b.key if b is not None else "")) for a, b in plan]
    for k, li in enumerate(used):
        monkeypatch.setattr(f2lane, "_tamper", _tamper_one(li, what))
        d = sock_dir / f"t{k}"
        d.mkdir()
        lane = _Lane(entry, d, shm=False, evil=what)
        try:
            prov = _provider(lane, hw)
            be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(hw, RING))
            model = _model(pack4, be, hw, native=True, local0=False)
            with pytest.raises(IntegrityError):
                _gen(model, steps=1, prompt_len=3)
            assert model.schedule.native_decode.totals[1] >= 1  # the native driver refused it
            prov.close()
        finally:
            lane.close()


def test_weight_free_gateway_native_one_slot_per_token(pack4: InMemoryPack, hw: HybridWeights,
                                                       entry: Fused2LaneEntry, sock_dir: Path) -> None:  # noqa: F811
    """The production shape: weight-free gateway tables (layer 0's input matrix kept for local_qkv0), masks from the
    plain factory's segments under the variant's lane fingerprint: native == plain, one mask slot per token row."""
    from pgw.engine.fused2_masks import Fused2MaskFactory, Fused2SegmentMasks

    ref_model = _model(pack4, Fused2PlainBackend(RING), hw, native=False, local0=True)
    gw = hw.gateway_tables(keep_qkv0=True)
    assert all(0 in tuple(lin.w8.stride()) for lin in gw.all_linears() if lin is not gw.second[0])
    fp = entry.fingerprint
    fac = Fused2MaskFactory(hw, RING, lane_fingerprint=fp)
    masks = Fused2SegmentMasks(gw, RING, fac.check_blob(), lane_fingerprint=fp)
    masks.add_segment(fac.segment(16))
    lane = _Lane(entry, sock_dir, shm=True)
    try:
        prov = _provider(lane, gw)
        model = _model(pack4, Fused2MaskedBackend(RING, prov, masks), gw, native=True, local0=True)
        v = model.vocab_size
        prompt = torch.randint(0, v, (6,), generator=torch.Generator().manual_seed(1))
        c_ref, c = ref_model.new_cache(32), model.new_cache(32)
        a = ref_model.forward_batch([SequenceInput(prompt, c_ref)])[0]
        b = model.forward_batch([SequenceInput(prompt, c)])[0]
        assert torch.equal(a, b) and masks.slots_used() == 6
        for i in range(4):
            tok = torch.tensor([int(a.reshape(-1, v)[-1].argmax())])
            a = ref_model.forward_batch([SequenceInput(tok, c_ref)])[0]
            b = model.forward_batch([SequenceInput(tok, c)])[0]
            assert torch.equal(a, b) and masks.slots_used() == 7 + i
        assert model.schedule.native_decode.totals[0] == 4  # the decode passes (the prompt wants 1 of 6 logit rows)
        assert prov.calls == 5 * hw.trips_per_pass(local_qkv0=True) + 1  # + the prompt's rows without logits
        prov.close()
    finally:
        lane.close()


QWEN05 = Path(__import__("os").environ.get("PGW_TEST_QWEN05_PACK",
                                           "/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct"))


@pytest.mark.skipif(not (QWEN05 / "manifest.json").is_file(), reason="no local Qwen2.5-0.5B pack")
def test_qwen05_variant_native_equals_plain(sock_dir: Path, tmp_path: Path) -> None:  # noqa: F811
    """The real Qwen2.5-0.5B pack as a variant (a quarter of its layers converted, stale attention + refit down, the
    shape of the shipped form): the native driver over a real lane == the plaintext reference bit for bit, through
    a variant directory (write, verify, derive), ``L + S`` trips per decode pass, no payload row twice."""
    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack import ModelPack
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import hybrid_weights, load_variant, write_variant

    pack = ModelPack.open(QWEN05, verify="fingerprint")
    L = int(pack.arch.num_layers)
    conv = [i for i in range(2, L - 1, 4)]  # 6 of 24 layers, never 0, 1 or the last
    g = torch.Generator().manual_seed(1)
    layers = {}
    for i in conv:
        wd, _ = _float_linear(pack, i, LinearKind.DOWN)
        layers[i] = LayerSurrogate(None, None, (wd + 0.02 * torch.randn(wd.shape, generator=g, dtype=torch.float64)
                                                * wd.abs().mean()).float(), stale=True)
    v = write_variant(tmp_path / "v", ParallelSurrogate(L, conv, layers, form="TD",
                                                        base_fingerprint=str(pack.fingerprint)),
                      name="qwen2.5-0.5b-instruct-test", base_model="qwen2.5-0.5b-instruct")
    _v, s = load_variant(tmp_path / "v", base_fingerprint=str(pack.fingerprint), expected_fingerprint=v.fingerprint)
    w = hybrid_weights(pack, s, head=True)
    entry = Fused2LaneEntry.from_weights(w, RING, device="cpu", max_rows=8)
    trips = w.trips_per_pass(local_qkv0=True)
    assert trips == L + (L - len(conv)) == v.trips
    ref = _gen(_model(pack, Fused2PlainBackend(RING), w, native=False, local0=True), steps=3, prompt_len=4)
    lane = _Lane(entry, sock_dir, shm=False)
    try:
        prov = _provider(lane, w)
        be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(w, RING))
        model = _model(pack, be, w, native=True, local0=True)
        got = _gen(model, steps=3, prompt_len=4)
        assert model.schedule.native_decode.totals[0] == 4 and prov.calls == 4 * trips
        rows = [b[i:i + 7 * 16] for _, _, b in lane.bodies for i in range(0, len(b), 7 * 64)]
        assert len(rows) == len(set(rows))
        prov.close()
    finally:
        lane.close()
        pack.close()
    for a, b in zip(ref, got, strict=True):
        assert torch.equal(a, b)
