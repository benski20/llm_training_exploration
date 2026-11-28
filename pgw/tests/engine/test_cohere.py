"""Cohere (``cohere`` / ``cohere2``): parallel-native packs on the mixed fused schedule, ``L + 1`` trips per pass.

Proven on tiny random ``CohereForCausalLM`` / ``Cohere2ForCausalLM`` checkpoints (4 layers, non-unit norms,
``logit_scale`` 0.25; cohere2 with a 4-key sliding window on layers 0-2 and a NoPE full-attention layer 3, so prompts
of 10 tokens cross the window):

* the pack adapter (q / k heads permuted from interleaved to half-split RoPE, ``logit_scale`` folded into the final
  norm, one LayerNorm read by both branches) gives Hugging Face's logits: the float64 reference of the pack matches the
  HF model carrying the pack's dequantized weights;
* every layer is declared parallel (pinned by the fingerprint): the standard, fused2 and any other map are refused;
* the fixed-point mixed schedule (LayerNorm centring folded into the following linear) is close to that reference;
* masked == plain bit for bit (prefill, decode across the window, several sequences, local qkv0, prefilled masks),
  exactly ``L + 1`` trips per decode pass (``L`` with local qkv0), every pair checked twice, no masked row repeats,
  every provider value a uniform ring element;
* tampering with any single trip of a pass (layer 0's input, every layer's pair, the head pair, the rows without
  logits) raises ``IntegrityError``;
* packing on disk (``pack_checkpoint``) serves the same outputs, and existing packs keep their manifests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core.errors import ConfigError, IntegrityError
from pgw.core.ring import RingParams
from pgw.engine import InMemoryPack, PlainBackend, SequenceInput, TransformerModel
from pgw.engine.fused2 import (
    Fused2MaskedBackend,
    Fused2MaskSource,
    Fused2PlainBackend,
    Fused2Provider,
    Fused2Weights,
    enable_fused2,
    migration_multipliers,
)
from pgw.engine.fused_mixed import MixedWeights, enable_fused_mixed, mixed_float_reference, trips_per_pass
from pgw.modelpack.arch import arch_config_from_hf, hf_linear_parts, is_cohere, uses_layer_norm
from pgw.modelpack.cohere import adapt_cohere_state_dict, cohere_layer_types, interleave_perm

RING = RingParams(56, 12, 53)
L = 4


def _save_cohere(out: Path, kind: str, seed: int, **overrides: Any) -> Path:
    from transformers import Cohere2Config, Cohere2ForCausalLM, CohereConfig, CohereForCausalLM

    from tests.conftest import TINY_ARCH, _save_byte_tokenizer

    torch.manual_seed(seed)
    kw = {k: v for k, v in TINY_ARCH.items() if k != "rms_norm_eps"}
    kw.update(num_hidden_layers=L, layer_norm_eps=1e-5, logit_scale=0.25, head_dim=16)
    if kind == "cohere2":
        kw.update(sliding_window=4, layer_types=["sliding_attention"] * 3 + ["full_attention"])
        model: Any = Cohere2ForCausalLM(Cohere2Config(**{**kw, **overrides}))
    else:
        model = CohereForCausalLM(CohereConfig(**{**kw, "use_qk_norm": False, **overrides}))
    with torch.no_grad():  # non-unit norms so every norm (and the logit-scale fold) is exercised
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    model.eval().save_pretrained(out, safe_serialization=True)
    _save_byte_tokenizer(out)
    return out


def _hf_from_pack(ckpt: Path, pack: Any) -> Any:
    """The HF model of ``ckpt`` with the pack's dequantized int8 linears (q / k heads permuted back)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    sd = model.state_dict()
    a = pack.arch
    inv = torch.argsort(interleave_perm(a.head_dim))
    with torch.no_grad():
        for spec in pack.linear_specs():
            lw = pack.load_linear(spec.id)
            w = lw.w8.to(torch.float32) * lw.scale.to(torch.float32)[:, None]
            row = 0
            for part, wn, _ in hf_linear_parts(a.arch, spec.id.layer, spec.id.kind):
                n = sd[wn].shape[0]
                piece = w[row : row + n]
                if part in ("q_proj", "k_proj"):
                    piece = piece.reshape(-1, a.head_dim, piece.shape[1])[:, inv].reshape(piece.shape)
                sd[wn].copy_(piece)
                row += n
    return model


@pytest.fixture(scope="module", params=["cohere", "cohere2"])
def ckpt(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _save_cohere(tmp_path_factory.mktemp(request.param), request.param, seed=23)


@pytest.fixture(scope="module")
def pack(ckpt: Path) -> InMemoryPack:
    return InMemoryPack.from_hf(ckpt, name=f"tiny-{ckpt.name}")


def _model(pack: Any, be: Any, w: MixedWeights, local_qkv0: bool = False) -> TransformerModel:
    m = TransformerModel(pack, be)
    enable_fused_mixed(m, w, RING, head_fold=True, local_qkv0=local_qkv0)
    return m


def _run(model: TransformerModel) -> list[Any]:
    """Two sequences (10 and 3 prompt tokens, all logits), 4 decode steps (past the 4-key window), one more prompt."""
    g = torch.Generator().manual_seed(5)
    v = model.vocab_size
    caches = [model.new_cache(48), model.new_cache(48)]
    prompts = [torch.randint(0, v, (10,), generator=g), torch.randint(0, v, (3,), generator=g)]
    out: list[Any] = model.forward_batch([SequenceInput(p, c, all_logits=True)
                                          for p, c in zip(prompts, caches, strict=True)])
    last = [o[-1] for o in out]
    for _ in range(4):
        nxt = [torch.tensor([int(lg.argmax())]) for lg in last]
        last = model.forward_batch([SequenceInput(t, c) for t, c in zip(nxt, caches, strict=True)])
        out += last
    out += model.forward_batch([SequenceInput(torch.randint(0, v, (6,), generator=g), model.new_cache(16))])
    return out


# ---- the adapter --------------------------------------------------------------------------------------------------
def test_arch_config(pack: InMemoryPack, ckpt: Path) -> None:
    a = pack.arch
    assert is_cohere(a.arch) and uses_layer_norm(a.arch) and not uses_layer_norm("llama")
    assert a.parallel_layers == tuple(range(L))  # parallel-native: every layer, pinned by the fingerprint
    assert a.rms_norm_eps == 1e-5 and a.tie_word_embeddings
    if a.arch.value == "cohere2":
        assert a.sliding_window == 4 and a.sliding_layers == (0, 1, 2) and a.nope_layers == (3,)
    else:
        assert a.sliding_window is None and a.sliding_layers is None and a.nope_layers is None
    import json

    cfg = json.loads((ckpt / "config.json").read_text())
    assert arch_config_from_hf(cfg) == a  # the pack builder and the engine read the config alike


def test_layer_types_default_and_refusals() -> None:
    assert cohere_layer_types({"model_type": "cohere2", "sliding_window_pattern": 4}, 8) == (
        ["sliding_attention"] * 3 + ["full_attention"]) * 2
    assert cohere_layer_types({"model_type": "cohere"}, 2) == ["full_attention"] * 2
    base = {"model_type": "cohere", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 300, "hidden_act": "silu"}
    assert arch_config_from_hf(base).tie_word_embeddings  # the HF Cohere default
    for bad in ({"use_qk_norm": True}, {"attention_bias": True}, {"rotary_pct": 0.5},
                {"position_embedding_type": "alibi"}):
        with pytest.raises(ConfigError):
            arch_config_from_hf({**base, **bad})
    assert interleave_perm(6).tolist() == [0, 2, 4, 1, 3, 5]


def test_adapter_tensors(ckpt: Path, pack: InMemoryPack) -> None:
    from safetensors.torch import load_file

    sd = load_file(str(next(ckpt.glob("*.safetensors"))))
    import json

    cfg = json.loads((ckpt / "config.json").read_text())
    ad = adapt_cohere_state_dict(sd, cfg)
    assert torch.equal(ad["model.layers.1.post_attention_layernorm.weight"],
                       sd["model.layers.1.input_layernorm.weight"])
    assert torch.allclose(ad["model.norm.weight"], 0.25 * sd["model.norm.weight"])
    q = sd["model.layers.0.self_attn.q_proj.weight"].reshape(4, 16, -1)
    assert torch.equal(ad["model.layers.0.self_attn.q_proj.weight"].reshape(4, 16, -1)[:, :8], q[:, 0::2])
    assert torch.equal(ad["model.layers.0.self_attn.v_proj.weight"], sd["model.layers.0.self_attn.v_proj.weight"])
    assert torch.equal(pack.load_plain("layers.2.input_norm"), pack.load_plain("layers.2.post_attn_norm"))


def test_float_reference_matches_hugging_face(ckpt: Path, pack: InMemoryPack) -> None:
    """Interleaved RoPE, logit scale, LayerNorm, the shared norm, sliding window and NoPE as HF computes them."""
    hf = _hf_from_pack(ckpt, pack)
    ids = torch.arange(1, 11)  # 10 positions: crosses the 4-key window
    with torch.no_grad():
        a = hf(ids[None]).logits[0].double()
    b = mixed_float_reference(pack, ids, "p" * L)
    assert float((a - b).abs().max()) < 1e-4 * float(a.abs().max())
    # each feature matters: a sequential map is far off
    assert float((mixed_float_reference(pack, ids, "s" * L) - a).abs().max()) > 1e-2 * float(a.abs().max())


# ---- the engine ---------------------------------------------------------------------------------------------------
def test_declared_parallel_pack_is_pinned(pack: InMemoryPack) -> None:
    std = TransformerModel(pack, PlainBackend(pack, RingParams(48, 12, 45)))
    with pytest.raises(ConfigError, match="parallel blocks"):
        std.forward(torch.tensor([1, 2]), std.new_cache(8))
    f2 = TransformerModel(pack, Fused2PlainBackend(RING))
    enable_fused2(f2, Fused2Weights(pack, None, multipliers=migration_multipliers(pack, 8)), RING)
    with pytest.raises(ConfigError, match="parallel blocks"):
        f2.forward(torch.tensor([1, 2]), f2.new_cache(8))
    with pytest.raises(ConfigError, match="declared map"):
        MixedWeights(pack, "pps" + "s")
    mw = MixedWeights(pack, bits=8, head=True)
    assert mw.layer_map == "p" * L and mw.pinned and mw.center
    m = TransformerModel(pack, Fused2PlainBackend(RING))
    with pytest.raises(ConfigError, match="head_fold"):
        enable_fused_mixed(m, mw, RING, head_fold=False)
    with pytest.raises(ConfigError, match="float_ops"):
        m.set_float_ops("native")


def test_close_to_float_reference(pack: InMemoryPack) -> None:
    ids = torch.arange(1, 11)
    m = _model(pack, Fused2PlainBackend(RING), MixedWeights(pack, bits=8, head=True))
    a = m.forward(ids, m.new_cache(16), all_logits=True).double()
    b = mixed_float_reference(pack, ids, "p" * L)
    err = float((a - b).abs().max())
    assert 0 < err < 0.03 * float(b.abs().max()), err
    assert float((a.argmax(-1) == b.argmax(-1)).float().mean()) >= 0.8
    # decoding one token at a time across the window gives the same distribution as the prefill rows
    c = m.new_cache(16)
    m.forward(ids[:5], c)
    for j in range(5, 10):
        d = m.forward(ids[j : j + 1], c).double()
        assert float((d - b[j]).abs().max()) < 0.03 * float(b.abs().max())


@pytest.mark.parametrize("local_qkv0", [False, True], ids=["qkv0_trip", "local_qkv0"])
def test_masked_equals_plain(pack: InMemoryPack, local_qkv0: bool) -> None:
    mw = MixedWeights(pack, bits=8, head=True)
    ref = _run(_model(pack, Fused2PlainBackend(RING), mw, local_qkv0))
    prov = Fused2Provider(mw, RING.k)  # type: ignore[arg-type]
    prov.record = True
    be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(mw, RING))  # type: ignore[arg-type]
    m = _model(pack, be, mw, local_qkv0)
    got = _run(m)
    assert len(ref) == len(got)
    for a, b in zip(ref, got, strict=True):
        assert torch.equal(a, b)
    trips = trips_per_pass("p" * L, local_qkv0=local_qkv0)
    assert trips == L + (0 if local_qkv0 else 1)
    assert m._trip_plan() == (trips, False)
    rows: set[bytes] = set()
    for _k, arr in prov.seen:
        assert int(arr.min()) >= 0 and int(arr.max()) < (1 << RING.k)
        if arr.shape[-1] >= 32:
            assert int((arr >> (RING.k - 4)).max()) > 0  # uniform ring elements, not small integers
        for r in arr.reshape(-1, arr.shape[-1]):
            key = r.numpy().tobytes()
            assert key not in rows  # single-use masks: no payload row ever repeats
            rows.add(key)
    c = m.new_cache(16)
    m.forward(torch.arange(1, 7), c)  # decode passes past the window
    be.f2.trips = be.f2.checks = 0
    m.forward(torch.tensor([4]), c)
    assert be.f2.trips == trips
    singles = 0 if local_qkv0 else 1
    assert be.f2.checks == 2 * (trips - singles) + singles  # every pair checks H and Z


def test_prefilled_masks(pack: InMemoryPack) -> None:
    mw = MixedWeights(pack, bits=8, head=True)
    ref = _run(_model(pack, Fused2PlainBackend(RING), mw))
    src = Fused2MaskSource(mw, RING)
    assert len(src.trip_plan()) == L + 2  # layer 0's input, one pair per layer, the head pair
    src.prefill(16)
    m = _model(pack, Fused2MaskedBackend(RING, Fused2Provider(mw, RING.k), src), mw)  # type: ignore[arg-type]
    for a, b in zip(ref, _run(m), strict=True):
        assert torch.equal(a, b)
    assert src.stock_hits > 0


class _EvilAt(Fused2Provider):
    """Tampers with the ``at``-th provider call (single or pair, counted from 0) in the way ``what`` says."""

    def __init__(self, w: Any, k: int, at: int, what: str):
        super().__init__(w, k)
        self.at, self.what, self.n, self.hit = at, what, 0, ""

    def _bump(self, t: torch.Tensor, delta: int) -> torch.Tensor:
        t = t.clone()
        t.view(-1)[-1] = (t.view(-1)[-1] + delta) & ((1 << self.k) - 1)
        return t

    def single(self, k1: str, x_hat: torch.Tensor) -> torch.Tensor:
        y = super().single(k1, x_hat)
        self.n += 1
        if self.n - 1 == self.at:
            self.hit = k1
            return self._bump(y, 1)
        return y

    def pair(self, k1: str, k2: str, r_hat: torch.Tensor, x_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, z = super().pair(k1, k2, r_hat, x_hat)
        self.n += 1
        if self.n - 1 != self.at:
            return h, z
        self.hit = f"{k1}+{k2}"
        if self.what == "H":
            return self._bump(h, 1), z
        if self.what == "Z":
            return h, self._bump(z, 1 << 20)
        h = self._bump(h, -3)  # consistent: Z recomputed from the tampered H
        return h, self._w[k2].matmul(h, self.k)


#: provider calls of a 3-row prefill of one sequence: layer 0's input (single), the pair of each layer but the last,
#: then the last trip: its rows without logits (single) and the logits row (pair with the head)
CALLS = L + 2


@pytest.mark.parametrize("what", ["H", "Z", "H_consistent"])
@pytest.mark.parametrize("at", range(CALLS))
def test_tamper_caught_on_every_trip(pack: InMemoryPack, at: int, what: str) -> None:
    mw = MixedWeights(pack, bits=8, head=True)
    honest = Fused2Provider(mw, RING.k)
    m0 = _model(pack, Fused2MaskedBackend(RING, honest, Fused2MaskSource(mw, RING)), mw)  # type: ignore[arg-type]
    m0.forward(torch.tensor([1, 2, 3]), m0.new_cache(8))
    evil = _EvilAt(mw, RING.k, at, what)
    m = _model(pack, Fused2MaskedBackend(RING, evil, Fused2MaskSource(mw, RING)), mw)  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        m.forward(torch.tensor([1, 2, 3]), m.new_cache(8))
    assert evil.hit, "the tampered call was never made"
    assert at < CALLS


def test_tamper_call_count(pack: InMemoryPack) -> None:
    mw = MixedWeights(pack, bits=8, head=True)
    spy = _EvilAt(mw, RING.k, -1, "H")
    m = _model(pack, Fused2MaskedBackend(RING, spy, Fused2MaskSource(mw, RING)), mw)  # type: ignore[arg-type]
    m.forward(torch.tensor([1, 2, 3]), m.new_cache(8))
    assert spy.n == CALLS


def test_on_disk_pack_serves_the_same(ckpt: Path, pack: InMemoryPack, tmp_path: Path) -> None:
    from pgw.modelpack import ModelPack
    from pgw.modelpack.packer import pack_checkpoint

    man = pack_checkpoint(ckpt, tmp_path / "pack", name="tiny-cohere", plain_dtype="float32")
    assert man.arch == pack.arch
    with pytest.raises(ConfigError):
        pack_checkpoint(ckpt, tmp_path / "bad", parallel_layers=[0, 1])
    disk = ModelPack.open(tmp_path / "pack")
    for name in ("final_norm", "layers.0.input_norm", "layers.0.post_attn_norm", "embed_tokens"):
        assert torch.equal(disk.load_plain(name, dtype=torch.float32), pack.load_plain(name, dtype=torch.float32))
    a = _run(_model(pack, Fused2PlainBackend(RING), MixedWeights(pack, bits=8, head=True)))
    b = _run(_model(disk, Fused2PlainBackend(RING), MixedWeights(disk, bits=8, head=True)))
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)


def test_existing_archs_unchanged(tmp_path: Path) -> None:
    """The new optional arch fields stay out of every other pack's manifest (unchanged fingerprints)."""
    from tests.engine.conftest import save_tiny_variant

    p = InMemoryPack.from_hf(save_tiny_variant(tmp_path / "q", "qwen2", seed=1), name="q")
    d = p.arch.model_dump(mode="json")
    for k in ("parallel_layers", "sliding_window", "sliding_layers", "nope_layers"):
        assert k not in d
    m = TransformerModel(p, PlainBackend(p, RingParams(32, 12, 27)))
    assert not m.cohere_features and not m.layer_norm
