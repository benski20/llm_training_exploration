"""The opt-in int8 KV cache (``kv_cache = "int8"``, :class:`pgw.engine.kv_cache.QuantKVCache`).

* default off: a model without the setting makes exact caches and its logits are unchanged;
* int8: 3.56 times less memory (blocks of 32 values, one scale each), logits close to the exact cache's (not bit-exact), on the torch,
  native-float and fused (hybrid, masked == plain bit for bit with the same int8 cache) paths; the masked path's
  every trip is still range- and Freivalds-checked (the provider's integers do not depend on the cache);
* the cache's own operations: growth, rollback (``set_length`` / ``truncate``), fork and prefix copies keep the stored
  integers; the native float-storage paths are refused.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from pgw.core.errors import ConfigError
from pgw.core.ring import RingParams
from pgw.engine import InMemoryPack, PlainBackend, TransformerModel
from pgw.engine.kv_cache import KVCache, QuantKVCache

RING = RingParams.from_name("K32A12C27")


def _run(model: TransformerModel, steps: int = 6) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    c = model.new_cache(64)
    lg = model.forward(torch.randint(0, model.vocab_size, (9,), generator=g), c)
    out = [lg]
    for _ in range(steps):
        lg = model.forward([int(lg.argmax())], c)
        out.append(lg)
    return out


def test_quant_cache_round_trip_and_memory() -> None:
    torch.manual_seed(0)
    c = QuantKVCache(2, 2, 64, 100, initial_len=4)
    e = KVCache(2, 2, 64, 100, initial_len=4)
    k, v = torch.randn(7, 2, 64), torch.randn(7, 2, 64) * 3
    k[3] = 0.0  # an all-zero position (scale 0) stays exactly zero
    for layer in range(2):
        kq, vq = c.append(layer, k, v)
        assert kq.dtype == torch.float32 and kq.shape == (7, 2, 64)
        for got, want in ((kq, k), (vq, v)):  # each block of 32 values within half its own step
            err = (got - want).abs().reshape(7, 2, 2, 32).amax(-1)
            step = want.abs().reshape(7, 2, 2, 32).amax(-1) / 127
            assert bool((err <= step * 0.51 + 1e-7).all())
        assert torch.equal(kq[3], torch.zeros(2, 64))
        e.append(layer, k, v)
    c.advance(7)
    e.advance(7)
    assert c.capacity >= 7 and c.length == 7
    assert e.nbytes() / c.nbytes() == pytest.approx(4 * 32 / (32 + 4), rel=1e-6)  # q8_0: 32 x int8 + a scale
    # growth keeps the stored integers; a prefix copy / fork too (no second rounding)
    k0, _ = c.append(0, torch.randn(50, 2, 64), torch.randn(50, 2, 64))
    c.set_length(7)
    k1, _ = c.append(0, k[:1], v[:1])
    assert torch.equal(k1[:7], k0[:7])
    p = c.copy_prefix(5)
    f = c.fork(80)
    assert isinstance(p, QuantKVCache) and p.length == 5 and f.max_len == 80
    pk, _ = p.append(1, k[:1], v[:1])
    fk, _ = f.append(1, k[:1], v[:1])
    assert torch.equal(pk[:5], fk[:5])
    c.truncate(3)
    assert c.length == 3
    c.compact()
    assert c.capacity == 3
    with pytest.raises(ConfigError):
        c.numpy_views()
    with pytest.raises(ConfigError):
        c.layer_storage(0)
    c.clear()
    assert c.length == 0 and float(c._k8.abs().sum()) == 0


@pytest.mark.parametrize("float_ops", ["torch", "native"])
def test_engine_default_is_exact_and_int8_is_close(qwen_pack: InMemoryPack, float_ops: str) -> None:
    from pgw.engine.model import native_float_available

    if float_ops == "native" and not native_float_available():
        pytest.skip("pgw_fast without the native float path")

    def model(mode: str | None) -> TransformerModel:
        m = TransformerModel(qwen_pack, PlainBackend(qwen_pack, RING))
        if float_ops != "torch":
            m.set_float_ops(float_ops)
        if mode is not None:
            m.kv_cache_mode = mode
        return m

    ref = _run(model(None))
    assert all(torch.equal(a, b) for a, b in zip(ref, _run(model("exact")), strict=True))  # the setting's default
    assert type(model(None).new_cache(8)) is KVCache
    mq = model("int8")
    assert isinstance(mq.new_cache(8), QuantKVCache)
    # teacher-forced on the exact tokens: close logits, mostly the same top-1
    g = torch.Generator().manual_seed(7)
    prompt = torch.randint(0, mq.vocab_size, (9,), generator=g)
    c = mq.new_cache(64)
    got = [mq.forward(prompt, c)]
    for lg in ref[:-1]:
        got.append(mq.forward([int(lg.argmax())], c))
    span = max(float(r.abs().max()) for r in ref)
    for a, b in zip(ref, got, strict=True):
        assert float((a - b).abs().max()) < 0.05 * span
    assert sum(int(a.argmax()) == int(b.argmax()) for a, b in zip(ref, got, strict=True)) >= len(ref) - 1


def test_fused_hybrid_masked_equals_plain_with_int8_cache(tmp_path: Any) -> None:
    """The fused (hybrid, stale attention) schedule with the int8 cache: masked == plain bit for bit (the cache
    changes the client's float work only, identically on both), every trip checked, close to the exact cache."""
    from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2PlainBackend, Fused2Provider
    from pgw.engine.fused_parallel import HybridWeights, enable_fused_hybrid

    from .conftest import save_tiny_variant
    from .test_fused_hybrid import L4, _surrogate

    ring = RingParams(56, 12, 53)
    pack = InMemoryPack.from_hf(save_tiny_variant(tmp_path, "qwen2", 11, num_hidden_layers=L4), name="tiny-4")
    w = HybridWeights(pack, parallel=[1, 3], surrogate=_surrogate(pack, [1, 3], stale=(1,)), head=True)

    def model(be: Any, mode: str) -> TransformerModel:
        m = TransformerModel(pack, be)
        m.kv_cache_mode = mode
        enable_fused_hybrid(m, w, ring, head_fold=True)
        return m

    plain = _run(model(Fused2PlainBackend(ring), "int8"))
    prov = Fused2Provider(w, ring.k)  # type: ignore[arg-type]
    be = Fused2MaskedBackend(ring, prov, Fused2MaskSource(w, ring))  # type: ignore[arg-type]
    masked = _run(model(be, "int8"))
    assert all(torch.equal(a, b) for a, b in zip(plain, masked, strict=True))
    exact = _run(model(Fused2PlainBackend(ring), "exact"))
    assert not all(torch.equal(a, b) for a, b in zip(plain, exact, strict=True))  # not bit-exact: opt-in
    span = max(float(r.abs().max()) for r in exact)
    assert float((plain[0] - exact[0]).abs().max()) < 0.05 * span
    # tampering is still caught with the int8 cache (the checks never read it)
    from pgw.core.errors import IntegrityError

    from .test_fused_hybrid import _Evil

    evil = _Evil(w, ring.k, "3.o+down", "H")
    m = model(Fused2MaskedBackend(ring, evil, Fused2MaskSource(w, ring)), "int8")  # type: ignore[arg-type]
    with pytest.raises(IntegrityError):
        m.forward(torch.tensor([1, 2, 3]), m.new_cache(16))
