"""Strict speculation with a local draft MODEL on the fused schedules (fused2 with the folded head, and the hybrid
schedule of a model variant with stale-attention layers): chains and token trees.

Proven on tiny Qwen2 / Llama packs: the answer is bit-identical to plain decoding on the same schedule (greedy and
seeded sampling, logprobs too), the masked path equals the plain one, and the provider sees exactly ``spec_rows``
rows in every trip of every decode pass and exactly as many decode passes as generated tokens (strict mode: dummy
passes after the answer), whatever the drafts and the acceptance.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from pgw.core import DEFAULT_RING
from pgw.core.ring import RingParams
from pgw.engine import ChatTokenizer, Generator, InMemoryPack, PlainBackend, SamplingParams, TransformerModel
from pgw.engine.fused2 import (
    Fused2MaskedBackend,
    Fused2MaskSource,
    Fused2PlainBackend,
    Fused2Provider,
    Fused2Weights,
    enable_fused2,
    migration_multipliers,
)
from pgw.engine.fused_parallel import HybridWeights, enable_fused_hybrid

from .test_fused_hybrid import L4, _surrogate, pack4  # noqa: F401  (the 4-layer pack fixture)

RING = RingParams(56, 12, 53)
LONG = [256, 72, 105, 33, 10, 72, 105, 32, 116, 104, 101, 114, 101]
PARAMS = [
    SamplingParams(max_tokens=14, temperature=0.0, ignore_eos=True, logprobs=2),
    SamplingParams(max_tokens=14, temperature=0.9, top_p=0.95, seed=7, ignore_eos=True, logprobs=0),
]
#: (parent, rank) per draft node; node 0 is the pending token
TREES = {"chain": None, "fork4": ((0, 0), (1, 0), (0, 1)), "tree6": ((0, 0), (1, 0), (0, 1), (2, 0), (3, 0))}


def _fused2(pack: InMemoryPack, masked: bool) -> tuple[TransformerModel, Any]:
    w = Fused2Weights(pack, multipliers=migration_multipliers(pack, 8, head=True), head=True)
    prov = None
    if masked:
        prov = Fused2Provider(w, RING.k)
        prov.record = True
        be: Any = Fused2MaskedBackend(RING, prov, Fused2MaskSource(w, RING))
    else:
        be = Fused2PlainBackend(RING)
    m = TransformerModel(pack, be)
    m.set_float_ops("native") if _native() else None
    enable_fused2(m, w, RING, head_fold=True, local_qkv0=True)
    return m, prov


def _hybrid(pack: InMemoryPack, masked: bool) -> tuple[TransformerModel, Any]:
    plan, stale = [1, 2, 3], (2, 3)  # stale-attention layers as in the shipped 7B variant (form T, stale past)
    w = HybridWeights(pack, parallel=plan, surrogate=_surrogate(pack, plan, stale=stale, seq_down=(0,)), head=True)
    prov = None
    if masked:
        prov = Fused2Provider(w, RING.k)  # type: ignore[arg-type]
        prov.record = True
        be: Any = Fused2MaskedBackend(RING, prov, Fused2MaskSource(w, RING))  # type: ignore[arg-type]
    else:
        be = Fused2PlainBackend(RING)
    m = TransformerModel(pack, be)
    m.set_float_ops("native") if _native() else None
    enable_fused_hybrid(m, w, RING, head_fold=True)
    return m, prov


def _native() -> bool:
    from pgw.engine.model import native_float_available

    return bool(native_float_available())


def _draft(pack: InMemoryPack) -> TransformerModel:
    return TransformerModel(pack, PlainBackend(pack, DEFAULT_RING))


def _trip_rows(prov: Any) -> list[int]:
    return [int(arr.reshape(-1, arr.shape[-1]).shape[0]) for k, arr in prov.seen if not k.endswith(":r")]


@pytest.mark.parametrize("sched", ["fused2", "hybrid"])
@pytest.mark.parametrize("tree", list(TREES), ids=list(TREES))
@pytest.mark.parametrize("params", PARAMS, ids=["greedy", "seeded"])
def test_strict_draft_speculation_on_fused_schedules_is_exact(pack4: InMemoryPack, tiny_tokenizer: ChatTokenizer,  # noqa: F811
                                                               sched: str, tree: str, params: SamplingParams) -> None:
    build = _fused2 if sched == "fused2" else _hybrid
    prompt = LONG * 2
    ref = Generator(build(pack4, False)[0], tiny_tokenizer).generate(prompt, params)
    nodes = TREES[tree]
    rows = 4 if nodes is None or len(nodes) == 3 else len(nodes) + 1
    for masked in (False, True):
        model, prov = build(pack4, masked)
        gen = Generator(model, tiny_tokenizer, spec_rows=rows, spec_strict=True, draft=_draft(pack4),
                        spec_tree=nodes)
        out = gen.generate(prompt, params)
        assert out.token_ids == ref.token_ids and out.text == ref.text
        assert out.finish_reason == ref.finish_reason and out.logprobs == ref.logprobs
        if params.greedy:  # the draft is the target's own pack (standard schedule): most drafts are accepted
            assert gen.spec_stats["spec_accepted"] > 0
        if prov is not None:
            per: dict[str, list[int]] = {}
            for k, arr in prov.seen:
                if not k.endswith(":r"):
                    per.setdefault(k, []).append(int(arr.reshape(-1, arr.shape[-1]).shape[0]))
            assert len(per) == int(model._trip_plan()[0])
            for k, n in per.items():
                if n[0] != len(prompt):  # the folded head's trip: the prompt rows without logits go apart
                    n = [n[0] + n[1], *n[2:]]
                passes = n
                assert passes[0] == len(prompt), (k, n)
                assert all(x == rows for x in passes[1:]), (k, n)  # fixed rows on every decode pass
                assert len(passes) == out.completion_tokens  # strict: one pass per generated token


def test_tree_on_the_stale_hybrid_cache_follows_the_kept_path(pack4: InMemoryPack, tiny_tokenizer: ChatTokenizer  # noqa: F811
                                                              ) -> None:
    """A tree pass on the hybrid schedule moves the accepted path in the stale KV cache too: a long greedy answer
    with a draft that disagrees often (another seed's weights) still matches plain decoding."""
    from .conftest import save_tiny_variant

    model, _ = _hybrid(pack4, False)
    params = SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True)
    ref = Generator(_hybrid(pack4, False)[0], tiny_tokenizer).generate(LONG, params)
    other = InMemoryPack.from_hf(save_tiny_variant(_tmp(), "qwen2", 23, num_hidden_layers=2), name="d")
    gen = Generator(model, tiny_tokenizer, spec_rows=4, spec_strict=True, draft=_draft(other),
                    spec_tree=((0, 0), (0, 1), (1, 0)))
    out = gen.generate(LONG, params)
    assert out.token_ids == ref.token_ids
    assert gen.spec_stats["spec_passes"] > 0


def _tmp() -> Any:
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp(prefix="pgw-draft-"))


def test_mixed_schedule_still_refuses_trees() -> None:
    from pgw.engine.fused_mixed import MixedFusedSchedule

    assert not getattr(MixedFusedSchedule, "supports_tree", False)
    from pgw.engine.fused2 import Fused2Schedule

    assert Fused2Schedule.supports_tree
    assert torch is not None
