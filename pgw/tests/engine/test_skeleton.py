"""Outline-then-expand orchestration (``pgw.engine.skeleton``): each expanded point is exact (bit-identical to its
own prompt generated alone), the provider-visible shape (passes, items, rows) does not depend on the outline (how
many points, how long, fallback or not), and every reservation is closed."""

from __future__ import annotations

from typing import Any

import pytest

from pgw.core import DEFAULT_RING
from pgw.engine import (
    ChatTokenizer,
    Generator,
    InMemoryPack,
    LocalComputeClient,
    LocalMaskReservation,
    MaskedBackend,
    PlainBackend,
    SamplingParams,
    TransformerModel,
)
from pgw.engine.model import native_float_available
from pgw.engine.skeleton import SkeletonOrchestrator, parse_points

pytestmark = pytest.mark.skipif(not native_float_available(), reason="pgw_fast without the native float path")


def _native(pack: InMemoryPack, backend: Any = None) -> TransformerModel:
    m = TransformerModel(pack, backend if backend is not None else PlainBackend(pack, DEFAULT_RING))
    m.set_float_ops("native")
    return m


class _Sessions:
    def __init__(self, pack: InMemoryPack) -> None:
        self.pack = pack
        self.made: list[Any] = []

    def __call__(self, rows: int) -> Any:
        r = LocalMaskReservation(self.pack, DEFAULT_RING, rows)
        self.made.append(r)
        return r


def _orch(pack: InMemoryPack, tok: ChatTokenizer, points: Any = None, **kw: Any) -> tuple[Any, Any, Any]:
    client = LocalComputeClient(pack, record=True)
    gen = Generator(_native(pack, MaskedBackend(pack, None, client, DEFAULT_RING, pack.fingerprint)), tok)
    ss = _Sessions(pack)
    extra = {"points": points} if points is not None else {}
    o = SkeletonOrchestrator(gen, tok, width=4, suffix_rows=40, outline_tokens=6, branch_tokens=5, sessions=ss,
                             skeleton_prompt="Outline: {q}", expand_prompt="Point {i}: {p}", fallback_prompt="All.",
                             **extra, **kw)
    return o, client, ss


def test_outline_messages_put_the_instruction_in_the_system_message(qwen_pack: InMemoryPack,
                                                                     tiny_tokenizer: ChatTokenizer) -> None:
    gen = Generator(_native(qwen_pack), tiny_tokenizer)
    o = SkeletonOrchestrator(gen, tiny_tokenizer)
    a = o.outline_messages([{"role": "user", "content": "Q?"}])
    assert a[0]["role"] == "system" and "skeleton" in a[0]["content"] and a[1] == {"role": "user", "content": "Q?"}
    b = o.outline_messages([{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Q?"}])
    assert b[0]["content"].startswith("Be kind.\n\n") and len(b) == 2
    with pytest.raises(Exception, match="user message"):
        o.outline_messages([{"role": "assistant", "content": "x"}])


def test_parse_points() -> None:
    out = "Here:\n1. Seal drafts\n2) **Use LEDs**\n  3. Smart thermostat\nnot a point\n4.\n"
    assert parse_points(out, 8) == ["Seal drafts", "Use LEDs", "Smart thermostat"]
    assert parse_points(out, 2) == ["Seal drafts", "Use LEDs"]


def test_points_are_exact_and_shape_is_public(qwen_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer) -> None:
    shapes = []
    for q, pts in (("Bake bread?", ["flour", "knead", "bake"]), ("Wash a car", None)):
        o, client, ss = _orch(qwen_pack, tiny_tokenizer,
                              points=(lambda _t, _k, _p=pts: list(_p)) if pts else None)
        ans = o.run([{"role": "user", "content": q}])
        assert ans.fallback == (pts is None)
        assert len(ans.branches) == (3 if pts else 1)
        # each branch is the model's exact continuation of its own prompt
        conv = o.outline_messages([{"role": "user", "content": q}])
        ids = tiny_tokenizer.apply_chat_template(conv)
        ref = Generator(_native(qwen_pack), tiny_tokenizer)
        o_ref = ref.generate(ids, SamplingParams(max_tokens=6, temperature=0.0))
        toks = list(o_ref.token_ids)
        stopped = o_ref.finish_reason == "stop"
        if stopped:
            toks.append(next(t for t in ref._eos))  # the stop token the outline ended with (fed to the branches)
        assert tiny_tokenizer.decode(o_ref.token_ids) == ans.outline
        for i, r in enumerate(ans.run.results):
            stop_text = tiny_tokenizer.decode([toks[-1]], skip_special_tokens=False) if stopped else None
            ask = f"Point {i + 1}: {pts[i]}" if pts else "All."
            suffix = o._turn_ids(conv, ask, stop_text)
            want = ref.generate(ids + toks + suffix, SamplingParams(max_tokens=5, temperature=0.0))
            assert r.token_ids == want.token_ids
        assert ans.passes == 6 + ans.run.passes and ans.outline_passes == 6
        assert len(ss.made) == 1 + (ans.outline_tokens < 6) + 4  # the outline, its filler passes, one per slot
        assert all(s._closed for s in ss.made)  # every reservation closed (unused rows burned)
        shapes.append([(lid, int(x.shape[0])) for lid, x in client.received])
    # same prompt length (public), same passes and rows whatever the outline did
    a, b = shapes
    assert [r for lid, r in a if lid == "0.o"][1:] == [r for lid, r in b if lid == "0.o"][1:]
