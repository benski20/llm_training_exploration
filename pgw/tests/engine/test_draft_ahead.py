"""The draft model drafting during the pass (``pgw.engine.draft_ahead.AheadDrafter``; ``spec_draft_ahead``,
SDK ``engine_draft_ahead``).

* a hit proposes exactly what the wrapped drafter would propose between the passes (tokens and confidence);
* a miss proposes nothing; hit or miss, no draft-model step runs in ``propose`` and the block that starts there
  always runs ``k + 1`` steps (the gateway's work between two passes does not depend on the text);
* the engine with it is exact (bit-identical to plain decoding, greedy and seeded) and the provider sees the same
  rows and passes;
* a wrapped ``BuiltinDrafter`` drops the guessed tokens of a miss from its cache (``rebase``).
"""

from __future__ import annotations

from typing import Any

import pytest

from pgw.core import DEFAULT_RING
from pgw.core.errors import ConfigError
from pgw.engine import ChatTokenizer, Generator, InMemoryPack, LocalMaskReservation, SamplingParams
from pgw.engine.draft_ahead import AheadDrafter
from pgw.engine.draft_source import SourceDrafter
from pgw.engine.generate import BuiltinDrafter, DraftJob
from pgw.engine.spec_engine import LayeredDrafter
from tests.engine.test_tree_spec import FLOATS, LONG, PARAMS, _draft, _head, _masked, _plain, _StepLog


class _Source:
    """A deterministic draft source with confidence; counts its model steps."""

    def __init__(self, scored: bool = True, fail_at: int = -1) -> None:
        self.calls: list[tuple[int, int]] = []  # (context length, k)
        self.fail_at = fail_at
        if not scored:
            self.propose_scored = None  # type: ignore[assignment]

    @staticmethod
    def _next(ctx: list[int]) -> int:
        return (ctx[-1] * 7 + (ctx[-2] if len(ctx) > 1 else 0) * 3 + 5) % 40

    def propose(self, context_ids: list[int], k: int) -> list[int]:
        self.calls.append((len(context_ids), k))
        if len(self.calls) - 1 == self.fail_at:
            raise RuntimeError("draft model failed")
        ctx, out = list(context_ids), []
        for _ in range(k):
            out.append(self._next(ctx))
            ctx.append(out[-1])
        return out

    def propose_scored(self, context_ids: list[int], k: int) -> tuple[list[int], list[tuple[float, int, float]]]:
        out = self.propose(context_ids, k)
        return out, [(0.5 + t / 100.0, (t + 1) % 40, 0.1) for t in out]

    def reset(self) -> None:
        return None


def _serial(ctx: list[int], k: int) -> tuple[list[int], list[tuple[float, int, float]]]:
    return _Source().propose_scored(ctx, k)


def _call(dr: AheadDrafter, st: Any, ctx: list[int], k: int) -> DraftJob:
    job = DraftJob(st, list(ctx), k)
    dr.propose_scored([job])
    return job


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_hit_equals_the_serial_draft_and_work_is_fixed(background: bool, k: int) -> None:
    src = _Source()
    dr = AheadDrafter(SourceDrafter(src), background=background)
    st = dr.open([1, 2], 64)
    ctx = [1, 2, 3]
    job = _call(dr, st, ctx, k)  # nothing guessed yet: no chain, and the block for the next pass starts
    assert job.out == [] and not job.scores
    dr._join()
    assert src.calls == [(3, k + 1)]
    for step in range(6):
        chain, _ = _serial(ctx, 2 * k + 1)
        if step % 3 == 2:  # the target's next token is not the guess: a miss
            ctx = ctx + job.out + [(chain[len(job.out)] + 1) % 40]
            job = _call(dr, st, ctx, k)
            assert job.out == [] and not job.scores
        else:  # the pass accepts the whole chain and its next token is the guess: a hit
            ctx = ctx + job.out + [chain[len(job.out)]]
            job = _call(dr, st, ctx, k)
            want, scores = _serial(ctx, k)
            assert job.out == want and job.scores == scores
        dr._join()
        # one block per pass, always k + 1 steps, and no step inside propose
        assert len(src.calls) == step + 2 and src.calls[-1] == (len(ctx) + len(job.out), k + 1)
    assert dr.stats["hits"] == 4 and dr.stats["misses"] == 3 and dr.stats["bg_calls"] == 7
    dr.close(st)


def test_a_pass_that_yields_a_start_of_the_chain_is_a_hit() -> None:
    """The engine may verify fewer of the chain's tokens than the draft model proposed: whatever the pass yields,
    if it is a start of the guessed chain the rest of the chain is the next proposal."""
    src = _Source()
    dr = AheadDrafter(SourceDrafter(src), background=False)
    st = dr.open([1], 64)
    ctx = [4, 9, 2]
    _call(dr, st, ctx, 3)
    chain, _ = _serial(ctx, 4)  # the guess and three tokens after it
    ctx2 = ctx + chain[:1]
    job = _call(dr, st, ctx2, 3)
    assert job.out == chain[1:4] == _serial(ctx2, 3)[0]
    more, _ = _serial(ctx2, 7)  # job.out, the next guess, three more
    ctx3 = ctx2 + more[:2]  # the pass yielded two tokens only, both on the chain
    job = _call(dr, st, ctx3, 3)
    assert job.out == more[2:5] == _serial(ctx3, 3)[0]
    assert job.scores == _serial(ctx3, 3)[1]
    job = _call(dr, st, [*ctx3[:-1], 39], 3)  # another context of the same length: nothing
    assert job.out == []


def test_sources_without_confidence_and_failures() -> None:
    dr = AheadDrafter(SourceDrafter(_Source(scored=False)), background=False)
    st = dr.open([1], 64)
    ctx = [5, 6]
    _call(dr, st, ctx, 2)
    ctx = ctx + _serial(ctx, 1)[0]
    job = _call(dr, st, ctx, 2)
    assert job.out == _serial(ctx, 2)[0] and job.scores is None
    plain = DraftJob(st, ctx + job.out + _serial(ctx + job.out, 1)[0], 2)
    dr.propose([plain])  # the Drafter protocol's own call: scores stay as they were (not asked for)
    assert plain.out == _serial(plain.context, 2)[0] and plain.scores is None
    # a block that raises: the next pass has no chain, the one after it has again
    src = _Source(fail_at=1)
    dr = AheadDrafter(SourceDrafter(src), background=True)
    st = dr.open([1], 64)
    ctx = [5, 6]
    _call(dr, st, ctx, 2)
    ctx = ctx + _serial(ctx, 1)[0]
    assert _call(dr, st, ctx, 2).out == _serial(ctx, 2)[0]  # its block fails (a SourceDrafter logs it)
    ctx = ctx + _serial(ctx, 3)[0]
    assert _call(dr, st, ctx, 2).out == []
    ctx = ctx + _serial(ctx, 1)[0]
    assert _call(dr, st, ctx, 2).out == _serial(ctx, 2)[0]
    dr.close(st)
    with pytest.raises(ConfigError):
        AheadDrafter(LayeredDrafter(None, None, lookup=4))
    with pytest.raises(ConfigError):
        AheadDrafter(object())


@pytest.mark.parametrize("native", FLOATS, ids=lambda x: "native" if x else "torch")
def test_builtin_drafter_drops_the_guessed_tokens_of_a_miss(qwen_pack: InMemoryPack, llama_pack: InMemoryPack,
                                                            native: bool) -> None:
    """Every hit of a wrapped draft model equals a fresh draft model's chain on the same context, also after
    misses (whose guessed tokens were fed to the draft's cache as context and must not stay there)."""
    tv = int(qwen_pack.arch.vocab_size)
    dr = AheadDrafter(BuiltinDrafter(_draft(qwen_pack, native), target_vocab=tv), target_vocab=tv, background=False)
    fresh_model = _draft(qwen_pack, native)

    def serial(ctx: list[int], k: int) -> list[int]:
        fresh = BuiltinDrafter(fresh_model, target_vocab=tv)
        st = fresh.open(ctx[:1], 128)
        fresh.prefill([st], [ctx[:1]])
        job = DraftJob(st, list(ctx), k)
        fresh.propose([job])
        fresh.close(st)
        return job.out

    prompt = list(LONG)
    st = dr.open(prompt, 128)
    dr.prefill([st], [prompt])
    ctx = [*prompt, 7]
    k = 3
    job = _call(dr, st, ctx, k)
    hits = 0
    for step in range(8):
        chain = serial(ctx, len(job.out) + 1)  # what the draft model would say after this context
        accept = len(job.out) if step % 2 == 0 else min(1, len(job.out))  # a full accept, then a partial one
        nxt = chain[accept] if step % 4 != 3 else (chain[accept] + 1) % tv
        ctx = ctx + job.out[:accept] + [nxt]
        job = _call(dr, st, ctx, k)
        if job.out:
            hits += 1
            assert job.out == serial(ctx, k), step
            assert job.scores is not None and len(job.scores) == len(job.out)
    assert hits >= 3 and dr.stats["misses"] >= 3
    dr.close(st)


@pytest.mark.parametrize("native", FLOATS, ids=lambda x: "native" if x else "torch")
@pytest.mark.parametrize("rows", [2, 4])
@pytest.mark.parametrize("params", PARAMS, ids=["greedy", "seeded"])
@pytest.mark.parametrize("same_draft", [True, False], ids=["draft=target", "other-draft"])
@pytest.mark.parametrize("others", [True, False], ids=["head+lookup", "model-only"])
def test_engine_with_the_draft_model_ahead_is_exact(qwen_pack: InMemoryPack, llama_pack: InMemoryPack,
                                                    tiny_tokenizer: ChatTokenizer, native: bool, rows: int,
                                                    params: SamplingParams, same_draft: bool, others: bool) -> None:
    prompt = LONG * 2
    base = Generator(_plain(qwen_pack, native), tiny_tokenizer).generate(prompt, params)
    model, client = _masked(qwen_pack, native)
    tv = int(model.arch.vocab_size)
    dmodel = _draft(qwen_pack if same_draft else llama_pack, native)
    log = _StepLog(dmodel)
    ahead = AheadDrafter(BuiltinDrafter(dmodel, target_vocab=tv), target_vocab=tv)
    drafter = LayeredDrafter(_head(model) if others else None, ahead, lookup=6 if others else 0, target_vocab=tv)
    gen = Generator(model, tiny_tokenizer, spec_rows=rows, spec_strict=True, drafter=drafter)
    res = LocalMaskReservation(qwen_pack, DEFAULT_RING, gen.mask_rows_needed(len(prompt), params.max_tokens))
    out = gen.generate(prompt, params, session=res)
    ahead._join()
    assert out.token_ids == base.token_ids and out.text == base.text
    assert out.finish_reason == base.finish_reason and out.logprobs == base.logprobs
    for lid in ("0.qkv", "1.down"):  # the provider's view: the prompt, then `rows` rows per generated token
        passes = [int(x.shape[0]) for k, x in client.received if k == lid]
        assert passes[0] == len(prompt) and all(n == rows for n in passes[1:])
        assert len(passes) == out.completion_tokens
    decode = out.completion_tokens - 1
    assert ahead.stats["calls"] == decode == ahead.stats["bg_calls"]
    assert ahead.stats["hits"] + ahead.stats["misses"] == decode
    # the draft model: the prompt, then exactly `rows` steps per pass (k + 1), all of them in the blocks
    assert len(log.steps) == 1 + rows * decode
    if same_draft and params.greedy and not others:
        # the draft is the target, so its guesses are right: after the first pass (no guess yet) every pass of
        # the answer carries the draft model's chain and its first token is accepted
        real = decode - int(gen.spec_stats["dummy_passes"])
        assert ahead.stats["hits"] >= real - 1 > 0
        assert gen.spec_stats["spec_accepted"] >= real - 2  # (the engine may spend rows on the runner-up)


def test_config_needs_the_engine_and_a_draft_model(tmp_path: Any) -> None:
    from pgw.sdk.options import SDKOptions

    SDKOptions(speculation="engine", engine_draft_model=True, engine_draft_ahead=True).validate()
    with pytest.raises(ValueError, match="engine_draft_ahead"):
        SDKOptions(speculation="engine", engine_draft_ahead=True).validate()
    with pytest.raises(ValueError, match="engine_draft"):
        SDKOptions(speculation="draft", engine_draft_model=True, engine_draft_ahead=True).validate()
