"""The speculation engine (``pgw.engine.spec_engine``): layered drafts, a dynamic token tree, a fixed row budget.

* the engine is exact: strict speculation with :class:`LayeredDrafter` (every mix of sources: lookup, draft head,
  draft model) is bit-identical to plain decoding (tokens, text, finish reason, logprobs), greedy and seeded,
  masked filler rows and padded rows, torch and native float paths;
* the provider's view does not depend on the tree: the same linears, in the same order, with the same row counts
  whether a pass carries a chain, a star, or filler rows only; exactly ``spec_rows`` rows per decode pass and one
  pass per generated token;
* the client's work per pass is fixed by ``spec_rows``: ``spec_rows - 1`` head rows and draft-model steps on
  every pass, and tree attention plans of one size (``tree_uniform``) whose results equal the ordinary plan's;
* the tree growth is best-first and the lookup index equals a brute-force suffix search.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core import DEFAULT_RING
from pgw.core.errors import ConfigError
from pgw.engine import (
    ChatTokenizer,
    Generator,
    InMemoryPack,
    LocalMaskReservation,
    SamplingParams,
    SequenceInput,
)
from pgw.engine.generate import BuiltinDrafter, DraftJob
from pgw.engine.model import _tree_plan
from pgw.engine.spec_engine import Calibration, LayeredDrafter, LookupIndex, expected_tokens, grow_tree
from tests.engine.test_tree_spec import FLOATS, LONG, PARAMS, TOPOS, _draft, _head, _masked, _plain, _StepLog

SOURCES = ["lookup", "head", "head+lookup", "model+lookup", "all"]


def _engine(pack: Any, other: Any, model: Any, sources: str, native: bool) -> tuple[LayeredDrafter, Any]:
    head = _head(model) if sources in ("head", "head+lookup", "all") else None
    dmodel = _draft(other, native) if sources in ("model+lookup", "all") else None
    chain = None if dmodel is None else BuiltinDrafter(dmodel, target_vocab=int(model.arch.vocab_size))
    lookup = 0 if sources == "head" else 6
    return LayeredDrafter(head, chain, lookup=lookup, target_vocab=int(model.arch.vocab_size)), dmodel


@pytest.mark.parametrize("native", FLOATS, ids=lambda x: "native" if x else "torch")
@pytest.mark.parametrize("sources", SOURCES)
@pytest.mark.parametrize("rows", [2, 4, 8])
@pytest.mark.parametrize("mode", ["filler", "pad", "pad-c2"])
@pytest.mark.parametrize("params", PARAMS, ids=["greedy", "seeded"])
def test_engine_is_exact(qwen_pack: InMemoryPack, llama_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer,
                         native: bool, sources: str, rows: int, mode: str, params: SamplingParams) -> None:
    prompt = LONG * 2
    base = Generator(_plain(qwen_pack, native), tiny_tokenizer).generate(prompt, params)
    model, client = _masked(qwen_pack, native)
    drafter, dmodel = _engine(qwen_pack, qwen_pack if rows != 4 else llama_pack, model, sources, native)
    log = _StepLog(dmodel) if dmodel is not None else None
    kw: dict[str, Any] = {}
    if mode != "filler":
        kw["spec_mask_rows"] = rows if mode == "pad" else min(2, rows)
    gen = Generator(model, tiny_tokenizer, spec_rows=rows, spec_strict=True, drafter=drafter, **kw)
    res = LocalMaskReservation(qwen_pack, DEFAULT_RING, gen.mask_rows_needed(len(prompt), params.max_tokens))
    out = gen.generate(prompt, params, session=res)
    assert out.token_ids == base.token_ids and out.text == base.text
    assert out.finish_reason == base.finish_reason and out.logprobs == base.logprobs
    for lid in ("0.qkv", "1.down"):
        passes = [int(x.shape[0]) for k, x in client.received if k == lid]
        assert passes[0] == len(prompt) and all(n == rows for n in passes[1:])
        assert len(passes) == out.completion_tokens
    decode = out.completion_tokens - 1
    assert drafter.stats["calls"] == decode and drafter.stats["steps"] == (rows - 1) * decode
    if drafter.head is not None:  # one head row per evaluation, every pass
        assert drafter.head.stats["steps"] == 0  # the head's own chain loop is not used
    if log is not None:  # the draft model: the prompt, then exactly rows - 1 steps per pass
        assert len(log.steps) == 1 + (rows - 1) * decode
    if sources != "head" and params.greedy and mode == "filler" and rows > 2:
        assert gen.spec_stats["spec_accepted"] > 0


class _Shape:
    """A dynamic-tree drafter with a given shape and given tokens (an oracle chain, a star of wrong tokens, or
    nothing at all)."""

    dynamic_tree = True
    supports_tree = True
    needs_prefill = False
    uses_features = False

    def __init__(self, kind: str, answer: list[int], prompt_len: int):
        self.kind, self.answer, self.n = kind, answer, prompt_len

    def open(self, prompt: Any, max_len: int) -> Any:
        return 1

    def prefill(self, states: Any, prompts: Any) -> None:
        return None

    def close(self, state: Any) -> None:
        return None

    def propose(self, jobs: Any) -> None:
        for j in jobs:
            done = len(j.context) - self.n  # answer tokens in the context (the pending one included)
            if self.kind == "chain":
                j.out = (self.answer[done : done + j.k] + [-1] * j.k)[: j.k]
                j.parents = list(range(j.k))
            elif self.kind == "star":
                j.out = [(self.answer[min(done, len(self.answer) - 1)] + 1 + i) % 200 for i in range(j.k)]
                j.parents = [0] * j.k
            elif self.kind == "mixed":
                nxt = [*self.answer[done:done + 2], 3, 3]
                j.out = ([5, nxt[0], 9, nxt[1]] + [11 + i for i in range(j.k)])[: j.k]
                j.parents = ([0, 0, 1, 2] + [0] * j.k)[: j.k]
            else:
                j.out, j.parents = [], None


@pytest.mark.parametrize("native", FLOATS, ids=lambda x: "native" if x else "torch")
@pytest.mark.parametrize("mode", ["filler", "pad"])
def test_provider_view_does_not_depend_on_the_tree(qwen_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer,
                                                   native: bool, mode: str) -> None:
    """Same request, four very different drafts (all accepted in a chain, a star of wrong tokens, a mixed tree,
    filler rows only): the provider receives the same linears in the same order with the same shapes and dtypes,
    and the answers are the plain answer."""
    rows = 6
    prompt = LONG * 2
    params = SamplingParams(max_tokens=14, temperature=0.0)
    base = Generator(_plain(qwen_pack, native), tiny_tokenizer).generate(prompt, params)
    views = {}
    accepted = {}
    for kind in ("chain", "star", "mixed", "none"):
        model, client = _masked(qwen_pack, native)
        kw: dict[str, Any] = {"spec_mask_rows": rows} if mode == "pad" else {}
        gen = Generator(model, tiny_tokenizer, spec_rows=rows, spec_strict=True,
                        drafter=_Shape(kind, list(base.token_ids), len(prompt)), **kw)
        res = LocalMaskReservation(qwen_pack, DEFAULT_RING, gen.mask_rows_needed(len(prompt), params.max_tokens))
        out = gen.generate(prompt, params, session=res)
        assert out.token_ids == base.token_ids and out.logprobs == base.logprobs
        views[kind] = [(k, tuple(x.shape), str(x.dtype)) for k, x in client.received]
        accepted[kind] = gen.spec_stats["spec_accepted"]
    assert views["chain"] == views["star"] == views["mixed"] == views["none"]
    assert accepted["chain"] > accepted["mixed"] > 0 and accepted["star"] == accepted["none"] == 0


@pytest.mark.parametrize("native", FLOATS, ids=lambda x: "native" if x else "torch")
@pytest.mark.parametrize("topo", ["chain4", "wide4", "tree8"])
def test_uniform_tree_attention_equals_the_ordinary_plan(qwen_pack: InMemoryPack, native: bool, topo: str) -> None:
    """``tree_uniform`` (private shapes): the same logits and the same cache as the ordinary tree plan, and a
    plan whose size depends on the node count only."""
    parents = [-1] + [p for p, _ in TOPOS[topo]]
    toks = [7, 11, 13, 17, 19, 23, 29, 31][: len(parents)]
    got = []
    for uniform in (False, True):
        model = _plain(qwen_pack, native)
        cache = model.new_cache(64)
        model.forward_batch([SequenceInput(LONG, cache)])
        lg = model.forward_batch([SequenceInput(toks, cache, last_logits=len(toks), tree_parents=parents,
                                                tree_uniform=uniform)])[0]
        rows = torch.stack([lg[i] for i in range(len(toks))])
        k, v = cache.layer_storage(1)
        got.append((rows, k[: cache.length].clone(), v[: cache.length].clone()))
    for a, b in zip(got[0], got[1], strict=True):
        assert torch.equal(a, b)
    n = len(parents)
    plans = [_tree_plan(p, 5, 5, n, True) for p in (parents, [-1, *list(range(n - 1))], [-1] + [0] * (n - 1))]
    assert all([(lo, hi, len(anc)) for lo, hi, _, anc in p.chains] == [(j, j + 1, n - 1) for j in range(n)]
               for p in plans)


def test_engine_work_is_the_same_on_dummy_passes(qwen_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer) -> None:
    """Strict mode: an answer that stops early is followed by dummy passes that run the engine as any other pass."""
    prompt = LONG * 2
    params = SamplingParams(max_tokens=12, temperature=0.0)
    base = Generator(_plain(qwen_pack), tiny_tokenizer).generate(prompt, params)
    model, client = _masked(qwen_pack, False)
    drafter = LayeredDrafter(_head(model), None, lookup=6, target_vocab=int(model.arch.vocab_size))
    gen = Generator(model, tiny_tokenizer, spec_rows=5, spec_strict=True, drafter=drafter)
    res = LocalMaskReservation(qwen_pack, DEFAULT_RING, gen.mask_rows_needed(len(prompt), params.max_tokens))
    out = gen.generate(prompt, params, session=res)
    assert out.token_ids == base.token_ids
    passes = [int(x.shape[0]) for k, x in client.received if k == "0.qkv"]
    assert len(passes) == out.completion_tokens and gen.spec_stats["dummy_passes"] > 0
    assert drafter.stats["calls"] == len(passes) - 1 and drafter.stats["steps"] == 4 * (len(passes) - 1)


def test_engine_config(qwen_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer) -> None:
    model = _plain(qwen_pack)
    with pytest.raises(ConfigError):
        LayeredDrafter(None, None, lookup=0)
    with pytest.raises(ConfigError):
        LayeredDrafter(object(), None)
    eng = LayeredDrafter(None, None, lookup=4)
    with pytest.raises(ConfigError):  # the engine picks the tree
        Generator(model, tiny_tokenizer, spec_rows=3, spec_strict=True, drafter=eng, spec_tree=((0, 0), (0, 1)))
    job = DraftJob(eng.open([], 8), [1, 2, 3, 1, 2], 3)
    eng.propose([job])
    assert job.out[:2] == [3, 1] and job.parents is not None and job.parents[:2] == [0, 1]


def test_grow_tree_is_best_first() -> None:
    # one likely continuation: a chain; an open next token: a star; mixed: the most valuable nodes first
    toks, par, prob = grow_tree(lambda n, path: [(len(path) + 1, 0.9), (99, 0.05)], 5)
    assert par == [0, 1, 2, 3, 4] and toks == [1, 2, 3, 4, 5]
    assert prob == pytest.approx([0.9 ** i for i in range(1, 6)])
    toks, par, prob = grow_tree(lambda n, path: [(10 + i, 0.2 - 0.01 * i) for i in range(5)], 4)
    assert par == [0, 0, 0, 0] and toks == [10, 11, 12, 13]
    toks, par, prob = grow_tree(lambda n, path: [(1, 0.6), (2, 0.3)], 4)
    assert prob == sorted(prob, reverse=True) and prob[:3] == pytest.approx([0.6, 0.36, 0.3])
    assert expected_tokens(prob) == pytest.approx(1 + sum(prob))
    # exhaustive check on a small random instance: no other tree of the same size has a higher estimate
    rng = random.Random(3)
    table: dict[tuple[int, ...], list[tuple[int, float]]] = {}

    def cands(node: int, path: list[int]) -> list[tuple[int, float]]:
        key = tuple(path)
        if key not in table:
            a = rng.random()
            table[key] = [(0, a), (1, (1 - a) * rng.random())]
        return table[key]

    _, _, prob = grow_tree(cands, 4)
    best = 0.0

    def search(frontier: list[tuple[float, tuple[int, ...]]], left: int, total: float) -> None:
        nonlocal best
        if left == 0:
            best = max(best, total)
            return
        for i, (p, path) in enumerate(frontier):
            kids = [(p * q, (*path, t)) for t, q in cands(0, list(path))]
            search(frontier[:i] + frontier[i + 1:] + kids, left - 1, total + p)

    search([(q, (t,)) for t, q in cands(0, [])], 4, 0.0)
    assert sum(prob) == pytest.approx(best)


def test_lookup_index_equals_brute_force() -> None:
    rng = random.Random(1)
    idx = LookupIndex(max_n=5, min_n=1, window=64)

    def brute(seq: list[int], real: int) -> tuple[int, int]:
        # longest suffix of seq (capped) that also ends at an earlier position e <= real - 1 of the real
        # context, latest such position; the candidate is the token after it
        best = (0, -1, -1)
        for e in range(1, real):
            n = 0
            while n < 5 and e - 1 - n >= 0 and seq[e - 1 - n] == seq[len(seq) - 1 - n] and e - 1 - n < real:
                n += 1
            if n and (n, e) > best[:2]:
                best = (n, e, seq[e])
        return (best[0], best[2]) if best[0] else (0, -1)

    for _ in range(200):
        ctx = [rng.randrange(4) for _ in range(rng.randrange(2, 40))]
        arr, m = idx.root(ctx)
        assert idx.best(arr, m) == brute(ctx, len(ctx))
        tok = rng.randrange(4)
        m2 = idx.child(arr, m, tok)
        assert idx.best(arr, m2) == brute([*ctx, tok], len(ctx))
        tok2 = rng.randrange(4)
        assert idx.best(arr, idx.child(arr, m2, tok2)) == brute([*ctx, tok, tok2], len(ctx))
    assert Calibration().lookup_p(100) == Calibration().lookup[-1] and Calibration().head_p(1.0) > 0.85


QWEN05 = Path(os.environ.get("PGW_TEST_QWEN05_PACK", "/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct"))


@pytest.mark.timeout(3600)
@pytest.mark.skipif(not (QWEN05 / "manifest.json").is_file(), reason="no local Qwen2.5-0.5B pack")
@pytest.mark.parametrize("params", [SamplingParams(max_tokens=20, temperature=0.0, logprobs=2),
                                    SamplingParams(max_tokens=14, temperature=0.8, top_p=0.95, seed=11)],
                         ids=["greedy", "seeded"])
def test_engine_is_exact_on_qwen05b(params: SamplingParams) -> None:
    """The real Qwen2.5-0.5B-Instruct with its shipped draft head and the lookup, dynamic trees of 5 nodes: the
    strict generator's answer is the plain answer bit for bit (tokens, text, logprobs), on a prompt whose answer
    partly copies the prompt."""
    from pgw.engine import PlainBackend, TransformerModel
    from pgw.engine.generate import FeatureHeadDrafter
    from pgw.modelpack import ModelPack
    from pgw.sdk.draft_heads import resolve_draft_head

    pack = ModelPack.open(QWEN05, verify="fingerprint")
    tok = ChatTokenizer.from_pack(pack)
    model = TransformerModel(pack, PlainBackend(pack, DEFAULT_RING))
    ids = list(tok.apply_chat_template(
        [{"role": "user", "content": "Repeat this sentence, then explain it in a few words: The harbor opens at "
                                     "six and the first ferry leaves at a quarter past."}],
        add_generation_prompt=True))
    base = Generator(model, tok).generate(ids, params)
    head = FeatureHeadDrafter.from_file(resolve_draft_head("qwen2.5-0.5b-instruct"),
                                        model.embed_tokens.to(torch.float32),
                                        target_vocab=int(model.arch.vocab_size), kernel="auto", ring=DEFAULT_RING)
    drafter = LayeredDrafter(head, None, lookup=8, target_vocab=int(model.arch.vocab_size))
    gen = Generator(model, tok, spec_rows=6, spec_strict=True, drafter=drafter)
    out = gen.generate(ids, params)
    assert out.token_ids == base.token_ids and out.text == base.text
    assert out.finish_reason == base.finish_reason and out.logprobs == base.logprobs
    assert drafter.stats["steps"] == 5 * drafter.stats["calls"]
    if params.greedy:
        assert gen.spec_stats["spec_accepted"] >= 4  # the copied sentence


def test_merge_keeps_one_token_per_node() -> None:
    from pgw.engine.spec_engine import _merge

    # a confident source keeps its estimate; a token proposed against it gets what is left, not its own estimate
    got = dict(_merge([(1, 0.9), (2, 0.5), (3, 0.3)]))
    assert got == {1: pytest.approx(0.9), 2: pytest.approx(0.1)}
    # sources that agree reinforce each other
    got = dict(_merge([(1, 0.5), (1, 0.5), (2, 0.2), (-1, 0.9)]))
    assert got == {1: pytest.approx(0.75), 2: pytest.approx(0.2)}


def test_draft_model_chain_with_confidence() -> None:
    """A draft source that reports its confidence: the chain is the tree's backbone, its runner-up a sibling, and
    a lookup token the model leaves no room for comes last."""
    from pgw.engine.draft_source import SourceDrafter

    class Src:
        calls = 0

        def propose(self, context_ids: list[int], k: int) -> list[int]:
            return [5, 6, 7][:k]

        def propose_scored(self, context_ids: list[int], k: int) -> tuple[list[int], list[tuple[float, int, float]]]:
            Src.calls += 1
            return [5, 6, 7][:k], [(0.95, 9, 0.04)] * min(k, 3)

        def reset(self) -> None:
            return None

    eng = LayeredDrafter(None, SourceDrafter(Src()), lookup=4)
    st = eng.open([1, 2], 16)
    job = DraftJob(st, [1, 2, 8, 1, 2], 5)  # the lookup proposes 8 after "1 2"
    eng.propose([job])
    assert Src.calls == 1 and job.out[:3] == [5, 6, 7] and job.parents is not None and job.parents[:3] == [0, 1, 2]
    assert set(job.out[3:]) <= {8, 9} and all(p in (0, 1, 2) for p in job.parents[3:])
    eng.close(st)
    plain = LayeredDrafter(None, SourceDrafter(type("P", (), {"propose": Src.propose, "reset": Src.reset})()),
                           lookup=0)
    job = DraftJob(plain.open([1], 8), [1, 2], 3)  # a source without confidence: the flat estimate, a chain
    plain.propose([job])
    assert job.out == [5, 6, 7] and job.parents == [0, 1, 2]
