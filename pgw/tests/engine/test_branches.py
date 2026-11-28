"""Parallel answer branches sharing a KV prefix (``pgw.engine.branches``): every branch is bit-identical to its prompt
generated alone from scratch (masked == plain), every pass has the same public shape whatever the branches do,
every row (filler rows included) is integrity-checked, and no masked payload row ever repeats."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from pgw.core import DEFAULT_RING, ConfigError, IntegrityError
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
from pgw.engine.branches import BranchDecoder
from pgw.engine.model import native_float_available

pytestmark = pytest.mark.skipif(not native_float_available(), reason="pgw_fast without the native float path")

PROMPT = [256, 72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33, 10]
SUFFIXES = [[258, 10, 49, 46], [258, 10, 50, 46, 32, 120], [258, 10, 51]]


def _native(pack: InMemoryPack, backend: Any = None) -> TransformerModel:
    m = TransformerModel(pack, backend if backend is not None else PlainBackend(pack, DEFAULT_RING))
    m.set_float_ops("native")
    return m


def _masked(pack: InMemoryPack, **kw: Any) -> tuple[Generator, LocalComputeClient]:
    client = LocalComputeClient(pack, record=True, **kw)
    m = _native(pack, MaskedBackend(pack, None, client, DEFAULT_RING, pack.fingerprint))
    return Generator(m, None), client


def _sessions(pack: InMemoryPack, n: int, rows: int) -> list[LocalMaskReservation]:
    return [LocalMaskReservation(pack, DEFAULT_RING, rows) for _ in range(n)]


def _run(gen: Generator, pack: InMemoryPack, params: Any, suffixes: list[list[int]], *, width: int = 4,
         suffix_rows: int = 8, masked: bool = True, outline: int = 5, **kw: Any) -> tuple[Any, list[int]]:
    dec = BranchDecoder(gen, width=width, suffix_rows=suffix_rows, **kw)
    p0 = SamplingParams(max_tokens=outline, temperature=0.0, ignore_eos=True)
    sess0 = LocalMaskReservation(pack, DEFAULT_RING, len(PROMPT) + outline) if masked else None
    pre = dec.capture(PROMPT, p0, session=sess0)
    assert pre.result is not None
    shared = PROMPT + pre.result.token_ids
    budget = max(p.max_tokens for p in params) if isinstance(params, list) else params.max_tokens
    sessions = _sessions(pack, width, dec.rows_needed(pre, suffix_rows, budget)) if masked else None
    return dec.run(pre, shared, suffixes, params, sessions=sessions), shared


def _solo(pack: InMemoryPack, prompt: list[int], params: SamplingParams) -> Any:
    return Generator(_native(pack), None).generate(prompt, params)


@pytest.mark.parametrize("sampling", ["greedy", "seeded"])
def test_branches_bit_identical_to_solo(qwen_pack: InMemoryPack, sampling: str) -> None:
    """Masked branches == each branch's whole prompt generated alone by the plain engine (tokens, logprobs)."""
    if sampling == "greedy":
        params = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True, logprobs=2) for m in (6, 3, 9)]
    else:
        params = [SamplingParams(max_tokens=7, temperature=0.9, top_p=0.95, seed=10 + i, ignore_eos=True, logprobs=2)
                  for i in range(3)]
    gen, _ = _masked(qwen_pack)
    run, shared = _run(gen, qwen_pack, params, SUFFIXES)
    assert len(run.results) == 3
    for suf, p, got in zip(SUFFIXES, params, run.results, strict=True):
        want = _solo(qwen_pack, shared + suf, p)
        assert got.token_ids == want.token_ids
        assert got.logprobs == want.logprobs
        assert got.finish_reason == want.finish_reason
    assert run.passes == max(p.max_tokens for p in params)


def test_identical_branches_never_repeat_a_masked_row(qwen_pack: InMemoryPack) -> None:
    """Two branches with the same suffix feed identical plaintext rows: their masks (and payloads) still differ,
    and no payload row of the whole run (capture, branches, filler rows) repeats."""
    gen, client = _masked(qwen_pack)
    params = SamplingParams(max_tokens=5, temperature=0.0, ignore_eos=True, logprobs=1)
    run, _ = _run(gen, qwen_pack, params, [SUFFIXES[0], SUFFIXES[0]])
    a, b = run.results
    assert a.token_ids == b.token_ids and a.logprobs == b.logprobs
    seen: set[bytes] = set()
    rows = 0
    for _lid, x in client.received:
        for r in x.numpy():
            seen.add(r.tobytes())
            rows += 1
    assert rows > 0 and len(seen) == rows


def _shape(client: LocalComputeClient, start: int) -> list[tuple[str, int]]:
    return [(lid, int(x.shape[0])) for lid, x in client.received[start:]]


def test_fixed_shape_hides_branch_count_and_lengths(qwen_pack: InMemoryPack) -> None:
    """Fixed width K and suffix rows S: the provider's transcript (items per trip, rows per item) is the same for
    1 or 3 branches, any suffix lengths and any branch lengths with the same longest branch."""
    shapes = []
    for suffixes, budgets in (([SUFFIXES[0]], [6]), (SUFFIXES, [6, 2, 4]), ([SUFFIXES[2], SUFFIXES[1]], [1, 6])):
        gen, client = _masked(qwen_pack)
        params = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True) for m in budgets]
        n0 = [0]
        orig = gen.model.forward_batch

        def fb(seqs: Any, _o: Any = orig, _n: list[int] = n0, _c: LocalComputeClient = client) -> Any:
            if len(seqs) == 4 and not _n[0]:
                _n[0] = len(_c.received)  # the first branch pass
            return _o(seqs)

        gen.model.forward_batch = fb  # type: ignore[method-assign]
        run, _ = _run(gen, qwen_pack, params, suffixes, width=4, suffix_rows=8)
        assert run.passes == 6 and run.rows_per_pass == [4 * 8] + [4] * 5
        shapes.append(_shape(client, n0[0]))
    assert shapes[0] == shapes[1] == shapes[2]
    qkv = [r for lid, r in shapes[0] if lid == "0.qkv"]
    assert qkv == [8] * 4 + [1] * 4 * 5  # K items per trip: S rows in the first pass, then one row each


def test_pad_to_budget_hides_the_longest_branch(qwen_pack: InMemoryPack) -> None:
    gen, _ = _masked(qwen_pack)
    params = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True) for m in (2, 3)]
    run, shared = _run(gen, qwen_pack, params, SUFFIXES[:2], width=3, pad_to_budget=True)
    assert run.passes == 3
    gen2, _ = _masked(qwen_pack)
    run2, _ = _run(gen2, qwen_pack, [SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True)] * 2,
                   SUFFIXES[:2], width=3, pad_to_budget=True)
    assert run.rows_per_pass == run2.rows_per_pass
    assert run.results[0].token_ids == _solo(qwen_pack, shared + SUFFIXES[0], params[0]).token_ids


@pytest.mark.parametrize("target", ["live", "finished", "ghost"])
def test_a_wrong_row_fails_the_integrity_check(qwen_pack: InMemoryPack, target: str) -> None:
    """Tampering with one row of one item (a live branch, a finished branch's filler row or an unused slot's
    filler row) raises IntegrityError: every row is checked, filler rows like real ones."""
    state = {"items": 0, "armed_at": -1}
    # decode pass layout: 4 items per linear (branch 0, branch 1, ghost 2, ghost 3); branch 1 ends after 1 token
    slot = {"live": 0, "finished": 1, "ghost": 3}[target]

    def tamper(lid: str, y: torch.Tensor) -> torch.Tensor:
        state["items"] += 1
        if state["armed_at"] >= 0 and lid == "1.gate_up":
            k = state["items"] - state["armed_at"]
            if k % 4 == (slot + 1) % 4:
                y = y.clone()
                y[0, 0] += 1
        return y

    gen, _ = _masked(qwen_pack, tamper=tamper)
    params = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True) for m in (4, 1)]
    orig = gen.model.forward_batch
    passes = [0]

    def fb(seqs: Any) -> Any:
        if len(seqs) == 4:
            passes[0] += 1
            if passes[0] == 3:  # a decode pass after branch 1 has ended
                state["armed_at"] = state["items"]
        return orig(seqs)

    gen.model.forward_batch = fb  # type: ignore[method-assign]
    with pytest.raises(IntegrityError):
        _run(gen, qwen_pack, params, SUFFIXES[:2], width=4, suffix_rows=8)
        gen.model.backend.join_checks()


def test_filler_rows_are_masked_rows(qwen_pack: InMemoryPack) -> None:
    """Filler rows take a mask like a live row (the same code path, a fresh one-time mask each) and their
    payloads look like masked rows: uniform on the ring, top bit set half the time."""
    gen, client = _masked(qwen_pack)
    params = SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True)
    width, s_rows = 4, 8
    dec = BranchDecoder(gen, width=width, suffix_rows=s_rows)
    pre = dec.capture(PROMPT, SamplingParams(max_tokens=3, temperature=0.0, ignore_eos=True),
                      session=LocalMaskReservation(qwen_pack, DEFAULT_RING, len(PROMPT) + 3))
    sessions = _sessions(qwen_pack, width, dec.rows_needed(pre, s_rows, 6))
    n0 = len(client.received)
    run = dec.run(pre, PROMPT + pre.result.token_ids, [SUFFIXES[0]], params, sessions=sessions)  # type: ignore[union-attr]
    from pgw.core.types import LinearId, LinearKind

    qkv = LinearId(0, LinearKind.QKV)
    used = [dec.rows_needed(pre, s_rows, 6) - s.remaining(qkv) for s in sessions]
    assert used == [s_rows + run.passes - 1] * width  # every slot, live or filler, one mask row per row
    # filler payloads (slots 1..3) vs live payloads (slot 0) of the decode passes: same distribution
    items = [x for lid, x in client.received[n0:] if lid == "0.qkv"][width:]
    live = np.concatenate([items[i].numpy() for i in range(0, len(items), width)]).ravel().astype(np.float64)
    fill = np.concatenate([items[i].numpy() for i in range(len(items)) if i % width]).ravel().astype(np.float64)
    for v in (live, fill):
        u = v / DEFAULT_RING.modulus
        assert abs(u.mean() - 0.5) < 0.05 and abs(u.var() - 1 / 12) < 0.02
        top = (v.astype(np.uint64) >> np.uint64(DEFAULT_RING.k - 1)) & np.uint64(1)
        assert 0.4 < top.mean() < 0.6


def test_refusals(qwen_pack: InMemoryPack, tiny_tokenizer: ChatTokenizer) -> None:
    gen = Generator(_native(qwen_pack), None)
    dec = BranchDecoder(gen, width=2, suffix_rows=4)
    pre = dec.capture(PROMPT, SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True))
    shared = PROMPT + pre.result.token_ids  # type: ignore[union-attr]
    p = SamplingParams(max_tokens=2, temperature=0.0)
    with pytest.raises(ConfigError, match="exceed the fixed width"):
        dec.run(pre, shared, SUFFIXES, p, wipe_prefix=False)
    with pytest.raises(ConfigError, match="suffix_rows"):
        dec.run(pre, shared, [SUFFIXES[1]], p, wipe_prefix=False)
    with pytest.raises(ConfigError, match="start with the captured"):
        dec.run(pre, [1, *shared[1:]], [SUFFIXES[2]], p, wipe_prefix=False)
    draft = TransformerModel(qwen_pack, PlainBackend(qwen_pack, DEFAULT_RING))
    with pytest.raises(ConfigError, match="speculation"):
        BranchDecoder(Generator(_native(qwen_pack), None, draft=draft, spec_tokens=2))
    # an ordinary run still works after the refusals; the prefix is wiped afterwards
    run = dec.run(pre, shared, [SUFFIXES[2]], p)
    assert len(run.results) == 1 and pre.cache.length == 0
