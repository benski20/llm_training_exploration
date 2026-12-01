"""The swappable draft interface (pgw.engine.draft_source): any proposer behind ``propose(context_ids, k)`` (and
``propose_tree`` for trees) drives strict speculation on the fused2 schedule without touching acceptance or verify.

Whatever the source proposes (the exact continuation, garbage, out-of-vocabulary ids, or an exception), the answer
is bit-identical to plain decoding and the provider sees ``spec_rows`` rows in every decode pass and one pass per
generated token.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pgw.core.errors import ConfigError
from pgw.engine import ChatTokenizer, Generator, InMemoryPack, SamplingParams
from pgw.engine.draft_source import DraftSource, SourceDrafter, TreeDraftSource

from .test_fused_hybrid import pack4  # noqa: F401  (the 4-layer pack fixture)
from .test_fused_spec_draft import LONG, _fused2

PARAMS = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)


class Oracle:
    """Proposes the reference answer (all drafts accepted)."""

    def __init__(self, prompt: Sequence[int], answer: Sequence[int]) -> None:
        self.full = list(prompt) + list(answer)
        self.resets = 0

    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        n = len(context_ids)
        nxt = self.full[n : n + k] if self.full[:n] == list(context_ids) else []
        return nxt + [0] * (k - len(nxt))

    def propose_tree(self, context_ids: Sequence[int], nodes: Sequence[tuple[int, int]]) -> list[int]:
        out: list[int] = []
        for par, rank in nodes:  # rank 0 on the main path: the answer; other nodes: a wrong token
            depth, p = 1, par
            while p != 0:
                depth, p = depth + 1, nodes[p - 1][0]
            out.append(self.propose(context_ids, depth)[-1] if rank == 0 else 1 + rank)
        return out

    def reset(self) -> None:
        self.resets += 1


class Garbage:
    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        return [10**9, -5, 3, 7, 7, 7, 7, 7, 7][:k]

    def reset(self) -> None:
        pass


class Broken:
    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        raise RuntimeError("draft backend down")

    def reset(self) -> None:
        pass


def _rows_per_pass(prov: Any, prompt_len: int) -> dict[str, list[int]]:
    per: dict[str, list[int]] = {}
    for key, arr in prov.seen:
        if not key.endswith(":r"):
            per.setdefault(key, []).append(int(arr.reshape(-1, arr.shape[-1]).shape[0]))
    for key, n in per.items():
        if n[0] != prompt_len:  # the folded head's trip: the prompt rows without logits go apart
            per[key] = [n[0] + n[1], *n[2:]]
    return per


@pytest.mark.parametrize("kind", ["oracle", "oracle_tree", "garbage", "broken"])
def test_source_drafter_is_exact_with_fixed_rows(pack4: InMemoryPack, tiny_tokenizer: ChatTokenizer,  # noqa: F811
                                                 kind: str) -> None:
    prompt = LONG * 2
    ref = Generator(_fused2(pack4, False)[0], tiny_tokenizer).generate(prompt, PARAMS)
    src: Any = {"oracle": Oracle(prompt, ref.token_ids), "oracle_tree": Oracle(prompt, ref.token_ids),
                "garbage": Garbage(), "broken": Broken()}[kind]
    assert isinstance(src, DraftSource)
    tree = ((0, 0), (1, 0), (0, 1)) if kind == "oracle_tree" else None
    model, prov = _fused2(pack4, True)
    drafter = SourceDrafter(src, target_vocab=pack4.arch.vocab_size)
    gen = Generator(model, tiny_tokenizer, spec_rows=4, spec_strict=True, drafter=drafter, spec_tree=tree)
    out = gen.generate(prompt, PARAMS)
    assert out.token_ids == ref.token_ids and out.text == ref.text
    if kind.startswith("oracle"):
        assert gen.spec_stats["spec_accepted"] > 0
        assert src.resets == 1  # the last open sequence closed
    else:
        assert gen.spec_stats["spec_accepted"] == 0
    if kind == "broken":
        assert drafter.stats["failed"] == drafter.stats["calls"] > 0
    for key, n in _rows_per_pass(prov, len(prompt)).items():
        assert n[0] == len(prompt), (key, n)
        assert all(x == 4 for x in n[1:]), (key, n)
        assert len(n) == out.completion_tokens


def test_chain_only_source_refuses_trees(pack4: InMemoryPack, tiny_tokenizer: ChatTokenizer) -> None:  # noqa: F811
    assert not SourceDrafter(Garbage()).supports_tree
    assert isinstance(Oracle([], []), TreeDraftSource)
    with pytest.raises(ConfigError, match="tree"):
        Generator(_fused2(pack4, False)[0], tiny_tokenizer, spec_rows=4, spec_strict=True,
                  drafter=SourceDrafter(Garbage()), spec_tree=((0, 0), (1, 0), (0, 1)))
    with pytest.raises(ConfigError, match="propose"):
        SourceDrafter(object())  # type: ignore[arg-type]


def test_branch_shape() -> None:
    from pgw.engine.draft_source import branch_shape
    from pgw.sdk.draft_models import default_tree

    assert branch_shape([(0, 0), (1, 0), (2, 0)]) == [(0, 1), (0, 2), (0, 3)]
    assert branch_shape(default_tree(6)) == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)]
    for bad in ([(0, 1)], [(0, 0), (0, 0)], [(0, 0), (1, 1)], [(0, 0), (0, 1), (1, 0), (1, 0)]):
        with pytest.raises(ConfigError, match="greedy branches"):
            branch_shape(bad)


def _gguf() -> Any:
    import os
    from pathlib import Path

    pytest.importorskip("llama_cpp")
    p = Path(os.environ.get("PGW_GGUF_DIR", ".")) / "qwen2.5-0.5b-instruct-q8_0.gguf"
    if not p.is_file():
        pytest.skip("no qwen2.5-0.5b-instruct-q8_0.gguf under PGW_GGUF_DIR")
    return p


@pytest.mark.parametrize("tree", [None, ((0, 0), (1, 0), (0, 1))], ids=["chain", "tree"])
def test_llamacpp_source_on_masked_fused2_is_exact(pack4: InMemoryPack, tiny_tokenizer: ChatTokenizer,  # noqa: F811
                                                   tree: Any) -> None:
    """The real llama.cpp draft (another model and vocabulary than the tiny target: drafts are mostly wrong) behind
    SourceDrafter: the answer is plain decoding's, every decode pass has spec_rows rows."""
    from pgw.engine.draft_source import LlamaCppDraftSource

    path = _gguf()
    prompt = LONG * 2
    ref = Generator(_fused2(pack4, False)[0], tiny_tokenizer).generate(prompt, PARAMS)
    src = LlamaCppDraftSource.from_file(path, n_threads=2, n_ctx=256, tree_width=2,
                                        vocab_limit=pack4.arch.vocab_size)
    try:
        model, prov = _fused2(pack4, True)
        drafter = SourceDrafter(src, target_vocab=pack4.arch.vocab_size)
        gen = Generator(model, tiny_tokenizer, spec_rows=4, spec_strict=True, drafter=drafter, spec_tree=tree)
        out = gen.generate(prompt, PARAMS)
        assert out.token_ids == ref.token_ids
        assert drafter.stats["failed"] == 0 and drafter.stats["calls"] == out.completion_tokens - 1
        for key, n in _rows_per_pass(prov, len(prompt)).items():
            assert all(x == 4 for x in n[1:]), (key, n)
            assert len(n) == out.completion_tokens
    finally:
        src.close()


def test_draft_threads_and_cpus_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """``PGW_DRAFT_THREADS`` / ``PGW_DRAFT_CPUS``: the draft model's thread count and the CPUs its threads run on.
    Inside ``pinned`` the calling thread and the threads it starts (as llama.cpp starts its workers) are
    restricted to those CPUs; afterwards the caller has its previous set again."""
    import os
    import threading

    from pgw.core.errors import ConfigError
    from pgw.engine.draft_llamacpp import draft_cpus, draft_threads, pinned

    monkeypatch.delenv("PGW_DRAFT_THREADS", raising=False)
    monkeypatch.delenv("PGW_DRAFT_CPUS", raising=False)
    assert draft_cpus() == () and draft_threads(3) == 3
    monkeypatch.setenv("PGW_DRAFT_THREADS", "6")
    assert draft_threads(3) == 6
    for bad in ("0", "x", "1000"):
        monkeypatch.setenv("PGW_DRAFT_THREADS", bad)
        with pytest.raises(ConfigError):
            draft_threads(3)
    monkeypatch.delenv("PGW_DRAFT_THREADS")
    if not hasattr(os, "sched_setaffinity"):
        monkeypatch.setenv("PGW_DRAFT_CPUS", "0-1")
        assert draft_cpus() == () and draft_threads(3) == 3
        return
    mine = sorted(os.sched_getaffinity(0))
    monkeypatch.setenv("PGW_DRAFT_CPUS", f"{mine[0]}-{mine[0]}, {mine[-1]}, 4095")  # 4095: not ours, dropped
    want = tuple(sorted({mine[0], mine[-1]}))
    assert draft_cpus() == want and draft_threads(3) == len(want)
    for bad in ("a-b", "3-1", "-2", "5000"):
        monkeypatch.setenv("PGW_DRAFT_CPUS", bad)
        with pytest.raises(ConfigError):
            draft_cpus()
    before = os.sched_getaffinity(0)
    seen: list[set[int]] = []
    with pinned((mine[0],)):
        assert os.sched_getaffinity(0) == {mine[0]}
        t = threading.Thread(target=lambda: seen.append(os.sched_getaffinity(0)))
        t.start()
        t.join()
    assert seen == [{mine[0]}]
    assert os.sched_getaffinity(0) == before
    with pinned(()):  # nothing to pin: unchanged
        assert os.sched_getaffinity(0) == before
