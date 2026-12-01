"""A small, swappable draft interface for strict speculation: :class:`DraftSource` and :class:`SourceDrafter`.

Any proposer of tokens (the builtin pgw draft model, a llama.cpp model on a GGUF file, an n-gram table, a test
oracle) plugs into fixed-row speculation through this interface without touching acceptance or verification:

.. code-block:: python

    class DraftSource(Protocol):
        def propose(self, context_ids: Sequence[int], k: int) -> list[int]: ...
        def reset(self) -> None: ...

    # optional, for speculation="tree" / spec_tree:
        def propose_tree(self, context_ids: Sequence[int], nodes: Sequence[tuple[int, int]]) -> list[int]: ...

    gen = Generator(target, tokenizer, spec_rows=4, spec_strict=True, drafter=SourceDrafter(source))

Contract of a source:

* ``propose(context_ids, k)``: ``context_ids`` is every token the target has processed plus the pending token (the
  sequence continues after its last id); return up to ``k`` proposed next tokens, greedy (the draft's argmax).
  Between two calls the context's processed part only grows, except that the last call's rejected proposals are
  not in it: a source that keeps a KV cache reuses the longest common prefix with what it holds and drops the
  rest (that is the "advance"; there is no separate call, the context is the whole truth).
* ``propose_tree(context_ids, nodes)``: ``nodes`` is the public tree ``[(parent, rank), ...]`` of draft nodes
  ``1..R-1`` (node 0 is the pending token, ``context_ids[-1]``; rank 0 = the draft's top choice at the parent,
  rank r = its (r+1)-th choice). Return one token per draft node in node order (``-1`` for none); siblings
  should differ.
* ``reset()``: forget any cached context (called when the last open sequence closes).
* Privacy: the work of a call must not depend on the text: always run the same number of model steps for the same
  ``k`` / tree (no stop at an end-of-sequence token, no early exit on a confident or exhausted proposal). The
  adapter already calls the source for every sequence of every pass with rows > 1 (strict-mode dummy passes after
  the answer too) with the same ``k``; the provider sees ``spec_rows`` rows per pass and one pass per generated
  token whatever the source proposes.
* Exactness needs nothing from the source: proposals only decide how many tokens a pass yields, never which. Ids
  outside the target vocabulary, negative ids and extra ids are cut (the rest of the row is filler).

A source that raises at a pass gets filler rows for that pass (logged; the answer is unchanged). A source that cannot
run must fail where it is built (``from_file`` etc.), so a speculation mode never starts degraded.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pgw.engine.generate import DraftJob

log = logging.getLogger(__name__)

__all__ = ["DraftSource", "LlamaCppDraftSource", "SourceDrafter", "TreeDraftSource", "branch_shape"]


@runtime_checkable
class DraftSource(Protocol):
    """Chain proposals from a context (see the module docstring for the contract)."""

    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        """Up to ``k`` greedy next tokens after ``context_ids`` (fixed work for a given ``k``)."""
        ...

    def reset(self) -> None:
        """Forget any cached context."""
        ...


@runtime_checkable
class TreeDraftSource(DraftSource, Protocol):
    """A :class:`DraftSource` that also drafts public token trees (``speculation="tree"``)."""

    def propose_tree(self, context_ids: Sequence[int], nodes: Sequence[tuple[int, int]]) -> list[int]:
        """One token per draft node of ``nodes`` (``(parent, rank)``, node order; ``-1`` for none)."""
        ...


class SourceDrafter:
    """:class:`pgw.engine.generate.Drafter` over a :class:`DraftSource` (``Generator(drafter=SourceDrafter(src))``).

    One source serves every sequence (calls are serialized by the generator's draft lock); per-sequence state is
    only an open count, the source tracks its own cache from the contexts it is given. Tree speculation is
    available when the source has ``propose_tree`` (else ``Generator(spec_tree=...)`` refuses at construction).

    Args:
        source: The proposer.
        target_vocab: Ids at or above it are cut (the generator cuts them too; this keeps the stats honest).
    """

    needs_prefill = False
    uses_features = False

    def __init__(self, source: DraftSource, *, target_vocab: int | None = None) -> None:
        if not callable(getattr(source, "propose", None)):
            from pgw.core.errors import ConfigError

            raise ConfigError(f"draft source {type(source).__name__} has no propose(context_ids, k)")
        self.source = source
        self.target_vocab = int(target_vocab) if target_vocab is not None else None
        self.supports_tree = callable(getattr(source, "propose_tree", None))
        self._open = 0
        #: ``calls`` source calls, ``failed`` calls that raised, ``proposed`` ids kept.
        self.stats: dict[str, float] = {"calls": 0.0, "failed": 0.0, "proposed": 0.0}

    def open(self, prompt: Sequence[int], max_len: int) -> Any:
        self._open += 1
        return self._open

    def prefill(self, states: Sequence[Any], prompts: Sequence[Sequence[int]]) -> None:
        return None  # the source reads the context at its first propose call

    def propose(self, jobs: Sequence[DraftJob]) -> None:
        for job in jobs:  # the same call for every job (dummy passes too): no text-dependent skipping
            want = job.tree.size - 1 if job.tree is not None else int(job.k)
            self.stats["calls"] += 1
            try:
                if job.tree is not None:
                    nodes = list(zip(job.tree.parents[1:], job.tree.ranks[1:], strict=True))
                    raw = self.source.propose_tree(list(job.context), nodes)  # type: ignore[attr-defined]
                else:
                    raw = self.source.propose(list(job.context), want)
                out = self._clean(raw, want)
            except Exception:
                self.stats["failed"] += 1
                log.warning("draft source %s failed; filler rows this pass", type(self.source).__name__,
                            exc_info=True)
                out = [-1] * want if job.tree is not None else []
            job.out = out
            self.stats["proposed"] += sum(1 for t in out if t >= 0)

    def propose_scored(self, jobs: Sequence[DraftJob]) -> None:
        """Chains with the source's confidence (``DraftJob.scores``), for the speculation engine: the same calls
        as :meth:`propose` for a source without ``propose_scored`` (``scores`` then stays ``None``)."""
        fn = getattr(self.source, "propose_scored", None)
        if not callable(fn):
            self.propose(jobs)
            return
        for job in jobs:
            self.stats["calls"] += 1
            try:
                raw, scores = fn(list(job.context), int(job.k))
                out = self._clean(raw, int(job.k))
                job.scores = [(float(p), int(a), float(q)) for p, a, q in scores][: len(out)]
            except Exception:
                self.stats["failed"] += 1
                log.warning("draft source %s failed; filler rows this pass", type(self.source).__name__,
                            exc_info=True)
                out, job.scores = [], None
            job.out = out
            self.stats["proposed"] += sum(1 for t in out if t >= 0)

    def _clean(self, raw: Sequence[int], want: int) -> list[int]:
        out: list[int] = []
        tv = self.target_vocab
        for t in list(raw)[:want]:
            t = int(t)
            out.append(t if t >= 0 and (tv is None or t < tv) else -1)
        return out

    def close(self, state: Any) -> None:
        self._open = max(0, self._open - 1)
        if self._open == 0:
            reset = getattr(self.source, "reset", None)
            if callable(reset):
                reset()


def branch_shape(nodes: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """``(branch, depth)`` per draft node of a tree made of greedy branches from the pending token: every node is
    either a child of node 0 (rank r = branch r, depth 1, ranks 0..w-1 each once) or the rank-0 child of the newest
    node of its branch. :func:`pgw.sdk.draft_models.default_tree` trees and chains have this shape.

    Raises:
        ConfigError: another shape.
    """
    from pgw.core.errors import ConfigError

    where: list[tuple[int, int]] = []
    tip: dict[int, int] = {}  # branch -> its newest node
    for i, (par, rank) in enumerate(nodes, start=1):
        if par == 0:
            if rank != len(tip):
                raise ConfigError("this draft source drafts trees of greedy branches from the pending token only "
                                  "(children of node 0 with ranks 0, 1, ... then rank-0 chains)")
            where.append((rank, 1))
            tip[rank] = i
            continue
        b, d = where[par - 1]
        if rank != 0 or tip.get(b) != par:
            raise ConfigError("this draft source drafts trees of greedy branches from the pending token only "
                              "(children of node 0 with ranks 0, 1, ... then rank-0 chains)")
        where.append((b, d + 1))
        tip[b] = i
    return where


class LlamaCppDraftSource:
    """:class:`TreeDraftSource` over :class:`pgw.engine.draft_llamacpp.LlamaCppDrafter` (a GGUF draft on llama.cpp).

    Chains: ``LlamaCppDrafter.propose`` (exactly ``k`` decode steps). Trees: trees of greedy branches from the
    pending token (:func:`branch_shape`), drafted as ``propose_tree(context, width, max depth)`` (width x depth
    decode rows whatever the text) and mapped onto the node order. Context ids outside the draft vocabulary (a
    strict-mode dummy pass feeds a random filler of the target vocabulary) are replaced by id 0, so every pass
    runs the same decode steps instead of failing fast.
    """

    def __init__(self, drafter: Any) -> None:
        self.drafter = drafter
        self.n_vocab = int(drafter.n_vocab)
        self._shapes: dict[tuple[tuple[int, int], ...], tuple[int, int, list[tuple[int, int]]]] = {}

    @classmethod
    def from_file(cls, path: Any, *, n_threads: int = 4, n_ctx: int = 4096, expected_sha256: str | None = None,
                  tree_width: int = 2, vocab_limit: int | None = None) -> LlamaCppDraftSource:
        """Load the GGUF (SHA-256 pinned: ``expected_sha256``, else the known pin of its file name, else refused).

        Raises:
            ConfigError: llama-cpp-python missing, the file missing, unknown or not the pinned one.
        """
        from pathlib import Path

        from pgw.core.errors import ConfigError
        from pgw.engine.draft_llamacpp import KNOWN_GGUF_SHA256, LlamaCppDrafter

        pin = expected_sha256 or KNOWN_GGUF_SHA256.get(Path(path).name)
        if pin is None:
            raise ConfigError(f"draft GGUF {Path(path).name!r} has no pinned SHA-256 (known: "
                              + ", ".join(sorted(KNOWN_GGUF_SHA256)) + ")")
        return cls(LlamaCppDrafter.from_file(path, n_threads=n_threads, n_ctx=n_ctx, expected_sha256=pin,
                                             tree_width=tree_width, vocab_limit=vocab_limit))

    def _ids(self, context_ids: Sequence[int]) -> list[int]:
        n = self.n_vocab
        return [int(t) if 0 <= int(t) < n else 0 for t in context_ids]

    def propose(self, context_ids: Sequence[int], k: int) -> list[int]:
        return [int(t) for t in self.drafter.propose(self._ids(context_ids), int(k))]

    def propose_scored(self, context_ids: Sequence[int], k: int) -> tuple[list[int], list[tuple[float, int, float]]]:
        toks, scores = self.drafter.propose_scored(self._ids(context_ids), int(k))
        return [int(t) for t in toks], scores

    def propose_tree(self, context_ids: Sequence[int], nodes: Sequence[tuple[int, int]]) -> list[int]:
        key = tuple((int(p), int(r)) for p, r in nodes)
        if key not in self._shapes:
            where = branch_shape(key)
            self._shapes[key] = (1 + max(b for b, _ in where), max(d for _, d in where), where)
        width, depth, where = self._shapes[key]
        got = self.drafter.propose_tree(self._ids(context_ids), width, depth)
        # BFS order: depth 1 = branches 0..w-1, then one node per branch per level (width > 1); a chain otherwise
        tok = {(i % width, i // width + 1): int(t) for i, (_, t) in enumerate(got)}
        return [tok.get(bd, -1) for bd in where]

    def reset(self) -> None:
        self.drafter.reset()

    def close(self) -> None:
        self.drafter.close()
