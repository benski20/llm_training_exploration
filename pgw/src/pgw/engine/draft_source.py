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

__all__ = ["DraftSource", "SourceDrafter", "TreeDraftSource"]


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
