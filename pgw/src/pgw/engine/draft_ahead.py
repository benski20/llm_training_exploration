"""The draft model of the speculation engine, run while the pass's round trips are in flight (opt-in).

A chain drafter (:class:`pgw.engine.generate.BuiltinDrafter` on a draft pack, a
:class:`pgw.engine.draft_source.SourceDrafter` on the llama.cpp GGUF) runs ``k = spec_rows - 1`` model steps
between two passes: on the critical path, 13 ms and more per step. Those steps need the pass's outcome (how many
drafts the target accepted and its own next token), so they cannot simply be moved earlier. What can run earlier is
a guess: while the pass is in flight, :class:`AheadDrafter` continues the draft model's own chain past the tokens
the pass is verifying: its next token ``g`` (the guess for the target's next token if the pass accepts the whole
chain) and the ``k`` tokens after it. When the tokens the pass yields are the start of that guessed chain (the
usual case: the whole chain accepted and the target's next token equal to ``g``), the next pass's chain is already
there; when they are not, the draft model proposes nothing for the next pass and the engine's other sources (the
draft head, the prompt lookup) fill its tree as they do without a draft model.

Why not draft again on a miss: the time between two passes would then depend on whether the draft model had
guessed the text, which the provider could see. Here the work between two passes is fixed (none by the draft
model; the wait for the background block, which always runs ``k + 1`` steps and normally ends long before the
pass does), so the provider sees the same rows, passes and gaps whatever the text; hit or miss only changes which
tokens fill the rows, which stays in this process. That is also why this is offered for the speculation engine only
(``speculation="engine"`` with ``engine_draft_model`` and ``engine_draft_ahead``): with ``"draft"`` / ``"tree"`` a
miss would leave the pass without drafts.

Answers are the target model's own, bit for bit, whatever is proposed. Guesses are greedy for sampled requests
too. The background block runs on the draft model's own threads next to the pass's round trips: a constant load,
the same every pass.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pgw.core.errors import ConfigError
from pgw.engine.generate import DraftJob

log = logging.getLogger(__name__)

__all__ = ["AheadDrafter"]

Score = tuple[float, int, float]
#: state, the pass's context, the chain proposed for it, that chain's confidence, k, the generated tokens
_Block = tuple["_AheadState", list[int], list[int], list[Score | None], int, list[int]]


@dataclass
class _AheadState:
    inner: Any
    #: The context of the pass the last block ran in (processed tokens and the pending token), or ``None`` (no
    #: block ran, or it failed).
    base: list[int] | None = None
    #: The draft model's greedy chain after ``base``: the chain proposed for that pass (if any), the guess for
    #: the target's next token, and the tokens after it.
    chain: list[int] = field(default_factory=list)
    #: Confidence per token of ``chain`` (``None`` where the inner drafter reported none).
    scores: list[Score | None] = field(default_factory=list)

    def continuation(self, ctx: list[int], k: int) -> tuple[list[int], list[Score] | None]:
        """The guessed chain's next ``k`` tokens when ``ctx`` is ``base`` plus a start of the chain, else none."""
        base = self.base
        if base is None or len(ctx) <= len(base) or ctx[: len(base)] != base:
            return [], None
        new = ctx[len(base):]
        if new != self.chain[: len(new)]:
            return [], None
        toks = self.chain[len(new): len(new) + k]
        sc = [x for x in self.scores[len(new): len(new) + len(toks)] if x is not None]
        return toks, (sc if toks and len(sc) == len(toks) else None)


class AheadDrafter:
    """A chain drafter whose model steps run while the pass is in flight (module docstring).

    Args:
        inner: The chain drafter (``BuiltinDrafter(model)`` or a ``SourceDrafter``): its ``propose`` /
            ``propose_scored`` must do the same work for every job (the drafter contract).
        target_vocab: The target's vocabulary size (a guessed chain ends at the first id at or above it).
        background: Run the block on a background thread (default); False runs it inline (tests).
    """

    uses_features = False
    supports_tree = False

    def __init__(self, inner: Any, *, target_vocab: int | None = None, background: bool = True) -> None:
        if not callable(getattr(inner, "propose", None)) or getattr(inner, "dynamic_tree", False):
            raise ConfigError("AheadDrafter needs a chain drafter (BuiltinDrafter on a draft model, SourceDrafter)")
        self.inner = inner
        self.target_vocab = int(target_vocab) if target_vocab is not None else None
        self.background = bool(background)
        self.needs_prefill = bool(getattr(inner, "needs_prefill", False))
        self._inflight: threading.Thread | None = None
        #: ``calls`` propose calls, ``hits`` / ``misses`` per job, ``wait_ms`` time those calls waited for a
        #: block, ``bg_calls`` / ``bg_ms`` blocks and their wall time.
        self.stats: dict[str, float] = {"calls": 0.0, "hits": 0.0, "misses": 0.0, "wait_ms": 0.0, "bg_calls": 0.0,
                                        "bg_ms": 0.0}

    # ---- helpers ---------------------------------------------------------------------------------------
    def _join(self) -> None:
        th = self._inflight
        if th is not None:
            t0 = time.perf_counter()
            th.join()
            self.stats["wait_ms"] += (time.perf_counter() - t0) * 1e3
            self._inflight = None

    def _ok(self, tok: int) -> bool:
        return tok >= 0 and (self.target_vocab is None or tok < self.target_vocab)

    # ---- Drafter protocol --------------------------------------------------------------------------------
    def open(self, prompt: Sequence[int], max_len: int) -> _AheadState:
        self._join()
        # room for the guessed tokens a block feeds past the context (the pass's chain, the guess, one more chain)
        return _AheadState(self.inner.open(prompt, max_len + 32))

    def prefill(self, states: Sequence[Any], prompts: Sequence[Sequence[int]]) -> None:
        self._join()
        for st in states:
            st.base = None
        self.inner.prefill([st.inner for st in states], prompts)

    def close(self, state: Any) -> None:
        self._join()
        state.base = None
        if state.inner is not None:
            inner, state.inner = state.inner, None
            self.inner.close(inner)

    def propose(self, jobs: Sequence[DraftJob]) -> None:
        """Per job: the chain guessed during the previous pass when the pass's tokens began that chain, else
        nothing. No model step here; then the block for the next pass starts."""
        self._join()  # the previous pass's block (always the same work)
        self.stats["calls"] += 1
        blocks: list[_Block] = []
        for job in jobs:
            st = job.state
            want_scores = job.scores is not None
            job.out = []
            if want_scores:
                job.scores = []
            if not isinstance(st, _AheadState) or st.inner is None or job.k <= 0:
                continue
            ctx = [int(t) for t in job.context]
            toks, sc = st.continuation(ctx, int(job.k))
            self.stats["hits" if toks else "misses"] += 1
            job.out = list(toks)
            if want_scores:
                job.scores = sc
            st.base = None
            known: list[Score | None] = list(sc) if sc is not None else [None] * len(toks)
            blocks.append((st, ctx, list(toks), known, int(job.k), [int(t) for t in job.generated]))
        if not blocks:
            return
        if self.background:
            th = threading.Thread(target=self._block, args=(blocks,), name="pgw-draft-ahead", daemon=True)
            self._inflight = th
            th.start()
        else:
            self._block(blocks)

    def propose_scored(self, jobs: Sequence[DraftJob]) -> None:
        """:meth:`propose` with the draft model's confidence per chain token (``DraftJob.scores``; ``None`` when
        the inner drafter reports none)."""
        for job in jobs:
            job.scores = []
        self.propose(jobs)

    # ---- the block: k + 1 steps per job, whatever the pass will accept ------------------------------------
    def _block(self, blocks: list[_Block]) -> None:
        t0 = time.perf_counter()
        try:
            subs = [DraftJob(st.inner, ctx + out, k + 1, None, generated + out, scores=[])
                    for st, ctx, out, _known, k, generated in blocks]
            scored = getattr(self.inner, "propose_scored", None)
            if callable(scored):
                scored(subs)
            else:
                self.inner.propose(subs)  # a builtin drafter fills ``scores`` when asked ([])
            rebase = getattr(self.inner, "rebase", None)
            for (st, ctx, out, known, k, _generated), sub in zip(blocks, subs, strict=True):
                if callable(rebase):  # the inner drafter was given guessed tokens as context: only the real
                    rebase(sub.state, len(ctx) - 1)  # processed prefix is known to stay
                toks = [int(t) for t in sub.out][: k + 1]
                cut = next((i for i, t in enumerate(toks) if not self._ok(t)), len(toks))
                toks = toks[:cut]
                sc = sub.scores
                more: list[Score | None] = [None] * len(toks)
                if sc is not None and len(sc) >= len(toks):
                    more = [(float(p), int(a), float(q)) for p, a, q in sc[: len(toks)]]
                st.base, st.chain, st.scores = ctx, out + toks, known + more
        except Exception:  # the next pass sees no guess (a miss); drafts stay proposals only
            log.warning("draft-ahead block failed; no draft-model chain for %d sequence(s) next pass", len(blocks),
                        exc_info=True)
            for st, *_ in blocks:
                st.base = None
        finally:
            self.stats["bg_calls"] += 1
            self.stats["bg_ms"] += (time.perf_counter() - t0) * 1e3
