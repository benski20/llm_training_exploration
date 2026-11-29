"""Parallel answer branches of one request that share a KV prefix, decoded together at a fixed width (opt-in).

Research: ``research/reviews/consumer-parallel-streams.md``. Over a consumer link a pass costs about the same
round trips whatever its row count, so K independent token streams of one user decoded in one pass (an outline's
points expanded in parallel, K alternative replies, an agent's sub-tasks) produce up to K tokens per pass. This is
not speculation: every row is a real token of its own branch, nothing is drafted or rejected, and each branch's
tokens and log-probabilities are bit-identical to generating that branch's prompt alone from scratch.

The flow:

1. :meth:`BranchDecoder.capture` runs a normal request (the shared prompt, or the outline turn) and keeps its KV
   cache (a clean end only: ``stop`` / ``length`` with the session's checks joined, as conversation prefix reuse).
2. :meth:`BranchDecoder.run` forks that cache into ``width`` private copies (:meth:`KVCache.fork`) and decodes
   ``len(suffixes) <= width`` branches, branch ``i``'s prompt being ``shared + suffixes[i]``, in lockstep passes.

Fixed shape (no metadata leakage beyond one stream's): every pass carries exactly ``width`` sequences. The first
pass gives every sequence exactly ``suffix_rows`` rows (a branch's real suffix, then filler rows whose cache
positions are dropped again: causal attention, so the real rows never see them); every later pass one row per
sequence. A branch that has ended, and every slot without a branch, keeps sending one row per pass on its own
cache: a random filler token computed through the same masked code path with its own fresh mask (a filler row is
a real masked row whose output is discarded; the provider cannot tell it from a live row, and its result is
verified like every other row). Passes run until every branch has ended, so the provider learns the public
``width`` and ``suffix_rows`` and the longest branch's length (one stream's answer length), not how many points
the outline had, which branch ended when, or how long each suffix was. ``pad_to_budget=True`` also hides the
longest branch's length (every request then runs ``max_tokens`` passes).

Masks: each slot needs its own session (mask reservation) of :meth:`BranchDecoder.rows_needed` rows; one-time
masks are never shared between branches, even where two branches feed identical tokens.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pgw.core.errors import ConfigError
from pgw.engine.generate import FinishReason, GenerationResult, Generator, TokenEvent
from pgw.engine.kv_cache import KVCache
from pgw.engine.model import SequenceInput
from pgw.engine.prefix_cache import PrefixHit
from pgw.engine.sampling import SamplingParams

__all__ = ["BranchDecoder", "BranchRun", "CapturedPrefix"]

log = logging.getLogger(__name__)


@dataclass
class CapturedPrefix:
    """A finished request's KV cache: ``cache`` holds the KV rows of ``tokens`` (client memory only)."""

    tokens: list[int]
    cache: KVCache
    result: GenerationResult | None = None

    def wipe(self) -> None:
        self.cache.clear()
        self.tokens = []


class _CaptureSink:
    """A one-shot prefix sink (the engine's :class:`pgw.engine.prefix_cache.PrefixSink` protocol)."""

    def __init__(self) -> None:
        self.claimed = False
        self._settled = False
        self.tokens: list[int] | None = None
        self.cache: KVCache | None = None

    @property
    def settled(self) -> bool:
        return self._settled

    def finishing(self) -> None:
        pass

    def commit(self, tokens: Sequence[int], cache: KVCache) -> bool:
        if self._settled:
            cache.clear()
            return False
        self._settled = True
        self.tokens = [int(t) for t in tokens]
        self.cache = cache
        return True

    def discard(self, cache: KVCache | None = None) -> None:
        if cache is not None:
            cache.clear()
        self._settled = True


@dataclass
class BranchRun:
    """Result of :meth:`BranchDecoder.run`: one :class:`GenerationResult` per branch, in order, plus the
    provider-visible shape of the run (public: ``width``, ``suffix_rows`` and ``passes``)."""

    results: list[GenerationResult]
    width: int
    suffix_rows: int
    passes: int
    rows_per_pass: list[int] = field(default_factory=list)
    live_rows: int = 0
    filler_rows: int = 0


class BranchDecoder:
    """Fixed-width lockstep decoding of answer branches that share a KV prefix (see the module docstring).

    Args:
        generator: A :class:`Generator` without speculation (branches replace it; the two are not combined)
            whose engine reuses KV prefixes exactly (:meth:`Generator.prefix_reuse_supported`).
        width: Sequences per pass (K, public). ``None``: the number of branches of each run (leaks it).
        suffix_rows: Rows of the first branch pass per sequence (S, public); ``None``: the longest suffix of each
            run (leaks it).
        pad_to_budget: Run ``max_tokens`` passes whatever the branches do (hides the longest branch's length).
    """

    def __init__(self, generator: Generator, *, width: int | None = None, suffix_rows: int | None = None,
                 pad_to_budget: bool = False) -> None:
        if generator.spec_tokens or generator.spec_rows is not None or generator.draft is not None or (
                getattr(generator, "_drafter", None) is not None):
            raise ConfigError("parallel branches run without speculation (the generator has a drafter)")
        if width is not None and not 1 <= int(width) <= 64:
            raise ConfigError("branch width must be in [1, 64]")
        if suffix_rows is not None and int(suffix_rows) < 1:
            raise ConfigError("suffix_rows must be positive")
        self.gen = generator
        self.width = None if width is None else int(width)
        self.suffix_rows = None if suffix_rows is None else int(suffix_rows)
        self.pad_to_budget = bool(pad_to_budget)

    # ---- the shared prefix -----------------------------------------------------------------------------
    def capture(self, prompt_ids: Sequence[int], params: SamplingParams, *, session: object | None = None,
                own_session: bool = True) -> CapturedPrefix:
        """Run one ordinary request and keep its KV cache for the branches (the prompt plus every generated
        token but the last, which was never fed). Raises when the request did not end cleanly."""
        ok, why = self.gen.prefix_reuse_supported()
        if not ok:
            raise ConfigError(f"parallel branches need exact KV prefix reuse: {why}")
        sink = _CaptureSink()
        res = self.gen.generate(prompt_ids, params, session=session, own_session=own_session and session is not None,
                                prefix_sink=sink)  # type: ignore[arg-type]
        if sink.cache is None or sink.tokens is None:
            raise ConfigError(f"the shared prefix request did not end cleanly ({res.finish_reason})")
        return CapturedPrefix(sink.tokens, sink.cache, res)

    def rows_needed(self, prefix: CapturedPrefix, suffix_rows: int, max_tokens: int) -> int:
        """Mask rows of one slot's session: the first pass's ``suffix_rows`` rows (of which the tokens of the
        shared prompt the prefix cache does not hold are part) plus one per later pass."""
        del prefix
        return int(suffix_rows) + int(max_tokens)

    def plan(self, prefix: CapturedPrefix, shared_ids: Sequence[int], suffixes: Sequence[Sequence[int]]
             ) -> tuple[int, int]:
        """``(width, suffix_rows)`` of a run (validates the suffixes)."""
        n = len(suffixes)
        if n < 1:
            raise ConfigError("at least one branch")
        width = self.width if self.width is not None else n
        if n > width:
            raise ConfigError(f"{n} branches exceed the fixed width {width}")
        shared = [int(t) for t in shared_ids]
        if shared[: len(prefix.tokens)] != prefix.tokens[: len(shared)] or len(shared) < len(prefix.tokens):
            raise ConfigError("the shared prompt must start with the captured prefix's tokens")
        rest = len(shared) - prefix.cache.length
        if any(len(s) == 0 for s in suffixes) and rest == 0:
            raise ConfigError("every branch needs at least one new token")
        longest = rest + max(len(s) for s in suffixes)
        s_rows = self.suffix_rows if self.suffix_rows is not None else longest
        if longest > s_rows:
            raise ConfigError(f"a branch's first pass needs {longest} rows, more than suffix_rows={s_rows}")
        return width, s_rows

    # ---- the branches ----------------------------------------------------------------------------------
    def run(self, prefix: CapturedPrefix, shared_ids: Sequence[int], suffixes: Sequence[Sequence[int]],
            params: SamplingParams | Sequence[SamplingParams], *, sessions: Sequence[object | None] | None = None,
            wipe_prefix: bool = True, on_events: Callable[[int, list[TokenEvent]], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> BranchRun:
        """Decode branch ``i`` = ``shared_ids + suffixes[i]`` for every ``i`` in fixed-width lockstep passes.

        ``sessions``: one mask session per slot (``width`` of them, each of :meth:`rows_needed` rows; the run owns
        and closes them), or ``None`` (plain / float backends, or a ``session_factory`` on the generator).
        ``params`` may differ per branch (seeds, budgets); passes run until the last branch ends.
        ``on_events(i, events)``: called after every pass with branch ``i``'s new token events (streaming; on the
        calling thread). ``should_stop()``: checked before every pass; when true, the live branches end as
        cancelled (their unused masks are burned with the sessions) and the run returns.
        """
        gen = self.gen
        width, s_rows = self.plan(prefix, shared_ids, suffixes)
        n = len(suffixes)
        plist = list(params) if isinstance(params, Sequence) else [params] * n
        if len(plist) != n:
            raise ConfigError("one SamplingParams per branch")
        budget = max(p.max_tokens for p in plist)
        slist: list[object | None] = list(sessions) if sessions is not None else [None] * width
        if len(slist) != width:
            raise ConfigError(f"one session per slot ({width})")
        if sessions is None and gen.session_factory is not None:
            slist = [gen.session_factory(s_rows + budget) for _ in range(width)]
        base = prefix.cache.length
        ctx = gen.model.arch.max_position_embeddings
        cap = base + s_rows + budget + 1
        if cap > ctx:
            raise ConfigError(f"branches need {cap} positions, the context holds {ctx}")
        shared = [int(t) for t in shared_ids]
        states: list[Any] = []
        ghosts: list[tuple[KVCache, object | None]] = []
        try:
            for i in range(width):
                fork = prefix.cache.fork(cap)
                if i < n:
                    st = gen._new_state(shared + [int(t) for t in suffixes[i]], plist[i], slist[i], True,
                                        PrefixHit(fork, base) if base > 0 else None)
                    if base == 0:
                        fork.clear()
                    # a finished branch keeps feeding filler rows on its own cache: room for every pass
                    st.cache.max_len = max(st.cache.max_len, cap)
                    states.append(st)
                else:
                    ghosts.append((fork, slist[i]))
            slist = []
            out = self._lockstep(states, ghosts, s_rows, budget, width, on_events, should_stop)
        finally:
            for st in states:
                if st.finish is None:
                    st.finish = FinishReason.ERROR
                gen._release(st)
            for cache, sess in ghosts:
                cache.clear()
                if sess is not None:
                    gen._close_session(sess)
            for sess in slist:  # never handed to a state (validation failed early)
                if sess is not None:
                    gen._close_session(sess)
            if wipe_prefix:
                prefix.wipe()
        return out

    def _filler(self) -> int:
        return int(self.gen._filler())  # a uniformly random token id, never emitted

    def _lockstep(self, states: list[Any], ghosts: list[tuple[KVCache, object | None]], s_rows: int,
                  budget: int, width: int, on_events: Callable[[int, list[TokenEvent]], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> BranchRun:
        gen = self.gen
        run = BranchRun([], width, s_rows, 0)
        first = True
        while True:
            if should_stop is not None and should_stop():
                for st in states:
                    if not st.done:
                        st.cancelled = True
                        st.finish = FinishReason.CANCELLED
                break
            live = [st for st in states if not st.done]
            if not live and not (self.pad_to_budget and run.passes < budget):
                break
            if not first and run.passes >= budget + 1:  # pragma: no cover - every branch ends within its budget
                break
            inputs: list[SequenceInput] = []
            real: list[int] = []
            for st in states:
                if not st.done:
                    ids = list(st.pending)
                    real.append(len(ids))
                else:
                    ids = []
                    real.append(0)
                rows = s_rows if first else 1
                if len(ids) > rows:  # pragma: no cover - plan() and the one-token decode step guarantee it
                    raise ConfigError("branch rows exceed the pass shape")
                ids = ids + [self._filler() for _ in range(rows - len(ids))]
                inputs.append(SequenceInput(ids, st.cache, st.session, last_logits=rows if first else 0))
            for cache, sess in ghosts:
                rows = s_rows if first else 1
                inputs.append(SequenceInput([self._filler() for _ in range(rows)], cache, sess))
            starts = [st.cache.length for st in states]
            logits = gen.model.forward_batch(inputs)
            run.passes += 1
            run.rows_per_pass.append(sum(len(x.input_ids) for x in inputs))
            for i, st in enumerate(states):
                k = real[i]
                run.live_rows += k
                run.filler_rows += len(inputs[i].input_ids) - k
                if k == 0:
                    continue
                if first and len(inputs[i].input_ids) > k:
                    st.cache.set_length(starts[i] + k)  # drop the filler rows' positions (never attended)
                lg = logits[i][k - 1] if first else logits[i]
                evs = gen._consume_step(st, lg)
                if on_events is not None and evs:
                    on_events(i, evs)
            run.filler_rows += sum(len(x.input_ids) for x in inputs[len(states):])
            first = False
        run.results = [gen._result(st) for st in states]
        return run
