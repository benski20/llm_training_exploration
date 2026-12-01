"""The speculation engine: a layered drafter that grows a dynamic token tree under a fixed row budget.

Strict speculation verifies ``spec_rows`` (R) rows per pass whatever is accepted, so the only thing a drafter can
improve is how many of the R - 1 draft rows the target accepts. :class:`LayeredDrafter` merges every draft source
the client has into one ranked candidate set per tree node and spends the R - 1 rows where the estimated
acceptance is highest:

* **prompt / conversation lookup**: the longest suffix of the node's context (the request's tokens plus the node's
  path) that occurs earlier in the context, and the token that followed it (the latest occurrence of the longest
  match of 1 to ``lookup`` tokens);
* **the draft head** on the target's own last hidden state (:class:`~pgw.engine.generate.FeatureHeadDrafter`):
  its ``head_top`` most likely tokens with their softmax probabilities, autoregressively over its own predicted
  features below the root;
* **the local draft model**, when one is enabled (any chain :class:`~pgw.engine.generate.Drafter`: the builtin
  draft model or a :class:`~pgw.engine.draft_source.SourceDrafter` over llama.cpp): its greedy chain of R - 1
  tokens, offered along the chain's own path with the draft's softmax probability of each token, and at each
  chain position the draft's runner-up token as a sibling (the head and the lookup continue below it).

Each source's score is mapped to an estimated acceptance probability by a small public table
(:class:`Calibration`: per head-probability bin, per lookup match length, per draft-model probability bin;
measured by ``benchmarks/spec_engine_bench.py`` on public prompts). A token proposed by several sources at one
node gets ``1 - prod(1 - p_source)``; then, most likely first, each candidate keeps its estimate up to the
probability the ones before it left over (one token is accepted per node). Where the draft model reports its
probabilities, a token outside its two choices is first capped at what the model's two estimates leave over.

The tree is grown greedily, as in the published dynamic-tree methods (EAGLE-2, Sequoia, OPT-Tree): the frontier
candidate with the highest path probability (the product of the estimates along its path) becomes the next node,
then that node is evaluated by the head and the lookup and its candidates join the frontier. Path probabilities
only fall along a path, so this best-first order maximises the estimated number of accepted tokens for the R - 1
rows. The shape therefore follows the text: a chain where one continuation is likely (a quoted span, a copied
line of code), a wide first level where the next token is open.

Privacy. The shape is private, so nothing about it may show:

* the provider gets R rows per linear per pass, as for a chain: tree attention runs on the client
  (``SequenceInput.tree_parents``), rows are ordinary rows for every linear, a node the engine cannot fill is a
  filler row (masked like any other row);
* the client's work per pass is fixed by R alone: exactly R - 1 evaluations (one head row and one lookup update
  each; a missing node is evaluated on a filler token), exactly R - 1 draft-model steps, and tree attention in its
  shape-independent form (``SequenceInput.tree_uniform``). Dummy passes after the answer run the same code.

Exactness needs nothing from this module: drafts only decide which logits rows a pass already holds; every
emitted token is the target's own sample (``Generator._consume_fixed``).
"""

from __future__ import annotations

import heapq
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from pgw.core.errors import ConfigError
from pgw.engine.generate import DraftJob

log = logging.getLogger(__name__)

__all__ = ["DEFAULT_CALIBRATION", "Calibration", "LayeredDrafter", "LookupIndex", "expected_tokens", "grow_tree"]

#: Lookup searches the most recent tokens only (fixed work per pass), as the chain lookup does.
LOOKUP_WINDOW = 4096


@dataclass(frozen=True)
class Calibration:
    """Estimated acceptance probability of a candidate from its source's own score. Public constants.

    Attributes:
        head: Acceptance of a head candidate whose softmax probability falls in bin ``i`` of ``len(head)``
            equal bins over [0, 1].
        lookup: Acceptance of the lookup candidate after a match of ``n`` tokens (index ``n - 1``; longer
            matches use the last entry).
        model: Acceptance of the draft model's chain token whose softmax probability under the draft falls in
            bin ``i`` of ``len(model)`` equal bins over [0, 1].
        model_alt: The same for the draft model's runner-up token.
        model_flat: Acceptance of a chain token of a draft that reports no probabilities.
    """

    head: tuple[float, ...] = (0.04, 0.11, 0.22, 0.27, 0.41, 0.41, 0.46, 0.61, 0.71, 0.90)
    lookup: tuple[float, ...] = (0.20, 0.45, 0.70, 0.82, 0.86, 0.90, 0.94, 0.98)
    model: tuple[float, ...] = (0.15, 0.30, 0.32, 0.45, 0.49, 0.65, 0.73, 0.84, 0.92, 0.99)
    model_alt: tuple[float, ...] = (0.02, 0.14, 0.21, 0.40, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45)
    model_flat: float = 0.75

    def head_p(self, prob: float) -> float:
        n = len(self.head)
        return float(self.head[min(n - 1, max(0, int(prob * n)))])

    def lookup_p(self, n: int) -> float:
        return float(self.lookup[min(len(self.lookup), max(1, int(n))) - 1])

    def model_p(self, prob: float | None) -> float:
        if prob is None:
            return float(self.model_flat)
        n = len(self.model)
        return float(self.model[min(n - 1, max(0, int(prob * n)))])

    def model_alt_p(self, prob: float) -> float:
        n = len(self.model_alt)
        return float(self.model_alt[min(n - 1, max(0, int(prob * n)))])


#: Measured with ``benchmarks/spec_engine_bench.py --calibrate`` (``benchmarks/results/spec-engine-20261201/``):
#: the head and the lookup on Qwen2.5-0.5B-Instruct with its shipped head (the calibration prompts: open chat,
#: document extraction, code editing; lookup lengths 5 to 7 had under 30 samples and are interpolated; on the
#: saved chat answers of Qwen2.5-1.5B-Instruct long matches are right less often, 0.61 to 0.77 from 4 tokens up,
#: which the draft model's cap covers where one runs); the draft model (the 0.5B q8_0 draft on llama.cpp) on
#: those 1.5B answers (bins with under 30 samples smoothed).
DEFAULT_CALIBRATION = Calibration()


class LookupIndex:
    """Longest-suffix lookup over a context window, with a fixed amount of work per call.

    ``root(context)`` gives, for every window position ``e``, the length (capped at ``max_n``) of the longest
    common suffix of ``window[:e]`` and the whole context; ``child(m, tok)`` gives the same for the context
    extended by ``tok`` in one vector pass; ``best(m)`` is the candidate: the token after the latest occurrence
    of the longest match. Every call touches the whole window (no early exit).
    """

    def __init__(self, max_n: int = 8, min_n: int = 1, window: int = LOOKUP_WINDOW):
        if max_n < 1 or not 1 <= min_n <= max_n or window < 8:
            raise ConfigError("LookupIndex needs 1 <= min_n <= max_n and a window of at least 8 tokens")
        self.max_n, self.min_n, self.w = int(max_n), int(min_n), int(window)
        self._pos = np.arange(self.w, dtype=np.int64)

    def root(self, context: Sequence[int]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """``(window, match lengths)`` of ``context`` (the window is passed back to the other calls)."""
        w, n = self.w, self.max_n
        tail = np.asarray(list(context[-w:]), dtype=np.int64)
        arr = np.full(w, -1, dtype=np.int64)  # real tokens right-aligned; -1 never equals a token
        if tail.size:
            arr[w - tail.size:] = tail
        pad = np.concatenate([np.full(n, -2, dtype=np.int64), arr])
        run = np.ones(w, dtype=bool)
        m = np.zeros(w, dtype=np.int16)
        for j in range(n):  # every length, always
            t = arr[w - 1 - j]
            run &= (pad[n - 1 - j : n - 1 - j + w] == t) & bool(t >= 0)
            m += run
        return arr, m

    def child(self, arr: np.ndarray[Any, Any], m: np.ndarray[Any, Any], tok: int) -> np.ndarray[Any, Any]:
        out = np.zeros(self.w, dtype=np.int16)
        out[1:] = np.where(arr[:-1] == int(tok), np.minimum(m[:-1] + 1, self.max_n), 0)
        return out

    def best(self, arr: np.ndarray[Any, Any], m: np.ndarray[Any, Any]) -> tuple[int, int]:
        """``(match length, token)`` of the candidate, ``(0, -1)`` when no match of ``min_n`` tokens."""
        e = int(np.argmax(m.astype(np.int64) * (self.w + 1) + self._pos))
        n, tok = int(m[e]), int(arr[e])
        return (n, tok) if n >= self.min_n and tok >= 0 else (0, -1)


@dataclass
class _Grow:
    """One sequence's tree under construction."""

    job: DraftJob
    chain: list[int]
    toks: list[int]
    scores: list[tuple[float, int, float]] | None = None  # the chain's confidence per position
    par: list[int] = field(default_factory=lambda: [-1])
    prob: list[float] = field(default_factory=lambda: [1.0])
    cpos: list[int] = field(default_factory=lambda: [0])  # chain tokens on the node's path, -1 off the chain
    heap: list[tuple[float, int, int, int, int]] = field(default_factory=list)
    feat: dict[int, torch.Tensor] = field(default_factory=dict)  # node -> feature its head step reads
    after: dict[int, torch.Tensor] = field(default_factory=dict)  # node -> the head's predicted feature after it
    look: dict[int, Any] = field(default_factory=dict)
    arr: Any = None  # the lookup window
    base: dict[int, Any] = field(default_factory=dict)  # node -> sampler positioned at the node's child
    adv: dict[int, Any] = field(default_factory=dict)  # node -> that sampler after the child's draw
    seq: int = 0

    def path(self, node: int) -> list[int]:
        out: list[int] = []
        while node > 0:
            out.append(self.toks[node])
            node = self.par[node]
        return out[::-1]


def grow_tree(cands: Any, k: int) -> tuple[list[int], list[int], list[float]]:
    """Best-first growth of a tree of ``k`` draft nodes from ``cands(node, path) -> [(token, p)]`` (the
    estimated acceptance of each candidate child of ``node``, whose path from the root is ``path``). Returns
    ``(tokens, parents, path probabilities)`` per draft node, in the order of growth (node 0 is the root).
    The reference form of :class:`LayeredDrafter`'s loop, used by the replay benchmark and the tests."""
    toks, par, prob = [-1], [-1], [1.0]
    paths: list[list[int]] = [[]]
    heap: list[tuple[float, int, int, int]] = []
    seq = 0
    for i in range(k):
        if i < len(toks):
            for tok, p in cands(i, paths[i]):
                if p > 0:
                    heapq.heappush(heap, (-prob[i] * float(p), seq, i, int(tok)))
                    seq += 1
        if not heap:
            break
        negp, _, parent, tok = heapq.heappop(heap)
        toks.append(tok)
        par.append(parent)
        prob.append(-negp)
        paths.append(paths[parent] + [tok])
    return toks[1:], par[1:], prob[1:]


def expected_tokens(probs: Sequence[float]) -> float:
    """Estimated tokens of a pass: the root's token plus the path probability of every draft node."""
    return 1.0 + float(sum(probs))


def _merge(parts: Sequence[tuple[int, float]]) -> list[tuple[int, float]]:
    """Candidates of one node from all sources: ``1 - prod(1 - p)`` per token (sources that agree), then, most
    likely first, each keeps its estimate up to the probability the candidates before it left over. Exactly one
    token is accepted at a node, so a confident source's token keeps its estimate and a token another source
    proposes against it gets what remains, not its own unconditional estimate."""
    miss: dict[int, float] = {}
    for tok, p in parts:
        if tok >= 0 and p > 0:
            miss[tok] = miss.get(tok, 1.0) * (1.0 - min(float(p), 0.999))
    left = 1.0
    out: list[tuple[int, float]] = []
    for t, q in sorted(miss.items(), key=lambda kv: kv[1]):
        p = min(1.0 - q, left)
        if p <= 0.0:
            break
        out.append((t, p))
        left -= p
    return out


class LayeredDrafter:
    """:class:`pgw.engine.generate.Drafter` that drafts a dynamic token tree from every source (module docstring).

    Args:
        head: A :class:`~pgw.engine.generate.FeatureHeadDrafter` (its own lookup is not used) or ``None``.
        chain: A chain drafter for the local draft model (``BuiltinDrafter(model)``, a ``SourceDrafter``) or
            ``None``.
        lookup: Longest suffix the lookup matches (0: no lookup).
        lookup_min_n: Shortest match that proposes a token.
        head_top: Head candidates per node.
        calibration: The public score-to-acceptance tables.
        target_vocab: The target's vocabulary size (ids at or above it are never proposed).
    """

    dynamic_tree = True
    supports_tree = True

    def __init__(self, head: Any = None, chain: Any = None, *, lookup: int = 8, lookup_min_n: int = 1,
                 head_top: int = 4, calibration: Calibration | None = None, target_vocab: int | None = None):
        if head is None and chain is None and lookup <= 0:
            raise ConfigError("LayeredDrafter needs a draft head, a draft model or prompt lookup")
        if head is not None and not callable(getattr(head, "_step", None)):
            raise ConfigError("LayeredDrafter: head must be a FeatureHeadDrafter")
        if head_top < 1:
            raise ConfigError("LayeredDrafter: head_top must be at least 1")
        self.head = head
        self.chain = chain
        self.index = LookupIndex(int(lookup), int(lookup_min_n)) if lookup > 0 else None
        self.head_top = int(head_top)
        self.cal = calibration or DEFAULT_CALIBRATION
        tv = target_vocab if target_vocab is not None else getattr(head, "target_vocab", None)
        self.target_vocab = int(tv) if tv is not None else None
        self.uses_features = head is not None
        self.needs_prefill = bool(getattr(chain, "needs_prefill", False))
        #: ``calls`` propose calls, ``ms`` their wall time, ``steps`` evaluations, ``nodes`` draft nodes placed,
        #: ``expected`` the sum of their estimated path probabilities, ``from_*`` nodes by proposing source
        #: (a node proposed by several counts for each).
        self.stats: dict[str, float] = {"calls": 0.0, "ms": 0.0, "steps": 0.0, "nodes": 0.0, "expected": 0.0,
                                        "chain_ms": 0.0}
        #: Benchmarks only (``None`` in production): per evaluated node ``(job, path, [(source, token, score)])``
        #: with the sources' raw scores (head: softmax probability; lookup: match length; model: chain depth).
        self.trace: list[tuple[DraftJob, list[int], list[tuple[str, int, float]]]] | None = None
        self._scores: list[list[tuple[float, int, float]] | None] = []  # the last chains' confidence

    # ---- Drafter protocol ---------------------------------------------------------------------------------
    def open(self, prompt: Sequence[int], max_len: int) -> Any:
        return {"chain": self.chain.open(prompt, max_len) if self.chain is not None else None}

    def prefill(self, states: Sequence[Any], prompts: Sequence[Sequence[int]]) -> None:
        if self.chain is not None:
            self.chain.prefill([s["chain"] for s in states], prompts)

    def close(self, state: Any) -> None:
        if self.chain is not None and state.get("chain") is not None:
            cs, state["chain"] = state["chain"], None
            self.chain.close(cs)

    def propose(self, jobs: Sequence[DraftJob]) -> None:
        for j in jobs:
            j.out = [-1] * j.k
            j.parents = [0] * j.k
        live = [j for j in jobs if j.k > 0]
        if not live:
            return
        t0 = time.perf_counter()
        try:
            chains = self._chains(live)
            self.stats["chain_ms"] += (time.perf_counter() - t0) * 1e3
            self._grow(live, chains)
        except Exception:
            log.warning("speculation engine failed; filler rows for %d sequence(s) this pass", len(live),
                        exc_info=True)
            for j in live:
                j.out = [-1] * j.k
                j.parents = [0] * j.k
        finally:
            self.stats["calls"] += 1
            self.stats["ms"] += (time.perf_counter() - t0) * 1e3

    # ---- sources ------------------------------------------------------------------------------------------
    def _ok(self, tok: int) -> bool:
        return tok >= 0 and (self.target_vocab is None or tok < self.target_vocab)

    def _chains(self, live: Sequence[DraftJob]) -> list[list[int]]:
        """The draft model's chain per job: exactly ``k`` model steps each, whatever the text."""
        if self.chain is None:
            self._scores = [None for _ in live]
            return [[] for _ in live]
        subs = [DraftJob(j.state["chain"] if isinstance(j.state, dict) else None, j.context, j.k,
                         None if j.sampler is None else j.sampler.fork(), j.generated, scores=[]) for j in live]
        scored = getattr(self.chain, "propose_scored", None)
        if callable(scored):  # a draft source that reports its confidence
            for s in subs:
                s.scores = None
            scored(subs)
        else:
            self.chain.propose(subs)  # the builtin drafter fills ``scores`` when asked ([])
        out: list[list[int]] = []
        self._scores = []
        for s in subs:
            toks = [int(t) for t in s.out][: s.k]
            cut = next((i for i, t in enumerate(toks) if not self._ok(t)), len(toks))
            out.append(toks[:cut])
            self._scores.append(s.scores if s.scores is not None and len(s.scores) >= cut and cut else None)
        return out

    def _grow(self, live: Sequence[DraftJob], chains: Sequence[list[int]]) -> None:
        head = self.head
        k = max(j.k for j in live)
        hidden = int(head.w_out.shape[0]) if head is not None else 0
        grows: list[_Grow] = []
        for job, chain, sc in zip(live, chains, self._scores, strict=True):
            g = _Grow(job, chain, [int(job.context[-1])], sc)
            if head is not None:
                f = job.feature
                g.feat[0] = torch.zeros(hidden) if f is None else f.reshape(-1).to(torch.float32)
            g.base[0] = job.sampler
            if self.index is not None:
                g.arr, g.look[0] = self.index.root(job.context)
            grows.append(g)
        index = self.index
        for step in range(k):
            act = [g for g in grows if step < g.job.k]
            if not act:
                break
            real = [step < len(g.toks) for g in act]
            lv = None
            if head is not None:  # one head row per sequence: the node, or a filler evaluation
                fs = torch.stack([g.feat[step] if ok else g.feat[0] for g, ok in zip(act, real, strict=True)])
                tk = [g.toks[step] if ok else head._filler() for g, ok in zip(act, real, strict=True)]
                fp, lv = head._step(fs, tk)
            self.stats["steps"] += 1
            for r, (g, ok) in enumerate(zip(act, real, strict=True)):
                parts: list[tuple[int, float]] = []
                raw: list[tuple[str, int, float]] = []
                if index is not None:
                    if step:  # one vector pass per evaluation (a filler evaluation: the same pass, dropped)
                        m = index.child(g.arr, g.look[g.par[step]] if ok else g.look[0], g.toks[step] if ok else 0)
                        if ok:
                            g.look[step] = m
                    else:
                        m = g.look[0]
                    n, tok = index.best(g.arr, m)
                    if n and self._ok(tok):
                        parts.append((tok, self.cal.lookup_p(n)))
                        raw.append(("lookup", tok, float(n)))
                if lv is not None:
                    for tok, pr in self._head_cands(g, step if ok else 0, lv[r], real=ok):
                        parts.append((tok, self.cal.head_p(pr)))
                        raw.append(("head", tok, pr))
                    g.after[step] = fp[r]
                if not ok:
                    continue
                d = g.cpos[step]
                if 0 <= d < len(g.chain):
                    pm, alt, pa = g.scores[d] if g.scores is not None else (None, -1, 0.0)
                    if pm is not None:
                        # the draft model saw this position: a token outside its two choices can be accepted
                        # at most as often as the model leaves room for
                        rest = max(0.0, 1.0 - self.cal.model_p(pm) - self.cal.model_alt_p(pa))
                        parts = [(t, q if t in (g.chain[d], alt) else min(q, rest)) for t, q in parts]
                    parts.append((g.chain[d], self.cal.model_p(pm)))
                    raw.append(("model", g.chain[d], -1.0 if pm is None else pm))
                    if self._ok(alt) and alt != g.chain[d]:
                        parts.append((alt, self.cal.model_alt_p(pa)))
                        raw.append(("model_alt", alt, pa))
                if self.trace is not None:
                    self.trace.append((g.job, g.path(step), raw))
                for tok, p in _merge(parts):
                    on = d + 1 if 0 <= d < len(g.chain) and tok == g.chain[d] else -1
                    heapq.heappush(g.heap, (-g.prob[step] * p, g.seq, step, tok, on))
                    g.seq += 1
            for g in act:  # the best frontier candidate becomes node step + 1
                if not g.heap or len(g.toks) != step + 1:
                    continue
                negp, _, parent, tok, on = heapq.heappop(g.heap)
                g.toks.append(tok)
                g.par.append(parent)
                g.prob.append(-negp)
                g.cpos.append(on)
                if head is not None:
                    g.feat[step + 1] = g.after[parent]
                g.base[step + 1] = g.adv.get(parent)
        for g in grows:
            n = len(g.toks) - 1
            g.job.out = g.toks[1:] + [-1] * (g.job.k - n)
            g.job.parents = g.par[1:] + [0] * (g.job.k - n)
            self.stats["nodes"] += n
            self.stats["expected"] += sum(g.prob[1:])

    def _head_cands(self, g: _Grow, node: int, lv: torch.Tensor, *, real: bool) -> list[tuple[int, float]]:
        """The head's candidates after ``node``: its ``head_top`` most likely tokens with their softmax
        probabilities; for a sampled request the coupled draw (the request's own noise at that position) takes
        the head's first place. The same work for a filler evaluation (``real`` False: nothing is kept)."""
        head = self.head
        probs = torch.softmax(lv.to(torch.float32), dim=0)
        top = torch.topk(probs, min(self.head_top, int(probs.numel())))
        ids = head.vocab[top.indices].tolist()
        ps = top.values.tolist()
        base = g.base.get(node)
        pick = -1
        if g.job.sampler is not None and base is not None:
            fk = base.fork()
            pick = int(fk.propose(head._full(lv, copy=True), g.job.generated + g.path(node)))
            if real:
                g.adv[node] = fk
        if not real:
            return []
        out = [(int(t), float(p)) for t, p in zip(ids, ps, strict=True) if self._ok(int(t))]
        if pick >= 0 and self._ok(pick) and out:
            best = max(p for _, p in out)
            out = [(pick, best), *[(t, p) for t, p in out if t != pick][:self.head_top - 1]]
        return out
