"""Outline-then-expand answers (Skeleton-of-Thought, Ning et al. 2023) on parallel branches (client side, opt-in).

Research: ``research/reviews/consumer-parallel-streams.md`` (quality by task type: it helps lists, how-tos and
multi-part questions, and hurts reasoning and code; route only those). The flow, every step on the client's engine
(plaintext never leaves it; the provider sees masked rows only):

1. **Outline**: one ordinary request, the user's question wrapped in the skeleton instruction, greedy, at most
   ``outline_tokens`` tokens. Its KV cache is kept (:meth:`pgw.engine.branches.BranchDecoder.capture`).
   With ``pad_outline`` the outline phase always lasts ``outline_tokens`` passes (one filler row per missing
   pass), so its length is public.
2. **Expand**: the outline conversation plus one more user turn per point ("Expand point i: <point>"); all
   branches share the outline's KV prefix and differ only in that turn (the suffix), so the branches cost one
   first pass of ``suffix_rows`` rows each and then one row per token, ``width`` rows per pass whatever the
   outline said (:class:`pgw.engine.branches.BranchDecoder`).
3. **Assemble**: the points in order.

A question whose outline has fewer than two points runs as one branch that answers it in full ("fallback"), so the
provider-visible shape is the same either way. Each branch is exact with respect to the model (bit-identical to
that branch's prompt generated alone); the answer as a whole differs from a sequential answer (another prompting
strategy).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pgw.core.errors import ConfigError
from pgw.engine.branches import BranchDecoder, BranchRun, CapturedPrefix
from pgw.engine.generate import Generator
from pgw.engine.kv_cache import KVCache
from pgw.engine.model import SequenceInput
from pgw.engine.sampling import SamplingParams
from pgw.engine.tokenizer import ChatTokenizer

__all__ = ["SKELETON_PROMPT", "ParallelAnswer", "SkeletonOrchestrator", "parse_points"]

#: The instructions sit in a system message that every request shares (the client's KV prefix cache keeps its KV
#: rows, so they cost no prompt rows after the first request), and a branch's suffix is only the short expand turn:
#: S stays small (each first-pass row moves a full row's bytes; 7B fused2: 16.6 MB).
SKELETON_PROMPT = (
    "When the user asks a question, first reply with only the skeleton of the answer: a numbered list (1., 2., 3., "
    "...) of 3 to 8 very short points of 3-5 words each, without the full content. When the user then says 'Expand "
    "point N', write only point N in full, in 2-4 sentences, without the other points.")
EXPAND_PROMPT = "Expand point {i}: {p}"
FALLBACK_PROMPT = "Answer the question in full."
_SENTINEL = "\x00pgw-outline\x00"


def parse_points(outline: str, limit: int) -> list[str]:
    """Numbered points (``1. ...`` / ``2) ...``, markdown bold allowed) of an outline, at most ``limit``."""
    pts: list[str] = []
    for ln in outline.splitlines():
        m = re.match(r"^\s*(?:\*\*)?(\d+)[.)]\s*(.+?)\s*$", ln)
        if m:
            p = m.group(2).strip().strip("*").strip()
            if p:
                pts.append(p[:80])
    return pts[:limit]


@dataclass
class ParallelAnswer:
    text: str
    outline: str
    points: list[str]
    branches: list[str]
    fallback: bool
    run: BranchRun
    outline_tokens: int
    outline_passes: int
    passes: int = 0
    shape: dict[str, Any] = field(default_factory=dict)


class SkeletonOrchestrator:
    """Outline, then expand every point in a parallel branch (see the module docstring).

    Args:
        generator: The client's engine (no speculation).
        tokenizer: Its chat tokenizer.
        width: Branches per pass, public (K; at most this many points are expanded).
        suffix_rows: Rows of the first branch pass (S, public); the expand turn of a point must fit.
        outline_tokens: Budget of the outline (public with ``pad_outline``).
        branch_tokens: Budget of each point.
        sessions: ``sessions(rows) -> reservation`` for masked engines (one per slot and one for the outline);
            ``None``: the generator's ``session_factory`` (or none: plain engines).
        pad_outline: Fill the outline phase up to ``outline_tokens`` passes with filler rows.
        pad_to_budget: Run ``branch_tokens`` branch passes whatever the points' lengths.
        points: The outline parser (default :func:`parse_points`).
        skeleton_prompt, expand_prompt, fallback_prompt: The instructions (the system message, or a user-turn
            template with ``{q}``; the expand turn with ``{i}`` and ``{p}``; the turn of an outline without points).
    """

    def __init__(self, generator: Generator, tokenizer: ChatTokenizer, *, width: int = 4, suffix_rows: int = 24,
                 outline_tokens: int = 64, branch_tokens: int = 128,
                 sessions: Callable[[int], object] | None = None, pad_outline: bool = True,
                 pad_to_budget: bool = False, points: Callable[[str, int], list[str]] = parse_points,
                 temperature: float = 0.0, seed: int | None = None, skeleton_prompt: str = SKELETON_PROMPT,
                 expand_prompt: str = EXPAND_PROMPT, fallback_prompt: str = FALLBACK_PROMPT) -> None:
        if outline_tokens < 2 or branch_tokens < 1:
            raise ConfigError("outline_tokens >= 2 and branch_tokens >= 1")
        self.gen = generator
        self.tok = tokenizer
        self.dec = BranchDecoder(generator, width=width, suffix_rows=suffix_rows, pad_to_budget=pad_to_budget)
        self.width = int(width)
        self.suffix_rows = int(suffix_rows)
        self.outline_tokens = int(outline_tokens)
        self.branch_tokens = int(branch_tokens)
        self.sessions = sessions if sessions is not None else generator.session_factory
        self.pad_outline = bool(pad_outline)
        self.parse = points
        self.temperature = float(temperature)
        self.seed = seed
        self.prompts = (skeleton_prompt, expand_prompt, fallback_prompt)

    # ---- prompts ---------------------------------------------------------------------------------------------
    @staticmethod
    def _question(messages: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        msgs = [dict(m) for m in messages]
        if not msgs or msgs[-1].get("role") != "user" or not isinstance(msgs[-1].get("content"), str):
            raise ConfigError("the last message must be a user message with text content")
        return msgs[:-1], str(msgs[-1]["content"])

    def outline_messages(self, messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """The outline request: the skeleton instruction as (or appended to) the system message, then the
        conversation. A ``skeleton_prompt`` with ``{q}`` wraps the question in the user turn instead."""
        head, q = self._question(messages)
        inst = self.prompts[0]
        if "{q}" in inst:
            return [*head, {"role": "user", "content": inst.format(q=q)}]
        if head and head[0].get("role") == "system" and isinstance(head[0].get("content"), str):
            head[0] = {"role": "system", "content": f"{head[0]['content']}\n\n{inst}"}
            return [*head, {"role": "user", "content": q}]
        return [{"role": "system", "content": inst}, *head, {"role": "user", "content": q}]

    def _turn_ids(self, conv: list[dict[str, Any]], content: str, stop_text: str | None) -> list[int]:
        """Tokens of one more user turn (and the assistant header) after the outline answer, rendered by the
        model's chat template; the outline's own tokens are the ones generated (never re-tokenized)."""
        text = self.tok.render_chat([*conv, {"role": "assistant", "content": _SENTINEL},
                                     {"role": "user", "content": content}])
        if text.count(_SENTINEL) != 1:
            raise ConfigError("chat template does not render the assistant turn verbatim")
        tail = text.split(_SENTINEL, 1)[1]
        if stop_text:
            if not tail.startswith(stop_text):
                raise ConfigError("chat template ends the assistant turn with another token than the model's stop")
            tail = tail[len(stop_text):]
        return self.tok.encode(tail, add_special_tokens=False)

    # ---- phases ------------------------------------------------------------------------------------------------
    def _session(self, rows: int) -> object | None:
        return self.sessions(rows) if self.sessions is not None else None

    def _outline(self, ids: list[int]) -> tuple[CapturedPrefix, list[int], bool]:
        """Run the outline request; returns the prefix, every generated token (stop token included) and whether
        it ended on a stop token."""
        gen = self.gen
        sink_params = SamplingParams(max_tokens=self.outline_tokens, temperature=self.temperature, seed=self.seed)
        sess = self._session(len(ids) + self.outline_tokens)
        from pgw.engine.branches import _CaptureSink

        sink = _CaptureSink()
        toks: list[int] = []
        finish = None
        for ev in gen.stream(ids, sink_params, session=sess, own_session=sess is not None,
                             prefix_sink=sink):  # type: ignore[arg-type]
            toks.append(int(ev.token_id))
            finish = ev.finish_reason
        if sink.cache is None or sink.tokens is None:
            raise ConfigError(f"the outline request did not end cleanly ({finish})")
        stopped = bool(toks) and toks[-1] in set(gen._eos) | set(sink_params.stop_token_ids)
        return CapturedPrefix(sink.tokens, sink.cache), toks, stopped

    def _filler_passes(self, n: int, length: int) -> None:
        """``n`` one-row passes of a random token on a scratch cache of ``length`` positions (the outline's shape
        up to its budget; a fresh mask per row, outputs discarded)."""
        if n <= 0:
            return
        m = self.gen.model
        cache = KVCache(m.num_layers, m.num_kv_heads, m.head_dim, length + n + 1, m.dtype, m.device,
                        initial_len=length + n + 1)
        cache.advance(length)  # zero K/V: the attention work matches a real row's at this position
        sess = self._session(n)
        try:
            for _ in range(n):
                m.forward_batch([SequenceInput([self.gen._filler()], cache, sess)])
        finally:
            cache.clear()
            if sess is not None:
                self.gen._close_session(sess)

    def run(self, messages: Sequence[dict[str, Any]]) -> ParallelAnswer:
        conv = self.outline_messages(messages)
        ids = self.tok.apply_chat_template(conv)
        prefix, toks, stopped = self._outline(ids)
        try:
            if self.pad_outline:
                self._filler_passes(self.outline_tokens - len(toks), len(ids) + len(toks))
            stop_text = self.tok.decode([toks[-1]], skip_special_tokens=False) if stopped else None
            visible = toks[:-1] if stopped else toks
            outline = self.tok.decode(visible)
            pts = self.parse(outline, self.width)
            fallback = len(pts) < 2
            asks = ([self.prompts[2]] if fallback
                    else [self.prompts[1].format(i=i + 1, p=p) for i, p in enumerate(pts)])
            shared = ids + toks
            suffixes = [self._turn_ids(conv, a, stop_text) for a in asks]
            params = [SamplingParams(max_tokens=self.branch_tokens, temperature=self.temperature,
                                     seed=None if self.seed is None else self.seed + 1 + i) for i in range(len(asks))]
            sessions = None
            if self.sessions is not None:
                rows = self.dec.rows_needed(prefix, self.suffix_rows, self.branch_tokens)
                sessions = [self.sessions(rows) for _ in range(self.width)]
            run = self.dec.run(prefix, shared, suffixes, params, sessions=sessions)
        finally:
            prefix.wipe()
        branches = [r.text.strip() for r in run.results]
        if fallback:
            text = branches[0]
        else:
            text = "\n".join(f"{i + 1}. **{p}** {b}" for i, (p, b) in enumerate(zip(pts, branches, strict=True)))
        o_passes = self.outline_tokens if self.pad_outline else len(toks)
        return ParallelAnswer(text=text, outline=outline, points=pts, branches=branches, fallback=fallback, run=run,
                              outline_tokens=len(toks), outline_passes=o_passes,
                              passes=o_passes + run.passes,  # the prompt pass is the outline's first pass
                              shape={"width": self.width, "suffix_rows": self.suffix_rows,
                                     "outline_passes": o_passes, "branch_passes": run.passes})
