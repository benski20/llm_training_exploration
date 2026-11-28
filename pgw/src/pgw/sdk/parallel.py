"""Opt-in parallel answers in the client library: outline, then every point in its own branch, decoded together
(``OpenAI.parallel_answer``; :mod:`pgw.engine.skeleton`, ``research/reviews/consumer-parallel-streams.md``).

Every step runs on this device's engine exactly as a chat request does (plaintext stays here, every linear is
masked and checked). The run takes the model for itself: it starts when no other request of the model is in
flight, and requests that arrive meanwhile wait for it (the branches are one lockstep run on the model's plaintext
worker thread). Mask reservations are taken through the runtime's normal admission and reservation path before the
run starts: one for the outline, one for its filler passes and one per branch slot, all of public sizes.

Use it for lists, how-tos and multi-part questions; the review measured it to hurt reasoning and code.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Sequence
from typing import Any

from pgw.core.errors import ConfigError
from pgw.engine.sampling import SamplingParams

__all__ = ["run_parallel"]


async def _reserve(rt: Any, rows: int, rid: str) -> Any:
    """A mask reservation of ``rows`` rows through the runtime's admission and reservation path (``None`` on an
    unmasked runtime). The admission slot is given back at once; the reservation is the orchestrator's."""
    if getattr(rt, "mode", "masked") != "masked":
        return None
    sess = (await rt.open_sessions([[0]], SamplingParams(max_tokens=max(1, rows - 1)), request_id=rid))[0]
    res = sess.reservation
    sess.handed_over = True  # the orchestrator closes (burns) it
    await sess.close()
    return res


async def run_parallel(h: Any, rt: Any, messages: Sequence[dict[str, Any]], *, width: int = 4, suffix_rows: int = 24,
                       outline_tokens: int = 64, branch_tokens: int = 128, pad_to_budget: bool = False,
                       rid: str = "parallel", wait_s: float = 600.0, prompts: dict[str, Any] | None = None
                       ) -> dict[str, Any]:
    """Run one outline-then-expand answer on ``rt`` (the model handle ``h`` is held exclusively). ``prompts``:
    ``skeleton_prompt`` / ``expand_prompt`` / ``fallback_prompt`` overrides of :class:`SkeletonOrchestrator`."""
    from pgw.engine.skeleton import SkeletonOrchestrator

    gen = rt.generator
    tok = rt.tokenizer
    if gen is None or tok is None:
        raise ConfigError("the model is not running")
    deadline = time.monotonic() + wait_s
    while h.active > 0 or getattr(h, "parallel", False):  # wait for the requests in flight to finish
        if time.monotonic() > deadline:
            raise TimeoutError("other requests of this model did not finish")
        await asyncio.sleep(0.02)
    h.parallel = True
    h.active += 1
    pool: list[Any] = []
    try:
        probe = SkeletonOrchestrator(gen, tok, width=width, suffix_rows=suffix_rows, outline_tokens=outline_tokens,
                                     branch_tokens=branch_tokens, **(prompts or {}))
        n_outline = len(tok.apply_chat_template(probe.outline_messages(messages)))
        sizes = [n_outline + outline_tokens, outline_tokens] + [suffix_rows + branch_tokens] * width
        for i, rows in enumerate(sizes):
            pool.append(await _reserve(rt, rows, f"{rid}-{i}"))
        masked = any(r is not None for r in pool)
        handed: list[Any] = []

        def take(rows: int) -> Any:
            for i, r in enumerate(pool):
                if r is not None and int(getattr(r, "slots", rows) or rows) >= rows:
                    handed.append(pool.pop(i))
                    return handed[-1]
            raise ConfigError(f"no reservation of {rows} rows left for the parallel answer")

        orch = SkeletonOrchestrator(gen, tok, width=width, suffix_rows=suffix_rows, outline_tokens=outline_tokens,
                                    branch_tokens=branch_tokens, pad_to_budget=pad_to_budget,
                                    sessions=take if masked else None, **(prompts or {}))
        ans = await gen.model.run_plain(orch.run, list(messages))
        return {"text": ans.text, "outline": ans.outline, "points": ans.points, "branches": ans.branches,
                "fallback": ans.fallback, "passes": ans.passes, "shape": ans.shape,
                "completion_tokens": ans.outline_tokens + sum(r.completion_tokens for r in ans.run.results)}
    finally:
        for r in pool:  # never handed to the orchestrator (no filler passes needed, an early failure)
            if r is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(gen._close_session, r)
        h.active -= 1
        h.parallel = False
