"""``n`` alternative answers to one prompt in one fixed-width lockstep run: ``chat.completions.create(..., n=K)``.

Research: ``research/reviews/consumer-parallel-streams.md``. Over a consumer link a decode pass costs about the same
round trips whatever its row count, so K independent samples of the same prompt decoded together produce K tokens
per pass: 1.8-4.3x faster than K sequential answers on symmetric gigabit fibre (less, down to no gain, on cable and
100 Mbit/s links, where the bytes of K rows dominate). Unlike outline-then-expand (:mod:`pgw.sdk.parallel`,
experimental) there is no quality question: every choice is an ordinary answer of the model.

How it runs (on this device's engine, exactly as a chat request: plaintext stays here, every linear is masked and
every result checked; :class:`pgw.engine.branches.BranchDecoder`):

1. **Shared prompt**: one ordinary pass over the prompt but its last token (greedy, one token, discarded) whose KV
   cache is kept (:meth:`BranchDecoder.capture`).
2. **K branches**: the cache is forked K times; every branch feeds the prompt's last token and then its own tokens,
   K rows per pass, in lockstep. Choice ``i`` samples with seed ``seed + i`` (``seed`` given) or its own random seed.
   A finished choice keeps sending one filler row per pass (a random token through the same masked path with a fresh
   one-time mask, checked like a live row) until the last choice ends, so every pass carries exactly K rows.

What the provider sees: the prompt length (as for any request), K, and the number of passes, which is the longest
choice's length (the same kind of information as one answer's length); with ``pad_to_budget`` every run lasts
``max_tokens`` passes and the longest length is hidden too. Not which choice ended when, nor how long each was.

Exactness: each choice's tokens and log-probabilities are bit-identical to a single request with that choice's seed
(the shared prefix is reused exactly, as conversation prefix reuse: :meth:`Generator.prefix_reuse_supported`). An
engine without exact prefix reuse (the fused schedule, torch float kernels) refuses ``n > 1``; so does speculation.

Scheduling (:mod:`pgw.sdk.gate`): the run's passes are its own (fixed width, filler rows), not the batching loop's,
so it takes the model *exclusive* through the model's FIFO gate: it waits its turn behind the requests that arrived
before it (bounded by the request's timeout, cancellable), requests that arrive while it waits or runs queue behind
it, and its K + 1 sequences are then admitted and their masks reserved through the runtime's normal admission and
reservation path (with the usual back-pressure while the mask stock refills). Interleaving its passes with other
requests' would mix their rows into its fixed-shape passes (the provider could tell the groups apart by their
timing); one exclusive slot per run keeps the shape clean and the batching loop unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import threading
from collections.abc import AsyncIterator, Sequence
from typing import Any

from pgw.engine.sampling import SamplingParams

__all__ = ["MAX_N", "choice_params", "choice_seeds", "decode_alternatives", "sizing_prompts"]

#: The most alternatives one request may ask for (the research measured K up to 8).
MAX_N = 8

_SEED_SPAN = 1 << 64


def choice_seeds(seed: int | None, n: int) -> list[int]:
    """Choice ``i``'s seed: ``seed + i`` (wrapped into the 64-bit range), or a fresh random seed each."""
    if seed is None:
        return [secrets.randbits(63) for _ in range(n)]
    out = []
    for i in range(n):
        s = int(seed) + i
        out.append(s - _SEED_SPAN if s >= _SEED_SPAN else s)
    return out


def choice_params(params: SamplingParams, n: int) -> list[SamplingParams]:
    """One :class:`SamplingParams` per choice (only the seed differs)."""
    return [params.model_copy(update={"seed": s}) for s in choice_seeds(params.seed, n)]


def sizing_prompts(prompt_len: int, n: int, max_tokens: int) -> tuple[list[list[int]], SamplingParams]:
    """Placeholder prompts and parameters whose reservations, through the runtime's normal admission path, have
    exactly the rows of the run: the shared-prompt pass (``prompt_len - 1`` rows plus its one discarded token) and K
    branch slots of ``1 + max_tokens`` rows each. Public sizes only; the placeholders never leave this process."""
    one = SamplingParams(max_tokens=1)
    return [[0] * (prompt_len - 1)] + [[0] * max_tokens for _ in range(n)], one


async def decode_alternatives(rt: Any, ids: Sequence[int], plist: Sequence[SamplingParams],
                              reservations: Sequence[Any], *, pad_to_budget: bool = False,
                              shape: dict[str, Any] | None = None) -> AsyncIterator[tuple[int, Any]]:
    """Decode ``len(plist)`` choices of ``ids``; yields ``(choice index, TokenEvent)`` as each pass ends.

    ``reservations``: the shared pass's then one per choice (``None`` each on an unmasked runtime); this function
    owns them all from the call on and closes (burns) every one, whatever happens. The caller holds the model
    exclusive. Closing the iterator stops the run after the pass in flight. ``shape`` receives the run's public
    shape (``width``, ``passes``, ``rows_per_pass``, ``filler_rows``).
    """
    from pgw.core.errors import ConfigError
    from pgw.engine.branches import BranchDecoder

    gen = rt.generator
    pending: list[Any] = list(reservations)
    k = len(plist)
    if gen is None or len(pending) != k + 1:
        for r in pending:
            if r is not None:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(r.close)
        raise ConfigError("the model is not running" if gen is None else "one reservation per choice plus one")
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[tuple[int, Any] | None] = asyncio.Queue()
    stop = threading.Event()
    budget = max(p.max_tokens for p in plist)

    def emit(i: int, evs: list[Any]) -> None:
        for ev in evs:
            loop.call_soon_threadsafe(q.put_nowait, (i, ev))

    def work() -> None:
        try:
            dec = BranchDecoder(gen, width=k, suffix_rows=1, pad_to_budget=pad_to_budget)
            r0 = pending.pop(0)
            # the generator owns r0 from here on (closed when the pass ends, also on a validation error)
            pre = dec.capture(list(ids[:-1]), SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True),
                              session=r0)
            slots, pending[:] = list(pending), []
            run = dec.run(pre, list(ids), [[] for _ in range(k)], list(plist), sessions=slots,
                          on_events=emit, should_stop=stop.is_set)
            if shape is not None:
                shape.update({"width": run.width, "passes": run.passes, "rows_per_pass": list(run.rows_per_pass),
                              "live_rows": run.live_rows, "filler_rows": run.filler_rows, "budget": budget})
        finally:
            for r in pending:  # never handed to the engine (an early failure)
                if r is not None:
                    with contextlib.suppress(Exception):
                        gen._close_session(r)
            pending.clear()

    task = asyncio.ensure_future(gen.model.run_plain(work))
    task.add_done_callback(lambda _t: q.put_nowait(None))
    try:
        while True:
            item = await q.get()
            if item is None:
                break
            yield item
        await task  # raises the run's error (IntegrityError of a failed check, ...)
    finally:
        stop.set()
        if not task.done():
            with contextlib.suppress(BaseException):
                await asyncio.shield(task)  # the pass in flight finishes; then every session is closed
        elif not task.cancelled():
            task.exception()  # retrieved (raised above when the iterator ran to the end)
