"""Request-aware mask production: while a request decodes, the background mask factory yields.

A plain-mask factory's products saturate the memory bandwidth that the decode's own loops need (live at 32B on a
32-vCPU client in the provider's zone: 6.75 tokens/s beside a producing factory, 7.52 with the factory idle; every
client phase of a token about 20 % faster). One stream takes one mask slot per token and the factory makes several
times that, so there is slack to choose *when* it works: in the gaps between requests at full rate, and during a
request only as much as the stock needs.

The decision is made here, in the client process that runs the decode (:class:`YieldController`, one per model),
every ``tick_s`` while a request is in flight, from

* the stock (slots in the store that no request holds yet),
* what the running answers may still take (their entitlement, from the gateway's
  :class:`pgw.gateway.masks.EntitlementLedger`) and how fast they take it (slots/s, speculation rows included),
* the reserve for the next request (the largest entitlement of a recent request), and
* the factory's speed (its last unhindered segment).

:func:`decide`:

``full``
    a request waits for masks, or the stock is below what the running answers take before a new segment can land
    (``lead_s``: one segment at full rate plus three seconds) plus a margin, or the answers take about as much as
    the factory can make at all. The factory is not held back at all.
``pause``
    the stock covers that and the reserve for the next request: the factory waits (between two weight chunks of
    the segment it is making, :mod:`pgw.factory.pacing`) until the request ends or the stock falls below that level.
``slow``
    in between (a long answer, several streams, speculation rows, a small stock): the factory runs on fewer
    threads, at a rate just above consumption (the thread count follows the measured production), so the stock
    stops falling without the factory running at full blast beside the decode.

**A streamed prompt pass** (``mask_prompt_stream``: a long prompt that takes its masks chunk by chunk because the
stock did not hold them). The masks of the prompt rows still to reserve (``ModelRuntime.prompt_stream_state``)
are needed whatever happens, so the factory is never paused for them, and a chunk that actually waits for masks
counts as a waiting request (the whole factory). What decides between the factory's cores and the pass's is which
of the two is ahead: while the stock is below the pass's **lead** (what the pass takes before a segment can land,
plus two chunks and the margin; unknown until the pass's own rate was seen for a few seconds) the factory is not
held back; once the stock is ahead by that much the factory **follows the pass** (``slow``: the threads that make
1.25 times what the pass and the answers take, then following the measured production), and the cores it leaves
are the pass's (its attention and its masking run on up to 16 threads). Live, 2026-12-03, 7B on 32 vCPUs: a pass
took 25 to 34 rows a second and the factory made 55 beside it on 12 threads until the stock was full, i.e. about
five threads more than the pass needed. ``PGW_MASK_YIELD_PROMPT_FOLLOW=0`` keeps the factory unheld for the whole
streamed pass, as before. By default the factory follows the pass only when it makes **plain** masks, whose
production the provider does not see; a factory whose masks the provider helps to make (``pks-v3``, ``mlwe``)
sends its requests at the rate it works, so there following is off unless ``PGW_MASK_YIELD_PROMPT_FOLLOW=1`` asks
for it (the provider would then see mask requests at the prompt pass's rate, which it sees anyway from the trips,
instead of the factory's full rate). Once the stock covers the rest of the prompt the policy above applies. The
prompt's chunk reservations are steps, not the answers' rate: they are left out of the answers' consumption
estimate (live,
2026-12-03: counted, they kept the factory at 11 to 12 threads for most of a 4,000-row prompt pass whose masks
were already in stock); the pass's rate is measured apart, over :data:`PROMPT_RATE_WINDOW_S`.

**The decoding regime of a factory with several processes.** While the machine is idle a plain factory runs one
process on every core it was given (:func:`pgw.sdk.sizing.plain_layout`); while a request decodes it keeps to the
cores that are not the decode's (the plan's ``decode_threads``: with single-thread processes, that many of them
go on and the others wait between two weight chunks). This cap is part of every mode above that lets the factory
run (``full`` and ``slow``), and it is the one thing that also applies when the policy below is off for lack of
the idle-state hold: it leaves most cores busy, so no core goes to sleep because of it. A request that *waits*
for masks lifts it: the whole factory then runs (a request that cannot start has no decode to protect). Under the
same-zone profile the factory is pinned beside the decode cores already and the cap takes nothing away.

The directive goes to the factory through its ``yield_dir`` (a file per client process, refreshed every tick, obeyed
for at most three seconds after its last refresh: a client that stops for any reason stops holding the factory
back). When the last request of this process ends the file is removed at once and the factory runs at full rate.
The policy only shapes the rate: admission, reservation and the checks of every mask are what they were, and a
stream that needs masks always gets the factory at full rate.

When it is on (``SDKOptions.mask_yield``, ``PGW_MASK_YIELD``): by default only while the CPUs' idle states are
held for this process (:func:`pgw.core.latency.idle_held`: the same-zone profile's hold, the ``pgw sdk hold-idle``
helper, or a machine without deep idle states), looked at again every few seconds. Live, Qwen2.5-14B, a
c7i.8xlarge client beside an L40S, 2026-12-01: with the hold, yielding gave 14.08 -> 14.62 tokens/s; without it,
13.37 -> 10.44: a paused factory leaves the machine quiet, its cores go to sleep, and every reply wakes one (10 to
20 ms more lane time per token). So without the hold nothing is written and the factory is never held back.
``PGW_MASK_YIELD=1`` forces it on; ``PGW_MASK_YIELD=0`` turns it off (no directory is given to the factory).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgw.factory.pacing import DIRECTIVE_TTL_S, clear_directive, read_stats, write_directive

__all__ = ["YieldController", "decide", "factory_full_rate", "slow_threads_for", "yield_line"]

log = logging.getLogger(__name__)

#: How often a controller looks at the stock and refreshes its directive while a request is in flight.
TICK_S = 0.5
#: Slots kept beyond the computed need before the factory is released to full rate.
MARGIN_SLOTS = 16
#: Production aimed at in ``slow`` mode, as a multiple of the measured consumption.
HEADROOM = 1.25
#: The reserve for the next request before any request was seen (a typical answer: 256 + 256 tokens + a chunk),
#: never more than half the stock target.
DEFAULT_RESERVE_SLOTS = 528
#: Time constant of the consumption estimate.
RATE_TAU_S = 4.0
#: A request's entitlement counts toward the reserve for this long after it was last seen.
RESERVE_MEMORY_S = 600.0
#: How often the automatic setting looks at the idle-state hold again.
HOLD_CHECK_S = 5.0
OFF_NO_HOLD = "CPU idle states are not held on this machine"
#: The rate of a streamed prompt pass is its chunk reservations over this window (they come in steps of a chunk
#: every few seconds); below :data:`PROMPT_RATE_MIN_S` of history the rate is unknown.
PROMPT_RATE_WINDOW_S = 40.0
PROMPT_RATE_MIN_S = 6.0
#: Chunks of a streamed prompt pass kept in stock beyond what it takes before a segment lands (its lead).
PROMPT_LEAD_CHUNKS = 2


def decide(*, active: int, waiting: int, stock: int, need: int, rate: float | None, lead_s: float, reserve: int,
           slow_threads: int, margin: int = MARGIN_SLOTS, full_rate: float = 0.0,
           headroom: float = HEADROOM, decode_threads: int | None = None,
           prompt_left: int = 0, prompt_lead: int = 0) -> tuple[str, int | None]:
    """``(mode, threads)`` for the factory: ``("idle", None)`` no request; ``("full", None)``, or ``("full", n)``
    with the decoding regime's cap; ``("pause", 0)``; ``("slow", n)`` (see the module docstring).

    Args:
        active: Requests in flight in this process.
        waiting: Requests waiting for masks.
        stock: Slots in the store no request holds.
        need: Slots the running answers (and requests not admitted yet) may still take.
        rate: Their consumption in slots/s (``None``: not measured yet; the whole ``need`` is then covered).
        lead_s: How long the factory needs to land a segment once released.
        reserve: Slots kept for the next request.
        slow_threads: The thread budget of ``slow`` mode.
        full_rate: The factory's speed in slots/s (``0``: unknown).
        decode_threads: The factory's thread budget while a request decodes (``None``: all of its threads): the
            cap of ``full`` and ``slow`` unless a request waits for masks.
        prompt_left: Prompt rows of running streamed prompt passes whose masks are not reserved yet
            (``mask_prompt_stream``). While the stock does not cover them the factory is never paused (these
            masks are needed whatever happens); a chunk that actually waits counts in ``waiting``.
        prompt_lead: The stock from which the factory follows such a pass instead of running unheld (``slow`` on
            ``slow_threads``, which the caller sizes for the pass's and the answers' rate); ``0``: the pass's rate
            is not known yet, or following is off: unheld while the stock does not cover the prompt.
    """
    cap = None if decode_threads is None else max(1, int(decode_threads))
    if active <= 0:
        return "idle", None
    if waiting > 0:
        return "full", None  # a request that cannot start: the whole factory, the decode cores included
    if prompt_left > 0 and stock < prompt_left + margin:
        # a running prompt pass will take more masks than the stock holds: never paused. Unheld while the pass
        # could catch up with the stock; once the stock is ahead by the pass's lead the factory follows the pass
        if prompt_lead <= 0 or stock < prompt_lead:
            return "full", cap
        slow = max(1, int(slow_threads))
        return "slow", slow if cap is None else min(slow, cap)
    if rate is not None and full_rate > 0 and headroom * rate >= full_rate:
        return "full", cap  # the answers take what the factory can make: it has no time to give away
    soon = need if rate is None else min(need, math.ceil(rate * lead_s) + margin)
    if stock < soon:
        return "full", cap
    if stock >= soon + reserve:
        return "pause", 0
    slow = max(1, int(slow_threads))
    return "slow", slow if cap is None else min(slow, cap)


def slow_threads_for(rate: float | None, full_rate: float, full_threads: int, headroom: float = HEADROOM) -> int:
    """The first thread budget of ``slow`` mode: the share of the factory's threads that makes ``headroom`` times
    the consumption (production taken as proportional to threads; the controller then follows the measured
    production). Half the threads when either rate is unknown."""
    t = max(1, int(full_threads))
    if not rate or full_rate <= 0:
        return max(1, t // 2)
    return max(1, min(t, math.ceil(t * headroom * rate / full_rate)))


def factory_full_rate(state_dir: Path) -> float:
    """The factory's speed in slots/s from its state files (the last unhindered segment of the single factory, or
    of every fleet worker under ``fleet/w*``, summed); ``0.0`` when nothing was made yet."""
    total = 0.0
    files = [state_dir / "factory-state.json"]
    with contextlib.suppress(OSError):
        files += sorted((state_dir / "fleet").glob("w*/factory-state.json"))
    for f in files:
        try:
            tput = json.loads(f.read_text(encoding="utf-8")).get("throughput")
            total += max((float(v) for v in tput.values() if isinstance(v, int | float)), default=0.0)
        except (OSError, ValueError, AttributeError, TypeError):
            continue
    return total


class YieldController:
    """The request-aware pacing of one model's factory, in the client process (see the module docstring).

    Args:
        h: The engine's model handle (``active``, ``mask_waiters``, ``runtime``, ``factory``).
        reserve_slots: The reserve for the next request (default: the largest entitlement of a recent request).
        tick_s: The period while a request is in flight.
        force: On whatever the machine; else on only while the CPUs' idle states are held (see the module docstring).
        idle_held: Returns the hold's status (default :func:`pgw.core.latency.idle_held`; tests).
    """

    def __init__(self, h: Any, *, reserve_slots: int | None = None, tick_s: float = TICK_S,
                 margin_slots: int = MARGIN_SLOTS, clock: Callable[[], float] = time.monotonic,
                 force: bool = False, idle_held: Callable[[], Any] | None = None):
        self.h = h
        self._clock = clock
        #: ``True``: on whatever the machine (``PGW_MASK_YIELD=1``); else automatic: on while the idle states are held
        self.force = bool(force)
        self._idle_held = idle_held
        self._on: tuple[bool, str] | None = None
        self._on_at = -1e18
        self.reserve_slots = reserve_slots
        self.tick_s = float(tick_s)
        self.margin = int(margin_slots)
        self.mode = "idle"
        self.threads: int | None = None
        #: consumption of the running answers, slots/s (kept between requests as the first guess for the next)
        self.rate: float | None = None
        self._reserved: dict[int, int] = {}
        self._t_prev = 0.0
        self._caps: deque[tuple[float, int]] = deque(maxlen=16)
        self._slow: int | None = None
        self._slow_at = 0.0
        self._made: tuple[float, float] | None = None  # (monotonic, slot-equivalents made) at the last look
        self._made_ok = False
        self._full_rate = (0.0, -1e18)
        self._wake: asyncio.Event | None = None
        self._held_at = -1e18
        self._p_taken = 0
        #: a streamed prompt pass's reservations ``(monotonic, slots reserved for prompt chunks so far)``
        self._p_hist: deque[tuple[float, int]] = deque()
        #: its rate in slots/s (``None``: no such pass, or not seen for long enough)
        self.prompt_rate: float | None = None
        #: the factory follows a streamed prompt pass whose stock is ahead: ``PGW_MASK_YIELD_PROMPT_FOLLOW`` ``1``
        #: yes, ``0`` no, unset (``None``): only a factory of plain masks (nothing the provider sees depends on it)
        raw = os.environ.get("PGW_MASK_YIELD_PROMPT_FOLLOW", "").strip().lower()
        self.prompt_follow: bool | None = (True if raw in ("1", "true", "on", "yes") else
                                           False if raw in ("0", "false", "off", "no") else None)
        #: counters of this process (the factory's own are read from its ``stats-*.json``)
        self.stock_low: int | None = None
        self.stock_low_at: float | None = None
        self.full_overrides = 0
        self.requests = 0
        self.last: dict[str, Any] = {}

    # ---- the engine's hooks (on its event loop) ------------------------------------------------------------------
    @property
    def directory(self) -> Path | None:
        """The factory's ``yield_dir`` (``None``: no factory, or pacing is off)."""
        fac = self.h.factory
        return getattr(fac.plan, "yield_dir", None) if fac is not None else None

    def active(self, refresh: bool = False) -> tuple[bool, str]:
        """``(whether the policy acts now, why)``: forced on, or (automatic) on while the CPUs' idle states are
        held for this process; the hold is looked at again every :data:`HOLD_CHECK_S`."""
        if self.force:
            return True, "forced on (PGW_MASK_YIELD=1)"
        now = self._clock()
        if self._on is None or refresh or now - self._on_at > HOLD_CHECK_S:
            try:
                if self._idle_held is not None:
                    st = self._idle_held()
                else:
                    from pgw.core.latency import idle_held

                    st = idle_held()
                ok = bool(st.ok)
                why = str(st.detail) if ok else OFF_NO_HOLD
            except Exception:  # pragma: no cover - in doubt the factory is not held back
                ok, why = False, OFF_NO_HOLD
            if self._on is not None and self._on[0] != ok:
                log.info("request-aware mask production: %s (%s)", "on" if ok else "off", why)
            self._on, self._on_at = (ok, why), now
        return self._on

    def enter(self) -> None:
        """A request entered the model: decide now (the loop wakes at once)."""
        self.requests += 1
        if self._wake is not None:
            self._wake.set()

    def kick(self) -> None:
        """Something changed (a request waits for masks): decide now."""
        if self._wake is not None:
            self._wake.set()

    def leave(self) -> None:
        """A request left the model; after the last one the factory runs at full rate at once."""
        if self.h.active <= 0:
            self._idle()

    def _idle(self) -> None:
        d = self.directory
        if d is not None and self.mode != "idle":
            clear_directive(d)
        self.mode, self.threads = "idle", None
        self._reserved = {}
        self._made, self._made_ok = None, False
        self._p_hist.clear()
        self.prompt_rate = None

    def close(self, directory: Path | None = None) -> None:
        """The client closes, or the model's factory was replaced: nothing of this process holds a factory back."""
        d = directory or self.directory
        if d is not None:
            clear_directive(d)
        self.mode, self.threads = "idle", None

    def held_recently(self, window_s: float) -> bool:
        """Whether the factory was paused or slowed by this controller within ``window_s`` (its production over
        that time says nothing about what it can make: the run-time scaler leaves it alone)."""
        return self._clock() - self._held_at <= window_s

    async def run(self) -> None:
        """The controller's task: asleep while no request is in flight, a :meth:`tick` every ``tick_s`` while one
        is (and at once when one enters)."""
        self._wake = asyncio.Event()
        h = self.h
        d0 = self.directory
        try:
            while h.factory is not None:
                if h.active <= 0:
                    self._idle()
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                self._wake.clear()
                try:
                    await self.tick()
                except asyncio.CancelledError:
                    raise
                except Exception:  # pacing must never disturb a request: the factory just runs at full rate
                    log.debug("mask yield tick failed", exc_info=True)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), timeout=self.tick_s)
        finally:
            self.close(d0)

    # ---- one decision --------------------------------------------------------------------------------------------
    def _reserve(self, now: float, target: int) -> int:
        if self.reserve_slots is not None:
            return max(0, int(self.reserve_slots))
        while self._caps and now - self._caps[0][0] > RESERVE_MEMORY_S:
            self._caps.popleft()
        seen = max((c for _, c in self._caps), default=0)
        return seen if seen > 0 else max(0, min(DEFAULT_RESERVE_SLOTS, target // 2))

    def _lead(self, now: float, plan: Any) -> tuple[float, float]:
        """``(lead_s, the factory's full rate)``: the rate is re-read every five seconds."""
        rate, at = self._full_rate
        if now - at > 5.0:
            rate = factory_full_rate(Path(plan.state_dir))
            self._full_rate = (rate, now)
        # one segment at full rate, two seconds, and two periods of this controller (what is taken before it looks
        # again and the factory has reacted)
        return (float(plan.segment_slots) / rate if rate > 0 else 10.0) + 2.0 + 2.0 * self.tick_s, rate

    async def tick(self) -> None:
        """Sample, decide (:func:`decide`), tell the factory."""
        h = self.h
        fac, rt = h.factory, h.runtime
        d = self.directory
        if fac is None or rt is None or d is None or h.active <= 0:
            return
        cap = self._decode_cap(fac.plan)
        if not self.active()[0]:  # the cores of a quiet machine would go to sleep: the factory is not paused
            self._reserved = {}
            if cap is None or h.mask_waiters or self._prompt_stream(rt)[0]:
                if self.mode != "off":
                    clear_directive(d)
                self.mode, self.threads = "off", None
                return
            # the decoding regime alone: the factory keeps to the cores that are not the decode's
            self.mode, self.threads = "decode", cap
            await asyncio.to_thread(write_directive, d, cap, ttl_s=max(DIRECTIVE_TTL_S, 4 * self.tick_s),
                                    mode="decode", active=int(h.active))
            if h.active <= 0:
                clear_directive(d)
                self._idle()
            return
        ledger = getattr(rt, "mask_ledger", None)
        if ledger is None or not getattr(rt, "started", True):
            return
        stock = int(await asyncio.to_thread(rt._available_slots))
        if h.active <= 0 or h.factory is not fac:  # the request ended while the stock was read
            return
        now = self._clock()
        plan = fac.plan
        sessions = ledger.sessions()
        # consumption: what the sessions seen at the last tick reserved since (a new session's prompt rows are a
        # step, not a rate)
        dt = now - self._t_prev
        took = sum(s - self._reserved[k] for k, s, _, _ in sessions if k in self._reserved)
        # a streamed prompt pass (mask_prompt_stream) reserves its prompt's masks chunk by chunk: steps like a
        # prompt's rows at admission, not the answers' rate
        p_wait, p_left, p_taken = self._prompt_stream(rt)
        took = max(0, took - max(0, p_taken - self._p_taken))
        self._p_taken = p_taken
        p_rate = self._prompt_rate(now, p_left + p_wait > 0, p_taken)
        if self._reserved and 0.05 < dt < 10.0:
            a = 1.0 - math.exp(-dt / RATE_TAU_S)
            inst = max(0.0, took / dt)
            self.rate = inst if self.rate is None else (1.0 - a) * self.rate + a * inst
        self._reserved = {k: s for k, s, _, _ in sessions}
        self._t_prev = now
        for _, _, _, scap in sessions:
            if not self._caps or self._caps[-1][1] != scap or now - self._caps[-1][0] > 30.0:
                self._caps.append((now, scap))
        target = int(plan.target_slots)
        reserve = min(self._reserve(now, target), target)
        # requests that hold no reservation yet (the prompt is being encoded, or they wait): their entitlement is
        # not known; the reserve stands in for it
        opening = max(0, int(h.active) - len(sessions))
        need = sum(o for _, _, o, _ in sessions) + opening * reserve
        lead_s, full_rate = self._lead(now, plan)
        full_threads = max(1, int(plan.workers) * int(plan.threads))
        # a streamed prompt pass whose stock is ahead: the factory makes what the pass and the answers take
        following = p_rate is not None and p_left > 0 and stock < p_left + self.margin
        demand = (self.rate or 0.0) + p_rate if following and p_rate is not None else self.rate
        p_lead = 0
        if following and p_rate is not None:
            chunk = int(getattr(getattr(rt, "model", None), "prefill_chunk_rows", 0) or 0) or 256
            p_lead = math.ceil((demand or 0.0) * lead_s) + PROMPT_LEAD_CHUNKS * chunk + self.margin
        if self._slow is None or self.mode != "slow" or following != self._slow_prompt:
            self._slow = slow_threads_for(demand, full_rate, full_threads)
            self._slow_at, self._made, self._made_ok = now, None, False
            self._slow_prompt = following
        mode, threads = decide(active=int(h.active), waiting=len(h.mask_waiters) + p_wait, stock=stock, need=need,
                               rate=self.rate, lead_s=lead_s, reserve=reserve, slow_threads=self._slow,
                               margin=self.margin, full_rate=full_rate, decode_threads=cap, prompt_left=p_left,
                               prompt_lead=p_lead)
        if mode == "slow":
            threads = self._follow(now, d, full_threads, demand)
            if cap is not None:
                threads = min(threads, cap)
        if mode == "full" and self.mode in ("pause", "slow"):
            self.full_overrides += 1
        if mode in ("pause", "slow"):
            self._held_at = now
        self.mode, self.threads = mode, threads
        if self.stock_low is None or stock < self.stock_low:
            self.stock_low, self.stock_low_at = stock, time.time()
        self.last = {"stock": stock, "need": need, "reserve": reserve, "lead_s": round(lead_s, 1),
                     "full_slots_per_s": round(full_rate, 2) or None,
                     "prompt_slots_per_s": None if p_rate is None else round(p_rate, 2),
                     "prompt_lead_slots": p_lead or None}
        await asyncio.to_thread(
            write_directive, d, threads, ttl_s=max(DIRECTIVE_TTL_S, 4 * self.tick_s), mode=mode,
            active=int(h.active), rate=None if self.rate is None else round(self.rate, 2), stock=stock, need=need)
        if h.active <= 0:  # the last request left while the file was written: nothing holds the factory back
            clear_directive(d)
            self._idle()

    _slow_prompt = False

    def _follows_prompt(self) -> bool:
        """Whether the factory follows a streamed prompt pass (see the module docstring)."""
        if self.prompt_follow is not None:
            return self.prompt_follow
        fac = self.h.factory
        return fac is not None and str(getattr(fac.plan, "scheme", "plain") or "plain") == "plain"

    def _prompt_rate(self, now: float, running: bool, taken: int) -> float | None:
        """The rate of the running streamed prompt pass(es) in slots/s: their chunk reservations over the last
        :data:`PROMPT_RATE_WINDOW_S` (``None`` without such a pass, with ``prompt_follow`` off, or before
        :data:`PROMPT_RATE_MIN_S` of it and one more chunk were seen)."""
        hist = self._p_hist
        if not running or not self._follows_prompt():
            hist.clear()
            self.prompt_rate = None
            return None
        if not hist or taken != hist[-1][1]:
            hist.append((now, taken))
        while len(hist) > 2 and now - hist[1][0] >= PROMPT_RATE_WINDOW_S:
            hist.popleft()
        t0, n0 = hist[0]
        if now - t0 < PROMPT_RATE_MIN_S or taken <= n0:
            self.prompt_rate = None
        else:
            self.prompt_rate = (taken - n0) / (now - t0)
        return self.prompt_rate

    @staticmethod
    def _prompt_stream(rt: Any) -> tuple[int, int, int]:
        """The runtime's ``prompt_stream_state()``: ``(prompt chunks waiting for masks now, prompt rows of running
        streamed prompt passes not reserved yet, slots reserved for prompt chunks so far)``; zeros without it."""
        fn = getattr(rt, "prompt_stream_state", None)
        if fn is None:
            return 0, 0, 0
        try:
            w, left, taken = fn()
            return int(w), int(left), int(taken)
        except Exception:  # pragma: no cover - pacing never disturbs a request
            return 0, 0, 0

    @staticmethod
    def _decode_cap(plan: Any) -> int | None:
        """The factory's thread budget while a request decodes (the plan's ``decode_threads``), or ``None`` when it
        takes nothing away (not set, or all of the factory's threads)."""
        try:
            cap = int(getattr(plan, "decode_threads", None) or 0)
            total = max(1, int(plan.workers) * int(plan.threads))
        except (TypeError, ValueError):
            return None
        return cap if 0 < cap < total else None

    def _follow(self, now: float, d: Path, full_threads: int, rate: float | None = None) -> int:
        """``slow`` mode's thread budget, following the factory's measured production: one thread more while it makes
        less than the consumption, one fewer while it makes over 1.5 times it (looked at every two seconds, only
        while the factory is producing)."""
        slow = int(self._slow or 1)
        if now - self._slow_at < 2.0:
            return slow
        made = float(read_stats(d).get("slots_total") or 0.0)
        prev, self._made = self._made, (now, made)
        self._slow_at = now
        if prev is None or made <= prev[1] or now - prev[0] <= 0:
            self._made_ok = False  # not producing (the stock is at its target, or a segment is being committed)
            return slow
        ok, self._made_ok = self._made_ok, True
        rate = self.rate if rate is None else rate
        if not ok or not rate:
            return slow  # the first window may have begun before production did
        p = (made - prev[1]) / (now - prev[0])
        if p < 1.05 * rate and slow < full_threads:
            slow += 1
        elif p > 1.5 * rate and slow > 1:
            slow -= 1
        self._slow = slow
        return slow

    # ---- status --------------------------------------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Public counters for ``status()`` (the model's ``mask_yield``): the mode now, what the factory's gates did
        (seconds paused and slowed, slot-equivalents made while a request ran) and the lowest stock seen while a
        request ran."""
        d = self.directory
        st = read_stats(d) if d is not None else {}
        on, why = self.active()
        fac = self.h.factory
        return {
            "enabled": on, "setting": "on" if self.force else "auto", "why": why,
            "mode": self.mode if on or self.mode in ("idle", "decode") else "off", "threads": self.threads,
            "decode_threads": self._decode_cap(fac.plan) if fac is not None else None,
            "paused_s": round(float(st.get("paused_s") or 0.0), 1),
            "slowed_s": round(float(st.get("slowed_s") or 0.0), 1), "pauses": int(st.get("pauses") or 0),
            "slots_during_requests": round(float(st.get("slots_during_requests") or 0.0), 1),
            "slots_slowed": round(float(st.get("slots_slowed") or 0.0), 1),
            "slots_made": round(float(st.get("slots_total") or 0.0), 1),
            "stock_low_slots": self.stock_low, "stock_low_at": self.stock_low_at,
            "consumption_slots_per_s": None if self.rate is None else round(self.rate, 2),
            "prompt_follow": self._follows_prompt(),
            "full_overrides": self.full_overrides, "requests": self.requests, **self.last,
        }


def yield_line(y: dict[str, Any] | None) -> str | None:
    """One line for the status view, e.g. ``"request-aware production: on (automatic: CPU idle states: held at 0
    while this process runs; now: pause); the factory was paused 41.2 s and slowed 3.0 s for requests and made 12
    slots while they ran; lowest stock during a request 388 slots"``, or why it is off; ``None`` without the
    counters."""
    if not isinstance(y, dict):
        return None
    why = str(y.get("why") or "")
    cap = y.get("decode_threads")
    kept = (f"; while a request decodes it keeps to {int(cap)} thread(s), away from the decode's cores"
            if isinstance(cap, int) and cap > 0 else "")
    if not y.get("enabled"):
        if y.get("setting") == "auto":
            return (f"request-aware production: off: {why or OFF_NO_HOLD} (the mask factory also produces while a "
                    "request decodes: pausing it would let the cores sleep between replies. 'sudo pgw sdk hold-idle "
                    f"--install' holds them; PGW_MASK_YIELD=1 forces it on){kept}")
        return ("request-aware production: off (PGW_MASK_YIELD=0): the mask factory also produces while a request "
                "decodes")
    how = "PGW_MASK_YIELD=1" if y.get("setting") == "on" else f"automatic: {why}" if why else "automatic"
    out = (f"request-aware production: on ({how}; now: {y.get('mode', '?')}); the factory was paused "
           f"{float(y.get('paused_s') or 0):.1f} s and slowed {float(y.get('slowed_s') or 0):.1f} s for requests and "
           f"made {float(y.get('slots_during_requests') or 0):.0f} slots while they ran")
    if y.get("stock_low_slots") is not None:
        out += f"; lowest stock during a request {int(y['stock_low_slots'])} slots"
    return out + kept
