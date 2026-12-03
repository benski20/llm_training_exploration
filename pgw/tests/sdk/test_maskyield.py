"""Request-aware mask production (:mod:`pgw.sdk.maskyield`): the policy, the controller against a simulated
factory and simulated streams (a stream never stalls because the factory was held back; several streams, speculation
rows and answers that outlast the stock), the options and the status lines; then an end-to-end soak with the tiny
test model where a long answer outlasts the stock and the factory has to produce during the request."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pgw.factory.pacing import read_directive, write_directive
from pgw.sdk.maskyield import YieldController, decide, factory_full_rate, slow_threads_for, yield_line
from tests.sdk.conftest import MODEL, Provider

pytestmark = pytest.mark.timeout(900)


# ---- the policy ------------------------------------------------------------------------------------------------
def test_decide() -> None:
    kw: dict[str, Any] = {"lead_s": 9.0, "reserve": 300, "slow_threads": 5, "margin": 16}
    assert decide(active=0, waiting=0, stock=0, need=0, rate=None, **kw) == ("idle", None)
    # a request waits for masks: never held back, whatever the stock
    assert decide(active=2, waiting=1, stock=10_000, need=10, rate=1.0, **kw) == ("full", None)
    # the stock covers what the answers take before a segment can land, and the next request: pause
    assert decide(active=1, waiting=0, stock=400, need=262, rate=7.5, **kw) == ("pause", 0)  # 84 + 300 <= 400
    # it covers the answers but not the next request too: produce, on a few threads
    assert decide(active=1, waiting=0, stock=383, need=262, rate=7.5, **kw) == ("slow", 5)
    assert decide(active=1, waiting=0, stock=84, need=262, rate=7.5, **kw) == ("slow", 5)
    # below what the answers take before a segment lands: full rate
    assert decide(active=1, waiting=0, stock=83, need=262, rate=7.5, **kw) == ("full", None)
    # a short rest of an answer needs no more than the rest
    assert decide(active=1, waiting=0, stock=20, need=20, rate=7.5, **{**kw, "reserve": 0}) == ("pause", 0)
    assert decide(active=1, waiting=0, stock=19, need=20, rate=7.5, **kw) == ("full", None)
    # consumption not measured yet: the whole rest of the answers is covered before anything is held back
    assert decide(active=1, waiting=0, stock=561, need=262, rate=None, **kw) == ("slow", 5)
    assert decide(active=1, waiting=0, stock=562, need=262, rate=None, **kw) == ("pause", 0)
    assert decide(active=1, waiting=0, stock=261, need=262, rate=None, **kw) == ("full", None)
    # the answers take about what the factory can make: it is never held back
    assert decide(active=3, waiting=0, stock=5000, need=900, rate=16.0, full_rate=18.6, **kw) == ("full", None)
    assert decide(active=3, waiting=0, stock=5000, need=900, rate=14.0, full_rate=18.6, **kw) == ("pause", 0)
    # reserve 0: pause whenever the running answers are covered
    assert decide(active=1, waiting=0, stock=84, need=262, rate=7.5, **{**kw, "reserve": 0}) == ("pause", 0)


def test_decide_with_a_streamed_prompt_pass() -> None:
    kw: dict[str, Any] = {"lead_s": 9.0, "reserve": 300, "slow_threads": 5, "margin": 16}
    # a running prompt pass will take more masks than the stock holds: not held back (on its own cores)
    assert decide(active=1, waiting=0, stock=500, need=10, rate=1.0, prompt_left=600, **kw) == ("full", None)
    assert decide(active=1, waiting=0, stock=500, need=10, rate=1.0, prompt_left=600, decode_threads=6,
                  **kw) == ("full", 6)
    assert decide(active=1, waiting=0, stock=500, need=10, rate=1.0, prompt_left=485, **kw) == ("full", None)
    # the stock covers the rest of the prompt: the usual policy
    assert decide(active=1, waiting=0, stock=500, need=10, rate=1.0, prompt_left=484, **kw) == ("pause", 0)
    # a chunk that waits for masks counts as a waiting request: the whole factory
    assert decide(active=1, waiting=1, stock=0, need=10, rate=1.0, prompt_left=600, decode_threads=6,
                  **kw) == ("full", None)
    # the pass's rate is known and the stock is ahead of the pass by its lead: the factory follows the pass
    # (never paused: these masks are needed), and is unheld again when the stock falls below the lead
    big: dict[str, Any] = {**kw, "prompt_left": 9000}
    assert decide(active=1, waiting=0, stock=700, need=10, rate=1.0, prompt_lead=700, **big) == ("slow", 5)
    assert decide(active=1, waiting=0, stock=5000, need=10, rate=1.0, prompt_lead=700, **big) == ("slow", 5)
    assert decide(active=1, waiting=0, stock=5000, need=10, rate=1.0, prompt_lead=700, decode_threads=3,
                  **big) == ("slow", 3)
    assert decide(active=1, waiting=0, stock=699, need=10, rate=1.0, prompt_lead=700, **big) == ("full", None)
    assert decide(active=1, waiting=1, stock=5000, need=10, rate=1.0, prompt_lead=700, **big) == ("full", None)
    # the lead only matters while the stock does not cover the prompt
    assert decide(active=1, waiting=0, stock=500, need=10, rate=1.0, prompt_left=484, prompt_lead=100,
                  **kw) == ("pause", 0)


@pytest.mark.parametrize("follow", [True, False], ids=["follow", "unheld"])
def test_a_streamed_prompt_pass_keeps_the_factory_running_until_its_masks_exist(tmp_path: Path,
                                                                                follow: bool) -> None:
    sim = Sim(tmp_path, stock=300, target=5120, full_rate=60.0)
    sim.ctl.prompt_follow = follow  # False: PGW_MASK_YIELD_PROMPT_FOLLOW=0
    sim.h.runtime.model = SimpleNamespace(prefill_chunk_rows=256)
    waits: list[int] = []
    thread_s = [0.0]
    state = {"wait": 0, "left": 3744, "taken": 0}
    sim.h.runtime.prompt_stream_state = lambda: (state["wait"], state["left"], state["taken"])
    seen: list[tuple[str, int | None, int, int]] = []

    async def go() -> None:
        s = sim.open(prompt=256, max_tokens=256, tok_s=0.0)  # the first chunk; the answer has not begun
        for n in range(400):
            await sim.ctl.tick()
            seen.append((sim.ctl.mode, sim.ctl.threads, int(sim.stock), state["left"]))
            if state["left"] > 0:
                thread_s[0] += 0.5 * (12 if sim.ctl.threads is None else sim.ctl.threads)
            sim._factory(0.5)
            sim.t += 0.5
            state["wait"] = 0
            if state["left"] > 0 and n % 13 == 12:  # a chunk of the prompt pass starts (about 40 rows/s)
                if sim.stock >= 256:
                    sim.stock -= 256
                    s["reserved"] += 256
                    state["left"] -= 256
                    state["taken"] += 256
                else:
                    state["wait"] = 1
                    waits.append(n)
        sim.sessions.clear()
        sim.h.active = 0
        sim.ctl.leave()

    asyncio.run(go())
    short = [x for x in seen if x[3] > 0 and x[2] < x[3] + 16]
    assert not waits  # the pass never waited for masks
    assert len(short) > 20 and all(m in ("full", "slow") for m, _, _, _ in short)  # never paused while short
    lead = sim.ctl.last.get("prompt_lead_slots") or 0
    if follow:
        # unheld while the pass could catch up with the stock; once the stock is ahead by the pass's lead the
        # factory follows the pass on fewer threads, and the stock stays ahead
        slowed = [x for x in short if x[0] == "slow"]
        assert len(slowed) > 20 and all(t is not None and 1 <= t < 12 for _, t, _, _ in slowed)
        assert all(stock >= 700 for _, _, stock, _ in slowed)
        assert any(m == "full" for m, _, _, _ in short[:20])
        assert thread_s[0] < 0.9 * 12 * 0.5 * len([x for x in seen if x[3] > 0])
    else:
        assert all(m == "full" for m, _, _, _ in short) and not lead  # as before: never held back while short
    assert all(t is None or t <= 12 for _, t, _, _ in seen)  # the thread budget is a thread count
    covered = [x for x in seen if x[3] == 0 or x[2] >= x[3] + 16]
    assert covered and any(m in ("pause", "slow") for m, _, _, _ in covered)  # and yields once they exist
    # the prompt's chunks are steps, not the answers' rate: nothing was consumed otherwise
    assert sim.ctl.rate is not None and sim.ctl.rate < 1.0


def test_slow_threads_and_full_rate(tmp_path: Path) -> None:
    assert slow_threads_for(7.5, 18.6, 12) == 7  # 12 x 1.25 x 7.5 / 18.6 = 6.05 -> 7
    assert slow_threads_for(1.0, 18.6, 12) == 1 and slow_threads_for(40.0, 18.6, 12) == 12
    assert slow_threads_for(None, 18.6, 12) == 6 and slow_threads_for(7.5, 0.0, 12) == 6
    assert slow_threads_for(None, 0.0, 1) == 1
    assert factory_full_rate(tmp_path) == 0.0
    (tmp_path / "factory-state.json").write_text(json.dumps({"throughput": {"fp/K32A8": 18.6}}))
    assert factory_full_rate(tmp_path) == 18.6
    for k, r in enumerate((4.0, 5.0)):  # a fleet: its workers' rates add up
        d = tmp_path / "fleet" / f"w{k}"
        d.mkdir(parents=True)
        (d / "factory-state.json").write_text(json.dumps({"throughput": {"fp/K32A8": r, "x": "junk"}}))
    (tmp_path / "factory-state.json").write_text("{broken")
    assert factory_full_rate(tmp_path) == 9.0


def test_status_line() -> None:
    assert yield_line(None) is None
    assert "off (PGW_MASK_YIELD=0)" in str(yield_line({"enabled": False}))
    off = str(yield_line({"enabled": False, "setting": "auto", "why": "CPU idle states are not held on this machine"}))
    assert off.startswith("request-aware production: off: CPU idle states are not held on this machine")
    assert "hold-idle" in off and "PGW_MASK_YIELD=1 forces it on" in off
    assert "on (PGW_MASK_YIELD=1; now: idle)" in str(yield_line({"enabled": True, "setting": "on", "mode": "idle"}))
    auto = str(yield_line({"enabled": True, "setting": "auto", "mode": "idle",
                           "why": "CPU idle states: held at 0 while this process runs"}))
    assert "on (automatic: CPU idle states: held at 0 while this process runs; now: idle)" in auto
    line = str(yield_line({"enabled": True, "mode": "pause", "paused_s": 41.23, "slowed_s": 3.0,
                           "slots_during_requests": 12.4, "stock_low_slots": 388}))
    assert "now: pause" in line and "paused 41.2 s" in line and "slowed 3.0 s" in line
    assert "made 12 slots while they ran" in line and "lowest stock during a request 388 slots" in line


def test_supply_lines_show_it() -> None:
    from pgw.sdk.cli import supply_lines

    sup = {"stock_slots": 400, "target_slots": 528, "scheme": "plain", "workers": 1, "threads": 12,
           "updated_at": time.time(), "production_slots_per_s": 3.0, "demand_slots_per_s": 7.5,
           "yield": {"enabled": True, "mode": "slow", "paused_s": 2.0, "slowed_s": 9.0,
                     "slots_during_requests": 70.0, "stock_low_slots": 301}}
    lines = supply_lines(MODEL, {"mask_supply": sup})
    assert any(x.startswith("request-aware production: on (automatic; now: slow)") for x in lines), lines


def test_option_env_and_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.factory import factory_env
    from pgw.sdk.options import SDKOptions
    from tests.sdk.test_local_masks import _plan_for

    assert SDKOptions().mask_yield is None and SDKOptions().mask_yield_reserve_slots is None  # automatic
    monkeypatch.setenv("PGW_MASK_YIELD", "auto")
    assert SDKOptions.from_env().mask_yield is None
    monkeypatch.delenv("PGW_MASK_YIELD")
    plan = _plan_for(tmp_path / "on")
    assert plan.yield_dir == plan.state_dir / "yield" and plan.demand_file == plan.state_dir / "demand.json"
    assert factory_env(plan)["PGW_FACTORY_YIELD_DIR"] == str(plan.yield_dir)
    monkeypatch.setenv("PGW_MASK_YIELD", "0")
    monkeypatch.setenv("PGW_MASK_YIELD_RESERVE_SLOTS", "64")
    o = SDKOptions.from_env()
    assert o.mask_yield is False and o.mask_yield_reserve_slots == 64
    off = _plan_for(tmp_path / "off", mask_yield=False)
    assert off.yield_dir is None and "PGW_FACTORY_YIELD_DIR" not in factory_env(off)
    monkeypatch.setenv("PGW_MASK_YIELD", "1")
    assert SDKOptions.from_env().mask_yield is True


# ---- the controller against a simulated factory and simulated streams -----------------------------------------
def test_the_rate_of_a_streamed_prompt_pass(tmp_path: Path) -> None:
    sim = Sim(tmp_path, stock=300, target=5120)
    ctl = sim.ctl
    assert ctl.prompt_follow is None and ctl._follows_prompt()  # unset: a factory of plain masks is followed
    assert ctl._prompt_rate(0.0, True, 0) is None  # nothing seen yet
    assert ctl._prompt_rate(3.0, True, 256) is None  # too short a history
    assert ctl._prompt_rate(8.0, True, 256) == pytest.approx(32.0)
    assert ctl._prompt_rate(16.0, True, 512) == pytest.approx(32.0)
    for i in range(3, 12):  # a steady 32 slots/s for long: the window slides, the rate stays
        r = ctl._prompt_rate(8.0 * i, True, 256 * i)
    assert r == pytest.approx(32.0, rel=0.2) and len(ctl._p_hist) <= 8
    assert ctl._prompt_rate(100.0, False, 256 * 11) is None and not ctl._p_hist  # the pass ended
    ctl.prompt_follow = False
    assert ctl._prompt_rate(0.0, True, 0) is None and ctl._prompt_rate(10.0, True, 512) is None
    # a factory whose masks the provider helps to make sends its requests at the rate it works: not followed
    # unless asked for (what the provider sees does not change by default)
    ctl.prompt_follow = None
    sim.h.factory.plan.scheme = "pks-v3"
    assert not ctl._follows_prompt() and ctl._prompt_rate(20.0, True, 1024) is None
    assert ctl.snapshot()["prompt_follow"] is False
    ctl.prompt_follow = True
    assert ctl._follows_prompt()
    sim.h.factory.plan.scheme = "plain"
    ctl.prompt_follow = None
    assert ctl._follows_prompt()


class Sim:
    """Streams that take mask slots from a stock in chunks, and a factory that makes segments at a rate
    proportional to the threads the directive leaves it (as :class:`pgw.factory.pacing.YieldGate` would), in
    simulated time. ``paced=False``: the factory ignores the directive (``PGW_MASK_YIELD=0``)."""

    def __init__(self, tmp: Path, *, stock: int, target: int, full_rate: float = 18.6, threads: int = 12,
                 segment: int = 128, paced: bool = True, reserve: int | None = None):
        self.t = 1000.0
        self.stock = float(stock)
        self.target, self.full_rate, self.threads, self.segment = target, full_rate, threads, segment
        self.paced = paced
        self.sessions: list[dict[str, Any]] = []
        self.made = 0.0  # slot-equivalents, all time
        self.progress: float | None = None  # of the segment being made
        self.made_during = 0.0
        self.stalled_s = 0.0
        self.low = float(stock)
        self.modes: list[tuple[float, str, int | None, float]] = []
        sd = tmp / "f"
        (sd / "yield").mkdir(parents=True)
        (sd / "factory-state.json").write_text(json.dumps({"throughput": {"fp/K32A8": full_rate}}))
        plan = SimpleNamespace(yield_dir=sd / "yield", state_dir=sd, segment_slots=segment, target_slots=target,
                               workers=1, threads=threads)
        ledger = SimpleNamespace(sessions=lambda: [(s["id"], s["reserved"], max(0, s["cap"] - s["reserved"]),
                                                    s["cap"]) for s in self.sessions])
        rt = SimpleNamespace(started=True, mask_ledger=ledger, _available_slots=lambda: int(self.stock))
        self.h = SimpleNamespace(active=0, mask_waiters=[], runtime=rt, factory=SimpleNamespace(plan=plan))
        self.ctl = YieldController(self.h, reserve_slots=reserve, clock=lambda: self.t, force=True)
        self.dir = plan.yield_dir

    def open(self, prompt: int, max_tokens: int, tok_s: float, rows: float = 1.0, chunk: int = 8) -> dict[str, Any]:
        """A request is admitted (overcommit: its prompt and one chunk are in stock)."""
        first = prompt + chunk
        assert self.stock >= first
        self.stock -= first
        cap = prompt + int(max_tokens * rows) + 2 * chunk
        s = {"id": len(self.sessions) + 1 + int(self.t * 1000), "reserved": first, "cap": cap, "held": float(chunk),
             "rate": tok_s * rows, "left": float(max_tokens * rows), "chunk": chunk, "stalled": 0.0}
        self.sessions.append(s)
        self.h.active += 1
        self.ctl.enter()
        return s

    def _factory(self, dt: float) -> None:
        d = read_directive(self.dir) if self.paced else None
        thr = self.threads if d is None or d.threads is None else min(self.threads, d.threads)
        if self.progress is None and self.stock <= self.target - self.segment:
            self.progress = 0.0
        if self.progress is None or thr <= 0:
            return
        step = self.full_rate * thr / self.threads * dt
        self.progress += step
        self.made += step
        if self.h.active > 0:
            self.made_during += step
        if self.progress >= self.segment:
            self.stock += self.segment
            self.progress = None
        (self.dir / "stats-w0.json").write_text(json.dumps({"slots_total": self.made, "at": time.time()}))

    def _streams(self, dt: float) -> None:
        for s in list(self.sessions):
            want = min(s["rate"] * dt, s["left"])
            if s["held"] < want:  # no reserved row left: the stream waits for the factory
                s["stalled"] += dt
                self.stalled_s += dt
            else:
                s["held"] -= want
                s["left"] -= want
            while s["held"] < s["chunk"] / 2 and s["left"] > s["held"] and self.stock >= s["chunk"]:
                self.stock -= s["chunk"]  # the next chunk, reserved ahead
                s["reserved"] += s["chunk"]
                s["held"] += s["chunk"]
            if s["left"] <= 1e-9:
                self.sessions.remove(s)
                self.h.active -= 1
                self.ctl.leave()
        self.low = min(self.low, self.stock)

    async def run(self, seconds: float, dt: float = 0.1) -> None:
        n = 0
        end = self.t + seconds
        while self.t < end:
            if n % 5 == 0 and self.paced and self.h.active > 0:
                await self.ctl.tick()
                self.modes.append((self.t, self.ctl.mode, self.ctl.threads, self.stock))
            self._factory(dt)
            self._streams(dt)
            self.t += dt
            n += 1

    def time_in(self, mode: str) -> float:
        return 0.5 * sum(1 for _, m, _, _ in self.modes if m == mode)


def test_a_covered_answer_pauses_the_factory_and_the_gap_refills(tmp_path: Path) -> None:
    sim = Sim(tmp_path, stock=900, target=1000)

    async def go() -> None:
        sim.open(prompt=40, max_tokens=120, tok_s=7.5)
        await sim.run(15.5)
        assert sim.h.active == 1 and sim.ctl.mode == "pause" and read_directive(sim.dir).threads == 0
        d = json.loads((sim.dir / f"{os.getpid()}.json").read_text())
        assert d["mode"] == "pause" and d["active"] == 1 and d["stock"] > 0 and d["need"] > 0  # what the decode says
        assert 6.0 < d["rate"] < 9.0  # the consumption it measured (7.5 slots/s)
        await sim.run(2.0)  # the answer ends (16 s)
        assert sim.h.active == 0 and sim.ctl.mode == "idle"
        assert read_directive(sim.dir) is None  # removed with the request: full rate at once
        assert sim.made_during == 0.0 and sim.stalled_s == 0.0
        await sim.run(20.0)  # the gap: the stock is topped up at full rate
        assert sim.stock >= 1000 - 128 and sim.made >= 128

    asyncio.run(go())
    snap = sim.ctl.snapshot()
    assert snap["enabled"] and snap["mode"] == "idle" and snap["requests"] == 1
    assert snap["stock_low_slots"] == int(sim.low) + 0 or snap["stock_low_slots"] <= 900
    assert snap["full_overrides"] == 0 and sim.ctl.held_recently(60.0)


def test_an_answer_that_outlasts_the_stock_never_stalls_and_the_factory_runs_slow(tmp_path: Path) -> None:
    """600 tokens against a stock of 380: the factory has to produce during the request. It does so at a rate just
    above the consumption (not at full rate), and the stream never waits for a mask."""
    sim = Sim(tmp_path, stock=380, target=380)

    async def go() -> None:
        sim.open(prompt=30, max_tokens=600, tok_s=7.5)
        await sim.run(85.0)

    asyncio.run(go())
    assert sim.h.active == 0 and sim.stalled_s == 0.0, (sim.stalled_s, sim.low)
    assert sim.low >= 8  # never down to the last chunk
    # 600 slots were taken over 80 s; the factory made what the stock lacked during the request, slowed
    assert sim.made_during >= 250, sim.made_during
    slow = sim.time_in("slow")
    assert slow >= 40.0 and sim.time_in("full") <= 10.0, (slow, sim.time_in("full"), sim.time_in("pause"))
    thr = [t for _, m, t, _ in sim.modes if m == "slow" and t is not None]
    assert max(thr) < 12 and 4 <= sorted(thr)[len(thr) // 2] <= 9, sorted(set(thr))  # 7.5 of 18.6 slots/s


def test_several_streams_and_speculation_rows_never_stall_because_of_the_throttle(tmp_path: Path) -> None:
    """The policy shapes the rate, never whether masks are there: with several streams, with speculation rows, and
    with a demand above what the factory can make at all, the streams stall no more than with the factory left
    alone (``PGW_MASK_YIELD=0``): not at all where the factory can keep up."""

    def run(paced: bool, sub: str, streams: int, rows: float, stock: int, tokens: int) -> Sim:
        sim = Sim(tmp_path / f"{sub}-{paced}", stock=stock, target=stock, paced=paced)

        async def go() -> None:
            for i in range(streams):
                sim.open(prompt=30, max_tokens=tokens, tok_s=7.5, rows=rows)
                await sim.run(1.5 * (i + 1))  # they start a little apart
            for _ in range(60):  # a demand above the factory's capacity takes as long as the factory needs
                if sim.h.active == 0:
                    break
                await sim.run(10.0)

        asyncio.run(go())
        assert sim.h.active == 0
        return sim

    # two streams (15 slots/s of the factory's 18.6): never a stall, with and without the policy
    for rows, streams, stock, tokens in ((1.0, 2, 500, 400), (1.5, 1, 400, 500)):
        on, off = (run(p, f"s{streams}r{rows}", streams, rows, stock, tokens) for p in (True, False))
        assert on.stalled_s == 0.0 and off.stalled_s == 0.0, (rows, streams, on.stalled_s, off.stalled_s)
        assert on.low >= 8
        assert on.made_during <= off.made_during + 128  # never more production beside the decode
    # three streams with speculation rows (33.75 slots/s): more than the factory can make. The policy must not
    # hold it back; the stalls that happen are the factory's capacity (the same as with the factory left alone)
    on, off = (run(p, "over", 3, 1.5, 600, 500) for p in (True, False))
    assert off.stalled_s > 0.0  # the scenario really is above capacity
    assert on.stalled_s <= off.stalled_s + 3.0 * 3, (on.stalled_s, off.stalled_s)  # at most the first seconds
    assert on.time_in("full") >= 0.8 * 0.5 * len(on.modes), (on.time_in("full"), len(on.modes))
    assert on.made_during >= 0.95 * off.made_during


def test_a_waiting_request_releases_the_factory_at_once(tmp_path: Path) -> None:
    sim = Sim(tmp_path, stock=900, target=1000)

    async def go() -> None:
        sim.open(prompt=40, max_tokens=200, tok_s=7.5)
        await sim.run(3.0)
        assert sim.ctl.mode == "pause"
        sim.h.mask_waiters.append(object())  # another request waits for masks
        sim.h.active += 1
        await sim.ctl.tick()
        assert sim.ctl.mode == "full" and read_directive(sim.dir).threads is None and sim.ctl.full_overrides == 1
        sim.h.mask_waiters.clear()
        sim.h.active -= 1
        await sim.ctl.tick()
        assert sim.ctl.mode == "pause"

    asyncio.run(go())


def test_the_loop_sleeps_between_requests_and_wakes_with_one(tmp_path: Path) -> None:
    sim = Sim(tmp_path, stock=900, target=1000)
    sim.ctl.tick_s = 0.05

    async def until(cond: Any, timeout_s: float = 10.0) -> bool:
        end = time.monotonic() + timeout_s
        while not cond() and time.monotonic() < end:
            await asyncio.sleep(0.01)
        return bool(cond())

    async def go() -> None:
        task = asyncio.get_running_loop().create_task(sim.ctl.run())
        await asyncio.sleep(0.1)
        assert sim.ctl.mode == "idle" and read_directive(sim.dir) is None  # nothing written while idle
        s = sim.open(prompt=40, max_tokens=100, tok_s=7.5)
        t0 = time.monotonic()  # woken by enter(): decided without waiting for a period
        assert await until(lambda: sim.ctl.mode == "pause" and read_directive(sim.dir) is not None)
        assert read_directive(sim.dir).threads == 0 and time.monotonic() - t0 < 5.0
        sim.sessions.remove(s)
        sim.h.active -= 1
        sim.ctl.leave()
        assert sim.ctl.mode == "idle"  # at once, not at the next period
        assert await until(lambda: read_directive(sim.dir) is None, 1.0)  # (a write in flight is undone)
        await asyncio.sleep(0.15)
        assert read_directive(sim.dir) is None
        # the factory is replaced (a reconnect) or the client closes: the task ends, nothing is left behind
        sim.open(prompt=40, max_tokens=100, tok_s=7.5)
        assert await until(lambda: read_directive(sim.dir) is not None)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert read_directive(sim.dir) is None

    asyncio.run(go())


def test_another_process_request_keeps_its_say(tmp_path: Path) -> None:
    """Two client processes share one factory: one's idle state never cancels the other's directive, and the factory
    follows the one that needs more."""
    sim = Sim(tmp_path, stock=900, target=1000)

    async def go() -> None:
        write_directive(sim.dir, None, pid=424242, ttl_s=60.0)  # the other process needs the factory at full rate
        sim.open(prompt=40, max_tokens=100, tok_s=7.5)
        await sim.run(2.0)
        assert sim.ctl.mode == "pause"
        d = read_directive(sim.dir)
        assert d is not None and d.threads is None and d.writers == 2
        await sim.run(20.0)
        assert sim.h.active == 0 and (sim.dir / "424242.json").exists()

    asyncio.run(go())


def test_the_scaler_leaves_a_factory_alone_that_was_held_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Production below demand while the factory yields to a request is the policy, not a shortage: no restart on
    more threads, no warning. A request that waits for masks is a shortage, as before."""
    from pgw.sdk import engine as E
    from pgw.sdk import sizing
    from tests.sdk.test_setup import _engine

    monkeypatch.setattr(E, "available_cpus", lambda: 4)
    eng, h, fst, replans = _engine(tmp_path)
    monkeypatch.setattr(eng, "_factory_plan", lambda hh, scheme=None, workers=None, threads=None: SimpleNamespace(
        scheme=scheme, workers=workers, threads=threads, target_slots=2000, schedule="standard",
        factory_weights="pack", yield_dir=tmp_path / "f" / "yield"))
    monkeypatch.setattr(eng, "_write_status", lambda: None)
    from dataclasses import replace

    h.factory.plan = replace(h.factory.plan, yield_dir=tmp_path / "f" / "yield")  # type: ignore[union-attr]
    ctl = YieldController(h, force=True)
    h.mask_yield = ctl
    tracker = sizing.SupplyTracker(sustain_s=0.0)
    state: dict[str, Any] = {"cooldown_until": 0.0, "steps": 0, "exhausted": False}

    async def run(n: int) -> None:
        for _ in range(n):
            tracker.observe(time.monotonic() - 30, 400, fst["totals"]["fp/K32A12C27"]["slots"], 0, 2000)
            h.runtime.stock = max(0, h.runtime.stock - 30)  # taken, nothing made
            await eng._supply_tick(h, tracker, state)

    try:
        ctl._held_at = time.monotonic()  # paused for a request a moment ago
        eng.call(run(3))
        assert tracker.short and not replans and h.supply["short"] is False and h.supply["warning"] is None
        assert h.supply["yield"]["enabled"] is True and h.public()["mask_supply"]["yield"]["mode"] == "idle"
        assert h.public()["mask_yield"]["requests"] == 0
        h.mask_waiters.append(object())  # type: ignore[arg-type]
        eng.call(run(1))
        assert len(replans) == 1 and h.supply["short"] is True
        h.mask_waiters.clear()
        # not held back lately: the scaler works as it did
        ctl._held_at = time.monotonic() - 2 * sizing.SCALE_WINDOW_S
        state.update(cooldown_until=0.0)
        eng.call(run(1))
        assert h.supply["short"] is True
    finally:
        eng.close()


# ---- automatic: only while the CPUs' idle states are held ------------------------------------------------------
def test_idle_held_reports_the_hold_without_taking_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.core import latency

    monkeypatch.setattr(latency, "_fd", None)
    sys_cpu = tmp_path / "cpu"
    (sys_cpu / "cpu0" / "cpuidle" / "state1").mkdir(parents=True)
    pid = tmp_path / "idle-hold.pid"
    st = latency.idle_held(sys_cpu=sys_cpu, pid_file=pid)
    assert (st.state, st.ok) == ("denied", False) and "not held" in st.detail and st.fix  # cores may sleep
    pid.write_text(str(os.getpid()))
    assert latency.idle_held(sys_cpu=sys_cpu, pid_file=pid).state == "helper"  # pgw sdk hold-idle runs
    pid.unlink()
    monkeypatch.setattr(latency, "_fd", 99)  # this process holds /dev/cpu_dma_latency (the same-zone profile)
    assert latency.idle_held(sys_cpu=sys_cpu, pid_file=pid).state == "held"
    monkeypatch.setattr(latency, "_fd", None)
    (sys_cpu / "cpu0" / "cpuidle" / "state1").rmdir()  # a machine without deep idle states: nothing can sleep
    st = latency.idle_held(sys_cpu=sys_cpu, pid_file=pid)
    assert (st.state, st.ok) == ("none", True)
    assert latency.idle_held(sys_cpu=tmp_path / "nothing", pid_file=pid).state == "denied"  # unknown: not held


def test_automatic_follows_the_idle_hold_and_never_holds_the_factory_back_without_it(tmp_path: Path) -> None:
    """Without the hold a paused factory lets the cores sleep and every reply wakes one (live: 13.37 -> 10.44
    tokens/s), so the automatic setting writes nothing then; it starts when the hold appears and stops, removing
    its directive, when the hold is lost."""
    from pgw.core.latency import IdleStatus

    sim = Sim(tmp_path, stock=900, target=1000)
    hold = {"st": IdleStatus("denied", "CPU idle states are not held on this machine", "fix")}
    sim.ctl = YieldController(sim.h, clock=lambda: sim.t, idle_held=lambda: hold["st"])

    async def go() -> None:
        sim.open(prompt=40, max_tokens=400, tok_s=7.5)
        await sim.run(8.0)
        assert sim.ctl.mode == "off" and read_directive(sim.dir) is None and not list(sim.dir.glob("[0-9]*.json"))
        snap = sim.ctl.snapshot()
        assert snap["enabled"] is False and snap["setting"] == "auto" and snap["mode"] == "off"
        assert snap["why"] == "CPU idle states are not held on this machine"
        assert not sim.ctl.held_recently(60.0)  # the scaler sees a factory that was never held back
        # the hold appears (the helper was installed): picked up within seconds
        hold["st"] = IdleStatus("helper", "CPU idle states: held at 0 by the pgw sdk hold-idle helper")
        await sim.run(7.0)
        assert sim.ctl.mode == "pause" and read_directive(sim.dir).threads == 0
        snap = sim.ctl.snapshot()
        assert snap["enabled"] is True and "hold-idle helper" in snap["why"] and snap["mode"] == "pause"
        # and is lost again: the directive is removed, the factory runs
        hold["st"] = IdleStatus("denied", "CPU idle states are not held on this machine", "fix")
        await sim.run(7.0)
        assert sim.ctl.mode == "off" and read_directive(sim.dir) is None
        await sim.run(40.0)
        assert sim.h.active == 0 and sim.stalled_s == 0.0

    asyncio.run(go())
    # forced on: whatever the hold says
    forced = YieldController(sim.h, force=True, idle_held=lambda: hold["st"])
    assert forced.active() == (True, "forced on (PGW_MASK_YIELD=1)") and forced.snapshot()["setting"] == "on"


def test_the_engine_gives_the_factory_the_directory_unless_turned_off(tmp_path: Path) -> None:
    from tests.sdk.test_local_masks import _plan_for

    assert _plan_for(tmp_path / "auto").yield_dir is not None  # automatic: decided while it runs
    assert _plan_for(tmp_path / "on", mask_yield=True).yield_dir is not None
    assert _plan_for(tmp_path / "off", mask_yield=False).yield_dir is None


# ---- end to end: a long answer outlasts the stock ---------------------------------------------------------------
def _client(provider: Provider, key: str, root: Path, **kw: Any) -> Any:
    from pgw import OpenAI
    from pgw.sdk import LocalPackProvisioner

    opts: dict[str, Any] = {"cache_dir": root / "cache", "state_dir": root / "state", "mask_scheme": "plain",
                            "mask_workers": 1, "mask_threads": 2, "mask_target_slots": 448, "mask_low_water_slots": 416,
                            "mask_segment_slots": 32, "mask_admission": "overcommit", "timeout": 600,
                            "ready_timeout_s": 600, "mask_wait_s": 300}
    opts.update(kw)
    return OpenAI(api_key=key, provisioner=LocalPackProvisioner({MODEL: provider.pack_dir}), **opts)


def _wait_stock(c: Any, slots: int, timeout_s: float = 300.0) -> int:
    deadline = time.monotonic() + timeout_s
    n = 0
    while time.monotonic() < deadline:
        n = int(c.status()["models"].get(MODEL, {}).get("masks_available") or 0)
        if n >= slots:
            break
        time.sleep(0.25)
    return n


def test_soak_long_answers_outlast_the_stock_with_the_factory_yielding(provider: Provider, tmp_path: Path) -> None:
    """The tiny test model, a stock of 448 slots, three answers of 180 tokens back to back and then three at once
    (570 slots against the 448 in stock: they outlast it): every answer completes, is identical with the policy on
    and off (and between repeats), no request fails, and the factory's gates report that it produced during the
    requests and was paced while it did (slowed with the default reserve, paused with none)."""
    body: dict[str, Any] = {"temperature": 0, "max_tokens": 180, "logprobs": True,
                            "extra_body": {"ignore_eos": True}}
    prompt = [{"role": "user", "content": "Count."}]
    texts: dict[str, list[Any]] = {}
    stats: dict[str, dict[str, Any]] = {}
    # "reserve0": nothing kept for the next request, so the factory pauses while the running answers are covered
    variants: dict[str, dict[str, Any]] = {"on": {"mask_yield": True},
                                           "reserve0": {"mask_yield": True, "mask_yield_reserve_slots": 0},
                                           "off": {"mask_yield": False}}
    for name, extra in variants.items():
        on = name != "off"
        c = _client(provider, provider.new_key(f"yield-{name}"), tmp_path / name, **extra)
        try:
            c.warmup(MODEL)
            assert _wait_stock(c, 416) >= 416
            outs = []
            t0 = time.monotonic()
            for _ in range(3):  # back to back: no gap for the factory
                r = c.chat.completions.create(model=MODEL, messages=prompt, **body)
                assert r.usage.completion_tokens == 180
                outs.append([(x.token, x.logprob) for x in r.choices[0].logprobs.content])
            # three at once
            import concurrent.futures as cf

            with cf.ThreadPoolExecutor(3) as ex:
                futs = [ex.submit(c.chat.completions.create, model=MODEL, messages=prompt, **body)
                        for _ in range(3)]
                for f in futs:
                    r = f.result(timeout=600)
                    assert r.usage.completion_tokens == 180
                    outs.append([(x.token, x.logprob) for x in r.choices[0].logprobs.content])
            took = time.monotonic() - t0
            texts[name] = outs
            time.sleep(6.0)  # one supply sample after the last request
            m = c.status()["models"][MODEL]
            y = m["mask_yield"]
            assert (m.get("mask_supply") or {}).get("yield", y)["enabled"] == y["enabled"]
            stats[name] = {"yield": y, "took": took, "errors": m.get("local_errors"), "requests": m["requests"],
                         "integrity_failures": m["integrity_failures"]}
            assert m["integrity_failures"] == 0 and not m.get("local_errors"), m
            plan_dir = next((tmp_path / name).rglob("factory-state.json")).parent
            assert (plan_dir / "yield").is_dir() == on
            if on:
                assert y["enabled"] is True and y["requests"] >= 6 and y["mode"] == "idle"
                assert y["setting"] == "on" and "PGW_MASK_YIELD=1" in y["why"]
                # 6 x 190 slots against a stock of 448, no gap to speak of: most were made during the requests
                assert y["slots_during_requests"] >= 300, y
                if name == "reserve0":  # nothing kept for the next request: paused while the answers are covered
                    assert y["pauses"] >= 1 and y["paused_s"] > 0 and y["reserve"] == 0, y
                else:  # the stock covers the answer but not the next request too: one thread of the two
                    assert y["slots_slowed"] > 0 and y["reserve"] > 0, y
                assert y["stock_low_slots"] is not None and y["stock_low_slots"] >= 0
                assert not list((plan_dir / "yield").glob("[0-9]*.json"))  # no directive left behind
            else:
                assert y == {"enabled": False, "setting": "off", "why": "turned off (PGW_MASK_YIELD=0)"}
        finally:
            c.close()
    assert texts["on"] == texts["off"] == texts["reserve0"] and all(t == texts["on"][0] for t in texts["on"])
    for name, st in stats.items():
        print(f"\nsoak {name}: {st['took']:.1f}s {st['yield']}")
