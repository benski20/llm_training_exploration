"""Where a decoded token's wall time goes on the client (``PGW_DECODE_PROFILE=1``; off by default).

A lap timer over the one stream of work that produces tokens: every mark charges the time since the previous
mark to its own label, so the laps add up to the whole wall time between the first and the last mark, with no
gap and nothing counted twice. Passes are kept apart by kind: ``decode`` (at most :data:`DECODE_ROWS` new rows:
a token, or a speculation pass) and ``prompt`` (more rows); the gap before a pass belongs to that pass. Marks
sit at the borders of the decode path:

==============================  ==========================================================================
``between_passes``              from the end of a pass to the start of the next: sampling, the tokenizer,
                                streaming, the scheduler and the event loop (before a prompt pass: the
                                request's set-up)
``pass_python``                 the model's own work of a pass outside the native driver: embedding, RoPE
                                tables, KV cache growth, the final norm, the logits' bookkeeping
``driver_before_run``           the driver's Python before each native call: mask leases, the per-trip draws,
                                the lane channel
``driver_run``                  the native calls (prepare, the lane trip, finish, float work between trips)
``driver_after_run``            the driver's Python after each native call: statistics, the noise monitor's
                                statistics of sampled trips, hand-backs
``ordinary_prepare``            a trip outside the driver (the masked LM head; every trip of a prompt pass):
                                lease, mask, pack
``ordinary_trip``               ... its lane call and finish
``async_pass``                  a whole pass that does not run as one synchronous call (a prompt): its
                                lane time is inside it, not split
==============================  ==========================================================================

and ``sub`` records parts of a lap that the code can time itself (``driver_run.native_local`` and
``driver_run.lane`` from the driver's own counters, ``ordinary_trip.lane``, ``driver_after_run.noise_stats``):
a lap minus its parts is what nothing else accounts for (argument conversion, waiting for the interpreter lock).

Nothing secret is recorded: labels, counts and nanoseconds. With the switch on, the account is printed to
stderr as one JSON line at exit (``PGW_DECODE_PROFILE {...}``); :func:`report` returns it.
"""

from __future__ import annotations

import atexit
import json
import os
import sys
import time
from typing import Any

#: On when ``PGW_DECODE_PROFILE`` is set (read at import; :func:`enable` switches it in a running process).
ON = os.environ.get("PGW_DECODE_PROFILE", "").strip().lower() in ("1", "true", "yes", "on")

#: A pass of at most this many new rows is a decode pass (the native driver's limit).
DECODE_ROWS = 8

_laps: dict[tuple[str, str], list[int]] = {}
_subs: dict[tuple[str, str], list[int]] = {}
_passes = {"decode": 0, "prompt": 0}
_kind = "decode"
_last = 0


def enable(on: bool = True) -> None:
    """Switch the timer on or off (the next mark starts a new chain)."""
    global ON, _last
    ON = bool(on)
    _last = 0


def lap(label: str) -> None:
    """Charge the time since the previous mark to ``label`` of the current pass's kind."""
    global _last
    now = time.perf_counter_ns()
    if _last:
        key = (_kind, label)
        e = _laps.get(key)
        if e is None:
            e = _laps[key] = [0, 0]
        e[0] += now - _last
        e[1] += 1
    _last = now


def sub(label: str, ns: float, count: int = 1) -> None:
    """Record ``ns`` nanoseconds as a known part of a lap (``"<lap>.<part>"``)."""
    key = (_kind, label)
    e = _subs.get(key)
    if e is None:
        e = _subs[key] = [0, 0]
    e[0] += int(ns)
    e[1] += int(count)


def new_pass(rows: int) -> None:
    """A pass of ``rows`` new rows starts: the gap since the last mark is this pass's ``between_passes``."""
    global _kind
    _kind = "decode" if int(rows) <= DECODE_ROWS else "prompt"
    _passes[_kind] += 1
    lap("between_passes")


_KINDS = ("qkv", "o", "gate_up", "down")


def native_phases(reset: bool = False) -> dict[str, Any]:
    """The native code's own counters (``pgw_fast.decode_phase_ns``), in milliseconds: per linear kind the
    driver's trips with their prepare, finish and float work (driver passes only), and the parts of every
    native prepare and finish of the process (prompt passes and the LM head included)."""
    try:
        from pgw.core.native import fast

        ph = fast.decode_phase_ns(bool(reset))
    except Exception:  # no native extension, or one without the counters
        return {}
    out: dict[str, Any] = {}
    for i, kind in enumerate(_KINDS):
        if ph[12 + i]:
            out[kind] = {"trips": int(ph[12 + i]), "prepare": round(ph[i] / 1e6, 3),
                         "finish": round(ph[4 + i] / 1e6, 3), "float": round(ph[8 + i] / 1e6, 3)}
    names = {16: "all_finishes.prime_check", 17: "all_finishes.unmask_rescale", 21: "all_prepares.scan_and_rows",
             22: "all_prepares.derive_pad", 23: "all_prepares.quantize_mask_pack", 24: "all_prepares.fingerprints"}
    for i, name in names.items():
        if i < len(ph):
            out[name] = round(ph[i] / 1e6, 3)
    if len(ph) > 26:
        out["all_prepares.pad_ready_ahead_of"] = [int(ph[25]), int(ph[26])]
    return out


_client: Any = None  # the lane client of the last driver call (:func:`attach`), by weak reference
_chan0: dict[str, float] = {}


def _channels(client: Any) -> dict[str, float]:
    stats = getattr(client, "channel_stats", None)
    if stats is None:
        return {}
    try:
        return {k: float(v) for k, v in stats().items() if isinstance(v, (int, float))}
    except Exception:  # a closed client: the laps are still worth printing
        return {}


def attach(client: Any) -> None:
    """Remember the lane client whose channel counters :func:`report` reads (kept by weak reference)."""
    global _client
    if _client is None or _client() is not client:
        import weakref

        try:
            _client = weakref.ref(client)
        except TypeError:
            _client = lambda: client  # noqa: E731


def start(client: Any = None) -> None:
    """Reset every counter; the lane channels' counters count from here."""
    global _chan0, _last
    if client is not None:
        attach(client)
    _laps.clear()
    _subs.clear()
    _passes.update(decode=0, prompt=0)
    _last = 0
    native_phases(reset=True)
    _chan0 = _channels(_client() if _client is not None else None)


def _account(kind: str) -> dict[str, Any]:
    """One kind of pass: per pass, the wall time and its split into the lane (as the callers clock their lane
    calls) and the client's parts."""
    n = max(1, _passes[kind])
    laps = {lab: v[0] / 1e6 for (k, lab), v in _laps.items() if k == kind}
    parts = {lab: v[0] / 1e6 for (k, lab), v in _subs.items() if k == kind}
    run_lane = parts.get("driver_run.lane", 0.0)
    run_native = parts.get("driver_run.native_local", 0.0)
    ord_lane = parts.get("ordinary_trip.lane", 0.0)
    client: dict[str, float] = {lab: ms for lab, ms in laps.items() if lab not in ("driver_run", "ordinary_trip")}
    client["driver_run.native_local"] = run_native
    around = parts.get("driver_run.around_lane_calls", 0.0)
    client["driver_run.around_lane_calls"] = around
    client["driver_run.unaccounted"] = laps.get("driver_run", 0.0) - run_native - run_lane - around
    client["ordinary_trip.outside_lane"] = laps.get("ordinary_trip", 0.0) - ord_lane
    total = sum(laps.values())
    lane = run_lane + ord_lane
    return {
        "passes": _passes[kind],
        "wall_ms_per_pass": round(total / n, 4),
        "lane_ms_per_pass": round(lane / n, 4),
        "client_ms_per_pass": round((total - lane) / n, 4),
        "client_parts_ms_per_pass": {lab: round(ms / n, 4) for lab, ms in sorted(client.items())},
        "of_which_noise_stats_ms_per_pass": round(parts.get("driver_after_run.noise_stats", 0.0) / n, 4),
        "lane_parts_ms_per_pass": {"driver_trips": round(run_lane / n, 4), "ordinary_trips": round(ord_lane / n, 4)},
        "calls_per_pass": {lab: round(v[1] / n, 2) for (k, lab), v in sorted(_laps.items()) if k == kind},
    }


def report(client: Any = None, reset: bool = False) -> dict[str, Any]:
    """The whole account since :func:`start` (or the process's start):

    * ``decode`` and ``prompt``: per pass of that kind, the wall time, the lane (the time inside lane calls as
      their callers clock them; the provider's device time is part of it) and the client: every lap, with the
      driver's native call split into its timed native work, what it does around each lane call (the wait's
      cache hints, the next pad's job: ``driver_run.around_lane_calls``) and what is left
      (``driver_run.unaccounted``);
    * ``native_ms``: the native counters (totals, not per pass): the driver's prepare / finish / float per
      linear kind, and the parts of every prepare and finish of the process;
    * ``lane_channel_ms``: the lane channels' own clocks (totals): the whole trips, sealing and writing the
      request, the work done inside the wait, the wait for the reply's header, the rest (the reply's body), and
      the provider's reported compute time; ``callers_minus_channel``: lane time the callers see around the
      channel's trips.
    """
    if client is not None:
        attach(client)
    cl = _client() if _client is not None else None
    chan = {k: v - _chan0.get(k, 0.0) for k, v in _channels(cl).items()}
    trip = chan.get("trip_us", 0.0) / 1e3
    send, work, wait = (chan.get(k, 0.0) / 1e3 for k in ("send_us", "wait_work_us", "wait_us"))
    callers = sum(v[0] for (_k, lab), v in _subs.items() if lab in ("driver_run.lane", "ordinary_trip.lane")) / 1e6
    out = {
        "decode": _account("decode"),
        "prompt": _account("prompt"),
        "native_ms": native_phases(False),
        "lane_channel_ms": {"trips": int(chan.get("trips", 0)), "total": round(trip, 3), "send": round(send, 3),
                            "work_inside_wait": round(work, 3), "wait_for_reply_header": round(wait, 3),
                            "reply_body_and_rest": round(trip - send - work - wait, 3),
                            "provider_compute": round(chan.get("compute_us", 0.0) / 1e3, 3),
                            "callers_minus_channel": round(callers - trip, 3)},
    }
    if reset:
        start()
    return out


def _dump() -> None:
    if ON and _laps:
        print("PGW_DECODE_PROFILE " + json.dumps(report()), file=sys.stderr, flush=True)


atexit.register(_dump)
