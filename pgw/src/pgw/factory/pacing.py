"""Request-aware pacing of mask production: the factory yields to a decode running on the same machine.

A plain-mask factory's products saturate the memory bandwidth that a decode's wide single-row loops need (measured
at 32B on a 32-vCPU client: every client phase of a token about 20 % slower beside a producing factory). One stream
uses one mask slot per token while the factory makes several times that, so production can wait for the gaps.

The channel (the same kind as ``demand_file``: small JSON files with an expiry, written atomically by the consumer
and read by the factory; nothing secret, public counts only): a directory, ``yield_dir``, with

* ``<pid>.json`` per client process with a request in flight: ``{"threads": n, "until": unix time, ...}``.
  ``threads = 0``: pause; ``threads = n > 0``: the whole factory may use ``n`` threads; ``threads = null``: full
  rate (a request is running but the stock needs the factory). No file, or one past ``until``: no request, full
  rate. The files of several processes combine to the most production any of them asks for. The other fields
  (``mode``, ``active``, ``rate``, ``stock``, ``need``) describe the decode for whoever reads the directory.
* ``stats-<worker>.json`` per factory process: what the gate did (seconds paused, seconds slowed, slot-equivalents
  made while a request ran), for the status view.

Where it acts: :meth:`pgw.factory.governor.Throttle.account`, called after every weight chunk of a segment (one
linear's product for a chunk of slots: milliseconds), the point where the duty cycle and the rate limit already
sleep. A pause is a sleep between two chunks, a slow-down is fewer threads for the following chunks: the segment's
seed, its values, the order of its writes and its single commit are untouched (a paused segment is the same
segment, later). A consumer that stops refreshing its file (a crash, a stuck process) stops being obeyed at
``until``: the default is always to produce.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["Directive", "YieldGate", "attach_gate", "clear_directive", "read_directive", "read_stats", "share_of",
           "write_directive"]

log = logging.getLogger(__name__)

STATS_PREFIX = "stats-"
#: A directive is obeyed for at most this long after it was written (the writer refreshes it while a request runs).
DIRECTIVE_TTL_S = 3.0
#: How often a gate looks at the directory (while paused: how soon it resumes).
POLL_S = 0.02
_STAT_KEYS = ("paused_s", "slowed_s", "pauses", "slots_during_requests", "slots_slowed", "slots_total")


@dataclass(frozen=True)
class Directive:
    """What the consumers ask of the factory now: ``threads`` (``0`` pause, ``n`` a thread budget for the whole
    factory, ``None`` full rate while a request runs) and how many client processes have a request in flight."""

    threads: int | None
    writers: int = 1


def _atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Replace ``path`` (no fsync: the content is advice with an expiry, rewritten every fraction of a second)."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.write(fd, (json.dumps(obj) + "\n").encode())
    finally:
        os.close(fd)
    os.replace(tmp, path)


def write_directive(directory: Path, threads: int | None, *, ttl_s: float = DIRECTIVE_TTL_S, pid: int | None = None,
                    **info: Any) -> None:
    """A client process with a request in flight tells the factory how much it may produce (see the module
    docstring). Best effort: a failed write only means the factory produces at full rate."""
    with contextlib.suppress(OSError):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        _atomic_json(directory / f"{int(pid if pid is not None else os.getpid())}.json",
                     {"threads": None if threads is None else max(0, int(threads)),
                      "until": time.time() + float(ttl_s), **info})


def clear_directive(directory: Path, pid: int | None = None) -> None:
    """No request in flight in this process any more: the factory produces at full rate (unless another process's
    request holds it)."""
    with contextlib.suppress(OSError):
        (directory / f"{int(pid if pid is not None else os.getpid())}.json").unlink()


def read_directive(directory: Path, now: float | None = None) -> Directive | None:
    """The live directives of ``directory`` combined (the most production any asks for), or ``None`` when no
    client has a request in flight. Unreadable, malformed and expired files are ignored (expired ones of long-gone
    processes are removed)."""
    now = time.time() if now is None else now
    best: int | None = 0
    n = 0
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return None
    for e in entries:
        name = e.name
        if not name.endswith(".json") or name.startswith((".", STATS_PREFIX)):
            continue
        try:
            with open(e.path, encoding="utf-8") as fh:
                d = json.load(fh)
            until = float(d["until"])
            thr = d.get("threads")
            thr = None if thr is None else int(thr)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if until < now:
            if until < now - 60.0:
                with contextlib.suppress(OSError):
                    os.unlink(e.path)
            continue
        if until > now + 60.0:
            continue  # a clock that jumped, or a file not written by us: never obeyed for long
        n += 1
        if thr is None or best is None:
            best = None
        else:
            best = max(best, thr)
    return Directive(best, n) if n else None


def share_of(threads: int | None, worker: int, workers: int, full: int) -> int:
    """The threads worker ``worker`` of ``workers`` may use under a factory-wide budget of ``threads``
    (``None``: its ``full`` count; ``0``: paused). The budget is dealt round robin; a worker never gets more than
    its ``full`` count."""
    if threads is None:
        return int(full)
    n = max(1, int(workers))
    t = max(0, int(threads))
    return min(int(full), t // n + (1 if worker % n < t % n else 0))


def read_stats(directory: Path) -> dict[str, float]:
    """The gates' counters summed over the factory's processes (``stats-*.json``); zeros when there are none."""
    out: dict[str, float] = dict.fromkeys(_STAT_KEYS, 0.0)
    out["paused_now"] = 0.0
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return out
    now = time.time()
    for e in entries:
        if not (e.name.startswith(STATS_PREFIX) and e.name.endswith(".json")):
            continue
        try:
            with open(e.path, encoding="utf-8") as fh:
                d = json.load(fh)
            for k in _STAT_KEYS:
                out[k] += float(d.get(k) or 0.0)
            since = d.get("paused_since")
            if isinstance(since, int | float) and now - float(d.get("at") or 0.0) < 5.0:
                out["paused_s"] += max(0.0, now - float(since))  # a pause still running
                out["paused_now"] += 1.0
        except (OSError, ValueError, TypeError):
            continue
    return out


class YieldGate:
    """One factory process's side of the channel: consulted after every weight chunk (:meth:`pace`).

    Args:
        directory: ``yield_dir``.
        worker: This process's index in a fleet of ``workers`` (0 of 1 for a single factory).
        full_threads: Its thread count at full rate (default: torch's intra-op threads when first asked).
        set_threads: Applies a thread count to the kernels (default ``torch.set_num_threads``: the native
            kernels take their thread count from torch at every call).
        name: Names the counters file (``stats-<name>.json``).
    """

    def __init__(self, directory: Path, *, worker: int = 0, workers: int = 1, full_threads: int | None = None,
                 set_threads: Callable[[int], None] | None = None, poll_s: float = POLL_S, name: str | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.dir = Path(directory)
        self.worker, self.workers = int(worker), max(1, int(workers))
        self._full = int(full_threads) if full_threads else None
        self._set_threads = set_threads
        self.poll_s = float(poll_s)
        self._clock = clock
        self._threads_now: int | None = None  # None: full
        self._next_scan = 0.0
        self._cached: Directive | None = None
        self.stats_path = self.dir / f"{STATS_PREFIX}{name or f'w{self.worker}'}.json"
        self.stats: dict[str, float] = dict.fromkeys(_STAT_KEYS, 0.0)
        with contextlib.suppress(OSError, ValueError, TypeError):  # counters continue across a restart of the child
            old = json.loads(self.stats_path.read_text(encoding="utf-8"))
            for k in _STAT_KEYS:
                self.stats[k] = float(old.get(k) or 0.0)
        self._flushed = 0.0
        self._dirty = False
        #: this segment's share (reset by :meth:`begin_segment`): seconds paused, and whether it was held back at all
        self.segment_paused_s = 0.0
        self.segment_held = False

    # ---- threads -------------------------------------------------------------------------------------------------
    @property
    def full_threads(self) -> int:
        """This process's thread count at full rate."""
        if self._full is None:
            import torch

            self._full = max(1, int(torch.get_num_threads()))
        return self._full

    def _apply(self, threads: int | None) -> None:
        """Run the following chunks with ``threads`` (``None``: the full count)."""
        if threads == self._threads_now:
            return
        n = self.full_threads if threads is None else max(1, min(int(threads), self.full_threads))
        try:
            if self._set_threads is not None:
                self._set_threads(n)
            else:
                import torch

                torch.set_num_threads(n)
        except Exception:  # pragma: no cover - a kernel that refuses keeps its threads; production goes on
            log.debug("could not change the factory's thread count", exc_info=True)
        self._threads_now = threads

    # ---- the directory -------------------------------------------------------------------------------------------
    def directive(self, force: bool = False) -> Directive | None:
        """The combined directive, read at most every ``poll_s``."""
        now = self._clock()
        if force or now >= self._next_scan:
            self._cached = read_directive(self.dir)
            self._next_scan = now + self.poll_s
        return self._cached

    def _mine(self, d: Directive | None) -> int | None:
        if d is None or d.threads is None:
            return None
        return share_of(d.threads, self.worker, self.workers, self.full_threads)

    # ---- per segment ---------------------------------------------------------------------------------------------
    def begin_segment(self, stop: threading.Event | None = None) -> None:
        """A new segment is about to start: wait first while the consumers ask for a pause (a segment is not begun
        into a pause), then measure this segment's pauses from here."""
        self.pace(0.0, 0.0, stop)
        self.segment_paused_s = 0.0
        self.segment_held = False

    def end_segment(self) -> None:
        """The segment was committed or abandoned: the counters go to disk."""
        if self._dirty:
            self._flush()

    def pace(self, work_seconds: float, slots: float, stop: threading.Event | None = None) -> float:
        """After a chunk that took ``work_seconds`` and made ``slots`` slot-equivalents: account it, then wait while
        the consumers ask for a pause and set the threads of the next chunks. Returns the seconds waited. Returns
        at once when ``stop`` is set (the caller raises its stop)."""
        d = self.directive()
        st = self.stats
        if slots > 0:
            st["slots_total"] += slots
            self._dirty = True  # on disk within a second (the client's pacing follows the production it reads)
        if d is not None:  # this chunk ended while a request was in flight
            st["slots_during_requests"] += max(0.0, slots)
            self._dirty = True
        if self._threads_now is not None:  # and it ran on a reduced thread budget
            st["slowed_s"] += max(0.0, work_seconds)
            st["slots_slowed"] += max(0.0, slots)
            self.segment_held = True
            self._dirty = True
        mine = self._mine(d)
        waited = 0.0
        if mine == 0:
            t0 = self._clock()
            st["pauses"] += 1
            self.segment_held = True
            self._flush(paused_since=time.time())
            ev = stop if stop is not None else threading.Event()
            while mine == 0:
                if ev.wait(self.poll_s):
                    break
                mine = self._mine(self.directive(force=True))
                if self._clock() - self._flushed > 1.0:
                    self._flush(paused_since=time.time() - (self._clock() - t0))
            waited = max(0.0, self._clock() - t0)
            st["paused_s"] += waited
            self.segment_paused_s += waited
            self._dirty = True
            self._flush()
        self._apply(None if mine is None or mine >= self.full_threads else max(1, mine))
        if self._dirty and self._clock() - self._flushed > 1.0:
            self._flush()
        return waited

    def _flush(self, paused_since: float | None = None) -> None:
        self._flushed = self._clock()
        self._dirty = False
        with contextlib.suppress(OSError):
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            _atomic_json(self.stats_path, {**{k: round(v, 3) for k, v in self.stats.items()}, "at": time.time(),
                                           "paused_since": paused_since, "pid": os.getpid()})


def attach_gate(throttle: Any, settings: Any, *, worker: int = 0, workers: int = 1) -> YieldGate | None:
    """Give ``throttle`` the gate of ``settings.yield_dir`` (``None`` and nothing attached when it is unset)."""
    directory = getattr(settings, "yield_dir", None)
    if directory is None:
        return None
    gate = YieldGate(Path(directory), worker=worker, workers=workers,
                     full_threads=int(getattr(settings, "cpu_threads", 0) or 0) or None)
    throttle.gate = gate
    return gate
