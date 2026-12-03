"""Incremental mask reservations: reserve a window ahead of generation instead of ``max_tokens``.

A request is entitled to ``len(prompt) + max_tokens`` mask slots, but most requests stop early
(stop sequence, EOS, client disconnect). Reserving everything up front burns every unused slot
when the request ends (slots are never returned: reuse would leak plaintext differences). With
:class:`WindowedReservation` the gateway reserves the prompt plus ``window`` tokens and extends by
further reservations while generating, so an early stop burns at most one window.

The engine's masked backend calls :meth:`WindowedReservation.ensure` before it takes any row of a
step (in its worker thread), so an extension that fails (store exhausted) raises
:class:`pgw.core.MaskExhaustedError` before any mask of the batch is consumed.

Parts every linear is done with are closed eagerly, at the start of the next token step (the
:meth:`ensure` call for the model's first linear), never mid-step: closing zeroes a part's check
vectors. A long session therefore holds open only the parts it still reads, so it never pins every
slab of an in-memory mask ring (:mod:`pgw.maskstore.ringbuf`) until it ends.

Incremental mode (``chunked=True``; gateway ``mask_reservation = "incremental"``): the same chain with a small,
fixed, public chunk size. Extensions are whole chunks (never clipped to what the request may still use, so their
sizes and the moments the store is asked depend only on the rows taken, never on ``max_tokens``), the next chunk is
reserved ahead in the background, and retired parts are closed (their close commit) on a background thread
instead of inside the token step. The gateway pairs it with an entitlement ledger (:class:`EntitlementLedger`)
that admits a request only when the store can cover every live session's remaining entitlement, so the
on-demand extensions do not run short in normal operation (and fail closed if they ever do).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from pgw.core.errors import MaskExhaustedError, MaskReuseError
from pgw.core.types import LinearId


def _decrypt_ahead() -> bool:
    """``PGW_TRIP_DECRYPT_AHEAD`` (read by the mask store at import)."""
    from pgw.maskstore import store

    return bool(store.TRIP_DECRYPT_AHEAD)

__all__ = ["EntitlementLedger", "SharedLedger", "WindowedReservation", "chunk_entitlement"]


def _decrypt_first_leases(part: Any) -> None:
    """With ``PGW_TRIP_DECRYPT_AHEAD``: start decrypting the first trip lease's ``W r`` chunks of every linear of a
    part the background extension just reserved (``MaskReservation.decrypt_ahead``: nothing handed out, plaintext
    zeroed unless a lease takes it). Without it the first lease of each linear in each part (every
    ``mask_chunk_slots`` tokens in incremental mode) decrypted its chunks on the token's critical path: the leases of
    the current part were created before this part existed, so their own look-ahead could not reach it. Timing
    only (same rows, bytes and checks); errors are left to the lease, which decrypts again and fails closed."""
    ahead = getattr(part, "decrypt_ahead", None)
    keys = getattr(part, "linear_keys", None)
    if ahead is None or not keys or not _decrypt_ahead():
        return
    try:
        for key in keys:
            ahead(key)
    except Exception as exc:  # e.g. the part closed meanwhile; the lease path decides
        log.debug("decrypt-ahead of a new part skipped: %s", type(exc).__name__)


def chunk_entitlement(first: int, cap: int, chunk: int) -> int:
    """Most slots an incremental session can ever reserve: ``first`` plus whole chunks up to ``cap``."""
    first, cap, chunk = int(first), int(cap), int(chunk)
    return first + chunk * max(0, -(-(cap - first) // chunk))


_closer_lock = threading.Lock()
_closer: Any = None


def _close_pool() -> Any:
    """One shared background thread for retired parts' closes (incremental mode)."""
    global _closer
    with _closer_lock:
        if _closer is None:
            from concurrent.futures import ThreadPoolExecutor

            _closer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pgw-mask-retire")
        return _closer


def _ring_of(part: Any) -> Any:
    from pgw.core.ring import RingParams

    r = part.ring
    return RingParams.from_name(r if isinstance(r, str) else r.name)

log = logging.getLogger(__name__)

#: ``fn(slots) -> reservation`` (a :class:`pgw.maskstore.MaskReservation`-like object).
Reserve = Callable[[int], Any]


def _close_quietly(part: Any) -> None:
    try:
        part.close()
    except Exception:  # pragma: no cover - close() burns; never fail a step for it
        log.exception("closing an exhausted mask reservation part failed")


def _proc_start(pid: int) -> str:
    """A process's start time (``/proc/<pid>/stat`` field 22; ``""`` where unavailable): tells a reused pid apart."""
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="ascii") as fh:
            return fh.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return ""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SharedLedger:
    """The entitlement ledgers of several processes over one mask store (``mask_ledger_dir``).

    Every process that reserves from the store for one ``(fingerprint, ring)`` publishes its live sessions'
    outstanding entitlement in its own file (``<dir>/<pid>-<start time>.json``, atomic rename). An admission sums
    the other live processes' files under an exclusive ``flock`` on ``<dir>/.lock`` that it holds across "check the
    stock, reserve the first part, publish", so two processes never both count the same stock. A process's published
    value rises only under that lock (at an admission) and falls at any time (sessions closing): a value read between
    two publications is an upper bound, so admission is conservative, never optimistic. Files of dead processes are
    ignored and removed. Single use of masks does not depend on this (the store's durable cursors enforce it); the
    ledger only keeps a running answer's extensions from finding its stock promised to another process's requests.
    """

    def __init__(self, directory: str | Path, timeout_s: float = 60.0):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.timeout_s = float(timeout_s)
        pid = os.getpid()
        self.own = self.dir / f"{pid}-{_proc_start(pid) or 'x'}.json"
        self._fd: int | None = None
        self._mu = threading.Lock()  # one publication at a time in this process

    def acquire(self) -> None:
        """Take the cross-process admission lock (blocking, bounded by ``timeout_s``)."""
        fd = os.open(self.dir / ".lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
        deadline = time.monotonic() + self.timeout_s
        delay = 0.0005
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    os.close(fd)
                    raise
            if time.monotonic() >= deadline:
                os.close(fd)
                raise MaskExhaustedError("timed out waiting for the shared mask admission lock")
            time.sleep(delay)
            delay = min(2 * delay, 0.02)

    def release(self) -> None:
        """Release :meth:`acquire` (from any thread of this process)."""
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def others(self) -> int:
        """Outstanding slots the other live processes published (files of dead processes are removed)."""
        total = 0
        for f in self.dir.glob("*.json"):
            if f == self.own:
                continue
            try:
                pid_s, start = f.stem.split("-", 1)
                pid = int(pid_s)
            except ValueError:
                continue
            if not _pid_alive(pid) or (start != "x" and _proc_start(pid) not in ("", start)):
                with contextlib.suppress(OSError):
                    f.unlink()
                continue
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                total += max(0, int(json.loads(f.read_text(encoding="utf-8"))["outstanding"]))
        return total

    def publish(self, outstanding: int) -> None:
        """Write this process's outstanding entitlement (atomic replace)."""
        with self._mu:
            tmp = self.own.with_suffix(".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0), 0o600)
            try:
                os.write(fd, json.dumps({"outstanding": int(outstanding)}).encode())
            finally:
                os.close(fd)
            os.replace(tmp, self.own)

    def close(self) -> None:
        """Remove this process's file (its sessions are gone)."""
        with contextlib.suppress(OSError):
            self.own.unlink()


class EntitlementLedger:
    """Admission for incremental reservations (one per model runtime, i.e. per fingerprint and ring).

    An incremental session holds only a chunk or two of masks, but is *entitled* to more (up to its
    chunk-aligned cap). A request is admitted only when the store's available slots cover the remaining
    entitlement of every live session plus the new request's, so a running answer's extensions find slots
    (the guarantee an up-front reservation gave) while nothing beyond what is used is consumed. Only this
    process reserves from the store for this ``(fingerprint, ring)`` (a store is never shared between
    hosts); mask factories only add slots. Stock lost otherwise (retired segments) can still make an
    extension fail: that fails closed (:class:`MaskExhaustedError`, nothing taken; the answer ends with an
    error and its reservation is burned).

    The ledger lives in gateway memory only: a crash loses entitlements, never consumed slots. With ``shared``
    (several processes reserving from one store, :class:`SharedLedger`), the other processes' published entitlements
    count too.
    """

    def __init__(self, shared: SharedLedger | None = None) -> None:
        import weakref

        self._live: weakref.WeakSet[WindowedReservation] = weakref.WeakSet()
        self.refused = 0
        self.shared = shared
        #: ``mask_admission = "overcommit"``: a live session is promised at most this many slots (its next chunk)
        self.per_session_cap: int | None = None

    def outstanding(self) -> int:
        """Slots live sessions may still reserve."""
        total = 0
        for w in list(self._live):
            if w.closed:
                self._live.discard(w)
                continue
            n = w.outstanding
            total += n if self.per_session_cap is None else min(n, self.per_session_cap)
        return total

    def sessions(self) -> list[tuple[int, int, int, int]]:
        """Per live session: ``(an id for the life of the session, slots reserved so far, slots it may still
        reserve, its cap)``, whatever ``per_session_cap`` says (the request-aware mask factory paces itself on what
        the running answers can still take, :mod:`pgw.sdk.maskyield`)."""
        out: list[tuple[int, int, int, int]] = []
        for w in list(self._live):
            if not w.closed:
                out.append((id(w), int(w.slots), int(w.outstanding), int(w.cap)))
        return out

    def outstanding_all(self) -> int:
        """Slots live sessions of this process and (``shared``) of the other processes may still reserve."""
        return self.outstanding() + (self.shared.others() if self.shared is not None else 0)

    def admit(self, available: int, entitled: int) -> bool:
        """True when ``available`` slots cover the live sessions' outstanding entitlement plus ``entitled``
        (with ``shared``: call it while holding :meth:`SharedLedger.acquire`)."""
        ok = int(available) - self.outstanding_all() >= int(entitled)
        if not ok:
            self.refused += 1
        return ok

    def add(self, w: WindowedReservation) -> None:
        self._live.add(w)
        if self.shared is not None:
            w._on_close = self.publish
            self.publish()

    def publish(self) -> None:
        """Publish this process's outstanding entitlement (``shared`` only)."""
        if self.shared is None:
            return
        try:
            self.shared.publish(self.outstanding())
        except OSError:  # pragma: no cover - a stale (higher) value only makes the others more conservative
            log.warning("could not publish the mask entitlement ledger", exc_info=True)

    def __len__(self) -> int:
        return sum(1 for w in list(self._live) if not w.closed)


class WindowedReservation:
    """A growing chain of mask reservations presented to the engine as one session.

    Rows of every linear are handed out in order across the chained reservations. Each part keeps
    its own extents (and Freivalds vectors); :meth:`rows_until_boundary` never crosses a part, so
    the engine splits calls exactly as it does at segment boundaries.

    Args:
        first: The initial reservation (prompt + first window).
        reserve: Makes a further reservation of ``n`` slots (blocking; runs in a worker thread).
        cap: Total slots the request may use (``len(prompt) + max_tokens``).
        window: Slots added per extension.
        ahead: Reserve the next window in a background thread once fewer than ``window / 2`` reserved
            rows are left (at the start of a step), so a fail-fast extension (in-memory mask ring)
            rarely has to happen inside a batch step.
        public: Public schedule (strict speculation with ``spec_mask_rows``, L3): the store is asked for
            slots only by :meth:`charge_to`, whose targets depend on public quantities alone (prompt length,
            pass index), never on how many rows were taken. :meth:`ensure` then never extends (a step that
            would need more than the charged slots fails closed), the ahead reservation is started from
            :meth:`charge_to` (charged minus reserved slots, public), and no part is retired before
            :meth:`close` (when a part runs out depends on the drafts; closing it early frees store or ring
            capacity at a data-dependent time).
        chunked: Incremental mode: ``window`` is a fixed chunk; on-demand extensions are whole chunks
            (``chunk * ceil(missing / chunk)``, at most up to ``cap``, which the gateway sets to the chunk-aligned
            entitlement, :func:`chunk_entitlement`), and retired parts are closed on a background thread
            (:meth:`close` waits for those closes).
    """

    def __init__(self, first: Any, reserve: Reserve, *, cap: int, window: int, ahead: bool = False,
                 public: bool = False, chunked: bool = False):
        if window < 1:
            raise ValueError("window must be >= 1")
        self._parts: list[Any] = [first]
        self._reserve = reserve
        self.cap = int(cap)
        self.window = int(window)
        self._lock = threading.Lock()
        self._closed = False
        self.extensions = 0
        #: linear key -> index of the part its rows currently come from (parts are used in order,
        #: so earlier, exhausted parts are never scanned again: per-call cost stays flat).
        self._cur: dict[str, int] = {}
        self.ring = getattr(first, "ring", None)
        self.fingerprint = getattr(first, "fingerprint", None)
        keys = getattr(first, "linear_keys", None)
        #: The first linear of a forward pass: its ensure() marks the start of a token step.
        self._step_key: str | None = keys[0] if keys else None
        #: Parts before this index are closed (retired).
        self._live = 0
        self.retired = 0
        self.ahead = bool(ahead)
        self._pending = 0  #: slots being reserved ahead in the background
        self._ahead_thread: threading.Thread | None = None
        self.ahead_reservations = 0
        self.public = bool(public)
        #: Public mode: the highest charge target so far (slots the schedule entitles the session to).
        self.charged = 0
        #: linear key -> the current part's native trip lease (``PGW_TRIP_NATIVE``; see :meth:`trip_lease`).
        self.trip_leases: dict[str, Any] = {}
        #: linear key -> the arguments of its last :meth:`lease_ahead` that found no next part yet
        self._lease_wait: dict[str, tuple[Any, ...]] = {}
        self.chunked = bool(chunked)
        #: chunked mode: background closes of retired parts (joined by :meth:`close`)
        self._retiring: list[Any] = []
        #: called after :meth:`close` (the shared entitlement ledger's publication)
        self._on_close: Callable[[], None] | None = None

    def __repr__(self) -> str:
        return f"WindowedReservation(parts={len(self._parts)}, slots={self.slots}, cap={self.cap})"

    # ---- introspection ------------------------------------------------------------------------
    @property
    def slots(self) -> int:
        """Slots reserved so far (all parts)."""
        return sum(int(p.slots) for p in self._parts)

    @property
    def closed(self) -> bool:
        """True after :meth:`close`."""
        return self._closed

    @property
    def outstanding(self) -> int:
        """Slots this session may still ask the store for (``cap`` minus reserved and in-flight; 0 once closed)."""
        if self._closed:
            return 0
        return max(0, self.cap - self.slots - self._pending)

    @property
    def parts(self) -> tuple[Any, ...]:
        """The chained reservations."""
        return tuple(self._parts)

    @staticmethod
    def _k(lid: LinearId | str) -> str:
        return lid if type(lid) is str else lid.key if type(lid) is LinearId else str(lid)

    def _current_index(self, lid: LinearId | str) -> int:
        key = self._k(lid)
        parts = self._parts
        i = self._cur.get(key, 0)
        last = len(parts) - 1
        while i < last and int(parts[i].remaining(lid)) <= 0:
            i += 1
        self._cur[key] = i
        return i

    def _current(self, lid: LinearId | str) -> Any:
        return self._parts[self._current_index(lid)]

    def _reserved_left(self, lid: LinearId | str, limit: int | None = None) -> int:
        """Rows of ``lid`` reserved and not yet taken; with ``limit``, the sum may stop early once it
        reaches ``limit`` (a value ``>= limit`` then only says "at least ``limit``")."""
        i = self._current_index(lid)
        if limit is None:
            return sum(int(p.remaining(lid)) for p in self._parts[i:])
        total = 0
        for p in self._parts[i:]:
            total += int(p.remaining(lid))
            if total >= limit:
                break
        return total

    # ---- engine interface ----------------------------------------------------------------------
    def remaining(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` this session may still use (reserved or reservable up to ``cap``)."""
        with self._lock:
            return self._reserved_left(lid) + max(0, self.cap - self.slots)

    def reserved_rows(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` already reserved and not yet taken (no store extension needed for them)."""
        with self._lock:
            return self._reserved_left(lid)

    def taken(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` already taken."""
        with self._lock:
            return sum(int(p.taken(lid)) for p in self._parts)

    def ensure(self, lid: LinearId | str, rows: int) -> None:
        """Make sure ``rows`` rows of ``lid`` are reserved, extending by windows if needed.

        Raises:
            MaskExhaustedError: the cap is reached or the store has no slots left (nothing taken).
            MaskReuseError: the reservation is closed.
        """
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            if self.public:  # slots come from charge_to only (public schedule)
                have = self._reserved_left(lid)
                if have < rows:
                    raise MaskExhaustedError(
                        "session mask reservation exhausted (public schedule)",
                        details={"linear": str(lid), "needed": rows, "remaining": have},
                    )
                return
            step_start = self._step_key is not None and self._k(lid) == self._step_key
            if step_start:
                self._retire_locked()
            # the decode hot path: both decisions below only need to know whether ``have`` reaches
            # ``rows + max(1, window // 2)``, so the per-part sum stops there (same decisions)
            have = self._reserved_left(lid, rows + max(1, self.window // 2))
            if have >= rows:
                if step_start and self.ahead and have - rows < max(1, self.window // 2):
                    self._start_ahead_locked()
                return
            pending = self._ahead_thread
        if pending is not None:  # a background extension is in flight: use it (one bounded reserve call)
            pending.join()
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            have = self._reserved_left(lid)
            if have >= rows:
                return
            # Slots a background extension is still reserving count against the cap too (only one
            # thread calls ensure() per session today, so _pending is 0 here; this keeps it exact).
            room = self.cap - self.slots - self._pending
            missing = rows - have
            if missing > room:
                raise MaskExhaustedError(
                    "session mask reservation exhausted",
                    details={"linear": str(lid), "needed": rows, "remaining": have + room},
                )
            if self.chunked:  # whole chunks: the size depends on the rows taken only
                n = min(room, self.window * -(-missing // self.window))
            else:
                n = min(room, max(missing, self.window))
            part = self._reserve(n)
            self._parts.append(part)
            self.extensions += 1
            log.debug("extended mask reservation by %d slots (%d parts)", n, len(self._parts))

    def charge_to(self, target: int) -> None:
        """Public schedule: make the session hold at least ``min(target, cap)`` slots in total.

        Extends by whole windows (``max(window, missing)``, at most up to ``cap``), where ``missing`` is the
        target minus the slots reserved so far: both are public, so when the store is asked and for how much
        never depends on how many rows were taken. With ``ahead``, the next window is reserved in the
        background once the reserved slots exceed the target by less than half a window (also public).

        Raises:
            MaskExhaustedError: the store has no slots left. MaskReuseError: the reservation is closed.
        """
        target = min(int(target), self.cap)
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            self.charged = max(self.charged, target)
            if self.slots >= target:
                if self.ahead and self.slots - target < max(1, self.window // 2):
                    self._start_ahead_locked()
                return
            pending = self._ahead_thread
        if pending is not None:
            pending.join()
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            missing = target - self.slots
            if missing <= 0:
                return
            room = self.cap - self.slots - self._pending
            if self.chunked:
                n = min(room, self.window * -(-missing // self.window))
            else:
                n = min(room, max(missing, self.window))
            part = self._reserve(n)
            self._parts.append(part)
            self.extensions += 1
            log.debug("charged mask reservation to %d slots (%d parts)", self.slots, len(self._parts))

    def _start_ahead_locked(self) -> None:
        room = self.cap - self.slots - self._pending
        if self._ahead_thread is not None or room <= 0:
            return
        n = min(room, self.window)
        self._pending = n

        def run() -> None:
            part = None
            try:
                part = self._reserve(n)
            except Exception as exc:  # the step's own (synchronous) extension reports exhaustion
                log.debug("background mask extension failed: %s", getattr(exc, "message", type(exc).__name__))
            added = None
            with self._lock:
                self._pending = 0
                self._ahead_thread = None
                if part is not None and not self._closed:
                    self._parts.append(part)
                    self.extensions += 1
                    self.ahead_reservations += 1
                    added, part = part, None
            if part is not None:  # the session closed meanwhile: burn it
                part.close()
            if added is not None:
                _decrypt_first_leases(added)
                self._lease_ahead_part(added)

        t = threading.Thread(target=run, name="pgw-mask-ahead", daemon=True)
        self._ahead_thread = t
        t.start()

    def _retire_locked(self) -> None:
        """Close leading parts (never the last) whose every linear is fully taken; chained parts retire
        their own exhausted pieces. Called only at the start of a token step (see module docstring)."""
        parts = self._parts
        last = len(parts) - 1
        while self._live < last:
            p = parts[self._live]
            keys = getattr(p, "linear_keys", None)
            if not keys or any(int(p.remaining(k)) > 0 for k in keys):
                break
            if self.chunked:
                # every row of the part is taken: its close (zeroing, the durable close record) runs off the
                # token step; close() joins it. The part is never read again (cursors moved past it).
                self._retiring = [f for f in self._retiring if not f.done()]
                self._retiring.append(_close_pool().submit(_close_quietly, p))
            else:
                _close_quietly(p)
            self._live += 1
            self.retired += 1
        p = parts[min(self._live, last)]
        retire = getattr(p, "retire_exhausted", None)
        if retire is not None:
            retire()

    def rows_until_boundary(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` left in the current part's current extent."""
        with self._lock:
            return int(self._current(lid).rows_until_boundary(lid))

    def take(self, lid: LinearId | str, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Next ``rows`` masks of ``lid`` (must not cross a boundary; see :meth:`rows_until_boundary`)."""
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            part = self._current(lid)
        return part.take(lid, rows)  # type: ignore[no-any-return]

    take_checked_verify = True

    def take_checked(self, lid: LinearId | str, max_rows: int, checks: bool, verify: Any = None) -> Any:
        """``MaskReservation.take_checked`` of the current part (never crosses a part); ``verify``
        (with ``checks``) sees the part's checks before any row is taken."""
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            part = self._current(lid)
        fn = getattr(part, "take_checked", None)
        if fn is not None:
            if verify is not None:
                from pgw.maskstore.tiered import _take_verified

                return _take_verified(part, lid, max_rows, checks, verify)
            return fn(lid, max_rows, checks)
        rows = min(int(max_rows), int(part.rows_until_boundary(lid)))
        if rows <= 0:
            raise MaskExhaustedError("mask reservation has no rows left", details={"linear": str(lid)})
        chk = (None, *self._part_checks_u64(part, lid)) if checks else None
        if verify is not None and chk is not None:
            verify(chk)
        r, wr = part.take(lid, rows)
        return rows, r, wr, chk

    def take_claim(self, lid: LinearId | str, max_rows: int, checks: bool, verify: Any = None) -> Any:
        """``MaskReservation.take_claim`` of the current part (the part :meth:`take_checked` would take from,
        never crossing it): ``(rows, claim, checks)`` with the rows claimed in this call's order and derived
        later, or ``None`` (nothing changed) when the part does not offer it."""
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            part = self._current(lid)
        fn = getattr(part, "take_claim", None)
        if fn is None or (verify is not None and getattr(part, "take_checked_verify", False) is not True):
            return None
        return fn(lid, max_rows, checks, verify)

    # ---- native trip leases (PGW_TRIP_NATIVE) -----------------------------------------------------
    @property
    def trip_step_key(self) -> str | None:
        """The linear whose every trip goes through :meth:`trip_lease` (and so :meth:`ensure`): the
        step-start linear, whose ``ensure`` retires parts and starts the ahead reservation. ``None`` in
        public mode (``ensure`` has no side effects there)."""
        return None if self.public else self._step_key

    def trip_lease(self, lid: LinearId | str, rows: int, verify: Any = None, wnorm: float = 0.0, *,
                   prime_ok: bool = False, tag: Any = None) -> Any:
        """:meth:`ensure` (exactly as before a take), then the current part's native trip lease
        (``MaskReservation.trip_lease``), cached in :attr:`trip_leases`; ``None``: the ordinary path.

        With ``PGW_TRIP_DECRYPT_AHEAD``, a lease that covers the rest of its part starts decrypting the
        next part's first chunk of the linear (rows this session already reserved; nothing handed out)."""
        self.ensure(lid, rows)
        with self._lock:
            if self._closed:
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            i = self._current_index(lid)
            part = self._parts[i]
            nxt = self._parts[i + 1] if i + 1 < len(self._parts) else None
        fn = getattr(part, "trip_lease", None)
        if fn is None:
            lease = None
        elif tag is not None:
            lease = fn(lid, rows, verify, wnorm, strict=False, prime_ok=prime_ok, tag=tag)
        else:
            lease = fn(lid, rows, verify, wnorm, strict=False, prime_ok=prime_ok)
        key = self._k(lid)
        if lease is None:
            self.trip_leases.pop(key, None)
        else:
            self.trip_leases[key] = lease
            ahead = getattr(nxt, "decrypt_ahead", None) if nxt is not None and _decrypt_ahead() else None
            if ahead is not None and int(lease.left) >= int(part.remaining(lid)):
                ahead(lid)
        return lease

    def lease_ahead(self, lid: LinearId | str, rows: int, verify: Any = None, wnorm: float = 0.0, *,
                    prime_ok: bool = False, tag: Any = None, force: bool = False, step: int = 0) -> int:
        """``MaskReservation.lease_ahead`` (``PGW_TRIP_LEASE_AHEAD``) of the current part, or of the next part
        already reserved when the attached lease covers the rest of the current one. Never reserves (no
        :meth:`ensure`, no extension): the lease covers rows this session already holds, so the admission
        accounting is unchanged; a lease prepared ahead hands out nothing until :meth:`trip_lease` attaches it."""
        key = self._k(lid)
        with self._lock:
            if self._closed:
                return 0
            i = self._current_index(lid)
            parts = self._parts[i:i + 2]
            self._lease_wait.pop(key, None)
        for part in parts:
            fn = getattr(part, "lease_ahead", None)
            if fn is None:
                return 0
            if force or step:  # the pass-gap preparation (the caller's own thread; same rules)
                got = int(fn(lid, rows, verify, wnorm, prime_ok=prime_ok, tag=tag, force=force, step=step))
            else:
                got = int(fn(lid, rows, verify, wnorm, prime_ok=prime_ok, tag=tag))
            if got != -1:
                return got
            step = 0  # the next part has no attached lease: its first lease starts at its first row
        if len(parts) == 1 and not force:
            # the next part is not reserved yet: its first lease is prepared when the part arrives (the
            # background extension, :meth:`_lease_ahead_part`), never by reserving here
            with self._lock:
                if not self._closed:
                    self._lease_wait[key] = (lid, rows, verify, wnorm, prime_ok, tag)
        return 0

    def _lease_ahead_part(self, part: Any) -> None:
        """Prepare the first lease of a part the background extension just added, for every linear whose
        attached lease reaches the end of the part before (:meth:`lease_ahead` found no next part). Runs on the
        extension's thread, after the part's chunks were queued for decryption ahead; timing only."""
        with self._lock:
            if self._closed or not self._lease_wait:
                return
            waiting = list(self._lease_wait.values())
            self._lease_wait.clear()
        fn = getattr(part, "lease_ahead", None)
        if fn is None:
            return
        for lid, rows, verify, wnorm, prime_ok, tag in waiting:
            try:
                fn(lid, rows, verify, wnorm, prime_ok=prime_ok, tag=tag)
            except Exception as exc:  # e.g. the part closed meanwhile; the lease path decides
                log.debug("lease ahead of a new part skipped: %s", type(exc).__name__)
                return

    def prefetch(self, lid: LinearId | str, rows: int) -> int:
        """``MaskReservation.prefetch`` of the current part (never another part, never an extension)."""
        with self._lock:
            if self._closed:
                return 0
            part = self._current(lid)
        fn = getattr(part, "prefetch", None)
        return 0 if fn is None else int(fn(lid, rows))

    def checks_compact(self, lid: LinearId | str) -> Any:
        """``MaskReservation.checks_compact`` of the current part (token ``None`` if it has none)."""
        with self._lock:
            part = self._current(lid)
        fn = getattr(part, "checks_compact", None)
        if fn is not None:
            return fn(lid)
        return (None, *self._part_checks_u64(part, lid))

    @staticmethod
    def _part_checks_u64(part: Any, lid: LinearId | str) -> Any:
        fn = getattr(part, "checks_u64", None)
        if fn is not None:
            return fn(lid)
        from pgw.core.freivalds import checks_to_u64

        u, uw = part.checks(lid)
        return checks_to_u64(u, uw, part.ring if hasattr(part.ring, "mask") else _ring_of(part))

    def checks(self, lid: LinearId | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Freivalds vectors of the extent the next :meth:`take` of ``lid`` reads from."""
        with self._lock:
            part = self._current(lid)
        return part.checks(lid)  # type: ignore[no-any-return]

    def checks_u64(self, lid: LinearId | str) -> Any:
        """Read-only uint64 views of the current extent's check vectors (see ``MaskReservation``)."""
        with self._lock:
            part = self._current(lid)
        return self._part_checks_u64(part, lid)

    # ---- lifecycle --------------------------------------------------------------------------------
    def close(self) -> None:
        """Close every part (burning unused rows; idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            parts = list(self._parts)
            pending = self._ahead_thread
        if pending is not None:
            pending.join()  # its result is burned by the thread itself (closed)
        for f in self._retiring:  # background closes of retired parts (chunked mode; _close_quietly logs)
            f.result()
        errors: list[BaseException] = []
        for p in parts:
            try:
                p.close()
            except Exception as exc:  # close the others regardless
                errors.append(exc)
        cb = self._on_close
        if cb is not None:  # the shared ledger's publication (this session's entitlement is now 0)
            try:
                cb()
            except Exception:  # pragma: no cover - defensive
                log.exception("mask ledger publication after close failed")
        if errors:
            raise errors[0]

    def __enter__(self) -> WindowedReservation:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
