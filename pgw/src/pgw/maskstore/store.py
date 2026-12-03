"""Mask store API: segment writing (factory side), reservation and consumption (gateway side).

Single use is the one property that must never fail (SPEC.md 3.3 and 7.5). It is enforced by:

1. **Durable cursor before use.** :meth:`MaskStore.reserve` advances per-segment cursors and the
   global generation in one ``BEGIN IMMEDIATE`` transaction with ``synchronous=FULL`` (fsync), and
   only then decrypts anything for the caller. A crash loses masks but never reuses them.
2. **Serialisation.** An in-process lock plus an inter-process ``flock`` on ``<root>/.lock``
   serialise every consuming operation across gateway workers; SQLite's write lock is a second line.
3. **Rollback detection.** The generation and consumed totals are mirrored to an HMAC-chained
   journal and optionally a monotonic counter (file / TPM / HSM), see :mod:`pgw.maskstore.counters`.
   Segment rows and the meta record are HMAC-authenticated, and ``consumed_total`` must equal the
   sum of all cursors, so editing or replaying single rows is detected too.
4. **Seed uniqueness forever.** ``segment_id`` and ``SHA-256(seed)`` are UNIQUE across the whole
   history of the store; importing or writing the same segment twice is refused with
   :class:`MaskReuseError`.
5. **In-order hand-out.** A :class:`MaskReservation` hands out rows strictly in order per linear,
   never returns rows to the pool, and zeroises its buffers on :meth:`MaskReservation.close`.
"""

from __future__ import annotations

import base64
import collections
import contextlib
import errno
import fcntl
import hmac
import logging
import os
import shutil
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import torch

from pgw.core import native
from pgw.core.errors import ConfigError, MaskExhaustedError, MaskReuseError, MaskStoreError, PGWError, ShapeError
from pgw.core.fingerprint import short_fingerprint, validate_fingerprint
from pgw.core.freivalds import CHECK_FIELD_P31, P31
from pgw.core.packing import pack_ring, unpack_ring
from pgw.core.prng import SEED_BYTES, SeedExpander, max_stream_rows
from pgw.core.ring import RingParams
from pgw.core.settings import ring_from_setting
from pgw.core.types import LinearId, LinearSpec
from pgw.maskstore.config import MaskStoreSettings
from pgw.maskstore.counters import (
    FileMonotonicCounter,
    GenerationJournal,
    MonotonicCounter,
    ProviderCounter,
    TpmNvCounter,
    fsync_dir,
)
from pgw.maskstore.format import (
    DEK_BYTES,
    FUSED2_SCHEDULE,
    MAX_CHUNK_BYTES,
    NONCE_PREFIX_BYTES,
    SEGMENT_SUFFIX,
    SegmentFile,
    SegmentHeader,
    SegmentLayout,
    SegmentLinear,
    auto_chunk_slots,
    chunk_aad,
    chunk_cache_bytes,
    chunk_nonce,
    encode_header,
    seed_hash,
)
from pgw.maskstore.keys import KeyProvider, RecipientKeyPair, WrappedKey
from pgw.maskstore.partner import TrustedPartners, read_signature
from pgw.maskstore.segment_io import RawSegmentWriter, crypto_erase, partial_in_use, wipe_and_unlink
from pgw.maskstore.state import (
    ON_DISK,
    SCHEMA_VERSION,
    SELECT_SEGMENTS,
    SegmentRow,
    SegmentStatus,
    connect,
    meta_message,
    segment_message,
)

__all__ = [
    "IntegrityReport",
    "Inventory",
    "LowWaterListener",
    "MaskReservation",
    "MaskStore",
    "SegmentWriter",
    "SlotExtent",
]

log = logging.getLogger(__name__)



def _owner_host() -> str:
    """Identity of this host *and PID namespace* recorded with every reservation.

    Liveness checks by pid are only meaningful inside one PID namespace: two containers of one
    pod share the hostname but not their pids (both may be pid 1). Reservations made in another
    namespace are therefore treated as foreign (they only expire by ``lease_timeout_s``).
    """
    host = socket.gethostname()
    try:
        ns = os.readlink("/proc/self/ns/pid")
    except OSError:
        return host
    return f"{host}|{ns}"


_HOST = _owner_host()
_PART_MAX_AGE_S = 3600.0
_MAX_SLOTS_PER_SEGMENT = 1 << 24


def check_segment_slots(slots: int, in_features: Sequence[int]) -> None:
    """Refuse segment sizes whose ``r`` streams exceed the PRNG's addressable range.

    ``r`` rows of a linear are read from one ChaCha20 stream by seeking (``ring_uniform_rows``),
    which addresses at most :data:`pgw.core.prng.MAX_STREAM_BYTES`; a larger segment would fail
    only deep into generation (or when a partner segment is consumed).
    """
    limit = min((max_stream_rows(int(n)) for n in in_features), default=_MAX_SLOTS_PER_SEGMENT)
    if slots > limit:
        raise ConfigError(
            f"segment of {slots} slots exceeds the PRNG stream range for in_features={max(in_features)} "
            f"(max {limit} slots per segment)",
            details={"slots": slots, "max_slots": limit},
        )


#: Name suffix of crypto-erased segment files awaiting their background wipe.
_SHRED_SUFFIX = ".shred"


#: Ids of reservations that are open in *this process*, across every :class:`MaskStore` instance.
#: Stale-lease detection consults it, so a second store object on the same root (gateway and
#: factory in one process, or a short-lived admin call) can never close or shred the segment of a
#: reservation another object is still reading.
_LIVE_RESERVATIONS: set[str] = set()
_LIVE_LOCK = threading.Lock()


def _live_add(rid: str) -> None:
    with _LIVE_LOCK:
        _LIVE_RESERVATIONS.add(rid)


def _live_discard(rid: str) -> None:
    with _LIVE_LOCK:
        _LIVE_RESERVATIONS.discard(rid)


def _is_live(rid: str) -> bool:
    with _LIVE_LOCK:
        return rid in _LIVE_RESERVATIONS


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ring_name(ring: RingParams | str) -> str:
    return ring_from_setting(ring).name


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass(frozen=True)
class SlotExtent:
    """A contiguous run of slots ``[start, start + count)`` inside one segment."""

    segment_id: str
    start: int
    count: int


@dataclass(frozen=True)
class Inventory:
    """Availability for one ``(fingerprint, ring)``."""

    fingerprint: str
    ring: str
    segments: int
    slots_total: int
    slots_available: int
    bytes_on_disk: int


@dataclass
class IntegrityReport:
    """Result of :meth:`MaskStore.verify_integrity` (problems that were repaired or tolerated)."""

    generation: int = 0
    consumed_total: int = 0
    segments_checked: int = 0
    resynced_witnesses: list[str] = field(default_factory=list)
    missing_segments: list[str] = field(default_factory=list)
    quarantined_segments: list[str] = field(default_factory=list)
    orphan_files: list[str] = field(default_factory=list)
    stale_reservations: int = 0
    warnings: list[str] = field(default_factory=list)


#: Called with the inventory when available slots drop below ``low_water_slots``.
LowWaterListener = Callable[[Inventory], None]


def _zero_array(a: np.ndarray | torch.Tensor) -> None:
    """Zero a secret-derived array in place with one single-threaded ``memset``-like fill.

    ``torch.Tensor.zero_`` parallelises over OpenMP threads above ~32k elements; on a busy host the
    thread hand-off costs milliseconds per call (a 7B reservation's ``close`` spent >100 ms there).
    """
    n = a.numpy() if isinstance(a, torch.Tensor) else a
    if n.size:
        if not n.flags.writeable:  # read-only views handed to callers; the owner may zero them
            n.flags.writeable = True
        n.fill(0)


class _CheckEntry:
    """Freivalds vectors of one (segment, linear): ``u``/``uW`` int64 tensors plus the compact form."""

    __slots__ = ("compact", "refs", "token", "u", "uw")

    def __init__(self, token: tuple[str, str], u: torch.Tensor, uw: torch.Tensor):
        self.token = token
        self.u = u
        self.uw = uw
        self.compact: tuple[tuple[str, str], np.ndarray, np.ndarray] | None = None
        self.refs = 0

    def wipe(self) -> None:
        _zero_array(self.u)
        _zero_array(self.uw)
        if self.compact is not None:
            _zero_array(self.compact[1])
            _zero_array(self.compact[2])
            self.compact = None


class _SharedChecks:
    """Freivalds vectors shared by every open reservation of one segment (in this process).

    ``u`` and ``uW`` depend only on the segment (its seed and model) and the linear, never on the
    slot, so N concurrent sessions reading one segment need one copy, not N: for a 7B model that is
    ~50 MB and ~30 ms of derivation per session saved. Entries are keyed by the segment id *and* the
    hash of its seed (plus fingerprint and ring), so two segments can never share vectors by
    accident. An entry is reference-counted by the reservations that read it and zeroed when the
    last of them closes (the same lifetime rule as before, per segment instead of per session).
    """

    def __init__(self) -> None:
        # Re-entrant: ``MaskReservation.__del__`` -> ``close`` -> :meth:`release` can run from a gc pass
        # triggered by an allocation inside one of this registry's critical sections (same thread);
        # a plain Lock would deadlock there.
        self._lock = threading.RLock()
        self._d: dict[tuple[str, ...], _CheckEntry] = {}

    def acquire(self, skey: tuple[str, ...], build: Callable[[], tuple[torch.Tensor, torch.Tensor]],
                token: tuple[str, str]) -> _CheckEntry:
        """The entry for ``skey`` with one more reference (``build`` runs outside the lock)."""
        with self._lock:
            hit = self._d.get(skey)
            if hit is not None:
                hit.refs += 1
                return hit
        u, uw = build()
        with self._lock:
            hit = self._d.get(skey)
            if hit is None:
                hit = self._d[skey] = _CheckEntry(token, u, uw)
                u = uw = None  # type: ignore[assignment]
            hit.refs += 1
        if u is not None:  # another reservation built it first: drop our copy
            _zero_array(u)
            _zero_array(uw)
        return hit

    def compact(self, e: _CheckEntry, k: int) -> tuple[tuple[str, str], np.ndarray, np.ndarray]:
        with self._lock:
            if e.compact is None:
                dt = np.uint32 if k <= 32 else np.uint64
                un = e.u.numpy().astype(dt)
                uwn = e.uw.numpy().astype(dt)
                un.flags.writeable = False
                uwn.flags.writeable = False
                e.compact = (e.token, un, uwn)
            return e.compact

    def release(self, skey: tuple[str, ...]) -> None:
        with self._lock:
            e = self._d.get(skey)
            if e is None:  # pragma: no cover - defensive
                return
            e.refs -= 1
            if e.refs > 0:
                return
            del self._d[skey]
        e.wipe()

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)


#: Process-wide registry (reservations of every store object and of the in-memory ring share it).
_SHARED_CHECKS = _SharedChecks()


# =================================================================================================
# Reservation
# =================================================================================================
class _Extent:
    """Runtime state of one extent of a reservation (an open, keyed segment file)."""

    def __init__(self, ext: SlotExtent, seg: SegmentFile, first_row: int):
        self.ext = ext
        self.seg = seg
        self.first_row = first_row  #: reservation-global index of the extent's first row
        self.end_row = first_row + ext.count
        #: Header index of every linear of this extent's segment (segments may list different linears).
        self.li: dict[str, int] = {lin.id: i for i, lin in enumerate(seg.header.linears)}
        self._secrets: bytearray | None = None
        self.seed: bytes | None = None
        self._uw_views: list[memoryview] = []
        self._seed_id: str | None = None

    def secrets(self) -> tuple[bytes, list[memoryview]]:
        if self._secrets is None:
            self._secrets = _decrypt_buf(self.seg, self.seg.layout.secrets_chunk())
            self.seed, self._uw_views = self.seg.layout.secrets_split(self._secrets)
        assert self.seed is not None
        return self.seed, self._uw_views

    def seed_id(self) -> str:
        """``seed_hash`` of the segment seed (keys the shared Freivalds vectors)."""
        if self._seed_id is None:
            seed, _ = self.secrets()
            self._seed_id = seed_hash(bytes(seed))
        return self._seed_id

    def wipe(self) -> None:
        self._uw_views = []
        if self._secrets is not None:
            _zero(self._secrets)  # in place (views into it see zeros); never a Python byte loop
            self._secrets = None
        self.seed = None
        self.seg.close()


class _Stage:
    """Rows ``[start, start + len(r))`` of one linear, derived ahead of its cursor (one extent only).

    ``pos`` rows were handed out (and zeroed here); the rest are the linear's next rows."""

    __slots__ = ("ei", "pos", "r", "start", "wr")

    def __init__(self, ei: int, start: int, r: np.ndarray, wr: np.ndarray):
        self.ei = ei
        self.start = start
        self.r = r
        self.wr = wr
        self.pos = 0

    @property
    def left(self) -> int:
        return int(self.r.shape[0]) - self.pos

    @property
    def nbytes(self) -> int:
        return int(self.r.nbytes + self.wr.nbytes)

    def wipe(self) -> None:
        self.r.fill(0)
        self.wr.fill(0)


class MaskReservation:
    """Slots exclusively owned by one generation session.

    Slots are already marked consumed in durable state when the reservation is created. Rows are
    handed out strictly in order: ``take(lid, T)`` returns the next ``T`` rows for linear ``lid``;
    each linear has its own cursor (every token position consumes one row of every linear).
    Unused rows are destroyed on :meth:`close` (never returned to the pool). :meth:`prefetch` may
    derive a linear's next rows ahead of :meth:`take` (same rows, same order; zeroed on close).

    Not created directly; use :meth:`MaskStore.reserve`. Thread-safe.
    """

    def __init__(
        self,
        store: MaskStore | None,
        reservation_id: str,
        session_id: str,
        fingerprint: str,
        ring: RingParams,
        extents: Sequence[tuple[SlotExtent, SegmentFile]],
    ):
        if not extents:
            raise MaskStoreError("reservation without extents")
        self.id = reservation_id
        self.session_id = session_id
        self.fingerprint = fingerprint
        self.ring = ring
        self._store = store
        self._lock = threading.Lock()
        self._closed = False
        self._extents: list[_Extent] = []
        row = 0
        for ext, seg in extents:
            self._extents.append(_Extent(ext, seg, row))
            row += ext.count
        self._slots = row
        h0 = self._extents[0].seg.header
        # Segments may list different linears (a factory with skip_linear_kinds writes only some): the
        # reservation covers the linears every extent has (taking any other raises), each extent reads a
        # linear at its own header index (_Extent.li).
        lin0 = {lin.id: lin for lin in h0.linears}
        common = set(lin0)
        #: Mask schedule of the segments (``None``: standard; ``"fused2"``: pair-mask segments).
        self.schedule: str | None = h0.schedule
        for e in self._extents[1:]:
            h = e.seg.header
            if h.fingerprint != h0.fingerprint or h.ring != h0.ring or h.schedule != h0.schedule:
                raise MaskStoreError("segments of one reservation disagree on model, ring or linears")
            hl = {lin.id: lin for lin in h.linears}
            if any(hl[k] != lin0[k] for k in common & set(hl)):
                raise MaskStoreError("segments of one reservation disagree on model, ring or linears")
            common &= set(hl)
        if not common:
            raise MaskStoreError("segments of one reservation have no linear in common")
        self._linears: dict[str, tuple[int, SegmentLinear]] = {
            lin.id: (i, lin) for i, lin in enumerate(h0.linears) if lin.id in common}
        if h0.fingerprint != fingerprint or h0.ring != ring.name:
            raise MaskStoreError("segment header does not match the reserved fingerprint/ring")
        self._checks = h0.checks
        self._cursor: dict[str, int] = dict.fromkeys(self._linears, 0)
        # (extent index, linear key) -> (chunk index, packed plaintext)
        self._chunk_cache: dict[tuple[int, str], tuple[int, bytearray]] = {}
        # (extent index, linear key) -> shared Freivalds vectors (one copy per segment, see _SharedChecks)
        self._uw_cache: dict[tuple[int, str], _CheckEntry] = {}
        self._uw_keys: dict[tuple[int, str], tuple[str, ...]] = {}
        # (extent index, linear key) -> ChaCha20 key of that extent's "r" stream (HKDF once, not per take)
        self._rkey_cache: dict[tuple[int, str], bytearray] = {}
        # linear key -> index of the extent its cursor is in (cursors only move forward)
        self._cur_ext: dict[str, int] = dict.fromkeys(self._linears, 0)
        # linear key -> rows derived ahead by prefetch() (the next rows of that linear, in order)
        self._stage: dict[str, _Stage] = {}
        self._staged_bytes = 0
        #: Staged rows that were never handed out when the reservation closed (zeroed, burned).
        self.staged_burned = 0
        #: linear key -> attached native trip lease (``PGW_TRIP_NATIVE``, :meth:`trip_lease`): while
        #: attached, the linear's cursor is the lease's (``lease.cursor``), see :meth:`_cur_locked`.
        self._lease: dict[str, Any] = {}
        #: (extent index, linear key) -> the chunks of ``W r`` the linear's next trip lease will take,
        #: decrypted ahead on the helper thread (:data:`TRIP_DECRYPT_AHEAD`); zeroed unless a lease takes them.
        self._ahead: dict[tuple[int, str], tuple[int, Any]] = {}  # (first chunk, future of {chunk: buf})
        #: The gateway's per-linear lease cache (``MaskedBackend``'s native per-trip path reads it).
        self.trip_leases = self._lease
        #: linear key -> ``(lease, tag, post)``: the next trip lease, prepared ahead (:meth:`lease_ahead`),
        #: unattached (hands out nothing until :meth:`trip_lease` attaches it at its first row).
        self._next: dict[str, tuple[Any, Any, tuple[int, int, int]]] = {}
        #: Leases prepared ahead / attached from ahead (statistics).
        self.leases_ahead = 0
        self.leases_ahead_used = 0
        #: :class:`MaskClaim` derivations running now (:meth:`take_claim`): :meth:`close` waits for them.
        self._claims_busy = 0
        self._claims_idle = threading.Condition(self._lock)

    def __repr__(self) -> str:
        return (
            f"MaskReservation(id={self.id[:8]}, fp={short_fingerprint(self.fingerprint)}, ring={self.ring.name}, "
            f"slots={self._slots}, extents={len(self._extents)}, closed={self._closed})"
        )

    # ---- introspection ---------------------------------------------------------------------------
    @property
    def slots(self) -> int:
        """Total slots reserved."""
        return self._slots

    @property
    def extents(self) -> Sequence[SlotExtent]:
        """Where the slots live."""
        return tuple(e.ext for e in self._extents)

    @property
    def closed(self) -> bool:
        """True after :meth:`close`."""
        return self._closed

    @property
    def linear_keys(self) -> tuple[str, ...]:
        """Linear ids covered by this reservation (header order)."""
        return tuple(self._linears)

    def _key(self, lid: LinearId | str) -> str:
        key = lid if type(lid) is str else lid.key if type(lid) is LinearId else str(lid)
        if key not in self._linears:
            raise ConfigError(f"linear {key} is not covered by this reservation")
        return key

    def _alive(self) -> None:
        if self._closed:
            raise MaskReuseError("mask reservation is closed; its unused rows were burned")

    def _extent_index(self, row: int) -> int:
        for i, e in enumerate(self._extents):
            if e.first_row <= row < e.end_row:
                return i
        raise MaskExhaustedError("mask reservation exhausted", details={"slots": self._slots})

    def _cursor_extent(self, key: str, cur: int) -> int:
        """Extent index of row ``cur`` (the cursor of ``key``); call with the lock held."""
        i = self._cur_ext[key]
        ex = self._extents
        if i < len(ex) and ex[i].first_row <= cur < ex[i].end_row:
            return i
        i = self._extent_index(cur)
        self._cur_ext[key] = i
        return i

    def remaining(self, lid: LinearId | str) -> int:
        """Rows not yet taken for ``lid``."""
        key = self._key(lid)
        with self._lock:
            return self._slots - self._cur_locked(key)

    def taken(self, lid: LinearId | str) -> int:
        """Rows already taken for ``lid``."""
        key = self._key(lid)
        with self._lock:
            return self._cur_locked(key)

    def rows_until_boundary(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` left in the current segment extent."""
        key = self._key(lid)
        with self._lock:
            cur = self._cur_locked(key)
            if cur >= self._slots:
                return 0
            return self._extents[self._cursor_extent(key, cur)].end_row - cur

    # ---- masks -----------------------------------------------------------------------------------
    def take(self, lid: LinearId | str, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Next ``rows`` masks for ``lid``: ``(r (rows, n), W r (rows, m))`` int64 ring tensors.

        The call must not cross a segment-extent boundary (see :meth:`rows_until_boundary`),
        because Freivalds vectors differ per segment.

        Raises:
            MaskExhaustedError: fewer than ``rows`` remain.
            MaskReuseError: the reservation is closed.
            ConfigError: unknown linear, ``rows <= 0`` or the call crosses an extent boundary.
            MaskStoreError: decryption/authentication failure (the rows stay consumed).
        """
        key = self._key(lid)
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise ConfigError(f"rows must be a positive int, got {rows!r}")
        with self._lock:
            self._alive()
            if self._lease or self._next:
                self._settle_locked(key)
            start = self._cursor[key]
            if start + rows > self._slots:
                raise MaskExhaustedError(
                    "mask reservation exhausted",
                    details={"linear": key, "needed": rows, "remaining": self._slots - start},
                )
            ei = self._cursor_extent(key, start)
            ex = self._extents[ei]
            if start + rows > ex.end_row:
                raise ConfigError(
                    f"take({key}, {rows}) crosses a segment extent boundary; split at rows_until_boundary()",
                    details={"rows_until_boundary": ex.end_row - start},
                )
            return self._take_locked(key, ei, ex, start, rows)

    #: :meth:`take_checked` accepts ``verify`` (the gateway's one-call trip path checks for it).
    take_checked_verify = True

    def take_checked(
        self, lid: LinearId | str, max_rows: int, checks: bool,
        verify: Callable[[Any], None] | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor, tuple[tuple[str, str], np.ndarray, np.ndarray] | None]:
        """Gateway hot path: :meth:`rows_until_boundary`, :meth:`checks_compact` and :meth:`take` in one step.

        Takes ``min(max_rows, rows left in the current extent)`` rows of ``lid`` and returns
        ``(rows, r, W r, checks)``, where ``checks`` is :meth:`checks_compact` of the extent the rows
        came from (``None`` unless ``checks``). Same errors as :meth:`take`. ``verify`` (with
        ``checks``) is called with those checks before any row is taken; whatever it raises leaves
        the cursor where it was (no row consumed).
        """
        key = self._key(lid)
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows <= 0:
            raise ConfigError(f"rows must be a positive int, got {max_rows!r}")
        with self._lock:
            self._alive()
            if self._lease or self._next:
                self._settle_locked(key)
            start = self._cursor[key]
            if start >= self._slots:
                raise MaskExhaustedError(
                    "mask reservation exhausted", details={"linear": key, "needed": max_rows, "remaining": 0}
                )
            ei = self._cursor_extent(key, start)
            ex = self._extents[ei]
            rows = min(max_rows, ex.end_row - start)
            chk = self._compact_locked(key, ei) if checks else None
            if verify is not None and chk is not None:
                verify(chk)
            r, wr = self._take_locked(key, ei, ex, start, rows, compact=True)
        return rows, r, wr, chk

    def take_claim(
        self, lid: LinearId | str, max_rows: int, checks: bool,
        verify: Callable[[Any], None] | None = None,
    ) -> tuple[int, MaskClaim, tuple[tuple[str, str], np.ndarray, np.ndarray] | None] | None:
        """:meth:`take_checked` in two steps, for a caller that prepares several blocks of rows side by side.

        This call does everything of :meth:`take_checked` that decides *which* rows the caller gets, under the
        reservation's lock and in the caller's order: the same errors, the same ``verify`` before any row is
        taken, the same ``rows = min(max_rows, rows left in the current extent)``, and the cursor of ``lid``
        advanced past those rows (from here on they are never handed out again, whatever happens to the claim).
        It returns ``(rows, claim, checks)``; ``claim.derive()`` then gives exactly the ``(r, W r)`` that
        :meth:`take_checked` would have returned for the same cursor position: the rows are named by their
        slots, which were fixed here. ``derive`` may run on any thread and at most once; a claim that is never
        derived (``discard``, an error, a closed reservation) leaves its rows burned, like every row past the
        cursor that was not used.

        Returns ``None`` (nothing changed: the caller then uses :meth:`take_checked`) where the two-step form is
        not offered: rows staged by :meth:`prefetch`, an in-memory ring segment, or no native row decoder.
        """
        key = self._key(lid)
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows <= 0:
            raise ConfigError(f"rows must be a positive int, got {max_rows!r}")
        if not _native_unpack:
            return None
        with self._lock:
            self._alive()
            if self._lease or self._next:
                self._settle_locked(key)
            start = self._cursor[key]
            if start >= self._slots:
                raise MaskExhaustedError(
                    "mask reservation exhausted", details={"linear": key, "needed": max_rows, "remaining": 0}
                )
            ei = self._cursor_extent(key, start)
            ex = self._extents[ei]
            if key in self._stage or not isinstance(ex.seg, SegmentFile):
                return None
            rows = min(max_rows, ex.end_row - start)
            chk = self._compact_locked(key, ei) if checks else None
            if verify is not None and chk is not None:
                verify(chk)
            rkey = self._rkey_cache.get((ei, key))
            if rkey is None:
                seed, _ = ex.secrets()
                rkey = self._rkey_cache[(ei, key)] = bytearray(SeedExpander(seed).stream_key("r", key))
            lin = self._linears[key][1]
            slot0 = ex.ext.start + (start - ex.first_row)
            # Advance first: whatever happens below or to the claim, these rows are never handed out again.
            self._cursor[key] = start + rows
            claim = MaskClaim(self, ex.seg, bytearray(rkey), ex.li[key], lin, slot0, rows)
            if slot0 + rows >= ex.ext.start + ex.ext.count:  # this linear is done with the extent (_derive_locked)
                done = self._chunk_cache.pop((ei, key), None)
                if done is not None:
                    _zero(done[1])
                old = self._rkey_cache.pop((ei, key), None)
                if old is not None:
                    _zero(old)
        return rows, claim, chk

    def _claim_plan_locked(
        self, key: str, max_rows: int, checks: bool, pending: set[int], deferred: list[bytearray],
        ends: list[tuple[int, str]],
    ) -> tuple[Any, ...]:
        """One request of :func:`take_checked_many` (lock held): advance the cursor and either take the
        rows now (``("done", rows, r, wr, chk)``) or return a native job (``("job", rows, job, chk)``).

        Never zeroes a buffer a pending job reads: replaced chunk buffers go to ``deferred`` and
        extent-end cleanups to ``ends`` (both run after the native call)."""
        self._alive()
        if self._lease or self._next:
            self._settle_locked(key)
        start = self._cursor[key]
        if start >= self._slots:
            raise MaskExhaustedError(
                "mask reservation exhausted", details={"linear": key, "needed": max_rows, "remaining": 0}
            )
        ei = self._cursor_extent(key, start)
        ex = self._extents[ei]
        rows = min(max_rows, ex.end_row - start)
        chk = self._compact_locked(key, ei) if checks else None
        lin = self._linears[key][1]
        li = ex.li[key]
        slot0 = ex.ext.start + (start - ex.first_row)
        if hasattr(ex.seg, "wr_view_locked") and key not in self._stage:
            # In-memory ring segment: the job reads the linear's rows straight from the slab;
            # ``take_checked_many`` holds the slab lock (and re-checks the slab) around the native call.
            self._cursor[key] = start + rows  # advance first: these rows are never handed out again
            rkey = self._rkey_cache.get((ei, key))
            if rkey is None:
                seed, _ = ex.secrets()
                rkey = self._rkey_cache[(ei, key)] = bytearray(SeedExpander(seed).stream_key("r", key))
            if slot0 + rows >= ex.ext.start + ex.ext.count:
                ends.append((ei, key))
            src = _SlabSource(ex.seg, li)
            return ("job", rows, (rkey, lin.in_features, slot0, src, slot0, rows, lin.out_features), chk)
        cs = ex.seg.header.chunk_slots
        j = slot0 // cs
        in_chunk = slot0 - j * cs
        layout = ex.seg.layout
        if key in self._stage or in_chunk + rows > layout.chunk_rows(j):
            # staged rows, or rows spanning two chunks: the ordinary path (same rows, same order)
            r, wr = self._take_locked(key, ei, ex, start, rows, compact=True)
            return ("done", rows, r, wr, chk)
        self._cursor[key] = start + rows  # advance first: these rows are never handed out again
        cached = self._chunk_cache.get((ei, lin.id))
        if cached is None or cached[0] != j:
            reuse = None
            if cached is not None:
                del self._chunk_cache[(ei, lin.id)]
                if id(cached[1]) in pending:
                    deferred.append(cached[1])  # an earlier job of this batch still reads it
                else:
                    reuse = cached[1]
                    _zero(reuse)
            cached = (j, _decrypt_buf(ex.seg, layout.wr_chunk(li, j), reuse))
            self._chunk_cache[(ei, lin.id)] = cached
        buf = cached[1]
        pending.add(id(buf))
        rkey = self._rkey_cache.get((ei, key))
        if rkey is None:
            seed, _ = ex.secrets()
            rkey = self._rkey_cache[(ei, key)] = bytearray(SeedExpander(seed).stream_key("r", key))
        if slot0 + rows >= ex.ext.start + ex.ext.count:
            ends.append((ei, key))
        return ("job", rows, (rkey, lin.in_features, slot0, buf, in_chunk, rows, lin.out_features), chk)

    def _claim_needs_slow_locked(self, key: str, max_rows: int) -> bool:
        """Whether :meth:`_claim_plan_locked` would take ``key``'s next rows by the ordinary path."""
        if self._lease or self._next:
            self._settle_locked(key)
        start = self._cursor[key]
        if start >= self._slots:
            return False
        if key in self._stage:
            return True
        ei = self._cursor_extent(key, start)
        ex = self._extents[ei]
        if hasattr(ex.seg, "wr_view_locked"):
            return False  # ring rows are read from the slab: no chunk buffer to replace
        rows = min(max_rows, ex.end_row - start)
        slot0 = ex.ext.start + (start - ex.first_row)
        cs = ex.seg.header.chunk_slots
        j = slot0 // cs
        return slot0 - j * cs + rows > ex.seg.layout.chunk_rows(j)

    def _claim_finish_locked(self, ends: list[tuple[int, str]]) -> None:
        """Extent-end cleanup of :meth:`_derive_locked` for the batch's jobs (after the native call)."""
        for ei, key in ends:
            done = self._chunk_cache.pop((ei, key), None)
            if done is not None:
                _zero(done[1])
            rkey = self._rkey_cache.pop((ei, key), None)
            if rkey is not None:
                _zero(rkey)

    # ---- native trip leases (PGW_TRIP_NATIVE) -----------------------------------------------------
    #: No step-start linear: a plain reservation has no ``ensure`` (see ``WindowedReservation``).
    trip_step_key: str | None = None

    def _cur_locked(self, key: str) -> int:
        """The cursor of ``key``: the attached lease's, else the stored one (lock held)."""
        lease = self._lease.get(key) if self._lease else None
        return self._cursor[key] if lease is None else int(lease.cursor)

    def _settle_locked(self, key: str, keep_next: bool = False) -> None:
        """Detach ``key``'s lease (if any) and store its cursor: another path takes rows next (a lease prepared
        ahead is closed too, unless ``keep_next``: :meth:`trip_lease` checks it against the cursor)."""
        lease = self._lease.pop(key, None)
        if lease is not None:
            self._cursor[key] = int(lease.detach())
        if not keep_next and self._next:
            self._drop_next_locked(key)

    def trip_lease(self, lid: LinearId | str, rows: int, verify: Callable[[Any], None] | None = None,
                   wnorm: float = 0.0, *, strict: bool = True, prime_ok: bool = False, tag: Any = None) -> Any:
        """A native trip lease serving the next ``rows`` (or more) rows of ``lid`` (``pgw_fast.TripLease``).

        The lease covers the rows from the cursor to the end of the current decrypted ``W r`` chunk (never
        past the extent): the chunk buffer, the extent's ``r`` stream key and Freivalds vectors are handed
        to it, and its trips take the rows in order (each exactly once) while the cursor of ``lid`` is the
        lease's. Any other path that takes rows of ``lid`` detaches it first; :meth:`close` closes it.
        ``verify`` (soundness) sees the extent's checks before the lease exists (no row consumed).

        Returns the attached lease if it can serve ``rows`` rows, a new one, or ``None`` when no lease can
        serve the call (rows crossing a chunk or extent, in-memory ring segments, no check vectors, no
        native extension): the caller then takes the ordinary path. With ``strict``, fewer than ``rows``
        rows left raises :class:`MaskExhaustedError` (nothing consumed), as the gateway's pre-check does;
        otherwise that returns ``None`` too.

        With :data:`TRIP_LEASE_AHEAD`, the lease :meth:`lease_ahead` prepared for exactly the cursor's row (made
        under the same ``tag``: the caller's soundness policy, verified then) is attached instead of a new one
        (same rows, same values; it handed nothing out before); any other one is closed (zeroed).
        """
        key = self._key(lid)
        with self._lock:
            self._alive()
            lease = self._lease.get(key)
            if lease is not None:
                if lease.ready(rows):
                    return lease
                self._settle_locked(key, keep_next=True)
            start = self._cursor[key]
            if self._slots - start < rows:
                self._drop_next_locked(key)
                if not strict:
                    return None
                raise MaskExhaustedError("session mask reservation exhausted",
                                         details={"linear": key, "needed": rows, "remaining": self._slots - start})
            nxt = self._next.pop(key, None) if self._next else None
            if nxt is not None:
                ahead_lease, ahead_tag, ahead_post = nxt
                if (tag is not None and ahead_tag == tag and int(ahead_lease.start_row) == start
                        and ahead_lease.ready(rows)):
                    # prepared ahead for exactly this row: it never handed out a row (the cursor is here)
                    self._lease[key] = ahead_lease
                    self.leases_ahead_used += 1
                    LEASE_COUNTS["ahead_used"] += 1
                    self._post_lease_locked(key, ahead_post)
                    return ahead_lease
                ahead_lease.close()  # another row, policy or size: zeroed; its rows stay with the cursor
                LEASE_COUNTS["ahead_dropped"] += 1
            got = self._new_lease_locked(key, start, rows, verify, wnorm, prime_ok)
            if got is None:
                return None
            lease, post = got
            LEASE_COUNTS["inline"] += 1
            self._lease[key] = lease
            self._post_lease_locked(key, post)
            return lease

    def _new_lease_locked(self, key: str, start: int, rows: int, verify: Callable[[Any], None] | None,
                          wnorm: float, prime_ok: bool) -> tuple[Any, tuple[int, int, int]] | None:
        """A new, unattached trip lease of ``key`` from reservation row ``start`` (lock held) and what
        :meth:`_post_lease_locked` needs once it is attached, or ``None`` when no lease can serve ``rows`` rows
        there. ``verify`` sees the extent's checks first (it raises before anything exists)."""
        if not _native_lease or self._checks == 0 or self.ring.k % 8 or self.ring.k > 56:
            return None
        ei = self._cursor_extent(key, start)
        ex = self._extents[ei]
        seg = ex.seg
        if not isinstance(seg, SegmentFile):  # in-memory ring segments: the ordinary path
            return None
        cf = getattr(seg.header, "check_field", None)
        check_mod = 0
        if cf is not None:
            # prime-field check extents (check_field="p31"): leased only to a caller that runs the
            # prime check (``prime_ok``; the lease verifies every checked row synchronously, before its
            # result is used); otherwise the ordinary path (which refuses them when the gateway does
            # not accept the format)
            if cf != CHECK_FIELD_P31 or not prime_ok or self.ring.k not in (8, 16, 24, 32):
                return None
            check_mod = P31
        lin = self._linears[key][1]
        li = ex.li[key]
        slot0 = ex.ext.start + (start - ex.first_row)
        cs = seg.header.chunk_slots
        j = slot0 // cs
        in_chunk = slot0 - j * cs
        layout = seg.layout
        ext_left = ex.end_row - start
        first = min(ext_left, layout.chunk_rows(j) - in_chunk)
        # rows to lease: the rest of the current chunk, then whole chunks while the lease holds at
        # most TRIP_LEASE_BYTES of W r (and TRIP_LEASE_ROWS rows), never past the extent
        row_bytes = lin.out_features * layout.bpe
        want = max(first, min(ext_left, TRIP_LEASE_ROWS, max(1, TRIP_LEASE_BYTES // max(1, row_bytes))))
        if want < rows <= min(ext_left, TRIP_LEASE_ROWS):
            # a call of a few rows wider than the byte bound (the masked LM head: one vocabulary-wide row is
            # most of TRIP_LEASE_BYTES, and its chunks hold one row): the lease holds exactly the call's rows,
            # the ``W r`` the ordinary path would decrypt for the same take, instead of sending every such call
            # down the ordinary path
            want = rows
        if max(want, first) < rows:
            return None
        chk = self._compact_locked(key, ei)
        if verify is not None:
            verify(chk)  # raises before anything is handed out
        self._drop_stage_locked(key)  # staged rows were never handed out: the lease derives them
        chunks: list[tuple[bytearray, int, int]] = []
        cached = self._chunk_cache.pop((ei, lin.id), None)
        pre: dict[int, bytearray] = {}
        try:
            if self._ahead:
                pre = self._ahead_take_locked(ei, key, j)  # waits for the helper; its errors raise here
            got, jj, off = 0, j, in_chunk
            while got < want:
                if cached is not None and cached[0] == jj:
                    buf = cached[1]
                else:
                    reuse = None
                    if cached is not None:
                        reuse = cached[1]
                        _zero(reuse)
                    got_ahead = pre.pop(jj, None) if pre else None
                    if got_ahead is not None:
                        buf = got_ahead
                    elif TRIP_DECRYPT_AHEAD:
                        buf = _open_chunk(seg, layout.wr_chunk(li, jj))
                    else:
                        buf = _decrypt_buf(seg, layout.wr_chunk(li, jj), reuse)
                cached = None
                take = min(want - got, layout.chunk_rows(jj) - off)
                chunks.append((buf, off, take))
                got += take
                jj, off = jj + 1, 0
            if cached is not None:
                _zero(cached[1])
            for b in pre.values():  # decrypted ahead but not part of this lease (never handed out)
                _zero(b)
            pre.clear()
            rkey = self._rkey_cache.get((ei, key))
            if rkey is None:
                seed, _ = ex.secrets()
                rkey = self._rkey_cache[(ei, key)] = bytearray(SeedExpander(seed).stream_key("r", key))
            ring = self.ring
            lease = native.fast.TripLease(rkey, lin.in_features, lin.out_features, ring.k, ring.a,
                                          int(ring.cap or 0), float(wnorm), slot0, chunks, start,
                                          chk[1], chk[2], TRIP_R_AHEAD, check_mod)
        except BaseException:
            for b, _, _ in chunks:
                _zero(b)
            for b in pre.values():
                _zero(b)
            raise
        n = sum(c[2] for c in chunks)
        end = ex.ext.start + ex.ext.count
        if slot0 + n >= end:  # the lease reaches the extent's end
            done = self._rkey_cache.pop((ei, key), None)
            if done is not None:
                _zero(done)
        return lease, (ei, slot0 + n, end)

    def _post_lease_locked(self, key: str, post: tuple[int, int, int]) -> None:
        """Once a lease of ``key`` is attached (lock held): decrypt ahead the chunks of the lease after it."""
        if not TRIP_DECRYPT_AHEAD:
            return
        ei, slot_end, ext_end = post
        if slot_end >= ext_end:
            if ei + 1 < len(self._extents):
                self._ahead_first_locked(key, ei + 1)
        else:
            self._ahead_schedule_locked(ei, key, slot_end)  # the next lease's chunks

    # ---- trip leases prepared ahead (PGW_TRIP_LEASE_AHEAD) -----------------------------------------
    def _drop_next_locked(self, key: str) -> None:
        nxt = self._next.pop(key, None) if self._next else None
        if nxt is not None:
            nxt[0].close()  # never attached: it handed out nothing; key zeroized, chunks zeroed

    def lease_ahead(self, lid: LinearId | str, rows: int, verify: Callable[[Any], None] | None = None,
                    wnorm: float = 0.0, *, prime_ok: bool = False, tag: Any = None, force: bool = False,
                    step: int = 0) -> int:
        """Prepare, off the caller's critical path, the trip lease :meth:`trip_lease` attaches next for ``lid``
        (:data:`TRIP_LEASE_AHEAD`; run on the lease-ahead thread). Returns 1 if one was prepared, 0 if not
        (closed, staged rows, one already prepared, too few rows, no lease possible, an error), -1 when the
        lease after the attached one would start past this reservation's rows (the caller may try the next
        part).

        The lease starts where the attached lease ends (or at the cursor without one): rows this reservation
        already holds, so nothing is reserved, taken or counted, and the cursor does not move. It stays
        unattached and hands out no row until :meth:`trip_lease` attaches it, which it does only if its first
        row is then the cursor's and ``tag`` (the caller's soundness policy; ``verify`` runs here, before the
        lease exists) is the same; otherwise it is closed (key zeroized, chunks zeroed), as at :meth:`close`.
        Its ``W r`` chunks are the ones decrypted ahead (waited for without the lock); the chunks of the lease
        after it are decrypted ahead only once it is attached, so a linear holds at most as much ``W r``
        plaintext as without it. Errors (a soundness or authentication failure) are left to
        :meth:`trip_lease`, which meets them again and raises.

        ``force``: prepare without :data:`TRIP_LEASE_AHEAD` (the caller's own thread, in a wait: the pass gap of
        speculation, ``MaskedBackend.prepare_pass_leases``). ``step`` (rows per trip the caller expects): the
        lease starts where the cursor will be when the attached lease can no longer serve ``step`` rows (its end
        less the rows it would leave over), which is where :meth:`trip_lease` then looks; the attach rule is the
        same (first row = cursor, else zeroed), so a row still leaves at most once.
        """
        key = self._key(lid)
        if tag is None or not (TRIP_LEASE_AHEAD or force):
            return 0
        wait = None
        for attempt in (0, 1):
            with self._lock:
                if self._closed or key in self._stage or key in self._next:
                    return 0
                lease = self._lease.get(key)
                if lease is not None and lease.closed:
                    return 0
                start = int(lease.start_row) + int(lease.rows) if lease is not None else self._cursor[key]
                if lease is not None and step > 0:
                    start -= int(lease.left) % int(step)
                if start >= self._slots:
                    return -1
                if self._slots - start < rows:
                    return 0
                if attempt == 0 and self._ahead:
                    hit = self._ahead.get((self._cursor_extent(key, start), key))
                    if hit is not None and not hit[1].done():
                        wait = hit[1]  # the helper is decrypting the chunks: wait without the lock
                if wait is None or attempt == 1:
                    try:
                        got = self._new_lease_locked(key, start, rows, verify, wnorm, prime_ok)
                    except Exception as exc:  # trip_lease meets it again and raises there (fail closed)
                        log.debug("trip lease ahead skipped: %s", type(exc).__name__)
                        return 0
                    if got is None:
                        return 0
                    self._next[key] = (got[0], tag, got[1])
                    self.leases_ahead += 1
                    LEASE_COUNTS["ahead"] += 1
                    return 1
            try:
                wait.result()
            except Exception:  # its error is raised by the lease that needs the chunk
                return 0
        return 0  # pragma: no cover - the loop returns

    # ---- W r chunks decrypted ahead (PGW_TRIP_DECRYPT_AHEAD) --------------------------------------
    def _ahead_schedule_locked(self, ei: int, key: str, slot: int) -> None:
        """Decrypt, on the helper thread, the chunks the next trip lease of ``key`` starting at segment slot
        ``slot`` of extent ``ei`` will take (lock held): the same rows :meth:`trip_lease` would lease from
        there, all owned by this reservation (never past the extent)."""
        if self._closed or not _native_open:
            return
        ex = self._extents[ei]
        seg = ex.seg
        if not isinstance(seg, SegmentFile) or key not in ex.li:
            return
        end = ex.ext.start + ex.ext.count
        if not ex.ext.start <= slot < end:
            return
        cs = seg.header.chunk_slots
        layout = seg.layout
        j0 = slot // cs
        lin = self._linears[key][1]
        row_bytes = lin.out_features * layout.bpe
        first = min(end - slot, layout.chunk_rows(j0) - (slot - j0 * cs))
        rows = max(first, min(end - slot, TRIP_LEASE_ROWS, max(1, TRIP_LEASE_BYTES // max(1, row_bytes))))
        j1 = (slot + rows - 1) // cs
        old = self._ahead.pop((ei, key), None)
        if old is not None:
            if old[0] == j0:
                self._ahead[(ei, key)] = old
                return
            self._ahead_discard(old[1])
        li = ex.li[key]
        refs = [(jj, layout.wr_chunk(li, jj)) for jj in range(j0, j1 + 1)]
        self._ahead[(ei, key)] = (j0, _ahead_pool().submit(_open_chunks, seg, refs))

    def _ahead_first_locked(self, key: str, ei: int) -> None:
        """Decrypt ahead the first lease's chunks of ``key`` in extent ``ei`` (lock held)."""
        self._ahead_schedule_locked(ei, key, self._extents[ei].ext.start)

    def decrypt_ahead(self, lid: LinearId | str) -> None:
        """Start decrypting the chunks of ``lid``'s next lease ahead (:data:`TRIP_DECRYPT_AHEAD`; no-op when
        off, closed, exhausted or a lease or stage serves the linear). Hands out nothing."""
        if not TRIP_DECRYPT_AHEAD:
            return
        key = self._key(lid)
        with self._lock:
            if self._closed or key in self._lease or key in self._stage or key in self._next:
                return
            cur = self._cursor[key]
            if cur >= self._slots:
                return
            ei = self._cursor_extent(key, cur)
            ex = self._extents[ei]
            self._ahead_schedule_locked(ei, key, ex.ext.start + (cur - ex.first_row))

    def _ahead_take_locked(self, ei: int, key: str, j: int) -> dict[int, bytearray]:
        """The chunks of ``key`` in extent ``ei`` decrypted ahead for a lease starting at chunk ``j`` (waits
        for the helper; its errors raise here, fail closed); ``{}`` if none (other chunks are discarded)."""
        hit = self._ahead.pop((ei, key), None)
        if hit is None:
            return {}
        if hit[0] != j:
            self._ahead_discard(hit[1])
            return {}
        return hit[1].result()  # type: ignore[no-any-return]

    @staticmethod
    def _ahead_discard(fut: Any) -> None:
        if not fut.cancel():
            fut.add_done_callback(_zero_done)  # runs now if done, else when the helper finishes

    #: Most bytes of prefetched (staged) rows one reservation holds (``r`` and ``W r`` together).
    stage_max_bytes = 64 << 20

    def prefetch(self, lid: LinearId | str, rows: int) -> int:
        """Derive the next ``rows`` rows of ``lid`` ahead of time; returns how many were staged.

        Staged rows are exactly the rows the next :meth:`take` calls of ``lid`` would derive (same
        order, same values): staging changes no output and no row count. They stay single-use and
        belong to this reservation: :meth:`take` hands each one out once (and zeroes its staged
        copy); :meth:`close` zeroes the rest, which stay burned like every unused row. A stage never
        crosses a segment-extent boundary and is bounded by :attr:`stage_max_bytes`. Stages nothing
        (0) when ``lid`` already has staged rows, the reservation is closed or exhausted.

        Raises:
            ConfigError: unknown linear.
            MaskStoreError: decryption/authentication failure (nothing is staged or consumed).
        """
        key = self._key(lid)
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            return 0
        with self._lock:
            if self._closed or key in self._stage or key in self._lease or key in self._next:
                return 0  # a native trip lease serves this linear (its rows are derived per trip)
            start = self._cursor[key]
            if start >= self._slots:
                return 0
            ei = self._cursor_extent(key, start)
            ex = self._extents[ei]
            _, lin = self._linears[key]
            per_row = 8 * (lin.in_features + lin.out_features)
            n = min(rows, ex.end_row - start, (self.stage_max_bytes - self._staged_bytes) // per_row)
            if n <= 0:
                return 0
            r, wr = self._derive_locked(key, ei, ex, start, n, compact=True)
            st = _Stage(ei, start, r.numpy(), wr.numpy())
            self._stage[key] = st
            self._staged_bytes += st.nbytes
            return n

    def staged_rows(self, lid: LinearId | str) -> int:
        """Rows of ``lid`` staged by :meth:`prefetch` and not yet handed out."""
        key = self._key(lid)
        with self._lock:
            st = self._stage.get(key)
            return 0 if st is None else st.left

    def _drop_stage_locked(self, key: str) -> None:
        st = self._stage.pop(key, None)
        if st is not None:
            st.wipe()
            self._staged_bytes -= st.nbytes

    def _take_locked(
        self, key: str, ei: int, ex: _Extent, start: int, rows: int, compact: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Advance first: whatever happens below, these rows are never handed out again.
        self._cursor[key] = start + rows
        st = self._stage.get(key)
        if st is None:
            return self._derive_locked(key, ei, ex, start, rows, compact)
        if st.ei != ei or st.start + st.pos != start:  # pragma: no cover - defensive (stages track the cursor)
            self._drop_stage_locked(key)
            return self._derive_locked(key, ei, ex, start, rows, compact)
        k = min(rows, st.left)
        a, b = st.pos, st.pos + k
        r_np = st.r[a:b].copy()
        wr_np = st.wr[a:b].astype(np.int64) if not compact and st.wr.dtype != np.int64 else st.wr[a:b].copy()
        st.r[a:b].fill(0)  # handed out: the staged copy is gone
        st.wr[a:b].fill(0)
        st.pos = b
        if st.left == 0:
            self._drop_stage_locked(key)
        if k < rows:  # the rest of the call (same extent): derived as usual
            try:
                r2, wr2 = self._derive_locked(key, ei, ex, start + k, rows - k, compact)
            except BaseException:
                r_np.fill(0)
                wr_np.fill(0)
                raise
            r2n, wr2n = r2.numpy(), wr2.numpy()
            dt = wr_np.dtype if wr2n.dtype == wr_np.dtype else np.dtype(np.int64)
            r_all = np.concatenate([r_np, r2n])
            wr_all = np.concatenate([wr_np, wr2n], dtype=dt)
            for t in (r_np, wr_np, r2n, wr2n):  # secret-derived temporaries
                t.fill(0)
            r_np, wr_np = r_all, wr_all
        return torch.from_numpy(r_np), torch.from_numpy(wr_np)

    def _derive_locked(
        self, key: str, ei: int, ex: _Extent, start: int, rows: int, compact: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows ``[start, start + rows)`` of ``key`` (all in extent ``ei``); does not move the cursor."""
        lin = self._linears[key][1]
        li = ex.li[key]
        slot0 = ex.ext.start + (start - ex.first_row)
        r = self._mask_rows_locked(ei, ex, key, lin.in_features, slot0, rows)
        wr = self._read_wr(ei, ex, li, lin, slot0, rows, compact)
        if slot0 + rows >= ex.ext.start + ex.ext.count:
            done = self._chunk_cache.pop((ei, key), None)  # this linear is done with the extent
            if done is not None:
                _zero(done[1])  # decrypted W r rows (incl. slots other reservations may still use)
            rkey = self._rkey_cache.pop((ei, key), None)
            if rkey is not None:
                _zero(rkey)
        return r, wr

    def _mask_rows_locked(self, ei: int, ex: _Extent, key: str, cols: int, slot0: int, rows: int) -> torch.Tensor:
        """``_mask_rows(seed, ...)`` with the stream key derived once per (extent, linear)."""
        k = self.ring.k
        rkey = self._rkey_cache.get((ei, key))
        if rkey is None:
            seed, _ = ex.secrets()
            rkey = self._rkey_cache[(ei, key)] = bytearray(SeedExpander(seed).stream_key("r", key))
        return _mask_rows_keyed(rkey, cols, k, slot0, rows)

    def _read_wr(
        self, ei: int, ex: _Extent, li: int, lin: SegmentLinear, slot0: int, rows: int, compact: bool = False
    ) -> torch.Tensor:
        """:meth:`_read_wr_rows` with its wall time and bytes added to :data:`READ_STATS`."""
        t = time.perf_counter()
        try:
            return self._read_wr_rows(ei, ex, li, lin, slot0, rows, compact)
        finally:
            READ_STATS[0] += time.perf_counter() - t
            READ_STATS[1] += rows * lin.out_features * (self.ring.k // 8)
            READ_STATS[2] += 1

    def _read_wr_rows(
        self, ei: int, ex: _Extent, li: int, lin: SegmentLinear, slot0: int, rows: int, compact: bool = False
    ) -> torch.Tensor:
        """``W r`` rows as int64, or (``compact``, K <= 32, native) uint32: same values, half the bytes."""
        direct = getattr(ex.seg, "read_wr_rows", None)
        if direct is not None:
            # In-memory ring segment: rows decoded straight from locked RAM (no per-reservation
            # chunk copy; same values, same checks). ``ringbuf.RamSegment.read_wr_rows``.
            return torch.from_numpy(direct(li, slot0, rows, compact=compact and _native_unpack32))
        layout = ex.seg.layout
        cs = ex.seg.header.chunk_slots
        bpe = layout.bpe
        row_bytes = lin.out_features * bpe
        out: bytearray | None = None  # rows span chunks without a native unpack: raw bytes, then one decode
        dest: np.ndarray | None = None  # rows span chunks (native): one output, filled piece by piece
        narrow = compact and _native_unpack32 and self.ring.k <= 32
        done = 0
        if _native_unpack and rows >= 2 * cs and rows * row_bytes >= _READ_MANY_BYTES and isinstance(
                ex.seg, SegmentFile):
            pool = _read_pool(-(-rows // cs))
            if pool is not None:  # a prompt block: its chunks are read, authenticated and decoded side by side
                return self._read_wr_many(pool, ei, ex, li, lin, slot0, rows, narrow)
        try:
            while done < rows:
                slot = slot0 + done
                j = slot // cs
                cached = self._chunk_cache.get((ei, lin.id))
                if cached is None or cached[0] != j:
                    old_buf = None
                    if cached is not None:
                        # Done with the previous chunk: drop it from the cache first (a failed
                        # decrypt below must not leave a zeroed buffer cached), zero it, and let
                        # the next chunk reuse its memory.
                        del self._chunk_cache[(ei, lin.id)]
                        old_buf = cached[1]
                        _zero(old_buf)
                    cached = (j, _decrypt_buf(ex.seg, layout.wr_chunk(li, j), old_buf))
                    self._chunk_cache[(ei, lin.id)] = cached
                buf = cached[1]
                in_chunk = slot - j * cs
                n = min(rows - done, layout.chunk_rows(j) - in_chunk)
                if _native_unpack:
                    if narrow:
                        piece = native.fast.unpack_rows_u32(buf, in_chunk, n, lin.out_features, self.ring.k)
                    else:
                        piece = native.fast.unpack_rows(buf, in_chunk, n, lin.out_features, self.ring.k)
                    if done == 0 and n == rows:  # all rows in one cached chunk: no copy
                        return torch.from_numpy(piece)
                    if dest is None:
                        dest = np.empty((rows, lin.out_features), dtype=piece.dtype)
                    dest[done : done + n] = piece
                    piece.fill(0)  # decoded W r rows: secret-derived
                    del piece
                    done += n
                    continue
                if out is None:
                    out = bytearray(rows * row_bytes)
                out[done * row_bytes : (done + n) * row_bytes] = buf[in_chunk * row_bytes : (in_chunk + n) * row_bytes]
                done += n
        except BaseException:
            if dest is not None:
                dest.fill(0)
            if out is not None:
                _zero(out)
            raise
        if dest is not None:
            return torch.from_numpy(dest)
        assert out is not None
        t = unpack_ring(out, (rows, lin.out_features), self.ring)
        _zero(out)
        return t

    def _read_wr_many(self, pool: ThreadPoolExecutor, ei: int, ex: _Extent, li: int, lin: SegmentLinear,
                      slot0: int, rows: int, narrow: bool) -> torch.Tensor:
        """:meth:`_read_wr` of rows that span several chunks of a segment file, the chunks side by side on
        ``pool`` (``PGW_MASK_READ_THREADS``): each chunk is read, authenticated, decrypted and decoded into its
        rows of one output exactly as the one-by-one loop does (the same values; every chunk's tag is still
        verified before any of its rows is used, and a failure discards the whole output). The chunk cache ends
        as that loop leaves it: holding the last chunk these rows touch."""
        seg, layout = ex.seg, ex.seg.layout
        cs = seg.header.chunk_slots
        k, cols = self.ring.k, lin.out_features
        ckey = (ei, lin.id)
        pieces: list[tuple[int, int, int, int]] = []  # chunk, first row in it, rows, first output row
        done = 0
        while done < rows:
            j = (slot0 + done) // cs
            in_chunk = slot0 + done - j * cs
            n = min(rows - done, layout.chunk_rows(j) - in_chunk)
            pieces.append((j, in_chunk, n, done))
            done += n
        unpack = native.fast.unpack_rows_u32 if narrow else native.fast.unpack_rows
        dest = np.empty((rows, cols), dtype=np.uint32 if narrow else np.int64)

        def decode(buf: bytearray, in_chunk: int, n: int, at: int) -> None:
            piece = unpack(buf, in_chunk, n, cols, k)
            dest[at : at + n] = piece
            piece.fill(0)  # decoded W r rows: secret-derived

        def run(part: list[tuple[int, int, int, int]]) -> None:  # chunks nothing else holds: zeroed here
            buf: bytearray | None = None
            try:
                for p in part:
                    buf = _decrypt_buf(seg, layout.wr_chunk(li, p[0]), buf)
                    decode(buf, p[1], p[2], p[3])
                    _zero(buf)
            finally:
                if buf is not None:
                    _zero(buf)

        cached = self._chunk_cache.pop(ckey, None)
        futs: list[Future[None]] = []
        last_buf: bytearray | None = None
        try:
            try:
                first = pieces[0]
                mid = pieces[1:-1]
                if cached is not None and cached[0] == first[0]:
                    decode(cached[1], first[1], first[2], first[3])
                else:
                    mid = pieces[:-1]
                # consecutive chunks per task: at most the pool's threads, each with a megabyte or more to do
                per = max(1, -(-len(mid) // max(1, min(_READ_POOL_N, len(mid) * cs * cols * (k // 8) >> 20))))
                futs = [pool.submit(run, mid[a : a + per]) for a in range(0, len(mid), per)]
                last = pieces[-1]
                # the last chunk stays cached (the next rows of this linear start in it): a reused buffer
                reuse = None
                if cached is not None:
                    _zero(cached[1])
                    reuse = cached[1]
                    cached = None
                last_buf = _decrypt_buf(seg, layout.wr_chunk(li, last[0]), reuse)
                decode(last_buf, last[1], last[2], last[3])
            finally:
                if cached is not None:
                    _zero(cached[1])
                if futs:
                    futures_wait(futs)
            for f in futs:
                f.result()
        except BaseException:
            dest.fill(0)
            if last_buf is not None:
                _zero(last_buf)
            raise
        self._chunk_cache[ckey] = (pieces[-1][0], last_buf)
        return torch.from_numpy(dest)

    def checks(self, lid: LinearId | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Freivalds vectors ``(u (c, m), uW (c, n))`` valid for the rows of the current extent.

        "Current" is the extent the next :meth:`take` of ``lid`` reads from (call this *before*
        ``take``); after the last row was taken it is the last extent. When a reservation spans
        segments, the engine must split calls at extent boundaries (``rows_until_boundary``)
        because ``u`` differs per segment.
        """
        u, uw = self._checks_cached(lid, ring_only=True)
        return u.clone(), uw.clone()

    def checks_u64(self, lid: LinearId | str) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`checks` as read-only uint64 numpy views of the cached vectors (no copy).

        For the gateway's per-call hot path. The views are shared per segment and wiped (zeroed) when
        the last open reservation of that segment closes; callers must not keep them beyond the call.
        """
        u, uw = self._checks_cached(lid, ring_only=True)
        u64 = u.numpy().view(np.uint64)
        uw64 = uw.numpy().view(np.uint64)
        u64.flags.writeable = False
        uw64.flags.writeable = False
        return u64, uw64

    def checks_compact(self, lid: LinearId | str) -> tuple[tuple[str, str], np.ndarray, np.ndarray]:
        """``(token, u, uw)``: :meth:`checks` as read-only numpy arrays of the narrowest word that holds
        ``K`` bits (uint32 for ``K <= 32``, else uint64), cached, plus a token naming the vectors.

        The vectors depend only on the segment and the linear, so any two reservations (or extents)
        with equal tokens have identical vectors: the gateway checks rows of several sessions
        against them in one pass. The arrays are shared per segment and wiped when the last open
        reservation of that segment closes.
        """
        key = self._key(lid)
        with self._lock:
            self._alive()
            cur = self._cur_locked(key)
            ei = self._cursor_extent(key, cur) if cur < self._slots else len(self._extents) - 1
            return self._compact_locked(key, ei)

    def _compact_locked(self, key: str, ei: int) -> tuple[tuple[str, str], np.ndarray, np.ndarray]:
        e = self._uw_cache.get((ei, key))
        if e is None:
            self._uw_locked(key, ei)
            e = self._uw_cache[(ei, key)]
        c = e.compact
        return c if c is not None else _SHARED_CHECKS.compact(e, self.ring.k)

    def _checks_cached(self, lid: LinearId | str, *, ring_only: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        key = self._key(lid)
        with self._lock:
            self._alive()
            cur = self._cur_locked(key)
            # Before take(): the extent the next rows come from. Once every row of the linear was
            # taken: the last extent (so a caller may also verify after taking).
            ei = self._cursor_extent(key, cur) if cur < self._slots else len(self._extents) - 1
            if ring_only and self._extents[ei].seg.header.check_field is not None:
                # fail closed: a ring-check consumer must never receive prime-field vectors
                raise ConfigError(
                    f"{key}: this mask segment uses the prime-field check (check_field="
                    f"{self._extents[ei].seg.header.check_field!r}); only checks_compact / take_checked serve it")
            return self._uw_locked(key, ei)

    def check_field(self, lid: LinearId | str) -> str | None:
        """Check format of the current extent of ``lid`` (``None``: the ring check; ``"p31"``: prime field)."""
        key = self._key(lid)
        with self._lock:
            self._alive()
            cur = self._cursor[key]
            ei = self._cursor_extent(key, cur) if cur < self._slots else len(self._extents) - 1
            return self._extents[ei].seg.header.check_field

    def _uw_locked(self, key: str, ei: int) -> tuple[torch.Tensor, torch.Tensor]:
        hit = self._uw_cache.get((ei, key))
        if hit is None:
            ex = self._extents[ei]
            lin = self._linears[key][1]
            li = ex.li[key]
            h = ex.seg.header
            checks = h.checks
            if checks == 0:
                raise ConfigError("segments of this reservation carry no Freivalds vectors (checks=0)")
            field = h.check_field
            seed, uw_views = ex.secrets()

            def build() -> tuple[torch.Tensor, torch.Tensor]:
                if field == "p61":  # fused2 pair-mask segment: 8-byte words below 2^61 - 1
                    from pgw.maskstore.fused2 import p61_check_vectors, unpack_p61

                    try:
                        uw61 = unpack_p61(uw_views[li], (checks, lin.in_features), f"{key} uW")
                    except MaskStoreError as exc:
                        raise MaskStoreError(f"segment {h.segment_id}: {exc.message}",
                                             details={"segment_id": h.segment_id, "linear": key}) from None
                    return p61_check_vectors(seed, checks, lin.out_features, key), uw61
                uw = unpack_ring(uw_views[li], (checks, lin.in_features), self.ring)
                if field is None:
                    u = SeedExpander(seed).ring_uniform((checks, lin.out_features), self.ring.k, "u", key)
                    return u, uw
                from pgw.core.freivalds import P31, prime_check_vectors

                if field != "p31" or bool(((uw < 0) | (uw >= P31)).any()):
                    uw.zero_()
                    raise MaskStoreError(f"segment {h.segment_id}: {key} carries check words outside F_p",
                                         details={"segment_id": h.segment_id, "linear": key})
                return prime_check_vectors(seed, checks, lin.out_features, key), uw

            skey = (h.fingerprint, h.ring, ex.ext.segment_id, ex.seed_id(), key, str(checks), field or "ring")
            token: tuple[str, ...] = (ex.ext.segment_id, key)
            if field == "p61":
                from pgw.maskstore.fused2 import P61_TAG

                token = (ex.ext.segment_id, key, P61_TAG)
            elif field is not None:
                from pgw.core.freivalds import PRIME_TAG

                token = (ex.ext.segment_id, key, PRIME_TAG)
            hit = _SHARED_CHECKS.acquire(skey, build, token)  # type: ignore[arg-type]
            self._uw_cache[(ei, key)] = hit
            self._uw_keys[(ei, key)] = skey
        return hit.u, hit.uw

    # ---- lifecycle -------------------------------------------------------------------------------
    def close(self) -> None:
        """Zeroize in-memory secrets and burn unused rows (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Claims being derived on other threads read the segment files and keys wiped below: wait for them
            # (bounded: one block's rows each). A claim not started yet finds the reservation closed and fails.
            while self._claims_busy:
                self._claims_idle.wait(1.0)
            # Native trip leases: no more rows, in-flight trips fail closed, keys zeroized, chunks
            # zeroed once no trip reads them; the cursor is the lease's (rows handed out).
            for lk, lease in self._lease.items():
                self._cursor[lk] = int(lease.close())
            self._lease.clear()
            # Leases prepared ahead, never attached: no row was handed out (the cursors are not theirs).
            for nl, _, _ in self._next.values():
                nl.close()
            self._next.clear()
            for _, buf in self._chunk_cache.values():
                _zero(buf)
            self._chunk_cache.clear()
            for _, fut in self._ahead.values():
                self._ahead_discard(fut)
            self._ahead.clear()
            # Shared Freivalds vectors: zeroed when the last open reservation of the segment closes.
            self._uw_cache.clear()
            for skey in self._uw_keys.values():
                _SHARED_CHECKS.release(skey)
            self._uw_keys.clear()
            for rk in self._rkey_cache.values():
                _zero(rk)
            self._rkey_cache.clear()
            # Prefetched rows never handed out: zeroed, and burned like every row past the cursors.
            self.staged_burned = sum(st.left for st in self._stage.values())
            for st in self._stage.values():
                st.wipe()
            self._stage.clear()
            self._staged_bytes = 0
            for e in self._extents:
                e.wipe()
            used = max(self._cursor.values(), default=0)
            burned = self._slots - used
        _live_discard(self.id)
        store, self._store = self._store, None
        if store is not None:
            store._on_reservation_closed(self, burned)

    def __enter__(self) -> MaskReservation:
        return self

    def __exit__(self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort; close() is the contract
        if not getattr(self, "_closed", True):
            # Do not touch the store from a finalizer (locks); the lease is cleaned up by gc().
            self._store = None
            with contextlib.suppress(Exception):
                self.close()


class MaskClaim:
    """The next ``rows`` rows of one linear of a :class:`MaskReservation`, claimed by
    :meth:`MaskReservation.take_claim` (the cursor is already past them) and not derived yet.

    :meth:`derive` returns ``(r, W r)`` of exactly those slots, once, on any thread; it touches none of the
    reservation's caches (its own copy of the ``r`` stream key, its own buffers), so several claims can be
    derived side by side. The ``W r`` chunks of the rows are read from the segment file in one read and each is
    authenticated and decrypted exactly as :meth:`MaskReservation.take_checked` does (the same key, nonce and
    tag check per chunk; a failed tag zeroes everything read and raises, and nothing is returned). For ``K = 32``
    a chunk whose rows are all wanted is decrypted straight into the result (no intermediate plaintext copy).
    """

    __slots__ = ("_cols_in", "_cols_out", "_li", "_res", "_rkey", "_seg", "_slot0", "_state", "rows")

    def __init__(self, res: MaskReservation, seg: SegmentFile, rkey: bytearray, li: int, lin: SegmentLinear,
                 slot0: int, rows: int):
        self._res = res
        self._seg = seg
        self._rkey = rkey  #: this claim's own copy of the extent's ``r`` stream key (zeroed after use)
        self._li = li
        self._cols_in = int(lin.in_features)
        self._cols_out = int(lin.out_features)
        self._slot0 = slot0
        self.rows = rows
        self._state = 0  # 0: claimed, 1: derived or discarded

    def discard(self) -> None:
        """Give the claim up without deriving it (idempotent): its rows stay burned."""
        with self._res._lock:
            if self._state:
                return
            self._state = 1
        _zero(self._rkey)

    def derive(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(r (rows, n) int64, W r (rows, m) uint32 for K <= 32 else int64)``: what ``take_checked`` returns.

        Raises:
            MaskReuseError: derived or discarded before, or the reservation was closed meanwhile.
            MaskStoreError: read or authentication failure (nothing is returned; the rows stay consumed).
        """
        res = self._res
        with res._lock:
            if self._state:
                raise MaskReuseError("mask claim was already used")
            self._state = 1
            if res._closed:
                _zero(self._rkey)
                raise MaskReuseError("mask reservation is closed; its unused rows were burned")
            res._claims_busy += 1
        r: torch.Tensor | None = None
        try:
            r = _mask_rows_keyed(self._rkey, self._cols_in, res.ring.k, self._slot0, self.rows)
            t = time.perf_counter()
            wr = self._read_wr(res.ring.k)
            dt = time.perf_counter() - t
            with _READ_STATS_LOCK:
                READ_STATS[0] += dt
                READ_STATS[1] += self.rows * self._cols_out * (res.ring.k // 8)
                READ_STATS[2] += 1
            return r, wr
        except BaseException:
            if r is not None:
                r.numpy().fill(0)
            raise
        finally:
            _zero(self._rkey)
            with res._lock:
                res._claims_busy -= 1
                if not res._claims_busy:
                    res._claims_idle.notify_all()

    def _read_wr(self, k: int) -> torch.Tensor:
        seg, layout = self._seg, self._seg.layout
        cs = seg.header.chunk_slots
        cols, rows, slot0, li = self._cols_out, self.rows, self._slot0, self._li
        j0, j1 = slot0 // cs, (slot0 + rows - 1) // cs
        refs = [layout.wr_chunk(li, j) for j in range(j0, j1 + 1)]
        narrow = _native_unpack32 and k <= 32
        direct = narrow and k == 32 and _LITTLE_ENDIAN  # packed 4-byte little-endian words are the uint32 rows
        dest = np.empty((rows, cols), dtype=np.uint32 if narrow else np.int64)
        row_bytes = cols * layout.bpe
        tmp: bytearray | None = None
        if direct and _native_open_span and seg._f is not None and seg._dek is not None:
            # one native call for the whole span, the GIL released: same key, nonce, associated data and tag
            # check per chunk; whole chunks are decrypted in place in ``dest``, any failure zeroes all of it
            jobs = []
            done = 0
            for j, ref in zip(range(j0, j1 + 1), refs, strict=True):
                in_chunk = slot0 + done - j * cs
                n = min(rows - done, layout.chunk_rows(j) - in_chunk)
                jobs.append((ref.index, ref.offset, ref.plain_len, in_chunk * row_bytes, n * row_bytes,
                             done * row_bytes))
                done += n
            try:
                native.fast.chunks_open_span(seg._dek, seg._nonce_prefix, seg.header_digest, seg._f.fileno(), jobs,
                                             dest.view(np.uint8).reshape(-1))
            except ValueError as exc:
                dest.fill(0)
                if not str(exc).startswith("auth: chunk "):
                    raise
                idx = int(str(exc).split()[2])
                raise MaskStoreError(
                    f"segment {seg.header.segment_id}: chunk {idx} failed authentication (corrupt or tampered)",
                    details={"segment_id": seg.header.segment_id, "chunk": idx},
                ) from exc
            except OSError as exc:
                dest.fill(0)
                raise MaskStoreError(f"read error in segment {seg.header.segment_id}: {exc}") from exc
            except BaseException:
                dest.fill(0)
                raise
            return torch.from_numpy(dest)
        try:
            ct = memoryview(seg.read_span(refs[0], refs[-1]))
            out = memoryview(dest).cast("B") if direct else None
            base = refs[0].offset
            done = 0
            for j, ref in zip(range(j0, j1 + 1), refs, strict=True):
                in_chunk = slot0 + done - j * cs
                have = layout.chunk_rows(j)
                n = min(rows - done, have - in_chunk)
                part = ct[ref.offset - base : ref.offset - base + ref.cipher_len]
                if out is not None and in_chunk == 0 and n == have:
                    seg.decrypt_span_into(ref, part, out[done * row_bytes : (done + n) * row_bytes])
                else:
                    if tmp is None or len(tmp) != ref.plain_len:
                        if tmp is not None:
                            _zero(tmp)
                        tmp = bytearray(ref.plain_len)
                    seg.decrypt_span_into(ref, part, memoryview(tmp))
                    if out is not None:
                        out[done * row_bytes : (done + n) * row_bytes] = memoryview(tmp)[
                            in_chunk * row_bytes : (in_chunk + n) * row_bytes]
                    else:
                        unpack = native.fast.unpack_rows_u32 if narrow else native.fast.unpack_rows
                        piece = unpack(tmp, in_chunk, n, cols, k)
                        dest[done : done + n] = piece
                        piece.fill(0)  # decoded W r rows: secret-derived
                    _zero(tmp)
                done += n
        except BaseException:
            dest.fill(0)  # a failed chunk discards the whole read
            raise
        finally:
            if tmp is not None:
                _zero(tmp)
        return torch.from_numpy(dest)


_LITTLE_ENDIAN = bool(np.little_endian)
_READ_STATS_LOCK = threading.Lock()

_native_unpack = native.native_available("unpack_rows")
_native_mask_rows = native.native_available("mask_rows")
_native_mask_rows_key = native.native_available("mask_rows_with_key")
_native_unpack32 = native.native_available("unpack_rows_u32")
_native_open_span = native.native_available("chunks_open_span")


#: ``r`` outputs of at most this many bytes use the native ChaCha20 (call overhead dominates) ...
_NATIVE_PAD_SMALL = 8 << 10
#: ... and of at least this many (the native side splits them over threads). In between, OpenSSL's
#: AVX-512 ChaCha20 writing straight into the output (``pgw.core.prng._ring_stream_into``) measured
#: 2-2.5x faster than the single-threaded native keystream (3.9 vs 1.4-1.8 GB/s per core).
_NATIVE_PAD_LARGE = 8 << 20


def _native_pad(nbytes: int) -> bool:
    return nbytes <= _NATIVE_PAD_SMALL or nbytes >= _NATIVE_PAD_LARGE


def _mask_rows(seed: bytes, cols: int, k: int, slot0: int, rows: int, key: str) -> torch.Tensor:
    """The one-time pad rows ``r`` (``SeedExpander(seed).ring_uniform_rows(..., "r", key)``).

    Both implementations are bit-identical; each is used where it measured faster."""
    if _native_mask_rows and _native_pad(rows * cols * 8):
        return torch.from_numpy(native.fast.mask_rows(seed, ["r", key], cols, k, slot0, rows))
    return SeedExpander(seed).ring_uniform_rows(cols, k, slot0, rows, "r", key)


def _mask_rows_keyed(key: bytearray, cols: int, k: int, slot0: int, rows: int) -> torch.Tensor:
    """:func:`_mask_rows` from the stream key (``SeedExpander.stream_key(seed, "r", linear)``)."""
    if _native_mask_rows_key and _native_pad(rows * cols * 8):
        return torch.from_numpy(native.fast.mask_rows_with_key(key, cols, k, slot0, rows))
    return SeedExpander.ring_uniform_rows_with_key(key, cols, k, slot0, rows)


_native_claim = native.native_available("claim_rows_many")
_native_lease = native.native_available("TripLease")

#: Most ``W r`` bytes (``PGW_TRIP_LEASE_BYTES``, default 1 MiB) and rows (``PGW_TRIP_LEASE_ROWS``, 16) one
#: native trip lease decrypts ahead (at least the rest of the current chunk). Bounds the decrypted rows a
#: session holds per linear; larger leases amortize the per-lease Python work over more trips.
try:
    TRIP_LEASE_BYTES = max(1, int(os.environ.get("PGW_TRIP_LEASE_BYTES", "") or (1 << 20)))
    TRIP_LEASE_ROWS = max(1, int(os.environ.get("PGW_TRIP_LEASE_ROWS", "") or 16))
except ValueError:  # pragma: no cover - bad environment value: defaults
    TRIP_LEASE_BYTES, TRIP_LEASE_ROWS = 1 << 20, 16
#: A lease derives its next row's ``r`` on a helper thread after each 1-row trip (``PGW_TRIP_R_AHEAD``,
#: default on with ``PGW_TRIP_NATIVE``): the same keystream bytes, used only by the trip that takes that
#: row (zeroed if the lease detaches, closes or the row is taken before it is ready).
TRIP_R_AHEAD = os.environ.get("PGW_TRIP_R_AHEAD", "1").strip().lower() not in ("0", "false", "no", "off")
#: The ``W r`` chunk a linear's next trip lease will need is read, authenticated and decrypted ahead on a
#: helper thread (``PGW_TRIP_DECRYPT_AHEAD``, default off; needs ``PGW_TRIP_NATIVE``): native AES-256-GCM
#: with the GIL released (``pgw_fast.chunk_open_into``), so the main core no longer pays the lease refill.
#: Only chunks holding rows this reservation already owns, in order (the next chunk of the lease's
#: extent, or the first one of the next extent); a buffer decrypted ahead is handed to exactly one lease
#: (the rows stay single use: a lease takes each row once) or zeroed (close, a different chunk needed, a
#: failure). Authentication failures raise when the lease needs the chunk (fail closed, as inline).
TRIP_DECRYPT_AHEAD = os.environ.get("PGW_TRIP_DECRYPT_AHEAD", "0").strip().lower() in ("1", "true", "yes", "on")
#: The next trip lease of a linear is prepared ahead on the lease-ahead thread (``PGW_TRIP_LEASE_AHEAD``, default
#: off; needs ``PGW_TRIP_NATIVE`` and :data:`TRIP_DECRYPT_AHEAD`; the SDK turns it on): the ``W r`` chunks
#: decrypted ahead, the extent's soundness check and the native ``TripLease`` built off the plaintext thread
#: (:meth:`MaskReservation.lease_ahead`). The lease covers rows the reservation already holds (nothing reserved,
#: nothing taken, the cursor unmoved), hands out no row until :meth:`MaskReservation.trip_lease` attaches it at its
#: first row, and is closed (zeroed) otherwise and at close. Same rows, values and outputs (timing only).
TRIP_LEASE_AHEAD = os.environ.get("PGW_TRIP_LEASE_AHEAD", "0").strip().lower() in ("1", "true", "yes", "on")
#: Process-wide trip lease counts (statistics, benchmarks): made inline on the caller's thread, prepared ahead,
#: attached from ahead, prepared ahead and closed unused for another row or policy (closed at close: not counted).
LEASE_COUNTS = {"inline": 0, "ahead": 0, "ahead_used": 0, "ahead_dropped": 0}
_native_open = native.native_available("chunk_open_into")
_AHEAD_POOL: Any = None
_AHEAD_POOL_LOCK = threading.Lock()


def _ahead_pool() -> Any:
    global _AHEAD_POOL
    with _AHEAD_POOL_LOCK:
        if _AHEAD_POOL is None:
            from concurrent.futures import ThreadPoolExecutor

            _AHEAD_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pgw-wr-ahead")
        return _AHEAD_POOL


def _open_chunk(seg: Any, ref: Any) -> bytearray:
    """:meth:`SegmentFile.decrypt_into` (same plaintext, same errors) with the read and the cipher in native
    code, GIL released (``pgw_fast.chunk_open_into``); falls back to ``decrypt_into`` without it."""
    if not _native_open or not isinstance(seg, SegmentFile):
        return _decrypt_buf(seg, ref)
    dek, f = seg._dek, seg._f
    if dek is None or f is None:
        raise MaskStoreError("segment data key not available")
    out = bytearray(ref.plain_len)
    try:
        native.fast.chunk_open_into(dek, chunk_nonce(seg._nonce_prefix, ref.index),
                                    chunk_aad(seg.header_digest, ref.index), f.fileno(), ref.offset,
                                    ref.cipher_len, out)
    except ValueError as exc:
        _zero(out)
        raise MaskStoreError(
            f"segment {seg.header.segment_id}: chunk {ref.index} failed authentication (corrupt or tampered)",
            details={"segment_id": seg.header.segment_id, "chunk": ref.index},
        ) from exc
    except OSError as exc:
        _zero(out)
        raise MaskStoreError(f"read error in segment {seg.header.segment_id}: {exc}") from exc
    return out


def _open_chunks(seg: Any, refs: Sequence[tuple[int, Any]]) -> dict[int, bytearray]:
    """:func:`_open_chunk` of every ``(chunk index, ref)``; on any failure the chunks already decrypted are
    zeroed before the error propagates."""
    out: dict[int, bytearray] = {}
    try:
        for j, ref in refs:
            out[j] = _open_chunk(seg, ref)
    except BaseException:
        for b in out.values():
            _zero(b)
        raise
    return out


def _zero_done(fut: Any) -> None:
    """Done callback of a discarded decrypt-ahead job: zero its plaintext."""
    if not fut.cancelled() and fut.exception() is None:
        for b in fut.result().values():
            _zero(b)

#: Threads of the native batched claim (``PGW_MASK_CLAIM_THREADS``; 0 = automatic: the CPU count,
#: bounded by the work: about one thread per 256 KiB of output).
try:
    CLAIM_THREADS = max(0, int(os.environ.get("PGW_MASK_CLAIM_THREADS", "0") or 0))
except ValueError:  # pragma: no cover - bad environment value: automatic
    CLAIM_THREADS = 0


def take_checked_many(
    requests: Sequence[tuple[Any, LinearId | str, int, bool]], *, threads: int | None = None
) -> list[tuple[int, torch.Tensor, torch.Tensor, tuple[tuple[str, str], np.ndarray, np.ndarray] | None]]:
    """``[res.take_checked(lid, max_rows, checks) for res, lid, max_rows, checks in requests]``, batched.

    The batched-decode claim: one call takes the next rows of many ``(session, linear)`` pairs. Every
    request gets exactly the rows the sequential loop would give it (same order per reservation and
    linear, same values, bit for bit). With the native extension the pads ``r`` and the ``W r`` rows
    of all requests are produced by one ``pgw_fast.claim_rows_many`` call on several threads with the
    GIL released, instead of two native calls plus Python glue per request.

    All reservation locks of the batch are held (in a fixed order) from the first cursor move until
    the outputs exist, so a concurrent ``prefetch``/``take`` of the same reservation never sees a
    half-done batch and no chunk buffer a job reads is replaced or zeroed underneath it. Single use is
    unchanged: each cursor advances before anything is derived. On failure, the rows handed out so
    far stay consumed (burned) and every output already produced is zeroed.

    Requests on reservations that are not plain :class:`MaskReservation` objects (rings chained with
    the store, test doubles), K > 32 rings, or builds without the native function fall back to the
    sequential loop. ``threads``: native threads (``None``: ``PGW_MASK_CLAIM_THREADS``, 0 = auto).

    Raises:
        Whatever ``take_checked`` raises; nothing of a batch whose request is invalid (closed or
        exhausted reservation, unknown linear, ``max_rows <= 0``) is consumed when it can be detected
        before the first cursor moves.
    """
    reqs = list(requests)
    fast = (
        _native_claim
        and all(_batched_claim_ok(r[0]) and r[0].ring.k <= 32 for r in reqs)
        and len({r[0].ring.k for r in reqs}) <= 1  # one native call unpacks/reduces with one ring width
    )
    if not fast or not reqs:
        out: list[Any] = []
        try:
            for res, lid, rows, chk in reqs:
                out.append(res.take_checked(lid, rows, chk))
        except BaseException:
            for o in out:
                _wipe_claim(o)
            raise
        return out
    keys: list[str] = []
    for res, lid, rows, _ in reqs:
        keys.append(res._key(lid))
        if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
            raise ConfigError(f"rows must be a positive int, got {rows!r}")
    uniq: dict[int, MaskReservation] = {}
    for r in reqs:
        uniq.setdefault(id(r[0]), r[0])
    locks = [uniq[i]._lock for i in sorted(uniq)]
    nthreads = CLAIM_THREADS if threads is None else max(0, int(threads))
    k = reqs[0][0].ring.k
    results: list[Any] = [None] * len(reqs)
    jobs: list[tuple[Any, ...]] = []
    job_at: list[int] = []  # request index of each job
    job_meta: list[tuple[int, Any]] = []  # (rows, checks) of each job
    deferred: list[bytearray] = []
    ends: dict[int, list[tuple[int, str]]] = {i: [] for i in uniq}
    pending: set[int] = set()

    def flush() -> None:
        """Run the queued jobs; then zero replaced buffers and do extent-end cleanups."""
        try:
            if jobs:
                with _SlabSource.pinned(jobs) as ready:
                    outs = native.fast.claim_rows_many(ready, k, nthreads)
                for i, (rows, chk), (r_np, wr_np) in zip(job_at, job_meta, outs, strict=True):
                    results[i] = (rows, torch.from_numpy(r_np), torch.from_numpy(wr_np), chk)
        finally:
            jobs.clear()
            job_at.clear()
            job_meta.clear()
            pending.clear()
            for buf in deferred:
                _zero(buf)
            deferred.clear()
            for rid, e in ends.items():
                uniq[rid]._claim_finish_locked(e)
                e.clear()

    for lk in locks:
        lk.acquire()
    try:
        # pre-check what can be checked without moving a cursor (closed, exhausted)
        need: dict[tuple[int, str], int] = {}
        for (res, _, _, _), key in zip(reqs, keys, strict=True):
            res._alive()
            need[(id(res), key)] = need.get((id(res), key), 0) + 1
        for (rid, key), n in need.items():
            res = uniq[rid]
            if res._slots - res._cur_locked(key) < n:  # each request takes at least one row
                raise MaskExhaustedError(
                    "mask reservation exhausted",
                    details={"linear": key, "needed": n, "remaining": res._slots - res._cur_locked(key)},
                )
        try:
            for i, ((res, _, rows, chk), key) in enumerate(zip(reqs, keys, strict=True)):
                if jobs and res._claim_needs_slow_locked(key, rows):
                    flush()  # the ordinary path may replace or zero a chunk buffer a queued job reads
                p = res._claim_plan_locked(key, rows, chk, pending, deferred, ends[id(res)])
                if p[0] == "done":
                    results[i] = (p[1], p[2], p[3], p[4])
                else:
                    jobs.append(p[2])
                    job_at.append(i)
                    job_meta.append((p[1], p[3]))
            flush()
        except BaseException:
            jobs.clear()
            for o in results:
                if o is not None:
                    _wipe_claim(o)
            with contextlib.suppress(Exception):
                flush()  # zero replaced buffers, extent-end cleanups (no jobs left to run)
            raise
    finally:
        for lk in reversed(locks):
            lk.release()
    return results


def _batched_claim_ok(res: Any) -> bool:
    """Plain reservations, and subclasses that declare ``batched_claim`` (ring reservations)."""
    t = type(res)
    return t is MaskReservation or (isinstance(res, MaskReservation) and bool(getattr(t, "batched_claim", False)))


class _SlabSource:
    """Placeholder ``buf`` of a native claim job whose ``W r`` rows live in a ring slab.

    :meth:`pinned` takes every involved slab lock (fixed order), re-checks each slab (ring open, same
    generation, readable; ``RamSegment.wr_view_locked``) and swaps in views of the slab memory; the
    locks stay held until the native call returned, exactly as a copy-out holds the slab lock."""

    __slots__ = ("li", "seg")

    def __init__(self, seg: Any, li: int):
        self.seg = seg
        self.li = li

    @staticmethod
    @contextlib.contextmanager
    def pinned(jobs: list[tuple[Any, ...]]) -> Iterator[list[tuple[Any, ...]]]:
        srcs = [j[3] for j in jobs if isinstance(j[3], _SlabSource)]
        if not srcs:
            yield jobs
            return
        locks: dict[int, Any] = {}
        for src in srcs:
            lk = src.seg.slab_lock
            locks.setdefault(id(lk), lk)
        order = [locks[i] for i in sorted(locks)]
        views: list[memoryview] = []
        held: list[Any] = []
        try:
            for lk in order:
                lk.acquire()
                held.append(lk)
            ready = []
            for j in jobs:
                if isinstance(j[3], _SlabSource):
                    v = j[3].seg.wr_view_locked(j[3].li)
                    views.append(v)
                    j = (*j[:3], v, *j[4:])
                ready.append(j)
            yield ready
        finally:
            for v in views:
                v.release()
            for lk in reversed(held):
                lk.release()


def _wipe_claim(o: Any) -> None:
    for t in (o[1], o[2]):
        if isinstance(t, torch.Tensor) and t.numel():
            t.numpy().fill(0)


def _decrypt_buf(seg: Any, ref: Any, reuse: bytearray | None = None) -> bytearray:
    """Decrypt a chunk into a zeroable bytearray (segment readers without ``decrypt_into``: copy).

    ``reuse``: a zeroed chunk buffer the caller is done with; :class:`SegmentFile` decrypts into it
    when its size matches (saves a fresh allocation and its page faults per chunk)."""
    if reuse is not None and isinstance(seg, SegmentFile) and len(reuse) == ref.plain_len:
        return seg.decrypt_into(ref, reuse)
    into = getattr(seg, "decrypt_into", None)
    if into is not None:
        return into(ref)  # type: ignore[no-any-return]
    plain = seg.decrypt(ref)
    out = bytearray(plain)
    del plain
    return out


#: ``[seconds, bytes, calls]`` of the ``W r`` reads of this process (file or RAM segment: read, authenticate,
#: decode), all reservations together: counters for profiles and benches (not exact under concurrent reads).
READ_STATS: list[float] = [0.0, 0, 0]


def _read_threads() -> int:
    """Threads that read, authenticate and decode the ``W r`` chunks of one take of many rows (a prompt block)
    side by side: ``PGW_MASK_READ_THREADS`` (0 or 1: one by one, as always), else by the CPUs this process may
    use: a quarter of them, between 2 and 6 (1 on a machine of fewer than 4). The values do not depend on it."""
    raw = os.environ.get("PGW_MASK_READ_THREADS", "").strip()
    if raw.isdigit():
        return min(32, int(raw))
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):  # not Linux
        cpus = os.cpu_count() or 1
    return 1 if cpus < 4 else max(2, min(6, cpus // 4))


#: ``W r`` bytes of one take from which its chunks are read side by side (a prompt block of a wide linear).
_READ_MANY_BYTES = 4 << 20
_READ_POOL: ThreadPoolExecutor | None = None
_READ_POOL_LOCK = threading.Lock()
_READ_POOL_N = -1


def _read_pool(chunks: int) -> ThreadPoolExecutor | None:
    """The process-wide pool of :func:`_read_threads` threads (made on first use), or ``None`` when the setting
    is one thread or the read has fewer than three chunks."""
    global _READ_POOL, _READ_POOL_N
    if chunks < 3:
        return None
    if _READ_POOL_N < 0:
        with _READ_POOL_LOCK:
            if _READ_POOL_N < 0:
                n = _read_threads()
                if n >= 2:
                    _READ_POOL = ThreadPoolExecutor(max_workers=n, thread_name_prefix="pgw-mask-read")
                _READ_POOL_N = n
    return _READ_POOL


def _zero(buf: bytearray | memoryview) -> None:
    """Overwrite ``buf`` with zeros in place (no temporary allocation)."""
    if len(buf):
        a = np.frombuffer(buf, dtype=np.uint8)
        a.fill(0)
        del a  # release the buffer export


# =================================================================================================
# Writer
# =================================================================================================
class SegmentWriter:
    """Writes one segment (factory side). Obtain via :meth:`MaskStore.writer`.

    Usage::

        with store.writer(fp, ring, specs, slots=4096, seed=seed, checks=2) as w:
            for lid in ids:
                w.write_linear(lid, wr_rows, u_w)   # wr (slots, m), uW (checks, n)
        # commit on successful exit: fsync + atomic rename; abort deletes the temp file

    ``write_linear`` may be called several times per linear with consecutive row chunks of any size;
    linears may come in any order. ``uW`` must be identical on every call for a linear.

    With the native extension (``pgw_fast.seal_ring_chunks``) the whole chunks of each call are
    range-checked, packed, encrypted and written by Rust threads straight from the ``W r`` tensor
    (GIL released, plaintext only in zeroized scratch buffers); only the rows of a chunk that
    straddles two calls go through the pending buffer. The file is byte-identical either way.
    """

    def __init__(
        self,
        store: MaskStore,
        header: SegmentHeader,
        final_path: Path,
        dek: bytes,
        seed: bytes,
        *,
        use_native: bool | None = None,
    ):
        self._store = store
        self.header = header
        self.segment_id = header.segment_id
        self.ring = header.ring_params
        self._seed = bytearray(seed)
        self._seed_hash = seed_hash(seed)
        self._raw = RawSegmentWriter(final_path, header, dek, fsync=store.settings.fsync, use_native=use_native)
        self._layout = self._raw.layout
        self._linears = {lin.id: (i, lin) for i, lin in enumerate(header.linears)}
        self._rows_done: dict[str, int] = dict.fromkeys(self._linears, 0)
        self._pending: dict[str, bytearray] = {k: bytearray() for k in self._linears}
        self._uw: dict[str, bytes] = {}
        self._state = "open"
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return f"SegmentWriter(segment_id={self.segment_id}, slots={self.header.slots}, state={self._state})"

    def _check_tensor(self, t: torch.Tensor, shape: tuple[int, int], what: str) -> None:
        if not isinstance(t, torch.Tensor) or t.dtype != torch.int64:
            raise ShapeError(f"{what} must be an int64 tensor")
        if tuple(t.shape) != shape:
            raise ShapeError(f"{what} has shape {tuple(t.shape)}, expected {shape}")
        if t.numel() and (int(t.min()) < 0 or int(t.max()) > self.ring.mask):
            raise ShapeError(f"{what} has values outside the canonical ring range [0, 2^{self.ring.k})")

    def _pack_p61(self, key: str, lin: SegmentLinear, uw: torch.Tensor) -> bytes:
        from pgw.maskstore.fused2 import pack_p61

        if not isinstance(uw, torch.Tensor) or uw.dtype != torch.int64:
            raise ShapeError(f"uW of {key} must be an int64 tensor")
        if tuple(uw.shape) != (self.header.checks, lin.in_features):
            raise ShapeError(f"uW of {key} has shape {tuple(uw.shape)}, expected "
                             f"{(self.header.checks, lin.in_features)}")
        try:
            return pack_p61(uw, (self.header.checks, lin.in_features), f"uW of {key}")
        except MaskStoreError as exc:
            raise ShapeError(exc.message) from None

    def write_linear(self, lid: LinearId | str, wr: torch.Tensor, uw: torch.Tensor) -> None:
        """Encrypt and append ``W r`` rows (may be called in slot chunks, in order) and ``uW``.

        ``wr`` is int64 with values in ``[0, 2^K)``; for ``K <= 32`` it may also be int32 holding
        the low 32 bits of each element (the compact GPU form, as accepted by ``pack_ring``).
        """
        with self._lock:
            if self._state != "open":
                raise MaskStoreError(f"segment writer is {self._state}")
            try:
                self._write_linear_locked(str(lid), wr, uw)
            except BaseException:
                if self._raw.closed:  # a write failed part-way: never accept these rows again
                    self._state = "aborted"
                    self._wipe()
                raise

    def start_writeback(self) -> bool:
        """Start the write-out of the chunks written so far without waiting for it
        (:meth:`pgw.maskstore.segment_io.RawSegmentWriter.start_writeback`): the mask factory calls it after every
        linear, so that the device works while the next linears are computed and :meth:`commit`'s ``fsync`` finds
        little left. A hint only; never an error."""
        with self._lock:
            if self._state != "open":
                return False
            try:
                return self._raw.start_writeback()
            except Exception:  # a hint: any failure is the fsync's to report
                return False

    def _write_linear_locked(self, key: str, wr: torch.Tensor, uw: torch.Tensor) -> None:
        if key not in self._linears:
            raise ConfigError(f"linear {key} is not part of this segment")
        li, lin = self._linears[key]
        if wr.ndim != 2:
            raise ShapeError(f"W r for {key} must be 2-D (rows, {lin.out_features})")
        rows = int(wr.shape[0])
        if rows <= 0:
            raise ShapeError("W r chunk has no rows")
        done = self._rows_done[key]
        if done + rows > self.header.slots:
            raise ShapeError(f"{key}: {done + rows} rows exceed the segment's {self.header.slots} slots")
        if isinstance(wr, torch.Tensor) and wr.dtype == torch.int32 and self.ring.k <= 32:
            if self._raw.native:
                self._write_linear_native(key, li, lin, wr, uw, rows, done)
                return
            wr = wr.cpu().to(torch.int64) & 0xFFFFFFFF  # low 32 bits, unsigned
        elif self._raw.native:
            self._write_linear_native(key, li, lin, wr, uw, rows, done)
            return
        self._check_tensor(wr.cpu(), (rows, lin.out_features), f"W r of {key}")
        uw_c = uw.cpu()
        if self.header.check_field == "p61":  # fused2: 8-byte words below 2^61 - 1 (not ring elements)
            packed_uw = self._pack_p61(key, lin, uw_c)
        else:
            self._check_tensor(uw_c, (self.header.checks, lin.in_features), f"uW of {key}")
            packed_uw = pack_ring(uw_c, self.ring)
        prev = self._uw.get(key)
        if prev is None:
            self._uw[key] = packed_uw
        elif not hmac.compare_digest(prev, packed_uw):
            raise MaskStoreError(f"uW of {key} changed between chunks")
        pend = self._pending[key]
        pend += pack_ring(wr, self.ring)
        self._rows_done[key] = done + rows
        self._flush(key, li, lin)

    def _write_linear_native(
        self, key: str, li: int, lin: SegmentLinear, wr: torch.Tensor, uw: torch.Tensor, rows: int, done: int
    ) -> None:
        """:meth:`write_linear` through ``pgw_fast.seal_ring_chunks`` (same checks, same bytes).

        Whole chunks are written straight from ``wr``; the rows that complete a chunk begun by the
        previous call (head) or begin one finished by the next call (tail) go through the pending
        buffer as in the Python path. Every check runs before anything is written or recorded.
        """
        what = f"W r of {key}"
        k = self.ring.k
        compact = isinstance(wr, torch.Tensor) and wr.dtype == torch.int32 and k <= 32
        if not isinstance(wr, torch.Tensor) or not (wr.dtype == torch.int64 or compact):
            raise ShapeError(f"{what} must be an int64 tensor")
        if tuple(wr.shape) != (rows, lin.out_features):
            raise ShapeError(f"{what} has shape {tuple(wr.shape)}, expected {(rows, lin.out_features)}")
        vals = np.ascontiguousarray(wr.detach().cpu().numpy())
        range_err = f"{what} has values outside the canonical ring range [0, 2^{k})"
        try:  # uW checks first, but an out-of-range W r is reported first (as in the Python path)
            # Same checks as _check_tensor, in numpy: torch's threaded min/max costs milliseconds per
            # call on a busy host even for the small uW.
            uw_what = f"uW of {key}"
            uw_shape = (self.header.checks, lin.in_features)
            if not isinstance(uw, torch.Tensor) or uw.dtype != torch.int64:
                raise ShapeError(f"{uw_what} must be an int64 tensor")
            if tuple(uw.shape) != uw_shape:
                raise ShapeError(f"{uw_what} has shape {tuple(uw.shape)}, expected {uw_shape}")
            uw_np = uw.detach().cpu().numpy()
            if self.header.check_field == "p61":  # fused2: 8-byte words below 2^61 - 1 (not ring elements)
                packed_uw = self._pack_p61(key, lin, uw)
            else:
                if uw_np.size and (int(uw_np.min()) < 0 or int(uw_np.max()) > self.ring.mask):
                    raise ShapeError(f"{uw_what} has values outside the canonical ring range [0, 2^{k})")
                packed_uw = pack_ring(uw_np, self.ring)
            prev = self._uw.get(key)
            if prev is not None and not hmac.compare_digest(prev, packed_uw):
                raise MaskStoreError(f"uW of {key} changed between chunks")
        except (ShapeError, MaskStoreError):
            if not self._raw.write_ring_chunks(vals, k, []):  # range check only
                raise ShapeError(range_err) from None
            raise
        lay = self._layout
        cs = self.header.chunk_slots
        row_bytes = lin.out_features * lay.bpe
        pend = self._pending[key]
        j0, partial = divmod(done, cs)
        if len(pend) != partial * row_bytes:  # pragma: no cover - invariant of _flush
            raise MaskStoreError(f"{key}: pending rows out of step")
        head = min(rows, lay.chunk_rows(j0) - partial) if partial else 0
        jobs = []
        r = head
        while r < rows:
            j = (done + r) // cs
            n = lay.chunk_rows(j)
            if r + n > rows:
                break
            jobs.append((lay.wr_chunk(li, j), r, n))
            r += n
        if not self._raw.write_ring_chunks(vals, k, jobs):
            raise ShapeError(range_err)
        if prev is None:
            self._uw[key] = packed_uw
        self._rows_done[key] = done + rows
        if head:
            pend += pack_ring(vals[:head], self.ring)
            need = lay.chunk_rows(j0) * row_bytes
            if len(pend) == need:
                self._raw.write_chunk(lay.wr_chunk(li, j0), pend)
                _zero_prefix(pend, need)
                del pend[:need]
        if r < rows:
            pend += pack_ring(vals[r:], self.ring)

    def _flush(self, key: str, li: int, lin: SegmentLinear) -> None:
        cs = self.header.chunk_slots
        row_bytes = lin.out_features * self._layout.bpe
        pend = self._pending[key]
        written_rows = self._rows_done[key] - len(pend) // row_bytes
        while pend:
            j = written_rows // cs
            need = self._layout.chunk_rows(j) * row_bytes
            if len(pend) < need:
                break
            self._raw.write_chunk(self._layout.wr_chunk(li, j), memoryview(pend)[:need])
            _zero_prefix(pend, need)
            del pend[:need]
            written_rows += self._layout.chunk_rows(j)

    def commit(self) -> str:
        """Finalize; returns the segment id."""
        with self._lock:
            if self._state == "committed":
                return self.segment_id
            if self._state != "open":
                raise MaskStoreError(f"segment writer is {self._state}")
            try:
                missing = [k for k, n in self._rows_done.items() if n != self.header.slots]
                if missing:
                    raise MaskStoreError(
                        f"segment incomplete: {len(missing)} linears lack rows (first {missing[0]})",
                        details={"segment_id": self.segment_id},
                    )
                secrets = bytearray(self._seed)
                for lin in self.header.linears:
                    secrets += self._uw[lin.id]
                self._raw.write_chunk(self._layout.secrets_chunk(), secrets)
                _zero(secrets)
                size = self._raw.publish()
                self._store._register_segment(self.header, self._seed_hash, self._raw.final_path, size)
                self._store._maybe_cold(self.header, self._raw.final_path)
            except BaseException:
                self._state = "aborted"
                self._raw.abort()
                with contextlib.suppress(OSError):
                    if self._raw.final_path.exists() and not self._store._knows_segment(self.segment_id):
                        self._raw.final_path.unlink()
                self._wipe()
                raise
            self._state = "committed"
            self._wipe()
        log.info(
            "committed segment %s: %s %s, %d slots, %.1f MB",
            self.segment_id, short_fingerprint(self.header.fingerprint), self.header.ring, self.header.slots,
            size / 1e6,
        )
        self._store._after_inventory_change(self.header.fingerprint, self.header.ring)
        return self.segment_id

    def abort(self) -> None:
        """Discard the partial segment."""
        with self._lock:
            if self._state != "open":
                return
            self._state = "aborted"
            self._raw.abort()
            self._wipe()
        log.info("aborted segment %s", self.segment_id)

    def _wipe(self) -> None:
        _zero(self._seed)
        for buf in self._pending.values():
            _zero(buf)
        self._pending.clear()
        self._uw.clear()

    def __enter__(self) -> SegmentWriter:
        return self

    def __exit__(self, et: type[BaseException] | None, ev: BaseException | None, tb: TracebackType | None) -> None:
        if et is None:
            self.commit()
        else:
            self.abort()


def _zero_prefix(buf: bytearray, n: int) -> None:
    if n > 0:
        a = np.frombuffer(buf, dtype=np.uint8, count=min(n, len(buf)))
        a.fill(0)
        del a


# =================================================================================================
# Store
# =================================================================================================
#: Filesystem types on which SQLite WAL (shared-memory ``-shm`` file) and ``flock`` are not reliable
#: across hosts. A lost or torn cursor update there re-serves masks (SPEC 3.3).
NETWORK_FS_TYPES = frozenset({
    "nfs", "nfs4", "cifs", "smb3", "smbfs", "ceph", "glusterfs", "lustre", "gpfs", "9p", "afs", "ocfs2", "gfs2",
    "beegfs", "virtiofs",
})


def _mount_fstype(path: Path, mountinfo: str = "/proc/self/mountinfo") -> str | None:
    """Filesystem type of the mount containing ``path`` (longest mount-point prefix), or ``None``."""
    try:
        text = Path(mountinfo).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    target = os.path.realpath(path)
    best_len, best_type = -1, None
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields, rfields = left.split(), right.split()
        if len(fields) < 5 or not rfields:
            continue
        mnt = fields[4].replace("\\040", " ").replace("\\011", "\t").replace("\\134", "\\")
        if target == mnt or target.startswith(mnt.rstrip("/") + "/") or mnt == "/":
            if len(mnt) > best_len:
                best_len, best_type = len(mnt), rfields[0]
    return best_type


def is_network_filesystem(fstype: str | None) -> bool:
    """Whether ``fstype`` (from mountinfo) is a network/cluster/FUSE filesystem."""
    if not fstype:
        return False
    return fstype in NETWORK_FS_TYPES or fstype.startswith("fuse") or fstype.startswith("nfs")


class _ProcessLock:
    """Re-entrant (per thread) lock that also holds an exclusive ``flock`` across processes."""

    def __init__(self, path: Path, timeout: float):
        self.path = path
        self.timeout = timeout
        self._rlock = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    @contextlib.contextmanager
    def hold(self) -> Iterator[None]:
        if not self._rlock.acquire(timeout=self.timeout):
            raise MaskStoreError("timed out waiting for the mask store lock (in-process)")
        try:
            if self._depth == 0:
                self._acquire_flock()
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    self._release_flock()
        finally:
            self._rlock.release()

    def _acquire_flock(self) -> None:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self.timeout
        delay = 0.001
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                    os.close(fd)
                    raise MaskStoreError(f"cannot lock mask store: {exc.strerror}") from exc
            if time.monotonic() >= deadline:
                os.close(fd)
                raise MaskStoreError("timed out waiting for the mask store lock (another process holds it)")
            time.sleep(delay)
            delay = min(delay * 2, 0.05)

    def _release_flock(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


@dataclass
class _Meta:
    store_id: str
    generation: int
    consumed: int
    journal_bound: int
    counter_kind: str
    counter_offset: int
    mac: str


class MaskStore:
    """Directory-backed mask store.

    Layout: ``<root>/<fingerprint>/<ring>/segments/<segment_id>.pgwm`` plus ``<root>/state.sqlite``
    (WAL mode) with per-segment consumption cursors and a global monotonic generation counter.
    Thread- and process-safe (SQLite ``BEGIN IMMEDIATE`` around cursor moves, plus an ``flock``).

    Args:
        settings: Store settings.
        key_provider: KEK provider (wraps segment DEKs; MACs state and journal when supported).
        recipient: X25519 key pair for importing partner segments (SPEC 7.7).
        counter: External monotonic counter; default built from ``settings.counter``.
        trusted_partners: Ed25519 keys of partner factories allowed to deliver segments; default
            built from ``settings.trusted_partner_keys``.
    """

    def __init__(
        self,
        settings: MaskStoreSettings,
        key_provider: KeyProvider,
        *,
        recipient: RecipientKeyPair | None = None,
        counter: MonotonicCounter | None = None,
        trusted_partners: TrustedPartners | None = None,
    ):
        self.settings = settings
        self.root = Path(settings.root)
        self.key_provider = key_provider
        self.recipient = recipient
        if self.recipient is None and settings.recipient_key_file is not None:
            self.recipient = RecipientKeyPair(settings.recipient_key_file)
        self.trusted_partners = (
            trusted_partners if trusted_partners is not None else TrustedPartners(settings.trusted_partner_keys)
        )
        self._pid = os.getpid()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        fstype = _mount_fstype(self.root)
        if is_network_filesystem(fstype):
            if not settings.allow_network_filesystem:
                raise ConfigError(
                    f"mask store root {self.root} is on a network filesystem ({fstype}): SQLite WAL and flock "
                    "are not reliable there and a lost cursor write would re-serve masks. Use a local disk or a "
                    "ReadWriteOnce volume, never share a store between hosts (deliver partner segments with "
                    "'pgw maskstore import'), or set allow_network_filesystem if this filesystem is known safe",
                    details={"root": str(self.root), "fstype": fstype},
                )
            log.warning("mask store %s is on a network filesystem (%s) (allow_network_filesystem)", self.root, fstype)
        self._lock = _ProcessLock(self.root / ".lock", settings.lock_timeout_s)
        self._conn: sqlite3.Connection | None = connect(
            self.root / "state.sqlite", timeout=settings.lock_timeout_s, fsync=settings.fsync
        )
        self._mac_ok = self._probe_mac()
        self.counter = counter if counter is not None else self._build_counter()
        self._journal: GenerationJournal | None = None
        self._dek_cache: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._listeners: list[LowWaterListener] = []
        self._below: dict[tuple[str, str], bool] = {}
        #: Reservations of this process that are not closed (None while being constructed).
        self._open_reservations: dict[str, MaskReservation | None] = {}
        #: (fingerprint, ring) -> linears every reservation must cover (:meth:`require_linears`).
        self._required: dict[tuple[str, str], frozenset[str]] = {}
        #: segment id -> linear ids its header lists (headers are immutable; read once).
        self._seg_linears: dict[str, frozenset[str]] = {}
        self._tainted: str | None = None
        self._verified = False
        #: Test hook: called with a point name ("after_commit", "after_witness").
        self._fault_hook: Callable[[str], None] | None = None
        #: fd of the role owner lock (claim_owner), None when not held.
        self._owner_fd: int | None = None
        #: Background wiping of crypto-erased segment files (never under the store lock).
        self._wipe_pool: ThreadPoolExecutor | None = None
        self._wipe_futures: set[Future[int]] = set()
        self._wipe_lock = threading.Lock()
        with self._lock.hold():
            meta = self._init_meta()
        if settings.journal and self._mac_ok:
            self._journal = GenerationJournal(
                settings.journal_file or (self.root / "generation.journal"),
                meta.store_id,
                self._mac,
                fsync=settings.fsync,
            )
            with self._lock.hold():
                self._journal.recover_pending()
        elif settings.journal:
            log.warning(
                "key provider %s cannot MAC: generation journal and row authentication disabled; "
                "rollback detection relies on the monotonic counter (%s)",
                type(key_provider).__name__, self.counter.kind if self.counter else "none",
            )
        if self.counter is None and self._journal is None:
            if not settings.allow_no_rollback_witness:
                self.close()
                raise ConfigError(
                    "mask store has no rollback witness (no MAC journal and no monotonic counter): a restored "
                    "database would re-serve consumed masks. Configure a MAC-capable key provider or "
                    "PGW_MASKSTORE_COUNTER, or set allow_no_rollback_witness for development/staging only"
                )
            log.warning("mask store %s runs WITHOUT rollback protection (allow_no_rollback_witness)", self.root)
        elif self.counter is None:
            log.warning(
                "rollback protection: HMAC journal only (PGW_MASKSTORE_COUNTER=none). The journal lives at %s; "
                "restoring a snapshot of the whole volume (database + journal) is not detectable. Configure a "
                "counter on separate storage for production",
                settings.journal_file or (self.root / "generation.journal"),
            )
        if settings.verify_on_open:
            self.verify_integrity()
        log.info(
            "opened mask store %s (store %s, generation %d)", self.root, meta.store_id[:8], meta.generation
        )

    # ---- construction helpers --------------------------------------------------------------------
    @classmethod
    def open(cls, root: str | Path, key_provider: KeyProvider, **overrides: object) -> MaskStore:
        """Open (creating if needed) a store at ``root``.

        ``overrides`` are :class:`MaskStoreSettings` fields, plus ``recipient`` (a
        :class:`RecipientKeyPair`), ``trusted_partners`` (a :class:`TrustedPartners`) and
        ``counter``, which may be a settings value (``"file"``, ``"tpm"``, ...) or a
        :class:`MonotonicCounter` instance.
        """
        recipient = overrides.pop("recipient", None)
        trusted = overrides.pop("trusted_partners", None)
        counter = overrides.get("counter")
        if isinstance(counter, MonotonicCounter):
            overrides.pop("counter")
        else:
            counter = None
        settings = MaskStoreSettings(root=Path(root), **overrides)  # type: ignore[arg-type]
        return cls(
            settings, key_provider, recipient=recipient, counter=counter, trusted_partners=trusted  # type: ignore[arg-type]
        )

    def _probe_mac(self) -> bool:
        fn = getattr(self.key_provider, "mac", None)
        if fn is None:
            return False
        try:
            return fn(b"pgw/v1/probe") is not None
        except NotImplementedError:
            return False

    def _mac(self, data: bytes) -> bytes | None:
        if not self._mac_ok:
            return None
        return self.key_provider.mac(data)

    def _mac_hex(self, data: bytes) -> str:
        m = self._mac(data)
        return m.hex() if m is not None else ""

    def _check_mac(self, data: bytes, mac_hex: str, what: str) -> None:
        if not self._mac_ok:
            return
        expected = self._mac_hex(data)
        if not hmac.compare_digest(expected, mac_hex):
            self._taint(f"{what} failed authentication (state database was modified outside the store)")

    def _build_counter(self) -> MonotonicCounter | None:
        s = self.settings
        if s.counter == "none":
            return None
        if s.counter == "file":
            if s.counter_file is None:
                raise ConfigError("counter='file' needs counter_file (ideally on a separate volume)")
            return FileMonotonicCounter(s.counter_file, fsync=s.fsync)
        if s.counter == "tpm":
            if s.tpm_nv_index is None:
                raise ConfigError("counter='tpm' needs tpm_nv_index")
            return TpmNvCounter(s.tpm_nv_index, tcti=s.tpm_tcti)
        return ProviderCounter(self.key_provider)

    @property
    def conn(self) -> sqlite3.Connection:
        """The state database connection."""
        if self._conn is None:
            raise MaskStoreError("mask store is closed")
        if os.getpid() != self._pid:
            raise MaskStoreError("MaskStore used across fork(); open a new MaskStore in the child process")
        return self._conn

    @contextlib.contextmanager
    def _txn(self) -> Iterator[sqlite3.Connection]:
        conn = self.conn
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise MaskStoreError(f"cannot start state transaction: {exc}") from exc
        try:
            yield conn
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise
        try:
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise MaskStoreError(f"state commit failed: {exc}") from exc

    # ---- meta ------------------------------------------------------------------------------------
    def _read_meta(self, conn: sqlite3.Connection) -> _Meta:
        rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        try:
            return _Meta(
                rows["store_id"], int(rows["generation"]), int(rows["consumed_total"]),
                int(rows.get("journal_bound", "0")), rows.get("counter_kind", "none"),
                int(rows.get("counter_offset", "0")), rows.get("meta_mac", ""),
            )
        except (KeyError, ValueError) as exc:
            raise MaskStoreError("mask store meta record is missing or corrupt") from exc

    def _meta_msg(self, m: _Meta) -> bytes:
        return meta_message(m.store_id, m.generation, m.consumed, m.journal_bound, m.counter_kind, m.counter_offset)

    def _write_meta(self, conn: sqlite3.Connection, m: _Meta) -> None:
        m.mac = self._mac_hex(self._meta_msg(m))
        conn.executemany(
            "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            [
                ("store_id", m.store_id), ("generation", str(m.generation)), ("consumed_total", str(m.consumed)),
                ("journal_bound", str(m.journal_bound)), ("counter_kind", m.counter_kind),
                ("counter_offset", str(m.counter_offset)), ("meta_mac", m.mac),
                ("schema_version", str(SCHEMA_VERSION)),
            ],
        )

    def _load_meta(self, conn: sqlite3.Connection) -> _Meta:
        m = self._read_meta(conn)
        self._check_mac(self._meta_msg(m), m.mac, "meta record")
        return m

    def _init_meta(self) -> _Meta:
        with self._txn() as conn:
            exists = conn.execute("SELECT value FROM meta WHERE key='store_id'").fetchone()
            if exists is None:
                m = _Meta(uuid.uuid4().hex, 0, 0, 0, "none", 0, "")
                self._write_meta(conn, m)
                conn.execute("INSERT INTO meta(key, value) VALUES('created_at', ?)", (_now_iso(),))
                log.info("initialised new mask store %s at %s", m.store_id[:8], self.root)
                return m
            ver = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if ver is not None and int(ver[0]) > SCHEMA_VERSION:
                raise MaskStoreError(f"state database schema {ver[0]} is newer than this software ({SCHEMA_VERSION})")
            return self._load_meta(conn)

    @property
    def store_id(self) -> str:
        """Random id of this store (binds journal records and MACs)."""
        with self._lock.hold():
            return self._read_meta(self.conn).store_id

    @property
    def generation(self) -> int:
        """Current global generation counter."""
        with self._lock.hold():
            return self._read_meta(self.conn).generation

    # ---- integrity / witnesses ---------------------------------------------------------------
    def _taint(self, reason: str) -> None:
        self._tainted = reason
        log.critical("mask store refuses to serve: %s", reason)
        raise MaskReuseError(f"mask store integrity violation: {reason}", details={"root": str(self.root)})

    def _ready(self) -> None:
        if self._tainted is not None:
            raise MaskReuseError(f"mask store integrity violation: {self._tainted}")
        if not self._verified:
            raise MaskStoreError("mask store has not passed verify_integrity()")

    def _sync_witnesses(self, conn: sqlite3.Connection, m: _Meta, report: IntegrityReport | None) -> None:
        """Compare DB with witnesses; refuse on rollback, resync when the DB is (safely) ahead.

        Must run inside a transaction while holding the store lock.
        """
        if self._journal is not None:
            head = self._journal.verify() if report is not None else self._journal.head()
            if head is None:
                if m.journal_bound:
                    self._taint("generation journal is missing (deleted, or the store directory was restored)")
                self._journal.append(m.generation, m.consumed)
                m.journal_bound = 1
                self._write_meta(conn, m)
                if report is not None:
                    report.resynced_witnesses.append("journal:created")
            elif head.generation > m.generation or head.consumed > m.consumed:
                self._taint(
                    f"rollback detected: journal at generation {head.generation} (consumed {head.consumed}) "
                    f"but state database at {m.generation} (consumed {m.consumed})"
                )
            elif head.generation < m.generation or head.consumed < m.consumed:
                log.warning(
                    "generation journal behind state (%d < %d); resynchronising after an interrupted operation",
                    head.generation, m.generation,
                )
                self._journal.append(m.generation, m.consumed)
                if report is not None:
                    report.resynced_witnesses.append("journal")
            if not m.journal_bound:
                m.journal_bound = 1
                self._write_meta(conn, m)
        elif m.journal_bound and report is not None:
            msg = "generation journal was bound to this store but is now disabled (weaker rollback protection)"
            log.warning(msg)
            report.warnings.append(msg)
        if self.counter is not None:
            kind = self.counter.kind
            value = self.counter.read()
            if m.counter_kind != kind:
                if m.counter_kind != "none" and report is not None:
                    report.warnings.append(f"monotonic counter changed from {m.counter_kind} to {kind}")
                m.counter_kind = kind
                m.counter_offset = value - m.generation
                self._write_meta(conn, m)
                if report is not None:
                    report.resynced_witnesses.append(f"counter:{kind}:bound")
                return
            derived = value - m.counter_offset
            if derived > m.generation:
                self._taint(
                    f"rollback detected: monotonic counter implies generation {derived} "
                    f"but state database is at {m.generation}"
                )
            if derived < m.generation:
                log.warning("monotonic counter behind state by %d; resynchronising", m.generation - derived)
                if m.generation - derived <= 16:
                    for _ in range(m.generation - derived):
                        value = self.counter.increment()
                m.counter_offset = value - m.generation
                self._write_meta(conn, m)
                if report is not None:
                    report.resynced_witnesses.append(f"counter:{kind}")
        elif m.counter_kind != "none" and report is not None:
            msg = f"monotonic counter {m.counter_kind} was bound to this store but is not configured now"
            log.warning(msg)
            report.warnings.append(msg)

    def _advance_witnesses(self, m: _Meta) -> None:
        if self._journal is not None:
            self._journal.append(m.generation, m.consumed)
        if self.counter is not None and m.counter_kind == self.counter.kind:
            value = self.counter.increment()
            if value - m.counter_offset != m.generation:
                self._taint(
                    f"monotonic counter out of step (counter implies {value - m.counter_offset}, "
                    f"generation {m.generation})"
                )

    def _check_consumed_sum(self, conn: sqlite3.Connection, m: _Meta) -> None:
        (total,) = conn.execute("SELECT COALESCE(SUM(next_slot), 0) FROM segments").fetchone()
        if int(total) != m.consumed:
            self._taint(
                f"consumption cursors were modified: sum of cursors {total} != consumed_total {m.consumed}"
            )

    def _row_mac_msg(self, store_id: str, r: SegmentRow) -> bytes:
        return segment_message(
            store_id, r.segment_id, r.seed_hash, r.fingerprint, r.ring, r.slots, r.next_slot, r.status, r.updated_gen
        )

    def _check_row(self, store_id: str, r: SegmentRow) -> None:
        self._check_mac(self._row_mac_msg(store_id, r), r.mac, f"segment row {r.segment_id}")
        if r.status != SegmentStatus.ACTIVE and r.next_slot != r.slots:
            self._taint(f"segment {r.segment_id} is {r.status} but its cursor is {r.next_slot}/{r.slots}")

    def _update_row(
        self, conn: sqlite3.Connection, store_id: str, r: SegmentRow, *, next_slot: int, status: str, gen: int
    ) -> None:
        if next_slot < r.next_slot:
            raise MaskReuseError("refusing to move a consumption cursor backwards")
        nr = SegmentRow(
            r.seq, r.segment_id, r.seed_hash, r.fingerprint, r.ring, r.slots, next_slot, status, r.relpath,
            r.bytes, r.kek_id, r.factory_id, r.created_at, r.added_at, gen, "",
        )
        mac = self._mac_hex(self._row_mac_msg(store_id, nr))
        cur = conn.execute(
            "UPDATE segments SET next_slot=?, status=?, updated_gen=?, mac=? WHERE segment_id=? AND next_slot=?",
            (next_slot, status, gen, mac, r.segment_id, r.next_slot),
        )
        if cur.rowcount != 1:
            raise MaskStoreError(f"concurrent modification of segment {r.segment_id}")

    def verify_integrity(self) -> IntegrityReport:
        """Check state DB vs. segment files and the provider's monotonic counter (rollback detection).

        Repairs what is safe to repair (witnesses behind after a crash, missing or corrupt segment
        files are written off, dead reservations closed) and refuses to serve (raises
        :class:`MaskReuseError`, store stays unusable) on rollback or state tampering.
        """
        report = IntegrityReport()
        written_off: list[tuple[str, str]] = []
        with self._lock.hold():
            with self._txn() as conn:
                m = self._load_meta(conn)
                rows = [SegmentRow.from_row(t) for t in conn.execute(SELECT_SEGMENTS)]
                for r in rows:
                    self._check_row(m.store_id, r)
                self._check_consumed_sum(conn, m)
                self._sync_witnesses(conn, m, report)
                # segment files
                for r in rows:
                    if r.status not in ON_DISK:
                        continue
                    report.segments_checked += 1
                    problem = self._check_segment_file(r)
                    if problem is None:
                        continue
                    status = SegmentStatus.MISSING if problem == "missing" else SegmentStatus.QUARANTINED
                    (report.missing_segments if problem == "missing" else report.quarantined_segments).append(
                        r.segment_id
                    )
                    if r.status == SegmentStatus.ACTIVE or status == SegmentStatus.MISSING:
                        m.generation += 1
                        m.consumed += r.slots - r.next_slot
                        self._update_row(conn, m.store_id, r, next_slot=r.slots, status=status, gen=m.generation)
                        written_off.append((r.fingerprint, r.ring))
                if written_off:
                    self._write_meta(conn, m)
                report.stale_reservations = self._close_stale_reservations(conn)
                report.orphan_files = self._find_orphans({r.relpath for r in rows})
                report.generation, report.consumed_total = m.generation, m.consumed
            if written_off:
                self._advance_witnesses(m)
            self._verified = True
            self._tainted = None
        for fp, ring in set(written_off):
            self._after_inventory_change(fp, ring)
        if report.missing_segments or report.quarantined_segments:
            log.error(
                "mask store: %d segment files missing, %d quarantined; their remaining slots were written off",
                len(report.missing_segments), len(report.quarantined_segments),
            )
        return report

    def _check_segment_file(self, r: SegmentRow) -> str | None:
        path = self.root / r.relpath
        if not path.exists():
            return "missing"
        try:
            with SegmentFile(path) as seg:
                h = seg.header
                if (h.segment_id, h.fingerprint, h.ring, h.slots) != (r.segment_id, r.fingerprint, r.ring, r.slots):
                    log.error("segment %s: header does not match its state row", r.segment_id)
                    return "quarantined"
        except MaskStoreError as exc:
            log.error("segment %s failed validation: %s", r.segment_id, exc.message)
            return "quarantined"
        return None

    def _find_orphans(self, known: set[str]) -> list[str]:
        out: list[str] = []
        now = time.time()
        for p in self.root.glob(f"*/*/segments/*{SEGMENT_SUFFIX}*"):
            rel = str(p.relative_to(self.root))
            if p.name.endswith(".part"):
                with contextlib.suppress(OSError):
                    if now - p.stat().st_mtime > _PART_MAX_AGE_S and not partial_in_use(p):
                        p.unlink()
                        log.info("removed stale partial segment %s", p.name)
                continue
            if rel not in known:
                out.append(rel)
                log.warning("segment file %s is not registered in the state database; it will never be used", rel)
        return out

    # ---- single-owner leases -------------------------------------------------------------------
    def claim_owner(self, role: str = "gateway") -> bool:
        """Take the exclusive, non-blocking ``role`` owner lock of this store; True on success.

        Hostnames are not stable in Kubernetes (a restarted gateway pod gets a new one, a restarted
        container a new PID namespace), so reservations left open by a crashed gateway would look
        "foreign" and block shredding for ``lease_timeout_s``. The single gateway that holds the
        owner lock knows that every open reservation made under another host identity belongs to
        a dead predecessor and closes it immediately (``gc``/``verify_integrity``). The lock is a
        ``flock`` and disappears with the process.
        """
        if self._owner_fd is not None:
            return True
        path = self.root / f".owner-{role}.lock"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                log.warning("mask store %s owner lock is held by another process; stale leases of other "
                            "hosts expire only after lease_timeout_s", role)
                return False
            raise MaskStoreError(f"cannot take the {role} owner lock: {exc.strerror}") from exc
        self._owner_fd = fd
        log.info("holding the mask store %s owner lock (reservations of previous instances are dead)", role)
        return True

    def _owner_says_dead(self, host: str) -> bool:
        return self._owner_fd is not None and host != _HOST

    def _close_stale_reservations(self, conn: sqlite3.Connection) -> int:
        now = time.time()
        stale = 0
        for rid, pid, host, created in conn.execute(
            "SELECT id, pid, host, created_at FROM reservations WHERE closed_at IS NULL"
        ).fetchall():
            if rid in self._open_reservations or _is_live(rid):
                continue
            dead = self._owner_says_dead(host) or (
                host == _HOST and (int(pid) == self._pid or not _pid_alive(int(pid)))
            )
            if dead or now - float(created) > self.settings.lease_timeout_s:
                conn.execute("UPDATE reservations SET closed_at=?, burned=-1 WHERE id=?", (now, rid))
                stale += 1
        return stale

    def rebind_witnesses(self, *, i_understand_this_can_hide_a_rollback: bool = False) -> None:
        """Operator escape hatch: accept the current DB state as truth and re-create the witnesses.

        Only after investigating a rollback alarm (e.g. a known, intentional restore *and* making
        sure no reservation made after the restored state was ever used).
        """
        if not i_understand_this_can_hide_a_rollback:
            raise ConfigError("rebind_witnesses requires explicit acknowledgement")
        with self._lock.hold(), self._txn() as conn:
            m = self._read_meta(conn)
            if self._journal is not None:
                with contextlib.suppress(FileNotFoundError):
                    self._journal.path.unlink()
                self._journal.append(m.generation, m.consumed)
                m.journal_bound = 1
            if self.counter is not None:
                m.counter_kind = self.counter.kind
                m.counter_offset = self.counter.read() - m.generation
            self._write_meta(conn, m)
            rows = [SegmentRow.from_row(t) for t in conn.execute(SELECT_SEGMENTS)]
            for r in rows:
                mac = self._mac_hex(self._row_mac_msg(m.store_id, r))
                conn.execute("UPDATE segments SET mac=? WHERE segment_id=?", (mac, r.segment_id))
        self._tainted = None
        log.critical("mask store witnesses re-bound by operator at generation %d", m.generation)

    # ---- writing / import ------------------------------------------------------------------------
    def _segment_dir(self, fingerprint: str, ring: str) -> Path:
        return self.root / fingerprint / ring / "segments"

    def _knows_segment(self, segment_id: str) -> bool:
        with self._lock.hold():
            return (
                self.conn.execute("SELECT 1 FROM segments WHERE segment_id=?", (segment_id,)).fetchone() is not None
            )

    def _check_new(self, segment_id: str, shash: str) -> None:
        row = self.conn.execute(
            "SELECT segment_id, seed_hash FROM segments WHERE segment_id=? OR seed_hash=?", (segment_id, shash)
        ).fetchone()
        if row is not None:
            what = "segment id" if row[0] == segment_id else "seed"
            raise MaskReuseError(
                f"this {what} was already registered in the store (duplicate segment = mask reuse)",
                details={"segment_id": segment_id},
            )

    def writer(
        self,
        fingerprint: str,
        ring: RingParams | str,
        specs: Sequence[LinearSpec],
        *,
        slots: int,
        seed: bytes | None = None,
        checks: int = 2,
        chunk_slots: int | None = None,
        factory_id: str = "local",
        destination: str | None = None,
        check_field: str | None = None,
        schedule: str | None = None,
    ) -> SegmentWriter:
        """Start writing a new segment.

        Args:
            fingerprint: Model pack fingerprint.
            ring: Ring preset.
            specs: Linear specs in canonical order (header order).
            slots: Token positions.
            seed: 32-byte segment seed (default: fresh ``os.urandom``). Must be unique forever.
            checks: Freivalds vectors per linear.
            chunk_slots: Slots per encrypted ``W r`` chunk (smaller = less to decrypt and cache per
                decode step). Default: :func:`pgw.maskstore.format.auto_chunk_slots` (about 1 MiB
                for the widest linear). Chunks above ``MAX_CHUNK_BYTES`` are refused because every
                open reservation caches one decrypted chunk per linear.
            factory_id: Producer id recorded in the header.
            destination: Store id of the *one* customer store this segment is meant for (partner
                exports, SPEC 7.7); recorded in the signed header and enforced by ``import_segment``.
            check_field: Freivalds check format (SPEC 5.1): ``None`` = the ring check (default);
                ``"p31"`` = the prime-field check (``uW`` holds ``u W mod (2^31 - 1)``; K32 rings only).
            schedule: ``None`` (standard linears) or ``"fused2"``: a fused2 pair-mask segment (``specs`` are the
                fused2 linears in pass order with string ids, ``fingerprint`` the fused2 lane fingerprint,
                ``check_field = "p61"``, ``uW`` holds ``(u * hmul) W mod (2^61 - 1)``; format module docstring).
        """
        validate_fingerprint(fingerprint)
        if schedule is not None and (schedule != FUSED2_SCHEDULE or check_field != "p61" or checks < 1):
            raise ConfigError("schedule='fused2' needs check_field='p61' and checks >= 1")
        if schedule is None and check_field == "p61":
            raise ConfigError("check_field='p61' belongs to schedule='fused2'")
        rp = ring_from_setting(ring)
        if not specs:
            raise ConfigError("a segment needs at least one linear")
        if not 0 < slots <= _MAX_SLOTS_PER_SEGMENT:
            raise ConfigError(f"slots must be in [1, {_MAX_SLOTS_PER_SEGMENT}]")
        check_segment_slots(slots, [s.in_features for s in specs])
        outs = [s.out_features for s in specs]
        if chunk_slots is None:
            chunk_slots = auto_chunk_slots(outs, rp)
        if chunk_slots <= 0:
            raise ConfigError("chunk_slots must be positive")
        widest = max(outs) * rp.bytes_per_element
        if min(chunk_slots, slots) * widest > MAX_CHUNK_BYTES:
            raise ConfigError(
                f"chunk_slots={chunk_slots} gives {min(chunk_slots, slots) * widest / 2**20:.1f} MiB chunks for the "
                f"widest linear (limit {MAX_CHUNK_BYTES >> 20} MiB): every open reservation caches one decrypted "
                f"chunk per linear; use chunk_slots <= {max(1, MAX_CHUNK_BYTES // widest)} (default: auto)",
                details={"chunk_slots": chunk_slots, "row_bytes": widest},
            )
        if not 0 <= checks <= 8:
            raise ConfigError("checks must be in [0, 8]")
        if check_field is not None and schedule is None:
            from pgw.core.freivalds import field_modulus

            if field_modulus(check_field) is None or rp.k != 32 or checks < 1:
                raise ConfigError(f"check_field={check_field!r} needs a K32 ring and checks >= 1")
        if seed is None:
            seed = os.urandom(SEED_BYTES)
        if not isinstance(seed, bytes | bytearray) or len(seed) != SEED_BYTES:
            raise ConfigError(f"seed must be exactly {SEED_BYTES} bytes")
        if schedule is None:  # fused2 bounds every trip's outputs by 2^C itself (adaptive activation bits)
            for s in specs:
                rp.check_in_features(s.in_features)
        segment_id = uuid.uuid4().hex
        with self._lock.hold():
            self._ready()
            self._check_new(segment_id, seed_hash(bytes(seed)))
        dek = os.urandom(DEK_BYTES)
        wrapped = self.key_provider.wrap(dek)
        header = SegmentHeader(
            segment_id=segment_id,
            fingerprint=fingerprint,
            ring=rp.name,
            slots=slots,
            chunk_slots=min(chunk_slots, slots),
            checks=checks,
            linears=tuple(
                SegmentLinear(id=s.id.key if isinstance(s.id, LinearId) else str(s.id),
                              out_features=s.out_features, in_features=s.in_features) for s in specs
            ),
            kek_id=wrapped.kek_id,
            wrapped_dek=base64.b64encode(wrapped.wrapped).decode(),
            nonce_prefix=os.urandom(NONCE_PREFIX_BYTES).hex(),
            factory_id=factory_id,
            created_at=_now_iso(),
            destination=destination,
            check_field=check_field,
            schedule=schedule,
        )
        path = self._segment_dir(fingerprint, rp.name) / f"{segment_id}{SEGMENT_SUFFIX}"
        try:
            self._check_free_space(SegmentLayout(header, len(encode_header(header))).total_size)
            return SegmentWriter(self, header, path, dek, bytes(seed))
        finally:
            del dek

    def free_bytes(self) -> int:
        """Free bytes on the store volume (``statvfs``)."""
        return int(shutil.disk_usage(self.root).free)

    def _check_free_space(self, segment_bytes: int) -> None:
        """Refuse a new segment that would leave less than ``min_free_bytes`` free on the volume.

        Running the volume full would make the next ``reserve()`` commit fail (no masked
        inference at all) and leave a partial file behind.
        """
        need = int(segment_bytes) + int(self.settings.min_free_bytes)
        free = self.free_bytes()
        if free < need:
            raise MaskStoreError(
                f"not enough free space for a {segment_bytes / 1e9:.2f} GB segment: {free / 1e9:.2f} GB free, "
                f"min_free_bytes={self.settings.min_free_bytes / 1e9:.2f} GB must remain",
                details={"free_bytes": free, "segment_bytes": int(segment_bytes),
                         "min_free_bytes": int(self.settings.min_free_bytes)},
            )

    def _maybe_cold(self, header: SegmentHeader, path: Path) -> bool:
        """``cold_above_slots``: drop a segment just committed from the page cache when the stock before it already
        held that many slots (the part of a large stock that memory cannot keep beside the model's files). Advice
        to the kernel only; any failure leaves the segment cached."""
        limit = self.settings.cold_above_slots
        if limit is None or not self.settings.fsync:  # without the fsync the pages may still be dirty
            return False
        try:
            before = int(self.available_slots(header.fingerprint, header.ring)) - int(header.slots)
            if before < int(limit):
                return False
            from pgw.maskstore.segment_io import drop_page_cache

            return drop_page_cache(path)
        except Exception:  # pragma: no cover - advice only
            log.debug("could not drop a committed segment from the page cache", exc_info=True)
            return False

    def _register_segment(self, header: SegmentHeader, shash: str, path: Path, size: int) -> None:
        rel = str(path.relative_to(self.root))
        with self._lock.hold():
            self._ready()
            with self._txn() as conn:
                m = self._load_meta(conn)
                self._check_new(header.segment_id, shash)
                r = SegmentRow(
                    0, header.segment_id, shash, header.fingerprint, header.ring, header.slots, 0,
                    SegmentStatus.ACTIVE.value, rel, size, header.kek_id, header.factory_id, header.created_at,
                    time.time(), m.generation, "",
                )
                mac = self._mac_hex(self._row_mac_msg(m.store_id, r))
                try:
                    conn.execute(
                        "INSERT INTO segments(segment_id, seed_hash, fingerprint, ring, slots, next_slot, status,"
                        " relpath, bytes, kek_id, factory_id, created_at, added_at, updated_gen, mac)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            r.segment_id, r.seed_hash, r.fingerprint, r.ring, r.slots, 0, r.status, rel, size,
                            r.kek_id, r.factory_id, r.created_at, r.added_at, r.updated_gen, mac,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise MaskReuseError("duplicate segment id or seed (mask reuse refused)") from exc
                conn.execute(
                    "INSERT INTO counters(fingerprint, ring) VALUES(?, ?) ON CONFLICT DO NOTHING",
                    (header.fingerprint, header.ring),
                )

    def import_segment(self, path: str | Path, *, recipient: RecipientKeyPair | None = None) -> str:
        """Import a segment file produced elsewhere (partner factory); validates header and AEAD.

        Every chunk is authenticated; the segment is re-encrypted under a fresh DEK wrapped by the
        local KEK (so the partner-held wrapping is not needed any more). The source file is left in
        place; delete it after a successful import. Importing the same segment (or any segment with
        the same seed) twice raises :class:`MaskReuseError`.

        Partner (HPKE-sealed) segments must carry a valid ``<file>.sig`` from one of
        ``trusted_partner_keys`` and name this store as ``destination`` in their signed header (see
        :mod:`pgw.maskstore.partner`: HPKE base mode does not authenticate the sender, so without a
        signature anyone holding the public recipient key could inject masks whose seed they know).
        Segments below ``min_soundness_bits`` of Freivalds soundness are refused.

        Raises:
            MaskReuseError: segment id or seed already known to this store.
            MaskStoreError: bad file, failed authentication, missing/invalid partner signature.
        """
        src_path = Path(path)
        rec = recipient or self.recipient
        with SegmentFile(src_path) as src:
            h = src.header
            for lin in h.linears:
                h.ring_params.check_in_features(lin.in_features)
            with self._lock.hold():
                self._ready()
                row = self.conn.execute("SELECT 1 FROM segments WHERE segment_id=?", (h.segment_id,)).fetchone()
            if row is not None:
                raise MaskReuseError(
                    "segment was already imported (duplicate segment = mask reuse)",
                    details={"segment_id": h.segment_id},
                )
            self._check_soundness(h)
            self._check_import_geometry(h)
            signer = self._check_partner_signature(src_path, src, h)
            wrapped = WrappedKey(h.kek_id, h.wrapped_dek_bytes)
            if h.kek_id.startswith("hpke:"):
                if rec is None:
                    raise MaskStoreError(
                        "segment is HPKE-sealed to a recipient key but no recipient key pair is configured",
                        details={"kek_id": h.kek_id},
                    )
                src_dek = rec.unwrap(wrapped)
            else:
                src_dek = self.key_provider.unwrap(wrapped)
            src.set_dek(src_dek)
            del src_dek
            secrets = bytearray(src.decrypt(src.layout.secrets_chunk()))
            final = self._segment_dir(h.fingerprint, h.ring) / f"{h.segment_id}{SEGMENT_SUFFIX}"
            published = False
            try:
                seed, _ = src.layout.secrets_split(secrets)
                shash = seed_hash(seed)
                del seed
                with self._lock.hold():
                    self._check_new(h.segment_id, shash)
                dek = os.urandom(DEK_BYTES)
                new_wrapped = self.key_provider.wrap(dek)
                new_header = h.model_copy(
                    update={
                        "kek_id": new_wrapped.kek_id,
                        "wrapped_dek": base64.b64encode(new_wrapped.wrapped).decode(),
                        "nonce_prefix": os.urandom(NONCE_PREFIX_BYTES).hex(),
                    }
                )
                size = self._reencrypt(src, final, new_header, dek, secrets)
                published = True
                del dek
                self._register_segment(new_header, shash, final, size)
            except BaseException:
                _zero(secrets)
                # Only remove a file *this* call published: a concurrent import of the same segment
                # may own the file at ``final`` (its registration then refuses ours as a duplicate).
                if published and not self._knows_segment(h.segment_id):
                    with contextlib.suppress(OSError):
                        final.unlink()
                raise
        log.info(
            "imported segment %s (%s %s, %d slots) from %s (factory %s%s)",
            h.segment_id, short_fingerprint(h.fingerprint), h.ring, h.slots, src_path.name, h.factory_id,
            f", signed by partner key {signer}" if signer else "",
        )
        self._after_inventory_change(h.fingerprint, h.ring)
        return h.segment_id

    def _check_partner_signature(self, src_path: Path, src: SegmentFile, h: SegmentHeader) -> str | None:
        """Enforce the partner policy for HPKE segments; return the signer key id.

        Fail closed: an HPKE segment needs a valid signature by one of ``trusted_partner_keys``
        (HPKE base mode does not authenticate the sender, so anyone with the public recipient key,
        including the compute operator, could otherwise inject masks whose seed it knows), and its
        signed header must name this store as ``destination`` (so one file can never be imported
        into two stores). Both checks have dev-only escape hatches.
        """
        if not h.kek_id.startswith("hpke:"):
            return None  # wrapped under our own KEK: only a holder of the KEK can have produced it
        s = self.settings
        signer: str | None = None
        required = bool(self.trusted_partners) or s.require_partner_signature or not s.allow_unsigned_partner_segments
        sig = read_signature(src_path)
        if required:
            if not self.trusted_partners:
                raise MaskStoreError(
                    "refusing partner segment: no trusted partner keys are configured, so its sender cannot be "
                    "authenticated (set PGW_MASKSTORE_TRUSTED_PARTNER_KEYS to your partner factory's public key)",
                    details={"segment_id": h.segment_id},
                )
            signer = self.trusted_partners.verify(src.header_raw, h.segment_id, sig)
        else:
            log.warning(
                "importing partner segment %s WITHOUT sender authentication (%s; allow_unsigned_partner_segments "
                "is a DEV-ONLY setting)",
                h.segment_id, "signature present but no trusted keys" if sig is not None else "unsigned",
            )
        store_id = self.store_id
        if h.destination is None:
            if not s.allow_unbound_partner_segments:
                raise MaskStoreError(
                    "refusing partner segment without a destination store: the partner factory must set the "
                    "destination store id (pgw factory --destination-store / PGW_FACTORY_DESTINATION_STORE_ID) "
                    "so the file cannot be imported into a second store",
                    details={"segment_id": h.segment_id, "store_id": store_id},
                )
            log.warning("importing partner segment %s that is not bound to a destination store (dev only)",
                        h.segment_id)
        elif h.destination != store_id:
            raise MaskStoreError(
                "partner segment was produced for a different mask store (importing it here would let two "
                "gateways use the same masks)",
                details={"segment_id": h.segment_id, "destination": h.destination, "store_id": store_id},
            )
        return signer

    def _check_import_geometry(self, h: SegmentHeader) -> None:
        """Refuse imported segments that could only fail later (PRNG range); warn about huge chunks."""
        try:
            check_segment_slots(h.slots, [lin.in_features for lin in h.linears])
        except ConfigError as exc:
            raise MaskStoreError(exc.message, details={"segment_id": h.segment_id, **exc.details}) from exc
        rp = h.ring_params
        outs = [lin.out_features for lin in h.linears]
        widest = min(h.chunk_slots, h.slots) * max(outs) * rp.bytes_per_element
        if widest > MAX_CHUNK_BYTES:
            log.warning(
                "imported segment %s uses %.1f MiB chunks (each open reservation caches %.0f MiB of decrypted "
                "masks); ask the partner to use the default chunk size",
                h.segment_id, widest / 2**20, chunk_cache_bytes(h.chunk_slots, outs, rp) / 2**20,
            )

    def _check_soundness(self, h: SegmentHeader) -> None:
        """Refuse segments whose Freivalds checks fall below ``min_soundness_bits`` for some linear."""
        floor = self.settings.min_soundness_bits
        if floor <= 0:
            return
        from pgw.core.freivalds import check_soundness_bits

        rp = h.ring_params
        if h.check_field == "p61":  # fused2: the same bound for every linear (range check 2^(C+1) < p)
            from pgw.maskstore.fused2 import fused2_soundness_bits

            weakest = h.linears[0]
            bits = fused2_soundness_bits(rp, h.checks)
        else:
            weakest = min(h.linears,
                          key=lambda lin: check_soundness_bits(rp, lin.in_features, h.checks, h.check_field))
            bits = check_soundness_bits(rp, weakest.in_features, h.checks, h.check_field)
        if bits < floor:
            raise MaskStoreError(
                f"segment gives only {bits:.0f} bits of Freivalds soundness for {weakest.id} "
                f"(n={weakest.in_features}, {h.ring}, checks={h.checks}); the store requires {floor:.0f}",
                details={"segment_id": h.segment_id, "checks": h.checks, "min_soundness_bits": floor},
            )

    def _reencrypt(
        self,
        src: SegmentFile,
        final: Path,
        new_header: SegmentHeader,
        dek: bytes,
        secrets: bytearray,
        *,
        replace: bool = False,
    ) -> int:
        """Re-encrypt every chunk of ``src`` (DEK installed) into ``final`` under ``dek``/``new_header``.

        ``secrets`` is the decrypted chunk 0 (zeroised here). Returns the new file size. Every
        source chunk is authenticated on the way; on any failure the partial file is removed.
        """
        raw = RawSegmentWriter(final, new_header, dek, fsync=self.settings.fsync)
        try:
            raw.write_chunk(raw.layout.secrets_chunk(), secrets)
            _zero(secrets)
            # the new header may have a different length, so offsets differ: pair chunks by index
            for sref, dref in zip(src.iter_chunks()[1:], raw.layout.chunks()[1:], strict=True):
                plain = bytearray(src.decrypt(sref))
                raw.write_chunk(dref, plain)
                _zero(plain)
            return raw.publish(replace=replace)
        except BaseException:
            raw.abort()
            _zero(secrets)
            raise

    def export_segment(self, segment_id: str, dest_dir: str | Path) -> Path:
        """Move an untouched segment out of this store (partner staging store -> outbox).

        The segment is marked ``exported`` (its slots can never be reserved here) before the file
        leaves, so a crash cannot result in the same segment being both exported and used.
        """
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        with self._lock.hold():
            self._ready()
            with self._txn() as conn:
                m = self._load_meta(conn)
                t = conn.execute(SELECT_SEGMENTS + " WHERE segment_id=?", (segment_id,)).fetchone()
                if t is None:
                    raise MaskStoreError(f"unknown segment {segment_id}")
                r = SegmentRow.from_row(t)
                self._check_row(m.store_id, r)
                if r.status != SegmentStatus.ACTIVE or r.next_slot != 0:
                    raise MaskReuseError(
                        f"segment {segment_id} was already (partly) used or exported; refusing to export",
                        details={"status": r.status, "next_slot": r.next_slot},
                    )
                m.generation += 1
                m.consumed += r.slots
                self._update_row(
                    conn, m.store_id, r, next_slot=r.slots, status=SegmentStatus.EXPORTED, gen=m.generation
                )
                self._write_meta(conn, m)
            self._advance_witnesses(m)
            src = self.root / r.relpath
            out = dest / src.name
            try:
                os.replace(src, out)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise MaskStoreError(f"cannot move segment to {dest}: {exc.strerror}") from exc
                tmp = out.with_name(f".{out.name}.part")
                with src.open("rb") as fi, tmp.open("wb") as fo:
                    while chunk := fi.read(1 << 20):
                        fo.write(chunk)
                    fo.flush()
                    os.fsync(fo.fileno())
                os.replace(tmp, out)
                src.unlink()
            if self.settings.fsync:
                fsync_dir(dest)
                fsync_dir(src.parent)
        self._after_inventory_change(r.fingerprint, r.ring)
        return out

    # ---- reservation -----------------------------------------------------------------------------
    def reserve(
        self, fingerprint: str, ring: RingParams | str, slots: int, *, session_id: str = "",
        schedule: str | None = None,
    ) -> MaskReservation:
        """Atomically consume ``slots`` slots (oldest segments first) and return them.

        ``schedule``: the mask schedule the caller consumes (``None``: standard; ``"fused2"``: pair-mask
        segments). Segments of another schedule are refused after the commit (fail closed: the slots stay
        consumed, never handed out); a correct factory never puts both under one ``(fingerprint, ring)``, since a
        fused2 segment carries the fused2 lane fingerprint.

        Raises:
            MaskExhaustedError: not enough slots available.
            MaskReuseError: the store detected rollback/tampering and refuses to serve.
        """
        if not isinstance(slots, int) or isinstance(slots, bool) or slots <= 0:
            raise ConfigError(f"slots must be a positive int, got {slots!r}")
        self._require_external_counter()
        rname = _ring_name(ring)
        rp = RingParams.from_name(rname)
        rid = uuid.uuid4().hex
        exhausted: MaskExhaustedError | None = None
        lacking: list[str] = []  # active segments without a required linear (require_linears)
        with self._lock.hold():
            self._ready()
            try:
                with self._txn() as conn:
                    m = self._load_meta(conn)
                    self._check_consumed_sum(conn, m)
                    self._sync_witnesses(conn, m, None)
                    rows = [
                        SegmentRow.from_row(t)
                        for t in conn.execute(
                            SELECT_SEGMENTS + " WHERE fingerprint=? AND ring=? AND status=?"
                            " ORDER BY seq",
                            (fingerprint, rname, SegmentStatus.ACTIVE.value),
                        )
                    ]
                    picked: list[tuple[SegmentRow, int]] = []
                    need = slots
                    required = self._required.get((fingerprint, rname))
                    for r in rows:
                        if need == 0:
                            break
                        self._check_row(m.store_id, r)
                        if required is not None and not self._covers(r, required):
                            lacking.append(r.segment_id)  # never handed out; retired below
                            continue
                        take = min(need, r.slots - r.next_slot)
                        if take > 0:
                            picked.append((r, take))
                            need -= take
                    if need > 0:
                        raise MaskExhaustedError(
                            "not enough mask slots in the store",
                            details={
                                "fingerprint": short_fingerprint(fingerprint), "ring": rname, "needed": slots,
                                "available": slots - need,
                            },
                        )
                    m.generation += 1
                    m.consumed += slots
                    extents: list[tuple[SlotExtent, SegmentRow]] = []
                    for r, take in picked:
                        nxt = r.next_slot + take
                        status = SegmentStatus.CONSUMED if nxt == r.slots else SegmentStatus.ACTIVE
                        self._update_row(conn, m.store_id, r, next_slot=nxt, status=status, gen=m.generation)
                        extents.append((SlotExtent(r.segment_id, r.next_slot, take), r))
                    self._write_meta(conn, m)
                    conn.execute(
                        "INSERT INTO reservations(id, session_id, fingerprint, ring, slots, generation, created_at,"
                        " pid, host) VALUES(?,?,?,?,?,?,?,?,?)",
                        (rid, session_id[:200], fingerprint, rname, slots, m.generation, time.time(), self._pid, _HOST),
                    )
                    conn.executemany(
                        "INSERT INTO reservation_extents(reservation_id, segment_id, start, count) VALUES(?,?,?,?)",
                        [(rid, e.segment_id, e.start, e.count) for e, _ in extents],
                    )
                    conn.execute(
                        "INSERT INTO counters(fingerprint, ring, consumed) VALUES(?,?,?) ON CONFLICT(fingerprint, ring)"
                        " DO UPDATE SET consumed = consumed + excluded.consumed",
                        (fingerprint, rname, slots),
                    )
                    # lease the segments in this process before anyone can see the commit
                    self._open_reservations[rid] = None
                    _live_add(rid)
            except MaskExhaustedError as exc:
                exhausted = exc
            except BaseException:
                # Commit failed or never happened: nothing was consumed, drop the in-process lease.
                self._open_reservations.pop(rid, None)
                _live_discard(rid)
                raise
            else:
                try:
                    self._fault("after_commit")
                    self._advance_witnesses(m)
                    self._fault("after_witness")
                except BaseException:
                    # The slots are durably consumed; they are simply lost (never reused). Witnesses
                    # behind the DB are resynchronised by the next reserve/verify.
                    self._open_reservations.pop(rid, None)
                    _live_discard(rid)
                    self._mark_closed(rid, slots)
                    raise
        if lacking:
            self._retire_lacking(fingerprint, rname)
        if exhausted is not None:
            self._after_inventory_change(fingerprint, rname)
            raise exhausted
        # Durable: these slots are consumed. Open the segment files outside the lock.
        opened: list[tuple[SlotExtent, SegmentFile]] = []
        try:
            for ext, r in extents:
                seg = SegmentFile(self.root / r.relpath)
                opened.append((ext, seg))
                if seg.header.segment_id != r.segment_id:
                    raise MaskStoreError(f"segment file for {r.segment_id} has a different header")
                seg.set_dek(self._dek_for(seg.header))
            res = MaskReservation(self, rid, session_id, fingerprint, rp, opened)
            if res.schedule != schedule:
                bad = res.schedule
                res._store = None  # the failed reservation's bookkeeping below closes it in the store
                res.close()
                opened = []
                raise MaskStoreError(f"segments of schedule {bad!r} cannot serve a {schedule!r} reservation",
                                     details={"fingerprint": short_fingerprint(fingerprint), "ring": rname})
        except BaseException as exc:
            for _, seg in opened:
                seg.close()
            with self._lock.hold():
                self._open_reservations.pop(rid, None)
            _live_discard(rid)
            self._mark_closed(rid, slots)
            if isinstance(exc, PGWError):
                exc.details.setdefault("reservation_lost_slots", slots)
            raise
        with self._lock.hold():
            self._open_reservations[rid] = res
        log.debug(
            "reserved %d slots (%d extents) for %s %s at generation %d",
            slots, len(extents), short_fingerprint(fingerprint), rname, m.generation,
        )
        self._after_inventory_change(fingerprint, rname)
        return res

    # ---- linears a gateway needs (factory skip_linear_kinds) -----------------------------------------
    def require_linears(self, fingerprint: str, ring: RingParams | str, linear_ids: Sequence[str] | None) -> int:
        """Declare the linears every reservation of ``(fingerprint, ring)`` must cover; ``None`` clears it.

        The gateway calls this at start-up with the linears it sends to the service (all of them, unless
        its ``local_linears`` computes some on the gateway for every step), derived from public
        configuration only. Active segments whose header lacks one of them (written by a factory with
        ``skip_linear_kinds``) are **retired** now and whenever :meth:`reserve` meets one: their remaining
        slots are written off (consumed, never handed out, shredded like any consumed segment), so the
        inventory counts only usable masks and the factory refills. Masks are never reused and a
        reservation never lacks a linear its caller takes. Returns the number of segments retired.
        """
        key = (fingerprint, _ring_name(ring))
        with self._lock.hold():
            if linear_ids is None:
                self._required.pop(key, None)
                return 0
            self._required[key] = frozenset(str(x) for x in linear_ids)
        return self._retire_lacking(*key)

    def _covers(self, r: SegmentRow, required: frozenset[str]) -> bool:
        """Whether segment ``r``'s header lists every linear of ``required`` (header read once, cached).
        An unreadable header counts as covering: opening the segment fails loudly later, and
        :meth:`verify_integrity` writes such files off."""
        lins = self._seg_linears.get(r.segment_id)
        if lins is None:
            try:
                with SegmentFile(self.root / r.relpath) as seg:
                    lins = frozenset(lin.id for lin in seg.header.linears)
            except (MaskStoreError, OSError):
                return True
            self._seg_linears[r.segment_id] = lins
        return required <= lins

    def _retire_lacking(self, fingerprint: str, rname: str) -> int:
        """Write off the active segments of ``(fingerprint, rname)`` that lack a required linear."""
        retired: list[tuple[str, int]] = []
        with self._lock.hold():
            required = self._required.get((fingerprint, rname))
            if required is None:
                return 0
            self._ready()
            with self._txn() as conn:
                m = self._load_meta(conn)
                self._check_consumed_sum(conn, m)
                self._sync_witnesses(conn, m, None)
                rows = [SegmentRow.from_row(t) for t in conn.execute(
                    SELECT_SEGMENTS + " WHERE fingerprint=? AND ring=? AND status=? ORDER BY seq",
                    (fingerprint, rname, SegmentStatus.ACTIVE.value))]
                for r in rows:
                    self._check_row(m.store_id, r)
                    if self._covers(r, required):
                        continue
                    m.generation += 1
                    m.consumed += r.slots - r.next_slot
                    self._update_row(conn, m.store_id, r, next_slot=r.slots, status=SegmentStatus.CONSUMED,
                                     gen=m.generation)
                    retired.append((r.segment_id, r.slots - r.next_slot))
                if retired:
                    self._write_meta(conn, m)
                    conn.execute(
                        "INSERT INTO counters(fingerprint, ring, consumed, burned) VALUES(?,?,?,?)"
                        " ON CONFLICT(fingerprint, ring) DO UPDATE SET consumed = consumed + excluded.consumed,"
                        " burned = burned + excluded.burned",
                        (fingerprint, rname, sum(n for _, n in retired), sum(n for _, n in retired)),
                    )
            if retired:
                self._advance_witnesses(m)
        if retired:
            log.warning(
                "mask store: retired %d segment(s) of %s %s (%d unused slots written off): they lack linears this "
                "gateway sends to the service (written by a factory with skip_linear_kinds; unset it so the factory "
                "makes full segments)", len(retired), short_fingerprint(fingerprint), rname, sum(n for _, n in retired))
            if self.settings.shred_consumed:
                try:
                    self._gc_segments({sid for sid, _ in retired})
                except PGWError as exc:
                    log.warning("shredding retired segments failed: %s", exc.message)
            self._after_inventory_change(fingerprint, rname)
        return len(retired)

    def _require_external_counter(self) -> None:
        """Refuse to hand out masks without an external monotonic counter (finding: snapshot restore).

        The HMAC journal sits on the same volume as the database by default, so restoring a
        snapshot of the whole volume rolls both back consistently and consumed slots would be
        reserved again (mask reuse). Only a counter on separate storage (file on another volume,
        TPM NV, HSM/KMS) detects that.
        """
        if self.counter is None and not self.settings.allow_no_external_counter:
            raise ConfigError(
                "refusing to hand out masks without an external monotonic counter: restoring a snapshot of the "
                "mask volume would re-serve consumed masks. Set PGW_MASKSTORE_COUNTER (file on a separate "
                "volume, tpm or provider), or PGW_MASKSTORE_ALLOW_NO_EXTERNAL_COUNTER=true for dev/staging only",
                details={"root": str(self.root)},
            )

    def _fault(self, point: str) -> None:
        if self._fault_hook is not None:
            self._fault_hook(point)

    def _dek_for(self, header: SegmentHeader) -> bytes:
        with self._lock.hold():
            hit = self._dek_cache.get(header.segment_id)
            if hit is not None:
                self._dek_cache.move_to_end(header.segment_id)
                return hit
        dek = self.key_provider.unwrap(WrappedKey(header.kek_id, header.wrapped_dek_bytes))
        if self.settings.dek_cache_size > 0:
            with self._lock.hold():
                self._dek_cache[header.segment_id] = dek
                while len(self._dek_cache) > self.settings.dek_cache_size:
                    self._dek_cache.popitem(last=False)
        return dek

    def _mark_closed(self, rid: str, burned: int) -> None:
        try:
            with self._lock.hold(), self._txn() as conn:
                row = conn.execute("SELECT fingerprint, ring FROM reservations WHERE id=?", (rid,)).fetchone()
                conn.execute("UPDATE reservations SET closed_at=?, burned=? WHERE id=?", (time.time(), burned, rid))
                if row is not None and burned > 0:
                    conn.execute(
                        "UPDATE counters SET burned = burned + ? WHERE fingerprint=? AND ring=?", (burned, *row)
                    )
        except PGWError as exc:
            log.warning("could not record reservation close: %s", exc.message)

    def _on_reservation_closed(self, res: MaskReservation, burned: int) -> None:
        if self._conn is None:
            return
        with self._lock.hold():
            self._open_reservations.pop(res.id, None)
        self._mark_closed(res.id, burned)
        if burned:
            log.debug("reservation %s closed; burned %d unused slots", res.id[:8], burned)
        if self.settings.shred_consumed:
            try:
                self._gc_segments({e.segment_id for e in res.extents})
            except PGWError as exc:
                log.warning("shredding after reservation close failed: %s", exc.message)

    # ---- inventory / metrics -------------------------------------------------------------------
    def inventory(self, fingerprint: str | None = None, ring: RingParams | str | None = None) -> list[Inventory]:
        """Availability per ``(fingerprint, ring)``."""
        q = (
            "SELECT fingerprint, ring, COUNT(*),"
            " SUM(CASE WHEN status='active' THEN slots ELSE 0 END),"
            " SUM(CASE WHEN status='active' THEN slots - next_slot ELSE 0 END),"
            " SUM(bytes) FROM segments WHERE status IN (?, ?)"
        )
        args: list[Any] = list(ON_DISK)
        if fingerprint is not None:
            q += " AND fingerprint=?"
            args.append(fingerprint)
        if ring is not None:
            q += " AND ring=?"
            args.append(_ring_name(ring))
        q += " GROUP BY fingerprint, ring ORDER BY fingerprint, ring"
        with self._lock.hold():
            rows = self.conn.execute(q, args).fetchall()
        out = [Inventory(fp, rg, int(n), int(tot or 0), int(av or 0), int(b or 0)) for fp, rg, n, tot, av, b in rows]
        if not out and fingerprint is not None and ring is not None:
            out = [Inventory(fingerprint, _ring_name(ring), 0, 0, 0, 0)]
        return out

    def available_slots(self, fingerprint: str, ring: RingParams | str) -> int:
        """Unconsumed slots for ``(fingerprint, ring)``."""
        return sum(i.slots_available for i in self.inventory(fingerprint, ring))

    def add_low_water_listener(self, fn: LowWaterListener) -> None:
        """Register a callback fired (at most once per crossing) when inventory drops below low water."""
        with self._lock.hold():
            self._listeners.append(fn)

    def _after_inventory_change(self, fingerprint: str, ring: str) -> None:
        if self._conn is None:
            return
        try:
            inv = self.inventory(fingerprint, ring)[0]
        except (PGWError, IndexError):  # pragma: no cover - defensive
            return
        key = (fingerprint, ring)
        below = inv.slots_available < self.settings.low_water_slots
        with self._lock.hold():
            was = self._below.get(key, False)
            self._below[key] = below
            listeners = list(self._listeners) if below and not was else []
        if below and not was:
            log.warning(
                "mask inventory low: %s %s has %d slots (< %d)",
                short_fingerprint(fingerprint), ring, inv.slots_available, self.settings.low_water_slots,
            )
        for fn in listeners:
            try:
                fn(inv)
            except Exception:
                log.exception("low-water listener failed")

    def metrics(self) -> dict[str, dict[tuple[str, ...], float]]:
        """Values for the ``pgw_masks_*`` metrics (SPEC 11.1), keyed by ``(fingerprint, ring)``.

        The gateway exports them; this package does not depend on ``pgw.observability``.
        """
        out: dict[str, dict[tuple[str, ...], float]] = {
            "pgw_masks_available_slots": {}, "pgw_masks_consumed_slots_total": {},
            "pgw_masks_burned_slots_total": {}, "pgw_masks_low_water": {},
        }
        with self._lock.hold():
            counters = self.conn.execute("SELECT fingerprint, ring, consumed, burned FROM counters").fetchall()
        for fp, rg, consumed, burned in counters:
            out["pgw_masks_consumed_slots_total"][(fp, rg)] = float(consumed)
            out["pgw_masks_burned_slots_total"][(fp, rg)] = float(burned)
            out["pgw_masks_available_slots"][(fp, rg)] = 0.0
        for inv in self.inventory():
            out["pgw_masks_available_slots"][(inv.fingerprint, inv.ring)] = float(inv.slots_available)
        for key, avail in out["pgw_masks_available_slots"].items():
            out["pgw_masks_low_water"][key] = 1.0 if avail < self.settings.low_water_slots else 0.0
        with self._lock.hold():
            (open_res,) = self.conn.execute("SELECT COUNT(*) FROM reservations WHERE closed_at IS NULL").fetchone()
            (unshredded,) = self.conn.execute(
                "SELECT COALESCE(SUM(bytes), 0) FROM segments WHERE status=?", (SegmentStatus.CONSUMED.value,)
            ).fetchone()
        # store-wide series (no labels)
        out["pgw_masks_open_reservations"] = {(): float(open_res)}
        out["pgw_masks_unshredded_bytes"] = {(): float(unshredded)}
        return out

    def reservation_cache_bytes(self, fingerprint: str, ring: RingParams | str) -> int:
        """Worst-case decrypted ``W r`` bytes one reservation caches for ``(fingerprint, ring)``.

        A reservation keeps one decrypted chunk per linear, so this is the largest
        ``chunk_slots x sum(out_features) x bytes_per_element`` over the active segments (read from
        their plaintext headers; no decryption).
        """
        rname = _ring_name(ring)
        with self._lock.hold():
            rows = [SegmentRow.from_row(t) for t in self.conn.execute(
                SELECT_SEGMENTS + " WHERE status=? AND fingerprint=? AND ring=?",
                (SegmentStatus.ACTIVE.value, fingerprint, rname),
            )]
        worst = 0
        for r in rows:
            try:
                with SegmentFile(self.root / r.relpath) as seg:
                    h = seg.header
            except MaskStoreError:
                continue
            worst = max(worst, chunk_cache_bytes(min(h.chunk_slots, h.slots),
                                                 [lin.out_features for lin in h.linears], h.ring_params))
        return worst

    def status(self) -> dict[str, Any]:
        """Non-secret status summary (CLI ``pgw maskstore status``, gateway ``/admin/masks``)."""
        with self._lock.hold():
            m = self._read_meta(self.conn)
            open_res = self.conn.execute("SELECT COUNT(*) FROM reservations WHERE closed_at IS NULL").fetchone()[0]
            by_status = dict(self.conn.execute("SELECT status, COUNT(*) FROM segments GROUP BY status").fetchall())
        return {
            "root": str(self.root),
            "store_id": m.store_id,
            "generation": m.generation,
            "consumed_total": m.consumed,
            "open_reservations": int(open_res),
            "segments_by_status": by_status,
            "key_provider": self.key_provider.describe() if hasattr(self.key_provider, "describe") else {},
            "rollback_protection": {
                "journal": self._journal is not None,
                "counter": self.counter.kind if self.counter is not None else "none",
                "hardware_counter": bool(self.counter is not None and self.counter.hardware),
                "row_macs": self._mac_ok,
            },
            "low_water_slots": self.settings.low_water_slots,
            "inventory": [i.__dict__ for i in self.inventory()],
            "tainted": self._tainted,
        }

    # ---- housekeeping ------------------------------------------------------------------------
    def _leased_segments(self, conn: sqlite3.Connection, segment_ids: set[str] | None) -> set[str]:
        now = time.time()
        leased: set[str] = set()
        q = (
            "SELECT e.segment_id, r.id, r.pid, r.host, r.created_at FROM reservation_extents e"
            " JOIN reservations r ON r.id = e.reservation_id WHERE r.closed_at IS NULL"
        )
        for seg_id, rid, pid, host, created in conn.execute(q).fetchall():
            if segment_ids is not None and seg_id not in segment_ids:
                continue
            if now - float(created) > self.settings.lease_timeout_s:
                continue
            if rid not in self._open_reservations and not _is_live(rid) and self._owner_says_dead(host):
                continue  # written by a previous gateway instance (we hold the owner lock)
            if host == _HOST and rid not in self._open_reservations and not _is_live(rid) and not (
                int(pid) != self._pid and _pid_alive(int(pid))
            ):
                continue  # owner is gone (crashed) or it is ours and already closed
            leased.add(seg_id)
        return leased

    def _gc_segments(self, segment_ids: set[str] | None, *, wait: bool = False) -> int:
        """Shred CONSUMED, unleased segments; return the bytes released.

        Under the store lock and inside the state transaction only the cheap, security-relevant part
        runs: the key header of each file is overwritten with random bytes and synced
        (crypto-erase: the file can never be decrypted again), the file is renamed to a hidden
        ``.<id>.shred`` name and its row marked SHREDDED. The bulk zero pass, truncate and unlink of
        possibly tens of GB then run in a background thread (or inline with ``wait=True``) without
        holding the lock, so concurrent ``reserve()`` calls never wait for disk I/O of a whole segment.
        """
        freed = 0
        detached: list[Path] = []
        with self._lock.hold():
            with self._txn() as conn:
                m = self._load_meta(conn)
                q = SELECT_SEGMENTS + " WHERE status=?"
                rows = [SegmentRow.from_row(t) for t in conn.execute(q, (SegmentStatus.CONSUMED.value,))]
                if segment_ids is not None:
                    rows = [r for r in rows if r.segment_id in segment_ids]
                if not rows:
                    return 0
                leased = self._leased_segments(conn, {r.segment_id for r in rows})
                done: list[SegmentRow] = []
                for r in rows:
                    if r.segment_id in leased:
                        continue
                    self._check_row(m.store_id, r)
                    path = self.root / r.relpath
                    size = crypto_erase(path, fsync=self.settings.fsync)
                    if path.exists():
                        dead = path.with_name(f".{r.segment_id}{_SHRED_SUFFIX}")
                        try:
                            os.replace(path, dead)
                        except OSError as exc:
                            raise MaskStoreError(f"cannot detach erased segment {path.name}: {exc.strerror}") from exc
                        detached.append(dead)
                    freed += size
                    self._update_row(
                        conn, m.store_id, r, next_slot=r.slots, status=SegmentStatus.SHREDDED, gen=r.updated_gen
                    )
                    self._dek_cache.pop(r.segment_id, None)
                    done.append(r)
            for r in done:
                log.info("crypto-erased consumed segment %s (%.1f MB)", r.segment_id, r.bytes / 1e6)
        if detached:
            self._wipe_detached(detached, wait=wait)
        return freed

    def _wipe_one(self, path: Path) -> int:
        try:
            n = wipe_and_unlink(path, zero_fill=self.settings.shred_zero_fill, fsync=self.settings.fsync)
        except MaskStoreError as exc:
            log.warning("background wipe of %s failed (already crypto-erased): %s", path.name, exc.message)
            return 0
        with contextlib.suppress(OSError):
            d = path.parent
            if not any(d.iterdir()):
                d.rmdir()
        return n

    def _wipe_detached(self, paths: Sequence[Path], *, wait: bool) -> None:
        if wait:
            for p in paths:
                self._wipe_one(p)
            return
        with self._wipe_lock:
            if self._wipe_pool is None:
                self._wipe_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pgw-maskstore-wipe")
            for p in paths:
                fut = self._wipe_pool.submit(self._wipe_one, p)
                self._wipe_futures.add(fut)
                fut.add_done_callback(self._wipe_futures.discard)

    def wait_for_wipes(self, timeout: float | None = None) -> bool:
        """Wait for background segment wipes; return True when none is pending."""
        with self._wipe_lock:
            pending = list(self._wipe_futures)
        if not pending:
            return True
        _, not_done = futures_wait(pending, timeout=timeout)
        return not not_done

    def _remove_shred_leftovers(self) -> list[str]:
        """Unlink crypto-erased files whose background wipe was interrupted (crash, shutdown)."""
        removed: list[str] = []
        with self._wipe_lock:
            busy = bool(self._wipe_futures)
        if busy:
            return removed
        for p in self.root.glob(f"*/*/segments/.*{_SHRED_SUFFIX}"):
            if self._wipe_one(p) or not p.exists():
                removed.append(p.name)
        return removed

    def gc(self) -> int:
        """Shred fully consumed segments; return bytes freed.

        Also closes reservations whose owning process died and prunes old audit records.
        """
        with self._lock.hold():
            self._ready()
            with self._txn() as conn:
                self._close_stale_reservations(conn)
                cutoff = time.time() - self.settings.audit_retention_days * 86400
                old = [r for (r,) in conn.execute("SELECT id FROM reservations WHERE closed_at < ?", (cutoff,))]
                conn.executemany("DELETE FROM reservation_extents WHERE reservation_id=?", [(r,) for r in old])
                conn.executemany("DELETE FROM reservations WHERE id=?", [(r,) for r in old])
            self._remove_partials(_PART_MAX_AGE_S)
        # Outside the outer lock: _gc_segments takes it only for the crypto-erase transaction and
        # wipes the detached files without holding it.
        freed = self._gc_segments(None, wait=True)
        self._remove_shred_leftovers()
        return freed

    def _remove_partials(self, max_age_s: float) -> list[str]:
        removed: list[str] = []
        now = time.time()
        for p in self.root.glob(f"*/*/segments/.*{SEGMENT_SUFFIX}.part"):
            with contextlib.suppress(OSError):
                # A locked partial file belongs to a live writer (another factory worker): never removed.
                if now - p.stat().st_mtime >= max_age_s and not partial_in_use(p):
                    p.unlink()
                    removed.append(p.name)
                    log.info("removed partial segment file %s", p.name)
        return removed

    def cleanup_partials(self, max_age_s: float = 0.0) -> list[str]:
        """Delete temp files of segment writes interrupted by a crash; return their names.

        Called by the factory scheduler at start-up. Partial files hold encrypted, never-registered
        masks, so deleting them cannot cause reuse. With the default ``max_age_s=0`` every partial
        file not held by a live writer is removed: each writer keeps an ``flock`` on its temp file until
        the rename (:func:`pgw.maskstore.segment_io.partial_in_use`), so this is safe while other factory
        workers of the store are writing.
        """
        with self._lock.hold():
            return self._remove_partials(max_age_s)

    # ---- key rotation ------------------------------------------------------------------------
    def rotate_kek(self, new_provider: KeyProvider, *, reencrypt: bool = True) -> dict[str, Any]:
        """Switch the store to a new key-encryption key (offline operation).

        Stop all gateway workers and factories of this store first: other processes still hold
        the old key and would refuse the re-authenticated state afterwards (they must be restarted
        with the new provider). The call fails if any reservation is open.

        Steps, all under the store lock:

        1. :meth:`verify_integrity` under the current provider.
        2. With ``reencrypt`` (default), every segment still on disk that is wrapped under another
           KEK is re-encrypted under a fresh DEK wrapped by ``new_provider`` (file replaced
           atomically; the same slots stay consumed). Without it, ``new_provider`` must still be
           able to unwrap the old DEKs (e.g. ``FileKeyProvider(new, previous=[old])``).
        3. State rows and the meta record are re-MACed under ``new_provider`` and the generation
           journal is replaced by a checkpoint under the new key. The journal is staged before the
           DB commit and promoted after it; an interruption is resolved on the next open
           (:meth:`GenerationJournal.recover_pending`).

        Returns:
            Summary ``{"old_kek_id", "new_kek_id", "segments_reencrypted", "bytes_reencrypted"}``.
        """
        if self._mac_ok and new_provider.mac(b"pgw/v1/probe") is None:
            raise ConfigError("the new key provider cannot MAC; rotating would disable rollback detection")
        if not new_provider.can_unwrap:
            raise ConfigError("the new key provider is wrap-only")
        old_kek = self.key_provider.kek_id
        summary: dict[str, Any] = {
            "old_kek_id": old_kek, "new_kek_id": new_provider.kek_id, "segments_reencrypted": 0,
            "bytes_reencrypted": 0,
        }
        with self._lock.hold():
            self.verify_integrity()
            self._ready()
            with self._txn() as conn:
                self._close_stale_reservations(conn)
                (open_res,) = conn.execute("SELECT COUNT(*) FROM reservations WHERE closed_at IS NULL").fetchone()
            if open_res or self._open_reservations:
                raise MaskStoreError(
                    "cannot rotate the KEK while reservations are open; stop the gateways first",
                    details={"open_reservations": int(open_res)},
                )
            rows = [SegmentRow.from_row(t) for t in self.conn.execute(SELECT_SEGMENTS)]
            jhead = self._journal.verify() if self._journal is not None else None
            # 1) re-encrypt segment files (no state change: same segment id, same slots). Resumable:
            #    files already under the new KEK (an earlier, interrupted rotation) are skipped.
            sizes: dict[str, int] = {}
            for r in rows:
                if not reencrypt or r.status not in ON_DISK or r.kek_id == new_provider.kek_id:
                    continue
                path = self.root / r.relpath
                with SegmentFile(path) as src:
                    if src.header.kek_id == new_provider.kek_id:
                        sizes[r.segment_id] = src.layout.total_size
                        continue
                    src.set_dek(self.key_provider.unwrap(WrappedKey(src.header.kek_id, src.header.wrapped_dek_bytes)))
                    secrets = bytearray(src.decrypt(src.layout.secrets_chunk()))
                    dek = os.urandom(DEK_BYTES)
                    wrapped = new_provider.wrap(dek)
                    header = src.header.model_copy(
                        update={
                            "kek_id": wrapped.kek_id,
                            "wrapped_dek": base64.b64encode(wrapped.wrapped).decode(),
                            "nonce_prefix": os.urandom(NONCE_PREFIX_BYTES).hex(),
                        }
                    )
                    sizes[r.segment_id] = self._reencrypt(src, path, header, dek, secrets, replace=True)
                    del dek
                summary["segments_reencrypted"] += 1
                summary["bytes_reencrypted"] += sizes[r.segment_id]
            # 2) switch keys and re-authenticate the state
            old_provider, old_mac_ok = self.key_provider, self._mac_ok
            self.key_provider = new_provider
            self._mac_ok = self._probe_mac()
            self._dek_cache.clear()
            try:
                with self._txn() as conn:
                    m = self._read_meta(conn)
                    for t in conn.execute(SELECT_SEGMENTS).fetchall():
                        r = SegmentRow.from_row(t)
                        kek = new_provider.kek_id if r.segment_id in sizes else r.kek_id
                        size = sizes.get(r.segment_id, r.bytes)
                        conn.execute(
                            "UPDATE segments SET mac=?, kek_id=?, bytes=? WHERE segment_id=?",
                            (self._mac_hex(self._row_mac_msg(m.store_id, r)), kek, size, r.segment_id),
                        )
                    self._write_meta(conn, m)
                    if self._journal is not None:
                        prev = jhead.mac if jhead is not None else bytes(32)
                        self._journal.stage_checkpoint(m.generation, m.consumed, prev)
            except BaseException:
                self.key_provider, self._mac_ok = old_provider, old_mac_ok
                if self._journal is not None:
                    self._journal.pending_path.unlink(missing_ok=True)
                raise
            if self._journal is not None:
                self._journal.promote_pending()
        log.warning(
            "rotated mask store KEK %s -> %s (%d segments re-encrypted)",
            old_kek, new_provider.kek_id, summary["segments_reencrypted"],
        )
        return summary

    def close(self) -> None:
        """Close the state database; open reservations of this process are closed (burned) first.

        Waits for background wipes of crypto-erased segments (they are already undecryptable; an
        interrupted wipe is finished by the next :meth:`gc`).
        """
        for res in list(self._open_reservations.values()):
            if res is not None:
                res.close()
        with self._wipe_lock:
            pool, self._wipe_pool = self._wipe_pool, None
        if pool is not None:
            pool.shutdown(wait=True)
        if self._owner_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._owner_fd)
            self._owner_fd = None
        with self._lock.hold():
            for k in list(self._dek_cache):
                self._dek_cache.pop(k)
            if self._conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._conn.close()
                self._conn = None

    def __enter__(self) -> MaskStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"MaskStore(root={str(self.root)!r})"
