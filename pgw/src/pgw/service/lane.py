"""Service side of the native trip lane (chat-speed plan WP-A1; listener in ``rust/pgw-lane``).

The lane is a second front end next to the WebSocket stream channel for decode-sized calls (1 to
``lane_max_rows`` rows, one item): a fixed binary header of public fields and the same packed
``x_hat`` / ``y_hat`` bytes. It never carries anything the stream channel does not, so the provider
learns nothing new (plan section 3); it only removes framing, msgpack and Python from the trip.

Lane format 2 (``multi`` frames, ``rust/pgw-lane/src/proto.rs``; offered in every ticket unless
``PGW_SERVICE_LANE_MULTI=0``): one frame carries the items of one batched trip, the same items in the same
order as the stream channel's compute request, all under the connection's tenant; same-linear rows run as
one executor call (of at most ``lane_max_rows`` rows where CUDA graphs serve, any count on the kernel path,
as the stream channel's batcher), and the reply is the items' ``y_hat`` in order. Clients send multi
frames only to a service that offered them.

Flow:

1. The gateway calls ``POST /pgw/v1/lane/open`` (same authentication as compute) with a model
   fingerprint and receives a single-use 32-byte ticket (valid :data:`TICKET_TTL_S`), the socket
   path, and the model's linear and ring tables (the header's indices point into them).
2. It connects to the Unix domain socket (only processes of the allowed uids are accepted,
   SO_PEERCRED), sends an ``open`` frame with the ticket, then ``call`` frames. With ``lane = "tcp"``
   the ticket names a TCP port instead (on the service's host address): every connection completes a
   TLS 1.3 handshake first (the service's certificate and key; client certificates verified against
   ``tls.ca_file``, required with ``tls.require_client_cert``), and a ticket issued to a ``lane/open``
   request that presented a client certificate is bound to that certificate's SHA-256, so only a
   connection presenting the same certificate can spend it. Same frames, same checks.
3. Each call is checked (header, table indices, exact body length, deadline cap) before its body
   is read, then admitted against the **shared** admission state (draining, global and per-tenant
   in-flight caps, per-tenant row bucket: one budget with the stream channel) and executed by
   a CUDA graph replayed natively (no Python) when one was captured and passed its self-check,
   otherwise by the regular kernel path through the event loop (:meth:`LaneManager._py_execute`).
4. Refusals ``fallback``, ``unavailable``, ``internal`` and ``busy`` tell the client to resend the
   byte-identical body on the stream channel under the same request id. ``busy`` (the service has
   its maximum of lane connections open) is fatal: it is the only reply on that connection, which
   the service then closes; retry the lane after ``retry_after_ms``. The whole ``open`` frame
   (header and ticket) must arrive within 10 s of connecting.

Fallbacks: no ``pgw_fast`` extension (or one without the lane) -> no lane, ``lane/open`` answers
``unavailable`` and gateways stay on the stream channel. No CUDA, no Triton GEMV, a ring other than
K = 32, a torch without ``CUDAGraph.raw_cuda_graph_exec`` or a failed graph self-check -> the lane
serves through the kernel path instead of graphs. (A self-check mismatch disables graph replay only,
not the lane: the kernel path it falls back to is the reference the check compares against.)

The constants and helpers at the top mirror the Rust wire format (``rust/pgw-lane/src/proto.rs``)
for tests and as the reference for the client package (WP-A3).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import enum
import logging
import os
import secrets
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from pgw.core.errors import (
    ConfigError,
    ErrorCode,
    PGWError,
    ProtocolError,
    RateLimitedError,
    ServiceUnavailableError,
)
from pgw.core.native import fast
from pgw.core.packing import pack_ring
from pgw.core.ring import RingParams

__all__ = [
    "LANE_OPEN_PATH",
    "REPLY_HEADER",
    "REQUEST_HEADER",
    "TICKET_TTL_S",
    "LaneManager",
    "LaneStatus",
    "add_lane_routes",
    "encode_call",
    "encode_multi",
    "encode_open",
    "lane_native_available",
    "parse_reply",
]

log = logging.getLogger(__name__)

# ---- wire format mirror (rust/pgw-lane/src/proto.rs) -----------------------------------------
LANE_VERSION = 1
REQUEST_MAGIC = b"PGWL"
REPLY_MAGIC = b"PGWR"
#: ``magic, version, kind, request id, linear, rows, ring, deadline_ms, body_len, reserved``
REQUEST_HEADER = struct.Struct("<4sHH16sIHHIIQ")
#: ``magic, version, status, request id, queue_us, compute_us, retry_after_ms, body_len``
REPLY_HEADER = struct.Struct("<4sHH16sIIII")
KIND_OPEN = 1
KIND_CALL = 2
#: Lane format 2: the ``multi`` frame (header version 2, kind 4; body = item table + the items' ``x_hat``)
LANE_VERSION_MULTI = 2
KIND_MULTI = 4
MULTI_MAX_ITEMS = 64
MULTI_MAX_ROWS = 256
TICKET_LEN = 32
#: Seconds a ticket stays valid for its ``open`` frame.
TICKET_TTL_S = 30.0
LANE_OPEN_PATH = "/pgw/v1/lane/open"
#: Seconds between drains of the lane's counters into Prometheus (and revocation checks).
DRAIN_INTERVAL_S = 0.5


class LaneStatus(enum.IntEnum):
    """Reply status codes (``Status`` in ``proto.rs``). At or above 16 the service closes the connection."""

    OK = 0
    FALLBACK = 1
    UNAVAILABLE = 2
    RATE_LIMITED = 3
    DEADLINE_EXCEEDED = 4
    INTERNAL = 5
    BAD_HEADER = 16
    BAD_LENGTH = 17
    UNKNOWN_LINEAR = 18
    UNAUTHENTICATED = 19
    PEER_REFUSED = 20
    VERSION = 21
    NOT_OPEN = 22
    BUSY = 23

    @property
    def fatal(self) -> bool:
        """The service closes the connection after this status."""
        return self.value >= 16

    @property
    def fallback(self) -> bool:
        """Resend the byte-identical body on the stream channel."""
        return self in (LaneStatus.FALLBACK, LaneStatus.UNAVAILABLE, LaneStatus.INTERNAL, LaneStatus.BUSY)


assert REQUEST_HEADER.size == 48 and REPLY_HEADER.size == 40


def encode_open(ticket: bytes) -> bytes:
    """An ``open`` frame (header + ticket)."""
    if len(ticket) != TICKET_LEN:
        raise ValueError("ticket must be 32 bytes")
    return REQUEST_HEADER.pack(REQUEST_MAGIC, LANE_VERSION, KIND_OPEN, bytes(16), 0, 0, 0, 0, TICKET_LEN, 0) + ticket


def encode_call(request_id: bytes, linear: int, rows: int, ring: int, body: bytes, deadline_ms: int = 0) -> bytes:
    """A ``call`` frame (header + packed ``x_hat``)."""
    if len(request_id) != 16:
        raise ValueError("request id must be 16 bytes")
    return REQUEST_HEADER.pack(REQUEST_MAGIC, LANE_VERSION, KIND_CALL, request_id, linear, rows, ring, deadline_ms,
                               len(body), 0) + body


@dataclass(frozen=True)
class Reply:
    """A parsed reply header."""

    status: LaneStatus
    request_id: bytes
    queue_us: int
    compute_us: int
    retry_after_ms: int
    body_len: int


def encode_multi(request_id: bytes, items: Sequence[tuple[int, int, bytes]], ring: int = 0,
                 deadline_ms: int = 0) -> bytes:
    """A lane-format-2 ``multi`` frame (tests and the reference for clients): ``items`` = ``(linear index, rows,
    x_hat)`` in order. Header version 2, kind 4, ``linear`` = item count, ``rows`` = total rows; body = the item
    table (``u32 linear, u16 rows, u16 0`` each) then the bodies."""
    table = b"".join(struct.pack("<IHH", int(li), int(r), 0) for li, r, _ in items)
    body = table + b"".join(bytes(x) for _, _, x in items)
    return REQUEST_HEADER.pack(REQUEST_MAGIC, LANE_VERSION_MULTI, KIND_MULTI, request_id, len(items),
                               sum(int(r) for _, r, _ in items), ring, deadline_ms, len(body), 0) + body


def parse_reply(header: bytes) -> Reply:
    """Parse a 40-byte reply header.

    Raises:
        ProtocolError: bad magic, version or status.
    """
    magic, ver, status, rid, q, c, retry, blen = REPLY_HEADER.unpack(header)
    if magic != REPLY_MAGIC or ver != LANE_VERSION:
        raise ProtocolError("not a lane reply")
    try:
        st = LaneStatus(status)
    except ValueError as exc:
        raise ProtocolError(f"unknown lane status {status}") from exc
    return Reply(st, rid, q, c, retry, blen)


def lane_native_available() -> bool:
    """True if the ``pgw_fast`` extension provides the lane."""
    return fast is not None and hasattr(fast, "LaneService")


#: lane status name -> request-metric code (the stream channel's error codes where one fits)
_METRIC_CODE = {
    "ok": "ok", "rate_limited": str(ErrorCode.RATE_LIMITED), "unavailable": str(ErrorCode.UNAVAILABLE),
    "deadline_exceeded": str(ErrorCode.DEADLINE_EXCEEDED), "internal": str(ErrorCode.INTERNAL),
    "bad_header": str(ErrorCode.PROTOCOL), "bad_length": str(ErrorCode.PROTOCOL),
    "unknown_linear": str(ErrorCode.PROTOCOL), "not_open": str(ErrorCode.PROTOCOL),
    "version": str(ErrorCode.VERSION_MISMATCH), "unauthenticated": str(ErrorCode.UNAUTHENTICATED),
    "peer_refused": str(ErrorCode.PERMISSION_DENIED), "fallback": "lane_fallback",
    "busy": str(ErrorCode.UNAVAILABLE),
}


def _peer_uids() -> list[int]:
    """Allowed peer uids: ``PGW_SERVICE_LANE_PEER_UIDS`` (comma-separated), default this process's uid."""
    raw = os.environ.get("PGW_SERVICE_LANE_PEER_UIDS", "").strip()
    if not raw:
        return []
    try:
        return [int(v) for v in raw.split(",") if v.strip()]
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_PEER_UIDS must be comma-separated uids, got {raw!r}") from exc


def _spin_us() -> int:
    """Hybrid wait: microseconds a graph call spins on the stream before blocking
    (``PGW_SERVICE_LANE_SPIN_US``, default 50; 0 = block at once)."""
    raw = os.environ.get("PGW_SERVICE_LANE_SPIN_US", "").strip()
    try:
        return max(0, int(raw)) if raw else 50
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_SPIN_US must be an integer, got {raw!r}") from exc


def _read_spin_us() -> int:
    """Before blocking for a connection's next request, poll its socket this many microseconds
    (``PGW_SERVICE_LANE_READ_SPIN_US``, default 0 = block at once). A decode client's next trip comes a
    few milliseconds after the reply, and a blocking read then pays a scheduler wake-up (slow under gVisor);
    spinning costs one core per busy lane connection. With it a request's body is polled the same way while
    its bytes keep arriving (at most 250 us past the last one), so the end of a request that the link delivers
    over a hundred microseconds or more does not wait for a wake-up either. Nothing on the wire changes."""
    raw = os.environ.get("PGW_SERVICE_LANE_READ_SPIN_US", "").strip()
    try:
        return min(100_000, max(0, int(raw))) if raw else 0
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_READ_SPIN_US must be an integer, got {raw!r}") from exc


def _coalesce_wanted() -> bool:
    """``PGW_SERVICE_COALESCE=1`` (default off): concurrent lane calls of the same linear and ring (any
    tenants) that wait while that linear runs are merged into one device call; a call on an idle linear
    runs at once (no window). Replies are cut back per call (``rust/pgw-lane/src/coalesce.rs``)."""
    v = os.environ.get("PGW_SERVICE_COALESCE", "0").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    raise ConfigError(f"PGW_SERVICE_COALESCE must be 0 or 1, got {v!r}")


def _flag(name: str) -> bool:
    """A 0/1 environment switch (default off)."""
    v = os.environ.get(name, "0").strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    raise ConfigError(f"{name} must be 0 or 1, got {v!r}")


def _zero_copy_wanted() -> bool:
    """``PGW_SERVICE_LANE_ZERO_COPY=1`` (default off): OK replies are taken straight from the CUDA graph's pinned
    output buffer. UDS: a non-blocking ``writev`` while the device lock is held; a remainder the socket does not
    take at once is copied and sent after the lock. TLS: the reply is encrypted from the pinned buffer into the
    connection's records while the lock is held (the socket is not touched) and written after it. Same bytes,
    one copy less."""
    return _flag("PGW_SERVICE_LANE_ZERO_COPY")


def _shm_wanted() -> bool:
    """``PGW_SERVICE_LANE_SHM=1`` (default off): a UDS connection may move its calls to a sealed shared-memory
    segment passed over the authenticated socket (``rust/pgw-lane/src/shm.rs``; same headers and bodies; the
    gateway asks with ``PGW_LANE_SHM=1``). Costs one core per connection while it spins
    (``PGW_SERVICE_LANE_READ_SPIN_US``, 500 us when unset)."""
    return _flag("PGW_SERVICE_LANE_SHM")


def _own_lock_wanted() -> bool:
    """``PGW_SERVICE_LANE_OWN_LOCK=1`` (default off): the lane's CUDA-graph replays take their own per-device
    lock instead of sharing ``DeviceExecutor``'s, so a 1-row lane trip never waits behind a Python-path call
    (stream-channel batches, prefill) on the same GPU. The lane's graphs have their own stream, pinned buffers,
    device buffers and graph pool, so the two paths touch no common memory; the GPU interleaves their kernels.
    Not with the persistent worker (which keeps the shared lock)."""
    return _flag("PGW_SERVICE_LANE_OWN_LOCK")


def _multi_items() -> int:
    """Lane format 2 (``multi`` frames): most items per frame this service serves and offers in its tickets.
    ``PGW_SERVICE_LANE_MULTI`` = 0 / off: format 1 only (a multi frame is refused as a format-1 service refuses
    it); default: 64 (clients send multi frames only when they opt in, see ``pgw.wire.service_lane``)."""
    raw = os.environ.get("PGW_SERVICE_LANE_MULTI", "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return 0
    if raw in ("", "1", "on", "true", "yes"):
        return MULTI_MAX_ITEMS
    try:
        return max(0, min(MULTI_MAX_ITEMS, int(raw)))
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_MULTI must be on, off or an item count, got {raw!r}") from exc


#: Connections of a striped lane session when ``PGW_SERVICE_LANE_STRIPES`` is just "on".
STRIPES_DEFAULT = 4
#: Most connections of a striped lane session (``rust/pgw-lane/src/stripe.rs``: ``MAX_STRIPES``).
STRIPES_MAX = 8


def _stripes() -> int:
    """``PGW_SERVICE_LANE_STRIPES`` (default off): the TCP lane lets a client carry one session's message bodies
    over several TLS connections at once (``rust/pgw-lane/src/stripe.rs``), for network paths that limit each TCP
    connection (AWS outside a placement group: about 5 Gbit/s per flow). ``on`` / ``1`` = up to 4 connections per
    session, a number 2..8 = up to that many, ``0`` / ``off`` = no striping. The ticket then offers ``"stripes"``;
    a client that does not ask (``PGW_LANE_STRIPES``) is served on one connection as before. Every connection of
    a session is its own TLS 1.3 connection to this listener (the same client-certificate checks; joined with a
    secret sent inside the session's first connection) and counts against ``max_inflight_requests`` connections.
    The bytes of every message are unchanged; how a body is cut is a function of its length alone."""
    raw = os.environ.get("PGW_SERVICE_LANE_STRIPES", "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return 0
    if raw in ("1", "on", "true", "yes"):
        return STRIPES_DEFAULT
    try:
        n = int(raw)
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_STRIPES must be on, off or 2..{STRIPES_MAX}, got {raw!r}") from exc
    if not 2 <= n <= STRIPES_MAX:
        raise ConfigError(f"PGW_SERVICE_LANE_STRIPES must be on, off or 2..{STRIPES_MAX}, got {raw!r}")
    return n


#: Megabytes of a weight a prefetch reads when ``PGW_SERVICE_LANE_PREFETCH`` is just "on" (an L40S keeps about
#: this much of the last-read weight in its cache: measured 64, 80 and 96 MB equal, the whole 136 MB worse)
PREFETCH_DEFAULT_MB = 80


def _prefetch_mb() -> int:
    """``PGW_SERVICE_LANE_PREFETCH`` (default off): megabytes of the *next* trip's weight the lane reads into the
    GPU's cache while the device idles between two trips (``1`` / ``on`` = :data:`PREFETCH_DEFAULT_MB`; a number =
    that many MB; ``0`` / ``off`` = never). The next linear is learned from the order the model's linears are
    called in (public header fields); the prefetch is a second CUDA graph per linear on its own stream that reads
    the public weight and writes a scratch buffer, launched natively after a reply and never waited for
    (``rust/pgw-lane/src/prefetch.rs``). Replies are unchanged (same graphs, same bytes). Meant for a GPU that
    serves few sessions: it is skipped while the device is busy, and a wrong guess costs one useless read. Only
    GPUs whose cache holds tens of MB gain (L40S / Ada: yes)."""
    raw = os.environ.get("PGW_SERVICE_LANE_PREFETCH", "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return 0
    if raw in ("1", "on", "true", "yes"):
        return PREFETCH_DEFAULT_MB
    try:
        return max(0, min(4096, int(raw)))
    except ValueError as exc:
        raise ConfigError(f"PGW_SERVICE_LANE_PREFETCH must be on, off or megabytes, got {raw!r}") from exc


def prefetch_rows(m: int, row_bytes: int, cap_mb: int) -> int:
    """Output rows of an ``m``-row weight (``row_bytes`` bytes per row) a prefetch of ``cap_mb`` MB reads: whole
    32-row tiles, at least one tile, at most ``m``."""
    if cap_mb <= 0 or m <= 0:
        return 0
    return max(min(32, m), min(m, cap_mb * 1_000_000 // max(1, row_bytes) // 32 * 32))


def _graphs_wanted() -> bool:
    """``PGW_SERVICE_LANE_GRAPHS=0`` turns CUDA-graph replay off (the lane then uses the kernel path)."""
    return os.environ.get("PGW_SERVICE_LANE_GRAPHS", "1").strip().lower() not in ("0", "false", "no", "off")


@dataclass
class _Slot:
    fingerprint: str
    linears: list[str]
    rings: list[RingParams]


@dataclass
class GraphReport:
    """Outcome of the startup capture and equality self-check."""

    captured: int = 0
    checked: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    disabled: str | None = None
    seconds: float = 0.0
    #: ``PGW_SERVICE_TRITON_GEMV_TUNE_ROWS``: the few-row launch tuning per device (``triton_gemv.tune_rows``)
    tuning: dict[str, Any] = field(default_factory=dict)
    #: ``PGW_SERVICE_LANE_PREFETCH``: prefetch graphs registered (one per linear)
    prefetch: int = 0


class LaneManager:
    """Owns the native lane of one service (see the module docstring).

    Args:
        settings: Service settings (``lane``, ``lane_socket``, ``lane_max_rows``, limits).
        state: The app's :class:`pgw.service.app.ServiceState`.
    """

    def __init__(self, settings: Any, state: Any):
        self.settings = settings
        self.state = state
        self.svc: Any = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._slots: dict[str, int] = {}
        self._tables: dict[int, _Slot] = {}
        self._task: asyncio.Task[None] | None = None
        # tenant -> token id -> identity, for revocation: keyed by token so a tenant's identity set
        # is bounded by its tokens (no eviction window a revoked token could fall out of)
        self._identities: dict[str, dict[str, Any]] = {}
        self._graphs: list[Any] = []  # torch graphs and buffers kept alive while registered
        self.graph_report = GraphReport()
        self._persistent: list[Any] = []  # pgw.service.persistent groups (opt-in)
        self.persistent_report: Any = None
        self.unavailable_reason: str | None = None
        #: fused2 pair items (opt-in, :mod:`pgw.service.fused2_lane`): lane fingerprint -> entry, slot -> entry
        self.fused2: dict[str, Any] = {}
        self._f2slots: dict[int, Any] = {}
        self._timing_every = float(os.environ.get("PGW_SERVICE_LANE_TIMING_LOG_S", "0") or 0)
        self._timing_at = 0.0
        self._timing_calls = 0.0

    # ---- lifecycle ---------------------------------------------------------------------------
    @classmethod
    def from_settings(cls, settings: Any, state: Any) -> LaneManager | None:
        """A manager when ``settings.lane`` asks for one, else ``None``.

        Raises:
            ConfigError: ``lane = "tcp"`` with a password-protected TLS key (the native listener reads only
                unencrypted PEM keys).
        """
        if settings.lane == "off":
            return None
        if settings.lane == "tcp" and settings.tls.key_password is not None:
            raise ConfigError("lane = 'tcp' needs an unencrypted tls.key_file (the native TLS listener cannot "
                              "use tls.key_password); use lane = 'off' or an unencrypted key")
        return cls(settings, state)

    @property
    def transport(self) -> str:
        """``uds`` or ``tcp`` (TLS)."""
        return "tcp" if self.settings.lane == "tcp" else "uds"

    @property
    def running(self) -> bool:
        """True while the native listener runs."""
        return self.svc is not None

    async def start(self) -> bool:
        """Start the listener, publish the loaded models, attach shared admission to the handler,
        capture graphs (CUDA) and start the metrics drain. False (and a warning) when the native
        lane is unavailable: the service then runs without it."""
        loop = asyncio.get_running_loop()
        ok = await asyncio.to_thread(self._start_sync, loop)
        if ok:
            self._task = loop.create_task(self._drain_loop())
        return ok

    def _start_sync(self, loop: asyncio.AbstractEventLoop) -> bool:
        s = self.settings
        if not lane_native_available():
            self.unavailable_reason = "the pgw_fast extension with the lane is not installed"
            log.warning("lane = %r requested but %s; serving the stream channel only", s.lane, self.unavailable_reason)
            return False
        self.loop = loop
        cap_ms = int(min(s.max_deadline_s or 120.0, 3600.0) * 1000)
        self._load_fused2(s)
        use_graphs = _graphs_wanted() and self._any_cuda()
        from pgw.service.persistent import exec_mode

        opt: dict[str, Any] = {}
        if _coalesce_wanted():
            opt["coalesce"] = True
        use_persistent = exec_mode() == "persistent" and self._any_cuda()
        if use_persistent:
            opt["persistent"] = True
        if _zero_copy_wanted():
            opt["zero_copy"] = True
        if _shm_wanted() and self.transport != "tcp":
            opt["shm"] = True
        if hasattr(fast.LaneService, "max_items") and (mi := _multi_items()):
            opt["max_items"] = mi
            if not use_graphs and not use_persistent:
                # only the kernel path serves calls (it takes any row count, as the stream channel's batcher):
                # a multi frame's same-linear run is one call; with graphs, calls of at most max_rows rows
                opt["multi_merge_rows"] = MULTI_MAX_ROWS
        listen: dict[str, Any] = {}
        if self.transport == "tcp":
            if not hasattr(fast.LaneService, "port"):
                self.unavailable_reason = "the pgw_fast extension has no TCP+TLS lane (rebuild it)"
                log.warning("lane = 'tcp' requested but %s; serving the stream channel only", self.unavailable_reason)
                return False
            tls = s.tls
            assert tls.cert_file is not None and tls.key_file is not None  # ServiceSettings checks lane = 'tcp'
            listen = {"tls_addr": _socket_addr(s.host, int(s.lane_port or 0)),
                      "tls_cert_pem": tls.cert_file.read_bytes(), "tls_key_pem": tls.key_file.read_bytes(),
                      "tls_client_ca_pem": tls.ca_file.read_bytes() if tls.ca_file is not None else None,
                      "require_client_cert": bool(tls.require_client_cert)}
            if hasattr(fast.LaneService, "stripes") and (ns := _stripes()):
                opt["stripes"] = ns  # TLS only: several connections per session (PGW_SERVICE_LANE_STRIPES)
            path = ""
            wan_tcp_check()
        else:
            s.lane_socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = str(s.lane_socket)
        self.svc = fast.LaneService(
            path, peer_uids=_peer_uids(), max_rows=int(s.lane_max_rows), deadline_cap_ms=cap_ms,
            max_connections=int(s.max_inflight_requests), max_inflight=int(s.max_inflight_requests),
            tenant_max_inflight=s.tenant_max_inflight, tenant_rows_per_s=s.tenant_rows_per_s,
            tenant_burst_rows=float(s.tenant_burst_rows) if s.tenant_burst_rows else None,
            retry_after_ms=round(s.retry_after_s * 1000), executor=self._py_execute, use_graphs=use_graphs,
            spin_us=_spin_us(), **listen,
            **({"read_spin_us": rs} if (rs := _read_spin_us()) else {}), **opt,
        )
        for m in self.state.registry.models():
            self._slot_for(m.fingerprint)
        for fp in self.fused2:
            self._slot_for(fp)
        self.state.handler.lane_admission = self.svc
        if use_persistent or (use_graphs and not _own_lock_wanted()):
            self._install_device_locks()
        if use_graphs:
            self.graph_report = capture_lane_graphs(self)
        if use_persistent:  # pragma: no cover - GPU only
            from pgw.service.persistent import start_lane_persistent

            self.persistent_report = start_lane_persistent(self)
        off = self.graph_report.disabled
        where = f"TLS port {self.svc.port}" if self.transport == "tcp" else str(s.lane_socket)
        log.info("trip lane listening on %s (max rows %d, graphs %d%s%s)", where, s.lane_max_rows,
                 self.svc.graph_count, f", graphs off: {off}" if off else "",
                 f", prefetch graphs {self.graph_report.prefetch} ({_prefetch_mb()} MB)"
                 if self.graph_report.prefetch else "")
        return True

    def set_draining(self) -> None:
        """Refuse new lane calls (``unavailable``; clients fall back to the stream channel, which is
        draining too)."""
        if self.svc is not None:
            self.svc.set_draining(True)

    async def stop(self, timeout: float = 5.0) -> None:
        """Stop the listener, release graphs and detach from the handler."""
        if self.svc is None:
            return
        svc = self.svc
        svc.set_draining(True)
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: S110 - best effort on shutdown
                pass
        await asyncio.to_thread(svc.stop, timeout)
        await asyncio.to_thread(svc.clear_graphs)
        if self._persistent:
            from pgw.service.persistent import stop_lane_persistent

            await asyncio.to_thread(stop_lane_persistent, self)
        self.drain_metrics()
        self._graphs.clear()
        if getattr(self.state.handler, "lane_admission", None) is svc:
            self.state.handler.lane_admission = None
        self.svc = None

    # ---- tables and tickets ------------------------------------------------------------------
    def _load_fused2(self, s: Any) -> None:
        """fused2 pair items (opt-in): entries the app state already holds (``state.fused2``) or the environment
        asks for (:func:`pgw.service.fused2_lane.load_fused2_entries`), each published as its own lane model."""
        entries = getattr(self.state, "fused2", None)
        if entries is None:
            from pgw.service.fused2_lane import load_fused2_entries

            entries = load_fused2_entries(self.state, max_rows=int(s.lane_max_rows))
        self.fused2 = dict(entries or {})
        from pgw.service.fused2_lane import fused2_maskgen_models

        f2m = fused2_maskgen_models(self.fused2)  # opt-in (PGW_SERVICE_FUSED2_MASKGEN): encrypted fused2 factory
        if f2m:
            self.state.handler.fused2_maskgen = f2m

    def _slot_for(self, fingerprint: str) -> int:
        slot = self._slots.get(fingerprint)
        if slot is not None:
            return slot
        f2 = self.fused2.get(fingerprint)
        if f2 is not None:
            slot = len(self._slots)
            self.svc.set_model(slot, f2.table(), [(f2.ring.name, int(f2.ring.bytes_per_element))])
            self._slots[fingerprint] = slot
            self._tables[slot] = _Slot(fingerprint, f2.names(), [f2.ring])
            self._f2slots[slot] = f2
            return slot
        m = self.state.registry.get(fingerprint)
        rings = [RingParams.from_name(r) for r in m.rings]
        linears = [sp.id.key for sp in m.specs]
        slot = len(self._slots)
        self.svc.set_model(slot, [(int(sp.in_features), int(sp.out_features), str(sp.id.kind.value)) for sp in m.specs],
                           [(r.name, int(r.bytes_per_element)) for r in rings])
        self._slots[fingerprint] = slot
        self._tables[slot] = _Slot(fingerprint, linears, rings)
        return slot

    def open_ticket(self, identity: Any, fingerprint: str, *, client_cert_der: bytes | None = None,
                    client_cert_seen: bool = False) -> dict[str, Any]:
        """Issue a ticket for ``identity`` (a :class:`pgw.service.TenantIdentity` or ``None``) and model
        ``fingerprint``: the ``lane/open`` reply. On the TCP lane a ticket asked for with a client certificate
        (``client_cert_der``, the verified certificate of the ``lane/open`` request) is bound to it: only a TLS
        connection presenting the same certificate can spend it.

        Raises:
            ServiceUnavailableError: no lane, draining, or (TCP) a request authenticated with a client certificate
                the service cannot bind the ticket to (``client_cert_seen`` without ``client_cert_der``).
            PGWError: unknown model (``model_not_found``).
        """
        if self.svc is None:
            raise ServiceUnavailableError("the trip lane is not available on this service",
                                          details={"reason": self.unavailable_reason or "not running"})
        if self.svc.draining or self.state.handler.draining:
            raise ServiceUnavailableError("service is draining", details={"retry_after_s": self.settings.retry_after_s})
        tenant = getattr(identity, "tenant_id", None) or "anonymous"
        acc = getattr(self.state.handler, "accounts", None)
        if acc is not None:  # SDK keys: model scope, quota and row rate (pgw.service.accounts)
            acc.admit(tenant, fingerprint, 0)
        slot = self._slot_for(fingerprint)
        t = self._tables[slot]
        ticket = secrets.token_bytes(TICKET_LEN)
        bind: bytes | None = None
        if self.transport == "tcp":
            if client_cert_seen and client_cert_der is None:
                raise ServiceUnavailableError("the TCP trip lane cannot bind this client certificate (the "
                                              "certificate itself is not available to the service)",
                                              details={"reason": "client certificate not bindable"})
            bind = client_cert_der
        self.svc.add_ticket(ticket, tenant, slot, TICKET_TTL_S, bind)
        if acc is not None:
            acc.lane_opened(tenant, t.fingerprint)
        token_id = getattr(identity, "token_id", None)
        if token_id is not None and callable(getattr(identity, "still_valid", None)):
            self._identities.setdefault(tenant, {})[str(token_id)] = identity
        where: dict[str, Any] = ({"port": int(self.settings.lane_advertised_port or self.svc.port),
                                  "alpn": "pgw-lane/1"} if self.transport == "tcp"
                                 else {"socket": str(self.settings.lane_socket)})
        return {
            "version": LANE_VERSION,
            "transport": self.transport,
            **where,
            "ticket": ticket.hex(),
            "ttl_s": TICKET_TTL_S,
            "fingerprint": t.fingerprint,
            "linears": list(t.linears),
            "rings": [r.name for r in t.rings],
            "max_rows": int(self.settings.lane_max_rows),
            "deadline_cap_ms": int(min(self.settings.max_deadline_s or 120.0, 3600.0) * 1000),
            **self._multi_offer(),
            # striping (TCP lane, opt-in): most connections of one session; absent = one connection, as before
            **({"stripes": ns} if self.transport == "tcp" and (ns := int(getattr(self.svc, "stripes", 0) or 0)) >= 2
               else {}),
            # fused2 lane models: the item table's version (2: with the folded-head pair item)
            **({"fused2_items": int(self._f2slots[slot].items_version)} if slot in self._f2slots else {}),
        }

    def _multi_offer(self) -> dict[str, Any]:
        """The ticket fields of lane format 2 when this listener serves multi frames (else none: a format-1
        ticket, which every client reads as one item per call). ``version`` stays 1 for older clients."""
        mi = int(getattr(self.svc, "max_items", 0) or 0)
        if not mi:
            return {}
        return {"versions": [LANE_VERSION, LANE_VERSION_MULTI], "max_items": mi,
                "max_multi_rows": int(getattr(self.svc, "max_multi_rows", MULTI_MAX_ROWS))}

    # ---- Python executor (calls without a graph) ---------------------------------------------
    def _py_execute(self, slot: int, linear: int, ring: int, rows: int, body: bytes, tenant: str,
                    remaining_s: float) -> bytes | int:
        """Runs on a lane connection thread (GIL held): the regular kernel path on the event loop."""
        f2 = self._f2slots.get(slot)
        if f2 is not None:  # fused2 pair item without a graph: the eager op, under the device's lane lock
            try:
                with self._f2_lock(f2):
                    return cast("bytes | int", f2.run(linear, rows, body))
            except Exception as exc:
                log.warning("fused2 lane call failed: %s", type(exc).__name__)
                return int(LaneStatus.INTERNAL)
        loop = self.loop
        t = self._tables.get(slot)
        if loop is None or t is None or loop.is_closed():
            return int(LaneStatus.FALLBACK)
        handler = self.state.handler
        fp, lin, rp = t.fingerprint, t.linears[linear], t.rings[ring]
        fut: concurrent.futures.Future[bytes] = concurrent.futures.Future()
        task: list[asyncio.Future[bytes]] = []

        def run() -> None:  # on the event loop: inline on an idle device (one hop), else the batcher's queue
            if not fut.set_running_or_notify_cancel():
                return
            try:
                y = handler.lane_compute_inline(fp, lin, rp, rows, body)
            except BaseException as exc:
                fut.set_exception(exc)
                return
            if y is not None:
                fut.set_result(y)
                return
            tk = asyncio.ensure_future(handler.lane_compute(fp, lin, rp, rows, body, tenant))
            task.append(tk)

            def done(f: asyncio.Future[bytes]) -> None:
                if f.cancelled():
                    fut.set_exception(TimeoutError())
                elif f.exception() is not None:
                    fut.set_exception(f.exception())
                else:
                    fut.set_result(f.result())

            tk.add_done_callback(done)

        loop.call_soon_threadsafe(run)
        try:
            return bytes(fut.result(timeout=remaining_s))
        except TimeoutError:
            if not fut.cancel():  # running: cancel the queued kernel call, if any, on the loop
                loop.call_soon_threadsafe(lambda: [tk.cancel() for tk in task])
            return int(LaneStatus.DEADLINE_EXCEEDED)
        except RateLimitedError:
            return int(LaneStatus.RATE_LIMITED)
        except ServiceUnavailableError:
            return int(LaneStatus.UNAVAILABLE)
        except PGWError as exc:
            if exc.code == ErrorCode.DEADLINE_EXCEEDED:
                return int(LaneStatus.DEADLINE_EXCEEDED)
            log.warning("lane call failed on the kernel path: %s", exc.code)
            return int(LaneStatus.INTERNAL)

    def _f2_lock(self, f2: Any) -> Any:
        """The lock a fused2 op's eager call holds: the same device lock(s) its graph replays hold on CUDA (the
        op's device buffers are shared with its graphs), the entry's own lock on CPU."""
        if f2.device.type == "cuda":  # pragma: no cover - GPU only
            from pgw.service.gpu_exec import device_executor

            return _capture_locks(self, device_executor(f2.device), f2.device)
        return f2.lock

    # ---- metrics and revocation --------------------------------------------------------------
    async def _drain_loop(self) -> None:
        while True:
            await asyncio.sleep(DRAIN_INTERVAL_S)
            try:
                self.drain_metrics()
                await self._check_revocations()
                self._log_timing()
            except Exception:  # metrics must never stop the lane
                log.exception("lane metrics drain failed")

    def _log_timing(self) -> None:
        """``PGW_SERVICE_LANE_TIMING_LOG_S`` (default off): every so many seconds with traffic, log the
        listener's per-call time split and the prefetch counters (measurement runs)."""
        every = self._timing_every
        if every <= 0 or time.monotonic() - self._timing_at < every:
            return
        self._timing_at = time.monotonic()
        st = self.status()
        calls = st.get("trip_timing_us", {}).get("calls", 0.0)
        if calls != self._timing_calls:
            self._timing_calls = calls
            log.info("lane timing: %s prefetch: %s", st.get("trip_timing_us"), st.get("prefetch"))

    async def _check_revocations(self) -> None:
        """Close the lane connections of tenants whose token was revoked. ``still_valid`` may stat or
        reload the tokens file, so it runs off the event loop (as the stream channel's watcher does)."""
        snapshot = [(t, tid, i) for t, ids in self._identities.items() for tid, i in ids.items()]
        if not snapshot:
            return
        dead = await asyncio.to_thread(lambda: [(t, tid) for t, tid, i in snapshot if not i.still_valid()])
        if not dead or self.svc is None:
            return
        for tenant in sorted({t for t, _ in dead}):
            log.info("revoking lane connections of tenant %s (credentials revoked)", tenant)
            self.svc.revoke_tenant(tenant)
        for tenant, tid in dead:
            ids = self._identities.get(tenant)
            if ids is not None:
                ids.pop(tid, None)
                if not ids:
                    del self._identities[tenant]

    def drain_metrics(self) -> dict[str, Any]:
        """Fold the lane's counters into the service metrics; returns the raw drain (tests)."""
        if self.svc is None:
            return {}
        d: dict[str, Any] = self.svc.drain_stats()
        acc = getattr(self.state.handler, "accounts", None)
        if acc is not None:  # SDK key usage; close the lane connections of revoked or over-quota keys
            for tenant in acc.record_lane(d):
                self.svc.revoke_tenant(tenant)
        m = self.state.metrics
        if not m.enabled:
            return d
        for tenant, status, buckets, total, count in d["requests"]:
            code = _METRIC_CODE.get(status, status)
            m._child("pgw_service_requests_total", tenant, code).inc(count)
            _bulk_observe(m._child("pgw_service_request_seconds", tenant), buckets, total, count)
        for tenant, kind, rows in d["rows"]:
            m.rows(tenant, kind, rows)
        for tenant, bin_, bout in d["bytes"]:
            m.bytes_io(tenant, bin_, bout)
        return d

    def status(self) -> dict[str, Any]:
        """Readiness details."""
        if self.svc is None:
            return {"running": False, "reason": self.unavailable_reason}
        where = {"port": self.svc.port} if self.transport == "tcp" else {"socket": self.svc.path}
        out = {"running": True, "transport": self.transport, **where, "connections": self.svc.connections(),
               "graphs": self.svc.graph_count, "graphs_disabled": self.svc.graphs_disabled_reason}
        if self.graph_report.prefetch:
            names = ("launched", "skipped_busy", "skipped_stale", "predicted", "trips", "overlapped", "launch_ns")
            out["prefetch"] = {"graphs": self.graph_report.prefetch,
                               **dict(zip(names, self.svc.prefetch_stats, strict=False))}
        timing = self.trip_timing()
        if timing:
            out["trip_timing_us"] = timing
        return out

    def trip_timing(self) -> dict[str, float]:
        """The listener's own time per OK single call, microseconds (means since start): reading the body,
        admission + executor + counters, writing the reply, the after-reply hook, and the idle gap before a
        request (the client's work and the network as seen from here). Empty without calls."""
        snap = getattr(self.svc, "trip_timing", None)
        if not snap or not snap[0]:
            return {}
        n = snap[0]
        names = ("body", "exec", "write", "after", "gap")
        return {"calls": float(n), **{k: round(v / n / 1e3, 2) for k, v in zip(names, snap[1:], strict=True)}}

    # ---- CUDA --------------------------------------------------------------------------------
    def _devices(self) -> set[str]:
        """Every device a served kernel uses (all shards of tensor-parallel kernels)."""
        return {str(d) for m in self.state.registry.models() for k in m.kernels.values()
                for d in getattr(k, "devices", [k.device])} | {str(f2.device) for f2 in self.fused2.values()}

    def _any_cuda(self) -> bool:
        return any(d.startswith("cuda") for d in self._devices()) or any(
            f2.device.type == "cuda" for f2 in self.fused2.values())

    def _install_device_locks(self) -> None:  # pragma: no cover - GPU only
        """Make the lane and the Python path share one lock per device (one call per device)."""
        from pgw.service.gpu_exec import device_executor

        for dev in self._devices():
            d = torch.device(dev)
            if d.type == "cuda":
                ex = device_executor(d)
                ex.share_lock(self.svc.device_lock(int(d.index or 0)))


def wan_tcp_check(proc: Path | None = None) -> dict[str, str]:
    """Log the kernel TCP settings that cost a TCP lane round trips over a WAN (docs/sdk/wan.md) and return them.

    ``net.ipv4.tcp_slow_start_after_idle = 1`` (every OS's default) collapses this side's congestion window to 10
    segments after an idle gap longer than the RTO, and shrinks it while the sender is application-limited: the
    first replies after a pause between chats (a 7B gate_up reply is 148 KB, the masked head's 594 KB) then take
    2-4 extra RTTs (measured over the emulated WAN: 81 -> 21 ms at RTT 20 with 0). The provider sends the large
    replies, so its setting is the one that matters; it is per network namespace (``docker run --sysctl
    net.ipv4.tcp_slow_start_after_idle=0``, Kubernetes ``securityContext.sysctls`` once the kubelet allows it, or
    ``sysctl -w`` on a host). Read-only here: the service never changes a kernel setting."""
    base = proc or Path("/proc/sys/net/ipv4")
    out: dict[str, str] = {}
    for k in ("tcp_slow_start_after_idle", "tcp_congestion_control"):
        try:
            out[k] = (base / k).read_text().strip()
        except OSError:
            out[k] = "?"
    if out["tcp_slow_start_after_idle"] == "1":
        log.warning("TCP lane: net.ipv4.tcp_slow_start_after_idle=1 here; over a WAN the first replies after an idle "
                    "gap take 2-4 extra round trips. Set it to 0 for this service's network namespace "
                    "(docs/sdk/wan.md)")
    else:
        log.info("TCP lane: tcp_slow_start_after_idle=%s, congestion control %s", out["tcp_slow_start_after_idle"],
                 out["tcp_congestion_control"])
    return out


def _socket_addr(host: str, port: int) -> str:
    """``ip:port`` for the native TCP listener (a host name is resolved once; IPv6 in brackets)."""
    import ipaddress
    import socket as _socket

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = ipaddress.ip_address(_socket.getaddrinfo(host, port, type=_socket.SOCK_STREAM)[0][4][0])
    return f"[{ip}]:{port}" if ip.version == 6 else f"{ip}:{port}"


def _bulk_observe(hist: Any, buckets: Sequence[int], total: float, count: int) -> None:
    """Add pre-bucketed observations to a ``prometheus_client`` histogram child (same bucket bounds).

    Uses the child's bucket counters when they are reachable, else observes each bucket's upper
    bound (the sum is then approximate).
    """
    b = getattr(hist, "_buckets", None)
    s = getattr(hist, "_sum", None)
    if isinstance(b, list) and len(b) == len(buckets) and s is not None:
        for v, c in zip(b, buckets, strict=True):
            if c:
                v.inc(c)
        s.inc(total)
        return
    from pgw.service.metrics import _LATENCY_BUCKETS

    bounds = (*_LATENCY_BUCKETS, _LATENCY_BUCKETS[-1])
    for bound, c in zip(bounds, buckets, strict=False):
        for _ in range(min(int(c), 10000)):
            hist.observe(bound)


# ---- CUDA graph capture and self-check (GPU only) -------------------------------------------
def _graph_api_ok() -> str | None:
    if not torch.cuda.is_available():
        return "no CUDA"
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec"):
        return f"torch {torch.__version__} has no CUDAGraph.raw_cuda_graph_exec"
    why = fast.lane_cuda_driver_status() if fast is not None else "no native extension"
    return None if why is None else str(why)


def _as_ptr(handle: Any) -> int:
    """A CUDA handle as an integer address (torch returns an int or a cuda-python object)."""
    if isinstance(handle, int):
        return handle
    get = getattr(handle, "getPtr", None)
    return int(get()) if callable(get) else int(handle)


def capture_lane_graphs(mgr: LaneManager, *, inject_mismatch: bool = False,
                        rows_list: Sequence[int] | None = None) -> GraphReport:
    """Capture ``[H2D, memset, GEMV, D2H]`` graphs per (linear, K=32 ring, rows) on every CUDA
    device, register them with the lane, and replay each once **through the native serving path**
    against the digit-GEMM path on random and extreme inputs. Any mismatch (or ``inject_mismatch``)
    disables graph replay for the whole lane (calls then use the kernel path); so does any capture
    error. Returns what happened.
    """
    rep = GraphReport()
    t0 = time.perf_counter()
    why = _graph_api_ok()
    if why is not None:
        rep.disabled = why
        mgr.svc.disable_graphs(why)
        log.info("lane CUDA graphs off: %s", why)
        return rep
    rows_list = list(rows_list or range(1, int(mgr.settings.lane_max_rows) + 1))
    try:  # pragma: no cover - GPU only
        by_dev: dict[str, list[tuple[int, int, int, Any, RingParams]]] = {}
        sharded: list[tuple[int, int, int, Any, RingParams]] = []
        for fp, slot in mgr._slots.items():
            if slot in mgr._f2slots:  # fused2 entries are not registry models: captured below
                continue
            t = mgr._tables[slot]
            model = mgr.state.registry.get(fp)
            for li, name in enumerate(t.linears):
                kern = model.kernel(name)
                for ri, ring in enumerate(t.rings):
                    if ring.k != 32:
                        rep.skipped["ring_not_k32"] = rep.skipped.get("ring_not_k32", 0) + 1
                    elif kern.device.type != "cuda" or not kern.triton_gemv:
                        rep.skipped["no_fused_gemv"] = rep.skipped.get("no_fused_gemv", 0) + 1
                    elif getattr(kern, "shards", None) is not None:
                        sharded.append((slot, li, ri, kern, ring))
                    else:
                        by_dev.setdefault(str(kern.device), []).append((slot, li, ri, kern, ring))
        for dev, entries in by_dev.items():
            _capture_device(mgr, torch.device(dev), entries, rows_list, rep, inject_mismatch)
            if rep.disabled:
                break
        if sharded and not rep.disabled:
            _capture_sharded(mgr, sharded, rows_list, rep, inject_mismatch)
        for slot, f2 in mgr._f2slots.items():  # fused2 pair items (opt-in)
            if rep.disabled:
                break
            if f2.device.type != "cuda":
                rep.skipped["fused2_not_cuda"] = rep.skipped.get("fused2_not_cuda", 0) + len(f2.items)
                continue
            from pgw.service.fused2_lane import capture_fused2_graphs

            capture_fused2_graphs(mgr, f2, slot, [r for r in rows_list if r <= f2.ops[0].max_rows], rep)
    except Exception as exc:  # pragma: no cover - GPU only
        rep.disabled = f"capture failed: {type(exc).__name__}: {str(exc)[:200]}"
    if rep.disabled:
        mgr.svc.disable_graphs(rep.disabled)
        log.error("lane CUDA graphs disabled: %s; lane calls use the kernel path", rep.disabled)
    rep.seconds = time.perf_counter() - t0
    return rep


def _capture_locks(mgr: LaneManager, ex: Any, device: torch.device) -> Any:  # pragma: no cover - GPU only
    """The locks a lane graph capture holds: the Python path's device lock and, when the lane has its own
    (``PGW_SERVICE_LANE_OWN_LOCK``), the lane's too, so no lane replay is launched on the capture stream while
    a graph is being captured on it."""
    import contextlib

    stack = contextlib.ExitStack()
    stack.enter_context(ex.lock)
    if _own_lock_wanted():  # otherwise ``ex.lock`` is the lane's lock already (one lock, not re-entrant)
        stack.enter_context(mgr.svc.device_lock(int(device.index or 0)))
    return stack


def _capture_device(mgr: LaneManager, device: torch.device, entries: list[tuple[int, int, int, Any, RingParams]],
                    rows_list: list[int], rep: GraphReport, inject_mismatch: bool) -> None:  # pragma: no cover - GPU
    from pgw.core.triton_gemv import max_rows, ring_gemv, tune_rows, tune_rows_wanted
    from pgw.service.gpu_exec import device_executor, trip_stream

    ex = device_executor(device)
    rmax = max(rows_list)
    if rmax > max_rows(device):
        rows_list = [r for r in rows_list if r <= max_rows(device)]
        rmax = max(rows_list, default=0)
        if not rows_list:
            rep.skipped["device_rows"] = len(entries)
            return
    n_max = max(int(k.in_features) for *_, k, _ in entries)
    m_max = max(int(k.out_features) for *_, k, _ in entries)
    multi = [r for r in rows_list if r >= 2]
    if multi and tune_rows_wanted():
        # 2..8-row calls: pick the fastest exact launch configuration per (rows, shape) before the graphs
        # capture it (one-row calls keep theirs); public shapes and random data only
        shapes = sorted({(int(k.out_features), int(k._pw._w_dev.shape[1])) for *_, k, _ in entries})
        t_tune = time.perf_counter()
        try:
            with ex.lock:
                got = tune_rows(device, shapes, multi)
            rep.tuning[str(device)] = {"s": round(time.perf_counter() - t_tune, 1),
                                       "picks": {f"{b}x{m}x{nw}": {"chosen": e.get("chosen"),
                                                                   "baseline": e.get("baseline"), "ms": e.get("ms"),
                                                                   "failed": e.get("failed"), "error": e.get("error")}
                                                 for (b, m, nw), e in got.items()}}
        except Exception as exc:  # the untuned configurations serve: same bits
            rep.tuning[str(device)] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            log.warning("few-row GEMV tuning failed on %s (%s); untuned launch configurations", device, exc)
    with torch.cuda.device(device):
        stream = trip_stream(device)  # PGW_SERVICE_TRIP_STREAM_PRIORITY=high: above maskgen's streams
        pool = torch.cuda.graph_pool_handle()
        h_in = torch.zeros(rmax * n_max, dtype=torch.int32, pin_memory=True)
        h_out = torch.zeros(rmax * m_max, dtype=torch.int32, pin_memory=True)
        d_in = torch.zeros(rmax * n_max, dtype=torch.int32, device=device)
        d_out = torch.zeros(rmax * m_max, dtype=torch.int32, device=device)
        mgr._graphs.extend([h_in, h_out, d_in, d_out, stream])
        rng = np.random.default_rng(0x1A9E)
        for slot, li, ri, kern, ring in entries:
            n, m = int(kern.in_features), int(kern.out_features)
            w = kern._pw._w_dev
            for rows in rows_list:
                xin, hin = d_in[: rows * n].view(rows, n), h_in[: rows * n].view(rows, n)
                yout, hout = d_out[: rows * m].view(rows, m), h_out[: rows * m].view(rows, m)

                def body(xin: torch.Tensor = xin, hin: torch.Tensor = hin, yout: torch.Tensor = yout,
                         hout: torch.Tensor = hout, w: torch.Tensor = w, n: int = n, m: int = m) -> None:
                    xin.copy_(hin, non_blocking=True)
                    ring_gemv(xin, w, 32, n=n, m=m, out=yout)
                    hout.copy_(yout, non_blocking=True)

                with _capture_locks(mgr, ex, device):
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        body()  # warm-up: compiles the kernel outside the capture
                    stream.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream, capture_error_mode="thread_local"):
                        body()
                    exec_ptr = _as_ptr(g.raw_cuda_graph_exec())
                # the graph reads ``w`` by address: keep the weight tensor alive with the graph, so an
                # unload or hot reload cannot free it under a registered graph
                mgr._graphs.extend([g, w])
                mgr.svc.register_graph(slot, li, ri, rows, int(device.index or 0), exec_ptr, int(stream.cuda_stream),
                                       int(h_in.data_ptr()), rows * n * 4, int(h_out.data_ptr()), rows * m * 4)
                rep.captured += 1
                # equality self-check through the serving path: random, all-ones and zero inputs
                for case in range(3):
                    if case == 0:
                        x = torch.from_numpy(rng.integers(0, 1 << 32, size=(rows, n), dtype=np.int64))
                    else:
                        x = torch.full((rows, n), 0 if case == 2 else (1 << 32) - 1, dtype=torch.int64)
                    replay = bytes(mgr.svc.run_graph(slot, li, ri, rows, pack_ring(x, ring)))
                    ref = ex.run(x, 32, w, kern._pw._rowsum(), m, graphs=None)
                    want = pack_ring(ref, ring)
                    if inject_mismatch:
                        want = bytes([want[0] ^ 1]) + want[1:]
                    if replay != want:
                        rep.disabled = (f"graph replay differs from the digit-GEMM path ({kern.linear}, rows={rows}, "
                                        f"case {case})")
                        return
                rep.checked += 1
        capture_prefetch(mgr, device, [(slot, li, [kern._pw._w_dev]) for slot, li, _ri, kern, _ring in entries],
                         lambda: _capture_locks(mgr, ex, device), rep, pool=pool)


def capture_prefetch(mgr: LaneManager, device: torch.device, items: list[tuple[int, int, list[torch.Tensor]]],
                     locks: Any, rep: GraphReport, *, pool: Any = None) -> None:  # pragma: no cover - GPU only
    """``PGW_SERVICE_LANE_PREFETCH``: one prefetch graph per ``(slot, linear)`` of ``items`` on a stream of its
    own: the fused GEMV of each of the linear's int8 weights (in the order the trip reads them, the megabyte
    budget spent front to back) on a zero input into a scratch output. It reads public weights and writes
    nothing a trip reads. ``locks()`` is the context manager a capture holds. Errors leave prefetch off
    (trips are not affected)."""
    cap_mb = _prefetch_mb()
    if not cap_mb or not hasattr(mgr.svc, "register_prefetch") or not items:
        return
    if _flag("PGW_SERVICE_LANE_PREFETCH_THREAD") and hasattr(mgr.svc, "set_prefetch_threaded"):
        # default: the connection's own thread launches the prefetch after it wrote the reply; 1: a helper thread
        mgr.svc.set_prefetch_threaded(True)
    from pgw.core.triton_gemv import ring_gemv, self_check

    try:
        if not self_check(device):
            return
        with torch.cuda.device(device):
            pool = pool if pool is not None else torch.cuda.graph_pool_handle()
            pstream = torch.cuda.Stream(device)  # type: ignore[no-untyped-call]
            ws = [w for *_, wl in items for w in wl]
            z = torch.zeros((1, max(int(w.shape[1]) for w in ws)), dtype=torch.int32, device=device)
            scratch = torch.zeros((1, max(int(w.shape[0]) for w in ws)), dtype=torch.int32, device=device)
            mgr._graphs.extend([pstream, z, scratch])
            done: set[tuple[int, int]] = set()
            for slot, li, wl in items:
                if (slot, li) in done:
                    continue
                done.add((slot, li))
                parts: list[tuple[torch.Tensor, int]] = []
                left = cap_mb * 1_000_000
                for w in wl:
                    mp = prefetch_rows(int(w.shape[0]), int(w.shape[1]), left // 1_000_000)
                    if mp <= 0:
                        break
                    parts.append((w, mp))
                    left -= mp * int(w.shape[1])

                def pre(parts: list[tuple[torch.Tensor, int]] = parts) -> None:
                    for w, mp in parts:
                        ring_gemv(z[:, : int(w.shape[1])], w, 32, m=mp, out=scratch[:, :mp])

                with locks():
                    pstream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(pstream):
                        pre()
                    pstream.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=pstream, capture_error_mode="thread_local"):
                        pre()
                mgr._graphs.extend([g, *wl])
                mgr.svc.register_prefetch(slot, li, int(device.index or 0), _as_ptr(g.raw_cuda_graph_exec()),
                                          int(pstream.cuda_stream))
                rep.prefetch += 1
    except Exception as exc:
        log.warning("lane weight prefetch off on %s (%s: %s)", device, type(exc).__name__, str(exc)[:200])


def _capture_sharded(mgr: LaneManager, entries: list[tuple[int, int, int, Any, RingParams]], rows_list: list[int],
                     rep: GraphReport, inject_mismatch: bool) -> None:  # pragma: no cover - GPU only
    """Tensor-parallel lane graphs: per (linear, ring, rows) one graph per shard on its own device and stream,
    all reading the same pinned input (broadcast) and each writing its own pinned output slice; registered as
    one lane graph whose shards the native lane launches together and gathers in order. Self-checked through
    the native serving path against the kernel path (byte-identical to one GPU)."""
    from pgw.core.triton_gemv import max_rows, ring_gemv
    from pgw.service.gpu_exec import device_executor, trip_stream

    groups = {tuple(str(d) for d in k.devices) for *_, k, _ in entries}
    for devs in groups:
        mine = [e for e in entries if tuple(str(d) for d in e[3].devices) == devs]
        dlist = [torch.device(d) for d in devs]
        rl = [r for r in rows_list if all(r <= max_rows(d) for d in dlist)]
        if not rl:
            rep.skipped["device_rows"] = rep.skipped.get("device_rows", 0) + len(mine)
            continue
        rmax = max(rl)
        n_max = max(int(k.in_features) for *_, k, _ in mine)
        h_in = torch.zeros(rmax * n_max, dtype=torch.int32, pin_memory=True)
        mgr._graphs.append(h_in)
        per: list[dict[str, Any]] = []
        for j, d in enumerate(dlist):
            m_max = max(int(k.shards[j].out_features) for *_, k, _ in mine)
            with torch.cuda.device(d):
                st = {"dev": d, "stream": trip_stream(d), "pool": torch.cuda.graph_pool_handle(),
                      "h_out": torch.zeros(rmax * m_max, dtype=torch.int32, pin_memory=True),
                      "d_in": torch.zeros(rmax * n_max, dtype=torch.int32, device=d),
                      "d_out": torch.zeros(rmax * m_max, dtype=torch.int32, device=d), "ex": device_executor(d)}
            mgr._graphs.extend([st["h_out"], st["d_in"], st["d_out"], st["stream"]])
            per.append(st)
        rng = np.random.default_rng(0x7A11)
        for slot, li, ri, kern, ring in mine:
            n, m = int(kern.in_features), int(kern.out_features)
            for rows in rl:
                hin = h_in[: rows * n].view(rows, n)
                shards: list[tuple[int, int, int, int, int, int]] = []
                for sk, (m0, m1), st in zip(kern.shards, kern.bounds, per, strict=True):
                    mj = m1 - m0
                    w = sk._pw._w_dev
                    xin = st["d_in"][: rows * n].view(rows, n)
                    yout = st["d_out"][: rows * mj].view(rows, mj)
                    hout = st["h_out"][: rows * mj].view(rows, mj)

                    def body(xin: torch.Tensor = xin, hin: torch.Tensor = hin, yout: torch.Tensor = yout,
                             hout: torch.Tensor = hout, w: torch.Tensor = w, n: int = n, mj: int = mj) -> None:
                        xin.copy_(hin, non_blocking=True)
                        ring_gemv(xin, w, 32, n=n, m=mj, out=yout)
                        hout.copy_(yout, non_blocking=True)

                    d, stream = st["dev"], st["stream"]
                    with torch.cuda.device(d), _capture_locks(mgr, st["ex"], d):
                        stream.wait_stream(torch.cuda.current_stream(d))
                        with torch.cuda.stream(stream):
                            body()
                        stream.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g, pool=st["pool"], stream=stream, capture_error_mode="thread_local"):
                            body()
                        exec_ptr = _as_ptr(g.raw_cuda_graph_exec())
                    mgr._graphs.extend([g, w])
                    shards.append((int(d.index or 0), exec_ptr, int(stream.cuda_stream), int(hout.data_ptr()),
                                   mj * 4, m0 * 4))
                mgr.svc.register_graph(slot, li, ri, rows, shards[0][0], 0, 0, int(h_in.data_ptr()), rows * n * 4,
                                       0, rows * m * 4, shards)
                rep.captured += 1
                for case in range(3):
                    if case == 0:
                        x = torch.from_numpy(rng.integers(0, 1 << 32, size=(rows, n), dtype=np.int64))
                    else:
                        x = torch.full((rows, n), 0 if case == 2 else (1 << 32) - 1, dtype=torch.int64)
                    got = bytes(mgr.svc.run_graph(slot, li, ri, rows, pack_ring(x, ring)))
                    want = pack_ring(kern.run_compact(x, ring), ring)
                    if inject_mismatch:
                        want = bytes([want[0] ^ 1]) + want[1:]
                    if got != want:
                        rep.disabled = (f"tensor-parallel graph replay differs from the kernel path ({kern.linear}, "
                                        f"rows={rows}, case {case})")
                        return
                rep.checked += 1


# ---- POST /pgw/v1/lane/open ------------------------------------------------------------------
def add_lane_routes(app: Any, state: Any) -> None:
    """Mount ``POST /pgw/v1/lane/open`` (JSON ``{"fingerprint": ...}`` -> ticket and tables).

    Authentication and admission prechecks are the compute path's (``PGW-Protocol`` header, bearer
    token / client certificate). Without a running lane it answers ``unavailable`` (503).
    """
    import json

    from starlette.requests import Request
    from starlette.responses import Response

    from pgw.wire.messages import PROTOCOL_HEADER
    from pgw.wire.server import (
        _client_cert_subject,
        _maybe_await,
        check_protocol_header,
        error_headers,
        error_response_bytes,
    )

    handler = state.handler

    async def lane_open(request: Request) -> Response:
        try:
            check_protocol_header(request.headers.get(PROTOCOL_HEADER))
            identity = await _maybe_await(handler.authenticate(request.headers.get("authorization"),
                                                               _client_cert_subject(request.scope)))
            handler.precheck()
            from pgw.core.http_body import read_limited

            raw = await read_limited(request, 4096, what="lane/open body")
            try:
                req = json.loads(raw or b"{}")
            except ValueError as exc:
                raise ProtocolError("lane/open body must be JSON") from exc
            fp = req.get("fingerprint") if isinstance(req, dict) else None
            if not isinstance(fp, str):
                raise ProtocolError("lane/open needs a model fingerprint")
            mgr: LaneManager | None = getattr(state, "lane", None)
            if mgr is None:
                raise ServiceUnavailableError("the trip lane is not enabled on this service",
                                              details={"reason": "lane = off"})
            from pgw.service.tls_peer import peer_cert_der

            subject = _client_cert_subject(request.scope)
            out = mgr.open_ticket(identity, fp, client_cert_der=peer_cert_der(request.scope),
                                  client_cert_seen=subject is not None)
            return Response(content=json.dumps(out), media_type="application/json",
                            headers={"Cache-Control": "no-store"})
        except Exception as exc:
            if not isinstance(exc, PGWError):
                log.error("lane/open internal error", exc_info=exc)
            status, body = error_response_bytes(exc, None, json_body=True)
            return Response(content=body, status_code=status, media_type="application/json",
                            headers=error_headers(exc))

    app.add_route(LANE_OPEN_PATH, lane_open, methods=["POST"], include_in_schema=False)

    async def link_probe(request: Request) -> Response:
        """``POST /pgw/v1/link/probe``: the client library's link measurement for ``schedule = "auto"`` (RTT and
        bandwidth). Authenticated like a compute call; the body (at most 1 MiB, any bytes, discarded) measures the
        upload, ``PGW-Probe-Reply-Bytes`` (at most 1 MiB) zero bytes come back to measure the download. No content,
        no state."""
        try:
            check_protocol_header(request.headers.get(PROTOCOL_HEADER))
            await _maybe_await(handler.authenticate(request.headers.get("authorization"),
                                                    _client_cert_subject(request.scope)))
            from pgw.core.http_body import read_limited

            await read_limited(request, PROBE_MAX_BYTES, what="link/probe body")
            try:
                n = int(request.headers.get("pgw-probe-reply-bytes", "0") or 0)
            except ValueError as exc:
                raise ProtocolError("PGW-Probe-Reply-Bytes must be an integer") from exc
            if not 0 <= n <= PROBE_MAX_BYTES:
                raise ProtocolError(f"PGW-Probe-Reply-Bytes must be in [0, {PROBE_MAX_BYTES}]")
            return Response(content=bytes(n), media_type="application/octet-stream",
                            headers={"Cache-Control": "no-store"})
        except Exception as exc:
            if not isinstance(exc, PGWError):
                log.error("link/probe internal error", exc_info=exc)
            status, body = error_response_bytes(exc, None, json_body=True)
            return Response(content=body, status_code=status, media_type="application/json",
                            headers=error_headers(exc))

    app.add_route(LINK_PROBE_PATH, link_probe, methods=["POST"], include_in_schema=False)


#: The link measurement route (``schedule = "auto"`` of the client library) and its byte cap each way.
LINK_PROBE_PATH = "/pgw/v1/link/probe"
PROBE_MAX_BYTES = 1 << 20

