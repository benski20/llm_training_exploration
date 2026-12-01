"""Client side of the row split: several providers, each holding a slice of the output rows of every weight,
used as one (``docs/sdk/row-split.md``; provider side :mod:`pgw.service.row_shard`).

Provider ``i`` of ``n`` loads rows ``shard_bounds(m, n)[i]`` of every ``(m, n_in)`` int8 weight and answers a
product with ``W8[rows_i] (x + r) mod 2^K``: columns ``m0_i..m1_i`` of the ``y_hat`` one provider would return.
:class:`RowSplitClient` sends **the same request** (the same id, linear, rows, ring and packed ``x_hat``) to every
provider at the same time and puts the replies together in row order. What it returns is byte for byte the reply
of one provider holding the whole weight, so everything after it is unchanged: unmasking with ``W r``, the
integrity check over the whole result (a wrong value from any provider fails it before the result is used), the
non-linear steps. Masks, the mask factory and the check vectors do not know the split exists.

Privacy: every provider receives exactly what the single provider receives, the masked input ``x + r``, under
the same single-use masks. The providers see identical bytes, so together they hold nothing one of them does not
hold alone. Credentials are per provider: each provider's bearer token, client certificate and lane tickets are
sent to that provider only (every sub-client keeps its own), and a ticket is bound to the connection it opens.

Channels:

* the trip lane: one native connection per provider, grouped into one ``pgw_fast.TripChannel``
  (``TripChannel.row_group``, ``rust/pgw-fast/src/rowgroup.rs``): a trip is sent on all of them and the replies
  are read at the same time, with no Python per trip; the native per-trip path and the native decode driver use
  the group as they use one connection;
* everything else (prompts, calls the lane does not take, the fallback after a lane failure): the same request to
  every provider's regular channel at the same time, merged here.

The failure of any provider fails the call, as the failure of the single provider does; no partial reply is
ever returned.

Layout: each provider announces its shard in its model list (``row_shard = (i, n)`` and the slices' sizes).
:meth:`RowSplitClient.connect` orders the providers by it and checks that they form exactly one split (every
``i`` of the same ``n`` once, the same linears, each slice of the size :func:`pgw.core.rowsplit.shard_bounds`
gives for the summed row count). Each sub-client then names its shard on every request (``PGW-Row-Shard``); a
provider restarted with another layout refuses them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from pgw.core.errors import ConfigError, ProtocolError
from pgw.core.ring import RingParams
from pgw.core.rowsplit import MAX_SHARDS, format_row_shard, shard_bounds
from pgw.wire.messages import (
    ComputeRequest,
    ComputeResponse,
    ComputeResult,
    LaneTicket,
    LinearInfo,
    ModelInfo,
    ModelsResponse,
    ServerTiming,
)

__all__ = ["RowSplitClient", "merge_rows"]

log = logging.getLogger(__name__)


def _innermost(client: Any) -> Any:
    """The :class:`~pgw.wire.client.ComputeClient` under the wrappers (each keeps the next as ``_client``)."""
    seen = 0
    while "_client" in getattr(client, "__dict__", {}) and seen < 8:
        client = client.__dict__["_client"]
        seen += 1
    return client


def merge_rows(parts: Sequence[bytes | bytearray | memoryview], rows: int, m: int, nb: int,
               bounds: Sequence[tuple[int, int]]) -> bytes:
    """The whole ``(rows, m)`` ``y_hat`` (``nb`` bytes per element) from the shards' slices, in shard order.

    Raises:
        ProtocolError: a slice of the wrong size.
    """
    out = np.empty((rows, m * nb), dtype=np.uint8)
    for j, ((m0, m1), part) in enumerate(zip(bounds, parts, strict=True)):
        if len(part) != rows * (m1 - m0) * nb:
            raise ProtocolError(f"row split: provider {j} returned {len(part)} bytes for a slice of "
                                f"{rows * (m1 - m0) * nb}")
        out[:, m0 * nb:m1 * nb] = np.frombuffer(part, dtype=np.uint8).reshape(rows, (m1 - m0) * nb)
    return out.tobytes()


class RowSplitClient:
    """The clients of the providers of one row split, as one client (see the module docstring).

    ``clients``: one per provider, in any order: :class:`~pgw.wire.client.ComputeClient` objects or wrappers of
    them (:class:`~pgw.wire.sync_stream.SyncStreamClient`, :class:`~pgw.wire.service_lane.ServiceLaneOpener`;
    with openers the lane is used, see :meth:`channel`). Attributes not defined here are the first provider's
    (``config``, ``stats``, ...).
    """

    def __init__(self, clients: Sequence[Any], *, lane_config: Any = None):
        if not 2 <= len(clients) <= MAX_SHARDS:
            raise ConfigError(f"a row split has 2 to {MAX_SHARDS} providers, got {len(clients)}")
        self._clients: list[Any] = list(clients)
        self._lane_config = lane_config
        self._model: ModelInfo | None = None
        #: ``{linear: (m, [(m0, m1), ...])}`` of the connected model
        self._layout: dict[str, tuple[int, list[tuple[int, int]]]] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        #: tickets of providers 1.. that came with a combined ticket, by the digest of provider 0's secret
        self._pending: dict[bytes, list[LaneTicket]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_clients"][0], name)

    # ---------------------------------------------------------------- connect and layout
    @property
    def providers(self) -> int:
        """Providers of the split."""
        return len(self._clients)

    @property
    def model(self) -> ModelInfo | None:
        """The connected model with its **whole** linear sizes (``None`` before :meth:`connect`)."""
        return self._model

    def _adopt(self, infos: Sequence[ModelInfo | None]) -> ModelInfo:
        n = len(self._clients)
        if any(i is None for i in infos):
            raise ConfigError("row split: connect() needs the model's fingerprint (a provider serves several models)")
        got = [(int(i.row_shard[0]), int(i.row_shard[1])) for i in infos if i is not None]
        if sorted(got) != [(j, n) for j in range(n)]:
            raise ConfigError(
                f"row split layout mismatch: {n} providers were given and they announce the shards "
                f"{', '.join(format_row_shard(g) for g in got)}; expected each of "
                f"{', '.join(format_row_shard((j, n)) for j in range(n))} once "
                f"(start provider j with PGW_SERVICE_ROW_SHARD=j/{n})", details={"announced": [list(g) for g in got]})
        order = sorted(range(n), key=lambda k: got[k][0])
        self._clients = [self._clients[k] for k in order]
        ms = [infos[k] for k in order]
        first = ms[0]
        assert first is not None
        ids = [li.id for li in first.linears]
        layout: dict[str, tuple[int, list[tuple[int, int]]]] = {}
        linears: list[LinearInfo] = []
        dims = [m.linear_dims() for m in ms if m is not None]
        for mi in ms:
            assert mi is not None
            if [li.id for li in mi.linears] != ids or mi.fingerprint != first.fingerprint:
                raise ConfigError("row split: the providers do not serve the same model")
        for lid in ids:
            n_in = dims[0][lid][1]
            if any(d[lid][1] != n_in for d in dims):
                raise ConfigError(f"row split: the providers disagree on the input size of {lid}")
            m = sum(d[lid][0] for d in dims)
            bounds = shard_bounds(m, n)
            if [b - a for a, b in bounds] != [d[lid][0] for d in dims]:
                raise ConfigError(f"row split: the providers' slices of {lid} are not the split of {m} rows over "
                                  f"{n}", details={"linear": lid, "slices": [d[lid][0] for d in dims]})
            layout[lid] = (m, bounds)
            linears.append(LinearInfo(lid, m, n_in))
        rings = tuple(r for r in first.rings if all(mi is not None and r in mi.rings for mi in ms))
        self._layout = layout
        self._model = dataclasses.replace(
            first, linears=tuple(linears), rings=rings, row_shard=(0, 1),
            max_rows_per_item=min(int(mi.max_rows_per_item) for mi in ms if mi is not None),
            max_request_bytes=min(int(mi.max_request_bytes) for mi in ms if mi is not None))
        for j, c in enumerate(self._clients):  # from now on every request names the shard it expects
            _innermost(c).row_shard = format_row_shard((j, n))
        log.info("row split: %d providers, one slice of the output rows of every weight each", n)
        return self._model

    def _models_response(self, responses: Sequence[ModelsResponse]) -> ModelsResponse:
        model = self._adopt([c.model for c in self._clients])
        base = responses[0]
        return dataclasses.replace(
            base, models=tuple(model if m.fingerprint == model.fingerprint else m for m in base.models))

    async def connect(self, expected_fingerprint: str | None = None, ring: str | None = None) -> ModelsResponse:
        """Connect every provider, check that they form one row split and adopt its layout.

        Raises:
            ConfigError: the providers do not form one split of the same model.
            PGWError: any provider's own ``connect`` error.
        """
        for c in self._clients:  # the model list is public to any client; the shard is named afterwards
            _innermost(c).row_shard = None
        res = await asyncio.gather(*(c.connect(expected_fingerprint, ring) for c in self._clients))
        return self._models_response(res)

    def connect_sync(self, expected_fingerprint: str | None = None, ring: str | None = None) -> ModelsResponse:
        """Blocking :meth:`connect`."""
        for c in self._clients:
            _innermost(c).row_shard = None
        res = self._each(lambda c: c.connect_sync(expected_fingerprint, ring))
        return self._models_response(res)

    # ---------------------------------------------------------------- the regular channel
    def _each(self, fn: Any) -> list[Any]:
        """``fn(client)`` for every provider at the same time (this thread runs the first); all finish before
        the first failure, in shard order, is raised."""
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=4 * (len(self._clients) - 1),
                                                thread_name_prefix="pgw-row-split")
            pool = self._pool
        futs = [pool.submit(fn, c) for c in self._clients[1:]]
        out: list[Any] = []
        err: BaseException | None = None
        try:
            out.append(fn(self._clients[0]))
        except BaseException as exc:
            err = exc
        for f in futs:
            try:
                out.append(f.result())
            except BaseException as exc:
                err = err or exc
        if err is not None:
            raise err
        return out

    def _merge(self, request: ComputeRequest, responses: Sequence[ComputeResponse]) -> ComputeResponse:
        model = self._model
        if model is None or request.fingerprint != model.fingerprint:
            raise ProtocolError("row split: compute for a model this client is not connected to")
        nb = int(RingParams.from_name(request.ring).bytes_per_element)
        items = []
        for k, it in enumerate(request.items):
            lay = self._layout.get(it.linear)
            if lay is None:
                raise ProtocolError(f"unknown linear {it.linear!r}", details={"linear": it.linear})
            m, bounds = lay
            parts = []
            for j, r in enumerate(responses):
                if r.request_id != request.request_id or len(r.items) != len(request.items) or (
                        r.items[k].linear != it.linear or int(r.items[k].rows) != int(it.rows)):
                    raise ProtocolError(f"row split: provider {j} answered another request")
                parts.append(r.items[k].y_hat)
            items.append(ComputeResult(it.linear, int(it.rows), merge_rows(parts, int(it.rows), m, nb, bounds)))
        timing = ServerTiming(queue_ms=max(float(r.timing.queue_ms) for r in responses),
                              compute_ms=max(float(r.timing.compute_ms) for r in responses),
                              batch_rows=max(int(r.timing.batch_rows) for r in responses))
        return ComputeResponse(request.request_id, tuple(items), timing)

    async def compute(self, request: ComputeRequest) -> ComputeResponse:
        """The same request to every provider at the same time; the replies in row order. Any provider's
        failure is the call's (after all have finished; nothing partial is returned)."""
        res = await asyncio.gather(*(c.compute(request) for c in self._clients), return_exceptions=True)
        for r in res:
            if isinstance(r, BaseException):
                raise r
        return self._merge(request, [r for r in res if isinstance(r, ComputeResponse)])

    def compute_sync(self, request: ComputeRequest) -> ComputeResponse:
        """Blocking :meth:`compute`."""
        return self._merge(request, self._each(lambda c: c.compute_sync(request)))

    def retire_channels(self) -> None:
        for c in self._clients:
            fn = getattr(c, "retire_channels", None)
            if fn is not None:
                fn()

    # ---------------------------------------------------------------- the trip lane
    def _combine(self, tickets: Sequence[LaneTicket]) -> LaneTicket:
        t0 = tickets[0]
        ids = [li.id for li in t0.linears]
        for t in tickets[1:]:
            if [li.id for li in t.linears] != ids or t.rings != t0.rings or t.transport != t0.transport:
                raise ProtocolError("row split: the providers' lane tickets name different tables")
        try:
            linears = tuple(LinearInfo(li.id, self._layout[li.id][0], li.in_features) for li in t0.linears)
        except KeyError as exc:
            raise ProtocolError("row split: a lane ticket names a linear the model does not have") from exc
        for j, t in enumerate(tickets):
            for li in t.linears:
                m0, m1 = self._layout[li.id][1][j]
                if li.out_features != m1 - m0:
                    raise ProtocolError("row split: a lane ticket's slice sizes are not the split's")
        with self._lock:
            if len(self._pending) > 64:
                self._pending.clear()
            self._pending[hashlib.sha256(bytes(t0.ticket)).digest()] = list(tickets[1:])
        return dataclasses.replace(
            t0, linears=linears, max_rows=min(int(t.max_rows) for t in tickets),
            ttl_ms=min(int(t.ttl_ms) for t in tickets),
            max_connections=min(int(t.max_connections) for t in tickets),
            max_items=min(int(t.max_items) for t in tickets),
            max_multi_rows=min(int(t.max_multi_rows) for t in tickets))

    async def lane_open(self, fingerprint: str, ring: str, **kw: Any) -> LaneTicket:
        """A ticket from every provider (each asked over its own authenticated channel), as one ticket with the
        whole linear sizes; :meth:`channel` connects them."""
        if self._model is None:
            raise ProtocolError("row split: lane_open before connect()")
        return self._combine(await asyncio.gather(*(c.lane_open(fingerprint, ring, **kw) for c in self._clients)))

    def lane_open_sync(self, fingerprint: str, ring: str, **kw: Any) -> LaneTicket:
        """Blocking :meth:`lane_open`."""
        if self._model is None:
            raise ProtocolError("row split: lane_open before connect()")
        return self._combine(self._each(lambda c: c.lane_open_sync(fingerprint, ring, **kw)))

    def channel(self, ticket: LaneTicket, secret: bytearray) -> Any:
        """``LaneComputeClient`` channel factory: one native lane connection per provider (each opened by that
        provider's own opener with that provider's own ticket), grouped into one ``pgw_fast.TripChannel`` whose
        trips go to all of them at the same time.

        Raises:
            ProtocolError: no native channel with row groups (the lane is then not used: every call takes the
                regular channel of every provider), or a provider's ticket names another socket kind.
            OSError, LaneRefusedError: a connection could not be opened (those already open are closed).
        """
        from pgw.wire.lane import _uds_allowed, native_channel_class

        native = native_channel_class()
        if native is None or not hasattr(native, "row_group"):
            raise ProtocolError("the row split's lane needs the native pgw_fast.TripChannel with row groups "
                                "(rebuild pgw_fast)")
        with self._lock:
            rest = self._pending.pop(hashlib.sha256(bytes(secret)).digest(), None)
        ring = ticket.rings[0] if ticket.rings else ""
        chans: list[Any] = []
        try:
            chans.append(self._clients[0].channel(ticket, secret))
            for j, c in enumerate(self._clients[1:], start=1):
                t = rest[j - 1] if rest is not None else c.lane_open_sync(
                    ticket.fingerprint, ring, transports=(ticket.transport,))
                if t.transport != ticket.transport:
                    raise ProtocolError("row split: a provider's lane ticket names another transport")
                if t.transport == "uds" and not _uds_allowed(
                        t.path or "", getattr(getattr(c, "config", None), "base_url", None),
                        getattr(self._lane_config, "uds_dir", None)):
                    raise ProtocolError("UDS lane ticket from a remote service or outside lane uds_dir")
                chans.append(c.channel(t, bytearray(t.ticket)))
            if not all(isinstance(ch, native) for ch in chans):
                raise ProtocolError("the row split's lane needs native lane connections")
            return native.row_group(chans, [int(li.out_features) for li in ticket.linears],
                                    [int(RingParams.from_name(r).bytes_per_element) for r in ticket.rings])
        except BaseException:
            for ch in chans:
                try:
                    ch.close()
                except Exception:  # noqa: S110 - best effort
                    pass
            raise

    # ---------------------------------------------------------------- close
    def close(self) -> None:
        for c in self._clients:
            try:
                c.close()
            except Exception:
                log.debug("row split: closing a provider's client failed", exc_info=True)
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)

    async def aclose(self) -> None:
        await asyncio.gather(*(c.aclose() for c in self._clients), return_exceptions=True)
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)
