"""``POST /c/ndm/<op>``: the no-download masks experiment on the browser channel. UNREVIEWED DESIGN.

Off unless ``PGW_BROWSER_NDM=1`` (and the browser channel itself is on). Design:
``docs/research/no-download-masks.md``; interface: ``experiments/browser-client/NDM.md``; operations:
``docs/operations/browser-client.md`` (section "No-download masks").

A page that holds no weights gets, for its secret one-time masks ``r``, the products ``W8 r mod 2^32`` from this
route under encryption (:mod:`pgw.service.ndm_provider`), and the rows of the embedding table by a masked
product. This module is transport, authentication and budget; it reads headers and lengths, never a payload's
meaning, and logs neither.

``Authorization: Bearer <session token>`` (the token of ``/c/signup``). Every body is
``u32 LE n | n bytes of JSON | payload``; answers are JSON (``key``, ``drop``, errors) or the same framing.

==========  ==========================  ===========================================  =========================
op          header                      payload                                      answer
==========  ==========================  ===========================================  =========================
``key``     ``{fp, slots}``             the group's reply key (``rank * 110592`` B)  JSON ``{"key", "ttl_s"}``
``masks``   ``{fp, key, matrix,         bodies, ``n_pad * slots`` values of 7 bytes  ``{"ms": {...}}`` and
            slots}``                                                                 ``m_pad * slots`` values
                                                                                     of 36 bits
``masks``   ``{..., short: k}``         ``n_pad * k`` values of 3 bytes, then        the same
                                        ``n_pad * (slots - k)`` values of 7 bytes
``apply``   ``{fp, matrix, rows}``      ``rows * n_pad`` uint32                      ``{}`` and ``rows * m_pad``
                                                                                     uint32 (``embed`` only)
``drop``    ``{key}``                   none                                         JSON ``{}``
==========  ==========================  ===========================================  =========================

Budget: the counters of the stream (:meth:`pgw.service.browser_channel.BrowserChannel.charge`): rows per account
per day and per minute, per address and in all. A mask request costs ``row_cost`` budget rows per slot for a
whole decoder, in proportion to the matrix's output rows, the slots counted as at least half a group (the key
switch costs the same for any number of slots); ``apply`` costs its share of one decoder pass per row.

Several visitors (torch provider only, :mod:`pgw.service.ndm_torch`): mask requests of different sessions for
the same matrix are answered with one pass over that matrix's key-switch operand (``masks_batch``), which is
most of the work when the operand is not held. A page asks for its matrices one after the other, in the
manifest's order, so two visitors are usually at different matrices; the route therefore holds a request for at
most ``batch_wait_ms`` while another session that recently asked for an *earlier* matrix of the same model can
still arrive at this one, and answers it at once when nobody can. One request per session in a pass, at most
``batch_max`` requests, oldest first. Every request is validated and charged before it waits, exactly as
alone; a reply is the same bytes as alone.

State: reply keys, per session, at most :data:`MAX_KEYS_PER_SESSION` and for at most ``key_ttl_s``; in memory
only. A reply key is public-key material of the visitor's group (it encrypts the group's upload secret under
its reply secret); it is never written anywhere.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import struct
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pgw.core.errors import ConfigError
from pgw.service.ndm_provider import (
    SLOTS,
    NdmProvider,
    PackMatrices,
    expand_short_bodies,
    load_lib,
    make_provider,
    short_bodies_len,
)

__all__ = ["MAX_KEYS_PER_SESSION", "NdmRoute", "NdmSettings", "ndm_route_from_env"]

log = logging.getLogger(__name__)

MAX_KEYS_PER_SESSION = 2
_TRUE = frozenset({"1", "true", "yes", "on"})
_MAX_HEADER = 4096
_OPS = frozenset({"key", "masks", "apply", "drop"})


@dataclass(frozen=True)
class NdmSettings:
    """``PGW_BROWSER_NDM*``."""

    #: ``PGW_NDM_LIB``: ``libpgw_ndm.so`` (``rust/pgw-ndm``)
    lib: str = ""
    #: ``PGW_BROWSER_NDM_SLOTS``: slots per group; the hints in the manifest are built for one value
    slots: int = SLOTS
    #: ``PGW_BROWSER_NDM_THREADS``: threads of one request (0: all cores but one)
    threads: int = 0
    #: ``PGW_BROWSER_NDM_CACHE_MB``: memory for key-switch operands (64 KB per output row)
    cache_mb: int = 1024
    #: ``PGW_BROWSER_NDM_ROW_COST``: budget rows per mask slot through a whole decoder
    row_cost: float = 4.0
    #: ``PGW_BROWSER_NDM_KEY_TTL_S``
    key_ttl_s: float = 900.0
    #: ``PGW_BROWSER_NDM_MAX_KEYS``: reply keys held for all sessions (8.4 MB each at 64 slots)
    max_keys: int = 16
    #: ``PGW_BROWSER_NDM_DEVICE``: ``cpu`` (the Rust kernels, the default), ``cuda`` or ``cuda:<n>`` (the torch
    #: kernels of :mod:`pgw.service.ndm_torch`), ``torch-cpu`` (those on the CPU, for tests)
    device: str = "cpu"
    #: ``PGW_BROWSER_NDM_STRATEGY`` (torch devices): where key-switch operands live: ``recompute``, ``disk``, ``mix``
    strategy: str = "recompute"
    #: ``PGW_BROWSER_NDM_VRAM_MB`` (``mix``): device memory for pinned operands
    vram_mb: int = 0
    #: ``PGW_BROWSER_NDM_STORE_DIR`` (``disk``, ``mix``): local directory for operands (64 KB per output row)
    store_dir: str = ""
    #: ``PGW_BROWSER_NDM_STORE_GB``: largest size of that directory per model (0: no limit)
    store_gb: float = 0.0
    #: ``PGW_BROWSER_NDM_BATCH_MAX`` (torch devices): mask requests of different sessions answered in one pass
    #: over a matrix's operand (1: never together)
    batch_max: int = 8
    #: ``PGW_BROWSER_NDM_BATCH_WAIT_MS``: longest a request is held for another session's request to join it
    batch_wait_ms: float = 500.0

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> NdmSettings:
        """Raises:
            ConfigError: a value that is not a number, or no library path.
        """
        d = cls()

        def num(name: str, default: float, lo: float) -> float:
            raw = (env.get(name) or "").strip()
            if not raw:
                return default
            try:
                v = float(raw)
            except ValueError:
                raise ConfigError(f"{name} must be a number, not {raw!r}") from None
            if not v >= lo:
                raise ConfigError(f"{name} must be at least {lo}")
            return v

        lib = (env.get("PGW_NDM_LIB") or "").strip()
        if not lib:
            raise ConfigError("PGW_BROWSER_NDM=1 needs PGW_NDM_LIB: the path of libpgw_ndm.so (build rust/pgw-ndm)")
        device = (env.get("PGW_BROWSER_NDM_DEVICE") or d.device).strip().lower()
        strategy = (env.get("PGW_BROWSER_NDM_STRATEGY") or d.strategy).strip().lower()
        store_dir = (env.get("PGW_BROWSER_NDM_STORE_DIR") or "").strip()
        if device not in ("cpu", "torch-cpu", "cuda") and not (device.startswith("cuda:") and device[5:].isdigit()):
            raise ConfigError(f"PGW_BROWSER_NDM_DEVICE must be cpu, cuda, cuda:<n> or torch-cpu, not {device!r}")
        if strategy not in ("recompute", "disk", "mix"):
            raise ConfigError(f"PGW_BROWSER_NDM_STRATEGY must be recompute, disk or mix, not {strategy!r}")
        if device == "cpu" and (strategy != "recompute" or store_dir):
            raise ConfigError("PGW_BROWSER_NDM_STRATEGY and PGW_BROWSER_NDM_STORE_DIR are for a torch device "
                              "(PGW_BROWSER_NDM_DEVICE=cuda); the CPU provider has PGW_BROWSER_NDM_CACHE_MB")
        if strategy == "disk" and not store_dir:
            raise ConfigError("PGW_BROWSER_NDM_STRATEGY=disk needs PGW_BROWSER_NDM_STORE_DIR")
        return cls(device=device, strategy=strategy, store_dir=store_dir,
                   vram_mb=int(num("PGW_BROWSER_NDM_VRAM_MB", d.vram_mb, 0)),
                   store_gb=num("PGW_BROWSER_NDM_STORE_GB", d.store_gb, 0.0), lib=lib,
                   batch_max=int(num("PGW_BROWSER_NDM_BATCH_MAX", d.batch_max, 1)),
                   batch_wait_ms=num("PGW_BROWSER_NDM_BATCH_WAIT_MS", d.batch_wait_ms, 0.0),
                   slots=int(num("PGW_BROWSER_NDM_SLOTS", d.slots, 16)),
                   threads=int(num("PGW_BROWSER_NDM_THREADS", d.threads, 0)),
                   cache_mb=int(num("PGW_BROWSER_NDM_CACHE_MB", d.cache_mb, 0)),
                   row_cost=num("PGW_BROWSER_NDM_ROW_COST", d.row_cost, 0.0),
                   key_ttl_s=num("PGW_BROWSER_NDM_KEY_TTL_S", d.key_ttl_s, 1.0),
                   max_keys=int(num("PGW_BROWSER_NDM_MAX_KEYS", d.max_keys, 1)))


@dataclass
class _Job:
    """One validated, charged mask request waiting for its pass."""

    sid: str
    key: Any
    payload: bytes
    slots: int
    since: float
    done: asyncio.Future[tuple[bytes, dict[str, float]]]


class _Refused(Exception):  # noqa: N818 - a refusal that becomes an HTTP answer, not a programming error
    def __init__(self, status: int, code: str, message: str, retry_after: float = 0.0):
        super().__init__(code)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after


class NdmRoute:
    """The route's state: providers per model, reply keys per session, one computation at a time.

    Args:
        channel: The :class:`pgw.service.browser_channel.BrowserChannel` this route belongs to.
        settings: The route's settings.
    """

    def __init__(self, channel: Any, settings: NdmSettings):
        self.ch = channel
        self.s = settings
        self.lib = load_lib(settings.lib)
        self._providers: dict[str, NdmProvider] = {}
        self._keys: OrderedDict[tuple[str, str], tuple[Any, float, str]] = OrderedDict()  # (sid, id) -> key, t, fp
        self._busy = asyncio.Lock()  # one mask computation at a time: it uses every core it is given
        # coalescing (torch provider): waiting requests per (model, matrix); what each session asked for last
        self._waiting: dict[tuple[str, str], list[_Job]] = {}
        self._last: dict[str, tuple[str, bool, int, float]] = {}  # sid -> (fp, transposed, matrix index, time)
        self._wake = asyncio.Event()
        self._pump: asyncio.Task[None] | None = None
        self.seconds: dict[str, float] = {}
        log.info("browser ndm route on (UNREVIEWED experiment): %d slots per group, operand cache %d MB, "
                 "%s budget rows per mask slot, device %s%s", settings.slots, settings.cache_mb, settings.row_cost,
                 settings.device, "" if settings.device == "cpu" else f" (operands: {settings.strategy})")

    # ---- pieces ------------------------------------------------------------------------------------------------
    def _provider(self, fp: str) -> NdmProvider:
        p = self._providers.get(fp)
        if p is None:
            m = next((x for x in self.ch._models() if str(x.fingerprint) == fp), None)
            if m is None or getattr(m, "pack_path", None) is None:
                raise _Refused(403, "permission_denied", "This channel does not serve this model.")
            p = self._providers[fp] = make_provider(
                self.lib, PackMatrices(m.pack_path), d=self.s.slots, threads=self.s.threads,
                cache_bytes=self.s.cache_mb << 20, device=self.s.device, strategy=self.s.strategy,
                vram_bytes=self.s.vram_mb << 20, store_dir=self.s.store_dir or None,
                store_bytes=int(self.s.store_gb * 2**30))
        return p

    async def _charge(self, account_id: str, addr: str, rows: float, kernel_rows: int) -> None:
        """Charge ``rows`` budget rows, by the stream's own counters and limits (``BrowserChannel.charge``)."""
        from pgw.service.browser_channel import _day, _to_midnight

        ch, s = self.ch, self.ch.s
        a = await ch._account(account_id)
        now, wall = ch._mono(), ch._clock()
        day = _day(wall)
        if a.day != day:
            a.day, a.used = day, 0.0
        if ch._addr_day != day:
            ch._addr_day, ch._addr_rows = day, {}
        if ch._total_day != day:
            ch._total_day, ch._total_rows = day, 0.0
        if a.used + rows > s.rows_per_day:
            raise _Refused(429, "budget_exhausted", "Today's allowance of this account is used up. It starts again "
                           "at midnight UTC.", _to_midnight(wall))
        if s.address_rows_per_day and ch._addr_rows.get(addr, 0.0) + rows > s.address_rows_per_day:
            raise _Refused(429, "budget_exhausted", "Today's allowance of this network address is used up. It "
                           "starts again at midnight UTC.", _to_midnight(wall))
        if s.total_rows_per_day and (ch._total_rows or 0.0) + rows > s.total_rows_per_day:
            raise _Refused(429, "busy", "Today's allowance of this public preview is used up for everyone. It "
                           "starts again at midnight UTC.", _to_midnight(wall))
        wait = a.bucket.take(rows, now)
        if wait > 0:
            raise _Refused(429, "rate_limited", "Too much in one minute for this account. Wait a moment.", wait)
        a.used += rows
        ch._addr_rows[addr] = ch._addr_rows.get(addr, 0.0) + rows
        ch._total_rows = (ch._total_rows or 0.0) + rows
        ch._count(account_id, rows=rows, kernel_rows=kernel_rows, trips=1)

    # ---- several sessions against one pass over an operand -------------------------------------------------------
    def _order(self, prov: NdmProvider, mid: str) -> tuple[bool, int]:
        """``(transposed, position)`` of a matrix in the order a page asks for its matrices."""
        index = getattr(prov, "_ndm_order", None)
        if index is None:
            index = {k: i for i, k in enumerate([*prov.mats.decoder_ids, prov.mats.head_id, "embed"])}
            prov._ndm_order = index  # type: ignore[attr-defined]
        t = mid.startswith("t/")
        return t, index.get(mid[2:] if t else mid, 0)

    def _may_join(self, fp: str, mid: str, prov: NdmProvider, jobs: list[_Job], now: float) -> bool:
        """Whether a session that is not in ``jobs`` can still arrive at this matrix: one that asked, within
        the last few waits, for an earlier matrix of this model on the same side (masks or check values)."""
        t, idx = self._order(prov, mid)
        here = {j.sid for j in jobs}
        window = max(2.0, 5 * self.s.batch_wait_ms / 1e3)
        return any(sid not in here and f == fp and tt == t and i < idx and now - at <= window
                   for sid, (f, tt, i, at) in self._last.items())

    async def _coalesced(self, prov: NdmProvider, fp: str, mid: str, sid: str, key: Any, payload: bytes,
                         slots: int) -> tuple[bytes, dict[str, float]]:
        """The reply of one mask request, computed in a pass it may share with other sessions' requests."""
        loop = asyncio.get_running_loop()
        now = self.ch._mono()
        job = _Job(sid, key, payload, slots, now, loop.create_future())
        self._waiting.setdefault((fp, mid), []).append(job)
        t, idx = self._order(prov, mid)
        self._last[sid] = (fp, t, idx, now)
        if self._pump is None or self._pump.done():
            self._pump = loop.create_task(self._run_passes())
        self._wake.set()
        return await job.done

    async def _run_passes(self) -> None:
        """Answer waiting requests, one matrix at a time, until none waits."""
        wait = self.s.batch_wait_ms / 1e3
        while self._waiting:
            now = self.ch._mono()
            for sid in [sid for sid, v in self._last.items() if now - v[3] > max(60.0, 10 * wait)]:
                del self._last[sid]
            ready: tuple[float, tuple[str, str]] | None = None
            soonest = wait
            for (fp, mid), jobs in self._waiting.items():
                prov = self._providers[fp]
                held = now - jobs[0].since
                full = len({j.sid for j in jobs}) >= self.s.batch_max
                if full or held >= wait or not self._may_join(fp, mid, prov, jobs, now):
                    if ready is None or jobs[0].since < ready[0]:
                        ready = (jobs[0].since, (fp, mid))
                else:
                    soonest = min(soonest, wait - held)
            if ready is None:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=max(0.005, soonest))
                except TimeoutError:
                    pass
                continue
            fp, mid = ready[1]
            jobs = self._waiting.pop((fp, mid))
            batch: list[_Job] = []
            rest: list[_Job] = []
            for j in jobs:  # oldest first, one request per session in a pass
                (batch if len(batch) < self.s.batch_max and all(b.sid != j.sid for b in batch) else rest).append(j)
            if rest:
                self._waiting[(fp, mid)] = rest
            prov = self._providers[fp]
            try:
                async with self._busy:
                    out = await asyncio.to_thread(prov.masks_batch, mid,  # type: ignore[attr-defined]
                                                  [(j.key, j.payload, j.slots) for j in batch])
            except Exception as exc:  # every waiting request gets the failure
                for j in batch:
                    if not j.done.done():
                        j.done.set_exception(exc)
                continue
            now = self.ch._mono()
            self._add("mask_passes", 1.0)
            self._add("mask_requests_in_passes", float(len(batch)))
            for j, res in zip(batch, out, strict=True):
                if j.sid in self._last:
                    self._last[j.sid] = (*self._last[j.sid][:3], now)
                if not j.done.done():
                    j.done.set_result(res)

    def _expire(self, now: float) -> None:
        for k in [k for k, v in self._keys.items() if now - v[1] > self.s.key_ttl_s]:
            del self._keys[k]

    def _add(self, name: str, seconds: float) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds

    # ---- the request -------------------------------------------------------------------------------------------
    async def handle(self, scope: Any, receive: Any, send: Any, op: str) -> None:
        """One ``POST /c/ndm/<op>``."""
        from starlette.datastructures import Headers

        from pgw.service.browser_channel import TokenRejectedError

        ch = self.ch
        headers = Headers(scope=scope)
        arrival, addr = ch._arrival(scope)
        try:
            if op not in _OPS:
                raise _Refused(404, "not_found", "There is nothing at this address.")
            origin = headers.get("origin")
            if origin is not None and not ch._origin_ok(origin, arrival):
                raise _Refused(403, "forbidden_origin", "This address is for this site's own page.")
            scheme, _, token = (headers.get("authorization") or "").partition(" ")
            if scheme.lower() != "bearer" or not token:
                raise _Refused(401, "token_required", "Send the session token: Authorization: Bearer <token>.")
            try:
                sess = ch.signer.verify(token.strip())
            except TokenRejectedError as exc:
                raise _Refused(401, exc.code, "The session token was not accepted. Sign up again.") from None
            if not await asyncio.to_thread(ch.store.has_account, sess.account_id):
                raise _Refused(401, "invalid_token", "The session token was not accepted. Sign up again.")
            limit = int(ch.max_message_bytes)
            try:
                declared = int(headers.get("content-length") or "0")
            except ValueError:
                declared = 0
            if declared > limit:
                raise _Refused(413, "message_too_large", "The request is larger than this channel accepts.")
            chunks, size = [], 0
            while True:
                msg = await receive()
                if msg["type"] != "http.request":
                    return
                part = msg.get("body") or b""
                size += len(part)
                if size > limit:
                    raise _Refused(413, "message_too_large", "The request is larger than this channel accepts.")
                chunks.append(part)
                if not msg.get("more_body"):
                    break
            body = b"".join(chunks)
            head, payload = self._split(body)
            ch._count(sess.account_id, bytes_in=len(body))
            out = await self._run(op, head, payload, sess, addr)
            ch._count(sess.account_id, bytes_out=len(out[0]))
            await ch._respond(send, 200, out[0], out[1])
        except _Refused as r:
            await ch._error(send, r.status, r.code, r.message, retry_after=r.retry_after)

    @staticmethod
    def _split(body: bytes) -> tuple[dict[str, Any], bytes]:
        if len(body) < 4:
            raise _Refused(400, "invalid_request", "The request has no header.")
        (n,) = struct.unpack_from("<I", body)
        if n > _MAX_HEADER or 4 + n > len(body):
            raise _Refused(400, "invalid_request", "The request's header is too long.")
        try:
            head = json.loads(body[4:4 + n])
        except (ValueError, RecursionError):
            head = None
        if not isinstance(head, dict):
            raise _Refused(400, "invalid_request", "The request's header is not a JSON object.")
        return head, body[4 + n:]

    @staticmethod
    def _frame(head: dict[str, Any], payload: bytes) -> tuple[bytes, str]:
        h = json.dumps(head, separators=(",", ":")).encode()
        return struct.pack("<I", len(h)) + h + payload, "application/octet-stream"

    async def _run(self, op: str, head: dict[str, Any], payload: bytes, sess: Any, addr: str) -> tuple[bytes, str]:
        now = self.ch._mono()
        self._expire(now)
        sid = str(sess.sid)
        js = "application/json"
        if op == "drop":
            self._keys.pop((sid, str(head.get("key"))), None)
            return b"{}", js
        fp = head.get("fp")
        if not isinstance(fp, str):
            raise _Refused(400, "invalid_request", "The header names no model.")
        prov = await asyncio.to_thread(self._provider, fp)
        if op == "key":
            if head.get("slots") != prov.d:
                raise _Refused(400, "invalid_request", f"This provider makes groups of {prov.d} slots.")
            beta = await asyncio.to_thread(prov.unpack_key, payload)
            if beta is None:
                raise _Refused(400, "invalid_request", "This is not a reply key.")
            mine = [k for k in self._keys if k[0] == sid]
            for k in mine[:max(0, len(mine) - MAX_KEYS_PER_SESSION + 1)]:
                del self._keys[k]
            while len(self._keys) >= self.s.max_keys:
                self._keys.popitem(last=False)
            kid = secrets.token_urlsafe(12)
            self._keys[(sid, kid)] = (beta, now, fp)
            return json.dumps({"key": kid, "ttl_s": int(self.s.key_ttl_s)}).encode(), js
        mid = head.get("matrix")
        if not isinstance(mid, str):
            raise _Refused(400, "invalid_request", "The header names no matrix.")
        try:
            _m, _n, m_pad, n_pad = prov.pads(mid)
        except KeyError:
            raise _Refused(400, "invalid_request", "This model has no such matrix.") from None
        mats = prov.mats
        if op == "apply":
            rows = head.get("rows")
            if mid != "embed" or not isinstance(rows, int) or not 1 <= rows <= 4096 or len(payload) != rows * n_pad * 4:
                raise _Refused(400, "invalid_request", "A lookup is rows x n_pad uint32 for the matrix 'embed'.")
            await self._charge(sess.account_id, addr, rows * m_pad * n_pad / max(1, mats.decoder_weights), rows)
            async with self._busy:
                t0 = time.perf_counter()
                y = await asyncio.to_thread(prov.apply, mid, payload, rows)
                dt = time.perf_counter() - t0
            self._add("apply_s", dt)
            return self._frame({"ms": {"apply": round(1e3 * dt, 2)}}, y)
        slots = head.get("slots")
        entry = self._keys.get((sid, str(head.get("key"))))
        if entry is None or entry[2] != fp:
            raise _Refused(409, "no_key", "This session has no such reply key (it may have expired).")
        if not isinstance(slots, int) or isinstance(slots, bool) or not 1 <= slots <= prov.d:
            raise _Refused(400, "invalid_request", "Bodies are n_pad x slots values of 7 bytes.")
        short = head.get("short")
        if short is not None:
            # the first `short` slots carry the low 3 bytes of a body whose high 32 bits are zero
            if not isinstance(short, int) or isinstance(short, bool) or not 0 <= short <= slots or \
                    len(payload) != short_bodies_len(n_pad, short, slots):
                raise _Refused(400, "invalid_request", "Short bodies are n_pad x short values of 3 bytes, then "
                               "n_pad x (slots - short) values of 7 bytes.")
            payload = await asyncio.to_thread(expand_short_bodies, payload, n_pad, short, slots)
        if len(payload) != n_pad * slots * 7:
            raise _Refused(400, "invalid_request", "Bodies are n_pad x slots values of 7 bytes.")
        cost = self.s.row_cost * max(slots, prov.d // 2) * m_pad / max(1, mats.decoder_rows)
        await self._charge(sess.account_id, addr, cost, m_pad)
        if self.s.batch_max > 1 and hasattr(prov, "masks_batch"):
            reply, stats = await self._coalesced(prov, fp, mid, sid, entry[0], payload, slots)
        else:
            async with self._busy:
                reply, stats = await asyncio.to_thread(prov.masks, mid, entry[0], payload, slots)
        for name in ("operand_s", "gemm_s", "keyswitch_s", "load_s", "total_s", "read_s", "write_s"):
            self._add(name, stats.get(name, 0.0))
        self._add("mask_rows", stats.get("rows", 0.0))
        return self._frame({"ms": {n[:-2]: round(1e3 * v, 2) for n, v in stats.items() if n.endswith("_s")}}, reply)


def ndm_route_from_env(channel: Any, env: Mapping[str, str] | None = None) -> NdmRoute | None:
    """The route when ``PGW_BROWSER_NDM=1``, else ``None`` (nothing is loaded then).

    Raises:
        ConfigError: a setting that cannot be used, or kernels that do not load.
    """
    e = os.environ if env is None else env
    if (e.get("PGW_BROWSER_NDM") or "").strip().lower() not in _TRUE:
        return None
    return NdmRoute(channel, NdmSettings.from_env(e))
