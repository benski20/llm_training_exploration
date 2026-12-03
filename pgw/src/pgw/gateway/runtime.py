"""Wires engine + mask store + wire client per model.

Request life cycle (masked mode, SPEC 9.4/9.5)::

    open_session(prompt, params)
        breaker / noise-alarm check  -> admission (request queue)
        -> MaskStore.reserve(fp, ring, len(prompt) + max_tokens)   (durable, before any compute)
    session.run() / session.stream()
        Generator (continuous batching) -> TransformerModel -> MaskedBackend
            -> ComputeClient (egress-guarded) -> compute service
            <- Freivalds + range check on every response (IntegrityError trips the breaker)
    session.close()
        reservation.close() (unused slots are burned) -> admission slot released

Nothing in this module logs prompt or completion content.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import random
import threading
import time
import uuid
import weakref
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from pgw.core import factory_yield
from pgw.core.errors import (
    ConfigError,
    ErrorCode,
    IntegrityError,
    MaskExhaustedError,
    ModelNotFoundError,
    PGWError,
    ServiceUnavailableError,
    ShapeError,
)
from pgw.core.fingerprint import short_fingerprint
from pgw.core.ring import RingParams
from pgw.engine import (
    ChatTokenizer,
    FloatBackend,
    GenerationResult,
    Generator,
    MaskedBackend,
    PlainBackend,
    SamplingParams,
    TokenEvent,
    TransformerModel,
)
from pgw.engine.backends import Int8DraftBackend, NativeInt8DraftBackend, int8_lm_head, native_int8_lm_head
from pgw.engine.prefix_cache import ConversationPrefixCache, PrefixHit, PrefixSink
from pgw.gateway.config import GatewayModelConfig, GatewaySettings, network_path, origin_of
from pgw.gateway.egress import EgressGuardTransport, PerLoopTransport
from pgw.gateway.masks import EntitlementLedger, WindowedReservation, chunk_entitlement
from pgw.gateway.metrics import GatewayMetrics
from pgw.gateway.safety import AdmissionController, CircuitBreaker

__all__ = [
    "ActiveSession",
    "InferenceRuntime",
    "InvalidRequestError",
    "ModelRuntime",
    "NoiseAlarmError",
]

log = logging.getLogger(__name__)

#: ``fn(model_config) -> client`` override (tests, custom transports).
ClientFactory = Callable[[GatewayModelConfig], Any]


class InvalidRequestError(PGWError):
    """The API request is malformed or violates a limit (HTTP 400)."""

    code = ErrorCode.PROTOCOL


class NoiseAlarmError(IntegrityError):
    """The outbound-noise monitor alarmed; masked traffic is blocked until an admin reset."""


def _kind_of(linear_key: str) -> str:
    return linear_key.split(".", 1)[1] if "." in linear_key else linear_key


#: How often the client certificate file is re-read for the expiry gauge (seconds).
_CERT_REREAD_S = 3600.0


def _cert_not_after(path: Any) -> float:
    """``notAfter`` of the first certificate in a PEM file, as Unix time."""
    from pathlib import Path

    from cryptography import x509

    cert = x509.load_pem_x509_certificate(Path(path).read_bytes())
    after = getattr(cert, "not_valid_after_utc", None)
    if after is None:  # pragma: no cover - cryptography < 42
        import datetime as _dt

        after = cert.not_valid_after.replace(tzinfo=_dt.UTC)
    return float(after.timestamp())


def _row_class(rows: int) -> str:
    """Bucket of a round trip by total rows (``1`` is a single-stream decode step)."""
    if rows <= 1:
        return "1"
    return "2-8" if rows <= 8 else "9+"


class TripTiming:
    """Per-round-trip timing totals, split by rows per request (thread-safe, a few float adds per trip).

    ``rtt`` is the client-side wall time of one compute request; ``queue``/``compute`` are what the
    service reports in ``ServerTiming``; ``wire = rtt - queue - compute`` (clamped at 0) is network,
    framing and the Python on both ends. For a request with several items the service reports the
    **sum** of the items' compute times and the **max** of their queue times, so ``multi_item`` trips
    are counted separately: their split is an approximation.
    """

    __slots__ = ("_lock", "_totals")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._totals: dict[str, list[float]] = {}

    def add(self, rows: int, items: int, rtt_s: float, queue_s: float, compute_s: float, wire_s: float) -> None:
        """Record one successful round trip."""
        key = _row_class(rows)
        with self._lock:
            t = self._totals.get(key)
            if t is None:
                t = self._totals[key] = [0.0] * 7
            t[0] += 1
            t[1] += rows
            t[2] += 1 if items > 1 else 0
            t[3] += rtt_s
            t[4] += queue_s
            t[5] += compute_s
            t[6] += wire_s

    def snapshot(self) -> dict[str, dict[str, float]]:
        """``{row_class: {trips, rows, multi_item, rtt_s, queue_s, compute_s, wire_s}}`` (cumulative)."""
        with self._lock:
            return {
                k: {"trips": int(t[0]), "rows": int(t[1]), "multi_item": int(t[2]), "rtt_s": t[3],
                    "queue_s": t[4], "compute_s": t[5], "wire_s": t[6]}
                for k, t in self._totals.items()
            }


class _InstrumentedClient:
    """Wraps the compute client: fail-closed gate and round-trip timing per linear kind.

    Every round trip first checks the model's integrity circuit breaker, so once any response
    fails a check, sessions that are already generating stop sending to the service as well
    (not only new requests). This holds for the async ``compute`` and for the blocking
    ``compute_sync`` the engine uses for small decode calls. No payload inspection happens here.

    Per trip it records the client round-trip time, and from the service-reported ``ServerTiming``
    the service share (queue + compute) and the rest (network, framing, Python): Prometheus
    histograms when the contract lists them, plus :attr:`timing` (``/admin/status``).
    """

    #: Blocking round trip; set per instance only when the wrapped client has one (``hasattr`` checks).
    compute_sync: Callable[[Any], Any]

    def __init__(self, inner: Any, metrics: GatewayMetrics, model: str, breaker: CircuitBreaker | None = None):
        self.inner = inner
        self._hist = metrics.get("pgw_gateway_round_trip_seconds")
        self._net_hist = metrics.get("pgw_gateway_network_seconds")
        self._svc_hist = metrics.get("pgw_gateway_service_seconds")
        self._failures = metrics.get("pgw_gateway_round_trip_failures_total")
        self._children: dict[str, tuple[Any, Any, Any]] = {}
        #: Guards ``round_trips`` and the lazy ``_children`` fill: ``compute_sync`` runs on worker threads.
        self._lock = threading.Lock()
        self._model = model
        self._breaker = breaker
        self.round_trips = 0
        self.last_error: str | None = None
        self.timing = TripTiming()
        if callable(getattr(inner, "compute_sync", None)):
            self.compute_sync = self._compute_sync

    @staticmethod
    def _kind(request: Any) -> str:
        items = request.items
        if len(items) == 1:
            return _kind_of(items[0].linear)
        kinds = {_kind_of(it.linear) for it in items}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def _failed(self, exc: BaseException) -> None:
        if isinstance(exc, PGWError):
            self.last_error = str(exc.code)
            self._failures.labels(model=self._model, code=str(exc.code)).inc()
        elif isinstance(exc, Exception):
            self.last_error = type(exc).__name__
            self._failures.labels(model=self._model, code="transport").inc()

    def _record(self, request: Any, resp: Any, rtt: float) -> None:
        kind = self._kind(request)
        with self._lock:
            self.round_trips += 1
            ch = self._children.get(kind)
            if ch is None:
                ch = self._children[kind] = (
                    self._hist.labels(model=self._model, linear_kind=kind),
                    self._net_hist.labels(model=self._model, linear_kind=kind),
                    self._svc_hist.labels(model=self._model, linear_kind=kind),
                )
        ch[0].observe(rtt)
        st = getattr(resp, "timing", None)
        queue_s = float(getattr(st, "queue_ms", 0.0) or 0.0) / 1e3
        compute_s = float(getattr(st, "compute_ms", 0.0) or 0.0) / 1e3
        service_s = queue_s + compute_s
        wire_s = max(0.0, rtt - service_s)
        ch[1].observe(wire_s)
        ch[2].observe(service_s)
        items = request.items
        rows = int(items[0].rows) if len(items) == 1 else sum(int(it.rows) for it in items)
        self.timing.add(rows, len(items), rtt, queue_s, compute_s, wire_s)

    async def compute(self, request: Any) -> Any:
        """Send one compute request (refused while the breaker is open)."""
        if self._breaker is not None:
            self._breaker.check()
        t0 = time.perf_counter()
        try:
            resp = await self.inner.compute(request)
        except BaseException as exc:
            self._failed(exc)
            raise
        self._record(request, resp, time.perf_counter() - t0)
        return resp

    def _compute_sync(self, request: Any) -> Any:
        """Blocking :meth:`compute` (refused while the breaker is open)."""
        if self._breaker is not None:
            self._breaker.check()
        t0 = time.perf_counter()
        try:
            resp = self.inner.compute_sync(request)
        except BaseException as exc:
            self._failed(exc)
            raise
        self._record(request, resp, time.perf_counter() - t0)
        return resp

    def timing_snapshot(self) -> dict[str, dict[str, float]]:
        """Cumulative per-row-class round-trip timing (see :class:`TripTiming`)."""
        return self.timing.snapshot()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


@dataclass(eq=False)
class ActiveSession:
    """One admitted request: holds the admission slot and (masked mode) the mask reservation.

    Always close it (``await session.close()``); :meth:`run` and :meth:`stream` close it themselves
    when they finish. Closing stops generation, burns unused mask slots and frees the admission slot.
    """

    runtime: ModelRuntime
    request_id: str
    prompt_ids: list[int]
    params: SamplingParams
    reservation: Any
    masks_reserved: int
    queue_s: float
    t_start: float = field(default_factory=time.perf_counter)
    result: GenerationResult | None = None
    error_code: str | None = None
    completion_tokens: int = 0
    masks_consumed: int = 0
    ttft_s: float | None = None
    finish_reason: str | None = None
    handed_over: bool = False
    #: Strict speculation: requests of one conversation run one after another, each after the previous
    #: one's dummy passes (the engine's per-conversation FIFO); ``None`` outside strict mode.
    conversation: str | None = None
    #: Conversation KV-prefix reuse (``prefix_cache = "conversation"``): the cached prefix this request
    #: continues from (its positions need no prompt-pass row and no mask) and where its own cache goes.
    prefix: PrefixHit | None = None
    prefix_sink: PrefixSink | None = None
    #: Prompt positions served from the conversation's cached KV prefix.
    prefix_reused: int = 0
    #: Set to a dict before :meth:`run` / :meth:`stream` to follow the prompt pass (a long document takes
    #: minutes): it receives ``prompt_rows`` (the rows the prompt pass runs: prompt tokens that are not reused),
    #: ``prompt_rows_done`` (rows that are through every layer, pro rata while a pass is between layers) and
    #: ``cached_tokens``. Counts the provider sees anyway; never content.
    progress: dict[str, int] | None = None
    _closed: bool = False
    _outer: Any = None
    _outer_done: bool = False

    def _engine_kwargs(self) -> dict[str, Any]:
        """Hand the reservation to the engine (masked mode).

        With ``own_session=True`` the engine closes (burns) the reservation at a safe point, i.e.
        never while a batched step that includes this sequence is in flight, and also when the
        request fails validation. Callers set :attr:`handed_over` right before the engine call,
        whose synchronous prologue takes ownership before any suspension point.
        """
        if self.reservation is None:
            return self._prefix_kwargs()
        if self.handed_over:
            raise ConfigError("mask reservation already handed to the engine")
        self.handed_over = True
        kw: dict[str, Any] = {"session": self.reservation, "own_session": True}
        if self.conversation is not None:
            kw["conversation"] = self.conversation
        kw.update(self._prefix_kwargs())
        return kw

    def _prefix_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        sink = self.progress
        if sink is not None:
            rows = max(0, len(self.prompt_ids) - self.prefix_reused)
            sink.update(prompt_rows=rows, prompt_rows_done=0, cached_tokens=int(self.prefix_reused))

            def report(done: int, total: int, sink: dict[str, int] = sink, rows: int = rows) -> None:
                # from the pass's thread: one store of an int (row-layers done, as rows)
                sink["prompt_rows_done"] = rows if total <= 0 else min(rows, rows * int(done) // int(total))

            kw["progress"] = report
        if self.prefix is not None:
            kw["prefix"] = self.prefix
        if self.prefix_sink is not None:
            kw["prefix_sink"] = self.prefix_sink
        return kw

    def _drop_prefix(self) -> None:
        """Wipe a cached prefix / settle a sink the engine never took (the request ended before it ran)."""
        hit, sink = self.prefix, self.prefix_sink
        self.prefix = self.prefix_sink = None
        if hit is not None and not hit.claimed:
            hit.wipe()
        if sink is not None and not sink.claimed:
            sink.discard()

    async def run(self) -> GenerationResult:
        """Non-streaming generation."""
        if self._closed:
            raise ServiceUnavailableError("session already closed")
        try:
            res = await self.runtime.generator.agenerate(self.prompt_ids, self.params, **self._engine_kwargs())
            self.result = res
            self.completion_tokens = res.completion_tokens
            self.masks_consumed = res.masks_consumed
            self.finish_reason = str(res.finish_reason)
            if "ttft_ms" in res.timings_ms:
                self.ttft_s = res.timings_ms["ttft_ms"] / 1e3
            prof = getattr(self.runtime.model, "prefill_profile", None)
            if prof is not None:
                prof["last_timings_ms"] = {k: round(float(v), 2) for k, v in res.timings_ms.items()}
            self.runtime._observe_result(res)
            return res
        except PGWError as exc:
            self.error_code = str(exc.code)
            raise
        except Exception:
            self.error_code = str(ErrorCode.INTERNAL)
            raise
        finally:
            await self.close()

    def stream(self) -> AsyncIterator[TokenEvent]:
        """Streaming generation (closing the iterator cancels generation and burns unused masks)."""
        if self._outer is not None:
            raise ConfigError("session already streamed")
        self._outer = self._stream()
        return self._outer  # type: ignore[no-any-return]

    async def _stream(self) -> AsyncIterator[TokenEvent]:
        t_prev = time.perf_counter()
        n = 0
        if self._closed:
            raise ServiceUnavailableError("session already closed")
        it = self.runtime.generator.astream(self.prompt_ids, self.params, **self._engine_kwargs())
        try:
            async for ev in it:
                now = time.perf_counter()
                if n == 0:
                    self.ttft_s = now - self.t_start
                    self.runtime._ttft.labels(model=self.runtime.name).observe(self.ttft_s)
                else:
                    self.runtime._tpot.labels(model=self.runtime.name).observe(now - t_prev)
                t_prev = now
                n += 1
                self.completion_tokens = n
                self.masks_consumed = ev.masks or (len(self.prompt_ids) - self.prefix_reused + n - 1)
                if ev.finish_reason is not None:
                    self.finish_reason = str(ev.finish_reason)
                yield ev
            self.runtime._count_tokens(len(self.prompt_ids), n)
        except PGWError as exc:
            self.error_code = str(exc.code)
            raise
        except (asyncio.CancelledError, GeneratorExit):
            self.finish_reason = self.finish_reason or "cancelled"
            raise
        except Exception:
            self.error_code = str(ErrorCode.INTERNAL)
            raise
        finally:
            try:
                aclose = getattr(it, "aclose", None)
                if aclose is not None:  # marks the engine sequence cancelled; the engine burns the masks
                    await aclose()
            finally:
                self._outer_done = True
                await self.close()

    async def close(self) -> None:
        """Stop generation, burn unused masks and release the admission slot (idempotent)."""
        if self._closed:
            return
        self._closed = True
        try:
            outer = self._outer
            if outer is not None and not self._outer_done:
                with contextlib.suppress(RuntimeError):
                    await outer.aclose()
            self._drop_prefix()
            if self.reservation is not None and not self.handed_over:
                close = getattr(self.reservation, "close", None)
                if close is not None:
                    try:
                        await asyncio.shield(asyncio.to_thread(self.runtime._release_and_close, self.reservation))
                    except Exception:
                        log.exception("closing mask reservation failed", extra={"request_id": self.request_id})
        finally:
            if self.reservation is not None:
                self.masks_reserved = int(getattr(self.reservation, "slots", self.masks_reserved) or 0)
                burned = max(0, self.masks_reserved - self.masks_consumed)
                if burned:
                    self.runtime._burned.labels(model=self.runtime.name).inc(burned)
            self.runtime._sessions.discard(self)
            self.runtime._active_gauge.labels(model=self.runtime.name).set(len(self.runtime._sessions))
            await self.runtime.admission.release()

    @property
    def masks_burned(self) -> int:
        """Reserved mask slots this request never used (destroyed on close)."""
        return max(0, self.masks_reserved - self.masks_consumed) if self.reservation is not None else 0


class ModelRuntime:
    """Everything needed to serve one model: pack, tokenizer, :class:`pgw.engine.TransformerModel`,
    backend (masked/plain/float), mask store handle, compute client, admission control.

    Args:
        config: Model configuration.
        settings: Gateway settings.
        mask_store: Shared :class:`pgw.maskstore.MaskStore` (required for masked mode).
        metrics: Shared metrics.
        client_factory: Optional override building the compute client (tests).
        transport: Optional inner httpx transport for the compute client (wrapped by the egress
            guard; tests pass an ``ASGITransport`` to an in-process service).
    """

    def __init__(
        self,
        config: GatewayModelConfig,
        settings: GatewaySettings,
        *,
        mask_store: Any = None,
        metrics: GatewayMetrics | None = None,
        client_factory: ClientFactory | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.config = config
        self.settings = settings
        self.name = config.name
        self.mode = config.mode
        self.ring: RingParams = config.ring_params
        self.mask_store = mask_store
        self.metrics = metrics or GatewayMetrics(enabled=False)
        self._client_factory = client_factory
        self._transport = transport
        self.admission = AdmissionController(config.max_concurrent_sessions, config.max_queue, config.queue_timeout_s)
        self.breaker = CircuitBreaker(
            config.name, settings.integrity_cooldown_s, max_auto_resets=settings.integrity_max_auto_resets
        )
        self.pack: Any = None
        self.tokenizer: ChatTokenizer | None = None
        self.model: TransformerModel | None = None
        self.backend: Any = None
        self.generator: Generator = None  # type: ignore[assignment]
        self.draft_model: TransformerModel | None = None
        self.client: Any = None
        self.noise_monitor: Any = None
        self.noise_monitor_state = "disabled"
        #: ``fn(event, model, reason)`` called on safety events (integrity failure, noise alarm).
        self.safety_listeners: list[Callable[[str, str, str], object]] = []
        self.fingerprint: str = ""
        #: The pack's own fingerprint with head_mode = "provider_int8" (``fingerprint`` is then the derived one).
        self.base_fingerprint: str | None = None
        self.max_context = 0
        self.started = False
        self.started_at: float | None = None
        self.service_info: dict[str, Any] = {}
        #: Trip lane: ``off`` / ``open`` / ``unavailable`` (``lane`` setting; public configuration).
        self.lane_state = "off"
        #: Start-up round trip measured for ``local_linears = 'auto'`` (seconds; None: not measured).
        self.measured_rtt_s: float | None = None
        self._sessions: set[ActiveSession] = set()
        self._lock = asyncio.Lock()
        #: mask_reservation='incremental': live sessions' remaining entitlements (admission) and its lock
        self.mask_ledger = EntitlementLedger()
        self._ledger_lock = asyncio.Lock()
        self._integrity = self.metrics.get("pgw_gateway_integrity_failures_total")
        self._active_gauge = self.metrics.get("pgw_gateway_active_sessions")
        self._noise_gauge = self.metrics.get("pgw_gateway_noise_alarm")
        self._ttft = self.metrics.get("pgw_gateway_ttft_seconds")
        self._tpot = self.metrics.get("pgw_gateway_tpot_seconds")
        self._tokens = self.metrics.get("pgw_gateway_tokens_total")
        self._burned = self.metrics.get("pgw_gateway_masks_burned_total")
        self._ready_gauge = self.metrics.get("pgw_gateway_model_ready")
        self._attempts = self.metrics.get("pgw_gateway_service_attempts_total")
        self._retries = self.metrics.get("pgw_gateway_service_retries_total")
        self._cert_gauge = self.metrics.get("pgw_gateway_client_cert_expiry_seconds")
        #: ``notAfter`` (Unix time) of the configured client certificate, re-read at most hourly.
        self.client_cert_not_after: float | None = None
        self._cert_read_at: float | None = None
        #: Scrape hooks, the watchdog and start-up may refresh concurrently.
        self._cert_lock = threading.Lock()
        adm_active = self.metrics.get("pgw_gateway_admission_active")
        adm_waiting = self.metrics.get("pgw_gateway_admission_waiting")
        adm_rejected = self.metrics.get("pgw_gateway_admission_rejected_total")
        adm_wait = self.metrics.get("pgw_gateway_queue_wait_seconds")
        name = config.name

        def _adm_change(active: int, waiting: int) -> None:
            adm_active.labels(model=name).set(active)
            adm_waiting.labels(model=name).set(waiting)

        self.admission.on_change = _adm_change
        self.admission.on_reject = lambda reason: adm_rejected.labels(model=name, reason=reason).inc()
        self.admission.on_wait = lambda waited: adm_wait.labels(model=name).observe(waited)
        #: Life-cycle: "stopped", "connecting" (service not reachable yet; retried in the
        #: background), "ready" (started), "failed" (permanent misconfiguration).
        self.state = "stopped"
        self.last_error: str | None = None
        self.connect_attempts = 0
        self._connect_task: asyncio.Task[None] | None = None
        self._retries_seen = 0
        self._prepared: tuple[Any, ChatTokenizer] | None = None
        #: Conversation KV-prefix reuse (``prefix_cache = "conversation"``; gateway RAM only, SPEC 9.4b).
        self.prefix_cache: ConversationPrefixCache | None = None
        #: Optional builder of the prefix cache (the client library's multi-entry cache,
        #: :class:`pgw.sdk.prefix_cache.ClientPrefixCache`); ``None``: :class:`ConversationPrefixCache`.
        self.prefix_cache_factory: Callable[[GatewayModelConfig], Any] | None = None
        #: Optional builder of a :class:`pgw.engine.draft_source.DraftSource` (e.g. a llama.cpp draft): with
        #: ``spec_rows`` it replaces the builtin draft model / head as the proposer (wrapped in
        #: :class:`~pgw.engine.draft_source.SourceDrafter`); acceptance and verification are unchanged. It must
        #: raise when the source cannot run (start-up fails; never a silent fallback to another drafter).
        self.draft_source_factory: Callable[[GatewayModelConfig], Any] | None = None
        #: ``schedule = "fused2"`` (opt-in): the full public fused2 weights until the engine is built (then the
        #: weight-free tables only), the fused2 lane provider, and public bookkeeping for the admin status.
        self.fused2 = config.schedule == "fused2"
        self._f2_weights: Any = None
        self._f2_tables: Any = None
        self._f2_provider: Any = None
        self._f2_tcp_ports: set[int] | None = None
        self.fused2_info: dict[str, Any] = {}

    # ---- lifecycle ----------------------------------------------------------------------------
    def _open_pack(self) -> Any:
        # "full": hash plain tensors, tokenizer files and every linear (incl. scales/biases) against
        # the manifest, and the manifest against the pinned fingerprint. Packs may come from images
        # the compute operator publishes; a swapped tokenizer/template must not go unnoticed.
        from pathlib import Path

        from pgw.modelpack import ModelPack
        from pgw.provision.pack import LINEAR_META_FILE

        if self.config.mode == "masked" and (Path(self.config.pack_path) / LINEAR_META_FILE).is_file():
            # a weight-free gateway pack (pgw.provision): plain tensors, scales/biases and tokenizer only, every
            # byte checked against the same fingerprint-bound manifest; the masked gateway never reads W8
            from pgw.provision.pack import GatewayPack

            return GatewayPack.open_gateway(
                self.config.pack_path, expected_fingerprint=self.config.fingerprint,
                verify="full" if self.settings.pack_verify == "full" else "fingerprint")
        return ModelPack.open(
            self.config.pack_path, verify=self.settings.pack_verify, expected_fingerprint=self.config.fingerprint
        )

    def _build_noise_monitor(self) -> Any:
        if not self.settings.noise_monitor:
            self.noise_monitor_state = "disabled"
            return None
        try:
            from pgw.observability.noise import OutboundNoiseMonitor

            mon = OutboundNoiseMonitor(
                self.ring, sample_rate=self.settings.noise_sample_rate,
                fail_closed=self.settings.noise_monitor_fail_closed,
            )
        except ImportError as exc:
            if self.settings.noise_monitor_is_required:
                raise ConfigError("outbound-noise monitor is required but unavailable") from exc
            log.warning("outbound-noise monitor unavailable (%s); running without it", type(exc).__name__)
            self.noise_monitor_state = "unavailable"
            return None
        self.noise_monitor_state = "active"
        if hasattr(mon, "add_alarm_listener"):
            mon.add_alarm_listener(self._on_noise_alarm)
        return mon

    def _notify_safety(self, event: str, reason: str) -> None:
        for fn in list(self.safety_listeners):
            try:
                fn(event, self.name, reason)
            except Exception:  # a listener must never break the data path
                log.exception("safety listener failed for %s", event)

    def _on_noise_alarm(self, report: Any) -> None:
        if self.prefix_cache is not None:
            self.prefix_cache.wipe_all("noise alarm")
        reasons = list(getattr(report, "reasons", []) or [])
        # reasons are test names and p-values only (no payload values, SPEC 11.2)
        self._notify_safety("safety.noise_alarm", "; ".join(str(r) for r in reasons[-2:]) or "alarm")

    def _build_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(self.config)
        from pgw.wire.client import ClientConfig, ComputeClient, build_ssl_context

        c = self.config
        assert c.service_url is not None
        allowed = self.settings.egress_origins([c])

        def base(p: Any) -> Any:
            """The regular client of one provider (``c`` itself, or a further provider of a row split): its own
            URL, token, pinned CA and client certificate."""
            cc = ClientConfig(
                base_url=p.service_url,
                token=p.resolved_service_token(),
                ca_file=p.service_ca_file,
                client_cert_file=p.client_cert_file,
                client_key_file=p.client_key_file,
                request_timeout_s=c.service_timeout_s,
                max_retries=c.service_max_retries,
                max_connections=max(4, min(64, c.max_concurrent_sessions)),
                user_agent="pgw-gateway/1",
            )
            inner = self._transport
            real_network = inner is None
            if inner is None:
                verify = build_ssl_context(cc) if cc.uses_tls else True
                limits = httpx.Limits(max_connections=cc.max_connections,
                                      max_keepalive_connections=cc.max_keepalive_connections,
                                      keepalive_expiry=cc.keepalive_expiry_s)
                # one pool per event loop: the client runs calls on the engine's loop and on its private sync loop
                inner = PerLoopTransport(lambda: httpx.AsyncHTTPTransport(http2=cc.http2, verify=verify,
                                                                          trust_env=False, limits=limits))
            if origin_of(p.service_url) not in allowed:  # pragma: no cover - egress_origins includes it
                raise ConfigError("service URL is not on the egress allowlist")
            guard = EgressGuardTransport(inner, allowed)
            # The compute stream connects only to the provider's URL, which is on the egress allowlist.
            return ComputeClient(cc, transport=guard, on_attempt=self._on_service_attempt,
                                 stream_with_transport=real_network)

        def lane_ports(p: Any) -> set[int]:
            host = origin_of(p.service_url)[1]
            return {port for (scheme, h, port) in allowed if scheme == "https" and h == host}

        client = base(c)
        # a row split (c.row_providers; pgw.wire.rowsplit): one client per provider, used as one
        others = [base(p) for p in c.row_providers]
        if c.lane == "off" or self.fused2:  # fused2: pair items on its own lane channel (_open_fused2_lane)
            if self.fused2 and c.lane == "tls":
                host = origin_of(c.service_url)[1]
                self._f2_tcp_ports = {p for (scheme, h, p) in allowed if scheme == "https" and h == host}
            if others:
                from pgw.wire.rowsplit import RowSplitClient

                return RowSplitClient([client, *others])
            return client
        if c.lane == "stream":
            from pgw.wire.sync_stream import build_sync_stream_client

            # The same WebSocket stream endpoint on service_url (on the egress allowlist, checked above).
            if others:
                from pgw.wire.rowsplit import RowSplitClient

                return RowSplitClient([build_sync_stream_client(x) for x in (client, *others)])
            return build_sync_stream_client(client)
        from pgw.wire.service_lane import build_lane_client

        if c.lane == "tls":
            from pgw.wire.sync_stream import build_sync_stream_client

            # TCP+TLS lane: TLS 1.3 to the service_url host only (pgw.wire.service_lane._connect_tls), on the port
            # of a ticket issued over the authenticated regular channel, server verified against the pinned CA.
            # Misses and failures go to the blocking stream lane (same endpoint as above), then the stream channel.
            # Egress: the ticket's port must be on the egress allowlist for the service host (https://host:port),
            # else the lane is not used and every call takes the stream lane.
            ports = lane_ports(c)
            if others:  # each provider's lane on that provider's host, on a port of that provider's ticket
                return build_lane_client(
                    build_sync_stream_client(client), transports=("tcp",), native=None,
                    pool_wait_s=c.lane_pool_wait_s, tcp_ports=ports,
                    row_clients=[build_sync_stream_client(x) for x in others],
                    row_tcp_ports=[ports, *(lane_ports(p) for p in c.row_providers)])
            return build_lane_client(build_sync_stream_client(client), transports=("tcp",), native=None,
                                     pool_wait_s=c.lane_pool_wait_s, tcp_ports=ports)

        # The lane socket is local (UDS only; a TCP ticket is refused): the egress allowlist is unaffected.
        # lane_native (opt-in): the native TripChannel when the extension has it (None), else the Python channel
        if others:  # the row split's lane groups native connections (one per provider)
            return build_lane_client(client, uds_dir=str(c.lane_uds_dir) if c.lane_uds_dir is not None else None,
                                     pool_wait_s=c.lane_pool_wait_s, native=None, row_clients=others)
        return build_lane_client(client, uds_dir=str(c.lane_uds_dir) if c.lane_uds_dir is not None else None,
                                 pool_wait_s=c.lane_pool_wait_s, native=None if c.lane_native else False)

    def _on_service_attempt(self, path: str, status: int | None, seconds: float, code: str | None) -> None:
        """``ComputeClient`` hook: every HTTP attempt (incl. retries) by outcome."""
        self._attempts.labels(model=self.name, code="ok" if code is None else code).inc()

    def refresh_cert_expiry(self, *, force: bool = False) -> float | None:
        """Seconds until the configured client certificate expires (``None`` without one).

        Re-reads the certificate file at most once an hour (``force`` re-reads now), so a renewed
        certificate shows up without a restart; the remaining time itself is recomputed on every call.
        """
        path = self.config.client_cert_file
        if path is None:
            return None
        with self._cert_lock:
            now = time.monotonic()
            if force or self._cert_read_at is None or now - self._cert_read_at >= _CERT_REREAD_S:
                self._cert_read_at = now
                try:
                    self.client_cert_not_after = _cert_not_after(path)
                except Exception as exc:  # telemetry only: never break start-up or a scrape
                    log.warning("model %s: cannot read the client certificate expiry (%s)", self.name,
                                type(exc).__name__)
            not_after = self.client_cert_not_after
            if not_after is None:
                return None
            left = not_after - time.time()
            self._cert_gauge.labels(model=self.name).set(left)
            return left

    def refresh_metrics(self) -> None:
        """Scrape-time gauges: readiness, the client's retry counter and the client-cert expiry."""
        self.refresh_cert_expiry()
        ok, _ = self.ready()
        self._ready_gauge.labels(model=self.name).set(1.0 if ok else 0.0)
        st = getattr(self.client, "stats", None)
        retries = int(getattr(st, "retries", 0) or 0)
        if retries > self._retries_seen:
            self._retries.labels(model=self.name).inc(retries - self._retries_seen)
        self._retries_seen = retries

    def _on_integrity_failure(self, exc: BaseException) -> None:
        check = "freivalds" if "Freivalds" in str(getattr(exc, "message", "")) else "range"
        self._integrity.labels(model=self.name, check=check).inc()
        if self.prefix_cache is not None:  # every cached conversation state is discarded (fail closed)
            self.prefix_cache.wipe_all("integrity failure")
        self.breaker.trip(exc)
        self._notify_safety("safety.integrity_failure", check)

    @staticmethod
    def _transient(exc: BaseException) -> bool:
        """Connection problems worth retrying (vs. permanent misconfiguration)."""
        if isinstance(exc, PGWError):
            return bool(exc.retryable) and not isinstance(exc, ConfigError)
        return isinstance(exc, OSError | httpx.TransportError | TimeoutError)

    async def start(self) -> None:
        """Open pack (verify fingerprint), connect to the service (fingerprint/ring check), check masks.

        If the compute service is not reachable yet (e.g. it is being rolled out), the model goes
        to state ``connecting``: it reports not ready, requests fail fast with 503 + Retry-After,
        and the connection is retried in the background with exponential back-off. Permanent
        problems (fingerprint/ring/version mismatch, bad configuration) raise.
        """
        async with self._lock:
            if self.started or (self._connect_task is not None and not self._connect_task.done()):
                return
            t0 = time.perf_counter()
            self.state = "starting"
            self.refresh_cert_expiry(force=True)
            try:
                pack = await asyncio.to_thread(self._open_pack)
            except BaseException as exc:
                self._fail(exc)
                raise
            try:
                if self.fused2:
                    # fused2: public weights derived from the verified pack, the lane fingerprint they bind (store
                    # inventory key, lane model); the base fingerprint is the pack's (the service must serve it)
                    self.base_fingerprint = pack.fingerprint
                    await asyncio.to_thread(self._prepare_fused2, pack)
                elif self.config.head_mode == "provider_int8":
                    # the masked LM head (opt-in): the pack plus its int8 head as one more masked linear, under
                    # the fingerprint derived here from the verified pack (the service must serve exactly that);
                    # the float head is never loaded
                    from pgw.engine.masked_head import MaskedHeadPack

                    self.base_fingerprint = pack.fingerprint
                    pack = MaskedHeadPack(pack, float_head=False)
                if hasattr(pack, "check_ring") and not self.fused2:
                    pack.check_ring(self.ring)
                if not self.fused2:
                    self.fingerprint = pack.fingerprint
                tokenizer = await asyncio.to_thread(ChatTokenizer.from_pack, pack)
                ctx = int(pack.arch.max_position_embeddings)
                self.max_context = min(ctx, self.config.max_context) if self.config.max_context else ctx
                if self.mode == "masked":
                    if self.mask_store is None:
                        raise ConfigError(f"model {self.name!r}: masked mode needs a mask store")
                    attach = getattr(self.mask_store, "attach_model", None)
                    if attach is not None:  # in-memory mask ring (mask_ring.enabled)
                        await asyncio.to_thread(
                            attach, self.name, pack.fingerprint, self.ring, pack.linear_specs(),
                            max_session_slots=self.max_context + self._mask_extension_slots(),
                        )
                    try:
                        client, models = await self._connect()
                    except BaseException as exc:
                        if not self._transient(exc):
                            raise
                        self._prepared = (pack, tokenizer)
                        self.state = "connecting"
                        self.last_error = getattr(exc, "message", None) or type(exc).__name__
                        log.warning(
                            "model %s: compute service not reachable yet (%s); retrying in the background",
                            self.name, self.last_error,
                        )
                        self._connect_task = asyncio.get_running_loop().create_task(
                            self._connect_loop(), name=f"pgw-connect-{self.name}"
                        )
                        return
                    await self._finish_masked(pack, tokenizer, client, models)
                else:
                    self._finish_local(pack, tokenizer)
            except BaseException as exc:
                close = getattr(pack, "close", None)
                if close is not None:
                    close()
                self._fail(exc)
                raise
            self._mark_started(t0)

    def _fail(self, exc: BaseException) -> None:
        self.state = "failed"
        self.last_error = getattr(exc, "message", None) or type(exc).__name__

    def _mark_started(self, t0: float) -> None:
        self.admission.reopen()
        self.started = True
        self.state = "ready"
        self.last_error = None
        self.started_at = time.time()
        log.info(
            "model runtime started",
            extra={"model": self.name, "mode": self.mode, "fp": short_fingerprint(self.fingerprint),
                   "ring": self.ring.name, "ms": round((time.perf_counter() - t0) * 1e3, 1)},
        )

    async def _connect(self) -> tuple[Any, Any]:
        client = self._build_client()
        self.connect_attempts += 1
        try:
            if self.fused2:  # the base pack must be served; the fused2 lane model is checked by its ticket
                models = await client.connect(self.base_fingerprint, None)
            else:
                models = await client.connect(self.fingerprint, self.ring.name)
        except PGWError:
            await _aclose(client)
            raise
        except Exception as exc:
            await _aclose(client)
            raise ServiceUnavailableError(f"cannot reach the compute service: {type(exc).__name__}") from exc
        await self._open_lane(client)
        return client, models

    async def _open_lane(self, client: Any) -> None:
        """``lane`` = auto/required: ask the service for a trip-lane ticket now (start-up, not on the first
        token). ``required`` refuses to start without one (the model stays ``connecting`` and retries)."""
        lane = self.config.lane
        if self.fused2:
            await self._open_fused2_lane(client)
            return
        if lane == "stream":  # blocking stream lane: opens its connection on the first synchronous trip
            self.lane_state = "stream" if getattr(client, "sync_stream", False) is True else "off"
            return
        opener = getattr(client, "open", None)
        if lane == "off" or not callable(opener) or self.fingerprint is None:
            self.lane_state = "off"
            return
        ok = bool(await opener(self.fingerprint, self.ring.name))
        ticket = getattr(client, "lane_ticket", None)
        self.lane_state = "open" if ok else ("stream" if lane == "tls" else "unavailable")
        if ok:
            log.info("model %s: trip lane open (%s, up to %s rows per trip)", self.name,
                     getattr(ticket, "transport", "?"), getattr(ticket, "max_rows", "?"))
        elif lane == "required":
            await _aclose(client)
            raise ServiceUnavailableError("lane = 'required' but the compute service offers no trip lane to this "
                                          "gateway (service lane = 'uds' on this host, or lane_uds_dir)")
        else:
            log.info("model %s: no trip lane from the service; using the stream channel", self.name)

    def lane_health(self) -> dict[str, Any] | None:
        """The trip lane as it is now (:meth:`pgw.wire.lane.LaneComputeClient.lane_health`: state, reason,
        counters), or ``None`` when this runtime has no such lane client."""
        fn = getattr(self._f2_provider if self.fused2 else self.client, "lane_health", None)
        if not callable(fn):
            return None
        try:
            return dict(fn())
        except Exception as exc:  # pragma: no cover - status never fails
            log.debug("lane health unavailable: %r", exc)
            return None

    def lane_now(self) -> str:
        """:attr:`lane_state` as it is now: a lane that was ``open`` at start-up and has since been lost (or does
        not serve the trips) is ``down`` until it is re-established."""
        if self.lane_state != "open":
            return self.lane_state
        h = self.lane_health()
        return "down" if h is not None and h.get("state") in ("down", "not_serving") else self.lane_state

    async def _open_fused2_lane(self, client: Any) -> None:
        """fused2: a lane ticket for the fused2 lane fingerprint and the native channel to it (no fallback: pair
        items ride the lane only). A service serving other weights is a permanent error; a missing lane is
        retried in the background (the model stays ``connecting``)."""
        from pgw.gateway.fused2 import connect_fused2_lane, open_fused2_ticket

        c = self.config
        transports = ("tcp",) if c.lane == "tls" else ("uds",)
        try:
            ticket = await open_fused2_ticket(client, self.fingerprint, self.ring, self._f2_weights,
                                              transports=transports)
            prov = await asyncio.to_thread(
                connect_fused2_lane, ticket, self._f2_weights, self.ring, client_config=client.config,
                base_url=c.service_url or "", uds_dir=str(c.lane_uds_dir) if c.lane_uds_dir is not None else None,
                tcp_ports=self._f2_tcp_ports, timeout_s=c.service_timeout_s)
        except ConfigError:
            await _aclose(client)
            raise
        except BaseException as exc:
            await _aclose(client)
            self.lane_state = "unavailable"
            if isinstance(exc, ServiceUnavailableError):
                raise
            raise ServiceUnavailableError(f"schedule = 'fused2' needs the service's fused2 lane entry and trip lane "
                                          f"({getattr(exc, 'message', None) or type(exc).__name__})") from exc
        self._f2_provider = prov
        self.lane_state = "open"
        loop = asyncio.get_running_loop()

        def reopen() -> Any:
            """A new ticket and channel for the same fused2 lane model (after a provider restart or a reset
            connection); called on the thread that is about to send a trip, never on the event loop."""
            try:
                on_loop = asyncio.get_running_loop() is loop
            except RuntimeError:
                on_loop = False
            if on_loop or loop.is_closed():
                raise ServiceUnavailableError("the fused lane cannot be re-established from the event loop")
            # the item names and shapes: the gateway's weight-free tables once the public weights were released
            w = self._f2_weights if self._f2_weights is not None else self._f2_tables
            fut = asyncio.run_coroutine_threadsafe(
                open_fused2_ticket(client, self.fingerprint, self.ring, w, transports=transports), loop)
            try:
                tk = fut.result(timeout=float(c.service_timeout_s) + 5.0)
            except BaseException:
                fut.cancel()
                raise
            return connect_fused2_lane(
                tk, w, self.ring, client_config=client.config, base_url=c.service_url or "",
                uds_dir=str(c.lane_uds_dir) if c.lane_uds_dir is not None else None,
                tcp_ports=self._f2_tcp_ports, timeout_s=c.service_timeout_s)

        prov.reopen = reopen
        transport = "tcp" if c.lane == "tls" else ("shm" if getattr(prov.ch, "transport", "") == "shm" else "uds")
        self.fused2_info.update({"lane_transport": transport, "lane_max_rows": int(prov.max_rows)})
        log.info("model %s: fused2 lane open (%s, %d items, up to %d rows per trip)", self.name, transport,
                 len(ticket["linears"]), prov.max_rows)

    async def _connect_loop(self) -> None:
        """Background reconnect with exponential back-off until connected or permanently failed."""
        delay = 1.0
        while True:
            await asyncio.sleep(delay * random.uniform(0.8, 1.2))  # noqa: S311 - jitter only
            delay = min(delay * 2, self.settings.connect_retry_max_s)
            prepared = self._prepared
            if prepared is None:
                return
            t0 = time.perf_counter()
            try:
                client, models = await self._connect()
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if self._transient(exc):
                    self.last_error = getattr(exc, "message", None) or type(exc).__name__
                    log.info("model %s: compute service still unreachable (%s)", self.name, self.last_error)
                    continue
                log.error("model %s: permanent start-up failure: %s", self.name,
                          getattr(exc, "message", type(exc).__name__))
                self._prepared = None
                self._close_pack(prepared[0])
                self._fail(exc)
                return
            async with self._lock:
                if self._prepared is not prepared:  # stopped meanwhile
                    await _aclose(client)
                    return
                self._prepared = None
                try:
                    await self._finish_masked(prepared[0], prepared[1], client, models)
                except BaseException as exc:
                    self._close_pack(prepared[0])
                    self._fail(exc)
                    log.error("model %s: start-up failed after connecting: %s", self.name, self.last_error)
                    return
                self._mark_started(t0)
                log.info("model %s connected after %d attempts", self.name, self.connect_attempts)
                return

    def _prime_check_auto(self, backend: Any) -> bool:
        """``prime_check`` unset (auto): accept p31 check segments iff the backend already runs the TripEngine
        (the trip lane, or ``PGW_TRIP_ENGINE``; the prime check runs there only, so auto never changes the
        gateway's code path), the native kernels have the prime output half, the ring is at most 32 bits (a
        multiple of 8) and the model makes no padded (fixed-structure) calls, which refuse prime extents.
        Encrypted factories write p31 by default."""
        from pgw.core.native import native_available

        c = self.config
        on = (bool(getattr(backend, "trip_engine", False)) and native_available("trip_prime_output")
              and self.ring.k <= 32 and self.ring.k % 8 == 0 and getattr(c, "spec_rows", None) is None
              and getattr(c, "spec_mask_rows", None) is None)
        log.info("model %s: prime-field (p31) check segments %s (prime_check auto)", self.name,
                 "accepted" if on else "refused")
        return on

    @staticmethod
    def _close_pack(pack: Any) -> None:
        close = getattr(pack, "close", None)
        if close is not None:
            with contextlib.suppress(Exception):
                close()

    async def _finish_masked(self, pack: Any, tokenizer: ChatTokenizer, client: Any, models: Any) -> None:
        try:
            info = getattr(client, "model", None)
            max_rows = int(getattr(info, "max_rows_per_item", 8192) or 8192)
            self.service_info = {
                "server": getattr(models, "server", ""),
                "origin": "{}://{}:{}".format(*origin_of(self.config.service_url or "")),
                "max_rows_per_item": max_rows,
            }
            self.noise_monitor = self._build_noise_monitor()
            self.client = _InstrumentedClient(client, self.metrics, self.name, self.breaker)
            self._retries_seen = 0
            if self.fused2:
                await self._finish_fused2_masked(pack, tokenizer)
                return
            self.backend = MaskedBackend(
                pack, None, self.client, self.ring, self.fingerprint,
                freivalds_rate=self.config.freivalds_rate,
                noise_monitor=self.noise_monitor,
                max_rows_per_item=max_rows,
                deadline_ms=self.config.service_deadline_ms,
                on_integrity_failure=self._on_integrity_failure,
                min_soundness_bits=self.settings.min_soundness_bits,
                prime_check=getattr(self.settings, "prime_check", None),
            )
            if getattr(self.settings, "prime_check", None) is None and self._prime_check_auto(self.backend):
                self.backend.prime_check = True  # the TripEngine is on already: same as prime_check=True
            await self._warm_weight_norms()
            await self._configure_local_linears()
            await asyncio.to_thread(self._require_mask_linears)
            avail = await asyncio.to_thread(self._available_slots)
            if avail == 0:
                log.warning("no mask slots available for model %s (%s %s)",
                            self.name, short_fingerprint(self.fingerprint), self.ring.name)
            yfile = os.environ.get(factory_yield.ENV_FILE)
            if yfile and getattr(self, "_factory_yield", None) is None:  # opt-in (pgw.core.factory_yield)
                self._factory_yield: factory_yield.YieldWriter | None = factory_yield.YieldWriter(
                    yfile, self._available_slots).start()
            await asyncio.to_thread(self._check_mask_cache_budget)
            self._finish_engine(pack, tokenizer)
        except BaseException:
            if self.client is not None:
                await _aclose(self.client)
                self.client = None
            else:
                await _aclose(client)
            raise

    async def _finish_fused2_masked(self, pack: Any, tokenizer: ChatTokenizer) -> None:
        """fused2: :class:`pgw.engine.fused2.Fused2MaskedBackend` over the lane provider, masks from the store's
        fused2 pair-mask segments (per request), the gateway's noise monitor on every outbound payload."""
        from pgw.engine.fused2 import Fused2MaskedBackend

        self.backend = Fused2MaskedBackend(self.ring, self._f2_provider, None, weights=self._f2_tables,
                                           noise_monitor=self.noise_monitor,
                                           on_integrity_failure=self._on_integrity_failure)
        await asyncio.to_thread(self._require_mask_linears)
        avail = await asyncio.to_thread(self._available_slots)
        if avail == 0:
            log.warning("no fused2 mask slots available for model %s (%s %s): run the factory with schedule = "
                        "'fused2'", self.name, short_fingerprint(self.fingerprint), self.ring.name)
        yfile = os.environ.get(factory_yield.ENV_FILE)
        if yfile and getattr(self, "_factory_yield", None) is None:
            self._factory_yield = factory_yield.YieldWriter(yfile, self._available_slots).start()
        await asyncio.to_thread(self._check_mask_cache_budget)
        self._finish_engine(pack, tokenizer)

    def _prepare_fused2(self, pack: Any) -> None:
        """fused2 start-up (worker thread): public weights from the verified pack, the lane fingerprint they bind
        (the store inventory key and the lane model), and the weight-free tables the engine uses."""
        from pgw.engine.fused2_masks import gateway_tables
        from pgw.gateway.fused2 import load_fused2_weights
        from pgw.wire.fused2_items import fused2_fingerprint

        c = self.config
        if c.fused2_tables_path is not None:  # precomputed, pinned tables: the int8 pack is never opened
            w = self._pinned_fused2_tables(pack)
        else:
            w = load_fused2_weights(pack, self.config)
            self.fingerprint = fused2_fingerprint(w, self.ring)
            self._f2_weights = w
            self._f2_tables = gateway_tables(w, keep_qkv0=bool(c.fused2_local_qkv0))
        head = w.head is not None
        variant = getattr(w, "variant", None)
        if variant is not None:  # a model variant (hybrid schedule): 1 trip per converted layer
            trips = int(w.trips_per_pass(local_qkv0=bool(c.fused2_local_qkv0)))
        else:
            trips = 2 * int(w.num_layers) + 1 - int(bool(c.fused2_local_qkv0))
        self.fused2_info = {"lane_fingerprint": self.fingerprint, "base_fingerprint": pack.fingerprint,
                            "ring": self.ring.name, "trips_per_token": trips, "head_fold": head,
                            "local_qkv0": bool(c.fused2_local_qkv0),
                            "weights": (str(c.fused2_weights_path) if c.fused2_weights_path is not None
                                        else f"derived from the pack (migration {c.fused2_migrate_bits} bits)"),
                            "migrated": bool(getattr(w, "migrated", False))}
        if variant is not None:
            self.fused2_info.update({"variant": variant.name, "variant_fingerprint": variant.fingerprint,
                                     "variant_converted_layers": len(variant.parallel), "variant_label": variant.label})

    def _pinned_fused2_tables(self, pack: Any) -> Any:
        """fused2 tables from ``fused2_tables_path`` (SHA-256 and header checked; a mismatch fails start-up)."""
        from pgw.gateway.fused2_tables import load_gateway_tables, tables_header

        c = self.config
        vfp = c.fused2_variant_fingerprint if c.fused2_variant_path is not None else None
        if c.fused2_variant_path is not None:  # the variant's own pin, as the derivation checks it
            from pgw.modelpack.variant import load_variant

            v, _ = load_variant(c.fused2_variant_path, base_fingerprint=str(pack.fingerprint),
                                expected_fingerprint=vfp)
            vfp = v.fingerprint
        hdr = tables_header(base_fingerprint=str(pack.fingerprint), variant_fingerprint=vfp, ring=self.ring,
                            bits=int(c.fused2_migrate_bits), head=c.head_mode == "provider_int8",
                            local_qkv0=bool(c.fused2_local_qkv0))
        t0 = time.perf_counter()
        assert c.fused2_tables_path is not None
        tab, lane_fp = load_gateway_tables(c.fused2_tables_path, sha256=str(c.fused2_tables_sha256), expected=hdr)
        log.info("model %s: pinned fused2 gateway tables %s loaded in %.2f s (no int8 pack)", self.name,
                 lane_fp[:12], time.perf_counter() - t0)
        self.fingerprint = lane_fp
        self._f2_weights = tab  # item names and shapes for the lane ticket; no int8 matrix
        self._f2_tables = tab
        return tab

    def mask_linears_needed(self) -> list[str]:
        """Linears this model's reservations must cover: every linear it may send to the service. A kind
        is left out only when the backend computes it locally on every step (a local kind with
        ``local_max_rows`` set still goes to the service for large steps). Public configuration only."""
        if self.fused2:  # every fused2 linear, in pass order (the segment header order)
            from pgw.engine.fused2_store import fused2_reservation_keys

            return fused2_reservation_keys(self._f2_tables)
        be = self.backend
        specs = list(be.pack.linear_specs())
        is_local = getattr(be, "local_linear", None)
        if not callable(is_local) or getattr(be, "local_max_rows", None) is not None:
            return [s.id.key for s in specs]
        return [s.id.key for s in specs if not is_local(s.id)]

    def _require_mask_linears(self) -> None:
        """Declare :meth:`mask_linears_needed` to the disk mask store (``MaskStore.require_linears``): segments
        lacking one of them (from a factory with ``skip_linear_kinds``) are retired, never reserved."""
        store = self.mask_store
        if store is not None and not callable(getattr(store, "require_linears", None)):
            store = getattr(store, "store", None)  # TieredMaskSource: the disk store behind the rings
        fn = getattr(store, "require_linears", None)
        if not callable(fn):
            return
        needed = self.mask_linears_needed()
        retired = fn(self.fingerprint, self.ring, needed)
        total = len(needed) if self.fused2 else len(list(self.backend.pack.linear_specs()))
        log.info("model %s: reservations need masks for %d of %d linears%s", self.name, len(needed), total,
                 f"; retired {retired} segment(s) lacking some of them" if retired else "")

    async def _configure_local_linears(self) -> None:
        """``local_linears``: decide once, at start-up, which linears the gateway computes itself.

        ``auto`` compares the calibrated local cost with ``local_rtt_ms`` or, without it, the median of a
        few start-up round trips made of mask-free dummy calls (uniform random payloads on the real code
        path; the service sees content-free 1-row calls at start-up only, and no mask is used).
        """
        mode = self.config.local_linears
        configure = getattr(self.backend, "configure_local_linears", None)
        if mode == "off" or not callable(configure):
            return
        rtt_s: float | None = None
        if self.config.local_max_rows is not None and hasattr(self.backend, "local_max_rows"):
            self.backend.local_max_rows = int(self.config.local_max_rows)
        if mode in ("auto", "auto_kinds"):
            if self.config.local_rtt_ms is not None:
                rtt_s = self.config.local_rtt_ms / 1e3
            else:
                rtt_s = await asyncio.to_thread(self._measure_rtt)
            self.measured_rtt_s = rtt_s
        kinds = await asyncio.to_thread(configure, mode, rtt_s=rtt_s, device=self.config.local_linears_device)
        policy = dict(getattr(self.backend, "local_policy", {}) or {})
        rtt = f"{rtt_s * 1e3:.3f} ms" if rtt_s is not None else "not measured"
        log.info("model %s: local linears %s -> %s (%s; start-up round trip %s over %s)", self.name, mode,
                 ", ".join(sorted(kinds)) or "none", policy.get("reason", "fixed"), rtt,
                 network_path(self.config.service_url))

    def _measure_rtt(self, trips: int = 7) -> float | None:
        """Median round trip of ``trips`` mask-free 1-row dummy calls (after one warm-up); None on failure."""
        import torch

        from pgw.core.types import LinearId, LinearKind
        from pgw.engine.backends import DUMMY, LinearCall

        backend = self.backend
        try:
            spec = next(s for s in backend.pack.linear_specs() if s.id == LinearId(0, LinearKind.QKV))
            call = LinearCall(spec.id, torch.zeros(1, spec.in_features), None, {DUMMY: True})
            backend.forward_many([call])
            times = []
            for _ in range(trips):
                t0 = time.perf_counter()
                backend.forward_many([call])
                times.append(time.perf_counter() - t0)
        except Exception as exc:  # no measurement: 'auto' then keeps every linear remote
            log.warning("model %s: round-trip measurement failed (%s); local linears stay off", self.name,
                        type(exc).__name__)
            return None
        return sorted(times)[len(times) // 2]

    async def _warm_weight_norms(self) -> None:
        """Compute every linear's weight norm before the model reports ready (plan interface C1).

        Without this the first masked request reads all int8 weights (gigabytes at 7B) to find them.
        Runs once, in a worker thread, only at start-up; a backend without the hook is left as is.
        """
        warm = getattr(self.backend, "warm_weight_norms", None)
        if not callable(warm):
            return
        t0 = time.perf_counter()
        await asyncio.to_thread(warm)
        log.info("model %s: weight norms ready in %.1f s", self.name, time.perf_counter() - t0)

    def _finish_local(self, pack: Any, tokenizer: ChatTokenizer) -> None:
        if self.mode == "plain" and self.fused2:  # the fused2 plaintext reference (exact integers, full weights)
            from pgw.engine.fused2 import Fused2PlainBackend

            log.warning("model %s runs in DEV mode 'plain' (local fused2 reference, no compute service)", self.name)
            self.backend = Fused2PlainBackend(self.ring)
            self._f2_tables = self._f2_weights
        elif self.mode == "plain":
            log.warning("model %s runs in DEV mode 'plain' (local compute, no compute service)", self.name)
            self.backend = PlainBackend(pack, self.ring, device=self.config.device)
        else:
            log.warning("model %s runs in DEV mode 'float' (local float compute)", self.name)
            self.backend = FloatBackend(pack, self.ring, device=self.config.device)
        self._finish_engine(pack, tokenizer)

    def _finish_engine(self, pack: Any, tokenizer: ChatTokenizer) -> None:
        c = self.config
        if self.fused2 and c.head_mode == "provider_int8":
            # the folded head (the last trip's second stage) gives every logit: the float head is never read, so it
            # is never loaded (2.18 GB of float32 at 7B, then 1.09 GB of bfloat16 held)
            from pgw.gateway.fused2 import NoFloatHeadPack

            pack = NoFloatHeadPack(pack)
        self.model = TransformerModel(pack, self.backend, device=c.device)
        self.model.inline_max_rows = c.inline_max_rows
        self.model.kv_cache_mode = c.kv_cache  # "int8": opt-in, not bit-exact (pgw.engine.kv_cache.QuantKVCache)
        if os.environ.get("PGW_PREFILL_PROFILE", "").strip() == "1":  # prompt-pass timings (gateway-local)
            self.model.prefill_profile = {}
        head_dev = os.environ.get("PGW_LM_HEAD_DEVICE", "").strip().lower() or c.lm_head_device
        if c.head_mode == "provider_int8" and self.fused2:  # the folded head: the last trip's second stage
            self.lm_head_policy = {"device": "provider_fused2_folded", "fingerprint": self.fingerprint,
                                   "base_fingerprint": getattr(self, "base_fingerprint", None)}
        elif c.head_mode == "provider_int8":  # the masked LM head: one more masked call per pass, no float head
            from pgw.engine.masked_head import enable_masked_head

            head = enable_masked_head(self.model)
            self.lm_head_policy = {"device": "provider_int8", "linear": head.lid.key,
                                   "fingerprint": self.fingerprint,
                                   "base_fingerprint": getattr(self, "base_fingerprint", None)}
        elif head_dev not in ("", "cpu"):
            from pgw.engine.lm_head_gpu import enable_gpu_lm_head

            self.lm_head_policy = enable_gpu_lm_head(self.model, head_dev)
        else:
            self.lm_head_policy = {"device": "cpu"}
        if c.batch_lm_head is not None:
            self.model.batch_lm_head = c.batch_lm_head
        if getattr(self.backend, "trip_engine", False):
            # the TripEngine prepares/finishes each prefill block on its native pool: quarters overlap better
            # than halves (rows are independent and masks are taken in row order: same bits)
            self.model.pipeline_blocks = max(2, int(getattr(self.backend, "pipeline_blocks", 2)))
        pb = os.environ.get("PGW_PIPELINE_BLOCKS", "").strip()
        if pb.isdigit() and int(pb) >= 1:  # prompt trips: blocks per round trip (1 = no split; a public, fixed setting)
            if int(pb) == 1:
                self.model.pipeline_min_rows = 0
            else:
                self.model.pipeline_blocks = int(pb)
        pl = os.environ.get("PGW_PROMPT_LANE", "").strip().lower()
        if pl not in ("0", "false", "no", "off"):
            # long prompt trips in blocks the trip lane takes (a public, fixed setting; the same rows and bytes).
            # On by default (PGW_PROMPT_LANE=0 turns it off; live, 7B, 3,999 prompt rows, c7i.8xlarge beside an
            # L40S, 2026-12-03: the prompt pass 179 s -> 99 s): 1 = blocks of the lane's capacity, a larger number
            # = blocks of at most that many rows. Without a lane that takes such blocks nothing changes.
            self.model.pipeline_lane = int(pl) if pl.isdigit() else 1
        if c.lane != "off" and os.environ.get("PGW_SYNC_DECODE", "").strip() == "":
            # decode passes on the plaintext thread when the backend says a trip is fast (lane + TripEngine)
            self.model.sync_decode = True
        # default 1 (an explicit model setting wins; without one, PGW_FLOAT_THREADS as the model applied it)
        if "float_ops" in c.model_fields_set:  # an explicit setting wins over PGW_FLOAT_OPS (read by the model)
            self.model.set_float_ops(c.float_ops)
        if c.prefill_chunk_rows is not None:  # an explicit setting wins over PGW_PREFILL_CHUNK_ROWS
            self.model.prefill_chunk_rows = int(c.prefill_chunk_rows)
        if getattr(self.settings, "mask_prompt_stream", False) and getattr(
                self.settings, "mask_prompt_stream_on_demand", False):
            # only the prompts whose masks are not in stock at admission run chunked (_reserve_incremental)
            self.model.prefill_chunk_demand = True
        if self.fused2:
            self._enable_fused2_engine()
        env_set = os.environ.get("PGW_FLOAT_THREADS", "").strip() != "" and "float_threads" not in c.model_fields_set
        if (c.float_threads is not None and not env_set
                and getattr(getattr(self.model, "device", None), "type", "cpu") == "cpu"):
            self.model.enable_float_threads(c.float_threads)  # self-checked: stays off if the bits differ
        self.draft_model = self._load_draft()
        spec: dict[str, Any] = {}
        if c.spec_rows is not None:
            spec = {"spec_rows": c.spec_rows, "spec_strict": c.spec_strict_passes,
                    "spec_mask_rows": c.spec_mask_rows, "spec_mask_credit": c.spec_mask_credit,
                    "spec_tree": c.spec_tree}
            if c.spec_pipeline_steps is not None and self.draft_model is not None:
                from pgw.engine.generate import PipelinedDrafter

                spec["drafter"] = PipelinedDrafter(
                    self.draft_model, post_steps=c.spec_pipeline_steps,
                    target_vocab=getattr(self.model.arch, "vocab_size", None))
            elif c.draft_head_path is not None and not c.spec_engine:
                spec["drafter"] = self._load_draft_head()
            source = None
            if c.draft_gguf_path is not None:
                source = self._load_draft_gguf()
            if self.draft_source_factory is not None:
                source = self.draft_source_factory(c)
            if source is not None:
                from pgw.engine.draft_source import SourceDrafter

                spec["drafter"] = SourceDrafter(source, target_vocab=getattr(self.model.arch, "vocab_size", None))
            if c.spec_engine:  # every source that is set, merged per tree node (pgw.engine.spec_engine)
                from pgw.engine.generate import BuiltinDrafter
                from pgw.engine.spec_engine import LayeredDrafter

                tv = getattr(self.model.arch, "vocab_size", None)
                chain = spec.pop("drafter", None)
                if chain is None and self.draft_model is not None:
                    chain = BuiltinDrafter(self.draft_model, target_vocab=tv)
                if c.spec_draft_ahead and chain is not None:  # its steps run while the pass is in flight
                    from pgw.engine.draft_ahead import AheadDrafter

                    chain = AheadDrafter(chain, target_vocab=tv)
                dhead = self._load_draft_head(lookup=False) if c.draft_head_path is not None else None
                spec["drafter"] = LayeredDrafter(dhead, chain, lookup=int(c.spec_lookup),
                                                 lookup_min_n=1,  # the calibration ranks short matches low
                                                 target_vocab=tv)
                spec["spec_tree"] = None
                log.info("model %s: speculation engine (sources: %s; %d rows per pass)", self.name,
                         ", ".join(n for n, on in (("lookup", c.spec_lookup > 0), ("draft head", dhead is not None),
                                                   ("draft model", chain is not None and not c.spec_draft_ahead),
                                                   ("draft model, drafting during the pass",
                                                    chain is not None and c.spec_draft_ahead)) if on), c.spec_rows)
        #: the pipelined drafter (``spec_pipeline_steps``), for its counters in the admin speed status
        self.spec_drafter = spec.get("drafter")
        self.generator = Generator(
            self.model, tokenizer, max_batch=c.max_concurrent_sessions, batching=True,
            draft=self.draft_model, spec_tokens=c.spec_tokens, lookup=0 if c.spec_engine else c.spec_lookup,
            lookup_min_n=c.spec_lookup_min_n,
            spec_min_tokens=c.spec_min_tokens, draft_confidence=c.spec_confidence,
            spec_max_batch=c.spec_max_batch,  # plan interface C3 (per-model GatewayModelConfig)
            pingpong=c.engine_pingpong, pingpong_min_sessions=c.engine_pingpong_min_sessions,
            **spec,
        )
        if c.prefix_cache == "conversation":
            ok, why = self.generator.prefix_reuse_supported()
            if not ok:
                raise ConfigError(f"model {self.name!r}: prefix_cache = 'conversation' is not exact here: {why}")
            if self.prefix_cache is not None:
                self.prefix_cache.close()
            if self.prefix_cache_factory is not None:
                self.prefix_cache = self.prefix_cache_factory(c)
            else:
                self.prefix_cache = ConversationPrefixCache(
                    max_bytes=int(c.prefix_cache_max_mb * (1 << 20)), ttl_s=c.prefix_cache_ttl_s,
                    max_entries=c.prefix_cache_max_entries)
        self.tokenizer = tokenizer
        self.pack = pack

    def _enable_fused2_engine(self) -> None:
        """Install the fused2 schedule (and, masked, the native decode driver per ``fused2_decode_native``). The
        full weights are dropped here: the engine holds the weight-free tables (the plain dev mode: the full
        weights, its reference products need them)."""
        from pgw.engine.fused2 import enable_fused2
        from pgw.engine.model import NativeFloatOps

        c = self.config
        if self.model is None:
            raise ConfigError("fused2: no engine")
        if not isinstance(self.model.float_ops, NativeFloatOps):
            self.model.set_float_ops("native")
        if callable(getattr(self._f2_tables, "trip_plan", None)):  # a model variant: the hybrid schedule
            from pgw.engine.fused_parallel import enable_fused_hybrid

            enable_fused_hybrid(self.model, self._f2_tables, self.ring, head_fold=self._f2_tables.head is not None,
                                local_qkv0=bool(c.fused2_local_qkv0))
        else:
            enable_fused2(self.model, self._f2_tables, self.ring, head_fold=self._f2_tables.head is not None,
                          local_qkv0=bool(c.fused2_local_qkv0))
        native = False
        if self.mode == "masked" and c.fused2_decode_native != "off":
            from pgw.core.native import fast

            if fast is not None and hasattr(fast, "Fused2Driver"):
                from pgw.engine.fused2_native import enable_fused2_native

                try:
                    enable_fused2_native(self.model)
                    native = True
                except ConfigError as exc:
                    if c.fused2_decode_native == "on":
                        raise
                    log.warning("model %s: native fused2 driver unavailable (%s); Python fused2 path", self.name,
                                exc.message)
            elif c.fused2_decode_native == "on":
                raise ConfigError(f"model {self.name!r}: fused2_decode_native = 'on' but pgw_fast has no Fused2Driver")
        self.fused2_info["native_decode"] = native
        self._f2_weights = None  # the full public weights (int8 matrices) are not kept on the gateway

    def _load_draft_gguf(self) -> Any:
        """The llama.cpp draft (``draft_backend = 'llamacpp'``): the pinned GGUF on this machine's CPU, plaintext,
        never sent anywhere. Fails at start-up (missing llama-cpp-python, a file that is not the pinned one, a
        spec_tree it cannot draft)."""
        from pgw.engine.draft_source import LlamaCppDraftSource, branch_shape

        c = self.config
        width = 1
        if c.spec_tree is not None:
            width = 1 + max(b for b, _ in branch_shape([(int(p), int(r)) for p, r in c.spec_tree]))
        from pgw.engine.draft_llamacpp import draft_cpus, draft_threads

        # PGW_DRAFT_THREADS / PGW_DRAFT_CPUS: the draft model on its own cores (not the mask factory's)
        threads = draft_threads(max(1, min(4, (os.cpu_count() or 2) // 2)))
        src = LlamaCppDraftSource.from_file(c.draft_gguf_path, n_threads=threads, n_ctx=4096, tree_width=width,
                                            vocab_limit=getattr(getattr(self.model, "arch", None), "vocab_size", None))
        cpus = draft_cpus()
        log.info("model %s: strict speculation with the llama.cpp draft %s (%d threads%s)", self.name,
                 getattr(c.draft_gguf_path, "name", c.draft_gguf_path), threads,
                 f", CPUs {','.join(map(str, cpus))}" if cpus else "")
        return src

    def _load_draft_head(self, lookup: bool = True) -> Any:
        """The target-feature draft head (``draft_backend = 'feature_head'``): plaintext, local to the gateway;
        it reads the target's final hidden state the gateway computes anyway and the embedding table it holds
        for the embedding lookup. int8 weights on the native kernel when available (else float32)."""
        import torch

        from pgw.engine.generate import FeatureHeadDrafter

        path = self.config.draft_head_path
        model = self.model
        assert model is not None  # the draft head is loaded after the model
        emb = model.embed_tokens
        head = FeatureHeadDrafter.from_file(
            path, emb if emb.dtype == torch.float32 else emb.to(torch.float32),
            target_vocab=getattr(model.arch, "vocab_size", None), kernel="auto", ring=self.ring,
            lookup=int(self.config.spec_lookup) if lookup else 0,
            lookup_min_n=int(self.config.spec_lookup_min_n))
        log.info("model %s: strict speculation with draft head %s (%s kernel, %.1f MB per draft step int8)",
                 self.name, path, head.kernel, head.nbytes_per_step() / 1e6)
        return head

    def _load_draft(self) -> TransformerModel | None:
        """The speculative-decoding draft model: plaintext, local to the gateway (never sent anywhere)."""
        path = self.config.draft_pack_path
        if path is None or self.config.spec_tokens == 0:
            return None
        from pgw.modelpack import ModelPack

        dpack = ModelPack.open(path, verify=self.settings.pack_verify)
        # Approximate compute is fine: the draft only proposes tokens, the masked target decides every one.
        # CPU: weight-only int8 when it measures faster here than float32 (CPU-dependent); GPU: float16.
        dev = self.config.draft_device or self.config.device
        import torch

        kind = "float32"
        on_cpu = torch.device(dev).type == "cpu"
        choice = self.config.draft_backend
        # the draft's own quantizer ring: the target's, except on fused2 (a capped K56 ring built for exact pair
        # trips; the draft is plain local compute whose output only picks proposals)
        ring = self.ring
        if self.fused2:
            from pgw.core import DEFAULT_RING

            ring = DEFAULT_RING
        if on_cpu and choice == "native_int8":
            if not NativeInt8DraftBackend.available():
                raise ConfigError(f"model {self.name!r}: draft_backend='native_int8' needs pgw_fast with "
                                  "local_linear_into")
            nbe = NativeInt8DraftBackend(dpack, ring)
            nbe.preload()  # int8 weights resident (1 byte per weight), loaded once at start-up
            draft = TransformerModel(dpack, nbe, device=dev)
            draft.lm_head_fn = native_int8_lm_head(draft.lm_head, ring)
            from pgw.engine.model import native_float_available

            if native_float_available():  # the draft's float ops on the native path (cheaper per step)
                draft.set_float_ops("native")
            kind = "native int8"
        elif on_cpu and choice == "float":
            draft = TransformerModel(dpack, FloatBackend(dpack, ring, device=dev, batch_rows=True), device=dev)
        elif on_cpu and (choice == "torch_int8" or (choice == "auto" and Int8DraftBackend.available()
                                                    and Int8DraftBackend.faster_than_float(dpack))):
            draft = TransformerModel(dpack, Int8DraftBackend(dpack, ring), device=dev)
            draft.lm_head_fn = int8_lm_head(draft.lm_head)
            kind = "int8"
        elif torch.device(dev).type == "cuda":
            draft = TransformerModel(dpack, FloatBackend(dpack, ring, device=dev, dtype=torch.float16,
                                                         batch_rows=True), device=dev, dtype=torch.float16)
            w16 = draft.lm_head.to(torch.float16)
            draft.lm_head = w16  # drop the float32 copy (GPU memory next to the target's service)
            draft.lm_head_fn = lambda h: (h.to(torch.float16) @ w16.t()).to(torch.float32)
            kind = "float16"
        else:
            draft = TransformerModel(dpack, FloatBackend(dpack, ring, device=dev, batch_rows=True), device=dev)
        log.info("model %s: speculative decoding with draft %s (%s on %s, %d-%d tokens per step)", self.name,
                 getattr(dpack, "name", path), kind, dev, self.config.spec_min_tokens, self.config.spec_tokens)
        return draft

    @property
    def spec_factor(self) -> float:
        """Mask rows per generated token in the worst case (1 without speculation)."""
        speculating = (self.draft_model is not None or self.config.spec_lookup > 0) and self.config.spec_tokens > 0
        return min(1.0 + self.config.spec_tokens, self.config.spec_row_budget) if speculating else 1

    def mask_cache_estimate(self) -> int:
        """Worst-case decrypted mask bytes cached by ``max_concurrent_sessions`` sessions (0 if unknown)."""
        est = getattr(self.mask_store, "reservation_cache_bytes", None)
        if est is None:
            return 0
        try:
            per_session = int(est(self.fingerprint, self.ring))
        except PGWError:
            return 0
        return per_session * self.config.max_concurrent_sessions

    def _check_mask_cache_budget(self) -> None:
        budget = self.settings.mask_cache_budget_bytes
        if budget <= 0:
            return
        total = self.mask_cache_estimate()
        if total > budget:
            log.warning(
                "model %s: %d concurrent sessions may cache %.2f GB of decrypted masks (segment chunk size), "
                "above mask_cache_budget_bytes=%.2f GB; regenerate segments with the default (byte-sized) "
                "chunks or lower max_concurrent_sessions",
                self.name, self.config.max_concurrent_sessions, total / 1e9, budget / 1e9,
            )

    async def stop(self) -> None:
        """Drain sessions and close connections."""
        task, self._connect_task = self._connect_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        async with self._lock:
            prepared, self._prepared = self._prepared, None
            if prepared is not None:
                self._close_pack(prepared[0])
            if not self.started:
                if self.state != "failed":
                    self.state = "stopped"
                return
            idle = await self.admission.drain(self.settings.drain_timeout_s)
            if not idle:
                log.warning("model %s: %d sessions still active after drain timeout; cancelling",
                            self.name, self.admission.active)
            if self.mask_ledger.shared is not None and idle:
                self.mask_ledger.shared.close()  # nothing of this process is outstanding any more
            if self.generator is not None:
                await self.generator.aclose()
            for s in list(self._sessions):
                await s.close()
            if self.generator is not None:
                await self.generator.wait_closed()
            if self.prefix_cache is not None:
                self.prefix_cache.close()
                self.prefix_cache = None
            if self.model is not None:
                await asyncio.to_thread(self.model.close)
            yw = getattr(self, "_factory_yield", None)
            if yw is not None:
                yw.stop()
                self._factory_yield = None
            backend_close = getattr(self.backend, "close", None)
            if callable(backend_close):  # stops the mask prefetch thread
                backend_close()
            if self._f2_provider is not None:  # fused2 lane channel; the native driver's check-vector copies
                nd = getattr(self.backend, "native_decode", None)
                if nd is not None:
                    nd.wipe_checks()
                with contextlib.suppress(Exception):
                    self._f2_provider.close()
                self._f2_provider = None
            if self.client is not None:
                await _aclose(self.client)
                self.client = None
            if self.pack is not None and hasattr(self.pack, "close"):
                self.pack.close()
            self.started = False
            self.state = "stopped"
            log.info("model runtime stopped", extra={"model": self.name})

    # ---- requests ---------------------------------------------------------------------------------
    def _available_slots(self) -> int:
        if self.mask_store is None:
            return 0
        try:
            return int(sum(i.slots_available for i in self.mask_store.inventory(self.fingerprint, self.ring)))
        except PGWError:
            log.exception("mask inventory query failed")
            return 0

    def noise_alarm(self) -> bool:
        """Whether the outbound-noise monitor currently alarms."""
        if self.noise_monitor is None:
            return False
        try:
            alarm = bool(self.noise_monitor.report().alarm)
        except Exception:  # pragma: no cover - defensive
            log.exception("noise monitor report failed")
            return self.settings.noise_monitor_fail_closed
        self._noise_gauge.labels(model=self.name).set(1.0 if alarm else 0.0)
        return alarm

    def check_available(self) -> None:
        """Raise if the model cannot take masked traffic now (fail closed)."""
        if not self.started:
            if self.state == "connecting":
                raise ServiceUnavailableError(
                    f"model {self.name!r} is waiting for the compute service",
                    details={"retry_after_s": 5.0, "model": self.name},
                )
            raise ServiceUnavailableError(f"model {self.name!r} is not running", details={"retry_after_s": 5.0})
        if self.mode != "masked":
            return
        self.breaker.check()
        if self.noise_alarm() and self.settings.noise_monitor_fail_closed:
            raise NoiseAlarmError(
                "outbound-noise monitor alarm: masked traffic blocked until an admin reset",
                details={"model": self.name},
            )

    def encode_chat(self, messages: Sequence[dict[str, Any]]) -> list[int]:
        """Chat messages -> prompt ids with the model's chat template."""
        if self.tokenizer is None:
            self.check_available()
            raise ServiceUnavailableError(f"model {self.name!r} is not running", details={"retry_after_s": 5.0})
        try:
            return self.tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        except ConfigError as exc:
            raise InvalidRequestError(f"cannot apply the chat template: {exc.message}") from exc

    def encode_text(self, text: str) -> list[int]:
        """Completion prompt -> ids."""
        if self.tokenizer is None:
            self.check_available()
            raise ServiceUnavailableError(f"model {self.name!r} is not running", details={"retry_after_s": 5.0})
        return self.tokenizer.encode(text, add_special_tokens=True)

    def check_token_ids(self, ids: Sequence[int]) -> list[int]:
        """Validate a token-id prompt against the model vocabulary (``/v1/completions`` token arrays)."""
        vocab = self.vocab_size
        out = [int(t) for t in ids]
        if not out:
            raise InvalidRequestError("prompt is empty")
        bad = next((t for t in out if t < 0 or (vocab is not None and t >= vocab)), None)
        if bad is not None:
            raise InvalidRequestError(
                f"token id {bad} is outside the vocabulary [0, {vocab})", details={"token_id": bad}
            )
        return out

    @property
    def vocab_size(self) -> int | None:
        """Embedding rows of the model (``None`` while the model is not loaded)."""
        if self.model is not None:
            v = getattr(self.model.arch, "vocab_size", None)
            if v:
                return int(v)
        if self.tokenizer is not None:
            return len(self.tokenizer)
        return None

    def decode_ids(self, ids: Sequence[int]) -> str:
        """Token ids -> text (``echo`` of token-id prompts)."""
        if self.tokenizer is None:
            self.check_available()
            raise ServiceUnavailableError(f"model {self.name!r} is not running", details={"retry_after_s": 5.0})
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def clamp_max_tokens(self, prompt_len: int, requested: int | None) -> int:
        """Validate the prompt length and return the effective ``max_tokens``.

        Raises:
            ShapeError: (``bad_shape``) the prompt is longer than ``max_prompt_tokens`` or leaves
                no room in the model context.
            InvalidRequestError: (``protocol``) empty prompt, or ``max_tokens`` above
                ``max_tokens_limit``. A valid ``max_tokens`` is clamped to the context left.
        """
        if prompt_len <= 0:
            raise InvalidRequestError("prompt is empty")
        if prompt_len > self.settings.max_prompt_tokens:
            raise ShapeError(
                f"prompt has {prompt_len} tokens; the limit is {self.settings.max_prompt_tokens}",
                details={"prompt_tokens": prompt_len},
            )
        room = self.max_context - prompt_len
        if room < 1:
            raise ShapeError(
                f"prompt of {prompt_len} tokens leaves no room in the {self.max_context}-token context",
                details={"prompt_tokens": prompt_len, "max_context": self.max_context},
            )
        want = requested if requested is not None else self.settings.default_max_tokens
        if want > self.settings.max_tokens_limit:
            raise InvalidRequestError(
                f"max_tokens {want} exceeds the limit {self.settings.max_tokens_limit}",
                details={"max_tokens": want},
            )
        return max(1, min(want, room))

    def _release_and_close(self, reservation: Any) -> None:
        """Close a reservation the engine never took: drop the backend's deferred checks of it first."""
        release = getattr(self.backend, "release_session_checks", None)
        if callable(release):
            release(reservation)
        reservation.close()

    async def open_session(
        self, prompt_ids: Sequence[int], params: SamplingParams, *, request_id: str | None = None,
        conversation: str | None = None, prefix_key: str | None = None,
    ) -> ActiveSession:
        """Admit a request and reserve its masks (fails fast with ``mask_exhausted`` before compute)."""
        return (await self.open_sessions([prompt_ids], params, request_id=request_id, conversation=conversation,
                                         prefix_key=prefix_key))[0]

    async def open_sessions(
        self, prompts: Sequence[Sequence[int]], params: SamplingParams, *, request_id: str | None = None,
        conversation: str | None = None, prefix_key: str | None = None,
    ) -> list[ActiveSession]:
        """Admit ``len(prompts)`` sequences atomically, then reserve their masks.

        All admission slots are taken in one step (no hold-and-wait between concurrent
        multi-prompt requests) and masks are reserved only once every slot is held, so a request
        that times out in the queue never burns masks. Each returned session owns one slot.

        ``prefix_key``: the conversation key of KV-prefix reuse (``prefix_cache = "conversation"``; a
        single-prompt request only): the request continues from the key's cached turn when its prompt starts
        with some of that turn's tokens (only the rest is reserved and run), and its own cache is kept for
        the next turn of the key.
        """
        rid = request_id or uuid.uuid4().hex
        t_open = time.perf_counter()
        self.check_available()
        ids_list = [[int(t) for t in p] for p in prompts]
        n = len(ids_list)
        if n == 0:
            raise InvalidRequestError("no prompts")
        queue_s = await self.admission.acquire(n)
        sessions: list[ActiveSession] = []
        released = 0
        try:
            self.check_available()  # state may have changed while queued
            for i, ids in enumerate(ids_list):
                srid = rid if i == 0 else f"{rid}-{i}"
                hit, sink = await self._take_prefix(prefix_key if n == 1 else None, ids)
                reused = hit.length if hit is not None else 0
                reservation, slots = (None, 0)
                if self.mode == "masked":
                    try:
                        reservation, slots = await self._reserve_for(ids, params, srid, reused)
                    except BaseException:
                        if hit is not None:
                            hit.wipe()
                        if sink is not None:
                            sink.discard()
                        raise
                sess = ActiveSession(self, srid, ids, params, reservation, slots, queue_s,
                                     prefix=hit, prefix_sink=sink, prefix_reused=reused)
                if self.config.spec_strict_passes:
                    # a request's follow-up must not overlap its dummy passes; requests without a
                    # conversation key are keyed by their request id (no ordering with other requests)
                    sess.conversation = conversation if conversation is not None else f"request:{srid}"
                sessions.append(sess)
                released += 1  # from now on the session releases its own slot
                self._sessions.add(sess)
        except BaseException:
            for sess in sessions:
                await sess.close()
            if n - released:
                await self.admission.release(n - released)
            raise
        self._active_gauge.labels(model=self.name).set(len(self._sessions))
        prof = getattr(self.model, "prefill_profile", None)
        if prof is not None:  # admission + mask reservation of the last request (gateway-local timing)
            prof["last_open_ms"] = round(1e3 * (time.perf_counter() - t_open), 2)
        return sessions

    async def _take_prefix(self, key: str | None, ids: list[int]) -> tuple[PrefixHit | None, PrefixSink | None]:
        """Conversation KV-prefix reuse: the key's cached prefix of ``ids`` (if any) and a sink for this turn."""
        pc = self.prefix_cache
        if pc is None or not key:
            return None, None
        # a finished turn of this conversation may still be on its way in (strict-mode dummy passes, the
        # session's deferred checks): wait for it rather than recompute the whole prompt
        await pc.wait_settled(key, float(self.config.prefix_cache_wait_s))
        return pc.take(key, ids), pc.sink(key)

    def _mask_extension_slots(self) -> int:
        """Slots of one extension: the window, or (incremental) the chunk. With fixed-row strict speculation the
        chunk is rounded up to a multiple of ``spec_rows``: part boundaries then fall between decode passes (the
        first part ends ``chunk`` rows after the prompt pass), so no pass's call is split at a part boundary."""
        if self.settings.mask_reservation == "incremental":
            chunk = int(self.settings.mask_chunk_slots)
            r = self.config.spec_rows
            if r is not None and self.config.spec_strict_passes:
                chunk = int(r) * -(-chunk // int(r))
            return chunk
        return int(self.settings.mask_window_tokens)

    async def _reserve_incremental(self, rows0: int, need: int, cap: int, rid: str, public: bool) -> tuple[Any, int]:
        """``mask_reservation = "incremental"``: the prompt plus one chunk now, whole chunks later (see
        :class:`pgw.gateway.masks.WindowedReservation`, ``chunked``). Admitted only when the store covers every
        live session's remaining entitlement plus this request's (:class:`EntitlementLedger`); the first part
        is reserved under the same lock, so two admissions never both count the same stock."""
        chunk = self._mask_extension_slots()
        over = getattr(self.settings, "mask_admission", "entitled") == "overcommit"
        # mask_prompt_stream: only the prompt pass's first chunk now, the later ones as their sub-passes start
        stream = self._prompt_stream_rows(rows0) if over and not public else 0
        on_demand = bool(stream) and bool(getattr(self.model, "prefill_chunk_demand", False))
        async with self._ledger_lock:
            shared = self._shared_ledger()
            if shared is not None:  # several processes over one store: hold the cross-process admission lock
                await _acquire_shielded(shared)
            try:
                avail = await asyncio.to_thread(self._available_slots)
                # overcommit: each live request is promised only its next chunk (extensions wait for the factory)
                self.mask_ledger.per_session_cap = chunk if over else None
                if on_demand and avail - self.mask_ledger.outstanding_all() >= rows0 + 2 * chunk:
                    stream = 0  # the stock holds the whole prompt: reserved whole, one pass (not chunked)
                first = (stream or rows0) + chunk  # never clipped to the cap: sizes do not depend on max_tokens
                # plus one spare chunk: the ahead reservation is never stopped by the cap while the answer runs, so
                # whether a background store transaction happens near the end does not depend on max_tokens either
                entitled = chunk_entitlement(first, cap, chunk) + chunk
                required = first + chunk if over else entitled  # what must be in stock for this request to start
                if not self.mask_ledger.admit(avail, required):
                    held = await asyncio.to_thread(self.mask_ledger.outstanding_all)
                    raise MaskExhaustedError(
                        f"not enough mask slots for this request: it can use up to {need} ({rows0} prompt rows + the "
                        f"decode budget), {avail} are available and {held} are promised to running requests. Lower "
                        "max_tokens, or retry when the mask factory has added more (the Masks page shows the stock)",
                        details={"needed": need, "entitled": entitled, "available": avail, "promised": held,
                                 "required": required, "prompt_rows": rows0, "admission":
                                 "overcommit" if over else "entitled", "model": self.name,
                                 # streamed prompt masks: the rows of the prompt's first sub-pass (0: not streamed)
                                 "prompt_stream_rows": int(stream)},
                    )
                res = await _reserve_shielded(self.mask_store, self.fingerprint, self.ring, first, rid,
                                              **self._reserve_kw())
                store, fp, ring = self.mask_store, self.fingerprint, self.ring
                reserve_ext = None if self.fused2 else getattr(store, "reserve_extension", None)
                kw = self._reserve_kw()

                wait_s = float(getattr(self.settings, "mask_extension_wait_s", 0.0)) if over else 0.0
                prompt_wait_s = max(wait_s, float(getattr(self.settings, "mask_prompt_stream_wait_s", 0.0)))
                got = [first]  # slots reserved so far: below rows0, an extension is for a chunk of the prompt pass
                hook = self.mask_wait_hook
                if stream and hook is not None and avail < rows0 + 2 * chunk:
                    hook(rows0 + 2 * chunk)  # the factory should make the rest of the prompt's masks now
                # [prompt rows, slots reserved so far, a chunk is waiting for masks]: what the mask factory's
                # pacing reads (prompt_stream_state); dropped when the prompt's last chunk is reserved or on close
                st: list[Any] = [rows0, first, False, None]
                streams = self._prompt_streams
                key = object()
                if stream:
                    streams[key] = st

                def extend(slots: int) -> Any:  # a background (ahead) thread, or the backend's worker thread
                    in_prompt = bool(stream) and got[0] < rows0
                    give_up = time.monotonic() + (prompt_wait_s if in_prompt else wait_s)
                    delay = 0.01
                    told = 0.0
                    t_wait: float | None = None  # when this extension first found the stock short
                    try:
                        while True:
                            try:
                                if reserve_ext is not None:
                                    part = reserve_ext(fp, ring, slots, session_id=rid)
                                else:
                                    part = store.reserve(fp, ring, slots, session_id=rid, **kw)
                                got[0] += int(slots)
                                if in_prompt:
                                    st[1] = got[0]
                                    self.prompt_stream_taken += int(slots)
                                    if got[0] >= rows0:
                                        streams.pop(key, None)
                                return part
                            except MaskExhaustedError as exc:
                                # overcommit: wait for the factory (bounded), then fail closed as without it
                                now = time.monotonic()
                                if t_wait is None:
                                    t_wait = now
                                if now + delay > give_up:
                                    if not in_prompt:
                                        raise
                                    streams.pop(key, None)
                                    # nothing of this chunk was sent; the request ends here: its masks are burned,
                                    # its KV cache is dropped with it and nothing of it is kept for reuse
                                    raise MaskExhaustedError(
                                        f"the prompt pass ran out of masks: it had masks for {min(got[0], rows0)} of "
                                        f"its {rows0} prompt rows and the mask factory did not supply the next "
                                        f"{int(slots)} mask slots within {prompt_wait_s:.0f} s. The request was "
                                        "stopped (nothing of it is reused). Check that the mask factory is running "
                                        "(the Masks page), then retry",
                                        details={"prompt_rows": rows0, "reserved": got[0], "needed": int(slots),
                                                 "waited_s": prompt_wait_s, "model": self.name,
                                                 "admission": "overcommit", "prompt_stream": True},
                                    ) from exc
                                if in_prompt:
                                    if not st[2]:
                                        st[2] = True
                                        told = 0.0  # the factory is told at once (full rate while a chunk waits)
                                    if hook is not None and now - told >= 5.0:
                                        told = now
                                        hook(rows0 - got[0] + int(slots) + chunk)
                                time.sleep(delay)
                                delay = min(0.2, delay * 1.5)
                    finally:
                        st[2] = False
                        if in_prompt and t_wait is not None:  # a counter of seconds: the bench's and status's
                            self.prompt_stream_wait_s += time.monotonic() - t_wait
                            self.prompt_stream_waits += 1

                w = WindowedReservation(res, extend, cap=entitled, window=chunk, ahead=True, public=public,
                                        chunked=True)
                if stream:
                    w.prompt_stream = True  # type: ignore[attr-defined]  # the engine chunks this prompt's pass
                    st[3] = weakref.ref(w)
                self.mask_ledger.add(w)  # publishes this process's entitlement before the lock is released
            finally:
                if shared is not None:
                    shared.release()
        return w, first

    #: ``mask_prompt_stream``: called with the mask slots a streamed prompt pass still waits for (from the event
    #: loop at admission, from a worker thread while a chunk waits; must not block). The client library points
    #: it at its mask factory (demand file, full rate). ``None``: nobody is told.
    mask_wait_hook: Callable[[int], None] | None = None
    #: Mask slots reserved for later chunks of streamed prompt passes so far (a counter; the factory's pacing
    #: subtracts them from the answers' consumption: a prompt's chunks are steps, not a rate).
    prompt_stream_taken = 0
    #: Seconds the chunk reservations of streamed prompt passes waited for the mask factory, and how many of them
    #: had to wait (counters; client-local). A reservation made ahead on the background thread waits there while
    #: the pass still computes, so this is an upper bound of what the pass itself lost.
    prompt_stream_wait_s = 0.0
    prompt_stream_waits = 0

    @property
    def _prompt_streams(self) -> dict[Any, list[Any]]:
        d: dict[Any, list[Any]] = self.__dict__.setdefault("_prompt_streams_d", {})
        return d

    def prompt_stream_state(self) -> tuple[int, int, int]:
        """``(chunks waiting for masks now, prompt rows of running streamed prompt passes whose masks are not
        reserved yet, slots reserved for prompt chunks so far)``: counts only, for the mask factory's pacing."""
        waiting = left = 0
        for key, st in list(self._prompt_streams.items()):
            w = st[3]() if st[3] is not None else None
            if st[3] is not None and (w is None or w.closed):  # the request ended (finished, failed, cancelled)
                self._prompt_streams.pop(key, None)
                continue
            waiting += 1 if st[2] else 0
            left += max(0, int(st[0]) - int(st[1]))
        return waiting, left, int(self.prompt_stream_taken)

    def _prompt_stream_rows(self, rows0: int) -> int:
        """``mask_prompt_stream``: the rows of the prompt pass's first sub-pass when a prompt of ``rows0`` rows
        will run chunked (:attr:`pgw.engine.model.TransformerModel.prefill_chunk_rows`, the standard schedule on
        the native float path, no fixed-row speculation), else 0 (the whole prompt is reserved up front)."""
        if not getattr(self.settings, "mask_prompt_stream", False) or self.fused2:
            return 0
        if self.config.spec_rows is not None:
            return 0
        from pgw.engine.model import NativeFloatOps

        m = self.model
        if m is None:
            return 0
        c = int(getattr(m, "prefill_chunk_rows", 0) or 0)
        if c <= 0 or rows0 <= c or m.schedule is not None or not isinstance(m.float_ops, NativeFloatOps):
            return 0
        return c

    def _shared_ledger(self) -> Any:
        """The cross-process entitlement ledger of this ``(fingerprint, ring)`` (``mask_ledger_dir``), or None."""
        root = getattr(self.settings, "mask_ledger_dir", None)
        if root is None or not self.fingerprint:
            return None
        if self.mask_ledger.shared is None:
            from pgw.gateway.masks import SharedLedger

            self.mask_ledger.shared = SharedLedger(Path(root) / f"{self.fingerprint[:16]}-{self.ring.name}")
        return self.mask_ledger.shared

    async def _reserve_for(self, ids: list[int], params: SamplingParams, rid: str,
                           reused: int = 0) -> tuple[Any, int]:
        """Reserve the prompt plus a first window (or everything when windows are disabled). ``reused``
        leading prompt positions come from a cached conversation prefix: they take no mask."""
        rows0 = len(ids) - int(reused)  # prompt-pass rows
        need = rows0 + params.max_tokens
        # Speculative decoding may use more rows (rejected drafts); the cap allows it, but the engine
        # only speculates with rows the session already holds, so a short store never fails a request.
        cap = rows0 + math.ceil(params.max_tokens * self.spec_factor)
        window = int(self.settings.mask_window_tokens)
        if window <= 0:  # everything up front: reserve what the request needs (speculation uses slack only)
            cap = need
        fixed = getattr(self.generator, "mask_rows_needed", None) if self.config.spec_rows is not None else None
        if fixed is not None:
            # strict speculation: every decode pass (dummy passes too) takes spec_rows rows, whatever the text;
            # the engine refuses a reservation that could run short before the provider sees a pass
            need = cap = int(fixed(len(ids), params.max_tokens, reused))
        # spec_mask_rows (L3): the store is asked for slots on the public charge schedule only (charge_to)
        public = self.config.spec_rows is not None and self.config.spec_mask_rows is not None
        if self.settings.mask_reservation == "incremental":
            return await self._reserve_incremental(rows0, need, cap, rid, public)
        first = cap if window <= 0 else min(cap, rows0 + window)
        if first < cap:
            # Fail fast (before any compute) when the store could not serve the whole request.
            avail = await asyncio.to_thread(self._available_slots)
            if avail < need:
                raise MaskExhaustedError(
                    f"not enough mask slots for this request: it can use up to {need} ({rows0} prompt + "
                    f"{params.max_tokens} max_tokens) and {avail} are available. Lower max_tokens, or retry when the "
                    "mask factory has added more (the Masks page shows the stock)",
                    details={"needed": need, "available": avail, "model": self.name},
                )
        res = await _reserve_shielded(self.mask_store, self.fingerprint, self.ring, first, rid, **self._reserve_kw())
        if first >= cap:
            return res, first
        store, fp, ring = self.mask_store, self.fingerprint, self.ring
        # Tiered source: an extension fails fast instead of waiting for the factory (it runs inside a
        # batch step; a wait there would stall every session of the batch).
        reserve_ext = None if self.fused2 else getattr(store, "reserve_extension", None)
        kw = self._reserve_kw()

        def extend(slots: int) -> Any:  # runs in the backend's worker thread
            if reserve_ext is not None:
                return reserve_ext(fp, ring, slots, session_id=rid)
            return store.reserve(fp, ring, slots, session_id=rid, **kw)

        return WindowedReservation(res, extend, cap=cap, window=window, ahead=reserve_ext is not None,
                                   public=public), first

    def _reserve_kw(self) -> dict[str, Any]:
        """Extra ``store.reserve`` arguments: fused2 reservations take fused2 pair-mask segments only (a
        mismatched segment is refused, fail closed)."""
        return {"schedule": "fused2"} if self.fused2 else {}

    async def generate(self, prompt_ids: Sequence[int], params: SamplingParams) -> GenerationResult:
        """Admit, run and close (convenience)."""
        sess = await self.open_session(prompt_ids, params)
        return await sess.run()

    async def chat(self, messages: Sequence[dict[str, Any]], params: Any) -> Any:
        """Non-streaming chat completion -> :class:`pgw.engine.GenerationResult`."""
        ids = await asyncio.to_thread(self.encode_chat, messages)
        return await self.generate(ids, params)

    async def chat_stream(self, messages: Sequence[dict[str, Any]], params: Any) -> AsyncIterator[Any]:
        """Streaming chat completion -> async iterator of :class:`pgw.engine.TokenEvent`."""
        ids = await asyncio.to_thread(self.encode_chat, messages)
        sess = await self.open_session(ids, params)
        async for ev in sess.stream():
            yield ev

    def _count_tokens(self, prompt: int, completion: int) -> None:
        self._tokens.labels(model=self.name, kind="prompt").inc(prompt)
        self._tokens.labels(model=self.name, kind="completion").inc(completion)

    def _observe_result(self, res: GenerationResult) -> None:
        self._count_tokens(res.prompt_tokens, res.completion_tokens)
        if "ttft_ms" in res.timings_ms:
            self._ttft.labels(model=self.name).observe(res.timings_ms["ttft_ms"] / 1e3)
        if "tpot_ms" in res.timings_ms:
            self._tpot.labels(model=self.name).observe(res.timings_ms["tpot_ms"] / 1e3)

    # ---- admin ------------------------------------------------------------------------------------
    def reset_safety(self, *, breaker: bool = True, noise: bool = True) -> dict[str, bool]:
        """Admin reset of the circuit breaker and/or the noise-monitor alarm."""
        out = {"breaker_was_open": False, "noise_was_alarmed": False}
        if breaker:
            out["breaker_was_open"] = self.breaker.reset()
        if noise and self.noise_monitor is not None:
            out["noise_was_alarmed"] = self.noise_alarm()
            self.noise_monitor.reset()
            self._noise_gauge.labels(model=self.name).set(0.0)
        return out

    def ready(self) -> tuple[bool, str]:
        """Readiness and a short reason."""
        if not self.started:
            if self.state == "connecting":
                return False, "waiting for the compute service"
            if self.state == "failed":
                return False, f"failed: {self.last_error}"
            return False, "not started"
        if self.mode == "masked":
            if self.breaker.is_open:
                return False, "integrity breaker open"
            if self.noise_alarm() and self.settings.noise_monitor_fail_closed:
                return False, "noise alarm"
            if self.noise_monitor_state == "unavailable" and self.settings.noise_monitor_is_required:
                return False, "noise monitor unavailable"
            if self._available_slots() <= 0:
                return False, "no mask slots"
        return True, "ok"

    def _speed_status(self) -> dict[str, Any]:
        """Chat-speed settings in effect (public configuration and counters; no payloads)."""
        c = self.config
        be = self.backend
        out: dict[str, Any] = {
            "lane": c.lane, "lane_state": self.lane_now(), "lane_health": self.lane_health(),
            "local_linears": dict(getattr(be, "local_policy", {}) or {"mode": c.local_linears}),
            "lm_head": dict(getattr(self, "lm_head_policy", None) or {"device": "cpu"}),
            "local_gpu_stats": dict(getattr(getattr(be, "_local_gpu", None), "stats", None) or {}),
            "local_linear_timing": dict(getattr(be, "local_linear_timing", None) or {}),
            "measured_rtt_ms": round(self.measured_rtt_s * 1e3, 3) if self.measured_rtt_s is not None else None,
            "rtt_path": network_path(c.service_url),
            "trip_engine": bool(getattr(be, "trip_engine", False)),
            "deferred_check": bool(getattr(be, "deferred_check", False)),
            "sync_decode": bool(getattr(self.model, "sync_decode", False)),
            "pipeline_blocks": getattr(self.model, "pipeline_blocks", None),
            "prefill_chunk_rows": getattr(self.model, "prefill_chunk_rows", 0),
            "prompt_stream_wait_s": round(float(self.prompt_stream_wait_s), 2),
            "prompt_stream_waits": int(self.prompt_stream_waits),
            "float_threads": getattr(self.model, "float_threads", None),
            "float_ops": getattr(getattr(self.model, "float_ops", None), "name", "torch"),
            "spec_rows": c.spec_rows, "spec_strict_passes": c.spec_strict_passes, "spec_mask_rows": c.spec_mask_rows,
            "spec_mask_credit": c.spec_mask_credit, "spec_tree": c.spec_tree, "prefix_cache": c.prefix_cache,
        }
        if self.prefix_cache is not None:  # counts and sizes only (no keys, no tokens)
            out["prefix_cache_stats"] = self.prefix_cache.status()
        out["local_linears"]["kinds"] = list(out["local_linears"].get("kinds", ()))
        gen = getattr(self, "generator", None)
        if c.spec_rows is not None and gen is not None:
            # gateway-local counters (admin status only; nothing here reaches the provider): verify passes, draft
            # rows, accepted drafts, dummy passes, draft time; the pipelined drafter's hits/misses and step times
            out["spec_stats"] = {k: round(float(v), 3) for k, v in dict(getattr(gen, "spec_stats", {}) or {}).items()}
            drafter = getattr(self, "spec_drafter", None)
            if drafter is not None:
                out["drafter_stats"] = {k: round(float(v), 3)
                                        for k, v in dict(getattr(drafter, "stats", {}) or {}).items()}
        prof = getattr(self.model, "prefill_profile", None)
        if prof is not None:
            out["prefill_profile"] = prof
        stats = getattr(self.client, "lane_stats", None)
        if stats is not None:
            out["lane_stats"] = {k: v for k, v in vars(stats).items() if isinstance(v, int | float | bool)}
            out["lane_fallbacks"] = dict(getattr(stats, "fallback_reasons", {}) or {})
            if self.config.row_providers:  # a row split: the lane's counters for each provider, in shard order
                try:
                    per = self.client.channel_stats().get("row_providers")
                except Exception as exc:  # pragma: no cover - status never fails on a closing channel
                    log.debug("row split counters unavailable: %r", exc)
                    per = None
                if per:
                    out["row_providers"] = per
        sstats = getattr(self.client, "sync_stream_stats", None)
        if sstats is not None:
            out["stream_lane_stats"] = {k: v for k, v in vars(sstats).items() if isinstance(v, int | float | str)}
        return out

    def _fused2_status(self) -> dict[str, Any]:
        """fused2: public configuration and counters (no payloads, no mask material)."""
        out = dict(self.fused2_info)
        be = self.backend
        f2 = getattr(be, "f2", None)
        if f2 is not None:
            out["counters"] = {"trips": f2.trips, "rows": f2.rows, "bytes_up": f2.bytes_up,
                               "bytes_down": f2.bytes_down, "checks": f2.checks}
        nd = getattr(be, "native_decode", None)
        if nd is not None:
            out["native_passes"] = int(nd.totals[0])
            out["native_trips"] = int(nd.totals[2])
            # the driver's own split of its passes: its work between trips, and the trips (lane + provider)
            out["native_local_us"] = round(nd.totals[3] / 1e3, 1)
            out["native_lane_us"] = round(nd.totals[4] / 1e3, 1)
            out["native_compute_us"] = int(nd.totals[5])
        prov = self._f2_provider
        if prov is not None:
            out["lane_calls"] = int(getattr(prov, "calls", 0))
            # the fused lane channel's own counters (the standard schedule's are the service client's
            # channel_stats): trips, request-to-reply and whole-trip time, the provider's queue and compute time
            stats = getattr(getattr(prov, "ch", None), "stats", None)
            if callable(stats):
                try:
                    for k, v in dict(stats()).items():
                        if isinstance(v, int | float) and not isinstance(v, bool):
                            out["channel_" + str(k)] = v
                except Exception as exc:  # pragma: no cover - status never fails on a closing channel
                    log.debug("fused2 channel counters unavailable: %r", exc)
        out["check"] = "p61 range + Freivalds, both stages, every trip"
        return out

    def _speculation_status(self) -> dict[str, Any]:
        """Speculative decoding in effect (public configuration only): ``mode`` is ``"off"``, ``"lookup"``
        (prompt lookup), ``"draft_head"``, ``"draft_model"`` or ``"engine"`` (the speculation engine); ``strict``
        when every pass sends a fixed row count."""
        c = self.config
        if not c.speculates:
            return {"mode": "off"}
        mode = ("engine" if c.spec_engine else "draft_head" if c.draft_head_path is not None else
                "draft_model" if c.draft_pack_path is not None else "lookup")
        return {"mode": mode, "tokens": int(c.spec_tokens), "strict": c.spec_rows is not None,
                "rows": int(c.spec_rows) if c.spec_rows is not None else None}

    def _prefix_cache_status(self) -> dict[str, Any]:
        """Conversation KV-prefix cache: ``mode`` and, when on, its counters and sizes (never keys or tokens)."""
        out: dict[str, Any] = {"mode": self.config.prefix_cache}
        cache = self.prefix_cache
        if cache is not None and hasattr(cache, "status"):
            try:
                out.update({k: v for k, v in cache.status().items() if isinstance(v, int | float)})
            except Exception:  # pragma: no cover - a status page must never fail on the cache
                out["error"] = True
        return out

    def status(self) -> dict[str, Any]:
        """Admin status: fingerprint, ring, mask inventory, sessions, service health."""
        ok, reason = self.ready()
        out: dict[str, Any] = {
            "name": self.name,
            "mode": self.mode,
            "started": self.started,
            "state": self.state,
            "last_error": self.last_error,
            "connect_attempts": self.connect_attempts,
            "ready": ok,
            "reason": reason,
            "fingerprint": self.fingerprint,
            "fingerprint_short": short_fingerprint(self.fingerprint) if self.fingerprint else None,
            "head_mode": self.config.head_mode,
            "schedule": self.config.schedule,
            "ring": self.ring.name,
            "max_context": self.max_context,
            "sessions": self.admission.status(),
            "breaker": self.breaker.status(),
            "freivalds_rate": self.config.freivalds_rate if self.mode == "masked" else None,
            "speculation": self._speculation_status(),
            "prefix_cache": self._prefix_cache_status(),
        }
        if self.config.head_mode == "provider_int8" and not self.fused2:
            # the masked LM head: fingerprint is the derived one, base_fingerprint the pack's (config.fingerprint)
            bfp = getattr(self, "base_fingerprint", None)
            out["masked_head"] = {"linear": (f"{self.model.num_layers}.lm_head" if self.model is not None else None),
                                  "base_fingerprint": bfp,
                                  "base_fingerprint_short": short_fingerprint(bfp) if bfp else None}
        if self.fused2:
            out["fused2"] = self._fused2_status()
        if self.mode == "masked":
            out["service"] = dict(self.service_info)
            out["speed"] = self._speed_status()
            if self.config.client_cert_file is not None:
                left = self.refresh_cert_expiry()
                out["client_cert_expires_in_s"] = round(left) if left is not None else None
            out["masks_available"] = self._available_slots() if self.started else None
            out["noise_monitor"] = {"state": self.noise_monitor_state}
            if self.noise_monitor is not None:
                try:
                    rep = self.noise_monitor.report()
                    out["noise_monitor"].update(
                        {"alarm": bool(rep.alarm), "samples": rep.samples, "windows": rep.windows,
                         "duplicate_rows": rep.duplicate_rows, "reasons": list(rep.reasons)}
                    )
                except Exception:  # pragma: no cover - defensive
                    out["noise_monitor"]["error"] = True
            if self.client is not None:
                st = getattr(self.client, "stats", None)
                if st is not None:
                    out["client"] = {k: v for k, v in vars(st).items() if isinstance(v, int | float)}
                timing = getattr(self.client, "timing_snapshot", None)
                if callable(timing):
                    out["client_timing"] = timing()
        if self.backend is not None and hasattr(self.backend, "stats"):
            out["backend"] = self.backend.stats.snapshot()
        sched = getattr(getattr(self, "generator", None), "sched_stats", None)
        if isinstance(sched, dict):
            out["engine"] = dict(sched)
        return out


async def _reserve_shielded(store: Any, fingerprint: str, ring: RingParams, slots: int, rid: str,
                            **kw: Any) -> Any:
    """``store.reserve`` in a worker thread; if the caller is cancelled meanwhile, the reservation that
    the thread still completes is closed (its slots burned) instead of leaking until GC."""
    fut = asyncio.ensure_future(asyncio.to_thread(store.reserve, fingerprint, ring, slots, session_id=rid, **kw))
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        def _burn(f: asyncio.Future[Any]) -> None:
            if f.cancelled() or f.exception() is not None:
                return
            res = f.result()
            close = getattr(res, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # pragma: no cover - defensive
                    log.exception("closing an orphaned mask reservation failed", extra={"request_id": rid})

        fut.add_done_callback(_burn)
        raise


async def _acquire_shielded(shared: Any) -> None:
    """``shared.acquire()`` in a worker thread; if the caller is cancelled meanwhile, the lock the thread still
    takes is released at once (never left held by an abandoned admission)."""
    fut = asyncio.ensure_future(asyncio.to_thread(shared.acquire))
    try:
        await asyncio.shield(fut)
    except asyncio.CancelledError:
        def _release(f: asyncio.Future[Any]) -> None:
            if not f.cancelled() and f.exception() is None:
                shared.release()

        fut.add_done_callback(_release)
        raise


async def _aclose(client: Any) -> None:
    aclose = getattr(client, "aclose", None)
    try:
        if aclose is not None:
            await aclose()
        elif hasattr(client, "close"):
            client.close()
    except Exception:  # pragma: no cover - best effort
        log.warning("closing compute client failed")


class InferenceRuntime:
    """All model runtimes of the gateway, keyed by served name.

    Args:
        settings: Gateway settings (policy is validated here: fail closed).
        mask_store: Shared mask store (default: opened from ``maskstore_root`` + ``PGW_MASKSTORE_*``
            when any model is masked).
        metrics: Shared metrics.
        client_factory: Compute-client override (tests).
        transports: ``{model_name: httpx transport}`` inner transports (tests / custom networking).
    """

    def __init__(
        self,
        settings: GatewaySettings,
        *,
        mask_store: Any = None,
        metrics: GatewayMetrics | None = None,
        client_factory: ClientFactory | None = None,
        transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    ):
        self.settings = settings
        self.metrics = metrics or GatewayMetrics(enabled=False)
        models = settings.all_models()
        settings.validate_policy(models)
        self._own_store = False
        ring_cfg = settings.mask_ring
        masked = [m for m in models if m.mode == "masked"]
        ring_only = ring_cfg.enabled and ring_cfg.ring_only and bool(masked)
        if mask_store is None and masked and not ring_only:
            from pgw.maskstore.admin import open_store
            from pgw.maskstore.config import MaskStoreSettings

            mask_store = open_store(MaskStoreSettings(root=settings.maskstore_root))
            self._own_store = True
            # Fail at start-up, not on the first request (which would otherwise get a 500 `config`):
            # reserve() refuses to hand out masks without an external monotonic counter (SPEC 7.6).
            require_counter = getattr(mask_store, "_require_external_counter", None)
            if require_counter is not None:
                try:
                    require_counter()
                except Exception:
                    mask_store.close()
                    raise
        self._base_store = mask_store
        self.embedded_factory: Any = None
        if ring_cfg.enabled and masked:
            from pgw.maskstore.tiered import build_tiered_source

            try:
                mask_store = build_tiered_source(mask_store, ring_cfg, min_soundness_bits=settings.min_soundness_bits,
                                                 masked_models=len(masked))
            except Exception:
                if self._own_store and mask_store is not None:
                    mask_store.close()
                raise
        self.mask_store = mask_store
        transports = transports or {}
        self.runtimes: dict[str, ModelRuntime] = {
            m.name: ModelRuntime(
                m, settings, mask_store=mask_store, metrics=self.metrics,
                client_factory=client_factory, transport=transports.get(m.name),
            )
            for m in models
        }
        if mask_store is not None and hasattr(mask_store, "metrics"):
            self.metrics.add_collect_hook(lambda: self.metrics.update_masks(mask_store.metrics()))
        self.metrics.add_collect_hook(self._refresh_model_metrics)
        self._gc_thread: threading.Thread | None = None
        self._gc_stop = threading.Event()
        self.gc_runs = 0
        self._started = False
        self._draining = False

    def _refresh_model_metrics(self) -> None:
        for rt in self.runtimes.values():
            rt.refresh_metrics()

    def ready(self) -> bool:
        """Process-level readiness (``/readyz``): start-up finished and the process can answer.

        Per-model readiness (mask exhaustion, breaker, service reachability) is deliberately *not*
        part of it: requests for an unavailable model fail fast with typed errors instead of the
        whole gateway leaving the load balancer.
        """
        return self._started and not self._draining

    def begin_drain(self) -> None:
        """Mark the process as shutting down: ``/readyz`` fails, admission refuses new work."""
        self._draining = True
        for rt in self.runtimes.values():
            rt.admission.stop_accepting()

    def add_safety_listener(self, fn: Callable[[str, str, str], object]) -> None:
        """Call ``fn(event, model, reason)`` on every safety event of any model (audit, paging)."""
        for rt in self.runtimes.values():
            rt.safety_listeners.append(fn)

    def get(self, model: str) -> ModelRuntime:
        """Runtime by name; raises :class:`pgw.core.ModelNotFoundError`."""
        rt = self.runtimes.get(model)
        if rt is None:
            raise ModelNotFoundError(f"model {model!r} does not exist", details={"model": model})
        return rt

    def names(self) -> list[str]:
        """Served model names."""
        return list(self.runtimes)

    async def start(self) -> None:
        """Start all model runtimes independently.

        A model whose compute service is unreachable keeps retrying in the background (state
        ``connecting``); a model with a permanent problem (fingerprint/ring mismatch, bad pack) is
        marked ``failed`` and refuses its requests, without blocking the other models. Only when
        *every* model failed permanently does start-up fail (the process has nothing to serve).
        """
        errors: list[BaseException] = []
        for rt in self.runtimes.values():
            try:
                await rt.start()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.error("model %s failed to start: %s", rt.name, getattr(exc, "message", type(exc).__name__))
                errors.append(exc)
        if errors and len(errors) == len(self.runtimes):
            raise errors[0]
        self._start_housekeeping()
        await asyncio.to_thread(self._start_embedded_factory)
        self._started = True

    def _start_embedded_factory(self) -> None:
        cfg = self.settings.mask_ring
        if not (cfg.enabled and (cfg.embed_factory or cfg.factory_process)) or self.embedded_factory is not None:
            return
        if not hasattr(self.mask_store, "attach_model"):
            return
        masked = [m for m in self.settings.all_models() if m.mode == "masked"]
        paths = list(dict.fromkeys(m.pack_path for m in masked))
        defaults: dict[str, Any] = {"pack_path": paths[0], "extra_pack_paths": tuple(paths[1:]),
                    "rings": tuple(dict.fromkeys(m.ring for m in masked))}
        heads = {m.head_mode == "provider_int8" for m in masked}
        if heads == {True}:  # masks for the derived masked-head packs (the in-process factory takes one setting)
            defaults["masked_head"] = True
        elif len(heads) > 1:
            log.warning("masked models mix head_mode settings; the in-process factory makes masks for the base "
                        "packs only (models with head_mode = 'provider_int8' need an external factory with "
                        "masked_head = true)")
        run_dir = cfg.run_dir or Path(self.settings.data_dir) / "maskring"
        if cfg.factory_process:  # v2: supervised child over a private socketpair, shared sealed slabs
            import json

            from pgw.factory.embedded import acquire_device_lock
            from pgw.maskstore.ringshm import RingBroker, child_env

            env = child_env(  # PGW_FACTORY_* and runtime variables only: no gateway secrets in the child
                None,
                PGW_FACTORY_PACK_PATH=str(defaults["pack_path"]),
                PGW_FACTORY_EXTRA_PACK_PATHS=json.dumps([str(p) for p in defaults["extra_pack_paths"]]),
                PGW_FACTORY_RINGS=json.dumps(list(defaults["rings"])),
                PGW_FACTORY_STATE_DIR=str(run_dir),
                **({"PGW_FACTORY_MASKED_HEAD": "true"} if defaults.get("masked_head") else {}),
            )
            try:  # one factory per GPU on this host (v1 embedded, v2 child) - same lock as v1
                lock = acquire_device_lock(env.get("PGW_FACTORY_DEVICE", "auto"))
            except ConfigError as exc:
                log.error("mask factory child not started: %s; serving from the mask store only", exc.message)
                return
            broker = RingBroker(self.mask_store, env=env, device_lock=lock)
            try:
                broker.start()
            except BaseException:
                lock.release()
                raise
            self.embedded_factory = broker
            return
        from pgw.factory.embedded import EmbeddedFactory

        fac = EmbeddedFactory(self.mask_store, defaults=defaults, ring_low_fraction=cfg.ring_low_fraction,
                              run_dir=run_dir)
        fac.start()
        self.embedded_factory = fac

    # ---- mask store housekeeping ------------------------------------------------------------------
    def _start_housekeeping(self) -> None:
        store = self.mask_store
        if store is None or not hasattr(store, "gc"):
            return
        claim = getattr(store, "claim_owner", None)
        if callable(claim):
            try:
                claim("gateway")
            except PGWError as exc:
                log.warning("cannot claim mask store ownership: %s", exc.message)
        interval = float(self.settings.maskstore_gc_interval_s)
        if interval <= 0 or self._gc_thread is not None:
            return
        self._gc_stop.clear()
        self._gc_thread = threading.Thread(
            target=self._gc_loop, args=(interval,), name="pgw-maskstore-gc", daemon=True
        )
        self._gc_thread.start()

    def _gc_loop(self, interval: float) -> None:
        """Periodic ``MaskStore.gc()`` (first run right after start-up) in a background thread."""
        while not self._gc_stop.is_set():
            self.run_gc()
            self._gc_stop.wait(interval)

    def run_gc(self) -> int:
        """One GC pass: close dead leases, shred consumed segments, prune old audit rows."""
        try:
            freed = int(self.mask_store.gc())
        except PGWError as exc:
            log.warning("mask store gc failed: %s", exc.message)
            return 0
        except Exception:  # pragma: no cover - never kill the thread
            log.exception("mask store gc failed")
            return 0
        self.gc_runs += 1
        if freed:
            log.info("mask store gc freed %.1f MB", freed / 1e6)
        return freed

    def _stop_housekeeping(self) -> None:
        self._gc_stop.set()
        t, self._gc_thread = self._gc_thread, None
        if t is not None:
            t.join(timeout=max(5.0, float(getattr(self.mask_store.settings, "lock_timeout_s", 60.0))
                               if hasattr(self.mask_store, "settings") else 5.0))

    async def stop(self) -> None:
        """Stop all model runtimes."""
        fac, self.embedded_factory = self.embedded_factory, None
        if fac is not None:  # first: no factory writes while rings close
            await asyncio.to_thread(fac.stop)
        for rt in self.runtimes.values():
            try:
                await rt.stop()
            except Exception:
                log.exception("stopping model %s failed", rt.name)
        await asyncio.to_thread(self._stop_housekeeping)
        if self.mask_store is not self._base_store and self.mask_store is not None:
            await asyncio.to_thread(self.mask_store.close)  # rings: revoke, wipe, munmap
        if self._own_store and self._base_store is not None:
            await asyncio.to_thread(self._base_store.close)

    async def reload(self, model: str) -> ModelRuntime:
        """Stop and restart one model (re-verifies pack and service)."""
        rt = self.get(model)
        await rt.stop()
        await rt.start()
        return rt

    def masks_status(self) -> dict[str, Any]:
        """``/admin/masks`` payload (store status, no secrets)."""
        if self.mask_store is None:
            return {"store": None, "models": {}}
        store_status = self.mask_store.status() if hasattr(self.mask_store, "status") else {}
        per_model = {}
        for rt in self.runtimes.values():
            if rt.mode == "masked":
                per_model[rt.name] = {
                    "fingerprint": rt.fingerprint, "ring": rt.ring.name,
                    "available_slots": rt._available_slots() if rt.started else None,
                    "low_water_slots": getattr(getattr(self.mask_store, "settings", None), "low_water_slots", None),
                }
        return {"store": store_status, "models": per_model}
