"""The in-process gateway behind the client API.

One :class:`Engine` per (SDK key, cache directory, state directory) and process. It owns:

* a private asyncio event loop in a daemon thread (``pgw-sdk-loop``) on which the existing gateway runtime
  (:class:`pgw.gateway.runtime.ModelRuntime`: pack verification, the compute client and trip lane, the
  :class:`pgw.engine.MaskedBackend` with its Freivalds / p31 / range checks, the noise monitor, the integrity
  breaker, admission, incremental mask reservations and the conversation prefix cache) runs unchanged;
* the session (enrollment files), the encrypted mask store shared with the background factory, and one
  :class:`pgw.sdk.factory.FactoryProcess` per model.

Requests are converted with the same code as the gateway's HTTP API (:mod:`pgw.gateway.openai_render`), so a
request gives bit-identical tokens and logprobs through this library and through ``pgw gateway serve`` with the
same model settings and seed.

Nothing here logs prompt or completion content.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import functools
import json
import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from pgw.core.cpus import available_cpus
from pgw.core.errors import (
    AuthError,
    ConfigError,
    ErrorCode,
    MaskExhaustedError,
    PGWError,
    ServiceUnavailableError,
)
from pgw.core.errors import (
    IntegrityError as CoreIntegrityError,
)
from pgw.gateway.safety import BreakerOpenError
from pgw.sdk import types as T
from pgw.sdk.cache import CacheLayout, ensure_private_dir, file_lock
from pgw.sdk.errors import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    IntegrityError,
    InternalServerError,
    NotFoundError,
    NotReadyError,
    PGWAPIError,
    ProviderStalledError,
    from_pgw_error,
)
from pgw.sdk.factory import (
    FactoryPlan,
    FactoryProcess,
    describe_setup,
    provider_error,
    read_factory_state,
    write_demand,
)
from pgw.sdk.gate import GateTimeoutError, ModelGate
from pgw.sdk.halt import HaltRecord, HaltStore
from pgw.sdk.keys import SdkKey
from pgw.sdk.options import SDKOptions, canonical_model
from pgw.sdk.provisioning import Provisioned, Provisioner, adapt, default_provisioner
from pgw.sdk.session import Session, ensure_session

__all__ = ["NATIVE_ENV", "Engine"]

log = logging.getLogger(__name__)

R = TypeVar("R")

#: The measured native per-trip stack (deploy/modal/README.md: ``--trip-native --decode-native`` plus the
#: decrypt-ahead and lane knobs of the 28 tok/s run). Exact: same rows, bytes, checks and outputs; the lane knobs
#: are timing only (spin, prefetch hints). Set with ``setdefault``: an explicit environment value wins.
NATIVE_ENV: dict[str, str] = {
    "PGW_TRIP_FAST": "1",
    "PGW_TRIP_NATIVE": "1",
    "PGW_TRIP_DRIVER": "1",
    "PGW_DECODE_NATIVE": "1",
    "PGW_TRIP_DECRYPT_AHEAD": "1",
    # the next trip lease of each linear prepared on the lease-ahead thread (rows the session already holds; attached
    # only at its first row, else zeroed): tests/engine/test_lease_ahead.py, tests/sdk/test_concurrency_cpu.py
    "PGW_TRIP_LEASE_AHEAD": "1",
    "PGW_LANE_SPIN_AUTO_US": "400",
    "PGW_LANE_WAIT_PREFETCH": "1",
    # several answers in one batched trip: one lane-format-2 multi call when the service offers it (same items,
    # bytes and request id as the stream channel's request; tests/sdk/test_lane_multi.py)
    "PGW_LANE_MULTI": "1",
    # concurrent answers (docs/sdk/scaling.md): a decode step of several answers runs as one synchronous pass on
    # the plaintext thread when one multi call serves it (same calls and requests); its trips take one native
    # lease per answer (same rows, bytes, checks and outputs); the answers sample on a thread pool (each with its
    # own generator: the same tokens, logprobs and generator states). tests/sdk/test_concurrency_cpu.py
    "PGW_SYNC_MULTI": "1",
    "PGW_TRIP_NATIVE_MULTI": "1",
    # a decode step of several answers runs its decoder layers in the native decode driver (one native call per
    # stretch of trips, one lane multi call per trip; same requests, rows, bytes, checks and outputs):
    # tests/engine/test_decode_native_multi.py, tests/sdk/test_concurrency_cpu.py
    "PGW_DECODE_NATIVE_MULTI": "1",
    "PGW_SAMPLE_THREADS": "auto",
    # schedule="fused": the wide element-wise stages of a one-row fused pass (unmask of the second stage, its check,
    # the gate/up and output-layer scaling, SiLU) in fixed element ranges on the native pool (the same bits;
    # 32B widths on 4 vCPUs: 0.95-1.10 -> 0.75 ms per pair trip, benchmarks/results/fused2/
    # driver_cpu_32b_split_2026-11-27.json). Read by the fused2 driver only: the standard schedule is unaffected
    "PGW_FUSED2_SPLIT": "4" if (available_cpus() or 1) >= 4 else "2",
}

#: Rows per chunk of a streamed prompt pass (``PGW_PROMPT_STREAM=1``) unless ``PGW_PREFILL_CHUNK_ROWS`` says
#: otherwise: the trip lane's rows per call, so every chunk travels there in the usual blocks.
PROMPT_STREAM_CHUNK_ROWS = 256

#: The ring of the proven stack (K32: p31 checks and pks-v3 need it).
PREFERRED_RING = "K32A12C27"
_RETRY_CODES = frozenset({str(ErrorCode.BACKEND_UNAVAILABLE), str(ErrorCode.DEADLINE_EXCEEDED),
                          str(ErrorCode.UNAVAILABLE)})
_AUTH_CODES = frozenset({str(ErrorCode.UNAUTHENTICATED), str(ErrorCode.PERMISSION_DENIED)})
_REFUSED = "the provider refused the session's credentials"
#: How often the client certificate is re-checked (renewal due, or replaced by another process).
CERT_CHECK_S = 600.0


def _profile_factory_cpus(total_threads: int) -> tuple[int, ...]:
    """The CPUs of the mask factory under the same-zone profile (``()``: not active, or nothing to pin)."""
    from pgw.sdk import profile

    return profile.factory_cpus(total_threads)


def _profile_threads(scheme: str) -> int | None:
    """Plain factory threads under the same-zone profile when ``pgw setup`` saved no plan for this model."""
    from pgw.sdk import profile

    rec = profile.active()
    if scheme != "plain" or not rec or rec.get("name") != profile.SAME_ZONE:
        return None
    return int(rec.get("factory_threads") or 0) or None


def _defer_restart(state: dict[str, Any], fst: dict[str, Any], produced: int, now: float) -> bool:
    """Whether the scaler's restart of the factory waits for this tick: while the child is making a segment
    (``in_progress`` of its state file), until its total of slots made moves (the segment was committed: the restart
    then loses seconds of work, not a segment) or :data:`pgw.sdk.sizing.SCALE_DEFER_S` passed since the first wait
    (a factory that commits nothing, for example a first fill that is too slow, is still scaled)."""
    from pgw.sdk import sizing

    if not fst.get("in_progress"):
        return False  # idle, between segments, or a fleet (its workers keep their own state): restart now
    d = state.get("defer")
    if d is None:
        state["defer"] = (now, produced)
        return True
    since, made = d
    return bool(produced == made and now - since < sizing.SCALE_DEFER_S)


def _accepts(fn: Any, name: str) -> bool:
    """Whether callable ``fn`` takes keyword argument ``name``."""
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _cap_torch_threads() -> None:
    """torch sizes its intra-op pool from the host's cores; in a CPU-quota container (8 vCPUs on a 384-core host)
    that oversubscribes the quota many times over. Cap it at the CPUs this process may use."""
    import torch

    n = available_cpus()
    if torch.get_num_threads() > n:
        torch.set_num_threads(n)


def apply_native_env(on: bool = True) -> None:
    """Choose the native trip / decode stack for runtimes built from now on (``setdefault``: process-wide, so the
    first client's choice, or an explicit environment value, applies to every client of the process)."""
    for k, v in NATIVE_ENV.items():
        os.environ.setdefault(k, v if on else "0")
    _cap_torch_threads()
    if not on:
        return
    for name in ("PGW_TRIP_DECRYPT_AHEAD", "PGW_TRIP_LEASE_AHEAD"):
        if os.environ.get(name, "") in ("1", "true", "yes", "on"):
            try:  # read by the mask store at import: also correct an import that happened before this call
                from pgw.maskstore import store as _store

                setattr(_store, name[4:], True)
            except Exception:  # pragma: no cover - defensive
                log.debug("mask store flag %s not set", name, exc_info=True)


def provider_refusal(session: Any, model: str) -> str | None:
    """Why the provider does not serve ``model`` although it was asked to: the reason its ``/readyz`` gives under
    ``refused`` (a model variant whose tables do not fit the provider's GPU next to the base model), else ``None``.
    Best effort: any failure is ``None`` (the caller's own error stands)."""
    try:
        with session.http_client(timeout_s=10.0) as c:
            data = c.get("/readyz").json()
        refused = data.get("refused") if isinstance(data, dict) else None
        if not isinstance(refused, dict):
            return None
        for name, why in refused.items():
            if str(name).lower() == str(model).lower():
                return " ".join(str(why).split())[:600]
    except Exception:
        return None
    return None


def fused_pack_path(prov: Any) -> Path:
    """The pack the fused schedule derives its public tables from: they fold the model's int8 weights (public, like
    the checkpoint), which the weight-free gateway pack does not hold, so the verified full pack the factory keeps
    (``factory_pack_path``; same fingerprint) is used. ``factory_weights="stream"`` keeps no full pack."""
    from pgw.provision.pack import LINEAR_META_FILE

    full = getattr(prov, "factory_pack_path", None)
    if full is not None:
        return Path(full)
    if (Path(prov.pack_path) / LINEAR_META_FILE).is_file():
        raise ConfigError("schedule='fused' needs the model's int8 weights on disk, which factory_weights='stream' "
                          "does not keep; use factory_weights='pack' (the default) or another schedule")
    return Path(prov.pack_path)


#: The OpenAI code of a request that does not fit the model's context window.
CONTEXT_CODE = "context_length_exceeded"


def _check_context(model: str, rt: Any, prompt_tokens: int, req: Any, rid: str | None) -> None:
    """Refuse (400, ``context_length_exceeded``) a request that does not fit the model's context window, before
    anything of it is reserved or sent: a prompt that leaves no room for one answer token, or a prompt plus the
    legacy ``max_tokens`` beyond the window (as the OpenAI API does). ``max_completion_tokens`` is an upper bound:
    the answer then simply ends at the window (``finish_reason = "length"``). The message names the window and the
    request's sizes; the prompt is never cut."""
    ctx = int(getattr(rt, "max_context", 0) or 0)
    if ctx <= 0:
        return
    details: dict[str, Any] = {"prompt_tokens": int(prompt_tokens), "max_context": ctx, "reason": "context_length"}
    if prompt_tokens >= ctx:
        raise BadRequestError(
            f"this model's maximum context length is {ctx} tokens; your messages are {prompt_tokens} tokens, which "
            "leaves no room for an answer. Shorten the messages", code=CONTEXT_CODE, request_id=rid, details=details)
    legacy = getattr(req, "max_tokens", None)
    if getattr(req, "max_completion_tokens", None) is None and isinstance(legacy, int) and (
            prompt_tokens + legacy > ctx):
        details["max_tokens"] = int(legacy)
        raise BadRequestError(
            f"this model's maximum context length is {ctx} tokens; you requested {prompt_tokens + legacy} tokens "
            f"({prompt_tokens} in the messages, {legacy} in max_tokens). Shorten the messages or lower max_tokens "
            f"to at most {ctx - prompt_tokens} (max_completion_tokens is an upper bound instead: the answer then "
            "ends at the context window)", code=CONTEXT_CODE, request_id=rid, details=details)


@dataclass
class ModelHandle:
    """One model of the engine (public status only)."""

    name: str
    state: str = "new"  # new -> enrolling -> provisioning -> connecting -> ready | failed
    error: str | None = None
    provisioned: Provisioned | None = None
    runtime: Any = None
    factory: FactoryProcess | None = None
    masked_head: bool = False
    ring: str = PREFERRED_RING
    #: the linear schedule of this model for the life of the client (``standard`` / ``fused``; pgw.sdk.schedule):
    #: decided once, at the first start, never changed afterwards (a reconnect keeps it)
    schedule: str = "standard"
    schedule_decision: Any = None
    #: the machine profile applied to this process (:mod:`pgw.sdk.profile`; public values)
    profile: dict[str, Any] | None = None
    #: decode speed of the last answer that finished (tokens after the first, per second) and when (status view)
    last_tok_s: float | None = None
    last_tok_s_at: float | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    ready_event: asyncio.Event = field(default_factory=asyncio.Event)
    start_task: asyncio.Task[None] | None = None
    #: a mask reservation succeeded in this process (the first fill is over)
    masks_seen: bool = False
    #: last provisioning progress line (no secrets: stage and byte counts)
    progress: str | None = None
    requests: int = 0
    verified_requests: int = 0
    integrity_failures: int = 0
    last_verified_at: float | None = None
    last_integrity_failure_at: float | None = None
    started_at: float | None = None
    #: requests waiting for masks, in arrival order (the head polls the stock; see ``Engine._open``)
    mask_waiters: list[asyncio.Event] = field(default_factory=list)
    #: what the request at the head of that queue waits for: ``{"needed", "available", "since"}`` (slots that must
    #: be in stock for it to start, slots in stock at its last look); ``None`` while nothing waits
    mask_wait: dict[str, Any] | None = None
    #: the last admitted request's wait for masks: ``{"seconds", "waited", "at"}`` (seconds from the first look at
    #: the stock to the reservation; ``waited``: the stock was short at least once); timing only, no content
    last_mask_wait: dict[str, Any] | None = None
    #: requests that failed before reaching the provider, by error code (status only; never reported, S12)
    local_errors: dict[str, int] = field(default_factory=dict)
    #: the persisted integrity halt of this (key, model) (:mod:`pgw.sdk.halt`), as last read
    halt: HaltRecord | None = None
    #: why the next request reconnects the model first (credentials refused, client certificate replaced)
    reconnect: str | None = None
    last_reconnect_at: float = 0.0
    #: routing = "signed": the endpoint this model runs on (pgw.sdk.regions.Endpoint), the session pointed at it,
    #: the requests in flight (a model moves only when none is) and the most at once since the last demand report
    endpoint: Any = None
    session: Any = None
    active: int = 0
    peak_active: int = 0
    #: the model's FIFO request gate (pgw.sdk.gate): ordinary requests hold it shared, a run of parallel branches
    #: (n > 1 alternatives, the experimental outline-then-expand answer) exclusive
    gate: ModelGate = field(default_factory=ModelGate)
    demand_reported_at: float = -1e18
    #: mask_box: the engine's link to the customer mask box and this model's lane key there (no local factory)
    mask_box: Any = None
    mask_box_lane: str | None = None
    #: the mask supply as last sampled (:meth:`Engine._supply_loop`): stock, production, demand, a warning
    supply: dict[str, Any] | None = None
    supply_task: asyncio.Task[None] | None = None
    #: request-aware mask production (:class:`pgw.sdk.maskyield.YieldController`) and its task; ``None``: off
    mask_yield: Any = None
    yield_task: asyncio.Task[None] | None = None

    @property
    def parallel(self) -> bool:
        """A run of parallel branches holds the model (requests that arrive meanwhile queue behind it)."""
        return self.gate.exclusive

    def public(self) -> dict[str, Any]:
        """Status view (no secrets, no content)."""
        out: dict[str, Any] = {"model": self.name, "state": self.state, "error": self.error, "progress": self.progress,
                               "masked_head": self.masked_head, "ring": self.ring, "schedule": self.schedule,
                               "schedule_decision": (self.schedule_decision.public()
                                                     if self.schedule_decision is not None else None),
                               "requests": self.requests,
                               "verified_requests": self.verified_requests,
                               "integrity_failures": self.integrity_failures,
                               "requests_waiting_for_masks": len(self.mask_waiters),
                               "mask_wait": dict(self.mask_wait) if self.mask_wait else None,
                               "last_mask_wait": dict(self.last_mask_wait) if self.last_mask_wait else None,
                               "gate": self.gate.public(),
                               "last_integrity_check_ok_at": self.last_verified_at,
                               "last_integrity_failure_at": self.last_integrity_failure_at}
        if self.profile is not None:
            out["profile"] = dict(self.profile)
        if self.last_tok_s is not None:
            out["speed"] = {"tokens_per_s": round(self.last_tok_s, 2), "at": self.last_tok_s_at}
        if self.local_errors:
            out["local_errors"] = dict(self.local_errors)
        if self.halt is not None:
            out["integrity_halt"] = self.halt.public()
        if self.endpoint is not None:
            out["endpoint"] = {"region": self.endpoint.region, "url": self.endpoint.url}
        p = self.provisioned
        if p is not None:
            out["provisioned"] = {"fingerprint": p.fingerprint, "source": p.source, "pack_path": str(p.pack_path),
                                  "hint_dir": str(p.hint_dir) if p.hint_dir else None}
        rt = self.runtime
        if rt is not None:
            out["lane"] = getattr(rt, "lane_state", None)
            with contextlib.suppress(Exception):
                # the lane as it is now: "down" while a lane that was open is lost (the answers then take the
                # slower channel until the client has re-established it), with the reason and the counters
                out["lane"] = rt.lane_now()
                health = rt.lane_health()
                if health is not None:
                    out["lane_health"] = health
                    slow = slow_path_line(health)
                    if slow:
                        out["slow_path"] = slow
            out["fingerprint"] = getattr(rt, "fingerprint", None)
            pc = getattr(rt, "prefix_cache", None)
            if pc is not None:  # counts and sizes only (no keys, no tokens)
                out["prefix_cache"] = pc.status()
            with contextlib.suppress(Exception):
                out["masks_available"] = rt._available_slots() if rt.started else None
            be = getattr(rt, "backend", None)
            if be is not None:
                out["native"] = {"trip_engine": bool(getattr(be, "trip_engine", False)),
                                 "trip_native": bool(getattr(be, "trip_native", False)),
                                 "decode_native": bool(getattr(be, "decode_native", False)),
                                 "prime_check": bool(getattr(be, "prime_check", False))}
                if getattr(rt, "fused2", False):
                    # the fused schedule has its own backend (the four attributes above are the standard one's):
                    # its trips run on the native lane channel and, with the driver installed, its decode passes
                    # in pgw_fast.Fused2Driver; every trip is checked over F_(2^61-1). Counters: out["fused2"]
                    f2p = getattr(rt, "_f2_provider", None)
                    out["native"] = {"trip_engine": False, "schedule": "fused",
                                     "trip_native": hasattr(getattr(f2p, "ch", None), "trip"),
                                     "decode_native": getattr(be, "native_decode", None) is not None,
                                     "prime_check": True}
                with contextlib.suppress(Exception):
                    out["backend"] = {k: v for k, v in be.stats.snapshot().items()
                                      if isinstance(v, int | float | str | bool)}
            with contextlib.suppress(Exception):
                out["breaker"] = rt.breaker.status()
            if getattr(rt, "fused2", False):  # schedule = "fused": public configuration and counters only
                with contextlib.suppress(Exception):
                    out["fused2"] = {k: v for k, v in rt._fused2_status().items()
                                     if isinstance(v, int | float | str | bool | type(None))}
        if self.factory is not None:
            with contextlib.suppress(Exception):
                out["factory"] = self.factory.state()
        if self.supply is not None:
            out["mask_supply"] = dict(self.supply)
        if self.factory is not None:  # request-aware mask production: its counters as they are now
            out["mask_yield"] = {"enabled": False, "setting": "off", "why": "turned off (PGW_MASK_YIELD=0)"}
            if self.mask_yield is not None:
                with contextlib.suppress(Exception):
                    out["mask_yield"] = self.mask_yield.snapshot()
            if "mask_supply" in out:
                out["mask_supply"]["yield"] = out["mask_yield"]
        if self.mask_box is not None and self.mask_box_lane is not None:
            with contextlib.suppress(Exception):
                out["mask_box"] = {"lane": self.mask_box_lane, **self.mask_box.lane_state(self.mask_box_lane),
                                   "trouble": self.mask_box.trouble(self.mask_box_lane)}
        return out


def slow_path_line(health: Any) -> str | None:
    """The plain sentence of ``pgw status`` for a lane that is not serving the round trips, else ``None``."""
    if not isinstance(health, dict) or health.get("state") not in ("down", "not_serving"):
        return None
    why = f" ({health['reason']})" if health.get("reason") else ""
    if health.get("fused"):
        return f"the fused lane is down, retrying{why} (requests fail with a retryable error until it is back)"
    if health["state"] == "not_serving":
        return f"the fast lane is open but the provider does not serve the round trips on it{why}"
    reason = f"{health['reason']}; " if health.get("reason") else ""
    return f"the fast lane is down, retrying ({reason}answers continue on the slower channel)"


def _hint_source(hint: str, fused: bool, scheme: str) -> str:
    """Where the factory takes a missing pks-v3 hint from (``SDKOptions.hint``): ``"auto"`` is ``"provider"`` on
    the fused schedule (the provider's verified ``H``: no local GEMM), ``"local"`` on the standard one (whose
    provider hint, if any, comes from provisioning). On the fused schedule ``"auto"`` stays ``"auto"`` for the
    factory: it times the provider's ``H`` and this machine's own GEMM on the first two linears and takes the
    faster source for each further one (:func:`pgw.provision.client.ensure_provider_hint`, ``auto``)."""
    if scheme != "pks-v3" or not fused or hint not in ("auto", "provider"):
        return "local"
    return "auto" if hint == "auto" else "provider"


def pace_passes(model: Any, floor: float, prepare: bool | None = None) -> None:
    """Make ``model.aforward_batch`` start no earlier than ``floor`` seconds after its previous pass ended (once
    per model; :meth:`Engine._pace_strict_passes`).

    ``prepare`` (default: on unless ``PGW_SPEC_GAP_PREPARE=0``): the wait is idle, so the pass's client-only
    set-up runs in it, on the pass's own thread (``TransformerModel.prepare_pass``: the mask leases of its trips).
    Nothing is sent by it and it takes no row; the first request still leaves no earlier than the floor after the
    previous pass's last reply (the wait that remains after the preparation is slept), and the requests are the
    same ones in the same order."""
    if floor <= 0 or getattr(model, "_pgw_paced", False):
        return
    if prepare is None:
        prepare = os.environ.get("PGW_SPEC_GAP_PREPARE", "1").strip().lower() not in ("0", "false", "no", "off")
    prep = getattr(model, "prepare_pass", None) if prepare else None
    inner = model.aforward_batch
    last = [0.0]

    async def paced(seqs: Any) -> Any:
        wait = last[0] + floor - time.monotonic()
        if wait > 0 and prep is not None:
            try:
                await model.run_plain(prep, seqs, last[0] + floor)
            except Exception as exc:  # timing only: the pass does the same work itself and raises its errors
                log.debug("pass preparation skipped: %s", type(exc).__name__)
            wait = last[0] + floor - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        try:
            return await inner(seqs)
        finally:
            last[0] = time.monotonic()

    model.aforward_batch = paced
    model._pgw_paced = True


class Engine:
    """The in-process gateway of one SDK key (thread-safe; see the module docstring).

    Args:
        key: The parsed SDK key.
        options: Client options.
        provisioner: Provisioning function (default: :func:`pgw.provision.client.provision`, resolved lazily).
        enroll_transport: httpx transport for enrollment (tests).
    """

    def __init__(self, key: SdkKey, options: SDKOptions, *, provisioner: Provisioner | None = None,
                 enroll_transport: Any = None):
        self.key = key
        self.options = options
        self.layout = CacheLayout(options.cache_dir, options.state_dir)
        self.provisioner = provisioner or default_provisioner(options)
        self._enroll_transport = enroll_transport
        self.pid = os.getpid()
        self.session: Session | None = None
        self.store: Any = None
        self.models: dict[str, ModelHandle] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._mu = threading.Lock()
        self._closed = False
        self._session_lock: asyncio.Lock | None = None
        self._settings: Any = None
        self._status_lock = threading.Lock()
        self._status_task: asyncio.Task[None] | None = None
        self._gc_stop = threading.Event()
        self._gc_thread: threading.Thread | None = None
        #: requests that failed before reaching the provider, by error code (never reported, S12)
        self.local_errors: dict[str, int] = {}
        #: persisted integrity halts of this key (S11): a restart does not re-open a halted model
        self.halts = HaltStore(self.layout.session_state_dir(key.key_id_hex), key.key_id_hex)
        #: request coroutines running on the loop (``submit``): cancelled by ``close()``, so no caller waits forever
        self._tasks: set[asyncio.Task[Any]] = set()
        self._cert_task: asyncio.Task[None] | None = None
        #: cached packs deleted and provisioned again after a failed verification (never twice per process)
        self._repaired: set[str] = set()
        #: content-free request reports for the provider's console (``usage_reports``)
        self.reporter: Any = None
        if options.usage_reports:
            from pgw.sdk.reports import Reporter

            self.reporter = Reporter(lambda: self.session)
        #: routing = "signed" (pgw.sdk.directory.EndpointRouter), built at the first model start
        self.router: Any = None
        self._router_checked = False
        self._maintain_task: asyncio.Future[None] | None = None
        self._demand_off = False
        #: mask_box: the link to the customer mask box (pgw.sdk.maskbox; one per mask store), started with the store
        self.mask_box: Any = None

    # ---- event loop ----------------------------------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if os.getpid() != self.pid:
            raise PGWAPIError("this pgw client was created in another process (before a fork); create a new client")
        with self._mu:
            if self._closed:
                raise PGWAPIError("the pgw client is closed")
            if self._loop is None:
                loop = asyncio.new_event_loop()
                started = threading.Event()

                def run() -> None:
                    asyncio.set_event_loop(loop)
                    started.set()
                    loop.run_forever()

                t = threading.Thread(target=run, name="pgw-sdk-loop", daemon=True)
                t.start()
                started.wait()
                self._loop, self._thread = loop, t
            return self._loop

    def submit(self, coro: Coroutine[Any, Any, R]) -> concurrent.futures.Future[R]:
        """Run ``coro`` on the engine loop (from any thread). ``close()`` cancels it if it is still running."""
        try:
            loop = self._ensure_loop()
        except BaseException:
            coro.close()
            raise
        return asyncio.run_coroutine_threadsafe(self._tracked(coro), loop)

    async def _tracked(self, coro: Coroutine[Any, Any, R]) -> R:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            return await coro
        finally:
            if task is not None:
                self._tasks.discard(task)

    def closed_error(self, request_id: str | None = None) -> PGWAPIError:
        """The error of a request stopped because its client was closed (``close()``, interpreter exit)."""
        return APIConnectionError("the request was stopped because the pgw client was closed", request_id=request_id)

    def call(self, coro: Coroutine[Any, Any, R], timeout_s: float | None = None) -> R:
        """Run ``coro`` on the engine loop and wait for its result (blocking)."""
        fut = self.submit(coro)
        try:
            return fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise APITimeoutError("the request timed out") from exc
        except concurrent.futures.CancelledError:
            raise self.closed_error() from None
        except BaseException:
            if not fut.done():
                fut.cancel()
            raise

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """The engine loop (started on first use)."""
        return self._ensure_loop()

    # ---- session, store ------------------------------------------------------------------------
    async def ensure_session(self, *, force: bool = False) -> Session:
        """The enrolled session (enrolls on first use; ``force`` enrolls again)."""
        if self._session_lock is None:
            self._session_lock = asyncio.Lock()
        async with self._session_lock:
            if self.session is None or force:
                self.layout.ensure()
                self.session = await asyncio.to_thread(
                    ensure_session, self.key, self.layout, force=force, transport=self._enroll_transport,
                    timeout_s=min(60.0, self.options.timeout_s))
            return self.session

    async def _ensure_row_sessions(self, name: str, fingerprint: str) -> None:
        """A row split (``row_provider_keys``): enroll with every further provider (each over its own key's
        pinned CA; one session directory per key) and check that each serves model ``name`` with the pack
        ``fingerprint``. The sessions are kept for :meth:`_model_config`."""
        keys = tuple(self.options.row_provider_keys)
        if not keys:
            return
        from pgw.sdk.keys import parse_key

        have: list[Session] | None = self.__dict__.get("_row_sessions")
        if have is None:
            parsed = [parse_key(k) for k in keys]
            ids = [self.key.key_id_hex, *(k.key_id_hex for k in parsed)]
            urls = [self.key.service_url, *(k.service_url for k in parsed)]
            if len(set(ids)) != len(ids) or len(set(urls)) != len(urls):
                raise ConfigError("row_provider_keys: every key must be of a different provider (and not api_key's)")
            self.layout.ensure()
            have = [await asyncio.to_thread(ensure_session, k, self.layout, transport=self._enroll_transport,
                                            timeout_s=min(60.0, self.options.timeout_s)) for k in parsed]
            self.__dict__["_row_sessions"] = have
        for j, s in enumerate(have, start=1):
            e = s.model_entry(name)
            if e is None or str(e.get("fingerprint", "")).lower() != fingerprint:
                raise NotFoundError(f"row split: provider {j + 1} of {len(have) + 1} does not serve model {name!r} "
                                    "with the same weights as the first", details={"model": name})

    def _gateway_settings(self, session: Session) -> Any:
        from urllib.parse import urlsplit

        from pgw.gateway.config import GatewaySettings

        egress: list[str] = []
        for s in (session, *(self.__dict__.get("_row_sessions") or ())):  # a row split: every provider's lane
            u = urlsplit(s.service_url)
            if s.lane and u.scheme == "https" and u.hostname:
                egress.append(f"https://{u.hostname}:{int(s.lane['port'])}")
        return GatewaySettings(
            models=[], models_file=None, maskstore_root=self.layout.masks_dir(self.key.key_id_hex),
            allow_dev_modes=False, allow_anonymous=False, audit_log_file=None,
            noise_monitor=True, noise_monitor_fail_closed=True, egress_allowlist=egress, require_service_tls=True,
            prime_check=self._prime_check(), pack_verify="full", mask_reservation="incremental", mask_chunk_slots=8,
            # processes with the same key and cache directory share the mask store: admission counts every
            # process's promised masks, so a running answer's extensions never find its stock taken by another
            mask_ledger_dir=self.layout.session_dir(self.key.key_id_hex) / "mask-ledger",
            mask_admission=self.options.mask_admission,
            # with mask_admission="overcommit" (PGW_PROMPT_STREAM=0 turns it off): a long prompt whose masks are not
            # all in stock starts when the masks of its first chunk exist and takes the rest as the factory makes
            # them (_prompt_stream); a prompt whose masks are in stock runs as one pass, as always
            mask_prompt_stream=self._prompt_stream(),
            mask_prompt_stream_on_demand=self._prompt_stream_on_demand(),
            mask_prompt_stream_wait_s=self._prompt_stream_wait(),
            drain_timeout_s=2.0,  # close() cancels the requests still running first
            default_max_tokens=512, max_tokens_limit=32768, maskstore_gc_interval_s=0,
            dashboard_enabled=False, console_enabled=False, setup_mode=False,
            config_dir=self.layout.session_dir(self.key.key_id_hex),
            data_dir=self.layout.session_dir(self.key.key_id_hex),
        )

    def _prime_check(self) -> bool | None:
        """``None``: auto (p31 with the TripEngine). Strict speculation with masked filler rows makes no padded call,
        so the p31 check stays valid there, but the gateway's auto rule refuses p31 for any fixed-row mode: it is
        asked for explicitly, with the native trip stack only (which runs the prime check)."""
        if self.options.speculation != "off" and self.options.native:
            return True
        return None

    def _open_store(self) -> Any:
        from pgw.maskstore.admin import open_store
        from pgw.maskstore.config import MaskStoreSettings
        from pgw.maskstore.keys import write_key_file

        kid = self.key.key_id_hex
        sdir = ensure_private_dir(self.layout.session_state_dir(kid))
        ensure_private_dir(self.layout.session_dir(kid))
        root = ensure_private_dir(self.layout.masks_dir(kid))
        kek = sdir / "masks.kek"
        with file_lock(sdir / ".kek.lock"):
            if not kek.exists():
                write_key_file(kek)
        extra: dict[str, Any] = {}
        if self.options.mask_box is not None:  # segments from the box are sealed to this key and signed by the box
            from pgw.maskstore.keys import RecipientKeyPair

            rkf = sdir / "maskbox-recipient.key"
            with file_lock(sdir / ".kek.lock"):
                if not rkf.exists():
                    RecipientKeyPair.generate(rkf)
            extra["recipient_key_file"] = rkf
        settings = MaskStoreSettings(root=root, key_provider="file", key_file=kek, counter="file",
                                     counter_file=sdir / "masks.counter", allow_no_external_counter=False,
                                     low_water_slots=64, **extra)
        return open_store(settings)

    def _ensure_mask_box(self) -> Any:
        """The link to the customer mask box (``mask_box``), started once the store is open (None: no box)."""
        if self.options.mask_box is None or self.store is None:
            return None
        if self.mask_box is None:
            from pgw.maskbox.common import PairingString
            from pgw.sdk.maskbox import MaskBoxLink

            kid = self.key.key_id_hex
            self.mask_box = MaskBoxLink(PairingString.parse(self.options.mask_box),
                                        state_file=self.layout.session_state_dir(kid) / "maskbox.json",
                                        store=self.store, work_dir=self.layout.factory_dir(kid),
                                        audit=self.options.mask_box_audit).start()
        return self.mask_box

    def _lane_spec(self, h: ModelHandle) -> Any:
        """What the box must make for ``h``: exactly what its gateway reserves under (pgw.maskbox.common.LaneSpec)."""
        from pgw.maskbox.common import LaneSpec

        rt, prov = h.runtime, h.provisioned
        assert prov is not None
        fused = h.schedule == "fused"
        prime = bool(getattr(getattr(rt, "backend", None), "prime_check", False))
        variant = getattr(prov, "variant_path", None) is not None
        return LaneSpec(fingerprint=str(getattr(rt, "fingerprint", None) or prov.fingerprint).lower(),
                        pack_fingerprint=str(getattr(prov, "base_fingerprint", None) or prov.fingerprint).lower(),
                        ring=h.ring, check_field="p61" if fused else ("p31" if prime else "ring"),
                        masked_head=bool(h.masked_head and not fused), schedule="fused2" if fused else "standard",
                        variant_fingerprint=str(prov.fingerprint).lower() if variant else None, model=h.name)

    def _start_mask_box_lane(self, h: ModelHandle) -> None:
        """Register ``h``'s lane with the box (its target is the local factory's) with this laptop's auditor."""
        from pgw.maskbox.audit import SegmentAuditor

        link = self._ensure_mask_box()
        prov = h.provisioned
        assert link is not None and prov is not None
        spec = self._lane_spec(h)
        fused = spec.schedule == "fused2"
        auditor = SegmentAuditor(spec, fused_pack_path(prov) if fused else (prov.factory_pack_path or prov.pack_path),
                                 variant_path=getattr(prov, "variant_path", None),
                                 tables_cache_dir=self._tables_dir(prov) if fused else None,
                                 mode=self.options.mask_box_audit)
        target, _low = self._mask_levels(h.runtime)
        per_token = int(self.options.spec_rows) if self._spec_mode(h.name) != "off" else 1  # masks per token
        link.add_lane(spec, target_slots=target, auditor=auditor, slots_per_token=per_token)
        h.mask_box, h.mask_box_lane = link, spec.key
        log.info("model %s: masks from the mask box at %s (lane %s); no local mask factory", h.name,
                 link.pairing.address, spec.key)

    def _start_local_factory(self, h: ModelHandle, why: str) -> None:
        """``mask_box_fallback="local"``: the box cannot deliver; the local factory starts (for the client's life)."""
        if h.factory is not None:
            return
        log.warning("model %s: %s; starting the local mask factory (mask_box_fallback='local')", h.name, why)
        h.factory = FactoryProcess(self._factory_plan(h), stall_s=self.options.factory_stall_s,
                                   maskgen_stall_s=self.options.maskgen_stall_s).start()
        with contextlib.suppress(RuntimeError):  # no running loop (a synchronous caller): no supply watch
            self._watch_supply(h)

    def _store_error(self, exc: PGWError) -> PGWAPIError:
        """The mask store cannot be opened (its database, key or rollback counter is damaged or was changed outside
        the library). Never repaired automatically: the counter is what stops an old copy of the store from serving
        used masks again. The message says how to start over."""
        kid = self.key.key_id_hex
        err = from_pgw_error(exc)
        if _disk_full(exc.message):
            return InternalServerError(f"the mask store of this API key cannot be opened: the disk holding "
                                       f"{self.layout.root} is full ({exc.message}). Free disk space there and retry",
                                       code=err.code)
        return type(err)(
            f"the mask store of this API key cannot be opened safely ({exc.message}). Nothing was sent. If its files "
            "were damaged (a full disk, a crash, a partial copy of the cache), stop every process using this cache "
            f"and delete {self.layout.masks_dir(kid)} together with masks.kek and masks.counter in "
            f"{self.layout.session_state_dir(kid)} to start over (the stored masks are discarded; enrollment and "
            "model files are kept)", code=err.code)

    def _start_gc(self, interval_s: float = 300.0) -> None:
        """Mask store housekeeping (shred consumed segments, close dead leases) in a daemon thread, at start and
        every ``interval_s``. Every process sharing the store may run it (the store serializes it)."""
        if self._gc_thread is not None:
            return

        def loop() -> None:
            while not self._gc_stop.is_set():
                store = self.store
                if store is None:
                    return
                try:
                    store.gc()
                except Exception as exc:  # never kill the thread
                    log.warning("mask store gc failed: %s", getattr(exc, "message", type(exc).__name__))
                self._gc_stop.wait(interval_s)

        self._gc_thread = threading.Thread(target=loop, name="pgw-sdk-gc", daemon=True)
        self._gc_thread.start()

    # ---- models --------------------------------------------------------------------------------
    async def list_models(self) -> list[str]:
        """Models the provider serves to this key and this release supports."""
        from pgw.sdk.options import PREVIEW_ENV, SUPPORTED_MODELS, preview_models

        s = await self.ensure_session()
        names = [str(m.get("name", "")).lower() for m in s.models]
        preview = preview_models() if os.environ.get(PREVIEW_ENV, "").strip() else ()
        return [n for n in (*SUPPORTED_MODELS, *preview) if n in names]

    async def ensure_model(self, model: str) -> ModelHandle:
        """The model's handle, started (enroll, provision, connect, factory) on first use.

        The start-up runs as its own task: a caller that gives up (a short per-request ``timeout``) does not cancel
        a provisioning that is under way; the next request waits for the same start-up."""
        name = canonical_model(model)
        h = self.models.get(name)
        if h is None:
            h = self.models[name] = ModelHandle(name)
        if h.state == "ready":
            if h.reconnect is None and self.router is not None:
                self._maybe_switch(h)
            if h.reconnect is None:
                return h
            t = h.start_task
            if t is None or t.done():
                t = h.start_task = asyncio.get_running_loop().create_task(self._reconnect(h))
            await asyncio.shield(t)
            return h
        t = h.start_task
        if t is None or t.done():
            if (t is not None and not t.cancelled() and t.exception() is None
                    and h.state in ("ready", "connecting")):
                return h
            t = h.start_task = asyncio.get_running_loop().create_task(self._start_guarded(h))
        await asyncio.shield(t)
        return h

    # ---- region routing (routing = "signed"; pgw.sdk.directory, docs/sdk/wan.md) --------------------------------
    def _directory_pin(self, session: Session) -> bytes | None:
        """The pinned directory key: the SDK key's own (version 2), else the one the enrollment response carried
        over the CA-pinned channel. A mismatch keeps the key's pin (and says so)."""
        own = getattr(self.key, "directory_key", None)
        sent = bytes.fromhex(session.directory_key) if session.directory_key else None
        if own is not None:
            if sent is not None and sent != own:
                log.warning("the provider's endpoint directory key differs from the one this SDK key pins; using the "
                            "key's")
            return bytes(own)
        return sent

    def _ensure_router(self, session: Session) -> Any:
        if self.options.routing != "signed" or self._router_checked:
            return self.router
        self._router_checked = True
        pin = self._directory_pin(session)
        if pin is None:
            log.warning("routing='signed' but the provider pins no endpoint directory key: using %s only",
                        session.service_url)
            return None
        from pgw.sdk.directory import DIRECTORY_PATH, EndpointRouter, VersionStore

        def fetch(url: str) -> bytes:
            with dataclasses.replace(session, service_url=url).http_client(timeout_s=10.0) as c:
                r = c.get(DIRECTORY_PATH)
                if r.status_code != 200:
                    raise ConnectionError(f"HTTP {r.status_code}")
                return bytes(r.content)

        vs = VersionStore(self.layout.session_state_dir(self.key.key_id_hex) / "endpoint-directory.json")
        self.router = EndpointRouter(session.service_url, pin, fetch, versions=vs,
                                     refresh_s=self.options.routing_refresh_s, probe_s=self.options.routing_refresh_s)
        return self.router

    async def _route(self, h: ModelHandle, session: Session, fingerprint: str) -> Session:
        """``session`` pointed at the endpoint this (re)starting model should use (routing = "signed")."""
        router = self._ensure_router(session)
        if router is None:
            return session
        await asyncio.to_thread(router.maintain)
        ep = await asyncio.to_thread(router.select, fingerprint, h.endpoint)
        if h.endpoint is not None and ep.url != h.endpoint.url:
            router.switches += 1
        h.endpoint = ep
        if ep.url == session.service_url:
            h.session = session
            return session
        lp = router.lane_port(ep.url)
        routed = dataclasses.replace(session, service_url=ep.url,
                                     lane={"transport": "tcp", "port": lp} if lp else None)
        if lp and self._settings is not None:
            from urllib.parse import urlsplit

            origin = f"https://{urlsplit(ep.url).hostname}:{lp}"
            if origin not in self._settings.egress_allowlist:  # the lane of a verified directory entry
                self._settings = self._settings.model_copy(
                    update={"egress_allowlist": [*self._settings.egress_allowlist, origin]})
        h.session = routed
        log.info("model %s: endpoint %s (%s)", h.name, ep.region, ep.url)
        return routed

    def _maybe_switch(self, h: ModelHandle) -> None:
        """Between requests (none in flight on this model): move it if the router prefers another endpoint; refresh
        and probe in the background when due (never on the request path)."""
        r = self.router
        if r is None or h.endpoint is None:
            return
        if (r.refresh_due() or r.probe_due()) and (self._maintain_task is None or self._maintain_task.done()):
            self._maintain_task = asyncio.ensure_future(asyncio.to_thread(r.maintain))
        if h.active > 0 or h.provisioned is None:
            return
        alt = r.preferred_switch(h.provisioned.fingerprint, h.endpoint)
        if alt is not None:
            h.reconnect = f"endpoint switch to {alt.region}"

    def _report_demand(self, h: ModelHandle) -> None:
        """At most hourly per model: the content-free demand record (model, endpoint label, RTT bucket, peak
        streams; pgw.placement.telemetry) to the endpoint in use, from a daemon thread; failures are dropped."""
        r = self.router
        if r is None or h.endpoint is None or not self.options.usage_reports or self._demand_off:
            return
        now = time.monotonic()
        if now - h.demand_reported_at < 3600.0:
            return
        rec = r.demand_record(h.name, h.endpoint.url)
        if rec is None:
            return
        rec["peak_streams"] = min(256, max(1, h.peak_active))
        h.demand_reported_at, h.peak_active = now, h.active
        sess = h.session or self.session

        def send() -> None:
            from pgw.sdk.directory import DEMAND_REPORT_PATH

            try:
                assert sess is not None  # (None: dropped like any other failure)
                with sess.http_client(timeout_s=10.0) as c:
                    if c.post(DEMAND_REPORT_PATH, json=rec).status_code == 404:
                        self._demand_off = True  # the provider does not take demand reports
            except Exception:  # noqa: S110 - best effort, never affects a request
                pass

        threading.Thread(target=send, name="pgw-sdk-demand", daemon=True).start()

    async def _reconnect(self, h: ModelHandle) -> None:
        """Stop the model's runtime and start it again (enrolling again if the provider refuses the session): after
        the provider refused this installation's credentials, or after a re-enrollment replaced them."""
        async with h.lock:
            reason, h.reconnect = h.reconnect, None
            if reason is None or h.state != "ready":
                return
            log.warning("model %s: reconnecting to the provider (%s)", h.name, reason)
            h.last_reconnect_at = time.monotonic()
            old, fac = h.runtime, h.factory
            h.state, h.runtime, h.factory = "new", None, None
            h.ready_event.clear()
            if old is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(old.stop(), timeout=30.0)
            if fac is not None:  # restarted with the session's new files once the model is ready again
                await asyncio.to_thread(fac.stop)
            if reason.startswith(_REFUSED):
                try:  # the provider refused the session itself: a new one (a revoked key fails here, clearly)
                    await self.ensure_session(force=True)
                except BaseException as exc:
                    h.state = "failed"
                    h.error = getattr(exc, "message", None) or type(exc).__name__
                    raise
        await self._start_guarded(h)

    def _note_auth_failure(self, h: ModelHandle, exc: PGWError) -> None:
        """The provider refused the session's credentials during a request: the next request reconnects (and enrolls
        again if needed; a revoked key then fails with a clear AuthenticationError). At most once per minute."""
        if h.state == "ready" and h.reconnect is None and time.monotonic() - h.last_reconnect_at > 60.0:
            h.reconnect = f"{_REFUSED} ({exc.message})"

    async def _start_guarded(self, h: ModelHandle) -> None:
        async with h.lock:
            if h.state in ("ready", "connecting"):
                return
            try:
                await asyncio.wait_for(self._start_model(h), timeout=self.options.ready_timeout_s)
            except TimeoutError as exc:
                h.state, h.error = "failed", "start-up timed out"
                raise NotReadyError(f"model {h.name!r} did not become ready within "
                                    f"{self.options.ready_timeout_s:.0f}s") from exc
            except BaseException as exc:
                h.state = "failed"
                h.error = getattr(exc, "message", None) or type(exc).__name__
                self._write_status()
                if isinstance(exc, PGWAPIError):
                    raise
                if isinstance(exc, PGWError):
                    raise from_pgw_error(exc) from exc
                raise

    async def _start_model(self, h: ModelHandle) -> None:
        old = h.runtime
        if old is not None and not getattr(old, "started", False):  # a failed earlier attempt
            h.runtime = None
            with contextlib.suppress(Exception):
                await old.stop()
        from pgw.sdk.options import check_variant_options

        check_variant_options(self.options, h.name)  # a model variant refuses what it does not run with, up front
        h.state = "enrolling"
        session = await self.ensure_session()
        entry = session.model_entry(h.name)
        if entry is None:
            session = await self.ensure_session(force=True)  # the provider may serve it since enrollment
            entry = session.model_entry(h.name)
        if entry is None:
            why = await asyncio.to_thread(provider_refusal, session, h.name)
            raise NotFoundError(f"the provider does not serve model {h.name!r} to this API key"
                                + (f": the provider refused it at start-up ({why})" if why else ""),
                                details={"model": h.name, **({"refused": why} if why else {})})
        h.state = "provisioning"
        self.layout.ensure()
        ensure_private_dir(self.layout.models_dir)
        rerouted = (self.router is not None and h.provisioned is not None
                    and h.provisioned.fingerprint == str(entry["fingerprint"]).lower())
        if rerouted:  # routing: a restart on another endpoint keeps the model's artifacts and head decision
            assert h.provisioned is not None  # rerouted checked it
            await self._start_provisioned(h, session, entry, h.provisioned)
            return
        # the masked LM head is decided first: a provisioned hint store covers the head linear only when asked
        h.masked_head = await self._decide_masked_head(session, str(entry["fingerprint"]).lower())
        self._write_status()

        def progress(msg: str) -> None:
            h.progress = str(msg)[:200]
            log.info("provisioning %s: %s", h.name, msg)
            self._write_status_soon()

        pkw: dict[str, Any] = {"session": session, "cache_dir": self.layout.models_dir, "progress": progress}
        if _accepts(self.provisioner, "masked_head"):
            pkw["masked_head"] = h.masked_head
        try:
            raw = await asyncio.to_thread(self.provisioner, h.name, **pkw)
        except Exception as exc:
            if not isinstance(exc, AuthError) and str(getattr(exc, "code", "")) not in _AUTH_CODES:
                raise
            # the provider refused the cached session (its token or certificate is gone): enroll again once
            session = pkw["session"] = await self.ensure_session(force=True)
            raw = await asyncio.to_thread(self.provisioner, h.name, **pkw)
        prov = adapt(raw, model=h.name)
        if prov.fingerprint != str(entry["fingerprint"]).lower():
            raise IntegrityError(f"provisioned artifacts of {h.name!r} do not match the provider's fingerprint",
                                 details={"model": h.name})
        h.provisioned = prov
        await self._start_provisioned(h, session, entry, prov, pkw)

    async def _start_provisioned(self, h: ModelHandle, session: Session, entry: dict[str, Any], prov: Provisioned,
                                 pkw: dict[str, Any] | None = None) -> None:
        """The rest of :meth:`_start_model` once the model's artifacts are provisioned: store, schedule, ring, the
        endpoint (routing), the runtime."""
        from pgw.gateway.metrics import GatewayMetrics
        from pgw.gateway.runtime import ModelRuntime

        if self.store is None:
            try:
                self.store = await asyncio.to_thread(self._open_store)
            except PGWError as exc:
                raise self._store_error(exc) from exc
            self._start_gc()
            self._ensure_mask_box()
        await self._ensure_row_sessions(h.name, prov.fingerprint)  # a row split: the further providers
        if self._settings is None:
            self._settings = self._gateway_settings(session)
        if h.schedule_decision is None:  # once per model and client: the reference never changes afterwards
            h.schedule_decision = await self._decide_schedule(session, entry, prov)
            h.schedule = h.schedule_decision.schedule
        if h.schedule == "fused":
            from pgw.sdk.schedule import FUSED_RING

            h.ring = FUSED_RING
        else:
            h.ring = self._pick_ring(entry)
        from pgw.sdk import profile as _profile

        # the machine profile pgw setup chose for this link (sets only what the environment leaves unset)
        h.profile = _profile.apply(self.options.state_dir, h.name, self.key.service_url)
        apply_native_env(self.options.native)
        # striping of the trip lane (opt-in): the lane client built below reads PGW_LANE_STRIPES
        # (pgw.wire.service_lane); an option that differs from the environment is written there
        from pgw.wire.service_lane import lane_stripes_from_env

        try:
            env_stripes = lane_stripes_from_env()
        except ValueError:
            env_stripes = -1
        if int(self.options.lane_stripes) != env_stripes:
            os.environ["PGW_LANE_STRIPES"] = str(int(self.options.lane_stripes))
        session = await self._route(h, session, prov.fingerprint)
        mode = self._spec_mode(h.name)
        if mode in ("draft", "tree") or (mode == "engine" and self.options.engine_draft_model):
            # the draft pack, off the loop
            try:
                await asyncio.to_thread(self._draft_model_config, h.name)
            except ConfigError as exc:
                if not self.options.speculation_auto:
                    raise
                # turned on by the mask box, not by the user: run without it rather than fail the model
                self._spec_off.add(h.name)
                log.warning("model %s: speculation (on by default with a mask box) is off: no draft model (%s)",
                            h.name, exc.message)
        cfg = self._model_config(h, session, prov)
        self._settings.validate_policy([cfg])
        h.state = "connecting"
        repaired = False
        for attempt in (0, 1, 2):
            rt = ModelRuntime(cfg, self._settings, mask_store=self.store, metrics=GatewayMetrics(enabled=False))
            rt.prefix_cache_factory = functools.partial(self._prefix_cache_factory, rt)
            rt.mask_wait_hook = functools.partial(self._prompt_mask_wait, h, asyncio.get_running_loop())
            self._bind_halt(h, rt)
            try:
                await rt.start()
            except Exception as exc:
                if isinstance(exc, AuthError) or str(getattr(exc, "code", "")) in _AUTH_CODES:
                    if attempt == 2:
                        raise
                    # the provider no longer accepts the service token or certificate (rotated, lost, revoked):
                    # enroll again once (a revoked key then fails there with a clear AuthenticationError)
                    session = await self._route(h, await self.ensure_session(force=True), prov.fingerprint)
                    cfg = self._model_config(h, session, prov)
                    continue
                if (repaired or rt.fingerprint or not self._in_cache(prov.pack_path)
                        or not _damaged_pack(exc) or str(prov.pack_path) in self._repaired):
                    raise
                self._repaired.add(str(prov.pack_path))  # at most once per pack and process
                # the cached gateway pack failed its verification (or could not be read) before anything was sent:
                # a damaged or partly copied cache. Delete it and provision it again once; the new copy is checked
                # the same way against the pinned fingerprint
                repaired = True
                log.warning("model %s: the cached model files are damaged (%s); downloading them again", h.name,
                            getattr(exc, "message", None) or type(exc).__name__)
                await asyncio.to_thread(shutil.rmtree, prov.pack_path, True)
                if pkw is None:
                    pkw = {"session": self.session, "cache_dir": self.layout.models_dir}
                    if _accepts(self.provisioner, "masked_head"):
                        pkw["masked_head"] = h.masked_head
                prov = adapt(await asyncio.to_thread(self.provisioner, h.name, **pkw), model=h.name)
                if prov.fingerprint != str(entry["fingerprint"]).lower():
                    raise IntegrityError(f"provisioned artifacts of {h.name!r} do not match the provider's "
                                         "fingerprint", details={"model": h.name}) from exc
                h.provisioned = prov
                cfg = self._model_config(h, session, prov)
                continue
            break
        h.runtime = rt
        h.started_at = time.time()
        if rt.started:
            self._on_ready(h)
        else:  # connecting in the background (the runtime retries): requests wait for it
            asyncio.get_running_loop().create_task(self._await_ready(h))

    def _in_cache(self, path: Path) -> bool:
        """Whether ``path`` is a provisioned artifact inside this cache (never a pack the application supplied)."""
        try:
            return Path(path).resolve().is_relative_to(self.layout.models_dir.resolve())
        except OSError:
            return False

    async def _await_ready(self, h: ModelHandle) -> None:
        rt = h.runtime
        while rt is not None and not rt.started and rt.state == "connecting":
            await asyncio.sleep(0.5)
        if rt is not None and rt.started:
            self._on_ready(h)
        elif rt is not None:
            h.state, h.error = "failed", rt.last_error

    def _on_ready(self, h: ModelHandle) -> None:
        if self._spec_mode(h.name) != "off":
            self._pace_strict_passes(h.runtime)
        h.state = "ready"
        h.error = None
        h.ready_event.set()
        lane_client: Any = getattr(h.runtime, "client", None)
        if lane_client is not None and callable(getattr(lane_client, "lane_health", None)):
            # the fast lane lost or back: the status file says so at once (written off the calling thread, which
            # may be the one sending a round trip)
            lane_client.lane_listener = lambda: threading.Thread(
                target=self._write_status, name="pgw-sdk-lane-status", daemon=True).start()
        if self._cert_task is None or self._cert_task.done():
            self._cert_task = asyncio.get_running_loop().create_task(self._cert_loop(), name="pgw-sdk-cert")
        if self.options.mask_box is not None and h.mask_box_lane is None:
            try:  # masks come from the customer's mask box: no local factory (unless the fallback starts it)
                self._start_mask_box_lane(h)
            except Exception as exc:  # the stock still serves; status and the next request's error show it
                h.error = f"mask box: {getattr(exc, 'message', None) or exc}"
                log.error("mask box lane for %s not started: %s", h.name, h.error)
        elif self.options.mask_box is None and self.options.factory and h.factory is None:
            try:
                h.factory = FactoryProcess(self._factory_plan(h), stall_s=self.options.factory_stall_s,
                                           maskgen_stall_s=self.options.maskgen_stall_s).start()
                self._watch_supply(h)
            except Exception as exc:  # the stock still serves; status shows it
                log.error("mask factory for %s not started: %s", h.name, getattr(exc, "message", type(exc).__name__))
        self._write_status()

    def _pace_strict_passes(self, rt: Any) -> None:
        """Strict speculation: start a pass no earlier than ``spec_pass_gap_ms`` after the previous pass ended.

        The provider sees the gap between the last reply of one pass and the first request of the next. It holds the
        client's work between passes, which differs a little between the answer's passes and the dummy passes after
        it, most of all at the boundary, where the application wakes up with its answer (measured in the security
        review 2026-11, S20: ``benchmarks/sdk_dummy_pass_timing.py``). With the floor every gap below it looks the
        same. Rows, trips and outputs are unchanged; only the start of each forward pass waits."""
        floor = float(self.options.spec_pass_gap_ms) / 1e3
        model = getattr(getattr(rt, "generator", None), "model", None)
        if self.options.speculation == "off" or model is None:
            return
        pace_passes(model, floor)

    async def _decide_schedule(self, session: Session, entry: dict[str, Any], prov: Provisioned) -> Any:
        """``schedule`` (pgw.sdk.schedule): standard, fused, or auto (link measured once, now)."""
        from pgw.sdk.schedule import FUSED_RING, decide

        o = self.options
        served = "fused" in (entry.get("schedules") or ()) and str(entry.get("fused_ring", FUSED_RING)) == FUSED_RING
        if getattr(prov, "variant_path", None) is not None:  # a model variant runs the fused (hybrid) schedule only
            if not served:
                raise NotFoundError(f"the provider does not serve the fused schedule of model variant "
                                    f"{entry.get('name')!r}", details={"model": entry.get("name")})
            return await asyncio.to_thread(decide, "fused", fused_served=True, arch=None, session=session,
                                           rtt_threshold_ms=o.schedule_auto_rtt_ms, margin=o.schedule_auto_margin)
        arch = None
        if o.schedule == "auto" and served:
            from pgw.modelpack import ModelPack

            def read_arch() -> Any:
                p = ModelPack.open(prov.pack_path, verify="fingerprint")
                try:
                    return p.arch
                finally:
                    with contextlib.suppress(Exception):
                        p.close()

            arch = await asyncio.to_thread(read_arch)
        d = await asyncio.to_thread(decide, o.schedule, fused_served=served, arch=arch, session=session,
                                    rtt_threshold_ms=o.schedule_auto_rtt_ms, margin=o.schedule_auto_margin)
        log.info("model %s: schedule %s (%s: %s)", entry.get("name"), d.schedule, d.requested, d.reason)
        return d

    @staticmethod
    def _pick_ring(entry: dict[str, Any]) -> str:
        rings = [str(r) for r in (entry.get("rings") or [])]
        if entry.get("ring"):
            rings.append(str(entry["ring"]))
        if PREFERRED_RING in rings or not rings:
            return PREFERRED_RING
        k32 = [r for r in rings if r.upper().startswith("K32")]
        return k32[0] if k32 else rings[0]

    async def _decide_masked_head(self, session: Session, fp: str) -> bool:
        mode = self.options.masked_head
        if mode == "off":
            return False
        from pgw.modelpack.masked_head import head_fingerprint

        served = await self._served_fingerprints(session)
        ok = head_fingerprint(fp) in served
        if mode == "on" and not ok:
            raise NotFoundError("masked_head='on' but the provider does not serve the masked LM head of this model")
        return ok

    async def _served_fingerprints(self, session: Session) -> set[str]:
        from pgw.wire.client import ClientConfig, ComputeClient

        cc = ClientConfig(base_url=session.service_url, token=session.token(), ca_file=session.ca_file,
                          client_cert_file=session.client_cert_file, client_key_file=session.client_key_file,
                          request_timeout_s=min(60.0, self.options.timeout_s), max_retries=2,
                          user_agent="pgw-sdk/1")
        client = ComputeClient(cc)
        try:
            models = await client.models()
        except PGWError as exc:
            log.warning("cannot list the provider's models (%s); masked LM head off", exc.message)
            return set()
        finally:
            with contextlib.suppress(Exception):
                await client.aclose()
        return {str(m.fingerprint) for m in getattr(models, "models", ())}

    def _model_config(self, h: ModelHandle, session: Session, prov: Provisioned) -> Any:
        from pgw.gateway.config import GatewayModelConfig

        o = self.options
        https = session.service_url.startswith("https://")
        if o.lane == "off":
            lane = "off"
        elif o.lane == "auto" and session.lane is not None and https and session.ca_file is not None:
            lane = "tls"
        else:
            lane = "stream"
        kw: dict[str, Any] = {
            "name": h.name, "pack_path": prov.pack_path, "fingerprint": prov.fingerprint, "mode": "masked",
            "ring": h.ring, "service_url": session.service_url, "service_token_file": session.token_file,
            "service_ca_file": session.ca_file, "client_cert_file": session.client_cert_file,
            "client_key_file": session.client_key_file, "service_timeout_s": min(120.0, o.timeout_s),
            "service_max_retries": 3, "freivalds_rate": 1.0, "max_concurrent_sessions": o.max_concurrent,
            "max_queue": 256, "queue_timeout_s": o.timeout_s, "device": "cpu", "lane": lane,
            "local_linears": "off", "float_ops": "native",
            "head_mode": "provider_int8" if h.masked_head else "gateway",
            "prefix_cache": "conversation" if self._prefix_on(h) else "off",
            "kv_cache": "int8" if o.kv_cache == "int8" else "exact",
        }
        if h.schedule == "fused":
            if lane != "tls" and not (o.extra or {}).get("fused_lane_uds"):
                raise NotFoundError("schedule='fused' needs the provider's TCP+TLS trip lane (none was offered)")
            # fused2 + the folded head (head_mode provider_int8 with fused2) + layer 0's qkv local: 2L trips;
            # the pinned fused reference (migration 8 bits, derived from the verified pack like the provider's)
            kw.update({"schedule": "fused2", "head_mode": "provider_int8", "fused2_local_qkv0": True,
                       "fused2_migrate_bits": 8, "prefix_cache": "off", "float_ops": "native",
                       "pack_path": fused_pack_path(prov)})
            if getattr(prov, "variant_path", None) is not None:  # a model variant: its verified tables, its pin
                kw.update({"fused2_variant_path": prov.variant_path, "fused2_variant_fingerprint": prov.fingerprint,
                           "fingerprint": str(prov.base_fingerprint)})
            tables = (o.extra or {}).get("fused2_tables")
            if tables:  # precomputed, pinned gateway tables: the gateway never opens the int8 pack
                kw.update({"pack_path": prov.pack_path, "fused2_tables_path": Path(tables["path"]),
                           "fused2_tables_sha256": str(tables["sha256"])})
            else:
                kw["fused2_tables_cache_dir"] = self._tables_dir(prov)
        if o.kv_cache == "bf16":  # the native formulation with bfloat16 KV storage (native drivers kept)
            kw["float_ops"] = "native-bf16kv"
        rows: list[Session] = self.__dict__.get("_row_sessions") or []
        if rows:  # a row split (row_provider_keys): each further provider with its own session's credentials
            if h.schedule == "fused":
                raise NotFoundError("a row split over several providers runs the standard schedule only")
            if lane == "tls" and not all(s.lane is not None and s.ca_file is not None
                                         and s.service_url.startswith("https://") for s in rows):
                kw["lane"] = "stream"  # a provider without the TCP+TLS lane: every provider's stream channel
            kw["row_providers"] = [
                {"service_url": s.service_url, "service_token_file": s.token_file, "service_ca_file": s.ca_file,
                 "client_cert_file": s.client_cert_file, "client_key_file": s.client_key_file} for s in rows]
        kw.update(self._spec_config(h.name))
        if self._prompt_stream() and h.schedule != "fused" and kw.get("spec_rows") is None:
            # the streamed prompt pass runs in chunks (read here: the engine reads the variable once, at import)
            raw = os.environ.get("PGW_PREFILL_CHUNK_ROWS", "").strip()
            kw["prefill_chunk_rows"] = int(raw) if raw.isdigit() and int(raw) > 0 else PROMPT_STREAM_CHUNK_ROWS
        return GatewayModelConfig(**kw)

    def _prompt_stream(self) -> bool:
        """The streamed prompt pass: on whenever ``mask_admission="overcommit"`` (``PGW_PROMPT_STREAM=0`` turns
        it off; ``1`` or ``always`` without overcommit admission warns and stays off). A prompt longer than one
        chunk of the prompt pass (``PGW_PREFILL_CHUNK_ROWS``, default here 256 rows) whose masks the stock does
        not hold starts when the stock covers its first chunk and reserves each later chunk's masks when that
        chunk starts, waiting for the factory when the stock is short. The chunked prompt pass changes the
        pattern of the prompt's trips (public sizes: SPEC 9.4d). Live, 7B, 3,999 prompt rows, an empty stock,
        2026-12-03: first token after 126 s instead of 258 s."""
        raw = os.environ.get("PGW_PROMPT_STREAM", "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        over = self.options.mask_admission == "overcommit"
        if raw in ("1", "true", "yes", "on", "always") and not over and not self.__dict__.get("_prompt_stream_warned"):
            self.__dict__["_prompt_stream_warned"] = True
            log.warning("PGW_PROMPT_STREAM=%s needs mask_admission='overcommit'; prompts are not streamed", raw)
        return over

    @staticmethod
    def _prompt_stream_on_demand() -> bool:
        """Chunk only the prompts whose masks are not in stock at admission (the default: a prompt in stock runs
        as one pass, which is faster). ``PGW_PROMPT_STREAM=always`` chunks every long prompt pass."""
        return os.environ.get("PGW_PROMPT_STREAM", "").strip().lower() != "always"

    @staticmethod
    def _prompt_stream_wait() -> float:
        """``PGW_PROMPT_STREAM_WAIT_S``: how long a prompt chunk waits for the mask factory before the request
        fails (the gateway's ``mask_prompt_stream_wait_s``, 300 s when not set)."""
        raw = os.environ.get("PGW_PROMPT_STREAM_WAIT_S", "").strip()
        try:
            return min(3600.0, max(0.0, float(raw))) if raw else 300.0
        except ValueError:
            return 300.0

    def _prompt_mask_wait(self, h: ModelHandle, loop: asyncio.AbstractEventLoop, slots: int) -> None:
        """A streamed prompt pass waits for ``slots`` more masks (called from the event loop or from a worker
        thread): the factory refills now whatever its low-water mark, at full rate."""
        fac = h.factory
        demand = getattr(fac.plan, "demand_file", None) if fac is not None else None
        if demand is not None and self.options.factory:
            write_demand(demand, int(slots))
        my = h.mask_yield
        if my is not None:
            with contextlib.suppress(RuntimeError):  # the loop is closing
                loop.call_soon_threadsafe(my.kick)

    def _spec_mode(self, model: str | None) -> str:
        """The speculation mode of ``model``: the option, except when the mask box turned it on by default
        (``speculation_auto``) and the model is itself the draft model, or no draft model could be had."""
        mode = str(self.options.speculation)
        if mode == "off" or not getattr(self.options, "speculation_auto", False) or model is None:
            return mode
        try:
            name = canonical_model(str(model))
        except Exception:
            return mode
        if name in self.__dict__.setdefault("_spec_off", set()):
            return "off"
        from pgw.sdk.draft_models import draft_model_for

        try:
            draft_model_for(name)
        except ConfigError:  # the model is the draft itself (or has none)
            return "off"
        return mode

    @property
    def _spec_off(self) -> set[str]:
        out: set[str] = self.__dict__.setdefault("_spec_off", set())
        return out

    def _spec_config(self, model: str | None = None) -> dict[str, Any]:
        """Strict speculation (``speculation``, opt-in): fixed ``spec_rows`` rows per verify pass, strict pass
        count (dummy passes after the answer), masked filler rows. The prompt-lookup draft proposes whenever a
        context match of at least 2 tokens exists: the rows are fixed, so a rejected proposal costs nothing more
        than the filler row it replaces. ``"draft_head"``: ``draft_head_path``, else the head pinned for
        ``model`` (``pgw.sdk.draft_heads``: shipped file or cache copy checked against its SHA-256)."""
        o = self.options
        if Engine._spec_mode(self, model) == "off":  # (unbound in tests: an options-only stand-in)
            return {}
        r = int(o.spec_rows)
        kw: dict[str, Any] = {"spec_rows": r, "spec_strict_passes": True, "spec_tokens": r - 1,
                              "spec_min_tokens": r - 1}
        if o.speculation == "lookup":
            kw.update(spec_lookup=4, spec_lookup_min_n=2)
        elif o.speculation in ("draft", "tree"):
            kw.update(self._draft_model_config(model))
            if o.speculation == "tree":
                from pgw.sdk.draft_models import default_tree

                kw["spec_tree"] = default_tree(r)
        elif o.speculation == "engine":
            # every source this client has: the lookup (suffixes of up to 8 tokens), the model's pinned head
            # (or draft_head_path) and, with engine_draft_model, the local draft model
            kw.update(spec_engine=True, spec_lookup=8)
            path = o.draft_head_path
            if path is None:
                from pgw.sdk.draft_heads import PINNED_DRAFT_HEADS, resolve_draft_head

                if str(model) in PINNED_DRAFT_HEADS:
                    layout = getattr(self, "layout", None)
                    path = resolve_draft_head(str(model), cache_dir=None if layout is None else layout.models_dir)
                else:
                    log.info("model %s: no draft head ships for it; the speculation engine runs on lookup%s", model,
                             " and the draft model" if o.engine_draft_model else " only")
            if path is not None:
                kw.update(draft_head_path=path)
            if o.engine_draft_model:
                kw.update(self._draft_model_config(model))
                if getattr(o, "engine_draft_ahead", False):  # its steps run while the round is in flight
                    kw["spec_draft_ahead"] = True
        else:
            path = o.draft_head_path
            if path is None:
                from pgw.sdk.draft_heads import resolve_draft_head

                layout = getattr(self, "layout", None)
                path = resolve_draft_head(str(model), cache_dir=None if layout is None else layout.models_dir)
            # the head drafts; a prompt-lookup match that fills the whole chain replaces its drafts
            kw.update(draft_backend="feature_head", draft_head_path=path, spec_lookup=4, spec_lookup_min_n=2)
        return kw

    def _draft_model_config(self, model: str | None) -> dict[str, Any]:
        """``speculation="draft"`` / ``"tree"``: the local draft model (``pgw.sdk.draft_models``: ``draft_pack_path``,
        else the pinned Qwen2.5-0.5B pack, derived once from its public checkpoint and fingerprint-checked). Fails at
        start-up with a clear error; never falls back to another mode."""
        memo: dict[str, dict[str, Any]] = self.__dict__.setdefault("_draft_cfgs", {})
        key = str(model)
        if key not in memo:
            memo[key] = self._pick_draft_engine(key)
        return dict(memo[key])

    def _pick_draft_engine(self, model: str) -> dict[str, Any]:
        """``draft_engine``: the llama.cpp GGUF (``"llamacpp"``, or ``"auto"`` when available), else the pgw pack.
        ``"auto"`` logs a warning naming why it uses the pack; ``"llamacpp"`` raises instead."""
        o = self.options
        engine = getattr(o, "draft_engine", "auto")
        if engine != "torch" and o.draft_pack_path is None:
            from pgw.sdk.draft_models import resolve_draft_gguf

            layout = getattr(self, "layout", None)
            try:
                gguf = resolve_draft_gguf(model, cache_dir=None if layout is None else layout.models_dir)
                return {"draft_gguf_path": gguf, "draft_backend": "llamacpp"}
            except ConfigError as exc:
                if engine == "llamacpp":
                    raise
                log.warning("speculation=%r: the llama.cpp draft is unavailable (%s); using the pgw draft pack "
                            "(same answers, slower drafting)", o.speculation, exc.message)
        return {"draft_pack_path": self._draft_pack(model), "draft_backend": "auto"}

    def _draft_pack(self, model: str) -> Path:
        """The verified draft pack of ``model`` (resolved once per client and model)."""
        memo: dict[str, Path] = self.__dict__.setdefault("_draft_packs", {})
        if model not in memo:
            from pgw.sdk.draft_models import resolve_draft_pack

            layout = getattr(self, "layout", None)
            memo[model] = resolve_draft_pack(model, cache_dir=None if layout is None else layout.models_dir,
                                             draft_pack_path=self.options.draft_pack_path)
        return memo[model]

    def _prefix_on(self, h: ModelHandle) -> bool:
        """KV prefix reuse (:mod:`pgw.sdk.prefix_cache`): explicit ``True`` (with or without the masked LM head), or
        ``"auto"`` without the masked head (the earlier default; with the masked head it stays opt-in: see
        ``research/reviews/prefix-cache.md``)."""
        p = self.options.prefix_cache
        if h.schedule == "fused":
            return False
        return p is True or (p == "auto" and not h.masked_head)

    def _prefix_cache_factory(self, rt: Any, cfg: Any) -> Any:
        """The runtime's prefix cache: the multi-entry, longest-prefix client cache (RAM only)."""
        from pgw.sdk.prefix_cache import ClientPrefixCache, auto_budget_bytes, kv_token_bytes

        o = self.options
        if o.prefix_cache_mb == "auto":  # from this machine's memory and the model (pgw sdk serve)
            arch = rt.model.arch
            context = int(getattr(rt, "max_context", 0) or arch.max_position_embeddings)
            budget = auto_budget_bytes(kv_token_bytes(arch), context)
        else:
            budget = int(float(o.prefix_cache_mb) * (1 << 20))
        return ClientPrefixCache(max_bytes=budget, ttl_s=float(o.prefix_cache_ttl_s),
                                 max_entries=int(cfg.prefix_cache_max_entries))

    # ---- mask supply: status numbers and the run-time scaler (pgw.sdk.sizing) ------------------------------
    def _watch_supply(self, h: ModelHandle) -> None:
        if h.supply_task is None or h.supply_task.done():
            h.supply_task = asyncio.get_running_loop().create_task(self._supply_loop(h), name="pgw-sdk-supply")
        self._watch_yield(h)

    def _watch_yield(self, h: ModelHandle) -> None:
        """Request-aware mask production (``mask_yield``, :mod:`pgw.sdk.maskyield`): one controller per factory."""
        fac = h.factory
        if fac is None or getattr(fac.plan, "yield_dir", None) is None:
            return
        if h.yield_task is not None and not h.yield_task.done():
            h.yield_task.cancel()  # the controller of a factory that was replaced (a reconnect)
        from pgw.sdk.maskyield import YieldController

        h.mask_yield = YieldController(h, reserve_slots=self.options.mask_yield_reserve_slots,
                                       force=self.options.mask_yield is True)
        h.yield_task = asyncio.get_running_loop().create_task(h.mask_yield.run(), name="pgw-sdk-mask-yield")

    async def _supply_loop(self, h: ModelHandle, poll_s: float | None = None) -> None:
        """Every few seconds, whatever the requests do (its timing does not depend on them): sample the stock and
        the factory's output, publish the numbers in ``status()``, and scale the factory when demand has outrun
        supply for a while (:meth:`_supply_tick`)."""
        from pgw.sdk.sizing import SupplyTracker

        poll = float(poll_s if poll_s is not None else os.environ.get("PGW_SDK_SUPPLY_POLL_S", "") or 5.0)
        tracker = SupplyTracker()
        state: dict[str, Any] = {"cooldown_until": 0.0, "steps": 0, "exhausted": False}
        while h.factory is not None:
            await asyncio.sleep(poll)
            try:
                await self._supply_tick(h, tracker, state)
            except asyncio.CancelledError:
                raise
            except Exception:  # the supply watch must never disturb a request
                log.debug("mask supply watch error", exc_info=True)

    async def _supply_tick(self, h: ModelHandle, tracker: Any, state: dict[str, Any]) -> None:
        from pgw.sdk import sizing

        fac, rt = h.factory, h.runtime
        if fac is None or rt is None or not getattr(rt, "started", True):
            return
        avail = int(await asyncio.to_thread(rt._available_slots))
        fst = await asyncio.to_thread(fac.state)
        totals, tput = _as_dict(fst.get("totals")), _as_dict(fst.get("throughput"))
        produced = int(sum(int(_as_dict(t).get("slots") or 0) for t in totals.values()))
        seg_rate = max((float(v) for v in tput.values() if isinstance(v, int | float)), default=0.0)
        plan = fac.plan
        now = time.monotonic()
        tracker.observe(now, avail, produced, len(h.mask_waiters), int(plan.target_slots))
        made, demand = tracker.rates()
        cpus = available_cpus() or 1
        short = bool(tracker.short)
        supply: dict[str, Any] = {
            "scheme": plan.scheme, "workers": plan.workers, "threads": plan.threads,
            "decode_threads": getattr(plan, "decode_threads", None),
            "max_slots_per_s": float(getattr(plan, "max_slots_per_s", 0.0) or 0.0) or None,
            "fill_slots_per_s": float(getattr(plan, "fill_slots_per_s", 0.0) or 0.0) or None,
            "layout_reason": getattr(plan, "layout_reason", "") or None,
            "stock_slots": avail, "target_slots": int(plan.target_slots),
            "production_slots_per_s": round(made, 2), "demand_slots_per_s": round(demand, 2),
            "segment_slots_per_s": round(seg_rate, 2) or None,
            "requests_waiting_for_masks": len(h.mask_waiters), "short": short,
            "autoscale": bool(self.options.mask_autoscale), "assist": self.options.mask_assist,
            "scale_steps": int(state["steps"]), "updated_at": time.time(), "warning": None,
        }
        ctl = h.mask_yield
        if ctl is not None and getattr(plan, "yield_dir", None) is not None:
            supply["yield"] = await asyncio.to_thread(ctl.snapshot)
            if short and not h.mask_waiters and ctl.held_recently(sizing.SCALE_WINDOW_S):
                # the factory was held back for requests during the window: what it made then is not what it can
                # make, and no request waits for masks (one that does releases the factory at once)
                short = supply["short"] = False
        else:
            supply["yield"] = {"enabled": False, "setting": "off", "why": "turned off (PGW_MASK_YIELD=0)"}
        if h.supply is not None and h.supply.get("last_scale"):
            supply["last_scale"] = h.supply["last_scale"]
        if short:
            capacity = max(made, seg_rate)
            supply["warning"] = sizing.supply_warning(plan.scheme, capacity, max(demand, capacity), cpus,
                                                      plan.workers * plan.threads, self.options.mask_assist)
        if (short and self.options.mask_autoscale and fac.owner and now >= float(state["cooldown_until"])
                and not state["exhausted"]):
            new = self._scaled_plan(h) if int(state["steps"]) < sizing.MAX_SCALE_STEPS else None
            if new is not None and (new[0].scheme, new[0].workers, new[0].threads) == (
                    plan.scheme, plan.workers, plan.threads):
                new = None  # the plan it already runs: a restart would only cost its start and its segment
            if new is None:
                state["exhausted"] = True
                log.warning("model %s: mask demand (%.1f slots/s) exceeds supply (%.1f slots/s) and this machine has "
                            "nothing more to give the mask factory. %s", h.name, demand, made, supply["warning"])
            elif _defer_restart(state, fst, produced, now):
                supply["scale_pending"] = True  # the segment being made is committed first (bounded wait)
            else:
                state.pop("defer", None)
                plan2, what = new
                log.warning("model %s: mask demand (%.1f slots/s) exceeds supply (%.1f slots/s): mask factory scaled, "
                            "%s", h.name, demand, made, what)
                await asyncio.to_thread(fac.replan, plan2)
                state["steps"] = int(state["steps"]) + 1
                state["cooldown_until"] = now + 120.0
                tracker.reset()
                supply.update(scheme=plan2.scheme, workers=plan2.workers, threads=plan2.threads,
                              scale_steps=state["steps"], last_scale=what)
        changed = h.supply is None or any(h.supply.get(k) != supply.get(k) for k in ("short", "scheme", "workers",
                                                                                      "threads", "scale_steps"))
        h.supply = supply
        if changed:
            self._write_status()
        else:
            self._write_status_soon()

    def _scaled_plan(self, h: ModelHandle) -> tuple[FactoryPlan, str] | None:
        """The factory's next plan when it cannot keep up (:func:`pgw.sdk.sizing.scale_step`), or ``None``.
        Provider-assisted masks only with ``mask_assist="auto"``, on the standard schedule, and when the link
        ``pgw setup`` measured for this provider makes them worth it."""
        from pgw.sdk import sizing
        from pgw.sdk.setup import saved_plan

        fac = h.factory
        assert fac is not None
        plan = fac.plan
        cpus = available_cpus() or 1
        pinned = _profile_factory_cpus(1)
        if pinned:  # the same-zone profile: the factory grows over its own cores, never onto the decode cores
            cpus = len(pinned)
        if plan.scheme == "plain":
            # cores, not hyperthreads: a second mask thread on a core that already runs one makes next to nothing,
            # and the step costs the factory's restart (its start and the segment in progress) in the middle of
            # the fill a request waits for
            from pgw.sdk.options import physical_cores

            cpus = max(1, cpus * physical_cores() // max(1, available_cpus() or 1))
        ok = False
        if self.options.mask_assist == "auto" and plan.scheme == "plain" and plan.schedule == "standard" \
                and plan.factory_weights == "pack":
            with contextlib.suppress(Exception):
                saved = saved_plan(self.options.state_dir, h.name)
                ln = _as_dict(saved.get("link"))
                if saved.get("service_url") == self.key.service_url and ln.get("down_mbit") and ln.get("up_mbit"):
                    link = sizing.LinkInfo(float(ln["rtt_ms"]), float(ln["down_mbit"]), float(ln["up_mbit"]))
                    specs = [(str(s.id.key), int(s.out_features), int(s.in_features))
                             for s in h.runtime.pack.linear_specs()]
                    shape = sizing.ModelShape.from_linears(h.name, specs)
                    ok = sizing.assist_ok(shape, sizing.detect_machine(), link, head=True)
        step = sizing.scale_step(plan.scheme, plan.workers, plan.threads, cpus, assist_ok=ok)
        if step is None:
            return None
        scheme, workers, threads, what = step
        return self._factory_plan(h, scheme=scheme, workers=workers, threads=threads), what

    def _factory_plan(self, h: ModelHandle, *, scheme: str | None = None, workers: int | None = None,
                      threads: int | None = None) -> FactoryPlan:
        o = self.options
        assert h.provisioned is not None and self.session is not None
        rt = h.runtime
        kid = self.key.key_id_hex
        sdir = self.layout.session_state_dir(kid)
        prime = bool(getattr(getattr(rt, "backend", None), "prime_check", False))
        fused = h.schedule == "fused"
        scheme = scheme or o.scheme_for(fused)
        saved = self._saved_plan(h, scheme, fused)
        workers, threads, lay = self._mask_layout(h, scheme, fused, saved, workers, threads)
        target, low = self._mask_levels(rt, scheme, saved_target=saved.get("target_slots"))
        seg = max(16, min(o.segment_slots_for(scheme), target))
        note = getattr(self, "_stock_note", None)
        target_why = str(note[1]) if note and note[0] == target else (
            "mask_target_slots was set explicitly" if o.mask_target_slots is not None else "")
        hint_key = None
        if scheme == "pks-v3":
            hint_key = h.provisioned.hint_key_file or (sdir / "pks-hint.key")
        s = h.session or self.session  # routing: the factory's maskgen goes to the model's endpoint
        prov = h.provisioned
        state_dir = self.layout.factory_dir(kid) / prov.fingerprint[:16]
        stream = getattr(prov, "factory_weights", "pack") == "stream"
        if fused and stream:
            from pgw.core.errors import ConfigError

            raise ConfigError("schedule='fused' needs the int8 weights for its K56 masks (factory_weights='pack')")
        if o.factory_weights == "stream" and not stream:
            from pgw.core.errors import ConfigError

            raise ConfigError("factory_weights='stream' needs the provider provisioner (it provisions the weight-free "
                              "gateway pack and the hint without keeping the int8 weights)")
        return FactoryPlan(
            model=h.name, pack_path=prov.pack_path if stream else (prov.factory_pack_path or prov.pack_path),
            ring=h.ring,
            state_dir=state_dir, demand_file=state_dir / "demand.json",
            # (automatic: the factory is given the directory; whether it is used follows the idle-state hold)
            yield_dir=state_dir / "yield" if o.mask_yield is not False else None,
            store_root=self.layout.masks_dir(kid), kek_file=sdir / "masks.kek", counter_file=sdir / "masks.counter",
            scheme=scheme, check_field="p31" if prime else "ring", masked_head=h.masked_head and not fused,
            workers=max(1, int(workers)), threads=max(1, int(threads)), nice=o.nice_for(scheme),
            target_slots=target, low_water_slots=low, segment_slots=seg,
            first_segment_slots=max(16, min(o.first_segment_slots_for(scheme), seg)),
            service_url=s.service_url, token_file=s.token_file, ca_file=s.ca_file,
            client_cert_file=s.client_cert_file, client_key_file=s.client_key_file,
            # fused: its own pks-v3 hint over the fused2 linears (built locally by the factory on first use)
            hint_dir=(self.layout.models_dir / h.provisioned.fingerprint[:16] / "hint-fused" if fused else
                      h.provisioned.hint_dir or (self.layout.models_dir / h.provisioned.fingerprint[:16] / "hint")),
            hint_key_file=hint_key, factory_weights="stream" if stream else "pack",
            weights_source=o.factory_weights_source,
            pack_fingerprint=getattr(prov, "base_fingerprint", None) or prov.fingerprint, hf_repo=prov.hf_repo,
            variant_path=getattr(prov, "variant_path", None),
            tables_cache_dir=self._tables_dir(prov) if fused else None,
            hf_revision=prov.hf_revision, check_stock_segments=int(o.check_stock_segments),
            hint_work=self._hint_work(rt) if scheme == "pks-v3" else (),
            hint_source=_hint_source(o.hint, fused, scheme),
            store_fingerprint=getattr(rt, "fingerprint", None) or None, schedule="fused2" if fused else "standard",
            # one private set per worker start and per failed or aborted segment
            check_stock_private=max(8, 2 * int(workers) + 2),
            cpus=_profile_factory_cpus(max(1, int(workers)) * max(1, int(threads))),
            cold_above_slots=self._cold_above(rt, target), target_reason=target_why,
            max_slots_per_s=float(lay.get("max_slots_per_s") or 0.0),
            decode_threads=lay.get("decode_threads"), fill_slots_per_s=float(lay.get("fill_slots_per_s") or 0.0),
            layout_reason=str(lay.get("layout_reason") or ""))

    def _mask_layout(self, h: ModelHandle, scheme: str, fused: bool, saved: dict[str, Any], workers: int | None,
                     threads: int | None) -> tuple[int, int, dict[str, Any]]:
        """``(workers, threads, the rest of the layout)`` of a model's factory: what was passed (the run-time
        scaler), else ``mask_workers`` / ``mask_threads``, else what ``pgw setup`` saved, else (plain) the
        automatic layout for this machine (:func:`pgw.sdk.sizing.plain_layout`: one single-thread process per
        core for masks, fewer when memory or the stock's disk carry fewer). The rest: ``decode_threads`` (the
        factory's thread budget while a request decodes), ``max_slots_per_s`` (the disk's rate),
        ``fill_slots_per_s`` (expected) and ``layout_reason``."""
        o = self.options
        if scheme != "plain":
            w = workers if workers is not None else o.mask_workers if o.mask_workers is not None else int(
                saved.get("workers") or o.workers_for(scheme))
            t = threads if threads is not None else o.mask_threads if o.mask_threads is not None else int(
                saved.get("threads") or o.threads_for(scheme))
            return int(w), int(t), {}
        from pgw.sdk import sizing

        ew = workers if workers is not None else o.mask_workers
        et = threads if threads is not None else o.mask_threads
        scaled = workers is not None or threads is not None
        rt = h.runtime
        lay: Any = None
        try:
            specs = [(str(s.id.key), int(s.out_features), int(s.in_features)) for s in rt.pack.linear_specs()]
            shape = sizing.ModelShape.from_linears(h.name, specs)
            head = bool(shape.head_m)
            mach = self.__dict__.get("_machine_info")
            if mach is None:
                mach = self.__dict__["_machine_info"] = sizing.detect_machine()
            mbps = o.mask_store_mbps if o.mask_store_mbps is not None else saved.get("disk_write_mbps")
            mach = dataclasses.replace(mach, disk_write_mbps=float(mbps) if mbps else None)
            lay = sizing.plain_layout(shape, mach, head=head, budget=_profile_threads(scheme),
                                      segment_slots=o.segment_slots_for(scheme), k=int(rt.ring.k),
                                      per_core=bool(o.mask_per_core))
            if not scaled and ew is None and et is None and saved.get("layout_reason") and saved.get("workers"):
                # what pgw setup chose on this machine (with the model's files and the disk it measured)
                w, t = int(saved["workers"]), int(saved.get("threads") or 1)
                cap = 0.0 if o.mask_store_mbps == 0 else float(
                    lay.max_slots_per_s if o.mask_store_mbps else saved.get("max_slots_per_s") or 0.0)
                return w, t, {"decode_threads": int(saved.get("decode_threads") or 0) or None,
                              "max_slots_per_s": cap,
                              "fill_slots_per_s": float(saved.get("fill_slots_per_s") or 0.0),
                              "layout_reason": str(saved["layout_reason"])}
            lay = lay.explicit(shape, mach.kernel, ew, et, head)
            self.__dict__["_mask_workers_extra"] = (int(lay.workers) - 1) * sizing.worker_bytes(
                shape, head, o.segment_slots_for(scheme), int(rt.ring.k))
        except Exception:  # sizing only: an unreadable pack or machine means the plain defaults
            log.debug("automatic mask layout not available", exc_info=True)
        if lay is None:
            w = int(ew if ew is not None else saved.get("workers") or o.workers_for(scheme))
            t = int(et if et is not None else saved.get("threads") or o.threads_for(scheme))
            return w, t, {}
        return int(lay.workers), int(lay.threads), {
            "decode_threads": int(lay.decode_threads), "max_slots_per_s": float(lay.max_slots_per_s),
            "fill_slots_per_s": float(lay.slots_per_s),
            "layout_reason": "scaled at run time" if scaled else str(lay.reason)}

    def _saved_plan(self, h: ModelHandle, scheme: str, fused: bool) -> dict[str, Any]:
        """What ``pgw setup`` sized for this model on this machine (workers, threads, stock target), when it was
        for the same provider, schedule and mask scheme; else ``{}`` (the defaults apply)."""
        from pgw.sdk.setup import saved_plan

        try:
            rec = saved_plan(self.options.state_dir, h.name)
            plan = _as_dict(rec.get("plan"))
            if (rec.get("service_url") == self.key.service_url and plan.get("scheme") == scheme
                    and rec.get("schedule") == ("fused" if fused else "standard")):
                return plan
        except Exception:  # pragma: no cover - a damaged file means the defaults
            log.debug("setup.json not used", exc_info=True)
        return {}

    def _mask_levels(self, rt: Any, scheme: str | None = None, saved_target: Any = None) -> tuple[int, int]:
        """``(target, low water)`` of a model's mask stock (``mask_target_slots`` or the ``mask_store_gb`` budget).
        Default low water: plain the target minus one segment (local masks are made whenever a segment fits: the stock
        is topped up while idle and during an answer, so the next request finds it full); encrypted half the target
        (fewer, larger provider runs)."""
        o = self.options
        target = o.mask_target_slots
        if target is None and o.mask_store_on_disk:
            from pgw.sdk import sizing

            # a stock for long prompts, kept on disk: one request of the model's whole context unless a budget was
            # asked for; the disk limits it, memory does not (pgw.sdk.sizing.on_disk_target, _cold_above)
            slot = max(1, self._slot_bytes(rt))
            typical = 256 + 256 * (int(o.spec_rows) if o.speculation != "off" else 1) + 16
            ctx = getattr(rt, "max_context", None)
            target, why = sizing.on_disk_target(
                slot, int(ctx) if isinstance(ctx, int) and ctx > 0 else None,
                budget_gb=float(o.mask_store_gb) if sizing.budget_set(o) else None,
                disk=self._stock_fit(rt, slot, on_disk=True)[0],
                at_least=int(saved_target) if isinstance(saved_target, int) and saved_target > 0 else 0,
                floor=typical)
            note = (int(target), why)
            if getattr(self, "_stock_note", None) != note:  # said once per size
                self._stock_note = note
                log.info("mask stock target: %d slots (%.1f GB): %s", target, target * slot / 1e9, why)
        if target is None:
            from pgw.sdk import sizing

            slot = max(1, self._slot_bytes(rt))
            budget = int(max(64, min(16384, (o.mask_store_gb * 1e9) // slot)))
            why = f"the mask_store_gb budget of {o.mask_store_gb:g} GB"
            if isinstance(saved_target, int) and saved_target > 0:
                target, why = int(saved_target), "sized by pgw setup"
                if sizing.budget_set(o) and budget < target:  # a smaller budget asked for now wins over setup's
                    target, why = budget, (f"the mask_store_gb budget of {o.mask_store_gb:g} GB, smaller than the "
                                           f"{int(saved_target)} slots pgw setup sized")
            else:
                target = budget
            # whatever chose it, the stock must fit this machine's memory and disk (pgw.sdk.sizing.stock_fit)
            fit = self._stock_fit(rt, slot)
            typical = 256 + 256 * (int(o.spec_rows) if o.speculation != "off" else 1) + 16
            target, limited = fit.cap(target, floor=typical)
            why = limited or why
            note = (int(target), why)
            if getattr(self, "_stock_note", None) != note:  # said once per size
                self._stock_note = note
                log.info("mask stock target: %d slots (%.1f GB): %s", target, target * slot / 1e9, why)
        if target is None:  # pragma: no cover - unreachable; keeps the type narrow
            target = 64
        low = o.mask_low_water_slots
        if low is None:
            scheme = scheme or o.scheme_for(bool(getattr(rt, "fused2", False)))
            seg = max(16, min(o.segment_slots_for(scheme), target))
            low = max(1, target - seg) if scheme == "plain" else max(1, target // 2)
        return int(target), int(min(low, target))

    def _cold_above(self, rt: Any, target: int) -> int | None:
        """``mask_store_on_disk``: the stock level from which new segments are dropped from the page cache (what
        memory holds beside the model's files and the client, :func:`pgw.sdk.sizing.stock_fit`); ``None`` when
        the option is off, the whole target fits memory, or the memory is not known."""
        if not self.options.mask_store_on_disk or self.options.mask_target_slots is not None:
            return None
        try:
            mem = self._stock_fit(rt, max(1, self._slot_bytes(rt)), on_disk=True)[1]
        except Exception:  # pragma: no cover - defensive: the segments then stay cached
            return None
        if mem.slots is None or mem.slots >= int(target):
            return None
        return max(0, int(mem.slots))

    def _stock_fit(self, rt: Any, slot: int, on_disk: bool = False) -> Any:
        """The largest mask stock this machine carries for ``rt``'s model (memory beside the model's int8 weights
        and the client, and the disk; :func:`pgw.sdk.sizing.stock_fit`). Measured once per engine and slot size.
        ``on_disk`` (``mask_store_on_disk``): ``(what the disk alone holds, at the on-disk share; what memory alone
        holds)`` instead."""
        import shutil

        from pgw.sdk import sizing

        cache: dict[Any, Any] = self.__dict__.setdefault("_stock_fits", {})
        # the private memory of the mask factory's processes beyond the first (pgw.sdk.sizing.worker_bytes)
        extra = int(self.__dict__.get("_mask_workers_extra", 0) or 0)
        if (slot, on_disk, extra) in cache:
            return cache[(slot, on_disk, extra)]
        model = free = None
        stock_on_disk = 0
        try:
            model = int(sum(int(s.out_features) * int(s.in_features) for s in rt.pack.linear_specs()))
        except Exception:
            log.debug("model size unknown for the stock guard", exc_info=True)
        try:
            state = Path(self.layout.state)  # the mask stores live under <state>/sessions/<key>/masks
            free = int(shutil.disk_usage(state).free)
            stock_on_disk = sum(f.stat().st_size for d in (state / "sessions").glob("*/masks")
                                for f in d.rglob("*") if f.is_file())
        except OSError:
            log.debug("free disk unknown for the stock guard", exc_info=True)
        mem = sizing._memory_bytes() if model is not None else None
        if on_disk:
            cache[(slot, True, extra)] = (
                sizing.stock_fit(slot, disk_free_bytes=free, stock_bytes_on_disk=stock_on_disk,
                                 disk_share=sizing.ON_DISK_DISK_SHARE),
                sizing.stock_fit(slot, mem_bytes=mem, model_bytes=model or 0, other_bytes=extra))
        else:
            cache[(slot, False, extra)] = sizing.stock_fit(
                slot, mem_bytes=mem, model_bytes=model or 0, disk_free_bytes=free,
                stock_bytes_on_disk=stock_on_disk, other_bytes=extra)
        return cache[(slot, on_disk, extra)]

    def _tables_dir(self, prov: Any) -> Path | None:
        """The fused tables' shared, memory-mapped cache (:mod:`pgw.modelpack.table_cache`): the gateway and every
        factory process map one copy instead of deriving and holding their own (``shared_tables``; bit-identical)."""
        if not getattr(self.options, "shared_tables", True):
            return None
        return Path(self.layout.models_dir) / str(getattr(prov, "base_fingerprint", None) or prov.fingerprint)[:16] \
            / "fused-tables"

    @staticmethod
    def _hint_work(rt: Any) -> tuple[tuple[str, int], ...]:
        """``(linear key, rows x columns)`` of the runtime pack's linears: the weights of the hint build's progress
        (public shapes)."""
        try:
            tables = getattr(rt, "_f2_tables", None) if getattr(rt, "fused2", False) else None
            if tables is not None:  # fused: the hint covers the fused2 linears (file-safe keys, as the factory's)
                return tuple((str(lin.key).replace("/", "-"), int(lin.m) * int(lin.n)) for lin in tables.all_linears())
            return tuple((str(s.id.key), int(s.out_features) * int(s.in_features)) for s in rt.pack.linear_specs())
        except Exception:  # pragma: no cover - progress without a percentage
            return ()

    @staticmethod
    def _slot_bytes(rt: Any) -> int:
        try:
            tables = getattr(rt, "_f2_tables", None) if getattr(rt, "fused2", False) else None
            if tables is not None:  # fused: every fused2 linear's outputs (the folded head included), K56
                return int(sum(int(lin.m) for lin in tables.all_linears()) * rt.ring.k // 8)
            specs = rt.pack.linear_specs()
            return int(sum(int(s.out_features) for s in specs) * rt.ring.k // 8)
        except Exception:  # pragma: no cover - defensive
            return 4 << 20

    # ---- client certificate --------------------------------------------------------------------------
    async def _cert_loop(self) -> None:
        """Keep the session's mTLS client certificate valid for the life of the engine: renewed at 2/3 of its
        lifetime (``POST /pgw/v1/enroll/renew``, loaded into the live TLS contexts), enrolled again once it has
        expired (e.g. the machine slept past it; the models then reconnect), and reloaded when another process
        sharing the cache renewed it. Failures are retried with back-off (logged; requests keep working while the
        current certificate is valid)."""
        from pgw.wire.client import client_cert_validity, reload_client_cert

        failures = 0
        loaded: int | None = None
        while True:
            s = self.session
            if s is None or s.client_cert_file is None or s.client_key_file is None \
                    or not s.service_url.startswith("https://"):
                return
            try:
                mtime = s.client_cert_file.stat().st_mtime_ns
            except OSError:
                mtime = None
            if loaded is not None and mtime is not None and mtime != loaded:
                with contextlib.suppress(Exception):  # another process renewed the shared pair
                    await asyncio.to_thread(reload_client_cert, s.client_cert_file, s.client_key_file)
            loaded = mtime
            w = client_cert_validity(s.client_cert_file)
            if w is None:
                await asyncio.sleep(CERT_CHECK_S)
                continue
            due = w[0] + (w[1] - w[0]) * 2.0 / 3.0
            if time.time() < due:
                await asyncio.sleep(max(1.0, min(due - time.time(), CERT_CHECK_S)))
                continue
            try:
                outcome = await asyncio.to_thread(self._renew_or_enroll, s)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                log.warning("client certificate renewal failed (attempt %d): %s", failures,
                            getattr(exc, "message", None) or type(exc).__name__)
                await asyncio.sleep(min(600.0, 15.0 * 2 ** min(failures, 6)))
                continue
            failures = 0
            with contextlib.suppress(OSError):
                loaded = (self.session or s).client_cert_file.stat().st_mtime_ns  # type: ignore[union-attr]
            if outcome == "enrolled":
                for h in self.models.values():
                    if h.state == "ready":
                        h.reconnect = "the session was enrolled again (its client certificate had expired)"
            w = client_cert_validity((self.session or s).client_cert_file)  # type: ignore[arg-type]
            if w is not None and time.time() >= w[0] + (w[1] - w[0]) * 2.0 / 3.0:
                log.error("the new client certificate is already due by this machine's clock: the clock is wrong "
                          "(check it, e.g. 'date -u', and enable NTP time sync)")
                await asyncio.sleep(3600.0)

    def _renew_or_enroll(self, s: Session) -> str:
        """``renewed`` (or ``reloaded`` when another process just did it) while the certificate is valid, else
        ``enrolled`` (a new session: the provider never renews an expired certificate). Blocking."""
        from pgw.enroll.client import renew_client_cert
        from pgw.wire.client import client_cert_validity, reload_client_cert

        assert s.client_cert_file is not None and s.client_key_file is not None
        with file_lock(s.dir / ".enroll.lock", timeout_s=60.0):
            w = client_cert_validity(s.client_cert_file)
            now = time.time()
            if w is not None and now < w[0] + (w[1] - w[0]) * 2.0 / 3.0:
                reload_client_cert(s.client_cert_file, s.client_key_file)
                return "reloaded"
            if w is not None and now < w[1] - 60.0:
                serial = renew_client_cert(s.service_url, s.token().get_secret_value(), s.client_cert_file,
                                           s.client_key_file, ca_file=s.ca_file, timeout_s=30.0, reload=True)
                log.info("renewed the client certificate (serial %x)", serial)
                return "renewed"
        self.session = ensure_session(self.key, self.layout, force=True, transport=self._enroll_transport,
                                      timeout_s=min(60.0, self.options.timeout_s))
        return "enrolled"

    # ---- requests --------------------------------------------------------------------------------
    async def _ready_runtime(self, model: str, deadline: float) -> tuple[ModelHandle, Any]:
        h = await self.ensure_model(model)
        if h.state != "ready":
            left = deadline - time.monotonic()
            try:
                await asyncio.wait_for(h.ready_event.wait(), timeout=max(0.0, left))
            except TimeoutError as exc:
                raise NotReadyError(f"model {h.name!r} is not ready yet ({h.runtime.state if h.runtime else h.state}"
                                    f"{': ' + h.error if h.error else ''})") from exc
        return h, h.runtime

    async def reset_breaker(self, model: str) -> None:
        """Re-open a model blocked after an integrity failure (an operator decision, after investigating): the
        in-process breaker and the persisted halt of this key (as ``pgw sdk clear-halt``)."""
        name = canonical_model(model)
        old = await asyncio.to_thread(self.halts.clear, name, "reset_integrity_breaker()")
        if old.halted or old.tampered:
            log.warning("integrity halt of %s cleared by reset_integrity_breaker() (%d failure(s) recorded)",
                        name, old.failures)
        h = self.models.get(name)
        if h is not None:
            h.halt = self.halts.load(name)
            if h.runtime is not None:
                h.runtime.reset_safety(breaker=True, noise=True)
        self._write_status()

    # ---- persisted integrity halt (S11) ---------------------------------------------------------------
    def _bind_halt(self, h: ModelHandle, rt: Any) -> None:
        """Apply the persisted halt to a new runtime and persist its integrity failures from now on."""
        def on_safety(event: str, _model: str, reason: str) -> None:
            if event == "safety.integrity_failure":
                self._persist_failure(h, reason)

        rt.safety_listeners.append(on_safety)
        self._apply_halt(h, rt)

    def _apply_halt(self, h: ModelHandle, rt: Any) -> None:
        """Trip ``rt``'s breaker when the persisted record says halted (or cannot be verified). Cheap: the record
        is re-read only when its file changed, so another process's halt reaches this one on its next request."""
        try:
            rec = self.halts.load(h.name)
        except Exception as exc:  # fail closed
            rec = HaltRecord(h.name, halted=True, tampered=f"unreadable: {type(exc).__name__}")
        h.halt = rec
        if rec.failures > h.integrity_failures:
            h.integrity_failures = rec.failures
        if rec.last_failure_at and (h.last_integrity_failure_at or 0) < rec.last_failure_at:
            h.last_integrity_failure_at = rec.last_failure_at
        if (rec.halted or rec.tampered) and not rt.breaker.is_open:
            log.critical("model %s halted: %s", h.name, rec.reason)
            rt.breaker.trip(reason="persisted_halt" if not rec.tampered else "halt_record_unverifiable")

    def _persist_failure(self, h: ModelHandle, reason: str) -> None:
        try:
            h.halt = self.halts.record_failure(h.name, reason)
        except Exception:  # the in-memory breaker is open anyway; never break the data path
            log.exception("could not persist the integrity halt of %s", h.name)

    async def _open(self, h: ModelHandle, rt: Any, ids: list[int], params: Any, rid: str, prefix_key: str | None,
                    deadline: float, setup_deadline: float | None = None, conversation: str | None = None,
                    prompts: list[list[int]] | None = None) -> Any:
        """Admit and reserve masks; waits (back-pressure) while the mask stock is empty or the service reconnects.
        ``prompts``: admit these sequences together instead of ``ids`` (atomically, one request id) and return
        their sessions as a list (``n > 1`` alternatives).

        ``mask_wait_s`` bounds the wait for masks, except
        * during the model's first fill on this host (no mask seen yet, the factory running and making progress: it
          may still be building the one-time pks-v3 hint, tens of minutes at 7B), when the request waits up to
          ``setup_deadline`` (the start-up budget ``ready_timeout_s``);
        * while the factory is visibly making the segment that will cover this request and expects it within the
          request's ``timeout_s`` (:meth:`_extended_limit`).
        A stalled factory (no progress for ``factory_stall_s`` because the provider cannot be reached, or its runs
        keep failing: :meth:`pgw.sdk.factory.FactoryProcess.health`) fails the request at once, naming why."""
        t_open = time.monotonic()
        mask_deadline = min(deadline, t_open + self.options.mask_wait_s)
        delay = 0.1
        # Requests waiting for masks are served in arrival order (FIFO): once one waits, later requests queue behind
        # it instead of trying first, so a large request is never starved by a stream of smaller ones that each fit
        # the stock left. Only the head of the queue polls the stock.
        ticket: asyncio.Event | None = None
        waiters = h.mask_waiters
        try:
            while True:
                if ticket is None and waiters:
                    ticket = asyncio.Event()
                    waiters.append(ticket)
                if ticket is not None and waiters and waiters[0] is not ticket:
                    left = min(self._mask_limit(h, mask_deadline, setup_deadline, t_open, deadline) - time.monotonic(),
                               self.options.factory_stall_s / 4)  # re-check the factory's health now and then
                    try:
                        await asyncio.wait_for(ticket.wait(), timeout=max(0.0, left))
                    except TimeoutError as exc:
                        await self._raise_if_stalled(h, rid, exc)
                        if time.monotonic() < self._mask_limit(h, mask_deadline, setup_deadline, t_open, deadline):
                            continue
                        why = self._waiting_why(h)
                        raise NotReadyError(f"no masks in stock for model {h.name!r} after waiting (queued behind "
                                            f"{waiters.index(ticket)} earlier request(s) waiting for masks){why}",
                                            code=str(ErrorCode.MASK_EXHAUSTED), request_id=rid) from exc
                    ticket.clear()
                    continue
                try:
                    self._apply_halt(h, rt)
                    if prompts is not None:
                        many = await rt.open_sessions(prompts, params, request_id=rid)
                        h.masks_seen = True
                        h.last_mask_wait = {"seconds": round(time.monotonic() - t_open, 3),
                                            "waited": ticket is not None, "at": time.time()}
                        return many
                    sess = (await rt.open_sessions([ids], params, request_id=rid, prefix_key=prefix_key,
                                                   conversation=conversation))[0]
                    h.masks_seen = True
                    h.last_mask_wait = {"seconds": round(time.monotonic() - t_open, 3),
                                        "waited": ticket is not None, "at": time.time()}
                    return sess
                except MaskExhaustedError as exc:
                    self._never_fits(h, exc, rid)
                    if ticket is None:
                        ticket = asyncio.Event()
                        waiters.append(ticket)
                    if h.mask_box is not None and h.factory is None:
                        self._mask_box_wait(h, exc, rid, t_open, mask_deadline, setup_deadline, delay)
                        await asyncio.sleep(delay)
                        delay = min(1.0, delay * 1.5)
                        continue
                    fac = h.factory
                    demand = getattr(fac.plan, "demand_file", None) if fac is not None else None
                    # what must be in stock for this request to start: everything it may use (the default
                    # admission), or its prompt and two chunks (overcommit: the answer's masks come as they are made)
                    want = int(exc.details.get("required") or exc.details.get("entitled")
                               or exc.details.get("needed") or 0)
                    promised = int(exc.details.get("promised") or 0)
                    h.mask_wait = {"needed": want + promised, "available": int(exc.details.get("available") or 0),
                                   "since": h.mask_wait["since"] if h.mask_wait else time.time()}
                    if demand is not None and self.options.factory:
                        # the factory refills only below its low-water mark: ask it for what this request waits for
                        write_demand(demand, want + promised)
                    if h.mask_yield is not None:
                        h.mask_yield.kick()  # a request waits for masks: the factory runs at full rate at once
                    broken = fac is not None and fac.owner and fac.failures >= 3 and fac.last_error
                    if not broken:
                        await self._raise_if_stalled(h, rid, exc)
                    fst = fac.state() if fac is not None else {}
                    disk = fst.get("disk_limited") if isinstance(fst.get("disk_limited"), dict) else None
                    hl: dict[str, Any] = _as_dict(fst.get("health"))
                    # a run error of this factory child (the factory retries with back-off; a persistent one stalls)
                    fac_error = hl.get("last_error") if isinstance(hl.get("last_error"), str) else None
                    stock_why = _check_stock_trouble(fac)
                    first_fill = self._first_fill(h, setup_deadline) and disk is None
                    deficit = want + promised - int(exc.details.get("available") or 0)
                    limit = self._mask_limit(h, mask_deadline, setup_deadline, t_open, deadline, deficit) if (
                        disk is None) else mask_deadline
                    if not (broken or stock_why or first_fill or fst.get("halted")) and disk is None:
                        self._too_far(h, exc, rid, deficit, limit)
                    if broken or stock_why or time.monotonic() + delay > limit:
                        why = f"; the mask factory is failing: {fac.last_error}" if broken and fac is not None else (
                            "" if self.options.factory else "; the background mask factory is off (factory=False)")
                        if stock_why:
                            why += f"; {stock_why}"
                        if disk is not None:
                            why += (f"; the mask factory stopped producing because the disk of {self.layout.root} is "
                                    f"almost full (it keeps {int(disk.get('min_free_bytes') or 0) / 2**30:.1f} GiB "
                                    "free; free disk space there, or lower PGW_FACTORY_MIN_FREE_BYTES)")
                        elif fst.get("halted"):
                            why += "; the mask factory halted after provider integrity failures (see pgw sdk status)"
                        elif fac_error is not None and not broken:
                            why += f"; the mask factory's last run failed: {fac_error[:300]} (it retries)"
                        if first_fill:
                            why += self._setup_why(hl)
                        elif not broken and not stock_why and disk is None:
                            why += self._eta_why(hl)
                        raise NotReadyError(f"no masks in stock for model {h.name!r} after waiting "
                                            f"{time.monotonic() - t_open:.0f}s{why}",
                                            code=str(exc.code), request_id=rid) from exc
                except BreakerOpenError as exc:  # blocked after an integrity failure: hard error, never waited out
                    why = (h.halt.reason if h.halt is not None else None) or exc.message
                    raise IntegrityError(f"model {h.name!r} is blocked after an integrity failure of the provider "
                                         f"({why}); after investigating, clear it with 'pgw sdk clear-halt --model "
                                         f"{h.name}' or reset_integrity_breaker()", request_id=rid) from exc
                except ServiceUnavailableError as exc:
                    retry = exc.details.get("retry_after_s") is not None or rt.state == "connecting"
                    if not retry or time.monotonic() + delay > deadline:
                        raise
                await asyncio.sleep(delay)
                delay = min(1.0, delay * 1.5)
        finally:
            if ticket is not None:
                head = bool(waiters) and waiters[0] is ticket
                with contextlib.suppress(ValueError):
                    waiters.remove(ticket)
                if head or not waiters:
                    h.mask_wait = None  # the next in line reports its own need at its first look
                if head and waiters:
                    waiters[0].set()  # the next request in line tries now

    def _mask_box_wait(self, h: ModelHandle, exc: MaskExhaustedError, rid: str, t_open: float, mask_deadline: float,
                       setup_deadline: float | None, delay: float) -> None:
        """The stock is empty and the masks come from the mask box: ask it to pull now; fail at once with a clear
        error when the box cannot deliver (unreachable, pairing refused, quarantined, it lacks the model) unless
        ``mask_box_fallback="local"`` (then the local factory starts); else wait up to ``mask_wait_s`` (during the
        box's first build of this model's lane, up to the start-up budget)."""
        link, key = h.mask_box, h.mask_box_lane
        link.want(key)
        why = link.trouble(key)
        if why is not None:
            if self.options.mask_box_fallback == "local":
                self._start_local_factory(h, why)
                return
            raise APIConnectionError(
                f"no masks in stock for model {h.name!r}: {why}. This laptop makes no masks itself "
                "(mask_box_fallback='local' would start the local mask factory instead); pgw sdk status shows the "
                "mask box", code=str(ErrorCode.BACKEND_UNAVAILABLE), request_id=rid,
                details={"reason": "mask_box_unavailable", "mask_box": link.pairing.address})
        lane = link.lane_state(key) if key else {}
        limit = mask_deadline
        if setup_deadline is not None and not h.masks_seen and lane.get("box_status") in (None, "pending",
                                                                                         "building"):
            limit = max(mask_deadline, setup_deadline)  # the box's first build of this lane (start-up check)
        if time.monotonic() + delay > limit:
            st = lane.get("box_status") or "unknown"
            rate = lane.get("box_slots_per_s")
            more = f", about {float(rate):.0f} slots/s" if isinstance(rate, int | float) else ""
            raise NotReadyError(f"no masks in stock for model {h.name!r} after waiting "
                                f"{time.monotonic() - t_open:.0f}s; the mask box at {link.pairing.address} has not "
                                f"delivered enough yet (lane {st}{more}); retry, raise mask_wait_s, or lower "
                                "max_tokens", code=str(exc.code), request_id=rid)

    def _first_fill(self, h: ModelHandle, setup_deadline: float | None) -> bool:
        """The model's first fill on this host (no mask seen yet, the factory running and not stalled)."""
        fac = h.factory
        broken = fac is not None and fac.owner and fac.failures >= 3 and fac.last_error
        if fac is None or broken or h.masks_seen or setup_deadline is None:
            return False
        st = fac.state()
        return not st.get("halted") and not (st.get("health") or {}).get("stalled")

    def _mask_limit(self, h: ModelHandle, mask_deadline: float, setup_deadline: float | None,
                    t_open: float | None = None, deadline: float | None = None, deficit: int = 0) -> float:
        if setup_deadline is not None and self._first_fill(h, setup_deadline):
            return max(mask_deadline, setup_deadline)
        if t_open is not None and deadline is not None:
            return max(mask_deadline, self._extended_limit(h, t_open, deadline, deficit))
        return mask_deadline

    def _extended_limit(self, h: ModelHandle, t_open: float, deadline: float, deficit: int = 0) -> float:
        """How long a request may wait beyond ``mask_wait_s`` because the factory is visibly making its masks: while
        a segment is being made (or one completed within ``factory_stall_s``), the factory is not stalled, and the
        segments this request still lacks are due (at the last measured rate) within ``max(mask_wait_s,
        timeout_s)`` of the request's start and before its deadline; never beyond either. ``0.0``: no extension."""
        fac = h.factory
        if fac is None or self.options.mask_wait_s <= 0 or not self.options.factory:
            return 0.0
        hl = _health_of(fac)
        if hl.get("stalled") or hl.get("phase") not in ("producing", "first_segment", "idle", "retrying"):
            return 0.0
        seg = hl.get("segment") if isinstance(hl.get("segment"), dict) else None
        full = hl.get("segment_s")
        if not isinstance(full, int | float) or full <= 0:
            return 0.0
        progress_at = float(hl.get("progress_at") or 0.0)
        if seg is None and time.time() - progress_at > self.options.factory_stall_s:
            return 0.0  # nothing being made and nothing made lately
        first = float(seg["eta_s"]) if seg is not None and isinstance(seg.get("eta_s"), int | float) else float(full)
        per = max(1, int(fac.plan.segment_slots))
        more = max(0, -(-max(0, deficit) // per) - 1)  # whole segments after the next one
        eta = first + more * float(full)
        cap = min(deadline, t_open + max(self.options.mask_wait_s, self.options.timeout_s))
        now = time.monotonic()
        if now + eta > cap:
            return 0.0
        return min(cap, now + eta + min(60.0, self.options.mask_wait_s))

    async def _raise_if_stalled(self, h: ModelHandle, rid: str, cause: BaseException | None = None) -> None:
        """Fail a request waiting for masks at once while the factory is stalled (see
        :meth:`pgw.sdk.factory.FactoryProcess.health`; confirmed by one more probe of the provider first):
        ``APIConnectionError`` when the provider cannot be reached, else ``NotReadyError``; both retryable, both name
        the factory's last error and any first-time setup."""
        fac = h.factory
        if fac is None or not self.options.factory:
            return
        hl = _health_of(fac)
        if not hl.get("stalled"):
            return
        again = getattr(fac, "recheck", None)
        if callable(again):
            with contextlib.suppress(Exception):
                hl = await asyncio.to_thread(again) or {}
        stalled = hl.get("stalled")
        if not stalled:
            return
        if hl.get("phase") == "maskgen_stalled":
            mg = _as_dict(hl.get("maskgen"))
            raise ProviderStalledError(
                f"no masks for model {h.name!r}: {str(stalled)[:600]}. The mask factory waits for the provider and "
                "resumes by itself once it makes progress again; retry later (pgw sdk status shows the factory)",
                code=str(ErrorCode.BACKEND_UNAVAILABLE), request_id=rid,
                details={"reason": "provider_maskgen_stalled", "phase": "maskgen_stalled",
                         "oldest_running_s": mg.get("oldest_running_s"), "bound_s": mg.get("bound_s"),
                         "maskgen_stall_s": hl.get("maskgen_stall_s")}) from cause
        msg = (f"no masks for model {h.name!r}: the mask factory has made no progress for at least "
               f"{self.options.factory_stall_s:.0f}s: {str(stalled)[:600]}. It keeps retrying with back-off and "
               "resumes by itself when the provider is back; retry later (pgw sdk status shows the factory)")
        setup = describe_setup(hl)
        if setup:
            msg += f"; {setup} (it continues in the background)"
        prov = _as_dict(hl.get("provider"))
        details = {"phase": hl.get("phase"), "stall_s": self.options.factory_stall_s,
                   "provider_error": prov.get("error"), "factory_error": hl.get("last_error")}
        if prov.get("reachable") is False or provider_error(hl.get("last_error")):
            raise APIConnectionError(msg, code=str(ErrorCode.BACKEND_UNAVAILABLE), request_id=rid,
                                     details=details) from cause
        raise NotReadyError(msg, code=str(ErrorCode.MASK_EXHAUSTED), request_id=rid, details=details) from cause

    @staticmethod
    def _setup_why(hl: dict[str, Any]) -> str:
        setup = describe_setup(hl)
        return (f"; {setup or 'the one-time mask setup of this model is still running'} (see pgw sdk status; run "
                "'pgw sdk prepare' before the first traffic to do it ahead of time)")

    @staticmethod
    def _eta_why(hl: dict[str, Any]) -> str:
        seg = hl.get("segment") if isinstance(hl.get("segment"), dict) else None
        if seg is not None and isinstance(seg.get("eta_s"), int | float):
            return (f"; the mask factory is making {seg.get('slots')} more mask slots, due in about "
                    f"{float(seg['eta_s']):.0f}s (retry then, raise mask_wait_s, or lower max_tokens)")
        if isinstance(hl.get("segment_s"), int | float):
            return (f"; the mask factory makes a segment of masks in about {float(hl['segment_s']):.0f}s here "
                    "(retry then, raise mask_wait_s, or lower max_tokens)")
        return ""

    def _waiting_why(self, h: ModelHandle) -> str:
        fac = h.factory
        if fac is None:
            return ""
        hl = _health_of(fac)
        return self._setup_why(hl) if hl.get("setup") else self._eta_why(hl)

    def _never_fits(self, h: ModelHandle, exc: MaskExhaustedError, rid: str) -> None:
        """Fail at once (no wait) when the request needs more mask slots in stock at once than this client's stock
        can ever hold (the factory's target plus one segment): waiting could not help. With the default admission
        that is everything the request may use (prompt + ``max_tokens``); with ``mask_admission="overcommit"`` only
        its prompt and two chunks (the answer takes its masks as the factory makes them)."""
        from pgw.sdk import sizing

        fac = h.factory
        d = exc.details if isinstance(exc.details, dict) else {}
        entitled = d.get("entitled")
        if fac is None or not isinstance(entitled, int):
            return
        cap = int(fac.plan.target_slots) + int(fac.plan.segment_slots)
        req = d.get("required")
        required: int = req if isinstance(req, int) else entitled
        if required <= cap:
            return
        over = d.get("admission") == "overcommit"
        rows = d.get("prompt_rows")
        details = {"entitled": entitled, "required": required, "stock_capacity": cap,
                   "admission": "overcommit" if over else "entitled", "reason": "mask_stock_capacity",
                   "prompt_tokens": rows if isinstance(rows, int) else None,
                   "prompt_tokens_max": sizing.prompt_room(cap, "overcommit")}
        first = d.get("prompt_stream_rows")
        if over and isinstance(first, int) and first > 0:
            # streamed prompt masks: the prompt's length is not what fails here, the stock is smaller than one
            # sub-pass of the prompt pass
            details["prompt_tokens_max"] = None
            raise BadRequestError(
                f"this request needs {required} mask slots in stock to start (the first {first} prompt tokens and "
                "two chunks for the answer; the rest of the prompt takes its masks as they are made), more than "
                f"the {cap} the mask stock of model {h.name!r} can hold; raise mask_store_gb (docs/sdk/scaling.md)",
                code=str(ErrorCode.PAYLOAD_TOO_LARGE), request_id=rid, details=details) from exc
        if over:
            raise BadRequestError(
                f"this request's prompt takes {required} mask slots at once (one per prompt token that is not "
                f"reused from an earlier turn), more than the {cap} the mask stock of model {h.name!r} can hold; "
                f"shorten the prompt to about {details['prompt_tokens_max']} tokens or raise mask_store_gb "
                "(docs/sdk/scaling.md)", code=str(ErrorCode.PAYLOAD_TOO_LARGE), request_id=rid,
                details=details) from exc
        raise BadRequestError(
            f"this request may use up to {entitled} mask slots (prompt + max_tokens), more than the {cap} the "
            f"mask stock of model {h.name!r} can hold; lower max_tokens or raise mask_store_gb, or set "
            "mask_admission='overcommit' so that only the prompt has to be in stock (docs/sdk/scaling.md)",
            code=str(ErrorCode.PAYLOAD_TOO_LARGE), request_id=rid, details=details) from exc

    def _cover_eta(self, h: ModelHandle, deficit: int) -> float | None:
        """Seconds until the factory has made ``deficit`` more slots at its last measured rate (the segment in
        progress, then whole segments); ``None`` while no rate is known or the factory is not producing."""
        fac = h.factory
        if fac is None or not self.options.factory or deficit <= 0:
            return None
        hl = _health_of(fac)
        full = hl.get("segment_s")
        if hl.get("stalled") or not isinstance(full, int | float) or full <= 0:
            return None
        seg = hl.get("segment") if isinstance(hl.get("segment"), dict) else None
        first = float(seg["eta_s"]) if seg is not None and isinstance(seg.get("eta_s"), int | float) else float(full)
        per = max(1, int(fac.plan.segment_slots))
        return first + max(0, -(-int(deficit) // per) - 1) * float(full)

    def _too_far(self, h: ModelHandle, exc: MaskExhaustedError, rid: str, deficit: int, limit: float) -> None:
        """Fail at once, with the time to retry after, when the masks this request waits for cannot be made before
        its wait ends: even at twice the factory's last measured rate (the estimate is of a factory that may have
        been held back for a running answer). Otherwise the request would wait out ``mask_wait_s`` and fail then."""
        eta = self._cover_eta(h, deficit)
        left = limit - time.monotonic()
        if eta is None or eta / 2.0 <= max(0.0, left):
            return
        d = exc.details if isinstance(exc.details, dict) else {}
        promised = int(d.get("promised") or 0)
        required = int(d.get("required") or d.get("entitled") or d.get("needed") or 0)
        need, avail = required + promised, int(d.get("available") or 0)
        rows = d.get("prompt_rows")
        # the prompt that could start now: the stock less what running answers are promised and less what this
        # request needs beyond its prompt
        now_fits = max(0, avail - promised - (required - int(rows))) if isinstance(rows, int) else None
        streamed = int(d.get("prompt_stream_rows") or 0) > 0  # then the prompt's length is not what it waits for
        hint = "Retry then" if streamed else "Retry then, or send a shorter prompt now"
        raise NotReadyError(
            f"this request needs {need} mask slots in stock to start and {avail} are there; the mask factory of "
            f"model {h.name!r} makes the rest in about {_minutes(eta)}, longer than this request may wait "
            f"({max(0.0, left):.0f}s). {hint} (pgw sdk status shows the stock)",
            code=str(exc.code), request_id=rid,
            details={"reason": "mask_stock_filling", "needed": need, "available": avail,
                     "eta_s": round(float(eta), 1), "prompt_tokens": rows if isinstance(rows, int) else None,
                     "prompt_tokens_now": now_fits}) from exc

    def mask_stock(self, h: ModelHandle, available: Any = None) -> dict[str, Any] | None:
        """The model's mask stock for status displays and for callers that size a prompt before sending it (PGW
        Chat): slots in stock, the target and what set it, the most the stock can hold, the admission mode, the
        longest prompt it can ever admit, the factory's rate and what the request at the head of the mask queue
        waits for. ``None`` without a local factory. Public counts only.

        With streamed prompt masks (``PGW_PROMPT_STREAM=1`` and ``mask_admission="overcommit"``, on a loaded model
        that runs its prompt pass in chunks) the stock no longer bounds a prompt: ``prompt_stream`` is true,
        ``prompt_stream_rows`` is the chunk a request needs in stock to start, and ``prompt_tokens_max`` is what
        the model's context allows. A stock too small for one such chunk next to the answer's first chunks does not
        stream: ``prompt_stream`` is false and the stock bounds the prompt."""
        from pgw.sdk import sizing

        fac = h.factory
        if fac is None:
            return None
        plan = fac.plan
        target, seg = int(plan.target_slots), int(getattr(plan, "segment_slots", 0) or 0)
        adm = self.options.mask_admission
        sup = h.supply or {}
        rate = sup.get("segment_slots_per_s") or None
        if rate is None:
            with contextlib.suppress(Exception):
                full = _health_of(fac).get("segment_s")
                if isinstance(full, int | float) and full > 0 and seg:
                    rate = round(seg / float(full), 2)
        if available is None:
            available = sup.get("stock_slots")
        top = sizing.prompt_room(target + seg, "overcommit")
        stream_rows, rt = 0, h.runtime
        if rt is not None and adm == "overcommit":
            with contextlib.suppress(Exception):  # a display must not fail on a runtime that is being replaced
                stream_rows = int(rt._prompt_stream_rows(1 << 30))
        if stream_rows > top:
            # the stock cannot hold the first chunk of a streamed prompt pass next to the answer's two chunks: a
            # prompt runs as one pass or not at all, and the stock bounds it as without streaming
            stream_rows = 0
        if stream_rows:  # the stock is not the limit any more: the model's context is
            ctx = int(getattr(rt, "max_context", 0) or 0)
            top = max(top, ctx - 1) if ctx > 1 else top
        return {"stock_slots": int(available) if isinstance(available, int | float) else None,
                "target_slots": target, "capacity_slots": target + seg,
                "target_reason": getattr(plan, "target_reason", "") or None,
                "on_disk": bool(self.options.mask_store_on_disk),
                "cold_above_slots": getattr(plan, "cold_above_slots", None),
                "admission": adm, "chunk_slots": sizing.CHUNK_SLOTS,
                "prompt_tokens_max": top,
                "prompt_stream": bool(stream_rows), "prompt_stream_rows": stream_rows or None,
                "slots_per_s": float(rate) if isinstance(rate, int | float) else None,
                "wait_s": float(self.options.mask_wait_s),
                "waiting": dict(h.mask_wait) if h.mask_wait else None}

    def _budget(self, timeout_s: float | None) -> float:
        """Whole-request budget: an explicit per-request ``timeout`` bounds everything (waiting for a model that is
        still starting included); the default allows ``ready_timeout_s`` for a first start-up on top."""
        if timeout_s is not None:
            return float(timeout_s)
        return self.options.timeout_s + self.options.ready_timeout_s

    async def chat_events(self, req: Any, *, conversation: str | None = None,
                          meta: dict[str, Any] | None = None,
                          timeout_s: float | None = None, n: int = 1,
                          pad_to_budget: bool = False) -> AsyncIterator[tuple[Any, Any]]:
        """:meth:`_chat_events` (``n > 1``: :meth:`_chat_n_events`, items ``(handle, (choice, event))``) plus the
        content-free request report (:mod:`pgw.sdk.reports`)."""
        meta = meta if meta is not None else {}
        started, t0 = time.time(), time.monotonic()
        first: float | None = None
        status: str = "error"
        code: str | None = "cancelled"
        source = (self._chat_n_events(req, n, pad_to_budget=pad_to_budget, meta=meta, timeout_s=timeout_s)
                  if n > 1 else self._chat_events(req, conversation=conversation, meta=meta, timeout_s=timeout_s))
        try:
            async for item in source:
                if first is None:
                    first = time.monotonic()
                yield item
            status, code = "ok", None
        except PGWError as exc:
            code = str(exc.code)
            raise
        except TimeoutError:
            code = "deadline_exceeded"
            raise
        except Exception as exc:
            code = str(getattr(exc, "code", "") or "internal")
            raise
        finally:
            if code == "cancelled" and time.monotonic() - t0 >= 0.98 * self._budget(timeout_s):
                code = "deadline_exceeded"  # the request's budget ran out (asyncio.timeout cancels the generator)
            done = int(meta.get("completion_tokens", 0))
            hm = self.models.get(str(meta.get("model")))
            took = time.monotonic() - first if first is not None else 0.0
            if hm is not None and done >= 8 and status == "ok" and took >= 0.2:
                hm.last_tok_s = (done - 1) / took  # the status view's "speed" (written with the next status)
                hm.last_tok_s_at = time.time()
            if not meta.get("opened"):
                # never reached the provider (context length, no masks, model blocked or not ready, ...): kept in
                # the local log and status only, never reported (security review 2026-11, S12)
                self._local_error(meta.get("model"), code or "internal")
            elif self.reporter is not None and "model" in meta:
                from pgw.sdk.reports import build_record

                self.reporter.add(build_record(
                    ts=started, model=meta["model"], status=status, error_code=code,
                    prompt_tokens=int(meta.get("prompt_tokens", 0)), cached_tokens=int(meta.get("cached_tokens", 0)),
                    completion_tokens=int(meta.get("completion_tokens", 0)),
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    ttft_ms=round((first - t0) * 1000.0, 3) if first is not None else None,
                    stream=bool(meta.get("stream")), speculation=self._spec_mode(meta["model"]) != "off"))

    async def _chat_events(self, req: Any, *, conversation: str | None = None,
                           meta: dict[str, Any] | None = None,
                           timeout_s: float | None = None) -> AsyncIterator[tuple[Any, Any]]:
        """Run one chat request; yields ``(ModelHandle, TokenEvent)`` (and fills ``meta``: id, usage, ...).

        Transport failures and temporary unavailability before the first token are retried
        (``max_retries``); integrity failures never are. ``timeout_s``: this request's budget (default
        ``options.timeout_s``, plus ``ready_timeout_s`` while the model starts).
        """
        meta = meta if meta is not None else {}
        t0 = time.monotonic()
        deadline = t0 + (float(timeout_s) if timeout_s is not None else self.options.timeout_s)
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        meta["id"] = rid
        meta["t0"] = t0
        h, rt = await self._enter(req.model, deadline if timeout_s is not None
                                  else deadline + self.options.ready_timeout_s, deadline, exclusive=False)
        try:
            async for item in self._chat_events_on(h, rt, req, conversation=conversation, meta=meta,
                                                   timeout_s=timeout_s, deadline=deadline, rid=rid):
                yield item
        finally:
            self._leave(h, exclusive=False)

    async def _enter(self, model: str, ready_deadline: float, deadline: float, *,
                     exclusive: bool) -> tuple[ModelHandle, Any]:
        """The ready model with its gate held (``exclusive`` for a run of parallel branches) and ``h.active``
        counting this request. Waits in the gate's FIFO queue until ``deadline`` when the model is busy (a
        parallel run holds it, or this is one and requests are in flight); release with :meth:`_leave`."""
        h, rt = await self._ready_runtime(model, ready_deadline)
        gate = h.gate
        if not gate.try_acquire(exclusive):
            try:
                await gate.acquire(exclusive, deadline - time.monotonic())
            except GateTimeoutError as exc:
                raise NotReadyError(f"model {h.name!r} is busy: " + (
                    "requests in flight did not finish in time for this parallel run" if exclusive
                    else "a run of parallel answers did not finish in time")) from exc
            try:  # the wait may have spanned a reconnect or an endpoint switch: the runtime in use now
                h, rt = await self._ready_runtime(model, ready_deadline)
            except BaseException:
                gate.release(exclusive)
                raise
        h.active += 1  # no await since the runtime was read: a switch never starts under this request
        h.peak_active = max(h.peak_active, h.active)
        if h.mask_yield is not None:
            h.mask_yield.enter()  # the mask factory yields to this request while the stock allows it
        return h, rt

    def _leave(self, h: ModelHandle, *, exclusive: bool) -> None:
        h.active -= 1
        if h.mask_yield is not None:
            h.mask_yield.leave()  # after the last request the factory runs at full rate at once
        h.gate.release(exclusive)
        if self.router is not None:
            self._report_demand(h)

    async def _chat_events_on(self, h: ModelHandle, rt: Any, req: Any, *, conversation: str | None,
                              meta: dict[str, Any], timeout_s: float | None, deadline: float,
                              rid: str) -> AsyncIterator[tuple[Any, Any]]:
        """The body of :meth:`_chat_events` once the model is ready (``h.active`` counts this request)."""
        from pgw.gateway.openai_render import chat_messages, sampling_params

        meta["model"] = h.name
        meta["system_fingerprint"] = rt.fingerprint[:12] if rt.fingerprint else None
        msgs = chat_messages(req)
        ids = await asyncio.to_thread(rt.encode_chat, msgs)
        _check_context(h.name, rt, len(ids), req, rid)
        max_tokens = rt.clamp_max_tokens(len(ids), req.requested_max_tokens)
        lp = (req.top_logprobs or 0) if req.logprobs else None
        params = sampling_params(req, max_tokens, lp)
        meta["params"] = params
        prefix_key = None
        if rt.prefix_cache is not None:
            from pgw.sdk.prefix_cache import scope_key

            scope = "sdk\x00client" if self.options.prefix_cache_scope == "client" else f"sdk\x00user:{req.user or ''}"
            prefix_key = scope_key(scope, conversation)
        # Strict speculation orders a request behind the dummy passes of the previous request of the same OpenAI
        # ``user`` (as the gateway does per key and user): a follow-up issued after an answer must not start before
        # the provider has seen one pass per token of that answer. A client-local key, never sent to the provider.
        strict = f"sdk\x00user:{req.user or ''}" if self._spec_mode(req.model) != "off" else None
        attempt = 0
        while True:
            produced = 0
            sess = None
            try:
                sess = await self._open(h, rt, ids, params, rid if attempt == 0 else f"{rid}-r{attempt}",
                                        prefix_key, deadline,
                                        None if timeout_s is not None else deadline + self.options.ready_timeout_s,
                                        conversation=strict)
                h.requests += 1
                meta["opened"] = True  # a session is open: its trips reach the provider (reported, S12)
                meta["prompt_tokens"] = len(sess.prompt_ids)
                meta["cached_tokens"] = int(sess.prefix_reused)
                prog = meta.get("progress")
                if isinstance(prog, dict):  # the stream's progress (pgw.sdk.client: stream.progress)
                    prog["phase"] = "prompt"
                    sess.progress = prog
                async for ev in sess.stream():
                    if produced == 0 and isinstance(prog, dict):
                        prog["phase"] = "answer"
                        if "prompt_rows" in prog:
                            prog["prompt_rows_done"] = prog["prompt_rows"]
                    produced += 1
                    meta["completion_tokens"] = produced
                    yield h, ev
                h.verified_requests += 1
                h.last_verified_at = time.time()
                self._status_after_passes(rt)
                return
            except (CoreIntegrityError, IntegrityError) as exc:
                h.integrity_failures += 1
                h.last_integrity_failure_at = time.time()
                if isinstance(exc, CoreIntegrityError) and not (h.halt is not None and h.halt.halted):
                    self._persist_failure(h, "integrity_check_failed")  # (normally done by the breaker's listener)
                self._write_status()
                if isinstance(exc, IntegrityError):
                    raise
                raise from_pgw_error(exc, request_id=rid) from exc
            except PGWError as exc:
                if str(exc.code) in _AUTH_CODES:
                    self._note_auth_failure(h, exc)
                if (produced == 0 and str(exc.code) in _RETRY_CODES and attempt < self.options.max_retries
                        and time.monotonic() < deadline and not isinstance(exc, MaskExhaustedError)):
                    attempt += 1
                    log.info("request %s: retrying after %s (attempt %d)", rid, exc.code, attempt)
                    await asyncio.sleep(min(2.0, 0.25 * 2 ** attempt))
                    if (self.router is not None and h.endpoint is not None
                            and str(exc.code) in (str(ErrorCode.BACKEND_UNAVAILABLE), str(ErrorCode.UNAVAILABLE))):
                        # failover before the first token: hold the endpoint out, refresh the directory, and move the
                        # model if no other request runs on it (an answer in progress is never moved)
                        self.router.report_failure(h.endpoint.url)
                        if h.active == 1 and h.reconnect is None:
                            h.reconnect = f"endpoint failover from {h.endpoint.region}"
                            if sess is not None:
                                await sess.close()
                                sess = None
                            h, rt = await self._ready_runtime(h.name, deadline)
                    continue
                raise from_pgw_error(exc, request_id=rid) from exc
            finally:
                if sess is not None:
                    await sess.close()

    async def _chat_n_events(self, req: Any, n: int, *, pad_to_budget: bool, meta: dict[str, Any],
                             timeout_s: float | None) -> AsyncIterator[tuple[Any, Any]]:
        """``n`` alternative answers of one request decoded together (:mod:`pgw.sdk.alternatives`); yields
        ``(ModelHandle, (choice index, TokenEvent))``. Holds the model exclusive through its FIFO gate; the K + 1
        sequences are admitted and their masks reserved through :meth:`_open`. Never retried (a run that failed
        before its first token is reported, not repeated), never combined with speculation."""
        from pgw.gateway.openai_render import chat_messages, sampling_params
        from pgw.sdk.alternatives import MAX_N, choice_params, decode_alternatives, sizing_prompts

        if not 2 <= n <= MAX_N:
            raise BadRequestError(f"n must be between 1 and {MAX_N}")
        if self._spec_mode(req.model) != "off":
            raise BadRequestError("n > 1 is not combined with speculation: this client runs with speculation="
                                  f"{self.options.speculation!r}; use n=1, or a client with speculation='off'")
        if n + 1 > self.options.max_concurrent:
            raise BadRequestError(f"n={n} needs {n + 1} concurrent sequences; this client allows max_concurrent="
                                  f"{self.options.max_concurrent}")
        t0 = time.monotonic()
        deadline = t0 + (float(timeout_s) if timeout_s is not None else self.options.timeout_s)
        rid = "chatcmpl-" + uuid.uuid4().hex[:24]
        meta["id"] = rid
        meta["t0"] = t0
        meta["n"] = n
        h, rt = await self._enter(req.model, deadline if timeout_s is not None
                                  else deadline + self.options.ready_timeout_s, deadline, exclusive=True)
        try:
            meta["model"] = h.name
            meta["system_fingerprint"] = rt.fingerprint[:12] if rt.fingerprint else None
            gen = rt.generator
            if gen is None:
                raise NotReadyError(f"model {h.name!r} is not running")
            ok, why = gen.prefix_reuse_supported()
            if not ok:
                raise BadRequestError(f"n > 1 needs exact KV prefix reuse on this model's engine ({why}); use n=1")
            ids = await asyncio.to_thread(rt.encode_chat, chat_messages(req))
            if len(ids) < 2:
                raise BadRequestError("n > 1 needs a prompt of at least two tokens")
            _check_context(h.name, rt, len(ids) + 1, req, rid)
            # one spare position: every branch's cache is forked with room for a full last pass
            max_tokens = rt.clamp_max_tokens(len(ids) + 1, req.requested_max_tokens)
            lp = (req.top_logprobs or 0) if req.logprobs else None
            params = sampling_params(req, max_tokens, lp)
            meta["params"] = params
            plist = choice_params(params, n)
            prompts, sizing = sizing_prompts(len(ids), n, max_tokens)
            sessions = await self._open(h, rt, [], sizing, rid, None, deadline,
                                        None if timeout_s is not None else deadline + self.options.ready_timeout_s,
                                        prompts=prompts)
            try:
                h.requests += 1
                meta["opened"] = True
                meta["prompt_tokens"] = len(ids)
                meta["cached_tokens"] = 0
                for sess in sessions:
                    sess.handed_over = True  # decode_alternatives owns (and closes) every reservation from here on
                produced = 0
                async for i, ev in decode_alternatives(rt, ids, plist, [sess.reservation for sess in sessions],
                                                       pad_to_budget=pad_to_budget, shape=meta.setdefault("shape", {})):
                    produced += 1
                    meta["completion_tokens"] = produced
                    yield h, (i, ev)
                h.verified_requests += 1
                h.last_verified_at = time.time()
                self._status_after_passes(rt)
            except (CoreIntegrityError, IntegrityError) as exc:
                h.integrity_failures += 1
                h.last_integrity_failure_at = time.time()
                if isinstance(exc, CoreIntegrityError) and not (h.halt is not None and h.halt.halted):
                    self._persist_failure(h, "integrity_check_failed")
                self._write_status()
                if isinstance(exc, IntegrityError):
                    raise
                raise from_pgw_error(exc, request_id=rid) from exc
            finally:
                for sess in sessions:
                    await sess.close()  # the admission slots (every reservation was closed by the run)
        except PGWError as exc:
            if str(exc.code) in _AUTH_CODES:
                self._note_auth_failure(h, exc)
            raise from_pgw_error(exc, request_id=rid) from exc
        finally:
            self._leave(h, exclusive=True)

    async def parallel_answer(self, model: str, messages: list[dict[str, Any]], *, timeout_s: float | None = None,
                              **kw: Any) -> dict[str, Any]:
        """**Experimental** outline-then-expand answer on parallel branches (:mod:`pgw.sdk.parallel`)."""
        from pgw.sdk.parallel import run_parallel

        budget = float(timeout_s) if timeout_s is not None else self.options.timeout_s
        h, rt = await self._ready_runtime(canonical_model(model), time.monotonic() + budget
                                          + self.options.ready_timeout_s)
        async with asyncio.timeout(budget):
            return await run_parallel(h, rt, messages, rid="par-" + uuid.uuid4().hex[:16], wait_s=budget, **kw)

    async def chat(self, req: Any, *, conversation: str | None = None,
                   timeout_s: float | None = None, n: int = 1, pad_to_budget: bool = False) -> T.ChatCompletion:
        """Non-streaming chat completion (``n > 1``: that many alternative choices, :mod:`pgw.sdk.alternatives`)."""
        from pgw.gateway.openai_render import TokenText, chat_logprobs, stop_ids, visible

        if n > 1:
            return await self._chat_n(req, timeout_s, n, pad_to_budget)

        meta: dict[str, Any] = {}
        parts: list[str] = []
        events: list[Any] = []
        finish: str | None = None
        rt = None
        stops: frozenset[int] = frozenset()
        async with asyncio.timeout(self._budget(timeout_s)):
            async for h, ev in self.chat_events(req, conversation=conversation, meta=meta, timeout_s=timeout_s):
                if rt is None:
                    rt = h.runtime
                    stops = stop_ids(rt, meta["params"])
                parts.append(ev.text)
                if visible(ev, stops):
                    events.append(ev)
                if ev.finish_reason is not None:
                    finish = str(ev.finish_reason)
        logprobs = None
        if rt is not None and any(ev.logprob is not None for ev in events):
            logprobs = chat_logprobs(events, TokenText(rt))
        p, c = int(meta.get("prompt_tokens", 0)), int(meta.get("completion_tokens", 0))
        usage: dict[str, Any] = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
        if rt is not None and rt.prefix_cache is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": int(meta.get("cached_tokens", 0))}
        return T.ChatCompletion.model_validate({
            "id": meta["id"], "created": int(time.time()), "model": meta.get("model", req.model),
            "system_fingerprint": meta.get("system_fingerprint"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)},
                         "logprobs": logprobs, "finish_reason": finish}],
            "usage": usage})

    async def _chat_n(self, req: Any, timeout_s: float | None, n: int, pad_to_budget: bool) -> T.ChatCompletion:
        from pgw.gateway.openai_render import TokenText, chat_logprobs, stop_ids, visible

        meta: dict[str, Any] = {}
        parts: list[list[str]] = [[] for _ in range(n)]
        events: list[list[Any]] = [[] for _ in range(n)]
        finish: list[str | None] = [None] * n
        rt = None
        stops: frozenset[int] = frozenset()
        async with asyncio.timeout(self._budget(timeout_s)):
            async for h, (i, ev) in self.chat_events(req, meta=meta, timeout_s=timeout_s, n=n,
                                                     pad_to_budget=pad_to_budget):
                if rt is None:
                    rt = h.runtime
                    stops = stop_ids(rt, meta["params"])
                parts[i].append(ev.text)
                if visible(ev, stops):
                    events[i].append(ev)
                if ev.finish_reason is not None:
                    finish[i] = str(ev.finish_reason)
        tt = TokenText(rt) if rt is not None else None
        choices = []
        for i in range(n):
            lps = (chat_logprobs(events[i], tt) if tt is not None and any(ev.logprob is not None for ev in events[i])
                   else None)
            choices.append({"index": i, "message": {"role": "assistant", "content": "".join(parts[i])},
                            "logprobs": lps, "finish_reason": finish[i]})
        p, c = int(meta.get("prompt_tokens", 0)), int(meta.get("completion_tokens", 0))
        return T.ChatCompletion.model_validate({
            "id": meta["id"], "created": int(time.time()), "model": meta.get("model", req.model),
            "system_fingerprint": meta.get("system_fingerprint"), "choices": choices,
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}})

    async def chat_stream(self, req: Any, *, conversation: str | None = None,
                          timeout_s: float | None = None, n: int = 1,
                          pad_to_budget: bool = False,
                          progress: dict[str, Any] | None = None) -> AsyncIterator[T.ChatCompletionChunk]:
        """Streaming chat completion (chunks as the gateway's SSE stream sends them; ``n > 1``: every chunk carries
        one choice, by ``index``). ``progress``: a dict that receives the request's progress before its first
        token (``phase``, ``prompt_rows``, ``prompt_rows_done``, ``cached_tokens``; ``n = 1`` only)."""
        meta: dict[str, Any] = {"stream": True}
        if progress is not None and n == 1:
            progress["phase"] = "queued"
            meta["progress"] = progress
        created = int(time.time())

        def chunk(choices: list[dict[str, Any]], **extra: Any) -> T.ChatCompletionChunk:
            body = {"id": meta["id"], "created": created, "model": meta.get("model", req.model),
                    "system_fingerprint": meta.get("system_fingerprint"), "choices": choices}
            body.update(extra)
            return T.ChatCompletionChunk.model_validate(body)

        async with asyncio.timeout(self._budget(timeout_s)):
            body = (self._chat_n_stream_body(req, n, pad_to_budget, meta, timeout_s, chunk) if n > 1
                    else self._chat_stream_body(req, conversation, meta, timeout_s, chunk))
            async for item in body:
                yield item

    async def _chat_n_stream_body(self, req: Any, n: int, pad_to_budget: bool, meta: dict[str, Any],
                                  timeout_s: float | None, chunk: Any) -> AsyncIterator[T.ChatCompletionChunk]:
        from pgw.gateway.openai_render import TokenText, chat_logprobs, stop_ids, visible

        tt = None
        stops: frozenset[int] = frozenset()
        async for h, (i, ev) in self.chat_events(req, meta=meta, timeout_s=timeout_s, n=n,
                                                 pad_to_budget=pad_to_budget):
            if tt is None:
                tt = TokenText(h.runtime)
                stops = stop_ids(h.runtime, meta["params"])
                for j in range(n):
                    yield chunk([{"index": j, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                                  "finish_reason": None}])
            vis = visible(ev, stops)
            if not ev.text and ev.finish_reason is None and not (vis and ev.logprob is not None):
                continue
            delta: dict[str, Any] = {"content": ev.text} if ev.text else {}
            lp = chat_logprobs([ev], tt) if (vis and ev.logprob is not None) else None
            yield chunk([{"index": i, "delta": delta, "logprobs": lp,
                          "finish_reason": str(ev.finish_reason) if ev.finish_reason else None}])
        if req.include_usage and "id" in meta:
            p, c = int(meta.get("prompt_tokens", 0)), int(meta.get("completion_tokens", 0))
            yield chunk([], usage={"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c})

    async def _chat_stream_body(self, req: Any, conversation: str | None, meta: dict[str, Any],
                                timeout_s: float | None, chunk: Any) -> AsyncIterator[T.ChatCompletionChunk]:
        from pgw.gateway.openai_render import TokenText, chat_logprobs, stop_ids, visible

        include_usage = req.include_usage
        tt = None
        stops: frozenset[int] = frozenset()
        first = True
        prefix_cache = False
        async for h, ev in self.chat_events(req, conversation=conversation, meta=meta, timeout_s=timeout_s):
            if first:
                first = False
                tt = TokenText(h.runtime)
                stops = stop_ids(h.runtime, meta["params"])
                prefix_cache = h.runtime.prefix_cache is not None
                yield chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                              "finish_reason": None}])
            vis = visible(ev, stops)
            if not ev.text and ev.finish_reason is None and not (vis and ev.logprob is not None):
                continue
            delta: dict[str, Any] = {"content": ev.text} if ev.text else {}
            lp = chat_logprobs([ev], tt) if (vis and ev.logprob is not None and tt is not None) else None
            yield chunk([{"index": 0, "delta": delta, "logprobs": lp,
                          "finish_reason": str(ev.finish_reason) if ev.finish_reason else None}])
        if include_usage and "id" in meta:
            p, c = int(meta.get("prompt_tokens", 0)), int(meta.get("completion_tokens", 0))
            usage: dict[str, Any] = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
            if prefix_cache:
                usage["prompt_tokens_details"] = {"cached_tokens": int(meta.get("cached_tokens", 0))}
            yield chunk([], usage=usage)

    def _local_error(self, model: str | None, code: str) -> None:
        """Count a request that failed before any of its trips reached the provider (status and log only)."""
        code = str(code)[:64]
        with self._status_lock:
            self.local_errors[code] = self.local_errors.get(code, 0) + 1
        h = self.models.get(model) if model else None
        if h is not None:
            h.local_errors[code] = h.local_errors.get(code, 0) + 1
        log.info("request failed locally before reaching the provider: %s (model %s; not reported)", code,
                 model or "-")

    # ---- status ------------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Public status: session, models (state, lane, native stack, masks, factory, integrity), cache paths."""
        out: dict[str, Any] = {"key_id": self.key.key_id_hex, "service_url": self.key.service_url,
                               "cache_dir": str(self.layout.root), "state_dir": str(self.layout.state),
                               "mask_scheme": self.options.scheme, "mask_scheme_option": self.options.mask_scheme,
                               "pid": self.pid,
                               "session": self.session.public() if self.session else None,
                               "models": {n: h.public() for n, h in list(self.models.items())},
                               "local_errors": dict(self.local_errors)}
        for n, h in list(self.models.items()):  # the stock as callers size prompts by it (counts only)
            with contextlib.suppress(Exception):
                stock = self.mask_stock(h, out["models"][n].get("masks_available"))
                if stock is not None:
                    out["models"][n]["mask_stock"] = stock
        if self.router is not None:  # routing = "signed": directory version, endpoints, probe RTTs (no secrets)
            out["routing"] = self.router.status()
        if self.mask_box is not None:  # the customer mask box (no token, no pairing secret)
            out["mask_box"] = self.mask_box.public()
        return out

    def _status_path(self) -> Path:
        return self.layout.session_dir(self.key.key_id_hex) / "status.json"

    def _status_after_passes(self, rt: Any) -> None:
        """The status write at the end of a request. With strict speculation it waits until the generator has run
        every dummy pass that is due: a file write (and fsync) on the event loop between the answer's last pass
        and the first dummy pass was a gap the provider could see, marking the end of the real passes (security
        review 2026-11, S20). After the dummy passes its timing depends on the public pass count only."""
        gen = getattr(rt, "generator", None)
        if self.options.speculation == "off" or gen is None:
            self._write_status_soon()
            return
        if self._status_task is not None and not self._status_task.done():
            return

        async def later() -> None:
            # wait for the generator to go idle without polling the loop (a periodic wake-up during the dummy
            # passes only would itself be a timing difference); a busy generator gets the write after 30 s
            with contextlib.suppress(Exception):
                busy = {t for t in (getattr(gen, "_task", None), getattr(gen, "_lane_task", None))
                        if t is not None and not t.done()} | set(getattr(gen, "_draining", ()) or ())
                if busy:
                    await asyncio.wait(busy, timeout=30.0)
            self._write_status_soon()

        self._status_task = asyncio.get_running_loop().create_task(later())

    def _write_status_soon(self) -> None:
        now = time.monotonic()
        if now - getattr(self, "_status_t", 0.0) >= 2.0:
            self._status_t = now
            self._write_status()

    def _write_status(self) -> None:
        """Merge this process's model states into ``<session>/status.json`` (for ``pgw sdk status``)."""
        try:
            path = self._status_path()
            if not path.parent.exists():
                return
            with self._status_lock, file_lock(path.with_suffix(".lock"), timeout_s=2.0):
                try:
                    cur = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    cur = {}
                models = cur.get("models") if isinstance(cur.get("models"), dict) else {}
                for n, h in self.models.items():
                    pub = h.public()
                    pub.pop("backend", None)
                    pub["pid"] = self.pid
                    pub["updated_at"] = time.time()
                    models[n] = pub
                cur.update({"key_id": self.key.key_id_hex, "service_url": self.key.service_url, "models": models,
                            "updated_at": time.time()})
                from pgw.core.fileio import atomic_write_text

                atomic_write_text(path, json.dumps(cur, indent=2, default=str) + "\n", mode=0o600)
        except Exception:  # status is best effort
            log.debug("status file not written", exc_info=True)

    # ---- shutdown ----------------------------------------------------------------------------------
    def close(self, timeout_s: float = 30.0) -> None:
        """Stop the models, the factories and the loop; close the mask store (idempotent).

        Order: the dummy passes still due (strict speculation) run first; requests still running are then cancelled
        (their callers get :class:`APIConnectionError`; their unused masks are burned, never reused); the runtimes
        stop; every task left on the loop is cancelled before the loop stops, so no caller waits forever. Bounded by
        about ``timeout_s`` in total."""
        with self._mu:
            if self._closed:
                return
            self._closed = True
            loop, thread = self._loop, self._thread
        if os.getpid() != self.pid:
            return
        deadline = time.monotonic() + timeout_s
        for h in list(self.models.values()):
            if h.mask_yield is not None:
                with contextlib.suppress(Exception):
                    h.mask_yield.close()  # another process may share (and take over) the factory: never held back
            if h.factory is not None:
                with contextlib.suppress(Exception):
                    h.factory.stop(timeout_s=max(1.0, min(30.0, 0.3 * timeout_s)))
        if loop is not None and thread is not None and thread.is_alive():
            async def _stop() -> None:
                for h in list(self.models.values()):
                    gen = getattr(h.runtime, "generator", None) if h.runtime is not None else None
                    if gen is not None and self.options.speculation != "off":
                        # strict speculation: let the dummy passes still due run first, so the provider sees one
                        # pass per generated token even when the application closes right after an answer
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(gen.wait_drained(), timeout=max(1.0, 0.6 * timeout_s))
                await _cancel_all(self._tasks, max(1.0, 0.1 * timeout_s))
                for h in list(self.models.values()):
                    if h.runtime is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(h.runtime.stop(), timeout=max(1.0, 0.2 * timeout_s))

            try:
                asyncio.run_coroutine_threadsafe(_stop(), loop).result(
                    timeout=max(1.0, deadline - time.monotonic()))
            except Exception:
                log.warning("stopping the models did not finish cleanly")
            try:  # whatever is still pending (a stuck runtime stop, background tasks): cancel, then stop the loop
                asyncio.run_coroutine_threadsafe(_cancel_all(None, 2.0), loop).result(timeout=5.0)
            except Exception:
                log.warning("tasks of the pgw client were still running at close")
            self._write_status()
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=10)
        if self.reporter is not None:
            with contextlib.suppress(Exception):
                self.reporter.close(timeout_s=5.0)
        if self.mask_box is not None:
            with contextlib.suppress(Exception):
                self.mask_box.stop(timeout_s=max(1.0, min(30.0, deadline - time.monotonic())))
        self._gc_stop.set()
        gct, self._gc_thread = self._gc_thread, None
        if gct is not None:
            gct.join(timeout=30)
        if self.store is not None:
            with contextlib.suppress(Exception):
                self.store.close()
            self.store = None
        if loop is not None and not loop.is_running():
            with contextlib.suppress(Exception):
                loop.close()


def _damaged_pack(exc: BaseException) -> bool:
    """A pack that fails its verification or cannot be parsed (bytes changed, file truncated or missing)."""
    if isinstance(exc, CoreIntegrityError | OSError | ValueError):
        return True
    m = str(getattr(exc, "message", "") or exc).lower()
    return any(w in m for w in ("manifest", "truncated", "inconsistent offsets", "safetensors", "no such file"))


def _disk_full(message: str) -> bool:
    m = message.lower()
    return "disk is full" in m or "no space left" in m or "not enough free space" in m or "quota" in m


async def _cancel_all(tasks: set[asyncio.Task[Any]] | None, timeout_s: float) -> None:
    """Cancel ``tasks`` (default: every task of the running loop but this one) and wait up to ``timeout_s``."""
    me = asyncio.current_task()
    todo = [t for t in (list(tasks) if tasks is not None else asyncio.all_tasks()) if t is not me and not t.done()]
    for t in todo:
        t.cancel()
    if todo:
        await asyncio.wait(todo, timeout=timeout_s)


def read_status(layout: CacheLayout) -> dict[str, Any]:
    """Every session's ``status.json`` and factory state under ``layout`` (for ``pgw sdk status``; no network)."""
    out: dict[str, Any] = {"cache_dir": str(layout.root), "state_dir": str(layout.state), "sessions": []}
    root = layout.root / "sessions"
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        entry: dict[str, Any] = {"key_id": d.name}
        with contextlib.suppress(OSError, ValueError):
            meta = json.loads((d / "enrollment.json").read_text(encoding="utf-8"))
            entry["enrollment"] = {k: meta.get(k) for k in ("service_url", "tenant", "enrolled_at", "ca_fingerprint",
                                                            "client_cert", "lane")}
            entry["enrollment"]["models"] = [m.get("name") for m in meta.get("models") or []]
        with contextlib.suppress(OSError, ValueError):
            entry["status"] = json.loads((d / "status.json").read_text(encoding="utf-8"))
        halts = HaltStore(layout.session_state_dir(d.name), d.name)
        with contextlib.suppress(OSError, ValueError):
            recs = {m: halts.load(m).public() for m in halts.models()}
            if recs:
                entry["integrity_halts"] = recs
        fdir = d / "factory"
        if fdir.is_dir():
            entry["factories"] = {f.name: read_factory_state(f) for f in sorted(fdir.iterdir()) if f.is_dir()}
        with contextlib.suppress(OSError, ValueError):
            from pgw.sdk.maskbox import STATUS_FILE

            entry["mask_box"] = json.loads((fdir / STATUS_FILE).read_text(encoding="utf-8"))
        out["sessions"].append(entry)
    return out


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _minutes(seconds: float) -> str:
    """``"40 seconds"`` / ``"3 minutes"`` for a wait."""
    s = max(0.0, float(seconds))
    if s < 90:
        return f"{max(1, round(s)):d} seconds"
    return f"{round(s / 60):d} minutes"


def _health_of(fac: Any) -> dict[str, Any]:
    """:meth:`pgw.sdk.factory.FactoryProcess.health` (``{}`` when unknown)."""
    fn = getattr(fac, "health", None)
    try:
        out = fn() if callable(fn) else None
    except Exception:  # pragma: no cover - status only
        return {}
    return out if isinstance(out, dict) else {}


def _check_stock_trouble(fac: Any) -> str | None:
    """Why a weight-free factory (``factory_weights="stream"``) cannot make masks: its check stock is empty and its
    weight passes keep failing (3 in a row), else ``None``. Requests then fail closed with this reason instead of
    waiting out the setup budget."""
    if fac is None or getattr(fac.plan, "factory_weights", "pack") != "stream":
        return None
    try:
        st = (fac.state() or {}).get("check_stock") or {}
    except Exception:  # pragma: no cover - status only
        return None
    if st.get("segments") or int(st.get("pass_failures") or 0) < 3:
        return None
    done = int(st.get("passes") or 0)
    return ("the weight-free factory has no check material: its stock is empty and "
            + ("no fingerprint-verified weight pass has completed" if not done else "its refill passes are failing")
            + f" (last pass error: {st.get('last_pass_error') or '?'}); see pgw sdk status")
