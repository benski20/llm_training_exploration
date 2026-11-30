"""The mask box server (``pgw maskbox serve``): a mask factory for every paired laptop, and its HTTPS API.

Production
    One generator per *lane* (model x masked head x schedule x ring x check format; :class:`pgw.maskbox.common.
    LaneSpec`), built on first demand by :func:`pgw.factory.runtime.build_generators` in a background thread (a
    lane that builds, e.g. a first start provisioning a model and its pks-v3 hint, never stalls the other lanes).
    Segments are made by ``workers`` worker processes (:mod:`pgw.maskbox.workers`; default for the encrypted
    source: one per available CPU, one thread each), each given one (laptop, lane, slots) job at a time; ``workers
    = 0`` makes them in the box process. ``source = "encrypted"``
    (default; no GPU here): the laptops' own pks-v3 factory plan with the provider's maskgen on ciphertexts
    (:mod:`pgw.maskbox.encrypted`). ``source = "plain"`` (opt-in): ``W8 r`` with ``mask_service = true``, the GPU
    mask service's guards (the bit-exact start-up check against an independent CPU reference, per-chunk output
    self-check, device scrubbing; a CPU device only with ``--allow-cpu``). Laptops with the same lane share
    its generator. Each laptop has its own :class:`pgw.factory.sinks.ExportSink` (segment DEKs HPKE-sealed to that
    laptop's store recipient key, Ed25519-signed with the box's key, bound to that store id), so a segment can be
    imported by exactly one laptop. Back-pressure: a laptop's outbox holds at most ``stock_slots`` per lane; among
    the (laptop, lane) pairs below that, the box makes the next segment for the one with the lowest stock (its
    outbox, the segments being made for it right now and the store stock it reported on its last poll). A laptop
    with little stock gets small segments first (64 slots, 256 on the encrypted standard schedule: one pks-v3
    group; doubling with its stock up to ``segment_slots``), so its first masks arrive within one small segment's
    time instead of a full one's.

API (``https://<box>:8470/pgw/v1/maskbox``; self-signed certificate, pinned by laptops)
    ``GET /hello`` (no auth): the box id. ``POST /pair`` (pairing secret in the body): registers the laptop and
    returns its bearer token and the box's signing public key. With the token: ``POST /lanes`` (register a lane),
    ``GET /status`` (this laptop's lanes), ``GET /outbox`` (list; ``X-PGW-Stock`` reports the laptop's store stock
    per lane), ``GET /outbox/<file>`` and ``DELETE /outbox/<file>`` (the courier's semantics, :mod:`pgw.factory.
    courier`). A token only ever reaches its own laptop's outbox.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import shutil
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pgw.core.errors import AuthError, ConfigError, PGWError
from pgw.maskbox.common import API, MAX_JSON_BODY, PIN_HEX, LaneSpec, ensure_box_certificate
from pgw.maskbox.registry import Registry

__all__ = ["BoxConfig", "MaskBox"]

log = logging.getLogger(__name__)

_LANE_RETRY_S = 300.0
_REPORT_FRESH_S = 120.0
#: a lane whose segment failed is skipped for this long (the other lanes go on)
_LANE_PAUSE_S = 5.0
#: the smallest segment of the ramp (64 fused slots fill exactly one 256-row pks-v3 group with the top-digit plan)
_RAMP_SLOTS = 64
#: rows of one pks-v3 maskgen group: the encrypted standard schedule's smallest efficient segment
_HE_GROUP_SLOTS = 256


@dataclass
class BoxConfig:
    """Settings of one mask box (``pgw maskbox serve``)."""

    state_dir: Path
    packs: tuple[Path, ...] = ()
    variants: tuple[Path, ...] = ()
    device: str = "auto"
    backend: str = "auto"
    allow_cpu: bool = False
    host: str = "0.0.0.0"  # noqa: S104 - the box serves the customer's network
    port: int = 8470
    advertise: str | None = None
    #: per laptop and lane: the most undelivered slots kept in its outbox
    stock_slots: int = 1024
    segment_slots: int = 1024
    chunk_slots: int | None = None
    poll_s: float = 2.0
    check_rows: int = 4
    check_linears: int = 8
    #: ``"encrypted"`` (default: pks-v3 with the provider's GPUs; no GPU here; :mod:`pgw.maskbox.encrypted`) or
    #: ``"plain"`` (``W8 r`` on this machine's GPU, or its CPU with ``allow_cpu``; :mod:`pgw.factory.mask_service`)
    source: str = "encrypted"
    #: ``source="encrypted"``: the customer's SDK key, the hint choice, a test provisioner
    api_key: str | None = None
    hint: str = "auto"
    #: worker processes making segments (None: one per available CPU for the encrypted source, 0 for the plain one;
    #: 0: in the box process)
    workers: int | None = None
    #: CPU threads per worker process (0: available CPUs // workers, at least 1; in-process: every CPU)
    threads: int = 0
    provisioner: Any = None
    enroll_transport: Any = None


@dataclass
class _Lane:
    spec: LaneSpec
    status: str = "pending"  # pending -> building -> ready | failed
    error: str | None = None
    gen: Any = None
    retry_at: float = 0.0
    segments: int = 0
    slots: int = 0
    seconds: float = 0.0
    built_s: float = 0.0
    generation: int = 0  # the provider session the encrypted generator was built with
    laptops: set[str] = field(default_factory=set)
    build: int = 0  # bumped on every (re)build: workers rebuild their generator when it changes
    settings_json: str | None = None  # the FactorySettings workers build the lane's generator from
    paused_until: float = 0.0
    building: bool = False
    clock: _BusyClock = field(default_factory=lambda: _BusyClock())
    bytes_up: int = 0
    bytes_down: int = 0
    worker_build_s: list[float] = field(default_factory=list)  # each worker build of this lane (seconds)

    def public(self) -> dict[str, Any]:
        busy = self.clock.seconds()
        rate = self.slots / busy if busy > 0 else None
        return {"lane": self.spec.key, "model": self.spec.model, "fingerprint": self.spec.fingerprint,
                "ring": self.spec.ring, "schedule": self.spec.schedule, "status": self.status, "error": self.error,
                "segments": self.segments, "slots": self.slots, "slots_per_s": rate,
                "worker_seconds": round(self.seconds, 3), "provider_bytes_up": self.bytes_up,
                "provider_bytes_down": self.bytes_down,
                "worker_build_s": [round(x, 1) for x in self.worker_build_s[-64:]] or None,
                "device": str(getattr(self.gen, "device", "")) or None, "build_s": self.built_s or None}


class _BusyClock:
    """Wall time during which at least one segment was being made (the rate denominator with parallel workers)."""

    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._open = 0
        self._since = 0.0
        self._total = 0.0

    def start(self) -> None:
        with self._mu:
            if self._open == 0:
                self._since = time.perf_counter()
            self._open += 1

    def stop(self) -> None:
        with self._mu:
            self._open = max(0, self._open - 1)
            if self._open == 0:
                self._total += time.perf_counter() - self._since

    def seconds(self) -> float:
        with self._mu:
            return self._total + (time.perf_counter() - self._since if self._open else 0.0)


class _Server(ThreadingHTTPServer):
    """Daemon request threads; failed handshakes (a laptop refusing the certificate, a port scan) are logged at
    debug level instead of a traceback on stderr."""

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        log.debug("mask box: connection from %s ended with an error", client_address, exc_info=True)


class MaskBox:
    """The box: registry, production loop and HTTPS API (see the module docstring)."""

    def __init__(self, cfg: BoxConfig):
        from pgw.maskstore.partner import PartnerSigningKey

        self.cfg = cfg
        self.state = Path(cfg.state_dir)
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.state, 0o700)
        self.registry = Registry(self.state)
        self.box_id = self.registry.box_id
        from pgw.maskbox.common import resolve_advertise

        adv = cfg.advertise or f"{resolve_advertise(cfg.host)}:{cfg.port}"
        adv_host = adv.rsplit(":", 1)[0].strip("[]")
        self.cert_file, self.key_file, self.cert_sha256 = ensure_box_certificate(
            self.state / "tls", (adv_host, cfg.host))
        kf = self.state / "signing.key"
        self.signing_key = PartnerSigningKey(kf) if kf.exists() else PartnerSigningKey.generate(kf)
        self.advertise = adv
        if cfg.source not in ("encrypted", "plain"):
            raise ConfigError("mask box source must be 'encrypted' or 'plain'")
        self.packs = self._index_packs(cfg.packs)
        self.variants = self._index_variants(cfg.variants)
        from pgw.core.cpus import available_cpus

        cpus = available_cpus()
        self.workers = int(cfg.workers) if cfg.workers is not None else (cpus if cfg.source == "encrypted" else 0)
        if self.workers < 0:
            raise ConfigError("mask box workers must be >= 0")
        #: CPU threads of each worker process (in-process: of the box's own segment work)
        self.threads = int(cfg.threads) if cfg.threads > 0 else (max(1, cpus // self.workers) if self.workers
                                                                  else cpus)
        self.pool: Any = None
        self.provider: Any = None
        if cfg.source == "encrypted":
            if not cfg.api_key:
                raise ConfigError("the encrypted mask source needs your organisation's SDK key (PGW_API_KEY or "
                                  "--api-key-file); --source plain computes the masks on this machine instead")
            from pgw.maskbox.encrypted import ProviderSource

            self.provider = ProviderSource(cfg.api_key, self.state, hint=cfg.hint, provisioner=cfg.provisioner,
                                           threads=self.threads, enroll_transport=cfg.enroll_transport).start()
        self.lanes: dict[str, _Lane] = {}
        self._sinks: dict[str, Any] = {}
        #: per (laptop, lane): what the laptop last reported (store stock, its target, mask slots per token, time)
        self._reported: dict[tuple[str, str], dict[str, float]] = {}
        #: per (laptop, lane): slots made for it; production totals (busy seconds) of the whole box
        self._made: dict[tuple[str, str], int] = {}
        self.slots_made = 0
        self.busy_s = 0.0  # worker-seconds (summed over workers)
        self._clock = _BusyClock()  # wall time with at least one segment in progress
        self._served_at: dict[tuple[str, str], float] = {}
        #: segments being made: job id -> (laptop, lane key, slots); slots in flight per (laptop, lane)
        self._jobs: dict[int, tuple[str, str, int]] = {}
        self._inflight: dict[tuple[str, str], int] = {}
        self._job_seq = 0
        self._mu = threading.RLock()
        self._gen_mu = threading.Lock()
        self._build_mu = threading.Lock()  # one lane build at a time (each may provision and build a hint)
        self.wake = threading.Event()
        self.stop_event = threading.Event()
        self._httpd: ThreadingHTTPServer | None = None
        self._threads: list[threading.Thread] = []
        self._status_at = 0.0
        self._status_mu = threading.Lock()
        self.started_at = time.time()

    # ---- packs ------------------------------------------------------------------------------------------------
    @staticmethod
    def _index_packs(paths: tuple[Path, ...]) -> dict[str, Path]:
        from pgw.modelpack import ModelPack

        out: dict[str, Path] = {}
        for p in paths:
            pk = ModelPack.open(p, verify="fingerprint")
            try:
                out[str(pk.fingerprint)] = Path(p)
                log.info("mask box: pack %s (%s) at %s", pk.name, str(pk.fingerprint)[:12], p)
            finally:
                with contextlib.suppress(Exception):
                    pk.close()
        return out

    @staticmethod
    def _index_variants(paths: tuple[Path, ...]) -> dict[str, Path]:
        from pgw.modelpack.variant import read_variant_manifest

        out: dict[str, Path] = {}
        for p in paths:
            v = read_variant_manifest(p)
            out[str(v.fingerprint)] = Path(p)
            log.info("mask box: model variant %s (%s) at %s", v.name, str(v.fingerprint)[:12], p)
        return out

    # ---- lanes ------------------------------------------------------------------------------------------------
    def lane(self, spec: LaneSpec) -> _Lane:
        """The lane of ``spec`` (registered as pending when new; refused early when this box cannot make it)."""
        with self._mu:
            ln = self.lanes.get(spec.key)
            if ln is None:
                ln = self.lanes[spec.key] = _Lane(spec)
                why = self._cannot_serve(spec)
                if why:
                    ln.status, ln.error, ln.retry_at = "failed", why, float("inf")
            return ln

    def _cannot_serve(self, spec: LaneSpec) -> str | None:
        if self.provider is not None:
            why: str | None = self.provider.cannot_serve(spec)
            return why
        if spec.pack_fingerprint not in self.packs:
            have = ", ".join(fp[:12] for fp in self.packs) or "none"
            return (f"this mask box has no pack {spec.pack_fingerprint[:12]} for {spec.model or 'this model'} "
                    f"(it holds: {have}); add it with --pack or --model and restart the box")
        if spec.variant_fingerprint is not None and spec.variant_fingerprint not in self.variants:
            return (f"this mask box has no model variant {spec.variant_fingerprint[:12]} ({spec.model}); add its "
                    "directory with --variant and restart the box")
        return None

    def _settings(self, spec: LaneSpec) -> Any:
        from pgw.factory.config import FactorySettings

        kw: dict[str, Any] = {
            "pack_path": self.packs[spec.pack_fingerprint], "ring": spec.ring, "rings": (spec.ring,),
            "device": self.cfg.device, "backend": self.cfg.backend, "mask_service": True,
            "mask_service_allow_cpu": bool(self.cfg.allow_cpu), "mask_service_check_rows": self.cfg.check_rows,
            "mask_service_check_linears": self.cfg.check_linears, "state_dir": self.state / "lanes" / spec.key,
            "factory_id": f"maskbox-{self.box_id}", "output": "store", "he_service_url": None,
            "he_service_urls": (),
        }
        if self.cfg.chunk_slots is not None:
            kw["chunk_slots"] = int(self.cfg.chunk_slots)
        if spec.schedule == "fused2":
            kw.update({"schedule": "fused2", "fused2_head": True, "fused2_migrate_bits": 8, "check_field": "auto",
                       "masked_head": False, "fused2_expect_fingerprint": spec.fingerprint,
                       "fused2_tables_cache_dir": self.state / "tables" / spec.pack_fingerprint[:16]})
            if spec.variant_fingerprint is not None:
                kw["fused2_variant_path"] = self.variants[spec.variant_fingerprint]
        else:
            kw.update({"check_field": spec.check_field, "masked_head": bool(spec.masked_head)})
        return FactorySettings(**kw)

    def _start_build(self, ln: _Lane) -> None:
        """Build ``ln`` in a background thread (one build at a time; production of ready lanes goes on)."""
        with self._mu:
            if ln.building:
                return
            ln.building, ln.status, ln.error = True, "building", None

        def run() -> None:
            try:
                with self._build_mu:
                    if not self.stop_event.is_set():
                        self._build(ln)
            finally:
                ln.building = False
                self.write_status()
                self.wake.set()

        threading.Thread(target=run, name=f"pgw-maskbox-build-{ln.spec.key}", daemon=True).start()

    def _build(self, ln: _Lane) -> None:
        from pgw.factory.runtime import build_generators, open_packs

        spec = ln.spec
        ln.status, ln.error = "building", None
        t0 = time.perf_counter()
        try:
            if self.provider is not None:  # pks-v3 with the provider's GPUs (the laptop factory's own plan)
                ln.generation = self.provider.generation
                s = self.provider.settings(spec, state_dir=self.state / "lanes" / spec.key,
                                           segment_slots=int(self.cfg.segment_slots), chunk_slots=self.cfg.chunk_slots,
                                           factory_id=f"maskbox-{self.box_id}")
            else:
                s = self._settings(spec)
            # plain: the bit-exact start-up check runs here; encrypted: the hint is built or fetched here
            gens = build_generators(s, open_packs(s))
            if len(gens) != 1:  # pragma: no cover - one pack, one ring
                raise ConfigError("expected one generator per lane")
            gen = next(iter(gens.values()))
            if str(gen.fingerprint) != spec.fingerprint:
                raise ConfigError(
                    f"this box derives fingerprint {str(gen.fingerprint)[:12]} for {spec.model or 'the lane'}, but "
                    f"the laptop reserves masks under {spec.fingerprint[:12]} (another pack, head or variant "
                    "setting): refusing to make masks it cannot use")
            old, ln.gen = ln.gen, gen
            ln.settings_json = s.model_dump_json()
            ln.build += 1
            ln.status = "ready"
            ln.built_s = time.perf_counter() - t0
            if old is not None:
                with contextlib.suppress(Exception):
                    old.close()
            log.info("mask box: lane %s (%s %s %s) ready on %s in %.1fs", spec.key, spec.model, spec.schedule,
                     spec.ring, getattr(gen, "device", "?"), ln.built_s)
        except Exception as exc:
            ln.gen = None
            ln.status = "failed"
            ln.error = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
            ln.retry_at = time.time() + _LANE_RETRY_S
            log.error("mask box: lane %s (%s) cannot be served: %s", spec.key, spec.model, ln.error)

    # ---- per-laptop outboxes -------------------------------------------------------------------------------------
    def laptop_dir(self, laptop_id: str) -> Path:
        return self.state / "laptops" / laptop_id

    def sink(self, laptop_id: str, rec: dict[str, Any]) -> Any:
        """The laptop's export sink (sealed to its recipient key, signed, bound to its store id)."""
        from pgw.factory.sinks import ExportSink

        with self._mu:
            key = f"{laptop_id}:{rec['store_id']}:{rec['recipient_public']}"
            s = self._sinks.get(key)
            if s is None:
                s = ExportSink(self.laptop_dir(laptop_id) / "export", base64.b64decode(rec["recipient_public"]),
                               signing_key=self.signing_key, destination_store_id=str(rec["store_id"]))
                s.recover()
                for k in [k for k in self._sinks if k.startswith(laptop_id + ":")]:
                    del self._sinks[k]  # re-paired with another store or key
                self._sinks[key] = s
            return s

    def outbox(self, laptop_id: str) -> Path:
        return self.laptop_dir(laptop_id) / "export" / "outbox"

    def report_stock(self, laptop_id: str, stock: dict[str, Any]) -> None:
        """A laptop's poll: per lane its store stock (``have``), its target and its mask slots per token (an int
        alone is ``have``)."""
        now = time.time()
        with self._mu:
            for lane_key, v in stock.items():
                d = v if isinstance(v, dict) else {"have": v}
                self._reported[(laptop_id, str(lane_key)[:32])] = {
                    "have": float(max(0, int(d.get("have", 0)))), "target": float(max(0, int(d.get("target", 0)))),
                    "per_token": float(min(16, max(1, int(d.get("per_token", 1))))), "at": now}
        self.wake.set()

    def cap(self, laptop_id: str, lane_key: str) -> int:
        """Most undelivered slots kept for one laptop and lane: ``stock_slots`` per token, times the mask slots
        the laptop uses per token (``spec_rows`` with speculation)."""
        rep = self._reported.get((laptop_id, lane_key))
        return int(self.cfg.stock_slots * (rep["per_token"] if rep else 1))

    # ---- production -------------------------------------------------------------------------------------------
    def _sync(self) -> list[tuple[str, dict[str, Any], _Lane]]:
        """Registry -> lanes; delete revoked laptops' outboxes. Returns the active (laptop, record, lane) triples."""
        out = []
        laptops = self.registry.laptops(include_revoked=True)
        for lid, rec in laptops.items():
            if rec.get("revoked"):
                d = self.laptop_dir(lid)
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)
                    log.info("mask box: laptop %s revoked; its outbox was deleted", lid)
                continue
            for d in (rec.get("lanes") or {}).values():
                try:
                    ln = self.lane(LaneSpec.from_dict(d))
                except ConfigError as exc:
                    log.warning("mask box: laptop %s has a bad lane: %s", lid, exc.message)
                    continue
                ln.laptops.add(lid)
                out.append((lid, rec, ln))
        return out

    def _stock(self, lid: str, rec: dict[str, Any], ln: _Lane) -> tuple[int, float, int, dict[str, float] | None]:
        """``(outbox + in-flight slots, the laptop's fresh reported stock, cap, its fresh report)`` of one laptop and
        lane.

        Raises:
            PGWError: the laptop's outbox is unusable.
        """
        from pgw.core.ring import RingParams

        queued = self.sink(lid, rec).available_slots(ln.spec.fingerprint, RingParams.from_name(ln.spec.ring))
        queued += self._inflight.get((lid, ln.spec.key), 0)
        rep = self._reported.get((lid, ln.spec.key))
        fresh = rep is not None and time.time() - rep["at"] < _REPORT_FRESH_S
        return (queued, rep["have"] if rep is not None and fresh else 0.0, self.cap(lid, ln.spec.key),
                rep if fresh else None)

    def _pick(self, active: list[tuple[str, dict[str, Any], _Lane]]) -> tuple[str, dict[str, Any], _Lane] | None:
        """The (laptop, lane) to make the next segment for: lowest stock first (outbox + in flight + reported),
        ties to the one served longest ago; ``None`` when every laptop is full."""
        best: tuple[tuple[float, float], tuple[str, dict[str, Any], _Lane]] | None = None
        now = time.time()
        for lid, rec, ln in active:
            if ln.status != "ready" or ln.paused_until > now:
                continue
            try:
                queued, have, cap, rep = self._stock(lid, rec, ln)
            except PGWError as exc:
                log.warning("mask box: outbox of laptop %s unusable: %s", lid, exc.message)
                continue
            # ahead of time: fill while the outbox has room and (outbox + the laptop's own stock) is below the
            # laptop's target plus the outbox; a laptop that does not report (asleep, offline) gets its outbox full
            if queued + 1 > cap or (rep is not None and queued + have >= rep["target"] + cap):
                continue
            prio = (float(queued + have), self._served_at.get((lid, ln.spec.key), 0.0))
            if best is None or prio < best[0]:
                best = (prio, (lid, rec, ln))
        return best[1] if best is not None else None

    def _ramp_floor(self, ln: _Lane) -> int:
        """The smallest segment of the ramp: 64 slots, except on the encrypted standard schedule, where one K32
        mask per slot fills a pks-v3 group (256 rows of every maskgen item) only at 256 slots (smaller segments pay
        for the whole group at the provider and on the box: 2-3.5x the provider CPU per slot measured at 32 slots)."""
        if self.provider is not None and ln.spec.schedule != "fused2":
            return _HE_GROUP_SLOTS
        return _RAMP_SLOTS

    def _segment_slots(self, lid: str, rec: dict[str, Any], ln: _Lane) -> int:
        """The next segment's size: ``segment_slots`` (at most ``stock_slots``), smaller while the laptop has little
        stock (a ramp from :meth:`_ramp_floor`, doubling with its stock)."""
        full = max(16, min(int(self.cfg.segment_slots), int(self.cfg.stock_slots)))
        with contextlib.suppress(Exception):
            full = min(full, int(ln.gen.max_segment_slots()))
        queued, have, _cap, _rep = self._stock(lid, rec, ln)
        return max(16, min(full, max(self._ramp_floor(ln), int(queued + have))))

    def _schedule_builds(self, active: list[tuple[str, dict[str, Any], _Lane]]) -> None:
        now = time.time()
        for ln in {id(x[2]): x[2] for x in active}.values():
            if ln.building:
                continue
            if (self.provider is not None and ln.status == "ready"
                    and ln.generation != self.provider.generation):
                ln.status = "pending"  # enrolled again: new token and certificate for the factory
            if ln.status == "pending" or (ln.status == "failed" and now >= ln.retry_at):
                self._start_build(ln)

    def produce_once(self) -> bool:
        """Start the builds of pending lanes (in the background) and hand the neediest laptops' next segments to
        idle workers (or, without workers, make one here); ``False`` when there was nothing to do."""
        active = self._sync()
        self._schedule_builds(active)
        if self.pool is None:
            return self._produce_inline(active)
        busy = False
        for k in self.pool.idle():
            job = self._pick(active)
            if job is None:
                break
            self._dispatch(k, *job)
            busy = True
        return busy

    def _begin(self, lid: str, ln: _Lane, slots: int) -> int:
        with self._mu:
            self._job_seq += 1
            jid = self._job_seq
            self._jobs[jid] = (lid, ln.spec.key, slots)
            self._inflight[(lid, ln.spec.key)] = self._inflight.get((lid, ln.spec.key), 0) + slots
        self._clock.start()
        ln.clock.start()
        return jid

    def _end(self, jid: int, *, seg: str | None, seconds: float, error: str | None = None,
             nbytes: tuple[int, int] = (0, 0), build_s: float = 0.0) -> None:
        with self._mu:
            job = self._jobs.pop(jid, None)
            if job is None:
                return
            lid, key, slots = job
            left = self._inflight.get((lid, key), 0) - slots
            if left > 0:
                self._inflight[(lid, key)] = left
            else:
                self._inflight.pop((lid, key), None)
            ln = self.lanes[key]
            self._clock.stop()
            ln.clock.stop()
            ln.seconds += seconds
            self.busy_s += seconds
            if error is None:
                ln.segments += 1
                ln.slots += slots
                ln.bytes_up += nbytes[0]
                ln.bytes_down += nbytes[1]
                if build_s > 0:
                    ln.worker_build_s.append(build_s)
                self._made[(lid, key)] = self._made.get((lid, key), 0) + slots
                self.slots_made += slots
                ln.error = None
                self._served_at[(lid, key)] = time.time()
            else:
                ln.error = error
                ln.paused_until = time.time() + _LANE_PAUSE_S
        if error is not None:
            log.error("mask box: segment for laptop %s lane %s failed: %s", lid, key, error)
        else:
            log.info("mask box: segment %s for laptop %s (%s): %d slots in %.2fs (%.1f slots/s)", seg, lid,
                     ln.spec.model or key, slots, seconds, slots / max(seconds, 1e-9))

    def _dispatch(self, k: int, lid: str, rec: dict[str, Any], ln: _Lane) -> None:
        slots = self._segment_slots(lid, rec, ln)
        jid = self._begin(lid, ln, slots)
        job = {"id": jid, "lane": ln.spec.key, "build": ln.build, "settings": ln.settings_json,
               "fingerprint": ln.spec.fingerprint, "laptop": lid, "export_dir": str(self.laptop_dir(lid) / "export"),
               "store_id": str(rec["store_id"]), "recipient": str(rec["recipient_public"]), "slots": slots,
               "chunk_slots": self.cfg.chunk_slots, "factory_id": f"maskbox-{self.box_id}-w{k}"}
        try:
            self.pool.submit(k, job)
        except Exception as exc:  # pragma: no cover - a worker that just died
            self._end(jid, seg=None, seconds=0.0, error=f"{type(exc).__name__}: {exc}")

    def _on_result(self, msg: dict[str, Any]) -> None:
        """A worker's answer (from the pool's reader thread)."""
        if msg.get("t") == "done":
            self._end(int(msg["id"]), seg=str(msg.get("segment")), seconds=float(msg.get("seconds", 0.0)),
                      nbytes=(int(msg.get("bytes_up", 0)), int(msg.get("bytes_down", 0))),
                      build_s=float(msg.get("build_s", 0.0)))
        elif msg.get("t") == "error":
            self._end(int(msg["id"]), seg=None, seconds=float(msg.get("seconds", 0.0)),
                      error=str(msg.get("message") or "worker error"))
        else:
            return
        self.write_status(throttle=True, every_s=1.0)
        self.wake.set()

    def _produce_inline(self, active: list[tuple[str, dict[str, Any], _Lane]]) -> bool:
        """``workers = 0``: make one segment in this process."""
        from pgw.maskbox.workers import remote_bytes

        job = self._pick(active)
        if job is None:
            return False
        lid, rec, ln = job
        sink = self.sink(lid, rec)
        slots = self._segment_slots(lid, rec, ln)
        jid = self._begin(lid, ln, slots)
        t0 = time.perf_counter()
        try:
            with self._gen_mu:
                up0, down0 = remote_bytes(ln.gen)
                seg = ln.gen.generate_into_store(sink, slots, chunk_slots=self.cfg.chunk_slots,
                                                 factory_id=f"maskbox-{self.box_id}")
                up1, down1 = remote_bytes(ln.gen)
        except Exception as exc:
            self._end(jid, seg=None, seconds=time.perf_counter() - t0,
                      error=getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}")
            return True
        self._end(jid, seg=str(seg), seconds=time.perf_counter() - t0, nbytes=(up1 - up0, down1 - down0))
        self.write_status()
        return True

    def run_production(self) -> None:
        while not self.stop_event.is_set():
            try:
                busy = self.produce_once()
            except Exception as exc:  # never die: report and retry
                log.exception("mask box production loop error: %r", exc)
                busy = False
                self.stop_event.wait(5.0)
            if not busy:
                self.write_status(throttle=True)
                self.wake.wait(self.cfg.poll_s)
                self.wake.clear()

    # ---- status -----------------------------------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Public status (no secrets): lanes, laptops and their outbox stock."""
        from pgw.core.ring import RingParams

        laptops: dict[str, Any] = {}
        for lid, rec in self.registry.laptops().items():
            lanes = {}
            for d in (rec.get("lanes") or {}).values():
                with contextlib.suppress(ConfigError):
                    spec = LaneSpec.from_dict(d)
                    queued = 0
                    with contextlib.suppress(Exception):
                        queued = self.sink(lid, rec).available_slots(spec.fingerprint, RingParams.from_name(spec.ring))
                    rep = self._reported.get((lid, spec.key))
                    lanes[spec.key] = {"model": spec.model, "outbox_slots": queued,
                                       "outbox_cap": self.cap(lid, spec.key),
                                       "reported_stock": int(rep["have"]) if rep else None,
                                       "reported_target": int(rep["target"]) if rep else None,
                                       "slots_per_token": int(rep["per_token"]) if rep else None,
                                       "reported_at": rep["at"] if rep else None,
                                       "slots_made": self._made.get((lid, spec.key), 0)}
            laptops[lid] = {"name": rec.get("name"), "store_id": str(rec.get("store_id", ""))[:12],
                            "paired_at": rec.get("paired_at"), "lanes": lanes}
        return {"box_id": self.box_id, "advertise": self.advertise, "cert_pin": self.cert_sha256[:PIN_HEX],
                "signing_key_id": self.signing_key.key_id, "started_at": self.started_at, "updated_at": time.time(),
                "source": self.cfg.source, "device": self.cfg.device, "stock_slots": self.cfg.stock_slots,
                "slots_made": self.slots_made, "worker_s": round(self.busy_s, 3),
                "busy_s": round(self._clock.seconds(), 3),
                "slots_per_s": self.slots_made / self._clock.seconds() if self._clock.seconds() > 0 else None,
                "workers": self.pool.status() if self.pool is not None else {"workers": 0,
                                                                             "threads": self.threads},
                "packs": {fp[:16]: str(p) for fp, p in self.packs.items()},
                "lanes": {k: ln.public() for k, ln in self.lanes.items()}, "laptops": laptops}

    def write_status(self, throttle: bool = False, every_s: float = 5.0) -> None:
        if throttle and time.time() - self._status_at < every_s:
            return
        self._status_at = time.time()
        from pgw.maskstore.counters import atomic_write

        with self._status_mu, contextlib.suppress(Exception):
            atomic_write(self.state / "status.json", json.dumps(self.status(), indent=1, default=str).encode(),
                         fsync=False, mode=0o600)

    # ---- HTTP -------------------------------------------------------------------------------------------------
    def _handler(self) -> type[BaseHTTPRequestHandler]:
        box = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "pgw-maskbox/1"
            timeout = 120  # seconds per socket operation (handshake included)
            sys_version = ""

            def log_message(self, fmt: str, *args: Any) -> None:  # no tokens in paths; debug only
                log.debug("maskbox %s - " + fmt, self.client_address[0], *args)

            def _send(self, code: int, body: Any) -> None:
                data = json.dumps(body, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> Any:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_JSON_BODY:
                    raise ConfigError("request body too large")
                raw = self.rfile.read(n) if n else b""
                try:
                    return json.loads(raw.decode() or "{}")
                except ValueError as exc:
                    raise ConfigError("request body is not JSON") from exc

            def _laptop(self) -> tuple[str, dict[str, Any]]:
                return box.registry.authenticate(self.headers.get("Authorization"))

            def _route(self, method: str) -> None:
                path = urllib.parse.urlsplit(self.path).path
                if not path.startswith(API + "/"):
                    self._send(404, {"error": "not found"})
                    return
                sub = path[len(API):]
                try:
                    if method == "GET" and sub == "/hello":
                        self._send(200, {"box_id": box.box_id, "version": 1})
                    elif method == "POST" and sub == "/pair":
                        self._pair()
                    elif method == "POST" and sub == "/lanes":
                        lid, _rec = self._laptop()
                        spec = LaneSpec.from_dict(self._body().get("lane"))
                        box.registry.add_lane(lid, spec)
                        ln = box.lane(spec)
                        box.wake.set()
                        self._send(200, {"lane": ln.public()})
                    elif method == "GET" and sub == "/status":
                        lid, rec = self._laptop()
                        self._send(200, box.laptop_status(lid, rec))
                    elif sub == "/outbox" and method == "GET":
                        lid, rec = self._laptop()
                        self._stock(lid)
                        from pgw.factory.courier import list_outbox

                        box.sink(lid, rec)  # creates the outbox (and recovers staging) on first use
                        self._send(200, {"segments": list_outbox(box.outbox(lid))})
                    elif sub.startswith("/outbox/") and method in ("GET", "DELETE"):
                        lid, _rec = self._laptop()
                        self._file(lid, sub[len("/outbox/"):], method)
                    else:
                        self._send(404, {"error": "not found"})
                except AuthError as exc:
                    self._send(401, {"error": exc.message})
                except ConfigError as exc:
                    self._send(400, {"error": exc.message})
                except PGWError as exc:
                    self._send(500, {"error": exc.message})

            def _pair(self) -> None:
                body = self._body()
                try:
                    rp = base64.b64decode(str(body.get("recipient_public", "")), validate=True)
                    lanes = [LaneSpec.from_dict(d) for d in (body.get("lanes") or [])]
                    lid, token = box.registry.pair(str(body.get("secret", "")), store_id=str(body.get("store_id", "")),
                                                   recipient_public=rp, name=str(body.get("name", "")), lanes=lanes)
                except AuthError:
                    time.sleep(0.5)  # slows guessing (the secrets have 192 bits anyway)
                    raise
                except (ValueError, TypeError) as exc:
                    raise ConfigError("malformed pairing request") from exc
                log.info("mask box: laptop %s paired (%s)", lid, str(body.get("name", ""))[:40])
                for spec in lanes:
                    box.lane(spec)
                box.wake.set()
                self._send(200, {"laptop_id": lid, "token": token, "box_id": box.box_id,
                                 "signing_public_key": base64.b64encode(box.signing_key.public_bytes()).decode(),
                                 "signing_key_id": box.signing_key.key_id})

            def _stock(self, lid: str) -> None:
                raw = self.headers.get("X-PGW-Stock")
                if not raw:
                    return
                try:
                    d = json.loads(raw)
                    box.report_stock(lid, {str(k)[:32]: v for k, v in dict(d).items()})
                except (ValueError, TypeError):
                    pass

            def _file(self, lid: str, name: str, method: str) -> None:
                from pgw.factory.courier import _NAME, _SUFFIX

                name = urllib.parse.unquote(name)
                root = box.outbox(lid).resolve()
                p = (root / name).resolve() if _NAME.match(name) else None
                if p is None or p.parent != root:
                    self._send(404, {"error": "not found"})
                    return
                if method == "DELETE":
                    if not p.name.endswith(_SUFFIX):
                        self._send(400, {"error": "delete the segment, not its signature"})
                        return
                    existed = p.exists()
                    from pgw.maskstore.admin import _retire_source

                    with box._mu:
                        _retire_source(p)
                    box.wake.set()
                    self._send(200 if existed else 404, {"deleted": p.name, "existed": existed})
                    return
                try:
                    f = p.open("rb")
                except OSError:
                    self._send(404, {"error": "not found"})
                    return
                with f:
                    size = os.fstat(f.fileno()).st_size
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    shutil.copyfileobj(f, self.wfile, 1 << 20)

            def do_GET(self) -> None:
                self._route("GET")

            def do_POST(self) -> None:
                self._route("POST")

            def do_DELETE(self) -> None:
                self._route("DELETE")

        return Handler

    def laptop_status(self, lid: str, rec: dict[str, Any]) -> dict[str, Any]:
        """What one laptop may see: its own lanes (status, errors, outbox stock) and the box id."""
        from pgw.core.ring import RingParams

        lanes = {}
        for d in (rec.get("lanes") or {}).values():
            with contextlib.suppress(ConfigError):
                spec = LaneSpec.from_dict(d)
                ln = self.lane(spec)
                queued = 0
                with contextlib.suppress(Exception):
                    queued = self.sink(lid, rec).available_slots(spec.fingerprint, RingParams.from_name(spec.ring))
                lanes[spec.key] = {**ln.public(), "outbox_slots": queued}
        return {"laptop_id": lid, "box_id": self.box_id, "lanes": lanes}

    def start(self) -> MaskBox:
        """Start the HTTPS server and the production thread."""
        import ssl

        httpd = _Server((self.cfg.host, int(self.cfg.port)), self._handler())
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(str(self.cert_file), str(self.key_file))
        # the handshake runs in the request thread (a slow client never stalls accept), bounded by the timeout
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True, do_handshake_on_connect=False)
        self._httpd = httpd
        if int(self.cfg.port) == 0 and self.cfg.advertise is None:  # an ephemeral port (tests): advertise the real one
            self.advertise = f"{self.advertise.rsplit(':', 1)[0]}:{self.port}"
        self._write_box_json()
        if self.workers > 0:
            self._recover_worker_staging()
            from pgw.maskbox.workers import WorkerPool

            self.pool = WorkerPool(self.workers, threads=self.threads, signing_key_file=self.state / "signing.key",
                                   on_result=self._on_result).start()
        for target, name in ((httpd.serve_forever, "pgw-maskbox-http"), (self.run_production, "pgw-maskbox-prod")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        log.info("mask box %s serving on %s:%d (advertised %s, certificate pin %s); %s", self.box_id, self.cfg.host,
                 self.port, self.advertise, self.cert_sha256[:PIN_HEX],
                 f"{self.workers} worker process(es) x {self.threads} thread(s)" if self.workers
                 else f"segments made in this process ({self.threads} thread(s))")
        return self

    def _recover_worker_staging(self) -> None:
        """Before any worker runs: publish segments that a previous run's workers committed in their staging stores
        but did not move to the outbox (they are sealed to their laptop and unused), from every ``.staging-w<k>``
        (also those of workers this run does not have)."""
        from pgw.factory.sinks import ExportSink
        from pgw.maskbox.workers import STAGING_PREFIX

        laptops = self.registry.laptops()
        for d in sorted(self.state.glob(f"laptops/*/export/{STAGING_PREFIX}*")):
            rec = laptops.get(d.parent.parent.name)
            if rec is None or not d.is_dir():
                continue
            try:
                s = ExportSink(d.parent, base64.b64decode(rec["recipient_public"]), signing_key=self.signing_key,
                               destination_store_id=str(rec["store_id"]), staging_dir=d)
                s.recover()
                s._staging.close()
            except PGWError as exc:
                log.warning("mask box: staging %s not recovered: %s", d, exc.message)

    def _write_box_json(self) -> None:
        """``<state>/box.json``: what ``pgw maskbox pairing-code`` needs (address, certificate SHA-256; public)."""
        from pgw.maskstore.counters import atomic_write

        atomic_write(self.state / "box.json", json.dumps({
            "box_id": self.box_id, "advertise": self.advertise, "cert_sha256": self.cert_sha256,
            "signing_key_id": self.signing_key.key_id,
            "signing_public_key": base64.b64encode(self.signing_key.public_bytes()).decode()}, indent=1).encode(),
            mode=0o644)

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1]) if self._httpd is not None else int(self.cfg.port)

    def stop(self) -> None:
        self.stop_event.set()
        self.wake.set()
        if self.pool is not None:
            self.pool.stop()
        if self.provider is not None:
            self.provider.stop()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        for t in self._threads:
            t.join(timeout=60)
        self.write_status()
