"""The mask box's production workers: N spawned processes that make the segments the box hands them.

Why processes: the encrypted factory's client work (encrypting ``r``, decrypting and self-checking the provider's
products, the fused digit split) is CPU-bound Python + native code that does not scale with torch threads in one
process; one single-threaded process per core does (``benchmarks/fused2_he_split_bench.py``; measurements in
``docs/sdk/mask-box.md``).

Division of labour
    The box process (:class:`pgw.maskbox.server.MaskBox`) keeps everything that decides *what* is made: the
    registry, the lanes (each built and validated once in the box process, which provisions the model and creates
    the caches: pack, fused tables, pks-v3 hint), the per-(laptop, lane) stock and the lowest-stock-first choice. It
    hands one job at a time to an idle worker: "``slots`` slots of lane L for laptop X" with the lane's
    :class:`pgw.factory.config.FactorySettings` (public paths and the provider session's token / certificate files),
    the laptop's store id and recipient public key. The worker builds the lane's generator from those settings on
    first use (the caches are complete by then: no second download or hint build) and writes ONE segment into the
    laptop's outbox through its own :class:`pgw.factory.sinks.ExportSink`.

Single use
    Every segment's seed is a fresh 32-byte ``os.urandom`` value drawn in the worker that writes it and its id a
    fresh ``uuid4`` (:meth:`pgw.factory.generator.MaskGenerator.generate_into_store`); neither is derived from
    anything shared, so no two workers (and no two laptops) can get the same seed or segment id. Seeds never leave
    the worker except sealed: the segment's DEK is HPKE-sealed to exactly the job's laptop (its recipient key, bound
    to its store id) and the segment signed with the box's key, as before. Each worker has its own staging store
    (``<laptop>/export/.staging-w<k>``) and only publishes into the shared outbox by atomic rename, signature first;
    a worker's crash recovery touches only its own staging directory.

Failure handling
    A worker that dies is restarted with back-off; its job is reported failed (the partial segment was never
    committed; the worker's next start removes it). A failed segment pauses its lane briefly; other lanes go on.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["STAGING_PREFIX", "WorkerPool", "remote_bytes", "worker_main"]

log = logging.getLogger(__name__)

#: A worker's staging store under a laptop's export directory: ``<laptop>/export/.staging-w<k>``.
STAGING_PREFIX = ".staging-w"
_MAX_SINKS = 64
_BACKOFF_S = (2.0, 300.0)


def remote_bytes(gen: Any) -> tuple[int, int]:
    """``(bytes up, bytes down)`` of an encrypted generator's provider traffic (0, 0 for a plain one)."""
    for path in (("remote", "remote"), ("he", "backend", "remote")):
        o = gen
        for a in path:
            o = getattr(o, a, None)
        if o is not None and hasattr(o, "bytes_up"):
            return int(getattr(o, "bytes_up", 0)), int(getattr(o, "bytes_down", 0))
    return 0, 0


def _limit_threads(threads: int) -> None:
    """Cap every thread pool of this process (torch, BLAS, OpenMP, the native pks / hint kernels) at ``threads``."""
    n = str(max(1, int(threads)))
    os.environ["PGW_CPUS"] = n  # pgw.core.cpus.available_cpus: the native kernels and pgw's own pools
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = n
    from pgw.core.cpus import available_cpus

    available_cpus.cache_clear()
    import torch

    torch.set_num_threads(int(n))


class _Worker:
    """State inside one worker process: generators per lane build, export sinks per laptop."""

    def __init__(self, k: int, signing_key_file: str):
        from pgw.maskstore.partner import PartnerSigningKey

        self.k = k
        self.signing_key = PartnerSigningKey(signing_key_file)
        self.gens: dict[str, tuple[int, Any]] = {}
        self.sinks: OrderedDict[tuple[str, str, str], Any] = OrderedDict()

    def gen(self, job: dict[str, Any]) -> tuple[Any, float]:
        """The lane's generator for build ``job['build']`` (built here on first use: the box built the caches)."""
        key, build = str(job["lane"]), int(job["build"])
        have = self.gens.get(key)
        if have is not None and have[0] == build:
            return have[1], 0.0
        if have is not None:
            self.gens.pop(key, None)
            with contextlib.suppress(Exception):
                have[1].close()
        from pgw.core.errors import ConfigError
        from pgw.factory.config import FactorySettings
        from pgw.factory.runtime import build_generators, open_packs

        t0 = time.perf_counter()
        s = FactorySettings.model_validate_json(str(job["settings"]))
        gens = build_generators(s, open_packs(s))
        if len(gens) != 1:  # pragma: no cover - one pack, one ring
            raise ConfigError("expected one generator per lane")
        g = next(iter(gens.values()))
        if str(g.fingerprint) != str(job["fingerprint"]):
            raise ConfigError(f"worker w{self.k} derives fingerprint {str(g.fingerprint)[:12]} for lane {key}, not "
                              f"{str(job['fingerprint'])[:12]}: refusing to make masks")
        self.gens[key] = (build, g)
        dt = time.perf_counter() - t0
        log.info("mask box worker w%d: lane %s ready in %.1fs", self.k, key, dt)
        return g, dt

    def sink(self, job: dict[str, Any]) -> Any:
        """The laptop's export sink with this worker's own staging store (sealed to the laptop, signed, bound to its
        store id), recovered on first use."""
        import base64

        from pgw.factory.sinks import ExportSink

        key = (str(job["laptop"]), str(job["store_id"]), str(job["recipient"]))
        s = self.sinks.get(key)
        if s is not None:
            self.sinks.move_to_end(key)
            return s
        export = Path(job["export_dir"])
        s = ExportSink(export, base64.b64decode(key[2]), signing_key=self.signing_key, destination_store_id=key[1],
                       staging_dir=export / f"{STAGING_PREFIX}{self.k}")
        s.recover()
        self.sinks[key] = s
        while len(self.sinks) > _MAX_SINKS:
            _k, old = self.sinks.popitem(last=False)
            with contextlib.suppress(Exception):
                old._staging.close()
        return s

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        gen, build_s = self.gen(job)
        sink = self.sink(job)
        up0, down0 = remote_bytes(gen)
        t0 = time.perf_counter()
        seg = gen.generate_into_store(sink, int(job["slots"]), chunk_slots=job.get("chunk_slots"),
                                      factory_id=str(job["factory_id"]))
        up1, down1 = remote_bytes(gen)
        return {"t": "done", "id": job["id"], "k": self.k, "segment": str(seg), "slots": int(job["slots"]),
                "seconds": time.perf_counter() - t0, "build_s": build_s, "bytes_up": up1 - up0,
                "bytes_down": down1 - down0}


def worker_main(k: int, jobs: Any, results: Any, threads: int, signing_key_file: str, parent: int,
                log_level: int = logging.INFO) -> None:
    """Entry point of worker ``k`` (spawned): take jobs from ``jobs`` until ``None``, answer on ``results``."""
    _limit_threads(threads)
    from pgw.core.proc_tuning import exit_with_parent

    exit_with_parent(parent)  # a worker ends with its box, however the box ends
    with contextlib.suppress(Exception):
        from pgw.core.log import configure_logging

        configure_logging(log_level)
    w = _Worker(k, signing_key_file)
    results.put({"t": "ready", "k": k, "pid": os.getpid()})
    while True:
        job = jobs.get()
        if job is None:
            return
        t0 = time.perf_counter()
        try:
            results.put(w.run(job))
        except Exception as exc:
            msg = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
            log.error("mask box worker w%d: job %s failed: %s", k, job.get("id"), msg)
            results.put({"t": "error", "id": job["id"], "k": k, "message": str(msg)[:2000],
                         "seconds": time.perf_counter() - t0})


class WorkerPool:
    """``n`` worker processes (spawned: fresh interpreters, no inherited locks, clients or CUDA context), one job each
    at a time; results go to ``on_result`` from one reader thread. Dead workers are restarted with back-off and
    their job reported as failed (``{"t": "error", ...}``).

    Args:
        n: Worker processes.
        threads: CPU threads per worker (torch, BLAS, native kernels).
        signing_key_file: The box's Ed25519 signing key (each worker signs the segments it writes).
        on_result: Called with every ``done`` / ``error`` / ``ready`` message (from the reader thread).
        target: The worker entry point (tests).
    """

    def __init__(self, n: int, *, threads: int, signing_key_file: Path, on_result: Callable[[dict[str, Any]], None],
                 target: Callable[..., None] | None = None):
        if n < 1:
            raise ValueError("a worker pool needs at least one worker")
        self.n, self.threads = int(n), max(1, int(threads))
        self.signing_key_file = str(signing_key_file)
        self.on_result = on_result
        self._target = target or worker_main
        self._ctx = mp.get_context("spawn")
        self.results: Any = self._ctx.Queue()
        self._procs: list[Any] = [None] * self.n
        self._jobs: list[Any] = [None] * self.n
        self.busy: list[Any] = [None] * self.n  # the job id each worker holds
        self.ready = [False] * self.n
        self.restarts = [0] * self.n
        self._next_start = [0.0] * self.n
        self._mu = threading.Lock()
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None

    def _spawn(self, k: int) -> None:
        q = self._ctx.Queue()  # a fresh queue: a job left in a dead worker's queue is never run twice
        p = self._ctx.Process(target=self._target, name=f"pgw-maskbox-w{k}", daemon=True,
                              args=(k, q, self.results, self.threads, self.signing_key_file, os.getpid(),
                                    logging.getLogger().getEffectiveLevel()))
        p.start()
        self._procs[k], self._jobs[k], self.ready[k] = p, q, False
        log.info("mask box: worker w%d started (pid %s, %d thread(s))", k, p.pid, self.threads)

    def start(self) -> WorkerPool:
        for k in range(self.n):
            self._spawn(k)
        self._reader = threading.Thread(target=self._read, name="pgw-maskbox-workers", daemon=True)
        self._reader.start()
        return self

    def idle(self) -> list[int]:
        """Live workers without a job."""
        with self._mu:
            return [k for k in range(self.n) if self.busy[k] is None and self._procs[k] is not None
                    and self._procs[k].is_alive()]

    def submit(self, k: int, job: dict[str, Any]) -> None:
        with self._mu:
            if self.busy[k] is not None:
                raise RuntimeError(f"worker w{k} is busy")
            self.busy[k] = job["id"]
            self._jobs[k].put(job)

    def _finish(self, msg: dict[str, Any]) -> None:
        k = int(msg.get("k", -1))
        with self._mu:
            if msg.get("t") == "ready" and 0 <= k < self.n:
                self.ready[k] = True
            elif 0 <= k < self.n and self.busy[k] == msg.get("id"):
                self.busy[k] = None

    def _read(self) -> None:
        while not self._stop.is_set():
            try:
                msg = self.results.get(timeout=1.0)
            except queue.Empty:
                msg = None
            except (EOFError, OSError):  # pragma: no cover - the queue was closed at stop
                return
            if msg is not None:
                self._finish(msg)
                try:
                    self.on_result(msg)
                except Exception:  # pragma: no cover - never let the reader die
                    log.exception("mask box: worker result handler failed")
            self.supervise()

    def supervise(self) -> list[int]:
        """Restart dead workers whose back-off expired (their job is reported failed first)."""
        out = []
        now = time.monotonic()
        for k in range(self.n):
            p = self._procs[k]
            if self._stop.is_set() or p is None or p.is_alive():
                continue
            with self._mu:
                lost, self.busy[k] = self.busy[k], None
            if lost is not None:
                msg = {"t": "error", "id": lost, "k": k, "seconds": 0.0,
                       "message": f"worker w{k} exited (code {p.exitcode}) during the segment"}
                with contextlib.suppress(Exception):
                    self.on_result(msg)
            if self._next_start[k] == 0.0:
                self.restarts[k] += 1
                delay = min(_BACKOFF_S[1], _BACKOFF_S[0] * 2 ** (self.restarts[k] - 1))
                self._next_start[k] = now + delay
                log.error("mask box: worker w%d exited with code %s; restarting in %.0fs", k, p.exitcode, delay)
            if now >= self._next_start[k]:
                self._next_start[k] = 0.0
                self._spawn(k)
                out.append(k)
        return out

    def stop(self, timeout_s: float = 30.0) -> None:
        """Ask every worker to finish its segment and exit; terminate the ones that do not within ``timeout_s``."""
        self._stop.set()
        for k, q in enumerate(self._jobs):
            if q is not None and self._procs[k] is not None and self._procs[k].is_alive():
                with contextlib.suppress(Exception):
                    q.put(None)
        deadline = time.monotonic() + timeout_s
        for p in self._procs:
            if p is None:
                continue
            p.join(max(0.0, deadline - time.monotonic()))
            if p.is_alive():
                p.terminate()  # its partial segment is never committed; its next start removes the file
                p.join(5)
        if self._reader is not None:
            self._reader.join(timeout=5)

    def status(self) -> dict[str, Any]:
        """Worker pids, liveness, busy state and restarts (no secrets)."""
        with self._mu:
            return {"workers": self.n, "threads_per_worker": self.threads,
                    "busy": sum(b is not None for b in self.busy),
                    "processes": [{"worker": f"w{k}", "pid": getattr(p, "pid", None),
                                   "alive": bool(p is not None and p.is_alive()), "ready": self.ready[k],
                                   "busy": self.busy[k] is not None, "restarts": self.restarts[k]}
                                  for k, p in enumerate(self._procs)]}
