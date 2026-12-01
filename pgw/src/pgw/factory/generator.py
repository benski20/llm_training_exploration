"""Core mask generation: for each linear, ``r`` from the segment seed and ``W r mod 2^K``.

Derivation (normative, SPEC.md 7.3) for a segment with seed ``s``::

    r[slot, :] = SeedExpander(s).ring_uniform_rows(n, K, slot, 1, "r", linear_key)
    u          = SeedExpander(s).ring_uniform((checks, m), K, "u", linear_key)

The generator stores ``W8 r`` (per slot) and ``u W8`` (per segment); ``r`` and ``u`` are never
stored - the gateway regenerates them from the seed.

Work is linear-major (the segment file layout is linear-major, SPEC 7.2): one weight is on the
device at a time, which is what makes weight streaming for 70B-class models possible. With
``pipeline=True`` three stages overlap: ChaCha20 expansion of the next ``r`` chunk (thread), the
ring GEMMs (caller thread; torch releases the GIL) and encryption/writing (writer thread).

On the CPU path ``r`` comes from the native ChaCha20 (``pgw_fast.mask_rows_with_key``: GIL released,
multithreaded, bit-identical to :class:`SeedExpander`), with the Python expander as the fallback when the
extension is absent (``PGW_NATIVE=0``). On CUDA ``W r`` is copied back into pinned host memory on a
separate copy stream while the next chunk's GEMMs run; a chunk is handed on only after its copy event
completed. Chunks default to 1024 slots on CUDA when the working set fits (:meth:`MaskGenerator.chunk_slots_for`).

On CUDA the ChaCha20 expansion and the digit split run on the GPU instead
(:mod:`pgw.factory.gpu_prng`, ``PGW_FACTORY_GPU_PRNG``): the stream key is derived on the CPU by the
same HKDF code, the keystream is computed straight into the int8 digit planes of the GEMM operand, and
``r`` never crosses the host bus. The kernel is self-tested against the CPU expander before first use
and the output self-check re-derives its sampled rows on the CPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import queue
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from pgw.core import native
from pgw.core.errors import ConfigError, IntegrityError, PGWError, ShapeError
from pgw.core.fingerprint import short_fingerprint
from pgw.core.prng import MAX_STREAM_BYTES, SEED_BYTES, SeedExpander, max_stream_rows, new_seed
from pgw.core.proc_tuning import os_thread_name
from pgw.core.ring import RingParams
from pgw.core.settings import ring_from_setting
from pgw.core.types import LinearId, LinearSpec
from pgw.factory import gpu_prng as _gp
from pgw.factory.governor import Throttle
from pgw.factory.kernels import (
    RingKernel,
    check_path,
    exact_vecmat,
    exact_vecmat_ok,
    prime_vecmat,
    resolve_backend,
    resolve_device,
    ring_vecmat,
)
from pgw.factory.streaming import WeightStreamer, auto_resident_bytes
from pgw.maskstore.format import DEFAULT_CHUNK_BYTES, auto_chunk_slots

__all__ = ["GeneratedLinear", "GenerationStats", "MaskGenerator", "format_stats", "slot_bytes"]

log = logging.getLogger(__name__)

#: Default rows per chunk verified by the output self-check (see :class:`MaskGenerator`).
DEFAULT_SELF_CHECK_ROWS = 8
#: GEMM batch (slots per chunk) when none is given: CPU / encrypted backends, and the CUDA target when its
#: working set fits the chunk budget (:meth:`MaskGenerator.chunk_slots_for`).
DEFAULT_CHUNK_SLOTS = 256
CUDA_CHUNK_SLOTS = 1024
#: ``pgw_fast.mask_rows_with_key`` is importable (checked once; ``PGW_NATIVE=0`` disables it).
_NATIVE_RNG = native.native_available("mask_rows_with_key")
#: ``pgw_fast.he_check_rows`` (threaded row check) is importable: used by large output self-checks.
_NATIVE_CHECK = native.native_available("he_check_rows")


@dataclass
class GeneratedLinear:
    """Output for one linear and one slot chunk.

    Attributes:
        id: Linear id.
        slot_start: First slot of this chunk.
        wr: ``(rows, m)`` int64 ring elements ``W8 r`` (for ``K <= 32`` from a backend with ``compact_output``:
            int32 holding the low 32 bits, the compact form every segment writer accepts).
        uw: ``(checks, n)`` int64 ``u^T W8`` (only on the first chunk of each linear, else ``None``).
    """

    id: LinearId
    slot_start: int
    wr: torch.Tensor
    uw: torch.Tensor | None


@dataclass
class GenerationStats:
    """Timing breakdown of one :meth:`MaskGenerator.generate` run."""

    slots: int = 0
    linears: int = 0
    seconds: float = 0.0
    rng_seconds: float = 0.0
    gemm_seconds: float = 0.0
    check_seconds: float = 0.0
    write_seconds: float = 0.0
    throttle_seconds: float = 0.0
    wr_bytes: int = 0
    self_checked_rows: int = 0
    backend: str = ""
    device: str = ""
    segment_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def slots_per_second(self) -> float:
        """Slots (token positions, all linears) per wall-clock second."""
        return self.slots / self.seconds if self.seconds > 0 else 0.0


def format_stats(stats: GenerationStats) -> str:
    """One-line per-stage summary of a run (the segment log line).

    Stages: ``rng`` (r expansion: CPU worker thread, or GPU PRNG launches), ``gemm`` (ring GEMMs incl. the
    copy back; for encrypted generation the provider round trips), ``check`` (Freivalds precomputation and
    output self-check), ``write`` (encryption and I/O in the writer thread) and ``throttle`` (sleeps). The
    rng and write stages overlap the GEMMs when pipelined. Encrypted generation adds the
    :class:`pgw.hemask.HEMaskBackend` counters of this run (``he``: encrypt, provider, decrypt seconds).
    With ``he_pipeline_depth`` the HE stages overlap: ``gemm`` is then the time the factory waited for
    finished jobs, the stage seconds add up to more than ``wall`` (the time any job was outstanding) and
    ``provider`` sums the request times of all request threads.
    """
    x = stats.extra
    rng_src = "gpu" if x.get("gpu_prng") else ("native" if x.get("native_rng") else "python")
    s = (f"{stats.slots} slots in {stats.seconds:.2f}s ({stats.slots_per_second:.1f} slots/s = "
         f"{3600 * stats.slots_per_second:,.0f}/h; rng {stats.rng_seconds:.2f}s [{rng_src}], "
         f"gemm {stats.gemm_seconds:.2f}s, check {stats.check_seconds:.2f}s, write {stats.write_seconds:.2f}s, "
         f"throttle {stats.throttle_seconds:.2f}s; chunk {x.get('chunk_slots', '?')})")
    he = x.get("he")
    if isinstance(he, dict) and he:
        s += (f"; he: {int(he.get('groups', 0))} groups, encrypt {he.get('encrypt_s', 0.0):.2f}s, "
              f"provider {he.get('remote_s', 0.0):.2f}s, decrypt {he.get('decrypt_s', 0.0):.2f}s, "
              f"wall {he.get('wall_s', 0.0):.2f}s")
        if he.get("yield_s"):
            s += f", yielded to decode {he['yield_s']:.2f}s"
        if x.get("he_pipeline_depth"):
            s += f", overlapped (depth {x['he_pipeline_depth']}, {int(he.get('jobs', 0))} jobs)"
        if x.get("he_engine"):
            s += f", on {x['he_engine']}"
    return s


def slot_bytes(specs: list[LinearSpec], ring: RingParams) -> int:
    """Stored ``W r`` bytes per slot: ``sum(m) * K/8``."""
    return sum(s.out_features for s in specs) * ring.bytes_per_element


def _wipe(t: torch.Tensor) -> None:
    """Zero ``t`` in place. CPU tensors are zeroed on the calling thread (numpy), not through torch's intra-op
    thread pool: after a parallel torch operation that pool's workers keep spinning for a while, and the native
    kernels' own threads, which start right after, then find their cores busy (measured on 4 vCPUs at 32B shapes:
    a ``zero_`` or ``index_select`` just before a product made that product 15-40% slower)."""
    if t.device.type == "cpu" and t.layout == torch.strided and not t.requires_grad:
        if t.is_contiguous():
            if t.numel():
                ctypes.memset(t.data_ptr(), 0, t.numel() * t.element_size())  # releases the GIL
        else:
            t.numpy().fill(0)
    else:
        t.zero_()


def _take_rows(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``t.index_select(0, idx)`` (a copy of the rows ``idx``); on the calling thread for CPU tensors (see
    :func:`_wipe`)."""
    if t.device.type == "cpu" and t.layout == torch.strided and not t.requires_grad:
        return torch.from_numpy(t.numpy()[idx.numpy()])
    return t.index_select(0, idx)


def _u64(t: torch.Tensor) -> np.ndarray:
    """Canonical int64 ring elements as a uint64 array (values in ``[0, 2^K)`` are unchanged)."""
    return t.detach().cpu().numpy().astype(np.uint64)


def check_flags(r: np.ndarray, wr: np.ndarray, cu: np.ndarray, cw: np.ndarray, mask: int) -> np.ndarray:
    """Rows ``t`` (bool ``(rows,)``) with ``(wr[t] @ cu) & mask != (r[t] @ cw) & mask``: the factory's
    Freivalds self-check of :meth:`MaskGenerator._self_check`.

    For ``mask < 2^32`` and at most 16 vectors natively on 32-bit lanes with 16-row blocks
    (``pgw_pks.check_rows32``; every product and sum mod 2^32, which ``2^K`` divides), else
    :func:`pgw.hemask.backend.verify_rows` (uint64 arithmetic mod 2^64). Both give the same flags
    (``tests/factory/test_vecmat_native.py``). ``cu`` / ``cw`` may be uint32 (K <= 32) or uint64."""
    from pgw.factory.kernels import _native_vecmat, _vecmat_threads

    nat = _native_vecmat()
    c = int(cu.shape[1]) if cu.ndim == 2 else 0
    compact = wr.dtype in (np.int32, np.uint32)  # the low 32 bits (K <= 32): PKSMaskBackend's compact form
    if (nat is not None and hasattr(nat, "check_rows32") and mask <= 0xFFFFFFFF and 1 <= c <= 16
            and cu.dtype == np.uint32 and cw.dtype == np.uint32):
        w_in = np.ascontiguousarray(wr).view(np.uint32) if compact else np.ascontiguousarray(wr, dtype=np.int64)
        out: np.ndarray = nat.check_rows32(np.ascontiguousarray(r, dtype=np.int64), w_in,
                                           np.ascontiguousarray(cu), np.ascontiguousarray(cw), int(mask),
                                           _vecmat_threads())
        return out.astype(bool)
    from pgw.hemask.backend import verify_rows

    if compact:
        if mask > 0xFFFFFFFF:
            raise ShapeError("32-bit W r rows need a ring with K <= 32")
        w64 = np.ascontiguousarray(wr).view(np.uint32).astype(np.int64)
        try:
            return check_flags(r, w64, cu, cw, mask)
        finally:
            w64.fill(0)
    if cu.dtype == np.uint64 and cw.dtype == np.uint64:
        return verify_rows(r, wr, cu, cw, mask)
    cu64, cw64 = cu.astype(np.uint64), cw.astype(np.uint64)
    try:
        return verify_rows(r, wr, cu64, cw64, mask)
    finally:
        cu64.fill(0)
        cw64.fill(0)


class _FusedChecks:
    """The check vectors of one linear as rows of one product with the weight, and what turns the sums back into
    the segment's ``u W8`` and the self-check's ``(cu, cw)``. The product is either
    :meth:`pgw.factory.kernels.RingKernel.matmul_checks` (in the ``W8 r`` pass, from the weight block in cache: the
    default with the native AMX kernel; ``PGW_FACTORY_FUSED_CHECKS=0`` switches it off) or
    :func:`pgw.factory.kernels.exact_vecmat` (one pass of their own over the weight: other CPU backends on AMX
    hosts).

    Exactly the vectors and values of the separate path (:func:`pgw.factory.kernels.ring_vecmat`,
    :func:`pgw.factory.kernels.prime_vecmat`, :meth:`MaskGenerator._private_check`), in this order:

    * ring check format: the ``checks`` vectors ``u`` (stream ``"u"``), one row each, read modulo ``2^32``;
      ``u W8 = sums mod 2^K``. They also serve the self-check, as before.
    * prime-field format: the ``checks`` vectors (stream ``"u-p31"``, in ``[0, p)``) as two rows each, the low 16
      bits and the high 15, whose sums are exact integers; ``u W8 = (lo + 2^16 hi) mod p``. Then the two private
      self-check vectors ``v`` (fresh seed, never stored), one row each; ``v W8 = sums mod 2^K``.

    :meth:`make` returns ``None`` when the rows do not fit one call (the caller then takes the separate path).
    """

    def __init__(self, gen: MaskGenerator, limbs: np.ndarray, checks: int, prime: bool, u: torch.Tensor | None,
                 v: torch.Tensor | None):
        self.gen = gen
        self.limbs = limbs
        self.checks = checks
        self.prime = prime
        self.u = u  # ring format with a self-check: the vectors, for cu
        self.v = v  # private self-check vectors

    @classmethod
    def make(cls, gen: MaskGenerator, spec: LinearSpec, seed: bytes, checks: int,
             exp: SeedExpander) -> _FusedChecks | None:
        k = gen.ring.k
        prime = bool(checks) and gen.check_field is not None
        private = bool(gen.self_check_rows) and (prime or not checks)
        n_priv = gen._private_vectors(spec) if private else 0
        rows = (2 * checks if prime else checks) + n_priv
        if rows == 0 or rows > RingKernel.MAX_CHECK_ROWS or k > 32 or gen.weight_free:
            return None
        limbs = np.zeros((rows, spec.out_features), dtype=np.int32)
        u: torch.Tensor | None = None
        v: torch.Tensor | None = None
        if prime:
            from pgw.core.freivalds import prime_check_vectors

            up = prime_check_vectors(seed, checks, spec.out_features, spec.id.key)
            un = up.numpy()
            limbs[0:2 * checks:2] = un & 0xFFFF
            limbs[1:2 * checks:2] = un >> 16
            _wipe(up)
        elif checks:
            u = exp.ring_uniform((checks, spec.out_features), k, "u", spec.id.key)
            limbs[:checks] = u.numpy().astype(np.uint32).view(np.int32)
            if not gen.self_check_rows:
                _wipe(u)
                u = None
        if n_priv:
            v = SeedExpander(new_seed()).ring_uniform((n_priv, spec.out_features), k, "v")
            limbs[rows - n_priv:] = v.numpy().astype(np.uint32).view(np.int32)
        return cls(gen, limbs, checks, prime, u, v)

    def finish(self, sums: np.ndarray) -> tuple[torch.Tensor, np.ndarray | None, np.ndarray | None]:
        """``(uw, cu, cw)`` from the kernel's sums (which are zeroed)."""
        gen, checks = self.gen, self.checks
        mask = gen.ring.mask
        cu: np.ndarray | None = None
        cw: np.ndarray | None = None
        try:
            if self.prime:
                from pgw.core.freivalds import P31

                lo, hi = sums[0:2 * checks:2], sums[1:2 * checks:2]  # exact: |.| < 2^16 * 2^7 * m
                uw = torch.from_numpy(np.mod(np.mod(lo, P31) + np.mod(hi, P31) * (1 << 16), P31).astype(np.int64))
                n_first = 2 * checks
            else:
                uw = torch.from_numpy((sums[:checks] & mask).astype(np.int64))
                n_first = checks
                if self.u is not None:  # the segment's own vectors check the output, as on the separate path
                    cu, cw = _u64(self.u.t()), _u64(uw.t())
            if self.v is not None:
                dt = np.uint32 if gen.ring.k <= 32 else np.uint64
                cu = np.ascontiguousarray(self.v.t().numpy().astype(dt))
                cw = np.ascontiguousarray((sums[n_first:] & mask).T.astype(dt))
            return uw, cu, cw
        finally:
            sums.fill(0)

    def wipe(self) -> None:
        self.limbs.fill(0)
        for t in (self.u, self.v):
            if t is not None:
                _wipe(t)
        self.u = self.v = None


class _RemoteKernel:
    """Adapter giving :class:`pgw.hemask.HEMaskBackend` the ``RingKernel.matmul`` interface."""

    def __init__(self, backend: Any, linear: str):
        self.backend = backend
        self.linear = linear

    def matmul(self, r: torch.Tensor, ring: RingParams) -> torch.Tensor:
        if ring.k <= 32 and getattr(self.backend, "compact_output", False):
            # the low 32 bits as int32 (no int64 copy of W r): every consumer of the generator's chunks (the
            # self-check, the segment writers) takes this form for K <= 32 and writes the same bytes
            compact: torch.Tensor = self.backend.matmul(self.linear, r, compact=True)
            return compact
        out: torch.Tensor = self.backend.matmul(self.linear, r)
        return out


class _Stop:
    """Writer-queue sentinel."""


class _ShapeStreamer:
    """The weight streamer of a weight-free factory (``check_source``): yields every linear's id with a shape-only
    placeholder (a ``meta`` tensor, no memory). The encrypted backend never reads ``W8``; the check material that
    needs it comes pre-drawn from the stock (:mod:`pgw.factory.checkstock`)."""

    def __init__(self, specs: list[LinearSpec], device: torch.device):
        self.specs = list(specs)
        self.device = device
        self.streaming = False

    def iter_device_weights(self) -> Iterator[tuple[LinearId, torch.Tensor]]:
        for s in self.specs:
            yield s.id, torch.empty((s.out_features, s.in_features), dtype=torch.int8, device="meta")

    def close(self) -> None:
        pass


class _CpuRing:
    """``r`` rows of one segment on the CPU: ``SeedExpander(seed).ring_uniform_rows(n, K, slot, rows, "r", linear)``.

    The stream key of each linear is derived once (HKDF, unchanged) and held as a zeroable ``bytearray``;
    rows come from the native ChaCha20 (releases the GIL, uses all cores) or, without the extension, from
    the Python expander. Both are bit-identical (``tests/native``, ``tests/factory/test_generator_speed.py``).
    Used from one thread at a time (the rng worker), linears in order: a key is wiped when the next
    linear's first rows are requested and in :meth:`wipe`.
    """

    def __init__(self, exp: SeedExpander, use_native: bool):
        self._exp = exp
        self.native = bool(use_native)
        self._keys: dict[str, bytearray] = {}

    def rows(self, linear: str, cols: int, k: int, row_start: int, row_count: int,
             out: torch.Tensor | None = None) -> torch.Tensor:
        """The rows as a fresh int64 tensor, or written into ``out`` (a ``(row_count, cols)`` int64 CPU tensor whose
        contents are overwritten; native only, else ignored): the same values either way."""
        key = self._keys.get(linear)
        if key is None:
            self.wipe()  # earlier linears are finished (tasks run in order)
            key = self._keys[linear] = bytearray(self._exp.stream_key("r", linear))
        if self.native:
            if out is not None and hasattr(native.fast, "mask_rows_into"):
                native.fast.mask_rows_into(key, out.numpy(), k, row_start)
                return out
            return torch.from_numpy(native.fast.mask_rows_with_key(key, cols, k, row_start, row_count))
        if 8 * cols * (row_start + row_count) > MAX_STREAM_BYTES:  # native fill_ring checks the end too
            raise ConfigError("mask rows beyond the 2^32-block ChaCha20 counter range")
        return SeedExpander.ring_uniform_rows_with_key(key, cols, k, row_start, row_count)

    def wipe(self) -> None:
        for key in self._keys.values():
            key[:] = bytes(len(key))
        self._keys.clear()


class _RBuffers:
    """Zeroed CPU ``r`` buffers of one :meth:`MaskGenerator.generate` call, reused by later chunks of the same shape.

    A chunk's ``r`` is zeroed when it is finished (as before); with this pool the zeroed buffer is then filled again by
    a later chunk of the same shape instead of being freed and a fresh one allocated (a fresh buffer costs page faults
    and the kernel's zeroing of every page: about as much CPU as the ChaCha20 keystream that fills it). At most one
    buffer per shape and ``max_bytes`` in all are kept; they are dropped (already zero) when the call ends. Same
    values in ``r`` either way (the fill overwrites every element)."""

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._free: dict[tuple[int, int], torch.Tensor] = {}
        self._lock = threading.Lock()
        self.reused = 0

    def take(self, rows: int, cols: int) -> torch.Tensor | None:
        with self._lock:
            t = self._free.pop((rows, cols), None)
            if t is not None:
                self.reused += 1
            return t

    def give(self, t: torch.Tensor) -> None:
        """Keep a zeroed buffer for reuse (dropped when the pool is full or holds one of that shape already)."""
        if t.device.type != "cpu" or t.dtype != torch.int64 or t.dim() != 2 or not t.is_contiguous():
            return
        key = (int(t.shape[0]), int(t.shape[1]))
        with self._lock:
            held = sum(b.numel() * 8 for b in self._free.values())
            if key not in self._free and held + t.numel() * 8 <= self.max_bytes:
                self._free[key] = t

    def clear(self) -> None:
        with self._lock:
            self._free.clear()


#: Reuse the factory's zeroed ``r`` buffers across chunks (``PGW_FACTORY_R_REUSE=0``: a fresh buffer per chunk).
_R_REUSE = os.environ.get("PGW_FACTORY_R_REUSE", "1").strip().lower() not in ("0", "false", "no", "off")


class _OutBuffers:
    """Zeroed ``W r`` buffers of a generator, reused by later chunks and later segments.

    The native kernel's result used to be a fresh allocation per linear and chunk: 4.8 GB of page faults (and of
    kernel page zeroing, and as much unmapping) per 128-slot segment at 32B shapes, all inside the product's
    threads. A chunk's ``W r`` is zeroed once the writer has it (the erasure policy, unchanged); with this pool the
    zeroed buffer then takes a later product of the same shape (:meth:`pgw.factory.kernels.RingKernel.matmul` with
    ``out``: every element is overwritten) instead of being freed, so in the steady state no large allocation
    happens. At most :attr:`PER_SHAPE` buffers per shape (the chunks that can be between the kernel and the writer
    at once) and ``max_bytes`` in all are kept; a buffer beyond that is dropped as before. Same values in ``W r``
    either way. Thread-safe (the writer thread gives, the generating thread takes)."""

    PER_SHAPE = 4

    def __init__(self, max_bytes: int):
        self.max_bytes = int(max_bytes)
        self._free: dict[tuple[int, int], list[torch.Tensor]] = {}
        self._bytes = 0
        self._lock = threading.Lock()
        self.reused = 0
        self.fresh = 0

    def take(self, rows: int, cols: int) -> torch.Tensor | None:
        """A zeroed int64 ``(rows, cols)`` buffer, or ``None`` (the kernel then allocates its result)."""
        with self._lock:
            held = self._free.get((rows, cols))
            if not held:
                self.fresh += 1
                return None
            t = held.pop()
            self._bytes -= t.numel() * 8
            self.reused += 1
            return t

    def give(self, t: torch.Tensor) -> bool:
        """Keep a zeroed buffer for reuse; ``False`` if it is not kept (wrong kind, or the pool is full)."""
        if t.device.type != "cpu" or t.dtype != torch.int64 or t.dim() != 2 or not t.is_contiguous() \
                or t.numel() == 0:
            return False
        key = (int(t.shape[0]), int(t.shape[1]))
        nbytes = t.numel() * 8
        with self._lock:
            held = self._free.setdefault(key, [])
            if len(held) >= self.PER_SHAPE or self._bytes + nbytes > self.max_bytes:
                return False
            held.append(t)
            self._bytes += nbytes
            return True

    @property
    def held_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._bytes = 0


def _out_pool_bytes() -> int:
    """Bytes of zeroed ``W r`` buffers a generator keeps for reuse: ``PGW_FACTORY_OUT_POOL_MB`` (default 1024;
    ``0``: no reuse, a fresh result per product as before)."""
    raw = os.environ.get("PGW_FACTORY_OUT_POOL_MB", "").strip()
    try:
        mb = int(raw) if raw else 1024
    except ValueError as exc:
        raise ConfigError(f"PGW_FACTORY_OUT_POOL_MB must be an integer, got {raw!r}") from exc
    return max(0, mb) << 20


class _HostCopy:
    """Device ``W r`` -> pinned host memory on a side stream (CUDA), overlapping the next chunk's GEMMs.

    :meth:`start` orders the copy after the work queued so far on the current stream, zeroes the device
    tensor after the copy (on the copy stream) and returns the host tensor plus an event; the host
    tensor must not be read before ``event.synchronize()``. Pinned blocks come from torch's caching
    host allocator, so steady-state chunks reuse them.
    """

    def __init__(self, device: torch.device):  # pragma: no cover - GPU only
        self.stream = torch.cuda.Stream(device)  # type: ignore[no-untyped-call]

    def start(self, wr: torch.Tensor) -> tuple[torch.Tensor, Any]:  # pragma: no cover - GPU only
        if wr.device.type != "cuda":
            return wr, None
        host = torch.empty(tuple(wr.shape), dtype=wr.dtype, pin_memory=True)
        self.stream.wait_stream(torch.cuda.current_stream(wr.device))
        with torch.cuda.stream(self.stream):
            host.copy_(wr, non_blocking=True)
            _wipe(wr)
            ev = torch.cuda.Event()  # type: ignore[no-untyped-call]
            ev.record(self.stream)
        wr.record_stream(self.stream)  # the allocator must not reuse wr before the copy stream is done
        return host, ev


@dataclass
class _Chunk:
    """One chunk between GEMM launch and hand-off (host ``wr`` valid once ``event`` completed)."""

    lid: LinearId
    start: int
    rows: int
    r: torch.Tensor | None
    wr: torch.Tensor | None
    event: Any
    seconds: float
    stream: Any
    #: The linear's ``(spec, uw, cu, cw)``: chunks of earlier linears can still be outstanding.
    ctx: tuple[Any, ...] = ()
    #: Encrypted generation with stage overlap: the :class:`pgw.hemask.backend.HEJob` computing ``wr``.
    job: Any = None
    nbytes: int = 0

    def abandon(self) -> None:
        """Drop a chunk that is never handed on: stop its job (it reads ``r``), then wipe ``r`` and ``wr``."""
        if self.job is not None:
            self.job.cancel()  # waits until no stage reads r any more; wipes the job's output
            self.job = None
        if self.r is not None:
            _wipe(self.r)
            self.r = None
        if self.wr is not None:
            _wipe(self.wr)


class MaskGenerator:
    """Computes masks for segments of a model pack.

    Derivation is normative (see :mod:`pgw.maskstore.format`): ``r`` rows come from
    ``SeedExpander(seed).ring_uniform_rows(n, K, slot, rows, "r", linear_id)`` and the check vectors
    from ``ring_uniform((checks, m), K, "u", linear_id)``. Uses exact int8 ring GEMMs
    (``cuda_int8`` on GPU: ~0.0066 s/token for 8B at K=48 on a T4; ``cpu_int8`` via CPU
    ``torch._int_mm`` when exact, else float64).

    Args:
        pack: Open :class:`pgw.modelpack.ModelPack` (``components=("linears",)`` suffices).
        ring: Ring parameters (or preset name).
        device: Torch device for GEMMs (``"auto"`` picks CUDA when available).
        backend: ``auto``, ``cuda_int8``, ``cpu_int8``, ``cpu_native``, ``cpu_f64`` or ``cpu_f32``.
        streamer: Optional :class:`WeightStreamer`; by default all weights stay resident when they
            fit within ``memory_fraction`` of the device, else they are streamed.
        throttle: Optional :class:`Throttle` (rate limit / duty cycle / stop).
        pipeline: Overlap ``r`` expansion, GEMMs and writing in threads.
        memory_fraction: Device memory fraction for resident weights (CUDA).
        self_check_rows: Rows per chunk whose output is verified before it is written, using the
            Freivalds identity ``u . (W8 r) == (u W8) . r (mod 2^K)`` with the segment's check
            vectors (or two private ones when ``checks=0``). An error with 2-adic valuation ``v``
            escapes one vector with probability ``2^-(K-v)``; errors in the top bits are also
            caught later by the gateway's output range check. A wrong mask would not be caught
            anywhere else: the gateway would silently produce garbage, because the service's
            Freivalds check only covers ``W8 x_hat``. A kernel fault (e.g. a saturating int8 GEMM
            or a GPU bit flip) affects many rows, so a sample suffices. ``0`` disables the
            check, ``-1`` verifies every row (about 5% extra CPU time). A mismatch raises
            :class:`pgw.core.IntegrityError` and the segment is aborted. The rows of ``r`` it uses
            are always the CPU expander's, so with the GPU PRNG a keystream fault fails it too.
        gpu_prng: Expand ``r`` (ChaCha20 + digit split) on the GPU: ``None`` = ``PGW_FACTORY_GPU_PRNG``
            (default ``auto``: on for ``cuda_int8``), ``False`` = CPU ChaCha20, ``True`` = on. Used only
            after :func:`pgw.factory.gpu_prng.self_test` passed on the device (checked on first use; on
            failure an error is logged and the CPU path is used). Never with ``remote``.
        gpu_prng_impl: ``auto`` (the Triton kernel on CUDA). Tests may pass ``triton`` or ``torch`` with
            ``gpu_prng=True`` to run the device path on a ``cpu_int8`` generator (Triton interpreter or
            the torch emulation).
        native_rng: CPU ``r`` expansion with the native ChaCha20 (``pgw_fast``; GIL released, multithreaded):
            ``None`` = when the extension is available, ``False`` = the Python expander. Same output.
    """

    def __init__(
        self,
        pack: Any,
        ring: RingParams | str,
        device: str = "cpu",
        backend: str = "auto",
        streamer: WeightStreamer | None = None,
        *,
        throttle: Throttle | None = None,
        pipeline: bool = True,
        memory_fraction: float = 0.85,
        self_check_rows: int = DEFAULT_SELF_CHECK_ROWS,
        remote: Any = None,
        gpu_prng: bool | str | None = None,
        gpu_prng_impl: str = "auto",
        native_rng: bool | None = None,
        skip_kinds: frozenset[str] | set[str] | tuple[str, ...] = (),
        check_field: str | None = None,
        check_source: Any = None,
        weights: str = "pack",
    ):
        self.pack = pack
        # Encrypted mask generation (pgw.hemask.HEMaskBackend, PKSMaskBackend): W8 r comes from the provider
        # on ciphertexts. Every row is then verified with private check vectors (never the segment's stored
        # u, which the provider could otherwise probe through rejections), enough of them for
        # HE_SELF_CHECK_BITS against errors the provider chooses (_private_vectors).
        self.remote = remote
        if remote is not None:
            self_check_rows = -1
        self.ring = ring_from_setting(ring)
        from pgw.core.freivalds import field_modulus

        #: Freivalds check format of the segments this generator writes (SPEC 5.1): ``None`` = the ring
        #: check over ``Z_{2^K}`` (default), ``"p31"`` = one vector over ``F_p``, ``p = 2^31 - 1``
        #: (opt-in; K32 rings; ``uW`` holds ``u W8 mod p``, an exact integer product).
        self.check_field: str | None = None if field_modulus(check_field) is None else str(check_field)
        if self.check_field is not None and self.ring.k != 32:
            raise ConfigError(f"check_field={check_field!r} needs a K32 ring, got {self.ring.name}")
        if hasattr(pack, "check_ring"):
            pack.check_ring(self.ring)
        all_specs: list[LinearSpec] = list(pack.linear_specs())
        if not all_specs:
            raise ConfigError("model pack has no linear groups")
        #: Linear kinds whose masks this generator does not produce (opt-in; public configuration only).
        self.skip_kinds = frozenset(str(k) for k in skip_kinds)
        known = {s.id.kind.value for s in all_specs}
        if self.skip_kinds - known:
            raise ConfigError(f"skip_kinds {sorted(self.skip_kinds - known)} are not linear kinds of this pack")
        # The masks of every other linear are unchanged: r and u derive from (seed, linear id) alone.
        self.specs: list[LinearSpec] = [s for s in all_specs if s.id.kind.value not in self.skip_kinds]
        self._weak_warned: set[int] = set()
        #: Private self-check vectors kept across segments with a remote backend (:meth:`_private_check`).
        self._priv_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._priv_bytes = 0
        if not self.specs:
            raise ConfigError("skip_kinds leaves no linear to generate masks for")
        for s in self.specs:
            self.ring.check_in_features(s.in_features)
        self.fingerprint: str = pack.fingerprint
        self.device = resolve_device(device)
        self.backend = resolve_backend(self.device, backend, self.ring.k)
        #: Weight-free factory (``factory_weights = "stream"``, opt-in): a :class:`pgw.factory.checkstock.CheckStock`
        #: holding pre-drawn segment seeds with their ``uW`` and private self-check sets; ``W8`` is never read here.
        #: ``weights="stream"`` (or a ``check_source``) makes the generator weight-free: it refuses to make a segment
        #: without one (:meth:`attach_check_source`).
        if weights not in ("pack", "stream"):
            raise ConfigError(f"weights must be 'pack' or 'stream', not {weights!r}")
        self.weight_free = weights == "stream" or check_source is not None
        self.check_source: Any = None
        self._priv_item: Any = None
        if self.weight_free:
            if remote is None:
                raise ConfigError("factory_weights='stream' needs encrypted generation (local masks need W8)")
            if streamer is None:
                streamer = _ShapeStreamer(self.specs, self.device)  # type: ignore[assignment]
        if streamer is None:
            max_lin = max(s.out_features * s.in_features for s in self.specs)
            reserve = 2 * max_lin + (1 << 30)
            budget = auto_resident_bytes(self.device, memory_fraction, reserve)
            streamer = WeightStreamer(pack, self.device, budget, specs=self.specs)
        elif torch.device(streamer.device) != self.device:
            raise ConfigError(f"streamer device {streamer.device} != generator device {self.device}")
        elif [s.id for s in streamer.specs] != [s.id for s in self.specs]:
            raise ConfigError("streamer linears do not match the generator's (skip_kinds)")
        self.streamer = streamer
        self.memory_fraction = float(memory_fraction)
        if native_rng and not _NATIVE_RNG:
            raise ConfigError("native_rng=True but pgw_fast.mask_rows_with_key is not available")
        self.native_rng = _NATIVE_RNG if native_rng is None else bool(native_rng)
        #: Chunks whose host ``W r`` is handed on one chunk late, so the D2H copy overlaps the next GEMMs
        #: (CUDA). Tests set it on CPU generators to exercise the same ordering.
        self._output_lag = 1 if self.device.type == "cuda" else 0
        self.throttle = throttle
        self.pipeline = pipeline
        if self_check_rows < -1:
            raise ConfigError(f"self_check_rows must be -1 (all), 0 (off) or positive, got {self_check_rows}")
        self.self_check_rows = int(self_check_rows)
        self.gpu_prng_requested = _gp.gpu_prng_setting(gpu_prng)
        if gpu_prng_impl not in ("auto", "triton", "torch"):
            raise ConfigError(f"gpu_prng_impl must be auto, triton or torch, got {gpu_prng_impl!r}")
        self.gpu_prng_impl = gpu_prng_impl
        self._dev_prng: str | None = None
        self._dev_prng_resolved = False
        self._dev_prng_lock = threading.Lock()
        self.last_stats = GenerationStats(backend=self.backend, device=str(self.device))
        self._lock = threading.Lock()  # one segment at a time per generator
        #: Zeroed ``W r`` buffers reused across chunks and segments (the native CPU kernel; :class:`_OutBuffers`).
        pool_bytes = _out_pool_bytes()
        self._out_pool: _OutBuffers | None = (_OutBuffers(pool_bytes) if pool_bytes and remote is None
                                              and self.backend == "cpu_native" else None)
        #: After every segment, zero the device memory the caching allocator holds but no tensor uses
        #: (:func:`pgw.factory.mask_service.scrub_device_memory`; set by the GPU mask service, off by default).
        self.scrub_device = False
        log.info(
            "mask generator for %s (%s) ring %s on %s/%s, %d linears%s, %.2f MB/slot",
            getattr(pack, "name", "?"), short_fingerprint(self.fingerprint), self.ring.name, self.device,
            self.backend, len(self.specs),
            f" (skipping {', '.join(sorted(self.skip_kinds))})" if self.skip_kinds else "",
            slot_bytes(self.specs, self.ring) / 1e6,
        )
        if remote is None and self.device.type == "cpu":
            #: How this generator computes check vectors (``fused`` / ``one-pass`` / ``separate``), for the log.
            self.check_path = check_path(self.backend, self.ring)
            log.info("mask generator: check vectors: %s; W r buffers kept for reuse: %s", self.check_path,
                     f"up to {self._out_pool.max_bytes >> 20} MB" if self._out_pool is not None else "none")
        if check_source is not None:
            self.attach_check_source(check_source)

    def attach_check_source(self, src: Any) -> None:
        """Use ``src`` (a :class:`pgw.factory.checkstock.CheckStock`) for every segment's seed and ``uW`` and every
        private self-check set. Refuses a stock made for other linears, check format or private vector counts."""
        if not self.weight_free:
            raise ConfigError("attach_check_source needs a weight-free generator (weights='stream')")
        self._bind_check_source(src)
        self.check_source = src

    def stock_linears(self) -> list[Any]:
        """The :class:`pgw.factory.checkstock.StockLinear` list a check stock for this generator must hold."""
        from pgw.factory.checkstock import StockLinear

        return [StockLinear(s.id.key, s.out_features, s.in_features, self._private_vectors(s)) for s in self.specs]

    def _source(self) -> Any:
        if self.check_source is None:
            raise ConfigError("this weight-free factory has no check stock attached")
        return self.check_source

    # ---- properties --------------------------------------------------------------------------
    @property
    def key(self) -> tuple[str, str]:
        """``(fingerprint, ring name)`` this generator produces for."""
        return self.fingerprint, self.ring.name

    @property
    def bytes_per_slot(self) -> int:
        """Stored ``W r`` bytes per slot."""
        return slot_bytes(self.specs, self.ring)

    def store_chunk_slots(self, target_bytes: int = DEFAULT_CHUNK_BYTES) -> int:
        """Encrypted-chunk size (slots) giving about ``target_bytes`` for the widest linear."""
        return auto_chunk_slots([s.out_features for s in self.specs], self.ring, target_bytes)

    def chunk_slots_for(self, requested: int | None = None) -> int:
        """GEMM batch for a segment: ``requested``, else :data:`CUDA_CHUNK_SLOTS` on CUDA when it fits, else 256.

        On CUDA the per-chunk device working set of the widest linear (digit planes, int32 products,
        the int64 output and the next chunk's, plus ``r`` on the CPU-PRNG path) must fit half of the
        memory the weight budget leaves free (``(1 - memory_fraction)`` of the device plus the 1 GiB
        reserve); the batch is halved down to 256 until it does. Encrypted generation takes the backend's
        ``preferred_chunk_slots()`` (one full decryption pass, so that provider requests pipeline and the
        hint is read once per pass; 256 for backends without it).
        """
        if requested is not None:
            return int(requested)
        if self.remote is not None:
            pref = getattr(self.remote, "preferred_chunk_slots", None)
            return int(pref()) if callable(pref) else DEFAULT_CHUNK_SLOTS
        if self.device.type != "cuda":
            return DEFAULT_CHUNK_SLOTS
        try:  # pragma: no cover - GPU only
            total = int(torch.cuda.get_device_properties(self.device).total_memory)
        except Exception:  # pragma: no cover - GPU only
            return DEFAULT_CHUNK_SLOTS
        return self._chunk_for_budget(0.5 * ((1.0 - self.memory_fraction) * total + (1 << 30)))

    def _chunk_for_budget(self, budget: float) -> int:
        n_l = -(-self.ring.k // 8)
        per_row = max(n_l * s.in_features + 4 * n_l * s.out_features + 16 * s.out_features + 16 * s.in_features
                      for s in self.specs)
        rows = CUDA_CHUNK_SLOTS
        while rows > DEFAULT_CHUNK_SLOTS and rows * per_row > budget:
            rows //= 2
        return rows

    def max_segment_slots(self) -> int:
        """Largest segment the PRNG stream range allows for this model (see ``max_stream_rows``)."""
        return min(max_stream_rows(s.in_features) for s in self.specs)

    def segment_bytes(self, slots: int) -> int:
        """Approximate on-disk size of a segment of ``slots`` slots (W r rows dominate)."""
        return int(slots) * self.bytes_per_slot + (1 << 20)

    def tokens_per_second(self) -> float:
        """Measured throughput of the last run (slots/s)."""
        return self.last_stats.slots_per_second

    # ---- GPU PRNG ------------------------------------------------------------------------------
    def device_prng(self) -> str | None:
        """Implementation used to expand ``r`` on the device (``"triton"``/``"torch"``), or ``None`` (CPU).

        Resolved once, on first use: runs the GPU PRNG self-test (compiles the kernel) when it applies.
        """
        with self._dev_prng_lock:
            if not self._dev_prng_resolved:
                self._dev_prng = self._resolve_device_prng()
                self._dev_prng_resolved = True
            return self._dev_prng

    def _resolve_device_prng(self) -> str | None:
        want = self.gpu_prng_requested
        if want is False or self.remote is not None:
            return None
        if self.self_check_rows == 0:
            # the per-chunk output self-check is what re-derives sampled r rows on the CPU; without it
            # the startup self-test alone would guard the keystream at production shapes
            (log.warning if want else log.info)(
                "GPU mask PRNG needs the output self-check (self_check_rows != 0); using CPU ChaCha20")
            return None
        impl = self.gpu_prng_impl
        if self.backend == "cuda_int8":
            impl = "triton" if impl == "auto" else impl
        elif self.backend == "cpu_int8" and want is True and impl != "auto":
            pass  # test hook: the device path on CPU tensors
        else:
            if want is True:
                log.info("GPU mask PRNG requested but the factory runs %s on %s; using CPU ChaCha20",
                         self.backend, self.device)
            return None
        if impl == "triton" and not _gp.triton_available():
            (log.warning if want else log.info)("GPU mask PRNG: triton is not available; using CPU ChaCha20")
            return None
        if not _gp.self_test(self.device, impl, (self.ring.k,)):  # type: ignore[arg-type]
            return None  # self_test logged the error
        log.info("mask generator: r expansion and digit split on %s (%s)", self.device, impl)
        return impl

    def _disable_device_prng(self, why: str) -> None:
        with self._dev_prng_lock:
            if self._dev_prng is not None:
                log.error("mask generator: disabling the GPU mask PRNG on %s after %s; using CPU ChaCha20",
                          self.device, why)
            self._dev_prng = None
            self._dev_prng_resolved = True

    # ---- generation --------------------------------------------------------------------------
    def he_pipeline_depth(self) -> int:
        """Outstanding encrypted-generation jobs (``HEMaskBackend.pipeline_depth``; ``0``: the backend's
        stages run in series per chunk). Needs ``pipeline`` and a backend with ``submit``."""
        if self.remote is None or not self.pipeline or not hasattr(self.remote, "submit"):
            return 0
        return max(0, int(getattr(self.remote, "pipeline_depth", 0) or 0))

    @staticmethod
    def _validate(seed: bytes, slots: int, checks: int, chunk_slots: int | None) -> None:
        if not isinstance(seed, bytes | bytearray) or len(seed) != SEED_BYTES:
            raise ConfigError(f"seed must be exactly {SEED_BYTES} bytes")
        if slots <= 0:
            raise ConfigError(f"slots must be positive, got {slots}")
        if not 0 <= checks <= 8:
            raise ConfigError(f"checks must be in [0, 8], got {checks}")
        if chunk_slots is not None and chunk_slots <= 0:
            raise ConfigError(f"chunk_slots must be positive, got {chunk_slots}")

    #: Target bits of Freivalds soundness per call (range check + check vectors). ``checks=None``
    #: picks the smallest number of vectors that reaches it; below it a warning is logged. Gateways
    #: and stores refuse segments under their own floor (default 20, ``min_soundness_bits``).
    MIN_SOUNDNESS_BITS = 20

    def checks_for(self, min_bits: float | None = None) -> int:
        """Smallest ``checks`` in ``[2, 8]`` giving ``min_bits`` of soundness for every linear (else 8).

        With the prime-field format (:attr:`check_field`) the range starts at 1 (one vector: 31 bits)."""
        from pgw.core.freivalds import check_soundness_bits

        target = self.MIN_SOUNDNESS_BITS if min_bits is None else min_bits
        field = getattr(self, "check_field", None)
        for c in range(1 if field else 2, 9):
            if all(check_soundness_bits(self.ring, sp.in_features, c, field) >= target
                   for sp in self.specs):
                return c
        return 8

    def _warn_weak_integrity(self, checks: int) -> None:
        """Warn once per ``checks`` value when the integrity margin is weak for some linear (docs finding 2)."""
        if checks == 0 or checks in self._weak_warned:
            return
        self._weak_warned.add(checks)
        from pgw.core.freivalds import check_soundness_bits

        def soundness_bits(ring: RingParams, n: int, c: int) -> float:
            return check_soundness_bits(ring, n, c, getattr(self, "check_field", None))

        worst = min(self.specs, key=lambda sp: soundness_bits(self.ring, sp.in_features, checks))
        bits = soundness_bits(self.ring, worst.in_features, checks)
        if bits < self.MIN_SOUNDNESS_BITS:
            need = next((c for c in range(checks + 1, 9)
                         if soundness_bits(self.ring, worst.in_features, c) >= self.MIN_SOUNDNESS_BITS), None)
            log.warning(
                "weak integrity margin: %s with checks=%d gives only %.0f bits of Freivalds soundness for %s "
                "(n=%d); %s",
                self.ring.name, checks, bits, worst.id.key, worst.in_features,
                f"use checks>={need}" if need else "use a wider ring (K40A12 or K48A20)",
            )

    def generate(
        self, seed: bytes, slots: int, *, checks: int = 2, chunk_slots: int | None = None,
        throttle: Throttle | None = None, check_item: Any = None,
    ) -> Iterator[GeneratedLinear]:
        """Yield chunks for every linear (canonical order, then slot order) of one segment.

        ``chunk_slots=None`` picks :meth:`chunk_slots_for`. The ``r`` buffers are zeroized after use;
        ``wr`` tensors belong to the caller. ``check_item``: the segment's pre-drawn seed and ``uW``
        (:class:`pgw.factory.checkstock.SegmentItem`; required with :attr:`check_source`, whose ``seed`` must be the
        item's); its ``uW`` is used instead of computing ``u W8``.
        """
        self._validate(seed, slots, checks, chunk_slots)
        if self.weight_free:
            if check_item is None or bytes(check_item.seed) != bytes(seed) or checks != self._source().checks:
                raise ConfigError("a weight-free factory makes segments only from pre-drawn check material "
                                  "(generate_into_store takes it from the stock)")
        chunk_slots = self.chunk_slots_for(chunk_slots)
        thr = throttle or self.throttle
        exp = SeedExpander(bytes(seed))
        k = self.ring.k
        specs = self.specs
        total_mn = float(sum(s.out_features * s.in_features for s in specs))
        cuda = self.device.type == "cuda"
        tasks = [
            (i, start, min(chunk_slots, slots - start))
            for i in range(len(specs))
            for start in range(0, slots, chunk_slots)
        ]
        stats = GenerationStats(slots=slots, linears=len(specs), backend=self.backend, device=str(self.device))
        self.last_stats = stats
        rng_time = [0.0]
        dev_prng = self.device_prng() if self.remote is None else None
        stats.extra["gpu_prng"] = dev_prng is not None
        stats.extra["native_rng"] = dev_prng is None and self.native_rng
        stats.extra["chunk_slots"] = chunk_slots
        he_stats = getattr(self.remote, "stats", None)
        he0 = dict(he_stats) if isinstance(he_stats, dict) else None
        n_limbs = _gp.limbs(k)
        cpu_ring = _CpuRing(exp, self.native_rng)
        # zeroed r buffers reused across chunks (CPU, native ChaCha20): at most two chunks' worth of the widest linear
        rbuf = (_RBuffers(2 * 8 * chunk_slots * max(s.in_features for s in specs))
                if _R_REUSE and not cuda and self.native_rng and dev_prng is None else None)
        copier = _HostCopy(self.device) if cuda else None
        lag = max(0, int(self._output_lag))
        he_depth = self.he_pipeline_depth()
        he_budget = int(getattr(self.remote, "pipeline_bytes", 1 << 30))
        stats.extra["he_pipeline_depth"] = he_depth
        if he0 is not None:
            stats.extra["he_engine"] = str(getattr(self.remote, "engine", "") or "")

        def make_r(task: tuple[int, int, int]) -> torch.Tensor:
            i, start, rows = task
            t0 = time.perf_counter()
            buf = rbuf.take(rows, specs[i].in_features) if rbuf is not None else None
            try:
                r = cpu_ring.rows(specs[i].id.key, specs[i].in_features, k, start, rows, out=buf)
            except BaseException:
                if buf is not None:
                    _wipe(buf)
                raise
            if cuda:  # pragma: no cover - GPU only
                pinned = r.pin_memory()
                _wipe(r)
                r = pinned
            rng_time[0] += time.perf_counter() - t0
            return r

        pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="pgw-factory-rng",
                                     initializer=os_thread_name)
                if self.pipeline and dev_prng is None else None)
        stream: _gp.DeviceRingStream | None = None
        pending: Future[torch.Tensor] | None = None
        inflight: list[_Chunk] = []
        t_start = time.perf_counter()
        ti = 0

        fused_sums: list[np.ndarray] = []
        out_pool = self._out_pool

        def out_buffer(kern: Any, rows: int) -> torch.Tensor | None:
            """A zeroed buffer for this chunk's ``W r`` from the pool (``None``: the kernel allocates)."""
            if out_pool is None or not isinstance(kern, RingKernel) or not kern.supports_out(self.ring):
                return None
            return out_pool.take(rows, kern.out_features)

        def launch(kern: Any, lid: LinearId, w: torch.Tensor, task: tuple[int, int, int],
                   limbs: np.ndarray | None = None) -> _Chunk:
            """Queue the GEMMs of one chunk (and on CUDA its copy back); returns before they finish on a GPU.
            ``limbs``: the linear's check rows, multiplied in the same pass (their sums land in ``fused_sums``)."""
            nonlocal pending
            _, start, rows = task
            r: torch.Tensor | None = None
            if stream is not None:
                t0 = time.perf_counter()
                p, np_ = kern.plane_shape(rows)
                d8 = torch.zeros((n_limbs * p, np_), dtype=torch.int8, device=w.device)
                try:
                    try:
                        stream.digit_planes(start, rows, d8)
                    except Exception as exc:
                        # a launch/compile fault at production shapes: this segment fails, later
                        # segments of this generator use the CPU path
                        self._disable_device_prng(f"an error in the GPU mask PRNG ({type(exc).__name__})")
                        raise
                    rng_time[0] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    wr = kern.matmul_planes(d8, rows, self.ring)
                finally:
                    _wipe(d8)
                    del d8
            else:
                if pending is not None:
                    r = pending.result()
                    pending = pool.submit(make_r, tasks[ti]) if pool is not None and ti < len(tasks) else None
                else:
                    r = make_r(task)
                t0 = time.perf_counter()
                if he_depth:  # the job runs in the backend's stage threads; finish() waits for it
                    try:
                        job = self.remote.submit(lid.key, r)
                    except BaseException:
                        _wipe(r)
                        raise
                    return _Chunk(lid, start, rows, r, None, None, time.perf_counter() - t0, None, job=job,
                                  nbytes=self.remote.job_bytes(lid.key, rows))
                buf = out_buffer(kern, rows)
                try:
                    if limbs is not None:
                        wr, sums = (kern.matmul_checks(r, self.ring, limbs) if buf is None
                                    else kern.matmul_checks(r, self.ring, limbs, out=buf))
                        fused_sums.append(sums)
                    else:
                        wr = kern.matmul(r, self.ring) if buf is None else kern.matmul(r, self.ring, out=buf)
                except BaseException:
                    _wipe(r)
                    if buf is not None:
                        _wipe(buf)  # partial products
                    raise
            ev = None
            if copier is not None:  # pragma: no cover - GPU only
                wr, ev = copier.start(wr)
            return _Chunk(lid, start, rows, r, wr, ev, time.perf_counter() - t0, stream)

        def finish(c: _Chunk) -> GeneratedLinear:
            """Wait for the chunk's copy (or HE job), self-check it and account it; returns the item to hand on."""
            spec, uw, cu, cw = c.ctx
            t0 = time.perf_counter()
            try:
                if c.job is not None:
                    job, c.job = c.job, None
                    c.wr = job.result()  # on failure the job wiped its own output
                assert c.wr is not None
                if c.event is not None:  # pragma: no cover - GPU only
                    try:
                        c.event.synchronize()
                    except BaseException:
                        with contextlib.suppress(Exception):
                            torch.cuda.synchronize(self.device)  # the copy must not write wr after the wipe
                        _wipe(c.wr)
                        raise
                dt = c.seconds + time.perf_counter() - t0
                if cu is not None and cw is not None:
                    t1 = time.perf_counter()
                    try:
                        stats.self_checked_rows += self._self_check(c.lid, c.r, c.wr, cu, cw, stream=c.stream,
                                                                    row0=c.start)
                    except BaseException as exc:
                        _wipe(c.wr)
                        if c.stream is not None and isinstance(exc, IntegrityError):
                            self._disable_device_prng("a failed output self-check")
                        raise
                    stats.check_seconds += time.perf_counter() - t1
            finally:
                if c.r is not None:
                    _wipe(c.r)
                    if rbuf is not None:
                        rbuf.give(c.r)  # zeroed: filled again by a later chunk of this shape
                    c.r = None
            stats.gemm_seconds += dt
            stats.wr_bytes += c.wr.numel() * self.ring.bytes_per_element
            if thr is not None:
                before = thr.slept_s
                thr.account(dt, c.rows * spec.out_features * spec.in_features / total_mn)
                stats.throttle_seconds += thr.slept_s - before
            wr, c.wr = c.wr, None
            return GeneratedLinear(c.lid, c.start, wr, uw if c.start == 0 else None)

        def outstanding_bytes() -> int:
            return sum(c.nbytes for c in inflight)

        try:
            if pool is not None:
                pending = pool.submit(make_r, tasks[0])
            for li, (lid, w) in enumerate(self.streamer.iter_device_weights()):
                spec = specs[li]
                if lid != spec.id:  # pragma: no cover - streamer contract
                    raise PGWError(f"weight streamer order mismatch: got {lid}, expected {spec.id}")
                if tuple(w.shape) != (spec.out_features, spec.in_features):
                    raise ConfigError(f"{lid}: weight shape {tuple(w.shape)} does not match manifest")
                kern: Any = RingKernel(w, self.backend) if self.remote is None else _RemoteKernel(self.remote, lid.key)
                t0 = time.perf_counter()
                cu: np.ndarray | None = None
                cw: np.ndarray | None = None
                # All check vectors of the linear (the segment's and the private self-check's) as rows of one
                # product with the weight (_FusedChecks): in the W8 r pass (the native AMX kernel), else in one
                # pass of their own (the AMX check kernel); without either, one pass per kind as below. Same values.
                local = check_item is None and self.remote is None and slots > 0 and isinstance(kern, RingKernel)
                fused = local and dev_prng is None and kern.supports_checks(self.ring)
                one_pass = local and not fused and w.device.type == "cpu" and exact_vecmat_ok()
                plan = _FusedChecks.make(self, spec, bytes(seed), checks, exp) if fused or one_pass else None
                stats.extra["checks"] = "fused" if plan is not None and fused else (
                    "one-pass" if plan is not None else "separate")
                if plan is not None and not fused:
                    try:
                        uw, cu, cw = plan.finish(exact_vecmat(plan.limbs.view(np.uint32), w))
                    finally:
                        plan.wipe()
                    plan = None
                elif plan is not None:
                    uw = None  # set by the first chunk
                elif check_item is not None:
                    # pre-drawn at a fingerprint-checked W8 pass (pgw.factory.checkstock): the same u (SPEC 7.3)
                    # from this seed and the same u W8 as computed below
                    uw = check_item.uw_tensor(lid.key)
                    if tuple(uw.shape) != (checks, spec.in_features):
                        raise ConfigError(f"{lid}: pre-drawn check vectors have shape {tuple(uw.shape)}")
                elif checks and self.check_field is not None:
                    # prime-field format: u uniform in F_p (stream "u-p31"), uW = u W8 mod p (exact)
                    from pgw.core.freivalds import prime_check_vectors

                    u = prime_check_vectors(bytes(seed), checks, spec.out_features, lid.key)
                    uw = prime_vecmat(u, w)  # native exact sums on a CPU weight (same integers)
                    _wipe(u)  # the W r self-check below uses private ring vectors
                elif checks:
                    u = exp.ring_uniform((checks, spec.out_features), k, "u", lid.key)
                    uw = ring_vecmat(u, w, self.ring)
                    if self.self_check_rows and self.remote is None:
                        cu, cw = _u64(u.t()), _u64(uw.t())
                    _wipe(u)
                else:
                    uw = torch.zeros((0, spec.in_features), dtype=torch.int64)
                if plan is None and cu is None and self.self_check_rows:  # private check vectors, never stored
                    cu, cw = self._private_check(spec, w)
                stats.check_seconds += time.perf_counter() - t0
                if dev_prng is not None:
                    # stream key derived on the CPU (SPEC 7.3, unchanged); expansion on the device
                    stream = _gp.DeviceRingStream(exp.stream_key("r", lid.key), spec.in_features, k, w.device,
                                                  dev_prng)  # type: ignore[arg-type]
                ctx = (spec, uw, cu, cw)
                for _start in range(0, slots, chunk_slots):
                    task = tasks[ti]
                    ti += 1
                    if he_depth:  # make room first: at most he_depth jobs and he_budget bytes outstanding
                        rows_next = task[2]
                        while inflight and (len(inflight) >= he_depth or outstanding_bytes()
                                            + self.remote.job_bytes(lid.key, rows_next) > he_budget):
                            yield finish(inflight.pop(0))
                    if plan is not None:
                        try:
                            c = launch(kern, lid, w, task, plan.limbs)
                            t0 = time.perf_counter()
                            ctx = (spec, *plan.finish(fused_sums.pop()))
                            stats.check_seconds += time.perf_counter() - t0
                        finally:
                            plan.wipe()
                            for left in fused_sums:
                                left.fill(0)
                            fused_sums.clear()
                            plan = None
                    else:
                        c = launch(kern, lid, w, task)
                    c.ctx = ctx
                    inflight.append(c)
                    if not he_depth and len(inflight) > lag:
                        yield finish(inflight.pop(0))
                # The stream key and the kernel are needed until the linear's last chunk. HE jobs need
                # neither (the backend holds what it needs), so they stay outstanding across linears.
                while inflight and not he_depth:
                    yield finish(inflight.pop(0))
                if stream is not None:
                    stream.wipe()
                    stream = None
                del kern, w
            while inflight:  # HE jobs of the last linears
                yield finish(inflight.pop(0))
        except BaseException:
            # A failed or abandoned segment (the provider may see it aborted): never reuse these private vectors.
            self._wipe_private()
            raise
        finally:
            if inflight:  # an error or an abandoned generator: drop chunks that were never handed on
                if cuda:  # pragma: no cover - GPU only
                    with contextlib.suppress(Exception):
                        torch.cuda.synchronize(self.device)  # no copy may still read r or write wr
                for c in inflight:
                    c.abandon()
                inflight.clear()
            if stream is not None:
                stream.wipe()
            if pending is not None:
                pending.cancel()
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            if pending is not None and pending.done() and not pending.cancelled() and pending.exception() is None:
                _wipe(pending.result())  # prefetched r of a chunk that was never used
            cpu_ring.wipe()
            if rbuf is not None:
                stats.extra["r_reused"] = rbuf.reused
                rbuf.clear()
            if out_pool is not None:
                stats.extra["out_pool_bytes"] = out_pool.held_bytes
            stats.rng_seconds = rng_time[0]
            stats.seconds = time.perf_counter() - t_start
            if he0 is not None and isinstance(he_stats, dict):
                stats.extra["he"] = {key: he_stats.get(key, 0) - v for key, v in he0.items()
                                     if isinstance(v, int | float)}

    #: RAM budget for the private check vectors kept across segments with a remote backend (bytes).
    PRIVATE_CACHE_BYTES = 1 << 30

    def _private_check(self, spec: LinearSpec, w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """``(cu, cw)`` of a linear's private self-check: ``c`` uniform vectors ``v`` (``(m, c)``) and ``v W8``
        (``(n, c)``), C-contiguous, uint32 for ``K <= 32`` rings (else uint64).

        With a remote backend they are kept across segments (within :attr:`PRIVATE_CACHE_BYTES`): ``v W8``
        costs as much as a few hundred slots of checks per segment at 7B with 14 vectors, and reusing ``v`` does
        not help a provider that picks its errors. A tampered row passes a fixed ``v`` with probability at
        most ``2^-HE_SELF_CHECK_BITS`` whatever the provider saw before, as long as ``v`` was never used to
        reject anything: every failed or aborted segment wipes and redraws all of them
        (:meth:`_wipe_private`), so the provider never learns anything about the vectors in use (an accepted
        segment tells it nothing it did not know). They never leave this process and are wiped on rotation."""
        key = spec.id.key
        if self.weight_free:
            # weight-free factory: a pre-drawn set (same v, same v W8), taken from the stock at worker start and
            # after every _wipe_private, exactly when an on-demand set would be drawn
            if self._priv_item is None:
                self._priv_item = self._source().take_private(stop=self._stop_event())
            return self._priv_item.check_vectors(self._source().linear(key), self.ring)  # type: ignore[no-any-return]
        cache = self.remote is not None
        if cache:
            hit = self._priv_cache.get(key)
            if hit is not None:
                return hit
        v = SeedExpander(new_seed()).ring_uniform((self._private_vectors(spec), spec.out_features), self.ring.k, "v")
        # K <= 32: the values fit uint32 (half the memory, so the whole 72B set fits the cache); the check widens
        # them per chunk (:meth:`_self_check`)
        dt = np.uint32 if self.ring.k <= 32 else np.uint64
        try:
            vw = ring_vecmat(v, w, self.ring)
            cu = np.ascontiguousarray(v.t().numpy().astype(dt))
            cw = np.ascontiguousarray(vw.t().numpy().astype(dt))
            _wipe(vw)
        finally:
            _wipe(v)
        nbytes = cu.nbytes + cw.nbytes
        if cache and self._priv_bytes + nbytes <= self.PRIVATE_CACHE_BYTES:
            self._priv_cache[key] = (cu, cw)
            self._priv_bytes += nbytes
        return cu, cw

    def _wipe_private(self) -> None:
        """Forget (and zero) every cached private check vector: the next segment draws fresh ones."""
        item, self._priv_item = self._priv_item, None
        if item is not None:
            item.wipe()  # a pre-drawn set is never used again either (taken from the stock: burned)
        for cu, cw in self._priv_cache.values():
            cu.fill(0)
            cw.fill(0)
        self._priv_cache.clear()
        self._priv_bytes = 0

    def _private_vectors(self, spec: LinearSpec) -> int:
        """Private self-check vectors of a linear.

        * Local products (``remote is None``: this process's CPU / GPU computes ``W8 r``): 2. The check
          guards against faults of our own kernels and devices, which do not choose their errors; a fault
          affects many rows, and an error in the top bits fails the gateway's range check for every input.
        * Products from an encrypted-mask provider (any ``remote``: mlwe v1/v2 over HTTP or the bulk
          channel, a fleet's :class:`pgw.factory.fleet.SegmentShardedRemote`, pks-v3): the provider can add
          an exact error of its choosing to any decrypted entry (the replies are additively malleable), so
          the check must be sound against chosen errors: enough uniform ring vectors for
          :data:`pgw.core.freivalds.HE_SELF_CHECK_BITS` (40) bits
          (:func:`pgw.core.freivalds.private_check_vectors_for`; 14 at capped K32 widths). A backend may
          ask for more (``remote.self_check_bits``), never for less (pks-v3 adversarial review, F1 / R1).
        """
        if self.remote is None:
            return 2
        from pgw.core.freivalds import HE_SELF_CHECK_BITS, private_check_vectors_for

        bits = max(float(getattr(self.remote, "self_check_bits", None) or 0.0), HE_SELF_CHECK_BITS)
        return private_check_vectors_for(self.ring, spec.in_features, bits)

    def _self_check(self, lid: LinearId, r: torch.Tensor | None, wr: torch.Tensor, cu: np.ndarray, cw: np.ndarray,
                    *, stream: _gp.DeviceRingStream | None = None, row0: int = 0) -> int:
        """Verify ``wr[t] @ cu == r[t] @ cw (mod 2^K)`` on sampled rows; return the rows checked.

        ``cu`` is ``(m, c)`` (check vectors as columns) and ``cw`` is ``(n, c)`` (``u W8`` transposed).
        With the GPU PRNG (``r is None``) the sampled rows ``row0 + t`` of ``r`` are re-derived by the CPU
        expander from ``stream``'s key, so a wrong GPU keystream fails the check like a wrong GEMM.

        uint64 arithmetic wraps mod ``2^64``, which is exact mod ``2^K``. Row selection is not
        secret (it only has to be unpredictable to a faulty kernel, not to an adversary).

        Raises:
            IntegrityError: the GEMM output (or ``u W8``) is wrong; the segment must be discarded.
        """
        rows = int(wr.shape[0])
        n_check = rows if self.self_check_rows < 0 else min(rows, self.self_check_rows)
        if n_check <= 0:
            return 0
        idx = torch.randperm(rows)[:n_check] if n_check < rows else torch.arange(rows)
        ws = _take_rows(wr, idx) if n_check < rows else wr
        if r is None:
            if stream is None:
                raise PGWError("self-check needs r or its stream")
            rs = stream.cpu_rows(row0, idx)
        else:
            rs = _take_rows(r, idx) if n_check < rows else r
        try:
            if ws.device.type == "cpu" and rs.device.type == "cpu" and n_check >= 64:
                # native, threaded, GIL released (check_flags): the same flags as below
                bad = int(check_flags(rs.numpy(), ws.numpy(), cu, cw, self.ring.mask).sum())
            else:
                cu64, cw64 = cu.astype(np.uint64), cw.astype(np.uint64)
                try:
                    lhs = (_u64(ws) @ cu64) & np.uint64(self.ring.mask)
                    rhs = (_u64(rs) @ cw64) & np.uint64(self.ring.mask)
                    bad = int((lhs != rhs).any(axis=1).sum())
                finally:
                    cu64.fill(0)
                    cw64.fill(0)
        finally:
            if rs is not r:
                _wipe(rs)
        if bad:
            log.error("factory self-check failed for %s on %s/%s: %d of %d sampled rows wrong",
                      lid, self.device, self.backend, bad, n_check)
            raise IntegrityError(
                "mask factory output failed its self-check (ring GEMM is not exact on this device/backend)",
                details={"linear": str(lid), "backend": self.backend, "device": str(self.device),
                         "bad_rows": bad, "checked_rows": n_check},
            )
        return n_check

    def generate_into_store(
        self,
        store: Any,
        slots: int,
        *,
        checks: int | None = None,
        chunk_slots: int | None = None,
        factory_id: str = "local",
        seed: bytes | None = None,
        throttle: Throttle | None = None,
        store_chunk_slots: int | None = None,
        store_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ) -> str:
        """Generate a fresh-seeded segment straight into a :class:`pgw.maskstore.MaskStore`; return its id.

        ``store`` may be anything with a compatible ``writer(...)`` (e.g. an export sink). On any
        error or stop the partial segment is aborted, never committed.

        Args:
            checks: Freivalds vectors per linear; ``None`` (default) = :meth:`checks_for` (meets
                :attr:`MIN_SOUNDNESS_BITS` for this ring and model where possible).
            seed: For tests only; production always uses a fresh ``os.urandom`` seed per segment.
            chunk_slots: Rows per GEMM batch (throughput only); ``None`` = :meth:`chunk_slots_for`.
            store_chunk_slots: Slots per encrypted chunk in the segment file; default sized by
                ``store_chunk_bytes`` (bounds the decrypted masks a gateway caches per session).
        """
        if self.weight_free:
            return self._generate_from_stock(store, slots, checks=checks, chunk_slots=chunk_slots,
                                             factory_id=factory_id, seed=seed, throttle=throttle,
                                             store_chunk_slots=store_chunk_slots, store_chunk_bytes=store_chunk_bytes)
        if checks is None:
            checks = self.checks_for()
        seg_seed = bytes(seed) if seed is not None else new_seed()
        return self._generate_segment(store, slots, seg_seed, checks=checks, chunk_slots=chunk_slots,
                                      factory_id=factory_id, throttle=throttle, store_chunk_slots=store_chunk_slots,
                                      store_chunk_bytes=store_chunk_bytes)

    def _generate_from_stock(self, store: Any, slots: int, *, checks: int | None, chunk_slots: int | None,
                             factory_id: str, seed: bytes | None, throttle: Throttle | None,
                             store_chunk_slots: int | None, store_chunk_bytes: int) -> str:
        """A segment of a weight-free factory: its seed and ``uW`` from the next pre-drawn set (consumed durably
        before use; burned whatever happens), its private self-check set from the stock too."""
        src = self._source()
        if seed is not None:
            raise ConfigError("a weight-free factory takes segment seeds from its check stock only")
        if checks is not None and checks != src.checks:
            raise ConfigError(f"checks={checks} but the check stock holds {src.checks} vector(s) per linear")
        stop = self._stop_event(throttle)
        if self._priv_item is None:  # first, so that a missing private set never burns a segment set
            self._priv_item = src.take_private(stop=stop)
        item = src.take_segment(stop=stop)
        try:
            return self._generate_segment(store, slots, bytes(item.seed), checks=src.checks, chunk_slots=chunk_slots,
                                          factory_id=factory_id, throttle=throttle, store_chunk_slots=store_chunk_slots,
                                          store_chunk_bytes=store_chunk_bytes, check_item=item)
        finally:
            item.wipe()

    def _stop_event(self, throttle: Throttle | None = None) -> threading.Event | None:
        thr = throttle or self.throttle
        return thr.stop_event if thr is not None else None

    def _bind_check_source(self, src: Any) -> None:
        """Refuse a stock made for other linears, check format or private vector counts than this generator's."""
        if src.fingerprint != self.fingerprint or src.ring.name != self.ring.name or \
                (src.check_field or None) != self.check_field:
            raise ConfigError("the check stock was made for another pack, ring or check field")
        want = [lin.as_list() for lin in self.stock_linears()]
        got = [lin.as_list() for lin in src.linears]
        if want != got:
            raise ConfigError("the check stock's linears do not match this generator's")

    def _generate_segment(self, store: Any, slots: int, seg_seed: bytes, *, checks: int, chunk_slots: int | None,
                          factory_id: str, throttle: Throttle | None, store_chunk_slots: int | None,
                          store_chunk_bytes: int, check_item: Any = None) -> str:
        self._validate(seg_seed, slots, checks, chunk_slots)
        if slots > self.max_segment_slots():
            raise ConfigError(
                f"segment_slots={slots} exceeds the PRNG stream range of this model "
                f"(max {self.max_segment_slots()} slots per segment)",
                details={"slots": slots, "max_slots": self.max_segment_slots()},
            )
        self._warn_weak_integrity(checks)
        with self._lock:
            t0 = time.perf_counter()
            extra: dict[str, Any] = {} if self.check_field is None else {"check_field": self.check_field}
            writer = store.writer(
                self.fingerprint, self.ring, self.specs, slots=slots, seed=seg_seed, checks=checks,
                chunk_slots=self.store_chunk_slots(store_chunk_bytes) if store_chunk_slots is None
                else store_chunk_slots,
                factory_id=factory_id, **extra,
            )
            write_time = [0.0]
            try:
                self._drive(writer, self.generate(seg_seed, slots, checks=checks, chunk_slots=chunk_slots,
                                                  throttle=throttle, check_item=check_item), write_time)
                t1 = time.perf_counter()
                seg_id = str(writer.commit())
                write_time[0] += time.perf_counter() - t1
            except BaseException:
                try:
                    writer.abort()
                except Exception as exc:  # pragma: no cover - best effort
                    log.error("aborting partial segment failed: %r", exc)
                raise
            finally:
                if self.scrub_device:
                    from pgw.factory.mask_service import scrub_device_memory

                    scrub_device_memory(self.device)
            stats = self.last_stats
            stats.seconds = time.perf_counter() - t0
            stats.write_seconds = write_time[0]
            stats.segment_id = seg_id
            log.info("segment %s: %s %s, %s%s", seg_id, short_fingerprint(self.fingerprint), self.ring.name,
                     format_stats(stats), f"; check field {self.check_field}" if self.check_field else "")
            return seg_id

    def _drive(self, writer: Any, chunks: Iterator[GeneratedLinear], write_time: list[float]) -> None:
        """Feed generated chunks to ``writer.write_linear`` (in a writer thread when pipelined)."""
        uw_by_linear: dict[str, torch.Tensor] = {}
        # the encrypted backend reuses its zeroed outputs (PKSMaskBackend.release_output): no fresh pages per chunk
        release = getattr(self.remote, "release_output", None)

        pool = self._out_pool
        writeback = getattr(writer, "start_writeback", None)

        def done(item: GeneratedLinear) -> None:
            _wipe(item.wr)
            if release is not None:
                release(item.wr)
            elif pool is not None:
                pool.give(item.wr)  # zeroed: takes a later product of this shape (no fresh pages)

        def write(item: GeneratedLinear) -> None:
            if item.uw is not None:
                uw_by_linear[item.id.key] = item.uw
            t = time.perf_counter()
            writer.write_linear(item.id, item.wr, uw_by_linear[item.id.key])
            if writeback is not None:
                writeback()  # the device starts on these chunks now, not at the commit's fsync
            write_time[0] += time.perf_counter() - t
            done(item)

        if not self.pipeline:
            try:
                for item in chunks:
                    write(item)
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
            return

        q: queue.Queue[GeneratedLinear | type[_Stop]] = queue.Queue(maxsize=2)
        failure: list[BaseException] = []

        def worker() -> None:
            os_thread_name()
            while True:
                item = q.get()
                if item is _Stop:
                    return
                if failure:
                    assert isinstance(item, GeneratedLinear)
                    done(item)  # drain after an error
                    continue
                try:
                    assert isinstance(item, GeneratedLinear)
                    write(item)
                except BaseException as exc:
                    failure.append(exc)

        th = threading.Thread(target=worker, name="pgw-factory-writer", daemon=True)
        th.start()
        try:
            for item in chunks:
                if failure:
                    break
                q.put(item)
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()
            q.put(_Stop)
            th.join()
        if failure:
            raise failure[0]
