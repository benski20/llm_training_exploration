"""Exact ring GEMM kernels used by the mask factory.

The factory computes ``W8 r mod 2^K`` for huge numbers of mask rows ``r``, so it wants the fastest
*exact* path available on the host:

``cuda_int8``
    ``K/8`` int8 tensor-core GEMMs (``torch._int_mm``) on balanced base-256 digits of ``r``, int32
    accumulation, inner dimension chunked so no partial sum can overflow
    (:func:`pgw.core.ringmm.int8_ring_matmul`, shared with the service and the engine). Inputs are
    zero-padded to the shapes cuBLASLt needs (rows >= 32 and multiples of 8).
``cpu_int8``
    The same algorithm on CPU. Recent PyTorch builds implement ``torch._int_mm`` on CPU via
    oneDNN/fbgemm (VNNI / AMX where present): measured ~1 TOPS on 4 cores versus ~0.1 TFLOPS for
    float64, i.e. ~4x faster than ``cpu_f64`` for K40 despite needing 5 instead of 2 GEMMs. Because
    some int8 CPU kernels saturate intermediate int16 sums on older ISAs, the backend is only
    selected after an exactness probe with adversarial (extreme-value) inputs passes
    (:func:`pgw.core.ringmm.cpu_int8_available`).
``cpu_native``
    The native kernel ``pgw_pks.ringmm_wrap32`` (``rust/pgw-pks/src/ringmm.rs``), ``K <= 32``: arithmetic modulo
    ``2^32`` in wrapping 32-bit lanes, exact for any ``K <= 32`` and any inner dimension, on the best instruction
    set of the CPU (:func:`describe_backend` names it; ``PGW_RINGMM_ISA`` caps it):

    * ``amx`` (Xeons with AMX-INT8, Linux): ``r`` is read as its four unsigned bytes and each byte plane is
      multiplied with ``W8`` in 16 x 64 tiles (``tdpbsud``: signed x unsigned bytes into int32, no saturation),
      16384 byte products per instruction. Every tile is loaded from aligned, contiguous memory (``r`` packed once
      per call, the weight one cache-sized block at a time) and the loops are blocked for L1 and L2 from the
      CPU's cache sizes (``rust/pgw-pks/src/ringmm/amx.rs``). Measured on a 4-vCPU Sapphire Rapids at 32B shapes
      (hidden 5120, MLP 27648), 128 rows of ``r``: about 230 GMAC/s on one thread and 650-900 on four, against 57
      and 175 for the AVX-512 VNNI path below and 100 and 70-300 for ``cpu_int8`` (``torch._int_mm``, which also
      uses AMX but spends as long again on digit planes, int64 products and thread hand-offs).
    * ``avx512vnni`` / ``avxvnni`` / ``avx2`` (laptops, older servers): ``r`` is split into two int16 limbs
      (``r = lo + 2^16 hi mod 2^32``) and both ``W8 lo`` and ``W8 hi`` are int16 pair dot products
      (``vpmaddwd`` + ``vpaddd`` on AVX2, ``vpdpwssd`` with VNNI; no saturation: every pair sum is below ``2^23``).
      Measured on a 4-vCPU Xeon (7B shapes, 256 slots, 4 threads): 90-125 GMAC/s on AVX2, ~150 with AVX-VNNI, ~210
      with AVX-512 VNNI, against 36-100 for the float64 path with AVX-512 BLAS (a laptop's AVX2 BLAS is half that).

    Selected only after its start-up exactness probe passes (:func:`native_ringmm_ok`: extreme operands, odd
    shapes, every tile remainder, several threads, against integer references); ``K > 32`` rings use ``cpu_f64``.
``cpu_f64`` / ``cpu_f32``
    Fallbacks from :mod:`pgw.core.ringmm` (always exact, slower).

All kernels return canonical int64 ring elements in ``[0, 2^K)``.

The int8 backends split ``r`` into its balanced base-256 digit planes with one offset add and a byte
gather (:func:`ring_digit_planes`: the balanced digits of ``v`` are the little-endian bytes of
``v + 128 * sum_i 256^i``, each minus 128) instead of a compare/select/shift loop per digit, and combine
the per-plane int32 GEMM outputs in place (:func:`combine_digit_planes`). Both are bit-identical to
:func:`pgw.core.ringmm.int8_ring_matmul` (the canonical result is unique); on 4 CPU cores they made the
factory's "GEMM" stage about 3x faster, because the digit split and the int64 combine, not
``torch._int_mm``, dominated it.

:func:`ring_vecmat` computes the Freivalds precomputation ``u W8 mod 2^K`` (``c`` tiny, inner
dimension ``m``) on any device with float64 GEMMs over row chunks, without materialising a
transposed or float copy of the whole weight.
"""

from __future__ import annotations

import functools
import logging
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch

from pgw.core.errors import BackendUnavailableError, ConfigError, ShapeError
from pgw.core.ring import RingParams, balanced_digits
from pgw.core.ringmm import (
    PreparedWeight,
    _shift_mod,
    cpu_int8_available,
    cpu_int8_fast,
    int8_digit_gemm,
    int8_ring_matmul,
    int_mm_max_inner,
)

__all__ = [
    "FACTORY_BACKENDS",
    "FactoryBackend",
    "RingKernel",
    "check_path",
    "combine_digit_planes",
    "cpu_int8_available",
    "describe_backend",
    "exact_vecmat",
    "exact_vecmat_ok",
    "native_ringmm_ok",
    "prime_vecmat",
    "resolve_backend",
    "resolve_device",
    "ring_digit_planes",
    "ring_vecmat",
]

log = logging.getLogger(__name__)

FactoryBackend = Literal["auto", "cuda_int8", "cpu_int8", "cpu_native", "cpu_f64", "cpu_f32"]
FACTORY_BACKENDS: tuple[str, ...] = ("auto", "cuda_int8", "cpu_int8", "cpu_native", "cpu_f64", "cpu_f32")

#: Environment override of the CPU backend ``auto`` resolves to (``cpu_native``, ``cpu_int8``, ``cpu_f64``, ...):
#: for measurements and as a switch if a gate picks badly on some host. The backend's exactness probe still
#: applies (an unavailable one raises). Every backend gives the same integers.
ENV_FACTORY_BACKEND = "PGW_FACTORY_BACKEND"

_CUDA_MIN_ROWS = 32
#: Output/inner padding on CUDA (cuBLASLt int8 on T4 + CUDA 13 rejects dims that are not multiples of 32).
_CUDA_ALIGN = 32
#: Elements of a float64 weight chunk materialised at once by :func:`ring_vecmat` (128 MiB).
_VECMAT_CHUNK_ELEMS = 1 << 24
#: CPU digit-plane combine works on row blocks of about this many output bytes (stays in cache: ~2x faster
#: than whole-tensor passes for wide linears on 4 vCPUs).
_COMBINE_BLOCK_BYTES = 4 << 20
_LITTLE_ENDIAN = sys.byteorder == "little"


def _offset(k: int) -> int:
    """``128 * sum_i 256^i`` over the ``ceil(K/8)`` digit planes."""
    return 128 * sum(1 << (8 * i) for i in range(-(-k // 8)))


def ring_digit_planes(r: torch.Tensor, k: int, out: torch.Tensor, p: int | None = None) -> torch.Tensor:
    """Write the balanced base-256 digit planes of ``r`` into the stacked int8 operand ``out``; return ``out``.

    ``r`` is int64 ``(B, n)`` on ``out``'s device, read modulo ``2^K``. ``out`` is int8 ``(L * P, NP)`` with
    ``L = ceil(K/8)``, ``P >= B`` (default ``P = len(out) / L``) and ``NP >= n``; plane ``i`` lands in
    ``out[i*P : i*P + B, :n]`` and nothing else is written (zero the padding first when ``P > B`` or
    ``NP > n``). The planes equal ``balanced_digits(r & mask, K, 8)`` cast to int8 for canonical ``r``
    (the factory's ``r`` is canonical by construction, so no range scan or mask pass is made; for other
    values they equal those of ``r mod 2^(8L)``, which give the same product mod ``2^K``).

    Balanced digits ``d_i`` in ``[-128, 128)`` with ``sum d_i 256^i == v`` are the bytes ``e_i`` of
    ``v + C`` (``C = 128 * sum_i 256^i``) minus 128, and ``e_i - 128`` as int8 is ``e_i ^ 0x80``. The int64
    temporary ``r + C`` is zeroed before it is released.
    """
    b, n = (int(x) for x in r.shape)
    n_l = -(-k // 8)
    p = int(out.shape[0]) // n_l if p is None else int(p)
    if out.dtype != torch.int8 or out.ndim != 2 or not out.is_contiguous() or out.shape[0] < n_l * p or p < b \
            or out.shape[1] < n or out.device != r.device:
        raise ShapeError(f"digit planes must be contiguous int8 ({n_l} x >= {b}, >= {n}) on {r.device}, "
                         f"got {out.dtype} {tuple(out.shape)} on {out.device}")
    if r.dtype != torch.int64:
        raise ShapeError(f"r must be int64, got {r.dtype}")
    if b == 0:
        return out
    region = out[: n_l * p].view(n_l, p, int(out.shape[1]))[:, :b, :n]
    if not _LITTLE_ENDIAN or k > 56:  # pragma: no cover - big-endian hosts; K > 56 has no int8 path
        for i, d in enumerate(balanced_digits(r & ((1 << k) - 1), k, 8)):
            region[i].copy_(d)
        return out
    t = torch.empty((b, n), dtype=torch.int64, device=r.device)  # contiguous whatever r's strides
    torch.add(r, _offset(k), out=t)  # canonical r < 2^56: no int64 overflow
    try:
        ru = region.view(torch.uint8)
        ru.copy_(t.view(torch.uint8).view(b, n, 8)[:, :, :n_l].permute(2, 0, 1))
        ru.bitwise_xor_(0x80)
    finally:
        t.zero_()
    return out


def combine_digit_planes(y: torch.Tensor, rows: int, p: int, n_l: int, k: int, m: int, inner: int) -> torch.Tensor:
    """``sum_i 256^i y_i mod 2^K`` for the stacked per-plane products ``y`` (``(n_l * p, >= m)``, int32 or int64).

    Returns a new contiguous int64 ``(rows, m)`` in ``[0, 2^K)`` (rows ``[0, rows)`` and columns ``[0, m)`` of
    each plane; the rest is padding). ``inner`` bounds the GEMM's inner dimension: ``|y_i| <= 2^14 * inner``.
    When ``sum_i |y_i| 256^i`` provably fits in int64 (K = 32 for any width, K = 40 for ``inner < 2^16``) the
    planes are summed with in-place ``add_(alpha=256^i)`` and masked once; otherwise each partial sum is
    reduced before it is shifted (Horner from the top plane), so no intermediate overflows. Either way the
    result is the unique canonical value, identical to :func:`pgw.core.ringmm._combine_digit_rows`.
    """
    mp = int(y.shape[1])
    yv = y.view(n_l, p, mp)
    out = torch.empty((rows, m), dtype=torch.int64, device=y.device)
    if rows == 0:
        return out
    fast = (1 << 15) * max(1, inner) * (1 << (8 * (n_l - 1))) < (1 << 63)  # 2x margin covers sum 256^i/256^(L-1)
    blk = rows if y.device.type != "cpu" else max(16, _COMBINE_BLOCK_BYTES // max(1, 8 * m))
    for r0 in range(0, rows, blk):
        r1 = min(rows, r0 + blk)
        a = out[r0:r1]
        if fast:
            a.copy_(yv[0, r0:r1, :m])
            for i in range(1, n_l):
                a.add_(yv[i, r0:r1, :m], alpha=1 << (8 * i))
            a.bitwise_and_((1 << k) - 1)
        else:
            a.copy_(yv[n_l - 1, r0:r1, :m])
            a.bitwise_and_((1 << max(0, k - 8 * (n_l - 1))) - 1)
            for i in range(n_l - 2, -1, -1):
                a.mul_(256)  # a < 2^(K - 8(i+1)): no overflow
                a.add_(yv[i, r0:r1, :m])
                a.bitwise_and_((1 << (k - 8 * i)) - 1)
    return out


def resolve_device(device: str | torch.device) -> torch.device:
    """``"auto"`` -> ``cuda`` when available, else ``cpu``; otherwise validate the device string."""
    if isinstance(device, str) and device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ConfigError(f"invalid device {device!r}") from exc
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise BackendUnavailableError(f"device {device!r} requested but CUDA is not available")
    if dev.type not in ("cpu", "cuda"):
        raise ConfigError(f"unsupported device type {dev.type!r}; use cpu or cuda")
    return dev


def resolve_backend(device: torch.device, backend: str = "auto", k: int | None = None) -> str:
    """Pick the concrete kernel for ``device``.

    ``auto`` on a CPU decides for the whole mask segment, not for the product alone:

    * ``cpu_native`` where the native kernel passed its probe, the ring fits it (``k``, the ring width, ``<= 32``;
      ``None``: not known yet) and it runs its AMX path: only that kernel computes a segment's check vectors inside
      the product's pass (:meth:`RingKernel.supports_checks`), so it wins the segment even where ``torch._int_mm``
      wins a timed product (measured live at 32B on a Sapphire Rapids: the product probe preferred ``cpu_int8`` by
      1.28x on one start, and its segments then took 10.4 s against 6.9 s). No product is timed in this case.
    * without AMX in the native kernel: ``cpu_native`` unless ``torch._int_mm`` is exact, fast
      (:func:`cpu_int8_fast`) and clearly faster on a factory-sized product (:func:`_native_beats_int8`, timed at
      the factory's thread count); else ``cpu_int8`` where that is exact and fast; else ``cpu_f64``.

    Raises:
        ConfigError: unknown backend name.
        BackendUnavailableError: backend incompatible with the device or not available.
    """
    if backend not in FACTORY_BACKENDS:
        raise ConfigError(f"unknown factory backend {backend!r}; choose one of {FACTORY_BACKENDS}")
    if backend == "auto" and device.type == "cpu":
        import os

        forced = os.environ.get(ENV_FACTORY_BACKEND, "").strip().lower()
        if forced and forced != "auto":
            if forced not in FACTORY_BACKENDS:
                raise ConfigError(f"{ENV_FACTORY_BACKEND}={forced!r}: choose one of {FACTORY_BACKENDS}")
            if forced == "cpu_native" and k is not None and k > 32:
                forced = "cpu_f64"  # the native kernel is modulo 2^32
            log.info("factory backend forced by %s: %s (%s)", ENV_FACTORY_BACKEND, forced, describe_backend(forced))
            backend = forced
    if backend == "auto":
        if device.type == "cuda":
            return "cuda_int8"
        native = (k is None or k <= 32) and native_ringmm_ok()
        if native and _native_isa() == "amx":
            log.info("factory backend: cpu_native (%s): chosen for the whole segment (the check vectors are "
                     "computed in its pass); no product was timed", describe_backend("cpu_native"))
            return "cpu_native"
        if cpu_int8_fast() and not (native and _native_beats_int8()):
            log.info("factory backend: cpu_int8 (%s)", describe_backend("cpu_int8"))
            return "cpu_int8"
        chosen = "cpu_native" if native else "cpu_f64"
        log.info("factory backend: %s (%s)", chosen, describe_backend(chosen))
        return chosen
    if backend == "cuda_int8" and device.type != "cuda":
        raise BackendUnavailableError("cuda_int8 needs a CUDA device")
    if backend in ("cpu_int8", "cpu_native", "cpu_f64", "cpu_f32") and device.type != "cpu":
        raise BackendUnavailableError(f"{backend} needs device 'cpu'")
    if backend == "cpu_int8" and not cpu_int8_available():
        raise BackendUnavailableError("cpu_int8 requested but torch._int_mm is not exact/available on this CPU")
    if backend == "cpu_native" and not native_ringmm_ok():
        raise BackendUnavailableError("cpu_native requested but pgw_pks.ringmm_wrap32 is unavailable, disabled "
                                      "or failed its exactness probe")
    return backend


def _native_ringmm() -> Any:
    """``pgw_pks`` with the plain-mask kernel ``ringmm_wrap32``, or ``None`` (not built, an older build, or
    ``PGW_NATIVE=0`` / ``PGW_RINGMM_NATIVE=0``)."""
    import os

    for var in ("PGW_NATIVE", "PGW_RINGMM_NATIVE"):
        if os.environ.get(var, "1").strip().lower() in ("0", "false", "no", "off"):
            return None
    try:
        import pgw_pks  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return None
    return pgw_pks if hasattr(pgw_pks, "ringmm_wrap32") else None


def _native_isa() -> str:
    """The instruction set the native plain-mask kernel runs with here (``PGW_RINGMM_ISA`` caps it); ``""`` if it
    is not available."""
    nat = _native_ringmm()
    if nat is None:
        return ""
    try:
        return str(nat.ringmm_isa("auto"))
    except Exception:  # pragma: no cover - defensive
        return ""


def _factory_threads() -> int:
    """The thread count the factory's kernels will run with: ``PGW_FACTORY_CPU_THREADS`` when the factory process
    was given one (it may not have applied it to torch yet when the backend is resolved), else torch's."""
    import os

    try:
        n = int(os.environ.get("PGW_FACTORY_CPU_THREADS", "0") or 0)
    except ValueError:
        n = 0
    return n if n > 0 else _vecmat_threads()


def _int_reference32(r: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """``r @ w.T mod 2^k`` (``k <= 32``) in exact int64 arithmetic: ``r mod 2^32 < 2^32`` times ``|w| <= 128`` is
    below ``2^39``, so sums over ``n < 2^23`` terms cannot overflow. NumPy integer matmul (no BLAS, no floats)."""
    rr = (r.astype(np.int64) & 0xFFFFFFFF)
    if r.shape[1] >= (1 << 23):  # pragma: no cover - the probe's shapes are small
        raise ShapeError("reference inner dimension too large")
    res: np.ndarray = (rr @ w.astype(np.int64).T) & ((1 << k) - 1)
    return res


@functools.cache
def native_ringmm_ok() -> bool:
    """True if ``pgw_pks.ringmm_wrap32`` exists, is enabled, and is bit-exact on this CPU (cached per process).

    The probe runs the ISA and thread count the factory uses (``auto``: ``PGW_RINGMM_ISA`` caps it) and checks:
    extreme operands (``r`` in ``{2^32 - 1, 2^31, 2^31 - 1, 2^16 - 1, 2^15, 2^15 - 1, -1}``, ``w`` all ``-128`` or
    all ``127``) against the closed form ``r w n mod 2^K``, over an odd inner dimension spanning several k blocks;
    random operands with odd shapes (row counts that are not multiples of the vector width, weight row counts that
    leave every tile remainder, more than one accumulator block) for ``K = 32`` and ``K = 27`` against exact int64
    sums; and identical results at one thread. ``native_ringmm_ok.cache_clear()`` re-probes.
    """
    nat = _native_ringmm()
    if nat is None:
        return False
    threads = max(2, _vecmat_threads())
    try:
        isa = str(nat.ringmm_isa("auto"))
        n_x = 4099  # odd, > 8 k blocks of 512
        for rv in ((1 << 32) - 1, 1 << 31, (1 << 31) - 1, (1 << 16) - 1, 1 << 15, (1 << 15) - 1, -1):
            for wv in (-128, 127):
                r = np.full((19, n_x), rv, dtype=np.int64)
                w = np.full((13, n_x), wv, dtype=np.int8)
                got = nat.ringmm_wrap32(r, w, 32, threads)
                want = (rv * wv * n_x) % (1 << 32)
                if got.dtype != np.int64 or got.shape != (19, 13) or not bool((got == want).all()):
                    log.warning("native plain-mask kernel (%s) is inexact on extreme inputs; not used", isa)
                    return False
        gen = np.random.default_rng(20261130)
        # the last shape has more rows of r than one pass of the AMX path takes with a 2 MiB L2
        for b, n, m in ((1, 1, 1), (37, 1029, 203), (17, 515, 31), (40, 64, 400), (530, 67, 45)):
            r = gen.integers(0, 1 << 32, (b, n), dtype=np.int64)
            w = gen.integers(-128, 128, (m, n), dtype=np.int64).astype(np.int8)
            w.flat[::5] = -128
            w.flat[1::7] = 127
            r.flat[::3] = (1 << 32) - 1
            for k in (32, 27):
                got = nat.ringmm_wrap32(r, w, k, threads)
                if not np.array_equal(got, _int_reference32(r, w, k)) or \
                        not np.array_equal(nat.ringmm_wrap32(r, w, k, 1), got):
                    log.warning("native plain-mask kernel (%s) mismatch on random inputs; not used", isa)
                    return False
        log.info("native plain-mask kernel ok (isa %s)", isa)
        return True
    except Exception as exc:
        log.warning("native plain-mask kernel failed its probe (%s: %s); not used", type(exc).__name__, exc)
        return False


def describe_backend(backend: str) -> str:
    """What ``backend`` runs on this host, for logs: the native kernel's instruction set (``cpu_native``), or the
    library behind the others."""
    if backend == "cpu_native":
        nat = _native_ringmm()
        if nat is None:
            return "pgw_pks.ringmm_wrap32 not available"
        return f"pgw_pks.ringmm_wrap32, isa {nat.ringmm_isa('auto')}"
    if backend in ("cpu_int8", "cuda_int8"):
        return "torch._int_mm digit GEMMs"
    return "float GEMMs (BLAS)"


#: The product :func:`_native_beats_int8` times: rows of ``r`` (a production segment's 128 slots) and a weight wide
#: enough to leave L2 (32 MiB: the 32B model's MLP weights are 141 MiB). A 256 x (4096 x 3584) probe used to pick
#: ``cpu_int8`` on AMX hosts where the native kernel was 1.8x faster at 32B shapes.
_GATE_SHAPE = (128, 8192, 4096)


#: ``cpu_int8`` replaces the native kernel only if it is this much faster on the gate's product.
_GATE_MARGIN = 1.25


@functools.cache
def _native_beats_int8() -> bool:
    """True if the native kernel computes a factory-shaped K32 product (:data:`_GATE_SHAPE`) faster than the
    ``cpu_int8`` digit GEMM path does (interleaved, best of several; cached per process). Both are exact, so this
    only picks the faster one, and ``cpu_int8`` must win clearly (:data:`_GATE_MARGIN`): with AMX on both sides the
    two are within noise of each other at 12 threads on a 32-vCPU Granite Rapids (three starts chose differently
    with a 10% margin), but the native kernel keeps scaling with threads and with 256 rows per pass where
    ``torch._int_mm`` falls off (1563 against 1316 GMAC/s at 24 threads; 1148 against 659 at 256 rows).
    Measured: an exact ``torch._int_mm`` without AMX
    (oneDNN AVX-VNNI) is 1.3-1.7x slower than the native kernel; with AMX on both sides the native kernel is 2-3x
    faster (4-vCPU Sapphire Rapids, 7B and 32B shapes, 1 and 4 threads)."""
    import time

    rows, m, n = _GATE_SHAPE
    gen = torch.Generator().manual_seed(11)
    w = torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=gen)
    r = torch.randint(0, 1 << 32, (rows, n), dtype=torch.int64, generator=gen)
    ring = RingParams(32, 8)
    nat, i8 = RingKernel(w, "cpu_native"), RingKernel(w, "cpu_int8")

    def once(kern: RingKernel) -> float:
        t0 = time.perf_counter()
        kern.matmul(r, ring).zero_()
        return time.perf_counter() - t0

    before, threads = torch.get_num_threads(), _factory_threads()
    if threads != before:
        torch.set_num_threads(threads)  # time what the factory will run
    try:
        once(nat), once(i8)
        t_nat = t_i8 = float("inf")
        for _ in range(5):
            t_nat, t_i8 = min(t_nat, once(nat)), min(t_i8, once(i8))
    finally:
        if threads != before:
            torch.set_num_threads(before)
    faster = t_nat < _GATE_MARGIN * t_i8
    gmac = rows * m * n / 1e9
    log.info("plain-mask K32 product (%d rows, %d x %d weight, %d threads): native (%s) %.1f ms = %.0f GMAC/s, "
             "cpu_int8 %.1f ms = %.0f GMAC/s: using %s", rows, m, n, threads, describe_backend("cpu_native"),
             t_nat * 1e3, gmac / t_nat, t_i8 * 1e3, gmac / t_i8, "cpu_native" if faster else "cpu_int8")
    return faster


@dataclass
class RingKernel:
    """``W8 r mod 2^K`` for one device-resident weight.

    Cheap to construct (no weight copies unless CUDA needs padding to multiples of 8). One instance
    is created per linear per segment; it is valid as long as ``w8`` is.

    Args:
        w8: int8 ``(m, n)`` weight already on the target device.
        backend: Concrete backend from :func:`resolve_backend`.
    """

    w8: torch.Tensor
    backend: str
    _w: torch.Tensor | None = field(init=False, default=None, repr=False)
    _fallback: PreparedWeight | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.w8.dtype != torch.int8 or self.w8.ndim != 2:
            raise ShapeError(f"weight must be 2-D int8, got {self.w8.dtype} {tuple(self.w8.shape)}")
        m, n = self.w8.shape
        if self.backend == "cuda_int8":
            mp, np_ = -(-m // _CUDA_ALIGN) * _CUDA_ALIGN, -(-n // _CUDA_ALIGN) * _CUDA_ALIGN
            if (mp, np_) == (m, n) and self.w8.is_contiguous():
                self._w = self.w8
            else:
                w = torch.zeros((mp, np_), dtype=torch.int8, device=self.w8.device)
                w[:m, :n] = self.w8
                self._w = w
        elif self.backend in ("cpu_int8", "cpu_native"):
            if self.w8.device.type != "cpu":
                raise ConfigError(f"{self.backend} needs a CPU weight, got one on {self.w8.device}")
            self._w = self.w8 if self.w8.is_contiguous() else self.w8.contiguous()
        elif self.backend in ("cpu_f64", "cpu_f32"):
            self._fallback = PreparedWeight(self.w8, device="cpu", backend=self.backend, cache_float=True)  # type: ignore[arg-type]
        else:
            raise ConfigError(f"RingKernel needs a concrete backend, got {self.backend!r}")

    @property
    def out_features(self) -> int:
        """``m``."""
        return int(self.w8.shape[0])

    @property
    def in_features(self) -> int:
        """``n``."""
        return int(self.w8.shape[1])

    def supports_out(self, params: RingParams) -> bool:
        """True if :meth:`matmul` (and :meth:`matmul_checks`) can write the product into a caller's buffer: the
        native kernel with ``K <= 32`` and a build that has ``ringmm_wrap32_into``."""
        if self.backend != "cpu_native" or params.k > 32:
            return False
        nat = _native_ringmm()
        return nat is not None and hasattr(nat, "ringmm_wrap32_into")

    def _check_out(self, out: torch.Tensor, rows: int) -> None:
        if out.dtype != torch.int64 or tuple(out.shape) != (rows, self.out_features) or out.device.type != "cpu" \
                or not out.is_contiguous():
            raise ShapeError(f"out must be a contiguous int64 CPU tensor ({rows}, {self.out_features}), got "
                             f"{out.dtype} {tuple(out.shape)} on {out.device}")

    def matmul(self, r: torch.Tensor, params: RingParams, out: torch.Tensor | None = None) -> torch.Tensor:
        """Return ``r @ W8^T mod 2^K`` (int64 ``(B, m)``) on the weight's device.

        Args:
            r: int64 ``(B, n)`` ring elements on any device (moved to the weight's device).
            params: Ring parameters.
            out: Optional contiguous int64 CPU ``(B, m)`` tensor the product is written into and that is returned
                (every element is overwritten; needs :meth:`supports_out`): a caller that reuses its buffers pays
                no allocation and no page faults for the result. On an error its contents are undefined (the
                caller zeroes it).
        """
        if r.ndim != 2 or r.shape[1] != self.in_features:
            raise ShapeError(f"r must be (B, {self.in_features}), got {tuple(r.shape)}")
        if r.dtype != torch.int64:
            raise ShapeError(f"r must be int64, got {r.dtype}")
        b = int(r.shape[0])
        if out is not None:
            if not self.supports_out(params):
                raise BackendUnavailableError("an output buffer needs the native kernel (K <= 32) with "
                                              "ringmm_wrap32_into")
            self._check_out(out, b)
        if b == 0:
            return torch.zeros((0, self.out_features), dtype=torch.int64, device=self.w8.device)
        if self.backend == "cpu_native":
            return self._mm_native(r, params, out)
        if self._fallback is not None:
            return self._fallback.matmul(r.to("cpu"), params)
        assert self._w is not None
        dev = self._w.device
        k = params.k
        if k % 8 != 0 or not 8 <= k <= 56:
            raise ConfigError(f"ring width must be a multiple of 8 in [8, 56], got {k}")
        # digit planes straight into the (padded on CUDA) GEMM operand; same operand and result as
        # int8_ring_matmul on a zero-padded copy of r
        p, np_ = self.plane_shape(b)
        n_l = k // 8
        alloc = torch.empty if (p, np_) == (b, self.in_features) else torch.zeros
        d8 = alloc((n_l * p, np_), dtype=torch.int8, device=dev)
        x = r if r.device == dev else r.to(dev, non_blocking=True)
        try:
            ring_digit_planes(x, k, d8, p)
            return self._gemm_planes(d8, b, p, np_, params)
        finally:
            d8.zero_()
            if x is not r:
                x.zero_()  # device copy of r (stream-ordered after the GEMM)

    def _mm_native(self, r: torch.Tensor, params: RingParams, out: torch.Tensor | None = None) -> torch.Tensor:
        """``cpu_native``: ``pgw_pks.ringmm_wrap32`` for ``K <= 32`` (threads: torch's intra-op threads), else the
        float64 path (built on first use). Same canonical integers as every other backend."""
        k = params.k
        if k > 32:
            if self._fallback is None:
                self._fallback = PreparedWeight(self.w8, device="cpu", backend="cpu_f64", cache_float=True)
            return self._fallback.matmul(r.to("cpu"), params)
        nat = _native_ringmm()
        if nat is None:  # disabled after the backend was resolved
            raise BackendUnavailableError("cpu_native: pgw_pks.ringmm_wrap32 is not available")
        assert self._w is not None
        x = r if r.device.type == "cpu" and r.is_contiguous() else r.to("cpu").contiguous()
        try:
            if out is not None:
                nat.ringmm_wrap32_into(x.numpy(), self._w.numpy(), k, out.numpy(), _vecmat_threads())
                return out
            res = nat.ringmm_wrap32(x.numpy(), self._w.numpy(), k, _vecmat_threads())
        finally:
            if x is not r:
                x.zero_()  # our contiguous copy of r
        return torch.from_numpy(res)

    __call__ = matmul

    #: Most check rows one :meth:`matmul_checks` call takes.
    MAX_CHECK_ROWS = 16

    def supports_checks(self, params: RingParams) -> bool:
        """True if :meth:`matmul_checks` is available and switched on: the native kernel's AMX path (``K <= 32``).

        On by default with a build whose kernel computes the check rows on AMX tiles from the weight block it has
        just packed for the product (``pgw_pks`` with ``vecmat_exact32``: the same build): the block is in cache, so
        the check vectors cost no read of the weight and 5-10% of the product's CPU time (measured at 32B shapes,
        128 rows, 1 and 4 threads on a Sapphire Rapids: product 17 core-seconds per mask slot segment, with the
        check rows 19; a pass of their own costs 5-6 more, the two passes of the earlier kernels 7-9).
        ``PGW_FACTORY_FUSED_CHECKS=0`` switches it off (the check vectors then take a pass of their own);
        ``=1`` forces it on with an older build, whose fused pass was no gain."""
        import os

        if self.backend != "cpu_native" or params.k > 32:
            return False
        nat = _native_ringmm()
        if nat is None or not hasattr(nat, "ringmm_wrap32_checks") or str(nat.ringmm_isa("auto")) != "amx":
            return False
        want = os.environ.get("PGW_FACTORY_FUSED_CHECKS", "").strip().lower()
        if want in ("0", "false", "no", "off"):
            return False
        if want in ("1", "true", "yes", "on"):
            return True
        return hasattr(nat, "vecmat_exact32")  # the build with the tile check rows

    def matmul_checks(self, r: torch.Tensor, params: RingParams, limbs: np.ndarray,
                      out: torch.Tensor | None = None) -> tuple[torch.Tensor, np.ndarray]:
        """:meth:`matmul` and, in the same pass over the weight, ``sums = limbs @ W8`` for the int32 ``(cl, m)``
        check rows ``limbs`` (``cl <=`` :attr:`MAX_CHECK_ROWS`): int64 ``(cl, n)``, right modulo ``2^32`` for any
        row and the exact integer for rows with ``0 <= limb <= 2^16``.

        The factory's check vectors (``u W8`` of a segment, ``v W8`` of the private self-check) cost one more read
        of the whole weight when computed alone, and that read is bound by memory (measured: 9-13 GB/s on one
        thread); here they are computed from the weight block the product has just packed, while it is in cache,
        with their own tile products (``tdpbusd`` on the transposed block: not the product's instructions or
        accumulators, so a fault in one does not repeat in the other). Needs :meth:`supports_checks`. ``out``: as
        for :meth:`matmul`.
        """
        if not self.supports_checks(params):
            raise BackendUnavailableError("matmul_checks needs the native kernel's AMX path and K <= 32")
        if r.ndim != 2 or r.shape[1] != self.in_features or r.dtype != torch.int64 or r.shape[0] == 0:
            raise ShapeError(f"r must be a non-empty int64 (B, {self.in_features}), got {r.dtype} {tuple(r.shape)}")
        if limbs.dtype != np.int32 or limbs.ndim != 2 or limbs.shape[1] != self.out_features \
                or not 1 <= limbs.shape[0] <= self.MAX_CHECK_ROWS:
            raise ShapeError(f"check rows must be int32 (1..{self.MAX_CHECK_ROWS}, {self.out_features}), got "
                             f"{limbs.dtype} {limbs.shape}")
        nat = _native_ringmm()
        assert nat is not None and self._w is not None
        if out is not None:
            if not hasattr(nat, "ringmm_wrap32_checks_into"):
                raise BackendUnavailableError("an output buffer needs a build with ringmm_wrap32_checks_into")
            self._check_out(out, int(r.shape[0]))
        x = r if r.device.type == "cpu" and r.is_contiguous() else r.to("cpu").contiguous()
        try:
            if out is not None:
                sums = nat.ringmm_wrap32_checks_into(x.numpy(), self._w.numpy(), params.k,
                                                     np.ascontiguousarray(limbs), out.numpy(), _vecmat_threads())
                return out, sums
            res, sums = nat.ringmm_wrap32_checks(x.numpy(), self._w.numpy(), params.k, np.ascontiguousarray(limbs),
                                                 _vecmat_threads())
        finally:
            if x is not r:
                x.zero_()
        return torch.from_numpy(res), sums

    @property
    def supports_planes(self) -> bool:
        """True if :meth:`matmul_planes` is available (the int8 digit-GEMM backends)."""
        return self.backend in ("cuda_int8", "cpu_int8")

    def plane_shape(self, rows: int) -> tuple[int, int]:
        """``(P, NP)``: padded rows and inner dimension of one digit plane for a batch of ``rows``.

        The stacked operand of :meth:`matmul_planes` is int8 ``(ceil(K/8) * P, NP)``, zero outside the
        ``rows x n`` block of each plane: the same operand :meth:`matmul` builds from ``r`` (on CUDA rows
        are padded to at least 32 and a multiple of 8, columns to the padded weight).
        """
        if not self.supports_planes:
            raise ConfigError(f"digit-plane GEMM needs an int8 backend, not {self.backend}")
        assert self._w is not None
        if self.backend == "cuda_int8":
            return max(_CUDA_MIN_ROWS, -(-rows // 8) * 8), int(self._w.shape[1])
        return rows, self.in_features

    def matmul_planes(self, d8: torch.Tensor, rows: int, params: RingParams) -> torch.Tensor:
        """``r @ W8^T mod 2^K`` (int64 ``(rows, m)`` on the weight's device) from the digit planes of ``r``.

        ``d8`` is the stacked balanced base-256 digit operand of :meth:`plane_shape` (built on the device
        by :class:`pgw.factory.gpu_prng.DeviceRingStream`, so ``r`` never crosses the host bus). Bit-identical
        to :meth:`matmul` on the same ``r`` and to :func:`pgw.core.ringmm.int8_ring_matmul` (whose second half
        it is, with the combine of :func:`combine_digit_planes`). The digit products are zeroed after they are
        combined.
        """
        if not self.supports_planes:
            raise ConfigError(f"digit-plane GEMM needs an int8 backend, not {self.backend}")
        assert self._w is not None
        n_l = -(-params.k // 8)
        p, np_ = self.plane_shape(rows)
        if d8.dtype != torch.int8 or tuple(d8.shape) != (n_l * p, np_) or d8.device != self._w.device:
            raise ShapeError(f"digit planes must be int8 {(n_l * p, np_)} on {self._w.device}, got {d8.dtype} "
                             f"{tuple(d8.shape)} on {d8.device}")
        if rows == 0:
            return torch.zeros((0, self.out_features), dtype=torch.int64, device=self._w.device)
        return self._gemm_planes(d8, rows, p, np_, params)

    def _gemm_planes(self, d8: torch.Tensor, rows: int, p: int, np_: int, params: RingParams) -> torch.Tensor:
        assert self._w is not None
        n_l = -(-params.k // 8)
        # one exact int32 GEMM when the inner dimension allows it (no int64 copy of the products)
        y = torch._int_mm(d8, self._w.t()) if np_ <= int_mm_max_inner(d8.device) else int8_digit_gemm(d8, self._w)
        try:
            return combine_digit_planes(y, rows, p, n_l, params.k, self.out_features, np_)
        finally:
            y.zero_()


def _vecmat_digit_bits(inner: int, k: int) -> int:
    """Widest balanced digit with ``2^(b-1) * 128 * inner <= 2^52``, balanced across limbs."""
    b = 53 - 7 - max(1, math.ceil(math.log2(max(2, inner))))
    b = max(8, min(b, k))
    limbs = -(-k // b)
    return -(-k // limbs)


def ring_vecmat(
    u: torch.Tensor, w8: torch.Tensor, params: RingParams, *,
    method: Literal["auto", "int8", "f64", "kernel"] = "auto",
) -> torch.Tensor:
    """Freivalds precomputation ``u @ W8 mod 2^K`` on ``w8``'s device.

    Args:
        u: int64 ``(c, m)`` check vectors (any device; moved to ``w8``'s device).
        w8: int8 ``(m, n)`` weight.
        params: Ring parameters.
        method: ``auto`` (CUDA: ``kernel``; CPUs: int8 where it is exact and fast, else float64), ``int8``,
            ``f64`` or ``kernel`` (the factory's own digit-plane GEMM, :class:`RingKernel`, on a transposed copy of
            ``W8``: ``cuda_int8`` on a GPU, ``cpu_int8`` on a CPU; the same exact kernel as ``W8 r``, instead of
            float64 GEMMs that run at 1/32-1/64 rate on T4/L4/A10G-class GPUs).

    Returns:
        int64 ``(c, n)`` in ``[0, 2^K)`` on the CPU.

    On a CPU with ``K <= 32`` and ``pgw_pks`` built, ``auto`` runs the native kernel (``vecmat_wrap32``: wrapping
    32-bit sums, the weight read once per 16-row block) for ``c <= 4`` vectors, or for any ``c`` where the int8
    GEMMs are not fast: at one thread on AMX it is 1.5-4.5x the int8 digit GEMMs at ``c = 1-2`` and about even at
    ``c = 8-14``; on hosts without fast int8 GEMMs it replaces the float64 path. Else,
    on CPUs with an exact ``torch._int_mm`` this uses int8 digit GEMMs. Otherwise it splits ``u``
    into wide balanced digits and multiplying row chunks of ``W8`` in
    float64 so every partial sum is an integer below ``2^53`` (exact on any BLAS); only one chunk
    (at most 128 MiB) of float weight exists at a time.
    """
    if u.ndim != 2 or w8.ndim != 2 or u.shape[1] != w8.shape[0]:
        raise ShapeError(f"u must be (c, {w8.shape[0]}), got {tuple(u.shape)}")
    c, m = u.shape
    n = int(w8.shape[1])
    k = params.k
    mask = params.mask
    dev = w8.device
    if c == 0:
        return torch.zeros((0, n), dtype=torch.int64)
    if method not in ("auto", "int8", "f64", "kernel"):
        raise ConfigError(f"unknown vecmat method {method!r}")
    if (method == "kernel" or (method == "auto" and dev.type == "cuda")) and k % 8 == 0 and 8 <= k <= 56:
        backend = "cuda_int8" if dev.type == "cuda" else "cpu_int8"
        if backend == "cpu_int8" and not cpu_int8_available():
            raise BackendUnavailableError("kernel vecmat on a CPU needs an exact torch._int_mm")
        # u @ W8 = u @ (W8^T)^T: the kernel computes x @ weight^T for weight = W8^T (n, m)
        wt = w8.t().contiguous()
        try:
            dev_out = RingKernel(wt, backend).matmul(u.to(torch.int64), params)
            out = dev_out.cpu()
            if dev_out.device.type != "cpu":
                dev_out.zero_()
            return out
        finally:
            del wt
    if method == "kernel":
        raise ConfigError(f"kernel vecmat needs K a multiple of 8 in [8, 56], got {k}")
    # the native kernel for few vectors (the segment's check vectors), or wherever the int8 GEMMs are not fast;
    # many vectors (the 14 private self-check vectors) on AMX: torch's int8 GEMM is as fast at one thread
    native_ok = c <= 4 or not cpu_int8_fast()
    if method == "auto" and dev.type == "cpu" and k <= 32 and w8.dtype == torch.int8 and native_ok:
        nat = _native_vecmat()
        if nat is not None:
            # u W8 mod 2^32 in wrapping 32-bit lanes (pgw_pks.vecmat_wrap32), then mod 2^K (2^K divides 2^32):
            # the same canonical integers as the paths below (tests/factory/test_vecmat_native.py)
            import numpy as np

            u32 = np.ascontiguousarray((u.to(torch.int64) & 0xFFFFFFFF).numpy().astype(np.uint32))
            try:
                out32 = nat.vecmat_wrap32(u32, np.ascontiguousarray(w8.numpy()), _vecmat_threads())
            finally:
                u32.fill(0)
            res = torch.from_numpy(out32.astype(np.int64) & mask)
            out32.fill(0)
            return res
    if method == "int8" and not (dev.type == "cpu" and cpu_int8_available()):
        raise BackendUnavailableError("int8 vecmat needs a CPU with an exact torch._int_mm")
    if method == "int8" or (method == "auto" and dev.type == "cpu" and cpu_int8_fast()):
        # u @ W8 == int8 digit GEMMs against the transposed view (no copy): ~4x faster than float64
        return int8_ring_matmul(u.to(torch.int64), w8.t(), k)
    rows = max(1, min(m, _VECMAT_CHUNK_ELEMS // max(1, n)))
    bits = _vecmat_digit_bits(rows, k)
    # split on the weight's device (no host round trip of the digits)
    digits = [d.to(torch.float64) for d in balanced_digits(u.to(dev, torch.int64) & mask, k, bits)]
    acc = torch.zeros((c, n), dtype=torch.int64, device=dev)
    for r0 in range(0, m, rows):
        r1 = min(m, r0 + rows)
        wf = w8[r0:r1].to(torch.float64)
        for i, d in enumerate(digits):
            y = torch.round(d[:, r0:r1] @ wf).to(torch.int64)
            acc = (acc + _shift_mod(y, bits * i, k)) & mask
        del wf
    return acc.cpu()


def _native_vecmat() -> Any:
    """``pgw_pks`` with the factory's check-vector kernels (``vecmat_wrap32``, ``vecmat_p31``), or ``None``
    (not built, or ``PGW_NATIVE=0`` / ``PGW_VECMAT_NATIVE=0``)."""
    import os

    for var in ("PGW_NATIVE", "PGW_VECMAT_NATIVE"):
        if os.environ.get(var, "1").strip().lower() in ("0", "false", "no", "off"):
            return None
    try:
        import pgw_pks  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return None
    if not (hasattr(pgw_pks, "vecmat_wrap32") and hasattr(pgw_pks, "vecmat_p31")):
        return None
    return pgw_pks


def _native_exact_vecmat() -> Any:
    """``pgw_pks`` with the one-pass check-vector kernel ``vecmat_exact32`` where it can run (AMX-INT8 on Linux), or
    ``None`` (not built, an older build, no AMX, or ``PGW_NATIVE=0`` / ``PGW_VECMAT_NATIVE=0`` /
    ``PGW_VECMAT_AMX=0``)."""
    import os

    if os.environ.get("PGW_VECMAT_AMX", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    nat = _native_vecmat()
    if nat is None or not hasattr(nat, "vecmat_exact32"):
        return None
    try:
        return nat if nat.vecmat_exact32_available() else None
    except Exception:  # pragma: no cover - defensive
        return None


@functools.cache
def _exact_vecmat_probe() -> bool:
    """``pgw_pks.vecmat_exact32`` is bit-exact on this CPU (cached per process): extreme operands (every byte of
    the vectors ``0xFF``, the weight all ``-128`` or all ``127``) over more weight rows than one flush of the int32
    sums, and random operands with odd shapes (rows and columns that are not multiples of 64, more than four
    vectors) against exact int64 sums, at several thread counts."""
    nat = _native_vecmat()
    if nat is None or not hasattr(nat, "vecmat_exact32"):
        return False
    try:
        if not nat.vecmat_exact32_available():
            return False
        m_x, n_x = 64 * 512 + 131, 77
        for wv in (-128, 127):
            x = np.full((2, m_x), 0xFFFFFFFF, dtype=np.uint32)
            w = np.full((m_x, n_x), wv, dtype=np.int8)
            got = nat.vecmat_exact32(x, w, 2)
            if got.dtype != np.int64 or got.shape != (2, n_x) or not bool((got == 0xFFFFFFFF * wv * m_x).all()):
                log.warning("native check-vector kernel (amx) is inexact on extreme inputs; not used")
                return False
        gen = np.random.default_rng(20261201)
        for c, m, n in ((1, 1, 1), (3, 203, 1029), (5, 515, 131), (9, 64, 64), (2, 4097, 67)):
            x = gen.integers(0, 1 << 32, (c, m), dtype=np.uint64).astype(np.uint32)
            w = gen.integers(-128, 128, (m, n), dtype=np.int64).astype(np.int8)
            w.flat[::5] = -128
            x.flat[::3] = 0xFFFFFFFF
            want = x.astype(np.int64) @ w.astype(np.int64)  # < 2^32 * 2^7 * m: exact in int64
            for threads in (1, 3):
                if not np.array_equal(nat.vecmat_exact32(x, w, threads), want):
                    log.warning("native check-vector kernel (amx) mismatch on random inputs; not used")
                    return False
        log.info("native check-vector kernel ok (amx, one pass)")
        return True
    except Exception as exc:
        log.warning("native check-vector kernel failed its probe (%s: %s); not used", type(exc).__name__, exc)
        return False


def check_path(backend: str, params: RingParams) -> str:
    """How a local CPU factory with ``backend`` computes a segment's check vectors: ``"fused"`` (inside the
    product's pass), ``"one-pass"`` (one AMX pass of their own per linear) or ``"separate"`` (one pass per kind of
    vector). What :class:`pgw.factory.generator.MaskGenerator` logs at start; the generator decides per linear with
    the same tests."""
    if backend == "cpu_native" and RingKernel(torch.zeros((1, 1), dtype=torch.int8), backend).supports_checks(params):
        return "fused"
    if backend.startswith("cpu") and params.k <= 32 and exact_vecmat_ok():
        return "one-pass"
    return "separate"


def exact_vecmat_ok() -> bool:
    """True if :func:`exact_vecmat` is available: the native one-pass kernel exists, is switched on, runs on this
    CPU (AMX) and passed its exactness probe."""
    return _native_exact_vecmat() is not None and _exact_vecmat_probe()


def exact_vecmat(x: np.ndarray, w8: torch.Tensor) -> np.ndarray:
    """``x @ W8`` as exact integers: int64 ``(c, n)`` for ``x`` uint32 ``(c, m)`` and the int8 CPU weight ``(m, n)``
    (``m < 2^23``, so that every sum is below ``2^62``).

    All of a linear's check vectors in one pass over the weight (``pgw_pks.vecmat_exact32``, AMX tiles: the vectors
    are read as their bytes, the weight is transposed 64 rows x 64 columns at a time; threads split the weight
    rows). The factory takes ``u W8 mod p`` (prime-field vectors), ``u W8 mod 2^K`` (ring vectors) and the private
    self-check's ``v W8 mod 2^K`` from these integers: the same values as :func:`prime_vecmat` and
    :func:`ring_vecmat` give, which read the weight once each. Needs :func:`exact_vecmat_ok`.
    """
    nat = _native_exact_vecmat()
    if nat is None or not _exact_vecmat_probe():
        raise BackendUnavailableError("exact_vecmat needs pgw_pks.vecmat_exact32 (AMX)")
    if x.dtype != np.uint32 or x.ndim != 2 or w8.ndim != 2 or x.shape[1] != w8.shape[0]:
        raise ShapeError(f"check vectors must be uint32 (c, {w8.shape[0]}), got {x.dtype} {x.shape}")
    if w8.dtype != torch.int8 or w8.device.type != "cpu":
        raise ShapeError("exact_vecmat needs an int8 CPU weight")
    out: np.ndarray = nat.vecmat_exact32(np.ascontiguousarray(x), np.ascontiguousarray(w8.numpy()),
                                         _vecmat_threads())
    return out


def _vecmat_threads() -> int:
    """Threads of the native check-vector kernels: torch's intra-op threads (the factory caps them)."""
    return max(1, int(torch.get_num_threads()))


def prime_vecmat(u: torch.Tensor, w8: torch.Tensor) -> torch.Tensor:
    """:func:`pgw.core.freivalds.prime_precompute` (``u W8 mod p``, ``p = 2^31 - 1``, int64 ``(c, n)``): natively
    (``pgw_pks.vecmat_p31``: exact integer sums, no float copy of ``W8``) on a CPU weight, else the float64
    reference. Same integers (``tests/factory/test_vecmat_native.py``)."""
    from pgw.core.freivalds import P31, prime_precompute

    nat = _native_vecmat()
    if nat is None or w8.device.type != "cpu" or w8.dtype != torch.int8 or u.ndim != 2 or w8.ndim != 2:
        return prime_precompute(u, w8)
    if u.shape[1] != w8.shape[0]:
        raise ShapeError(f"check vectors must be (c, {w8.shape[0]}), got {tuple(u.shape)}")
    import numpy as np

    uu = np.ascontiguousarray(u.to(torch.int64).numpy().astype(np.uint64))
    try:
        if uu.size and int(np.max(uu)) >= P31:
            raise ShapeError("prime-field check vectors must be in [0, 2^31 - 1)")
        out = nat.vecmat_p31(uu, np.ascontiguousarray(w8.numpy()), _vecmat_threads())
    finally:
        uu.fill(0)
    res = torch.from_numpy(out.astype(np.int64))
    out.fill(0)
    return res
