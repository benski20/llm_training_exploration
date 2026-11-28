"""Exact NTT-based ring products for the customer side of the encrypted mask factory.

The customer computes two products by the small ternary secret ``S`` (``lwe.secret_matrix``: the
block-negacyclic ``dim x 256`` matrix of ``rank`` secret polynomials, groups concatenated along
columns):

* encrypt, the pad ``A[:n] @ S mod 2^64`` (``A`` the public matrix, ``n x dim`` 64-bit words, given as
  8 int8 byte planes or as uint64);
* decrypt, the correction ``H @ S mod 2^64`` (``H = W8 A`` the hint, ``m x dim``, stored as 6 byte planes
  holding bytes 1..6, i.e. ``first_byte=1``, with byte 0 treated as zero).

The dense path (:mod:`pgw.hemask.fastmm`, :func:`pgw.hemask.lwe.matmul_mod64`) multiplies by ``S``
as a matrix: ``dim * 256`` int8 MACs per row and byte plane. Here each row is a sum of ``rank``
negacyclic products in ``Z[X]/(X^256 + 1)``, computed exactly with NTTs over three ~2^29 primes and
CRT (native crate ``rust/pgw-ntt``, module ``pgw_ntt``), then reduced mod ``2^64``: the result is the
dense result **bit for bit** (``tests/hemask/test_ntt.py``). The wire and the provider are unchanged.

Exactness: an output coefficient is ``sum +- a * s`` with ``|a| < 2^b`` (``b = 64`` for ``A``, ``56`` for the
hint) and ``sum |s| = L1(S)`` (``<= 256 rank`` for a ternary secret), so ``|Z| <= (2^b - 1) L1``. CRT with a
centred last digit recovers every ``|Z| <= HALF = p0 p1 (p2 - 1) / 2 ~ 2^86``; at rank 16 the bound is
``2^76``. Every call checks the exact condition (:func:`exact`) and falls back to the dense product if
it fails (it cannot for the protocol's parameters).

Functions with the dense signatures (drop-in, fall back to the dense path when the native module is
missing, ``PGW_NTT=0`` / ``PGW_NATIVE=0``, or ``small`` is not a block-negacyclic secret matrix):

* :func:`big_planes_mm_small` (same as :func:`pgw.hemask.fastmm.big_planes_mm_small`);
* :func:`matmul_mod64` (same as :func:`pgw.hemask.lwe.matmul_mod64`; NTT for ``small_left=False``).

For operands reused across calls, :class:`TransformedOperand` keeps the forward NTTs (12 bytes per
coefficient instead of 8 for ``A``): the public matrix (every linear multiplies a prefix ``A[:n]``),
or a hint held in NTT form.

Threads: ``PGW_NTT_THREADS=n`` fixes the worker threads per call (``0``: all cores). Unset, the cores
are shared among the NTT calls in flight (``cores // calls``, at least 1), so the factory backend's
pipelined encrypt and decrypt do not oversubscribe a small host.

Secret hygiene: the compact secret copies this module makes (``secrets_of`` inside the wrappers, the
int64 temporary of :func:`exact`) are zeroed before they are dropped; the native side zeroes its
copies and the transformed secrets on drop.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from pgw.core.errors import ConfigError
from pgw.hemask.fastmm import big_planes_mm_small as _dense_planes_mm_small
from pgw.hemask.lwe import matmul_mod64 as _dense_matmul_mod64

__all__ = [
    "DEGREE",
    "TransformedOperand",
    "available",
    "big_planes_mm_small",
    "decrypt_available",
    "decrypt_into",
    "exact",
    "info",
    "matmul_mod64",
    "secrets_of",
]

DEGREE = 256
_OFF = ("0", "false", "no", "off")


def _load() -> Any:
    if os.environ.get("PGW_NATIVE", "1").strip().lower() in _OFF:
        return None
    if os.environ.get("PGW_NTT", "1").strip().lower() in _OFF:
        return None
    try:
        import pgw_ntt  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return None
    return pgw_ntt


#: The loaded ``pgw_ntt`` module, or ``None`` (dense path).
native: Any = _load()


def available() -> bool:
    """True when the native NTT module is loaded (and not disabled)."""
    return native is not None


def info() -> dict[str, Any]:
    """Primes, CRT range and instruction set of the native module (``{}`` without it)."""
    if native is None:
        return {}
    d = dict(native.info())
    d["half"] = int(d["half"])
    return d


def _cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


_inflight = 0
_inflight_lock = threading.Lock()


@contextmanager
def _threads() -> Iterator[int]:
    """Worker threads for one native call: ``PGW_NTT_THREADS`` if set (``0``: all cores), else the
    cores shared among the NTT calls in flight (counting this one)."""
    global _inflight
    raw = os.environ.get("PGW_NTT_THREADS", "").strip()
    if raw:
        try:
            yield max(0, int(raw))
        except ValueError:
            yield 0
        return
    with _inflight_lock:
        _inflight += 1
        n = max(1, _cores() // _inflight)
    try:
        yield n
    finally:
        with _inflight_lock:
            _inflight -= 1


def _isa() -> str:
    return os.environ.get("PGW_NTT_ISA", "auto")


def secrets_of(small: np.ndarray) -> np.ndarray | None:
    """The ``(G, rank, 256)`` int8 secret polynomials of a block-negacyclic matrix ``small``
    (``rank*256 x G*256``, :func:`pgw.hemask.lwe.secret_matrix` blocks concatenated along columns), or
    ``None`` if ``small`` does not have exactly that structure (or the native module is missing)."""
    if native is None:
        return None
    s = np.asarray(small)
    if s.ndim != 2 or s.size == 0 or s.shape[0] % DEGREE or s.shape[1] % DEGREE:
        return None
    copy = None  # a converted copy of the secret matrix, zeroed below
    if s.dtype != np.int8:
        if not np.issubdtype(s.dtype, np.integer) or int(s.max()) > 127 or int(s.min()) < -127:
            return None
        s = copy = s.astype(np.int8)
    elif not s.flags.c_contiguous:
        s = copy = np.ascontiguousarray(s)
    try:
        out: np.ndarray | None = native.extract_secrets(s)
    finally:
        if copy is not None:
            copy.fill(0)
    return out


def exact(big_bits: int, secrets: np.ndarray) -> bool:
    """True when products of a big operand below ``2^big_bits`` with ``secrets`` are exact
    (``(2^big_bits - 1) * max_g L1(s_g) <= HALF``; checked again natively on every call)."""
    if native is None:
        return False
    t = secrets.astype(np.int64)
    try:
        np.abs(t, out=t)
        sums: np.ndarray = t.reshape(secrets.shape[0], -1).sum(1)
        l1 = int(sums.max())
    finally:
        t.fill(0)
    return bool(native.exact_for(int(big_bits), l1))


def big_planes_mm_small(
    planes: np.ndarray, small: np.ndarray, *, block_rows: int = 2048, first_byte: int | None = None
) -> np.ndarray:
    """``U @ S mod 2^64`` with ``U`` as byte planes ``(rows, P, k)``; same contract and bits as
    :func:`pgw.hemask.fastmm.big_planes_mm_small` (planes hold bytes ``first_byte .. first_byte+P-1``,
    default ``8 - P``; missing bytes count as zero)."""
    _rows, npl, k = planes.shape
    first = 8 - npl if first_byte is None else first_byte
    from pgw.hemask.fastmm import engine

    # A gateway GPU runs the dense byte-plane GEMM far faster than the CPU NTT: leave the product to it.
    on_cpu = engine() != "cuda"
    shapes_ok = 1 <= npl <= 8 and 0 <= first and first + npl <= 8 and np.asarray(small).shape[0] == k
    if on_cpu and native is not None and shapes_ok:
        sec = secrets_of(small)
        if sec is not None:
            try:
                if exact(8 * (first + npl), sec):
                    p = planes if planes.dtype == np.int8 else np.asarray(planes).view(np.int8)
                    with _threads() as nt:
                        out: np.ndarray = native.mm_planes(np.ascontiguousarray(p), sec, first, nt, _isa())
                    return out
            finally:
                sec.fill(0)
    return _dense_planes_mm_small(planes, small, block_rows=block_rows, first_byte=first_byte)


def matmul_mod64(
    small: np.ndarray, big: np.ndarray, *, small_left: bool = True, fast: bool | None = None
) -> np.ndarray:
    """Exact ``small @ big`` (or ``big @ small``) mod ``2^64``; same contract and bits as
    :func:`pgw.hemask.lwe.matmul_mod64`. ``big @ S`` for a block-negacyclic secret ``S`` uses NTTs;
    everything else (weights times ``A`` for the hint build) goes to the dense path."""
    if native is not None and not small_left:
        b = np.asarray(big)
        if b.ndim == 2 and b.shape[1] == np.asarray(small).shape[0]:
            sec = secrets_of(small)
            if sec is not None:
                try:
                    if exact(64, sec):
                        with _threads() as nt:
                            out: np.ndarray = native.mm_u64(np.ascontiguousarray(b, dtype=np.uint64), sec, nt, _isa())
                        return out
                finally:
                    sec.fill(0)
    return _dense_matmul_mod64(small, big, small_left=small_left, fast=fast)


def decrypt_available() -> bool:
    """True when the loaded native module has the fused decryption (:func:`decrypt_into`)."""
    return native is not None and hasattr(native, "decrypt_planes")


def decrypt_into(
    big: np.ndarray | TransformedOperand,
    secrets: np.ndarray,
    ys: list[np.ndarray],
    slots: np.ndarray,
    delta_bits: int,
    k: int,
    out: np.ndarray,
    *,
    first_byte: int = 1,
    row_base: int = 0,
) -> None:
    """Fused decryption ``out[slots[c], row_base + i] = ((y[row_base + i, c] - (H S)[i, c] + 2^(delta-1)) >> delta)
    & (2^k - 1)`` for every hint row ``i`` of ``big`` and every reply column ``c`` with ``slots[c] >= 0``.

    ``big`` is the hint as byte planes ``(rows, P, dim)`` (bytes ``first_byte ..``) or a
    :class:`TransformedOperand` of it (then ``row_base`` must be 0); ``secrets`` ``(G, rank, 256)`` int8;
    ``ys`` the provider replies ``(m, cols_i)`` uint64 whose columns concatenate to ``G * 256``;
    ``out`` ``(slots_total, m)`` int64. The correction ``H S`` is exact (same CRT bound as
    :func:`big_planes_mm_small`, checked natively) and never leaves native scratch memory, which is
    wiped. Same bits as ``HEMaskBackend``'s dense decryption (``tests/hemask/test_he_decrypt.py``).
    """
    if not decrypt_available():
        raise ConfigError("pgw_ntt with the fused decryption is not available (python rust/tools/build_ntt.py)")
    sec = np.ascontiguousarray(secrets, dtype=np.int8)
    ys = [np.ascontiguousarray(y, dtype=np.uint64) for y in ys]
    sl = np.ascontiguousarray(slots, dtype=np.int64)
    try:
        with _threads() as nt:
            if isinstance(big, TransformedOperand):
                if row_base:
                    raise ConfigError("a transformed hint covers its whole linear (row_base must be 0)")
                big._h.decrypt(sec, ys, sl, int(delta_bits), int(k), out, None, nt, _isa())
            else:
                p = big if big.dtype == np.int8 else np.asarray(big).view(np.int8)
                native.decrypt_planes(np.ascontiguousarray(p), int(first_byte), sec, ys, sl, int(row_base),
                                      int(delta_bits), int(k), out,
                                      nt, _isa())
    finally:
        if not np.may_share_memory(sec, secrets):
            sec.fill(0)


class TransformedOperand:
    """A big operand in NTT form (residues mod the three primes, forward-transformed), for operands
    multiplied by many secrets: the public matrix ``A`` (shared by all linears as prefixes ``A[:n]``
    and by all groups) or a hint kept in NTT form. ``12 * rows * dim`` bytes (rows padded to 16).

    ``mm(small, rows=n)`` equals ``big_planes_mm_small(planes[:n], small)`` (or
    ``matmul_mod64(small, a[:n], small_left=False)``) bit for bit.
    """

    def __init__(self, handle: Any):
        self._h = handle

    @classmethod
    def from_u64(cls, big: np.ndarray) -> TransformedOperand:
        if native is None:
            raise ConfigError("pgw_ntt is not available (build it with rust/tools/build_ntt.py)")
        with _threads() as nt:
            return cls(native.Transformed.from_u64(np.ascontiguousarray(big, dtype=np.uint64), nt, _isa()))

    @classmethod
    def from_planes(cls, planes: np.ndarray, first_byte: int | None = None) -> TransformedOperand:
        if native is None:
            raise ConfigError("pgw_ntt is not available (build it with rust/tools/build_ntt.py)")
        first = 8 - planes.shape[1] if first_byte is None else first_byte
        p = planes if planes.dtype == np.int8 else np.asarray(planes).view(np.int8)
        with _threads() as nt:
            return cls(native.Transformed.from_planes(np.ascontiguousarray(p), first, nt, _isa()))

    @property
    def rows(self) -> int:
        return int(self._h.rows)

    @property
    def rank(self) -> int:
        return int(self._h.rank)

    @property
    def nbytes(self) -> int:
        return int(self._h.nbytes)

    def mm_secrets(self, secrets: np.ndarray, rows: int | None = None) -> np.ndarray:
        """``U[:rows] @ S mod 2^64`` for secrets ``(G, rank, 256)`` int8."""
        if not exact(int(self._h.big_bits), secrets):
            raise ConfigError("secret too large for an exact NTT product")
        s = np.ascontiguousarray(secrets, dtype=np.int8)
        try:
            with _threads() as nt:
                out: np.ndarray = self._h.mm(s, rows, nt, _isa())
        finally:
            if not np.may_share_memory(s, secrets):  # only a copy made here, never the caller's array
                s.fill(0)
        return out

    def mm(self, small: np.ndarray, rows: int | None = None) -> np.ndarray:
        """``U[:rows] @ small mod 2^64`` for a block-negacyclic secret matrix ``small``."""
        sec = secrets_of(small)
        if sec is None:
            raise ConfigError("small is not a block-negacyclic secret matrix (lwe.secret_matrix)")
        try:
            return self.mm_secrets(sec, rows)
        finally:
            sec.fill(0)
