"""The AVX-512 row kernel of the trip prepare (``pgw_fast.trip_quant512``; K = 32 capped rings with A <= 16, one
or two candidate widths, no ``x_hat`` output): payload bytes, scales and the prime input half are those of the
generic kernel on Gaussian, spiky, constant, zero, tie-heavy and overflowing rows at many widths, for one and
several rows, with and without the check; errors are the same and zero the outputs alike."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pgw.core import native

pytestmark = pytest.mark.skipif(not native.native_available("trip_quant512", "trip_prepare_into"),
                                reason="pgw_fast without the AVX-512 row kernel switch")

P31 = (1 << 31) - 1


def _rows(rng: np.random.Generator, kind: str, rows: int, n: int) -> np.ndarray:
    if kind == "gauss":
        x = rng.standard_normal((rows, n))
    elif kind == "spike":
        x = rng.standard_normal((rows, n)) * 1e-3
        x[np.arange(rows), rng.integers(0, n, rows)] = 50.0
    elif kind == "const":
        x = np.full((rows, n), -0.75)
    elif kind == "zero":
        x = np.zeros((rows, n))
    elif kind == "ties":  # multiples of amax / (2 qmax): quotients on exact half-integers
        x = rng.integers(-4095, 4096, (rows, n)).astype(np.float64) / 4094.0
        x[:, 0] = 1.0
    elif kind == "tiny":
        x = rng.standard_normal((rows, n)) * 1e-30
    else:
        x = rng.standard_normal((rows, n)) * rng.choice([1e-6, 1.0, 1e6], (rows, 1))
    return np.ascontiguousarray(x, dtype=np.float32)


def _prepare(f: Any, x: np.ndarray, r: np.ndarray, a: int, cap: int, wn: float, uw: np.ndarray | None) -> Any:
    rows, n = x.shape
    buf = np.full(rows * n * 4, 0xAB, np.uint8)
    sx = np.full(rows, -1.0)
    rhs = np.full((rows, 1), 7, np.uint64) if uw is not None else None
    try:
        if uw is None:
            f.trip_prepare_into(x, r, 32, a, cap, wn, buf, sx, None, None, None, 1)
        else:
            f.trip_prepare_into(x, r, 32, a, cap, wn, buf, sx, None, uw, rhs, 1, field=P31)
        err = None
    except Exception as exc:  # noqa: BLE001 - the error type and text are compared
        err = (type(exc).__name__, str(exc))
    return buf.tobytes(), sx.tobytes(), None if rhs is None else rhs.tobytes(), err


@pytest.mark.parametrize("n", [1, 7, 8, 15, 16, 17, 33, 257, 3584, 5120, 27648])
def test_same_bits_as_the_generic_kernel(n: int) -> None:
    f = native.fast
    was = f.trip_quant512()
    rng = np.random.default_rng(n)
    hit = 0
    try:
        for kind in ("gauss", "spike", "const", "zero", "ties", "tiny", "mixed"):
            for rows in (1, 3):
                for a, cap, frac in ((12, 27, 0.3), (12, 27, 3.0), (12, 27, 0.01), (8, 20, 0.3), (16, 27, 0.3),
                                     (12, 12, 0.3), (12, 27, 300.0)):
                    x = _rows(rng, kind, rows, n)
                    r = rng.integers(0, 1 << 32, (rows, n), dtype=np.int64)
                    uw = rng.integers(0, P31, (1, n), dtype=np.uint64).astype(np.uint32)
                    wn = float(frac * 127 * np.sqrt(n))
                    for check in (None, uw):
                        f.trip_quant512(False)
                        ref = _prepare(f, x, r, a, cap, wn, check)
                        f.trip_quant512(True)
                        got = _prepare(f, x, r, a, cap, wn, check)
                        assert got == ref, (kind, rows, a, cap, frac, check is not None)
                        hit += ref[3] is None
    finally:
        f.trip_quant512(was)
    assert hit > 20  # most cases prepare (the others compare the error and the zeroed outputs)


def test_non_finite_rows_fail_alike() -> None:
    f = native.fast
    was = f.trip_quant512()
    rng = np.random.default_rng(1)
    try:
        for bad in (np.inf, -np.inf, np.nan):
            x = _rows(rng, "gauss", 2, 64)
            x[1, 5] = bad
            r = rng.integers(0, 1 << 32, (2, 64), dtype=np.int64)
            f.trip_quant512(False)
            ref = _prepare(f, x, r, 12, 27, 300.0, None)
            f.trip_quant512(True)
            assert _prepare(f, x, r, 12, 27, 300.0, None) == ref and ref[3] is not None
    finally:
        f.trip_quant512(was)
