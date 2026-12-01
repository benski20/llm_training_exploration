"""Kernel microbench: min microseconds of each native per-trip kernel at one width."""
import sys
import time

import numpy as np
import pgw_fast as f  # PYTHONPATH=src

print(f.__file__)
k, a, cap = 32, 12, 27
p31 = (1 << 31) - 1
rng = np.random.default_rng(0)


def tmin(fn, reps=400):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return round(best * 1e6, 1)


for n, m in ((3584, 4608), (18944, 3584), (3584, 37888), (5120, 7168), (27648, 5120), (5120, 55296), (5120, 152064)):
    x = rng.standard_normal((1, n)).astype(np.float32)
    wn = float(0.3 * 127 * np.sqrt(n))
    rkey = bytearray(rng.integers(0, 256, 32, dtype=np.uint8).tobytes())
    uw = rng.integers(0, p31, (1, n), dtype=np.uint64).astype(np.uint32)
    u = rng.integers(0, p31, (1, m), dtype=np.uint64).astype(np.uint32)
    r = f.mask_rows_with_key(rkey, n, k, 0, 1)
    buf = np.empty(n * 4, np.uint8)
    sx = np.empty(1)
    rhs = np.empty((1, 1), np.uint64)
    y = rng.integers(0, 256, m * 4, dtype=np.uint8).tobytes()
    wrp = rng.integers(0, 256, 4 * m * 4, dtype=np.uint8).tobytes()
    scale = np.full(m, 1e-3, np.float32)
    out = np.empty((1, m), np.float32)
    res = {
        "r": tmin(lambda: f.mask_rows_with_key(rkey, n, k, 0, 1)),
        "prep_nocheck": tmin(lambda: f.trip_prepare_into(x, r, k, a, cap, wn, buf, sx, None, None, None, 1)),
        "prep_p31": tmin(lambda: f.trip_prepare_into(x, r, k, a, cap, wn, buf, sx, None, uw, rhs, 1, field=p31)),
    }
    wr = f.unpack_rows_u32(wrp, 0, 1, m, k)
    # y must pass the range check: y = wr (difference 0)
    y0 = np.asarray(wr, dtype=np.uint32).tobytes()
    f.trip_prepare_into(x, r, k, a, cap, wn, buf, sx, None, uw, rhs, 1, field=p31)

    def fin():
        f.trip_finish_into(y0, wr, sx, scale, None, k, 1 << 40, out, threads=1)

    def prime():
        try:
            f.trip_prime_output(y0, wr, u, rhs, k, 1 << cap)
        except Exception as e:  # noqa: BLE001
            return e

    res["unpack_wr"] = tmin(lambda: f.unpack_rows_u32(wrp, 0, 1, m, k))
    res["prime_out"] = tmin(prime)
    res["finish"] = tmin(lambda: (wr.__setitem__(slice(None), 0) if False else None, fin()))
    print(n, m, res, file=sys.stderr)
