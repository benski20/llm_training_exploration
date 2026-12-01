"""Float kernel microbench at 32B / 7B shapes: SiLU gate, add + RMSNorm, attention over the KV cache (one row)."""
import sys
import time

import numpy as np
import pgw_fast as f  # PYTHONPATH=src

rng = np.random.default_rng(0)


def tmin(fn, reps=200):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t)
    return round(best * 1e6, 1)


for name, hidden, inter, nh, kvh, hd in (("7b", 3584, 18944, 28, 4, 128), ("32b", 5120, 27648, 40, 8, 128)):
    gu = rng.standard_normal((1, 2 * inter)).astype(np.float32)
    out = np.empty((1, inter), np.float32)
    h = rng.standard_normal((1, hidden)).astype(np.float32)
    y = rng.standard_normal((1, hidden)).astype(np.float32)
    w = np.ones(hidden, np.float32)
    ho = np.empty((1, hidden), np.float32)
    o = np.empty((1, hidden), np.float32)
    res = {"silu": tmin(lambda: f.float_silu_mul(gu, out)),
           "add_rms": tmin(lambda: f.float_add_rms_norm(h, y, w, 1e-6, ho, o))}
    for ctx in (64, 128, 256, 512, 1024, 2048):
        layers = 4  # distinct layers so the caches see a token's stride (cold-ish K/V)
        kc = rng.standard_normal((layers, ctx + 8, kvh, hd)).astype(np.float32)
        vc = rng.standard_normal((layers, ctx + 8, kvh, hd)).astype(np.float32)
        yq = rng.standard_normal((1, (nh + 2 * kvh) * hd)).astype(np.float32)
        cos = rng.standard_normal((1, hd)).astype(np.float32)
        sin = rng.standard_normal((1, hd)).astype(np.float32)
        ao = np.empty((1, nh * hd), np.float32)
        for th in (1, 2, 3, 4):
            k = [0]

            def att():
                k[0] = (k[0] + 1) % layers
                f.float_rope_attend(yq, cos, sin, kc, vc, k[0], ctx, nh, 0.088, ao, th, 0)

            res[f"attn_ctx{ctx}_t{th}"] = tmin(att, 60)
    print(name, res, file=sys.stderr)
