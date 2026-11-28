#!/usr/bin/env python3
"""Per-operation times of OpenFHE BGV/BFV/CKKS at a given ring and depth (CPU): the unit costs the LUT and
linear-layer extrapolations use. Prints JSON.

    OMP_NUM_THREADS=4 python op_microbench.py --scheme bgv --logn 15 --depth 10
"""

from __future__ import annotations

import argparse
import json
import os
import time


def timeit(fn, reps: int) -> float:
    fn()
    s = time.perf_counter()
    for _ in range(reps):
        fn()
    return 1e3 * (time.perf_counter() - s) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["bfv", "bgv", "ckks"], default="bgv")
    ap.add_argument("--logn", type=int, default=15)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--t", type=int, default=65537)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import openfhe as o

    if a.scheme == "ckks":
        p = o.CCParamsCKKSRNS(); p.SetScalingModSize(50); p.SetFirstModSize(60)
    else:
        p = o.CCParamsBFVRNS() if a.scheme == "bfv" else o.CCParamsBGVRNS()
        p.SetPlaintextModulus(a.t)
    p.SetMultiplicativeDepth(a.depth)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
    p.SetRingDim(1 << a.logn)
    cc = o.GenCryptoContext(p)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE):
        cc.Enable(f)
    kp = cc.KeyGen(); cc.EvalMultKeyGen(kp.secretKey); cc.EvalRotateKeyGen(kp.secretKey, [1])
    N = cc.GetRingDimension()
    slots = N // 2 if a.scheme == "ckks" else N
    enc = (lambda v: cc.MakeCKKSPackedPlaintext(v)) if a.scheme == "ckks" else (lambda v: cc.MakePackedPlaintext(v))
    vals = [float(i % 7) for i in range(slots)] if a.scheme == "ckks" else [i % 7 for i in range(slots)]
    x = cc.Encrypt(kp.publicKey, enc(vals))
    y = cc.Encrypt(kp.publicKey, enc(vals))
    pt = enc(vals)
    r = {
        "scheme": a.scheme, "N": N, "slots": slots, "depth": a.depth,
        "threads": os.environ.get("OMP_NUM_THREADS", "default"),
        "ms_add": timeit(lambda: cc.EvalAdd(x, y), a.reps * 4),
        "ms_mult_ct_pt": timeit(lambda: cc.EvalMult(x, pt), a.reps),
        "ms_mult_ct_ct_relin": timeit(lambda: cc.EvalMult(x, y), a.reps),
        "ms_rotate": timeit(lambda: cc.EvalRotate(x, 1), a.reps),
        "ms_encode": timeit(lambda: enc(vals), a.reps),
    }
    try:
        r["log2_q"] = round(__import__("math").log2(cc.GetModulus()), 1)
    except Exception:  # noqa: BLE001
        pass
    if a.scheme == "ckks":
        r["ms_mult_scalar"] = timeit(lambda: cc.EvalMult(x, 3.0), a.reps * 4)
    print(json.dumps(r))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(r, fh, indent=1)


if __name__ == "__main__":
    main()
