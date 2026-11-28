#!/usr/bin/env python3
"""Plain CKKS bootstrapping time in OpenFHE at a given ring (CPU), to scale the measured functional-bootstrapping
times to GPUs by the published GPU bootstrapping times (the ratio FBT / plain bootstrap is the portable number).

    OMP_NUM_THREADS=1 python ckks_boot.py --logn 12 --lvlb 3 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logn", type=int, default=12)
    ap.add_argument("--lvlb", type=int, nargs=2, default=[3, 3])
    ap.add_argument("--after", type=int, default=10, help="levels left after bootstrapping")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import openfhe as o

    p = o.CCParamsCKKSRNS()
    p.SetSecretKeyDist(o.SecretKeyDist.SPARSE_ENCAPSULATED)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    p.SetRingDim(1 << a.logn)
    p.SetScalingModSize(50)
    p.SetFirstModSize(60)
    p.SetScalingTechnique(o.ScalingTechnique.FLEXIBLEAUTO)
    p.SetNumLargeDigits(3)
    slots = (1 << a.logn) // 2
    p.SetBatchSize(slots)
    depth = a.after + o.FHECKKSRNS.GetBootstrapDepth(a.lvlb, o.SecretKeyDist.SPARSE_ENCAPSULATED) \
        if hasattr(o, "FHECKKSRNS") else a.after + o.CryptoContext.GetBootstrapDepth(a.lvlb, o.SecretKeyDist.SPARSE_ENCAPSULATED)
    p.SetMultiplicativeDepth(depth)
    cc = o.GenCryptoContext(p)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE, o.FHE):
        cc.Enable(f)
    cc.EvalBootstrapSetup(a.lvlb, [0, 0], slots)
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)
    cc.EvalBootstrapKeyGen(kp.secretKey, slots)
    x = [0.5 * math.sin(i) for i in range(slots)]
    ct = cc.Encrypt(kp.publicKey, cc.MakeCKKSPackedPlaintext(x, 1, depth - 1))
    t0 = time.perf_counter()
    out = cc.EvalBootstrap(ct)
    dt = time.perf_counter() - t0
    pt = cc.Decrypt(kp.secretKey, out); pt.SetLength(slots)
    err = max(abs(u - v) for u, v in zip(pt.GetRealPackedValue(), x))
    rec = {"bench": "ckks_boot", "N": cc.GetRingDimension(), "slots": slots, "depth": depth, "lvlb": a.lvlb,
           "s_boot": round(dt, 3), "max_abs_err": err, "bits": round(-math.log2(err), 1),
           "levels_after": out.GetLevel(), "threads": os.environ.get("OMP_NUM_THREADS", "default")}
    print(json.dumps(rec, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
