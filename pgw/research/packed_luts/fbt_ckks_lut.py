#!/usr/bin/env python3
"""CKKS-based functional bootstrapping of an arbitrary integer LUT (Alexandru-Kim-Polyakov, CRYPTO'25) in OpenFHE.

Port of ``ArbitraryLUT`` in OpenFHE's ``src/pke/examples/functional-bootstrapping-ckks.cpp`` (v1.6.1). The input is
a coefficient-encoded RLWE (BFV-like) ciphertext of ``numSlots`` integers mod ``PInput``; it is converted to CKKS
(a modulus switch), CoeffsToSlots, exp(2 pi i x / P), a trigonometric Hermite series of the LUT, SlotsToCoeffs, and
converted back to RLWE mod ``POutput``. The output is exact (an integer LUT), and the LUT **also refreshes** the
ciphertext: it is a bootstrap, so a long pipeline of LUTs needs no other bootstrapping.

    OMP_NUM_THREADS=1 python fbt_ckks_lut.py --pin 256 --pout 256 --q 47 --bigq 47 --scale 32 --logn 12 --slots 4096

``--secure`` sets HEStd_128_classic (ring dimension chosen by OpenFHE) instead of the example's HEStd_NotSet
with a fixed small ring; only secure runs are quoted as costs in the review.

The function is a signed SiLU table in the input/output bit widths (wrapped mod POutput). Prints JSON: timings of
each stage, amortised time per value, exactness over all values.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np


def _log2_modulus(cc) -> float:
    """log2 of the CKKS modulus Q (product of the RNS primes; a float overflows, so sum the logs)."""
    try:
        ep = cc.GetCryptoParameters().GetElementParams()
        return round(sum(math.log2(int(str(q.GetModulus()))) for q in ep.GetParams()), 1)
    except Exception:  # noqa: BLE001 - not exposed in every binding version
        return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", type=int, default=256)
    ap.add_argument("--pout", type=int, default=256)
    ap.add_argument("--q", type=int, default=47, help="log2 of the RLWE modulus Q after mod switch")
    ap.add_argument("--bigq", type=int, default=47, help="log2 of Bigq (CKKS scaling ~ Bigq)")
    ap.add_argument("--qinit", type=int, default=60)
    ap.add_argument("--scale", type=int, default=32, help="Hermite coefficient down-scaling (scaleTHI); 0 = auto")
    ap.add_argument("--order", type=int, default=1)
    ap.add_argument("--slots", type=int, default=4096, help="number of RLWE values (= ring dim for full packing)")
    ap.add_argument("--logn", type=int, default=12)
    ap.add_argument("--secure", action="store_true")
    ap.add_argument("--lvlb", type=int, nargs=2, default=[3, 3])
    ap.add_argument("--func", choices=["silu", "identity", "rsqrt"], default="silu")
    ap.add_argument("--params-only", action="store_true", help="print the secure ring and modulus, no keys")
    ap.add_argument("--dnum", type=int, default=3, help="key-switching decomposition number")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import openfhe as o

    PIn, POut = a.pin, a.pout
    bin_in, bin_out = int(math.log2(PIn)), int(math.log2(POut))

    def func(x: int) -> int:
        xs = x - PIn if x >= PIn // 2 else x  # signed input
        if a.func == "identity":
            v = xs
        elif a.func == "rsqrt":  # unsigned input: rint(2^(bout-1) / sqrt(1 + x))
            v = int(round((POut // 2 - 1) / math.sqrt(1 + x)))
        else:
            sc_in = float(1 << max(bin_in - 4, 0))
            sc_out = float(1 << max(bin_out - 4, 0))
            f = xs / sc_in
            v = int(round(f / (1.0 + math.exp(-f)) * sc_out))
        return v % POut

    t0 = time.perf_counter()
    if a.scale == 0:  # auto: smallest power of two bounding the unscaled coefficients
        c1 = o.GetHermiteTrigCoefficients(func, PIn, a.order, 1)
        a.scale = 1 << max(0, math.ceil(math.log2(max(abs(c) for c in c1))))
    coeffs = o.GetHermiteTrigCoefficients(func, PIn, a.order, a.scale)
    t_coeffs = time.perf_counter() - t0

    ring = 1 << a.logn
    numSlots = a.slots
    flagSP = numSlots <= ring // 2
    numSlotsCKKS = numSlots if flagSP else numSlots // 2
    Bigq = 1 << a.bigq
    Q = 1 << a.q
    QInit = 1 << a.qinit
    dcrtBits = a.bigq  # Bigq.GetMSB() - 1 in the C++ example
    skd = o.SecretKeyDist.SPARSE_ENCAPSULATED
    lvlb = list(a.lvlb)

    p = o.CCParamsCKKSRNS()
    p.SetSecretKeyDist(skd)
    if a.secure:
        p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
    else:
        p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
        p.SetRingDim(ring)
    p.SetScalingModSize(dcrtBits)
    p.SetScalingTechnique(o.ScalingTechnique.FLEXIBLEAUTO)
    p.SetFirstModSize(dcrtBits)
    p.SetNumLargeDigits(a.dnum)
    p.SetBatchSize(numSlotsCKKS)
    depth = o.CryptoContext.GetFBTDepth(lvlb, coeffs, PIn, a.order, skd)
    p.SetMultiplicativeDepth(depth)
    cc = o.GenCryptoContext(p)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE, o.FHE):
        cc.Enable(f)
    N = cc.GetRingDimension()
    logq = _log2_modulus(cc)
    if a.params_only:
        print(json.dumps({"pin_bits": bin_in, "secure": a.secure, "N": N, "depth": depth, "log2_Q": logq,
                          "dnum": a.dnum, "lvlb": lvlb, "bigq_bits": a.bigq}))
        return
    if a.secure and N != ring:
        # with a chosen ring, full packing needs numSlots == N; re-derive the packing
        raise SystemExit(json.dumps({"error": "secure ring differs", "N": N, "requested": ring,
                                     "log2_Q": logq, "depth": depth}))

    t0 = time.perf_counter()
    kp = cc.KeyGen()
    cc.EvalFBTSetup(coeffs, numSlotsCKKS, PIn, POut, Bigq, kp.publicKey, [0, 0], lvlb, 0, 0, a.order)
    cc.EvalBootstrapKeyGen(kp.secretKey, numSlotsCKKS)
    cc.EvalMultKeyGen(kp.secretKey)
    t_setup = time.perf_counter() - t0

    rng = np.random.default_rng(3)
    x = rng.integers(0, PIn, size=numSlots)
    x[: min(PIn, numSlots)] = np.arange(min(PIn, numSlots))
    xl = [int(v) for v in x]

    ep = o.SchemeletRLWEMP.GetElementParams(kp.secretKey, depth)
    t0 = time.perf_counter()
    ct_rlwe = o.SchemeletRLWEMP.EncryptCoeff(xl, QInit, PIn, kp.secretKey, ep)
    o.SchemeletRLWEMP.ModSwitch(ct_rlwe, Q, QInit)
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    ctxt = o.SchemeletRLWEMP.ConvertRLWEToCKKS(cc, ct_rlwe, kp.publicKey, Bigq, numSlotsCKKS, depth)
    t_conv_in = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = cc.EvalFBT(ctxt, coeffs, bin_in, ep.GetModulus(), a.scale, 0, a.order)
    t_fbt = time.perf_counter() - t0
    t0 = time.perf_counter()
    polys = o.SchemeletRLWEMP.ConvertCKKSToRLWE(out, Q)
    t_conv_out = time.perf_counter() - t0
    got = o.SchemeletRLWEMP.DecryptCoeff(polys, Q, POut, kp.secretKey, ep, numSlotsCKKS, numSlots)

    want = np.array([func(v) for v in xl]) % POut
    gotm = np.array(got[:numSlots], dtype=np.int64) % POut
    ok = int((gotm == want).sum())
    t_lut = t_conv_in + t_fbt + t_conv_out
    rec = {
        "bench": "fbt_ckks_lut", "func": a.func, "pin_bits": bin_in, "pout_bits": bin_out, "N": N,
        "values": numSlots, "secure": a.secure, "depth": depth, "log2_Qckks": logq,
        "q_bits": a.q, "bigq_bits": a.bigq, "scaleTHI": a.scale, "order": a.order, "lvlb": lvlb,
        "s_setup_keys": round(t_setup, 2), "s_encrypt": round(t_enc, 3), "s_convert_in": round(t_conv_in, 3),
        "s_fbt": round(t_fbt, 3), "s_convert_out": round(t_conv_out, 3), "s_lut_total": round(t_lut, 3),
        "amortised_ms_per_value": round(1e3 * t_lut / numSlots, 4), "exact_values": ok,
        "all_exact": ok == numSlots, "s_coeffs": round(t_coeffs, 3),
        "threads": os.environ.get("OMP_NUM_THREADS", "default"),
    }
    print(json.dumps(rec, indent=1))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
