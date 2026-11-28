#!/usr/bin/env python3
"""Exact b-bit lookup table on every slot of a packed BFV/BGV ciphertext (OpenFHE, CPU), by interpolation.

Any function f on the b-bit signed domain D = [-2^(b-1), 2^(b-1)) with values in Z_t is *exactly* a polynomial
of degree |D| - 1 = 2^b - 1 over Z_t (t prime, t > 2^b; D is embedded in Z_t). We interpolate it on D only (not on
all of Z_t, which would need degree t - 1), and evaluate it with Paterson-Stockmeyer:

* baby powers x^1 .. x^k (k = 2^ceil(b/2)), depth log2 k, k - 1 ciphertext products;
* inner polynomials q_j(x) = sum_i c_{jk+i} x^i: k * m plaintext-scalar products (m = 2^b / k blocks);
* giant step: a balanced tree over y = x^k, m - 1 ciphertext products plus log2 m squarings.

So 2^b - 1 degree costs about 2 sqrt(2^b) ciphertext products and 2^b scalar products, depth about b.

Run (from anywhere, with the scratch venv that has the ``openfhe`` wheel, Python 3.12):

    OMP_NUM_THREADS=4 python bfv_ps_lut.py --bits 8 --scheme bgv --json out.json

Outputs a JSON record: parameters, op counts, time per op class, total, amortised per slot, exactness over all
slots. Nothing here is estimated; the extrapolation is in ``../reviews/consumer_packed_luts_numbers.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time

import numpy as np


def silu_table(bits: int, t: int, in_scale: float, out_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Domain (signed ints) and f values mod t: f(x) = rint(silu(x / in_scale) * out_scale)."""
    lo = -(1 << (bits - 1))
    xs = np.arange(lo, -lo, dtype=np.int64)
    xf = xs / in_scale
    ys = np.rint(xf / (1.0 + np.exp(-xf)) * out_scale).astype(np.int64)
    return xs, ys % t


def interpolate_mod(xs: np.ndarray, ys: np.ndarray, t: int) -> np.ndarray:
    """Monomial coefficients (low to high) of the unique degree < n polynomial through (xs, ys) over Z_t.

    Newton divided differences then conversion to the monomial basis; O(n^2) vectorised, exact in int64
    (operands < t < 2^31)."""
    n = len(xs)
    x = xs % t
    dd = ys.copy() % t
    for j in range(1, n):
        num = (dd[j:] - dd[j - 1:-1]) % t
        den = (x[j:] - x[:n - j]) % t
        inv = np.array([pow(int(d), t - 2, t) for d in den], dtype=np.int64) if n <= 512 else _inv_vec(den, t)
        dd[j:] = (num * inv) % t
    # monomial form: p(x) = dd0 + (x - x0)(dd1 + (x - x1)(dd2 + ...))
    coeffs = np.zeros(n, dtype=np.int64)
    coeffs[0] = dd[n - 1]
    deg = 0
    for j in range(n - 2, -1, -1):
        # coeffs <- coeffs * (x - x_j) + dd_j
        shifted = np.zeros(n, dtype=np.int64)
        shifted[1:deg + 2] = coeffs[:deg + 1]
        coeffs = (shifted - x[j] * coeffs) % t
        coeffs[0] = (coeffs[0] + dd[j]) % t
        deg += 1
    return coeffs


def _inv_vec(a: np.ndarray, t: int) -> np.ndarray:
    """Modular inverses by Fermat with vectorised square-and-multiply (t prime)."""
    res = np.ones_like(a)
    base = a % t
    e = t - 2
    while e:
        if e & 1:
            res = (res * base) % t
        base = (base * base) % t
        e >>= 1
    return res


def horner_mod(coeffs: np.ndarray, x: np.ndarray, t: int) -> np.ndarray:
    acc = np.zeros_like(x)
    for c in coeffs[::-1]:
        acc = (acc * x + c) % t
    return acc


class Counter:
    def __init__(self) -> None:
        self.n = {"ct_ct": 0, "ct_pt": 0, "add": 0}
        self.s = {"ct_ct": 0.0, "ct_pt": 0.0, "add": 0.0, "encode": 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--scheme", choices=["bfv", "bgv"], default="bgv")
    ap.add_argument("--t", type=int, default=65537)
    ap.add_argument("--logn", type=int, default=0, help="0 = let OpenFHE choose for 128-bit security")
    ap.add_argument("--depth", type=int, default=0, help="0 = bits + 2")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    import openfhe as o

    t, bits = args.t, args.bits
    xs, ys = silu_table(bits, t, in_scale=float(1 << (bits - 4)), out_scale=float(1 << (bits - 4)))
    t0 = time.perf_counter()
    coeffs = interpolate_mod(xs, ys, t)
    t_interp = time.perf_counter() - t0
    assert np.array_equal(horner_mod(coeffs, xs % t, t), ys), "interpolation check failed"
    n = len(coeffs)
    k = 1 << math.ceil(bits / 2)
    m = n // k
    depth = args.depth or (bits + 2)

    p = o.CCParamsBFVRNS() if args.scheme == "bfv" else o.CCParamsBGVRNS()
    p.SetPlaintextModulus(t)
    p.SetMultiplicativeDepth(depth)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
    if args.logn:
        p.SetRingDim(1 << args.logn)
    cc = o.GenCryptoContext(p)
    for f in (o.PKE, o.KEYSWITCH, o.LEVELEDSHE, o.ADVANCEDSHE):
        cc.Enable(f)
    N = cc.GetRingDimension()
    slots = N  # t = 1 mod 2N gives N slots
    kp = cc.KeyGen()
    cc.EvalMultKeyGen(kp.secretKey)

    rng = np.random.default_rng(1)
    xin = rng.integers(xs[0], xs[-1] + 1, size=slots)
    xin[: len(xs)] = xs[: min(len(xs), slots)]  # every domain point at least once when it fits
    ct = cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([int(v) for v in xin]))

    C = Counter()

    def mul(a, b):
        s = time.perf_counter(); r = cc.EvalMult(a, b); C.s["ct_ct"] += time.perf_counter() - s; C.n["ct_ct"] += 1
        return r

    def add(a, b):
        s = time.perf_counter(); r = cc.EvalAdd(a, b); C.s["add"] += time.perf_counter() - s; C.n["add"] += 1
        return r

    def smul(a, c):
        s = time.perf_counter(); ptc = cc.MakePackedPlaintext([int(c)] * slots); C.s["encode"] += time.perf_counter() - s
        s = time.perf_counter(); r = cc.EvalMult(a, ptc); C.s["ct_pt"] += time.perf_counter() - s; C.n["ct_pt"] += 1
        return r

    T0 = time.perf_counter()
    # baby powers with minimal depth: x^i = x^(2^floor(log2 i)) * x^(i - 2^floor)
    pw = {1: ct}
    for i in range(2, k + 1):
        hi = 1 << (i.bit_length() - 1)
        pw[i] = mul(pw[hi], pw[i - hi]) if hi != i else mul(pw[hi // 2], pw[hi // 2])
    # giant powers y^(2^j), y = x^k
    gp = {1: pw[k]}
    h = 1
    while 2 * h < m:
        gp[2 * h] = mul(gp[h], gp[h])
        h *= 2

    def inner(j: int):
        acc = None
        cst = int(coeffs[j * k])
        for i in range(1, k):
            c = int(coeffs[j * k + i])
            if c == 0:
                continue
            term = smul(pw[i], c)
            acc = term if acc is None else add(acc, term)
        if acc is None:
            acc = cc.Encrypt(kp.publicKey, cc.MakePackedPlaintext([cst] * slots))
        elif cst:
            s = time.perf_counter(); acc = cc.EvalAdd(acc, cc.MakePackedPlaintext([cst] * slots))
            C.s["add"] += time.perf_counter() - s; C.n["add"] += 1
        return acc

    def tree(lo: int, cnt: int):
        if cnt == 1:
            return inner(lo)
        half = cnt // 2
        a = tree(lo, half)
        b = tree(lo + half, half)
        return add(a, mul(b, gp[half]))

    res = tree(0, m)
    T_total = time.perf_counter() - T0

    pt = cc.Decrypt(kp.secretKey, res)
    pt.SetLength(slots)
    out = np.array(pt.GetPackedValue(), dtype=np.int64) % t
    want = horner_mod(coeffs, xin % t, t)
    exact = int((out == want).sum())

    rec = {
        "bench": "bfv_ps_lut", "scheme": args.scheme, "bits": bits, "t": t, "N": N, "slots": slots,
        "depth": depth, "log2_q": round(math.log2(cc.GetModulus()), 1),
        "k_baby": k, "m_giant": m, "ops": C.n, "op_seconds": {a: round(b, 3) for a, b in C.s.items()},
        "per_op_ms": {a: round(1e3 * C.s[a] / C.n[a], 3) for a in C.n if C.n[a]},
        "total_s": round(T_total, 3), "amortised_us_per_slot": round(1e6 * T_total / slots, 3),
        "total_minus_encode_s": round(T_total - C.s["encode"], 3),
        "exact_slots": exact, "all_exact": exact == slots, "interp_s": round(t_interp, 2),
        "threads": os.environ.get("OMP_NUM_THREADS", "default"), "cpu": platform.processor() or platform.machine(),
        "function": f"rint(silu(x/2^{bits-4})*2^{bits-4}) on [-2^{bits-1}, 2^{bits-1})",
    }
    try:
        rec["log2_q"] = int(cc.GetCryptoParameters().GetElementParams().GetModulus()).bit_length()
    except Exception:  # noqa: BLE001 - informational only
        pass
    print(json.dumps(rec, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=1)


if __name__ == "__main__":
    main()
