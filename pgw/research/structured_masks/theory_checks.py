"""Numerical certificates for the theorems of structured-masks-leakage.md. Writes results/theory_checks.json.

    cd pgw/research && python -m structured_masks.theory_checks

1. Permutation certificate (Theorem 5): for every layer of Qwen2.5-0.5B-Instruct, no permutation other than the
   identity preserves col(W_gate diag(g2)). A permutation P with P col(W) = col(W) satisfies P Pi P^T = Pi for the
   projector Pi onto col(W), so it preserves the leverage scores Pi_ii and maps each row of Pi to a permuted row;
   if every pair of rows differs in (leverage, sorted row) beyond round-off, P = I.
2. Translate-span dimensions (Theorem 6) on the activation grid q = 2^12: (a) for f : Z_q -> C, |supp(f^)|;
   (b) for ring-valued f : Z_q -> Z_q (what pgw decodes), the F_2-rank of the translates of f mod 2, a lower bound
   on the number of ring values the server must return; and the exact F_p-dimension for a prime q = p = 4093.
3. The same over R: numerical rank of [f(x_i - g_j)] on a grid, for SiLU, x^2, exp, softmax (2 coordinates).
"""
from __future__ import annotations

import json
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def leverage_certificate(w, close: float = 1e-8, row_tol: float = 1e-6) -> dict:
    """Distinguish every pair of rows of the projector Pi onto col(W_gate diag(g2)) by a permutation invariant:
    first the leverage score Pi_ii; for pairs closer than ``close`` in leverage, the sorted row of Pi (a
    permutation P with P Pi P^T = Pi maps row i to row pi(i) with its entries permuted). If every pair differs by
    more than round-off, the only such P is the identity."""
    out = []
    for i, p in enumerate(w.layers):
        W = (p["wg"] * p["g2"][None, :]).double()
        Q, _ = torch.linalg.qr(W)
        lev = Q.pow(2).sum(1)
        order = lev.argsort()
        s = lev[order]
        gaps = s[1:] - s[:-1]
        close_pairs = torch.nonzero(gaps < close).flatten()
        worst_row = float("inf")
        if len(close_pairs):
            idx = torch.unique(torch.cat([order[close_pairs], order[close_pairs + 1]]))
            rows = (Q[idx] @ Q.T).sort(1).values  # sorted rows of Pi for the rows involved
            pos = {int(r): k for k, r in enumerate(idx)}
            for c in close_pairs.tolist():
                a, b = pos[int(order[c])], pos[int(order[c + 1])]
                worst_row = min(worst_row, float((rows[a] - rows[b]).abs().max()))
        out.append(dict(layer=i, rows=int(W.shape[0]), min_leverage_gap=float(gaps.min()),
                        pairs_below_close=int(len(close_pairs)), min_sorted_row_dist_of_close_pairs=worst_row))
    ok = all(o["pairs_below_close"] == 0 or o["min_sorted_row_dist_of_close_pairs"] > row_tol for o in out)
    return dict(per_layer=out, close_threshold=close, row_tolerance=row_tol,
                min_leverage_gap_all_layers=min(o["min_leverage_gap"] for o in out),
                close_pairs_all_layers=sum(o["pairs_below_close"] for o in out),
                min_row_dist_of_close_pairs=min(o["min_sorted_row_dist_of_close_pairs"] for o in out),
                certified=bool(ok))


def _polygcd_rank(f: list[int], q: int, p: int) -> int:
    """Rank over F_p of the q x q circulant with first column f (mod p): q - deg gcd(f(X), X^q - 1)."""
    def trim(a):
        while a and a[-1] % p == 0:
            a.pop()
        return a

    a = trim([x % p for x in f])
    b = [p - 1] + [0] * (q - 1) + [1]  # X^q - 1
    if not a:
        return 0
    while a:
        # b mod a
        b = trim(b[:])
        inv = pow(a[-1], p - 2, p)
        while len(b) >= len(a):
            c = b[-1] * inv % p
            sh = len(b) - len(a)
            for k in range(len(a)):
                b[sh + k] = (b[sh + k] - c * a[k]) % p
            b = trim(b)
        a, b = b, a
    return q - (len(b) - 1)


def ring_ranks(K: int = 12, scale: float = 1 / 256) -> dict:
    """Lower bounds that hold in pgw's actual ring Z_(2^K): reducing A_g F + b_g mod 2 shows m + 1 >= the F_2-rank
    of the translates of (f mod 2). Also the prime-field analogue q = p = 4093 (F_p-rank, exact dimension)."""
    q = 2 ** K
    z = torch.arange(q)
    x = torch.where(z >= q // 2, z - q, z).double() * scale

    def quant(t):
        return [int(v) for v in torch.round(t / scale).long().tolist()]

    fs = {"silu_q12": quant(torch.nn.functional.silu(x)), "relu_q12": quant(torch.relu(x)),
          "square": [(int(v) ** 2) % q for v in z.tolist()], "identity": z.tolist(),
          "affine_3z+5": [(3 * int(v) + 5) % q for v in z.tolist()]}
    out = {f"{k}_F2rank_on_Z_2^{K}": _polygcd_rank(v, q, 2) for k, v in fs.items()}
    p = 4093
    zp = torch.arange(p)
    xp = torch.where(zp >= p // 2, zp - p, zp).double() * scale
    fp = {"silu": [int(v) % p for v in torch.round(torch.nn.functional.silu(xp) / scale).long().tolist()],
          "square": [(int(v) ** 2) % p for v in zp.tolist()], "identity": zp.tolist(),
          "cube": [(int(v) ** 3) % p for v in zp.tolist()]}
    out.update({f"{k}_Fp_rank_p{p}": _polygcd_rank(v, p, p) for k, v in fp.items()})
    return out


def fourier_support(vals: torch.Tensor, rel_tol: float = 1e-9) -> int:
    F = torch.fft.fft(vals.to(torch.complex128))
    return int((F.abs() > rel_tol * F.abs().max()).sum())


def zq_dims(K: int = 12, scale: float = 1 / 256) -> dict:
    q = 2 ** K
    z = torch.arange(q)
    x = torch.where(z >= q // 2, z - q, z).double() * scale  # signed fixed point
    silu = torch.nn.functional.silu(x)
    out = {
        "silu_quantised_12bit": fourier_support(torch.round(silu / scale)),
        "silu_float_on_grid": fourier_support(silu),
        "square_mod_q": fourier_support(((z * z) % q).double()),
        "identity_mod_q": fourier_support(z.double()),
        "character_exp(2 pi i z / q)": fourier_support(torch.exp(2j * torch.pi * z.double() / q)),
        "relu_quantised": fourier_support(torch.round(torch.relu(x) / scale)),
    }
    out["q"] = q
    return out


def real_rank(f, n: int = 400, lo: float = -8, hi: float = 8, tols=(1e-4, 1e-8, 1e-12)) -> dict:
    """Numerical rank of [f(x_i - g_j)] at several relative tolerances. For an exponential polynomial it is fixed
    (exp: 1, x^2: 3); for SiLU / sigmoid / rsqrt it keeps growing as the tolerance drops (infinite exact rank)."""
    xs = torch.linspace(lo, hi, n, dtype=torch.float64)
    gs = torch.linspace(lo / 2, hi / 2, n, dtype=torch.float64)
    s = torch.linalg.svdvals(f(xs[:, None] - gs[None, :]))
    return {f"tol{t:g}": int((s > t * s[0]).sum()) for t in tols}


def real_dims() -> dict:
    silu = torch.nn.functional.silu
    return {"silu": real_rank(silu), "square": real_rank(lambda t: t * t), "exp": real_rank(torch.exp, lo=-3, hi=3),
            "sigmoid (= softmax([t, 0])_0)": real_rank(torch.sigmoid),
            "rsqrt(1 + t^2) (RMSNorm-like)": real_rank(lambda t: torch.rsqrt(1 + t * t))}


def main():
    from . import qwen_ref as q

    w = q.load_qwen()
    res = {"leverage_certificate": leverage_certificate(w), "translate_span_Zq_complex": zq_dims(),
           "translate_span_ring_lower_bounds": ring_ranks(),
           "translate_span_R_numerical_rank": real_dims()}
    print(json.dumps({k: (v if k != "leverage_certificate" else {kk: vv for kk, vv in v.items() if kk != "per_layer"})
                      for k, v in res.items()}, indent=1))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "results", "theory_checks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
