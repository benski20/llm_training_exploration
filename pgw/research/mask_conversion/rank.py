"""Translation rank: what a server can evaluate on an additively masked input with linearly homomorphic material.

Model (review, section 3): the server holds ``u = x + a`` (``a`` uniform in ``Z_N``, chosen by the client before
the data exists) and pre-sent ciphertexts ``Enc(s_j(a))`` of any client-chosen functions of the mask. With an
additively homomorphic scheme it can output ``sum_j G_j(u) Enc(s_j(a)) + G_0(u)``. Exactness on the data
domain ``D`` means::

    F(u - a) = G_0(u) + sum_{j <= M} G_j(u) s_j(a)       whenever (u - a) mod N in D

so ``M + 1 >= rank`` of every fully specified submatrix of the kernel ``K[u, a] = F(u - a)`` (over the plaintext
field), and a rank factorisation gives a construction. For a univariate ``F`` and windows inside ``D`` the
submatrices are Hankel matrices, whose rank is the linear complexity of the sequence (Kronecker; computed with
Berlekamp-Massey). The matching construction (:func:`fourier_extension`) extends ``F`` from an ``L``-point
domain to ``Z_N`` with ``L`` characters, so the cost is set by the *data* range ``L``, not the mask ring ``N``.

Functions here: Berlekamp-Massey over F_p, rank mod p, circulant rank via ``gcd(f(X), X^N - 1)``, the
fixed-point nonlinearities of a transformer on a grid, the Fourier-extension construction, run-length
(requantisation) lower bounds and the multilevel Hankel rank of a norm-coupled toy gate.
"""

from __future__ import annotations

import math

import numpy as np

P_NTT = 998244353  # 119 * 2^23 + 1, primitive root 3: has 2^23-th roots of unity; p^2 < 2^60
P_SMALL = 12289  # 3 * 2^12 + 1, primitive root 11


# ------------------------------------------------------------------------------------------------------
# linear algebra mod p


def rank_mod_p(M: np.ndarray, p: int = P_NTT) -> int:
    A = np.array(M, dtype=np.int64) % p
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        piv = np.nonzero(A[r:, c])[0]
        if piv.size == 0:
            continue
        i = r + int(piv[0])
        if i != r:
            A[[r, i]] = A[[i, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        f = A[:, c].copy()
        f[r] = 0
        nz = np.nonzero(f)[0]
        if nz.size:
            A[nz] = (A[nz] - (f[nz, None] * A[r][None, :]) % p) % p
        r += 1
    return r


def solve_mod_p(M: np.ndarray, y: np.ndarray, p: int = P_NTT) -> np.ndarray:
    n = M.shape[0]
    A = np.concatenate([np.array(M, dtype=np.int64) % p, (np.array(y, dtype=np.int64) % p)[:, None]], axis=1)
    for c in range(n):
        piv = c + int(np.nonzero(A[c:, c])[0][0])
        if piv != c:
            A[[c, piv]] = A[[piv, c]]
        A[c] = (A[c] * pow(int(A[c, c]), p - 2, p)) % p
        f = A[:, c].copy()
        f[c] = 0
        nz = np.nonzero(f)[0]
        A[nz] = (A[nz] - (f[nz, None] * A[c][None, :]) % p) % p
    return A[:, n]


def berlekamp_massey(seq: list[int] | np.ndarray, p: int = P_NTT) -> int:
    """Linear complexity of ``seq`` over F_p (shortest linear recurrence)."""
    s = [int(v) % p for v in seq]
    C, B = [1], [1]
    L, m, b = 0, 1, 1
    for n in range(len(s)):
        d = s[n]
        for i in range(1, L + 1):
            d = (d + C[i] * s[n - i]) % p
        if d == 0:
            m += 1
            continue
        coef = d * pow(b, p - 2, p) % p
        T = C[:]
        C = C + [0] * (len(B) + m - len(C))
        for i, bi in enumerate(B):
            C[i + m] = (C[i + m] - coef * bi) % p
        if 2 * L <= n:
            L, B, b, m = n + 1 - L, T, d, 1
        else:
            m += 1
    return L


def _poly_trim(a: list[int]) -> list[int]:
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def _poly_mod(a: list[int], b: list[int], p: int) -> list[int]:
    a = a[:]
    inv = pow(b[-1], p - 2, p)
    while len(a) >= len(b) and any(a):
        if a[-1] == 0:
            a.pop()
            continue
        f = a[-1] * inv % p
        sh = len(a) - len(b)
        for i, bi in enumerate(b):
            a[sh + i] = (a[sh + i] - f * bi) % p
        a.pop()
    return _poly_trim(a or [0])


def circulant_rank(f: list[int] | np.ndarray, p: int = P_NTT) -> int:
    """Rank over F_p of the N x N circulant of f: N - deg gcd(f(X), X^N - 1)."""
    N = len(f)
    a = _poly_trim([int(v) % p for v in f])
    b = [p - 1] + [0] * (N - 1) + [1]
    if not any(a):
        return 0
    while any(b) and not (len(b) == 1 and b[0] == 0):
        a, b = b, _poly_mod(a, b, p)
        if len(b) == 1 and b[0] == 0:
            break
    return N - (len(_poly_trim(a)) - 1)


def hankel(seq: np.ndarray, D: int) -> np.ndarray:
    idx = np.arange(D)[:, None] + np.arange(D)[None, :]
    return np.asarray(seq)[idx]


# ------------------------------------------------------------------------------------------------------
# fixed-point nonlinearities on an integer grid (the shapes of pgw's client steps)


def exp_fp(t: np.ndarray, in_frac: int = 8, out_bits: int = 16) -> np.ndarray:
    """round(2^out_bits * exp(t / 2^in_frac)) for t <= 0 (a softmax numerator after a public max shift)."""
    return np.rint(np.exp(np.asarray(t, dtype=np.float64) / 2**in_frac) * 2**out_bits).astype(np.int64)


def silu_fp(t: np.ndarray, in_frac: int = 8, out_frac: int = 8) -> np.ndarray:
    x = np.asarray(t, dtype=np.float64) / 2**in_frac
    return np.rint(x / (1.0 + np.exp(-x)) * 2**out_frac).astype(np.int64)


def rsqrt_fp(t: np.ndarray, out_bits: int = 16) -> np.ndarray:
    return np.rint(2**out_bits / np.sqrt(np.asarray(t, dtype=np.float64))).astype(np.int64)


def requant(t: np.ndarray, drop_bits: int) -> np.ndarray:
    """Exact integer rounding x -> round(x / 2^b): the step every exact pipeline takes to stay in its bits."""
    t = np.asarray(t, dtype=np.int64)
    return (t + (1 << (drop_bits - 1))) >> drop_bits


def linear_complexity_of(values: np.ndarray, p: int = P_NTT) -> int:
    return berlekamp_massey([int(v) for v in values], p)


def run_length_bound(values: np.ndarray) -> int:
    """Rank lower bound from the longest constant run that is followed by a change, with as many points after.

    If f is constant on [t0, t0 + D) and f(t0 + D) != f(t0), the (D + 1) x (D + 1) Hankel window at t0 minus the
    constant is anti-triangular with a non-zero anti-diagonal: rank >= D (review, lemma 3.4)."""
    v = np.asarray(values)
    best, start = 0, 0
    for i in range(1, len(v)):
        if v[i] != v[i - 1]:
            D = i - start
            if start + 2 * D < len(v):
                best = max(best, D)
            start = i
    return best


# ------------------------------------------------------------------------------------------------------
# the matching construction: L characters suffice for an L-point data domain


def root_of_unity(N: int, p: int = P_NTT, g: int = 3) -> int:
    if (p - 1) % N:
        raise ValueError(f"{N} does not divide p - 1")
    w = pow(g, (p - 1) // N, p)
    for q in _prime_factors(N):
        if pow(w, N // q, p) == 1:
            raise ValueError("not a primitive root")
    return w


def _prime_factors(n: int) -> list[int]:
    out, d = [], 2
    while d * d <= n:
        if n % d == 0:
            out.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def fourier_extension(f_dom: np.ndarray, N: int, p: int = P_NTT) -> tuple[np.ndarray, int]:
    """Coefficients c_k (k < L) with sum_k c_k w^(k t) = f(t) for t in [0, L): the Vandermonde system in w^t."""
    L = len(f_dom)
    w = root_of_unity(N, p)
    nodes = np.array([pow(w, t, p) for t in range(L)], dtype=np.int64)
    V = np.ones((L, L), dtype=np.int64)
    for k in range(1, L):
        V[:, k] = (V[:, k - 1] * nodes) % p
    return solve_mod_p(V, f_dom, p), w


def client_secrets(a: int, L: int, w: int, N: int, p: int = P_NTT) -> np.ndarray:
    """s_k(a) = w^(-k a): what the client pre-sends (encrypted) for one masked input."""
    winv = pow(pow(w, a % N, p), p - 2, p)
    out = np.ones(L, dtype=np.int64)
    for k in range(1, L):
        out[k] = out[k - 1] * winv % p
    return out


def server_terms(u: int, c: np.ndarray, w: int, N: int, p: int = P_NTT) -> np.ndarray:
    """G_k(u) = c_k w^(k u): public coefficients the server applies to Enc(s_k)."""
    wu = pow(w, u % N, p)
    out = np.empty(len(c), dtype=np.int64)
    acc = 1
    for k in range(len(c)):
        out[k] = int(c[k]) * acc % p
        acc = acc * wu % p
    return out


# ------------------------------------------------------------------------------------------------------
# multivariate: a norm-coupled gate on a d-dimensional box


def coupled_gate(h: np.ndarray, w: np.ndarray, eps: float = 1.0, out_frac: int = 6) -> np.ndarray:
    """round(2^out_frac * silu(w.h / rms(h))) for integer residual vectors h (..., d)."""
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1) + eps)
    return silu_fp(np.rint((h @ w) / rms * 2**out_frac), out_frac, out_frac)


def multilevel_hankel_rank(fun, d: int, D: int, lo: int, p: int = P_NTT) -> int:
    """Rank of K[s, s'] = fun(lo + s + s') over s, s' in [0, D)^d: a fully specified kernel submatrix."""
    grid = np.array(np.meshgrid(*[np.arange(D)] * d, indexing="ij")).reshape(d, -1).T
    pts = lo + grid[:, None, :] + grid[None, :, :]
    vals = fun(pts.reshape(-1, d)).reshape(len(grid), len(grid))
    return rank_mod_p(vals % p, p)


def log2_or_zero(x: float) -> float:
    return math.log2(x) if x > 0 else 0.0
