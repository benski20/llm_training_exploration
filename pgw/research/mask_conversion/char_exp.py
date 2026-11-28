"""Exact exponentials as a group character: ``x -> 2^(x/F)`` from an additively masked exponent, no rounding.

The ring ``R_p = Z_p[X] / (X^F - 2)`` with ``p = 2^e - 1`` a Mersenne prime. ``X^F - 2`` is irreducible over
``Q`` (Eisenstein at 2), so ``Z[X]/(X^F - 2) = Z[2^(1/F)]`` exactly: an element with small integer
coefficients *is* an algebraic integer ``sum_j c_j 2^(j/F)``. In ``R_p``, ``2^e = 1``, so ``X`` has order
``N = F e`` and ``x -> X^x`` is a homomorphism ``(Z_N, +) -> (R_p^*, .)``:

    X^((x + r) mod N) = X^x * X^r                                            (*)

The server holds ``u_i = x_i + r_i mod N`` (uniform: no information) and computes the public monomial
``X^(u_i)``; the client pre-sent ``Enc(X^(-r_i))`` and ``Enc(b_ic X^(-r_i))`` under a linearly homomorphic
scheme over ``Z_p`` (one ciphertext per coefficient; multiplication by a public ring element is a public
``F x F`` matrix). With values masked as ``v'_ic = v_ic + b_ic mod p`` the server gets, with no interaction::

    Enc(den)   = sum_i X^(u_i) Enc(X^(-r_i))                       = Enc(sum_i 2^(x_i/F))
    Enc(num_c) = sum_i X^(u_i) (v'_ic Enc(X^(-r_i)) - Enc(b_ic X^(-r_i)))  = Enc(sum_i v_ic 2^(x_i/F))

The client decrypts two elements of ``Z[2^(1/F)]`` (exactly, if every coefficient stays below ``p / 2``) and
divides numerically at any precision: an exact base-``2^(1/F)`` softmax-weighted sum. Translation rank: ``F``
per exponent over ``Z_p`` (one ``R_p`` element), against ``~L`` for any rounded (fixed-point) exponential on
an ``L``-point grid (see :mod:`rank`).

The linearly homomorphic scheme here is secret-key LWE with ``Q = p 2^D`` (Python integers, toy dimension):
enough room for the plaintext-by-ciphertext products without gadget digits. It shows the algebra, not
parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath
import numpy as np

MERSENNE = {61: (1 << 61) - 1, 89: (1 << 89) - 1, 107: (1 << 107) - 1, 127: (1 << 127) - 1}


@dataclass(frozen=True)
class Ring:
    F: int = 16  #: X^F = 2: exponent resolution 1/F in log2 units
    e: int = 61  #: p = 2^e - 1 (Mersenne prime): ord_p(2) = e, ord(X) = F e

    @property
    def p(self) -> int:
        return MERSENNE[self.e]

    @property
    def N(self) -> int:
        return self.F * self.e

    def monomial(self, x: int) -> list[int]:
        q, r = divmod(x % self.N, self.F)
        out = [0] * self.F
        out[r] = pow(2, q, self.p)
        return out

    def mono_matrix(self, x: int) -> list[list[int]]:
        """Matrix of multiplication by X^x on coefficient vectors (column j = X^x X^j)."""
        cols = [self.mul(self.monomial(x), self.basis(j)) for j in range(self.F)]
        return [[cols[j][i] for j in range(self.F)] for i in range(self.F)]

    def basis(self, j: int) -> list[int]:
        v = [0] * self.F
        v[j] = 1
        return v

    def mul(self, f: list[int], g: list[int]) -> list[int]:
        F, p = self.F, self.p
        out = [0] * F
        for i, fi in enumerate(f):
            if not fi:
                continue
            for j, gj in enumerate(g):
                if gj:
                    k = i + j
                    if k >= F:
                        out[k - F] = (out[k - F] + 2 * fi * gj) % p
                    else:
                        out[k] = (out[k] + fi * gj) % p
        return out

    def scale(self, f: list[int], c: int) -> list[int]:
        return [(fi * c) % self.p for fi in f]

    def add(self, f: list[int], g: list[int]) -> list[int]:
        return [(a + b) % self.p for a, b in zip(f, g, strict=True)]

    def lift(self, f: list[int]) -> list[int]:
        """Centred integer coefficients: the exact element of Z[2^(1/F)] if they are below p / 2."""
        h = self.p // 2
        return [c - self.p if c > h else c for c in f]

    def value(self, coeffs: list[int], dps: int = 60) -> mpmath.mpf:
        with mpmath.workdps(dps):
            g = mpmath.power(2, mpmath.mpf(1) / self.F)
            return mpmath.fsum(mpmath.mpf(c) * g**j for j, c in enumerate(coeffs))


def exact_poly(ring: Ring, xs: list[int], vs: list[int]) -> list[int]:
    """sum_i v_i X^(x_i) in Z[X]/(X^F - 2) for x_i >= 0 (no reduction mod p): the plaintext reference."""
    out = [0] * ring.F
    for x, v in zip(xs, vs, strict=True):
        if x < 0:
            raise ValueError("exponents must be >= 0 (shift by a public offset)")
        q, r = divmod(x, ring.F)
        out[r] += v * (1 << q)
    return out


# ------------------------------------------------------------------------------------------------------
# A linearly homomorphic scheme over Z_p: secret-key LWE with Q = p 2^D (toy dimension).


@dataclass
class LinHE:
    p: int
    n: int = 32
    D: int = 220
    eta: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        self.Q = self.p << self.D
        self.rng = np.random.default_rng(self.seed)
        self.s = [int(v) for v in self.rng.integers(-1, 2, size=self.n)]

    def _rand(self) -> int:
        return int.from_bytes(self.rng.bytes((self.Q.bit_length() + 7) // 8 + 8), "little") % self.Q

    def enc(self, m: int) -> tuple[list[int], int]:
        A = [self._rand() for _ in range(self.n)]
        e = int(self.rng.binomial(self.eta, 0.5) - self.rng.binomial(self.eta, 0.5))
        b = (sum(a * s for a, s in zip(A, self.s, strict=True)) + e + ((m % self.p) << self.D)) % self.Q
        return A, b

    def dec(self, ct: tuple[list[int], int]) -> int:
        A, b = ct
        ph = (b - sum(a * s for a, s in zip(A, self.s, strict=True))) % self.Q
        return ((ph + (1 << (self.D - 1))) >> self.D) % self.p

    def noise(self, ct: tuple[list[int], int]) -> int:
        A, b = ct
        ph = (b - sum(a * s for a, s in zip(A, self.s, strict=True))) % self.Q
        m = self.dec(ct)
        d = (ph - (m << self.D)) % self.Q
        return d - self.Q if d > self.Q // 2 else d

    def lin(self, terms: list[tuple[int, tuple[list[int], int]]]) -> tuple[list[int], int]:
        """sum_j c_j ct_j for public integers c_j (reduced mod p: the plaintext ring is Z_p)."""
        A = [0] * self.n
        b = 0
        for c, (Aj, bj) in terms:
            c %= self.p
            if not c:
                continue
            for i in range(self.n):
                A[i] += c * Aj[i]
            b += c * bj
        return [a % self.Q for a in A], b % self.Q


EncElem = list[tuple[list[int], int]]  # one ciphertext per coefficient


def enc_elem(he: LinHE, f: list[int]) -> EncElem:
    return [he.enc(c) for c in f]


def dec_elem(he: LinHE, ce: EncElem) -> list[int]:
    return [he.dec(c) for c in ce]


def mono_times(ring: Ring, he: LinHE, x: int, ce: EncElem, scalar: int = 1) -> list[list[tuple[int, tuple]]]:
    """Terms of scalar * X^x * ce, per output coefficient (to be summed with :meth:`LinHE.lin`)."""
    M = ring.mono_matrix(x)
    return [[(scalar * M[i][j], ce[j]) for j in range(ring.F) if M[i][j]] for i in range(ring.F)]


@dataclass
class Offline:
    r: list[int]  # exponent masks in Z_N
    b: list[list[int]]  # value masks in Z_p, (T, dv)
    E: list[EncElem]  # Enc(X^-r_i)
    G: list[list[EncElem]]  # Enc(b_ic X^-r_i)


def client_offline(ring: Ring, he: LinHE, T: int, dv: int, rng: np.random.Generator) -> Offline:
    r = [int(v) for v in rng.integers(0, ring.N, size=T)]
    b = [[int.from_bytes(rng.bytes(16), "little") % ring.p for _ in range(dv)] for _ in range(T)]
    E, G = [], []
    for i in range(T):
        inv = ring.monomial(-r[i])
        E.append(enc_elem(he, inv))
        G.append([enc_elem(he, ring.scale(inv, b[i][c])) for c in range(dv)])
    return Offline(r, b, E, G)


def server_attend(ring: Ring, he: LinHE, u: list[int], vp: list[list[int]], off: Offline
                  ) -> tuple[EncElem, list[EncElem]]:
    """Enc(den), Enc(num_c) from masked exponents u and masked values vp. Uses only u, vp, ciphertexts."""
    T, dv = len(u), len(vp[0])
    den_terms: list[list] = [[] for _ in range(ring.F)]
    num_terms: list[list[list]] = [[[] for _ in range(ring.F)] for _ in range(dv)]
    for i in range(T):
        for k, ts in enumerate(mono_times(ring, he, u[i], off.E[i])):
            den_terms[k] += ts
        for c in range(dv):
            for k, ts in enumerate(mono_times(ring, he, u[i], off.E[i], vp[i][c])):
                num_terms[c][k] += ts
            for k, ts in enumerate(mono_times(ring, he, u[i], off.G[i][c], -1)):
                num_terms[c][k] += ts
    den = [he.lin(t) for t in den_terms]
    num = [[he.lin(t) for t in num_terms[c]] for c in range(dv)]
    return den, num


def client_values(ring: Ring, he: LinHE, den: EncElem, num: list[EncElem], dps: int = 60
                  ) -> tuple[list[int], list[list[int]], list[mpmath.mpf]]:
    d = ring.lift(dec_elem(he, den))
    ns = [ring.lift(dec_elem(he, n)) for n in num]
    with mpmath.workdps(dps):
        dv = ring.value(d, dps)
        return d, ns, [ring.value(n, dps) / dv for n in ns]


def logits_to_exponents(z: np.ndarray, F: int, z_floor: float) -> list[int]:
    """Pinned-reference quantization: x = round((z - z_floor) log2(e) F) >= 0, so softmax uses 2^(x/F)."""
    x = np.rint((np.asarray(z, dtype=np.float64) - z_floor) * np.log2(np.e) * F).astype(np.int64)
    if (x < 0).any():
        raise ValueError("logit below the public floor")
    return [int(v) for v in x]


def max_exponent(ring: Ring, vmax: int, T: int) -> int:
    """Largest exponent x with every coefficient of sum_i v_i X^(x_i) below p / 2."""
    budget = (ring.p // 2) // max(1, vmax * T)
    q = budget.bit_length() - 1
    return ring.F * (q + 1) - 1
