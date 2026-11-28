"""Server-only products under LWE: ``Enc(xy)`` from plaintext ``x + a``, ``y + b`` and pre-sent ``Enc(a, b, ab)``.

Secret-key LWE over ``Z_q``, ``q = 2^64`` (numpy ``uint64`` arithmetic wraps exactly), plaintext ring
``Z_t``, ``t = 2^k``, scale ``Delta = q / t``:

    Enc(m) = (A, b = A s + e + Delta m)      A uniform (len x n), s ternary, e centred binomial in [-eta, eta]

Identity (over ``Z_t``, for every ``x, y, a, b``)::

    x y = (x + a)(y + b) - a (y + b) - b (x + a) + a b

The server knows ``u = x + a`` and ``v = y + b`` in the clear (uniform: they reveal nothing) and holds
gadget encryptions ``Enc(a 2^(8i))``, ``Enc(b 2^(8i))`` (``i < l = k / 8``) and ``Enc(ab)``. It computes::

    Enc(xy) = Delta u v  -  sum_i v_i Enc(a 2^(8i))  -  sum_i u_i Enc(b 2^(8i))  +  Enc(ab)

with ``u_i, v_i`` the signed base-256 digits of ``u, v`` (|digit| <= 128). Multiplying a ciphertext by a full
ring element ``c`` would multiply its noise by up to ``2^k``; the digits bound the growth by ``128 l``.

Worst-case noise (CBD noise is bounded by ``eta``, so decryption never fails: no failure-probability leak):

    product:            |e_xy| <= eta (1 + 2 * 128 l)
    then an int8 W:     |e_out| <= ||W||_inf (max row L1 norm) * eta (1 + 256 l)
    decryption exact iff  |e_out| < Delta / 2

The catch for pgw (section 1 of the review): the output's ``A``-part ``-sum v_i A_a - sum u_i A_b + A_ab`` is a
*data-dependent* combination, so the next linear's ``A``-part ``W A_out`` (an ``m x n`` GEMM per token) cannot
come from a precomputed public hint ``W A`` (pks-v3's trick). :func:`hint_breaks` shows it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

U64 = np.uint64
Q_BITS = 64


def _u64(x: np.ndarray) -> np.ndarray:
    """Two's-complement view of an int64 array as uint64 (exact mod 2^64)."""
    return np.asarray(x, dtype=np.int64).astype(U64)


def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix product mod 2^64 (uint64 wraps; numpy's integer matmul is exact modular arithmetic)."""
    return np.matmul(a.astype(U64, copy=False), b.astype(U64, copy=False))


@dataclass(frozen=True)
class Params:
    n: int = 256  #: LWE dimension (toy; production needs the HE-standard table for log q)
    k: int = 16  #: plaintext ring bits (t = 2^k); a multiple of 8
    eta: int = 4  #: centred-binomial noise parameter: |e| <= eta

    def __post_init__(self) -> None:
        if self.k % 8 or not 8 <= self.k <= 56:
            raise ValueError("k must be a multiple of 8 in [8, 56]")

    @property
    def delta_bits(self) -> int:
        return Q_BITS - self.k

    @property
    def digits(self) -> int:
        return self.k // 8

    @property
    def t_mask(self) -> np.uint64:
        return U64((1 << self.k) - 1)

    def product_noise_bound(self) -> int:
        return self.eta * (1 + 2 * 128 * self.digits)

    def linear_noise_bound(self, w_inf: int) -> int:
        return w_inf * self.product_noise_bound()

    def decrypts(self, w_inf: int) -> bool:
        return self.linear_noise_bound(w_inf) < (1 << (self.delta_bits - 1))


@dataclass
class Key:
    params: Params
    s: np.ndarray  # (n,) uint64, ternary


@dataclass
class Ct:
    """A vector of LWE ciphertexts: A (len, n) and b (len,), uint64."""

    A: np.ndarray
    b: np.ndarray

    def __add__(self, o: Ct) -> Ct:
        return Ct(self.A + o.A, self.b + o.b)

    def __sub__(self, o: Ct) -> Ct:
        return Ct(self.A - o.A, self.b - o.b)

    def scale_rows(self, c: np.ndarray) -> Ct:
        """Multiply ciphertext ``j`` by the small signed integer ``c[j]`` (noise x |c[j]|)."""
        cu = _u64(c)
        return Ct(self.A * cu[:, None], self.b * cu)

    def linear(self, w: np.ndarray) -> Ct:
        """Apply a public integer matrix ``w`` (m x len) to the vector of plaintexts."""
        wu = _u64(w)
        return Ct(mm(wu, self.A), mm(wu, self.b))


def keygen(params: Params, rng: np.random.Generator) -> Key:
    return Key(params, _u64(rng.integers(-1, 2, size=params.n)))


def _cbd(rng: np.random.Generator, eta: int, size: int) -> np.ndarray:
    return rng.binomial(eta, 0.5, size=size).astype(np.int64) - rng.binomial(eta, 0.5, size=size).astype(np.int64)


def encrypt(key: Key, m: np.ndarray, rng: np.random.Generator) -> Ct:
    p = key.params
    m = np.asarray(m, dtype=U64) & p.t_mask
    A = rng.integers(0, 2**63, size=(m.size, p.n), dtype=np.int64).astype(U64) * U64(2) + \
        rng.integers(0, 2, size=(m.size, p.n), dtype=np.int64).astype(U64)
    e = _u64(_cbd(rng, p.eta, m.size))
    b = mm(A, key.s) + e + (m << U64(p.delta_bits))
    return Ct(A, b)


def phase(key: Key, ct: Ct) -> np.ndarray:
    return ct.b - mm(ct.A, key.s)


def decrypt(key: Key, ct: Ct) -> np.ndarray:
    p = key.params
    ph = phase(key, ct)
    half = U64(1 << (p.delta_bits - 1))
    return ((ph + half) >> U64(p.delta_bits)) & p.t_mask


def noise(key: Key, ct: Ct) -> np.ndarray:
    """Centred noise of each ciphertext (int64), given the key (for measurements only)."""
    p = key.params
    m = decrypt(key, ct)
    return (phase(key, ct) - (m << U64(p.delta_bits))).astype(np.int64)


def trivial(params: Params, m: np.ndarray, n_rows: int | None = None) -> Ct:
    """Noiseless encryption of a public plaintext (A = 0)."""
    m = np.asarray(m, dtype=U64) & params.t_mask
    return Ct(np.zeros((m.size, params.n), dtype=U64), m << U64(params.delta_bits))


def signed_digits(c: np.ndarray, params: Params) -> list[np.ndarray]:
    """Signed base-256 digits of ``c`` in Z_t: ``c = sum_i d_i 256^i (mod t)``, ``-128 <= d_i < 128``."""
    c = (np.asarray(c, dtype=U64) & params.t_mask).astype(object)
    out = []
    for _ in range(params.digits):
        d = c % 256
        d = np.where(d >= 128, d - 256, d)
        out.append(np.array(d, dtype=np.int64))
        c = (c - d) // 256
    return out


@dataclass
class GadgetCt:
    """Enc(m 256^i) for i < digits: lets the server multiply by a full ring element with bounded noise."""

    parts: list[Ct]

    def times(self, c: np.ndarray, params: Params) -> Ct:
        ds = signed_digits(c, params)
        acc = self.parts[0].scale_rows(ds[0])
        for part, d in zip(self.parts[1:], ds[1:], strict=True):
            acc = acc + part.scale_rows(d)
        return acc


def encrypt_gadget(key: Key, m: np.ndarray, rng: np.random.Generator) -> GadgetCt:
    p = key.params
    m = np.asarray(m, dtype=U64) & p.t_mask
    return GadgetCt([encrypt(key, (m * U64(256**i)) & p.t_mask, rng) for i in range(p.digits)])


@dataclass
class Triple:
    """What the client pre-sends for one vector of products (before any data exists)."""

    ga: GadgetCt
    gb: GadgetCt
    cab: Ct


def client_offline(key: Key, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Triple]:
    """Fresh uniform masks a, b and their encrypted triple."""
    p = key.params
    a = rng.integers(0, 1 << p.k, size=size, dtype=np.int64).astype(U64)
    b = rng.integers(0, 1 << p.k, size=size, dtype=np.int64).astype(U64)
    ab = (a * b) & p.t_mask
    return a, b, Triple(encrypt_gadget(key, a, rng), encrypt_gadget(key, b, rng), encrypt(key, ab, rng))


def server_product(params: Params, u: np.ndarray, v: np.ndarray, tr: Triple) -> Ct:
    """Enc(xy) from u = x + a, v = y + b (server plaintexts) and the pre-sent triple. No interaction."""
    uv = (np.asarray(u, dtype=U64) * np.asarray(v, dtype=U64)) & params.t_mask
    return trivial(params, uv) - tr.ga.times(v, params) - tr.gb.times(u, params) + tr.cab


def hint_breaks(params: Params, w: np.ndarray, u1: np.ndarray, v1: np.ndarray, u2: np.ndarray, v2: np.ndarray,
                tr: Triple) -> bool:
    """True if ``W A_out`` differs between two masked inputs: the A-part depends on data, so no public hint."""
    a1 = server_product(params, u1, v1, tr).linear(w).A
    a2 = server_product(params, u2, v2, tr).linear(w).A
    return not np.array_equal(a1, a2)


def centred(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=U64) & U64((1 << k) - 1)
    xi = x.astype(object)
    return np.array([int(v) - (1 << k) if int(v) >= (1 << (k - 1)) else int(v) for v in xi], dtype=np.int64)


def required_q_bits(k: int, w_inf: int, eta: int = 21) -> int:
    """Smallest q bits (power of two) for which a product followed by an int8 linear decrypts, worst case."""
    digits = -(-k // 8)
    bound = w_inf * eta * (1 + 256 * digits)
    return k + 1 + int(np.ceil(np.log2(bound)))
