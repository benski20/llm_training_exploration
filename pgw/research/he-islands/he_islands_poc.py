"""Proof of concept (numpy, research only): masked -> LWE -> plaintext int8 linear -> decrypt, exactly.

Companion of ``research/reviews/consumer-he-islands.md`` (sections 1, 2 and 4). Not used by the product.

Scheme (plain LWE, secret ``s`` uniform ternary of dimension ``n``, modulus ``q = 2^64`` so numpy uint64
arithmetic *is* the ring; messages live in pgw's K32 ring ``Z_(2^32)`` at scale ``DELTA = q / 2^32``):

* offline the client draws a mask ``r`` (uniform in ``Z_(2^32)^d``) and sends ``Enc(r) = (A, b)`` with
  ``b = A s + e + DELTA r`` (``A`` uniform; in practice expanded from a seed, so only ``b`` is sent);
* online the provider holds pgw's masked value ``x_hat = x + r mod 2^32`` and forms, with no interaction,
  ``Enc(x) = (-A, DELTA x_hat - b)``: indeed ``(DELTA x_hat - b) - <-A, s> = DELTA x - e  (mod q)``, because
  ``DELTA (x + r mod 2^32) = DELTA (x + r) mod q`` (``DELTA 2^32 = q``);
* a plaintext integer matrix ``W`` acts on both parts: ``W Enc(x) = (-W A, W (DELTA x_hat - b))``, which
  decrypts to ``W x mod 2^32`` as long as ``|W e|_inf < DELTA / 2``.  ``W A`` is independent of the data
  (public ``A``): it can be precomputed (pks-v3's hint).  After a bootstrap the a-part is data-dependent and
  ``W A`` becomes an online GEMM with ``n + 1`` columns (x 8 byte planes for ``q = 2^64``).

Also here: the reason a "key switch to a predetermined a" cannot exist (``fixed_a_leak``): two ciphertexts
under one key with the same ``a`` reveal the difference of their messages.
"""

from __future__ import annotations

import numpy as np

N_LWE = 2048  # LWE dimension: log2(q / sigma) = 52 at sigma = 2^12 (HE-standard n = 2048 row: 54 at 3.2)
LOG_Q = 64
K_MSG = 32  # pgw's K32 ring
DELTA = np.uint64(1 << (LOG_Q - K_MSG))
SIGMA = 2.0**12
MSG_MASK = np.uint64((1 << K_MSG) - 1)


def keygen(rng: np.random.Generator, n: int = N_LWE) -> np.ndarray:
    """Uniform ternary secret as uint64 (-1 -> 2^64 - 1)."""
    return rng.integers(-1, 2, n).astype(np.int64).view(np.uint64)


def _noise(rng: np.random.Generator, size: int, sigma: float = SIGMA) -> np.ndarray:
    return np.rint(rng.normal(0.0, sigma, size)).astype(np.int64).view(np.uint64)


def uniform_a(rng: np.random.Generator, rows: int, n: int = N_LWE) -> np.ndarray:
    return rng.integers(0, 1 << 63, (rows, n), dtype=np.uint64) * np.uint64(2) + rng.integers(
        0, 2, (rows, n), dtype=np.uint64
    )


def encrypt(rng: np.random.Generator, s: np.ndarray, m: np.ndarray, a: np.ndarray | None = None):
    """Enc(m) = (a, a s + e + DELTA m) for m in Z_(2^32)^d.  Returns (a, b, e)."""
    m = np.asarray(m, dtype=np.uint64) & MSG_MASK
    if a is None:
        a = uniform_a(rng, m.shape[0], s.shape[0])
    e = _noise(rng, m.shape[0])
    with np.errstate(over="ignore"):
        b = a @ s + e + DELTA * m
    return a, b, e


def decrypt(s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """round((b - a s) / DELTA) mod 2^32, as int64 in [0, 2^32)."""
    with np.errstate(over="ignore"):
        v = b - a @ s + (DELTA >> np.uint64(1))
    return ((v >> np.uint64(LOG_Q - K_MSG)) & MSG_MASK).astype(np.int64)


def masked_to_lwe(x_hat: np.ndarray, a_r: np.ndarray, b_r: np.ndarray):
    """Provider side, no interaction: (x + r mod 2^32, Enc(r)) -> Enc(x) = (-A, DELTA x_hat - b)."""
    x_hat = np.asarray(x_hat, dtype=np.uint64) & MSG_MASK
    with np.errstate(over="ignore"):
        return (np.uint64(0) - a_r), DELTA * x_hat - b_r


def linear(w8: np.ndarray, a: np.ndarray, b: np.ndarray, wa: np.ndarray | None = None):
    """W Enc(x) for int8 W (m x d): both parts, mod 2^64.  ``wa`` = precomputed W a (the public hint)."""
    w = w8.astype(np.int64).view(np.uint64)
    with np.errstate(over="ignore"):
        wb = w @ b
        if wa is None:
            wa = w @ a
    return wa, wb


def linear_planes(w8: np.ndarray, a: np.ndarray) -> np.ndarray:
    """W a mod 2^64 computed as 8 exact int8 x uint8 byte-plane GEMMs (what a tensor-core kernel does).

    Each plane product fits int64 (|w| <= 128, plane < 256, d <= 2^40), so float-free and exact.
    """
    w = w8.astype(np.int64)
    acc = np.zeros((w.shape[0], a.shape[1]), dtype=np.uint64)
    for k in range(8):
        plane = ((a >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.int64)
        part = (w @ plane).view(np.uint64)  # one int8 GEMM with n columns
        with np.errstate(over="ignore"):
            acc += part << np.uint64(8 * k)
    return acc


def reference_linear(w8: np.ndarray, x: np.ndarray) -> np.ndarray:
    """pgw's exact masked-mode reference: W x mod 2^32 (as int64 in [0, 2^32))."""
    return (w8.astype(np.int64) @ x.astype(np.int64)) & ((1 << K_MSG) - 1)


def worst_noise_bits(w8: np.ndarray, rng: np.random.Generator, sigma: float = SIGMA) -> float:
    """log2 of max_j |W_j e| for one fresh noise vector (the decryption needs < DELTA / 2 = 2^31)."""
    e = np.rint(rng.normal(0.0, sigma, w8.shape[1])).astype(np.int64)
    return float(np.log2(np.abs(w8.astype(np.int64) @ e).max() + 1))


def noise_bound_bits(w8: np.ndarray, sigma: float = SIGMA, tail: float = 9.0) -> float:
    """log2(tail * sigma * max_j ||W_j||_2): a 9-sigma (2^-60) per-coordinate Gaussian tail bound."""
    return float(np.log2(tail * sigma * np.sqrt((w8.astype(np.float64) ** 2).sum(axis=1)).max()))


def fixed_a_leak(rng: np.random.Generator, s: np.ndarray, m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Two ciphertexts with one shared a under one key: b1 - b2 rounds to m1 - m2 (what the provider sees)."""
    a = uniform_a(rng, m1.shape[0], s.shape[0])
    _, b1, _ = encrypt(rng, s, m1, a)
    _, b2, _ = encrypt(rng, s, m2, a)
    with np.errstate(over="ignore"):
        v = b1 - b2 + (DELTA >> np.uint64(1))
    return ((v >> np.uint64(LOG_Q - K_MSG)) & MSG_MASK).astype(np.int64)


def demo(d: int = 512, m: int = 64, seed: int = 1) -> dict:
    """One end-to-end run: returns booleans for each claim (used by the test and by ``__main__``)."""
    rng = np.random.default_rng(seed)
    s = keygen(rng)
    w8 = rng.integers(-127, 128, (m, d)).astype(np.int8)
    x = rng.integers(-2048, 2048, d)  # a 12-bit activation row (signed, embedded mod 2^32)
    x_u = (x % (1 << K_MSG)).astype(np.uint64)
    # offline: the client's mask and Enc(r) under a public (seedable) A; the provider precomputes W A
    r = rng.integers(0, 1 << K_MSG, d, dtype=np.uint64)
    a_r, b_r, _ = encrypt(rng, s, r)
    hint = linear(w8, np.uint64(0) - a_r, np.zeros(d, np.uint64))[0]
    # online: pgw's masked row arrives; the provider converts and applies W with the precomputed hint
    x_hat = (x_u + r) & MSG_MASK
    ca, cb = masked_to_lwe(x_hat, a_r, b_r)
    out_a, out_b = linear(w8, ca, cb, wa=hint)
    ok_masked = np.array_equal(decrypt(s, out_a, out_b), reference_linear(w8, x))
    # the hint is the byte-plane GEMM (n columns x 8 planes)
    ok_planes = np.array_equal(linear_planes(w8, ca), hint)
    # data-dependent a (stand-in for a bootstrap output: fresh random a the client cannot predict)
    a_dd, b_dd, _ = encrypt(rng, s, x_u)
    o2a, o2b = linear(w8, a_dd, b_dd)
    ok_dd = np.array_equal(decrypt(s, o2a, o2b), reference_linear(w8, x))
    # one public A, many independent secrets (one per slot group): the same hint serves all
    s2 = keygen(rng)
    _, b_r2, _ = encrypt(rng, s2, r, a=a_r)
    ca2, cb2 = masked_to_lwe(x_hat, a_r, b_r2)
    o3a, o3b = linear(w8, ca2, cb2, wa=hint)
    ok_shared_a = np.array_equal(decrypt(s2, o3a, o3b), reference_linear(w8, x))
    # the refutation of a predetermined a: the provider learns m1 - m2 exactly
    m1 = rng.integers(0, 1 << K_MSG, 16, dtype=np.uint64)
    m2 = rng.integers(0, 1 << K_MSG, 16, dtype=np.uint64)
    leak = fixed_a_leak(rng, s, m1, m2)
    ok_leak = np.array_equal(leak, ((m1.astype(np.int64) - m2.astype(np.int64)) % (1 << K_MSG)))
    return dict(masked_to_lwe_exact=ok_masked, planes_exact=ok_planes, data_dependent_a_exact=ok_dd,
                shared_public_a_exact=ok_shared_a, fixed_a_leaks_difference=ok_leak)


if __name__ == "__main__":
    print(demo())
    rng = np.random.default_rng(0)
    for name, (mm, dd) in {"7B down (3584 x 18944)": (32, 18944), "32B down (5120 x 27648)": (32, 27648)}.items():
        w = rng.integers(-127, 128, (mm, dd)).astype(np.int8)
        print(name, "noise bits: one draw %.1f, 9-sigma bound %.1f, budget 31" % (
            worst_noise_bits(w, rng), noise_bound_bits(w)))
