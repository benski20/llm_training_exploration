"""The re-run argument: a fixed-mask (type-A) output of a secret-coefficient function leaks it."""

import numpy as np
from mask_conversion import rerun

M = rerun.MOD


def _dot(x, y):
    return sum(int(a) * int(b) for a, b in zip(x, y, strict=True)) % M


def test_fixed_mask_logit_leaks_the_cached_key():
    rng = np.random.default_rng(0)
    d = 16
    k = rng.integers(-2000, 2000, d) % M
    a = rng.integers(0, M, d)
    q = rng.integers(-3000, 3000, d) % M
    P = rerun.fixed_mask_logit(a, k, rho=int(rng.integers(M)))
    u = (q + a) % M  # uniform: the server's input alone reveals nothing
    assert np.array_equal(rerun.recover_key(P, u), k)


def test_masked_key_procedure_is_not_type_a_and_does_not_leak():
    rng = np.random.default_rng(1)
    d = 16
    k = rng.integers(-2000, 2000, d) % M
    beta = rng.integers(0, M, d)
    P = rerun.masked_key_logit((k + beta) % M)
    q = rng.integers(-3000, 3000, d) % M
    a1, a2 = rng.integers(0, M, d), rng.integers(0, M, d)
    # the residual mask w - q.k - a.k = u.beta depends on u: not a pre-known mask
    r1 = (P((q + a1) % M) - _dot(q, k) - _dot(a1, k)) % M
    r2 = (P((q + a2) % M) - _dot(q, k) - _dot(a2, k)) % M
    assert r1 == _dot((q + a1) % M, beta) and r2 == _dot((q + a2) % M, beta) and r1 != r2
    # differencing gives k_j + beta_j (one-time uniform), not k_j
    diffs = rerun.recover_key(P, (q + a1) % M)
    assert np.array_equal(diffs, (k + beta) % M) and not np.array_equal(diffs, k)
