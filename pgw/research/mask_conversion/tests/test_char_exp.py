"""Exact base-2^(1/F) exponentials from additively masked exponents (a group character into Z_p[X]/(X^F - 2))."""

import mpmath
import numpy as np
import pytest
from mask_conversion import char_exp as ce


def _primes_dividing(n):
    return [q for q in range(2, n + 1) if n % q == 0 and all(q % k for k in range(2, int(q**0.5) + 1))]


@pytest.mark.parametrize("F,e", [(4, 61), (8, 61), (16, 89)])
def test_character_identity_and_order(F, e):
    ring = ce.Ring(F=F, e=e)
    rng = np.random.default_rng(F)
    for _ in range(50):
        x, r = (int(v) for v in rng.integers(0, ring.N, 2))
        assert ring.mul(ring.monomial((x + r) % ring.N), ring.monomial(-r)) == ring.monomial(x)
    one = ring.monomial(0)
    assert ring.monomial(ring.N) == one
    for q in _primes_dividing(ring.N):
        assert ring.monomial(ring.N // q) != one  # X has order exactly F e


def _run(F=8, e=61, T=6, dv=3, vmax=1000, seed=3):
    rng = np.random.default_rng(seed)
    ring = ce.Ring(F=F, e=e)
    he = ce.LinHE(ring.p, n=16, seed=seed)
    xmax = ce.max_exponent(ring, vmax, T)
    xs = [int(v) for v in rng.integers(0, xmax + 1, T)]
    vs = [[int(v) for v in rng.integers(-vmax, vmax + 1, dv)] for _ in range(T)]
    off = ce.client_offline(ring, he, T, dv, rng)
    u = [(x + r) % ring.N for x, r in zip(xs, off.r, strict=True)]
    vp = [[(vs[i][c] + off.b[i][c]) % ring.p for c in range(dv)] for i in range(T)]
    den, num = ce.server_attend(ring, he, u, vp, off)
    d, ns, vals = ce.client_values(ring, he, den, num)
    return ring, xs, vs, d, ns, vals


@pytest.mark.parametrize("seed", [3, 4])
def test_numerator_and_denominator_exact_in_z_2_1_over_f(seed):
    ring, xs, vs, d, ns, vals = _run(seed=seed)
    assert d == ce.exact_poly(ring, xs, [1] * len(xs))
    for c in range(len(ns)):
        assert ns[c] == ce.exact_poly(ring, xs, [v[c] for v in vs])
    with mpmath.workdps(60):
        g = [mpmath.power(2, mpmath.mpf(x) / ring.F) for x in xs]
        for c, val in enumerate(vals):
            ref = mpmath.fsum(g[i] * vs[i][c] for i in range(len(xs))) / mpmath.fsum(g)
            assert abs(val - ref) < mpmath.mpf(10) ** -50


def test_range_condition_is_needed():
    """Exponents beyond the readable range wrap mod p: the lifted element is no longer the exact value."""
    ring = ce.Ring(F=8, e=61)
    x = ring.F * 62  # coefficient 2^62 > p / 2 (and 2^61 = 1 mod p)
    assert ring.lift(ring.monomial(x)) != ce.exact_poly(ring, [x], [1])


def test_pinned_logit_grid_error():
    """2^(x/F) with x = round(z log2(e) F) is the softmax of logits moved by at most ln(2) / (2F) each."""
    F = 16
    rng = np.random.default_rng(0)
    z = rng.normal(0, 4, 64)
    x = np.array(ce.logits_to_exponents(z, F, z_floor=-40.0))
    p_grid = 2.0 ** (x / F)
    p_grid /= p_grid.sum()
    p = np.exp(z - z.max())
    p /= p.sum()
    assert np.max(np.abs(np.log(p_grid / p))) <= 2 * np.log(2) / (2 * F) + 1e-12
