"""Translation rank: lower bounds (Berlekamp-Massey / Hankel, run length), the matching Fourier construction,
and the multivariate growth of a norm-coupled gate."""

import numpy as np
import pytest
from mask_conversion import rank as R


def test_bm_polynomials_and_characters():
    t = np.arange(400)
    for deg in range(0, 6):
        assert R.berlekamp_massey(t**deg + 3) == (deg + 1 if deg else 1)
    assert R.berlekamp_massey([pow(5, i, R.P_NTT) for i in range(400)]) == 1  # a character: rank 1


@pytest.mark.parametrize("name", ["exp", "silu", "rsqrt"])
def test_fixed_point_nonlinearities_have_maximal_linear_complexity(name):
    L = 1024
    f = {"exp": R.exp_fp(np.arange(-L, 0)), "silu": R.silu_fp(np.arange(-L // 2, L // 2)),
         "rsqrt": R.rsqrt_fp(np.arange(1, L + 1))}[name]
    assert R.linear_complexity_of(f) >= L // 2 - 1


def test_kronecker_hankel_rank_equals_linear_complexity():
    rng = np.random.default_rng(0)
    for _ in range(20):
        lc = int(rng.integers(1, 12))
        coeffs = rng.integers(0, R.P_NTT, lc)
        s = [int(v) for v in rng.integers(0, R.P_NTT, lc)]
        while len(s) < 40:
            s.append(sum(int(c) * int(v) for c, v in zip(coeffs, s[-lc:][::-1], strict=True)) % R.P_NTT)
        assert R.rank_mod_p(R.hankel(np.array(s, dtype=np.int64), 20)) == R.berlekamp_massey(s) <= lc


def test_circulant_rank_formula():
    rng = np.random.default_rng(1)
    for N in (8, 12, 16):
        for _ in range(5):
            f = rng.integers(0, 3, N)
            C = np.array([[f[(i - j) % N] for j in range(N)] for i in range(N)])
            assert R.circulant_rank(list(f)) == R.rank_mod_p(C)
    N = 256
    w = R.root_of_unity(N)
    assert R.circulant_rank([pow(w, i, R.P_NTT) for i in range(N)]) == 1


def test_zero_padded_table_costs_the_mask_ring_but_fourier_extension_costs_the_domain():
    N, L = 1024, 64
    f = R.silu_fp(np.arange(L) - L // 2, 4, 4)
    assert R.circulant_rank(np.r_[f, np.zeros(N - L, dtype=np.int64)]) == N
    c, w = R.fourier_extension(f, N)
    assert len(c) == L
    rng = np.random.default_rng(2)
    for _ in range(200):
        a, x = int(rng.integers(N)), int(rng.integers(L))
        u = (x + a) % N  # the server's view
        val = int((R.server_terms(u, c, w, N) * R.client_secrets(a, L, w, N) % R.P_NTT).sum() % R.P_NTT)
        assert val == int(f[x]) % R.P_NTT


def test_fewer_terms_than_the_linear_complexity_cannot_be_exact():
    """Any decomposition sum_{j<M} G_j(u) s_j(a) has kernel rank <= M; the Hankel window has rank LC."""
    L = 128
    f = R.exp_fp(np.arange(-L, 0), 4, 12)
    lc = R.linear_complexity_of(f)
    assert R.rank_mod_p(R.hankel(f % R.P_NTT, L // 2)) == lc > L // 2 - 2


@pytest.mark.parametrize("b", [3, 4, 5])
def test_requantisation_rank_at_least_the_run_length(b):
    t = np.arange(-(1 << (b + 2)), 1 << (b + 2))
    f = R.requant(t * 3 + 1, b)  # exact integer rounding x -> round(x / 2^b) along a line
    assert R.run_length_bound(f) >= (1 << b) // 3 - 1
    starts = [i for i in range(1, len(f)) if f[i] != f[i - 1]]
    i0, run = starts[0], starts[1] - starts[0]
    H = R.hankel((f[i0:i0 + 2 * run + 1] - f[i0]) % R.P_NTT, run + 1)
    assert R.rank_mod_p(H) >= run  # lemma 3.4: anti-triangular window


@pytest.mark.parametrize("d,D", [(1, 24), (2, 10), (3, 6)])
def test_norm_coupled_gate_has_full_multilevel_rank(d, D):
    w = np.array([1.0, -0.7, 0.4])[:d]
    r = R.multilevel_hankel_rank(lambda h: R.coupled_gate(h, w), d, D, -D)
    assert r >= int(0.95 * D**d)  # ~ full: the cost grows like (domain side)^d, not d x side


def test_rank_contrast_product_separable_coupled():
    """A Beaver product has rank 4, a separable sum of gates adds ranks, a norm-coupled function multiplies them."""
    D = 16
    assert R.multilevel_hankel_rank(lambda h: h[:, 0] * h[:, 1], 2, D, -D) == 4
    assert R.multilevel_hankel_rank(lambda h: R.silu_fp(h, 2, 2).sum(-1), 2, D, -D) <= 2 * D
    rs = R.multilevel_hankel_rank(lambda h: R.rsqrt_fp((h.astype(float) ** 2).sum(-1) + 1.0, 12), 2, D, 3)
    assert rs == D * D
