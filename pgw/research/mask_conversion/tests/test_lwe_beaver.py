"""Server-only products under LWE: exactness, worst-case noise, why gadgets are needed, why no public hint."""

import numpy as np
import pytest
from mask_conversion import lwe_beaver as lb


def _setup(k, n=128, size=48, seed=0, lo=-3000, hi=3000):
    rng = np.random.default_rng(seed)
    p = lb.Params(n=n, k=k, eta=4)
    key = lb.keygen(p, rng)
    x = rng.integers(lo, hi, size)
    y = rng.integers(lo, hi, size)
    a, b, tr = lb.client_offline(key, size, rng)
    u = (lb._u64(x) + a) & p.t_mask
    v = (lb._u64(y) + b) & p.t_mask
    return rng, p, key, x, y, u, v, tr


@pytest.mark.parametrize("k", [16, 24, 32])
def test_product_exact_and_noise_within_bound(k):
    _rng, p, key, x, y, u, v, tr = _setup(k, lo=-100, hi=100)
    ct = lb.server_product(p, u, v, tr)
    assert np.array_equal(lb.centred(lb.decrypt(key, ct), k), x * y)
    assert np.abs(lb.noise(key, ct)).max() <= p.product_noise_bound()


def test_product_then_int8_linear_exact():
    rng, p, key, x, y, u, v, tr = _setup(40)
    W = rng.integers(-127, 128, (16, x.size))
    out = lb.server_product(p, u, v, tr).linear(W)
    assert np.array_equal(lb.centred(lb.decrypt(key, out), p.k), W @ (x * y))
    assert np.abs(lb.noise(key, out)).max() <= p.linear_noise_bound(int(np.abs(W).sum(1).max()))


def test_worst_case_bound_guarantees_decryption():
    p = lb.Params(n=64, k=16, eta=4)
    assert p.decrypts(127 * 1024)  # 2^(64-16-1) = 2^47 >> 127 * 1024 * 4 * 513
    assert not lb.Params(n=64, k=56, eta=4).decrypts(127 * 18944)  # K56 at q = 2^64: impossible


def test_naive_scaling_without_gadget_fails():
    """Multiplying Enc(a) by the full ring element v multiplies the noise by up to 2^k: decryption breaks."""
    rng, p, key, x, y, u, v, tr = _setup(40, size=64)
    a_ct = tr.ga.parts[0]  # Enc(a)
    naive = a_ct.scale_rows(lb.centred(v, p.k))  # c * Enc(a) with |c| up to 2^39
    a_dec = lb.decrypt(key, a_ct)
    want = (a_dec * v) & p.t_mask
    assert not np.array_equal(lb.decrypt(key, naive), want)


def test_a_part_is_data_dependent_so_no_public_hint():
    rng, p, key, x, y, u, v, tr = _setup(24)
    W = rng.integers(-127, 128, (8, x.size))
    u2 = (u + lb.U64(1)) & p.t_mask
    assert lb.hint_breaks(p, W, u, v, u2, v, tr)


def test_server_uses_only_its_view():
    """The server's output is a function of (u, v, pre-sent ciphertexts): same view, same ciphertext."""
    _rng, p, key, x, y, u, v, tr = _setup(24)
    c1 = lb.server_product(p, u, v, tr)
    c2 = lb.server_product(p, u.copy(), v.copy(), tr)
    assert np.array_equal(c1.A, c2.A) and np.array_equal(c1.b, c2.b)


def test_required_q_bits_k56_down_proj():
    assert lb.required_q_bits(56, 127 * 18944) == 94  # 7B W_down worst case: q >= 2^94 (beyond one word)
    assert lb.required_q_bits(56, 127 * 27648) == 94
