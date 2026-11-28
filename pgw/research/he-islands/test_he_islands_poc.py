"""Tests for the HE-islands proof of concept (run: ``pytest research/he-islands`` from ``pgw/``)."""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "he_islands_poc", pathlib.Path(__file__).with_name("he_islands_poc.py")
)
poc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poc)


def test_masked_to_lwe_linear_decrypt_is_exact():
    for seed in (1, 2, 3):
        res = poc.demo(d=384, m=48, seed=seed)
        assert res["masked_to_lwe_exact"]
        assert res["planes_exact"]
        assert res["data_dependent_a_exact"]
        assert res["shared_public_a_exact"]


def test_conversion_identity_per_coordinate():
    # (DELTA x_hat - b) - <-a, s> == DELTA x - e  (mod 2^64), coordinate by coordinate
    rng = np.random.default_rng(7)
    s = poc.keygen(rng)
    x = rng.integers(0, 1 << 32, 32, dtype=np.uint64)
    r = rng.integers(0, 1 << 32, 32, dtype=np.uint64)
    a, b, e = poc.encrypt(rng, s, r)
    ca, cb = poc.masked_to_lwe((x + r) & poc.MSG_MASK, a, b)
    with np.errstate(over="ignore"):
        lhs = cb - ca @ s
        rhs = poc.DELTA * x - e
    assert np.array_equal(lhs, rhs)


def test_noise_fits_k32_at_qwen_widths():
    rng = np.random.default_rng(0)
    for d in (18944, 27648):  # Qwen2.5-7B / 32B intermediate widths (the widest linear input)
        w = rng.integers(-127, 128, (8, d)).astype(np.int8)
        assert poc.noise_bound_bits(w) < 31.0  # DELTA / 2 = 2^31
        assert poc.worst_noise_bits(w, rng) < 31.0


def test_predetermined_a_would_leak():
    rng = np.random.default_rng(5)
    s = poc.keygen(rng)
    m1 = rng.integers(0, 1 << 32, 8, dtype=np.uint64)
    m2 = rng.integers(0, 1 << 32, 8, dtype=np.uint64)
    leak = poc.fixed_a_leak(rng, s, m1, m2)
    assert np.array_equal(leak, (m1.astype(np.int64) - m2.astype(np.int64)) % (1 << 32))
