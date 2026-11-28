"""Tests of the garbled-LUT prototype. Run from ``pgw/``: ``python -m pytest research/prepared_material -q``."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gc_lut as g  # noqa: E402

RNG = np.random.default_rng(20261128)


@pytest.fixture(scope="module")
def silu() -> np.ndarray:
    return g.silu_table()


def test_silu_table_shape(silu):
    assert silu.shape == (4096,) and silu.min() >= 0 and silu.max() < 4096
    assert silu[0] == 0 and silu[256] == round(1 / (1 + np.exp(-1)) * 256)  # silu(0) = 0, silu(1) * 256


def test_plaintext_masked_table_exposes_shift(silu):
    """A single evaluator holding T[u] = f(u - r) + s recovers r exactly, hence x = u - r."""
    for _ in range(20):
        r, s = int(RNG.integers(4096)), int(RNG.integers(4096))
        t = g.masked_table(silu, r, s)
        cands = g.recover_shift(t, silu)
        assert cands == [r]
        x = int(RNG.integers(4096))
        u = (x + r) % 4096  # what the server computed
        assert (u - cands[0]) % 4096 == x  # the activation is exposed


def test_affine_table_does_not_expose_shift():
    """For an affine f the differences are constant: every r is consistent (why linear layers are safe)."""
    f = np.mod(3 * np.arange(4096) + 7, 4096)
    t = g.masked_table(f, 1234, 99)
    assert len(g.recover_shift(t, f)) == 4096


@pytest.mark.parametrize("n", [4, 8])
def test_garbled_lut_labels_mode_small(n):
    table = RNG.integers(0, 4096, size=2 ** n)
    delta = g.new_delta(RNG)
    inp, out = g.new_wires(n, delta, RNG), g.new_wires(12, delta, RNG)
    gl = g.garble_lut(table, inp, gate=1, mode="labels", out=out)
    assert gl.nbytes == 2 ** n * 12 * 16
    for x in range(2 ** n):
        assert g.decode_bits(g.eval_lut(gl, g.encode_input(x, inp)), out) == table[x]


def test_garbled_silu_12bit_masked_mode(silu):
    """The full 12-bit SiLU table, output released as a one-time-padded value (8 B per row here)."""
    delta = g.new_delta(RNG)
    inp = g.new_wires(12, delta, RNG)
    s = int(RNG.integers(4096))
    gl = g.garble_lut(silu, inp, gate=7, mode="masked", out_mask=s)
    assert gl.nbytes == 4096 * 8  # 2^n rows x payload: the naive size (12-bit payload packed would be 6 KB)
    for x in RNG.integers(0, 4096, size=16):
        y_masked = int.from_bytes(g.eval_lut(gl, g.encode_input(int(x), inp)), "little")
        assert (y_masked - s) % 4096 == silu[x]


def test_other_rows_stay_closed(silu):
    """With the labels of x the evaluator's key opens only row colour(x): other rows decrypt to junk."""
    n = 8
    table = silu[:256]
    delta = g.new_delta(RNG)
    inp, out = g.new_wires(n, delta, RNG), g.new_wires(12, delta, RNG)
    gl = g.garble_lut(table, inp, gate=3, mode="labels", out=out)
    labels = g.encode_input(5, inp)
    c = sum(g._lsb(l) << i for i, l in enumerate(labels))
    other = g.GarbledLUT(gl.gate, n, gl.rows[:])
    other.rows[c] = gl.rows[(c + 1) % 256]  # make the evaluator's key open a different row
    with pytest.raises(g.IntegrityError):
        g.decode_bits(g.eval_lut(other, labels), out)


def test_forged_output_label_is_caught():
    n = 4
    table = RNG.integers(0, 4096, size=16)
    delta = g.new_delta(RNG)
    inp, out = g.new_wires(n, delta, RNG), g.new_wires(12, delta, RNG)
    gl = g.garble_lut(table, inp, gate=2, mode="labels", out=out)
    payload = bytearray(g.eval_lut(gl, g.encode_input(3, inp)))
    payload[0] ^= 2  # flip a bit of output label 0 (not the colour bit)
    with pytest.raises(g.IntegrityError):
        g.decode_bits(bytes(payload), out)


def test_arith_labels_gemm_and_mac():
    al = g.ArithLabels(RNG)
    w = RNG.integers(-127, 128, size=(6, 10)).astype(np.int8)
    x = RNG.integers(-2048, 2048, size=10)
    lab, a = al.encode(x)
    out = al.gemm(w, lab)
    y = al.decode(out, al.expected_offsets(w, a))
    assert np.array_equal(y, w.astype(np.int64) @ x)


def test_arith_labels_catch_wrong_matrix_and_label_arithmetic():
    al = g.ArithLabels(RNG)
    w = RNG.integers(-127, 128, size=(6, 10)).astype(np.int8)
    x = RNG.integers(-2048, 2048, size=10)
    lab, a = al.encode(x)
    exp = al.expected_offsets(w, a)
    w2 = w.copy()
    w2[0, 0] += 1  # a different public matrix
    with pytest.raises(g.IntegrityError):
        al.decode(al.gemm(w2, lab), exp)
    bad = al.gemm(w, lab)
    bad[2] = bad[2] + lab[4]  # add another input's label: a valid-looking linear combination
    with pytest.raises(g.IntegrityError):
        al.decode(bad, exp)
