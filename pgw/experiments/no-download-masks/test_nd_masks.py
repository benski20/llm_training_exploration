"""No-download masks prototype: exactness on real 0.5B weights, equality with pks-v3, tamper cases.

Run: ``cd pgw && PYTHONPATH=src:experiments/no-download-masks python -m pytest experiments/no-download-masks -q``
(under a minute on 4 vCPUs). The real-weight tests are skipped when the pack is not on this machine.
"""

from __future__ import annotations

import os
from pathlib import Path

import nd_masks as nd
import numpy as np
import pytest
from roles import Client, Provider

from pgw.core.errors import IntegrityError
from pgw.hemask import pks

PACK = Path(os.environ.get("PGW_ND_PACK", "/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct"))
LINEARS = PACK / "linears-00000-of-00001.safetensors"
REAL = pytest.mark.skipif(not LINEARS.exists(), reason=f"no pack at {PACK}")
KINDS = ("qkv", "o", "gate_up", "down")
LAY = nd.Layout(64)
FP = "test-fingerprint"


def real_rows(layer: int, rows: int) -> dict[str, np.ndarray]:
    from safetensors import safe_open

    with safe_open(str(LINEARS), "np") as f:
        return {f"{layer}.{k}": np.ascontiguousarray(f.get_tensor(f"linears.{layer}.{k}.weight")[:rows])
                for k in KINDS}


def direct(w8: np.ndarray, r: np.ndarray) -> np.ndarray:
    return (w8.astype(np.int64) @ r.T.astype(np.int64)).T & 0xFFFFFFFF


def setup(weights: dict[str, np.ndarray], lay: nd.Layout = LAY) -> tuple[Provider, Client]:
    provider = Provider(weights, FP, lay)
    hints = provider.publish_hints()
    pins = {lid: nd.hint_digest(h) for lid, h in hints.items()}  # in a product: shipped with the page
    client = Client({lid: w.shape for lid, w in weights.items()}, hints, pins, FP, lay)
    return provider, client


def test_equals_pks_v3_at_256_slots() -> None:
    """At 256 slots per group the functions here are pks-v3's, bit for bit (hint, key, reply, decryption)."""
    lay = nd.Layout(256)
    rng = np.random.default_rng(7)
    m, n, rows = 64, 32, 5
    w8 = rng.integers(-127, 128, (m, n), dtype=np.int8)
    a_seed, ks_seed, seed = b"a" * 32, b"k" * 32, b"s" * 32
    a_ring = nd.ring_rows(a_seed, n, "x", lay)
    assert np.array_equal(a_ring, pks.public_ring_rows(a_seed, n, "x"))
    assert np.array_equal(nd.module_rows(a_ring, lay), pks.a_mlwe_rows(a_ring))
    k_hat = nd.ks_a(ks_seed, lay)
    assert np.array_equal(k_hat, pks.ks_a(ks_seed))
    hs = nd.switched_operand(w8, a_ring, lay)
    hint = nd.build_hint(hs, k_hat, lay)
    assert np.array_equal(hint, pks.compact_hint(hs, k_hat, nd.PAR))
    r = nd.uniform_u32((rows, n), b"r" * 32)
    ct = pks.encrypt_rlwe(r, a_ring, nd.PAR, _seed=seed)
    ref_key = pks.make_reply_key(ct, k_hat, nd.PAR, _seed=seed)
    key = nd.group_keygen(k_hat, lay, seed)
    assert np.array_equal(key.t, ct.t) and np.array_equal(key.beta_hat, ref_key.beta_hat)
    y = nd.provider_gemm(w8, ct.b)
    ref_c0 = pks.provider_reply(y, hs, ref_key.beta_hat, nd.PAR)
    c0 = nd.provider_reply(y, hs, key.beta_hat, lay)
    assert np.array_equal(nd._pack(c0, lay), ref_c0)
    ref_masks = pks.decrypt_pks(ref_c0, hint, ref_key.t_reply, rows, nd.PAR)
    assert np.array_equal(nd.client_decrypt(c0[:, :rows], hint, key, lay), ref_masks)
    assert np.array_equal(ref_masks, direct(w8, r))


@pytest.mark.parametrize("d", [16, 32, 128])
def test_other_layouts_exact(d: int) -> None:
    lay = nd.Layout(d)
    rng = np.random.default_rng(d)
    m, n = lay.pack, lay.rank
    w8 = rng.integers(-127, 128, (m, n), dtype=np.int8)
    provider, client = setup({"x": w8}, lay)
    r = nd.uniform_u32((min(d, 9), n))
    key = client.new_group()
    masks = client.finish("x", provider.maskgen("x", client.request("x", r, key), key.beta_hat), key)
    assert np.array_equal(masks, direct(w8, r))


@REAL
def test_real_weights_bit_exact_client_without_weights() -> None:
    """Real int8 rows of layer 0 (all four linears, real input widths): the client's masks equal ``W8 r``
    computed directly, for every value, with one group key for all linears; the check slots pass."""
    weights = real_rows(0, 2 * LAY.pack)
    provider, client = setup(weights)
    assert not any(isinstance(v, np.ndarray) and v.dtype == np.int8 for v in vars(client).values())
    key = client.new_group()
    for lid, w8 in weights.items():
        r, alpha = nd.add_check_slots(nd.uniform_u32((12, w8.shape[1])), 14)
        masks = client.finish(lid, provider.maskgen(lid, client.request(lid, r, key), key.beta_hat), key)
        assert np.array_equal(masks, direct(w8, r)), lid
        assert nd.require_linearity(masks, alpha).shape == (12, w8.shape[0])


@REAL
def test_tampering_is_caught_and_the_pinned_hint_binds_the_weights() -> None:
    weights = real_rows(0, LAY.pack)
    lid = "0.o"
    w8 = weights[lid]
    provider, client = setup({lid: w8})
    key = client.new_group()
    r, alpha = nd.add_check_slots(nd.uniform_u32((12, w8.shape[1])), 14)
    b = client.request(lid, r, key)
    good = provider.maskgen(lid, b, key.beta_hat)

    # (a) exact additive shift of one mask entry (pks-v3 review, F1): caught by the check slots
    bad = good.copy()
    bad[5, 3] = (bad[5, 3] + np.uint64(16 * 12345)) & np.uint64((1 << 36) - 1)
    masks = client.finish(lid, bad, key)
    diff = (masks - direct(w8, r)) & 0xFFFFFFFF
    assert diff[3, 5] == 12345 and np.count_nonzero(diff) == 1
    with pytest.raises(IntegrityError):
        nd.require_linearity(masks, alpha)

    # (b) the provider computes with other weights, consistently (product AND key-switch operand)
    w_other = w8.copy()
    w_other[5, 7] = np.int8(-w_other[5, 7] if w_other[5, 7] else 1)
    cheat = Provider({lid: w_other}, FP, LAY)
    cheat_c0 = cheat.maskgen(lid, b, key.beta_hat)
    #   against the pinned hint: every slot of the touched block decrypts to noise, the group is refused
    masks = client.finish(lid, cheat_c0, key)
    assert np.count_nonzero(masks[:, 5] != direct(w_other, r)[:, 5]) == masks.shape[0]
    assert np.count_nonzero(masks[:, 5] != direct(w8, r)[:, 5]) == masks.shape[0]
    with pytest.raises(IntegrityError):
        nd.require_linearity(masks, alpha)
    #   a client that took the hint from the same provider (hintless, nothing pinned) is fooled:
    #   it gets exactly W' r and the linearity check passes. This is why the hint must be pinned.
    hint_other = cheat.publish_hints()[lid]
    fooled = nd.client_decrypt(cheat_c0, hint_other, key, LAY)
    assert np.array_equal(fooled, direct(w_other, r)) and nd.linearity_ok(fooled, alpha)

    # (c) a hint with one flipped bit is refused before use
    hints = provider.publish_hints()
    pins = {lid: nd.hint_digest(hints[lid])}
    hints[lid] = hints[lid].copy()
    hints[lid][0, 0, 0, 0] ^= 1
    with pytest.raises(IntegrityError):
        Client({lid: w8.shape}, hints, pins, FP, LAY)


@REAL
def test_check_values_without_weights() -> None:
    """``u W8`` for the online Freivalds check, from transposed products: the client gets ``B W8`` for a
    secret basis ``B``, ties it to verified mask pairs, and checks a masked online product with it."""
    lid = "0.o"
    w8 = real_rows(0, LAY.pack)[lid][:, :LAY.pack * 2]  # 128 x 256 slice: both shapes fit the layout
    m, n = w8.shape
    fwd, tr = lid, lid + "^T"
    provider, client = setup({fwd: w8, tr: np.ascontiguousarray(w8.T)})
    assert LAY.noise_ok(float(np.sqrt((w8.astype(np.float64) ** 2).sum(axis=0)).max()))

    key = client.new_group()
    r, alpha = nd.add_check_slots(nd.uniform_u32((16, n)), 14)
    masks = nd.require_linearity(
        client.finish(fwd, provider.maskgen(fwd, client.request(fwd, r, key), key.beta_hat), key), alpha)
    r = r[:16]

    basis, digits = nd.basis_digits(2, m)
    tkey = client.new_group()
    g_digits = client.finish(tr, provider.maskgen(tr, client.request(tr, digits, tkey), tkey.beta_hat), tkey)
    assert nd.cross_check_digits(digits, g_digits, r[:14], masks[:14])
    g_int = nd.assemble_basis_products(g_digits)
    assert np.array_equal(g_int, basis.astype(np.int64) @ w8.astype(np.int64))  # test only: uses W8

    # a shifted digit product is caught by the cross-check
    g_bad = g_digits.copy()
    g_bad[1, 9] = (g_bad[1, 9] + 1) & 0xFFFFFFFF
    assert not nd.cross_check_digits(digits, g_bad, r[:14], masks[:14])

    # online: today's masked product, checked on the unmasked integers with u = c B
    rng = np.random.default_rng(3)
    xq = rng.integers(-2047, 2048, n)
    x_hat = (xq + r[15]) & 0xFFFFFFFF
    y_hat = provider.linear(fwd, x_hat)
    yq = nd.centred32(y_hat - masks[15])
    assert np.array_equal(yq, w8.astype(np.int64) @ xq)  # test only
    c = [int(v) for v in nd.uniform_u32((2,)) % nd.P31]
    assert nd.freivalds_ok(c, basis, g_int, xq, yq)
    y_bad = y_hat.copy()
    y_bad[17] ^= 1 << 9
    assert not nd.freivalds_ok(c, basis, g_int, xq, nd.centred32(y_bad - masks[15]))


@REAL
def test_noise_budget_real_layers() -> None:
    """Every linear of the model, and every transposed linear, is inside pks-v3's noise budget (1-bit
    margin) at 16 to 256 slots per group."""
    from safetensors import safe_open

    worst_row = worst_col = 0.0
    with safe_open(str(LINEARS), "np") as f:
        for layer in (0, 11, 23):
            for k in KINDS:
                w = f.get_tensor(f"linears.{layer}.{k}.weight").astype(np.float64)
                worst_row = max(worst_row, float(np.sqrt((w * w).sum(axis=1)).max()))
                worst_col = max(worst_col, float(np.sqrt((w * w).sum(axis=0)).max()))
    for d in (16, 64, 256):
        assert nd.Layout(d).noise_ok(worst_row) and nd.Layout(d).noise_ok(worst_col)
