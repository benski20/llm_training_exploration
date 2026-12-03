"""The row-block engine of prompt passes (``pgw_fast`` ``attend_rowblock``) and the row ranges of the multi-row
float ops (``float_ops = "native"``).

A prompt pass of the v1 formulation ran one unit per (row, KV head), and every unit streamed that KV head's whole
prefix of keys and values from memory. The row-block engine lets eight consecutive rows share one pass over the
keys and one over the values, tile by tile; every row still computes each score alone and adds ``e_j v_j`` in
position order from 0, so the bits are those of the per-row units for any thread count. The SiLU gate, the norms
and the residual adds of a multi-row pass run in row ranges on the native pool: element-wise per row, the same
bits. AVX-512 only for the attention; elsewhere the switch changes nothing and the tests compare a path with itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pgw.core import RING_K40_A12, native
from pgw.engine import InMemoryPack, PlainBackend, TransformerModel
from pgw.engine.model import NativeFloatOps, native_float_available

pytestmark = pytest.mark.skipif(
    not (native_float_available() and native.native_available("attn_set_rowblock")),
    reason="pgw_fast without the row-block attention engine")


@pytest.mark.parametrize(("nh", "kvh", "hd"), [(28, 4, 128), (14, 2, 64), (6, 2, 32)])
@pytest.mark.parametrize("bf16", [False, True], ids=["f32", "bf16"])
def test_rowblock_gives_the_bits_of_per_row_units(nh: int, kvh: int, hd: int, bf16: bool) -> None:
    fast = native.fast
    rng = np.random.default_rng(11)
    cap = 720
    attend = fast.float_rope_attend_bf16 if bf16 else fast.float_rope_attend
    base_k = rng.standard_normal((1, cap, kvh, hd), dtype=np.float32)
    base_v = rng.standard_normal((1, cap, kvh, hd), dtype=np.float32)
    if bf16:
        def to16(a: np.ndarray) -> np.ndarray:
            out = np.empty(a.size, dtype=np.uint16)
            fast.bf16_round(a.reshape(-1), out)
            return out.reshape(a.shape)
        base_k, base_v = to16(base_k), to16(base_v)
    try:
        # a pass from position 0, passes that do and do not fill their last block of rows, one row
        for rows, start in ((1, 0), (9, 0), (40, 0), (17, 300), (64, 656), (33, 512), (8, 700)):
            y = rng.standard_normal((rows, (nh + 2 * kvh) * hd), dtype=np.float32)
            cos = rng.standard_normal((rows, hd), dtype=np.float32)
            sin = rng.standard_normal((rows, hd), dtype=np.float32)
            want = np.empty((rows, nh * hd), dtype=np.float32)
            fast.attn_set_rowblock(2)
            k0, v0 = base_k.copy(), base_v.copy()
            attend(y, cos, sin, k0, v0, 0, start, nh, hd ** -0.5, want, threads=1, block=0)
            for threads in (1, 2, 3, 8, 13):
                for mode in (1, 0):
                    got = np.empty_like(want)
                    fast.attn_set_rowblock(mode)
                    k1, v1 = base_k.copy(), base_v.copy()
                    attend(y, cos, sin, k1, v1, 0, start, nh, hd ** -0.5, got, threads=threads, block=0)
                    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (rows, start, threads, mode)
                    assert np.array_equal(k1, k0) and np.array_equal(v1, v0)
    finally:
        fast.attn_set_rowblock(0)


def test_multi_row_float_ops_match_one_row_at_a_time() -> None:
    """Row ranges on the pool (a pass of many wide rows) == the same ops called row by row."""
    fast = native.fast
    rng = np.random.default_rng(3)
    rows, n, inter = 40, 7168, 9472
    h = rng.standard_normal((rows, n), dtype=np.float32) * 3
    y = rng.standard_normal((rows, n), dtype=np.float32)
    w = rng.standard_normal(n, dtype=np.float32)
    gu = rng.standard_normal((rows, 2 * inter), dtype=np.float32) * 4

    def per_row(fn, outs, *ins):  # type: ignore[no-untyped-def]
        for t in range(rows):
            fn(*[a[t:t + 1] for a in ins], *[o[t:t + 1] for o in outs])

    a, b = np.empty_like(h), np.empty_like(h)
    fast.float_rms_norm(h, w, 1e-6, a)
    per_row(lambda x, o: fast.float_rms_norm(x, w, 1e-6, o), [b], h)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    h2a, h2b = np.empty_like(h), np.empty_like(h)
    fast.float_add_rms_norm(h, y, w, 1e-6, h2a, a)
    per_row(lambda x, z, ho, o: fast.float_add_rms_norm(x, z, w, 1e-6, ho, o), [h2b, b], h, y)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    assert np.array_equal(h2a.view(np.uint32), h2b.view(np.uint32))
    fast.float_add(h, y, a)
    per_row(fast.float_add, [b], h, y)
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))
    sa, sb = np.empty((rows, inter), dtype=np.float32), np.empty((rows, inter), dtype=np.float32)
    fast.float_silu_mul(gu, sa)
    per_row(fast.float_silu_mul, [sb], gu)
    assert np.array_equal(sa.view(np.uint32), sb.view(np.uint32))
    fast.float_silu_mul(gu, sb, 4)  # the decode driver's column split
    assert np.array_equal(sa.view(np.uint32), sb.view(np.uint32))


@pytest.mark.parametrize("bf16", [False, True], ids=["f32", "bf16"])
def test_model_logits_identical_with_rowblock(bf16: bool, qwen_pack: InMemoryPack) -> None:
    """A prompt in one pass, the same prompt in chunks, and decode rows: forced row blocks == never, bit for bit."""
    fast = native.fast
    ids = torch.tensor([(7 * i) % 250 + 3 for i in range(90)])
    outs = []
    try:
        for mode, threads, cut in ((2, 1, 90), (1, 1, 90), (1, 5, 90), (1, 3, 40), (0, 6, 90)):
            fast.attn_set_rowblock(mode)
            model = TransformerModel(qwen_pack, PlainBackend(qwen_pack, RING_K40_A12))
            model.float_ops = NativeFloatOps(attn_block=0, kv_bf16=bf16, attn_threads=threads)
            cache = model.new_cache(128)
            first = [model.forward(ids[lo:lo + cut], cache, all_logits=True) for lo in range(0, 90, cut)]
            run = [torch.cat(first, dim=0)]
            for t in (5, 9, 11, 200):
                run.append(model.forward(torch.tensor([t]), cache, all_logits=True))
            outs.append(run)
    finally:
        fast.attn_set_rowblock(0)
    for run in outs[1:]:
        for a, b in zip(run, outs[0], strict=True):
            assert torch.equal(a, b)
