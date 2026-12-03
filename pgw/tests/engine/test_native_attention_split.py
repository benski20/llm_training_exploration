"""The split engine of long-context decode passes (``pgw_fast`` ``attend_split``; ``float_ops = "native"``).

A decode row of the v1 formulation is one unit per KV head whatever the context (4 at 7B), so more threads than
KV heads had nothing to take. The split engine cuts the scores and the exponentials into chunks of positions
and the value sums into ranges of columns; every float operation is the one the whole-prefix unit does, on the
same operands in the same order, so the bits are the same for any thread count. It only runs with AVX-512;
elsewhere the switch changes nothing and these tests compare a path with itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pgw.core import RING_K40_A12, native
from pgw.engine import InMemoryPack, PlainBackend, TransformerModel
from pgw.engine.model import NativeFloatOps, native_float_available

pytestmark = pytest.mark.skipif(
    not (native_float_available() and native.native_available("attn_set_split")),
    reason="pgw_fast without the split attention engine")


@pytest.mark.parametrize(("nh", "kvh", "hd"), [(28, 4, 128), (14, 2, 64), (6, 2, 32)])
def test_split_gives_the_bits_of_whole_prefix_units(nh: int, kvh: int, hd: int) -> None:
    fast = native.fast
    rng = np.random.default_rng(5)
    length = 1300
    k = rng.standard_normal((length, kvh, hd), dtype=np.float32)
    v = rng.standard_normal((length, kvh, hd), dtype=np.float32)
    try:
        for rows, start in ((1, 0), (1, 127), (1, 128), (2, 500), (1, 1299), (3, 1297)):
            q = rng.standard_normal((rows, nh, hd), dtype=np.float32)
            want = np.empty((rows, nh * hd), dtype=np.float32)
            fast.attn_set_split(2)
            fast.float_attend(q, k, v, start, hd ** -0.5, want, threads=1)
            for threads in (1, 2, 3, 8, 13):
                for mode in (1, 0):
                    got = np.empty_like(want)
                    fast.attn_set_split(mode)
                    fast.float_attend(q, k, v, start, hd ** -0.5, got, threads=threads)
                    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (rows, start, threads, mode)
    finally:
        fast.attn_set_split(0)


@pytest.mark.parametrize("bf16", [False, True], ids=["f32", "bf16"])
def test_model_logits_identical_with_split(bf16: bool, qwen_pack: InMemoryPack) -> None:
    """A prompt and decode rows through the model: forced split == never split, bit for bit."""
    fast = native.fast
    ids = torch.tensor([(7 * i) % 250 + 3 for i in range(90)])
    outs = []
    try:
        for mode, threads in ((2, 1), (1, 1), (1, 5), (0, 6)):
            fast.attn_set_split(mode)
            model = TransformerModel(qwen_pack, PlainBackend(qwen_pack, RING_K40_A12))
            model.float_ops = NativeFloatOps(attn_block=0, kv_bf16=bf16, attn_threads=threads)
            cache = model.new_cache(128)
            run = [model.forward(ids, cache, all_logits=True)]
            for t in (5, 9, 11, 200):
                run.append(model.forward(torch.tensor([t]), cache, all_logits=True))
            outs.append(run)
    finally:
        fast.attn_set_split(0)
    for run in outs[1:]:
        for a, b in zip(run, outs[0], strict=True):
            assert torch.equal(a, b)
