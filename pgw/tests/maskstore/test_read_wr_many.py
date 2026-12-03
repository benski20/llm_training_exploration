"""``W r`` reads of many rows (a prompt block): the chunks read, authenticated and decoded side by side
(``PGW_MASK_READ_THREADS``, ``MaskReservation._read_wr_many``) give exactly the rows of the one-by-one loop, leave
the chunk cache as that loop does, and discard everything when a chunk fails."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pgw.core import RING_K32_A8, RING_K40_A12, RingParams
from pgw.core import native as core_native
from pgw.maskstore import MaskStore
from pgw.maskstore import store as store_mod
from tests.maskstore.conftest import FP, ToyModel, write_segment

pytestmark = pytest.mark.skipif(not core_native.native_available("unpack_rows_u32"), reason="pgw_fast not built")

TAKES = (3, 23, 1, 9, 2, 14, 5)  # from slot 0: mid-chunk starts, a cached first chunk, exact chunk ends
SLOTS = sum(TAKES)


def _pool(monkeypatch: pytest.MonkeyPatch, threads: int) -> None:
    monkeypatch.setenv("PGW_MASK_READ_THREADS", str(threads))
    monkeypatch.setattr(store_mod, "_READ_POOL_N", -1)
    monkeypatch.setattr(store_mod, "_READ_POOL", None)
    monkeypatch.setattr(store_mod, "_READ_MANY_BYTES", 0)


def _takes(res: Any, model: ToyModel, compact: bool) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    out = []
    for n in TAKES:
        for s in model.specs:
            if compact:
                rows, r, wr, _ = res.take_checked(s.id, n, False)
                assert rows == n
            else:
                r, wr = res.take(s.id, n)
            out.append((s.id.key, r.clone(), wr.clone()))
    return out


@pytest.mark.parametrize("ring", [RING_K32_A8, RING_K40_A12], ids=lambda r: r.name)
@pytest.mark.parametrize("compact", [False, True])
def test_side_by_side_reads_equal_one_by_one(open_store: Any, tmp_path: Path, model: ToyModel, ring: RingParams,
                                             compact: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    seed = bytes(range(32))
    many: list[int] = []
    real = store_mod.MaskReservation._read_wr_many

    def spy(self: Any, *a: Any) -> Any:
        many.append(1)
        return real(self, *a)

    monkeypatch.setattr(store_mod.MaskReservation, "_read_wr_many", spy)
    got = {}
    for name, threads in (("one", 0), ("many", 3)):
        _pool(monkeypatch, threads)
        store = open_store(tmp_path / name)  # the same seed in two stores (one store refuses a reused seed)
        write_segment(store, model, SLOTS, ring=ring, chunk_slots=4, write_rows=3, seed=seed)
        many.clear()
        with store.reserve(FP, ring, SLOTS) as res:
            got[name] = _takes(res, model, compact)
        assert bool(many) == (name == "many")
    for (k1, r1, w1), (k2, r2, w2) in zip(got["one"], got["many"], strict=True):
        assert k1 == k2 and torch.equal(r1, r2)
        assert w1.dtype == w2.dtype and torch.equal(w1, w2)
        assert torch.equal(w1.to(torch.int64), model.wr(k1, r1, ring))


def test_a_failing_chunk_discards_the_read(store: MaskStore, model: ToyModel,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    ring = RING_K32_A8
    _pool(monkeypatch, 3)
    write_segment(store, model, SLOTS, ring=ring, chunk_slots=4, write_rows=3)
    fast = core_native.fast
    real = fast.unpack_rows_u32
    calls: list[int] = []
    dests: list[np.ndarray] = []
    real_empty = np.empty

    def flaky(*a: Any) -> np.ndarray:
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return real(*a)

    def spy_empty(*a: Any, **k: Any) -> np.ndarray:
        arr = real_empty(*a, **k)
        dests.append(arr)
        return arr

    lid = model.specs[0].id
    out_m = model.specs[0].out_features
    with store.reserve(FP, ring, SLOTS) as res:
        res.take_checked(lid, 2, False)
        monkeypatch.setattr(fast, "unpack_rows_u32", flaky)
        monkeypatch.setattr(store_mod.np, "empty", spy_empty)
        with pytest.raises(RuntimeError):
            res.take_checked(lid, 21, False)
        mine = [d for d in dests if d.shape == (21, out_m) and d.dtype == np.uint32]
        assert mine and all(not d.any() for d in mine)
        monkeypatch.setattr(fast, "unpack_rows_u32", real)
        # the failed rows are burned; the rows after them are still exact (no stale chunk left in the cache)
        rows, r, wr, _ = res.take_checked(lid, 9, False)
        assert rows == 9 and torch.equal(wr.to(torch.int64), model.wr(lid.key, r, ring))
