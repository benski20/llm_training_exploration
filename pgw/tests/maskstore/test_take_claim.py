"""``MaskReservation.take_claim``: the rows are claimed in call order (the cursor moves there), derived later on any
thread, exactly once.

* a claim's ``(r, W r)`` are the rows ``take_checked`` returns for the same calls (same slots for the same rows),
  whatever the order or thread the claims are derived in, across chunk and segment boundaries, with the native span
  read and without it;
* a claim is used once: derived or discarded, never both, never twice; closing the reservation burns what was not
  derived and waits for a derivation in progress;
* a corrupt chunk fails closed: nothing is returned and nothing unauthenticated is left in the output.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pgw.core import RING_K32_A8, RING_K40_A12, RingParams
from pgw.core import native as core_native
from pgw.core.errors import MaskReuseError, MaskStoreError
from pgw.maskstore import MaskStore
from pgw.maskstore import store as store_mod
from tests.maskstore.conftest import FP, ToyModel, write_segment

pytestmark = pytest.mark.skipif(not core_native.native_available("unpack_rows_u32"), reason="pgw_fast not built")

SEEDS = (bytes(range(32)), bytes(range(1, 33)))
SIZES = (1, 6, 4, 3, 5, 2)  # 21 rows per linear over two 11-slot segments with 4-slot chunks


def _fill(store: MaskStore, model: ToyModel, ring: RingParams) -> None:
    for seed in SEEDS:
        write_segment(store, model, 11, ring=ring, chunk_slots=4, write_rows=3, seed=seed)


def _calls(model: ToyModel) -> list[tuple[Any, int]]:
    return [(s.id, n) for n in SIZES for s in model.specs]


def _old(res: Any, model: ToyModel) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
    out = []
    for lid, n in _calls(model):
        left = n
        while left:
            rows, r, wr, _ = res.take_checked(lid, left, False)
            out.append((rows, r.clone(), wr.clone()))
            left -= rows
    return out


def _claims(res: Any, model: ToyModel) -> list[Any]:
    out = []
    for lid, n in _calls(model):
        left = n
        while left:
            rows, claim, chk = res.take_claim(lid, left, False)
            assert chk is None and claim.rows == rows
            out.append(claim)
            left -= rows
    return out


@pytest.mark.parametrize("ring", [RING_K32_A8, RING_K40_A12], ids=lambda r: r.name)
@pytest.mark.parametrize("span", [True, False], ids=["native-span", "python"])
def test_claims_are_the_rows_take_checked_returns(open_store: Callable[..., MaskStore], tmp_path: Path,
                                                  model: ToyModel, ring: RingParams, span: bool,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = open_store(tmp_path / "a"), open_store(tmp_path / "b")  # the same seeds: the same masks, slot for slot
    _fill(a, model, ring)
    _fill(b, model, ring)
    if not span:
        monkeypatch.setattr(store_mod, "_native_open_span", False)
    with a.reserve(FP, ring, 22) as res:
        want = _old(res, model)
    with b.reserve(FP, ring, 22) as res:
        claims = _claims(res, model)
        assert [c.rows for c in claims] == [rows for rows, _, _ in want]
        got: list[Any] = [None] * len(claims)

        def work(idx: list[int]) -> None:
            for i in idx:
                got[i] = claims[i].derive()

        order = list(range(len(claims)))[::-1]  # derived last to first, on three threads
        threads = [threading.Thread(target=work, args=(order[k::3],)) for k in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert sum(rows for rows, _, _ in want) == len(model.specs) * sum(SIZES)
    for (rows, r, wr), (r2, wr2) in zip(want, got, strict=True):
        assert r2.shape[0] == rows and wr2.dtype == wr.dtype
        assert torch.equal(r, r2) and torch.equal(wr, wr2)


def test_claims_and_takes_share_one_cursor(store: MaskStore, model: ToyModel) -> None:
    ring = RING_K32_A8
    write_segment(store, model, 11, ring=ring, chunk_slots=4, write_rows=3)
    lid = model.specs[0].id
    with store.reserve(FP, ring, 11) as res:
        _, r0, wr0, _ = res.take_checked(lid, 2, False)  # slots 0-1
        rows, claim, _ = res.take_claim(lid, 5, False)  # slots 2-6
        _, r2, wr2, _ = res.take_checked(lid, 3, False)  # slots 7-9: taken before the claim is derived
        r1, wr1 = claim.derive()
        assert rows == 5 and int(res.remaining(lid)) == 1
    key = lid.key
    for r, wr in ((r0, wr0), (r1, wr1), (r2, wr2)):
        assert torch.equal(wr.to(torch.int64), model.wr(key, r, ring))
    rs = torch.cat([r0, r1, r2])
    assert len({tuple(row.tolist()) for row in rs}) == 10  # ten different rows: none handed out twice


def test_claim_is_single_use(store: MaskStore, model: ToyModel) -> None:
    ring = RING_K32_A8
    write_segment(store, model, 11, ring=ring, chunk_slots=4, write_rows=3)
    lid = model.specs[0].id
    res = store.reserve(FP, ring, 11)
    _, c1, _ = res.take_claim(lid, 3, False)
    _, c2, _ = res.take_claim(lid, 3, False)
    _, c3, _ = res.take_claim(lid, 3, False)
    c1.derive()
    with pytest.raises(MaskReuseError):
        c1.derive()
    c2.discard()
    c2.discard()  # idempotent
    with pytest.raises(MaskReuseError):
        c2.derive()
    assert int(res.remaining(lid)) == 2  # discarded rows stay consumed
    res.close()
    with pytest.raises(MaskReuseError):
        c3.derive()  # the reservation burned them
    assert not any(c3._rkey)  # and the claim's key copy is gone


def test_close_waits_for_a_derivation_in_progress(store: MaskStore, model: ToyModel,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    ring = RING_K32_A8
    write_segment(store, model, 11, ring=ring, chunk_slots=4, write_rows=3)
    lid = model.specs[0].id
    res = store.reserve(FP, ring, 11)
    _, claim, _ = res.take_claim(lid, 6, False)
    inside, go = threading.Event(), threading.Event()
    real = store_mod.MaskClaim._read_wr

    def slow(self: Any, k: int) -> torch.Tensor:
        inside.set()
        assert go.wait(10)
        return real(self, k)

    monkeypatch.setattr(store_mod.MaskClaim, "_read_wr", slow)
    got: list[Any] = []
    t = threading.Thread(target=lambda: got.append(claim.derive()))
    t.start()
    assert inside.wait(10)
    closed = threading.Event()
    closer = threading.Thread(target=lambda: (res.close(), closed.set()))
    closer.start()
    assert not closed.wait(0.3)  # close does not pull the segment from under the read
    go.set()
    t.join(10)
    closer.join(10)
    assert closed.is_set() and len(got) == 1
    r, wr = got[0]
    assert torch.equal(wr.to(torch.int64), model.wr(lid.key, r, ring))


@pytest.mark.parametrize("span", [True, False], ids=["native-span", "python"])
def test_corrupt_chunk_fails_closed(store: MaskStore, model: ToyModel, span: bool,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    ring = RING_K32_A8
    write_segment(store, model, 11, ring=ring, chunk_slots=4, write_rows=3)
    if not span:
        monkeypatch.setattr(store_mod, "_native_open_span", False)
    lid = model.specs[0].id
    outs: list[np.ndarray] = []
    real_empty = np.empty

    def spy_empty(*a: Any, **kw: Any) -> np.ndarray:
        arr = real_empty(*a, **kw)
        outs.append(arr)
        return arr

    with store.reserve(FP, ring, 11) as res:
        _, claim, _ = res.take_claim(lid, 7, False)  # slots 0-6: chunks 0 and 1
        seg = claim._seg
        ref = seg.layout.wr_chunk(claim._li, 1)
        with open(seg._f.name, "r+b") as f:  # flip one ciphertext bit of the second chunk
            f.seek(ref.offset + 3)
            byte = f.read(1)
            f.seek(ref.offset + 3)
            f.write(bytes([byte[0] ^ 1]))
        monkeypatch.setattr(store_mod.np, "empty", spy_empty)
        with pytest.raises(MaskStoreError, match="failed authentication"):
            claim.derive()
        monkeypatch.undo()
        assert outs and all(not o.any() for o in outs)  # the first chunk's rows are gone too
        with pytest.raises(MaskReuseError):
            claim.derive()
        assert int(res.remaining(lid)) == 4  # the rows stay consumed
