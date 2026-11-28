"""Hybrid fused items on the service trip lane (item table v4; opt-in prototype): 1 + L + sequential layers trips.

A tiny 4-layer Qwen pack with layers 1 and 2 converted (closed-form surrogate tables) runs over a real
``LaneManager`` serving the hybrid weight set's item table: masked == plain bit for bit, exactly ``1 + L + 2`` lane
calls per pass, the ticket's item-table version 4, no masked row sent twice, tampering caught.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core.errors import IntegrityError
from pgw.engine import InMemoryPack
from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2PlainBackend
from pgw.engine.fused2_lane import LaneFused2Provider, items_of, single_multipliers
from pgw.engine.fused_parallel import HybridWeights
from pgw.service.fused2_lane import ITEMS_V4, Fused2LaneEntry, fused2_items
from tests.engine.test_fused2_lane import RING, _Lane, sock_dir  # noqa: F401  (fixture)
from tests.engine.test_fused_hybrid import L4, _model, _surrogate
from tests.engine.test_fused_parallel_lane import _gen

from .conftest import save_tiny_variant

fast = pytest.importorskip("pgw_fast")
if not hasattr(fast, "TripChannel"):
    pytest.skip("pgw_fast without the lane client", allow_module_level=True)


@pytest.fixture(scope="module")
def pack4(tmp_path_factory: pytest.TempPathFactory) -> InMemoryPack:
    d = save_tiny_variant(tmp_path_factory.mktemp("h4lane"), "qwen2", 11, num_hidden_layers=L4)
    return InMemoryPack.from_hf(d, name="tiny-qwen2-4")


@pytest.fixture(scope="module", params=["G", "stale"])
def hw(request: pytest.FixtureRequest, pack4: InMemoryPack) -> HybridWeights:
    stale = (2,) if request.param == "stale" else ()
    return HybridWeights(pack4, surrogate=_surrogate(pack4, [1, 2], stale=stale), head=True)


@pytest.fixture(scope="module")
def entry(hw: HybridWeights) -> Fused2LaneEntry:
    return Fused2LaneEntry.from_weights(hw, RING, device="cpu", max_rows=8)


def _provider(lane: _Lane, w: Any) -> LaneFused2Provider:
    t = lane.mgr.open_ticket(None, lane.entry.fingerprint)
    assert t["fused2_items"] == ITEMS_V4
    ch = fast.TripChannel.connect_service_uds(t["socket"], bytes.fromhex(t["ticket"]), 30.0, 8, 0)
    return LaneFused2Provider(ch, t["linears"], items_of(w), RING.k, max_rows=8, hmul=single_multipliers(w))


def test_item_table_v4(hw: HybridWeights, entry: Fused2LaneEntry) -> None:
    items = fused2_items(hw)
    assert len(items) == hw.trips_per_pass() + 1  # + the head-fold pair item of the last trip's logit rows
    assert entry.items_version == ITEMS_V4
    assert [it.name for it in items] == [a.key + ("+" + b.key if b is not None else "") for a, b in hw.trip_plan()]


def test_hybrid_over_the_lane_equals_plain(pack4: InMemoryPack, hw: HybridWeights, entry: Fused2LaneEntry,
                                          sock_dir: Path) -> None:  # noqa: F811
    ref = _gen(_model(pack4, Fused2PlainBackend(RING), hw, True))
    lane = _Lane(entry, sock_dir, shm=False)
    try:
        prov = _provider(lane, hw)
        be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(hw, RING))  # type: ignore[arg-type]
        got = _gen(_model(pack4, be, hw, True))
        assert prov.calls == 4 * (1 + L4 + 2)
        rows = [b[i:i + 7 * 16] for _, _, b in lane.bodies for i in range(0, len(b), 7 * 64)]
        assert len(rows) == len(set(rows))
        prov.close()
    finally:
        lane.close()
    for a, b in zip(ref, got, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("what", ["H", "Z"])
def test_hybrid_lane_tamper_detected(pack4: InMemoryPack, hw: HybridWeights, entry: Fused2LaneEntry,
                                     sock_dir: Path, what: str) -> None:  # noqa: F811
    lane = _Lane(entry, sock_dir, shm=False, evil=what)
    try:
        prov = _provider(lane, hw)
        be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(hw, RING))  # type: ignore[arg-type]
        with pytest.raises(IntegrityError):
            _gen(_model(pack4, be, hw, True), steps=1)
        prov.close()
    finally:
        lane.close()
