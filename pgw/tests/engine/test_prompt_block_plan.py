"""The blocks of a prompt trip prepared and finished side by side (``TransformerModel.prompt_block_threads``,
``MaskedBackend.plan_calls`` / ``run_plan`` / ``commit_plan``).

On real store reservations (windowed, chunk and segment boundaries inside the blocks), against the same pass with
the blocks worked on one after the other:

* the logits are those of the plain model, bit for bit;
* the provider receives the same payload bytes for the same linears in the same order: with identical stores that
  means every row was masked with the mask of the same slot, and no slot served two rows;
* the outbound-noise monitor made the same draws and saw the same statistics; no check was skipped;
* a reply that fails its check raises, nothing of the trip is returned, and what the other blocks held is wiped.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core import native
from pgw.core.errors import IntegrityError
from pgw.core.ring import DEFAULT_RING
from pgw.engine import InMemoryPack, LocalComputeClient
from pgw.engine.model import SequenceInput, TransformerModel
from tests.engine.test_trip_engine import _masked
from tests.engine.test_trip_native import _env, _Seeded, _Store
from tests.engine.test_trip_native import store_template as _store_template

pytestmark = pytest.mark.skipif(
    not native.native_available("TripLease", "trip_prepare_into", "unpack_rows_u32"),
    reason="pgw_fast native trip kernels not built")

ROWS = 141


@pytest.fixture(scope="module")
def store_template(qwen_pack: InMemoryPack) -> Iterator[Path]:
    yield from _store_template.__wrapped__(qwen_pack)  # type: ignore[attr-defined]


def _ids(n: int, seed: int) -> list[int]:
    return [int(t) for t in torch.randint(0, 250, (n,), generator=torch.Generator().manual_seed(seed))]


def _run(pack: Any, template: Path, monkeypatch: pytest.MonkeyPatch, threads: int, *, chunked: bool = False,
         client: Any = None, plan: bool = True) -> tuple[torch.Tensor, list[Any], Any, dict[str, float], Any]:
    _env(monkeypatch, True, True)
    st = _Store(template, pack)
    client = client or LocalComputeClient(pack, record=True)
    noise = _Seeded()
    model = _masked(pack, client=client, trip_engine=True, sync_trips=True, noise_monitor=noise)
    be = model.backend
    be.freivalds_rate = 1.0
    be.block_plan = plan
    sent: list[Any] = []
    real_send = be.send_prepared

    async def spy_send(prep: Any) -> Any:  # the requests in the order they are sent, with their bytes
        sent.extend((it.linear, it.rows, bytes(it.x_hat)) for it in prep.request.items)
        return await real_send(prep)

    monkeypatch.setattr(be, "send_prepared", spy_send)
    model.pipeline_blocks = 4
    model.pipeline_lane = 1
    model.prompt_block_threads = threads
    model.prefill_profile = {}
    monkeypatch.setattr(be, "prompt_lane_blocks", lambda: (16, 2))
    res = st.windowed(ROWS + 8, 5, 3, chunked=chunked)
    try:
        cache = model.new_cache(256)
        out = asyncio.run(model.aforward_batch([SequenceInput(_ids(ROWS, 12), cache, res, all_logits=True)]))[0]
        be._join_noise()
        be.join_checks()
        prof = dict((model.prefill_profile or {}).get("last") or {})
        snap = be.stats.snapshot()
    finally:
        model.close()
        st.close()
    rep = noise.report()
    stats = (rep.calls, rep.sampled_calls, rep.samples, rep.rows_checked, rep.duplicate_rows, rep.windows)
    return out, sent, stats, prof, snap


def _plain(pack: Any) -> torch.Tensor:
    from pgw.engine import PlainBackend

    plain = TransformerModel(pack, PlainBackend(pack, DEFAULT_RING))
    try:
        cache = plain.new_cache(256)
        return plain.forward_batch([SequenceInput(_ids(ROWS, 12), cache, all_logits=True)])[0]
    finally:
        plain.close()


@pytest.mark.parametrize("threads", [2, 3])
def test_side_by_side_is_bit_and_byte_identical(qwen_pack: InMemoryPack, store_template: Path,
                                                monkeypatch: pytest.MonkeyPatch, threads: int) -> None:
    ref = _plain(qwen_pack)
    base, base_sent, base_stats, base_prof, _ = _run(qwen_pack, store_template, monkeypatch, 0)
    assert torch.equal(base, ref) and not base_prof.get("side_by_side_trips")
    out, sent, stats, prof, snap = _run(qwen_pack, store_template, monkeypatch, threads)
    layers = qwen_pack.arch.num_layers
    assert prof.get("side_by_side_trips") == 4 * layers and prof.get("block_threads") == threads
    assert prof.get("blocks", 0) >= 4 * layers * 9  # 141 rows in blocks of at most 16
    assert torch.equal(out, ref)  # masked == plain, bit for bit
    assert len(sent) == len(base_sent) and sent == base_sent  # same bytes, same order: same slot for every row
    assert stats == base_stats  # same noise draws and statistics
    assert snap["integrity_failures"] == 0
    # no payload twice: no mask row served two activations rows
    assert len({b for _, _, b in sent}) == len(sent)


def test_incremental_reservation_side_by_side(qwen_pack: InMemoryPack, store_template: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """``mask_reservation = "incremental"`` (chunked windows, parts reserved ahead in the background). Which store
    slots a part gets depends there on background timing with or without this path (two runs of the serial pass
    already differ), so the bytes are not compared: the logits are, and that no mask row served two rows."""
    ref = _plain(qwen_pack)
    out, sent, _, prof, snap = _run(qwen_pack, store_template, monkeypatch, 3, chunked=True)
    assert prof.get("side_by_side_trips", 0) > 0
    assert torch.equal(out, ref) and snap["integrity_failures"] == 0
    rows = [b[i:i + len(b) // n] for _, n, b in sent for i in range(0, len(b), len(b) // n)]
    assert len(rows) == 4 * qwen_pack.arch.num_layers * ROWS and len(set(rows)) == len(rows)


def test_off_switches(qwen_pack: InMemoryPack, store_template: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref = _plain(qwen_pack)
    for threads, plan in ((1, True), (3, False)):  # fewer than two threads, or the plan path off: as before
        out, _, _, prof, _ = _run(qwen_pack, store_template, monkeypatch, threads, plan=plan)
        assert torch.equal(out, ref) and not prof.get("side_by_side_trips")


class _Tamper(LocalComputeClient):
    """Flips one result bit of the ``n``-th request."""

    def __init__(self, pack: Any, n: int):
        super().__init__(pack, record=True)
        self.n = n
        self.seen = 0

    def compute_sync(self, req: Any) -> Any:
        from pgw.wire.messages import ComputeResponse, ComputeResult

        resp = super().compute_sync(req)
        self.seen += 1
        if self.seen != self.n:
            return resp
        first = resp.items[0]
        bad = bytearray(first.y_hat)
        bad[5] ^= 1
        return ComputeResponse(resp.request_id, (ComputeResult(first.linear, first.rows, bytes(bad)),
                                                 *resp.items[1:]))


def test_failed_check_fails_the_pass_and_wipes(qwen_pack: InMemoryPack, store_template: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.engine import backends

    plans: list[Any] = []
    real = backends.MaskedBackend.plan_calls

    def spy(self: Any, calls: Any) -> Any:
        p = real(self, calls)
        if p is not None:
            plans.append(p)
        return p

    monkeypatch.setattr(backends.MaskedBackend, "plan_calls", spy)
    client = _Tamper(qwen_pack, 3)  # the third block of the first trip
    with pytest.raises(IntegrityError):
        _run(qwen_pack, store_template, monkeypatch, 3, client=client)
    assert plans and all(p.state in (2, 3) for p in plans)  # committed (its request wiped by finish) or wiped
    for p in plans:
        for it in p.items:
            assert it.r is None and it.xh is None and it.xq is None
            if p.state == 3:
                assert it.wr is None and it.claim is None
