"""Long prompt trips in blocks the trip lane takes (``TransformerModel.pipeline_lane``, ``PGW_PROMPT_LANE``).

* the block count: the fewest blocks whose rows each fit one lane call, never fewer than ``pipeline_blocks``; a trip
  that already fits is left exactly as it was (every block in flight);
* a prompt pass split this way gives the logits of the unsplit pass and of the plain model bit for bit, takes each
  session's masks in row order and exactly once, never has more blocks in flight than the lane has connections, and
  sends the provider the same rows per linear in total.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
import torch

from pgw.core import DEFAULT_RING
from pgw.core.types import LINEAR_ORDER, LinearId, LinearKind
from pgw.engine import InMemoryPack, LocalMaskReservation
from pgw.engine.backends import LinearCall
from pgw.engine.model import SequenceInput, TransformerModel
from tests.engine.conftest import plain_and_masked


def _ids(n: int, seed: int) -> list[int]:
    return [int(t) for t in torch.randint(0, 250, (n,), generator=torch.Generator().manual_seed(seed))]


def _plain_ref(plain: TransformerModel, steps: list[list[int]]) -> torch.Tensor:
    cache = plain.new_cache(256)
    out = None
    for ids in steps:
        out = plain.forward_batch([SequenceInput(ids, cache, all_logits=True)])[0]
    assert out is not None
    return out


class _Lane:
    """A backend stand-in announcing a lane capacity."""

    def __init__(self, rows: int, flight: int):
        self.cap = (rows, flight)

    def prompt_lane_blocks(self) -> tuple[int, int]:
        return self.cap


def _calls(*rows: int) -> list[LinearCall]:
    lid = LinearId(0, LinearKind.QKV)
    return [LinearCall(lid, torch.zeros(n, 4)) for n in rows]


def test_block_count() -> None:
    m = TransformerModel.__new__(TransformerModel)
    m.pipeline_lane = 0
    assert m._prompt_blocks(_Lane(256, 4), _calls(4000), 4) == (4, 0)  # off: as always
    m.pipeline_lane = 1
    assert m._prompt_blocks(object(), _calls(4000), 4) == (4, 0)  # a backend without a lane
    assert m._prompt_blocks(_Lane(0, 0), _calls(4000), 4) == (4, 0)  # no lane open / no multi calls
    assert m._prompt_blocks(_Lane(256, 4), _calls(1024), 4) == (4, 0)  # fits already: untouched
    assert m._prompt_blocks(_Lane(256, 4), _calls(1025), 4) == (5, 4)
    assert m._prompt_blocks(_Lane(256, 4), _calls(4000), 4) == (16, 4)
    assert m._prompt_blocks(_Lane(256, 2), _calls(4096), 2) == (16, 2)
    # two prompts and a decode row in one pass: every block (the 1-row call rides in block 0) fits one call
    nb, flight = m._prompt_blocks(_Lane(16, 3), _calls(1, 41, 23), 4)
    assert flight == 3
    parts, _ = TransformerModel._split_blocks(_calls(1, 41, 23), nb)
    assert max(sum(int(c.x.shape[0]) for c in blk) for blk in parts) <= 16
    fewer, _ = TransformerModel._split_blocks(_calls(1, 41, 23), nb - 1)
    assert max(sum(int(c.x.shape[0]) for c in blk) for blk in fewer) > 16  # and it is the fewest
    m.pipeline_lane = 8  # a row cap below the lane's capacity
    assert m._prompt_blocks(_Lane(256, 4), _calls(100), 4) == (13, 4)
    m.pipeline_lane = 1000  # never above the capacity
    assert m._prompt_blocks(_Lane(256, 4), _calls(4000), 4) == (16, 4)
    # more calls than a lane call has rows: left alone
    m.pipeline_lane = 1
    assert m._prompt_blocks(_Lane(2, 4), _calls(9, 9, 9), 4) == (4, 0)


@pytest.mark.parametrize(("cap", "flight"), [(8, 2), (5, 1), (16, 4)])
def test_lane_blocks_bitwise_equal(qwen_pack: InMemoryPack, cap: int, flight: int,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    plain, masked, client = plain_and_masked(qwen_pack, DEFAULT_RING, record=True)
    _, base, base_client = plain_and_masked(qwen_pack, DEFAULT_RING, record=True)
    masked.pipeline_blocks = base.pipeline_blocks = 4
    masked.pipeline_lane = 1
    be = masked.backend
    monkeypatch.setattr(be, "prompt_lane_blocks", lambda: (cap, flight))
    seen: list[list[tuple[int, int]]] = []
    real_prepare, real_send, real_finish = be.prepare_calls, be.send_prepared, be.finish_prepared
    live = [0, 0]  # prepared and not yet finished: now, most

    def spy_prepare(calls: Any) -> Any:
        seen.append([(id(c.session), int(c.x.shape[0])) for c in calls])
        live[0] += 1
        live[1] = max(live[1], live[0])
        return real_prepare(calls)

    def spy_finish(prep: Any, response: Any, remote_s: float) -> Any:
        live[0] -= 1
        return real_finish(prep, response, remote_s)

    async def slow_send(prep: Any) -> Any:
        await asyncio.sleep(0.001)  # let the engine run ahead as far as it will
        return await real_send(prep)

    monkeypatch.setattr(be, "prepare_calls", spy_prepare)
    monkeypatch.setattr(be, "finish_prepared", spy_finish)
    monkeypatch.setattr(be, "send_prepared", slow_send)
    head, p1, p2 = _ids(5, 11), _ids(141, 12), _ids(63, 13)
    refs = [_plain_ref(plain, [head, [7]]), _plain_ref(plain, [p1]), _plain_ref(plain, [p2])]

    def run(model: TransformerModel) -> tuple[list[torch.Tensor], list[Any]]:
        res = [LocalMaskReservation(qwen_pack, DEFAULT_RING, n) for n in (8, 145, 65)]
        caches = [model.new_cache(256) for _ in range(3)]

        async def go() -> list[torch.Tensor]:
            await model.aforward_batch([SequenceInput(head, caches[0], res[0])])
            seen.clear()
            return await model.aforward_batch([SequenceInput([7], caches[0], res[0], all_logits=True),
                                               SequenceInput(p1, caches[1], res[1], all_logits=True),
                                               SequenceInput(p2, caches[2], res[2], all_logits=True)])

        return asyncio.run(go()), res

    out, res = run(masked)
    blocks = [list(b) for b in seen]
    ref_out, _ = run(base)
    for got, ref, unsplit in zip(out, refs, ref_out, strict=True):
        assert torch.equal(got, ref)
        assert torch.equal(got, unsplit)
    layers = qwen_pack.arch.num_layers
    nb = len(blocks) // (4 * layers)
    assert nb > 4 and len(blocks) == nb * 4 * layers
    assert all(sum(n for _, n in blk) <= cap for blk in blocks)
    assert live[1] <= flight + 1  # at most the lane's connections in flight (+ the one being checked)
    # each session's rows of a trip: in row order over the blocks, all of them, once
    a, b, c = (id(r) for r in res)
    for trip in range(4 * layers):
        mine = blocks[trip * nb:(trip + 1) * nb]
        assert mine[0][0] == (a, 1) and all(s != a for blk in mine[1:] for s, _ in blk)
        assert sum(n for blk in mine for s, n in blk if s == b) == 141
        assert sum(n for blk in mine for s, n in blk if s == c) == 63
    for r, used in zip(res, (6, 141, 63), strict=True):
        for lid in (LinearId(i, k) for i in range(layers) for k in LINEAR_ORDER):
            assert r.slots - int(r.remaining(lid)) == used
    assert be.stats.integrity_failures == 0

    def rows_per_linear(cl: Any) -> dict[str, int]:
        tot: dict[str, int] = {}
        for linear, x_hat in cl.received:
            tot[linear] = tot.get(linear, 0) + int(x_hat.shape[0])
        return tot

    assert rows_per_linear(client) == rows_per_linear(base_client)  # what the provider computes, in total
