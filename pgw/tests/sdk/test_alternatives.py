"""``n`` alternatives on the client library's path (``pgw.sdk.alternatives``) and the model's FIFO gate
(``pgw.sdk.gate``), on a fake runtime around a real masked engine: every choice is bit-identical to a single request
with its seed, the provider's transcript has a fixed shape whatever the choices' lengths, a wrong result raises
IntegrityError, every reservation is closed on every path, and the gate is fair, bounded and cancellable."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from pgw.core import DEFAULT_RING, IntegrityError
from pgw.engine import (
    ChatTokenizer,
    Generator,
    InMemoryPack,
    LocalComputeClient,
    LocalMaskReservation,
    MaskedBackend,
    PlainBackend,
    SamplingParams,
    TransformerModel,
)
from pgw.engine.model import native_float_available
from pgw.sdk.alternatives import choice_params, choice_seeds, decode_alternatives, sizing_prompts
from pgw.sdk.gate import GateTimeoutError, ModelGate

pytestmark = [pytest.mark.timeout(300)]
needs_native = pytest.mark.skipif(not native_float_available(), reason="pgw_fast without the native float path")

PROMPT = [256, 72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33, 10, 258, 10]


@pytest.fixture(scope="module")
def pack(tiny_hf_dir: Any) -> InMemoryPack:
    return InMemoryPack.from_hf(tiny_hf_dir, name="tiny-qwen2")


def _model(pack: InMemoryPack, backend: Any) -> TransformerModel:
    m = TransformerModel(pack, backend)
    m.set_float_ops("native")
    return m


@dataclass
class _Sess:
    reservation: Any


class _Runtime:
    """What decode_alternatives uses of a ModelRuntime: ``generator`` (and reservations sized as the runtime's
    normal admission path sizes them: ``prompt + max_tokens`` rows)."""

    mode = "masked"

    def __init__(self, pack: InMemoryPack, tok: ChatTokenizer | None = None, **client_kw: Any) -> None:
        self.client = LocalComputeClient(pack, record=True, **client_kw)
        m = _model(pack, MaskedBackend(pack, None, self.client, DEFAULT_RING, pack.fingerprint))
        self.generator = Generator(m, tok)
        self.pack = pack
        self.opened: list[LocalMaskReservation] = []

    def reservations(self, prompt_len: int, n: int, max_tokens: int) -> list[LocalMaskReservation]:
        prompts, params = sizing_prompts(prompt_len, n, max_tokens)
        out = [LocalMaskReservation(self.pack, DEFAULT_RING, len(p) + params.max_tokens) for p in prompts]
        self.opened.extend(out)
        return out


def _solo(pack: InMemoryPack, prompt: list[int], params: SamplingParams) -> Any:
    """A single request with these parameters, from scratch, on the plain engine (the reference)."""
    return Generator(_model(pack, PlainBackend(pack, DEFAULT_RING)), None).generate(prompt, params)


async def _collect(rt: _Runtime, plist: list[SamplingParams], shape: dict[str, Any] | None = None,
                   **kw: Any) -> list[list[Any]]:
    res = rt.reservations(len(PROMPT), len(plist), max(p.max_tokens for p in plist))
    out: list[list[Any]] = [[] for _ in plist]
    async for i, ev in decode_alternatives(rt, PROMPT, plist, res, shape=shape, **kw):
        out[i].append(ev)
    return out


def test_choice_seeds() -> None:
    assert choice_seeds(7, 3) == [7, 8, 9]
    assert choice_seeds((1 << 64) - 2, 3) == [(1 << 64) - 2, (1 << 64) - 1, 0]  # wrapped into the 64-bit range
    a, b = choice_seeds(None, 2), choice_seeds(None, 2)
    assert len(set(a)) == 2 and a != b
    ps = choice_params(SamplingParams(max_tokens=4, temperature=0.7, seed=100), 2)
    assert [p.seed for p in ps] == [100, 101] and all(p.temperature == 0.7 and p.max_tokens == 4 for p in ps)
    prompts, params = sizing_prompts(10, 3, 32)
    assert [len(p) + params.max_tokens for p in prompts] == [10, 33, 33, 33]  # shared pass, then 1 + budget each


@needs_native
@pytest.mark.parametrize("sampling", ["greedy", "seeded"])
def test_every_choice_is_bit_identical_to_a_single_request(pack: InMemoryPack, sampling: str) -> None:
    base = (SamplingParams(max_tokens=7, temperature=0.0, ignore_eos=True, logprobs=2) if sampling == "greedy"
            else SamplingParams(max_tokens=7, temperature=0.9, top_p=0.95, seed=1234, ignore_eos=True, logprobs=2))
    plist = choice_params(base, 3)
    rt = _Runtime(pack)
    got = asyncio.run(_collect(rt, plist))
    for p, evs in zip(plist, got, strict=True):
        want = _solo(pack, PROMPT, p)
        assert [e.token_id for e in evs] == want.token_ids
        assert [e.logprob for e in evs] == want.logprobs
        assert evs[-1].finish_reason == want.finish_reason
        assert "".join(e.text for e in evs) == want.text
    if sampling == "seeded":
        assert len({tuple(e.token_id for e in evs) for evs in got}) > 1  # the seeds differ: so do the choices
    assert all(r._closed for r in rt.opened)  # every reservation burned


def _transcript(rt: _Runtime) -> list[tuple[str, int]]:
    return [(lid, int(x.shape[0])) for lid, x in rt.client.received]


@needs_native
def test_provider_transcript_does_not_depend_on_choice_lengths(pack: InMemoryPack) -> None:
    """Fixed K: the provider's view (items per trip, rows per item) is the same whatever the choices' lengths, as
    long as the longest is the same; with pad_to_budget it is the same whatever they are."""
    shapes = []
    for budgets in ((6, 6, 6), (6, 1, 3), (2, 6, 1)):
        rt = _Runtime(pack)
        shape: dict[str, Any] = {}
        plist = [SamplingParams(max_tokens=m, temperature=0.8, seed=5 + i, ignore_eos=True)
                 for i, m in enumerate(budgets)]
        got = asyncio.run(_collect(rt, plist, shape))
        assert [len(evs) for evs in got] == list(budgets)
        assert shape["width"] == 3 and shape["passes"] == 6 and shape["rows_per_pass"] == [3] * 6
        shapes.append(_transcript(rt))
    assert shapes[0] == shapes[1] == shapes[2]
    padded = []
    for budgets in ((2, 1, 1), (1, 2, 2)):
        rt = _Runtime(pack)
        shape = {}
        plist = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True) for m in budgets]
        asyncio.run(_collect(rt, plist, shape, pad_to_budget=True))
        assert shape["passes"] == 2
        padded.append(_transcript(rt))
    assert padded[0] == padded[1]


@needs_native
def test_no_masked_row_repeats_even_for_identical_choices(pack: InMemoryPack) -> None:
    rt = _Runtime(pack)
    plist = choice_params(SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True), 3)
    got = asyncio.run(_collect(rt, plist))
    assert len({tuple(e.token_id for e in evs) for evs in got}) == 1  # greedy: identical choices
    rows = [r.tobytes() for _lid, x in rt.client.received for r in x.numpy()]
    assert rows and len(set(rows)) == len(rows)


@needs_native
@pytest.mark.parametrize("target", ["live", "finished"])
def test_a_wrong_result_raises_integrity_error(pack: InMemoryPack, target: str) -> None:
    """A wrong row in a live choice, or in a finished choice's filler row, fails its check: IntegrityError, and
    every reservation is closed."""
    state = {"items": 0, "armed": -1}
    slot = 0 if target == "live" else 1  # choice 1 ends after one token, then sends filler rows

    def tamper(lid: str, y: torch.Tensor) -> torch.Tensor:
        state["items"] += 1
        if state["armed"] >= 0 and lid == "1.gate_up" and (state["items"] - state["armed"]) % 3 == (slot + 1) % 3:
            y = y.clone()
            y[0, 0] += 1
        return y

    rt = _Runtime(pack, tamper=tamper)
    orig = rt.generator.model.forward_batch
    passes = [0]

    def fb(seqs: Any) -> Any:
        if len(seqs) == 3:
            passes[0] += 1
            if passes[0] == 3:
                state["armed"] = state["items"]
        return orig(seqs)

    rt.generator.model.forward_batch = fb  # type: ignore[method-assign]
    plist = [SamplingParams(max_tokens=m, temperature=0.0, ignore_eos=True) for m in (5, 1, 5)]
    with pytest.raises(IntegrityError):
        asyncio.run(_collect(rt, plist))
    assert all(r._closed for r in rt.opened)


@needs_native
def test_closing_the_stream_stops_the_run_and_burns_the_masks(pack: InMemoryPack) -> None:
    rt = _Runtime(pack)
    plist = choice_params(SamplingParams(max_tokens=40, temperature=0.0, ignore_eos=True), 2)
    shape: dict[str, Any] = {}

    async def run() -> int:
        res = rt.reservations(len(PROMPT), 2, 40)
        it = decode_alternatives(rt, PROMPT, plist, res, shape=shape)
        n = 0
        async for _ in it:
            n += 1
            if n == 3:
                break
        await it.aclose()
        return n

    assert asyncio.run(run()) == 3
    assert shape["passes"] < 40
    assert all(r._closed for r in rt.opened)


# ---- the gate ---------------------------------------------------------------------------------------------------
def test_gate_is_fifo_and_never_starves_either_kind() -> None:
    async def run() -> list[str]:
        g = ModelGate()
        order: list[str] = []
        release: dict[str, asyncio.Event] = {}

        async def req(name: str, exclusive: bool) -> None:
            await g.acquire(exclusive, 5.0)
            order.append(name)
            ev = release.setdefault(name, asyncio.Event())
            await ev.wait()
            g.release(exclusive)

        tasks = [asyncio.create_task(req("s1", False))]
        await asyncio.sleep(0)
        tasks.append(asyncio.create_task(req("x1", True)))  # waits for s1
        await asyncio.sleep(0)
        tasks.append(asyncio.create_task(req("s2", False)))  # arrived after x1: waits behind it
        tasks.append(asyncio.create_task(req("s3", False)))
        await asyncio.sleep(0)
        tasks.append(asyncio.create_task(req("x2", True)))  # behind s2 and s3
        await asyncio.sleep(0.01)
        assert order == ["s1"] and g.waiting == 4
        release.setdefault("s1", asyncio.Event()).set()
        await asyncio.sleep(0.01)
        assert order == ["s1", "x1"] and g.exclusive
        release.setdefault("x1", asyncio.Event()).set()
        await asyncio.sleep(0.01)
        assert order == ["s1", "x1", "s2", "s3"] and g.shared == 2  # both shared ones together
        release.setdefault("s2", asyncio.Event()).set()
        await asyncio.sleep(0.01)
        assert order[-1] == "s3"  # x2 still waits for s3
        release.setdefault("s3", asyncio.Event()).set()
        await asyncio.sleep(0.01)
        assert order[-1] == "x2"
        release.setdefault("x2", asyncio.Event()).set()
        await asyncio.gather(*tasks)
        assert g.public() == {"shared": 0, "exclusive": False, "waiting": 0}
        return order

    assert asyncio.run(run()) == ["s1", "x1", "s2", "s3", "x2"]


def test_gate_wait_is_bounded_and_cancellable() -> None:
    async def run() -> None:
        g = ModelGate()
        await g.acquire(False)
        t0 = asyncio.get_running_loop().time()
        with pytest.raises(GateTimeoutError):
            await g.acquire(True, 0.05)  # bounded
        assert asyncio.get_running_loop().time() - t0 < 1.0
        assert g.waiting == 0
        # a cancelled exclusive waiter leaves the queue, and the shared request behind it goes ahead
        x = asyncio.create_task(g.acquire(True, 5.0))
        await asyncio.sleep(0)
        s = asyncio.create_task(g.acquire(False, 5.0))
        await asyncio.sleep(0.01)
        assert not s.done()
        x.cancel()
        with pytest.raises(asyncio.CancelledError):
            await x
        await asyncio.wait_for(s, 1.0)
        assert g.shared == 2 and not g.exclusive and g.waiting == 0
        g.release(False)
        g.release(False)
        assert g.try_acquire(True)
        g.release(True)

    asyncio.run(run())
