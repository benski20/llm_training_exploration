"""The client library's opt-in parallel answer (``pgw.sdk.parallel``) on a fake runtime around a real masked
engine: reservations come from the runtime's admission path and are all closed, the model is held while the run
lasts, and the answer has the public fixed shape."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from pgw.core import DEFAULT_RING
from pgw.engine import (
    ChatTokenizer,
    Generator,
    InMemoryPack,
    LocalComputeClient,
    LocalMaskReservation,
    MaskedBackend,
    TransformerModel,
)
from pgw.engine.model import native_float_available
from pgw.sdk.engine import ModelHandle
from pgw.sdk.parallel import run_parallel

pytestmark = pytest.mark.skipif(not native_float_available(), reason="pgw_fast without the native float path")


@dataclass
class _Sess:
    reservation: Any
    handed_over: bool = False
    closed: bool = False

    async def close(self) -> None:
        self.closed = True
        if not self.handed_over:
            self.reservation.close()


class _Runtime:
    mode = "masked"

    def __init__(self, pack: InMemoryPack, tok: ChatTokenizer) -> None:
        m = TransformerModel(pack, MaskedBackend(pack, None, LocalComputeClient(pack), DEFAULT_RING, pack.fingerprint))
        m.set_float_ops("native")
        self.generator = Generator(m, tok)
        self.tokenizer = tok
        self.pack = pack
        self.opened: list[_Sess] = []

    async def open_sessions(self, prompts: Any, params: Any, request_id: str | None = None) -> list[_Sess]:
        s = _Sess(LocalMaskReservation(self.pack, DEFAULT_RING, len(prompts[0]) + params.max_tokens))
        self.opened.append(s)
        return [s]


def test_parallel_answer_on_the_sdk_path(tiny_hf_dir: Any) -> None:
    qwen_pack = InMemoryPack.from_hf(tiny_hf_dir, name="tiny-qwen2")
    tiny_tokenizer = ChatTokenizer(tiny_hf_dir)
    rt = _Runtime(qwen_pack, tiny_tokenizer)
    h = ModelHandle(name="tiny")
    seen: list[bool] = []
    orig = rt.generator.model.forward_batch

    def fb(seqs: Any) -> Any:
        seen.append(h.parallel and h.active == 1)
        return orig(seqs)

    rt.generator.model.forward_batch = fb  # type: ignore[method-assign]
    out = asyncio.run(run_parallel(h, rt, [{"role": "user", "content": "Hi?"}], width=3, suffix_rows=40,
                                   outline_tokens=4, branch_tokens=3,
                                   prompts={"skeleton_prompt": "O: {q}", "expand_prompt": "P{i} {p}",
                                            "fallback_prompt": "All."}))
    assert out["shape"] == {"width": 3, "suffix_rows": 40, "outline_passes": 4, "branch_passes": out["passes"] - 4}
    assert isinstance(out["text"], str) and out["completion_tokens"] >= 1
    assert all(seen) and not h.parallel and h.active == 0
    assert len(rt.opened) == 2 + 3 and all(s.closed and s.handed_over for s in rt.opened)
    assert all(s.reservation._closed for s in rt.opened)  # every reservation burned by the run or the cleanup
