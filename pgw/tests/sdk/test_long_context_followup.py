"""Follow-up questions on a long prompt: conversation prefix reuse (``prefix_cache=True``, SPEC 9.4b) together with
streamed prompt masks (``PGW_PROMPT_STREAM=1``) and prompt blocks on the trip lane (``PGW_PROMPT_LANE=1``), and the
prompt pass's progress (``stream.progress``).

Against the real ``pgw service`` process of the SDK tests, tiny model, plain masks, a mask stock that can never hold
the first prompt (96 slots, a prompt of about 170 tokens):

* with reuse the second and third turn run a prompt pass over their new tokens only (the pass's own row count and
  ``usage.prompt_tokens_details.cached_tokens`` say so), also when the new part is itself longer than a chunk of
  the streamed prompt pass (a chunked pass that starts on a reused prefix);
* every turn's tokens and log-probabilities are those of a client without reuse, and no check fails;
* a streaming request says how far its prompt pass is (rows done of total: counts, nothing of the content).
"""

from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import MODEL, Provider
from tests.sdk.test_lane_multi import _client
from tests.sdk.test_prompt_stream import LONG, SMALL

pytestmark = pytest.mark.timeout(1500)

#: the tiny model's context is 256 tokens and its tokenizer is close to one token per character, so the follow-ups
#: are short and the answers that go back into the conversation are fixed words (a chat sends the answer's text)
MORE = "Which word is a dance?"
ANSWERS = ("Red.", "Ok.")
N = 4
KW: dict[str, Any] = {"temperature": 0.8, "seed": 5, "max_tokens": N, "logprobs": True, "user": "u1"}


def _body(conv: str) -> dict[str, Any]:
    return {**KW, "extra_body": {"ignore_eos": True, "conversation_id": conv}}


def _turns(c: Any, conv: str) -> list[dict[str, Any]]:
    """Three turns of one conversation (the third one streamed); per turn: tokens with log-probabilities, the
    usage, the rows of its prompt pass, its wall time and (streamed) what ``stream.progress`` said."""
    rt_of = lambda: c._engine.models[MODEL].runtime  # noqa: E731
    msgs: list[dict[str, str]] = [{"role": "user", "content": LONG}]
    out: list[dict[str, Any]] = []
    for turn, nxt in enumerate((MORE, "Sure?", None)):
        t0 = time.perf_counter()
        seen: list[dict[str, Any]] = []
        if nxt is None:  # the last turn as a stream, its progress polled from another thread
            s = c.chat.completions.create(model=MODEL, messages=msgs, stream=True,
                                          stream_options={"include_usage": True}, **_body(conv))
            stop = threading.Event()

            def poll(s: Any = s, stop: threading.Event = stop, seen: list[dict[str, Any]] = seen) -> None:
                while not stop.is_set():
                    p = s.progress
                    if p and (not seen or p != seen[-1]):
                        seen.append(p)
                    time.sleep(0.002)

            th = threading.Thread(target=poll, daemon=True)
            th.start()
            lp, usage = [], None
            try:
                for ch in s:
                    if ch.choices and ch.choices[0].logprobs:
                        lp += [[x.token, x.logprob] for x in ch.choices[0].logprobs.content]
                    usage = ch.usage or usage
            finally:
                stop.set()
                th.join()
            seen.append(s.progress)
        else:
            r = c.chat.completions.create(model=MODEL, messages=msgs, **_body(conv))
            lp = [[x.token, x.logprob] for x in r.choices[0].logprobs.content]
            usage = r.usage
        prof = rt_of().model.prefill_profile or {}
        out.append({"lp": lp, "prompt_tokens": usage.prompt_tokens,
                    "cached": usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else 0,
                    "rows": int((prof.get("last") or {}).get("rows") or 0), "s": time.perf_counter() - t0,
                    "progress": seen})
        if nxt is not None:
            msgs = [*msgs, {"role": "assistant", "content": ANSWERS[turn]}, {"role": "user", "content": nxt}]
    return out


def test_follow_ups_on_a_long_prompt_pay_for_new_tokens_only(provider: Provider, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    key = provider.new_key("long-followup")
    monkeypatch.setenv("PGW_PROMPT_STREAM", "1")
    monkeypatch.setenv("PGW_PREFILL_CHUNK_ROWS", "32")
    monkeypatch.setenv("PGW_PROMPT_LANE", "1")
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    got: dict[str, list[dict[str, Any]]] = {}
    for name, reuse in (("off", False), ("on", True)):
        c = _client(provider, key, tmp_path / name, prefix_cache=reuse, **SMALL)
        try:
            got[name] = _turns(c, "conv-1")
            st = c.status()["models"][MODEL]
            rt = c._engine.models[MODEL].runtime
            assert rt.settings.mask_prompt_stream and rt.model.prefill_chunk_rows == 32
            assert int(rt.model.pipeline_lane) == 1 and (rt.prefix_cache is not None) is reuse
            assert st["integrity_failures"] == 0
            stock = st["mask_stock"]
            # the stock says that it no longer bounds a prompt: the model's context does
            assert stock["prompt_stream"] is True and stock["prompt_stream_rows"] == 32
            assert stock["prompt_tokens_max"] == rt.max_context - 1 > stock["capacity_slots"]
            if reuse:
                pc = st["prefix_cache"]
                # a request that waits for masks gives its entry back and takes it again: at least one hit a turn
                assert pc["hits"] >= 2 and pc["entries"] >= 1 and pc["bytes"] <= pc["max_bytes"]
        finally:
            c.close()
    off, on = got["off"], got["on"]
    assert [t["lp"] for t in on] == [t["lp"] for t in off] and all(len(t["lp"]) == N for t in on)
    assert [t["prompt_tokens"] for t in on] == [t["prompt_tokens"] for t in off]
    # without reuse every turn runs its whole prompt; with it, only what the turn before did not leave behind
    assert [t["cached"] for t in off] == [0, 0, 0] and [t["rows"] for t in off] == [t["prompt_tokens"] for t in off]
    assert on[0]["cached"] == 0 and on[0]["rows"] == on[0]["prompt_tokens"] > 96  # longer than the stock holds
    for prev, t in itertools.pairwise(on):
        assert t["cached"] >= prev["prompt_tokens"] and t["rows"] == t["prompt_tokens"] - t["cached"]
    assert on[1]["rows"] > 32  # the second turn's new part is itself a chunked, streamed prompt pass
    assert on[2]["rows"] < 32 < off[2]["rows"]
    # the stream's progress: queued, then the prompt pass (rows done only ever grow), then the answer
    for t, total in ((off[2], off[2]["prompt_tokens"]), (on[2], on[2]["rows"])):
        p = t["progress"]
        assert p and p[-1]["phase"] == "answer" and p[-1]["prompt_rows"] == p[-1]["prompt_rows_done"] == total
        assert p[-1]["cached_tokens"] == t["cached"]
        assert set().union(*p) <= {"phase", "prompt_rows", "prompt_rows_done", "cached_tokens"}
        done = [x["prompt_rows_done"] for x in p if "prompt_rows_done" in x]
        assert done == sorted(done) and [x["phase"] for x in p] == sorted(
            (x["phase"] for x in p), key=("queued", "prompt", "answer").index)
    assert any(0 < x.get("prompt_rows_done", 0) < off[2]["prompt_tokens"] for x in off[2]["progress"])
    print("follow-up seconds (off, on):", [round(t["s"], 2) for t in off], [round(t["s"], 2) for t in on])
