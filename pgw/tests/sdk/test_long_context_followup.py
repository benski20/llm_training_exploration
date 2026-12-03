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


def _serve_opts(mode: str, root: Path, chat: bool = True, model: str | None = MODEL) -> tuple[Any, str]:
    from pgw.sdk.cli import _serve_options

    return _serve_options(mode, chat, model, cache_dir=root / "cache", state_dir=root / "state")


def test_serve_reuses_conversations_by_default_with_the_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``pgw sdk serve --prefix-cache auto``: on when PGW Chat is served and the configuration can have it, with
    a memory budget from the machine and the model; the explicit settings win; the library's default is as it
    was."""
    from pgw.sdk.cli import serve_cmd
    from pgw.sdk.options import MODEL_VARIANTS, SDKOptions

    for v in ("PGW_SCHEDULE", "PGW_PREFIX_CACHE_MB", "PGW_SERVE_PREFIX_CACHE"):
        monkeypatch.delenv(v, raising=False)
    lib = SDKOptions.from_env(cache_dir=tmp_path / "cache", state_dir=tmp_path / "state")
    assert lib.prefix_cache == "auto" and lib.prefix_cache_mb == 1024.0  # the library: unchanged
    opt = next(p for p in serve_cmd.params if p.name == "prefix_cache")
    assert opt.envvar == "PGW_SERVE_PREFIX_CACHE" and opt.default == "auto"
    o, note = _serve_opts("auto", tmp_path)
    assert o.prefix_cache is True and o.prefix_cache_mb == "auto" and "conversation reuse: on" in note
    assert "continued an earlier one" in note and "--prefix-cache off" in note
    o, note = _serve_opts("off", tmp_path)
    assert o.prefix_cache is False and note == ""
    o, note = _serve_opts("on", tmp_path)
    assert o.prefix_cache is True and note == ""
    o, note = _serve_opts("auto", tmp_path, chat=False)  # the API alone: the library's default
    assert o.prefix_cache == "auto" and note == ""
    variant = next(iter(MODEL_VARIANTS))
    o, note = _serve_opts("auto", tmp_path, model=variant)  # a fused model variant cannot have it
    assert o.prefix_cache == "auto" and variant in note and "not reused" in note
    monkeypatch.setenv("PGW_SCHEDULE", "fused")
    o, note = _serve_opts("auto", tmp_path)
    assert o.prefix_cache == "auto" and "not reused" in note
    with pytest.raises(ValueError, match="prefix_cache"):
        _serve_opts("on", tmp_path)
    monkeypatch.delenv("PGW_SCHEDULE")
    monkeypatch.setenv("PGW_PREFIX_CACHE_MB", "2048")
    o, _ = _serve_opts("auto", tmp_path)
    assert o.prefix_cache is True and o.prefix_cache_mb == 2048.0
    monkeypatch.setenv("PGW_PREFIX_CACHE_MB", "auto")
    assert SDKOptions.from_env(cache_dir=tmp_path / "cache", state_dir=tmp_path / "state").prefix_cache_mb == "auto"


def test_the_endpoints_default_reuse_is_exact_and_can_be_turned_off(provider: Provider, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Three chat turns with the options ``pgw sdk serve`` uses by default, with ``--prefix-cache off``, and with a
    cache smaller than the conversation: the second and third turn pay for their new tokens only (with the small
    cache: for everything after the part that fits), and every answer is bit-identical to the one without
    reuse."""
    from pgw.sdk.prefix_cache import auto_budget_bytes, kv_token_bytes

    key = provider.new_key("serve-reuse")
    for v in ("PGW_SCHEDULE", "PGW_PREFIX_CACHE_MB"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    keep = 100  # tokens the small cache holds: less than the first prompt
    got: dict[str, list[dict[str, Any]]] = {}
    for name, mode in (("off", "off"), ("auto", "auto"), ("small", "auto")):
        o, _ = _serve_opts(mode, tmp_path / name)
        c = _client(provider, key, tmp_path / name, prefix_cache=o.prefix_cache, prefix_cache_mb=o.prefix_cache_mb)
        try:
            c.warmup(MODEL)
            rt = c._engine.models[MODEL].runtime
            assert (rt.prefix_cache is not None) is (mode == "auto")
            if mode == "auto":
                arch = rt.model.arch
                assert rt.prefix_cache.max_bytes == auto_budget_bytes(kv_token_bytes(arch), rt.max_context)
                assert rt.prefix_cache.max_bytes >= 1 << 30
            if name == "small":
                rt.prefix_cache.max_bytes = keep * kv_token_bytes(rt.model.arch) + 1
            got[name] = _turns(c, "conv-s")
            st = c.status()["models"][MODEL]
            assert st["integrity_failures"] == 0
            if name == "small":
                pc = st["prefix_cache"]
                assert pc["truncated"] >= 2 and pc["refused"] == 0 and pc["bytes"] <= pc["max_bytes"]
            elif name == "auto":
                assert st["prefix_cache"]["truncated"] == 0
        finally:
            c.close()
    off, auto, small = got["off"], got["auto"], got["small"]
    for on in (auto, small):
        assert [t["lp"] for t in on] == [t["lp"] for t in off] and all(len(t["lp"]) == N for t in on)
        assert [t["prompt_tokens"] for t in on] == [t["prompt_tokens"] for t in off]
        assert on[0]["cached"] == 0 and on[0]["rows"] == on[0]["prompt_tokens"]
        assert all(t["rows"] == t["prompt_tokens"] - t["cached"] for t in on)
    assert [t["cached"] for t in off] == [0, 0, 0] and [t["rows"] for t in off] == [t["prompt_tokens"] for t in off]
    assert off[0]["prompt_tokens"] > keep
    for prev, t in itertools.pairwise(auto):  # everything the turn before left behind
        assert t["cached"] >= prev["prompt_tokens"]
    assert [t["cached"] for t in small[1:]] == [keep, keep]  # what fits, every turn
