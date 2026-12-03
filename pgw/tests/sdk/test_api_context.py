"""Context through the API: a multi-turn ``messages`` list with a document, by the client
(``from pgw import OpenAI``) and by the HTTP port of ``pgw sdk serve`` (``/v1/chat/completions``).

Against the real ``pgw service`` process of the SDK tests, tiny model (a 256-token context), plain masks:

* the chat template is applied to the whole list once per request and identically each turn: a follow-up that
  repeats the earlier messages starts with exactly the tokens of the turn before, so with prefix reuse it runs only
  its new tokens (``usage.prompt_tokens_details.cached_tokens``), streaming and not, and every answer (tokens and
  log-probabilities) is the one without reuse;
* a request that does not fit the context window is refused at once with an OpenAI-shaped 400
  (``context_length_exceeded``) that names the window and the request's sizes: never cut, never a 500;
* with the streamed prompt pass the mask stock does not bound a prompt; without it the refusal says what to change;
* the live job's script (``deploy/aws/api_context_bench.py``) runs on the tiny model.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from pgw.sdk.errors import BadRequestError
from tests.sdk.conftest import MODEL, Provider
from tests.sdk.test_lane_multi import _client

pytestmark = pytest.mark.timeout(1500)

SYSTEM = "Be brief."
DOC = "Notes: alpha=17, bravo=23, charlie=31, delta=47. Keep them in mind. "
N = 4
KW: dict[str, Any] = {"temperature": 0.8, "seed": 5, "logprobs": True, "user": "u1"}
#: a stock smaller than the first prompt: the streamed prompt pass takes its masks as they are made
SMALL = {"mask_target_slots": 96, "mask_low_water_slots": 64, "mask_segment_slots": 32,
         "mask_admission": "overcommit"}


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tiny model's prompts are shorter than one default chunk (256 rows) of the streamed prompt pass."""
    monkeypatch.setenv("PGW_PREFILL_CHUNK_ROWS", "32")
    monkeypatch.delenv("PGW_PROMPT_STREAM", raising=False)


def _bench() -> Any:
    path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "api_context_bench.py"
    spec = importlib.util.spec_from_file_location("api_context_bench_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _conversation() -> list[list[dict[str, str]]]:
    """The message lists of three turns: system + a document with a question, then two follow-ups."""
    one = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": DOC + "What is alpha?"}]
    two = [*one, {"role": "assistant", "content": "17."}, {"role": "user", "content": "And bravo?"}]
    three = [*two, {"role": "assistant", "content": "23."}, {"role": "user", "content": "And delta?"}]
    return [one, two, three]


def _turn(c: Any, msgs: list[dict[str, str]], stream: bool) -> dict[str, Any]:
    if stream:
        lp: list[list[Any]] = []
        usage = None
        text = ""
        for ch in c.chat.completions.create(model=MODEL, messages=msgs, stream=True, max_tokens=N,
                                            stream_options={"include_usage": True},
                                            extra_body={"ignore_eos": True}, **KW):
            if ch.choices:
                text += ch.choices[0].delta.content or ""
                if ch.choices[0].logprobs:
                    lp += [[x.token, x.logprob] for x in ch.choices[0].logprobs.content]
            usage = ch.usage or usage
    else:
        r = c.chat.completions.create(model=MODEL, messages=msgs, max_tokens=N, extra_body={"ignore_eos": True},
                                      **KW)
        lp = [[x.token, x.logprob] for x in r.choices[0].logprobs.content]
        usage, text = r.usage, r.choices[0].message.content
    assert usage is not None
    d = usage.prompt_tokens_details
    return {"lp": lp, "text": text, "prompt": usage.prompt_tokens, "completion": usage.completion_tokens,
            "total": usage.total_tokens, "cached": d.cached_tokens if d else 0}


def test_messages_with_context_reuse_the_processed_prefix(provider: Provider, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    key = provider.new_key("api-context")
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    turns = _conversation()
    got: dict[str, list[dict[str, Any]]] = {}
    for name, reuse in (("off", False), ("on", True)):
        c = _client(provider, key, tmp_path / name, prefix_cache=reuse, **SMALL)
        try:
            c.warmup(MODEL)
            rt = c._engine.models[MODEL].runtime
            # one template application per request; a follow-up's tokens start with the earlier turn's tokens
            ids = [rt.encode_chat(m) for m in turns]
            assert ids[0] == rt.encode_chat(turns[0])
            for a, b in itertools.pairwise(ids):
                assert len(b) > len(a) and b[:len(a) - 1] == a[:len(a) - 1]  # all but the generation prompt's tail
            rows = []
            out = []
            for i, msgs in enumerate(turns):
                out.append(_turn(c, msgs, stream=(i == 1)))  # the second turn streamed
                assert out[-1]["prompt"] == len(ids[i])
                rows.append(int(((rt.model.prefill_profile or {}).get("last") or {}).get("rows") or 0))
            got[name] = out
            for t, r in zip(out, rows, strict=True):
                assert t["completion"] == N == len(t["lp"]) and t["total"] == t["prompt"] + N
                assert r == t["prompt"] - t["cached"]  # the prompt pass ran exactly the tokens not reused
            assert c.status()["models"][MODEL]["integrity_failures"] == 0
        finally:
            c.close()
    off, on = got["off"], got["on"]
    assert [t["lp"] for t in on] == [t["lp"] for t in off] and [t["text"] for t in on] == [t["text"] for t in off]
    assert [t["prompt"] for t in on] == [t["prompt"] for t in off]
    assert [t["cached"] for t in off] == [0, 0, 0] and on[0]["cached"] == 0
    assert off[0]["prompt"] > 96  # longer than the whole mask stock: the streamed prompt pass carried it
    # turn N pays only for its new tokens: everything the turn before sent as its prompt is reused
    assert on[1]["cached"] >= on[0]["prompt"] - 8 and on[2]["cached"] >= on[1]["prompt"] - 8
    assert on[2]["prompt"] - on[2]["cached"] < 40 < off[2]["prompt"]


def _post(url: str, body: dict[str, Any], token: str) -> tuple[int, Any]:
    req = urllib.request.Request(  # noqa: S310 - 127.0.0.1
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:  # noqa: S310 - 127.0.0.1
            raw = r.read().decode()
            if body.get("stream"):
                return r.status, [json.loads(line[6:]) for line in raw.splitlines()
                                  if line.startswith("data: ") and line != "data: [DONE]"]
            return r.status, json.loads(raw)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def test_endpoint_api_shares_the_cache_and_refuses_what_does_not_fit(provider: Provider, tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The HTTP port of ``pgw sdk serve`` with the options it uses when it serves the chat: API callers get the
    same prefix reuse (one client, one cache), ``usage`` says how many prompt tokens were reused, and requests
    over the context window get a 400 in the OpenAI shape."""
    from pgw.sdk.cli import _serve_options
    from pgw.sdk.serve import make_server

    for v in ("PGW_SCHEDULE", "PGW_PREFIX_CACHE_MB"):
        monkeypatch.delenv(v, raising=False)
    key = provider.new_key("api-endpoint")
    o, _ = _serve_options("auto", True, MODEL, cache_dir=tmp_path / "cache", state_dir=tmp_path / "state")
    assert o.prefix_cache is True
    c = _client(provider, key, tmp_path, prefix_cache=o.prefix_cache, prefix_cache_mb=o.prefix_cache_mb, **SMALL)
    token = "t" * 40
    srv = make_server(c, "127.0.0.1", 0, model=MODEL, token=token)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
    try:
        c.warmup(MODEL)
        ctx = int(c._engine.models[MODEL].runtime.max_context)
        turns = _conversation()
        base = {"model": MODEL, "max_tokens": N, "temperature": 0.8, "seed": 5, "user": "u1"}
        st, one = _post(url, {**base, "messages": turns[0]}, token)
        assert st == 200 and one["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        st, chunks = _post(url, {**base, "messages": turns[1], "stream": True,
                                 "stream_options": {"include_usage": True}}, token)
        usage = next(ch["usage"] for ch in reversed(chunks) if ch.get("usage"))
        assert st == 200 and usage["prompt_tokens_details"]["cached_tokens"] >= one["usage"]["prompt_tokens"] - 8
        assert usage["completion_tokens"] == N
        st, three = _post(url, {**base, "messages": turns[2]}, token)
        assert st == 200 and three["usage"]["prompt_tokens_details"]["cached_tokens"] >= usage["prompt_tokens"] - 8
        # the chat of the same port would use this cache too: one client, one runtime, one cache
        pc = c.status()["models"][MODEL]["prefix_cache"]
        assert pc["hits"] >= 2 and c._engine.models[MODEL].runtime.prefix_cache is not None

        # ---- limits -------------------------------------------------------------------------------------
        long = [{"role": "user", "content": DOC * 6}]  # more tokens than the 256-token window
        for extra in ({}, {"stream": True}):
            st, err = _post(url, {**base, "messages": long, **extra}, token)
            assert st == 400, err
            e = err["error"]
            assert e["code"] == "context_length_exceeded"
            assert f"maximum context length is {ctx} tokens" in e["message"] and "your messages are" in e["message"]
        # prompt + max_tokens over the window: refused with both sizes; max_completion_tokens is an upper bound
        st, err = _post(url, {**base, "messages": turns[0], "max_tokens": ctx}, token)
        assert st == 400 and err["error"]["code"] == "context_length_exceeded"
        n0 = one["usage"]["prompt_tokens"]
        assert f"you requested {n0 + ctx} tokens ({n0} in the messages, {ctx} in max_tokens)" in err["error"]["message"]
        body = {k: v for k, v in base.items() if k != "max_tokens"}
        st, ok = _post(url, {**body, "messages": turns[2], "max_completion_tokens": ctx}, token)
        assert st == 200 and ok["usage"]["prompt_tokens"] + ok["usage"]["completion_tokens"] <= ctx
        assert c.status()["models"][MODEL]["integrity_failures"] == 0
    finally:
        srv.shutdown()
        srv.server_close()
        c.close()
    # the client raises the same error as a typed exception
    c = _client(provider, key, tmp_path / "lib", **SMALL)
    try:
        with pytest.raises(BadRequestError) as ei:
            c.chat.completions.create(model=MODEL, messages=long)
        assert ei.value.status_code == 400 and ei.value.code == "context_length_exceeded"
        assert ei.value.details["max_context"] == ctx and ei.value.details["prompt_tokens"] > ctx
    finally:
        c.close()


def test_without_the_streamed_prompt_pass_the_stock_bounds_a_prompt_and_says_so(provider: Provider,
                                                                              tmp_path: Path) -> None:
    key = provider.new_key("api-stock")
    c = _client(provider, key, tmp_path, mask_target_slots=96, mask_low_water_slots=64, mask_segment_slots=32)
    try:  # the default admission: prompt + max_tokens must be in stock at once
        with pytest.raises(BadRequestError) as ei:
            c.chat.completions.create(model=MODEL, messages=_conversation()[0], max_tokens=N)
        assert ei.value.status_code == 400 and ei.value.code == "payload_too_large"
        m = ei.value.message
        assert "mask stock" in m and "mask_admission='overcommit'" in m and "mask_store_gb" in m
    finally:
        c.close()


def test_the_live_jobs_script_runs_on_the_tiny_model(provider: Provider, tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    b = _bench()
    monkeypatch.setattr(b, "FACT", "{name}={number}. ")
    monkeypatch.setattr(b, "QUESTION", "{name}?")
    monkeypatch.setattr(b, "SYSTEM", "Be brief.")
    monkeypatch.setattr(b, "TEMPLATE_TOKENS", 20)
    key = provider.new_key("api-bench")
    tj = next(iter(sorted(Path(provider.pack_dir).rglob("tokenizer.json"))), None)

    def make(reuse: bool) -> Any:
        return _client(provider, key, tmp_path / "c", prefix_cache=reuse, **SMALL)

    res = b.run(make, MODEL, prompt_tokens=120, turns=2, tokens=N, timeout=600, tokenizer_json=tj)
    assert res["errors"] == [] and res["context_tokens"] == 256
    off, on = res["runs"]["reuse_off"]["turns"], res["runs"]["reuse_on"]["turns"]
    assert len(off) == len(on) == 3
    assert res["identity"]["equal"] is True and res["identity"]["per_turn"] == [True, True, True]
    assert [t["rows_reused"] for t in off] == [0, 0, 0] and on[0]["rows_reused"] == 0
    assert all(t["rows_reused"] > 0 and t["rows_run"] < off[i + 1]["rows_run"] for i, t in enumerate(on[1:]))
    for t in (*off, *on):
        assert t["ttft_s"] > 0 and t["rows_run"] + t["rows_reused"] == t["prompt_tokens"]
        assert isinstance(t["fact_in_answer"], bool) and len(t["digest"]["answer_logprobs_sha256"]) == 64
    assert 90 <= off[0]["prompt_tokens"] <= 150  # the document was sized to the request
    assert [o["refused_400"] for o in res["over_limit"]] == [True, True, True]
    assert all(o["error"]["code"] == "context_length_exceeded" and o["seconds"] < 30 for o in res["over_limit"])
    assert b.verdict(res) == 0
    json.dumps(res)  # what the job writes
