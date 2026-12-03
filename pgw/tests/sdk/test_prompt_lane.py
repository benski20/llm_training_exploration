"""A long prompt's trips on the native trip lane in blocks it takes (``PGW_PROMPT_LANE``; off by default).

Against the real ``pgw service`` process of the SDK tests (TLS, TCP+TLS trip lane, masked LM head), tiny model,
plain masks: the same long prompt with the setting off, on (blocks of the lane's capacity) and on with a row cap
that forces many blocks per trip. Every answer (tokens and log-probabilities) is identical, the prompt's blocks
travel in multi calls on the lane, none falls back for its row count, and no check fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import MODEL, Provider
from tests.sdk.test_lane_multi import _client, _lp, _stats

pytestmark = pytest.mark.timeout(1500)

LONG = ("Here is a list of words to keep in mind while answering: alpha, bravo, charlie, delta, echo, foxtrot, "
        "golf, hotel, india, juliet. Now name a colour.")


def _bench() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "he_masks_bench.py"
    spec = importlib.util.spec_from_file_location("he_masks_bench_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ask(c: Any, **kw: Any) -> list[list[Any]]:
    return _lp(c.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": LONG}],
                                         temperature=0.8, seed=5, max_tokens=12, logprobs=True,
                                         extra_body={"ignore_eos": True}, **kw))


def test_prompt_blocks_on_the_lane_are_exact(provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                             ) -> None:
    key = provider.new_key("prompt-lane")
    got: dict[str, list[list[Any]]] = {}
    stats: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")  # client-local timings of the prompt pass
    digests = {}
    for name, value in (("off", "0"), ("default", ""), ("capacity", "1"), ("rows16", "16")):
        if value:
            monkeypatch.setenv("PGW_PROMPT_LANE", value)
        else:
            monkeypatch.delenv("PGW_PROMPT_LANE", raising=False)
            value = "1"  # on by default: blocks of the lane's capacity
        c = _client(provider, key, tmp_path / name)
        try:
            s0 = _stats(c)
            got[name] = _ask(c)
            assert _ask(c) == got[name]
            stats[name] = (s0, _stats(c))
            assert c.status()["models"][MODEL]["integrity_failures"] == 0
            rt = c._engine.models[MODEL].runtime
            assert int(rt.model.pipeline_lane) == int(value)
            assert rt.backend.prompt_lane_blocks()[0] >= 64  # the lane takes prompt blocks (multi calls on)
            pp = _bench().prompt_pass(c, MODEL)  # what the AWS job records per configuration
            assert pp["prompt_lane"] == int(value) and pp["lane"]["trips"] > 0
            # counters of the streamed prompt pass and of the client's float work (client-local)
            assert pp["prompt_stream_wait_s"] >= 0.0 and pp["prompt_stream_waits"] >= 0
            assert pp["attn_prompt_threads"] >= 1 and pp["attn_rowblock"] is True
            assert _bench().mask_reads()[2] > 0 and set(_bench().proc_io()) <= {"read_bytes", "write_bytes"}
            assert pp["profile"]["last"]["rows"] > 100 and pp["profile"]["last"]["pipelined_trips"] >= 8
            assert (pp["profile"]["last"]["blocks"] > 4 * pp["profile"]["last"]["pipelined_trips"]) == (name == "rows16")
            # what separate jobs compare: digests of the prompt and of the answer (tokens, log-probabilities)
            digests[name] = _bench().digest(LONG, [(r[0], r[1]) for r in got[name]], {"prompt_tokens": 170})
        finally:
            c.close()
    assert len(got["off"]) == 12
    assert got["capacity"] == got["off"] and got["rows16"] == got["off"] and got["default"] == got["off"]
    assert all(d == digests["off"] for d in digests.values()) and len(digests["off"]["answer_tokens_sha256"]) == 64
    other = _bench().digest(LONG, [(r[0], r[1] - 1e-9) for r in got["off"]], {"prompt_tokens": 170})
    assert other["answer_tokens_sha256"] == digests["off"]["answer_tokens_sha256"]
    assert other["answer_logprobs_sha256"] != digests["off"]["answer_logprobs_sha256"]

    def multi(name: str) -> int:
        return int(stats[name][1]["multi_trips"]) - int(stats[name][0]["multi_trips"])

    for name in stats:
        assert not stats[name][1]["reasons"].get("ineligible:rows", 0), name
    # a prompt of this length fits the lane in the usual blocks: the capacity setting changes nothing for it
    assert multi("capacity") == multi("off") == multi("default") > 0
    # with a cap of 16 rows a trip of the ~170-row prompt takes ~11 multi calls instead of 4
    assert multi("rows16") > 2 * multi("off"), stats


def test_prompt_blocks_side_by_side_are_exact(provider: Provider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                                              ) -> None:
    """The blocks of a prompt trip prepared and finished side by side (``PGW_PROMPT_BLOCK_THREADS``) against one
    after the other: the same tokens and log-probabilities, no failed check."""
    from pgw.engine.model import TransformerModel

    key = provider.new_key("prompt-side-by-side")
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    monkeypatch.setenv("PGW_PROMPT_LANE", "16")  # ~11 blocks per trip of the ~170-row prompt
    got: dict[int, list[list[Any]]] = {}
    for threads in (0, 3):
        monkeypatch.setattr(TransformerModel, "prompt_block_threads", threads)
        c = _client(provider, key, tmp_path / f"t{threads}")
        try:
            got[threads] = _ask(c)
            assert _ask(c) == got[threads]
            assert c.status()["models"][MODEL]["integrity_failures"] == 0
            pp = _bench().prompt_pass(c, MODEL)
            assert pp["prompt_block_threads"] == threads
            last = pp["profile"]["last"]
            assert last["pipelined_trips"] >= 8
            assert (last.get("side_by_side_trips", 0) == last["pipelined_trips"]) == (threads > 0)
        finally:
            c.close()
    assert len(got[0]) == 12 and got[3] == got[0]
