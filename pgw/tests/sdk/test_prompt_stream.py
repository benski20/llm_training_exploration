"""A long prompt that starts before all its masks exist (the streamed prompt pass: on with
``mask_admission="overcommit"``, ``PGW_PROMPT_STREAM=0`` turns it off).

Against the real ``pgw service`` process of the SDK tests, tiny model, plain masks, a prompt of about 170 tokens:

* a mask stock that can never hold the whole prompt (96 slots in 32-slot segments): with the setting off the request
  is refused at once; by default the prompt pass runs in chunks, each taking its masks when it starts and waiting
  for the factory, and the answer (tokens and log-probabilities) is identical to the one of a client with a large
  stock and an unchunked prompt pass, and no check fails;
* a stock that holds the prompt: the prompt is reserved whole and runs as one pass (chunked on demand only);
* a mask shortfall in the middle of the prompt pass ends the request with a clear error; nothing of it is reused:
  the next request gives the reference answer.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import MODEL, Provider
from tests.sdk.test_lane_multi import _client, _lp

pytestmark = pytest.mark.timeout(1500)

LONG = ("Here is a list of words to keep in mind while answering: alpha, bravo, charlie, delta, echo, foxtrot, "
        "golf, hotel, india, juliet. Now name a colour.")

SMALL = {"mask_target_slots": 96, "mask_low_water_slots": 64, "mask_segment_slots": 32,
         "mask_admission": "overcommit"}


def _ask(c: Any) -> list[list[Any]]:
    return _lp(c.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": LONG}],
                                         temperature=0.8, seed=5, max_tokens=12, logprobs=True,
                                         extra_body={"ignore_eos": True}))


def _trips(c: Any) -> int:
    """Round trips of the last prompt pass (the client's own profile, ``PGW_PREFILL_PROFILE=1``)."""
    prof = c._engine.models[MODEL].runtime.model.prefill_profile
    return int(prof["last"]["trips"])


def test_prompt_longer_than_the_stock_streams_its_masks(provider: Provider, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.errors import BadRequestError

    key = provider.new_key("prompt-stream")
    monkeypatch.delenv("PGW_PROMPT_STREAM", raising=False)
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    c = _client(provider, key, tmp_path / "ref")  # the default admission: nothing is streamed or chunked
    try:
        ref = _ask(c)
        rt = c._engine.models[MODEL].runtime
        assert not rt.settings.mask_prompt_stream and not rt.model.prefill_chunk_rows
        whole = _trips(c)
    finally:
        c.close()
    assert len(ref) == 12

    monkeypatch.setenv("PGW_PREFILL_CHUNK_ROWS", "32")
    monkeypatch.setenv("PGW_PROMPT_STREAM", "0")  # the off switch: the prompt needs its masks at once
    c = _client(provider, key, tmp_path / "small", **SMALL)
    try:
        with pytest.raises(BadRequestError) as err:
            _ask(c)
        assert "mask stock" in str(err.value)
    finally:
        c.close()

    monkeypatch.delenv("PGW_PROMPT_STREAM")  # the default with overcommit admission: streamed
    c = _client(provider, key, tmp_path / "stream", **SMALL)
    try:
        got = [_ask(c), _ask(c)]
        st = c.status()["models"][MODEL]
        rt = c._engine.models[MODEL].runtime
        assert rt.model.prefill_chunk_rows == 32 and rt.settings.mask_prompt_stream
        assert rt.model.prefill_chunk_demand and _trips(c) > 3 * whole  # ran in chunks
        assert rt.prompt_stream_state()[:2] == (0, 0) and rt.prompt_stream_taken > 2 * 100
        # seconds chunk reservations waited for the factory: a counter, in the runtime's status
        assert rt.prompt_stream_wait_s >= 0.0 and (rt.prompt_stream_waits > 0) == (rt.prompt_stream_wait_s > 0.0)
        assert st["mask_yield"]["prompt_follow"] is True  # plain masks: the factory follows a streamed pass
    finally:
        c.close()
    assert got == [ref, ref]
    assert st["integrity_failures"] == 0


def test_prompt_in_stock_runs_as_one_pass_and_a_shortfall_fails_cleanly(provider: Provider, tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.core.errors import MaskExhaustedError
    from pgw.sdk.errors import PGWAPIError

    key = provider.new_key("prompt-stream-2")
    monkeypatch.delenv("PGW_PROMPT_STREAM", raising=False)
    monkeypatch.setenv("PGW_PREFILL_PROFILE", "1")
    monkeypatch.setenv("PGW_PREFILL_CHUNK_ROWS", "32")
    monkeypatch.setenv("PGW_PROMPT_STREAM_WAIT_S", "0.3")
    c = _client(provider, key, tmp_path / "big", mask_admission="overcommit")  # 400 slots: holds the prompt
    try:
        first = _ask(c)  # the stock may still be filling: streamed or not, the same answer
        rt = c._engine.models[MODEL].runtime
        assert rt.settings.mask_prompt_stream and rt.settings.mask_prompt_stream_wait_s == 0.3
        deadline = time.monotonic() + 300
        while int(c.status()["models"][MODEL].get("masks_available") or 0) < 260 and time.monotonic() < deadline:
            time.sleep(0.2)
        taken = rt.prompt_stream_taken
        again = _ask(c)
        assert again == first
        whole = 4 * rt.model.num_layers + 1
        assert _trips(c) == whole and rt.prompt_stream_taken == taken  # in stock: reserved whole, one pass

        # a shortfall in the middle of a streamed prompt pass: the store gives the first chunk, then nothing
        store = rt.mask_store

        def no_more(*a: Any, **k: Any) -> Any:
            raise MaskExhaustedError("no slots (test)")

        rt.__dict__["_available_slots"] = lambda: 60  # admission sees a stock short of the prompt
        store.__dict__["reserve_extension"] = no_more
        try:
            t0 = time.monotonic()
            with pytest.raises(PGWAPIError) as err:
                _ask(c)
        finally:
            del rt.__dict__["_available_slots"]
            del store.__dict__["reserve_extension"]
        assert "ran out of masks" in str(err.value) and "nothing of it is reused" in str(err.value)
        assert time.monotonic() - t0 < 60
        assert rt.prompt_stream_state()[:2] == (0, 0)
        assert _ask(c) == first  # nothing of the failed request is left: the same answer as ever
        assert c.status()["models"][MODEL]["integrity_failures"] == 0
    finally:
        c.close()
