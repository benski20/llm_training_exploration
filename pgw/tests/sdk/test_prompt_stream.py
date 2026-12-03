"""A long prompt that starts before all its masks exist (``PGW_PROMPT_STREAM=1`` with
``mask_admission="overcommit"``; off by default).

Against the real ``pgw service`` process of the SDK tests, tiny model, plain masks, a mask stock that can never hold
the whole prompt (96 slots in 32-slot segments, a prompt of about 170 tokens):

* without the setting the request is refused at once (the prompt needs more masks at once than the stock holds);
* with it the prompt pass runs in chunks, each taking its masks when it starts and waiting for the factory, and the
  answer (tokens and log-probabilities) is identical to the one of a client with a large stock and an unchunked
  prompt pass, and no check fails.
"""

from __future__ import annotations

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


def test_prompt_longer_than_the_stock_streams_its_masks(provider: Provider, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.errors import BadRequestError

    key = provider.new_key("prompt-stream")
    monkeypatch.delenv("PGW_PROMPT_STREAM", raising=False)
    c = _client(provider, key, tmp_path / "ref")
    try:
        ref = _ask(c)
    finally:
        c.close()
    assert len(ref) == 12

    c = _client(provider, key, tmp_path / "small", **SMALL)
    try:
        with pytest.raises(BadRequestError) as err:
            _ask(c)
        assert "mask stock" in str(err.value)
    finally:
        c.close()

    monkeypatch.setenv("PGW_PROMPT_STREAM", "1")
    monkeypatch.setenv("PGW_PREFILL_CHUNK_ROWS", "32")
    c = _client(provider, key, tmp_path / "stream", **SMALL)
    try:
        got = [_ask(c), _ask(c)]
        st = c.status()["models"][MODEL]
        rt = c._engine.models[MODEL].runtime
        assert rt.model.prefill_chunk_rows == 32 and rt.settings.mask_prompt_stream
    finally:
        c.close()
    assert got == [ref, ref]
    assert st["integrity_failures"] == 0
