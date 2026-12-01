"""Striping of the trip lane, end to end (``PGW_SERVICE_LANE_STRIPES`` on the provider, ``PGW_LANE_STRIPES`` on
the client; ``rust/pgw-lane/src/stripe.rs``).

Against the real ``pgw service`` process of the SDK tests (TLS with client certificates, TCP+TLS trip lane, masked
LM head, accounts), tiny model, plain masks: with every lane session carried over four TLS connections and a
threshold low enough that the tiny model's message bodies are cut, the answers (tokens and log-probabilities) are
bit-identical to the same requests over one connection: one answer at a time, several answers at once (multi
calls) and with speculation rows. A provider that does not offer striping keeps the client on one connection.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import Provider, start_provider, stop_provider
from tests.sdk.test_lane_multi import _body, _client, _concurrent, _lane, _lp, _run

fast = pytest.importorskip("pgw_fast")
pytestmark = [pytest.mark.timeout(1500),
              pytest.mark.skipif(not hasattr(fast.TripChannel, "stripes"), reason="pgw_fast without lane striping")]


@pytest.fixture(scope="module")
def striping_provider(sdk_pack_dir: Path, pki: dict[str, Any],
                      tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    p = start_provider(tmp_path_factory.mktemp("stripe-provider"), sdk_pack_dir, pki,
                       extra_env={"PGW_SERVICE_LANE_STRIPES": "4"})
    try:
        yield p
    finally:
        stop_provider(p)


def _answers(c: Any) -> dict[str, Any]:
    return {"alone": [_run(c, j) for j in range(3)], "stream": _run(c, 0, stream=True),
            "concurrent": _concurrent(c, 5, stagger=True)}


def _channels(c: Any) -> list[Any]:
    return list(_lane(c)._idle)


def test_answers_are_bit_identical_with_striping(striping_provider: Provider, tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    key = striping_provider.new_key("stripes")
    monkeypatch.delenv("PGW_LANE_STRIPES", raising=False)
    monkeypatch.delenv("PGW_LANE_STRIPE_THRESHOLD", raising=False)
    c = _client(striping_provider, key, tmp_path / "one")
    try:
        ref = _answers(c)
        spec_ref = _lp(c.chat.completions.create(**_body(2)))
        ls = _lane(c).lane_stats
        assert ls.trips > 0 and ls.striped_channels == 0  # offered by the provider, not asked for: one connection
        assert all(ch.stripes == 1 for ch in _channels(c))
    finally:
        c.close()
    monkeypatch.setenv("PGW_LANE_STRIPES", "4")
    monkeypatch.setenv("PGW_LANE_STRIPE_THRESHOLD", "64")  # the tiny model's bodies are a few hundred bytes
    c = _client(striping_provider, key, tmp_path / "four")
    try:
        got = _answers(c)
        ls = _lane(c).lane_stats
        chans = _channels(c)
        assert ls.trips > 0 and ls.striped_channels >= 1 and ls.stripe_connections == 4
        assert chans and all(ch.stripes == 4 and ch.stripe_threshold == 64 for ch in chans)
        stats = [ch.stats() for ch in chans]
        # bodies really travelled over several connections, both ways
        assert sum(s["striped_up"] for s in stats) > 0 and sum(s["striped_down"] for s in stats) > 0
        assert not {k: v for k, v in ls.fallback_reasons.items() if k.startswith(("error:", "status:"))}
        assert _lp(c.chat.completions.create(**_body(2))) == spec_ref
    finally:
        c.close()
    assert got == ref
    # speculation rows (several rows per trip), striped: the same answer as without speculation rows
    c = _client(striping_provider, key, tmp_path / "spec", speculation="lookup", spec_rows=3)
    try:
        assert [_run(c, j) for j in range(3)] == ref["alone"]
        assert sum(ch.stats()["striped_up"] for ch in _channels(c)) > 0
    finally:
        c.close()


def test_a_provider_without_striping_keeps_one_connection(provider: Provider, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    key = provider.new_key("no-stripes")
    monkeypatch.setenv("PGW_LANE_STRIPES", "4")
    monkeypatch.setenv("PGW_LANE_STRIPE_THRESHOLD", "64")
    c = _client(provider, key, tmp_path)
    try:
        a = _run(c, 0)
        ls = _lane(c).lane_stats
        assert ls.trips > 0 and ls.striped_channels == 0 and all(ch.stripes == 1 for ch in _channels(c))
        assert not {k: v for k, v in ls.fallback_reasons.items() if k.startswith(("error:", "status:"))}
    finally:
        c.close()
    monkeypatch.delenv("PGW_LANE_STRIPES")
    c = _client(provider, key, tmp_path)
    try:
        assert _run(c, 0) == a
    finally:
        c.close()
