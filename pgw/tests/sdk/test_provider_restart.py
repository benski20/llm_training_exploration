"""A long-lived client under a provider that restarts (``docs/sdk/reliability.md``, "the fast lane").

A real ``pgw service`` process on loopback (TLS, client certificates, the TCP+TLS trip lane behind a fault-injection
proxy, accounts), the tiny model, plain masks, and one client that lives through every test of the module, as a
``pgw sdk serve`` process lives through its provider's updates:

* the provider is stopped and started again on the same address and state while the client lives: the answers
  stay bit-identical, and within :data:`BACK_S` seconds of the provider being ready every round trip is on the
  native lane again (lane ``open``, ``trip_engine`` / ``trip_native`` / ``decode_native`` unchanged, the same lane
  trips per answer as before, no fallback), without a request having to ask for it;
* while only the lane is unreachable the answers continue on the slower channel, bit-identical, and that is
  visible: one WARNING, ``lane: down`` and a ``slow_path`` sentence in ``status()`` and ``pgw sdk status``,
  counters; the client returns to the lane by itself when it is reachable again;
* while the provider is down a request fails with a retryable error and the status says the fast lane is down.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.chaos import ChaosProxy
from tests.sdk.conftest import MODEL, Provider, _launch, free_port, start_provider, stop_provider
from tests.sdk.test_lane_multi import _client, _run

fast = pytest.importorskip("pgw_fast")
pytestmark = pytest.mark.timeout(900)

#: seconds after the provider is ready (or the lane reachable) within which every trip is on the lane again
BACK_S = 20.0
NATIVE = {"trip_engine": True, "trip_native": True, "decode_native": True, "prime_check": True}


class Live:
    """The provider, the proxy in front of its lane port, and the client that outlives the restarts."""

    def __init__(self, prov: Provider, lane: ChaosProxy, client: Any, root: Path):
        self.prov, self.lane, self.client, self.root = prov, lane, client, root
        self.ref = [_run(client, j) for j in range(3)]
        self.trips_per_answer = self.answer(0)["trips"]

    def model(self) -> dict[str, Any]:
        return dict(self.client.status()["models"][MODEL])

    def stats(self) -> Any:
        return self.client._engine.models[MODEL].runtime.client.lane_stats

    def answer(self, j: int = 0) -> dict[str, int]:
        """One answer, checked bit-identical; the lane trips and fallbacks it took."""
        ls = self.stats()
        t0, f0 = ls.trips, ls.fallbacks
        assert _run(self.client, j) == self.ref[j]
        ls = self.stats()
        return {"trips": ls.trips - t0, "fallbacks": ls.fallbacks - f0}

    def fast_again(self, timeout_s: float, *, traffic: bool = True) -> float:
        """Seconds until the status says the lane is open (and, with ``traffic``, an answer ran wholly on it)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.model().get("lane") == "open":
                if not traffic:
                    return time.monotonic() - t0
                got = self.answer(0)
                if got == {"trips": self.trips_per_answer, "fallbacks": 0}:
                    return time.monotonic() - t0
            elif traffic:
                self.answer(0)  # served meanwhile, on the slower channel, bit-identical
            time.sleep(0.2)
        raise AssertionError(f"the fast lane is not back after {timeout_s:.0f} s: {self.model().get('lane_health')}")


@pytest.fixture(scope="module")
def live(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[Live]:
    lane_port = free_port()
    proxy = ChaosProxy(lane_port)
    prov = start_provider(tmp_path_factory.mktemp("restart-provider"), sdk_pack_dir, pki, lane_port=lane_port,
                          public_lane_port=proxy.port)
    root = tmp_path_factory.mktemp("restart-client")
    client = None
    try:
        client = _client(prov, prov.new_key("restart"), root, timeout=120)
        yield Live(prov, proxy, client, root)
    finally:
        proxy.mode = "pass"
        if client is not None:
            client.close()
        stop_provider(prov)
        proxy.close()


def _lane_warnings(caplog: Any) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == "pgw.wire.lane" and "fast lane" in r.getMessage()]


def _status_cli(root: Path) -> str:
    from click.testing import CliRunner

    from pgw.cli.main import cli

    r = CliRunner().invoke(cli, ["sdk", "status", "--no-masks", "--cache-dir", str(root / "cache"), "--state-dir",
                                 str(root / "state")], catch_exceptions=False)
    assert r.exit_code == 0, r.output
    return str(r.output)


#: before the fix: after a restart the lane stays off for a fixed 30 s (every trip on the slower channel), nothing
#: is logged above INFO and the status keeps saying ``lane: open``
_BEFORE_FIX = pytest.mark.xfail(strict=True, reason="the client does not report or leave the slow path by itself")


def test_the_fast_lane_is_in_use_before_anything_happens(live: Live) -> None:
    m = live.model()
    assert m["lane"] == "open" and m["native"] == NATIVE and "slow_path" not in m
    assert live.trips_per_answer > 0
    assert live.answer(1) == {"trips": live.trips_per_answer, "fallbacks": 0}


@_BEFORE_FIX
def test_the_fast_lane_returns_after_a_provider_restart(live: Live, caplog: Any) -> None:
    """Stop and start the provider (same ports, same state) under the live client: bit-identical answers, and
    every trip on the native lane again within BACK_S of the provider being ready."""
    caplog.set_level(logging.INFO)
    before = live.model()
    live.prov.proc.terminate()
    live.prov.proc.wait(timeout=60)
    time.sleep(1.0)
    _launch(live.prov)  # returns when /readyz answers
    took = live.fast_again(BACK_S)
    after = live.model()
    assert after["lane"] == "open" and after["native"] == before["native"] == NATIVE and "slow_path" not in after
    for j in range(3):  # and it stays there: every answer wholly on the lane, bit-identical
        assert live.answer(j) == {"trips": live.trips_per_answer, "fallbacks": 0}
    h = after["lane_health"]
    assert h["state"] == "open" and h["outages"] >= 1 and h["recoveries"] == h["outages"] and not h["retrying"]
    warned = _lane_warnings(caplog)
    assert len([w for w in warned if "is down" in w]) == 1, warned  # one WARNING for the outage, not one per trip
    assert len([w for w in warned if "is back" in w]) == 1, warned
    print(f"fast lane back {took:.1f} s after the provider was ready; {live.trips_per_answer} lane trips per answer")


@_BEFORE_FIX
def test_the_slow_path_is_reported_and_left_when_the_lane_is_reachable_again(live: Live, caplog: Any) -> None:
    """Only the lane port is unreachable (the service still answers): answers continue on the slower channel,
    bit-identical; the status, the CLI and the log say so; the client returns to the lane by itself."""
    caplog.set_level(logging.INFO)
    live.fast_again(60.0)  # (whatever an earlier test left)
    h0 = live.model().get("lane_health") or {}
    live.lane.mode = "refuse"
    live.lane.drop()
    try:
        for j in range(3):
            got = live.answer(j)  # bit-identical, none of it on the lane
            assert got["trips"] == 0 and got["fallbacks"] >= live.trips_per_answer
        m = live.model()
        h = m["lane_health"]
        assert m["lane"] == "down" and m["native"] == NATIVE
        assert m["slow_path"].startswith("the fast lane is down, retrying")
        assert h["state"] == "down" and h["outages"] == h0["outages"] + 1 and h["retrying"] is True
        assert h["recover_attempts"] > h0["recover_attempts"] and h["slow_trips"] > h0["slow_trips"]
        live.client._engine._write_status()
        assert "slow path: the fast lane is down, retrying" in _status_cli(live.root)
        assert len([w for w in _lane_warnings(caplog) if "is down" in w]) == 1
    finally:
        live.lane.mode = "pass"
    live.fast_again(BACK_S, traffic=False)  # by itself: no request asked for it
    assert live.answer(0) == {"trips": live.trips_per_answer, "fallbacks": 0}
    m = live.model()
    assert m["lane"] == "open" and "slow_path" not in m
    assert m["lane_health"]["recoveries"] == m["lane_health"]["outages"]
    live.client._engine._write_status()
    assert "slow path" not in _status_cli(live.root)


@_BEFORE_FIX
def test_the_degraded_state_is_reported_while_the_provider_is_down(live: Live) -> None:
    from pgw.sdk import PGWAPIError

    live.fast_again(60.0)
    live.prov.proc.terminate()
    live.prov.proc.wait(timeout=60)
    try:
        with pytest.raises(PGWAPIError) as ei:
            _run(live.client, 0)
        assert ei.value.retryable
        m = live.model()
        assert m["lane"] == "down" and m["lane_health"]["retrying"] is True
        assert m["slow_path"].startswith("the fast lane is down, retrying")
        assert "slow path: the fast lane is down, retrying" in _status_cli(live.root)
    finally:
        _launch(live.prov)
    live.fast_again(BACK_S)
    assert live.answer(2) == {"trips": live.trips_per_answer, "fallbacks": 0}
