"""``pgw sdk serve`` held to the standard of a public API (:mod:`pgw.sdk.serve_guard`): wrong tokens are locked out
with a back-off (per address and overall), the caller's address comes from a forwarded header only when the operator
said a proxy of theirs is in front, request rate and requests in progress are limited, a slow or oversized request
is cut off, the token file is re-read with an overlap for the previous token, and the access log holds metadata only.

No model and no network: a stand-in client behind the real server on a loopback port; time is a fake clock wherever
a test waits for a lockout or a grace period."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from pgw.sdk.serve import MAX_BODY, GatewayServer
from pgw.sdk.serve_guard import (
    FRONT_DOORS,
    LOCKOUT_BASE_S,
    ORIGIN_SECRET_HEADER,
    AccessLog,
    Arrival,
    AuthThrottle,
    FrontDoor,
    RequestGate,
    ServeGuard,
    ServeLimits,
    TokenFile,
    Tokens,
    client_address,
    token_id,
)

TOKEN = "access-token-current-0123456789abcdefghij"  # noqa: S105 - a test value
NEW = "access-token-rotated-0123456789abcdefghij"
SECRET = "origin-secret-current-0123456789abcdefghijk"  # noqa: S105 - a test value
SECRET2 = "origin-secret-rotated-0123456789abcdefghijk"
PROMPT_TEXT = "the merger closes on friday"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class _Models:
    def list(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "m", "object": "model"}]}


class _Completions:
    def __init__(self) -> None:
        self.hold = threading.Event()
        self.hold.set()
        self.entered = threading.Semaphore(0)

    def create(self, **body: Any) -> Any:
        self.entered.release()
        self.hold.wait(10)
        if body.get("boom"):
            raise RuntimeError(f"internal detail about {body['messages']}")
        return {"id": "c1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}


class _Client:
    def __init__(self) -> None:
        self.models = _Models()
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions()


class Server:
    def __init__(self, token: str | None = TOKEN, *, token_file: Path | None = None, clock: Any = None,
                 front_door: Any = None, origin_secret_file: Path | None = None, **limits: Any):
        self.clock = clock or time.monotonic
        self.out = io.StringIO()
        self.guard = ServeGuard(token, token_file=token_file, limits=ServeLimits(**limits), clock=self.clock,
                                log_stream=self.out, front_door=front_door, origin_secret_file=origin_secret_file)
        self.client = _Client()
        self.srv = GatewayServer(("127.0.0.1", 0), self.client, model="m", guard=self.guard)
        self.port = self.srv.server_address[1]
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=20, trust_env=False)
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def get(self, token: str | None = TOKEN, path: str = "/v1/models", **headers: str) -> httpx.Response:
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        return self.http.get(path, headers={**headers, "Connection": "close"})

    def lines(self) -> list[dict[str, Any]]:
        for _ in range(100):  # the line is written after the answer: wait for the handler to finish
            if self.guard._connections == 0:
                break
            time.sleep(0.01)
        return [json.loads(line) for line in self.out.getvalue().splitlines()]

    def close(self) -> None:
        self.client.chat.completions.hold.set()
        self.http.close()
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def make() -> Iterator[Any]:
    made: list[Server] = []

    def _make(*a: Any, **kw: Any) -> Server:
        made.append(Server(*a, **kw))
        return made[-1]

    try:
        yield _make
    finally:
        for s in made:
            s.close()


# ---- wrong tokens: lockout and back-off (fake clock) ---------------------------------------------------------------
def test_lockout_starts_after_the_free_failures_and_doubles() -> None:
    clock = Clock()
    t = AuthThrottle(free=3, max_s=8.0, clock=clock)
    assert [t.fail("10.0.0.1") for _ in range(3)] == [0.0, 0.0, 0.0] and t.blocked("10.0.0.1") == (0.0, "")
    seen = []
    for _ in range(6):
        lock = t.fail("10.0.0.1")
        seen.append(lock)
        wait, why = t.blocked("10.0.0.1")
        assert wait == lock and why == "locked_out"
        clock.advance(lock - 0.01)
        assert t.blocked("10.0.0.1")[0] > 0  # still locked just before the end
        clock.advance(0.02)
        assert t.blocked("10.0.0.1") == (0.0, "")
    assert seen == [1.0, 2.0, 4.0, 8.0, 8.0, 8.0]  # 1 s, doubling, capped
    assert t.blocked("10.0.0.2") == (0.0, "")  # another address is not affected


def test_a_success_clears_the_count_and_quiet_time_forgets_it() -> None:
    clock = Clock()
    t = AuthThrottle(free=2, max_s=60.0, clock=clock)
    for _ in range(2):
        t.fail("10.0.0.1")
    t.success("10.0.0.1")
    assert t.fail("10.0.0.1") == 0.0 and t.fail("10.0.0.1") == 0.0 and t.fail("10.0.0.1") == 1.0
    clock.advance(901)  # 15 minutes without a failure: the count starts again
    assert t.blocked("10.0.0.1") == (0.0, "") and t.fail("10.0.0.1") == 0.0


def test_the_global_cap_slows_a_distributed_guesser_but_not_known_callers() -> None:
    clock = Clock()
    t = AuthThrottle(free=10, global_per_min=20, clock=clock)
    t.success("192.0.2.10")  # a caller that has authenticated before
    for i in range(20):  # twenty addresses, one wrong token each: nobody reaches a per-address lockout
        assert t.blocked(f"198.51.100.{i}") == (0.0, "")
        t.fail(f"198.51.100.{i}")
    wait, why = t.blocked("198.51.100.200")  # the next unknown address has to wait
    assert why == "too_many_failures" and 1.0 <= wait <= 60.0
    assert t.blocked("192.0.2.10") == (0.0, "")  # the known caller does not
    clock.advance(61)
    assert t.blocked("198.51.100.200") == (0.0, "")


def test_ipv6_failures_are_counted_per_64_and_the_table_is_bounded() -> None:
    t = AuthThrottle(free=1, max_keys=4, clock=Clock())
    t.fail("2001:db8:1:2::1")
    assert t.fail("2001:db8:1:2:ffff::9") == 1.0  # the same /64: the second failure
    assert t.blocked("2001:db8:1:3::1") == (0.0, "")
    for i in range(50):
        t.fail(f"10.1.0.{i}")
    assert len(t._bad) == 4


# ---- the caller's address ----------------------------------------------------------------------------------------
def test_a_forwarded_address_is_believed_only_as_far_as_the_operator_said() -> None:
    h = {"X-Forwarded-For": "6.6.6.6, 203.0.113.7, 10.0.1.5"}
    assert client_address(h, "10.0.9.9", 0) == "10.0.9.9"  # no proxy named: the header is ignored
    assert client_address(h, "10.0.9.9", 1) == "10.0.1.5"  # what the load balancer saw
    assert client_address(h, "10.0.9.9", 2) == "203.0.113.7"  # what CloudFront saw; 6.6.6.6 is the caller's claim
    assert client_address({"X-Forwarded-For": "203.0.113.7"}, "10.0.9.9", 2) == "203.0.113.7"
    assert client_address({}, "10.0.9.9", 2) == "10.0.9.9"
    assert client_address({"X-Forwarded-For": "not an address"}, "10.0.9.9", 1) == "10.0.9.9"
    assert client_address({"X-Forwarded-For": "203.0.113.7:4711"}, "p", 1) == "203.0.113.7"
    assert client_address({"X-Forwarded-For": "[2001:db8::1]:4711"}, "p", 1) == "2001:db8::1"


def test_untrusted_forwarded_header_cannot_evade_or_move_a_lockout(make: Any) -> None:
    clock = Clock()
    s = make(clock=clock, auth_failures=2)
    for i in range(3):  # a different claimed address each time: all counted against the connection's address
        r = s.get("wrong-token-000000000000000000000000000", **{"X-Forwarded-For": f"203.0.113.{i}"})
        assert r.status_code == 401
    assert r.headers["Retry-After"] == "2" and r.headers["WWW-Authenticate"] == "Bearer"
    r = s.get(TOKEN, **{"X-Forwarded-For": "203.0.113.99"})  # even the right token waits out the lockout
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert r.json()["error"]["code"] == "too_many_attempts"
    clock.advance(1.5)
    assert s.get(TOKEN).status_code == 200
    assert {x["client"] for x in s.lines()} == {"127.0.0.1"}


def test_behind_a_trusted_proxy_each_caller_has_its_own_lockout(make: Any) -> None:
    s = make(clock=Clock(), auth_failures=1, forwarded_hops=2)
    bad = {"X-Forwarded-For": "9.9.9.9, 203.0.113.7, 10.0.1.5"}  # 9.9.9.9: sent by the caller, ignored
    for _ in range(2):
        assert s.get("wrong-token-000000000000000000000000000", **bad).status_code == 401
    assert s.get(TOKEN, **bad).status_code == 429
    assert s.get(TOKEN, **{"X-Forwarded-For": "9.9.9.9, 203.0.113.8, 10.0.1.5"}).status_code == 200
    fails = [x for x in s.lines() if x["event"] == "auth_failure"]
    assert {x["client"] for x in fails} == {"203.0.113.7"} and [x["reason"] for x in fails] == [
        "wrong", "wrong", "locked_out"]


# ---- the front door: which forwarded headers are believed ----------------------------------------------------------
#: every header a caller might forge to look like someone else, like a TLS user, or like another site
FORGED = {"Host": "internal:8000", "X-Forwarded-For": "6.6.6.6", "X-Forwarded-Proto": "https",
          "CloudFront-Forwarded-Proto": "https", "X-Forwarded-Host": "evil.example", "X-Real-IP": "6.6.6.6",
          "Forwarded": "for=6.6.6.6;proto=https;host=evil.example", "CloudFront-Viewer-Address": "6.6.6.6:1"}
PEER = "10.0.9.9"


def test_with_no_trusted_hop_a_request_is_what_its_connection_says() -> None:
    assert FRONT_DOORS == ("direct", "tls", "cloudfront", "proxy")
    assert FrontDoor().kind == "direct" and FrontDoor().hops == 0  # the default believes nothing
    # nothing in front (or a TCP load balancer): the connection's address, the scheme unknown, the request's Host
    assert FrontDoor("direct").arrival(FORGED, PEER) == Arrival(PEER, "", "internal:8000", False)
    # a load balancer that ends TLS and adds no header (an AWS Network Load Balancer with a certificate): https is
    # a fact of the configuration; the address is still the connection's (the balancer keeps the caller's there)
    assert FrontDoor("tls").arrival(FORGED, PEER) == Arrival(PEER, "https", "internal:8000", False)
    assert FrontDoor("tls").arrival({**FORGED, "X-Forwarded-Proto": "http", "CloudFront-Forwarded-Proto": "http"},
                                    PEER).scheme == "https"
    for kind in ("direct", "tls"):
        d = FrontDoor(kind)
        assert d.hops == 0 and not d.came_through(FORGED)
        assert d.arrival({"Host": "bad host!"}, PEER).host == "" and d.arrival({}, PEER).host == ""
        with pytest.raises(ValueError, match="forwarded hop"):
            FrontDoor(kind, hops=1)
        with pytest.raises(ValueError, match="origin secret"):
            FrontDoor(kind, secret=Tokens(SECRET))


def test_cloudfront_is_one_hop_with_its_own_headers_and_only_with_the_origin_secret() -> None:
    with pytest.raises(ValueError, match="origin secret"):
        FrontDoor("cloudfront")  # without the secret anything inside the network could pose as CloudFront
    with pytest.raises(ValueError, match="1 forwarded hop"):
        FrontDoor("cloudfront", hops=2, secret=Tokens(SECRET))
    d = FrontDoor("cloudfront", secret=Tokens(SECRET))
    assert d.hops == 1
    via = {"Host": "d111.cloudfront.net", ORIGIN_SECRET_HEADER: SECRET, "CloudFront-Forwarded-Proto": "https",
           "X-Forwarded-For": "6.6.6.6, 203.0.113.7",  # the caller's claim, then what CloudFront saw
           "X-Forwarded-Proto": "http", "X-Forwarded-Host": "evil.example"}  # not CloudFront's: never read
    assert d.arrival(via, PEER) == Arrival("203.0.113.7", "https", "d111.cloudfront.net", True)
    assert d.arrival({**via, "CloudFront-Forwarded-Proto": "http"}, PEER).scheme == "http"
    assert d.arrival({**via, "CloudFront-Forwarded-Proto": "gopher"}, PEER).scheme == ""
    no_proto = {k: v for k, v in via.items() if k != "CloudFront-Forwarded-Proto"}
    assert d.arrival(no_proto, PEER).scheme == ""  # X-Forwarded-Proto does not stand in for it
    # not through CloudFront: no secret, a wrong one, an empty one, the previous deployment's, or the header twice
    for bad in (None, "wrong-secret-0123456789abcdefghijklmnopqr", "", SECRET[:-1], f"{SECRET},{SECRET}",
                f"{SECRET}, x"):
        h = {**via, **({} if bad is None else {ORIGIN_SECRET_HEADER: bad})}
        if bad is None:
            del h[ORIGIN_SECRET_HEADER]
        assert d.arrival(h, PEER) == Arrival(PEER, "", "d111.cloudfront.net", False), bad
    assert d.arrival({**FORGED, ORIGIN_SECRET_HEADER: "x"}, PEER) == Arrival(PEER, "", "internal:8000", False)


def test_a_proxy_of_the_operators_own_is_n_hops_with_the_usual_headers() -> None:
    d = FrontDoor("proxy")
    assert d.hops == 1 and d.secret is None
    h = {"Host": "internal:8000", "X-Forwarded-For": "6.6.6.6, 203.0.113.7", "X-Forwarded-Proto": "http, https",
         "X-Forwarded-Host": "evil.example, llm.example.com", "CloudFront-Forwarded-Proto": "http"}
    assert d.arrival(h, PEER) == Arrival("203.0.113.7", "https", "llm.example.com", True)
    assert FrontDoor("proxy", hops=2).arrival({**h, "X-Forwarded-For": "6.6.6.6, 203.0.113.7, 10.0.1.5"},
                                              PEER).client == "203.0.113.7"
    assert d.arrival({"Host": "internal:8000", "X-Forwarded-Host": "not a host"}, PEER) == Arrival(
        PEER, "", "internal:8000", True)
    with pytest.raises(ValueError, match="at least one"):
        FrontDoor("proxy", hops=0)
    with pytest.raises(ValueError, match="one of direct, tls, cloudfront, proxy"):
        FrontDoor("alb")
    # with a secret the proxy's word counts only on requests that carry it
    s = FrontDoor("proxy", secret=Tokens(SECRET))
    assert s.arrival(h, PEER) == Arrival(PEER, "", "internal:8000", False)
    assert s.arrival({**h, ORIGIN_SECRET_HEADER: SECRET}, PEER).client == "203.0.113.7"


def test_the_front_door_follows_from_what_the_operator_said() -> None:
    f = FrontDoor.from_settings
    assert (f().kind, f().hops) == ("direct", 0)
    assert (f(hops=2).kind, f(hops=2).hops) == ("proxy", 2)  # --forwarded-hops alone, as before
    # --trusted-proxy with no hop was "TLS ends in front, nothing is forwarded": exactly a TLS load balancer. The
    # chat used to believe forwarded headers there; now nothing is believed and https is taken from the setting
    assert (f(tls_in_front=True).kind, f(tls_in_front=True).hops) == ("tls", 0)
    assert f(tls_in_front=True, hops=1).kind == "proxy"
    # a stated kind decides; the hop count is read for a proxy only
    assert (f("tls", hops=1, tls_in_front=True).kind, f("tls", hops=1).hops) == ("tls", 0)
    assert (f("direct", hops=3).kind, f("direct", hops=3).hops) == ("direct", 0)
    assert f(" Proxy ").hops == 1 and f("proxy", hops=3).hops == 3
    assert f("cloudfront", hops=1, secret=Tokens(SECRET)).hops == 1
    with pytest.raises(ValueError):
        f("cloudfront")
    # the guard builds it the same way from its limits
    assert ServeGuard(TOKEN).front_door.kind == "direct"
    assert ServeGuard(TOKEN, limits=ServeLimits(forwarded_hops=2)).front_door.hops == 2
    assert ServeGuard(TOKEN, front_door="tls", limits=ServeLimits(forwarded_hops=1)).front_door.hops == 0
    for d in (f(), f("tls"), f("proxy"), f("cloudfront", secret=Tokens(SECRET))):
        assert d.describe() and SECRET not in d.describe()


def test_the_api_lockout_follows_the_front_door(make: Any, tmp_path: Path) -> None:
    """One reading of the request for the API as for the chat: behind CloudFront the lockout is per caller, and an
    application inside the network that calls the load balancer directly cannot move it with a forged header."""
    f = tmp_path / "origin-secret"
    f.write_text(SECRET + "\n")
    s = make(clock=Clock(), auth_failures=1, front_door="cloudfront", origin_secret_file=f)
    wrong = "wrong-token-000000000000000000000000000"
    via = {ORIGIN_SECRET_HEADER: SECRET, "X-Forwarded-For": "9.9.9.9, 203.0.113.7"}
    for _ in range(2):
        assert s.get(wrong, **via).status_code == 401
    assert s.get(TOKEN, **via).status_code == 429  # that caller is locked out ...
    assert s.get(TOKEN, **{**via, "X-Forwarded-For": "203.0.113.8"}).status_code == 200  # ... the next one is not
    # the same claim without the secret: the connection's address is what counts
    for i in range(2):
        assert s.get(wrong, **{"X-Forwarded-For": f"198.51.100.{i}"}).status_code == 401
    assert s.get(TOKEN, **{"X-Forwarded-For": "198.51.100.77"}).status_code == 429
    fails = [x["client"] for x in s.lines() if x["event"] == "auth_failure"]
    assert fails == ["203.0.113.7"] * 3 + ["127.0.0.1"] * 3
    assert SECRET not in s.out.getvalue()


def test_the_origin_secret_rotates_with_an_overlap_and_is_never_logged(
        make: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    clock = Clock()
    f = tmp_path / "origin-secret"
    f.write_text(SECRET)
    s = make(clock=clock, front_door="cloudfront", origin_secret_file=f, origin_secret_grace_min=10)
    door = s.guard.front_door
    assert s.guard.limits.origin_secret_grace_min == 10 and ServeLimits().origin_secret_grace_min == 60
    old, new = {ORIGIN_SECRET_HEADER: SECRET}, {ORIGIN_SECRET_HEADER: SECRET2}
    assert door.came_through(old) and not door.came_through(new)
    with caplog.at_level(logging.WARNING, logger="pgw.sdk.serve_guard"):
        f.write_text(SECRET2 + "\n")
        clock.advance(2)
        s.guard.tick()  # every request does this
        assert door.came_through(new) and door.came_through(old)  # CloudFront has not been redeployed yet
        f.write_text("")  # a truncated file changes nothing
        clock.advance(2)
        s.guard.tick()
        assert door.came_through(new) and door.came_through(old)
        clock.advance(601)
        assert door.came_through(new) and not door.came_through(old)
    said = caplog.text
    assert "origin secret file: new origin secret (not logged) in force" in said
    assert SECRET not in said and SECRET2 not in said and token_id(SECRET2) not in said
    with pytest.raises(ValueError, match="origin secret file must hold one origin secret"):
        ServeGuard(TOKEN, front_door="cloudfront", origin_secret_file=f)


def test_a_missing_token_is_refused_but_is_not_a_guess(make: Any) -> None:
    s = make(clock=Clock(), auth_failures=1)
    for _ in range(5):
        assert s.get(None).status_code == 401
    assert s.get(TOKEN).status_code == 200  # no lockout from requests that carried no token
    assert {x["reason"] for x in s.lines() if x["event"] == "auth_failure"} == {"missing"}


# ---- request rate and requests in progress -------------------------------------------------------------------------
def test_gate_limits_rate_and_requests_in_progress_per_token_and_overall() -> None:
    clock = Clock()
    g = RequestGate(ServeLimits(rate_per_min=3, rate_total_per_min=5, max_requests=2, max_requests_total=3), clock)
    assert g.enter("a") == (0, 0.0, "") and g.enter("a") == (0, 0.0, "")
    status, wait, why = g.enter("a")
    assert status == 429 and wait > 0 and "in progress with this token" in why
    assert g.enter("b")[0] == 0
    assert g.enter("b")[0] == 503  # three in progress overall
    for t in ("a", "a", "b"):
        g.leave(t)
    assert g.in_progress() == 0
    assert g.enter("a")[0] == 0  # the third request of this minute with token a
    g.leave("a")
    status, wait, why = g.enter("a")
    assert status == 429 and 1.0 <= wait <= 60.0 and "per minute with this token" in why
    assert g.enter("b")[0] == 0  # the fifth overall
    g.leave("b")
    assert g.enter("b")[0] == 503 and "per minute" in g.enter("b")[2]
    clock.advance(61)
    assert g.enter("a")[0] == 0
    unlimited = RequestGate(ServeLimits(rate_per_min=0, rate_total_per_min=0, max_requests=0, max_requests_total=0),
                            clock)
    assert all(unlimited.enter("a")[0] == 0 for _ in range(500))


def test_a_request_beyond_the_requests_in_progress_gets_429_with_retry_after(make: Any) -> None:
    s = make(max_requests=1)
    comp = s.client.chat.completions
    comp.hold.clear()
    body = {"messages": [{"role": "user", "content": "x"}]}
    first: list[httpx.Response] = []
    t = threading.Thread(target=lambda: first.append(s.http.post(
        "/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {TOKEN}"})))
    t.start()
    assert comp.entered.acquire(timeout=10)
    r = s.get(TOKEN)
    assert r.status_code == 429 and r.headers["Retry-After"] == "6" and r.json()["error"]["code"] == "rate_limit_exceeded"
    comp.hold.set()
    t.join(10)
    assert first[0].status_code == 200 and s.get(TOKEN).status_code == 200  # the slot came back


def test_the_defaults_leave_the_measured_use_alone() -> None:
    lim = ServeLimits()
    # the client library generates 8 requests at once and queues the rest: the port admits more than that
    assert lim.max_requests >= 32 and lim.max_requests_total >= 64 and lim.rate_per_min >= 600
    assert (lim.max_header_bytes, lim.header_timeout_s, lim.body_timeout_s, lim.idle_timeout_s) == (32768, 10, 120, 120)
    assert lim.token_grace_min == 15 and lim.forwarded_hops == 0 and lim.access_log is True
    assert MAX_BODY == 8 << 20


def test_limits_come_from_the_environment_and_flags_win() -> None:
    env = {"PGW_SERVE_RATE_PER_MIN": "30", "PGW_SERVE_TOKEN_GRACE_MIN": "0.5", "PGW_SERVE_ACCESS_LOG": "0",
           "PGW_SERVE_TRUSTED_PROXY": "1"}
    lim = ServeLimits.from_env(env, max_requests=4, rate_total_per_min=None)
    assert (lim.rate_per_min, lim.token_grace_min, lim.access_log, lim.max_requests) == (30, 0.5, False, 4)
    assert lim.forwarded_hops == 1 and lim.rate_total_per_min == 1200
    assert ServeLimits.from_env({**env, "PGW_SERVE_FORWARDED_HOPS": "2"}).forwarded_hops == 2
    assert ServeLimits.from_env({}).forwarded_hops == 0
    with pytest.raises(ValueError, match="PGW_SERVE_RATE_PER_MIN is not a number"):
        ServeLimits.from_env({"PGW_SERVE_RATE_PER_MIN": "many"})
    with pytest.raises(ValueError):
        ServeLimits(header_timeout_s=0)


# ---- token rotation ------------------------------------------------------------------------------------------------
def test_rotation_accepts_the_previous_token_for_the_grace_period_only() -> None:
    clock = Clock()
    retired: list[int] = []
    t = Tokens(TOKEN, grace_s=900, clock=clock)
    t.on_retire = lambda: retired.append(1)
    assert t.match(TOKEN) == token_id(TOKEN) and t.match(NEW) is None and t.match("") is None
    assert t.rotate(NEW) and not t.rotate(NEW)
    assert t.match(NEW) == token_id(NEW) and t.match(TOKEN) == token_id(TOKEN)  # both during the overlap
    clock.advance(899)
    assert t.match(TOKEN) == token_id(TOKEN) and not retired
    clock.advance(2)
    assert t.match(TOKEN) is None and t.match(NEW) == token_id(NEW) and retired == [1]
    third = "access-token-third-0123456789abcdefghijkl"
    t.rotate(TOKEN)
    t.rotate(third)  # two rotations in a row: only the one before the current is kept
    assert t.match(NEW) is None and t.match(TOKEN) and t.match(third)
    now = Tokens(TOKEN, grace_s=0, clock=clock)  # no grace: the old token ends at once
    now.rotate(NEW)
    assert now.match(TOKEN) is None and now.match(NEW)
    assert len(token_id(TOKEN)) == 8 and token_id(TOKEN) not in TOKEN


def test_the_token_file_is_reread_when_it_changes_at_most_once_a_second(tmp_path: Path) -> None:
    clock = Clock()
    f = tmp_path / "token"
    f.write_text(TOKEN + "\n")
    t = TokenFile(f, grace_s=60, clock=clock)
    f.write_text(NEW + "\n")
    assert not t.refresh() and t.match(NEW) is None  # looked at less than a second ago
    clock.advance(1.1)
    assert t.refresh() and t.match(NEW) and t.match(TOKEN)
    replacement = tmp_path / "token.new"  # the way the managed endpoint writes it: a new file moved into place
    replacement.write_text(TOKEN)
    os.replace(replacement, f)
    assert t.refresh(force=True) and t.current == TOKEN  # SIGHUP: now, without waiting for the second
    clock.advance(5)
    assert not t.refresh()  # unchanged: not read again


@pytest.mark.parametrize("bad", ["", "   \n", "two words\n", "line one\nline two\n", "café-token\n", "x" * 5000])
def test_a_malformed_token_file_never_disables_or_changes_authentication(
        tmp_path: Path, bad: str, caplog: pytest.LogCaptureFixture) -> None:
    clock = Clock()
    f = tmp_path / "token"
    f.write_text(TOKEN)
    t = TokenFile(f, grace_s=60, clock=clock)
    f.write_text(bad)
    clock.advance(2)
    with caplog.at_level(logging.ERROR, logger="pgw.sdk.serve_guard"):
        assert not t.refresh()
        clock.advance(2)
        assert not t.refresh()
    assert t.required and t.current == TOKEN and t.previous is None and t.match(TOKEN) and t.match(bad.strip()) is None
    assert len(caplog.records) == 1 and "the current token stays in force" in caplog.text  # once, not per request
    assert bad.strip()[:12] not in caplog.text or not bad.strip()
    f.unlink()  # a file that disappears changes nothing either
    clock.advance(2)
    assert not t.refresh() and t.match(TOKEN)
    f.write_text(NEW)  # and a good file afterwards is picked up
    clock.advance(2)
    assert t.refresh() and t.match(NEW)


def test_a_token_file_that_is_bad_at_start_is_refused(tmp_path: Path) -> None:
    f = tmp_path / "token"
    f.write_text("\n")
    with pytest.raises(ValueError, match="token file"):
        TokenFile(f)


def test_rotating_the_file_switches_callers_without_downtime(make: Any, tmp_path: Path,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    clock = Clock()
    f = tmp_path / "token"
    f.write_text(TOKEN + "\n")
    s = make(None, token_file=f, clock=clock, token_grace_min=15)
    assert s.get(TOKEN).status_code == 200 and s.get(NEW).status_code == 401
    f.write_text(NEW + "\n")
    clock.advance(1.5)
    with caplog.at_level(logging.WARNING, logger="pgw.sdk.serve_guard"):
        assert s.get(NEW).status_code == 200  # picked up by the next request
    assert s.get(TOKEN).status_code == 200 and s.srv.token == NEW  # the old one still works: the overlap
    clock.advance(14 * 60)
    assert s.get(TOKEN).status_code == 200
    clock.advance(61)
    assert s.get(TOKEN).status_code == 401 and s.get(NEW).status_code == 200
    ids = [x["token"] for x in s.lines() if x["event"] == "access" and x["status"] == 200]
    assert ids == [token_id(TOKEN), token_id(NEW), token_id(TOKEN), token_id(TOKEN), token_id(NEW)]
    assert TOKEN not in caplog.text and NEW not in caplog.text and token_id(NEW) in caplog.text
    f.write_text("")  # a broken rotation: authentication stays as it was
    clock.advance(2)
    assert s.get(NEW).status_code == 200 and s.get(None).status_code == 401


def test_the_chat_sign_in_follows_the_rotation(tmp_path: Path) -> None:
    from pgw.chat.documents import MemoryDocuments
    from pgw.chat.server import ChatApp
    from pgw.chat.store import MemoryStore
    from pgw.chat.testing import FakeBackend

    clock = Clock()
    f = tmp_path / "token"
    f.write_text(TOKEN)
    app = ChatApp(FakeBackend(), MemoryStore(), documents=MemoryDocuments(), token=TOKEN, auth="cookie",
                  mount="/chat", deployment="endpoint", default_model="m", static_dir=tmp_path)
    guard = ServeGuard(token_file=f, limits=ServeLimits(token_grace_min=1), clock=clock, log_stream=io.StringIO())
    srv = GatewayServer(("127.0.0.1", 0), _Client(), guard=guard, chat=app)
    try:
        app.sessions.create()
        assert app.check_token(TOKEN) and not app.check_token(NEW) and not app.check_token(None)
        f.write_text(NEW)
        clock.advance(2)
        guard.tick()
        # the sign-in takes what the API takes: both tokens during the overlap; signed-in browsers stay
        assert app.check_token(NEW) and app.check_token(TOKEN) and len(app.sessions) == 1
        clock.advance(61)
        guard.tick()
        assert not app.check_token(TOKEN) and app.check_token(NEW)
        assert len(app.sessions) == 0  # and browsers sign in again, with the new token
    finally:
        srv.server_close()


# ---- which routes need the token; headers; CORS --------------------------------------------------------------------
def test_only_healthz_answers_without_the_token_and_it_says_nothing_but_alive(make: Any) -> None:
    s = make()
    r = s.http.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}
    for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
        for auth in ({}, {"Authorization": "Bearer nope-nope-nope-nope-nope-nope-nope"}, {"Authorization": TOKEN},
                     {"Authorization": f"Basic {TOKEN}"}):
            r = s.http.request(method, path, headers={**auth, "Connection": "close"}, content=b"{}")
            assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key", (method, path, auth)
            assert TOKEN not in r.text and "nope" not in r.text
    # everything else is not a route at all (404, whatever the token), the chat's paths included when it is off
    for method, path in (("GET", "/"), ("GET", "/v1"), ("GET", "/v1/completions"), ("POST", "/v1/models"),
                         ("GET", "/chat/api/info"), ("DELETE", "/v1/models"), ("OPTIONS", "/v1/models"),
                         ("GET", "/metrics"), ("GET", "/healthz/extra")):
        assert s.http.request(method, path, headers={"Connection": "close"}).status_code == 404, (method, path)
    assert s.get(TOKEN).status_code == 200


def test_api_answers_are_not_cached_or_sniffed_and_cors_is_closed(make: Any) -> None:
    s = make()
    origin = {"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
    answers = [s.http.get("/healthz", headers=origin), s.get(TOKEN, **origin), s.get(None, **origin),
               s.http.options("/v1/chat/completions", headers=origin), s.http.get("/nowhere", headers=origin),
               s.http.post("/v1/chat/completions", headers={**origin, "Authorization": f"Bearer {TOKEN}"},
                           json={"messages": [{"role": "user", "content": "x"}]})]
    for r in answers:
        assert r.headers["Cache-Control"] == "no-store" and r.headers["X-Content-Type-Options"] == "nosniff"
        assert not [h for h in r.headers if h.lower().startswith("access-control-")], r.headers
    assert answers[-1].status_code == 200


def test_errors_do_not_repeat_the_request_or_the_token(make: Any) -> None:
    s = make()
    auth = {"Authorization": f"Bearer {TOKEN}"}
    r = s.http.post("/v1/chat/completions", headers=auth, content=f"not json {PROMPT_TEXT}".encode())
    assert r.status_code == 400 and PROMPT_TEXT not in r.text
    r = s.http.post("/v1/chat/completions", headers=auth,
                    json={"boom": True, "messages": [{"role": "user", "content": PROMPT_TEXT}]})
    assert r.status_code == 500 and r.json()["error"]["message"] == "internal error"
    assert PROMPT_TEXT not in r.text and TOKEN not in r.text
    r = s.http.get(f"/v1/{PROMPT_TEXT.replace(' ', '-')}", headers=auth)
    assert r.status_code == 404 and "merger" not in r.text


# ---- the access log ------------------------------------------------------------------------------------------------
def test_access_log_line_shape_and_no_secrets_or_content(make: Any) -> None:
    s = make()
    body = {"messages": [{"role": "user", "content": PROMPT_TEXT}], "user": "alice@example.com"}
    raw = json.dumps(body).encode()
    r = s.http.post("/v1/chat/completions?file=quarterly-report.pdf", content=raw, headers={
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "Connection": "close",
        "X-PGW-Filename": "quarterly-report.pdf", "Cookie": "session=cookie-value-1234"})
    assert r.status_code == 200
    s.get("wrong-token-000000000000000000000000000", "/v1/models?q=" + PROMPT_TEXT.replace(" ", "+"))
    s.http.get(f"/{TOKEN}", headers={"Connection": "close"})  # a token pasted into the address by mistake
    s.http.get("/healthz")
    lines = s.lines()
    text = s.out.getvalue()
    ok, failure, refused, other = lines
    assert set(ok) == {"event", "time", "method", "path", "status", "bytes_in", "bytes_out", "duration_ms", "client",
                       "token"}
    assert (ok["event"], ok["method"], ok["path"], ok["status"], ok["client"]) == (
        "access", "POST", "/v1/chat/completions", 200, "127.0.0.1")
    assert ok["token"] == token_id(TOKEN) and ok["bytes_in"] > len(raw) and ok["bytes_out"] > len(r.content)
    assert 0 <= ok["duration_ms"] < 10_000 and ok["time"].endswith("Z") and len(ok["time"]) == 24
    assert failure == {"event": "auth_failure", "time": failure["time"], "path": "/v1/models", "client": "127.0.0.1",
                       "reason": "wrong", "status": 401, "retry_after": 0}
    assert (refused["event"], refused["status"], refused["token"], refused["path"]) == ("access", 401, "-", "/v1/models")
    assert (other["path"], other["status"]) == ("/(other)", 404)
    for secret in (TOKEN, "Bearer", PROMPT_TEXT, "merger", "quarterly", "alice", "cookie-value", "wrong-token"):
        assert secret not in text, secret
    assert "healthz" not in text  # the load balancer's check is not logged


def test_the_access_log_can_be_turned_off_and_survives_a_closed_stream() -> None:
    out = io.StringIO()
    AccessLog(out, enabled=False).access(method="GET", path="/v1/models", status=200, bytes_in=1, bytes_out=1,
                                         duration_s=0.1, client="c")
    assert out.getvalue() == ""
    out.close()
    AccessLog(out).auth_failure(path="/v1/models", client="c", reason="wrong", status=401)  # must not raise
    live = io.StringIO()
    AccessLog(live, wall=lambda: 1796083200.5).access(method="BREW", path="/chat/api/documents/d_1?name=a.pdf",
                                                      status=200, bytes_in=1, bytes_out=2, duration_s=0.0123, client="c")
    rec = json.loads(live.getvalue())
    assert rec["method"] == "OTHER" and rec["path"] == "/chat/api/documents/d_1" and rec["duration_ms"] == 12.3
    assert rec["time"] == "2026-12-01T00:00:00.500Z"


# ---- size limits and slow requests ---------------------------------------------------------------------------------
def _raw(port: int, data: bytes, wait: float = 5.0) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=wait) as c:
        c.sendall(data)
        got = b""
        try:
            while chunk := c.recv(65536):
                got += chunk
        except (TimeoutError, ConnectionError):
            pass
        return got


def test_an_oversized_head_or_body_is_refused(make: Any) -> None:
    s = make(max_header_bytes=2048)
    big = b"GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Pad: " + b"a" * 4096 + b"\r\n\r\n"
    got = _raw(s.port, big)
    assert got.startswith(b"HTTP/1.1 431 ") and b"aaaa" not in got and b"Connection: close" in got
    many = b"GET /v1/models HTTP/1.1\r\n" + b"".join(b"X-%d: y\r\n" % i for i in range(400)) + b"\r\n"
    assert _raw(s.port, many).startswith(b"HTTP/1.1 431 ")
    assert _raw(s.port, b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\n\r\n").split(b" ")[1] in (b"414", b"431")
    too_long = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\nAuthorization: Bearer "
                % (MAX_BODY + 1) + TOKEN.encode() + b"\r\n\r\n{}")
    got = _raw(s.port, too_long)
    assert got.startswith(b"HTTP/1.1 413 ") and b"Connection: close" in got
    chunked = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n"
               b"Authorization: Bearer " + TOKEN.encode() + b"\r\n\r\n2\r\n{}\r\n0\r\n\r\n")
    assert _raw(s.port, chunked).startswith(b"HTTP/1.1 411 ")
    assert s.get(TOKEN).status_code == 200
    assert [x["status"] for x in s.lines()][:2] == [431, 431]


def test_a_slow_sender_cannot_hold_a_connection(make: Any) -> None:
    s = make(header_timeout_s=0.4, body_timeout_s=0.4, idle_timeout_s=30)
    # 1. a connection that sends nothing, 2. one that trickles its headers: both are closed after the header timeout
    for trickle in (b"", b"GET /v1/models HTTP/1.1\r\nX-A: "):
        t0 = time.monotonic()
        with socket.create_connection(("127.0.0.1", s.port), timeout=10) as c:
            c.sendall(trickle)
            got = b""
            for _ in range(40):  # one byte every 50 ms: each read succeeds, the whole head still runs out of time
                try:
                    if trickle:
                        c.sendall(b"a")
                except OSError:
                    break
                c.settimeout(0.05)
                try:
                    chunk = c.recv(4096)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                got += chunk
            took = time.monotonic() - t0
        assert took < 1.5 and got == b"", (trickle, took, got)
    # 3. a body that does not arrive: the request ends with the body timeout, not with the idle timeout
    t0 = time.monotonic()
    head = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\nAuthorization: Bearer "
            + TOKEN.encode() + b"\r\n\r\n{")
    assert _raw(s.port, head, wait=10) == b"" and time.monotonic() - t0 < 1.5
    assert s.guard.gate.in_progress() == 0  # its slot came back
    assert s.get(TOKEN).status_code == 200  # and the server still answers
    statuses = [x["status"] for x in s.lines() if x["event"] == "access"]
    assert statuses == [408, 408, 200]


def test_a_body_that_was_not_read_is_never_taken_for_the_next_request(make: Any) -> None:
    """Behind a proxy that shares its connections to the server between callers (CloudFront does), a request whose
    body the server leaves unread would be followed by that body read as a request of its own: its answer would
    go to the next caller, and that caller's answer to the one after. Every route that answers from the headers
    alone therefore ends the connection."""
    s = make()
    smuggled = b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n"
    for line, status in ((b"POST /nothing HTTP/1.1", b"404"), (b"GET /healthz HTTP/1.1", b"200"),
                         (b"POST /v1/chat/completions HTTP/1.1", b"401"), (b"GET /v1/models HTTP/1.1", b"401"),
                         (b"DELETE /v1/models HTTP/1.1", b"404"), (b"POST /chat/api/login HTTP/1.1", b"404")):
        got = _raw(s.port, line + b"\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(smuggled) + smuggled)
        assert got.startswith(b"HTTP/1.1 " + status), (line, got[:60])
        assert got.count(b"HTTP/1.1 ") == 1, (line, got)  # one answer: the body was not answered as a request
        if status != b"200":
            assert b"Connection: close" in got, line
    # with the right token the same holds for a route that reads no body
    got = _raw(s.port, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + TOKEN.encode()
               + b"\r\nContent-Length: %d\r\n\r\n" % len(smuggled) + smuggled)
    assert got.startswith(b"HTTP/1.1 200") and got.count(b"HTTP/1.1 ") == 1
    # two requests sent one after the other on one connection are still two requests (nothing was announced)
    two = _raw(s.port, b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\nGET /healthz HTTP/1.1\r\nHost: x\r\n"
                       b"Connection: close\r\n\r\n")
    assert two.count(b"HTTP/1.1 200") == 2
    # a length a proxy in front could read differently is refused outright
    for bad in (b"Content-Length: 5\r\nContent-Length: 50", b"Content-Length: 5, 5", b"Content-Length: +5",
                b"Content-Length: -1", b"Content-Length: 0x10", b"Content-Length: 5\r\nTransfer-Encoding: chunked"):
        got = _raw(s.port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer "
                   + TOKEN.encode() + b"\r\n" + bad + b"\r\n\r\n" + b"{}   " + smuggled)
        assert got[:12] in (b"HTTP/1.1 400", b"HTTP/1.1 411") and got.count(b"HTTP/1.1 ") == 1, (bad, got[:80])
        assert b"Connection: close" in got


def test_what_an_outsider_without_the_token_can_learn(make: Any) -> None:
    """Liveness and nothing else: no version, no model name, no hint whether a path or a token exists."""
    s = make()
    r = s.get(None, "/healthz")
    assert r.json() == {"status": "ok"} and r.headers["server"].strip() == "pgw"
    assert "python" not in str(r.headers).lower()
    seen = set()
    for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("GET", "/v1/anything"),
                         ("GET", "/"), ("GET", "/metrics"), ("GET", "/docs"), ("PUT", "/v1/models"),
                         ("GET", "/chat/"), ("OPTIONS", "/v1/models")):
        r = s.http.request(method, path, headers={"Connection": "close"})
        assert r.status_code in (401, 404), (method, path)
        assert r.headers["server"].strip() == "pgw" and r.headers["cache-control"] == "no-store"
        seen.add(r.text)
    assert len(seen) == 2  # one text for "no token", one for "not found": nothing about the request comes back
    # a body the JSON parser cannot go into is refused, not a crash (and only after the token was checked)
    r = s.http.post("/v1/chat/completions", content=b"[" * 200000, headers={
        "Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json", "Connection": "close"})
    assert r.status_code == 400 and s.get().status_code == 200


def test_an_old_tls_version_reported_by_cloudfront_is_refused_at_the_port_too(make: Any, tmp_path: Path) -> None:
    f = tmp_path / "origin-secret"
    f.write_text(SECRET)
    s = make(front_door="cloudfront", origin_secret_file=f)
    via = {ORIGIN_SECRET_HEADER: SECRET, "X-Forwarded-For": "203.0.113.7"}
    for version, ok in (("TLSv1.3:TLS_AES_128_GCM_SHA256:fullHandshake", True), ("TLSv1.2:ECDHE-RSA-AES128-GCM-SHA256:"
                        "sessionResumed", True), ("TLSv1.1:AES128-SHA:fullHandshake", False), ("TLSv1:x:y", False),
                        ("SSLv3:x:y", False)):
        r = s.get(TOKEN, **{**via, "CloudFront-Viewer-TLS": version})
        assert (r.status_code == 200) is ok, version
        if not ok:
            assert r.status_code == 403 and "TLS 1.2" in r.json()["error"]["message"]
    # the header means something only from CloudFront: without the origin secret it is a caller's claim
    assert s.get(TOKEN, **{"CloudFront-Viewer-TLS": "TLSv1:x:y"}).status_code == 200
    assert not FrontDoor("tls").arrival({"CloudFront-Viewer-TLS": "TLSv1:x:y"}, PEER).old_tls


def test_the_serving_process_keeps_its_memory_from_other_processes_of_its_user() -> None:
    """The key and the token are in the memory of ``pgw sdk serve``. On Linux the command clears the process's
    "dumpable" flag: no core dump, and no other process of the same user (a file parser that was taken over) may
    attach to it or read its memory. Tried in a process of its own, as the command does it."""
    import subprocess
    import sys

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux only")
    code = ("import ctypes, resource\nfrom pgw.sdk.serve import keep_memory_private\n"
            "before = ctypes.CDLL(None).prctl(3, 0, 0, 0, 0)\nok = keep_memory_private()\n"
            "print(before, ok, ctypes.CDLL(None).prctl(3, 0, 0, 0, 0), resource.getrlimit(resource.RLIMIT_CORE))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120,  # noqa: S603
                       env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")})
    assert r.returncode == 0, r.stderr[-400:]
    assert r.stdout.split()[:3] == ["1", "True", "0"] and r.stdout.strip().endswith("(0, 0)")
    from pgw.sdk import cli as sdk_cli

    src = Path(sdk_cli.__file__).read_text(encoding="utf-8")
    assert src.index("keep_memory_private()") < src.index("client = OpenAI(api_key=key_text")  # before the key is used


def test_the_threat_model_table_quotes_the_limits_and_the_arithmetic_in_force() -> None:
    """docs/sdk/managed-endpoint.md, "Public access: what an outsider can and cannot do": every number in it is a
    constant of the code or follows from one."""
    from pgw.chat import documents, extract
    from pgw.chat import server as chat_server

    doc = (Path(__file__).resolve().parents[2] / "docs/sdk/managed-endpoint.md").read_text(encoding="utf-8")
    section = doc.split("### Public access: what an outsider can and cannot do")[1].split("\n### ")[0]
    lim = ServeLimits()
    facts = {
        "10 free wrong tokens": lim.auth_failures == 10,
        "doubles from 1 second to 15 minutes": (LOCKOUT_BASE_S, lim.auth_lockout_max_s) == (1.0, 900.0),
        "120 wrong tokens a minute, 172,800 a day": lim.auth_failures_per_min == 120 and 120 * 60 * 24 == 172_800,
        "within 10 seconds, a body within 120": (lim.header_timeout_s, lim.body_timeout_s) == (10.0, 120.0),
        "At most 256 connections": lim.max_connections == 256,
        "Headers over 32 KiB": lim.max_header_bytes == 32 << 10,
        "An API body over 8 MiB": MAX_BODY == 8 << 20,
        "a chat request over 1 MiB": chat_server.MAX_BODY == 1 << 20,
        "an uploaded file over 20 MB": documents.MAX_UPLOAD_BYTES == 20 << 20,
        "30 seconds of CPU, 2 GB of memory and 60 seconds in all": (
            extract.WORKER_CPU_S, extract.WORKER_MEMORY_BYTES, extract.WORKER_WALL_S) == (30, 2 << 30, 60.0),
        "At most 400 pages": extract.MAX_PDF_PAGES == 400,
        "at most two files are read at once": chat_server.MAX_CONCURRENT_UPLOADS == 2,
        "The token has 256 random bits": 62 ** 43 >= 2 ** 256,  # 43 letters and digits, as the stack makes it
        "rotated every five minutes at 50 MB and five files are kept": True,  # tests/deploy: the bootstrap's rotation
    }
    for text, holds in facts.items():
        assert text in section and holds, text
    # "a chance below 1 in 10^69" for a year at the overall cap
    assert "below 1 in 10^69" in section and lim.auth_failures_per_min * 60 * 24 * 365 / 2 ** 256 < 1e-69
    # "at best about 1,500 guesses a day" from one address: the best an attacker can do is to stop after a few
    # lockouts and wait until the count is forgotten; tried here against the real throttle, for every such plan
    best = 0
    for extra in range(0, 13):
        clock = Clock()
        t = AuthThrottle(free=lim.auth_failures, max_s=lim.auth_lockout_max_s, global_per_min=0, clock=clock)
        start, guesses = clock.t, 0
        while clock.t - start < 86400:
            for _ in range(lim.auth_failures + extra):
                wait, _why = t.blocked("203.0.113.7")
                clock.advance(wait)
                if clock.t - start >= 86400:
                    break
                t.fail("203.0.113.7")
                guesses += 1
            clock.advance(t.window_s + 1)  # no failure for that long: the address starts afresh
        best = max(best, guesses)
    assert "at best about 1,500 guesses a day" in section and 1400 <= best <= 1600, best


def test_connections_beyond_the_cap_are_turned_away(make: Any) -> None:
    s = make(max_connections=2, header_timeout_s=5)
    held = [socket.create_connection(("127.0.0.1", s.port), timeout=5) for _ in range(2)]
    try:
        for _ in range(100):
            if s.guard._connections == 2:
                break
            time.sleep(0.01)
        got = _raw(s.port, b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
        assert got.startswith(b"HTTP/1.1 503 ") and b"Retry-After: 6" in got
    finally:
        for c in held:
            c.close()
    for _ in range(200):
        if s.guard._connections == 0:
            break
        time.sleep(0.01)
    assert s.http.get("/healthz").status_code == 200


# ---- the command ---------------------------------------------------------------------------------------------------
def test_the_command_has_a_flag_for_every_limit() -> None:
    from dataclasses import fields

    from pgw.sdk.cli import _SERVE_LIMITS, sdk_group

    r = CliRunner().invoke(sdk_group, ["serve", "--help"], terminal_width=200)
    assert r.exit_code == 0, r.output
    assert {name for name, _, _ in _SERVE_LIMITS} | {"access_log"} == {f.name for f in fields(ServeLimits)}
    for _, flag, _ in _SERVE_LIMITS:
        assert flag in r.output, flag
    assert "--no-access-log" in r.output and "PGW_SERVE_*" in r.output
    for text in ("--front-door", "[direct|tls|cloudfront|proxy]", "PGW_SERVE_FRONT_DOOR", "--origin-secret-file",
                 "PGW_SERVE_ORIGIN_SECRET_FILE", ORIGIN_SECRET_HEADER):
        assert text in r.output, text


def test_the_command_builds_its_guard_from_flags_environment_and_the_token_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import click

    from pgw.sdk.cli import _serve_guard

    f = tmp_path / "token"
    f.write_text(TOKEN + "\n")
    monkeypatch.setenv("PGW_SERVE_RATE_PER_MIN", "42")
    monkeypatch.setenv("PGW_SERVE_TOKEN_GRACE_MIN", "3")
    guard = _serve_guard(f, {"rate_per_min": None, "max_requests": 5, "access_log": None})
    assert (guard.limits.rate_per_min, guard.limits.max_requests, guard.limits.access_log) == (42, 5, True)
    assert guard.tokens.current == TOKEN and guard.tokens.grace_s == 180 and isinstance(guard.tokens, TokenFile)
    assert not _serve_guard(None, {}).tokens.required  # no token file: no token, as before
    assert _serve_guard(None, {}).limits.forwarded_hops == 0 and _serve_guard(None, {}).front_door.kind == "direct"
    one = _serve_guard(None, {}, trusted_proxy=True)  # --trusted-proxy: one proxy
    assert one.limits.forwarded_hops == 1 and (one.front_door.kind, one.front_door.hops) == ("proxy", 1)
    # --trusted-proxy --forwarded-hops 0 (what the stack set behind a TLS load balancer): TLS in front, no header
    none = _serve_guard(None, {"forwarded_hops": 0}, trusted_proxy=True)
    assert none.limits.forwarded_hops == 0 and (none.front_door.kind, none.front_door.hops) == ("tls", 0)
    assert _serve_guard(None, {}, front_door="tls").front_door.kind == "tls"
    with pytest.raises(click.ClickException, match="needs the origin secret"):
        _serve_guard(None, {}, front_door="cloudfront")
    secret = tmp_path / "origin-secret"
    secret.write_text(SECRET)
    cf = _serve_guard(None, {}, front_door="cloudfront", origin_secret_file=secret)
    assert cf.front_door.came_through({ORIGIN_SECRET_HEADER: SECRET}) and cf.front_door.hops == 1
    f.write_text("\n")  # an empty token file used to mean "no token": now the command refuses to start
    with pytest.raises(click.ClickException, match="token file"):
        _serve_guard(f, {})
    monkeypatch.setenv("PGW_SERVE_MAX_CONNECTIONS", "lots")
    with pytest.raises(click.ClickException, match="PGW_SERVE_MAX_CONNECTIONS"):
        _serve_guard(None, {})
