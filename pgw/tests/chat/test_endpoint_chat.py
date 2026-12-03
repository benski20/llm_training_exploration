"""PGW Chat on a customer's endpoint: ``pgw sdk serve`` serves it under ``/chat`` next to the OpenAI-compatible API.

Sign-in with the endpoint's access token (rate limited), the session cookie's attributes, CSRF and Origin checks on a
port whose public name the server does not know, the CSP on every chat response, the off switch, and that the API
next to it is unchanged."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from pgw.chat.auth import COOKIE, RateLimiter, Sessions
from pgw.chat.documents import MemoryDocuments
from pgw.chat.server import CSP, ChatApp
from pgw.chat.store import MemoryStore
from pgw.chat.testing import FakeBackend
from pgw.sdk.serve import CHAT_MOUNT, GatewayServer
from pgw.sdk.serve_guard import ORIGIN_SECRET_HEADER, FrontDoor, ServeGuard, ServeLimits, Tokens, token_id
from tests.chat.conftest import MODEL, parse_sse, text_of

TOKEN = "endpoint-access-token-0123456789abcdef-xyz"  # noqa: S105 - a test value
ORIGIN_SECRET = "origin-secret-0123456789abcdefghijklmnopqrstu"  # noqa: S105 - a test value


class _Models:
    def list(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


class _Client:
    """What ``pgw sdk serve`` needs of a :class:`pgw.OpenAI` for the routes these tests touch."""

    models = _Models()


class Clock:
    """The guard's clock in these tests: a lockout or a grace period ends when the test says so."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class Endpoint:
    def __init__(self, tmp_path: Path, *, chat: bool = True, front_door: FrontDoor | None = None,
                 token_file: Path | None = None, **limits: Any):
        import io
        import threading

        self.backend = FakeBackend(delay=0.001)
        static = tmp_path / "static"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text("<!doctype html><title>PGW Chat</title>")
        (static / "assets" / "app-abcdef12.js").write_text("console.log(1)")
        self.app = ChatApp(self.backend, MemoryStore(), documents=MemoryDocuments(), token=TOKEN, auth="cookie",
                           mount=CHAT_MOUNT, deployment="endpoint", default_model=MODEL, static_dir=static,
                           heartbeat_s=0.2) if chat else None
        self.log = io.StringIO()
        self.clock = Clock()
        self.guard = ServeGuard(None if token_file else TOKEN, token_file=token_file, front_door=front_door,
                                log_stream=self.log, clock=self.clock,
                                limits=ServeLimits(**{"auth_failures": 3, **limits}))
        self.srv = GatewayServer(("127.0.0.1", 0), _Client(), model=MODEL, chat=self.app, guard=self.guard)
        self.port = self.srv.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.http = httpx.Client(base_url=self.origin, timeout=30, trust_env=False)
        self._t = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._t.start()

    def close(self) -> None:
        self.http.close()
        self.srv.shutdown()
        self.srv.server_close()

    def login(self, **body: Any) -> httpx.Response:
        return self.http.post("/chat/api/login", json={"token": TOKEN, **body}, headers={"Origin": self.origin})

    def h(self, csrf: str, **extra: str) -> dict[str, str]:
        return {"Origin": self.origin, "X-PGW-CSRF": csrf, "Content-Type": "application/json", **extra}


@pytest.fixture
def ep(tmp_path: Path) -> Iterator[Endpoint]:
    e = Endpoint(tmp_path)
    try:
        yield e
    finally:
        e.close()


def test_chat_is_served_under_its_mount_with_the_strict_csp(ep: Endpoint) -> None:
    r = ep.http.get("/chat")
    assert r.status_code == 308 and r.headers["location"] == "/chat/"
    for path in ("/chat/", "/chat/assets/app-abcdef12.js", "/chat/api/session", "/chat/api/info", "/chat/nope"):
        r = ep.http.get(path)
        assert r.headers["content-security-policy"] == CSP, path
        assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["referrer-policy"] == "no-referrer"
    assert ep.http.get("/chat/").text.startswith("<!doctype html>")
    assert "frame-ancestors 'none'" in CSP and "connect-src 'self'" in CSP and "form-action 'none'" in CSP
    assert "unsafe" not in CSP and "http" not in CSP  # nothing inline, nothing from another origin
    assert ep.http.get("/chat/..%2f..%2fetc/passwd").status_code == 404
    assert ep.http.get("/chatx").status_code == 404  # not the mount


def test_the_api_next_to_it_is_unchanged(ep: Endpoint) -> None:
    assert ep.http.get("/healthz").json() == {"status": "ok"}  # liveness only: no token is needed to read it
    assert ep.http.get("/v1/models").status_code == 401
    assert ep.http.get("/v1/models", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert ep.http.get("/nothing").status_code == 404
    assert ep.http.delete("/v1/models").status_code == 404


def test_nothing_works_before_sign_in(ep: Endpoint) -> None:
    s = ep.http.get("/chat/api/session").json()
    assert s == {"app": "PGW Chat", "auth": "cookie", "deployment": "endpoint", "signed_in": False}
    for path in ("/chat/api/info", "/chat/api/conversations", "/chat/api/status"):
        assert ep.http.get(path).status_code == 401, path
    r = ep.http.post("/chat/api/chat", json={"model": MODEL, "message": "hi"}, headers={"Origin": ep.origin})
    assert r.status_code == 401 and ep.backend.requests == []
    # the API's bearer token is not a way into the chat's API: only a session is
    r = ep.http.get("/chat/api/info", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 401


def test_sign_in_sets_a_strict_http_only_cookie_and_gives_a_csrf_token(ep: Endpoint) -> None:
    r = ep.login()
    assert r.status_code == 200 and r.json()["signed_in"] is True and len(r.json()["csrf"]) >= 32
    cookie = r.headers["set-cookie"]
    name, _, rest = cookie.partition("=")
    value = rest.split(";")[0]
    attrs = {a.strip().lower() for a in rest.split(";")[1:]}
    assert name == COOKIE and len(value) >= 32 and TOKEN not in cookie
    assert {"httponly", "samesite=strict", "path=/chat"} <= attrs and "secure" not in attrs
    assert any(a.startswith("max-age=") for a in attrs)
    assert r.headers["cache-control"] == "no-store"
    # the session opens the chat's API, and only the chat's
    assert ep.http.get("/chat/api/info").json()["deployment"] == "endpoint"
    assert ep.http.get("/chat/api/session").json()["csrf"] == r.json()["csrf"]
    assert ep.http.get("/v1/models").status_code == 401


def test_cookie_is_secure_when_the_page_was_loaded_over_tls(ep: Endpoint) -> None:
    # behind a load balancer that ends TLS the server sees plain HTTP: the page says how it was loaded
    assert "secure" in {a.strip().lower() for a in ep.login(secure=True).headers["set-cookie"].split(";")}
    # a forwarding header from just anyone is not believed
    r = ep.http.post("/chat/api/login", json={"token": TOKEN},
                     headers={"Origin": ep.origin, "X-Forwarded-Proto": "https"})
    assert "secure" not in {a.strip().lower() for a in r.headers["set-cookie"].split(";")}


def _secure(r: httpx.Response) -> bool:
    return "secure" in {a.strip().lower() for a in r.headers["set-cookie"].split(";")}


@pytest.fixture
def door(tmp_path: Path) -> Iterator[Any]:
    """An endpoint behind the front door a test names."""
    made: list[Endpoint] = []

    def _make(kind: str, **kw: Any) -> Endpoint:
        made.append(Endpoint(tmp_path / str(len(made)), front_door=FrontDoor(kind, **kw)))
        return made[-1]

    try:
        yield _make
    finally:
        for e in made:
            e.close()


#: what a caller who wants to be taken for someone else, or for a TLS user, might send
FORGED = {"X-Forwarded-For": "203.0.113.66", "X-Forwarded-Proto": "https", "CloudFront-Forwarded-Proto": "https",
          "X-Forwarded-Host": "evil.example", "Forwarded": "for=203.0.113.66;proto=https;host=evil.example",
          "X-Real-IP": "203.0.113.66", "CloudFront-Viewer-Address": "203.0.113.66:4711"}


WRONG = "wrong-token-000000000000000000000000000000"


def _locked_out_after_wrong_tokens(e: Endpoint, headers: dict[str, str], origin: str) -> httpx.Response:
    """Wrong tokens until the port's lockout starts (the free ones, then one more), then the right token."""
    for _ in range(e.guard.limits.auth_failures + 1):
        assert e.http.post("/chat/api/login", json={"token": WRONG},
                           headers={**headers, "Origin": origin}).status_code == 401
    return e.http.post("/chat/api/login", json={"token": TOKEN}, headers={**headers, "Origin": origin})


@pytest.mark.parametrize("kind", ["direct", "tls"])
def test_with_no_trusted_hop_no_forwarded_header_changes_anything(door: Any, kind: str) -> None:
    """Nothing in front, or a load balancer that ends TLS and adds no header (an AWS Network Load Balancer with a
    certificate): a caller's forwarded headers move neither the sign-in limit, nor the cookie's Secure flag, nor
    the host and scheme Origin is checked against."""
    e = door(kind)
    tls = kind == "tls"
    scheme = "https" if tls else "http"
    own = f"{scheme}://127.0.0.1:{e.port}"
    # the Secure flag: known from the configuration behind the TLS load balancer, else the page's own word; never
    # a header's
    assert _secure(e.http.post("/chat/api/login", json={"token": TOKEN}, headers={"Origin": own})) is tls
    forged_http = {**FORGED, "X-Forwarded-Proto": "http", "CloudFront-Forwarded-Proto": "http"}
    for headers in (FORGED, forged_http):
        r = e.http.post("/chat/api/login", json={"token": TOKEN}, headers={**headers, "Origin": own})
        assert r.status_code == 200 and _secure(r) is tls, headers
    assert _secure(e.http.post("/chat/api/login", json={"token": TOKEN, "secure": False},
                               headers={"Origin": own})) is tls
    # Origin: the host this request names, and behind the TLS load balancer over https only
    for origin, ok in ((own, True), ("https://evil.example", False), ("http://evil.example", False),
                       (f"{'http' if tls else 'https'}://127.0.0.1:{e.port}", not tls)):
        r = e.http.post("/chat/api/login", json={"token": TOKEN}, headers={**FORGED, "Origin": origin})
        assert (r.status_code == 200) is ok, (origin, r.status_code)
    # the limiter's key is the connection's address: changing the claimed address does not escape it
    for i in range(e.guard.limits.auth_failures + 1):
        e.http.post("/chat/api/login", json={"token": WRONG},
                    headers={**FORGED, "X-Forwarded-For": f"203.0.113.{i}", "Origin": own})
    assert e.http.post("/chat/api/login", json={"token": TOKEN},
                       headers={**FORGED, "X-Forwarded-For": "198.51.100.1", "Origin": own}).status_code == 429
    # and the API's lockout names the same address in its log
    e.http.get("/v1/models", headers={**FORGED, "Authorization": "Bearer wrong-token-0000000000000000000000"})
    assert '"client":"127.0.0.1"' in e.log.getvalue() and "203.0.113" not in e.log.getvalue()


def test_behind_cloudfront_its_headers_count_only_with_the_origin_secret(door: Any) -> None:
    """Amazon CloudFront in front (one hop): the caller's address is the entry CloudFront appended to
    X-Forwarded-For, the scheme is CloudFront-Forwarded-Proto, the host is the Host CloudFront passed on - but only
    on requests that carry the origin secret CloudFront adds. Anything else reached the port another way (an
    application inside the network calling the load balancer) and is believed nothing."""
    e = door("cloudfront", secret=Tokens(ORIGIN_SECRET))
    name = "d111abcdef8.cloudfront.net"
    via = {"Host": name, "CloudFront-Forwarded-Proto": "https", ORIGIN_SECRET_HEADER: ORIGIN_SECRET,
           # the caller's own claims come first; CloudFront appends what it saw
           "X-Forwarded-For": "6.6.6.6, 203.0.113.7", "X-Forwarded-Proto": "http", "X-Forwarded-Host": "evil.example"}
    r = e.http.post("/chat/api/login", json={"token": TOKEN}, headers={**via, "Origin": f"https://{name}"})
    assert r.status_code == 200 and _secure(r)
    # the page's word cannot unset what CloudFront reported, and an http page cannot act on the https deployment
    assert _secure(e.http.post("/chat/api/login", json={"token": TOKEN, "secure": False},
                               headers={**via, "Origin": f"https://{name}"}))
    for origin in (f"http://{name}", "https://evil.example", f"http://127.0.0.1:{e.port}"):
        assert e.http.post("/chat/api/login", json={"token": TOKEN},
                           headers={**via, "Origin": origin}).status_code == 403, origin
    # wrong tokens are counted against the address CloudFront saw ...
    assert _locked_out_after_wrong_tokens(e, via, f"https://{name}").status_code == 429
    other = {**via, "X-Forwarded-For": "203.0.113.7, 198.51.100.9"}
    assert e.http.post("/chat/api/login", json={"token": TOKEN},
                       headers={**other, "Origin": f"https://{name}"}).status_code == 200
    # ... and the API's lockout too (one reading of the request for both)
    e.http.get("/v1/models", headers={**via, "Authorization": "Bearer wrong-token-0000000000000000000000"})
    assert '"client":"203.0.113.7"' in e.log.getvalue() and "6.6.6.6" not in e.log.getvalue()

    # WITHOUT the secret (or with a wrong one, or sent twice): the same headers from inside the network
    own = f"http://127.0.0.1:{e.port}"
    for bad in ({}, {ORIGIN_SECRET_HEADER: "wrong-secret-0123456789abcdefghijklmnopqr"},
                {ORIGIN_SECRET_HEADER: f"{ORIGIN_SECRET}, {ORIGIN_SECRET}"}):
        forged = {**{k: v for k, v in via.items() if k not in (ORIGIN_SECRET_HEADER, "Host")}, **bad,
                  "X-Forwarded-For": "192.0.2.200"}
        r = e.http.post("/chat/api/login", json={"token": TOKEN}, headers={**forged, "Origin": own})
        assert r.status_code == 200 and not _secure(r), bad  # "https" was a claim: the page's own word decides
        # the claimed public name is not what Origin is checked against
        assert e.http.post("/chat/api/login", json={"token": TOKEN},
                           headers={**forged, "Origin": f"https://{name}"}).status_code == 403
    forged = {k: v for k, v in via.items() if k not in (ORIGIN_SECRET_HEADER, "Host")}
    for i in range(e.guard.limits.auth_failures + 1):  # a new claimed address each time: all counted against the connection
        e.http.post("/chat/api/login", json={"token": WRONG},
                    headers={**forged, "X-Forwarded-For": f"192.0.2.{i}", "Origin": own})
    assert e.http.post("/chat/api/login", json={"token": TOKEN},
                       headers={**forged, "X-Forwarded-For": "192.0.2.99", "Origin": own}).status_code == 429
    e.http.get("/v1/models", headers={**forged, "Authorization": "Bearer wrong-token-0000000000000000000000"})
    assert '"client":"127.0.0.1"' in e.log.getvalue() and "192.0.2." not in e.log.getvalue()
    assert ORIGIN_SECRET not in e.log.getvalue()  # the secret is in no log line


def test_behind_a_trusted_proxy_the_forwarded_scheme_host_and_address_count(door: Any) -> None:
    """An HTTPS front door of the operator's own that ends TLS (``pgw sdk serve --front-door proxy``): the cookie is
    Secure because the proxy says the browser used https, Origin must be the public https origin, and sign-in
    attempts are counted per forwarded address."""
    ep = door("proxy")
    raw = httpx.Client(timeout=30, trust_env=False)
    fwd = {"X-Forwarded-Proto": "https", "X-Forwarded-Host": "abc123.execute-api.example", "X-Forwarded-For":
           "203.0.113.7"}
    try:
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                     headers={**fwd, "Origin": "https://abc123.execute-api.example"})
        assert r.status_code == 200
        attrs = {a.strip().lower() for a in r.headers["set-cookie"].split(";")}
        assert {"secure", "httponly", "samesite=strict"} <= attrs
        cookie = r.headers["set-cookie"].split(";")[0]
        h = {**fwd, "Origin": "https://abc123.execute-api.example", "Cookie": cookie, "X-PGW-CSRF": r.json()["csrf"]}
        assert raw.post(f"{ep.origin}/chat/api/warmup", json={"model": MODEL}, headers=h).status_code == 202
        # the internal name, another public name, or the public name over plain http: all refused
        for origin in (ep.origin, "https://other.execute-api.example", "http://abc123.execute-api.example"):
            r = raw.post(f"{ep.origin}/chat/api/warmup", json={"model": MODEL}, headers={**h, "Origin": origin})
            assert r.status_code == 403, origin
        # a header this kind of front door does not set is not read: CloudFront's is nothing here
        cf = {"Host": "d111.cloudfront.example", "CloudFront-Forwarded-Proto": "https", "X-Forwarded-Proto": "http"}
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                     headers={**cf, "Origin": "http://d111.cloudfront.example"})
        assert r.status_code == 200 and not _secure(r)
        # the nearest proxy's value is the last one, on whichever line it was sent
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN}, headers=[
            ("X-Forwarded-Proto", "https"), ("X-Forwarded-Proto", "http"), ("X-Forwarded-Host", "abc.example"),
            ("Origin", "http://abc.example"), ("Content-Type", "application/json")])
        assert r.status_code == 200 and not _secure(r)
        # the proxy says plain http: no Secure flag, whatever the page claims
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN, "secure": True},
                     headers={**fwd, "X-Forwarded-Proto": "http", "Origin": "http://abc123.execute-api.example"})
        assert "secure" not in {a.strip().lower() for a in r.headers["set-cookie"].split(";")}
        # wrong tokens are counted against the forwarded address, not the proxy's
        for _ in range(ep.guard.limits.auth_failures + 1):
            raw.post(f"{ep.origin}/chat/api/login", json={"token": WRONG},
                     headers={**fwd, "Origin": "https://abc123.execute-api.example"})
        blocked = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                           headers={**fwd, "Origin": "https://abc123.execute-api.example"})
        other = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                         headers={**fwd, "X-Forwarded-For": "198.51.100.9, 203.0.113.99",
                                  "Origin": "https://abc123.execute-api.example"})
        assert blocked.status_code == 429 and other.status_code == 200
    finally:
        raw.close()


def test_answers_stream_token_by_token_with_no_buffering_headers(ep: Endpoint) -> None:
    csrf = ep.login().json()["csrf"]
    ep.backend.delay = 0.05
    import time

    stamps: list[float] = []
    with ep.http.stream("POST", "/chat/api/chat", json={"model": MODEL, "message": "hello"},
                        headers=ep.h(csrf)) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["cache-control"] == "no-store, no-transform" and r.headers["x-accel-buffering"] == "no"
        assert "content-length" not in r.headers and "content-encoding" not in r.headers
        for chunk in r.iter_raw():
            if b'"delta"' in chunk:
                stamps.append(time.monotonic())
    assert len(stamps) >= 8 and stamps[-1] - stamps[0] > 0.3  # deltas arrive spread over time, not in one piece


def test_wrong_tokens_are_refused_and_rate_limited(ep: Endpoint) -> None:
    """The chat's sign-in is counted by the port's own lockout (``pgw.sdk.serve_guard``), the one that counts wrong
    bearer tokens of the API: the same free failures, the same doubling lockout, one count per address for both."""
    for bad in ("", None, 5):  # no token at all is refused but is not a guess (as on the API)
        r = ep.http.post("/chat/api/login", json={"token": bad}, headers={"Origin": ep.origin})
        assert r.status_code == 401 and "set-cookie" not in r.headers, bad
    for bad in ("x", TOKEN[:-1], TOKEN + "x"):  # three guesses: the free ones (auth_failures=3 here)
        r = ep.http.post("/chat/api/login", json={"token": bad}, headers={"Origin": ep.origin})
        assert r.status_code == 401 and "set-cookie" not in r.headers and "retry-after" not in r.headers, bad
    r = ep.http.post("/chat/api/login", json={"token": WRONG}, headers={"Origin": ep.origin})
    assert r.status_code == 401 and r.headers["retry-after"] == "2"  # the fourth starts a lockout of 1 s
    # while it is locked out the right token is not even looked at (no oracle, no way around the limit) ...
    r = ep.login()
    assert r.status_code == 429 and "set-cookie" not in r.headers and int(r.headers["retry-after"]) >= 1
    # ... and neither is the API's bearer token from that address: one lockout for both doors
    r = ep.http.get("/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "too_many_attempts"
    ep.clock.advance(1.5)
    r = ep.http.post("/chat/api/login", json={"token": WRONG}, headers={"Origin": ep.origin})
    assert r.status_code == 401 and r.headers["retry-after"] == "3"  # the next one doubles it
    ep.clock.advance(2.5)
    assert ep.login().status_code == 200
    # and the other way round: wrong bearer tokens on the API lock the chat's sign-in out
    for _ in range(4):
        ep.http.get("/v1/models", headers={"Authorization": f"Bearer {WRONG}"})
    assert ep.login().status_code == 429
    import json as _json

    lines = [_json.loads(x) for x in ep.log.getvalue().splitlines()]
    fails = [x for x in lines if x["event"] == "auth_failure" and x["path"] == "/chat/api/login"]
    assert {x["reason"] for x in fails} == {"wrong", "locked_out"} and TOKEN not in ep.log.getvalue()


def test_sign_in_takes_the_current_and_the_previous_token_and_a_session_ends_with_its_token(tmp_path: Path) -> None:
    """Rotation behaves for the chat as for the API: during the grace period both tokens sign in; when it is over
    the previous token is refused and the browsers that signed in with it are signed out, wherever they are in a
    conversation; a browser that signed in with the new token stays signed in."""
    new = "endpoint-access-token-rotated-0123456789abc"
    f = tmp_path / "token"
    f.write_text(TOKEN)
    e = Endpoint(tmp_path / "e", token_file=f, token_grace_min=1)
    old_browser, new_browser = (httpx.Client(base_url=e.origin, timeout=30, trust_env=False) for _ in range(2))

    def sign_in(c: httpx.Client, token: str) -> httpx.Response:
        return c.post("/chat/api/login", json={"token": token}, headers={"Origin": e.origin})

    try:
        csrf_old = sign_in(old_browser, TOKEN).json()["csrf"]
        assert sign_in(new_browser, new).status_code == 401  # not yet the token
        f.write_text(new + "\n")
        e.clock.advance(2)
        # the overlap: the API and the sign-in take both tokens, the old session works
        assert sign_in(new_browser, new).status_code == 200 and sign_in(httpx.Client(
            base_url=e.origin, trust_env=False), TOKEN).status_code == 200
        for token in (TOKEN, new):
            assert e.http.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code == 200
        assert old_browser.get("/chat/api/info").status_code == 200
        assert {s.token for s in e.app.sessions._s.values()} == {token_id(TOKEN), token_id(new)}
        # the grace period ends: no housekeeping call in between, the next request of the old browser is refused
        e.clock.advance(61)
        assert old_browser.get("/chat/api/info").status_code == 401
        assert old_browser.get("/chat/api/session").json()["signed_in"] is False
        r = old_browser.post("/chat/api/chat", json={"model": MODEL, "message": "hi"},
                             headers={"Origin": e.origin, "X-PGW-CSRF": csrf_old})
        assert r.status_code == 401 and e.backend.requests == []
        assert sign_in(old_browser, TOKEN).status_code == 401  # the old token no longer signs in ...
        assert e.http.get("/v1/models", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401  # ... anywhere
        # the browser that signed in with the new token is untouched
        assert new_browser.get("/chat/api/info").status_code == 200
        assert {s.token for s in e.app.sessions._s.values()} == {token_id(new)}
        # the access log names the token a chat request came from by its id, never the token or the session
        log = e.log.getvalue()
        assert '"path":"/chat/api/info","status":200' in log and f'"token":"{token_id(new)}"' in log
        assert TOKEN not in log and new not in log
        assert not [v for c in (old_browser, new_browser) for v in c.cookies.values() if v in log]
    finally:
        old_browser.close()
        new_browser.close()
        e.close()


def test_a_token_rotated_without_a_grace_period_signs_everyone_out_at_once(tmp_path: Path) -> None:
    f = tmp_path / "token"
    f.write_text(TOKEN)
    e = Endpoint(tmp_path / "e", token_file=f, token_grace_min=0)
    try:
        assert e.login().status_code == 200 and e.http.get("/chat/api/info").status_code == 200
        f.write_text("endpoint-access-token-rotated-0123456789abc")
        e.clock.advance(2)
        assert e.http.get("/chat/api/info").status_code == 401 and len(e.app.sessions) == 0
    finally:
        e.close()


def test_answers_and_uploads_count_against_the_ports_limits(tmp_path: Path) -> None:
    """The chat's generation and upload routes are behind the same gate as the API (requests in progress and
    requests per minute, per session and overall); reading pages, listing conversations and signing in are not."""
    import threading

    e = Endpoint(tmp_path, max_requests=1, max_requests_total=2, rate_per_min=4, rate_total_per_min=100)
    others = [httpx.Client(base_url=e.origin, timeout=30, trust_env=False) for _ in range(2)]
    try:
        csrf = e.login().json()["csrf"]
        e.backend.delay = 0.2  # an answer takes a while
        started = threading.Event()
        first: dict[str, Any] = {}

        def stream(client: httpx.Client, token: str, out: dict[str, Any]) -> None:
            with client.stream("POST", "/chat/api/chat", json={"model": MODEL, "message": "hello"},
                               headers={"Origin": e.origin, "X-PGW-CSRF": token,
                                        "Content-Type": "application/json"}) as r:
                out["status"] = r.status_code
                started.set()
                out["body"] = r.read()

        t = threading.Thread(target=stream, args=(e.http, csrf, first))
        t.start()
        assert started.wait(10)
        # one answer in progress for this session: a second one (another conversation), and an upload, wait
        r = e.http.post("/chat/api/chat", json={"model": MODEL, "message": "again"}, headers=e.h(csrf))
        assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
        assert int(r.headers["retry-after"]) >= 1 and "in progress" in r.json()["error"]["message"]
        up = {"Origin": e.origin, "X-PGW-CSRF": csrf, "Content-Type": "application/octet-stream",
              "X-PGW-Filename": "a.txt"}
        assert e.http.post("/chat/api/documents", content=b"some text", headers=up).status_code == 429
        # what costs nothing stays open
        assert e.http.get("/chat/api/conversations").status_code == 200
        assert e.http.post("/chat/api/warmup", json={"model": MODEL}, headers=e.h(csrf)).status_code == 202
        # another session has its own allowance, up to the port's overall limit (2 in progress: the API counts too)
        tokens = [c.post("/chat/api/login", json={"token": TOKEN}, headers={"Origin": e.origin}).json()["csrf"]
                  for c in others]
        second: dict[str, Any] = {}
        started.clear()
        t2 = threading.Thread(target=stream, args=(others[0], tokens[0], second))
        t2.start()
        assert started.wait(10)
        r = others[1].post("/chat/api/chat", json={"model": MODEL, "message": "third"},
                           headers={"Origin": e.origin, "X-PGW-CSRF": tokens[1]})
        assert r.status_code == 503 and r.json()["error"]["code"] == "busy"
        assert e.http.get("/v1/models", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 503
        t.join(20)
        t2.join(20)
        assert first["status"] == second["status"] == 200 and b'"type": "done"' in first["body"]
        assert e.guard.gate.in_progress() == 0  # every place was given back
        # the rate: 4 answers or uploads a minute for one session here; the refused ones above did not count
        e.backend.delay = 0.001
        codes = [e.http.post("/chat/api/documents", content=b"some text", headers=up).status_code for _ in range(4)]
        assert codes == [201, 201, 201, 429], codes
        e.clock.advance(61)
        assert e.http.post("/chat/api/documents", content=b"some text", headers=up).status_code == 201
        assert len(e.backend.requests) == 2  # the two answers that were admitted, nothing else reached the model
    finally:
        for c in others:
            c.close()
        e.close()


def test_what_an_outsider_can_reach_of_the_chat_without_the_token(ep: Endpoint) -> None:
    """Before sign-in: the page and its files (the same for everyone), whether one is signed in, and the sign-in
    itself. Nothing else, by any method; every answer forbids framing and names no software version."""
    open_routes = {("GET", "/chat/"): 200, ("GET", "/chat/assets/app-abcdef12.js"): 200,
                   ("GET", "/chat/api/session"): 200, ("HEAD", "/chat/"): 200, ("GET", "/chat"): 308}
    closed = [("GET", "/chat/api/info"), ("GET", "/chat/api/status"), ("GET", "/chat/api/conversations"),
              ("GET", "/chat/api/conversations/c_0123456789abcdef"), ("GET", "/chat/api/documents/d_" + "0" * 24),
              ("POST", "/chat/api/chat"), ("POST", "/chat/api/documents"), ("POST", "/chat/api/warmup"),
              ("POST", "/chat/api/linecheck"), ("POST", "/chat/api/logout"), ("DELETE", "/chat/api/conversations"),
              ("POST", "/chat/api/chat/g_0123456789abcdef/stop"), ("PUT", "/chat/api/info"), ("PATCH", "/chat/api/info")]
    for (method, path), status in open_routes.items():
        r = ep.http.request(method, path)
        assert r.status_code == status, (method, path)
    for method, path in closed:
        r = ep.http.request(method, path, headers={"Origin": ep.origin, "Content-Type": "application/json"},
                            content=b"{}" if method != "GET" else None)
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthenticated", (method, path, r.status_code)
    assert ep.http.get("/chat/api/session").json() == {
        "app": "PGW Chat", "auth": "cookie", "deployment": "endpoint", "signed_in": False}
    assert ep.http.options("/chat/api/chat", headers={"Origin": "https://evil.example",
                                                     "Access-Control-Request-Method": "POST"}).status_code == 403
    for method, path in [*open_routes, *closed, ("GET", "/chat/nothing-here")]:
        r = ep.http.request(method, path)
        assert r.headers["x-frame-options"] == "DENY" and "frame-ancestors 'none'" in r.headers[
            "content-security-policy"], (method, path)
        assert r.headers["server"].strip() == "pgw" and "access-control-allow-origin" not in r.headers
        assert "python" not in str(r.headers).lower()
    assert ep.backend.requests == [] and len(ep.app.sessions) == 0
    # JSON nested deeper than the parser goes is a plain 400 at the sign-in, not a dropped connection
    r = ep.http.post("/chat/api/login", content=b"[" * 200000, headers={"Origin": ep.origin,
                                                                        "Content-Type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_request"


def test_a_body_is_read_only_for_a_caller_who_is_signed_in(ep: Endpoint) -> None:
    """An upload may have 20 MB. Before sign-in (or from another origin, or without the CSRF token) the server
    answers from the headers alone and closes: it does not take the body in."""
    import socket

    big = 8 << 20
    head = (f"POST /chat/api/documents HTTP/1.1\r\nHost: 127.0.0.1:{ep.port}\r\nOrigin: {ep.origin}\r\n"
            f"Content-Type: application/octet-stream\r\nX-PGW-Filename: a.txt\r\nContent-Length: {big}\r\n\r\n")
    with socket.create_connection(("127.0.0.1", ep.port), timeout=10) as sock:
        sock.sendall(head.encode())  # the head only: the server must answer without waiting for 8 MB
        answer = sock.recv(65536)
        assert answer.startswith(b"HTTP/1.1 401 ") and b"Connection: close" in answer
    # a small body of a refused request is taken off the connection, so the caller reads the answer
    r = ep.http.post("/chat/api/chat", json={"model": MODEL, "message": "x" * 2000}, headers={"Origin": ep.origin})
    assert r.status_code == 401 and r.json()["error"]["code"] == "unauthenticated"


def test_rate_limiter_windows_and_total() -> None:
    now = [0.0]
    rl = RateLimiter(attempts=3, window_s=60, total=5, clock=lambda: now[0])
    for _ in range(3):
        assert rl.blocked("a") == 0
        rl.fail("a")
    assert rl.blocked("a") > 0 and rl.blocked("b") == 0
    rl.fail("b")
    rl.fail("c")
    assert rl.blocked("d") > 0  # five failures in all: everyone waits
    now[0] = 61
    assert rl.blocked("a") == 0 and rl.blocked("d") == 0


def test_sessions_expire_idle_and_absolutely() -> None:
    now = [0.0]
    s = Sessions(idle_s=100, max_age_s=250, max_sessions=2, clock=lambda: now[0])
    a = s.create()
    assert s.get(a.id) is a and s.get("nope") is None and s.get(None) is None and a.id != a.csrf
    now[0] = 90
    assert s.get(a.id) is a
    now[0] = 180
    assert s.get(a.id) is a  # used again in time
    now[0] = 260
    assert s.get(a.id) is None  # the absolute lifetime
    b = s.create()
    now[0] = 400
    assert s.get(b.id) is None  # idle
    c, d, e = s.create(), s.create(), s.create()
    assert len(s) == 2 and s.get(c.id) is None and s.get(d.id) and s.get(e.id)


def test_state_changing_calls_need_the_csrf_token_and_the_pages_origin(ep: Endpoint) -> None:
    csrf = ep.login().json()["csrf"]
    body = {"model": MODEL, "message": "hi"}
    # no CSRF header, a wrong one, another session's
    assert ep.http.post("/chat/api/chat", json=body, headers={"Origin": ep.origin}).status_code == 403
    assert ep.http.post("/chat/api/chat", json=body, headers=ep.h("x" * 43)).status_code == 403
    other = ep.app.sessions.create()
    assert ep.http.post("/chat/api/chat", json=body, headers=ep.h(other.csrf)).status_code == 403
    # no Origin, a foreign Origin, an Origin that only resembles the host, a cross-site fetch
    h = ep.h(csrf)
    del h["Origin"]
    assert ep.http.post("/chat/api/chat", json=body, headers=h).status_code == 403
    for origin in ("https://evil.example", f"http://127.0.0.1:{ep.port}.evil.example", "null",
                   f"ftp://127.0.0.1:{ep.port}"):
        r = ep.http.post("/chat/api/chat", json=body, headers=ep.h(csrf, Origin=origin))
        assert r.status_code == 403 and r.json()["error"]["code"] == "forbidden_origin", origin
        assert ep.http.get("/chat/api/info", headers={"Origin": origin}).status_code == 403
    r = ep.http.post("/chat/api/chat", json=body, headers=ep.h(csrf, **{"Sec-Fetch-Site": "cross-site"}))
    assert r.status_code == 403
    assert ep.http.post("/chat/api/chat", content="model=x", headers=ep.h(
        csrf, **{"Content-Type": "application/x-www-form-urlencoded"})).status_code == 415
    assert ep.backend.requests == []
    # sign-in itself is also refused from another origin
    assert ep.http.post("/chat/api/login", json={"token": TOKEN},
                        headers={"Origin": "https://evil.example"}).status_code == 403
    assert ep.http.post("/chat/api/login", json={"token": TOKEN}).status_code == 403
    # CORS preflights are refused
    r = ep.http.options("/chat/api/chat", headers={"Origin": "https://evil.example",
                                                   "Access-Control-Request-Method": "POST"})
    assert r.status_code == 403 and "access-control-allow-origin" not in r.headers
    # and with everything in order it works
    r = ep.http.post("/chat/api/chat", json=body, headers=ep.h(csrf))
    assert r.status_code == 200 and text_of(parse_sse(r.text))


def test_the_origin_is_the_host_the_browser_used(ep: Endpoint) -> None:
    """Behind a load balancer the server does not know its name: the page's origin must be the Host it asked for."""
    csrf = ep.login().json()["csrf"]
    cookie = ep.http.cookies.get(COOKIE)
    raw = httpx.Client(timeout=30, trust_env=False)
    try:
        h = {"Host": "chat.bank.example", "Origin": "https://chat.bank.example", "X-PGW-CSRF": csrf,
             "Cookie": f"{COOKIE}={cookie}"}
        r = raw.post(f"{ep.origin}/chat/api/warmup", json={"model": MODEL}, headers=h)
        assert r.status_code == 202
        r = raw.post(f"{ep.origin}/chat/api/warmup", json={"model": MODEL},
                     headers={**h, "Origin": "https://other.bank.example"})
        assert r.status_code == 403
        for bad in ("a b", "evil.example/x", "[", "host:port:1", ""):
            r = raw.get(f"{ep.origin}/chat/api/session", headers={"Host": bad})
            assert r.status_code in (400, 421), bad
    finally:
        raw.close()


def test_sign_out_ends_the_session(ep: Endpoint) -> None:
    csrf = ep.login().json()["csrf"]
    assert ep.http.get("/chat/api/info").status_code == 200
    old = ep.http.cookies.get(COOKIE)
    r = ep.http.post("/chat/api/logout", json={}, headers=ep.h(csrf))
    assert r.status_code == 200 and "max-age=0" in r.headers["set-cookie"].lower()
    raw = httpx.Client(timeout=30, trust_env=False)
    try:  # the old cookie value is dead on the server, whatever the browser does with it
        assert raw.get(f"{ep.origin}/chat/api/info", headers={"Cookie": f"{COOKIE}={old}"}).status_code == 401
    finally:
        raw.close()
    assert len(ep.app.sessions) == 0


def test_chat_works_end_to_end_with_a_session(ep: Endpoint) -> None:
    csrf = ep.login().json()["csrf"]
    info = ep.http.get("/chat/api/info").json()
    assert info["auth"] == "cookie" and info["default_model"] == MODEL and info["features"]["documents"] is True
    r = ep.http.post("/chat/api/chat", json={"model": MODEL, "message": "hello",
                                             "instructions": "Answer in one sentence."}, headers=ep.h(csrf))
    ev = parse_sse(r.text)
    assert ev[0]["type"] == "start" and ev[-1]["type"] == "done"
    assert ep.backend.last_messages[0] == {"role": "system", "content": "Answer in one sentence."}
    cid = ev[0]["conversation_id"]
    assert ep.http.get(f"/chat/api/conversations/{cid}").json()["instructions"] == "Answer in one sentence."
    assert ep.http.delete(f"/chat/api/conversations/{cid}", headers=ep.h(csrf)).json() == {"deleted": True}


def test_no_chat_switch_and_mount_rules(tmp_path: Path) -> None:
    e = Endpoint(tmp_path, chat=False)
    try:
        for path in ("/chat", "/chat/", "/chat/api/session"):
            assert e.http.get(path).status_code == 404, path
        assert e.http.post("/chat/api/login", json={"token": TOKEN}).status_code == 404
        assert e.http.get("/healthz").status_code == 200
    finally:
        e.close()
    with pytest.raises(ValueError, match="access token"):
        ChatApp(FakeBackend(), MemoryStore(), auth="cookie", mount="/chat")
    with pytest.raises(ValueError, match="32"):
        ChatApp(FakeBackend(), MemoryStore(), auth="cookie", mount="/chat", token="short")
    with pytest.raises(ValueError, match="mount"):
        ChatApp(FakeBackend(), MemoryStore(), token=TOKEN, mount="chat/")
    with pytest.raises(ValueError, match="/chat"):
        GatewayServer(("127.0.0.1", 0), _Client(), chat=ChatApp(FakeBackend(), MemoryStore(), token=TOKEN,
                                                                auth="cookie", mount="/talk"))


def test_serve_command_has_the_off_switch() -> None:
    from pgw.sdk.cli import sdk_group

    out = CliRunner().invoke(sdk_group, ["serve", "--help"]).output
    assert "--no-chat" in out and "--chat-document-tokens" in out and "/chat" in out
    assert "--prefix-cache [auto|on|off]" in out and "[default: auto]" in out  # reuse stays the library's default
    assert "--trusted-proxy" in out and "PGW_SERVE_TRUSTED_PROXY" in out
    # where the chat is reached, for the platform's Chat page; the off switch; the platform's address for the look
    for flag in ("--public-url", "--name", "--no-register", "--platform-url", "PGW_SERVE_PUBLIC_URL",
                 "PGW_SERVE_REGISTER", "PGW_SERVE_PLATFORM_URL"):
        assert flag in out, flag
    for bad in (["--public-url", "ftp://h.example"], ["--platform-url", "https://h.example/p?x=1"]):
        r = CliRunner().invoke(sdk_group, ["serve", "--model", "m", *bad], env={"PGW_API_KEY": ""})
        assert r.exit_code != 0 and "address" in r.output, r.output


def test_the_chat_names_the_platform_only_when_the_endpoint_was_told_its_address(tmp_path: Path) -> None:
    from pgw.chat.server import platform_address

    assert platform_address("https://Console.Example/platform/") == "https://console.example/platform"
    assert platform_address("http://127.0.0.1:8443/platform") == "http://127.0.0.1:8443/platform"
    for bad in ("javascript:alert(1)", "https://u:p@h.example/platform", "https://h.example/p?x=1",
                "https://h.example/p#x", "//h.example/p", "https://h.example/a b", "https://h.example/" + "a" * 300):
        with pytest.raises(ValueError, match="platform address"):
            platform_address(bad)
    e = Endpoint(tmp_path)
    try:
        assert "platform" not in e.http.get("/chat/api/session").json()  # not told: the chat stands alone
        e.app.platform_url = platform_address("https://console.example/platform/")
        # known before sign-in (the sign-in page has the platform's frame too); an address, nothing else
        assert e.http.get("/chat/api/session").json()["platform"] == "https://console.example/platform"
        assert e.login().json()["platform"] == "https://console.example/platform"
        # the page still loads nothing from there: the policy names no other origin
        csp = e.http.get("/chat/").headers["content-security-policy"]
        assert "console.example" not in csp and "default-src 'none'" in csp and "script-src 'self'" in csp
        assert e.http.get("/chat/").headers["referrer-policy"] == "no-referrer"
    finally:
        e.close()
