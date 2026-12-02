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
from tests.chat.conftest import MODEL, parse_sse, text_of

TOKEN = "endpoint-access-token-0123456789abcdef-xyz"  # noqa: S105 - a test value


class _Models:
    def list(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


class _Client:
    """What ``pgw sdk serve`` needs of a :class:`pgw.OpenAI` for the routes these tests touch."""

    models = _Models()


class Endpoint:
    def __init__(self, tmp_path: Path, *, chat: bool = True):
        import threading

        self.backend = FakeBackend(delay=0.001)
        static = tmp_path / "static"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text("<!doctype html><title>PGW Chat</title>")
        (static / "assets" / "app-abcdef12.js").write_text("console.log(1)")
        self.app = ChatApp(self.backend, MemoryStore(), documents=MemoryDocuments(), token=TOKEN, auth="cookie",
                           mount=CHAT_MOUNT, deployment="endpoint", default_model=MODEL, static_dir=static,
                           heartbeat_s=0.2) if chat else None
        self.srv = GatewayServer(("127.0.0.1", 0), _Client(), model=MODEL, token=TOKEN, chat=self.app)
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


def test_behind_a_trusted_proxy_the_forwarded_scheme_host_and_address_count(ep: Endpoint) -> None:
    """An HTTPS front door that ends TLS (``pgw sdk serve --trusted-proxy``): the cookie is Secure because the
    proxy says the browser used https, Origin must be the public https origin, and sign-in attempts are counted
    per forwarded address."""
    ep.app.trusted_proxy = True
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
        # Amazon CloudFront's own header (it forwards the viewer's Host unchanged) wins over the generic one
        cf = {"Host": "d111.cloudfront.example", "CloudFront-Forwarded-Proto": "https", "X-Forwarded-Proto": "http"}
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                     headers={**cf, "Origin": "https://d111.cloudfront.example"})
        assert r.status_code == 200 and "secure" in {a.strip().lower() for a in r.headers["set-cookie"].split(";")}
        assert raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN},
                        headers={**cf, "Origin": "http://d111.cloudfront.example"}).status_code == 403
        # the proxy says plain http: no Secure flag, whatever the page claims
        r = raw.post(f"{ep.origin}/chat/api/login", json={"token": TOKEN, "secure": True},
                     headers={**fwd, "X-Forwarded-Proto": "http", "Origin": "http://abc123.execute-api.example"})
        assert "secure" not in {a.strip().lower() for a in r.headers["set-cookie"].split(";")}
        # wrong tokens are counted against the forwarded address, not the proxy's
        for _ in range(ep.app.limiter.attempts):
            raw.post(f"{ep.origin}/chat/api/login", json={"token": "nope"},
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
    for bad in ("", "x", TOKEN[:-1], TOKEN + "x", None, 5):
        r = ep.http.post("/chat/api/login", json={"token": bad}, headers={"Origin": ep.origin})
        assert r.status_code == 401 and "set-cookie" not in r.headers, bad
    for _ in range(ep.app.limiter.attempts - 6):
        ep.http.post("/chat/api/login", json={"token": "nope"}, headers={"Origin": ep.origin})
    r = ep.http.post("/chat/api/login", json={"token": "nope"}, headers={"Origin": ep.origin})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    # while it is blocked the right token is not even looked at (no oracle, no way around the limit)
    r = ep.login()
    assert r.status_code == 429 and "set-cookie" not in r.headers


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
    assert "--trusted-proxy" in out and "PGW_SERVE_TRUSTED_PROXY" in out
