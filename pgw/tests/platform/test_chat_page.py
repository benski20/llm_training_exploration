"""The platform's Chat section: the organisation's endpoints, each a door to the chat its own server serves.

The platform is the provider's. The chat must therefore not be one of its pages, and the endpoint's access token
must never reach it. The platform learns where an endpoint's chat is and whether it is ready (the endpoint tells
it), nothing else. These tests check the page's states, that no form field could carry a token or a typed address,
that the two scripts cannot talk to a server, and (in a real browser, against a real endpoint chat) that the token
made at launch signs the chat in without ever being part of a request to the platform, leaves the address bar and
the history at once, and that a browser without the token is told where it is and gets the sign-in."""

from __future__ import annotations

import dataclasses
import io
import os
import re
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pgw.platform import pages, ui
from pgw.platform.app import SECURITY_HEADERS, STATIC_DIR
from pgw.platform.client import Endpoint, SdkKey
from pgw.platform.fixtures import FixtureAccounts
from tests.platform.test_routes import login, make

JS = STATIC_DIR / "chat-link.js"
TOKEN_JS = STATIC_DIR / "endpoint-token.js"
ADDRESS = "https://chat.internal.bank.example/chat/"
PGW = Path(__file__).resolve().parents[2]


def _key(**kw: Any) -> SdkKey:
    base = SdkKey("key_a", "one", "pgw_live_…AAAA", "live", None, 1000.0, None, None, "a@x.example")
    return dataclasses.replace(base, **kw)


def _accounts(keys: list[SdkKey] | None = None, endpoints: list[Endpoint] | None = None) -> FixtureAccounts:
    acc = FixtureAccounts()
    if keys is not None:
        acc._keys = {k.id: k for k in keys}
    if endpoints is not None:
        acc.sample_endpoints = endpoints
    return acc


def _ep(name: str = "pgw-ep-endpoint", url: str = ADDRESS, status: str = "ready", progress: float | None = None,
        age: float = 20.0) -> Endpoint:
    now = time.time()
    return Endpoint(name, name, url, "qwen2.5-7b-instruct", status, progress, now - 3600, now - age)


def _main(html: str) -> str:
    return html[html.index('<main id="main"'):html.index("</main>")]


# ---- the lock rule ----------------------------------------------------------------------------------------------
def test_chat_unlocks_when_a_live_key_has_been_used() -> None:
    assert pages.chat_ready([]) == (False, False)
    assert pages.chat_ready([_key()]) == (True, False)  # a key, but no server has connected with it
    assert pages.chat_ready([_key(last_used_at=2000.0)]) == (True, True)
    # a revoked key does not count, used or not
    assert pages.chat_ready([_key(last_used_at=2000.0, revoked_at=3000.0)]) == (False, False)
    assert pages.chat_ready([_key(last_used_at=2000.0, revoked_at=3000.0), _key(id="key_b")]) == (True, False)
    assert pages.chat_ready([_key(), _key(id="key_b", last_used_at=5.0)]) == (True, True)


@pytest.mark.parametrize(("keys", "done"), [([], 0), ([_key()], 1)])
def test_no_endpoint_yet_points_to_the_launch(keys: list[SdkKey], done: int) -> None:
    html = login(make(_accounts(keys, []), chat_page=True)).get("/platform/chat").text
    assert 'id="chat-locked"' in html and "No endpoint yet" in html
    assert html.count('<li class="chat-step is-done">') == done and html.count('<li class="chat-step') == 2
    assert 'href="/platform/quickstart?path=need"' in html and pages.CHAT_TRUST in html
    # nothing of the list: no endpoint, no address field, no script
    for part in ("chat-endpoints", "chat-address", "chat-link.js", "endpoint-token.js", 'id="chat-go"'):
        assert part not in html, part


def test_a_server_that_runs_but_has_not_registered() -> None:
    """A key was used (a server of theirs runs), but no endpoint told us where its chat is: say so, offer the
    launch and the typed address."""
    html = _main(login(make(_accounts(None, []), chat_page=True)).get("/platform/chat").text)
    assert 'id="chat-none"' in html and "No endpoint has registered yet." in html and "--public-url" in html
    assert 'href="/platform/quickstart?path=need"' in html and 'id="chat-locked"' not in html
    assert '<details class="chat-other" id="chat-other">' in html and 'id="chat-address"' in html


def test_the_list_shows_each_endpoint_and_how_far_it_is() -> None:
    eps = [_ep(), _ep("pgw-ep-staging", "https://chat.staging.example/chat/", "setup", 0.4),
           _ep("pgw-ep-new", "http://10.0.3.7:8000/chat/", "starting"),
           _ep("pgw-ep-old", "https://old.example/chat/", "ready", age=3 * 3600.0)]
    # an endpoint registered although no key shows a use yet: the list wins over the lock
    r = login(make(_accounts([_key()], eps), chat_page=True)).get("/platform/chat")
    html = _main(r.text)
    assert r.status_code == 200 and 'id="chat-locked"' not in html and "Your endpoints" in html
    rows = re.findall(r'<li class="chat-endpoint" data-endpoint="([^"]+)" data-state="([a-z]+)">(.*?)</li>', html, re.S)
    assert [(n, s) for n, s, _ in rows] == [("pgw-ep-endpoint", "ready"), ("pgw-ep-staging", "setup"),
                                           ("pgw-ep-new", "starting"), ("pgw-ep-old", "stale")]
    body = {n: b for n, _, b in rows}
    assert "Ready" in body["pgw-ep-endpoint"] and "Setting up 40%" in body["pgw-ep-staging"]
    assert "chat-endpoint-bar" in body["pgw-ep-staging"] and "chat-endpoint-bar" not in body["pgw-ep-endpoint"]
    assert "Starting" in body["pgw-ep-new"] and "Not seen for 3 h" in body["pgw-ep-old"]
    assert pages.ENDPOINT_STALE_S == 300.0  # five minutes without a word from the server
    # a chat without a certificate is marked before it is opened
    assert 'class="chat-endpoint-plain"' in body["pgw-ep-new"] and "chat-endpoint-plain" not in body["pgw-ep-endpoint"]
    for name, _state, b in rows:
        # the door: this tab, no Referer, the registered address and nothing added to it by the server
        a = re.search(r"<a[^>]*data-chat-open[^>]*>", b)
        url = next(ep.chat_url for ep in eps if ep.name == name)
        assert a and f'href="{url}"' in a.group(0) and 'rel="noreferrer"' in a.group(0), name
        assert "target=" not in a.group(0) and "token" not in a.group(0)
        # the three notes about the token are there, hidden: the script shows the one that is true in this browser
        assert len(re.findall(r"<p[^>]*data-token-(?:note|moved|held)[^>]* hidden>", b)) == 3, name
        assert "AccessTokenSecret" in b and "in your AWS account" in b
    assert "Your endpoint</" in _main(login(make(_accounts(None, [_ep()]), chat_page=True)).get("/platform/chat").text)


def test_the_page_is_a_door_and_nothing_more() -> None:
    c = login(make(chat_page=True))
    r = c.get("/platform/chat")
    html = r.text
    main = _main(html)
    assert r.status_code == 200 and 'id="chat-endpoints"' in main
    assert "Your chat runs on your own server. What it sends to our GPUs is encrypted there; we never see your words." in html
    # what happens to the token, in plain words, once; where it is for another browser; the stricter choice
    assert main.count(pages.HANDOFF_FACT) == 1 and "Our servers never receive the access token" in pages.HANDOFF_FACT
    assert "AccessTokenSecretArn" in main and "Stricter" in main
    for limit in ("No user accounts.", "One server only.", "Plain HTTP without a certificate.",
                  "not had an independent security review"):
        assert html.count(limit) == 1, limit
    for word in ("end-to-end", "zero knowledge", "zero-knowledge", "homomorphic", "provably", "audited"):
        assert word not in html.lower(), word
    # the fallback: a typed address. It cannot be submitted: no name, no form (the page's only form is sign-out)
    field = re.search(r"<input[^>]*id=\"chat-address\"[^>]*>", main)
    assert field and "name=" not in field.group(0) and "form=" not in field.group(0)
    assert "<form" not in main and "<input" not in main.replace(field.group(0), "")
    assert "<iframe" not in html and "<frame" not in html and "<embed" not in html
    forms = re.findall(r"<form[^>]*>(.*?)</form>", html, flags=re.S)
    assert len(forms) == 1 and "logout" in html and "chat-address" not in forms[0]
    go = re.search(r"<a[^>]*id=\"chat-go\"[^>]*>", main)
    assert go and 'rel="noreferrer"' in go.group(0) and "target=" not in go.group(0) and "href=" not in go.group(0)
    # the platform's own policy: scripts and connections to itself only, no foreign frame, no referrer
    csp = r.headers["content-security-policy"]
    assert "connect-src 'self'" in csp and "default-src 'self'" in csp and "script-src 'self'" in csp
    assert "frame-src" not in csp and "form-action 'self'" in csp
    assert r.headers["referrer-policy"] == "no-referrer" and SECURITY_HEADERS["Referrer-Policy"] == "no-referrer"
    assert '<script src="/platform/assets/endpoint-token.js" defer></script>' in html
    assert '<script src="/platform/assets/chat-link.js" defer></script>' in html
    # a viewer may open the chat too; a signed-out browser is sent to sign-in
    assert 'id="chat-endpoints"' in login(make(chat_page=True), "demo-viewer").get("/platform/chat").text
    assert make(chat_page=True).get("/platform/chat", follow_redirects=False).status_code == 303
    # the server takes neither an address nor a token: a query or a posted value changes nothing and is not echoed
    secret = "T" * 43
    echo = c.get("/platform/chat", params={"address": ADDRESS, "token": secret}).text
    assert ADDRESS not in echo and "bank.example" not in echo and secret not in echo
    assert c.post("/platform/chat", data={"address": ADDRESS, "token": secret}).status_code == 405


def test_an_accounts_service_without_the_list_still_gives_the_typed_address() -> None:
    class Old(FixtureAccounts):
        endpoints = None  # type: ignore[assignment]  # an accounts API from before endpoints registered

    html = _main(login(make(Old(), chat_page=True)).get("/platform/chat").text)
    assert 'id="chat-none"' in html and 'id="chat-address"' in html


def test_the_chat_section_can_be_switched_off() -> None:
    """PGW_PLATFORM_CHAT_PAGE=0: nothing of it shows: no navigation entry, no page, no line on the quickstart."""
    from pgw.platform import PlatformSettings

    assert PlatformSettings().chat_page is True
    c = login(make(chat_page=False))
    assert c.get("/platform/chat").status_code == 404
    for path in ("/platform/", "/platform/quickstart", "/platform/keys"):
        html = c.get(path).text
        assert "/platform/chat" not in html and 'title="Chat"' not in html and "qs-chat" not in html, path
        assert "qs-token" not in html and "endpoint-token.js" not in html, path


def test_navigation_and_quickstart_mention_the_chat() -> None:
    c = login(make(chat_page=True))
    home = c.get("/platform/").text
    assert re.search(r'<a class="nav-link" href="/platform/chat"[^>]*title="Chat"', home)
    assert 'aria-current="page" title="Chat"' in c.get("/platform/chat").text
    qs = c.get("/platform/quickstart").text
    note = qs[qs.index('id="qs-chat"'):]
    assert "encrypted inference" in note[:300] and 'href="/platform/chat"' in note[:300]


def test_a_link_from_the_customers_chat_arrives_signed_in_with_the_cookie_still_strict() -> None:
    """The chat on the customer's server links to the platform. Browsers keep a SameSite=Strict cookie back on
    such a cross-site navigation, so the platform answers a page view from another site with a page of its own
    origin that opens the same path again (same-site then, with the cookie)."""
    c = login(make(chat_page=True))
    assert "samesite=strict" in login(make()).post("/platform/login", data={"token": "demo"},
                                                   follow_redirects=False).headers["set-cookie"].lower()
    cross = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
    anon = make(chat_page=True)
    r = anon.get("/platform/keys", headers=cross, follow_redirects=False)  # what the browser sends: no cookie
    assert r.status_code == 200 and '<meta http-equiv="refresh" content="0;url=/platform/keys">' in r.text
    assert r.headers["cache-control"] == "no-store" and "<script" not in r.text and "<form" not in r.text
    assert "content-security-policy" in r.headers and r.headers["referrer-policy"] == "no-referrer"
    # the second request is same-origin: signed in -> the page; not signed in -> sign-in. Never a loop
    same = {**cross, "Sec-Fetch-Site": "same-origin"}
    assert c.get("/platform/keys", headers=same, follow_redirects=False).status_code == 200
    assert anon.get("/platform/keys", headers=same, follow_redirects=False).status_code == 303
    # only page views: nothing embedded, no form post, no query echoed, no path that is not a plain one
    for h in ({**cross, "Sec-Fetch-Dest": "iframe"}, {**cross, "Sec-Fetch-Mode": "no-cors"}, {}):
        assert anon.get("/platform/keys", headers=h, follow_redirects=False).status_code == 303, h
    assert anon.post("/platform/keys", headers=cross, data={"name": "x"}, follow_redirects=False).status_code in (303, 403)
    r = anon.get("/platform/requests", params={"q": '"><b>'}, headers=cross, follow_redirects=False)
    assert r.status_code == 200 and "<b>" not in r.text and "q=" not in r.text


LAUNCH = {"customer_template_url": "https://pgw-templates.s3.us-east-2.amazonaws.com/pgw-customer.yaml",
          "service_zone_id": "use2-az2", "package_version": "0.1.0"}


def _launching(**settings: Any) -> FixtureAccounts:
    acc = FixtureAccounts()
    acc._org = dataclasses.replace(acc._org, region="us-east-2")
    return acc


def test_the_launch_step_offers_a_token_made_in_the_browser_and_the_link_never_carries_one() -> None:
    from urllib.parse import parse_qs

    c = login(make(_launching(), chat_page=True, public_url="https://console.pgw.example/platform/", **LAUNCH))
    html = c.get("/platform/quickstart?path=need").text
    box = html[html.index('<div class="qs-token" id="qs-token"'):html.index('<div class="qs-actions">')]
    # rendered empty and hidden: the server has no token to put there, and a browser without scripts sees nothing
    assert 'data-stack="pgw-ep-endpoint" hidden>' in box and '<code class="secret-value mono" id="qs-token-value"></code>' in box
    assert "<input" not in box and "<form" not in box and "name=" not in box
    assert "AccessToken field of the AWS form" in box and "it is never sent to us" in box
    assert "AWS stores it as a secret in your account" in box and "the stack makes one" in box
    assert html.index("empty field for your API key") < html.index('id="qs-token"') < html.index('id="qs-launch"')
    link = re.search(r'id="qs-launch" href="([^"]+)"', html)
    assert link
    q = parse_qs(link.group(1).replace("&amp;", "&").split("quickcreate?", 1)[1])
    # AWS ignores hidden (NoEcho) fields in such a link, and a token in a link would sit in the browser's history
    assert "param_AccessToken" not in q and "param_ApiKey" not in q
    assert q["param_PlatformUrl"] == ["https://console.pgw.example/platform"]  # where the chat's navigation leads
    # without the platform's address the link names none; a wrong one is refused at start
    plain = login(make(_launching(), chat_page=True, **LAUNCH)).get("/platform/quickstart?path=need").text
    assert "param_PlatformUrl" not in plain and 'id="qs-token"' in plain
    from pgw.core.errors import ConfigError
    from pgw.platform import PlatformSettings

    for wrong in ("http://console.pgw.example/platform", "https://console.pgw.example/p?x=1", "https://u@h/p"):
        with pytest.raises(ConfigError):
            PlatformSettings(public_url=wrong).quickstart_config()


def _code(path: Path) -> str:
    src = path.read_text(encoding="utf-8")
    return "\n".join("" if line.strip().startswith("//") else line for line in src.splitlines())


def test_the_scripts_cannot_send_anything_anywhere() -> None:
    for path in (JS, TOKEN_JS):
        code = _code(path)
        for api in ("fetch", "XMLHttpRequest", "sendBeacon", "WebSocket", "EventSource", "postMessage", "import(",
                    "document.cookie", ".submit(", "location.href", "location.assign", "location.replace",
                    "window.open", "createElement", ".src", "history.", "innerHTML", "sessionStorage", "window.name"):
            assert api not in code, (path.name, api)
        assert code.count("localStorage.setItem") == 1, path.name
        # it is served by the platform, with the right type
        r = login(make(chat_page=True)).get(f"/platform/assets/{path.name}")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
    src = JS.read_text(encoding="utf-8")
    assert "iframe" in src and "noreferrer" in src  # the reasons are written down where the next editor reads them
    code = _code(TOKEN_JS)
    assert ".value" not in code  # it fills no form field
    # 256 random bits from the browser's generator; the token leaves this script in two ways only: as text shown to
    # the user at launch, and as the fragment of the chat's address (which browsers do not send)
    assert "new Uint8Array(32)" in code and "crypto.getRandomValues(bytes)" in code and "Math.random" not in code
    assert re.findall(r"\.token\b[^;\n]*", code) == [
        ".token === \"string\" && TOKEN.test(x.token) &&", ".token", ".token)"]
    assert 'value.textContent = entry.token;' in code
    assert 'link.setAttribute("href", address + "#token=" + got.entry.token);' in code
    assert "u.origin === window.location.origin" in code  # never handed to the platform's own origin
    assert code.count("setAttribute(") == 3 and code.count('link.setAttribute("href", plain)') == 2


def test_the_chat_shows_the_same_navigation_as_the_platform() -> None:
    """The endpoint's chat draws the platform's navigation itself (nothing is loaded from the platform): the two
    lists must not drift apart."""
    ts = (PGW / "chat" / "src" / "lib" / "platformNav.ts").read_text(encoding="utf-8")
    groups = re.findall(r'group: "([^"]+)",\s*items: \[(.*?)\]', ts, re.S)
    got = [(g, re.findall(r'\{ key: "([^"]+)", label: "([^"]+)", path: "([^"]+)" \}', items)) for g, items in groups]
    assert got == [(g, [(n.key, n.label, n.path) for n in items]) for g, items in ui.NAV_GROUPS]


# ---- in a real browser ------------------------------------------------------------------------------------------
class _Models:
    def list(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "qwen2.5-7b-instruct", "object": "model"}]}


class _Client:
    models = _Models()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _Live:
    """The platform on a real port, and (once the test has "launched" one) a real endpoint chat on another."""

    def __init__(self) -> None:
        import uvicorn
        from fastapi import FastAPI

        from pgw.platform import PlatformSettings, mount_platform

        self.accounts = _launching()
        self.accounts.sample_endpoints = []
        app = FastAPI()
        mount_platform(app, self.accounts, PlatformSettings(chat_page=True, **LAUNCH))
        port = _free_port()
        self.platform = f"http://127.0.0.1:{port}"
        self._web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=self._web.run, daemon=True).start()
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
                break
            except OSError:
                time.sleep(0.05)
        self.log = io.StringIO()
        self._srv: Any = None
        self.endpoint = ""

    def launch(self, token: str) -> str:
        """What the customer's stack does with the token typed into its form: an endpoint that takes it, with the
        built chat, told where the platform is. Its address is on ``localhost`` (another site than the platform)."""
        from pgw.chat.documents import MemoryDocuments
        from pgw.chat.server import ChatApp
        from pgw.chat.store import MemoryStore
        from pgw.chat.testing import FakeBackend
        from pgw.sdk.serve import CHAT_MOUNT, GatewayServer
        from pgw.sdk.serve_guard import ServeGuard

        model = "qwen2.5-7b-instruct"
        chat = ChatApp(FakeBackend(delay=0.001), MemoryStore(), documents=MemoryDocuments(), token=token, auth="cookie",
                       mount=CHAT_MOUNT, deployment="endpoint", default_model=model,
                       platform_url=self.platform + "/platform")
        self._srv = GatewayServer(("127.0.0.1", 0), _Client(), model=model, chat=chat,
                                  guard=ServeGuard(token, log_stream=self.log))
        threading.Thread(target=self._srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.endpoint = f"http://localhost:{self._srv.server_address[1]}"
        return self.endpoint

    def close(self) -> None:
        self._web.should_exit = True
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()


@pytest.fixture
def live() -> Iterator[_Live]:
    pytest.importorskip("uvicorn")
    from pgw.chat.server import DEFAULT_STATIC_DIR

    if not (DEFAULT_STATIC_DIR / "index.html").is_file():
        pytest.skip("chat web app not built (scripts/build-chat.sh)")
    lv = _Live()
    try:
        yield lv
    finally:
        lv.close()


def _shot(page: Any, name: str) -> None:
    out = os.environ.get("PGW_CHAT_SHOTS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        page.wait_for_timeout(250)
        page.screenshot(path=str(Path(out) / f"{name}.png"))


def _sign_in(page: Any, platform: str) -> None:
    page.goto(platform + "/platform/login")
    page.fill("#token", "demo")
    page.click("button[type=submit]")
    page.wait_for_url(platform + "/platform/")


@pytest.mark.e2e
@pytest.mark.timeout(240)
def test_the_token_made_at_launch_opens_the_chat_and_never_reaches_the_platform(live: _Live) -> None:
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright (Python) is not installed")
    platform = live.platform
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"playwright cannot start: {exc}")
    try:
        try:
            browser = pw.chromium.launch()
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"chromium cannot start: {exc}")
        sent: list[str] = []  # everything any browser here sends to the platform: URL, headers and body
        elsewhere: list[str] = []  # requests to anything that is neither the platform nor the endpoint
        errors: list[str] = []

        def watch(ctx: Any) -> Any:
            def record(req: Any) -> None:
                if req.url.startswith(platform):
                    sent.append(" ".join([req.method, req.url, str(req.all_headers()), req.post_data or ""]))
                elif not (live.endpoint and req.url.replace("//127.0.0.1:", "//localhost:").startswith(live.endpoint)):
                    elsewhere.append(req.url)

            ctx.on("request", record)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text)
                    if m.type == "error" and "401" not in m.text and "403" not in m.text else None)
            return page

        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        page = watch(ctx)
        _sign_in(page, platform)

        # ---- no endpoint yet: the Chat page points to the launch ------------------------------------------------
        page.click("a.nav-link[title=Chat]")
        page.wait_for_selector("#chat-none")
        page.click("#chat-none a.btn")
        page.wait_for_url(platform + "/platform/quickstart?path=need")

        # ---- launch: the page makes the access token in this browser ---------------------------------------------
        assert page.is_hidden("#qs-token-made")
        page.click("#qs-token-make")
        page.wait_for_selector("#qs-token-made:visible")
        token = page.inner_text("#qs-token-value")
        assert re.fullmatch(r"[A-Za-z0-9_-]{43}", token)  # 256 bits, the alphabet the template takes
        kept = page.evaluate("JSON.parse(localStorage.getItem('pgw-endpoint-tokens'))")
        assert [(k["stack"], k["token"], "address" in k) for k in kept] == [("pgw-ep-endpoint", token, False)]
        launch = page.get_attribute("#qs-launch", "href")
        assert launch and token not in launch and "AccessToken" not in launch
        assert page.evaluate("document.cookie").count(token) == 0 and token not in page.url
        _shot(page, "handoff-1-launch-token")
        # coming back shows the same token again (the AWS form may still be open): not a new one
        page.reload()
        assert page.inner_text("#qs-token-make").strip() == "Show access token"
        page.click("#qs-token-make")
        assert page.inner_text("#qs-token-value") == token
        # a second browser makes a different one
        other = browser.new_context()
        p2 = watch(other)
        _sign_in(p2, platform)
        p2.goto(platform + "/platform/quickstart?path=need")
        p2.click("#qs-token-make")
        assert p2.inner_text("#qs-token-value") not in ("", token)
        other.close()

        # ---- the stack is complete: the endpoint runs with that token and has told the service where its chat is
        endpoint = live.launch(token)
        chat_url = endpoint + "/chat/"
        live.accounts.sample_endpoints = [_ep("pgw-ep-endpoint", chat_url)]
        page.click("a.nav-link[title=Chat]")
        page.wait_for_selector("li.chat-endpoint[data-state=ready]")
        assert page.is_visible("[data-token-held]") and page.is_hidden("[data-token-note]")
        assert page.get_attribute("a[data-chat-open]", "href") == chat_url
        _shot(page, "handoff-2-platform-chat")

        # ---- open: same tab, signed in, nothing of the token left in the address or the history -------------------
        pages_before = len(ctx.pages)
        page.click("a[data-chat-open]")
        page.wait_for_selector(".welcome-title")
        assert len(ctx.pages) == pages_before and page.url == chat_url  # this tab; the address bar: their server
        assert page.evaluate("location.hash") == "" and page.locator(".signin").count() == 0
        assert page.evaluate("JSON.stringify(Object.assign({}, localStorage, sessionStorage))").count(token) == 0
        assert page.evaluate("document.cookie") == "" and page.evaluate("document.referrer") == ""
        sess = {c["name"]: c for c in ctx.cookies(chat_url)}["pgw_chat_session"]
        assert sess["httpOnly"] is True and sess["sameSite"] == "Strict" and token not in sess["value"]
        # the platform's navigation around the chat, drawn by the endpoint: links to the platform, Chat current
        rail = page.locator("[data-testid=platform-rail]")
        assert rail.locator("a.platform-link").count() == sum(len(items) for _, items in ui.NAV_GROUPS)
        assert rail.locator("a.platform-link.is-active").get_attribute("href") == platform + "/platform/chat"
        assert endpoint.split("//")[1] in page.inner_text("[data-testid=platform-here]")
        assert page.evaluate("document.documentElement.classList.contains('platform')")
        assert page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(255, 255, 255)"
        assert page.evaluate("[...document.querySelectorAll('script[src],link[href],img[src]')]"
                             ".every(n => new URL(n.src || n.href).origin === location.origin)")
        _shot(page, "handoff-3-chat-with-platform-navigation")
        # a reload stays signed in (the cookie), and the history entry holds no token: back and forward
        page.reload()
        page.wait_for_selector(".welcome-title")
        page.go_back()
        page.wait_for_selector("li.chat-endpoint")
        assert page.url == platform + "/platform/chat"
        assert page.get_attribute("a[data-chat-open]", "href") == chat_url  # the link forgot the token again
        page.go_forward()
        page.wait_for_selector(".welcome-title")
        assert page.url == chat_url
        # the token is now bound to that address in the platform's storage for this browser
        rail_link = page.locator("[data-testid=platform-rail] a.platform-link[title=Chat]")
        rail_link.click()
        page.wait_for_selector("li.chat-endpoint")
        kept = page.evaluate("JSON.parse(localStorage.getItem('pgw-endpoint-tokens'))")
        assert [(k["stack"], k["token"], k.get("address")) for k in kept] == [("pgw-ep-endpoint", token, chat_url)]

        # ---- an endpoint of the same name at another address does not get the token ------------------------------
        moved = chat_url.replace("localhost", "127.0.0.1")
        live.accounts.sample_endpoints = [_ep("pgw-ep-endpoint", moved)]
        page.reload()
        page.wait_for_selector("[data-token-moved]:visible")
        assert page.is_hidden("[data-token-held]")
        page.click("a[data-chat-open]")
        page.wait_for_selector(".signin")
        assert page.url == moved and page.locator("[data-testid=handoff-failed]").count() == 0
        assert page.locator("[data-testid=platform-rail]").count() == 1  # the sign-in has the platform's frame too
        live.accounts.sample_endpoints = [_ep("pgw-ep-endpoint", chat_url)]

        # ---- another browser: no token here. One line says where it is; the chat's own sign-in takes it ----------
        fresh = browser.new_context(viewport={"width": 1440, "height": 900})
        p3 = watch(fresh)
        _sign_in(p3, platform)
        p3.goto(platform + "/platform/chat")
        p3.wait_for_selector("[data-token-note]:visible")
        note = p3.inner_text("[data-token-note]")
        assert "This browser has no access token for this endpoint." in note and "AccessTokenSecret" in note
        assert p3.is_hidden("[data-token-held]")
        _shot(p3, "handoff-4-no-token-in-this-browser")
        p3.click("a[data-chat-open]")
        p3.wait_for_selector(".signin")
        assert p3.url == chat_url
        p3.fill("input[type=password]", token)  # read from the stack's secret in their AWS account
        p3.keyboard.press("Enter")
        p3.wait_for_selector(".welcome-title")
        fresh.close()

        # ---- a token this browser holds that the endpoint does not take (rotated in AWS): said, then sign-in -----
        stale = browser.new_context()
        p4 = watch(stale)
        _sign_in(p4, platform)
        wrong = "W" * 43
        p4.evaluate("t => localStorage.setItem('pgw-endpoint-tokens', JSON.stringify([{stack: 'pgw-ep-endpoint', "
                    "token: t, made: 1}]))", wrong)
        p4.goto(platform + "/platform/chat")
        p4.wait_for_selector("[data-token-held]:visible")
        p4.click("a[data-chat-open]")
        p4.wait_for_selector("[data-testid=handoff-failed]")
        assert p4.url == chat_url and p4.locator(".signin").count() == 1
        assert p4.evaluate("JSON.stringify(Object.assign({}, localStorage, sessionStorage))").count(wrong) == 0
        # "Forget it" on the platform removes it from this browser
        p4.goto(platform + "/platform/chat")
        p4.click("[data-token-forget]")
        assert p4.evaluate("localStorage.getItem('pgw-endpoint-tokens')") is None
        assert p4.is_visible("[data-token-note]")
        stale.close()

        # ---- the typed address still works, in this tab, and stays in the browser ----------------------------------
        page.goto(platform + "/platform/chat")
        page.click("#chat-other summary")
        for bad, why in (("javascript:alert(1)", "https"), (platform + "/platform/", "this console")):
            page.fill("#chat-address", bad)
            page.dispatch_event("#chat-address", "change")
            assert why in page.inner_text("#chat-address-error")
            assert page.get_attribute("#chat-go", "href") is None
        page.fill("#chat-address", endpoint + "/v1")
        assert page.get_attribute("#chat-go", "href") == chat_url
        assert page.evaluate("localStorage.getItem('pgw-chat-address')") in (None, chat_url)
        for path in ("/platform/", "/platform/quickstart?path=need", "/platform/keys", "/platform/chat"):
            page.goto(platform + path)

        # ---- what the platform received from all four browsers: never a token, never a typed address -------------
        assert len(sent) > 30, "the recorder saw the platform's requests"
        host = endpoint.split("//")[1]
        for s in sent:
            assert token not in s and wrong not in s and "token=" not in s.split(" ", 2)[1], s
            assert "chat-address" not in s and host + "/v1" not in s, s
        assert not elsewhere, elsewhere  # no third party on either page
        # the endpoint's own access log does not hold it either (a fragment is not sent to any server)
        assert token not in live.log.getvalue() and "token=" not in live.log.getvalue()
        assert not errors, errors
        browser.close()
    finally:
        pw.stop()
