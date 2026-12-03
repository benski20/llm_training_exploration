"""The platform's Chat section: locked until the quickstart is done, then a door to the customer's own chat.

The platform is the provider's. The chat must therefore not be one of its pages, and the address of the customer's
chat must never reach it: these tests check the lock rule, that the page has no form field that could carry the
address, that its script cannot talk to a server, and (in a real browser) that typing an address and opening the
chat makes no request to the platform that names it."""

from __future__ import annotations

import dataclasses
import re
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from pgw.platform import pages
from pgw.platform.app import SECURITY_HEADERS, STATIC_DIR
from pgw.platform.client import SdkKey
from pgw.platform.fixtures import FixtureAccounts
from tests.platform.test_routes import login, make

JS = STATIC_DIR / "chat-link.js"
ADDRESS = "https://chat.internal.bank.example/chat/"


def _key(**kw: Any) -> SdkKey:
    base = SdkKey("key_a", "one", "pgw_live_…AAAA", "live", None, 1000.0, None, None, "a@x.example")
    return dataclasses.replace(base, **kw)


def _accounts(keys: list[SdkKey]) -> FixtureAccounts:
    acc = FixtureAccounts()
    acc._keys = {k.id: k for k in keys}
    return acc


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
def test_locked_page_says_what_is_missing(keys: list[SdkKey], done: int) -> None:
    html = login(make(_accounts(keys), chat_page=True)).get("/platform/chat").text
    assert 'id="chat-locked"' in html and "Chat opens when your quickstart is done" in html
    assert html.count('<li class="chat-step is-done">') == done and html.count('<li class="chat-step') == 2
    assert 'href="/platform/quickstart"' in html and pages.CHAT_TRUST in html
    # nothing of the unlocked page: no address field, no script for it
    assert "chat-address" not in html and "chat-link.js" not in html and 'id="chat-go"' not in html


def test_unlocked_page_is_a_door_and_nothing_more() -> None:
    c = login(make(chat_page=True))
    r = c.get("/platform/chat")
    html = r.text
    assert r.status_code == 200 and 'id="chat-open"' in html and 'id="chat-locked"' not in html
    assert "Your chat runs on your own server. What it sends to our GPUs is encrypted there; we never see your words." in html
    assert "ChatUrl" in html and "not sent to us" in html
    # the limits a client must know are on the page, once, and the review status is within reach
    for limit in ("No user accounts.", "One server only.", "Plain HTTP without a certificate.",
                  "not had an independent security review"):
        assert html.count(limit) == 1, limit
    main = html[html.index('<main id="main"'):html.index("</main>")]
    # the address field cannot be submitted: it has no name and no form around it (the page's only form is sign-out)
    field = re.search(r"<input[^>]*id=\"chat-address\"[^>]*>", main)
    assert field and "name=" not in field.group(0) and "form=" not in field.group(0)
    assert "<form" not in main and "<iframe" not in html and "<frame" not in html and "<embed" not in html
    forms = re.findall(r"<form[^>]*>(.*?)</form>", html, flags=re.S)
    assert len(forms) == 1 and "logout" in html and "chat-address" not in forms[0]
    # the link opens a new tab that cannot reach back and carries no Referer
    go = re.search(r"<a[^>]*id=\"chat-go\"[^>]*>", main)
    assert go and 'target="_blank"' in go.group(0) and 'rel="noopener noreferrer"' in go.group(0)
    assert "href=" not in go.group(0)  # the page is rendered without any address
    # the platform's own policy: scripts and connections to itself only, no foreign frame, no referrer
    csp = r.headers["content-security-policy"]
    assert "connect-src 'self'" in csp and "default-src 'self'" in csp and "frame-src" not in csp
    assert r.headers["referrer-policy"] == "no-referrer" and SECURITY_HEADERS["Referrer-Policy"] == "no-referrer"
    assert '<script src="/platform/assets/chat-link.js" defer></script>' in html
    # a viewer may open the chat too; a signed-out browser is sent to sign-in
    assert 'id="chat-open"' in login(make(chat_page=True), "demo-viewer").get("/platform/chat").text
    assert make(chat_page=True).get("/platform/chat", follow_redirects=False).status_code == 303
    # the server takes no address: a query or a posted value changes nothing and is not echoed
    echo = c.get("/platform/chat", params={"address": ADDRESS}).text
    assert ADDRESS not in echo and "bank.example" not in echo
    assert c.post("/platform/chat", data={"address": ADDRESS}).status_code == 405


def test_the_chat_section_can_be_switched_off() -> None:
    """PGW_PLATFORM_CHAT_PAGE=0: nothing of it shows: no navigation entry, no page, no line on the quickstart."""
    from pgw.platform import PlatformSettings

    assert PlatformSettings().chat_page is True
    c = login(make(chat_page=False))
    assert c.get("/platform/chat").status_code == 404
    for path in ("/platform/", "/platform/quickstart", "/platform/keys"):
        html = c.get(path).text
        assert "/platform/chat" not in html and 'title="Chat"' not in html and "qs-chat" not in html, path


def test_navigation_and_quickstart_mention_the_chat() -> None:
    c = login(make(chat_page=True))
    home = c.get("/platform/").text
    assert re.search(r'<a class="nav-link" href="/platform/chat"[^>]*title="Chat"', home)
    assert 'aria-current="page" title="Chat"' in c.get("/platform/chat").text
    qs = c.get("/platform/quickstart").text
    note = qs[qs.index('id="qs-chat"'):]
    assert "encrypted inference" in note[:300] and 'href="/platform/chat"' in note[:300]


def test_the_script_cannot_send_anything_anywhere() -> None:
    src = JS.read_text(encoding="utf-8")
    code = "\n".join(line.split("//")[0] if line.strip().startswith("//") else line for line in src.splitlines())
    for api in ("fetch", "XMLHttpRequest", "sendBeacon", "WebSocket", "EventSource", "postMessage", "import(",
                "document.cookie", ".submit(", "location.href", "location.assign", "location.replace",
                "window.open", "createElement", ".src", "history.", "innerHTML"):
        assert api not in code, api
    assert code.count("localStorage.setItem") == 1 and "sessionStorage" not in code
    assert "iframe" in src and "noopener" in src  # the reasons are written down where the next editor reads them
    # it is served by the platform, with the right type
    r = login(make(chat_page=True)).get("/platform/assets/chat-link.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")


# ---- in a real browser ------------------------------------------------------------------------------------------
class _Seen(BaseHTTPRequestHandler):
    """Stands in for the customer's chat: records that it was opened and with which headers."""

    hits: list[dict[str, str]] = []  # noqa: RUF012

    def do_GET(self) -> None:
        type(self).hits.append({"path": self.path, **{k.lower(): v for k, v in self.headers.items()}})
        body = b"<!doctype html><title>customer chat</title><h1>customer chat</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def live(tmp_path: Path) -> Iterator[tuple[str, str]]:
    """The platform on a real port and a stand-in for the customer's chat on another."""
    uvicorn = pytest.importorskip("uvicorn")
    from fastapi import FastAPI

    from pgw.platform import PlatformSettings, mount_platform

    app = FastAPI()
    mount_platform(app, FixtureAccounts(), PlatformSettings(chat_page=True))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            break
        except OSError:
            time.sleep(0.05)
    _Seen.hits = []
    chat = ThreadingHTTPServer(("127.0.0.1", 0), _Seen)
    threading.Thread(target=chat.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}", f"http://localhost:{chat.server_address[1]}"
    finally:
        server.should_exit = True
        chat.shutdown()
        chat.server_close()


@pytest.mark.e2e
@pytest.mark.timeout(120)
def test_the_address_never_reaches_the_platform_in_a_browser(live: tuple[str, str]) -> None:
    sync_api = pytest.importorskip("playwright.sync_api", reason="playwright (Python) is not installed")
    platform, chat = live
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"playwright cannot start: {exc}")
    try:
        try:
            browser = pw.chromium.launch()
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"chromium cannot start: {exc}")
        ctx = browser.new_context()
        page = ctx.new_page()
        sent: list[str] = []  # everything this browser sends to the platform: URL, headers and body

        def record(req: Any) -> None:
            if req.url.startswith(platform):
                sent.append(" ".join([req.method, req.url, str(req.headers), req.post_data or ""]))

        ctx.on("request", record)
        errors: list[str] = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(platform + "/platform/login")
        page.fill("#token", "demo")
        page.click("button[type=submit]")
        page.wait_for_url(platform + "/platform/")
        page.click("a.nav-link[title=Chat]")
        page.wait_for_selector("#chat-open")
        assert page.get_attribute("#chat-go", "aria-disabled") == "true" and page.get_attribute("#chat-go", "href") is None
        # what the user may type: refused values first
        for bad, why in (("javascript:alert(1)", "https"), ("ftp://x.example/", "https"),
                         (platform + "/platform/", "this console")):
            page.fill("#chat-address", bad)
            page.dispatch_event("#chat-address", "change")
            assert why in page.inner_text("#chat-address-error")
            assert page.get_attribute("#chat-go", "href") is None
        # a pasted EndpointUrl (…/v1) becomes the chat's address; Enter opens it in a new tab
        page.fill("#chat-address", chat + "/v1")
        assert page.get_attribute("#chat-go", "href") == chat + "/chat/"
        with ctx.expect_page() as opened:
            page.press("#chat-address", "Enter")
        tab = opened.value
        tab.wait_for_selector("h1:text('customer chat')")
        assert tab.url == chat + "/chat/"
        assert tab.evaluate("window.opener") is None  # noopener: the chat's tab has no handle on the platform
        hit = _Seen.hits[0]
        assert hit["path"] == "/chat/" and "referer" not in hit and "cookie" not in hit
        # remembered in this browser, and only there
        assert page.evaluate("localStorage.getItem('pgw-chat-address')") == chat + "/chat/"
        page.reload()
        page.wait_for_selector("#chat-open")
        assert page.input_value("#chat-address") == chat + "/chat/"
        assert page.is_visible("#chat-remembered")
        # move around the platform with the address stored: it still goes nowhere
        for path in ("/platform/", "/platform/quickstart", "/platform/chat"):
            page.goto(platform + path)
        page.click("#chat-forget")
        assert page.evaluate("localStorage.getItem('pgw-chat-address')") is None
        assert page.input_value("#chat-address") == ""
        host = chat.split("//")[1]
        assert sent, "the recorder saw the platform's requests"
        for s in sent:
            assert host not in s and "chat-address" not in s and "v1" not in s.split(" ", 2)[1], s
        assert not errors, errors
        browser.close()
    finally:
        pw.stop()
