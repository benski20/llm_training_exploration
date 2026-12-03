"""The whole flow in a real browser on the small test model: the platform's Chat section opens the
customer's own chat (served by ``pgw sdk serve``'s server next to the API, the client library behind it talking to
a real provider process), sign-in with the access token, a PDF and a DOCX attached, a question about them, a
streamed answer, regenerate, stop.

Along the way: the platform never receives the chat's address, the provider's process never sees the documents'
text (its log and the chat server's log are searched for a marker), and no page reports a CSP violation or a
console error. Screenshots go to ``PGW_CHAT_SHOTS`` when set (never into the repository)."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pgw.chat.server import DEFAULT_STATIC_DIR, ChatApp
from pgw.sdk.serve import CHAT_MOUNT, GatewayServer
from tests.chat.files import make_docx, make_pdf
from tests.sdk.conftest import MODEL, Provider, _restore_native_env, pki, provider, sdk_pack_dir  # noqa: F401

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(1500)]

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright (Python) is not installed")
pytest.importorskip("pypdf", reason="PDF reading needs pypdf")
pytest.importorskip("uvicorn")

TOKEN = "e2e-endpoint-access-token-0123456789abcdef"  # noqa: S105 - a test value
MARKER = "zep-9137"
GREEDY: dict[str, Any] = {"temperature": 0, "extra_body": {"ignore_eos": True}}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def stack(provider: Provider, tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:  # noqa: F811
    """The customer's endpoint (API + chat on one port, a real client library) and the provider's platform."""
    import uvicorn
    from fastapi import FastAPI

    from pgw import OpenAI
    from pgw.chat.backend import SDKBackend
    from pgw.chat.documents import DiskDocuments
    from pgw.chat.store import DiskStore
    from pgw.platform import PlatformSettings, mount_platform
    from pgw.platform.fixtures import FixtureAccounts
    from pgw.sdk import LocalPackProvisioner

    if not (DEFAULT_STATIC_DIR / "index.html").is_file():
        pytest.skip("chat web app not built (scripts/build-chat.sh)")
    root = tmp_path_factory.mktemp("endpoint-e2e")
    client = OpenAI(api_key=provider.new_key("endpoint-e2e"),
                    provisioner=LocalPackProvisioner({MODEL: provider.pack_dir}),
                    cache_dir=root / "cache", state_dir=root / "state", mask_scheme="plain", mask_workers=1,
                    mask_target_slots=1200, mask_low_water_slots=400, mask_segment_slots=128, timeout=300,
                    ready_timeout_s=600)
    state = root / "state" / "chat"
    app = ChatApp(SDKBackend(client, request_overrides=GREEDY, served_only=True), DiskStore(state / "conversations"),
                  documents=DiskDocuments(state / "documents"), token=TOKEN, auth="cookie", mount=CHAT_MOUNT,
                  deployment="endpoint", default_model=MODEL, max_tokens=12, history_dir=state / "conversations")
    srv = GatewayServer(("127.0.0.1", 0), client, model=MODEL, token=TOKEN, chat=app)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    client.warmup(MODEL)
    # the first masks are made after the model is ready, and the chat budgets a document by what is in stock (no
    # production rate is known yet): a document uploaded in that moment is rightly told to wait. The test is about
    # the flow with masks ready, so it starts when the stock holds a few hundred
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        stock = (client.status()["models"].get(MODEL) or {}).get("mask_stock") or {}
        if int(stock.get("stock_slots") or 0) >= 400:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the mask stock did not fill")

    web = FastAPI()
    mount_platform(web, FixtureAccounts(), PlatformSettings())
    port = _free_port()
    userver = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=userver.run, daemon=True).start()
    for _ in range(200):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
            break
        except OSError:
            time.sleep(0.05)
    try:
        # two different sites for the browser: the platform on 127.0.0.1, the customer's endpoint on localhost
        yield {"app": app, "client": client, "root": root, "platform": f"http://127.0.0.1:{port}",
               "endpoint": f"http://localhost:{srv.server_address[1]}", "provider": provider}
    finally:
        userver.should_exit = True
        srv.shutdown()
        srv.server_close()
        client.close()


def _shot(page: Any, name: str) -> None:
    out = os.environ.get("PGW_CHAT_SHOTS")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        page.wait_for_timeout(250)
        page.screenshot(path=str(Path(out) / f"{name}.png"))


def test_quickstart_done_to_a_stopped_answer(stack: dict[str, Any], tmp_path: Path,
                                             caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    platform, endpoint, app = stack["platform"], stack["endpoint"], stack["app"]
    # the test model reads 256 tokens and its tokenizer spends about one per character: small files, short names
    pdf, docx = tmp_path / "r.pdf", tmp_path / "n.docx"
    pdf.write_bytes(make_pdf([f"{MARKER} ratio 142"]))
    docx.write_bytes(make_docx(["limit 25"]))
    try:
        pw = sync_api.sync_playwright().start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"playwright cannot start: {exc}")
    try:
        try:
            browser = pw.chromium.launch()
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"chromium cannot start: {exc}")
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        to_platform: list[str] = []
        elsewhere: list[str] = []

        def record(req: Any) -> None:
            if req.url.startswith(platform):
                to_platform.append(" ".join([req.method, req.url, str(req.headers), req.post_data or ""]))
            elif not req.url.startswith(endpoint):
                elsewhere.append(req.url)

        ctx.on("request", record)
        errors: list[str] = []
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(f"platform: {e}"))

        # ---- the platform: quickstart complete -> Chat is unlocked ---------------------------------------------
        page.goto(platform + "/platform/login")
        page.fill("#token", "demo")
        page.click("button[type=submit]")
        page.wait_for_url(platform + "/platform/")
        page.click("a.nav-link[title=Chat]")
        page.wait_for_selector("#chat-endpoints")
        assert "What it sends to our GPUs is encrypted there; we never see your words." in page.inner_text("main")
        # this endpoint did not register with the service: its address is typed (it stays in the browser)
        page.click("#chat-other summary")
        page.fill("#chat-address", endpoint + "/v1")  # the EndpointUrl, as pasted from the stack's outputs
        _shot(page, "e2e-1-platform-chat")
        page.click("#chat-go")  # the same tab: the chat reads as the platform's Chat section, on their server
        chat = page
        chat.on("console", lambda m: errors.append(f"chat console: {m.text}")
                if m.type == "error" and "401" not in m.text else None)
        chat.on("pageerror", lambda e: errors.append(f"chat: {e}"))

        # ---- the customer's own chat: sign in with the access token -------------------------------------------
        chat.wait_for_selector(".signin")
        assert chat.url == endpoint + "/chat/" and chat.evaluate("window.opener") is None
        assert chat.locator("[data-testid=insecure-banner]").count() == 0  # localhost: nothing crosses a network
        chat.fill("input[type=password]", "wrong-token-wrong-token-wrong-token-xx")
        chat.keyboard.press("Enter")
        chat.wait_for_selector(".signin-error")
        chat.fill("input[type=password]", TOKEN)
        chat.keyboard.press("Enter")
        chat.wait_for_selector(".welcome-title")
        cookies = {c["name"]: c for c in ctx.cookies(endpoint + "/chat/")}
        sess = cookies["pgw_chat_session"]
        assert sess["httpOnly"] is True and sess["sameSite"] == "Strict" and sess["path"] == "/chat"
        assert chat.evaluate("document.cookie") == ""  # scripts cannot read the session
        assert chat.evaluate("JSON.stringify(Object.assign({}, localStorage, sessionStorage))").count(TOKEN) == 0
        chat.wait_for_selector(".indicator .indicator-label:text('Encrypted')")

        # ---- upload a PDF and a DOCX, ask about them, streamed answer -------------------------------------------
        chat.set_input_files("[data-testid=file-input]", [str(pdf), str(docx)])
        chat.wait_for_selector(".file-chip.is-ready >> nth=1", timeout=120_000)
        chips = chat.locator(".file-chip.is-ready").all_inner_texts()
        assert "r.pdf" in chips[0] and "1 page" in chips[0] and "tokens" in chips[0]
        assert "n.docx" in chips[1] and "tokens" in chips[1]
        assert "about" not in chips[0]  # the model is loaded: its own tokenizer counted
        chat.fill("textarea", "ratio?")
        _shot(chat, "e2e-2-attached")
        seen: list[str] = []
        chat.keyboard.press("Enter")
        chat.wait_for_selector(".msg-assistant, .notice", timeout=120_000)
        deadline = time.monotonic() + 300
        while chat.locator(".msg-assistant .private-tag:not(.is-live)").count() == 0:  # watch the answer grow
            assert time.monotonic() < deadline, "no answer"
            live = chat.locator(".msg-assistant.is-live .prose")
            seen.extend(live.all_text_contents())  # (does not wait: the element goes away when the answer ends)
            chat.wait_for_timeout(20)
        # (the test model's weights are random: its "answer" is arbitrary characters, sometimes only white space)
        first = chat.locator(".msg-assistant .prose").first.text_content() or ""
        assert seen, "the answer was shown while it was being written"
        sent = chat.locator("[data-testid=sent-file]").all_inner_texts()
        assert len(sent) == 2 and "r.pdf" in sent[0]
        assert chat.locator(".msg-assistant .meta-item").first.inner_text()  # speed / time, discreetly
        _shot(chat, "e2e-3-answer")
        cid = chat.evaluate("new URLSearchParams(location.search).get('c')")
        conv = app.store.get(cid)
        assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
        user = conv["messages"][0]
        assert MARKER in user["context"] and "limit 25" in user["context"] and user["content"] == "ratio?"
        assert [a["mode"] for a in user["attachments"]] == ["whole", "whole"]
        assert conv["messages"][1]["verified"] is True and conv["messages"][1]["usage"]["completion_tokens"] == 12
        # the same question straight through the client library gives the same answer, bit for bit
        direct = stack["client"].chat.completions.create(
            model=MODEL, max_tokens=12, messages=[{"role": "user", "content": f"{user['context']}\n\nratio?"}],
            **GREEDY)
        assert direct.choices[0].message.content == conv["messages"][1]["content"]

        # ---- regenerate ------------------------------------------------------------------------------------------
        chat.click("[aria-label='Regenerate answer']")
        chat.wait_for_selector(".msg-assistant.is-live")
        chat.wait_for_selector(".msg-assistant .private-tag:not(.is-live)", timeout=300_000)
        conv = app.store.get(cid)
        assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
        assert (chat.locator(".msg-assistant .prose").first.text_content() or "") == first  # greedy: the same again
        assert conv["messages"][1]["content"] == direct.choices[0].message.content

        # ---- stop: a long answer, ended with Esc ----------------------------------------------------------------
        app.max_tokens = 400
        chat.click("[aria-label='Regenerate answer']")
        chat.wait_for_selector(".msg-assistant.is-live .prose", state="attached", timeout=300_000)
        chat.wait_for_selector("[aria-label='Stop generating']")
        _shot(chat, "e2e-4-streaming")
        chat.keyboard.press("Escape")
        chat.wait_for_selector(".msg-assistant:not(.is-live) .meta-item:text('Stopped')", timeout=120_000)
        stopped = app.store.get(cid)["messages"][-1]
        assert stopped["status"] == "stopped" and stopped["content"] and stopped["finish_reason"] is None
        assert app.active() == []
        _shot(chat, "e2e-5-stopped")

        # ---- nothing went where it must not --------------------------------------------------------------------
        host = endpoint.split("//")[1]
        assert to_platform and all(host not in s and MARKER not in s and TOKEN not in s for s in to_platform)
        assert elsewhere == [], elsewhere  # the chat loads nothing from anywhere but its own server
        assert not errors, errors
        browser.close()
    finally:
        pw.stop()
    assert MARKER not in caplog.text and TOKEN not in caplog.text
    log = Path(stack["provider"].log_path).read_text(errors="replace") if hasattr(stack["provider"], "log_path") else ""
    assert MARKER not in log
    # the documents are private files on the endpoint; the uploads themselves were not kept
    files = list((stack["root"] / "state" / "chat" / "documents").iterdir())
    assert len(files) == 2 and all(f.stat().st_mode & 0o777 == 0o600 and f.suffix == ".json" for f in files)
