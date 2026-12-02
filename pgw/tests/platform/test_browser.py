"""Every platform page in a real browser (headless Chromium, Playwright): light and dark, at laptop, small laptop
and phone sizes. No sideways scrolling, no console error, no failed or external request, a readable theme.

Screenshots go to ``PGW_PLATFORM_SCREENSHOTS`` when it is set (never into the repository).
"""

from __future__ import annotations

import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI

from pgw.platform import PlatformSettings, mount_platform, papers
from pgw.platform.fixtures import FixtureAccounts

pytestmark = [pytest.mark.e2e, pytest.mark.timeout(600)]

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright (Python) is not installed")

PAGES = [("overview", "/"), ("quickstart", "/quickstart"), ("quickstart-need", "/quickstart?path=need"),
         ("quickstart-details", "/quickstart?model=qwen2.5-7b-instruct"), ("keys", "/keys"), ("key-new", "/keys/new"),
         ("key-revoke", "/keys/key_prod01/revoke"), ("models", "/models"), ("usage", "/usage"),
         ("usage-by-key", "/usage?by=key&range=90d"), ("requests", "/requests"),
         ("requests-empty", "/requests?status=error&model=qwen2.5-0.5b-instruct&key=key_ci03"),
         ("settings", "/settings"), ("chat", "/chat"), ("resources", "/resources"),
         *((f"paper-{p.slug}", f"/resources/{p.slug}") for p in papers.PAPERS)]
VIEWPORTS = [(1440, 900), (1366, 768), (390, 844)]
THEMES = ["light", "dark"]


@pytest.fixture(scope="module")
def base() -> Iterator[str]:
    import uvicorn

    app = FastAPI()
    mount_platform(app, FixtureAccounts(), PlatformSettings())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    assert server.started
    try:
        yield f"http://127.0.0.1:{port}/platform"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser() -> Iterator[object]:
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as exc:  # pragma: no cover - no browser on this machine
            pytest.skip(f"Chromium is not available: {exc}")
        try:
            yield b
        finally:
            b.close()


def _luminance(rgb: str) -> float:
    r, g, b = (int(v) for v in rgb[rgb.index("(") + 1:rgb.index(")")].split(",")[:3])
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("width,height", VIEWPORTS)
def test_every_page_fits_and_is_quiet(browser: object, base: str, theme: str, width: int, height: int) -> None:
    shots = os.environ.get("PGW_PLATFORM_SCREENSHOTS")
    ctx = browser.new_context(viewport={"width": width, "height": height},  # type: ignore[attr-defined]
                              color_scheme="dark" if theme == "light" else "light")  # the device setting is ignored
    ctx.add_init_script("try { %s } catch (e) {}" % (
        "localStorage.setItem('pgw-theme', 'dark')" if theme == "dark" else "localStorage.removeItem('pgw-theme')"))
    page = ctx.new_page()
    problems: list[str] = []
    page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning")
            else None)
    page.on("pageerror", lambda exc: problems.append(f"pageerror: {exc}"))
    page.on("request", lambda r: problems.append(f"external request: {r.url}")
            if not r.url.startswith((base, "data:")) else None)
    page.on("response", lambda r: problems.append(f"HTTP {r.status} {r.url}") if r.status >= 400 else None)

    def check(label: str) -> None:
        over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        assert over <= 0, f"{label} scrolls sideways by {over}px at {width}x{height} ({theme})"
        assert page.evaluate("document.documentElement.getAttribute('data-theme')") == theme, label
        lum = _luminance(page.evaluate("getComputedStyle(document.body).backgroundColor"))
        assert (lum > 0.95) if theme == "light" else (lum < 0.15), (label, lum)
        assert page.locator("h1").count() == 1, label  # one title per page
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(shots) / f"{label}--{theme}-{width}.png"), full_page=True)

    # signed out: sign-in, sign-up, a paper (public)
    for label, path in (("login", "/login"), ("signup", "/signup#pgws-example"), ("paper-public", "/resources/security")):
        page.goto(base + path)
        check(label)
    page.goto(base + "/login")
    page.fill("#token", "demo")
    page.click("button[type=submit]")
    page.wait_for_url(base + "/")
    for label, path in PAGES:
        page.goto(base + path)
        check(label)
        if label == "quickstart-details":
            assert page.is_visible("#qs-model") and page.is_visible(".dgm-flow")
        if label == "resources":
            wide = page.is_visible(".dgm-flow .dgm-wide")
            assert wide == (width > 720) and page.is_visible(".dgm-flow .dgm-tall") == (not wide)
        if label.startswith("paper-"):
            assert page.is_visible("[data-print]") and page.is_visible(".paper-toc")
            box = page.locator(".paper-body p").first.bounding_box()
            assert box and box["width"] <= 640  # a readable measure
    # the key shown once, and the quickstart's own key
    page.goto(base + "/keys/new")
    page.fill("#key-name", f"Browser walk {theme} {width}")
    page.click("form.form button[type=submit]")
    page.wait_for_selector("#new-key", state="visible")
    page.wait_for_selector('[data-copy="#new-key"]', state="visible")
    check("key-created")
    page.goto(base + "/quickstart")
    page.click("#qs-have button[type=submit]")
    page.wait_for_selector("#qs-key", state="visible")
    check("quickstart-key")
    # keyboard: the first Tab reaches the skip link, and focus is visible
    page.goto(base + "/keys")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.className") == "skip-link"
    page.keyboard.press("Tab")
    outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle")
    assert outline == "solid", outline
    ctx.close()
    assert not problems, problems


def test_theme_choice_is_light_by_default_and_remembered(browser: object, base: str) -> None:
    ctx = browser.new_context(viewport={"width": 1366, "height": 768}, color_scheme="dark")  # type: ignore[attr-defined]
    page = ctx.new_page()
    page.goto(base + "/login")
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"  # not the device's dark
    page.fill("#token", "demo")
    page.click("button[type=submit]")
    page.goto(base + "/settings")
    assert page.is_checked("input[data-theme-choice][value=light]")
    page.click("button.theme-toggle")
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"
    page.goto(base + "/")
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"  # remembered
    page.goto(base + "/settings")
    page.check("input[data-theme-choice][value=system]", force=True)
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "dark"  # the device is dark
    page.check("input[data-theme-choice][value=light]", force=True)
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") == "light"
    assert page.evaluate("localStorage.getItem('pgw-theme')") is None
    ctx.close()


def test_reduced_motion_and_print(browser: object, base: str, tmp_path: Path) -> None:
    ctx = browser.new_context(viewport={"width": 1366, "height": 768}, reduced_motion="reduce")  # type: ignore[attr-defined]
    page = ctx.new_page()
    page.goto(base + "/resources/performance")
    dur = page.evaluate("getComputedStyle(document.querySelector('.btn')).transitionDuration")
    assert all(float(d.strip().rstrip("ms").rstrip("s") or 0) <= 0.01 for d in dur.split(",")) or "0.01ms" in dur or dur.startswith("1e-05"), dur
    # the printed document: no bar, the contents, ink on white, several A4 pages
    page.emulate_media(media="print")
    assert not page.is_visible(".paper-bar") and page.is_visible(".paper-toc") and page.is_visible(".paper-title")
    assert page.evaluate("getComputedStyle(document.body).backgroundImage") == "none"
    pdf = page.pdf(format="A4", display_header_footer=False, prefer_css_page_size=True)
    assert pdf[:5] == b"%PDF-" and pdf.count(b"/Type /Page") - pdf.count(b"/Type /Pages") >= 3
    out = os.environ.get("PGW_PLATFORM_SCREENSHOTS")
    if out:
        for p in papers.PAPERS:
            page.goto(base + f"/resources/{p.slug}")
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / f"paper-{p.slug}.pdf").write_bytes(page.pdf(format="A4", prefer_css_page_size=True))
    ctx.close()
