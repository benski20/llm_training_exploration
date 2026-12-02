"""A new client's onboarding through the developer platform, end to end on CPU, in a real browser.

One real provider process (tiny model, TLS, accounts, provisioning, the console at ``/platform``), then:

1. the operator onboards the client with one command (``pgw service admin-token create --org ORG --create-org``);
2. the client opens the platform link in headless Chromium (Playwright), is sent to the sign-in page, signs in with
   that token, follows "Create an API key", and copies the key from the one-time reveal;
   the quickstart shows two steps on one screen, everything else under a closed "Details", and creates a key on
   the page itself;
3. the quickstart shows this provider's install, key, line-check, one-time setup and first-call steps for a model
   it serves;
4. with that key and nothing else, ``pgw sdk doctor --online`` and ``pgw sdk netcheck`` (the quickstart's commands)
   reach the provider, and ``from pgw import OpenAI`` enrolls, provisions and answers a chat completion;
5. the request appears in the platform's request log, without content.

Throughout: no console error or failed asset on any page, no horizontal scrolling at phone width, and the key never
appears in a URL or in the provider's log. Screenshots go to ``PGW_ONBOARDING_SCREENSHOTS`` (default: the test's temp
directory; the path is printed).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import MODEL, ROOT, Provider, start_provider, stop_provider

pytestmark = [pytest.mark.slow, pytest.mark.e2e, pytest.mark.timeout(1800)]

ORG = "newco"
PROMPT = [{"role": "user", "content": "Say hello. Onboarding-marker-91c2."}]


def _playwright() -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover - optional dev tool
        pytest.skip("playwright is not installed")
    return sync_playwright


@pytest.fixture(scope="module")
def prov(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    p = start_provider(tmp_path_factory.mktemp("onboarding-provider"), sdk_pack_dir, pki, create_org=False)
    try:
        yield p
    finally:
        stop_provider(p)


def _pgw(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), e.get("PYTHONPATH", "")])
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "pgw.cli", *args], env=e, capture_output=True, text=True,  # noqa: S603
                          timeout=600, check=False)


def test_client_signs_up_with_one_link(prov: Provider, tmp_path_factory: pytest.TempPathFactory) -> None:
    """The operator sends one link (``pgw service signup-link create``); the client opens it, names the organisation,
    lands on the Keys page with the access token shown once, and creates an SDK key: at laptop and phone widths."""
    shots = Path(os.environ.get("PGW_ONBOARDING_SCREENSHOTS") or tmp_path_factory.mktemp("signup-shots"))
    shots.mkdir(parents=True, exist_ok=True)
    db = str(prov.root / "secrets" / "accounts.db")
    def one(width: int, height: int, org_name: str) -> None:
        r = _pgw("service", "signup-link", "create", "--web-url", prov.web_url, "--accounts-db", db)
        assert r.returncode == 0, r.stderr[-2000:]
        link = r.stdout.strip()
        assert re.fullmatch(re.escape(prov.web_url) + r"/platform/signup#pgws-[A-Za-z0-9_-]+", link), link
        code = link.split("#", 1)[1]
        errors: list[str] = []
        urls: list[str] = []
        with _playwright()() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(ignore_https_errors=True, viewport={"width": width, "height": height})
            page = ctx.new_page()
            page.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
            page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
            page.on("request", lambda req: urls.append(req.url))
            page.on("response", lambda resp: errors.append(f"HTTP {resp.status} {resp.url}") if resp.status >= 400
                    else None)

            def overflow() -> int:
                return int(page.evaluate(
                    "document.documentElement.scrollWidth - document.documentElement.clientWidth"))

            page.goto(link)
            assert page.url == f"{prov.web_url}/platform/signup", "the code is removed from the address bar"
            assert "Get started with PGW" in page.content() and overflow() <= 0
            assert page.input_value("#signup-code") == code
            page.screenshot(path=str(shots / f"10-signup-{width}.png"), full_page=True)
            page.fill("#org-name", org_name)
            with page.expect_navigation():
                page.click("button[type=submit]")
            page.wait_for_url(f"{prov.web_url}/platform/keys?welcome=1")
            html = page.content()
            assert org_name in html and "Save this access token now" in html and "Quickstart" in html
            token = page.inner_text("#access-token").strip()
            assert re.fullmatch(r"pgwa-[A-Za-z0-9_-]+", token)
            assert overflow() <= 0, (width, overflow())
            page.screenshot(path=str(shots / f"11-signup-keys-{width}.png"), full_page=True)

            page.click("text=Create an API key")
            page.wait_for_url(f"{prov.web_url}/platform/keys/new")
            page.fill("#key-name", "backend")
            with page.expect_navigation():
                page.click("button[type=submit].btn-primary")
            key = page.inner_text("#new-key").strip()
            assert re.fullmatch(r"pgw_live_\S+", key)
            assert overflow() <= 0, (width, overflow())
            page.goto(f"{prov.web_url}/platform/keys")
            assert token not in page.content() and key not in page.content()  # each shown once

            # the same link again: used up, with a clear message (a fresh browser, no session)
            ctx2 = browser.new_context(ignore_https_errors=True, viewport={"width": width, "height": height})
            p2 = ctx2.new_page()
            p2.goto(link)
            p2.fill("#org-name", "Replay Co")
            with p2.expect_navigation():
                p2.click("button[type=submit]")
            assert "already been used" in p2.content()
            browser.close()
        errors = [x for x in errors if "/platform/signup" not in x]  # the replay's 403 is expected
        assert not errors, errors
        assert not [u for u in urls if code in u or token in u or key in u]  # never sent in a URL
        log = prov.tail(1 << 30)
        assert code not in log and token not in log and key not in log

    for width, height, org_name in ((1366, 768, "Laptop Co"), (390, 844, "Phone Co")):
        one(width, height, org_name)


def test_client_onboards_through_the_platform(prov: Provider, sdk_pack_dir: Path,
                                              tmp_path_factory: pytest.TempPathFactory) -> None:
    from pgw.modelpack import ModelPack

    shots = Path(os.environ.get("PGW_ONBOARDING_SCREENSHOTS") or tmp_path_factory.mktemp("onboarding-shots"))
    shots.mkdir(parents=True, exist_ok=True)
    print(f"\nonboarding screenshots: {shots}")
    root = tmp_path_factory.mktemp("onboarding-client")

    # 1. the operator: one command creates the organisation and its platform sign-in token (written to a 0600 file)
    token_file = root / "console.token"
    r = _pgw("service", "admin-token", "create", "--name", "console", "--org", ORG, "--create-org",
             "--org-name", "NewCo Ltd", "--out", str(token_file), "--accounts-db",
             str(prov.root / "secrets" / "accounts.db"))
    assert r.returncode == 0, r.stderr[-2000:]
    assert "pgwa-" not in r.stdout + r.stderr  # the token goes to the file only
    token = token_file.read_text().strip()

    # 2.-3. the client, in a browser
    key = ""
    errors: list[str] = []
    urls: list[str] = []
    with _playwright()() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("request", lambda req: urls.append(req.url))
        page.on("response", lambda resp: errors.append(f"HTTP {resp.status} {resp.url}") if resp.status >= 400
                else None)

        def shot(name: str) -> None:
            page.wait_for_load_state("networkidle")
            page.screenshot(path=str(shots / f"{name}.png"), full_page=True)

        def submit(selector: str) -> None:
            with page.expect_navigation():
                page.click(selector)

        page.goto(f"{prov.web_url}/platform")  # the link a client is given
        assert page.url.endswith("/platform/login")
        assert "Sign in to PGW" in page.content() and "your PGW contact" in page.content()
        shot("01-login")
        page.fill("#token", "pgwa-wrong-token")
        submit("button[type=submit]")
        assert "That token was not recognised." in page.content()
        errors.clear()  # the 401 of the wrong token is expected
        page.fill("#token", token)
        submit("button[type=submit]")
        page.wait_for_url(f"{prov.web_url}/platform/")
        assert "NewCo Ltd" in page.content() and "Start with one command" in page.content()
        shot("02-overview-new-org")

        submit("text=Create an API key")
        page.wait_for_url(f"{prov.web_url}/platform/keys/new")
        assert MODEL in page.content()  # the served model is offered for scoping
        page.fill("#key-name", "backend")
        submit("button[type=submit].btn-primary")
        key = page.inner_text("#new-key").strip()
        assert re.fullmatch(r"pgw_live_\S+", key), "the one-time reveal shows the key"
        assert "will not be shown again" in page.content()
        shot("03-key-created")
        page.goto(f"{prov.web_url}/platform/keys")
        assert key not in page.content() and "backend" in page.content()  # shown once only

        page.goto(f"{prov.web_url}/platform/quickstart")
        html = page.content()
        # two steps on one screen: the one line, the region line, the smallest call; nothing else is open
        assert page.inner_text("#qs-command").strip() == "pip install pgw-sdk && pgw setup"
        assert page.inner_text("#qs-region").startswith("Run it on a server in ")
        assert f'model="{MODEL}"' in page.inner_text("#qs-first") and "from pgw import OpenAI" in page.inner_text(
            "#qs-first")
        assert page.is_visible("#qs-command") and page.is_visible("#qs-first")
        assert not page.is_visible("#qs-model") and not page.is_visible("#qs-install")  # under Details, closed
        box = page.locator("#qs-first").bounding_box()
        assert box is not None and box["y"] + box["height"] < 900, "both steps fit one screen"
        assert page.is_visible("#qs-details > summary") and page.locator("#qs-details[open]").count() == 0
        # everything else is there, one click away
        for s in ("pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu",
                  "export PGW_API_KEY=", "pgw sdk doctor --online", "pgw sdk netcheck",
                  f"pgw sdk prepare --model {MODEL}", "same data center as our GPU service",
                  "~/.local/state/pgw/api-key", "pgw logout"):
            assert s in html.replace("&quot;", '"'), s
        shot("04-quickstart")
        page.click("#qs-details > summary")
        assert page.is_visible("#qs-model") and page.is_visible("#qs-install")
        shot("04b-quickstart-details")
        # the other choice: no server yet (this service's region is not an AWS region: no button that does nothing)
        page.click("label[for=qs-tab-need]")
        assert page.is_visible("#qs-need") and not page.is_visible("#qs-have")
        assert page.locator("#qs-launch").count() == 0
        page.click("label[for=qs-tab-have]")
        # a key without leaving the page: created and shown here once, with a copy button
        submit("#qs-have button[type=submit]")
        key2 = page.inner_text("#qs-key").strip()
        assert re.fullmatch(r"pgw_live_\S+", key2) and key2 != key and page.is_visible('[data-copy="#qs-key"]')
        shot("04c-quickstart-key")
        page.goto(f"{prov.web_url}/platform/quickstart")
        assert key2 not in page.content()  # shown once

        # phone and common laptop widths: nothing scrolls sideways
        for w, h in ((1366, 768), (1440, 900), (390, 844)):
            page.set_viewport_size({"width": w, "height": h})
            for path in ("/platform/quickstart", "/platform/quickstart?path=need", "/platform/keys", "/platform/",
                         "/platform/models"):
                page.goto(prov.web_url + path)
                over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                assert over <= 0, (w, path, over)
            page.goto(prov.web_url + "/platform/quickstart")
            page.click("#qs-details > summary")  # the opened details do not scroll sideways either
            over = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            assert over <= 0, (w, "details", over)
            box = page.locator("#qs-command").bounding_box()
            assert box is not None and box["y"] < h, (w, "step 1 is on the first screen")
        shot("05-quickstart-phone")
        page.set_viewport_size({"width": 1280, "height": 900})

        # 4. the quickstart's commands and the first call, with only the key
        env = {"PGW_API_KEY": key}
        doc = _pgw("sdk", "doctor", "--online", "--cache-dir", str(root / "cache"), "--state-dir", str(root / "state"),
                   env=env)
        assert "reachable; CA matches the key's pin" in doc.stdout, doc.stdout + doc.stderr
        net = _pgw("sdk", "netcheck", "--seconds", "0.5", "--json", env=env)
        assert net.returncode == 0, net.stderr[-2000:]
        assert json.loads(net.stdout)["probe_endpoint"] is True, net.stdout
        assert key not in doc.stdout + doc.stderr + net.stdout + net.stderr

        from pgw import OpenAI

        with ModelPack.open(sdk_pack_dir) as pk:
            fp = pk.fingerprint
        # The tiny test model is not a release model: pin it explicitly (release models are pinned by the library).
        # mask_scheme="plain" keeps the test fast on CPU (pks-v3 needs a real model's LM head shape).
        client = OpenAI(api_key=key, cache_dir=root / "cache", state_dir=root / "state", mask_scheme="plain",
                        mask_workers=1, mask_target_slots=256, mask_low_water_slots=128, mask_segment_slots=64,
                        timeout=900, ready_timeout_s=1800, model_fingerprints={MODEL: fp})
        try:
            resp = client.chat.completions.create(model=MODEL, messages=PROMPT, max_tokens=8, temperature=0)
        finally:
            client.close()
        assert resp.model == MODEL and isinstance(resp.choices[0].message.content, str)
        assert resp.usage.completion_tokens > 0
        print(f"first completion ({MODEL}, tiny random weights): {resp.choices[0].message.content!r}")

        # 5. the request in the platform's log, without content
        page.goto(f"{prov.web_url}/platform/requests")
        for _ in range(60):
            if MODEL in page.content():
                break
            page.wait_for_timeout(500)
            page.reload()
        assert MODEL in page.content() and "Onboarding-marker-91c2" not in page.content()
        shot("06-requests")
        browser.close()

    assert not errors, errors
    assert not [u for u in urls if key in u or key2 in u or token in u]  # never in a URL
    log = prov.tail(1 << 30)
    assert key not in log and key2 not in log and token not in log and "Onboarding-marker-91c2" not in log


def test_live_signup_script_makes_a_key(prov: Provider, tmp_path_factory: pytest.TempPathFactory) -> None:
    """``deploy/runpod/signup_check.py`` (the live run's onboarding step) against this provider: the link becomes an
    SDK key in a 0600 file, every check passes, and no secret is written to its results."""
    db = str(prov.root / "secrets" / "accounts.db")
    # no address given: the link comes from the service's own environment and names its web listener
    r = _pgw("service", "signup-link", "create", "--accounts-db", db,
             env={k: v for k, v in (prov.env or {}).items() if k.startswith("PGW_")})
    assert r.returncode == 0, r.stderr[-2000:]
    link = r.stdout.strip()
    assert link.startswith(prov.web_url + "/platform/signup#") and prov.web_url != prov.url
    out = tmp_path_factory.mktemp("signup-live")
    key_file = out / "key"
    lf = out / "link"
    lf.write_text(link)
    p = subprocess.run([sys.executable, str(ROOT / "deploy" / "runpod" / "signup_check.py"), "--link-file", str(lf),  # noqa: S603
                        "--org-name", "Live Co", "--out", str(out), "--key-out", str(key_file),
                        "--box-key-out", str(out / "box.key")],
                       capture_output=True, text=True, timeout=600, check=False)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    key = key_file.read_text().strip()
    assert re.fullmatch(r"pgw_\S+", key) and (key_file.stat().st_mode & 0o777) == 0o600
    box_key = (out / "box.key").read_text().strip()  # the organisation's second key, for its mask box
    assert re.fullmatch(r"pgw_\S+", box_key) and box_key != key
    res = json.loads((out / "results.json").read_text())
    assert res["ok"] and res["tls_warning_expected"] is True
    text = (out / "results.json").read_text() + p.stdout + p.stderr
    assert key not in text and link.split("#", 1)[1] not in text
