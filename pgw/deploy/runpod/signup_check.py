#!/usr/bin/env python3
"""Live onboarding as a customer does it: open the sign-up link in headless Chromium, name the organisation, land on
the Keys page (the platform access token shown once), create an SDK key. The key is written to ``--key-out`` (0600)
for the steps that follow (SDK benchmark, PGW Chat), so everything after this uses a key the customer made.

    python deploy/runpod/signup_check.py --link 'https://host:port/platform/signup#pgws-...' --org-name 'Pilot Co' \
        --out /tmp/signup --key-out /tmp/signup/key

The platform uses the provider's own CA until it has a public certificate, so the browser context ignores the
certificate warning a person would click through; ``results.json`` records it (``tls_warning_expected``). Writes
``results.json`` (pass/fail per check, timings) and screenshots into ``--out``. Never prints the link's code, the
access token or the key. Exit code 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_check import Results, Secrets, ensure_playwright, say


def _make_key(page: Any, base: str, name: str, res: Results) -> str:
    page.goto(f"{base}/keys/new")
    page.fill("#key-name", name)
    with page.expect_navigation(timeout=120_000):
        page.click("button[type=submit].btn-primary")
    key = page.inner_text("#new-key").strip()
    res.secrets.add(key)
    return key


def flow(link: str, org: str, out: Path, res: Results, box_key: bool = False) -> tuple[str | None, str | None]:
    from playwright.sync_api import sync_playwright

    base = link.split("#", 1)[0].rsplit("/signup", 1)[0]
    code = link.split("#", 1)[1] if "#" in link else ""
    res.secrets.add(code)
    urls: list[str] = []
    errors: list[str] = []
    key: str | None = None
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1366, "height": 768})
        page = ctx.new_page()
        page.on("request", lambda r: urls.append(r.url))
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
        t0 = time.perf_counter()
        page.goto(link, timeout=120_000)
        res.check("signup_page_loads", "Get started" in page.content(), page.url.split("#", 1)[0])
        res.check("code_removed_from_address_bar", "#" not in page.url, "")
        page.screenshot(path=str(out / "10-signup.png"), full_page=True)
        page.fill("#org-name", org)
        with page.expect_navigation(timeout=120_000):
            page.click("button[type=submit]")
        ok = "/keys" in page.url and "Save this access token now" in page.content()
        res.check("signed_in_on_keys_page", ok, page.url.split("?", 1)[0])
        token = page.inner_text("#access-token").strip() if ok else ""
        res.secrets.add(token)
        res.check("access_token_shown_once", bool(re.fullmatch(r"pgwa-[A-Za-z0-9_-]+", token)), "")
        page.screenshot(path=str(out / "11-keys-welcome.png"), full_page=True)
        page.click("text=Create an API key")
        page.wait_for_url(re.compile(r".*/keys/new"), timeout=60_000)
        page.fill("#key-name", "laptop")
        with page.expect_navigation(timeout=120_000):
            page.click("button[type=submit].btn-primary")
        key = page.inner_text("#new-key").strip()
        res.secrets.add(key)
        res.check("sdk_key_created", bool(re.fullmatch(r"pgw_\S+", key)), "")
        res.data["signup_to_key_s"] = round(time.perf_counter() - t0, 1)
        key2 = None
        if box_key:  # the organisation's second key, for its mask box (an admin makes it the same way)
            key2 = _make_key(page, base, "maskbox", res)
            res.check("mask_box_key_created", bool(re.fullmatch(r"pgw_\S+", key2)), "")
        page.goto(f"{base}/keys")
        res.check("key_and_token_not_shown_again", key not in page.content() and token not in page.content(), "")
        page.screenshot(path=str(out / "12-keys.png"), full_page=True)
        browser.close()
    secrets = [s for s in (code, token, key) if s]
    res.check("no_secret_in_any_url", not [u for u in urls if any(s in u for s in secrets)], "")
    res.check("no_page_errors", not errors, "; ".join(errors)[:300])
    return (key if key and re.fullmatch(r"pgw_\S+", key) else None), key2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--link", help="the sign-up link (prefer --link-file: command lines are often logged)")
    src.add_argument("--link-file", help="a file holding the sign-up link")
    ap.add_argument("--org-name", default="Pilot Co")
    ap.add_argument("--out", required=True)
    ap.add_argument("--key-out", required=True)
    ap.add_argument("--install-timeout", type=float, default=900.0)
    ap.add_argument("--box-key-out", help="also create a key named 'maskbox' for the mask box, into this file (0600)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = Results(out, Secrets("pgw_placeholder_not_a_key"))
    res.data["tls_warning_expected"] = True  # the provider's own CA until the platform has a public certificate
    err = ensure_playwright(out, args.install_timeout)
    if err:
        res.check("playwright", False, err)
    else:
        try:
            link = args.link or Path(args.link_file).read_text().strip()
            key, key2 = flow(link, args.org_name, out, res, box_key=bool(args.box_key_out))
        except Exception as exc:  # recorded: the run's other steps still go on without a customer-made key
            res.check("signup_flow", False, f"{type(exc).__name__}: {str(exc)[:300]}")
            key, key2 = None, None
        for value, dest in ((key, args.key_out), (key2, args.box_key_out)):
            if value and dest:
                p = Path(dest)
                p.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(value)
    res.write()
    ok = bool(res.data["ok"])
    say(f"signup check: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
