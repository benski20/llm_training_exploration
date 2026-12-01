#!/usr/bin/env python3
"""Checks of a running test kit through its TLS front door (deploy/aws/demo_proxy.py): does each service answer,
and how fast is an answer. Runs on the client instance (the kit's own readiness check, ``jobs/demo.sh``) and on the
operator's machine (``awsrun.py demo-status`` when the port is open to it).

    demo_check.py --base https://127.0.0.1:443 --token-file F --cert-sha256 HEX --model qwen2.5-7b-instruct \
        --tokens 64 [--chat] [--browser] [--json OUT]

The certificate is self-signed: the connection is accepted only when its SHA-256 equals ``--cert-sha256``. The
token is read from a file and never printed. Stdlib only (``--browser`` needs Playwright, as onboarding_check.py).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import re
import ssl
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROMPT = "Write a story of about two hundred words about a lighthouse keeper and a lost dog."


class PinError(RuntimeError):
    pass


def connect(base: str, cert_sha256: str | None, timeout: float = 600.0) -> http.client.HTTPConnection:
    """A connection to ``base``; over TLS the server's certificate must have the pinned SHA-256."""
    u = urlsplit(base)
    if u.scheme != "https":
        return http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 80, timeout=timeout)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # self-signed: the pin below is the check
    conn = http.client.HTTPSConnection(u.hostname or "127.0.0.1", u.port or 443, timeout=timeout, context=ctx)
    conn.connect()
    der = conn.sock.getpeercert(binary_form=True) or b""
    got = hashlib.sha256(der).hexdigest()
    if not cert_sha256 or not hmac.compare_digest(got, cert_sha256.strip().lower().replace(":", "")):
        conn.close()
        raise PinError("the server's certificate is not the kit's (SHA-256 differs)")
    return conn


def health(base: str, cert_sha256: str | None, timeout: float = 8.0) -> dict[str, Any]:
    """``/kit/healthz``: ``{"ok": bool, "api": bool, "chat": bool}`` or ``{"ok": False, "error": type}``."""
    try:
        conn = connect(base, cert_sha256, timeout)
        try:
            conn.request("GET", "/kit/healthz")
            r = conn.getresponse()
            return dict(json.loads(r.read()))
        finally:
            conn.close()
    except (OSError, ValueError, http.client.HTTPException, PinError) as exc:
        return {"ok": False, "error": type(exc).__name__ + (": " + str(exc) if isinstance(exc, PinError) else "")}


def rate(tokens: int, first_s: float | None, total_s: float) -> dict[str, Any]:
    """Speed figures of one answer: overall (the wait for the first token included) and while streaming."""
    out: dict[str, Any] = {"tokens": tokens, "seconds": round(total_s, 2),
                           "first_token_s": None if first_s is None else round(first_s, 2),
                           "tokens_per_s": round(tokens / total_s, 1) if tokens and total_s > 0 else None,
                           "streaming_tokens_per_s": None}
    if first_s is not None and tokens > 1 and total_s > first_s:
        out["streaming_tokens_per_s"] = round((tokens - 1) / (total_s - first_s), 1)
    return out


def sse_events(resp: Any) -> Any:
    """The JSON payloads of a Server-Sent-Events response, as they arrive (``[DONE]`` ends it)."""
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            yield json.loads(data)
        except ValueError:
            continue


def api_speed(base: str, token: str, cert_sha256: str | None, model: str, tokens: int,
              prompt: str = PROMPT, timeout: float = 600.0) -> dict[str, Any]:
    """One streamed chat completion of ``tokens`` tokens through the OpenAI-compatible endpoint."""
    conn = connect(base, cert_sha256, timeout)
    try:
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
                           "temperature": 0, "stream": True}).encode()
        t0 = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body=body, headers={
            "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            return {"ok": False, "status": r.status, "error": r.read(300).decode("utf-8", "replace")}
        n, first, usage = 0, None, None
        for ev in sse_events(r):
            if ev.get("usage"):
                usage = ev["usage"].get("completion_tokens")
            for ch in ev.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    n += 1
                    first = first if first is not None else time.perf_counter() - t0
        total = time.perf_counter() - t0
        return {"ok": n > 0, "status": 200, "pieces": n, **rate(int(usage or n), first, total)}
    finally:
        conn.close()


def chat_speed(base: str, token: str, cert_sha256: str | None, model: str, tokens: int,
               prompt: str = PROMPT, timeout: float = 600.0) -> dict[str, Any]:
    """One answer through PGW Chat's own API (what its page calls), ``tokens`` tokens at most."""
    u = urlsplit(base)
    conn = connect(base, cert_sha256, timeout)
    try:
        body = json.dumps({"model": model, "message": prompt, "max_tokens": tokens, "temperature": 0}).encode()
        t0 = time.perf_counter()
        conn.request("POST", "/api/chat", body=body, headers={
            "Authorization": f"Bearer {token}", "Content-Type": "application/json",
            "Origin": f"{u.scheme}://{u.netloc}"})
        r = conn.getresponse()
        if r.status != 200:
            return {"ok": False, "status": r.status, "error": r.read(300).decode("utf-8", "replace")}
        n, first, msg, err = 0, None, {}, None
        for ev in sse_events(r):
            if ev.get("type") == "delta":
                n += 1
                first = first if first is not None else time.perf_counter() - t0
            elif ev.get("type") == "done":
                msg = ev.get("message") or {}
            elif ev.get("type") == "error":
                err = json.dumps(ev.get("error"))[:300]
        total = time.perf_counter() - t0
        used = (msg.get("usage") or {}).get("completion_tokens")
        return {"ok": n > 0 and err is None, "status": 200, "error": err, "verified": msg.get("verified"),
                "app_tokens_per_s": msg.get("tokens_per_s"),
                **rate(int(used or n), first, total)}
    finally:
        conn.close()


def browser_chat(base: str, token: str, prompt: str = PROMPT, timeout_s: float = 300.0) -> dict[str, Any]:
    """Open PGW Chat in headless Chromium through the front door, send one message, wait for the finished answer."""
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append("pageerror"))
        page.on("response", lambda r: errors.append(f"HTTP {r.status} {urlsplit(r.url).path}")
                if r.status >= 400 else None)
        try:
            page.goto(f"{base}/#token={token}", timeout=60_000)
            page.wait_for_selector(".indicator", timeout=60_000)
            ta = page.locator("textarea")
            ta.wait_for(state="visible", timeout=60_000)
            page.wait_for_function("!document.querySelector('textarea').disabled", timeout=int(timeout_s * 1000))
            ta.fill(prompt)
            t0 = time.perf_counter()
            page.keyboard.press("Enter")
            page.wait_for_selector(".msg-assistant.is-live .prose", timeout=int(timeout_s * 1000))
            first = time.perf_counter() - t0
            page.locator(".msg-assistant .private-tag:not(.is-live)").first.wait_for(timeout=int(timeout_s * 1000))
            total = time.perf_counter() - t0
            text = page.locator(".msg-assistant .prose").first.inner_text()
            meta = page.locator(".msg-assistant").first.inner_text()
            m = re.search(r"([0-9.]+)\s*tok/s", meta)
            return {"ok": bool(text.strip()) and "token=" not in page.url, "first_text_s": round(first, 2),
                    "seconds": round(total, 2), "answer_chars": len(text),
                    "page_shows_tokens_per_s": float(m.group(1)) if m else None,
                    "errors": errors[:5]}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc).replace(token, '<token>')[:200]}",
                    "errors": errors[:5]}
        finally:
            browser.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--token-file", type=Path, required=True)
    ap.add_argument("--cert-sha256", default=None)
    ap.add_argument("--model", default="qwen2.5-7b-instruct")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds without a byte before a request is given up")
    ap.add_argument("--chat", action="store_true", help="also one answer through PGW Chat's API")
    ap.add_argument("--browser", action="store_true", help="also one answer in PGW Chat in headless Chromium")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    token = a.token_file.read_text().strip()
    out: dict[str, Any] = {"base": a.base, "health": health(a.base, a.cert_sha256), "api": [], "chat": []}
    print(f"front door: {json.dumps(out['health'])}", flush=True)
    ok = bool(out["health"].get("ok"))
    for i in range(a.runs):
        try:
            r = api_speed(a.base, token, a.cert_sha256, a.model, a.tokens, timeout=a.timeout)
        except (OSError, http.client.HTTPException, PinError) as exc:
            r = {"ok": False, "error": type(exc).__name__}
        out["api"].append(r)
        ok = ok and bool(r.get("ok"))
        print(f"OpenAI endpoint, run {i + 1}: {json.dumps(r)}", flush=True)
        if a.chat:
            try:
                c = chat_speed(a.base, token, a.cert_sha256, a.model, a.tokens, timeout=a.timeout)
            except (OSError, http.client.HTTPException, PinError) as exc:
                c = {"ok": False, "error": type(exc).__name__}
            out["chat"].append(c)
            ok = ok and bool(c.get("ok"))
            print(f"PGW Chat (its API), run {i + 1}: {json.dumps(c)}", flush=True)
    if a.browser:
        try:
            b = browser_chat(a.base, token)
        except Exception as exc:
            b = {"ok": False, "error": type(exc).__name__}
        out["browser"] = b
        print(f"PGW Chat (headless browser): {json.dumps(b)}", flush=True)
    out["ok"] = ok
    if a.json:
        a.json.write_text(json.dumps(out, indent=1).replace(token, "<token>") + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
