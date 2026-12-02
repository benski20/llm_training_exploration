#!/usr/bin/env python3
"""Live check of PGW Chat in a real headless browser, run on a client machine against a provider.

What a user does, automated: start ``pgw chat`` on localhost with the key in ``PGW_API_KEY``, wait until the model is
ready (the first start runs the client library's one-time setup: download, mask setup, first masks), then in headless
Chromium: open the app's link, check nothing fails to load and nothing logs an error, send a short message and watch
the answer stream in (time to first token as seen in the page), send a second turn, check the conversation renders,
check phone (390 px) and laptop (1366x768, 1440x900) widths do not scroll sideways, and check the key never appears in
the page, its scripts, its storage, any URL or the app's log.

    PGW_API_KEY=pgw_live_... python deploy/runpod/chat_check.py --model qwen2.5-0.5b-instruct --out /tmp/chat-check

Needs ``pgw`` installed in this Python. Installs Playwright and Chromium if they are missing (``pip install
playwright``, ``python -m playwright install --with-deps chromium``; time-boxed by ``--install-timeout``). Writes into
``--out``: ``results.json`` (pass/fail per check, timings, console errors, peak RSS of the ``pgw chat`` process
tree), screenshots (``*.png``), ``chat.log`` (the app's output, secrets redacted) and ``install.log``. Prints progress
lines (never the key or the app's token). Exit code 0 only if every check passed.

``--chat-cmd`` replaces the command that starts the app (default: ``<this python> -m pgw.cli chat``); the repository's
CPU test (``tests/chat/test_chat_check_local.py``) uses it to point at its test provider.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROMPTS = ("Say hello in one short sentence.", "Now say it in French.")
VIEWPORTS = (("desktop", 1280, 900), ("laptop-1366", 1366, 768), ("laptop-1440", 1440, 900), ("phone", 390, 844))

#: records every change of the streaming answer's text: [ms since page load, characters]
_LIVE_RECORDER = """
window.__pgwLive = [];
window.__pgwCsp = [];
document.addEventListener("securitypolicyviolation",
  (e) => window.__pgwCsp.push(e.violatedDirective + " " + e.blockedURI));
const __pgwObs = new MutationObserver(() => {
  const el = document.querySelector(".msg-assistant.is-live .prose");
  const n = el ? el.textContent.length : 0;
  const rec = window.__pgwLive;
  if (n > 0 && (rec.length === 0 || rec[rec.length - 1][1] !== n)) rec.push([performance.now(), n]);
});
document.addEventListener("DOMContentLoaded", () =>
  __pgwObs.observe(document.documentElement, {subtree: true, childList: true, characterData: true}));
"""

T0 = time.monotonic()


def say(msg: str) -> None:
    print(f"[chat_check {time.monotonic() - T0:7.1f}s] {msg}", flush=True)


class Secrets:
    """Strings that must never be printed or written: the key (and its secret part) and the app's token."""

    def __init__(self, key: str):
        body = key.split("_", 2)[-1]
        self.key_parts: list[str] = [key] + ([body] if len(body) >= 16 and body != key else [])
        self.values: list[str] = list(self.key_parts)

    def add(self, value: str) -> None:
        if value and value not in self.values:
            self.values.append(value)

    def redact(self, text: str) -> str:
        for v in sorted(self.values, key=len, reverse=True):
            text = text.replace(v, "<redacted>")
        return text

    def found_in(self, text: str) -> bool:
        return any(v in text for v in self.key_parts)  # the key; the token is in the app's link by design


class Results:
    def __init__(self, out: Path, secrets: Secrets):
        self.out = out
        self.secrets = secrets
        self.data: dict[str, Any] = {"ok": False, "checks": {}, "timings": {}, "console_errors": [],
                                     "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def check(self, name: str, ok: bool, detail: Any = None) -> bool:
        self.data["checks"][name] = {"ok": bool(ok), "detail": detail}
        say(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail not in (None, "") else ""))
        return bool(ok)

    def timing(self, name: str, seconds: float | None) -> None:
        self.data["timings"][name] = None if seconds is None else round(seconds, 3)

    def write(self) -> None:
        checks = self.data["checks"]
        self.data["ok"] = bool(checks) and all(c["ok"] for c in checks.values())
        text = self.secrets.redact(json.dumps(self.data, indent=2, default=str))
        (self.out / "results.json").write_text(text + "\n")


# ---- Playwright -------------------------------------------------------------------------------------------------

def _playwright_ready() -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False
    try:
        with sync_playwright() as pw:
            pw.chromium.launch().close()
        return True
    except Exception:
        return False


def ensure_playwright(out: Path, budget_s: float) -> str | None:
    """Install Playwright and Chromium when missing; ``None`` on success, else what failed."""
    if _playwright_ready():
        say("playwright + chromium already available")
        return None
    deadline = time.monotonic() + budget_s
    steps = []
    try:
        import playwright  # noqa: F401
    except ImportError:
        steps.append([sys.executable, "-m", "pip", "install", "--no-input", "--progress-bar", "off", "playwright"])
    steps.append([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"])
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive", PIP_DISABLE_PIP_VERSION_CHECK="1")
    env.pop("PGW_API_KEY", None)
    with (out / "install.log").open("a") as log:
        for cmd in steps:
            left = deadline - time.monotonic()
            if left <= 0:
                return f"install time-box of {budget_s:.0f}s used up before: {' '.join(cmd[2:])}"
            say(f"installing: {' '.join(cmd[2:])} (up to {left:.0f}s)")
            log.write(f"$ {' '.join(cmd)}\n")
            log.flush()
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)  # noqa: S603
            t = time.monotonic()
            while p.poll() is None:
                if time.monotonic() > deadline:
                    p.kill()
                    p.wait()
                    return f"install time-box of {budget_s:.0f}s exceeded in: {' '.join(cmd[2:])} (see install.log)"
                time.sleep(1)
                if time.monotonic() - t >= 30:
                    t = time.monotonic()
                    say(f"  still installing ({deadline - time.monotonic():.0f}s left)")
            if p.returncode != 0:
                return f"{' '.join(cmd[2:])} exited {p.returncode} (see install.log)"
    import importlib

    importlib.invalidate_caches()
    if not _playwright_ready():
        return "playwright installed but chromium does not launch (see install.log)"
    return None


# ---- the app process ---------------------------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tree_rss(root_pid: int) -> int:
    """RSS (bytes) of ``root_pid`` and all its descendants, from /proc (psutil when installed)."""
    try:
        import psutil

        p = psutil.Process(root_pid)
        procs = [p, *p.children(recursive=True)]
        total = 0
        for q in procs:
            with contextlib.suppress(psutil.Error):
                total += q.memory_info().rss
        return total
    except ImportError:
        pass
    except Exception:
        return 0
    children: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            children.setdefault(int(fields[1]), []).append(int(d))
            rss[int(d)] = int(fields[21]) * page
        except (OSError, ValueError, IndexError):
            continue
    total, todo = 0, [root_pid]
    while todo:
        pid = todo.pop()
        total += rss.get(pid, 0)
        todo.extend(children.get(pid, []))
    return total


class ChatApp:
    def __init__(self, cmd: list[str], args: argparse.Namespace, out: Path, secrets: Secrets):
        self.port = args.port or free_port()
        self.cmd = [*cmd, "--no-browser", "--no-history", "--model", args.model, "--port", str(self.port),
                    "--max-tokens", str(args.max_tokens), *shlex.split(args.chat_args)]
        self.secrets = secrets
        self.log_path = out / "chat.log"
        self.open_url: str | None = None
        self.token: str | None = None
        self.lines: list[str] = []
        self.peak_rss = 0
        self.key_in_output = False
        self._stop = threading.Event()
        self.proc: subprocess.Popen[str] | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        say(f"starting: {' '.join(shlex.quote(c) for c in self.cmd)}")
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,  # noqa: S603
                                     stderr=subprocess.STDOUT, text=True, env=env, start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._sample, daemon=True).start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        with self.log_path.open("w") as log:
            for line in self.proc.stdout:
                m = re.search(r"(http://127\.0\.0\.1:\d+/#token=([A-Za-z0-9_-]+))", line)
                if m and self.open_url is None:
                    self.secrets.add(m.group(2))
                    self.token, self.open_url = m.group(2), m.group(1)
                self.key_in_output = self.key_in_output or self.secrets.found_in(line)
                clean = self.secrets.redact(line.rstrip("\n"))
                self.lines.append(clean)
                log.write(clean + "\n")
                log.flush()

    def _sample(self) -> None:
        while not self._stop.is_set() and self.proc is not None and self.proc.poll() is None:
            self.peak_rss = max(self.peak_rss, _tree_rss(self.proc.pid))
            self._stop.wait(1.0)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def api(self, path: str) -> Any:
        headers = {"Authorization": f"Bearer {self.token}", "Origin": self.base}
        req = urllib.request.Request(self.base + path, headers=headers)  # noqa: S310 - http://127.0.0.1 only
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - loopback only
            return json.loads(r.read())

    def stop(self) -> int | None:
        self._stop.set()
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=30)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGKILL)  # leftover mask workers of the group
        return self.proc.returncode


def wait_ready(app: ChatApp, model: str, timeout_s: float, res: Results, on_first_status: Any) -> bool:
    t0 = time.monotonic()
    while app.open_url is None:
        if not app.alive():
            return res.check("app_started", False, f"pgw chat exited {app.proc.returncode if app.proc else '?'}: "
                                                   + " | ".join(app.lines[-8:]))
        if time.monotonic() - t0 > 120:
            return res.check("app_started", False, "no link printed within 120 s: " + " | ".join(app.lines[-8:]))
        time.sleep(0.2)
    res.check("app_started", True)
    res.timing("app_link_s", time.monotonic() - t0)
    last_log, shown = 0.0, False
    phases: list[str] = []
    while True:
        waited = time.monotonic() - t0
        if not app.alive():
            return res.check("ready", False, f"pgw chat exited {app.proc.returncode if app.proc else '?'} during "
                                             "setup: " + " | ".join(app.lines[-8:]))
        try:
            st = app.api(f"/api/status?model={model}")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            st = {"phase": "unreachable", "title": type(exc).__name__}
        phase = str(st.get("phase"))
        if not phases or phases[-1] != phase:
            phases.append(phase)
            say(f"status: {phase} ({st.get('title')})")
        if not shown and phase not in ("ready", "unreachable"):
            shown = True
            on_first_status()
        if phase == "ready":
            res.data["setup_phases"] = phases
            res.timing("ready_s", waited)
            return res.check("ready", True, f"after {waited:.0f}s")
        if phase in ("failed", "blocked"):
            res.data["setup_phases"] = phases
            return res.check("ready", False, f"{phase}: {st.get('title')}: {st.get('detail')}")
        if waited - last_log >= 60:
            last_log = waited
            pct = st.get("percent")
            say(f"waiting for ready, {waited / 60:.0f} min: {phase}: {st.get('title')}"
                + (f" {pct:.0f}%" if isinstance(pct, (int, float)) else "")
                + (f" - {st.get('detail')}" if st.get("detail") else "")
                + f" (peak RSS {app.peak_rss / 2**20:.0f} MB)")
        if waited > timeout_s:
            res.data["setup_phases"] = phases
            return res.check("ready", False, f"not ready after {timeout_s:.0f}s (last: {phase}: {st.get('title')})")
        time.sleep(2)


# ---- the browser flow --------------------------------------------------------------------------------------------

def _overflow(page: Any) -> int:
    return int(page.evaluate("Math.max(document.documentElement.scrollWidth, document.body.scrollWidth)"
                             " - document.documentElement.clientWidth"))


def browser_flow(app: ChatApp, args: argparse.Namespace, out: Path, res: Results, key: str) -> None:
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    urls: list[str] = []
    bodies: list[str] = []
    answer_timeout_ms = int(args.answer_timeout * 1000)

    def shot(page: Any, name: str) -> None:
        with contextlib.suppress(Exception):
            page.screenshot(path=str(out / f"{name}.png"), full_page=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1280, "height": 900})
        ctx.add_init_script(_LIVE_RECORDER)
        page = ctx.new_page()
        page.set_default_timeout(30_000)
        page.on("console", lambda m: errors.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("requestfailed", lambda r: errors.append(f"failed: {r.url} {r.failure}")
                if not (r.url.endswith("/stop") or "/api/chat" in r.url) else None)
        page.on("request", lambda r: urls.append(r.url))

        def on_response(resp: Any) -> None:
            if resp.status >= 400:
                errors.append(f"HTTP {resp.status} {resp.url}")
            ctype = resp.headers.get("content-type", "")
            if resp.url.startswith(app.base) and any(t in ctype for t in ("javascript", "html", "css", "json")):
                with contextlib.suppress(Exception):
                    bodies.append(resp.text())

        page.on("response", on_response)
        try:
            t = time.monotonic()
            page.goto(app.open_url or app.base)
            page.wait_for_selector(".indicator")
            page.wait_for_load_state("networkidle")
            res.timing("page_load_s", time.monotonic() - t)
            res.check("token_left_address_bar", "token=" not in page.url, page.url.replace(app.token or "", "<t>"))
            textarea = page.locator("textarea")
            res.check("page_loaded", textarea.count() == 1 and not errors, errors[:5] or None)
            shot(page, "01-loaded")

            turn_times: list[dict[str, Any]] = []
            for turn, prompt in enumerate(PROMPTS, start=1):
                page.evaluate("window.__pgwLive = []")
                textarea.wait_for(state="visible")
                page.wait_for_function("!document.querySelector('textarea').disabled", timeout=answer_timeout_ms)
                textarea.fill(prompt)
                t_send = page.evaluate("performance.now()")
                w0 = time.monotonic()
                page.keyboard.press("Enter")
                page.wait_for_selector(".msg-assistant.is-live", timeout=30_000)
                if turn == 1:
                    with contextlib.suppress(Exception):
                        page.wait_for_selector(".msg-assistant.is-live .prose", timeout=answer_timeout_ms)
                        shot(page, "02-streaming")
                page.locator(".msg-assistant .private-tag:not(.is-live)").nth(turn - 1).wait_for(
                    timeout=answer_timeout_ms)
                total = time.monotonic() - w0
                live = page.evaluate("window.__pgwLive")
                ttft = (live[0][0] - t_send) / 1000 if live else None
                turn_times.append({"ttft_s": None if ttft is None else round(ttft, 3), "total_s": round(total, 3),
                                   "text_updates": len(live)})
                res.timing(f"turn{turn}_ttft_s", ttft)
                res.timing(f"turn{turn}_total_s", total)
                res.check(f"turn{turn}_streamed", len(live) >= 2,
                          f"{len(live)} incremental text updates, first after "
                          f"{'-' if ttft is None else f'{ttft:.2f}s'}, done after {total:.2f}s")
                shot(page, f"0{2 + turn}-turn{turn}-done")
            res.data["turns"] = turn_times

            # the conversation as rendered and as stored
            n_user = page.locator(".msg-user").count()
            n_asst = page.locator(".msg-assistant:not(.is-live)").count()
            bubbles = page.locator(".msg-user .bubble").all_inner_texts()
            prose = page.locator(".msg-assistant .prose").all_inner_texts()
            # the open conversation: ?c=<id> (releases before 2026-12: the last path segment, /c/<id>)
            cid = (page.evaluate("new URLSearchParams(location.search).get('c') || ''")
                   or page.evaluate("location.pathname").rstrip("/").split("/")[-1])
            conv: dict[str, Any] = {}
            with contextlib.suppress(Exception):
                conv = app.api(f"/api/conversations/{cid}")
            msgs = conv.get("messages") or []
            stored_ok = (len(msgs) == 4 and [m.get("role") for m in msgs] == ["user", "assistant"] * 2
                         and all(m.get("verified") for m in msgs if m.get("role") == "assistant")
                         and all((m.get("content") or "").strip() for m in msgs))
            res.check("conversation_rendered",
                      n_user == 2 and n_asst == 2 and [b.strip() for b in bubbles] == list(PROMPTS)
                      and len(prose) == 2 and all(p.strip() for p in prose),
                      f"{n_user} user / {n_asst} assistant messages")
            res.check("answers_verified_and_stored", stored_ok,
                      [{"role": m.get("role"), "verified": m.get("verified"), "chars": len(m.get("content") or ""),
                        "tokens": (m.get("usage") or {}).get("completion_tokens")} for m in msgs])
            res.data["answers"] = [m.get("content") for m in msgs if m.get("role") == "assistant"]
            res.check("computed_privately_tags", page.locator(".private-tag:not(.is-live)").count() == 2)
            try:
                st = app.api(f"/api/status?model={args.model}")
                res.check("status_after_chat", st.get("phase") == "ready" and st.get("integrity_failures") == 0
                          and int(st.get("verified_requests") or 0) >= 2,
                          {k: st.get(k) for k in ("phase", "verified_requests", "integrity_failures", "masked_head",
                                                  "mask_scheme", "lane")})
            except Exception as exc:
                res.check("status_after_chat", False, type(exc).__name__)

            # privacy panel opens
            with contextlib.suppress(Exception):
                page.click(".indicator")
                page.wait_for_selector(".privacy .fact", timeout=5_000)
                shot(page, "05-privacy")
                page.keyboard.press("Escape")

            # layouts: nothing scrolls sideways, at laptop and phone widths
            # (each width freshly loaded, as a user on that device opens it; the token stays in sessionStorage)
            over: dict[str, int] = {}
            usable: dict[str, bool] = {}
            for name, w, h in VIEWPORTS:
                page.set_viewport_size({"width": w, "height": h})
                page.reload()
                page.locator(".msg-assistant .private-tag:not(.is-live)").nth(1).wait_for()
                page.wait_for_timeout(300)
                over[f"{name} {w}x{h}"] = _overflow(page)
                usable[f"{name} {w}x{h}"] = bool(page.evaluate(
                    """() => { const t = document.querySelector('textarea'); if (!t) return false;
                               const r = t.getBoundingClientRect();
                               const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                               return r.width >= Math.min(280, innerWidth - 40) && r.right <= innerWidth
                                      && r.bottom <= innerHeight && (top === t || t.contains(top)); }"""))
                shot(page, f"06-{name}-{w}x{h}")
            res.check("no_horizontal_overflow", all(v <= 0 for v in over.values()), over)
            res.check("composer_usable_at_every_width", all(usable.values()), usable)

            # the key: never in the page, its scripts, its storage, any URL or the app's output
            page.set_viewport_size({"width": 1280, "height": 900})
            html = page.content()
            storage = page.evaluate("JSON.stringify([Object.entries(localStorage), Object.entries(sessionStorage),"
                                    " document.cookie])")
            leaks = [where for where, text in (("html", html), ("storage", storage), ("urls", "\n".join(urls)),
                                               ("responses", "\n".join(bodies)))
                     if key in text or res.secrets.found_in(text)]
            res.check("key_not_in_page", not leaks, leaks or f"{len(bodies)} responses, {len(urls)} URLs checked")
            csp = page.evaluate("window.__pgwCsp")
            res.check("no_csp_violations", not csp, csp or None)
            external = sorted({u for u in urls if not u.startswith(app.base)})
            res.check("nothing_external", not external, external or None)
        except Exception as exc:
            shot(page, "99-failure")
            res.check("browser_flow", False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        finally:
            res.data["console_errors"] = errors
            res.check("no_console_errors", not errors, errors[:10] or None)
            browser.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ready-timeout", type=float, default=1800.0, help="seconds to wait for the first-time setup")
    ap.add_argument("--answer-timeout", type=float, default=600.0, help="seconds to wait for one answer")
    ap.add_argument("--install-timeout", type=float, default=360.0, help="time-box of the Playwright install")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--chat-cmd", default=None, help="command that starts the app (default: python -m pgw.cli chat)")
    ap.add_argument("--chat-args", default="", help="extra arguments for pgw chat, e.g. '--schedule standard'")
    args = ap.parse_args(argv)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("PGW_API_KEY", "").strip()
    secrets = Secrets(key or "\0no-key\0")
    res = Results(out, secrets)
    res.data.update(model=args.model, max_tokens=args.max_tokens, prompts=list(PROMPTS),
                    host={"cpus": os.cpu_count(), "python": sys.version.split()[0]})
    with contextlib.suppress(Exception):
        from importlib.metadata import version

        res.data["host"]["pgw"] = version("pgw-sdk")
    if not key:
        res.check("api_key_set", False, "PGW_API_KEY is not set")
        res.write()
        return 1
    with contextlib.suppress(Exception):
        res.data["host"]["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)

    if args.chat_cmd is None:  # the default command needs pgw (with its chat app) in this Python
        try:
            import pgw.chat.server as chat_server

            built = (chat_server.DEFAULT_STATIC_DIR / "index.html").is_file()
            res.check("pgw_installed", built, None if built else "pgw is installed without the built chat app")
        except Exception as exc:
            res.check("pgw_installed", False, f"{type(exc).__name__}: {exc}"[:300])
        if not res.data["checks"]["pgw_installed"]["ok"]:
            res.write()
            return 1

    t = time.monotonic()
    failure = ensure_playwright(out, args.install_timeout)
    res.timing("install_s", time.monotonic() - t)
    if not res.check("playwright_installed", failure is None, failure):
        res.write()
        return 1

    cmd = shlex.split(args.chat_cmd) if args.chat_cmd else [sys.executable, "-m", "pgw.cli", "chat"]
    app = ChatApp(cmd, args, out, secrets)
    rc: int | None = None
    try:
        app.start()

        def setup_shot() -> None:  # what the page shows while the first start sets the model up
            with contextlib.suppress(Exception):
                from playwright.sync_api import sync_playwright

                with sync_playwright() as pw:
                    b = pw.chromium.launch()
                    pg = b.new_page(viewport={"width": 1280, "height": 900})
                    pg.goto(app.open_url or app.base)
                    pg.wait_for_selector(".indicator", timeout=15_000)
                    pg.wait_for_timeout(1500)
                    pg.screenshot(path=str(out / "00-setup.png"), full_page=True)
                    b.close()

        if wait_ready(app, args.model, args.ready_timeout, res, setup_shot):
            browser_flow(app, args, out, res, key)
    finally:
        rc = app.stop()
        res.data["peak_rss_mb"] = round(app.peak_rss / 2**20, 1)
        res.data["chat_exit_code"] = rc
        say(f"pgw chat stopped (exit {rc}); peak RSS of its process tree {app.peak_rss / 2**20:.0f} MB")
        res.check("key_not_in_app_log", not app.key_in_output, f"{len(app.lines)} lines checked")
        res.timing("total_s", time.monotonic() - T0)
        res.write()
    ok = bool(res.data["ok"])
    say(f"{'ALL CHECKS PASSED' if ok else 'FAILED'}: {sum(c['ok'] for c in res.data['checks'].values())}/"
        f"{len(res.data['checks'])} checks; results in {out / 'results.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
