#!/usr/bin/env python3
"""The whole customer onboarding, end to end, against a real deployment: sign-up to a first answer.

Steps (each recorded as PASS / FAIL in ``results.json`` and on stdout):

1. sign up in headless Chromium with the sign-up link, name the organisation, land on the Keys page;
2. create an API key on the Quickstart page (written to ``--key-out``, 0600);
3. the quickstart shows one command, the region to run it in and the model;
4. the one line's ``pgw setup`` in a terminal (a pty), the key typed at its hidden prompt: machine, link, model,
   mask plan, first stock, expected speed; the key is stored 0600 for later processes (``--model MODEL`` is passed
   only when MODEL is not the service's default for the key);
5. an OpenAI-compatible chat call through the SDK answers, in a process with no key in its environment;
6. ``pgw status`` shows the mask stock and the plan;
7. no secret (link code, access token, key) appears in any output of the above.

    python deploy/runpod/onboarding_check.py --link-file /run/secrets/signup-link --model qwen2.5-7b-instruct \
        --out /tmp/onboarding

With ``--key-file`` (or ``PGW_API_KEY``) instead of a link, steps 1-3 are skipped and the rest runs with that key
(typed at the prompt all the same).
The link, the key and the access token come from files or the environment and are never printed; the provider uses
its own CA until the platform has a public certificate, so the browser ignores the certificate warning
(``tls_warning_expected`` in the results). Run it on the machine that will run the application (the setup measures
that machine and its link). Exit code 0 only if every step passed.
"""

from __future__ import annotations

import argparse
import json
import os
import pty
import re
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_check import Results, Secrets, ensure_playwright, say

_CALL = r"""
import json, os, sys, time
from pgw import OpenAI
pins = dict(p.split("=", 1) for p in os.environ.get("ONBOARDING_PINS", "").split(",") if "=" in p)
kw = {"model_fingerprints": pins} if pins else {}
client = OpenAI(cache_dir=os.environ["ONBOARDING_CACHE"], state_dir=os.environ["ONBOARDING_STATE"], **kw)
try:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(model=sys.argv[1],
        messages=[{"role": "user", "content": "Say hello in one short sentence."}],
        max_tokens=int(sys.argv[2]), temperature=0)
    dt = time.perf_counter() - t0
    time.sleep(float(os.environ.get("ONBOARDING_SETTLE_S", "6")))  # let the supply watch sample once
    m = client.status()["models"][sys.argv[1]]
    print(json.dumps({"model": resp.model, "content": resp.choices[0].message.content,
                      "completion_tokens": resp.usage.completion_tokens, "seconds": round(dt, 2),
                      "finish_reason": resp.choices[0].finish_reason,
                      "verified_requests": m.get("verified_requests"), "mask_supply": m.get("mask_supply")}))
finally:
    client.close()
"""


def _browser(link: str, org: str, model: str, out: Path, res: Results) -> tuple[str | None, bool]:
    """Steps 1-3; returns the key and whether ``model`` is the service's default (``pgw setup`` needs no
    ``--model`` then)."""
    from playwright.sync_api import sync_playwright

    base = link.split("#", 1)[0].rsplit("/signup", 1)[0]
    code = link.split("#", 1)[1] if "#" in link else ""
    res.secrets.add(code)
    urls: list[str] = []
    errors: list[str] = []
    key = None
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(ignore_https_errors=True, viewport={"width": 1366, "height": 768})
        page = ctx.new_page()
        page.on("request", lambda r: urls.append(r.url))
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
        t0 = time.perf_counter()
        page.goto(link, timeout=120_000)
        page.fill("#org-name", org)
        with page.expect_navigation(timeout=120_000):
            page.click("button[type=submit]")
        ok = "/keys" in page.url and "Save this access token now" in page.content()
        token = page.inner_text("#access-token").strip() if ok else ""
        res.secrets.add(token)
        res.timing("1_sign_up_in_browser_s", time.perf_counter() - t0)
        res.check("1_sign_up_in_browser", ok and bool(re.fullmatch(r"pgwa-[A-Za-z0-9_-]+", token)),
                  page.url.split("?", 1)[0])
        t1 = time.perf_counter()
        page.goto(f"{base}/quickstart")
        with page.expect_navigation(timeout=120_000):
            page.click("#qs-have button[type=submit]")  # "Create API key", on the quickstart itself
        key = page.inner_text("#qs-key").strip()
        res.secrets.add(key)
        res.timing("2_api_key_created_s", time.perf_counter() - t1)
        t2 = time.perf_counter()
        res.check("2_api_key_created", bool(re.fullmatch(r"pgw_\S+", key)),
                  f"{time.perf_counter() - t0:.1f} s from the link to the key")
        page.goto(f"{base}/quickstart")
        default = str(page.eval_on_selector("#qs-model", "e => e.value")) if page.locator("#qs-model").count() else ""
        served = page.locator(f'#qs-model option[value="{model}"]').count() == 1
        want = r"pip install \S+ && pgw setup"  # the package's name, or the release file the provider names
        if served and model != default:  # the model is a choice under Details
            page.click("#qs-details > summary")
            page.select_option("#qs-model", model)
            page.wait_for_url(re.compile(r".*/quickstart\?model=.*"), timeout=60_000)
            want += re.escape(f" --model {model}")
        command = page.inner_text("#qs-command") if page.locator("#qs-command").count() else ""
        region = page.inner_text("#qs-region") if page.locator("#qs-region").count() else ""
        first = page.inner_text("#qs-first") if page.locator("#qs-first").count() else ""
        res.timing("3_quickstart_s", time.perf_counter() - t2)
        res.check("3_quickstart_shows_one_command_and_region",
                  served and bool(re.fullmatch(want, command.strip())) and region.startswith("Run it on a server in ")
                  and f'model="{model}"' in first
                  and page.locator("#qs-details[open]").count() == int(model != default),
                  f"{command.strip()!r}; {region.split(',', 1)[0]}")
        page.screenshot(path=str(out / "20-quickstart.png"), full_page=True)
        browser.close()
    secrets = [s for s in (code, token, key) if s]
    res.check("no_secret_in_any_url", not [u for u in urls if any(s in u for s in secrets)], "")
    res.check("no_page_errors", not errors, "; ".join(errors)[:300])
    return (key if key and re.fullmatch(r"pgw_\S+", key) else None), bool(served and model == default)


def _in_terminal(cmd: list[str], env: dict[str, str], typed: str, timeout: float,
                 prompt: str = "API key") -> tuple[int, str]:
    """Run ``cmd`` with a pseudo-terminal as its only terminal, type ``typed`` and Enter when ``prompt`` appears
    (the input is hidden: it is not echoed); returns the exit code and everything the terminal showed."""
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,  # noqa: S603
                            close_fds=True)
    os.close(slave)
    seen, sent, deadline = b"", False, time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.5)
            if ready:
                try:
                    chunk = os.read(master, 65536)
                except OSError:  # EIO: the command closed its side
                    break
                if not chunk:
                    break
                seen += chunk
                if not sent and prompt.encode() in seen:
                    time.sleep(0.3)  # the prompt is printed before the terminal's echo is turned off
                    os.write(master, typed.encode() + b"\n")
                    sent = True
            elif proc.poll() is not None:
                break
        if proc.poll() is None and time.monotonic() >= deadline:
            proc.kill()
            raise subprocess.TimeoutExpired(cmd, timeout)
        code = proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    return code, seen.decode("utf-8", "replace").replace("\r\n", "\n")


def _run(cmd: list[str], env: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--link", help="the sign-up link (prefer --link-file: command lines are often logged)")
    ap.add_argument("--link-file", default=os.environ.get("PGW_ONBOARDING_LINK_FILE"),
                    help="a file holding the sign-up link [PGW_ONBOARDING_LINK_FILE]")
    ap.add_argument("--key-file", help="skip the sign-up: use the API key in this file (else PGW_API_KEY)")
    ap.add_argument("--model", default=os.environ.get("PGW_ONBOARDING_MODEL", "qwen2.5-7b-instruct"))
    ap.add_argument("--org-name", default="Onboarding Check Co")
    ap.add_argument("--out", required=True, help="results.json, screenshots, the commands' outputs (redacted)")
    ap.add_argument("--key-out", help="where the created key is written, 0600 (default: OUT/key)")
    ap.add_argument("--work", help="cache and state directories of the client (default: OUT/work)")
    ap.add_argument("--pin", action="append", default=[], metavar="MODEL=FINGERPRINT",
                    help="extra fingerprint pin (test packs only; release models are pinned by the library)")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--setup-timeout", type=float, default=7200.0)
    ap.add_argument("--call-timeout", type=float, default=1800.0)
    ap.add_argument("--install-timeout", type=float, default=900.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(args.work) if args.work else out / "work"
    res = Results(out, Secrets("pgw_placeholder_not_a_key"))
    res.data["tls_warning_expected"] = True
    res.data["model"] = args.model
    key: str | None = None
    default_model = False
    link = args.link or (Path(args.link_file).read_text().strip() if args.link_file else None)
    if link:
        err = ensure_playwright(out, args.install_timeout)
        if err:
            res.check("1_sign_up_in_browser", False, err)
        else:
            try:
                key, default_model = _browser(link, args.org_name, args.model, out, res)
            except Exception as exc:
                res.check("browser_flow", False, f"{type(exc).__name__}: {str(exc)[:300]}")
    else:
        key = (Path(args.key_file).read_text().strip() if args.key_file else os.environ.get("PGW_API_KEY", "").strip())
        say("no sign-up link: steps 1-3 skipped, using the given key")
    if not key:
        res.check("api_key_available", False, "no key: the sign-up failed, or pass --key-file / PGW_API_KEY")
        res.write()
        return 1
    seen = list(res.secrets.values)
    res.secrets = Secrets(key)  # the key and its secret part are redacted everywhere from here on
    for v in seen:
        if v != "pgw_placeholder_not_a_key":
            res.secrets.add(v)
    key_file = Path(args.key_out) if args.key_out else out / "key"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key)

    env = {k: v for k, v in os.environ.items() if k != "PGW_API_KEY"}
    dirs = ["--cache-dir", str(work / "cache"), "--state-dir", str(work / "state")]
    pins = [x for p in args.pin for x in ("--pin", p)]
    outputs: list[str] = []

    # 4. the one line's `pgw setup`, as a person runs it: in a terminal, no key in the environment, the key typed
    # at the hidden prompt (and no --model when the service's default is the model under test)
    model_arg = [] if default_model else ["--model", args.model]
    stored = work / "state" / "api-key"
    t0 = time.perf_counter()
    try:
        _run([sys.executable, "-m", "pgw.cli", "logout", "--state-dir", str(work / "state")], env, 120)  # a rerun
        code, shown = _in_terminal([sys.executable, "-m", "pgw.cli", "setup", "--verbose", *model_arg, *pins, *dirs],
                                   env, key, args.setup_timeout)
        outputs.append(shown)
        steps = [ln for ln in shown.splitlines() if re.match(r"\[\d/6\] ", ln)]
        (out / "setup.txt").write_text(res.secrets.redact(shown[-40000:]))
        res.timing("4_pgw_setup_s", time.perf_counter() - t0)
        kept = stored.is_file() and (stored.stat().st_mode & 0o777) == 0o600 and stored.read_text().strip() == key
        res.check("4_pgw_setup", code == 0 and len(steps) == 6 and "from pgw import OpenAI" in shown and kept
                  and "Paste your API key" in shown,
                  f"exit {code}, {len(steps)}/6 steps, key typed at the prompt and stored 0600: {kept}, "
                  f"{time.perf_counter() - t0:.0f} s"
                  + ("" if code == 0 else f": {res.secrets.redact(shown.strip()[-300:])}"))
        for ln in steps:
            say("    " + res.secrets.redact(ln))
        res.data["setup_steps"] = [res.secrets.redact(x) for x in steps]
        # what a customer sees without --verbose: the same command again (every step picks up what exists, the
        # stored key included: nothing is asked)
        tq = time.perf_counter()
        q = _run([sys.executable, "-m", "pgw.cli", "setup", *model_arg, *pins, *dirs], env, args.setup_timeout)
        outputs += [q.stdout, q.stderr]
        res.timing("4b_pgw_setup_again_s", time.perf_counter() - tq)
        res.data["setup_lines"] = [res.secrets.redact(x) for x in q.stdout.splitlines()]
        (out / "setup-plain.txt").write_text(res.secrets.redact(q.stdout))
        res.check("4b_pgw_setup_again_plain_output", q.returncode == 0, f"exit {q.returncode}, "
                  f"{time.perf_counter() - tq:.0f} s, {len(q.stdout.splitlines())} lines")
    except subprocess.TimeoutExpired:
        res.check("4_pgw_setup", False, f"no result within {args.setup_timeout:.0f} s")

    # 5. the first call, as the printed snippet makes it: a new process with no key in its environment (it finds
    # the key `pgw setup` stored)
    t5 = time.perf_counter()
    try:
        cenv = {**env, "ONBOARDING_CACHE": str(work / "cache"),
                "ONBOARDING_STATE": str(work / "state"), "ONBOARDING_PINS": ",".join(args.pin)}
        c = _run([sys.executable, "-c", _CALL, args.model, str(args.max_tokens)], cenv, args.call_timeout)
        outputs += [c.stdout, c.stderr]
        ans: dict[str, Any] = json.loads(c.stdout.strip().splitlines()[-1]) if c.returncode == 0 else {}
        ok = (c.returncode == 0 and ans.get("model") == args.model and isinstance(ans.get("content"), str)
              and int(ans.get("completion_tokens") or 0) > 0 and int(ans.get("verified_requests") or 0) >= 1)
        rate = (ans["completion_tokens"] / ans["seconds"]) if ok and ans.get("seconds") else None
        res.timing("5_chat_call_s", time.perf_counter() - t5)
        res.check("5_chat_call_answers", ok,
                  (f"{ans.get('completion_tokens')} tokens in {ans.get('seconds')} s (first call, start-up included"
                   f": {rate:.1f} tokens/s), every result verified" if ok else
                   res.secrets.redact(c.stderr.strip()[-400:])))
        res.data["first_call"] = {k: ans.get(k) for k in ("completion_tokens", "seconds", "finish_reason",
                                                          "verified_requests", "mask_supply")}
        res.data["answer_chars"] = len(ans.get("content") or "")
    except (subprocess.TimeoutExpired, ValueError, IndexError) as exc:
        res.check("5_chat_call_answers", False, type(exc).__name__)

    # 6. the status view
    t6 = time.perf_counter()
    try:
        p3 = _run([sys.executable, "-m", "pgw.cli", "status", *dirs], env, 120)
        outputs += [p3.stdout, p3.stderr]
        res.data["status_lines"] = [res.secrets.redact(x) for x in p3.stdout.splitlines()]
        res.timing("6_pgw_status_s", time.perf_counter() - t6)
        s = _run([sys.executable, "-m", "pgw.cli", "status", "--verbose", *dirs], env, 120)
        j = _run([sys.executable, "-m", "pgw.cli", "status", "--json", *dirs], env, 120)
        outputs += [s.stdout, s.stderr, j.stdout, j.stderr]
        (out / "status.txt").write_text(res.secrets.redact(s.stdout))
        rep = json.loads(j.stdout) if j.returncode == 0 else {}
        stock = sum(int(it.get("slots_available", it.get("available", 0)) or 0)
                    for sess in rep.get("sessions", []) for it in (sess.get("mask_stock") or {}).get("inventory") or []
                    if isinstance(it, dict))
        plan = ((rep.get("setup") or {}).get(args.model) or {}).get("plan") or {}
        res.check("6_status_shows_mask_stock", s.returncode == 0 and stock > 0 and "slots in stock" in s.stdout
                  and bool(plan.get("scheme")),
                  f"{stock} slots in stock, method {plan.get('scheme')}, {plan.get('workers')} x {plan.get('threads')}")
    except (subprocess.TimeoutExpired, ValueError) as exc:
        res.check("6_status_shows_mask_stock", False, type(exc).__name__)

    # 7. nothing secret in anything the commands printed
    res.check("7_no_secret_in_any_output", not any(v in t for t in outputs for v in res.secrets.values), "")
    res.write()
    ok_all = bool(res.data["ok"])
    say(f"onboarding check: {'PASS' if ok_all else 'FAIL'} (results: {out / 'results.json'})")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
