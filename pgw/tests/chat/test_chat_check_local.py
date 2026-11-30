"""PGW Chat as a user runs it, end to end on CPU, in a real browser: the live check script against the test provider.

One real provider process (tiny model, TLS, accounts, provisioning) and an SDK key of it, then
``deploy/runpod/chat_check.py`` (the script the live run uses on its client pod) with that key in ``PGW_API_KEY``:
it starts the real ``pgw chat`` command (through :mod:`tests.chat.chat_cli_main`, which only pins the tiny model's
fingerprint and keeps the mask stock small), waits for the first-time setup, and in headless Chromium loads the app,
sends two turns and watches them stream, checks the conversation, the layouts at phone and laptop widths, console
errors, failed assets, and that the key appears nowhere (page, scripts, storage, URLs, the app's output). This test
then also checks the provider's log and the script's own output for the key.

Screenshots and ``results.json`` go to ``PGW_CHAT_SCREENSHOTS`` (default: the test's temp directory; printed).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.sdk.conftest import MODEL, ROOT, Provider, _restore_native_env, pki, provider, sdk_pack_dir  # noqa: F401

pytestmark = [pytest.mark.slow, pytest.mark.e2e, pytest.mark.timeout(1800)]

SCRIPT = ROOT / "deploy" / "runpod" / "chat_check.py"


def test_chat_in_a_real_browser_against_a_real_provider(provider: Provider, sdk_pack_dir: Path,  # noqa: F811
                                                        tmp_path_factory: pytest.TempPathFactory) -> None:
    pytest.importorskip("playwright.sync_api", reason="playwright (Python) is not installed")
    from pgw.chat.server import DEFAULT_STATIC_DIR
    from pgw.modelpack import ModelPack

    if not (DEFAULT_STATIC_DIR / "index.html").is_file():
        pytest.skip("chat web app not built (scripts/build-chat.sh)")
    out = Path(os.environ.get("PGW_CHAT_SCREENSHOTS") or tmp_path_factory.mktemp("chat-shots"))
    print(f"\nchat screenshots and results: {out}")
    root = tmp_path_factory.mktemp("chat-user")
    key = provider.new_key("chat-browser")
    with ModelPack.open(sdk_pack_dir) as pk:
        fp = pk.fingerprint
    client_opts = {"model_fingerprints": {MODEL: fp}, "mask_scheme": "plain", "mask_workers": 1,
                   "mask_target_slots": 256, "mask_low_water_slots": 128, "mask_segment_slots": 64, "timeout": 900,
                   "ready_timeout_s": 1200}
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    env.update({"PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]),
                "PGW_API_KEY": key, "PGW_CACHE_DIR": str(root / "cache"), "PGW_STATE_DIR": str(root / "state"),
                "PGW_TEST_CLIENT_OPTS": json.dumps(client_opts), "OMP_NUM_THREADS": "2"})
    r = subprocess.run([sys.executable, str(SCRIPT), "--model", MODEL, "--out", str(out), "--ready-timeout", "900",  # noqa: S603
                        "--answer-timeout", "600", "--max-tokens", "12",
                        "--chat-cmd", f"{sys.executable} -m tests.chat.chat_cli_main"],
                       env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=1700, check=False)
    print(r.stdout[-6000:], r.stderr[-3000:])
    results = json.loads((out / "results.json").read_text())
    failed = {k: v for k, v in results["checks"].items() if not v["ok"]}
    assert r.returncode == 0 and results["ok"] and not failed, failed or r.stderr[-3000:]
    for name in ("ready", "turn1_streamed", "turn2_streamed", "conversation_rendered", "answers_verified_and_stored",
                 "no_horizontal_overflow", "key_not_in_page", "key_not_in_app_log", "no_console_errors"):
        assert results["checks"][name]["ok"], name
    t = results["timings"]
    assert t["turn1_ttft_s"] is not None and 0 < t["turn1_ttft_s"] <= t["turn1_total_s"]
    assert results["peak_rss_mb"] > 0 and results["console_errors"] == []
    for shot in ("01-loaded", "03-turn1-done", "04-turn2-done", "06-phone-390x844", "06-laptop-1366-1366x768",
                 "06-laptop-1440-1440x900"):
        assert (out / f"{shot}.png").is_file(), shot
    # the key: never in the script's output, its files, or the provider's log
    files = "".join(p.read_text(errors="replace") for p in out.iterdir() if p.suffix in (".json", ".log"))
    assert key not in r.stdout + r.stderr + files
    assert key not in provider.tail(1 << 30)
