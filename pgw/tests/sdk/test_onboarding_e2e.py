"""The whole onboarding, proven end to end on CPU: sign-up in a real (headless) browser, the API key created on the
Quickstart page, the one line's ``pgw setup`` in a terminal with that key typed at its hidden prompt, an
OpenAI-compatible chat call through the SDK from a process with no key in its environment, and the status view
showing the mask stock.

It runs ``deploy/runpod/onboarding_check.py`` (the script for a real deployment) against a provider process on
loopback serving the tiny model: the same steps, the link from a file, nothing secret in any output. The script's
own PASS / FAIL lines are printed (``pytest -s``).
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

STEPS = ["1_sign_up_in_browser", "2_api_key_created", "3_quickstart_shows_one_command_and_region",
         "no_secret_in_any_url", "no_page_errors", "4_pgw_setup", "4b_pgw_setup_again_plain_output", "5_chat_call_answers", "6_status_shows_mask_stock",
         "7_no_secret_in_any_output"]


@pytest.fixture(scope="module")
def prov(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    p = start_provider(tmp_path_factory.mktemp("onboarding-e2e-provider"), sdk_pack_dir, pki, create_org=False)
    try:
        yield p
    finally:
        stop_provider(p)


def _env() -> dict[str, str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), e.get("PYTHONPATH", "")])
    e["ONBOARDING_SETTLE_S"] = "6"
    return e


def test_sign_up_key_setup_first_answer_and_status(prov: Provider, sdk_pack_dir: Path,
                                                   tmp_path_factory: pytest.TempPathFactory) -> None:
    pytest.importorskip("playwright")
    from pgw.modelpack import ModelPack

    with ModelPack.open(sdk_pack_dir) as pk:
        fp = pk.fingerprint
    out = tmp_path_factory.mktemp("onboarding-e2e")
    r = subprocess.run([sys.executable, "-m", "pgw.cli", "service", "signup-link", "create", "--service-url",  # noqa: S603
                        prov.url, "--accounts-db", str(prov.root / "secrets" / "accounts.db")], env=_env(),
                       capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr[-2000:]
    link = r.stdout.strip()
    lf = out / "link"
    lf.write_text(link)
    lf.chmod(0o600)
    p = subprocess.run([sys.executable, str(ROOT / "deploy" / "runpod" / "onboarding_check.py"), "--link-file",  # noqa: S603
                        str(lf), "--model", MODEL, "--pin", f"{MODEL}={fp}", "--out", str(out / "run"),
                        "--max-tokens", "8"], env=_env(), capture_output=True, text=True, timeout=1500, check=False)
    print("\n" + p.stdout)
    res = json.loads((out / "run" / "results.json").read_text())
    failed = [k for k, v in res["checks"].items() if not v["ok"]]
    assert p.returncode == 0 and res["ok"] and not failed, (failed, (p.stdout + p.stderr)[-3000:])
    assert list(res["checks"]) == STEPS
    assert len(res["setup_steps"]) == 6 and res["first_call"]["completion_tokens"] > 0
    assert "key typed at the prompt and stored 0600: True" in res["checks"]["4_pgw_setup"]["detail"]
    stored = out / "run" / "work" / "state" / "api-key"  # where the second process found it
    assert stored.read_text().strip() == (out / "run" / "key").read_text().strip()
    assert (stored.stat().st_mode & 0o777) == 0o600 and (stored.parent.stat().st_mode & 0o777) == 0o700
    assert res["first_call"]["mask_supply"]["stock_slots"] > 0  # the SDK's status() carries the same numbers
    key = (out / "run" / "key").read_text().strip()
    assert re.fullmatch(r"pgw_\S+", key) and ((out / "run" / "key").stat().st_mode & 0o777) == 0o600
    text = p.stdout + p.stderr + "".join(f.read_text() for f in (out / "run").glob("*.txt")) \
        + (out / "run" / "results.json").read_text()
    assert key not in text and key.split("_", 2)[-1] not in text and link.split("#", 1)[1] not in text
    log = prov.tail(1 << 30)
    assert key not in log and link.split("#", 1)[1] not in log
