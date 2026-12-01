"""The API key ``pgw setup`` stores (:mod:`pgw.sdk.credentials`): private file, lookup order, removal; and the
whole one-line onboarding against a provider on loopback: the key typed at the hidden prompt of a terminal, checked
with the service, stored, and found by a later process without any export."""

from __future__ import annotations

import os
import pty
import select
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from pgw.core.errors import ConfigError
from pgw.sdk import credentials as cred
from pgw.sdk.keys import SdkKey
from tests.sdk.conftest import MODEL, ROOT, Provider

pytestmark = pytest.mark.timeout(1800)


def _key() -> str:
    return SdkKey.new("live", "https://gpu.example.com", bytes(32 * [5])).encode()


def _env(**extra: str) -> dict[str, str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), e.get("PYTHONPATH", "")])
    e.update(extra)
    return e


def test_stored_key_is_private_and_the_environment_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_API_KEY", raising=False)
    state = tmp_path / "state"
    assert cred.stored_key(state) is None and cred.resolve_key(None, state) is None
    key = _key()
    path = cred.store_key(f"  {key}\n", state)
    assert path == state / "api-key" and path.read_text() == key + "\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(state.stat().st_mode) == 0o700
    assert cred.stored_key(state) == key and cred.resolve_key(None, state) == key
    # order: the argument, then PGW_API_KEY (a secret manager's way: nothing on disk is consulted), then the file
    other = _key()
    monkeypatch.setenv("PGW_API_KEY", other)
    assert cred.resolve_key(None, state) == other and cred.resolve_key("explicit", state) == "explicit"
    monkeypatch.delenv("PGW_API_KEY")
    # the default location follows PGW_STATE_DIR
    monkeypatch.setenv("PGW_STATE_DIR", str(state))
    assert cred.key_path() == path and cred.stored_key() == key
    # nothing that is not a key is ever stored
    with pytest.raises(ConfigError):
        cred.store_key("not-a-key", tmp_path / "other")
    assert not (tmp_path / "other" / "api-key").exists()
    assert cred.remove_key(state) is True and cred.remove_key(state) is False and cred.stored_key(state) is None


def test_a_stored_key_others_can_read_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_API_KEY", raising=False)
    state = tmp_path / "state"
    key = _key()
    path = cred.store_key(key, state)
    for mode in (0o640, 0o604, 0o660):
        path.chmod(mode)
        with pytest.raises(ConfigError) as exc:
            cred.stored_key(state)
        assert key not in str(exc.value) and "pgw logout" in str(exc.value) and str(path) in str(exc.value)
    path.unlink()
    real = tmp_path / "elsewhere"
    real.write_text(key + "\n")
    real.chmod(0o600)
    path.symlink_to(real)  # a symlink is not followed
    with pytest.raises(ConfigError):
        cred.stored_key(state)
    # the client reports it as its own error type, without the key
    from pgw import OpenAI
    from pgw.sdk.errors import PGWAPIError

    with pytest.raises(PGWAPIError) as api:
        OpenAI(state_dir=state, cache_dir=tmp_path / "cache")
    assert key not in str(api.value)


def test_setup_without_a_key_or_a_terminal_fails_in_one_line(tmp_path: Path) -> None:
    from pgw.cli import cli

    r = CliRunner().invoke(cli, ["setup", "--state-dir", str(tmp_path / "s"), "--cache-dir", str(tmp_path / "c")],
                           env={"PGW_API_KEY": ""})
    assert r.exit_code != 0
    lines = [ln for ln in r.output.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].startswith("Error: no API key: set PGW_API_KEY"), r.output
    out = CliRunner().invoke(cli, ["logout", "--state-dir", str(tmp_path / "s")], env={"PGW_API_KEY": ""})
    assert out.exit_code == 0 and "No stored API key" in out.output


def test_default_setup_model_is_the_platforms_rule(capsys: pytest.CaptureFixture[str]) -> None:
    import click

    from pgw.platform.client import ModelInfo
    from pgw.platform.pages import quickstart_model
    from pgw.sdk.cli import default_setup_model

    base, fast, small = "qwen2.5-7b-instruct", "qwen2.5-7b-instruct-fast", "qwen2.5-3b-instruct"
    for served, want in (([base], base), ([fast], fast), ([fast, base], base), ([small, fast, base], base),
                         ([fast, small], small), ([small, "qwen2.5-0.5b-instruct"], small)):
        assert default_setup_model(served) == want, served
        # the quickstart page shows the model that `pgw setup` picks
        assert quickstart_model([ModelInfo.parse({"id": i, "name": i, "status": "available"}) for i in served]) == want
    err = capsys.readouterr().err
    assert "is set up (the default); also served:" in err and "pgw setup --model NAME" in err
    with pytest.raises(click.ClickException, match="serves no model"):
        default_setup_model([])


def _in_terminal(cmd: list[str], env: dict[str, str], typed: str, prompt: str = "API key",
                 timeout_s: float = 1500.0) -> tuple[int, str]:
    """Run ``cmd`` with a pseudo-terminal as its only terminal (stdin, stdout and stderr), type ``typed`` and Enter
    when ``prompt`` appears; returns ``(exit code, everything the terminal showed)``."""
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, env=env, stdin=slave, stdout=slave, stderr=slave, start_new_session=True,  # noqa: S603
                            close_fds=True)
    os.close(slave)
    seen, sent, deadline = b"", False, time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master], [], [], 0.5)
            if ready:
                try:
                    chunk = os.read(master, 65536)
                except OSError:  # EIO: the child closed its side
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
        code = proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)
    return code, seen.decode("utf-8", "replace").replace("\r\n", "\n")


def test_one_line_setup_asks_for_the_key_and_later_processes_find_it(provider: Provider, tmp_path: Path) -> None:
    from pgw.modelpack import ModelPack

    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    secret = key.split("_", 2)[-1]
    state, cache = tmp_path / "state", tmp_path / "cache"
    dirs = ["--cache-dir", str(cache), "--state-dir", str(state)]
    pgw = [sys.executable, "-m", "pgw.cli"]
    env = _env()  # no PGW_API_KEY anywhere

    # a revoked key is refused by the service and nothing is stored
    dead = provider.new_key("revoked")
    provider.revoke(dead)
    code, shown = _in_terminal([*pgw, "setup", "--pin", f"{MODEL}={fp}", *dirs], env, dead)
    assert code != 0 and "Paste your API key" in shown and not (state / "api-key").exists(), shown
    assert dead not in shown and dead.split("_", 2)[-1] not in shown
    # so is something that is not a key at all
    code, shown = _in_terminal([*pgw, "setup", "--pin", f"{MODEL}={fp}", *dirs], env, "pgw_live_notakey")
    assert code != 0 and "Error: API key:" in shown and not (state / "api-key").exists(), shown

    # the one line's `pgw setup`: no key in the environment, no --model; the key is typed at the hidden prompt
    code, shown = _in_terminal([*pgw, "setup", "--pin", f"{MODEL}={fp}", *dirs], env, key)
    print("\n$ pgw setup\n" + shown)
    assert code == 0, shown[-3000:]
    assert key not in shown and secret not in shown  # hidden input: never echoed, never printed
    lines = [ln for ln in shown.splitlines() if ln.strip()]
    assert lines[0].startswith("Paste your API key:") and "Key accepted and saved" in shown
    assert any(ln.startswith("Ready. Expect about ") for ln in lines) and f'model="{MODEL}"' in shown
    assert "from pgw import OpenAI" in shown and "PGW_API_KEY" not in shown
    # the whole default view is short: no log lines, a few plain lines, short progress, the verdict, the code
    assert " INFO " not in shown and " WARNING " not in shown
    plain = [ln for ln in lines if not ln.startswith(" ")]
    assert len(plain) <= 7 and plain[-1].startswith("Ready. Expect about "), plain
    stored = state / "api-key"
    assert stored.read_text().strip() == key
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600 and stat.S_IMODE(state.stat().st_mode) == 0o700
    for f in state.rglob("*"):  # the key is in that one file only
        if f.is_file() and f != stored:
            assert key.encode() not in f.read_bytes(), f

    # a second process, no export: the printed snippet as it is (plus this test's directories and pin)
    call = ("from pgw import OpenAI\n"
            f"client = OpenAI(cache_dir={str(cache)!r}, state_dir={str(state)!r}, model_fingerprints={{{MODEL!r}: {fp!r}}})\n"
            f"reply = client.chat.completions.create(model={MODEL!r}, "
            'messages=[{"role": "user", "content": "Say hello."}], max_tokens=8, temperature=0)\n'
            "print('TOKENS', reply.usage.completion_tokens)\nclient.close()\n")
    r = subprocess.run([sys.executable, "-c", call], env=env, capture_output=True, text=True, timeout=1500,  # noqa: S603
                       check=False)
    assert r.returncode == 0 and "TOKENS " in r.stdout, (r.stdout + r.stderr)[-3000:]
    assert int(r.stdout.split("TOKENS ", 1)[1].split()[0]) > 0 and key not in r.stdout + r.stderr

    def run(*args: str, **extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*pgw, *args], env=_env(**extra), capture_output=True, text=True, timeout=1500,  # noqa: S603
                              check=False)

    # the other commands find it too; setup again asks nothing (no terminal here)
    doc = run("sdk", "doctor", "--online", *dirs)
    assert "stored by pgw setup" in doc.stdout and "reachable" in doc.stdout, doc.stdout + doc.stderr
    again = run("setup", "--pin", f"{MODEL}={fp}", *dirs)
    assert again.returncode == 0 and "Ready. Expect about " in again.stdout, (again.stdout + again.stderr)[-3000:]
    assert "Paste your API key" not in again.stdout + again.stderr and key not in again.stdout + again.stderr
    # PGW_API_KEY still wins over the stored key (a malformed one is reported, the stored one is not used)
    bad = run("setup", "--pin", f"{MODEL}={fp}", *dirs, PGW_API_KEY="pgw_live_notakey")
    assert bad.returncode != 0 and "API key" in bad.stderr

    # pgw logout removes it; without a terminal the next setup fails with one line naming PGW_API_KEY
    out = run("logout", "--state-dir", str(state))
    assert out.returncode == 0 and "removed" in out.stdout and not stored.exists()
    none = run("setup", "--pin", f"{MODEL}={fp}", *dirs)
    assert none.returncode != 0 and none.stderr.strip().splitlines() == [
        "Error: no API key: set PGW_API_KEY (or run 'pgw setup' in a terminal and paste the key when it asks)"]
    log = provider.tail(1 << 30)
    assert key not in log and secret not in log
