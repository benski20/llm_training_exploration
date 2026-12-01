"""Defaults and first-use notes after the live runs of 2026-12-01 (``benchmarks/results/runpod/20261201-colo7b``).

* the base 7B is the default wherever a default exists; its faster variant is an opt-in with its setup time stated;
* ``pgw setup`` prints one line of first-use setup time from the measured constants (:mod:`pgw.sdk.firstuse`);
* a client asking for a variant the provider refused (its tables do not fit the GPU) gets the provider's reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import click
import pytest

from pgw.sdk import firstuse
from pgw.sdk.firstuse import FIRST_USE, first_use_note

ROOT = Path(__file__).resolve().parents[2]
BASE, FAST = "qwen2.5-7b-instruct", "qwen2.5-7b-instruct-fast"


def test_first_use_constants_are_the_measurements() -> None:
    base, fast = FIRST_USE[BASE], FIRST_USE[FAST]
    # run 1 / run 2 of the results directory: 904 slots 2.3 minutes after the cold start, download included
    assert base.seconds == 140.0 and "2 to 3 minutes" in base.note and "904 mask slots" in base.note
    assert "no one-time mask setup" in base.note
    # run 3: the variant was not ready when the run ended, 33 minutes after the client started
    assert fast.seconds is None and fast.at_least_s == 33 * 60
    assert "not ready after 33 minutes" in fast.note
    # what is known since: measured parts only, and it says what is not measured
    assert fast.estimate_s == firstuse.FAST_DOWNLOAD_S + firstuse.FAST_TABLES_S + firstuse.FAST_HINT_LOCAL_S
    assert 420 <= fast.estimate_s <= 540 and "about 8 minutes" in fast.note
    assert "not measured" in fast.note and "has not been timed against a live service" in fast.note
    assert BASE in fast.note  # the note names the model that works out of the box
    for fu in FIRST_USE.values():
        assert "\n" not in fu.note and fu.note.startswith("first use:")


def test_first_use_local_setup_constant_matches_the_recorded_profile() -> None:
    """The one-time mask setup computed on the client: the constant is the recorded measurement (4 vCPUs, AMX,
    synthetic layers of the 7B's shapes), rounded."""
    rec = json.loads((ROOT / "benchmarks" / "results" / "fused_setup" / "profile_4vcpu_amx_2026-12-01.json").read_text())
    assert rec["machine"]["cpus"] == 4 and rec["local_build"]["model_7b_s"] == pytest.approx(
        firstuse.FAST_HINT_LOCAL_S, rel=0.1)
    assert rec["compare"]["identical"] is True and rec["compare"]["after_s"] < rec["compare"]["before_s"]
    host = rec["provider_host"]
    for n in ("3584", "18944"):  # the provider's host work per block: at least 4x less
        assert host[n]["before_s_per_block"] > 4 * host[n]["after_s_per_block"]


def test_first_use_note_for_any_model() -> None:
    assert first_use_note(BASE) == FIRST_USE[BASE].note and first_use_note(FAST.upper()) == FIRST_USE[FAST].note
    other = first_use_note("qwen2.5-0.5b-instruct")
    assert other.startswith("first use: not measured for this model") and "\n" not in other


def test_setup_prints_the_note_before_the_long_steps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``run_setup`` says the note after the link line and stops there when the model step fails (a stand-in)."""
    from pgw.sdk import setup as su
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.sizing import LinkInfo

    said: list[str] = []

    def no_prepare(*a: Any, **k: Any) -> Any:
        raise RuntimeError("stop here")

    import importlib

    # (``pgw.sdk.prepare`` the attribute is the function; the module is reached through importlib)
    monkeypatch.setattr(importlib.import_module("pgw.sdk.prepare"), "prepare", no_prepare)
    monkeypatch.setattr(importlib.import_module("pgw.sdk.keys"), "parse_key",
                        lambda text: SimpleNamespace(service_url="https://x:1"))
    mach = SimpleNamespace(cpus=4, mem_bytes=8 << 30, disk_free_bytes=50 << 30, kernel="amx",
                           kernel_label=lambda: "AMX")
    for model in (BASE, FAST):
        said.clear()
        with pytest.raises(RuntimeError, match="stop here"):
            su.run_setup(model, api_key="k", options=SDKOptions(cache_dir=tmp_path / "c", state_dir=tmp_path / "s"),
                         say=lambda _line: None, detail=said.append, machine=mach,
                         link=LinkInfo(rtt_ms=0.2, down_mbit=3000.0, up_mbit=1500.0))
        # the note is a verbose line: after the machine and link lines, before the long steps
        assert f"      {model}: {first_use_note(model)}" in said
        assert not any(ln.startswith("[3/6]") for ln in said)


def test_setup_default_model_is_never_a_variant_next_to_its_base(capsys: pytest.CaptureFixture[str]) -> None:
    from pgw.sdk.cli import default_setup_model

    assert default_setup_model([BASE]) == BASE
    assert default_setup_model([FAST]) == FAST  # the only model the key serves
    assert default_setup_model([FAST, BASE]) == BASE
    err = capsys.readouterr().err
    assert BASE in err and "also served" in err and FAST in err and "pgw setup --model NAME" in err
    # several models: the service's default for the key (the base 7B, else the first that is not a variant)
    assert default_setup_model(["qwen2.5-3b-instruct", FAST, BASE]) == BASE
    assert default_setup_model([FAST, "qwen2.5-3b-instruct"]) == "qwen2.5-3b-instruct"
    with pytest.raises(click.ClickException, match="serves no model"):
        default_setup_model([])


def test_docs_and_examples_default_to_the_base_model() -> None:
    """The quickstart's and the onboarding guide's commands and code use the base 7B; the variant appears only in
    its opt-in section, with its first-use time."""
    for name in ("quickstart.md", "onboarding.md"):
        text = (ROOT / "docs" / "sdk" / name).read_text()
        head, _, optin = text.partition("### Opt-in")
        assert optin, name
        assert FAST not in head, name  # nothing before the opt-in section names the variant
        assert "pip install pgw-sdk && pgw setup\n" in head  # the one line: the default model needs no --model
        assert f'model="{BASE}"' in head
        section = " ".join(optin.split("\n## ", 1)[0].replace("**", "").split())  # one line, no emphasis marks
        assert "not ready after 33 minutes" in section and "about 8 minutes" in section
        assert "not been timed against a live service" in section
        assert f"pgw setup --model {FAST}" in section
    models = " ".join((ROOT / "docs" / "sdk" / "models.md").read_text().split())
    assert "(opt-in variant)" in models and "the default 7B is the original" in models
    for src in ("src/pgw/sdk/client.py", "src/pgw/sdk/__init__.py"):
        assert FAST not in (ROOT / src).read_text().split('"""', 2)[1], src  # the module docstring's example


def test_client_error_carries_the_providers_refusal() -> None:
    from pgw.sdk.engine import provider_refusal

    class Client:
        def __init__(self, body: Any, fail: bool = False):
            self.body, self.fail = body, fail

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def get(self, path: str) -> Any:
            assert path == "/readyz"
            if self.fail:
                raise OSError("unreachable")
            return SimpleNamespace(json=lambda: self.body)

    def session(body: Any, fail: bool = False) -> Any:
        return SimpleNamespace(http_client=lambda timeout_s=10.0: Client(body, fail))

    why = "qwen2.5-7b-instruct-fast does not fit RTX 4090: it needs 14.48 GiB of GPU memory;  2.1 GiB short"
    ready = {"ready": True, "refused": {FAST: why}}
    assert provider_refusal(session(ready), FAST.upper()) == " ".join(why.split())
    assert provider_refusal(session(ready), BASE) is None
    assert provider_refusal(session({"ready": True}), FAST) is None
    assert provider_refusal(session(["not", "a", "dict"]), FAST) is None
    assert provider_refusal(session(ready, fail=True), FAST) is None  # best effort: the caller's own error stands
    assert len(provider_refusal(session({"refused": {FAST: "x" * 5000}}), FAST) or "") == 600
