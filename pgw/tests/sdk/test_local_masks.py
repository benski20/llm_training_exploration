"""Local (plain) masks by default: ``mask_scheme="auto"`` resolves to ``"plain"`` (no provider maskgen, no network for
masks, no hint), the factory is sized for a laptop (one worker, every core but one, the lowest priority, small
segments, low water one segment under the target), ``pgw sdk prepare`` makes a ready stock, and a client with the
library's defaults answers its first request from that stock, bit-identical to the gateway path, and tops the stock
up again in the background.

Unit tests first (no provider), then an end-to-end run against a real provider on loopback (tiny model)."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pgw.sdk.keys import SdkKey
from tests.sdk.conftest import MODEL, Provider
from tests.sdk.test_e2e_cpu import GREEDY, PROMPT, _reference

pytestmark = pytest.mark.timeout(1200)


# ---- unit ------------------------------------------------------------------------------------------------------
def test_auto_scheme_resolves_to_plain_except_weight_free() -> None:
    from pgw.sdk.options import (
        SDKOptions,
        default_mask_threads,
        default_mask_workers,
        physical_cores,
        resolve_mask_scheme,
        starter_stock_slots,
    )

    assert resolve_mask_scheme("auto") == "plain" and resolve_mask_scheme("auto", "stream") == "pks-v3"
    for s in ("plain", "pks-v3", "mlwe"):
        assert resolve_mask_scheme(s) == s
    o = SDKOptions()
    assert (o.mask_scheme, o.scheme, o.workers, o.nice, o.segment_slots, o.first_segment_slots) == (
        "auto", "plain", 1, 19, 128, 32)
    assert o.threads == default_mask_threads("plain") >= 1
    assert default_mask_threads("plain", 4) == 3 and default_mask_threads("plain", 1) == 1
    assert default_mask_threads("plain", 64) == 16 and default_mask_threads("pks-v3", 64) == 1
    # mask_per_core: a single-thread mask process per core but one (but two from 8)
    per = SDKOptions(mask_per_core=True)
    assert (per.workers, per.threads) == (default_mask_workers(physical_cores(), "plain", per_core=True), 1)
    assert default_mask_workers(4, "plain", per_core=True) == 3 and default_mask_workers(16, "plain", True) == 14
    assert SDKOptions(factory_weights="stream").scheme == "pks-v3"  # no int8 weights at rest: encrypted
    # the fused schedule keeps pks-v3 under "auto" (the local K56 generator does not fit a laptop at 7B yet); an
    # explicit plain is honoured there
    assert resolve_mask_scheme("auto", fused=True) == "pks-v3" and o.scheme_for(fused=True) == "pks-v3"
    assert SDKOptions(mask_scheme="plain").scheme_for(fused=True) == "plain"
    assert (o.nice_for("pks-v3"), o.segment_slots_for("pks-v3"), o.threads_for("pks-v3")) == (10, 1024, 1)
    assert SDKOptions(mask_scheme="plain", mask_threads=2, mask_nice=5, mask_workers=2).threads == 2
    assert starter_stock_slots() == 256 + 256 + 16 and starter_stock_slots(4) == 256 + 4 * 256 + 16


def test_env_selects_the_scheme(monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.options import SDKOptions

    monkeypatch.setenv("PGW_MASK_SCHEME", "pks-v3")
    o = SDKOptions.from_env()
    assert o.scheme == "pks-v3" and o.nice == 10 and o.segment_slots == 1024 and o.first_segment_slots == 64
    monkeypatch.setenv("PGW_MASK_SCHEME", "auto")
    assert SDKOptions.from_env().scheme == "plain"


def test_plain_provisioning_fetches_and_builds_no_hint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With plain masks the pks-v3 hint is never fetched (``hint="provider"`` would stream tens of GB of ``H``) nor
    built; with pks-v3 chosen explicitly it is, as before."""
    import pgw.provision.client as pc
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.provisioning import PINNED_MODELS, ProviderProvisioner
    from tests.sdk.test_unit import _fake_provision, _fake_session

    calls: list[Any] = []
    monkeypatch.setattr(pc, "provision", _fake_provision(calls, tmp_path))
    pin = PINNED_MODELS["qwen2.5-0.5b-instruct"]
    entry = {"name": "qwen2.5-0.5b-instruct", "fingerprint": pin.fingerprint}
    for opts, want in ((SDKOptions(hint="provider"), "none"), (SDKOptions(), "none"),
                       (SDKOptions(mask_scheme="pks-v3", hint="provider"), "provider")):
        calls.clear()
        prov = ProviderProvisioner.from_options(opts)
        prov("qwen2.5-0.5b-instruct", session=_fake_session(tmp_path, entry), cache_dir=tmp_path / "models")
        assert calls[0][1]["hint"] == want, (opts.scheme, opts.hint)
    calls.clear()  # prepare: no hint build either
    ProviderProvisioner.from_options(SDKOptions()).prepare(
        "qwen2.5-0.5b-instruct", session=_fake_session(tmp_path, entry), cache_dir=tmp_path / "models",
        build_hint=True)
    assert calls[0][1]["hint"] == "none"


def _plan_for(tmp_path: Path, **opts: Any) -> Any:
    from pgw.sdk.engine import Engine, ModelHandle
    from pgw.sdk.options import SDKOptions

    key = SdkKey.new("live", "https://gpu.example.com", bytes(32 * [7]))
    eng = Engine(key, SDKOptions(cache_dir=tmp_path / "c", state_dir=tmp_path / "s", usage_reports=False, **opts))
    eng.session = SimpleNamespace(service_url="https://gpu.example.com", token_file=None, ca_file=None,
                                  client_cert_file=None, client_key_file=None)
    h = ModelHandle(MODEL, state="ready")
    h.provisioned = SimpleNamespace(fingerprint="ab" * 32, pack_path=tmp_path / "pack",
                                    factory_pack_path=tmp_path / "fpack", hint_key_file=None, hint_dir=None,
                                    hf_repo=None, hf_revision=None)
    h.runtime = SimpleNamespace(backend=None, fingerprint="cd" * 32, pack=None)
    try:
        return eng._factory_plan(h)
    finally:
        eng.close()


def test_factory_plan_for_local_masks(tmp_path: Path) -> None:
    from pgw.sdk.factory import factory_env
    from pgw.sdk.options import default_mask_threads, default_mask_workers, physical_cores

    p = _plan_for(tmp_path / "a", mask_target_slots=1000, mask_workers=1, mask_threads=2)
    assert (p.scheme, p.workers, p.threads, p.nice) == ("plain", 1, 2, 19)
    auto = _plan_for(tmp_path / "auto", mask_target_slots=1000)  # no pack to size from: the options' defaults
    assert (auto.workers, auto.threads) == (1, default_mask_threads("plain"))
    per = _plan_for(tmp_path / "per", mask_target_slots=1000, mask_per_core=True)
    assert (per.workers, per.threads) == (default_mask_workers(physical_cores(), "plain", per_core=True), 1)
    assert (p.segment_slots, p.first_segment_slots, p.target_slots, p.low_water_slots) == (128, 32, 1000, 872)
    assert p.hint_key_file is None and p.hint_work == ()
    env = factory_env(p)
    assert env["PGW_FACTORY_SEGMENT_SLOTS"] == "128" and env["PGW_FACTORY_FIRST_SEGMENT_SLOTS"] == "32"
    assert env["PGW_FACTORY_NICE"] == "19" and env["PGW_FACTORY_WORKERS"] == "1"
    assert not any(k.startswith("PGW_FACTORY_HE_") for k in env)  # nothing goes to the provider
    # a small target: segments and the first segment shrink with it
    p = _plan_for(tmp_path / "b", mask_target_slots=64)
    assert (p.segment_slots, p.first_segment_slots, p.low_water_slots) == (64, 32, 1)
    # explicit choices are kept
    p = _plan_for(tmp_path / "c", mask_target_slots=1000, mask_low_water_slots=300, mask_segment_slots=256,
                  mask_threads=2, mask_nice=7, mask_workers=2)
    assert (p.segment_slots, p.low_water_slots, p.threads, p.nice, p.workers) == (256, 300, 2, 7, 2)
    # pks-v3 chosen explicitly: as before (hint key, 1024-slot segments, half-target low water, nice 10)
    p = _plan_for(tmp_path / "d", mask_scheme="pks-v3", mask_target_slots=4096)
    assert (p.scheme, p.segment_slots, p.first_segment_slots, p.low_water_slots, p.nice, p.threads) == (
        "pks-v3", 1024, 64, 2048, 10, 1)
    assert p.hint_key_file is not None
    env = factory_env(p)
    assert env["PGW_FACTORY_HE_SCHEME"] == "pks-v3" and "PGW_FACTORY_HE_PKS_ACK" in env


def test_setup_lines_name_local_masks() -> None:
    from pgw.sdk.factory import describe_setup

    line = describe_setup({"setup": {"stage": "starting", "scheme": "plain"}})
    assert line is not None and "no one-time hint" in line and "pks" not in line
    line = describe_setup({"setup": {"stage": "first_segment", "scheme": "plain", "slots": 32, "running_s": 3}})
    assert line is not None and "on this computer" in line and "32 slots" in line
    assert "one-time setup" in str(describe_setup({"setup": {"stage": "starting", "scheme": "pks-v3"}}))


# ---- end to end ---------------------------------------------------------------------------------------------------
def test_prepare_makes_a_ready_stock_and_defaults_answer_from_it(provider: Provider, tmp_path: Path) -> None:
    from click.testing import CliRunner

    from pgw import OpenAI
    from pgw.cli.main import cli
    from pgw.modelpack import ModelPack
    from pgw.sdk.prepare import prepare

    with ModelPack.open(provider.pack_dir) as pk:
        fp = pk.fingerprint
    key = provider.new_key()
    common: dict[str, Any] = {"cache_dir": tmp_path / "cache", "state_dir": tmp_path / "state",
                              "model_fingerprints": {MODEL: fp}, "mask_target_slots": 800, "timeout": 300,
                              "ready_timeout_s": 600}
    from pgw.sdk.options import SDKOptions

    opts = SDKOptions.from_env(**{("timeout_s" if k == "timeout" else k): v for k, v in common.items()})
    assert opts.scheme == "plain"
    lines: list[str] = []
    t0 = time.monotonic()
    r = prepare(MODEL, api_key=key, options=opts, progress=lines.append)
    prep_s = time.monotonic() - t0
    assert r["mask_scheme"] == "plain" and r["hint_dir"] is None
    assert r["stock_target_slots"] == 528 and r["stock_slots"] >= 528, r
    assert any(x.startswith("masks:") for x in lines), lines
    assert not list((tmp_path / "cache").rglob("*pks*")), "plain masks: no hint, no hint key"
    # the CLI again: the stock is already there
    res = CliRunner().invoke(cli, ["sdk", "prepare", "--model", MODEL, "--pin", f"{MODEL}={fp}"],
                             env={"PGW_API_KEY": key, "PGW_CACHE_DIR": str(tmp_path / "cache"),
                                  "PGW_STATE_DIR": str(tmp_path / "state")}, catch_exceptions=False)
    assert res.exit_code == 0, res.output
    assert "plain masks (no hint)" in res.output and "mask slots in stock" in res.output, res.output
    # a client with the library's defaults (no mask_scheme) answers at once from the prepared stock
    c = OpenAI(api_key=key, **common)
    try:
        t1 = time.monotonic()
        out = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
        first_s = time.monotonic() - t1
        ref = _reference(provider.pack_dir, GREEDY)
        assert out.to_dict()["choices"][0]["logprobs"]["content"] == ref["choices"][0]["logprobs"]["content"]
        st = c.status()
        assert st["mask_scheme"] == "plain"
        ms = st["models"][MODEL]
        fac = ms["factory"]
        assert fac["scheme"] == "plain" and fac["workers"] >= 1 and fac["low_water_slots"] == 800 - 128
        assert fac["threads"] == 1 or fac["workers"] == 1  # a single-thread process per core where memory allows
        assert ms["provisioned"]["hint_dir"] is None and ms["integrity_failures"] == 0
        # the stock is topped up again in the background (low water is one segment under the target)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            avail = c.status()["models"][MODEL].get("masks_available") or 0
            if avail >= 800 - 128:
                break
            time.sleep(0.5)
        assert avail >= 800 - 128, avail
        print(f"\nplain defaults: prepare {prep_s:.1f}s (stock {r['stock_slots']} slots in {r['stock_seconds']}s), "
              f"first answer {first_s:.1f}s, stock topped up to {avail}")
    finally:
        c.close()
