"""``pgw setup`` and the automatic mask supply.

* Unit (no provider): the run-time scaler's tick with stand-in factory and runtime, :meth:`FactoryProcess.replan`
  with a stand-in child, the status view's supply lines, what ``setup.json`` gives a later client.
* End to end (a real provider on loopback, tiny model): the command line itself, twice (safe to run again), then a
  client that picks the saved plan up, answers, and shows the mask supply in ``status()`` and ``pgw status``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pgw.sdk.keys import SdkKey
from tests.sdk.conftest import MODEL, ROOT, Provider

pytestmark = pytest.mark.timeout(1800)


def _pgw(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), e.get("PYTHONPATH", "")])
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "pgw.cli", *args], env=e, capture_output=True, text=True,  # noqa: S603
                          timeout=1500, check=False)


# ---- unit ---------------------------------------------------------------------------------------------------------
def _engine(tmp_path: Path, **opts: Any) -> Any:
    from pgw.sdk.engine import Engine, ModelHandle
    from pgw.sdk.factory import FactoryPlan
    from pgw.sdk.options import SDKOptions

    key = SdkKey.new("live", "https://gpu.example.com", bytes(32 * [5]))
    eng = Engine(key, SDKOptions(cache_dir=tmp_path / "c", state_dir=tmp_path / "s", usage_reports=False, **opts))
    plan = FactoryPlan(model=MODEL, pack_path=tmp_path / "pack", ring="K32A12C27", state_dir=tmp_path / "f",
                       store_root=tmp_path / "masks", kek_file=tmp_path / "kek", counter_file=tmp_path / "ctr",
                       scheme="plain", check_field="p31", masked_head=True, workers=1, threads=1, nice=19,
                       target_slots=2000, low_water_slots=1872, segment_slots=128, first_segment_slots=32)
    fst: dict[str, Any] = {"totals": {"fp/K32A12C27": {"slots": 0}}, "throughput": {"fp/K32A12C27": 9.0}}
    replans: list[Any] = []

    def replan(p: Any) -> None:
        replans.append(p)
        fac.plan = p

    fac = SimpleNamespace(owner=True, plan=plan, state=lambda: dict(fst), replan=replan)
    h = ModelHandle(MODEL, state="ready")
    h.factory = fac  # type: ignore[assignment]
    rt = SimpleNamespace(started=True, stock=400, _available_slots=lambda: rt.stock)
    h.runtime = rt
    return eng, h, fst, replans


def test_scaler_gives_the_factory_every_cpu_and_logs_one_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    from pgw.sdk import engine as E
    from pgw.sdk import sizing

    monkeypatch.setattr(E, "available_cpus", lambda: 4)
    eng, h, fst, replans = _engine(tmp_path)
    monkeypatch.setattr(eng, "_factory_plan", lambda hh, scheme=None, workers=None, threads=None: SimpleNamespace(
        scheme=scheme, workers=workers, threads=threads, target_slots=2000, schedule="standard",
        factory_weights="pack"))
    monkeypatch.setattr(eng, "_write_status", lambda: None)
    clock = [1000.0]
    monkeypatch.setattr(E.time, "monotonic", lambda: clock[0])
    tracker = sizing.SupplyTracker()
    state: dict[str, Any] = {"cooldown_until": 0.0, "steps": 0, "exhausted": False}

    async def run(n: int) -> None:
        for _ in range(n):
            clock[0] += 5.0
            fst["totals"]["fp/K32A12C27"]["slots"] += 45  # 9 slots/s made
            h.runtime.stock = max(0, h.runtime.stock - 30)  # 15 slots/s used
            await eng._supply_tick(h, tracker, state)

    try:
        with caplog.at_level(logging.WARNING, logger="pgw.sdk.engine"):
            eng.call(run(4))
            assert not replans and h.supply["short"] is False  # not yet 20 s
            assert h.supply["production_slots_per_s"] == 9.0 and h.supply["demand_slots_per_s"] == 15.0
            eng.call(run(2))
            assert len(replans) == 1 and (replans[0].scheme, replans[0].workers, replans[0].threads) == ("plain", 1, 4)
            lines = [r.getMessage() for r in caplog.records if "mask factory scaled" in r.getMessage()]
            assert len(lines) == 1 and "exceeds supply" in lines[0] and "1 x 1 -> 1 x 4" in lines[0]
            assert h.supply["scale_steps"] == 1 and h.supply["threads"] == 4 and "1 x 4" in h.supply["last_scale"]
            # still short after the cool-down: nothing more to give on this machine (no assist): one line, the fix
            clock[0] += 130.0
            eng.call(run(8))
            assert len(replans) == 1
            end = [r.getMessage() for r in caplog.records if "nothing more to give" in r.getMessage()]
            assert len(end) == 1 and "pgw maskbox serve" in end[0] and "PGW_MASK_ASSIST=auto" in end[0]
            assert h.supply["short"] and h.supply["warning"].startswith("mask demand")
        pub = h.public()["mask_supply"]
        assert pub["stock_slots"] == h.runtime.stock and pub["scheme"] == "plain" and pub["workers"] == 1
    finally:
        eng.close()


def test_scaler_off_and_assist_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk import engine as E
    from pgw.sdk import sizing
    from pgw.sdk.setup import _save

    monkeypatch.setattr(E, "available_cpus", lambda: 4)
    # off: the warning is shown, the factory is left alone
    eng, h, _fst, replans = _engine(tmp_path / "a", mask_autoscale=False)
    monkeypatch.setattr(eng, "_write_status", lambda: None)
    tracker = sizing.SupplyTracker(sustain_s=0.0)
    h.mask_waiters.append(object())  # type: ignore[arg-type]
    try:
        eng.call(eng._supply_tick(h, tracker, {"cooldown_until": 0.0, "steps": 0, "exhausted": False}))
        assert h.supply["short"] and h.supply["warning"] and not replans
    finally:
        eng.close()
    # assist: a plain factory already on every CPU switches to pks-v3 only with mask_assist="auto" and a link that
    # `pgw setup` measured for this provider and found fast enough
    for assist, link, want in (("off", {"rtt_ms": 0.2, "down_mbit": 25000, "up_mbit": 25000}, None),
                               ("auto", {"rtt_ms": 0.2, "down_mbit": None, "up_mbit": None}, None),
                               ("auto", {"rtt_ms": 0.2, "down_mbit": 25000, "up_mbit": 25000}, "pks-v3")):
        root = tmp_path / f"b-{assist}-{link['down_mbit']}"
        eng, h, _fst, _replans = _engine(root, mask_assist=assist)
        h.factory.plan = h.factory.plan.__class__(**{**h.factory.plan.__dict__, "threads": 4})
        _save(root / "s", MODEL, {"service_url": "https://gpu.example.com", "link": link})
        big = [SimpleNamespace(id=SimpleNamespace(key=f"{i}.down"), out_features=3584, in_features=18944)
               for i in range(28)]
        h.runtime.pack = SimpleNamespace(linear_specs=lambda big=big: big)
        monkeypatch.setattr(sizing, "detect_machine", lambda *a: sizing.MachineInfo(4, "avx2"))
        monkeypatch.setattr(eng, "_factory_plan", lambda hh, scheme=None, workers=None, threads=None:
                            SimpleNamespace(scheme=scheme, workers=workers, threads=threads))
        try:
            got = eng._scaled_plan(h)
            assert (got[0].scheme if got else None) == want, (assist, link, got)
            if got:
                assert (got[0].workers, got[0].threads) == (4, 1) and "provider-assisted" in got[1]
        finally:
            eng.close()


def test_replan_restarts_the_child_with_the_new_plan(tmp_path: Path) -> None:
    from dataclasses import replace

    from pgw.sdk.factory import FactoryPlan, FactoryProcess

    plan = FactoryPlan(model="m", pack_path=tmp_path / "pack", ring="K32A12C27", state_dir=tmp_path / "f",
                       store_root=tmp_path / "masks", kek_file=tmp_path / "kek", counter_file=tmp_path / "ctr",
                       scheme="plain", check_field="p31", masked_head=False, workers=1, threads=1, nice=19,
                       target_slots=1000, low_water_slots=500, segment_slots=128, first_segment_slots=32)
    out = tmp_path / "seen"
    fp = FactoryProcess(plan, poll_s=0.1)
    fp.command = (sys.executable, "-c", "import os, time\n"
                  f"open({str(out)!r}, 'a').write(os.environ['PGW_FACTORY_CPU_THREADS'] + ' ' + "
                  "os.environ['OMP_NUM_THREADS'] + '\\n')\ntime.sleep(600)")
    fp.start()
    try:
        deadline = time.monotonic() + 20
        while not out.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pid = fp._proc.pid
        fp.replan(replace(plan, threads=4))
        while len(out.read_text().splitlines()) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert out.read_text().splitlines() == ["1 1", "4 4"]
        assert fp.running and fp._proc.pid != pid and fp.failures == 0 and fp.replans == 1
        st = fp.state()
        assert st["threads"] == 4 and st["replans"] == 1
    finally:
        fp.stop(timeout_s=5)


def test_status_lines_show_stock_rates_method_and_the_fix() -> None:
    from pgw.sdk.cli import supply_lines
    from pgw.sdk.sizing import supply_warning

    warn = supply_warning("plain", 9.0, 15.0, 4, 3)
    assert "PGW_MASK_THREADS=4" in warn and "pgw maskbox serve --api-key-file KEYFILE" in warn
    sup = {"scheme": "plain", "workers": 1, "threads": 3, "stock_slots": 120, "target_slots": 2000,
           "production_slots_per_s": 9.0, "demand_slots_per_s": 15.0, "segment_slots_per_s": 9.4, "short": True,
           "warning": warn, "updated_at": time.time(), "last_scale": "1 x 1 -> 1 x 3"}
    lines = supply_lines("m", {"mask_supply": sup}, {"plan": {"scheme": "plain", "workers": 1, "threads": 3,
                                                               "target_slots": 2000, "sustained_tok_s": 12.5,
                                                               "supply_slots_per_s": 23.4,
                                                               "demand_slots_per_s": 21.2, "keeps_up": True}})
    text = "\n".join(lines)
    assert "120 of 2000 slots in stock" in text and "method plain, 1 worker(s) x 3 thread(s)" in text
    assert "making 9.0 slots/s, demand 15.0 slots/s" in text and "scaled automatically: 1 x 1 -> 1 x 3" in text
    assert f"WARNING: {warn}" in text and "plan (pgw setup): plain, 1 x 3" in text
    old = supply_lines("m", {"mask_supply": {**sup, "updated_at": time.time() - 3600}})
    assert "no client running" in old[0] and not any(x.startswith("WARNING") for x in old)


# ---- end to end ---------------------------------------------------------------------------------------------------
def test_setup_command_end_to_end(provider: Provider, tmp_path: Path) -> None:
    from pgw import OpenAI
    from pgw.modelpack import ModelPack

    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    dirs = ["--cache-dir", str(tmp_path / "cache"), "--state-dir", str(tmp_path / "state")]
    args = ["setup", "--model", MODEL, "--pin", f"{MODEL}={fp}", *dirs]
    r = _pgw(*args, env={"PGW_API_KEY": key})
    print("\n$ pgw setup --model " + MODEL + "\n" + r.stdout)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert key not in r.stdout + r.stderr and key.split("_", 2)[-1] not in r.stdout + r.stderr
    steps = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    assert [s[:5] for s in steps] == [f"[{i}/6]" for i in range(1, 7)], r.stdout
    assert "machine:" in steps[0] and "CPU(s)" in steps[0] and "free disk" in steps[0]
    assert "round trip" in steps[1] and "download" in steps[1] and "Mbit/s" in steps[1]  # the provider's probe
    assert fp[:12] in steps[2] and "public data verified" in steps[2]
    assert "plain (made on this machine)" in steps[3] and "stock target" in steps[3]
    assert "mask slots ready" in steps[4] and "tokens/s sustained" in steps[5]
    # one line on the first-use setup time of the chosen model, after the link and before the long steps
    out_lines = r.stdout.splitlines()
    note = next(i for i, ln in enumerate(out_lines) if ln.startswith(f"      {MODEL}: first use:"))
    assert out_lines.index(steps[1]) < note < out_lines.index(steps[2])
    assert "from pgw import OpenAI" in r.stdout and f'model="{MODEL}"' in r.stdout and "pgw status" in r.stdout
    saved = json.loads((tmp_path / "state" / "setup.json").read_text())["models"][MODEL]
    assert saved["plan"]["scheme"] == "plain" and saved["stock_slots"] > 0 and saved["link"]["down_mbit"]
    assert key not in json.dumps(saved) and (tmp_path / "state" / "setup.json").stat().st_mode & 0o777 == 0o600

    # safe to run again: the same plan, the stock is already there (seconds, not a rebuild)
    t0 = time.monotonic()
    r2 = _pgw(*args, "--json", env={"PGW_API_KEY": key})
    assert r2.returncode == 0, (r2.stdout + r2.stderr)[-3000:]
    again = json.loads(r2.stdout)
    assert again["plan"]["scheme"] == "plain" and again["stock_slots"] >= saved["stock_slots"]
    assert again["plan"]["workers"] == saved["plan"]["workers"] and key not in r2.stdout + r2.stderr
    print(f"second run: {time.monotonic() - t0:.0f} s")

    # no key: a clear usage error, nothing printed that looks like one
    r3 = _pgw("setup", "--model", MODEL, *dirs)
    assert r3.returncode != 0 and "PGW_API_KEY" in r3.stderr

    # a later client needs no mask options: it takes the saved plan, answers, and reports its supply
    env_poll = os.environ.get("PGW_SDK_SUPPLY_POLL_S")
    os.environ["PGW_SDK_SUPPLY_POLL_S"] = "0.5"
    client = OpenAI(api_key=key, cache_dir=tmp_path / "cache", state_dir=tmp_path / "state",
                    model_fingerprints={MODEL: fp}, timeout=900)
    try:
        resp = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "Say hello."}],
                                              max_tokens=8, temperature=0)
        assert resp.usage.completion_tokens > 0 and isinstance(resp.choices[0].message.content, str)
        deadline = time.monotonic() + 30
        while "mask_supply" not in client.status()["models"][MODEL] and time.monotonic() < deadline:
            time.sleep(0.2)
        m = client.status()["models"][MODEL]
        sup, fac = m["mask_supply"], m["factory"]
        assert fac["scheme"] == "plain" and fac["workers"] == saved["plan"]["workers"]
        assert fac["threads"] == saved["plan"]["threads"] and fac["target_slots"] == saved["plan"]["target_slots"]
        assert sup["stock_slots"] > 0 and sup["target_slots"] == saved["plan"]["target_slots"]
        assert sup["scheme"] == "plain" and sup["short"] is False and sup["warning"] is None
    finally:
        client.close()
        if env_poll is None:
            os.environ.pop("PGW_SDK_SUPPLY_POLL_S", None)
        else:
            os.environ["PGW_SDK_SUPPLY_POLL_S"] = env_poll
    st = _pgw("status", *dirs)
    print("$ pgw status\n" + st.stdout)
    assert st.returncode == 0 and "slots in stock; method plain" in st.stdout and "plan (pgw setup): plain" in st.stdout
    assert "mask stock" in st.stdout and key not in st.stdout
