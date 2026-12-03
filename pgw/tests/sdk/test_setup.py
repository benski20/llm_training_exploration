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


def test_scaler_never_restarts_for_the_same_plan_waits_for_the_segment_and_stops(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The restart of a factory costs its start (the pack check, the int8 head) and the segment in progress:
    never for the plan it already runs (31 CPUs lay out as 2 x 15 = 30 threads: once, not every cool-down), not
    while a segment is being made (it is committed first, bounded), and at most ``MAX_SCALE_STEPS`` times."""
    from dataclasses import replace

    from pgw.sdk import engine as E
    from pgw.sdk import sizing

    assert sizing.scale_step("plain", 1, 12, 31)[:3] == ("plain", 2, 15)
    assert sizing.scale_step("plain", 2, 15, 31) is None  # 30 of 31: the layout has nothing more
    assert sizing.scale_step("plain", 1, 31, 31) is None and sizing.scale_step("plain", 1, 31, 32)[:3] == (
        "plain", 2, 16)
    assert sizing.scale_step("plain", 1, 16, 17) is None  # 2 x 8 would be no more threads: no restart

    monkeypatch.setattr(E, "available_cpus", lambda: 31)
    monkeypatch.setattr("pgw.sdk.options.physical_cores", lambda: 31)  # the scaler counts cores, not hyperthreads
    eng, h, fst, replans = _engine(tmp_path)
    h.factory.plan = replace(h.factory.plan, threads=12)  # type: ignore[union-attr]
    monkeypatch.setattr(eng, "_factory_plan", lambda hh, scheme=None, workers=None, threads=None: replace(
        h.factory.plan, scheme=scheme, workers=workers, threads=threads))  # type: ignore[union-attr]
    monkeypatch.setattr(eng, "_write_status", lambda: None)
    clock = [1000.0]
    monkeypatch.setattr(E.time, "monotonic", lambda: clock[0])
    tracker = sizing.SupplyTracker(sustain_s=0.0)
    state: dict[str, Any] = {"cooldown_until": 0.0, "steps": 0, "exhausted": False}
    h.mask_waiters.append(object())  # type: ignore[arg-type]  # a request waits for masks: short on every tick

    async def tick(made: int = 0) -> None:
        clock[0] += 5.0
        fst["totals"]["fp/K32A12C27"]["slots"] += made
        await eng._supply_tick(h, tracker, state)

    try:
        # a segment is being made: the restart waits for its commit (the total of slots made moves)
        fst["in_progress"] = {"slots": 128, "started_at": 1.0}
        eng.call(tick())
        eng.call(tick())
        assert not replans and h.supply["scale_pending"] is True and state["steps"] == 0
        eng.call(tick(made=128))
        assert len(replans) == 1 and (replans[0].workers, replans[0].threads) == (2, 15) and state["steps"] == 1
        # still short after every cool-down: the same 2 x 15 again would be a restart for nothing
        for _ in range(6):
            clock[0] += 130.0
            eng.call(tick(made=128))
        assert len(replans) == 1 and state["exhausted"] is True
        # a factory that commits nothing (a first fill that is too slow) is scaled after the bounded wait
        state.update(exhausted=False, steps=0, cooldown_until=0.0)
        h.factory.plan = replace(h.factory.plan, workers=1, threads=12)  # type: ignore[union-attr]
        n = 0
        while len(replans) == 1 and n < 100:
            eng.call(tick())
            n += 1
        assert len(replans) == 2 and sizing.SCALE_DEFER_S <= 5.0 * n <= sizing.SCALE_DEFER_S + 10.0
        # the ceiling: never more than MAX_SCALE_STEPS restarts, whatever the plans
        state.update(exhausted=False, steps=sizing.MAX_SCALE_STEPS, cooldown_until=0.0)
        h.factory.plan = replace(h.factory.plan, workers=1, threads=12)  # type: ignore[union-attr]
        fst.pop("in_progress")
        eng.call(tick())
        assert len(replans) == 2 and state["exhausted"] is True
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
    assert "PGW_MASK_WORKERS=4" in warn and "pgw maskbox serve --api-key-file KEYFILE" in warn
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
    assert f"WARNING: {warn}" in text and "plan (pgw setup): plain, 1 x 3, target 2000 slots; about" in text
    sized = supply_lines("m", {}, {"plan": {"scheme": "plain", "workers": 1, "threads": 12, "target_slots": 829,
                                            "target_bytes": 829 * 19_220_480,
                                            "target_reason": "limited by memory: 61 GB RAM, 33 GB model"}})
    assert ("plan (pgw setup): plain, 1 x 12, target 829 slots (15.9 GB; limited by memory: 61 GB RAM, 33 GB "
            "model); about") in sized[0]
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
    r = _pgw(*args, "--verbose", env={"PGW_API_KEY": key})
    print("\n$ pgw setup --verbose --model " + MODEL + "\n" + r.stdout)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert key not in r.stdout + r.stderr and key.split("_", 2)[-1] not in r.stdout + r.stderr
    # the checks of the verbose view: placement, CPU, idle states, the performance profile
    for label in ("placement: round trip", "cpu: ", "idle states: CPU idle states", "profile: "):
        assert sum(ln.strip().startswith(label) for ln in r.stdout.splitlines()) == 1, (label, r.stdout)
    steps = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
    assert [s[:5] for s in steps] == [f"[{i}/6]" for i in range(1, 7)], r.stdout
    assert "machine:" in steps[0] and "CPU(s)" in steps[0] and "free disk" in steps[0]
    assert "round trip" in steps[1] and "download" in steps[1] and "Mbit/s" in steps[1]  # the provider's probe
    assert fp[:12] in steps[2] and "public data verified" in steps[2]
    assert "plain (made on this machine)" in steps[3] and "stock target" in steps[3]
    assert "mask slots ready" in steps[4] and "tokens/s sustained" in steps[5]
    assert "from pgw import OpenAI" in r.stdout and f'model="{MODEL}"' in r.stdout
    saved = json.loads((tmp_path / "state" / "setup.json").read_text())["models"][MODEL]
    assert saved["plan"]["scheme"] == "plain" and saved["stock_slots"] > 0 and saved["link"]["down_mbit"]
    assert saved["profile"]["name"] in ("same-zone", "standard") and saved["checks"]["placement"] == "same"

    # the default view: at most six short plain lines, the verdict last, then the three-line snippet; no machine
    # detail and no internal terms
    rd = _pgw(*args, env={"PGW_API_KEY": key})
    print("\n$ pgw setup --model " + MODEL + "\n" + rd.stdout)
    assert rd.returncode == 0, (rd.stdout + rd.stderr)[-3000:]
    body, _, code = rd.stdout.partition("\n\n")
    short = body.splitlines()
    assert 4 <= len(short) <= 6 and short[0].startswith("Machine: ") and short[1].startswith("Connection: ")
    assert short[-1].startswith("Ready. Expect about ") and short[-1].endswith(" tokens per second.")
    assert [ln.strip()[:4] for ln in code.strip().splitlines()] == ["from", "repl", "prin"]
    for word in ("lane", "spin", "pks", "slot", "schedule", "thread", "AMX", "idle", "[1/6]"):
        assert word not in rd.stdout, (word, rd.stdout)
    assert key not in rd.stdout + rd.stderr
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
    st = _pgw("status", "--verbose", *dirs)
    print("$ pgw status --verbose\n" + st.stdout)
    assert st.returncode == 0 and "slots in stock; method plain" in st.stdout and "plan (pgw setup): plain" in st.stdout
    assert "mask stock" in st.stdout and "profile: " in st.stdout and key not in st.stdout
    # the default view: three lines
    sd = _pgw("status", *dirs)
    print("$ pgw status\n" + sd.stdout)
    three = sd.stdout.strip().splitlines()
    assert sd.returncode == 0 and len(three) == 3, sd.stdout
    assert three[0].startswith("Speed: ") and three[1].startswith("Masks: ") and key not in sd.stdout
    assert three[2] == "Everything is healthy."


def test_setup_lines_for_a_fast_and_a_slow_link(provider: Provider, tmp_path: Path) -> None:
    """The same machine on a same-zone link and on a far one (link, machine, split and idle states injected): the
    profile is chosen only for the fast link, saved for the client, and the default lines stay short and plain."""
    from pgw.core.latency import IDLE_FIX, IdleStatus
    from pgw.modelpack import ModelPack
    from pgw.sdk import profile, sizing
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.setup import run_setup, saved_plan

    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    mach = sizing.MachineInfo(cpus=32, kernel="amx", mem_bytes=64 << 30, disk_free_bytes=200 << 30)
    split = profile.thread_split([(i, i + 16) for i in range(16)])
    out: dict[str, Any] = {}
    from pgw.core import nettune

    def ena(argv: Any) -> tuple[int, str]:  # an ENA card at its defaults, read with ethtool -c
        return 0, "Adaptive RX: on  TX: n/a\nrx-usecs:\t20\ntx-usecs:\t64\n"

    core = tmp_path / "core"
    core.mkdir()
    for k in ("busy_read", "busy_poll"):
        (core / k).write_text("0\n")
    fix = "run 'sudo pgw sdk hold-idle --install' once"
    for case, link, idle in (
            ("fast", sizing.LinkInfo(0.12, 9400.0, 9100.0), IdleStatus("held", "CPU idle states: can be held at 0")),
            ("fast-no-rights", sizing.LinkInfo(0.12, 9400.0, 9100.0), IdleStatus(
                "denied", "CPU idle states: not held (/dev/cpu_dma_latency: Permission denied)", IDLE_FIX)),
            ("slow", sizing.LinkInfo(18.3, 310.0, 42.0),
             IdleStatus("denied", "CPU idle states: not held (/dev/cpu_dma_latency: Permission denied)", IDLE_FIX))):
        net = (profile.net_settings(None, False, change=False) if case == "slow" else
               nettune.check(["ens5"], runner=ena, env={}, admin=case == "fast", proc_core=core,
                             which=lambda n: "/usr/sbin/ethtool", fix=fix))
        state = tmp_path / case / "state"
        opts = SDKOptions(cache_dir=tmp_path / case / "cache", state_dir=state, model_fingerprints={MODEL: fp},
                          usage_reports=False)
        short: list[str] = []
        full: list[str] = []
        rec = run_setup(MODEL, api_key=key, options=opts, say=short.append, detail=full.append, link=link,
                        machine=mach, split=split, idle=idle, net=net, zone_id="use1-az4")
        print(f"\n--- {case} link: pgw setup ---\n" + "\n".join(short))
        print(f"--- {case} link: pgw setup --verbose ---\n" + "\n".join(full))
        out[case] = (short, full, rec, saved_plan(state, MODEL))
        assert rec["summary"] == short and key not in "\n".join(short + full)
        assert len(short) <= 6 and short[-1].startswith("Ready. Expect about ")
    short, full, rec, saved = out["fast"]
    assert "same data centre. The fastest settings are on." in short[1] and not any("Warning" in x for x in short)
    text = "\n".join(full)
    assert "placement: round trip 0.12 ms: same data centre as the service (this machine: zone use1-az4)" in text
    assert "profile: same-zone server" in text and "12 thread(s) on CPUs 0-11,16-27" in text
    assert "decoding on CPUs 12-15,28-31" in text and "4000 us" in text
    # the factory's plan is the split's 12 cores, not every CPU: a single-thread process on each
    assert "12 worker(s) x 1 thread(s) (12 of 32 core(s) for masks); expected fill while idle about" in text
    assert "write rate under the mask stock not measured" in text
    assert saved["profile"]["name"] == "same-zone" and saved["profile"]["factory_threads"] == 12
    assert (saved["plan"]["workers"], saved["plan"]["threads"], saved["plan"]["decode_threads"]) == (12, 1, 12)
    assert saved["plan"]["layout_reason"] == "12 of 32 core(s) for masks" and saved["checks"] == {
        "placement": "same", "zone_id": "use1-az4", "idle_states": "held", "cpu_ok": True, "nic_coalesce": "on",
        "busy_poll": "on"}
    assert "      interrupt coalescing: can be turned off on ens5 (the client does it at start)" in full
    assert "      busy polling: can be set to 50 us (the client does it at start)" in full
    # in effect now or not, set by whom, and the way back: one line on the same-zone profile
    assert "      network settings: not applied on this machine" in full
    # the stock's size and what set it
    step4 = next(x for x in full if x.startswith("[4/6]"))
    assert f"stock target {saved['plan']['target_slots']} slots (" in step4
    assert saved["plan"]["target_reason"] in step4 and saved["plan"]["target_bytes"] > 0    # the same machine without the rights: two check lines with the exact fix; the default output is no longer
    short_nr, full_nr, _, saved_nr = out["fast-no-rights"]
    assert len(short_nr) == len(short) + 1 and sum(x.startswith("Warning: ") for x in short_nr) == 1  # idle states
    assert not any("coalescing" in x or "busy poll" in x for x in short + short_nr)
    assert ("      interrupt coalescing: on, each message waits for the card's timer (ens5: adaptive-rx on, rx-usecs "
            "20, tx-usecs 64; changing it needs root or CAP_NET_ADMIN). Fix: run 'sudo pgw sdk hold-idle --install' "
            "once") in full_nr
    assert ("      busy polling: off (net.core.busy_read 0, busy_poll 0; changing it needs root or CAP_NET_ADMIN). "
            "Fix: run 'sudo pgw sdk hold-idle --install' once") in full_nr
    assert (saved_nr["checks"]["nic_coalesce"], saved_nr["checks"]["busy_poll"]) == ("denied", "denied")
    short, full, rec, saved = out["slow"]
    assert short[1] == "Connection: 18.30 ms to the service."
    assert sum(x.startswith("Warning: this machine is far from the service") for x in short) == 1
    assert not any("idle" in x or "sleep" in x for x in short)  # only said where it matters: a same-zone link
    text = "\n".join(full)
    assert "placement: round trip 18.30 ms: this machine is not in the service's availability zone" in text
    assert "Fix: run this machine in the same region and availability zone" in text
    assert "profile: standard (round trip 18.30 ms is above 0.5 ms" in text
    assert "interrupt coalescing: not changed (set on the same-zone server profile only)" in text
    assert "busy polling: not changed (set on the same-zone server profile only)" in text
    assert "network settings:" not in text
    assert "Fix: run 'sudo pgw sdk hold-idle --install' once" in text
    assert saved["profile"] == {"name": "standard", "reason": "round trip 18.30 ms is above 0.5 ms"}
    assert (saved["plan"]["workers"], saved["plan"]["threads"]) == (25, 1)  # the standard rule: a process per core


def test_client_applies_the_same_zone_profile(provider: Provider, tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """A real client under the same-zone profile (forced: this machine is too small for the automatic choice):
    the answer is the same as without it, the reply polling and the idle-state hold are set, the mask factory's
    process is pinned to its own CPUs, and the status carries the profile."""
    from pgw import OpenAI
    from pgw.core import latency
    from pgw.modelpack import ModelPack
    from pgw.sdk import profile

    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2:
        pytest.skip("needs two CPUs and CPU affinity")
    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    ask = {"model": MODEL, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8, "temperature": 0}

    def answer(case: str, want: str | None = None) -> tuple[str, dict[str, Any], str | None]:
        profile._reset()
        monkeypatch.delenv("PGW_LANE_SPIN_AUTO_US", raising=False)
        client = OpenAI(api_key=key, cache_dir=tmp_path / case / "cache", state_dir=tmp_path / case / "state",
                        model_fingerprints={MODEL: fp}, timeout=900)
        try:
            text = client.chat.completions.create(**ask).choices[0].message.content
            pinned = None
            deadline = time.monotonic() + 60
            while (pinned is None or (want is not None and pinned != want)) and time.monotonic() < deadline:
                for d in Path("/proc").iterdir():  # the factory child of this process
                    try:
                        if d.name.isdigit() and b"pgw.sdk._factory_child" in (d / "cmdline").read_bytes() and \
                                f"PPid:\t{os.getpid()}\n" in (d / "status").read_text():
                            pinned = next(ln.split(":")[1].strip() for ln in (d / "status").read_text().splitlines()
                                          if ln.startswith("Cpus_allowed_list"))
                    except (OSError, StopIteration):
                        continue
                time.sleep(0.2)
            return text, dict(client.status()["models"][MODEL].get("profile") or {}), pinned
        finally:
            client.close()

    try:
        monkeypatch.setenv("PGW_PROFILE", "off")
        plain, rec0, cpus0 = answer("off")
        assert rec0["name"] == "standard" and "PGW_LANE_SPIN_AUTO_US" not in rec0
        assert os.environ.get("PGW_LANE_SPIN_AUTO_US") == "400"  # the standard value
        monkeypatch.setenv("PGW_PROFILE", "same-zone")
        profile._reset()
        split = profile.machine_split()
        text, rec, cpus = answer("on", latency.cpu_list(split.factory_cpus) if split.pinned else None)
        assert text == plain  # timing only: the same answer
        assert rec["name"] == "same-zone" and os.environ["PGW_LANE_SPIN_AUTO_US"] == "4000"
        assert rec["idle_states"] in ("held", "helper", "none", "denied", "unsupported")
        assert rec["factory_threads"] == split.factory_threads
        if split.pinned:
            assert cpus == latency.cpu_list(split.factory_cpus) and cpus != cpus0, (cpus, cpus0, split)
        print(f"\nprofile applied by the client: {rec}; factory child on CPUs {cpus} (without the profile: {cpus0})")
    finally:
        profile._reset()
        os.environ.pop("PGW_LANE_SPIN_AUTO_US", None)


def test_serve_command_answers_over_http(provider: Provider, tmp_path: Path) -> None:
    """``pgw sdk serve`` (what the AWS launch template runs as a service): the key from a file, the port opens
    when the model is ready, an OpenAI-style request is answered, and the key appears nowhere in its output."""
    import http.client
    import socket

    from pgw.modelpack import ModelPack

    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    key_file = tmp_path / "api-key"
    key_file.write_text(key + "\n")
    key_file.chmod(0o600)
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")])
    log = tmp_path / "serve.log"
    with log.open("w") as out:
        proc = subprocess.Popen([sys.executable, "-m", "pgw.cli", "sdk", "serve", "--model", MODEL, "--port",  # noqa: S603
                                 str(port), "--api-key-file", str(key_file), "--cache-dir", str(tmp_path / "cache"),
                                 "--state-dir", str(tmp_path / "state"), "--pin", f"{MODEL}={fp}"], env=env, stdout=out,
                                stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 600
        up = False
        while not up and time.monotonic() < deadline and proc.poll() is None:
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/healthz")
                up = c.getresponse().status == 200
                c.close()
            except OSError:
                time.sleep(0.5)
        assert up, log.read_text()[-3000:]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        body = {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8, "temperature": 0}
        c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = json.loads(r.read())
        c.close()
        assert r.status == 200, data
        assert data["model"] == MODEL and isinstance(data["choices"][0]["message"]["content"], str)
        assert data["usage"]["completion_tokens"] > 0
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
    text = log.read_text()
    assert key not in text and f"ready: http://127.0.0.1:{port}/v1" in text


def test_setup_expects_the_speed_of_the_awake_round_trip(provider: Provider, tmp_path: Path) -> None:
    """On a same-zone link the first round trip is measured with sleeping CPUs (0.38 ms on AWS, where `pgw setup`
    then printed 10.6 tokens/s for a machine that did 18). The setup measures again as the client will run, with
    the CPUs kept awake, and the expected speed uses that figure; when they cannot be kept awake the first
    measurement stands."""
    from pgw.core.latency import IDLE_FIX, IdleStatus
    from pgw.modelpack import ModelPack
    from pgw.sdk import profile, sizing
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.setup import run_setup

    with ModelPack.open(provider.pack_dir) as p:
        fp = p.fingerprint
    key = provider.new_key()
    mach = sizing.MachineInfo(cpus=32, kernel="amx", mem_bytes=64 << 30, disk_free_bytes=200 << 30)
    split = profile.thread_split([(i, i + 16) for i in range(16)])
    recs = {}
    for case, awake, idle in (
            ("awake", lambda: 0.11, IdleStatus("held", "CPU idle states: can be held at 0")),
            ("asleep", lambda: None,
             IdleStatus("denied", "CPU idle states: not held (/dev/cpu_dma_latency: Permission denied)", IDLE_FIX)),
            ("worse", lambda: 0.50, IdleStatus("held", "CPU idle states: can be held at 0"))):
        opts = SDKOptions(cache_dir=tmp_path / case / "cache", state_dir=tmp_path / case / "state",
                          model_fingerprints={MODEL: fp}, usage_reports=False)
        full: list[str] = []
        rec = run_setup(MODEL, api_key=key, options=opts, say=lambda _s: None, detail=full.append,
                        link=sizing.LinkInfo(0.38, 4020.0, 4960.0), machine=mach, split=split, idle=idle,
                        awake_rtt=awake)
        recs[case] = (rec, "\n".join(full))
    rec, text = recs["awake"]
    assert rec["link"]["rtt_ms"] == 0.11 and rec["link"]["first_rtt_ms"] == 0.38
    assert "round trip with the CPUs kept awake, as the client runs: 0.11 ms (first measurement 0.38 ms)" in text
    assert rec["profile"]["name"] == "same-zone" and "round trip 0.38 ms" in rec["profile"]["reason"]
    fast = rec["plan"]["sustained_tok_s"]
    for case in ("asleep", "worse"):  # nothing better measured: the first figure stands, and so does its speed
        rec, text = recs[case]
        assert rec["link"]["rtt_ms"] == 0.38 and "kept awake, as the client runs" not in text
        assert rec["plan"]["sustained_tok_s"] < fast
    # the tiny test model is not 7B; the ratio is what the awake round trip is worth at its trip count
    assert fast > 1.2 * recs["asleep"][0]["plan"]["sustained_tok_s"]
