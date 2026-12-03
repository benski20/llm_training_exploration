"""The same-zone server performance profile (:mod:`pgw.sdk.profile`, :mod:`pgw.core.latency`): the choice from a
link test, the thread split, what the client applies at start, the provider's matching settings, the status and
setup views, and the OpenAI-compatible port. No provider and no network."""

from __future__ import annotations

import http.client
import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pgw.core import latency, nettune
from pgw.sdk import profile

SMT16 = [(i, i + 16) for i in range(16)]  # 16 cores, 32 vCPUs (the measured AWS client)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    for k in ("PGW_PROFILE", "PGW_IDLE_HOLD", "PGW_PIN", "PGW_LANE_SPIN_AUTO_US", "PGW_SERVICE_LANE_READ_SPIN_US"):
        monkeypatch.delenv(k, raising=False)
    profile._reset()
    yield
    profile._reset()
    os.environ.pop("PGW_LANE_SPIN_AUTO_US", None)
    os.environ.pop("PGW_SERVICE_LANE_READ_SPIN_US", None)


# ---- the choice ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("rtt", "down", "up", "cpus", "want"), [
    (0.12, 9000.0, 9000.0, 32, "same-zone"),  # the measured case
    (0.50, 1000.0, 1000.0, 8, "same-zone"),  # the thresholds themselves
    (0.30, None, None, 16, "same-zone"),  # the provider's throughput probe is off: the round trip decides
    (0.51, 9000.0, 9000.0, 32, "standard"),  # another zone
    (18.3, 300.0, 40.0, 32, "standard"),  # another region
    (0.12, 900.0, 9000.0, 32, "standard"),  # a slow path
    (0.03, 5000.0, 9000.0, 4, "standard"),  # a laptop-class machine next to a test service
    (0.12, 9000.0, 9000.0, 7, "standard"),
])
def test_choice_from_the_link_test(rtt: float, down: float | None, up: float | None, cpus: int, want: str) -> None:
    c = profile.choose_profile(rtt, down, up, cpus)
    assert c.name == want and c.reason
    assert c.same_zone is (want == "same-zone")


def test_choice_overrides() -> None:
    assert profile.choose_profile(0.1, 9000, 9000, 32, "off").name == "standard"
    assert profile.choose_profile(30.0, 10, 10, 2, "same-zone").name == "same-zone"
    assert profile.choose_profile(0.1, 9000, 9000, 32, "auto").name == "same-zone"


def test_placement_verdicts() -> None:
    assert profile.placement(0.12)[0] == "same" and profile.placement(0.5)[0] == "same"
    assert profile.placement(0.8)[0] == "near" and "zone IDs" in profile.placement(0.8)[1]
    assert profile.placement(1.2)[0] == "far" and profile.placement(18.0)[0] == "far"


# ---- the thread split ---------------------------------------------------------------------------------------------
def test_split_of_the_measured_client() -> None:
    sp = profile.thread_split(SMT16)
    assert sp.factory_threads == 12 and sp.cores == 16 and sp.pinned  # 12 threads, 4 physical cores kept
    assert sp.public()["factory_cpus"] == "0-11,16-27" and sp.public()["decode_cpus"] == "12-15,28-31"
    assert not set(sp.factory_cpus) & set(sp.decode_cpus)
    # every hyperthread of a decode core is kept away from the factory (the decode thread's sibling stays idle)
    for core in SMT16[12:]:
        assert set(core) <= set(sp.decode_cpus)


@pytest.mark.parametrize(("cores", "keep"), [(1, 0), (2, 1), (4, 2), (8, 3), (12, 4), (16, 4), (48, 4)])
def test_reserved_cores(cores: int, keep: int) -> None:
    assert profile.reserved_cores(cores) == keep
    sp = profile.thread_split([(i,) for i in range(cores)])
    assert sp.factory_threads == max(1, cores - keep) and len(sp.decode_cpus) == keep


def test_split_under_a_cpu_quota_pins_nothing() -> None:
    sp = profile.thread_split(SMT16, quota_cpus=8)  # 8 of 32 CPUs' time: 4 cores' worth
    assert not sp.pinned and sp.factory_cpus == () and sp.factory_threads == 2


def test_machine_sizes() -> None:
    assert profile.cpus_needed(12) == 32 and profile.cpus_needed(12, smt=1) == 16
    assert profile.aws_size_for(32) == "c7i.8xlarge" and profile.aws_size_for(20) == "c7i.8xlarge"
    assert profile.aws_size_for(16) == "c7i.4xlarge" and profile.aws_size_for(10**6) == "c7i.48xlarge"


def test_cpu_lists_and_cores(tmp_path: Path) -> None:
    assert latency.cpu_list([0, 1, 2, 8, 10, 11]) == "0-2,8,10-11" and latency.cpu_list([]) == ""
    assert latency.parse_cpu_list("0-2, 8,x,5-3") == (0, 1, 2, 8)
    for c, sib in ((0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")):
        d = tmp_path / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(sib + "\n")
    assert latency.cpu_cores([0, 1, 2, 3], tmp_path) == [(0, 2), (1, 3)]
    assert latency.cpu_cores([0, 1, 3], tmp_path) == [(0,), (1, 3)]  # only the CPUs this process may use
    assert latency.cpu_cores([5, 6], tmp_path) == [(5,), (6,)]  # no topology: every CPU its own core


# ---- CPU idle states ----------------------------------------------------------------------------------------------
def test_idle_hold_states(tmp_path: Path) -> None:
    dev, sysfs, pid = tmp_path / "cpu_dma_latency", tmp_path / "sys", tmp_path / "idle-hold.pid"
    st = latency.idle_states(dev, sys_cpu=sysfs, pid_file=pid)
    assert st.state == "unsupported" and not st.ok and not st.fix
    dev.write_bytes(b"")
    st = latency.hold_idle_states(dev, sys_cpu=sysfs, pid_file=pid)
    assert st.state == "held" and st.ok and dev.read_bytes() == b"\0\0\0\0"  # a 32-bit zero, kept open
    assert latency.hold_idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "held"  # idempotent
    latency.release_idle_states()
    if os.geteuid() == 0:
        return  # root opens anything: the refusals below cannot be provoked
    dev.chmod(0o000)
    assert latency.idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "none"  # no deep idle state exposed
    (sysfs / "cpu0" / "cpuidle" / "state1").mkdir(parents=True)
    st = latency.idle_states(dev, sys_cpu=sysfs, pid_file=pid)
    assert st.state == "denied" and "sudo pgw sdk hold-idle" in st.fix and "Fix: " in st.line()
    pid.write_text(f"{os.getpid()}\n")
    assert latency.idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "helper"  # the root helper holds it


def test_idle_states_denied_as_root_is_simulated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dev, sysfs, pid = tmp_path / "cpu_dma_latency", tmp_path / "sys", tmp_path / "idle-hold.pid"
    dev.write_bytes(b"")

    def refuse(_dev: Path) -> int:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(latency, "_open_hold", refuse)
    assert latency.idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "none"
    (sysfs / "cpu0" / "cpuidle" / "state1").mkdir(parents=True)
    st = latency.hold_idle_states(dev, sys_cpu=sysfs, pid_file=pid)
    assert st.state == "denied" and "Permission denied" in st.detail and "sudo pgw sdk hold-idle" in st.fix
    pid.write_text(f"{os.getpid()}\n")
    assert latency.hold_idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "helper"
    pid.write_text("999999999\n")
    assert latency.hold_idle_states(dev, sys_cpu=sysfs, pid_file=pid).state == "denied"


# ---- what the client applies --------------------------------------------------------------------------------------
URL = "https://gpu.example.com"


RESTORED: list[int] = []


def _setup_file(state: Path, name: str, model: str = "m", url: str = URL) -> None:
    state.mkdir(parents=True, exist_ok=True)
    rec = {"service_url": url, "profile": {"name": name, "reason": "round trip 0.12 ms, 32 CPUs"}}
    (state / "setup.json").write_text(json.dumps({"version": 1, "models": {model: rec}}))


def _fake_machine(monkeypatch: pytest.MonkeyPatch, state: str = "held", fix: str = "") -> None:
    monkeypatch.setattr(profile, "machine_split", lambda refresh=False: profile.thread_split(SMT16))
    monkeypatch.setattr(latency, "hold_idle_states", lambda: latency.IdleStatus(state, f"CPU idle states: {state}", fix))
    net = "denied" if state == "denied" else "set"
    nfix = "run 'sudo pgw sdk hold-idle --install' once" if net == "denied" else ""
    monkeypatch.setattr(profile, "net_settings", lambda url, same_zone, change: (
        nettune.NetStatus("interrupt coalescing", net, "x", nfix, active=net == "set"),
        nettune.NetStatus("busy polling", net, "y", nfix, active=net == "set")))
    monkeypatch.setattr(nettune, "release", lambda: RESTORED.append(1) or [])
    monkeypatch.setattr(nettune, "owner_line", lambda co, bp: "network settings: owner line")


def test_apply_same_zone_sets_everything_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    _setup_file(tmp_path, "same-zone")
    _fake_machine(monkeypatch)
    with caplog.at_level(logging.INFO, logger="pgw.sdk.profile"):
        rec = profile.apply(tmp_path, "m", URL)
        again = profile.apply(tmp_path, "m", URL)
    assert rec is again and rec["name"] == "same-zone" and rec["idle_states"] == "held"
    assert os.environ["PGW_LANE_SPIN_AUTO_US"] == "4000" and rec["lane_spin_auto_us"] == "4000"
    assert rec["factory_threads"] == 12 and rec["factory_cpus"] == "0-11,16-27" and rec["decode_cpus"] == "12-15,28-31"
    assert "PGW_TRIP_SPLIT" not in os.environ
    msgs = [r.getMessage() for r in caplog.records]
    # one line each: the profile, the thread split, the polling, the idle states, the network card, busy polling,
    # and who holds the network settings
    assert len(msgs) == 7
    assert "same-zone server" in msgs[0] and "12 mask factory thread(s) on CPUs 0-11,16-27" in msgs[1]
    assert "4000 us" in msgs[2] and "CPU idle states" in msgs[3]
    assert "interrupt coalescing: " in msgs[4] and "busy polling: " in msgs[5] and "owner line" in msgs[6]
    assert (rec["nic_coalesce"], rec["busy_poll"]) == ("set", "set") and "net_fix" not in rec
    assert rec["net"] == "applied"
    # the factory is pinned while its threads fit on its own CPUs (24 here); never onto the decode CPUs
    assert profile.factory_cpus(12) == profile.thread_split(SMT16).factory_cpus
    assert len(profile.factory_cpus(24)) == 24 and profile.factory_cpus(25) == ()
    monkeypatch.setenv("PGW_PIN", "0")
    assert profile.factory_cpus(12) == ()


def test_apply_keeps_what_the_environment_sets_and_reports_a_refused_hold(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _setup_file(tmp_path, "same-zone")
    _fake_machine(monkeypatch, "denied", latency.IDLE_FIX)
    monkeypatch.setenv("PGW_LANE_SPIN_AUTO_US", "700")
    with caplog.at_level(logging.INFO, logger="pgw.sdk.profile"):
        rec = profile.apply(tmp_path, "m", URL)
    assert os.environ["PGW_LANE_SPIN_AUTO_US"] == "700" and rec["lane_spin_auto_us"] == "700"
    assert rec["idle_states"] == "denied" and "sudo pgw sdk hold-idle" in rec["idle_fix"]
    warn = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warn) == 3 and all("Fix: " in w.getMessage() for w in warn)  # each said once, with the fix
    assert rec["nic_coalesce"] == "denied" and rec["net_fix"] == "run 'sudo pgw sdk hold-idle --install' once"
    assert rec["net"] == "not applied"


def test_one_network_setting_in_effect_is_enough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 caplog: pytest.LogCaptureFixture) -> None:
    """Live finding: either setting alone gives the whole gain. The one that is not permitted is said, not warned
    about, and nothing asks for the helper."""
    _setup_file(tmp_path, "same-zone")
    _fake_machine(monkeypatch)
    fix = "run 'sudo pgw sdk hold-idle --install' once"
    monkeypatch.setattr(profile, "net_settings", lambda url, same_zone, change: (
        nettune.NetStatus("interrupt coalescing", "denied", "on", fix),
        nettune.NetStatus("busy polling", "on", "sockets poll up to 50 us", active=True)))
    with caplog.at_level(logging.INFO, logger="pgw.sdk.profile"):
        rec = profile.apply(tmp_path, "m", URL)
    assert rec["net"] == "applied" and "net_fix" not in rec and rec["nic_coalesce"] == "denied"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_setup_measured_choice_applies_before_it_is_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    """``pgw setup`` starts clients itself (downloads, first stock) before its record is saved: they run with the
    profile it has just measured, not with "standard (pgw setup has not measured this link)"."""
    _fake_machine(monkeypatch)
    assert profile.saved_choice(tmp_path, "m", URL).reason == "pgw setup has not measured this link"
    profile.use_measured(profile.choose_profile(0.12, 9400.0, 9100.0, 32))
    with caplog.at_level(logging.INFO, logger="pgw.sdk.profile"):
        rec = profile.apply(tmp_path, "m", URL)
    assert rec["name"] == "same-zone" and rec["reason"] == "round trip 0.12 ms, 32 CPUs"
    assert not any("has not measured" in r.getMessage() for r in caplog.records)
    profile._reset()
    profile.use_measured(profile.choose_profile(18.3, 310.0, 42.0, 32))
    assert profile.apply(tmp_path, "m", URL) == {"name": "standard", "reason": "round trip 18.30 ms is above 0.5 ms"}
    profile._reset()
    monkeypatch.setenv("PGW_PROFILE", "off")  # the switch still wins
    profile.use_measured(profile.choose_profile(0.12, 9400.0, 9100.0, 32))
    assert profile.apply(tmp_path, "m", URL)["name"] == "standard"
    profile.use_measured(None)


@pytest.mark.parametrize("case", ["standard", "no-setup", "other-provider", "off"])
def test_apply_leaves_a_slow_link_or_laptop_alone(case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    hold = []
    monkeypatch.setattr(latency, "hold_idle_states", lambda: hold.append(1))
    if case == "standard":
        _setup_file(tmp_path, "standard")
    elif case == "other-provider":
        _setup_file(tmp_path, "same-zone", url="https://other.example.com")
    elif case == "off":
        _setup_file(tmp_path, "same-zone")
        monkeypatch.setenv("PGW_PROFILE", "off")
    del RESTORED[:]
    rec = profile.apply(tmp_path, "m", URL)
    assert rec["name"] == "standard" and "factory_threads" not in rec and "nic_coalesce" not in rec
    assert RESTORED == ([1] if case == "off" else [])  # turned off: the recorded network settings are put back
    assert "PGW_LANE_SPIN_AUTO_US" not in os.environ and not hold and profile.factory_cpus(1) == ()


def test_forced_profile_and_idle_hold_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    monkeypatch.setenv("PGW_PROFILE", "same-zone")
    monkeypatch.setenv("PGW_IDLE_HOLD", "0")
    rec = profile.apply(tmp_path, "m", URL)  # no setup.json at all
    assert rec["name"] == "same-zone" and rec["idle_states"] == "off" and os.environ["PGW_LANE_SPIN_AUTO_US"] == "4000"


def test_factory_child_gets_its_cpus(tmp_path: Path) -> None:
    from pgw.sdk import _factory_child
    from pgw.sdk.factory import FactoryPlan, _child_env

    plan = FactoryPlan(model="m", pack_path=tmp_path / "pack", ring="K32A12C27", state_dir=tmp_path / "f",
                       store_root=tmp_path / "masks", kek_file=tmp_path / "kek", counter_file=tmp_path / "ctr",
                       scheme="plain", check_field="p31", masked_head=True, workers=1, threads=12, nice=19,
                       target_slots=2000, low_water_slots=1872, segment_slots=128, first_segment_slots=32,
                       cpus=profile.thread_split(SMT16).factory_cpus)
    env = _child_env(plan)
    assert env["PGW_SDK_FACTORY_CPUS"] == "0-11,16-27" and env["PGW_FACTORY_CPU_THREADS"] == "12"
    assert "PGW_SDK_FACTORY_CPUS" not in _child_env(FactoryPlan(**{**plan.__dict__, "cpus": ()}))
    if hasattr(os, "sched_setaffinity"):
        before = os.sched_getaffinity(0)
        one = min(before)
        try:
            _factory_child._pin(str(one))
            assert os.sched_getaffinity(0) == {one}
            _factory_child._pin("60000-60001")  # CPUs this machine does not have: left where it is
            assert os.sched_getaffinity(0) == {one}
        finally:
            os.sched_setaffinity(0, before)


def test_plan_uses_the_split_budget_and_names_a_machine() -> None:
    from pgw.sdk import sizing

    link = sizing.LinkInfo(0.12, 9000.0, 9000.0)
    mach = sizing.MachineInfo(cpus=32, kernel="amx", mem_bytes=64 << 30, disk_free_bytes=500 << 30)
    plan = sizing.plan_masks(sizing.REF_7B, mach, link, threads_budget=12, per_core=True)
    assert (plan.workers, plan.threads) == (12, 1) and plan.keeps_up  # a single-thread process on each core
    assert plan.supply_slots_per_s == pytest.approx(255.4, abs=0.1)  # 12 x 24.75 x 0.86
    # 7B with speculation needs about 50 slots/s: 12 cores cover it, the 2 cores of a 4-core machine do not,
    # and the fix names a machine size instead of "every CPU"
    spec = sizing.plan_masks(sizing.REF_7B, mach, link, rows=4, tau=2.8, threads_budget=12, per_core=True)
    assert 40 < spec.demand_slots_per_s < 60 and spec.keeps_up
    small = sizing.plan_masks(sizing.REF_7B, sizing.MachineInfo(cpus=8, kernel="amx"), link, rows=4, tau=2.8,
                              threads_budget=2, per_core=True, cpus_for=lambda t: profile.cpus_needed(t, 2))
    assert not small.keeps_up
    warn = next(w for w in small.warnings if w.startswith("mask demand"))
    assert "PGW_MASK_THREADS" not in warn and "run on a machine with about" in warn
    # without the profile nothing changes
    free = sizing.plan_masks(sizing.REF_7B, mach, link, per_core=True)
    assert free.workers * free.threads == 28 and "30 of 32 core(s) for masks" in free.layout_reason


# ---- the provider -------------------------------------------------------------------------------------------------
def test_provider_latency_profile(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    from pgw.core import cpus
    from pgw.service import server

    held: list[int] = []

    def hold() -> latency.IdleStatus:
        held.append(1)
        return latency.IdleStatus("denied", "CPU idle states: not held", latency.IDLE_FIX)

    monkeypatch.setattr(latency, "hold_idle_states", hold)
    monkeypatch.setattr(cpus, "available_cpus", lambda: 48)
    net: list[Any] = []
    restored: list[int] = []

    rights = {"coalesce": True, "busy": False}

    def net_apply(devs: Any, holder: str = "", fix: str = "") -> Any:
        net.append((holder, fix))
        co = (nettune.NetStatus("interrupt coalescing", "set", "off on ens5", active=True) if rights["coalesce"] else
              nettune.NetStatus("interrupt coalescing", "denied", "on (ens5: adaptive-rx on)", fix))
        bp = (nettune.NetStatus("busy polling", "set", "sockets poll up to 50 us", active=True) if rights["busy"] else
              nettune.NetStatus("busy polling", "denied", "off (net.core.busy_read 0, busy_poll 0)", fix))
        return co, bp

    monkeypatch.setattr(nettune, "route_devices", lambda addr: ["ens5"])
    monkeypatch.setattr(nettune, "apply", net_apply)
    monkeypatch.setattr(nettune, "check", lambda devs: net_apply(devs))
    monkeypatch.setattr(nettune, "holders", lambda: [nettune.Holder(812, "helper")])
    monkeypatch.setattr(nettune, "release", lambda: restored.append(1) or [])

    def s(profile_: str, lane: str = "tcp") -> Any:
        return SimpleNamespace(latency_profile=profile_, lane=lane)

    assert server.apply_latency_profile(s("auto", "off")) == {"applied": False, "reason": "no lane is configured"}
    assert server.apply_latency_profile(s("off"))["applied"] is False
    assert "PGW_SERVICE_LANE_READ_SPIN_US" not in os.environ and not held and not net
    assert restored == [1]  # 'off' puts back what an earlier start changed; 'auto' on a host without a lane does not
    with caplog.at_level(logging.INFO, logger="pgw.service.server"):
        out = server.apply_latency_profile(s("auto"))
    assert out == {"applied": True, "read_spin_us": "1000", "idle_states": "denied", "nic_coalesce": "set",
                   "busy_poll": "denied", "network": "applied"} and held == [1]
    assert net[-1][0] == "service"  # the service is a holder of what it set
    assert os.environ["PGW_SERVICE_LANE_READ_SPIN_US"] == "1000"
    msgs = [r.getMessage() for r in caplog.records]
    warn = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # one of the two network settings is in effect, which is enough: only the idle states are warned about
    assert len(warn) == 1 and "CPU idle states" in warn[0]
    assert sum("interrupt coalescing: off on ens5" in m for m in msgs) == 1
    assert sum("busy polling: off" in m and "not needed: the other network setting is in effect" in m
               for m in msgs) == 1
    os.environ["PGW_SERVICE_LANE_READ_SPIN_US"] = "250"  # an operator's value wins
    assert server.apply_latency_profile(s("on", "off"))["read_spin_us"] == "250"
    os.environ.pop("PGW_SERVICE_LANE_READ_SPIN_US")


def test_provider_with_4_cpus_and_without_root(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
                                               ) -> None:
    """The live case (g6e.xlarge, 4 vCPUs, the service as uid 10001): only the lane's read poll waits for spare
    cores. The idle-state hold and the network settings are tried on any host; when the service may not set them
    it says so once, with the one root command, and ``/readyz`` shows it."""
    from pgw.core import cpus
    from pgw.service import server

    monkeypatch.setattr(cpus, "available_cpus", lambda: 4)
    monkeypatch.setattr(latency, "hold_idle_states",
                        lambda: latency.IdleStatus("helper", "CPU idle states: held at 0 by the helper"))
    monkeypatch.setattr(nettune, "route_devices", lambda addr: ["ens5"])
    monkeypatch.setattr(nettune, "holders", lambda: [])
    fix_seen: list[str] = []
    on = {"v": False}

    def statuses(fix: str = "") -> Any:
        if on["v"]:  # after the operator ran the root command
            return (nettune.NetStatus("interrupt coalescing", "on", "off on ens5", active=True),
                    nettune.NetStatus("busy polling", "on", "sockets poll up to 50 us", active=True))
        return (nettune.NetStatus("interrupt coalescing", "denied", "on (ens5: adaptive-rx on, rx-usecs 20)", fix),
                nettune.NetStatus("busy polling", "denied", "off (net.core.busy_read 0, busy_poll 0)", fix))

    def net_apply(devs: Any, holder: str = "", fix: str = "") -> Any:
        fix_seen.append(fix)
        return statuses(fix)

    monkeypatch.setattr(nettune, "apply", net_apply)
    monkeypatch.setattr(nettune, "check", lambda devs: statuses())
    s = SimpleNamespace(latency_profile="auto", lane="tcp")
    with caplog.at_level(logging.INFO, logger="pgw.service.server"):
        out = server.apply_latency_profile(s)
    assert out == {"applied": True, "read_spin_us": None, "idle_states": "helper", "nic_coalesce": "denied",
                   "busy_poll": "denied", "network": "not applied", "network_fix": "sudo pgw sdk hold-idle --install"}
    assert "PGW_SERVICE_LANE_READ_SPIN_US" not in os.environ  # the poll needs spare cores: not on 4 CPUs
    assert fix_seen == ["run 'sudo pgw sdk hold-idle --install' once as root on this host"]
    msgs = [r.getMessage() for r in caplog.records]
    assert not any("not applied (4 CPU(s)" in m for m in msgs)
    assert sum("4 CPU(s) is fewer than the 8 the poll needs" in m for m in msgs) == 1
    warn = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warn) == 1  # one clear line: what is not applied, why, and the one command
    assert warn[0].startswith("latency profile: network settings NOT applied: this service (uid ")
    assert "adaptive-rx on" in warn[0] and "net.core.busy_read 0" in warn[0]
    assert "Run once as root on this host: sudo pgw sdk hold-idle --install" in warn[0]
    # /readyz: not applied, with the command; after the operator ran it (no restart), applied
    ready = server.latency_state()
    assert ready["network"] == "not applied" and ready["network_fix"] == "sudo pgw sdk hold-idle --install"
    assert (ready["nic_coalesce"], ready["busy_poll"]) == ("not applied", "not applied")
    on["v"] = True
    assert server.latency_state()["network"] == "not applied"  # read again at most every 30 s
    server._latency_live.clear()
    ready = server.latency_state()
    assert ready["network"] == "applied" and ready["network_fix"] is None and ready["read_spin_us"] is None
    assert (ready["nic_coalesce"], ready["busy_poll"]) == ("applied", "applied")
    # 'on' forces the poll on a small host too
    assert server.apply_latency_profile(SimpleNamespace(latency_profile="on", lane="tcp"))["read_spin_us"] == "1000"
    server._latency_state.clear()


def test_provider_setting_default_and_values() -> None:
    from pgw.service.config import ServiceSettings

    assert ServiceSettings.model_fields["latency_profile"].default == "auto"
    assert set(ServiceSettings.model_fields["latency_profile"].annotation.__args__) == {"auto", "on", "off"}


# ---- the status view ----------------------------------------------------------------------------------------------
def _rep(m: dict[str, Any], rec: dict[str, Any] | None = None, **session: Any) -> dict[str, Any]:
    return {"cache_dir": "c", "state_dir": "s", "setup": {"m": rec} if rec else {},
            "sessions": [{"key_id": "k", "status": {"models": {"m": m}}, **session}]}


def test_status_default_view_is_three_lines() -> None:
    from pgw.sdk.cli import status_summary

    sup = {"stock_slots": 2700, "target_slots": 4000, "updated_at": time.time(), "warning": None}
    rec = {"plan": {"sustained_tok_s": 16.9}, "answer_slots": 528}
    m = {"state": "ready", "mask_supply": sup, "speed": {"tokens_per_s": 13.9, "at": time.time() - 30}}
    assert status_summary(_rep(m, rec)) == ["Speed: 13.9 tokens per second (last answer, 30 s ago).",
                                             "Masks: enough for about 5 answers.", "Everything is healthy."]
    quiet = status_summary(_rep({"state": "ready", "mask_supply": sup}, rec))
    assert quiet[0] == "Speed: about 16.9 tokens per second expected (no answer yet)."
    # exactly one thing to fix, in plain words
    short = status_summary(_rep({**m, "mask_supply": {**sup, "stock_slots": 100, "warning": "mask demand ..."}}, rec))
    assert len(short) == 3 and short[1].startswith("Masks: not enough") and short[2].startswith("Fix: answers wait")
    idle = status_summary(_rep({**m, "profile": {"name": "same-zone", "idle_states": "denied"}}, rec))
    assert idle[2] == "Fix: run 'sudo pgw sdk hold-idle --install' once to make answers faster."
    netfix = status_summary(_rep({**m, "profile": {"name": "same-zone", "idle_states": "none", "net_fix": "x"}}, rec))
    assert netfix == idle  # the same one line when only the network settings are missing
    halted = status_summary(_rep(m, rec, integrity_halts={"m": {"halted": True, "reason": "x"}}))
    assert "pgw sdk clear-halt --model m" in halted[2]
    assert status_summary(_rep({**m, "error": "the provider refused the key"}, rec))[2].startswith("Problem: ")
    for lines in (short, idle, halted, quiet):
        for word in ("lane", "spin", "pks", "slot", "schedule"):
            assert not any(word in ln for ln in lines)
    assert status_summary({"sessions": []}) == ["Not set up yet. Run: pgw setup --model MODEL"]
    assert len(status_summary({"sessions": [], "setup": {"m": rec}})) == 3


def test_status_verbose_profile_line() -> None:
    from pgw.sdk.cli import profile_lines

    prof = {"name": "same-zone", **profile.thread_split(SMT16).public(), "lane_spin_auto_us": "4000",
            "idle_states": "denied", "idle_fix": latency.IDLE_FIX, "nic_coalesce": "denied", "busy_poll": "set",
            "net_fix": "run 'sudo pgw sdk hold-idle --install' once"}
    lines = profile_lines({"profile": prof})
    assert "interrupt coalescing denied; busy polling set" in lines[0] and len(lines) == 3
    assert lines[2].endswith("Fix: run 'sudo pgw sdk hold-idle --install' once")
    assert lines[0].startswith("profile: same-zone server (applied): mask factory 12 thread(s) on CPUs 0-11,16-27")
    assert "4000 us" in lines[0] and "idle states denied" in lines[0] and lines[1].startswith("WARNING: ")
    assert profile_lines({}, {"profile": {"name": "standard", "reason": "round trip 18.30 ms is above 0.5 ms"}}) == [
        "profile: standard (round trip 18.30 ms is above 0.5 ms)"]
    assert profile_lines({}) == []


def test_idle_unit_text() -> None:
    from pgw.sdk.cli import idle_unit_text

    unit = idle_unit_text("/opt/pgw/bin/python")
    assert "ExecStart=/opt/pgw/bin/python -m pgw.cli sdk hold-idle\n" in unit and "WantedBy=multi-user.target" in unit


# ---- the OpenAI-compatible port -----------------------------------------------------------------------------------
class _FakeClient:
    def __init__(self) -> None:
        self.seen: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: {"object": "list", "data": [{"id": "m"}]})

    def _create(self, **kw: Any) -> Any:
        self.seen.append(kw)
        if kw.get("model") == "missing":
            from pgw.sdk.errors import NotFoundError

            raise NotFoundError("model 'missing' is not supported")
        if kw.get("stream"):
            return iter([{"choices": [{"delta": {"content": t}}]} for t in ("Hel", "lo")])
        return {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}


def _call(port: int, method: str, path: str, body: Any = None, token: str | None = None) -> tuple[int, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_openai_compatible_port() -> None:
    from pgw.sdk.serve import make_server

    client = _FakeClient()
    srv = make_server(client, "127.0.0.1", 0, model="m", token="secret-token")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert _call(port, "GET", "/healthz") == (200, b'{"status": "ok"}')  # liveness only: it needs no token
        msgs = [{"role": "user", "content": "hi"}]
        assert _call(port, "POST", "/v1/chat/completions", {"messages": msgs})[0] == 401  # the token is required
        assert _call(port, "GET", "/v1/models")[0] == 401 and not client.seen
        st, raw = _call(port, "POST", "/v1/chat/completions", {"messages": msgs}, "secret-token")
        assert st == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "Hello"
        assert client.seen[-1] == {"messages": msgs, "model": "m"}  # the default model is filled in
        st, raw = _call(port, "POST", "/v1/chat/completions", {"messages": msgs, "stream": True}, "secret-token")
        events = [ln[6:] for ln in raw.decode().splitlines() if ln.startswith("data: ")]
        assert st == 200 and events[-1] == "[DONE]"
        assert "".join(json.loads(e)["choices"][0]["delta"]["content"] for e in events[:-1]) == "Hello"
        st, raw = _call(port, "POST", "/v1/chat/completions", {"model": "missing", "messages": msgs}, "secret-token")
        assert st == 404 and "not supported" in json.loads(raw)["error"]["message"]
        assert _call(port, "POST", "/v1/chat/completions", [1], "secret-token")[0] == 400
        assert _call(port, "POST", "/v1/other", {}, "secret-token")[0] == 404
        assert _call(port, "GET", "/v1/models", token="secret-token")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
