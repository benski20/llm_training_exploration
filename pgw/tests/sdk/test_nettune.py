"""The network settings of the low-latency profiles (:mod:`pgw.core.nettune`): which network card, the ``ethtool``
commands, busy polling, the check lines with and without the rights, and the way back. Nothing here needs root or
touches this machine: the commands go to a fake runner and the kernel files are in a temporary directory."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pgw.core import nettune

ENA = """Coalesce parameters for ens5:
Adaptive RX: on  TX: n/a
stats-block-usecs:\tn/a
rx-usecs:\t20
rx-frames:\tn/a
tx-usecs:\t64
tx-frames:\tn/a
"""
ROUTE = ("Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n"
         "ens5\t00000000\t0100000A\t0003\t0\t0\t100\t00000000\t0\t0\t0\n"
         "ens5\t0000000A\t00000000\t0001\t0\t0\t100\t00F0FFFF\t0\t0\t0\n"
         "ens6\t00000000\t0101000A\t0003\t0\t0\t200\t00000000\t0\t0\t0\n")


class Card:
    """A fake ``ethtool`` / ``ip``: one coalescing state per device; ``refuse`` names options the driver rejects."""

    def __init__(self, devs: Sequence[str] = ("ens5",), refuse: Sequence[str] = (), route: str = "") -> None:
        self.state = {d: {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"} for d in devs}
        self.refuse, self.route, self.calls = set(refuse), route, []

    def __call__(self, argv: Sequence[str]) -> tuple[int, str]:
        self.calls.append(list(argv))
        if argv[0] == "ip":
            return (0, self.route) if self.route else (2, "RTNETLINK answers: Network is unreachable")
        dev = argv[2]
        if dev not in self.state:
            return 75, "netlink error: Operation not supported"
        st = self.state[dev]
        if argv[1] == "-c":
            return 0, (f"Coalesce parameters for {dev}:\nAdaptive RX: {st['adaptive-rx']}  TX: n/a\n"
                       f"rx-usecs:\t{st['rx-usecs']}\nrx-frames:\tn/a\ntx-usecs:\t{st['tx-usecs']}\n")
        pairs = dict(zip(argv[3::2], argv[4::2], strict=True))
        if self.refuse & set(pairs):
            return 1, "netlink error: Invalid argument"
        st.update(pairs)
        return 0, ""

    def sets(self) -> list[list[str]]:
        return [c for c in self.calls if c[:2] == ["ethtool", "-C"]]


def _proc(tmp_path: Path, read: int = 0, poll: int = 0) -> Path:
    core = tmp_path / "core"
    core.mkdir(exist_ok=True)
    (core / "busy_read").write_text(f"{read}\n")
    (core / "busy_poll").write_text(f"{poll}\n")
    return core


def _busy(core: Path) -> tuple[int, int]:
    return int((core / "busy_read").read_text()), int((core / "busy_poll").read_text())


def _eth(name: str) -> str:
    return "/usr/sbin/ethtool"


# ---- which network card -------------------------------------------------------------------------------------------
def test_route_device_parsing() -> None:
    line = "10.0.3.17 dev ens5 src 10.0.1.5 uid 0 \\    cache "
    assert nettune.parse_route_device(line) == "ens5"
    assert nettune.parse_route_device("10.0.3.17 via 10.0.0.1 dev bond0.12 src 10.0.1.5") == "bond0.12"
    assert nettune.parse_route_device("local 127.0.0.1 dev lo src 127.0.0.1") == "lo"
    assert nettune.parse_route_device("") is None and nettune.parse_route_device("unreachable 10.0.0.1") is None
    assert nettune.parse_route_device("1.2.3.4 dev ens5;reboot src 1.1.1.1") is None  # not a device name


def test_devices_default_routes_bonds_and_vlans(tmp_path: Path) -> None:
    route = tmp_path / "route"
    route.write_text(ROUTE)
    net = tmp_path / "net"
    assert nettune.default_route_devices(route) == ["ens5", "ens6"]  # every default route, once each
    assert nettune.default_route_devices(tmp_path / "none") == []
    # a VLAN on a bond of two cards: both cards, the loopback device never
    (net / "bond0.12").mkdir(parents=True)
    (net / "bond0.12" / "lower_bond0").mkdir()
    (net / "bond0" / "bonding").mkdir(parents=True)
    (net / "bond0" / "bonding" / "slaves").write_text("ens5 ens6\n")
    assert nettune.physical_devices("bond0.12", net) == ["ens5", "ens6"]
    assert nettune.physical_devices("ens5", net) == ["ens5"] and nettune.physical_devices("lo", net) == []
    # the route to the service decides; without an address, a route or the ip tool: the default routes' cards
    card = Card(route="10.0.3.17 dev bond0.12 src 10.0.1.5 uid 0")
    assert nettune.route_devices("10.0.3.17", runner=card, sys_net=net, route_file=route) == ["ens5", "ens6"]
    assert card.calls == [["ip", "-o", "route", "get", "10.0.3.17"]]
    assert nettune.route_devices("10.0.3.17", runner=Card(), sys_net=net, route_file=route) == ["ens5", "ens6"]
    assert nettune.route_devices(None, runner=Card(), sys_net=net, route_file=route) == ["ens5", "ens6"]
    local = Card(route="local 127.0.0.1 dev lo src 127.0.0.1")
    assert nettune.route_devices("127.0.0.1", runner=local, sys_net=net, route_file=tmp_path / "none") == []
    assert nettune.service_address("https://10.0.3.17:8443/x") == "10.0.3.17"
    assert nettune.service_address("10.0.3.17") == "10.0.3.17" and nettune.service_address(None) is None


# ---- the commands -------------------------------------------------------------------------------------------------
def test_coalesce_parsing_and_commands() -> None:
    assert nettune.parse_coalesce(ENA) == {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"}
    assert nettune.coalesce_command("ens5", nettune.COALESCE_TARGET) == [
        "ethtool", "-C", "ens5", "adaptive-rx", "off", "rx-usecs", "0", "tx-usecs", "0"]
    state = {"coalesce": {"ens5": {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"},
                          "ens6; rm -rf /": {"rx-usecs": "20"}, "ens7": {"rx-usecs": "$(reboot)"}}}
    assert nettune.restore_commands(state) == [
        ["ethtool", "-C", "ens5", "adaptive-rx", "on", "rx-usecs", "20", "tx-usecs", "64"]]  # only what is valid
    assert nettune.restore_commands({}) == []


def test_busy_poll_microseconds() -> None:
    assert nettune.busy_poll_us({}) == (50, False) and nettune.busy_poll_us({"PGW_BUSY_POLL_US": "100"}) == (100, True)
    for bad in ("0", "-5", "abc", "99999"):
        assert nettune.busy_poll_us({"PGW_BUSY_POLL_US": bad}) == (50, False)


# ---- with the rights ----------------------------------------------------------------------------------------------
def test_apply_records_and_restore_puts_back(tmp_path: Path) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "run" / "net-tune.json"
    co, bp = nettune.apply(["ens5"], runner=card, env={}, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert card.sets() == [["ethtool", "-C", "ens5", "adaptive-rx", "off", "rx-usecs", "0", "tx-usecs", "0"]]
    assert co.state == "set" and co.line() == "interrupt coalescing: off on ens5"
    assert bp.state == "set" and bp.line().startswith("busy polling: sockets poll up to 50 us before they sleep")
    assert _busy(core) == (50, 50) and card.state["ens5"]["rx-usecs"] == "0"
    saved = json.loads(rec.read_text())
    assert saved == {"busy_poll": {"busy_read": 0, "busy_poll": 0}, "busy_set": 50,
                     "coalesce": {"ens5": {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"}}}
    # again (another process, or the helper restarted): nothing is run, the first record stays
    co, bp = nettune.apply(["ens5"], runner=card, env={}, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert (co.state, bp.state) == ("on", "on") and len(card.sets()) == 1 and json.loads(rec.read_text()) == saved
    lines = nettune.restore(runner=card, state_file=rec, proc_core=core)
    assert lines == ["interrupt coalescing: ens5 back to adaptive-rx on, rx-usecs 20, tx-usecs 64",
                     "busy polling: back to net.core.busy_read 0, net.core.busy_poll 0"]
    assert card.state["ens5"] == {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"} and _busy(core) == (0, 0)
    assert not rec.exists() and nettune.restore(runner=card, state_file=rec, proc_core=core) == []


def test_a_driver_that_refuses_an_option_keeps_the_others(tmp_path: Path) -> None:
    card, core, rec = Card(refuse=["tx-usecs"]), _proc(tmp_path), tmp_path / "net-tune.json"
    co, _ = nettune.apply(["ens5"], runner=card, env={}, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert co.state == "set" and "the driver refused tx-usecs (netlink error: Invalid argument)" in co.detail
    assert card.state["ens5"] == {"adaptive-rx": "off", "rx-usecs": "0", "tx-usecs": "64"}
    assert json.loads(rec.read_text())["coalesce"] == {"ens5": {"adaptive-rx": "on", "rx-usecs": "20"}}
    nettune.restore(runner=card, state_file=rec, proc_core=core)
    assert card.state["ens5"]["adaptive-rx"] == "on" and card.state["ens5"]["rx-usecs"] == "20"


def test_skips_cleanly(tmp_path: Path) -> None:
    core, rec = _proc(tmp_path), tmp_path / "net-tune.json"
    kw = {"env": {}, "admin": True, "state_file": rec, "proc_core": core}
    # a virtual device, no device at all, no ethtool, every option refused: reported, never raised, nothing recorded
    co, _ = nettune.apply(["veth0"], runner=Card(), which=_eth, **kw)
    assert co.state == "unsupported" and "veth0: the driver offers no coalescing setting" in co.detail
    assert nettune.apply([], runner=Card(), which=_eth, **kw)[0].state == "unsupported"
    co, _ = nettune.apply(["ens5"], runner=Card(), which=lambda n: None, **kw)
    assert co.state == "unsupported" and co.fix == "install the ethtool package"
    co, _ = nettune.apply(["ens5"], runner=Card(refuse=["adaptive-rx", "rx-usecs", "tx-usecs"]), which=_eth, **kw)
    assert co.state == "unsupported" and "coalesce" not in json.loads(rec.read_text())

    def boom(argv: Sequence[str]) -> tuple[int, str]:
        raise RuntimeError("no such thing")

    co, bp = nettune.apply(["ens5"], runner=boom, which=_eth, **kw)
    assert co.state == "unsupported" and bp.ok
    # no busy-poll files (another system, a sandbox)
    assert nettune.apply(["ens5"], runner=Card(), which=_eth, env={}, admin=True, state_file=rec,
                         proc_core=tmp_path / "none")[1].state == "unsupported"


def test_switches(tmp_path: Path) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "net-tune.json"
    env = {"PGW_NIC_COALESCE": "0", "PGW_BUSY_POLL": "0"}
    co, bp = nettune.apply(["ens5"], runner=card, env=env, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert co.line() == "interrupt coalescing: not changed (PGW_NIC_COALESCE=0)"
    assert bp.line() == "busy polling: not changed (PGW_BUSY_POLL=0)"
    assert not card.calls and _busy(core) == (0, 0) and not rec.exists()
    # each by itself; the microseconds
    env = {"PGW_NIC_COALESCE": "0", "PGW_BUSY_POLL_US": "100"}
    co, bp = nettune.apply(["ens5"], runner=card, env=env, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert co.state == "off" and bp.state == "set" and _busy(core) == (100, 100) and not card.calls
    # a value an operator set is kept unless the microseconds are given
    (tmp_path / "x").mkdir()
    core2 = _proc(tmp_path / "x", 200, 200)
    _, bp = nettune.apply([], runner=card, env={}, admin=True, state_file=rec, proc_core=core2, which=_eth)
    assert bp.state == "on" and "200 us" in bp.detail and _busy(core2) == (200, 200)


# ---- without the rights -------------------------------------------------------------------------------------------
def test_without_the_rights_nothing_is_tried_and_the_fix_is_exact(tmp_path: Path) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "net-tune.json"
    fix = nettune.fix_command(["ens5"], route_file=tmp_path / "none")
    assert fix == "run 'sudo pgw sdk hold-idle --install --device ens5' once"  # not a default-route card: named
    route = tmp_path / "route"
    route.write_text(ROUTE)
    fix = nettune.fix_command(["ens5"], route_file=route, sys_net=tmp_path)
    assert fix == "run 'sudo pgw sdk hold-idle --install' once"
    for fn in (nettune.check, nettune.apply):
        kw = {"state_file": rec} if fn is nettune.apply else {}
        co, bp = fn(["ens5"], runner=card, env={}, admin=False, proc_core=core, which=_eth, fix=fix, **kw)
        assert co.line() == ("interrupt coalescing: on, each message waits for the card's timer (ens5: adaptive-rx "
                             "on, rx-usecs 20, tx-usecs 64; changing it needs root or CAP_NET_ADMIN). Fix: run "
                             "'sudo pgw sdk hold-idle --install' once")
        assert bp.line() == ("busy polling: off (net.core.busy_read 0, busy_poll 0; changing it needs root or "
                             "CAP_NET_ADMIN). Fix: run 'sudo pgw sdk hold-idle --install' once")
        assert (co.state, bp.state) == ("denied", "denied")
    assert not card.sets() and _busy(core) == (0, 0) and not rec.exists()
    # once the root helper has set them, the same unprivileged check reads that they are on
    nettune.apply(["ens5"], runner=card, env={}, admin=True, state_file=rec, proc_core=core, which=_eth)
    co, bp = nettune.check(["ens5"], runner=card, env={}, admin=False, proc_core=core, which=_eth)
    assert co.line() == "interrupt coalescing: off on ens5" and co.ok and not co.fix
    assert bp.line() == ("busy polling: sockets poll up to 50 us before they sleep (net.core.busy_read 50, "
                         "busy_poll 50)") and bp.ok
    # an unprivileged restore changes nothing and keeps the record for the helper
    blocked = Card(refuse=["adaptive-rx", "rx-usecs", "tx-usecs"])
    blocked.state = card.state
    saved = rec.read_text()
    assert nettune.restore(runner=blocked, state_file=rec, proc_core=tmp_path / "not-writable") == []
    assert rec.read_text() == saved and card.state["ens5"]["rx-usecs"] == "0" and _busy(core) == (50, 50)


def test_check_with_the_rights_changes_nothing(tmp_path: Path) -> None:
    card, core = Card(), _proc(tmp_path)
    co, bp = nettune.check(["ens5"], runner=card, env={}, admin=True, proc_core=core, which=_eth)
    assert co.line() == "interrupt coalescing: can be turned off on ens5 (the client does it at start)"
    assert bp.line() == "busy polling: can be set to 50 us (the client does it at start)"
    assert co.ok and bp.ok and not card.sets() and _busy(core) == (0, 0)


def test_net_admin_from_the_capability_set(tmp_path: Path) -> None:
    f = tmp_path / "status"
    f.write_text("Name:\tx\nCapEff:\t0000000000001000\n")
    assert nettune.has_net_admin(f)
    f.write_text("Name:\tx\nCapEff:\t00000000a80425fb\n")  # a default container's root: no CAP_NET_ADMIN
    assert not nettune.has_net_admin(f)


@pytest.mark.parametrize("devices", [(), ("ens5", "ens6")])
def test_helper_unit_and_options(devices: tuple[str, ...]) -> None:
    from click.testing import CliRunner

    from pgw.cli import cli
    from pgw.sdk.cli import idle_unit_text

    unit = idle_unit_text("/opt/pgw/bin/python", devices, {"PGW_BUSY_POLL_US": "100"})
    args = "".join(f" --device {d}" for d in devices)
    assert f"ExecStart=/opt/pgw/bin/python -m pgw.cli sdk hold-idle{args}\n" in unit
    assert "Environment=PGW_BUSY_POLL_US=100\n" in unit and "WantedBy=multi-user.target" in unit
    out = CliRunner().invoke(cli, ["sdk", "hold-idle", "--help"]).output
    assert "--install" in out and "--uninstall" in out and "--device" in out
    bad = CliRunner().invoke(cli, ["sdk", "hold-idle", "--device", "ens5;reboot"])
    assert bad.exit_code != 0 and "not a network device name" in bad.output


# ---- who holds the settings, and the way back ---------------------------------------------------------------------
DEFAULTS = {"adaptive-rx": "on", "rx-usecs": "20", "tx-usecs": "64"}  # the ENA card as found on AWS
OFF = {"adaptive-rx": "off", "rx-usecs": "0", "tx-usecs": "0"}


@pytest.fixture
def procs() -> Any:
    """Running processes that stand for other pgw processes of the machine (a second client, the root helper)."""
    started: list[subprocess.Popen[bytes]] = []

    def start() -> int:
        started.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]))
        return started[-1].pid

    yield start
    for p in started:
        p.kill()
        p.wait()


def _ended_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_the_last_holder_restores_exactly(tmp_path: Path, procs: Any) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "run" / "net-tune.json"
    kw: dict[str, Any] = {"runner": card, "state_file": rec, "proc_core": core}
    akw: dict[str, Any] = {**kw, "env": {}, "admin": True, "which": _eth}
    a, b = procs(), procs()
    co, bp = nettune.apply(["ens5"], holder="client", pid=a, **akw)  # the first client sets them
    assert (co.state, bp.state) == ("set", "set") and co.active and bp.active and nettune.effective(co, bp)
    co, bp = nettune.apply(["ens5"], holder="client", pid=b, **akw)  # the second finds them set and joins
    assert (co.state, bp.state) == ("on", "on") and len(card.sets()) == 1
    assert sorted(str(h) for h in nettune.holders(rec)) == sorted([f"client (pid {a})", f"client (pid {b})"])
    assert oct(rec.stat().st_mode & 0o777) == "0o644"  # any user's `pgw status` reads who holds them
    # the first client ends: the other still runs, so nothing is put back
    assert nettune.release(pid=a, **kw) == []
    assert card.state["ens5"] == OFF and _busy(core) == (50, 50) and len(card.sets()) == 1
    assert [h.pid for h in nettune.holders(rec)] == [b]
    assert nettune.release(pid=a, **kw) == [] and card.state["ens5"] == OFF  # again: still nothing
    # the last one ends: the recorded values, exactly
    assert nettune.release(pid=b, **kw) == [
        "interrupt coalescing: ens5 back to adaptive-rx on, rx-usecs 20, tx-usecs 64",
        "busy polling: back to net.core.busy_read 0, net.core.busy_poll 0"]
    assert card.state["ens5"] == DEFAULTS and _busy(core) == (0, 0)
    assert card.sets()[-1] == ["ethtool", "-C", "ens5", "adaptive-rx", "on", "rx-usecs", "20", "tx-usecs", "64"]
    assert not rec.exists() and nettune.holders(rec) == [] and nettune.release(pid=b, **kw) == []


def test_a_holder_that_has_ended_is_ignored(tmp_path: Path, procs: Any) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "net-tune.json"
    kw: dict[str, Any] = {"runner": card, "state_file": rec, "proc_core": core}
    akw: dict[str, Any] = {**kw, "env": {}, "admin": True, "which": _eth}
    dead, live = _ended_pid(), procs()
    nettune.apply(["ens5"], holder="client", pid=live, **akw)
    state = json.loads(rec.read_text())
    state["holders"][str(dead)] = {"role": "client", "start": 12345}  # killed: it never took itself off
    # a process id used again by another process is not the holder either (the start time differs)
    state["holders"][str(os.getpid())] = {"role": "helper", "start": 1}
    rec.write_text(json.dumps(state))
    assert [h.pid for h in nettune.holders(rec)] == [live]
    co, bp = nettune.check(["ens5"], runner=card, env={}, admin=False, proc_core=core, which=_eth)
    assert nettune.owner_line(co, bp, rec) == (
        f"network settings: applied (interrupt coalescing off, busy polling) by pgw, held by client (pid {live}); "
        f"previous values in {rec}, put back when the last of them stops, or now with 'sudo pgw sdk net-restore'")
    assert nettune.release(pid=live, **kw) != [] and card.state["ens5"] == DEFAULTS and _busy(core) == (0, 0)


def test_a_killed_holder_leaves_a_record_the_next_process_adopts(tmp_path: Path, procs: Any) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "net-tune.json"
    kw: dict[str, Any] = {"runner": card, "state_file": rec, "proc_core": core}
    akw: dict[str, Any] = {**kw, "env": {}, "admin": True, "which": _eth}
    nettune.apply(["ens5"], holder="client", pid=_ended_pid(), **akw)  # set, then killed before it could restore
    assert rec.exists() and nettune.holders(rec) == [] and card.state["ens5"] == OFF
    co, bp = nettune.check(["ens5"], runner=card, env={}, admin=False, proc_core=core, which=_eth)
    line = nettune.owner_line(co, bp, rec)
    assert "by a pgw process that ended without putting them back" in line and "sudo pgw sdk net-restore" in line
    nxt = procs()
    nettune.apply(["ens5"], holder="client", pid=nxt, **akw)  # the next client adopts the record ...
    assert [h.pid for h in nettune.holders(rec)] == [nxt] and len(card.sets()) == 1
    assert json.loads(rec.read_text())["coalesce"] == {"ens5": DEFAULTS}  # ... with the first values
    nettune.release(pid=nxt, **kw)  # ... and puts them back when it ends
    assert card.state["ens5"] == DEFAULTS and _busy(core) == (0, 0) and not rec.exists()
    # the explicit way back (pgw sdk net-restore) does not wait for holders
    nettune.apply(["ens5"], holder="client", pid=nxt, **akw)
    assert len(nettune.restore(**kw)) == 2 and card.state["ens5"] == DEFAULTS and not rec.exists()
    assert nettune.release(pid=nxt, **kw) == []  # the holder's own exit afterwards changes nothing


def test_the_helper_is_a_holder_and_a_client_never_fights_it(tmp_path: Path, procs: Any) -> None:
    card, core, rec = Card(), _proc(tmp_path), tmp_path / "net-tune.json"
    kw: dict[str, Any] = {"runner": card, "state_file": rec, "proc_core": core}
    akw: dict[str, Any] = {**kw, "env": {}, "admin": True, "which": _eth}
    helper, client = procs(), procs()
    nettune.apply(["ens5"], holder="helper", pid=helper, **akw)  # pgw sdk hold-idle
    nettune.apply(["ens5"], holder="client", pid=client, **akw)  # a root client starts and ends
    assert [str(h) for h in nettune.holders(rec)] == [f"helper (pid {helper})", f"client (pid {client})"]
    assert nettune.release(pid=client, **kw) == [] and card.state["ens5"] == OFF and _busy(core) == (50, 50)
    assert len(card.sets()) == 1  # the client ran no ethtool -C at all, at start or at exit
    # a process that is not a holder (a client without the rights, PGW_PROFILE=off) restores nothing under it
    assert nettune.release(pid=procs(), **kw) == [] and card.state["ens5"] == OFF
    # the helper stops while a client still runs: the client keeps them and restores at its own exit
    nettune.apply(["ens5"], holder="client", pid=client, **akw)
    assert nettune.release(pid=helper, **kw) == [] and card.state["ens5"] == OFF
    assert [str(h) for h in nettune.holders(rec)] == [f"client (pid {client})"]
    assert len(nettune.release(pid=client, **kw)) == 2 and card.state["ens5"] == DEFAULTS and _busy(core) == (0, 0)


def test_values_pgw_did_not_set_are_never_restored(tmp_path: Path, procs: Any) -> None:
    core, rec = _proc(tmp_path, 50, 50), tmp_path / "net-tune.json"
    card = Card()
    card.state["ens5"] = dict(OFF)  # the operator (or the image) set everything before pgw ran
    kw: dict[str, Any] = {"runner": card, "state_file": rec, "proc_core": core}
    me = procs()
    co, bp = nettune.apply(["ens5"], holder="client", pid=me, env={}, admin=True, which=_eth, **kw)
    assert (co.state, bp.state) == ("on", "on") and co.active and bp.active
    assert not card.sets() and not rec.exists() and nettune.holders(rec) == []  # nothing changed: no owner
    assert nettune.owner_line(co, bp, rec).startswith(
        "network settings: applied (interrupt coalescing off, busy polling), not by pgw (no record in ")
    assert nettune.release(pid=me, **kw) == [] and nettune.restore(**kw) == []
    assert card.state["ens5"] == OFF and _busy(core) == (50, 50)
    # pgw set them, then somebody changed two of them: those two are left as found, the others go back
    (tmp_path / "b").mkdir()
    card2, core2, rec2 = Card(), _proc(tmp_path / "b"), tmp_path / "b" / "net-tune.json"
    kw2: dict[str, Any] = {"runner": card2, "state_file": rec2, "proc_core": core2}
    nettune.apply(["ens5"], holder="client", pid=me, env={}, admin=True, which=_eth, **kw2)
    card2.state["ens5"]["rx-usecs"] = "10"
    (core2 / "busy_read").write_text("100\n")
    lines = nettune.release(pid=me, **kw2)
    assert lines == ["interrupt coalescing: ens5 back to adaptive-rx on, tx-usecs 64",
                     "interrupt coalescing: ens5 rx-usecs 10 left as found (changed by someone else after pgw set it)",
                     "busy polling: back to net.core.busy_poll 0",
                     "busy polling: net.core.busy_read 100 left as found (changed by someone else after pgw set it)"]
    assert card2.state["ens5"] == {"adaptive-rx": "on", "rx-usecs": "10", "tx-usecs": "64"}
    assert _busy(core2) == (100, 0) and not rec2.exists()


def test_nothing_is_changed_when_no_owner_can_be_recorded(tmp_path: Path) -> None:
    card, core = Card(), _proc(tmp_path)
    (tmp_path / "file").write_text("")  # the record's directory cannot be made (as a read-only /run)
    co, bp = nettune.apply(["ens5"], holder="service", runner=card, env={}, admin=True, proc_core=core, which=_eth,
                           state_file=tmp_path / "file" / "net-tune.json", fix="run X")
    assert (co.state, bp.state) == ("denied", "denied") and not co.active and not bp.active
    assert "where the previous values and their owner are recorded" in co.detail and co.fix == "run X"
    assert not card.sets() and card.state["ens5"] == DEFAULTS and _busy(core) == (0, 0)


def test_adaptive_rx_is_the_option_that_matters_and_one_setting_is_enough(tmp_path: Path) -> None:
    # the driver refuses adaptive-rx off: static values under adaptive-rx on do nothing, so they are not touched
    card, core, rec = Card(refuse=["adaptive-rx"]), _proc(tmp_path), tmp_path / "net-tune.json"
    co, bp = nettune.apply(["ens5"], runner=card, env={}, admin=True, state_file=rec, proc_core=core, which=_eth)
    assert co.state == "unsupported" and not co.active and card.state["ens5"] == DEFAULTS
    assert "the driver refused adaptive-rx, rx-usecs, tx-usecs" in co.detail
    assert "adaptive-rx stays on, so the static values were left alone" in co.detail
    assert "coalesce" not in json.loads(rec.read_text())
    assert bp.active and nettune.effective(co, bp)  # busy polling alone gives the gain
    # the other way round: busy polling switched off, coalescing set
    core2 = _proc(tmp_path)
    co, bp = nettune.apply(["ens5"], runner=Card(), env={"PGW_BUSY_POLL": "0"}, admin=True,
                           state_file=tmp_path / "c.json", proc_core=core2, which=_eth)
    assert co.active and not bp.active and nettune.effective(co, bp)
    co, bp = nettune.check(["ens5"], runner=Card(), env={}, admin=False, proc_core=core2, which=_eth)
    assert not nettune.effective(co, bp)
    assert nettune.owner_line(co, bp, tmp_path / "none.json") == "network settings: not applied on this machine"
    # a driver that keeps refusing tx-usecs: a second process still reads the card as off
    kw: dict[str, Any] = {"runner": Card(refuse=["tx-usecs"]), "env": {}, "admin": True,
                          "state_file": tmp_path / "d.json", "proc_core": core2, "which": _eth}
    assert nettune.apply(["ens5"], **kw)[0].active
    co, _ = nettune.apply(["ens5"], **kw)
    assert co.state == "on" and co.active and co.detail.startswith("off on ens5")


CLIENT = """
import json, sys, time
from pathlib import Path
from pgw.core import nettune

tmp = Path(sys.argv[1])
card = tmp / "card.json"


def runner(argv):  # a fake ethtool whose card is a file, shared with the test
    st = json.loads(card.read_text())
    if argv[1] == "-c":
        return 0, (f"Adaptive RX: {st['adaptive-rx']}  TX: n/a\\nrx-usecs:\\t{st['rx-usecs']}\\n"
                   f"tx-usecs:\\t{st['tx-usecs']}\\n")
    st.update(dict(zip(argv[3::2], argv[4::2])))
    card.write_text(json.dumps(st))
    return 0, ""


co, bp = nettune.apply(["ens5"], holder="client", runner=runner, env={}, admin=True,
                       state_file=tmp / "run" / "net-tune.json", proc_core=tmp / "core",
                       which=lambda name: "/usr/sbin/ethtool")
print(co.state, bp.state, flush=True)
if sys.argv[2] != "exit":
    time.sleep(120)
"""


def _client(tmp_path: Path, mode: str) -> subprocess.Popen[str]:
    script = tmp_path / "client.py"
    script.write_text(CLIENT)
    env = {**os.environ, "PYTHONPATH": str(Path(nettune.__file__).resolve().parents[2])}
    p = subprocess.Popen([sys.executable, str(script), str(tmp_path), mode],  # noqa: S603
                         stdout=subprocess.PIPE, text=True, env=env)
    assert p.stdout is not None and p.stdout.readline().split() == ["on" if mode == "join" else "set"] * 2
    return p


def _card_file(tmp_path: Path) -> Path:
    f = tmp_path / "card.json"
    f.write_text(json.dumps(DEFAULTS))
    return f


def test_a_client_process_restores_at_clean_exit(tmp_path: Path) -> None:
    """The live defect: a root client set them, ended with rc 0, and they were still set."""
    card, core, rec = _card_file(tmp_path), _proc(tmp_path), tmp_path / "run" / "net-tune.json"
    p = _client(tmp_path, "exit")
    assert p.wait(30) == 0
    assert json.loads(card.read_text()) == DEFAULTS and _busy(core) == (0, 0) and not rec.exists()


def test_a_client_process_restores_on_sigterm_and_is_a_holder_while_it_runs(tmp_path: Path) -> None:
    card, core, rec = _card_file(tmp_path), _proc(tmp_path), tmp_path / "run" / "net-tune.json"
    p = _client(tmp_path, "wait")
    try:
        assert json.loads(card.read_text()) == OFF and _busy(core) == (50, 50)
        assert [str(h) for h in nettune.holders(rec)] == [f"client (pid {p.pid})"]
        p.send_signal(signal.SIGTERM)
        assert p.wait(30) == -signal.SIGTERM  # the signal still ends the process as it would have
    finally:
        p.kill()
    assert json.loads(card.read_text()) == DEFAULTS and _busy(core) == (0, 0) and not rec.exists()


def test_a_client_process_leaves_them_to_the_helper_and_sigkill_leaves_the_record(tmp_path: Path, procs: Any) -> None:
    card, core, rec = _card_file(tmp_path), _proc(tmp_path), tmp_path / "run" / "net-tune.json"
    first = _client(tmp_path, "wait")
    try:
        state = json.loads(rec.read_text())
        helper = procs()
        state["holders"][str(helper)] = {"role": "helper", "start": nettune._proc_start(helper)}
        rec.write_text(json.dumps(state))
        first.send_signal(signal.SIGTERM)
        first.wait(30)
    finally:
        first.kill()
    assert json.loads(card.read_text()) == OFF and _busy(core) == (50, 50)  # the helper still holds them
    assert [str(h) for h in nettune.holders(rec)] == [f"helper (pid {helper})"]
    second = _client(tmp_path, "join")  # a second client next to the helper; killed, it cannot clean up
    second.kill()
    second.wait(30)
    assert json.loads(card.read_text()) == OFF and [h.role for h in nettune.holders(rec)] == ["helper"]
    lines = nettune.restore(runner=Card(), state_file=rec, proc_core=core)  # pgw sdk net-restore
    assert "busy polling: back to net.core.busy_read 0, net.core.busy_poll 0" in lines and not rec.exists()


def test_net_restore_command() -> None:
    from click.testing import CliRunner

    from pgw.cli import cli

    out = CliRunner().invoke(cli, ["sdk", "net-restore", "--help"]).output
    assert "needs root" in out and "interrupt coalescing" in out
    if not nettune.STATE_FILE.exists():  # this machine: pgw never changed anything
        res = CliRunner().invoke(cli, ["sdk", "net-restore"])
        assert res.exit_code == 0 and "nothing to restore: no record in /run/pgw/net-tune.json" in res.output
