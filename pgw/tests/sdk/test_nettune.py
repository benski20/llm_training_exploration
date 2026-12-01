"""The network settings of the low-latency profiles (:mod:`pgw.core.nettune`): which network card, the ``ethtool``
commands, busy polling, the check lines with and without the rights, and the way back. Nothing here needs root or
touches this machine: the commands go to a fake runner and the kernel files are in a temporary directory."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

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
    assert saved == {"busy_poll": {"busy_read": 0, "busy_poll": 0},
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
