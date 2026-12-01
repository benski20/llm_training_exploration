"""Two operating-system network settings of the low-latency profiles (the client's same-zone server profile,
:mod:`pgw.sdk.profile`, and the provider's latency profile, :mod:`pgw.service.server`). Timing only: nothing here
changes a byte on the wire or a computed value, and nothing here ever raises into a request.

* **Interrupt coalescing off** on the network card that routes to the peer
  (``ethtool -C <dev> adaptive-rx off rx-usecs 0 tx-usecs 0``): the card raises its interrupt at once instead of
  waiting to batch packets. Cost: more interrupts per second under bulk traffic.
* **Socket busy polling** (``net.core.busy_read`` and ``net.core.busy_poll``, :data:`BUSY_POLL_US` microseconds):
  a blocking read or poll spins in the kernel on the card's queue for up to that long before it sleeps. Cost: CPU
  time in the kernel while a socket waits, bounded by that value per wait.

Measured as one unit on AWS at Qwen2.5-32B (client c8i.8xlarge and the GPU instance in one zone, ENA cards, both
settings on both machines, on top of the CPU idle-state hold): the lane's share fell from 63.8 to 51.5 ms per token
(6.61 to 7.04 tokens/s). Live on AWS afterwards: either setting alone gives the whole gain, so the one this process
is permitted to set is enough (:func:`effective`); with ``adaptive-rx on`` the static ``rx-usecs`` / ``tx-usecs``
values do nothing, so ``adaptive-rx off`` is the option that matters and the static values are left alone when the
driver refuses it; at rest the settings cost no CPU (0.3-0.6 % busy on a 4-vCPU provider, the same as the
defaults), so they do not depend on the number of CPUs. The best busy-poll value is not measured, and there is no
measurement at 7B.

Both are machine-wide and need root or CAP_NET_ADMIN. A process with the rights sets them itself; otherwise the
root helper (``sudo pgw sdk hold-idle --install``) does. Reading them needs no rights, so :func:`check` reports the
truth whoever set them.

**Who owns a change, and the way back.** The values found before the first change are recorded in
:data:`STATE_FILE` together with the processes that want the settings (``holders``: process id, start time and role
``client`` / ``helper`` / ``service``; a holder whose process has ended is ignored). A process that set them, or
found them set by another pgw process, is a holder until it ends: :func:`release` at its clean exit and on SIGTERM
(:func:`release_at_exit`) takes it off the list and puts the recorded values back only when no other holder is
left. So clients next to the helper or next to each other never flap the card, and nobody restores under a process
that still runs. Values that were already as wanted with no record (set by the operator or the image) are never
recorded and never changed back; a value somebody changed after pgw set it is left as it is. Nothing is changed
when the record cannot be written. After a kill (SIGKILL) the record stays: the next pgw process that starts
adopts it and restores at its own exit, and ``sudo pgw sdk net-restore`` (or ``sudo pgw sdk hold-idle
--uninstall`` when no client runs) puts the values back at once (:func:`restore`); a reboot also returns to the
defaults.

Switches: ``PGW_NIC_COALESCE=0`` (leave the card alone), ``PGW_BUSY_POLL=0`` (leave busy polling alone),
``PGW_BUSY_POLL_US`` (the microseconds; default 50, and a value an operator already set is kept unless this is
given).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["BUSY_POLL_US", "COALESCE_TARGET", "ENV_BUSY_POLL", "ENV_BUSY_POLL_US", "ENV_COALESCE", "RESTORE_COMMAND",
           "STATE_FILE", "Holder", "NetStatus", "apply", "busy_poll_us", "check", "coalesce_command",
           "default_route_devices", "effective", "fix_command", "has_net_admin", "holders", "owner_line",
           "parse_coalesce", "parse_route_device", "physical_devices", "release", "release_at_exit", "restore",
           "restore_commands", "route_devices", "service_address"]

ENV_COALESCE = "PGW_NIC_COALESCE"
ENV_BUSY_POLL = "PGW_BUSY_POLL"
ENV_BUSY_POLL_US = "PGW_BUSY_POLL_US"
#: ``net.core.busy_read`` / ``busy_poll`` in microseconds (the value of the measurement above).
BUSY_POLL_US = 50
#: What ``ethtool -C`` is asked for, in this order.
COALESCE_TARGET: tuple[tuple[str, str], ...] = (("adaptive-rx", "off"), ("rx-usecs", "0"), ("tx-usecs", "0"))
#: The values found before the first change and the processes that hold the settings (root-owned, readable by
#: everyone; gone after a reboot, like the changes themselves).
STATE_FILE = Path("/run/pgw/net-tune.json")
#: The documented way back, whoever set them.
RESTORE_COMMAND = "sudo pgw sdk net-restore"
_SYS_NET = Path("/sys/class/net")
_PROC_ROUTE = Path("/proc/net/route")
_PROC_CORE = Path("/proc/sys/net/core")
_BUSY_KEYS = ("busy_read", "busy_poll")
_DEV_RE = re.compile(r"^[A-Za-z0-9_.:@-]{1,15}$")
_CAP_NET_ADMIN = 12

#: ``runner(argv) -> (return code, output)``; never raises.
Runner = Callable[[Sequence[str]], tuple[int, str]]


#: Where system tools live when the caller's PATH lacks them (a service user's PATH often has no sbin).
_SBIN = "/usr/sbin:/sbin:/usr/local/sbin"


def _which(name: str) -> str | None:
    """``shutil.which`` that also looks in the system directories."""
    return shutil.which(name) or shutil.which(name, path=_SBIN)


def _run(argv: Sequence[str]) -> tuple[int, str]:
    argv = list(argv)
    if argv and "/" not in argv[0]:
        argv[0] = _which(argv[0]) or argv[0]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


@dataclass(frozen=True)
class NetStatus:
    """One setting. ``state``: ``set`` (changed by this call), ``on`` (already at the wanted values, or it can be
    set by this process: see ``detail``), ``denied`` (not permitted: see ``fix``), ``unsupported`` (no such device,
    tool or option here; nothing to fix), ``off`` (turned off by the caller)."""

    name: str  # "interrupt coalescing" or "busy polling"
    state: str
    detail: str
    fix: str = ""
    #: Whether the setting is in effect on this machine now (whoever set it).
    active: bool = False

    @property
    def ok(self) -> bool:
        return self.state in ("set", "on")

    def line(self) -> str:
        return f"{self.name}: {self.detail}" + (f". Fix: {self.fix}" if self.fix else "")


def has_net_admin(status_file: Path = Path("/proc/self/status")) -> bool:
    """Whether this process may change network settings (CAP_NET_ADMIN in its effective set; root without that
    file)."""
    try:
        for ln in status_file.read_text().splitlines():
            if ln.startswith("CapEff:"):
                return bool(int(ln.split()[1], 16) >> _CAP_NET_ADMIN & 1)
    except (OSError, ValueError, IndexError):
        pass
    return hasattr(os, "geteuid") and os.geteuid() == 0


# ---- which network card ------------------------------------------------------------------------------------------
def parse_route_device(text: str) -> str | None:
    """The device in the first line of ``ip -o route get <address>`` (``... dev ens5 src ...``)."""
    m = re.search(r"(?:^|\s)dev\s+(\S+)", text.splitlines()[0] if text.strip() else "")
    return m.group(1) if m and _DEV_RE.match(m.group(1)) else None


def default_route_devices(route_file: Path = _PROC_ROUTE) -> list[str]:
    """The devices of this machine's IPv4 default routes (``/proc/net/route``), in table order."""
    out: list[str] = []
    try:
        rows = route_file.read_text().splitlines()[1:]
    except OSError:
        return out
    for row in rows:
        f = row.split()
        if len(f) >= 8 and f[1] == "00000000" and f[7] == "00000000" and f[0] not in out and _DEV_RE.match(f[0]):
            out.append(f[0])
    return out


def physical_devices(dev: str, sys_net: Path = _SYS_NET, _seen: frozenset[str] = frozenset()) -> list[str]:
    """The network cards under ``dev``: the members of a bond, the lower devices of a VLAN, bridge or team, else
    ``dev`` itself. The loopback device has none."""
    if dev == "lo" or dev in _seen or not _DEV_RE.match(dev):
        return []
    lower: list[str] = []
    with contextlib.suppress(OSError):
        lower = (sys_net / dev / "bonding" / "slaves").read_text().split()
    if not lower:
        with contextlib.suppress(OSError):
            lower = sorted(p.name[len("lower_"):] for p in (sys_net / dev).glob("lower_*"))
    if not lower:
        return [dev]
    out: list[str] = []
    for d in lower:
        out += [x for x in physical_devices(d, sys_net, _seen | {dev}) if x not in out]
    return out


def route_devices(address: str | None, *, runner: Runner = _run, sys_net: Path = _SYS_NET,
                  route_file: Path = _PROC_ROUTE) -> list[str]:
    """The network cards that carry traffic to ``address`` (an IP address; a name is not resolved here): the
    device of the kernel's route to it, else (no address, no ``ip`` tool, no route) the default routes' devices;
    bonds and VLANs resolved to their cards."""
    devs: list[str] = []
    if address:
        rc, text = runner(["ip", "-o", "route", "get", address])
        dev = parse_route_device(text) if rc == 0 else None
        if dev:
            devs = [dev]
    if not devs:
        devs = default_route_devices(route_file)
    out: list[str] = []
    for d in devs:
        out += [x for x in physical_devices(d, sys_net) if x not in out]
    return out


def service_address(url_or_host: str | None) -> str | None:
    """The IP address of a service URL or host name (the first the resolver returns), ``None`` when unknown."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit

    if not url_or_host:
        return None
    host = (urlsplit(url_or_host).hostname if "//" in url_or_host else url_or_host) or ""
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    try:
        return str(socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)[0][4][0])
    except (OSError, IndexError, UnicodeError):
        return None


# ---- interrupt coalescing ----------------------------------------------------------------------------------------
def parse_coalesce(text: str) -> dict[str, str]:
    """``ethtool -c <dev>`` -> the three values this module manages, as printed (``on`` / ``off`` / a number /
    ``n/a``); a value the driver does not print is absent."""
    out: dict[str, str] = {}
    for ln in text.splitlines():
        m = re.match(r"\s*Adaptive RX:\s*(\S+)", ln)
        if m:
            out["adaptive-rx"] = m.group(1).lower()
        m = re.match(r"\s*(rx-usecs|tx-usecs):\s*(\S+)", ln)
        if m:
            out[m.group(1)] = m.group(2).lower()
    return out


def _settable(cur: Mapping[str, str]) -> list[tuple[str, str]]:
    """The options of :data:`COALESCE_TARGET` the driver offers (not ``n/a``) and that are not yet as wanted."""
    return [(k, v) for k, v in COALESCE_TARGET if cur.get(k, "n/a") not in ("n/a", v)]


def coalesce_command(dev: str, pairs: Sequence[tuple[str, str]]) -> list[str]:
    """``ethtool -C <dev> <option> <value> ...``."""
    return ["ethtool", "-C", dev, *(x for kv in pairs for x in kv)]


def _valid_prev(prev: Any) -> list[tuple[str, str]]:
    keys = [k for k, _ in COALESCE_TARGET]
    if not isinstance(prev, dict):
        return []
    return [(k, str(prev[k])) for k in keys if re.fullmatch(r"on|off|\d{1,7}", str(prev.get(k, "")))]


def restore_commands(state: Mapping[str, Any]) -> list[list[str]]:
    """The ``ethtool`` commands that put back the recorded card values (one per device)."""
    cards = state.get("coalesce")
    out: list[list[str]] = []
    for dev, prev in (cards.items() if isinstance(cards, dict) else ()):
        pairs = _valid_prev(prev)
        if _DEV_RE.match(str(dev)) and pairs:
            out.append(coalesce_command(str(dev), pairs))
    return out


def _set_pairs(dev: str, pairs: Sequence[tuple[str, str]], runner: Runner) -> tuple[list[str], str]:
    """Set ``pairs``: in one command, else one option at a time (a driver may refuse one and take the others).
    Returns the options that were set and the first refusal's text."""
    rc, text = runner(coalesce_command(dev, pairs))
    if rc == 0:
        return [k for k, _ in pairs], ""
    if len(pairs) == 1:
        return [], text.strip()
    done: list[str] = []
    for kv in pairs:
        if runner(coalesce_command(dev, [kv]))[0] == 0:
            done.append(kv[0])
        elif tuple(kv) == COALESCE_TARGET[0]:
            break  # adaptive-rx stays on: the static values would change nothing, so they are left alone
    return done, text.strip()


def _short(text: str) -> str:
    return " ".join(text.split())[:120] or "no output"


# ---- the record of the previous values ---------------------------------------------------------------------------
def _load(state_file: Path) -> dict[str, Any]:
    try:
        rec = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) else {}


def _save(state_file: Path, rec: Mapping[str, Any]) -> bool:
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = state_file.with_name(state_file.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec, sort_keys=True) + "\n", encoding="utf-8")
        tmp.chmod(0o644)  # no secret: `pgw status` of any user reads who holds the settings
        os.replace(tmp, state_file)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def _locked(state_file: Path) -> Iterator[bool]:
    """One process at a time reads, changes and writes the record. Yields whether this process can write the
    record's directory (the lock file could be opened)."""
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(state_file.with_name(state_file.name + ".lock"), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError:
        yield False
        return
    try:
        import fcntl
        import time

        # a bounded wait, never a block: the SIGTERM hook may run while this very thread holds the lock
        end = time.monotonic() + 5.0
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > end:
                    break  # go on unlocked: a rare double write beats a hung exit
                time.sleep(0.02)
        yield True
    finally:
        os.close(fd)  # closing drops the lock


@dataclass(frozen=True)
class Holder:
    """A running process that wants the settings kept."""

    pid: int
    role: str  # "client", "helper" or "service"

    def __str__(self) -> str:
        return f"{self.role} (pid {self.pid})"


def _proc_start(pid: int) -> int | None:
    """The start time of process ``pid`` in clock ticks since boot (``/proc/<pid>/stat``), ``None`` when it does
    not exist (or has ended and waits to be reaped). With the process id it names one process even after the id
    is used again."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] in ("Z", "X") else int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _live(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The record's holders whose process still runs."""
    out: dict[str, dict[str, Any]] = {}
    hs = state.get("holders")
    for pid, h in (hs.items() if isinstance(hs, dict) else ()):
        if not (isinstance(h, dict) and str(pid).isdigit()):
            continue
        start = _proc_start(int(pid))
        if start is not None and h.get("start") in (None, start):
            out[str(pid)] = h
    return out


def _recorded(state: Mapping[str, Any]) -> bool:
    """Whether the record holds a previous value (pgw changed something that is not put back yet)."""
    return bool(state.get("coalesce")) or bool(state.get("busy_poll"))


def holders(state_file: Path = STATE_FILE) -> list[Holder]:
    """The running processes that hold the settings, the helper first. Needs no rights."""
    out = [Holder(int(pid), str(h.get("role") or "client")) for pid, h in _live(_load(state_file)).items()]
    return sorted(out, key=lambda h: (h.role != "helper", h.role, h.pid))


def effective(co: NetStatus, bp: NetStatus) -> bool:
    """Whether the link has the gain: either setting in effect is enough (measured: each alone gives all of it)."""
    return co.active or bp.active


def owner_line(co: NetStatus, bp: NetStatus, state_file: Path = STATE_FILE) -> str:
    """One line for ``pgw status`` and ``pgw setup --verbose``: whether the two settings are in effect on this
    machine now, who holds them, and the way back."""
    state = _load(state_file)
    names = [st.name + (" off" if st is co else "") for st in (co, bp) if st.active]
    if not names:
        return "network settings: not applied on this machine" + (
            f"; an earlier pgw process left its record in {state_file} ('{RESTORE_COMMAND}' clears it)"
            if _recorded(state) else "")
    head = "network settings: applied (" + ", ".join(names) + ")"
    if not _recorded(state):
        return head + (f", not by pgw (no record in {state_file}: set by the operator or the image; pgw does not "
                       "change them back)")
    held = holders(state_file)
    back = f"previous values in {state_file}"
    if held:
        return head + (f" by pgw, held by {', '.join(map(str, held))}; {back}, put back when the last of them "
                       f"stops, or now with '{RESTORE_COMMAND}'")
    return head + (f" by a pgw process that ended without putting them back; {back}: the next pgw process adopts "
                   f"them, '{RESTORE_COMMAND}' puts them back now")


# ---- busy polling ------------------------------------------------------------------------------------------------
def busy_poll_us(env: Mapping[str, str] | None = None) -> tuple[int, bool]:
    """``(microseconds, explicit)``: ``PGW_BUSY_POLL_US`` when it is a number from 1 to 1000, else the default."""
    raw = (os.environ if env is None else env).get(ENV_BUSY_POLL_US, "").strip()
    try:
        us = int(raw)
    except ValueError:
        return BUSY_POLL_US, False
    return (us, True) if 1 <= us <= 1000 else (BUSY_POLL_US, False)


def _read_busy(proc_core: Path) -> dict[str, int] | None:
    try:
        return {k: int((proc_core / k).read_text().strip()) for k in _BUSY_KEYS}
    except (OSError, ValueError):
        return None


def _off(env: Mapping[str, str], name: str) -> bool:
    return env.get(name, "").strip().lower() in ("0", "off", "no", "false")


def fix_command(devices: Sequence[str] = (), *, route_file: Path = _PROC_ROUTE, sys_net: Path = _SYS_NET) -> str:
    """The one-time root command that sets both for this machine; it names the cards only when they are not the
    ones the helper finds by itself (the default routes' cards)."""
    auto: list[str] = []
    for d in default_route_devices(route_file):
        auto += physical_devices(d, sys_net)
    extra = "".join(f" --device {d}" for d in devices) if devices and set(devices) - set(auto) else ""
    return f"run 'sudo pgw sdk hold-idle --install{extra}' once"




_NEEDS = "changing it needs root or CAP_NET_ADMIN"


def _is_off(cur: Mapping[str, str]) -> bool:
    """Whether the card raises its receive interrupt at once: ``adaptive-rx`` and ``rx-usecs`` as wanted (or not
    offered). ``tx-usecs`` alone does not decide it."""
    return all(cur.get(k, "n/a") in ("n/a", v) for k, v in COALESCE_TARGET[:2])


def _coalesce(devices: Sequence[str], *, change: bool, admin: bool, fix: str, runner: Runner, state: dict[str, Any],
              which: Callable[[str], str | None], why: str = _NEEDS) -> NetStatus:
    name = "interrupt coalescing"
    if not devices:
        return NetStatus(name, "unsupported", "no network card found on the route to the service")
    if which("ethtool") is None:
        return NetStatus(name, "unsupported", "not changed (the ethtool program is not installed)",
                         "install the ethtool package" if admin else f"install the ethtool package, then {fix}")
    done: list[str] = []
    already: list[str] = []
    notes: list[str] = []
    denied = False
    offered = 0
    for dev in devices:
        rc, text = runner(["ethtool", "-c", dev])
        cur = parse_coalesce(text) if rc == 0 else {}
        if not any(v != "n/a" for v in cur.values()):
            notes.append(f"{dev}: the driver offers no coalescing setting")
            continue
        offered += 1
        todo = _settable(cur)
        if not todo or (not admin and _is_off(cur)):
            already.append(dev)
        elif not admin:
            denied = True
            notes.append(f"{dev}: " + ", ".join(f"{k} {cur[k]}" for k, _ in todo))
        elif not change:
            done.append(dev)
        else:
            ok, err = _set_pairs(dev, todo, runner)
            if ok:
                prev = state.setdefault("coalesce", {}).setdefault(dev, {})
                for k in ok:
                    prev.setdefault(k, cur[k])  # the first record of a value is the one kept
                done.append(dev)
            elif _is_off(cur):
                already.append(dev)  # only an option that does not decide it is left, and the driver refuses it
            if err:
                refused = [k for k, _ in todo if k not in ok]
                notes.append(f"{dev}: the driver refused " + ", ".join(refused) + f" ({_short(err)})"
                             + ("; adaptive-rx stays on, so the static values were left alone"
                                if "adaptive-rx" in refused else ""))
    note = ("; " + "; ".join(notes)) if notes else ""
    if denied:
        return NetStatus(name, "denied", "on, each message waits for the card's timer (" + "; ".join(notes)
                         + f"; {why})", fix)
    active = offered > 0 and len(already) + (len(done) if change else 0) == offered
    if done:
        return NetStatus(name, "set" if change else "on", ("off on " if change else "can be turned off on ")
                         + ", ".join(done + already) + ("" if change else " (the client does it at start)") + note,
                         active=active)
    if already:
        return NetStatus(name, "on", "off on " + ", ".join(already) + note, active=active)
    return NetStatus(name, "unsupported", "not changed (" + "; ".join(notes) + ")")


def _busy(*, change: bool, admin: bool, fix: str, env: Mapping[str, str], proc_core: Path, state: dict[str, Any],
          why: str = _NEEDS) -> NetStatus:
    name = "busy polling"
    want, explicit = busy_poll_us(env)
    cur = _read_busy(proc_core)
    if cur is None:
        return NetStatus(name, "unsupported", f"not changed ({proc_core}/busy_poll does not exist on this system)")
    if all(v == want for v in cur.values()) or (not explicit and all(v > 0 for v in cur.values())):
        return NetStatus(name, "on", f"sockets poll up to {cur['busy_read']} us before they sleep "
                         f"(net.core.busy_read {cur['busy_read']}, busy_poll {cur['busy_poll']})", active=True)
    if not admin:
        return NetStatus(name, "denied", f"off (net.core.busy_read {cur['busy_read']}, busy_poll {cur['busy_poll']}; "
                         f"{why})", fix)
    if not change:
        return NetStatus(name, "on", f"can be set to {want} us (the client does it at start)")
    had = "busy_poll" in state
    state.setdefault("busy_poll", dict(cur))
    try:
        for k in _BUSY_KEYS:
            (proc_core / k).write_text(f"{want}\n")
    except OSError as exc:
        if not had and _read_busy(proc_core) == cur:
            state.pop("busy_poll", None)
        return NetStatus(name, "unsupported", f"not changed ({proc_core} is not writable here: "
                         f"{exc.strerror or exc})")
    state["busy_set"] = want  # what pgw wrote: only this value is ever changed back
    return NetStatus(name, "set", f"sockets poll up to {want} us before they sleep (net.core.busy_read and "
                     f"busy_poll {want}; kernel CPU time while a socket waits)", active=True)


def _both(devices: Sequence[str], *, change: bool, runner: Runner, env: Mapping[str, str] | None, admin: bool | None,
          state_file: Path, proc_core: Path, which: Callable[[str], str | None], fix: str | None,
          holder: str | None = None, pid: int | None = None) -> tuple[NetStatus, NetStatus]:
    e = os.environ if env is None else env
    adm = has_net_admin() if admin is None else admin
    fx = fix_command(devices) if fix is None else fix
    if not sys.platform.startswith("linux"):
        return (NetStatus("interrupt coalescing", "unsupported", "not changed (Linux only)"),
                NetStatus("busy polling", "unsupported", "not changed (Linux only)"))

    def run(state: dict[str, Any], adm: bool, why: str) -> tuple[NetStatus, NetStatus]:
        try:
            co = (NetStatus("interrupt coalescing", "off", f"not changed ({ENV_COALESCE}=0)") if _off(e, ENV_COALESCE)
                  else _coalesce(devices, change=change, admin=adm, fix=fx, runner=runner, state=state, which=which,
                                 why=why))
        except Exception as exc:
            co = NetStatus("interrupt coalescing", "unsupported", f"not changed ({_short(str(exc))})")
        try:
            bp = (NetStatus("busy polling", "off", f"not changed ({ENV_BUSY_POLL}=0)") if _off(e, ENV_BUSY_POLL)
                  else _busy(change=change, admin=adm, fix=fx, env=e, proc_core=proc_core, state=state, why=why))
        except Exception as exc:
            bp = NetStatus("busy polling", "unsupported", f"not changed ({_short(str(exc))})")
        return co, bp

    if not (change and adm):
        return run({}, adm, _NEEDS)
    with _locked(state_file) as writable:
        if not writable:  # no owner could be recorded, so nothing is changed
            return run({}, False, f"not changed by this process: it cannot write {state_file.parent}, where the "
                       "previous values and their owner are recorded")
        state = _load(state_file)
        before = json.dumps(state, sort_keys=True)
        live = _live(state)
        if live or "holders" in state:
            state["holders"] = live  # holders whose process has ended are dropped
        out = run(state, True, _NEEDS)
        if holder and _recorded(state):  # pgw changed something (now or before): this process wants it kept
            me = os.getpid() if pid is None else pid
            state.setdefault("holders", {})[str(me)] = {"role": holder, "start": _proc_start(me)}
            if pid is None:
                release_at_exit(state_file=state_file, runner=runner, proc_core=proc_core)
        if json.dumps(state, sort_keys=True) != before:
            _save(state_file, state)
        return out


def apply(devices: Sequence[str], *, holder: str | None = None, pid: int | None = None, runner: Runner = _run,
          env: Mapping[str, str] | None = None, admin: bool | None = None, state_file: Path = STATE_FILE,
          proc_core: Path = _PROC_CORE, which: Callable[[str], str | None] = _which, fix: str | None = None
          ) -> tuple[NetStatus, NetStatus]:
    """Turn interrupt coalescing off on ``devices`` and busy polling on, where this process may and the switches
    allow; record the previous values. With ``holder`` (``"client"``, ``"helper"`` or ``"service"``) this process
    is added to the record's holders when pgw has changed something (now, or an earlier holder did), and
    :func:`release` runs at its exit (:func:`release_at_exit`); ``pid`` names another process as the holder
    (tests). Idempotent; never raises. Returns ``(coalescing, busy polling)``."""
    return _both(devices, change=True, runner=runner, env=env, admin=admin, state_file=state_file,
                 proc_core=proc_core, which=which, fix=fix, holder=holder, pid=pid)


def check(devices: Sequence[str], *, runner: Runner = _run, env: Mapping[str, str] | None = None,
          admin: bool | None = None, proc_core: Path = _PROC_CORE,
          which: Callable[[str], str | None] = _which, fix: str | None = None) -> tuple[NetStatus, NetStatus]:
    """What :func:`apply` would report, without changing anything (``pgw setup``'s check lines)."""
    return _both(devices, change=False, runner=runner, env=env, admin=admin, state_file=STATE_FILE,
                 proc_core=proc_core, which=which, fix=fix)


def _put_back(state: Mapping[str, Any], *, runner: Runner, state_file: Path, proc_core: Path) -> list[str]:
    """Put the recorded values back where the current value is still the one pgw set, and remove the record
    (kept when something could not be written). One line per thing restored or left."""
    out: list[str] = []
    failed = False
    target = dict(COALESCE_TARGET)
    for cmd in restore_commands(state):
        dev = cmd[2]
        pairs = list(zip(cmd[3::2], cmd[4::2], strict=False))
        rc, text = runner(["ethtool", "-c", dev])
        cur = parse_coalesce(text) if rc == 0 else {}
        mine = [(k, v) for k, v in pairs if cur.get(k, target[k]) == target[k]]
        if mine:
            ok, _ = _set_pairs(dev, mine, runner)
            failed |= len(ok) < len(mine)
            if ok:
                out.append(f"interrupt coalescing: {dev} back to " + ", ".join(f"{k} {v}" for k, v in mine if k in ok))
        other = [k for k, _ in pairs if cur.get(k, target[k]) != target[k]]
        if other:
            out.append(f"interrupt coalescing: {dev} " + ", ".join(f"{k} {cur[k]}" for k in other)
                       + " left as found (changed by someone else after pgw set it)")
    prev = state.get("busy_poll")
    if isinstance(prev, dict):
        try:
            vals = {k: int(prev[k]) for k in _BUSY_KEYS if k in prev}
            was, cur_b = state.get("busy_set"), _read_busy(proc_core) or {}
            back: dict[str, int] = {}
            kept: dict[str, int] = {}
            for k, v in vals.items():
                if isinstance(was, int) and k in cur_b and cur_b[k] != was:
                    kept[k] = cur_b[k]
                elif 0 <= v <= 1_000_000:
                    (proc_core / k).write_text(f"{v}\n")
                    back[k] = v
            if back:
                out.append("busy polling: back to " + ", ".join(f"net.core.{k} {v}" for k, v in back.items()))
            if kept:
                out.append("busy polling: " + ", ".join(f"net.core.{k} {v}" for k, v in kept.items())
                           + " left as found (changed by someone else after pgw set it)")
        except (OSError, ValueError, TypeError):
            failed = True
    if not failed:
        with contextlib.suppress(OSError):
            state_file.unlink()
    return out if not failed or any("back to" in ln for ln in out) else []


def restore(*, runner: Runner = _run, state_file: Path = STATE_FILE, proc_core: Path = _PROC_CORE) -> list[str]:
    """Put back the values recorded by :func:`apply` now, whoever holds them, and remove the record (``pgw sdk
    net-restore``). Returns one line per thing restored (empty: nothing was recorded, or this process may not).
    Never raises."""
    try:
        if not state_file.exists():
            return []
        with _locked(state_file):
            state = _load(state_file)
            return _put_back(state, runner=runner, state_file=state_file, proc_core=proc_core) if state else []
    except Exception:  # never fail the caller over a machine setting
        return []


def release(*, pid: int | None = None, only_holder: bool = False, runner: Runner = _run,
            state_file: Path = STATE_FILE, proc_core: Path = _PROC_CORE) -> list[str]:
    """Take this process (or ``pid``) off the record's holders and, when no running holder is left, put the
    recorded values back as :func:`restore` does. ``only_holder``: do nothing unless this process is a holder (the
    exit hook: a process never restores what it did not set or adopt). Returns the lines of what was restored
    (empty while another holder runs: see :func:`holders`). Never raises."""
    try:
        if not state_file.exists():
            return []
        with _locked(state_file) as writable:
            state = _load(state_file) if writable else {}
            if not state:
                return []
            live = _live(state)
            me = str(os.getpid() if pid is None else pid)
            if only_holder and me not in live:
                return []
            live.pop(me, None)
            if live:
                state["holders"] = live
                _save(state_file, state)
                return []
            return _put_back(state, runner=runner, state_file=state_file, proc_core=proc_core)
    except Exception:  # never fail the caller over a machine setting
        return []


_exit_lock = threading.Lock()
_exit_hooks: dict[tuple[int, str], Callable[[], None]] = {}


def release_at_exit(*, state_file: Path = STATE_FILE, runner: Runner = _run, proc_core: Path = _PROC_CORE,
                    signals: bool = True) -> None:
    """Make this process call :func:`release` when it ends: at a clean exit (``atexit``) and, with ``signals``,
    on SIGTERM when the program has no handler of its own (the settings are put back, then the signal ends the
    process as it would have). A process that is killed (SIGKILL) cannot: see the module text for the way back.
    Once per process and record; a forked child does not inherit the duty."""
    import atexit
    import signal

    me = os.getpid()
    key = (me, str(state_file))
    with _exit_lock:
        if key in _exit_hooks:
            return

        def hook() -> None:
            if os.getpid() == me:
                release(only_holder=True, runner=runner, state_file=state_file, proc_core=proc_core)

        _exit_hooks[key] = hook
    atexit.register(hook)
    if not signals:
        return
    try:
        if signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
            return  # the program handles SIGTERM itself: its clean exit runs the hook above

        def on_term(signum: int, _frame: Any) -> None:
            for (p, _), h in list(_exit_hooks.items()):
                if p == os.getpid():
                    h()
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

        signal.signal(signal.SIGTERM, on_term)
    except (ValueError, OSError):  # not the main thread: the atexit hook still runs
        pass
