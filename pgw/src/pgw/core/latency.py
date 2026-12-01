"""Machine settings that decide the round-trip time of the trip lane on a fast link, shared by the client and the
provider (timing only: nothing here changes a byte on the wire or a computed value).

* :func:`hold_idle_states`: keeps the CPUs out of their deep idle states for the life of the process by holding
  ``/dev/cpu_dma_latency`` at 0 (the kernel's PM QoS request; it ends when the file is closed). Measured on AWS,
  GPU host and a 32-vCPU client in one zone: the lane's round trip fell from about 0.45 ms to 0.10 ms with the hold
  on both ends. The device is root-only on most systems, so an unprivileged process cannot hold it: one root helper
  per machine (``pgw sdk hold-idle``, which writes :data:`HELPER_PID_FILE`) holds it for every process, since the
  request is machine-wide. :func:`idle_states` reports what applies without changing anything but a probe.
* :func:`cpu_cores`: the physical cores of the CPUs this process may use (hyperthread siblings grouped), for the
  split between the mask factory and the decode threads (:mod:`pgw.sdk.profile`).
* :func:`cpu_list` / :func:`parse_cpu_list`: ``0-11,16-27`` both ways.
"""

from __future__ import annotations

import contextlib
import os
import struct
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

__all__ = ["DMA_LATENCY_DEV", "HELPER_PID_FILE", "IDLE_FIX", "IdleStatus", "cpu_cores", "cpu_list",
           "hold_idle_states", "idle_held", "idle_states", "parse_cpu_list", "release_idle_states"]

DMA_LATENCY_DEV = Path("/dev/cpu_dma_latency")
#: Written by ``pgw sdk hold-idle`` (root) while it holds the device for the whole machine.
HELPER_PID_FILE = Path("/run/pgw/idle-hold.pid")
_CPU_SYS = Path("/sys/devices/system/cpu")
#: The one-line fix shown when the hold is not permitted.
IDLE_FIX = ("run 'sudo pgw sdk hold-idle --install' once (one root helper then holds it for every process of this "
            "machine), or start this process as root or in a privileged container")

_fd: int | None = None


@dataclass(frozen=True)
class IdleStatus:
    """``state``: ``held`` (by this process), ``helper`` (by ``pgw sdk hold-idle``), ``none`` (the machine exposes
    no deep idle state: nothing to hold), ``denied`` (not permitted: see ``fix``), ``unsupported`` (no such device:
    not Linux, or a sandbox), ``off`` (turned off by the caller)."""

    state: str
    detail: str
    fix: str = ""

    @property
    def ok(self) -> bool:
        return self.state in ("held", "helper", "none")

    def line(self) -> str:
        return self.detail + (f". Fix: {self.fix}" if self.fix else "")


def _has_deep_idle(sys_cpu: Path = _CPU_SYS) -> bool:
    """Whether the kernel's idle driver offers a state deeper than polling (``cpuidle/state1`` of any CPU)."""
    try:
        return any((d / "cpuidle" / "state1").exists() for d in sys_cpu.glob("cpu[0-9]*"))
    except OSError:
        return False


def _helper_alive(pid_file: Path = HELPER_PID_FILE) -> bool:
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # it exists and belongs to root
    except OSError:
        return False
    return True


def _open_hold(dev: Path) -> int:
    fd = os.open(dev, os.O_WRONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        os.write(fd, struct.pack("@i", 0))
    except OSError:
        os.close(fd)
        raise
    return fd


def _status(dev: Path, sys_cpu: Path, pid_file: Path, *, keep: bool) -> IdleStatus:
    global _fd
    if not sys.platform.startswith("linux") or not dev.exists():
        if _helper_alive(pid_file):
            return IdleStatus("helper", "CPU idle states: held at 0 by the pgw sdk hold-idle helper")
        return IdleStatus("unsupported", f"CPU idle states: not held ({dev} does not exist on this system)")
    if keep and _fd is not None:
        return IdleStatus("held", f"CPU idle states: held at 0 ({dev}) while this process runs")
    try:
        fd = _open_hold(dev)
    except OSError as exc:
        if _helper_alive(pid_file):
            return IdleStatus("helper", "CPU idle states: held at 0 by the pgw sdk hold-idle helper")
        if not _has_deep_idle(sys_cpu):
            return IdleStatus("none", "CPU idle states: this machine exposes no deep idle state, nothing to hold")
        return IdleStatus("denied", f"CPU idle states: not held ({dev}: {exc.strerror or exc}; each round trip "
                                    "waits for a CPU to wake, about 0.35 ms on a same-zone link)", IDLE_FIX)
    if keep:
        _fd = fd
        return IdleStatus("held", f"CPU idle states: held at 0 ({dev}) while this process runs")
    os.close(fd)
    return IdleStatus("held", f"CPU idle states: can be held at 0 ({dev} is writable)")


def hold_idle_states(dev: Path = DMA_LATENCY_DEV, *, sys_cpu: Path = _CPU_SYS, pid_file: Path = HELPER_PID_FILE
                     ) -> IdleStatus:
    """Hold the CPUs' idle states at 0 until this process ends (idempotent; never raises)."""
    return _status(dev, sys_cpu, pid_file, keep=True)


def idle_states(dev: Path = DMA_LATENCY_DEV, *, sys_cpu: Path = _CPU_SYS, pid_file: Path = HELPER_PID_FILE
                ) -> IdleStatus:
    """What :func:`hold_idle_states` would report, without keeping the hold (``pgw setup``'s check)."""
    return _status(dev, sys_cpu, pid_file, keep=False)


def idle_held(*, sys_cpu: Path = _CPU_SYS, pid_file: Path = HELPER_PID_FILE) -> IdleStatus:
    """Whether the CPUs' idle states are held at 0 for this process right now, without trying to hold them:
    ``held`` (this process holds the device), ``helper`` (``pgw sdk hold-idle`` runs), ``none`` (Linux, and the
    kernel offers no deep idle state: nothing to hold), else ``denied`` (cores of an idle machine go to sleep)."""
    if _fd is not None:
        return IdleStatus("held", "CPU idle states: held at 0 while this process runs")
    if _helper_alive(pid_file):
        return IdleStatus("helper", "CPU idle states: held at 0 by the pgw sdk hold-idle helper")
    try:
        cpus = sys.platform.startswith("linux") and any(sys_cpu.glob("cpu[0-9]*"))
    except OSError:
        cpus = False
    if cpus and not _has_deep_idle(sys_cpu):
        return IdleStatus("none", "CPU idle states: this machine exposes no deep idle state, nothing to hold")
    return IdleStatus("denied", "CPU idle states are not held on this machine", IDLE_FIX)


def release_idle_states() -> None:
    """Drop this process's hold (tests; the kernel drops it at exit anyway)."""
    global _fd
    if _fd is not None:
        with contextlib.suppress(OSError):
            os.close(_fd)
        _fd = None


def cpu_list(cpus: Iterable[int]) -> str:
    """``[0, 1, 2, 8]`` -> ``"0-2,8"``."""
    out: list[str] = []
    run: list[int] = []
    for c in [*sorted(set(cpus)), None]:
        if run and (c is None or c != run[-1] + 1):
            out.append(str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}")
            run = []
        if c is not None:
            run.append(c)
    return ",".join(out)


def parse_cpu_list(text: str) -> tuple[int, ...]:
    """``"0-2,8"`` -> ``(0, 1, 2, 8)`` (bad parts are ignored)."""
    out: set[int] = set()
    for part in text.replace(" ", "").split(","):
        a, sep, b = part.partition("-")
        try:
            lo = int(a)
            hi = int(b) if sep else lo
        except ValueError:
            continue
        if 0 <= lo <= hi < 1 << 16:
            out.update(range(lo, hi + 1))
    return tuple(sorted(out))


def cpu_cores(allowed: Iterable[int] | None = None, sys_cpu: Path = _CPU_SYS) -> list[tuple[int, ...]]:
    """The physical cores of the CPUs this process may run on (its affinity mask), each as the sorted tuple of its
    logical CPUs, in the order of their first CPU. Without topology information every CPU is its own core."""
    if allowed is None:
        try:
            allowed = os.sched_getaffinity(0)
        except (AttributeError, OSError):
            allowed = range(os.cpu_count() or 1)
    mine = sorted(set(allowed))
    seen: set[int] = set()
    cores: list[tuple[int, ...]] = []
    for c in mine:
        if c in seen:
            continue
        sib: tuple[int, ...] = (c,)
        try:
            raw = (sys_cpu / f"cpu{c}" / "topology" / "thread_siblings_list").read_text()
            sib = tuple(x for x in parse_cpu_list(raw.strip()) if x in mine) or (c,)
        except OSError:
            pass
        if c not in sib:
            sib = (c,)
        seen.update(sib)
        cores.append(sib)
    return cores
