"""The "same-zone server" performance profile: the machine settings a fast, low-latency link to the provider needs,
chosen by ``pgw setup`` from its link test and applied by the client at start with nothing for the customer to set.

Measured on AWS at Qwen2.5-7B (GPU host and a 16-core / 32-vCPU client in one availability zone; 13.9 tokens/s):

1. **Thread split.** The mask factory must not use every core: with it on every CPU a token took 65 % longer. The
   factory gets the physical cores that are left after :func:`reserved_cores` (4 from 12 cores) are kept for the
   decode thread, its check helper, the connection's polling thread and the draft model; one single-thread
   factory process per core (12 on that client, fewer when memory or the stock's disk carry fewer:
   :func:`pgw.sdk.sizing.plain_layout`), all pinned to those cores (both hyperthreads) where the OS allows.
2. **Polling instead of sleeping** between the messages of a token: ``PGW_LANE_SPIN_AUTO_US=4000`` on the client
   (the provider's ``PGW_SERVICE_LANE_READ_SPIN_US=1000`` is set by the provider: :mod:`pgw.service.server`). Each
   costs a busy core while an answer is generated, which is why the profile is not applied on a slow link.
3. **CPU idle states** held at 0 (:func:`pgw.core.latency.hold_idle_states`): the round trip fell from about
   0.45 ms to 0.10 ms. Needs root or the ``pgw sdk hold-idle`` helper; reported once when not permitted.

4. **The network card and socket polling** (:mod:`pgw.core.nettune`): interrupt coalescing off on the card that
   routes to the provider, and socket busy polling (50 us). Measured as one unit, on both machines, at Qwen2.5-32B:
   the lane's share fell from 63.8 to 51.5 ms per token; not measured at 7B. Either one alone gives the gain, so
   the one this process may set is enough. Needs root or CAP_NET_ADMIN, else the same helper. They are
   machine-wide: a client that set them (or found them set by another pgw process) is a holder in
   ``/run/pgw/net-tune.json`` and puts the recorded previous values back at its clean exit and on SIGTERM when it
   is the last holder (other clients and the helper count); ``sudo pgw sdk net-restore`` puts them back at once.

The choice (:func:`choose_profile`, a pure function): the profile applies when the handshake round trip is at most
:data:`SAME_ZONE_RTT_MS`, the measured throughput (when the provider serves the probe) is at least
:data:`FAST_LINK_MBIT` each way, and the machine has at least :data:`MIN_CPUS` CPUs. A laptop or a slow link keeps
the standard settings.

Overrides (every setting stays overridable): ``PGW_PROFILE=off`` (never), ``PGW_PROFILE=same-zone`` (always, without
a setup), ``PGW_MASK_THREADS`` / ``mask_threads``, ``PGW_LANE_SPIN_AUTO_US``, ``PGW_IDLE_HOLD=0``,
``PGW_NIC_COALESCE=0``, ``PGW_BUSY_POLL=0``, ``PGW_BUSY_POLL_US``, ``PGW_PIN=0`` (no pinning) or
``PGW_PIN=1`` (also pin the calling process to the decode CPUs, which ``pgw serve`` does by itself).
Nothing here changes what is sent or computed.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pgw.core import latency, nettune
from pgw.sdk.sizing import reserved_cores

__all__ = ["FAST_LINK_MBIT", "LANE_SPIN_AUTO_US", "MIN_CPUS", "OTHER_ZONE_RTT_MS", "SAME_ZONE", "SAME_ZONE_RTT_MS",
           "STANDARD", "ProfileChoice", "ThreadSplit", "active", "apply", "aws_size_for", "choose_profile",
           "cpus_needed", "machine_split", "pin_process", "placement", "reserved_cores", "thread_split",
           "use_measured"]

log = logging.getLogger(__name__)

SAME_ZONE = "same-zone"
STANDARD = "standard"
#: TCP handshake round trip (the least of 10) at or under which the link counts as same-zone. Same-zone links
#: measure 0.1-0.3 ms; another zone of the same region 0.5-2 ms.
SAME_ZONE_RTT_MS = 0.5
#: Above this the machine is clearly not in the provider's zone.
OTHER_ZONE_RTT_MS = 1.0
#: Measured throughput each way (when the provider serves the probe) the profile needs.
FAST_LINK_MBIT = 1000.0
#: Fewer CPUs than this is a laptop-class machine: no core to spare for polling.
MIN_CPUS = 8
#: The client's adaptive reply-polling cap in microseconds (``PGW_LANE_SPIN_AUTO_US``; 400 without the profile).
LANE_SPIN_AUTO_US = 4000
ENV_PROFILE = "PGW_PROFILE"
ENV_IDLE = "PGW_IDLE_HOLD"
ENV_PIN = "PGW_PIN"
#: AWS compute-optimised sizes with AMX (c7i): vCPUs -> size.
AWS_C7I = ((4, "c7i.xlarge"), (8, "c7i.2xlarge"), (16, "c7i.4xlarge"), (32, "c7i.8xlarge"), (48, "c7i.12xlarge"),
           (64, "c7i.16xlarge"), (96, "c7i.24xlarge"), (192, "c7i.48xlarge"))


@dataclass(frozen=True)
class ProfileChoice:
    name: str  # SAME_ZONE or STANDARD
    reason: str

    @property
    def same_zone(self) -> bool:
        return self.name == SAME_ZONE


def choose_profile(rtt_ms: float, down_mbit: float | None, up_mbit: float | None, cpus: int,
                   override: str = "auto") -> ProfileChoice:
    """The profile for a link (handshake round trip in ms, measured throughput or ``None``) and a machine."""
    ov = (override or "auto").strip().lower()
    if ov in ("off", "0", "standard", "no", "false"):
        return ProfileChoice(STANDARD, f"turned off ({ENV_PROFILE}={override})")
    if ov in (SAME_ZONE, "on", "1", "same_zone"):
        return ProfileChoice(SAME_ZONE, f"forced ({ENV_PROFILE}={override})")
    if cpus < MIN_CPUS:
        return ProfileChoice(STANDARD, f"{cpus} CPU(s) is fewer than the {MIN_CPUS} the same-zone settings need")
    if rtt_ms > SAME_ZONE_RTT_MS:
        return ProfileChoice(STANDARD, f"round trip {rtt_ms:.2f} ms is above {SAME_ZONE_RTT_MS:g} ms")
    slow = [v for v in (down_mbit, up_mbit) if v is not None and v < FAST_LINK_MBIT]
    if slow:
        return ProfileChoice(STANDARD, f"throughput {min(slow):.0f} Mbit/s is below {FAST_LINK_MBIT:.0f} Mbit/s")
    return ProfileChoice(SAME_ZONE, f"round trip {rtt_ms:.2f} ms, {cpus} CPUs")


def placement(rtt_ms: float) -> tuple[str, str]:
    """``(verdict, plain sentence)`` for a measured round trip: ``same`` zone, ``near`` (unclear) or ``far``."""
    if rtt_ms <= SAME_ZONE_RTT_MS:
        return "same", "same data centre as the service"
    if rtt_ms <= OTHER_ZONE_RTT_MS:
        return "near", ("close to the service, but slower than a machine in its availability zone would be "
                        "(compare zone IDs such as use1-az4; zone names differ per account)")
    return "far", "this machine is not in the service's availability zone"


# ---- the thread split --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ThreadSplit:
    """Which CPUs make masks and which decode. ``pinned`` is false when the CPUs cannot be told apart (a CPU quota
    instead of a CPU set): the thread count still applies."""

    factory_threads: int
    factory_cpus: tuple[int, ...]
    decode_cpus: tuple[int, ...]
    cores: int
    pinned: bool = True

    def public(self) -> dict[str, Any]:
        return {"factory_threads": self.factory_threads, "factory_cpus": latency.cpu_list(self.factory_cpus),
                "decode_cpus": latency.cpu_list(self.decode_cpus), "cores": self.cores, "pinned": self.pinned}


# Physical cores kept for decoding (the decode thread, its check helper, the polling thread, the draft model): 4
# from 12 cores, 3 from 8, 2 from 4, else 1; never every core. Defined with the mask sizing, which uses the same
# rule for the factory's budget while a request decodes on a machine without this profile.


def thread_split(cores: Sequence[Sequence[int]], quota_cpus: int | None = None) -> ThreadSplit:
    """The split for ``cores`` (each the logical CPUs of one physical core, :func:`pgw.core.latency.cpu_cores`):
    the last :func:`reserved_cores` cores decode, the others make masks with one thread per core. ``quota_cpus``:
    a container CPU quota smaller than the CPU set (the count is scaled down and nothing is pinned)."""
    cs = [tuple(sorted(c)) for c in cores if c]
    n = len(cs)
    logical = sum(len(c) for c in cs)
    if n == 0:
        return ThreadSplit(1, (), (), 0, False)
    if quota_cpus is not None and quota_cpus < logical:
        eff = max(1, round(n * quota_cpus / logical))
        return ThreadSplit(max(1, eff - reserved_cores(eff)), (), (), eff, False)
    keep = reserved_cores(n)
    fac, dec = cs[:n - keep], cs[n - keep:]
    return ThreadSplit(max(1, len(fac)), tuple(c for core in fac for c in core),
                       tuple(c for core in dec for c in core), n, bool(dec))


_split_lock = threading.Lock()
_split: ThreadSplit | None = None


def machine_split(refresh: bool = False) -> ThreadSplit:
    """This machine's split, computed once per process (before any pinning narrows the affinity mask)."""
    global _split
    with _split_lock:
        if _split is None or refresh:
            from pgw.core.cpus import cgroup_cpu_limit

            cores = latency.cpu_cores()
            lim = cgroup_cpu_limit()
            _split = thread_split(cores, None if lim is None else max(1, int(lim)))
        return _split


def cpus_needed(threads: int, smt: int = 2) -> int:
    """vCPUs of a machine whose split leaves ``threads`` factory threads (``smt`` hyperthreads per core)."""
    cores = threads + 1
    while cores - reserved_cores(cores) < threads:
        cores += 1
    return cores * max(1, smt)


def aws_size_for(vcpus: int) -> str:
    """The smallest AMX-capable compute-optimised AWS size with at least ``vcpus`` vCPUs."""
    for n, name in AWS_C7I:
        if n >= vcpus:
            return name
    return AWS_C7I[-1][1]


# ---- applying it -------------------------------------------------------------------------------------------
_applied: dict[str, Any] | None = None
_apply_lock = threading.Lock()


_measured: ProfileChoice | None = None


def use_measured(choice: ProfileChoice | None) -> None:
    """``pgw setup``: the profile it has just chosen from its own link test applies to the clients this process
    starts from now on (its downloads, its first stock and first answer), before the choice is saved."""
    global _measured
    _measured = choice


def _override() -> str:
    return os.environ.get(ENV_PROFILE, "auto").strip().lower() or "auto"


def saved_choice(state_dir: Path | None, model: str | None, service_url: str | None) -> ProfileChoice:
    """What ``pgw setup`` chose on this machine for this provider (``model``'s record, else any model's), under
    the ``PGW_PROFILE`` override."""
    from pgw.sdk.setup import saved_setup

    ov = _override()
    if ov != "auto":
        return choose_profile(0.0, None, None, MIN_CPUS, ov)
    if _measured is not None:  # pgw setup is running in this process and has just measured the link
        return _measured
    models = saved_setup(state_dir).get("models")
    recs = list(models.items()) if isinstance(models, dict) else []
    recs.sort(key=lambda kv: kv[0] != model)
    for _, rec in recs:
        prof = rec.get("profile") if isinstance(rec, dict) else None
        if isinstance(prof, dict) and (service_url is None or rec.get("service_url") == service_url):
            return ProfileChoice(SAME_ZONE if prof.get("name") == SAME_ZONE else STANDARD,
                                 str(prof.get("reason") or "chosen by pgw setup"))
    return ProfileChoice(STANDARD, "pgw setup has not measured this link")


_STANDARD_NET = "not changed (set on the same-zone server profile only)"


def net_settings(service_url: str | None, same_zone: bool, *, change: bool
                 ) -> tuple[nettune.NetStatus, nettune.NetStatus]:
    """The network card's interrupt coalescing and socket busy polling for the link to ``service_url``: set
    (``change``) or only checked, on the same-zone profile; left alone otherwise. Never raises."""
    if not same_zone:
        return (nettune.NetStatus("interrupt coalescing", "off", _STANDARD_NET),
                nettune.NetStatus("busy polling", "off", _STANDARD_NET))
    try:
        devs = nettune.route_devices(nettune.service_address(service_url))
        return nettune.apply(devs, holder="client") if change else nettune.check(devs)
    except Exception as exc:
        why = f"not changed ({exc})"
        return (nettune.NetStatus("interrupt coalescing", "unsupported", why),
                nettune.NetStatus("busy polling", "unsupported", why))


def pin_process(split: ThreadSplit | None = None) -> bool:
    """Keep this process on the decode CPUs (threads started later inherit it). Call it before the client
    starts; the factory child pins itself to its own CPUs. False when there is nothing to pin or the OS refuses."""
    sp = split or machine_split()
    if not sp.pinned or not sp.decode_cpus or os.environ.get(ENV_PIN, "").strip() == "0":
        return False
    try:
        os.sched_setaffinity(0, set(sp.decode_cpus))
    except (AttributeError, OSError) as exc:
        log.info("performance profile: this process was not pinned to CPUs %s (%s)",
                 latency.cpu_list(sp.decode_cpus), exc)
        return False
    log.info("performance profile: this process runs on CPUs %s (the mask factory on %s)",
             latency.cpu_list(sp.decode_cpus), latency.cpu_list(sp.factory_cpus))
    return True


def apply(state_dir: Path | None, model: str | None, service_url: str | None) -> dict[str, Any]:
    """Apply the profile of this machine to the process (once; later calls return the same public record, which
    the status view shows). Sets only what is not already set in the environment."""
    global _applied
    with _apply_lock:
        if _applied is not None:
            return _applied
        choice = saved_choice(state_dir, model, service_url)
        rec: dict[str, Any] = {"name": choice.name, "reason": choice.reason}
        if not choice.same_zone:
            log.info("performance profile: standard (%s)", choice.reason)
            if _override() != "auto":  # turned off: put back what the profile changed, unless a process holds it
                for line in nettune.release():
                    log.info("performance profile: %s (restored)", line)
            _applied = rec
            return rec
        split = machine_split()
        rec.update(split.public())
        log.info("performance profile: same-zone server (%s); PGW_PROFILE=off turns it off", choice.reason)
        log.info("performance profile: %d mask factory thread(s)%s", split.factory_threads,
                 f" on CPUs {latency.cpu_list(split.factory_cpus)}, decoding on CPUs "
                 f"{latency.cpu_list(split.decode_cpus)}" if split.pinned else " (CPU quota: nothing pinned)")
        had = os.environ.get("PGW_LANE_SPIN_AUTO_US", "").strip()
        os.environ.setdefault("PGW_LANE_SPIN_AUTO_US", str(LANE_SPIN_AUTO_US))
        rec["lane_spin_auto_us"] = os.environ["PGW_LANE_SPIN_AUTO_US"]
        log.info("performance profile: the connection polls for replies up to %s us%s", rec["lane_spin_auto_us"],
                 " (PGW_LANE_SPIN_AUTO_US from the environment)" if had else "")
        if os.environ.get(ENV_IDLE, "").strip() == "0":
            idle = latency.IdleStatus("off", f"CPU idle states: not held ({ENV_IDLE}=0)")
        else:
            idle = latency.hold_idle_states()
        rec["idle_states"] = idle.state
        if idle.fix:
            rec["idle_fix"] = idle.fix
        (log.info if idle.ok or idle.state == "off" else log.warning)("performance profile: %s", idle.line())
        co, bp = net_settings(service_url, True, change=True)
        rec["nic_coalesce"], rec["busy_poll"] = co.state, bp.state
        enough = nettune.effective(co, bp)  # either one in effect gives the whole gain
        rec["net"] = "applied" if enough else "not applied"
        for st in (co, bp):
            (log.warning if st.state == "denied" and not enough else log.info)("performance profile: %s", st.line())
        if not enough and (co.fix or bp.fix):
            rec["net_fix"] = co.fix or bp.fix
        with contextlib.suppress(Exception):
            log.info("performance profile: %s", nettune.owner_line(co, bp))
        if os.environ.get(ENV_PIN, "").strip() == "1":
            rec["process_pinned"] = pin_process(split)
        _applied = rec
        return rec


def active() -> dict[str, Any] | None:
    """The record :func:`apply` returned in this process (``None``: not applied yet)."""
    return _applied


def factory_cpus(total_threads: int) -> tuple[int, ...]:
    """The CPUs the factory child is pinned to: the split's factory CPUs when the profile is active, pinning is
    allowed and ``total_threads`` (workers x threads) fit on them; else ``()`` (no pinning)."""
    rec = _applied
    if not rec or rec.get("name") != SAME_ZONE or os.environ.get(ENV_PIN, "").strip() == "0":
        return ()
    sp = machine_split()
    if not sp.pinned or total_threads > len(sp.factory_cpus):
        return ()
    return sp.factory_cpus


def _reset() -> None:
    """Forget what was applied (tests)."""
    global _applied, _measured, _split
    _applied = None
    _measured = None
    _split = None
    latency.release_idle_states()
