"""The CPUs this process may actually use.

``os.cpu_count()`` is the host's count. In a container limited by a CPU quota (cgroup ``cpu.max`` / CFS quota,
how RunPod, Kubernetes and Docker ``--cpus`` limit pods) it can be far larger than what the process gets: a
client pod with 8 vCPUs saw 384, and thread pools sized from that oversubscribed its 8 cores many times over.
:func:`available_cpus` is the smallest of the affinity mask, the cgroup quota (rounded up) and ``PGW_CPUS``
(an explicit override).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

__all__ = ["available_cpus", "cgroup_cpu_limit"]

ENV = "PGW_CPUS"


def cgroup_cpu_limit(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    """The CPU quota of this process's cgroup in CPUs (v2 ``cpu.max``, else v1 CFS quota), or None if unlimited."""
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            return int(quota) / int(period)
        return None
    except (OSError, ValueError):
        pass
    try:
        q = int((root / "cpu" / "cpu.cfs_quota_us").read_text())
        p = int((root / "cpu" / "cpu.cfs_period_us").read_text())
        return q / p if q > 0 and p > 0 else None
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=1)
def available_cpus() -> int:
    """CPUs usable here: min(affinity, cgroup quota rounded up, ``PGW_CPUS``); at least 1."""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    lim = cgroup_cpu_limit()
    if lim is not None:
        n = min(n, max(1, math.ceil(lim)))
    raw = os.environ.get(ENV, "").strip()
    if raw.isdigit() and int(raw) > 0:
        n = min(n, int(raw)) if lim is not None else int(raw)
    return max(1, n)
