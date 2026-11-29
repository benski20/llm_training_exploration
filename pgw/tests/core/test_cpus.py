"""available_cpus: the cgroup quota and PGW_CPUS bound the host's count (a pod with 8 vCPUs on a 384-core host)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pgw.core import cpus


def test_cgroup_v2_and_v1_limits(tmp_path: Path) -> None:
    (tmp_path / "cpu.max").write_text("800000 100000\n")
    assert cpus.cgroup_cpu_limit(tmp_path) == 8.0
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cpus.cgroup_cpu_limit(tmp_path) is None
    v1 = tmp_path / "v1"
    (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("250000")
    (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000")
    assert cpus.cgroup_cpu_limit(v1) == 2.5
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("-1")
    assert cpus.cgroup_cpu_limit(v1) is None
    assert cpus.cgroup_cpu_limit(tmp_path / "missing") is None


def test_available_cpus_takes_the_smallest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpus.os, "sched_getaffinity", lambda _pid: set(range(384)), raising=False)
    monkeypatch.setattr(cpus, "cgroup_cpu_limit", lambda: 7.5)
    monkeypatch.delenv(cpus.ENV, raising=False)
    cpus.available_cpus.cache_clear()
    assert cpus.available_cpus() == 8  # the quota rounded up, not the host's 384
    monkeypatch.setenv(cpus.ENV, "4")
    cpus.available_cpus.cache_clear()
    assert cpus.available_cpus() == 4
    monkeypatch.setattr(cpus, "cgroup_cpu_limit", lambda: None)
    monkeypatch.delenv(cpus.ENV)
    cpus.available_cpus.cache_clear()
    assert cpus.available_cpus() == 384
    cpus.available_cpus.cache_clear()
