"""The mask box's worker processes (pgw.maskbox.workers): single use across workers and laptops, lowest stock first
with segments in flight, lane builds in the background, a crashed worker restarted, thread / worker defaults.

A real box (plain source on the CPU, tiny pack) with two worker processes and three paired laptops."""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pgw.maskbox.common import LaneSpec
from tests.maskbox.test_maskbox import RING, Laptop, _lane, _wait

pytestmark = pytest.mark.timeout(600)

CAP = 64


@pytest.fixture(scope="module")
def wbox(tiny_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    from pgw.maskbox.server import BoxConfig, MaskBox

    b = MaskBox(BoxConfig(state_dir=tmp_path_factory.mktemp("wbox"), packs=(tiny_pack_dir,), device="cpu",
                          allow_cpu=True, host="127.0.0.1", port=0, stock_slots=CAP, segment_slots=16,
                          source="plain", poll_s=0.2, workers=2))
    assert b.workers == 2 and b.threads >= 1
    b.start()
    try:
        yield b
    finally:
        b.stop()


@pytest.fixture(scope="module")
def wlaptops(wbox: Any, tiny_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Laptop]]:
    lane = _lane(tiny_pack_dir)
    out = [Laptop(tmp_path_factory.mktemp(f"wlaptop-{n}"), wbox, lane) for n in ("a", "b", "c")]
    try:
        yield out
    finally:
        for lap in out:
            lap.close()


def _queued(box: Any, lap: Laptop, spec: LaneSpec) -> int:
    from pgw.core.ring import RingParams

    rec = box.registry.laptops()[lap.pairing.laptop_id]
    return int(box.sink(lap.pairing.laptop_id, rec).available_slots(spec.fingerprint, RingParams.from_name(RING)))


def _full(box: Any, laptops: list[Laptop], spec: LaneSpec) -> bool:
    return all(_queued(box, lap, spec) >= CAP for lap in laptops) and not box._inflight


def test_workers_make_unique_segments_for_every_laptop(wbox: Any, wlaptops: list[Laptop],
                                                       tiny_pack_dir: Path) -> None:
    """Every segment has its own id and seed (no two workers, no two laptops share one), is sealed to exactly its
    laptop's store, signed, and both workers made some."""
    from pgw.factory.sinks import read_segment_header

    spec = _lane(tiny_pack_dir)
    _wait(lambda: _full(wbox, wlaptops, spec), 300)
    ids: list[str] = []
    factories: set[str] = set()
    hashes: list[str] = []
    for lap in wlaptops:
        files = sorted(wbox.outbox(lap.pairing.laptop_id).glob("*.pgwm"))
        assert sum(read_segment_header(f)["slots"] for f in files) <= CAP + 16  # back-pressure (one segment over)
        for f in files:
            h = read_segment_header(f)
            assert h["destination"] == lap.store.store_id
            assert f.with_name(f.name + ".sig").is_file()
            ids.append(h["segment_id"])
            factories.add(h["factory_id"])
            lap.store.import_segment(f)  # authenticated, sealed to this laptop, signed by the box
        hashes += [r[0] for r in lap.store.conn.execute("SELECT seed_hash FROM segments")]
    assert len(ids) == len(set(ids)) >= 3 * 2
    assert len(hashes) == len(ids) and len(set(hashes)) == len(hashes)  # no seed twice, across laptops too
    assert {f"maskbox-{wbox.box_id}-w0", f"maskbox-{wbox.box_id}-w1"} <= factories
    for lap in wlaptops:  # nothing staged is left behind in the workers' staging stores
        exp = wbox.laptop_dir(lap.pairing.laptop_id) / "export"
        assert not list(exp.glob(".staging-w*/**/*.pgwm"))
    st = wbox.status()
    assert st["workers"]["workers"] == 2 and all(p["alive"] for p in st["workers"]["processes"])


def _paused(box: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """No new jobs (the workers look busy) and none in flight: the box's choices can be inspected."""
    monkeypatch.setattr(box.pool, "idle", lambda: [])
    _wait(lambda: not box._jobs, 120)


def test_lowest_stock_first_counts_segments_in_flight(wbox: Any, wlaptops: list[Laptop], tiny_pack_dir: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _lane(tiny_pack_dir)
    _wait(lambda: _full(wbox, wlaptops, spec), 300)
    _paused(wbox, monkeypatch)
    a, b, c = (lap.pairing.laptop_id for lap in wlaptops)
    key = spec.key
    saved = wbox.cfg.stock_slots
    wbox.cfg.stock_slots = 10**6
    try:
        with wbox._mu:
            wbox._inflight[(a, key)] = 10**5  # A has a large segment on its way: B and C come first
            wbox._inflight[(b, key)] = 50
        lid, _rec, _ln = wbox._pick(wbox._sync())
        assert lid == c
        wbox._inflight[(c, key)] = 100
        lid, _rec, _ln = wbox._pick(wbox._sync())
        assert lid == b
    finally:
        with wbox._mu:
            for lid in (a, b, c):
                wbox._inflight.pop((lid, key), None)
        wbox.cfg.stock_slots = saved


def test_segment_size_ramps_with_stock(wbox: Any, wlaptops: list[Laptop], tiny_pack_dir: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.maskbox import server

    _paused(wbox, monkeypatch)
    spec = _lane(tiny_pack_dir)
    ln = wbox.lanes[spec.key]
    lap = wlaptops[0]
    rec = wbox.registry.laptops()[lap.pairing.laptop_id]
    saved = (wbox.cfg.segment_slots, wbox.cfg.stock_slots)
    wbox.cfg.segment_slots, wbox.cfg.stock_slots = 1024, 10**6
    try:
        q = _queued(wbox, lap, spec)
        wbox.report_stock(lap.pairing.laptop_id, {spec.key: 0})
        assert wbox._segment_slots(lap.pairing.laptop_id, rec, ln) == max(server._RAMP_SLOTS, q)
        wbox.report_stock(lap.pairing.laptop_id, {spec.key: 300})
        assert wbox._segment_slots(lap.pairing.laptop_id, rec, ln) == min(q + 300, ln.gen.max_segment_slots())
        wbox.report_stock(lap.pairing.laptop_id, {spec.key: 5000})
        assert wbox._segment_slots(lap.pairing.laptop_id, rec, ln) == min(1024, ln.gen.max_segment_slots())
    finally:
        wbox.cfg.segment_slots, wbox.cfg.stock_slots = saved
        wbox.report_stock(lap.pairing.laptop_id, {spec.key: 0})


def test_a_lane_build_does_not_stall_another_lane(wbox: Any, wlaptops: list[Laptop], tiny_pack_dir: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """A second lane whose build hangs (a first start provisioning a model) while the first lane's laptops keep
    getting segments."""
    spec = _lane(tiny_pack_dir)
    slow = LaneSpec(spec.fingerprint, spec.pack_fingerprint, RING, "ring", model="tiny-slow")
    assert slow.key != spec.key
    release = threading.Event()
    real = wbox._build

    def build(ln: Any) -> None:
        if ln.spec.key == slow.key:
            assert release.wait(120)
        real(ln)

    monkeypatch.setattr(wbox, "_build", build)
    c = wlaptops[2]
    c.http.json("POST", "/lanes", {"lane": slow.to_dict()})
    try:
        _wait(lambda: slow.key in wbox.lanes and wbox.lanes[slow.key].status == "building", 60)
        a = wlaptops[0]
        made = wbox.lanes[spec.key].segments
        for s in a.http.json("GET", "/outbox")["segments"]:  # laptop A drains its outbox: the box refills it
            if s["name"].endswith(".pgwm"):
                a.http.json("DELETE", f"/outbox/{s['name']}")
        _wait(lambda: wbox.lanes[spec.key].segments >= made + 2, 120)
        assert wbox.lanes[slow.key].status == "building"
    finally:
        release.set()
    _wait(lambda: wbox.lanes[slow.key].status == "ready", 120)


def test_a_crashed_worker_is_restarted(wbox: Any, wlaptops: list[Laptop], tiny_pack_dir: Path) -> None:
    pool = wbox.pool
    pid = pool.status()["processes"][0]["pid"]
    os.kill(pid, signal.SIGKILL)
    _wait(lambda: pool.restarts[0] >= 1 and pool.status()["processes"][0]["alive"]
          and pool.status()["processes"][0]["pid"] != pid, 120)
    spec = _lane(tiny_pack_dir)
    a = wlaptops[0]
    made = wbox.lanes[spec.key].segments
    for s in a.http.json("GET", "/outbox")["segments"]:
        if s["name"].endswith(".pgwm"):
            a.http.json("DELETE", f"/outbox/{s['name']}")
    _wait(lambda: wbox.lanes[spec.key].segments >= made + 2, 120)
    assert not wbox._jobs or all(j[2] > 0 for j in wbox._jobs.values())


def test_worker_and_thread_defaults(tiny_pack_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.core.cpus import available_cpus
    from pgw.maskbox.server import BoxConfig, MaskBox

    cpus = available_cpus()
    kw: dict[str, Any] = {"packs": (tiny_pack_dir,), "device": "cpu", "allow_cpu": True, "host": "127.0.0.1",
                          "port": 0, "source": "plain"}
    b = MaskBox(BoxConfig(state_dir=tmp_path / "a", **kw))
    assert (b.workers, b.threads) == (0, cpus)  # plain (a GPU box): segments in the box process, every CPU
    b = MaskBox(BoxConfig(state_dir=tmp_path / "b", workers=2, **kw))
    assert (b.workers, b.threads) == (2, max(1, cpus // 2))
    b = MaskBox(BoxConfig(state_dir=tmp_path / "c", workers=3, threads=2, **kw))
    assert (b.workers, b.threads) == (3, 2)


def test_box_hint_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """auto: the box builds the fused hint itself on a CPU with an exact int8 GEMM, else from the provider's H."""
    import importlib

    from pgw.maskbox.encrypted import box_hint_source

    ringmm = importlib.import_module("pgw.core.ringmm")  # the package also exports a function of that name

    monkeypatch.setattr(ringmm, "cpu_int8_available", lambda: True)
    assert box_hint_source("auto", True) == "local"
    monkeypatch.setattr(ringmm, "cpu_int8_available", lambda: False)
    assert box_hint_source("auto", True) == "provider"
    assert box_hint_source("provider", True) == "provider" and box_hint_source("local", True) == "local"
    assert box_hint_source("auto", False) == "local" and box_hint_source("provider", False) == "local"


def test_workers_start_quickly(wbox: Any) -> None:
    """Both workers came up (spawned interpreters) and answered ready."""
    t0 = time.monotonic()
    _wait(lambda: all(p["ready"] for p in wbox.pool.status()["processes"]), 60)
    assert time.monotonic() - t0 < 60
