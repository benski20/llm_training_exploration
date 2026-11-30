"""Plain (local) masks on a laptop: factory rate, time to the first masks, and whether the factory slows decoding.

Three measurements on a real pack (CPU only; nothing leaves the machine):

``rate``
    slots/s of the plain mask generator (``W8 r`` for every linear, the ``u W`` check words; no store writes) on the
    standard schedule (K32) or the fused schedule (K56 pair masks from the derived fused tables), with ``--threads``
    torch threads. ``--first`` also times a cold start: weights opened, generator built, the first ``--first``
    slots made (what a first request waits for when no stock exists).

``decode-sim``
    A stand-in for the gateway decoding on a round-trip-bound link: per trip ``--work-ms`` of single-threaded CPU
    work then ``--rtt-ms`` of waiting (a network round trip), ``--trips`` trips per pass plus ``--pass-work-ms`` per
    pass (e.g. the draft model with speculation). Runs it alone, then next to a factory process (``rate --forever``
    at ``--nice`` with ``--threads``), and reports the pass time both ways and the factory's slots/s meanwhile. The
    factory must not make passes slower; it should use the time the gateway waits.

    ONEDNN_MAX_CPU_ISA=AVX2 python benchmarks/plain_laptop_bench.py decode-sim --pack PACK --threads 3 --nice 19

``first-masks``
    The SDK's factory child with the library's plain defaults on an empty store: time to the first segment in stock
    and to ``--stock`` slots (what a first request waits for without ``pgw sdk prepare``).

Writes JSON with ``--json``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _generator(pack_path: str, schedule: str) -> tuple[Any, Any]:
    from pgw.modelpack import ModelPack

    pack = ModelPack.open(pack_path)
    if schedule == "standard":
        from pgw.factory.generator import MaskGenerator

        return pack, MaskGenerator(pack, "K32A12C27", device="cpu")
    from pgw.engine.fused2 import migration_multipliers
    from pgw.factory.fused2_gen import Fused2MaskGenerator
    from pgw.modelpack.fused2_weights import derive_fused2_weights

    w = derive_fused2_weights(pack, multipliers=migration_multipliers(pack, 8, head=True), sigma=False, head=True)
    return pack, Fused2MaskGenerator(w, "K56A12C53", device="cpu", lane_fingerprint="00" * 32, pack=pack)


def _make(gen: Any, schedule: str, slots: int) -> None:
    if schedule == "standard":
        from pgw.core.prng import new_seed

        for _ in gen.generate(new_seed(), slots, checks=1):
            pass
    else:
        from pgw.factory.fused2_gen import _NullStore

        gen.generate_into_store(_NullStore(), slots)


def rate(a: argparse.Namespace) -> dict[str, Any]:
    import torch

    if a.nice:
        os.nice(a.nice)
    if getattr(a, "idle", False):  # SCHED_IDLE: runs only on otherwise idle CPUs (threads created later inherit it)
        os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    _pack, gen = _generator(a.pack, a.schedule)
    out: dict[str, Any] = {"schedule": a.schedule, "threads": a.threads, "build_s": round(time.perf_counter() - t0, 2)}
    if a.first:
        t1 = time.perf_counter()
        _make(gen, a.schedule, a.first)
        out["first_slots"] = a.first
        out["first_s"] = round(time.perf_counter() - t1, 2)
        out["cold_first_s"] = round(time.perf_counter() - t0, 2)
    else:
        _make(gen, a.schedule, min(16, a.slots))  # warm-up
    progress = Path(a.progress) if a.progress else None
    made, t2 = 0, time.perf_counter()
    while True:
        _make(gen, a.schedule, a.slots)
        made += a.slots
        dt = time.perf_counter() - t2
        if progress is not None:
            progress.write_text(json.dumps({"slots": made, "seconds": dt}))
        if not a.forever:
            break
    out["slots"] = made
    out["slots_per_s"] = round(made / dt, 2)
    return out


def _calibrate(work_ms: float) -> int:
    import numpy as np

    x = np.random.default_rng(0).standard_normal((96, 96))
    n, t = 1, 0.0
    while t < 0.05:
        n *= 2
        t0 = time.perf_counter()
        for _ in range(n):
            x @ x
        t = time.perf_counter() - t0
    return max(1, round(n * (work_ms / 1e3) / t))


def _passes(a: argparse.Namespace, reps: int, per_pass: int) -> list[float]:
    import numpy as np

    x = np.random.default_rng(0).standard_normal((96, 96))
    out = []
    for _ in range(a.passes):
        t0 = time.perf_counter()
        for _ in range(a.trips):
            for _ in range(reps):
                x @ x
            time.sleep(a.rtt_ms / 1e3)
        for _ in range(per_pass):
            x @ x
        out.append(time.perf_counter() - t0)
    return out


def decode_sim(a: argparse.Namespace) -> dict[str, Any]:
    reps = _calibrate(a.work_ms)
    per_pass = round(reps * a.pass_work_ms / max(a.work_ms, 1e-9)) if a.pass_work_ms else 0
    ideal = a.trips * (a.work_ms + a.rtt_ms) / 1e3 + a.pass_work_ms / 1e3
    alone = _passes(a, reps, per_pass)
    out: dict[str, Any] = {"trips": a.trips, "rtt_ms": a.rtt_ms, "work_ms": a.work_ms, "pass_work_ms": a.pass_work_ms,
                           "ideal_pass_s": round(ideal, 3), "threads": a.threads, "nice": a.nice,
                           "schedule": a.schedule, "isa": os.environ.get("ONEDNN_MAX_CPU_ISA", "native"),
                           "sched_idle": bool(a.idle)}
    out["alone"] = {"pass_s_median": round(statistics.median(alone), 4), "pass_s_max": round(max(alone), 4)}
    with tempfile.TemporaryDirectory() as td:
        prog = Path(td) / "progress.json"
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
        cmd = [sys.executable, __file__, "rate", "--pack", a.pack, "--schedule", a.schedule, "--threads",
               str(a.threads), "--nice", str(a.nice), "--slots", str(a.slots), "--forever", "--progress", str(prog)]
        if a.idle:
            cmd.append("--idle")
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL)  # noqa: S603 - this script
        try:
            while not prog.exists():  # the factory is warm (weights loaded, first segment made)
                if p.poll() is not None:
                    raise SystemExit("factory process failed")
                time.sleep(0.2)
            s0 = json.loads(prog.read_text())
            t0 = time.perf_counter()
            busy = _passes(a, reps, per_pass)
            el = time.perf_counter() - t0
            s1 = json.loads(prog.read_text())
        finally:
            p.terminate()
            p.wait(timeout=30)
    made, secs = s1["slots"] - s0["slots"], s1["seconds"] - s0["seconds"]
    out["with_factory"] = {"pass_s_median": round(statistics.median(busy), 4), "pass_s_max": round(max(busy), 4),
                           "seconds": round(el, 1), "factory_slots": made,
                           "factory_slots_per_s": round(made / secs, 2) if made and secs > 0 else 0.0}
    out["slowdown_median"] = round(statistics.median(busy) / statistics.median(alone) - 1.0, 4)
    return out


def first_masks(a: argparse.Namespace) -> dict[str, Any]:
    """The SDK's own factory child (:class:`pgw.sdk.factory.FactoryProcess`) with the library's plain defaults
    (:class:`pgw.sdk.options.SDKOptions`) on a fresh store: seconds until the first segment is in stock (process
    start, weights opened, first segment generated, encrypted and committed) and until ``--stock`` slots are."""
    from pgw.maskstore.admin import open_store
    from pgw.maskstore.config import MaskStoreSettings
    from pgw.maskstore.keys import write_key_file
    from pgw.modelpack import ModelPack
    from pgw.sdk.factory import FactoryPlan, FactoryProcess
    from pgw.sdk.options import SDKOptions

    o = SDKOptions()
    with ModelPack.open(a.pack) as pk:
        fp = pk.fingerprint
    ring = "K32A12C27"
    with tempfile.TemporaryDirectory(dir=a.tmp) as td:
        root = Path(td)
        kek, ctr = root / "masks.kek", root / "masks.counter"
        write_key_file(kek)
        seg = min(o.segment_slots, a.target)
        threads = a.threads or o.threads
        plan = FactoryPlan(model="bench", pack_path=Path(a.pack), ring=ring, state_dir=root / "factory",
                           store_root=root / "masks", kek_file=kek, counter_file=ctr, scheme="plain",
                           check_field="p31", masked_head=False, workers=o.workers, threads=threads, nice=o.nice,
                           target_slots=a.target, low_water_slots=a.target - seg, segment_slots=seg,
                           first_segment_slots=min(o.first_segment_slots, seg), demand_file=root / "factory" /
                           "demand.json")
        store = open_store(MaskStoreSettings(root=root / "masks", key_provider="file", key_file=kek, counter="file",
                                             counter_file=ctr, allow_no_external_counter=False, low_water_slots=1))
        t0 = time.monotonic()
        fac = FactoryProcess(plan, poll_s=0.5).start()
        out: dict[str, Any] = {"threads": threads, "nice": o.nice, "segment_slots": seg,
                               "first_segment_slots": plan.first_segment_slots, "target": a.target,
                               "isa": os.environ.get("ONEDNN_MAX_CPU_ISA", "native"), "steps": []}
        try:
            last = 0
            while time.monotonic() - t0 < a.timeout:
                n = int(store.available_slots(fp, ring))
                if n != last:
                    out["steps"].append({"t_s": round(time.monotonic() - t0, 2), "slots": n})
                    last = n
                    if "first_s" not in out:
                        out["first_s"] = round(time.monotonic() - t0, 2)
                        out["first_slots"] = n
                if n >= a.stock:
                    out["stock_s"] = round(time.monotonic() - t0, 2)
                    out["stock_slots"] = n
                    break
                time.sleep(0.1)
        finally:
            fac.stop(timeout_s=10)
            store.close()
            log = root / "factory" / "factory.log"
            out["factory_log_tail"] = log.read_text(errors="replace")[-1500:] if log.exists() else None
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rate", "decode-sim"):
        s = sub.add_parser(name)
        s.add_argument("--pack", required=True)
        s.add_argument("--schedule", choices=["standard", "fused"], default="standard")
        s.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
        s.add_argument("--nice", type=int, default=0)
        s.add_argument("--slots", type=int, default=64)
        s.add_argument("--json", default=None)
        s.add_argument("--idle", action="store_true", help="factory at SCHED_IDLE (Linux) instead of only niceness")
    r = sub.choices["rate"]
    r.add_argument("--first", type=int, default=0, help="time a cold start up to this many slots")
    r.add_argument("--forever", action="store_true")
    r.add_argument("--progress", default=None)
    d = sub.choices["decode-sim"]
    d.add_argument("--trips", type=int, default=25)  # 0.5B: 4 x 24 layers + 1 = 97; fewer keeps the run short
    d.add_argument("--rtt-ms", type=float, default=26.0)
    d.add_argument("--work-ms", type=float, default=2.0)
    d.add_argument("--pass-work-ms", type=float, default=0.0)
    d.add_argument("--passes", type=int, default=12)
    f = sub.add_parser("first-masks")
    f.add_argument("--pack", required=True)
    f.add_argument("--threads", type=int, default=0, help="default: the library's (CPUs - 1)")
    f.add_argument("--target", type=int, default=512)
    f.add_argument("--stock", type=int, default=256, help="stop once this many slots are in stock")
    f.add_argument("--timeout", type=float, default=900.0)
    f.add_argument("--tmp", default=None, help="directory for the temporary store")
    f.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    out = rate(a) if a.cmd == "rate" else decode_sim(a) if a.cmd == "decode-sim" else first_masks(a)
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
