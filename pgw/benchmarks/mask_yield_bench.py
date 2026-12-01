#!/usr/bin/env python
"""Request-aware mask production (``PGW_MASK_YIELD``, :mod:`pgw.factory.pacing`), measured without a GPU: the
plain-mask factory's real segment path at model widths beside the client's real decode path.

A child process makes plain-mask segments in a loop (``benchmarks/factory_segment_bench.py``'s synthetic weights
at ``--shape`` widths, ``--factory-layers`` layers, ``--factory-threads`` threads, the generator's real path with
the factory's throttle and yield gate). Beside it, ``benchmarks/decode_cpu_bench.py`` is run once per condition
and round (every argument after ``--`` goes to it):

``alone``     the factory process stopped (SIGSTOP): the decode by itself
``beside``    the factory producing at full rate, no directive (``PGW_MASK_YIELD=0``)
``pause``     the directive a client writes while a request decodes and the stock covers it: ``threads = 0``,
              refreshed every half second, removed when the decode ends
``slow``      the directive of a long answer: ``threads = --slow-threads``

The conditions are interleaved over ``--rounds`` rounds (this machine's other load drifts) and separated by
``--gap-s`` seconds in which the factory runs at full rate, as between two requests. Reported per condition: the
decode's native time per round trip (``decode_native_totals.native_local_us_per_trip``, with ``--lane-proc``) and
wall time per token (median and best over the rounds), and what the factory made meanwhile (slot-equivalents of
its ``--factory-layers`` layers per second, from the gate's own counters).

    PGW_BENCH_VOCAB=8192 PYTHONPATH=src python benchmarks/mask_yield_bench.py --shape 32b --factory-threads 2 \\
        --rounds 3 --work /dev/shm/yield-bench --json out.json -- --preset 32b --layers 2 --local off \\
        --masked-head --float-ops native --lane-proc --native-env --prime --wnorm-frac 0.3 --tokens 64 \\
        --repeat 3 --service-delay-ms 0.2 --window 8 --window-ahead --chunked

Memory at 32B widths: about 1 GB for the factory's two layers plus the decode bench's own (its pack is built
once under ``--work`` and reused). ``--factory-cpus`` / ``--decode-cpus`` pin the two sides (``taskset`` lists).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # this checkout's pgw, not an installed one
sys.path.insert(0, str(HERE))

CONDITIONS = ("alone", "beside", "pause", "slow")


def factory_child(args: argparse.Namespace) -> int:
    """The factory process: segments in a loop until SIGTERM, paced by the gate on ``--yield-dir``."""
    if args.factory_cpus:
        from pgw.core.latency import parse_cpu_list

        with contextlib.suppress(AttributeError, OSError, ValueError):
            os.sched_setaffinity(0, set(parse_cpu_list(args.factory_cpus)))
    import torch
    from factory_segment_bench import NullStore, SynthPack

    from pgw.core.settings import ring_from_setting
    from pgw.factory.generator import MaskGenerator
    from pgw.factory.governor import FactoryStopped, Throttle
    from pgw.factory.pacing import YieldGate

    torch.set_num_threads(args.factory_threads)
    work = Path(args.work)
    pack = SynthPack(args.shape, args.factory_layers, "memory", work)
    thr = Throttle()
    thr.gate = YieldGate(Path(args.yield_dir), full_threads=args.factory_threads)
    signal.signal(signal.SIGTERM, lambda *_: thr.stop_event.set())
    gen = MaskGenerator(pack, ring_from_setting(args.ring), device="cpu", check_field="p31", throttle=thr)
    store = NullStore()
    (work / "factory.ready").write_text(gen.backend)
    try:
        while not thr.stop_event.is_set():
            thr.gate.begin_segment(thr.stop_event)
            thr.check()
            gen.generate_into_store(store, args.slots, factory_id="bench")
            thr.gate.end_segment()
    except FactoryStopped:
        pass
    return 0


def _stats(yield_dir: Path) -> dict[str, float]:
    from pgw.factory.pacing import read_stats

    return read_stats(yield_dir)


def run_decode(args: argparse.Namespace, decode_args: list[str], out: Path) -> dict[str, Any]:
    cmd = [sys.executable, str(HERE / "decode_cpu_bench.py"), *decode_args, "--workdir", str(Path(args.work) / "dec"),
           "--json", str(out)]
    if args.decode_cpus:
        cmd = ["taskset", "-c", args.decode_cpus, *cmd]
    with contextlib.suppress(OSError):
        out.unlink()
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603 - this repository's bench
    if r.returncode != 0 or not out.exists():
        raise SystemExit(f"decode_cpu_bench failed ({r.returncode}):\n{r.stderr[-3000:]}")
    return dict(json.loads(out.read_text()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="32b")
    ap.add_argument("--factory-layers", type=int, default=2)
    ap.add_argument("--factory-threads", type=int, default=2)
    ap.add_argument("--slow-threads", type=int, default=1)
    ap.add_argument("--slots", type=int, default=128, help="slots per factory segment")
    ap.add_argument("--ring", default="K32A8")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gap-s", type=float, default=3.0, help="full-rate time between two decodes (a request gap)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--factory-cpus", default="", help="CPU list of the factory process (default: not pinned)")
    ap.add_argument("--decode-cpus", default="", help="CPU list of the decode bench (default: not pinned)")
    ap.add_argument("--work", default="/dev/shm/pgw-yield-bench")  # noqa: S108
    ap.add_argument("--json", default="")
    ap.add_argument("--yield-dir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args, rest = ap.parse_known_args()
    decode_args = [a for a in rest if a != "--"]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if args.child:
        return factory_child(args)
    from pgw.factory.pacing import clear_directive, write_directive

    conds = [c for c in args.conditions.split(",") if c]
    if set(conds) - set(CONDITIONS):
        raise SystemExit(f"unknown conditions {conds}")
    ydir = work / "yield"
    ydir.mkdir(exist_ok=True)
    for f in ydir.glob("*.json"):
        f.unlink()
    with contextlib.suppress(OSError):
        (work / "factory.ready").unlink()
    print("building the decode bench's pack (first run only) ...", flush=True)
    run_decode(args, [*decode_args, "--tokens", "2", "--repeat", "1"] if "--tokens" not in decode_args
               else decode_args, work / "warm.json")
    child = subprocess.Popen(  # noqa: S603 - this script
        [sys.executable, __file__, "--child", "--yield-dir", str(ydir), "--work", str(work), "--shape", args.shape,
         "--factory-layers", str(args.factory_layers), "--factory-threads", str(args.factory_threads),
         "--slots", str(args.slots), "--ring", args.ring, "--factory-cpus", args.factory_cpus])
    rows: dict[str, list[dict[str, Any]]] = {c: [] for c in conds}
    try:
        t0 = time.monotonic()
        while not (work / "factory.ready").exists():
            if child.poll() is not None or time.monotonic() - t0 > 600:
                raise SystemExit("the factory child did not start")
            time.sleep(0.2)
        print(f"factory child ready (backend {(work / 'factory.ready').read_text()}, {args.factory_threads} threads)",
              flush=True)
        time.sleep(max(5.0, args.gap_s))  # its first segment (probes, page faults)
        for rnd in range(args.rounds):
            for cond in conds:
                stop = threading.Event()
                thr = {"pause": 0, "slow": args.slow_threads}.get(cond)

                def refresh(thr: int | None = thr, stop: threading.Event = stop) -> None:
                    while not stop.is_set():
                        write_directive(ydir, thr, mode="bench")
                        stop.wait(0.5)

                t = threading.Thread(target=refresh, daemon=True) if cond in ("pause", "slow") else None
                if cond == "alone":
                    child.send_signal(signal.SIGSTOP)
                if t is not None:
                    t.start()
                    time.sleep(0.1)
                a, ta = _stats(ydir), time.monotonic()
                try:
                    res = run_decode(args, decode_args, work / "run.json")
                finally:
                    b, tb = _stats(ydir), time.monotonic()
                    stop.set()
                    if t is not None:
                        t.join()
                    clear_directive(ydir)
                    if cond == "alone":
                        child.send_signal(signal.SIGCONT)
                nat = (res.get("decode_native_totals") or {}).get("native_local_us_per_trip")
                row = {"round": rnd, "native_us_per_trip": nat,
                       "wall_ms_per_token": res["median"]["wall_ms_per_token"],
                       "cpu_ms_per_token": res["median"]["cpu_ms_per_token"],
                       "phases_us_per_trip": res.get("decode_native_phases_us_per_trip"),
                       "factory_slots_per_s": round((b["slots_total"] - a["slots_total"]) / (tb - ta), 2),
                       "factory_paused_s": round(b["paused_s"] - a["paused_s"], 1), "decode_run_s": round(tb - ta, 1)}
                rows[cond].append(row)
                print(f"round {rnd} {cond:7s}: native {nat} us/trip, wall {row['wall_ms_per_token']:.2f} ms/token; "
                      f"factory {row['factory_slots_per_s']:.2f} slots/s, paused {row['factory_paused_s']:.1f} of "
                      f"{row['decode_run_s']:.1f} s", flush=True)
                g0, tg = _stats(ydir), time.monotonic()
                time.sleep(args.gap_s)  # the gap between two requests: the factory at full rate
                g1 = _stats(ydir)
                row["gap_factory_slots_per_s"] = round((g1["slots_total"] - g0["slots_total"])
                                                       / (time.monotonic() - tg), 2)
    finally:
        with contextlib.suppress(OSError):
            child.send_signal(signal.SIGCONT)
        child.terminate()
        try:
            child.wait(30)
        except subprocess.TimeoutExpired:
            child.kill()
    summary: dict[str, Any] = {}
    print(f"\n{'condition':9s} {'native us/trip':>22s} {'wall ms/token':>22s} {'factory slots/s':>16s} "
          f"{'in the gaps':>12s}")
    for cond in conds:
        rs = rows[cond]
        if not rs:
            continue
        nat = [float(r["native_us_per_trip"]) for r in rs if r["native_us_per_trip"] is not None]
        wall = [float(r["wall_ms_per_token"]) for r in rs]
        summary[cond] = {
            "native_us_per_trip_median": round(statistics.median(nat), 1) if nat else None,
            "native_us_per_trip_best": round(min(nat), 1) if nat else None,
            "wall_ms_per_token_median": round(statistics.median(wall), 2),
            "wall_ms_per_token_best": round(min(wall), 2),
            "factory_slots_per_s": round(statistics.median(r["factory_slots_per_s"] for r in rs), 2),
            "gap_factory_slots_per_s": round(statistics.median(r["gap_factory_slots_per_s"] for r in rs), 2)}
        s = summary[cond]
        print(f"{cond:9s} {s['native_us_per_trip_median']!s:>12s} ({s['native_us_per_trip_best']!s:>7s}) "
              f"{s['wall_ms_per_token_median']:>12.2f} ({s['wall_ms_per_token_best']:>7.2f}) "
              f"{s['factory_slots_per_s']:>16.2f} {s['gap_factory_slots_per_s']:>12.2f}")
    print("(median over the rounds, best in brackets; factory slots are slot-equivalents of its "
          f"{args.factory_layers} layers)")
    if args.json:
        Path(args.json).write_text(json.dumps({"args": vars(args), "decode_args": decode_args, "rows": rows,
                                               "summary": summary}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
