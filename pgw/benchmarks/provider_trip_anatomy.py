#!/usr/bin/env python3
# ruff: noqa: B023
"""Where a provider trip's time goes on one GPU (7B shapes, random int8 weights: only shapes matter for time).

Three parts, all on public shapes and random data (GPU only):

``--sweep``
    Device time of the fused ring GEMV alone per (linear shape, rows) for a grid of launch configurations
    (``sum`` and ``stream`` tiles, split-K, warps): 20 launches in one CUDA graph, best of 3 replays, so the host's
    launch rate does not bound it. Every configuration is bit-compared with the service's current choice first.
    Prints the current choice, the best one and the memory rate (weight bytes / time), and with ``--emit-table``
    writes the winners as a launch table (``PGW_SERVICE_TRITON_GEMV_TABLE`` / ``DEVICE_TABLES`` format).

``--anatomy``
    Wall time of one trip the way the lane serves it (copy the body into the pinned buffer, launch the graph,
    spin on the stream, copy the reply out) for graph shapes that differ in one node each:
    ``full`` = [H2D, (zero), GEMV, D2H] (what the lane captures today), ``no_zero`` (split-K 1: no fill node, no
    atomics), ``gemv`` (device buffers only), ``h2d_gemv``, ``gemv_d2h``, ``copies`` (H2D + D2H, no kernel) and
    ``empty`` (one 4-byte copy: the launch + wait floor).

``--json FILE`` writes everything measured.

Usage (GPU host, from ``pgw/``)::

    PYTHONPATH=src python benchmarks/provider_trip_anatomy.py --sweep --anatomy --rows 1,2,3,4,6 --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any

import torch

SHAPES_7B = {"qkv": (4608, 3584), "o": (3584, 3584), "gate_up": (37888, 3584), "down": (3584, 18944),
             "head": (152064, 3584)}
SHAPES_32B = {"qkv": (7168, 5120), "o": (5120, 5120), "gate_up": (55296, 5120), "down": (5120, 27648),
              "head": (152064, 5120)}


def sweep_configs(rows: int, m: int) -> list[Any]:
    from pgw.core.triton_gemv import GemvConfig

    out = []
    if rows == 1:
        for bn in (256, 512, 1024, 2048):
            for bm in (4, 8, 16, 32, 64):
                if bm * bn > 65536 or bm * bn < 2048:
                    continue
                for warps in (4, 8):
                    for split in (1, 2, 4, 8):
                        out.append(GemvConfig(1, bm, bn, split, warps))
    for bm in (8, 16, 32, 64):
        for bn in (32, 64, 128, 256):
            for warps in (4, 8):
                if rows * bm * bn > 64 * 32 * warps or bm * bn < 32 * warps:
                    continue
                for split in (1, 2, 4, 8):
                    out.append(GemvConfig(rows, bm, bn, split, warps, stream=True))
    return out


def run_sweep(dev: torch.device, shapes: dict[str, tuple[int, int]], rows_list: list[int],
              quick: bool) -> tuple[list[dict[str, Any]], list[Any]]:
    from pgw.core.ringmm import pad_weight_cuda
    from pgw.core.triton_gemv import TableRule, gemv_config, graph_time_ms, ring_gemv

    gen = torch.Generator().manual_seed(0)
    res: list[dict[str, Any]] = []
    rules: list[Any] = []
    for lin, (m, n) in shapes.items():
        w = pad_weight_cuda(torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=gen), dev)
        nw = int(w.shape[1])
        for rows in rows_list:
            x = torch.randint(-(1 << 31), 1 << 31, (rows, n), dtype=torch.int32, generator=gen).to(dev)
            y = torch.empty((rows, m), dtype=torch.int32, device=dev)
            base = gemv_config(rows, m, nw, dev)
            want = ring_gemv(x, w, 32, n=n, m=m, config=base).clone()
            t_base = graph_time_ms(lambda: ring_gemv(x, w, 32, n=n, m=m, out=y, config=base), dev) * 1e3
            times: dict[str, float] = {str(base): round(t_base, 2)}
            best, t_best = base, t_base
            cands = sweep_configs(rows, m)
            if quick:
                cands = cands[::3]
            for c in cands:
                if c == base:
                    continue
                try:
                    if not torch.equal(ring_gemv(x, w, 32, n=n, m=m, config=c), want):
                        print(f"MISMATCH {lin} rows={rows} {c}", file=sys.stderr)
                        continue
                    t = graph_time_ms(lambda c=c: ring_gemv(x, w, 32, n=n, m=m, out=y, config=c), dev, reps=10) * 1e3
                except Exception as exc:
                    print(f"  skip {lin} rows={rows} {c}: {type(exc).__name__}: {str(exc)[:80]}", file=sys.stderr)
                    continue
                times[str(c)] = round(t, 2)
                if t < t_best:
                    best, t_best = c, t
            # confirm the winner with the baseline's repetitions
            if best != base:
                t_best = graph_time_ms(lambda: ring_gemv(x, w, 32, n=n, m=m, out=y, config=best), dev) * 1e3
            top = sorted(times.items(), key=lambda kv: kv[1])[:6]
            gbs = m * nw / (t_best * 1e-6) / 1e9
            print(f"{lin:<8} {m}x{n} rows={rows}: service {t_base:7.1f} us  best {t_best:7.1f} us ({gbs:4.0f} GB/s)  "
                  f"{base} -> {best}", flush=True)
            res.append({"linear": lin, "m": m, "n": n, "nw": nw, "rows": rows, "service_us": round(t_base, 2),
                        "best_us": round(t_best, 2), "service_config": str(base), "best_config": str(best),
                        "gb_per_s": round(gbs, 1), "top": top})
            if best != base and t_best * 1.03 < t_base:
                rules.append(TableRule(rows, best, (m, m), (nw, nw), f"{lin} {m}x{n}: {t_base:.1f} -> {t_best:.1f} us"))
        torch.cuda.empty_cache()
    return res, rules


def _wall(g: Any, stream: Any, h_in: torch.Tensor, body: torch.Tensor, h_out: torch.Tensor, sink: torch.Tensor,
          iters: int) -> dict[str, float]:
    samples = []
    # the capture stream is made current: newer torch replays a graph on the current stream, not the capture one
    with torch.cuda.stream(stream):
        for it in range(iters + 20):
            t = time.perf_counter_ns()
            h_in.copy_(body)
            g.replay()
            while not stream.query():
                pass
            sink.copy_(h_out)
            dt = time.perf_counter_ns() - t
            if it >= 20:
                samples.append(dt / 1e3)
    s = sorted(samples)
    return {"mean_us": round(statistics.fmean(s), 1), "p50_us": round(s[len(s) // 2], 1),
            "p90_us": round(s[int(len(s) * 0.9)], 1)}


def run_anatomy(dev: torch.device, shapes: dict[str, tuple[int, int]], rows_list: list[int],
                iters: int) -> list[dict[str, Any]]:
    from pgw.core.ringmm import pad_weight_cuda
    from pgw.core.triton_gemv import GemvConfig, gemv_config, ring_gemv

    gen = torch.Generator().manual_seed(1)
    res: list[dict[str, Any]] = []
    stream = torch.cuda.Stream(dev)  # type: ignore[no-untyped-call]
    pool = torch.cuda.graph_pool_handle()
    for lin, (m, n) in shapes.items():
        w = pad_weight_cuda(torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=gen), dev)
        nw = int(w.shape[1])
        for rows in rows_list:
            h_in = torch.zeros((rows, n), dtype=torch.int32, pin_memory=True)
            h_out = torch.zeros((rows, m), dtype=torch.int32, pin_memory=True)
            body = torch.randint(-(1 << 31), 1 << 31, (rows, n), dtype=torch.int32, generator=gen)
            sink = torch.zeros((rows, m), dtype=torch.int32)
            d_in = torch.zeros((rows, n), dtype=torch.int32, device=dev)
            d_out = torch.zeros((rows, m), dtype=torch.int32, device=dev)
            h4, d4 = torch.zeros(1, dtype=torch.int32, pin_memory=True), torch.zeros(1, dtype=torch.int32, device=dev)
            cfg = gemv_config(rows, m, nw, dev)
            cfg1 = GemvConfig(cfg.block_r, cfg.block_m, cfg.block_n, 1, cfg.num_warps, cfg.dot, cfg.stream)

            def full(c: Any = cfg) -> None:
                d_in.copy_(h_in, non_blocking=True)
                ring_gemv(d_in, w, 32, n=n, m=m, out=d_out, config=c)
                h_out.copy_(d_out, non_blocking=True)

            def gemv() -> None:
                ring_gemv(d_in, w, 32, n=n, m=m, out=d_out, config=cfg)

            def h2d_gemv() -> None:
                d_in.copy_(h_in, non_blocking=True)
                ring_gemv(d_in, w, 32, n=n, m=m, out=d_out, config=cfg)

            def gemv_d2h() -> None:
                ring_gemv(d_in, w, 32, n=n, m=m, out=d_out, config=cfg)
                h_out.copy_(d_out, non_blocking=True)

            def copies() -> None:
                d_in.copy_(h_in, non_blocking=True)
                h_out.copy_(d_out, non_blocking=True)

            def empty() -> None:
                d4.copy_(h4, non_blocking=True)

            row: dict[str, Any] = {"linear": lin, "m": m, "n": n, "rows": rows, "config": str(cfg)}
            for name, fn in (("full", full), ("no_zero", lambda: full(cfg1)), ("gemv", gemv), ("h2d_gemv", h2d_gemv),
                             ("gemv_d2h", gemv_d2h), ("copies", copies), ("empty", empty)):
                stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(stream):
                    fn()
                stream.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream, capture_error_mode="thread_local"):
                    fn()
                row[name] = _wall(g, stream, h_in, body, h_out, sink, iters)
                del g
            print(f"{lin:<8} rows={rows}: " + "  ".join(f"{k} {row[k]['p50_us']:.0f}" for k in
                                                         ("full", "no_zero", "gemv", "h2d_gemv", "gemv_d2h", "copies",
                                                          "empty")) + f"   (p50 us; {cfg})", flush=True)
            res.append(row)
        torch.cuda.empty_cache()
    return res


def run_prefetch(dev: torch.device, shapes: dict[str, tuple[int, int]], rows: int, iters: int, layers: int,
                 gap_us: float, caps_mb: list[float]) -> list[dict[str, Any]]:
    """Trip wall time per linear in decode order over ``layers`` distinct layers (so every weight is cold when its
    trip comes, as in a real model), without and with a prefetch of the next trip's weight during the gap
    between trips: a GEMV of that weight (its first ``cap`` MB of rows) on a zero input into a scratch output, on
    its own stream. ``gap_us`` is the idle time between a reply and the next request (client + network)."""
    from pgw.core.ringmm import pad_weight_cuda
    from pgw.core.triton_gemv import ring_gemv

    gen = torch.Generator().manual_seed(2)
    names = [k for k in shapes if k != "head"]
    stream, pstream = torch.cuda.Stream(dev), torch.cuda.Stream(dev)  # type: ignore[no-untyped-call]
    pool = torch.cuda.graph_pool_handle()
    seq: list[dict[str, Any]] = []
    for layer in range(layers):
        for lin in names + (["head"] if "head" in shapes and layer == layers - 1 else []):
            m, n = shapes[lin]
            w = pad_weight_cuda(torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=gen), dev)
            seq.append({"lin": lin, "m": m, "n": n, "w": w,
                        "h_in": torch.zeros((rows, n), dtype=torch.int32, pin_memory=True),
                        "h_out": torch.zeros((rows, m), dtype=torch.int32, pin_memory=True),
                        "body": torch.randint(-(1 << 31), 1 << 31, (rows, n), dtype=torch.int32, generator=gen),
                        "sink": torch.zeros((rows, m), dtype=torch.int32),
                        "d_in": torch.zeros((rows, n), dtype=torch.int32, device=dev),
                        "d_out": torch.zeros((rows, m), dtype=torch.int32, device=dev),
                        "z": torch.zeros((1, n), dtype=torch.int32, device=dev),
                        "scratch": torch.zeros((1, m), dtype=torch.int32, device=dev)})

    def capture(fn: Any, st: Any) -> Any:
        st.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(st):
            fn()
        st.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=st, capture_error_mode="thread_local"):
            fn()
        return g

    for e in seq:
        def trip(e: dict[str, Any] = e) -> None:
            e["d_in"].copy_(e["h_in"], non_blocking=True)
            ring_gemv(e["d_in"], e["w"], 32, n=e["n"], m=e["m"], out=e["d_out"])
            e["h_out"].copy_(e["d_out"], non_blocking=True)

        e["g"] = capture(trip, stream)
        e["want"] = None
    out: list[dict[str, Any]] = []
    for cap in [-1.0, *caps_mb]:  # -1: no prefetch; 0: the whole weight; else the first cap MB of rows
        if cap >= 0:
            for e in seq:
                mp = e["m"] if cap == 0 else max(32, min(e["m"], int(cap * 1e6 / int(e["w"].shape[1])) // 32 * 32))

                def pre(e: dict[str, Any] = e, mp: int = mp) -> None:
                    ring_gemv(e["z"], e["w"], 32, n=e["n"], m=mp, out=e["scratch"][:, :mp])

                e["p"] = capture(pre, pstream)
        per: dict[str, list[float]] = {}
        bad = 0
        for it in range(iters + 3):
            for i, e in enumerate(seq):
                with torch.cuda.stream(stream):
                    t = time.perf_counter_ns()
                    e["h_in"].copy_(e["body"])
                    e["g"].replay()
                    while not stream.query():
                        pass
                    e["sink"].copy_(e["h_out"])
                    dt = time.perf_counter_ns() - t
                if e["want"] is None:
                    e["want"] = e["sink"].clone()
                elif not torch.equal(e["want"], e["sink"]):
                    bad += 1
                if it >= 3:
                    per.setdefault(e["lin"], []).append(dt / 1e3)
                nxt = seq[(i + 1) % len(seq)]
                t_gap = time.perf_counter_ns()
                if cap >= 0:
                    with torch.cuda.stream(pstream):
                        nxt["p"].replay()
                while time.perf_counter_ns() - t_gap < gap_us * 1e3:
                    pass
        row: dict[str, Any] = {"prefetch_mb": cap, "rows": rows, "gap_us": gap_us, "mismatches": bad}
        for lin, v in per.items():
            v.sort()
            row[lin] = {"p50_us": round(v[len(v) // 2], 1), "mean_us": round(statistics.fmean(v), 1),
                        "p90_us": round(v[int(len(v) * 0.9)], 1)}
        layer_us = sum(row[k]["mean_us"] for k in names)
        row["layer_mean_us"] = round(layer_us, 1)
        label = "off" if cap < 0 else "whole" if cap == 0 else f"{cap:.0f} MB"
        print(f"rows={rows} gap={gap_us:.0f}us prefetch {label:>6}: "
              + "  ".join(f"{k} {row[k]['mean_us']:.0f}/{row[k]['p50_us']:.0f}" for k in per)
              + f"   layer {layer_us:.0f} us (mean/p50), mismatches {bad}", flush=True)
        out.append(row)
        torch.cuda.synchronize(dev)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rows", default="1,2,3,4,6")
    ap.add_argument("--linears", default="qkv,o,gate_up,down,head")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--quick", action="store_true", help="sweep every third configuration")
    ap.add_argument("--anatomy", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="cold decode-order cycle with and without prefetch")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--gaps-us", default="300")
    ap.add_argument("--caps-mb", default="0,64,80,96")
    ap.add_argument("--emit-table", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--preset", default="7b", choices=["7b", "32b"], help="linear shapes (Qwen2.5-7B or -32B)")
    args = ap.parse_args()
    from pgw.core.triton_gemv import device_name, self_check, table_to_json

    dev = torch.device(args.device)
    if not self_check(dev):
        print("fused GEMV self-check failed", file=sys.stderr)
        return 1
    name = device_name(dev)
    rows_list = [int(r) for r in args.rows.split(",")]
    shapes = {k: (SHAPES_32B if args.preset == "32b" else SHAPES_7B)[k] for k in args.linears.split(",")}
    out: dict[str, Any] = {"gpu": name, "torch": torch.__version__, "rows": rows_list}
    print(f"device {dev} ({name}), torch {torch.__version__}")
    if args.anatomy:
        out["anatomy"] = run_anatomy(dev, shapes, rows_list, args.iters)
    if args.prefetch:
        out["prefetch"] = []
        for gap in [float(g) for g in args.gaps_us.split(",")]:
            for r in rows_list:
                out["prefetch"] += run_prefetch(dev, shapes, r, args.iters, args.layers, gap,
                                                [float(c) for c in args.caps_mb.split(",")])
    if args.sweep:
        out["sweep"], rules = run_sweep(dev, shapes, rows_list, args.quick)
        if args.emit_table:
            with open(args.emit_table, "w") as f:
                json.dump(table_to_json({name: rules}), f, indent=1)
            print(f"wrote {len(rules)} rules for {name!r} to {args.emit_table}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
