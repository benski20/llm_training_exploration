#!/usr/bin/env python3
"""One decode token's trips over the TCP+TLS trip lane with a row split: 1 provider against n, without the model.

The row split (``docs/sdk/row-split.md``) sends every trip's masked input to ``n`` providers, each holding a slice
of the output rows of every weight, and puts the replies together in row order. This bench measures what the
client and the lane add when one trip becomes ``n`` parallel connections: the real lane code on both ends
(``lane_token_bench.py``'s set-up: the native listener ``pgw_fast.LaneService`` with its benchmark executor in a
child process per provider, the native client ``pgw_fast.TripChannel``, plain loopback), at Qwen2.5-32B message
sizes by default (257 trips per token), with

* ``providers = 1``: one connection, replies of the whole size, device time ``--stub-us`` per trip (default 156:
  the L40S's 40.1 ms per token over 257 trips, measured 2026-12-01);
* ``providers = n``: ``TripChannel.row_group`` over ``n`` connections; provider ``i`` replies with its slice
  (``shard_bounds(m, n)[i]``) after ``--shard-stub-us`` (default ``--stub-us / n``: a GPU that reads its weights
  at a fixed rate takes a share of the time for a share of the rows; give a list, e.g. ``90,90``, to model
  anything else).

Per run it prints the time per trip and per token and the split: device time (the slowest provider's, as the
providers report it), and everything else (lane, wire, the client's send / receive / placement). The difference
of "everything else" between ``n`` and 1 is what driving ``n`` connections costs per trip. It also prints the CPU
time of the client's thread per trip; with the reply spin off (``--spin-us 0 --spin-auto-us 0``) that is the
client's own work (encrypting and writing the request once per provider, reading and decrypting the replies),
which does not depend on how busy the box is.

A shared 4-vCPU box: with ``n`` providers ``2 n`` threads are busy during a trip (each provider's executor, the
client's thread per connection), so ``n = 2`` is the largest count this box measures cleanly; medians of
``--repeat`` interleaved runs.

Usage::

    python benchmarks/lane_rowsplit_bench.py [--providers 1,2] [--model 32b] [--rows 1] [--tokens 6] [--repeat 5]
        [--stub-us 156] [--shard-stub-us 78,78] [--gap-us 0] [--read-spin-us 1000] [--spin-auto-us 4000] [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_token_bench as ltb  # noqa: E402

BPE = ltb.BPE


def _bounds(m: int, n: int) -> list[tuple[int, int]]:
    from pgw.core.rowsplit import shard_bounds

    return shard_bounds(m, n)


def _serve(args: argparse.Namespace) -> None:
    """One provider process: shard ``--shard i/n`` of the token's linears, ``--stub-us`` of device time per call."""
    import pgw_fast as fast

    i, n = (int(x) for x in args.shard.split("/"))
    lins = ltb.token_linears(args.layers)
    td = Path(args.serve_dir)
    kw: dict[str, Any] = {"max_rows": 8, "bench_stub_us": [int(args.stub_us)] * len(lins),
                          "tls_addr": "127.0.0.1:0", "tls_cert_pem": (td / "server.pem").read_bytes(),
                          "tls_key_pem": (td / "server.key").read_bytes()}
    if args.read_spin_us:
        kw["read_spin_us"] = int(args.read_spin_us)
    svc = fast.LaneService("", **kw)
    table = []
    for kind, m, n_in in lins:
        m0, m1 = _bounds(m, n)[i]
        table.append((n_in, m1 - m0, kind))
    svc.set_model(0, table, [("K32A12C27", BPE)])
    tickets = []
    for _ in range(64):
        t = secrets.token_bytes(32)
        svc.add_ticket(t, "bench", 0, 3600.0, None)
        tickets.append(t.hex())
    print(json.dumps({"port": svc.port, "tickets": tickets}), flush=True)
    sys.stdin.read()  # until the parent closes the pipe
    svc.stop(2.0)


def _measure(args: argparse.Namespace, ports: list[int], tickets: list[str], td: Path) -> dict[str, Any]:
    import numpy as np
    import pgw_fast as fast

    lins = ltb.token_linears(args.layers)
    rows, n = args.rows, len(ports)
    rng = np.random.default_rng(0)
    bodies = {k: rng.integers(0, 1 << 32, size=rows * k, dtype=np.uint64).astype("<u4").tobytes()
              for k in {x for _k, _m, x in lins}}
    outs = {m: bytearray(rows * m * BPE) for m in {m for _k, m, _n in lins}}
    ca = (td / "ca.pem").read_bytes()
    chans = [fast.TripChannel.connect_service_tls("127.0.0.1", p, "127.0.0.1", ca, bytes.fromhex(t), 10.0, 8,
                                                  args.spin_us, None, None)
             for p, t in zip(ports, tickets, strict=True)]
    ch = chans[0] if n == 1 else fast.TripChannel.row_group(chans, [m for _k, m, _n in lins], [BPE])
    if args.spin_auto_us:
        ch.set_spin_auto(args.spin_auto_us)
    gap = args.gap_us * 1e-6
    compute = 0

    def token() -> list[float]:
        nonlocal compute
        lat = []
        for li, (_kind, m, k) in enumerate(lins):
            if gap:
                ltb._busy(gap)
            t0 = time.perf_counter()
            st, cu = ch.trip(0, li, rows, secrets.token_bytes(16), 10_000, bodies[k], outs[m], 10.0)
            if st != 0:
                raise SystemExit(f"lane refused a trip (status {st})")
            compute += cu
            lat.append(time.perf_counter() - t0)
        return lat

    for _ in range(args.warm_tokens):
        token()
    compute = 0
    before = ch.shard_stats()
    cpu0 = time.thread_time()
    per_token: list[float] = []
    by_kind: dict[str, list[float]] = {}
    for _ in range(args.tokens):
        lat = token()
        per_token.append(sum(lat))
        for (kind, _m, _n), v in zip(lins, lat, strict=True):
            by_kind.setdefault(kind, []).append(v)
    cpu = time.thread_time() - cpu0
    after = ch.shard_stats()
    stats = ch.stats()
    ch.close()
    trips = len(lins)
    total = args.tokens * trips
    shards = [{"shard": a["shard"],
               "trip_us": round((a["trip_us"] - b["trip_us"]) / max(1, a["trips"] - b["trips"]), 1),
               "compute_us": round((a["compute_us"] - b["compute_us"]) / max(1, a["trips"] - b["trips"]), 1),
               "wait_us": round((a["wait_us"] - b["wait_us"]) / max(1, a["trips"] - b["trips"]), 1)}
              for a, b in zip(after, before, strict=True)]
    trip_us = statistics.median(per_token) / trips * 1e6
    gpu = compute / total
    return {"providers": n, "token_ms": round(statistics.median(per_token) * 1e3, 3), "trip_us": round(trip_us, 1),
            "gpu_us": round(gpu, 1), "other_us": round(trip_us - gpu, 1),
            # CPU time of the client's thread per trip (with the reply spin off: its work alone; the gap excluded)
            "client_cpu_us": round(cpu / total * 1e6 - args.gap_us, 1),
            "kind_us": {k: round(statistics.median(v) * 1e6, 1) for k, v in by_kind.items()},
            "scatter_us": round(stats.get("row_scatter_us", 0.0) / max(1, stats["trips"]), 2),
            "blocked_frac": round(stats["blocked"] / max(1, stats["trips"]), 3), "shards": shards}


def _one_run(args: argparse.Namespace, n: int) -> dict[str, Any]:
    from wire_overhead_bench import _make_tls

    stubs = [int(args.stub_us)] if n == 1 else (
        [int(x) for x in args.shard_stub_us.split(",")] if args.shard_stub_us else [round(args.stub_us / n)] * n)
    if len(stubs) != n:
        raise SystemExit(f"--shard-stub-us needs {n} values for {n} providers")
    with tempfile.TemporaryDirectory(prefix="pgwrs") as tds:
        td = Path(tds)
        _make_tls(td)
        procs: list[subprocess.Popen[str]] = []
        try:
            ports, tickets = [], []
            for i in range(n):
                cmd = [sys.executable, __file__, "--serve", "--serve-dir", tds, "--shard", f"{i}/{n}",
                       "--stub-us", str(stubs[i]), "--read-spin-us", str(args.read_spin_us), "--layers",
                       str(args.layers), "--model", args.model]
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # noqa: S603
                procs.append(p)
                assert p.stdout is not None
                info = json.loads(p.stdout.readline())
                ports.append(int(info["port"]))
                tickets.append(info["tickets"][0])
            res = _measure(args, ports, tickets, td)
            res["stub_us"] = stubs
            return res
        finally:
            for p in procs:
                if p.stdin is not None:
                    p.stdin.close()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--providers", default="1,2", help="provider counts to compare")
    ap.add_argument("--model", default="32b", choices=sorted(ltb.MODELS))
    ap.add_argument("--layers", type=int, default=0, help="default: the model's")
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--warm-tokens", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--stub-us", type=int, default=156, help="device time per trip of one provider with all rows")
    ap.add_argument("--shard-stub-us", default="", help="device time per trip of each shard (default: stub-us / n)")
    ap.add_argument("--gap-us", type=float, default=0.0, help="client busy-waits this long before each trip")
    ap.add_argument("--read-spin-us", type=int, default=1000, help="providers: poll for the next request this long")
    ap.add_argument("--spin-us", type=int, default=50)
    ap.add_argument("--spin-auto-us", type=int, default=4000, help="client adaptive reply spin cap (0 = fixed)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", help="append the summary as one JSON line to this file")
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--serve-dir", help=argparse.SUPPRESS)
    ap.add_argument("--shard", default="0/1", help=argparse.SUPPRESS)
    args = ap.parse_args()
    model_layers = ltb.set_model(args.model)
    if args.layers <= 0:
        args.layers = model_layers
    if args.serve:
        _serve(args)
        return
    counts = [int(x) for x in args.providers.split(",") if x.strip()]
    runs: dict[int, list[dict[str, Any]]] = {n: [] for n in counts}
    load0 = os.getloadavg()[0]
    for i in range(args.repeat):
        for n in counts:  # interleaved: drifts of the shared host hit every count alike
            r = _one_run(args, n)
            runs[n].append(r)
            print(json.dumps({"run": i, "providers": n, "trip_us": r["trip_us"], "gpu_us": r["gpu_us"],
                              "other_us": r["other_us"]}), flush=True)
    up, down = ltb.token_bytes(args.rows, args.layers)
    trips = 4 * args.layers + 1
    summary: dict[str, Any] = {
        "label": args.label, "model": args.model, "rows": args.rows, "trips": trips, "tokens": args.tokens,
        "repeat": args.repeat, "gap_us": args.gap_us, "read_spin_us": args.read_spin_us,
        "spin_auto_us": args.spin_auto_us, "mean_up_bytes": up // trips, "mean_down_bytes": down // trips,
        "cpus": os.cpu_count(), "loadavg_1m": [round(load0, 2), round(os.getloadavg()[0], 2)],
        "env": {k: v for k, v in os.environ.items() if k.startswith(("PGW_LANE", "PGW_ROW_SPLIT"))}, "providers": {}}
    for n in counts:
        rs = runs[n]
        med = {k: round(statistics.median(r[k] for r in rs), 2)
               for k in ("token_ms", "trip_us", "gpu_us", "other_us", "client_cpu_us", "scatter_us", "blocked_frac")}
        med["kind_us"] = {k: round(statistics.median(r["kind_us"][k] for r in rs), 1) for k in rs[0]["kind_us"]}
        med["stub_us"] = rs[0]["stub_us"]
        med["shards"] = [{k: round(statistics.median(r["shards"][j][k] for r in rs), 1)
                          for k in ("trip_us", "compute_us", "wait_us")} for j in range(n)]
        summary["providers"][str(n)] = med
    base = summary["providers"].get("1")
    print(f"\n{args.model}, {trips} trips per token, rows {args.rows}, mean {up // trips} B up / {down // trips} B "
          f"down per trip (whole reply); medians of {args.repeat} runs of {args.tokens} tokens")
    print(f"{'providers':>9} {'token ms':>9} {'trip us':>8} {'device us':>9} {'other us':>9} {'other vs 1':>10} "
          f"{'client cpu us':>13}")
    for n in counts:
        m = summary["providers"][str(n)]
        d = f"{m['other_us'] - base['other_us']:+.1f}" if base is not None else "-"
        print(f"{n:>9} {m['token_ms']:>9.2f} {m['trip_us']:>8.1f} {m['gpu_us']:>9.1f} {m['other_us']:>9.1f} {d:>10} "
              f"{m['client_cpu_us']:>13.1f}")
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
