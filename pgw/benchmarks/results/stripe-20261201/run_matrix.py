#!/usr/bin/env python3
"""The striping matrix of this directory: ``benchmarks/lane_token_bench.py`` at 7B trip sizes for every
(link, rows, connections) cell, interleaved over ``--rounds`` rounds so that drifts of a shared host hit every
cell alike; one JSON line per cell with the medians.

    PYTHONPATH=src python benchmarks/results/stripe-20261201/run_matrix.py --links loopback,wan,shaped \
        --rows 1,2,3,4 --conns 1,2,4 --rounds 3 --out benchmarks/results/stripe-20261201/matrix.jsonl

Per cell: the lane's trip (``tls``); with one connection also the header-only ping (the link's round trip) and
the plain exchange. ``bytes_us`` of a cell is its trip minus the device stand-in and the round trip of the same
link and rows: the time the trip's bytes take, on the wire and through TLS on both ends. (The plain exchange is
Python and slows down with the body size faster than the lane does, so it is recorded but not subtracted.)
``--threshold`` passes ``--stripe-threshold`` (0 = the lane's default). Links: 0.05 ms one way; ``shaped`` and
``wan`` limit each connection to ``--flow-mbps`` under ``--agg-mbps`` for all of them together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "benchmarks" / "lane_token_bench.py"


def run(a: argparse.Namespace, link: str, rows: int, conns: int, threshold: int) -> dict[str, Any]:
    modes = "tls,plain,ping" if conns == 1 else "tls"
    cmd = [sys.executable, str(BENCH), "--link", link, "--rows", str(rows), "--lane-stripes", str(conns),
           "--stripe-threshold", str(threshold), "--modes", modes, "--tokens", str(a.tokens), "--warm-tokens", "2",
           "--repeat", "1", "--spin-auto-us", str(a.spin_auto_us), "--read-spin-us", str(a.read_spin_us),
           "--gap-us", str(a.gap_us), "--delay-ms", "0.05", "--mtu", str(a.mtu)]
    if link != "loopback":
        cmd += ["--up-mbps", str(a.agg_mbps), "--down-mbps", str(a.agg_mbps), "--flow-up-mbps", str(a.flow_mbps),
                "--flow-down-mbps", str(a.flow_mbps)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False, env=os.environ)  # noqa: S603
    if out.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\n{out.stderr[-2000:]}")
    summary = json.loads(out.stdout[out.stdout.index("{\n"):])
    return dict(summary["links"][link]["median"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", default="loopback,wan,shaped")
    ap.add_argument("--rows", default="1,2,3,4")
    ap.add_argument("--conns", default="1,2,4")
    ap.add_argument("--thresholds", default="0", help="comma-separated --stripe-threshold values (0 = default)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--flow-mbps", type=float, default=5000.0)
    ap.add_argument("--agg-mbps", type=float, default=14000.0)
    ap.add_argument("--mtu", type=int, default=9001, help="wan link (AWS inside a VPC: 9001)")
    ap.add_argument("--spin-auto-us", type=int, default=4000)
    ap.add_argument("--read-spin-us", type=int, default=0)
    ap.add_argument("--gap-us", type=float, default=0.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
    cells = [(link, rows, conns, thr) for link in a.links.split(",") for rows in ints(a.rows)
             for conns in ints(a.conns) for thr in (ints(a.thresholds) if conns > 1 else [0])]
    got: dict[tuple[str, int, int, int], list[dict[str, Any]]] = {c: [] for c in cells}
    load0 = os.getloadavg()[0]
    for r in range(a.rounds):
        for c in cells:
            got[c].append(run(a, *c))
            print(json.dumps({"round": r, "cell": c, "tls": got[c][-1]["tls"]["trip_us"]}), flush=True)
    med = lambda xs: round(statistics.median(xs), 1)  # noqa: E731
    base: dict[tuple[str, int], dict[str, float]] = {}
    for (link, rows, conns, _thr), runs in got.items():
        if conns == 1:
            tls, plain, ping = (med(r[m]["trip_us"] for r in runs) for m in ("tls", "plain", "ping"))
            base[(link, rows)] = {"ping_us": ping, "plain_us": plain, "lane_beyond_plain_us": round(tls - plain, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        for (link, rows, conns, thr), runs in got.items():
            tls = [r["tls"] for r in runs]
            trip, stub = med(t["trip_us"] for t in tls), med(t["compute_us"] for t in tls)
            line: dict[str, Any] = {
                "label": a.label, "link": link, "rows": rows, "connections": conns, "threshold": thr,
                "trip_us": trip, "trip_us_runs": [t["trip_us"] for t in tls],
                "token_ms": med(t["token_ms"] for t in tls),
                "device_us": stub, "kind_us": {k: med(t["kind_us"][k] for t in tls) for k in tls[0]["kind_us"]},
                "striped_up_frac": med(t.get("striped_up_frac", 0.0) for t in tls),
                "striped_down_frac": med(t.get("striped_down_frac", 0.0) for t in tls),
                "blocked_frac": med(t["blocked_frac"] for t in tls),
                "flow_mbps": 0 if link == "loopback" else a.flow_mbps,
                "agg_mbps": 0 if link == "loopback" else a.agg_mbps, "mtu": a.mtu if link == "wan" else None,
                "spin_auto_us": a.spin_auto_us, "read_spin_us": a.read_spin_us, "gap_us": a.gap_us,
                "rounds": a.rounds, "tokens": a.tokens, "loadavg_1m": [round(load0, 2), round(os.getloadavg()[0], 2)],
            }
            if (link, rows) in base:
                b = base[(link, rows)]
                line.update(b)
                line["bytes_us"] = round(trip - stub - b["ping_us"], 1)
            f.write(json.dumps(line) + "\n")
            print(json.dumps({k: line[k] for k in ("link", "rows", "connections", "threshold", "trip_us")
                              } | {"bytes_us": line.get("bytes_us")}), flush=True)


if __name__ == "__main__":
    main()
