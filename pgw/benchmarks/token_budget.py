"""Per-token budget of a laptop client, per mask option: time per decoded token from the measured per-mask costs
(client CPU, bytes up and down) and the round trips, on a reference laptop. Run it before building a new option
(``research/plans/lessons-2026-11-30.md``).

    python benchmarks/token_budget.py --rtt-ms 26 --up-mbps 20 --down-mbps 100 --cores 4

The per-mask constants are measured (2026-11-30, ``benchmarks/results/laptop-masks-20261130``); edit ``OPTIONS``
when a new measurement replaces one. Output: masks/s the option can make on that laptop, its bottleneck, and the
resulting tokens/s with and without speculation (spec_rows masks per pass, ``--tokens-per-pass`` accepted tokens).
"""

from __future__ import annotations

import argparse
import json

#: per mask (slot) of the 7B standard schedule: client CPU core-seconds, MB up, MB down (measured)
OPTIONS = {
    "pks-v3 (256+ slot segments)": {"cpu_s": 0.040, "up_mb": 6.6, "down_mb": 6.3},
    "pks-v3 (64 slot segments)": {"cpu_s": 0.131, "up_mb": 26.0, "down_mb": 25.4},
    "plain, AVX2 laptop (f64 fallback)": {"cpu_s": 4 / 3.6, "up_mb": 0.0, "down_mb": 0.0},
    "plain, AMX CPU": {"cpu_s": 4 / 30.0, "up_mb": 0.0, "down_mb": 0.0},
}
TRIPS = {"standard": 57, "fused": 49}


def budget(rtt_ms: float, up_mbps: float, down_mbps: float, cores: float, schedule: str, spec_rows: int,
           tokens_per_pass: float, mask_core_share: float) -> list[dict[str, object]]:
    pass_s = TRIPS[schedule] * rtt_ms / 1000.0  # the round trips of one pass, the floor
    out = []
    for name, o in OPTIONS.items():
        limits = {"cpu": o["cpu_s"] / max(cores * mask_core_share, 1e-9),
                  "uplink": o["up_mb"] * 8 / up_mbps if up_mbps else 0.0,
                  "downlink": o["down_mb"] * 8 / down_mbps if down_mbps else 0.0}
        per_mask = max(limits.values())
        rate = 1.0 / per_mask if per_mask else float("inf")
        row: dict[str, object] = {"option": name, "masks_per_s": round(rate, 2),
                                  "bottleneck": max(limits, key=lambda k: limits[k])}
        for label, rows, tpp in (("no_spec", 1, 1.0), ("spec", spec_rows, tokens_per_pass)):
            t_pass = max(pass_s, rows * per_mask)  # masks made during the round trips (pipelined)
            row[f"tokens_per_s_{label}"] = round(tpp / t_pass, 2)
            row[f"mask_bound_{label}"] = rows * per_mask > pass_s
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rtt-ms", type=float, default=26.0)
    ap.add_argument("--up-mbps", type=float, default=20.0, help="home uplink, Mbit/s")
    ap.add_argument("--down-mbps", type=float, default=100.0)
    ap.add_argument("--cores", type=float, default=4.0)
    ap.add_argument("--mask-core-share", type=float, default=0.75, help="share of the cores the masks may use")
    ap.add_argument("--schedule", default="standard", choices=sorted(TRIPS))
    ap.add_argument("--spec-rows", type=int, default=4)
    ap.add_argument("--tokens-per-pass", type=float, default=2.5, help="ESTIMATE until measured live")
    a = ap.parse_args(argv)
    rows = budget(a.rtt_ms, a.up_mbps, a.down_mbps, a.cores, a.schedule, a.spec_rows, a.tokens_per_pass,
                  a.mask_core_share)
    print(json.dumps({"laptop": vars(a), "options": rows}, indent=1))


if __name__ == "__main__":
    main()
