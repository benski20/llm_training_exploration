#!/usr/bin/env python3
"""One line per speculation stage and prompt of sdk_bench.py results files (medians of the measured runs)."""

from __future__ import annotations

import json
import sys


def lines(path: str) -> list[str]:
    try:
        with open(path) as f:
            res = json.load(f)
    except (OSError, ValueError) as e:
        return [f"{path}: no results ({type(e).__name__})"]
    out = [f"errors: {res.get('errors')}"]
    for name, st in res["stages"].items():
        if not name.startswith("spec"):
            out.append(f"{name} {json.dumps(st)[:400]}")
            continue
        for kind in ("chat", "edit"):
            s = st.get(kind, {}).get("summary")
            if not s:
                continue
            runs = [r["decode_tok_s"] for r in st[kind]["runs"]]
            out.append(
                f"{name:24s} {kind:5s} tok/s {s['decode_tok_s']:6.2f} ({min(runs):.2f}-{max(runs):.2f}) "
                f"tok/pass {s['tokens_per_pass']:.2f} ms/pass {s['ms_per_pass']:.1f} device "
                f"{s['device_ms_per_pass']:.1f} lane {s['lane_ms_per_pass']:.1f} client {s['client_ms_per_pass']:.1f} "
                f"queue {s['provider_queue_ms_per_pass']:.1f} dev_us/trip {s['provider_compute_us']:.0f} trip_us "
                f"{s['lane_trip_us']:.0f} trips/pass {s['lane_trips_per_pass']:.0f} draft_ms/tok "
                f"{s['draft_ms_per_token']:.1f} ttft {s['ttft_ms']:.0f} stock {st['stock_before']}->"
                f"{st['stock_after']} identical {st[kind]['bit_identical_to_off']}")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print("\n".join(lines(p)))
