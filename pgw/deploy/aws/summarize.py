#!/usr/bin/env python3
"""One line per speculation stage and prompt of sdk_bench.py results files (medians of the measured runs).

    summarize.py results.json [...]          # plain lines
    summarize.py --md results.json [...]     # markdown table rows (the results READMEs)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MD_HEAD = ("| run | setting | prompt | tokens/s | tokens/pass | ms/pass | GPU | lane | client | device us/trip | "
           "draft ms/token | stock before -> after |\n|---|---|---|---|---|---|---|---|---|---|---|---|")


def rows(path: str) -> tuple[list[str], list[str]]:
    """(plain lines, markdown rows)."""
    try:
        with open(path) as f:
            res = json.load(f)
    except (OSError, ValueError) as e:
        return [f"{path}: no results ({type(e).__name__})"], []
    plain, md = [f"errors: {res.get('errors')}"], []
    run = Path(path).parent.name.removeprefix("sdk-")
    for name, st in res["stages"].items():
        if not name.startswith("spec"):
            plain.append(f"{name} {json.dumps(st)[:400]}")
            continue
        for kind in ("chat", "edit"):
            s = st.get(kind, {}).get("summary")
            if not s:
                continue
            runs = [r["decode_tok_s"] for r in st[kind]["runs"]]
            ident = st[kind]["bit_identical_to_off"]
            plain.append(
                f"{name:24s} {kind:5s} tok/s {s['decode_tok_s']:6.2f} ({min(runs):.2f}-{max(runs):.2f}) "
                f"tok/pass {s['tokens_per_pass']:.2f} ms/pass {s['ms_per_pass']:.1f} device "
                f"{s['device_ms_per_pass']:.1f} lane {s['lane_ms_per_pass']:.1f} client {s['client_ms_per_pass']:.1f} "
                f"queue {s['provider_queue_ms_per_pass']:.1f} dev_us/trip {s['provider_compute_us']:.0f} trip_us "
                f"{s['lane_trip_us']:.0f} trips/pass {s['lane_trips_per_pass']:.0f} draft_ms/tok "
                f"{s['draft_ms_per_token']:.1f} ttft {s['ttft_ms']:.0f} stock {st['stock_before']}->"
                f"{st['stock_after']} identical {ident}")
            setting = name.removeprefix("spec_").replace("_r", ", rows ").replace("enginedraft", "engine + draft model")
            md.append(
                f"| {run} | {setting} | {kind} | **{s['decode_tok_s']:.2f}** ({min(runs):.2f}-{max(runs):.2f}) | "
                f"{s['tokens_per_pass']:.2f} | {s['ms_per_pass']:.1f} | {s['device_ms_per_pass']:.1f} | "
                f"{s['lane_ms_per_pass']:.1f} | {s['client_ms_per_pass']:.1f} | {s['provider_compute_us']:.0f} | "
                f"{s['draft_ms_per_token']:.1f} | {st['stock_before']} -> {st['stock_after']} |"
                + ("" if ident else " NOT IDENTICAL"))
    return plain, md


if __name__ == "__main__":
    args = sys.argv[1:]
    as_md = args[:1] == ["--md"]
    if as_md:
        print(MD_HEAD)
    for p in args[1:] if as_md else args:
        plain, md = rows(p)
        print("\n".join(md if as_md else plain))
