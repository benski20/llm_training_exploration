#!/usr/bin/env python3
"""Tables for ``research/reviews/parallel-conversion.md`` from ``parallel_heal.py`` result files.

    python benchmarks/parallel_heal_report.py benchmarks/results/parallel_heal/<run>/ [...more dirs]

Prints one markdown row per (model, variant): trips, healing GPU-minutes and tokens, quality before healing, after
healing (merged, fp16) and after the int8 pack simulation. GPU-minutes count the healing time on one T4 (the
teacher and the student share it); evaluation time is listed separately.
"""

from __future__ import annotations

import glob
import json
import os
import sys


def rows(dirs: list[str]) -> list[dict]:
    out = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "result_*.json"), recursive=True)):
            out.append(json.load(open(f)))
    return out


def q(r: dict | None, key: str, fmt: str = "{:.3f}") -> str:
    if not r:
        return ""
    v = r["chat"][key] if key in ("top1_agree", "kl") else r.get(key)
    if v is None:
        return ""
    return fmt.format(v) if v < 1e5 else f"{v:.1e}"


def main() -> None:
    recs = rows(sys.argv[1:])
    print("| model | variant | layers parallel | trips | heal min (1 T4) | tokens | ppl before | ppl | chat top-1 | "
          "chat KL | MMLU | ARC-E | ARC-C | HellaSwag | int8 ppl | int8 top-1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(recs, key=lambda r: (r["model"], r["n_converted"], r["variant"])):
        h = r.get("heal", {})
        a = r.get("after")
        print(f"| {r['model'].split('/')[-1]} | {r['variant']} | {r['n_converted']}/{r['layers']} | {r['trips_fused']} | "
              f"{h.get('minutes', 0):.1f} | {h.get('tokens', 0) / 1e6:.2f}M | {q(r.get('before'), 'ppl_fineweb', '{:.2f}')} | "
              f"{q(a, 'ppl_fineweb', '{:.2f}')} | {q(a, 'top1_agree')} | {q(a, 'kl')} | {q(a, 'mmlu')} | "
              f"{q(a, 'arc_easy')} | {q(a, 'arc_challenge')} | {q(a, 'hellaswag')} | "
              f"{q(r.get('after_int8'), 'ppl_fineweb', '{:.2f}')} | {q(r.get('after_int8'), 'top1_agree')} |")
    nf = [r for r in recs if "as_trained_nf4" in r]
    for r in nf:
        print(f"\n{r['variant']} ({r['model']}): as trained on the NF4 base {q(r['as_trained_nf4'], 'ppl_fineweb', '{:.2f}')} "
              f"ppl / {q(r['as_trained_nf4'], 'top1_agree')} top-1; merged into the original weights "
              f"{q(r['after'], 'ppl_fineweb', '{:.2f}')} / {q(r['after'], 'top1_agree')}")


if __name__ == "__main__":
    main()
