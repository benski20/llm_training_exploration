#!/usr/bin/env python3
"""Numbers of ``consumer-parallel-streams.md``: what K parallel answer streams of one user buy over a consumer link.

The pass model is ``benchmarks/round_trip_model.py`` (trips x RTT + per-trip transport + client work(rows) + H100
device time(rows), the measured rows curve 1 / 1.62 / 2.83 / 5.37 at 1 / 2 / 4 / 8 rows) plus the bytes of every
row on the access link (``link_ms``: goodput, TLS, ACKs; stock masks filled while idle, so no mask traffic). Schedule:
fused2 with the folded head and local qkv0 (2L trips, K56 wire: 7B 5.8 MB up + 10.8 MB down per row per pass).

Flows (answer = body tokens N; prompt P tokens):

* sequential: prefill pass (P rows) + N one-row passes;
* K alternatives / K sub-tasks (K independent answers of N tokens): sequential K x N passes vs N passes of K rows;
* outline-then-expand (SoT): prefill + O outline passes (padded to the public budget) + one first branch pass of
  K x S rows + B_max passes of K rows (B_max = longest point; the points' mean is N_body / K, longest/mean = imb).

    python research/reviews/consumer_parallel_streams_numbers.py              # every table
    python research/reviews/consumer_parallel_streams_numbers.py --lengths benchmarks/results/parallel_streams/*.jsonl
    python research/reviews/consumer_parallel_streams_numbers.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "benchmarks"))

import round_trip_model as rtm  # noqa: E402

SCHED = "fused2 folded head, local qkv0 (2L)"
# Qwen2.5-14B: 48 layers, hidden 5120, intermediate 13824, q 5120 + 2 x 8 x 128 kv, vocab 152064 [pub: config.json]
rtm.C_SHAPES.setdefault("14B", (48, 5120, 13824, 7168, 152064))
rtm.C_MASK_MS.setdefault("14B", 60.0)  # [est] between 7B (35) and 32B (112), by elements
MODELS = ("7B", "14B", "32B")
RTTS = (5.0, 20.0, 50.0)
#: (downlink, uplink) Mbit/s; "100M" / "1G" symmetric as asked, plus the common asymmetric cable classes.
LINKS: dict[str, tuple[float, float] | None] = {"no link term": None, "100/100": (100, 100), "1000/1000": (1000, 1000),
                                               "cable 100/10": (100, 10), "cable 1000/50": (1000, 50)}
WIDTHS = (1, 2, 4, 8)
TP = {"7B": 1, "14B": 1, "32B": 2}  # 32B on two H100s (as the round-trip review)

#: lengths of a typical list / how-to / multi-part answer (defaults [est]; ``--lengths`` replaces them with the
#: measured means of the quality run).
LEN = {"prompt": 30, "seq": 420, "outline": 60, "outline_budget": 80, "points": 6.0, "branch_mean": 85.0,
       "branch_max": 118.0, "suffix_rows": 24, "suffix_real": 17.0}


def pass_ms(model: str, rtt: float, rows: int, link: tuple[float, float] | None) -> float:
    d = rtm.consumer_pass_ms(model, SCHED, rtt, rows, tp=TP[model], draft_step_ms=0.0)
    t = d["pass_ms"]
    if link is not None:
        t += rtm.link_ms(model, SCHED, rows, link, wire="k32", masks="none")
    return t


def seq_s(model: str, rtt: float, link: Any, n: int, prompt: int) -> float:
    return (pass_ms(model, rtt, prompt, link) + n * pass_ms(model, rtt, 1, link)) / 1e3


def sot_s(model: str, rtt: float, link: Any, k: int, b_max: float, outline_passes: int, s_rows: int,
          prompt: int) -> float:
    """Outline (prefill + passes to the public budget) + first branch pass (k x S rows) + b_max - 1 passes of k
    rows (the first branch pass gives every branch its first token)."""
    t = pass_ms(model, rtt, prompt, link) + (outline_passes - 1) * pass_ms(model, rtt, 1, link)
    t += pass_ms(model, rtt, k * s_rows, link) + (b_max - 1) * pass_ms(model, rtt, k, link)
    return t / 1e3


def alt_s(model: str, rtt: float, link: Any, k: int, n: int, prompt: int, parallel: bool) -> float:
    if parallel:  # one shared prompt pass, then n passes of k rows (k answers at once)
        return (pass_ms(model, rtt, prompt, link) + n * pass_ms(model, rtt, k, link)) / 1e3
    return k * seq_s(model, rtt, link, n, prompt)


def rows_table() -> list[dict[str, Any]]:
    out = []
    for m in MODELS:
        for rtt in RTTS:
            for lname, link in LINKS.items():
                one = pass_ms(m, rtt, 1, link)
                row = {"model": m, "rtt_ms": rtt, "link": lname, "tok_s_1": 1e3 / one}
                for k in WIDTHS[1:]:
                    p = pass_ms(m, rtt, k, link)
                    row[f"pass_ms_{k}"] = p
                    row[f"tok_s_{k}"] = 1e3 * k / p  # every row a real token
                    row[f"x_{k}"] = one * k / p
                out.append(row)
    return out


def sot_table(L: dict[str, float]) -> list[dict[str, Any]]:
    """Completion time of one answer of N = points x branch_mean (+ outline) body tokens: sequential vs SoT at
    width K. The outline grows with K (~10 tokens per point [est from the run]); the longest point is
    imb x N_body / K."""
    out = []
    n_body = L["points"] * L["branch_mean"]
    imb = L["branch_max"] / L["branch_mean"]
    for m in MODELS:
        for rtt in RTTS:
            for lname, link in LINKS.items():
                if lname == "no link term":
                    continue
                t_seq = seq_s(m, rtt, link, int(L["seq"]), int(L["prompt"]))
                row: dict[str, Any] = {"model": m, "rtt_ms": rtt, "link": lname, "seq_s": t_seq,
                                       "seq_tok_s": L["seq"] / t_seq}
                best = (t_seq, 1)
                tokens = n_body + L["outline"]
                for k in WIDTHS[1:]:
                    b_max = max(1.0, imb * n_body / k)
                    t = sot_s(m, rtt, link, k, b_max, int(L["outline_budget"]), int(L["suffix_rows"]),
                              int(L["prompt"]))
                    row[f"sot{k}_s"] = t
                    row[f"sot{k}_tok_s"] = tokens / t
                    # the outline's length public (no outline padding): its passes are the outline's own
                    row[f"sot{k}_open_s"] = sot_s(m, rtt, link, k, b_max, int(round(L["outline"])),
                                                  int(L["suffix_rows"]), int(L["prompt"]))
                    # no padding at all (leaks the structure): the outline's own passes, the real suffix rows, and
                    # per pass only the live branches (they end evenly between b_max / imb and b_max)
                    pts = k
                    t_un = pass_ms(m, rtt, int(L["prompt"]), link) + (round(L["outline"]) - 1) * pass_ms(
                        m, rtt, 1, link) + pass_ms(m, rtt, int(pts * L["suffix_real"]), link)
                    b_lo = b_max / imb
                    steps = int(b_max) - 1
                    for j in range(steps):
                        live = pts if j < b_lo else max(1, round(pts * (1 - (j - b_lo) / max(1.0, b_max - b_lo))))
                        t_un += pass_ms(m, rtt, live, link)
                    row[f"sot{k}_unpadded_s"] = t_un / 1e3
                    if t < best[0]:
                        best = (t, k)
                row["best_k"] = best[1]
                row["answer_tokens_sot"] = tokens
                out.append(row)
    return out


def alt_table(n: int = 300) -> list[dict[str, Any]]:
    out = []
    for m in MODELS:
        for rtt in (20.0,):
            for lname, link in LINKS.items():
                if lname == "no link term":
                    continue
                for k in WIDTHS[1:]:
                    a, b = (alt_s(m, rtt, link, k, n, 40, False), alt_s(m, rtt, link, k, n, 40, True))
                    out.append({"model": m, "rtt_ms": rtt, "link": lname, "k": k, "sequential_s": a,
                                "parallel_s": b, "speedup": a / b})
    return out


def leakage_cost(L: dict[str, float], k: int) -> dict[str, float]:
    """Filler rows of fixed-width padding (share of the rows a padded SoT run moves that carry no token): unused
    slots, ended branches, the first pass's filler rows, the outline's filler passes."""
    pts = min(L["points"], k)
    b_max = L["branch_max"] * L["points"] / pts if pts < L["points"] else L["branch_max"]
    b_mean = L["branch_mean"] * L["points"] / pts
    live = pts * (L["suffix_real"] + b_mean - 1) + L["outline"]
    total = k * (L["suffix_rows"] + b_max - 1) + L["outline_budget"]
    unpadded = pts * (L["suffix_real"] + b_mean - 1) + L["outline"]
    return {"k": k, "live_rows": live, "padded_rows": total, "filler_share": 1 - live / total,
            "rows_vs_unpadded": total / unpadded,
            "extra_passes": (L["outline_budget"] - L["outline"])}


def lengths_from(paths: list[str]) -> dict[str, float]:
    recs = []
    for p in paths:
        recs += [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]
    rs = [r for r in recs if r["cat"] in ("list", "howto", "multi") and not r["sot"].get("fallback")]
    if not rs:
        return dict(LEN)
    L = dict(LEN)
    L["prompt"] = statistics.mean(r["prompt_tokens"] for r in rs)
    L["seq"] = statistics.mean(r["seq_tokens"] for r in rs)
    L["outline"] = statistics.mean(r["sot"]["outline_tokens"] for r in rs)
    L["points"] = statistics.mean(len(r["sot"]["points"]) for r in rs)
    L["branch_mean"] = statistics.mean(statistics.mean(r["sot"]["branch_tokens"]) for r in rs)
    L["branch_max"] = statistics.mean(max(r["sot"]["branch_tokens"]) for r in rs)
    L["suffix_real"] = statistics.mean(max(r["sot"]["suffix_tokens"]) + 1 for r in rs)
    L["n_items"] = len(rs)
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", nargs="*", help="quality-run jsonl files (measured answer lengths)")
    ap.add_argument("--json")
    a = ap.parse_args()
    L = lengths_from(a.lengths) if a.lengths else dict(LEN)
    print("lengths:", {k: round(v, 1) for k, v in L.items()})
    res: dict[str, Any] = {"lengths": L, "rows": rows_table(), "sot": sot_table(L), "alternatives": alt_table(),
                           "leakage": [leakage_cost(L, k) for k in (2, 4, 8)]}
    print("\n## rows per pass: tok/s of K real streams (x = speed-up of the pass over K one-row passes)")
    print("| model | RTT | link | 1 row | K=2 | K=4 | K=8 |")
    print("|---|---|---|---|---|---|---|")
    for r in res["rows"]:
        print(f"| {r['model']} | {r['rtt_ms']:.0f} | {r['link']} | {r['tok_s_1']:.2f} | "
              + " | ".join(f"{r[f'tok_s_{k}']:.2f} (x{r[f'x_{k}']:.2f})" for k in (2, 4, 8)) + " |")
    print("\n## one list / how-to answer: completion time s (answer tok/s); sequential vs outline-then-expand at K")
    print("| model | RTT | link | sequential | K=2 | K=4 | K=8 | best K | K=8, outline length public | K=8 unpadded |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in res["sot"]:
        print(f"| {r['model']} | {r['rtt_ms']:.0f} | {r['link']} | {r['seq_s']:.0f} ({r['seq_tok_s']:.2f}) | "
              + " | ".join(f"{r[f'sot{k}_s']:.0f} ({r[f'sot{k}_tok_s']:.2f})" for k in (2, 4, 8))
              + f" | {r['best_k']} | {r['sot8_open_s']:.0f} | {r['sot8_unpadded_s']:.0f} |")
    print("\n## K alternative replies of 300 tokens at RTT 20: sequential one after another vs together")
    print("| model | link | K | sequential s | together s | speed-up |")
    print("|---|---|---|---|---|---|")
    for r in res["alternatives"]:
        print(f"| {r['model']} | {r['link']} | {r['k']} | {r['sequential_s']:.0f} | {r['parallel_s']:.0f} | "
              f"{r['speedup']:.2f} |")
    print("\n## fixed-width padding: rows moved vs live rows")
    for r in res["leakage"]:
        print({k: round(v, 3) for k, v in r.items()})
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
