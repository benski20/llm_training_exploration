#!/usr/bin/env python3
"""Client CPU per pass of the speculation engine at a model's real shapes, without the model.

A draft head only needs the target's embedding rows of the tokens it is fed and the target's hidden state, so
the engine's per-pass work at 7B shapes (hidden 3584, vocabulary 152,064, the shipped 11 MB head) can be timed on
any machine: random hidden states, a zero embedding table of the right shape, a random context of
``--context`` tokens. Reports the median and p95 wall time of ``LayeredDrafter.propose`` (lookup + head) and of
``FeatureHeadDrafter.propose`` (the ``draft_head`` chain) per ``spec_rows``.

    PYTHONPATH=src python benchmarks/spec_engine_cpu_bench.py --model qwen2.5-7b-instruct --json out.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

SHAPES = {"qwen2.5-0.5b-instruct": (896, 151936), "qwen2.5-7b-instruct": (3584, 152064)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-7b-instruct", choices=sorted(SHAPES))
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--passes", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rs", default="2,3,4,6,8")
    ap.add_argument("--json")
    a = ap.parse_args()
    import torch

    from pgw.core import DEFAULT_RING
    from pgw.engine.generate import DraftJob, FeatureHeadDrafter
    from pgw.engine.spec_engine import LayeredDrafter
    from pgw.sdk.draft_heads import resolve_draft_head

    torch.set_num_threads(a.threads)
    hidden, vocab = SHAPES[a.model]
    emb = torch.zeros(vocab, hidden, dtype=torch.float16)
    path = resolve_draft_head(a.model)
    rng = random.Random(0)  # noqa: S311
    g = torch.Generator().manual_seed(0)
    out: dict = {"model": a.model, "threads": a.threads, "context": a.context, "results": {}}
    for name in ("engine", "draft_head"):
        head = FeatureHeadDrafter.from_file(path, emb, target_vocab=vocab, kernel="auto", ring=DEFAULT_RING,
                                            lookup=4 if name == "draft_head" else 0, lookup_min_n=2)
        drafter = head if name == "draft_head" else LayeredDrafter(head, None, lookup=8, target_vocab=vocab)
        for r in [int(x) for x in a.rs.split(",")]:
            st = drafter.open([], a.context + 16)
            ms = []
            for _ in range(a.passes + 5):
                ctx = [rng.randrange(2000) for _ in range(a.context)]
                job = DraftJob(st, ctx, r - 1, None, [], feature=torch.randn(hidden, generator=g))
                t0 = time.perf_counter()
                drafter.propose([job])
                ms.append((time.perf_counter() - t0) * 1e3)
            ms = sorted(ms[5:])
            res = {"median_ms": round(ms[len(ms) // 2], 3), "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 3)}
            out["results"][f"{name}|{r}"] = res
            print(f"{a.model} {name:10s} R={r}: median {res['median_ms']:.2f} ms, p95 {res['p95_ms']:.2f} ms "
                  f"per pass ({head.kernel} kernel)", flush=True)
        out["kernel"] = head.kernel
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
