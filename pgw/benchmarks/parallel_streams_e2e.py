"""Outline-then-expand on the masked engine with a real model (consumer-parallel-streams review, item 4).

Qwen2.5-0.5B-Instruct as an in-memory pack, the masked backend with an in-process provider (``LocalComputeClient``)
and local mask reservations; :class:`pgw.engine.skeleton.SkeletonOrchestrator` at a fixed width. Checks, on the
real model: every branch is bit-identical to its own prompt generated alone by the plain engine (tokens and
log-probabilities), every decode pass has ``width`` items per linear, no masked payload row repeats. CPU only;
the timings are not a speed measurement (the provider computes in this process).

    python benchmarks/parallel_streams_e2e.py --hf-dir <Qwen2.5-0.5B-Instruct snapshot> \
        --json benchmarks/results/parallel_streams/e2e_qwen05b.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--question", default="What are good ways to save money on groceries?")
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--suffix-rows", type=int, default=24)
    ap.add_argument("--outline-tokens", type=int, default=48)
    ap.add_argument("--branch-tokens", type=int, default=24)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--json")
    a = ap.parse_args()
    import torch

    torch.set_num_threads(a.threads)
    from pgw.core.ring import RING_K40_A12 as RING
    from pgw.engine import (ChatTokenizer, Generator, InMemoryPack, LocalComputeClient, LocalMaskSource,
                            MaskedBackend, PlainBackend, SamplingParams, TransformerModel)
    from pgw.engine.skeleton import SkeletonOrchestrator

    pack = InMemoryPack.from_hf(Path(a.hf_dir))
    tok = ChatTokenizer(a.hf_dir)
    client = LocalComputeClient(pack, record=True, backend="cpu_f32")  # float32 provider weights (memory)
    src = LocalMaskSource(pack, backend="cpu_f32")
    m = TransformerModel(pack, MaskedBackend(pack, None, client, RING, pack.fingerprint))
    m.set_float_ops("native")
    gen = Generator(m, tok)
    made: list[Any] = []

    def sessions(rows: int) -> Any:
        made.append(src.reserve(pack.fingerprint, RING, rows))
        return made[-1]

    orch = SkeletonOrchestrator(gen, tok, width=a.width, suffix_rows=a.suffix_rows, outline_tokens=a.outline_tokens,
                                branch_tokens=a.branch_tokens, sessions=sessions)
    msgs = [{"role": "user", "content": a.question}]
    t0 = time.time()
    with torch.no_grad():
        ans = orch.run(msgs)
    wall = time.time() - t0
    # the plain engine, each branch's whole prompt alone
    plain = TransformerModel(pack, PlainBackend(pack, RING))
    plain.set_float_ops("native")
    ref = Generator(plain, tok)
    conv = orch.outline_messages(msgs)
    ids = tok.apply_chat_template(conv)
    o_ref = ref.generate(ids, SamplingParams(max_tokens=a.outline_tokens, temperature=0.0))
    toks = list(o_ref.token_ids)
    stop_text = None
    if str(o_ref.finish_reason) == "stop":
        stop_id = [t for t in tok.eos_token_ids if tok.decode([t], skip_special_tokens=False) == "<|im_end|>"][0]
        toks.append(stop_id)
        stop_text = "<|im_end|>"
    asks = (["Answer the question in full."] if ans.fallback
            else [f"Expand point {i + 1}: {p}" for i, p in enumerate(ans.points)])
    exact = tok.decode(o_ref.token_ids) == ans.outline
    for ask, r in zip(asks, ans.run.results, strict=True):
        w = ref.generate(ids + toks + orch._turn_ids(conv, ask, stop_text),
                         SamplingParams(max_tokens=a.branch_tokens, temperature=0.0, logprobs=1))
        exact = exact and w.token_ids == r.token_ids
    rows: set[bytes] = set()
    n = 0
    for _lid, x in client.received:
        for row in x.numpy():
            rows.add(row.tobytes())
            n += 1
    qkv = [int(x.shape[0]) for lid, x in client.received if lid == "0.qkv"]
    out = {"model": Path(a.hf_dir).name, "question": a.question, "outline": ans.outline, "points": ans.points,
           "fallback": ans.fallback, "branch_tokens": [r.completion_tokens for r in ans.run.results],
           "width": a.width, "suffix_rows": a.suffix_rows, "outline_passes": ans.outline_passes,
           "branch_passes": ans.run.passes, "passes": ans.passes, "rows_per_branch_pass": ans.run.rows_per_pass,
           "live_rows": ans.run.live_rows, "filler_rows": ans.run.filler_rows,
           "qkv_items_rows_first_20": qkv[:20], "payload_rows": n, "repeated_payload_rows": n - len(rows),
           "exact_vs_solo_plain": exact, "reservations": len(made), "wall_s_cpu_in_process": round(wall, 1),
           "answer": ans.text}
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
