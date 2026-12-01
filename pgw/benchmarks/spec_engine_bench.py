#!/usr/bin/env python3
"""Replay benchmark of the speculation modes: tokens per pass, per row and per mask, per mode and ``spec_rows``.

For greedy decoding a strict pass is a pure function of the target's own answer: the drafter is asked for its
proposal given the true context (and, for the draft head, the target's hidden state at the row that produced the
pending token), and the pass yields the pending row's token plus every draft the answer confirms (a chain prefix,
or a root-to-node path of a tree). So one exact answer per prompt replays every mode and every R, with the
production drafter objects (``BuiltinDrafter``, ``FeatureHeadDrafter``, ``SourceDrafter`` over llama.cpp,
``LayeredDrafter``) doing the drafting, and their wall time per pass is the client CPU a pass costs.

Two inputs:

* ``--target-pack P`` (a model that runs here, Qwen2.5-0.5B-Instruct): the script generates the exact greedy
  answers to the prompts of ``spec_engine_prompts.py`` (open chat, document extraction with quoted spans, code
  editing) on the plaintext reference path, records the final hidden state per position, and replays ``lookup``,
  ``draft_head`` and ``engine`` (lookup + head). ``--check N`` also runs the real strict ``Generator`` with the
  engine on the first N prompts per kind: tokens must equal the plain answer and its tokens per pass must equal
  the replay's.
* ``--dump tokens.json`` (saved exact answers of a larger target, ``spec_accept_bench.py --dump-tokens``; the
  repository has the 1.5B and 3B answers of Kaggle run 28): no hidden states, so no head; replays ``lookup``,
  ``draft``, ``tree`` and ``engine`` (lookup + draft model) with the 0.5B draft (``--draft-gguf`` on llama.cpp,
  or ``--draft-pack``).

``--calibrate`` measures the engine's score-to-acceptance tables on the calibration prompts (with ``--dump``: on
the first half of the answers, or on another target's answers with ``--calibrate-dump``) and uses them for the
evaluation; without it the library's ``DEFAULT_CALIBRATION`` is used.

Tokens per row and per mask: every pass sends R rows and takes R masks (masked filler rows), so both are
tokens per pass / R (1.0 without speculation).

Usage::

    PYTHONPATH=src python benchmarks/spec_engine_bench.py --target-pack P --head H --calibrate --json out.json
    PYTHONPATH=src python benchmarks/spec_engine_bench.py --dump tokens_q3.json --draft-gguf G --json out.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

RS = (2, 3, 4, 6, 8)


def accepted(out: list[int], parents: list[int] | None, future: list[int]) -> int:
    """Drafts a pass accepts: ``future`` are the answer's tokens after the pending one; the last of them must be
    sampled by a row of the pass, so at most ``len(future) - 1`` drafts count."""
    cut = next((j for j, t in enumerate(out) if t < 0), len(out))
    out = out[:cut]
    par = list(range(len(out))) if parents is None else parents[: len(out)]
    node, n = 0, 0
    while n < len(future) - 1:
        nxt = next((c + 1 for c in range(len(out)) if par[c] == node and out[c] == future[n]), None)
        if nxt is None:
            break
        node, n = nxt, n + 1
    return n


def replay(drafter: Any, items: list[dict[str, Any]], rows: int, tree: Any = None) -> dict[str, Any]:
    from pgw.engine.generate import DraftJob

    tokens = passes = 0
    ms: list[float] = []
    for it in items:
        prompt, ans, feat = it["prompt"], it["answer"], it.get("feat")
        st = drafter.open(prompt, len(prompt) + len(ans) + rows + 1)
        drafter.prefill([st], [prompt])
        i = 0
        while i < len(ans) - 1:
            job = DraftJob(st, prompt + ans[: i + 1], rows - 1, None, ans[: i + 1], tree=tree,
                           feature=None if feat is None else feat[i])
            t0 = time.perf_counter()
            drafter.propose([job])
            ms.append((time.perf_counter() - t0) * 1e3)
            par = job.parents if job.parents is not None else (list(tree.parents[1:]) if tree is not None else None)
            n = accepted([int(t) for t in job.out], par, ans[i + 1:])
            i += 1 + n
            passes += 1
        drafter.close(st)
        tokens += len(ans) - 1
    tau = tokens / max(1, passes)
    return {"tokens": tokens, "passes": passes, "tokens_per_pass": round(tau, 3),
            "tokens_per_row": round(tau / rows, 3), "tokens_per_mask": round(tau / rows, 3),
            "draft_ms_per_pass": round(statistics.fmean(ms), 3) if ms else 0.0,
            "draft_ms_p95": round(sorted(ms)[int(0.95 * (len(ms) - 1))], 3) if ms else 0.0}


def calibrate(make: Any, items: list[dict[str, Any]], rows: int = 8) -> Any:
    """Acceptance per source score, from the candidates of every evaluated node that lies on the answer's path."""
    from pgw.engine.generate import DraftJob
    from pgw.engine.spec_engine import DEFAULT_CALIBRATION, Calibration

    drafter = make(DEFAULT_CALIBRATION)
    drafter.trace = []
    hits: dict[str, dict[int, list[int]]] = {"head": {}, "lookup": {}, "model": {}, "model_alt": {}}
    for it in items:
        prompt, ans, feat = it["prompt"], it["answer"], it.get("feat")
        st = drafter.open(prompt, len(prompt) + len(ans) + rows + 1)
        drafter.prefill([st], [prompt])
        i = 0
        while i < len(ans) - 1:
            job = DraftJob(st, prompt + ans[: i + 1], rows - 1, None, ans[: i + 1],
                           feature=None if feat is None else feat[i])
            drafter.trace.clear()
            drafter.propose([job])
            for _, path, raw in drafter.trace:
                d = len(path)
                if path != ans[i + 1 : i + 1 + d] or i + 1 + d >= len(ans):
                    continue  # off the answer's path: nothing to learn about acceptance
                truth = ans[i + 1 + d]
                for src, tok, score in raw:
                    if src == "model" and score < 0:
                        continue  # a draft without probabilities: the flat estimate
                    key = int(score) if src == "lookup" else min(9, int(score * 10))
                    hits[src].setdefault(key, []).append(int(tok == truth))
            n = accepted([int(t) for t in job.out], job.parents, ans[i + 1:])
            i += 1 + n
        drafter.close(st)

    def table(src: str, keys: range, default: tuple[float, ...]) -> tuple[float, ...]:
        out, last = [], None
        for j, k in enumerate(keys):
            h = hits[src].get(k, [])
            if len(h) >= 30:
                last = sum(h) / len(h)
            out.append(round(last if last is not None else default[min(j, len(default) - 1)], 3))
        return tuple(out)

    d = DEFAULT_CALIBRATION
    cal = Calibration(head=table("head", range(10), d.head) if hits["head"] else d.head,
                      lookup=table("lookup", range(1, 9), d.lookup) if hits["lookup"] else d.lookup,
                      model=table("model", range(10), d.model) if hits["model"] else d.model,
                      model_alt=table("model_alt", range(10), d.model_alt) if hits["model_alt"] else d.model_alt)
    counts = {s: {k: len(v) for k, v in sorted(h.items())} for s, h in hits.items()}
    return cal, counts


def capture(pack_path: str, kinds: dict[str, list[Any]], max_tokens: int,
            saved: str | None = None) -> tuple[Any, Any, list[dict[str, Any]]]:
    """Exact greedy answers of the target on the plaintext reference path, and the final hidden state (after the
    final norm) of the row that produced each answer token. ``saved``: a file to keep them in (read when it
    exists: the answers take about a minute each on a CPU)."""
    import torch

    from pgw.core import DEFAULT_RING
    from pgw.engine import ChatTokenizer, Generator, PlainBackend, SamplingParams, SequenceInput, TransformerModel
    from pgw.engine.model import rms_norm
    from pgw.modelpack import ModelPack

    pack = ModelPack.open(pack_path, verify="fingerprint")
    tok = ChatTokenizer.from_pack(pack)
    model = TransformerModel(pack, PlainBackend(pack, DEFAULT_RING))
    gen = Generator(model, tok)
    if saved and Path(saved).exists():
        return model, tok, torch.load(saved, weights_only=True)
    items = []
    last = model.num_layers - 1
    for kind, prompts in kinds.items():
        for msgs in prompts:
            ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True))
            t0 = time.perf_counter()
            res = gen.generate(list(ids), SamplingParams(max_tokens=max_tokens, temperature=0.0))
            ans = [int(t) for t in res.token_ids]
            cache = model.new_cache(len(ids) + len(ans) + 1)
            inp = SequenceInput(list(ids) + ans[:-1], cache, capture_hidden=(last,))
            model.forward_batch([inp])
            h = inp.hidden[last][len(ids) - 1:]  # row P - 1 + i produced answer token i
            feat = rms_norm(h, model.final_norm, model.eps).to(torch.float32)
            cache.clear()
            items.append({"kind": kind, "prompt": [int(t) for t in ids], "answer": ans, "feat": feat})
            print(f"  {kind}: prompt {len(ids)} tokens, answer {len(ans)} tokens, {time.perf_counter() - t0:.1f} s",
                  flush=True)
    if saved:
        torch.save(items, saved)
    return model, tok, items


def check_generator(model: Any, tok: Any, items: list[dict[str, Any]], make: Any, rows: int) -> dict[str, Any]:
    """The real strict Generator with the engine: bit-identical tokens, and its own tokens per pass."""
    from pgw.engine import Generator, SamplingParams

    drafter = make()
    gen = Generator(model, tok, spec_rows=rows, spec_strict=True, drafter=drafter)
    same = True
    toks = 0
    for it in items:
        res = gen.generate(it["prompt"], SamplingParams(max_tokens=len(it["answer"]), temperature=0.0))
        same = same and [int(t) for t in res.token_ids] == it["answer"]
        toks += len(res.token_ids) - 1
    s = gen.spec_stats
    return {"rows": rows, "bit_identical": same, "tokens_per_pass": round(toks / max(1.0, s["spec_passes"]), 3),
            "passes": int(s["spec_passes"]), "dummy_passes": int(s["dummy_passes"]),
            "draft_ms_per_pass": round(drafter.stats["ms"] / max(1.0, drafter.stats["calls"]), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-pack")
    ap.add_argument("--head", help="draft head file of the target (default: the pinned head of --model)")
    ap.add_argument("--model", default="qwen2.5-0.5b-instruct")
    ap.add_argument("--dump", help="saved exact answers of a larger target ({'prompts': [...], 'answers': [...]})")
    ap.add_argument("--draft-gguf")
    ap.add_argument("--draft-pack")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--prompts", type=int, default=0, help="prompts per kind (0 = all)")
    ap.add_argument("--rs", default=",".join(str(r) for r in RS))
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calibrate-dump", help="with --dump: measure the tables on this other dump")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--check-tokens", type=int, default=32, help="answer tokens per prompt of the generator check")
    ap.add_argument("--capture", help="keep the answers and hidden states in <this>.eval.pt / .cal.pt")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--modes", help="only these modes (comma-separated names)")
    ap.add_argument("--json")
    args = ap.parse_args()
    only = tuple(args.modes.split(",")) if args.modes else None
    import torch

    from pgw.core import DEFAULT_RING
    from pgw.engine.draft_source import LlamaCppDraftSource, SourceDrafter
    from pgw.engine.generate import BuiltinDrafter, FeatureHeadDrafter, tree_topology
    from pgw.engine.spec_engine import DEFAULT_CALIBRATION, LayeredDrafter
    from pgw.sdk.draft_models import default_tree

    torch.set_num_threads(args.threads)
    rs = [int(x) for x in args.rs.split(",")]
    out: dict[str, Any] = {"args": vars(args), "results": {}}
    cal = DEFAULT_CALIBRATION
    if args.target_pack:
        from spec_engine_prompts import CALIBRATION, PROMPTS

        from pgw.sdk.draft_heads import resolve_draft_head

        n = args.prompts or 10 ** 6
        print("generating the target's exact answers", flush=True)
        model, tok, items = capture(args.target_pack, {k: v[:n] for k, v in PROMPTS.items()}, args.max_tokens,
                                    args.capture and args.capture + ".eval.pt")
        head_path = args.head or resolve_draft_head(args.model)
        emb = model.embed_tokens.to(torch.float32)
        tv = int(model.arch.vocab_size)

        def head(lookup: int = 0) -> Any:
            return FeatureHeadDrafter.from_file(head_path, emb, target_vocab=tv, kernel="auto", ring=DEFAULT_RING,
                                                lookup=lookup, lookup_min_n=2)

        def engine(c: Any = None, **kw: Any) -> Any:
            return LayeredDrafter(head(), None, lookup=8, calibration=c or cal, target_vocab=tv, **kw)

        if args.calibrate:
            print("calibrating on the calibration prompts", flush=True)
            _, _, citems = capture(args.target_pack, {k: v[:n] for k, v in CALIBRATION.items()}, args.max_tokens,
                                   args.capture and args.capture + ".cal.pt")
            cal, counts = calibrate(engine, citems)
            out["calibration"] = {"head": cal.head, "lookup": cal.lookup, "model": cal.model,
                                  "model_alt": cal.model_alt, "samples": counts}
            print("calibration:", json.dumps(out["calibration"]), flush=True)
        modes = {
            "lookup": lambda: BuiltinDrafter(None, lookup=4, lookup_min_n=2, target_vocab=tv),
            "draft_head": lambda: head(4),
            "engine": lambda: engine(),
            "engine (head only)": lambda: LayeredDrafter(head(), None, lookup=0, calibration=cal, target_vocab=tv),
            "engine (lookup only)": lambda: LayeredDrafter(None, None, lookup=8, calibration=cal, target_vocab=tv),
        }
        kinds = sorted({it["kind"] for it in items})
        for kind in kinds:
            sub = [it for it in items if it["kind"] == kind]
            for name, make in modes.items():
                if only and name not in only:
                    continue
                for r in rs:
                    res = replay(make(), sub, r)
                    out["results"][f"{kind}|{name}|{r}"] = res
                    print(f"{kind:8s} {name:22s} R={r}: {res['tokens_per_pass']:.3f} tokens/pass, "
                          f"{res['tokens_per_row']:.3f} per row, draft {res['draft_ms_per_pass']:.2f} ms/pass",
                          flush=True)
        if args.check:
            out["generator_check"] = {}
            for kind in kinds:
                sub = [{**it, "answer": it["answer"][: args.check_tokens]}
                       for it in items if it["kind"] == kind][: args.check]
                for r in (4, 8):
                    got = check_generator(model, tok, sub, engine, r)
                    got["replay_tokens_per_pass"] = replay(engine(), sub, r)["tokens_per_pass"]
                    out["generator_check"][f"{kind}|{r}"] = got
                    print(f"generator check {kind} R={r}: {got}", flush=True)
    if args.dump:
        d = json.load(open(args.dump))
        items = [{"kind": "chat", "prompt": [int(t) for t in p], "answer": [int(t) for t in a]}
                 for p, a in zip(d["prompts"], d["answers"], strict=True)]
        if args.prompts:
            items = items[: args.prompts]
        tv = 151936 if not args.target_pack else tv
        src = None
        if args.draft_gguf:
            src = LlamaCppDraftSource.from_file(args.draft_gguf, n_threads=args.threads, n_ctx=4096, tree_width=2)

        def chain() -> Any:
            if src is not None:
                src.reset()
                return SourceDrafter(src, target_vocab=tv)
            from spec_accept_bench import build_draft

            return BuiltinDrafter(build_draft(args.draft_pack, "K32A12C27", "cpu")[0], target_vocab=tv)

        def engine2(c: Any = None) -> Any:
            return LayeredDrafter(None, chain(), lookup=8, calibration=c or cal, target_vocab=tv)

        if args.calibrate or args.calibrate_dump:
            if args.calibrate_dump:  # the answers of another target: nothing of the evaluation set is used
                cd = json.load(open(args.calibrate_dump))
                half = [{"kind": "chat", "prompt": [int(t) for t in p], "answer": [int(t) for t in a]}
                        for p, a in zip(cd["prompts"], cd["answers"], strict=True)]
            else:
                half = items[: len(items) // 2]
            cal, counts = calibrate(engine2, half)
            out["calibration"] = {"head": cal.head, "lookup": cal.lookup, "model": cal.model,
                                  "model_alt": cal.model_alt, "samples": counts,
                                  "on": args.calibrate_dump or f"the first {len(half)} answers"}
            print("calibration:", json.dumps(out["calibration"]), flush=True)
        modes2 = {"lookup": lambda r: (BuiltinDrafter(None, lookup=4, lookup_min_n=2, target_vocab=tv), None),
                  "draft": lambda r: (chain(), None),
                  "tree": lambda r: (chain(), tree_topology(default_tree(r))) if r >= 3 else None,
                  "engine": lambda r: (engine2(), None),
                  "engine (lookup only)": lambda r: (LayeredDrafter(None, None, lookup=8, calibration=cal,
                                                                    target_vocab=tv), None)}
        for name, make2 in modes2.items():
            if only and name not in only:
                continue
            for r in rs:
                got = make2(r)
                if got is None:
                    continue
                res = replay(got[0], items, r, got[1])
                out["results"][f"chat|{name}|{r}"] = res
                print(f"chat     {name:22s} R={r}: {res['tokens_per_pass']:.3f} tokens/pass, "
                      f"{res['tokens_per_row']:.3f} per row, draft {res['draft_ms_per_pass']:.2f} ms/pass", flush=True)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
