"""Tokens per target pass and client CPU per pass of draft-model speculation on the fused2 schedule (CPU, local).

The target runs the fused2 reference with the folded head and layer 0's qkv local (the client's ``schedule="fused"``
path) on :class:`pgw.engine.fused2.Fused2PlainBackend` (exact integer products on this machine instead of the
provider: the tokens are the same integers as the masked path, so tokens per pass are what the masked path gets).
The draft model runs as the gateway runs it (``draft_backend="auto"``: native int8 when pgw_fast has it, else torch
int8). Every speculative answer is checked token for token against non-speculative decoding of the same target.

Usage::

    python benchmarks/fused2_spec_draft_bench.py --target <1.5B pack dir> \\
        (--draft <0.5B pack dir> | --draft-gguf <q8_0.gguf>) \\
        --max-tokens 32 --out results.json
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three tips for writing a clear email.",
]


def _draft_model(path: str) -> tuple[Any, str]:
    from pgw.core import DEFAULT_RING
    from pgw.engine import TransformerModel
    from pgw.engine.backends import Int8DraftBackend, NativeInt8DraftBackend, int8_lm_head, native_int8_lm_head
    from pgw.engine.model import native_float_available
    from pgw.modelpack import ModelPack

    dpack = ModelPack.open(path, verify="fingerprint")
    if NativeInt8DraftBackend.available():
        be = NativeInt8DraftBackend(dpack, DEFAULT_RING)
        be.preload()
        m = TransformerModel(dpack, be)
        m.lm_head_fn = native_int8_lm_head(m.lm_head, DEFAULT_RING)
        if native_float_available():
            m.set_float_ops("native")
        return m, "native int8"
    m = TransformerModel(dpack, Int8DraftBackend(dpack, DEFAULT_RING))
    m.lm_head_fn = int8_lm_head(m.lm_head)
    return m, "torch int8"


def _target(path: str) -> Any:
    from pgw.core.ring import RingParams
    from pgw.engine import TransformerModel
    from pgw.engine.fused2 import Fused2PlainBackend, Fused2Weights, enable_fused2, migration_multipliers
    from pgw.engine.model import native_float_available
    from pgw.modelpack import ModelPack

    ring = RingParams(56, 12, 53)
    pack = ModelPack.open(path, verify="fingerprint")
    w = Fused2Weights(pack, multipliers=migration_multipliers(pack, 8, head=True), head=True)
    m = TransformerModel(pack, Fused2PlainBackend(ring))
    if native_float_available():
        m.set_float_ops("native")
    enable_fused2(m, w, ring, head_fold=True, local_qkv0=True)
    return m


def _float_target(path: str) -> Any:
    """The standard schedule in float32 on this machine (no fused2 table derivation): the same model pair, so the
    same acceptance statistics up to float rounding; for a quick measurement of tokens per pass."""
    from pgw.core import DEFAULT_RING
    from pgw.engine import TransformerModel
    from pgw.engine.backends import FloatBackend
    from pgw.modelpack import ModelPack

    pack = ModelPack.open(path, verify="fingerprint")
    return TransformerModel(pack, FloatBackend(pack, DEFAULT_RING, batch_rows=True))


def main() -> None:
    from pgw.engine import ChatTokenizer, Generator, SamplingParams
    from pgw.sdk.draft_models import default_tree

    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", default=None, help="a pgw draft pack (torch / native int8 draft)")
    ap.add_argument("--draft-gguf", default=None, help="a pinned GGUF draft (llama.cpp, SourceDrafter)")
    ap.add_argument("--draft-threads", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--configs", default="off,chain4,chain6,tree4,tree6")
    ap.add_argument("--out", default=None)
    ap.add_argument("--target-schedule", choices=["fused2", "float"], default="fused2")
    a = ap.parse_args()
    target = _target(a.target) if a.target_schedule == "fused2" else _float_target(a.target)
    tok = ChatTokenizer.from_pack(target.pack)
    if (a.draft is None) == (a.draft_gguf is None):
        ap.error("pass exactly one of --draft / --draft-gguf")
    source: Any = None
    if a.draft_gguf:
        from pgw.engine.draft_source import LlamaCppDraftSource

        source = LlamaCppDraftSource.from_file(a.draft_gguf, n_threads=a.draft_threads, n_ctx=1024, tree_width=2,
                                               vocab_limit=target.arch.vocab_size)
        draft, kind = None, "llama.cpp gguf"
    else:
        draft, kind = _draft_model(a.draft)
    params = SamplingParams(max_tokens=a.max_tokens, temperature=0.0, ignore_eos=True)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p}]) for p in PROMPTS[: a.prompts]]
    refs: list[list[int]] = []
    results: dict[str, Any] = {"target": a.target, "draft": a.draft or a.draft_gguf, "draft_kernel": kind,
                               "max_tokens": a.max_tokens,
                               "target_schedule": a.target_schedule, "threads": torch.get_num_threads(), "configs": {}}
    for cfg in a.configs.split(","):
        if cfg == "off":
            gen = Generator(target, tok)
        else:
            rows = int(cfg[-1])
            tree = default_tree(rows) if cfg.startswith("tree") else None
            if source is not None:
                from pgw.engine.draft_source import SourceDrafter

                gen = Generator(target, tok, spec_rows=rows, spec_strict=True, spec_tree=tree,
                                drafter=SourceDrafter(source, target_vocab=target.arch.vocab_size))
            else:
                gen = Generator(target, tok, spec_rows=rows, spec_strict=True, draft=draft, spec_tree=tree)
        wall = cpu = 0.0
        toks = passes = 0
        exact = True
        for i, ids in enumerate(prompts):
            t0, c0 = time.perf_counter(), time.process_time()
            out = gen.generate(ids, params)
            wall += time.perf_counter() - t0
            cpu += time.process_time() - c0
            if cfg == "off":
                refs.append(list(out.token_ids))
            else:
                exact &= list(out.token_ids) == refs[i]
            toks += out.completion_tokens
            dt = time.perf_counter() - t0
            print(f"  {cfg} prompt {i}: {out.completion_tokens} tokens in {dt:.1f} s", flush=True)
            passes += out.completion_tokens  # strict: the provider sees one pass per generated token
        st = dict(gen.spec_stats)
        verify = st.get("spec_passes", 0.0)
        r: dict[str, Any] = {"tokens": toks, "wall_s": round(wall, 2), "process_cpu_s": round(cpu, 2),
                             "exact_vs_off": exact}
        if cfg != "off":
            # answer passes (the dummy passes after it carry no tokens and are not counted here); the prefill
            # pass gives the first token of each answer
            r["answer_passes"] = int(verify) + len(prompts)
            r["tokens_per_answer_pass"] = round(toks / r["answer_passes"], 3)
            r["tokens_per_verify_pass"] = round((st["spec_accepted"] + verify) / max(verify, 1), 3)
            r["accepted_per_verify_pass"] = round(st["spec_accepted"] / max(verify, 1), 3)
            r["dummy_passes"] = int(st.get("dummy_passes", 0))
            r["draft_ms_per_pass"] = round(st["draft_ms"] / max(st["draft_calls"], 1), 2)
            r["process_cpu_ms_per_verify_pass"] = round(1e3 * cpu / max(r["answer_passes"], 1), 1)
            r["draft_calls"] = int(st["draft_calls"])
        else:
            r["answer_passes"] = toks
            r["tokens_per_answer_pass"] = 1.0
        r["process_cpu_ms_per_pass"] = round(1e3 * cpu / max(passes, 1), 1)
        results["configs"][cfg] = r
        print(cfg, json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
