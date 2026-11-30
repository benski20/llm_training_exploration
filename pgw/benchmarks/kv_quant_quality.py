"""Quality and memory of the opt-in int8 KV cache (``kv_cache = "int8"``) against the exact cache.

The plaintext engine (``--backend float``: dequantized weights, fast; ``plain``: the exact integer products the
masked path reproduces bit for bit; native float ops as in the client) runs a fixed prompt set twice per prompt,
one token per pass:

* **agreement**: the exact cache's greedy continuation (``--tokens``, default 64) is fed to the int8-cache engine
  (teacher forcing); at each position the int8 engine's top-1 token is compared with the exact one (plus the largest
  logit difference and the mean KL divergence of the next-token distributions);
* **GSM8K**: the first ``--gsm`` test questions (``\\boxed{}`` answer, greedy up to ``--gsm-tokens``) answered with
  each cache, free running; exact-match accuracy of both.

Also the cache bytes per token of both and their ratio. JSON on stdout / ``--out``.

    PYTHONPATH=src python benchmarks/kv_quant_quality.py --pack PACK --out kv.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

CHAT = [
    "Write a haiku about the sea.",
    "What is the capital of Australia, and why was it chosen?",
    "Explain what a hash function is to a ten-year-old.",
    "Give me three tips for writing clean Python code.",
    "Translate 'Where is the train station?' into French and German.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "What are the main differences between TCP and UDP?",
    "Suggest a name for a coffee shop run by cats.",
    "How do vaccines train the immune system?",
    "List the planets of the solar system in order from the sun.",
]
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def norm_num(s: str) -> float | None:
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", "").replace("$", ""))
    return float(m[-1]) if m else None


def extract(text: str) -> float | None:
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if b and (v := norm_num(b[-1])) is not None:
        return v
    return norm_num(text)


def gsm8k(n: int) -> list[tuple[str, float]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    p = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    t = pq.read_table(p).to_pylist()[:n]
    return [(r["question"], float(r["answer"].split("####")[-1].replace(",", "").strip())) for r in t]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--gsm", type=int, default=20)
    ap.add_argument("--gsm-tokens", type=int, default=384)
    ap.add_argument("--chat", type=int, default=len(CHAT))
    ap.add_argument("--float-ops", default="native")
    ap.add_argument("--quant", choices=["int8", "bf16"], default="int8",
                    help="the cache compared with the exact one: int8 (kv_cache='int8') or bf16 (native-bf16kv)")
    ap.add_argument("--backend", choices=["plain", "float"], default="float",
                    help="plain: the exact integer products (the masked path's reference; slow on CPU); float: the "
                    "dequantized weights (fast; the KV cache's effect is the same kind of change)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    from pgw.core.ring import RingParams
    from pgw.engine import FloatBackend, PlainBackend, SequenceInput
    from pgw.engine.model import TransformerModel
    from pgw.engine.tokenizer import ChatTokenizer
    from pgw.modelpack import ModelPack

    torch.set_grad_enabled(False)
    pack = ModelPack.open(a.pack, verify="fingerprint")
    ring = RingParams.from_name("K32A12C27")
    models = {}
    be = PlainBackend(pack, ring) if a.backend == "plain" else FloatBackend(pack, ring, batch_rows=True)
    for mode in ("exact", "int8"):  # one backend (weights) for both: they differ only in the KV cache
        m = TransformerModel(pack, be, device="cpu")
        if mode == "int8" and a.quant == "bf16":  # the "int8" engine is the bfloat16 KV formulation instead
            m.set_float_ops(a.float_ops + "-bf16kv")
        else:
            m.set_float_ops(a.float_ops)
            m.kv_cache_mode = mode
        if models:  # the same embedding / head tensors (read-only): one copy in memory
            first = next(iter(models.values()))
            m.embed_tokens, m._head = first.embed_tokens, first._head
        models[mode] = m
    tok = ChatTokenizer.from_pack(pack)
    eos = set(tok.eos_token_ids)

    def ids_of(text: str) -> list[int]:
        return list(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True))

    def step(mode: str, caches: list[Any], feeds: list[list[int]]) -> list[torch.Tensor]:
        """One batched pass (the same one-row-per-sequence decode passes the client runs, batched over prompts)."""
        return list(models[mode].forward_batch([SequenceInput(torch.tensor(f), c)
                                                for f, c in zip(feeds, caches, strict=True)]))

    def run_exact_and_forced(ids: list[list[int]], n: list[int]) -> tuple[list[list[int]], list[list[bool]]]:
        """Greedy decode on the exact cache; the int8-cache engine is fed the same tokens (teacher forcing) and its
        top-1 compared at every one of the first ``--tokens`` positions (plus logit difference and KL)."""
        nonlocal max_diff
        ce = [models["exact"].new_cache(len(i) + k + 2) for i, k in zip(ids, n, strict=True)]
        cq = [models["int8"].new_cache(len(i) + k + 2) for i, k in zip(ids, n, strict=True)]
        toks: list[list[int]] = [[] for _ in ids]
        hits: list[list[bool]] = [[] for _ in ids]
        active = list(range(len(ids)))
        feeds = {i: ids[i] for i in active}
        while active:
            le = step("exact", [ce[i] for i in active], [feeds[i] for i in active])
            compare = [i for i in active if len(toks[i]) < a.tokens]
            lq = dict(zip(compare, step("int8", [cq[i] for i in compare], [feeds[i] for i in compare]),
                          strict=True)) if compare else {}
            nxt = []
            for i, e in zip(active, le, strict=True):
                t = int(e.argmax())
                if i in lq:
                    q = lq[i]
                    hits[i].append(int(q.argmax()) == t)
                    max_diff = max(max_diff, float((q - e).abs().max()))
                    pe, pq = torch.log_softmax(e.double(), -1), torch.log_softmax(q.double(), -1)
                    kls.append(float((pe.exp() * (pe - pq)).sum()))
                toks[i].append(t)
                feeds[i] = [t]
                if t not in eos and len(toks[i]) < n[i]:
                    nxt.append(i)
            active = nxt
        return toks, hits

    def run_greedy(mode: str, ids: list[list[int]], n: list[int]) -> list[list[int]]:
        cs = [models[mode].new_cache(len(i) + k + 2) for i, k in zip(ids, n, strict=True)]
        toks: list[list[int]] = [[] for _ in ids]
        active = list(range(len(ids)))
        feeds = {i: ids[i] for i in active}
        while active:
            lg = step(mode, [cs[i] for i in active], [feeds[i] for i in active])
            nxt = []
            for i, e in zip(active, lg, strict=True):
                t = int(e.argmax())
                toks[i].append(t)
                feeds[i] = [t]
                if t not in eos and len(toks[i]) < n[i]:
                    nxt.append(i)
            active = nxt
        return toks

    res: dict[str, Any] = {"pack": pack.name, "float_ops": a.float_ops, "backend": a.backend, "quant": a.quant,
                           "tokens": a.tokens,
                           "prompts": []}
    max_diff = 0.0
    kls: list[float] = []
    t0 = time.monotonic()
    prompts = [("chat", p, None) for p in CHAT[: a.chat]] + [("gsm8k", q + SUFFIX, g) for q, g in gsm8k(a.gsm)]
    ids = [ids_of(text) for _, text, _ in prompts]
    n = [a.tokens if kind == "chat" else max(a.tokens, a.gsm_tokens) for kind, _, _ in prompts]
    phase_a = Path(str(a.out) + ".exact.json") if a.out else None
    if phase_a is not None and phase_a.is_file():  # resume after an interrupted run (the exact phase is kept)
        d = json.loads(phase_a.read_text())
        ex_toks, hits, kls[:], max_diff = d["ex_toks"], d["hits"], d["kls"], d["max_diff"]
    else:
        ex_toks, hits = run_exact_and_forced(ids, n)
        if phase_a is not None:
            phase_a.write_text(json.dumps({"ex_toks": ex_toks, "hits": hits, "kls": kls, "max_diff": max_diff}))
    print(f"exact + forced: {time.monotonic() - t0:.0f} s", flush=True)
    gsm_idx = [i for i, (kind, _, _) in enumerate(prompts) if kind == "gsm8k"]
    q_gsm = dict(zip(gsm_idx, run_greedy("int8", [ids[i] for i in gsm_idx], [n[i] for i in gsm_idx]),
                     strict=True)) if gsm_idx else {}
    print(f"int8 gsm8k: {time.monotonic() - t0:.0f} s", flush=True)
    gsm = {"exact": 0, "int8": 0, "n": 0, "same_text": 0}
    agree = total = 0
    for i, (kind, _text, gold) in enumerate(prompts):
        h = hits[i]
        agree += sum(h)
        total += len(h)
        rec: dict[str, Any] = {"kind": kind, "prompt_tokens": len(ids[i]), "agree": sum(h), "n": len(h),
                               "first_miss": next((j for j, x in enumerate(h) if not x), None)}
        if kind == "gsm8k":
            q_toks = q_gsm[i]
            v, w = extract(tok.decode(ex_toks[i])), extract(tok.decode(q_toks))
            ok_e = v is not None and abs(v - float(gold)) < 1e-4
            ok_q = w is not None and abs(w - float(gold)) < 1e-4
            gsm["exact"] += int(ok_e)
            gsm["int8"] += int(ok_q)
            gsm["n"] += 1
            gsm["same_text"] += int(q_toks == ex_toks[i])
            rec.update({"gold": gold, "exact_pred": v, "int8_pred": w, "exact_ok": ok_e, "int8_ok": ok_q,
                        "same_answer_text": q_toks == ex_toks[i], "gen_tokens": len(ex_toks[i]),
                        "int8_gen_tokens": len(q_toks)})
        res["prompts"].append(rec)
        print(json.dumps(rec), flush=True)
    m = models["exact"]
    ce, cq = models["exact"].new_cache(1024), models["int8"].new_cache(1024)
    res.update({
        "top1_agreement": round(agree / max(1, total), 4), "positions": total,
        "max_abs_logit_diff": round(max_diff, 4), "mean_kl": float(sum(kls) / max(1, len(kls))),
        "max_kl": max(kls) if kls else math.nan, "gsm8k": gsm,
        "kv_bytes_per_token": {"exact": ce.nbytes() // 1024, "int8": cq.nbytes() // 1024},
        "kv_ratio": round(ce.nbytes() / cq.nbytes(), 3), "layers": m.num_layers, "kv_heads": m.num_kv_heads,
        "head_dim": m.head_dim, "seconds": round(time.monotonic() - t0, 1),
    })
    txt = json.dumps({k: v for k, v in res.items() if k != "prompts"}, indent=1)
    print(txt)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
