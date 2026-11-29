"""Public text for the attacker (wikitext-103 train) and "private" victim text from another domain (Dolly-15k
instructions, i.e. chat-style user prompts). Both are read from the local HF cache only (no network)."""
from __future__ import annotations

import glob
import json
import os

HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _one(pattern: str) -> str:
    c = sorted(glob.glob(os.path.join(HUB, pattern)))
    if not c:
        raise FileNotFoundError(pattern)
    return c[0]


def wikitext_train(n_chars: int = 2_000_000, skip: int = 0) -> list[str]:
    import pandas as pd

    df = pd.read_parquet(_one(
        "datasets--Salesforce--wikitext/snapshots/*/wikitext-103-raw-v1/train-00000-of-00002.parquet"))
    out, tot = [], 0
    for t in df["text"].iloc[skip:]:
        t = t.strip()
        if len(t) < 200 or t.startswith("="):
            continue
        out.append(t)
        tot += len(t)
        if tot >= n_chars:
            break
    return out


def dolly_prompts(n: int = 200, seed: int = 0) -> list[str]:
    import random

    path = _one("datasets--databricks--databricks-dolly-15k/snapshots/*/databricks-dolly-15k.jsonl")
    rows = [json.loads(l) for l in open(path)]
    rnd = random.Random(seed)
    rnd.shuffle(rows)
    out = []
    for r in rows:
        t = (r["instruction"] + ("\n" + r["context"] if r.get("context") else "")).strip()
        if len(t) >= 80:
            out.append(t)
        if len(out) >= n:
            break
    return out


def tokenizer():
    from transformers import AutoTokenizer

    from .qwen_ref import qwen05_path

    return AutoTokenizer.from_pretrained(qwen05_path())


def chunks(tok, texts: list[str], T: int, max_chunks: int) -> list[list[int]]:
    """Token windows of length <= T (each text gives one window starting at its beginning; long texts give more)."""
    out = []
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        for s in range(0, max(1, len(ids) - 8), T):
            w = ids[s: s + T]
            if len(w) >= 16:
                out.append(w)
            if len(out) >= max_chunks:
                return out
    return out
