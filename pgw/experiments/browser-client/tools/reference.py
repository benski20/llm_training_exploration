"""Native reference for the browser client.

Runs the gateway's own engine (pgw.engine.TransformerModel) on the plaintext reference backend
(PlainBackend: exact int8 products, the documented bit-exact reference of the masked path), with the
pinned native float formulation (float_ops="native") and the int8 LM head (enable_masked_head), greedy.

The conversation is fed exactly as the page feeds it: ChatML, the page's system prompt (default: none), only
the new rows of each turn on a kept key/value cache. Writes ref.json: for every case and turn the ids fed, the
generated ids, the text and a SHA-256 of every step's logits.

    PYTHONPATH=pgw/src python tools/reference.py --pack PACK --tokens 24 --out ref.json \
        --case "Write two sentences about the sea." --case "first turn|||second turn"
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pgw.core.ring import RingParams
from pgw.engine import PlainBackend
from pgw.engine.masked_head import MaskedHeadPack, enable_masked_head
from pgw.engine.model import SequenceInput, TransformerModel
from pgw.engine.tokenizer import ChatTokenizer
from pgw.modelpack.loader import ModelPack

IM_END = "<|im_end|>"


def turn_text(user: str, first: bool, system: str) -> str:
    """The new text of one user turn (mirrors web/client.js `turnText`)."""
    head = (f"<|im_start|>system\n{system}{IM_END}\n" if system else "") if first else "\n"
    return f"{head}<|im_start|>user\n{user}{IM_END}\n<|im_start|>assistant\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--case", action="append", default=[], help="user turns of one conversation, separated by |||")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--system", default="")
    ap.add_argument("--out", default="ref.json")
    ap.add_argument("--max-pos", type=int, default=1024)
    a = ap.parse_args()

    torch.set_num_threads(2)
    base = ModelPack.open(a.pack, verify="fingerprint")
    ring = RingParams.from_name(a.ring)
    pack = MaskedHeadPack(base)
    model = TransformerModel(pack, PlainBackend(pack, ring))
    model.set_float_ops("native")
    enable_masked_head(model)
    tok = ChatTokenizer.from_pack(base)
    eos = set(tok.eos_token_ids)
    im_end = tok.encode(IM_END, add_special_tokens=False)
    assert len(im_end) == 1
    cases = []
    for case in a.case or ["What is the capital of France? Answer in one word."]:
        users = case.split("|||")
        cache = model.new_cache(a.max_pos)
        pending: list[int] = []
        history: list[int] = []
        turns = []
        chatml = f"<|im_start|>system\n{a.system}{IM_END}\n" if a.system else ""
        for ti, user in enumerate(users):
            new_ids = tok.encode(turn_text(user, ti == 0, a.system), add_special_tokens=False)
            feed = pending + new_ids
            out: list[int] = []
            digests: list[str] = []
            step = feed
            for _ in range(a.tokens):
                logits = model.forward_batch([SequenceInput(step, cache, None)])[0]
                lg = logits.to(torch.float32).numpy()
                digests.append(hashlib.sha256(lg.tobytes()).hexdigest())
                t = int(np.argmax(lg))
                out.append(t)
                if t in eos:
                    break
                step = [t]
            pending = [out[-1]] if out[-1] == im_end[0] else [out[-1], im_end[0]]
            history += new_ids + out[:-1]
            text = tok.decode(out)
            chatml += f"<|im_start|>user\n{user}{IM_END}\n<|im_start|>assistant\n{text}"
            turns.append({"user": user, "prompt_ids": new_ids, "feed_ids": feed, "tokens": out, "text": text,
                          "logits_sha256": digests,
                          # the ids in the cache equal a fresh tokenization of the whole conversation so far
                          "history_equals_retokenized": history == tok.encode(chatml, add_special_tokens=False)})
            chatml += f"{IM_END}\n"
            print(json.dumps({"user": user, "rows": len(feed), "tokens": out, "text": text}))
        cases.append({"turns": turns})
    default_rows = len(tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True))
    page_rows = len(tok.encode(turn_text("x", True, a.system), add_special_tokens=False))
    ref = {"ring": ring.name, "fingerprint": base.fingerprint, "model": base.name, "system": a.system,
           "max_tokens": a.tokens, "eos": sorted(eos), "cases": cases,
           "system_prompt_rows_saved": default_rows - page_rows}
    Path(a.out).write_text(json.dumps(ref, indent=1))
    print("system prompt rows saved against the model's default template:", default_rows - page_rows)


if __name__ == "__main__":
    main()
