"""Native reference for the browser-client spike, and the public assets the page downloads.

Runs the gateway's own engine (pgw.engine.TransformerModel) on the plaintext reference backend
(PlainBackend: exact int8 products, the documented bit-exact reference of the masked path), with the
pinned native float formulation (float_ops="native") and the int8 LM head (enable_masked_head), greedy.
Writes ref.json (prompt ids, generated ids, text, a SHA-256 of every step's logits) and, with --assets DIR,
the PUBLIC files a browser client needs (nothing here is secret: embeddings, norms, scales, biases, the RoPE
table, the tokenizer).

    PYTHONPATH=pgw/src python tools/reference.py --pack PACK --assets /dev/shm/bc/assets --tokens 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from pgw.core.ring import RingParams
from pgw.engine import PlainBackend
from pgw.engine.masked_head import MaskedHeadPack, enable_masked_head
from pgw.engine.model import SequenceInput, TransformerModel
from pgw.engine.tokenizer import ChatTokenizer
from pgw.modelpack.loader import ModelPack


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--out", default="ref.json")
    ap.add_argument("--max-pos", type=int, default=640)
    a = ap.parse_args()

    torch.set_num_threads(2)
    base = ModelPack.open(a.pack, verify="fingerprint")
    ring = RingParams.from_name(a.ring)
    pack = MaskedHeadPack(base)
    model = TransformerModel(pack, PlainBackend(pack, ring))
    model.set_float_ops("native")
    enable_masked_head(model)
    tok = ChatTokenizer.from_pack(base)
    ids = tok.apply_chat_template([{"role": "user", "content": a.prompt}], add_generation_prompt=True)
    ids = [int(i) for i in ids]
    eos = set(tok.eos_token_ids)
    cache = model.new_cache(a.max_pos)
    out: list[int] = []
    digests: list[str] = []
    first = None
    step = ids
    for _ in range(a.tokens):
        logits = model.forward_batch([SequenceInput(step, cache, None)])[0]
        lg = logits.to(torch.float32).numpy()
        if first is None:
            first = lg.copy()
        digests.append(hashlib.sha256(lg.tobytes()).hexdigest())
        t = int(np.argmax(lg))
        out.append(t)
        if t in eos:
            break
        step = [t]
    assert first is not None
    ref = {"prompt": a.prompt, "ring": ring.name, "fingerprint": base.fingerprint, "prompt_ids": ids, "tokens": out,
           "text": tok.decode(out), "logits_sha256": digests, "eos": sorted(eos),
           "first_logits_top": [[int(i), float(first[i])] for i in np.argsort(-first)[:5]]}
    Path(a.out).write_text(json.dumps(ref, indent=1))
    print(json.dumps({k: ref[k] for k in ("prompt_ids", "tokens", "text")}))
    if not a.assets:
        return

    d = Path(a.assets)
    d.mkdir(parents=True, exist_ok=True)
    first.astype("<f4").tofile(d / "ref_first_logits.f32")
    arch = base.arch
    L, hd = int(arch.num_layers), int(arch.head_dim)
    emb = base.load_plain("embed_tokens", dtype=torch.float32).numpy()
    bits = emb.view(np.uint32)
    lossless = bool((bits & 0xFFFF == 0).all())  # every value is a bfloat16 value (the checkpoint is bf16)
    if lossless:
        (bits >> 16).astype("<u2").tofile(d / "embed.bf16")
    else:
        emb.astype("<f4").tofile(d / "embed.f32")
    blob: list[np.ndarray] = []  # small public tensors, one float32 blob
    index: dict[str, list[int]] = {}

    def put(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        index[name] = [sum(int(x.size) for x in blob), int(arr.size)]
        blob.append(arr)

    put("final_norm", base.load_plain("final_norm", dtype=torch.float32).numpy())
    for i in range(L):
        put(f"in_norm.{i}", base.load_plain(f"layers.{i}.input_norm", dtype=torch.float32).numpy())
        put(f"post_norm.{i}", base.load_plain(f"layers.{i}.post_attn_norm", dtype=torch.float32).numpy())
    linears = []
    wn = json.loads(next(Path(a.pack).glob(f"wnorm.{base.fingerprint}.json")).read_text())["row_norm_sq_max"]
    for spec in base.linear_specs():
        meta = base.load_linear_meta(spec.id)
        key = spec.id.key
        put(f"scale.{key}", meta.scale.numpy())
        has_bias = meta.bias is not None
        if has_bias:
            put(f"bias.{key}", meta.bias.numpy())
        linears.append({"id": key, "m": int(spec.out_features), "n": int(spec.in_features), "bias": has_bias,
                        "wnorm": math.sqrt(float(wn[key]))})
    cos, sin = model.rope.cos_sin(0, a.max_pos)
    put("rope_cos", cos.numpy())
    put("rope_sin", sin.numpy())
    np.concatenate(blob).tofile(d / "small.f32")
    shutil.copy(Path(a.pack) / "tokenizer" / "tokenizer.json", d / "tokenizer.json")
    lin = Path(a.pack) / "linears-00000-of-00001.safetensors"
    if not (d / "linears.safetensors").exists():
        (d / "linears.safetensors").symlink_to(lin)
    meta = {"arch": {"layers": L, "hidden": int(arch.hidden_size), "inter": int(arch.intermediate_size),
                     "heads": int(arch.num_heads), "kv_heads": int(arch.num_kv_heads), "head_dim": hd,
                     "vocab": int(arch.vocab_size), "eps": float(arch.rms_norm_eps), "eos": sorted(eos)},
            "ring": ring.name, "fingerprint": base.fingerprint, "embed": "embed.bf16" if lossless else "embed.f32",
            "max_pos": a.max_pos, "index": index, "linears": linears}
    (d / "meta.json").write_text(json.dumps(meta))
    shutil.copy(a.out, d / "ref.json")
    print("assets:", {p.name: p.stat().st_size for p in sorted(d.iterdir())})


if __name__ == "__main__":
    main()
