"""Synthetic model files with the layer shapes of a large model, for load tests of the page without a pack.

Random int8 weights, random bfloat16 embeddings, the right sizes: the page can download, verify, store and
prepare them (head, check values, local-linear workers, mask workers) exactly as it would the real model. No
provider can serve this "model", so a prompt stops at the first round trip; that is expected.

    python tools/synth_assets.py --out /dev/shm/bc/synth --layers 6 --tokenizer-from /dev/shm/bc/assets
    (defaults: Qwen2.5-7B shapes; 28 layers would be the real size, 7.6 GB)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from export_assets import FORMAT, PieceWriter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=3584)
    ap.add_argument("--inter", type=int, default=18944)
    ap.add_argument("--heads", type=int, default=28)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=152064)
    ap.add_argument("--max-pos", type=int, default=256)
    ap.add_argument("--tokenizer-from", required=True, help="an exported assets directory (its tokenizer piece is reused)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    h, hd = a.hidden, a.hidden // a.heads
    fp = hashlib.sha256(f"synthetic {a.layers} {h} {a.inter}".encode()).hexdigest()
    tag = fp[:8]
    piece = 16 << 20
    blob: list[np.ndarray] = []
    index: dict[str, list[int]] = {}

    def put(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        index[name] = [sum(int(x.size) for x in blob), int(arr.size)]
        blob.append(arr)

    put("final_norm", rng.uniform(0.5, 1.5, h))
    for i in range(a.layers):
        put(f"in_norm.{i}", rng.uniform(0.5, 1.5, h))
        put(f"post_norm.{i}", rng.uniform(0.5, 1.5, h))
    w = PieceWriter(out, tag, "weights", piece)
    linears = []
    for i in range(a.layers):
        for kind, m, n in (("qkv", h + 2 * a.kv_heads * hd, h), ("o", h, h), ("gate_up", 2 * a.inter, h), ("down", h, a.inter)):
            key = f"{i}.{kind}"
            best = 0
            off = w.total
            for r0 in range(0, m, 2048):
                blk = rng.integers(-127, 128, size=(min(2048, m - r0), n), dtype=np.int8)
                best = max(best, int((blk.astype(np.int32) ** 2).sum(axis=1).max()))
                w.write(blk.tobytes())
            put(f"scale.{key}", rng.uniform(1e-4, 2e-4, m))
            if kind == "qkv":
                put(f"bias.{key}", rng.uniform(-0.1, 0.1, m))
            linears.append({"id": key, "m": m, "n": n, "bias": kind == "qkv", "w_off": off, "wnorm": math.sqrt(float(best))})
    blobs = {"weights": w.close()}
    pos = np.arange(a.max_pos)[:, None] * (1e6 ** (-np.arange(0, hd, 2) / hd))[None, :]
    put("rope_cos", np.concatenate([np.cos(pos), np.cos(pos)], axis=1))
    put("rope_sin", np.concatenate([np.sin(pos), np.sin(pos)], axis=1))
    s = PieceWriter(out, tag, "small", piece)
    s.write(np.concatenate(blob).tobytes())
    blobs["small"] = s.close()
    e = PieceWriter(out, tag, "embed", piece)
    for r0 in range(0, a.vocab, 1024):
        f = rng.normal(0, 0.02, size=(min(1024, a.vocab - r0), h)).astype("<f4")
        e.write((f.view(np.uint32) >> 16).astype("<u2").tobytes())
    blobs["embed"] = e.close()
    src = Path(a.tokenizer_from)
    tman = json.loads((src / "manifest.json").read_text())
    t = PieceWriter(out, tag, "tokenizer", 1 << 40)
    t.write((src / tman["blobs"]["tokenizer"]["pieces"][0]["file"]).read_bytes())
    blobs["tokenizer"] = t.close()
    total = sum(int(b["bytes"]) for b in blobs.values())  # type: ignore[call-overload]
    manifest = {"format": FORMAT, "model": f"synthetic-{a.layers}x{h}", "ring": "K32A12C27", "fingerprint": fp,
                "arch": {"family": "qwen2", "layers": a.layers, "hidden": h, "inter": a.inter, "heads": a.heads,
                         "kv_heads": a.kv_heads, "head_dim": hd, "vocab": a.vocab, "eps": 1e-6, "eos": tman["arch"]["eos"]},
                "max_pos": a.max_pos, "chat": {"template": "chatml", "system": ""}, "sampling": {},
                "embed_dtype": "bf16", "index": index, "linears": linears, "blobs": blobs, "total_bytes": total}
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")))
    print(json.dumps({"out": str(out), "total_GB": round(total / 1e9, 2), "blobs_MB": {k: round(int(v["bytes"]) / 1e6) for k, v in blobs.items()}}))  # type: ignore[call-overload]


if __name__ == "__main__":
    main()
