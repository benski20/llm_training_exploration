"""Export the PUBLIC model files the browser client downloads, with a manifest of SHA-256 hashes.

Nothing written here is secret: token embeddings, norm weights, per-row scales and biases, the RoPE table, the
int8 weights and the tokenizer of a model pack. The page checks every piece against the manifest before the
piece is used (and before it is cached); a mismatch stops the page.

Layout of the output directory (serve it as ``/c/assets/``; every file except ``manifest.json`` is named by
its content hash and can be cached forever)::

    manifest.json                           model id, ring, pack fingerprint, shapes, piece list (file, bytes, sha256)
    <fp8>-weights-000-<sha12>.bin ...       int8 weights of every masked linear, concatenated in manifest order
    <fp8>-embed-000-<sha12>.bin ...         token embeddings as bfloat16 (lossless: the checkpoint is bf16)
    <fp8>-small-000-<sha12>.bin             norms, scales, biases, RoPE table (float32)
    <fp8>-head-000-<sha12>.bin ...          the int8 LM head, ONLY for a model whose head is not tied to its embeddings
    <fp8>-tokenizer-000-<sha12>.bin         vocabulary, merges and added tokens (compact JSON)

(<fp8>: the first 8 hex digits of the pack fingerprint, so that several models can share one flat directory;
a second model is exported with --manifest-name manifest.<model>.json.)

Nothing is specific to one model size: all shapes come from the pack.

    PYTHONPATH=pgw/src python tools/export_assets.py --pack PACK --out /dev/shm/bc/assets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from pgw.core.ring import RingParams
from pgw.engine import PlainBackend
from pgw.engine.masked_head import MaskedHeadPack
from pgw.engine.model import TransformerModel
from pgw.engine.tokenizer import ChatTokenizer
from pgw.modelpack.loader import ModelPack, row_norm_sq_max

FORMAT = "pgw-browser-assets/1"


class PieceWriter:
    """Cuts a byte stream into pieces named by their SHA-256."""

    def __init__(self, out: Path, tag: str, group: str, piece_bytes: int):
        self.out, self.tag, self.group, self.piece_bytes = out, tag, group, piece_bytes
        self.buf = bytearray()
        self.pieces: list[dict[str, object]] = []
        self.total = 0

    def write(self, data: bytes | memoryview) -> None:
        self.buf += data
        self.total += len(data)
        while len(self.buf) >= self.piece_bytes:
            self._flush(self.piece_bytes)

    def _flush(self, n: int) -> None:
        chunk = bytes(self.buf[:n])
        del self.buf[:n]
        digest = hashlib.sha256(chunk).hexdigest()
        name = f"{self.tag}-{self.group}-{len(self.pieces):03d}-{digest[:12]}.bin"
        (self.out / name).write_bytes(chunk)
        self.pieces.append({"file": name, "bytes": len(chunk), "sha256": digest})

    def close(self) -> dict[str, object]:
        if self.buf:
            self._flush(len(self.buf))
        return {"bytes": self.total, "pieces": self.pieces}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pos", type=int, default=1024, help="positions of the exported RoPE table (context limit)")
    ap.add_argument("--piece-mb", type=int, default=16, help="piece size; each piece is cached and checked on its own")
    ap.add_argument("--manifest-name", default="manifest.json",
                    help="manifest.json for the default model; manifest.<model>.json for a further model in the same directory")
    ap.add_argument("--system", default="", help="system prompt of the page ('' = none; each token is one prompt row)")
    a = ap.parse_args()

    torch.set_num_threads(2)
    base = ModelPack.open(a.pack, verify="fingerprint")
    ring = RingParams.from_name(a.ring)
    if ring.k != 32:
        raise SystemExit("the browser core speaks 32-bit rings only")
    base.check_ring(ring)
    pack = MaskedHeadPack(base)
    model = TransformerModel(pack, PlainBackend(pack, ring))
    tok = ChatTokenizer.from_pack(base)
    arch = base.arch
    L, hd = int(arch.num_layers), int(arch.head_dim)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = base.fingerprint[:8]  # piece names start with it: two models can share one flat directory
    for old in out.glob(f"{tag}-*.bin"):
        old.unlink()
    piece = a.piece_mb << 20
    blobs: dict[str, dict[str, object]] = {}

    # --- int8 weights, concatenated; offsets and the largest row norm go in the manifest ---
    linears = []
    w = PieceWriter(out, tag, "weights", piece)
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
    for spec in base.linear_specs():
        lw = base.load_linear(spec.id, check_hash=True)
        key = spec.id.key
        m, n = int(spec.out_features), int(spec.in_features)
        w8 = lw.w8.contiguous()
        assert w8.dtype == torch.int8 and tuple(w8.shape) == (m, n)
        put(f"scale.{key}", lw.scale.numpy())
        if lw.bias is not None:
            put(f"bias.{key}", lw.bias.numpy())
        linears.append({"id": key, "m": m, "n": n, "bias": lw.bias is not None, "w_off": w.total,
                        "wnorm": math.sqrt(float(row_norm_sq_max(w8)))})
        w.write(memoryview(w8.numpy()).cast("B"))
        del lw, w8
    blobs["weights"] = w.close()

    # --- the LM head. Tied to the embeddings (0.5B, 1.5B): the page derives the int8 head from the embedding
    # table, nothing more to ship. A head of its own (`lm_head`: 3B, 7B, ...): the int8 head the engine uses
    # (`quantize_head` of the pack's hash-checked `lm_head`) and its per-row scales. Deriving the head from the
    # embeddings of such a model gives wrong tokens.
    tied = bool(arch.tie_word_embeddings)
    if not tied:
        hw = pack.load_linear(pack.head_id)
        h8 = hw.w8.contiguous()
        assert h8.dtype == torch.int8 and tuple(h8.shape) == (int(arch.vocab_size), int(arch.hidden_size))
        put("head_scale", hw.scale.numpy())
        hp = PieceWriter(out, tag, "head", piece)
        rows_per = max(1, (4 << 20) // h8.shape[1])
        for r0 in range(0, h8.shape[0], rows_per):
            hp.write(memoryview(h8[r0:r0 + rows_per].numpy()).cast("B"))
        blobs["head"] = hp.close()
        del hw, h8
    cos, sin = model.rope.cos_sin(0, a.max_pos)
    put("rope_cos", cos.numpy())
    put("rope_sin", sin.numpy())
    s = PieceWriter(out, tag, "small", piece)
    s.write(np.concatenate(blob).tobytes())
    blobs["small"] = s.close()

    # --- embeddings as bfloat16 (lossless when every float32 value has 16 zero low bits) ---
    emb = base.load_plain("embed_tokens", dtype=torch.float32).numpy()
    bits = emb.view(np.uint32)
    if not bool((bits & 0xFFFF == 0).all()):
        raise SystemExit("embeddings are not bfloat16 values: this exporter (and the core) expect a bf16 checkpoint")
    e = PieceWriter(out, tag, "embed", piece)
    rows_per = max(1, (4 << 20) // (emb.shape[1] * 2))
    for r0 in range(0, emb.shape[0], rows_per):
        e.write((bits[r0:r0 + rows_per] >> 16).astype("<u2").tobytes())
    blobs["embed"] = e.close()

    # --- tokenizer: only what the page's byte-level BPE reads ---
    tj = json.loads((Path(a.pack) / "tokenizer" / "tokenizer.json").read_text())
    if tj["model"]["type"] != "BPE":
        raise SystemExit("the page's tokenizer is a byte-level BPE")
    slim = {"model": {"vocab": tj["model"]["vocab"], "merges": tj["model"]["merges"]},
            "added_tokens": [{"id": t["id"], "content": t["content"], "special": t["special"]} for t in tj["added_tokens"]]}
    t = PieceWriter(out, tag, "tokenizer", 1 << 40)
    t.write(json.dumps(slim, ensure_ascii=False, separators=(",", ":")).encode())
    blobs["tokenizer"] = t.close()

    gen = {}
    gc = Path(a.pack) / "tokenizer" / "generation_config.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        gen = {k: g[k] for k in ("temperature", "top_p", "top_k") if k in g}
    total = sum(int(b["bytes"]) for b in blobs.values())  # type: ignore[call-overload]
    manifest = {
        "format": FORMAT, "model": base.name, "ring": ring.name, "fingerprint": base.fingerprint,
        "arch": {"family": str(getattr(arch, "arch", "qwen2")), "layers": L, "hidden": int(arch.hidden_size),
                 "inter": int(arch.intermediate_size), "heads": int(arch.num_heads), "kv_heads": int(arch.num_kv_heads),
                 "head_dim": hd, "vocab": int(arch.vocab_size), "eps": float(arch.rms_norm_eps), "tied_head": tied,
                 "eos": sorted(int(i) for i in tok.eos_token_ids)},
        "max_pos": a.max_pos, "chat": {"template": "chatml", "system": a.system}, "sampling": gen,
        "embed_dtype": "bf16", "index": index, "linears": linears, "blobs": blobs, "total_bytes": total,
    }
    mbytes = json.dumps(manifest, separators=(",", ":")).encode()
    (out / a.manifest_name).write_bytes(mbytes)
    files = [out / a.manifest_name] + sorted(out.glob(f"{tag}-*.bin"))
    print(json.dumps({
        "out": str(out), "model": base.name, "ring": ring.name, "fingerprint": base.fingerprint,
        "manifest_sha256": hashlib.sha256(mbytes).hexdigest(), "manifest_bytes": len(mbytes),
        "first_visit_download_bytes": total + len(mbytes),
        "first_visit_download_MB": round((total + len(mbytes)) / 1e6, 1),
        "blobs_MB": {k: round(int(v["bytes"]) / 1e6, 2) for k, v in blobs.items()},  # type: ignore[call-overload]
        "files": len(files), "piece_MB": a.piece_mb,
        "tied_head": tied,
        "wasm32_memory_estimate_MB": round((total + (int(arch.vocab_size) * int(arch.hidden_size) if tied else 0)) / 1e6),
    }, indent=1))


if __name__ == "__main__":
    main()
