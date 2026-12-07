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
    <fp8>-head_scale-000-<sha12>.bin        the int8 head's per-row scales (float32), ONLY for a tied head and only
                                            fetched by a page in the "no model download" mode
    <fp8>-draft-000-<sha12>.bin             optional: the model's draft head (int8), for several rows per pass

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
from pgw.sdk.draft_heads import PACKAGE_DIR, PINNED_DRAFT_HEADS, verify_draft_head

FORMAT = "pgw-browser-assets/1"
DRAFT_FORMAT = "pgw-web-draft-head/1"
THIN_HINTS = ("attn", "gate_up", "down", "head", "embed", "t_attn", "t_gate_up", "t_down", "t_head", "t_embed")


def draft_head_bytes(path: Path, hidden: int, vocab_size: int) -> tuple[bytes, dict[str, int]]:
    """The shipped draft head (``pgw-feature-head-v2``, a torch file) as the flat little-endian file the page's
    core reads (``core/src/draft.rs``): ``PGWDH1``, the sizes ``hidden, d, d1, V``, the reduced vocabulary
    (uint32), the float32 arrays ``in_scale_f, in_scale_e, b_in, b1, b2`` and the per-row scales of ``w_in_f,
    w_in_e, w1, w2, w_out, u``, then those six int8 matrices. The same numbers, nothing recomputed."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != "pgw-feature-head-v2" or "in_scale" not in blob:
        raise SystemExit(f"{path}: not a pgw-feature-head-v2 file")
    q = blob["int8"]
    names = ("w_in_f", "w_in_e", "w1", "w2", "w_out", "u")
    d, d1, v = int(q["w1"]["w8"].shape[1]), int(q["w1"]["w8"].shape[0]), len(blob["vocab"])
    shapes = {"w_in_f": (d, hidden), "w_in_e": (d, hidden), "w1": (d1, d), "w2": (d, d1), "w_out": (hidden, d), "u": (v, d)}
    if int(blob["hidden"]) != hidden or any(tuple(q[n]["w8"].shape) != shapes[n] for n in names):
        raise SystemExit(f"{path}: draft head shapes do not match the model (hidden size {hidden})")
    if any(int(t) < 0 or int(t) >= vocab_size for t in blob["vocab"]):
        raise SystemExit(f"{path}: draft head vocabulary outside the model's")

    def f32(t: torch.Tensor, n: int) -> bytes:
        arr = np.ascontiguousarray(t.to(torch.float32).numpy(), dtype="<f4").reshape(-1)
        assert arr.size == n
        return arr.tobytes()

    parts = [b"PGWDH1\0\0", np.asarray([hidden, d, d1, v], dtype="<u4").tobytes(),
             np.asarray([int(t) for t in blob["vocab"]], dtype="<u4").tobytes(),
             f32(blob["in_scale"]["f"], hidden), f32(blob["in_scale"]["e"], hidden),
             f32(blob["bias"]["b_in"], d), f32(blob["bias"]["b1"], d1), f32(blob["bias"]["b2"], d)]
    parts += [f32(q[n]["scale"], shapes[n][0]) for n in names]
    parts += [np.ascontiguousarray(q[n]["w8"].to(torch.int8).numpy()).tobytes() for n in names]
    return b"".join(parts), {"hidden": hidden, "d": d, "d1": d1, "vocab": v}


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
    ap.add_argument("--draft-head", default="auto",
                    help="the model's draft head for several rows per pass (?rows=N): 'auto' (the head shipped in "
                         "pgw/sdk/draft_heads for this model, if there is one), a .pgwhead file, or 'none'")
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
    # The head as the provider's masked linear (service option `masked_head`), for a page that holds no head
    # (the "no model download" mode): its linear id, the derived fingerprint it is served under, its largest row
    # norm and its per-row scales. Tied models get the scales as a file of their own (`head_scale`), so that the
    # other files keep their hashes; a head of its own already has them in the small blob.
    hw = pack.load_linear(pack.head_id)
    h8 = hw.w8.contiguous()
    assert h8.dtype == torch.int8 and tuple(h8.shape) == (int(arch.vocab_size), int(arch.hidden_size))
    head = {"linear": pack.head_id.key, "fingerprint": pack.fingerprint, "wnorm": math.sqrt(float(row_norm_sq_max(h8))),
            "scale": "head_scale" if tied else "small"}
    if tied:
        hs = PieceWriter(out, tag, "head_scale", piece)
        hs.write(np.ascontiguousarray(hw.scale.numpy(), dtype="<f4").tobytes())
        head_scale_blob = hs.close()
    if not tied:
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

    # --- the draft head (optional; the page fetches it only with ?rows=N, and works without it) ---
    draft = None
    head_path, pin = None, PINNED_DRAFT_HEADS.get(base.name)
    if a.draft_head == "auto":
        if pin is not None and (PACKAGE_DIR / pin.file).exists():
            head_path = PACKAGE_DIR / pin.file
            if not verify_draft_head(head_path, pin):
                raise SystemExit(f"{head_path} does not match its pinned SHA-256")
    elif a.draft_head != "none":
        head_path = Path(a.draft_head)
    if head_path is not None:
        data, dims = draft_head_bytes(head_path, int(arch.hidden_size), int(arch.vocab_size))
        dw = PieceWriter(out, tag, "draft", 1 << 40)
        dw.write(data)
        draft = {"format": DRAFT_FORMAT, **dims, "source": head_path.name,
                 "source_sha256": hashlib.sha256(head_path.read_bytes()).hexdigest(), **dw.close()}

    gen = {}
    gc = Path(a.pack) / "tokenizer" / "generation_config.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        gen = {k: g[k] for k in ("temperature", "top_p", "top_k") if k in g}
    total = sum(int(b["bytes"]) for b in blobs.values())  # type: ignore[call-overload]
    thin_blobs = ["tokenizer", "small"]
    if tied:  # not in total_bytes: only a page without the model files fetches it
        blobs["head_scale"] = head_scale_blob
        thin_blobs.append("head_scale")
    manifest = {
        "format": FORMAT, "model": base.name, "ring": ring.name, "fingerprint": base.fingerprint,
        "arch": {"family": str(getattr(arch, "arch", "qwen2")), "layers": L, "hidden": int(arch.hidden_size),
                 "inter": int(arch.intermediate_size), "heads": int(arch.num_heads), "kv_heads": int(arch.num_kv_heads),
                 "head_dim": hd, "vocab": int(arch.vocab_size), "eps": float(arch.rms_norm_eps), "tied_head": tied,
                 "eos": sorted(int(i) for i in tok.eos_token_ids)},
        "max_pos": a.max_pos, "chat": {"template": "chatml", "system": a.system}, "sampling": gen,
        "embed_dtype": "bf16", "index": index, "linears": linears, "blobs": blobs, "total_bytes": total,
        # "No model download" (MODES.md): the page fetches these blobs and the listed hint files and nothing else.
        # The hint files are added to this manifest under "hints" by tools/export_ndm.py (NDM.md); without them
        # the mode is not offered.
        "head": head,
        "modes": {"thin": {"blobs": thin_blobs, "hints": list(THIN_HINTS)}},
    }
    if draft is not None:  # not in total_bytes: a page with one row per pass never fetches it
        manifest["draft"] = draft
    mbytes = json.dumps(manifest, separators=(",", ":")).encode()
    (out / a.manifest_name).write_bytes(mbytes)
    files = [out / a.manifest_name] + sorted(out.glob(f"{tag}-*.bin"))
    print(json.dumps({
        "out": str(out), "model": base.name, "ring": ring.name, "fingerprint": base.fingerprint,
        "manifest_sha256": hashlib.sha256(mbytes).hexdigest(), "manifest_bytes": len(mbytes),
        "first_visit_download_bytes": total + len(mbytes),
        "first_visit_download_MB": round((total + len(mbytes)) / 1e6, 1),
        "blobs_MB": {k: round(int(v["bytes"]) / 1e6, 2) for k, v in blobs.items()},  # type: ignore[call-overload]
        "draft_head_MB": round(int(draft["bytes"]) / 1e6, 2) if draft else None,  # type: ignore[call-overload]
        "files": len(files), "piece_MB": a.piece_mb,
        "tied_head": tied,
        "wasm32_memory_estimate_MB": round((total + (int(arch.vocab_size) * int(arch.hidden_size) if tied else 0)) / 1e6),
    }, indent=1))


if __name__ == "__main__":
    main()
