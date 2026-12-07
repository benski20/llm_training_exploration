"""A small random model PACK with the structure of a larger model, for exactness tests without that model.

Writes a random Qwen2 checkpoint (bfloat16, the real tokenizer of an existing pack) with the given shapes and
packs it with the repository's packer, so that the native engine (tools/reference.py), a provider
(`pgw.cli service serve`), tools/export_assets.py and the page all run it. The page must then give the native
tokens and logits bit for bit (tools/run_structure.sh runs the comparison for several structures).

What a larger model has and Qwen2.5-0.5B does not, each of which this can produce in a pack of about 100 MB:
an LM head of its own (`--untied`: `tie_word_embeddings` false, as in Qwen2.5-3B/7B), head_dim 128, another
ratio of heads to key/value heads, a hidden size that is not a multiple of 896, more or fewer layers.

    PYTHONPATH=pgw/src python tools/synth_pack.py --out /dev/shm/bc/synth-pack --untied \
        --tokenizer-from /root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct/tokenizer
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="pack directory to create (replaced if it exists)")
    ap.add_argument("--tokenizer-from", required=True, help="the tokenizer directory of an existing pack")
    ap.add_argument("--name", default="synthetic-structure")
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--inter", type=int, default=1352, help="default: hidden x 18944 / 3584, rounded to 8")
    ap.add_argument("--heads", type=int, default=2, help="head_dim = hidden / heads (default 128, as at 7B)")
    ap.add_argument("--kv-heads", type=int, default=1)
    ap.add_argument("--untied", action="store_true", help="an LM head of its own (tie_word_embeddings false)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--std", type=float, default=0.05, help="standard deviation of the random weights")
    a = ap.parse_args()

    from transformers import Qwen2Config, Qwen2ForCausalLM

    from pgw.modelpack import pack_checkpoint

    tok = Path(a.tokenizer_from)
    vocab = max(json.loads((tok / "tokenizer.json").read_text())["model"]["vocab"].values()) + 1
    added = json.loads((tok / "tokenizer.json").read_text())["added_tokens"]
    vocab = max([vocab] + [int(t["id"]) + 1 for t in added])
    ids = {t["content"]: int(t["id"]) for t in added}
    torch.manual_seed(a.seed)
    cfg = Qwen2Config(hidden_size=a.hidden, intermediate_size=a.inter, num_hidden_layers=a.layers,
                      num_attention_heads=a.heads, num_key_value_heads=a.kv_heads, vocab_size=vocab,
                      max_position_embeddings=32768, rms_norm_eps=1e-6, rope_theta=1000000.0,
                      tie_word_embeddings=not a.untied, initializer_range=a.std,
                      bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"])
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():  # norms and q/k/v biases that do something
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
            elif name.endswith(("q_proj.bias", "k_proj.bias", "v_proj.bias")):
                p.normal_(0, 0.05)
        if a.untied:  # a head that is clearly not the embedding table
            model.lm_head.weight.normal_(0, a.std)
    assert a.untied == (model.lm_head.weight is not model.model.embed_tokens.weight)
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    with tempfile.TemporaryDirectory(dir=str(out.parent)) as tmp:
        hf = Path(tmp) / "hf"
        model.to(torch.bfloat16).eval().save_pretrained(hf, safe_serialization=True)
        for f in tok.iterdir():
            if f.is_file() and not (hf / f.name).exists():
                shutil.copy(f, hf / f.name)
        m = pack_checkpoint(hf, out, name=a.name)
    arch = m.arch
    print(json.dumps({"pack": str(out), "name": a.name, "fingerprint": m.fingerprint, "layers": arch.num_layers,
                      "hidden": arch.hidden_size, "inter": arch.intermediate_size, "heads": arch.num_heads,
                      "kv_heads": arch.num_kv_heads, "head_dim": arch.head_dim, "vocab": arch.vocab_size,
                      "tie_word_embeddings": arch.tie_word_embeddings,
                      "MB": round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, 1)}))


if __name__ == "__main__":
    main()
