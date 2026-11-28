#!/usr/bin/env python3
"""The converted (hybrid) model in the engine's exact fixed-point schedule vs its float definition.

``benchmarks/parallel_surrogate.py`` fits closed-form surrogate tables and measures the quality of the converted
model in float (HF, patched). This script checks that the engine's pinned fixed-point form of the same model
(:class:`pgw.engine.fused_parallel.HybridWeights` + :class:`HybridFusedSchedule`, int8 folds, ring K56A12C53, the
head folded into the last trip; masked == plain is proven by ``tests/engine/test_fused_hybrid.py``) computes what was
measured: wikitext-2 test perplexity and top-1 agreement of

* ``float``: the original checkpoint (HF, float32);
* ``float_converted``: the converted model in float (HF with the surrogate installed, the research script's path);
* ``engine_converted``: the engine's hybrid schedule (Fused2PlainBackend) with the surrogate's tables;
* ``engine_sequential``: the engine's hybrid schedule with no layer converted (the fused2-equivalent baseline).

Usage (the surrogate from ``parallel_surrogate.py --save <cfg>``):
    python benchmarks/hybrid_quality.py --surrogate surrogate_GD_100.pt --tokens 2048 --seq 256 --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
    ap.add_argument("--surrogate", required=True, help="parallel_surrogate.py --save output (.pt)")
    ap.add_argument("--export", default="", help="also write the engine's surrogate format here")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--ring", default="K56A12C53")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import parallel_surrogate as ps
    from fused2_quality import float_logits, hf_dir, load_tokens, stats, windows
    from pgw.core.ring import RingParams
    from pgw.engine.fused2 import Fused2PlainBackend
    from pgw.engine.fused_parallel import HybridWeights, enable_fused_hybrid
    from pgw.engine.model import TransformerModel
    from pgw.engine.pack import InMemoryPack, arch_config_from_hf
    from pgw.modelpack.parallel_surrogate import from_tables, save_surrogate

    d = hf_dir(args.model)
    tok = AutoTokenizer.from_pretrained(d)
    wins = windows(load_tokens(tok, args.tokens), args.seq)
    raw = torch.load(args.surrogate, weights_only=False)
    conv = sorted(int(i) for i in raw["converted"])
    form = raw["form"]
    if not (form.startswith("G") and not form.startswith("Gprev")) and form != "zero":
        raise SystemExit(f"form {form}: only zero / G / GD / GDl are engine forms")
    res: dict[str, Any] = {"model": args.model, "form": form, "converted": conv, "tokens": 0}

    def run(name: str, logits_fn) -> list[torch.Tensor]:
        t0 = time.time()
        nll = cnt = 0.0
        tops = []
        for w in wins:
            a, b, top = stats(logits_fn(w), w)
            nll += a
            cnt += b
            tops.append(top)
        res[name] = {"ppl": math.exp(nll / cnt), "seconds": time.time() - t0}
        res["tokens"] = int(cnt)
        print(f"{name}: ppl {res[name]['ppl']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return tops

    def agree(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
        return float(sum(int((x == y).sum()) for x, y in zip(a, b, strict=True)) / sum(len(x) for x in a))

    fm = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    top_f = run("float", lambda w: float_logits(fm, w))
    surr = {}
    for i in conv:
        t = raw["layers"][i]
        s = ps.Surrogate(form)
        for k in ("c", "P", "G", "down"):
            if t.get(k) is not None:
                setattr(s, k, t[k].float())
        surr[i] = s
    ps.install(fm, surr)
    top_fc = run("float_converted", lambda w: float_logits(fm, w))
    del fm
    pack = InMemoryPack.from_state_dict(load_file(str(d / "model.safetensors")),
                                        arch_config_from_hf(json.loads((d / "config.json").read_text())))
    tables = {i: {"G": raw["layers"][i]["G"], "down": raw["layers"][i].get("down")} for i in conv
              if raw["layers"][i].get("G") is not None}
    sur = from_tables(pack.arch.num_layers, conv, tables, form=form,
                      base_fingerprint=str(getattr(pack, "fingerprint", "")),
                      calibration={"source": Path(args.surrogate).name, "model": raw.get("model"),
                                   "revision": raw.get("revision")})
    if args.export:
        save_surrogate(args.export, sur)
    ring = RingParams.from_name(args.ring)

    def engine(w: HybridWeights):
        m = TransformerModel(pack, Fused2PlainBackend(ring))
        enable_fused_hybrid(m, w, ring, head_fold=True)

        def f(ids: torch.Tensor) -> torch.Tensor:
            return m.forward(ids, m.new_cache(len(ids) + 1), all_logits=True).float()
        return f, m

    f_conv, m_conv = engine(HybridWeights(pack, surrogate=sur, head=True))
    top_ec = run("engine_converted", f_conv)
    res["engine_converted"]["trips_per_pass"] = m_conv._trip_plan()[0]
    res["engine_converted"]["bits_hist"] = {str(k): v for k, v in m_conv.schedule.bits_hist.items()}
    f_seq, m_seq = engine(HybridWeights(pack, parallel=[], head=True))
    top_es = run("engine_sequential", f_seq)
    res["engine_sequential"]["trips_per_pass"] = m_seq._trip_plan()[0]
    res["top1"] = {"engine_converted_vs_float_converted": agree(top_ec, top_fc),
                   "float_converted_vs_float": agree(top_fc, top_f),
                   "engine_converted_vs_float": agree(top_ec, top_f),
                   "engine_sequential_vs_float": agree(top_es, top_f)}
    print(json.dumps(res["top1"], indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
