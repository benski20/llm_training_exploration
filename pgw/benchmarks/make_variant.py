#!/usr/bin/env python3
"""Turn a fitted surrogate (``parallel_surrogate.py --save``: ``surrogate_<cfg>.pt``) into a model variant directory.

    python benchmarks/make_variant.py surrogate_TD_25.pt --base-fingerprint <pinned base pack fingerprint> \\
        --name qwen2.5-7b-instruct-fast --base-model qwen2.5-7b-instruct --out /path/variant \\
        --results results.json --config TD@25

Only the stale-attention forms with a refit down (``TD``, ``SD``) and the ``G`` forms are converted. The base pack
is not needed: the variant binds the base fingerprint (the release pin, from the shard-wise packer). Prints the
variant manifest (its fingerprint goes into ``pgw.sdk.provisioning.PINNED_MODELS``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import write_variant

    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("--base-fingerprint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=None, help="layer count (default: from --results)")
    ap.add_argument("--results", default=None, help="results.json of the fit (quality numbers, layer count)")
    ap.add_argument("--config", default=None, help="the config in --results (e.g. TD@25)")
    ap.add_argument("--label", default=None, help="the model-list label (default: the variant default)")
    a = ap.parse_args()
    d = torch.load(a.pt, map_location="cpu", weights_only=False)
    form = str(d["form"])
    stale = form.startswith(("T", "S"))
    if form.startswith("S"):
        raise SystemExit("form S needs stale_past='exact' and a fixed pass split: not shipped as a variant")
    quality: dict[str, float] = {}
    L = a.layers
    calib: dict = {"model": d.get("model"), "revision": d.get("revision"), "form": form}
    if a.results:
        r = json.loads(Path(a.results).read_text())
        L = L or int(r["layers"])
        base = next(c for c in r["configs"] if c["config"] == "original")["eval"]
        cfg = next(c for c in r["configs"] if c["config"] == a.config)
        ev = cfg["eval"]
        quality = {"chat_top1": float(ev["chat"]["top1_agree"]), "chat_kl": float(ev["chat"]["kl"]),
                   "ppl_rel": float(ev["ppl_fineweb"] / base["ppl_fineweb"] - 1.0),
                   "mmlu": float(ev.get("mmlu", float("nan"))), "mmlu_base": float(base.get("mmlu", float("nan")))}
        quality = {k: x for k, x in quality.items() if x == x}  # drop unmeasured (NaN) entries
        calib.update({"config": a.config, "calib_minutes": cfg.get("calib_minutes")})
    if L is None:
        raise SystemExit("--layers or --results is required")
    layers = {}
    for i, t in d["layers"].items():
        G = t.get("G")
        layers[int(i)] = LayerSurrogate(None if G is None else G[:, :-1].float(),
                                        None if G is None else G[:, -1].float(),
                                        None if t.get("down") is None else t["down"].float(), stale)
    s = ParallelSurrogate(int(L), [int(i) for i in d["converted"]], layers, form=form,
                          base_fingerprint=a.base_fingerprint, calibration=calib, stale_past="stale")
    v = write_variant(a.out, s, name=a.name, base_model=a.base_model, quality=quality, label=a.label)
    print(json.dumps(v.public(), indent=1))


if __name__ == "__main__":
    main()
