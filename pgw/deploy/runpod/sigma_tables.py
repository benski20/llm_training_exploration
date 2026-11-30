#!/usr/bin/env python3
"""Compute the precomputed spectral-norm tables (``pgw.modelpack.fused2_weights.find_sigma_table``) of a model and
its variant on a GPU pod: pack the pinned base (``pod_boot.ensure_pack``), rebuild the variant from its committed
manifests and compact tables (``pod_boot.ensure_variant``), then derive the gateway's fused weights (head folded,
8-bit migration) under :func:`record_sigmas`, with the SVDs on the GPU when there is one. Writes one JSON per
derivation into ``--out`` (copy them to ``src/pgw/modelpack/sigmas/``)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the variant (e.g. qwen2.5-7b-instruct-fast) or a base model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/workspace/pgw-sigmas")
    a = ap.parse_args(argv)
    import pod_boot
    import torch

    from pgw.engine.fused2 import Fused2Weights, migration_multipliers
    from pgw.modelpack import ModelPack
    from pgw.modelpack import fused2_weights as fw
    from pgw.modelpack.variant import hybrid_weights, load_variant
    from pgw.service.fused2_lane import fused2_fingerprint

    if torch.cuda.is_available():
        # float32 SVDs on the GPU (float64 is ~64x slower on an A40): a backward-stable SVD's value is within about
        # n * 2^-24 (~1e-3 at n = 18944) of the true norm, so a 1% margin keeps every value a valid upper bound;
        # the bound is only used as a tolerance, so it is 1% looser than the float64 one and nothing else changes
        orig = torch.linalg.matrix_norm
        done = [0]

        def on_gpu(x: torch.Tensor, *args: object, **kw: object) -> torch.Tensor:
            v = orig(x.to("cuda", torch.float32), *args, **kw).to(torch.float64).cpu() * 1.01  # type: ignore[arg-type]
            done[0] += 1
            if done[0] % 10 == 0:
                print(f"  {done[0]} spectral norms", flush=True)
            return v

        torch.linalg.matrix_norm = on_gpu  # type: ignore[assignment]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    base = pod_boot.VARIANTS.get(a.model, a.model)
    t0 = time.time()
    pack_dir = pod_boot.ensure_pack(base, data / "packs", data / "hf")
    print(f"packed {base} in {time.time() - t0:.0f}s", flush=True)
    jobs: list[tuple[str | None, object]] = [(None, None)]
    if a.model in pod_boot.VARIANTS:
        vdir = pod_boot.ensure_variant(a.model, data, pod_boot.variant_tables(a.model, dict(os.environ)))
        jobs.append((a.model, vdir))
    with ModelPack.open(pack_dir, verify="fingerprint") as pack:
        for name, vdir in jobs:
            t1 = time.time()
            with fw.record_sigmas() as rec:
                if vdir is None:
                    w = Fused2Weights(pack, None, multipliers=migration_multipliers(pack, 8, head=True), head=True)
                    vfp = None
                else:
                    v, s = load_variant(vdir, base_fingerprint=str(pack.fingerprint))
                    w = hybrid_weights(pack, s, head=True, bits=8)
                    vfp = v.fingerprint
            doc = fw.sigma_table_doc(rec, base_fingerprint=str(pack.fingerprint), variant_fingerprint=vfp, bits=8,
                                     head=True)
            doc["lane_fingerprint_k56"] = fused2_fingerprint(w, "K56A12C53")
            fname = fw.sigma_table_name(str(pack.fingerprint), vfp, bits=8, head=True) + ".json"
            (out / fname).write_text(json.dumps(doc, indent=1))
            print(f"{name or base}: {len(rec)} spectral norms in {time.time() - t1:.0f}s -> {fname} "
                  f"(lane {doc['lane_fingerprint_k56'][:12]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
