"""SHA-256 of every tensor and number of the derived fused tables of a pack (exactness check across code changes).

    PYTHONPATH=src python benchmarks/tables_digest.py PACK [--variant DIR] [--sigma] [--head] > digest.json

Also prints the derivation's peak RSS (``ru_maxrss``) and time.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


def digest(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        t = x.detach().contiguous()
        return f"{t.dtype}{list(t.shape)}:" + hashlib.sha256(t.view(torch.uint8).numpy().tobytes()
                                                             if t.numel() else b"").hexdigest()[:20]
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: digest(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): digest(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [digest(v) for v in x]
    if isinstance(x, float):
        return x.hex()
    if isinstance(x, (int, str, bool)) or x is None:
        return x
    return type(x).__name__


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", type=Path)
    ap.add_argument("--variant", type=Path, default=None)
    ap.add_argument("--sigma", action="store_true")
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--cache", type=Path, default=None, help="derive through the table cache in this directory")
    a = ap.parse_args()
    from pgw.engine.fused2 import Fused2Weights, migration_multipliers
    from pgw.modelpack import ModelPack

    pack = ModelPack.open(a.pack, verify="fingerprint")
    peak = {"anon": 0, "file": 0}
    stop = threading.Event()

    def sample() -> None:  # private (anonymous) vs file-backed (memory-mapped) resident memory, peak of each
        while not stop.is_set():
            for ln in Path("/proc/self/status").read_text().splitlines():
                for k, name in (("anon", "RssAnon:"), ("file", "RssFile:")):
                    if ln.startswith(name):
                        peak[k] = max(peak[k], int(ln.split()[1]))
            time.sleep(0.02)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    kw: dict[str, Any] = {}
    if a.cache is not None:
        kw["cache_dir"] = a.cache
    if a.variant is not None:
        from pgw.modelpack.variant import hybrid_weights, load_variant

        _v, s = load_variant(a.variant, base_fingerprint=str(pack.fingerprint))
        w = hybrid_weights(pack, s, head=a.head, bits=8, sigma=a.sigma, **kw)
    else:
        mult = migration_multipliers(pack, 8, head=a.head)
        if kw:
            from pgw.modelpack.fused2_weights import derive_fused2_weights

            w = derive_fused2_weights(pack, multipliers=mult, sigma=a.sigma, head=a.head, **kw)
        else:
            w = Fused2Weights(pack, None, multipliers=mult, sigma=a.sigma, head=a.head)
    dt = time.perf_counter() - t0
    d = {k: digest(v) for k, v in sorted(vars(w).items()) if k not in ("surrogate", "variant")}
    stop.set()
    th.join()
    print(json.dumps({"digest": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(),
                      "seconds": round(dt, 1),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                      "peak_anon_mb": round(peak["anon"] / 1024, 1), "peak_file_mb": round(peak["file"] / 1024, 1),
                      "tables": d}, sort_keys=True))


if __name__ == "__main__":
    main()
