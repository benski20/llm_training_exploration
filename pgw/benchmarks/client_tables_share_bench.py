"""The client's processes deriving the fused tables at once: private copies vs one shared, memory-mapped copy.

Starts the client's roles as separate processes, as the SDK does: the gateway (``load_fused2_weights``: the model
variant's hybrid tables with spectral norms, then its weight-free tables) and ``--workers`` mask-factory processes
(``hybrid_weights(..., sigma=False)``, then every int8 matrix read once, as the hint build and the check words do,
and kept). With ``--cache DIR`` every role uses the shared table cache (``pgw.modelpack.table_cache``); without, each
derives its own copy in memory (the earlier behaviour; run it from the earlier code for the "before" numbers).
Samples every process every 0.1 s: peak RSS, private (``RssAnon``), file-backed (``RssFile``) and ``Pss`` (shared
pages split between the processes that map them), and the sum of the peaks' PSS. JSON on stdout.

    PYTHONPATH=src python benchmarks/client_tables_share_bench.py PACK VARIANT_DIR --workers 1 [--cache DIR]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


def _kb(text: str, key: str) -> int:
    for ln in text.splitlines():
        if ln.startswith(key + ":"):
            return int(ln.split()[1])
    return 0


def mem(pid: int) -> dict[str, int] | None:
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        pss = _kb(Path(f"/proc/{pid}/smaps_rollup").read_text(), "Pss")
    except OSError:
        return None
    return {"rss": _kb(st, "VmRSS"), "anon": _kb(st, "RssAnon"), "file": _kb(st, "RssFile"), "pss": pss}


def role(kind: str, pack_dir: str, vdir: str, cache: str | None, ready: Any, done: Any) -> None:
    import torch

    torch.set_num_threads(1)
    from types import SimpleNamespace

    from pgw.modelpack import ModelPack
    from pgw.modelpack.variant import hybrid_weights, load_variant

    pack = ModelPack.open(pack_dir, verify="fingerprint")
    if os.environ.get("BENCH_SIGMA_DIR"):  # a recorded table (as the library ships for its pinned models)
        from pgw.modelpack import fused2_weights

        fused2_weights.SIGMA_DIR = os.environ["BENCH_SIGMA_DIR"]
    if kind == "gateway":
        from pgw.engine.fused2_masks import gateway_tables
        from pgw.gateway.fused2 import load_fused2_weights

        cfg = SimpleNamespace(head_mode="provider_int8", fused2_variant_path=vdir, fused2_variant_fingerprint=None,
                              fused2_migrate_bits=8)
        if cache is not None:
            cfg.fused2_tables_cache_dir = cache
        w = load_fused2_weights(pack, cfg)
        keep = gateway_tables(w, keep_qkv0=True)
        del w
    else:
        _v, s = load_variant(vdir, base_fingerprint=str(pack.fingerprint))
        kw = {"cache_dir": cache} if cache is not None else {}
        keep = hybrid_weights(pack, s, head=True, bits=8, sigma=False, **kw)
        total = 0
        for lin in keep.all_linears():  # every matrix read once (hint build, check words), kept
            step = max(1, (1 << 20) // max(1, lin.n))
            for r in range(0, lin.m, step):
                total += int(lin.w8[r : r + step].sum(dtype=torch.int64))
    ready.set()
    done.wait()
    del keep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("variant")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--stagger-s", type=float, default=0.0, help="start the factory roles this long after the gateway")
    ap.add_argument("--after-gateway", action="store_true", help="start the factory roles once the gateway is ready")
    ap.add_argument("--make-sigmas", default=None, help="record the variant's sigma table into this directory, exit")
    a = ap.parse_args()
    if a.make_sigmas:
        from pgw.modelpack import ModelPack
        from pgw.modelpack.fused2_weights import record_sigmas, sigma_table_doc, sigma_table_name
        from pgw.modelpack.variant import hybrid_weights, load_variant

        pack = ModelPack.open(a.pack, verify="fingerprint")
        v, s = load_variant(a.variant, base_fingerprint=str(pack.fingerprint))
        with record_sigmas() as rec:
            hybrid_weights(pack, s, head=True, bits=8, sigma=True)
        name = sigma_table_name(str(pack.fingerprint), v.fingerprint, bits=8, head=True)
        Path(a.make_sigmas).mkdir(parents=True, exist_ok=True)
        doc = sigma_table_doc(rec, base_fingerprint=str(pack.fingerprint), variant_fingerprint=v.fingerprint, bits=8,
                              head=True)
        (Path(a.make_sigmas) / f"{name}.json").write_text(json.dumps(doc))
        return 0
    ctx = mp.get_context("spawn")
    done = ctx.Event()
    procs: list[tuple[str, Any, Any]] = []
    kinds = ["gateway"] + [f"factory{i}" for i in range(a.workers)]
    peaks: dict[str, dict[str, int]] = {k: {"rss": 0, "anon": 0, "file": 0, "pss": 0} for k in kinds}
    t0 = time.monotonic()
    for k in kinds:
        ready = ctx.Event()
        p = ctx.Process(target=role, args=("gateway" if k == "gateway" else "factory", a.pack, a.variant, a.cache,
                                           ready, done), daemon=True)
        p.start()
        procs.append((k, p, ready))
        if k == "gateway" and a.after_gateway:  # as the SDK does: the factory starts once the model is ready
            while not ready.is_set():
                if p.exitcode not in (None, 0):
                    raise SystemExit("the gateway role failed")
                m = mem(p.pid or 0)
                if m:
                    for f in m:
                        peaks[k][f] = max(peaks[k][f], m[f])
                time.sleep(0.1)
        if k == "gateway" and a.stagger_s:
            end = time.monotonic() + a.stagger_s
            while time.monotonic() < end:
                m = mem(p.pid or 0)
                if m:
                    for f in m:
                        peaks[k][f] = max(peaks[k][f], m[f])
                time.sleep(0.1)
    steady: dict[str, dict[str, int]] = {}
    while True:
        for k, p, _r in procs:
            m = mem(p.pid or 0)
            if m:
                for f in m:
                    peaks[k][f] = max(peaks[k][f], m[f])
        if all(r.is_set() for _k, _p, r in procs):
            time.sleep(0.5)
            for k, p, _r in procs:
                steady[k] = mem(p.pid or 0) or {}
            break
        if any(p.exitcode not in (None, 0) for _k, p, _r in procs):
            raise SystemExit("a role failed")
        time.sleep(0.1)
    done.set()
    for _k, p, _r in procs:
        p.join(60)
    mb = {k: {f: round(v / 1024, 1) for f, v in d.items()} for k, d in peaks.items()}
    st = {k: {f: round(v / 1024, 1) for f, v in d.items()} for k, d in steady.items()}
    print(json.dumps({"cache": a.cache is not None, "workers": a.workers, "seconds": round(time.monotonic() - t0, 1),
                      "peak_mb": mb, "steady_mb": st,
                      "sum_peak_anon_mb": round(sum(d["anon"] for d in mb.values()), 1),
                      "sum_steady_pss_mb": round(sum(d.get("pss", 0) for d in st.values()), 1),
                      "sum_steady_anon_mb": round(sum(d.get("anon", 0) for d in st.values()), 1)}, indent=1))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
