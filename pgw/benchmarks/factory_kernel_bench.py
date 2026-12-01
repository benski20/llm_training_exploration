#!/usr/bin/env python
"""Plain mask factory product kernel (``W8 r mod 2^32``) at model shapes, without a model.

Synthetic int8 weights of one decoder layer (the seven linears of a Qwen2.5 layer) are made in memory and every
backend the factory can choose computes ``W8 r`` for ``slots`` rows of ``r`` per pass. Printed per backend, thread
count and slots per pass: GMAC/s (1e9 ring multiply-adds per second) and the mask slots/s that rate gives for the
whole model (``layers`` such layers), plus the backend ``auto`` resolves to on this CPU and the gates' own log
lines. Works on any checkout that has ``pgw.factory.kernels.RingKernel`` (run it before and after a kernel change).

    python benchmarks/factory_kernel_bench.py                       # 32B and 7B shapes, 128 slots, all threads
    python benchmarks/factory_kernel_bench.py --threads 12,24 --slots 128,256
    python benchmarks/factory_kernel_bench.py --backends auto --shapes 32b --json out.json

Memory: the 32B layer is 0.5 GB of int8, ``r`` at 512 slots another 0.1 GB; the float64 backend adds an 8x copy of
one weight at a time (1.1 GB at 32B).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from typing import Any

import torch

#: name -> (hidden, mlp, key/value rows, layers)
SHAPES: dict[str, tuple[int, int, int, int]] = {
    "32b": (5120, 27648, 1024, 64),
    "7b": (3584, 18944, 512, 28),
}
BACKENDS = ("auto", "cpu_int8", "cpu_native", "cpu_native:amx", "cpu_native:avx512vnni", "cpu_native:avxvnni",
            "cpu_native:avx2", "cpu_f64")


def layer_linears(hidden: int, mlp: int, kv: int) -> list[tuple[str, int, int]]:
    """``(name, out_features, in_features)`` of one decoder layer."""
    return [("q", hidden, hidden), ("k", kv, hidden), ("v", kv, hidden), ("o", hidden, hidden),
            ("gate", mlp, hidden), ("up", mlp, hidden), ("down", hidden, mlp)]


def cpu_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"machine": platform.machine(), "cpus": os.cpu_count(), "torch": torch.__version__}
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            txt = fh.read()
        model = [ln.split(":", 1)[1].strip() for ln in txt.splitlines() if ln.startswith("model name")]
        flags = next((ln.split(":", 1)[1].split() for ln in txt.splitlines() if ln.startswith("flags")), [])
        facts["model"] = model[0] if model else "?"
        facts["flags"] = sorted(f for f in flags if f.startswith(("amx", "avx512_vnni", "avx_vnni", "avx2", "avx512f")))
    except OSError:
        pass
    return facts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shapes", default="32b,7b")
    ap.add_argument("--threads", default="", help="comma list (default: torch's thread count)")
    ap.add_argument("--slots", default="128", help="comma list of slots per pass")
    ap.add_argument("--backends", default="auto,cpu_int8,cpu_native,cpu_f64",
                    help=f"comma list of {', '.join(BACKENDS)}")
    ap.add_argument("--linears", default="", help="comma list of linear names (default: the whole layer)")
    ap.add_argument("--repeat", type=int, default=2, help="timed passes per cell (best is reported)")
    ap.add_argument("--json", default="", help="also write the rows to this file")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="  [%(name)s] %(message)s", stream=sys.stdout)
    from pgw.core.ring import RingParams
    from pgw.factory import kernels as fk

    ring = RingParams(32, 8)
    facts = cpu_facts()
    print(f"cpu: {facts.get('model', '?')}; {facts.get('cpus')} cpus; {' '.join(facts.get('flags', []))}; "
          f"torch {facts['torch']}")
    nat = fk._native_ringmm()
    print(f"native kernel: {'isa ' + str(nat.ringmm_isa('auto')) if nat is not None else 'not built'}")
    threads = [int(t) for t in args.threads.split(",") if t] or [torch.get_num_threads()]
    torch.set_num_threads(max(threads))
    auto = fk.resolve_backend(torch.device("cpu"), "auto", 32)
    desc = getattr(fk, "describe_backend", None)
    print(f"auto backend at K32: {auto}" + (f" ({desc(auto)})" if desc is not None else ""))

    rows: list[dict[str, Any]] = []
    gen = torch.Generator().manual_seed(1)
    for shape in [s for s in args.shapes.split(",") if s]:
        hidden, mlp, kv, layers = SHAPES[shape]
        lin = layer_linears(hidden, mlp, kv)
        macs_slot = layers * sum(m * n for _, m, n in lin)
        if args.linears:
            lin = [x for x in lin if x[0] in args.linears.split(",")]
        macs_pass = sum(m * n for _, m, n in lin)
        ws = {name: torch.randint(-128, 128, (m, n), dtype=torch.int8, generator=gen) for name, m, n in lin}
        print(f"\n{shape}: hidden {hidden}, mlp {mlp}, {layers} layers, {macs_slot / 1e9:.1f} GMAC per slot; "
              f"timing {', '.join(x[0] for x in lin)} ({macs_pass / 1e6:.0f} MMAC per slot)")
        print(f"  {'backend':<24}{'threads':>8}{'slots':>7}{'seconds':>9}{'GMAC/s':>9}{'/thread':>9}{'slots/s':>9}")
        for name in [b for b in args.backends.split(",") if b]:
            backend, _, isa = name.partition(":")
            backend = auto if backend == "auto" else backend
            if isa:
                os.environ["PGW_RINGMM_ISA"] = isa
            else:
                os.environ.pop("PGW_RINGMM_ISA", None)
            try:
                kerns = {n_: fk.RingKernel(w, fk.resolve_backend(torch.device("cpu"), backend, 32))
                         for n_, w in ws.items()}
            except Exception as exc:
                print(f"  {name:<24} unavailable: {type(exc).__name__}: {exc}")
                continue
            for slots in [int(s) for s in args.slots.split(",") if s]:
                rs = {n_: torch.randint(0, 1 << 32, (slots, w.shape[1]), dtype=torch.int64, generator=gen)
                      for n_, w in ws.items()}
                for t in threads:
                    torch.set_num_threads(t)
                    best = float("inf")
                    for i in range(args.repeat + 1):  # the first pass warms up (float copies, page faults)
                        t0 = time.perf_counter()
                        for n_, kern in kerns.items():
                            kern.matmul(rs[n_], ring)
                        if i:
                            best = min(best, time.perf_counter() - t0)
                    gmac = slots * macs_pass / best / 1e9
                    row = {"shape": shape, "backend": name, "resolved": backend, "threads": t, "slots": slots,
                           "seconds": best, "gmac_s": gmac, "slots_s": gmac * 1e9 / macs_slot}
                    rows.append(row)
                    print(f"  {name:<24}{t:>8}{slots:>7}{best:>9.3f}{gmac:>9.1f}{gmac / t:>9.1f}"
                          f"{row['slots_s']:>9.2f}", flush=True)
            del kerns
        os.environ.pop("PGW_RINGMM_ISA", None)
        del ws
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"cpu": facts, "auto": auto, "rows": rows}, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
