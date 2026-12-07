#!/usr/bin/env python3
"""Provider cost of one mask group of the no-download-masks experiment, per stage, with the key-switch operand
recomputed (cold) and held in memory (cached), on the first ``--layers`` decoder layers of a real pack.

Per output row the work is the same for every decoder linear of a kind, so the figures scale to the whole model
by rows (the operand's cost also by input width: it is ``rows * in_features * 4096`` multiply-adds).

    PYTHONPATH=pgw/src python speed/ndm_provider_bench.py --pack $PACK --lib .../libpgw_ndm.so --layers 4
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import resource
import time

import numpy as np

from pgw.service.ndm_provider import NdmProvider, PackMatrices, load_lib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--lib", required=True, help="libpgw_ndm.so")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 1])
    a = ap.parse_args()

    lib = load_lib(a.lib)
    mats = PackMatrices(a.pack)
    ids = [k for k in mats.decoder_ids if int(k.split(".")[0]) < a.layers]
    rows = sum(mats.shape(k)[0] for k in ids)
    ex = lib.ex
    ex.pgw_ndm_out_ptr.restype = C.c_void_p
    ex.pgw_ndm_out_len.restype = C.c_size_t
    fp = mats.fingerprint.encode()
    assert ex.pgw_ndm_init(fp, len(fp), a.slots, 14) == 0
    assert ex.pgw_ndm_group_begin(C.create_string_buffer(os.urandom(32), 32)) == 0
    key = C.string_at(ex.pgw_ndm_out_ptr(), ex.pgw_ndm_out_len())
    rng = np.random.default_rng(1)
    out: dict[str, object] = {"layers": a.layers, "matrices": len(ids), "output_rows": rows, "slots": a.slots,
                              "cpus": os.cpu_count(), "operand_GB_for_these_rows": round(rows * 65536 / 2**30, 2),
                              "decoder_rows": mats.decoder_rows}
    for th in a.threads:
        prov = NdmProvider(lib, mats, d=a.slots, threads=th, cache_bytes=(rows + 4096) * 65536)
        beta = prov.unpack_key(key)
        assert beta is not None
        res = {}
        for label in ("cold", "cached"):
            tot: dict[str, float] = {}
            c0, t0 = time.process_time(), time.perf_counter()
            for mid in ids:
                _m, _n, _mp, n_pad = prov.pads(mid)
                bodies = rng.integers(0, 256, size=n_pad * a.slots * 7, dtype=np.uint8).tobytes()
                _reply, st = prov.masks(mid, beta, bodies, a.slots)
                for k, v in st.items():
                    tot[k] = tot.get(k, 0.0) + v
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            res[label] = {"wall_s": round(wall, 2), "cpu_s": round(cpu, 2),
                          "operand_s": round(tot["operand_s"], 2), "gemm_s": round(tot["gemm_s"], 3),
                          "keyswitch_s": round(tot["keyswitch_s"], 3), "load_unpack_s": round(tot["load_s"], 3),
                          "cpu_ms_per_output_row": round(1e3 * cpu / rows, 4),
                          "whole_decoder_cpu_s_by_rows": round(cpu * mats.decoder_rows / rows, 1)}
        out[f"threads_{th}"] = res
        del prov
    out["peak_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
