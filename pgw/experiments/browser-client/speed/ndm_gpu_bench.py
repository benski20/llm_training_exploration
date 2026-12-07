#!/usr/bin/env python3
"""Provider cost of the no-download-masks experiment on a GPU (NDM.md, section 6): the torch kernels of
``pgw.service.ndm_torch`` on a real pack, per stage, for mask groups and for the once-per-session check values,
with the key-switch operand recomputed, on disk, or pinned in device memory. UNREVIEWED DESIGN, experiment.

Self-contained: it needs the pack, ``libpgw_ndm.so`` (``--lib`` or ``PGW_NDM_LIB``; wire packing, the public
ring elements, and the reference it verifies against) and torch. No hint files, no provider process, no client:
bodies are uniform bytes (what ring-LWE bodies look like to the provider) and the reply keys come from the
library's own client half with fixed seeds.

What it does, in order:

1. ``verify``: for the first ``--verify`` forward linears and their transposed matrices, one request through
   the torch provider and through the Rust provider: the replies must be equal byte for byte. Fatal otherwise.
2. ``prepare`` (strategies ``disk`` and ``mix``): the one-off work, timed: writing the operands to ``--store``
   and/or pinning them in device memory.
3. ``--groups`` passes over the chosen matrices, per-stage wall seconds for each. A pass answers one mask
   group (64 slots: 50 positions), or with ``--concurrent N`` the groups of N visitors at once: N requests per
   matrix against one pass over its operand (``masks_batch``: what the route does when visitors' requests
   meet). The cost per group is then the pass divided by N.
4. the check values of one session (the transposed matrices, 21 slots), unless ``--no-checks``.

With ``--layers N`` only the decoder linears of the first N layers are used and the whole model is ARITHMETIC
by output rows (labelled); ``--layers all`` runs every decoder linear, the LM head and the lookup table.

    PYTHONPATH=src python experiments/browser-client/speed/ndm_gpu_bench.py --pack $PACK --lib $PGW_NDM_LIB \
        --device cuda --strategy recompute --layers 4 --groups 2 --out /tmp/ndm_gpu_recompute.json

``--selfcheck`` asserts every arithmetic bound on the data (slower: not for timing).
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from pgw.service.ndm_provider import CHECK_SLOTS, NdmProvider, PackMatrices, load_lib
from pgw.service.ndm_torch import TorchNdmProvider

#: measured on the CPU at 0.5B (NDM.md section 6; 4 vCPUs): per padded output row of the decoder, one 64-slot group
CPU = {"cold_core_ms_per_row": 1.56, "cold_wall_ms_per_row_4_threads": 22.4e3 / 50688,
       "held_core_ms_per_row": 0.059, "held_wall_ms_per_row_4_threads": 0.94e3 / 50688,
       "whole_model_group_cold": {"core_s": 945, "wall_s": 269}, "whole_model_group_held_core_s": 28,
       "whole_model_checks_cold": {"core_s": 854, "wall_s": 253}}
STAGES = ("operand_s", "read_s", "write_s", "gemm_s", "keyswitch_s", "load_s", "total_s")


def dir_bytes(path: str | None) -> int:
    if not path or not os.path.isdir(path):
        return 0
    return sum(f.stat().st_size for f in Path(path).iterdir() if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--lib", default=os.environ.get("PGW_NDM_LIB", ""), help="libpgw_ndm.so (default: PGW_NDM_LIB)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strategy", choices=("recompute", "disk", "mix"), default="recompute")
    ap.add_argument("--layers", default="4", help="decoder layers to run (N), or 'all' (plus head and lookup table)")
    ap.add_argument("--groups", type=int, default=2, help="passes over the matrices (each: one group per visitor)")
    ap.add_argument("--concurrent", type=int, default=1, help="visitors whose groups share each pass (N requests "
                    "per matrix in one batch, one pass over the operand)")
    ap.add_argument("--out", default="", help="write the JSON here as well")
    ap.add_argument("--store", default="", help="disk, mix: the operand directory (64 KB per output row)")
    ap.add_argument("--store-gb", type=float, default=0.0, help="largest size of --store (0: no limit)")
    ap.add_argument("--keep-store", action="store_true", help="do not delete --store at the end")
    ap.add_argument("--vram-mb", type=int, default=0, help="mix: device memory for pinned operands")
    ap.add_argument("--work-mb", type=int, default=3072, help="device working memory of one request")
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--no-checks", action="store_true", help="skip the check values (transposed matrices)")
    ap.add_argument("--verify", type=int, default=1, help="linears verified against the Rust kernels (0: none)")
    ap.add_argument("--threads", type=int, default=0, help="threads of the Rust reference")
    ap.add_argument("--limb-bits", type=int, default=8)
    ap.add_argument("--float64", action="store_true", help="float64 matmuls (use --limb-bits 28)")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls: NOT covered by the exactness "
                    "argument; only to see whether verification still passes and what it gains")
    ap.add_argument("--selfcheck", action="store_true", help="assert every arithmetic bound on the data (slow)")
    a = ap.parse_args()
    if a.strategy == "disk" and not a.store:
        ap.error("--strategy disk needs --store DIR")
    if not a.lib:
        ap.error("--lib or PGW_NDM_LIB: build rust/pgw-ndm (cargo build --release)")
    cuda = a.device.startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = bool(a.tf32)
        torch.backends.cudnn.allow_tf32 = bool(a.tf32)

    lib = load_lib(a.lib)
    t0 = time.perf_counter()
    mats = PackMatrices(a.pack)
    everything = a.layers == "all"
    fwd = [k for k in mats.decoder_ids if everything or int(k.split(".")[0]) < int(a.layers)]
    if everything:
        fwd += [mats.head_id, "embed"]
    tr = ["t/" + k for k in fwd]
    prov = TorchNdmProvider(lib, mats, d=a.slots, device=a.device, strategy=a.strategy, vram_bytes=a.vram_mb << 20,
                            store_dir=a.store or None, store_bytes=int(a.store_gb * 2**30),
                            work_bytes=a.work_mb << 20, threads=a.threads,
                            kernels={"limb_bits": a.limb_bits, "float64": a.float64, "check": a.selfcheck,
                                     "allow_tf32": a.tf32})
    k = prov.k
    rows_f = sum(prov.pads(m)[2] for m in fwd)
    rows_t = sum(prov.pads(m)[2] for m in tr)
    all_f = [*mats.decoder_ids, mats.head_id, "embed"]
    model_rows_f = sum(prov.pads(m)[2] for m in all_f)
    model_rows_t = sum(prov.pads("t/" + m)[2] for m in all_f)
    out: dict[str, Any] = {
        "what": "ndm provider on a torch device (UNREVIEWED DESIGN, experiment)",
        "args": vars(a), "torch": torch.__version__, "device": a.device,
        "gpu": torch.cuda.get_device_name(k.device) if cuda else None,
        "gpu_free_total_GB_at_start": ([round(x / 2**30, 2) for x in torch.cuda.mem_get_info(k.device)]
                                       if cuda else None),
        "matrices": len(fwd), "output_rows": {"masks": rows_f, "check_values": rows_t},
        "whole_model_output_rows": {"masks": model_rows_f, "check_values": model_rows_t},
        "operand_GB_for_these_rows": {"masks": round(rows_f * prov.block_bytes / prov.pack / 2**30, 2),
                                      "check_values": round(rows_t * prov.block_bytes / prov.pack / 2**30, 2)},
        "rows_per_step": prov.rows_step, "limbs": k.limbs, "float": str(k.ftype),
        "open_pack_s": round(time.perf_counter() - t0, 2),
    }

    # reply keys from the library's client half, fixed seeds
    ex = lib.ex
    ex.pgw_ndm_out_ptr.restype = C.c_void_p
    ex.pgw_ndm_out_len.restype = C.c_size_t
    fp = mats.fingerprint.encode()
    assert ex.pgw_ndm_init(fp, len(fp), a.slots, CHECK_SLOTS) == 0

    def key_wire(i: int) -> bytes:
        assert ex.pgw_ndm_group_begin(C.create_string_buffer(hashlib.sha256(b"ndm-gpu-bench %d" % i).digest(), 32)) == 0
        wire = C.string_at(ex.pgw_ndm_out_ptr(), ex.pgw_ndm_out_len())
        ex.pgw_ndm_group_end()
        return wire

    rng = np.random.default_rng(1)

    def bodies(mid: str, slots: int) -> bytes:
        return rng.integers(0, 256, size=prov.pads(mid)[3] * slots * 7, dtype=np.uint8).tobytes()

    wires = [key_wire(i) for i in range(a.concurrent + 1)]
    t0 = time.perf_counter()
    keys = [prov.unpack_key(w) for w in wires]
    k.sync()
    out["unpack_key_ms_each"] = round(1e3 * (time.perf_counter() - t0) / len(keys), 1)
    check_slots = min(a.slots, 7 + CHECK_SLOTS)

    # 1. verify against the Rust kernels (their own provider, operand recomputed on the CPU)
    if a.verify:
        ref = NdmProvider(lib, mats, d=a.slots, threads=a.threads, cache_bytes=0)
        beta = ref.unpack_key(wires[-1])
        ver: list[dict[str, Any]] = []
        for mid, slots in [(m, a.slots) for m in fwd[:a.verify]] + [(m, check_slots) for m in tr[:a.verify]]:
            bd = bodies(mid, slots)
            t1 = time.perf_counter()
            want, _ = ref.masks(mid, beta, bd, slots)
            t2 = time.perf_counter()
            got, _ = prov.masks(mid, keys[-1], bd, slots)
            t3 = time.perf_counter()
            ver.append({"matrix": mid, "shape": list(mats.shape(mid)), "slots": slots, "equal": got == want,
                        "reply_sha256": hashlib.sha256(got).hexdigest(), "rust_cpu_s": round(t2 - t1, 2),
                        "torch_s_first_call": round(t3 - t2, 2)})
            print(f"verify {mid}: {'bit-identical to the Rust kernels' if got == want else 'DIFFERENT'}", flush=True)
        out["verify"] = ver
        if not all(v["equal"] for v in ver):
            print(json.dumps(out, indent=1))
            raise SystemExit("FAILED: the torch provider's reply differs from the Rust kernels")
        del ref
        if a.strategy == "mix":  # the verification pinned its matrices: time the preparation from nothing
            prov._pinned.clear()
            prov.pinned_bytes = 0
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(k.device)

    def run(mids: list[str], slots: int, ks: list[Any]) -> dict[str, Any]:
        """One pass over ``mids`` with one request per key (batched per matrix when there are several)."""
        tot: dict[str, float] = {}
        k.sync()
        w0, c0 = time.perf_counter(), time.process_time()
        for mid in mids:
            res = prov.masks_batch(mid, [(key, bodies(mid, slots), slots) for key in ks])
            for name, v in res[0][1].items():
                tot[name] = tot.get(name, 0.0) + v
        k.sync()
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        r: dict[str, Any] = {"wall_s": round(wall, 3), "process_cpu_s": round(cpu, 2)}
        r.update({s: round(tot.get(s, 0.0), 3) for s in STAGES})
        return r

    # 2. one-off preparation
    if a.strategy in ("disk", "mix"):
        k.sync()
        t0 = time.perf_counter()
        st = prov.prepare(fwd if a.no_checks else fwd + tr)
        k.sync()
        prep = time.perf_counter() - t0
        out["prepare"] = {"wall_s": round(prep, 2), **{n: round(v, 2) for n, v in st.items()},
                          "pinned_GB": round(prov.pinned_bytes / 2**30, 2),
                          "pinned_rows": prov.cached_rows(), "disk_GB": round(dir_bytes(a.store) / 2**30, 2),
                          "files_on_disk": len(prov.store.files) if prov.store else 0}
        print(f"one-off preparation: {prep:.1f} s ({out['prepare']})", flush=True)

    # 3. mask groups
    group_rows = a.slots - CHECK_SLOTS
    groups: list[dict[str, Any]] = []
    for i in range(a.groups):
        groups.append({"groups_in_pass": a.concurrent, **run(fwd, a.slots, keys[:a.concurrent])})
        print(f"pass {i}: {groups[-1]}", flush=True)
    out["mask_passes"] = groups
    last = groups[-1]
    per_group = last["wall_s"] / a.concurrent
    scale = model_rows_f / rows_f
    out["masks"] = {
        "groups_per_pass": a.concurrent, "wall_s_per_pass_these_rows_last_pass": last["wall_s"],
        "wall_s_per_group_these_rows_last_pass": round(per_group, 3),
        "wall_ms_per_output_row": round(1e3 * per_group / rows_f, 5),
        "whole_model_wall_s_per_group" + ("" if everything else "_ARITHMETIC_by_rows"): round(per_group * scale, 2),
        "wall_s_per_position" + ("" if everything else "_ARITHMETIC_by_rows"): round(per_group * scale / group_rows, 4),
        "times_faster_than_cpu_per_row": {
            "vs_cold_wall_4_threads": round(CPU["cold_wall_ms_per_row_4_threads"] * rows_f / (1e3 * per_group), 1),
            "vs_cold_core_seconds": round(CPU["cold_core_ms_per_row"] * rows_f / (1e3 * per_group), 1),
            "vs_held_in_44GB_wall_4_threads": round(
                CPU["held_wall_ms_per_row_4_threads"] * rows_f / (1e3 * per_group), 2),
            "vs_held_in_44GB_core_seconds": round(CPU["held_core_ms_per_row"] * rows_f / (1e3 * per_group), 2)},
    }

    # 4. check values of one session
    if not a.no_checks:
        chk = run(tr, check_slots, [keys[0]])
        scale_t = model_rows_t / rows_t
        out["check_values_once_per_session"] = {
            **chk, "slots": check_slots,
            "whole_model_wall_s" + ("" if everything else "_ARITHMETIC_by_rows"): round(chk["wall_s"] * scale_t, 2)}
        print(f"check values: {chk}", flush=True)

    out["cpu_reference_0.5B_measured"] = CPU
    if cuda:
        out["gpu_peak_GB"] = {"allocated": round(torch.cuda.max_memory_allocated(k.device) / 2**30, 2),
                              "reserved": round(torch.cuda.max_memory_reserved(k.device) / 2**30, 2)}
    out["pinned_GB"] = round(prov.pinned_bytes / 2**30, 2)
    out["disk_GB"] = round(dir_bytes(a.store) / 2**30, 2)
    if a.store and not a.keep_store:
        prov.store = None
        shutil.rmtree(a.store, ignore_errors=True)
    text = json.dumps(out, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
