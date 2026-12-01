#!/usr/bin/env python
"""Plain mask factory, whole segments at model shapes, without a model: where a segment's time goes.

Runs the factory's real code path (:meth:`pgw.factory.generator.MaskGenerator.generate_into_store`: ChaCha20 ``r``,
the ``W8 r`` kernel, the check vectors and the output self-check, the segment writer) on synthetic int8 weights of
``--layers`` decoder layers at the shapes of ``--shape`` (default: Qwen2.5-32B), for ``--segments`` segments of
``--slots`` slots. Printed per segment: the factory's own log line (rng / gemm / check / write seconds), the same
split scaled to the whole model (``model layers / --layers``: the work per layer is identical), the kernel alone on
the same weights (``RingKernel.matmul`` on a prepared ``r``, best of three) and what is left of the segment besides
that kernel. The first segment includes one-off costs (the backend's probes, first page faults); the summary is the
median of the later ones.

    python benchmarks/factory_segment_bench.py --threads 16                      # 32B, 2 layers, 3 x 128 slots
    python benchmarks/factory_segment_bench.py --threads 16 --weights file       # weights mapped from a file
    python benchmarks/factory_segment_bench.py --threads 12,16,24 --layers 4 --json out.json
    PGW_FACTORY_FUSED_CHECKS=0 python benchmarks/factory_segment_bench.py ...    # any factory switch applies

``--weights memory`` keeps the weights in anonymous memory; ``--weights file`` writes them to a safetensors file
under ``--work`` and maps them the way a model pack does (``safe_open(...).get_tensor``). ``--store file`` (default)
writes real encrypted segments into a mask store under ``--work`` (deleted afterwards); ``--store null`` discards
them (only the range of every value is read), which shows the generator without the writer.

Memory at 32B shapes: 0.49 GB of weights per layer, plus per segment of 128 slots about 0.3 GB of ``W r`` for the
widest linear. Disk under ``--work`` (default ``/dev/shm`` where it exists): the weights file (``--weights file``)
and ``--segments`` segments of ``slots x 0.29 MB x layers``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # this checkout's pgw, not an installed one

import torch

#: name -> (hidden, mlp, key/value rows, layers)
SHAPES: dict[str, tuple[int, int, int, int]] = {
    "32b": (5120, 27648, 1024, 64),
    "7b": (3584, 18944, 512, 28),
    "tiny": (96, 320, 32, 2),
}


class SynthPack:
    """The part of a model pack the factory reads: specs, a fingerprint and the int8 weights (random)."""

    def __init__(self, shape: str, layers: int, weights: str, work: Path):
        from pgw.core import LINEAR_ORDER, LinearId, LinearKind, LinearSpec

        hidden, mlp, kv, _ = SHAPES[shape]
        dims = {LinearKind.QKV: (hidden + 2 * kv, hidden), LinearKind.O: (hidden, hidden),
                LinearKind.GATE_UP: (2 * mlp, hidden), LinearKind.DOWN: (hidden, mlp)}
        self.name = f"synthetic-{shape}-{layers}"
        self.fingerprint = os.urandom(32).hex()
        self._specs = [LinearSpec(LinearId(i, k), *dims[k]) for i in range(layers) for k in LINEAR_ORDER]
        gen = torch.Generator().manual_seed(1)
        self._mem: dict[str, torch.Tensor] = {}
        self._handle: Any = None
        self.path: Path | None = None
        made = {s.id.key: torch.randint(-127, 128, (s.out_features, s.in_features), dtype=torch.int8, generator=gen)
                for s in self._specs}
        if weights == "file":
            from safetensors import safe_open
            from safetensors.torch import save_file

            self.path = work / "weights.safetensors"
            save_file(made, str(self.path))
            made.clear()
            self._handle = safe_open(str(self.path), framework="pt", device="cpu")
        else:
            self._mem = made

    def linear_specs(self) -> list[Any]:
        return list(self._specs)

    def check_ring(self, params: Any) -> None:
        for s in self._specs:
            params.check_in_features(s.in_features)

    def load_linear(self, lid: Any, device: Any = "cpu") -> Any:
        key = str(lid)
        w8 = self._handle.get_tensor(key) if self._handle is not None else self._mem[key]
        return SimpleNamespace(w8=w8)

    def weight_bytes(self) -> int:
        return sum(s.out_features * s.in_features for s in self._specs)


class NullStore:
    """A sink that keeps nothing: every chunk's values are range-checked (one read), like a writer's first step."""

    class _Writer:
        def __init__(self, mask: int):
            self.mask = mask

        def write_linear(self, lid: Any, wr: torch.Tensor, uw: torch.Tensor) -> None:
            a = wr.numpy()
            if a.dtype.itemsize == 8 and a.size and (int(a.min()) < 0 or int(a.max()) > self.mask):
                raise ValueError("W r out of range")

        def commit(self) -> str:
            return os.urandom(8).hex()

        def abort(self) -> None:
            pass

    def writer(self, fingerprint: str, ring: Any, specs: Any, **kw: Any) -> Any:
        return self._Writer(int(ring.mask))

    def close(self) -> None:
        pass


def kernel_seconds(gen: Any, pack: SynthPack, slots: int, repeat: int = 3) -> float:
    """Seconds of ``RingKernel.matmul`` alone for every linear of the pack and ``slots`` rows (best of ``repeat``)."""
    from pgw.factory.kernels import RingKernel

    best = float("inf")
    rgen = torch.Generator().manual_seed(2)
    rs: dict[int, torch.Tensor] = {}
    for _ in range(repeat):
        total = 0.0
        for spec in gen.specs:
            w = pack.load_linear(spec.id).w8
            r = rs.get(spec.in_features)
            if r is None:
                r = rs[spec.in_features] = torch.randint(0, 1 << 32, (slots, spec.in_features), dtype=torch.int64,
                                                         generator=rgen)
            kern = RingKernel(w, gen.backend)
            t0 = time.perf_counter()
            out = kern.matmul(r, gen.ring)
            total += time.perf_counter() - t0
            del out, kern, w
        best = min(best, total)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="32b", choices=sorted(SHAPES))
    ap.add_argument("--layers", type=int, default=2, help="decoder layers generated (results are scaled to the model)")
    ap.add_argument("--slots", type=int, default=128, help="slots per segment")
    ap.add_argument("--segments", type=int, default=3, help="segments per thread count (the first is the warm-up)")
    ap.add_argument("--threads", default="", help="comma list (default: torch's thread count)")
    ap.add_argument("--weights", default="memory", choices=("memory", "file"))
    ap.add_argument("--store", default="file", choices=("file", "null"))
    ap.add_argument("--work", default="", help="directory for the weights file and the store (default: /dev/shm)")
    ap.add_argument("--chunk-slots", type=int, default=0, help="rows per kernel pass (default: the factory's)")
    ap.add_argument("--ring", default="K32A8")
    ap.add_argument("--check-field", default="p31", choices=("p31", "ring"),
                    help="segment check format (p31: one prime-field vector, what the SDK's standard schedule uses)")
    ap.add_argument("--no-pipeline", action="store_true", help="r, products and writing in series (no threads)")
    ap.add_argument("--json", default="", help="also write the rows to this file")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="  [%(name)s] %(message)s", stream=sys.stdout)
    from pgw.core.settings import ring_from_setting
    from pgw.factory import kernels as fk
    from pgw.factory.generator import MaskGenerator, format_stats

    ring = ring_from_setting(args.ring)
    model_layers = SHAPES[args.shape][3]
    scale = model_layers / args.layers
    threads = [int(t) for t in args.threads.split(",") if t] or [torch.get_num_threads()]
    base = Path(args.work) if args.work else (Path("/dev/shm") if Path("/dev/shm").is_dir() else None)  # noqa: S108
    work = Path(tempfile.mkdtemp(prefix="pgw-segbench-", dir=str(base) if base else None))
    rows: list[dict[str, Any]] = []
    try:
        torch.set_num_threads(max(threads))
        t0 = time.perf_counter()
        pack = SynthPack(args.shape, args.layers, args.weights, work)
        nat = fk._native_ringmm()
        print(f"cpus {os.cpu_count()}; torch {torch.__version__}; native kernel "
              f"{'isa ' + str(nat.ringmm_isa('auto')) if nat is not None else 'not built'}; "
              f"fused checks {os.environ.get('PGW_FACTORY_FUSED_CHECKS', '(default)')}")
        print(f"{args.shape}: {args.layers} of {model_layers} layers, {pack.weight_bytes() / 2**30:.2f} GiB of int8 "
              f"weights ({args.weights}; made in {time.perf_counter() - t0:.1f}s), ring {ring.name}, "
              f"{args.slots} slots per segment, store {args.store} under {work}")
        gen = MaskGenerator(pack, ring, device="cpu", pipeline=not args.no_pipeline,
                            check_field=None if args.check_field == "ring" else args.check_field)
        print(f"backend {gen.backend} ({fk.describe_backend(gen.backend)}), check field {args.check_field}, "
              f"checks {gen.checks_for()}, "
              f"self-check rows {gen.self_check_rows}, {gen.bytes_per_slot * scale / 1e6:.1f} MB per slot (model)")
        for t in threads:
            torch.set_num_threads(t)
            store: Any
            if args.store == "file":
                from pgw.maskstore import FileKeyProvider, MaskStore

                root = work / f"store-{t}"
                store = MaskStore.open(root, FileKeyProvider(work / f"kek-{t}", create=True))
            else:
                store = NullStore()
            print(f"\nthreads {t}")
            segs: list[dict[str, float]] = []
            try:
                for i in range(args.segments):
                    gen.generate_into_store(store, args.slots, chunk_slots=args.chunk_slots or None,
                                            factory_id="bench")
                    st = gen.last_stats
                    seg = {"seconds": st.seconds, "rng": st.rng_seconds, "gemm": st.gemm_seconds,
                           "check": st.check_seconds, "write": st.write_seconds}
                    segs.append(seg)
                    print(f"  segment {i}: {format_stats(st)}", flush=True)
            finally:
                store.close()
                if args.store == "file":
                    shutil.rmtree(work / f"store-{t}", ignore_errors=True)
            kern = kernel_seconds(gen, pack, args.slots)
            steady = segs[1:] or segs
            med = {k: statistics.median(s[k] for s in steady) for k in steady[0]}
            row = {"shape": args.shape, "layers": args.layers, "model_layers": model_layers, "threads": t,
                   "slots": args.slots, "weights": args.weights, "store": args.store, "backend": gen.backend,
                   "segments": segs, "kernel_s": kern,
                   "model": {k: v * scale for k, v in med.items()} | {"kernel": kern * scale},
                   "model_slots_s": args.slots / (med["seconds"] * scale),
                   "kernel_only_slots_s": args.slots / (kern * scale)}
            rows.append(row)
            m = row["model"]
            print(f"  whole model ({model_layers} layers, median of segments 1..): segment {m['seconds']:.2f}s = "
                  f"rng {m['rng']:.2f} + gemm {m['gemm']:.2f} + check {m['check']:.2f} + write {m['write']:.2f} "
                  f"(rng and write overlap the products)")
            print(f"  kernel alone {m['kernel']:.2f}s; inside the gemm timer besides the kernel "
                  f"{m['gemm'] - m['kernel']:.2f}s; segment besides the kernel {m['seconds'] - m['kernel']:.2f}s")
            x = gen.last_stats.extra
            row["checks"], row["out_pool_bytes"] = x.get("checks", "separate"), x.get("out_pool_bytes", 0)
            print(f"  check vectors: {row['checks']}; W r buffers kept for reuse: {row['out_pool_bytes'] / 1e6:.0f} MB")
            print(f"  RESULT threads={t} slots_per_s={row['model_slots_s']:.2f} "
                  f"kernel_only_slots_per_s={row['kernel_only_slots_s']:.2f} "
                  f"non_kernel_s={m['seconds'] - m['kernel']:.2f}", flush=True)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump({"rows": rows}, fh, indent=1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
