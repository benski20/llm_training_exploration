"""The client's work in a long prompt pass (`prepare`, `step`, `finish`), on the client library's path.

``TransformerModel`` + ``MaskedBackend`` as the client library configures them for a long prompt (TripEngine, the
prime-field check, the outbound-noise monitor, native float path, ``pipeline_blocks = 4``, lane-sized blocks,
chunked prompt pass of 256 rows, an incremental chunked reservation over an encrypted file mask store with
128-slot segments), a model with the real widths of the preset and ``--layers`` layers, and a stub provider that
answers at once with zeros (all linear weights are zero, so that is the exact answer) and says it has a trip lane
of 256 rows and ``--flight`` connections. Every second measured is the client's.

    PYTHONPATH=src python benchmarks/prompt_pass_bench.py --preset 7b --layers 2 --rows 512 --repeat 5 \
        --workdir /dev/shm/pp [--chunk 256|0] [--delay-ms 0] [--json out.json]

Prints, per run, the model's prompt-pass profile (``prepare_ms``, ``step_ms``, ``finish_ms``, ``hop_ms``, waits),
the mask read counters and a SHA-256 over the answer's tokens and log-probabilities (it must not change with any
client-side switch). ``--delay-ms`` adds a provider/network time per block (asyncio sleep: no client CPU).
Numbers are for this machine. With the blocks of a trip worked on side by side (``PGW_PROMPT_BLOCK_THREADS``, 0 for
one after the other) ``prepare_ms`` and ``finish_ms`` are sums over the block threads: compare ``pass_ms``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # as the pgw CLI does
# the client library's native per-trip stack (pgw.sdk.engine.NATIVE_ENV; read when pgw's modules are imported)
for _k in ("PGW_TRIP_FAST", "PGW_TRIP_NATIVE", "PGW_TRIP_DRIVER", "PGW_DECODE_NATIVE", "PGW_TRIP_DECRYPT_AHEAD",
           "PGW_TRIP_LEASE_AHEAD", "PGW_LANE_MULTI", "PGW_SYNC_MULTI", "PGW_TRIP_NATIVE_MULTI",
           "PGW_DECODE_NATIVE_MULTI"):
    os.environ.setdefault(_k, "1")

HERE = Path(__file__).resolve().parent


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"pgw_bench_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from pgw.core import RingParams
    from pgw.engine import Generator, MaskedBackend, SamplingParams, TransformerModel
    from pgw.factory import MaskGenerator
    from pgw.gateway.masks import WindowedReservation
    from pgw.maskstore import FileKeyProvider, MaskStore
    from pgw.maskstore import store as store_mod
    from pgw.maskstore.counters import FileMonotonicCounter
    from pgw.modelpack import ModelPack
    from pgw.observability.noise import OutboundNoiseMonitor
    from pgw.wire.messages import ComputeResponse, ComputeResult

    dec = _load("decode_cpu_bench")
    work = Path(args.workdir or tempfile.mkdtemp(prefix="pgw-pp-"))
    work.mkdir(parents=True, exist_ok=True)
    rows, tokens = int(args.rows), int(args.tokens)
    need_pos = rows + tokens + 64
    pack = ModelPack.open(dec.build_pack(work, args.preset, args.layers,
                                         2048 if need_pos <= 2048 else 1 << (need_pos - 1).bit_length()))
    ring = RingParams.from_name(args.ring)
    chunk = 8  # the client library's mask_chunk_slots
    per = rows + tokens + 4 * chunk
    slots = per * (args.repeat + 1) + 2 * int(args.segment_slots)
    kp = FileKeyProvider(work / "kek", create=True)
    store_dir, counter_dir = work / f"store-{time.time_ns()}", work / f"counter-{time.time_ns()}"
    store = MaskStore.open(store_dir, kp, fsync=False, counter=FileMonotonicCounter(counter_dir, fsync=False))
    t0 = time.perf_counter()
    gen_masks = MaskGenerator(pack, ring, check_field="p31")
    left = slots
    while left > 0:  # segments of the client library's size (a prompt block crosses their boundaries)
        n = min(left, int(args.segment_slots))
        gen_masks.generate_into_store(store, n, factory_id="pp")
        left -= n
    print(f"factory: {slots} slots in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    outm = {sp.id.key: sp.out_features for sp in pack.linear_specs()}
    nb = ring.k // 8
    delay = float(args.delay_ms) / 1e3

    class StubLane:
        """Instant all-zero answers; reports a trip lane that takes prompt blocks (public capacities)."""

        sync_stream = True

        def _answer(self, req: Any) -> Any:
            return ComputeResponse(req.request_id, tuple(
                ComputeResult(i.linear, i.rows, bytes(i.rows * outm[i.linear] * nb)) for i in req.items))

        def compute_sync(self, req: Any) -> Any:
            if delay > 0:
                time.sleep(delay)
            return self._answer(req)

        async def compute(self, req: Any) -> Any:
            if delay > 0:
                await asyncio.sleep(delay)
            return self._answer(req)

        def multi_item_rows(self) -> int:
            return 256

        def lane_connections(self) -> int:
            return int(args.flight)

    noise = OutboundNoiseMonitor(ring, sample_rate=0.05, fail_closed=True)
    backend = MaskedBackend(pack, None, StubLane(), ring, pack.fingerprint, min_soundness_bits=20,
                            noise_monitor=noise, prime_check=True)
    dec.set_wnorm(backend, pack, 0.3)
    backend.warm_trip_engine()
    model = TransformerModel(pack, backend)
    model.sync_decode = True
    model.set_float_ops("native")
    model.pipeline_blocks = max(2, int(getattr(backend, "pipeline_blocks", 2)))
    model.pipeline_lane = 1
    model.prefill_chunk_rows = int(args.chunk)
    model.prefill_profile = {}
    fp = pack.fingerprint

    def factory(n: int) -> Any:
        first = min(n, (int(args.chunk) or rows) + chunk)
        res = store.reserve(fp, ring, first)
        w = WindowedReservation(res, lambda s: store.reserve(fp, ring, s), cap=n + chunk, window=chunk,
                                ahead=True, chunked=True)
        if args.chunk:
            w.prompt_stream = True  # type: ignore[attr-defined]
        return w

    gen = Generator(model, None, max_batch=8, session_factory=factory)
    params = SamplingParams(max_tokens=tokens, temperature=0.0, seed=7, ignore_eos=True, logprobs=True)
    prompt = [(3 * i) % (pack.arch.vocab_size - 1) + 1 for i in range(rows)]

    def digest(out: Any) -> str:
        h = hashlib.sha256()
        h.update(struct.pack(f"<{len(out.token_ids)}q", *out.token_ids))
        lps = [float(getattr(lp, "logprob", lp)) for lp in (out.logprobs or [])]
        h.update(struct.pack(f"<{len(lps)}d", *lps))
        return h.hexdigest()[:16]

    runs: list[dict[str, Any]] = []
    for i in range(args.repeat + 1):
        rs0 = list(store_mod.READ_STATS)
        cpu0 = time.process_time()
        t = time.perf_counter()
        out = await gen.agenerate(prompt, params)
        wall = time.perf_counter() - t
        prof = model.prefill_profile or {}
        recent = [p for p in prof.get("recent", [])]
        prof["recent"] = []
        tot: dict[str, float] = {}
        for p in recent:
            for k, v in p.items():
                tot[k] = tot.get(k, 0.0) + float(v)
        rs1 = list(store_mod.READ_STATS)
        row = {"wall_s": round(wall, 3), "cpu_s": round(time.process_time() - cpu0, 3), "digest": digest(out),
               "mask_read_s": round(rs1[0] - rs0[0], 3), "mask_read_mb": round((rs1[1] - rs0[1]) / 1e6, 1),
               "mask_read_calls": int(rs1[2] - rs0[2]),
               **{k: round(v, 1) for k, v in tot.items() if k.endswith("_ms") or k in ("blocks", "trips")}}
        if i:  # the first run warms the kernels' self-checks and the allocator
            runs.append(row)
        print(json.dumps(row), file=sys.stderr)

    def med(k: str) -> float:
        return round(statistics.median(float(r.get(k, 0.0)) for r in runs), 1)

    keys = ("prepare_ms", "step_ms", "finish_ms", "hop_ms", "block_wait_ms", "send_wait_ms", "pass_ms", "take_ms")
    res = {"preset": args.preset, "layers": args.layers, "rows": rows, "chunk": int(args.chunk),
           "flight": int(args.flight), "delay_ms": float(args.delay_ms), "cpus": os.cpu_count(),
           "median": {k: med(k) for k in keys}, "wall_s_median": round(statistics.median(r["wall_s"] for r in runs), 3),
           "cpu_s_median": round(statistics.median(r["cpu_s"] for r in runs), 3),
           "mask_read_s_median": round(statistics.median(r["mask_read_s"] for r in runs), 3),
           "digests": sorted({r["digest"] for r in runs}), "runs": runs,
           "env": {k: v for k, v in os.environ.items() if k.startswith("PGW_")}}
    store.close()
    shutil.rmtree(store_dir, ignore_errors=True)  # this run's masks (the pack stays for the next run)
    for f in counter_dir.parent.glob(counter_dir.name + "*"):
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            f.unlink(missing_ok=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="7b")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=256, help="prefill_chunk_rows (0: the prompt as one pass)")
    ap.add_argument("--flight", type=int, default=4, help="lane connections the stub reports")
    ap.add_argument("--segment-slots", type=int, default=128)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--workdir", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = asyncio.run(run(args))
    print(json.dumps({k: v for k, v in res.items() if k not in ("runs", "env")}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
