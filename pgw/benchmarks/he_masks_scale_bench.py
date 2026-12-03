"""Plain masks against provider-assisted (pks-v3) masks at real layer shapes, on this machine's CPU.

For ONE decoder layer of each ``--models`` preset (synthetic int8 weights of the real shapes; the masked LM head is
not in the layer), with the production classes chained as the factory chains them:

``plain``
    ``MaskGenerator`` computing ``W8 r`` locally into an encrypted ``MaskStore`` (p31 check field), with
    ``--threads`` torch threads and with one: wall slots/s and process CPU seconds per slot.
``hint``
    ``PKSHintStore.build`` for the layer: seconds, CPU seconds, bytes on disk (one-time, per model and seed).
``pks``
    ``MaskGenerator`` with ``PKSMaskBackend`` -> ``RemotePKS`` -> the service's own item code in this process
    (``InProcessPKSProvider``: ``PKSProvider.run_item`` on CPU kernels; everything the service does but HTTP and
    TLS). Nothing is stubbed: the reply is decrypted with the built hint and every row passes the factory's 40-bit
    private self-check, or the run fails. Measured: request and reply bytes, the provider's wall seconds and process
    CPU per call (first segment: the provider derives the public hint ``W8 A``; later segments: it is cached),
    and the client's CPU as process CPU minus the CPU spent inside provider calls.
``identity``
    The same segment seed through the plain generator and through the pks generator: every ``W8 r`` tensor, every
    stored check word and every ``r``-independent item must be equal bit for bit.

Whole-model figures multiply the layer by the preset's layer count (the head adds 1-2 % of the CPU from 7B up,
``benchmarks/pks_slot_breakdown.py``). The provider here is a CPU: its seconds say what the work is, not what a GPU
takes. Temporary files go under ``--tmp`` (use /dev/shm) and are deleted.

    PYTHONPATH=src:. python benchmarks/he_masks_scale_bench.py --models qwen2.5-0.5b qwen2.5-7b --tmp /dev/shm \
        --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


def _cpu() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


class _TimedProvider:
    """``post(body, rid, decode)`` around the in-process provider: bytes each way, wall and process CPU inside the
    provider's own code (the reply's decode, which is the client's, is outside the timed part)."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.calls: list[dict[str, float]] = []

    def __call__(self, body: bytes, rid: str, decode: Any) -> Any:
        box: dict[str, Any] = {}

        def grab(data: bytes) -> Any:
            box["data"] = data
            return None

        c0, w0 = _cpu(), time.perf_counter()
        self.inner(body, rid, grab)
        self.calls.append({"up": len(body), "down": len(box["data"]), "wall_s": time.perf_counter() - w0,
                           "cpu_s": _cpu() - c0})
        return decode(box["data"])

    def total(self, start: int = 0) -> dict[str, float]:
        out = {"up": 0.0, "down": 0.0, "wall_s": 0.0, "cpu_s": 0.0, "calls": float(len(self.calls) - start)}
        for c in self.calls[start:]:
            for k, v in c.items():
                out[k] += v
        return out


def _pack(preset: str) -> Any:
    from pgw.factory.bench import MODEL_PRESETS, _SyntheticPack

    class Pack(_SyntheticPack):
        def iter_linears(self) -> Any:
            for s in self.linear_specs():
                yield SimpleNamespace(id=s.id, w8=self._w[(s.out_features, s.in_features)])

    shape = MODEL_PRESETS[preset]
    p = Pack(shape, 1)
    p.fingerprint = "e" * 64
    return p, shape


def _segment(gen: Any, seed: bytes, slots: int) -> dict[str, Any]:
    """Every tensor of one generated segment, by linear (copies: the generator's buffers are reused)."""
    out: dict[str, Any] = {}
    for item in gen.generate(seed, slots, checks=gen.checks_for()):
        d = {"wr": item.wr.detach().cpu().numpy().astype(np.int64) & 0xFFFFFFFF}  # W8 r mod 2^32
        if item.uw is not None:
            d["uw"] = item.uw.detach().cpu().numpy().astype(np.int64)
        out[f"{item.id.key}@{item.slot_start}"] = d
    return out


def run_model(preset: str, a: argparse.Namespace, tmp: Path) -> dict[str, Any]:
    from pgw.core.ring import RingParams
    from pgw.factory import MaskGenerator
    from pgw.factory.generator import slot_bytes
    from pgw.hemask.pks_backend import InProcessPKSProvider, PKSHintStore, PKSMaskBackend, RemotePKS
    from pgw.maskstore import FileKeyProvider, MaskStore

    pack, shape = _pack(preset)
    ring = RingParams.from_name("K32A12C27")
    specs = pack.linear_specs()
    layers = shape.layers
    sum_m = sum(s.out_features for s in specs)
    sum_n = sum(s.in_features for s in specs)
    res: dict[str, Any] = {"preset": preset, "layers": layers, "layer_linears": len(specs), "layer_sum_out": sum_m,
                           "layer_sum_in": sum_n, "slot_mb_decoder_layers": slot_bytes(specs, ring) * layers / 1e6,
                           "host_cpus": os.cpu_count()}

    def store_at(name: str) -> Any:
        return MaskStore.open(tmp / name, FileKeyProvider(tmp / f"{name}.kek", create=True))

    # ---- plain ------------------------------------------------------------------------------------------
    res["plain"] = {}
    for threads in dict.fromkeys([a.threads, 1]):
        torch.set_num_threads(threads)
        gen = MaskGenerator(pack, ring, device="cpu", check_field="p31")
        st = store_at(f"plain{threads}")
        try:
            gen.generate_into_store(st, a.plain_slots)  # warm-up
            c0, w0 = _cpu(), time.perf_counter()
            for _ in range(a.segments):
                gen.generate_into_store(st, a.plain_slots)
            cpu, wall = _cpu() - c0, time.perf_counter() - w0
        finally:
            st.close()
            shutil.rmtree(tmp / f"plain{threads}", ignore_errors=True)
        n = a.segments * a.plain_slots
        res["plain"][f"threads_{threads}"] = {
            "backend": str(getattr(gen, "backend", "")), "segment_slots": a.plain_slots,
            "cpu_ms_per_slot": round(cpu / n * layers * 1e3, 2), "wall_ms_per_slot": round(wall / n * layers * 1e3, 2),
            "slots_per_s": round(n / wall / layers, 2)}
        print(f"[{preset}] plain threads={threads}: {res['plain'][f'threads_{threads}']}", flush=True)
    if a.plain_only:
        return res
    plain_gen = MaskGenerator(pack, ring, device="cpu", check_field="p31")

    # ---- the one-time hint ------------------------------------------------------------------------------
    torch.set_num_threads(a.threads)
    c0, w0 = _cpu(), time.perf_counter()
    hints = PKSHintStore.build(tmp / "hint", pack)
    cpu, wall, hb = _cpu() - c0, time.perf_counter() - w0, hints.nbytes
    res["hint"] = {"layer_wall_s": round(wall, 2), "layer_cpu_s": round(cpu, 2),
                   "layer_bytes": hb, "model_gb": round(hb * layers / 1e9, 3),
                   "model_cpu_s": round(cpu * layers, 1), "model_wall_s": round(wall * layers, 1), "threads": a.threads,
                   "note": "decoder layers only; the masked head's hint adds vocab x 1.5 KB"}
    print(f"[{preset}] hint: {res['hint']}", flush=True)

    # ---- pks-v3 through the service's item code ---------------------------------------------------------
    out_features = {s.id.key: s.out_features for s in specs}
    prov = _TimedProvider(InProcessPKSProvider(pack))
    remote = RemotePKS(prov, pack.fingerprint, out_features, hints.a_seed)
    be = PKSMaskBackend(pack, ring, hints, remote, groups_per_call=a.pks_slots // 256, threads=1)
    gen = MaskGenerator(pack, ring, device="cpu", remote=be, check_field="p31", self_check_rows=-1)
    st = store_at("pks")
    try:
        c0, w0 = _cpu(), time.perf_counter()
        gen.generate_into_store(st, a.pks_slots)  # the provider derives the public hint W8 A here
        first = prov.total()
        first.update(total_wall_s=time.perf_counter() - w0, total_cpu_s=_cpu() - c0)
        mark = len(prov.calls)
        c0, w0 = _cpu(), time.perf_counter()
        for _ in range(a.segments):
            gen.generate_into_store(st, a.pks_slots)
        cpu, wall = _cpu() - c0, time.perf_counter() - w0
        checked = int(gen.last_stats.self_checked_rows)
    finally:
        st.close()
    warm = prov.total(mark)
    n = a.segments * a.pks_slots
    res["pks"] = {
        "segment_slots": a.pks_slots, "groups_per_request": a.pks_slots // 256, "engine": be.engine,
        "requests_per_layer_segment": warm["calls"] / a.segments,
        "self_checked_rows_last_segment": checked, "private_check_vectors": gen._private_vectors(specs[0]),
        "up_mb_per_slot": round(warm["up"] / n * layers / 1e6, 3),
        "down_mb_per_slot": round(warm["down"] / n * layers / 1e6, 3),
        "client_cpu_ms_per_slot": round((cpu - warm["cpu_s"]) / n * layers * 1e3, 2),
        "provider_cpu_ms_per_slot_hint_cached": round(warm["cpu_s"] / n * layers * 1e3, 2),
        "provider_wall_ms_per_slot_hint_cached": round(warm["wall_s"] / n * layers * 1e3, 2),
        "provider_cpu_ms_per_slot_hint_recomputed": round(first["cpu_s"] / a.pks_slots * layers * 1e3, 2),
        "provider_wall_ms_per_slot_hint_recomputed": round(first["wall_s"] / a.pks_slots * layers * 1e3, 2),
        "provider_threads": a.threads, "provider_device": "cpu",
        "wall_ms_per_slot_serial": round(wall / n * layers * 1e3, 2)}
    print(f"[{preset}] pks: {res['pks']}", flush=True)

    # ---- identity: one seed, both generators ------------------------------------------------------------
    seed = bytes(range(32))
    slots = 256
    p, q = _segment(plain_gen, seed, slots), _segment(gen, seed, slots)
    same = sorted(p) == sorted(q)
    compared = 0
    for k in p:
        for name, v in p[k].items():
            w = q.get(k, {}).get(name)
            ok = w is not None and v.shape == w.shape and bool(np.array_equal(v, w))
            same = same and ok
            compared += int(v.size)
    res["identity"] = {"slots": slots, "linears": len(p), "values_compared": compared, "bit_identical": bool(same)}
    print(f"[{preset}] identity: {res['identity']}", flush=True)
    hints.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["qwen2.5-0.5b"])
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--plain-slots", type=int, default=128, help="plain segment (the client library's default)")
    ap.add_argument("--pks-slots", type=int, default=1024, help="pks-v3 segment (whole 256-slot groups)")
    ap.add_argument("--segments", type=int, default=2)
    ap.add_argument("--plain-only", action="store_true",
                    help="only the plain part (run several at once to see how plain workers add up)")
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.pks_slots % 256:
        raise SystemExit("--pks-slots must be a multiple of 256")
    os.environ.setdefault("PGW_PKS_THREADS", "1")
    out: dict[str, Any] = {"torch": torch.__version__, "args": vars(a), "models": {}}
    for preset in a.models:
        with tempfile.TemporaryDirectory(dir=a.tmp, prefix="he-masks-") as td:
            out["models"][preset] = run_model(preset, a, Path(td))
        if a.json:
            Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, default=str))


if __name__ == "__main__":
    main()
