"""Customer mask box: one production pipeline for many laptops, and the bytes a laptop pulls per mask slot.

1. **Pipeline rate vs paired laptops.** A real :class:`pgw.maskbox.server.MaskBox` (plain source on ``--device``)
   whose lane generator is the factory's own :class:`pgw.factory.generator.MaskGenerator` over synthetic layers of
   a public shape (``--preset``, ``--layers``; extrapolated to the full model by layer count). ``1, 4, 16, ...``
   laptops are registered (real HPKE recipient keys, one sealed + signed outbox each) and the box's production
   loop runs for ``--seconds``: slots/s for the whole box, and how evenly the laptops were served.
2. **Bytes per slot laptop <-> box.** The sealed segment files of a standard (K32, p31) and a fused (K56, p61)
   segment of the same shapes, per slot and extrapolated by layer count (the LM head, served masked or folded, is
   added from its shape: ``vocab x bytes per element``).

    python benchmarks/maskbox_bench.py --preset qwen2.5-0.5b --layers 2 --laptops 1,4,16 --seconds 20 --json out.json

3. **Encrypted source vs worker processes** (``--source encrypted``): the default box (pks-v3 with a provider's
   maskgen on ciphertexts) against the CPU test provider (``tests/sdk/conftest.py``, fused entry on), for a real
   model pack (``--hf``, packed once under ``--work``). A first start on an empty state (provisioning, fused tables,
   pks-v3 hint, lane and worker builds: seconds to the lane being ready and to the first segment), then for each
   ``--workers`` value a warm box whose outboxes are drained as laptops would (slots/s over ``--seconds`` once every
   worker has made a segment), with the CPU seconds of the box's workers and of the provider per slot. The provider
   runs on the same CPUs here, so the slots/s are a floor; the box's CPU per slot is the figure that scales.

    PYTHONPATH=src:. python benchmarks/maskbox_bench.py --source encrypted --hf Qwen/Qwen2.5-0.5B-Instruct \
        --workers 1,2,4 --seconds 120 --work /tmp/mbb --json out.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

VOCAB = {"qwen2.5-0.5b": 151936, "qwen2.5-7b": 152064, "qwen2.5-32b": 152064, "qwen2.5-72b": 152064}


def _recipient() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    return X25519PrivateKey.generate().public_key().public_bytes(serialization.Encoding.Raw,
                                                                 serialization.PublicFormat.Raw)


def pipeline(preset: str, layers: int, laptops: int, seconds: float, slots: int, device: str,
             root: Path) -> dict[str, Any]:
    from pgw.factory.bench import MODEL_PRESETS, _SyntheticPack
    from pgw.factory.generator import MaskGenerator
    from pgw.maskbox.common import LaneSpec
    from pgw.maskbox.server import BoxConfig, MaskBox

    shape = MODEL_PRESETS[preset]
    gen = MaskGenerator(_SyntheticPack(shape, layers), "K32A12C27", device=device, check_field="p31")
    box = MaskBox(BoxConfig(state_dir=root, source="plain", device=device, allow_cpu=True, host="127.0.0.1", port=0,
                            stock_slots=10**9, segment_slots=slots))
    spec = LaneSpec("0" * 64, "0" * 64, "K32A12C27", "p31", model=preset)
    ids = []
    for i in range(laptops):
        lid, _tok = box.registry.pair(box.registry.create_code().secret, store_id=f"{i:032x}",
                                      recipient_public=_recipient(), lanes=[spec])
        ids.append(lid)
    ln = box.lane(spec)
    ln.gen, ln.status, ln.error, ln.retry_at = gen, "ready", None, float("inf")
    box.produce_once()  # warm-up (the generator's first segment, every outbox created)
    made0 = dict(box._made)
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds:
        if box.produce_once():
            n += 1
    dt = time.perf_counter() - t0
    per = [box._made.get((lid, spec.key), 0) - made0.get((lid, spec.key), 0) for lid in ids]
    total = sum(per)
    return {"laptops": laptops, "segments": n, "slots": total, "seconds": dt, "slots_per_s_measured": total / dt,
            "slots_per_s_full_model": total / dt * layers / shape.layers, "per_laptop_slots_min": min(per),
            "per_laptop_slots_max": max(per)}


def bytes_per_slot(preset: str, layers: int, slots: int, root: Path) -> dict[str, Any]:
    from pgw.factory.bench import MODEL_PRESETS, _SyntheticPack
    from pgw.factory.fused2_gen import Fused2MaskGenerator, _shape_weights
    from pgw.factory.generator import MaskGenerator
    from pgw.factory.sinks import ExportSink
    from pgw.maskstore.partner import PartnerSigningKey

    shape = MODEL_PRESETS[preset]
    signer = PartnerSigningKey.generate(root / "sign.key")
    fw = _shape_weights(preset, layers)
    fw.all_linears = fw.linears  # the synthetic set names its list linears()
    out: dict[str, Any] = {}
    for name, gen, bpe in (
            ("standard_k32", MaskGenerator(_SyntheticPack(shape, layers), "K32A12C27", device="cpu",
                                           check_field="p31"), 4),
            ("fused_k56", Fused2MaskGenerator(fw, "K56A12C53", device="cpu",
                                              lane_fingerprint="00" * 32), 7)):
        sink = ExportSink(root / name, _recipient(), signing_key=signer, destination_store_id="ab" * 16)
        gen.generate_into_store(sink, slots)
        (seg,) = sink.segments()
        size = seg.size + seg.path.with_name(seg.path.name + ".sig").stat().st_size
        per_layer = size / slots / layers
        head = VOCAB[preset] * bpe
        out[name] = {"segment_bytes": size, "slots": slots, "bytes_per_slot_layers_measured": size / slots,
                     "decoder_bytes_per_slot_full_model": per_layer * shape.layers,
                     "head_bytes_per_slot": head,
                     "bytes_per_slot_full_model_with_head": per_layer * shape.layers + head}
    return out


def _cpu_s(pid: int | None) -> float:
    """User + system CPU seconds of a live process (0 when it is gone)."""
    if not pid:
        return 0.0
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return 0.0


def _rss_mb(pid: int) -> float:
    """Private resident memory of a live process in MB (not the shared mapped pack, tables and hint), 0 when gone."""
    try:
        kb = 0
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith(("Private_Clean:", "Private_Dirty:")):
                kb += int(line.split()[1])
        return kb / 1024
    except (OSError, ValueError):
        pass
    return 0.0


def _drain(box: Any) -> int:
    """Remove every outbox segment (what a laptop's pull does after its import); returns the slots removed."""
    from pgw.factory.sinks import read_segment_header
    from pgw.maskstore.admin import _retire_source

    n = 0
    for p in box.state.glob("laptops/*/export/outbox/*.pgwm"):
        with contextlib.suppress(Exception):
            n += int(read_segment_header(p)["slots"])
        with box._mu:
            _retire_source(p)
    box.wake.set()
    return n


def _fused_lane(pack_dir: Path, model: str) -> Any:
    """The fused2 lane a laptop of ``pack_dir`` registers (tables derived like the factory's: head folded, 8 bits)."""
    from pgw.engine.fused2 import migration_multipliers
    from pgw.maskbox.common import LaneSpec
    from pgw.modelpack import ModelPack
    from pgw.modelpack.fused2_weights import derive_fused2_weights
    from pgw.service.fused2_lane import fused2_fingerprint

    pk = ModelPack.open(pack_dir, verify="fingerprint")
    try:
        w = derive_fused2_weights(pk, multipliers=migration_multipliers(pk, 8, head=True), sigma=False, head=True)
        fp = fused2_fingerprint(w, "K56A12C53")
        base = str(pk.fingerprint)
    finally:
        pk.close()
    del w
    return LaneSpec(fp, base, "K56A12C53", "p61", schedule="fused2", model=model)


def _standard_lane(pack_dir: Path, model: str) -> Any:
    """The standard-schedule pks-v3 lane (K32, p31 check words, head not masked)."""
    from pgw.maskbox.common import LaneSpec
    from pgw.modelpack import ModelPack

    with ModelPack.open(pack_dir, verify="fingerprint") as pk:
        fp = str(pk.fingerprint)
    return LaneSpec(fp, fp, "K32A12C27", "p31", model=model)


def encrypted(a: argparse.Namespace) -> dict[str, Any]:
    """Section 3 of the module doc."""
    import gc

    from tests.sdk.conftest import make_pki, start_provider, stop_provider
    from tests.sdk.test_fused_schedule import FUSED_ENV

    from pgw.maskbox.server import BoxConfig, MaskBox
    from pgw.modelpack import pack_checkpoint
    from pgw.sdk import LocalPackProvisioner

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    model = a.model
    pack = work / "pack"
    if not pack.is_dir():
        from huggingface_hub import snapshot_download

        src = snapshot_download(a.hf, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        pack_checkpoint(src, pack, name=model)
    spec = _fused_lane(pack, model) if a.schedule == "fused" else _standard_lane(pack, model)
    gc.collect()
    shutil.rmtree(work / "provider", ignore_errors=True)
    (work / "provider" / "pki").mkdir(parents=True)
    # the CPU test provider's memory is the limit on a small box (its fused head's per-item W8 A at 0.5B needs more
    # than this 15 GB machine has): no masked-head entry, one CPU worker
    env = {**(FUSED_ENV if a.schedule == "fused" else {}), "PGW_SERVICE_MASKED_HEAD": "off",
           "PGW_SERVICE_CPU_WORKERS": "1"}
    prov = start_provider(work / "provider", pack, make_pki(work / "provider" / "pki"), extra_env=env,
                          ready_timeout_s=1800)
    out: dict[str, Any] = {"model": model, "schedule": a.schedule, "hint": a.hint, "cpus": os.cpu_count(),
                           "provider": "CPU test provider on the same machine", "runs": []}
    key = prov.new_key("maskbox")
    state = work / "box"
    shutil.rmtree(state, ignore_errors=True)
    try:
        for i, nw in enumerate(int(x) for x in a.workers.split(",") if x != ""):
            if a.legacy and i == 0:  # the pre-worker box: segments in the box process, no ramp, the provider's H
                import pgw.maskbox.server as srv

                srv._RAMP_SLOTS = 10**9
            box = MaskBox(BoxConfig(state_dir=state, host="127.0.0.1", port=0, source="encrypted", api_key=key,
                                    provisioner=LocalPackProvisioner({model: pack}), workers=nw,
                                    threads=a.threads, hint="provider" if a.legacy and i == 0 else a.hint,
                                    stock_slots=a.stock_slots, segment_slots=a.slots, poll_s=0.2))
            t0 = time.perf_counter()
            box.start()
            lids = []
            if i == 0:
                for j in range(int(str(a.laptops).split(",")[0])):
                    lid, _tok = box.registry.pair(box.registry.create_code().secret, store_id=f"{j:032x}",
                                                  recipient_public=_recipient(), lanes=[spec])
                    lids.append(lid)
                box.wake.set()
            run: dict[str, Any] = {"workers": box.workers, "threads": box.threads, "first_start": i == 0,
                                   "legacy": bool(a.legacy and i == 0)}
            while not box.lanes or next(iter(box.lanes.values())).status != "ready":
                ln = next(iter(box.lanes.values()), None)
                assert ln is None or ln.status != "failed", ln.error
                time.sleep(0.5)
            run["lane_ready_s"] = round(time.perf_counter() - t0, 1)
            run["lane_build_s"] = round(next(iter(box.lanes.values())).built_s, 1)
            while box.slots_made == 0:
                time.sleep(0.2)
                ln = next(iter(box.lanes.values()))
                assert ln.error is None or "failed" not in ln.error, ln.error
            run["first_segment_s"] = round(time.perf_counter() - t0, 1)
            # warm: as many segments done as there are workers (each one's generator is built), then measure
            ln = next(iter(box.lanes.values()))
            t_warm = time.perf_counter()
            while ln.segments < max(1, box.workers) + 1 and time.perf_counter() - t_warm < 1800:
                _drain(box)
                time.sleep(0.5)
            run["warm_s"] = round(time.perf_counter() - t0, 1)
            pids = [p["pid"] for p in (box.pool.status()["processes"] if box.pool else [])] or [os.getpid()]
            c0 = sum(_cpu_s(p) for p in pids)
            p0 = _cpu_s(prov.proc.pid)
            s0, w0 = box.slots_made, time.perf_counter()
            while time.perf_counter() - w0 < a.seconds:
                _drain(box)
                time.sleep(0.5)
            dt = time.perf_counter() - w0
            made = box.slots_made - s0
            run.update({"seconds": round(dt, 1), "slots": made, "slots_per_s": round(made / dt, 3),
                        "box_cpu_s_per_slot": round((sum(_cpu_s(p) for p in pids) - c0) / max(made, 1), 3),
                        "provider_cpu_s_per_slot": round((_cpu_s(prov.proc.pid) - p0) / max(made, 1), 3),
                        "segments": next(iter(box.lanes.values())).segments,
                        "private_mb_per_worker": [round(_rss_mb(p)) for p in pids],
                        "worker_build_s": next(iter(box.lanes.values())).public().get("worker_build_s")})
            box.stop()
            _drain(box)
            print(json.dumps(run), flush=True)
            out["runs"].append(run)
    finally:
        stop_provider(prov)
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default="plain", choices=["plain", "encrypted"])
    ap.add_argument("--hf", default="Qwen/Qwen2.5-0.5B-Instruct", help="encrypted: the checkpoint to pack")
    ap.add_argument("--model", default="qwen2.5-0.5b-instruct", help="encrypted: the model name served")
    ap.add_argument("--schedule", default="fused", choices=["fused", "standard"])
    ap.add_argument("--workers", default="1,2,4", help="encrypted: worker processes per run (comma list)")
    ap.add_argument("--threads", type=int, default=1, help="encrypted: CPU threads per worker")
    ap.add_argument("--hint", default="auto", choices=["auto", "local", "provider"])
    ap.add_argument("--legacy", action="store_true",
                    help="encrypted: the first run as the box was before workers (in-process, provider H, no ramp)")
    ap.add_argument("--stock-slots", type=int, default=256)
    ap.add_argument("--work", default=None, help="encrypted: work directory (pack, provider, box state)")
    ap.add_argument("--preset", default="qwen2.5-0.5b")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--laptops", default="1,4,16")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--slots", type=int, default=256, help="Slots per segment")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if a.source == "encrypted":
        if a.work is None:
            ap.error("--source encrypted needs --work")
        rep = encrypted(a)
        print(json.dumps(rep, indent=1))
        if a.json:
            Path(a.json).write_text(json.dumps(rep, indent=1))
        return rep
    import torch

    rep: dict[str, Any] = {"preset": a.preset, "layers": a.layers, "device": a.device,
                           "torch_threads": torch.get_num_threads(), "cpus": os.cpu_count(), "pipeline": []}
    with tempfile.TemporaryDirectory(prefix="mbb-") as d:
        for n in [int(x) for x in a.laptops.split(",") if x]:
            sub = Path(d) / f"box{n}"
            rep["pipeline"].append(pipeline(a.preset, a.layers, n, a.seconds, a.slots, a.device, sub))
            print(json.dumps(rep["pipeline"][-1]), flush=True)
            shutil.rmtree(sub, ignore_errors=True)  # the outboxes fill the disk quickly
        rep["bytes_per_slot"] = bytes_per_slot(a.preset, a.layers, a.slots, Path(d) / "bytes")
    print(json.dumps(rep, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    main()
