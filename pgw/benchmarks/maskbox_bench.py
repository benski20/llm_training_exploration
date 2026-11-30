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
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="qwen2.5-0.5b")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--laptops", default="1,4,16")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--slots", type=int, default=256, help="Slots per segment")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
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
