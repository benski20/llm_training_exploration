"""Client time per decode token of the production path: a model variant on the fused (hybrid) schedule.

The SDK default 7B is a variant (``qwen2.5-7b-instruct-fast``: 7 of 28 layers converted, folded head, layer 0's
qkv local, the native fused2 driver). This runs the same shape of path on a local 0.5B pack: a variant of it with
``--convert`` layers converted (random but plausible refit-down tables, as ``tests/sdk/test_model_variant.py``;
answers are not meaningful, the path is), a real ``pgw service`` provider on loopback (TLS lane) and one
``pgw.OpenAI`` client in this process. Per decode token it reports:

* wall time per token, trips per token, and the native driver's own split per trip (local work: quantize, mask,
  pack, unpack, unmask, checks, float ops; remote: lane round trip incl. the provider's compute),
* the time per token spent OUTSIDE the native driver (Python: generator, sampling, mask take, detokenize, ...),
  split by instrumented engine functions (``--parts``),
* optionally a cProfile of the decode runs (``--cprofile out.prof``).

    PYTHONPATH=src:. python benchmarks/sdk_variant_profile.py --pack <0.5B pack dir> --tokens 48 --runs 3

The provider computes on the same box: provider compute shares the 4 vCPUs. Output: JSON on stdout.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import itertools
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
MODEL = "qwen2.5-0.5b-instruct"
VARIANT = MODEL + "-fast"
PROMPT = [{"role": "user", "content": "Write one sentence about the sea."}]
FUSED_ENV = {"PGW_SERVICE_FUSED2_FROM_PACK": "8", "PGW_SERVICE_FUSED2_HEAD": "on", "PGW_SERVICE_FUSED2_MASKGEN": "1"}

PARTS: dict[str, float] = {}


def make_variant(pack: Path, out: Path, convert: int) -> Any:
    import torch

    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack import ModelPack
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import write_variant

    p = ModelPack.open(pack, verify="fingerprint")
    try:
        L = int(p.arch.num_layers)
        # spread like the 7B variant (7 of 28): every 4th layer from 2
        conv = list(range(2, L, max(1, (L - 2) // convert)))[:convert]
        g = torch.Generator().manual_seed(3)
        layers = {}
        for i in conv:
            wd, _ = _float_linear(p, i, LinearKind.DOWN)
            noise = 0.05 * torch.randn(wd.shape, generator=g, dtype=torch.float64) * wd.abs().mean()
            layers[i] = LayerSurrogate(None, None, (wd + noise).float(), stale=True)
        s = ParallelSurrogate(L, conv, layers, form="TD", base_fingerprint=str(p.fingerprint))
        return write_variant(out, s, name=VARIANT, base_model=MODEL)
    finally:
        p.close()


def register(v: Any) -> None:
    from pgw.sdk import options as sdk_options
    from pgw.sdk import provisioning

    sdk_options.MODEL_VARIANTS[VARIANT] = MODEL
    sdk_options.SUPPORTED_MODELS = (*sdk_options.SUPPORTED_MODELS, VARIANT)
    provisioning.PINNED_MODELS[VARIANT] = provisioning.ModelPin("test/variant", "0" * 40, v.fingerprint,
                                                                variant_of=MODEL, label="profile variant")


def instrument() -> None:
    from pgw.engine import fused2, fused2_native, generate, sampling

    def wrap(cls: Any, name: str, label: str) -> None:
        f = getattr(cls, name)

        def w(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                PARTS[label] = PARTS.get(label, 0.0) + time.perf_counter() - t0
                PARTS[label + "_n"] = PARTS.get(label + "_n", 0.0) + 1

        setattr(cls, name, w)

    nd = fused2_native.Fused2NativeDecode
    wrap(nd, "run", "native.run")
    wrap(nd, "_masks", "native.masks")
    wrap(nd, "_book", "native.book")
    wrap(fused2.Fused2FoldedHead, "logits_from", "head.logits_from")
    from pgw.engine.model import TransformerModel

    wrap(TransformerModel, "forward_batch", "model.forward_batch")
    if hasattr(sampling, "Sampler"):
        wrap(sampling.Sampler, "sample", "sampler.sample")
    _ = generate


def _chat(c: Any, tokens: int) -> tuple[list[float], list[Any]]:
    times, lp = [], []
    t0 = time.perf_counter()
    for ch in c.chat.completions.create(model=VARIANT, messages=PROMPT, stream=True, temperature=0, max_tokens=tokens,
                                        logprobs=True, extra_body={"ignore_eos": True}):
        if ch.choices and ch.choices[0].logprobs:
            times.append(time.perf_counter())
            lp += [(x.token, x.logprob) for x in ch.choices[0].logprobs.content]
    return [t0, *times], lp


def run(args: argparse.Namespace, key: str, pack: Path, vdir: Path, root: Path) -> dict[str, Any]:
    from pgw import OpenAI
    from pgw.sdk import LocalPackProvisioner

    instrument()
    c = OpenAI(api_key=key, cache_dir=root / "c", state_dir=root / "s", mask_scheme="plain", mask_workers=1,
               mask_target_slots=args.slots or (args.tokens + 40) * (args.runs + 2), mask_segment_slots=64,
               provisioner=LocalPackProvisioner({MODEL: pack}, variants={VARIANT: vdir}), timeout=600,
               ready_timeout_s=900)
    c.warmup(VARIANT)
    c.chat.completions.create(model=VARIANT, messages=PROMPT, max_tokens=1, temperature=0)
    eng = c._engine
    rt = eng.models[VARIANT].runtime
    nd = rt.backend.native_decode
    res: list[dict[str, Any]] = []
    ref = None
    prof = cProfile.Profile() if args.cprofile else None
    for i in range(args.runs + 1):
        PARTS.clear()
        tot0 = list(nd.totals)
        cpu0 = time.process_time()
        if prof is not None and i > 0:
            prof.enable()
        times, lp = _chat(c, args.tokens)
        if prof is not None and i > 0:
            prof.disable()
        cpu1 = time.process_time()
        tot1 = list(nd.totals)
        ref = lp if ref is None else ref
        assert lp == ref, "the same request gave different tokens"
        if i == 0:
            continue
        n = len(times) - 2
        gaps = [t2 - t1 for t1, t2 in itertools.pairwise(times[1:])]
        d = [b - a for a, b in zip(tot0, tot1, strict=True)]
        passes, trips = d[1], d[2]
        wall_dec = times[-1] - times[1]
        res.append({
            "decode_ms_per_token": 1e3 * statistics.median(gaps),
            "decode_mean_ms_per_token": 1e3 * wall_dec / n,
            "trips_per_token": trips / (n + 1),
            "native_local_us_per_trip": d[3] / 1e3 / max(1, trips),
            "native_remote_us_per_trip": d[4] / 1e3 / max(1, trips),
            "provider_compute_us_per_trip": d[5] / max(1, trips),
            "native_run_ms_per_token": 1e3 * PARTS.get("native.run", 0.0) / (n + 1),
            "client_cpu_ms_per_token": 1e3 * (cpu1 - cpu0) / (n + 1),
            "parts_ms_per_token": {k: (1e3 * v if not k.endswith("_n") else v) / (n + 1) for k, v in PARTS.items()},
            "passes": passes,
        })
    if prof is not None:
        prof.dump_stats(args.cprofile)
    summary = {k: statistics.median(r[k] for r in res) for k in res[0] if k != "parts_ms_per_token"}
    summary["parts_ms_per_token"] = res[-1]["parts_ms_per_token"]
    summary["outside_native_ms_per_token"] = summary["decode_mean_ms_per_token"] - summary["native_run_ms_per_token"]
    rtt = rt._measure_rtt(trips=31) if hasattr(rt, "_measure_rtt") else None
    summary["lane_floor_ms"] = None if rtt is None else 1e3 * rtt
    st = c.status()["models"][VARIANT]
    out = {"summary": summary, "runs": res, "fused2": st.get("fused2"),
           "logprobs_sha": hashlib.sha256(json.dumps(ref).encode()).hexdigest()[:16]}
    c.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, help="a 0.5B pack directory (pgw pack of Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--convert", type=int, default=6, help="layers converted in the variant")
    ap.add_argument("--cprofile", default=None)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--slots", type=int, default=0, help="mask_target_slots (default: enough for every run)")
    args = ap.parse_args()
    from tests.sdk.conftest import make_pki, start_provider, stop_provider

    with tempfile.TemporaryDirectory(prefix="pgw-var-prof-", dir=args.workdir) as d:
        root = Path(d)
        for sub in ("pki", "provider", "client"):
            (root / sub).mkdir()
        pack = Path(args.pack)
        v = make_variant(pack, root / "variant", args.convert)
        register(v)
        env = {**FUSED_ENV, "PGW_SERVICE_VARIANTS": str(root / "variant")}
        prov = start_provider(root / "provider", pack, make_pki(root / "pki"), extra_env=env)
        try:
            out = run(args, prov.new_key(), pack, root / "variant", root / "client")
        finally:
            stop_provider(prov)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
