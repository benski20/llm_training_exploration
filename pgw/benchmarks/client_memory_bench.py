"""Client memory per process: the in-process gateway and the background mask factory, during setup and decode.

Starts a real ``pgw service`` on loopback (the test provider of ``tests/sdk``) serving a model *variant* (the base
pack plus closed-form tables: the "fast" variant's fused hybrid schedule, as on the live 7B), then one client
(``from pgw import OpenAI``) with its background mask factory, and samples every 0.2 s, for the client process and
each of its descendants (the provider excluded): ``VmRSS``, ``RssAnon`` (private memory: copies), ``RssFile``
(file-backed pages: memory maps shared through the page cache) and ``Pss`` (``smaps_rollup``: shared pages split
between the processes mapping them). Phases: ``setup`` (until the first answer), ``decode`` (``--requests`` greedy
answers after it). JSON on stdout (and ``--out``).

    PYTHONPATH=src:. python benchmarks/client_memory_bench.py --model 0.5b --work /tmp/mem --out mem.json

``--model tiny`` (default) uses the random test checkpoint; ``0.5b`` packs Qwen2.5-0.5B-Instruct from the local
Hugging Face cache (or ``--pack`` an existing pack directory of it). ``--variant-layers`` converted layers (stale
attention, refit down: the shape of the shipped fast variant).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

PROMPT = [{"role": "user", "content": "Name three colours."}]
GREEDY = {"temperature": 0, "max_tokens": 16, "extra_body": {"ignore_eos": True}}


def _kb(status: str, key: str) -> int:
    for ln in status.splitlines():
        if ln.startswith(key + ":"):
            return int(ln.split()[1])
    return 0


def proc_mem(pid: int) -> dict[str, Any] | None:
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        pss = 0
        with contextlib.suppress(OSError):
            pss = _kb(Path(f"/proc/{pid}/smaps_rollup").read_text(), "Pss")
    except OSError:
        return None
    return {"rss": _kb(st, "VmRSS"), "hwm": _kb(st, "VmHWM"), "anon": _kb(st, "RssAnon"),
            "file": _kb(st, "RssFile"), "pss": pss, "cmd": cmd[:160]}


def descendants(pid: int) -> list[int]:
    out: list[int] = []
    todo = [pid]
    while todo:
        p = todo.pop()
        try:
            for t in Path(f"/proc/{p}/task").iterdir():
                with contextlib.suppress(OSError):
                    for k in (t / "children").read_text().split():
                        out.append(int(k))
                        todo.append(int(k))
        except OSError:
            continue
    return out


def role(cmd: str, pid: int, me: int) -> str:
    if pid == me:
        return "gateway(client process)"
    if "provider_main" in cmd or "pgw.service" in cmd:
        return "provider"
    if "_factory_child" in cmd:
        return "factory"
    if "multiprocessing" in cmd or "spawn_main" in cmd:
        return "factory-worker"
    return "other:" + cmd[:60]


class Sampler(threading.Thread):
    def __init__(self, every: float = 0.2):
        super().__init__(daemon=True)
        self.every = every
        self.me = os.getpid()
        self.phase = "setup"
        self.stats: dict[str, dict[str, dict[str, Any]]] = {}  # phase -> pid key -> stats
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            self.sample()
            time.sleep(self.every)

    def sample(self) -> None:
        for pid in [self.me, *descendants(self.me)]:
            m = proc_mem(pid)
            if m is None:
                continue
            r = role(m["cmd"], pid, self.me)
            if r == "provider" or r.startswith("other:"):
                continue
            key = f"{r}#{pid}"
            ph = self.stats.setdefault(self.phase, {})
            s = ph.setdefault(key, {"role": r, "pid": pid, "peak_rss_mb": 0.0, "peak_anon_mb": 0.0,
                                    "peak_file_mb": 0.0, "peak_pss_mb": 0.0, "hwm_mb": 0.0, "last": {}})
            s["peak_rss_mb"] = max(s["peak_rss_mb"], m["rss"] / 1024)
            s["peak_anon_mb"] = max(s["peak_anon_mb"], m["anon"] / 1024)
            s["peak_file_mb"] = max(s["peak_file_mb"], m["file"] / 1024)
            s["peak_pss_mb"] = max(s["peak_pss_mb"], m["pss"] / 1024)
            s["hwm_mb"] = max(s["hwm_mb"], m["hwm"] / 1024)
            s["last"] = {k: round(m[k] / 1024, 1) for k in ("rss", "anon", "file", "pss")}

    def report(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ph, procs in self.stats.items():
            out[ph] = {k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                       for k, v in procs.items()}
        return out


def make_variant(pack_dir: Path, out: Path, name: str, base: str, layers: int) -> Any:
    import torch

    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack import ModelPack
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import write_variant

    p = ModelPack.open(pack_dir, verify="fingerprint")
    try:
        L = int(p.arch.num_layers)
        conv = list(range(max(1, L - layers), L)) if layers else []
        g = torch.Generator().manual_seed(3)
        tabs = {}
        for i in conv:
            wd, _ = _float_linear(p, i, LinearKind.DOWN)
            noise = 0.05 * torch.randn(wd.shape, generator=g, dtype=torch.float64) * wd.abs().mean()
            tabs[i] = LayerSurrogate(None, None, (wd + noise).float(), stale=True)
        s = ParallelSurrogate(L, conv, tabs, form="TD", base_fingerprint=str(p.fingerprint))
        return write_variant(out, s, name=name, base_model=base)
    finally:
        p.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tiny", "0.5b"], default="tiny")
    ap.add_argument("--pack", type=Path, default=None, help="an existing pack directory (named as the model)")
    ap.add_argument("--variant-layers", type=int, default=4)
    ap.add_argument("--scheme", default="plain")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--requests", type=int, default=3)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--extra", default="{}", help="JSON of extra client options")
    ap.add_argument("--provider-env", default="{}", help="JSON of extra provider environment (e.g. a smaller backend)")
    args = ap.parse_args()
    os.environ.setdefault("PGW_FACTORY_MIN_FREE_BYTES", str(300 << 20))  # small sandbox disks

    from tests.sdk.conftest import MODEL, make_pki, start_provider, stop_provider
    from tests.sdk.test_fused_schedule import FUSED_ENV

    work = args.work or Path(tempfile.mkdtemp(prefix="pgw-mem-"))
    work.mkdir(parents=True, exist_ok=True)
    (work / "pki").mkdir(exist_ok=True)
    pki = make_pki(work / "pki")
    pack = args.pack or work / "pack"
    if not pack.exists():
        from pgw.modelpack import pack_checkpoint

        if args.model == "tiny":
            from tests.conftest import _save_tiny

            src: Any = _save_tiny(work / "hf", "qwen2", 0)
        else:
            from huggingface_hub import snapshot_download

            src = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt"])
        pack_checkpoint(src, pack, name=MODEL)
    variant = MODEL + "-fast"
    vdir = work / "variant"
    if not (vdir / "variant.json").exists():
        shutil.rmtree(vdir, ignore_errors=True)
        make_variant(pack, vdir, variant, MODEL, args.variant_layers)
    from pgw.modelpack.variant import read_variant_manifest
    from pgw.sdk import options as sdk_options
    from pgw.sdk import provisioning

    v = read_variant_manifest(vdir)
    sdk_options.MODEL_VARIANTS[variant] = MODEL
    sdk_options.SUPPORTED_MODELS = (*sdk_options.SUPPORTED_MODELS, variant)
    provisioning.PINNED_MODELS[variant] = provisioning.ModelPin("test/variant", "0" * 40, v.fingerprint,
                                                                variant_of=MODEL, label="fast")
    env = {**FUSED_ENV, "PGW_SERVICE_VARIANTS": str(vdir), **json.loads(args.provider_env)}
    shutil.rmtree(work / "prov", ignore_errors=True)
    (work / "prov").mkdir()
    prov = start_provider(work / "prov", pack, pki, extra_env=env, ready_timeout_s=900)
    shutil.rmtree(work / "c", ignore_errors=True)
    sampler = Sampler()
    res: dict[str, Any] = {"model": args.model, "variant_layers": args.variant_layers, "scheme": args.scheme,
                           "workers": args.workers}
    try:
        from pgw import OpenAI
        from pgw.sdk import LocalPackProvisioner

        opts: dict[str, Any] = {"cache_dir": work / "c" / "cache", "state_dir": work / "c" / "state",
                                "mask_scheme": args.scheme, "mask_workers": args.workers, "mask_target_slots": 32,
                                "mask_low_water_slots": 16, "mask_segment_slots": 16, "timeout": 900,
                                "ready_timeout_s": 1800}
        opts.update(json.loads(args.extra))
        sampler.start()
        t0 = time.monotonic()
        c = OpenAI(api_key=prov.new_key("mem"), provisioner=LocalPackProvisioner({MODEL: pack},
                                                                                 variants={variant: vdir}), **opts)
        try:
            first = c.chat.completions.create(model=variant, messages=PROMPT, **GREEDY).choices[0].message.content
            res["setup_s"] = round(time.monotonic() - t0, 1)
            sampler.sample()
            sampler.phase = "decode"
            texts = []
            t1 = time.monotonic()
            for _ in range(args.requests):
                texts.append(c.chat.completions.create(model=variant, messages=PROMPT, **GREEDY)
                             .choices[0].message.content)
            res["decode_s"] = round(time.monotonic() - t1, 1)
            sampler.sample()
            res["answer"] = first
            res["all_equal"] = all(t == first for t in texts)
        finally:
            c.close()
    finally:
        sampler.stop.set()
        stop_provider(prov)
    res["memory"] = sampler.report()
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.out:
        args.out.write_text(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
