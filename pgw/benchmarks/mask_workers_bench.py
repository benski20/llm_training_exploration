#!/usr/bin/env python3
"""Plain masks from W factory processes of T threads each: slots/s, memory per process, and what a decode beside
them loses.

The factory is the client library's own child process (``python -m pgw.sdk._factory_child`` with the environment
:func:`pgw.sdk.factory.factory_env` gives it: one scheduler for ``W = 1``, a fleet of W workers otherwise, niceness
19, the request-aware yield directory), filling a fresh encrypted mask store until ``--slots`` are committed.

The pack is ``--pack`` (a real model pack) or a synthetic checkpoint of a preset's real layer shapes with
``--layers`` decoder layers and a 512-token vocabulary (``--preset``): the work per layer is the model's, the
whole-model figure is the measured one times ``layers / model layers`` (``model_slots_per_s``; the masked head is
not in it).

Per layout ``WxT`` (``auto``: :func:`pgw.sdk.sizing.plain_layout` for this machine):

``steady_slots_per_s``  slots committed after every worker's first segment / the time from then to the last commit
``fill_s``              seconds from the child's start to ``--slots`` in the store (start-up and ramp included)
``cpu_s_per_slot``      CPU seconds of the child and its workers per slot made
``rss_mb``              peak resident memory of each factory process (VmHWM; counts the pack's mapped weights,
                        which the processes share)
``private_mb``          the most private (anonymous) memory seen of each, sampled four times a second

``--decode`` adds a stand-in for the client's work on a token (one thread: per trip, a mask row of the layer's
widths is added to and removed from an activation and a check word is folded, 113 trips per token at the 7B
preset; not the real client loop: what it shares with it is one busy thread that reads mask-sized buffers). It runs
during the fill, and its tokens/s are compared with the same loop on the idle machine; with a layout suffix
``/N`` (``4x1/2``) the yield directory tells the factory to use N threads in all while the loop runs (the decoding
regime), ``/0`` pauses it.

    PYTHONPATH=src:. python benchmarks/mask_workers_bench.py --preset qwen2.5-7b --layers 1 \
        --layouts 1x1 1x4 2x1 3x1 4x1 auto --slots 2048 --work /dev/shm/mwb --json out.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {  # hidden, intermediate, heads, kv heads, model layers
    "qwen2.5-0.5b": (896, 4864, 14, 2, 24),
    "qwen2.5-7b": (3584, 18944, 28, 4, 28),
    "tiny": (64, 128, 4, 2, 2),
}
RING = "K32A12C27"


def make_pack(work: Path, preset: str, layers: int) -> Path:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from pgw.modelpack import pack_checkpoint

    hidden, inter, heads, kv, _ = PRESETS[preset]
    ckpt, pack = work / "ckpt", work / f"pack-{preset}-l{layers}"
    if (pack / "manifest.json").exists():
        return pack
    torch.manual_seed(0)
    cfg = Qwen2Config(hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, vocab_size=512,
                      max_position_embeddings=512, tie_word_embeddings=True)
    with torch.device("cpu"):
        model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.normal_(0, 0.02)
    model.eval().save_pretrained(ckpt, safe_serialization=True)
    del model
    pack_checkpoint(ckpt, pack, name=f"bench-{preset}-l{layers}")
    shutil.rmtree(ckpt, ignore_errors=True)
    return pack


def _descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        with contextlib.suppress(OSError, ValueError):
            for t in os.listdir(f"/proc/{p}/task"):
                todo += [int(c) for c in Path(f"/proc/{p}/task/{t}/children").read_text().split()]
    return out


def _proc_cpu_rss(pid: int) -> tuple[float, float, float]:
    """``(CPU seconds, peak RSS in MB, private (anonymous) memory now in MB)`` of one process."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        cpu = (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        st = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path(f"/proc/{pid}/status").read_text().splitlines()
              if ln.startswith(("VmHWM", "RssAnon"))}
        return cpu, st.get("VmHWM", 0) / 1024.0, st.get("RssAnon", 0) / 1024.0
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0, 0.0


def _commits(store_root: Path) -> list[tuple[float, int]]:
    try:
        con = sqlite3.connect(f"file:{store_root / 'state.sqlite'}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error:
        return []
    try:
        return [(float(t), int(s)) for t, s in con.execute("SELECT added_at, slots FROM segments ORDER BY added_at")]
    except sqlite3.Error:
        return []
    finally:
        con.close()


class Decode:
    """The stand-in for one decoding stream (see the module docstring): tokens/s of one busy thread."""

    def __init__(self, widths: list[int], trips: int):
        import numpy as np

        self.np = np
        rng = np.random.default_rng(1)
        # mask rows as the client holds them for a chunk of 8 slots: 8 x sum(widths) int32 words per layer
        self.rows = [rng.integers(0, 2**31, size=(8, w), dtype=np.int64).astype(np.uint32) for w in widths]
        self.act = [rng.integers(0, 2**31, size=w, dtype=np.int64).astype(np.uint32) for w in widths]
        self.u = [rng.integers(0, 2**31 - 1, size=w, dtype=np.int64) for w in widths]
        self.trips = trips
        self.tokens = 0
        self._stop = threading.Event()
        self._t: threading.Thread | None = None

    def token(self, i: int) -> int:
        np, acc = self.np, 0
        for t in range(self.trips):
            k = t % len(self.rows)
            row = self.rows[k][i % 8]
            y = self.act[k] + row  # mask (wraps mod 2^32)
            acc ^= int(np.dot(y.astype(np.int64) & 0x7FFF, self.u[k] & 0x7FFF) % 2147483647)  # a folded check word
            self.act[k] = y - row  # unmask
        return acc

    def rate(self, seconds: float) -> float:
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            self.token(n)
            n += 1
        return n / (time.perf_counter() - t0)

    def start(self) -> None:
        def run() -> None:
            while not self._stop.is_set():
                self.token(self.tokens)
                self.tokens += 1

        self._t0 = time.perf_counter()
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()

    def stop(self) -> float:
        self._stop.set()
        assert self._t is not None
        self._t.join()
        return self.tokens / (time.perf_counter() - self._t0)


def parse_layout(text: str, auto: tuple[int, int, int]) -> tuple[str, int, int, int | None]:
    """``WxT[/N]`` or ``auto[/N]`` -> ``(label, workers, threads, decode budget)`` (``auto/d``: the layout's own
    decode budget)."""
    lay, _, cap = text.partition("/")
    if lay == "auto":
        w, t = auto[0], auto[1]
    else:
        w, t = (int(x) for x in lay.split("x"))
    budget = None if not cap else auto[2] if cap == "d" else int(cap)
    return text, w, t, budget


def run_layout(work: Path, pack: Path, fp: str, label: str, workers: int, threads: int, budget: int | None,
               a: argparse.Namespace, dec: Decode | None) -> dict[str, Any]:
    from pgw.factory.pacing import clear_directive, write_directive
    from pgw.maskstore import write_key_file

    tag = label.replace("/", "_")
    root, state, key = work / f"store-{tag}", work / f"state-{tag}", work / f"kek-{tag}"
    for d in (root, state):
        shutil.rmtree(d, ignore_errors=True)
    state.mkdir(parents=True)
    if not key.exists():
        write_key_file(key)
    ydir = state / "yield"
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "PYTHONPATH", "VIRTUAL_ENV")}
    env.update({
        "PGW_FACTORY_PACK_PATH": str(pack), "PGW_FACTORY_RINGS": json.dumps([RING]), "PGW_FACTORY_RING": RING,
        "PGW_FACTORY_DEVICE": "cpu", "PGW_FACTORY_STATE_DIR": str(state),
        "PGW_FACTORY_SEGMENT_SLOTS": str(a.segment_slots), "PGW_FACTORY_FIRST_SEGMENT_SLOTS": str(a.first_slots),
        "PGW_FACTORY_LOW_WATER_SLOTS": str(a.slots), "PGW_FACTORY_TARGET_SLOTS": str(a.slots),
        "PGW_FACTORY_NICE": "19", "PGW_FACTORY_CPU_THREADS": str(threads), "PGW_FACTORY_WORKERS": str(workers),
        "PGW_FACTORY_POLL_INTERVAL_S": "0.5", "PGW_FACTORY_CHECK_FIELD": "p31",
        "PGW_FACTORY_MASKED_HEAD": "true" if a.masked_head else "false", "PGW_FACTORY_FACTORY_ID": "sdk",
        "PGW_FACTORY_YIELD_DIR": str(ydir), "PGW_FACTORY_MIN_FREE_BYTES": "0",
        "PGW_MASKSTORE_ROOT": str(root), "PGW_MASKSTORE_KEY_PROVIDER": "file", "PGW_MASKSTORE_KEY_FILE": str(key),
        "PGW_MASKSTORE_COUNTER": "file", "PGW_MASKSTORE_COUNTER_FILE": str(work / f"counter-{tag}"),
        "PGW_MASKSTORE_MIN_FREE_BYTES": "0", "PGW_MASKSTORE_TARGET_SLOTS": str(a.slots),
        "PGW_MASKSTORE_LOW_WATER_SLOTS": str(a.slots), "OMP_NUM_THREADS": str(threads),
        "PGW_SDK_PARENT_PID": str(os.getpid()), "PGW_LOG_LEVEL": "WARNING",
    })
    if a.max_slots_per_s:
        env["PGW_FACTORY_MAX_SLOTS_PER_HOUR"] = str(a.max_slots_per_s * 3600.0)
    logf = open(work / f"factory-{tag}.log", "wb")
    t0 = time.time()
    child = subprocess.Popen([sys.executable, "-m", "pgw.sdk._factory_child"], env=env, stdout=logf,
                             stderr=subprocess.STDOUT)
    peak: dict[int, float] = {}
    anon: dict[int, float] = {}
    cpu: dict[int, float] = {}
    decode_rate = None
    try:
        deadline = time.monotonic() + a.timeout_s
        started = False
        while True:
            com = _commits(root)
            made = sum(s for _, s in com)
            for p in _descendants(child.pid):
                c, r, an = _proc_cpu_rss(p)
                cpu[p], peak[p], anon[p] = max(cpu.get(p, 0.0), c), max(peak.get(p, 0.0), r), max(anon.get(p, 0.0), an)
            if dec is not None and not started and len(com) >= workers:  # every worker is past its start-up
                started = True
                dec.tokens = 0
                dec._stop.clear()
                dec.start()
            if dec is not None and started and budget is not None:
                write_directive(ydir, budget, mode="bench", active=1)
            # (under a thread budget a paused worker keeps its claim on the segment it began, and the others stop
            # at the target less that claim: the fill ends one segment per worker early)
            if made >= a.slots - (workers * a.segment_slots if budget is not None else 0):
                break
            if child.poll() is not None:
                raise RuntimeError(f"{label}: the factory exited ({child.returncode}): "
                                   + (work / f"factory-{tag}.log").read_text()[-2000:])
            if time.monotonic() > deadline:
                raise TimeoutError(f"{label}: {made} of {a.slots} slots after {a.timeout_s:.0f} s")
            time.sleep(0.25)
        t_end = time.time()
        if dec is not None and started:
            decode_rate = dec.stop()
            clear_directive(ydir)
    finally:
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(timeout=60)
        except subprocess.TimeoutExpired:
            child.kill()
        logf.close()
    com = _commits(root)
    times = [t for t, _ in com]
    steady = None
    if len(com) > workers and times[-1] > times[workers - 1]:
        steady = sum(s for _, s in com[workers:]) / (times[-1] - times[workers - 1])
    made = sum(s for _, s in com)
    scale = a.layers_scale
    out: dict[str, Any] = {
        "layout": label, "workers": workers, "threads": threads, "decode_budget_threads": budget,
        "segments": len(com), "slots": made, "fill_s": round(t_end - t0, 2),
        "steady_slots_per_s": None if steady is None else round(steady, 2),
        "model_slots_per_s": None if steady is None else round(steady * scale, 2),
        "cpu_s_per_slot": round(sum(cpu.values()) / max(1, made), 5),
        "model_cpu_ms_per_slot": round(sum(cpu.values()) / max(1, made) / scale * 1e3, 2),
        "rss_mb": sorted(round(v) for v in peak.values() if v > 0),
        "private_mb": sorted(round(v) for v in anon.values() if v > 0),
        "store_mb_per_slot": round(sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / max(1, made) / 1e6,
                                   3),
    }
    if decode_rate is not None:
        out["decode_tokens_per_s"] = round(decode_rate, 2)
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(state, ignore_errors=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default="qwen2.5-7b", choices=sorted(PRESETS))
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--pack", type=Path, default=None, help="a real model pack instead of the synthetic one")
    ap.add_argument("--masked-head", action="store_true", help="with --pack: also make the masked head's rows")
    ap.add_argument("--layouts", nargs="+", default=["1x1", "auto"])
    ap.add_argument("--slots", type=int, default=2048)
    ap.add_argument("--segment-slots", type=int, default=128)
    ap.add_argument("--first-slots", type=int, default=32)
    ap.add_argument("--max-slots-per-s", type=float, default=0.0, help="the factory's rate limit (a disk budget)")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="runs per layout (the best steady rate is kept)")
    ap.add_argument("--timeout-s", type=float, default=1800.0)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    os.environ["PYTHONPATH"] = f"{ROOT / 'src'}:{os.environ.get('PYTHONPATH', '')}"
    work = a.work or Path(tempfile.mkdtemp(prefix="pgw-mwb-"))
    work.mkdir(parents=True, exist_ok=True)
    from pgw.modelpack import ModelPack
    from pgw.sdk import sizing

    pack = a.pack or make_pack(work, a.preset, a.layers)
    with ModelPack.open(pack, verify="none", components=("linears",)) as p:
        fp = p.fingerprint
        specs = [(str(s.id.key), int(s.out_features), int(s.in_features)) for s in p.linear_specs()]
    shape = sizing.ModelShape.from_linears(str(pack.name), specs)
    a.layers_scale = 1.0 if a.pack else a.layers / PRESETS[a.preset][4]
    mach = sizing.detect_machine(work)
    # the layout this machine would get for the whole model (the synthetic pack has `layers` of its layers)
    whole = shape if a.pack else sizing.ModelShape(
        shape.name, PRESETS[a.preset][4], int(shape.sum_n / a.layers_scale), int(shape.sum_m / a.layers_scale),
        int(shape.sum_mn / a.layers_scale))
    lay = sizing.plain_layout(whole, mach, head=False)
    auto = (lay.workers, lay.threads, lay.decode_threads)
    res: dict[str, Any] = {
        "what": __doc__.split("\n\n")[0], "pack": str(pack.name), "preset": None if a.pack else a.preset,
        "layers_in_pack": shape.layers, "model_scale": a.layers_scale, "host_cpus": os.cpu_count(),
        "kernel": mach.kernel, "cores": mach.cores, "segment_slots": a.segment_slots, "slots": a.slots,
        "auto_layout": {"workers": lay.workers, "threads": lay.threads, "decode_threads": lay.decode_threads,
                        "limit": lay.limit, "expected_slots_per_s": lay.slots_per_s},
        "points": []}
    dec = None
    if a.decode:
        widths = [m for _, m, _ in specs if m < 200_000][:4] or [1024]
        dec = Decode(widths, trips=4 * (PRESETS[a.preset][4] if not a.pack else shape.layers) + 1)
        res["decode_alone_tokens_per_s"] = round(max(dec.rate(4.0), dec.rate(4.0)), 2)
        print(f"decode stand-in alone: {res['decode_alone_tokens_per_s']} tokens/s", flush=True)
    for text in a.layouts:
        label, w, t, budget = parse_layout(text, auto)
        best: dict[str, Any] | None = None
        for _ in range(max(1, a.repeat)):
            r = run_layout(work, pack, fp, label, w, t, budget, a, dec)
            if best is None or (r["steady_slots_per_s"] or 0) > (best["steady_slots_per_s"] or 0):
                best = r
        assert best is not None
        print(json.dumps(best), flush=True)
        res["points"].append(best)
        if a.json:
            a.json.write_text(json.dumps(res, indent=1))
    if not a.pack:
        shutil.rmtree(pack, ignore_errors=True)


if __name__ == "__main__":
    main()
