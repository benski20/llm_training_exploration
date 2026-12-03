"""Gateway CPU per generated token of one chat (decode, 1 row), on the gateway's production decode path.

Mirrors the Modal co-located gateway (``pgw_modal_boot.GATEWAY_MODEL_OPTIONS``): ``Generator`` +
``TransformerModel`` + ``MaskedBackend`` with the TripEngine, deferred checks and synchronous decode
passes (what ``lane = "stream"`` turns on), the outbound-noise monitor at the gateway defaults,
``float_threads = 1`` and ``local_linears = attention`` (qkv and o computed on the gateway, which is what
``auto`` chose on Modal). The service is a stub that answers instantly with zeros (all linear weights are
zero), so every CPU second measured is the gateway's: masking, unmasking, Freivalds, noise monitor, local
linears, float ops, LM head, sampling and Python.

The model has the real hidden, intermediate, head and vocabulary shapes but only ``--layers`` layers;
``extrapolated`` scales the per-layer part (everything but the LM head and sampling, measured separately)
to the preset's full layer count.

Usage:
    PYTHONPATH=src python benchmarks/decode_cpu_bench.py --preset 0.5b --layers 4 --tokens 32 --repeat 3 \
        --workdir /tmp/pgw-dec [--local attention|off] [--json out.json] [--profile]

Reports ``cpu_ms_per_token`` (process CPU time, all threads), ``wall_ms_per_token`` and the backend's
``prepare+finish`` share, per token; numbers are for this machine only.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import cProfile
import io
import json
import os
import pstats
import resource
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")  # as the pgw CLI does

import torch  # after the OpenMP setting on purpose

PRESETS: dict[str, dict[str, int]] = {
    "0.5b": {"hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14,
             "num_key_value_heads": 2, "full_layers": 24, "vocab": 151936},
    "7b": {"hidden_size": 3584, "intermediate_size": 18944, "num_attention_heads": 28,
           "num_key_value_heads": 4, "full_layers": 28, "vocab": 152064},
    "32b": {"hidden_size": 5120, "intermediate_size": 27648, "num_attention_heads": 40,
            "num_key_value_heads": 8, "full_layers": 64, "vocab": 152064},
    "72b": {"hidden_size": 8192, "intermediate_size": 29568, "num_attention_heads": 64,
            "num_key_value_heads": 8, "full_layers": 80, "vocab": 152064},
    # Qwen2.5-32B's and 7B's trip counts (64 / 28 layers: 257 / 113 round trips per token) at an eighth of the
    # widths: what the client does per trip and per token whatever the width (mask leases, the Python around
    # the native driver, noise sampling) at the real number of trips, on a machine that cannot hold all the
    # layers at full width. Use with --layers 64 / 28; the per-trip native work is measured by "32b" / "7b"
    "32b-thin": {"hidden_size": 640, "intermediate_size": 3456, "num_attention_heads": 40,
                 "num_key_value_heads": 8, "full_layers": 64, "vocab": 152064},
    "7b-thin": {"hidden_size": 448, "intermediate_size": 2368, "num_attention_heads": 28,
                "num_key_value_heads": 4, "full_layers": 28, "vocab": 152064},
}


def build_pack(work: Path, preset: str, layers: int, max_pos: int = 2048) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from pgw.modelpack import pack_checkpoint

    p = dict(PRESETS[preset])
    if os.environ.get("PGW_BENCH_VOCAB"):  # a small vocabulary: per-layer shapes only (disk, RAM)
        p["vocab"] = int(os.environ["PGW_BENCH_VOCAB"])
        preset = f"{preset}-v{p['vocab']}"
    ck_root = Path(os.environ.get("PGW_BENCH_CKPT_DIR", str(work)))  # e.g. /dev/shm: the transient checkpoint
    if max_pos != 2048:  # --context: a longer context window (its own pack)
        preset = f"{preset}-p{max_pos}"
    ck, pk = ck_root / f"ckpt-{preset}-{layers}", work / f"pack-{preset}-{layers}"
    if (pk / "manifest.json").exists():
        return pk
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.conftest import _save_byte_tokenizer  # type: ignore[import-not-found]

    cfg = Qwen2Config(
        vocab_size=p["vocab"], hidden_size=p["hidden_size"], intermediate_size=p["intermediate_size"],
        num_hidden_layers=layers, num_attention_heads=p["num_attention_heads"],
        num_key_value_heads=p["num_key_value_heads"], max_position_embeddings=max_pos,
        tie_word_embeddings=False, torch_dtype="bfloat16",
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():  # zero linear weights: the stub service's all-zero result is the exact answer
        for name, prm in model.named_parameters():
            if "layers." in name and "proj" in name:
                prm.zero_()
    model.eval().save_pretrained(ck, safe_serialization=True)
    _save_byte_tokenizer(ck)
    pack_checkpoint(ck, pk, name=f"synthetic-{preset}", overwrite=True, plain_dtype="bfloat16")
    import shutil

    shutil.rmtree(ck, ignore_errors=True)  # only the pack is needed (disk)
    return pk


class StandInDrafter:
    """A draft source that costs nothing (``--rows``): every pass gets ``rows - 1`` draft rows the target
    rejects, so each pass yields one token and carries exactly ``rows`` rows (the client's work per pass of
    fixed-row speculation does not depend on how many drafts hold). ``mode``: ``chain`` (``speculation="draft"``
    / ``"lookup"``), ``draft_head`` (the pass also hands back the last hidden state), ``tree`` (a private tree
    shape per pass, as ``speculation="engine"``: node ``i`` hangs under node ``(i - 1) // 2``) and
    ``tree_chain`` (the engine with a chain-shaped tree)."""

    needs_prefill = False

    def __init__(self, mode: str, token: int):
        self.mode = mode
        self.token = int(token)
        self.uses_features = mode == "draft_head"
        self.dynamic_tree = mode in ("tree", "tree_chain")

    def open(self, prompt: Any, max_len: int) -> Any:
        return object()

    def prefill(self, states: Any, prompts: Any) -> None:
        return None

    def close(self, state: Any) -> None:
        return None

    def propose(self, jobs: Any) -> None:
        for job in jobs:
            job.out = [self.token] * job.k
            if self.mode == "tree":
                job.parents = [i // 2 for i in range(job.k)]
            elif self.mode == "tree_chain":
                job.parents = list(range(job.k))


def _thread_cpu() -> dict[str, tuple[str, float]]:
    """``{tid: (thread name, CPU seconds)}`` of this process's threads (Linux ``/proc``; ``{}`` elsewhere)."""
    out: dict[str, tuple[str, float]] = {}
    tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    base = Path("/proc/self/task")
    if not base.is_dir():
        return out
    for t in base.iterdir():
        try:
            name = (t / "comm").read_text().strip()
            f = (t / "stat").read_text().rsplit(")", 1)[1].split()
            out[t.name] = (name.rstrip("0123456789-_") or name, (int(f[11]) + int(f[12])) / tick)
        except OSError:
            continue
    return out


def _cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from pgw.core import RingParams
    from pgw.engine import Generator, MaskedBackend, SamplingParams, TransformerModel
    from pgw.factory import MaskGenerator
    from pgw.gateway.masks import WindowedReservation
    from pgw.maskstore import FileKeyProvider, MaskStore
    from pgw.maskstore.counters import FileMonotonicCounter
    from pgw.modelpack import ModelPack
    from pgw.observability.noise import OutboundNoiseMonitor
    from pgw.wire.messages import ComputeResponse, ComputeResult

    work = Path(args.workdir or tempfile.mkdtemp(prefix="pgw-dec-"))
    work.mkdir(parents=True, exist_ok=True)
    context = max(0, int(args.context))
    need_pos = context + int(args.prompt_len) + int(args.tokens) + 64
    pack = ModelPack.open(build_pack(work, args.preset, args.layers,
                                     2048 if need_pos <= 2048 else 1 << (need_pos - 1).bit_length()))
    if args.masked_head:  # the LM head as one more masked remote linear (weight-free gateway)
        from pgw.engine.masked_head import MaskedHeadPack
        from pgw.modelpack.loader import LinearWeights

        class ZeroHeadPack(MaskedHeadPack):
            """The head's int8 weight is zero like the layers' (the stub's zero answer is exact)."""

            def _head(self) -> Any:
                if self._w is None:
                    s = self._spec
                    self._w = LinearWeights(self._lid, torch.zeros((s.out_features, s.in_features), dtype=torch.int8),
                                            torch.ones(s.out_features), None)
                return self._w

        pack = ZeroHeadPack(pack)
    ring = RingParams.from_name(args.ring)
    prompt_len = int(args.prompt_len)
    per = prompt_len + args.tokens
    rows_per_pass = max(1, int(args.rows))
    # as the gateway's incremental reservation: parts are whole passes (a multiple of the rows per pass)
    args.window = rows_per_pass * -(-int(args.window) // rows_per_pass)
    per = prompt_len + args.tokens * rows_per_pass
    slots = (per + args.window) * (args.repeat + 1) + 48 + 4 * (prompt_len + 1 + args.window)
    kp = FileKeyProvider(work / "kek", create=True)
    store_dir = work / f"store-{time.time_ns()}"
    store = MaskStore.open(store_dir, kp, fsync=False,
                           counter=FileMonotonicCounter(work / f"counter-{time.time_ns()}", fsync=False))
    t0 = time.perf_counter()
    MaskGenerator(pack, ring, check_field="p31" if args.prime else None).generate_into_store(
        store, slots, chunk_slots=16, factory_id="dec")
    if args.decrypt_ahead:
        from pgw.maskstore import store as store_mod

        store_mod.TRIP_DECRYPT_AHEAD = True
    print(f"factory: {slots} slots in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    outm = {sp.id.key: sp.out_features for sp in pack.linear_specs()}
    nb = ring.k // 8

    class StubLane:
        """Instant all-zero service answers (zero weights), shaped like the blocking stream lane."""

        sync_stream = True

        def _answer(self, req: Any) -> Any:
            return ComputeResponse(req.request_id, tuple(
                ComputeResult(i.linear, i.rows, bytes(i.rows * outm[i.linear] * nb)) for i in req.items))

        def compute_sync(self, req: Any) -> Any:
            if args.service_delay_ms > 0:  # stand-in for network + provider time (GIL released, like recv)
                time.sleep(args.service_delay_ms / 1e3)
            return self._answer(req)

        async def compute(self, req: Any) -> Any:
            return self._answer(req)

    noise = None if args.no_noise else OutboundNoiseMonitor(ring, sample_rate=0.05, fail_closed=True)
    client: Any = StubLane()
    lane_proc = None
    if args.lane_proc:  # a native-channel lane to a stub server in another process (its CPU is not ours)
        from pgw.wire.lane import LaneComputeClient, LaneConfig

        lane_proc = _LaneProc(pack, ring, args.service_delay_ms, work)
        client = LaneComputeClient(_ProcLaneClient(StubLane(), lane_proc),
                                   LaneConfig(native=None, spin_us=args.spin_us, spin_auto_us=args.spin_auto_us))
    backend = MaskedBackend(pack, None, client, ring, pack.fingerprint, min_soundness_bits=20,
                            noise_monitor=noise, **({"prime_check": True} if args.prime else {}))
    if args.wnorm_frac > 0:
        set_wnorm(backend, pack, args.wnorm_frac)
    if args.local != "off":
        backend.configure_local_linears(args.local)
    backend.warm_trip_engine()
    model = TransformerModel(pack, backend)
    model.sync_decode = True
    if args.float_ops != "torch":
        model.set_float_ops(args.float_ops)
    if args.masked_head:
        from pgw.engine.masked_head import enable_masked_head

        enable_masked_head(model)
    if args.float_threads:
        model.enable_float_threads(args.float_threads)
    fp = pack.fingerprint

    def factory(n: int) -> Any:
        first = min(n, prompt_len + args.window)
        res = store.reserve(fp, ring, first)
        if first >= n:
            return res
        return WindowedReservation(res, lambda s: store.reserve(fp, ring, s), cap=n, window=args.window,
                                   ahead=args.window_ahead, chunked=args.chunked)

    spec_kw: dict[str, Any] = {}
    if rows_per_pass > 1:  # fixed-row speculation with a stand-in draft source (every draft rejected)
        spec_kw = {"spec_rows": rows_per_pass, "spec_strict": True,
                   "drafter": StandInDrafter(args.spec_mode, pack.arch.vocab_size - 1)}
    pass_times: list[float] = []
    pass_cpu: list[float] = []
    lease_in_pass = [0.0]
    gap_prep = [0, 0.0, 0, 0]  # calls, seconds, leases attached or found ready, leases prepared ahead
    if args.pass_gap_ms > 0:  # the client library's pass gap (spec_pass_gap_ms), with or without its preparation
        from pgw.sdk.engine import pace_passes

        raw_pass = model.aforward_batch

        def decode_pass(seqs: Any) -> bool:  # the passes after the prompt's (which makes every first lease)
            return sum(len(q.input_ids) for q in seqs) <= rows_per_pass

        async def timed_pass(seqs: Any) -> Any:
            t_ = time.perf_counter()
            try:
                return await raw_pass(seqs)
            finally:
                if decode_pass(seqs):
                    pass_times.append(time.perf_counter() - t_)

        model.aforward_batch = timed_pass  # type: ignore[method-assign]
        raw_sync, raw_lease = model.forward_batch, backend._trip_lease_for
        in_pass = [False]

        def timed_sync(seqs: Any) -> Any:  # on the plaintext thread: the pass's own CPU and its lease time
            if not decode_pass(seqs):
                return raw_sync(seqs)
            c_ = time.thread_time()
            in_pass[0] = True
            try:
                return raw_sync(seqs)
            finally:
                in_pass[0] = False
                pass_cpu.append(time.thread_time() - c_)

        def timed_lease(*a: Any, **k: Any) -> Any:
            if not in_pass[0]:
                return raw_lease(*a, **k)
            t_ = time.perf_counter()
            try:
                return raw_lease(*a, **k)
            finally:
                lease_in_pass[0] += time.perf_counter() - t_

        model.forward_batch = timed_sync  # type: ignore[method-assign]
        backend._trip_lease_for = timed_lease  # type: ignore[method-assign]
        raw_prep = model.prepare_pass

        def timed_prep(seqs: Any, deadline: float | None = None) -> Any:
            t_ = time.perf_counter()
            got = raw_prep(seqs, deadline)
            gap_prep[0] += 1
            gap_prep[1] += time.perf_counter() - t_
            gap_prep[2] += got[0]
            gap_prep[3] += got[1]
            return got

        model.prepare_pass = timed_prep  # type: ignore[method-assign]
        pace_passes(model, args.pass_gap_ms / 1e3, prepare=not args.no_gap_prepare)
    gen = Generator(model, None, max_batch=8, session_factory=factory, **spec_kw)
    params = SamplingParams(max_tokens=args.tokens, temperature=args.temperature, seed=7, ignore_eos=True,
                            logprobs=args.logprobs)
    prompt = [(3 * i) % (pack.arch.vocab_size - 1) + 1 for i in range(context + prompt_len)]

    def context_prefix() -> Any:
        """``--context``: a KV cache of that many positions (synthetic keys and values, the same every time) handed
        to the request as a reused conversation prefix, so the decode passes attend over a long context without
        a prompt pass (and its masks) of that length."""
        if not context:
            return None
        from pgw.engine.prefix_cache import PrefixHit

        cache = model.new_cache(context + prompt_len + args.tokens + rows_per_pass + 8)
        cache.reserve(cache.max_len)
        g = torch.Generator().manual_seed(11)
        shape = (cache.num_kv_heads, cache.head_dim)
        base = torch.randn((min(context, 1024), *shape), generator=g, dtype=torch.float32)
        for lay in range(cache.num_layers):
            for lo in range(0, context, base.shape[0]):
                n = min(base.shape[0], context - lo)
                cache._k[lay, lo : lo + n] = base[:n].to(cache.dtype)
                cache._v[lay, lo : lo + n] = base[:n].flip(0).to(cache.dtype)
        cache._len = cache._hi = context
        return PrefixHit(cache, context)

    # LM head + sampling alone (no layers), for the extrapolation
    if args.masked_head:  # one masked head trip (prepare, stub, finish, checks) + sampling
        head_ms = _time_masked_head(model, store.reserve(fp, ring, 12), args.logprobs)
    else:
        head_ms = _time_head(model, args.logprobs)

    async def once() -> tuple[float, float, Any]:
        pre = context_prefix()
        c, t = _cpu_s(), time.perf_counter()
        out = await gen.agenerate(prompt, params, prefix=pre)
        return time.perf_counter() - t, _cpu_s() - c, out

    timers = _install_timers(backend, model) if args.breakdown else None
    await once()  # warm-up
    if timers is not None:
        timers.clear()
    rows: list[dict[str, Any]] = []
    prof = cProfile.Profile() if args.profile and not args.profile_prefill else None
    outs = []
    from pgw.core.native import fast as _fast

    phase_fn = getattr(_fast, "decode_phase_ns", None) if _fast is not None else None
    if phase_fn is not None:
        phase_fn(True)  # the native decode driver's per-phase counters: decode passes of the timed runs only
    thr0 = _thread_cpu()
    ch0 = client.channel_stats() if lane_proc is not None else None
    wall_all = 0.0
    flt0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    pass_times.clear()
    pass_cpu.clear()
    lease_in_pass[0] = 0.0
    gap_prep[:] = [0, 0.0, 0, 0]
    from pgw.maskstore import store as _store_mod

    _lease_counts = _store_mod.LEASE_COUNTS
    lease0 = dict(_lease_counts)
    if args.laps:  # PGW_DECODE_PROFILE's lap timer over the timed runs: all of the wall time, split
        from pgw.engine import decode_profile as _dp

        _dp.enable(True)
        _dp.start(client if lane_proc is not None else None)
    for _ in range(args.repeat):
        st0 = backend.stats.snapshot()
        if prof:
            prof.enable()
        wall, cpu, out = await once()
        wall_all += wall
        if prof:
            prof.disable()
        outs.append((list(out.token_ids), list(out.logprobs or [])))
        st1 = backend.stats.snapshot()
        toks = len(out.token_ids)
        rows.append({
            "wall_ms_per_token": 1e3 * wall / toks,
            "cpu_ms_per_token": 1e3 * cpu / toks,
            "backend_ms_per_token": 1e3 * (st1["local_seconds"] - st0["local_seconds"]) / toks,
            "round_trips_per_token": (st1["round_trips"] - st0["round_trips"]) / toks,
        })
    laps_report = None
    if args.laps:
        laps_report = _dp.report(client if lane_proc is not None else None)
        _dp.enable(False)
    thr1 = _thread_cpu()
    minflt = (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - flt0) / max(1, args.repeat * args.tokens)
    lane_split: dict[str, Any] = {}
    if ch0 is not None:  # the timed runs' time inside lane calls; the rest of the wall time is the client's own
        ch1 = client.channel_stats()
        ntk0 = max(1, args.repeat * args.tokens)
        lane_ms = (float(ch1["trip_us"]) - float(ch0["trip_us"])) / 1e3 / ntk0
        lane_split = {"lane_ms_per_token": round(lane_ms, 3),
                      "client_ms_per_token": round(1e3 * wall_all / ntk0 - lane_ms, 3),
                      "lane_trips_per_token": round((int(ch1["trips"]) - int(ch0["trips"])) / ntk0, 2)}
    phases: dict[str, Any] = {}
    if phase_fn is not None:
        ph = phase_fn(True)
        for i, kind in enumerate(("qkv", "o", "gate_up", "down")):
            nt = max(1, ph[12 + i])
            if ph[12 + i]:
                phases[kind] = {"trips": ph[12 + i], "prepare_us": round(ph[i] / 1e3 / nt, 1),
                                "finish_us": round(ph[4 + i] / 1e3 / nt, 1), "float_us": round(ph[8 + i] / 1e3 / nt, 1)}
        if len(ph) >= 18 and sum(ph[12:16]):  # of every finish: the prime check's output half, unmask + rescale
            phases["finish_split_us_per_layer"] = {"prime_check": round(ph[16] / 1e3 / max(1, ph[12]), 1),
                                                   "unmask_rescale": round(ph[17] / 1e3 / max(1, ph[12]), 1)}
            if len(ph) >= 21:  # finishes that copied W r out first, that unmasked several chunks' rows, all
                phases["finishes_copied_runs_all"] = [ph[18], ph[20], ph[19]]
            if len(ph) >= 27:  # of every prepare (us per layer): scan + rows, r, quantize/mask/pack, fingerprints
                nl = max(1, ph[12])
                phases["prepare_split_us_per_layer"] = {
                    "scan_and_rows": round(ph[21] / 1e3 / nl, 1), "derive_r": round(ph[22] / 1e3 / nl, 1),
                    "quantize_mask_pack": round(ph[23] / 1e3 / nl, 1), "fingerprints": round(ph[24] / 1e3 / nl, 1),
                    "r_derived_ahead": [ph[25], ph[26]]}
    ntk = max(1, args.repeat * args.tokens)
    by_name: dict[str, float] = {}
    for tid, (name, c1) in thr1.items():
        c0 = thr0.get(tid, (name, 0.0))[1]
        by_name[name] = by_name.get(name, 0.0) + (c1 - c0)
    thread_cpu = {k: round(1e3 * v / ntk, 2) for k, v in sorted(by_name.items(), key=lambda kv: -kv[1]) if v > 0}
    # prefill (+ the first token): the prompt's pass alone, a few times (time to first token on the gateway)
    pre_rows: list[float] = []
    pre_timers: dict[str, Any] = {}
    dec_timers: dict[str, list[float]] = {}
    if timers is not None:
        dec_timers = {k: list(v) for k, v in timers.items()}
        timers.clear()
    pparams = SamplingParams(max_tokens=1, temperature=args.temperature, seed=7, ignore_eos=True,
                             logprobs=args.logprobs)
    if args.profile_prefill:
        prof = cProfile.Profile()
    for _ in range(3):
        if prof is not None and args.profile_prefill:
            prof.enable()
        pre = context_prefix()
        t = time.perf_counter()
        await gen.agenerate(prompt, pparams, prefix=pre)
        pre_rows.append(1e3 * (time.perf_counter() - t))
        if prof is not None and args.profile_prefill:
            prof.disable()
    if timers is not None:
        pre_timers = {k: {"wall": round(1e3 * v[0] / 3, 3), "calls": round(v[2] / 3, 1)}
                      for k, v in sorted(timers.items())}
    await gen.aclose()
    ntok = args.repeat * args.tokens
    best = min(rows, key=lambda r: r["cpu_ms_per_token"])
    med = sorted(rows, key=lambda r: r["cpu_ms_per_token"])[len(rows) // 2]
    full, lay = PRESETS[args.preset]["full_layers"], args.layers

    def extra(v: float) -> float:
        return round(head_ms + (v - head_ms) * full / lay, 2)

    result = {
        "preset": args.preset, "layers": lay, "full_layers": full, "ring": args.ring, "local": args.local,
        "masked_head": args.masked_head, "float_ops": args.float_ops,
        "wnorm_frac": args.wnorm_frac, "trip_fast": getattr(backend, "trip_fast", None),
        "noise_monitor": noise is not None, "trip_engine": backend.trip_engine,
        "deferred_check": backend.deferred_check, "float_threads": model.float_threads,
        "local_kinds": sorted(backend.local_policy.get("kinds", ())),
        "tokens": args.tokens, "temperature": args.temperature, "logprobs": args.logprobs,
        "best": {k: round(v, 3) for k, v in best.items()},
        "median": {k: round(v, 3) for k, v in med.items()},
        "head_and_sample_ms": round(head_ms, 3),
        "extrapolated_full_model": {
            "cpu_ms_per_token": extra(med["cpu_ms_per_token"]),
            "wall_ms_per_token": extra(med["wall_ms_per_token"]),
            "backend_ms_per_token": round(med["backend_ms_per_token"] * full / lay, 2),
        },
        "laps": laps_report,
        "outputs_repeat_identical": all(o == outs[0] for o in outs),
        "prompt_len": prompt_len, "context": context,
        "rows": rows_per_pass, "spec_mode": args.spec_mode if rows_per_pass > 1 else "off",
        **({"pass_gap_ms": args.pass_gap_ms, "gap_prepare": not args.no_gap_prepare,
            "pass_ms_mean": round(1e3 * sum(pass_times) / len(pass_times), 3),
            "pass_ms_median": round(1e3 * sorted(pass_times)[len(pass_times) // 2], 3),
            "pass_ms_p90": round(1e3 * sorted(pass_times)[int(len(pass_times) * 0.9)], 3),
            "passes": len(pass_times),
            "pass_thread_cpu_ms_mean": round(1e3 * sum(pass_cpu) / max(1, len(pass_cpu)), 3),
            "pass_thread_cpu_ms_median": round(1e3 * sorted(pass_cpu)[len(pass_cpu) // 2], 3) if pass_cpu else None,
            "lease_ms_per_pass_inside_passes": round(1e3 * lease_in_pass[0] / max(1, len(pass_cpu)), 3),
            "leases": {k: v - lease0.get(k, 0) for k, v in _lease_counts.items()},
            "gap_prepare_calls": gap_prep[0],
            "gap_prepare_ms_per_call": round(1e3 * gap_prep[1] / max(1, gap_prep[0]), 3),
            "gap_prepare_leases_ready": gap_prep[2], "gap_prepare_leases_ahead": gap_prep[3],
            "native_driver_trips": int(getattr(getattr(model, "_native_decode", None), "totals", [0, 0])[1]),
            } if pass_times else {}),
        "leases_made": {k: v - lease0.get(k, 0) for k, v in _lease_counts.items()},
        **lane_split, "minor_faults_per_token": round(minflt, 1),
        "thread_cpu_ms_per_token": thread_cpu,
        "prefill_ms": round(sorted(pre_rows)[1], 2),
        **({"prefill_breakdown_ms": pre_timers} if pre_timers else {}),
        **({"breakdown_ms_per_token": {k: {"wall": round(1e3 * v[0] / ntok, 3),
                                           "thread_cpu": round(1e3 * v[1] / ntok, 3),
                                           "calls_per_token": round(v[2] / ntok, 2)}
                                       for k, v in sorted(dec_timers.items())}} if timers is not None else {}),
        "first_tokens": outs[0][0][:8],
        **({"decode_native_phases_us_per_trip": phases} if phases else {}),
    }
    if prof:
        s = io.StringIO()
        st = pstats.Stats(prof, stream=s).sort_stats(args.profile_sort)
        if args.profile_dump:
            prof.dump_stats(args.profile_dump)
        st.print_stats(args.profile_top)
        print(s.getvalue(), file=sys.stderr)
        ntok = 3 if args.profile_prefill else max(1, args.repeat * args.tokens)
        for want in args.callees:  # compact callee table, microseconds per generated token
            for key, val in st.stats.items():  # type: ignore[attr-defined]
                if key[2] != want:
                    continue
                print(f"== {Path(key[0]).name}:{key[1]}({key[2]}) cum {1e3 * val[3] / ntok:.3f} ms/token",
                      file=sys.stderr)
                rows_c = []
                for ckey, cval in st.stats.items():  # type: ignore[attr-defined]
                    if key in cval[4]:
                        nc, _p, tt, ct = cval[4][key]
                        rows_c.append((ct, nc, tt, f"{Path(ckey[0]).name}:{ckey[1]}({ckey[2]})"))
                for ct, nc, tt, name in sorted(rows_c, reverse=True)[:18]:
                    print(f"   {1e3 * ct / ntok:8.3f} cum {1e3 * tt / ntok:8.3f} own  {nc / ntok:6.1f}/tok  {name}",
                          file=sys.stderr)
    if lane_proc is not None:
        result["lane"] = {"trips": client.lane_stats.trips,
                          "fallbacks": dict(client.lane_stats.fallback_reasons),
                          "channels": client.channel_stats()}
        result["decode_native"] = bool(getattr(backend, "decode_native", False))
        nd = getattr(model, "_native_decode", None)
        if nd is not None:
            calls, trips, local_ns, lane_ns, run_cpu = nd.totals
            result["decode_native_totals"] = {
                "calls": calls, "trips": trips,
                "native_local_us_per_trip": round(local_ns / 1e3 / max(1, trips), 1),
                "lane_us_per_trip": round(lane_ns / 1e3 / max(1, trips), 1),
                "run_thread_cpu_us_per_trip": round(run_cpu * 1e6 / max(1, trips), 1)}
        client.close()
        lane_proc.close()
    model.close()
    store.close()
    if not args.keep_store:
        import shutil

        shutil.rmtree(store_dir, ignore_errors=True)
    return result


def _lane_server_main(conn: Any, fp: str, ring_name: str, linears: list[tuple[str, int, int]], nb: int,
                      delay_ms: float, path: str) -> None:
    """The stub lane server process: all-zero answers (zero weights) after ``delay_ms`` (sleep)."""
    from pgw.wire import LinearInfo
    from pgw.wire.lane import LaneStubServer

    zeros: dict[int, bytes] = {}

    def compute(li: Any, rows: int, _ring: str, _x: bytes) -> bytes:
        if delay_ms > 0:
            time.sleep(delay_ms / 1e3)
        n = rows * li.out_features * nb
        z = zeros.get(n)
        if z is None:
            z = zeros[n] = bytes(n)
        return z

    srv = LaneStubServer(compute, fingerprint=fp, rings=(ring_name,),
                         linears=tuple(LinearInfo(k, m, n) for k, m, n in linears), transport="uds", path=path,
                         record=False, max_connections=64, ttl_ms=3_600_000)
    conn.send("ready")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        conn.send(srv.issue_ticket(msg))
    srv.close()


class _LaneProc:
    """A :class:`pgw.wire.lane.LaneStubServer` in a child process (tickets over a pipe)."""

    def __init__(self, pack: Any, ring: Any, delay_ms: float, work: Path):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        linears = [(sp.id.key, sp.out_features, sp.in_features) for sp in pack.linear_specs()]
        self.dir = tempfile.mkdtemp(prefix="pgwl")  # short: AF_UNIX paths are limited to ~100 bytes
        path = os.path.join(self.dir, "lane.sock")
        self.proc = ctx.Process(target=_lane_server_main,
                                args=(child, pack.fingerprint, ring.name, linears, ring.k // 8, delay_ms, path),
                                daemon=True)
        self.proc.start()
        assert self.conn.recv() == "ready"

    def ticket(self, req: Any) -> Any:
        self.conn.send(req)
        return self.conn.recv()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.conn.send(None)
        self.proc.join(5)
        if self.proc.is_alive():
            self.proc.kill()


class _ProcLaneClient:
    """The wrapped client of the lane: the stub's regular path, tickets from the lane process."""

    def __init__(self, stub: Any, proc: _LaneProc):
        from types import SimpleNamespace

        self.stub = stub
        self.proc = proc
        self.config = SimpleNamespace(base_url="http://127.0.0.1:9", request_timeout_s=10.0)

    def compute_sync(self, req: Any) -> Any:
        return self.stub.compute_sync(req)

    async def compute(self, req: Any) -> Any:
        return self.stub._answer(req)

    def _ticket(self, fp: str, ring: str, transports: Any, lane_versions: Any) -> Any:
        import uuid

        from pgw.wire.messages import LaneOpenRequest

        return self.proc.ticket(LaneOpenRequest(uuid.uuid4().hex, fp, ring, tuple(transports), tuple(lane_versions)))

    def lane_open_sync(self, fp: str, ring: str, *, transports: Any = ("uds",), lane_versions: Any = (1,)) -> Any:
        return self._ticket(fp, ring, transports, lane_versions)

    async def lane_open(self, fp: str, ring: str, *, transports: Any = ("uds",), lane_versions: Any = (1,)) -> Any:
        return self._ticket(fp, ring, transports, lane_versions)

    def close(self) -> None:
        pass


def set_wnorm(backend: Any, pack: Any, frac: float) -> None:
    """Give every linear's meta a realistic weight-row norm ``frac * 127 * sqrt(n)``.

    The synthetic pack's weights are zero (so the stub's zero answer is exact), and a zero norm makes the
    constant-time width selection evaluate every width (window ``A - 1``), which real weights never do
    (window 2 at ``frac`` 0.3; Qwen2.5 int8 rows measure <= 0.37). Only the width plan changes: a larger
    norm than the true one is a stricter (still exact) bound.
    """
    import math

    for sp in pack.linear_specs():
        meta = backend._meta.get(sp.id)
        object.__setattr__(meta, "wnorm", frac * 127.0 * math.sqrt(sp.in_features))  # frozen dataclass


def _install_timers(backend: Any, model: Any) -> dict[str, list[float]]:
    """Wrap the gateway's per-token stages with wall + calling-thread CPU timers (``--breakdown``)."""
    from pgw.engine import sampling

    timers: dict[str, list[float]] = {}
    pass_thread = [0]  # the thread that runs the passes (set by the forward_total timer)

    def wrap(obj: Any, name: str, label: str, by_kind: bool = False) -> None:
        fn = getattr(obj, name)

        def timed(*a: Any, **k: Any) -> Any:
            if label == "forward_total":
                pass_thread[0] = threading.get_ident()
            elif label.startswith(("lease.", "driver_")) and threading.get_ident() != pass_thread[0]:
                return fn(*a, **k)  # helper threads: not on the pass's critical path
            t, c = time.perf_counter(), time.thread_time()
            try:
                return fn(*a, **k)
            finally:
                lab = label
                if by_kind and a:  # per linear kind: _prepare(calls) / _finish(prep, ...)
                    calls = getattr(a[0], "calls", a[0])
                    lab = f"{label}.{calls[0].id.kind.value}" if calls else label
                e = timers.setdefault(lab, [0.0, 0.0, 0])
                e[0] += time.perf_counter() - t
                e[1] += time.thread_time() - c
                e[2] += 1

        setattr(obj, name, timed)

    # the per-pass Python around the native decode driver: mask leases, the sampled trips' noise statistics
    wrap(backend, "_trip_lease_for", "driver_leases")
    from pgw.engine import decode_native as _dn

    wrap(_dn.NativeDecode, "_sampled", "driver_noise_stats")
    wrap(_dn.NativeDecode, "_call", "driver_call")
    wrap(_dn.NativeDecode, "run", "driver_pass")
    from pgw.gateway.masks import WindowedReservation
    from pgw.maskstore.store import MaskReservation

    wrap(WindowedReservation, "trip_lease", "lease.window_trip_lease")
    wrap(WindowedReservation, "ensure", "lease.window_ensure")
    wrap(MaskReservation, "trip_lease", "lease.store_trip_lease")
    wrap(MaskReservation, "_new_lease_locked", "lease.new_lease")
    wrap(MaskReservation, "_compact_locked", "lease.check_vectors")
    wrap(MaskReservation, "_ahead_take_locked", "lease.ahead_take")
    wrap(MaskReservation, "_post_lease_locked", "lease.post")
    wrap(MaskReservation, "_settle_locked", "lease.settle")
    wrap(backend, "_prepare", "trip_prepare", True)
    wrap(backend, "_finish", "trip_finish", True)
    wrap(backend, "forward_local", "local_linears")
    wrap(backend.client, "compute_sync", "stub_service")
    wrap(model, "_logits", "lm_head")
    wrap(model, "forward_batch", "forward_total")
    wrap(sampling.Sampler, "sample", "sample")
    return timers


def _time_head(model: Any, logprobs: int, reps: int = 7) -> float:
    """Median ms of the LM head (one row) + sampling, on this model's head."""
    from pgw.engine.lm_head import lm_head_logits
    from pgw.engine.sampling import Sampler, SamplingParams

    head = model._head
    h = torch.randn(1, head.shape[1] if hasattr(head, "shape") else model.arch.hidden_size)
    sampler = Sampler(SamplingParams(temperature=0.0, logprobs=logprobs, max_tokens=1))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        logits = lm_head_logits(h, head)
        sampler.sample(logits[0], [])
        ts.append(time.perf_counter() - t)
    return 1e3 * sorted(ts)[len(ts) // 2]


def _time_masked_head(model: Any, res: Any, logprobs: int, reps: int = 9) -> float:
    """Median ms of one masked LM-head trip (one row, the stub service) + sampling."""
    from pgw.engine.backends import LinearCall
    from pgw.engine.sampling import Sampler, SamplingParams

    lid = model.head_mode.lid
    sampler = Sampler(SamplingParams(temperature=0.0, logprobs=logprobs, max_tokens=1))
    ts = []
    try:
        for _ in range(reps):
            h = torch.randn(1, model.arch.hidden_size)
            t = time.perf_counter()
            logits = model.backend.forward_many([LinearCall(lid, h, res)])[0]
            model.backend.join_checks()
            sampler.sample(logits[0], [])
            ts.append(time.perf_counter() - t)
    finally:
        res.close()
    return 1e3 * sorted(ts)[len(ts) // 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="0.5b", choices=sorted(PRESETS))
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--window-ahead", action="store_true", help="reserve the next window in the background")
    ap.add_argument("--laps", action="store_true",
                    help="the lap timer of pgw.engine.decode_profile (PGW_DECODE_PROFILE) over the timed runs: "
                         "every part of the wall time per pass, client and lane, in the result's 'laps'")
    ap.add_argument("--chunked", action="store_true",
                    help="the client library's incremental reservation: extensions are whole chunks of --window "
                         "slots and used-up parts are closed on a background thread, not on the token step")
    ap.add_argument("--prime", action="store_true", help="prime-field check segments (p31) + prime_check")
    ap.add_argument("--decrypt-ahead", action="store_true", help="PGW_TRIP_DECRYPT_AHEAD (W r chunks ahead)")
    ap.add_argument("--prompt-len", type=int, default=8, help="prompt tokens (prefill_ms: prompt pass + 1 token)")
    ap.add_argument("--context", type=int, default=0,
                    help="positions already in the KV cache when the request starts (a synthetic reused prefix; "
                         "needs --float-ops native): the decode passes attend over context + prompt + answer")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--local", default="attention", help="local_linears mode (off, attention, attention_down, all)")
    ap.add_argument("--float-threads", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--logprobs", type=int, default=0)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--masked-head", action="store_true",
                    help="LM head as a masked remote linear (pgw.engine.masked_head)")
    ap.add_argument("--float-ops", default="torch", choices=["torch", "native"])
    ap.add_argument("--wnorm-frac", type=float, default=0.0,
                    help="realistic weight-row norm for the zero synthetic weights (0.3 ~ Qwen2.5; 0 = true norm)")
    ap.add_argument("--service-delay-ms", type=float, default=0.0, help="stub round-trip latency (sleep, GIL free)")
    ap.add_argument("--spin-us", type=int, default=50, help="--lane-proc: the native channel's reply busy-poll (us)")
    ap.add_argument("--spin-auto-us", type=int, default=0,
                    help="--lane-proc: the native channel's adaptive reply spin, capped at this many us (0 = off)")
    ap.add_argument("--lane-proc", action="store_true",
                    help="the service as a lane stub server in a child process, reached over the native UDS channel "
                         "(LaneComputeClient; the stub's regular path stays the fallback)")
    ap.add_argument("--rows", type=int, default=1,
                    help="rows per decode pass (fixed-row speculation with a stand-in draft source whose drafts the "
                         "target rejects: one token per pass, the per-pass work of that many rows)")
    ap.add_argument("--spec-mode", default="chain", choices=["chain", "draft_head", "tree", "tree_chain"],
                    help="with --rows: a draft chain, a chain whose pass hands back the last hidden state "
                         "(speculation='draft_head'), or the engine's private token tree")
    ap.add_argument("--pass-gap-ms", type=float, default=0.0,
                    help="the client library's pass gap (spec_pass_gap_ms): a pass starts no earlier than this "
                         "after the previous one ended; reports pass_ms (time inside the passes)")
    ap.add_argument("--no-gap-prepare", action="store_true",
                    help="with --pass-gap-ms: do not prepare the next pass's mask leases inside the gap")
    ap.add_argument("--native-env", action="store_true",
                    help="the client library's native stack (pgw.sdk.engine.NATIVE_ENV), as its default")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--profile-prefill", action="store_true", help="with --profile: profile the prefill runs instead")
    ap.add_argument("--profile-dump", default=None, help="with --profile: write the pstats file here")
    ap.add_argument("--breakdown", action="store_true", help="per-stage wall and thread CPU per token")
    ap.add_argument("--profile-top", type=int, default=30)
    ap.add_argument("--profile-sort", default="tottime")
    ap.add_argument("--callees", nargs="*", default=[], help="with --profile: print the callees of these functions")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.native_env:
        from pgw.sdk.engine import apply_native_env

        apply_native_env(True)
    res = asyncio.run(run(args))
    print(json.dumps(res, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
