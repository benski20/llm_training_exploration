#!/opt/pgw/bin/python
"""Plain masks against provider-assisted masks (``pks-v3``) on a real provider + client pair: is a long prompt
with an empty mask stock served faster when the provider computes ``W8 r`` on encrypted masks?

    PGW_API_KEY=... he_masks_bench.py --model qwen2.5-7b-instruct --schemes plain,pks-v3,plain:8:2 \
        --prompt-tokens 4000 --answer-tokens 256 --rate-seconds 150 --out results/he-masks

``--schemes`` is a list of configurations ``scheme[:workers[:threads]]`` (``plain:8:2``: plain masks from 8 factory
processes of 2 threads each; without the numbers, the library's own choice for this machine: for ``plain`` one
process with a thread per mask core; ``plain:percore`` is the ``mask_per_core`` option, a single-thread process per
mask core; ``plain:1:1`` one single-thread process, the base line).
For each configuration, in its own cache
and state directory (so its stock starts empty; the model is provisioned once per configuration),
one process per configuration (``--one-scheme``; the native switches and the engine are process-wide):

1. ``prepare``: ``pgw.sdk.prepare.prepare(model, stock_slots=0)``: enrollment, the packs and, with pks-v3, the
   one-time hint. Seconds and bytes; no masks are made.
2. ``cold``: a new client and at once one streamed greedy request of ``--prompt-tokens`` prompt tokens and
   ``--answer-tokens`` answer tokens (``ignore_eos``, log-probabilities, no speculation, no prefix cache: one mask
   slot per token). Recorded: the stock at the start (0), seconds to the first token (the wait for the prompt's
   masks plus the prompt pass), seconds in all, answer tokens per second over the whole request and over the decode,
   the slots the request used, and over the request the client's CPU seconds (whole box, ``/proc/stat``) and the
   bytes of its network interfaces each way (``/proc/net/dev``: the trips' and, with pks-v3, the masks').
   ``phases`` splits the time to the first token (``status()`` sampled twice a second while the request runs, and
   the engine's own clock of the wait): ``start_s`` (the model is loaded, the prompt encoded), ``mask_wait_s`` (the
   request waits for its masks: the factory's start and the fill), ``prefill_s`` (the prompt pass: its trips, the
   client's and the GPU's work) and ``decode_s``; the stock's growth while it waited (``fill_slots_per_s``), the
   factory layouts seen (a change is a restart by the run-time scaler), the seconds the factory spent in each
   mode of the request-aware production per phase, and the decode's tokens/s by quarter of the answer.
3. ``rate``: the same client, idle, for ``--rate-seconds``: the stock sampled every second, slots/s between its
   first and last growth step (as ``mask_rate.py``), CPU seconds and network bytes per slot made. (After the cold
   request the stock is close to its target: a short window. The idle rate over a long one is stage 6.)
4. ``long_warm``: the long request again, now with its masks in stock (the same phases: no wait, so its time to
   the first token is the prompt pass alone, and its decode runs beside a factory that refills the stock). Its
   answer must equal the cold one bit for bit.
5. ``busy``: at once a short answer (``--short-tokens``) while the factory refills what 4 took: tokens/s beside
   a filling factory, with the modes it was in.
6. ``refill``: idle until the stock is full again (at most ``--rate-seconds``): slots/s over that fill.
7. ``short``: a warm short answer against the full stock, the factory at rest.

The stock target is set explicitly (``mask_target_slots`` = ``--target-slots``, default the long request rounded up
to whole 1024-slot segments): a target derived from ``mask_store_gb`` is capped by what the machine's memory holds
beside the model's files, and a request entitled to more slots than the stock can hold is refused at once.

At the end the answers of the schemes are compared token by token and log-probability by log-probability: the
masks' origin must not change a bit of the answer. Exit code 1 when they differ or a stage failed.

Results: ``<out>/results.json`` (written after every stage), ``<out>/<scheme>.json``. The key is read from
``PGW_API_KEY`` and never printed. ``--preview``: as ``sdk_bench.py``.

CPU smoke test (a local CPU provider serving ``--local-pack``, a provider pack directory; numbers say nothing about
a GPU)::

    PYTHONPATH=src:. python deploy/aws/he_masks_bench.py --local-pack /path/to/pack --prompt-tokens 40 \
        --answer-tokens 8 --rate-seconds 20 --out /dev/shm/he-smoke
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCHEMES = ("plain", "pks-v3")
#: Filler of the long prompt: plain prose, repeated; cut to the token count with the pack's tokenizer when present.
PARAGRAPH = ("The harbour office keeps a ledger of every ship that enters the bay. Each line gives the name of the "
             "vessel, the port it left, the cargo it carries and the hour it tied up. Clerks copy the ledger every "
             "evening and send one copy inland by the night train. ")
QUESTION = "\n\nIn two sentences, say what the text above describes."


def parse_config(label: str) -> tuple[str, int, int]:
    """``scheme[:workers[:threads]]`` -> ``(scheme, workers, threads)`` (0: the library's default)."""
    parts = label.split(":")
    if parts == ["plain", "percore"]:
        return "plain", -1, 0
    if parts[0] not in SCHEMES or len(parts) > 3:
        raise SystemExit(f"--schemes: {label!r} is not scheme[:workers[:threads]] with a scheme of {SCHEMES}")
    try:
        nums = [int(x) for x in parts[1:]]
    except ValueError:
        raise SystemExit(f"--schemes: {label!r}: workers and threads are integers") from None
    if any(n < 1 for n in nums):
        raise SystemExit(f"--schemes: {label!r}: workers and threads start at 1")
    return parts[0], (nums[0] if nums else 0), (nums[1] if len(nums) > 1 else 0)


def slug(label: str) -> str:
    return label.replace("-", "").replace(":", "_")


def log(*a: Any) -> None:
    print(f"[he-masks {time.strftime('%H:%M:%S')}]", *a, flush=True)


def cpu_seconds() -> float:
    """Busy CPU seconds of the whole box (user + nice + system + irq + softirq + steal)."""
    f = [float(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return (f[0] + f[1] + f[2] + f[5] + f[6] + f[7]) / os.sysconf("SC_CLK_TCK")


def net_bytes(loopback: bool) -> tuple[int, int]:
    """``(received, sent)`` bytes over the network interfaces (the loopback only with a local provider)."""
    rx = tx = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, _, rest = line.partition(":")
        if (name.strip() == "lo") != loopback:
            continue
        f = rest.split()
        rx, tx = rx + int(f[0]), tx + int(f[8])
    return rx, tx


class Meter:
    def __init__(self, loopback: bool):
        self.loopback = loopback
        self.t, self.cpu, (self.rx, self.tx) = time.monotonic(), cpu_seconds(), net_bytes(loopback)

    def read(self) -> dict[str, float]:
        rx, tx = net_bytes(self.loopback)
        return {"seconds": round(time.monotonic() - self.t, 2), "cpu_s": round(cpu_seconds() - self.cpu, 2),
                "net_down_mb": round((rx - self.rx) / 1e6, 1), "net_up_mb": round((tx - self.tx) / 1e6, 1)}


def long_prompt(tokens: int, tokenizer_json: Path | None) -> tuple[str, str]:
    """A user message of about ``tokens`` prompt tokens (chat template included) and how it was sized."""
    reps = max(1, tokens // 40)
    text = PARAGRAPH * reps
    how = "about 1.3 tokens per word (no tokenizer found)"
    if tokenizer_json is not None:
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tokenizer_json))
            per = len(tok.encode(PARAGRAPH).ids)
            text = PARAGRAPH * (tokens // per + 2)
            enc = tok.encode(text)
            keep = max(8, tokens - len(tok.encode(QUESTION).ids) - 30)  # 30: the chat template's own tokens
            text = text[:enc.offsets[min(keep, len(enc.ids)) - 1][1]]
            how = "cut with the pack's tokenizer"
        except Exception as exc:  # the request's usage reports the real count either way
            how = f"tokenizer not usable ({type(exc).__name__}): about 1.3 tokens per word"
            text = PARAGRAPH * max(1, int(tokens / 53))
    else:
        text = PARAGRAPH * max(1, int(tokens / 53))
    return text + QUESTION, how


#: Parts of a request's result left out of the log line (they are in the result file).
QUIET = ("supply", "timeline", "mem_timeline")


def meminfo() -> dict[str, int]:
    """MiB of ``MemAvailable``, ``Cached``, ``Dirty`` and ``Writeback`` (``/proc/meminfo``; ``{}`` elsewhere): the
    mask stock lives in the page cache, so a prompt pass that reads masks the cache no longer holds reads the disk."""
    out: dict[str, int] = {}
    with contextlib.suppress(Exception):
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("MemAvailable", "Cached", "Dirty", "Writeback"):
                out[k] = int(v.split()[0]) // 1024
    return out


def proc_io() -> dict[str, int]:
    """Bytes this process (the client: the prompt pass and its mask reads) fetched from and sent to storage
    (``/proc/self/io`` ``read_bytes`` / ``write_bytes``: page-cache hits do not count; ``{}`` elsewhere)."""
    out: dict[str, int] = {}
    with contextlib.suppress(Exception):
        for line in Path("/proc/self/io").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("read_bytes", "write_bytes"):
                out[k] = int(v)
    return out


def mask_reads() -> list[float]:
    """``[seconds, bytes, calls]`` of this process's ``W r`` reads so far (``pgw.maskstore.store.READ_STATS``)."""
    with contextlib.suppress(Exception):
        from pgw.maskstore import store as _store

        return [float(x) for x in _store.READ_STATS]
    return [0.0, 0.0, 0.0]


class Timeline:
    """``status()`` of the model sampled every ``period`` seconds in a thread while a request runs: rows of
    ``[seconds, state, requests waiting for masks, stock, production mode, its thread budget, factory workers,
    factory threads]`` (counts and names only)."""

    def __init__(self, c: Any, model: str, period: float = 0.5):
        self.c, self.model, self.period = c, model, period
        self.rows: list[list[Any]] = []
        #: ``[seconds, MemAvailable, Cached, Dirty, Writeback]`` in MiB, every tenth sample
        self.mem: list[list[Any]] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Timeline:
        self.t0 = time.monotonic()
        self._th.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._th.join(timeout=10)

    def _run(self) -> None:
        n = 0
        while not self._stop.is_set():
            t = time.monotonic() - self.t0
            if n % 10 == 0:
                m = meminfo()
                if m:
                    self.mem.append([round(t, 1), m.get("MemAvailable"), m.get("Cached"), m.get("Dirty"),
                                     m.get("Writeback")])
            n += 1
            with contextlib.suppress(Exception):
                st = self.c.status()["models"].get(self.model) or {}
                y = st.get("mask_yield") if isinstance(st.get("mask_yield"), dict) else {}
                f = st.get("factory") if isinstance(st.get("factory"), dict) else {}
                self.rows.append([round(t, 2), st.get("state"), int(st.get("requests_waiting_for_masks") or 0),
                                  st.get("masks_available"), y.get("mode"), y.get("threads"), f.get("workers"),
                                  f.get("threads")])
            self._stop.wait(self.period)


def phases(rows: list[list[Any]], r: dict[str, Any], wait: dict[str, Any] | None, times: list[float]
           ) -> dict[str, Any]:
    """Where a request's time went (see the module docstring, stage 2). ``wait``: the engine's ``last_mask_wait``
    read after the request; ``times``: seconds of every answer token since the request began."""
    ttft, total = r.get("ttft_s"), float(r["seconds"])
    out: dict[str, Any] = {"samples": len(rows)}
    if ttft is None:
        return out
    waited = [x for x in rows if x[2] > 0]
    mask_wait = float(wait["seconds"]) if isinstance(wait, dict) and wait.get("seconds") is not None else (
        waited[-1][0] - waited[0][0] if waited else 0.0)
    ready = next((x[0] for x in rows if x[1] == "ready"), 0.0)
    start = waited[0][0] if waited else min(float(ready), float(ttft))
    start = max(0.0, min(start, float(ttft) - mask_wait))
    out.update(start_s=round(start, 2), mask_wait_s=round(mask_wait, 2), waited=bool(waited),
               prefill_s=round(float(ttft) - start - mask_wait, 2), decode_s=round(total - float(ttft), 2))
    grow = [(x[0], int(x[3])) for i, x in enumerate(waited) if x[3] is not None and (
        i == 0 or waited[i - 1][3] is None or int(x[3]) > int(waited[i - 1][3]))]
    if len(grow) >= 2 and grow[-1][0] > grow[0][0]:
        out["fill_slots_per_s"] = round((grow[-1][1] - grow[0][1]) / (grow[-1][0] - grow[0][0]), 2)
        out["first_masks_after_s"] = next((round(t - start, 2) for t, n in grow if n > 0), None)
        out["stock_when_admitted"] = grow[-1][1]
    lay: list[list[Any]] = []
    for x in rows:
        if x[6] is not None and (not lay or lay[-1][1:] != [x[6], x[7]]):
            lay.append([x[0], x[6], x[7]])
    out["factory_layouts"] = lay  # more than one: the run-time scaler restarted the factory at that second
    t_admit = start + mask_wait
    modes: dict[str, dict[str, float]] = {}
    for a, b in itertools.pairwise(rows):
        ph = ("start" if a[0] < start else "mask_wait" if a[0] < t_admit else "prefill" if a[0] < float(ttft)
              else "decode")
        m = modes.setdefault(ph, {})
        key = f"{a[4] or 'none'}" + (f":{a[5]}" if a[5] is not None and a[4] in ("slow", "full", "decode") else "")
        m[key] = round(m.get(key, 0.0) + (b[0] - a[0]), 2)
    out["factory_mode_seconds"] = modes
    if len(times) >= 8:
        q = len(times) // 4
        out["decode_tokens_per_s_by_quarter"] = [
            round((min(len(times), (i + 1) * q) - 1 - i * q) / (times[min(len(times), (i + 1) * q) - 1] - times[i * q]),
                  2) for i in range(4) if times[min(len(times), (i + 1) * q) - 1] > times[i * q]]
    return out


def timed(c: Any, model: str, content: str, tokens: int, timeout: float) -> dict[str, Any]:
    """:func:`stream` with its timeline and phases."""
    io0, rd0 = proc_io(), mask_reads()
    with Timeline(c, model) as tl:
        r = stream(c, model, content, tokens, timeout)
    io1, rd1 = proc_io(), mask_reads()
    # where the request's masks came from: storage reads of this process (page-cache hits are not counted), the
    # wall time and bytes of its W r reads, and the machine's memory while it ran (MiB, every 5 s)
    r["io"] = {"storage_read_mb": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 2**20, 1),
               "storage_write_mb": round((io1.get("write_bytes", 0) - io0.get("write_bytes", 0)) / 2**20, 1),
               "mask_read_s": round(rd1[0] - rd0[0], 2), "mask_read_mb": round((rd1[1] - rd0[1]) / 2**20, 1),
               "mask_read_calls": int(rd1[2] - rd0[2]),
               "mem_available_min_mb": min((m[1] for m in tl.mem if m[1] is not None), default=None),
               "dirty_max_mb": max((m[3] for m in tl.mem if m[3] is not None), default=None)}
    r["mem_timeline"] = tl.mem
    wait = None
    with contextlib.suppress(Exception):
        wait = c.status()["models"][model].get("last_mask_wait")
    r["phases"] = phases(tl.rows, r, wait, r.pop("token_times"))
    r["timeline"] = tl.rows
    return r


def digest(content: str, lp: list[tuple[str, float]], usage: dict[str, Any] | None = None) -> dict[str, Any]:
    """SHA-256 digests of a request and its answer, for comparing separate jobs: the prompt's text, the answer's
    tokens in order, and the tokens with their log-probabilities (each float in its exact hex form)."""
    import hashlib

    def h(parts: Any) -> str:
        d = hashlib.sha256()
        for part in parts:
            b = part.encode()
            d.update(len(b).to_bytes(8, "little") + b)
        return d.hexdigest()

    return {"prompt_sha256": h([content]), "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0),
            "answer_tokens": len(lp), "answer_tokens_sha256": h(t for t, _ in lp),
            "answer_logprobs_sha256": h(f"{t}\x00{float(x).hex()}" for t, x in lp)}


def stream(c: Any, model: str, content: str, tokens: int, timeout: float) -> dict[str, Any]:
    t0 = time.monotonic()
    times: list[float] = []
    lp: list[tuple[str, float]] = []
    usage: dict[str, Any] = {}
    for ch in c.chat.completions.create(model=model, messages=[{"role": "user", "content": content}], stream=True,
                                        temperature=0, max_tokens=tokens, logprobs=True, timeout=timeout,
                                        stream_options={"include_usage": True}, extra_body={"ignore_eos": True}):
        if ch.choices and ch.choices[0].logprobs:
            times.append(time.monotonic())
            lp += [(x.token, x.logprob) for x in ch.choices[0].logprobs.content]
        if getattr(ch, "usage", None) is not None:
            usage = ch.usage.to_dict() if hasattr(ch.usage, "to_dict") else dict(ch.usage)
    total = time.monotonic() - t0
    ttft = times[0] - t0 if times else None
    out: dict[str, Any] = {"answer_tokens": len(lp), "usage": usage, "seconds": round(total, 2),
                           "ttft_s": round(ttft, 2) if ttft is not None else None,
                           "tokens_per_s_whole_request": round(len(lp) / total, 3) if total > 0 else None, "lp": lp,
                           "token_times": [round(t - t0, 3) for t in times]}
    if len(times) > 1:
        out["decode_tokens_per_s"] = round((len(times) - 1) / (times[-1] - times[0]), 2)
    return out


def stock(c: Any, model: str) -> int:
    with contextlib.suppress(Exception):
        return int(c.status()["models"][model].get("masks_available") or 0)
    return 0


def supply(c: Any, model: str) -> dict[str, Any]:
    """The factory's own account (scheme, workers, threads, rates) from ``status()``; no keys or paths."""
    with contextlib.suppress(Exception):
        st = c.status()["models"][model]
        out = {k: v for k, v in st.items() if k in ("mask_supply", "mask_scheme", "schedule", "ring", "masked_head")}
        f = st.get("factory")
        if isinstance(f, dict):
            out["factory"] = {k: f.get(k) for k in ("scheme", "workers", "threads", "phase", "halted",
                                                    "provider_integrity_failures", "consecutive_failures")}
        return out
    return {}


def prompt_pass(c: Any, model: str) -> dict[str, Any]:
    """Where the last prompt pass spent its time on this client (``PGW_PREFILL_PROFILE=1``, set by this script:
    wall milliseconds of masking, checking, the float work and the waits for the provider; client-local timings,
    nothing of it is sent) and which channel carried its trips (lane calls, multi calls, fallbacks by reason)."""
    with contextlib.suppress(Exception):
        rt = c._engine.models[model].runtime
        out: dict[str, Any] = {"prompt_lane": int(getattr(rt.model, "pipeline_lane", 0) or 0),
                               "prefill_chunk_rows": int(getattr(rt.model, "prefill_chunk_rows", 0) or 0),
                               "pipeline_blocks": int(getattr(rt.model, "pipeline_blocks", 0) or 0),
                               "prompt_stream": bool(getattr(rt.settings, "mask_prompt_stream", False)),
                               "chunk_on_demand": bool(getattr(rt.model, "prefill_chunk_demand", False)),
                               "prompt_stream_slots": int(getattr(rt, "prompt_stream_taken", 0) or 0),
                               "check_split": int(getattr(rt.backend, "prompt_check_split", 0) or 0),
                               # threads that work on the blocks of a prompt trip side by side (0: one
                               # block after the other); with it the profile's prepare_ms and finish_ms are
                               # sums over those threads, so compare pass_ms
                               "prompt_block_threads": int(getattr(rt.model, "prompt_block_threads", 0) or 0),
                               # seconds chunk reservations waited for the mask factory (cumulative; ahead
                               # reservations wait in the background, so an upper bound of what the pass lost)
                               "prompt_stream_wait_s": round(float(getattr(rt, "prompt_stream_wait_s", 0.0)), 2),
                               "prompt_stream_waits": int(getattr(rt, "prompt_stream_waits", 0) or 0)}
        with contextlib.suppress(Exception):
            from pgw.core import native as _native

            m = rt.model
            kvh = int(m.num_kv_heads)
            out["attn_prompt_threads"] = int(_native.fast.attn_prompt_threads(
                int(out["prefill_chunk_rows"]) or 256, 4096, int(m.num_heads), kvh, int(m.head_dim)))
            out["attn_rowblock"] = os.environ.get("PGW_ATTN_ROWBLOCK", "") != "0"
            out["pool_workers_env"] = os.environ.get("PGW_POOL_WORKERS")
        with contextlib.suppress(Exception):
            y = c.status()["models"][model].get("mask_yield") or {}
            out["prompt_follow"] = y.get("prompt_follow")
        with contextlib.suppress(Exception):
            from pgw.maskstore import store as _store

            out["mask_read_threads"] = int(_store._read_threads())
        prof = getattr(rt.model, "prefill_profile", None)
        if isinstance(prof, dict):
            out["profile"] = {k: prof.get(k) for k in ("last", "last_open_ms", "last_timings_ms", "passes")}
        ls = getattr(rt.client, "lane_stats", None)
        if ls is not None:
            out["lane"] = {"trips": ls.trips, "multi_trips": ls.multi_trips, "bytes_sent": ls.bytes_sent,
                           "fallbacks": ls.fallbacks, "fallback_reasons": dict(ls.fallback_reasons)}
        return out
    return {}


def run_scheme(args: argparse.Namespace) -> int:
    label = args.one_scheme
    scheme, workers, threads = parse_config(label)
    out = Path(args.out)
    res: dict[str, Any] = {"config": label, "scheme": scheme, "target_slots": args.target_slots,
                           "mask_workers": "per core" if workers == -1 else workers or "default",
                           "mask_threads": threads or "default", "model": args.model, "host_cpus": os.cpu_count(),
                           "errors": []}

    def save() -> None:
        (out / f"{slug(label)}.json").write_text(json.dumps(res, indent=1, default=str))

    from pgw import OpenAI
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.prepare import prepare

    root = Path(args.cache) / slug(label)
    kw: dict[str, Any] = {"cache_dir": root / "c", "state_dir": root / "s", "mask_scheme": scheme,
                          "mask_target_slots": args.target_slots, "timeout_s": args.timeout,
                          "mask_wait_s": args.timeout,
                          "ready_timeout_s": args.timeout, "speculation": "off", "prefix_cache": False}
    if workers == -1:
        kw["mask_per_core"] = True
    elif workers:
        kw["mask_workers"] = workers
    if threads:
        kw["mask_threads"] = threads
    for item in args.opt:  # applied to every configuration alike
        name, _, raw = item.partition("=")
        try:
            kw[name.strip()] = json.loads(raw)
        except ValueError:
            kw[name.strip()] = raw
    if args.fingerprint:  # the local smoke test: the pack served by the local provider instead of the baked pin
        kw["model_fingerprints"] = {args.model: args.fingerprint}
    key = os.environ["PGW_API_KEY"]
    loop = bool(args.fingerprint)
    c = None
    os.environ.setdefault("PGW_PREFILL_PROFILE", "1")  # client-local timings of the prompt pass (prompt_pass)
    try:
        log(f"{label}: prepare (packs" + (", hint)" if scheme == "pks-v3" else ")"))
        m = Meter(loop)
        prep = prepare(args.model, api_key=key, options=SDKOptions.from_env(**kw), stock_slots=0,
                       progress=lambda s: log(f"{label}: {s}") if args.verbose else None)
        res["prepare"] = {**m.read(), **{k: v for k, v in prep.items() if k.endswith("_bytes") or k in (
            "seconds", "mask_scheme", "masked_head", "source", "stock_slots")}}
        save()
        tj = next(iter(sorted((root / "c").rglob("tokenizer.json"))), None)
        content, how = long_prompt(args.prompt_tokens, tj)
        c = OpenAI(api_key=key, **kw)
        s0 = stock(c, args.model)
        log(f"{label}: cold request, {args.prompt_tokens} prompt + {args.answer_tokens} answer tokens, stock {s0}")
        m = Meter(loop)
        r = timed(c, args.model, content, args.answer_tokens, args.timeout)
        cold_lp = r.pop("lp")
        used = int(r["usage"].get("prompt_tokens") or 0) + r["answer_tokens"]
        res["cold"] = {**r, **m.read(), "stock_before": s0, "stock_after": stock(c, args.model), "slots_used": used,
                       "prompt_sized": how, "supply": supply(c, args.model),
                       "prompt_pass": prompt_pass(c, args.model), "digest": digest(content, cold_lp, r["usage"])}
        if r["ttft_s"]:
            # the prompt's slots were made (and the prompt pass run) before the first token
            res["cold"]["prompt_slots_per_s_until_first_token"] = round(
                int(r["usage"].get("prompt_tokens") or 0) / r["ttft_s"], 2)
        log(f"{label}: cold {json.dumps({k: v for k, v in res['cold'].items() if k not in QUIET})}")
        save()

        log(f"{label}: idle supply for {args.rate_seconds:.0f} s")
        m = Meter(loop)
        t0, n0, last = time.monotonic(), stock(c, args.model), -1
        steps: list[tuple[float, int]] = []
        last = n0
        while time.monotonic() - t0 < args.rate_seconds:
            time.sleep(1.0)
            n = stock(c, args.model)
            if n > last:
                steps.append((round(time.monotonic() - t0, 1), n))
            last = n
            if n >= args.target_slots:  # the stock is full: the rest of the window would only dilute CPU per slot
                break
        rate: dict[str, Any] = {**m.read(), "stock_start": n0, "stock_end": last, "steps": steps,
                                "supply": supply(c, args.model)}
        if len(steps) >= 2 and steps[-1][0] > steps[0][0]:
            rate["slots_per_s"] = round((steps[-1][1] - steps[0][1]) / (steps[-1][0] - steps[0][0]), 2)
        if last > n0:
            made = last - n0
            rate.update(cpu_s_per_slot=round(rate["cpu_s"] / made, 4),
                        net_up_mb_per_slot=round(rate["net_up_mb"] / made, 2),
                        net_down_mb_per_slot=round(rate["net_down_mb"] / made, 2))
        res["rate"] = rate
        log(f"{label}: rate {json.dumps({k: v for k, v in rate.items() if k not in ('steps', 'supply')})}")
        save()

        short_q = "Write a short paragraph about why the sky is blue."
        if not args.no_warm:
            # the long request again, its masks in stock: the prompt pass alone, and a decode beside a refill
            t0 = time.monotonic()
            while stock(c, args.model) < used + 16 and time.monotonic() - t0 < args.rate_seconds:
                time.sleep(1.0)
            s0 = stock(c, args.model)
            log(f"{label}: the long request again, stock {s0}")
            m = Meter(loop)
            r = timed(c, args.model, content, args.answer_tokens, args.timeout)
            warm_lp = r.pop("lp")
            res["long_warm"] = {**r, **m.read(), "stock_before": s0, "stock_after": stock(c, args.model),
                                "same_answer_as_cold": warm_lp == cold_lp,
                                "prompt_pass": prompt_pass(c, args.model),
                                "digest": digest(content, warm_lp, r["usage"])}
            if warm_lp != cold_lp:
                res["errors"].append("the long request's second answer differs from its first")
            log(f"{label}: long_warm {json.dumps({k: v for k, v in res['long_warm'].items() if k not in QUIET})}")
            save()
            # a short answer while the factory refills what the long request took
            s0 = stock(c, args.model)
            r = timed(c, args.model, short_q, args.short_tokens, args.timeout)
            busy_lp = r.pop("lp")
            res["busy"] = {**r, "stock_before": s0, "stock_after": stock(c, args.model),
                           "target_slots": args.target_slots}
            log(f"{label}: busy {json.dumps({k: v for k, v in res['busy'].items() if k not in QUIET})}")
            save()
            # idle until the stock is full again: the fill rate over a long window
            m = Meter(loop)
            t0, n0 = time.monotonic(), stock(c, args.model)
            steps, last = [], n0
            while time.monotonic() - t0 < args.rate_seconds:
                time.sleep(1.0)
                n = stock(c, args.model)
                if n > last:
                    steps.append((round(time.monotonic() - t0, 1), n))
                last = n
                if n >= args.target_slots:
                    break
            refill: dict[str, Any] = {**m.read(), "stock_start": n0, "stock_end": last, "steps": steps,
                                      "supply": supply(c, args.model)}
            if len(steps) >= 2 and steps[-1][0] > steps[0][0]:
                refill["slots_per_s"] = round((steps[-1][1] - steps[0][1]) / (steps[-1][0] - steps[0][0]), 2)
            if last > n0:
                refill["cpu_s_per_slot"] = round(refill["cpu_s"] / (last - n0), 4)
            res["refill"] = refill
            log(f"{label}: refill {json.dumps({k: v for k, v in refill.items() if k not in ('steps', 'supply')})}")
            save()
            time.sleep(3.0)  # the factory comes to rest
        r = timed(c, args.model, short_q, args.short_tokens, args.timeout)
        short_lp = r.pop("lp")
        res["short"] = r
        if not args.no_warm and busy_lp != short_lp:
            res["errors"].append("the short answer beside a filling factory differs from the one at rest")
        res["short_digest"] = digest(short_q, short_lp, r["usage"])
        res["answers"] = {"cold": cold_lp, "short": short_lp}
        save()
    except Exception as exc:
        res["errors"].append(f"{type(exc).__name__}: {str(exc)[:500]}")
        log(f"{label}: FAILED {res['errors'][-1]}")
        save()
        return 1
    finally:
        if c is not None:
            with contextlib.suppress(Exception):
                c.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen2.5-7b-instruct")
    ap.add_argument("--schemes", default="plain,pks-v3",
                    help="comma list of scheme[:workers[:threads]] (plain, pks-v3, plain:8:2, pks-v3:16)")
    ap.add_argument("--prompt-tokens", type=int, default=4000)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--short-tokens", type=int, default=32)
    ap.add_argument("--rate-seconds", type=float, default=150.0)
    ap.add_argument("--target-slots", type=int, default=0,
                    help="mask stock target per configuration (0: prompt + answer tokens rounded up to whole "
                         "1024-slot segments; 7B: 6.2 MB per slot on disk, 5,120 slots = 31.7 GB)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per request, mask wait included")
    ap.add_argument("--cache", default=None, help="root of the per-scheme caches (default <out>/cache)")
    ap.add_argument("--keep-stores", action="store_true", help="keep each scheme's cache (default: removed after it)")
    ap.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE",
                    help="one more SDKOptions field for every configuration (JSON value or text), e.g. "
                         "mask_segment_slots=256 or masked_head=off; repeatable")
    ap.add_argument("--no-warm", action="store_true",
                    help="skip stages 4 to 6 (the long request again, the short answer beside a filling factory, "
                         "the refill)")
    ap.add_argument("--preview", action="store_true", help="as sdk_bench.py: a pinned model not supported yet")
    ap.add_argument("--local-pack", default=None, help="CPU smoke test: serve this provider pack locally")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--one-scheme", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--fingerprint", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.cache = args.cache or str(Path(args.out) / "cache")
    need = args.prompt_tokens + args.answer_tokens + 16
    if not args.target_slots:
        args.target_slots = -(-need // 1024) * 1024
    # a streamed prompt pass (mask_admission=overcommit, PGW_PROMPT_STREAM not 0) takes its masks chunk by chunk:
    # the stock need not hold the request
    streamed = (any(o.replace(" ", "") in ("mask_admission=overcommit", 'mask_admission="overcommit"')
                    for o in args.opt) or os.environ.get("PGW_MASK_ADMISSION", "") == "overcommit") and (
        os.environ.get("PGW_PROMPT_STREAM", "").strip().lower() not in ("0", "false", "no", "off"))
    if args.target_slots < need and not streamed:
        raise SystemExit(f"--target-slots {args.target_slots} cannot hold the long request ({need} slots)")
    if args.preview:
        from pgw.sdk.options import PREVIEW_ENV

        os.environ[PREVIEW_ENV] = args.model
    if args.one_scheme:
        return run_scheme(args)
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    for s in schemes:
        parse_config(s)
    if len({slug(s) for s in schemes}) != len(schemes):
        raise SystemExit("--schemes: a configuration is listed twice")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prov = None
    tmp = None
    extra: list[str] = []
    if args.local_pack:
        import tempfile

        from tests.sdk.conftest import make_pki, start_provider

        from pgw.modelpack import ModelPack

        with ModelPack.open(Path(args.local_pack)) as p:
            fp, name = p.fingerprint, p.name
        args.model = name
        tmp = tempfile.TemporaryDirectory(prefix="he-masks-prov-", dir=str(out))
        r = Path(tmp.name)
        for sub in ("pki", "provider"):
            (r / sub).mkdir()
        prov = start_provider(r / "provider", Path(args.local_pack), make_pki(r / "pki"),
                              extra_env={"OMP_NUM_THREADS": str(max(1, (os.cpu_count() or 2) - 1)),
                                         # a CPU provider keeps switched hints in host memory (default 8 GB)
                                         "PGW_SERVICE_PKS_CACHE_GB": os.environ.get("HE_BENCH_PKS_CACHE_GB", "2")})
        os.environ["PGW_API_KEY"] = prov.new_key()
        extra = ["--fingerprint", fp, "--model", name]
    if not os.environ.get("PGW_API_KEY"):
        raise SystemExit("PGW_API_KEY is not set")
    R: dict[str, Any] = {"model": args.model, "host_cpus": os.cpu_count(), "started": time.time(), "schemes": {},
                         "args": {k: v for k, v in vars(args).items() if k not in ("one_scheme", "fingerprint")},
                         "local_cpu_provider": bool(args.local_pack), "errors": []}
    answers: dict[str, Any] = {}
    try:
        for s in schemes:
            cmd = [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:]),
                   "--one-scheme", s, "--cache", args.cache, *extra]
            rc = subprocess.run(cmd, check=False).returncode  # noqa: S603
            f = out / f"{slug(s)}.json"
            d = json.loads(f.read_text()) if f.exists() else {"errors": ["no result file"]}
            answers[s] = d.pop("answers", None)
            R["schemes"][s] = d
            if rc or d.get("errors"):
                R["errors"].append(f"{s}: rc {rc}: {'; '.join(d.get('errors') or [])}")
            f.write_text(json.dumps(d, indent=1, default=str))  # without the answers' text
            if not args.keep_stores:
                import shutil

                shutil.rmtree(Path(args.cache) / slug(s), ignore_errors=True)
            (out / "results.json").write_text(json.dumps(R, indent=1, default=str))
        have = [s for s in schemes if answers.get(s)]
        ident: dict[str, Any] = {"schemes": have}
        if len(have) >= 2:
            a = answers[have[0]]
            for s in have[1:]:
                for part in ("cold", "short"):
                    ident[f"{part}:{have[0]}={s}"] = bool(a[part]) and a[part] == answers[s][part]
                    ident[f"{part}_tokens"] = len(a[part])
            ident["bit_identical"] = all(v for k, v in ident.items() if "=" in k)
            if not ident["bit_identical"]:
                R["errors"].append("the answers differ between the mask schemes")
        else:
            ident["bit_identical"] = None
        # for comparing separate jobs (one configuration each): the digests of each configuration's answers
        ident["digests"] = {s: {"cold": (R["schemes"][s].get("cold") or {}).get("digest"),
                                "short": R["schemes"][s].get("short_digest")} for s in R["schemes"]}
        R["identity"] = ident
        log(f"identity: {json.dumps(ident)}")
    finally:
        R["finished"] = time.time()
        (out / "results.json").write_text(json.dumps(R, indent=1, default=str))
        if prov is not None:
            from tests.sdk.conftest import stop_provider

            stop_provider(prov)
        if tmp is not None:
            tmp.cleanup()
    log(f"results in {out / 'results.json'}")
    return 0 if not R["errors"] else 1


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    sys.exit(main())
