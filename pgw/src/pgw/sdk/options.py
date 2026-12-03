"""Options of the client library and the models it supports.

Every option has a default that needs no configuration. The defaults for a remote GPU provider are the
measured, exact stack of the 7B 28 tok/s run (STATUS.md, deploy/modal/README.md): every linear on the provider
(``local_linears = "off"``), native float ops, the native per-trip and decode drivers, the masked LM head
(when the provider serves it), the prime-field (p31) check, incremental mask reservations, exact conversation
prefix reuse, and the pks-v3 encrypted mask factory in low-priority background processes. Speculation (strict,
exact and draft-independent on the wire, but it multiplies the mask demand) is opt-in (``speculation``); modes that
are not proven exact and safe stay off.
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Literal

from pgw.core.cpus import available_cpus
from pgw.sdk.errors import UnsupportedModelError

__all__ = ["DEFAULT_MODEL", "MODEL_VARIANTS", "PREVIEW_ENV", "SUPPORTED_MODELS", "SDKOptions", "canonical_model",
           "check_variant_options", "default_mask_workers", "default_model", "preview_models"]

#: Models of this release (provider names). Anything else is refused with a clear message.
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen2.5-0.5b-instruct",
    "qwen2.5-1.5b-instruct",
    "qwen2.5-3b-instruct",
    "qwen2.5-7b-instruct",
)

#: ``SDKOptions.speculation`` values; the ones that run a local draft model; the ones a model variant runs with
#: (strict speculation on its hybrid fused schedule; the shipped draft heads are trained on the base models).
SPECULATION_MODES: tuple[str, ...] = ("off", "lookup", "draft_head", "draft", "tree", "engine")
DRAFT_MODEL_MODES: tuple[str, ...] = ("draft", "tree")
VARIANT_SPECULATION: tuple[str, ...] = ("off", "lookup", "draft", "tree")

#: Model **variants** of this release: ``{variant name: base model}``. A variant is the base model with some layers
#: converted to one provider trip by closed-form tables (``pgw.modelpack.variant``): fewer round trips per token,
#: slightly different answers than the base (measured agreement in its pin, :data:`pgw.sdk.provisioning.
#: PINNED_MODELS`). It is its own model: its own name, its own pinned fingerprint (bound to the base pack's), and
#: the answer's ``model`` field names it; the base stays selectable by its own name. A variant always runs the
#: fused schedule (selected automatically) and refuses what that path does not support (the draft head, the masked
#: LM head, prefix reuse, the weight-free factory). Only variants whose pin carries a fingerprint are supported.
MODEL_VARIANTS: dict[str, str] = {
    "qwen2.5-7b-instruct-fast": "qwen2.5-7b-instruct",
}

#: The model ``pgw setup`` sets up and the platform's quickstart shows when the service serves it: the 7B itself
#: (standard schedule, masks made on the customer's machine: it works out of the box).
DEFAULT_MODEL = "qwen2.5-7b-instruct"


def default_model(served: Sequence[str]) -> str | None:
    """The service's default model among ``served`` (names in the service's order): :data:`DEFAULT_MODEL` when
    served, else the first one that is not a variant, else the first one (``None``: nothing served). One rule for
    ``pgw setup`` without ``--model`` and for the platform's quickstart page."""
    if DEFAULT_MODEL in served:
        return DEFAULT_MODEL
    plain = [m for m in served if m not in MODEL_VARIANTS]
    return plain[0] if plain else (served[0] if served else None)


def variant_base(name: str) -> str | None:
    """The base model of a variant name (None: not a variant)."""
    return MODEL_VARIANTS.get(name)


def check_variant_options(options: Any, name: str) -> None:
    """Refuse the features a model variant does not run with (clear message; nothing starts).

    Raises:
        ConfigError: the draft head, the masked LM head forced on, prefix reuse forced on, the weight-free factory,
            a schedule other than fused / auto, the trip lane off, or the Python float ops.
    """
    from pgw.core.errors import ConfigError

    base = MODEL_VARIANTS.get(name)
    if base is None:
        return
    why = []
    if getattr(options, "speculation", "off") not in VARIANT_SPECULATION:
        why.append(f"speculation={getattr(options, 'speculation', 'off')!r} (the draft heads are trained on the "
                   "base models; use 'draft' or 'lookup')")
    if getattr(options, "masked_head", "auto") == "on":
        why.append("masked_head='on' (its LM head is folded into the last provider trip)")
    if getattr(options, "prefix_cache", "auto") is True:
        why.append("prefix_cache=True")
    if getattr(options, "factory_weights", "pack") != "pack":
        why.append("factory_weights='stream' (its masks need the int8 weights)")
    if getattr(options, "lane", "auto") != "auto":
        why.append("lane other than 'auto' (its trips ride the trip lane)")
    if getattr(options, "native", True) is False:
        why.append("native=False")
    if why:
        raise ConfigError(f"model {name!r} is a faster variant of {base!r} with slightly different answers; it does "
                          f"not combine with: {'; '.join(why)}. Use {base!r} for these features.",
                          details={"model": name, "base_model": base})


def _shipped_variants() -> tuple[str, ...]:
    from pgw.sdk.provisioning import PINNED_MODELS

    return tuple(v for v in MODEL_VARIANTS if (p := PINNED_MODELS.get(v)) is not None and p.fingerprint)


SUPPORTED_MODELS = SUPPORTED_MODELS + _shipped_variants()

#: Measurement-only PREVIEW of models that this release pins (``pgw.sdk.provisioning.PINNED_MODELS``, with a baked
#: fingerprint) but does not support: a comma list of model names, off (empty) by default. It is not a support
#: statement (sizing, defaults and docs are untested for these models); it exists so that the pinned 14B / 32B / 72B
#: models can be measured end to end. It relaxes no check: the provider's pack is verified against the baked pin
#: exactly as for a supported model, ``model_fingerprints`` cannot replace a preview model's pin, and a listed name
#: without a baked pin is refused.
PREVIEW_ENV = "PGW_SDK_PREVIEW_MODELS"


#: With a mask box and no explicit ``speculation``: the local draft model (llama.cpp GGUF when available, else the
#: pgw draft pack) verifying 4 rows per pass (offline at 7B: about 2.8-3.5 tokens per pass; 4 masks per pass).
MASK_BOX_SPECULATION = "draft"
MASK_BOX_SPEC_ROWS = 4

#: ``mask_scheme`` values (``"auto"``: :func:`resolve_mask_scheme`).
MASK_SCHEMES = ("auto", "plain", "pks-v3", "mlwe")
#: Plain (local) masks: steady-state segment slots and the ramp's first segment. Plain costs the same per slot at
#: any segment size (no 256-slot groups, no network), so small segments land often: a request waiting for masks is
#: served after a few seconds, and the stock grows while the gateway waits on its round trips.
PLAIN_SEGMENT_SLOTS = 128
PLAIN_FIRST_SEGMENT_SLOTS = 32
#: Encrypted schemes (pks-v3 / mlwe): per-request overheads favour large segments (pks-v3: whole 256-slot groups).
ENCRYPTED_SEGMENT_SLOTS = 1024
#: Niceness of the factory: plain uses idle cores at the lowest priority (the gateway always comes first); the
#: encrypted schemes keep the earlier default.
PLAIN_MASK_NICE = 19
ENCRYPTED_MASK_NICE = 10
#: The ready supply (``pgw sdk prepare``, :func:`starter_stock_slots`): one typical request, prompt + answer tokens.
TYPICAL_PROMPT_TOKENS = 256
TYPICAL_ANSWER_TOKENS = 256


def resolve_mask_scheme(scheme: str, factory_weights: str = "pack", fused: bool = False) -> str:
    """The mask scheme a model runs: an explicit ``mask_scheme`` as given; ``"auto"``:

    * standard schedule: ``"plain"`` (masks made on this machine from the fingerprint-checked public int8 weights: no
      provider, no network, no hint), except with ``factory_weights="stream"``, which keeps no int8 weights at rest
      and therefore needs ``"pks-v3"``;
    * fused schedule (model variants such as ``qwen2.5-7b-instruct-fast``, ``schedule="fused"``): ``"pks-v3"``, as
      before. Plain fused masks exist (``mask_scheme="plain"``: K56 pair masks from the shared fused tables). On a
      CPU with AMX they are int8 products on the tables themselves (7 per mask against 4 on the standard schedule, no
      float copy; ``benchmarks/results/fused-32b-20261201``); elsewhere the
      local K56 generator keeps float copies of every fused linear (6.4 GB peak at 0.5B, about 18x its int8 weights;
      beyond a laptop's memory at 7B) and made 3-7.5 slots/s at 0.5B on 3 cores, about 4-20x fewer than plain
      masks on the standard schedule (``benchmarks/plain_laptop_bench.py``)."""
    if scheme != "auto":
        return scheme
    return "pks-v3" if factory_weights == "stream" or fused else "plain"


def default_mask_threads(scheme: str, cpus: int | None = None, per_core: bool = False) -> int:
    """Threads of the factory: plain uses every core but one in one process (at the lowest priority, so the
    gateway is never slowed; ``per_core``: 1, the processes of :func:`default_mask_workers` have one thread each);
    the encrypted schemes 1 per worker."""
    if scheme != "plain" or per_core:
        return 1
    n = cpus if cpus is not None else (available_cpus() or 2)
    return max(1, min(16, n - 1))


def physical_cores() -> int:
    """Physical cores this process may use (its CPU set, scaled down by a container CPU quota); every CPU is its
    own core where the topology is not known."""
    cpus = available_cpus() or 2
    cores: list[tuple[int, ...]] = []
    with contextlib.suppress(Exception):  # sizing only: unknown topology means every CPU is a core
        from pgw.core.latency import cpu_cores

        cores = cpu_cores()
    logical = sum(len(c) for c in cores)
    if cores and logical:
        return max(1, min(len(cores), round(len(cores) * cpus / logical)))
    return max(1, cpus)


def starter_stock_slots(spec_rows: int = 1) -> int:
    """Mask slots of the ready supply: one typical request (:data:`TYPICAL_PROMPT_TOKENS` +
    :data:`TYPICAL_ANSWER_TOKENS`, ``spec_rows`` mask rows per answer token with speculation) plus a spare chunk."""
    return TYPICAL_PROMPT_TOKENS + TYPICAL_ANSWER_TOKENS * max(1, int(spec_rows)) + 16


def _model_key(name: str) -> str:
    return re.sub(r"^(qwen/)", "", name.strip().lower())


def preview_models(raw: str | None = None) -> tuple[str, ...]:
    """The preview models :data:`PREVIEW_ENV` (or ``raw``) enables: listed, pinned with a baked fingerprint and not
    already supported.

    Raises:
        UnsupportedModelError: a listed name has no baked pin.
    """
    from pgw.sdk.provisioning import PINNED_MODELS

    text = os.environ.get(PREVIEW_ENV, "") if raw is None else raw
    out: list[str] = []
    for item in text.split(","):
        n = _model_key(item)
        if not n or n in SUPPORTED_MODELS or n in out:
            continue
        pin = PINNED_MODELS.get(n)
        if pin is None or not pin.fingerprint:
            pinned = ", ".join(m for m, p in PINNED_MODELS.items() if p.fingerprint and m not in SUPPORTED_MODELS)
            raise UnsupportedModelError(
                f"{PREVIEW_ENV}: {item.strip()!r} has no baked pin in this release and cannot be previewed "
                f"(pinned preview candidates: {pinned or 'none'})", details={"model": item.strip()})
        out.append(n)
    return tuple(out)


def canonical_model(name: str) -> str:
    """``"Qwen/Qwen2.5-7B-Instruct"`` / ``"qwen2.5-7b-instruct"`` -> ``"qwen2.5-7b-instruct"``.

    A pinned model outside :data:`SUPPORTED_MODELS` is accepted only while :data:`PREVIEW_ENV` lists it
    (measurement-only preview, off by default: :func:`preview_models`).

    Raises:
        UnsupportedModelError: not one of :data:`SUPPORTED_MODELS` nor an enabled preview model.
    """
    if not isinstance(name, str) or not name.strip():
        raise UnsupportedModelError("model is required (supported: " + ", ".join(SUPPORTED_MODELS) + ")")
    n = _model_key(name)
    if n in SUPPORTED_MODELS:
        return n
    if os.environ.get(PREVIEW_ENV, "").strip() and n in preview_models():
        return n
    raise UnsupportedModelError(
        f"model {name!r} is not supported by this release of pgw (supported: {', '.join(SUPPORTED_MODELS)})",
        details={"model": name})


def default_mask_workers(cpus: int | None = None, scheme: str = "pks-v3", per_core: bool = False) -> int:
    """Background mask workers. Plain: 1 (with :func:`default_mask_threads` threads); with ``per_core`` (the
    ``mask_per_core`` option) one single-thread process per physical core but one (but two from 8 cores; ``cpus``:
    that many cores instead of this machine's; the client then lowers the number to what memory and the stock's
    disk carry: :func:`pgw.sdk.sizing.plain_layout`). The encrypted schemes: a quarter of the CPUs, at least 1, at
    most 8 (each at low priority)."""
    if scheme == "plain":
        if not per_core:
            return 1
        c = int(cpus) if cpus is not None else physical_cores()
        return max(1, min(64, c - (2 if c >= 8 else 1)))
    n = cpus if cpus is not None else (available_cpus() or 2)
    return max(1, min(8, n // 4))


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


@dataclass(frozen=True)
class SDKOptions:
    """Client options (all optional). Environment variables in brackets.

    Attributes:
        cache_dir: Cache root [``PGW_CACHE_DIR``] (default ``~/.cache/pgw``).
        state_dir: State root for the mask store's KEK and rollback counter [``PGW_STATE_DIR``].
        timeout_s: Budget of one request, queueing and mask wait included.
        max_retries: Retries of a request after a transport failure, only before any token was returned.
        ready_timeout_s: How long a first request may wait for enrollment, provisioning and connection.
        mask_scheme: [``PGW_MASK_SCHEME``] ``"auto"`` (default): ``"plain"`` on the standard schedule; ``"pks-v3"``
            on the fused schedule (model variants, ``schedule="fused"``) and with ``factory_weights="stream"``
            (:func:`resolve_mask_scheme`; ``status()`` shows the scheme each model's factory runs).
            ``"plain"``: masks made on this machine from the fingerprint-checked public int8 weights (``W8 r``; no
            provider involvement, no network, no hint build; CPU only, on idle cores). ``"pks-v3"`` (opt-in; the
            compact encrypted scheme, pending external review, used with the library's explicit acknowledgement:
            the provider computes ``W8 r`` on encrypted ``r``; about 13 MB of network per mask slot at 7B and a
            one-time hint) or ``"mlwe"`` (module-LWE; internal review only; large hint). With a mask box none runs
            (the box makes the masks) unless ``mask_box_fallback="local"`` starts the local factory.
        mask_workers: Factory worker processes per model [``PGW_MASK_WORKERS``] (default: plain 1; encrypted
            CPUs / 4, 1..8). Set alone for plain masks, the processes share the mask cores as threads. ``pgw
            setup`` and ``pgw sdk status`` say what runs and why.
        mask_threads: Threads per factory worker [``PGW_MASK_THREADS``] (default: plain every core for masks, at
            most 16; encrypted 1).
        mask_per_core: [``PGW_MASK_PER_CORE``] Plain masks from one single-thread process per mask core instead of
            one process with a thread per core (fewer processes when memory or the stock's disk carry fewer:
            :func:`pgw.sdk.sizing.plain_layout`). Fills an empty stock faster; off by default because on a
            32-vCPU client at 7B the twelve processes slowed the requests themselves (measured: the prompt pass of
            a 4,000-token prompt 215 s against 174 s, a short answer 8.6 against 18.5 tokens/s).
        mask_store_mbps: [``PGW_MASK_STORE_MBPS``] Megabytes per second the stock's disk takes: a plain factory
            never makes more masks than 90 % of it (it is rate-limited, and runs no more processes than that
            needs). ``None`` (default): what ``pgw setup`` measured on this machine (nothing is limited before a
            setup); ``0``: no limit.
        mask_nice: Niceness increment of the factory processes (default: plain 19, the lowest priority, so the
            gateway's own work always runs first; encrypted 10).
        mask_autoscale: [``PGW_MASK_AUTOSCALE``] ``True`` (default): when requests wait for masks, or consumption
            outruns production while the stock is low, for 20 s, the client gives its mask factory every CPU of this
            machine (and, with ``mask_assist="auto"``, may switch to provider-assisted masks); one log line says so
            and ``status()`` shows it (:mod:`pgw.sdk.sizing`). ``False``: the factory keeps its configured size.
        mask_yield: [``PGW_MASK_YIELD``: ``1`` / ``0``; unset or ``auto``: ``None``] Request-aware mask production
            (:mod:`pgw.sdk.maskyield`). While a request decodes, the mask factory pauses (between two weight chunks
            of the segment it is making) as long as the stock covers the running answers and the next request,
            runs on fewer threads at a rate just above consumption when it does not, and at full rate when a
            request waits for masks and in the gaps between requests. The same masks, the same checks; only when
            they are made changes. ``None`` (default, automatic): on only while the CPUs' idle states are held for
            this process (the same-zone profile's hold, or the ``pgw sdk hold-idle`` helper; looked at again every
            few seconds), because on a machine whose cores may sleep a paused factory lets them sleep and every
            reply then wakes one (measured: slower than not yielding). ``True``: always on. ``False``: the factory
            produces whenever its stock is below the mark, beside a decode too.
        mask_yield_reserve_slots: [``PGW_MASK_YIELD_RESERVE_SLOTS``] The stock kept for the next request before
            the factory pauses during a request (default: the largest entitlement of a recent request, i.e. its
            prompt plus ``max_tokens``; ``0``: pause whenever the running answers are covered).
        mask_assist: [``PGW_MASK_ASSIST``] ``"off"`` (default) or ``"auto"``: allow the client to switch a plain
            factory that cannot keep up, on every CPU, to provider-assisted ``pks-v3`` masks (the provider computes
            ``W8 r`` on encrypted ``r``; pending external review, see ``mask_scheme``). It switches only when the link
            measured by ``pgw setup`` is fast enough for at least 1.5 times the local supply. The provider never
            receives masks either way.
        mask_store_gb: Disk budget of the mask stock per model; sets the factory target [``PGW_MASK_STORE_GB``].
        mask_store_on_disk: [``PGW_MASK_STORE_ON_DISK``] ``False`` (default): the stock is kept within what memory
            leaves beside the model's files (a stock larger than that pushes them out of the page cache). ``True``
            (the managed endpoint): the stock is sized for long prompts and kept on disk. Without a
            ``mask_store_gb`` asked for it holds one request of the model's whole context (one slot per prompt or
            answer token; at most 320 GB, which is about half the context at 32B); with one, that budget, also
            when it is larger than what ``pgw setup`` sized. The disk limits it (90 % of what is free), memory does
            not: segments written beyond what memory holds are dropped from the page cache and read back from the
            volume when used (one more read of each such segment). Masks are made, stored, used once and erased
            as without it.
        mask_target_slots / mask_low_water_slots: Explicit stock target / refill threshold (slots; default low water:
            plain the target minus one segment, so the factory tops the stock up whenever a segment fits, idle or
            during an answer; encrypted half the target).
        mask_segment_slots: Slots per factory segment (default: plain 128 with a 32-slot first segment, encrypted
            1024; capped by the stock target; small: masks become usable sooner; pks-v3: rounded down to whole
            256-slot groups, and four groups per segment cost about 25 % less client CPU per mask slot than one).
            While the stock is low or a request waits for masks, segments are smaller (the ramp from the first
            segment size, and a waiting request's shortfall).
        mask_wait_s: How long a request waits for masks when the stock is empty before failing (back-pressure).
            During a model's first fill on a host (the factory still building its one-time setup and making
            progress) a request without an explicit ``timeout`` waits up to ``ready_timeout_s`` instead. While the
            factory is visibly making the segment a request waits for and expects it within the request's
            ``timeout_s``, the request waits for it (never beyond ``timeout_s`` or its deadline).
        factory_stall_s: [``PGW_FACTORY_STALL_S``] How long the background mask factory may make no progress
            because the provider cannot be reached (connection refused or reset, TLS failure, 5xx, timeouts; the
            library also checks the provider's ``/readyz``) or because its runs keep failing, before requests
            waiting for masks fail at once with ``APIConnectionError`` / ``NotReadyError`` naming the reason
            (default 120 s). The factory keeps retrying with back-off and resumes by itself when the provider is
            back. A long first-time setup that makes progress is never cut short by this.
        maskgen_stall_s: [``PGW_SDK_MASKGEN_STALL_S``] The maskgen watchdog (default 30 s; 0 turns it off): while
            the factory makes a segment it reads this key's own maskgen progress from the provider
            (``GET /pgw/v1/maskgen/status``); when one of its items has been running there this long without
            finishing (at least 4x the slowest recent item, and the provider's warm-up bound, 300 s, for the first
            item of a shape), the provider's mask generation counts as stalled (a wedged GPU) and requests waiting
            for masks fail at once with ``ProviderStalledError`` (an ``APIConnectionError``, retryable). Providers
            without the endpoint: off. The client's own work (encryption, the hint build) never counts.
        mask_admission: [``PGW_MASK_ADMISSION``] ``"entitled"`` (default): a request starts only when the mask
            stock covers the whole remaining prompt + ``max_tokens`` of every running request (a running answer
            never waits for masks; N concurrent requests need a stock of about N x (prompt + max_tokens) slots).
            ``"overcommit"`` (opt-in; the managed endpoint runs with it): a request starts when the stock covers
            its prompt and one chunk for every running request, and takes the masks of its answer as the factory
            makes them; an answer that finds
            the stock short waits for the factory (up to 30 s, then fails closed), so a burst slows every answer to
            the factory's rate instead of queueing new requests. Single use of masks is the same in both.
        factory: Run the background mask factory (``False``: consume existing stock only).
        lane: ``"auto"`` (the provider's TCP+TLS trip lane when offered, else the blocking WebSocket stream lane),
            ``"stream"`` or ``"off"`` (the async stream channel only).
        native: The native trip / decode drivers (the measured stack; exact). ``False``: the Python trip path.
            Process-wide (environment switches read when a model starts): the first client's choice applies.
        masked_head: ``"auto"`` (the int8 LM head as a masked linear when the provider serves it), ``"on"``
            (required), ``"off"``.
        prefix_cache: Exact KV prefix reuse (``research/reviews/prefix-cache.md``): the plaintext KV cache of
            finished requests stays in this process's RAM, and a later request whose prompt starts with the same
            tokens (a conversation's earlier turns, a shared system prompt) runs only the rest of its prompt: no
            round-trip rows and no masks for the cached tokens; answers and logprobs bit-identical. ``"auto"``
            (default): on only when the masked LM head is not used (as before); ``True``: on, with or without the
            masked head (opt-in: the provider then sees a shorter prompt pass for a request that hits the cache,
            i.e. *that* it continued an earlier prompt); ``False``: off.
        prefix_cache_mb: Memory budget of the stored KV caches per model and process (MiB, default 1024; least
            recently used entries are wiped first). Live requests' caches are not counted. ``"auto"`` (what
            ``pgw sdk serve`` uses when nothing is set): from this machine's memory and the model
            (:func:`pgw.sdk.prefix_cache.auto_budget_bytes`). A finished request whose KV state is larger than
            the budget is kept up to the tokens that fit.
        prefix_cache_ttl_s: A stored KV cache unused this long is wiped (default 600 s).
        prefix_cache_scope: Which requests may reuse each other's prefixes: ``"user"`` (default: the same OpenAI
            ``user``, so one application user's timing cannot reveal another's prompts) or ``"client"`` (every
            request of this client: a system prompt shared by all users is computed once).
        hint: How the pks-v3 hint is obtained on first use of a model [``PGW_HINT``] (``mask_scheme="pks-v3"`` only;
            other schemes build or fetch no hint): ``"auto"`` (default):
            ``"provider"`` on the fused schedule (model variants such as ``qwen2.5-7b-instruct-fast``, and
            ``schedule="fused"``), ``"local"`` on the standard schedule. ``"local"``: the background factory builds it
            from the fingerprint-checked public weights (one-time, about 10-16 CPU-minutes at 7B with AMX / AVX-512
            VNNI, 1.5-2 CPU-hours with AVX2 only, then cached). ``"provider"``: the provider computes the expensive
            part (``H = W8 A``) for seeds this process draws, and each linear is accepted only after a 2-adic
            Freivalds check against the same pinned weights (soundness 2^-41; ``research/reviews/
            pks-v3-provider-hint.md``); the client computes the rest. It saves the GEMM (most of the CPU on a small
            or AVX2-only machine) for bandwidth: ``H`` is streamed once, about 40 GB at 7B (never stored). A
            provider that cannot serve it fails the factory's start-up with a clear error (no silent fallback).
        factory_weights: Where the background factory's check material comes from [``PGW_FACTORY_WEIGHTS``].
            ``"pack"`` (default): the int8 weights (the factory pack: 6.5 / 31 / 70 GB at 7B / 32B / 72B) stay in the
            cache. ``"stream"`` (opt-in; ``mask_scheme="pks-v3"``): no int8 weights at rest. Each refill pass streams
            them from ``factory_weights_source``, checks every tensor against the pinned fingerprint, pre-draws the
            check material of the next ``check_stock_segments`` segments (plus private self-check sets) into a
            KEK-encrypted single-use stock and drops them: about 1 % more network than pks-v3 itself at 64
            segments per pass, a stock of 0.6 / 1.9 / 3.1 GB, and the factory pauses (requests wait, then fail
            closed) when the stock is empty and no source is reachable (``docs/sdk/scaling.md``).
        factory_weights_source: ``"provider"`` (default: the provider's provisioning endpoint) or ``"hf"`` (the
            pinned public checkpoint, packed per pass: needs its size in temporary disk)
            [``PGW_FACTORY_WEIGHTS_SOURCE``].
            Both are untrusted and checked in full.
        check_stock_segments: Segments of check material a pass pre-draws with ``factory_weights="stream"``
            (default 64; the next pass starts at a quarter) [``PGW_CHECK_STOCK_SEGMENTS``].
        model_fingerprints: Extra or replacement pack fingerprint pins ``{model: fingerprint}``. The library pins
            every supported model (``pgw.sdk.provisioning.PINNED_MODELS``) and refuses a provider serving another
            pack; set this only for a custom pack you have checked yourself.
        usage_reports: Send the provider a content-free record of each finished request (model, token counts,
            latency, status, whether every integrity check passed) for the developer console's request log. The
            provider already sees the same counts and timing in the masked traffic; never any content.
        max_concurrent: Requests generating at once per model.
        speculation: Strict speculative decoding [``PGW_SPECULATION``] (``"off"`` by default; with ``mask_box`` and no
            explicit choice ``"draft"`` with ``spec_rows=4``, see ``speculation_auto``). Every decode
            pass verifies a fixed ``spec_rows`` rows (the pending token, the drafts, masked filler rows), so one pass
            of ``4 x layers + 1`` round trips yields 1 to ``spec_rows`` tokens and the answer streams that many
            times faster on the round-trip-bound path. Bit-identical to plain decoding (the verifier keeps only
            tokens the target model itself samples). The provider's view stays independent of the drafts: fixed
            rows per pass, and after the answer the client runs dummy passes until the provider has seen exactly
            one pass per generated token (as without speculation); the next request of the same ``user`` waits
            for them. Costs: ``spec_rows`` mask slots per pass (the factory must make ``spec_rows`` times the
            masks) and ``spec_rows`` rows of provider work per trip. Drafts: ``"lookup"`` (prompt lookup: no
            weights, no model; strong when the answer copies the prompt or the conversation: code edits, RAG,
            summaries, rewrites; about 1.0-1.1 tokens per pass on open chat) or ``"draft_head"`` (a trained
            target-feature draft head: a few MB, one small CPU step per draft row, on this machine only; it
            drafts open chat too. The library ships a head per supported model, pinned by SHA-256
            (``pgw.sdk.draft_heads``); ``draft_head_path`` replaces it with your own file) or ``"draft"`` (a small
            draft model of the same tokenizer, Qwen2.5-0.5B-Instruct, run on this machine's CPU in plaintext on
            your own data: ``spec_rows - 1`` draft steps per pass; works on the fused schedule and on model
            variants. Its pack is derived once from the pinned public checkpoint and checked against the release
            pin (``pgw.sdk.draft_models``); the provider is not involved; ``draft_pack_path`` replaces it) or
            ``"tree"`` (the same draft model proposing a token tree: its top-2 at the first position, then greedy
            chains, ``spec_rows - 1`` nodes verified in one pass with tree attention on this machine; the longest
            path the target itself samples is kept; same fixed rows per pass, same exactness) or ``"engine"``
            (**recommended**: the speculation engine, ``pgw.engine.spec_engine``. Prompt lookup, the draft head
            and, with ``engine_draft_model``, the local draft model each propose candidates; they are ranked by
            estimated acceptance and every pass verifies the token tree of ``spec_rows - 1`` nodes with the
            highest estimate: a chain through a quoted span or a copied line, a wide first level where the next
            token is open. The shape stays on this machine: the provider gets ``spec_rows`` rows per pass as for
            any other mode, and this machine's work per pass depends on ``spec_rows`` only).
        engine_draft_model: With ``speculation="engine"``: also run the local draft model (as ``"draft"`` does:
            ``draft_engine`` / ``draft_pack_path``; ``spec_rows - 1`` draft steps per pass on this machine)
            [``PGW_ENGINE_DRAFT_MODEL``]. Default off: the head and the lookup cost about a millisecond per
            pass, the draft model tens of milliseconds.
        engine_draft_ahead: With ``engine_draft_model``: run the draft model's steps while the pass's round trips
            are in flight instead of between two passes (``pgw.engine.draft_ahead``) [``PGW_ENGINE_DRAFT_AHEAD``].
            During a pass the draft model continues its own chain past the tokens being verified; when the pass's
            tokens begin that chain, the next pass has the draft model's chain at no cost, otherwise the head and
            the lookup draft that pass alone. Nothing of the draft model runs between two passes, so the time
            between them does not depend on the text. Default off.
        spec_rows: Rows per verify pass with ``speculation`` (2-8; default 3: up to 2 drafts per pass).
        draft_head_path: Your own draft head file for ``speculation="draft_head"`` (default: the pinned head
            shipped for the model).
        draft_engine: How ``speculation="draft"`` / ``"tree"`` runs the draft model: ``"auto"`` (default) = the
            pinned Qwen2.5-0.5B-Instruct q8_0 GGUF on llama.cpp when ``llama-cpp-python`` is installed
            (``pip install "pgw-sdk[llamacpp]"``) and the GGUF is cached or can be fetched from its Hugging Face
            repository (checked against the pinned SHA-256), else the pgw (torch / native int8) draft pack, with
            a warning in the log naming why; ``"llamacpp"`` = the GGUF only (start-up fails with a clear error when
            it is unavailable); ``"torch"`` = the pgw draft pack only. Answers are the same either way.
        draft_pack_path: Your own draft model pack (a pgw pack directory of the target's tokenizer) for
            ``speculation="draft"`` / ``"tree"`` (default: the pinned Qwen2.5-0.5B-Instruct pack).
        row_provider_keys: Row split over several providers (``docs/sdk/row-split.md``) [``PGW_ROW_PROVIDER_KEYS``:
            the API keys of the further providers, comma-separated]. The provider of ``api_key`` and the provider
            of each of these keys each hold one slice of the output rows of every weight; every masked input goes
            to all of them at the same time and the replies are put together in row order: the same bytes one
            provider with the whole weights returns, so answers, masks and the integrity check are unchanged, and
            each provider sees exactly what a single provider sees. Each key carries its own provider's address
            and CA pin; this installation enrolls with each provider separately and never sends one provider's
            credentials to another. Standard schedule, plain masks. Default ``()``: one provider.
        lane_stripes: Carry each round trip's larger messages over this many TLS connections at once
            [``PGW_LANE_STRIPES``: ``on`` = 4, or 2 to 8]. Default 0: one connection. For networks that limit every
            single connection (a cloud network outside a placement group); used only when the provider offers it.
            Every connection is verified like the first (the pinned CA, your client certificate); the messages,
            their checks and the answers are unchanged, and how a message is cut depends on its length alone.
            Process-wide: it applies to the connections opened from then on, for every client of the process.
        spec_pass_gap_ms: With ``speculation``: the least time from the end of one pass to the start of the next
            (default 8 ms; 0 = off). The client work between passes (sampling, drafting, handing tokens to the
            application, and the application waking up when the answer is complete) differs a little between the
            answer's passes and the dummy passes after it; this floor hides it from the provider's view of pass
            timing (security review 2026-11, S20). It adds the floor minus the usual gap (a few ms) per pass.
            The wait is used: the next pass's client-only set-up (the mask leases of its trips) runs in it, on the
            pass's own thread (``pgw.sdk.engine.pace_passes``; ``PGW_SPEC_GAP_PREPARE=0`` leaves the wait idle).
            Nothing is sent by it, and the pass still starts no earlier than the floor.
        schedule: The masked linear schedule [``PGW_SCHEDULE``] (:mod:`pgw.sdk.schedule`): ``"standard"``
            (default: ``4 x layers + 1`` round trips per token, K32), ``"fused"`` (opt-in: ``2 x layers`` round
            trips per token, the LM head folded into the last trip, K56 values: 1.75x the bytes per element; for
            high-RTT links such as consumer devices on the internet) or ``"auto"`` (measure the link when the model
            starts and pick ``fused`` when it is served, the RTT is at least ``schedule_auto_rtt_ms`` and its
            estimated time per token is lower, bandwidth included). ``fused`` is a **different pinned reference**
            (its tokens and logprobs are not bit-identical to ``standard``), so the choice is fixed per model for
            the life of the client and never changes during an answer or a conversation; the decision and its
            measurements are in ``status()``. Pin ``"standard"`` or ``"fused"`` for one reference across restarts.
        schedule_auto_rtt_ms: ``auto``: the least measured RTT (ms) at which ``fused`` may be picked (default 3).
        schedule_auto_margin: ``auto``: ``fused`` must be estimated at least this fraction faster (default 0.1).
        routing: Region routing [``PGW_ROUTING``] (:mod:`pgw.sdk.directory`, docs/sdk/wan.md): ``"off"`` (default:
            the SDK key's provider URL only) or ``"signed"`` (opt-in: fetch the provider's signed endpoint directory,
            verify it with the pinned key, signature, expiry and version; probe the endpoints with payload-free TCP
            handshakes and use the nearest healthy one serving the model's fingerprint; move a model only between
            requests, never during an answer; fail over on a connection failure before the first token). Without a
            pinned directory key or a valid directory it uses the provider URL only. The mask stock is shared across
            endpoints of the same fingerprint (single use is the client's own ledger).
        routing_refresh_s: ``signed``: seconds between directory refreshes and probe rounds (default 300; a failure
            refreshes at once).
        log_level: Enable the library's structured (JSON) logs on stderr at this level [``PGW_SDK_LOG``]; ``None``
            = silent (records still reach handlers the application configures).
        shared_tables: Fused schedule: derive the public fused tables once into the model cache and memory-map them
            in the gateway and every mask-factory process (one copy in the page cache instead of one private copy per
            process; bit-identical). Default ``True``; ``False``: each process derives its own in memory (no disk).
        kv_cache: The client's KV cache: ``"exact"`` (default; the pinned float reference), ``"bf16"`` (opt-in:
            bfloat16 storage, 2x less memory, the native drivers kept: the pinned ``native-bf16kv`` formulation) or
            ``"int8"`` (opt-in: int8 in blocks of 32 with one float32 scale each (q8_0), 3.56x less memory; attention
            leaves the native decode driver). Both opt-ins change answers slightly: they are no longer bit-identical
            to the default reference. Only the client's own plaintext attention changes; masking and every check of
            the provider's results are untouched.
        mask_box: A customer mask box's pairing string [``PGW_MASK_BOX``; else the string ``pgw sdk join-mask-box``
            stored under the state directory; ``"off"``: none] (docs/sdk/mask-box.md). The masks then come from that
            customer-owned machine (``pgw maskbox serve``): this client pairs once (the box's certificate pinned by
            the string), pulls signed segments sealed to its own mask store, audits each one with randomness the box
            never sees (:mod:`pgw.maskbox.audit`) and runs **no** local mask factory (``mask_scheme`` is then
            unused). The box sees only masks; prompts, outputs and activations never leave this machine unmasked.
        mask_box_fallback: [``PGW_MASK_BOX_FALLBACK``] ``"none"`` (default): when the box cannot deliver (unreachable,
            pairing refused, quarantined after a failed audit, or it lacks the model) and the stock is empty, a
            request fails at once with a clear ``APIConnectionError``; ``"local"``: the local background factory
            (``mask_scheme``) starts instead and keeps running for the life of the client.
        mask_box_audit: [``PGW_MASK_BOX_AUDIT``] How much of every box segment is checked before import: ``"full"``
            (default: every slot's ``W r`` by a secret Freivalds vector, ``u W`` recomputed) or ``"sample"`` (two
            random chunks per linear; ``u W`` still recomputed).
    """

    cache_dir: Path | None = None
    state_dir: Path | None = None
    timeout_s: float = 600.0
    max_retries: int = 2
    ready_timeout_s: float = 1800.0
    mask_scheme: Literal["auto", "pks-v3", "mlwe", "plain"] = "auto"
    mask_workers: int | None = None
    mask_threads: int | None = None
    mask_store_mbps: float | None = None
    mask_per_core: bool = False
    mask_nice: int | None = None
    mask_autoscale: bool = True
    mask_yield: bool | None = None
    mask_yield_reserve_slots: int | None = None
    mask_assist: Literal["off", "auto"] = "off"
    mask_store_gb: float = 8.0
    mask_store_on_disk: bool = False
    mask_target_slots: int | None = None
    mask_low_water_slots: int | None = None
    mask_segment_slots: int | None = None
    mask_wait_s: float = 120.0
    factory_stall_s: float = 120.0
    maskgen_stall_s: float = 30.0
    mask_admission: Literal["entitled", "overcommit"] = "entitled"
    factory: bool = True
    lane: Literal["auto", "stream", "off"] = "auto"
    native: bool = True
    masked_head: Literal["auto", "on", "off"] = "auto"
    prefix_cache: bool | Literal["auto"] = "auto"
    prefix_cache_mb: float | Literal["auto"] = 1024.0
    prefix_cache_ttl_s: float = 600.0
    prefix_cache_scope: Literal["user", "client"] = "user"
    hint: Literal["auto", "local", "provider"] = "auto"
    factory_weights: Literal["pack", "stream"] = "pack"
    factory_weights_source: Literal["provider", "hf"] = "provider"
    check_stock_segments: int = 64
    model_fingerprints: dict[str, str] = field(default_factory=dict)
    usage_reports: bool = True
    max_concurrent: int = 8
    speculation: Literal["off", "lookup", "draft_head", "draft", "tree", "engine"] = "off"
    spec_rows: int = 3
    engine_draft_model: bool = False
    engine_draft_ahead: bool = False
    draft_head_path: Path | None = None
    draft_pack_path: Path | None = None
    draft_engine: Literal["auto", "llamacpp", "torch"] = "auto"
    spec_pass_gap_ms: float = 8.0
    lane_stripes: int = 0
    row_provider_keys: tuple[str, ...] = field(default=(), repr=False)
    log_level: str | None = None
    schedule: Literal["standard", "fused", "auto"] = "standard"
    schedule_auto_rtt_ms: float = 3.0
    schedule_auto_margin: float = 0.1
    routing: Literal["off", "signed"] = "off"
    routing_refresh_s: float = 300.0
    shared_tables: bool = True
    kv_cache: Literal["exact", "bf16", "int8"] = "exact"
    mask_box: str | None = field(default=None, repr=False)  # a pairing string holds a secret
    mask_box_fallback: Literal["none", "local"] = "none"
    mask_box_audit: Literal["full", "sample"] = "full"
    #: set by :meth:`from_env`: ``speculation`` was not chosen by the user and the mask box turned it on (a model
    #: that is itself the draft model then runs without it; a missing draft model turns it off with a log line)
    speculation_auto: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: Any) -> SDKOptions:
        """Defaults, then ``PGW_*`` environment variables, then ``overrides`` (unknown names raise TypeError)."""
        known = {f.name for f in fields(cls)}
        bad = sorted(set(overrides) - known)
        if bad:
            raise TypeError(f"unknown pgw client option(s): {', '.join(bad)}")
        base: dict[str, Any] = {}
        scheme = os.environ.get("PGW_MASK_SCHEME", "").strip()
        if scheme:
            base["mask_scheme"] = scheme
        w = _env_int("PGW_MASK_WORKERS", None)
        if w is not None:
            base["mask_workers"] = w
        t = _env_int("PGW_MASK_THREADS", None)
        if t is not None:
            base["mask_threads"] = t
        per_core = os.environ.get("PGW_MASK_PER_CORE", "").strip().lower()
        if per_core:
            base["mask_per_core"] = per_core in ("1", "true", "yes", "on")
        mbps = os.environ.get("PGW_MASK_STORE_MBPS", "").strip()
        if mbps:
            base["mask_store_mbps"] = float(mbps)
        base["mask_store_gb"] = _env_float("PGW_MASK_STORE_GB", cls.mask_store_gb)
        on_disk = os.environ.get("PGW_MASK_STORE_ON_DISK", "").strip().lower()
        if on_disk:
            base["mask_store_on_disk"] = on_disk in ("1", "true", "yes", "on")
        hint = os.environ.get("PGW_HINT", "").strip()
        if hint:
            base["hint"] = hint
        fw = os.environ.get("PGW_FACTORY_WEIGHTS", "").strip()
        if fw:
            base["factory_weights"] = fw
        fws = os.environ.get("PGW_FACTORY_WEIGHTS_SOURCE", "").strip()
        if fws:
            base["factory_weights_source"] = fws
        cs = _env_int("PGW_CHECK_STOCK_SEGMENTS", None)
        if cs is not None:
            base["check_stock_segments"] = cs
        stall = os.environ.get("PGW_FACTORY_STALL_S", "").strip()
        if stall:
            base["factory_stall_s"] = float(stall)
        mstall = os.environ.get("PGW_SDK_MASKGEN_STALL_S", "").strip()
        if mstall:
            base["maskgen_stall_s"] = float(mstall)
        adm = os.environ.get("PGW_MASK_ADMISSION", "").strip()
        if adm:
            base["mask_admission"] = adm
        spec = os.environ.get("PGW_SPECULATION", "").strip()
        if spec:
            base["speculation"] = spec
        edm = os.environ.get("PGW_ENGINE_DRAFT_MODEL", "").strip().lower()
        if edm:
            base["engine_draft_model"] = edm in ("1", "true", "yes", "on")
        eda = os.environ.get("PGW_ENGINE_DRAFT_AHEAD", "").strip().lower()
        if eda:
            base["engine_draft_ahead"] = eda in ("1", "true", "yes", "on")
        sch = os.environ.get("PGW_SCHEDULE", "").strip()
        if sch:
            base["schedule"] = sch
        if os.environ.get("PGW_LANE_STRIPES", "").strip():
            from pgw.wire.service_lane import lane_stripes_from_env

            base["lane_stripes"] = lane_stripes_from_env()
        rpk = os.environ.get("PGW_ROW_PROVIDER_KEYS", "").strip()
        if rpk:
            base["row_provider_keys"] = tuple(k.strip() for k in rpk.replace(";", ",").split(",") if k.strip())
        rt = os.environ.get("PGW_ROUTING", "").strip()
        if rt:
            base["routing"] = rt
        lvl = os.environ.get("PGW_SDK_LOG", "").strip()
        if lvl:
            base["log_level"] = lvl
        box = os.environ.get("PGW_MASK_BOX", "").strip()
        if not box and overrides.get("mask_box") is None:
            from pgw.sdk.cache import default_state_dir
            from pgw.sdk.maskbox import joined_mask_box

            sd = overrides.get("state_dir")
            box = joined_mask_box(Path(sd).expanduser() if sd is not None else default_state_dir()) or ""
        if box:
            base["mask_box"] = box
        fb = os.environ.get("PGW_MASK_BOX_FALLBACK", "").strip()
        if fb:
            base["mask_box_fallback"] = fb
        aud = os.environ.get("PGW_MASK_BOX_AUDIT", "").strip()
        if aud:
            base["mask_box_audit"] = aud
        auto = os.environ.get("PGW_MASK_AUTOSCALE", "").strip().lower()
        if auto:
            base["mask_autoscale"] = auto not in ("0", "false", "off", "no")
        yld = os.environ.get("PGW_MASK_YIELD", "").strip().lower()
        if yld and yld != "auto":
            base["mask_yield"] = yld not in ("0", "false", "off", "no")
        res = _env_int("PGW_MASK_YIELD_RESERVE_SLOTS", None)
        if res is not None:
            base["mask_yield_reserve_slots"] = res
        # the prefix cache's own memory and lifetime (whether it is on is prefix_cache, never an env default):
        # a long document's KV state is large (about 115 KB per token at 7B)
        pmb = os.environ.get("PGW_PREFIX_CACHE_MB", "").strip()
        if pmb:
            base["prefix_cache_mb"] = "auto" if pmb.lower() == "auto" else float(pmb)
        pttl = os.environ.get("PGW_PREFIX_CACHE_TTL_S", "").strip()
        if pttl:
            base["prefix_cache_ttl_s"] = float(pttl)
        assist = os.environ.get("PGW_MASK_ASSIST", "").strip()
        if assist:
            base["mask_assist"] = assist
        base.update({k: v for k, v in overrides.items() if v is not None})
        if str(base.get("mask_box") or "").strip().lower() in ("off", "none", "0", "false"):
            base["mask_box"] = None
        if base.get("mask_box") and "speculation" not in base:
            # masks come from the box: speculation (several rows per pass) is on unless the user chose otherwise
            base.update(speculation=MASK_BOX_SPECULATION, speculation_auto=True)
            base.setdefault("spec_rows", MASK_BOX_SPEC_ROWS)
        # the engine's draft settings from the environment apply only to the engine: a client created with another
        # speculation mode in the same process (and explicit options) must not fail on them
        if base.get("speculation", cls.speculation) != "engine":
            for k in ("engine_draft_model", "engine_draft_ahead"):
                if overrides.get(k) is None:
                    base.pop(k, None)
        elif not base.get("engine_draft_model") and overrides.get("engine_draft_ahead") is None:
            base.pop("engine_draft_ahead", None)
        opts = cls(**base)
        opts.validate()
        return opts

    def validate(self) -> None:
        """Raise ``ValueError`` on an invalid combination."""
        if self.mask_admission not in ("entitled", "overcommit"):
            raise ValueError("mask_admission must be 'entitled' or 'overcommit'")
        if self.mask_assist not in ("off", "auto"):
            raise ValueError("mask_assist must be 'off' or 'auto'")
        if self.mask_scheme not in MASK_SCHEMES:
            raise ValueError("mask_scheme must be 'auto', 'plain', 'pks-v3' or 'mlwe'")
        if self.lane not in ("auto", "stream", "off"):
            raise ValueError("lane must be 'auto', 'stream' or 'off'")
        if self.prefix_cache not in (True, False, "auto"):
            raise ValueError("prefix_cache must be True, False or 'auto'")
        if self.prefix_cache_mb != "auto" and not (
                isinstance(self.prefix_cache_mb, (int, float)) and not isinstance(self.prefix_cache_mb, bool)
                and 1.0 <= float(self.prefix_cache_mb) <= float(1 << 20)):
            raise ValueError("prefix_cache_mb must be between 1 and 1048576, or 'auto'")
        if not 1.0 <= float(self.prefix_cache_ttl_s) <= 7 * 86400.0:
            raise ValueError("prefix_cache_ttl_s must be between 1 and 604800 seconds")
        if self.prefix_cache_scope not in ("user", "client"):
            raise ValueError("prefix_cache_scope must be 'user' or 'client'")
        if self.hint not in ("auto", "local", "provider"):
            raise ValueError("hint must be 'auto', 'local' or 'provider'")
        if self.factory_weights not in ("pack", "stream"):
            raise ValueError("factory_weights must be 'pack' or 'stream'")
        if self.factory_weights_source not in ("provider", "hf"):
            raise ValueError("factory_weights_source must be 'provider' or 'hf'")
        if self.factory_weights == "stream" and self.scheme != "pks-v3":
            raise ValueError("factory_weights='stream' needs mask_scheme='pks-v3' or 'auto' (the masks themselves "
                             "need the int8 weights otherwise)")
        if not 2 <= int(self.check_stock_segments) <= 4096:
            raise ValueError("check_stock_segments must be between 2 and 4096")
        preview = preview_models() if os.environ.get(PREVIEW_ENV, "").strip() else ()
        for m, fp in (self.model_fingerprints or {}).items():
            if not isinstance(fp, str) or not re.fullmatch(r"[0-9a-f]{64}", fp.lower()):
                raise ValueError(f"model_fingerprints[{m!r}] must be 64 hex digits")
            if _model_key(str(m)) in preview:
                raise ValueError(f"model_fingerprints[{m!r}]: a preview model ({PREVIEW_ENV}) is verified against "
                                 "its baked pin only")
        if self.masked_head not in ("auto", "on", "off"):
            raise ValueError("masked_head must be 'auto', 'on' or 'off'")
        if self.mask_workers is not None and not 1 <= self.mask_workers <= 64:
            raise ValueError("mask_workers must be between 1 and 64")
        if self.mask_nice is not None and not 0 <= self.mask_nice <= 19:
            raise ValueError("mask_nice must be between 0 and 19")
        if self.mask_threads is not None and not 1 <= self.mask_threads <= 256:
            raise ValueError("mask_threads must be between 1 and 256")
        if self.mask_store_mbps is not None and not 0 <= self.mask_store_mbps <= 1e6:
            raise ValueError("mask_store_mbps must be 0 (no limit) or the disk's megabytes per second")
        if self.mask_segment_slots is not None and not 16 <= self.mask_segment_slots <= 1 << 20:
            raise ValueError("mask_segment_slots must be between 16 and 1048576")
        if self.speculation not in SPECULATION_MODES:
            raise ValueError("speculation must be one of " + ", ".join(repr(m) for m in SPECULATION_MODES))
        if not 2 <= int(self.spec_rows) <= 8:
            raise ValueError("spec_rows must be between 2 and 8")
        if self.draft_head_path is not None and self.speculation not in ("draft_head", "engine"):
            raise ValueError("draft_head_path is used only with speculation='draft_head' or 'engine'")
        if self.engine_draft_model and self.speculation != "engine":
            raise ValueError("engine_draft_model is used only with speculation='engine'")
        if self.engine_draft_ahead and not self.engine_draft_model:
            raise ValueError("engine_draft_ahead needs engine_draft_model (with speculation='engine')")
        if self.speculation == "tree" and int(self.spec_rows) < 3:
            raise ValueError("speculation='tree' needs spec_rows >= 3 (a tree of at least 2 draft nodes)")
        if self.draft_engine not in ("auto", "llamacpp", "torch"):
            raise ValueError("draft_engine must be 'auto', 'llamacpp' or 'torch'")
        if self.draft_engine == "llamacpp" and self.draft_pack_path is not None:
            raise ValueError("draft_pack_path is a pgw pack: use draft_engine='torch' or 'auto' with it")
        if self.draft_pack_path is not None and self.speculation not in DRAFT_MODEL_MODES and not (
                self.speculation == "engine" and self.engine_draft_model):
            raise ValueError("draft_pack_path is used only with speculation='draft' or 'tree' (or 'engine' with "
                             "engine_draft_model)")
        if isinstance(self.lane_stripes, bool) or not 0 <= int(self.lane_stripes) <= 8:
            raise ValueError("lane_stripes must be between 0 and 8 (0 or 1: one connection)")
        if isinstance(self.row_provider_keys, str) or len(tuple(self.row_provider_keys)) > 15:
            raise ValueError("row_provider_keys is a tuple of at most 15 API keys (one per further provider)")
        if self.row_provider_keys:
            if self.schedule != "standard":
                raise ValueError("row_provider_keys (a row split over several providers) needs schedule='standard'")
            if self.mask_scheme not in ("auto", "plain"):
                raise ValueError("row_provider_keys (a row split over several providers) needs mask_scheme='plain': "
                                 "a provider holding a slice of the weights does not generate masks")
        if not 0.0 <= float(self.spec_pass_gap_ms) <= 1000.0:
            raise ValueError("spec_pass_gap_ms must be between 0 and 1000")
        if not 1.0 <= float(self.factory_stall_s) <= 86400.0:
            raise ValueError("factory_stall_s must be between 1 and 86400 seconds")
        if not (float(self.maskgen_stall_s) == 0.0 or 1.0 <= float(self.maskgen_stall_s) <= 86400.0):
            raise ValueError("maskgen_stall_s must be 0 (off) or between 1 and 86400 seconds")
        if self.schedule not in ("standard", "fused", "auto"):
            raise ValueError("schedule must be 'standard', 'fused' or 'auto'")
        if self.schedule != "standard":
            if self.prefix_cache is True:
                raise ValueError("prefix_cache=True is not combined with schedule='fused' / 'auto' yet")
            if self.factory_weights == "stream":
                raise ValueError("schedule='fused' / 'auto' needs factory_weights='pack' (the K56 masks need W8)")
            if self.lane != "auto":
                raise ValueError("schedule='fused' / 'auto' needs lane='auto' (its pair items ride the trip lane)")
            if self.masked_head == "off":
                raise ValueError("schedule='fused' / 'auto' folds the LM head into the last trip on the provider: "
                                 "masked_head='off' contradicts it")
            if not self.native:
                raise ValueError("schedule='fused' / 'auto' runs on the native float ops (native=True)")
        if not 0.0 <= float(self.schedule_auto_rtt_ms) <= 10000.0 or not 0.0 <= float(self.schedule_auto_margin) < 1:
            raise ValueError("schedule_auto_rtt_ms must be in [0, 10000] and schedule_auto_margin in [0, 1)")
        if self.routing not in ("off", "signed"):
            raise ValueError("routing must be 'off' or 'signed'")
        if not 10.0 <= float(self.routing_refresh_s) <= 86400.0:
            raise ValueError("routing_refresh_s must be between 10 and 86400 seconds")
        if self.kv_cache not in ("exact", "bf16", "int8"):
            raise ValueError("kv_cache must be 'exact', 'bf16' or 'int8'")
        if self.kv_cache == "int8" and self.speculation == "engine":
            raise ValueError("kv_cache='int8' has no token-tree attention: use speculation='draft_head', 'draft' or "
                             "'lookup' with it, or kv_cache='exact' / 'bf16'")
        if self.mask_box is not None:
            from pgw.core.errors import ConfigError
            from pgw.maskbox.common import PairingString

            try:
                PairingString.parse(self.mask_box)
            except ConfigError as exc:
                raise ValueError(f"mask_box: {exc.message}") from None
            if self.factory_weights == "stream":
                raise ValueError("mask_box: every box segment is audited against the int8 weights, which "
                                 "factory_weights='stream' does not keep; use factory_weights='pack'")
        if self.mask_box_fallback not in ("none", "local"):
            raise ValueError("mask_box_fallback must be 'none' or 'local'")
        if self.mask_box_audit not in ("full", "sample"):
            raise ValueError("mask_box_audit must be 'full' or 'sample'")
        if self.timeout_s <= 0 or self.mask_wait_s < 0 or self.max_retries < 0 or self.max_concurrent < 1:
            raise ValueError("timeouts must be positive and max_concurrent >= 1")

    def with_(self, **kw: Any) -> SDKOptions:
        """A copy with some options replaced."""
        return replace(self, **kw)

    def scheme_for(self, fused: bool = False) -> str:
        """The mask scheme of a model on the standard (``fused=False``) or the fused schedule
        (:func:`resolve_mask_scheme`)."""
        return resolve_mask_scheme(self.mask_scheme, self.factory_weights, fused)

    @property
    def scheme(self) -> str:
        """The mask scheme on the standard schedule (``mask_scheme`` with ``"auto"`` resolved)."""
        return self.scheme_for(False)

    def workers_for(self, scheme: str) -> int:
        """Factory worker processes for ``scheme``."""
        return self.mask_workers if self.mask_workers is not None else default_mask_workers(
            scheme=scheme, per_core=self.mask_per_core)

    def threads_for(self, scheme: str) -> int:
        """Threads per factory worker for ``scheme``."""
        return self.mask_threads if self.mask_threads is not None else default_mask_threads(
            scheme, per_core=self.mask_per_core)

    def nice_for(self, scheme: str) -> int:
        """Niceness increment of the factory processes for ``scheme``."""
        if self.mask_nice is not None:
            return self.mask_nice
        return PLAIN_MASK_NICE if scheme == "plain" else ENCRYPTED_MASK_NICE

    def segment_slots_for(self, scheme: str) -> int:
        """Steady-state segment slots for ``scheme`` (before the cap by the stock target)."""
        if self.mask_segment_slots is not None:
            return self.mask_segment_slots
        return PLAIN_SEGMENT_SLOTS if scheme == "plain" else ENCRYPTED_SEGMENT_SLOTS

    @staticmethod
    def first_segment_slots_for(scheme: str) -> int:
        """The ramp's first segment (a new or drained stock serves after it): plain 32, encrypted 64."""
        return PLAIN_FIRST_SEGMENT_SLOTS if scheme == "plain" else 64

    @property
    def workers(self) -> int:
        """Effective factory workers per model (standard schedule)."""
        return self.workers_for(self.scheme)

    @property
    def threads(self) -> int:
        """Effective threads per factory worker (standard schedule)."""
        return self.threads_for(self.scheme)

    @property
    def nice(self) -> int:
        """Effective niceness increment of the factory processes (standard schedule)."""
        return self.nice_for(self.scheme)

    @property
    def segment_slots(self) -> int:
        """Effective steady-state segment slots (standard schedule)."""
        return self.segment_slots_for(self.scheme)

    @property
    def first_segment_slots(self) -> int:
        """The ramp's first segment (standard schedule)."""
        return self.first_segment_slots_for(self.scheme)
