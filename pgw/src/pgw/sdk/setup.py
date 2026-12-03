"""``pgw setup``: from an API key and a model name to a machine that is ready for the first call.

Six steps, one line each (:func:`run_setup`), and after the link one line on the first-use setup time of the chosen
model, from measurements (:mod:`pgw.sdk.firstuse`):

1. the machine (CPUs and their int8 kernel, memory, free disk);
2. the link to the provider the key names (round-trip time; throughput when the provider offers the probe);
3. the model's public data (downloaded and verified against the pinned fingerprint; resumable);
4. the mask plan (:func:`pgw.sdk.sizing.plan_masks`: method, workers, threads, stock), saved for later clients;
5. the initial mask stock;
6. the expected sustained tokens/s for this machine and link, and the code to copy.

By default it says this in a few plain lines and one verdict (``say``); the numbered lines with every machine detail
go to ``detail`` (``pgw setup --verbose``), together with four checks: where the machine is relative to the provider
(from the measured round trip), its CPUs against what the masks need, the CPU idle states, and the performance
profile chosen from the link test (:mod:`pgw.sdk.profile`: the same-zone server profile on a fast, low-latency link,
which a client started later applies by itself). A warning appears in the default output only when the customer can
act on it, as one sentence with the fix.

It is safe to run again (every step picks up what exists) and never prints the key. What it decides is stored in
``<state dir>/setup.json`` (public values only: machine, link and plan per model). A client started later on this
machine reads the plan of its model for the factory's workers, threads and stock target, unless ``mask_workers``,
``mask_threads`` or ``mask_target_slots`` are set. Nothing here sends masks, keys or plaintext to the provider: the
link test moves zero-filled probe bodies, and the stock is made by the same factory the client runs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError

__all__ = ["SETUP_FILE", "run_setup", "saved_plan", "saved_setup", "snippet"]

SETUP_FILE = "setup.json"


def _state_root(state_dir: Path | None) -> Path:
    from pgw.sdk.cache import default_state_dir

    return Path(state_dir).expanduser() if state_dir is not None else default_state_dir()


def saved_setup(state_dir: Path | None = None) -> dict[str, Any]:
    """The stored ``setup.json`` (``{}`` when missing or unreadable)."""
    try:
        d = json.loads((_state_root(state_dir) / SETUP_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def saved_plan(state_dir: Path | None, model: str) -> dict[str, Any]:
    """What ``pgw setup`` decided for ``model`` on this machine (``{}``: never set up): ``plan`` (scheme, workers,
    threads, target), ``link``, ``machine``, ``schedule``."""
    m = (saved_setup(state_dir).get("models") or {}).get(model)
    return m if isinstance(m, dict) else {}


def _save(state_dir: Path | None, model: str, record: dict[str, Any]) -> Path:
    from pgw.core.fileio import atomic_write_text
    from pgw.sdk.cache import ensure_private_dir

    root = ensure_private_dir(_state_root(state_dir))
    cur = saved_setup(root)
    models: dict[str, Any] = dict(cur["models"]) if isinstance(cur.get("models"), dict) else {}
    models[model] = record
    path = root / SETUP_FILE
    atomic_write_text(path, json.dumps({"version": 1, "models": models}, indent=2) + "\n", mode=0o600)
    return path


def _num(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"


def _size(n: float) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def _duration(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


def snippet(model: str) -> str:
    """The code a customer copies (the key stays in the environment)."""
    return ("from pgw import OpenAI\n"
            f'reply = OpenAI().chat.completions.create(model="{model}", '
            'messages=[{"role": "user", "content": "Say hello."}])\n'
            "print(reply.choices[0].message.content)\n")


def aws_zone_id(timeout_s: float = 0.25) -> str | None:
    """This machine's availability-zone ID (``use1-az4``; the same for every account, unlike zone names) from the
    EC2 instance metadata service, or ``None`` when this is not an EC2 instance."""
    import http.client

    try:
        c = http.client.HTTPConnection("169.254.169.254", 80, timeout=timeout_s)
        try:
            c.request("PUT", "/latest/api/token", headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
            r = c.getresponse()
            token = r.read().decode("ascii", "replace").strip()
            if r.status != 200 or not token:
                return None
            c.request("GET", "/latest/meta-data/placement/availability-zone-id",
                      headers={"X-aws-ec2-metadata-token": token})
            r = c.getresponse()
            zone = r.read().decode("ascii", "replace").strip()
        finally:
            c.close()
    except (OSError, http.client.HTTPException, ValueError):
        return None
    ok = r.status == 200 and 0 < len(zone) <= 32 and all(ch.isalnum() or ch == "-" for ch in zone)
    return zone if ok else None


#: The link test is bounded in time and in bytes (the provider's probe allows 512 MiB per address per minute, and a
#: same-data-center link would spend that in a fraction of a second).
LINK_DOWN_BYTES = 96 << 20
LINK_UP_BYTES = 48 << 20
_LINK_CHUNK = 8 << 20


def _throughput(probe: Any, seconds: float) -> tuple[float | None, float | None]:
    """``(down, up)`` in Mbit/s over one warmed connection (zero-filled bodies), each direction bounded by
    ``seconds`` and by :data:`LINK_DOWN_BYTES` / :data:`LINK_UP_BYTES`; ``None`` where the provider does not serve
    the probe (or its budget for this address is spent)."""
    import http.client

    down = up = None
    c = probe._conn()
    try:
        c.request("GET", f"{probe.path}?bytes=65536")  # warm-up: connection, TLS, first window
        r = c.getresponse()
        r.read()
        if r.status != 200:
            return None, None
        got, t0 = 0, time.perf_counter()
        while got < LINK_DOWN_BYTES and time.perf_counter() - t0 < seconds:
            c.request("GET", f"{probe.path}?bytes={_LINK_CHUNK}")
            r = c.getresponse()
            n = len(r.read())
            if r.status != 200:
                break
            got += n
        if got:
            down = got * 8 / 1e6 / max(1e-6, time.perf_counter() - t0)
        body = bytes(_LINK_CHUNK // 2)
        sent, t0 = 0, time.perf_counter()
        while sent < LINK_UP_BYTES and time.perf_counter() - t0 < seconds:
            c.request("POST", probe.path, body=body, headers={"Content-Type": "application/octet-stream"})
            r = c.getresponse()
            r.read()
            if r.status != 200:
                break
            sent += len(body)
        if sent:
            up = sent * 8 / 1e6 / max(1e-6, time.perf_counter() - t0)
    except (OSError, http.client.HTTPException):
        pass
    finally:
        c.close()
    return down, up


def awake_rtt_ms(host: str, port: int, *, n: int = 20) -> float | None:
    """The round trip as the running client will see it under the same-zone profile: this process keeps the CPUs
    out of their deep idle states (as the client does while it runs) and measures the handshake again. ``None``
    when the idle states cannot be held here (not root and no ``pgw sdk hold-idle`` helper), are turned off
    (``PGW_IDLE_HOLD=0``), or nothing answered: the first measurement then stands."""
    from pgw.core import latency
    from pgw.sdk import profile
    from pgw.sdk.netcheck import _rtts

    if os.environ.get(profile.ENV_IDLE, "").strip() == "0":
        return None
    st = latency.hold_idle_states()
    if st.state not in ("held", "helper"):
        return None
    time.sleep(0.05)
    rtts = _rtts(host, port, n, 0.005, 3.0)
    return min(rtts) if rtts else None


def measure_link(key: Any, *, seconds: float = 2.0) -> tuple[Any, str]:
    """``(LinkInfo, "host:port")`` for the provider ``key`` names: the round-trip time from TCP handshakes (the
    least of 10), the throughput from a short bounded probe when the provider serves it. The key only names the
    endpoint and pins its CA; it is not sent."""
    import ssl

    from pgw.sdk.netcheck import _Probe, _rtts
    from pgw.sdk.sizing import LinkInfo

    ctx = None
    if key.service_url.startswith("https://"):
        from pgw.enroll.client import _fetch_pinned_ca

        pem = _fetch_pinned_ca(key, None, 15.0)
        if pem is not None:
            ctx = ssl.create_default_context(cadata=pem)  # the key's pinned CA only
    probe = _Probe(key.service_url, ctx, 5.0)
    where = f"{probe.host}:{probe.port}"
    rtts = _rtts(probe.host, probe.port, 10, 0.02, 3.0)
    if not rtts:
        raise ConfigError(f"the provider at {where} did not answer: check the network path from this machine "
                          "(firewall, proxy) and that the key belongs to this deployment")
    down, up = _throughput(probe, seconds)
    return LinkInfo(rtt_ms=min(rtts), down_mbit=down, up_mbit=up), where


def run_setup(model: str, *, api_key: str | None = None, options: Any = None, say: Callable[[str], None] = print,
              progress: Callable[[str], None] | None = None, allow_assist: bool | None = None, streams: int = 1,
              stock_slots: int | None = None, stock_timeout_s: float | None = None, link_seconds: float = 2.0,
              link: Any = None, machine: Any = None, provisioner: Any = None, enroll_transport: Any = None,
              detail: Callable[[str], None] | None = None, split: Any = None, idle: Any = None,
              net: Any = None, zone_id: str | None = None,
              awake_rtt: Callable[[], float | None] | None = None) -> dict[str, Any]:
    """Run the setup of ``model`` (see the module docstring); returns the record that was saved, plus ``"lines"``.

    Args:
        api_key: The SDK key (default ``PGW_API_KEY``, else the stored one: :mod:`pgw.sdk.credentials`); never
            printed or stored by this function.
        options: :class:`pgw.sdk.options.SDKOptions` (default: from the environment).
        say: Receives the short plain lines and the verdict. detail: Receives the numbered line per step and the
            checks (``--verbose``). progress: Receives the progress of the long steps.
        split / idle / net / zone_id: the machine's thread split, idle-state status, network-setting statuses
            (:func:`pgw.sdk.profile.net_settings`) and zone ID, measured elsewhere (tests).
        awake_rtt: Measures the round trip again with the CPUs kept awake (default: :func:`awake_rtt_ms` when
            this function measured the link itself; with ``link`` given, only when passed).
        allow_assist: Allow provider-assisted ``pks-v3`` masks (default: ``options.mask_assist == "auto"``).
        streams: Answers generated at once that the mask supply should carry.
        stock_slots: Initial stock (default: one typical request). link / machine: measured elsewhere (tests).
    """
    from pgw.sdk import sizing
    from pgw.sdk.keys import parse_key
    from pgw.sdk.options import SDKOptions, canonical_model, variant_base
    from pgw.sdk.prepare import prepare

    name = canonical_model(model)
    opts = options if options is not None else SDKOptions.from_env()
    from pgw.sdk.credentials import resolve_key

    key_text = resolve_key(api_key, opts.state_dir)
    key = parse_key(key_text)
    assist = bool(opts.mask_assist == "auto") if allow_assist is None else bool(allow_assist)
    lines: list[str] = []
    summary: list[str] = []
    more = detail if detail is not None else (lambda _line: None)

    def step(n: int, text: str) -> None:
        line = f"[{n}/6] {text}"
        lines.append(line)
        more(line)

    def check(text: str) -> None:
        line = f"      {text}"
        lines.append(line)
        more(line)

    def tell(text: str) -> None:
        summary.append(text)
        say(text)

    # 1. the machine
    from pgw.sdk.cache import CacheLayout

    lay = CacheLayout(opts.cache_dir, opts.state_dir)
    mach = machine if machine is not None else sizing.detect_machine(lay.root)
    mem = f"{mach.mem_bytes / 2**30:.1f} GiB memory" if mach.mem_bytes else "memory unknown"
    disk = f"{mach.disk_free_bytes / 2**30:.1f} GiB free disk at {lay.root}" if mach.disk_free_bytes is not None \
        else "free disk unknown"
    step(1, f"machine: {mach.cpus} CPU(s), {mach.kernel_label()}, {mem}, {disk}")
    tell(f"Machine: {mach.cpus} CPUs" + (f", {mach.mem_bytes / 2**30:.0f} GB memory." if mach.mem_bytes else "."))
    import torch

    if getattr(torch.version, "cuda", None):  # plain `pip install pgw-sdk` on Linux x86_64: works, only larger
        check("pytorch: the default build with CUDA libraries is installed. It works; PGW uses no GPU on this "
              "machine, and the CPU build is several GB smaller (pip install torch --index-url "
              "https://download.pytorch.org/whl/cpu)")

    # 2. the link
    from pgw.core import latency
    from pgw.sdk import profile

    where = key.service_url
    if link is None:
        link, where = measure_link(key, seconds=link_seconds)
        if zone_id is None:
            zone_id = aws_zone_id()
        if awake_rtt is None:
            host, _, port = where.rpartition(":")
            awake_rtt = lambda: awake_rtt_ms(host, int(port))  # noqa: E731
    if link.measured:
        step(2, f"link to {where}: round trip {link.rtt_ms:.2f} ms, download {link.down:.0f} Mbit/s, upload "
                f"{link.up:.0f} Mbit/s")
    else:
        step(2, f"link to {where}: round trip {link.rtt_ms:.2f} ms; throughput not measured (the provider's probe is "
                f"off or its budget for this address is spent; {link.assumed_mbit:.0f} Mbit/s assumed)")
    near, place = profile.placement(link.rtt_ms)
    choice = profile.choose_profile(link.rtt_ms, link.down_mbit, link.up_mbit, mach.cpus,
                                    os.environ.get(profile.ENV_PROFILE, "auto"))
    # the clients this setup starts itself (downloads, the first stock) run with the profile just measured; without
    # this they logged "standard (pgw setup has not measured this link)" because the choice is saved at the end
    profile.use_measured(choice)
    # Under the same-zone profile the client keeps the CPUs awake while it runs, which shortens every round trip
    # (0.4 ms -> 0.1 ms measured). The first measurement above was taken with sleeping CPUs, so the speed printed
    # at the end would be far too low (10.6 tokens/s printed, 18 measured): measure again as the client will run.
    first_rtt = link.rtt_ms
    if choice.same_zone and awake_rtt is not None:
        again = awake_rtt()
        if again is not None and 0 < again < link.rtt_ms:
            link = dataclasses.replace(link, rtt_ms=float(again))
            check(f"round trip with the CPUs kept awake, as the client runs: {link.rtt_ms:.2f} ms (first "
                  f"measurement {first_rtt:.2f} ms); the expected speed uses it")
    zone = f" (this machine: zone {zone_id})" if zone_id else ""
    far_fix = ("run this machine in the same region and availability zone as the service (zone IDs such as "
               "use1-az4 are the same for every account; zone names are not)")
    check(f"placement: round trip {link.rtt_ms:.2f} ms: {place}{zone}" + (f". Fix: {far_fix}" if near == "far" else ""))
    tell(f"Connection: {link.rtt_ms:.2f} ms to the service"
         + (", same data centre. The fastest settings are on." if choice.same_zone
            else ", same data centre." if near == "same" else "."))
    if near == "far":
        tell("Warning: this machine is far from the service, so answers are slow. Fix: run it in the same region "
             "and availability zone as the service.")

    # what the rest takes on first use, from measurements (pgw.sdk.firstuse), before the long steps start
    from pgw.sdk.firstuse import first_use_note

    note = first_use_note(name)
    more(f"      {name}: {note}")  # verbose only: the default view stays short

    # 3. the model's public data (no hint, no stock yet: the plan needs the model's shape first)
    first = prepare(name, api_key=key_text, options=opts, provisioner=provisioner, progress=progress,
                    enroll_transport=enroll_transport, build_hint=False, stock_slots=0)
    fused = variant_base(name) is not None or opts.schedule == "fused"
    head = bool(first["masked_head"])
    shape = sizing.shape_from_pack(first["factory_pack"] or first["pack"], name)
    step(3, f"model {name}: public data verified (fingerprint {first['fingerprint'][:12]}, "
            f"{_size(first.get('pack_bytes', 0) + first.get('factory_pack_bytes', 0))} on disk, "
            f"{shape.layers} layers, {_size(shape.weight_bytes(head))} of int8 weights)")
    tell(f"Model: {name} downloaded and verified.")

    # 4. the mask plan
    spec = opts.speculation
    rows = int(opts.spec_rows) if spec != "off" else 1
    tau = sizing.TAU_ESTIMATE.get(spec, 1.0)
    if opts.mask_box is not None:
        raise ConfigError("this machine is joined to a mask box (PGW_MASK_BOX or 'pgw sdk join-mask-box'): its masks "
                          "come from the box, so there is nothing to size here; 'pgw sdk prepare' fetches the model")
    # the free disk now, with the model's data already on it
    mach2 = sizing.detect_machine(lay.root) if machine is None else mach
    # what the disk under the mask stock takes: a plain factory never makes masks faster than that
    mbps = opts.mask_store_mbps
    if mbps is None:
        mbps = mach2.disk_write_mbps if machine is not None else sizing.measure_disk_mbps(lay.state)
    mach2 = dataclasses.replace(mach2, disk_write_mbps=float(mbps) if mbps else None)
    # the same-zone profile keeps the decode cores free: the factory's budget is the rest, one thread per core
    sp = None
    if choice.same_zone:
        sp = split if split is not None else profile.machine_split()
    smt = max(1, round(mach.cpus / sp.cores)) if sp is not None and sp.cores else 2
    budget: dict[str, Any] = {} if sp is None else {
        "threads_budget": sp.factory_threads, "cpus_for": lambda t: profile.cpus_needed(t, smt)}
    # the model's files on this disk: they must stay in the page cache, so the mask stock gets what memory leaves
    files = int(first.get("pack_bytes") or 0) + int(first.get("factory_pack_bytes") or 0)
    plan = sizing.plan_masks(shape, mach2, link, rows=rows, tau=tau, streams=streams, allow_assist=assist,
                             scheme=opts.mask_scheme, fused=fused, head=head, same_zone=choice.same_zone,
                             model_bytes=files or None, segment_slots=opts.segment_slots_for("plain"),
                             workers=opts.mask_workers, threads=opts.mask_threads,
                             per_core=bool(opts.mask_per_core), **budget)
    workers, threads = plan.workers, plan.threads
    target, target_why = plan.target_slots, plan.target_reason
    slot_b = plan.target_bytes // max(1, plan.target_slots)
    if opts.mask_target_slots is not None:
        target, target_why = int(opts.mask_target_slots), "mask_target_slots was set explicitly"
    elif opts.mask_store_on_disk:
        # a stock for long prompts, kept on disk (the managed endpoint): one request of the model's whole context
        # unless a budget was asked for; the disk limits it, memory does not (the client drops what memory cannot
        # hold from the page cache as it is written)
        target, target_why = sizing.on_disk_target(
            slot_b, sizing.context_of_pack(first["factory_pack"] or first["pack"]),
            budget_gb=float(opts.mask_store_gb) if sizing.budget_set(opts) else None,
            disk=sizing.stock_fit(slot_b, disk_free_bytes=mach2.disk_free_bytes,
                                  disk_share=sizing.ON_DISK_DISK_SHARE),
            at_least=target, floor=256 + 256 * rows + 16)
    elif sizing.budget_set(opts) and int(opts.mask_store_gb * 1e9 // max(1, slot_b)) < target:
        # a smaller budget the user asked for wins over the size computed here
        target = max(64, int(opts.mask_store_gb * 1e9 // max(1, slot_b)))
        target_why = f"the mask_store_gb budget of {opts.mask_store_gb:g} GB"
    plan = dataclasses.replace(plan, target_slots=target, target_bytes=target * slot_b, target_reason=target_why,
                               stock_slots=min(plan.stock_slots, target))
    method = {"plain": "plain (made on this machine)", "pks-v3": "pks-v3 (provider-assisted, encrypted)"}.get(
        plan.scheme, plan.scheme)
    if plan.scheme == "plain":
        how = sizing.layout_line(workers, threads, slots_per_s=plan.fill_slots_per_s,
                                 decode_threads=plan.decode_threads, max_slots_per_s=plan.max_slots_per_s,
                                 reason=plan.layout_reason)
    else:
        how = f"{workers} worker(s) x {threads} thread(s)"
    fill = (f", full after about {_duration(target / plan.fill_slots_per_s)}"
            if plan.scheme == "plain" and plan.fill_slots_per_s > 0 else "")
    step(4, f"masks: {method}, {how}, stock target {target} slots "
            f"({_size(target * slot_b)}; {target_why}{fill}); {plan.reason}")
    if plan.scheme == "plain":
        if mach2.disk_write_mbps:
            check(f"disk: writes {mach2.disk_write_mbps:.0f} MB/s under the mask stock "
                  + ("(mask_store_mbps)" if opts.mask_store_mbps else f"(measured at {lay.state})")
                  + f", {_size(slot_b)} per mask: new masks keep to {_num(plan.max_slots_per_s)} slots/s")
        else:
            check("disk: write rate under the mask stock not measured (a memory filesystem, or turned off): "
                  "mask production is not limited to it")
    for w in plan.warnings:
        check(f"warning: {w}")
    # the CPU check: what the masks need now and with speculation, against what this machine makes
    need_now = plan.demand_slots_per_s
    spec_plan = plan if spec != "off" else sizing.plan_masks(
        shape, mach2, link, rows=4, tau=sizing.TAU_ESTIMATE["draft"], streams=streams, scheme="plain", fused=fused,
        head=head, same_zone=choice.same_zone, **budget)
    need_spec = spec_plan.demand_slots_per_s
    local = float(plan.alternatives.get("plain", 0.0))
    want_threads = max(1, math.ceil(need_spec / max(sizing.plain_slots_per_s(shape, "amx", 1, head), 1e-9)))
    want_cpus = profile.cpus_needed(want_threads, smt) if sp is not None else want_threads + 2
    cpu_fix = (f"use a machine with AMX and about {want_cpus} CPUs (on AWS: {profile.aws_size_for(want_cpus)} or "
               "a newer Intel type of that size)")
    cpu_ok = bool(plan.keeps_up) and (plan.scheme != "plain" or local >= need_spec) and mach.kernel == "amx"
    cores = f" on {sp.cores} core(s), {sp.factory_threads} factory thread(s)" if sp is not None else ""
    check(f"cpu: {mach.kernel_label()}, {mach.cpus} CPU(s){cores}: local masks {_num(local)} slots/s; needed "
          f"{_num(need_now)} now" + ("" if spec != "off" else f", {_num(need_spec)} with speculation")
          + (": ok" if cpu_ok else f". Fix: {cpu_fix}"))
    # the idle-state check (a probe: the client holds them itself while it runs)
    st = idle if idle is not None else latency.idle_states()
    check(f"idle states: {st.line()}")
    # the network card and socket polling of the same-zone profile (read only: the client or the helper sets them)
    net_co, net_bp = net if net is not None else profile.net_settings(key.service_url, choice.same_zone,
                                                                      change=False)
    check(net_co.line())
    check(net_bp.line())
    if choice.same_zone:  # in effect now or not, set by whom, and the way back
        from pgw.core import nettune

        check(nettune.owner_line(net_co, net_bp))
    if choice.same_zone and sp is not None:
        pin = (f"mask factory {sp.factory_threads} thread(s) on CPUs {latency.cpu_list(sp.factory_cpus)}, decoding "
               f"on CPUs {latency.cpu_list(sp.decode_cpus)}" if sp.pinned else
               f"mask factory {sp.factory_threads} thread(s) (CPU quota: nothing pinned)")
        check(f"profile: same-zone server ({choice.reason}): {pin}; reply polling up to "
              f"{profile.LANE_SPIN_AUTO_US} us; applied by the client at start ({profile.ENV_PROFILE}=off turns "
              "it off)")
    else:
        check(f"profile: standard ({choice.reason}; the same-zone settings would only cost CPU here)")
    run_opts = opts.with_(mask_scheme=plan.scheme if opts.mask_scheme == "auto" and not fused else opts.mask_scheme,
                          mask_workers=workers, mask_threads=threads, mask_target_slots=target)
    run_opts.validate()

    # 5. the initial stock (and, pks-v3, the one-time hint)
    want = plan.stock_slots if stock_slots is None else int(stock_slots)
    second = prepare(name, api_key=key_text, options=run_opts, provisioner=provisioner, progress=progress,
                     enroll_transport=enroll_transport, stock_slots=min(want, target), stock_timeout_s=stock_timeout_s)
    made, secs = int(second.get("stock_slots") or 0), second.get("stock_seconds")
    if want <= 0:
        step(5, "initial stock: skipped (the client's factory fills the stock on first use)")
    else:
        step(5, f"initial stock: {made} mask slots ready" + (f" ({float(secs):.0f} s)" if secs else ""))
    answers = made // (256 + 256 * rows + 16)
    tell("Masks: " + (f"ready, enough for about {answers} answer{'s' if answers != 1 else ''}; more are made in the "
                      "background." if answers >= 1 else "being made in the background."))
    if not plan.keeps_up:
        tell(f"Warning: this machine makes masks too slowly for full speed. Fix: {cpu_fix}.")
    if any("free disk" in w for w in plan.warnings):
        tell(f"Warning: the disk is nearly full, so long answers can fail. Fix: free disk space at {lay.root}.")
    if any("of memory is less" in w for w in plan.warnings):
        tell("Warning: this machine has too little memory for this model, so it will be slow. Fix: use a machine "
             f"with at least {(shape.weight_bytes(head) * 1.3 + (4 << 30)) / 2**30:.0f} GB of memory.")
    if choice.same_zone and st.state == "denied":
        tell("Warning: this machine's CPUs sleep between messages, which slows every answer. Fix: run "
             "'sudo pgw sdk hold-idle --install' once.")

    # 6. what to expect
    bound = "the link" if plan.keeps_up else "the mask supply"
    step(6, f"expected: about {_num(plan.sustained_tok_s)} tokens/s sustained per answer, limited by {bound} "
            f"(modelled, not measured: link {_num(plan.link_tok_s)} tokens/s; masks "
            f"{_num(plan.supply_slots_per_s)} slots/s for {_num(plan.demand_slots_per_s)} needed"
            + (f"; speculation {spec}: {tau:g} tokens per pass assumed" if spec != "off" else "") + ")")
    tell(f"Ready. Expect about {_num(plan.sustained_tok_s)} tokens per second.")
    prof: dict[str, Any] = {"name": choice.name, "reason": choice.reason}
    if choice.same_zone and sp is not None:
        prof.update(sp.public())
        prof["lane_spin_auto_us"] = profile.LANE_SPIN_AUTO_US
    record: dict[str, Any] = {
        "model": name, "decided_at": time.time(), "service_url": key.service_url, "fingerprint": first["fingerprint"],
        "schedule": "fused" if fused else "standard", "masked_head": head,
        "machine": {"cpus": mach.cpus, "cores": mach.cores, "kernel": mach.kernel, "mem_bytes": mach.mem_bytes,
                    "disk_free_bytes": mach2.disk_free_bytes, "disk_write_mbps": mach2.disk_write_mbps},
        "link": {"rtt_ms": link.rtt_ms, "first_rtt_ms": first_rtt, "down_mbit": link.down_mbit,
                 "up_mbit": link.up_mbit},
        "plan": {**plan.as_dict(), "workers": workers, "threads": threads, "target_slots": target},
        "stock_slots": made, "first_use": note,
        "answer_slots": 256 + 256 * rows + 16,
        "profile": prof,
        "checks": {"placement": near, "zone_id": zone_id, "idle_states": st.state, "cpu_ok": cpu_ok,
                   "nic_coalesce": net_co.state, "busy_poll": net_bp.state},
    }
    path = None
    with contextlib.suppress(OSError):
        path = _save(opts.state_dir, name, record)
    if path is not None:
        profile.use_measured(None)  # the saved record speaks from here on
    extra_env = []
    if plan.scheme != "plain" and opts.mask_scheme == "auto" and not fused:
        extra_env.append(f"export PGW_MASK_SCHEME={plan.scheme}   # the method chosen above; set it for your process")
    return {**record, "lines": lines, "summary": summary, "setup_file": str(path) if path else None,
            "snippet": snippet(name),
            "extra_env": extra_env}
