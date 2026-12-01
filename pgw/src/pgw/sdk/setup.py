"""``pgw setup``: from an API key and a model name to a machine that is ready for the first call.

Six steps, one line each (:func:`run_setup`), and after the link one line on the first-use setup time of the chosen
model, from measurements (:mod:`pgw.sdk.firstuse`):

1. the machine (CPUs and their int8 kernel, memory, free disk);
2. the link to the provider the key names (round-trip time; throughput when the provider offers the probe);
3. the model's public data (downloaded and verified against the pinned fingerprint; resumable);
4. the mask plan (:func:`pgw.sdk.sizing.plan_masks`: method, workers, threads, stock), saved for later clients;
5. the initial mask stock;
6. the expected sustained tokens/s for this machine and link, and the code to copy.

It is safe to run again (every step picks up what exists) and never prints the key. What it decides is stored in
``<state dir>/setup.json`` (public values only: machine, link and plan per model). A client started later on this
machine reads the plan of its model for the factory's workers, threads and stock target, unless ``mask_workers``,
``mask_threads`` or ``mask_target_slots`` are set. Nothing here sends masks, keys or plaintext to the provider: the
link test moves zero-filled probe bodies, and the stock is made by the same factory the client runs.
"""

from __future__ import annotations

import contextlib
import json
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


def snippet(model: str) -> str:
    """The code a customer copies (the key stays in the environment)."""
    return ("from pgw import OpenAI\n\n"
            "client = OpenAI()  # reads PGW_API_KEY\n"
            "resp = client.chat.completions.create(\n"
            f'    model="{model}",\n'
            '    messages=[{"role": "user", "content": "Say hello in one short sentence."}],\n'
            "    max_tokens=64,\n"
            ")\n"
            "print(resp.choices[0].message.content)\n")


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
              link: Any = None, machine: Any = None, provisioner: Any = None, enroll_transport: Any = None
              ) -> dict[str, Any]:
    """Run the setup of ``model`` (see the module docstring); returns the record that was saved, plus ``"lines"``.

    Args:
        api_key: The SDK key (default ``PGW_API_KEY``); never printed or stored by this function.
        options: :class:`pgw.sdk.options.SDKOptions` (default: from the environment).
        say: Receives the one line per step. progress: Receives the progress of the long steps.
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
    key_text = api_key if api_key is not None else os.environ.get("PGW_API_KEY")
    key = parse_key(key_text)
    assist = bool(opts.mask_assist == "auto") if allow_assist is None else bool(allow_assist)
    lines: list[str] = []

    def step(n: int, text: str) -> None:
        line = f"[{n}/6] {text}"
        lines.append(line)
        say(line)

    # 1. the machine
    from pgw.sdk.cache import CacheLayout

    lay = CacheLayout(opts.cache_dir, opts.state_dir)
    mach = machine if machine is not None else sizing.detect_machine(lay.root)
    mem = f"{mach.mem_bytes / 2**30:.1f} GiB memory" if mach.mem_bytes else "memory unknown"
    disk = f"{mach.disk_free_bytes / 2**30:.1f} GiB free disk at {lay.root}" if mach.disk_free_bytes is not None \
        else "free disk unknown"
    step(1, f"machine: {mach.cpus} CPU(s), {mach.kernel_label()}, {mem}, {disk}")

    # 2. the link
    where = key.service_url
    if link is None:
        link, where = measure_link(key, seconds=link_seconds)
    if link.measured:
        step(2, f"link to {where}: round trip {link.rtt_ms:.2f} ms, download {link.down:.0f} Mbit/s, upload "
                f"{link.up:.0f} Mbit/s")
    else:
        step(2, f"link to {where}: round trip {link.rtt_ms:.2f} ms; throughput not measured (the provider's probe is "
                f"off or its budget for this address is spent; {link.assumed_mbit:.0f} Mbit/s assumed)")

    # what the rest takes on first use, from measurements (pgw.sdk.firstuse), before the long steps start
    from pgw.sdk.firstuse import first_use_note

    note = first_use_note(name)
    say(f"      {name}: {note}")

    # 3. the model's public data (no hint, no stock yet: the plan needs the model's shape first)
    first = prepare(name, api_key=key_text, options=opts, provisioner=provisioner, progress=progress,
                    enroll_transport=enroll_transport, build_hint=False, stock_slots=0)
    fused = variant_base(name) is not None or opts.schedule == "fused"
    head = bool(first["masked_head"])
    shape = sizing.shape_from_pack(first["factory_pack"] or first["pack"], name)
    step(3, f"model {name}: public data verified (fingerprint {first['fingerprint'][:12]}, "
            f"{_size(first.get('pack_bytes', 0) + first.get('factory_pack_bytes', 0))} on disk, "
            f"{shape.layers} layers, {_size(shape.weight_bytes(head))} of int8 weights)")

    # 4. the mask plan
    spec = opts.speculation
    rows = int(opts.spec_rows) if spec != "off" else 1
    tau = sizing.TAU_ESTIMATE.get(spec, 1.0)
    if opts.mask_box is not None:
        raise ConfigError("this machine is joined to a mask box (PGW_MASK_BOX or 'pgw sdk join-mask-box'): its masks "
                          "come from the box, so there is nothing to size here; 'pgw sdk prepare' fetches the model")
    # the free disk now, with the model's data already on it
    mach2 = sizing.detect_machine(lay.root) if machine is None else mach
    plan = sizing.plan_masks(shape, mach2, link, rows=rows, tau=tau, streams=streams, allow_assist=assist,
                             scheme=opts.mask_scheme, fused=fused, head=head)
    workers = opts.mask_workers if opts.mask_workers is not None else plan.workers
    threads = opts.mask_threads if opts.mask_threads is not None else plan.threads
    target = opts.mask_target_slots if opts.mask_target_slots is not None else plan.target_slots
    method = {"plain": "plain (made on this machine)", "pks-v3": "pks-v3 (provider-assisted, encrypted)"}.get(
        plan.scheme, plan.scheme)
    step(4, f"masks: {method}, {workers} worker(s) x {threads} thread(s), stock target {target} slots; "
            f"{plan.reason}")
    for w in plan.warnings:
        say(f"      warning: {w}")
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

    # 6. what to expect
    bound = "the link" if plan.keeps_up else "the mask supply"
    step(6, f"expected: about {_num(plan.sustained_tok_s)} tokens/s sustained per answer, limited by {bound} "
            f"(modelled, not measured: link {_num(plan.link_tok_s)} tokens/s; masks "
            f"{_num(plan.supply_slots_per_s)} slots/s for {_num(plan.demand_slots_per_s)} needed"
            + (f"; speculation {spec}: {tau:g} tokens per pass assumed" if spec != "off" else "") + ")")
    record: dict[str, Any] = {
        "model": name, "decided_at": time.time(), "service_url": key.service_url, "fingerprint": first["fingerprint"],
        "schedule": "fused" if fused else "standard", "masked_head": head,
        "machine": {"cpus": mach.cpus, "kernel": mach.kernel, "mem_bytes": mach.mem_bytes,
                    "disk_free_bytes": mach2.disk_free_bytes},
        "link": {"rtt_ms": link.rtt_ms, "down_mbit": link.down_mbit, "up_mbit": link.up_mbit},
        "plan": {**plan.as_dict(), "workers": workers, "threads": threads, "target_slots": target},
        "stock_slots": made, "first_use": note,
    }
    path = None
    with contextlib.suppress(OSError):
        path = _save(opts.state_dir, name, record)
    extra_env = []
    if plan.scheme != "plain" and opts.mask_scheme == "auto" and not fused:
        extra_env.append(f"export PGW_MASK_SCHEME={plan.scheme}   # the method chosen above; set it for your process")
    return {**record, "lines": lines, "setup_file": str(path) if path else None, "snippet": snippet(name),
            "extra_env": extra_env}
