"""``pgw sdk status`` and ``pgw sdk doctor``: the client library's state and environment, without secrets.

``status`` reads the cache directory only (no network): enrolled sessions, provisioned models, the mask stock,
the factories (running, halted, provider integrity failures) and the last integrity check of each model.
``doctor`` checks the installation: native kernels of the proven stack, directories and permissions, CPU and
disk, the API key's format (never printed), and with ``--online`` the provider's CA against the key's pin.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import click

from pgw.core.cpus import available_cpus

__all__ = ["doctor_report", "logout_cmd", "sdk_group", "setup_cmd", "status_cmd", "status_report", "supply_lines"]


@click.group("sdk")
def sdk_group() -> None:
    """The in-process client library (``from pgw import OpenAI``)."""


def _layout(cache_dir: Path | None, state_dir: Path | None) -> Any:
    from pgw.sdk.cache import CacheLayout

    return CacheLayout(cache_dir, state_dir)


def _mask_stock(layout: Any, key_id: str) -> dict[str, Any] | None:
    """Available slots per (fingerprint, ring) of a session's mask store (opens it with its KEK; read only)."""
    root = layout.masks_dir(key_id)
    kek = layout.session_state_dir(key_id) / "masks.kek"
    if not (root / "state.sqlite").exists() or not kek.exists():
        return None
    try:
        from pgw.maskstore.admin import open_store
        from pgw.maskstore.config import MaskStoreSettings

        s = MaskStoreSettings(root=root, key_provider="file", key_file=kek, counter="file",
                              counter_file=layout.session_state_dir(key_id) / "masks.counter",
                              verify_on_open=False, lock_timeout_s=10.0)
        with open_store(s) as store:
            st = store.status()
        inv = st.get("inventory") or st.get("models") or []
        return {"inventory": inv, "generation": st.get("generation")}
    except Exception as exc:  # status must never fail on a busy or locked store
        return {"error": getattr(exc, "message", type(exc).__name__)}


def status_report(cache_dir: Path | None = None, state_dir: Path | None = None, *,
                  masks: bool = True) -> dict[str, Any]:
    """The data of ``pgw sdk status``."""
    from pgw.sdk.engine import read_status
    from pgw.sdk.setup import saved_setup

    lay = _layout(cache_dir, state_dir)
    rep = read_status(lay)
    plans = saved_setup(lay.state).get("models")
    if isinstance(plans, dict) and plans:
        rep["setup"] = plans  # what `pgw setup` decided per model (public values)
    net = network_settings_report(rep)
    if net is not None:
        rep["network_settings"] = net
    if masks:
        for s in rep["sessions"]:
            stock = _mask_stock(lay, s["key_id"])
            if stock is not None:
                s["mask_stock"] = stock
    return rep


def network_settings_report(rep: dict[str, Any]) -> dict[str, Any] | None:
    """The machine's two network settings of the same-zone profile as they are now (read only; whoever set them):
    in effect or not, the pgw processes that hold them, and one line with the way back. ``None`` when no model of
    this machine uses the same-zone profile, or they cannot be read."""
    from pgw.core import nettune

    plans: dict[str, Any] = rep["setup"] if isinstance(rep.get("setup"), dict) else {}
    profs = [p.get("profile") for p in plans.values() if isinstance(p, dict)]
    url = next((str(p["service_url"]) for p in plans.values() if isinstance(p, dict) and p.get("service_url")), None)
    for s in rep.get("sessions") or []:
        profs += [m.get("profile") for m in ((s.get("status") or {}).get("models") or {}).values()
                  if isinstance(m, dict)]
        url = url or (s.get("enrollment") or {}).get("service_url")
    if not any(isinstance(p, dict) and p.get("name") == "same-zone" for p in profs):
        return None
    try:
        co, bp = nettune.check(nettune.route_devices(nettune.service_address(url)))
        return {"applied": nettune.effective(co, bp), "nic_coalesce": co.active, "busy_poll": bp.active,
                "holders": [str(h) for h in nettune.holders()], "line": nettune.owner_line(co, bp)}
    except Exception:
        return None


def _age(t: Any) -> str:
    if not isinstance(t, int | float) or not t:
        return "never"
    d = max(0.0, time.time() - float(t))
    for unit, n in (("d", 86400), ("h", 3600), ("min", 60)):
        if d >= n:
            return f"{d / n:.0f} {unit} ago"
    return f"{d:.0f} s ago"


def stock_line(m: dict[str, Any]) -> str | None:
    """One line on what the model's mask stock can hold and admit (``mask_stock`` of ``status()``), e.g. ``"stock:
    holds up to 32896 slots (203.0 GB on disk: one request of the model's whole context (32768 tokens), kept on
    disk); a prompt of up to 32880 tokens can start, its answer takes masks as they are made
    (mask_admission=overcommit)"``; plus what a waiting request waits for. ``None`` without the figures."""
    st = m.get("mask_stock")
    if not isinstance(st, dict) or not st.get("capacity_slots"):
        return None
    cap = int(st["capacity_slots"])
    why = f" ({st['target_reason']})" if st.get("target_reason") else ""
    if st.get("prompt_stream"):
        how = (f"a prompt starts when the masks of its first {int(st.get('prompt_stream_rows') or 0)} tokens are in "
               "stock and takes the rest as they are made, so the model's context is the limit "
               f"({int(st.get('prompt_tokens_max') or 0)} tokens; PGW_PROMPT_STREAM=1)")
    elif st.get("admission") == "overcommit":
        how = (f"a prompt of up to {int(st.get('prompt_tokens_max') or 0)} tokens can start, its answer takes masks "
               "as they are made (mask_admission=overcommit)")
    else:
        how = ("a request starts when its prompt + max_tokens are in stock, so both together must stay under that "
               "(mask_admission=entitled)")
    out = f"stock: holds up to {cap} slots{why}; {how}"
    if st.get("cold_above_slots") is not None:
        out += (f"; segments written above {int(st['cold_above_slots'])} slots in stock are kept on disk only "
                "(read back when used)")
    w = st.get("waiting")
    if isinstance(w, dict):
        out += (f"; a request waits for masks: {int(w.get('available') or 0)} of {int(w.get('needed') or 0)} slots "
                "in stock")
    return out


def supply_lines(name: str, m: dict[str, Any], plan: dict[str, Any] | None = None, *, fresh_s: float = 120.0
                 ) -> list[str]:
    """The mask supply of one model for the status view: stock, production rate, recent demand, method, workers,
    and a plain warning with the fix when demand exceeds supply. ``m``: the model's entry of ``status()``;
    ``plan``: what ``pgw setup`` saved for it."""
    out: list[str] = []
    sup: dict[str, Any] | None = m["mask_supply"] if isinstance(m.get("mask_supply"), dict) else None
    fac: dict[str, Any] = m["factory"] if isinstance(m.get("factory"), dict) else {}
    p: dict[str, Any] | None = plan["plan"] if plan and isinstance(plan.get("plan"), dict) else None
    if sup is not None:
        live = time.time() - float(sup.get("updated_at") or 0) <= fresh_s
        out.append(
            f"masks: {sup.get('stock_slots', '?')} of {sup.get('target_slots', '?')} slots in stock; method "
            f"{sup.get('scheme')}, {sup.get('workers')} worker(s) x {sup.get('threads')} thread(s); "
            + (f"making {float(sup.get('production_slots_per_s') or 0):.1f} slots/s, demand "
               f"{float(sup.get('demand_slots_per_s') or 0):.1f} slots/s (last minute)" if live else
               f"no client running (last seen {_age(sup.get('updated_at'))})")
            + (f"; a full segment runs at {float(sup['segment_slots_per_s']):.1f} slots/s"
               if sup.get("segment_slots_per_s") else ""))
        if sup.get("scheme") == "plain" and (sup.get("layout_reason") or sup.get("fill_slots_per_s")):
            from pgw.sdk.sizing import layout_line

            out.append("mask factory: " + layout_line(
                int(sup.get("workers") or 1), int(sup.get("threads") or 1),
                slots_per_s=sup.get("fill_slots_per_s"), decode_threads=sup.get("decode_threads"),
                max_slots_per_s=sup.get("max_slots_per_s"), reason=str(sup.get("layout_reason") or ""))
                + "; PGW_MASK_WORKERS / PGW_MASK_THREADS / PGW_MASK_STORE_MBPS set them by hand")
        sl = stock_line(m)
        if sl is not None:
            out.append(sl)
        from pgw.sdk.maskyield import yield_line

        yl = yield_line(sup.get("yield"))
        if yl is not None:
            out.append(yl)
        if sup.get("last_scale"):
            out.append(f"scaled automatically: {sup['last_scale']}")
        if live and sup.get("warning"):
            out.append(f"WARNING: {sup['warning']}")
    elif m.get("masks_available") is not None or fac:
        out.append(f"masks: {m.get('masks_available', '?')} slots in stock; method {fac.get('scheme', '?')}, "
                   f"{fac.get('workers', '?')} worker(s) x {fac.get('threads', '?')} thread(s); rates appear once a "
                   "client has run for a few seconds")
    if p is not None:
        size = (f" ({float(p['target_bytes']) / 1e9:.1f} GB; {p.get('target_reason') or 'sized by pgw setup'})"
                if p.get("target_bytes") else "")
        out.append(f"plan (pgw setup): {p.get('scheme')}, {p.get('workers')} x {p.get('threads')}, target "
                   f"{p.get('target_slots')} slots{size}; about {float(p.get('sustained_tok_s') or 0):.1f} tokens/s "
                   f"expected, supply {float(p.get('supply_slots_per_s') or 0):.1f} of "
                   f"{float(p.get('demand_slots_per_s') or 0):.1f} slots/s needed")
        if not p.get("keeps_up") and not (sup and sup.get("warning")):
            for w in p.get("warnings") or []:
                if str(w).startswith("mask demand"):
                    out.append(f"WARNING: {w}")
    return out


#: Mask slots of one typical answer without speculation (256 prompt + 256 answer tokens + a spare chunk).
TYPICAL_ANSWER_SLOTS = 528


def _slow_since(m: dict[str, Any]) -> str:
    since = (m.get("lane_health") or {}).get("down_since") if isinstance(m.get("lane_health"), dict) else None
    return f", since {_age(since)}" if isinstance(since, int | float) else ""


def status_summary(rep: dict[str, Any], *, fresh_s: float = 120.0) -> list[str]:
    """The default view of ``pgw status``: per model three plain lines (the speed, the masks ready as a number of
    answers, and "Everything is healthy." or the one thing to fix). ``rep``: :func:`status_report`."""
    plans: dict[str, Any] = rep["setup"] if isinstance(rep.get("setup"), dict) else {}
    found: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for s in rep.get("sessions") or []:
        models = (s.get("status") or {}).get("models") or {}
        for name, m in sorted(models.items()):
            if isinstance(m, dict):
                found.append((name, m, s))
    if not found:
        if plans:
            name = sorted(plans)[0]
            exp = float((plans[name].get("plan") or {}).get("sustained_tok_s") or 0)
            return [f"Speed: about {exp:.1f} tokens per second expected (no answer yet).",
                    "Masks: ready for the first answer.", "Everything is healthy."]
        return ["Not set up yet. Run: pgw setup --model MODEL"]
    out: list[str] = []
    for name, m, s in found:
        if len(found) > 1:
            out.append(f"{name}:")
        rec: dict[str, Any] = plans[name] if isinstance(plans.get(name), dict) else {}
        plan: dict[str, Any] = rec["plan"] if isinstance(rec.get("plan"), dict) else {}
        sup: dict[str, Any] = m["mask_supply"] if isinstance(m.get("mask_supply"), dict) else {}
        speed: dict[str, Any] = m["speed"] if isinstance(m.get("speed"), dict) else {}
        if speed.get("tokens_per_s"):
            out.append(f"Speed: {float(speed['tokens_per_s']):.1f} tokens per second (last answer, "
                       f"{_age(speed.get('at'))}).")
        elif plan.get("sustained_tok_s"):
            out.append(f"Speed: about {float(plan['sustained_tok_s']):.1f} tokens per second expected "
                       "(no answer yet).")
        else:
            out.append("Speed: not measured yet (it appears after the first answer).")
        stock = sup.get("stock_slots", m.get("masks_available"))
        per = max(1, int(rec.get("answer_slots") or TYPICAL_ANSWER_SLOTS))
        if isinstance(stock, int | float):
            n = int(stock) // per
            out.append(f"Masks: enough for about {n} answer{'s' if n != 1 else ''}." if n >= 1 else
                       "Masks: not enough for a full answer yet; more are being made.")
        else:
            out.append("Masks: none yet; they are made when the first request arrives.")
        live = time.time() - float(sup.get("updated_at") or 0) <= fresh_s
        prof: dict[str, Any] = m["profile"] if isinstance(m.get("profile"), dict) else {}
        halt = (s.get("integrity_halts") or {}).get(name) or {}
        if halt.get("halted"):
            out.append(f"Fix: answers are stopped after a failed safety check. See 'pgw status --verbose', then run "
                       f"'pgw sdk clear-halt --model {name}'.")
        elif m.get("error"):
            out.append(f"Problem: {m['error']}")
        elif m.get("state") not in ("ready", None):
            out.append("Getting ready" + (f": {m['progress']}" if m.get("progress") else "."))
        elif m.get("slow_path"):  # the lane is lost: the client re-establishes it by itself
            out.append(f"Slow path: {m['slow_path']}{_slow_since(m)}.")
        elif live and sup.get("warning"):
            out.append("Fix: answers wait for masks. Use a machine with more CPUs, or add mask workers "
                       "('pgw status --verbose' shows the numbers).")
        elif prof.get("idle_states") == "denied" or prof.get("net_fix"):
            out.append("Fix: run 'sudo pgw sdk hold-idle --install' once to make answers faster.")
        else:
            out.append("Everything is healthy.")
    return out


def _print_status(rep: dict[str, Any]) -> None:
    click.echo(f"cache  {rep['cache_dir']}")
    click.echo(f"state  {rep['state_dir']}")
    plans: dict[str, Any] = rep["setup"] if isinstance(rep.get("setup"), dict) else {}
    net: dict[str, Any] = rep["network_settings"] if isinstance(rep.get("network_settings"), dict) else {}
    if net.get("line"):
        click.echo(str(net["line"]))  # machine-wide: in effect or not, held by whom, the way back
    if not rep["sessions"]:
        click.echo("no enrolled API key yet (run: pgw setup --model MODEL; or the first request of a client enrolls)")
        return
    for s in rep["sessions"]:
        e = s.get("enrollment") or {}
        click.echo(f"\nkey {s['key_id']}  provider {e.get('service_url', '?')}  tenant {e.get('tenant', '?')}  "
                   f"enrolled {_age(e.get('enrolled_at'))}")
        click.echo(f"  provider models: {', '.join(e.get('models') or []) or '-'}")
        models = (s.get("status") or {}).get("models") or {}
        for name, m in sorted(models.items()):
            prov = m.get("provisioned") or {}
            provd = f"yes ({prov.get('source', '?')})" if prov else "no"
            click.echo(f"  {name}: {m.get('state')}  provisioned={provd}  masks={m.get('masks_available', '?')}  "
                       f"lane={m.get('lane', '?')}  masked_head={m.get('masked_head')}")
            click.echo(f"    integrity: last check ok {_age(m.get('last_integrity_check_ok_at'))}, "
                       f"{m.get('verified_requests', 0)} verified request(s), "
                       f"{m.get('integrity_failures', 0)} failure(s)"
                       + (f", last failure {_age(m.get('last_integrity_failure_at'))}"
                          if m.get("last_integrity_failure_at") else ""))
            if m.get("slow_path"):  # the lane is lost or not serving: the client is re-establishing it
                click.echo(f"    slow path: {m['slow_path']}{_slow_since(m)}")
            for line in supply_lines(name, m, plans.get(name)):
                click.echo(f"    {line}")
            for line in profile_lines(m, plans.get(name)):
                click.echo(f"    {line}")
            if m.get("state") not in ("ready", None) and m.get("progress"):
                click.echo(f"    preparing: {m['progress']}")
            if (m.get("state") == "ready" and m.get("masks_available") in (0, None) and models
                    and not (m.get("mask_supply") or {}).get("stock_slots")):
                click.echo("    (no masks yet: on first use the background factory prepares the one-time mask setup;"
                           " see the factory lines; 'pgw sdk prepare' does it ahead of the first traffic)")
            if m.get("error"):
                click.echo(f"    error: {m['error']}")
        for name, hrec in sorted((s.get("integrity_halts") or {}).items()):
            if hrec.get("halted"):
                click.echo(f"  {name}: HALTED (persisted): {hrec.get('reason')}; "
                           f"clear with: pgw sdk clear-halt --model {name}")
        for fp, f in sorted((s.get("factories") or {}).items()):
            click.echo(f"  factory {fp}: halted={f.get('halted')}  provider_integrity_failures="
                       f"{f.get('provider_integrity_failures', 0)}  last run {_age(f.get('last_run_at'))}"
                       + (f"  last error: {f['last_error']}" if f.get("last_error") else ""))
            _print_watch(f.get("watch") or {})
            cs = f.get("check_stock")
            if cs and "stocks" not in cs:
                click.echo(f"    factory_weights=stream: check stock {cs.get('segments', 0)}/"
                           f"{cs.get('target_segments', '?')}"
                           f" segment sets, {cs.get('private_sets', 0)}/{cs.get('target_private_sets', '?')} private "
                           f"sets, {cs.get('passes', 0)} weight pass(es), last {_age(cs.get('last_pass_at'))}"
                           + (" (refilling)" if cs.get("refilling") else "")
                           + (f"  last pass error: {cs['last_pass_error']}" if cs.get("last_pass_error") else ""))
        mb = s.get("mask_box")
        if isinstance(mb, dict) and mb:
            _print_mask_box(mb)
        stock = s.get("mask_stock")
        if stock:
            if "error" in stock:
                click.echo(f"  mask store: {stock['error']}")
            else:
                for it in stock.get("inventory") or []:
                    if isinstance(it, dict):
                        click.echo(f"  mask stock {str(it.get('fingerprint', ''))[:12]} {it.get('ring', '')}: "
                                   f"{it.get('slots_available', it.get('available', '?'))} slot(s)")


def profile_lines(m: dict[str, Any], rec: dict[str, Any] | None = None) -> list[str]:
    """The performance profile of one model for the detailed status view: what the running client applied
    (``m["profile"]``), else what ``pgw setup`` chose."""
    prof: Any = m.get("profile")
    src = "applied"
    if not isinstance(prof, dict):
        prof, src = (rec or {}).get("profile"), "chosen by pgw setup"
    if not isinstance(prof, dict):
        return []
    if prof.get("name") != "same-zone":
        return [f"profile: standard ({prof.get('reason', '?')})"]
    pin = (f"mask factory {prof.get('factory_threads')} thread(s) on CPUs {prof.get('factory_cpus')}, decoding on "
           f"CPUs {prof.get('decode_cpus')}" if prof.get("pinned") else
           f"mask factory {prof.get('factory_threads')} thread(s), nothing pinned")
    line = (f"profile: same-zone server ({src}): {pin}; reply polling up to {prof.get('lane_spin_auto_us')} us")
    if prof.get("idle_states"):
        line += f"; CPU idle states {prof['idle_states']}"
    if prof.get("nic_coalesce"):
        line += f"; interrupt coalescing {prof['nic_coalesce']}; busy polling {prof.get('busy_poll', '?')}"
        if prof.get("net"):
            line += f" (network settings {prof['net']} at this client's start; either one is enough)"
    out = [line]
    if prof.get("idle_fix"):
        out.append(f"WARNING: CPU idle states are not held. Fix: {prof['idle_fix']}")
    if prof.get("net_fix"):
        out.append("WARNING: neither the network card's interrupt coalescing nor socket busy polling is set (one of "
                   f"them is enough). Fix: {prof['net_fix']}")
    return out


def _print_mask_box(mb: dict[str, Any]) -> None:
    """The link to the customer mask box (written by the pulling process; no token, no secret)."""
    state = ("QUARANTINED" if mb.get("quarantined") else "pairing refused" if mb.get("pair_error") and
             not mb.get("paired") else "unreachable" if mb.get("reachable") is False else
             "ok" if mb.get("reachable") else "not contacted yet")
    click.echo(f"  mask box {mb.get('address')} (box {mb.get('box_id') or '?'}, laptop {mb.get('laptop_id') or '?'}): "
               f"{state}; last contact {_age(mb.get('last_ok_at'))}; imported {mb.get('imported_segments', 0)} "
               f"segment(s) / {mb.get('imported_slots', 0)} slot(s), last {_age(mb.get('last_import_at'))}")
    if mb.get("quarantined"):
        click.echo(f"    quarantined: {mb['quarantined'].get('reason')} (join again after investigating)")
    for why in (mb.get("pair_error"), mb.get("last_error")):
        if why:
            click.echo(f"    {why}")
    for k, ln in sorted((mb.get("lanes") or {}).items()):
        rate = ln.get("box_slots_per_s")
        click.echo(f"    {ln.get('model') or k}: box lane {ln.get('box_status') or '?'}"
                   + (f" ({rate:.1f} slots/s)" if isinstance(rate, int | float) else "")
                   + f", box outbox {ln.get('box_outbox_slots', '?')} slot(s), here {ln.get('local_slots', '?')} / "
                   f"target {ln.get('target_slots')} slot(s) ({ln.get('slots_per_token', 1)} per token)"
                   + (f"  error: {ln['box_error']}" if ln.get("box_error") else ""))


def _print_watch(w: dict[str, Any]) -> None:
    """The factory supervisor's view (``supervisor.json``): first-time setup, the segment being made, the
    provider's reachability, a stall."""
    from pgw.sdk.factory import describe_setup

    if not w:
        return
    setup = describe_setup(w)
    if setup:
        click.echo(f"    {setup}")
    seg = w.get("segment") if isinstance(w.get("segment"), dict) else None
    if seg is not None and not (isinstance(w.get("setup"), dict) and w["setup"].get("stage") == "first_segment"):
        eta = seg.get("eta_s")
        run_s = float(seg.get("running_s") or 0)
        click.echo(f"    making a segment of {seg.get('slots')} mask slots (running {run_s:.0f} s"
                   + (f", about {float(eta):.0f} s left)" if isinstance(eta, int | float) else ")"))
    prov: dict[str, Any] = w["provider"] if isinstance(w.get("provider"), dict) else {}
    if prov.get("reachable") is False:
        click.echo(f"    provider not answering for {float(prov.get('down_for_s') or 0):.0f} s: {prov.get('error')}")
    if w.get("stalled"):
        click.echo(f"    STALLED (requests waiting for masks fail at once; the factory keeps retrying): "
                   f"{w['stalled']}")
    elif w.get("last_error"):
        click.echo(f"    retrying for {float(w.get('failing_for_s') or 0):.0f} s after: {w['last_error']}")


@sdk_group.command("status")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None,
              help="Default: PGW_CACHE_DIR or ~/.cache/pgw")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
@click.option("--no-masks", is_flag=True, help="Do not open the mask stores (faster)")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@click.option("--verbose", "-v", is_flag=True, help="Every detail: provisioning, mask stock and rates, factories, "
              "the performance profile, the last integrity check")
def status_cmd(cache_dir: Path | None, state_dir: Path | None, no_masks: bool, as_json: bool, verbose: bool) -> None:
    """The speed, the masks ready and whether anything needs fixing (reads the cache; no network). --verbose shows
    every detail."""
    rep = status_report(cache_dir, state_dir, masks=(not no_masks) and (verbose or as_json))
    if as_json:
        click.echo(json.dumps(rep, indent=2, default=str))
    elif verbose:
        _print_status(rep)
    else:
        for line in status_summary(rep):
            click.echo(line)


# ---- doctor --------------------------------------------------------------------------------------------
def _check(name: str, ok: bool | None, detail: str) -> dict[str, Any]:
    return {"check": name, "status": "ok" if ok else ("warn" if ok is None else "fail"), "detail": detail}


def doctor_report(cache_dir: Path | None = None, state_dir: Path | None = None, *, api_key: str | None = None,
                  online: bool = False) -> dict[str, Any]:
    """The checks of ``pgw sdk doctor`` (``ok`` is false when any check failed)."""
    import stat as st

    checks: list[dict[str, Any]] = []
    checks.append(_check("python", sys.version_info >= (3, 12), sys.version.split()[0]))
    try:
        import pgw_fast

        need = ("TripLease", "DecodeDriver", "trip_prime_output", "TripChannel")
        missing = [n for n in need if not hasattr(pgw_fast, n)]
        tls = hasattr(getattr(pgw_fast, "TripChannel", None), "connect_service_tls")
        checks.append(_check("native kernels", not missing,
                             "pgw_fast: native trip / decode drivers and p31 checks present" if not missing
                             else f"pgw_fast lacks {', '.join(missing)} (slower Python path; still exact)"))
        checks.append(_check("TLS trip lane", True if tls else None,
                             "native TCP+TLS lane client present" if tls else "no native TLS lane (stream lane used)"))
    except ImportError:
        checks.append(_check("native kernels", None, "pgw_fast not installed: the Python path is used (exact, slower)"))
    try:
        import pgw_ntt  # noqa: F401

        checks.append(_check("pks-v3 kernels", True, "pgw_ntt present"))
    except ImportError:
        checks.append(_check("pks-v3 kernels", None, "pgw_ntt not installed (mask factory uses slower kernels)"))
    cpus = available_cpus() or 1
    from pgw.sdk.options import default_mask_threads, default_mask_workers, physical_cores

    cores = physical_cores()
    checks.append(_check("cpus", cpus >= 2, f"{cpus} CPU(s), {cores} core(s); default mask factory (plain) up to "
                         f"{default_mask_workers(cores, 'plain')} worker(s) x {default_mask_threads('plain', cpus)} "
                         "thread(s) at the lowest priority (fewer when memory or the disk carry fewer: pgw setup "
                         "says what was chosen)"))
    lay = _layout(cache_dir, state_dir)
    for label, d in (("cache dir", lay.root), ("state dir", lay.state)):
        if d.exists():
            mode = st.S_IMODE(d.stat().st_mode)
            own = (not hasattr(os, "getuid")) or d.stat().st_uid == os.getuid()
            checks.append(_check(label, mode == 0o700 and own, f"{d} (mode {mode:o}{'' if own else ', other owner'})"))
        else:
            checks.append(_check(label, True, f"{d} (created on first use, 0700)"))
    probe = lay.root if lay.root.exists() else lay.root.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    checks.append(_check("disk", True if free >= 8 << 30 else None,
                         f"{free / 2**30:.1f} GiB free at {probe} (models and the mask stock need several GiB)"))
    key_text, stored = api_key, ""
    if key_text is None:
        from pgw.sdk.credentials import key_path, resolve_key

        try:
            key_text = resolve_key(None, state_dir)
            if key_text and not os.environ.get("PGW_API_KEY", "").strip():
                stored = f" (stored by pgw setup in {key_path(state_dir)})"
        except Exception as exc:
            checks.append(_check("stored api key", False, getattr(exc, "message", "unreadable")))
    key = None
    if key_text:
        from pgw.sdk.keys import parse_key

        try:
            key = parse_key(key_text)
            pin = f"pinned {key.ca_fingerprint_hex[:16]}..." if key.pinned else "not pinned"
            checks.append(_check("api key", True,
                                 f"valid format: key id {key.key_id_hex}, provider {key.service_url}, CA {pin}"
                                 + stored))
        except Exception as exc:
            checks.append(_check("api key", False, getattr(exc, "message", "invalid key")))
    else:
        checks.append(_check("api key", None, "none: run 'pgw setup' once, or set PGW_API_KEY"))
    if online and key is not None:
        from pgw.enroll.client import _fetch_pinned_ca

        try:
            _fetch_pinned_ca(key, None, 15.0)  # type: ignore[arg-type]
            checks.append(_check("provider", True, f"{key.service_url} reachable; CA matches the key's pin"
                                 if key.pinned else f"{key.service_url} reachable (no pin: loopback http)"))
        except Exception as exc:
            checks.append(_check("provider", False, getattr(exc, "message", type(exc).__name__)))
    return {"ok": all(c["status"] != "fail" for c in checks), "checks": checks}


def _user_key(state_dir: Path | None = None) -> str:
    """The API key of this user without asking: ``PGW_API_KEY``, else the one ``pgw setup`` stored (``""``: none).
    Never printed."""
    from pgw.sdk.credentials import resolve_key

    try:
        return (resolve_key(None, state_dir) or "").strip()
    except Exception as exc:
        raise click.ClickException(str(getattr(exc, "message", None) or type(exc).__name__)) from None


def _key_endpoint() -> tuple[str, str | None]:
    """``(service URL, pinned CA PEM or None)`` of the API key (``PGW_API_KEY``, else the stored one): the CA
    is fetched from the provider and accepted only when it matches the key's pin (nothing secret is sent; the key
    is never printed)."""
    from pgw.enroll.client import _fetch_pinned_ca
    from pgw.sdk.keys import parse_key

    try:
        key = parse_key(_user_key())
    except Exception as exc:
        raise click.UsageError(f"API key: {getattr(exc, 'message', 'invalid key')}") from None
    try:
        pem = _fetch_pinned_ca(key, None, 15.0)  # type: ignore[arg-type]
    except Exception as exc:
        raise click.ClickException(getattr(exc, "message", type(exc).__name__)) from None
    return key.service_url, pem


@sdk_group.command("netcheck")
@click.option("--url", "url", default=None,
              help="Provider service URL (default: PGW_SERVICE_URL / PGW_BASE_URL, else the URL in PGW_API_KEY)")
@click.option("--seconds", type=float, default=4.0, show_default=True, help="Length of each loaded test")
@click.option("--ca-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="CA bundle for an https:// URL (default: the system's; the key's pinned CA for the key's URL)")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
def netcheck_cmd(url: str | None, seconds: float, ca_file: Path | None, as_json: bool) -> None:
    """Line check: idle and loaded RTT (bufferbloat grade), throughput, Wi-Fi vs wired and advice with the modelled
    tok/s. Local only: nothing is sent anywhere except the probe traffic to the provider endpoint itself (the API key
    only names the endpoint and its pinned CA; it is never sent or printed)."""
    import ssl

    from pgw.sdk.netcheck import env_base_url, format_report, line_check

    base = url or env_base_url()
    ctx = ssl.create_default_context(cafile=str(ca_file)) if ca_file else None
    if not base and _user_key():
        base, pinned = _key_endpoint()
        if pinned is not None and ctx is None:
            ctx = ssl.create_default_context(cadata=pinned)  # the key's pinned CA only, no system trust store
    if not base:
        raise click.UsageError("pass --url, or run 'pgw setup' once, or set PGW_API_KEY (or PGW_SERVICE_URL)")
    rep = line_check(base, seconds=seconds, ssl_context=ctx)
    click.echo(json.dumps(rep.as_dict(), indent=2) if as_json else format_report(rep))


@sdk_group.command("doctor")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
@click.option("--state-dir", type=click.Path(path_type=Path), default=None)
@click.option("--online", is_flag=True, help="Also contact the provider and check its CA against the key's pin")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
def doctor_cmd(cache_dir: Path | None, state_dir: Path | None, online: bool, as_json: bool) -> None:
    """Check the installation for the client library (the API key comes from PGW_API_KEY and is never printed)."""
    rep = doctor_report(cache_dir, state_dir, online=online)
    if as_json:
        click.echo(json.dumps(rep, indent=2))
    else:
        for c in rep["checks"]:
            click.echo(f"[{c['status']:>4}] {c['check']}: {c['detail']}")
        click.echo("ok" if rep["ok"] else "problems found")
    if not rep["ok"]:
        sys.exit(1)


# ---- clear-halt ----------------------------------------------------------------------------------------
_CLEAR_WARNING = (
    "WARNING: this re-opens masked traffic to a provider whose answers FAILED the integrity checks.\n"
    "An honest provider never fails them: a failure means wrong or tampered results. Clear the halt only after\n"
    "investigating (provider incident report, service logs, a changed provider deployment). Processes that are\n"
    "already running keep the model blocked until they restart or call reset_integrity_breaker().")


@sdk_group.command("clear-halt")
@click.option("--model", "model", required=True, help="Model whose integrity halt to clear")
@click.option("--key-id", default=None, help="Only this SDK key (16 hex digits, see pgw sdk status); default: every "
              "key with a halt of the model")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None,
              help="Default: PGW_STATE_DIR, else $XDG_STATE_HOME/pgw or ~/.local/state/pgw")
@click.option("--note", default="", help="Why the halt is cleared (kept in the halt record's event log)")
@click.option("--yes", is_flag=True, help="Confirm that the provider was investigated")
def clear_halt_cmd(model: str, key_id: str | None, state_dir: Path | None, note: str, yes: bool) -> None:
    """Clear the persisted integrity halt of a model (operator action, after investigating the provider).

    After an integrity failure of the provider the client library blocks the model for this API key, and the block
    survives restarts (it is stored, MAC-protected, in the state directory). A halt record that was modified or
    whose MAC key is missing also blocks the model (fail closed) and is cleared the same way."""
    import re

    from pgw.sdk.halt import clear_halt
    from pgw.sdk.options import canonical_model

    try:
        name = canonical_model(model)
    except Exception as exc:
        raise click.BadParameter(getattr(exc, "message", str(exc)), param_hint="--model") from None
    if key_id is not None and not re.fullmatch(r"[0-9a-f]{16}", key_id):
        raise click.BadParameter("expected 16 lowercase hex digits", param_hint="--key-id")
    click.echo(_CLEAR_WARNING, err=True)
    if not yes:
        raise click.UsageError("investigate the compute provider first, then pass --yes")
    lay = _layout(None, state_dir)
    cleared = clear_halt(lay.state, name, key_id=key_id, note=note)
    if not cleared:
        click.echo(f"no integrity halt of {name} recorded under {lay.state}")
        return
    for c in cleared:
        extra = f" (record was unverifiable: {c['tampered']})" if c.get("tampered") else ""
        click.echo(f"cleared {name} for key {c['key_id']}: {c['failures']} integrity failure(s) recorded{extra}")


# ---- prepare -------------------------------------------------------------------------------------------
@sdk_group.command("prepare")
@click.option("--model", "models", multiple=True, required=True, help="Model to prepare (repeatable)")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None,
              help="Default: PGW_CACHE_DIR or ~/.cache/pgw")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
@click.option("--no-hint", is_flag=True, help="pks-v3: artifacts and weights only (the factory builds the hint on "
              "first use)")
@click.option("--threads", type=int, default=0, help="CPU threads for the pks-v3 hint build (default: every core)")
@click.option("--mask-scheme", type=click.Choice(["auto", "plain", "pks-v3", "mlwe"]), default=None,
              help="As the client's mask_scheme option (default PGW_MASK_SCHEME or auto = plain); use the clients' "
              "setting")
@click.option("--stock-slots", type=click.IntRange(min=0), default=None,
              help="Mask slots to make before returning (default with plain masks: one typical request, 256 prompt + "
              "256 answer tokens, times spec_rows with speculation; encrypted schemes: 0). 0: none")
@click.option("--stock-timeout", type=float, default=None, help="Seconds to wait for that stock (default "
              "ready_timeout_s, 1800)")
@click.option("--masked-head", type=click.Choice(["auto", "on", "off"]), default=None,
              help="As the client's masked_head option (default auto); use the clients' setting")
@click.option("--pin", "pins", multiple=True, metavar="MODEL=FINGERPRINT",
              help="Extra fingerprint pin, as the client's model_fingerprints (repeatable)")
@click.option("--factory-weights", type=click.Choice(["pack", "stream"]), default=None,
              help="As the client's factory_weights option (default PGW_FACTORY_WEIGHTS or pack): 'stream' keeps no "
              "int8 weights (no factory pack; the hint is built from the streamed weights now)")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable summary")
def prepare_cmd(models: tuple[str, ...], cache_dir: Path | None, state_dir: Path | None, no_hint: bool, threads: int,
                mask_scheme: str | None, stock_slots: int | None, stock_timeout: float | None, masked_head: str | None,
                pins: tuple[str, ...], factory_weights: str | None, as_json: bool) -> None:
    """One-time setup of a model ahead of the first request: artifacts and weights, then (plain masks, the default) a
    small ready stock of masks made on this machine, or (pks-v3) the one-time hint on every core; resumable (run it
    again after an interruption). The API key comes from PGW_API_KEY and is never printed.

    To set up on a big host once and copy: run this there, then copy <cache>/models/<fingerprint[:16]> (and, pks-v3,
    <cache>/keys/pks-hint.key) to the same places on the application hosts (details: pgw.sdk.prepare)."""
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.prepare import prepare

    if threads > 0:
        os.environ["PGW_PKS_THREADS"] = str(threads)
        import torch

        torch.set_num_threads(threads)
    fps: dict[str, str] = {}
    for p in pins:
        name, sep, fp = p.partition("=")
        if not sep or not name.strip() or not fp.strip():
            raise click.BadParameter(f"--pin expects MODEL=FINGERPRINT, not {p!r}")
        fps[name.strip().lower()] = fp.strip().lower()
    opts = SDKOptions.from_env(cache_dir=cache_dir, state_dir=state_dir, masked_head=masked_head,
                               model_fingerprints=fps or None, factory_weights=factory_weights,
                               mask_scheme=mask_scheme)
    last: dict[str, Any] = {"t": 0.0, "stage": ""}

    def say(line: str) -> None:
        now, stage = time.monotonic(), line.split(":")[0]
        if stage != last["stage"] or now - float(last["t"]) > 2.0:
            last.update(t=now, stage=stage)
            click.echo(f"  {line}", err=True)

    out = []
    for m in models:
        click.echo(f"preparing {m} ...", err=True)
        r = prepare(m, options=opts, progress=say, build_hint=False if no_hint else None, stock_slots=stock_slots,
                    stock_timeout_s=stock_timeout)
        out.append(r)
        if not as_json:
            if r["mask_scheme"] == "pks-v3":
                masks = ("hint " + ("ready" if r["hint_dir"] else "not built (the factory builds it on first use)")
                         + f" ({r.get('hint_dir_bytes', 0) / 1e9:.2f} GB)")
            else:
                masks = f"{r['mask_scheme']} masks (no hint)"
            if r.get("stock_target_slots"):
                masks += f", {r['stock_slots']} mask slots in stock ({r['stock_seconds']:.0f} s)"
            click.echo(f"{r['model']}: fingerprint {r['fingerprint'][:12]}, masked head {r['masked_head']}, {masks}, "
                       f"{r['seconds']:.0f} s; pack {r.get('pack_bytes', 0) / 1e9:.2f} GB, factory pack "
                       + (f"{r.get('factory_pack_bytes', 0) / 1e9:.2f} GB" if r.get("factory_weights") != "stream"
                          else "none (factory_weights=stream)"))
    if as_json:
        click.echo(json.dumps(out, indent=2))


# ---- setup ---------------------------------------------------------------------------------------------
@sdk_group.command("setup")
@click.option("--model", "model", default=None,
              help="Model to set up (default: the service's default model for your key: qwen2.5-7b-instruct when "
              "served, else the first model that is not a variant; a faster variant such as "
              "qwen2.5-7b-instruct-fast is never the default next to another model: name it to opt in)")
@click.option("--api-key-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="File holding the API key (default: PGW_API_KEY, else the stored key, else a hidden prompt "
              "whose answer is stored for later processes); the key is never printed")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None,
              help="Default: PGW_CACHE_DIR or ~/.cache/pgw")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
@click.option("--provider-masks/--no-provider-masks", "assist", default=None,
              help="Allow provider-assisted pks-v3 masks when the link is fast enough and this machine's CPUs are "
              "short (default: PGW_MASK_ASSIST, off). The provider never receives masks either way")
@click.option("--streams", type=click.IntRange(min=1, max=256), default=1, show_default=True,
              help="Answers generated at once that the mask supply should carry")
@click.option("--stock-slots", type=click.IntRange(min=0), default=None,
              help="Mask slots to make now (default: one typical request; 0: none)")
@click.option("--stock-timeout", type=float, default=None, help="Seconds to wait for that stock (default 1800)")
@click.option("--pin", "pins", multiple=True, metavar="MODEL=FINGERPRINT",
              help="Extra fingerprint pin, as the client's model_fingerprints (repeatable)")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable summary (no secrets)")
@click.option("--verbose", "-v", is_flag=True, help="Every machine detail: CPU features, link numbers, the mask plan, "
              "the placement, CPU and idle-state checks, the performance profile")
def setup_cmd(model: str | None, api_key_file: Path | None, cache_dir: Path | None, state_dir: Path | None,
              assist: bool | None, streams: int, stock_slots: int | None, stock_timeout: float | None,
              pins: tuple[str, ...], as_json: bool, verbose: bool) -> None:
    """From an API key to a machine ready for the first call: checks the machine, measures the link, fetches and
    verifies the model, sizes and starts the mask supply, fills a first stock, and prints the expected speed and
    the code to copy. Safe to run again.

    The key is read from PGW_API_KEY, --api-key-file, the key stored by an earlier run, or a hidden prompt, and
    is never printed. A key typed at the prompt is checked against the service and stored for later processes of
    this user (0600, in the private state directory); 'pgw logout' removes it."""
    from pgw.core.errors import PGWError
    from pgw.sdk.keys import parse_key
    from pgw.sdk.options import SDKOptions
    from pgw.sdk.setup import run_setup

    _quiet_logs(verbose)
    typed = False
    if api_key_file is not None:
        key_text = api_key_file.read_text(encoding="utf-8").strip()
    else:
        key_text = _user_key(state_dir)
    if not key_text:
        if not sys.stdin.isatty():
            raise click.ClickException("no API key: set PGW_API_KEY (or run 'pgw setup' in a terminal and paste "
                                       "the key when it asks)")
        key_text = "".join(click.prompt("Paste your API key", hide_input=True, err=True).split())
        typed = True
    try:
        parse_key(key_text)
    except Exception as exc:
        raise click.ClickException(f"API key: {_scrub(str(getattr(exc, 'message', None) or 'invalid'), key_text)}"
                                   ) from None
    fps: dict[str, str] = {}
    for p in pins:
        name, sep, fp = p.partition("=")
        if not sep or not name.strip() or not fp.strip():
            raise click.BadParameter(f"--pin expects MODEL=FINGERPRINT, not {p!r}")
        fps[name.strip().lower()] = fp.strip().lower()
    opts = SDKOptions.from_env(cache_dir=cache_dir, state_dir=state_dir, model_fingerprints=fps or None)
    if model is None or typed:  # asks the service with the key: a wrong, revoked or foreign key stops here
        served = _served_models(key_text, opts)
        if model is None:
            model = default_setup_model(served)
    if typed:
        from pgw.sdk.credentials import store_key

        try:
            where = store_key(key_text, opts.state_dir)
        except Exception as exc:
            raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
        click.echo(f"Key accepted and saved for this user ({where}, readable by you only; 'pgw logout' removes "
                   "it).", err=True)
    last: dict[str, Any] = {"t": 0.0, "stage": ""}

    def progress(line: str) -> None:
        now, stage = time.monotonic(), line.split(":")[0]
        if stage != last["stage"] or now - float(last["t"]) > 2.0:
            last.update(t=now, stage=stage)
            click.echo(f"      {line}", err=True)

    def say(line: str) -> None:
        if not verbose and not line.startswith("Ready."):  # the verdict comes last, after everything else
            click.echo(line, err=as_json)

    def detail(line: str) -> None:
        if verbose:
            click.echo(line, err=as_json)

    try:
        rec = run_setup(model, api_key=key_text, options=opts, say=say, detail=detail, progress=progress,
                        allow_assist=assist, streams=streams, stock_slots=stock_slots,
                        stock_timeout_s=stock_timeout)
    except PGWError as exc:
        raise click.ClickException(_scrub(exc.message, key_text)) from None
    except Exception as exc:  # SDK errors (PGWAPIError) carry a message; nothing here may echo the key
        raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
    if as_json:
        click.echo(json.dumps({k: v for k, v in rec.items() if k != "snippet"}, indent=2, default=str))
        return
    for line in rec["summary"]:
        if line.startswith("Ready."):
            click.echo(line)
    click.echo("")
    for line in str(rec["snippet"]).splitlines():
        click.echo(f"    {line}")
    for line in rec["extra_env"]:
        click.echo("")
        click.echo(f"Add to your environment: {line}")


def _quiet_logs(verbose: bool) -> None:
    """The default view of ``pgw setup`` is its few plain lines: the library's INFO and WARNING log lines (dozens,
    on stderr) are kept for ``--verbose`` or an explicit ``--log-level`` / ``PGW_LOG_LEVEL``. What the customer
    can act on is said by the setup itself, as a "Warning: ... Fix: ..." line."""
    import logging

    if verbose:
        return
    ctx = click.get_current_context(silent=True)
    top = ctx.find_root() if ctx is not None else None
    if top is None or top is ctx or "log_level" not in top.params:
        return  # not started through `pgw` (tests calling the command directly): leave logging alone
    if top.get_parameter_source("log_level") == click.core.ParameterSource.DEFAULT:
        logging.getLogger().setLevel(logging.ERROR)


def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "[API key]") if secret else text


def _served_models(key_text: str, opts: Any) -> list[str]:
    """The supported models the service serves to this key, in the service's order. Asking is also the check of a
    key: a wrong, revoked or expired one is refused here, with the service's reason."""
    from pgw.sdk.engine import Engine
    from pgw.sdk.keys import parse_key
    from pgw.sdk.options import SUPPORTED_MODELS

    try:
        eng = Engine(parse_key(key_text), opts)
    except Exception as exc:
        raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
    try:
        return [str(m) for m in eng.call(eng.list_models()) if m in SUPPORTED_MODELS]
    except Exception as exc:
        raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
    finally:
        eng.close()


def _only_model(key_text: str, opts: Any) -> str:
    """The model to use when none was named (:func:`default_setup_model` of what the key serves)."""
    return default_setup_model(_served_models(key_text, opts))


def default_setup_model(served: list[str]) -> str:
    """The model ``pgw setup`` takes without ``--model``: the service's default for the key
    (:func:`pgw.sdk.options.default_model`, the rule the platform's quickstart page shows): ``qwen2.5-7b-instruct``
    when served, else the first served model that is not a variant, else the first served one. A variant (such as
    ``qwen2.5-7b-instruct-fast``) is an opt-in with a long first-use setup: ``--model`` names it."""
    from pgw.sdk.options import default_model

    pick = default_model(served)
    if pick is None:
        raise click.ClickException("your key serves no model this version of the library supports: upgrade "
                                   "pgw-sdk, or ask us which models your key includes")
    if len(served) > 1:
        click.echo(f"      {pick} is set up (the default); also served: "
                   f"{', '.join(m for m in served if m != pick)} (pgw setup --model NAME)", err=True)
    return pick


@sdk_group.command("logout")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
def logout_cmd(state_dir: Path | None) -> None:
    """Remove the API key that 'pgw setup' stored for this user. Model data and masks stay; processes that get
    the key from PGW_API_KEY are not affected."""
    from pgw.sdk.credentials import key_path, remove_key

    path = key_path(state_dir)
    if remove_key(state_dir):
        click.echo(f"The stored API key was removed ({path}).")
    else:
        click.echo(f"No stored API key ({path} does not exist).")
    if os.environ.get("PGW_API_KEY", "").strip():
        click.echo("PGW_API_KEY is still set in this shell's environment.")


# ---- mask box ------------------------------------------------------------------------------------------
@sdk_group.command("join-mask-box")
@click.argument("pairing", required=False)
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
@click.option("--check/--no-check", default=True, show_default=True,
              help="Connect once and check the box's certificate against the pin (no pairing yet)")
@click.option("--leave", is_flag=True, help="Forget the stored pairing string (the local factory is used again)")
def join_mask_box_cmd(pairing: str | None, state_dir: Path | None, check: bool, leave: bool) -> None:
    """Use your organisation's mask box for every client of this user: store its pairing string (0600).

    The string comes from your administrator ('pgw maskbox pairing-code'). Clients then pair on their next start,
    pull their masks from the box and run no mask factory of their own. PGW_MASK_BOX overrides the stored string."""
    from pgw.core.errors import ConfigError, IntegrityError
    from pgw.maskbox.common import BoxHTTP, PairingString
    from pgw.sdk.cache import default_state_dir
    from pgw.sdk.maskbox import JOIN_FILE, write_joined

    root = Path(state_dir).expanduser() if state_dir is not None else default_state_dir()
    if leave:
        (root / JOIN_FILE).unlink(missing_ok=True)
        click.echo("mask box pairing string removed; clients use the local mask factory again")
        return
    if not pairing:
        if not sys.stdin.isatty():
            pairing = sys.stdin.readline().strip()
        else:
            pairing = click.prompt("Mask box pairing string (pgwmb1:...)", hide_input=True)
    try:
        p = PairingString.parse(pairing or "")
    except ConfigError as exc:
        raise click.ClickException(exc.message) from None
    if check:
        try:
            hello = BoxHTTP.from_pairing(p, timeout_s=10.0).json("GET", "/hello")
        except IntegrityError as exc:
            raise click.ClickException(exc.message) from None
        except OSError as exc:
            raise click.ClickException(f"cannot reach the mask box at {p.address} ({exc}); check the network, or "
                                       "store it anyway with --no-check") from None
        click.echo(f"mask box {hello.get('box_id')} at {p.address}: certificate matches the pin", err=True)
    path = write_joined(root, p.format())
    click.echo(f"joined: stored in {path}; the next client start pairs with the box and pulls its masks from it "
               "(no local mask factory)")


# ---- the OpenAI-compatible port and the idle-state helper -------------------------------------------------------
#: the limits of ``pgw sdk serve`` (:class:`pgw.sdk.serve_guard.ServeLimits`): field, flag, help. Each is also
#: PGW_SERVE_<FIELD> in the environment; the defaults are in docs/sdk/configuration.md
_SERVE_LIMITS: tuple[tuple[str, str, str], ...] = (
    ("forwarded_hops", "--forwarded-hops", "With --front-door proxy: how many proxies of your own stand in front "
     "of this port; the caller's address is that many entries from the right of X-Forwarded-For (default 1)"),
    ("auth_failures", "--auth-failures", "Wrong tokens one address may send before its first lockout (default 10)"),
    ("auth_lockout_max_s", "--auth-lockout-max-s", "Longest lockout of an address in seconds; it doubles from 1 s "
     "(default 900)"),
    ("auth_failures_per_min", "--auth-failures-per-min", "Wrong tokens per minute from all addresses before only "
     "known callers are listened to (default 120)"),
    ("rate_per_min", "--rate-per-min", "Requests per minute with one token (default 600)"),
    ("rate_total_per_min", "--rate-total-per-min", "Requests per minute overall (default 1200)"),
    ("max_requests", "--max-requests", "Requests in progress with one token (default 32)"),
    ("max_requests_total", "--max-requests-total", "Requests in progress overall (default 64)"),
    ("max_connections", "--max-connections", "Open connections (default 256)"),
    ("max_header_bytes", "--max-header-bytes", "Request line and headers together, bytes (default 32768)"),
    ("header_timeout_s", "--header-timeout-s", "Seconds for a request's headers to arrive (default 10)"),
    ("body_timeout_s", "--body-timeout-s", "Seconds for a request's body to arrive (default 120)"),
    ("idle_timeout_s", "--idle-timeout-s", "Seconds an idle connection stays open (default 120)"),
    ("token_grace_min", "--token-grace-min", "Minutes the previous token stays valid after --token-file changed "
     "(default 15; 0: it ends at once)"),
    ("origin_secret_grace_min", "--origin-secret-grace-min", "Minutes the previous origin secret stays valid after "
     "--origin-secret-file changed (default 60; 0: it ends at once)"),
)


def _serve_limit_options(fn: Any) -> Any:
    """The flags of :data:`_SERVE_LIMITS` plus ``--access-log``; a flag that is not given leaves the environment
    variable (or the default) in force."""
    from dataclasses import fields

    from pgw.sdk.serve_guard import ServeLimits

    kinds = {f.name: type(f.default) for f in fields(ServeLimits)}
    fn = click.option("--access-log/--no-access-log", "access_log", default=None,
                      help="One line of metadata per request on standard output, never content (default: on)")(fn)
    for name, flag, text in reversed(_SERVE_LIMITS):
        kind: Any = click.IntRange(min=0) if kinds[name] is int else click.FloatRange(min=0)
        fn = click.option(flag, name, type=kind, default=None, help=text)(fn)
    return fn


def _serve_guard(token_file: Path | None, limit_flags: dict[str, Any], trusted_proxy: bool = False,
                 front_door: str | None = None, origin_secret_file: Path | None = None) -> Any:
    """The limits (flags, else PGW_SERVE_*, else the defaults), the token file, the front door and the access log
    of one server. ``front_door`` (--front-door) says what stands in front; without it, ``trusted_proxy``
    (--trusted-proxy) means one proxy, or with --forwarded-hops 0 a load balancer that ends TLS and adds no header
    (:meth:`pgw.sdk.serve_guard.FrontDoor.from_settings`).
    SIGHUP makes the server re-read the token file at once (it also notices a change by itself within a second)."""
    import signal

    from pgw.sdk.serve_guard import ServeGuard, ServeLimits

    try:
        env = {**os.environ, **({"PGW_SERVE_TRUSTED_PROXY": "1"} if trusted_proxy else {})}
        guard = ServeGuard(token_file=token_file, limits=ServeLimits.from_env(env, **limit_flags),
                           front_door=front_door, origin_secret_file=origin_secret_file, tls_in_front=trusted_proxy)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    if hasattr(signal, "SIGHUP"):
        with contextlib.suppress(ValueError):  # not the main thread (a test): no signal, the file check remains
            signal.signal(signal.SIGHUP, lambda *_: guard.tick(force=True))
    return guard


def _serve_options(prefix_cache: str, chat: bool, model: str | None, **kw: Any) -> tuple[Any, str]:
    """The client options of ``pgw sdk serve`` and a line about conversation reuse to print (or ``""``).

    ``--prefix-cache auto`` with PGW Chat served: reuse of a conversation's earlier turns is on (the library's own
    default stays as it is), unless the configuration cannot have it (a schedule other than ``standard``, a fused
    model variant): then the library's default applies and the line says why. ``on`` / ``off`` are taken as given.
    The cache's memory is sized from the machine and the model unless ``PGW_PREFIX_CACHE_MB`` is set."""
    from pgw.sdk.options import MODEL_VARIANTS, SDKOptions, canonical_model

    more: dict[str, Any] = {}
    if not os.environ.get("PGW_PREFIX_CACHE_MB", "").strip():
        more["prefix_cache_mb"] = "auto"
    if prefix_cache != "auto":
        return SDKOptions.from_env(**kw, **more, prefix_cache=prefix_cache == "on"), ""
    if not chat:
        return SDKOptions.from_env(**kw, **more), ""
    base = SDKOptions.from_env(**kw, **more)
    why = ""
    if base.schedule != "standard":
        why = f"schedule {base.schedule!r}"
    elif model is not None and canonical_model(model) in MODEL_VARIANTS:
        why = f"model {canonical_model(model)}"
    if why:
        return base, f"note: earlier turns of a conversation are not reused ({why} does not combine with it)"
    return (SDKOptions.from_env(**kw, **more, prefix_cache=True),
            "conversation reuse: on (a follow-up runs only its new tokens; the provider can tell that a request "
            "continued an earlier one and how many tokens were new; --prefix-cache off turns it off)")


@sdk_group.command("serve")
@click.option("--model", default=None, help="Model used when a request names none (default: as pgw setup, the "
              "service's default model for your key), prepared before the port opens")
@click.option("--host", default="127.0.0.1", show_default=True, help="Address to listen on")
@click.option("--port", type=click.IntRange(min=0, max=65535), default=8000, show_default=True)
@click.option("--api-key-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="File holding the API key (default: PGW_API_KEY, else the key pgw setup stored); never printed")
@click.option("--token-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="File holding a bearer token every request must carry (default: none; restrict the port with "
              "your network)")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None,
              help="Default: PGW_CACHE_DIR or ~/.cache/pgw")
@click.option("--state-dir", type=click.Path(path_type=Path), default=None, help="Default: PGW_STATE_DIR")
@click.option("--pin", "pins", multiple=True, metavar="MODEL=FINGERPRINT",
              help="Extra fingerprint pin, as the client's model_fingerprints (repeatable)")
@click.option("--chat/--no-chat", "chat", default=True, show_default=True,
              help="Serve PGW Chat (the web chat with document upload) under /chat on the same port; its sign-in "
              "takes the bearer token")
@click.option("--chat-document-tokens", type=click.IntRange(min=0), default=None,
              help="Tokens of attached documents one chat message may bring (default 4000, or with "
              "PGW_PROMPT_STREAM=1 what the model's context allows; never more than half the context; larger "
              "documents are searched for the passages closest to the question)")
@click.option("--chat-preview", is_flag=True, envvar="PGW_CHAT_PREVIEW",
              help="Public preview mode of the chat, for a link that anyone may open: every browser session has "
              "its own conversations and documents, in memory only; the page says that the client for the "
              "preview runs on this server (which sees the visitors' text); answers, prompts and requests per "
              "client address are limited (PGW_CHAT_PREVIEW_MAX_TOKENS 512, _PROMPT_TOKENS 4000, _RATE_PER_MIN 6; "
              "the full list is in docs/sdk/configuration.md). The API on this port is unchanged "
              "[PGW_CHAT_PREVIEW=1]")
@click.option("--prefix-cache", type=click.Choice(["auto", "on", "off"]), default="auto", show_default=True,
              envvar="PGW_SERVE_PREFIX_CACHE",
              help="Reuse the earlier turns of a conversation: a follow-up on a long document then runs only its "
              "new tokens. With it the provider can tell that a request began with the same tokens as an earlier "
              "one of this port (it continued a conversation) and how many of its tokens were new; nothing about "
              "what they are. auto: on when PGW Chat is served (the default), else the library's default; off: "
              "never. Memory: PGW_PREFIX_CACHE_MB, by default from this machine's memory and the model "
              "[PGW_SERVE_PREFIX_CACHE]")
@click.option("--trusted-proxy", is_flag=True, envvar="PGW_SERVE_TRUSTED_PROXY",
              help="Every request comes through a reverse proxy of your own that ends TLS: believe its "
              "X-Forwarded-Proto, X-Forwarded-Host and X-Forwarded-For (the "
              "chat's cookie, Origin check and "
              "sign-in limit use them). Never set it when clients can reach the port directly. The same as "
              "--front-door proxy; with --forwarded-hops 0 the same as --front-door tls "
              "[PGW_SERVE_TRUSTED_PROXY=1]")
@click.option("--front-door", type=click.Choice(["direct", "tls", "cloudfront", "proxy"]), default=None,
              envvar="PGW_SERVE_FRONT_DOOR",
              help="What stands in front of this port, which decides the forwarded headers that are believed. "
              "direct (default): nothing, none. tls: a load balancer that ends TLS and adds no header (an AWS "
              "Network Load Balancer with a certificate): https, none. cloudfront: Amazon CloudFront: its "
              "X-Forwarded-For entry and CloudFront-Forwarded-Proto, on requests that carry the origin secret. "
              "proxy: --forwarded-hops proxies of your own: X-Forwarded-For, -Proto and -Host "
              "[PGW_SERVE_FRONT_DOOR]")
@click.option("--origin-secret-file", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              envvar="PGW_SERVE_ORIGIN_SECRET_FILE",
              help="File holding the secret the front door adds to every request it passes on, in the header "
              "X-PGW-Origin-Verify (required with --front-door cloudfront, optional with proxy). A request "
              "without it is treated as --front-door direct. Re-read when it changes "
              "[PGW_SERVE_ORIGIN_SECRET_FILE]")
@click.option("--public-url", default=None, envvar="PGW_SERVE_PUBLIC_URL", metavar="URL",
              help="The address people reach this endpoint under (https://host[:port]). With it and the chat, "
              "the endpoint tells the service where its chat is, its name, its model and whether it is ready, "
              "at start and every minute, so that the platform's Chat page lists it. Nothing else is sent: no "
              "token, nothing of a conversation [PGW_SERVE_PUBLIC_URL]")
@click.option("--name", "endpoint_name", default=None, envvar="PGW_SERVE_NAME", metavar="NAME",
              help="The endpoint's name on the platform's Chat page (letters, digits, . _ -; default: this "
              "machine's host name; a launched stack sets its stack name) [PGW_SERVE_NAME]")
@click.option("--register/--no-register", "register", default=True, envvar="PGW_SERVE_REGISTER",
              help="With --public-url: tell the service the chat's address (default). --no-register: tell it "
              "nothing; the platform's Chat page then opens the chat from an address you type there "
              "[PGW_SERVE_REGISTER]")
@click.option("--platform-url", default=None, envvar="PGW_SERVE_PLATFORM_URL", metavar="URL",
              help="The address of the PGW platform (https://host/platform). The chat then shows the platform's "
              "navigation as plain links to it; nothing is loaded from there [PGW_SERVE_PLATFORM_URL]")
@_serve_limit_options
def serve_cmd(model: str | None, host: str, port: int, api_key_file: Path | None, token_file: Path | None,
              cache_dir: Path | None, state_dir: Path | None, pins: tuple[str, ...], chat: bool,
              chat_document_tokens: int | None, chat_preview: bool, prefix_cache: str, trusted_proxy: bool,
              front_door: str | None,
              origin_secret_file: Path | None, public_url: str | None, endpoint_name: str | None, register: bool,
              platform_url: str | None, **limit_flags: Any) -> None:
    """Serve the client library on an OpenAI-compatible HTTP port (POST /v1/chat/completions, GET /v1/models,
    GET /healthz) for applications on this machine or in your network, and PGW Chat under /chat for people. Run
    'pgw setup' first. Prompts and answers are plaintext on this port: keep it inside your own network.

    The token file is re-read when it changes (the previous token stays valid for --token-grace-min). The limits
    below are also PGW_SERVE_* environment variables."""
    from pgw.core.proc_tuning import apply_malloc_tuning
    from pgw.sdk import profile
    from pgw.sdk.client import OpenAI
    from pgw.sdk.keys import parse_key
    from pgw.sdk.options import canonical_model
    from pgw.sdk.serve import keep_memory_private, make_chat, make_server

    apply_malloc_tuning()
    keep_memory_private()  # the key and the token are in this process: no other process of this user may read it
    chat_url = platform = None
    preview = None
    if chat and chat_preview:
        from pgw.chat.preview import PreviewLimits

        try:
            preview = PreviewLimits.from_env()
        except ValueError as exc:
            raise click.ClickException(str(exc)) from None
    try:
        if (public_url or "").strip():
            from pgw.sdk.presence import chat_address

            chat_url = chat_address(public_url or "")
        if (platform_url or "").strip():
            from pgw.chat.server import platform_address

            platform = platform_address(platform_url or "")
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from None
    if api_key_file is not None:
        key_text = api_key_file.read_text(encoding="utf-8").strip()
    else:
        key_text = _user_key(state_dir)
    if not key_text:
        raise click.ClickException("no API key: run 'pgw setup' once, set PGW_API_KEY or pass --api-key-file")
    fps: dict[str, str] = {}
    for p in pins:
        pinned, sep, fp = p.partition("=")
        if not sep or not pinned.strip() or not fp.strip():
            raise click.BadParameter(f"--pin expects MODEL=FINGERPRINT, not {p!r}")
        fps[pinned.strip().lower()] = fp.strip().lower()
    okw: dict[str, Any] = {"cache_dir": cache_dir, "state_dir": state_dir, "model_fingerprints": fps or None}
    try:
        opts, prefix_note = _serve_options(prefix_cache, chat, model, **okw)
    except ValueError as exc:  # e.g. --prefix-cache on with PGW_SCHEDULE=fused
        raise click.ClickException(str(exc)) from None
    try:
        if model is None:
            model = _only_model(key_text, opts)
            opts, prefix_note = _serve_options(prefix_cache, chat, model, **okw)  # the key's model is known now
        name = canonical_model(model)
        if prefix_note:
            click.echo(prefix_note, err=True)
        # the machine profile pgw setup chose, before any thread of the client starts: under the same-zone profile
        # this process stays on the decode CPUs and the mask factory on its own
        rec = profile.apply(opts.state_dir, name, parse_key(key_text).service_url)
        if rec.get("name") == profile.SAME_ZONE and os.environ.get(profile.ENV_PIN, "").strip() != "0":
            profile.pin_process()
        guard = _serve_guard(token_file, limit_flags, trusted_proxy, front_door, origin_secret_file)
        token = guard.tokens.current
        client = OpenAI(api_key=key_text, options=opts)
    except click.ClickException:
        raise
    except Exception as exc:
        raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
    if host not in ("127.0.0.1", "::1", "localhost") and not token:
        click.echo(f"note: listening on {host} without a token: anyone who can reach this port can read answers; "
                   "keep it inside your own network", err=True)
    local = host in ("127.0.0.1", "::1", "localhost")
    chat_app, chat_note = None, ""
    if chat:
        from pgw.sdk.cache import CacheLayout

        state = CacheLayout(cache_dir, state_dir).state
        chat_token = token
        if not chat_token and local:  # nobody chose a token: one of our own, readable by this user only
            from pgw.core.fileio import atomic_write_text
            from pgw.sdk.cache import ensure_private_dir

            chat_token = secrets.token_urlsafe(32)
            ensure_private_dir(state / "chat")
            atomic_write_text(state / "chat" / "access-token", chat_token + "\n", mode=0o600)
            chat_note = f"; sign in with the token in {state / 'chat' / 'access-token'}"
        if not chat_token:
            click.echo("note: the chat under /chat is off: on an address other than 127.0.0.1 it needs "
                       "--token-file (its sign-in takes that token)", err=True)
        elif len(chat_token) < 32:
            click.echo("note: the chat under /chat is off: its sign-in needs a token of at least 32 characters",
                       err=True)
        else:
            try:
                chat_app = make_chat(client, token=chat_token, model=name, state_dir=state,
                                     doc_tokens=chat_document_tokens, front_door=guard.front_door,
                                     platform_url=platform, preview=preview)
            except Exception as exc:  # the API must not fail to start because of the chat
                click.echo(f"note: the chat under /chat is off ({type(exc).__name__})", err=True)
    srv = make_server(client, host, port, model=name, token=token, chat=chat_app, guard=guard)
    presence = None
    ready = threading.Event()
    if chat_app is not None and chat_url and register:
        # the platform's Chat page lists this endpoint: its chat's address and its state, nothing else
        import socket

        from pgw.sdk.presence import Presence
        from pgw.sdk.presence import endpoint_name as clean_name

        def endpoint_state() -> tuple[str, float | None]:
            return ("ready", None) if ready.is_set() else ("setup", _setup_share(client, name))

        presence = Presence(lambda: client._engine.session, name=clean_name(endpoint_name or socket.gethostname()),
                            chat_url=chat_url, model=name, state=endpoint_state).start()
        click.echo(f"registered with the service as {presence.name!r}: {chat_url} (--no-register turns it off)",
                   err=True)
    try:
        click.echo(f"preparing {name} ...", err=True)
        client.warmup(name)
        ready.set()
        if presence is not None:
            presence.kick()
        click.echo(f"ready: http://{host}:{srv.server_address[1]}/v1 (model {name})", err=True)
        click.echo(f"front door: {guard.front_door.kind} ({guard.front_door.describe()})", err=True)
        if chat_app is not None:
            click.echo(f"chat:  http://{host}:{srv.server_address[1]}/chat/{chat_note or '; sign in with the token'}",
                       err=True)
            if chat_app.preview is not None:
                p = chat_app.preview
                click.echo("chat preview: on. Each browser session has its own conversations, in memory only. This "
                           "server sees the visitors' text and the page tells them so. Limits: answers of "
                           f"{p.max_tokens} tokens, prompts of {p.prompt_tokens}, {p.rate_per_min} messages per "
                           f"minute per client address, {p.max_answers} answers at once.", err=True)
                if guard.front_door.hops == 0 and not local:
                    click.echo("note: no forwarded header is believed (--front-door), so the preview counts "
                               "requests per connection address: behind a proxy or a CDN that is one address "
                               "for every visitor. State what stands in front with --front-door and "
                               "--forwarded-hops.", err=True)
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        raise click.ClickException(_scrub(str(getattr(exc, "message", None) or exc), key_text)) from None
    finally:
        if presence is not None:
            presence.close()
        srv.server_close()
        client.close()


def _setup_share(client: Any, model: str) -> float | None:
    """The share of the model's one-time setup that is done (0..1), when the client's status states one."""
    try:
        m = client.status()["models"].get(model) or {}
        for holder in (m, m.get("factory") or {}, m.get("mask_supply") or {}):
            su = holder.get("setup") if isinstance(holder, dict) else None
            if isinstance(su, dict) and isinstance(su.get("percent"), int | float):
                return max(0.0, min(1.0, float(su["percent"]) / 100.0))
    except Exception:  # the status is best effort here
        return None
    return None


IDLE_UNIT = "pgw-idle-hold.service"
#: Switches of the helper's network settings that ``--install`` copies from its environment into the unit.
_HELPER_ENV = ("PGW_NIC_COALESCE", "PGW_BUSY_POLL", "PGW_BUSY_POLL_US")


def idle_unit_text(python: str, devices: tuple[str, ...] = (), env: dict[str, str] | None = None) -> str:
    """The systemd unit ``pgw sdk hold-idle --install`` writes (``devices``: the network cards named with
    ``--device``; ``env``: the helper's switches that were set when it was installed)."""
    args = "".join(f" --device {d}" for d in devices)
    envs = "".join(f"Environment={k}={v}\n" for k, v in sorted((env or {}).items()))
    return ("[Unit]\n"
            "Description=PGW: CPUs out of deep idle states, network card interrupt coalescing off, socket busy "
            "polling (faster answers on a same-data-centre link)\n"
            "After=network-online.target\n"
            "[Service]\n"
            "Type=exec\n"
            f"{envs}"
            f"ExecStart={python} -m pgw.cli sdk hold-idle{args}\n"
            "Restart=on-failure\n"
            "RestartSec=10\n"
            "[Install]\n"
            "WantedBy=multi-user.target\n")


@sdk_group.command("hold-idle")
@click.option("--install", is_flag=True, help="Install and start this as a systemd service (needs root)")
@click.option("--uninstall", is_flag=True, help="Stop and remove that service and put the network settings back "
              "as they were (needs root)")
@click.option("--device", "devices", multiple=True, metavar="DEV",
              help="Network card whose interrupt coalescing is turned off (repeatable; default: the cards of the "
              "default route)")
def hold_idle_cmd(install: bool, uninstall: bool, devices: tuple[str, ...]) -> None:
    """The root part of the same-zone server profile, for the whole machine, while this command runs (needs root):
    the CPUs are kept out of their deep idle states, the network card's interrupt coalescing is turned off and
    sockets busy-poll for 50 us (PGW_NIC_COALESCE=0 / PGW_BUSY_POLL=0 leave either alone; PGW_BUSY_POLL_US sets
    the microseconds). On a link in the same data centre as the service every message otherwise waits for a CPU to
    wake and for the card's timer. One helper serves every process of the machine: clients and a provider that are
    not root need nothing else. The network settings are put back as they were when the command ends, unless a
    running pgw client still holds them (it puts them back when it ends); 'pgw sdk net-restore' puts them back at
    once."""
    import re
    import signal
    import subprocess

    from pgw.core import latency, nettune

    bad = [d for d in devices if not re.fullmatch(r"[A-Za-z0-9_.:@-]{1,15}", d)]
    if bad:
        raise click.BadParameter(f"not a network device name: {bad[0]!r}", param_hint="--device")
    if install and uninstall:
        raise click.UsageError("--install and --uninstall exclude each other")
    unit = Path("/etc/systemd/system") / IDLE_UNIT
    if uninstall:
        try:
            subprocess.run(["systemctl", "disable", "--now", IDLE_UNIT], check=False, timeout=60)  # noqa: S603, S607
            unit.unlink(missing_ok=True)
            subprocess.run(["systemctl", "daemon-reload"], check=False, timeout=60)  # noqa: S607
        except (OSError, subprocess.SubprocessError) as exc:
            raise click.ClickException(f"could not remove {IDLE_UNIT} ({exc}); run this command as root") from None
        for line in nettune.release():  # the stopped helper did this already; this covers one that was killed
            click.echo(f"restored {line}")
        click.echo(f"stopped and removed {IDLE_UNIT}")
        _say_still_held(nettune)
        return
    if install:
        env = {k: os.environ[k].strip() for k in _HELPER_ENV
               if re.fullmatch(r"[A-Za-z0-9]{1,8}", os.environ.get(k, "").strip())}
        try:
            unit.write_text(idle_unit_text(sys.executable, devices, env), encoding="utf-8")
            for cmd in (["systemctl", "daemon-reload"], ["systemctl", "enable", IDLE_UNIT],
                        ["systemctl", "restart", IDLE_UNIT]):
                subprocess.run(cmd, check=True, timeout=60)  # noqa: S603
        except (OSError, subprocess.SubprocessError) as exc:
            raise click.ClickException(f"could not install {IDLE_UNIT} ({exc}); run this command as root on a "
                                       "machine with systemd, or keep 'sudo pgw sdk hold-idle' running") from None
        click.echo(f"installed and started {IDLE_UNIT}")
        return
    # block the signals first: only then does sigwait return (and the settings get put back) on systemctl stop
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
    net = nettune.apply(list(devices) or nettune.route_devices(None), holder="helper")
    st = latency.hold_idle_states()
    if st.state != "held" and not any(n.ok for n in net):
        raise click.ClickException("; ".join([st.line(), *(n.line() for n in net)]))
    pid_file = latency.HELPER_PID_FILE
    if st.state == "held":
        try:
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        except OSError as exc:
            click.echo(f"note: {pid_file} not written ({exc}); the hold itself is active", err=True)
    for line in (st.line(), *(n.line() for n in net)):
        click.echo(line, err=True)
    try:
        signal.sigwait({signal.SIGTERM, signal.SIGINT})
    finally:
        with contextlib.suppress(OSError):
            pid_file.unlink()
        latency.release_idle_states()
        for line in nettune.release():
            click.echo(f"restored {line}", err=True)
        _say_still_held(nettune)


def _say_still_held(nettune: Any) -> None:
    """After a release that restored nothing because pgw processes still hold the network settings: who, and how
    to put them back anyway."""
    held = nettune.holders()
    if held:
        click.echo(f"the network settings stay as they are: still held by {', '.join(map(str, held))}; they are put "
                   f"back when the last of them stops, or now with '{nettune.RESTORE_COMMAND}'", err=True)


@sdk_group.command("net-restore")
def net_restore_cmd() -> None:
    """Put the machine's network settings (the network card's interrupt coalescing, socket busy polling) back to
    the values recorded before pgw first changed them, now, whoever holds them (needs root). Running clients and
    the helper keep working, only slower on a same-data-centre link, and do not set them again until they are
    restarted; stop the helper first ('pgw sdk hold-idle --uninstall') when it should not set them at its next
    start. Values pgw never changed are left alone."""
    from pgw.core import nettune

    held = nettune.holders()
    had = nettune.STATE_FILE.exists()
    lines = nettune.restore()
    for line in lines:
        click.echo(f"restored {line}")
    if not had:
        click.echo(f"nothing to restore: no record in {nettune.STATE_FILE} (pgw has not changed the network settings "
                   "of this machine, or they were put back already)")
    elif not lines:
        raise click.ClickException(f"nothing was put back; the record {nettune.STATE_FILE} is kept. Run this command "
                                   "as root (sudo pgw sdk net-restore)")
    elif held:
        click.echo(f"note: {', '.join(map(str, held))} had asked for these settings and keep running without them")
