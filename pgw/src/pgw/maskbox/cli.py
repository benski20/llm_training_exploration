"""``pgw maskbox``: run a customer mask box and hand out pairing codes (docs/sdk/mask-box.md)."""

from __future__ import annotations

import json
import signal
import threading
import time
from pathlib import Path
from typing import Any

import click

from pgw.cli._common import handle_errors

__all__ = ["maskbox_group"]

_DEFAULT_STATE = Path("/var/lib/pgw/maskbox")


def _state_opt(f: Any) -> Any:
    return click.option("--state", "state_dir", type=click.Path(path_type=Path), default=_DEFAULT_STATE,
                        show_default=True, envvar="PGW_MASKBOX_STATE",
                        help="The box's state directory (registry, keys, certificate, outboxes)")(f)


@click.group("maskbox")
def maskbox_group() -> None:
    """Customer mask box: one machine you own makes the one-time masks of all your laptops."""


def _listen(text: str) -> tuple[str, int]:
    host, _, port = text.rpartition(":")
    if not host or not port.isdigit():
        raise click.BadParameter("expected HOST:PORT, e.g. 0.0.0.0:8470", param_hint="--listen")
    return host.strip("[]"), int(port)


@maskbox_group.command("serve")
@click.option("--source", type=click.Choice(["encrypted", "plain"]), default="encrypted", show_default=True,
              help="encrypted: pks-v3 masks with the provider's GPUs on ciphertexts (no GPU here; needs your SDK "
                   "key); plain: W8 r on this machine's GPU (or CPU with --allow-cpu) from --pack / --model")
@click.option("--api-key-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="encrypted: file with your organisation's SDK key (default: PGW_API_KEY)")
@click.option("--hint", type=click.Choice(["auto", "local", "provider"]), default="auto", show_default=True,
              help="encrypted: where the one-time pks-v3 hint comes from (auto: built here on CPUs with an exact "
                   "int8 GEMM, else from the provider's verified H)")
@click.option("--workers", type=click.IntRange(min=0), default=None,
              help="Processes making segments [default: one per available CPU for --source encrypted, 0 for "
                   "plain]; 0: in the box process")
@click.option("--threads", type=click.IntRange(min=0), default=0,
              help="CPU threads per worker process (0: available CPUs / workers, at least 1; with --workers 0: "
                   "every CPU)")
@click.option("--pack", "packs", multiple=True, type=click.Path(path_type=Path, exists=True, file_okay=False),
              help="plain: a model pack (int8 public weights) to make masks for (repeatable)")
@click.option("--model", "models", multiple=True,
              help="A supported model by name: its pack is derived once from the pinned public checkpoint and "
                   "checked against the release pin (repeatable)")
@click.option("--variant", "variants", multiple=True, type=click.Path(path_type=Path, exists=True, file_okay=False),
              help="A model variant directory (fused schedule; repeatable)")
@click.option("--device", default="auto", show_default=True, help="'auto', 'cuda', 'cuda:1' or 'cpu'")
@click.option("--allow-cpu", is_flag=True, help="Allow a CPU device (small models, tests, measurement)")
@click.option("--listen", default="0.0.0.0:8470", show_default=True, help="HTTPS bind address")
@click.option("--advertise", default=None,
              help="HOST:PORT laptops use to reach the box (default: this machine's name and the listen port)")
@click.option("--stock-slots", type=int, default=1024, show_default=True,
              help="Undelivered mask slots kept per laptop and model, per token (times the laptop's masks per "
                   "token: 4 with its default speculation)")
@click.option("--segment-slots", type=int, default=1024, show_default=True, help="Slots per segment")
@click.option("--chunk-slots", type=int, default=None, help="Rows per GEMM batch (throughput only)")
@_state_opt
@handle_errors
def serve_cmd(source: str, api_key_file: Path | None, hint: str, workers: int | None, threads: int,
              packs: tuple[Path, ...],
              models: tuple[str, ...], variants: tuple[Path, ...], device: str, allow_cpu: bool, listen: str,
              advertise: str | None, stock_slots: int, segment_slots: int, chunk_slots: int | None,
              state_dir: Path) -> None:
    """Run the mask box: one-time masks for every paired laptop, and its HTTPS API.

    Default (--source encrypted): the encrypted pks-v3 factory every laptop runs today, here for all of them: the
    provider's GPUs compute on ciphertexts; this machine needs CPUs, not a GPU. The first start enrolls with your
    SDK key and creates the box's TLS certificate (laptops pin its SHA-256), its Ed25519 signing key and an empty
    registry under --state. Then hand out pairing codes with 'pgw maskbox pairing-code'.

    Segments are made by --workers processes (default for the encrypted source: one per available CPU, one thread
    each); lanes are built in the background, so a model being provisioned never stalls the others."""
    import os

    from pgw.maskbox.server import BoxConfig, MaskBox

    host, port = _listen(listen)
    api_key = None
    all_packs = list(packs)
    if source == "encrypted":
        api_key = (api_key_file.read_text().strip() if api_key_file is not None
                   else os.environ.get("PGW_API_KEY", "").strip()) or None
        if api_key is None:
            raise click.UsageError("--source encrypted needs your SDK key: PGW_API_KEY or --api-key-file")
    else:
        all_packs += [_derive_model(m, state_dir) for m in models]
        if not all_packs:
            raise click.UsageError("--source plain needs at least one --pack or --model")
    box = MaskBox(BoxConfig(state_dir=state_dir, packs=tuple(all_packs), variants=variants, device=device,
                            allow_cpu=allow_cpu, host=host, port=port, advertise=advertise, stock_slots=stock_slots,
                            segment_slots=segment_slots, chunk_slots=chunk_slots, source=source, api_key=api_key,
                            hint=hint, workers=workers, threads=threads))
    if box.workers == 0 and threads > 0:  # segments made in this process: its own thread count
        import torch

        torch.set_num_threads(threads)
    box.start()
    click.echo(f"mask box {box.box_id} on {host}:{box.port}, advertised as {box.advertise}; certificate pin "
               f"{box.cert_sha256[:32]}; signing key {box.signing_key.key_id}", err=True)
    click.echo("create pairing codes with: pgw maskbox pairing-code --state " + str(state_dir), err=True)
    stop = threading.Event()
    old = {s: signal.signal(s, lambda *_: stop.set()) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        while not stop.wait(1.0):
            pass
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        box.stop()


def _derive_model(name: str, state_dir: Path) -> Path:
    """The pinned pack of a supported model under ``<state>/models`` (derived once from the public checkpoint)."""
    from pgw.sdk.options import canonical_model
    from pgw.sdk.provisioning import PINNED_MODELS

    model = canonical_model(name)
    pin = PINNED_MODELS.get(model)
    if pin is None or not pin.fingerprint or pin.variant_of:
        raise click.BadParameter(f"{name!r} has no pinned base pack; use --pack (and --variant for variants)",
                                 param_hint="--model")
    out = state_dir / "models" / pin.fingerprint[:16] / "pack"
    if out.is_dir():
        return out
    import shutil

    from pgw.provision.client import _full_from_hf

    work = out.parent / "derive"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, mode=0o700)
    click.echo(f"deriving the pack of {model} from {pin.hf_repo}@{pin.revision[:12]} (first start only)", err=True)
    full = _full_from_hf(pin.hf_repo, None, pin.fingerprint, work, name=model, revision=pin.revision, plain_dtype=None)
    full.close()
    (work / "full").rename(out)
    shutil.rmtree(work, ignore_errors=True)
    return out


def _q(v: Any) -> str:
    return "?" if v is None else str(v)


def _box_json(state_dir: Path) -> dict[str, Any]:
    try:
        d = json.loads((state_dir / "box.json").read_text())
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"no mask box state in {state_dir} (start it once: pgw maskbox serve "
                                   f"--state {state_dir} ...)") from exc
    return dict(d)


@maskbox_group.command("pairing-code")
@click.option("--max-uses", type=int, default=1, show_default=True, help="Laptops that may pair with this code")
@click.option("--expires-in", default="7d", show_default=True, help="Validity, e.g. 7d, 12h, 30m or 'never'")
@click.option("--address", default=None, help="HOST:PORT in the code (default: the box's advertised address)")
@click.option("--note", default="", help="Free text kept with the code (e.g. who it is for)")
@click.option("--list", "list_", is_flag=True, help="List the codes (no secrets) instead of creating one")
@click.option("--revoke", default=None, metavar="CODE_ID", help="Revoke a code (laptops already paired stay paired)")
@_state_opt
@handle_errors
def pairing_code_cmd(max_uses: int, expires_in: str, address: str | None, note: str, list_: bool,
                     revoke: str | None, state_dir: Path) -> None:
    """Print ONE pairing string to send to users ('pgw sdk join-mask-box <string>' or PGW_MASK_BOX).

    The box keeps only the SHA-256 of the code's secret; the string is shown once."""
    from pgw.maskbox.common import PIN_HEX, PairingString
    from pgw.maskbox.registry import Registry, parse_duration

    reg = Registry(state_dir)
    if list_:
        for c in reg.list_codes():
            exp = time.strftime("%Y-%m-%d %H:%M", time.gmtime(c["expires_at"])) if c.get("expires_at") else "never"
            click.echo(f"{c['id']}  {c['state']:<8} uses {c['uses']}/{c['max_uses']}  expires {exp} UTC"
                       + (f"  note={c['note']}" if c.get("note") else ""))
        return
    if revoke:
        reg.revoke_code(revoke)
        click.echo(f"revoked {revoke}")
        return
    box = _box_json(state_dir)
    addr = address or str(box["advertise"])
    host, _, port = addr.rpartition(":")
    code = reg.create_code(max_uses=max_uses, expires_in_s=parse_duration(expires_in), note=note)
    p = PairingString(host.strip("[]"), int(port), str(box["cert_sha256"])[:PIN_HEX], code.secret)
    PairingString.parse(p.format())  # round trip
    exp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(code.expires_at)) if code.expires_at else "never"
    click.echo(p.format())
    click.echo(f"(code {code.id}: {code.max_uses} use(s), expires {exp}; users run: pgw sdk join-mask-box "
               "<string>, or set PGW_MASK_BOX)", err=True)


@maskbox_group.command("laptops")
@click.option("--revoke", default=None, metavar="LAPTOP_ID", help="Revoke a laptop (its token stops working; its "
              "outbox is deleted)")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@_state_opt
@handle_errors
def laptops_cmd(revoke: str | None, as_json: bool, state_dir: Path) -> None:
    """List paired laptops (no tokens), or revoke one."""
    from pgw.maskbox.registry import Registry

    reg = Registry(state_dir)
    if revoke:
        reg.revoke_laptop(revoke)
        click.echo(f"revoked {revoke}")
        return
    laps = reg.laptops()
    if as_json:
        click.echo(json.dumps(laps, indent=1, default=str))
        return
    for lid, r in laps.items():
        models = ", ".join(sorted({str(x.get("model") or "?") for x in (r.get("lanes") or {}).values()})) or "-"
        click.echo(f"{lid}  {r.get('name') or '-':<24} store {str(r.get('store_id'))[:12]}  models {models}")


@maskbox_group.command("status")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@_state_opt
@handle_errors
def status_cmd(as_json: bool, state_dir: Path) -> None:
    """The running box's lanes (rate, errors) and every laptop's outbox (written by the box; no secrets)."""
    try:
        st = json.loads((state_dir / "status.json").read_text())
    except (OSError, ValueError) as exc:
        raise click.ClickException(f"no status in {state_dir} (is the box running?)") from exc
    if as_json:
        click.echo(json.dumps(st, indent=1))
        return
    age = time.time() - float(st.get("updated_at") or 0)
    click.echo(f"mask box {st.get('box_id')} at {st.get('advertise')} (pin {st.get('cert_pin')}), "
               f"status {age:.0f}s old; {st.get('source')} source, {st.get('slots_made', 0)} slot(s) made"
               + (f" at {st['slots_per_s']:.1f} slots/s while busy" if st.get("slots_per_s") else ""))
    w = st.get("workers") or {}
    if w.get("workers"):
        alive = sum(1 for p in w.get("processes") or [] if p.get("alive"))
        click.echo(f"  {w['workers']} worker process(es) x {w.get('threads_per_worker')} thread(s): {alive} alive, "
                   f"{w.get('busy', 0)} busy, {sum(int(p.get('restarts', 0)) for p in w.get('processes') or [])} "
                   "restart(s)")
    for k, ln in (st.get("lanes") or {}).items():
        rate = ln.get("slots_per_s")
        click.echo(f"  lane {k} {ln.get('model') or ''} {ln.get('schedule')} {ln.get('ring')}: {ln.get('status')}"
                   + (f", {rate:.1f} slots/s" if isinstance(rate, int | float) else "")
                   + f", {ln.get('segments', 0)} segment(s)" + (f"  error: {ln['error']}" if ln.get("error") else ""))
    for lid, lap in (st.get("laptops") or {}).items():
        lanes = ", ".join(f"{v.get('model') or k}: outbox {v.get('outbox_slots')}/{v.get('outbox_cap')}, laptop "
                          f"stock {_q(v.get('reported_stock'))}/{_q(v.get('reported_target'))}, made "
                          f"{v.get('slots_made', 0)}" for k, v in (lap.get("lanes") or {}).items()) or "no lanes yet"
        click.echo(f"  laptop {lid} {lap.get('name') or ''}: {lanes}")
