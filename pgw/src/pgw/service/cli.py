"""``pgw service ...``: the compute service's commands (serve, tokens, enrollment codes, accounts).

Part of the provider package: the client distribution (``pgw-sdk``) does not ship ``pgw.service``, and ``pgw
service`` then says so in one line (:class:`pgw.cli._common.LazyGroup`). The commands were in ``pgw.cli.main``;
they are unchanged.

::

    pgw service serve | service token create|list|revoke|hash | service enroll create|list|revoke
    pgw service orgs|keys|usage|audit|admin-token ...      (pgw.cli.accounts_cli)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import click

from pgw.cli._common import echo_json, handle_errors
from pgw.cli.accounts_cli import register as _register_accounts
from pgw.core.errors import ConfigError

__all__ = ["service_group"]


@click.group("service")
def service() -> None:
    """Masked compute service (operator side; settings from PGW_SERVICE_*)."""


@service.command("serve")
@click.option("--host", default=None, help="Bind address (default PGW_SERVICE_HOST)")
@click.option("--port", type=int, default=None, help="Port (default PGW_SERVICE_PORT)")
@click.option("--pack", "packs", multiple=True, type=click.Path(path_type=Path, exists=True, file_okay=False),
              help="Model pack to serve (repeatable; default PGW_SERVICE_PACKS)")
@handle_errors
def service_serve(host: str | None, port: int | None, packs: tuple[Path, ...]) -> None:
    """Serve over HTTP/2 (hypercorn) with graceful drain on SIGTERM."""
    try:
        from pgw.service import ServiceSettings, serve
    except ImportError as exc:
        raise ConfigError("'pgw service serve' needs the 'service' extra "
                          f"(pip install 'pgw-sdk[service]'): {exc}") from exc

    overrides: dict[str, Any] = {}
    if host is not None:
        overrides["host"] = host
    if port is not None:
        overrides["port"] = port
    if packs:
        overrides["packs"] = list(packs)
    serve(ServiceSettings(**overrides) if overrides else None)


@service.group("token")
def service_token() -> None:
    """Tenant bearer tokens (the service stores SHA-256 hashes only)."""


def _tokens_file(tokens_file: Path | None) -> Path:
    if tokens_file is not None:
        return tokens_file
    env = os.environ.get("PGW_SERVICE_TOKENS_FILE")
    if not env:
        raise ConfigError("no tokens file: pass --tokens-file or set PGW_SERVICE_TOKENS_FILE")
    return Path(env)


_tokens_file_opt = click.option("--tokens-file", type=click.Path(path_type=Path), default=None,
                                help="Tokens file (default PGW_SERVICE_TOKENS_FILE)")


@service_token.command("create")
@click.option("--tenant", required=True, help="Tenant id ([A-Za-z0-9._-], max 64)")
@click.option("--tokens-file", type=click.Path(path_type=Path), default=None,
              help="Append 'tenant:token_id:sha256' here (default PGW_SERVICE_TOKENS_FILE); created with mode 0600")
@click.option("--out", "out_file", type=click.Path(path_type=Path), default=None,
              help="Write the plaintext token to this file (0600) instead of stdout")
@click.option("--token-only", is_flag=True,
              help="Valid without a client certificate even when the service requires mTLS for compute")
@click.option("--ttl", "ttl", default=None, help="Lifetime, e.g. 90d, 12h (default: until revoked)")
@handle_errors
def service_token_create(tenant: str, tokens_file: Path | None, out_file: Path | None, token_only: bool,
                         ttl: str | None) -> None:
    """Create a tenant token; the plaintext is shown once (give it to the customer's gateway)."""
    from pgw.enroll.store import parse_ttl
    from pgw.service.auth import issue_token_record, new_token, valid_tenant_id

    if not valid_tenant_id(tenant):
        raise ConfigError("tenant id must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    path = _tokens_file(tokens_file)
    ttl_s = parse_ttl(ttl) if ttl else None
    token = new_token()
    if out_file is not None:
        # Write the plaintext first: if this fails, no orphan hash is registered.
        _write_private(out_file, token + "\n", append=False)
    _, rec = issue_token_record(tenant, path, token_only=token_only, ttl_s=ttl_s, token=token)
    out: dict[str, Any] = {"tenant": tenant, "token_id": rec.token_id}
    if rec.not_after is not None:
        out["not_after"] = int(rec.not_after)
    if out_file is not None:
        out["token_file"] = str(out_file)
    else:
        out["token"] = token
    click.echo(json.dumps(out))


@service_token.command("list")
@_tokens_file_opt
@handle_errors
def service_token_list(tokens_file: Path | None) -> None:
    """List tokens (id, tenant, expiry, flags; never the token or its hash)."""
    import time as _time

    from pgw.service.auth import read_token_records

    now = _time.time()
    rows = [{"token_id": r.token_id, "tenant": r.tenant,
             "not_after": int(r.not_after) if r.not_after is not None else None,
             "expired": r.expired(now), "token_only": r.token_only, "legacy_format": r.legacy}
            for r in read_token_records(_tokens_file(tokens_file))]
    click.echo(json.dumps(rows, indent=2))


@service_token.command("revoke")
@click.argument("token_id")
@_tokens_file_opt
@handle_errors
def service_token_revoke(token_id: str, tokens_file: Path | None) -> None:
    """Revoke a token by id (atomic rewrite of the tokens file). A running service stops accepting it
    within its reload interval and closes the compute channels it opened."""
    from pgw.service.auth import revoke_token

    rec = revoke_token(_tokens_file(tokens_file), token_id)
    click.echo(json.dumps({"revoked": rec.token_id, "tenant": rec.tenant}))


def _write_private(path: Path, text: str, *, append: bool) -> None:
    """Write ``text`` to ``path`` with mode 0600, refusing symlinks and tightening a looser existing mode."""
    from pgw.core.fileio import write_private

    write_private(path, text, append=append)


@service.group("enroll")
def service_enroll() -> None:
    """Single-use enrollment codes for new customer gateways (POST /pgw/v1/enroll)."""


def _enroll_store(enrollment_file: Path | None) -> Any:
    from pgw.enroll.store import EnrollmentStore

    path = enrollment_file or (Path(os.environ["PGW_SERVICE_ENROLLMENT_FILE"])
                               if os.environ.get("PGW_SERVICE_ENROLLMENT_FILE") else None)
    if path is None:
        raise ConfigError("no enrollment file: pass --enrollment-file or set PGW_SERVICE_ENROLLMENT_FILE")
    return EnrollmentStore(path)


_enroll_file_opt = click.option("--enrollment-file", type=click.Path(path_type=Path, dir_okay=False), default=None,
                                help="Enrollment records (default PGW_SERVICE_ENROLLMENT_FILE)")


@service_enroll.command("create")
@click.option("--tenant", required=True, help="Tenant id the gateway will belong to ([A-Za-z0-9._-], max 64)")
@click.option("--ttl", default="24h", show_default=True, help="Validity: e.g. 30m, 24h, 7d (max 30d)")
@click.option("--models", default="", help="Comma-separated model names the code grants (default: all served)")
@click.option("--note", default=None, help="Free-text note shown by 'enroll list' (e.g. the customer's name)")
@click.option("--service-url", default=None, help="Public service URL in the code (default PGW_SERVICE_PUBLIC_URL)")
@click.option("--ca-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
              help="Service CA certificate to pin (default PGW_SERVICE_ENROLLMENT_CA_FILE)")
@_enroll_file_opt
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@handle_errors
def service_enroll_create(tenant: str, ttl: str, models: str, note: str | None, service_url: str | None,
                          ca_file: Path | None, enrollment_file: Path | None, as_json: bool) -> None:
    """Create a single-use enrollment code (shown once; only a hash of its secret is stored)."""
    import datetime as dt

    from pgw.enroll.code import EnrollmentCode, validate_service_url
    from pgw.enroll.service import ca_fingerprint, load_ca_pem
    from pgw.enroll.store import parse_ttl

    url = service_url or os.environ.get("PGW_SERVICE_PUBLIC_URL")
    if not url:
        raise ConfigError("no service URL: pass --service-url or set PGW_SERVICE_PUBLIC_URL")
    url = validate_service_url(url)
    ca = ca_file or (Path(os.environ["PGW_SERVICE_ENROLLMENT_CA_FILE"])
                     if os.environ.get("PGW_SERVICE_ENROLLMENT_CA_FILE") else None)
    fp = ca_fingerprint(load_ca_pem(ca)) if ca is not None else None
    if fp is None and url.startswith("https://"):
        raise ConfigError("an https service URL needs the service CA to pin: pass --ca-file or set "
                          "PGW_SERVICE_ENROLLMENT_CA_FILE")
    store = _enroll_store(enrollment_file)
    rec, secret = store.create(tenant, parse_ttl(ttl), [m for m in models.split(",") if m.strip()], note=note)
    code = EnrollmentCode(url, fp or bytes(32), secret).encode()
    if as_json:
        echo_json({"id": rec.id, "tenant": rec.tenant, "expires_at": rec.expires_at, "models": rec.models,
                   "code": code})
        return
    exp = dt.datetime.fromtimestamp(rec.expires_at, dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    click.echo(code)
    click.echo(f"\nid {rec.id}, tenant {rec.tenant}, single use, valid until {exp}"
               + (f", models {', '.join(rec.models)}" if rec.models else ", all served models"), err=True)
    click.echo("Send the code to the customer's administrator over a trusted channel. It is shown only once; "
               "revoke it with 'pgw service enroll revoke ID' if it leaks.", err=True)


@service_enroll.command("list")
@_enroll_file_opt
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output")
@handle_errors
def service_enroll_list(enrollment_file: Path | None, as_json: bool) -> None:
    """List enrollment codes and their state (no secrets)."""
    import datetime as dt

    recs = [r.public() for r in _enroll_store(enrollment_file).list()]
    if as_json:
        echo_json(recs)
        return
    if not recs:
        click.echo("(no enrollment codes)")
    for r in recs:
        exp = dt.datetime.fromtimestamp(r["expires_at"], dt.UTC).strftime("%Y-%m-%d %H:%M")
        used = f" by {r['used_by']}" if r.get("used_by") else ""
        click.echo(f"{r['id']}  {r['tenant']:<20} {r['state']:<8}{used}  expires {exp} UTC  "
                   f"models={','.join(r['models']) or '*'}" + (f"  note={r['note']}" if r.get("note") else ""))


@service_enroll.command("revoke")
@click.argument("record_id")
@_enroll_file_opt
@handle_errors
def service_enroll_revoke(record_id: str, enrollment_file: Path | None) -> None:
    """Revoke an unused enrollment code (takes effect immediately, also in a running service)."""
    rec = _enroll_store(enrollment_file).revoke(record_id)
    click.echo(json.dumps({"revoked": rec.id, "tenant": rec.tenant, "state": rec.state()}))


_register_accounts(service)


@service_token.command("hash")
@handle_errors
def service_token_hash() -> None:
    """Read a token from stdin and print its SHA-256 (the form stored in the tokens file)."""
    from pgw.service.auth import hash_token

    token = sys.stdin.readline().strip()
    if not token:
        raise ConfigError("no token on stdin")
    click.echo(hash_token(token))


#: The group ``pgw service`` loads.
service_group = service
