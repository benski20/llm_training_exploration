#!/opt/pgw/bin/python
"""Inside a RunPod pod: prepare the provider's volume, start the compute service, stop the pod at its TTL.

    pgw-runpod-boot            # provider (GPU pod; the image's start command set by launch.py)
    pgw-runpod-boot client     # client-side test pod (CPU, same data center): idles until its TTL, then stops
    pgw-runpod-boot placement  # a GPU pod of the placement controller (pre-staged pack, own key, registration)
    pgw-runpod-boot stage-packs  # the CPU packer pod that fills a data centre's network volume with packs

Provider boot (as root, the container's PID 1 under tini; the service itself runs as uid 10001):

1. Volume ``PGW_RUNPOD_DATA`` (default ``/workspace/pgw``): ``pki/`` (the service CA and the client-issuing CA,
   created once and kept, so SDK keys, which pin the CA, survive pod restarts; the server certificate is re-issued
   at every boot for the pod's current public address), ``state/`` (tenant tokens, accounts database), ``packs/``
   (built once from the pinned Hugging Face revisions, shard by shard: the same pack as ``pgw pack``), ``logs/``.
2. ``pgw service serve`` with production settings (:func:`service_env`): TLS end to end on 8443, the native trip
   lane over TLS 1.3 on 8444 (advertised under RunPod's public port mapping), accounts (SDK keys) on, the admin API
   on only when the launcher passed the SHA-256 of a bootstrap admin token, and the provider tuning of
   :data:`PROVIDER_TUNING_ENV`.
3. Server-side TTL: at ``PGW_RUNPOD_STOP_AT`` (unix seconds, set by the launcher; restarts do not extend it) the
   service is drained and the pod stops itself through the RunPod REST API with the pod-scoped ``RUNPOD_API_KEY``
   that RunPod injects into every pod. The launcher's client-side watchdog is the second, independent guard.

Secrets: the pod API key is used by this process only (the service's environment is built from scratch and never
contains it); the CA keys stay on the volume (0600); nothing secret is printed.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

#: Served targets, pinned (the same table as deploy/modal/pgw_modal_boot.MODELS; a test keeps them equal): both
#: parties must pack the same bytes from the same revision.
MODELS: dict[str, tuple[str, str]] = {
    "qwen2.5-0.5b-instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "qwen2.5-1.5b-instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "qwen2.5-3b-instruct": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "qwen2.5-7b-instruct": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "qwen2.5-32b-instruct": ("Qwen/Qwen2.5-32B-Instruct", "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"),
}
#: Model variants served next to their base pack (pgw.sdk.options.MODEL_VARIANTS; a test keeps them equal): the
#: committed manifests in ``deploy/variants/<name>/`` plus the compact float16 tables ``<name>.f16.safetensors``
#: (the job bundle's ``extras/``, or ``PGW_RUNPOD_VARIANT_TABLES``), rebuilt on the volume and verified in full
#: (pgw.modelpack.variant.expand_variant), then served with ``PGW_SERVICE_VARIANTS`` and the fused2 head-fold lane
#: entries and maskgen (the variant runs the fused schedule only). Naming a variant serves its base model too.
VARIANTS: dict[str, str] = {"qwen2.5-7b-instruct-fast": "qwen2.5-7b-instruct"}
#: The release's SDK models (docs/sdk/CONTRACT.md): the launcher's default.
SDK_MODELS = ("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct", "qwen2.5-7b-instruct")
#: The service settings a variant needs (set unless ``PGW_RUNPOD_SERVICE_ENV`` sets them): the fused2 lane entries
#: derived from every pack with the folded head, and encrypted fused2 mask generation for the client's factory.
VARIANT_SERVICE_ENV = {"PGW_SERVICE_FUSED2_FROM_PACK": "8", "PGW_SERVICE_FUSED2_HEAD": "on",
                       "PGW_SERVICE_FUSED2_MASKGEN": "1"}
PGW_ROOT = Path(__file__).resolve().parents[2]

SERVICE_PORT = 8443
LANE_PORT = 8444
#: The web listener: the developer platform for browsers, on a TLS port that never asks for a client certificate
#: (pgw.service.web_listener; PGW_SERVICE_WEB_PORT). Sign-up links and the platform's address name this port.
WEB_PORT = 8442
METRICS_PORT = 9090
SERVICE_UID = SERVICE_GID = 10001
DEFAULT_DATA = "/workspace/pgw"
REST_URL = "https://rest.runpod.io/v1"
#: Lifetime of the server certificate issued at each boot, and of the two CAs (created once on the volume).
SERVER_CERT_DAYS = 90
CA_DAYS = 3650

#: Provider tuning for a plain (non-sandboxed) container serving REMOTE clients. Carried over from the Modal runs
#: where it applies across machines; every entry is exact (same kernels, bytes and replies) and was run there:
#:
#: * ``PGW_SERVICE_LANE=tcp`` (+ port 8444, advertised as RunPod's public mapping of 8444): the native trip lane
#:   over TLS 1.3 (rustls, 48-byte header, CUDA-graph replay of 1-row calls without Python), the Modal ``--lane
#:   tls`` path. The tickets come from ``lane/open`` (the tenant's bearer token) and are bound to the client
#:   certificate presented there. Clients that do not ask for the lane use the stream channel as before.
#: * ``PGW_SERVICE_TRIP_STREAM_PRIORITY=high``: decode graphs on the GPU's highest-priority stream, ahead of queued
#:   encrypted-maskgen GEMMs (measured on Modal with a factory running; scheduling only).
#: * ``PGW_SERVICE_MASKED_HEAD=also``: every pack is also served under its masked-LM-head fingerprint (the 7B 28 tok/s
#:   stack's masked head; gateways opt in with head_mode = provider_int8; additive: +vocab x hidden int8 of memory).
#: * ``PGW_SERVICE_MASKGEN_V3=true``: maskgen wire v3 for the SDK's pks-v3 factory (the client library's default with
#:   its explicit acknowledgement; pks-v3 is PENDING EXTERNAL REVIEW). The provider sees pseudorandom ciphertexts
#:   either way; v1/v2 stay served.
#:
#: Not carried over: the shared-memory lane and the UDS lane (same host only), ``PGW_SERVICE_LANE_ZERO_COPY`` (UDS
#: replies only), and the opt-in latency knobs that were not proven on a GPU (``PGW_SERVICE_LANE_READ_SPIN_US``,
#: ``PGW_SERVICE_LANE_OWN_LOCK``, ``PGW_SERVICE_CUDA_GRAPHS``): set them per run with ``launch.py --service-env``.
PROVIDER_TUNING_ENV: dict[str, str] = {
    "PGW_SERVICE_LANE": "tcp",
    "PGW_SERVICE_LANE_PORT": str(LANE_PORT),
    "PGW_SERVICE_TRIP_STREAM_PRIORITY": "high",
    "PGW_SERVICE_MASKED_HEAD": "also",
    "PGW_SERVICE_MASKGEN_V3": "true",
}
#: Prefixes ``PGW_RUNPOD_SERVICE_ENV`` (launch.py --service-env) may set; nothing else (no PATH, LD_PRELOAD, ...).
#: ``PGW_PLATFORM_ENABLED=1`` mounts the developer console at /platform (sign-in with an organisation admin token).
EXTRA_ENV_PREFIXES = ("PGW_SERVICE_", "PGW_LOG_", "PGW_PLATFORM_", "PGW_BROWSER_", "OMP_", "MKL_", "CUDA_")
#: Settings the launcher's overrides may not change (identity, TLS, accounts: the boot owns them).
PROTECTED_SETTINGS = frozenset({
    "PGW_SERVICE_TLS__CERT_FILE", "PGW_SERVICE_TLS__KEY_FILE", "PGW_SERVICE_TLS__CA_FILE", "PGW_SERVICE_PUBLIC_URL",
    "PGW_SERVICE_ENROLLMENT_CA_FILE", "PGW_SERVICE_CLIENT_ISSUING_CA_CERT_FILE",
    "PGW_SERVICE_CLIENT_ISSUING_CA_KEY_FILE",
    "PGW_SERVICE_ACCOUNTS_DB", "PGW_SERVICE_TOKENS_FILE", "PGW_SERVICE_MTLS_TENANTS_FILE",
    "PGW_SERVICE_ACCOUNTS_ADMIN_TOKEN_SHA256", "PGW_SERVICE_ALLOW_UNAUTHENTICATED", "PGW_SERVICE_PACKS",
})


def log(msg: str) -> None:
    print(f"[pgw-runpod {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------- config
class BootError(RuntimeError):
    """The pod cannot start the provider (message for the operator; never contains a secret)."""


def checked_service_env(raw: str | None) -> dict[str, str]:
    """``PGW_RUNPOD_SERVICE_ENV`` (a JSON object) as strings; only :data:`EXTRA_ENV_PREFIXES`, never
    :data:`PROTECTED_SETTINGS`."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise BootError("PGW_RUNPOD_SERVICE_ENV must be a JSON object") from exc
    if not isinstance(data, dict):
        raise BootError("PGW_RUNPOD_SERVICE_ENV must be a JSON object")
    out: dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not k.startswith(EXTRA_ENV_PREFIXES) or k in PROTECTED_SETTINGS:
            raise BootError(f"PGW_RUNPOD_SERVICE_ENV: {k!r} is not allowed")
        out[k] = str(v)
    return out


def parse_models(raw: str | None) -> list[str]:
    models = [m.strip().lower() for m in (raw or ",".join(SDK_MODELS)).split(",") if m.strip()]
    bad = [m for m in models if m not in MODELS and m not in VARIANTS]
    if bad or not models:
        raise BootError(f"unknown model(s) {bad}; use some of {', '.join([*MODELS, *VARIANTS])}")
    return list(dict.fromkeys(models))


def split_models(models: list[str]) -> tuple[list[str], list[str]]:
    """``(base packs to build, variants to serve)``: a variant brings its base along (served under its own name)."""
    variants = [m for m in models if m in VARIANTS]
    bases = [m for m in models if m in MODELS]
    for v in variants:
        if VARIANTS[v] not in bases:
            bases.append(VARIANTS[v])
    return bases, variants


def variant_tables(name: str, env: dict[str, str]) -> Path:
    """The compact tables of variant ``name``: ``$PGW_RUNPOD_VARIANT_TABLES/<name>.f16.safetensors`` or the job
    bundle's ``extras/`` (``jobs.py`` adds them)."""
    fname = f"{name}.f16.safetensors"
    for d in (env.get("PGW_RUNPOD_VARIANT_TABLES"), str(PGW_ROOT / "extras")):
        if d and (Path(d) / fname).is_file():
            return Path(d) / fname
    raise BootError(f"variant {name}: no tables {fname} (bundle extras/ or PGW_RUNPOD_VARIANT_TABLES)")


def ensure_variant(name: str, data: Path, tables: Path, *, uid: int | None = None) -> Path:
    """``variants/<name>`` rebuilt from the committed manifests and the compact tables and verified in full (every
    tensor's SHA-256, the manifest and variant fingerprints), as the service user. The service checks again at
    start-up that the variant's base fingerprint is a pack it serves (fail closed)."""
    manifests = PGW_ROOT / "deploy" / "variants" / name
    if not (manifests / "variant.json").is_file():
        raise BootError(f"variant {name}: no committed manifests in {manifests}")
    dst = data / "variants" / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if uid is not None and os.geteuid() == 0:
        os.chown(dst.parent, uid, uid)
    if uid is not None and os.geteuid() == 0:
        # the service user may not read the root job's bundle or uploads (their modes depend on the host's
        # umask): stage both, as root, into a directory it owns; the expand below verifies every byte anyway
        stage = dst.parent / f".stage-{name}"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(manifests, stage / "manifests")
        shutil.copyfile(tables, stage / tables.name)
        for p in [stage, *stage.rglob("*")]:
            os.chown(p, uid, uid)
        manifests, tables = stage / "manifests", stage / tables.name
    env = {"PATH": "/opt/pgw/bin:/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1"}
    t0 = time.time()
    try:
        subprocess.run([sys.executable, "-m", "pgw.modelpack.variant", "expand", str(manifests),  # noqa: S603
                        str(tables), str(dst)], env=env, check=True, preexec_fn=_demote(uid),
                       stdout=subprocess.DEVNULL)
    finally:
        if manifests.parent.name.startswith(".stage-"):
            shutil.rmtree(manifests.parent, ignore_errors=True)
    log(f"variant {name}: tables rebuilt and verified in {time.time() - t0:.0f}s")
    return dst


def variant_service_env(dirs: list[Path], extra: dict[str, str]) -> dict[str, str]:
    """The service settings of the variants in ``dirs`` (``extra``, the operator's overrides, wins)."""
    if not dirs:
        return {}
    out = {k: v for k, v in VARIANT_SERVICE_ENV.items() if k not in extra}
    out["PGW_SERVICE_VARIANTS"] = ",".join(str(d) for d in dirs)
    return out


def public_endpoint(env: dict[str, str]) -> tuple[str, int, int | None]:
    """``(host, public service port, public lane port)`` from RunPod's variables (``RUNPOD_PUBLIC_IP``,
    ``RUNPOD_TCP_PORT_8443``, ``RUNPOD_TCP_PORT_8444``) or ``PGW_RUNPOD_PUBLIC_HOST`` (a DNS name pointing at the
    pod)."""
    host = (env.get("PGW_RUNPOD_PUBLIC_HOST") or env.get("RUNPOD_PUBLIC_IP") or "").strip()
    port = (env.get(f"RUNPOD_TCP_PORT_{SERVICE_PORT}") or "").strip()
    lane = (env.get(f"RUNPOD_TCP_PORT_{LANE_PORT}") or "").strip()
    if not host or not port.isdigit():
        raise BootError(f"no public address: start the pod with a public IP and TCP port {SERVICE_PORT} exposed "
                        f"(RUNPOD_PUBLIC_IP / RUNPOD_TCP_PORT_{SERVICE_PORT} are not set)")
    return host, int(port), int(lane) if lane.isdigit() else None


def web_endpoint(env: dict[str, str], extra: dict[str, str], host: str) -> str | None:
    """The address browsers open the developer platform at, or ``None`` when the platform is off: the operator's
    ``PGW_SERVICE_WEB_PUBLIC_URL``, else the host with the public port of the web listener
    (``RUNPOD_TCP_PORT_8442``; the listener's own port when the host publishes no mapping for it)."""
    if (extra.get("PGW_PLATFORM_ENABLED") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    if extra.get("PGW_SERVICE_WEB_PUBLIC_URL"):
        return extra["PGW_SERVICE_WEB_PUBLIC_URL"].rstrip("/")
    own = (extra.get("PGW_SERVICE_WEB_PORT") or str(WEB_PORT)).strip()
    port = (env.get(f"RUNPOD_TCP_PORT_{own}") or "").strip()
    if not port.isdigit():
        log(f"the platform's web listener (TCP {own}) has no public port mapping: open TCP {own} to the people "
            "who use the platform; links name that port")
        port = own
    return url_for(host, int(port))


def url_for(host: str, port: int) -> str:
    try:
        if isinstance(ipaddress.ip_address(host), ipaddress.IPv6Address):
            return f"https://[{host}]:{port}"
    except ValueError:
        pass
    return f"https://{host}:{port}"


# ------------------------------------------------------------------------------------------------------ PKI
def _write_private(path: Path, data: bytes, uid: int | None = None) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    if uid is not None and os.geteuid() == 0:
        os.chown(tmp, uid, uid)
    os.replace(tmp, path)


def _new_ca(cn: str) -> tuple[Any, Any]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=CA_DAYS))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    return key, cert


def _load_or_create_ca(d: Path, stem: str, cn: str, key_uid: int | None) -> tuple[Any, Any]:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    kp, cp = d / f"{stem}.key", d / f"{stem}.pem"
    if kp.exists() and cp.exists():
        return (serialization.load_pem_private_key(kp.read_bytes(), password=None),
                x509.load_pem_x509_certificate(cp.read_bytes()))
    key, cert = _new_ca(cn)
    _write_private(kp, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.NoEncryption()), key_uid)
    cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    os.chmod(cp, 0o644)
    return key, cert


def ensure_pki(pki_dir: Path, names: list[str], *, service_uid: int | None = None) -> dict[str, Path]:
    """The provider PKI on the volume: the service CA (kept: SDK keys pin it), the client-issuing CA (kept; its key
    is readable by the service user, which signs installation certificates) and a fresh server certificate for
    ``names`` (the public address first). Returns the file paths."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    pki_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    ca_key, ca_cert = _load_or_create_ca(pki_dir, "service-ca", "PGW provider service CA", None)
    _load_or_create_ca(pki_dir, "client-ca", "PGW provider client-issuing CA", service_uid)
    key = ec.generate_private_key(ec.SECP256R1())
    sans: list[x509.GeneralName] = []
    for h in dict.fromkeys(names):
        try:
            sans.append(x509.IPAddress(ipaddress.ip_address(h)))
        except ValueError:
            sans.append(x509.DNSName(h))
    now = dt.datetime.now(dt.UTC)
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0][:64])]))
            .issuer_name(ca_cert.subject).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=SERVER_CERT_DAYS))
            .add_extension(x509.SubjectAlternativeName(sans), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    out = {"service_ca": pki_dir / "service-ca.pem", "service_ca_key": pki_dir / "service-ca.key",
           "server_cert": pki_dir / "server.pem", "server_key": pki_dir / "server.key",
           "client_ca": pki_dir / "client-ca.pem", "client_ca_key": pki_dir / "client-ca.key"}
    out["server_cert"].write_bytes(cert.public_bytes(serialization.Encoding.PEM)
                                   + ca_cert.public_bytes(serialization.Encoding.PEM))
    os.chmod(out["server_cert"], 0o644)
    _write_private(out["server_key"], key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                        serialization.NoEncryption()), service_uid)
    if service_uid is not None and os.geteuid() == 0:
        os.chown(pki_dir, 0, service_uid)
        os.chmod(pki_dir, 0o750)  # noqa: S103 - group = the service user only; the service user reads its files; the service CA key stays root's (0600)
    return out


def ca_sha256(pem_path: Path) -> str:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    cert = x509.load_pem_x509_certificate(pem_path.read_bytes())
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()


# ---------------------------------------------------------------------------------------------- service env
def service_env(*, data: Path, pki: dict[str, Path], packs: list[Path], public_url: str, lane_public_port: int | None,
                admin_token_sha256: str | None, key_env: str = "live", extra: dict[str, str] | None = None,
                device: str = "auto") -> dict[str, str]:
    """The service's complete environment (built from scratch: nothing of the boot's own environment leaks in, in
    particular not ``RUNPOD_API_KEY``)."""
    state = data / "state"
    env = {
        "PATH": "/opt/pgw/bin:/usr/local/bin:/usr/bin:/bin", "HOME": str(data / "home"), "LANG": "C.UTF-8",
        "PYTHONUNBUFFERED": "1", "PGW_LOG_LEVEL": "INFO", "PGW_LOG_JSON": "true",
        "PGW_SERVICE_HOST": "0.0.0.0",  # noqa: S104 - published through RunPod's public port mapping (TLS)
        "PGW_SERVICE_PORT": str(SERVICE_PORT),
        "PGW_SERVICE_METRICS_PORT": str(METRICS_PORT), "PGW_SERVICE_METRICS_HOST": "127.0.0.1",
        "PGW_SERVICE_PACKS": json.dumps([str(p) for p in packs]),
        "PGW_SERVICE_DEVICE": device,
        "PGW_SERVICE_TOKENS_FILE": str(state / "tenants.txt"),
        "PGW_SERVICE_MTLS_TENANTS_FILE": str(state / "mtls-tenants.txt"),
        "PGW_SERVICE_TLS__CERT_FILE": str(pki["server_cert"]),
        "PGW_SERVICE_TLS__KEY_FILE": str(pki["server_key"]),
        "PGW_SERVICE_TLS__CA_FILE": str(pki["client_ca"]),  # client certificates verified when presented
        "PGW_SERVICE_TLS__REQUIRE_CLIENT_CERT": "false",  # SDK installations have none before they enroll
        "PGW_SERVICE_PUBLIC_URL": public_url,
        "PGW_SERVICE_ENROLLMENT_CA_FILE": str(pki["service_ca"]),
        "PGW_SERVICE_CLIENT_ISSUING_CA_CERT_FILE": str(pki["client_ca"]),
        "PGW_SERVICE_CLIENT_ISSUING_CA_KEY_FILE": str(pki["client_ca_key"]),
        "PGW_SERVICE_CLIENT_CERT_VALIDITY_DAYS": "30",
        "PGW_SERVICE_ACCOUNTS_DB": str(state / "accounts.db"),
        "PGW_SERVICE_SDK_KEY_ENV": key_env,
        # client provisioning (/pgw/v1/provision/...): the SDK's default provisioner downloads the weight-free gateway
        # pack and the fingerprint-checked int8 weights from here (public artifacts; authenticated tenants only)
        "PGW_SERVICE_PROVISION": "true",
        **PROVIDER_TUNING_ENV,
    }
    if lane_public_port is not None:
        env["PGW_SERVICE_LANE_ADVERTISED_PORT"] = str(lane_public_port)
    else:  # no public lane port: the lane would announce an unreachable port
        env["PGW_SERVICE_LANE"] = "off"
        env.pop("PGW_SERVICE_LANE_PORT", None)
    if admin_token_sha256:
        env["PGW_SERVICE_ACCOUNTS_ADMIN_API"] = "true"
        env["PGW_SERVICE_ACCOUNTS_ADMIN_TOKEN_SHA256"] = json.dumps([admin_token_sha256])
    for k, v in (extra or {}).items():
        if k in PROTECTED_SETTINGS:
            raise BootError(f"{k} is set by the boot and cannot be overridden")
        env[k] = v
    return env


# -------------------------------------------------------------------------------------------- self-stop
def stop_self(pod_id: str, api_key: str, *, opener: Any = None, timeout: float = 30.0) -> bool:
    """Stop this pod through the RunPod REST API (``POST /pods/{id}/stop``) with the pod-scoped key. True on
    success. The key is sent in a header only and never logged."""
    req = urllib.request.Request(f"{REST_URL}/pods/{pod_id}/stop", method="POST", data=b"{}",  # noqa: S310
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                                          "User-Agent": "pgw-pod"})  # Cloudflare refuses urllib's default agent
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout) as r:
            return 200 <= int(getattr(r, "status", 200)) < 300
    except (urllib.error.URLError, OSError) as exc:
        log(f"self-stop through the RunPod API failed: {type(exc).__name__} "
            f"{getattr(exc, 'code', '')}".rstrip())
        return False


class StopTimer:
    """Server-side TTL: at ``stop_at`` call ``on_stop`` (drain the service), then stop the pod through the API.
    ``stop_at`` comes from the launcher (absolute), so a restarted container keeps the original deadline."""

    def __init__(self, stop_at: float | None, pod_id: str | None, api_key: str | None, on_stop: Any, *,
                 clock: Any = time.time, sleep: Any = time.sleep, stopper: Any = stop_self):
        self.stop_at, self.pod_id, self._key = stop_at, pod_id, api_key
        self.on_stop, self.clock, self.sleep, self.stopper = on_stop, clock, sleep, stopper
        self.fired = threading.Event()

    def run(self) -> None:
        if self.stop_at is None:
            return
        while (left := self.stop_at - self.clock()) > 0:
            self.sleep(min(left, 30.0))
        self.fired.set()
        log("TTL reached: draining the service and stopping this pod")
        try:
            self.on_stop()
        finally:
            ok = False
            if self.pod_id and self._key:
                for attempt in range(5):
                    if self.stopper(self.pod_id, self._key):
                        ok = True
                        break
                    self.sleep(min(60.0, 5.0 * 2 ** attempt))
            if not ok:
                log("WARNING: could not stop the pod through the RunPod API (no pod-scoped RUNPOD_API_KEY or the "
                    "API refused). The GPU keeps billing until the launcher's watchdog or `launch.py --stop` stops "
                    "it")

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.run, name="pgw-runpod-ttl", daemon=True)
        t.start()
        return t


# --------------------------------------------------------------------------------------------- packs
def _demote(uid: int | None) -> Any:
    if uid is None or os.geteuid() != 0:
        return None

    def fn() -> None:
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)
        try:  # PR_SET_NO_NEW_PRIVS: nothing the service runs can regain privileges
            import ctypes

            ctypes.CDLL(None, use_errno=True).prctl(38, 1, 0, 0, 0)
        except (OSError, AttributeError):
            pass

    return fn


#: Pack format ``pgw pack`` writes (pgw.modelpack.manifest.PACK_VERSION; format 2: bfloat16 embeddings / head).
#: A pack of another format on the volume is rebuilt: the client library pins the format-2 fingerprints.
PACK_FORMAT_VERSION = 2


def _pack_format(dst: Path) -> int | None:
    try:
        v = json.loads((dst / "manifest.json").read_text(encoding="utf-8")).get("version")
    except (OSError, ValueError, AttributeError):
        return None
    return v if isinstance(v, int) else None


#: The shard-wise packer (``pgw.modelpack.shardwise``: one checkpoint shard on disk at a time, plus one prefetched;
#: byte-identical to ``pgw pack``'s ``pack_checkpoint``, tests/modelpack/test_shardwise.py), run as the service user.
#: Peak volume: the pack plus ~2 shards (~8.5 GB) instead of the pack plus the whole bfloat16 checkpoint (15 / 65 /
#: 145 GB at 7B / 32B / 72B). ``PGW_RUNPOD_PACKER=whole`` falls back to ``pgw pack``.
SHARDWISE_PACK = (
    "import json, sys\n"
    "from pgw.modelpack.shardwise import stream_pack_checkpoint\n"
    "repo, out, name, rev, work = sys.argv[1:6]\n"
    "r = stream_pack_checkpoint(repo, out, work_dir=work, name=name, revision=rev or None, prefetch=1,\n"
    "                           overwrite=True, progress=lambda m: print('  ' + m, flush=True))\n"
    "print('packed', name, 'fingerprint', r.fingerprint, json.dumps(r.stats, default=str), flush=True)\n")


def pack_command(model: str, tmp: Path, work: Path, packer: str) -> list[str]:
    """The packing subprocess for ``model`` into ``tmp`` (``work``: the shard-wise packer's scratch)."""
    repo, rev = MODELS[model]
    if packer == "whole":
        return [sys.executable, "-m", "pgw.cli", "pack", repo, str(tmp), "--name", model, "--revision", rev, "-q"]
    if packer != "shardwise":
        raise BootError(f"PGW_RUNPOD_PACKER={packer!r}: use shardwise or whole")
    return [sys.executable, "-c", SHARDWISE_PACK, repo, str(tmp), model, rev, str(work)]


def ensure_pack(model: str, packs: Path, hf_home: Path, *, uid: int | None = None, packer: str | None = None) -> Path:
    """``packs/<model>`` built once from the pinned revision (shard by shard by default, :data:`SHARDWISE_PACK`), as
    the service user; rebuilt once when the volume holds a pack of an older format (the pinned fingerprints are of
    :data:`PACK_FORMAT_VERSION`)."""
    repo, rev = MODELS[model]
    dst = packs / model
    if (dst / "manifest.json").exists():
        found = _pack_format(dst)
        if found == PACK_FORMAT_VERSION:
            return dst
        log(f"{model}: pack format {found} on the volume, rebuilding as format {PACK_FORMAT_VERSION}")
    tmp = packs / f".{model}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"packing {model} ({repo}@{rev[:12]}) into the volume (first boot only)")
    env = {"PATH": "/opt/pgw/bin:/usr/local/bin:/usr/bin:/bin", "HOME": str(hf_home), "HF_HOME": str(hf_home),
           "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1"}
    for k in ("HF_TOKEN", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    t0 = time.time()
    packer = packer or os.environ.get("PGW_RUNPOD_PACKER") or "shardwise"
    work = packs / f".{model}.work"  # resumable scratch of the shard-wise packer (removed after a successful run)
    subprocess.run(pack_command(model, tmp, work, packer), env=env, check=True, preexec_fn=_demote(uid))  # noqa: S603
    shutil.rmtree(work, ignore_errors=True)
    if dst.exists():  # an older-format pack: replaced only once the new one is complete
        old = packs / f".{model}.old"
        shutil.rmtree(old, ignore_errors=True)
        os.replace(dst, old)
        os.replace(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(tmp, dst)
    shutil.rmtree(hf_home / "hub", ignore_errors=True)  # the checkpoint is not needed once packed
    log(f"packed {model} in {time.time() - t0:.0f}s")
    return dst


# ------------------------------------------------------------------------------------------------ main
def _chown_supported(data: Path) -> bool:
    """Whether ``data``'s file system lets root hand a directory to the service user (RunPod's pod volumes may not)."""
    probe = data / ".chown-probe"
    try:
        probe.mkdir(parents=True, exist_ok=True)
        os.chown(probe, SERVICE_UID, SERVICE_UID)
        return True
    except PermissionError:
        return False
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def relocate_if_no_chown(data: Path, uid: int | None, local: Path = Path("/var/lib/pgw-data")) -> None:
    """Keep the service unprivileged on volumes that refuse ``chown``: the data directory moves to the container's
    own disk and ``data`` becomes a symlink to it (every path stays the same; packs are rebuilt after a restart)."""
    if uid is None or os.geteuid() != 0 or data.is_symlink() or _chown_supported(data):
        return
    local.mkdir(parents=True, exist_ok=True)
    if data.exists():
        for child in data.iterdir():
            shutil.move(str(child), str(local / child.name))
        data.rmdir()
    data.symlink_to(local, target_is_directory=True)
    log(f"{data}: the volume refuses chown; data kept on the container disk at {local} (service stays uid {uid})")


def _prepare_dirs(data: Path, uid: int | None) -> None:
    for sub, mode in (("", 0o755), ("state", 0o700), ("packs", 0o755), ("hf", 0o700), ("logs", 0o700),
                      ("home", 0o700)):
        p = data / sub if sub else data
        p.mkdir(parents=True, exist_ok=True)
        os.chmod(p, mode)
        if uid is not None and os.geteuid() == 0 and sub:
            os.chown(p, uid, uid)
    for f in ("tenants.txt", "mtls-tenants.txt"):
        p = data / "state" / f
        if not p.exists():
            os.close(os.open(p, os.O_WRONLY | os.O_CREAT, 0o600))
        if uid is not None and os.geteuid() == 0:
            os.chown(p, uid, uid)


def _wait_ready(port: int, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    import ssl

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # loopback readiness probe of our own listener
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise BootError(f"the service exited with status {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"https://127.0.0.1:{port}/readyz", timeout=5, context=ctx) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2.0)
    raise BootError(f"the service was not ready after {timeout_s:.0f}s")


def provider_main(env: dict[str, str]) -> int:
    data = Path(env.get("PGW_RUNPOD_DATA") or DEFAULT_DATA)
    uid = SERVICE_UID if os.geteuid() == 0 else None
    models = parse_models(env.get("PGW_RUNPOD_MODELS"))
    host, port, lane_port = public_endpoint(env)
    url = url_for(host, port)
    stop_at = float(env["PGW_RUNPOD_STOP_AT"]) if env.get("PGW_RUNPOD_STOP_AT") else None
    admin_hash = (env.get("PGW_RUNPOD_ADMIN_TOKEN_SHA256") or "").strip().lower() or None
    extra = checked_service_env(env.get("PGW_RUNPOD_SERVICE_ENV"))
    key_env = env.get("PGW_RUNPOD_KEY_ENV") or "live"
    log(f"provider boot: models {', '.join(models)}, public URL {url}, lane port {lane_port}, "
        f"TTL {'until ' + time.strftime('%H:%M:%S UTC', time.gmtime(stop_at)) if stop_at else 'none (!)'}")
    proc: subprocess.Popen[bytes] | None = None

    def drain() -> None:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                proc.kill()

    timer = StopTimer(stop_at, env.get("RUNPOD_POD_ID"), env.get("RUNPOD_API_KEY"), drain)
    timer.start()  # before the (long) first-boot packing: the TTL holds from the start
    if stop_at is not None and stop_at <= time.time():
        timer.fired.wait(120)
        return 0
    relocate_if_no_chown(data, uid)
    _prepare_dirs(data, uid)
    # PGW_RUNPOD_EXTRA_HOSTS: further names of this machine (comma list), e.g. its private address when keys carry
    # the public one, so that keys issued for either address keep verifying the server certificate
    more_hosts = [h.strip() for h in os.environ.get("PGW_RUNPOD_EXTRA_HOSTS", "").split(",") if h.strip()]
    pki = ensure_pki(data / "pki", [host, *more_hosts, "localhost", "127.0.0.1"], service_uid=uid)
    bases, variants = split_models(models)
    packs = [ensure_pack(m, data / "packs", data / "hf", uid=uid) for m in bases]
    vdirs = [ensure_variant(v, data, variant_tables(v, env), uid=uid) for v in variants]
    senv = service_env(data=data, pki=pki, packs=packs, public_url=url, lane_public_port=lane_port,
                       admin_token_sha256=admin_hash, key_env=key_env,
                       extra={**extra, **variant_service_env(vdirs, extra)})
    web_url = web_endpoint(env, extra, host)
    if web_url is not None:
        senv.setdefault("PGW_SERVICE_WEB_PORT", str(WEB_PORT))
        senv.setdefault("PGW_SERVICE_WEB_PUBLIC_URL", web_url)
        log(f"developer platform for browsers: {web_url}/platform/ (the web listener: no client-certificate request)")
    status = {"service_url": url, "web_url": web_url, "ca_sha256": ca_sha256(pki["service_ca"]), "models": models,
              "variants": {v: str(d) for v, d in zip(variants, vdirs, strict=True)}, "lane_port": lane_port,
              "started_at": time.time(), "stop_at": stop_at,
              "pod_id": env.get("RUNPOD_POD_ID")}
    (data / "state" / "boot.json").write_text(json.dumps(status, indent=1) + "\n")
    logf = open(data / "logs" / "service.log", "ab")
    proc = subprocess.Popen([sys.executable, "-m", "pgw.cli", "service", "serve"], env=senv,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            preexec_fn=_demote(uid), cwd=str(data))

    def tee() -> None:
        assert proc is not None and proc.stdout is not None
        for line in iter(proc.stdout.readline, b""):
            logf.write(line)
            logf.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.flush()

    threading.Thread(target=tee, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: drain())
    try:
        _wait_ready(SERVICE_PORT, proc, timeout_s=1800)
        log(f"provider ready at {url} (CA sha256 {status['ca_sha256'][:16]}...)")
    except BootError as exc:
        log(f"ERROR: {exc}")
    rc = proc.wait()
    if timer.fired.is_set():
        timer.fired.wait(1)
        time.sleep(600)  # the API stop is on its way; do not restart the service meanwhile
        return 0
    log(f"service exited with status {rc}")
    return rc or 1


def client_main(env: dict[str, str]) -> int:
    """The client-side test pod: idle (``rtt_probe.py`` and the client library are in the image) until the TTL."""
    stop_at = float(env["PGW_RUNPOD_STOP_AT"]) if env.get("PGW_RUNPOD_STOP_AT") else None
    log("client test pod: run `python /opt/pgw-deploy/runpod/rtt_probe.py <provider URL> --ca-sha256 <hex>` and the "
        "client library here")
    timer = StopTimer(stop_at, env.get("RUNPOD_POD_ID"), env.get("RUNPOD_API_KEY"), lambda: None)
    t = timer.start()
    if stop_at is None:
        signal.pause()
    t.join()
    time.sleep(600)
    return 0


# ----------------------------------------------------------------------------------------- placement pods
#: The per-data-centre network volume with the pre-staged packs (docs/operations/placement.md, "Fast cold start").
PLACEMENT_PACKS = "/workspace/packs"
#: Where a placement pod keeps its own TLS key: memory only (tmpfs), never the volume (shared by every pod there).
PLACEMENT_KEY_DIR = "/dev/shm/pgw-pki"  # noqa: S108 - tmpfs on purpose (0700 dir, 0600 key)
#: How often a serving placement pod re-reads the tenant credential digests from the controller.
TENANT_SYNC_S = 30.0


def placement_service_env(*, data: Path, pki: dict[str, Path], packs: list[Path], public_url: str,
                          lane_public_port: int | None, extra: dict[str, str] | None = None,
                          device: str = "auto") -> dict[str, str]:
    """The service environment of a placement pod: like :func:`service_env` but with **no CA private key and no
    accounts database on the pod**: no SDK enrollment and no admin API here (those stay with the enrolled endpoint);
    tenants are authenticated against the digests the controller ships (tokens file, client-certificate subjects),
    client certificates against the client-issuing CA's *certificate*."""
    state = data / "state"
    env = {
        "PATH": "/opt/pgw/bin:/usr/local/bin:/usr/bin:/bin", "HOME": str(data / "home"), "LANG": "C.UTF-8",
        "PYTHONUNBUFFERED": "1", "PGW_LOG_LEVEL": "INFO", "PGW_LOG_JSON": "true",
        "PGW_SERVICE_HOST": "0.0.0.0",  # noqa: S104 - published through RunPod's public port mapping (TLS)
        "PGW_SERVICE_PORT": str(SERVICE_PORT),
        "PGW_SERVICE_METRICS_PORT": str(METRICS_PORT), "PGW_SERVICE_METRICS_HOST": "127.0.0.1",
        "PGW_SERVICE_PACKS": json.dumps([str(p) for p in packs]), "PGW_SERVICE_VERIFY_PACKS": "full",
        "PGW_SERVICE_DEVICE": device,
        "PGW_SERVICE_TOKENS_FILE": str(state / "tenants.txt"),
        "PGW_SERVICE_MTLS_TENANTS_FILE": str(state / "mtls-tenants.txt"),
        "PGW_SERVICE_TLS__CERT_FILE": str(pki["server_cert"]),
        "PGW_SERVICE_TLS__KEY_FILE": str(pki["server_key"]),
        "PGW_SERVICE_TLS__CA_FILE": str(pki["client_ca"]),
        "PGW_SERVICE_TLS__REQUIRE_CLIENT_CERT": "false",
        "PGW_SERVICE_PUBLIC_URL": public_url,
        "PGW_SERVICE_PROVISION": "true",
        **PROVIDER_TUNING_ENV,
    }
    if lane_public_port is not None:
        env["PGW_SERVICE_LANE_ADVERTISED_PORT"] = str(lane_public_port)
    else:
        env["PGW_SERVICE_LANE"] = "off"
        env.pop("PGW_SERVICE_LANE_PORT", None)
    for k, v in (extra or {}).items():
        if k in PROTECTED_SETTINGS or k.startswith(("PGW_SERVICE_ACCOUNTS", "PGW_SERVICE_CLIENT_ISSUING_CA",
                                                    "PGW_SERVICE_ENROLLMENT")):
            raise BootError(f"{k} is set by the boot and cannot be overridden on a placement pod")
        env[k] = v
    return env


def _controller(env: dict[str, str]) -> tuple[str, Any]:
    import base64
    import ssl

    url = (env.get("PGW_PLACEMENT_CONTROLLER") or "").rstrip("/")
    ca = env.get("PGW_PLACEMENT_CONTROLLER_CA_PEM_B64") or ""
    if not url.startswith("https://") or not ca:
        raise BootError("PGW_PLACEMENT_CONTROLLER (https) and PGW_PLACEMENT_CONTROLLER_CA_PEM_B64 are required")
    return url, ssl.create_default_context(cadata=base64.b64decode(ca).decode())  # the controller's CA only


def _post(url: str, body: dict[str, Any], ctx: Any, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",  # noqa: S310 - https only
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:  # noqa: S310
            return int(r.status), r.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b""


def _get(url: str, ctx: Any, headers: dict[str, str]) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers)  # noqa: S310 - https only
    try:
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:  # noqa: S310
            return int(r.status), r.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b""


def write_tenants(state: Path, digests: dict[str, Any], uid: int | None = None) -> None:
    """The controller's tenant credential digests -> the service's tokens and mTLS files (reloaded by it)."""
    for name, key in (("tenants.txt", "tokens_file"), ("mtls-tenants.txt", "mtls_file")):
        text = str(digests.get(key) or "")
        if "PRIVATE KEY" in text:  # never: the feed carries digests and subjects only
            raise BootError("the tenant feed carried key material; refusing it")
        _write_private(state / name, text.encode(), uid)


def placement_steps(env: dict[str, str], ctx: dict[str, Any], *, http_post: Any = None, http_get: Any = None,
                    start_service: Any = None, check_device: Any = None) -> list[Any]:
    """The boot of a placement pod as :class:`pgw.placement.registry.BootStep`s (timed; the first failure stops
    the boot before anything is listed): verify the pre-staged packs against the pinned fingerprints -> device check
    -> own key + CSR (tmpfs) -> register (leaf for RunPod's view of the pod's address) -> tenant digests -> start the
    service (load, the service's own self-tests, ``/readyz``) -> ready (the controller probes like a client, then
    lists the pod)."""
    from pgw.placement.certs import make_csr
    from pgw.placement.packs import verify_staged
    from pgw.placement.registry import BootStep, registration_request

    post = http_post or _post
    get = http_get or _get
    data = Path(env.get("PGW_RUNPOD_DATA") or DEFAULT_DATA)
    uid = SERVICE_UID if os.geteuid() == 0 else None
    packs_root = Path(env.get("PGW_PLACEMENT_PACKS") or PLACEMENT_PACKS)
    key_dir = Path(env.get("PGW_PLACEMENT_KEY_DIR") or PLACEMENT_KEY_DIR)
    models = split_models(parse_models(env.get("PGW_RUNPOD_MODELS")))[0]  # placement serves base packs only
    ctx.update(pod_id=env.get("RUNPOD_POD_ID") or "local", pod_name=env.get("PGW_PLACEMENT_POD_NAME") or "",
               dc=env.get("PGW_PLACEMENT_DC") or "", model=models[0], token=env.get("PGW_PLACEMENT_TOKEN") or "",
               selftests={}, fingerprints=[])

    def verify(c: dict[str, Any]) -> None:
        from pgw.modelpack.masked_head import head_fingerprint

        expected = json.loads(env["PGW_PLACEMENT_EXPECT_FP"]) if env.get("PGW_PLACEMENT_EXPECT_FP") else {}
        c["packs"] = []
        for m in models:
            pack = verify_staged(packs_root, m, expected=expected.get(m))  # raises on any mismatch
            c["fingerprints"] += [pack.fingerprint, head_fingerprint(pack.fingerprint)]
            c["packs"].append(packs_root / m)
            pack.close()
        c["selftests"]["pack_fingerprint"] = True

    def device(c: dict[str, Any]) -> None:
        ok = check_device() if check_device is not None else _cuda_ok()
        if not ok:
            raise BootError("no usable GPU")
        c["selftests"]["device"] = True

    def keygen(c: dict[str, Any]) -> None:
        key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        key, csr = make_csr(c["pod_id"])
        _write_private(key_dir / "server.key", key, uid)
        c["csr_pem"] = csr
        c["key_file"] = key_dir / "server.key"

    def register(c: dict[str, Any]) -> None:
        url, tls = _controller(env)
        code, body = post(f"{url}/placement/v1/register", registration_request(c), tls)
        if code != 200:
            raise BootError(f"registration refused (HTTP {code})")
        r = json.loads(body)
        pki = data / "pki"
        pki.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name, k in (("server.pem", "chain_pem"), ("root.pem", "root_pem"), ("client-ca.pem", "client_ca_pem")):
            (pki / name).write_text(str(r[k]))
            os.chmod(pki / name, 0o644)
        c["pki"] = {"server_cert": pki / "server.pem", "server_key": c["key_file"], "client_ca": pki / "client-ca.pem",
                    "root": pki / "root.pem"}
        c["pod_secret"], c["public_url"] = str(r["pod_secret"]), str(r["url"])

    def tenants(c: dict[str, Any]) -> None:
        url, tls = _controller(env)
        code, body = get(f"{url}/placement/v1/tenants", tls,
                         {"PGW-Pod-Id": c["pod_id"], "PGW-Pod-Secret": c["pod_secret"]})
        if code != 200:
            raise BootError(f"tenant digests refused (HTTP {code})")
        (data / "state").mkdir(parents=True, exist_ok=True, mode=0o700)
        write_tenants(data / "state", json.loads(body), uid)

    def service(c: dict[str, Any]) -> None:
        lane = int(env["PGW_PLACEMENT_LANE_PUBLIC_PORT"]) if env.get("PGW_PLACEMENT_LANE_PUBLIC_PORT") else None
        extra = checked_service_env(env.get("PGW_RUNPOD_SERVICE_ENV"))
        senv = placement_service_env(data=data, pki=c["pki"], packs=c["packs"], public_url=c["public_url"],
                                     lane_public_port=lane, extra=extra)
        c["service"] = (start_service or _start_placement_service)(senv, data, uid)

    def ready(c: dict[str, Any]) -> None:
        url, tls = _controller(env)
        code, _ = post(f"{url}/placement/v1/ready", {"pod_id": c["pod_id"], "pod_secret": c["pod_secret"]}, tls)
        if code != 204:
            raise BootError(f"activation refused (HTTP {code})")

    return [BootStep("verify_pack", verify), BootStep("device", device), BootStep("keygen", keygen),
            BootStep("register", register), BootStep("tenants", tenants), BootStep("service_ready", service),
            BootStep("activate", ready)]


def _cuda_ok() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _start_placement_service(senv: dict[str, str], data: Path, uid: int | None) -> subprocess.Popen[bytes]:
    _prepare_dirs(data, uid)
    logf = open(data / "logs" / "service.log", "ab")
    proc = subprocess.Popen([sys.executable, "-m", "pgw.cli", "service", "serve"], env=senv,
                            stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            preexec_fn=_demote(uid), cwd=str(data))
    _wait_ready(SERVICE_PORT, proc, timeout_s=1800)  # load + the service's own device self-tests + warm-up
    return proc


def placement_main(env: dict[str, str]) -> int:
    """A GPU pod started by the placement controller (``pgw-runpod-boot placement``): see :func:`placement_steps`.
    The TTL guard starts first, as for every pod; after activation the tenant digests are re-read every
    :data:`TENANT_SYNC_S`. The pod's leaf (24 h) outlives its TTL (at most 12 h by default), so it never renews."""
    from pgw.placement.registry import PodBoot

    stop_at = float(env["PGW_RUNPOD_STOP_AT"]) if env.get("PGW_RUNPOD_STOP_AT") else None
    if stop_at is None:
        raise BootError("a placement pod needs PGW_RUNPOD_STOP_AT (its TTL backstop)")
    ctx: dict[str, Any] = {}

    def drain() -> None:
        p = ctx.get("service")
        if p is not None and p.poll() is None:
            p.send_signal(signal.SIGTERM)
            with __import__("contextlib").suppress(subprocess.TimeoutExpired):
                p.wait(timeout=45)

    timer = StopTimer(stop_at, env.get("RUNPOD_POD_ID"), env.get("RUNPOD_API_KEY"), drain)
    timer.start()
    boot = PodBoot(placement_steps(env, ctx))
    try:
        boot.run(ctx)
    finally:
        log(f"placement boot timings (s): {json.dumps(boot.timings)}")
    data = Path(env.get("PGW_RUNPOD_DATA") or DEFAULT_DATA)
    uid = SERVICE_UID if os.geteuid() == 0 else None
    url, tls = _controller(env)
    proc = ctx["service"]
    while proc.poll() is None and not timer.fired.is_set():
        time.sleep(TENANT_SYNC_S)
        code, body = _get(f"{url}/placement/v1/tenants", tls,
                          {"PGW-Pod-Id": ctx["pod_id"], "PGW-Pod-Secret": ctx["pod_secret"]})
        if code == 200:
            write_tenants(data / "state", json.loads(body), uid)
        elif code == 403:  # the controller removed this pod: stop serving
            log("the controller no longer lists this pod; draining")
            drain()
    return 0


def stage_packs_main(env: dict[str, str]) -> int:
    """The CPU packer pod of a data centre: pack each model of ``PGW_RUNPOD_MODELS`` from its pinned revision into
    the network volume (shard-wise, one checkpoint shard on disk at a time), verify it in full against the pinned
    fingerprint, write ``fingerprints.json``, then stop. Re-running skips packs that already verify."""
    from pgw.placement.packs import verify_staged

    stop_at = float(env["PGW_RUNPOD_STOP_AT"]) if env.get("PGW_RUNPOD_STOP_AT") else None
    timer = StopTimer(stop_at, env.get("RUNPOD_POD_ID"), env.get("RUNPOD_API_KEY"), lambda: None)
    timer.start()
    root = Path(env.get("PGW_PLACEMENT_PACKS") or PLACEMENT_PACKS)
    root.mkdir(parents=True, exist_ok=True)
    out = {}
    for m in split_models(parse_models(env.get("PGW_RUNPOD_MODELS")))[0]:  # base packs (a variant: its base)
        try:
            p = verify_staged(root, m)
            log(f"{m}: already staged and verified")
        except Exception:
            ensure_pack(m, root, root / ".hf")
            p = verify_staged(root, m)
        out[m] = p.fingerprint
        p.close()
    (root / "fingerprints.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"staged: {json.dumps(out)}")
    if timer.stop_at is not None:
        timer.stop_at = time.time()  # done: stop now
        timer.fired.wait(120)
    return 0


def main(argv: list[str]) -> int:
    env = dict(os.environ)
    try:
        if argv[:1] == ["client"]:
            return client_main(env)
        if argv[:1] == ["placement"]:
            return placement_main(env)
        if argv[:1] == ["stage-packs"]:
            return stage_packs_main(env)
        return provider_main(env)
    except BootError as exc:
        log(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
