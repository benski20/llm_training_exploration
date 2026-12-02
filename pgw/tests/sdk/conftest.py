"""Fixtures of the client-library tests.

``sdk_pack_dir`` (session)
    The tiny random Qwen2 checkpoint packed under a supported model name (``qwen2.5-0.5b-instruct``), or the real
    Qwen2.5-0.5B-Instruct with ``PGW_SDK_E2E_MODEL=qwen`` (network).
``pki`` (session)
    A provider CA with a server certificate for 127.0.0.1 and a client-issuing CA (files).
``provider`` (module)
    A real ``pgw service`` process on loopback (CPU; TLS; TCP+TLS trip lane; masked LM head served; pks-v3 maskgen
    on; accounts with the admin API, provisioning and the developer console; :mod:`tests.sdk.provider_main`). Keys
    are created and revoked through the admin API (``Provider.new_key`` / ``revoke``).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import ipaddress
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

MODEL = "qwen2.5-0.5b-instruct"
ROOT = Path(__file__).resolve().parents[2]


def _ca(cn: str) -> tuple[Any, Any]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = dt.datetime.now(dt.UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    return cert, key


def _server_leaf(ca: tuple[Any, Any], ips: tuple[str, ...] = ("127.0.0.1",)) -> tuple[bytes, bytes]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = dt.datetime.now(dt.UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
            .issuer_name(ca[0].subject).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(i)) for i in ips]),
                           critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca[1].public_key()), critical=False)
            .sign(ca[1], hashes.SHA256()))
    return (cert.public_bytes(serialization.Encoding.PEM),
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()))


def make_pki(d: Path, ips: tuple[str, ...] = ("127.0.0.1",)) -> dict[str, Any]:
    """Provider CA + server certificate for 127.0.0.1 (and any further ``ips``) + client-issuing CA, as files under
    ``d``."""
    from cryptography.hazmat.primitives import serialization

    ca, client_ca = _ca("provider-ca"), _ca("client-issuing-ca")
    srv_pem, srv_key = _server_leaf(ca, ips)
    out: dict[str, Any] = {}
    files = {"ca.pem": ca[0].public_bytes(serialization.Encoding.PEM), "server.pem": srv_pem, "server.key": srv_key,
             "client-ca.pem": client_ca[0].public_bytes(serialization.Encoding.PEM),
             "client-ca.key": client_ca[1].private_bytes(serialization.Encoding.PEM,
                                                         serialization.PrivateFormat.PKCS8,
                                                         serialization.NoEncryption())}
    for name, data in files.items():
        (d / name).write_bytes(data)
        (d / name).chmod(0o600)
        out[name] = d / name
    out["ca_sha256"] = hashlib.sha256(ca[0].public_bytes(serialization.Encoding.DER)).digest()
    return out


@pytest.fixture(scope="session")
def pki(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return make_pki(tmp_path_factory.mktemp("sdk-pki"))


@pytest.fixture(scope="session")
def sdk_pack_dir(tiny_hf_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    from pgw.modelpack import pack_checkpoint

    src: Path | str = tiny_hf_dir
    if os.environ.get("PGW_SDK_E2E_MODEL", "tiny").lower() == "qwen":  # pragma: no cover - network
        from huggingface_hub import snapshot_download

        src = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", allow_patterns=["*.json", "*.safetensors", "*.txt"])
    out = tmp_path_factory.mktemp("sdk-pack") / "pack"
    pack_checkpoint(src, out, name=MODEL)
    return out


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class Provider:
    """The running provider process and what the tests drive it with."""

    url: str
    proc: subprocess.Popen[bytes]
    log: Path
    tamper_file: Path
    ca_sha256: bytes
    lane_port: int
    pack_dir: Path
    ca_file: Path
    admin_token: str
    root: Path
    org: str = "acme"
    env: dict[str, str] | None = None
    port: int = 0
    #: The platform's address for browsers (the web listener: no client-certificate request).
    web_url: str = ""

    def admin(self, method: str, path: str, **kw: Any) -> Any:
        """One admin API call (``/pgw/v1/admin``) with the bootstrap admin token; returns the JSON reply."""
        base = f"https://127.0.0.1:{self.port}" if self.port else self.url  # direct, never through a test proxy
        r = httpx.request(method, f"{base}/pgw/v1/admin{path}", verify=str(self.ca_file), timeout=30.0,
                          trust_env=False, headers={"Authorization": f"Bearer {self.admin_token}"}, **kw)
        assert r.status_code == 200, (r.status_code, r.text)
        return r.json()

    def new_key(self, name: str = "sdk-test", **limits: Any) -> str:
        """A fresh SDK key of the test organisation (``env = test``), shown once by the admin API."""
        return str(self.admin("POST", f"/orgs/{self.org}/keys", json={"name": name, "env": "test", **limits})["key"])

    def revoke(self, key: str) -> None:
        from pgw.sdk.keys import parse_key

        self.admin("POST", f"/orgs/{self.org}/keys/{parse_key(key).key_id_str}/revoke")

    @staticmethod
    def tenant(key: str) -> str:
        """The provider's tenant of an SDK key (``sdk.<key id hex>``)."""
        from pgw.sdk.keys import parse_key

        return "sdk." + parse_key(key).key_id_hex

    def tail(self, n: int = 8000) -> str:
        try:
            return self.log.read_text(errors="replace")[-n:]
        except OSError:  # pragma: no cover
            return ""


def start_provider(root: Path, pack_dir: Path, pki: dict[str, Any], *, extra_env: dict[str, str] | None = None,
                   ready_timeout_s: float = 300.0, port: int | None = None, lane_port: int | None = None,
                   public_port: int | None = None, public_lane_port: int | None = None,
                   create_org: bool = True) -> Provider:
    """Start the provider. Every port is free unless given; ``public_port`` / ``public_lane_port`` are what the
    provider tells clients (its SDK keys' URL, the lane tickets), e.g. a fault-injection proxy in front of it.
    ``create_org=False``: a second endpoint sharing another provider's accounts (the organisation exists)."""
    import secrets as _secrets

    port, lane_port = port or free_port(), lane_port or free_port()
    web_port = free_port()  # the platform's listener for browsers (its default port is one per machine)
    url = f"https://127.0.0.1:{public_port or port}"
    secrets = root / "secrets"
    secrets.mkdir(mode=0o700, exist_ok=True)
    tamper = root / "tamper.flag"
    admin_token = "pgwa-test-" + _secrets.token_urlsafe(24)
    admin_sha = hashlib.sha256(admin_token.encode()).hexdigest()
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    env.update({
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")]),
        "OMP_NUM_THREADS": "2",
        "PGW_SERVICE_HOST": "127.0.0.1", "PGW_SERVICE_PORT": str(port), "PGW_SERVICE_WEB_PORT": str(web_port),
        "PGW_SERVICE_PACKS": json.dumps([str(pack_dir)]), "PGW_SERVICE_RINGS": json.dumps(["K32A12C27"]),
        "PGW_SERVICE_DEVICE": "cpu", "PGW_SERVICE_VERIFY_PACKS": "full", "PGW_SERVICE_CPU_WORKERS": "2",
        "PGW_SERVICE_WARMUP": "false", "PGW_SERVICE_BATCH_WINDOW_MS": "1",
        "PGW_SERVICE_TLS__CERT_FILE": str(pki["server.pem"]), "PGW_SERVICE_TLS__KEY_FILE": str(pki["server.key"]),
        "PGW_SERVICE_TLS__CA_FILE": str(pki["client-ca.pem"]),
        "PGW_SERVICE_TOKENS_FILE": str(secrets / "tokens"),
        "PGW_SERVICE_MTLS_TENANTS_FILE": str(secrets / "mtls_tenants"),
        "PGW_SERVICE_ENROLLMENT_FILE": str(secrets / "enrollment.json"),
        "PGW_SERVICE_PUBLIC_URL": url, "PGW_SERVICE_ENROLLMENT_CA_FILE": str(pki["ca.pem"]),
        "PGW_SERVICE_CLIENT_ISSUING_CA_CERT_FILE": str(pki["client-ca.pem"]),
        "PGW_SERVICE_CLIENT_ISSUING_CA_KEY_FILE": str(pki["client-ca.key"]),
        "PGW_SERVICE_LANE": "tcp", "PGW_SERVICE_LANE_PORT": str(lane_port),
        "PGW_SERVICE_MASKED_HEAD": "also", "PGW_SERVICE_MASKGEN_V3": "true",
        "PGW_SERVICE_ACCOUNTS_DB": str(secrets / "accounts.db"), "PGW_SERVICE_ACCOUNTS_ADMIN_API": "true",
        "PGW_SERVICE_ACCOUNTS_ADMIN_TOKEN_SHA256": json.dumps([admin_sha]),
        "PGW_SERVICE_ACCOUNTS_FLUSH_S": "0.5", "PGW_SERVICE_ACCOUNTS_REFRESH_S": "0.5",
        "PGW_SERVICE_SDK_ENROLLS_PER_KEY_PER_HOUR": "1000",
        "PGW_SERVICE_PROVISION": "true", "PGW_PLATFORM_ENABLED": "1",
        "PGW_TEST_TAMPER_FILE": str(tamper),
        "PGW_TEST_MASKGEN_HANG_FILE": str(root / "maskgen-hang.flag"),
    })
    if public_lane_port:
        env["PGW_SERVICE_LANE_ADVERTISED_PORT"] = str(public_lane_port)
    (secrets / "tokens").touch(mode=0o600)
    (secrets / "mtls_tenants").touch(mode=0o600)
    env.update(extra_env or {})
    prov = Provider(url, None, root / "provider.log", tamper, pki["ca_sha256"], lane_port, pack_dir,  # type: ignore[arg-type]
                    pki["ca.pem"], admin_token, root, env=env, port=port, web_url=f"https://127.0.0.1:{web_port}")
    _launch(prov, ready_timeout_s)
    if create_org:
        prov.admin("POST", "/orgs", json={"org_id": prov.org, "name": "Acme"})
    return prov


def _launch(prov: Provider, ready_timeout_s: float = 300.0) -> None:
    fh = prov.log.open("ab")
    prov.proc = subprocess.Popen([sys.executable, "-m", "tests.sdk.provider_main"], env=prov.env, cwd=str(ROOT),
                                 stdout=fh, stderr=subprocess.STDOUT)
    fh.close()
    direct = f"https://127.0.0.1:{prov.port}"
    t0 = time.monotonic()
    while time.monotonic() - t0 < ready_timeout_s:
        if prov.proc.poll() is not None:
            raise AssertionError(f"provider exited {prov.proc.returncode}:\n{prov.tail()}")
        try:
            r = httpx.get(f"{direct}/readyz", verify=str(prov.ca_file), timeout=5.0, trust_env=False)
            if r.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    prov.proc.kill()
    raise AssertionError(f"provider not ready:\n{prov.tail()}")


def restart_provider(p: Provider, *, kill: bool = True, ready_timeout_s: float = 300.0) -> None:
    """Stop the provider (SIGKILL: a crash; else SIGTERM) and start it again on the same ports and state (accounts,
    tokens, client-certificate mappings survive; lane tickets and open connections do not)."""
    if p.proc.poll() is None:
        if kill:
            p.proc.kill()
        else:
            p.proc.terminate()
        p.proc.wait(timeout=60)
    _launch(p, ready_timeout_s)


def stop_provider(p: Provider) -> None:
    if p.proc.poll() is None:
        p.proc.terminate()
        try:
            p.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover
            p.proc.kill()
            p.proc.wait(timeout=10)


@pytest.fixture(autouse=True, scope="module")
def _restore_native_env() -> Iterator[None]:
    """Clients set the native-stack switches process-wide (``setdefault``); keep them out of other test modules."""
    from pgw.maskstore import store as _store
    from pgw.sdk.engine import NATIVE_ENV

    saved = {k: os.environ.get(k) for k in NATIVE_ENV}
    ahead = _store.TRIP_DECRYPT_AHEAD
    try:
        yield
    finally:
        _store.TRIP_DECRYPT_AHEAD = ahead
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.fixture(scope="module")
def provider(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    p = start_provider(tmp_path_factory.mktemp("sdk-provider"), sdk_pack_dir, pki)
    try:
        yield p
    finally:
        stop_provider(p)
