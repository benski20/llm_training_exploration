"""Pieces shared by the mask box and its laptops: the pairing string, the lane spec, the box certificate and the
pinned HTTPS client.

Pairing string (what the admin sends to users; one line)::

    pgwmb1:<host>:<port>:<certificate pin>:<secret>

``<host>`` is a DNS name or an IP address (IPv6 in brackets); ``<certificate pin>`` is the first 32 hex digits
(128 bits) of the SHA-256 of the box's TLS certificate (DER); ``<secret>`` is the pairing secret (32 URL-safe
characters, 192 bits; the box stores only its SHA-256). The laptop connects to ``host:port``, refuses any
certificate whose SHA-256 does not start with the pin (no CA, no host name check: the pin is the authentication),
and presents the secret once to get its own per-laptop token.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import ipaddress
import json
import re
import secrets
import socket
import ssl
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError, IntegrityError

__all__ = [
    "PAIRING_PREFIX", "PIN_HEX", "BoxHTTP", "LaneSpec", "PairingString", "cert_pin", "ensure_box_certificate",
    "new_secret", "sha256_hex",
]

PAIRING_PREFIX = "pgwmb1"
#: Hex digits of the certificate SHA-256 carried in the pairing string (128 bits).
PIN_HEX = 32
_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{24,128}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HOST_RE = re.compile(r"^[A-Za-z0-9.-]{1,253}$")
#: Largest JSON body either side accepts (pairing, lane registration).
MAX_JSON_BODY = 64 << 10
API = "/pgw/v1/maskbox"


def sha256_hex(data: str | bytes) -> str:
    """SHA-256 hex of a secret (high-entropy secrets: a plain hash is enough at rest)."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def new_secret(nbytes: int = 24) -> str:
    """A fresh URL-safe random secret (``nbytes`` of entropy)."""
    return secrets.token_urlsafe(nbytes)


# ---- pairing string ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PairingString:
    """A parsed pairing string (see the module docstring). ``secret`` is sensitive: never log :meth:`format`."""

    host: str
    port: int
    pin: str
    secret: str

    @classmethod
    def parse(cls, text: str) -> PairingString:
        """Parse ``pgwmb1:<host>:<port>:<pin>:<secret>``.

        Raises:
            ConfigError: anything malformed (the message never echoes the secret).
        """
        s = (text or "").strip()
        if not s.startswith(PAIRING_PREFIX + ":"):
            raise ConfigError(f"not a mask box pairing string (it starts with '{PAIRING_PREFIX}:')")
        parts = s[len(PAIRING_PREFIX) + 1:].rsplit(":", 3)
        if len(parts) != 4:
            raise ConfigError("mask box pairing string: expected pgwmb1:<host>:<port>:<pin>:<secret>")
        host, port_s, pin, secret = parts
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
            try:
                ipaddress.IPv6Address(host)
            except ValueError as exc:
                raise ConfigError("mask box pairing string: bad IPv6 address") from exc
        elif not _HOST_RE.match(host):
            raise ConfigError("mask box pairing string: bad host name")
        if not port_s.isdigit() or not 0 < int(port_s) < 65536:
            raise ConfigError("mask box pairing string: bad port")
        pin = pin.lower()
        if not re.fullmatch(f"[0-9a-f]{{{PIN_HEX}}}", pin):
            raise ConfigError(f"mask box pairing string: the certificate pin must be {PIN_HEX} hex digits")
        if not _SECRET_RE.match(secret):
            raise ConfigError("mask box pairing string: malformed secret")
        return cls(host, int(port_s), pin, secret)

    def format(self) -> str:
        """The one-line string (contains the secret)."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{PAIRING_PREFIX}:{host}:{self.port}:{self.pin}:{self.secret}"

    @property
    def address(self) -> str:
        """``host:port`` (no secret)."""
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"

    def __repr__(self) -> str:  # never the secret
        return f"PairingString(address={self.address!r}, pin={self.pin!r})"


# ---- lane spec -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LaneSpec:
    """The masks one laptop model needs: what its gateway reserves under (public values only).

    Attributes:
        fingerprint: The store fingerprint the laptop's gateway reserves masks under (the masked-head pack's, or the
            fused2 lane fingerprint).
        pack_fingerprint: The base int8 pack the masks are computed from (the box must hold it).
        ring: The mask ring, e.g. ``K32A12C27``.
        check_field: ``"p31"`` / ``"ring"`` (standard schedule) or ``"p61"`` (fused2).
        masked_head: The LM head is a masked linear (standard schedule).
        schedule: ``"standard"`` or ``"fused2"``.
        variant_fingerprint: A model variant's fingerprint (fused2 only; the box needs its directory).
        model: The model name (informational).
    """

    fingerprint: str
    pack_fingerprint: str
    ring: str
    check_field: str
    masked_head: bool = False
    schedule: str = "standard"
    variant_fingerprint: str | None = None
    model: str = ""

    def __post_init__(self) -> None:
        from pgw.core.ring import RingParams

        for name in ("fingerprint", "pack_fingerprint"):
            if not _HEX64.match(str(getattr(self, name))):
                raise ConfigError(f"lane {name} must be 64 lowercase hex digits")
        if self.variant_fingerprint is not None and not _HEX64.match(str(self.variant_fingerprint)):
            raise ConfigError("lane variant_fingerprint must be 64 lowercase hex digits")
        RingParams.from_name(self.ring)  # raises ConfigError on an unknown ring
        if self.schedule not in ("standard", "fused2"):
            raise ConfigError("lane schedule must be 'standard' or 'fused2'")
        want = ("p61",) if self.schedule == "fused2" else ("p31", "ring")
        if self.check_field not in want:
            raise ConfigError(f"lane check_field must be one of {want} for schedule {self.schedule!r}")
        if self.schedule == "fused2" and self.masked_head:
            raise ConfigError("a fused2 lane folds the head itself (masked_head must be false)")
        if self.schedule == "standard" and self.variant_fingerprint is not None:
            raise ConfigError("model variants run the fused2 schedule")
        if len(self.model) > 128:
            raise ConfigError("lane model name too long")

    @property
    def key(self) -> str:
        """Identity of the lane (16 hex): every field but the informational model name."""
        d = asdict(self)
        d.pop("model")
        return sha256_hex(json.dumps(d, sort_keys=True, separators=(",", ":")))[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Any) -> LaneSpec:
        """Parse a lane from JSON (unknown fields refused).

        Raises:
            ConfigError: malformed lane.
        """
        if not isinstance(d, dict):
            raise ConfigError("lane must be an object")
        known = {"fingerprint", "pack_fingerprint", "ring", "check_field", "masked_head", "schedule",
                 "variant_fingerprint", "model"}
        bad = sorted(set(d) - known)
        if bad:
            raise ConfigError(f"lane has unknown field(s): {', '.join(bad)}")
        try:
            return cls(fingerprint=str(d["fingerprint"]).lower(), pack_fingerprint=str(d["pack_fingerprint"]).lower(),
                       ring=str(d["ring"]).upper(), check_field=str(d["check_field"]),
                       masked_head=bool(d.get("masked_head", False)), schedule=str(d.get("schedule", "standard")),
                       variant_fingerprint=(str(d["variant_fingerprint"]).lower()
                                            if d.get("variant_fingerprint") else None),
                       model=str(d.get("model", ""))[:128])
        except KeyError as exc:
            raise ConfigError(f"lane misses {exc.args[0]!r}") from None


# ---- the box certificate ----------------------------------------------------------------------------------------
def cert_pin(cert_der: bytes) -> str:
    """The full SHA-256 hex of a certificate (DER); pairing strings carry its first :data:`PIN_HEX` digits."""
    return hashlib.sha256(cert_der).hexdigest()


def ensure_box_certificate(tls_dir: Path, names: tuple[str, ...] = ()) -> tuple[Path, Path, str]:
    """The box's self-signed TLS certificate and key under ``tls_dir`` (created on first start: ECDSA P-256, 10
    years, the given DNS names / IP addresses plus ``localhost`` as SANs; the key file 0600). Returns ``(cert file,
    key file, SHA-256 hex of the certificate)``. An existing pair is reused as is (its pin is what laptops hold)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    tls_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    cert_f, key_f = tls_dir / "cert.pem", tls_dir / "key.pem"
    if not (cert_f.exists() and key_f.exists()):
        key = ec.generate_private_key(ec.SECP256R1())
        now = dt.datetime.now(dt.UTC)
        sans: list[x509.GeneralName] = [x509.DNSName("localhost")]
        for n in names:
            n = n.strip("[]")
            if not n or n in ("0.0.0.0", "::"):  # noqa: S104 - bind-all is not a name
                continue
            try:
                sans.append(x509.IPAddress(ipaddress.ip_address(n)))
            except ValueError:
                if _HOST_RE.match(n):
                    sans.append(x509.DNSName(n))
        cn = next((n for n in names if n and n not in ("0.0.0.0", "::")), "pgw-maskbox")  # noqa: S104
        cert = (x509.CertificateBuilder()
                .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn[:64])]))
                .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn[:64])]))
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=3650))
                .add_extension(x509.SubjectAlternativeName(list(dict.fromkeys(sans))), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .sign(key, hashes.SHA256()))
        from pgw.maskstore.counters import atomic_write

        atomic_write(key_f, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption()), mode=0o600)
        atomic_write(cert_f, cert.public_bytes(serialization.Encoding.PEM), mode=0o644)
    der = ssl.PEM_cert_to_DER_cert(cert_f.read_text())
    return cert_f, key_f, cert_pin(der)


# ---- pinned HTTPS client ----------------------------------------------------------------------------------------
class _PinnedConnection(http.client.HTTPSConnection):
    """An HTTPS connection that accepts exactly the certificate whose SHA-256 starts with ``pin`` (checked right
    after the handshake, before any request byte is sent)."""

    def __init__(self, host: str, port: int, pin: str, timeout: float):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE  # the pin below is the authentication (self-signed box certificate)
        super().__init__(host, port, timeout=timeout, context=ctx)
        self._pin = pin.lower()

    def connect(self) -> None:
        super().connect()
        sock: Any = self.sock
        der = sock.getpeercert(binary_form=True)
        if not der or not cert_pin(der).startswith(self._pin):
            sock.close()
            self.sock = None
            raise IntegrityError(
                "the mask box's TLS certificate does not match the pin in the pairing string (another machine "
                "answers at that address, or the box's certificate was replaced): refusing to talk to it",
                details={"address": f"{self.host}:{self.port}"})


class BoxHTTP:
    """Small JSON / file client for one mask box (pinned certificate, optional per-laptop bearer token, no proxies:
    the box is on the customer's own network)."""

    def __init__(self, host: str, port: int, pin: str, *, token: str | None = None, timeout_s: float = 30.0):
        self.host, self.port, self.pin = host, int(port), pin
        self.token = token
        self.timeout_s = float(timeout_s)

    @classmethod
    def from_pairing(cls, p: PairingString, **kw: Any) -> BoxHTTP:
        return cls(p.host, p.port, p.pin, **kw)

    def _conn(self) -> _PinnedConnection:
        return _PinnedConnection(self.host, self.port, self.pin, self.timeout_s)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        h = {"User-Agent": "pgw-maskbox-client/1", "Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        h.update(extra or {})
        return h

    def json(self, method: str, path: str, body: Any = None, *, headers: dict[str, str] | None = None) -> Any:
        """One JSON request; returns the parsed reply.

        Raises:
            IntegrityError: certificate pin mismatch.
            BoxHTTPError: an HTTP error status (``status`` and the box's ``error`` message).
            OSError: the box cannot be reached.
        """
        data = None if body is None else json.dumps(body).encode()
        h = self._headers(headers)
        if data is not None:
            h["Content-Type"] = "application/json"
        c = self._conn()
        try:
            c.request(method, API + path, body=data, headers=h)
            r = c.getresponse()
            raw = r.read(MAX_JSON_BODY * 64)
            try:
                obj = json.loads(raw.decode() or "null")
            except ValueError:
                obj = None
            if r.status >= 400:
                msg = obj.get("error") if isinstance(obj, dict) else None
                raise BoxHTTPError(int(r.status), str(msg or r.reason))
            return obj
        finally:
            c.close()

    def download(self, path: str, dest: Path) -> int:
        """Stream a file to ``dest`` (written as ``dest.part``, fsynced, renamed); returns its size."""
        import os
        import shutil

        tmp = dest.with_name(dest.name + ".part")
        c = self._conn()
        try:
            c.request("GET", API + path, headers=self._headers({"Accept": "application/octet-stream"}))
            r = c.getresponse()
            if r.status != 200:
                r.read(4096)
                raise BoxHTTPError(int(r.status), str(r.reason))
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dest)
            return dest.stat().st_size
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            c.close()


class BoxHTTPError(OSError):
    """An HTTP error status from the mask box."""

    def __init__(self, status: int, message: str):
        super().__init__(f"mask box answered HTTP {status}: {message}")
        self.status = status
        self.message = message


def resolve_advertise(listen_host: str) -> str:
    """The host name laptops should use when none is configured: the listen address, or this machine's FQDN when
    the box listens on every interface."""
    if listen_host not in ("", "0.0.0.0", "::"):  # noqa: S104
        return listen_host
    return socket.getfqdn() or socket.gethostname()
