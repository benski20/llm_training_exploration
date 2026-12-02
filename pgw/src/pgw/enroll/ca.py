"""The service's certificate authority as a pin: reading a CA file and its SHA-256 fingerprint.

Used by both sides: the client checks the CA it is given against the pin in its enrollment code or SDK key before
it sends any secret; the service computes the pin it puts into a code. These functions were part of
``pgw.enroll.service`` (which still exports them); they live here so that the client distribution, which does not
ship the service side of enrollment, has them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pgw.core.errors import ConfigError

__all__ = ["ca_fingerprint", "load_ca_pem", "pinned_ca"]


def load_ca_pem(path: Path) -> str:
    """PEM text of the first certificate in ``path`` (validated).

    Raises:
        ConfigError: unreadable file or no certificate in it.
    """
    from cryptography import x509

    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read CA certificate {path}: {exc.strerror}") from exc
    try:
        certs = x509.load_pem_x509_certificates(data)
    except ValueError as exc:
        raise ConfigError(f"{Path(path).name} does not contain a PEM certificate") from exc
    from cryptography.hazmat.primitives import serialization

    return certs[0].public_bytes(serialization.Encoding.PEM).decode("ascii")


def pinned_ca(pem: str | bytes) -> tuple[bytes, str]:
    """``(SHA-256 of the DER, canonical PEM)`` of a CA reply that must hold exactly one certificate.

    A client that checks only the first certificate of a reply against its pin and then trusts the whole text
    (``ssl.create_default_context(cadata=...)``) would also trust any certificate an on-path attacker appends
    (security review 2026-11, S2). Callers trust the returned PEM only, which holds the pinned certificate alone.

    Raises:
        ConfigError: no certificate, or more than one.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    data = pem.encode("ascii", "replace") if isinstance(pem, str) else pem
    try:
        certs = x509.load_pem_x509_certificates(data)
    except ValueError as exc:
        raise ConfigError("not a PEM certificate") from exc
    if len(certs) != 1:
        raise ConfigError(f"expected exactly one CA certificate, got {len(certs)}")
    der = certs[0].public_bytes(serialization.Encoding.DER)
    return hashlib.sha256(der).digest(), certs[0].public_bytes(serialization.Encoding.PEM).decode("ascii")


def ca_fingerprint(pem: str | bytes) -> bytes:
    """SHA-256 of the DER encoding of the first certificate in ``pem`` (what enrollment codes pin)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    data = pem.encode("ascii") if isinstance(pem, str) else pem
    try:
        cert = x509.load_pem_x509_certificates(data)[0]
    except (ValueError, IndexError) as exc:
        raise ConfigError("not a PEM certificate") from exc
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).digest()
