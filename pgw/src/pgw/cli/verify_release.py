"""``pgw verify-release``: check a release file against the release's signed checksum list.

A release of ``pgw-sdk`` is a set of files (wheels, hash-locked requirements files) with a ``SHA256SUMS`` file that
lists the SHA-256 of each and a signature over that list (``scripts/release.py`` writes them):

* ``SHA256SUMS.asc``: a detached OpenPGP signature. The signer is named by the **fingerprint** of the release key;
  a signature by any other key, however valid, is refused.
* ``SHA256SUMS.sigstore.json``: a Sigstore bundle (keyless signing in CI). The signer is named by the certificate
  **identity** and the OIDC **issuer** that the release was signed under.

The check has two halves and both must hold: the signature over ``SHA256SUMS`` is by the named signer, and the file's
SHA-256 is the one ``SHA256SUMS`` lists under the file's name. A file can also be checked against its own detached
signature (``<file>.asc`` / ``<file>.sigstore.json``, without ``--sums``).

The signer is never taken from the files being checked. It comes from the caller (``--signer``, from the onboarding
letter or the provider's release page) or from :data:`RELEASE_SIGNERS`, the identities pinned in the installed
release, with which a trusted install checks the next release before an upgrade. The first install cannot be checked
by the package itself: ``docs/sdk/installing.md`` gives the same checks with ``sha256sum`` and ``gpg`` or ``cosign``.

This module uses the standard library and the ``gpg`` / ``cosign`` programs (or the ``sigstore`` Python package) only;
``scripts/release.py`` loads it by path to check what it has just signed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

__all__ = ["RELEASE_SIGNERS", "VerifyError", "parse_sums", "sha256_file", "verify_release", "verify_signature"]

#: The signing identities of official releases, pinned in the package: OpenPGP fingerprints (40 hex digits) or
#: ``"<certificate identity> <OIDC issuer>"`` pairs for Sigstore. EMPTY until the owner has created the release
#: identity (RELEASING.md, step 3): until then ``--signer`` is required.
RELEASE_SIGNERS: tuple[str, ...] = ()

GPG_SUFFIXES = (".asc", ".sig", ".gpg")
SIGSTORE_SUFFIXES = (".sigstore.json", ".sigstore", ".bundle")
_FINGERPRINT = re.compile(r"[0-9A-F]{40}([0-9A-F]{24})?")


class VerifyError(Exception):
    """The release file is not what the signer released, or it could not be checked. One line, no secrets."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_sums(text: str) -> dict[str, str]:
    """``SHA256SUMS`` (the format of ``sha256sum``): file name -> lower-case hex digest. Anything else is refused."""
    out: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *]([^/\\]+)", line)
        if m is None:
            raise VerifyError(f"SHA256SUMS line {n} is not '<sha256>  <file name>'")
        if m[2] in out:
            raise VerifyError(f"SHA256SUMS lists {m[2]} twice")
        out[m[2]] = m[1].lower()
    if not out:
        raise VerifyError("SHA256SUMS is empty")
    return out


def normal_fingerprint(text: str) -> str | None:
    """The fingerprint without spaces, colons or a ``gpg:`` / ``0x`` prefix, upper case; None when it is not one."""
    fp = re.sub(r"[\s:]", "", text).upper()
    fp = fp.removeprefix("GPG").removeprefix("0X")
    return fp if _FINGERPRINT.fullmatch(fp) else None


def _run(args: Sequence[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(args), capture_output=True, text=True, check=False, env=env, timeout=300)  # noqa: S603


def _last_line(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1][:300] if lines else "no output"


def verify_gpg(path: Path, signature: Path, fingerprint: str, key_file: Path | None = None) -> str:
    """Detached OpenPGP signature of ``path`` by the key with ``fingerprint`` (the primary key or the signing subkey).

    ``key_file``: the signer's public key; it is imported into an empty temporary keyring, so that nothing but this
    key can match, and the fingerprint still decides. Without it the caller's own keyring is used.
    """
    fp = normal_fingerprint(fingerprint)
    if fp is None:
        raise VerifyError("the signer of an OpenPGP signature is a key fingerprint (40 hex digits)")
    gpg = shutil.which("gpg") or shutil.which("gpg2")
    if gpg is None:
        raise VerifyError("gpg is not installed: the OpenPGP signature cannot be checked")
    with tempfile.TemporaryDirectory(prefix="pgw-verify-") as tmp:
        home = ["--homedir", tmp] if key_file is not None else []
        if key_file is not None:
            os.chmod(tmp, 0o700)
            imp = _run([gpg, *home, "--batch", "--quiet", "--import", str(key_file)])
            if imp.returncode != 0:
                raise VerifyError(f"the public key file could not be read: {_last_line(imp.stderr)}")
        out = _run([gpg, *home, "--batch", "--status-fd", "1", "--verify", str(signature), str(path)])
    valid = [ln.split() for ln in out.stdout.splitlines() if ln.startswith("[GNUPG:] VALIDSIG ")]
    if out.returncode != 0 or not valid:
        if "NO_PUBKEY" in out.stdout:
            raise VerifyError("the signature is by a key that is not in the keyring: pass the release's public key "
                              "with --key")
        raise VerifyError(f"{signature.name} is not a valid signature of {path.name}")
    signers = {f for fields in valid for f in (fields[2], fields[-1])}  # the signing (sub)key and its primary key
    if fp not in signers:
        raise VerifyError(f"{path.name} is signed, but not by {fp}: the signature is by {valid[0][-1]}")
    return fp


def verify_sigstore(path: Path, bundle: Path, identity: str, issuer: str) -> str:
    """Sigstore bundle for ``path``: the signing certificate was issued to ``identity`` by ``issuer``."""
    if not identity or not issuer:
        raise VerifyError("a Sigstore signature is checked against a certificate identity AND its OIDC issuer "
                          "(--signer and --issuer)")
    cosign = shutil.which("cosign")
    if cosign is not None:
        out = _run([cosign, "verify-blob", "--bundle", str(bundle), "--certificate-identity", identity,
                    "--certificate-oidc-issuer", issuer, str(path)])
    elif importlib.util.find_spec("sigstore") is not None:
        out = _run([sys.executable, "-m", "sigstore", "verify", "identity", "--bundle", str(bundle),
                    "--cert-identity", identity, "--cert-oidc-issuer", issuer, str(path)])
    else:
        raise VerifyError("neither cosign nor the sigstore Python package is installed: the Sigstore signature "
                          "cannot be checked (pip install sigstore)")
    if out.returncode != 0:
        raise VerifyError(f"{bundle.name} does not verify {path.name} for {identity}: "
                          f"{_last_line(out.stderr or out.stdout)}")
    return f"{identity} ({issuer})"


def signature_kind(signature: Path) -> str:
    name = signature.name.lower()
    if name.endswith(SIGSTORE_SUFFIXES):
        return "sigstore"
    if name.endswith(GPG_SUFFIXES):
        return "gpg"
    raise VerifyError(f"{signature.name}: an OpenPGP signature ends with .asc or .sig, a Sigstore bundle with "
                      ".sigstore.json")


def verify_signature(path: Path, signature: Path, signer: str, issuer: str | None = None,
                     key_file: Path | None = None) -> str:
    """Check ``signature`` over ``path`` for ``signer``; returns the verified signer. Raises :class:`VerifyError`."""
    for f in (path, signature):
        if not f.is_file():
            raise VerifyError(f"{f} is not a file")
    if signature_kind(signature) == "gpg":
        return verify_gpg(path, signature, signer, key_file)
    return verify_sigstore(path, signature, signer, issuer or "")


def _pinned(signature: Path) -> list[tuple[str, str | None]]:
    """The pinned identities that fit this kind of signature, as (signer, issuer)."""
    out: list[tuple[str, str | None]] = []
    for entry in RELEASE_SIGNERS:
        fp = normal_fingerprint(entry)
        if signature_kind(signature) == "gpg" and fp is not None:
            out.append((fp, None))
        elif signature_kind(signature) == "sigstore" and fp is None and " " in entry.strip():
            identity, _, iss = entry.strip().rpartition(" ")
            out.append((identity, iss))
    return out


def find_signature(target: Path) -> Path | None:
    for suffix in (".asc", ".sigstore.json"):
        cand = target.with_name(target.name + suffix)
        if cand.is_file():
            return cand
    return None


def verify_release(path: Path, *, sums: Path | None = None, signature: Path | None = None, signer: str | None = None,
                   issuer: str | None = None, key_file: Path | None = None) -> list[str]:
    """Verify one release file; returns the lines to print. Raises :class:`VerifyError` on any doubt.

    With ``sums`` (default: ``SHA256SUMS`` beside the file when it exists) the signature is over the checksum list
    and the file must be listed with its hash. Without it the signature is over the file itself.
    """
    if not path.is_file():
        raise VerifyError(f"{path} is not a file")
    if sums is None and (path.parent / "SHA256SUMS").is_file() and signature is None:
        sums = path.parent / "SHA256SUMS"
    signed = sums if sums is not None else path
    if signature is None:
        signature = find_signature(signed)
        if signature is None:
            raise VerifyError(f"no signature for {signed.name} ({signed.name}.asc or {signed.name}.sigstore.json): "
                              "an unsigned file is not a release")
    signature_kind(signature)
    candidates = [(signer, issuer)] if signer else _pinned(signature)
    if not candidates:
        raise VerifyError("no signer given and this install pins none: pass --signer (the release key's fingerprint, "
                          "or the certificate identity with --issuer)")
    who, last = None, None
    for cand_signer, cand_issuer in candidates:
        try:
            who = verify_signature(signed, signature, cand_signer, cand_issuer, key_file)
            break
        except VerifyError as exc:
            last = exc
    if who is None:
        assert last is not None
        raise last
    digest = sha256_file(path)
    lines = [f"signature: {signature.name} over {signed.name} is valid, signed by {who}"]
    if sums is not None:
        listed = parse_sums(sums.read_text(encoding="utf-8"))
        if path.name not in listed:
            raise VerifyError(f"{path.name} is not listed in {sums.name}: it is not part of this release")
        if listed[path.name] != digest:
            raise VerifyError(f"{path.name} does not match {sums.name}: the file has sha256 {digest}, the release "
                              f"lists {listed[path.name]}")
        lines.append(f"checksum:  {path.name} is listed in {sums.name} with its sha256")
    lines.append(f"verified:  {path.name}  sha256 {digest}")
    return lines


def _command() -> object:
    import click

    @click.command("verify-release")
    @click.argument("file", type=click.Path(path_type=Path, exists=True, dir_okay=False))
    @click.option("--sums", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
                  help="The release's SHA256SUMS (default: SHA256SUMS beside FILE when there is one)")
    @click.option("--signature", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
                  help="Signature over SHA256SUMS, or over FILE without --sums: .asc (OpenPGP) or .sigstore.json "
                  "(default: the one beside the signed file)")
    @click.option("--signer", default=None, help="Who must have signed: the release key's OpenPGP fingerprint, or "
                  "the Sigstore certificate identity (default: the identities this install pins, if any)")
    @click.option("--issuer", default=None, help="OIDC issuer of the Sigstore certificate identity")
    @click.option("--key", "key_file", type=click.Path(path_type=Path, exists=True, dir_okay=False), default=None,
                  help="The signer's OpenPGP public key file (default: your gpg keyring)")
    def verify_release_cmd(file: Path, sums: Path | None, signature: Path | None, signer: str | None,
                           issuer: str | None, key_file: Path | None) -> None:
        """Check a release file (a wheel or a locked requirements file) against the release's signed SHA256SUMS,
        before you install it. Exit code 0 only when the signature is by the named signer and the file's hash is
        the one that was signed."""
        try:
            for line in verify_release(file, sums=sums, signature=signature, signer=signer, issuer=issuer,
                                       key_file=key_file):
                click.echo(line)
        except VerifyError as exc:
            raise click.ClickException(f"NOT VERIFIED: {exc}") from None

    return verify_release_cmd


def __getattr__(name: str) -> object:
    if name == "verify_release_cmd":  # built on first use: this module stays importable without click
        return _command()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
