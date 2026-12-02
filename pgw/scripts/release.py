#!/usr/bin/env python3
"""Turn a directory of built pgw-sdk wheels into a release: checked, checksummed, signed. Never unsigned.

    python scripts/release.py wheelhouse/ --gpg-key <FINGERPRINT>            # OpenPGP, your key
    PGW_RELEASE_GPG_KEY=<FINGERPRINT> python scripts/release.py wheelhouse/
    python scripts/release.py wheelhouse/ --sigstore                         # Sigstore keyless (CI, or a browser)
    python scripts/release.py wheelhouse/ --verify-only --signer <FINGERPRINT>

What it does, in this order, and it stops at the first thing that does not hold:

1. finds the wheels (``pgw_sdk-<version>-*.whl``, one version). A source distribution in the directory is an
   error: the source of this proprietary package is not released;
2. checks every wheel with ``scripts/check_wheel.py`` (manylinux tag kept by the extensions, licence, contents,
   and that it is the CLIENT distribution: a wheel with a module of the provider inside is refused, as is a
   ``pgw_provider`` wheel in the directory);
3. finds the signing identity BEFORE it writes anything. Without one it stops with one line and writes nothing;
4. copies the hash-locked requirements of each supported Python (``requirements/client/*.txt``) into the release as
   ``pgw-sdk-<version>-<python>-<platform>.txt`` with one more line: this release's wheel and its hash. One
   command then installs exactly this release: ``pip install --require-hashes --find-links . -r <that file>``;
5. writes ``SHA256SUMS`` over the wheels and those files;
6. signs ``SHA256SUMS`` and every wheel: ``.asc`` (OpenPGP, detached, ASCII) and/or ``.sigstore.json`` (Sigstore
   bundle), and with OpenPGP exports the public key as ``pgw-release-key.asc``;
7. verifies every signature it made with the customer's code (``pgw verify-release``). Only then are the files
   moved into the directory; on any failure the directory is left as it was.

Signing identities:

``--gpg-key FPR`` / ``PGW_RELEASE_GPG_KEY``
    fingerprint of an OpenPGP key whose secret part ``gpg`` can use (a hardware token is the usual place).
``--sigstore``
    Sigstore keyless: the identity is the OIDC identity of whoever runs this. In GitHub Actions (a job with
    ``id-token: write``) that is the workflow; on a workstation a browser window asks you to log in. Uses
    ``cosign`` when installed, else the ``sigstore`` Python package.
``--cosign-key REF``
    a cosign key reference (a KMS URI such as ``awskms:///alias/pgw-release``, or a key file).

Standard library only, plus the ``gpg`` / ``cosign`` programs. It never uploads anything.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
LOCKS = ROOT / "requirements" / "client"
NO_IDENTITY = ("release.py: no signing identity configured: nothing was written. Set PGW_RELEASE_GPG_KEY (or "
               "--gpg-key) to the release key's fingerprint, or pass --sigstore / --cosign-key (RELEASING.md, step 3)")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


check_wheel = _load("pgw_check_wheel", ROOT / "scripts" / "check_wheel.py")
verify = _load("pgw_verify_release", ROOT / "src" / "pgw" / "cli" / "verify_release.py")


class ReleaseError(Exception):
    pass


def _run(args: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, **kw)  # type: ignore[call-overload,no-any-return]  # noqa: S603


def find_wheels(directory: Path) -> tuple[str, list[Path]]:
    sdists = sorted(p.name for p in directory.glob("*.tar.gz"))
    if sdists:
        raise ReleaseError(f"{sdists[0]}: a source distribution is not part of a release (the source of pgw-sdk is "
                           "proprietary): remove it from the directory")
    other = sorted(p.name for p in directory.glob("*.whl") if not p.name.startswith("pgw_sdk-"))
    if other:
        raise ReleaseError(f"{other[0]}: only the client wheel (pgw_sdk-*) is released; the provider wheel and "
                           "anything else stays out of the directory")
    wheels = sorted(directory.glob("pgw_sdk-*.whl"))
    if not wheels:
        raise ReleaseError(f"no pgw_sdk-*.whl in {directory}")
    versions = {w.name.split("-")[1] for w in wheels}
    if len(versions) != 1:
        raise ReleaseError(f"wheels of several versions in {directory}: {sorted(versions)}")
    return versions.pop(), wheels


def wheel_platform(wheel: Path) -> str:
    """``linux-x86_64`` / ``linux-aarch64`` / ``macos-arm64``: the platform names of requirements/client/."""
    plat = wheel.name.rsplit("-", 1)[1].removesuffix(".whl")
    arch = "aarch64" if "aarch64" in plat else "arm64" if "arm64" in plat else "x86_64"
    return ("macos-" if plat.startswith("macosx") else "linux-") + arch


def locked_requirements(version: str, wheels: list[Path], locks: Path) -> dict[str, str]:
    """Release file name -> text: each lock of ``locks`` plus this release's wheel(s) for its platform, by hash."""
    out: dict[str, str] = {}
    for lock in sorted(locks.glob("py3*-*.txt")) if locks.is_dir() else []:
        python, _, platform = lock.stem.partition("-")
        mine = [w for w in wheels if wheel_platform(w) == platform]
        if not mine:
            continue
        text = lock.read_text(encoding="utf-8")
        if not re.search(r"--hash=sha256:[0-9a-f]{64}", text) or re.search(r"^pgw-sdk\b", text, re.M):
            raise ReleaseError(f"{lock}: not a hash-locked dependency list (scripts/lock-client.sh writes it)")
        hashes = " \\\n".join(f"    --hash=sha256:{verify.sha256_file(w)}" for w in mine)
        out[f"pgw-sdk-{version}-{python}-{platform}.txt"] = (
            text.rstrip("\n") + f"\n# this release (scripts/release.py): {', '.join(w.name for w in mine)}\n"
            f"pgw-sdk=={version} \\\n{hashes}\n")
    return out


class Signer:
    """One way of signing; ``suffix`` is what it appends to the signed file's name."""

    suffix = ""
    label = ""

    def sign(self, path: Path) -> Path:
        raise NotImplementedError

    def check(self, path: Path) -> None:
        raise NotImplementedError

    def extra_files(self, directory: Path) -> list[Path]:
        return []


class GpgSigner(Signer):
    suffix = ".asc"

    def __init__(self, fingerprint: str) -> None:
        fp = verify.normal_fingerprint(fingerprint)
        if fp is None:
            raise ReleaseError("the OpenPGP release key is named by its full fingerprint (40 hex digits), not by a "
                               "short key id or an e-mail address")
        self.gpg = shutil.which("gpg") or shutil.which("gpg2")
        if self.gpg is None:
            raise ReleaseError("gpg is not installed")
        if _run([self.gpg, "--batch", "--list-secret-keys", fp]).returncode != 0:
            raise ReleaseError(f"gpg has no secret key {fp}: nothing was written")
        self.fingerprint, self.label = fp, f"OpenPGP key {fp}"
        self._key: Path | None = None

    def sign(self, path: Path) -> Path:
        out = path.with_name(path.name + self.suffix)
        r = _run([self.gpg or "gpg", "--batch", "--yes", "--local-user", self.fingerprint, "--armor",
                  "--detach-sign", "--output", str(out), str(path)])
        if r.returncode != 0 or not out.is_file():
            raise ReleaseError(f"gpg could not sign {path.name}: {(r.stderr.strip().splitlines() or ['?'])[-1]}")
        return out

    def extra_files(self, directory: Path) -> list[Path]:
        self._key = directory / "pgw-release-key.asc"
        r = _run([self.gpg or "gpg", "--batch", "--yes", "--armor", "--output", str(self._key), "--export",
                  self.fingerprint])
        if r.returncode != 0 or not self._key.is_file() or not self._key.stat().st_size:
            raise ReleaseError("gpg could not export the public release key")
        return [self._key]

    def check(self, path: Path) -> None:
        verify.verify_gpg(path, path.with_name(path.name + self.suffix), self.fingerprint, self._key)


class SigstoreSigner(Signer):
    suffix = ".sigstore.json"

    def __init__(self, key: str | None = None) -> None:
        self.cosign, self.key = shutil.which("cosign"), key
        if self.cosign is None and (key or importlib.util.find_spec("sigstore") is None):
            raise ReleaseError("Sigstore signing needs the cosign program or `pip install sigstore`: nothing was "
                               "written")
        self.label = f"cosign key {key}" if key else "Sigstore keyless (the OIDC identity of this run)"

    def sign(self, path: Path) -> Path:
        out = path.with_name(path.name + self.suffix)
        if self.cosign is not None:
            args = [self.cosign, "sign-blob", "--yes", "--bundle", str(out), *(["--key", self.key] if self.key else []),
                    str(path)]
        else:
            args = [sys.executable, "-m", "sigstore", "sign", "--bundle", str(out), str(path)]
        r = subprocess.run(args, check=False, stdout=subprocess.DEVNULL)  # noqa: S603  (stderr: the login prompt)
        if r.returncode != 0 or not out.is_file():
            raise ReleaseError(f"Sigstore could not sign {path.name}")
        return out

    def check(self, path: Path) -> None:
        # The identity of a keyless signature is known to the caller, not to this script: it is checked with
        # --verify-only --signer ... --issuer ... (the CI workflow does). Here: the bundle exists and is not empty.
        if not path.with_name(path.name + self.suffix).stat().st_size:
            raise ReleaseError(f"empty Sigstore bundle for {path.name}")


def signers_from(args: argparse.Namespace) -> list[Signer]:
    out: list[Signer] = []
    gpg_key = args.gpg_key or os.environ.get("PGW_RELEASE_GPG_KEY", "").strip()
    if gpg_key:
        out.append(GpgSigner(gpg_key))
    if args.sigstore or args.cosign_key:
        out.append(SigstoreSigner(args.cosign_key))
    if not out:
        raise ReleaseError(NO_IDENTITY)
    return out


def build_release(directory: Path, signers: list[Signer], locks: Path, allow_linux_tag: bool = False) -> list[str]:
    """Write the release files into ``directory``; returns their names. All or nothing."""
    version, wheels = find_wheels(directory)
    for wheel in wheels:
        fails, _ = check_wheel.check_wheel(wheel, allow_linux_tag)
        if fails:
            raise ReleaseError(f"{wheel.name}: {fails[0]}" + (f" (and {len(fails) - 1} more)" if fails[1:] else ""))
    with tempfile.TemporaryDirectory(prefix="pgw-release-", dir=directory) as tmp_name:
        tmp = Path(tmp_name)
        made: list[Path] = []
        for name, text in locked_requirements(version, wheels, locks).items():
            (tmp / name).write_text(text, encoding="utf-8")
            made.append(tmp / name)
        listed = sorted([*wheels, *made], key=lambda p: p.name)
        sums = tmp / "SHA256SUMS"
        sums.write_text("".join(f"{verify.sha256_file(p)}  {p.name}\n" for p in listed), encoding="utf-8")
        made.append(sums)
        for signer in signers:
            made += signer.extra_files(tmp)
            made.append(signer.sign(sums))
            signer.check(sums)
            for wheel in wheels:  # the wheel's own signature: what deploy/aws/customer/bootstrap.sh checks
                link = tmp / wheel.name
                if not link.exists():
                    link.symlink_to(wheel.resolve())
                made.append(signer.sign(link))
                signer.check(link)
        for wheel in wheels:
            (tmp / wheel.name).unlink(missing_ok=True)
        names = sorted(p.name for p in made)
        for p in made:  # only now, with everything signed and checked, does the directory change
            os.replace(p, directory / p.name)
    return names


def verify_directory(directory: Path, signer: str, issuer: str | None, key: Path | None) -> list[str]:
    """Every file ``SHA256SUMS`` lists is there with its hash, nothing else looks like a release file, and the
    signature over ``SHA256SUMS`` (and each wheel's own) is by ``signer``."""
    sums = directory / "SHA256SUMS"
    if not sums.is_file():
        raise ReleaseError(f"no SHA256SUMS in {directory}")
    listed = verify.parse_sums(sums.read_text(encoding="utf-8"))
    suffix = ".sigstore.json" if issuer else ".asc"
    lines = []
    extra = sorted(p.name for p in directory.glob("pgw*") if p.suffix in (".whl", ".txt") and p.name not in listed)
    if extra:
        raise ReleaseError(f"{extra[0]} is in the directory but not in SHA256SUMS")
    for name in sorted(listed):
        lines += verify.verify_release(directory / name, sums=sums, signature=sums.with_name(sums.name + suffix),
                                       signer=signer, issuer=issuer, key_file=key)[-1:]
        own = directory / (name + suffix)
        if name.endswith(".whl"):
            verify.verify_signature(directory / name, own, signer, issuer, key)
    return [*lines, f"release verified: {len(listed)} file(s), signed by {signer}"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", type=Path, help="the built wheels; the release files are written beside them")
    ap.add_argument("--gpg-key", default=None, metavar="FINGERPRINT")
    ap.add_argument("--sigstore", action="store_true", help="Sigstore keyless signing (cosign or the sigstore package)")
    ap.add_argument("--cosign-key", default=None, metavar="REF", help="cosign key reference (KMS URI or key file)")
    ap.add_argument("--locks", type=Path, default=LOCKS, help="hash-locked dependency lists (requirements/client)")
    ap.add_argument("--allow-linux-tag", action="store_true", help=argparse.SUPPRESS)  # tests only: never a release
    ap.add_argument("--verify-only", action="store_true", help="check an existing release directory; write nothing")
    ap.add_argument("--signer", default=None, help="with --verify-only: fingerprint or certificate identity")
    ap.add_argument("--issuer", default=None, help="with --verify-only: OIDC issuer of a Sigstore identity")
    ap.add_argument("--key", type=Path, default=None, help="with --verify-only: the OpenPGP public key file "
                    "(default: pgw-release-key.asc in the directory; the fingerprint decides)")
    args = ap.parse_args(argv)
    try:
        if not args.directory.is_dir():
            raise ReleaseError(f"{args.directory} is not a directory")
        if args.verify_only:
            if not args.signer:
                raise ReleaseError("--verify-only needs --signer: a release is verified against a named identity")
            key = args.key or (args.directory / "pgw-release-key.asc" if not args.issuer else None)
            for line in verify_directory(args.directory, args.signer, args.issuer, key):
                print(line)
            return 0
        signers = signers_from(args)  # before anything is written
        names = build_release(args.directory, signers, args.locks, args.allow_linux_tag)
    except (ReleaseError, verify.VerifyError) as exc:
        print(str(exc) if str(exc).startswith("release.py:") else f"release.py: {exc}", file=sys.stderr)
        return 1
    print(f"release files in {args.directory} (signed with {'; '.join(s.label for s in signers)}):")
    for name in names:
        print(f"  {name}")
    print("next: RELEASING.md, step 5 (upload). Customers verify with `pgw verify-release` or docs/sdk/installing.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
