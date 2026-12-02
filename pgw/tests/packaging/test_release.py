"""scripts/release.py and ``pgw verify-release``: a release is checksummed and signed, or it is not written.

The OpenPGP tests make a throw-away key in a temporary keyring (skipped without ``gpg``). Sigstore signing needs an
OIDC identity and the network: it is not run here.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from click.testing import CliRunner

from pgw.cli import verify_release as vr
from pgw.cli.main import cli
from tests.packaging.test_check_wheel import ARCH, ROOT, VERSION, _load, _some_shared_object, _wheel, cw

release = _load("release")
pytestmark = pytest.mark.skipif(sys.platform != "linux" or ARCH not in cw.MACHINES, reason="Linux ELF wheels only")
LOCK = ("--index-url https://pypi.org/simple\nclick==8.1.7 \\\n    --hash=sha256:" + "ab" * 32 + "\n")


def _dir(tmp: Path) -> tuple[Path, Path]:
    """A wheel directory with one good wheel, and a lock directory for its platform."""
    so = _some_shared_object()
    need = cw.read_elf(so).glibc
    wheel = _wheel(tmp / "wheelhouse", f"manylinux_{need[0]}_{need[1]}_{ARCH}", so)
    locks = tmp / "locks"
    locks.mkdir()
    (locks / f"py312-linux-{ARCH}.txt").write_text(LOCK)
    (locks / "py312-macos-arm64.txt").write_text(LOCK)  # no such wheel in this release: not copied
    return wheel, locks


@pytest.fixture(scope="module")
def gpg_key() -> Iterator[tuple[str, str]]:
    """(fingerprint of a new signing key, fingerprint of a second key), in a keyring of their own."""
    if shutil.which("gpg") is None:
        pytest.skip("gpg is not installed")
    home = tempfile.mkdtemp(prefix="pgwgpg")  # short path: the agent's socket lives here
    old = os.environ.get("GNUPGHOME")
    os.environ["GNUPGHOME"] = home
    try:
        for name in ("PGW test release", "Somebody else"):
            subprocess.run(["gpg", "--batch", "--quiet", "--pinentry-mode", "loopback", "--passphrase", "",  # noqa: S603, S607
                            "--quick-generate-key", f"{name} <test@example.invalid>", "ed25519", "sign", "never"],
                           check=True, capture_output=True)
        out = subprocess.run(["gpg", "--batch", "--with-colons", "--list-secret-keys"], check=True,  # noqa: S607
                             capture_output=True, text=True).stdout
        fprs = [ln.split(":")[9] for ln in out.splitlines() if ln.startswith("fpr:")]
        yield fprs[0], fprs[1]
    finally:
        subprocess.run(["gpgconf", "--kill", "gpg-agent"], check=False, capture_output=True)  # noqa: S607
        if old is None:
            os.environ.pop("GNUPGHOME", None)
        else:
            os.environ["GNUPGHOME"] = old
        shutil.rmtree(home, ignore_errors=True)


def test_without_a_signing_identity_nothing_is_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    wheel, locks = _dir(tmp_path)
    monkeypatch.delenv("PGW_RELEASE_GPG_KEY", raising=False)
    before = sorted(p.name for p in wheel.parent.iterdir())
    assert release.main([str(wheel.parent), "--locks", str(locks)]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("release.py: no signing identity configured: nothing was written") and "\n" not in err
    assert sorted(p.name for p in wheel.parent.iterdir()) == before
    # a key the keyring does not have, and a short key id, are refused the same way
    assert release.main([str(wheel.parent), "--gpg-key", "0" * 40]) == 1
    assert release.main([str(wheel.parent), "--gpg-key", "DEADBEEF"]) == 1
    assert sorted(p.name for p in wheel.parent.iterdir()) == before


def test_gpg_release_round_trip(tmp_path: Path, gpg_key: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    fpr, other = gpg_key
    wheel, locks = _dir(tmp_path)
    out = wheel.parent
    assert release.main([str(out), "--gpg-key", fpr, "--locks", str(locks)]) == 0, capsys.readouterr().err
    lock = f"pgw-sdk-{VERSION}-py312-linux-{ARCH}.txt"
    assert sorted(p.name for p in out.iterdir()) == sorted([
        wheel.name, wheel.name + ".asc", lock, "SHA256SUMS", "SHA256SUMS.asc", "pgw-release-key.asc"])
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    sums = vr.parse_sums((out / "SHA256SUMS").read_text())
    assert sums[wheel.name] == digest and set(sums) == {wheel.name, lock}
    text = (out / lock).read_text()
    assert text.startswith(LOCK) and f"pgw-sdk=={VERSION} \\\n    --hash=sha256:{digest}\n" in text
    assert "BEGIN PGP PUBLIC KEY BLOCK" in (out / "pgw-release-key.asc").read_text()
    assert "PRIVATE" not in "".join(p.read_text(errors="replace") for p in out.iterdir() if p.suffix != ".whl")

    # the release directory as a whole, against the fingerprint
    assert release.main([str(out), "--verify-only", "--signer", fpr]) == 0
    assert "release verified: 2 file(s)" in capsys.readouterr().out
    assert release.main([str(out), "--verify-only", "--signer", other]) == 1  # a valid key, not the release's
    assert release.main([str(out), "--verify-only"]) == 1  # no identity named

    # the customer's command: defaults find SHA256SUMS and its signature beside the file
    run = CliRunner()
    key = ["--key", str(out / "pgw-release-key.asc")]
    r = run.invoke(cli, ["verify-release", str(wheel), "--signer", fpr, *key])
    assert r.exit_code == 0 and f"verified:  {wheel.name}  sha256 {digest}" in r.output, r.output
    spaced = " ".join(fpr[i:i + 4] for i in range(0, 40, 4)).lower()  # as gpg --fingerprint prints it
    assert run.invoke(cli, ["verify-release", str(out / lock), "--signer", spaced, *key]).exit_code == 0
    # the wheel's own signature, without the list (what the customer bootstrap checks)
    r = run.invoke(cli, ["verify-release", str(wheel), "--signature", str(out / (wheel.name + ".asc")),
                         "--signer", fpr, *key])
    assert r.exit_code == 0 and "checksum:" not in r.output
    # no signer and none pinned in the package; another key; a key that is not the signer's
    r = run.invoke(cli, ["verify-release", str(wheel), *key])
    assert r.exit_code != 0 and "NOT VERIFIED: no signer given" in r.output
    r = run.invoke(cli, ["verify-release", str(wheel), "--signer", other, *key])
    assert r.exit_code != 0 and "NOT VERIFIED" in r.output and "verified:" not in r.output
    monkey_pinned = (other, fpr)
    old, vr.RELEASE_SIGNERS = vr.RELEASE_SIGNERS, monkey_pinned  # an install that pins its release identities
    try:
        assert run.invoke(cli, ["verify-release", str(wheel), *key]).exit_code == 0
    finally:
        vr.RELEASE_SIGNERS = old

    # a changed wheel: the signed list no longer matches; a changed list: the signature no longer matches
    good = wheel.read_bytes()
    wheel.write_bytes(good + b"x")
    r = run.invoke(cli, ["verify-release", str(wheel), "--signer", fpr, *key])
    assert r.exit_code != 0 and "does not match SHA256SUMS" in r.output
    assert release.main([str(out), "--verify-only", "--signer", fpr]) == 1
    wheel.write_bytes(good)
    listed = (out / "SHA256SUMS").read_text()
    (out / "SHA256SUMS").write_text(listed.replace(digest, hashlib.sha256(good + b"x").hexdigest()))
    r = run.invoke(cli, ["verify-release", str(wheel), "--signer", fpr, *key])
    assert r.exit_code != 0 and "not a valid signature" in r.output
    (out / "SHA256SUMS").write_text(listed)
    # a file that is not part of the release
    stray = out / "pgw_sdk-9.9.9-cp311-abi3-manylinux_2_28_x86_64.whl"
    stray.write_bytes(b"x")
    r = run.invoke(cli, ["verify-release", str(stray), "--signer", fpr, *key])
    assert r.exit_code != 0 and "is not listed in SHA256SUMS" in r.output
    assert release.main([str(out), "--verify-only", "--signer", fpr]) == 1


def test_what_is_not_released(tmp_path: Path, gpg_key: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    fpr, _ = gpg_key
    wheel, locks = _dir(tmp_path)
    out = wheel.parent
    args = [str(out), "--gpg-key", fpr, "--locks", str(locks)]
    (out / f"pgw_sdk-{VERSION}.tar.gz").write_bytes(b"x")  # the source is not released
    assert release.main(args) == 1 and "source distribution is not part of a release" in capsys.readouterr().err
    (out / f"pgw_sdk-{VERSION}.tar.gz").unlink()
    plain = out / f"pgw_sdk-{VERSION}-cp311-abi3-linux_{ARCH}.whl"  # a wheel without a manylinux tag
    shutil.copy(_wheel(tmp_path / "plain", f"linux_{ARCH}", _some_shared_object()), plain)
    assert release.main(args) == 1 and "does not state a glibc floor" in capsys.readouterr().err
    plain.unlink()
    assert sorted(p.name for p in out.iterdir()) == [wheel.name]  # nothing was written by the refused runs
    full = _wheel(tmp_path / "full", wheel.name.split("-")[-1].removesuffix(".whl"), _some_shared_object(),
                  extra={"pgw/service/app.py": b""})  # a build of the full tree under the client's name
    shutil.copy(full, wheel)
    assert release.main(args) == 1 and "provider's code" in capsys.readouterr().err
    shutil.copy(_wheel(tmp_path / "good", wheel.name.split("-")[-1].removesuffix(".whl"), _some_shared_object()), wheel)
    (out / f"pgw_provider-{VERSION}-py3-none-any.whl").write_bytes(b"x")  # the provider wheel is never released
    assert release.main(args) == 1 and "only the client wheel" in capsys.readouterr().err
    (out / f"pgw_provider-{VERSION}-py3-none-any.whl").unlink()
    assert sorted(p.name for p in out.iterdir()) == [wheel.name]
    (locks / f"py311-linux-{ARCH}.txt").write_text("click>=8\n")  # not hash-locked
    assert release.main(args) == 1 and "not a hash-locked dependency list" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == [wheel.name]


def test_sums_file_format() -> None:
    h = "a" * 64
    assert vr.parse_sums(f"{h}  a.whl\n{h} *b.txt\n\n") == {"a.whl": h, "b.txt": h}
    for bad in ("", f"{h}  ../a.whl\n", f"{h}  a.whl\n{h}  a.whl\n", "abc  a.whl\n", f"{h} a b/c\n"):
        with pytest.raises(vr.VerifyError):
            vr.parse_sums(bad)
    assert vr.normal_fingerprint("ab12 " * 10) == "AB12" * 10 and vr.normal_fingerprint("AB12CD34") is None
    with pytest.raises(vr.VerifyError, match=r"ends with \.asc"):
        vr.signature_kind(Path("SHA256SUMS.txt"))
    assert vr.signature_kind(Path("SHA256SUMS.sigstore.json")) == "sigstore"
    assert (ROOT / "scripts/release.py").read_text().count("NO_IDENTITY") == 2
