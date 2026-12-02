"""scripts/check_wheel.py: a wheel is refused when its tag promises more than its extensions keep.

The synthetic wheels carry a real shared object of this machine (a module of the running Python) under the three
extension names, so the ELF reader is exercised on real data. ``PGW_TEST_WHEEL=<path>`` adds the checks of a wheel
that was really built (``make wheel``, ``deploy/aws/customer/build_wheel.sh``): its contents, an install into a
fresh virtual environment, ``pgw --version`` and ``pgw doctor``.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

import pgw

ROOT = Path(__file__).resolve().parents[2]
ARCH = platform.machine()
VERSION = pgw.__version__


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cw = _load("check_wheel")


def _some_shared_object() -> bytes:
    """A real extension module of this interpreter (its own, or an installed package's) that needs versioned glibc
    symbols and no library outside the manylinux allowance."""
    found = [*Path(sysconfig.get_config_var("DESTSHARED") or "/nonexistent").glob("*.so"),
             *Path(sysconfig.get_paths()["platlib"]).glob("*/*.so"), *Path(sysconfig.get_paths()["platlib"]).glob("*.so")]
    for path in sorted((f for f in found if f.stat().st_size < 1 << 20), key=lambda f: f.stat().st_size):
        data = path.read_bytes()
        try:
            elf = cw.read_elf(data)
        except ValueError:
            continue
        if elf.glibc and elf.glibc[1] > 5 and all(lib in cw.ALLOWED_LIBS for lib in elf.needed):
            return data
    pytest.skip("no shared object with glibc requirements on this machine")


def _wheel(tmp: Path, plat: str, so: bytes, *, drop: str = "", extra: dict[str, bytes] | None = None,
           licence: str = "LicenseRef-Proprietary", tag: str | None = None) -> Path:
    info = f"pgw_sdk-{VERSION}.dist-info"
    files: dict[str, bytes] = {
        "pgw/__init__.py": b"", "pgw/py.typed": b"", **dict.fromkeys(cw.ENDPOINT_BOOTSTRAP, b""),
        f"{info}/METADATA": (f"Metadata-Version: 2.4\nName: pgw-sdk\nVersion: {VERSION}\nRequires-Python: >=3.11\n"
                             f"License-Expression: {licence}\n").encode(),
        f"{info}/WHEEL": (f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp311-abi3-{tag or plat}\n").encode(),
        f"{info}/licenses/LICENSE": b"x", f"{info}/licenses/THIRD_PARTY_NOTICES.txt": b"x",
        **{f"{e}.abi3.so": so for e in cw.EXTENSIONS}, **(extra or {}),
    }
    files.pop(drop, None)
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"pgw_sdk-{VERSION}-cp311-abi3-{plat}.whl"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


pytestmark = pytest.mark.skipif(sys.platform != "linux" or ARCH not in cw.MACHINES, reason="Linux ELF wheels only")


def test_a_wheel_that_keeps_its_tag_passes(tmp_path: Path) -> None:
    so = _some_shared_object()
    need = cw.read_elf(so).glibc
    fails, notes = cw.check_wheel(_wheel(tmp_path, f"manylinux_{need[0]}_{need[1]}_{ARCH}", so))
    assert fails == [] and len(notes) == 3 and f"needs glibc up to {need[0]}.{need[1]}" in notes[0]
    assert cw.main([str(_wheel(tmp_path, f"manylinux_{need[0]}_{need[1]}_{ARCH}", so))]) == 0


def test_newer_symbols_than_the_tag_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    so = _some_shared_object()
    need = cw.read_elf(so).glibc
    older = f"manylinux_{need[0]}_{need[1] - 1}_{ARCH}"
    fails, _ = cw.check_wheel(_wheel(tmp_path, older, so))
    assert len(fails) == 3 and all("above the" in f and "its tag promises" in f for f in fails)
    assert cw.main([str(_wheel(tmp_path, older, so))]) == 1
    assert "do not release" in capsys.readouterr().out
    # --max-glibc: the limit of the build recipe, whatever the tag says
    ok = _wheel(tmp_path, f"manylinux_{need[0]}_{need[1]}_{ARCH}", so)
    assert cw.check_wheel(ok, max_glibc=f"{need[0]}.{need[1] - 1}")[0]
    assert not cw.check_wheel(ok, max_glibc=f"{need[0]}.{need[1]}")[0]


def test_a_plain_linux_tag_is_not_a_release(tmp_path: Path) -> None:
    so = _some_shared_object()
    path = _wheel(tmp_path, f"linux_{ARCH}", so)
    fails, _ = cw.check_wheel(path)
    assert len(fails) == 1 and "does not state a glibc floor" in fails[0]
    assert cw.check_wheel(path, allow_linux_tag=True)[0] == []


def test_contents_and_metadata_are_checked(tmp_path: Path) -> None:
    so = _some_shared_object()
    need = cw.read_elf(so).glibc
    plat = f"manylinux_{need[0]}_{need[1]}_{ARCH}"
    cases = {
        "ext": (dict(drop="pgw_ntt.abi3.so"), "pgw_ntt.abi3.so is not in the wheel"),
        # the server bootstrap of a managed endpoint is a data file of the client package
        "bootstrap": (dict(drop="pgw/sdk/endpoint_bootstrap.sh"), "endpoint_bootstrap.sh is not in the wheel"),
        "tests": (dict(extra={"tests/test_x.py": b""}), "not the package"),
        "research": (dict(extra={"pgw/research/notes.md": b""}), "not the package"),
        "pyc": (dict(extra={"pgw/__pycache__/x.cpython-312.pyc": b""}), "not the package"),
        "licence": (dict(licence="MIT"), "License-Expression"),
        "notice": (dict(drop=f"pgw_sdk-{VERSION}.dist-info/licenses/LICENSE"), "licence file LICENSE"),
        "tag": (dict(tag=f"manylinux_2_99_{ARCH}"), "WHEEL says Tag"),
        "elf": (dict(extra={"pgw_fast.abi3.so": b"not an elf"}), "not an ELF file"),
    }
    for name, (kw, want) in cases.items():
        fails, _ = cw.check_wheel(_wheel(tmp_path / name, plat, so, **kw))  # type: ignore[arg-type]
        assert any(want in f for f in fails), (name, fails)
    elf = cw.read_elf(so)
    assert elf.machine == cw.MACHINES[ARCH] and "libc.so.6" in elf.needed and elf.versions["libc.so.6"]
    other = "aarch64" if ARCH == "x86_64" else "x86_64"
    fails, _ = cw.check_wheel(_wheel(tmp_path / "arch", f"manylinux_{need[0]}_{need[1]}_{other}", so))
    assert any("another processor" in f for f in fails)


# ---- a wheel that was really built ------------------------------------------------------------------------------

BUILT = os.environ.get("PGW_TEST_WHEEL", "")
built = pytest.mark.skipif(not BUILT, reason="set PGW_TEST_WHEEL to a built pgw-sdk wheel")


@built
def test_built_wheel_passes_the_check() -> None:
    fails, notes = cw.check_wheel(Path(BUILT), allow_linux_tag=os.environ.get("PGW_TEST_WHEEL_ALLOW_LINUX") == "1")
    assert fails == [], fails
    assert len(notes) == 3
    with zipfile.ZipFile(BUILT) as z:
        meta = z.read(f"pgw_sdk-{VERSION}.dist-info/METADATA").decode()
        names = z.namelist()
    assert "Description-Content-Type: text/markdown" in meta and "# pgw-sdk: the PGW client library" in meta
    assert "STATUS.md" not in meta  # the customer page, not the repository's README
    assert not [n for n in names if n.startswith("pgw/") and n.endswith((".so", ".rs"))]
    assert any(n.startswith("pgw/sdk/draft_heads/") and n.endswith(".pgwhead") for n in names)
    assert set(cw.ENDPOINT_BOOTSTRAP) <= set(names)


@built
def test_built_wheel_installs_into_a_fresh_venv(tmp_path: Path) -> None:
    """``pip install --no-deps`` of the wheel into a new virtual environment that sees this interpreter's installed
    packages (the dependencies are not downloaded again), then the smoke test from outside the source tree."""
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)  # noqa: S603
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PGW_", "PYTHONPATH"))}
    pip = [str(venv / "bin/python"), "-m", "pip", "install", "-q", "--no-deps", "--disable-pip-version-check",
           "--force-reinstall", BUILT]
    subprocess.run(pip, check=True, env=env, cwd=tmp_path)  # noqa: S603
    out = subprocess.run([str(venv / "bin/pgw"), "--version"], capture_output=True, text=True, env=env,  # noqa: S603
                         cwd=tmp_path, check=False)
    assert out.returncode == 0 and out.stdout.startswith(f"pgw {VERSION} "), out.stdout + out.stderr
    smoke = subprocess.run([str(venv / "bin/python"), str(ROOT / "scripts/smoke_installed.py"), "--require-sdk"],  # noqa: S603
                           capture_output=True, text=True, env=env, cwd=tmp_path, check=False)
    assert smoke.returncode == 0 and "SMOKE TEST PASSED" in smoke.stdout, smoke.stdout[-3000:] + smoke.stderr[-2000:]
    doctor = subprocess.run([str(venv / "bin/pgw"), "doctor"], capture_output=True, text=True, env=env,  # noqa: S603
                            cwd=tmp_path, check=False)
    assert doctor.returncode == 0 and "pgw_fast, pgw_ntt, pgw_pks loaded" in doctor.stdout, doctor.stdout[-3000:]
