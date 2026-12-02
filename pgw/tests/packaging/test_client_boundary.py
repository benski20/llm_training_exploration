"""The client distribution (pgw-sdk) carries none of the provider's code, and needs none of it.

``provider-modules.txt`` is the one list: setup.py builds the client wheel without those modules
(``PGW_DIST=client``), scripts/build_provider_wheel.py builds ``pgw-provider`` from exactly them, and
scripts/check_wheel.py refuses a ``pgw-sdk`` wheel that contains one. The tests here read the source tree; with
``PGW_TEST_WHEEL`` (a built client wheel, and optionally ``PGW_TEST_FULL_WHEEL``, a build of the full tree) they
also open the real wheels and install the client wheel on its own.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

import pgw
from pgw.cli._common import PROVIDER_PACKAGE
from tests.packaging.test_check_wheel import ARCH, ROOT, _load, _some_shared_object, _wheel, cw

cb = _load("client_boundary")
bp = _load("build_provider_wheel")
BUILT = os.environ.get("PGW_TEST_WHEEL", "")
FULL = os.environ.get("PGW_TEST_FULL_WHEEL", "")
built = pytest.mark.skipif(not BUILT, reason="set PGW_TEST_WHEEL to a built pgw-sdk (client) wheel")


def test_the_three_tools_read_one_list() -> None:
    pats = cb.provider_patterns()
    assert pats == cw.provider_patterns() == bp.patterns()
    assert {"pgw.service", "pgw.platform", "pgw.placement"} <= set(pats)
    setup = (ROOT / "setup.py").read_text()
    assert "provider-modules.txt" in setup and 'os.environ.get("PGW_DIST", "full")' in setup
    assert "provider-modules.txt" in (ROOT / "MANIFEST.in").read_text()
    # a build without setup.py (the provider images copy pyproject.toml and src only) is still the full tree
    import tomllib

    tool = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]
    assert tool["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert tool["cibuildwheel"]["environment"]["PGW_DIST"] == "client"
    for recipe in ("deploy/aws/customer/build_wheel.sh", "scripts/release_check.sh", "Makefile"):
        assert "PGW_DIST=client" in (ROOT / recipe).read_text(), recipe
    mods = cb.all_modules()
    for pat in pats:  # no pattern is a leftover of a module that was renamed or removed
        assert any(cb.is_provider(m, (pat,)) for m in mods), pat


def test_no_client_module_imports_provider_code() -> None:
    """Every import statement of every module the client wheel ships (inside functions too)."""
    g = cb.graph()
    cross = cb.crossings(g)
    bad = [f"{src}:{line} imports {dst}" for src, dst, _top, line in cross if (src, dst) not in cb.ALLOWED]
    assert not bad, "a client module imports provider code (move the shared piece, or see scripts/client_boundary.py): " \
        + "; ".join(bad)
    assert not [c for c in cross if c[2]], "an allowed crossing must be inside a function, never at import time"
    assert {(c[0], c[1]) for c in cross} == set(cb.ALLOWED), "ALLOWED lists a crossing that no longer exists"
    assert all(len(why) > 20 for why in cb.ALLOWED.values())


def test_client_entry_points_reach_no_provider_module_and_nothing_is_dead() -> None:
    g = cb.graph()
    lazy = cb.reach(g, cb.ENTRY_POINTS, True)
    assert all(e in g for e in cb.ENTRY_POINTS)
    assert not [m for m in lazy if cb.is_provider(m)]
    # the wheel ships only what an entry point can import: an unreached module is an experiment or provider code
    client = [m for m in g if not cb.is_provider(m)]
    dead = sorted(m for m in client if m not in lazy)
    assert not dead, f"shipped but unreachable (add to provider-modules.txt, or to ENTRY_POINTS if it is one): {dead}"
    # what the customer runs is there
    for m in ("pgw.sdk.client", "pgw.sdk.engine", "pgw.sdk.serve", "pgw.sdk._factory_child", "pgw.cli.doctor",
              "pgw.cli.verify_release", "pgw.wire.fused2_items", "pgw.enroll.ca", "pgw.gateway.runtime",
              "pgw.maskstore.store", "pgw.hemask.pks_backend", "pgw.chat.cli", "pgw.maskbox.cli"):
        assert m in lazy and not cb.is_provider(m), m


def test_cli_commands_of_the_provider_are_marked() -> None:
    """A lazily loaded command lives in a provider module exactly when the table says "provider package"."""
    from pgw.cli.main import _LAZY, cli

    for name, (module, _attr, extra) in _LAZY.items():
        assert cb.is_provider(module) == (extra == PROVIDER_PACKAGE), name
    assert _LAZY["service"][0] == "pgw.service.cli"
    assert "service" not in cli.commands  # no provider command is defined in the client's module


def test_shared_pieces_are_the_same_objects_on_both_sides() -> None:
    """What moved out of the service so that the client has it is re-exported there, not copied."""
    from pgw.enroll import ca, service
    from pgw.hemask import wire
    from pgw.service import fused2_lane, pks_provider
    from pgw.wire import fused2_items

    for name in fused2_items.__all__:
        assert getattr(fused2_lane, name) is getattr(fused2_items, name), name
    assert pks_provider.pack_ksk is wire.pack_ksk
    for name in ca.__all__:
        assert getattr(service, name) is getattr(ca, name), name


def test_provider_wheel_is_exactly_the_provider_modules(tmp_path: Path) -> None:
    path = bp.build(tmp_path)
    assert path.name == f"pgw_provider-{pgw.__version__}-py3-none-any.whl"
    assert bp.build(tmp_path / "again").read_bytes() == path.read_bytes()  # the same tree gives the same bytes
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta = Parser().parsestr(z.read(f"pgw_provider-{pgw.__version__}.dist-info/METADATA").decode())
    files = [n for n in names if "dist-info" not in n]
    assert sorted(files) == sorted(cw.provider_files(files, cw.provider_patterns()))  # nothing but provider files
    assert "pgw/__init__.py" not in files and "pgw/py.typed" not in files  # those belong to the client wheel
    for must in ("pgw/service/__init__.py", "pgw/service/cli.py", "pgw/platform/app.py", "pgw/placement/server.py",
                 "pgw/enroll/service.py", "pgw/platform/aws/pgw-customer.yaml"):
        assert must in files, must
    mods = cb.all_modules()
    want = {str(p.relative_to(cb.SRC)) for m, p in mods.items() if cb.is_provider(m)}
    assert want <= set(files)
    assert f"pgw-sdk=={pgw.__version__}" in (meta.get_all("Requires-Dist") or [])
    assert meta["Name"] == "pgw-provider" and "Private :: Do Not Upload" in (meta.get_all("Classifier") or [])


@pytest.mark.skipif(sys.platform != "linux" or ARCH not in cw.MACHINES, reason="Linux ELF wheels only")
def test_a_wheel_of_the_full_tree_is_not_a_release(tmp_path: Path) -> None:
    so = _some_shared_object()
    need = cw.read_elf(so).glibc
    plat = f"manylinux_{need[0]}_{need[1]}_{ARCH}"
    for extra in ({"pgw/service/__init__.py": b""}, {"pgw/platform/static/app.css": b""},
                  {"pgw/enroll/service.py": b""}, {"pgw/cli/accounts_cli.py": b""}):
        fails, _ = cw.check_wheel(_wheel(tmp_path / next(iter(extra)).replace("/", "_"), plat, so, extra=extra))
        assert len(fails) == 1 and "provider's code" in fails[0] and "PGW_DIST=client" in fails[0], fails
    ok = {"pgw/enroll/client.py": b"", "pgw/cli/main.py": b"", "pgw/service_notes.py": b""}
    assert cw.check_wheel(_wheel(tmp_path / "ok", plat, so, extra=ok))[0] == []


# ---- real wheels ------------------------------------------------------------------------------------------------

def _members(path: str) -> set[str]:
    with zipfile.ZipFile(path) as z:
        return {n for n in z.namelist() if ".dist-info/" not in n and not n.endswith("/")}


@built
def test_built_client_wheel_has_no_provider_file_and_every_client_module() -> None:
    names = _members(BUILT)
    assert cw.provider_files(sorted(names), cw.provider_patterns()) == []
    assert not [n for n in names if n.startswith(("pgw/service/", "pgw/platform/", "pgw/placement/", "pgw/design/"))]
    mods = cb.all_modules()
    want = {str(p.relative_to(cb.SRC)) for m, p in mods.items() if not cb.is_provider(m)}
    assert want <= names, sorted(want - names)[:10]
    assert {"pgw_fast.abi3.so", "pgw_ntt.abi3.so", "pgw_pks.abi3.so"} <= names


@built
@pytest.mark.skipif(not FULL, reason="set PGW_TEST_FULL_WHEEL to a wheel of the full tree (PGW_DIST unset)")
def test_client_wheel_plus_provider_wheel_is_the_full_tree(tmp_path: Path) -> None:
    client, provider, full = _members(BUILT), _members(str(bp.build(tmp_path))), _members(FULL)
    assert not client & provider, sorted(client & provider)[:10]  # no file is in both
    assert client | provider == full, (sorted(full - client - provider)[:10], sorted((client | provider) - full)[:10])


@built
def test_client_wheel_alone_says_what_needs_the_provider_package(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)  # noqa: S603
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PGW_", "PYTHONPATH"))}
    subprocess.run([str(venv / "bin/python"), "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall",  # noqa: S603
                    "--disable-pip-version-check", BUILT], check=True, env=env, cwd=tmp_path)

    def pgw_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([str(venv / "bin/pgw"), *args], capture_output=True, text=True, env=env,  # noqa: S603
                              cwd=tmp_path, check=False)

    probe = subprocess.run([str(venv / "bin/python"), "-c", (  # noqa: S603
        "import importlib.util as u, pgw, pathlib; print(pathlib.Path(pgw.__file__).parent); "
        "print([m for m in ('pgw.service', 'pgw.platform', 'pgw.placement', 'pgw.enroll.service') "
        "if u.find_spec(m) is not None])")], capture_output=True, text=True, env=env, cwd=tmp_path, check=True)
    where, present = probe.stdout.strip().splitlines()
    assert where.startswith(str(venv)) and present == "[]"
    listing = pgw_cli("--help")
    assert listing.returncode == 0 and "provider package only: not part of pgw-sdk" in listing.stdout
    for args in (("service", "serve"), ("service", "token", "create", "--tenant", "t"), ("bench", "service")):
        r = pgw_cli(*args)
        assert r.returncode != 0 and "provider package (pgw-provider" in r.stderr, (args, r.stderr)
        assert "Traceback" not in r.stderr
    r = pgw_cli("doctor", "--role", "service")
    assert r.returncode != 0 and "provider package" in r.stdout + r.stderr
    r = pgw_cli("config", "show", "service")
    assert r.returncode != 0 and "provider package" in r.stderr
    doctor = pgw_cli("doctor")
    assert doctor.returncode == 0 and "FAIL" not in doctor.stdout, doctor.stdout
    assert "service:" not in doctor.stdout  # not an extra of the client package: nothing to install
    for args in (("setup", "--help"), ("sdk", "serve", "--help"), ("status", "--help"), ("verify-release", "--help"),
                 ("chat", "--help"), ("maskbox", "--help"), ("factory", "--help"), ("gateway", "--help")):
        assert pgw_cli(*args).returncode == 0, args
