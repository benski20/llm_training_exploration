#!/usr/bin/env python3
"""Build ``pgw-provider``: the provider's modules as a wheel that goes on top of the client wheel (``pgw-sdk``).

    python scripts/build_provider_wheel.py [OUT_DIR]        # default: dist/

One source tree, two distributions:

``pgw-sdk`` (``PGW_DIST=client``, setup.py)
    the client: everything in ``src/pgw`` except the modules of ``provider-modules.txt``, plus the native extensions.
    This is what customers install.
``pgw-provider`` (this script)
    exactly the modules of ``provider-modules.txt`` and their data files (the compute service, the developer
    platform, placement, the service's side of shared packages, experiments), pure Python, ``py3-none-any``. It
    installs into the same ``pgw`` package and requires ``pgw-sdk`` of the same version, so client wheel + provider
    wheel = the full tree (``tests/packaging/test_client_boundary.py`` checks the two file sets: no file in both,
    none missing). It is for the provider's own machines and is never given to a customer; the provider's images
    and jobs may keep installing the full tree from a checkout instead (``pip install .``, ``PGW_DIST`` unset).

The wheel is written directly (a wheel is a zip file with three metadata files): standard library only, and the
same bytes for the same tree (sorted members, fixed timestamps).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import re
import sys
import tomllib
import zipfile
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "pgw_provider"
#: Data files that travel with the provider's packages (the client's are listed in pyproject.toml).
SKIP = re.compile(r"(^|/)__pycache__/|\.py[co]$")


def patterns(root: Path = ROOT) -> tuple[str, ...]:
    lines = (root / "provider-modules.txt").read_text(encoding="utf-8").splitlines()
    return tuple(ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))


def version(root: Path = ROOT) -> str:
    m = re.search(r'^__version__ = "([^"]+)"$', (root / "src/pgw/__init__.py").read_text(encoding="utf-8"), re.M)
    if m is None:
        raise SystemExit("src/pgw/__init__.py has no __version__")
    return m[1]


def provider_files(root: Path = ROOT) -> list[Path]:
    """Every file under ``src/pgw`` that belongs to a provider module, relative to ``src``."""
    pats = patterns(root)
    src = root / "src"

    def match(module: str) -> bool:
        return any(fnmatch(module, p) or fnmatch(module, p + ".*") for p in pats)

    out = []
    for path in sorted((src / "pgw").rglob("*")):
        rel = path.relative_to(src)
        if not path.is_file() or SKIP.search(rel.as_posix()):
            continue
        folder = ".".join(rel.parts[:-1])
        module = folder if rel.name == "__init__.py" else f"{folder}.{rel.stem}" if rel.suffix == ".py" else folder
        if match(module) or match(folder):
            out.append(rel)
    return out


def metadata(root: Path = ROOT) -> str:
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    ver = version(root)
    requires = [f"pgw-sdk=={ver}", *extras["service"], *extras["pack"]]
    lines = ["Metadata-Version: 2.4", "Name: pgw-provider", f"Version: {ver}",
             "Summary: PGW provider side: the compute service, the developer platform and placement "
             "(not for customers; goes on top of pgw-sdk)",
             f"Requires-Python: {project['requires-python']}", f"License-Expression: {project['license']}",
             "License-File: LICENSE", *[f"Requires-Dist: {r}" for r in dict.fromkeys(requires)],
             *[f"Requires-Dist: {r}; extra == 'gpu'" for r in extras["gpu"]], "Provides-Extra: gpu",
             "Classifier: Private :: Do Not Upload"]
    return "\n".join(lines) + "\n"


def build(out_dir: Path, root: Path = ROOT) -> Path:
    ver = version(root)
    info = f"{NAME}-{ver}.dist-info"
    members: dict[str, bytes] = {rel.as_posix(): (root / "src" / rel).read_bytes() for rel in provider_files(root)}
    if not members:
        raise SystemExit("provider-modules.txt matches no file")
    members[f"{info}/METADATA"] = metadata(root).encode()
    members[f"{info}/WHEEL"] = (b"Wheel-Version: 1.0\nGenerator: pgw build_provider_wheel\nRoot-Is-Purelib: true\n"
                                b"Tag: py3-none-any\n")
    members[f"{info}/licenses/LICENSE"] = (root / "LICENSE").read_bytes()
    record = "".join(
        f"{name},sha256={base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()},{len(data)}\n"
        for name, data in sorted(members.items())) + f"{info}/RECORD,,\n"
    members[f"{info}/RECORD"] = record.encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{NAME}-{ver}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(members.items()):
            item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            z.writestr(item, data)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", type=Path, default=ROOT / "dist")
    args = ap.parse_args(argv)
    path = build(args.out_dir)
    with zipfile.ZipFile(path) as z:
        n = len(z.namelist())
    print(f"{path} ({n} files, {path.stat().st_size} bytes): provider side only, requires pgw-sdk=={version()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
