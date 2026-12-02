#!/usr/bin/env python3
"""Refuse a pgw-sdk wheel that is not what its name says. Standard library only; reads the wheel, runs nothing.

    python scripts/check_wheel.py dist/pgw_sdk-*.whl
    python scripts/check_wheel.py --allow-linux-tag build/pgw_sdk-0.1.0-cp311-abi3-linux_x86_64.whl

Checks, each one a ``FAIL`` line and exit code 1 when it does not hold:

* the file name's tags are the ones in the wheel's ``WHEEL`` file: ``cp311-abi3`` (one wheel for CPython 3.11
  and later) and one platform; the name and version match ``METADATA``;
* the platform tag is a ``manylinux_X_Y_<arch>`` or ``macosx_*`` tag. A plain ``linux_<arch>`` tag says nothing
  about the C library the extensions need, so it is refused unless ``--allow-linux-tag`` is given (the wheel
  before ``auditwheel repair``);
* the three native extensions (``pgw_fast``, ``pgw_ntt``, ``pgw_pks``) are in the wheel, built for the tag's
  processor; on Linux none needs a glibc symbol version above the tag's ``X.Y`` (or ``--max-glibc``), and none
  links a shared library outside the manylinux allowance (``libc``, ``libm``, ``libgcc_s``, ...);
* licence: ``License-Expression: LicenseRef-Proprietary`` and the files ``LICENSE`` and
  ``THIRD_PARTY_NOTICES.txt`` under ``dist-info/licenses``; ``Requires-Python`` is set;
* nothing but the package is inside: no tests, research notes, benchmarks, Rust sources or byte-code caches;
* it is the CLIENT distribution: none of the provider's modules (``provider-modules.txt``: the compute service,
  the developer platform, placement and their helpers) is inside. A wheel of the full tree (``PGW_DIST=full``,
  the provider's own deployments) is refused here, so it can never be signed or published as ``pgw-sdk``.
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import zipfile
from dataclasses import dataclass, field
from email.parser import Parser
from fnmatch import fnmatch
from pathlib import Path

DIST = "pgw_sdk"
EXTENSIONS = ("pgw_fast", "pgw_ntt", "pgw_pks")
PYTHON_TAG, ABI_TAG = "cp311", "abi3"
#: Shared libraries a manylinux wheel may expect on the host (PEP 600 policy, the part our extensions can meet).
ALLOWED_LIBS = ("libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libgcc_s.so.1",
                "libutil.so.1", "ld-linux-x86-64.so.2", "ld-linux-aarch64.so.1")
#: ELF e_machine of each wheel architecture.
MACHINES = {"x86_64": 62, "aarch64": 183}
STRAY = re.compile(r"(^|/)(tests?|research|benchmarks|rust|deploy|docs|scripts|__pycache__)/|\.py[co]$|\.rs$")
_SHT_DYNAMIC, _SHT_VERNEED, _DT_NEEDED = 6, 0x6FFFFFFE, 1
PROVIDER_LIST = Path(__file__).resolve().parent.parent / "provider-modules.txt"


#: the server bootstrap a managed endpoint runs from the installed client release (python -m pgw.sdk.endpoint_bootstrap)
ENDPOINT_BOOTSTRAP = ("pgw/sdk/endpoint_bootstrap.py", "pgw/sdk/endpoint_bootstrap.sh")


def provider_patterns(path: Path = PROVIDER_LIST) -> tuple[str, ...]:
    """The module patterns that must not be in a client wheel (the one list setup.py builds by)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))


def provider_files(names: list[str], patterns: tuple[str, ...]) -> list[str]:
    """The wheel members that belong to a provider module: its source file, or any file under a provider package."""
    out = []
    for name in names:
        if not name.startswith("pgw/"):
            continue
        parts = name.split("/")
        module = ".".join(parts[:-1] + ([] if parts[-1] == "__init__.py" else [parts[-1].removesuffix(".py")]))
        folder = ".".join(parts[:-1])
        if any(fnmatch(m, p) or fnmatch(m, p + ".*") for p in patterns for m in (module, folder)):
            out.append(name)
    return out


@dataclass
class Elf:
    """What a shared object asks of the host: its processor, the libraries and the symbol versions it needs."""

    machine: int
    needed: list[str] = field(default_factory=list)
    versions: dict[str, list[str]] = field(default_factory=dict)  # library -> version names (GLIBC_2.34, ...)

    @property
    def glibc(self) -> tuple[int, ...]:
        """The highest ``GLIBC_X.Y`` version any symbol of the object needs (``()`` when it needs none)."""
        found = [tuple(int(p) for p in v[6:].split(".")) for vs in self.versions.values() for v in vs
                 if re.fullmatch(r"GLIBC_\d+(\.\d+)*", v)]
        return max(found, default=())


def read_elf(data: bytes) -> Elf:
    """Parse the dynamic section and the version requirements of a 64-bit little-endian ELF shared object."""
    if data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    if data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF file")
    machine = struct.unpack_from("<H", data, 18)[0]
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum = struct.unpack_from("<HH", data, 58)
    if not shoff or not shnum:
        raise ValueError("no section headers (stripped of everything): the requirements cannot be read")
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]

    def text(strtab: int, off: int) -> str:
        start = sections[strtab][4] + off
        return data[start:data.index(b"\0", start)].decode()

    elf = Elf(machine)
    for _name, kind, _flags, _addr, offset, size, link, info, _align, entsize in sections:
        if kind == _SHT_DYNAMIC:
            for pos in range(offset, offset + size, entsize or 16):
                tag, val = struct.unpack_from("<qQ", data, pos)
                if tag == _DT_NEEDED:
                    elf.needed.append(text(link, val))
        elif kind == _SHT_VERNEED:
            pos = offset
            for _ in range(info):
                _ver, cnt, file_off, aux, nxt = struct.unpack_from("<HHIII", data, pos)
                names, apos = elf.versions.setdefault(text(link, file_off), []), pos + aux
                for _ in range(cnt):
                    _hash, _fl, _other, name_off, anext = struct.unpack_from("<IHHII", data, apos)
                    names.append(text(link, name_off))
                    apos += anext
                pos += nxt
    return elf


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.replace("_", ".").split("."))


def check_wheel(path: Path, allow_linux_tag: bool = False, max_glibc: str | None = None) -> tuple[list[str], list[str]]:
    """Returns (failures, notes) for one wheel file."""
    fails: list[str] = []
    notes: list[str] = []
    m = re.fullmatch(r"(?P<dist>[^-]+)-(?P<ver>[^-]+)-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl", path.name)
    if m is None:
        return [f"{path.name}: not a wheel file name"], notes
    if m["dist"] != DIST:
        fails.append(f"distribution is {m['dist']}, expected {DIST}")
    if (m["py"], m["abi"]) != (PYTHON_TAG, ABI_TAG):
        fails.append(f"tags {m['py']}-{m['abi']}: expected {PYTHON_TAG}-{ABI_TAG} (CPython 3.11 and later)")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        info = f"{DIST}-{m['ver']}.dist-info/"
        try:
            wheel_meta = Parser().parsestr(z.read(info + "WHEEL").decode())
            meta = Parser().parsestr(z.read(info + "METADATA").decode())
        except KeyError as exc:
            return [*fails, f"missing {exc.args[0] if exc.args else info}"], notes
        plats = m["plat"].split(".")
        want = sorted(f"{m['py']}-{m['abi']}-{p}" for p in plats)
        if sorted(wheel_meta.get_all("Tag") or []) != want:
            fails.append(f"WHEEL says Tag {sorted(wheel_meta.get_all('Tag') or [])}, the file name says {want}")
        if wheel_meta.get("Root-Is-Purelib", "").lower() != "false":
            fails.append("Root-Is-Purelib is not false: a wheel with native extensions is platform-specific")
        if meta.get("Name") != "pgw-sdk" or meta.get("Version") != m["ver"]:
            fails.append(f"METADATA is {meta.get('Name')} {meta.get('Version')}, the file name says pgw-sdk {m['ver']}")
        if meta.get("License-Expression") != "LicenseRef-Proprietary":
            fails.append(f"License-Expression is {meta.get('License-Expression')!r}, expected LicenseRef-Proprietary")
        if not meta.get("Requires-Python"):
            fails.append("METADATA has no Requires-Python")
        for lic in ("LICENSE", "THIRD_PARTY_NOTICES.txt"):
            if info + "licenses/" + lic not in names:
                fails.append(f"licence file {lic} is not in the wheel")
        if "pgw/__init__.py" not in names or "pgw/py.typed" not in names:
            fails.append("pgw/__init__.py or pgw/py.typed is not in the wheel")
        # stage 2 of a managed endpoint's server bootstrap runs from the installed release (deploy/aws/customer)
        for part in ENDPOINT_BOOTSTRAP:
            if part not in names:
                fails.append(f"{part} is not in the wheel: a managed endpoint's servers could not start from it")
        top = {n.split("/")[0] for n in names}
        extra = sorted(t for t in top if t not in ("pgw", info.rstrip("/"), f"{DIST}.libs")
                       and not re.fullmatch(r"pgw_(fast|ntt|pks)\.abi3\.so", t))
        stray = sorted(n for n in names if STRAY.search(n))
        if extra or stray:
            fails.append(f"files that are not the package: {(extra + stray)[:6]}")
        try:
            provider = provider_files(names, provider_patterns())
        except OSError:
            fails.append(f"{PROVIDER_LIST.name} is not beside the script: the client boundary cannot be checked")
            provider = []
        if provider:
            fails.append(f"{len(provider)} file(s) of the provider's code are inside ({', '.join(provider[:3])}, ...): "
                         "this is a build of the full tree; the customer's wheel is built with PGW_DIST=client")

        linux = [p for p in plats if p.startswith(("manylinux", "linux_"))]
        floor: tuple[int, ...] | None = None
        arch = ""
        for p in plats:
            if (ml := re.fullmatch(r"manylinux_(\d+)_(\d+)_(\w+)", p)) is not None:
                this = (int(ml[1]), int(ml[2]))
                floor, arch = (this if floor is None else min(floor, this)), ml[3]
            elif (pl := re.fullmatch(r"linux_(\w+)", p)) is not None:
                arch = pl[1]
                if not allow_linux_tag:
                    fails.append(f"platform tag {p} does not state a glibc floor: run auditwheel repair (the tag must "
                                 "be manylinux_X_Y), or pass --allow-linux-tag for a wheel that is not a release")
            elif not p.startswith("macosx_"):
                fails.append(f"unsupported platform tag {p}")
        if max_glibc is not None:
            floor = _version(max_glibc) if floor is None else min(floor, _version(max_glibc))
        for ext in EXTENSIONS:
            member = f"{ext}.abi3.so"
            if member not in names:
                fails.append(f"native extension {member} is not in the wheel")
                continue
            if not linux:
                notes.append(f"{ext}: present ({m['plat']}: the symbol check is for Linux wheels)")
                continue
            try:
                elf = read_elf(z.read(member))
            except (ValueError, struct.error, IndexError) as exc:
                fails.append(f"{member}: {exc}")
                continue
            if arch in MACHINES and elf.machine != MACHINES[arch]:
                fails.append(f"{member} is built for another processor (machine {elf.machine}): the tag says {arch}")
            foreign = [lib for lib in elf.needed if lib not in ALLOWED_LIBS]
            if foreign:
                fails.append(f"{member} links {', '.join(foreign)}: not on every manylinux host and not in the wheel")
            need = ".".join(map(str, elf.glibc)) or "none"
            if floor is not None and elf.glibc > floor:
                fails.append(f"{member} needs glibc {need}, above the {'.'.join(map(str, floor))} its tag promises: "
                             "build on an older base (Amazon Linux 2023 for 2.34, a manylinux_2_28 image for 2.28)")
            else:
                notes.append(f"{ext}: needs glibc up to {need}" + (f" (tag floor {'.'.join(map(str, floor))})"
                                                                    if floor is not None else " (no floor stated)"))
    return fails, notes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wheels", nargs="+", type=Path)
    ap.add_argument("--allow-linux-tag", action="store_true",
                    help="accept a plain linux_<arch> tag (a wheel before auditwheel repair; never a release)")
    ap.add_argument("--max-glibc", default=None, metavar="X.Y",
                    help="also refuse extensions that need a newer glibc than this, whatever the tag says")
    args = ap.parse_args(argv)
    bad = 0
    for path in args.wheels:
        fails, notes = check_wheel(path, args.allow_linux_tag, args.max_glibc)
        for line in notes:
            print(f"ok:   {path.name}: {line}")
        for line in fails:
            print(f"FAIL: {path.name}: {line}")
        bad += bool(fails)
    print(f"{len(args.wheels) - bad} of {len(args.wheels)} wheel(s) pass" + ("" if not bad else ": do not release"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
