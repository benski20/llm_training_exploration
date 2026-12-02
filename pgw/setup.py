"""Build hook for the native extensions; all other metadata lives in pyproject.toml.

The wheel carries three Rust extensions (top-level modules, imported by ``pgw.core.native``,
``pgw.hemask.ntt`` and ``pgw.hemask.pks_native``):

    pgw_fast   gateway/service hot path (rust/pgw-fast)
    pgw_ntt    negacyclic NTT products of the encrypted mask factory (rust/pgw-ntt)
    pgw_pks    pks-v3 compact-hint kernels (rust/pgw-pks)

They are built against the stable ABI (abi3, CPython >= 3.11), so one wheel per platform serves
Python 3.11-3.13. Every native function is bit-identical to its Python fallback; the extensions only
change speed.

Two builds from one tree, chosen by ``PGW_DIST``:

    PGW_DIST=client   the customer's wheel: ``pgw-sdk`` WITHOUT the modules of ``provider-modules.txt`` (the compute
                      service, the developer platform, placement, their helpers). Every release recipe sets this
                      (deploy/aws/customer/build_wheel.sh, scripts/release_check.sh, cibuildwheel, ``make wheel``),
                      and scripts/check_wheel.py refuses a wheel that contains a provider module, so a full build
                      cannot be released by mistake.
    PGW_DIST=full     (default) the whole tree, for the provider's own deployments from a checkout
                      (``pip install .`` in the provider images and jobs, ``pip install -e .`` for development).
                      Never given to a customer. The provider's part alone, as a wheel that goes on top of the
                      client wheel: scripts/build_provider_wheel.py (``pgw-provider``).

Environment:
    PGW_REQUIRE_NATIVE=1   a failed extension build fails the build (CI and release wheels).
                           Default: optional, so ``pip install`` from an sdist without a Rust
                           toolchain still installs (pure-Python path, much slower). Without
                           setuptools-rust at all (``pip install --no-build-isolation .`` in the
                           provider images, which build ``pgw_fast`` with rust/tools/build_fast.py),
                           the package installs without extensions too.
"""

from __future__ import annotations

import os
from fnmatch import fnmatch
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

HERE = Path(__file__).resolve().parent
#: Which distribution this build makes (see the module docstring).
DIST = os.environ.get("PGW_DIST", "full").strip().lower()
if DIST not in ("client", "full"):
    raise SystemExit(f"PGW_DIST={DIST!r}: expected client or full")
# Read for a client build only: the provider's images copy a subset of the tree (setup.py, pyproject.toml, src,
# rust) and build the full package, which needs no list.
PROVIDER = () if DIST != "client" else tuple(
    ln.strip() for ln in (HERE / "provider-modules.txt").read_text(encoding="utf-8").splitlines()
    if ln.strip() and not ln.lstrip().startswith("#"))
if DIST == "client" and not PROVIDER:
    raise SystemExit("PGW_DIST=client: provider-modules.txt is empty")


def is_provider(module: str) -> bool:
    return DIST == "client" and any(fnmatch(module, p) or fnmatch(module, p + ".*") for p in PROVIDER)


class build_py(_build_py):  # noqa: N801  (setuptools' command name)
    """Leaves the provider's modules out of a client build (single modules of packages that are otherwise kept)."""

    def finalize_options(self) -> None:
        super().finalize_options()
        # a provider package is left out whole (pyproject.toml lists every package of src/)
        self.packages = [p for p in (self.packages or []) if not is_provider(p)]

    def find_package_modules(self, package, package_dir):  # type: ignore[no-untyped-def]
        return [m for m in super().find_package_modules(package, package_dir) if not is_provider(f"{m[0]}.{m[1]}")]

    def find_data_files(self, package, src_dir):  # type: ignore[no-untyped-def]
        """Data files are matched from the top package's directory: drop those under a provider package."""
        def owner(path: str) -> str:
            rel = Path(path).resolve().relative_to(Path(src_dir).resolve()).parent
            return ".".join([package, *rel.parts])

        return [f for f in super().find_data_files(package, src_dir) if not is_provider(owner(f))]

REQUIRE_NATIVE = os.environ.get("PGW_REQUIRE_NATIVE", "0").strip().lower() in ("1", "true", "yes", "on")
try:
    from setuptools_rust import Binding, RustExtension, Strip
except ImportError:  # no build isolation and no setuptools-rust: pure-Python install unless natives are required
    if REQUIRE_NATIVE:
        raise
    RustExtension = None  # type: ignore[assignment,misc]

NATIVE = [
    ("pgw_fast", "rust/pgw-fast/Cargo.toml"),
    ("pgw_ntt", "rust/pgw-ntt/Cargo.toml"),
    ("pgw_pks", "rust/pgw-pks/Cargo.toml"),
]

NATIVE_KW = {} if RustExtension is None else {
    "rust_extensions": [
        RustExtension(
            target,
            path=path,
            binding=Binding.PyO3,
            py_limited_api="auto",
            optional=not REQUIRE_NATIVE,
            # Release profile from rust/Cargo.toml (overflow checks on, no debug info).
            debug=False,
            strip=Strip.Debug,
        )
        for target, path in NATIVE
    ],
}

setup(
    **NATIVE_KW,
    cmdclass={"build_py": build_py},
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
    zip_safe=False,
)
