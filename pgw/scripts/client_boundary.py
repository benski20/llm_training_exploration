#!/usr/bin/env python3
"""The import boundary between the client distribution (pgw-sdk) and the provider's code. Reads source, runs nothing.

    python scripts/client_boundary.py            # summary; exit 1 when the client reaches provider code
    python scripts/client_boundary.py --why pgw.service.app     # the import chain(s) that lead there
    python scripts/client_boundary.py --list     # every module of the client distribution

Two questions, answered from the ``import`` statements of ``src/pgw`` (``if TYPE_CHECKING:`` blocks do not count):

1. **What do the client's entry points reach?** From the entry points below (``from pgw import OpenAI``, ``pgw
   setup``, ``pgw sdk serve``, ``pgw status``, ``pgw doctor``, ``pgw verify-release``, the mask factory worker, the
   mask box, the chat app, the self-hosted gateway) the script follows every import: those at the top of a module
   ("at import") and those inside functions ("on use").
2. **Does anything the client distribution ships import something it does not ship?** The client distribution is
   the whole ``pgw`` package minus the modules of ``provider-modules.txt`` (``setup.py`` reads the same file).
   Every import that crosses
   from a shipped module to a provider module is an error, except the ones listed in :data:`ALLOWED` with their
   reason: places where a client-side module offers a provider-side function behind a clear message
   ("this needs the provider package").

``tests/packaging/test_client_boundary.py`` runs both and fails on any crossing.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import deque
from fnmatch import fnmatch
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"

ROOT = SRC.parent


def provider_patterns(root: Path = ROOT) -> tuple[str, ...]:
    """The patterns of ``provider-modules.txt``: the one list every packaging tool reads."""
    lines = (root / "provider-modules.txt").read_text(encoding="utf-8").splitlines()
    return tuple(ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))


#: Modules that are NOT in the client distribution (shell patterns over dotted module names; a package pattern
#: covers its sub-modules). The provider distribution (``pgw-provider``) carries exactly these.
PROVIDER: tuple[str, ...] = provider_patterns()

#: Entry points of the client distribution: what a customer's machine runs.
ENTRY_POINTS: tuple[str, ...] = (
    "pgw", "pgw.sdk",                      # from pgw import OpenAI, AsyncOpenAI
    "pgw.cli", "pgw.cli.main", "pgw.cli.__main__",   # the `pgw` command (version, doctor, pack, inspect, ...)
    "pgw.sdk.cli",                         # pgw setup, pgw status, pgw logout, pgw sdk serve|doctor|netcheck|...
    "pgw.cli.doctor", "pgw.cli.verify_release",
    "pgw.sdk._factory_child",              # the mask factory worker process
    "pgw.chat.cli", "pgw.maskbox.cli",     # pgw chat, pgw maskbox (machines the customer owns)
    "pgw.sdk.endpoint",                    # pgw endpoint env (a managed endpoint by its stack name)
    "pgw.sdk.endpoint_bootstrap",          # python -m ...: stage 2 of a managed endpoint's server bootstrap
    "pgw.factory.cli", "pgw.factory.__main__", "pgw.gateway.cli", "pgw.gateway.__main__",   # self-hosted roles
    "pgw.sdk.spec_policy", "pgw.modelpack.variant", "pgw.engine.fused2_masks", "pgw.factory.fused2_gen",
    "pgw.maskstore.ringshm",               # documented `python -m ...` tools and helper processes
)

#: (importing module, imported provider module) pairs that are allowed to cross, each with the reason.
ALLOWED: dict[tuple[str, str], str] = {
    ("pgw.cli.doctor", "pgw.service.config"):
        "`pgw doctor --role service`: on a client install it fails with 'needs the provider package'",
    ("pgw.cli.main", "pgw.service.loadtest"):
        "`pgw bench service`: on a client install it says 'needs the provider package'",
    ("pgw.cli.bench", "pgw.service.kernels"):
        "`pgw bench ring`: the cpu_int8 backend is the service's kernel; without it that backend is not offered",
    ("pgw.hemask.pks_backend", "pgw.service.kernels"):
        "InProcessPKSProvider: the service's item computation in this process, for tests and local benchmarks",
    ("pgw.hemask.pks_backend", "pgw.service.pks_provider"):
        "InProcessPKSProvider: as above; the client's own path (RemotePKS, PKSMaskBackend) does not use it",
}


def is_provider(module: str, patterns: tuple[str, ...] | None = None) -> bool:
    return any(fnmatch(module, p) or fnmatch(module, p + ".*") for p in (PROVIDER if patterns is None else patterns))


def module_file(name: str, src: Path = SRC) -> Path | None:
    base = src / Path(*name.split("."))
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return base.with_suffix(".py") if base.with_suffix(".py").is_file() else None


def all_modules(src: Path = SRC) -> dict[str, Path]:
    out = {}
    for path in sorted((src / "pgw").rglob("*.py")):
        rel = path.relative_to(src).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        out[".".join(parts)] = path
    return out


def imports_of(name: str, path: Path, src: Path = SRC) -> list[tuple[str, bool, int]]:
    """(imported ``pgw`` module, at import time?, line) for every import statement outside ``TYPE_CHECKING``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    out: list[tuple[str, bool, int]] = []

    def visit(node: ast.AST, top: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.dump(child.test):
                for sub in child.orelse:
                    visit(sub, top)
                continue
            if isinstance(child, ast.Import):
                out.extend((a.name, top, child.lineno) for a in child.names)
            elif isinstance(child, ast.ImportFrom):
                base = child.module or ""
                if child.level:
                    up = package.split(".")[: len(package.split(".")) - child.level + 1]
                    base = ".".join([*up, *([base] if base else [])])
                out.append((base, top, child.lineno))
                out.extend((f"{base}.{a.name}", top, child.lineno) for a in child.names
                           if module_file(f"{base}.{a.name}", src) is not None)
            visit(child, top and not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda))

    visit(tree, True)
    return [(m, top, line) for m, top, line in out if m == "pgw" or m.startswith("pgw.")]


def graph(src: Path = SRC) -> dict[str, list[tuple[str, bool, int]]]:
    mods = all_modules(src)
    out: dict[str, list[tuple[str, bool, int]]] = {}
    for name, path in mods.items():
        edges = [(m, top, line) for m, top, line in imports_of(name, path, src) if m in mods]
        parents = [".".join(name.split(".")[:i]) for i in range(1, name.count(".") + 1)]
        out[name] = edges + [(p, True, 0) for p in parents]  # importing a module imports its packages
    return out


def reach(g: dict[str, list[tuple[str, bool, int]]], roots: tuple[str, ...], lazy: bool) -> dict[str, str | None]:
    """Modules reachable from ``roots`` (with ``lazy``: through imports inside functions too) -> their importer."""
    seen: dict[str, str | None] = {r: None for r in roots if r in g}
    todo = deque(seen)
    while todo:
        cur = todo.popleft()
        for mod, top, _ in g[cur]:
            if (cur, mod) in ALLOWED:  # a guarded offer of a provider function: not part of what the client runs
                continue
            if (top or lazy) and mod not in seen:
                seen[mod] = cur
                todo.append(mod)
    return seen


def chain(seen: dict[str, str | None], module: str) -> list[str]:
    out = [module]
    while seen.get(out[-1]) is not None:
        out.append(seen[out[-1]])  # type: ignore[arg-type]
    return out[::-1]


def crossings(g: dict[str, list[tuple[str, bool, int]]]) -> list[tuple[str, str, bool, int]]:
    """Imports from a module the client distribution ships to one it does not: (from, to, at import?, line)."""
    return sorted({(src, dst, top, line) for src, edges in g.items() if not is_provider(src)
                   for dst, top, line in edges if is_provider(dst)})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--why", metavar="MODULE", help="print how the client's entry points reach MODULE")
    ap.add_argument("--list", action="store_true", help="print the modules of the client distribution")
    ap.add_argument("--provider", action="append", default=None, metavar="PATTERN",
                    help="try another provider list (repeatable) instead of the one in this file")
    args = ap.parse_args(argv)
    global PROVIDER
    if args.provider is not None:
        PROVIDER = tuple(args.provider)
    g = graph()
    eager, lazy = reach(g, ENTRY_POINTS, False), reach(g, ENTRY_POINTS, True)
    if args.why:
        for label, seen in (("at import", eager), ("on use", lazy)):
            print(f"{label}: " + (" -> ".join(chain(seen, args.why)) if args.why in seen else "not reached"))
        return 0
    client = sorted(m for m in g if not is_provider(m))
    if args.list:
        print("\n".join(client))
        return 0
    cross = crossings(g)
    bad = [c for c in cross if (c[0], c[1]) not in ALLOWED]
    print(f"{len(g)} modules in src/pgw: {len(client)} in the client distribution, {len(g) - len(client)} not")
    print(f"client entry points reach {len(eager)} modules at import, {len(lazy)} when every function runs")
    for label, seen in (("at import", eager), ("on use", lazy)):
        hit = sorted(m for m in seen if is_provider(m))
        print(f"provider modules reached {label}: {len(hit)}" + ("" if not hit else ": " + ", ".join(hit[:12])))
    unreached = sorted(m for m in client if m not in lazy)
    print(f"shipped but never imported by an entry point: {len(unreached)}" + (
        "" if not unreached else ": " + ", ".join(unreached[:40]) + (" ..." if len(unreached) > 40 else "")))
    for src, dst, top, line in cross:
        why = ALLOWED.get((src, dst))
        print(f"{'allowed' if why else 'CROSSING'}: {src}:{line} imports {dst} ({'at import' if top else 'on use'})"
              + (f": {why}" if why else ""))
    stale = sorted(k for k in ALLOWED if k not in {(c[0], c[1]) for c in cross})
    for src, dst in stale:
        print(f"STALE: ALLOWED lists {src} -> {dst}, which no longer exists")
    return 1 if bad or stale else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:  # `... | head`
        sys.exit(0)
