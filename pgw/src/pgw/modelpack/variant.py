"""Model variants: a base pack plus closed-form parallel-conversion tables (the "fitted stand-ins").

A **variant** is a different model with its own name and fingerprint: the base model's pack (unchanged, the same
files and pack fingerprint) plus a surrogate table set (:mod:`pgw.modelpack.parallel_surrogate`) that converts some
of its layers into one-trip layers (``research/reviews/parallel-conversion.md``, "Angle 2"). The provider serves
the variant and the base from the same base pack; only the tables are extra. Its answers differ slightly from the
base's (measured agreement in :data:`pgw.sdk.provisioning.PINNED_MODELS`' variant pins), so a variant is never a
silent replacement: it is selected by its own name, the answer's ``model`` field names it, and its fingerprint
binds the base pack's:

    variant fingerprint = SHA-256("pgw-model-variant-v1" 0 base pack fingerprint 0 surrogate manifest fingerprint)

(the surrogate manifest's fingerprint itself covers its base fingerprint, layer map, form and every tensor's
SHA-256). On disk, a variant directory holds ``variant.json`` (this module's manifest) next to the surrogate's
``surrogate.json`` and ``surrogate.safetensors``. :func:`load_variant` verifies all of it and fails closed.

Engine form: :func:`hybrid_weights` (:class:`pgw.engine.fused_parallel.HybridWeights` with the folded head,
residual-grid migration 8 bits): the gateway, the factory and the provider derive the same public tables, and the
lane fingerprint (:func:`pgw.service.fused2_lane.fused2_fingerprint`) binds them (item table v5).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pgw.core.errors import ConfigError, IntegrityError
from pgw.modelpack.parallel_surrogate import ParallelSurrogate, load_surrogate, save_surrogate

__all__ = ["VARIANT_FORMAT", "ModelVariant", "hybrid_weights", "load_variant", "variant_fingerprint", "write_variant"]

VARIANT_FORMAT = "pgw-model-variant-v1"
VARIANT_FILE = "variant.json"
#: The files a variant directory consists of (the provider serves exactly these).
VARIANT_FILES = (VARIANT_FILE, "surrogate.json", "surrogate.safetensors")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def variant_fingerprint(base_fingerprint: str, surrogate_fingerprint: str) -> str:
    """The variant's fingerprint, bound to its base pack's (see the module docstring)."""
    for v in (base_fingerprint, surrogate_fingerprint):
        if not _HEX64.fullmatch(str(v)):
            raise ConfigError("variant fingerprint: fingerprints are 64 lowercase hex characters")
    h = hashlib.sha256(b"pgw-model-variant-v1\0")
    h.update(base_fingerprint.encode() + b"\0" + surrogate_fingerprint.encode())
    return h.hexdigest()


@dataclass(frozen=True)
class ModelVariant:
    """Public description of a variant (``variant.json``)."""

    name: str
    base_model: str
    base_fingerprint: str
    surrogate_fingerprint: str
    fingerprint: str
    #: Shown in model lists, e.g. "faster, slightly different answers".
    label: str = "faster, slightly different answers than the base model"
    #: Converted layers, stale-attention layers, the stale form, trips per decode pass (public; informational).
    parallel: tuple[int, ...] = ()
    stale: tuple[int, ...] = ()
    stale_past: str = "stale"
    trips: int = 0
    base_trips: int = 0
    #: Measured quality against the base (informational, e.g. {"chat_top1": 0.96, "mmlu_delta": -0.004}).
    quality: tuple[tuple[str, float], ...] = ()

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d["parallel"], d["stale"] = list(self.parallel), list(self.stale)
        d["quality"] = dict(self.quality)
        return d


def _manifest(v: ModelVariant) -> dict[str, Any]:
    return {"format": VARIANT_FORMAT, **v.public()}


def write_variant(out_dir: str | Path, surrogate: ParallelSurrogate, *, name: str, base_model: str,
                  num_layers: int | None = None, label: str | None = None,
                  quality: dict[str, float] | None = None) -> ModelVariant:
    """Write a variant directory (``variant.json`` + the surrogate files). ``surrogate.base_fingerprint`` must be
    the base pack's fingerprint (the shard-wise packer's pin; the base pack itself is not needed)."""
    if not _NAME.fullmatch(name) or not _NAME.fullmatch(base_model) or name == base_model:
        raise ConfigError("a variant needs its own lowercase model name, distinct from its base")
    base_fp = str(surrogate.base_fingerprint)
    sm = save_surrogate(out_dir, surrogate)
    L = int(num_layers if num_layers is not None else surrogate.num_layers)
    seq = L - len(surrogate.parallel)
    v = ModelVariant(name=name, base_model=base_model, base_fingerprint=base_fp,
                     surrogate_fingerprint=str(sm["fingerprint"]),
                     fingerprint=variant_fingerprint(base_fp, str(sm["fingerprint"])),
                     label=label or ModelVariant.label, parallel=tuple(surrogate.parallel),
                     stale=tuple(sorted(i for i, t in surrogate.layers.items() if t.stale)),
                     stale_past=surrogate.stale_past, trips=L + seq, base_trips=2 * L,
                     quality=tuple(sorted((quality or {}).items())))
    (Path(out_dir) / VARIANT_FILE).write_text(json.dumps(_manifest(v), indent=1, sort_keys=True))
    return v


def read_variant_manifest(path: str | Path) -> ModelVariant:
    """``variant.json`` of a variant directory, its fields checked (not the surrogate: :func:`load_variant`)."""
    try:
        m = json.loads((Path(path) / VARIANT_FILE).read_text())
    except (OSError, ValueError) as exc:
        raise ConfigError(f"model variant {path}: no readable {VARIANT_FILE}") from exc
    if not isinstance(m, dict) or m.get("format") != VARIANT_FORMAT:
        raise ConfigError(f"model variant {path}: unknown format")
    try:
        v = ModelVariant(name=str(m["name"]), base_model=str(m["base_model"]),
                         base_fingerprint=str(m["base_fingerprint"]),
                         surrogate_fingerprint=str(m["surrogate_fingerprint"]),
                         fingerprint=str(m["fingerprint"]), label=str(m.get("label") or ModelVariant.label),
                         parallel=tuple(int(i) for i in m.get("parallel", ())),
                         stale=tuple(int(i) for i in m.get("stale", ())), stale_past=str(m.get("stale_past", "stale")),
                         trips=int(m.get("trips", 0)), base_trips=int(m.get("base_trips", 0)),
                         quality=tuple(sorted((str(k), float(x)) for k, x in dict(m.get("quality") or {}).items())))
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"model variant {path}: malformed {VARIANT_FILE}") from exc
    if not _NAME.fullmatch(v.name) or v.name == v.base_model:
        raise ConfigError(f"model variant {path}: bad name")
    if variant_fingerprint(v.base_fingerprint, v.surrogate_fingerprint) != v.fingerprint:
        raise IntegrityError(f"model variant {v.name}: the fingerprint does not bind its base and tables")
    return v


def load_variant(path: str | Path, *, base_fingerprint: str | None = None,
                 expected_fingerprint: str | None = None) -> tuple[ModelVariant, ParallelSurrogate]:
    """Load and verify a variant directory: its manifest, the surrogate tables (hashes, shapes, manifest
    fingerprint), their binding to the base pack and, when given, the pinned variant fingerprint. Fails closed."""
    v = read_variant_manifest(path)
    if expected_fingerprint is not None and v.fingerprint != str(expected_fingerprint).lower():
        raise IntegrityError(f"model variant {v.name}: fingerprint {v.fingerprint[:12]} is not the pinned "
                             f"{str(expected_fingerprint)[:12]}")
    if base_fingerprint is not None and v.base_fingerprint != base_fingerprint:
        raise IntegrityError(f"model variant {v.name}: built on base pack {v.base_fingerprint[:12]}, not "
                             f"{base_fingerprint[:12]}")
    s = load_surrogate(path, base_fingerprint=v.base_fingerprint)
    if s.fingerprint != v.surrogate_fingerprint:
        raise IntegrityError(f"model variant {v.name}: the surrogate tables are not the manifest's")
    if tuple(s.parallel) != v.parallel:
        raise IntegrityError(f"model variant {v.name}: converted layers differ from the manifest")
    return v, s


#: The compact transport form of a variant's tables (half the bytes): float16 tensors whose float32 expansion is the
#: manifest's tensors bit for bit (fitted tables are float16 values; :func:`compact_tables` refuses any other).
COMPACT_SUFFIX = ".f16.safetensors"


def compact_tables(variant_dir: str | Path, out: str | Path) -> Path:
    """Write ``variant_dir``'s tables as float16 (:data:`COMPACT_SUFFIX`), exact: every value must survive
    float32 -> float16 -> float32 unchanged (else :class:`ConfigError`)."""
    import torch
    from safetensors.torch import load_file, save_file

    tens = load_file(str(Path(variant_dir) / "surrogate.safetensors"))
    half = {}
    for k, t in tens.items():
        h = t.to(torch.float16)
        if not torch.equal(h.to(torch.float32), t):
            raise ConfigError(f"model variant tables: {k} is not exactly float16 (keep the float32 file)")
        half[k] = h.contiguous()
    save_file(half, str(out))
    return Path(out)


def expand_variant(manifest_dir: str | Path, tables: str | Path, out_dir: str | Path, *,
                   base_fingerprint: str | None = None,
                   expected_fingerprint: str | None = None) -> tuple[ModelVariant, ParallelSurrogate]:
    """Rebuild a variant directory from its committed manifests (``variant.json``, ``surrogate.json``) and the compact
    float16 tables, then verify it in full (:func:`load_variant`: every tensor's SHA-256, the fingerprints, the
    base)."""
    import shutil

    import torch
    from safetensors.torch import load_file, save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (VARIANT_FILE, "surrogate.json"):
        shutil.copyfile(Path(manifest_dir) / name, out / name)
    tens = {k: t.to(torch.float32).contiguous() for k, t in load_file(str(tables)).items()}
    save_file(tens, str(out / "surrogate.safetensors"))
    return load_variant(out, base_fingerprint=base_fingerprint, expected_fingerprint=expected_fingerprint)


def main(argv: list[str] | None = None) -> int:
    """``python -m pgw.modelpack.variant expand <manifest dir> <tables.f16.safetensors> <out dir> [--base FP]
    [--expect FP]`` / ``compact <variant dir> <out.f16.safetensors>`` / ``show <variant dir>``. Prints the
    variant manifest as JSON."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m pgw.modelpack.variant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("expand")
    e.add_argument("manifest_dir")
    e.add_argument("tables")
    e.add_argument("out_dir")
    e.add_argument("--base", default=None)
    e.add_argument("--expect", default=None)
    c = sub.add_parser("compact")
    c.add_argument("variant_dir")
    c.add_argument("out")
    s = sub.add_parser("show")
    s.add_argument("variant_dir")
    a = ap.parse_args(argv)
    if a.cmd == "expand":
        v, _ = expand_variant(a.manifest_dir, a.tables, a.out_dir, base_fingerprint=a.base,
                              expected_fingerprint=a.expect)
    elif a.cmd == "compact":
        compact_tables(a.variant_dir, a.out)
        v, _ = load_variant(a.variant_dir)
    else:
        v, _ = load_variant(a.variant_dir)
    print(json.dumps(v.public(), indent=1, sort_keys=True))
    return 0


def hybrid_weights(pack: Any, surrogate: ParallelSurrogate, *, head: bool = True, bits: int = 8,
                   sigma: bool = True, cache_dir: str | Path | None = None) -> Any:
    """The variant's public fused tables from the verified base pack (gateway, factory and provider derive the same
    integers; ``sigma=False`` on the provider: no spectral norms needed for the pair op or the fingerprint).

    ``cache_dir``: derive once into that directory and memory-map the tables from it in every process (the gateway
    and each mask-factory worker share one copy through the page cache; :mod:`pgw.modelpack.table_cache`). The
    tensors are the derivation's own, bit for bit."""
    from pgw.engine import fused_parallel
    from pgw.engine.fused_parallel import HybridWeights

    if surrogate.base_fingerprint != str(getattr(pack, "fingerprint", "")):
        raise IntegrityError("model variant: the surrogate was fit on another base pack")

    def build() -> Any:
        return HybridWeights(pack, surrogate=surrogate, bits=int(bits), head=head, sigma=sigma)

    if cache_dir is None:
        return build()
    from pgw.modelpack.fused2_weights import derivation_code_digest, sigma_source
    from pgw.modelpack.table_cache import cached_tables, source_digest

    key = {"kind": "hybrid", "base": str(getattr(pack, "fingerprint", "")), "surrogate": surrogate.fingerprint,
           "bits": int(bits), "head": bool(head), "code": derivation_code_digest() + source_digest(fused_parallel)}
    w = cached_tables(cache_dir, key, HybridWeights, build, sigma=sigma_source(sigma), skip_attrs=("surrogate",))
    w.surrogate = surrogate
    return w


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
