"""Precomputed, pinned gateway tables of the fused / variant schedule (opt-in file, pinned by SHA-256).

The fused2 gateway holds only weight-free public tables (:func:`pgw.engine.fused2_masks.gateway_tables`: scales,
biases, norms, bounds, multipliers, the variant's hybrid layout) plus, with ``local_qkv0``, layer 0's public folded
qkv matrix, and the **fused2 lane fingerprint** (:func:`pgw.service.fused2_lane.fused2_fingerprint`, a hash of every
item's ``w8`` and ``hmul``). All of it is a deterministic function of the pinned pack (and the pinned variant),
so it can be computed once (:func:`build_gateway_tables`, on any machine holding the pack) and loaded by a gateway
that never opens the int8 pack (:func:`load_gateway_tables`): the derivation's minutes of CPU and its peak RAM
(the whole int8 pack plus float64 folds) go away.

Integrity: a table file is accepted only when its SHA-256 equals the digest the caller pins (a library table, the
SDK's provisioning record, or the configuration), and its header names the same base fingerprint, variant
fingerprint, ring, migration bits, head fold and ``local_qkv0`` as the gateway's configuration. A wrong digest or
header is a :class:`ConfigError` at start-up, never a silent re-derivation. The tables are public (the provider
derives the same ones); nothing secret is in the file. A tampered table that passed the pin is impossible short of
a SHA-256 second preimage; a provider serving weights other than the pinned lane fingerprint is refused at
lane-ticket time as before. The file is a ``torch.save`` pickle and is unpickled only **after** its digest matched
(so it is as trusted as the library code that pins it), with ``weights_only`` and an allowlist of the table
classes on top.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Any

import torch

from pgw.core.errors import ConfigError

__all__ = ["TABLES_VERSION", "build_gateway_tables", "load_gateway_tables", "tables_header"]

TABLES_VERSION = 1


def tables_header(*, base_fingerprint: str, variant_fingerprint: str | None, ring: Any, bits: int, head: bool,
                  local_qkv0: bool) -> dict[str, Any]:
    """The configuration a table file must match (every field is public)."""
    return {"version": TABLES_VERSION, "base_fingerprint": str(base_fingerprint),
            "variant_fingerprint": None if variant_fingerprint is None else str(variant_fingerprint),
            "ring": str(getattr(ring, "name", ring)), "migrate_bits": int(bits), "head_fold": bool(head),
            "local_qkv0": bool(local_qkv0)}


def _safe_globals() -> list[Any]:
    from pgw.modelpack.fused2_weights import F2Linear, Fused2Weights

    out: list[Any] = [F2Linear, Fused2Weights]
    from pgw.engine.fused_parallel import HybridWeights
    from pgw.modelpack.variant import ModelVariant

    out += [HybridWeights, ModelVariant]
    return out


def build_gateway_tables(pack: Any, config: Any, ring: Any, out: str | os.PathLike[str]) -> dict[str, Any]:
    """Derive the gateway's fused2 tables from the verified ``pack`` exactly as the gateway does
    (:func:`pgw.gateway.fused2.load_fused2_weights` + :func:`gateway_tables`) and write them to ``out``.
    Returns ``{"sha256", "bytes", "lane_fingerprint", **header}``: the digest is what a gateway pins."""
    from pgw.engine.fused2_masks import gateway_tables
    from pgw.gateway.fused2 import load_fused2_weights
    from pgw.service.fused2_lane import fused2_fingerprint

    w = load_fused2_weights(pack, config)
    lane_fp = fused2_fingerprint(w, ring)
    local_qkv0 = bool(getattr(config, "fused2_local_qkv0", False))
    tab = gateway_tables(w, keep_qkv0=local_qkv0)
    variant = getattr(w, "variant", None)
    hdr = tables_header(base_fingerprint=str(pack.fingerprint),
                        variant_fingerprint=None if variant is None else variant.fingerprint, ring=ring,
                        bits=int(getattr(config, "fused2_migrate_bits", 8)), head=w.head is not None,
                        local_qkv0=local_qkv0)
    if getattr(tab, "surrogate", None) is not None:  # the fit's float inputs: folded into the tables already
        tab.surrogate = None
    if local_qkv0:  # the kept matrix must be a plain contiguous copy (no view of the full pack's storage)
        _own_qkv0(tab)
    buf = io.BytesIO()
    torch.save({"header": hdr, "lane_fingerprint": lane_fp, "tables": tab}, buf)
    data = buf.getvalue()
    p = Path(out)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "lane_fingerprint": lane_fp, **hdr}


def _own_qkv0(tab: Any) -> None:
    import dataclasses

    for part in ("qkv", "second"):
        lins = getattr(tab, part, None)
        if isinstance(lins, list) and lins:
            lins[0] = dataclasses.replace(lins[0], w8=lins[0].w8.clone().contiguous())


def load_gateway_tables(path: str | os.PathLike[str], *, sha256: str, expected: dict[str, Any]) -> tuple[Any, str]:
    """``(tables, lane_fingerprint)`` from a file whose SHA-256 is ``sha256`` and whose header equals ``expected``
    (:func:`tables_header`). Raises :class:`ConfigError` otherwise (nothing is unpickled before the digest
    matched)."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ConfigError(f"fused2 gateway tables {p} unreadable ({type(exc).__name__})") from exc
    want = str(sha256).strip().lower()
    got = hashlib.sha256(data).hexdigest()
    if len(want) != 64 or got != want:
        raise ConfigError("fused2 gateway tables: SHA-256 differs from the pinned digest (refused)",
                          details={"path": str(p), "expected": want, "actual": got})
    with torch.serialization.safe_globals(_safe_globals()):
        blob = torch.load(io.BytesIO(data), weights_only=True)
    hdr = blob.get("header") if isinstance(blob, dict) else None
    if hdr != expected:
        raise ConfigError("fused2 gateway tables were built for another configuration (refused)",
                          details={"file": hdr, "expected": expected})
    lane_fp = str(blob["lane_fingerprint"])
    tab = blob["tables"]
    if int(tab.num_layers) <= 0:
        raise ConfigError("fused2 gateway tables: no layers")
    return tab, lane_fp
