"""Closed-form parallel-conversion tables ("surrogates"): which layers run as one-trip parallel blocks, and the
refit matrices those layers use (opt-in research format; nothing reads it by default).

A sequential layer's MLP reads ``n2(h + a)``; a converted layer's MLP reads only the layer input ``h``, which the
provider holds masked at the start of the trip, so attention and MLP share one trip
(:mod:`pgw.engine.fused_parallel`). The converted layer's ``gate_up`` is a refit matrix ``G`` acting on
``[h / rms(h); 1]`` (norm gain folded in; the last column a bias), fit by ridge regression to the sequential
pre-activations ``W_gu n2(h + a)`` on calibration activations; optionally ``down`` is refit as well (``W_down'``),
to the teacher's next residual. Both are ordinary public weights of a *new pinned model* computed exactly; only its
quality differs from the checkpoint (``research/reviews/parallel-conversion.md``; fit by
``benchmarks/parallel_surrogate.py``).

On disk: ``<dir>/surrogate.json`` (the manifest) and ``<dir>/surrogate.safetensors`` (float32 tensors
``layers.<i>.gate_up``, ``layers.<i>.gate_up_bias``, ``layers.<i>.down``). Manifest fields:

* ``format``: ``"pgw-parallel-surrogate-v1"``;
* ``base_fingerprint``: the pack this was fit on (checked against the pack at load, fail closed);
* ``num_layers``, ``parallel``: the converted layers (sorted, unique, in range); ``stale``: the converted
  layers of form ``T`` (stale attention); ``stale_past``: ``"stale"`` (form ``T``: earlier positions' k, v of
  the stale attention from ``h_(l-1)`` too; pass-independent) or ``"exact"`` (form ``S``: earlier *passes'* k, v
  exact from the real KV cache, earlier rows of the same pass stale; a one-row decode pass is exactly ``S``; the
  logits then depend on how tokens are split into passes, so the client must fix that split, e.g. prompt in one
  pass and one generated token per pass);
* ``form``: the fit (``"G"``, ``"GD"``, ...; informational), ``calibration``: free-form provenance;
* ``tensors``: ``{name: {"shape": [...], "sha256": hex}}`` over the float32 bytes (checked at load);
* ``fingerprint``: SHA-256 over the canonical manifest without it (enters the weight set's fingerprint, so a lane
  fingerprint changes with the surrogate).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from pgw.core.errors import ConfigError

__all__ = ["FORMAT", "LayerSurrogate", "ParallelSurrogate", "load_surrogate", "save_surrogate"]

FORMAT = "pgw-parallel-surrogate-v1"


@dataclass
class LayerSurrogate:
    """One layer's tables: ``gate_up`` float (2I, d) on ``h / rms(h)``; ``gate_up_bias`` (2I) or None; ``down``
    float (d, I) or None (None: the checkpoint's down). ``stale`` (form ``T``): the converted layer's MLP reads
    ``n2(h + W_o Attn(n1(h_prev)))``, the layer's own attention evaluated on the previous layer's input, with the
    checkpoint's gate_up (``gate_up`` must be None). A layer that is not converted may carry only ``down``."""

    gate_up: torch.Tensor | None = None
    gate_up_bias: torch.Tensor | None = None
    down: torch.Tensor | None = None
    stale: bool = False


@dataclass
class ParallelSurrogate:
    num_layers: int
    parallel: list[int]
    layers: dict[int, LayerSurrogate] = field(default_factory=dict)
    form: str = ""
    base_fingerprint: str = ""
    calibration: dict[str, Any] = field(default_factory=dict)
    stale_past: str = "stale"

    def __post_init__(self) -> None:
        p = sorted({int(i) for i in self.parallel})
        if p != sorted(int(i) for i in self.parallel) or any(i < 0 or i >= self.num_layers for i in p):
            raise ConfigError("parallel surrogate: converted layers must be unique and in range")
        self.parallel = p
        if self.stale_past not in ("stale", "exact"):
            raise ConfigError("parallel surrogate: stale_past must be 'stale' or 'exact'")
        for i, ls in self.layers.items():
            if not 0 <= int(i) < self.num_layers:
                raise ConfigError("parallel surrogate: tables for a layer out of range")
            if int(i) not in p and (ls.gate_up is not None or ls.gate_up_bias is not None or ls.stale):
                raise ConfigError("parallel surrogate: a layer that is not converted may only refit down")
            if ls.stale and (int(i) == 0 or ls.gate_up is not None):
                raise ConfigError("parallel surrogate: a stale-attention layer must be >= 1 and keep its gate_up")

    def tensors(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for i in sorted(self.layers):
            ls = self.layers[i]
            for name in ("gate_up", "gate_up_bias", "down"):
                t = getattr(ls, name)
                if t is not None:
                    out[f"layers.{i}.{name}"] = t.detach().to(torch.float32).contiguous()
        return out

    def manifest(self) -> dict[str, Any]:
        tens = {k: {"shape": list(v.shape), "sha256": hashlib.sha256(v.numpy().tobytes()).hexdigest()}
                for k, v in self.tensors().items()}
        m = {"format": FORMAT, "base_fingerprint": self.base_fingerprint, "num_layers": int(self.num_layers),
             "parallel": list(self.parallel), "stale": sorted(int(i) for i, ls in self.layers.items() if ls.stale),
             "stale_past": self.stale_past, "form": self.form, "calibration": self.calibration, "tensors": tens}
        m["fingerprint"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
        return m

    @property
    def fingerprint(self) -> str:
        return str(self.manifest()["fingerprint"])

    def check_shapes(self, d: int, inter: int) -> None:
        for i, ls in self.layers.items():
            if ls.gate_up is not None and tuple(ls.gate_up.shape) != (2 * inter, d):
                raise ConfigError(f"parallel surrogate: layer {i} gate_up must be ({2 * inter}, {d})")
            if ls.gate_up_bias is not None and tuple(ls.gate_up_bias.shape) != (2 * inter,):
                raise ConfigError(f"parallel surrogate: layer {i} gate_up_bias must be ({2 * inter},)")
            if ls.down is not None and tuple(ls.down.shape) != (d, inter):
                raise ConfigError(f"parallel surrogate: layer {i} down must be ({d}, {inter})")
            for t in (ls.gate_up, ls.gate_up_bias, ls.down):
                if t is not None and not bool(torch.isfinite(t).all()):
                    raise ConfigError(f"parallel surrogate: layer {i} has non-finite values")


def save_surrogate(path: str | Path, s: ParallelSurrogate) -> dict[str, Any]:
    from safetensors.torch import save_file

    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    tens = s.tensors()
    save_file(tens, str(root / "surrogate.safetensors"))
    m = s.manifest()
    (root / "surrogate.json").write_text(json.dumps(m, indent=1, sort_keys=True))
    return m


def load_surrogate(path: str | Path, *, base_fingerprint: str | None = None) -> ParallelSurrogate:
    """Load and verify (format, tensor hashes and shapes, manifest fingerprint, optionally the base pack)."""
    from safetensors.torch import load_file

    root = Path(path)
    m = json.loads((root / "surrogate.json").read_text())
    if m.get("format") != FORMAT:
        raise ConfigError(f"parallel surrogate: unknown format {m.get('format')!r}")
    body = {k: v for k, v in m.items() if k != "fingerprint"}
    if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != m.get("fingerprint"):
        raise ConfigError("parallel surrogate: manifest fingerprint mismatch")
    if base_fingerprint is not None and m.get("base_fingerprint") != base_fingerprint:
        raise ConfigError("parallel surrogate: fit on a different pack")
    tens = load_file(str(root / "surrogate.safetensors"))
    if set(tens) != set(m["tensors"]):
        raise ConfigError("parallel surrogate: tensor set differs from the manifest")
    layers: dict[int, LayerSurrogate] = {}
    for k, t in tens.items():
        meta = m["tensors"][k]
        if list(t.shape) != meta["shape"] or hashlib.sha256(t.numpy().tobytes()).hexdigest() != meta["sha256"]:
            raise ConfigError(f"parallel surrogate: tensor {k} does not match the manifest")
        _, i, name = k.split(".", 2)
        setattr(layers.setdefault(int(i), LayerSurrogate()), name, t)
    for i in m.get("stale", []):
        layers.setdefault(int(i), LayerSurrogate()).stale = True
    s = ParallelSurrogate(int(m["num_layers"]), list(m["parallel"]), layers, str(m.get("form", "")),
                          str(m.get("base_fingerprint", "")), dict(m.get("calibration", {})),
                          str(m.get("stale_past", "stale")))
    if s.fingerprint != m["fingerprint"]:
        raise ConfigError("parallel surrogate: tensors do not reproduce the manifest fingerprint")
    return s


def from_tables(num_layers: int, parallel: Sequence[int], tables: Mapping[int, Mapping[str, Any]], *,
                form: str = "", base_fingerprint: str = "", calibration: Mapping[str, Any] | None = None,
                stale_past: str = "stale") -> ParallelSurrogate:
    """Build from ``{layer: {"G": (2I, d + 1) [h/rms; 1] weights or None, "down": (d, I) or None, "stale": bool}}``
    (the research script's tensors): the last column of ``G`` is the bias."""
    layers = {}
    for i, t in tables.items():
        G = t.get("G")
        layers[int(i)] = LayerSurrogate(None if G is None else G[:, :-1].float(),
                                        None if G is None else G[:, -1].float(),
                                        None if t.get("down") is None else t["down"].float(), bool(t.get("stale")))
    return ParallelSurrogate(int(num_layers), list(parallel), layers, form, base_fingerprint, dict(calibration or {}),
                             stale_past)
