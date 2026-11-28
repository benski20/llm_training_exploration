"""Cohere checkpoints (``cohere``: Command R / Aya Expanse; ``cohere2``: Command R7B / Command A / Tiny Aya) as packs.

These models are **parallel-native**: every layer is ``h + attn(LN(h)) + mlp(LN(h))`` with one LayerNorm per layer,
so the mixed fused schedule runs every layer as a parallel block, ``L + 1`` round trips per pass with the head
folded (:mod:`pgw.engine.fused_mixed`), without any conversion. Opt-in: nothing changes for other architectures.

What the engine needs, and where it is done (verified against ``transformers`` ``modeling_cohere.py`` /
``modeling_cohere2.py``):

* **One norm, read by both branches.** The pack stores the layer's ``input_layernorm`` gain twice, as
  ``layers.{i}.input_norm`` and ``layers.{i}.post_attn_norm`` (the parallel path folds ``n1`` into ``qkv`` and ``n2``
  into ``gate_up``; here they are the same gain). ``arch.parallel_layers`` is every layer, pinned by the fingerprint,
  so the pack is refused by every schedule that would run it as sequential blocks.
* **LayerNorm, mean-centred, no bias** (``CohereLayerNorm``): ``g * (x - mean x) / sqrt(var x + eps)``. Centring is
  linear, so the engine folds ``C = I - 11^T / d`` into the following linear next to the gain (public weights) and
  the client divides by the standard deviation instead of the RMS (:mod:`pgw.engine.fused_mixed`).
  ``ArchConfig.rms_norm_eps`` holds ``layer_norm_eps``.
* **Interleaved RoPE** (``rotate_half`` on even / odd pairs, frequencies ``repeat_interleave``-d): the pack permutes
  the rows of every q and k head to the half-split layout (``[0, 2, 4, ..., 1, 3, 5, ...]``), so the engine's
  Llama-style RoPE gives the same rotated vectors up to that permutation, shared by q and k: identical scores.
  ``v`` is not permuted.
* **Logit scale** (``logits * logit_scale``): folded into the final norm's gain (``E (s g . x) = s E (g . x)``), so
  every path that reads the final norm gets it, and a tied head stays tied.
* **cohere2 only**: layers with ``sliding_attention`` attend to the last ``sliding_window`` keys (their own position
  included) with RoPE; ``full_attention`` layers attend to every key with no positional encoding (NoPE):
  ``arch.sliding_window`` / ``sliding_layers`` / ``nope_layers``, client-side attention work only (no trip).

Refused (fail closed): ``use_qk_norm`` (Command R+; per-head LayerNorm of q / k), linear biases, a ``rotary_pct`` /
``partial_rotary_factor`` below 1, a non-SiLU MLP.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch

from pgw.core.errors import ConfigError

__all__ = [
    "CohereSource",
    "adapt_cohere_state_dict",
    "check_cohere_config",
    "cohere_arch_fields",
    "cohere_layer_types",
    "interleave_perm",
    "logit_scale_of",
]


def _cfg(config: Any) -> dict[str, Any]:
    return dict(config.to_dict() if hasattr(config, "to_dict") else config)


def check_cohere_config(config: Mapping[str, Any] | Any) -> None:
    """Raise :class:`ConfigError` for Cohere features the engine does not compute."""
    c = _cfg(config)
    if c.get("use_qk_norm"):
        raise ConfigError("Cohere checkpoints with use_qk_norm=true (Command R+) are not supported")
    if c.get("attention_bias") or c.get("mlp_bias"):
        raise ConfigError("Cohere checkpoints with attention / MLP biases are not supported")
    for k in ("rotary_pct", "partial_rotary_factor"):
        if c.get(k) not in (None, 1, 1.0):
            raise ConfigError(f"Cohere checkpoints with {k}={c.get(k)} (partial rotary) are not supported")
    pe = c.get("position_embedding_type")
    if pe not in (None, "rope_gptj"):
        raise ConfigError(f"Cohere position_embedding_type {pe!r} is not supported (only rope_gptj)")
    if c.get("order_of_interleaved_layers") not in (None, "local_attn_first"):
        raise ConfigError("Cohere2 order_of_interleaved_layers other than local_attn_first is not supported")


def cohere_layer_types(config: Mapping[str, Any] | Any, num_layers: int) -> list[str]:
    """cohere2's per-layer ``sliding_attention`` / ``full_attention`` (``layer_types``, or the HF default from
    ``sliding_window_pattern``: layer ``i`` slides unless ``(i + 1) % pattern == 0``); ``cohere``: all full."""
    c = _cfg(config)
    if str(c.get("model_type")) != "cohere2":
        return ["full_attention"] * num_layers
    lt = c.get("layer_types")
    if lt is None:
        pat = int(c.get("sliding_window_pattern", 4) or 4)
        lt = ["sliding_attention" if (i + 1) % pat else "full_attention" for i in range(num_layers)]
    lt = [str(x) for x in lt]
    if len(lt) != num_layers or set(lt) - {"sliding_attention", "full_attention"}:
        raise ConfigError(f"cohere2 layer_types must be {num_layers} of sliding_attention / full_attention")
    return lt


def cohere_arch_fields(config: Mapping[str, Any] | Any, num_layers: int) -> dict[str, Any]:
    """The :class:`~pgw.modelpack.manifest.ArchConfig` fields a Cohere checkpoint adds: every layer parallel and,
    for cohere2, the sliding-window / NoPE layer sets."""
    c = _cfg(config)
    out: dict[str, Any] = {"parallel_layers": tuple(range(num_layers))}
    if str(c.get("model_type")) == "cohere2":
        lt = cohere_layer_types(c, num_layers)
        sliding = tuple(i for i, t in enumerate(lt) if t == "sliding_attention")
        if sliding:
            w = c.get("sliding_window")
            if not w:
                raise ConfigError("cohere2 sliding layers without sliding_window")
            out["sliding_window"] = int(w)
            out["sliding_layers"] = sliding
        nope = tuple(i for i, t in enumerate(lt) if t == "full_attention")
        if nope:
            out["nope_layers"] = nope  # HF Cohere2Attention applies RoPE on sliding layers only
    return out


def logit_scale_of(config: Mapping[str, Any] | Any) -> float:
    """``logit_scale`` (HF default 0.0625 when the config omits it)."""
    v = _cfg(config).get("logit_scale")
    return 0.0625 if v is None else float(v)


def interleave_perm(head_dim: int) -> torch.Tensor:
    """Row order that turns an interleaved-RoPE head (pairs ``(2j, 2j + 1)``) into the half-split layout (pairs
    ``(j, j + hd / 2)``): ``[0, 2, ..., hd - 2, 1, 3, ..., hd - 1]``."""
    if head_dim % 2:
        raise ConfigError(f"head_dim {head_dim} must be even for RoPE")
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def _heads(config: Mapping[str, Any]) -> tuple[int, int, int]:
    heads = int(config["num_attention_heads"])
    kv = int(config.get("num_key_value_heads") or heads)
    hd = int(config.get("head_dim") or int(config["hidden_size"]) // heads)
    return heads, kv, hd


def _permute_heads(w: torch.Tensor, heads: int, hd: int) -> torch.Tensor:
    if w.shape[0] != heads * hd:
        raise ConfigError(f"q/k projection has {w.shape[0]} rows, expected {heads} x {hd}")
    perm = interleave_perm(hd)
    return w.reshape(heads, hd, *w.shape[1:])[:, perm].reshape(w.shape).contiguous()


class _Plan:
    """HF Cohere name -> how the Llama-layout tensor is made from it."""

    def __init__(self, config: Mapping[str, Any] | Any, keys: set[str]):
        c = _cfg(config)
        check_cohere_config(c)
        self.heads, self.kv, self.hd = _heads(c)
        self.scale = logit_scale_of(c)
        self.layers = int(c["num_hidden_layers"])
        self.src_keys = keys

    def keys(self) -> set[str]:
        out = set(self.src_keys)
        for i in range(self.layers):
            if f"model.layers.{i}.input_layernorm.weight" in self.src_keys:
                out.add(f"model.layers.{i}.post_attention_layernorm.weight")
        return out

    def source_name(self, name: str) -> str:
        if name.endswith(".post_attention_layernorm.weight") and name not in self.src_keys:
            return name.replace(".post_attention_layernorm.", ".input_layernorm.")
        return name

    def transform(self, name: str, t: torch.Tensor) -> torch.Tensor:
        if name.endswith(".self_attn.q_proj.weight"):
            return _permute_heads(t, self.heads, self.hd)
        if name.endswith(".self_attn.k_proj.weight"):
            return _permute_heads(t, self.kv, self.hd)
        if name == "model.norm.weight":
            return (t.to(torch.float32) * self.scale).to(torch.float32)
        return t


class CohereSource:
    """A :class:`pgw.modelpack.packer.TensorSource` over a Cohere checkpoint that serves the Llama layout the packer
    reads (permuted q / k heads, the final norm times ``logit_scale``, ``post_attention_layernorm`` = the layer's
    ``input_layernorm``)."""

    def __init__(self, inner: Any, config: Mapping[str, Any] | Any):
        self._inner = inner
        self._plan = _Plan(config, set(inner.keys()))

    def keys(self) -> set[str]:
        return self._plan.keys()

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._inner.shape(self._plan.source_name(name)))

    def dtype(self, name: str) -> torch.dtype:
        if name == "model.norm.weight":
            return torch.float32
        return cast(torch.dtype, self._inner.dtype(self._plan.source_name(name)))

    def get(self, name: str) -> torch.Tensor:
        return self._plan.transform(name, self._inner.get(self._plan.source_name(name)))

    def close(self) -> None:
        close: Callable[[], None] | None = getattr(self._inner, "close", None)
        if close is not None:
            close()


def adapt_cohere_state_dict(state_dict: Mapping[str, torch.Tensor], config: Mapping[str, Any] | Any
                            ) -> dict[str, torch.Tensor]:
    """The Llama-layout state dict of a Cohere checkpoint (see :class:`CohereSource`); other tensors as given."""
    plan = _Plan(config, set(state_dict))
    return {k: plan.transform(k, state_dict[plan.source_name(k)]) for k in plan.keys()}
