"""Mistral checkpoints served as Llama packs (opt-in by model type; nothing changes for other checkpoints).

``model_type = "mistral"`` (Mistral Small 3 / 24B-2501, Devstral Small) is the Llama decoder with an explicit
``head_dim`` and an optional sliding window (``MistralForCausalLM``): with no sliding window it is a Llama model, and
the pack records ``arch = "llama"`` (the source repo is in the manifest). ``model_type = "mistral3"`` (Mistral Small
3.1 / 3.2, Magistral Small) wraps that decoder with a vision tower: its ``text_config`` is the decoder's config and
its tensors sit under ``language_model.model.*`` / ``language_model.lm_head`` (the original layout) or
``model.language_model.*`` / ``lm_head`` (transformers 5's); :class:`TextTowerSource` serves them under the Llama
names and the vision tensors are never read. Text-only serving: images are out of scope.

``ministral3`` (Ministral 3 3B / 8B / 14B, text tower of ``mistral3``): Mistral plus a Llama-4 query scale
``1 + beta log(1 + floor(pos / original_max_position_embeddings))``, exactly 1 below the original context, so the pack
serves ``max_position_embeddings = original_max_position_embeddings`` (16384) and the scale never applies.

Refused (fail closed): a sliding window shorter than the context (Ministral-8B-2410's interleaved windows), another
text tower, quantized (FP8) checkpoints (Ministral 3 Instruct ships FP8; its BF16 weights are a separate repo).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import torch

from pgw.core.errors import ConfigError

__all__ = ["TextTowerSource", "adapt_mistral_state_dict", "is_mistral", "llama_config_of_mistral"]


def is_mistral(config: Mapping[str, Any]) -> bool:
    return str(config.get("model_type")) in ("mistral", "mistral3", "ministral3")


def llama_config_of_mistral(config: Mapping[str, Any]) -> dict[str, Any]:
    """The Llama-equivalent HF config of a ``mistral`` / ``mistral3`` config (raises for features Llama lacks)."""
    c = dict(config)
    if c.get("quantization_config"):
        raise ConfigError("quantized Mistral checkpoints (FP8) are not supported; use the BF16 weights")
    if str(c.get("model_type")) == "mistral3":
        text = dict(c.get("text_config") or {})
        tower = str(text.get("model_type", "mistral"))
        if tower not in ("mistral", "ministral3"):
            raise ConfigError(f"mistral3 text tower {tower!r} is not supported (only 'mistral' / 'ministral3')")
        for k in ("bos_token_id", "eos_token_id", "tie_word_embeddings"):
            if k not in text and k in c:
                text[k] = c[k]
        c = {**text, "model_type": tower}
    if str(c.get("model_type")) == "ministral3":
        # Ministral 3: Mistral + Llama-4 query scaling 1 + beta log(1 + floor(pos / orig)): exactly 1 below the
        # original context, so the pack serves that context (yarn's frequencies use its own factor, not the cap)
        rope = dict(c.get("rope_parameters") or c.get("rope_scaling") or {})
        beta = rope.pop("llama_4_scaling_beta", None)
        orig: Any = rope.get("original_max_position_embeddings")
        if beta:
            if not orig:
                raise ConfigError("ministral3 llama_4_scaling_beta without original_max_position_embeddings")
            c["max_position_embeddings"] = min(int(c.get("max_position_embeddings", orig)), int(orig))
        rope.pop("max_position_embeddings", None)
        c["rope_parameters"] = rope
        c.pop("rope_scaling", None)
        c["model_type"] = "mistral"
    win = c.get("sliding_window")
    # a window at least as long as the context never masks a key (keys q - W < k <= q): plain causal attention
    if win and int(win) < int(c.get("max_position_embeddings", 0) or 0):
        raise ConfigError(f"Mistral checkpoints with a sliding window ({win}) shorter than the context are not "
                          "supported")
    if c.get("attention_bias") or c.get("mlp_bias"):
        raise ConfigError("Mistral checkpoints with linear biases are not supported")
    c.pop("sliding_window", None)
    c.pop("layer_types", None)
    c["model_type"] = "llama"
    c.setdefault("tie_word_embeddings", False)  # MistralConfig's default
    return c


_TEXT_PREFIXES = (("model.", ("language_model.model.", "model.language_model.")),
                  ("lm_head.", ("language_model.lm_head.", "lm_head.")))


class _Names:
    def __init__(self, keys: set[str]):
        self.src = keys
        self.map: dict[str, str] = {}
        for k in keys:
            for dst, srcs in _TEXT_PREFIXES:
                for pre in srcs:
                    if k.startswith(pre) and not k.startswith(("model.vision_tower", "model.multi_modal_projector")):
                        self.map.setdefault(dst + k[len(pre):], k)
                        break
        if not any(n.startswith("model.layers.") for n in self.map):
            raise ConfigError("no Mistral text-tower tensors found (expected language_model.model.layers.*)")


class TextTowerSource:
    """A :class:`pgw.modelpack.packer.TensorSource` over a ``mistral3`` checkpoint serving the text tower's tensors
    under the Llama names (``model.*``, ``lm_head.weight``)."""

    def __init__(self, inner: Any):
        self._inner = inner
        self._n = _Names(set(inner.keys()))

    def keys(self) -> set[str]:
        return set(self._n.map)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._inner.shape(self._n.map[name]))

    def dtype(self, name: str) -> torch.dtype:
        return cast(torch.dtype, self._inner.dtype(self._n.map[name]))

    def get(self, name: str) -> torch.Tensor:
        return cast(torch.Tensor, self._inner.get(self._n.map[name]))

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if close is not None:
            close()


def adapt_mistral_state_dict(state_dict: Mapping[str, torch.Tensor], config: Mapping[str, Any]
                             ) -> dict[str, torch.Tensor]:
    """The Llama-named state dict of a ``mistral`` (unchanged) or ``mistral3`` (text tower only) checkpoint."""
    if str(config.get("model_type")) != "mistral3":
        return dict(state_dict)
    n = _Names(set(state_dict))
    return {k: state_dict[v] for k, v in n.map.items()}
