"""Mistral checkpoints are Llama packs (``pgw.modelpack.mistral``): Mistral Small 3 (``mistral``) and the text tower
of Mistral Small 3.1 / 3.2 / Magistral (``mistral3``), checked on tiny random checkpoints.

The engine's int8 reference matches Hugging Face's ``MistralForCausalLM`` (explicit ``head_dim`` != hidden / heads,
as the 24B models have), fused2 masked == plain bit for bit, the ``mistral3`` layouts (original and transformers 5)
give the same pack as the plain decoder, and sliding windows shorter than the context or FP8 weights are refused.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core.errors import ConfigError
from pgw.core.ring import RingParams
from pgw.core.types import ModelArch
from pgw.engine import InMemoryPack, PlainBackend, TransformerModel
from pgw.engine.fused2 import (
    Fused2MaskedBackend,
    Fused2MaskSource,
    Fused2PlainBackend,
    Fused2Provider,
    Fused2Weights,
    enable_fused2,
    migration_multipliers,
)
from pgw.modelpack.arch import arch_config_from_hf
from tests.engine.conftest import dequantize_into_hf

RING = RingParams(56, 12, 53)


def _save_mistral(out: Path, seed: int = 31, **overrides: Any) -> Path:
    from transformers import MistralConfig, MistralForCausalLM

    from tests.conftest import TINY_ARCH, _save_byte_tokenizer

    torch.manual_seed(seed)
    kw = {**TINY_ARCH, "head_dim": 24, "sliding_window": None, "tie_word_embeddings": False,
          "num_hidden_layers": 3, **overrides}
    model = MistralForCausalLM(MistralConfig(**kw))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    model.eval().save_pretrained(out, safe_serialization=True)
    _save_byte_tokenizer(out)
    return out


@pytest.fixture(scope="module")
def mdir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _save_mistral(tmp_path_factory.mktemp("mistral"))


@pytest.fixture(scope="module")
def mpack(mdir: Path) -> InMemoryPack:
    return InMemoryPack.from_hf(mdir, name="tiny-mistral")


def test_mistral_is_a_llama_pack(mdir: Path, mpack: InMemoryPack) -> None:
    from transformers import AutoModelForCausalLM

    a = mpack.arch
    assert a.arch == ModelArch.LLAMA and a.head_dim == 24 and not a.tie_word_embeddings
    assert arch_config_from_hf(json.loads((mdir / "config.json").read_text())) == a
    hf = dequantize_into_hf(AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(), mpack)
    ids = torch.arange(1, 13)
    with torch.no_grad():
        want = hf(ids[None]).logits[0]
    m = TransformerModel(mpack, PlainBackend(mpack, RingParams(48, 12, 45)))
    got = m.forward(ids, m.new_cache(16), all_logits=True)
    assert float((got - want).abs().max()) < 2e-2 * float(want.abs().max())
    assert float((got.argmax(-1) == want.argmax(-1)).float().mean()) >= 0.9


def test_mistral_fused2_masked_equals_plain(mpack: InMemoryPack) -> None:
    w = Fused2Weights(mpack, None, multipliers=migration_multipliers(mpack, 8, head=True), head=True)
    outs = []
    for be in (Fused2PlainBackend(RING), Fused2MaskedBackend(RING, Fused2Provider(w, RING.k), Fused2MaskSource(w, RING))):
        m = TransformerModel(mpack, be)  # type: ignore[arg-type]
        enable_fused2(m, w, RING, head_fold=True)
        c = m.new_cache(16)
        o = [m.forward(torch.arange(1, 7), c, all_logits=True)]
        o += [m.forward(torch.tensor([int(o[-1].reshape(-1, m.vocab_size)[-1].argmax())]), c) for _ in range(3)]
        outs.append(o)
        assert m._trip_plan() == (2 * 3 + 1, False)
    for a, b in zip(*outs, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("layout", ["language_model.model.", "model.language_model."])
def test_mistral3_text_tower(mdir: Path, mpack: InMemoryPack, tmp_path: Path, layout: str) -> None:
    from safetensors.torch import load_file, save_file

    from pgw.modelpack import ModelPack
    from pgw.modelpack.packer import pack_checkpoint

    text = json.loads((mdir / "config.json").read_text())
    cfg = {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"], "text_config": text,
           "vision_config": {"model_type": "pixtral", "hidden_size": 8}, "tie_word_embeddings": False}
    sd = load_file(str(mdir / "model.safetensors"))
    head = "language_model.lm_head.weight" if layout.startswith("language_model") else "lm_head.weight"
    wrapped = {(head if k == "lm_head.weight" else layout + k[len("model."):]): v for k, v in sd.items()}
    wrapped["model.vision_tower.patch_conv.weight"] = torch.zeros(8, 3, 2, 2)  # never read
    wrapped["model.multi_modal_projector.linear_1.weight"] = torch.zeros(4, 8)
    d = tmp_path / "m3"
    d.mkdir()
    save_file(wrapped, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg))
    p3 = InMemoryPack.from_hf(d, name="tiny-mistral")
    assert p3.arch == mpack.arch and p3.fingerprint == mpack.fingerprint
    man = pack_checkpoint(d, tmp_path / "pack", name="tiny-m3", plain_dtype="float32")
    assert man.arch == mpack.arch
    disk = ModelPack.open(tmp_path / "pack")
    for name in ("embed_tokens", "lm_head", "layers.2.post_attn_norm"):
        assert torch.equal(disk.load_plain(name, dtype=torch.float32), mpack.load_plain(name, dtype=torch.float32))


def test_ministral3_text_tower_is_llama_within_its_original_context(tmp_path: Path) -> None:
    """Ministral 3 (yarn RoPE + Llama-4 query scaling): below the original context the scale is 1, so the pack is a
    Llama pack capped at that context and matches HF there."""
    from transformers import AutoModelForCausalLM, Ministral3Config, Ministral3ForCausalLM

    from tests.conftest import TINY_ARCH, _save_byte_tokenizer

    torch.manual_seed(37)
    rope = {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0, "original_max_position_embeddings": 64,
            "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1}
    kw = {k: v for k, v in TINY_ARCH.items() if k != "rope_theta"}
    model = Ministral3ForCausalLM(Ministral3Config(**{**kw, "head_dim": 24, "num_hidden_layers": 2,
                                                      "tie_word_embeddings": False, "rope_parameters": rope}))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    model.eval().save_pretrained(tmp_path, safe_serialization=True)
    _save_byte_tokenizer(tmp_path)
    pack = InMemoryPack.from_hf(tmp_path, name="tiny-ministral3")
    a = pack.arch
    assert a.arch == ModelArch.LLAMA and a.max_position_embeddings == 64
    assert a.rope_scaling is not None and a.rope_scaling["rope_type"] == "yarn"
    assert "llama_4_scaling_beta" not in a.rope_scaling
    hf = dequantize_into_hf(AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval(), pack)
    ids = torch.arange(1, 40)
    with torch.no_grad():
        want = hf(ids[None]).logits[0]
    m = TransformerModel(pack, PlainBackend(pack, RingParams(48, 12, 45)))
    got = m.forward(ids, m.new_cache(64), all_logits=True)
    assert float((got - want).abs().max()) < 2e-2 * float(want.abs().max())


def test_mistral_refusals() -> None:
    base = {"model_type": "mistral", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 300, "hidden_act": "silu",
            "max_position_embeddings": 4096}
    assert arch_config_from_hf({**base, "sliding_window": 4096}).arch == ModelArch.LLAMA  # never masks a key
    with pytest.raises(ConfigError, match="sliding window"):
        arch_config_from_hf({**base, "sliding_window": 1024})
    with pytest.raises(ConfigError, match="FP8"):
        arch_config_from_hf({**base, "quantization_config": {"quant_method": "fp8"}})
    with pytest.raises(ConfigError, match="text tower"):
        arch_config_from_hf({"model_type": "mistral3", "text_config": {**base, "model_type": "pixtral"}})
