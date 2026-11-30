"""The fused2 head-fold gateway reads its pack through :class:`pgw.gateway.fused2.NoFloatHeadPack`: the untied float
LM head is never loaded (the folded head returns every logit) and a bfloat16 embedding table stays memory-mapped
(rows widened exactly on lookup). Logits are bit-identical to the model built on the pack itself, with less private
memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.core.ring import RingParams
from pgw.engine import SequenceInput, TransformerModel
from pgw.engine.fused2 import Fused2PlainBackend, Fused2Weights, enable_fused2, migration_multipliers
from pgw.gateway.fused2 import NoFloatHeadPack

RING = RingParams(56, 12, 53)


@pytest.fixture(scope="module")
def bf16_untied_pack(tmp_path_factory: pytest.TempPathFactory) -> Any:
    from safetensors.torch import load_file, save_file

    from pgw.modelpack import ModelPack, pack_checkpoint
    from tests.engine.conftest import save_tiny_variant

    root = tmp_path_factory.mktemp("bf16pack")
    hf = save_tiny_variant(root / "hf", "qwen2", 13, tie_word_embeddings=False)
    for f in Path(hf).glob("*.safetensors"):  # a bfloat16 checkpoint, as the shipped models are
        t = load_file(str(f))
        save_file({k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in t.items()}, str(f),
                  metadata={"format": "pt"})
    pack_checkpoint(hf, root / "pack", name="tiny-bf16")
    p = ModelPack.open(root / "pack")
    assert p.manifest.tensors["embed_tokens"].dtype == "bfloat16" and not p.arch.tie_word_embeddings
    return p


def _run(m: TransformerModel) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(3)
    c = m.new_cache(32)
    out = list(m.forward_batch([SequenceInput(torch.randint(0, m.vocab_size, (5,), generator=g), c,
                                              all_logits=True)]))
    lg = out[-1][-1]
    for _ in range(3):
        lg = m.forward([int(lg.argmax())], c)
        out.append(lg)
    return out


def test_head_fold_pack_is_bit_identical_and_lighter(bf16_untied_pack: Any) -> None:
    pack = bf16_untied_pack
    w = Fused2Weights(pack, multipliers=migration_multipliers(pack, 8, head=True), head=True)

    def model(p: Any) -> TransformerModel:
        m = TransformerModel(p, Fused2PlainBackend(RING))
        enable_fused2(m, w, RING, head_fold=True, local_qkv0=True)
        return m

    ref, light = model(pack), model(NoFloatHeadPack(pack))
    assert all(torch.equal(a, b) for a, b in zip(_run(ref), _run(light), strict=True))
    assert light._head.numel() == 0 < ref._head.numel()  # the float head is not loaded
    assert light.embed_tokens.dtype == torch.bfloat16 and ref.embed_tokens.dtype == torch.float32
    # everything else is the base pack's
    wrapped = NoFloatHeadPack(pack)
    assert wrapped.fingerprint == pack.fingerprint and wrapped.linear_specs() == pack.linear_specs()
    assert torch.equal(wrapped.load_plain("final_norm"), pack.load_plain("final_norm"))
