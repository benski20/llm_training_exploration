"""Model variant directories (``pgw.modelpack.variant``): the fingerprint binds the base pack and the tables, the
loader fails closed on any change, and the variant's lane entry is distinct from the base's."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from pgw.core.errors import ConfigError, IntegrityError
from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
from pgw.modelpack.variant import load_variant, read_variant_manifest, variant_fingerprint, write_variant

BASE = "ab" * 32


def _sur(base: str = BASE) -> ParallelSurrogate:
    g = torch.Generator().manual_seed(0)
    return ParallelSurrogate(4, [1, 2], {1: LayerSurrogate(None, None, torch.randn(8, 16, generator=g), stale=True),
                                         2: LayerSurrogate(None, None, torch.randn(8, 16, generator=g), stale=True)},
                             form="TD", base_fingerprint=base)


def test_write_load_and_bindings(tmp_path: Path) -> None:
    v = write_variant(tmp_path / "v", _sur(), name="m-fast", base_model="m", quality={"chat_top1": 0.96})
    assert v.fingerprint == variant_fingerprint(BASE, v.surrogate_fingerprint)
    assert v.fingerprint not in (BASE, v.surrogate_fingerprint)
    assert v.trips == 4 + 2 and v.base_trips == 8 and v.stale == (1, 2)
    v2, s = load_variant(tmp_path / "v", base_fingerprint=BASE, expected_fingerprint=v.fingerprint)
    assert v2 == v and s.fingerprint == v.surrogate_fingerprint
    with pytest.raises(IntegrityError):
        load_variant(tmp_path / "v", base_fingerprint="cd" * 32)
    with pytest.raises(IntegrityError):
        load_variant(tmp_path / "v", expected_fingerprint="ef" * 32)
    # another base pack gives another variant fingerprint (never the same model)
    w = write_variant(tmp_path / "w", _sur("cd" * 32), name="m-fast", base_model="m")
    assert w.fingerprint != v.fingerprint


def test_tampered_directory_refused(tmp_path: Path) -> None:
    d = tmp_path / "v"
    write_variant(d, _sur(), name="m-fast", base_model="m")
    m = json.loads((d / "variant.json").read_text())
    m["base_fingerprint"] = "cd" * 32  # rebinding to another base without a new fingerprint
    (d / "variant.json").write_text(json.dumps(m))
    with pytest.raises(IntegrityError):
        read_variant_manifest(d)
    d2 = tmp_path / "v2"
    write_variant(d2, _sur(), name="m-fast", base_model="m")
    raw = bytearray((d2 / "surrogate.safetensors").read_bytes())
    raw[-1] ^= 1
    (d2 / "surrogate.safetensors").write_bytes(bytes(raw))
    with pytest.raises(ConfigError):
        load_variant(d2)
    with pytest.raises(ConfigError):
        write_variant(tmp_path / "x", _sur(), name="m", base_model="m")  # a variant never takes its base's name


def test_compact_tables_round_trip(tmp_path: Path) -> None:
    """The compact float16 transport form rebuilds the exact float32 tables (verified in full); tables that are not
    exactly float16 are refused."""
    from pgw.modelpack.variant import compact_tables, expand_variant

    s = _sur()
    for t in s.layers.values():
        t.down = t.down.half().float()  # fitted tables are float16 values
    v = write_variant(tmp_path / "v", s, name="m-fast", base_model="m")
    compact_tables(tmp_path / "v", tmp_path / "t.f16.safetensors")
    v2, _ = expand_variant(tmp_path / "v", tmp_path / "t.f16.safetensors", tmp_path / "out", base_fingerprint=BASE,
                           expected_fingerprint=v.fingerprint)
    assert v2 == v
    assert (tmp_path / "out" / "surrogate.safetensors").read_bytes() == (tmp_path / "v" /
                                                                         "surrogate.safetensors").read_bytes()
    write_variant(tmp_path / "w", _sur(), name="m-fast", base_model="m")
    with pytest.raises(ConfigError, match="float16"):
        compact_tables(tmp_path / "w", tmp_path / "w.f16.safetensors")


def test_shipped_7b_variant_manifest_matches_the_pin() -> None:
    """The committed 7B variant manifests (deploy/variants; the tables travel compact and are rebuilt and verified on
    the provider) carry the pinned fingerprint, bound to the 7B pack pin, and the measured quality the docs state."""
    from pgw.sdk.options import MODEL_VARIANTS, SUPPORTED_MODELS
    from pgw.sdk.provisioning import PINNED_MODELS

    d = Path(__file__).resolve().parents[2] / "deploy" / "variants" / "qwen2.5-7b-instruct-fast"
    v = read_variant_manifest(d)
    pin, base = PINNED_MODELS[v.name], PINNED_MODELS["qwen2.5-7b-instruct"]
    assert pin.variant_of == v.base_model == MODEL_VARIANTS[v.name] == "qwen2.5-7b-instruct"
    assert pin.fingerprint == v.fingerprint and v.base_fingerprint == base.fingerprint
    assert (pin.hf_repo, pin.revision) == (base.hf_repo, base.revision)
    assert json.loads((d / "surrogate.json").read_text())["fingerprint"] == v.surrogate_fingerprint
    assert v.name in SUPPORTED_MODELS and v.trips == 49 and v.base_trips == 56 and len(v.parallel) == 7
    q = dict(v.quality)
    assert round(q["chat_top1"], 3) == 0.931 and round(q["mmlu"] - q["mmlu_base"], 3) == -0.022
    assert round(q["ppl_rel"], 3) == 0.033
