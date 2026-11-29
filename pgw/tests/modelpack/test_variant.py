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
