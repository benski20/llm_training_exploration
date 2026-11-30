"""Precomputed spectral norms: a recorded table reproduces the derivation exactly without any SVD."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from pgw.engine import InMemoryPack
from pgw.engine.fused2 import Fused2Weights, migration_multipliers
from pgw.engine.fused_parallel import HybridWeights
from pgw.modelpack import fused2_weights as fw
from pgw.service.fused2_lane import fused2_fingerprint
from tests.engine.test_fused_hybrid import L4, _surrogate

from .conftest import save_tiny_variant

RING = "K56A12C53"


def _no_svd(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("an SVD ran although the table had the value")

    monkeypatch.setattr(torch.linalg, "matrix_norm", boom)


def _same(a: Any, b: Any) -> None:
    assert fused2_fingerprint(a, RING) == fused2_fingerprint(b, RING)
    la, lb = a.all_linears(), b.all_linears()
    assert [x.key for x in la] == [x.key for x in lb]
    for x, y in zip(la, lb, strict=True):
        assert x.sigma == y.sigma and x.wnorm == y.wnorm and torch.equal(x.scale, y.scale)
        assert getattr(x, "sigma_in", None) == getattr(y, "sigma_in", None)


def test_base_weights_from_a_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pack = InMemoryPack.from_hf(save_tiny_variant(tmp_path / "m", "qwen2", 11, num_hidden_layers=L4), name="t4")
    mk = lambda: Fused2Weights(pack, multipliers=migration_multipliers(pack, 8, head=True), head=True)  # noqa: E731
    with fw.record_sigmas() as rec:
        ref = mk()
    assert rec and all(v > 0 for v in rec.values())
    doc = fw.sigma_table_doc(rec, base_fingerprint=str(pack.fingerprint), variant_fingerprint=None, bits=8, head=True)
    d = tmp_path / "sigmas"
    d.mkdir()
    (d / (fw.sigma_table_name(str(pack.fingerprint), None, bits=8, head=True) + ".json")).write_text(json.dumps(doc))
    tab = fw.find_sigma_table(str(pack.fingerprint), None, bits=8, head=True, directory=str(d))
    assert tab == {k: float(v) for k, v in rec.items()}
    assert fw.find_sigma_table(str(pack.fingerprint), None, bits=8, head=False, directory=str(d)) is None
    assert fw.find_sigma_table("0" * 64, None, bits=8, head=True, directory=str(d)) is None
    _no_svd(monkeypatch)
    with fw.use_sigmas(tab):
        again = mk()
    _same(ref, again)


def test_hybrid_weights_from_a_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pack = InMemoryPack.from_hf(save_tiny_variant(tmp_path / "m", "qwen2", 11, num_hidden_layers=L4), name="t4")
    sur = _surrogate(pack, [1, 2])
    with fw.record_sigmas() as rec:
        ref = HybridWeights(pack, surrogate=sur, head=True)
    _no_svd(monkeypatch)
    with fw.use_sigmas(dict(rec)):
        again = HybridWeights(pack, surrogate=sur, head=True)
    _same(ref, again)


def test_a_damaged_table_is_ignored(tmp_path: Path) -> None:
    name = fw.sigma_table_name("a" * 64, None, bits=8, head=True)
    doc = fw.sigma_table_doc({"0.o": -1.0}, base_fingerprint="a" * 64, variant_fingerprint=None, bits=8, head=True)
    (tmp_path / f"{name}.json").write_text(json.dumps(doc))
    assert fw.find_sigma_table("a" * 64, None, bits=8, head=True, directory=str(tmp_path)) is None
    (tmp_path / f"{name}.json").write_text("{not json")
    assert fw.find_sigma_table("a" * 64, None, bits=8, head=True, directory=str(tmp_path)) is None
