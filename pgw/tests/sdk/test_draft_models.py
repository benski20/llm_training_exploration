"""``speculation="draft"``: draft model selection, the pinned draft pack's resolution (fail-closed), option checks."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from pgw.core.errors import ConfigError, FingerprintMismatchError
from pgw.sdk.draft_models import draft_model_for, resolve_draft_pack

DRAFT = "qwen2.5-0.5b-instruct"


def test_draft_model_for_targets_and_variants() -> None:
    for m in ("qwen2.5-7b-instruct", "qwen2.5-7b-instruct-fast", "qwen2.5-1.5b-instruct", "Qwen2.5-72B-Instruct"):
        assert draft_model_for(m) == DRAFT
    with pytest.raises(ConfigError, match="draft model itself"):
        draft_model_for(DRAFT)
    with pytest.raises(ConfigError, match="no draft model"):
        draft_model_for("llama-3-8b")


def _fp(pack_dir: Path) -> str:
    from pgw.modelpack import ModelPack

    p = ModelPack.open(pack_dir, verify="fingerprint")
    try:
        return str(p.fingerprint)
    finally:
        p.close()


def _pin(monkeypatch: pytest.MonkeyPatch, fp: str) -> None:
    from pgw.sdk import provisioning

    old = provisioning.PINNED_MODELS[DRAFT]
    monkeypatch.setitem(provisioning.PINNED_MODELS, DRAFT, provisioning.ModelPin(old.hf_repo, old.revision, fp))


def test_explicit_draft_pack_path(tiny_pack_dir: Path, tmp_path: Path) -> None:
    assert resolve_draft_pack("qwen2.5-7b-instruct", cache_dir=None, draft_pack_path=tiny_pack_dir) == tiny_pack_dir
    with pytest.raises(Exception):  # not a pack: refused, never used
        resolve_draft_pack("qwen2.5-7b-instruct", cache_dir=None, draft_pack_path=tmp_path)


def test_cached_pinned_copy_is_used_without_deriving(tiny_pack_dir: Path, tmp_path: Path,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    import pgw.provision.client as pc

    fp = _fp(tiny_pack_dir)
    _pin(monkeypatch, fp)
    out = tmp_path / "models" / "draft" / fp[:16] / "pack"
    shutil.copytree(tiny_pack_dir, out)

    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("derived again")

    monkeypatch.setattr(pc, "_full_from_hf", boom)
    assert resolve_draft_pack("qwen2.5-7b-instruct-fast", cache_dir=tmp_path) == out


def test_missing_or_foreign_copy_is_derived_and_checked(tiny_pack_dir: Path, tmp_path: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import pgw.provision.client as pc

    fp = _fp(tiny_pack_dir)
    _pin(monkeypatch, "ab" * 32)  # the pin is not the cached copy's fingerprint
    bad = tmp_path / "models" / "draft" / ("ab" * 8) / "pack"
    shutil.copytree(tiny_pack_dir, bad)
    calls: list[dict[str, Any]] = []

    def derive_wrong(repo: str, man: Any, want: str | None, work: Path, **kw: Any) -> Any:
        calls.append({"repo": repo, "want": want, **kw})
        raise FingerprintMismatchError(f"packs to {fp[:12]}, not {str(want)[:12]}")

    monkeypatch.setattr(pc, "_full_from_hf", derive_wrong)
    with pytest.raises(FingerprintMismatchError):
        resolve_draft_pack("qwen2.5-7b-instruct", cache_dir=tmp_path)
    assert not bad.exists()  # the foreign copy is never used, and is gone
    assert calls and calls[0]["want"] == "ab" * 32 and calls[0]["repo"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert calls[0]["revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"  # the pinned commit

    def derive_fails(*a: Any, **k: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(pc, "_full_from_hf", derive_fails)
    with pytest.raises(ConfigError, match="cannot derive the draft pack"):
        resolve_draft_pack("qwen2.5-7b-instruct", cache_dir=tmp_path)

    def derive_ok(repo: str, man: Any, want: str | None, work: Path, **kw: Any) -> Any:
        shutil.copytree(tiny_pack_dir, work / "full")
        from pgw.modelpack import ModelPack

        return ModelPack.open(work / "full", verify="fingerprint")

    _pin(monkeypatch, fp)
    monkeypatch.setattr(pc, "_full_from_hf", derive_ok)
    got = resolve_draft_pack("qwen2.5-7b-instruct", cache_dir=tmp_path)
    assert got == tmp_path / "models" / "draft" / fp[:16] / "pack" and _fp(got) == fp
    assert not (got.parent / "derive").exists()


def test_default_tree() -> None:
    from pgw.engine.generate import tree_topology
    from pgw.sdk.draft_models import default_tree

    assert default_tree(4) == [(0, 0), (1, 0), (0, 1)]
    assert default_tree(6) == [(0, 0), (1, 0), (2, 0), (0, 1), (4, 0)]
    for r in range(3, 9):
        assert tree_topology(default_tree(r)).size == r  # exactly spec_rows rows per pass
    with pytest.raises(ConfigError):
        default_tree(2)


def test_options() -> None:
    from pgw.sdk.options import SDKOptions, check_variant_options

    assert SDKOptions(speculation="draft").speculation == "draft"
    assert SDKOptions().speculation == "off" and SDKOptions().draft_pack_path is None  # opt-in
    SDKOptions(speculation="draft", draft_pack_path=Path("/x")).validate()
    with pytest.raises(ValueError, match="draft_pack_path"):
        SDKOptions(speculation="lookup", draft_pack_path=Path("/x")).validate()
    with pytest.raises(ValueError, match="speculation must be"):
        SDKOptions(speculation="nope").validate()  # type: ignore[arg-type]
    check_variant_options(SDKOptions(speculation="draft"), "qwen2.5-7b-instruct-fast")
    check_variant_options(SDKOptions(speculation="tree"), "qwen2.5-7b-instruct-fast")
    SDKOptions(speculation="tree", draft_pack_path=Path("/x")).validate()
    check_variant_options(SDKOptions(speculation="lookup"), "qwen2.5-7b-instruct-fast")
    with pytest.raises(ConfigError, match="draft_head"):
        check_variant_options(SDKOptions(speculation="draft_head"), "qwen2.5-7b-instruct-fast")
    with pytest.raises(ValueError, match="spec_rows >= 3"):
        SDKOptions(speculation="tree", spec_rows=2).validate()
    SDKOptions(speculation="draft", spec_rows=2).validate()  # a chain of one draft is fine


def test_resolve_draft_gguf_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    from pgw.sdk import draft_models

    pytest.importorskip("llama_cpp")
    fname = draft_models.DRAFT_GGUFS[DRAFT][1]
    (tmp_path / fname).write_bytes(b"not the pinned file")
    monkeypatch.setenv("PGW_GGUF_DIR", str(tmp_path))
    with pytest.raises(ConfigError, match="pinned SHA-256"):
        draft_models.resolve_draft_gguf("qwen2.5-7b-instruct", cache_dir=tmp_path)
    monkeypatch.setenv("PGW_GGUF_DIR", "")
    with pytest.raises(ConfigError, match="cache directory"):
        draft_models.resolve_draft_gguf("qwen2.5-7b-instruct", cache_dir=None)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "llama_cpp" else real(n, *a))
    with pytest.raises(ConfigError, match="llama-cpp-python"):
        draft_models.resolve_draft_gguf("qwen2.5-7b-instruct", cache_dir=tmp_path)


def test_draft_engine_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
                             ) -> None:
    """auto: the GGUF when it resolves, else the pack with a warning; llamacpp: an error; torch: the pack."""
    from types import SimpleNamespace

    from pgw.sdk import draft_models
    from pgw.sdk.engine import Engine
    from pgw.sdk.options import SDKOptions

    gguf = tmp_path / "d.gguf"
    state = {"ok": True}

    def fake_gguf(model: str, *, cache_dir: Path | None) -> Path:
        if not state["ok"]:
            raise ConfigError("no GGUF here")
        return gguf

    monkeypatch.setattr(draft_models, "resolve_draft_gguf", fake_gguf)

    def eng(**kw: Any) -> Any:
        return SimpleNamespace(options=SDKOptions(speculation="draft", **kw), layout=None,
                               _draft_pack=lambda m: tmp_path / "pack")

    assert Engine._pick_draft_engine(eng(), "qwen2.5-7b-instruct") == {"draft_gguf_path": gguf,
                                                                       "draft_backend": "llamacpp"}
    assert Engine._pick_draft_engine(eng(draft_engine="torch"), "qwen2.5-7b-instruct")["draft_pack_path"] == (
        tmp_path / "pack")
    state["ok"] = False
    with caplog.at_level("WARNING"):
        cfg = Engine._pick_draft_engine(eng(), "qwen2.5-7b-instruct")
    assert cfg["draft_pack_path"] == tmp_path / "pack" and "llama.cpp draft is unavailable" in caplog.text
    with pytest.raises(ConfigError, match="no GGUF"):
        Engine._pick_draft_engine(eng(draft_engine="llamacpp"), "qwen2.5-7b-instruct")
    with pytest.raises(ValueError, match="draft_engine"):
        SDKOptions(speculation="draft", draft_engine="nope").validate()  # type: ignore[arg-type]
