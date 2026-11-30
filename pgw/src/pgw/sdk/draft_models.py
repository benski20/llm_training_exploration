"""Draft models for ``speculation="draft"`` / ``"tree"``: a small model of the same tokenizer, run on this machine.

The draft (Qwen2.5-0.5B-Instruct for every Qwen2.5 target, variants included) proposes tokens in plaintext on the
client's CPU, on the user's own data, next to the gateway's plaintext state. It is never sent anywhere and the
provider never learns that one is used: every verify pass carries a fixed number of rows and the pass count is
the generated length (strict speculation). The answer is the target model's own, bit for bit.

Resolution of the draft pack (:func:`resolve_draft_pack`), all fail-closed:

1. ``draft_pack_path`` given: that pack (the caller's explicit choice), opened and verified;
2. else a cached copy (``<cache>/models/draft/<fingerprint[:16]>/pack``) whose fingerprint is the release pin of the
   draft model (:data:`pgw.sdk.provisioning.PINNED_MODELS`);
3. else the pack is derived on this machine from the pinned public checkpoint (Hugging Face repository at the
   pinned commit; read from the local Hugging Face cache when it is there), verified in full and required to have
   the pinned fingerprint, then moved into the cache. The provider is not involved.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from pgw.core.errors import ConfigError, FingerprintMismatchError

log = logging.getLogger(__name__)

__all__ = ["DRAFT_GGUFS", "DRAFT_MODELS", "default_tree", "draft_model_for", "resolve_draft_gguf", "resolve_draft_pack"]

#: Target model family prefix -> draft model (a pinned model of the same tokenizer).
DRAFT_MODELS: dict[str, str] = {"qwen2.5-": "qwen2.5-0.5b-instruct"}

#: Draft model -> (Hugging Face repository, GGUF file) of its llama.cpp draft (``draft_engine``); the file's
#: SHA-256 pin is :data:`pgw.engine.draft_llamacpp.KNOWN_GGUF_SHA256`.
DRAFT_GGUFS: dict[str, tuple[str, str]] = {
    "qwen2.5-0.5b-instruct": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf"),
}


def default_tree(rows: int) -> list[tuple[int, int]]:
    """The public tree of ``speculation="tree"`` for ``rows`` rows per pass (``(parent, rank)`` per draft node, node 0
    the pending token): the draft's top-1 chain of ``ceil((rows - 1) / 2)`` tokens and, from the pending token, its
    second choice followed by a top-1 chain of ``floor((rows - 1) / 2)`` tokens. rows 4: [(0, 0), (1, 0), (0, 1)];
    rows 6: [(0, 0), (1, 0), (2, 0), (0, 1), (4, 0)]."""
    if not 3 <= int(rows) <= 8:
        raise ConfigError("speculation='tree' needs spec_rows between 3 and 8")
    n = int(rows) - 1
    alt = n // 2
    main = n - alt
    nodes = [(0, 0)] + [(i, 0) for i in range(1, main)]
    nodes.append((0, 1))
    nodes += [(main + 1 + j, 0) for j in range(alt - 1)]
    return nodes


def draft_model_for(model: str) -> str:
    """The draft model of ``model`` (a variant uses its base's).

    Raises:
        ConfigError: no draft model for this target, or the target is the draft itself.
    """
    from pgw.sdk.options import variant_base

    name = (variant_base(model.lower()) or model).lower()
    for prefix, draft in DRAFT_MODELS.items():
        if name.startswith(prefix):
            if name == draft:
                raise ConfigError(f"model {model!r} is the draft model itself: speculation='draft' / 'tree' needs a "
                                  "larger target (use 'lookup' or 'off')")
            return draft
    raise ConfigError(f"no draft model for {model!r}: speculation='draft' / 'tree' needs a Qwen2.5 target or "
                      "draft_pack_path")


def resolve_draft_pack(model: str, *, cache_dir: Path | None, draft_pack_path: Path | None = None) -> Path:
    """The verified draft pack directory for target ``model`` (see the module docstring).

    Raises:
        ConfigError: no draft for the target, no cache directory to derive into, or the checkpoint is unavailable.
        FingerprintMismatchError: the cached or derived pack is not the pinned one.
    """
    from pgw.modelpack import ModelPack

    if draft_pack_path is not None:
        p = Path(draft_pack_path)
        ModelPack.open(p, verify="full").close()  # fails clearly on a damaged or foreign directory
        return p
    from pgw.sdk.provisioning import PINNED_MODELS

    draft = draft_model_for(model)
    pin = PINNED_MODELS.get(draft)
    if pin is None or not pin.fingerprint:
        raise ConfigError(f"draft model {draft!r} has no fingerprint pin")
    if cache_dir is None:
        raise ConfigError("speculation='draft' / 'tree' needs a cache directory for the draft pack")
    root = Path(cache_dir)
    root = root if root.name == "models" else root / "models"
    out = root / "draft" / pin.fingerprint[:16] / "pack"
    if out.is_dir():
        try:
            pk = ModelPack.open(out, verify="full")
            fp = pk.fingerprint
            pk.close()
            if fp == pin.fingerprint:
                return out
            log.warning("draft pack %s has fingerprint %s, not the pinned %s: deriving it again", out, fp[:12],
                        pin.fingerprint[:12])
        except Exception as exc:  # a damaged copy: derived again below, checked the same way
            log.warning("draft pack %s refused (%s): deriving it again", out, getattr(exc, "message", exc))
        shutil.rmtree(out, ignore_errors=True)
    from pgw.provision.client import _full_from_hf

    work = out.parent / "derive"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, mode=0o700)
    log.info("speculation: deriving the draft pack %s from the public checkpoint %s@%s (first use only)", draft,
             pin.hf_repo, pin.revision[:12])
    try:
        full = _full_from_hf(pin.hf_repo, None, pin.fingerprint, work, name=draft, revision=pin.revision,
                             plain_dtype=None)
    except FingerprintMismatchError:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise ConfigError(f"speculation: cannot derive the draft pack {draft!r} from {pin.hf_repo} ({exc}); pass "
                          "draft_pack_path or use speculation='lookup'") from exc
    full.close()
    (work / "full").rename(out)  # _full_from_hf packs into <work>/full
    shutil.rmtree(work, ignore_errors=True)
    return out


def resolve_draft_gguf(model: str, *, cache_dir: Path | None) -> Path:
    """The pinned llama.cpp draft GGUF of target ``model``, all fail-closed (SHA-256 against
    :data:`pgw.engine.draft_llamacpp.KNOWN_GGUF_SHA256`): a copy under ``PGW_GGUF_DIR``, else the cached copy
    (``<cache>/models/draft-gguf/<sha[:16]>/<file>``), else downloaded from its Hugging Face repository into
    the cache. The provider is not involved.

    Raises:
        ConfigError: llama-cpp-python is not installed, no GGUF for this draft, no cache directory, the download
            failed, or a file does not have the pinned SHA-256.
    """
    import importlib.util
    import os

    if importlib.util.find_spec("llama_cpp") is None:
        raise ConfigError("llama-cpp-python is not installed (pip install 'pgw-sdk[llamacpp]')")
    from pgw.engine.draft_llamacpp import KNOWN_GGUF_SHA256, file_sha256

    draft = draft_model_for(model)
    if draft not in DRAFT_GGUFS:
        raise ConfigError(f"no llama.cpp draft GGUF is pinned for {draft!r}")
    repo, fname = DRAFT_GGUFS[draft]
    pin = KNOWN_GGUF_SHA256[fname]
    env = os.environ.get("PGW_GGUF_DIR", "").strip()
    if env and (Path(env) / fname).is_file():
        p = Path(env) / fname
        if file_sha256(p) != pin:
            raise ConfigError(f"{p} does not have the pinned SHA-256 {pin[:12]}...")
        return p
    if cache_dir is None:
        raise ConfigError("the llama.cpp draft needs a cache directory for its GGUF")
    root = Path(cache_dir)
    root = root if root.name == "models" else root / "models"
    out = root / "draft-gguf" / pin[:16] / fname
    if out.is_file():
        if file_sha256(out) == pin:
            return out
        log.warning("draft GGUF %s does not have the pinned SHA-256: fetching it again", out)
        out.unlink()
    work = out.parent / "download"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, mode=0o700)
    log.info("speculation: fetching the draft GGUF %s from %s (first use only)", fname, repo)
    try:
        from huggingface_hub import hf_hub_download

        got = Path(hf_hub_download(repo, fname, local_dir=str(work)))
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise ConfigError(f"cannot fetch the draft GGUF {fname} from {repo} ({type(exc).__name__}: {exc})") from exc
    if file_sha256(got) != pin:
        shutil.rmtree(work, ignore_errors=True)
        raise ConfigError(f"the downloaded {fname} does not have the pinned SHA-256 {pin[:12]}...")
    got.rename(out)
    shutil.rmtree(work, ignore_errors=True)
    return out
