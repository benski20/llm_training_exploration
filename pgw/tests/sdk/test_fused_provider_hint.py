"""The laptop-light default of the fused schedule end to end: pks-v3 masks with the provider-verified hint.

A real ``pgw service`` process serves a tiny checkpoint (vocabulary 288: pks-v3 needs ``out % 32 == 0``), its
head-fold fused2 entry with fused2 maskgen, provisioning, and a model variant of it. A client with the library's
defaults (``mask_scheme="pks-v3"``, ``hint="auto"``) runs the variant (and the base on ``schedule="fused"``):

* the background factory does not compute ``H = W8 A`` itself: it asks the provider for ``H`` over the fused2
  linears under the fused2 lane fingerprint, for seeds it drew, and accepts each linear only after the 2-adic
  Freivalds check against its own public fused2 weights (:func:`pgw.provision.client.ensure_provider_hint`);
* the hint store says so (``source = "provider-verified"``) and its files equal a local build with the same seeds;
* answers are bit-identical to the plaintext reference of the same schedule;
* no base-pack hint is built for a variant (it would never be used);
* a provider whose ``H`` is wrong is refused (nothing stored), and one that does not serve the route fails the
  factory's start-up with a clear error (no silent local build).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.sdk.conftest import MODEL, Provider, start_provider, stop_provider
from tests.sdk.test_fused_schedule import FUSED_ENV, GREEDY, PROMPT, _lpc, fused_reference

pytestmark = pytest.mark.timeout(1800)

fast = pytest.importorskip("pgw_fast")
if not hasattr(fast, "TripChannel") or not hasattr(getattr(fast, "Fused2Driver", None), "set_program"):
    pytest.skip("pgw_fast without the lane client / the hybrid fused2 program", allow_module_level=True)

VARIANT = MODEL + "-fast"


@pytest.fixture(scope="module")
def pack288(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from pgw.modelpack import pack_checkpoint
    from tests.conftest import TINY_ARCH, _save_byte_tokenizer

    d = tmp_path_factory.mktemp("tiny-v288-ph")
    torch.manual_seed(3)
    model = Qwen2ForCausalLM(Qwen2Config(**{**TINY_ARCH, "vocab_size": 288}))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    model.eval().save_pretrained(d, safe_serialization=True)
    _save_byte_tokenizer(d)
    pack = tmp_path_factory.mktemp("sdk-pack-v288-ph") / "pack"
    pack_checkpoint(d, pack, name=MODEL)
    return pack


@pytest.fixture(scope="module")
def variant288(pack288: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Any]]:
    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack import ModelPack
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import write_variant
    from pgw.sdk import options as sdk_options
    from pgw.sdk import provisioning

    out = tmp_path_factory.mktemp("variant-ph") / "v"
    p = ModelPack.open(pack288, verify="fingerprint")
    try:
        L = int(p.arch.num_layers)
        g = torch.Generator().manual_seed(3)
        layers = {}
        for i in range(1, L):
            wd, _ = _float_linear(p, i, LinearKind.DOWN)
            noise = 0.05 * torch.randn(wd.shape, generator=g, dtype=torch.float64) * wd.abs().mean()
            layers[i] = LayerSurrogate(None, None, (wd + noise).float(), stale=True)
        s = ParallelSurrogate(L, list(range(1, L)), layers, form="TD", base_fingerprint=str(p.fingerprint))
        v = write_variant(out, s, name=VARIANT, base_model=MODEL)
    finally:
        p.close()
    mp = pytest.MonkeyPatch()
    mp.setitem(sdk_options.MODEL_VARIANTS, VARIANT, MODEL)
    mp.setattr(sdk_options, "SUPPORTED_MODELS", (*sdk_options.SUPPORTED_MODELS, VARIANT))
    mp.setitem(provisioning.PINNED_MODELS, VARIANT,
               provisioning.ModelPin("test/variant", "0" * 40, v.fingerprint, variant_of=MODEL,
                                     label="faster, slightly different answers"))
    try:
        yield out, v
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def ph_provider(pack288: Path, pki: dict[str, Any], variant288: tuple[Path, Any],
                tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    env = {**FUSED_ENV, "PGW_SERVICE_VARIANTS": str(variant288[0])}
    p = start_provider(tmp_path_factory.mktemp("sdk-ph-provider"), pack288, pki, extra_env=env)
    try:
        yield p
    finally:
        stop_provider(p)


def _client(provider: Provider, root: Path, vdir: Path, name: str, *, key_models: list[str] | None = None,
            **kw: Any) -> Any:
    from pgw import OpenAI
    from pgw.sdk import LocalPackProvisioner

    # the library's mask defaults: "auto" (pks-v3 on the fused schedule), hint="auto" (nothing about masks is set)
    opts: dict[str, Any] = {"cache_dir": root / "cache", "state_dir": root / "state", "mask_workers": 1,
                            "mask_segment_slots": 256, "mask_target_slots": 256, "mask_low_water_slots": 128,
                            "timeout": 600, "ready_timeout_s": 900}
    opts.update(kw)
    prov = LocalPackProvisioner({MODEL: provider.pack_dir}, variants={VARIANT: vdir})
    key = provider.new_key(name, **({"models": key_models} if key_models else {}))  # a scoped key, as issued
    return OpenAI(api_key=key, provisioner=prov, **opts)


def _factory_text(c: Any) -> str:
    logs = list(Path(c._engine.layout.root).rglob("factory.log"))  # type: ignore[attr-defined]
    return "".join(p.read_text(errors="replace") for p in logs)


def _fused_store(c: Any) -> Any:
    """The fused2 hint store's ``meta.json`` (public: seeds, row norms, digests, source)."""
    import json

    metas = [p for p in Path(c._engine.layout.root).rglob("meta.json") if "hint-fused" in str(p)]  # type: ignore[attr-defined]
    assert len(metas) == 1, metas
    return metas[0].parent, json.loads(metas[0].read_text())


def test_defaults_resolve_to_the_provider_hint_on_the_fused_schedule() -> None:
    from pgw.sdk.engine import _hint_source
    from pgw.sdk.options import SDKOptions

    assert SDKOptions().hint == "auto"
    # "auto": the provider's verified H for the first linear, then the faster of that and this machine's own GEMM
    assert _hint_source("auto", True, "pks-v3") == "auto"
    assert _hint_source("provider", True, "pks-v3") == "provider"
    assert _hint_source("local", True, "pks-v3") == "local"  # the old path stays selectable
    assert _hint_source("auto", False, "pks-v3") == "local"  # the standard schedule is unchanged
    assert _hint_source("auto", True, "plain") == "local"


def test_variant_with_the_default_masks_uses_the_provider_verified_hint(
        ph_provider: Provider, variant288: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory) -> None:
    from tests.sdk.test_model_variant import variant_reference

    vdir, v = variant288
    root = tmp_path_factory.mktemp("sdk-ph-variant")
    # the key is scoped to the variant alone (live 2026-11-30: its lane fingerprint was refused for such a key)
    c = _client(ph_provider, root, vdir, "ph-variant", key_models=[VARIANT])
    try:
        r = c.chat.completions.create(model=VARIANT, messages=PROMPT, **GREEDY)
        assert r.model == VARIANT
        ref = variant_reference(ph_provider.pack_dir, vdir, GREEDY)  # the same variant name (MODEL + "-fast")
        assert _lpc(r) == ref["choices"][0]["logprobs"]["content"]  # bit for bit
        st = c.status()["models"][VARIANT]
        assert st["schedule"] == "fused" and st["integrity_failures"] == 0
        text = _factory_text(c)
        assert "provider's verified H" in text and "top-digit" in text, text[-3000:]
        store, meta = _fused_store(c)
        # "+local": hint="auto" computed some linears' H on this machine (the same matrix; compared below)
        assert meta["source"] in ("provider-verified", "provider-verified+local")
        assert meta["check"]["soundness_bits"] >= 40
        # a variant never builds (or downloads) a base-pack hint: only the fused store exists
        hints = [p for p in Path(c._engine.layout.root).rglob("meta.json")  # type: ignore[attr-defined]
                 if "hint" in str(p.parent.parent)]
        assert all("hint-fused" in str(p) for p in hints), hints
        _compare_with_local_build(store, meta, ph_provider.pack_dir, vdir, v)
    finally:
        c.close()


def _compare_with_local_build(store: Path, meta: dict[str, Any], pack_dir: Path, vdir: Path, v: Any) -> None:
    """The provider-verified store equals a local build from the same seeds over the factory's own fused2 weights
    (derived as the factory derives them), file for file: exactly what ``hint="local"`` would have produced."""
    import hashlib
    import tempfile

    from pgw.factory.fused2_he import Fused2HEPack
    from pgw.hemask.pks_backend import PKSHintStore
    from pgw.modelpack import ModelPack
    from pgw.modelpack.variant import hybrid_weights, load_variant

    p = ModelPack.open(pack_dir, verify="fingerprint")
    try:
        _v, sur = load_variant(vdir, base_fingerprint=str(p.fingerprint))
        w = hybrid_weights(p, sur, head=True, bits=8, sigma=False)
        adapter = Fused2HEPack(w, meta["fingerprint"])
        a_seed, ks_seed = bytes.fromhex(meta["a_seed"]), bytes.fromhex(meta["ks_seed"])
        with tempfile.TemporaryDirectory() as d:
            ref = PKSHintStore.build(Path(d), adapter, seeds=(a_seed, ks_seed))
            files = sorted(store.glob("*.npy"))
            assert files and {f.name for f in files} == {f.name for f in ref.path.glob("*.npy")}
            for f in files:
                assert hashlib.sha256(f.read_bytes()).digest() == hashlib.sha256((ref.path / f.name).read_bytes()
                                                                                 ).digest(), f.name
            ref.close()
    finally:
        p.close()


def test_base_on_the_fused_schedule_uses_the_provider_hint(
        ph_provider: Provider, variant288: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory) -> None:
    c = _client(ph_provider, tmp_path_factory.mktemp("sdk-ph-base"), variant288[0], "ph-base", schedule="fused")
    try:
        r = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
        ref = fused_reference(ph_provider.pack_dir, GREEDY)
        assert _lpc(r) == ref["choices"][0]["logprobs"]["content"]
        _store, meta = _fused_store(c)
        assert meta["source"] in ("provider-verified", "provider-verified+local")
    finally:
        c.close()


def test_hint_local_keeps_the_old_path(ph_provider: Provider, variant288: tuple[Path, Any],
                                       tmp_path_factory: pytest.TempPathFactory) -> None:
    c = _client(ph_provider, tmp_path_factory.mktemp("sdk-ph-local"), variant288[0], "ph-local", hint="local")
    try:
        r = c.chat.completions.create(model=VARIANT, messages=PROMPT, **GREEDY)
        assert r.model == VARIANT
        _store, meta = _fused_store(c)
        assert meta.get("source") != "provider-verified"
        assert "provider's verified H" not in _factory_text(c)
    finally:
        c.close()


def test_wrong_operand_is_refused_and_missing_route_fails_clearly(
        ph_provider: Provider, variant288: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory) -> None:
    """Against the live provider: (1) client weights that differ from the provider's (i.e. an ``H`` that is not
    ``W8 A`` for this client's pinned weights) fail the 2-adic check and nothing is stored; (2) a fingerprint the
    provider serves no hint job for fails the factory's start-up path with a clear ``ConfigError``."""
    from types import SimpleNamespace

    from pgw.core.errors import ConfigError, IntegrityError
    from pgw.factory.runtime import _provider_hint
    from pgw.hemask.pks_backend import PKSHintStore
    from pgw.provision.client import ensure_provider_hint
    from pgw.provision.session import ProvisionSession

    root = tmp_path_factory.mktemp("sdk-ph-neg")
    c = _client(ph_provider, root, variant288[0], "ph-neg")
    try:
        c.chat.completions.create(model=VARIANT, messages=PROMPT, **{**GREEDY, "max_tokens": 1})
        _store, meta = _fused_store(c)
        fp = str(meta["fingerprint"])
        s = c._engine.session  # type: ignore[attr-defined]
        ps = ProvisionSession(base_url=s.service_url, token=s.token().get_secret_value(), ca_file=s.ca_file,
                              client_cert_file=s.client_cert_file, client_key_file=s.client_key_file)
        try:
            job = ps.request("POST", f"/{fp}/hint", json={"a_seed": "00" * 32, "linears": None}).json()
            specs = {d["key"]: (int(d["m"]), int(d["n"])) for d in job["linears"]}
            ps.request("DELETE", f"/hint/{job['job']}")
            key0 = next(iter(specs))
            g = torch.Generator().manual_seed(1)
            wrong = {key0: torch.randint(-127, 128, specs[key0], dtype=torch.int8, generator=g)}
            out = root / "neg-hints"
            with pytest.raises(IntegrityError, match="failed the 41-bit check"):
                ensure_provider_hint(out, fp, {key0: specs[key0]}, wrong, ps, mac_key=b"k" * 32)
            assert PKSHintStore.open(out, fp, mac_key=b"k" * 32) is None  # nothing stored
        finally:
            ps.close()
        tok = root / "token"
        tok.write_text(s.token().get_secret_value())
        tok.chmod(0o600)
        settings = SimpleNamespace(he_urls=[s.service_url], he_token_file=tok, he_ca_file=s.ca_file,
                                   he_client_cert_file=s.client_cert_file, he_client_key_file=s.client_key_file,
                                   he_timeout_s=60.0)
        spec = SimpleNamespace(id=SimpleNamespace(key=key0), out_features=specs[key0][0],
                               in_features=specs[key0][1])
        unknown = SimpleNamespace(fingerprint="ab" * 32, linear_specs=lambda: [spec],
                                  load_linear=lambda k: SimpleNamespace(w8=wrong[key0]))
        with pytest.raises(ConfigError, match="could not build the pks-v3 hint operand"):
            _provider_hint(settings, unknown, root / "neg2", b"k" * 32, {key0})  # type: ignore[arg-type]
    finally:
        c.close()


def _build_tables(pack_dir: Path, vdir: Path | None, v: Any, out: Path) -> dict[str, Any]:
    from types import SimpleNamespace

    from pgw.core.ring import RingParams
    from pgw.gateway.fused2_tables import build_gateway_tables
    from pgw.modelpack import ModelPack
    from pgw.sdk.schedule import FUSED_RING

    cfg = SimpleNamespace(head_mode="provider_int8", fused2_migrate_bits=8, fused2_variant_path=vdir,
                          fused2_variant_fingerprint=None if v is None else v.fingerprint, fused2_weights_path=None,
                          fused2_local_qkv0=True)
    p = ModelPack.open(pack_dir, verify="fingerprint")
    try:
        return build_gateway_tables(p, cfg, RingParams.from_name(FUSED_RING), out)
    finally:
        p.close()


def test_pinned_tables_refuse_a_wrong_digest_or_configuration(
        pack288: Path, variant288: tuple[Path, Any], tmp_path: Path) -> None:
    """A table file is accepted only under its pinned SHA-256 and for the configuration it was built for; it holds
    no int8 matrix but layer 0's folded qkv, and its lane fingerprint equals the gateway's derivation."""
    from pgw.core.errors import ConfigError
    from pgw.gateway.fused2_tables import load_gateway_tables

    vdir, v = variant288
    info = _build_tables(pack288, vdir, v, tmp_path / "t.pt")
    hdr = {k: info[k] for k in ("version", "base_fingerprint", "variant_fingerprint", "ring", "migrate_bits",
                                "head_fold", "local_qkv0")}
    tab, fp = load_gateway_tables(tmp_path / "t.pt", sha256=info["sha256"], expected=hdr)
    assert fp == info["lane_fingerprint"] and len(fp) == 64
    assert all(lin.w8.stride() == (0, 0) for lin in tab.first)  # weight-free
    assert tab.second[0].w8.stride() != (0, 0)  # local_qkv0's matrix kept
    with pytest.raises(ConfigError, match="SHA-256"):
        load_gateway_tables(tmp_path / "t.pt", sha256="0" * 64, expected=hdr)
    with pytest.raises(ConfigError, match="another configuration"):
        load_gateway_tables(tmp_path / "t.pt", sha256=info["sha256"], expected={**hdr, "migrate_bits": 7})
    raw = bytearray((tmp_path / "t.pt").read_bytes())
    raw[-100] ^= 1
    (tmp_path / "bad.pt").write_bytes(bytes(raw))
    with pytest.raises(ConfigError, match="SHA-256"):
        load_gateway_tables(tmp_path / "bad.pt", sha256=info["sha256"], expected=hdr)


def test_variant_with_pinned_gateway_tables_never_derives_them(
        ph_provider: Provider, variant288: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory) -> None:
    """The laptop-light gateway: pinned precomputed tables (no int8 pack, no derivation) give bit-identical
    answers; a wrong pin fails start-up with a clear error."""
    from tests.sdk.test_model_variant import variant_reference

    vdir, v = variant288
    root = tmp_path_factory.mktemp("sdk-ph-tables")
    info = _build_tables(ph_provider.pack_dir, vdir, v, root / "tables.pt")
    c = _client(ph_provider, root, vdir, "ph-tables",
                extra={"fused2_tables": {"path": str(root / "tables.pt"), "sha256": info["sha256"]}})
    try:
        r = c.chat.completions.create(model=VARIANT, messages=PROMPT, **GREEDY)
        ref = variant_reference(ph_provider.pack_dir, vdir, GREEDY)
        assert _lpc(r) == ref["choices"][0]["logprobs"]["content"]  # bit for bit
        st = c.status()["models"][VARIANT]
        assert st["schedule"] == "fused" and st["integrity_failures"] == 0
    finally:
        c.close()
    root2 = tmp_path_factory.mktemp("sdk-ph-tables-bad")
    c = _client(ph_provider, root2, vdir, "ph-tables-bad", ready_timeout_s=120,
                extra={"fused2_tables": {"path": str(root / "tables.pt"), "sha256": "1" * 64}})
    try:
        with pytest.raises(Exception, match=r"SHA-256|pinned digest"):
            c.chat.completions.create(model=VARIANT, messages=PROMPT, **GREEDY)
    finally:
        c.close()
