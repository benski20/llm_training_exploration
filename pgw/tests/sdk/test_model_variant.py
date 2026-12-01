"""A model variant end to end on CPU (the base pack plus closed-form surrogate tables; ``pgw.modelpack.variant``).

A real ``pgw service`` process serves the base model, its head-fold fused2 entry and, from the same base pack, the
variant (``PGW_SERVICE_VARIANTS``: only the tables are extra) under the variant's own name and fingerprint. The
client selects the variant by name; the fused (hybrid) schedule is chosen automatically; its answers are bit for
bit the gateway's plaintext reference of the variant (exactness) and differ from the base's (it is a different
model, never a silent swap: the answer's ``model`` names the variant). Also: ``L + S`` trips per decode token
(layer 0's input local, the head folded), the native driver runs it, every trip checked, tampering caught, the
provider lists it in ``/pgw/v1/models`` bound to its base, a wrong pin is refused, unsupported features are
refused with a clear error, and the base model's defaults are unchanged.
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
def variant(sdk_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Any]]:
    """A variant of the test pack: every layer >= 1 converted with stale attention and a refit down (random but
    plausible tables), registered as a supported, pinned variant of this release for the module."""
    from pgw.core.types import LinearKind
    from pgw.engine.fused_parallel import _float_linear
    from pgw.modelpack import ModelPack
    from pgw.modelpack.parallel_surrogate import LayerSurrogate, ParallelSurrogate
    from pgw.modelpack.variant import write_variant
    from pgw.sdk import options as sdk_options
    from pgw.sdk import provisioning

    out = tmp_path_factory.mktemp("variant") / "v"
    p = ModelPack.open(sdk_pack_dir, verify="fingerprint")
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
def vprovider(sdk_pack_dir: Path, pki: dict[str, Any], variant: tuple[Path, Any],
              tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    env = {**FUSED_ENV, "PGW_SERVICE_VARIANTS": str(variant[0])}
    p = start_provider(tmp_path_factory.mktemp("sdk-variant-provider"), sdk_pack_dir, pki, extra_env=env)
    try:
        yield p
    finally:
        stop_provider(p)


def _client(provider: Provider, key: str, root: Path, vdir: Path, **kw: Any) -> Any:
    from pgw import OpenAI
    from pgw.sdk import LocalPackProvisioner

    opts: dict[str, Any] = {"cache_dir": root / "cache", "state_dir": root / "state", "mask_scheme": "plain",
                            "mask_workers": 1, "mask_target_slots": 300, "mask_low_water_slots": 150,
                            "mask_segment_slots": 64, "timeout": 600, "ready_timeout_s": 900}
    opts.update(kw)
    prov = LocalPackProvisioner({MODEL: provider.pack_dir}, variants={VARIANT: vdir})
    return OpenAI(api_key=key, provisioner=prov, **opts)


@pytest.fixture(scope="module")
def vclient(vprovider: Provider, variant: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory
            ) -> Iterator[Any]:
    c = _client(vprovider, vprovider.new_key("variant"), tmp_path_factory.mktemp("sdk-variant-client"), variant[0])
    try:
        yield c
    finally:
        c.close()


def variant_reference(pack_dir: Path, vdir: Path, body: dict[str, Any]) -> dict[str, Any]:
    """The gateway's plaintext reference of the variant (``mode = "plain"``, the hybrid schedule)."""
    import asyncio

    import httpx

    from pgw.gateway import ApiKeyStore, GatewayModelConfig, GatewaySettings, create_app

    keys = ApiKeyStore(None)
    key = keys.create("ref")[1]
    model = GatewayModelConfig(name=VARIANT, pack_path=pack_dir, mode="plain", schedule="fused2", ring="K56A12C53",
                               head_mode="provider_int8", fused2_local_qkv0=True, float_ops="native",
                               fused2_variant_path=vdir)
    settings = GatewaySettings(models=[model], admin_token="ref-admin-token-0123456789", allow_dev_modes=True,
                               default_max_tokens=8)
    app = create_app(settings, key_store=keys)
    req = {k: v for k, v in body.items() if k != "extra_body"}
    req.update(body.get("extra_body") or {})

    async def run() -> dict[str, Any]:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://ref.test",
                                         timeout=300) as c:
                r = await c.post("/v1/chat/completions", json={"model": VARIANT, "messages": PROMPT, **req},
                                 headers={"Authorization": f"Bearer {key}"})
                assert r.status_code == 200, r.text
                return dict(r.json())

    return asyncio.run(run())


def test_provider_advertises_the_variant(vclient: Any, vprovider: Provider, variant: tuple[Path, Any]) -> None:
    import asyncio

    _vdir, v = variant
    assert VARIANT in [m.id for m in vclient.models.list().data]
    s = vclient._engine.session  # type: ignore[attr-defined]
    e, b = s.model_entry(VARIANT), s.model_entry(MODEL)
    assert e is not None and b is not None
    assert e["fingerprint"] == v.fingerprint != b["fingerprint"] and e["variant"]["base_fingerprint"] == b["fingerprint"]
    assert e["schedules"] == ["standard", "fused"] and e["variant"]["label"]
    assert b["schedules"] == ["standard", "fused"]  # the base keeps its own entries
    served = asyncio.run(vclient._engine._served_fingerprints(s))  # type: ignore[attr-defined]  # /pgw/v1/models
    assert v.fingerprint in served and b["fingerprint"] in served


def test_variant_tables_route_streams_verified_files(vclient: Any, variant: tuple[Path, Any], tmp_path: Path) -> None:
    """The provider's table route (what ``ProviderProvisioner`` downloads, streamed): the same bytes, its SHA-256
    header, and the client's verification against the pin; an unknown file or variant is refused."""
    import hashlib

    from pgw.modelpack.variant import VARIANT_FILES, load_variant

    vdir, v = variant
    s = vclient._engine.session  # type: ignore[attr-defined]
    out = tmp_path / "dl"
    out.mkdir()
    with s.http_client(timeout_s=60) as c:
        for name in VARIANT_FILES:
            with c.stream("GET", f"/pgw/v1/provision/variants/{v.fingerprint}/{name}") as r:
                assert r.status_code == 200
                data = b"".join(r.iter_bytes())
                assert r.headers["PGW-Sha256"] == hashlib.sha256(data).hexdigest()
            assert data == (vdir / name).read_bytes()
            (out / name).write_bytes(data)
        assert c.get(f"/pgw/v1/provision/variants/{v.fingerprint}/manifest.json").status_code >= 400
        assert c.get(f"/pgw/v1/provision/variants/{'ab' * 32}/variant.json").status_code == 404
    v2, _ = load_variant(out, base_fingerprint=v.base_fingerprint, expected_fingerprint=v.fingerprint)
    assert v2 == v


def test_variant_answers_are_exact_and_differ_from_the_base(vclient: Any, vprovider: Provider,
                                                            variant: tuple[Path, Any]) -> None:
    vdir, v = variant
    r = vclient.chat.completions.create(model=VARIANT, messages=PROMPT, **GREEDY)
    assert r.model == VARIANT
    ref = variant_reference(vprovider.pack_dir, vdir, GREEDY)
    assert _lpc(r) == ref["choices"][0]["logprobs"]["content"]  # bit for bit, top-3 alternatives included
    base = fused_reference(vprovider.pack_dir, GREEDY)
    assert _lpc(r) != base["choices"][0]["logprobs"]["content"]  # a different model
    st = vclient.status()["models"][VARIANT]
    assert st["schedule"] == "fused" and st["schedule_decision"]["requested"] == "fused"
    f2 = st["fused2"]
    assert f2["variant"] == VARIANT and f2["variant_fingerprint"] == v.fingerprint
    assert f2["base_fingerprint"] == v.base_fingerprint
    assert st["integrity_failures"] == 0


def test_variant_trips_per_token(vclient: Any, variant: tuple[Path, Any]) -> None:
    eng = vclient._engine  # type: ignore[attr-defined]
    rt = eng.models[VARIANT].runtime
    be, prov = rt.backend, rt.backend.provider
    L = int(rt.model.num_layers)
    S = L - len(variant[1].parallel)

    def run(n: int) -> int:
        c0 = prov.calls
        r = vclient.chat.completions.create(model=VARIANT, messages=PROMPT, temperature=0, max_tokens=n,
                                            extra_body={"ignore_eos": True})
        assert r.usage.completion_tokens == n
        return int(prov.calls - c0)

    c2, c6 = run(2), run(6)
    assert c6 - c2 == (L + S) * 4, (c2, c6, L, S)  # L + S trips per decode pass (base fused: 2L)
    assert rt.fused2_info["trips_per_token"] == L + S
    assert be.f2.checks >= be.f2.trips > 0
    st = vclient.status()["models"][VARIANT]
    assert st["fused2"]["native_decode"] is True
    assert st["native"]["decode_native"] is True and st["native"]["trip_native"] is True
    assert st["fused2"]["channel_trips"] > 0


def test_variant_tamper_is_caught(vprovider: Provider, variant: tuple[Path, Any],
                                  tmp_path_factory: pytest.TempPathFactory) -> None:
    from pgw.sdk.errors import IntegrityError, PGWAPIError

    c = _client(vprovider, vprovider.new_key("variant-tamper"), tmp_path_factory.mktemp("v-tamper"), variant[0])
    flag = vprovider.tamper_file
    try:
        c.chat.completions.create(model=VARIANT, messages=PROMPT, temperature=0, max_tokens=2)
        flag.write_text("1")
        with pytest.raises((IntegrityError, PGWAPIError)):
            c.chat.completions.create(model=VARIANT, messages=PROMPT, temperature=0, max_tokens=2)
        assert c.status()["models"][VARIANT]["integrity_failures"] >= 1
    finally:
        flag.unlink(missing_ok=True)
        c.close()


def test_variant_pin_mismatch_and_refusals(vprovider: Provider, variant: tuple[Path, Any],
                                           tmp_path_factory: pytest.TempPathFactory,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk import provisioning
    from pgw.sdk.errors import PGWAPIError

    vdir, _v = variant
    c = _client(vprovider, vprovider.new_key("variant-spec"), tmp_path_factory.mktemp("v-spec"), vdir,
                speculation="draft_head")
    try:
        with pytest.raises(PGWAPIError, match="variant"):
            c.chat.completions.create(model=VARIANT, messages=PROMPT, temperature=0, max_tokens=2)
    finally:
        c.close()
    monkeypatch.setitem(provisioning.PINNED_MODELS, VARIANT,
                        provisioning.ModelPin("test/variant", "0" * 40, "ab" * 32, variant_of=MODEL))
    c = _client(vprovider, vprovider.new_key("variant-pin"), tmp_path_factory.mktemp("v-pin"), vdir)
    try:
        with pytest.raises(PGWAPIError, match=r"pins|fingerprint"):
            c.chat.completions.create(model=VARIANT, messages=PROMPT, temperature=0, max_tokens=2)
    finally:
        c.close()


@pytest.mark.parametrize("mode", ["draft", "tree"])
def test_variant_with_draft_model_speculation_is_exact(vprovider: Provider, variant: tuple[Path, Any],
                                                       tmp_path_factory: pytest.TempPathFactory, mode: str) -> None:
    """``speculation="draft"`` on a model variant (its hybrid fused schedule, stale-attention layers): a local draft
    model (here the test pack itself, the same tokenizer) drafts; the answer is bit for bit the variant's plaintext
    reference, every decode pass carries exactly ``spec_rows`` rows per trip, and drafts are accepted."""
    vdir, _v = variant
    body = {**GREEDY, "max_tokens": 10}
    c = _client(vprovider, vprovider.new_key(f"variant-{mode}"), tmp_path_factory.mktemp(f"v-{mode}"), vdir,
                speculation=mode, spec_rows=3, draft_pack_path=vprovider.pack_dir, mask_target_slots=600,
                mask_low_water_slots=300)
    try:
        r = c.chat.completions.create(model=VARIANT, messages=PROMPT, **body)
        ref = variant_reference(vprovider.pack_dir, vdir, body)
        assert _lpc(r) == ref["choices"][0]["logprobs"]["content"]
        rt = c._engine.models[VARIANT].runtime  # type: ignore[attr-defined]
        assert rt.generator.spec_rows == 3 and rt.generator.spec_strict and rt.draft_model is not None
        assert (rt.generator.spec_tree is not None) == (mode == "tree")
        prov = rt.backend.provider
        prov.record = []
        r2 = c.chat.completions.create(model=VARIANT, messages=PROMPT, **body)
        assert _lpc(r2) == _lpc(r)
        trips = int(rt.fused2_info["trips_per_token"])
        rows = [n for _, n, _ in prov.record]
        decode = rows[-trips:]  # the last pass (a dummy pass): spec_rows rows per trip (a trip may go out in pieces)
        assert decode and set(decode) <= {1, 2, 3}, rows
        assert rt.generator.spec_stats["spec_accepted"] > 0
        st = c.status()["models"][VARIANT]
        assert st["schedule"] == "fused" and st["integrity_failures"] == 0
    finally:
        c.close()


def test_defaults_unchanged() -> None:
    from pgw.sdk.options import MODEL_VARIANTS, SDKOptions

    o = SDKOptions()
    assert o.schedule == "standard"
    assert "qwen2.5-7b-instruct-fast" in MODEL_VARIANTS and MODEL_VARIANTS["qwen2.5-7b-instruct-fast"] == \
        "qwen2.5-7b-instruct"


def test_fused_schedule_uses_the_full_pack(tmp_path: Path) -> None:
    # the fused tables fold the (public) int8 weights: a provisioned model's weight-free gateway pack lacks them,
    # so the fused schedule reads the verified full pack kept for the factory (same fingerprint)
    from types import SimpleNamespace

    from pgw.core.errors import ConfigError
    from pgw.provision.pack import LINEAR_META_FILE
    from pgw.sdk.engine import fused_pack_path

    gw, full = tmp_path / "gw", tmp_path / "full"
    gw.mkdir()
    (gw / LINEAR_META_FILE).write_bytes(b"")
    assert fused_pack_path(SimpleNamespace(pack_path=gw, factory_pack_path=full)) == full
    with pytest.raises(ConfigError, match="int8 weights"):
        fused_pack_path(SimpleNamespace(pack_path=gw, factory_pack_path=None))
    assert fused_pack_path(SimpleNamespace(pack_path=full, factory_pack_path=None)) == full  # a local full pack
