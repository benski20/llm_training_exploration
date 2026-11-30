"""End to end on CPU: a laptop client whose masks come from a customer mask box (``mask_box=``).

The real provider process (TLS, TCP+TLS trip lane), a real mask box (``pgw.maskbox``: HTTPS with a self-signed,
pinned certificate) and a client given only the pairing string. The client pairs, pulls and audits the box's
segments into its own store, starts **no** local mask factory, and answers bit-identically to the plaintext
reference of the gateway path.

* ``source="encrypted"`` (the default): the box enrolls with its own SDK key and runs the laptop's encrypted pks-v3
  factory (the provider's maskgen computes on ciphertexts; no GPU at the customer), standard and fused schedules.
* ``source="plain"`` (opt-in, GPU boxes; here the CPU with ``allow_cpu``): ``W8 r`` on the box, standard (masked
  head, p31) and fused (K56 pair masks, p61 check words).

A client whose box is unreachable fails clearly and never falls back silently.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.sdk.conftest import MODEL, Provider, free_port, start_provider, stop_provider
from tests.sdk.test_e2e_cpu import GREEDY, PROMPT, SAMPLED, _reference
from tests.sdk.test_fused_schedule import FUSED_ENV, fused_reference, pks_provider  # noqa: F401 - a fixture

pytestmark = pytest.mark.timeout(1800)


def _start_box(root: Path, **kw: Any) -> Any:
    from pgw.maskbox.server import BoxConfig, MaskBox

    return MaskBox(BoxConfig(state_dir=root, host="127.0.0.1", port=0, stock_slots=512, segment_slots=128,
                             poll_s=0.2, **kw)).start()


@pytest.fixture(scope="module")
def box(sdk_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    """A plain box on the CPU (the GPU path's arithmetic)."""
    b = _start_box(tmp_path_factory.mktemp("mbox"), source="plain", packs=(sdk_pack_dir,), device="cpu",
                   allow_cpu=True)
    try:
        yield b
    finally:
        b.stop()


def _encrypted_box(provider: Provider, root: Path, **kw: Any) -> Any:
    """An encrypted box with two worker processes (segments made outside the box process)."""
    from pgw.sdk import LocalPackProvisioner

    kw.setdefault("workers", 2)
    return _start_box(root, source="encrypted", api_key=provider.new_key("maskbox"),
                      provisioner=LocalPackProvisioner({MODEL: provider.pack_dir}), **kw)


@pytest.fixture(scope="module")
def ebox(provider: Provider, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    b = _encrypted_box(provider, tmp_path_factory.mktemp("mbox-enc"))
    try:
        yield b
    finally:
        b.stop()


def _pairing(box: Any) -> str:
    from pgw.maskbox.common import PairingString

    code = box.registry.create_code(max_uses=4)
    return PairingString("127.0.0.1", box.port, box.cert_sha256[:32], code.secret).format()


def _client(provider: Provider, key: str, root: Path, pairing: str, **kw: Any) -> Any:
    from pgw import OpenAI
    from pgw.sdk import LocalPackProvisioner

    opts: dict[str, Any] = {"cache_dir": root / "cache", "state_dir": root / "state", "mask_box": pairing,
                            "mask_target_slots": 400, "mask_low_water_slots": 200, "timeout": 300,
                            "ready_timeout_s": 600}
    opts.update(kw)
    return OpenAI(api_key=key, provisioner=LocalPackProvisioner({MODEL: provider.pack_dir}), **opts)


def _no_local_factory(c: Any) -> None:
    eng = c._engine
    h = eng.models[MODEL]
    assert h.factory is None and h.mask_box is not None
    fdir = eng.layout.factory_dir(eng.key.key_id_hex)
    assert not list(fdir.glob("*/factory.log")) and not list(fdir.glob("*/owner.lock"))
    st = c.status()["models"][MODEL]
    assert "factory" not in st and st["mask_box"]["box_status"] == "ready", st.get("mask_box")


def _lane(box: Any, c: Any) -> Any:
    return box.lanes[c.status()["models"][MODEL]["mask_box"]["lane"]]


def test_encrypted_box_completion_is_bit_identical(provider: Provider, ebox: Any,
                                                   tmp_path_factory: pytest.TempPathFactory) -> None:
    """The default source: the box runs pks-v3 with the provider's maskgen for the laptop (no GPU anywhere at the
    customer); the laptop makes no masks and answers exactly."""
    root = tmp_path_factory.mktemp("mb-enc-client")
    # masked_head off: the tiny model's 260-token head is not a pks-v3 shape (out % 32); real models' heads are
    c = _client(provider, provider.new_key(), root, _pairing(ebox), masked_head="off")
    try:
        r = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
        ref = _reference(provider.pack_dir, GREEDY, head_mode="gateway")
        assert r.to_dict()["choices"][0]["logprobs"]["content"] == ref["choices"][0]["logprobs"]["content"]
        _no_local_factory(c)
        lane = _lane(ebox, c)
        assert lane.slots > 0 and getattr(lane.gen, "remote", None) is not None  # the encrypted backend
        assert lane.spec.check_field == "p31" and not lane.spec.masked_head
        # bytes per slot: the box <-> provider pks-v3 traffic (what each laptop moved before) vs the sealed
        # segment the laptop now pulls from the box (printed for the report; tiny shapes)
        assert ebox.workers == 2 and ebox.status()["workers"]["workers"] == 2  # made by the worker processes
        up, down = lane.bytes_up, lane.bytes_down  # the workers' provider traffic
        assert up > 0 and down > 0
        print(f"\nmask box bytes per slot (tiny model): provider pks-v3 up {up / lane.slots:.0f} + down "
              f"{down / lane.slots:.0f}; laptop <- box sealed {lane.gen.bytes_per_slot}")
        mb = c.status()["mask_box"]
        assert mb["imported_slots"] > 0 and mb["audit"]["audited_slots"] >= mb["imported_slots"]
        # the box enrolled with its own installation and built the pks-v3 hint itself
        assert list((ebox.state / "provider-cache" / "models").glob("*/hint/*")), "no hint on the box"
        assert not list((root / "cache" / "models").glob("*/hint/*")), "the laptop built a hint"
    finally:
        c.close()


def test_plain_box_completion_is_bit_identical(provider: Provider, box: Any,
                                               tmp_path_factory: pytest.TempPathFactory) -> None:
    root = tmp_path_factory.mktemp("mb-client")
    pairing = _pairing(box)
    c = _client(provider, provider.new_key(), root, pairing)
    try:
        r = c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
        ref = _reference(provider.pack_dir, GREEDY)
        assert r.choices[0].message.content == ref["choices"][0]["message"]["content"]
        assert r.to_dict()["choices"][0]["logprobs"]["content"] == ref["choices"][0]["logprobs"]["content"]
        s = c.chat.completions.create(model=MODEL, messages=PROMPT, **SAMPLED)
        ref_s = _reference(provider.pack_dir, SAMPLED)
        assert s.to_dict()["choices"][0]["logprobs"]["content"] == ref_s["choices"][0]["logprobs"]["content"]
        _no_local_factory(c)
        full = c.status()
        st = full["models"][MODEL]
        assert st["masked_head"] is True and st["native"]["prime_check"] is True
        assert st["verified_requests"] >= 2 and st["integrity_failures"] == 0
        mb = full["mask_box"]
        assert mb["paired"] and mb["reachable"] and mb["imported_slots"] > 0 and mb["quarantined"] is None
        assert mb["audit"]["mode"] == "full" and mb["audit"]["audited_slots"] >= mb["imported_slots"]
        assert pairing.rsplit(":", 1)[1] not in str(full)  # the pairing secret never appears in the status
        lane = _lane(box, c)  # the masked-head pack's p31 lane
        assert lane.spec.masked_head and lane.spec.check_field == "p31" and lane.slots > 0
    finally:
        c.close()
    from pgw.sdk.cli import status_report  # pgw sdk status shows the box (from the files the client wrote)

    rep = status_report(root / "cache", root / "state")
    assert rep["sessions"][0]["mask_box"]["imported_slots"] > 0


def test_speculation_is_on_by_default_and_exact(provider: Provider, box: Any, monkeypatch: pytest.MonkeyPatch,
                                                tmp_path_factory: pytest.TempPathFactory) -> None:
    """With a mask box and no ``speculation`` option the client runs ``speculation="draft"`` with 4 rows per pass
    (4 masks per pass, from the box) and answers bit-identically to the plain reference (speculation off). The test
    model is the draft model's name, which stays off by default: the rule is patched so this tiny model drafts for
    itself (its own pack as the draft)."""
    import pgw.sdk.draft_models as dm

    monkeypatch.setattr(dm, "draft_model_for", lambda model: "tiny-draft")
    root = tmp_path_factory.mktemp("mb-spec")
    c = _client(provider, provider.new_key(), root, _pairing(box), draft_pack_path=provider.pack_dir)
    try:
        assert c.options.speculation == "draft" and c.options.spec_rows == 4 and c.options.speculation_auto
        for body in (GREEDY, SAMPLED):
            r = c.chat.completions.create(model=MODEL, messages=PROMPT, **body)
            ref = _reference(provider.pack_dir, body)
            assert r.to_dict()["choices"][0]["logprobs"]["content"] == ref["choices"][0]["logprobs"]["content"]
        _no_local_factory(c)
        h = c._engine.models[MODEL]
        assert int(getattr(h.runtime.config, "spec_rows", 0) or 0) == 4
        st = c.status()["models"][MODEL]["mask_box"]
        assert st["slots_per_token"] == 4
        lid = c.status()["mask_box"]["laptop_id"]
        assert box.cap(lid, st["lane"]) == 4 * box.cfg.stock_slots  # the box sizes this laptop's outbox for it
    finally:
        c.close()


def test_unreachable_box_fails_clearly(provider: Provider, tmp_path_factory: pytest.TempPathFactory) -> None:
    from pgw.maskbox.common import PairingString
    from pgw.sdk.errors import APIConnectionError

    root = tmp_path_factory.mktemp("mb-down")
    dead = PairingString("127.0.0.1", free_port(), "a" * 32, "s" * 32).format()
    c = _client(provider, provider.new_key(), root, dead, mask_wait_s=60)
    try:
        t0 = time.monotonic()
        with pytest.raises(APIConnectionError) as ei:
            c.chat.completions.create(model=MODEL, messages=PROMPT, **GREEDY)
        assert "mask box at 127.0.0.1" in str(ei.value) and "unreachable" in str(ei.value)
        assert time.monotonic() - t0 < 120
        assert c._engine.models[MODEL].factory is None  # no silent local fallback
        assert c.status()["mask_box"]["reachable"] is False
    finally:
        c.close()


def test_encrypted_box_needs_the_sdk_key(tmp_path: Path) -> None:
    from pgw.core.errors import ConfigError
    from pgw.maskbox.server import BoxConfig, MaskBox

    with pytest.raises(ConfigError, match="SDK key"):
        MaskBox(BoxConfig(state_dir=tmp_path / "b", host="127.0.0.1", port=0))


# ---- the fused schedule (K56 pair masks, p61 check words) ---------------------------------------------------------
@pytest.fixture(scope="module")
def fprovider(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[Provider]:
    pytest.importorskip("pgw_fast")
    p = start_provider(tmp_path_factory.mktemp("mb-fused-provider"), sdk_pack_dir, pki, extra_env=FUSED_ENV)
    try:
        yield p
    finally:
        stop_provider(p)


def _fused(provider: Provider, box: Any, root: Path) -> None:
    fast = {**GREEDY, "max_tokens": 8}
    c = _client(provider, provider.new_key(), root, _pairing(box), schedule="fused", mask_target_slots=300,
                mask_low_water_slots=150, timeout=600, ready_timeout_s=900)
    try:
        r = c.chat.completions.create(model=MODEL, messages=PROMPT, **fast)
        ref = fused_reference(provider.pack_dir, fast)
        assert r.to_dict()["choices"][0]["logprobs"]["content"] == ref["choices"][0]["logprobs"]["content"]
        _no_local_factory(c)
        st = c.status()["models"][MODEL]
        assert st["schedule"] == "fused" and st["integrity_failures"] == 0
        lane = _lane(box, c)
        assert lane.spec.schedule == "fused2" and lane.spec.check_field == "p61" and lane.slots > 0
        assert c.status()["mask_box"]["audit"]["audited_slots"] > 0
    finally:
        c.close()


def test_fused_schedule_from_plain_box_is_bit_identical(fprovider: Provider, box: Any,
                                                        tmp_path_factory: pytest.TempPathFactory) -> None:
    _fused(fprovider, box, tmp_path_factory.mktemp("mb-fused"))


def test_fused_schedule_from_encrypted_box_is_bit_identical(pks_provider: Provider,  # noqa: F811
                                                            tmp_path_factory: pytest.TempPathFactory) -> None:
    """The laptops' default (the fused schedule of qwen2.5-7b-instruct-fast) on the default encrypted box: K56 pair
    masks by the top-digit plan from ordinary K32 maskgen items, the hint from the provider's verified ``H``
    (forced: on a CPU with an int8 GEMM ``auto`` builds it on the box, :func:`pgw.maskbox.encrypted.box_hint_source`;
    the next test)."""
    b = _encrypted_box(pks_provider, tmp_path_factory.mktemp("mbox-enc-fused"), hint="provider")
    try:
        _fused(pks_provider, b, tmp_path_factory.mktemp("mb-enc-fused"))
        lane = next(iter(b.lanes.values()))
        assert getattr(lane.gen, "he", None) is not None  # the encrypted digit-split products
        metas = list((b.state / "provider-cache" / "models").glob("*/hint-fused/*/meta.json"))
        assert metas and json.loads(metas[0].read_text()).get("source") == "provider-verified"
    finally:
        b.stop()


def test_fused_schedule_encrypted_box_hint_auto(pks_provider: Provider,  # noqa: F811
                                                tmp_path_factory: pytest.TempPathFactory) -> None:
    """``hint="auto"`` (the box's default): on a CPU with an exact int8 GEMM the box builds the fused pks-v3 hint
    itself (no 44 GB stream of the provider's ``H`` at 7B), else it takes the provider's verified ``H``; masks are
    exact either way. One worker process."""
    from pgw.maskbox.encrypted import box_hint_source

    want = box_hint_source("auto", True)
    b = _encrypted_box(pks_provider, tmp_path_factory.mktemp("mbox-enc-fused-auto"), workers=1)
    try:
        _fused(pks_provider, b, tmp_path_factory.mktemp("mb-enc-fused-auto"))
        metas = list((b.state / "provider-cache" / "models").glob("*/hint-fused/*/meta.json"))
        assert metas
        assert (json.loads(metas[0].read_text()).get("source") == "provider-verified") == (want == "provider")
    finally:
        b.stop()
