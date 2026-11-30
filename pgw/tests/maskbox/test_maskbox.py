"""The customer mask box (pgw.maskbox): pairing, per-laptop outboxes, back-pressure and the laptop's audit.

A real box (HTTPS, self-signed certificate, the plain factory on the CPU with ``allow_cpu``) on loopback with the
tiny pack; laptops are real mask stores with recipient keys.
"""

from __future__ import annotations

import base64
import json
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pgw.core.errors import AuthError, ConfigError, IntegrityError
from pgw.maskbox.common import BoxHTTP, BoxHTTPError, LaneSpec, PairingString
from pgw.maskbox.registry import Registry

pytestmark = pytest.mark.timeout(600)

RING = "K32A12C27"


# ---- pairing string ---------------------------------------------------------------------------------------------
def test_pairing_string_round_trip_and_no_secret_in_repr() -> None:
    p = PairingString("maskbox.corp.example.com", 8470, "ab" * 16, "s" * 32)
    assert PairingString.parse(p.format()) == p
    assert "s" * 32 not in repr(p)
    v6 = PairingString("fd00::5", 8470, "cd" * 16, "x" * 32)
    assert v6.format().startswith("pgwmb1:[fd00::5]:8470:")
    assert PairingString.parse(v6.format()) == v6
    for bad in ("", "pgwmb2:h:1:" + "a" * 32 + ":" + "s" * 32, "pgwmb1:h:0:" + "a" * 32 + ":" + "s" * 32,
                "pgwmb1:h:8470:" + "a" * 31 + ":" + "s" * 32, "pgwmb1:h:8470:" + "a" * 32 + ":short",
                "pgwmb1:bad host:8470:" + "a" * 32 + ":" + "s" * 32):
        with pytest.raises(ConfigError) as ei:
            PairingString.parse(bad)
        assert "s" * 32 not in ei.value.message


# ---- registry ---------------------------------------------------------------------------------------------------
def _recipient_pub() -> bytes:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    return X25519PrivateKey.generate().public_key().public_bytes(serialization.Encoding.Raw,
                                                                 serialization.PublicFormat.Raw)


def test_pairing_code_is_hashed_at_rest_and_single_use(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "box")
    code = reg.create_code(max_uses=1)
    raw = (tmp_path / "box" / "registry.json").read_text()
    assert code.secret not in raw
    assert hashlib_sha(code.secret) in raw
    assert stat.S_IMODE(os.stat(tmp_path / "box" / "registry.json").st_mode) == 0o600
    lid, token = reg.pair(code.secret, store_id="ab" * 16, recipient_public=_recipient_pub(), name="laptop-a")
    assert token not in (tmp_path / "box" / "registry.json").read_text()
    with pytest.raises(AuthError):  # used up
        reg.pair(code.secret, store_id="cd" * 16, recipient_public=_recipient_pub())
    assert reg.authenticate(f"Bearer {token}")[0] == lid
    other = "B" if token.endswith("A") else "A"  # a token that differs in its last character
    for bad in (None, "", "Bearer x", f"Bearer {token}x", f"Bearer {token[:-1]}{other}", "Basic abc"):
        with pytest.raises(AuthError):
            reg.authenticate(bad)


def hashlib_sha(s: str) -> str:
    import hashlib

    return hashlib.sha256(s.encode()).hexdigest()


def test_pairing_code_max_uses_expiry_and_revoke(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "box")
    multi = reg.create_code(max_uses=2)
    reg.pair(multi.secret, store_id="11" * 16, recipient_public=_recipient_pub())
    reg.pair(multi.secret, store_id="22" * 16, recipient_public=_recipient_pub())
    with pytest.raises(AuthError):
        reg.pair(multi.secret, store_id="33" * 16, recipient_public=_recipient_pub())
    short = reg.create_code(expires_in_s=0.05)
    time.sleep(0.1)
    with pytest.raises(AuthError):
        reg.pair(short.secret, store_id="44" * 16, recipient_public=_recipient_pub())
    rev = reg.create_code(max_uses=5)
    reg.revoke_code(rev.id)
    with pytest.raises(AuthError):
        reg.pair(rev.secret, store_id="55" * 16, recipient_public=_recipient_pub())
    states = {c["id"]: c["state"] for c in reg.list_codes()}
    assert states == {multi.id: "used up", short.id: "expired", rev.id: "revoked"}
    with pytest.raises(AuthError):
        reg.pair("not-a-code-" + "x" * 30, store_id="66" * 16, recipient_public=_recipient_pub())
    with pytest.raises(ConfigError):  # a weak (small-order) recipient key is refused
        reg.pair(reg.create_code().secret, store_id="77" * 16, recipient_public=bytes(32))


def test_revoked_laptop_token_stops_working(tmp_path: Path) -> None:
    reg = Registry(tmp_path / "box")
    lid, token = reg.pair(reg.create_code().secret, store_id="ab" * 16, recipient_public=_recipient_pub())
    reg.revoke_laptop(lid)
    with pytest.raises(AuthError):
        reg.authenticate(f"Bearer {token}")
    assert lid not in reg.laptops()


def test_lane_spec_validation() -> None:
    fp = "a" * 64
    ok = LaneSpec(fp, fp, RING, "p31", masked_head=True, model="m")
    assert LaneSpec.from_dict(ok.to_dict()) == ok and len(ok.key) == 16
    assert LaneSpec(fp, fp, RING, "p31", masked_head=True, model="other").key == ok.key  # the name is informational
    assert LaneSpec(fp, fp, RING, "ring", masked_head=True).key != ok.key
    for kw in ({"check_field": "p61"}, {"schedule": "fused3"}, {"fingerprint": "xyz"},
               {"schedule": "fused2", "check_field": "p61", "masked_head": True}):
        with pytest.raises(ConfigError):
            LaneSpec(**{"fingerprint": fp, "pack_fingerprint": fp, "ring": RING, "check_field": "p31", **kw})
    with pytest.raises(ConfigError):
        LaneSpec.from_dict({**ok.to_dict(), "evil": 1})


# ---- a real box -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def box(tiny_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Any]:
    from pgw.maskbox.server import BoxConfig, MaskBox

    b = MaskBox(BoxConfig(state_dir=tmp_path_factory.mktemp("box"), packs=(tiny_pack_dir,), device="cpu",
                          allow_cpu=True, host="127.0.0.1", port=0, stock_slots=96, segment_slots=32, source="plain",
                          poll_s=0.2)).start()
    try:
        yield b
    finally:
        b.stop()


def _pairing(box: Any, **kw: Any) -> PairingString:
    code = box.registry.create_code(**kw)
    return PairingString("127.0.0.1", box.port, box.cert_sha256[:32], code.secret)


class Laptop:
    """A laptop's mask store (recipient key) paired with the box."""

    def __init__(self, root: Path, box: Any, lane: LaneSpec | None):
        from pgw.maskbox.client import pair
        from pgw.maskstore import FileKeyProvider, MaskStore, RecipientKeyPair

        self.rec = RecipientKeyPair.generate(root / "recipient.key")
        self.store = MaskStore.open(root / "store", FileKeyProvider(root / "kek", create=True), recipient=self.rec)
        self.p = _pairing(box)
        self.pairing = pair(self.p, store_id=self.store.store_id, recipient_public=self.rec.public_bytes(),
                            name=root.name, lanes=[lane] if lane else [])
        from pgw.maskstore.partner import TrustedPartners

        self.store.trusted_partners = TrustedPartners([self.pairing.signing_public_key])
        self.http = BoxHTTP.from_pairing(self.p, token=self.pairing.token)

    def close(self) -> None:
        self.store.close()


def _lane(tiny_pack_dir: Path, check_field: str = "p31") -> LaneSpec:
    from pgw.modelpack import ModelPack

    pk = ModelPack.open(tiny_pack_dir, verify="fingerprint")
    fp = str(pk.fingerprint)
    pk.close()
    return LaneSpec(fp, fp, RING, check_field, model="tiny")


def _wait(pred: Any, timeout_s: float = 120.0) -> None:
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < timeout_s, "timed out"
        time.sleep(0.1)


@pytest.fixture(scope="module")
def laptops(box: Any, tiny_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Laptop]]:
    lane = _lane(tiny_pack_dir)
    out = [Laptop(tmp_path_factory.mktemp(f"laptop-{n}"), box, lane) for n in ("a", "b")]
    try:
        yield out
    finally:
        for lap in out:
            lap.close()


def test_hello_and_wrong_pin_is_refused(box: Any) -> None:
    ok = BoxHTTP("127.0.0.1", box.port, box.cert_sha256[:32])
    assert ok.json("GET", "/hello")["box_id"] == box.box_id
    wrong = BoxHTTP("127.0.0.1", box.port, "0" * 32)
    with pytest.raises(IntegrityError):
        wrong.json("GET", "/hello")
    from pgw.maskbox.client import pair

    with pytest.raises(IntegrityError):  # the secret is never sent to a box with another certificate
        pair(PairingString("127.0.0.1", box.port, "0" * 32, "s" * 32), store_id="ab" * 16,
             recipient_public=_recipient_pub())


def test_pairing_over_https_refuses_bad_codes(box: Any) -> None:
    from pgw.maskbox.client import pair

    bad = PairingString("127.0.0.1", box.port, box.cert_sha256[:32], "x" * 32)
    with pytest.raises(BoxHTTPError) as ei:
        pair(bad, store_id="ab" * 16, recipient_public=_recipient_pub())
    assert ei.value.status == 401


def test_outbox_is_per_laptop(box: Any, laptops: list[Laptop]) -> None:
    a, b = laptops
    _wait(lambda: len(a.http.json("GET", "/outbox")["segments"]) >= 1 and
          len(b.http.json("GET", "/outbox")["segments"]) >= 1)
    la = a.http.json("GET", "/outbox")["segments"]
    lb = b.http.json("GET", "/outbox")["segments"]
    assert {s["name"] for s in la}.isdisjoint({s["name"] for s in lb})
    other = lb[0]["name"]
    # A cannot fetch or delete B's segment: names resolve in A's own outbox only
    with pytest.raises(BoxHTTPError) as ei:
        a.http.download(f"/outbox/{other}", Path(a.store.root) / "x.part")
    assert ei.value.status == 404
    with pytest.raises(BoxHTTPError) as ei2:
        a.http.json("DELETE", f"/outbox/{other}")
    assert ei2.value.status == 404
    assert other in {s["name"] for s in b.http.json("GET", "/outbox")["segments"]}
    for path in ("/outbox/..%2f..%2fregistry.json", "/outbox/%2e%2e%2fsigning.key"):
        with pytest.raises(BoxHTTPError):
            a.http.json("GET", path)
    with pytest.raises(BoxHTTPError) as ei3:
        BoxHTTP("127.0.0.1", box.port, box.cert_sha256[:32]).json("GET", "/outbox")
    assert ei3.value.status == 401
    # every segment is sealed to its own laptop and bound to its store
    from pgw.factory.sinks import read_segment_header

    h = read_segment_header(box.outbox(b.pairing.laptop_id) / other)
    assert h["destination"] == b.store.store_id


def test_back_pressure_and_lowest_stock_first(box: Any, laptops: list[Laptop]) -> None:
    from pgw.core.ring import RingParams

    a, b = laptops
    lane = next(iter(box.lanes.values()))
    # the outbox never holds more than stock_slots (96) per laptop and lane
    _wait(lambda: all(box.sink(lap.pairing.laptop_id, box.registry.laptops()[lap.pairing.laptop_id])
                      .available_slots(lane.spec.fingerprint, RingParams.from_name(RING)) >= 96 for lap in laptops))
    time.sleep(1.0)
    for lap in laptops:
        rec = box.registry.laptops()[lap.pairing.laptop_id]
        assert box.sink(lap.pairing.laptop_id, rec).available_slots(lane.spec.fingerprint,
                                                                    RingParams.from_name(RING)) <= 96
    assert box._pick(box._sync()) is None  # everything full: nothing to make
    # with room for both, the laptop reporting the smaller store stock comes first
    box.report_stock(a.pairing.laptop_id, {lane.spec.key: 5000})
    box.report_stock(b.pairing.laptop_id, {lane.spec.key: 0})
    saved = box.cfg.stock_slots
    box.cfg.stock_slots = 10**6
    try:
        lid, _rec, _ln = box._pick(box._sync())
        assert lid == b.pairing.laptop_id
    finally:
        box.cfg.stock_slots = saved


def test_pull_audit_import_and_delete(box: Any, laptops: list[Laptop], tiny_pack_dir: Path) -> None:
    from pgw.maskbox.audit import SegmentAuditor
    from pgw.maskbox.client import pull_round

    a = laptops[0]
    lane = _lane(tiny_pack_dir)
    aud = SegmentAuditor(lane, tiny_pack_dir)
    before = a.http.json("GET", "/outbox")["segments"]
    assert before
    res = pull_round(a.http, Path(a.store.root).parent / "inbox", lanes={(lane.fingerprint, RING): lane},
                     stock=lambda ln: sum(i.slots_available for i in a.store.inventory(ln.fingerprint, ln.ring)),
                     target=lambda ln: 64, import_one=lambda p: str(a.store.import_segment(p)),
                     audit_one=lambda ln, p: aud.audit(p, a.rec))
    assert res and all(r.ok for r in res), res
    assert sum(r.slots for r in res) >= 64 - 32  # pulled up to the target (back-pressure on the laptop side)
    assert aud.segments == len(res)
    got = sum(i.slots_available for i in a.store.inventory(lane.fingerprint, RING))
    assert got == sum(r.slots for r in res)
    after = {s["name"] for s in a.http.json("GET", "/outbox")["segments"]}
    assert not ({r.name for r in res} & after)  # retired on the box after the import
    st = a.http.json("GET", "/status")
    assert st["lanes"][lane.key]["status"] == "ready" and st["lanes"][lane.key]["slots_per_s"] > 0


def _forged_segment(box: Any, lap: Laptop, tiny_pack_dir: Path, tamper: str) -> Path:
    """A segment signed by the box's own key, sealed to the laptop's store, with a chosen error."""
    import torch

    from pgw.core.prng import new_seed
    from pgw.factory.generator import MaskGenerator
    from pgw.factory.sinks import ExportSink
    from pgw.modelpack import ModelPack

    pack = ModelPack.open(tiny_pack_dir, verify="fingerprint", components=("linears",))
    gen = MaskGenerator(pack, RING, device="cpu", check_field="p31")
    sink = ExportSink(Path(lap.store.root).parent / f"forge-{tamper}", lap.rec.public_bytes(),
                      signing_key=box.signing_key, destination_store_id=lap.store.store_id)
    seed = new_seed()
    slots = 8
    w = sink.writer(gen.fingerprint, gen.ring, gen.specs, slots=slots, seed=seed, checks=1, chunk_slots=8,
                    factory_id="forger", check_field="p31")
    first = True
    for item in gen.generate(seed, slots, checks=1, chunk_slots=8):
        wr, uw = item.wr.clone(), item.uw.clone()
        if first and tamper == "wr_kernel_of_u":
            # an error the box can choose with u . e = 0 (mod p): the laptop's online p31 check cannot see it
            from pgw.core.freivalds import P31, prime_check_vectors

            u = prime_check_vectors(seed, 1, item.wr.shape[1], item.id.key)[0].tolist()
            e = [0] * len(u)
            e[1] = 1
            e[0] = (-u[1] * pow(u[0], -1, P31)) % P31
            assert sum(ui * ei for ui, ei in zip(u, e, strict=True)) % P31 == 0
            wr[0] = (wr[0] + torch.tensor(e, dtype=torch.int64)) & ((1 << 32) - 1)
        elif first and tamper == "uw":
            uw[0, 0] = (uw[0, 0] + 1) % (2**31 - 1)
        first = False
        w.write_linear(item.id, wr, uw)
    w.commit()
    pack.close()
    (out,) = sink.segments()
    return Path(out.path)


@pytest.mark.parametrize("tamper", ["wr_kernel_of_u", "uw"])
def test_audit_catches_a_malicious_box(box: Any, laptops: list[Laptop], tiny_pack_dir: Path, tamper: str) -> None:
    from pgw.maskbox.audit import SegmentAuditor

    a = laptops[0]
    path = _forged_segment(box, a, tiny_pack_dir, tamper)
    from pgw.maskstore.format import SegmentFile
    from pgw.maskstore.partner import read_signature

    with SegmentFile(path) as src:  # the forgery carries a valid box signature for this store
        a.store.trusted_partners.verify(src.header_raw, src.header.segment_id, read_signature(path))
    with pytest.raises(IntegrityError) as ei:
        SegmentAuditor(_lane(tiny_pack_dir), tiny_pack_dir).audit(path, a.rec)
    assert ("W r" in ei.value.message) if tamper.startswith("wr") else ("u W" in ei.value.message)
    with pytest.raises(IntegrityError):  # "sample" audits the only chunk too
        SegmentAuditor(_lane(tiny_pack_dir), tiny_pack_dir, mode="sample").audit(path, a.rec)


def test_audit_refuses_a_segment_of_another_lane(box: Any, laptops: list[Laptop], tiny_pack_dir: Path) -> None:
    from pgw.maskbox.audit import SegmentAuditor

    a = laptops[0]
    path = _forged_segment(box, a, tiny_pack_dir, "none")
    with pytest.raises(IntegrityError):
        SegmentAuditor(_lane(tiny_pack_dir, check_field="ring"), tiny_pack_dir).audit(path, a.rec)


def test_lane_the_box_cannot_serve_is_reported(box: Any, laptops: list[Laptop]) -> None:
    a = laptops[0]
    other = LaneSpec("b" * 64, "c" * 64, RING, "p31", model="absent-model")
    a.http.json("POST", "/lanes", {"lane": other.to_dict()})
    st = a.http.json("GET", "/status")["lanes"][other.key]
    assert st["status"] == "failed" and "has no pack" in st["error"]
    # laptop B never sees A's lanes
    b = laptops[1]
    assert other.key not in b.http.json("GET", "/status")["lanes"]


def test_link_quarantines_the_box_after_a_failed_audit(box: Any, tiny_pack_dir: Path, tmp_path: Path) -> None:
    """The SDK's link: pairs from the string, pulls, audits; a forged segment quarantines the box (persisted)."""
    from pgw.maskbox.audit import SegmentAuditor
    from pgw.maskstore import FileKeyProvider, MaskStore, RecipientKeyPair
    from pgw.sdk.maskbox import MaskBoxLink

    rec = RecipientKeyPair.generate(tmp_path / "recipient.key")
    store = MaskStore.open(tmp_path / "store", FileKeyProvider(tmp_path / "kek", create=True), recipient=rec)
    lane = _lane(tiny_pack_dir)
    link = MaskBoxLink(_pairing(box), state_file=tmp_path / "maskbox.json", store=store, work_dir=tmp_path / "w",
                       poll_s=0.2)
    try:
        link.add_lane(lane, target_slots=48, auditor=SegmentAuditor(lane, tiny_pack_dir))
        link.start()
        _wait(lambda: link.imported_slots >= 32)
        assert link.paired and link.reachable and link.trouble(lane.key) is None
        st = json.loads((tmp_path / "maskbox.json").read_text())
        assert stat.S_IMODE(os.stat(tmp_path / "maskbox.json").st_mode) == 0o600
        assert st["token"] and "secret" not in st and link.pairing.secret not in json.dumps(st)
        pub = link.public()
        text = json.dumps(pub)
        assert st["token"] not in text and '"token"' not in text and link.pairing.secret not in text
        # the box now hands out a forged segment (signed with its key) for this laptop
        lid = st["laptop_id"]
        lap = type("L", (), {"store": store, "rec": rec})()
        forged = _forged_segment(box, lap, tiny_pack_dir, "wr_kernel_of_u")
        outbox = box.outbox(lid)
        for f in (forged.with_name(forged.name + ".sig"), forged):
            os.replace(f, outbox / ("000-" + f.name))
        link._targets[lane.key] = 10**6  # want everything
        link.want()
        _wait(lambda: link.quarantined is not None)
        assert "quarantined" in (link.trouble(lane.key) or "")
        assert json.loads((tmp_path / "maskbox.json").read_text())["quarantined"]["reason"]
        n = link.imported_segments
        time.sleep(1.0)
        assert link.imported_segments == n  # nothing more is taken from it
    finally:
        link.stop()
        store.close()


def test_link_reports_an_unreachable_box(tmp_path: Path) -> None:
    from pgw.maskstore import FileKeyProvider, MaskStore, RecipientKeyPair
    from pgw.sdk.maskbox import MaskBoxLink
    from tests.sdk.conftest import free_port

    rec = RecipientKeyPair.generate(tmp_path / "recipient.key")
    store = MaskStore.open(tmp_path / "store", FileKeyProvider(tmp_path / "kek", create=True), recipient=rec)
    p = PairingString("127.0.0.1", free_port(), "a" * 32, "s" * 32)
    link = MaskBoxLink(p, state_file=tmp_path / "maskbox.json", store=store, work_dir=tmp_path / "w", poll_s=0.2)
    try:
        link.start()
        _wait(lambda: link.reachable is False, 30)
        why = link.trouble()
        assert why is not None and "unreachable" in why and "127.0.0.1" in why
    finally:
        link.stop()
        store.close()


def test_options_and_join_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pgw.sdk.maskbox import joined_mask_box, write_joined
    from pgw.sdk.options import SDKOptions

    monkeypatch.delenv("PGW_MASK_BOX", raising=False)
    s = PairingString("maskbox.corp.example.com", 8470, "ab" * 16, "s" * 32).format()
    assert SDKOptions.from_env(state_dir=tmp_path).mask_box is None
    p = write_joined(tmp_path, s)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600 and joined_mask_box(tmp_path) == s
    o = SDKOptions.from_env(state_dir=tmp_path)
    assert o.mask_box == s and s not in repr(o)
    assert SDKOptions.from_env(state_dir=tmp_path, mask_box="off").mask_box is None
    monkeypatch.setenv("PGW_MASK_BOX", "pgwmb1:bad")
    with pytest.raises(ValueError, match="mask_box"):
        SDKOptions.from_env(state_dir=tmp_path)
    monkeypatch.setenv("PGW_MASK_BOX", s)
    with pytest.raises(ValueError, match="factory_weights"):
        SDKOptions.from_env(state_dir=tmp_path, factory_weights="stream")


def test_cli_pairing_code_and_laptops(box: Any, laptops: list[Laptop]) -> None:
    from click.testing import CliRunner

    from pgw.cli.main import cli

    r = CliRunner().invoke(cli, ["maskbox", "pairing-code", "--state", str(box.state), "--max-uses", "3",
                                 "--expires-in", "2h", "--note", "team"])
    assert r.exit_code == 0, r.output
    line = r.stdout.strip().splitlines()[0]
    p = PairingString.parse(line)
    assert p.port == box.port and box.cert_sha256.startswith(p.pin)
    assert p.secret not in (box.state / "registry.json").read_text()
    lst = CliRunner().invoke(cli, ["maskbox", "pairing-code", "--state", str(box.state), "--list"])
    assert "uses 0/3" in lst.output and p.secret not in lst.output
    laps = CliRunner().invoke(cli, ["maskbox", "laptops", "--state", str(box.state), "--json"])
    d = json.loads(laps.output)
    assert {lap.pairing.laptop_id for lap in laptops} <= set(d)
    assert "token" not in laps.output and all("token_sha256" not in v for v in d.values())
    box.write_status()
    st = CliRunner().invoke(cli, ["maskbox", "status", "--state", str(box.state)])
    assert st.exit_code == 0 and "ready" in st.output
    # a third pairing with the 3-use code works; the base64 key round trip is the box's signing key
    from pgw.maskbox.client import pair

    res = pair(p, store_id="99" * 16, recipient_public=_recipient_pub())
    assert res.signing_public_key == box.signing_key.public_bytes()
    assert base64.b64encode(res.signing_public_key).decode() == json.loads(
        (box.state / "box.json").read_text())["signing_public_key"]


def test_speculation_is_on_by_default_with_a_mask_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from pgw.sdk.engine import Engine
    from pgw.sdk.options import SDKOptions

    monkeypatch.delenv("PGW_MASK_BOX", raising=False)
    monkeypatch.delenv("PGW_SPECULATION", raising=False)
    s = PairingString("maskbox.corp.example.com", 8470, "ab" * 16, "s" * 32).format()
    off = SDKOptions.from_env(state_dir=tmp_path)
    assert off.speculation == "off" and not off.speculation_auto
    on = SDKOptions.from_env(state_dir=tmp_path, mask_box=s)
    assert (on.speculation, on.spec_rows, on.speculation_auto) == ("draft", 4, True)
    assert SDKOptions.from_env(state_dir=tmp_path, mask_box=s, spec_rows=3).spec_rows == 3
    explicit = SDKOptions.from_env(state_dir=tmp_path, mask_box=s, speculation="off")
    assert explicit.speculation == "off" and not explicit.speculation_auto
    monkeypatch.setenv("PGW_SPECULATION", "lookup")
    assert SDKOptions.from_env(state_dir=tmp_path, mask_box=s).speculation == "lookup"
    monkeypatch.delenv("PGW_SPECULATION")

    def mode(opts: Any, model: str) -> str:
        return str(Engine._spec_mode(SimpleNamespace(options=opts), model))  # type: ignore[arg-type]

    assert mode(on, "qwen2.5-7b-instruct") == "draft" and mode(on, "qwen2.5-7b-instruct-fast") == "draft"
    assert mode(on, "qwen2.5-0.5b-instruct") == "off"  # the model is the draft itself
    assert mode(off, "qwen2.5-7b-instruct") == "off"
    forced = SDKOptions.from_env(state_dir=tmp_path, mask_box=s, speculation="draft")
    assert mode(forced, "qwen2.5-0.5b-instruct") == "draft"  # explicit: the engine's own refusal applies


def test_box_schedules_by_reported_stock_target_and_masks_per_token(box: Any, laptops: list[Laptop]) -> None:
    lane = next(ln for ln in box.lanes.values() if ln.status == "ready")
    a, b = laptops
    key = lane.spec.key
    box.report_stock(a.pairing.laptop_id, {key: {"have": 10, "target": 400, "per_token": 4}})
    box.report_stock(b.pairing.laptop_id, {key: 7})  # an int alone is the stock
    assert box.cap(a.pairing.laptop_id, key) == 4 * box.cfg.stock_slots
    assert box.cap(b.pairing.laptop_id, key) == box.cfg.stock_slots
    pick = box._pick(box._sync())  # A has room (4x the outbox) and is below its target: A is filled first
    assert pick is not None and pick[0] == a.pairing.laptop_id
    # a laptop that holds its target plus a full outbox's worth gets nothing more
    box.report_stock(a.pairing.laptop_id, {key: {"have": 10**6, "target": 400, "per_token": 4}})
    pick = box._pick(box._sync())
    assert pick is None or pick[0] != a.pairing.laptop_id
    st = box.status()["laptops"][a.pairing.laptop_id]["lanes"][key]
    assert st["outbox_cap"] == 4 * box.cfg.stock_slots and st["reported_target"] == 400
    assert st["slots_per_token"] == 4 and box.status()["slots_per_s"] > 0
