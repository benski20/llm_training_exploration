"""``POST /c/ndm/<op>`` on the browser channel (:mod:`pgw.service.browser_ndm`): off by default, and when on:
the session token, the framing, the reply keys, the budget, and one real mask request through the route whose
reply the client accepts and whose products are ``W8 r``.

The tests that compute need the kernels (``PGW_NDM_LIB``, or ``rust/pgw-ndm/target/release/libpgw_ndm.so``).
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pgw.core import RING_K40_A12
from pgw.core.errors import ConfigError
from pgw.wire import ComputeResponse, ErrorResponse
from tests.service.conftest import make_req, rand_x
from tests.service.test_browser_channel import WS, _ok, _signup, browser
from tests.service.test_ndm_kernels import Client, _lib_path

pytestmark = pytest.mark.asyncio
needs_lib = pytest.mark.skipif(_lib_path() is None, reason="libpgw_ndm.so is not built")


def _body(head: dict[str, Any], payload: bytes = b"") -> bytes:
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + payload


def _parse(raw: bytes) -> tuple[dict[str, Any], bytes]:
    (n,) = struct.unpack_from("<I", raw)
    return json.loads(raw[4:4 + n]), raw[4 + n:]


@pytest.fixture
def ndm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    path = _lib_path()
    assert path is not None
    monkeypatch.setenv("PGW_BROWSER_NDM", "1")
    monkeypatch.setenv("PGW_NDM_LIB", path)
    monkeypatch.setenv("PGW_BROWSER_NDM_THREADS", "2")
    monkeypatch.setenv("PGW_BROWSER_NDM_CACHE_MB", "64")


async def test_off_by_default_nothing_changes(tmp_path: Path, tiny_pack_dir: Path, monkeypatch: pytest.MonkeyPatch
                                              ) -> None:
    monkeypatch.delenv("PGW_BROWSER_NDM", raising=False)
    async with browser(tmp_path, tiny_pack_dir) as b:
        assert b.chan.ndm is None
        assert "ndm" not in (await b.http.get("/c/config")).json()
        tok = (await _signup(b))["token"]
        r = await b.http.post("/c/ndm/key", content=_body({"fp": "x", "slots": 64}),
                              headers={"authorization": f"Bearer {tok}"})
        assert r.status_code in (404, 405)  # the path is reserved and answers like any unknown address


async def test_on_needs_the_kernels(tmp_path: Path, tiny_pack_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_BROWSER_NDM", "1")
    monkeypatch.delenv("PGW_NDM_LIB", raising=False)
    with pytest.raises(ConfigError, match="PGW_NDM_LIB"):
        async with browser(tmp_path, tiny_pack_dir):
            pass


@needs_lib
async def test_token_framing_and_shapes(tmp_path: Path, tiny_pack_dir: Path, ndm_env: None) -> None:
    async with browser(tmp_path, tiny_pack_dir) as b:
        cfg = (await b.http.get("/c/config")).json()
        assert cfg["ndm"] is True
        fp = cfg["fingerprint"]
        key_bytes = 64 * 110592

        async def post(op: str, body: bytes, token: str | None) -> Any:
            h = {"authorization": f"Bearer {token}"} if token else {}
            return await b.http.post(f"/c/ndm/{op}", content=body, headers=h)

        r = await post("key", _body({"fp": fp, "slots": 64}, bytes(key_bytes)), None)
        assert r.status_code == 401 and r.json()["error"] == "token_required"
        r = await post("key", _body({"fp": fp, "slots": 64}, bytes(key_bytes)), "not-a-token")
        assert r.status_code == 401
        tok = (await _signup(b))["token"]
        assert (await post("nothing", _body({}), tok)).status_code == 404
        assert (await post("key", b"\x01", tok)).status_code == 400
        assert (await post("key", struct.pack("<I", 9999) + b"{}", tok)).status_code == 400
        assert (await post("key", _body({"slots": 64}), tok)).status_code == 400  # no model named
        assert (await post("key", _body({"fp": "0" * 64, "slots": 64}), tok)).status_code == 403
        assert (await post("key", _body({"fp": fp, "slots": 32}, bytes(key_bytes)), tok)).status_code == 400
        assert (await post("key", _body({"fp": fp, "slots": 64}, bytes(100)), tok)).status_code == 400
        # a session holds two reply keys; the oldest goes
        kids = []
        for _ in range(3):
            r = await post("key", _body({"fp": fp, "slots": 64}, bytes(key_bytes)), tok)
            assert r.status_code == 200, r.text
            kids.append(r.json()["key"])
        mid = b.chan.ndm._provider(fp).mats.decoder_ids[0]
        _m, _n, _mp, n_pad = b.chan.ndm._provider(fp).pads(mid)
        ok_len = bytes(n_pad * 15 * 7)
        r = await post("masks", _body({"fp": fp, "key": kids[0], "matrix": mid, "slots": 15}, ok_len), tok)
        assert r.status_code == 409 and r.json()["error"] == "no_key"
        r = await post("masks", _body({"fp": fp, "key": kids[2], "matrix": "nope", "slots": 15}, ok_len), tok)
        assert r.status_code == 400
        r = await post("masks", _body({"fp": fp, "key": kids[2], "matrix": mid, "slots": 15}, ok_len[:-1]), tok)
        assert r.status_code == 400
        r = await post("masks", _body({"fp": fp, "key": kids[2], "matrix": mid, "slots": 65}, ok_len), tok)
        assert r.status_code == 400
        r = await post("apply", _body({"fp": fp, "matrix": mid, "rows": 1}, bytes(n_pad * 4)), tok)
        assert r.status_code == 400  # lookups are for the embedding table only
        # another session cannot use this session's key
        tok2 = (await _signup(b, "bob@example.org"))["token"]
        r = await post("masks", _body({"fp": fp, "key": kids[2], "matrix": mid, "slots": 15}, ok_len), tok2)
        assert r.status_code == 409
        assert (await post("drop", _body({"key": kids[2]}), tok)).status_code == 200
        r = await post("masks", _body({"fp": fp, "key": kids[2], "matrix": mid, "slots": 15}, ok_len), tok)
        assert r.status_code == 409


@needs_lib
async def test_a_mask_request_through_the_route_is_exact_and_charged(tmp_path: Path, tiny_pack_dir: Path,
                                                                     ndm_env: None) -> None:
    from pgw.service.ndm_provider import NdmLib

    path = _lib_path()
    assert path is not None
    async with browser(tmp_path, tiny_pack_dir, rows_per_day=40, rows_per_minute=1000) as b:
        fp = (await b.http.get("/c/config")).json()["fingerprint"]
        tok = (await _signup(b))["token"]
        auth = {"authorization": f"Bearer {tok}"}
        prov = b.chan.ndm._provider(fp)
        mid = prov.mats.decoder_ids[0]
        m, n, _m_pad, _n_pad = prov.pads(mid)
        w = prov.mats.get(mid).astype(np.int64)
        hint = prov.hint(mid)  # the publisher's job; public
        cl = Client(NdmLib(path), 64, 14, fp.encode())
        h = cl.matrix(mid, m, n, hint, hashlib.sha256(hint).digest())
        assert h >= 0
        key = cl.group(bytes(range(32)))
        r = await b.http.post("/c/ndm/key", content=_body({"fp": fp, "slots": 64}, key), headers=auth)
        assert r.status_code == 200, r.text
        kid = r.json()["key"]
        bodies = cl.request(h, 3)
        used0 = (await b.chan._account(b.chan.signer.verify(tok).account_id)).used
        r = await b.http.post("/c/ndm/masks", content=_body({"fp": fp, "key": kid, "matrix": mid, "slots": 17}, bodies),
                              headers=auth)
        assert r.status_code == 200, r.text
        head, reply = _parse(r.content)
        assert set(head["ms"]) >= {"operand", "gemm", "keyswitch", "total"}
        assert cl.finish(h, reply) == 0
        rr, wr = cl.take(h)
        assert np.array_equal(wr.astype(np.int64), (rr.astype(np.int64) @ w.T) % (1 << 32))
        # the same request with short bodies (3 bytes per value for the mask rows): exact, charged the same
        cl.ex.pgw_ndm_group_end()
        key = cl.group(bytes(range(1, 33)))
        kid2 = (await b.http.post("/c/ndm/key", content=_body({"fp": fp, "slots": 64}, key), headers=auth)).json()["key"]
        short = cl.request_short(h, 3)
        assert len(short) == _n_pad * (3 * 3 + 14 * 7)
        for bad_head, bad_body in (({"short": 18}, short), ({"short": 3}, short[:-1]), ({"short": True}, short),
                                   ({"short": 2}, short), ({}, short)):
            rb = await b.http.post("/c/ndm/masks", content=_body({"fp": fp, "key": kid2, "matrix": mid, "slots": 17,
                                                                  **bad_head}, bad_body), headers=auth)
            assert rb.status_code == 400, (bad_head, rb.text)
        rs = await b.http.post("/c/ndm/masks", content=_body({"fp": fp, "key": kid2, "matrix": mid, "slots": 17,
                                                              "short": 3}, short), headers=auth)
        assert rs.status_code == 200, rs.text
        assert cl.finish(h, _parse(rs.content)[1]) == 0
        rr, wr = cl.take(h)
        assert np.array_equal(wr.astype(np.int64), (rr.astype(np.int64) @ w.T) % (1 << 32))
        used_short = (await b.chan._account(b.chan.signer.verify(tok).account_id)).used
        # charged by the stream's own counters: row_cost * max(slots, d / 2) * m_pad / decoder_rows budget rows
        assert used_short - used0 == pytest.approx(2 * 4.0 * 32 * prov.pads(mid)[2] / prov.mats.decoder_rows)
        used0 = used_short - (used_short - used0) / 2
        used1 = used_short
        assert used1 - used0 == pytest.approx(4.0 * 32 * prov.pads(mid)[2] / prov.mats.decoder_rows)
        # ... and refused when the day's allowance is used up
        cl.ex.pgw_ndm_group_end()
        last = None
        for _ in range(200):
            last = await b.http.post("/c/ndm/masks", content=_body({"fp": fp, "key": kid, "matrix": mid, "slots": 17},
                                                                   bodies), headers=auth)
            if last.status_code != 200:
                break
        assert last is not None and last.status_code == 429 and last.json()["error"] == "budget_exhausted"
        assert "retry-after" in last.headers
        cl.ex.pgw_ndm_close()


async def _head_request(b: Any) -> tuple[Any, Any, float]:
    """One row for the masked LM head of the served model on the stream: the answer, and the budget rows charged."""
    head = next(m for m in b.state.registry.models() if getattr(m, "base_fingerprint", None))
    lid = next(k for k in (str(s.id.key) for s in head.specs) if k.endswith("lm_head"))
    n = next(int(s.in_features) for s in head.specs if str(s.id.key) == lid)
    tok = (await _signup(b))["token"]
    account = b.chan.signer.verify(tok).account_id
    ws = WS(b.surface)
    _ok(await ws.hello(tok))
    resp = await ws.call(make_req(str(head.fingerprint), RING_K40_A12, [(lid, rand_x(1, n, RING_K40_A12))], rid="h"))
    await ws.close()
    used = (await b.chan._account(account)).used
    return resp, head, used


async def test_the_stream_refuses_the_masked_head_unless_the_experiment_is_on(
        tmp_path: Path, tiny_pack_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_BROWSER_NDM", raising=False)
    async with browser(tmp_path, tiny_pack_dir, service={"masked_head": "also"}) as b:
        resp, _head, used = await _head_request(b)
        assert isinstance(resp, ErrorResponse) and resp.code == "permission_denied" and used == 0


@needs_lib
async def test_the_stream_serves_the_masked_head_when_the_experiment_is_on(
        tmp_path: Path, tiny_pack_dir: Path, ndm_env: None) -> None:
    async with browser(tmp_path, tiny_pack_dir, service={"masked_head": "also"}) as b:
        resp, _head, used = await _head_request(b)
        assert isinstance(resp, ComputeResponse)
        assert used == pytest.approx(0.5)  # a head row: half a budget row
        # a fingerprint nobody serves is refused as before
        tok = (await _signup(b, "eve@example.org"))["token"]
        ws = WS(b.surface)
        _ok(await ws.hello(tok))
        err = await ws.call(make_req("0" * 64, RING_K40_A12, [("0.down", rand_x(1, 128, RING_K40_A12))], rid="no"))
        assert isinstance(err, ErrorResponse) and err.code == "permission_denied"
        await ws.close()


async def test_device_settings() -> None:
    from pgw.service.browser_ndm import NdmSettings

    base = {"PGW_NDM_LIB": "/nowhere/libpgw_ndm.so"}
    s = NdmSettings.from_env(base)
    assert (s.device, s.strategy, s.vram_mb, s.store_dir, s.store_gb) == ("cpu", "recompute", 0, "", 0.0)
    s = NdmSettings.from_env({**base, "PGW_BROWSER_NDM_DEVICE": "cuda:1", "PGW_BROWSER_NDM_STRATEGY": "mix",
                              "PGW_BROWSER_NDM_VRAM_MB": "24000", "PGW_BROWSER_NDM_STORE_DIR": "/data/ndm",
                              "PGW_BROWSER_NDM_STORE_GB": "60"})
    assert (s.device, s.strategy, s.vram_mb, s.store_dir, s.store_gb) == ("cuda:1", "mix", 24000, "/data/ndm", 60.0)
    for bad in ({"PGW_BROWSER_NDM_DEVICE": "gpu"}, {"PGW_BROWSER_NDM_DEVICE": "cuda", "PGW_BROWSER_NDM_STRATEGY": "ram"},
                {"PGW_BROWSER_NDM_DEVICE": "cuda", "PGW_BROWSER_NDM_STRATEGY": "disk"},  # no directory
                {"PGW_BROWSER_NDM_STRATEGY": "mix"},  # the CPU provider has no strategies
                {"PGW_BROWSER_NDM_DEVICE": "cuda", "PGW_BROWSER_NDM_VRAM_MB": "-1"}):
        with pytest.raises(ConfigError):
            NdmSettings.from_env({**base, **bad})


@needs_lib
@pytest.mark.parametrize("strategy", ["recompute", "disk", "mix"])
async def test_the_torch_provider_behind_the_route_gives_what_the_client_accepts(
        tmp_path: Path, tiny_pack_dir: Path, ndm_env: None, monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
    # PGW_BROWSER_NDM_DEVICE=torch-cpu: the GPU provider's code on CPU torch; route, framing and client unchanged
    from pgw.service.ndm_provider import NdmLib, NdmProvider
    from pgw.service.ndm_torch import TorchNdmProvider

    monkeypatch.setenv("PGW_BROWSER_NDM_DEVICE", "torch-cpu")
    monkeypatch.setenv("PGW_BROWSER_NDM_STRATEGY", strategy)
    if strategy == "mix":
        monkeypatch.setenv("PGW_BROWSER_NDM_VRAM_MB", "64")
    if strategy != "recompute":
        monkeypatch.setenv("PGW_BROWSER_NDM_STORE_DIR", str(tmp_path / "operands"))
    path = _lib_path()
    assert path is not None
    async with browser(tmp_path, tiny_pack_dir) as b:
        fp = (await b.http.get("/c/config")).json()["fingerprint"]
        auth = {"authorization": f"Bearer {(await _signup(b))['token']}"}
        prov = b.chan.ndm._provider(fp)
        assert isinstance(prov, TorchNdmProvider) and prov.strategy == strategy
        rust = NdmProvider(NdmLib(path), prov.mats, threads=2, cache_bytes=0)
        mid = prov.mats.decoder_ids[0]
        m, n, _m_pad, _n_pad = prov.pads(mid)
        w = prov.mats.get(mid).astype(np.int64)
        hint = rust.hint(mid)
        cl = Client(NdmLib(path), 64, 14, fp.encode())
        h = cl.matrix(mid, m, n, hint, hashlib.sha256(hint).digest())
        for seed in (bytes(range(32)), bytes(range(1, 33))):  # the second group uses what the first one left
            key = cl.group(seed)
            r = await b.http.post("/c/ndm/key", content=_body({"fp": fp, "slots": 64}, key), headers=auth)
            assert r.status_code == 200, r.text
            bodies = cl.request(h, 3)
            r = await b.http.post("/c/ndm/masks", headers=auth, content=_body(
                {"fp": fp, "key": r.json()["key"], "matrix": mid, "slots": 17}, bodies))
            assert r.status_code == 200, r.text
            head, reply = _parse(r.content)
            assert set(head["ms"]) >= {"operand", "gemm", "keyswitch", "total"}
            assert reply == rust.masks(mid, rust.unpack_key(key), bodies, 17)[0]  # the Rust provider's bytes
            assert cl.finish(h, reply) == 0
            rr, wr = cl.take(h)
            assert np.array_equal(wr.astype(np.int64), (rr.astype(np.int64) @ w.T) % (1 << 32))
            cl.ex.pgw_ndm_group_end()
        if strategy == "disk":
            assert prov.store is not None and mid in prov.store.files
        if strategy == "mix":
            assert prov.cached_rows() == prov.pads(mid)[2]
        cl.ex.pgw_ndm_close()


@needs_lib
async def test_mask_requests_of_two_sessions_share_one_pass_over_the_operand(
        tmp_path: Path, tiny_pack_dir: Path, ndm_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import time

    from pgw.service.ndm_provider import NdmLib, NdmProvider

    wait = 1.5
    monkeypatch.setenv("PGW_BROWSER_NDM_DEVICE", "torch-cpu")
    monkeypatch.setenv("PGW_BROWSER_NDM_BATCH_WAIT_MS", str(int(1e3 * wait)))
    monkeypatch.setenv("PGW_BROWSER_NDM_BATCH_MAX", "2")
    path = _lib_path()
    assert path is not None
    async with browser(tmp_path, tiny_pack_dir) as b:
        fp = (await b.http.get("/c/config")).json()["fingerprint"]
        route = b.chan.ndm
        prov = route._provider(fp)
        rust = NdmProvider(NdmLib(path), prov.mats, threads=2, cache_bytes=0)
        mids = prov.mats.decoder_ids[:3]
        cl = Client(NdmLib(path), 64, 14, fp.encode())
        rng = np.random.default_rng(3)
        people = []
        for i, mail in enumerate(("ann@example.org", "bob@example.org", "cyd@example.org")):
            auth = {"authorization": f"Bearer {(await _signup(b, mail))['token']}"}
            wire = cl.group(bytes([i]) * 32)
            cl.ex.pgw_ndm_group_end()
            r = await b.http.post("/c/ndm/key", content=_body({"fp": fp, "slots": 64}, wire), headers=auth)
            people.append((auth, r.json()["key"], rust.unpack_key(wire)))
        ann, bob, cyd = people

        async def ask(who: Any, mid: str, slots: int = 9, delay: float = 0.0) -> float:
            """One mask request; the reply must be the Rust provider's bytes. Returns the seconds it took."""
            auth, kid, beta = who
            bodies = rng.integers(0, 256, size=prov.pads(mid)[3] * slots * 7, dtype=np.uint8).tobytes()
            await asyncio.sleep(delay)
            t0 = time.monotonic()
            r = await b.http.post("/c/ndm/masks", headers=auth, content=_body(
                {"fp": fp, "key": kid, "matrix": mid, "slots": slots}, bodies))
            dt = time.monotonic() - t0
            assert r.status_code == 200, r.text
            assert _parse(r.content)[1] == rust.masks(mid, beta, bodies, slots)[0]
            return dt

        def passes() -> tuple[float, float]:
            return route.seconds.get("mask_passes", 0.0), route.seconds.get("mask_requests_in_passes", 0.0)

        # nobody else is on the way: answered at once, alone
        assert await ask(bob, mids[0]) < wait and passes() == (1, 1)
        # ann is at the second matrix, bob (who just had the first) arrives a moment later: one pass for both,
        # and with different slot counts
        took = await asyncio.gather(ask(ann, mids[1], 9), ask(bob, mids[1], 21, delay=0.3))
        assert passes() == (2, 3) and max(took) < wait
        # ann goes on; bob could still come but does not: she is held for the bounded wait, not longer
        dt = await ask(ann, mids[2])
        assert 0.8 * wait <= dt < wait + 3 and passes() == (3, 4)
        # a request for an earlier matrix is never held (nobody is behind it); two requests of ONE session are
        # two passes; and a pass takes at most PGW_BROWSER_NDM_BATCH_MAX requests
        took = await asyncio.gather(ask(ann, mids[0]), ask(ann, mids[0], 5))
        assert passes() == (5, 6) and max(took) < wait
        took = await asyncio.gather(ask(ann, mids[0]), ask(bob, mids[0]), ask(cyd, mids[0]))
        assert passes() == (7, 9)
        # each request was charged as alone
        for auth, _kid, _beta in people:
            acct = await b.chan._account(b.chan.signer.verify(auth["authorization"].split()[1]).account_id)
            assert acct.used > 0
        cl.ex.pgw_ndm_close()
