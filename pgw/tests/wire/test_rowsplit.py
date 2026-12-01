"""Row split, the parts (``docs/sdk/row-split.md``): the shared layout, a registry that loads one slice, the
native channel group and the provider's refusal of another layout. End to end: ``tests/sdk/test_row_split.py``.

Bit identity is checked for ``n`` = 1, 2, 3, 4 and row counts that do not divide evenly: the slices of ``n``
shards, put together in row order, are byte for byte the product of the whole weight.
"""

from __future__ import annotations

import asyncio
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from pgw.core.errors import ConfigError, ProtocolError
from pgw.core.ring import RingParams
from pgw.core.rowsplit import ROW_SHARD_HEADER, format_row_shard, parse_row_shard, shard_bounds
from pgw.wire.rowsplit import merge_rows

RING = RingParams.from_name("K32A12C27")


# ---- the layout ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_bounds_cover_the_rows_in_order(n: int) -> None:
    from pgw.service.tensor_parallel import shard_bounds as tp_bounds

    for m in (n, n + 1, 7, 33, 100, 896, 1024, 5120, 7168, 27648, 55296, 151936, 152064):
        if m < n:
            continue
        b = shard_bounds(m, n)
        assert b == tp_bounds(m, n)  # one function for the split inside a provider and across providers
        assert len(b) == n and b[0][0] == 0 and b[-1][1] == m
        assert all(b[j][0] == b[j - 1][1] for j in range(1, n)) and all(m1 > m0 for m0, m1 in b)
        if m >= 16 * n:
            assert all(m0 % 16 == 0 for m0, _ in b)
    assert shard_bounds(55296, 2) == [(0, 27648), (27648, 55296)]  # 32B gate_up: gate on one provider, up on the other
    assert shard_bounds(100, 3) == [(0, 32), (32, 64), (64, 100)]
    assert shard_bounds(7, 2) == [(0, 3), (3, 7)]


def test_row_shard_strings() -> None:
    assert parse_row_shard("") == (0, 1) and parse_row_shard(None) == (0, 1)
    assert parse_row_shard(" 1/2 ") == (1, 2) and format_row_shard((3, 4)) == "3/4"
    for bad in ("2/2", "-1/2", "0/0", "0/17", "1", "a/b", "1/2/3"):
        with pytest.raises(ConfigError):
            parse_row_shard(bad)
    with pytest.raises(ConfigError):
        shard_bounds(3, 4)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("m", [7, 37, 100])
@pytest.mark.parametrize("rows", [1, 3])
def test_merge_puts_slices_back_in_row_order(n: int, m: int, rows: int) -> None:
    nb = 4
    y = np.random.default_rng(m * n + rows).integers(0, 256, size=(rows, m * nb), dtype=np.uint8)
    bounds = shard_bounds(m, n)
    parts = [y[:, m0 * nb:m1 * nb].tobytes() for m0, m1 in bounds]
    assert merge_rows(parts, rows, m, nb, bounds) == y.tobytes()
    with pytest.raises(ProtocolError):
        merge_rows([parts[0][:-1], *parts[1:]], rows, m, nb, bounds)


# ---- a registry that loads one slice -------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_sliced_registries_compute_the_slices_of_the_whole_product(n: int, tiny_pack_dir: Path) -> None:
    from pgw.service.registry import ModelRegistry

    whole = ModelRegistry("cpu", rings=[RING.name], verify="fingerprint", masked_head="also").load(tiny_pack_dir)
    regs = [ModelRegistry("cpu", rings=[RING.name], verify="fingerprint", masked_head="also", row_shard=f"{i}/{n}")
            for i in range(n)]
    shards = [r.load(tiny_pack_dir) for r in regs]
    heads = [next(m for m in r.models() if m.base_fingerprint) for r in regs]
    ref_reg = ModelRegistry("cpu", rings=[RING.name], verify="fingerprint", masked_head="also")
    ref_reg.load(tiny_pack_dir)
    ref_head = next(m for m in ref_reg.models() if m.base_fingerprint)
    assert all(s.row_shard == (i, n) and s.fingerprint == whole.fingerprint for i, s in enumerate(shards))
    assert all(h.fingerprint == ref_head.fingerprint for h in heads)  # the fingerprints do not depend on the split
    g = torch.Generator().manual_seed(7)
    for spec in ref_head.specs:  # every linear, the LM head last
        key, m, k = spec.id.key, int(spec.out_features), int(spec.in_features)
        bounds = shard_bounds(m, n)
        assert [int(h.linear_dims[key][0]) for h in heads] == [m1 - m0 for m0, m1 in bounds]
        assert all(h.full_out_features[key] == m for h in heads)
        for rows in (1, 3):
            x = torch.randint(0, RING.modulus, (rows, k), dtype=torch.int64, generator=g)
            want = ref_head.kernel(key).run(x, RING)
            got = torch.cat([h.kernel(key).run(x, RING) for h in heads], dim=1)
            assert torch.equal(got, want), (key, n, rows)
    assert sum(s.device_bytes for s in shards) == whole.device_bytes  # each machine holds its slice only


# ---- the provider's refusal ----------------------------------------------------------------------------
def _ask(guard: Any, path: str, headers: dict[str, str], kind: str = "http") -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": kind, "path": path, "method": "POST",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
    asyncio.run(guard(scope, receive, send))
    return sent


def test_guard_answers_only_its_own_layout() -> None:
    from pgw.service.row_shard import GUARDED_PATHS, RowShardGuard

    passed: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        passed.append(scope["path"])

    shard = RowShardGuard(app, (1, 2))
    whole = RowShardGuard(app, (0, 1))
    for path in sorted(GUARDED_PATHS):
        kind = "websocket" if path.endswith("/stream") else "http"
        passed.clear()
        assert _ask(shard, path, {ROW_SHARD_HEADER: "1/2"}, kind) == [] and passed == [path]
        for hdr in ({}, {ROW_SHARD_HEADER: "0/2"}, {ROW_SHARD_HEADER: "1/3"}, {ROW_SHARD_HEADER: "0/1"}):
            passed.clear()
            sent = _ask(shard, path, hdr, kind)
            assert not passed and sent, (path, hdr)
            if kind == "http":
                assert sent[0]["status"] == 400 and b"row" in sent[1]["body"]
            else:
                assert sent[0]["type"] == "websocket.close"
        passed.clear()
        assert _ask(whole, path, {}, kind) == [] and passed == [path]  # a provider of the whole model: as before
        assert _ask(whole, path, {ROW_SHARD_HEADER: "0/1"}, kind) == [] and len(passed) == 2
        passed.clear()
        assert _ask(whole, path, {ROW_SHARD_HEADER: "0/2"}, kind) and not passed  # the client expects a shard
    passed.clear()
    assert _ask(shard, "/pgw/v1/models", {}) == [] and passed == ["/pgw/v1/models"]  # the layout is public


# ---- the native channel group ----------------------------------------------------------------------------
fast = pytest.importorskip("pgw_fast")
needs_group = pytest.mark.skipif(not hasattr(getattr(fast, "TripChannel", None), "row_group"),
                                 reason="pgw_fast without row groups")

#: ``(n_in, m)`` of the stub model's linears: row counts that split unevenly, one below the alignment
LINEARS = [(5, 37), (3, 100), (4, 7), (6, 4096)]


def _product(linear: int, rows: int, body: bytes) -> np.ndarray:
    """A stand-in for ``W x``: ``y[r, j] = (j + 1) * sum(x[r]) + linear + r`` mod 2^32, as ``(rows, m)`` uint32."""
    n_in, m = LINEARS[linear]
    x = np.frombuffer(body, dtype="<u4").reshape(rows, n_in).astype(np.uint64)
    s = x.sum(axis=1, keepdims=True)
    j = np.arange(1, m + 1, dtype=np.uint64)[None, :]
    r = np.arange(rows, dtype=np.uint64)[:, None]
    return ((j * s + linear + r) & 0xFFFFFFFF).astype("<u4")


class _Shards:
    """``n`` lane listeners on Unix sockets, listener ``i`` answering with slice ``i`` of :func:`_product`."""

    def __init__(self, n: int, fault: dict[int, Any] | None = None):
        self.n = n
        self.dir = Path(tempfile.mkdtemp(prefix="pgwrs"))
        self.svcs: list[Any] = []
        self.fault = fault or {}
        for i in range(n):
            svc = fast.LaneService(str(self.dir / f"{i}.sock"), max_rows=8, executor=self._executor(i), max_items=16)
            svc.set_model(0, [(k, shard_bounds(m, n)[i][1] - shard_bounds(m, n)[i][0], "qkv") for k, m in LINEARS],
                          [(RING.name, 4)])
            self.svcs.append(svc)

    def _executor(self, i: int) -> Any:
        def ex(_model: int, linear: int, _ring: int, rows: int, body: bytes, _tenant: str, _left: float) -> Any:
            f = self.fault.get(i)
            if isinstance(f, int):
                return f
            m0, m1 = shard_bounds(LINEARS[linear][1], self.n)[i]
            y = _product(linear, rows, bytes(body))[:, m0:m1].copy()
            if f == "flip":
                y[0, 0] ^= 1
            return y.tobytes()
        return ex

    def channel(self) -> Any:
        chans = []
        for i, svc in enumerate(self.svcs):
            t = secrets.token_bytes(32)
            svc.add_ticket(t, "t", 0, 60.0)
            chans.append(fast.TripChannel.connect_service_uds(str(self.dir / f"{i}.sock"), t, 5.0, 8))
        if self.n == 1:
            return chans[0]
        return fast.TripChannel.row_group(chans, [m for _k, m in LINEARS], [4])

    def close(self) -> None:
        for s in self.svcs:
            s.stop(2.0)
        shutil.rmtree(self.dir, ignore_errors=True)


def _body(linear: int, rows: int, seed: int) -> bytes:
    k = LINEARS[linear][0]
    return np.random.default_rng(seed).integers(0, 1 << 32, size=rows * k, dtype=np.uint64).astype("<u4").tobytes()


@needs_group
@pytest.mark.parametrize("threads", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_group_replies_are_the_single_connection_replies(n: int, threads: bool,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    if threads:
        monkeypatch.setenv("PGW_ROW_SPLIT_THREADS", "1")
    else:
        monkeypatch.delenv("PGW_ROW_SPLIT_THREADS", raising=False)
    sh = _Shards(n)
    try:
        ch = sh.channel()
        try:
            assert ch.row_shards == n and ch.row_threads == ((n - 1) if threads and n > 1 else 0)
            trips = 0
            for linear in range(len(LINEARS)):
                m = LINEARS[linear][1]
                if n > 1:
                    assert ch.row_bounds(linear) == shard_bounds(m, n)
                for rows in (1, 2, 5):
                    body = _body(linear, rows, 10 * linear + rows)
                    out = bytearray(rows * m * 4)
                    st, _ = ch.trip(0, linear, rows, secrets.token_bytes(16), 0, body, out, 5.0)
                    assert st == 0 and bytes(out) == _product(linear, rows, body).tobytes(), (linear, rows)
                    trips += 1
            # one multi call: several items, each placed row by row
            items = [(0, 1), (3, 2), (1, 3), (2, 1)]
            bodies = [_body(li, r, 100 + li) for li, r in items]
            want = b"".join(_product(li, r, b).tobytes() for (li, r), b in zip(items, bodies, strict=True))
            out = bytearray(len(want))
            st, _ = ch.trip_multi(0, [li for li, _ in items], [r for _, r in items], secrets.token_bytes(16), 0,
                                  bodies, out, 5.0)
            assert st == 0 and bytes(out) == want
            per = ch.shard_stats()
            assert len(per) == n and [p["shard"] for p in per] == list(range(n))
            assert all(p["trips"] == trips + 1 and p["trip_us"] > 0 for p in per)  # every call on every shard
            if n > 1:
                assert ch.stats()["trips"] == trips + 1 and ch.stats()["row_shards"] == n
        finally:
            ch.close()
        assert ch.closed
    finally:
        sh.close()


@needs_group
@pytest.mark.parametrize("threads", [False, True])
def test_a_shard_that_fails_fails_the_trip(threads: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if threads:
        monkeypatch.setenv("PGW_ROW_SPLIT_THREADS", "1")
    else:
        monkeypatch.delenv("PGW_ROW_SPLIT_THREADS", raising=False)
    body = _body(0, 1, 1)
    # a refusal from one shard is the trip's status (the caller resends on the regular channel); the group stays up
    sh = _Shards(3, fault={1: 4})  # deadline_exceeded
    try:
        ch = sh.channel()
        st, _ = ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, bytearray(37 * 4), 5.0)
        assert st == 7 and not ch.closed
        sh.fault.clear()
        out = bytearray(37 * 4)
        st, _ = ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, out, 5.0)
        assert st == 0 and bytes(out) == _product(0, 1, body).tobytes()
        # a shard that goes away: an error, and every connection of the group is closed
        sh.svcs[2].stop(2.0)
        with pytest.raises((OSError, ValueError)):
            ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, bytearray(37 * 4), 5.0)
        assert ch.closed
    finally:
        sh.close()
    # a wrong value from one shard arrives as sent (the lane does not judge values): the integrity check over the
    # whole result is what rejects it (tests/sdk/test_row_split.py)
    sh = _Shards(2, fault={1: "flip"})
    try:
        ch = sh.channel()
        out = bytearray(37 * 4)
        st, _ = ch.trip(0, 0, 1, secrets.token_bytes(16), 0, body, out, 5.0)
        want = _product(0, 1, body)
        m0 = shard_bounds(37, 2)[1][0]
        assert st == 0 and bytes(out) != want.tobytes()
        want[0, m0] ^= 1
        assert bytes(out) == want.tobytes()
        ch.close()
    finally:
        sh.close()


@needs_group
def test_group_refuses_what_it_cannot_split() -> None:
    sh = _Shards(2)
    try:
        ch = sh.channel()
        with pytest.raises(ValueError, match="row split"):  # a reply buffer of another size than the linear's
            ch.trip(0, 0, 1, secrets.token_bytes(16), 0, _body(0, 1, 1), bytearray(36 * 4), 5.0)
        ch.close()
        t = secrets.token_bytes(32)
        sh.svcs[0].add_ticket(t, "t", 0, 60.0)
        one = fast.TripChannel.connect_service_uds(str(sh.dir / "0.sock"), t, 5.0, 8)
        with pytest.raises(ValueError):
            fast.TripChannel.row_group([one], [37], [4])
        with pytest.raises(ValueError):
            fast.TripChannel.row_group([one, one], [37], [4])
        one.close()
    finally:
        sh.close()
