"""Row split, end to end (``PGW_SERVICE_ROW_SHARD`` on the providers, ``row_provider_keys`` on the client;
``docs/sdk/row-split.md``).

Real ``pgw service`` processes on the CPU backend (TLS with client certificates, the TCP+TLS trip lane, the masked
LM head, accounts), the tiny model, plain masks. ``n`` providers each load one slice of the output rows of every
weight (the LM head included); the client sends every masked input to all of them and puts the replies together.
The answers (tokens and log-probabilities) are bit-identical to the same requests against one provider holding
the whole weights, for ``n`` = 2, 3 and 4, with one row per trip, with speculation rows and with several answers
at once; a wrong value from one shard is rejected by the integrity check before it is used; a provider with
another layout than the client expects refuses the client.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.sdk.conftest import MODEL, Provider, start_provider, stop_provider
from tests.sdk.test_lane_multi import _body, _client, _concurrent, _lane, _run

fast = pytest.importorskip("pgw_fast")
pytestmark = [pytest.mark.timeout(2400),
              pytest.mark.skipif(not hasattr(fast.TripChannel, "row_group"), reason="pgw_fast without row groups")]


def _shards(tmp: Any, pack: Path, pki: dict[str, Any], n: int, name: str) -> list[Provider]:
    out: list[Provider] = []
    try:
        for i in range(n):
            out.append(start_provider(tmp.mktemp(f"{name}-{i}of{n}"), pack, pki,
                                      extra_env={"PGW_SERVICE_ROW_SHARD": f"{i}/{n}"}))
    except BaseException:
        for p in out:
            stop_provider(p)
        raise
    return out


@pytest.fixture(scope="module")
def two(sdk_pack_dir: Path, pki: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Provider]]:
    ps = _shards(tmp_path_factory, sdk_pack_dir, pki, 2, "row")
    try:
        yield ps
    finally:
        for p in ps:
            stop_provider(p)


def _split_client(ps: list[Provider], root: Path, tag: str, **kw: Any) -> Any:
    keys = [p.new_key(f"{tag}-{i}") for i, p in enumerate(ps)]
    return _client(ps[0], keys[0], root, row_provider_keys=tuple(keys[1:]), **kw)


def _answers(c: Any) -> dict[str, Any]:
    return {"alone": [_run(c, j) for j in range(3)], "stream": _run(c, 0, stream=True),
            "concurrent": _concurrent(c, 4, stagger=True)}


def _group_channels(c: Any) -> list[Any]:
    return list(_lane(c)._idle)


def _reference(provider: Provider, root: Path, tag: str) -> dict[str, Any]:
    c = _client(provider, provider.new_key(tag), root / "ref")
    try:
        ref = _answers(c)
        ref["spec"] = None
    finally:
        c.close()
    c = _client(provider, provider.new_key(tag + "-spec"), root / "ref-spec", speculation="lookup", spec_rows=3)
    try:
        ref["spec"] = [_run(c, j) for j in range(3)]
    finally:
        c.close()
    return ref


@pytest.fixture(scope="module")
def reference(provider: Provider, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _reference(provider, tmp_path_factory.mktemp("row-ref"), "row-ref")


def _check_split(ps: list[Provider], root: Path, tag: str, reference: dict[str, Any]) -> None:
    n = len(ps)
    c = _split_client(ps, root / "split", tag)
    try:
        got = _answers(c)
        lane = _lane(c)
        ls = lane.lane_stats
        chans = _group_channels(c)
        # the trips went over the lane, on one native group of n connections, the LM head's included
        assert ls.trips > 0 and chans and all(ch.row_shards == n for ch in chans)
        assert not {k: v for k, v in ls.fallback_reasons.items() if k.startswith(("error:", "status:"))}
        model = lane.model
        head = [li for li in model.linears if li.id.endswith(".lm_head")]
        assert head and model.row_shard == (0, 1)
        ticket = lane.lane_ticket
        ids = [li.id for li in ticket.linears]
        for ch in chans:
            per = ch.shard_stats()
            assert [s["shard"] for s in per] == list(range(n))
            assert all(s["trips"] > 0 and s["trip_us"] > 0 for s in per)
            assert len({s["trips"] for s in per}) == 1  # every trip went to every provider
            b = ch.row_bounds(ids.index(head[0].id))  # the head is split like every other linear
            assert len(b) == n and b[0][0] == 0 and b[-1][1] == head[0].out_features
    finally:
        c.close()
    assert got["alone"] == reference["alone"]
    assert got["stream"] == reference["stream"]
    assert got["concurrent"] == reference["concurrent"]
    # speculation rows: several rows per trip (each shard's reply is placed row by row)
    c = _split_client(ps, root / "spec", tag + "-spec", speculation="lookup", spec_rows=3)
    try:
        assert [_run(c, j) for j in range(3)] == reference["spec"]
        assert all(ch.row_shards == n for ch in _group_channels(c))
    finally:
        c.close()


def test_two_providers_answer_bit_identically(two: list[Provider], reference: dict[str, Any], tmp_path: Path) -> None:
    for i, p in enumerate(two):  # each provider says which slice it holds
        with httpx.Client(verify=str(p.ca_file)) as h:
            models = h.get(p.url + "/readyz").json()["models"]
        assert models and all(m["row_shard"] == f"{i}/2" for m in models)
    _check_split(two, tmp_path, "two", reference)


@pytest.mark.parametrize("n", [3, 4])
def test_more_providers_answer_bit_identically(n: int, sdk_pack_dir: Path, pki: dict[str, Any],
                                               reference: dict[str, Any], tmp_path: Path,
                                               tmp_path_factory: pytest.TempPathFactory) -> None:
    ps = _shards(tmp_path_factory, sdk_pack_dir, pki, n, f"row{n}")
    try:
        _check_split(ps[::-1], tmp_path, f"n{n}", reference)  # any order: each provider announces its shard
    finally:
        for p in ps:
            stop_provider(p)


def test_a_wrong_value_from_one_shard_is_rejected_before_use(two: list[Provider], reference: dict[str, Any],
                                                             tmp_path: Path) -> None:
    from pgw.sdk import IntegrityError

    c = _split_client(two, tmp_path, "tamper")
    try:
        assert _run(c, 0) == reference["alone"][0]
        two[1].tamper_file.touch()  # the second provider now changes one element of every slice it returns
        try:
            with pytest.raises(IntegrityError):
                c.chat.completions.create(**_body(1))
        finally:
            two[1].tamper_file.unlink()
        st = c.status()["models"][MODEL]
        assert st["integrity_failures"] >= 1 and st["integrity_halt"]["halted"]
    finally:
        c.close()
    c = _split_client(two, tmp_path / "after", "tamper-after")
    try:
        assert _run(c, 1) == reference["alone"][1]
    finally:
        c.close()


def test_a_mismatched_layout_is_refused(two: list[Provider], provider: Provider, sdk_pack_dir: Path,
                                        pki: dict[str, Any], tmp_path: Path,
                                        tmp_path_factory: pytest.TempPathFactory) -> None:
    from pgw.sdk import PGWAPIError

    # a client of one provider against a shard: refused (it would take a slice for the whole product)
    c = _client(two[0], two[0].new_key("plain-vs-shard"), tmp_path / "a")
    try:
        with pytest.raises(PGWAPIError):
            c.chat.completions.create(**_body(0))
    finally:
        c.close()
    # a shard next to a provider holding the whole model: not one split
    c = _client(two[0], two[0].new_key("whole-0"), tmp_path / "whole",
                row_provider_keys=(provider.new_key("whole-1"),))
    try:
        with pytest.raises(PGWAPIError, match="row split"):
            c.chat.completions.create(**_body(0))
    finally:
        c.close()
    # a provider started with another shard count than its partner: 0/2 next to 1/3
    odd = start_provider(tmp_path_factory.mktemp("row-odd"), sdk_pack_dir, pki,
                         extra_env={"PGW_SERVICE_ROW_SHARD": "1/3"})
    try:
        c = _client(two[0], two[0].new_key("odd-0"), tmp_path / "odd", row_provider_keys=(odd.new_key("odd-1"),))
        try:
            with pytest.raises(PGWAPIError, match="row split"):
                c.chat.completions.create(**_body(0))
        finally:
            c.close()
    finally:
        stop_provider(odd)


def test_a_shard_refuses_requests_that_name_another_layout(two: list[Provider], tmp_path: Path) -> None:
    """The provider's own check (``pgw.service.row_shard``): compute and lane tickets only for its own shard."""
    c = _split_client(two, tmp_path, "guard")
    try:
        _run(c, 0)
        sess = c._engine.session
        fp = c._engine.models[MODEL].runtime.client.model.fingerprint
        with sess.http_client() as h:
            base = {"PGW-Protocol": "1", "Content-Type": "application/json"}
            body = {"fingerprint": fp}
            ok = h.post("/pgw/v1/lane/open", json=body, headers={**base, "PGW-Row-Shard": "0/2"})
            assert ok.status_code == 200 and ok.json()["row_shard"] == [0, 2]
            for hdr in ({}, {"PGW-Row-Shard": "1/2"}, {"PGW-Row-Shard": "0/3"}, {"PGW-Row-Shard": "0/1"}):
                r = h.post("/pgw/v1/lane/open", json=body, headers={**base, **hdr})
                assert r.status_code == 400 and "row" in r.text.lower(), (hdr, r.status_code, r.text)
                r = h.post("/pgw/v1/compute", content=b"", headers={**base, **hdr})
                assert r.status_code == 400 and "row" in r.text.lower(), (hdr, r.status_code, r.text)
    finally:
        c.close()
