"""The line check's speed-test route: zeros only, bounded per request and per client address."""

from __future__ import annotations

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from pgw.service.netprobe import MAX_BYTES, ProbeBudget, add_netprobe_route


def _client(budget: ProbeBudget | None = None) -> TestClient:
    app = Starlette()
    add_netprobe_route(app, budget)
    return TestClient(app)


def test_download_and_upload() -> None:
    c = _client()
    r = c.get("/v1/netprobe?bytes=300000")
    assert r.status_code == 200 and r.content == bytes(300000) and r.headers["cache-control"] == "no-store"
    r = c.post("/v1/netprobe", content=bytes(123456))
    assert r.status_code == 200 and r.text == "123456"


@pytest.mark.parametrize("q", ["bytes=-1", f"bytes={MAX_BYTES + 1}", "bytes=x"])
def test_bad_sizes(q: str) -> None:
    assert _client().get(f"/v1/netprobe?{q}").status_code == 400


def test_upload_cap() -> None:
    assert _client().post("/v1/netprobe", content=bytes(MAX_BYTES + 1)).status_code == 413


def test_budget_per_address() -> None:
    c = _client(ProbeBudget(budget=1000, window_s=60))
    assert c.get("/v1/netprobe?bytes=800").status_code == 200
    assert c.get("/v1/netprobe?bytes=300").status_code == 429
    b = ProbeBudget(budget=10, window_s=1)
    assert b.take("a", 10, now=0) and not b.take("a", 1, now=0.5) and b.take("a", 10, now=1.5)


def test_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGW_SERVICE_NETPROBE", "0")
    assert _client().get("/v1/netprobe?bytes=1").status_code == 404
