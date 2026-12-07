"""The browser client's front on the web listener (pgw.service.browser_channel; off unless PGW_BROWSER_CLIENT=1).

* sign-up: one field, shape and length of the address, limits per client address (behind proxies too);
* session tokens: expiry, forgery, another key, the key file's mode;
* every answer under ``/c/`` carries the isolation headers and the Content-Security-Policy; files are streamed,
  ``Range`` works, nothing outside the two directories can be named;
* the WebSocket: Origin, the token as the first message (1008 otherwise), one stream per session, the caps, the
  budgets, the idle timeout;
* a compute round trip through ``/c/stream`` is exact, runs as tenant ``web:<account id>``, and the service's own
  authentication is what it was (no unauthenticated access, the browser credential means nothing elsewhere);
* several models (``PGW_BROWSER_MODELS``): the list in ``/c/config``, compute for each listed model and for no
  other, the budget per model, the manifests' cache headers, and a list that cannot be served ends the start;
* a real server: the same over real sockets, and the feature off leaves the listeners as they were.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import torch

from pgw.core import RING_K40_A12, unpack_ring
from pgw.core.errors import ConfigError
from pgw.service import ServiceSettings
from pgw.service.browser_channel import (
    BrowserChannel,
    BrowserSettings,
    SessionSigner,
    TokenRejectedError,
    _parse_range,
    browser_channel_from_env,
    load_key,
    valid_email,
)
from pgw.service.web_listener import WebSurface
from pgw.wire import ComputeResponse, ErrorResponse, decode_any, encode_message
from pgw.wire.codec import CONTENT_TYPE
from tests.service.conftest import TOKEN_A, expected, make_req, rand_x, running_app
from tests.service.test_server import _free_port, _ServerThread, _wait_ready

ORIGIN = "http://web.test"
REQUIRED_HEADERS = {
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-embedder-policy": "require-corp",
    "cross-origin-resource-policy": "same-origin",
    "x-content-type-options": "nosniff",
}
KEY = bytes(range(32))


class Clock:
    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _check_headers(r: httpx.Response) -> None:
    for k, v in REQUIRED_HEADERS.items():
        assert r.headers.get(k) == v, (r.request.method, r.request.url.path, r.status_code, k)
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'self' 'wasm-unsafe-eval'" in csp
    assert "worker-src 'self'" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-eval'" not in csp.replace("'wasm-unsafe-eval'", "") and "*" not in csp
    script = csp.split("script-src", 1)[1].split(";", 1)[0]
    assert "unsafe-inline" not in csp and "http" not in script and "data:" not in csp
    assert "style-src 'self';" in csp and "img-src 'self';" in csp
    if r.request.url.host == "web.test":
        assert "connect-src 'self' wss://web.test;" in csp  # spelled out for browsers that need it


def _settings(d: Path, pack: Path, **kw: Any) -> ServiceSettings:
    d.mkdir(parents=True, exist_ok=True)
    tok = d / "tenants.txt"
    if not tok.exists():
        from pgw.service import hash_token

        tok.write_text(f"tenant-a:{hash_token(TOKEN_A)}\n")
    base: dict[str, Any] = dict(host="127.0.0.1", port=8443, packs=[pack], device="cpu", tokens_file=tok,
                                batch_window_ms=1.0)
    base.update(kw)
    return ServiceSettings(**base)


@pytest.fixture
def site(tmp_path: Path) -> SimpleNamespace:
    """A page directory and an assets directory, with a file outside both."""
    page, assets = tmp_path / "page", tmp_path / "assets"
    (page / "js").mkdir(parents=True)
    assets.mkdir()
    (page / "index.html").write_text("<!doctype html><title>t</title><script type=module src=client.js></script>")
    (page / "client.js").write_text("export const x = 1;\n")
    (page / "js" / "worker.js").write_text("onmessage = () => {};\n")
    (page / "core.wasm").write_bytes(b"\x00asm\x01\x00\x00\x00")
    (page / ".hidden").write_text("no")
    (assets / "manifest.json").write_text('{"files": []}')
    blob = bytes(i % 251 for i in range(3 * (1 << 20) + 12345))  # several chunks
    (assets / "weights.bin").write_bytes(blob)
    (tmp_path / "secret.txt").write_text("outside")
    with contextlib.suppress(OSError):
        os.symlink(tmp_path / "secret.txt", page / "link.txt")
    return SimpleNamespace(page=page, assets=assets, blob=blob, root=tmp_path)


@contextlib.asynccontextmanager
async def browser(tmp_path: Path, pack: Path, site: Any = None, *, clock: Any = None, mono: Any = None,
                  service: dict[str, Any] | None = None, **over: Any) -> AsyncIterator[SimpleNamespace]:
    """The service application with a browser channel in front of it, as the web listener serves it."""
    bs = replace(BrowserSettings(enabled=True, db=tmp_path / "browser.db",
                                 client_dir=site.page if site else None, assets_dir=site.assets if site else None),
                 **over)
    async with running_app(_settings(tmp_path, pack, **(service or {}))) as app:
        kw: dict[str, Any] = {"key": KEY}
        if clock is not None:
            kw["clock"] = clock
        if mono is not None:
            kw["mono"] = mono
        chan = BrowserChannel(bs, app.state.pgw, **kw)
        surface = WebSurface(app, None, browser=chan)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=surface, client=("198.51.100.7", 4000)),
                                     base_url=ORIGIN) as http:
            try:
                yield SimpleNamespace(app=app, chan=chan, surface=surface, http=http, state=app.state.pgw)
            finally:
                await chan.aclose()


async def _signup(b: Any, email: str = "ada@example.org", **kw: Any) -> dict[str, Any]:
    r = await b.http.post("/c/signup", json={"email": email}, **kw)
    assert r.status_code == 200, r.text
    return dict(r.json())


class WS:
    """A WebSocket connection driven through ASGI (what a server would do with a browser's frames)."""

    def __init__(self, app: Any, *, origin: str | None = ORIGIN, host: str = "web.test",
                 client: tuple[str, int] = ("198.51.100.7", 5000), subprotocols: tuple[str, ...] = (),
                 headers: tuple[tuple[bytes, bytes], ...] = (), path: str = "/c/stream"):
        hs = [(b"host", host.encode()), *headers]
        if origin is not None:
            hs.append((b"origin", origin.encode()))
        self.scope = {"type": "websocket", "path": path, "raw_path": path.encode(), "query_string": b"",
                      "headers": hs, "scheme": "ws", "server": ("web.test", 80), "client": client, "root_path": "",
                      "subprotocols": list(subprotocols), "asgi": {"version": "3.0"},
                      "extensions": {"tls": {"client_cert_name": "CN=forged"}}}
        self.app = app
        self.inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.out: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.task: asyncio.Task[None] | None = None
        self.stash: list[dict[str, Any]] = []

    async def _receive(self) -> dict[str, Any]:
        return await self.inbox.get()

    async def _send(self, msg: dict[str, Any]) -> None:
        await self.out.put(msg)
        if msg["type"] == "websocket.close":
            await self.inbox.put({"type": "websocket.disconnect", "code": msg.get("code", 1000)})

    async def open(self) -> dict[str, Any]:
        await self.inbox.put({"type": "websocket.connect"})
        self.task = asyncio.create_task(self.app(self.scope, self._receive, self._send))
        return await self.next()

    async def next(self, timeout: float = 10.0) -> dict[str, Any]:
        if self.stash:
            return self.stash.pop(0)
        return await asyncio.wait_for(self.out.get(), timeout)

    async def text(self, obj: Any) -> None:
        await self.inbox.put({"type": "websocket.receive", "text": obj if isinstance(obj, str) else json.dumps(obj)})

    async def binary(self, data: bytes) -> None:
        await self.inbox.put({"type": "websocket.receive", "bytes": data})

    async def hello(self, token: str) -> dict[str, Any]:
        """Open and present ``token``: the server's answer to it (an ok frame, an error frame or a close)."""
        first = await self.open()
        assert first["type"] == "websocket.accept", first
        await self.text({"token": token})
        return await self.next()

    async def call(self, req: Any) -> Any:
        """The compute channel's answer to ``req``; ``None`` when the answer is a text frame (a limit: it is
        kept for :meth:`expect_end`)."""
        await self.binary(encode_message(req))
        msg = await self.next()
        assert msg["type"] == "websocket.send", msg
        if msg.get("bytes") is None:
            self.stash.append(msg)
            return None
        return decode_any(msg["bytes"])

    async def close(self) -> None:
        await self.inbox.put({"type": "websocket.disconnect", "code": 1000})
        if self.task is not None:
            await asyncio.wait_for(self.task, 10)

    async def expect_end(self, code: str) -> dict[str, Any]:
        """The text error frame naming ``code`` as the next frame, then the close with 1008."""
        msg = await self.next()
        assert msg["type"] == "websocket.send" and msg.get("text") is not None, msg
        err = json.loads(msg["text"])
        assert err["error"] == code and isinstance(err["message"], str) and err["message"], err
        closed = await self.next()
        assert closed["type"] == "websocket.close" and closed["code"] == 1008 and closed["reason"] == code, closed
        assert self.task is not None
        await asyncio.wait_for(self.task, 10)
        return dict(err)


def _ok(msg: dict[str, Any]) -> dict[str, Any]:
    assert msg["type"] == "websocket.send" and msg.get("text") is not None, msg
    got = json.loads(msg["text"])
    assert got["ok"] is True and isinstance(got["limits"], dict), got
    return dict(got)


def _closed(msg: dict[str, Any], reason: str) -> None:
    assert msg["type"] == "websocket.close" and msg["code"] == 1008 and msg["reason"] == reason, msg


# ---- pure parts ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,want", [
    ("ada@example.org", "ada@example.org"), ("  Ada.Lovelace+x@Mail.Example.ORG ", "ada.lovelace+x@mail.example.org"),
    ("a@b.co", "a@b.co"), ("x_y-z@sub.domain.example", "x_y-z@sub.domain.example"),
])
def test_email_accepted(raw: str, want: str) -> None:
    assert valid_email(raw) == want


@pytest.mark.parametrize("raw", [
    "", "a", "a@b", "@b.co", "a@", "a@@b.co", "a@b@c.co", "a b@c.co", "a@b .co", "a..b@c.co", ".a@c.co", "a.@c.co",
    "a@-b.co", "a@b-.co", "a@b..co", "a@b.c", "a@b.123", "a@127.0.0.1", "a\n@b.co", "a@b.co\r\nBcc: x@y.zz",
    "<a@b.co>", "a@b.co,c@d.co", "ä@b.co", "a@bücher.de", "x" * 65 + "@b.co", "a@" + "b" * 64 + ".co",
    "a@" + ".".join(["b" * 60] * 5) + ".co", None, 5, ["a@b.co"], {"a": 1},
])
def test_email_refused(raw: Any) -> None:
    assert valid_email(raw) is None


def test_session_tokens_expire_and_cannot_be_forged() -> None:
    clock = Clock()
    signer = SessionSigner(KEY, 3600, clock=clock)
    token, sess = signer.issue("0123456789abcdef")
    got = signer.verify(token)
    assert got == sess and got.account_id == "0123456789abcdef" and got.expires_at == clock.t + 3600
    assert KEY.hex() not in token and len(token) < 200
    # another session of the same account is another session
    assert signer.issue("0123456789abcdef")[1].sid != sess.sid
    # expiry
    clock.t += 3599
    signer.verify(token)
    clock.t += 1
    with pytest.raises(TokenRejectedError) as ei:
        signer.verify(token)
    assert ei.value.code == "expired_token"
    clock.t -= 3600
    # forgery: every single-character change, a swapped payload, another key, junk
    head, payload, mac = token.split(".")
    for i in range(len(token)):
        c = "A" if token[i] != "A" else "B"
        with pytest.raises(TokenRejectedError) as ei:
            signer.verify(token[:i] + c + token[i + 1:])
        assert ei.value.code == "invalid_token"
    other_payload = signer.issue("fedcba9876543210")[0].split(".")[1]
    longer = SessionSigner(KEY, 10**9, clock=clock).issue("0123456789abcdef")[0].split(".")[1]
    for forged in (f"{head}.{other_payload}.{mac}", f"{head}.{longer}.{mac}", f"{head}.{payload}.", f"{head}.{payload}",
                   SessionSigner(bytes(32), 3600, clock=clock).issue("0123456789abcdef")[0], "", "x", "a.b.c",
                   token + "=", "pgwt-" + "a" * 43, "x" * 10000, None, 7, {"token": token}):
        with pytest.raises(TokenRejectedError) as ei:
            signer.verify(forged)
        assert ei.value.code == "invalid_token"
    with pytest.raises(ConfigError):
        SessionSigner(b"short", 3600)


def test_key_file_is_private_and_stable(tmp_path: Path) -> None:
    p = tmp_path / "k" / "session.key"
    key = load_key(p)
    assert len(key) == 32 and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert load_key(p) == key  # the same key at the next start: sessions survive a restart
    assert load_key(None) != load_key(None)
    p.chmod(0o640)
    with pytest.raises(ConfigError, match="readable by others"):
        load_key(p)
    p.chmod(0o600)
    p.write_text("not a key\n")
    with pytest.raises(ConfigError, match="does not hold a key"):
        load_key(p)


def test_range_header() -> None:
    assert _parse_range("bytes=0-9", 100) == (0, 9)
    assert _parse_range("bytes=90-", 100) == (90, 99)
    assert _parse_range("bytes=90-1000", 100) == (90, 99)
    assert _parse_range("bytes=-5", 100) == (95, 99)
    assert _parse_range("bytes=-500", 100) == (0, 99)
    assert _parse_range("bytes=100-", 100) == "unsatisfiable"
    assert _parse_range("bytes=-0", 100) == "unsatisfiable"
    assert _parse_range("bytes=0-", 0) == "unsatisfiable"
    for ignored in ("items=0-9", "bytes=0-1,5-6", "bytes=9-0", "bytes=a-b", "bytes=-", "bytes", "bytes=1"):
        assert _parse_range(ignored, 100) is None


def test_settings_from_env(tmp_path: Path) -> None:
    assert BrowserSettings.from_env({}).enabled is False
    s = BrowserSettings.from_env({
        "PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_CLIENT_DIR": str(tmp_path), "PGW_BROWSER_ASSETS_DIR": str(tmp_path),
        "PGW_BROWSER_ORIGINS": "https://Chat.Example.org/, https://b.example.org:8443",
        "PGW_BROWSER_FORWARDED_HOPS": "2", "PGW_BROWSER_ROWS_PER_DAY": "77", "PGW_BROWSER_DB": str(tmp_path / "b.db")})
    assert s.enabled and s.origins == ("https://chat.example.org", "https://b.example.org:8443")
    assert s.forwarded_hops == 2 and s.rows_per_day == 77 and s.session_ttl_s == 12 * 3600
    assert s.key_file == tmp_path / "b.db.key"
    assert BrowserSettings.from_env({"PGW_BROWSER_CLIENT": "1"}, default_dir=tmp_path).db == \
        tmp_path / "browser_accounts.db"
    for bad in ({"PGW_BROWSER_ORIGINS": "chat.example.org"}, {"PGW_BROWSER_ORIGINS": "https://a.example.org/x"},
                {"PGW_BROWSER_MAX_STREAMS": "0"}, {"PGW_BROWSER_ROWS_PER_DAY": "many"},
                {"PGW_BROWSER_CLIENT_DIR": str(tmp_path / "missing")},
                {"PGW_BROWSER_MODELS": "a,b", "PGW_BROWSER_MODEL": "a"}, {"PGW_BROWSER_MODELS": "a,,b"},
                {"PGW_BROWSER_MODELS": "a,"}, {"PGW_BROWSER_MODELS": "a, b ,a"}):
        with pytest.raises(ConfigError):
            BrowserSettings.from_env({"PGW_BROWSER_CLIENT": "1", **bad})
    assert s.models == () and s.model is None
    s = BrowserSettings.from_env({"PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_MODELS": " small , large-7b ,ab12 "})
    assert s.models == ("small", "large-7b", "ab12") and s.model is None
    assert BrowserSettings.from_env({"PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_MODEL": "small",
                                     "PGW_BROWSER_MODELS": " "}).model == "small"


# ---- sign-up ------------------------------------------------------------------------------------------------------
async def test_signup_validates_and_stores_only_the_address(tmp_path: Path, tiny_pack_dir: Path) -> None:
    async with browser(tmp_path, tiny_pack_dir, signups_per_hour=100) as b:
        got = await _signup(b, " Ada@Example.org ")
        assert set(got) == {"token", "expires_in", "limits"}
        assert 12 * 3600 - 5 <= got["expires_in"] <= 12 * 3600
        lim = got["limits"]
        assert lim["rows_per_day"] == 20000 and lim["rows_left_today"] == 20000 and lim["streams_per_session"] == 1
        assert lim["max_message_bytes"] == min(64 << 20, b.state.settings.max_request_bytes)
        sess = b.chan.signer.verify(got["token"])
        # the same address again: the same account, another session
        again = b.chan.signer.verify((await _signup(b, "ada@example.org"))["token"])
        assert again.account_id == sess.account_id and again.sid != sess.sid
        other = b.chan.signer.verify((await _signup(b, "bob@example.org"))["token"])
        assert other.account_id != sess.account_id and b.chan.store.count_accounts() == 2

        async def bad(code: str, **kw: Any) -> None:
            r = await b.http.post("/c/signup", **kw)
            assert r.status_code == 400, (kw, r.status_code, r.text)
            body = r.json()
            assert set(body) == {"error", "message"} and body["error"] == code and body["message"].endswith(".")
            _check_headers(r)

        await bad("invalid_email", json={"email": "not-an-address"})
        await bad("invalid_email", json={"email": "x" * 300 + "@example.org"})
        await bad("invalid_email", json={"email": ["ada@example.org"]})
        await bad("invalid_request", json={"email": "ada@example.org", "password": "x"})
        await bad("invalid_request", json={})
        await bad("invalid_request", json=["ada@example.org"])
        await bad("invalid_request", content=b"{", headers={"content-type": "application/json"})
        await bad("invalid_request", content=b"email=ada@example.org",
                  headers={"content-type": "application/x-www-form-urlencoded"})
        await bad("invalid_request", content=b'{"email": "' + b"a" * 5000 + b'@example.org"}',
                  headers={"content-type": "application/json"})
        assert b.chan.store.count_accounts() == 2
        r = await b.http.get("/c/signup")
        assert r.status_code == 405 and r.headers["allow"] == "POST"
        # a page of another site may not sign a visitor up
        r = await b.http.post("/c/signup", json={"email": "eve@example.org"}, headers={"origin": "https://evil.example"})
        assert r.status_code == 403 and r.json()["error"] == "forbidden_origin"
        assert (await b.http.post("/c/signup", json={"email": "eve@example.org"},
                                  headers={"origin": ORIGIN})).status_code == 200
    # what is on disk: the address, an id, counters; mode 0600
    import sqlite3

    assert stat.S_IMODE((tmp_path / "browser.db").stat().st_mode) == 0o600
    c = sqlite3.connect(tmp_path / "browser.db")
    cols = {r[1] for r in c.execute("PRAGMA table_info(accounts)")}
    assert cols == {"account_id", "email", "created_at", "last_signup_at", "signups"}
    assert {r[1] for r in c.execute("PRAGMA table_info(usage)")} == {
        "day", "account_id", "rows", "kernel_rows", "trips", "bytes_in", "bytes_out", "streams"}
    dump = "\n".join(c.iterdump())
    assert "198.51.100.7" not in dump and "pgwb1." not in dump
    assert sorted(r[0] for r in c.execute("SELECT email FROM accounts")) == [
        "ada@example.org", "bob@example.org", "eve@example.org"]


async def test_signup_is_limited_per_client_address(tmp_path: Path, tiny_pack_dir: Path) -> None:
    async with browser(tmp_path, tiny_pack_dir, signups_per_hour=3) as b:
        for i in range(3):
            await _signup(b, f"u{i}@example.org")
        r = await b.http.post("/c/signup", json={"email": "u9@example.org"})
        assert r.status_code == 429 and r.json()["error"] == "rate_limited" and r.json()["message"]
        assert 1 <= int(r.headers["retry-after"]) <= 3600
        _check_headers(r)
        # no proxy is configured: a forwarded header is not believed
        r = await b.http.post("/c/signup", json={"email": "u9@example.org"}, headers={"x-forwarded-for": "203.0.113.9"})
        assert r.status_code == 429
        assert b.chan.store.count_accounts() == 3
        # malformed attempts count too
    async with browser(tmp_path / "b", tiny_pack_dir, signups_per_hour=2) as b:
        for _ in range(2):
            assert (await b.http.post("/c/signup", json={"email": "nope"})).status_code == 400
        assert (await b.http.post("/c/signup", json={"email": "ada@example.org"})).status_code == 429


async def test_signup_limit_uses_the_address_the_front_reports(tmp_path: Path, tiny_pack_dir: Path) -> None:
    """CloudFront then nginx: two hops. The visitor is the second entry of X-Forwarded-For from the right; what
    the visitor wrote further left is ignored."""
    async with browser(tmp_path, tiny_pack_dir, signups_per_hour=2, forwarded_hops=2,
                       signups_per_hour_total=5) as b:
        def xff(visitor: str, spoof: str = "1.2.3.4") -> dict[str, str]:
            return {"x-forwarded-for": f"{spoof}, {visitor}, 192.0.2.10"}

        for i in range(2):
            await _signup(b, f"a{i}@example.org", headers=xff("203.0.113.5", spoof=f"10.0.0.{i}"))
        r = await b.http.post("/c/signup", json={"email": "a3@example.org"}, headers=xff("203.0.113.5", "9.9.9.9"))
        assert r.status_code == 429 and r.json()["error"] == "rate_limited"
        # another visitor through the same proxies is not affected
        await _signup(b, "b0@example.org", headers=xff("203.0.113.6"))
        # an IPv6 visitor is counted by /64
        await _signup(b, "c0@example.org", headers=xff("2001:db8:1:2::1"))
        r = await b.http.post("/c/signup", json={"email": "c1@example.org"}, headers=xff("2001:db8:1:2:ffff::9"))
        assert r.status_code == 200
        # and the whole endpoint has a ceiling
        r = await b.http.post("/c/signup", json={"email": "d0@example.org"}, headers=xff("203.0.113.77"))
        assert r.status_code == 429 and r.json()["error"] == "busy"


# ---- files and headers --------------------------------------------------------------------------------------------
async def test_every_answer_under_c_has_the_isolation_headers(tmp_path: Path, tiny_pack_dir: Path, site: Any) -> None:
    async with browser(tmp_path, tiny_pack_dir, site) as b:
        seen: set[int] = set()
        for method, path, kw in [
            ("GET", "/c", {}), ("GET", "/c/", {}), ("GET", "/c/index.html", {}), ("HEAD", "/c/", {}),
            ("GET", "/c/client.js", {}), ("GET", "/c/js/worker.js", {}), ("GET", "/c/core.wasm", {}),
            ("GET", "/c/assets/manifest.json", {}), ("GET", "/c/assets/weights.bin", {"headers": {"range": "bytes=0-9"}}),
            ("GET", "/c/assets/weights.bin", {"headers": {"range": "bytes=99999999-"}}),
            ("HEAD", "/c/assets/weights.bin", {}), ("GET", "/c/config", {}), ("GET", "/c/nope.js", {}),
            ("GET", "/c/assets/", {}), ("GET", "/c/assets", {}), ("GET", "/c/stream", {}), ("GET", "/c/signup", {}),
            ("POST", "/c/signup", {"json": {"email": "ada@example.org"}}), ("POST", "/c/signup", {"json": {}}),
            ("POST", "/c/", {}), ("DELETE", "/c/client.js", {}), ("PUT", "/c/config", {}),
            ("GET", "/c/.hidden", {}),
        ]:
            r = await b.http.request(method, path, **kw)
            _check_headers(r)
            seen.add(r.status_code)
        etag = (await b.http.get("/c/client.js")).headers["etag"]
        r = await b.http.get("/c/client.js", headers={"if-none-match": etag})
        assert r.status_code == 304 and r.content == b""
        _check_headers(r)
        assert seen >= {200, 206, 308, 400, 404, 405, 416}

        # caching and types
        r = await b.http.get("/c/")
        assert r.status_code == 200 and r.headers["content-type"] == "text/html; charset=utf-8"
        assert r.headers["cache-control"] == "no-cache" and r.text.startswith("<!doctype html>")
        r = await b.http.get("/c/client.js")
        assert r.headers["content-type"] == "text/javascript; charset=utf-8" and r.headers["cache-control"] == "no-cache"
        r = await b.http.get("/c/core.wasm")
        assert r.headers["content-type"] == "application/wasm" and r.content[:4] == b"\x00asm"
        assert (await b.http.get("/c/js/worker.js")).status_code == 200
        r = await b.http.get("/c/assets/manifest.json")
        assert r.headers["content-type"] == "application/json"
        assert r.headers["cache-control"] == "no-cache"  # the manifest names the hashed files: never immutable
        r = await b.http.get("/c/assets/weights.bin")
        assert r.status_code == 200 and r.content == site.blob and r.headers["accept-ranges"] == "bytes"
        assert r.headers["content-type"] == "application/octet-stream"
        assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
        assert (await b.http.get("/c")).headers["location"] == "/c/"
        # sign-up and config answers are never cached
        assert (await b.http.get("/c/config")).headers["cache-control"] == "no-store"


async def test_range_requests(tmp_path: Path, tiny_pack_dir: Path, site: Any) -> None:
    n = len(site.blob)
    async with browser(tmp_path, tiny_pack_dir, site) as b:
        async def rng(value: str, **h: str) -> httpx.Response:
            return await b.http.get("/c/assets/weights.bin", headers={"range": value, **h})

        r = await rng("bytes=0-99")
        assert r.status_code == 206 and r.content == site.blob[:100] and r.headers["content-range"] == f"bytes 0-99/{n}"
        assert r.headers["content-length"] == "100"
        # across the chunk boundary of the streaming loop
        a, z = (1 << 20) - 7, 2 * (1 << 20) + 9
        r = await rng(f"bytes={a}-{z}")
        assert r.status_code == 206 and r.content == site.blob[a:z + 1]
        r = await rng(f"bytes={n - 10}-")
        assert r.content == site.blob[-10:] and r.headers["content-range"] == f"bytes {n - 10}-{n - 1}/{n}"
        r = await rng("bytes=-33")
        assert r.status_code == 206 and r.content == site.blob[-33:]
        r = await rng(f"bytes=5-{n + 1000}")
        assert r.status_code == 206 and r.content == site.blob[5:]
        r = await rng(f"bytes={n}-")
        assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{n}"
        assert r.json()["error"] == "range_not_satisfiable"
        # several ranges and other units: the whole file
        for v in ("bytes=0-1,4-5", "lines=0-4"):
            r = await rng(v)
            assert r.status_code == 200 and len(r.content) == n
        etag = (await b.http.head("/c/assets/weights.bin")).headers["etag"]
        r = await rng("bytes=0-9", **{"if-range": etag})
        assert r.status_code == 206 and len(r.content) == 10
        r = await rng("bytes=0-9", **{"if-range": '"other"'})
        assert r.status_code == 200 and len(r.content) == n
        r = await b.http.head("/c/assets/weights.bin")
        assert r.status_code == 200 and r.headers["content-length"] == str(n) and r.content == b""


async def test_files_are_streamed_in_chunks(tmp_path: Path, tiny_pack_dir: Path, site: Any) -> None:
    """A file never sits in memory whole: the body leaves in pieces of at most one chunk."""
    async with browser(tmp_path, tiny_pack_dir, site) as b:
        sizes: list[int] = []

        async def send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.body":
                sizes.append(len(msg.get("body") or b""))

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {"type": "http", "method": "GET", "path": "/c/assets/weights.bin", "headers": [], "query_string": b"",
                 "client": ("198.51.100.7", 1), "server": ("web.test", 80), "scheme": "http"}
        await b.surface(scope, receive, send)
        assert sum(sizes) == len(site.blob) and max(sizes) <= 1 << 20 and len(sizes) >= 4


async def test_no_traversal_no_listing(tmp_path: Path, tiny_pack_dir: Path, site: Any) -> None:
    async with browser(tmp_path, tiny_pack_dir, site) as b:
        async def raw(path: str) -> int:
            """The status for a path exactly as written (httpx would normalise dots away)."""
            got: list[int] = []

            async def send(msg: dict[str, Any]) -> None:
                if msg["type"] == "http.response.start":
                    got.append(int(msg["status"]))
                    hs = {k.decode(): v.decode() for k, v in msg["headers"]}
                    assert path == "/" or hs["cross-origin-embedder-policy"] == "require-corp"
                elif msg.get("body"):
                    assert b"outside" not in msg["body"]

            async def receive() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            await b.surface({"type": "http", "method": "GET", "path": path, "headers": [], "query_string": b"",
                             "client": ("198.51.100.7", 1), "server": ("web.test", 80), "scheme": "http"}, receive, send)
            return got[0]

        for path in ("/c/../secret.txt", "/c/assets/../secret.txt", "/c/assets/../../secret.txt", "/c/js/../../secret.txt",
                     "/c//secret.txt", "/c/assets//manifest.json", "/c/.hidden", "/c/./client.js", "/c/js/", "/c/js",
                     "/c/assets/", "/c/assets", "/c/assets/.", "/c/assets/..", "/c/link.txt", "/c/client.js/",
                     "/c/assets/weights.bin/x", "/c/%2e%2e/secret.txt", "/c/..%2fsecret.txt", "/c/a\\..\\secret.txt",
                     "/c/assets/" + str(site.root / "secret.txt"), "/c/assets/\x00", "/c/" + "a/" * 20 + "b",
                     "/c/assets/manifest.json\x00.js", "/c/signup/x", "/c/config/x", "/c/stream/x"):
            assert await raw(path) == 404, path
        assert await raw("/c/client.js") == 200 and await raw("/c/assets/manifest.json") == 200
        # outside /c the listener is what it was: nothing but the refusal
        assert await raw("/") == 308
    async with browser(tmp_path / "none", tiny_pack_dir) as b:  # no directories configured
        assert (await b.http.get("/c/")).status_code == 404
        assert (await b.http.get("/c/assets/manifest.json")).status_code == 404
        assert (await b.http.get("/c/config")).status_code == 200


async def test_config(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    async with browser(tmp_path, tiny_pack_dir, ring="K40A12") as b:
        r = await b.http.get("/c/config")
        got = r.json()
        assert got["manifest"] == "/c/assets/manifest.json" and got["ring"] == "K40A12"
        assert got["model"] == b.state.registry.models()[0].name and got["fingerprint"] == pack_fp
        assert got["limits"]["rows_per_minute"] == 1500 and "rows_left_today" not in got["limits"]
        assert got["limits"]["max_prompt_tokens"] == 256 and got["limits"]["max_new_tokens"] == 200
        assert "max_context_tokens" not in got["limits"]
        assert got["stream"] == "/c/stream" and got["subprotocol"] == "pgw.v1"
        assert "models" not in got  # one model: the answer is what it always was
        assert set(got) == {"model", "ring", "manifest", "limits", "fingerprint", "rings", "stream", "signup",
                            "subprotocol"}
    async with browser(tmp_path / "l", tiny_pack_dir, max_prompt_tokens=64, max_new_tokens=32,
                       max_context_tokens=512) as b:
        want = {"max_prompt_tokens": 64, "max_new_tokens": 32, "max_context_tokens": 512}
        assert want.items() <= (await b.http.get("/c/config")).json()["limits"].items()
        got = await _signup(b)
        assert want.items() <= got["limits"].items()
        ws = WS(b.surface)
        assert want.items() <= _ok(await ws.hello(got["token"]))["limits"].items()
        await ws.close()
    async with browser(tmp_path / "x", tiny_pack_dir, model="no-such-model") as b:
        r = await b.http.get("/c/config")
        assert r.status_code == 503 and r.json()["error"] == "unavailable"


# ---- the stream: who gets in -----------------------------------------------------------------------------------------
async def test_stream_needs_the_right_origin(tmp_path: Path, tiny_pack_dir: Path) -> None:
    async with browser(tmp_path, tiny_pack_dir) as b:
        token = (await _signup(b))["token"]
        for origin in ("https://evil.example", None, "http://web.test.evil.example", "http://web.test:81", "null"):
            first = await WS(b.surface, origin=origin).open()
            assert first["type"] == "websocket.close" and first["code"] == 1008, origin  # never accepted: HTTP 403
        for origin in (ORIGIN, "https://web.test", "HTTP://WEB.TEST/"):
            ws = WS(b.surface, origin=origin)
            _ok(await ws.hello(token))
            await ws.close()
        # other WebSocket paths under /c do not exist
        assert (await WS(b.surface, path="/c/other").open())["type"] == "websocket.close"
        assert (await WS(b.surface, path="/pgw/v1/stream").open())["type"] == "websocket.close"
    async with browser(tmp_path / "o", tiny_pack_dir, origins=("https://chat.example.org",)) as b:
        token = (await _signup(b, headers={"origin": "https://chat.example.org"}))["token"]
        assert (await WS(b.surface, origin=ORIGIN).open())["type"] == "websocket.close"  # the host alone is not enough
        ws = WS(b.surface, origin="https://chat.example.org")
        _ok(await ws.hello(token))
        await ws.close()
        assert "connect-src 'self' wss://chat.example.org;" in b.chan.csp("web.test")
        assert "wss://chat.example.org;" in (await b.http.get("/c/config")).headers["content-security-policy"]
    # behind proxies the host is the one the front names
    async with browser(tmp_path / "p", tiny_pack_dir, forwarded_hops=1) as b:
        fwd = ((b"x-forwarded-host", b"chat.example.org"), (b"x-forwarded-for", b"203.0.113.5"))
        token = (await _signup(b, headers={"x-forwarded-host": "chat.example.org", "x-forwarded-for": "203.0.113.5"}))[
            "token"]
        ws = WS(b.surface, origin="https://chat.example.org", host="127.0.0.1:8442", headers=fwd)
        _ok(await ws.hello(token))
        await ws.close()


async def test_stream_without_or_with_a_bad_token_is_closed_1008(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    clock = Clock()
    async with browser(tmp_path, tiny_pack_dir, clock=clock, hello_timeout_s=0.3) as b:
        token = (await _signup(b))["token"]
        head, payload, mac = token.split(".")
        other = SessionSigner(bytes(32), 3600, clock=clock).issue(b.chan.signer.verify(token).account_id)[0]
        unknown = b.chan.signer.issue("00000000deadbeef")[0]  # our signature, no such account
        for first, reason in [
            ({"token": "nonsense"}, "invalid_token"), ({"token": other}, "invalid_token"),
            ({"token": f"{head}.{payload}.{mac[:-2]}AA"}, "invalid_token"), ({"token": unknown}, "invalid_token"),
            ({"token": ""}, "invalid_token"), ({"token": None}, "token_required"), ({}, "token_required"),
            ("not json", "token_required"), ([token], "token_required"), ({"token": TOKEN_A}, "invalid_token"),
            ({"token": "x" * 5000}, "token_required"),
        ]:
            ws = WS(b.surface)
            assert (await ws.open())["type"] == "websocket.accept"
            await ws.text(first)
            _closed(await ws.next(), reason)
        # a binary frame first (a compute request without a session): closed, nothing computed
        ws = WS(b.surface)
        await ws.open()
        await ws.binary(encode_message(make_req(pack_fp, RING_K40_A12, [("0.o", rand_x(1, 64, RING_K40_A12))])))
        _closed(await ws.next(), "token_required")
        # silence
        ws = WS(b.surface)
        await ws.open()
        _closed(await ws.next(), "token_timeout")
        # an expired session
        clock.t += 12 * 3600 + 1
        ws = WS(b.surface)
        await ws.open()
        await ws.text({"token": token})
        _closed(await ws.next(), "expired_token")
        assert b.state.handler.inflight == 0 and not b.state.handler._tenants  # nothing reached the service
        assert b.chan._open == 0 and not b.chan._per_addr and not b.chan._streams


async def test_subprotocol_is_echoed_only_when_offered(tmp_path: Path, tiny_pack_dir: Path) -> None:
    async with browser(tmp_path, tiny_pack_dir) as b:
        assert (await WS(b.surface, subprotocols=("pgw.v1",)).open())["subprotocol"] == "pgw.v1"
        assert (await WS(b.surface, subprotocols=("x", "pgw.v1")).open())["subprotocol"] == "pgw.v1"
        assert (await WS(b.surface, subprotocols=("x",)).open())["subprotocol"] is None
        assert (await WS(b.surface).open())["subprotocol"] is None


# ---- several models -----------------------------------------------------------------------------------------------
def _other_pack(root: Path, name: str, layers: int, seed: int) -> SimpleNamespace:
    """Another tiny pack: its directory, fingerprint and int8 weights."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from pgw.modelpack import ModelPack, pack_checkpoint
    from tests.conftest import TINY_ARCH, _save_byte_tokenizer

    torch.manual_seed(seed)
    hf = root / f"{name}-hf"
    Qwen2ForCausalLM(Qwen2Config(**{**TINY_ARCH, "num_hidden_layers": layers})).save_pretrained(
        hf, safe_serialization=True)
    _save_byte_tokenizer(hf)
    pack_checkpoint(hf, root / name, name=name)
    pack = ModelPack.open(root / name, verify="full")
    return SimpleNamespace(dir=root / name, name=name, fp=str(pack.fingerprint),
                           weights={lw.id.key: lw.w8.clone() for lw in pack.iter_linears()})


@pytest.fixture(scope="module")
def more_packs(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """Two more packs beside the tiny one: ``tiny-one`` (one layer, so another number of linears) and
    ``tiny-other`` (served by the provider in these tests, never offered to the page)."""
    root = tmp_path_factory.mktemp("more_packs")
    return SimpleNamespace(one=_other_pack(root, "tiny-one", 1, 11), other=_other_pack(root, "tiny-other", 2, 12))


def _three(tiny_pack_dir: Path, more: Any) -> dict[str, Any]:
    return {"packs": [more.other.dir, tiny_pack_dir, more.one.dir]}  # the unlisted one is the first served


async def test_models_in_config(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str, more_packs: Any, site: Any) -> None:
    one = more_packs.one
    (site.assets / "manifest.tiny-one.json").write_text('{"files": [], "model": "tiny-one"}')
    # by name and by fingerprint, in the order given: the first is the default
    async with browser(tmp_path, tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       models=("tiny-qwen2", one.fp), ring="K40A12") as b:
        r = await b.http.get("/c/config")
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        _check_headers(r)
        got = r.json()
        assert got["models"] == [
            {"model": "tiny-qwen2", "ring": "K40A12", "manifest": "/c/assets/manifest.json", "fingerprint": pack_fp},
            {"model": "tiny-one", "ring": "K40A12", "manifest": "/c/assets/manifest.tiny-one.json",
             "fingerprint": one.fp}]
        # the top-level keys are those of the default model, as with one model
        assert {k: got[k] for k in ("model", "ring", "manifest", "fingerprint")} == got["models"][0]
        assert set(got) == {"model", "ring", "manifest", "limits", "fingerprint", "rings", "stream", "signup",
                            "subprotocol", "models"}
        assert more_packs.other.fp not in r.text and "tiny-other" not in r.text  # served, not offered
        # every manifest is revalidated; the hashed files stay immutable
        for name in ("manifest.json", "manifest.tiny-one.json"):
            r = await b.http.get(f"/c/assets/{name}")
            assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", name
            assert r.headers["content-type"] == "application/json"
            _check_headers(r)
            r = await b.http.get(f"/c/assets/{name}", headers={"if-none-match": r.headers["etag"]})
            assert r.status_code == 304 and r.headers["cache-control"] == "no-cache", name
        r = await b.http.get("/c/assets/weights.bin", headers={"range": "bytes=0-9"})
        assert r.status_code == 206 and r.headers["cache-control"] == "public, max-age=31536000, immutable"
    # the other order: the second model is then the default, and its manifest is manifest.json
    (site.assets / "manifest.tiny-qwen2.json").write_text("{}")
    async with browser(tmp_path / "o", tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       models=("tiny-one", "tiny-qwen2")) as b:
        got = (await b.http.get("/c/config")).json()
        assert [(m["model"], m["manifest"]) for m in got["models"]] == [
            ("tiny-one", "/c/assets/manifest.json"), ("tiny-qwen2", "/c/assets/manifest.tiny-qwen2.json")]
        assert got["model"] == "tiny-one" and got["fingerprint"] == one.fp
        assert got["manifest"] == "/c/assets/manifest.json"
    # a list of one is still a list
    async with browser(tmp_path / "s", tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       models=("tiny-qwen2",)) as b:
        got = (await b.http.get("/c/config")).json()
        assert [m["model"] for m in got["models"]] == ["tiny-qwen2"] and got["fingerprint"] == pack_fp


async def test_models_compute_for_each_listed_model_and_no_other(
        tmp_path: Path, tiny_pack_dir: Path, pack_fp: str, pack_weights: dict[str, torch.Tensor], more_packs: Any,
        site: Any) -> None:
    ring = RING_K40_A12
    one, other = more_packs.one, more_packs.other
    (site.assets / "manifest.tiny-one.json").write_text("{}")
    async with browser(tmp_path, tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       models=("tiny-qwen2", "tiny-one")) as b:
        n_a, n_b = len(b.state.registry.get(pack_fp).specs), len(b.state.registry.get(one.fp).specs)
        assert n_a != n_b and other.fp in b.state.registry
        token = (await _signup(b))["token"]
        account = b.chan.signer.verify(token).account_id
        ws = WS(b.surface)
        _ok(await ws.hello(token))
        xa, xb = rand_x(3, 128, ring, seed=1), rand_x(5, 128, ring, seed=2)
        resp = await ws.call(make_req(pack_fp, ring, [("1.down", xa)], rid="a"))
        assert isinstance(resp, ComputeResponse)
        assert torch.equal(unpack_ring(resp.items[0].y_hat, (3, 64), ring), expected(xa, pack_weights["1.down"], ring))
        resp = await ws.call(make_req(one.fp, ring, [("0.down", xb)], rid="b"))
        assert isinstance(resp, ComputeResponse)
        assert torch.equal(unpack_ring(resp.items[0].y_hat, (5, 64), ring), expected(xb, one.weights["0.down"], ring))
        # a model the provider serves but this channel does not offer, and one nobody serves: refused alike,
        # before any work, with nothing that tells them apart
        seen = []
        for i, fp in enumerate((other.fp, "0" * 64)):
            before = dict(b.chan._n_linears)
            err = await ws.call(make_req(fp, ring, [("1.down", xa)], rid=f"no{i}"))
            assert isinstance(err, ErrorResponse) and err.code == "permission_denied" and err.request_id == f"no{i}"
            assert other.fp not in json.dumps(err.details) and "served" not in err.details
            assert b.chan._n_linears == before
            seen.append((err.code, err.message, {k: v for k, v in err.details.items() if k != "request_id"}))
        assert seen[0] == seen[1]
        with pytest.raises(Exception, match="does not serve this model"):
            b.chan._handler.linear_dims(other.fp, ring.name)
        assert b.chan._handler.linear_dims(one.fp, ring.name)
        resp = await ws.call(make_req(one.fp, ring, [("0.down", xb)], rid="b2"))  # the session lives on
        assert isinstance(resp, ComputeResponse)
        await ws.close()
        # a budget row is a kernel row divided by the number of linears of the model it was for
        (u,) = b.chan.store.usage(account_id=account)
        assert u["kernel_rows"] == 3 + 5 + 5 and u["trips"] == 3
        assert u["rows"] == pytest.approx(3 / n_a + 10 / n_b)
        assert u["rows"] != pytest.approx(13 / n_a) and u["rows"] != pytest.approx(13 / n_b)
    # the day's budget counts both models in the one unit
    async with browser(tmp_path / "d", tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       models=("tiny-qwen2", "tiny-one"), rows_per_day=2) as b:
        ws = WS(b.surface)
        _ok(await ws.hello((await _signup(b))["token"]))
        xa, xb = rand_x(n_a, 128, ring), rand_x(n_b, 128, ring)  # one budget row each
        assert isinstance(await ws.call(make_req(pack_fp, ring, [("1.down", xa)], rid="a")), ComputeResponse)
        assert isinstance(await ws.call(make_req(one.fp, ring, [("0.down", xb)], rid="b")), ComputeResponse)
        assert await ws.call(make_req(one.fp, ring, [("0.down", xb)], rid="over")) is None
        await ws.expect_end("budget_exhausted")
    # with one model (no list) the second model is refused as before
    async with browser(tmp_path / "1", tiny_pack_dir, site, service=_three(tiny_pack_dir, more_packs),
                       model="tiny-qwen2") as b:
        ws = WS(b.surface)
        _ok(await ws.hello((await _signup(b))["token"]))
        err = await ws.call(make_req(one.fp, ring, [("0.down", xb)], rid="no"))
        assert isinstance(err, ErrorResponse) and err.code == "permission_denied"
        assert isinstance(await ws.call(make_req(pack_fp, ring, [("1.down", xa)], rid="yes")), ComputeResponse)
        await ws.close()


async def test_models_that_cannot_be_served_end_the_start(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str,
                                                          more_packs: Any, site: Any) -> None:
    async with running_app(_settings(tmp_path, tiny_pack_dir, **_three(tiny_pack_dir, more_packs))) as app:
        def make(**kw: Any) -> BrowserChannel:
            bs = BrowserSettings(enabled=True, db=tmp_path / "never.db", client_dir=site.page,
                                 assets_dir=site.assets)
            return BrowserChannel(replace(bs, **kw), app.state.pgw, key=KEY)

        with pytest.raises(ConfigError, match=r"does not serve 'tiny-nine'.*tiny-other, tiny-qwen2, tiny-one"):
            make(models=("tiny-qwen2", "tiny-nine"))
        with pytest.raises(ConfigError, match=r"manifest of tiny-one is missing: .*manifest\.tiny-one\.json"):
            make(models=("tiny-qwen2", "tiny-one"))
        with pytest.raises(ConfigError, match=r"names the model tiny-qwen2 twice"):
            make(models=("tiny-qwen2", pack_fp))
        with pytest.raises(ConfigError, match="PGW_BROWSER_ASSETS_DIR"):
            make(models=("tiny-qwen2",), assets_dir=None)
        (site.assets / "manifest.tiny-one.json").write_text("{}")
        (site.assets / "manifest.json").unlink()
        with pytest.raises(ConfigError, match=r"manifest of tiny-qwen2 is missing: .*manifest\.json"):
            make(models=("tiny-qwen2", "tiny-one"))
        assert not (tmp_path / "never.db").exists()  # refused before anything was opened or created
        # without the list nothing is asked of the assets directory, as before
        chan = make(model="tiny-qwen2", db=tmp_path / "one.db")
        await chan.aclose()
        (site.assets / "manifest.json").write_text("{}")
        chan = make(models=("tiny-qwen2", "tiny-one"), db=tmp_path / "two.db")
        await chan.aclose()


def test_live_start_fails_for_a_model_that_is_not_served(tiny_pack_dir: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The real server loads its packs after the channel is made: the list is checked then, and the start ends."""
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "manifest.json").write_text("{}")
    for k, v in {"PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_ASSETS_DIR": str(assets),
                 "PGW_BROWSER_DB": str(tmp_path / "browser.db"), "PGW_BROWSER_MODELS": "tiny-qwen2,tiny-nine"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("PGW_PLATFORM_ENABLED", raising=False)
    srv = _ServerThread(_settings(tmp_path, tiny_pack_dir, port=_free_port(), web_port=_free_port()))
    srv.start()
    srv.thread.join(timeout=60)
    assert not srv.thread.is_alive()
    assert isinstance(srv.error, ConfigError) and "does not serve 'tiny-nine'" in str(srv.error)


# ---- the stream: compute ---------------------------------------------------------------------------------------------
async def test_compute_round_trip_is_exact_and_runs_as_the_web_tenant(
        tmp_path: Path, tiny_pack_dir: Path, pack_fp: str, pack_weights: dict[str, torch.Tensor]) -> None:
    ring = RING_K40_A12
    async with browser(tmp_path, tiny_pack_dir) as b:
        token = (await _signup(b))["token"]
        account = b.chan.signer.verify(token).account_id
        ws = WS(b.surface, subprotocols=("pgw.v1",))
        ok = _ok(await ws.hello(token))
        assert ok["limits"]["rows_left_today"] == 20000
        xs = [rand_x(1 + i, 128, ring, seed=i) for i in range(4)]
        for i, x in enumerate(xs):
            resp = await ws.call(make_req(pack_fp, ring, [("1.down", x)], rid=f"w{i}"))
            assert isinstance(resp, ComputeResponse) and resp.request_id == f"w{i}"
            y = unpack_ring(resp.items[0].y_hat, (x.shape[0], 64), ring)
            assert torch.equal(y, expected(x, pack_weights["1.down"], ring))
        # several items in one request
        x2, x3 = rand_x(2, 64, ring, seed=9), rand_x(3, 128, ring, seed=10)
        resp = await ws.call(make_req(pack_fp, ring, [("0.o", x2), ("1.down", x3)], rid="multi"))
        assert isinstance(resp, ComputeResponse)
        assert torch.equal(unpack_ring(resp.items[0].y_hat, (2, 64), ring), expected(x2, pack_weights["0.o"], ring))
        assert torch.equal(unpack_ring(resp.items[1].y_hat, (3, 64), ring), expected(x3, pack_weights["1.down"], ring))
        # the service saw one tenant, web:<account id>, and nobody else
        assert set(b.state.handler._tenants) == {f"web:{account}"}
        # the compute channel's own errors come back as its own frames, and the session lives on
        err = await ws.call(make_req("0" * 64, ring, [("1.down", xs[0])], rid="other-model"))
        assert isinstance(err, ErrorResponse) and err.request_id == "other-model" and err.code == "permission_denied"
        assert pack_fp not in json.dumps(err.details) and "served" not in err.details  # nothing about other models
        err = await ws.call(make_req(pack_fp, ring, [("9.nope", xs[0])], rid="bad-linear"))
        assert isinstance(err, ErrorResponse) and err.request_id == "bad-linear"
        resp = await ws.call(make_req(pack_fp, ring, [("1.down", xs[0])], rid="again"))
        assert isinstance(resp, ComputeResponse)
        await ws.close()
        # usage per account: budget rows (kernel rows / linears of the model), kernel rows, trips, bytes, streams
        n_lin = len(b.state.registry.get(pack_fp).specs)
        kernel_rows = 1 + 2 + 3 + 4 + 5 + 1  # the two refused calls are not counted
        (u,) = b.chan.store.usage(account_id=account)
        assert u["kernel_rows"] == kernel_rows and u["trips"] == 6 and u["streams"] == 1
        assert u["rows"] == pytest.approx(kernel_rows / n_lin)
        assert u["bytes_in"] > 5 * 128 * 5 and u["bytes_out"] > 5 * 64 * 5
        got = await _signup(b)
        assert got["limits"]["rows_left_today"] == int(20000 - kernel_rows / n_lin)
        # metrics: one series for all browser accounts, none per account
        text = b.state.metrics.render()[0].decode()
        assert 'tenant="web"' in text and account not in text


async def test_the_services_own_authentication_is_untouched(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    """The channel adds no credential the service accepts and switches nothing off."""
    ring = RING_K40_A12
    async with browser(tmp_path, tiny_pack_dir) as b:
        s = b.state.settings
        assert s.allow_unauthenticated is False and b.state.handler.authenticator.allow_unauthenticated is False
        assert not any(t.startswith("web") for t in b.state.handler.authenticator.tenants)
        token = (await _signup(b))["token"]
        ws = WS(b.surface)
        _ok(await ws.hello(token))
        nonce = next(iter(b.chan._handler._expected), None)
        assert nonce is None  # used once, by the connection it was made for
        body = encode_message(make_req(pack_fp, ring, [("0.o", rand_x(1, 64, ring))]))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=b.app), base_url="http://svc.test") as h:
            # the service's routes: no credential, the session token, the browser scheme: all refused as before
            for auth in (None, f"Bearer {token}", "Browser x", f"Browser {token}"):
                hs = {"content-type": CONTENT_TYPE, **({"authorization": auth} if auth else {})}
                assert (await h.post("/pgw/v1/compute", content=body, headers=hs)).status_code == 401, auth
                assert (await h.get("/pgw/v1/models", headers=hs)).status_code == 401
            ok = await h.post("/pgw/v1/compute", content=body, headers={
                "content-type": CONTENT_TYPE, "authorization": f"Bearer {TOKEN_A}"})
            assert ok.status_code == 200
            assert (await h.get("/c/config")).status_code == 404  # not on the service application itself
        # the service's stream refuses the same things at its handshake
        for auth in (None, f"Bearer {token}", "Browser x"):
            hs = ((b"authorization", auth.encode()),) if auth else ()
            first = await WS(b.app, path="/pgw/v1/stream", headers=hs).open()
            assert first["type"] == "websocket.close" and first["code"] == 1008, auth
        await ws.close()


async def test_one_stream_per_session_and_the_caps(tmp_path: Path, tiny_pack_dir: Path) -> None:
    async with browser(tmp_path, tiny_pack_dir, max_streams=3, max_streams_per_address=2, signups_per_hour=50) as b:
        t1 = (await _signup(b, "a@example.org"))["token"]
        t1b = (await _signup(b, "a@example.org"))["token"]  # the same account, another session
        t2 = (await _signup(b, "b@example.org"))["token"]
        w1 = WS(b.surface)
        _ok(await w1.hello(t1))
        # the same session again
        w = WS(b.surface)
        await w.open()
        await w.text({"token": t1})
        err = await w.expect_end("stream_open")
        assert err["retry_after_s"] > 0
        # another session from the same address: allowed, and then the address is at its cap
        w2 = WS(b.surface)
        _ok(await w2.hello(t1b))
        w = WS(b.surface)
        await w.open()
        await w.expect_end("too_many_streams")
        # another address: allowed; then the channel is full for everyone
        w3 = WS(b.surface, client=("198.51.100.99", 1))
        _ok(await w3.hello(t2))
        w = WS(b.surface, client=("203.0.113.50", 1))
        await w.open()
        await w.expect_end("busy")
        assert b.chan._open == 3
        # closing frees the place and the session
        await w1.close()
        assert b.chan._open == 2
        w1 = WS(b.surface)
        _ok(await w1.hello(t1))
        for w in (w1, w2, w3):
            await w.close()
        assert b.chan._open == 0 and not b.chan._per_addr and not b.chan._streams
        assert all(a.streams == 0 for a in b.chan._accounts.values())


async def test_daily_budget_ends_the_session_and_is_kept(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    ring = RING_K40_A12
    async with browser(tmp_path, tiny_pack_dir, rows_per_day=3) as b:
        n_lin = len(b.state.registry.get(pack_fp).specs)
        token = (await _signup(b))["token"]
        account = b.chan.signer.verify(token).account_id
        ws = WS(b.surface)
        assert _ok(await ws.hello(token))["limits"]["rows_left_today"] == 3
        x = rand_x(n_lin, 128, ring)  # one budget row: as many kernel rows as the model has linears
        for i in range(3):
            assert isinstance(await ws.call(make_req(pack_fp, ring, [("1.down", x)], rid=f"b{i}")), ComputeResponse)
        # the refused request gets one answer: the text frame that names the limit, then the close
        assert await ws.call(make_req(pack_fp, ring, [("1.down", x)], rid="over")) is None
        err = await ws.expect_end("budget_exhausted")
        assert "allowance" in err["message"]
        assert 0 < err["retry_after_s"] <= 86400
        (u,) = b.chan.store.usage(account_id=account)
        assert u["rows"] == pytest.approx(3.0) and u["trips"] == 3 and u["kernel_rows"] == 3 * n_lin
        # a new connection and a new sign-up of the same address do not help
        ws = WS(b.surface)
        await ws.open()
        await ws.text({"token": token})
        await ws.expect_end("budget_exhausted")
        again = await _signup(b)
        assert again["limits"]["rows_left_today"] == 0
        ws = WS(b.surface)
        await ws.open()
        await ws.text({"token": again["token"]})
        await ws.expect_end("budget_exhausted")
        assert b.chan._open == 0
    # the budget is in the database: another start of the service sees it used
    async with browser(tmp_path, tiny_pack_dir, rows_per_day=3) as b:
        assert (await _signup(b))["limits"]["rows_left_today"] == 0
        # another account has its own
        assert (await _signup(b, "bob@example.org"))["limits"]["rows_left_today"] == 3


async def test_budget_per_minute_per_address_and_in_all(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    ring = RING_K40_A12
    mono = Clock(1000.0)

    async def spend(b: Any, email: str, calls: int, client: tuple[str, int] = ("198.51.100.7", 1)) -> Any:
        n_lin = len(b.state.registry.get(pack_fp).specs)
        token = (await _signup(b, email))["token"]
        ws = WS(b.surface, client=client)
        _ok(await ws.hello(token))
        for i in range(calls):
            got = await ws.call(make_req(pack_fp, ring, [("1.down", rand_x(n_lin, 128, ring))], rid=f"r{i}"))
            if not isinstance(got, ComputeResponse):
                return ws
        await ws.close()
        return None

    async with browser(tmp_path / "m", tiny_pack_dir, rows_per_minute=2, mono=mono) as b:
        ws = await spend(b, "a@example.org", 3)
        assert ws is not None
        err = await ws.expect_end("rate_limited")
        assert 0 < err["retry_after_s"] <= 60
        # reconnecting at once does not refill the minute
        ws = await spend(b, "a@example.org", 1)
        assert ws is not None
        await ws.expect_end("rate_limited")
        mono.t += 61
        assert await spend(b, "a@example.org", 2) is None
    async with browser(tmp_path / "a", tiny_pack_dir, address_rows_per_day=3, signups_per_hour=50) as b:
        assert await spend(b, "a@example.org", 2) is None
        ws = await spend(b, "b@example.org", 2)  # another account, the same address
        assert ws is not None
        await ws.expect_end("budget_exhausted")
        assert await spend(b, "c@example.org", 2, client=("203.0.113.8", 1)) is None  # another address
    async with browser(tmp_path / "t", tiny_pack_dir, total_rows_per_day=3, signups_per_hour=50) as b:
        assert await spend(b, "a@example.org", 2, client=("203.0.113.1", 1)) is None
        ws = await spend(b, "b@example.org", 2, client=("203.0.113.2", 1))
        assert ws is not None
        await ws.expect_end("busy")


async def test_idle_timeout_text_frames_and_large_messages(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str) -> None:
    ring = RING_K40_A12
    async with browser(tmp_path, tiny_pack_dir, idle_timeout_s=1.0, max_message_bytes=4096, signups_per_hour=50) as b:
        assert b.chan.limits()["max_message_bytes"] == 4096
        token = (await _signup(b))["token"]
        ws = WS(b.surface)
        _ok(await ws.hello(token))
        assert isinstance(await ws.call(make_req(pack_fp, ring, [("0.o", rand_x(1, 64, ring))])), ComputeResponse)
        await ws.expect_end("idle_timeout")
        # a text frame after the first message
        ws = WS(b.surface)
        _ok(await ws.hello((await _signup(b))["token"]))
        await ws.text({"token": token})
        await ws.expect_end("protocol")
        # a frame above the limit is not handed on
        ws = WS(b.surface)
        _ok(await ws.hello((await _signup(b))["token"]))
        await ws.binary(encode_message(make_req(pack_fp, ring, [("1.down", rand_x(8, 128, ring))])))
        await ws.expect_end("message_too_large")
        assert b.chan._open == 0 and b.state.handler.inflight == 0


async def test_session_expiry_ends_an_open_stream(tmp_path: Path, tiny_pack_dir: Path) -> None:
    clock = Clock()
    async with browser(tmp_path, tiny_pack_dir, clock=clock, session_ttl_s=60, idle_timeout_s=0.5) as b:
        ws = WS(b.surface)
        _ok(await ws.hello((await _signup(b))["token"]))
        clock.t += 61
        await ws.expect_end("session_expired")


async def test_nothing_of_a_payload_is_logged(tmp_path: Path, tiny_pack_dir: Path, pack_fp: str,
                                             caplog: pytest.LogCaptureFixture) -> None:
    import logging

    ring = RING_K40_A12
    caplog.set_level(logging.DEBUG)
    async with browser(tmp_path, tiny_pack_dir, rows_per_day=1) as b:
        token = (await _signup(b, "private.person@example.org"))["token"]
        ws = WS(b.surface)
        _ok(await ws.hello(token))
        x = rand_x(2, 128, ring, seed=77)
        body = encode_message(make_req(pack_fp, ring, [("1.down", x)], rid="logme"))
        assert isinstance(await ws.call(make_req(pack_fp, ring, [("1.down", x)], rid="logme")), ComputeResponse)
        await ws.close()
    text = "\n".join(r.getMessage() for r in caplog.records)
    payload = body[-64:]
    assert payload.hex() not in text and repr(payload)[2:-1] not in text
    assert "private.person" not in text and token not in text and token.split(".")[2] not in text
    assert "198.51.100.7" not in text


# ---- feature off --------------------------------------------------------------------------------------------------
async def test_feature_off_leaves_the_web_listener_as_it_was(tmp_path: Path, tiny_pack_dir: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PGW_BROWSER_CLIENT", raising=False)
    async with running_app(_settings(tmp_path, tiny_pack_dir)) as app:
        assert browser_channel_from_env(app) is None
        assert browser_channel_from_env(app, {"PGW_BROWSER_CLIENT": "0", "PGW_BROWSER_DB": str(tmp_path / "x.db")}) is None
        assert not (tmp_path / "x.db").exists()  # nothing is created when it is off
        surface = WebSurface(app, "/platform")
        assert surface.browser is None
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=surface), base_url=ORIGIN) as h:
            for path in ("/c", "/c/", "/c/config", "/c/client.js", "/c/assets/manifest.json", "/c/stream"):
                r = await h.get(path)
                assert r.status_code == 421 and r.json()["error"]["kind"] == "misdirected", path
            r = await h.post("/c/signup", json={"email": "ada@example.org"})
            assert r.status_code == 421
            assert (await h.get("/pgw/v1/models")).status_code == 421
            r = await h.get("/")
            assert r.status_code == 308 and r.headers["location"] == "/platform/"
            assert (await h.get("/healthz")).status_code == 200
        first = await WS(surface).open()
        assert first == {"type": "websocket.close", "code": 1008}
        # on: the other paths of the listener are still refused the same way
        chan = browser_channel_from_env(app, {"PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_DB": str(tmp_path / "on.db")})
        assert chan is not None and stat.S_IMODE((tmp_path / "on.db.key").stat().st_mode) == 0o600
        on = WebSurface(app, "/platform", browser=chan)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=on), base_url=ORIGIN) as h:
            for path in ("/pgw/v1/models", "/pgw/v1/compute", "/readyz", "/metrics", "/cx", "/c2/config", "/platformx"):
                r = await h.get(path)
                assert r.status_code == 421 and r.json()["error"]["kind"] == "misdirected", path
            assert (await h.get("/")).headers["location"] == "/platform/"
            assert (await h.get("/c/config")).status_code == 200
        assert (await WS(on, path="/pgw/v1/stream").open()) == {"type": "websocket.close", "code": 1008}
        await chan.aclose()


# ---- a real server ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def live(tiny_pack_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """A provider on loopback (CPU, the tiny pack, a tenant token, no TLS: as behind a TLS-terminating front)
    with the browser channel on. The platform is not mounted: the web listener runs for the browser client."""
    d = tmp_path_factory.mktemp("browser-live")
    page, assets = d / "page", d / "assets"
    page.mkdir()
    assets.mkdir()
    (page / "index.html").write_text("<!doctype html><title>live</title>")
    (assets / "manifest.json").write_text("{}")
    port, wport = _free_port(), _free_port()
    mp = pytest.MonkeyPatch()
    for k, v in {"PGW_BROWSER_CLIENT": "1", "PGW_BROWSER_CLIENT_DIR": str(page), "PGW_BROWSER_ASSETS_DIR": str(assets),
                 "PGW_BROWSER_DB": str(d / "browser.db"), "PGW_BROWSER_MAX_STREAMS_PER_ADDRESS": "2",
                 "PGW_BROWSER_MAX_MESSAGE_BYTES": "65536"}.items():
        mp.setenv(k, v)
    mp.delenv("PGW_PLATFORM_ENABLED", raising=False)
    s = _settings(d, tiny_pack_dir, port=port, web_port=wport)
    srv = _ServerThread(s)
    srv.start()
    api, web = f"http://127.0.0.1:{port}", f"http://127.0.0.1:{wport}"
    try:
        _wait_ready(api)
        yield {"api": api, "web": web, "port": port, "wport": wport, "dir": d}
    finally:
        mp.undo()
        srv.stop()
    assert srv.error is None, srv.error


async def test_live_round_trip_over_real_sockets(live: dict[str, Any], pack_fp: str,
                                                 pack_weights: dict[str, torch.Tensor]) -> None:
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    ring = RING_K40_A12
    web, ws_url = live["web"], live["web"].replace("http://", "ws://") + "/c/stream"
    async with httpx.AsyncClient(base_url=web) as h:
        r = await h.get("/c/")
        assert r.status_code == 200 and "live" in r.text
        _check_headers(r)
        r = await h.get("/c/config")
        _check_headers(r)
        assert r.json()["fingerprint"] == pack_fp
        r = await h.post("/c/signup", json={"email": "live@example.org"}, headers={"origin": web})
        assert r.status_code == 200
        _check_headers(r)
        token = r.json()["token"]
        assert (await h.get("/pgw/v1/models")).status_code == 421  # the listener's other paths: as before
        assert (await h.get("/")).headers["location"] == "/c/"

    async with connect(ws_url, origin=web, subprotocols=["pgw.v1"], compression=None, proxy=None) as ws:  # type: ignore[list-item]
        assert ws.subprotocol == "pgw.v1"
        await ws.send(json.dumps({"token": token}))
        ok = json.loads(await ws.recv())
        assert ok["ok"] is True and ok["limits"]["rows_per_day"] == 20000
        for i in range(3):
            x = rand_x(1 + i, 128, ring, seed=40 + i)
            await ws.send(encode_message(make_req(pack_fp, ring, [("1.down", x)], rid=f"live{i}")))
            resp = decode_any(await ws.recv())
            assert isinstance(resp, ComputeResponse) and resp.request_id == f"live{i}"
            assert torch.equal(unpack_ring(resp.items[0].y_hat, (1 + i, 64), ring), expected(x, pack_weights["1.down"], ring))
        # the same session in a second connection: the text frame, then the close
        async with connect(ws_url, origin=web, compression=None, proxy=None) as second:
            await second.send(json.dumps({"token": token}))
            err = json.loads(await second.recv())
            assert err["error"] == "stream_open" and err["message"]
            with pytest.raises(ConnectionClosed) as ci:
                await second.recv()
            assert ci.value.rcvd is not None and ci.value.rcvd.code == 1008 and ci.value.rcvd.reason == "stream_open"

    # a message above the channel's limit: the server reads no further and closes (1009), nothing is computed
    async with connect(ws_url, origin=web, compression=None, proxy=None, max_size=None) as ws:
        await ws.send(json.dumps({"token": token}))
        assert json.loads(await ws.recv())["ok"] is True
        await ws.send(b"\x00" * 100_000)
        with pytest.raises(ConnectionClosed) as ci:
            await ws.recv()
        assert ci.value.rcvd is not None and ci.value.rcvd.code in (1008, 1009)
    # no token, a bad token: 1008 with a short reason
    for first, reason in (("{}", "token_required"), (json.dumps({"token": "pgwb1.e30.AAAA"}), "invalid_token"),
                          (b"\x00\x01", "token_required")):
        async with connect(ws_url, origin=web, compression=None, proxy=None) as ws:
            await ws.send(first)
            with pytest.raises(ConnectionClosed) as ci:
                await ws.recv()
            assert ci.value.rcvd is not None and ci.value.rcvd.code == 1008 and ci.value.rcvd.reason == reason
    # a wrong Origin, no Origin: the handshake is refused
    for origin in ("https://evil.example", None):
        with pytest.raises(InvalidStatus) as ei:
            async with connect(ws_url, origin=origin, compression=None, proxy=None):  # type: ignore[arg-type]
                pass
        assert ei.value.response.status_code == 403
    # the compute channel of the service itself did not open up: on the web listener it is refused, on the main
    # listener it wants the service's credentials
    for url, hs in ((live["web"].replace("http://", "ws://") + "/pgw/v1/stream", {}),
                    (live["api"].replace("http://", "ws://") + "/pgw/v1/stream", {}),
                    (live["api"].replace("http://", "ws://") + "/pgw/v1/stream", {"Authorization": f"Bearer {token}"})):
        with pytest.raises(InvalidStatus) as ei:
            async with connect(url, origin=web, additional_headers=hs, compression=None, proxy=None):  # type: ignore[arg-type]
                pass
        assert ei.value.response.status_code == 403
    async with connect(live["api"].replace("http://", "ws://") + "/pgw/v1/stream", compression=None, proxy=None,
                       additional_headers={"Authorization": f"Bearer {TOKEN_A}"}) as ws:
        x = rand_x(1, 128, ring, seed=1)
        await ws.send(encode_message(make_req(pack_fp, ring, [("1.down", x)], rid="sdk")))
        assert isinstance(decode_any(await ws.recv()), ComputeResponse)
    # the browser client is on the web listener only
    async with httpx.AsyncClient(base_url=live["api"]) as h:
        assert (await h.get("/c/config")).status_code == 404
        assert (await h.post("/c/signup", json={"email": "x@example.org"})).status_code in (404, 405)


def test_live_usage_is_in_the_database(live: dict[str, Any]) -> None:
    """After the streams of the test above closed: the account's counters are on disk."""
    import sqlite3
    import time

    # Each stream's counters are written when the server has seen it end, which is after the client saw the
    # close: wait for both streams of the test above, not for the first row.
    deadline = time.monotonic() + 10
    rows: list[Any] = []
    while time.monotonic() < deadline and not (rows and rows[0][2] == 2):
        c = sqlite3.connect(live["dir"] / "browser.db")
        rows = c.execute("SELECT u.trips, u.kernel_rows, u.streams, u.bytes_in, u.bytes_out FROM usage u JOIN accounts a "
                         "ON a.account_id = u.account_id WHERE a.email = 'live@example.org'").fetchall()
        c.close()
        if not (rows and rows[0][2] == 2):
            time.sleep(0.2)
    assert rows and rows[0][0] == 3 and rows[0][1] == 6 and rows[0][2] == 2 and rows[0][3] > 0 and rows[0][4] > 0


def test_documented_settings_match_the_code() -> None:
    """docs/operations/browser-client.md: every variable of the table is a field, every field is in the table, and
    the numeric defaults are the code's."""
    import dataclasses
    import re

    from tests.docs.test_code_consistency import _NON_FIELD_ENV

    doc = (Path(__file__).resolve().parents[2] / "docs/operations/browser-client.md").read_text(encoding="utf-8")
    # the experiment's variables (PGW_BROWSER_NDM*) are read by pgw.service.browser_ndm, not settings fields
    doc = re.sub(r"PGW_BROWSER_NDM[A-Z_]*", "", doc)
    table = dict(re.findall(r"^\| `(PGW_BROWSER_[A-Z_]+)` \| ([^|]+) \|", doc, flags=re.M))
    fields = {f.name: f.default for f in dataclasses.fields(BrowserSettings)}
    named = {("enabled" if k == "PGW_BROWSER_CLIENT" else k[len("PGW_BROWSER_"):].lower()): v.strip()
             for k, v in table.items()}
    assert set(named) == set(fields), set(named) ^ set(fields)
    for name, shown in named.items():
        if re.fullmatch(r"\d+", shown):
            assert float(shown) == float(fields[name]), name
    assert set(table) <= _NON_FIELD_ENV and set(re.findall(r"PGW_BROWSER_[A-Z_]*[A-Z]", doc)) <= set(table)
