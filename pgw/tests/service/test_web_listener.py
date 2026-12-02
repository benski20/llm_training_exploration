"""The web listener (pgw.service.web_listener): browsers reach the developer platform on a TLS port that never
asks for a client certificate, while the main listener keeps asking SDK clients for theirs.

The defect it fixes: one listener verified client certificates, so every handshake carried a certificate request
and Chrome on macOS answered it with a system dialog asking for an administrator password (the System keychain).

* a real TLS handshake against each listener, TLS 1.2 and 1.3, both HTTP servers: the handshake messages the
  client receives are recorded; the web listener sends no CertificateRequest, the main listener still does; the
  two present the same certificate and negotiate the same protocol version and cipher;
* SDK, enrolment, admin, metrics and stream paths are refused on the web listener;
* the platform works on the web listener end to end (sign-up with a link, session cookie, key creation with the
  CSRF token) and the key it creates binds the SDK to the API address;
* a request on the web listener never carries a client identity (trusted header, TLS extension);
* defaults and generated links.
"""

from __future__ import annotations

import re
import socket
import ssl
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner
from cryptography.hazmat.primitives import serialization

from pgw.service import ServiceSettings
from pgw.service.accounts import AccountsStore
from pgw.service.web_listener import WebSurface, build_web_config
from tests.service.test_server import _ca, _free_port, _issue, _key_pem, _ServerThread, _wait_ready

CERTIFICATE_REQUEST = 13  # TLS HandshakeType (RFC 8446 section 4, RFC 5246 section 7.4)
CERTIFICATE = 11


@pytest.fixture(scope="module")
def web_pki(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("web-pki")
    ca_key, ca = _ca("pgw-web-test-ca")
    out: dict[str, Path] = {"ca": d / "ca.pem"}
    out["ca"].write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    for role, cn, server in (("server", "pgw-server", True), ("client", "gw-a", False)):
        k, c = _issue(ca_key, ca, cn, server=server)
        out[role], out[f"{role}_key"] = d / f"{role}.pem", d / f"{role}.key"
        out[role].write_bytes(c.public_bytes(serialization.Encoding.PEM))
        out[f"{role}_key"].write_bytes(_key_pem(k))
    return out


def _settings(d: Path, pack: Path, pki: dict[str, Path], **kw: Any) -> ServiceSettings:
    tok = d / "tenants.txt"
    tok.write_text("")
    port = kw.pop("port", 8443)
    base: dict[str, Any] = dict(
        host="127.0.0.1", port=port, packs=[pack], device="cpu", tokens_file=tok, batch_window_ms=1.0,
        accounts_db=d / "accounts.db", public_url=f"https://127.0.0.1:{port}", enrollment_ca_file=pki["ca"],
        tls={"cert_file": pki["server"], "key_file": pki["server_key"], "ca_file": pki["ca"],
             "require_client_cert": False})
    base.update(kw)
    return ServiceSettings(**base)


@pytest.fixture(scope="module", params=["uvicorn", "hypercorn"])
def split(request: pytest.FixtureRequest, tiny_pack_dir: Path, web_pki: dict[str, Path],
          tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """A provider with the platform, client-certificate verification and nothing said about the web listener
    except its port (the default port may be taken on a shared machine)."""
    d = tmp_path_factory.mktemp("web-split")
    port, wport = _free_port(), _free_port()
    mp = pytest.MonkeyPatch()
    mp.setenv("PGW_PLATFORM_ENABLED", "1")
    s = _settings(d, tiny_pack_dir, web_pki, port=port, web_port=wport, metrics_port=_free_port(),
                  metrics_on_main_port=True, server=request.param, trusted_client_cert_header=None)
    srv = _ServerThread(s)
    srv.start()
    api, web = f"https://127.0.0.1:{port}", f"https://127.0.0.1:{wport}"
    try:
        _wait_ready(api, verify=str(web_pki["ca"]))
        yield {"api": api, "web": web, "port": port, "wport": wport, "settings": s, "pki": web_pki}
    finally:
        mp.undo()
        srv.stop()
    assert srv.error is None, srv.error


def _handshake(port: int, pki: dict[str, Path], version: ssl.TLSVersion) -> dict[str, Any]:
    """A handshake by a client that has a certificate loaded (as a browser with certificates in its store): the
    handshake messages the server sent, and whether the client's certificate was used."""
    ctx = ssl.create_default_context(cafile=str(pki["ca"]))
    ctx.load_cert_chain(str(pki["client"]), str(pki["client_key"]))
    ctx.minimum_version = ctx.maximum_version = version
    received: list[int] = []
    sent: list[int] = []

    def on_msg(conn: Any, direction: str, ver: Any, content_type: Any, msg_type: Any, data: bytes) -> None:
        if getattr(content_type, "name", "") == "HANDSHAKE":
            (received if direction == "read" else sent).append(int(msg_type))

    ctx._msg_callback = on_msg  # type: ignore[attr-defined]  # CPython's own handshake-transcript hook
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw, \
            ctx.wrap_socket(raw, server_hostname="127.0.0.1") as tls:
        tls.sendall(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        body = b""
        while chunk := tls.recv(4096):  # TLS 1.3: post-handshake messages would arrive here too
            body += chunk
        return {"received": received, "sent": sent, "cert": tls.getpeercert(binary_form=True),
                "version": tls.version(), "cipher": tls.cipher(), "status": body.split(b"\r\n", 1)[0]}


@pytest.mark.parametrize("version", [ssl.TLSVersion.TLSv1_3, ssl.TLSVersion.TLSv1_2])
def test_web_listener_never_asks_for_a_client_certificate(split: dict[str, Any], version: ssl.TLSVersion) -> None:
    if not hasattr(ssl.SSLContext, "_msg_callback"):  # pragma: no cover - CPython has it since 3.8
        pytest.skip("this Python cannot record handshake messages")
    api = _handshake(split["port"], split["pki"], version)
    web = _handshake(split["wport"], split["pki"], version)
    assert b"200" in api["status"] and b"200" in web["status"]
    # the main listener is unchanged: it asks, and the client (which has a certificate) answers with it
    assert CERTIFICATE_REQUEST in api["received"] and CERTIFICATE in api["sent"]
    # the web listener sends no certificate request, so nothing makes a browser look for a certificate
    assert CERTIFICATE_REQUEST not in web["received"], web["received"]
    assert CERTIFICATE not in web["sent"]
    # same server certificate, same protocol version and cipher on both
    assert web["cert"] == api["cert"]
    assert web["version"] == api["version"] and web["cipher"] == api["cipher"]


def test_web_listener_tls_policy_is_the_main_listeners(tiny_pack_dir: Path, web_pki: dict[str, Path],
                                                       tmp_path: Path) -> None:
    from pgw.service.server import build_hypercorn_config

    s = _settings(tmp_path, tiny_pack_dir, web_pki)
    main, web = build_hypercorn_config(s).create_ssl_context(), build_web_config(s).create_ssl_context()
    assert main.verify_mode == ssl.CERT_OPTIONAL and web.verify_mode == ssl.CERT_NONE
    assert web.minimum_version == main.minimum_version and web.maximum_version == main.maximum_version
    assert web.options == main.options
    assert [c["name"] for c in web.get_ciphers()] == [c["name"] for c in main.get_ciphers()]
    assert not web.get_ca_certs()  # no client CA: nothing to name in a certificate request
    assert build_web_config(s).bind == ["127.0.0.1:8442"]


REFUSED = ["/pgw/v1/models", "/pgw/v1/compute", "/pgw/v1/enroll", "/pgw/v1/sdk/enroll", "/pgw/v1/sdk/report",
           "/pgw/v1/admin/orgs", "/pgw/v1/admin/signup", "/pgw/v1/maskgen", "/pgw/v1/provision/models",
           "/pgw/v1/netprobe", "/pgw/v1/lane", "/readyz", "/metrics", "/platformx", "/platform/../pgw/v1/models",
           "/platform/%2e%2e/pgw/v1/models", "//platform/", "/docs", "/openapi.json"]


def test_sdk_and_admin_paths_are_refused_on_the_web_listener(split: dict[str, Any]) -> None:
    ca = str(split["pki"]["ca"])
    with httpx.Client(verify=ca, trust_env=False) as h:
        for path in REFUSED:
            for method in ("GET", "POST"):
                r = h.request(method, split["web"] + path, headers={"authorization": "Bearer pgwa-x"}, content=b"x")
                assert r.status_code == 421, (method, path, r.status_code)
                assert r.json()["error"]["kind"] == "misdirected" and split["api"] in r.json()["error"]["message"]
                assert r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"
        # the same paths exist on the API listener (a missing token is its own answer there, not 421)
        assert h.get(split["api"] + "/pgw/v1/models").status_code in (401, 403)
        assert h.get(split["api"] + "/metrics").status_code == 200
        assert h.get(split["web"] + "/healthz").text == "ok"
        r = h.get(split["web"] + "/", follow_redirects=False)
        assert r.status_code == 308 and r.headers["location"] == "/platform/"
        # the platform stays reachable on the API listener (old links), with the same pages
        assert h.get(split["api"] + "/platform/login").status_code == 200


async def test_stream_channel_is_not_reachable_on_the_web_listener(split: dict[str, Any]) -> None:
    import websockets

    ctx = ssl.create_default_context(cafile=str(split["pki"]["ca"]))
    for path in ("/pgw/v1/stream", "/platform/stream"):
        with pytest.raises(websockets.exceptions.InvalidStatus) as ei:
            async with websockets.connect(f"wss://127.0.0.1:{split['wport']}{path}", ssl=ctx):
                pass
        assert ei.value.response.status_code == 403


def test_platform_end_to_end_on_the_web_listener(split: dict[str, Any]) -> None:
    """Sign-up with a link, the session, a page, and an SDK key created with the CSRF token: all on the web
    listener, with the platform's cookie flags and headers; the key names the API address."""
    s: ServiceSettings = split["settings"]
    st = AccountsStore(s.accounts_db)  # type: ignore[arg-type]
    code, _ = st.create_signup_link()
    st.close()
    web = split["web"]
    with httpx.Client(verify=str(split["pki"]["ca"]), trust_env=False, base_url=web,
                      headers={"sec-fetch-site": "same-origin"}) as h:
        page = h.get("/platform/signup")
        assert page.status_code == 200 and "Get started with PGW" in page.text
        assert page.headers["x-frame-options"] == "DENY" and "default-src 'self'" in page.headers[
            "content-security-policy"]
        assert h.get("/platform/assets/platform.css").status_code == 200
        assert h.get("/platform", follow_redirects=False).headers["location"] == "/platform/"
        assert h.get("/platform/keys", follow_redirects=False).headers["location"] == "/platform/login"
        r = h.post("/platform/signup", data={"code": code, "org_name": "Web Bank"},
                   headers={"sec-fetch-site": "cross-site"})
        assert r.status_code == 403  # the same-origin rule holds here as on the main listener
        r = h.post("/platform/signup", data={"code": code, "org_name": "Web Bank"}, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/platform/keys?welcome=1"
        cookie = r.headers["set-cookie"].lower()
        assert "secure" in cookie and "httponly" in cookie and "samesite" in cookie
        keys = h.get("/platform/keys?welcome=1")
        assert "Web Bank" in keys.text and "Save this access token now" in keys.text
        assert h.post("/platform/keys", data={"name": "no-csrf"}).status_code == 403
        form = h.get("/platform/keys/new").text
        csrf = re.search(r'name="csrf" value="([^"]+)"', form)
        assert csrf is not None
        made = h.post("/platform/keys", data={"name": "backend", "csrf": csrf.group(1)})
        assert made.status_code == 200, made.text[:300]
        key = re.search(r"pgw_test_[A-Za-z0-9_.\-]+|pgw_live_[A-Za-z0-9_.\-]+", made.text)
        assert key is not None
    from pgw.enroll.sdk_key import SDKKey  # the key carries the address SDK clients use

    assert SDKKey.parse(key.group(0)).service_url == split["api"]


# ------------------------------------------------------------------------------------- no client identity
async def _call(app: Any, path: str, headers: list[tuple[bytes, bytes]] | None = None,
                scope_extra: dict[str, Any] | None = None) -> tuple[int, dict[str, Any] | None]:
    seen: dict[str, Any] = {}

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        seen.update(scope=scope)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    status: list[int] = []

    async def send(msg: Any) -> None:
        if msg["type"] == "http.response.start":
            status.append(msg["status"])

    async def receive() -> Any:
        return {"type": "http.request", "body": b"", "more_body": False}

    surface = app(inner)
    await surface({"type": "http", "method": "GET", "path": path, "headers": headers or [], **(scope_extra or {})},
                  receive, send)
    return status[0], seen.get("scope")


async def test_a_web_request_never_carries_a_client_identity() -> None:
    def make(inner: Any) -> WebSurface:
        return WebSurface(inner, "/platform", identity_headers=("X-Client-Cert-Subject", "X-Client-Cert", None))

    forged = [(b"X-Client-Cert-Subject", b"CN=gw-a"), (b"x-client-cert", b"-----BEGIN"), (b"cookie", b"a=b")]
    tls = {"extensions": {"tls": {"client_cert_name": "CN=gw-a", "client_cert_chain": ["pem"]}, "other": 1}}
    status, scope = await _call(make, "/platform/keys", forged, tls)
    assert status == 200 and scope is not None
    assert scope["headers"] == [(b"cookie", b"a=b")]
    assert scope["extensions"] == {"other": 1}
    assert tls["extensions"]["tls"]["client_cert_name"] == "CN=gw-a"  # the caller's scope is not edited
    for path in ("/pgw/v1/compute", "/platform/../pgw/v1/models", "/platformx", "/Platform/", ""):
        status, scope = await _call(make, path, forged, tls)
        assert status == 421 and scope is None, path


async def test_trusted_header_on_the_web_listener_reaches_no_tenant(tmp_path: Path, tiny_pack_dir: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """With a TLS-terminating proxy's identity header trusted on the main listener, the same header sent to the
    web listener's surface is dropped before the application's header-to-identity step sees it."""
    from pgw.service import create_app

    monkeypatch.setenv("PGW_PLATFORM_ENABLED", "1")
    tok = tmp_path / "tenants.txt"
    tok.write_text("")
    s = ServiceSettings(packs=[tiny_pack_dir], device="cpu", tokens_file=tok, accounts_db=tmp_path / "a.db",
                        public_url="http://127.0.0.1:9", trusted_client_cert_header="X-Client-Cert-Subject")
    app = create_app(s)
    assert app.state.pgw_platform_prefix == "/platform"
    seen: list[Any] = []
    from starlette.routing import Mount

    mount = next(r for r in app.router.routes if isinstance(r, Mount) and r.path == "/platform")
    platform = mount.app

    class Spy:
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            seen.append((scope.get("extensions") or {}).get("tls"))
            await platform(scope, receive, send)

    mount.app = Spy()
    web = WebSurface(app, "/platform", identity_headers=(s.trusted_client_cert_header,
                                                         s.trusted_client_cert_pem_header))
    hdr = {"x-client-cert-subject": "CN=gw-a"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://svc") as h:
        assert (await h.get("/platform/login", headers=hdr)).status_code == 200
    assert seen[-1] and seen[-1].get("client_cert_name") == "CN=gw-a"  # the main listener, behind its proxy
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web), base_url="https://svc") as h:
        assert (await h.get("/platform/login", headers=hdr)).status_code == 200
    assert not (seen[-1] or {}).get("client_cert_name")


# ------------------------------------------------------------------------------------- defaults and links
def test_defaults(tmp_path: Path, tiny_pack_dir: Path, web_pki: dict[str, Path]) -> None:
    s = _settings(tmp_path, tiny_pack_dir, web_pki)
    assert s.web_port == 8442 and s.web_listener is None
    assert s.web_listener_on(True) and not s.web_listener_on(False)  # on by default with the platform + client CA
    assert s.web_base_url(True) == "https://127.0.0.1:8442" and s.web_base_url(False) == "https://127.0.0.1:8443"
    no_ca = _settings(tmp_path, tiny_pack_dir, web_pki,
                      tls={"cert_file": web_pki["server"], "key_file": web_pki["server_key"]})
    assert not no_ca.web_listener_on(True)  # no client CA: no certificate request, nothing changes
    assert no_ca.web_base_url(True) == "https://127.0.0.1:8443"
    assert _settings(tmp_path, tiny_pack_dir, web_pki, tls={"cert_file": web_pki["server"], "key_file": web_pki[
        "server_key"]}, web_listener=True).web_listener_on(True)
    assert not _settings(tmp_path, tiny_pack_dir, web_pki, web_listener=False).web_listener_on(True)
    named = _settings(tmp_path, tiny_pack_dir, web_pki, web_public_url="https://platform.example/",
                      public_url="https://api.example:8443")
    assert named.web_base_url(True) == "https://platform.example" and named.public_url == "https://api.example:8443"
    assert _settings(tmp_path, tiny_pack_dir, web_pki, public_url="https://[2001:db8::1]:8443",
                     web_port=9000).web_base_url(True) == "https://[2001:db8::1]:9000"
    with pytest.raises(ValueError, match="web_port must differ from port"):
        _settings(tmp_path, tiny_pack_dir, web_pki, web_port=8443)
    with pytest.raises(ValueError, match="web_public_url"):
        _settings(tmp_path, tiny_pack_dir, web_pki, web_public_url="http://platform.example")
    _settings(tmp_path, tiny_pack_dir, web_pki, port=8442)  # the default web port taken by hand: no listener clash
    plain = ServiceSettings(packs=[tiny_pack_dir], device="cpu", web_listener=True)
    assert not plain.web_listener_on(True)  # no TLS at all (a proxy in front): nothing to split


def _link(args: list[str], env: dict[str, str], db: Path) -> str:
    from pgw.cli.accounts_cli import signup_link

    r = CliRunner().invoke(signup_link, ["create", "--accounts-db", str(db), *args], env=env)
    assert r.exit_code == 0, r.output
    return r.stdout.strip().splitlines()[0]


def test_signup_links_use_the_web_address(tmp_path: Path, tiny_pack_dir: Path, web_pki: dict[str, Path],
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("PGW_SERVICE_PUBLIC_URL", "PGW_SERVICE_WEB_PUBLIC_URL", "PGW_PLATFORM_ENABLED"):
        monkeypatch.delenv(k, raising=False)
    db = tmp_path / "accounts.db"
    api = "https://203.0.113.7:8443"
    pat = r"/platform/signup#pgws-[A-Za-z0-9_-]+"
    # the operator's shell has the service's environment: the link names the web listener
    svc = {"PGW_SERVICE_PUBLIC_URL": api, "PGW_PLATFORM_ENABLED": "1",
           "PGW_SERVICE_TLS__CERT_FILE": str(web_pki["server"]), "PGW_SERVICE_TLS__KEY_FILE": str(web_pki[
               "server_key"]), "PGW_SERVICE_TLS__CA_FILE": str(web_pki["ca"])}
    assert re.fullmatch(re.escape("https://203.0.113.7:8442") + pat, _link([], svc, db))
    assert re.fullmatch(re.escape("https://203.0.113.7:9443") + pat, _link([], {**svc, "PGW_SERVICE_WEB_PORT": "9443"},
                                                                         db))
    assert re.fullmatch(re.escape("https://platform.example") + pat,
                        _link([], {**svc, "PGW_SERVICE_WEB_PUBLIC_URL": "https://platform.example"}, db))
    assert re.fullmatch(re.escape("https://platform.example") + pat,
                        _link([], {"PGW_SERVICE_WEB_PUBLIC_URL": "https://platform.example"}, db))
    # no client CA (no certificate request, no web listener): the platform is at the service's address
    no_ca = {k: v for k, v in svc.items() if not k.endswith("CA_FILE")}
    assert re.fullmatch(re.escape(api) + pat, _link([], no_ca, db))
    assert re.fullmatch(re.escape(api) + pat, _link([], {**svc, "PGW_SERVICE_WEB_LISTENER": "false"}, db))
    # only the public URL known: that address
    assert re.fullmatch(re.escape(api) + pat, _link([], {"PGW_SERVICE_PUBLIC_URL": api}, db))
    # an explicit address wins
    assert re.fullmatch(re.escape("https://w.example:444") + pat, _link(["--web-url", "https://w.example:444"], svc,
                                                                      db))
    assert re.fullmatch(re.escape("https://old.example") + pat, _link(["--service-url", "https://old.example"], svc,
                                                                    db))
