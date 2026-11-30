"""Sign-up links: ``pgw service signup-link create`` prints ``<provider>/platform/signup#<code>``; a client opens it,
names their organisation and is signed in to the developer platform with a new organisation and its access token.

Store (hash at rest, expiry, use count, revocation, replay, concurrent use, organisation scope and limits), the CLI,
the admin API route a separate platform process uses, and the platform's ``/signup`` on the service (rate limit,
same-origin rule, one-time display of the access token, nothing secret in the log).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from pgw.core.errors import ConfigError, PGWError
from pgw.service.accounts import AccountsStore, SignupLinkError
from tests.service.conftest import running_app
from tests.service.test_accounts import HTTPS_URL, URL, _settings

ADMIN = "pgwa-test-admin-token-0123456789"
DAY = 86400.0


class Clock:
    def __init__(self, t: float = 1_764_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _store(tmp_path: Path, clock: Any = None) -> AccountsStore:
    return AccountsStore(tmp_path / "accounts.db", clock=clock or Clock())


# ---------------------------------------------------------------------------------------------------- store
def test_code_is_hashed_at_rest_and_creates_a_scoped_org_and_token(tmp_path: Path) -> None:
    st = _store(tmp_path)
    code, rec = st.create_signup_link(actor="cli:op")
    assert code.startswith("pgws-") and len(code) > 40
    assert rec["state"] == "active" and rec["uses"] == 0 and rec["max_uses"] == 1
    assert "digest" not in rec and code not in json.dumps(st.list_signup_links())
    st.close()
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("accounts.db"))
    assert code.encode() not in raw and hashlib.sha256(code.encode()).digest() in raw

    other = st.create_org("other", "Other Co")
    assert other["org_id"] == "other"
    out = st.redeem_signup_link(code, "  Acme   Ltd ", client="10.0.0.9")
    assert re.fullmatch(r"acme-ltd-[0-9a-f]{6}", out["org_id"]) and out["org_name"] == "Acme Ltd"
    assert out["token"].startswith("pgwa-")
    org = st.get_org(out["org_id"])
    assert org["name"] == "Acme Ltd" and org["daily_token_quota"] is None and org["models"] is None
    # the token is an organisation token, exactly like `admin-token create --name console --org ORG`
    who = st.admin_for_token(out["token"])
    assert who == {"token_id": out["token_id"], "org_id": out["org_id"], "name": "console"}
    assert [t["org_id"] for t in st.list_admin_tokens()] == [out["org_id"]]
    assert st.get_signup_link(rec["link_id"])["state"] == "used"
    events = [(e["event"], e["actor"]) for e in st.audit_events()]
    assert ("signup_link.used", f"signup:{rec['link_id']}") in events
    assert ("signup_link.created", "cli:op") in events
    assert out["token"] not in json.dumps(st.audit_events()) and code not in json.dumps(st.audit_events())


def test_max_uses_replay_expiry_and_revoke(tmp_path: Path) -> None:
    clock = Clock()
    st = _store(tmp_path, clock)
    code, rec = st.create_signup_link(max_uses=2, expires_in_s=DAY)
    a = st.redeem_signup_link(code, "First")
    b = st.redeem_signup_link(code, "First")  # same name twice: two organisations, distinct ids
    assert a["org_id"] != b["org_id"] and a["token"] != b["token"]
    with pytest.raises(SignupLinkError) as ei:  # replay beyond max uses
        st.redeem_signup_link(code, "Third")
    assert ei.value.reason == "used" and "already been used" in ei.value.message
    assert len(st.list_orgs()) == 2 and st.get_signup_link(rec["link_id"])["uses"] == 2

    code2, rec2 = st.create_signup_link(expires_in_s=DAY)
    clock.t += DAY + 1
    assert st.get_signup_link(rec2["link_id"])["state"] == "expired"
    with pytest.raises(SignupLinkError) as ei:
        st.redeem_signup_link(code2, "Late")
    assert ei.value.reason == "expired" and "expired" in ei.value.message

    code3, rec3 = st.create_signup_link()
    st.revoke_signup_link(rec3["link_id"], actor="cli:op")
    with pytest.raises(SignupLinkError) as ei:
        st.redeem_signup_link(code3, "Withdrawn")
    assert ei.value.reason == "revoked"
    for bad in ("pgws-" + "A" * 43, "nope", "", code3[:-1], "x" * 300):
        with pytest.raises(SignupLinkError) as ei:
            st.redeem_signup_link(bad, "Guess")
        assert ei.value.reason == "invalid"
    assert len(st.list_orgs()) == 2
    refused = [e["detail"]["reason"] for e in st.audit_events() if e["event"] == "signup_link.refused"]
    assert sorted(set(refused)) == ["expired", "invalid", "revoked", "used"]
    with pytest.raises(PGWError):
        st.revoke_signup_link("sl_000000000000")


def test_invalid_names_and_options_do_not_use_the_code(tmp_path: Path) -> None:
    st = _store(tmp_path)
    code, rec = st.create_signup_link()
    for name in ("", "   ", "x" * 65, "bad\x00name"):
        with pytest.raises(ConfigError):
            st.redeem_signup_link(code, name)
    assert st.get_signup_link(rec["link_id"])["uses"] == 0
    out = st.redeem_signup_link(code, "Ünïcode GmbH")
    assert re.fullmatch(r"unicode-gmbh-[0-9a-f]{6}", out["org_id"])
    for kw in ({"max_uses": 0}, {"max_uses": 1001}, {"expires_in_s": 0}, {"expires_in_s": 91 * DAY},
               {"org_quota": 0}, {"models": ["bad model"]}):
        with pytest.raises(ConfigError):
            st.create_signup_link(**kw)  # type: ignore[arg-type]


def test_concurrent_redemptions_never_exceed_max_uses(tmp_path: Path) -> None:
    st = AccountsStore(tmp_path / "accounts.db")
    code, rec = st.create_signup_link(max_uses=3)
    ok: list[str] = []
    refused: list[str] = []

    def go(i: int) -> None:
        mine = AccountsStore(tmp_path / "accounts.db")
        try:
            ok.append(mine.redeem_signup_link(code, f"Racer {i}")["org_id"])
        except SignupLinkError as exc:
            refused.append(exc.reason)
        finally:
            mine.close()

    threads = [threading.Thread(target=go, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ok) == 3 and refused == ["used"] * 9
    assert st.get_signup_link(rec["link_id"])["uses"] == 3 and len(st.list_orgs()) == 3


def test_org_quota_and_models_scope_bind_the_new_org(tmp_path: Path) -> None:
    st = _store(tmp_path)
    code, rec = st.create_signup_link(org_quota=5000, models=["m1", "m0", "m1"])
    assert rec["models"] == ["m0", "m1"] and rec["org_quota"] == 5000
    out = st.redeem_signup_link(code, "Scoped")
    org = st.get_org(out["org_id"])
    assert org["daily_token_quota"] == 5000 and org["models"] == ["m0", "m1"]
    _, k = st.create_key(out["org_id"], "all", URL, None)
    assert k.models == ["m0", "m1"]  # "every model" means every model the organisation may use
    _, k = st.create_key(out["org_id"], "one", URL, None, models=["m1"])
    assert k.models == ["m1"]
    with pytest.raises(ConfigError, match="may only use"):
        st.create_key(out["org_id"], "wider", URL, None, models=["m2"])


# ---------------------------------------------------------------------------------------------------- CLI
def test_cli_create_list_revoke(tmp_path: Path) -> None:
    from pgw.cli.main import cli

    db = tmp_path / "accounts.db"
    runner = CliRunner()
    r = runner.invoke(cli, ["service", "signup-link", "create", "--max-uses", "3", "--expires-in", "2d",
                            "--org-quota", "100000", "--models", "qwen2.5-7b-instruct", "--service-url", HTTPS_URL,
                            "--accounts-db", str(db)], env={"PGW_PLATFORM_PATH_PREFIX": ""})
    assert r.exit_code == 0, r.output
    link = r.stdout.strip()
    m = re.fullmatch(re.escape(HTTPS_URL) + r"/platform/signup#(pgws-[A-Za-z0-9_-]+)", link)
    assert m, link
    assert "3 uses" in r.stderr and "signup-link revoke sl_" in r.stderr
    st = AccountsStore(db)
    (rec,) = st.list_signup_links()
    assert rec["max_uses"] == 3 and rec["org_quota"] == 100000 and rec["models"] == ["qwen2.5-7b-instruct"]
    assert 2 * DAY - 60 < rec["expires_at"] - rec["created_at"] <= 2 * DAY
    r = runner.invoke(cli, ["service", "signup-link", "list", "--accounts-db", str(db)])
    assert r.exit_code == 0 and rec["link_id"] in r.stdout and "uses=0/3" in r.stdout and m.group(1) not in r.stdout
    r = runner.invoke(cli, ["service", "signup-link", "revoke", rec["link_id"], "--accounts-db", str(db)])
    assert r.exit_code == 0 and json.loads(r.stdout)["state"] == "revoked"
    r = runner.invoke(cli, ["service", "signup-link", "create", "--service-url", "http://example.com",
                            "--accounts-db", str(db)])
    assert r.exit_code != 0  # plain http only to loopback, as for keys
    r = runner.invoke(cli, ["service", "signup-link", "create", "--service-url", HTTPS_URL, "--platform-path",
                            "/dev/", "--json", "--accounts-db", str(db)])
    assert r.exit_code == 0 and json.loads(r.stdout)["url"].startswith(HTTPS_URL + "/dev/signup#pgws-")


# ------------------------------------------------------------------------------------------------ service
def _platform_settings(tmp_path: Path, pack_dir: Path, monkeypatch: Any) -> Any:
    monkeypatch.setenv("PGW_PLATFORM_ENABLED", "1")
    return _settings(tmp_path, pack_dir, accounts_admin_api=True,
                     accounts_admin_token_sha256=[hashlib.sha256(ADMIN.encode()).hexdigest()])


def _browser(app: Any, client: str = "10.1.2.3") -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(client, 4444)), base_url="https://svc",
                             headers={"sec-fetch-site": "same-origin"})


async def test_platform_signup_signs_in_and_shows_the_token_once(tmp_path: Path, tiny_pack_dir: Path,
                                                                 monkeypatch: Any, caplog: Any) -> None:
    caplog.set_level(logging.DEBUG)
    s = _platform_settings(tmp_path, tiny_pack_dir, monkeypatch)
    st = AccountsStore(s.accounts_db)
    code, _rec = st.create_signup_link()
    async with running_app(s) as app, _browser(app) as h:
        page = await h.get("/platform/signup")
        assert page.status_code == 200 and 'id="signup-code"' in page.text and 'name="org_name"' in page.text
        assert (await h.get("/platform/signup?code=pgws-x", follow_redirects=False)).status_code == 303
        r = await h.post("/platform/signup", data={"code": code, "org_name": "NewCo Ltd"}, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/platform/keys?welcome=1"
        assert "pgw_platform=" in r.headers["set-cookie"] and "samesite=strict" in r.headers["set-cookie"].lower()
        keys = await h.get("/platform/keys?welcome=1")
        assert keys.status_code == 200 and "NewCo Ltd" in keys.text and "Save this access token now" in keys.text
        token = re.search(r'id="access-token">(pgwa-[A-Za-z0-9_-]+)<', keys.text)
        assert token, keys.text[:2000]
        assert "/quickstart" in keys.text and "/keys/new" in keys.text
        again = await h.get("/platform/keys?welcome=1")
        assert again.status_code == 200 and token.group(1) not in again.text  # shown once
        # the session can create an SDK key for its own organisation only
        csrf = re.search(r'name="csrf" value="([^"]+)"', again.text)
        assert csrf
        made = await h.post("/platform/keys", data={"csrf": csrf.group(1), "name": "backend", "env": "live"})
        assert made.status_code == 200 and re.search(r'id="new-key">pgw_live_', made.text)
        (org,) = st.list_orgs()
        assert org["name"] == "NewCo Ltd" and [k.org_id for k in st.list_keys()] == [org["org_id"]]
        # the token signs in later like an operator-issued console token, and only sees its organisation
        async with _browser(app, "10.9.9.9") as h2:
            assert (await h2.post("/platform/login", data={"token": token.group(1)},
                                  follow_redirects=False)).status_code == 303
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://svc") as api:
            auth = {"authorization": f"Bearer {token.group(1)}"}
            orgs = (await api.get("/pgw/v1/admin/orgs", headers=auth)).json()["orgs"]
            assert [o["org_id"] for o in orgs] == [org["org_id"]]
            st.create_org("victim")
            assert (await api.get("/pgw/v1/admin/orgs/victim", headers=auth)).status_code == 403
            assert (await api.post("/pgw/v1/admin/orgs", headers=auth, json={"org_id": "x"})).status_code == 403
            assert (await api.post("/pgw/v1/admin/signup", headers=auth,
                                   json={"code": code, "org_name": "x"})).status_code == 403
        # replay of a used link: a clear message, no new organisation
        async with _browser(app, "10.4.4.4") as h3:
            r = await h3.post("/platform/signup", data={"code": code, "org_name": "Again"})
            assert r.status_code == 403 and "already been used" in r.text
    assert len(st.list_orgs()) == 2  # NewCo and victim
    assert code not in caplog.text and token.group(1) not in caplog.text


async def test_platform_signup_errors_rate_limit_and_origin(tmp_path: Path, tiny_pack_dir: Path,
                                                            monkeypatch: Any) -> None:
    s = _platform_settings(tmp_path, tiny_pack_dir, monkeypatch)
    st = AccountsStore(s.accounts_db)
    code, rec = st.create_signup_link()
    expired, _ = st.create_signup_link(expires_in_s=1)
    revoked, rec_r = st.create_signup_link()
    st.revoke_signup_link(rec_r["link_id"])
    import time as _t

    _t.sleep(1.1)
    async with running_app(s) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("10.7.7.7", 1)),
                                     base_url="https://svc") as h:
            r = await h.post("/platform/signup", data={"code": code, "org_name": "Evil"},
                             headers={"sec-fetch-site": "cross-site"})
            assert r.status_code == 403 and "Cross-origin" in r.text
            r = await h.post("/platform/signup", data={"code": code, "org_name": "Evil"},
                             headers={"origin": "https://evil.example"})
            assert r.status_code == 403
        async with _browser(app, "10.5.5.5") as h:
            r = await h.post("/platform/signup", data={"code": expired, "org_name": "Late"})
            assert r.status_code == 403 and "has expired" in r.text
            r = await h.post("/platform/signup", data={"code": revoked, "org_name": "Late"})
            assert r.status_code == 403 and "withdrawn" in r.text
            r = await h.post("/platform/signup", data={"code": code, "org_name": "   "})
            assert r.status_code == 400 and "organisation name" in r.text
            assert f'value="{code}"' in r.text  # kept in the form body (never a URL) so the visitor can retry
            assert st.get_signup_link(rec["link_id"])["uses"] == 0
            for i in range(7):  # wrong guesses: 10 refusals a minute per address, then 429 even for a good code
                r = await h.post("/platform/signup", data={"code": f"pgws-guess{i}", "org_name": "G"})
                assert r.status_code == 403 and "not valid" in r.text, i
            r = await h.post("/platform/signup", data={"code": "", "org_name": "G"})
            assert r.status_code == 400
            r = await h.post("/platform/signup", data={"code": code, "org_name": "Good"})
            assert r.status_code == 429 and "Too many" in r.text
        async with _browser(app, "10.6.6.6") as h:  # every attempt counts toward a wider cap per address
            for _ in range(20):
                r = await h.post("/platform/signup", data={"code": code, "org_name": ""})
                assert r.status_code == 400
            r = await h.post("/platform/signup", data={"code": code, "org_name": "Good"})
            assert r.status_code == 429
        async with _browser(app, "10.8.8.8") as h:
            r = await h.post("/platform/signup", data={"code": code, "org_name": "Good"}, follow_redirects=False)
            assert r.status_code == 303
    assert [o["name"] for o in st.list_orgs()] == ["Good"]


async def test_admin_signup_route_for_a_separate_platform(tmp_path: Path, tiny_pack_dir: Path,
                                                         monkeypatch: Any) -> None:
    from pgw.platform.client import AccountsError, HttpAccountsClient

    s = _platform_settings(tmp_path, tiny_pack_dir, monkeypatch)
    st = AccountsStore(s.accounts_db)
    code, _ = st.create_signup_link()
    async with running_app(s) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://svc") as api:
            r = await api.post("/pgw/v1/admin/signup", json={"code": code, "org_name": "X"})
            assert r.status_code == 401
            r = await api.post("/pgw/v1/admin/signup", json={"code": 5}, headers={"authorization": f"Bearer {ADMIN}"})
            assert r.status_code == 400
            r = await api.post("/pgw/v1/admin/signup", json={"code": code, "org_name": "Remote Co"},
                               headers={"authorization": f"Bearer {ADMIN}"})
            assert r.status_code == 200 and r.json()["token"].startswith("pgwa-")
            r = await api.post("/pgw/v1/admin/signup", json={"code": code, "org_name": "Remote Co"},
                               headers={"authorization": f"Bearer {ADMIN}"})
            assert r.status_code == 401 and "already been used" in r.json()["error"]["message"]
    # the HTTP client maps the replies (transport stub: no network)
    code2, _ = st.create_signup_link()

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        try:
            return httpx.Response(200, json=st.redeem_signup_link(body["code"], body["org_name"]))
        except SignupLinkError as exc:
            return httpx.Response(401, json={"error": {"code": "unauthenticated", "message": exc.message}})

    cl = HttpAccountsClient("https://svc", ADMIN, transport=httpx.MockTransport(handler))
    done = cl.signup(code2, "Via HTTP", client="10.0.0.1")
    assert done.org_name == "Via HTTP" and done.principal.role == "admin" and done.token.startswith("pgwa-")
    assert st.admin_for_token(done.token)["org_id"] == done.principal.org_id  # type: ignore[index]
    with pytest.raises(AccountsError) as ei:
        cl.signup(code2, "Via HTTP", client="10.0.0.1")
    assert ei.value.kind == "denied" and "already been used" in ei.value.message


def test_platform_without_signup_support_says_so() -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from pgw.platform import PlatformSettings, mount_platform
    from pgw.platform.fixtures import FixtureAccounts

    app = FastAPI()
    mount_platform(app, FixtureAccounts(), PlatformSettings())
    c = TestClient(app, base_url="https://pgw.test")
    r = c.get("/platform/signup")
    assert r.status_code == 200 and "not available on this provider" in r.text and 'name="code"' not in r.text
    assert c.post("/platform/signup", data={"code": "pgws-x", "org_name": "x"}).status_code == 404
