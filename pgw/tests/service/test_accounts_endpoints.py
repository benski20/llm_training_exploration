"""An endpoint tells the service where its chat is (``POST /pgw/v1/sdk/endpoint``), and the platform's Chat page
lists the organisation's endpoints from that. The service learns an address, a name, a model and a state: these
tests check the allow-list, that nothing else is stored, the limits, and that the record goes away."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from pgw.sdk.presence import Presence, build_record, chat_address, endpoint_name
from pgw.service.accounts import ENDPOINT_FORGET_S, SDK_ENDPOINT_PATH, AccountsStore, parse_chat_url
from tests.service.conftest import running_app
from tests.service.test_accounts import _new_key, _post
from tests.service.test_accounts_reports import ADMIN, _admin_settings, _call

URL = "https://d111111abcdef8.cloudfront.net/chat/"


def test_only_a_plain_chat_address_is_taken() -> None:
    for ok in (URL, "http://10.0.3.7:8000/chat/", "https://llm.bank.example/team-a/chat/", "http://[fd00::7]:8000/chat/",
               "http://localhost:8000/chat/"):
        assert parse_chat_url(ok) == ok, ok
    for bad in ("javascript:alert(1)", "https://h.example/chat", "https://h.example/", "https://u:p@h.example/chat/",
                "https://h.example/chat/?token=abc", "https://h.example/chat/#token=abc", "ftp://h.example/chat/",
                " https://h.example/chat/", 'https://h.example/"><script>/chat/', "https://h.example/chat/\n",
                "https://" + "a" * 300 + ".example/chat/", "https:///chat/", "https://h_ost!/chat/", None, 7, ""):
        assert parse_chat_url(bad) is None, bad


def test_the_endpoint_sends_an_address_and_a_state_and_nothing_else() -> None:
    assert chat_address("https://d1.cloudfront.net") == "https://d1.cloudfront.net/chat/"
    assert chat_address("http://10.0.3.7:8000/v1") == "http://10.0.3.7:8000/chat/"
    assert chat_address("https://LLM.example/chat/") == "https://llm.example/chat/"
    for bad in ("d1.cloudfront.net", "https://u@h.example", "https://h.example/?a=1", "https://h.example/#x",
                "ftp://h.example", "https://h.example/a b"):
        with pytest.raises(ValueError, match="public address"):
            chat_address(bad)
    assert endpoint_name("pgw-ep-endpoint") == "pgw-ep-endpoint" and endpoint_name("my server (2)") == "my-server-2"
    assert endpoint_name("", "host-1") == "host-1" and endpoint_name("***") == "endpoint"
    rec = build_record(name="pgw-ep-endpoint", chat_url=URL, model="qwen2.5-7b-instruct", status="setup", progress=0.4217)
    assert rec == {"id": "pgw-ep-endpoint", "name": "pgw-ep-endpoint", "chat_url": URL, "model": "qwen2.5-7b-instruct",
                   "status": "setup", "progress": 0.422}
    assert build_record(name="a", chat_url=URL, model=None, status="ready", progress=0.5)["progress"] is None
    assert build_record(name="a", chat_url=URL, model=None, status="??")["status"] == "starting"


class _Reply:
    def __init__(self, status: int):
        self.status_code = status


class _Http:
    def __init__(self, sess: _Session):
        self.sess = sess

    def __enter__(self) -> _Http:
        return self

    def __exit__(self, *a: Any) -> None:
        return None

    def post(self, path: str, json: dict[str, Any]) -> _Reply:
        self.sess.posts.append((path, json))
        if self.sess.fail:
            raise OSError("unreachable")
        return _Reply(self.sess.status)


class _Session:
    def __init__(self) -> None:
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.status = 200
        self.fail = False

    def http_client(self, timeout_s: float = 10.0) -> _Http:
        return _Http(self)


def test_presence_beats_follow_the_state_and_say_goodbye() -> None:
    sess = _Session()
    state: list[tuple[str, float | None]] = [("setup", 0.25)]
    p = Presence(lambda: sess, name="pgw-ep-endpoint", chat_url=URL, model="m", state=lambda: state[0])
    assert p.beat() == "setup" and sess.posts[-1] == (SDK_ENDPOINT_PATH, {
        "id": "pgw-ep-endpoint", "name": "pgw-ep-endpoint", "chat_url": URL, "model": "m", "status": "setup",
        "progress": 0.25})
    state[0] = ("ready", None)
    assert p.beat() == "ready" and sess.posts[-1][1]["status"] == "ready" and p.sent == 2
    # the service cannot be reached: nothing is raised, the next beat tries again
    sess.fail = True
    assert p.beat() == "ready" and p.last_error == "OSError" and p.sent == 2
    sess.fail = False
    p.close()
    assert sess.posts[-1] == (SDK_ENDPOINT_PATH, {"id": "pgw-ep-endpoint", "gone": True})
    # a provider without the route turns it off; an endpoint that never registered does not say goodbye
    old = _Session()
    old.status = 404
    q = Presence(lambda: old, name="a", chat_url=URL, model=None, state=lambda: ("ready", None))
    q.beat()
    assert q.enabled is False
    q.beat()
    q.close()
    assert len(old.posts) == 1
    # not enrolled yet: nothing is sent
    r = Presence(lambda: None, name="a", chat_url=URL, model=None, state=lambda: ("ready", None))
    assert r.beat() == "ready" and r.sent == 0


async def test_an_endpoint_registers_and_the_platform_lists_it(tmp_path: Path, tiny_pack_dir: Path) -> None:
    s = _admin_settings(tmp_path, tiny_pack_dir)
    key, _rec = _new_key(s)
    async with running_app(s) as app:
        acc = app.state.pgw.accounts
        now = [1_800_000_000.0]
        acc.clock = acc.store.clock = lambda: now[0]
        r = await _post(app, key.encode(), {"gateway_name": "host-1", "client_name": "host-1", "sdk_version": "0.1"})
        assert r.status_code == 200, r.text
        tok = r.json()["service_token"]
        rec = {"id": "pgw-ep-endpoint", "name": "pgw-ep-endpoint", "chat_url": URL, "model": "tiny-qwen2",
               "status": "setup", "progress": 0.4,
               # none of this is in the allow-list: it is not stored
               "token": "T" * 43, "access_token": "do-not-store", "prompt": "do-not-store", "note": "do-not-store"}
        r = await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json=rec)
        assert r.status_code == 200 and r.json() == {"registered": True, "renew_s": 60}, r.text
        assert (await _call(app, "POST", SDK_ENDPOINT_PATH, token="nope", json=rec)).status_code == 401
        assert (await _call(app, "POST", SDK_ENDPOINT_PATH, token=ADMIN, json=rec)).status_code in (401, 403)
        got = (await _call(app, "GET", "/pgw/v1/admin/orgs/acme/endpoints", token=ADMIN)).json()["endpoints"]
        assert len(got) == 1 and {k: got[0][k] for k in ("id", "name", "chat_url", "model", "status", "progress")} == {
            "id": "pgw-ep-endpoint", "name": "pgw-ep-endpoint", "chat_url": URL, "model": "tiny-qwen2",
            "status": "setup", "progress": 0.4}
        assert got[0]["first_seen"] == got[0]["last_seen"] == now[0]
        raw = sqlite3.connect(s.accounts_db)
        stored = json.dumps(raw.execute("SELECT * FROM endpoints").fetchall())
        raw.close()
        assert "do-not-store" not in stored and "T" * 43 not in stored
        assert (await _call(app, "GET", "/pgw/v1/admin/orgs/other/endpoints", token=ADMIN)).json()["endpoints"] == []
        # too fast: refused; a minute later the state is renewed in the same row
        again = await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json={**rec, "status": "ready"})
        assert again.status_code == 429 and "too fast" in again.text
        now[0] += 60
        ready = {**rec, "status": "ready", "progress": None}
        assert (await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json=ready)).status_code == 200
        (row,) = (await _call(app, "GET", "/pgw/v1/admin/orgs/acme/endpoints", token=ADMIN)).json()["endpoints"]
        assert row["status"] == "ready" and row["progress"] is None and row["last_seen"] - row["first_seen"] == 60
        # what is not a plain record is refused whole
        for n, bad in enumerate(({**ready, "chat_url": "javascript:alert(1)"}, {**ready, "chat_url": URL + "?t=1"},
                                 {**ready, "id": "a b"}, {**ready, "name": "<b>"}, {**ready, "status": "done"},
                                 {**ready, "progress": 2}, {**ready, "model": "a b"}, ["x"])):
            if isinstance(bad, dict) and bad.get("id") == ready["id"]:
                now[0] += 60
            r = await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json=bad)
            assert r.status_code == 400, (n, r.text)
        # the platform's in-process client and its page type see the same
        from pgw.service.platform_accounts import ServiceAccountsClient

        (ep,) = ServiceAccountsClient(acc).endpoints("acme")
        assert (ep.name, ep.chat_url, ep.status, ep.model) == ("pgw-ep-endpoint", URL, "ready", "tiny-qwen2")
        # a second endpoint of the organisation; then the first one stops and says so
        now[0] += 60
        two = {**ready, "id": "pgw-ep-staging", "name": "pgw-ep-staging", "chat_url": "http://10.0.3.7:8000/chat/"}
        assert (await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json=two)).status_code == 200
        names = [e["id"] for e in (await _call(app, "GET", "/pgw/v1/admin/orgs/acme/endpoints", token=ADMIN)).json()["endpoints"]]
        assert names == ["pgw-ep-staging", "pgw-ep-endpoint"]  # most recently seen first
        gone = await _call(app, "POST", SDK_ENDPOINT_PATH, token=tok, json={"id": "pgw-ep-endpoint", "gone": True})
        assert gone.status_code == 200 and gone.json() == {"registered": False}
        assert [e.name for e in ServiceAccountsClient(acc).endpoints("acme")] == ["pgw-ep-staging"]
        # one that just stops is kept for a week (the page shows it as not seen), then forgotten
        now[0] += ENDPOINT_FORGET_S - 10
        assert len(acc.store.endpoints("acme")) == 1
        now[0] += 20
        assert acc.store.endpoints("acme") == []


def test_an_organisation_keeps_at_most_32_endpoints(tmp_path: Path) -> None:
    st = AccountsStore(tmp_path / "a.db")
    now = [1000.0]
    st.clock = lambda: now[0]
    for i in range(40):
        now[0] += 1
        st.upsert_endpoint("acme", "ab" * 8, {"id": f"ep-{i}", "name": f"ep-{i}", "chat_url": URL, "model": None,
                                             "status": "ready", "progress": None})
    got = [e["id"] for e in st.endpoints("acme")]
    assert len(got) == 32 and got[0] == "ep-39" and "ep-7" not in got and st.endpoints("other") == []
    st.remove_endpoint("acme", "ep-39")
    assert len(st.endpoints("acme")) == 31
