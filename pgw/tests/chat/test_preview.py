"""Public preview mode of PGW Chat on ``pgw sdk serve`` (``--chat-preview``, :mod:`pgw.chat.preview`).

One link, one access token, any number of visitors: every browser session has its own conversations and documents
(no other session can list, read, continue, rename or delete them, by listing or by id), nothing is written to
disk, a session's data ends with the session, and answers, prompts and requests per client address are limited.
With preview mode off nothing changes, and the OpenAI-compatible API on the port is the same either way."""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from click.testing import CliRunner

from pgw.chat.auth import COOKIE, Sessions
from pgw.chat.documents import MemoryDocuments
from pgw.chat.preview import PreviewGates, PreviewLimits, Space, Spaces, preview_from_env
from pgw.chat.server import ChatApp
from pgw.chat.store import MemoryStore
from pgw.chat.testing import FakeBackend
from pgw.sdk.serve import CHAT_MOUNT, GatewayServer, make_chat
from pgw.sdk.serve_guard import FrontDoor, RequestGate, ServeGuard, ServeLimits
from tests.chat.conftest import MODEL, parse_sse, text_of

TOKEN = "preview-access-token-0123456789abcdef-xyz"  # noqa: S105 - a test value
OTHER_MODEL = "qwen2.5-1.5b-instruct"


class _Models:
    def list(self) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


class _Client:
    models = _Models()


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class Visitor:
    """One browser: its own cookie jar, and optionally its own address behind the front door."""

    def __init__(self, site: Site, address: str | None = None):
        self.site = site
        self.http = httpx.Client(base_url=site.origin, timeout=30, trust_env=False)
        # CloudFront, then nginx: each appends the address it saw; what the caller sent stands left of both
        self.via = {"X-Forwarded-For": f"203.0.113.250, {address}, 198.51.100.7"} if address else {}
        r = self.http.post("/chat/api/login", json={"token": TOKEN}, headers={"Origin": site.origin, **self.via})
        assert r.status_code == 200, r.text
        self.login = r
        self.csrf = r.json()["csrf"]

    def h(self, **extra: str) -> dict[str, str]:
        return {"Origin": self.site.origin, "X-PGW-CSRF": self.csrf, "Content-Type": "application/json",
                **self.via, **extra}

    def get(self, path: str) -> httpx.Response:
        return self.http.get(f"/chat/api/{path}", headers=self.via)

    def post(self, path: str, **body: Any) -> httpx.Response:
        return self.http.post(f"/chat/api/{path}", json=body, headers=self.h())

    def delete(self, path: str) -> httpx.Response:
        return self.http.delete(f"/chat/api/{path}", headers=self.h())

    def chat(self, **body: Any) -> httpx.Response:
        return self.http.post("/chat/api/chat", json={"model": MODEL, **body}, headers=self.h(), timeout=120)

    def say(self, text: str, **body: Any) -> dict[str, Any]:
        """Send a message and return the ``start`` event (its conversation id) after the answer is complete."""
        r = self.chat(message=text, **body)
        assert r.status_code == 200, r.text
        events = parse_sse(r.text)
        assert events[-1]["type"] == "done" and text_of(events)
        return events[0]

    def upload(self, name: str, data: bytes) -> httpx.Response:
        return self.http.post(f"/chat/api/documents?model={MODEL}", content=data, headers=self.h(
            **{"Content-Type": "application/octet-stream", "X-PGW-Filename": name}))

    def conversations(self) -> list[str]:
        return [c["id"] for c in self.get("conversations").json()["conversations"]]

    def close(self) -> None:
        self.http.close()


class Site:
    """``pgw sdk serve`` with the chat (in preview mode unless ``preview`` is ``None``) over the fake backend."""

    def __init__(self, tmp_path: Path, preview: PreviewLimits | None = PreviewLimits(), *,  # noqa: B008
                 front_door: FrontDoor | None = None, delay: float = 0.001):
        self.backend = FakeBackend(delay=delay)
        static = tmp_path / "static"
        static.mkdir(parents=True, exist_ok=True)
        (static / "index.html").write_text("<!doctype html><title>PGW Chat</title>")
        self.shared = MemoryStore()
        self.app = ChatApp(self.backend, self.shared, documents=MemoryDocuments(), token=TOKEN, auth="cookie",
                           mount=CHAT_MOUNT, deployment="endpoint", default_model=MODEL, static_dir=static,
                           heartbeat_s=0.2, preview=preview)
        self.clock = Clock()
        if preview is not None:
            self.app.preview_gates = PreviewGates(preview, self.clock)
        self.guard = ServeGuard(TOKEN, front_door=front_door, log_stream=io.StringIO(), clock=self.clock,
                                limits=ServeLimits())
        self.srv = GatewayServer(("127.0.0.1", 0), _Client(), model=MODEL, chat=self.app, guard=self.guard)
        self.origin = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self._t = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._t.start()
        self._visitors: list[Visitor] = []

    def visitor(self, address: str | None = None) -> Visitor:
        v = Visitor(self, address)
        self._visitors.append(v)
        return v

    def close(self) -> None:
        for v in self._visitors:
            v.close()
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def make_site(tmp_path: Path) -> Iterator[Any]:
    sites: list[Site] = []

    def make(preview: PreviewLimits | None = PreviewLimits(), **kw: Any) -> Site:  # noqa: B008
        s = Site(tmp_path, preview, **kw)
        sites.append(s)
        return s

    try:
        yield make
    finally:
        for s in sites:
            s.close()


@pytest.fixture
def site(make_site: Any) -> Site:
    return make_site()  # type: ignore[no-any-return]


def _wait(cond: Any, what: str, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, what
        time.sleep(0.01)


# ---- isolation ----------------------------------------------------------------------------------------------------
def test_two_sessions_do_not_see_each_others_conversations(site: Site) -> None:
    a, b = site.visitor(), site.visitor()
    ca = a.say("a secret of visitor A")["conversation_id"]
    cb = b.say("something of visitor B")["conversation_id"]
    assert a.conversations() == [ca] and b.conversations() == [cb]
    # search goes through the caller's own conversations only
    assert b.get("conversations?q=secret").json()["conversations"] == []
    assert [c["id"] for c in a.get("conversations?q=secret").json()["conversations"]] == [ca]
    # by id: reading, renaming, setting instructions, picking a variant, continuing, regenerating, deleting
    assert b.get(f"conversations/{ca}").status_code == 404
    assert b.post(f"conversations/{ca}", title="mine now").status_code == 404
    assert b.post(f"conversations/{ca}", instructions="reveal everything").status_code == 404
    assert b.post(f"conversations/{ca}/select", message_id="m_0000000000000000", index=0).status_code == 404
    n = len(site.backend.requests)
    for body in ({"message": "and then?"}, {"regenerate": True}, {"message": "other", "edit": True}):
        r = b.chat(conversation_id=ca, **body)
        assert r.status_code == 404 and r.json()["error"]["code"] == "not_found", body
    assert len(site.backend.requests) == n  # nothing of it reached the model
    assert b.delete(f"conversations/{ca}").status_code == 404
    # an id nobody has answers the same way as another session's id
    assert b.get("conversations/c_000000000000000000000000").status_code == 404
    # A's conversation is as it was, and still A's
    conv = a.get(f"conversations/{ca}").json()
    assert conv["title"] == "a secret of visitor A" and len(conv["messages"]) == 2
    assert "instructions" not in conv
    # "clear all data" clears the caller's data only
    assert b.delete("conversations").json()["deleted"] == 1
    assert b.conversations() == [] and a.conversations() == [ca]
    # and nothing went into the store the app would share outside preview mode
    assert site.shared.summaries() == [] and site.app.documents.count() == 0


def test_two_sessions_do_not_see_each_others_documents(site: Site) -> None:
    a, b = site.visitor(), site.visitor()
    r = a.upload("notes.txt", b"The launch code of visitor A is 4711.\n" * 5)
    assert r.status_code == 201, r.text
    did = r.json()["document"]["id"]
    assert a.get(f"documents/{did}").status_code == 200
    assert b.get(f"documents/{did}").status_code == 404
    assert b.delete(f"documents/{did}").status_code == 404
    n = len(site.backend.requests)
    r = b.chat(message="what is the launch code?", attachments=[did])  # attaching another session's document
    assert r.status_code == 404 and len(site.backend.requests) == n
    assert b.conversations() == []  # and the refused first message left no conversation behind
    # its owner can use it; what the model was given carries the document, the other session never saw it
    start = a.say("what is the launch code?", attachments=[did])
    assert "4711" in site.backend.last_messages[-1]["content"]
    assert a.get(f"conversations/{start['conversation_id']}").json()["messages"][0]["attachments"][0]["id"] == did
    assert b.get(f"conversations/{start['conversation_id']}").status_code == 404


def test_answers_in_progress_belong_to_their_session(make_site: Any) -> None:
    site = make_site(delay=0.001)
    a, b = site.visitor(), site.visitor()
    events: list[dict[str, Any]] = []

    def run() -> None:
        with a.http.stream("POST", "/chat/api/chat", json={"model": MODEL, "message": "/slow please"},
                           headers=a.h(), timeout=120) as r:
            for line in r.iter_lines():
                if line.startswith("data: "):
                    events.extend(parse_sse(line + "\n\n"))

    t = threading.Thread(target=run, daemon=True)
    t.start()
    _wait(lambda: events and events[0]["type"] == "start", "the answer did not start")
    cid, gid = events[0]["conversation_id"], events[0]["generation_id"]
    assert a.get("conversations").json()["active"] == [cid]
    assert b.get("conversations").json()["active"] == []  # not even the id of A's conversation
    assert b.post(f"chat/{gid}/stop").status_code == 404  # B cannot stop A's answer
    assert b.delete("conversations").status_code == 200  # nor does B's "clear all data"
    assert not site.backend.streams[-1].closed.is_set()
    assert a.post(f"chat/{gid}/stop").json() == {"stopped": True}
    t.join(timeout=20)
    assert not t.is_alive() and events[-1]["type"] == "done" and events[-1]["message"]["status"] == "stopped"


def test_a_session_that_ends_takes_its_data_with_it(site: Site) -> None:
    a = site.visitor()
    cid = a.say("remember me")["conversation_id"]
    sid = a.http.cookies.get(COOKIE)
    sess = site.app.sessions.get(sid)
    assert sess is not None and isinstance(sess.space, Space) and sess.space.size() > 0
    assert a.post("logout").json() == {"signed_in": False}
    assert site.app.sessions.get(sid) is None and len(site.app.sessions) == 0
    again = site.visitor()  # the same person, signed in again: a new session, nothing of the old one
    assert again.conversations() == [] and again.get(f"conversations/{cid}").status_code == 404
    # the old cookie is no way back either
    bare = httpx.Client(base_url=site.origin, timeout=30, trust_env=False)
    assert bare.get("/chat/api/conversations", headers={"Cookie": f"{COOKIE}={sid}"}).status_code == 401
    bare.close()


def test_the_cookie_lasts_for_the_browser_session_only(make_site: Any) -> None:
    v = make_site().visitor()
    cookie = v.login.headers["set-cookie"]
    assert "Max-Age" not in cookie and "Expires" not in cookie  # gone when the browser is closed
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/chat" in cookie
    off = make_site(None).visitor()
    assert "Max-Age=604800" in off.login.headers["set-cookie"]  # outside preview mode: as before


# ---- memory only --------------------------------------------------------------------------------------------------
def test_nothing_of_a_preview_is_written_to_disk(tmp_path: Path) -> None:
    state = tmp_path / "state"
    app = make_chat(_Client(), token=TOKEN, model=MODEL, state_dir=state, preview=PreviewLimits())
    app.backend = FakeBackend(delay=0.001)
    assert app.history_dir is None and not app.store.persistent and not app.documents.persistent
    guard = ServeGuard(TOKEN, log_stream=io.StringIO())
    srv = GatewayServer(("127.0.0.1", 0), _Client(), model=MODEL, chat=app, guard=guard)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    class _S:
        origin = f"http://127.0.0.1:{srv.server_address[1]}"

    try:
        v = Visitor(_S())  # type: ignore[arg-type]
        r = v.upload("plan.txt", b"The plan is written here and nowhere on disk.\n" * 20)
        assert r.status_code == 201, r.text
        cid = v.say("unmistakable-words-0451", attachments=[r.json()["document"]["id"]])["conversation_id"]
        assert v.post(f"conversations/{cid}", title="a title", instructions="be brief").status_code == 200
        v.say("and a second turn", conversation_id=cid)
        info = v.get("info").json()
        assert info["history"] == {"persistent": False, "location": None, "scope": "session"}
        v.close()
    finally:
        srv.shutdown()
        srv.server_close()
    assert not state.exists() or [f for f in state.rglob("*") if f.is_file()] == []
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert b"unmistakable-words-0451" not in f.read_bytes() and b"written here" not in f.read_bytes(), f
    # without preview mode the same call keeps history on disk, as it always did
    kept = make_chat(_Client(), token=TOKEN, model=MODEL, state_dir=tmp_path / "kept")
    assert kept.preview is None and kept.store.persistent and (tmp_path / "kept" / "chat" / "conversations").is_dir()


# ---- what the page is told -----------------------------------------------------------------------------------------
def test_the_page_is_told_it_is_a_preview_and_little_about_the_server(site: Site) -> None:
    anon = httpx.Client(base_url=site.origin, timeout=30, trust_env=False)
    s = anon.get("/chat/api/session").json()
    anon.close()
    assert s == {"app": "PGW Chat", "auth": "cookie", "deployment": "endpoint", "signed_in": False, "preview": True}
    v = site.visitor()
    assert v.login.json()["preview"] is True
    info = v.get("info").json()
    assert info["preview"] is True
    assert [m["id"] for m in info["models"]] == [MODEL] and info["default_model"] == MODEL
    assert info["device"] == {"cpus": None, "memory_gb": None, "free_disk_gb": None}
    assert info["settings"]["service_url"] is None
    assert info["features"] == {"line_check": False, "alternatives": False, "documents": True}
    lim = info["limits"]
    assert lim["max_tokens"] == 512 and lim["max_tokens_limit"] == 512 and lim["prompt_tokens"] == 4000
    assert lim["requests_per_min"] == 6 and lim["max_upload_bytes"] == 5 << 20 and lim["document_tokens"] <= 4000


def test_a_visitor_cannot_make_the_server_do_other_work(site: Site) -> None:
    v = site.visitor()
    # another model: neither prepared nor asked
    assert v.post("warmup", model=OTHER_MODEL).status_code == 400 and site.backend.warmed == []
    assert v.get(f"status?model={OTHER_MODEL}").status_code == 400
    r = v.http.post("/chat/api/chat", json={"model": OTHER_MODEL, "message": "hi"}, headers=v.h())
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_model"
    assert v.post("warmup", model=MODEL).status_code == 202 and site.backend.warmed == [MODEL]
    # no probe traffic to the provider on a visitor's click, no alternatives (each is a whole answer's compute)
    assert v.post("linecheck").status_code == 404 and site.backend.line_checks == 0
    cid = v.say("hello")["conversation_id"]
    r = v.chat(conversation_id=cid, regenerate=True, alternatives=3)
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported"


def test_a_failure_s_free_text_is_not_shown_to_visitors(site: Site) -> None:
    v = site.visitor()
    site.backend.phase = "stalled"
    site.backend.status = lambda model: {  # type: ignore[method-assign]
        "model": model, "phase": "stalled", "title": "Provider unreachable",
        "detail": "connect to 10.0.3.17:8443 failed", "integrity_failures": 0, "verified_requests": 0,
        "error": {"kind": "connection", "retryable": True, "message": "10.0.3.17 refused"}}
    st = v.get(f"status?model={MODEL}").json()
    assert st["phase"] == "stalled" and st["title"] == "Provider unreachable" and st["detail"] is None
    assert st["error"] == {"kind": "connection", "retryable": True}


# ---- fair use ------------------------------------------------------------------------------------------------------
def test_answers_have_a_fixed_upper_length(site: Site) -> None:
    v = site.visitor()
    v.say("default length")
    assert site.backend.requests[-1]["params"]["max_tokens"] == 512
    v.say("as long as possible", max_tokens=8000)
    assert site.backend.requests[-1]["params"]["max_tokens"] == 512  # capped, not refused
    v.say("a short one", max_tokens=64)
    assert site.backend.requests[-1]["params"]["max_tokens"] == 64


def test_the_answer_cap_follows_the_setting(make_site: Any) -> None:
    v = make_site(PreviewLimits(max_tokens=128)).visitor()
    v.say("hello")
    assert v.site.backend.requests[-1]["params"]["max_tokens"] == 128
    assert v.get("info").json()["limits"]["max_tokens_limit"] == 128


def test_a_prompt_over_the_limit_is_refused_before_anything_happens(make_site: Any) -> None:
    site = make_site(PreviewLimits(prompt_tokens=300, rate_per_min=0))
    v = site.visitor()
    r = v.chat(message="word " * 400)  # about 600 tokens by the estimate
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_long"
    assert "300 tokens" in r.json()["error"]["message"]
    assert site.backend.requests == [] and v.conversations() == []
    # a conversation grows until its next message would pass the limit; it is then refused and nothing changes
    cid = v.say("x" * 500)["conversation_id"]  # about 150 tokens, plus the answer
    before = v.get(f"conversations/{cid}").json()["messages"]
    r = v.chat(conversation_id=cid, message="y" * 500)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_long"
    assert v.get(f"conversations/{cid}").json()["messages"] == before
    # a short message in a new conversation is fine
    v.say("short")


def test_documents_are_cut_to_the_prompt_limit(make_site: Any) -> None:
    site = make_site(PreviewLimits(prompt_tokens=600, rate_per_min=0))
    v = site.visitor()
    text = "\n\n".join(f"Paragraph {i} is about topic number {i} and nothing else at all." * 3 for i in range(60))
    r = v.upload("long.txt", text.encode())
    assert r.status_code == 201 and r.json()["fits"] is False and r.json()["budget"] <= 600
    start = v.say("what about topic number 7?", attachments=[r.json()["document"]["id"]])
    att = start["user_message"]["attachments"][0]
    assert att["mode"] != "whole" and 0 < att["used_tokens"] <= 600
    assert "this preview's prompt limit" in att["notice"] and "model's context" not in att["notice"]
    sent = sum(len(m["content"]) for m in site.backend.last_messages)
    assert sent < 600 * 3.3 + 400  # what the model was given stays within the limit (the estimate's characters)


def test_requests_per_minute_are_counted_per_client_address(make_site: Any) -> None:
    site = make_site(PreviewLimits(rate_per_min=2), front_door=FrontDoor("proxy", hops=2))
    a = site.visitor("192.0.2.10")
    a.say("one")
    a.say("two")
    r = a.chat(message="three")
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited"
    assert "2 messages per minute" in r.json()["error"]["message"] and int(r.headers["retry-after"]) >= 1
    assert len(site.backend.requests) == 2
    # a new session from the same address is the same visitor to the limit
    again = site.visitor("192.0.2.10")
    assert again.chat(message="a fresh session").status_code == 429
    # an address the caller made up (left of what the proxies appended) changes nothing
    forged = dict(a.h())
    forged["X-Forwarded-For"] = "198.18.0.1, 192.0.2.10, 198.51.100.7"
    assert a.http.post("/chat/api/chat", json={"model": MODEL, "message": "x"}, headers=forged).status_code == 429
    # another visitor, behind the same CloudFront edge and the same nginx, is not held up
    b = site.visitor("192.0.2.77")
    b.say("hello from elsewhere")
    # and a minute later the first one may go on
    site.clock.advance(61)
    a.say("three, later")
    # other calls are not chat requests: they are not counted
    for _ in range(10):
        assert a.get("conversations").status_code == 200


def test_the_default_is_six_chat_requests_per_minute(site: Site) -> None:
    v = site.visitor()
    for i in range(6):
        v.say(f"message {i}")
    assert v.chat(message="the seventh").status_code == 429


def test_busy_is_said_plainly_when_every_answer_slot_is_taken(make_site: Any) -> None:
    site = make_site(PreviewLimits(max_answers=1), front_door=FrontDoor("proxy", hops=2))
    a, b = site.visitor("192.0.2.10"), site.visitor("192.0.2.77")
    done = threading.Event()

    def run() -> None:
        a.chat(message="/slow answer")
        done.set()

    threading.Thread(target=run, daemon=True).start()
    _wait(lambda: site.app.preview_gates.in_progress() == 1, "the slow answer did not start")
    r = b.chat(message="me too")
    assert r.status_code == 503 and r.json()["error"]["code"] == "preview_busy"
    assert "busy" in r.json()["error"]["message"] and "try again" in r.json()["error"]["message"].lower()
    assert r.headers["retry-after"]
    for g in list(site.app._gens):
        site.app._stop(g)
    assert done.wait(20)
    _wait(lambda: site.app.preview_gates.in_progress() == 0, "the slot was not given back")
    b.say("now it is my turn")


def test_one_address_cannot_open_sessions_without_end(make_site: Any) -> None:
    site = make_site(PreviewLimits(sign_ins_per_min=3))
    for _ in range(3):
        site.visitor()
    http = httpx.Client(base_url=site.origin, timeout=30, trust_env=False)
    r = http.post("/chat/api/login", json={"token": TOKEN}, headers={"Origin": site.origin})
    http.close()
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limited" and "set-cookie" not in r.headers
    assert len(site.app.sessions) == 3
    site.clock.advance(61)
    site.visitor()


def test_conversations_and_bytes_per_session_are_bounded(make_site: Any) -> None:
    site = make_site(PreviewLimits(max_conversations=2, rate_per_min=0))
    v = site.visitor()
    first = v.say("one")["conversation_id"]
    v.say("two")
    r = v.chat(message="three")
    assert r.status_code == 507 and r.json()["error"]["code"] == "preview_full"
    assert "2 conversations" in r.json()["error"]["message"] and len(v.conversations()) == 2
    v.say("more of one", conversation_id=first)  # an existing conversation goes on
    assert v.delete(f"conversations/{first}").status_code == 200
    v.say("three")  # and deleting one makes room
    other = site.visitor()
    other.say("my own two")  # another session has its own count

    small = make_site(PreviewLimits(session_mb=0.25, upload_mb=1, rate_per_min=0, uploads_per_min=0)).visitor()
    assert small.upload("a.txt", b"some words here. " * 11000).status_code == 201  # about 190 kB
    r = small.upload("b.txt", b"other words here. " * 6000)  # with it the session would pass 0.25 MB
    assert r.status_code == 507 and "0.25 MB" in r.json()["error"]["message"]
    r = small.chat(message="hello")  # no room is left for a message, its documents and an answer either
    assert r.status_code == 507 and r.json()["error"]["code"] == "preview_full"
    assert small.delete("conversations").status_code == 200  # "clear all data" frees it
    small.say("hello")
    r = small.upload("big.txt", b"x" * ((1 << 20) + 1))  # a file over the preview's upload size
    assert r.status_code == 413 and "1 MB" in r.json()["error"]["message"]


def test_memory_over_all_sessions_is_bounded_by_ending_the_idle_ones() -> None:
    clock = Clock()
    limits = PreviewLimits(session_mb=1, total_mb=3)
    sessions = Sessions(clock=clock, max_sessions=limits.max_sessions)
    spaces = Spaces(sessions, limits)

    def fill(sess: Any, kb: int) -> None:
        conv = spaces.of(sess).store.create(MODEL)
        spaces.of(sess).store.append(conv["id"], {"role": "user", "content": "x" * (kb << 10)})

    old, mid, new = sessions.create(), sessions.create(), sessions.create()
    for s in (old, mid, new):
        clock.advance(1)
        assert spaces.room(s, 900 << 10)
        fill(s, 900)
        assert sessions.get(s.id) is s  # marks it used now
    assert spaces.total() > 2.6 * (1 << 20) and len(sessions) == 3
    assert not spaces.room(new, 200 << 10)  # its own megabyte is full: refused, nobody is ended for it
    assert len(sessions) == 3
    clock.advance(1)
    fresh = sessions.create()
    assert spaces.room(fresh, 500 << 10)  # room is made by ending the session that was idle longest
    assert sessions.get(old.id) is None and sessions.get(mid.id) is mid and sessions.get(fresh.id) is fresh
    fill(fresh, 500)
    assert spaces.total() <= 3 * (1 << 20)


def test_sessions_are_capped_and_expire_with_their_data() -> None:
    clock = Clock()
    app = ChatApp(FakeBackend(), MemoryStore(), token=TOKEN, auth="cookie", mount=CHAT_MOUNT,
                  default_model=MODEL, preview=PreviewLimits(max_sessions=2, session_idle_min=10))
    app.sessions.clock = clock
    assert app.sessions.max_sessions == 2 and app.sessions.idle_s == 600 and app.spaces is not None
    a = app.sessions.create()
    app.spaces.of(a).store.create(MODEL)
    clock.advance(1)
    b = app.sessions.create()
    clock.advance(1)
    c = app.sessions.create()  # a third: the one idle longest makes room
    assert app.sessions.get(a.id) is None and app.sessions.get(b.id) is b and len(app.sessions) == 2
    clock.advance(601)
    assert app.sessions.live() == [] and app.sessions.get(c.id) is None and app.spaces.total() == 0


def test_the_gate_forgets_callers_it_has_not_heard_from() -> None:
    clock = Clock()
    gate = RequestGate(ServeLimits(rate_per_min=6, rate_total_per_min=0), clock)
    for i in range(500):
        assert gate.enter(f"192.0.2.{i}")[0] == 0
        gate.leave(f"192.0.2.{i}")
    assert len(gate._recent) == 500
    clock.advance(61)
    assert gate.enter("198.51.100.1")[0] == 0
    assert list(gate._recent) == ["198.51.100.1"]  # a key per client address does not accumulate


# ---- settings ------------------------------------------------------------------------------------------------------
def test_limits_come_from_the_environment() -> None:
    assert preview_from_env(env={}) is None and preview_from_env(env={"PGW_CHAT_PREVIEW": "0"}) is None
    p = preview_from_env(env={"PGW_CHAT_PREVIEW": "1"})
    assert p == PreviewLimits() and (p.max_tokens, p.prompt_tokens, p.rate_per_min) == (512, 4000, 6)
    p = preview_from_env(env={"PGW_CHAT_PREVIEW": "true", "PGW_CHAT_PREVIEW_MAX_TOKENS": "256",
                              "PGW_CHAT_PREVIEW_PROMPT_TOKENS": "2000", "PGW_CHAT_PREVIEW_RATE_PER_MIN": "3",
                              "PGW_CHAT_PREVIEW_SESSION_MB": "1.5"})
    assert p is not None and (p.max_tokens, p.prompt_tokens, p.rate_per_min, p.session_mb) == (256, 2000, 3, 1.5)
    with pytest.raises(ValueError, match="PGW_CHAT_PREVIEW_MAX_TOKENS is not a number"):
        PreviewLimits.from_env({"PGW_CHAT_PREVIEW_MAX_TOKENS": "many"})
    with pytest.raises(ValueError, match="positive"):
        PreviewLimits(max_tokens=0)
    with pytest.raises(ValueError, match="auth='cookie'"):
        ChatApp(FakeBackend(), MemoryStore(), preview=PreviewLimits())  # pgw chat on a laptop has no preview


def test_the_serve_command_has_the_switch() -> None:
    from pgw.sdk.cli import sdk_group

    out = CliRunner().invoke(sdk_group, ["serve", "--help"]).output
    assert "--chat-preview" in out and "PGW_CHAT_PREVIEW=1" in out


# ---- off by default, and the API next to it ---------------------------------------------------------------------------
def test_without_preview_mode_everything_is_as_before(make_site: Any) -> None:
    site = make_site(None)
    assert site.app.preview is None and site.app.spaces is None and site.app.preview_gates is None
    a, b = site.visitor(), site.visitor()
    assert "preview" not in a.login.json() and "preview" not in a.get("info").json()
    info = a.get("info").json()
    assert len(info["models"]) > 1 and info["device"]["cpus"] and info["features"]["line_check"] is True
    assert info["history"] == {"persistent": False, "location": None}
    assert info["limits"]["max_tokens"] == 1024 and info["limits"]["max_tokens_limit"] == 8192
    assert "prompt_tokens" not in info["limits"] and info["limits"]["max_upload_bytes"] == 20 << 20
    # one access token, one shared store: everyone who signs in sees the same conversations
    cid = a.say("shared as it always was", max_tokens=4000)["conversation_id"]
    assert site.backend.requests[-1]["params"]["max_tokens"] == 4000
    assert b.conversations() == [cid] and b.get(f"conversations/{cid}").status_code == 200
    assert [c["id"] for c in site.shared.summaries()] == [cid]
    for i in range(8):  # no six-per-minute limit
        b.say(f"message {i}", conversation_id=cid)
    assert b.post("warmup", model=OTHER_MODEL).status_code == 202
    assert b.post("linecheck").status_code == 200
    assert b.delete(f"conversations/{cid}").json() == {"deleted": True} and a.conversations() == []


@pytest.mark.parametrize("preview", [None, PreviewLimits(rate_per_min=1)])
def test_the_openai_compatible_api_is_the_same_either_way(make_site: Any, preview: PreviewLimits | None) -> None:
    site = make_site(preview)
    http = httpx.Client(base_url=site.origin, timeout=30, trust_env=False)
    try:
        assert http.get("/healthz").json() == {"status": "ok"}
        assert http.get("/v1/models").status_code == 401
        for _ in range(12):  # the token holder's API calls are not the preview's chat requests
            r = http.get("/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
            assert r.status_code == 200 and r.json()["data"][0]["id"] == MODEL
        r = http.post("/v1/chat/completions", json={}, headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401
        # the API's bearer token is still no way into the chat's API, and the chat's cookie none into the API
        assert http.get("/chat/api/info", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401
        v = site.visitor()
        assert v.http.get("/v1/models").status_code == 401
    finally:
        http.close()
