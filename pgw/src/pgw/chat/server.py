"""The HTTP side of PGW Chat: the built web app plus a small JSON / SSE API over the client library.

The same code serves two deployments (:class:`ChatApp` is the application, :class:`ChatHandler` the request
handling; neither is forked):

**``pgw chat``** (:class:`ChatServer`): the user's own machine; the browser on it is the only intended client.

* **Loopback only.** The socket is bound to ``127.0.0.1``; :class:`ChatServer` refuses any other address.
* **Per-launch token.** 256 random bits drawn at start. Every ``/api/`` call must carry ``Authorization: Bearer
  <token>`` (constant-time compare), so other local users and other web pages cannot call the API. The browser gets
  the token in the URL *fragment* (``/#token=...``), which browsers never send to a server, keeps it in
  ``sessionStorage`` and removes it from the address bar.
* **DNS rebinding.** Every request (static files included) must name this server in ``Host`` (``127.0.0.1:<port>``
  or ``localhost:<port>``).

**A customer's endpoint** (``pgw sdk serve`` mounts a :class:`ChatApp` under ``/chat`` next to the OpenAI-compatible
API, on the same port; :mod:`pgw.sdk.serve`): people on other machines of the customer's network open it, usually
through a load balancer, so the server cannot know its public name and a fragment token cannot be handed over.

* **Sign-in.** ``POST api/login {token}`` with the endpoint's access token (the bearer token of the API); wrong
  tokens are rate limited per client address and overall (on ``pgw sdk serve`` by the port's own lockout, shared
  with the API, and with the same current / previous token check; a session ends when the token it was opened
  with stops being accepted). Answers and uploads count against the port's limits on request rate and requests
  in progress, per session and overall. The answer sets a session cookie (``HttpOnly``,
  ``SameSite=Strict``, limited to the mount path, ``Secure`` when the page was loaded over TLS); the page never
  stores the token (:mod:`pgw.chat.auth`). Which forwarded headers are believed (scheme, host, caller's address)
  is decided in one place, :class:`pgw.sdk.serve_guard.FrontDoor`, from what the operator said stands in front;
  by default none is.
* **CSRF.** Every state-changing call needs the session's CSRF token in ``X-PGW-CSRF`` (a page of another origin
  cannot read it) on top of the Origin rules below.
* **DNS rebinding** gains nothing here: a page that reaches this server under another name has that name's cookies,
  not the session.

Both deployments:

* ``api/`` requests that carry ``Origin`` must come from the page's own origin (``pgw chat``: the loopback origin;
  an endpoint: the ``Origin`` host must be the ``Host`` the request names); state-changing ones (``POST``,
  ``DELETE``) must carry it; ``Sec-Fetch-Site``, when sent, must be ``same-origin`` or ``none``; bodies must be
  ``application/json`` (an upload: ``application/octet-stream``). There is no CORS: preflights are refused.
* **Strict CSP** on every response (no inline script or style, nothing from another origin), framing denied,
  ``no-referrer``, ``nosniff``; API replies ``no-store``.
* **No content in logs.** The request log of :mod:`http.server` is off; errors are logged by type only.
* Nothing is sent anywhere by this module: prompts go to the client library only, which masks them before they
  leave the process. Uploaded documents are read on this machine (:mod:`pgw.chat.documents`).

**A public preview** (``pgw sdk serve --chat-preview``, :mod:`pgw.chat.preview`; off by default): an endpoint whose
link, access token included, is given to anyone. Every browser session then has conversations and documents of its
own, in memory only (:meth:`ChatHandler._space`); requests are limited per client address; the page is told
``preview: true`` and words its privacy statements for a client that runs on the operator's server.

API (JSON, relative to the mount; ``api/chat`` answers with Server-Sent Events, ``data:`` lines of ``{"type": ...}``):
``GET api/session``, ``POST api/login {token, secure?}``, ``POST api/logout``,
``GET api/info``, ``GET api/status?model=``, ``POST api/warmup {model}``, ``GET api/conversations[?q=]``,
``GET|DELETE api/conversations/<id>``, ``POST api/conversations/<id> {title?, instructions?}``,
``DELETE api/conversations`` (every conversation and every document),
``POST api/documents?model=`` (the file as the body, its name percent-encoded in ``X-PGW-Filename``),
``GET|DELETE api/documents/<id>``,
``POST api/chat {conversation_id?, model, message | regenerate: true, edit?, attachments?, instructions?,
temperature?, max_tokens?, seed?, alternatives?}`` (events ``start``, ``delta {text, index?}``, ``done {message}``,
``error {error, message}``; ``edit``: replace the last user message and answer it again; ``attachments``: document
ids, see :func:`pgw.chat.documents.build_context`; ``alternatives`` = 2-4: that many alternative answers decoded
together, ``n`` in the client library, each delta naming its ``index`` and the stored answer keeping every
variant), ``POST api/chat/<gen>/stop``,
``POST api/conversations/<id>/select {message_id, index}`` (the variant the conversation continues from),
``POST api/linecheck`` (the line check, ``pgw sdk netcheck``: probe traffic to the provider, only when the user asks).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import queue
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pgw.chat import documents as docs
from pgw.chat.auth import COOKIE, RateLimiter, Session, Sessions, token_matches
from pgw.chat.backend import Backend, device_profile, recommended_model
from pgw.chat.extract import TEXT_EXTENSIONS, ExtractError
from pgw.chat.preview import PreviewGates, PreviewLimits, Spaces, document_bytes
from pgw.chat.status import error_view
from pgw.chat.store import ConversationStore, valid_id
from pgw.sdk.serve_guard import Arrival, FrontDoor

__all__ = ["CSP", "DEFAULT_DOC_TOKENS", "DEFAULT_STATIC_DIR", "SECURITY_HEADERS", "ChatApp", "ChatHandler",
           "ChatServer", "platform_address"]

log = logging.getLogger("pgw.chat")

DEFAULT_STATIC_DIR = Path(__file__).resolve().parent / "static"

CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; "
       "connect-src 'self'; manifest-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")

SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": CSP,
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
}

_MEDIA = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
          ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8", ".json": "application/json",
          ".ico": "image/x-icon"}

MAX_BODY = 1 << 20
MAX_MESSAGE_CHARS = 32_000
MAX_INSTRUCTIONS_CHARS = 8_000
MAX_TOKENS_LIMIT = 8192
#: tokens of attached documents one message may bring by default (``pgw sdk serve --chat-document-tokens``): every
#: prompt token costs masked compute, so the default is well below the model's context. When the client library
#: streams prompt masks (``PGW_PROMPT_STREAM=1``: the mask stock no longer bounds a prompt) and no budget was
#: configured, the model's context sets the budget instead (:meth:`ChatApp.doc_limits`)
DEFAULT_DOC_TOKENS = 4000
#: a prompt pass of fewer rows than this is over before a progress line could be read
PROGRESS_MIN_ROWS = 256
#: a document of more tokens than this takes minutes to read: the upload says so
LONG_DOC_TOKENS = 4000
#: prompt tokens kept free of documents when the mask stock sets the budget: the chat template's own tokens and a
#: short question
PROMPT_RESERVE_TOKENS = 96
#: a document budget under this reads nothing useful (one passage and the lines that name the document)
MIN_DOC_TOKENS = 260
#: the most alternative answers one request of the app may ask for (the client library allows up to 8)
MAX_ALTERNATIVES = 4
#: uploads being read at once (each is a child process with its own CPU and memory limit)
MAX_CONCURRENT_UPLOADS = 2
_GEN_RE = re.compile(r"g_[0-9a-f]{16}")
#: what an endpoint accepts as ``Host``: a name or an address with an optional port
_HOST_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9.-]{0,253}[a-z0-9])?|\[[0-9a-f:.]{2,45}\])(?::\d{1,5})?")
_NOT_BUILT = (b"<!doctype html><meta charset=utf-8><title>PGW Chat</title><p>PGW Chat is not built in this "
              b"installation (pgw/chat/static is missing). Build it with scripts/build-chat.sh.")


def platform_address(raw: str) -> str:
    """The PGW platform's address as the chat's page may link it: ``http(s)://host[:port][/path]`` without a
    trailing slash (so that ``address + "/keys"`` is a page of it).

    Raises:
        ValueError: not an http(s) address, or one with a user name, a query or a fragment.
    """
    from urllib.parse import urlsplit

    text = (raw or "").strip()
    u = urlsplit(text)
    path = u.path.rstrip("/")
    if (u.scheme not in ("https", "http") or not u.hostname or u.username or u.password or u.query or u.fragment
            or len(text) > 300 or not re.fullmatch(r"[A-Za-z0-9.\-\[\]:]+", u.netloc)
            or not re.fullmatch(r"(/[A-Za-z0-9._~-]+)*", path)):
        raise ValueError("the platform address must look like https://host/platform (no user, query or fragment)")
    return f"{u.scheme}://{u.netloc.lower()}{path}"


class _Generation:
    def __init__(self, gid: str, conversation_id: str, owner: str | None = None):
        self.id = gid
        self.conversation_id = conversation_id
        #: the session this answer belongs to (a public preview; ``None``: the app has one shared store)
        self.owner = owner
        self.stop = threading.Event()


class ChatApp:
    """PGW Chat without a socket: what :class:`ChatHandler` serves. ``pgw chat`` wraps it in :class:`ChatServer`;
    ``pgw sdk serve`` mounts it under ``/chat`` on its own port.

    Args:
        backend: The SDK (:class:`pgw.chat.backend.SDKBackend`) or a test double.
        store: Where conversations live (:class:`DiskStore` or :class:`MemoryStore`).
        documents: Where attached documents live (default: memory only).
        token: The secret of this app. ``auth="bearer"``: the per-launch API token (default: 256 fresh random
            bits). ``auth="cookie"``: the endpoint's access token, which the sign-in page asks for (required).
        auth: ``"bearer"`` (``pgw chat``) or ``"cookie"`` (an endpoint: sign-in, session cookie, CSRF token).
        mount: Path prefix the app is served under (``""`` or e.g. ``"/chat"``).
        deployment: ``"local"`` (the user's own computer) or ``"endpoint"`` (a server of the customer); the page
            words its privacy statements accordingly.
        static_dir: The built web app.
        default_model: The model the UI selects first (default: the one recommended for this machine).
        heartbeat_s: Interval of SSE keep-alive comments (they also detect a closed browser tab).
        history_dir: Shown on the privacy screen (where conversations are kept).
        demo: The backend gives canned answers (the page shows a banner).
        doc_tokens: Tokens of attached documents one message may bring (see
            :func:`pgw.chat.documents.document_budget`). ``None`` (default): :data:`DEFAULT_DOC_TOKENS`, or what
            the model's context allows when the client library streams prompt masks.
        front_door: What stands in front of the app (:class:`pgw.sdk.serve_guard.FrontDoor`; ``pgw sdk serve``
            hands over its own, so the API's limits and the chat read a request the same way). It says which
            forwarded headers are believed: the scheme decides the cookie's ``Secure`` flag and what ``Origin``
            must use, the host is what ``Origin`` must name, and the address is what sign-in attempts are counted
            against. Default: nothing in front, no forwarded header is believed (any client could send them).
        platform_url: The address of the PGW platform this endpoint was launched from (``https://host/platform``).
            The page then carries the platform's navigation as plain links to that address, so that the chat
            reads as one of the platform's sections; nothing is loaded from there (the policy still allows only
            this server).
        trusted_proxy: Short for ``front_door=FrontDoor("proxy")``: one reverse proxy of the operator's own that
            ends TLS and sets ``X-Forwarded-Proto``, ``X-Forwarded-Host`` and ``X-Forwarded-For`` itself.
        preview: The limits of a public preview (:class:`pgw.chat.preview.PreviewLimits`), which turns preview
            mode on (``auth="cookie"`` only): every browser session has its own conversations and documents, in
            memory only (``store`` and ``documents`` are then not used), requests are limited per client address,
            and the page says that the client runs on the operator's server. ``None`` (default): off.
    """

    def __init__(self, backend: Backend, store: ConversationStore, *, documents: docs.DocumentStore | None = None,
                 token: str | None = None, auth: str = "bearer", mount: str = "", deployment: str = "local",
                 static_dir: Path | None = None, default_model: str | None = None, heartbeat_s: float = 1.0,
                 max_tokens: int = 1024, history_dir: Path | None = None, demo: bool = False,
                 doc_tokens: int | None = None, trusted_proxy: bool = False,
                 front_door: FrontDoor | None = None, platform_url: str | None = None,
                 preview: PreviewLimits | None = None):
        if auth not in ("bearer", "cookie"):
            raise ValueError("auth must be 'bearer' or 'cookie'")
        if preview is not None and auth != "cookie":
            raise ValueError("preview mode is for an endpoint's chat (auth='cookie'): its sessions are what "
                             "keeps visitors apart")
        if auth == "cookie" and not token:
            raise ValueError("an endpoint's chat needs the access token its sign-in asks for")
        if mount and (not mount.startswith("/") or mount.endswith("/") or not re.fullmatch(r"(/[a-z0-9_-]+)+", mount)):
            raise ValueError("mount must look like /chat")
        self.backend = backend
        self.store = store
        self.documents = documents if documents is not None else docs.MemoryDocuments()
        self.token = token or secrets.token_urlsafe(32)
        if len(self.token) < 32:
            raise ValueError("the token must have at least 32 characters")
        self.auth = auth
        self.mount = mount
        self.deployment = deployment
        #: the PGW platform's address (``None``: not known): the page shows the platform's navigation as links to it
        self.platform_url = platform_address(platform_url) if platform_url else None
        self.static_dir = Path(static_dir or DEFAULT_STATIC_DIR)
        self.device = device_profile()
        self.default_model = default_model or recommended_model(self.device)
        #: no --model: the status's default follows the recommendation (a served shipped variant included)
        self.auto_default = default_model is None
        self.heartbeat_s = heartbeat_s
        self.max_tokens = max_tokens if preview is None else min(max_tokens, preview.max_tokens)
        self.history_dir = history_dir if preview is None else None
        self.demo = demo
        #: the configured document budget; ``None``: the default (see :meth:`doc_limits`)
        self.doc_tokens: int | None = None if doc_tokens is None else max(0, int(doc_tokens))
        #: what stands in front: which forwarded headers of a request are believed (none by default)
        self.front_door = front_door if front_door is not None else FrontDoor("proxy" if trusted_proxy else "direct")
        #: the limits of a public preview; ``None``: preview mode is off
        self.preview = preview
        self.sessions = Sessions() if preview is None else Sessions(
            idle_s=preview.session_idle_min * 60.0, max_age_s=preview.session_max_age_min * 60.0,
            max_sessions=preview.max_sessions)
        #: a preview's per-session conversations and documents, and its limits per client address
        self.spaces = Spaces(self.sessions, preview) if preview is not None else None
        self.preview_gates = PreviewGates(preview) if preview is not None else None
        self.limiter = RateLimiter()
        #: ``Host`` values accepted (``None``: any well-formed one; an endpoint does not know its public name)
        self.allowed_hosts: set[str] | None = None
        self._gens: dict[str, _Generation] = {}
        self._gmu = threading.Lock()
        self._linecheck = threading.Lock()
        self._uploads = threading.BoundedSemaphore(MAX_CONCURRENT_UPLOADS)

    @property
    def trusted_proxy(self) -> bool:
        """Whether a front door's forwarded headers are believed at all."""
        return self.front_door.hops > 0

    @trusted_proxy.setter
    def trusted_proxy(self, on: bool) -> None:
        self.front_door = FrontDoor("proxy" if on else "direct")

    def check_token(self, given: object) -> bool:
        """Whether ``given`` is this app's secret (constant time). The one place the sign-in's token is checked:
        a host that rotates tokens (``pgw sdk serve``) replaces this method with its own check."""
        return token_matches(given, self.token)

    # ---- what a host with limits of its own replaces (pgw sdk serve: pgw.sdk.serve_guard) --------------
    def sign_in(self, given: object, who: str) -> tuple[int, float, str]:
        """A sign-in attempt by the caller at ``who``: ``(0, 0, name of the token)`` when it is accepted, else
        ``(401 or 429, seconds to wait, "")``. Here: :attr:`limiter` and :meth:`check_token`."""
        wait = self.limiter.blocked(who)
        if wait > 0:
            return 429, wait, ""
        if not self.check_token(given):
            self.limiter.fail(who)
            return 401, 0.0, ""
        return 0, 0.0, "-"

    def session_valid(self, sess: Session) -> bool:
        """Whether the token ``sess`` was opened with is still accepted (here: always, there is one token)."""
        return True

    def work_enter(self, tid: str) -> tuple[int, float, str]:
        """Before an answer is generated or a file is read for the session named ``tid``: ``(0, 0, "")`` to go
        ahead (then :meth:`work_leave` is called when it is over), else ``(429 or 503, seconds to wait, why)``.
        Here: no limit beyond one answer per conversation and :data:`MAX_CONCURRENT_UPLOADS`."""
        return 0, 0.0, ""

    def work_leave(self, tid: str) -> None:
        return None

    # ---- generation registry ------------------------------------------------------------------------
    # ``owner``: the session a request belongs to in a public preview, where answers are a session's own; ``None``
    # (always, outside a preview): every answer of the app
    def stop_all(self, owner: str | None = None) -> None:
        with self._gmu:
            for g in self._gens.values():
                if owner is None or g.owner == owner:
                    g.stop.set()

    def _begin(self, cid: str, owner: str | None = None) -> _Generation | None:
        with self._gmu:
            if any(g.conversation_id == cid for g in self._gens.values()):
                return None
            g = _Generation("g_" + secrets.token_hex(8), cid, owner)
            self._gens[g.id] = g
            return g

    def _end(self, g: _Generation) -> None:
        with self._gmu:
            self._gens.pop(g.id, None)

    def _stop(self, gid: str, owner: str | None = None) -> bool:
        with self._gmu:
            g = self._gens.get(gid)
        if g is None or (owner is not None and g.owner != owner):
            return False
        g.stop.set()
        return True

    def _stop_conversation(self, cid: str) -> None:
        with self._gmu:
            for g in self._gens.values():
                if g.conversation_id == cid:
                    g.stop.set()

    def active(self, owner: str | None = None) -> list[str]:
        with self._gmu:
            return [g.conversation_id for g in self._gens.values() if owner is None or g.owner == owner]

    # ---- documents ----------------------------------------------------------------------------------
    def token_counter(self, model: str) -> tuple[Any, bool]:
        """``(count(text) -> tokens, exact)``: the model's tokenizer when the backend has it loaded, else the
        estimate of :func:`pgw.chat.documents.estimate_tokens`."""
        fn = getattr(self.backend, "token_counter", None)
        counter = None
        if callable(fn):
            with contextlib.suppress(Exception):
                counter = fn(model)
        return (counter, True) if counter is not None else (docs.estimate_tokens, False)

    def context_tokens(self, model: str) -> int | None:
        fn = getattr(self.backend, "context_tokens", None)
        if callable(fn):
            with contextlib.suppress(Exception):
                v = fn(model)
                return int(v) if v else None
        return None

    def mask_room(self, model: str, max_tokens: int | None = None) -> dict[str, Any] | None:
        """How long a prompt the client library can protect with the encryption masks it has and makes
        (:func:`pgw.chat.status.mask_room`); ``None`` when the backend does not say (the budget is then the
        context's alone)."""
        fn = getattr(self.backend, "mask_room", None)
        if callable(fn):
            with contextlib.suppress(Exception):
                room = fn(model, int(max_tokens or self.max_tokens))
                return room if isinstance(room, dict) else None
        return None

    def doc_limits(self, model: str, *, used: int = 0, max_tokens: int | None = None) -> dict[str, Any]:
        """The document budget of one message and what sets it.

        ``configured``: the setting, capped by the model's context (:func:`pgw.chat.documents.document_budget`).
        ``most``: that, capped by what the mask stock can ever hold. ``now``: that, capped by the encryption masks
        that are ready or will be within the library's wait (``used``: prompt tokens of this message that are not
        documents). ``by``: ``"masks"`` while the stock is what limits ``now``, ``"store"`` when its capacity
        limits ``most``, else ``"context"``. ``ready_in_s``: until ``now`` reaches ``most``.

        ``stream``: the client library streams prompt masks, so a message takes its masks as they are made and
        the stock's size is no limit; without a configured budget the model's context then sets it (half of
        what the answer leaves, as always), instead of :data:`DEFAULT_DOC_TOKENS`."""
        room = self.mask_room(model, max_tokens)
        ctx = self.context_tokens(model)
        stream = bool(room and room.get("stream"))
        if self.doc_tokens is not None:
            configured = self.doc_tokens
        else:
            configured = int(ctx) if stream and ctx else DEFAULT_DOC_TOKENS
        base = docs.document_budget(ctx, max_tokens or self.max_tokens, configured)
        out: dict[str, Any] = {"configured": base, "most": base, "now": base, "by": "context", "ready_in_s": None,
                               "masks_ready": None, "masks_capacity": None, "stream": stream}
        if room is None:
            return out
        spare = PROMPT_RESERVE_TOKENS + max(0, int(used))
        most = max(0, min(base, int(room["prompt_tokens_max"]) - spare))
        now = max(0, min(most, int(room["prompt_tokens_now"]) - spare))
        out.update(most=most, now=now, masks_ready=room.get("stock_slots"),
                   masks_capacity=room.get("capacity_slots"))
        if now < most:
            out.update(by="masks", ready_in_s=room.get("ready_in_s"))
        elif most < base:
            out["by"] = "store"
        return out

    def doc_budget(self, model: str, *, used: int = 0, max_tokens: int | None = None) -> int:
        """Tokens of documents one message may bring right now (:meth:`doc_limits`)."""
        return int(self.doc_limits(model, used=used, max_tokens=max_tokens)["now"])

    def mask_wait(self, model: str) -> dict[str, int] | None:
        """``{"have", "need"}`` while a request of ``model`` waits for encryption masks, else ``None``."""
        room = self.mask_room(model)
        w = room.get("waiting") if room else None
        if not isinstance(w, dict) or int(w.get("needed") or 0) <= 0:
            return None
        need = int(w["needed"])
        return {"have": max(0, min(need, int(w.get("available") or 0))), "need": need}


def _prompt_progress(stream: Any) -> tuple[int, int] | None:
    """``(rows done, rows in all)`` of a stream's prompt pass while it runs and is long enough to show
    (:data:`PROGRESS_MIN_ROWS`), from the backend stream's ``progress()``; else ``None``."""
    fn = getattr(stream, "progress", None)
    if not callable(fn):
        return None
    try:
        p = fn()
    except Exception:  # a display must not fail an answer
        return None
    if not isinstance(p, dict) or p.get("phase") != "prompt":
        return None
    total, done = p.get("prompt_rows"), p.get("prompt_rows_done")
    if not isinstance(total, int) or not isinstance(done, int) or total < PROGRESS_MIN_ROWS:
        return None
    return max(0, min(done, total)), total


def _tokens_words(n: int) -> str:
    """``"about 1,200 tokens (roughly 900 words)"``."""
    return f"about {int(n):,} tokens (roughly {max(1, round(int(n) * 0.75 / 50) * 50):,} words)"


def document_note(tokens: int, lim: dict[str, Any]) -> str | None:
    """One or two plain sentences for a document that does not fit a message as a whole because of the stock of
    encryption masks (``lim``: :meth:`ChatApp.doc_limits`); ``None`` when it fits or the limit is the usual one."""
    from pgw.chat.status import wait_words

    now, most = int(lim["now"]), int(lim["most"])
    if tokens <= now and lim.get("stream") and tokens > LONG_DOC_TOKENS:
        # it fits, and it is long: the wait before the answer is minutes, not seconds
        return (f"This is a long document ({_tokens_words(tokens)}). Every token is encrypted with a one-time mask "
                "and every result is checked, so reading it takes several minutes before the answer starts; the "
                "progress is shown while it is read.")
    if tokens <= now or lim["by"] == "context":
        return None
    if lim["by"] == "masks":
        ready = (f" {int(lim['masks_ready']):,} of {int(lim['masks_capacity']):,} are ready."
                 if lim.get("masks_ready") is not None and lim.get("masks_capacity") else "")
        later = (f" In {wait_words(lim.get('ready_in_s'))} it can take {_tokens_words(most)}."
                 if most > now else "")
        if now < MIN_DOC_TOKENS:
            return ("This server cannot read a document right now: the one-time encryption masks that protect "
                    f"every word sent to the model are still being prepared.{ready}{later} The document is saved; "
                    "send your message then.")
        return (f"Right now a message can bring {_tokens_words(now)} of documents, because the one-time encryption "
                f"masks that protect every word sent to the model are still being prepared.{ready}{later} Until "
                "then the passages closest to your question are used.")
    return (f"A message on this server can bring {_tokens_words(most)} of documents: every token needs a one-time "
            f"encryption mask, and the server keeps {int(lim['masks_capacity'] or 0):,} of them ready at most. The "
            "passages closest to your question are used.")


class ChatServer(ChatApp):
    """The ``pgw chat`` HTTP server: a :class:`ChatApp` on a loopback port of its own.

    Args:
        port: TCP port on 127.0.0.1 (0 = a free one).
        host: Must be ``127.0.0.1`` (any other value raises ``ValueError``).
        token: The API token (default: 256 fresh random bits).

    The other arguments are :class:`ChatApp`'s.
    """

    def __init__(self, backend: Backend, store: ConversationStore, *, port: int = 0, host: str = "127.0.0.1",
                 token: str | None = None, static_dir: Path | None = None, default_model: str | None = None,
                 heartbeat_s: float = 1.0, max_tokens: int = 1024, history_dir: Path | None = None,
                 demo: bool = False, documents: docs.DocumentStore | None = None,
                 doc_tokens: int | None = None):
        if host != "127.0.0.1":
            raise ValueError("pgw chat binds to 127.0.0.1 only")
        super().__init__(backend, store, documents=documents, token=token, static_dir=static_dir,
                         default_model=default_model, heartbeat_s=heartbeat_s, max_tokens=max_tokens,
                         history_dir=history_dir, demo=demo, doc_tokens=doc_tokens)
        handler = type("Handler", (ChatHandler,), {"app": self})
        self.httpd = _Server((host, port), handler)
        self.port = int(self.httpd.server_address[1])
        self.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def open_url(self) -> str:
        """The URL that hands the browser its token (in the fragment, never sent to the server)."""
        return f"{self.url}#token={self.token}"

    def start(self) -> ChatServer:
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.2},
                                        name="pgw-chat-http", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever(poll_interval=0.2)

    def shutdown(self) -> None:
        self.stop_all()
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def handle_error(self, request: Any, client_address: Any) -> None:  # no tracebacks (could quote anything)
        import sys

        exc = sys.exc_info()[1]
        log.warning("pgw chat: request failed (%s)", type(exc).__name__ if exc else "unknown")


class _ClientGoneError(Exception):
    pass


class _FailedError(Exception):
    def __init__(self, exc: BaseException):
        super().__init__(type(exc).__name__)
        self.exc = exc


def _public_message(msg: dict[str, Any] | None) -> dict[str, Any] | None:
    """A stored message as the browser gets it: without ``context`` (the document text that was put in front of a
    user message; its ``attachments`` say what was used)."""
    if msg is None or "context" not in msg:
        return msg
    return {k: v for k, v in msg.items() if k != "context"}


class ChatHandler(BaseHTTPRequestHandler):
    """Request handling of a :class:`ChatApp`. ``app`` is a class attribute (``pgw chat``) or a property of a
    subclass (``pgw sdk serve``, whose handler calls :meth:`_dispatch` for paths under the mount)."""

    app: ChatApp
    protocol_version = "HTTP/1.1"
    server_version = "pgw-chat"
    sys_version = ""
    timeout = 120

    def log_message(self, format: str, *args: Any) -> None:
        return

    # ---- plumbing ------------------------------------------------------------------------------------
    def _headers(self, status: int, ctype: str, length: int | None, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _json(self, status: int, data: Any, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        extra = {"Cache-Control": "no-store", **(headers or {})}
        if self.close_connection:
            extra["Connection"] = "close"
        self._headers(status, "application/json; charset=utf-8", len(body), extra)
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        self.close_connection = True  # an unread request body must not be parsed as the next request
        self._json(status, {"error": {"code": code, "message": message}}, headers)

    def _host(self) -> str:
        return (self.headers.get("Host") or "").strip().lower()

    def _host_ok(self) -> bool:
        host, allowed = self._host(), self.app.allowed_hosts
        if allowed is not None:
            return host in allowed
        return _HOST_RE.fullmatch(host) is not None

    def _bad_host(self) -> None:
        self.close_connection = True
        self._error(421 if self.headers.get("Host") else 400, "bad_host",
                    "this server answers only to 127.0.0.1 and localhost" if self.app.auth == "bearer"
                    else "malformed Host header")

    def _arrival(self) -> Arrival:
        """How this request arrived (the caller's address, the scheme, the host), as the app's front door reads
        it: the only place of the chat that looks at a forwarded header."""
        return self.app.front_door.arrival(self.headers, str(self.client_address[0]) if self.client_address else "?")

    def _proto(self) -> str:
        """The scheme the browser used, when the server knows it (stated by the operator, or reported by the front
        door the request came through); else ``""``."""
        return self._arrival().scheme

    def _public_host(self) -> str:
        """The host the browser used: ``Host``, or what a proxy in front that rewrites it reports."""
        return self._arrival().host or self._host()

    def _client(self) -> str:
        """Whom sign-in attempts are counted against: the connection's address, or the one the front door reports."""
        return self._arrival().client

    def _origin_ok(self, origin: str) -> bool:
        o = origin.strip().lower()
        if self.app.auth == "bearer":
            return o in {f"http://{h}" for h in (self.app.allowed_hosts or ())}
        parts = urlsplit(o)
        # an endpoint does not know its public name: the page's origin must be the host this request names
        if parts.scheme not in ("http", "https") or not parts.netloc or parts.netloc != self._public_host():
            return False
        # behind a trusted proxy the scheme is known too: an http page must not act on an https deployment
        proto = self._proto()
        return not proto or parts.scheme == proto

    def _session(self) -> Session | None:
        """The live session this request's cookie names; one whose token is no longer accepted has ended."""
        for part in (self.headers.get("Cookie") or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == COOKIE:
                sess = self.app.sessions.get(value.strip())
                if sess is not None and not self.app.session_valid(sess):
                    self.app.sessions.drop(sess.id)
                    return None
                return sess
        return None

    def _api_guard(self, unsafe: bool, parts: list[str]) -> bool:
        """Origin, fetch-site and token / session checks of an ``api/`` call; answers the request when one fails."""
        app = self.app
        origin = self.headers.get("Origin")
        if origin is not None and not self._origin_ok(origin):
            self._error(403, "forbidden_origin", "cross-origin requests are refused")
            return False
        if unsafe and origin is None:
            self._error(403, "forbidden_origin", "state-changing requests must carry Origin")
            return False
        site = self.headers.get("Sec-Fetch-Site")
        if site is not None and site.strip().lower() not in ("same-origin", "none"):
            self._error(403, "forbidden_origin", "cross-site requests are refused")
            return False
        if parts in (["session"], ["login"]) and (app.auth == "cookie" or parts == ["session"]):
            return True  # how a browser finds out whether it is signed in, and signs in
        if app.auth == "bearer":
            auth = self.headers.get("Authorization") or ""
            given = auth[7:].strip() if auth[:7].lower() == "bearer " else ""
            if not token_matches(given, app.token):
                self._error(401, "unauthenticated", "missing or wrong token: open the link pgw chat printed")
                return False
            return True
        sess = self._session()
        if sess is None:
            self._error(401, "unauthenticated", "sign in with the access token of this endpoint")
            return False
        if unsafe and not token_matches(self.headers.get("X-PGW-CSRF"), sess.csrf):
            self._error(403, "bad_csrf", "the page's session token did not match: reload the page")
            return False
        self._sess = sess
        self._g_token = sess.token  # for the host's access log: which access token this session came from
        self._work_key = "chat-" + hashlib.sha256(sess.id.encode()).hexdigest()[:12]
        return True

    def _space(self) -> Any:
        """Where this request's conversations and documents live (``.store``, ``.documents``): the app's shared
        stores, or in a public preview the space of this request's own session and nothing else. Every route
        reads and writes through here, so in a preview another session's ids are unknown ids."""
        app = self.app
        if app.spaces is None:
            return app
        sess = getattr(self, "_sess", None)
        if sess is None:  # no route reaches its data without a session; never fall back to shared stores
            raise PermissionError("no session")
        return app.spaces.of(sess)

    def _owner(self) -> str | None:
        """The session whose answers this request may see and stop (a public preview), else ``None``: all."""
        sess = getattr(self, "_sess", None)
        return sess.id if self.app.spaces is not None and sess is not None else None

    def _discard_body(self, limit: int = 65536) -> None:
        """After a refusal: take a small body off the connection (closing with unread data resets the connection
        and the caller may never see the answer), within two seconds; a large one is left and the connection
        closes."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return
        if not 0 < n <= limit or self.headers.get("Transfer-Encoding"):
            return
        arm = getattr(getattr(self, "_g_deadline", None), "arm", None)
        with contextlib.suppress(OSError):
            if arm is not None:
                arm(2.0)
            else:
                self.connection.settimeout(2.0)
            self.rfile.read(n)

    def _upload_limit(self) -> int:
        """Bytes one uploaded file may have (a public preview takes smaller ones)."""
        p = self.app.preview
        return docs.MAX_UPLOAD_BYTES if p is None else min(docs.MAX_UPLOAD_BYTES, p.upload_bytes)

    def _read_body(self, limit: int = MAX_BODY, file: bool = False) -> bool:
        """Read the whole request body now (an unread body would be parsed as the next request on this
        connection); refuses one above ``limit``."""
        self._raw = b""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > limit:
            self._error(413, "payload_too_large", "request body too large" if not file else
                        f"a file may have at most {max(1, limit >> 20)} MB")
            return False
        if self.headers.get("Transfer-Encoding"):
            self._error(411, "length_required", "send a Content-Length")
            return False
        self._raw = self.rfile.read(n) if n else b""
        return True

    def _ctype(self) -> str:
        return (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()

    def _body(self) -> dict[str, Any] | None:
        if self._ctype() != "application/json":
            self._error(415, "unsupported_media_type", "send JSON (Content-Type: application/json)")
            return None
        try:
            data = json.loads(self._raw.decode("utf-8")) if self._raw else {}
        except (UnicodeDecodeError, ValueError, RecursionError):  # the last: nested deeper than the parser goes
            self._error(400, "bad_request", "malformed JSON")
            return None
        if not isinstance(data, dict):
            self._error(400, "bad_request", "expected a JSON object")
            return None
        return data

    # ---- dispatch ------------------------------------------------------------------------------------
    def _dispatch(self) -> None:
        app = self.app
        if not self._host_ok():
            self._bad_host()
            return
        url = urlsplit(self.path)
        path = url.path
        if app.mount:
            if path == app.mount:  # /chat -> /chat/ (the page's relative links need the slash)
                self.close_connection = True
                self._headers(308, "text/plain; charset=utf-8", 0, {
                    "Location": app.mount + "/" + (f"?{url.query}" if url.query else ""), "Connection": "close"})
                return
            if not path.startswith(app.mount + "/"):
                self._error(404, "not_found", "not found")
                return
            path = path[len(app.mount):]
        upload = path == "/api/documents" and self.command == "POST"
        if path.startswith("/api/") or path == "/api":
            parts = [p for p in path.split("/")[2:] if p]
            # who is asking comes first: a body (an upload may have 20 MB) is read only for a caller who is
            # signed in, and an answer or an upload only within the host's limits on work
            self._work_key = ""
            self._sess = None
            if not self._api_guard(self.command in ("POST", "DELETE", "PUT", "PATCH"), parts):
                self.close_connection = True
                self._discard_body()
                return
            work = self._work_key if self.command == "POST" and parts in (["chat"], ["documents"]) else ""
            # a public preview: this caller's address has its own requests per minute and answers in progress
            gates = app.preview_gates if work else None
            fair = (parts[0], self._client()) if gates is not None else ("", "")
            if gates is not None:
                status, wait, code, why = gates.enter(*fair)
                if status:
                    self._error(status, code, why, {"Retry-After": str(int(wait) + 1)})
                    self._discard_body()
                    return
            if work:
                status, wait, why = app.work_enter(work)
                if status:
                    if gates is not None:
                        gates.leave(*fair)
                    self._error(status, "rate_limited" if status == 429 else "busy", why,
                                {"Retry-After": str(int(wait) + 1)})
                    self._discard_body()
                    return
            reading = False
            try:
                if upload:  # at most MAX_CONCURRENT_UPLOADS files are in memory or being read at once
                    reading = app._uploads.acquire(timeout=20)
                    if not reading:
                        self._error(429, "busy", "other files are being read: try again in a moment",
                                    {"Retry-After": "5"})
                        return
                if not self._read_body(self._upload_limit() if upload else MAX_BODY, file=upload):
                    return
                self._api(parts)
            except (_ClientGoneError, BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            finally:
                if reading:
                    app._uploads.release()
                if work:
                    app.work_leave(work)
                if gates is not None:
                    gates.leave(*fair)
            return
        if not self._read_body(MAX_BODY):
            return
        if self.command not in ("GET", "HEAD"):
            self._error(405, "method_not_allowed", "method not allowed")
            return
        self._static(path)

    def do_GET(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def do_DELETE(self) -> None:
        self._dispatch()

    def do_PUT(self) -> None:
        self._dispatch()

    def do_PATCH(self) -> None:
        self._dispatch()

    def do_OPTIONS(self) -> None:
        self._preflight()

    def _preflight(self) -> None:
        self.close_connection = True
        if not self._host_ok():
            self._bad_host()
            return
        self._error(403, "forbidden_origin", "cross-origin requests are refused")

    # ---- static files --------------------------------------------------------------------------------
    def _static(self, path: str) -> None:
        root = self.app.static_dir
        rel = path.lstrip("/")
        if rel.startswith("c/"):  # links of earlier versions (/c/<conversation>): the page now keeps it in ?c=
            cid = rel[2:]
            self.close_connection = True
            self._headers(302, "text/plain; charset=utf-8", 0, {
                "Location": f"{self.app.mount}/" + (f"?c={cid}" if valid_id(cid) else ""), "Connection": "close",
                "Cache-Control": "no-store"})
            return
        if rel == "":
            rel = "index.html"
        parts = Path(rel).parts
        target = (root / rel).resolve()
        try:
            inside = target.is_relative_to(root.resolve()) and not any(p.startswith(".") for p in parts)
        except OSError:
            inside = False
        if not inside or not target.is_file():
            if rel == "index.html":
                self._headers(503, "text/html; charset=utf-8", len(_NOT_BUILT), {"Cache-Control": "no-store"})
                if self.command != "HEAD":
                    self.wfile.write(_NOT_BUILT)
                return
            self._error(404, "not_found", "not found")
            return
        data = target.read_bytes()
        cache = "public, max-age=31536000, immutable" if rel.startswith("assets/") else "no-cache"
        self._headers(200, _MEDIA.get(target.suffix, "application/octet-stream"), len(data), {"Cache-Control": cache})
        if self.command != "HEAD":
            self.wfile.write(data)

    # ---- sign-in (an endpoint) -------------------------------------------------------------------------
    def _cookie(self, value: str, max_age: int | None, secure: bool) -> str:
        """``max_age`` ``None``: a cookie of the browser session (it goes when the browser is closed)."""
        return (f"{COOKIE}={value}; Path={self.app.mount or '/'}"
                + (f"; Max-Age={max_age}" if max_age is not None else "") + "; HttpOnly; SameSite=Strict"
                + ("; Secure" if secure else ""))

    def _over_tls(self, body: dict[str, Any] | None = None) -> bool:
        """Whether the browser reached this page over TLS, which decides the cookie's ``Secure`` flag.

        When the server knows the scheme (:meth:`_proto`: the operator said TLS ends in front, or the front door
        the request came through reported it), that is the answer. Otherwise the server cannot see it, so it
        takes the page's word: ``secure`` in the sign-in request is the protocol the browser itself loaded the
        page with. A client that lies about it weakens its own cookie and nobody else's; a forwarded header from
        anything but the front door is never looked at."""
        proto = self._proto()
        if proto:
            return proto == "https"
        return (body or {}).get("secure") is True

    def _session_view(self, sess: Session | None) -> dict[str, Any]:
        app = self.app
        if app.auth == "bearer":
            auth = self.headers.get("Authorization") or ""
            ok = token_matches(auth[7:].strip() if auth[:7].lower() == "bearer " else "", app.token)
            return {"app": "PGW Chat", "auth": "bearer", "deployment": app.deployment, "signed_in": ok}
        out: dict[str, Any] = {"app": "PGW Chat", "auth": "cookie", "deployment": app.deployment,
                               "signed_in": sess is not None}
        if app.platform_url:  # public, and needed before sign-in: the sign-in page carries the navigation too
            out["platform"] = app.platform_url
        if app.preview is not None:  # needed before sign-in too: the page's banner and wording follow it
            out["preview"] = True
        if sess is not None:
            out["csrf"] = sess.csrf
        return out

    def _login(self) -> None:
        app = self.app
        body = self._body()
        if body is None:
            return
        if app.preview_gates is not None:  # a public preview: one address cannot open sessions without end
            status, wait, code, why = app.preview_gates.enter("login", self._client())
            if status:
                self._error(status, code, why, {"Retry-After": str(int(wait) + 1)})
                return
            app.preview_gates.leave("login", self._client())
        status, wait, token_name = app.sign_in(body.get("token"), self._client())
        if status == 429:
            self._error(429, "too_many_attempts", "too many wrong tokens: wait and try again",
                        {"Retry-After": str(int(wait) + 1)})
            return
        if status:
            self._error(401, "wrong_token", "that is not the access token of this endpoint",
                        {"Retry-After": str(int(wait) + 1)} if wait > 0 else None)
            return
        sess = app.sessions.create(token_name)
        # a preview's cookie lasts as long as the browser session: its conversations are kept for that session only
        age = int(app.sessions.max_age_s) if app.preview is None else None
        self._json(200, self._session_view(sess), {"Set-Cookie": self._cookie(sess.id, age, self._over_tls(body))})

    def _logout(self) -> None:
        if self._body() is None:
            return
        sess = self._session()
        if sess is not None and self.app.spaces is not None:
            self.app.stop_all(sess.id)  # a preview: the session's answers end with it, like its conversations
        self.app.sessions.drop(sess.id if sess else None)
        self._json(200, {"signed_in": False}, {"Set-Cookie": self._cookie("", 0, self._over_tls())})

    # ---- API -----------------------------------------------------------------------------------------
    def _api(self, parts: list[str]) -> None:
        app, m = self.app, self.command
        if parts == ["session"] and m == "GET":
            self._json(200, self._session_view(self._session() if app.auth == "cookie" else None))
        elif parts == ["login"] and m == "POST" and app.auth == "cookie":
            self._login()
        elif parts == ["logout"] and m == "POST" and app.auth == "cookie":
            self._logout()
        elif parts == ["info"] and m == "GET":
            self._json(200, self._info())
        elif parts == ["status"] and m == "GET":
            q = parse_qs(urlsplit(self.path).query)
            model = (q.get("model") or [app.default_model])[0]
            if self._model_ok(model):
                self._json(200, self._status_view(app.backend.status(model)))
        elif parts == ["linecheck"] and m == "POST":
            # local line check (pgw.sdk.netcheck), only on the user's click: probe traffic to the provider only,
            # the result stays on this machine; one at a time (it saturates the link for a few seconds)
            if self._body() is None:
                return
            fn = getattr(app.backend, "line_check", None) if app.preview is None else None
            if fn is None:
                self._error(404, "not_found", "this backend has no line check")
            elif not app._linecheck.acquire(blocking=False):
                self._error(409, "busy", "a line check is already running")
            else:
                try:
                    self._json(200, fn())
                except Exception as exc:
                    self._error(502, "linecheck_failed", f"the line check failed ({type(exc).__name__})")
                finally:
                    app._linecheck.release()
        elif parts == ["warmup"] and m == "POST":
            body = self._body()
            if body is not None and self._model_ok(body.get("model")):
                app.backend.warmup(str(body["model"]))
                self._json(202, {"ok": True})
        elif parts == ["conversations"] and m == "GET":
            needle = (parse_qs(urlsplit(self.path).query).get("q") or [""])[0].strip()[:200]
            self._json(200, {"conversations": self._space().store.summaries(needle or None),
                             "active": app.active(self._owner())})
        elif parts == ["conversations"] and m == "DELETE":
            app.stop_all(self._owner())
            n = self._space().store.delete_all()
            self._json(200, {"deleted": n, "documents": self._space().documents.delete_all()})
        elif len(parts) == 2 and parts[0] == "conversations" and m in ("GET", "DELETE", "POST"):
            cid = parts[1]
            conv = self._space().store.get(cid) if valid_id(cid) else None
            if conv is None:
                self._error(404, "not_found", "no such conversation")
            elif m == "GET":
                conv["messages"] = [_public_message(x) for x in conv["messages"]]
                self._json(200, conv)
            elif m == "POST":
                self._update(cid)
            else:
                app._stop_conversation(cid)
                self._space().documents.delete_conversation(cid)
                self._json(200, {"deleted": self._space().store.delete(cid)})
        elif len(parts) == 3 and parts[0] == "conversations" and parts[2] == "select" and m == "POST":
            self._select(parts[1])
        elif parts == ["documents"] and m == "POST":
            self._upload()
        elif len(parts) == 2 and parts[0] == "documents" and m in ("GET", "DELETE"):
            doc = self._space().documents.get(parts[1])
            if doc is None:
                self._error(404, "not_found", "no such document")
            elif m == "GET":
                self._json(200, {"document": docs.public(doc)})
            else:
                self._json(200, {"deleted": self._space().documents.delete(parts[1])})
        elif parts == ["chat"] and m == "POST":
            self._chat()
        elif len(parts) == 3 and parts[0] == "chat" and parts[2] == "stop" and m == "POST":
            ok = bool(_GEN_RE.fullmatch(parts[1])) and app._stop(parts[1], self._owner())
            self._json(200 if ok else 404, {"stopped": ok})
        else:
            self._error(404, "not_found", "no such endpoint")

    def _model_ok(self, model: Any) -> bool:
        from pgw.sdk.options import SUPPORTED_MODELS

        if not isinstance(model, str) or model not in SUPPORTED_MODELS:
            self._error(400, "unsupported_model", "pick one of the supported models")
            return False
        if self.app.preview is not None and model != self.app.default_model:
            # a visitor must not be able to make the preview's server download and set up another model
            self._error(400, "unsupported_model", "this preview serves one model")
            return False
        return True

    def _status_view(self, st: dict[str, Any]) -> dict[str, Any]:
        """A model's status as the page gets it. In a public preview the free text of a failure (the library's
        own words, which may name hosts or paths of the server) is left out; the phase and the title remain."""
        if self.app.preview is None or st.get("phase") not in ("stalled", "failed"):
            return st
        err = st.get("error")
        return {**st, "detail": None,
                "error": {k: err[k] for k in ("kind", "title", "retryable") if k in err}
                if isinstance(err, dict) else None}

    def _info(self) -> dict[str, Any]:
        import importlib.util
        import shutil

        from pgw import __version__

        app = self.app
        free = None
        with contextlib.suppress(OSError):
            free = round(shutil.disk_usage(app.history_dir or Path.home()).free / 2**30, 1)
        models = app.backend.models()
        rec = recommended_model(app.device, free, served={m["id"] for m in models})  # variants: only when served
        default = rec if app.auto_default else app.default_model
        pdf = importlib.util.find_spec("pypdf") is not None
        info = {"app": "PGW Chat", "version": __version__, "deployment": app.deployment, "auth": app.auth,
                "demo": app.demo, "default_model": default, "models": models,
                "device": {**app.device, "free_disk_gb": free},
                "recommended_model": rec,
                "settings": app.backend.settings(),
                "history": {"persistent": app.store.persistent,
                            "location": str(app.history_dir) if app.history_dir and app.store.persistent else None},
                "limits": {"max_message_chars": MAX_MESSAGE_CHARS, "max_tokens": app.max_tokens,
                           "max_tokens_limit": MAX_TOKENS_LIMIT, "max_alternatives": MAX_ALTERNATIVES,
                           "max_instructions_chars": MAX_INSTRUCTIONS_CHARS,
                           "max_upload_bytes": docs.MAX_UPLOAD_BYTES, "max_attachments": docs.MAX_ATTACHMENTS,
                           "document_tokens": app.doc_budget(default), "context_tokens": app.context_tokens(default),
                           "document_limit": app.doc_limits(default)},
                "documents": {"extensions": sorted({*TEXT_EXTENSIONS, "docx", *(["pdf"] if pdf else [])}), "pdf": pdf},
                "features": {"line_check": callable(getattr(app.backend, "line_check", None)),
                             "alternatives": self._alternatives_ok(), "documents": True}}
        p = app.preview
        if p is None:
            return info
        # A public preview. The page words itself by ``preview``; and a visitor is told nothing about the server
        # that a visitor does not need: one model, no machine figures, no service address, no location on disk.
        one = app.default_model
        doc_tokens = min(app.doc_budget(one), p.prompt_tokens)
        info.update(
            preview=True, default_model=one, recommended_model=one,
            models=[m for m in models if m.get("id") == one] or [{"id": one, "label": one}],
            device={"cpus": None, "memory_gb": None, "free_disk_gb": None},
            settings={**info["settings"], "service_url": None},
            history={"persistent": False, "location": None, "scope": "session"})
        info["limits"].update(
            max_tokens=app.max_tokens, max_tokens_limit=p.max_tokens, max_upload_bytes=self._upload_limit(),
            document_tokens=doc_tokens, context_tokens=app.context_tokens(one),
            document_limit={**app.doc_limits(one), "now": doc_tokens},
            prompt_tokens=p.prompt_tokens, requests_per_min=p.rate_per_min, max_conversations=p.max_conversations)
        info["features"].update(line_check=False, alternatives=False)
        return info

    def _alternatives_ok(self) -> bool:
        """Alternatives need the backend's n-choice stream and a client without speculation; a public preview
        has none (each is a whole answer's compute)."""
        b = self.app.backend
        return (self.app.preview is None and callable(getattr(b, "stream_alternatives", None))
                and b.settings().get("speculation", "off") == "off")

    def _update(self, cid: str) -> None:
        """Rename a conversation and / or set its instructions (the system prompt)."""
        body = self._body()
        if body is None:
            return
        title, instructions = body.get("title"), body.get("instructions")
        if title is not None and (not isinstance(title, str) or not title.strip()):
            self._error(400, "bad_request", "title must be a non-empty string")
            return
        if instructions is not None and (not isinstance(instructions, str)
                                         or len(instructions) > MAX_INSTRUCTIONS_CHARS):
            self._error(400, "bad_request", f"instructions may have at most {MAX_INSTRUCTIONS_CHARS} characters")
            return
        if instructions is not None and cid in self.app.active():
            self._error(409, "busy", "this conversation is answering")
            return
        conv = self._space().store.update(cid, title=title, instructions=instructions)
        if conv is None:
            self._error(404, "not_found", "no such conversation")
            return
        self._json(200, {"id": cid, "title": conv.get("title") or "", "instructions": conv.get("instructions") or ""})

    def _upload(self) -> None:
        """Read an uploaded file into a document (its text is extracted here and now; the file is not kept)."""
        app = self.app
        if self._ctype() != "application/octet-stream":
            self._error(415, "unsupported_media_type", "send the file as application/octet-stream")
            return
        name = unquote(self.headers.get("X-PGW-Filename") or "", errors="replace")
        if not name.strip() or len(name) > 1024:
            self._error(400, "bad_request", "the file's name is required (X-PGW-Filename)")
            return
        model = (parse_qs(urlsplit(self.path).query).get("model") or [app.default_model])[0]
        if not self._model_ok(model):
            return
        try:  # _dispatch holds one of the MAX_CONCURRENT_UPLOADS places for this request
            counter, exact = app.token_counter(model)
            doc = docs.ingest(name, self._raw, counter, exact=exact)
            if app.spaces is not None and not app.spaces.room(self._sess, document_bytes(doc)):
                raise ExtractError("too_many", self._full_words())
            doc = self._space().documents.add(doc)
        except ExtractError as exc:
            status = {"too_large": 413, "unsupported_type": 415, "too_many": 507}.get(exc.code, 422)
            self._error(status, exc.code, exc.message)
            return
        lim = app.doc_limits(model)
        if app.preview is not None:  # a preview's prompt limit bounds what a message can bring of documents
            lim = {**lim, "now": min(int(lim["now"]), app.preview.prompt_tokens)}
        budget = int(lim["now"])
        # "fits" is a forecast for the chip: the lines that name a document in the prompt take a little too
        frame = counter(f'[Document: {doc["name"]}]\n[End of document]\n\n') + 4
        # what the stock of encryption masks allows right now, in plain words, when that is what cuts the document
        self._json(201, {"document": docs.public(doc), "budget": budget, "fits": doc["tokens"] + frame <= budget,
                         "limit": lim, "note": document_note(doc["tokens"] + frame, lim)})

    def _select(self, cid: str) -> None:
        body = self._body()
        if body is None:
            return
        mid, index = body.get("message_id"), body.get("index")
        if not valid_id(cid) or self._space().store.get(cid) is None:
            self._error(404, "not_found", "no such conversation")
            return
        if not isinstance(mid, str) or not isinstance(index, int) or isinstance(index, bool):
            self._error(400, "bad_request", "message_id and index are required")
            return
        if cid in self.app.active():
            self._error(409, "busy", "this conversation is answering")
            return
        msg = self._space().store.select_alternative(cid, mid, index)
        if msg is None:
            self._error(404, "not_found", "no such answer variant")
            return
        self._json(200, {"message": msg})

    def _params(self, body: dict[str, Any]) -> dict[str, Any] | None:
        p: dict[str, Any] = {"max_tokens": self.app.max_tokens}
        t = body.get("temperature")
        if t is not None:
            if not isinstance(t, int | float) or isinstance(t, bool) or not 0 <= t <= 2:
                self._error(400, "bad_request", "temperature must be between 0 and 2")
                return None
            p["temperature"] = float(t)
        mt = body.get("max_tokens")
        if mt is not None:
            if not isinstance(mt, int) or isinstance(mt, bool) or not 1 <= mt <= MAX_TOKENS_LIMIT:
                self._error(400, "bad_request", f"max_tokens must be between 1 and {MAX_TOKENS_LIMIT}")
                return None
            p["max_tokens"] = mt
        if self.app.preview is not None:  # a preview's answers have a fixed upper length
            p["max_tokens"] = min(int(p["max_tokens"]), self.app.preview.max_tokens)
        seed = body.get("seed")
        if seed is not None:
            if not isinstance(seed, int) or isinstance(seed, bool):
                self._error(400, "bad_request", "seed must be an integer")
                return None
            p["seed"] = seed
        return p

    def _attachments(self, body: dict[str, Any]) -> list[dict[str, Any]] | None:
        """The documents a message names (``None``: the request was answered with an error)."""
        ids = body.get("attachments")
        if ids is None:
            return []
        if (not isinstance(ids, list) or len(ids) > docs.MAX_ATTACHMENTS or len(set(map(str, ids))) != len(ids)
                or not all(docs.valid_doc_id(i) for i in ids)):
            self._error(400, "bad_request", f"attachments: at most {docs.MAX_ATTACHMENTS} document ids")
            return None
        found = [self._space().documents.get(i) for i in ids]
        if any(d is None for d in found):
            self._error(404, "not_found", "an attached document no longer exists: attach it again")
            return None
        return [d for d in found if d is not None]

    def _chat(self) -> None:
        app = self.app
        body = self._body()
        if body is None:
            return
        model = body.get("model")
        if not self._model_ok(model):
            return
        regenerate = body.get("regenerate") is True
        edit = body.get("edit") is True
        text = body.get("message")
        if regenerate and edit:
            self._error(400, "bad_request", "regenerate and edit exclude each other")
            return
        if not regenerate and (not isinstance(text, str) or not text.strip()):
            self._error(400, "bad_request", "message is required")
            return
        if isinstance(text, str) and len(text) > MAX_MESSAGE_CHARS:
            self._error(413, "payload_too_large", f"a message may have at most {MAX_MESSAGE_CHARS} characters")
            return
        instructions = body.get("instructions")
        if instructions is not None and (not isinstance(instructions, str)
                                         or len(instructions) > MAX_INSTRUCTIONS_CHARS):
            self._error(400, "bad_request", f"instructions may have at most {MAX_INSTRUCTIONS_CHARS} characters")
            return
        params = self._params(body)
        if params is None:
            return
        attached = [] if regenerate else self._attachments(body)
        if attached is None:
            return
        alts = body.get("alternatives")
        if alts is not None:
            if not isinstance(alts, int) or isinstance(alts, bool) or not 1 <= alts <= MAX_ALTERNATIVES:
                self._error(400, "bad_request", f"alternatives must be between 1 and {MAX_ALTERNATIVES}")
                return
            if alts > 1 and not self._alternatives_ok():
                self._error(400, "unsupported", "alternatives are not available with this client's settings")
                return
        n = int(alts or 1)
        store = self._space().store
        cid = body.get("conversation_id")
        created = False
        if cid is None:
            if regenerate or edit:
                self._error(400, "bad_request", "regenerate and edit need a conversation")
                return
            if app.preview is not None and store.count() >= app.preview.max_conversations:
                self._error(507, "preview_full", f"This preview keeps {app.preview.max_conversations} conversations "
                            "per browser session: delete one to start another.")
                return
        elif not valid_id(cid) or store.get(cid) is None:
            self._error(404, "not_found", "no such conversation")
            return
        if app.spaces is not None and app.preview is not None:
            # what this request can add at most: the message, its documents' text and the answer
            need = 4 * (len(text or "") + len(instructions or "")) + 16 * (app.preview.prompt_tokens
                                                                            + int(params["max_tokens"]))
            if not app.spaces.room(self._sess, need):
                self._error(507, "preview_full", self._full_words())
                return
        if cid is None:
            cid = store.create(str(model))["id"]
            created = True
        gen = app._begin(cid, self._owner())
        if gen is None:
            self._error(409, "busy", "this conversation is already answering")
            return
        try:
            if instructions is not None:
                store.update(cid, instructions=instructions)
            self._run_chat(gen, cid, str(model), None if regenerate else text, params, n, attached, edit=edit)
        finally:
            app._end(gen)
            if created and app.preview is not None:
                # a first message that was refused leaves no empty conversation behind (they are counted)
                conv = store.get(cid)
                if conv is not None and not conv["messages"]:
                    store.delete(cid)

    def _full_words(self) -> str:
        p = self.app.preview
        assert p is not None
        return (f"This preview keeps {p.session_mb:g} MB of conversations and documents per browser session, and "
                "this session is at that limit: delete a conversation to go on.")

    def _history(self, cid: str) -> list[dict[str, str]]:
        conv = self._space().store.get(cid) or {"messages": []}
        out = []
        system = conv.get("instructions")
        if isinstance(system, str) and system.strip():
            out.append({"role": "system", "content": system.strip()})
        for msg in conv["messages"]:
            role, content = msg.get("role"), msg.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content:
                context = msg.get("context") if role == "user" else None
                if isinstance(context, str) and context:  # the attached documents, as they were used then
                    content = f"{context}\n\n{content}"
                out.append({"role": role, "content": content})
        return out

    def _run_chat(self, gen: _Generation, cid: str, model: str, text: str | None, params: dict[str, Any],
                  n: int = 1, attached: list[dict[str, Any]] | None = None, edit: bool = False) -> None:
        app = self.app
        store, documents = self._space().store, self._space().documents
        room: int | None = None  # a public preview: prompt tokens left for documents under its prompt limit
        if app.preview is not None:
            cap = app.preview.prompt_tokens
            count = app.token_counter(model)[0]
            before = self._history(cid)
            if edit or text is None:  # the turn that is replaced or answered again: its answers do not count
                while before and before[-1]["role"] != "user":
                    before.pop()
                if edit and before:
                    before.pop()
            size = sum(count(m["content"]) + 4 for m in before) + (count(text) + 4 if text is not None else 0)
            if size > cap:
                # the existing refusal of a prompt that is too long, before anything is stored or sent
                self._error(413, "too_long", f"This preview takes prompts of up to {cap:,} tokens, and this "
                            f"conversation with your message has about {size:,}. Send a shorter message or start "
                            "a new conversation.")
                return
            room = cap - size
        if text is None:
            store.truncate_to_last_user(cid)
            user_msg = None
        else:
            record: dict[str, Any] = {"role": "user", "content": text}
            lim: dict[str, Any] | None = None
            if attached:
                counter = app.token_counter(model)[0]
                # what of the prompt is not documents: the message, and the conversation before it unless its
                # turns are reused (they then take no encryption masks again)
                used = counter(text)
                reuse = getattr(app.backend, "prefix_reuse", None)
                if not (callable(reuse) and reuse(model)):
                    used += sum(counter(m["content"]) + 4 for m in self._history(cid))
                lim = app.doc_limits(model, used=used, max_tokens=params.get("max_tokens"))
                if room is not None and room < int(lim["now"]):
                    if room < MIN_DOC_TOKENS:
                        self._error(413, "too_long", "This conversation leaves no room for a document under this "
                                    "preview's prompt limit. Start a new conversation for the document.")
                        return
                    lim = {**lim, "now": room, "by": "context", "preview": True}
                if lim["by"] != "context" and lim["now"] < MIN_DOC_TOKENS:
                    # nothing of a document could be read: say so now, before anything is stored or sent
                    note = document_note(MIN_DOC_TOKENS, lim) or "The documents cannot be read right now."
                    if lim["by"] == "store":
                        note = ("This conversation leaves no room for a document: every token needs a one-time "
                                "encryption mask, and this server keeps "
                                f"{int(lim['masks_capacity'] or 0):,} of them ready at most. Start a new "
                                "conversation for the document.")
                    self._error(503 if lim["by"] == "masks" else 413,
                                "masks_preparing" if lim["by"] == "masks" else "too_long", note)
                    return
            if edit:  # only now: a refused message leaves the conversation as it was
                store.drop_last_turn(cid)
            if attached and lim is not None:
                context, atts = docs.build_context(attached, text, int(lim["now"]), counter)
                if lim["by"] != "context":  # say what cut the documents, next to what was used of them
                    for a in atts:
                        if a.get("mode") != "whole":
                            said = str(a.get("notice") or "").replace(
                                "it did not fit the model's context", "it did not fit one encrypted message").replace(
                                ": the whole document does not fit the model's context", "")
                            a["notice"] = ". ".join(x for x in (said, document_note(
                                int(a.get("tokens") or 0) + 1 + int(lim["now"]), lim)) if x) or None
                elif lim.get("preview"):  # the preview's prompt limit cut them, not the model's context
                    for a in atts:
                        if a.get("mode") != "whole" and a.get("notice"):
                            a["notice"] = str(a["notice"]).replace("the model's context",
                                                                   "this preview's prompt limit")
                record.update(attachments=atts, context=context)
                for d in attached:
                    documents.attach(d["id"], cid)
            user_msg = _public_message(store.append(cid, record, model=model))
        messages = self._history(cid)
        if not messages or messages[-1]["role"] != "user":
            self._error(400, "bad_request", "nothing to answer")
            return
        self.close_connection = True
        self._headers(200, "text/event-stream; charset=utf-8", None,
                      # for proxies in between: do not buffer, compress or rewrite the stream (each token is
                      # written and flushed as it is released)
                      {"Cache-Control": "no-store, no-transform", "Connection": "close", "X-Accel-Buffering": "no"})

        def send(obj: dict[str, Any]) -> None:
            try:
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
            except OSError as exc:
                raise _ClientGoneError from exc

        conv = store.get(cid) or {}
        t0 = time.monotonic()
        parts: list[str] = []
        variants: list[list[str]] = [[] for _ in range(n)]
        status, err, ttft, finish, usage = "done", None, None, None, None
        stream: Any = None
        q: queue.Queue[tuple[str, Any]] = queue.Queue()
        pump: threading.Thread | None = None
        gone = False
        waiting: dict[str, int] | None = None
        reading: tuple[int, int] | None = None
        try:
            start: dict[str, Any] = {"type": "start", "conversation_id": cid, "generation_id": gen.id, "model": model,
                                     "title": conv.get("title") or "", "user_message": user_msg}
            if n > 1:
                start["alternatives"] = n
            send(start)
            try:
                stream = (app.backend.stream_alternatives(model, messages, params, n)  # type: ignore[attr-defined]
                          if n > 1 else app.backend.stream(model, messages, params, cid))
            except Exception as exc:
                raise _FailedError(exc) from exc

            def run(s: Any = stream) -> None:
                try:
                    for d in s:
                        q.put(("delta", d))
                    q.put(("end", None))
                except BaseException as exc:  # handed to the request thread
                    q.put(("error", exc))

            pump = threading.Thread(target=run, name="pgw-chat-stream", daemon=True)
            pump.start()
            last_beat = time.monotonic()
            while True:
                if gen.stop.is_set():
                    status = "stopped"
                    break
                try:
                    kind, val = q.get(timeout=min(0.25, app.heartbeat_s))
                except queue.Empty:
                    if time.monotonic() - last_beat >= app.heartbeat_s:
                        try:  # a keep-alive comment; fails once the tab was closed or the fetch aborted
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                        except OSError as exc:
                            raise _ClientGoneError from exc
                        last_beat = time.monotonic()
                        if ttft is None:
                            # admitted or queued, but no token yet: say so while it waits for encryption masks
                            wait = app.mask_wait(model)
                            if wait != waiting and (wait is not None or waiting is not None):
                                send({"type": "waiting", "for": "masks" if wait else None, **(wait or {})})
                            waiting = wait
                            # the prompt pass of a long message: rows done of total (counts only)
                            read = _prompt_progress(stream)
                            if read is not None and read != reading:
                                send({"type": "progress", "phase": "prompt", "done": read[0], "total": read[1]})
                                reading = read
                    continue
                if kind == "delta":
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    if n > 1:
                        idx, piece = val
                        variants[idx].append(piece)
                        parts.append(piece)
                        send({"type": "delta", "text": piece, "index": idx})
                    else:
                        parts.append(val)
                        send({"type": "delta", "text": val})
                    last_beat = time.monotonic()
                elif kind == "end":
                    finish, usage = stream.finish_reason, stream.usage
                    break
                else:
                    raise _FailedError(val)
        except _ClientGoneError:
            gone, status = True, "stopped"
        except _FailedError as f:
            status, err = "error", error_view(f.exc)
        finally:
            if stream is not None and status != "done":
                stream.close()  # stop generating; the request's unused masks are burned, never reused
            content = "".join(parts) if n == 1 else "".join(variants[0])
            elapsed = time.monotonic() - t0
            n_out = (usage or {}).get("completion_tokens") or len(parts)
            decode_s = elapsed - (ttft or 0.0)
            answer: dict[str, Any] = {
                "role": "assistant", "content": content, "model": model, "status": status,
                # every token shown passed its integrity checks before the library released it
                "verified": err is None and bool(content),
                "finish_reason": finish, "usage": usage, "error": err,
                "elapsed_s": round(elapsed, 3), "ttft_s": None if ttft is None else round(ttft, 3),
                "tokens_per_s": round((n_out - 1) / decode_s, 2) if n_out > 1 and decode_s > 0 else None}
            if n > 1:
                reasons = list(getattr(stream, "finish_reasons", None) or [None] * n)
                answer["alternatives"] = [{"content": "".join(v), "finish_reason": reasons[i] if i < len(reasons)
                                           else None} for i, v in enumerate(variants)]
                answer["selected"] = 0
                answer["verified"] = err is None and any(variants)
                answer["finish_reason"] = reasons[0] if reasons else None
            saved = None
            if content or err is not None or (n > 1 and any(variants)):
                with contextlib.suppress(KeyError):
                    saved = store.append(cid, answer, model=model)
            if not gone:
                with contextlib.suppress(_ClientGoneError):
                    send({"type": "error" if err else "done", "message": saved or answer, "error": err})
            if pump is not None:
                pump.join(timeout=0.1)
