"""``pgw sdk serve``: the client library behind an OpenAI-compatible HTTP port, for applications that are not
written in Python or that run on other machines of the customer's network (the AWS launch template under
``deploy/aws/customer`` runs it as a service).

Routes: ``POST /v1/chat/completions`` (streaming and not; the request is passed to
:meth:`pgw.OpenAI.chat.completions.create` unchanged), ``GET /v1/models``, ``GET /healthz``, and under ``/chat/``
PGW Chat (the web app of ``pgw chat``, :class:`pgw.chat.server.ChatApp`, with a sign-in that takes the same
bearer token; off with ``--no-chat``; ``--chat-preview``: a public preview, :mod:`pgw.chat.preview`). One process,
one client: concurrent requests and the chat share its in-process gateway. The standard
library's threaded HTTP server; no TLS (a load balancer in front ends it).

**Who may call it.** Prompts and answers are plaintext on this port. It listens on 127.0.0.1 unless ``--host``
says otherwise; on another address restrict it with the network (a security group that admits only your own
network) and, with ``--token-file``, a bearer token every request must carry. Without a token only ``/healthz``
answers (liveness, nothing else), plus what a browser needs to reach the chat's sign-in. Wrong tokens, the request
rate, requests in progress, the size and the arrival time of a request are limited, the token file is re-read when
it changes, and each request leaves one line of metadata on standard output (:mod:`pgw.sdk.serve_guard`). Nothing
is logged about the content of a request.

At start the process applies the machine profile ``pgw setup`` chose (:mod:`pgw.sdk.profile`); under the same-zone
profile it also keeps itself on the decode CPUs, away from the mask factory's.
"""

from __future__ import annotations

import itertools
import json
import logging
from http.server import ThreadingHTTPServer
from typing import Any

from pgw.chat.server import ChatApp, ChatHandler
from pgw.sdk.serve_guard import Arrival, FrontDoor, GuardedHandler, ServeGuard

__all__ = ["CHAT_MOUNT", "MAX_BODY", "GatewayServer", "keep_memory_private", "make_server"]

log = logging.getLogger(__name__)
MAX_BODY = 8 << 20
#: where PGW Chat lives on the port
CHAT_MOUNT = "/chat"


def _plain(obj: Any) -> Any:
    return obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], client: Any, *, model: str | None = None, token: str | None = None,
                 chat: ChatApp | None = None, guard: ServeGuard | None = None):
        #: limits, the token (and its rotation) and the access log; the default: ``token``, the default limits
        self.guard = guard if guard is not None else ServeGuard(token)
        super().__init__(addr, _Handler)
        self.client = client
        self.model = model
        self.token = self.guard.tokens.current
        #: PGW Chat under :data:`CHAT_MOUNT` (``None``: off, the path answers 404)
        self.chat = chat
        if chat is not None and chat.mount != CHAT_MOUNT:
            raise ValueError(f"the chat must be mounted at {CHAT_MOUNT}")
        if chat is not None:  # one reading of a request's forwarded headers for the API's limits and the chat
            chat.front_door = self.guard.front_door
        self.guard.tokens.on_change = self._token_changed
        self.guard.tokens.on_retire = self._token_retired
        if chat is not None and chat.auth == "cookie" and self.guard.tokens.required:
            # the chat's sign-in is the API's authentication (one lockout per address for both, the current and
            # the previous token), its sessions live as long as their token, and its answers and uploads count
            # against the port's limits
            chat.check_token = self._chat_token_ok  # type: ignore[method-assign]
            chat.sign_in = self._chat_sign_in  # type: ignore[method-assign]
            chat.session_valid = self._chat_session_valid  # type: ignore[method-assign]
        if chat is not None:
            chat.work_enter = self.guard.gate.enter  # type: ignore[method-assign]
            chat.work_leave = self.guard.gate.leave  # type: ignore[method-assign]

    def _chat_token_ok(self, given: object) -> bool:
        """The chat's sign-in takes what the API takes: the current token, or the previous one within its grace
        period (and never a token shorter than the chat allows)."""
        return isinstance(given, str) and len(given) >= 32 and self.guard.tokens.match(given) is not None

    def _chat_sign_in(self, given: object, who: str) -> tuple[int, float, str]:
        """The chat's sign-in, counted and checked as a bearer token of the API is (:meth:`ServeGuard.check`):
        the lockout of ``who`` first, then the current token or the previous one within its grace period."""
        res = self.guard.check(given if isinstance(given, str) else "", who, min_len=32)
        return res.status, res.retry_after, res.token if not res.status else ""

    def _chat_session_valid(self, sess: Any) -> bool:
        """A chat session lives as long as the token it was opened with is accepted."""
        return sess.token in self.guard.tokens.valid_ids()

    def _token_changed(self, current: str) -> None:
        """The token file changed."""
        self.token = current

    def _token_retired(self) -> None:
        """The previous token is no longer accepted: browsers that signed in to the chat with it sign in again
        (those that signed in with the current one stay)."""
        if self.chat is not None and self.chat.auth == "cookie":
            self.chat.sessions.keep_tokens(self.guard.tokens.valid_ids())

    def server_close(self) -> None:
        if self.chat is not None:
            self.chat.stop_all()
        super().server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:  # no tracebacks (they could quote content)
        log.info("request from %s ended early", client_address[0] if client_address else "?")


class _Handler(GuardedHandler, ChatHandler):
    """The API's handler. It is also PGW Chat's (:class:`pgw.chat.server.ChatHandler`, unchanged): a request under
    ``/chat`` is handed to the chat's own dispatch, with its own sign-in, Origin and CSRF checks and headers.
    :class:`pgw.sdk.serve_guard.GuardedHandler` is the request loop around both (deadlines, size limits, the
    access log)."""

    protocol_version = "HTTP/1.1"
    server_version = "pgw"
    server: GatewayServer

    @property
    def app(self) -> ChatApp:  # type: ignore[override]
        chat = self.server.chat
        assert chat is not None
        return chat

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _arrival(self) -> Arrival:
        """The chat's view of how the request arrived is the guard's: read once per request, in one place."""
        return self._g_arrival

    def _is_chat(self) -> bool:
        """Whether this request is the chat's (never when the chat is off: its paths are then the API's 404)."""
        path = self.path.split("?", 1)[0]
        return self.server.chat is not None and (path == CHAT_MOUNT or path.startswith(CHAT_MOUNT + "/"))

    def _chat_or_404(self) -> None:
        if self.server.chat is None or not self._is_chat():
            self.close_connection = True  # a body that was not read must not be taken for the next request
            self._oai_error(404, "not found", "not_found")
        else:
            self._dispatch()

    do_DELETE = do_HEAD = do_PUT = do_PATCH = _chat_or_404  # noqa: N815 - only the chat has these methods

    def do_OPTIONS(self) -> None:  # noqa: N802
        if self.server.chat is not None and self._is_chat():
            self._preflight()
        else:
            self.close_connection = True
            self._oai_error(404, "not found", "not_found")

    def _send(self, status: int, data: Any) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _oai_error(self, status: int, message: str, code: str = "invalid_request_error") -> None:
        self._send(status, {"error": {"message": message, "type": code, "code": code}})

    def _authorised(self) -> bool:
        """Token, lockout after wrong tokens, request rate and requests in progress; answers when one refuses."""
        return self.admit_api()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if self._is_chat():
            self._chat_or_404()
        elif path == "/healthz":
            self._send(200, {"status": "ok"})  # no token needed: liveness and nothing else
        elif path == "/v1/models":
            if self._authorised():
                try:
                    self._send(200, _plain(self.server.client.models.list()))
                except Exception as exc:
                    self._fail(exc)
        else:
            self._oai_error(404, "not found", "not_found")

    def do_POST(self) -> None:  # noqa: N802
        if self._is_chat():
            self._chat_or_404()
            return
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self.close_connection = True  # a body that was not read must not be taken for the next request
            self._oai_error(404, "not found", "not_found")
            return
        if not self._authorised():
            return
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True  # a body that was not read must not be taken for the next request
            self._oai_error(411, "Content-Length is required")
            return
        if not 0 < n <= MAX_BODY:
            self.close_connection = True
            self._oai_error(413, f"the request body must be 1 to {MAX_BODY} bytes")
            return
        try:
            body = json.loads(self.rfile.read(n))
        except (ValueError, RecursionError):  # not JSON, or nested deeper than the parser goes
            body = None
        if not isinstance(body, dict):
            self._oai_error(400, "the request body must be a JSON object")
            return
        if self.server.model:
            body.setdefault("model", self.server.model)
        try:
            if body.get("stream"):
                self._stream(body)
            else:
                self._send(200, _plain(self.server.client.chat.completions.create(**body)))
        except (BrokenPipeError, ConnectionError):
            self.close_connection = True
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc: BaseException) -> None:
        status = int(getattr(exc, "status_code", 0) or 0)
        if isinstance(exc, TypeError | ValueError) and not status:
            status = 400
        message = str(getattr(exc, "message", None) or exc) if status else "internal error"
        self._oai_error(status or 500, message, str(getattr(exc, "code", None) or "error"))

    def _stream(self, body: dict[str, Any]) -> None:
        stream = self.server.client.chat.completions.create(**body)
        # The first chunk before the status line: a request that is refused (it does not fit the context window,
        # the mask stock cannot hold it, the provider is away) or fails before its first token gets the error's
        # HTTP status and the JSON error body, as without ``stream``; only a failure after that is an event.
        it = iter(stream)
        try:
            first = [next(it)]
        except StopIteration:
            first = []
        except BaseException:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
            raise
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for chunk in itertools.chain(first, it):
                self.wfile.write(b"data: " + json.dumps(_plain(chunk)).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionError):
            pass  # the caller went away: closing the stream stops the generation
        except Exception as exc:
            err = {"error": {"message": str(getattr(exc, "message", None) or "internal error"),
                             "code": str(getattr(exc, "code", None) or "error")}}
            self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\n")
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()


def keep_memory_private() -> bool:
    """Make this process unreadable for other processes of its own user (and keep it out of core dumps): the API
    key and the access token are in its memory, and a file parser that was taken over (the chat reads PDF and Word
    files in a child process of the same user) must not be able to read them from there. Linux: the "dumpable"
    flag is cleared, after which only root may attach to the process or read its memory. Returns whether it is
    in force; elsewhere nothing changes."""
    import sys

    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        libc = ctypes.CDLL(None, use_errno=True)
        pr_set_dumpable, pr_get_dumpable = 4, 3
        return bool(libc.prctl(pr_set_dumpable, 0, 0, 0, 0) == 0 and libc.prctl(pr_get_dumpable, 0, 0, 0, 0) == 0)
    except (OSError, ValueError, AttributeError):
        return False


def make_chat(client: Any, *, token: str, model: str | None, state_dir: Any, history: bool = True,
              doc_tokens: int | None = None, max_tokens: int = 1024,
              front_door: FrontDoor | None = None, platform_url: str | None = None,
              preview: Any = None) -> ChatApp:
    """PGW Chat over ``client`` for this port: sign-in with ``token`` (the port's bearer token), conversations and
    documents under ``<state_dir>/chat`` (0600 files; ``history=False``: in memory only), the model picker limited
    to what the key serves. ``front_door``: what stands in front (:func:`make_server` replaces it with its
    guard's). ``platform_url``: the PGW platform's address; the chat then shows the platform's navigation as plain
    links to it (:func:`pgw.chat.server.platform_address`). ``preview``: the limits of a public preview
    (:class:`pgw.chat.preview.PreviewLimits`; ``--chat-preview``): every browser session then has conversations
    and documents of its own, in memory only, and nothing of the chat is written under ``state_dir``."""
    from pathlib import Path

    from pgw.chat.backend import SDKBackend
    from pgw.chat.documents import DiskDocuments, MemoryDocuments
    from pgw.chat.store import DiskStore, MemoryStore
    from pgw.sdk.cache import ensure_private_dir

    root = Path(state_dir) / "chat"
    if preview is not None:
        history = False  # a preview keeps a session's conversations in that session's memory, never on disk
        max_tokens = min(max_tokens, int(preview.max_tokens))
    if history:
        ensure_private_dir(root)
    return ChatApp(SDKBackend(client, served_only=True),
                   DiskStore(root / "conversations") if history else MemoryStore(),
                   documents=DiskDocuments(root / "documents") if history else MemoryDocuments(),
                   token=token, auth="cookie", mount=CHAT_MOUNT, deployment="endpoint", default_model=model,
                   max_tokens=max_tokens, history_dir=root / "conversations" if history else None,
                   doc_tokens=doc_tokens, front_door=front_door, platform_url=platform_url, preview=preview)


def make_server(client: Any, host: str = "127.0.0.1", port: int = 8000, *, model: str | None = None,
                token: str | None = None, chat: ChatApp | None = None,
                guard: ServeGuard | None = None) -> GatewayServer:
    """The HTTP server over ``client`` (a :class:`pgw.OpenAI`); call ``serve_forever()``. ``chat``: PGW Chat under
    ``/chat`` (:func:`make_chat`). ``guard``: the limits, the token file and the access log
    (:class:`pgw.sdk.serve_guard.ServeGuard`; default: ``token`` and the default limits)."""
    return GatewayServer((host, port), client, model=model, token=token, chat=chat, guard=guard)
