"""``pgw sdk serve``: the client library behind an OpenAI-compatible HTTP port, for applications that are not
written in Python or that run on other machines of the customer's network (the AWS launch template under
``deploy/aws/customer`` runs it as a service).

Routes: ``POST /v1/chat/completions`` (streaming and not; the request is passed to
:meth:`pgw.OpenAI.chat.completions.create` unchanged), ``GET /v1/models``, ``GET /healthz``. One process, one
client: concurrent requests share its in-process gateway. The standard library's threaded HTTP server; no TLS.

**Who may call it.** Prompts and answers are plaintext on this port. It listens on 127.0.0.1 unless ``--host``
says otherwise; on another address restrict it with the network (a security group that admits only your own
network) and, with ``--token-file``, a bearer token every request must carry. Nothing is logged about the content
of a request.

At start the process applies the machine profile ``pgw setup`` chose (:mod:`pgw.sdk.profile`); under the same-zone
profile it also keeps itself on the decode CPUs, away from the mask factory's.
"""

from __future__ import annotations

import hmac
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

__all__ = ["MAX_BODY", "GatewayServer", "make_server"]

log = logging.getLogger(__name__)
MAX_BODY = 8 << 20


def _plain(obj: Any) -> Any:
    return obj.model_dump(mode="json", exclude_none=True) if hasattr(obj, "model_dump") else obj


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], client: Any, *, model: str | None = None, token: str | None = None):
        super().__init__(addr, _Handler)
        self.client = client
        self.model = model
        self.token = token or None

    def handle_error(self, request: Any, client_address: Any) -> None:  # no tracebacks (they could quote content)
        log.info("request from %s ended early", client_address[0] if client_address else "?")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, status: int, data: Any) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, status: int, message: str, code: str = "invalid_request_error") -> None:
        self._send(status, {"error": {"message": message, "type": code, "code": code}})

    def _authorised(self) -> bool:
        want = self.server.token
        if not want:
            return True
        got = self.headers.get("Authorization", "")
        if hmac.compare_digest(got.encode(), f"Bearer {want}".encode()):
            return True
        self._error(401, "missing or wrong bearer token", "invalid_api_key")
        return False

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            self._send(200, {"status": "ok", "model": self.server.model})
        elif path == "/v1/models":
            if self._authorised():
                try:
                    self._send(200, _plain(self.server.client.models.list()))
                except Exception as exc:
                    self._fail(exc)
        else:
            self._error(404, "not found", "not_found")

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/v1/chat/completions":
            self._error(404, "not found", "not_found")
            return
        if not self._authorised():
            return
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._error(411, "Content-Length is required")
            return
        if not 0 < n <= MAX_BODY:
            self._error(413, f"the request body must be 1 to {MAX_BODY} bytes")
            return
        try:
            body = json.loads(self.rfile.read(n))
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._error(400, "the request body must be a JSON object")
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
        self._error(status or 500, message, str(getattr(exc, "code", None) or "error"))

    def _stream(self, body: dict[str, Any]) -> None:
        stream = self.server.client.chat.completions.create(**body)  # errors before the first byte: a JSON error
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for chunk in stream:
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


def make_server(client: Any, host: str = "127.0.0.1", port: int = 8000, *, model: str | None = None,
                token: str | None = None) -> GatewayServer:
    """The HTTP server over ``client`` (a :class:`pgw.OpenAI`); call ``serve_forever()``."""
    return GatewayServer((host, port), client, model=model, token=token)
