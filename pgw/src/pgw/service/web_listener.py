"""The web listener: the developer platform for browsers, on a TLS port that never asks for a client certificate.

Why it exists. The main listener verifies client certificates (``tls.ca_file``: SDK installations get one when
they enrol), so its TLS handshake carries a certificate request, for every connection: the request is sent before
the server knows who is calling or for which path. A browser answers a certificate request by searching the
user's certificate stores; Chrome on macOS then shows a system dialog ("Google Chrome wants to make changes.
Enter an administrator's name and password ... wants to use the System keychain"). Nobody opening a sign-up link
may ever see that.

What it is. A second listener in the service's process (``web_port``, default 8442), with the main listener's
server certificate, key, protocol versions and ciphers, built by the same code (:func:`build_web_config` calls
:func:`pgw.service.server.build_hypercorn_config`) with the client CA and the verify mode removed: no certificate
request is ever sent. It serves the same application object restricted to the browser surface
(:class:`WebSurface`): the platform's mount path and nothing else.

What a request on it can never be:

* an SDK, compute, enrolment, provisioning, admin or metrics request: every path outside the platform is answered
  ``421`` here, before the application sees it (WebSocket upgrades are refused, so the stream channel is not
  reachable either);
* a request with a client identity: the TLS extension of the scope is removed and the trusted client-certificate
  headers (``trusted_client_cert_header`` and its PEM companion) are dropped from the request, so neither a
  certificate (none is asked for) nor a forged header can name a tenant through this listener.

Everything else is the platform's own and therefore identical on both listeners: security headers, session
cookies (``Secure``, ``HttpOnly``, ``SameSite``), the same-origin and CSRF checks, the sign-in and sign-up rate
limits and the form-size limits all live in :mod:`pgw.platform.app`.

The platform stays reachable on the main listener (links handed out before this listener existed keep working),
but nothing the service or its tools generate points there: see :meth:`pgw.service.config.ServiceSettings.web_base_url`.

Selection by server name on one port (an ``SSLContext.sni_callback`` that swaps to a context without a certificate
request when the client names the platform's host) is the follow-up for deployments that give the platform its own
DNS name; it also needs the per-connection restriction above (a connection that chose the platform's name must not
reach SDK paths, or ``require_client_cert`` could be bypassed by choosing that name), which is why it is not a
two-line change.
"""

from __future__ import annotations

import json
import logging
import ssl
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from pgw.service.config import ServiceSettings

__all__ = ["WebSurface", "build_web_config", "web_bind"]

log = logging.getLogger(__name__)

#: Request bytes read before a refusal (so a keep-alive connection survives it); more is never read.
_DRAIN_BYTES = 65536

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[Any]]
Send = Callable[[Any], Awaitable[None]]


def web_bind(settings: ServiceSettings) -> str:
    """``host:port`` of the web listener."""
    host = settings.web_host or settings.host
    return f"[{host}]:{settings.web_port}" if ":" in host else f"{host}:{settings.web_port}"


def build_web_config(settings: ServiceSettings, *, bind: str | None = None) -> Any:
    """Hypercorn ``Config`` of the web listener: the main listener's (certificate, key, TLS versions, ciphers,
    ALPN, timeouts) without a client CA, so the handshake carries no certificate request.

    Raises:
        ConfigError: TLS files missing.
    """
    from pgw.service.server import build_hypercorn_config

    cfg = build_hypercorn_config(settings, bind=bind or web_bind(settings))
    cfg.ca_certs = None
    cfg.verify_mode = ssl.CERT_NONE
    cfg.h2_max_concurrent_streams = 100  # pages and their assets, not compute
    return cfg


class WebSurface:
    """ASGI wrapper for the web listener: the platform's paths go to ``app``, everything else is refused.

    Args:
        app: The service application (the one the main listener serves, without its peer-certificate wrapper).
        prefix: The platform's mount path (``/platform``).
        identity_headers: Request headers that carry a client identity on the main listener behind a
            TLS-terminating proxy; they are dropped here.
        api_url: The service's public address, named in the refusal so a misdirected client is told where to go.
    """

    def __init__(self, app: Any, prefix: str | None, *, identity_headers: Iterable[str | None] = (),
                 api_url: str | None = None, browser: Any = None):
        self.app = app
        #: ``None``: the platform is not mounted (the listener then runs for the browser client alone)
        self.prefix = "/" + prefix.strip("/") if prefix else None
        #: :class:`pgw.service.browser_channel.BrowserChannel` (``PGW_BROWSER_CLIENT=1``) or ``None``: its paths
        #: (``/c/...``) are answered by it and never reach ``app``; without it they are refused like any other
        self.browser = browser
        self._drop = frozenset(h.lower().encode("latin-1") for h in identity_headers if h)
        where = f" The API is at {api_url}." if api_url else ""
        self._refusal = json.dumps({"error": {
            "kind": "misdirected",
            "message": "This address serves the developer platform only." + where}}).encode()
        from pgw.platform.app import SECURITY_HEADERS

        self._headers = [(k.lower().encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
        self._headers.append((b"cache-control", b"no-store"))

    def allowed(self, path: str) -> bool:
        """True for the platform's own paths (no ``..`` segment, no empty segment in front of the mount)."""
        if self.prefix is None or (path != self.prefix and not path.startswith(self.prefix + "/")):
            return False
        return ".." not in path.split("/")

    async def _respond(self, send: Send, status: int, body: bytes, ctype: bytes,
                       extra: list[tuple[bytes, bytes]] | None = None) -> None:
        headers = [(b"content-type", ctype), (b"content-length", str(len(body)).encode()), *self._headers,
                   *(extra or [])]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        if kind == "lifespan":
            # the application's lifespan belongs to the main listener; this one starts and stops nothing
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        path = str(scope.get("path", ""))
        if self.browser is not None and kind in ("http", "websocket") and self.browser.handles(path):
            # the browser client (off by default): its own paths only, with no client identity of any kind
            inner = dict(scope)
            ext = dict(inner.get("extensions") or {})
            ext.pop("tls", None)
            inner["extensions"] = ext
            if self._drop:
                inner["headers"] = [(k, v) for k, v in scope.get("headers") or () if k.lower() not in self._drop]
            await self.browser(inner, receive, send)
            return
        if kind == "websocket":
            await send({"type": "websocket.close", "code": 1008})  # before accept: the handshake is refused
            return
        if kind != "http":
            return
        if not self.allowed(path):
            # A small request body is read first so the connection stays usable (a keep-alive client would
            # otherwise see it closed); a larger one is not read at all: the server closes after the answer.
            got = 0
            while got <= _DRAIN_BYTES:
                msg = await receive()
                if msg["type"] != "http.request":
                    return
                got += len(msg.get("body") or b"")
                if not msg.get("more_body"):
                    break
            if path == "/" and scope.get("method") in ("GET", "HEAD") and (
                    self.prefix is not None or self.browser is not None):
                home = self.prefix if self.prefix is not None else "/c"
                await self._respond(send, 308, b"", b"text/plain", [(b"location", (home + "/").encode())])
            elif path == "/healthz" and scope.get("method") in ("GET", "HEAD"):
                await self._respond(send, 200, b"ok", b"text/plain; charset=utf-8")
            else:
                await self._respond(send, 421, self._refusal, b"application/json")
            return
        inner = dict(scope)
        ext = dict(inner.get("extensions") or {})
        ext.pop("tls", None)  # no client identity on this listener, whatever a server or a wrapper put there
        inner["extensions"] = ext
        if self._drop:
            inner["headers"] = [(k, v) for k, v in scope.get("headers") or () if k.lower() not in self._drop]
        await self.app(inner, receive, send)
