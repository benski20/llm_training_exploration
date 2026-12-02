#!/usr/bin/env python3
"""The test kit's front door on the client instance: one TLS port with an access token in front of PGW Chat and
the OpenAI-compatible port, which both listen on 127.0.0.1 only (deploy/aws/TEST-IN-THE-MORNING.md).

    demo_proxy.py serve --port 443 --token-file /var/lib/pgw-demo/token --cert-dir /var/lib/pgw-demo/tls \
        --api 127.0.0.1:8000 --chat 127.0.0.1:8765 --chat-link-file /var/lib/pgw-demo/chat.log --san 3.1.2.3
    demo_proxy.py cert --cert-dir DIR --san IP ...     # make the certificate only; prints its SHA-256

Routes:

* ``/kit/healthz``: no token; ``{"ok": true, "api": bool, "chat": bool}`` (whether each upstream port accepts).
* ``/v1/...`` and ``/healthz``: need ``Authorization: Bearer <access token>``; passed to ``pgw sdk serve``.
* ``/chat`` and below: the chat that ``pgw sdk serve`` itself serves next to the API (what a customer's endpoint
  has). Passed on as it is, with the browser's ``Host``, ``Origin`` and cookies: that chat has its own sign-in,
  which takes the access token and answers with a session cookie, so the proxy asks for no token here.
* ``/api/...``: PGW Chat's API. Needs the access token as bearer; the proxy swaps it for the app's own per-launch
  token (read from the link ``pgw chat`` printed) and rewrites ``Host`` / ``Origin`` to the app's localhost
  origin, which is the only one the app answers to.
* everything else: PGW Chat's static files (public code, no token). The browser opens ``https://HOST/#token=<access
  token>``: the fragment is never sent to a server; the page keeps it and sends it as bearer on ``/api/`` calls.

The certificate is self-signed (ECDSA P-256, made at first start); clients pin its SHA-256, which the kit prints.
Nothing about a request is logged. Stdlib plus ``cryptography`` (certificate only).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import ipaddress
import json
import re
import socket
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MAX_BODY = 8 << 20
HOP = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
                 "transfer-encoding", "upgrade", "content-length", "host"})
_LINK = re.compile(r"http://127\.0\.0\.1:\d+/?#token=([A-Za-z0-9_-]{32,})")


# ---- pure logic (tests/deploy/test_aws_demo.py) ----------------------------------------------------------------
def route(path: str) -> str:
    """``kit`` (the proxy's own health), ``api`` (the OpenAI port), ``serve-chat`` (the chat on the OpenAI port),
    ``chat-api`` or ``chat-static``."""
    p = path.split("?", 1)[0]
    if p == "/kit/healthz":
        return "kit"
    if p == "/chat" or p.startswith("/chat/"):
        return "serve-chat"
    if p == "/healthz" or p == "/v1" or p.startswith("/v1/"):
        return "api"
    if p == "/api" or p.startswith("/api/"):
        return "chat-api"
    return "chat-static"


def bearer_ok(header: str | None, token: str) -> bool:
    """Constant-time check of an ``Authorization`` header against the access token (never true for an empty one)."""
    if not token or not header:
        return False
    scheme, _, given = header.strip().partition(" ")
    if scheme.lower() != "bearer":
        return False
    return hmac.compare_digest(given.strip().encode("utf-8", "replace"), token.encode())


def chat_token_from(text: str) -> str | None:
    """The per-launch token in the link ``pgw chat --no-browser`` printed (the last one in ``text``)."""
    found = _LINK.findall(text)
    return found[-1] if found else None


def upstream_headers(headers: list[tuple[str, str]], kind: str, upstream: str,
                     chat_token: str | None) -> dict[str, str]:
    """The request headers sent upstream: hop-by-hop ones dropped, ``Host`` set to the upstream; for PGW Chat the
    origin rewritten to the app's own and, on its API, the bearer swapped for the app's token."""
    out: dict[str, str] = {}
    if kind == "serve-chat":
        # the endpoint's own chat checks that Origin names the Host the browser used and reads its session
        # cookie: both pass unchanged; the proxy ends TLS, which the chat needs to know for the cookie
        out = {k: v for k, v in headers if k.lower() not in HOP - {"host"} and k.lower() != "x-forwarded-proto"}
        out["X-Forwarded-Proto"] = "https"
        return out
    for k, v in headers:
        lk = k.lower()
        if lk in HOP or lk in ("referer", "cookie"):
            continue
        if kind.startswith("chat") and lk == "origin":
            v = f"http://{upstream}"
        if kind == "chat-api" and lk == "authorization":
            continue
        out[k] = v
    out["Host"] = upstream
    if kind == "chat-api" and chat_token:
        out["Authorization"] = f"Bearer {chat_token}"
    return out


# ---- the certificate -------------------------------------------------------------------------------------------
def ensure_cert(cert_dir: Path, sans: list[str]) -> tuple[Path, Path, str]:
    """A self-signed certificate for the given IP addresses / names (made once); ``(cert, key, sha256 hex)``."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_dir.chmod(0o700)
    cp, kp = cert_dir / "cert.pem", cert_dir / "key.pem"
    if not (cp.is_file() and kp.is_file()):
        import datetime
        import os

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "pgw test kit")])
        alt: list[x509.GeneralName] = []
        for s in dict.fromkeys([*sans, "127.0.0.1", "localhost"]):
            try:
                alt.append(x509.IPAddress(ipaddress.ip_address(s)))
            except ValueError:
                alt.append(x509.DNSName(s))
        now = datetime.datetime.now(datetime.UTC)
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
                .not_valid_after(now + datetime.timedelta(days=7))
                .add_extension(x509.SubjectAlternativeName(alt), critical=False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .sign(key, hashes.SHA256()))
        fd = os.open(kp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
        cp.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    der = ssl.PEM_cert_to_DER_cert(cp.read_text())
    return cp, kp, hashlib.sha256(der).hexdigest()


# ---- the server ------------------------------------------------------------------------------------------------
def _accepts(addr: str) -> bool:
    host, _, port = addr.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=2):
            return True
    except OSError:
        return False


class Proxy(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, addr: tuple[str, int], *, token: str, api: str, chat: str, chat_link_file: Path | None,
                 tls: ssl.SSLContext | None):
        super().__init__(addr, _Handler)
        if len(token) < 32:
            raise ValueError("the access token must have at least 32 characters")
        self.token, self.api, self.chat, self.chat_link_file, self.tls = token, api, chat, chat_link_file, tls

    def chat_token(self) -> str | None:
        try:
            return chat_token_from(self.chat_link_file.read_text(errors="replace")) if self.chat_link_file else None
        except OSError:
            return None

    def get_request(self) -> tuple[Any, Any]:
        sock, addr = super().get_request()
        if self.tls is not None:  # the handshake runs in the request's own thread (a slow client blocks nobody)
            sock.settimeout(20)
            sock = self.tls.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request: Any, client_address: Any) -> None:  # nothing about requests is logged
        return


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Proxy

    def setup(self) -> None:
        if isinstance(self.request, ssl.SSLSocket):
            self.request.do_handshake()
        self.request.settimeout(900)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _json(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _handle(self) -> None:
        srv = self.server
        kind = route(self.path)
        if kind == "kit":
            self._json(200, {"ok": True, "api": _accepts(srv.api), "chat": _accepts(srv.chat)})
            return
        if kind in ("api", "chat-api") and not bearer_ok(self.headers.get("Authorization"), srv.token):
            self._json(401, {"error": {"message": "missing or wrong access token", "code": "invalid_api_key"}})
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY or self.headers.get("Transfer-Encoding"):
            self._json(413 if n > MAX_BODY else 411, {"error": {"message": "send a Content-Length of at most 8 MB"}})
            return
        body = self.rfile.read(n) if n else None
        upstream = srv.api if kind in ("api", "serve-chat") else srv.chat
        chat_token = srv.chat_token() if kind == "chat-api" else None
        if kind == "chat-api" and not chat_token:
            self._json(503, {"error": {"message": "PGW Chat has not started yet"}})
            return
        host, _, port = upstream.rpartition(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=900)
        try:
            try:
                hdrs = upstream_headers(self.headers.items(), kind, upstream, chat_token)
                if kind == "serve-chat" and srv.tls is None:
                    hdrs.pop("X-Forwarded-Proto", None)  # a plain-HTTP front door (tests) ends no TLS
                conn.request(self.command, self.path, body=body, headers=hdrs)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                self._json(502, {"error": {"message": "the service behind this port is not answering yet"}})
                return
            length = resp.getheader("Content-Length")
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.close_connection = True
            if length is not None or self.command == "HEAD" or resp.status in (204, 304):
                if length is not None:
                    self.send_header("Content-Length", length)
                self.end_headers()
                while chunk := resp.read(65536):
                    self.wfile.write(chunk)
            else:  # a stream (Server-Sent Events): pass each piece on as it arrives
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while chunk := resp.read1(65536):
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (OSError, http.client.HTTPException):
            self.close_connection = True  # the caller went away (a stopped answer): closing upstream stops it
        finally:
            conn.close()

    do_GET = do_POST = do_DELETE = do_HEAD = do_PUT = do_OPTIONS = _handle  # noqa: N815


def make_proxy(host: str, port: int, *, token: str, api: str, chat: str, chat_link_file: Path | None,
               cert: Path | None, key: Path | None) -> Proxy:
    tls = None
    if cert is not None and key is not None:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(str(cert), str(key))
    return Proxy((host, port), token=token, api=api, chat=chat, chat_link_file=chat_link_file, tls=tls)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("serve", "cert"):
        p = sub.add_parser(name)
        p.add_argument("--cert-dir", type=Path, required=True)
        p.add_argument("--san", action="append", default=[], help="an address or name the certificate is for")
        if name == "serve":
            p.add_argument("--host", default="0.0.0.0")  # noqa: S104 - the security group decides who reaches it
            p.add_argument("--port", type=int, default=443)
            p.add_argument("--token-file", type=Path, required=True)
            p.add_argument("--api", default="127.0.0.1:8000")
            p.add_argument("--chat", default="127.0.0.1:8765")
            p.add_argument("--chat-link-file", type=Path, default=None)
    a = ap.parse_args(argv)
    cert, key, fp = ensure_cert(a.cert_dir, a.san)
    print(f"certificate sha256 {fp}", flush=True)
    if a.cmd == "cert":
        return 0
    srv = make_proxy(a.host, a.port, token=a.token_file.read_text().strip(), api=a.api, chat=a.chat,
                     chat_link_file=a.chat_link_file, cert=cert, key=key)
    print(f"listening on {a.host}:{a.port} (TLS)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
