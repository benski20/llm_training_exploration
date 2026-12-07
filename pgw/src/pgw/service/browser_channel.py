"""The public browser client's front on the web listener: sign-up, the page's files and a WebSocket to the
compute channel. Off unless ``PGW_BROWSER_CLIENT=1``.

A web page can be the PGW client (``experiments/browser-client``): keys, masks and plaintext stay in the tab, the
provider receives masked rows only. A browser cannot send ``Authorization`` on a WebSocket and has no client
certificate, so it cannot open ``/pgw/v1/stream``. This module gives it a way in that is an authentication and
transport front and nothing else:

``POST /c/signup``            JSON ``{"email": ...}`` -> ``{"token", "expires_in", "limits"}``. One field, no
                              password, no mail is sent. The address is an identifier for the usage budget; it
                              proves nothing about the visitor.
``GET  /c/config``            ``{"model", "ring", "manifest", "limits", ...}``; with ``PGW_BROWSER_MODELS`` also
                              ``"models": [{"model", "ring", "manifest", "fingerprint"}, ...]``, the first being
                              the default the top-level keys describe.
``GET  /c/``, ``/c/<file>``   the page (``PGW_BROWSER_CLIENT_DIR``), ``Cache-Control: no-cache``.
``GET  /c/assets/<file>``     public model files (``PGW_BROWSER_ASSETS_DIR``): streamed, ``Range``, immutable.
``WS   /c/stream``            first message: text ``{"token": ...}``; the answer is text ``{"ok": true,
                              "limits": ...}`` or a close with 1008. After that every binary frame, in both
                              directions, is a frame of ``/pgw/v1/stream`` (SPEC 6.2), handled by the same stream
                              application (:func:`pgw.wire.server.create_router`) and the same service handler
                              (admission, limits, kernels, metrics) under the tenant ``web:<account id>``.
                              A session that hits a limit gets a text frame ``{"error", "message"}`` and a close.

What it does not do:

* It does not change authentication anywhere else. ``allow_unauthenticated`` stays off; the service's
  authenticator is never asked on this path and never learns a new credential. The stream application used here
  is a second instance whose only accepted credential is a random value made for one connection, in this
  process, after the session token was verified (:class:`_WebHandler`). A tenant id with a colon cannot be
  configured in a tokens file, an mTLS map or an SDK key, so ``web:...`` can never collide with one.
* It does not look at frame payloads. What it reads of a request is what the service reads to bill and admit
  it: the model fingerprint and the row counts. Nothing of a payload is logged or stored.
* It stores the e-mail address, an account id and usage counters per day (rows, round trips, bytes, streams).
  Visitors' network addresses are held in memory for the limits and never written to the database.

Limits (environment, see :class:`BrowserSettings`): sign-ups per address and hour, one open stream per session,
open streams in all and per address, a budget of rows per account per day and per minute (and per address and
in all per day), an idle timeout and a maximum message size. A budget row is one sequence position through the
whole model (the rows of a request divided by the number of linears of the model: one prompt token or one
generated token costs about one), so it matches the tokens the accounts meter counts for SDK keys.

The page is trusted by its visitor on every visit (``experiments/browser-client/README.md`` section 6); the
headers here (COOP, COEP, CORP, a Content-Security-Policy without inline or foreign scripts) keep other origins
out of it, they do not make the server that sends the page untrusted.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import stat
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pgw.core.errors import AuthError, ConfigError, ErrorCode, PGWError, RateLimitedError
from pgw.service.auth import TenantIdentity

__all__ = ["PREFIX", "BrowserChannel", "BrowserSettings", "BrowserStore", "SessionSigner", "WebIdentity",
           "browser_channel_from_env", "valid_email"]

log = logging.getLogger(__name__)

#: Everything of the browser client lives under this path of the web listener.
PREFIX = "/c"
SUBPROTOCOL = "pgw.v1"
WEB_TENANT_PREFIX = "web:"
_TOKEN_PREFIX = "pgwb1"  # noqa: S105 - a format name, not a secret
_MAC_DOMAIN = b"pgw-browser-session-v1\x00"
_MAX_SIGNUP_BODY = 4096
_MAX_HELLO = 4096
_MAX_TOKEN = 512
_CHUNK = 1 << 20
_FLUSH_EVERY_S = 5.0
_TRUE = frozenset({"1", "true", "yes", "on"})
_SEGMENT_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_ACCOUNT_RE = re.compile(r"[0-9a-f]{16}")
_EMAIL_LOCAL_RE = re.compile(r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*")
_EMAIL_LABEL_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
#: ``manifest.json`` and ``manifest.<model name>.json`` in the assets directory: never cached as immutable
_MANIFEST_RE = re.compile(r"manifest(?:\.[A-Za-z0-9_][A-Za-z0-9._-]*)?\.json")
_RESERVED = frozenset({"signup", "config", "stream", "assets", "ndm"})
_MIME = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".json": "application/json", ".map": "application/json", ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json", ".woff2": "font/woff2",
}

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Any]]
Send = Callable[[Any], Awaitable[None]]


# ---- settings ---------------------------------------------------------------------------------------------------
def _env_int(env: Mapping[str, str], name: str, default: int, lo: int = 0) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, not {raw!r}") from None
    if v < lo:
        raise ConfigError(f"{name} must be at least {lo}")
    return v


def _env_float(env: Mapping[str, str], name: str, default: float, lo: float = 0.0) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, not {raw!r}") from None
    if not v >= lo or v == float("inf"):
        raise ConfigError(f"{name} must be at least {lo}")
    return v


def _origin(value: str) -> str:
    o = value.strip().lower().rstrip("/")
    if not re.fullmatch(r"https?://[a-z0-9.-]+(:\d{1,5})?|https?://\[[0-9a-f:.]+\](:\d{1,5})?", o):
        raise ConfigError(f"PGW_BROWSER_ORIGINS: {value.strip()!r} is not an origin (https://host[:port])")
    return o


@dataclass(frozen=True)
class BrowserSettings:
    """The browser channel's settings; :meth:`from_env` reads ``PGW_BROWSER_*``. A limit of 0 means "no limit"
    only where the field says so."""

    #: ``PGW_BROWSER_CLIENT``: the feature switch
    enabled: bool = False
    #: ``PGW_BROWSER_CLIENT_DIR``: the page (``index.html`` and what it loads); unset: ``/c/`` answers 404
    client_dir: Path | None = None
    #: ``PGW_BROWSER_ASSETS_DIR``: the public model files and ``manifest.json``
    assets_dir: Path | None = None
    #: ``PGW_BROWSER_ORIGINS``: origins whose pages may sign up and open the stream; empty: the request's own host
    origins: tuple[str, ...] = ()
    #: ``PGW_BROWSER_MODEL``: name or fingerprint of the one model this channel serves; unset: the first served
    model: str | None = None
    #: ``PGW_BROWSER_MODELS``: names or fingerprints of the models this channel offers, the default first (instead
    #: of ``PGW_BROWSER_MODEL``); the manifest of the first is ``manifest.json``, of the others
    #: ``manifest.<name>.json``, all in ``PGW_BROWSER_ASSETS_DIR``
    models: tuple[str, ...] = ()
    #: ``PGW_BROWSER_RING``: the ring the page uses; unset: the model's first served ring
    ring: str | None = None
    #: ``PGW_BROWSER_DB``: SQLite file of accounts and usage (0600)
    db: Path = Path("browser_accounts.db")
    #: ``PGW_BROWSER_KEY_FILE``: the session-signing key (0600, made at first start); ``None``: a key made at
    #: every start (sessions end with the process)
    key_file: Path | None = None
    #: ``PGW_BROWSER_SESSION_TTL_S``
    session_ttl_s: int = 12 * 3600
    #: ``PGW_BROWSER_SIGNUPS_PER_HOUR``: per client address (IPv6: per /64)
    signups_per_hour: int = 5
    #: ``PGW_BROWSER_SIGNUPS_PER_HOUR_TOTAL``: over all addresses
    signups_per_hour_total: int = 300
    #: ``PGW_BROWSER_MAX_STREAMS``: open streams in all
    max_streams: int = 8
    #: ``PGW_BROWSER_MAX_STREAMS_PER_ADDRESS``
    max_streams_per_address: int = 2
    #: ``PGW_BROWSER_ROWS_PER_DAY``: budget rows per account and UTC day
    rows_per_day: int = 20000
    #: ``PGW_BROWSER_ROWS_PER_MINUTE``: budget rows per account and minute
    rows_per_minute: int = 1500
    #: ``PGW_BROWSER_ADDRESS_ROWS_PER_DAY``: budget rows per client address and UTC day (0: no limit)
    address_rows_per_day: int = 60000
    #: ``PGW_BROWSER_TOTAL_ROWS_PER_DAY``: budget rows of all browser accounts per UTC day (0: no limit)
    total_rows_per_day: int = 2_000_000
    #: ``PGW_BROWSER_IDLE_TIMEOUT_S``: a stream without a frame in either direction for this long is closed
    idle_timeout_s: float = 300.0
    #: ``PGW_BROWSER_HELLO_TIMEOUT_S``: time a new connection has to send its token
    hello_timeout_s: float = 10.0
    #: ``PGW_BROWSER_MAX_MESSAGE_BYTES``: largest frame; never above the compute channel's ``max_request_bytes``
    max_message_bytes: int = 64 << 20
    #: ``PGW_BROWSER_FORWARDED_HOPS``: reverse proxies of the operator in front (CloudFront then nginx: 2); the
    #: client's address is then that entry of ``X-Forwarded-For`` from the right (:func:`client_address`)
    forwarded_hops: int = 0
    #: ``PGW_BROWSER_MAX_PROMPT_TOKENS``: longest message the page accepts (told to the page in ``limits``; the
    #: provider enforces rows, not this)
    max_prompt_tokens: int = 256
    #: ``PGW_BROWSER_MAX_NEW_TOKENS``: longest answer the page generates (told to the page in ``limits``)
    max_new_tokens: int = 200
    #: ``PGW_BROWSER_MAX_CONTEXT_TOKENS``: longest conversation the page keeps (told to the page; 0: not sent)
    max_context_tokens: int = 0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, default_dir: Path | None = None) -> BrowserSettings:
        """Read ``PGW_BROWSER_*``. ``default_dir``: where the database goes when ``PGW_BROWSER_DB`` is unset
        (the accounts database's directory); else ``~/.pgw``.

        Raises:
            ConfigError: a value that is not a number, an origin, or a directory; ``PGW_BROWSER_MODELS`` together
                with ``PGW_BROWSER_MODEL``, with an empty entry, or naming a model twice.
        """
        e = os.environ if env is None else env
        d = cls()

        def path(name: str) -> Path | None:
            raw = (e.get(name) or "").strip()
            return Path(raw).expanduser() if raw else None

        on = (e.get("PGW_BROWSER_CLIENT") or "").strip().lower() in _TRUE
        for name in ("PGW_BROWSER_CLIENT_DIR", "PGW_BROWSER_ASSETS_DIR"):
            p = path(name)
            if on and p is not None and not p.is_dir():
                raise ConfigError(f"{name} {p} is not a directory")
        db = path("PGW_BROWSER_DB") or (default_dir or Path.home() / ".pgw") / "browser_accounts.db"
        key = path("PGW_BROWSER_KEY_FILE") or db.with_name(db.name + ".key")
        model = (e.get("PGW_BROWSER_MODEL") or "").strip() or None
        models: tuple[str, ...] = ()
        raw_models = (e.get("PGW_BROWSER_MODELS") or "").strip()
        if raw_models:
            if model is not None:
                raise ConfigError("set PGW_BROWSER_MODELS or PGW_BROWSER_MODEL, not both (the first of "
                                  "PGW_BROWSER_MODELS is the default model)")
            models = tuple(x.strip() for x in raw_models.split(","))
            if not all(models):
                raise ConfigError("PGW_BROWSER_MODELS has an empty entry: write model names separated by commas")
            if len(set(models)) != len(models):
                raise ConfigError("PGW_BROWSER_MODELS names a model twice")
        return cls(
            enabled=on,
            client_dir=path("PGW_BROWSER_CLIENT_DIR"), assets_dir=path("PGW_BROWSER_ASSETS_DIR"),
            origins=tuple(_origin(o) for o in (e.get("PGW_BROWSER_ORIGINS") or "").split(",") if o.strip()),
            model=model, models=models,
            ring=(e.get("PGW_BROWSER_RING") or "").strip() or None,
            db=db, key_file=key,
            session_ttl_s=_env_int(e, "PGW_BROWSER_SESSION_TTL_S", d.session_ttl_s, 60),
            signups_per_hour=_env_int(e, "PGW_BROWSER_SIGNUPS_PER_HOUR", d.signups_per_hour, 1),
            signups_per_hour_total=_env_int(e, "PGW_BROWSER_SIGNUPS_PER_HOUR_TOTAL", d.signups_per_hour_total, 1),
            max_streams=_env_int(e, "PGW_BROWSER_MAX_STREAMS", d.max_streams, 1),
            max_streams_per_address=_env_int(e, "PGW_BROWSER_MAX_STREAMS_PER_ADDRESS", d.max_streams_per_address, 1),
            rows_per_day=_env_int(e, "PGW_BROWSER_ROWS_PER_DAY", d.rows_per_day, 1),
            rows_per_minute=_env_int(e, "PGW_BROWSER_ROWS_PER_MINUTE", d.rows_per_minute, 1),
            address_rows_per_day=_env_int(e, "PGW_BROWSER_ADDRESS_ROWS_PER_DAY", d.address_rows_per_day),
            total_rows_per_day=_env_int(e, "PGW_BROWSER_TOTAL_ROWS_PER_DAY", d.total_rows_per_day),
            idle_timeout_s=_env_float(e, "PGW_BROWSER_IDLE_TIMEOUT_S", d.idle_timeout_s, 1.0),
            hello_timeout_s=_env_float(e, "PGW_BROWSER_HELLO_TIMEOUT_S", d.hello_timeout_s, 0.1),
            max_message_bytes=_env_int(e, "PGW_BROWSER_MAX_MESSAGE_BYTES", d.max_message_bytes, 1024),
            forwarded_hops=_env_int(e, "PGW_BROWSER_FORWARDED_HOPS", d.forwarded_hops),
            max_prompt_tokens=_env_int(e, "PGW_BROWSER_MAX_PROMPT_TOKENS", d.max_prompt_tokens, 1),
            max_new_tokens=_env_int(e, "PGW_BROWSER_MAX_NEW_TOKENS", d.max_new_tokens, 1),
            max_context_tokens=_env_int(e, "PGW_BROWSER_MAX_CONTEXT_TOKENS", d.max_context_tokens),
        )


# ---- e-mail -------------------------------------------------------------------------------------------------------
def valid_email(raw: Any) -> str | None:
    """The address in the form it is stored (trimmed, lower case), or ``None`` when it does not have the shape of
    one: ``local@domain`` with a dot in the domain, at most 254 characters (local part 64), ASCII only. Nothing
    is sent to it: the shape is all that is checked."""
    if not isinstance(raw, str):
        return None
    email = raw.strip().lower()
    if not 6 <= len(email) <= 254 or email.count("@") != 1:
        return None
    local, domain = email.split("@")
    if not 1 <= len(local) <= 64 or not _EMAIL_LOCAL_RE.fullmatch(local):
        return None
    labels = domain.split(".")
    if len(labels) < 2 or any(not _EMAIL_LABEL_RE.fullmatch(x) for x in labels):
        return None
    if len(labels[-1]) < 2 or labels[-1].isdigit():
        return None
    return email


# ---- session tokens -----------------------------------------------------------------------------------------------
def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def load_key(path: Path | None) -> bytes:
    """The 32-byte signing key: read from ``path`` (which must be a regular file nobody else can read), made
    there with mode 0600 when the file does not exist, or made in memory when ``path`` is ``None``.

    Raises:
        ConfigError: the file is readable by others, is not a regular file, or holds no key.
    """
    if path is None:
        return secrets.token_bytes(32)
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        except FileExistsError:  # another start made it meanwhile
            return load_key(path)
        except OSError as exc:
            raise ConfigError(f"cannot create the browser session key file {path}: {exc.strerror}") from exc
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(key.hex() + "\n")
        return key
    except OSError as exc:
        raise ConfigError(f"cannot read the browser session key file {path}: {exc.strerror}") from exc
    with os.fdopen(fd, "r", encoding="ascii", errors="replace") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ConfigError(f"the browser session key file {path} is not a regular file")
        if st.st_mode & 0o077:
            raise ConfigError(f"the browser session key file {path} is readable by others: chmod 600 it")
        text = f.read(256).strip()
    try:
        key = bytes.fromhex(text)
    except ValueError:
        key = b""
    if len(key) < 32:
        raise ConfigError(f"the browser session key file {path} does not hold a key (64 hex digits)")
    return key


@dataclass(frozen=True)
class Session:
    """A verified session token."""

    account_id: str
    sid: str
    expires_at: float


class TokenRejectedError(Exception):
    """A session token that is not ours (``invalid_token``) or no longer valid (``expired_token``)."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class SessionSigner:
    """Short-lived signed sessions: ``pgwb1.<payload>.<mac>``, the payload being the account id, a random session
    id and the expiry, the MAC an HMAC-SHA256 under the provider's key. Nothing is stored per session."""

    def __init__(self, key: bytes, ttl_s: float, *, clock: Callable[[], float] = time.time):
        if len(key) < 32:
            raise ConfigError("the browser session key must be at least 32 bytes")
        self._key = key
        self.ttl_s = float(ttl_s)
        self._clock = clock

    def _mac(self, payload: str) -> bytes:
        return hmac.new(self._key, _MAC_DOMAIN + payload.encode("ascii"), hashlib.sha256).digest()

    def issue(self, account_id: str) -> tuple[str, Session]:
        s = Session(account_id, secrets.token_hex(8), float(int(self._clock() + self.ttl_s)))
        payload = _b64(json.dumps({"a": s.account_id, "s": s.sid, "e": int(s.expires_at)},
                                  separators=(",", ":")).encode())
        return f"{_TOKEN_PREFIX}.{payload}.{_b64(self._mac(payload))}", s

    def verify(self, token: Any) -> Session:
        """The session of ``token``.

        Raises:
            TokenRejectedError: malformed, signed with another key, altered, or expired.
        """
        if not isinstance(token, str) or not 0 < len(token) <= _MAX_TOKEN or not token.isascii():
            raise TokenRejectedError("invalid_token")
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != _TOKEN_PREFIX:
            raise TokenRejectedError("invalid_token")
        try:
            given = _unb64(parts[2])
        except ValueError:
            raise TokenRejectedError("invalid_token") from None
        if not hmac.compare_digest(given, self._mac(parts[1])):
            raise TokenRejectedError("invalid_token")
        if _b64(given) != parts[2]:  # one spelling per token (base64 would ignore spare bits of the last digit)
            raise TokenRejectedError("invalid_token")
        try:
            d = json.loads(_unb64(parts[1]))
            s = Session(str(d["a"]), str(d["s"]), float(d["e"]))
        except Exception:
            raise TokenRejectedError("invalid_token") from None
        if not _ACCOUNT_RE.fullmatch(s.account_id) or not _ACCOUNT_RE.fullmatch(s.sid):
            raise TokenRejectedError("invalid_token")
        if self._clock() >= s.expires_at:
            raise TokenRejectedError("expired_token")
        return s


# ---- accounts and usage -------------------------------------------------------------------------------------------
_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, created_at REAL NOT NULL,
    last_signup_at REAL NOT NULL, signups INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS usage (
    day TEXT NOT NULL, account_id TEXT NOT NULL, rows REAL NOT NULL DEFAULT 0,
    kernel_rows INTEGER NOT NULL DEFAULT 0, trips INTEGER NOT NULL DEFAULT 0, bytes_in INTEGER NOT NULL DEFAULT 0,
    bytes_out INTEGER NOT NULL DEFAULT 0, streams INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (day, account_id));
"""
_USAGE_FIELDS = ("rows", "kernel_rows", "trips", "bytes_in", "bytes_out", "streams")


class BrowserStore:
    """Accounts (an e-mail address and an id) and their usage per UTC day, in one SQLite file (0600). Called from
    worker threads; one connection behind a lock."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            self._c = sqlite3.connect(self.path, timeout=10.0, isolation_level=None, check_same_thread=False)
            self._c.execute("PRAGMA journal_mode = WAL")
            self._c.execute("PRAGMA synchronous = NORMAL")
            self._c.executescript(_SCHEMA)
        except (OSError, sqlite3.Error) as exc:
            raise ConfigError(f"cannot open the browser accounts database {self.path}: {exc}") from exc
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                os.chmod(str(self.path) + suffix, 0o600)

    def close(self) -> None:
        with self._lock, contextlib.suppress(sqlite3.Error):
            self._c.close()

    def account_for_email(self, email: str, now: float) -> tuple[str, bool]:
        """``(account id, created)``: the account of ``email``, made when there is none."""
        with self._lock:
            self._c.execute("BEGIN IMMEDIATE")
            try:
                row = self._c.execute("SELECT account_id FROM accounts WHERE email = ?", (email,)).fetchone()
                if row is not None:
                    self._c.execute("UPDATE accounts SET last_signup_at = ?, signups = signups + 1 "
                                    "WHERE account_id = ?", (now, row[0]))
                    out = (str(row[0]), False)
                else:
                    aid = secrets.token_hex(8)
                    self._c.execute("INSERT INTO accounts (account_id, email, created_at, last_signup_at) "
                                    "VALUES (?, ?, ?, ?)", (aid, email, now, now))
                    out = (aid, True)
            except BaseException:
                self._c.execute("ROLLBACK")
                raise
            self._c.execute("COMMIT")
            return out

    def has_account(self, account_id: str) -> bool:
        with self._lock:
            return self._c.execute("SELECT 1 FROM accounts WHERE account_id = ?", (account_id,)).fetchone() is not None

    def day_rows(self, account_id: str | None, day: str) -> float:
        """Budget rows used on ``day`` by one account, or by all (``None``)."""
        with self._lock:
            if account_id is None:
                row = self._c.execute("SELECT COALESCE(SUM(rows), 0) FROM usage WHERE day = ?", (day,)).fetchone()
            else:
                row = self._c.execute("SELECT COALESCE(SUM(rows), 0) FROM usage WHERE day = ? AND account_id = ?",
                                      (day, account_id)).fetchone()
            return float(row[0])

    def add_usage(self, rows: Mapping[tuple[str, str], Mapping[str, float]]) -> None:
        """Add counters: ``{(day, account id): {field: amount}}``."""
        if not rows:
            return
        sets = ", ".join(f"{f} = {f} + excluded.{f}" for f in _USAGE_FIELDS)
        with self._lock:
            self._c.execute("BEGIN IMMEDIATE")
            try:
                for (day, aid), v in rows.items():
                    self._c.execute(
                        f"INSERT INTO usage (day, account_id, {', '.join(_USAGE_FIELDS)}) "  # noqa: S608 - constants
                        f"VALUES (?, ?, {', '.join('?' for _ in _USAGE_FIELDS)}) "
                        f"ON CONFLICT (day, account_id) DO UPDATE SET {sets}",
                        (day, aid, *(v.get(f, 0) for f in _USAGE_FIELDS)))
            except BaseException:
                self._c.execute("ROLLBACK")
                raise
            self._c.execute("COMMIT")

    def usage(self, *, account_id: str | None = None, since: str | None = None) -> list[dict[str, Any]]:
        """Usage rows (operators, tests): ``day, account_id, rows, kernel_rows, trips, bytes_in, bytes_out,
        streams``, newest day first."""
        q = "SELECT day, account_id, " + ", ".join(_USAGE_FIELDS) + " FROM usage WHERE 1 = 1"  # noqa: S608 - constants
        args: list[Any] = []
        if account_id is not None:
            q, args = q + " AND account_id = ?", [*args, account_id]
        if since is not None:
            q, args = q + " AND day >= ?", [*args, since]
        with self._lock:
            got = self._c.execute(q + " ORDER BY day DESC, account_id", args).fetchall()
        return [dict(zip(("day", "account_id", *_USAGE_FIELDS), r, strict=True)) for r in got]

    def count_accounts(self) -> int:
        with self._lock:
            return int(self._c.execute("SELECT COUNT(*) FROM accounts").fetchone()[0])


# ---- limits -------------------------------------------------------------------------------------------------------
class _Window:
    """At most ``limit`` events per key in ``window_s`` seconds (a sliding window; bounded memory)."""

    def __init__(self, limit: int, window_s: float, max_keys: int = 8192):
        self.limit, self.window_s, self.max_keys = limit, window_s, max_keys
        self._q: dict[str, deque[float]] = {}

    def hit(self, key: str, now: float) -> float:
        """Count one event; 0.0 when it is within the limit, else the seconds until the next one would be."""
        q = self._q.get(key)
        if q is None:
            if len(self._q) >= self.max_keys:
                for k in [k for k, v in self._q.items() if not v or now - v[-1] >= self.window_s]:
                    del self._q[k]
                if len(self._q) >= self.max_keys:  # full of live keys: refuse new ones for a while
                    return self.window_s
            q = self._q[key] = deque()
        while q and now - q[0] >= self.window_s:
            q.popleft()
        if len(q) >= self.limit:
            return max(1.0, self.window_s - (now - q[0]))
        q.append(now)
        return 0.0


class _Bucket:
    """A token bucket of budget rows: ``per_minute`` refill, the same burst."""

    def __init__(self, per_minute: float, now: float):
        self.rate, self.cap = per_minute / 60.0, float(per_minute)
        self.level, self.at = self.cap, now

    def take(self, n: float, now: float) -> float:
        """Take ``n``; 0.0 when taken, else the seconds until it could be (nothing is taken then)."""
        self.level = min(self.cap, self.level + (now - self.at) * self.rate)
        self.at = now
        if n <= self.level:
            self.level -= n
            return 0.0
        return (min(n, self.cap) - self.level) / self.rate

    def full(self, now: float) -> bool:
        return self.level + (now - self.at) * self.rate >= self.cap


@dataclass
class _Account:
    day: str
    used: float
    bucket: _Bucket
    streams: int = 0
    seen: float = 0.0


@dataclass(frozen=True)
class WebIdentity(TenantIdentity):
    """The identity of a browser session on the compute channel: tenant ``web:<account id>``."""

    session: Any = field(default=None, compare=False, repr=False)


@dataclass
class _Live:
    """One open stream."""

    account_id: str
    sid: str
    addr: str
    expires_at: float
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    ending: bool = False
    activity: float = 0.0
    end: Any = None  # async (code, message, retry_after_s) -> None


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def _to_midnight(ts: float) -> float:
    return 86400.0 - (ts % 86400.0)


class _WebHandler:
    """The compute handler the browser stream application runs on: the service's own handler for everything
    (``precheck``, shapes, kernels, the service's tenant limits, metrics), with two differences. Its only way to
    authenticate is a value this process made for one connection whose session token it had verified; the
    service's authenticator is not consulted. And every request is charged to the session's budget first."""

    def __init__(self, real: Any, channel: BrowserChannel):
        self._real = real
        self._channel = channel
        self._expected: dict[str, WebIdentity] = {}
        self.models = real.models
        for name in ("precheck", "on_request_done"):
            fn = getattr(real, name, None)
            if callable(fn):
                setattr(self, name, fn)

    def expect(self, identity: WebIdentity) -> str:
        nonce = secrets.token_urlsafe(24)
        self._expected[nonce] = identity
        return nonce

    def forget(self, nonce: str) -> None:
        self._expected.pop(nonce, None)

    def authenticate(self, authorization: str | None, client_cert_subject: str | None) -> WebIdentity:
        scheme, _, value = (authorization or "").partition(" ")
        ident = self._expected.pop(value, None) if scheme == "Browser" and value else None
        if ident is None:
            raise AuthError("no browser session")
        return ident

    def linear_dims(self, fingerprint: str, ring: str) -> Any:
        """The shapes of a model this channel serves. Any other fingerprint is refused here, before the service
        is asked: a visitor learns nothing about what else this provider serves."""
        self._channel.linears(fingerprint)
        return self._real.linear_dims(fingerprint, ring)

    async def compute(self, request: Any, ctx: Any) -> Any:
        ident = ctx.identity
        if not isinstance(ident, WebIdentity) or ident.session is None:
            raise AuthError("no browser session")
        self._channel.charge(ident.session, request)
        return await self._real.compute(request, ctx)


# ---- the channel --------------------------------------------------------------------------------------------------
class BrowserChannel:
    """ASGI application for the paths under :data:`PREFIX` (HTTP and WebSocket); see the module docstring.

    Args:
        settings: The channel's settings.
        state: The service's :class:`pgw.service.app.ServiceState` (handler, registry, settings, body budget).
        clock: Wall clock (tests).
        mono: Monotonic clock (tests).
        key: The signing key (tests); default: :func:`load_key` of ``settings.key_file``.
    """

    def __init__(self, settings: BrowserSettings, state: Any, *, clock: Callable[[], float] = time.time,
                 mono: Callable[[], float] = time.monotonic, key: bytes | None = None):
        from pgw.sdk.serve_guard import FrontDoor
        from pgw.wire.server import WireLimits, create_router

        self.s = settings
        self.state = state
        self._clock, self._mono = clock, mono
        if getattr(state, "loaded", False):  # an application that is already running (tests, embedding)
            self.check_models()  # before anything is opened or created
        svc = state.settings
        self.max_message_bytes = min(int(settings.max_message_bytes), int(svc.max_request_bytes))
        self.store = BrowserStore(settings.db)
        self.signer = SessionSigner(key if key is not None else load_key(settings.key_file), settings.session_ttl_s,
                                    clock=clock)
        self.front = FrontDoor.from_settings(hops=settings.forwarded_hops)
        self._signups = _Window(settings.signups_per_hour, 3600.0)
        self._signups_total = _Window(settings.signups_per_hour_total, 3600.0, max_keys=1)
        self._accounts: dict[str, _Account] = {}
        self._addr_rows: dict[str, float] = {}
        self._addr_day = ""
        self._total_rows: float | None = None
        self._total_day = ""
        self._streams: dict[str, _Live] = {}
        self._per_addr: dict[str, int] = {}
        self._open = 0
        self._pending: dict[tuple[str, str], dict[str, float]] = {}
        self._flushed_at = mono()
        self._flush_lock = asyncio.Lock()
        self._closed = False
        self._tasks: set[asyncio.Task[Any]] = set()
        self._n_linears: dict[str, int] = {}
        # The browser stream: the compute channel's own application, on a handler that knows browser sessions
        # only. Requests in flight per connection are few (a page sends one at a time); the frame lane is the
        # main listener's server feature and is not offered here, so every frame passes the checks below.
        self._handler = _WebHandler(state.handler, self)
        limits = WireLimits(max_request_bytes=self.max_message_bytes, max_items=svc.max_items,
                            max_rows_per_item=svc.max_rows_per_item, stream=True, max_stream_inflight=4,
                            frame_lane=False)
        router = create_router(self._handler, limits=limits, max_deadline_s=svc.max_deadline_s,
                               body_budget=getattr(state, "body_budget", None))
        self._stream_app = router.pgw_stream_app  # type: ignore[attr-defined]
        self._fixed_headers = [
            (b"cross-origin-opener-policy", b"same-origin"), (b"cross-origin-embedder-policy", b"require-corp"),
            (b"cross-origin-resource-policy", b"same-origin"), (b"x-content-type-options", b"nosniff"),
            (b"referrer-policy", b"no-referrer"), (b"x-frame-options", b"DENY"),
        ]
        self._wss = [o.replace("https://", "wss://").replace("http://", "ws://") for o in settings.origins]
        self._csp_host: contextvars.ContextVar[str] = contextvars.ContextVar("pgw_browser_csp_host", default="")
        # The no-download masks experiment (``POST /c/ndm/<op>``): off, and not even imported, unless
        # ``PGW_BROWSER_NDM=1`` (:mod:`pgw.service.browser_ndm`; an unreviewed design).
        self.ndm: Any = None
        if (os.environ.get("PGW_BROWSER_NDM") or "").strip().lower() in _TRUE:
            from pgw.service.browser_ndm import ndm_route_from_env

            self.ndm = ndm_route_from_env(self)
        log.info("browser client channel on %s/: model %s, %d stream(s) at most (%d per address), %d rows per "
                 "account and day, %d per minute, sessions of %d s, origins: %s, client address: %s", PREFIX,
                 ", ".join(settings.models) or settings.model or "(the first served)", settings.max_streams,
                 settings.max_streams_per_address,
                 settings.rows_per_day, settings.rows_per_minute, settings.session_ttl_s,
                 ", ".join(settings.origins) or "the request's own host", self.front.describe())

    # ---- small things ------------------------------------------------------------------------------------------
    def csp(self, host: str = "") -> str:
        """The Content-Security-Policy of every answer. Scripts and workers from this origin only (no inline
        script, no ``eval``; WebAssembly may be compiled), styles and images from this origin, connections to
        this origin and, spelled out for browsers that do not match a WebSocket against ``'self'``, to
        ``wss://`` of the configured origins or else of the host the request named."""
        connect = " ".join(["'self'", *(self._wss or ([f"wss://{host}"] if host else []))])
        return ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; "
                f"connect-src {connect}; style-src 'self'; img-src 'self'; font-src 'self'; "
                "manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

    @property
    def _base_headers(self) -> list[tuple[bytes, bytes]]:
        return [*self._fixed_headers, (b"content-security-policy", self.csp(self._csp_host.get()).encode())]

    @staticmethod
    def handles(path: str) -> bool:
        """Whether ``path`` is the browser client's."""
        return path == PREFIX or path.startswith(PREFIX + "/")

    def limits(self, used: float | None = None) -> dict[str, Any]:
        """What a page may count on (``limits`` of every answer)."""
        svc = self.state.settings
        out: dict[str, Any] = {
            "session_ttl_s": int(self.s.session_ttl_s), "streams_per_session": 1,
            "rows_per_day": int(self.s.rows_per_day), "rows_per_minute": int(self.s.rows_per_minute),
            "idle_timeout_s": float(self.s.idle_timeout_s), "max_message_bytes": int(self.max_message_bytes),
            "max_items": int(svc.max_items), "max_rows_per_item": int(svc.max_rows_per_item),
            "max_prompt_tokens": int(self.s.max_prompt_tokens), "max_new_tokens": int(self.s.max_new_tokens),
        }
        if self.s.max_context_tokens:
            out["max_context_tokens"] = int(self.s.max_context_tokens)
        if used is not None:
            out["rows_left_today"] = max(0, int(self.s.rows_per_day - used))
        return out

    def _find(self, want: str | None) -> Any:
        for m in self.state.registry.models():
            if getattr(m, "base_fingerprint", None):
                continue  # the masked-head entry of a pack is not what a page computes against
            if want is None or want in (m.name, m.fingerprint):
                return m
        return None

    def _model(self) -> Any:
        """The default model (the only one without ``PGW_BROWSER_MODELS``), or ``None`` while it is not loaded."""
        return self._find(self.s.models[0] if self.s.models else self.s.model)

    def _models(self) -> list[Any]:
        """The models this channel serves that are loaded, the default first."""
        if not self.s.models:
            m = self._model()
            return [] if m is None else [m]
        out: list[Any] = []
        for want in self.s.models:
            m = self._find(want)
            if m is not None and all(m is not x for x in out):
                out.append(m)
        return out

    @staticmethod
    def manifest_name(model: Any, default: bool) -> str:
        """The manifest's file name in the assets directory: ``manifest.json`` for the default model,
        ``manifest.<name>.json`` for another."""
        return "manifest.json" if default else f"manifest.{model.name}.json"

    def check_models(self) -> None:
        """With ``PGW_BROWSER_MODELS``: every listed model is served and has its manifest in the assets
        directory. Called once the service has loaded its packs (:func:`pgw.service.server.serve_async`; at
        construction for an application that is already running). Without ``PGW_BROWSER_MODELS`` nothing is
        checked, as before.

        Raises:
            ConfigError: a listed model the service does not serve, two entries for one model, no assets
                directory, or a manifest file that is missing.
        """
        if not self.s.models:
            return
        served = [m for m in self.state.registry.models() if not getattr(m, "base_fingerprint", None)]
        found: list[Any] = []
        for want in self.s.models:
            m = self._find(want)
            if m is None:
                raise ConfigError(f"PGW_BROWSER_MODELS: the service does not serve {want!r} (it serves: "
                                  f"{', '.join(str(x.name) for x in served) or 'nothing'}); add its pack to "
                                  "PGW_SERVICE_PACKS or take it out of the list")
            if any(m is x for x in found):
                raise ConfigError(f"PGW_BROWSER_MODELS names the model {m.name} twice ({want!r} is its "
                                  "name or fingerprint)")
            found.append(m)
        if self.s.assets_dir is None:
            raise ConfigError("PGW_BROWSER_MODELS needs PGW_BROWSER_ASSETS_DIR: the directory of the models' "
                              "manifests and files")
        for i, m in enumerate(found):
            name = self.manifest_name(m, i == 0)
            opened = _open(self.s.assets_dir, name)
            if opened is None:
                raise ConfigError(f"PGW_BROWSER_MODELS: the manifest of {m.name} is missing: "
                                  f"{self.s.assets_dir / name} (the first model's is manifest.json, the others' "
                                  "manifest.<name>.json; tools/export_assets.py --manifest-name writes one)")
            opened[0].close()
        log.info("browser client channel: models %s (the first is the default)",
                 ", ".join(str(m.name) for m in found))

    def _arrival(self, scope: Scope) -> tuple[Any, str]:
        from starlette.datastructures import Headers

        from pgw.sdk.serve_guard import _bucket

        peer = str((scope.get("client") or ("unknown", 0))[0])
        arrival = self.front.arrival(Headers(scope=scope), peer)
        return arrival, _bucket(arrival.client)

    def _origin_ok(self, origin: str | None, arrival: Any) -> bool:
        if not origin:
            return False
        o = origin.strip().lower().rstrip("/")
        if self.s.origins:
            return o in self.s.origins
        return bool(arrival.host) and o in (f"https://{arrival.host}", f"http://{arrival.host}")

    def _spawn(self, coro: Any) -> None:
        t = asyncio.ensure_future(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    # ---- HTTP --------------------------------------------------------------------------------------------------
    async def _respond(self, send: Send, status: int, body: bytes, ctype: str, *, cache: str = "no-store",
                       extra: list[tuple[bytes, bytes]] | None = None, head: bool = False) -> None:
        headers = [(b"content-type", ctype.encode()), (b"content-length", str(len(body)).encode()),
                   (b"cache-control", cache.encode()), *self._base_headers, *(extra or [])]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": b"" if head else body})

    async def _json(self, send: Send, status: int, obj: Any, *, extra: list[tuple[bytes, bytes]] | None = None,
                    head: bool = False) -> None:
        await self._respond(send, status, json.dumps(obj, separators=(",", ":")).encode(), "application/json",
                            extra=extra, head=head)

    async def _error(self, send: Send, status: int, code: str, message: str, *, retry_after: float = 0.0,
                     extra: list[tuple[bytes, bytes]] | None = None, head: bool = False) -> None:
        hs = list(extra or [])
        if retry_after > 0:
            hs.append((b"retry-after", str(int(retry_after + 0.999)).encode()))
        await self._json(send, status, {"error": code, "message": message}, extra=hs, head=head)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        path = str(scope.get("path", ""))
        if kind == "websocket":
            if path == PREFIX + "/stream":
                await self._stream(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})  # before accept: the handshake is refused
            return
        if kind != "http":
            return
        method = str(scope.get("method", "")).upper()
        head = method == "HEAD"
        self._csp_host.set(self._arrival(scope)[0].host)  # a well-formed host name or nothing (FrontDoor)
        rel = path[len(PREFIX) + 1:]
        try:
            if path == PREFIX + "/signup":
                if method != "POST":
                    await self._error(send, 405, "method_not_allowed", "Sign-up is a POST.",
                                      extra=[(b"allow", b"POST")], head=head)
                else:
                    await self._signup(scope, receive, send)
                return
            if self.ndm is not None and rel.startswith("ndm/") and method == "POST":
                await self.ndm.handle(scope, receive, send, rel[len("ndm/"):])
                return
            if method not in ("GET", "HEAD"):
                await self._error(send, 405, "method_not_allowed", "This address answers GET only.",
                                  extra=[(b"allow", b"GET, HEAD")])
                return
            if path == PREFIX:
                await self._respond(send, 308, b"", "text/plain; charset=utf-8",
                                    extra=[(b"location", (PREFIX + "/").encode())], head=head)
            elif rel == "config":
                await self._config(send, head)
            elif rel == "stream":
                await self._error(send, 400, "websocket_required", "This address is a WebSocket.", head=head)
            elif rel == "" or rel == "index.html":
                await self._file(scope, send, self.s.client_dir, "index.html", asset=False, head=head)
            elif rel.startswith("assets/"):
                await self._file(scope, send, self.s.assets_dir, rel[len("assets/"):], asset=True, head=head)
            elif rel.split("/", 1)[0] in _RESERVED:
                await self._error(send, 404, "not_found", "There is nothing at this address.", head=head)
            else:
                await self._file(scope, send, self.s.client_dir, rel, asset=False, head=head)
        except Exception as exc:  # never a traceback to a visitor; never a payload in the log
            log.error("browser channel: %s %s failed: %s", method, path if len(path) < 200 else path[:200],
                      type(exc).__name__)
            with contextlib.suppress(Exception):
                await self._error(send, 500, "internal", "The server could not answer this request.", head=head)

    async def _config(self, send: Send, head: bool) -> None:
        ms = self._models()
        if not ms or len(ms) < len(self.s.models):
            await self._error(send, 503, "unavailable", "The model is not loaded yet. Try again in a moment.",
                              retry_after=5, head=head)
            return

        def entry(i: int, m: Any) -> dict[str, Any]:
            rings = list(m.rings)
            ring = self.s.ring if self.s.ring in rings else (rings[0] if rings else None)
            return {"model": str(m.name), "ring": ring,
                    "manifest": f"{PREFIX}/assets/{self.manifest_name(m, i == 0)}", "fingerprint": str(m.fingerprint)}

        out: dict[str, Any] = {
            **entry(0, ms[0]), "limits": self.limits(), "rings": list(ms[0].rings),
            "stream": f"{PREFIX}/stream", "signup": f"{PREFIX}/signup", "subprotocol": SUBPROTOCOL}
        if self.s.models:  # the page offers a choice; the top-level keys are the first entry's
            out["models"] = [entry(i, m) for i, m in enumerate(ms)]
        if self.ndm is not None:  # the experiment's route is on (absent otherwise: the answer is unchanged)
            out["ndm"] = True
        await self._json(send, 200, out, head=head)

    async def _signup(self, scope: Scope, receive: Receive, send: Send) -> None:
        from starlette.datastructures import Headers

        headers = Headers(scope=scope)
        arrival, addr = self._arrival(scope)
        body = b""
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                return
            body += msg.get("body") or b""
            if len(body) > _MAX_SIGNUP_BODY:
                await self._error(send, 400, "invalid_request", "The sign-up request is too large.")
                return
            if not msg.get("more_body"):
                break
        origin = headers.get("origin")
        if origin is not None and not self._origin_ok(origin, arrival):
            await self._error(send, 403, "forbidden_origin", "Sign-up is only possible from this site's own page.")
            return
        now = self._mono()
        # every attempt counts, also a malformed one: the limit is on what an address may ask of this endpoint
        wait = self._signups.hit(addr, now)
        if wait <= 0:
            wait = self._signups_total.hit("all", now)
            code, text = "busy", "Too many people are signing up right now. Please try again later."
        else:
            code, text = "rate_limited", "Too many sign-ups from this network address. Please try again later."
        if wait > 0:
            await self._error(send, 429, code, text, retry_after=wait)
            return
        if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            await self._error(send, 400, "invalid_request", "Send the e-mail address as JSON: {\"email\": \"...\"}.")
            return
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict) or set(data) != {"email"}:
            await self._error(send, 400, "invalid_request", "Send exactly one field: {\"email\": \"...\"}.")
            return
        email = valid_email(data["email"])
        if email is None:
            await self._error(send, 400, "invalid_email", "This does not look like an e-mail address.")
            return
        account_id, created = await asyncio.to_thread(self.store.account_for_email, email, self._clock())
        acct = await self._account(account_id)
        token, sess = self.signer.issue(account_id)
        log.info("browser sign-up: account %s (%s)", account_id, "new" if created else "known")
        await self._json(send, 200, {"token": token, "expires_in": int(sess.expires_at - self._clock()),
                                     "limits": self.limits(acct.used)})

    async def _file(self, scope: Scope, send: Send, root: Path | None, rel: str, *, asset: bool,
                    head: bool) -> None:
        from starlette.datastructures import Headers

        opened = await asyncio.to_thread(_open, root, rel)
        if opened is None:
            await self._error(send, 404, "not_found", "There is no such file.", head=head)
            return
        f, size, mtime_ns = opened
        try:
            headers = Headers(scope=scope)
            etag = f'"{mtime_ns:x}-{size:x}"'
            # the model files carry a content hash in their names; a manifest that names them does not
            cache = "no-cache" if not asset or _MANIFEST_RE.fullmatch(rel) else "public, max-age=31536000, immutable"
            ctype = _MIME.get(Path(rel).suffix.lower(), "application/octet-stream")
            common = [(b"etag", etag.encode()), (b"accept-ranges", b"bytes")]
            inm = headers.get("if-none-match")
            if inm is not None and etag in [x.strip().removeprefix("W/") for x in inm.split(",")]:
                await send({"type": "http.response.start", "status": 304, "headers": [
                    (b"cache-control", cache.encode()), *self._base_headers, *common]})
                await send({"type": "http.response.body", "body": b""})
                return
            rng = headers.get("range")
            if rng is not None and headers.get("if-range") not in (None, etag):
                rng = None
            span = _parse_range(rng, size) if rng is not None else None
            if span == "unsatisfiable":
                await self._error(send, 416, "range_not_satisfiable", "The requested range is outside the file.",
                                  extra=[(b"content-range", f"bytes */{size}".encode())], head=head)
                return
            start, end, status = 0, size - 1, 200
            if isinstance(span, tuple):
                start, end, status = span[0], span[1], 206
                common.append((b"content-range", f"bytes {start}-{end}/{size}".encode()))
            left = end - start + 1
            await send({"type": "http.response.start", "status": status, "headers": [
                (b"content-type", ctype.encode()), (b"content-length", str(left).encode()),
                (b"cache-control", cache.encode()), *self._base_headers, *common]})
            if head or left <= 0:
                await send({"type": "http.response.body", "body": b""})
                return
            if start:
                await asyncio.to_thread(f.seek, start)
            while left > 0:  # one chunk in memory at a time, whatever the file's size
                chunk = await asyncio.to_thread(f.read, min(_CHUNK, left))
                if not chunk:
                    break
                left -= len(chunk)
                await send({"type": "http.response.body", "body": chunk, "more_body": left > 0})
        finally:
            f.close()

    # ---- budget ------------------------------------------------------------------------------------------------
    async def _account(self, account_id: str) -> _Account:
        """The account's budget state (loaded from the database once a day and after it was forgotten)."""
        now, day = self._mono(), _day(self._clock())
        a = self._accounts.get(account_id)
        if a is None or a.day != day:
            used = await asyncio.to_thread(self.store.day_rows, account_id, day)
            used += self._pending.get((day, account_id), {}).get("rows", 0.0)
            b = self._accounts.get(account_id)
            if b is not None and b.day == day:
                a = b  # loaded meanwhile by another request
            else:
                a = _Account(day, used, a.bucket if a is not None else _Bucket(self.s.rows_per_minute, now),
                             a.streams if a is not None else 0)
                self._accounts[account_id] = a
            if len(self._accounts) > 4096:
                # an account without a stream whose minute bucket is full again holds nothing the database lacks
                for k in [k for k, v in self._accounts.items()
                          if v.streams == 0 and k != account_id and v.bucket.full(now)]:
                    del self._accounts[k]
        if self._total_day != day:
            total = await asyncio.to_thread(self.store.day_rows, None, day)
            if self._total_day != day:
                self._total_rows = total + sum(v.get("rows", 0.0) for (d, _), v in self._pending.items() if d == day)
                self._total_day = day
        a.seen = now
        return a

    def _count(self, account_id: str, **kw: float) -> None:
        rec = self._pending.setdefault((_day(self._clock()), account_id), {})
        for k, v in kw.items():
            rec[k] = rec.get(k, 0) + v

    def linears(self, fingerprint: str) -> int:
        """The number of linears of the model with ``fingerprint``, when this channel serves it (the one model,
        or one of ``PGW_BROWSER_MODELS``).

        Raises:
            PGWError(permission_denied): any other fingerprint.
        """
        n = self._n_linears.get(fingerprint)
        if n is None:
            m = next((x for x in self._models() if x.fingerprint == fingerprint), None)
            if m is None:
                if self.ndm is not None and self._is_masked_head(fingerprint):
                    # The no-download masks experiment only: a page without the weights has no LM head, so the
                    # masked-head entry of a served model (``masked_head = also``) is computed against too. A
                    # head row has about half the output values of a whole decoder pass: charged as half a row.
                    self._n_linears[fingerprint] = 2
                    return 2
                raise PGWError("this channel does not serve this model", code=ErrorCode.PERMISSION_DENIED)
            n = self._n_linears[fingerprint] = max(1, len(m.specs))
        return n

    def _is_masked_head(self, fingerprint: str) -> bool:
        """Whether ``fingerprint`` is the masked-head entry of a model this channel serves."""
        served = {str(x.fingerprint) for x in self._models()}
        return any(str(x.fingerprint) == fingerprint and str(getattr(x, "base_fingerprint", "") or "") in served
                   for x in self.state.registry.models())

    def charge(self, live: _Live, request: Any) -> None:
        """Charge one compute request to its session's budget; called before the request is admitted.

        Raises:
            PGWError(permission_denied): a model this channel does not serve.
            RateLimitedError: a budget is used up. The session is then ended with a text frame naming the limit
                (and the close); the request gets no other answer.
        """
        n = self.linears(str(request.fingerprint))
        kernel_rows = int(request.total_rows)
        rows = kernel_rows / n
        now, wall = self._mono(), self._clock()
        day = _day(wall)
        a = self._accounts.get(live.account_id)
        if a is None:  # pragma: no cover - a stream holds its account
            raise AuthError("no browser session")
        if a.day != day:  # a new UTC day began while the stream was open
            a.day, a.used = day, 0.0
        if self._addr_day != day:
            self._addr_day, self._addr_rows = day, {}
        if self._total_day != day:
            self._total_day, self._total_rows = day, 0.0
        refusal: tuple[str, str, float] | None = None
        s = self.s
        if a.used + rows > s.rows_per_day:
            refusal = ("budget_exhausted", "Today's allowance of this account is used up. It starts again at "
                       "midnight UTC.", _to_midnight(wall))
        elif s.address_rows_per_day and self._addr_rows.get(live.addr, 0.0) + rows > s.address_rows_per_day:
            refusal = ("budget_exhausted", "Today's allowance of this network address is used up. It starts again "
                       "at midnight UTC.", _to_midnight(wall))
        elif s.total_rows_per_day and (self._total_rows or 0.0) + rows > s.total_rows_per_day:
            refusal = ("busy", "Today's allowance of this public preview is used up for everyone. It starts again "
                       "at midnight UTC.", _to_midnight(wall))
        else:
            wait = a.bucket.take(rows, now)
            if wait > 0:
                refusal = ("rate_limited", "Too much in one minute for this account. Wait a moment and reconnect.",
                           wait)
        if refusal is not None:
            code, message, retry = refusal
            # The session ends here: from now on nothing of the compute channel is sent on it (the refused
            # request's own error frame included), so the text frame that names the limit is what the page gets.
            live.closed = True
            if live.end is not None:
                self._spawn(live.end(code, message, retry))
            raise RateLimitedError(message, details={"retry_after_s": round(retry, 3), "limit": code})
        a.used += rows
        self._addr_rows[live.addr] = self._addr_rows.get(live.addr, 0.0) + rows
        self._total_rows = (self._total_rows or 0.0) + rows
        self._count(live.account_id, rows=rows, kernel_rows=kernel_rows, trips=1)
        if now - self._flushed_at >= _FLUSH_EVERY_S:
            self._flushed_at = now
            self._spawn(self.flush())

    async def flush(self) -> None:
        """Write the usage counted since the last flush to the database."""
        async with self._flush_lock:
            if self._closed:
                return
            pending, self._pending = self._pending, {}
            if not pending:
                return
            try:
                await asyncio.to_thread(self.store.add_usage, pending)
            except Exception as exc:
                log.error("browser usage not written (kept for the next flush): %s", type(exc).__name__)
                for k, v in pending.items():
                    rec = self._pending.setdefault(k, {})
                    for f, n in v.items():
                        rec[f] = rec.get(f, 0) + n
            self._flushed_at = self._mono()

    async def aclose(self) -> None:
        """End the open streams, flush usage and close the database (service shutdown, tests)."""
        for live in list(self._streams.values()):
            if live.end is not None:
                with contextlib.suppress(Exception):
                    await live.end("unavailable", "The service is restarting. Please reconnect in a moment.", 10)
        for _ in range(100):  # the streams count their bytes and leave
            if not self._streams:
                break
            await asyncio.sleep(0.02)
        for t in list(self._tasks):
            with contextlib.suppress(BaseException):
                await t
        await self.flush()
        self._closed = True
        await asyncio.to_thread(self.store.close)

    # ---- the stream --------------------------------------------------------------------------------------------
    async def _stream(self, scope: Scope, receive: Receive, send: Send) -> None:
        from starlette.datastructures import Headers

        from pgw.wire.messages import STREAM_PATH

        msg = await receive()
        if msg.get("type") != "websocket.connect":
            return
        arrival, addr = self._arrival(scope)
        if not self._origin_ok(Headers(scope=scope).get("origin"), arrival):
            log.info("browser stream refused: wrong or missing Origin")
            await send({"type": "websocket.close", "code": 1008, "reason": "forbidden_origin"})  # HTTP 403
            return
        offered = [str(x) for x in scope.get("subprotocols") or ()]
        await send({"type": "websocket.accept", "subprotocol": SUBPROTOCOL if SUBPROTOCOL in offered else None})
        lock = asyncio.Lock()

        async def refuse(code: str, message: str | None = None, retry_after_s: float | None = None) -> None:
            """Close with 1008 and the code as the reason; with ``message``, a text frame first (a limit)."""
            async with lock:
                with contextlib.suppress(Exception):
                    if message is not None:
                        err: dict[str, Any] = {"error": code, "message": message}
                        if retry_after_s is not None:
                            err["retry_after_s"] = round(max(0.0, retry_after_s), 1)
                        await send({"type": "websocket.send", "text": json.dumps(err, separators=(",", ":"))})
                    await send({"type": "websocket.close", "code": 1008, "reason": code})

        if self._open >= self.s.max_streams:
            await refuse("busy", "All places are taken right now. Please try again in a few minutes.", 60)
            return
        if self._per_addr.get(addr, 0) >= self.s.max_streams_per_address:
            await refuse("too_many_streams", "Too many open connections from this network address.", 60)
            return
        self._open += 1
        self._per_addr[addr] = self._per_addr.get(addr, 0) + 1
        live: _Live | None = None
        acct: _Account | None = None
        nonce: str | None = None
        recv_task: asyncio.Task[Any] | None = None
        ended_task: asyncio.Task[Any] | None = None
        bytes_in = bytes_out = 0
        try:
            # 1. the token
            try:
                first = await asyncio.wait_for(receive(), self.s.hello_timeout_s)
            except TimeoutError:
                await refuse("token_timeout")
                return
            if first.get("type") != "websocket.receive":
                return
            text = first.get("text")
            if text is None or len(text) > _MAX_HELLO:
                await refuse("token_required")
                return
            try:
                hello = json.loads(text)
                token = hello["token"] if isinstance(hello, dict) else None
            except (ValueError, KeyError, RecursionError):
                token = None
            if token is None:
                await refuse("token_required")
                return
            try:
                sess = self.signer.verify(token)
            except TokenRejectedError as exc:
                await refuse(exc.code)
                return
            if not await asyncio.to_thread(self.store.has_account, sess.account_id):
                await refuse("invalid_token")  # signed by us for an account this database does not have
                return
            # 2. the session's limits
            if sess.sid in self._streams:
                await refuse("stream_open", "This session already has an open connection. Close the other tab or "
                                            "wait a moment.", 5)
                return
            acct = await self._account(sess.account_id)
            if sess.sid in self._streams:  # the same session connected twice at once
                await refuse("stream_open", "This session already has an open connection.", 5)
                acct = None
                return
            if acct.used >= self.s.rows_per_day:
                await refuse("budget_exhausted", "Today's allowance of this account is used up. It starts again at "
                                                 "midnight UTC.", _to_midnight(self._clock()))
                acct = None
                return
            live = _Live(sess.account_id, sess.sid, addr, sess.expires_at, lock=lock, activity=self._mono())
            self._streams[sess.sid] = live
            acct.streams += 1
            self._count(sess.account_id, streams=1)

            async def end(code: str, message: str, retry_after_s: float | None = None) -> None:
                assert live is not None
                if live.ending:
                    return
                live.ending = True
                async with lock:
                    live.closed = True
                await refuse(code, message, retry_after_s)
                live.ended.set()

            live.end = end
            async with lock:
                await send({"type": "websocket.send", "text": json.dumps(
                    {"ok": True, "limits": self.limits(acct.used)}, separators=(",", ":"))})

            # 3. the compute channel, under this session's identity
            nonce = self._handler.expect(WebIdentity(WEB_TENANT_PREFIX + sess.account_id, "web", session=live))
            connected = False
            ended_task = asyncio.ensure_future(live.ended.wait())
            the_live = live

            async def inner_receive() -> Any:
                nonlocal connected, recv_task, bytes_in
                if not connected:
                    connected = True
                    return {"type": "websocket.connect"}
                while True:
                    if the_live.ended.is_set():
                        return {"type": "websocket.disconnect", "code": 1008}
                    left = min(the_live.activity + self.s.idle_timeout_s - self._mono(),
                               the_live.expires_at - self._clock())
                    if left <= 0:
                        if self._clock() >= the_live.expires_at:
                            await end("session_expired", "This session has ended. Sign up again to continue.")
                        else:
                            await end("idle_timeout", "The connection was idle for too long.")
                        continue
                    if recv_task is None:
                        recv_task = asyncio.ensure_future(receive())
                    done, _ = await asyncio.wait({recv_task, ended_task}, timeout=left,
                                                 return_when=asyncio.FIRST_COMPLETED)
                    if recv_task not in done:
                        continue
                    got, recv_task = recv_task.result(), None
                    if got.get("type") == "websocket.receive":
                        data = got.get("bytes")
                        if data is None:
                            await end("protocol", "Only binary frames are accepted after the first message.")
                            continue
                        if len(data) > self.max_message_bytes:
                            await end("message_too_large", "A message was larger than this channel accepts.")
                            continue
                        the_live.activity = self._mono()
                        bytes_in += len(data)
                    return got

            async def inner_send(out: Any) -> None:
                nonlocal bytes_out
                kind = out.get("type")
                if kind == "websocket.accept":
                    return  # accepted above, with the visitor's subprotocol
                async with lock:
                    if the_live.closed:
                        return
                    if kind == "websocket.close":
                        the_live.closed = True
                        the_live.ended.set()
                    elif kind == "websocket.send":
                        data = out.get("bytes")
                        if data is not None:
                            bytes_out += len(data)
                        the_live.activity = self._mono()
                    await send(out)

            inner_scope = {
                "type": "websocket", "asgi": scope.get("asgi", {"version": "3.0"}),
                "http_version": scope.get("http_version", "1.1"), "scheme": scope.get("scheme", "ws"),
                "path": STREAM_PATH, "raw_path": STREAM_PATH.encode(), "query_string": b"", "root_path": "",
                "headers": [(b"authorization", f"Browser {nonce}".encode())],
                "client": scope.get("client"), "server": scope.get("server"), "subprotocols": [], "extensions": {},
            }
            await self._stream_app(inner_scope, inner_receive, inner_send)
        except Exception as exc:  # a disconnect surfaces as an exception on some servers
            log.debug("browser stream closed: %s", type(exc).__name__)
        finally:
            for t in (recv_task, ended_task):
                if t is not None and not t.done():
                    t.cancel()
                    with contextlib.suppress(BaseException):
                        await t
            if nonce is not None:
                self._handler.forget(nonce)
            self._open -= 1
            left = self._per_addr.get(addr, 1) - 1
            if left > 0:
                self._per_addr[addr] = left
            else:
                self._per_addr.pop(addr, None)
            if live is not None:
                self._streams.pop(live.sid, None)
                if acct is not None:
                    acct.streams -= 1
                self._count(live.account_id, bytes_in=bytes_in, bytes_out=bytes_out)
                with contextlib.suppress(Exception):
                    await self.flush()


# ---- files --------------------------------------------------------------------------------------------------------
def _open(root: Path | None, rel: str) -> tuple[Any, int, int] | None:
    """The regular file ``rel`` under ``root``, opened for reading, with its size and modification time; ``None``
    when there is none. ``rel`` is a path of plain segments (letters, digits, ``._-``, none starting with a dot),
    so it names neither a parent directory nor a hidden file, and the file it resolves to (links followed) must
    still be inside ``root``. A directory is never listed."""
    if root is None or not rel:
        return None
    parts = rel.split("/")
    if len(parts) > 8 or any(not _SEGMENT_RE.fullmatch(p) for p in parts):
        return None
    try:
        base = root.resolve(strict=True)
        real = base.joinpath(*parts).resolve(strict=True)
        if base not in real.parents:
            return None
        f = open(real, "rb")  # closed by the caller
    except OSError:
        return None
    try:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            f.close()
            return None
        return f, int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        f.close()
        return None


def _parse_range(value: str, size: int) -> tuple[int, int] | str | None:
    """``(first, last)`` of a single ``bytes=`` range within a file of ``size`` bytes; ``"unsatisfiable"``;
    or ``None`` for a header to ignore (another unit, several ranges, not a range): the whole file is sent."""
    unit, _, spec = value.strip().partition("=")
    if unit.strip().lower() != "bytes" or "," in spec:
        return None
    a, sep, b = spec.strip().partition("-")
    a, b = a.strip(), b.strip()
    if not sep or not (a.isdigit() or a == "") or not (b.isdigit() or b == "") or (a == "" and b == ""):
        return None
    if len(a) > 18 or len(b) > 18:
        return "unsatisfiable"
    if a == "":  # the last b bytes
        n = int(b)
        return "unsatisfiable" if n == 0 or size == 0 else (max(0, size - n), size - 1)
    first = int(a)
    if first >= size:
        return "unsatisfiable"
    last = min(int(b), size - 1) if b else size - 1
    return None if last < first else (first, last)


def browser_channel_from_env(app: Any, env: Mapping[str, str] | None = None) -> BrowserChannel | None:
    """The browser channel for the service application ``app`` when ``PGW_BROWSER_CLIENT=1``, else ``None``
    (nothing is read, opened or created then).

    Raises:
        ConfigError: a setting that cannot be used.
    """
    e = os.environ if env is None else env
    if (e.get("PGW_BROWSER_CLIENT") or "").strip().lower() not in _TRUE:
        return None
    state = app.state.pgw
    db = getattr(state.settings, "accounts_db", None)
    settings = BrowserSettings.from_env(e, default_dir=Path(db).parent if db is not None else None)
    return BrowserChannel(settings, state)
