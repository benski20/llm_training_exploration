"""What keeps ``pgw sdk serve`` safe on an address other people can reach: limits, token rotation and the access log.

:mod:`pgw.sdk.serve` is the routes; this module is everything around them, so that the routes stay short:

* :class:`AuthThrottle`: wrong tokens. Per client address a few free failures, then a lockout that doubles with
  every further failure; over all addresses a cap per minute, after which only addresses that have authenticated
  before are still listened to (a guesser spread over many addresses is slowed, known callers are not).
* :class:`RequestGate`: requests per minute and requests in progress, per token and overall.
* :class:`TokenFile`: the bearer token, re-read when its file changes; the previous token stays valid for a grace
  period so that callers can switch without an outage. A file that is empty or malformed changes nothing.
* :class:`FrontDoor`: what stands in front of the port (nothing, a load balancer that ends TLS, Amazon CloudFront,
  a proxy of the operator's own) and therefore which forwarded headers of a request are believed. The one place
  that decides it, for the API and for the chat under ``/chat``: :meth:`FrontDoor.arrival` gives a request's
  caller address, scheme and host (:class:`Arrival`). :func:`client_address` reads ``X-Forwarded-For`` for it.
* :class:`AccessLog`: one JSON line per request with metadata only, and a distinct line per failed authentication.
* :class:`GuardedHandler`: the request loop of :class:`http.server.BaseHTTPRequestHandler` with a size limit and
  one deadline for the request's headers and one for its body (a slow sender cannot hold a thread), a cap on open
  connections, ``no-store`` / ``nosniff`` on the API's answers, and the access log.

Nothing here reads or logs a request body. Settings are :class:`ServeLimits` (``PGW_SERVE_*``).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import http.client
import io
import ipaddress
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

__all__ = ["FRONT_DOORS", "ORIGIN_SECRET_HEADER", "AccessLog", "Arrival", "AuthResult", "AuthThrottle", "FrontDoor",
           "GuardedHandler", "RequestGate", "ServeGuard", "ServeLimits", "TokenFile", "Tokens", "client_address",
           "token_id"]

log = logging.getLogger(__name__)

#: the first lockout; each further failure doubles it
LOCKOUT_BASE_S = 1.0
#: the stdlib's own limit on one line of the request head
_MAX_LINE = 65536
_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_TRUE = frozenset({"1", "true", "yes", "on"})
#: what may stand in front of the port (:class:`FrontDoor`)
FRONT_DOORS = ("direct", "tls", "cloudfront", "proxy")
#: the header in which the front door proves itself: a secret that Amazon CloudFront (a custom origin header) or
#: the operator's proxy adds to every request it passes on, and that nobody else knows
ORIGIN_SECRET_HEADER = "X-PGW-Origin-Verify"  # noqa: S105 - a header's name
#: a ``Host`` value: a name or an address with an optional port
_HOST_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9.-]{0,253}[a-z0-9])?|\[[0-9a-f:.]{2,45}\])(?::\d{1,5})?")


# ---- settings ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ServeLimits:
    """The limits of one ``pgw sdk serve`` process. Every field is ``PGW_SERVE_<NAME>`` in the environment and a
    flag of the command; 0 turns a limit off (except the timeouts and the header size, which must be positive)."""

    #: proxies of your own in front whose ``X-Forwarded-For`` entry is believed (0: the connection's address)
    forwarded_hops: int = 0
    #: wrong tokens one address may send before its first lockout
    auth_failures: int = 10
    #: the longest lockout of one address, seconds (the lockout doubles from 1 s)
    auth_lockout_max_s: float = 900.0
    #: wrong tokens per minute from all addresses together before only known callers are listened to
    auth_failures_per_min: int = 120
    #: requests per minute with one token
    rate_per_min: int = 600
    #: requests per minute over all tokens
    rate_total_per_min: int = 1200
    #: requests in progress (generating or waiting for their turn) with one token
    max_requests: int = 32
    #: requests in progress over all tokens
    max_requests_total: int = 64
    #: open connections
    max_connections: int = 256
    #: request line and headers together, bytes
    max_header_bytes: int = 32768
    #: seconds a caller has to send the whole request head, counted from the connection or the first byte
    header_timeout_s: float = 10.0
    #: seconds a caller has to send the whole request body after the head
    body_timeout_s: float = 120.0
    #: seconds an idle kept-alive connection stays open, and the longest one write may stall
    idle_timeout_s: float = 120.0
    #: minutes the previous token stays valid after the token file changed (0: it ends at once)
    token_grace_min: float = 15.0
    #: minutes the previous origin secret stays valid after its file changed: the time the front door has to take
    #: up the new one (0: it ends at once)
    origin_secret_grace_min: float = 60.0
    #: one metadata line per request on standard output
    access_log: bool = True

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if not isinstance(v, bool) and v < 0:
                raise ValueError(f"{f.name} must not be negative")
        if self.max_header_bytes < 1024 or min(self.header_timeout_s, self.body_timeout_s, self.idle_timeout_s) <= 0:
            raise ValueError("max_header_bytes must be at least 1024 and the timeouts positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> ServeLimits:
        """The limits from ``PGW_SERVE_*`` (``env``: default the process environment); ``overrides`` that are not
        ``None`` win. ``PGW_SERVE_TRUSTED_PROXY=1`` without ``PGW_SERVE_FORWARDED_HOPS`` means one proxy."""
        env = os.environ if env is None else env
        vals: dict[str, Any] = {}
        for f in fields(cls):
            raw = (env.get(f"PGW_SERVE_{f.name.upper()}") or "").strip()
            given = overrides.get(f.name)
            if given is not None:
                vals[f.name] = given
            elif raw:
                try:
                    vals[f.name] = (raw.lower() in _TRUE if isinstance(f.default, bool)
                                    else int(raw) if isinstance(f.default, int) else float(raw))
                except ValueError:
                    raise ValueError(f"PGW_SERVE_{f.name.upper()} is not a number") from None
        if "forwarded_hops" not in vals and (env.get("PGW_SERVE_TRUSTED_PROXY") or "").strip().lower() in _TRUE:
            vals["forwarded_hops"] = 1
        return cls(**vals)


# ---- who is calling ---------------------------------------------------------------------------------------------
def client_address(headers: Mapping[str, str] | Any, peer: str, hops: int = 0) -> str:
    """The caller's address. ``hops`` = 0: the address of the connection (no header is believed). ``hops`` = N: N
    proxies of the operator stand in front, each of which appended the address it saw to ``X-Forwarded-For``; the
    caller is the Nth entry from the right (everything further left was sent by the caller and is ignored). With
    fewer entries than proxies the left-most is taken; an entry that is not an address falls back to ``peer``."""
    if hops <= 0:
        return peer
    values = headers.get_all("X-Forwarded-For") if hasattr(headers, "get_all") else [headers.get("X-Forwarded-For")]
    entries = [e.strip() for v in (values or []) if v for e in str(v).split(",") if e.strip()]
    if not entries:
        return peer
    pick = entries[-hops] if len(entries) >= hops else entries[0]
    if pick.startswith("[") and "]" in pick:  # [v6]:port
        pick = pick[1:pick.index("]")]
    elif pick.count(":") == 1:  # v4:port
        pick = pick.split(":", 1)[0]
    try:
        return str(ipaddress.ip_address(pick))
    except ValueError:
        return peer


def _bucket(addr: str) -> str:
    """The key failures are counted under: the address, or its /64 for IPv6 (one caller owns a whole /64)."""
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return addr
    if ip.version == 6:
        return str(ipaddress.ip_network((int(ip) >> 64 << 64, 64)))
    return str(ip)


def token_id(token: str) -> str:
    """A short name for a token that cannot be turned back into it: the first 8 hex digits of its SHA-256."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:8]


# ---- wrong tokens -----------------------------------------------------------------------------------------------
class AuthThrottle:
    """Failed authentications, per address and overall.

    One address: ``free`` failures cost nothing; each further one locks the address out, 1 s the first time and
    twice as long each time after, up to ``max_s``. A success clears the count; so does ``max_s`` (at least 15
    minutes) without a failure. While locked out, an address is refused before its token is looked at.

    All addresses: more than ``global_per_min`` failures within a minute and only addresses that authenticated
    within the last day are still listened to, until the rate falls again. A guesser who spreads over many addresses
    is slowed; callers who are known keep working.
    """

    GOOD_TTL_S = 86400.0

    def __init__(self, free: int = 10, max_s: float = 900.0, *, global_per_min: int = 120, max_keys: int = 8192,
                 clock: Callable[[], float] = time.monotonic):
        self.free, self.max_s, self.global_per_min = free, max_s, global_per_min
        self.max_keys, self.clock = max_keys, clock
        self.window_s = max(max_s, 900.0)
        self._mu = threading.Lock()
        self._bad: OrderedDict[str, list[float]] = OrderedDict()  # key -> [failures, last failure, locked until]
        self._good: OrderedDict[str, float] = OrderedDict()
        self._all: deque[float] = deque()

    def _global_wait(self, now: float) -> float:
        while self._all and now - self._all[0] >= 60.0:
            self._all.popleft()
        if self.global_per_min and len(self._all) >= self.global_per_min:
            return max(1.0, 60.0 - (now - self._all[0]))
        return 0.0

    def blocked(self, addr: str) -> tuple[float, str]:
        """``(seconds to wait, why)``; ``(0, "")`` when this address may present a token now."""
        key, now = _bucket(addr), self.clock()
        with self._mu:
            st = self._bad.get(key)
            if st is not None:
                if now - st[1] > self.window_s:
                    del self._bad[key]
                elif st[2] > now:
                    return st[2] - now, "locked_out"
            wait = self._global_wait(now)
            if wait and now - self._good.get(key, -self.GOOD_TTL_S - 1) > self.GOOD_TTL_S:
                return wait, "too_many_failures"
        return 0.0, ""

    def fail(self, addr: str) -> float:
        """Count a wrong token; the lockout it started in seconds (0: none yet)."""
        key, now = _bucket(addr), self.clock()
        with self._mu:
            self._all.append(now)
            st = self._bad.pop(key, None)
            if st is None or now - st[1] > self.window_s:
                st = [0.0, now, 0.0]
            st[0] += 1
            st[1] = now
            over = int(st[0]) - self.free
            lock = min(self.max_s, LOCKOUT_BASE_S * 2.0 ** min(over - 1, 40)) if over > 0 and self.max_s > 0 else 0.0
            st[2] = now + lock
            self._bad[key] = st
            while len(self._bad) > self.max_keys:
                self._bad.popitem(last=False)
            return lock

    def success(self, addr: str) -> None:
        key, now = _bucket(addr), self.clock()
        with self._mu:
            self._bad.pop(key, None)
            self._good.pop(key, None)
            self._good[key] = now
            while len(self._good) > self.max_keys:
                self._good.popitem(last=False)


# ---- request rate and requests in progress ------------------------------------------------------------------------
class RequestGate:
    """Requests per minute and requests in progress, per token (:func:`token_id`) and overall. 0 = no limit."""

    def __init__(self, limits: ServeLimits, clock: Callable[[], float] = time.monotonic):
        self.limits, self.clock = limits, clock
        self._mu = threading.Lock()
        self._active: dict[str, int] = {}
        self._active_total = 0
        self._recent: dict[str, deque[float]] = {}
        self._recent_total: deque[float] = deque()

    @staticmethod
    def _wait(q: deque[float], limit: int, now: float) -> float:
        while q and now - q[0] >= 60.0:
            q.popleft()
        return max(1.0, 60.0 - (now - q[0])) if limit and len(q) >= limit else 0.0

    def enter(self, tid: str) -> tuple[int, float, str]:
        """``(0, 0, "")`` and a slot taken (give it back with :meth:`leave`), or ``(status, retry after, why)``:
        429 when the token is over its own limits, 503 when the server is over its overall ones."""
        lim, now = self.limits, self.clock()
        with self._mu:
            if lim.max_requests_total and self._active_total >= lim.max_requests_total:
                return 503, 5.0, "the server is at its limit of requests in progress"
            if lim.max_requests and self._active.get(tid, 0) >= lim.max_requests:
                return 429, 5.0, "too many requests in progress with this token"
            wait = self._wait(self._recent_total, lim.rate_total_per_min, now)
            if wait:
                return 503, wait, "the server is at its limit of requests per minute"
            q = self._recent.setdefault(tid, deque())
            wait = self._wait(q, lim.rate_per_min, now)
            if wait:
                return 429, wait, "too many requests per minute with this token"
            q.append(now)
            self._recent_total.append(now)
            self._active[tid] = self._active.get(tid, 0) + 1
            self._active_total += 1
            # forget keys with nothing in the last minute and nothing in progress (a key per caller must not
            # accumulate: PGW Chat's public preview counts per client address)
            for k in [k for k, v in self._recent.items()
                      if (not v or now - v[-1] >= 60.0) and not self._active.get(k)]:
                del self._recent[k]
        return 0, 0.0, ""

    def leave(self, tid: str) -> None:
        with self._mu:
            n = self._active.get(tid, 0) - 1
            if n > 0:
                self._active[tid] = n
            else:
                self._active.pop(tid, None)
            self._active_total = max(0, self._active_total - 1)

    def in_progress(self) -> int:
        with self._mu:
            return self._active_total


# ---- the token and its rotation -----------------------------------------------------------------------------------
def _valid_token(text: str) -> bool:
    """A token a header can carry: 1 to 4096 printable ASCII characters without a space."""
    return 0 < len(text) <= 4096 and all(33 <= ord(c) <= 126 for c in text)


class Tokens:
    """The token requests must carry: the current one, and for a grace period the one before it.

    ``on_change(current)`` is called when the current token changes, ``on_retire()`` when the previous one stops
    being accepted (at once with a grace of 0)."""

    def __init__(self, current: str | None = None, *, grace_s: float = 900.0,
                 clock: Callable[[], float] = time.monotonic):
        self.current = current or None
        self.previous: str | None = None
        self.grace_s, self.clock = grace_s, clock
        self._previous_until = 0.0
        self._mu = threading.Lock()
        self.on_change: Callable[[str], None] | None = None
        self.on_retire: Callable[[], None] | None = None

    @property
    def required(self) -> bool:
        return self.current is not None

    def rotate(self, new: str) -> bool:
        """Make ``new`` the current token (``False``: it already is, or it is not a valid token)."""
        if not _valid_token(new):
            return False
        with self._mu:
            old = self.current
            if old is not None and hmac.compare_digest(old.encode(), new.encode()):
                return False
            self.current = new
            keep = old is not None and self.grace_s > 0
            self.previous = old if keep else None
            self._previous_until = self.clock() + self.grace_s if keep else 0.0
            retired = old is not None and not keep
        if self.on_change is not None:
            self.on_change(new)
        if retired and self.on_retire is not None:
            self.on_retire()
        return True

    def expire(self) -> None:
        """Drop the previous token once its grace period is over."""
        with self._mu:
            if self.previous is None or self.clock() < self._previous_until:
                return
            self.previous = None
        if self.on_retire is not None:
            self.on_retire()

    def valid_ids(self) -> frozenset[str]:
        """The :func:`token_id` of every token that is accepted now (the current one, the previous one within its
        grace period)."""
        self.expire()
        with self._mu:
            return frozenset(token_id(t) for t in (self.current, self.previous) if t is not None)

    def match(self, given: str) -> str | None:
        """The :func:`token_id` of the accepted token ``given`` equals, else ``None``. Both comparisons are
        constant-time and both are always made."""
        self.expire()
        with self._mu:
            current, previous = self.current, self.previous
        if not given or current is None:
            return None
        raw = given.encode("utf-8", "replace")
        is_current = hmac.compare_digest(raw, current.encode())
        is_previous = hmac.compare_digest(raw, (previous if previous is not None else current).encode())
        if is_current:
            return token_id(current)
        return token_id(previous) if previous is not None and is_previous else None


class TokenFile(Tokens):
    """:class:`Tokens` kept in step with a file: :meth:`refresh` looks at the file's identity (inode, size, time of
    change) at most once per ``interval_s`` and reads it when that changed; ``force=True`` (SIGHUP) reads it now.
    A file that is missing, unreadable, empty or not a token changes nothing: the last good token stays, and an
    error is logged once per state of the file (never the file's content)."""

    def __init__(self, path: Path, *, grace_s: float = 900.0, interval_s: float = 1.0,
                 clock: Callable[[], float] = time.monotonic, what: str = "token"):
        self.path, self.interval_s = Path(path), interval_s
        #: what the file holds, for the log: "token", or "origin secret" (of which not even an id is logged)
        self.what = what
        text = self.path.read_text(encoding="utf-8").strip()
        if not _valid_token(text):
            raise ValueError(f"the {what} file must hold one {what}: printable characters, no spaces, not empty")
        super().__init__(text, grace_s=grace_s, clock=clock)
        self._seen = self._identity()
        self._checked = clock()
        self._io = threading.Lock()

    def _identity(self) -> tuple[int, int, int] | None:
        try:
            st = self.path.stat()
        except OSError:
            return None
        return st.st_ino, st.st_size, st.st_mtime_ns

    def refresh(self, force: bool = False) -> bool:
        """Re-read the file if it changed; ``True`` when the token rotated."""
        now = self.clock()
        if not force and now - self._checked < self.interval_s:
            return False
        if not self._io.acquire(blocking=False):
            return False
        try:
            self._checked = now
            ident = self._identity()
            if ident == self._seen and not force:
                return False
            changed = ident != self._seen
            self._seen = ident
            try:
                text = self.path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                if changed:
                    log.error("%s file: cannot be read (%s); the current %s stays in force", self.what,
                              type(exc).__name__, self.what)
                return False
            if not _valid_token(text):
                if changed:
                    log.error("%s file: empty or not a %s; the current %s stays in force", self.what, self.what,
                              self.what)
                return False
        finally:
            self._io.release()
        rotated = self.rotate(text)
        if rotated:
            log.warning("%s file: new %s %s in force; the previous one is accepted for %d more seconds", self.what,
                        self.what, token_id(text) if self.what == "token" else "(not logged)", int(self.grace_s))
        return rotated


# ---- what stands in front of the port ------------------------------------------------------------------------------
def _values(headers: Mapping[str, str] | Any, name: str) -> list[str]:
    """Every value of a header, over all its lines and commas, in the order they were sent."""
    lines = headers.get_all(name) if hasattr(headers, "get_all") else [headers.get(name)]
    return [e.strip() for v in (lines or []) if v for e in str(v).split(",") if e.strip()]


def _host_of(value: object) -> str:
    host = str(value or "").strip().lower()
    return host if _HOST_RE.fullmatch(host) else ""


@dataclass(frozen=True)
class Arrival:
    """How one request arrived, as far as the server knows it without believing the caller."""

    #: the caller's address: what wrong tokens and sign-in attempts are counted against, and what the log names
    client: str
    #: ``"https"`` or ``"http"``: the scheme the caller used; ``""``: the server cannot know it
    scheme: str = ""
    #: the host the caller named (lower case); ``""``: none, or not a well-formed one
    host: str = ""
    #: the request came through the front door, and the fields above are what the front door reported
    through_front_door: bool = False
    #: the front door reports that the caller reached it with TLS 1.1 or older (Amazon CloudFront's own name and
    #: certificate still admit those versions; the stack's CloudFront function refuses them, and so does the port)
    old_tls: bool = False


class FrontDoor:
    """What stands in front of the port, and therefore what is believed of a request's headers. The operator (or
    the stack that starts the server) states the fact, ``kind``; everything else follows from it here, for the
    API's limits and for the chat's sign-in, cookie and ``Origin`` check alike:

    ==============  ====  ===========================  ==============================  ====================
    ``kind``        hops  caller's address             scheme                          host
    ==============  ====  ===========================  ==============================  ====================
    ``direct``      0     the connection's             not known                       ``Host``
    ``tls``         0     the connection's             https (stated, not read)        ``Host``
    ``cloudfront``  1     last of ``X-Forwarded-For``  ``CloudFront-Forwarded-Proto``  ``Host``
    ``proxy``       N     Nth from the right of        ``X-Forwarded-Proto``           ``X-Forwarded-Host``,
                          ``X-Forwarded-For``                                          else ``Host``
    ==============  ====  ===========================  ==============================  ====================

    ``direct``: nothing in front, or a load balancer that passes TCP through (it keeps the caller's address on the
    connection). ``tls``: a load balancer that ends TLS and adds no header, such as an AWS Network Load Balancer
    with a certificate. ``cloudfront``: Amazon CloudFront. ``proxy``: ``hops`` reverse proxies of the operator's
    own, each of which appends to ``X-Forwarded-For`` and the nearest of which sets the other two headers.

    ``secret`` (required for ``cloudfront``, optional for ``proxy``): a value the front door adds to every request
    it passes on, in :data:`ORIGIN_SECRET_HEADER`. A request without it (or with a wrong one, or with the header
    twice) did not come through the front door: it is treated as ``direct``, whatever headers it carries. Without
    a secret, a ``proxy`` is trusted for every request: then nothing else may be able to reach the port.

    A header that the table does not name for the request's row never changes the result."""

    def __init__(self, kind: str = "direct", *, hops: int | None = None, secret: Tokens | None = None):
        if kind not in FRONT_DOORS:
            raise ValueError(f"the front door is one of {', '.join(FRONT_DOORS)}, not {kind!r}")
        if kind == "proxy":
            hops = 1 if hops is None else hops
            if hops < 1:
                raise ValueError("a proxy in front means at least one forwarded hop")
        else:
            fixed = 1 if kind == "cloudfront" else 0
            if hops not in (None, fixed):
                raise ValueError(f"front door {kind!r} means {fixed} forwarded hop(s), not {hops}")
            hops = fixed
        if kind == "cloudfront" and secret is None:
            raise ValueError("front door 'cloudfront' needs the origin secret (--origin-secret-file): without it "
                             "anything that reaches the port directly could pose as CloudFront")
        if kind in ("direct", "tls") and secret is not None:
            raise ValueError(f"front door {kind!r} adds no header: an origin secret has no meaning there")
        self.kind, self.hops, self.secret = kind, hops, secret

    @classmethod
    def from_settings(cls, kind: str | None = None, *, hops: int = 0, tls_in_front: bool = False,
                      secret: Tokens | None = None) -> FrontDoor:
        """The front door from what the operator said. ``kind`` (``--front-door``, ``PGW_SERVE_FRONT_DOOR``) decides
        when given; ``hops`` (``--forwarded-hops``) then counts for ``proxy`` only. Without it, the settings of
        earlier releases are read as what they described: ``hops`` > 0 is a ``proxy``; ``tls_in_front``
        (``--trusted-proxy``) with no hop is ``tls``, a load balancer that ends TLS and adds nothing."""
        kind = (kind or "").strip().lower() or None
        if kind is None:
            kind = "proxy" if hops > 0 else "tls" if tls_in_front else "direct"
        return cls(kind, hops=max(hops, 1) if kind == "proxy" else None, secret=secret)

    def came_through(self, headers: Mapping[str, str] | Any) -> bool:
        """Whether this request was passed on by the front door (always false when there is none)."""
        if self.hops == 0:
            return False
        if self.secret is None:
            return True
        given = _values(headers, ORIGIN_SECRET_HEADER)
        return len(given) == 1 and self.secret.match(given[0]) is not None

    def arrival(self, headers: Mapping[str, str] | Any, peer: str) -> Arrival:
        """What is known of the request with ``headers`` that arrived on a connection from ``peer``."""
        host = _host_of(headers.get("Host"))
        if self.kind == "tls":
            return Arrival(peer, "https", host)
        if not self.came_through(headers):
            return Arrival(peer, "", host)
        said = _values(headers, "CloudFront-Forwarded-Proto" if self.kind == "cloudfront" else "X-Forwarded-Proto")
        scheme = said[-1].lower() if said and said[-1].lower() in ("https", "http") else ""
        old_tls = False
        if self.kind == "proxy":
            named = _values(headers, "X-Forwarded-Host")
            host = (_host_of(named[-1]) if named else "") or host
        else:  # CloudFront-Viewer-TLS: "TLSv1.3:TLS_AES_128_GCM_SHA256:fullHandshake"
            tls = _values(headers, "CloudFront-Viewer-TLS")
            old_tls = bool(tls) and tls[-1].split(":", 1)[0] in ("SSLv3", "TLSv1", "TLSv1.1")
        return Arrival(client_address(headers, peer, self.hops), scheme, host, True, old_tls)

    def describe(self) -> str:
        """One line for the start-up message (never the secret)."""
        return {"direct": "nothing in front: no forwarded header is believed",
                "tls": "TLS ends in front: https, no forwarded header is believed",
                "cloudfront": "Amazon CloudFront: its headers are believed on requests that carry the origin secret",
                "proxy": f"{self.hops} proxy hop(s): X-Forwarded-For / -Proto / -Host are believed"
                         + (" on requests that carry the origin secret" if self.secret is not None else "")}[self.kind]


# ---- the access log -----------------------------------------------------------------------------------------------
def _log_path(path: str) -> str:
    """The request path as it is logged: no query, known routes only (anything else could be something the caller
    typed by mistake, a token for instance), at most 160 safe characters."""
    p = path.split("?", 1)[0].split("#", 1)[0]
    if not (p == "/healthz" or p == "/chat" or p.startswith(("/v1/", "/chat/"))):
        return "/(other)"
    return "".join(c if c.isascii() and (c.isalnum() or c in "/._-") else "?" for c in p[:160])


class AccessLog:
    """One JSON line per request (``"event": "access"``) and one per failed authentication (``"event":
    "auth_failure"``), on standard output. Metadata only: time, method, path without its query, status, bytes in
    and out, duration, the caller's address, and :func:`token_id` of the token used. Never a header's value, a
    body, or a name the caller chose."""

    def __init__(self, stream: TextIO | None = None, *, enabled: bool = True, wall: Callable[[], float] = time.time):
        self.stream, self.enabled, self.wall = stream, enabled, wall
        self._mu = threading.Lock()

    def _write(self, rec: dict[str, Any]) -> None:
        if not self.enabled:
            return
        now = self.wall()
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + f".{int(now * 1000) % 1000:03d}Z"
        line = json.dumps({"event": rec.pop("event"), "time": stamp, **rec}, separators=(",", ":"))
        with self._mu, contextlib.suppress(OSError, ValueError):
            out = self.stream if self.stream is not None else sys.stdout
            out.write(line + "\n")
            out.flush()

    def access(self, *, method: str, path: str, status: int, bytes_in: int, bytes_out: int, duration_s: float,
               client: str, token: str = "-") -> None:  # noqa: S107 - "-" is "no token", not a secret
        self._write({"event": "access", "method": method if method in _METHODS else "OTHER",
                     "path": _log_path(path), "status": status, "bytes_in": bytes_in, "bytes_out": bytes_out,
                     "duration_ms": round(duration_s * 1000, 1), "client": client, "token": token})

    def auth_failure(self, *, path: str, client: str, reason: str, status: int, retry_after: float = 0.0) -> None:
        self._write({"event": "auth_failure", "path": _log_path(path), "client": client, "reason": reason,
                     "status": status, "retry_after": int(retry_after)})


# ---- one object for the server ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AuthResult:
    """``status`` 0: admitted as ``token`` (:func:`token_id`, ``"-"`` when the port needs none). Otherwise the
    answer to give: 401 or 429, ``retry_after`` seconds, and ``reason`` for the log."""

    status: int = 0
    token: str = "-"  # noqa: S105 - "-" is "no token", not a secret
    retry_after: float = 0.0
    reason: str = ""


class ServeGuard:
    """The limits, the token and the log of one server (:class:`pgw.sdk.serve.GatewayServer` holds one)."""

    def __init__(self, token: str | None = None, *, token_file: Path | None = None, limits: ServeLimits | None = None,
                 clock: Callable[[], float] = time.monotonic, log_stream: TextIO | None = None,
                 front_door: FrontDoor | str | None = None, origin_secret_file: Path | None = None,
                 tls_in_front: bool = False):
        self.limits = limits or ServeLimits()
        self.clock = clock
        if isinstance(front_door, FrontDoor):
            self.front_door = front_door
        else:
            secret = (TokenFile(origin_secret_file, grace_s=self.limits.origin_secret_grace_min * 60.0, clock=clock,
                                what="origin secret") if origin_secret_file is not None else None)
            #: what stands in front of the port: the one place that says which forwarded headers are believed
            self.front_door = FrontDoor.from_settings(front_door, hops=self.limits.forwarded_hops,
                                                      tls_in_front=tls_in_front, secret=secret)
        grace = self.limits.token_grace_min * 60.0
        self.tokens: Tokens = (TokenFile(token_file, grace_s=grace, clock=clock) if token_file is not None
                               else Tokens(token, grace_s=grace, clock=clock))
        self.throttle = AuthThrottle(self.limits.auth_failures, self.limits.auth_lockout_max_s,
                                     global_per_min=self.limits.auth_failures_per_min, clock=clock)
        self.gate = RequestGate(self.limits, clock)
        self.access = AccessLog(log_stream, enabled=self.limits.access_log)
        self._conn_mu = threading.Lock()
        self._connections = 0

    def tick(self, force: bool = False) -> None:
        """Cheap housekeeping, called at every request (and with ``force`` on SIGHUP): pick up a changed token
        file, end the previous token's grace period."""
        if isinstance(self.tokens, TokenFile):
            self.tokens.refresh(force)
        self.tokens.expire()
        secret = self.front_door.secret
        if isinstance(secret, TokenFile):
            secret.refresh(force)

    def open_connection(self) -> bool:
        with self._conn_mu:
            if self.limits.max_connections and self._connections >= self.limits.max_connections:
                return False
            self._connections += 1
            return True

    def close_connection(self) -> None:
        with self._conn_mu:
            self._connections = max(0, self._connections - 1)

    def authenticate(self, authorization: str | None, addr: str) -> AuthResult:
        """Check a request's ``Authorization`` header for the caller at ``addr`` and count the outcome."""
        value = authorization or ""
        return self.check(value[7:].strip() if value[:7].lower() == "bearer " else "", addr)

    def check(self, given: str, addr: str, *, min_len: int = 0) -> AuthResult:
        """Check a presented token for the caller at ``addr`` and count the outcome: the lockout after wrong
        tokens, then the current token or the previous one within its grace period. The API's bearer token and
        the chat's sign-in both come through here, so they share one count per address. ``min_len``: a shorter
        token is a wrong one whatever the port's token is (the chat's sign-in takes none under 32 characters)."""
        if not self.tokens.required:
            return AuthResult()
        wait, why = self.throttle.blocked(addr)
        if wait > 0:
            return AuthResult(429, retry_after=wait, reason=why)
        tid = self.tokens.match(given) if len(given) >= min_len else None
        if tid is not None:
            self.throttle.success(addr)
            return AuthResult(token=tid)
        if not given:  # no token at all is not a guess: refused, not counted towards a lockout
            return AuthResult(401, reason="missing")
        return AuthResult(401, retry_after=self.throttle.fail(addr), reason="wrong")


# ---- the request loop ---------------------------------------------------------------------------------------------
class _DeadlineSocket(io.RawIOBase):
    """Reads from a socket under a deadline for the whole of what is being read (a request's head, then its body),
    not only a timeout per read: a sender of one byte every few seconds runs out of time all the same."""

    def __init__(self, sock: socket.socket, idle_s: float, clock: Callable[[], float]):
        self._sock, self._idle, self._clock = sock, idle_s, clock
        self._deadline: float | None = None
        self._then: float | None = None

    def readable(self) -> bool:
        return True

    def arm(self, wait_s: float, then_s: float | None = None) -> None:
        """The next data must arrive within ``wait_s``; with ``then_s``, all of it within ``then_s`` of its start."""
        self._deadline, self._then = self._clock() + wait_s, then_s

    def readinto(self, b: Any) -> int:
        left = self._idle if self._deadline is None else self._deadline - self._clock()
        if left <= 0:
            raise TimeoutError("the request took too long to arrive")
        self._sock.settimeout(min(left, self._idle))
        try:
            n = self._sock.recv_into(b)
        finally:
            self._sock.settimeout(self._idle)
        if n and self._then is not None:
            self._deadline, self._then = self._clock() + self._then, None
        return n


class _RequestReader:
    """The handler's ``rfile``: counts what is read and refuses a request head beyond its size limit."""

    def __init__(self, raw: Any):
        self._raw = raw
        self.count = 0
        self.head_left: int | None = None

    def readline(self, size: int = -1) -> bytes:
        cap = size if self.head_left is None else (self.head_left + 1 if size < 0 else min(size, self.head_left + 1))
        line: bytes = self._raw.readline(cap)
        self.count += len(line)
        if self.head_left is not None:
            self.head_left -= len(line)
            if self.head_left < 0:
                raise http.client.LineTooLong("header")
        return line

    def read(self, size: int = -1) -> bytes:
        data: bytes = self._raw.read(size)
        self.count += len(data)
        return data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


class _CountingWriter:
    def __init__(self, raw: Any):
        self._raw = raw
        self.count = 0

    def write(self, data: Any) -> Any:
        self.count += len(data)
        return self._raw.write(data)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


if TYPE_CHECKING:
    _Base = BaseHTTPRequestHandler
else:
    _Base = object


class GuardedHandler(_Base):
    """Mixin in front of a :class:`http.server.BaseHTTPRequestHandler` whose server has a ``guard``
    (:class:`ServeGuard`). It replaces the request loop (:meth:`handle_one_request`) with one that has deadlines
    and a head size limit and writes the access log; the routes call :meth:`admit_api` where a token is needed.

    Paths for which :meth:`_is_chat` is true keep their own headers and their own sign-in. What this class keeps
    on the handler is named ``_g_...``, so that it cannot collide with a name of the handler it is mixed into."""

    server: Any
    _g_slot: str | None

    def _is_chat(self) -> bool:  # the routes' class says which paths are the chat's
        return False

    # ---- the connection ----
    def setup(self) -> None:
        guard: ServeGuard = self.server.guard
        self.timeout = guard.limits.idle_timeout_s  # type: ignore[misc]  # read by the stdlib setup()
        super().setup()
        self._g_deadline = _DeadlineSocket(self.connection, guard.limits.idle_timeout_s, guard.clock)
        self._g_reader = _RequestReader(io.BufferedReader(self._g_deadline))
        self._g_writer = _CountingWriter(self.wfile)
        self.rfile = self._g_reader  # type: ignore[assignment]
        self.wfile = self._g_writer  # type: ignore[assignment]
        self._g_open = guard.open_connection()
        self._g_first = True
        self._g_status = 0

    def handle(self) -> None:
        if not self._g_open:  # over the cap on open connections: say so and go, without reading anything
            self.command, self.path, self.request_version = "", "", "HTTP/1.1"
            self.close_connection = True
            with contextlib.suppress(OSError):
                self._g_refuse(503, "the server is at its limit of open connections", "server_busy", 5.0)
            return
        super().handle()

    def finish(self) -> None:
        if self._g_open:
            self.server.guard.close_connection()
        with contextlib.suppress(OSError):
            super().finish()

    # ---- one request ----
    def handle_one_request(self) -> None:
        guard: ServeGuard = self.server.guard
        lim = guard.limits
        rd, started = self._g_reader, 0.0
        rd.count, rd.head_left, self._g_writer.count = 0, lim.max_header_bytes, 0
        self._g_status, self._g_token, self._g_slot, self._g_client = 0, "-", None, ""
        self._g_arrival = Arrival(self._g_peer())
        self.command, self.path = "", ""
        # a new connection must send its first request head within the header timeout; a kept-alive one may idle
        self._g_deadline.arm(lim.header_timeout_s if self._g_first else lim.idle_timeout_s, lim.header_timeout_s)
        self._g_first = False
        try:
            try:
                self.raw_requestline = rd.readline(_MAX_LINE + 1)
            except http.client.LineTooLong:
                self.raw_requestline = b""
                self.request_version = "HTTP/1.1"
                self.send_error(431)
                return
            if not self.raw_requestline:
                self.close_connection = True
                return
            started = guard.clock()
            if len(self.raw_requestline) > _MAX_LINE:
                self.request_version = "HTTP/1.1"
                self.send_error(414)
                return
            if not self.parse_request():  # it has answered (400, 431, 505)
                return
            rd.head_left = None
            head = rd.count
            # the body's length must be said once and plainly: a proxy in front and this server must never be able
            # to disagree about where a request ends
            lengths = self.headers.get_all("Content-Length") or []
            if len(lengths) > 1 or (lengths and not (lengths[0].strip().isascii() and lengths[0].strip().isdigit())):
                self.send_error(400)
                return
            declared = int(lengths[0]) if lengths else 0
            self._g_deadline.arm(lim.body_timeout_s)
            guard.tick()
            self._g_arrival = guard.front_door.arrival(self.headers, self._g_peer())
            self._g_client = self._g_arrival.client
            if self._g_arrival.old_tls:  # the front door reports a caller on TLS 1.1 or older
                self._g_refuse(403, "This endpoint needs TLS 1.2 or newer.", "forbidden")
                return
            method = getattr(self, "do_" + self.command, None)
            if method is None:
                self.send_error(501)
                return
            if self.headers.get("Transfer-Encoding") and not self._is_chat():
                self.send_error(411)  # the API takes a body with a Content-Length only
                return
            method()
            self.wfile.flush()
            # A route that answered without reading the body it was sent (404, 401, a GET with a body) must not
            # leave that body on the connection: it would be read as the next request, and behind a proxy that
            # shares connections between callers the answers would go to the wrong callers. So the connection
            # ends here; a small rest is taken off first so that the caller still receives the answer.
            unread = declared - (rd.count - head)
            if unread != 0 or self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                if 0 < unread <= 65536 and not self.headers.get("Transfer-Encoding"):
                    self._g_deadline.arm(2.0)
                    with contextlib.suppress(OSError):
                        rd.read(unread)
        except TimeoutError:  # the head or the body did not arrive in time, or a write stalled
            self.close_connection = True
            self._g_status = self._g_status or 408
        finally:
            if self._g_slot is not None:
                guard.gate.leave(self._g_slot)
            if rd.count:
                self._g_log(started)

    def _g_peer(self) -> str:
        addr = getattr(self, "client_address", None)
        return str(addr[0]) if addr else "?"

    def _g_log(self, started: float) -> None:
        guard: ServeGuard = self.server.guard
        path, status = self.path.split("?", 1)[0], self._g_status
        client = self._g_client or self._g_peer()
        if path == "/chat/api/login" and status in (401, 429):  # the chat's sign-in takes the same token
            guard.access.auth_failure(path=path, client=client, status=status,
                                      reason="wrong" if status == 401 else "locked_out")
        if path == "/healthz" and status == 200:
            return  # the load balancer's check, every few seconds: not worth a line
        guard.access.access(method=self.command, path=path, status=status, bytes_in=self._g_reader.count,
                            bytes_out=self._g_writer.count, client=client, token=self._g_token,
                            duration_s=max(0.0, guard.clock() - started) if started else 0.0)

    def log_request(self, code: Any = "-", size: Any = "-") -> None:  # called by send_response with the status
        with contextlib.suppress(TypeError, ValueError):
            self._g_status = int(code)

    def end_headers(self) -> None:
        if not (self.path and self._is_chat()):  # the chat sets its own
            sent = b"".join(getattr(self, "_headers_buffer", [])).lower()
            if b"\r\ncache-control:" not in sent:
                self.send_header("Cache-Control", "no-store")
            if b"\r\nx-content-type-options:" not in sent:
                self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Errors of the request loop itself (a malformed or oversized head, an unknown method), in the API's JSON
        shape and with fixed texts: nothing of the request is repeated."""
        text = {400: "malformed request", 408: "the request took too long to arrive",
                411: "send the body with a Content-Length", 414: "the request line is too long",
                431: "the request's headers are too large", 501: "unsupported method",
                505: "unsupported HTTP version"}.get(code, "request refused")
        self.close_connection = True
        with contextlib.suppress(OSError):
            self._g_refuse(code, text, "invalid_request_error")

    def _g_refuse(self, status: int, message: str, code: str, retry_after: float = 0.0,
                extra: dict[str, str] | None = None) -> None:
        """An error answer in the OpenAI shape; the connection closes after it (the body may not have been read)."""
        raw = json.dumps({"error": {"message": message, "type": code, "code": code}}).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        if retry_after > 0:
            self.send_header("Retry-After", str(int(retry_after) + 1))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    # ---- what the routes call ----
    def admit_api(self) -> bool:
        """Whether this API request may proceed: the bearer token (current, or previous within its grace period),
        the lockout after wrong tokens, then the request rate and the requests in progress. Answers the request
        itself (401, 429 or 503, with ``Retry-After``) when it may not."""
        guard: ServeGuard = self.server.guard
        res = guard.authenticate(self.headers.get("Authorization"), self._g_client or self._g_peer())
        if res.status:
            guard.access.auth_failure(path=self.path, client=self._g_client or self._g_peer(), reason=res.reason,
                                      status=res.status, retry_after=res.retry_after)
            if res.status == 401:
                self._g_refuse(401, "missing or wrong bearer token", "invalid_api_key", res.retry_after,
                             {"WWW-Authenticate": "Bearer"})
            else:
                self._g_refuse(429, "too many wrong tokens: wait and try again", "too_many_attempts", res.retry_after)
            return False
        self._g_token = res.token
        status, wait, why = guard.gate.enter(res.token)
        if status:
            self._g_refuse(status, why, "rate_limit_exceeded" if status == 429 else "server_busy", wait)
            return False
        self._g_slot = res.token
        return True
