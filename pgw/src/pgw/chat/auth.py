"""Sign-in of the chat when it is served on a customer's endpoint (``pgw sdk serve``, under ``/chat``).

``pgw chat`` on a laptop hands its browser a per-launch token in the URL fragment. An endpoint is opened by people on
other machines of the customer's network, so it has a sign-in step instead: the user enters the endpoint's access
token (the one ``--token-file`` holds, the same one the OpenAI-compatible API takes as bearer) once; the server
answers with a session cookie and the page never keeps the token.

* The cookie is ``HttpOnly`` (page scripts cannot read it), ``SameSite=Strict`` (no other site's request carries
  it), limited to the chat's path and marked ``Secure`` whenever the page was loaded over TLS.
* A session is 256 random bits, kept in this process's memory only (a restart signs everyone out), with an idle and
  an absolute lifetime. Each session has its own CSRF token, which state-changing calls must send in a header.
* Wrong tokens are rate limited per client address and overall (:class:`RateLimiter`; on ``pgw sdk serve`` the
  port's own lockout counts them instead, the same one that counts wrong bearer tokens of the API).
* A session remembers which token it was opened with (:func:`pgw.sdk.serve_guard.token_id`, never the token), so
  that it can end when that token does.

Nothing here is specific to HTTP: :mod:`pgw.chat.server` does the header work.
"""

from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

__all__ = ["COOKIE", "RateLimiter", "Session", "Sessions", "token_matches"]

#: the session cookie's name
COOKIE = "pgw_chat_session"


def token_matches(given: object, want: str) -> bool:
    """Constant-time comparison of a presented secret with the expected one (never true for an empty one)."""
    if not isinstance(given, str) or not given or not want:
        return False
    return hmac.compare_digest(given.encode("utf-8", "replace"), want.encode("utf-8"))


class RateLimiter:
    """At most ``attempts`` failures per ``window_s`` for one key, and ``total`` for all keys together.

    Only failures are counted (:meth:`fail`); :meth:`blocked` says how many seconds a key has to wait, 0 when it
    may try. The per-key table is bounded: beyond ``max_keys`` the oldest keys are forgotten.
    """

    def __init__(self, attempts: int = 8, window_s: float = 300.0, *, total: int = 200, max_keys: int = 4096,
                 clock: Callable[[], float] = time.monotonic):
        self.attempts, self.window_s, self.total, self.max_keys, self.clock = attempts, window_s, total, max_keys, clock
        self._mu = threading.Lock()
        self._by_key: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()

    def _trim(self, q: deque[float], now: float) -> None:
        while q and now - q[0] > self.window_s:
            q.popleft()

    def blocked(self, key: str) -> float:
        now = self.clock()
        with self._mu:
            self._trim(self._all, now)
            if len(self._all) >= self.total:
                return max(1.0, self.window_s - (now - self._all[0]))
            q = self._by_key.get(key)
            if q is None:
                return 0.0
            self._trim(q, now)
            if not q:
                del self._by_key[key]
                return 0.0
            return max(1.0, self.window_s - (now - q[0])) if len(q) >= self.attempts else 0.0

    def fail(self, key: str) -> None:
        now = self.clock()
        with self._mu:
            self._all.append(now)
            q = self._by_key.setdefault(key, deque())
            q.append(now)
            while len(self._by_key) > self.max_keys:
                self._by_key.pop(next(iter(self._by_key)))


@dataclass
class Session:
    id: str
    csrf: str
    created: float
    seen: float
    #: a name of the access token this session was opened with (a hash prefix; ``"-"``: the app has one fixed token)
    token: str = "-"  # noqa: S105 - "-" is "no rotation", not a secret
    #: what belongs to this session alone and ends with it (a public preview keeps the session's conversations and
    #: documents here, :mod:`pgw.chat.preview`); ``None`` otherwise
    space: Any = field(default=None, repr=False, compare=False)


class Sessions:
    """Signed-in browsers, in memory. ``idle_s``: a session unused for this long ends; ``max_age_s``: every session
    ends this long after sign-in."""

    def __init__(self, *, idle_s: float = 12 * 3600.0, max_age_s: float = 7 * 86400.0, max_sessions: int = 512,
                 clock: Callable[[], float] = time.monotonic):
        self.idle_s, self.max_age_s, self.max_sessions, self.clock = idle_s, max_age_s, max_sessions, clock
        self._mu = threading.Lock()
        self._s: dict[str, Session] = {}

    def _alive(self, s: Session, now: float) -> bool:
        return now - s.seen <= self.idle_s and now - s.created <= self.max_age_s

    def create(self, token: str = "-") -> Session:  # noqa: S107 - "-" is "no rotation", not a secret
        now = self.clock()
        s = Session(secrets.token_urlsafe(32), secrets.token_urlsafe(32), now, now, token)
        with self._mu:
            for k in [k for k, v in self._s.items() if not self._alive(v, now)]:
                del self._s[k]
            while len(self._s) >= self.max_sessions:  # the least recently used sessions make room
                del self._s[min(self._s, key=lambda k: self._s[k].seen)]
            self._s[s.id] = s
        return s

    def get(self, sid: str | None) -> Session | None:
        """The live session with this id (and mark it used). The lookup is by dictionary key: the id is 256 random
        bits, so its timing tells an attacker nothing useful."""
        if not sid:
            return None
        now = self.clock()
        with self._mu:
            s = self._s.get(sid)
            if s is None:
                return None
            if not self._alive(s, now):
                del self._s[sid]
                return None
            s.seen = now
            return s

    def live(self) -> list[Session]:
        """Every live session (the ended ones are forgotten first)."""
        now = self.clock()
        with self._mu:
            for k in [k for k, v in self._s.items() if not self._alive(v, now)]:
                del self._s[k]
            return list(self._s.values())

    def drop(self, sid: str | None) -> None:
        with self._mu:
            self._s.pop(sid or "", None)

    def drop_all(self) -> None:
        with self._mu:
            self._s.clear()

    def keep_tokens(self, valid: frozenset[str]) -> int:
        """End every session that was opened with a token whose name is not in ``valid``; how many ended."""
        with self._mu:
            gone = [k for k, v in self._s.items() if v.token not in valid]
            for k in gone:
                del self._s[k]
        return len(gone)

    def __len__(self) -> int:
        with self._mu:
            return len(self._s)
