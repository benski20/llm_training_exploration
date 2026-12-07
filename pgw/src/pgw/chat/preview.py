"""Public preview mode of PGW Chat on ``pgw sdk serve`` (``--chat-preview``, ``PGW_CHAT_PREVIEW=1``; off by default).

A preview is one link that anyone may open to try the system with no setup. Two things differ from an endpoint in a
customer's own account, and this module holds both:

* **The client runs on the operator's server, and every visitor signs in with the same access token.** So the
  chat's one shared store would show visitors each other's conversations. In preview mode every signed-in browser
  session (:class:`pgw.chat.auth.Session`) has a :class:`Space` of its own: its conversations and its documents,
  in this process's memory only, never written to disk. The space hangs on the session object, so it is gone when
  the session is (sign-out, expiry, eviction, a restart). A request only ever looks into the space of its own
  session: another session's conversation or document id is an unknown id (404).
* **Anyone can send work.** :class:`PreviewLimits` caps the answer length, the prompt length, the requests per
  minute of one client address, the answers in progress, and the memory the spaces may take (per session and in
  all; the sessions idle longest are ended first). :class:`PreviewGates` counts requests with the port's own
  :class:`pgw.sdk.serve_guard.RequestGate`, keyed by the caller's address as the front door reports it.

Nothing here touches what the provider sees: the client library, its masks and its checks are the same. What a
preview cannot do is hide a visitor's text from whoever runs the preview's client server, and the page says so.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from pgw.chat.auth import Session, Sessions
from pgw.chat.documents import MemoryDocuments
from pgw.chat.store import MemoryStore
from pgw.sdk.serve_guard import RequestGate, ServeLimits, _bucket

__all__ = ["ENV", "PreviewGates", "PreviewLimits", "Space", "Spaces", "preview_from_env"]

#: the switch in the environment (``1`` / ``true`` / ``yes`` / ``on``)
ENV = "PGW_CHAT_PREVIEW"
_TRUE = frozenset({"1", "true", "yes", "on"})
_MB = 1 << 20


@dataclass(frozen=True)
class PreviewLimits:
    """The fair-use limits of a public preview. Every field is ``PGW_CHAT_PREVIEW_<NAME>`` in the environment; 0
    turns a rate or an in-progress limit off (the sizes and lifetimes must be positive)."""

    #: the longest answer, tokens (a request that asks for more gets this many)
    max_tokens: int = 512
    #: the longest prompt, tokens: the conversation so far, the message and what is used of its documents
    prompt_tokens: int = 4000
    #: chat requests per minute from one client address
    rate_per_min: int = 6
    #: file uploads per minute from one client address
    uploads_per_min: int = 12
    #: sign-ins (new browser sessions) per minute from one client address
    sign_ins_per_min: int = 10
    #: answers in progress over all visitors
    max_answers: int = 4
    #: answers in progress from one client address
    max_answers_per_client: int = 2
    #: browser sessions kept at once (the ones idle longest make room)
    max_sessions: int = 500
    #: conversations one browser session may hold
    max_conversations: int = 20
    #: megabytes of conversations and document text one browser session may hold
    session_mb: float = 4.0
    #: megabytes over all sessions (the sessions idle longest are ended first)
    total_mb: float = 512.0
    #: megabytes of one uploaded file
    upload_mb: float = 5.0
    #: minutes without use after which a session, and with it its conversations, ends
    session_idle_min: float = 120.0
    #: minutes after sign-in at which every session ends
    session_max_age_min: float = 720.0

    def __post_init__(self) -> None:
        for f in fields(self):
            if getattr(self, f.name) < 0:
                raise ValueError(f"{f.name} must not be negative")
        if min(self.max_tokens, self.prompt_tokens, self.max_sessions, self.max_conversations, self.session_mb,
               self.total_mb, self.upload_mb, self.session_idle_min, self.session_max_age_min) <= 0:
            raise ValueError("the preview's sizes and lifetimes must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, **overrides: Any) -> PreviewLimits:
        """The limits from ``PGW_CHAT_PREVIEW_*`` (``env``: default the process environment); ``overrides`` that
        are not ``None`` win."""
        env = os.environ if env is None else env
        vals: dict[str, Any] = {}
        for f in fields(cls):
            name = f"{ENV}_{f.name.upper()}"
            raw = (env.get(name) or "").strip()
            given = overrides.get(f.name)
            if given is not None:
                vals[f.name] = given
            elif raw:
                try:
                    vals[f.name] = int(raw) if isinstance(f.default, int) else float(raw)
                except ValueError:
                    raise ValueError(f"{name} is not a number") from None
        return cls(**vals)

    @property
    def session_bytes(self) -> int:
        return int(self.session_mb * _MB)

    @property
    def total_bytes(self) -> int:
        return int(self.total_mb * _MB)

    @property
    def upload_bytes(self) -> int:
        return int(self.upload_mb * _MB)


def preview_from_env(flag: bool | None = None, env: Mapping[str, str] | None = None) -> PreviewLimits | None:
    """The preview's limits when preview mode is on (``flag``, else :data:`ENV` in the environment), else ``None``."""
    env = os.environ if env is None else env
    on = flag if flag is not None else (env.get(ENV) or "").strip().lower() in _TRUE
    return PreviewLimits.from_env(env) if on else None


# ---- one session's conversations and documents ------------------------------------------------------------------
class _SizedStore(MemoryStore):
    """A :class:`MemoryStore` that knows how many bytes (of JSON) it holds."""

    def __init__(self) -> None:
        super().__init__()
        self._sizes: dict[str, int] = {}

    def _save(self, conv: dict[str, Any]) -> None:
        super()._save(conv)
        self._sizes[conv["id"]] = len(json.dumps(conv))

    def _remove(self, cid: str) -> bool:
        self._sizes.pop(cid, None)
        return super()._remove(cid)

    def size(self) -> int:
        with self._mu:
            return sum(self._sizes.values())

    def count(self) -> int:
        with self._mu:
            return len(self._convs)


class _SizedDocuments(MemoryDocuments):
    """:class:`MemoryDocuments` that knows how many bytes (of JSON) it holds."""

    def __init__(self) -> None:
        super().__init__()
        self._sizes: dict[str, int] = {}

    def _save(self, doc: dict[str, Any]) -> None:
        super()._save(doc)
        self._sizes[doc["id"]] = len(json.dumps(doc))

    def _remove(self, did: str) -> bool:
        self._sizes.pop(did, None)
        return super()._remove(did)

    def size(self) -> int:
        with self._mu:
            return sum(self._sizes.values())


class Space:
    """What one browser session of a preview owns: its conversations and its documents, in memory only. It has the
    two attributes a request reads from the app otherwise (``store``, ``documents``)."""

    def __init__(self) -> None:
        self.store = _SizedStore()
        self.documents = _SizedDocuments()

    def size(self) -> int:
        """Bytes of JSON this session holds (conversations and the text of its documents)."""
        return self.store.size() + self.documents.size()


def document_bytes(doc: dict[str, Any]) -> int:
    """What a document record will count for once it is stored."""
    return len(json.dumps(doc))


class Spaces:
    """The spaces of a preview's sessions and their bounds.

    A space is created the first time its session needs one and is kept on the session object itself
    (``Session.space``): there is no table from session ids to data that could be read with another id, and a
    session that ends takes its space with it.
    """

    def __init__(self, sessions: Sessions, limits: PreviewLimits):
        self.sessions, self.limits = sessions, limits
        self._mu = threading.Lock()

    def of(self, sess: Session) -> Space:
        with self._mu:
            if not isinstance(sess.space, Space):
                sess.space = Space()
            return sess.space

    def total(self) -> int:
        """Bytes held over all live sessions (ended ones are swept first)."""
        return sum(s.space.size() for s in self.sessions.live() if isinstance(s.space, Space))

    def room(self, sess: Session, need: int) -> bool:
        """Whether ``sess`` may store ``need`` more bytes. Within the session's own limit the answer is yes, and
        room is made for it under the overall limit by ending the sessions that have been idle longest (never
        ``sess`` itself)."""
        if self.of(sess).size() + need > self.limits.session_bytes:
            return False
        over = self.total() + need - self.limits.total_bytes
        if over > 0:
            for other in sorted(self.sessions.live(), key=lambda s: s.seen):
                if over <= 0:
                    break
                if other.id == sess.id or not isinstance(other.space, Space):
                    continue
                over -= other.space.size()
                self.sessions.drop(other.id)
        return True


# ---- requests per client address ----------------------------------------------------------------------------------
class PreviewGates:
    """Requests per minute and answers in progress, per client address: three of the port's own
    :class:`RequestGate`, keyed by the caller's address (an IPv6 caller by its /64) instead of by token."""

    #: what a visitor reads when every answer slot is taken (there is no queue: the page says to try again)
    BUSY = "This preview is busy: every answer slot is in use. Try again in a moment."

    def __init__(self, limits: PreviewLimits, clock: Callable[[], float] | None = None):
        import time

        clock = clock or time.monotonic
        self.limits = limits

        def gate(rate: int, per_client: int = 0, total: int = 0) -> RequestGate:
            return RequestGate(ServeLimits(rate_per_min=rate, rate_total_per_min=0, max_requests=per_client,
                                           max_requests_total=total), clock)

        self._gates = {"chat": gate(limits.rate_per_min, limits.max_answers_per_client, limits.max_answers),
                       "documents": gate(limits.uploads_per_min),
                       "login": gate(limits.sign_ins_per_min)}

    def enter(self, kind: str, client: str) -> tuple[int, float, str, str]:
        """``(0, 0, "", "")`` and a place taken (give it back with :meth:`leave`), else ``(status, seconds to
        wait, error code, words for the visitor)``."""
        status, wait, why = self._gates[kind].enter(_bucket(client))
        if not status:
            return 0, 0.0, "", ""
        if status == 503:
            return 503, wait, "preview_busy", self.BUSY
        if "in progress" in why:
            return 429, wait, "rate_limited", ("This preview answers "
                                               f"{self.limits.max_answers_per_client} message(s) at a time per "
                                               "visitor: wait for the answer that is being written.")
        n = {"chat": self.limits.rate_per_min, "documents": self.limits.uploads_per_min,
             "login": self.limits.sign_ins_per_min}[kind]
        what = {"chat": "messages", "documents": "files", "login": "sign-ins"}[kind]
        return 429, wait, "rate_limited", (f"This preview takes {n} {what} per minute from one visitor: try again "
                                           f"in {int(wait) + 1} seconds.")

    def leave(self, kind: str, client: str) -> None:
        self._gates[kind].leave(_bucket(client))

    def in_progress(self) -> int:
        return self._gates["chat"].in_progress()
