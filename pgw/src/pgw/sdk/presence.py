"""An endpoint tells the service where its chat is (``POST /pgw/v1/sdk/endpoint``), for the platform's Chat page.

``pgw sdk serve`` with PGW Chat and a public address (``--public-url``) sends one small record when it starts and
every minute after: the endpoint's name, the address of its chat, the model it serves and how far its start-up is
(``starting``, ``setup`` with a share done when one is known, ``ready``). At shutdown it says that it is gone. The
platform's Chat page lists an organisation's endpoints from these records, so nobody has to paste an address.

The record is everything the service learns here: an address and a state. Never the endpoint's access token, the
API key (the request is authenticated like every other call of the session, with its service token and client
certificate), or anything of a conversation. :func:`build_record` is the allow-list; the service parses by the
same one (``pgw.service.accounts.Accounts.record_endpoint``).

Registering never delays or fails the endpoint: errors are logged at debug level and tried again at the next
beat, and a provider without the route (404) turns it off. ``--no-register`` (``PGW_SERVE_REGISTER=0``) turns it
off entirely; the Chat page's "Another address" then opens the chat from an address typed there.
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

__all__ = ["ENDPOINT_PATH", "Presence", "build_record", "chat_address"]

log = logging.getLogger(__name__)

ENDPOINT_PATH = "/pgw/v1/sdk/endpoint"
STATES = ("starting", "setup", "ready")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_PATH_RE = re.compile(r"^[A-Za-z0-9._~/-]{0,100}$")


def chat_address(public_url: str) -> str:
    """The address of the chat for a public address of the endpoint: ``https://host[:port]`` (also given as its
    ``/v1`` or ``/chat/`` address) becomes ``https://host[:port]/chat/``.

    Raises:
        ValueError: not an http(s) address, or one with a user name, a query or a fragment.
    """
    text = (public_url or "").strip()
    u = urlsplit(text)
    if u.scheme not in ("https", "http") or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("the public address must look like https://host[:port] (no user, query or fragment)")
    path = u.path.rstrip("/")
    for tail in ("/chat", "/v1"):
        if path.endswith(tail):
            path = path[: -len(tail)]
    if not _PATH_RE.match(path) or ".." in path or "//" in path:
        raise ValueError("the public address has a path this endpoint cannot be reached under")
    return f"{u.scheme}://{u.netloc.lower()}{path}/chat/"


def endpoint_name(raw: str | None, fallback: str = "endpoint") -> str:
    """A name the service takes (letters, digits, ``._-``, at most 64): ``raw`` cleaned, else ``fallback``."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", (raw or "").strip()).strip("-._")[:64]
    return name if _NAME_RE.match(name) else fallback


def build_record(*, name: str, chat_url: str, model: str | None, status: str,
                 progress: float | None = None) -> dict[str, Any]:
    """The whole record: the endpoint's name (also its id), the chat's address, the model, the state."""
    p = None
    if status == "setup" and isinstance(progress, int | float) and not isinstance(progress, bool):
        p = round(min(1.0, max(0.0, float(progress))), 3)
    return {"id": name, "name": name, "chat_url": chat_url, "model": model,
            "status": status if status in STATES else "starting", "progress": p}


class Presence:
    """Sends the endpoint's record from a daemon thread.

    Args:
        session: Returns the client's current :class:`pgw.sdk.session.Session` (``None`` until it is enrolled).
        name, chat_url, model: What the record says (``chat_url`` from :func:`chat_address`).
        state: ``() -> (status, progress)``; called at every beat.
        interval_s: Seconds between beats once the endpoint is ready (5 s while it starts, so that the Chat page
            follows the start-up).
    """

    def __init__(self, session: Callable[[], Any], *, name: str, chat_url: str, model: str | None,
                 state: Callable[[], tuple[str, float | None]], interval_s: float = 60.0):
        self._session = session
        self.name, self.chat_url, self.model = name, chat_url, model
        self._state = state
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.enabled = True
        self.sent = 0
        self.last_error: str | None = None

    def start(self) -> Presence:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="pgw-sdk-presence", daemon=True)
            self._thread.start()
        return self

    def kick(self) -> None:
        """Send now (the state changed)."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set() and self.enabled:
            status = "starting"
            with contextlib.suppress(Exception):
                status = self.beat()
            self._wake.wait(self.interval_s if status == "ready" else min(self.interval_s, 6.0))
            self._wake.clear()

    def beat(self, timeout_s: float = 10.0) -> str:
        """Send one record (blocking); returns the state it carried."""
        try:
            status, progress = self._state()
        except Exception:
            status, progress = "starting", None
        rec = build_record(name=self.name, chat_url=self.chat_url, model=self.model, status=status,
                           progress=progress)
        self._post(rec, timeout_s)
        return str(rec["status"])

    def _post(self, body: dict[str, Any], timeout_s: float) -> bool:
        s = self._session()
        if s is None or not self.enabled:
            return False
        try:
            with s.http_client(timeout_s=timeout_s) as h:
                r = h.post(ENDPOINT_PATH, json=body)
        except Exception as exc:  # unreachable: the next beat tries again
            self.last_error = type(exc).__name__
            log.debug("endpoint registration not sent (%s)", self.last_error)
            return False
        if r.status_code == 404:
            log.info("the provider does not take endpoint registrations; the platform's Chat page will not list "
                     "this endpoint")
            self.enabled = False
            return False
        if r.status_code >= 400:
            self.last_error = f"http {r.status_code}"
            return False
        self.sent += 1
        self.last_error = None
        return True

    def close(self, timeout_s: float = 3.0) -> None:
        """Stop the thread and tell the service that this endpoint is gone (best effort)."""
        self._stop.set()
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None:
            t.join(timeout=timeout_s)
        if self.sent:
            with contextlib.suppress(Exception):
                self._post({"id": self.name, "gone": True}, timeout_s)
