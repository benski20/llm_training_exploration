"""What ``pgw chat`` tells the browser about the client library: a model's readiness and its errors.

:func:`summarize` turns one model of :meth:`pgw.OpenAI.status` into a small, content-free view for the UI's setup
screen and privacy indicator. :func:`error_view` maps the library's typed errors to what the UI shows. Neither ever
includes content (the library's statuses and error messages carry none by design).
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["error_view", "mask_room", "summarize", "wait_words"]

#: the share of the factory's last measured rate a forecast counts on (it may be held back for a running answer)
RATE_SHARE = 0.8


def wait_words(seconds: float | None) -> str:
    """``"under a minute"`` / ``"about 4 minutes"`` for a forecast."""
    if seconds is None:
        return "a few minutes"
    s = max(0.0, float(seconds))
    if s < 50:
        return "under a minute"
    m = round(s / 60)
    return "about a minute" if m <= 1 else f"about {m} minutes"


def mask_room(stock: Any, max_tokens: int) -> dict[str, Any] | None:
    """How long a prompt the client library can protect: every prompt token that is not reused from an earlier
    turn, and every answer token, takes one one-time encryption mask from the library's mask stock.

    ``stock``: a model's ``mask_stock`` of :meth:`pgw.OpenAI.status` (``None``, or without its figures: ``None``,
    and the chat then budgets by the model's context alone). Returns counts only::

        prompt_tokens_max   the longest prompt the stock can ever start (its capacity, less what a request needs
                            beside its prompt: two chunks, and with the default admission its max_tokens)
        prompt_tokens_now   the longest prompt that starts within the library's wait for masks: what is in stock
                            plus what the factory makes in that time (at 80 % of its last measured rate)
        ready_in_s          until prompt_tokens_now reaches prompt_tokens_max (None: now, or no rate known)
        stock_slots, capacity_slots, slots_per_s, admission, waiting ({"needed", "available"} or None)
        stream              the library streams prompt masks (``prompt_stream``): a prompt starts when the masks
                            of its first chunk are in stock and takes the rest as they are made, so the stock's
                            size is no limit (``prompt_tokens_max`` is then what the model's context allows) and
                            ``prompt_tokens_now`` is all or nothing
    """
    if not isinstance(stock, dict) or not isinstance(stock.get("capacity_slots"), int | float):
        return None
    from pgw.sdk.sizing import prompt_room

    cap = int(stock["capacity_slots"])
    adm = "overcommit" if stock.get("admission") == "overcommit" else "entitled"
    chunk = int(stock.get("chunk_slots") or 8)
    first = _num(stock.get("prompt_stream_rows")) if stock.get("prompt_stream") and adm == "overcommit" else None
    if first:  # streamed prompt masks: the first chunk and two decode chunks must be in stock, nothing more
        top = int(_num(stock.get("prompt_tokens_max")) or prompt_room(cap, adm, max_tokens, chunk))
        need = int(first) + 2 * chunk
        have = _num(stock.get("stock_slots"))
        rate = _num(stock.get("slots_per_s"))
        wait = _num(stock.get("wait_s")) or 0.0
        now, ready = top, None
        if have is not None and have + (rate * wait * RATE_SHARE if rate else 0.0) < need:
            now = 0
            ready = max(0.0, (need - have) / (rate * RATE_SHARE) - wait) if rate else None
        w = stock.get("waiting")
        return {"prompt_tokens_max": top, "prompt_tokens_now": now, "ready_in_s": ready,
                "stock_slots": None if have is None else int(have), "capacity_slots": cap,
                "slots_per_s": rate, "admission": adm, "stream": True,
                "waiting": {"needed": int(w.get("needed") or 0), "available": int(w.get("available") or 0)}
                if isinstance(w, dict) else None}
    top = prompt_room(cap, adm, max_tokens, chunk)
    beside = cap - top  # what a request needs in stock beside its prompt
    have = _num(stock.get("stock_slots"))
    rate = _num(stock.get("slots_per_s"))
    wait = _num(stock.get("wait_s")) or 0.0
    now, ready = top, None
    if have is not None:
        soon = have + (rate * wait * RATE_SHARE if rate else 0.0)
        now = int(max(0, min(top, soon - beside)))
        if now < top and rate:
            ready = max(0.0, (top + beside - have) / (rate * RATE_SHARE) - wait)
    w = stock.get("waiting")
    return {"prompt_tokens_max": int(top), "prompt_tokens_now": int(now), "ready_in_s": ready,
            "stock_slots": None if have is None else int(have), "capacity_slots": cap,
            "slots_per_s": rate, "admission": adm, "stream": False,
            "waiting": {"needed": int(w.get("needed") or 0), "available": int(w.get("available") or 0)}
            if isinstance(w, dict) else None}


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def summarize(status: dict[str, Any], model: str, *, warming: bool = False,
              warm_error: dict[str, Any] | None = None) -> dict[str, Any]:
    """One model's readiness.

    ``phase`` is one of ``idle`` (nothing started), ``starting``, ``enrolling``, ``provisioning``, ``connecting``,
    ``setup`` (first-time mask setup on this machine), ``preparing`` (waiting for the first masks), ``ready``,
    ``stalled`` (the provider is unreachable or its mask generation makes no progress), ``blocked`` (an integrity
    failure halted the model), ``failed``.
    """
    models: dict[str, Any] = status["models"] if isinstance(status.get("models"), dict) else {}
    h: dict[str, Any] = models.get(model) or {}
    out: dict[str, Any] = {
        "model": model, "phase": "idle", "title": "Not started", "detail": None, "percent": None, "eta_s": None,
        "masks_available": _num(h.get("masks_available")), "requests": int(h.get("requests") or 0),
        "verified_requests": int(h.get("verified_requests") or 0),
        "integrity_failures": int(h.get("integrity_failures") or 0),
        "last_verified_at": _num(h.get("last_integrity_check_ok_at")),
        "lane": h.get("lane"), "masked_head": bool(h.get("masked_head")),
        "prefix_cache": isinstance(h.get("prefix_cache"), dict),
        # the scheme this model's factory runs (``auto`` resolves per schedule), else the client's
        "mask_scheme": (h.get("factory") or {}).get("scheme") or status.get("mask_scheme"), "error": None,
        # the stock of one-time encryption masks: how many are ready, how many it holds, what a request waits for
        "mask_stock": None,
    }
    ms = h.get("mask_stock")
    if isinstance(ms, dict) and ms.get("capacity_slots"):
        w = ms.get("waiting")
        out["mask_stock"] = {
            "ready": _num(ms.get("stock_slots")), "capacity": _num(ms.get("capacity_slots")),
            "prompt_tokens_max": _num(ms.get("prompt_tokens_max")), "slots_per_s": _num(ms.get("slots_per_s")),
            # streamed prompt masks: a long message takes its masks as they are made (the stock is no limit)
            "stream": bool(ms.get("prompt_stream")),
            "waiting": {"needed": int(w.get("needed") or 0), "available": int(w.get("available") or 0)}
            if isinstance(w, dict) else None}
    state = h.get("state")
    def sub(d: dict[str, Any], key: str) -> dict[str, Any]:
        v = d.get(key)
        return v if isinstance(v, dict) else {}

    fac, halt, breaker = sub(h, "factory"), sub(h, "integrity_halt"), sub(h, "breaker")
    health = sub(fac, "health")

    def put(phase: str, title: str, detail: str | None = None) -> dict[str, Any]:
        out.update(phase=phase, title=title, detail=detail)
        return out

    if halt.get("halted") or breaker.get("open"):
        return put("blocked", "Paused after a failed integrity check",
                   "A result from the provider failed its check and was discarded. The model refuses traffic "
                   "until the cool-down ends; report it to the provider.")
    if not state or state == "new":
        if warm_error is not None:
            out["error"] = warm_error
            return put("failed", warm_error.get("title") or "Could not start", warm_error.get("message"))
        return put("starting", "Starting") if warming else out
    if state == "enrolling":
        return put("enrolling", "Connecting your key", "Registering this machine with the provider.")
    if state == "provisioning":
        return put("provisioning", "Downloading the public model files",
                   h.get("progress") or "Checking every file against the pinned fingerprint.")
    if state == "connecting":
        return put("connecting", "Connecting to the provider")
    if state == "failed":
        if warm_error is not None:
            out["error"] = warm_error
        return put("failed", (warm_error or {}).get("title") or "Could not start",
                   (warm_error or {}).get("message") or h.get("error") or "The model failed to start.")
    # ready: the mask factory decides whether a request can start now
    stalled = health.get("stalled")
    if stalled:
        maskgen = health.get("phase") == "maskgen_stalled"
        out["error"] = {"kind": "provider_stalled" if maskgen else "connection", "retryable": True}
        return put("stalled", "Provider is not making progress" if maskgen else "Provider unreachable",
                   str(stalled)[:400])
    setup = sub(health, "setup") or None
    if setup is not None:
        from pgw.sdk.factory import describe_setup

        out["percent"] = _num(setup.get("percent"))
        out["eta_s"] = _num(setup.get("eta_s"))
        line = describe_setup(health) or "first-time setup in progress"
        return put("setup", "First-time setup on this machine", line[0].upper() + line[1:])
    masks = out["masks_available"]
    if masks is not None and masks <= 0:
        seg = sub(health, "segment")
        if seg:
            out["eta_s"] = _num(seg.get("eta_s"))
        return put("preparing", "Preparing encryption masks", "The background mask factory is making the next "
                   "batch.")
    return put("ready", "Ready")


# (title, what the user can do) per error class; messages come from the library and contain no content
_KINDS: dict[str, tuple[str, str, bool]] = {
    "AuthenticationError": ("auth", "Your API key was refused", False),
    "PermissionDeniedError": ("permission", "This key may not use that model", False),
    "UnsupportedModelError": ("model", "Model not supported", False),
    "NotFoundError": ("model", "Model not available", False),
    "RateLimitError": ("rate_limited", "Rate limited by the provider", True),
    "NotReadyError": ("not_ready", "Not ready yet", True),
    "ProviderStalledError": ("provider_stalled", "Provider is not making progress", True),
    "APITimeoutError": ("timeout", "Timed out", True),
    "APIConnectionError": ("connection", "Provider unreachable", True),
    "IntegrityError": ("integrity", "Integrity check failed: answer discarded", False),
    "BadRequestError": ("bad_request", "Request not accepted", False),
    "InternalServerError": ("internal", "Something went wrong", True),
}


#: a NotReadyError whose message says the provider could not be reached (the wire client's transport errors)
_UNREACHABLE = re.compile(r"transport error|connecterror|connection (?:failed|refused|reset)|unreachable", re.I)


#: the library's sentences about its mask stock (older releases carry no ``details["reason"]``)
_TOO_LONG = re.compile(r"mask slots.*more than the (\d+) the\s+mask stock", re.S)
_NO_MASKS = re.compile(r"no masks in stock|not enough mask slots|mask slots in stock to start", re.I)


def _mask_words(err: Any, kind: str, msg: str) -> tuple[str, str, str, bool] | None:
    """``(kind, title, message, retryable)`` for an error that is about the stock of encryption masks, else
    ``None``. The message says what happened and what to do, in plain words, with counts only."""
    d: dict[str, Any] = err.details if isinstance(getattr(err, "details", None), dict) else {}
    reason = d.get("reason")
    sent = "Nothing of this message left this server."
    m = _TOO_LONG.search(msg)
    if reason == "mask_stock_capacity" or (kind == "bad_request" and m is not None):
        cap = d.get("stock_capacity") or (int(m.group(1)) if m else None)
        top = d.get("prompt_tokens_max") or (max(0, int(cap) - 16) if cap else None)
        size = f" of up to about {int(top):,} tokens" if top else ""
        if d.get("admission") == "overcommit":
            why = "This message, with its documents and the conversation before it, is longer than"
        else:
            why = ("This message, its documents, the conversation before it and the room kept for the answer need "
                   "more than")
        return (kind, "Too long to encrypt in one message",
                f"{why} this server can encrypt at once: every token needs a one-time encryption mask, and the "
                f"server keeps {int(cap):,} of them ready at most. Send a shorter message or a smaller document"
                f"{size}, or start a new conversation. {sent}" if cap else
                f"{why} this server can encrypt at once. Send a shorter message or a smaller document, or start a "
                f"new conversation. {sent}", False)
    if reason == "mask_stock_filling":
        need, have = d.get("needed"), d.get("available")
        now = d.get("prompt_tokens_now")
        counts = (f"This message needs {int(need):,} encryption masks and {int(have):,} are ready; "
                  if isinstance(need, int) and isinstance(have, int) else "")
        shorter = (f", or send a shorter message now (up to about {int(now):,} tokens)"
                   if isinstance(now, int) and now >= 64 else "")
        return (kind, "Encryption masks are still being prepared",
                f"{counts}the rest take {wait_words(_num(d.get('eta_s')))} to make. Try again then{shorter}. {sent}",
                True)
    if kind == "not_ready" and _NO_MASKS.search(msg) and not _UNREACHABLE.search(msg) \
            and "factory is failing" not in msg and "halted" not in msg and "disk" not in msg:
        return (kind, "Encryption masks are still being prepared",
                "The server did not have enough one-time encryption masks ready for this message in time. They are "
                f"made continuously in the background; try again in a minute or two. {sent}", True)
    return None


def error_view(exc: BaseException) -> dict[str, Any]:
    """``{"kind", "title", "message", "code", "retryable"}`` for one exception (unknown ones become ``internal``
    with a generic message: their text could carry anything)."""
    from pgw.sdk.errors import PGWAPIError, from_pgw_error

    err = exc if isinstance(exc, PGWAPIError) else from_pgw_error(exc)
    for cls in type(err).__mro__:
        if cls.__name__ in _KINDS:
            kind, title, retry = _KINDS[cls.__name__]
            break
    else:
        kind, title, retry = "internal", "Something went wrong", True
    msg = err.message if isinstance(err.message, str) else ""
    plain = _mask_words(err, kind, msg)
    if plain is not None:  # the mask stock's limits, in the user's words (never the library's raw sentence)
        kind, title, msg, retry = plain
        return {"kind": kind, "title": title, "message": msg[:600], "code": str(err.code), "retryable": retry}
    if kind == "not_ready" and _UNREACHABLE.search(msg):
        # the library reports a provider it cannot reach as "unavailable" (NotReadyError): not a local setup state
        kind, title, retry = _KINDS["APIConnectionError"]
    if kind == "integrity":
        msg = ("A result from the provider failed its integrity check, so it was discarded and nothing unverified "
               "was shown. The model pauses until the cool-down ends. Treat this as a security event and report "
               "it to the provider." + (f" ({msg})" if msg else ""))
    elif kind == "auth":  # the provider's own words ("invalid bearer token") do not say what to do
        msg = ("The key is wrong, revoked or expired. Set a new key in PGW_API_KEY and restart pgw chat; your "
               "conversations are kept." + (f" ({msg})" if msg else ""))
    return {"kind": kind, "title": title, "message": msg[:600], "code": str(err.code),
            "retryable": retry}
