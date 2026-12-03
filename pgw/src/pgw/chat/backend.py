"""The chat server's view of the client library: :class:`SDKBackend` wraps one :class:`pgw.OpenAI` in this process.

Everything the browser asks for goes through here and nowhere else: requests go to the SDK (which masks every linear
layer's input before it leaves the process and checks every result), status comes from ``client.status()``. The
backend adds no network access of its own.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Iterator
from typing import Any, Protocol

from pgw.chat.status import error_view, mask_room, summarize
from pgw.core.cpus import available_cpus

__all__ = ["MODEL_INFO", "Backend", "ChatStream", "SDKBackend", "device_profile", "recommended_model"]

#: what the model picker shows (planning figures from docs/sdk/models.md; ``stream_disk_gb``: with
#: ``factory_weights="stream"``, which keeps no int8 weights on disk)
MODEL_INFO: dict[str, dict[str, Any]] = {
    "qwen2.5-0.5b-instruct": {"label": "Qwen2.5 0.5B", "params": "0.5B", "trips_per_token": 97, "download_gb": 1,
                              "disk_gb": 10, "stream_disk_gb": 9, "memory_gb": 8, "cpus": 4,
                              "note": "Fastest to set up; short, simple answers"},
    "qwen2.5-1.5b-instruct": {"label": "Qwen2.5 1.5B", "params": "1.5B", "trips_per_token": 113, "download_gb": 3,
                              "disk_gb": 13, "stream_disk_gb": 11, "memory_gb": 8, "cpus": 4,
                              "note": "Good default for most laptops"},
    "qwen2.5-3b-instruct": {"label": "Qwen2.5 3B", "params": "3B", "trips_per_token": 145, "download_gb": 6,
                            "disk_gb": 17, "stream_disk_gb": 14, "memory_gb": 16, "cpus": 8,
                            "note": "Better answers; Qwen research licence"},
    "qwen2.5-7b-instruct": {"label": "Qwen2.5 7B (exact)", "params": "7B", "trips_per_token": 113,
                            "download_gb": 11, "disk_gb": 26, "stream_disk_gb": 20, "memory_gb": 32, "cpus": 16,
                            "note": "Best answers, the exact original 7B; needs a strong machine"},
    # a model variant (pgw.sdk.options.MODEL_VARIANTS): listed only when this release pins it and the provider
    # serves it; the same machine figures as its base, fewer round trips per token. An opt-in (the base 7B is the
    # default since 2026-12-01: it works out of the box, the variant has a long first-use setup), below the usual
    # quality bar (docs/sdk/models.md: chat top-1 0.931, MMLU -2.2 points, ppl +3.3 %)
    "qwen2.5-7b-instruct-fast": {"label": "Qwen2.5 7B fast", "params": "7B", "trips_per_token": 49, "download_gb": 13,
                                 "disk_gb": 28, "stream_disk_gb": 28, "memory_gb": 32, "cpus": 16,
                                 "variant_of": "qwen2.5-7b-instruct",
                                 "note": "Opt-in: fewer round trips, slightly different answers than Qwen2.5 7B (93 % "
                                         "of tokens agree, MMLU -2.2 points); long first-use setup"},
}


def device_profile() -> dict[str, Any]:
    """CPUs, memory and free disk of this machine (what the model picker recommends from; never sent anywhere)."""
    cpus = available_cpus() or 1
    mem_gb = None
    with contextlib.suppress(Exception):
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return {"cpus": cpus, "memory_gb": None if mem_gb is None else round(mem_gb, 1)}


def recommended_model(profile: dict[str, Any], free_disk_gb: float | None = None,
                      served: set[str] | None = None) -> str:
    """The largest model the machine meets the planning figures for, capped at 3B (7B is opt-in); a shipped model
    variant only when ``served`` (the picker's list: what the provider serves) includes it."""
    best = "qwen2.5-0.5b-instruct"
    for m in ("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct"):
        i = MODEL_INFO[m]
        mem = profile.get("memory_gb")
        if profile.get("cpus", 1) >= i["cpus"] and (mem is None or mem >= i["memory_gb"]) and (
                free_disk_gb is None or free_disk_gb >= i["stream_disk_gb"]):
            best = m
    # a shipped 7B variant (fewer round trips, measured close to the base; pgw.sdk.options.MODEL_VARIANTS) is
    # recommended on machines that meet the 7B figures; the base 7B stays opt-in by its own name
    from pgw.sdk.options import MODEL_VARIANTS, SUPPORTED_MODELS

    for v in MODEL_VARIANTS:
        vi = MODEL_INFO.get(v)
        mem = profile.get("memory_gb")
        if v not in SUPPORTED_MODELS or served is None or v not in served or vi is None:
            continue
        if profile.get("cpus", 1) >= vi["cpus"] and (
                mem is None or mem >= vi["memory_gb"]) and (
                free_disk_gb is None or free_disk_gb >= vi["stream_disk_gb"]):
            best = v
    return best


class ChatStream(Protocol):
    """One streamed answer: iterate for text deltas; ``finish_reason`` and ``usage`` are set at the end."""

    finish_reason: str | None
    usage: dict[str, Any] | None

    def __iter__(self) -> Iterator[str]: ...

    def close(self) -> None: ...


class Backend(Protocol):
    def settings(self) -> dict[str, Any]: ...

    def models(self) -> list[dict[str, Any]]: ...

    def status(self, model: str) -> dict[str, Any]: ...

    def warmup(self, model: str) -> None: ...

    def stream(self, model: str, messages: list[dict[str, str]], params: dict[str, Any],
               conversation_id: str | None) -> ChatStream: ...

    def close(self) -> None: ...


def _bounded(params: dict[str, Any]) -> dict[str, Any]:
    """The chat's answer budget as an upper bound (``max_completion_tokens``): near the end of the model's context
    the answer ends at the window instead of the request being refused for ``prompt + max_tokens``."""
    out = dict(params)
    if "max_tokens" in out and "max_completion_tokens" not in out:
        out["max_completion_tokens"] = out.pop("max_tokens")
    return out


class _SDKStream:
    def __init__(self, it: Any):
        self._it = it
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[str]:
        for chunk in self._it:
            if getattr(chunk, "usage", None) is not None:
                u = chunk.usage
                details = getattr(u, "prompt_tokens_details", None)
                self.usage = {"prompt_tokens": getattr(u, "prompt_tokens", None),
                              "completion_tokens": getattr(u, "completion_tokens", None),
                              "cached_tokens": getattr(details, "cached_tokens", None) if details else None}
            for ch in chunk.choices or ():
                if ch.finish_reason:
                    self.finish_reason = ch.finish_reason
                text = getattr(ch.delta, "content", None)
                if text:
                    yield text

    def progress(self) -> dict[str, Any] | None:
        """The library's account of the request before its first token (``stream.progress`` of
        :mod:`pgw.sdk.client`: phase, prompt-pass rows done of total); ``None`` when it gives none."""
        p = getattr(self._it, "progress", None)
        return dict(p) if isinstance(p, dict) else None

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._it.close()


class _SDKAltStream:
    """``n`` streamed alternatives: iterate for ``(choice index, text delta)``; ``finish_reasons`` per choice."""

    def __init__(self, it: Any, n: int):
        self._it = it
        self.finish_reasons: list[str | None] = [None] * n
        self.usage: dict[str, Any] | None = None

    def __iter__(self) -> Iterator[tuple[int, str]]:
        for chunk in self._it:
            if getattr(chunk, "usage", None) is not None:
                u = chunk.usage
                self.usage = {"prompt_tokens": getattr(u, "prompt_tokens", None),
                              "completion_tokens": getattr(u, "completion_tokens", None), "cached_tokens": 0}
            for ch in chunk.choices or ():
                i = int(getattr(ch, "index", 0) or 0)
                if not 0 <= i < len(self.finish_reasons):
                    continue
                if ch.finish_reason:
                    self.finish_reasons[i] = ch.finish_reason
                text = getattr(ch.delta, "content", None)
                if text:
                    yield i, text

    @property
    def finish_reason(self) -> str | None:
        return self.finish_reasons[0]

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._it.close()


class SDKBackend:
    """The client library in this process.

    Args:
        client: A :class:`pgw.OpenAI`.
        request_overrides: Extra keyword arguments for every ``create`` call (tests).
        served_only: List only the models the key serves (an endpoint: ``pgw sdk serve``). ``pgw chat`` on a
            laptop lists every supported model, as it always did.
    """

    def __init__(self, client: Any, *, request_overrides: dict[str, Any] | None = None, served_only: bool = False):
        self.client = client
        self.served_only = served_only
        self._served: list[str] | None = None
        self._overrides = dict(request_overrides or {})
        self._mu = threading.Lock()
        self._warming: dict[str, threading.Thread] = {}
        self._warm_error: dict[str, dict[str, Any]] = {}
        self._status: tuple[float, dict[str, Any]] | None = None

    def settings(self) -> dict[str, Any]:
        o = self.client.options
        pc = getattr(o, "prefix_cache", "auto")
        return {"mask_scheme": getattr(o, "scheme", None) or getattr(o, "mask_scheme", None),
                "masked_head": str(getattr(o, "masked_head", "auto")),
                "prefix_cache": pc if isinstance(pc, str) else ("on" if pc else "off"),
                "speculation": getattr(o, "speculation", "off"),
                "schedule": getattr(o, "schedule", "standard"),
                "factory_weights": getattr(o, "factory_weights", "pack"),
                "usage_reports": bool(getattr(o, "usage_reports", True)),
                "service_url": getattr(getattr(self.client, "_key", None), "service_url", None)}

    def models(self) -> list[dict[str, Any]]:
        from pgw.sdk.options import MODEL_VARIANTS, SUPPORTED_MODELS

        if self.served_only:
            ids = self._served_models()
            if ids:
                return [{"id": m, **MODEL_INFO.get(m, {"label": m})} for m in ids]
        out = [{"id": m, **MODEL_INFO.get(m, {"label": m})} for m in SUPPORTED_MODELS if m not in MODEL_VARIANTS]
        served = self._served_variants()
        return out + [{"id": m, **MODEL_INFO.get(m, {"label": m})} for m in SUPPORTED_MODELS if m in served]

    def _served_models(self) -> list[str]:
        """The supported models the provider serves to this key, in the library's order (asked until it answers
        once; empty while the provider cannot be asked, and the picker then lists every supported model)."""
        from pgw.sdk.options import SUPPORTED_MODELS

        if self._served is None:
            with contextlib.suppress(Exception):
                got = {m.id for m in self.client.models.list().data}
                self._served = [m for m in SUPPORTED_MODELS if m in got]
        return list(self._served or [])

    def _runtime(self, model: str) -> Any:
        """The loaded model's runtime inside the client library, or ``None`` (not loaded yet, or a library
        version that keeps it elsewhere: callers fall back to estimates)."""
        engine = getattr(self.client, "_engine", None)
        handle = (getattr(engine, "models", None) or {}).get(model)
        return getattr(handle, "runtime", None)

    def token_counter(self, model: str) -> Any:
        """``count(text) -> tokens`` with the model's own tokenizer once the model is loaded, else ``None``."""
        tok = getattr(self._runtime(model), "tokenizer", None)
        hf = getattr(tok, "hf", None)
        if hf is None:
            return None
        hf.encode("probe", add_special_tokens=False)  # a tokenizer that cannot do this is not used

        def count(text: str) -> int:
            return len(hf.encode(text, add_special_tokens=False))

        return count

    def context_tokens(self, model: str) -> int | None:
        """The loaded model's context length in tokens, or ``None`` before it is loaded."""
        n = getattr(self._runtime(model), "max_context", None)
        return int(n) if isinstance(n, int) and n > 0 else None

    def mask_room(self, model: str, max_tokens: int) -> dict[str, Any] | None:
        """How long a prompt the library can protect now and at most (:func:`pgw.chat.status.mask_room`), from the
        loaded model's mask stock; ``None`` before the model is loaded or without a local mask factory."""
        try:
            models = self._raw_status().get("models")
            h = models.get(model) if isinstance(models, dict) else None
            return mask_room(h.get("mask_stock"), max_tokens) if isinstance(h, dict) else None
        except Exception:  # a budget must not fail the page: the chat then budgets by the context alone
            return None

    def prefix_reuse(self, model: str) -> bool:
        """Whether earlier turns of a conversation are reused (they then take no encryption masks again)."""
        try:
            models = self._raw_status().get("models")
            h = models.get(model) if isinstance(models, dict) else None
            return isinstance(h, dict) and isinstance(h.get("prefix_cache"), dict)
        except Exception:
            return False

    def _served_variants(self) -> set[str]:
        """Model variants the provider serves to this key (asked once; the picker lists only these)."""
        from pgw.sdk.options import MODEL_VARIANTS, SUPPORTED_MODELS

        if not any(m in MODEL_VARIANTS for m in SUPPORTED_MODELS):
            return set()
        cached = getattr(self, "_variants_served", None)
        if cached is None:
            cached = set()
            with contextlib.suppress(Exception):
                cached = {m.id for m in self.client.models.list().data} & set(MODEL_VARIANTS)
            self._variants_served = cached
        return set(cached)

    def _raw_status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._mu:
            cached = self._status
        if cached is None or now - cached[0] > 0.5:
            cached = (now, dict(self.client.status()))
            with self._mu:
                self._status = cached
        return cached[1]

    def status(self, model: str) -> dict[str, Any]:
        with self._mu:
            t = self._warming.get(model)
            warming = t is not None and t.is_alive()
            werr = self._warm_error.get(model)
        try:
            st = self._raw_status()
        except Exception as exc:  # status must not fail the page
            return {"model": model, "phase": "failed", "title": "Status unavailable", "detail": None,
                    "error": error_view(exc)}
        return summarize(st, model, warming=warming, warm_error=werr)

    def line_check(self) -> dict[str, Any]:
        """The line check (pgw.sdk.netcheck) against this client's service URL, for the chat app to display.
        Probe traffic only; the result is returned to the local page and sent nowhere."""
        from pgw.sdk.netcheck import env_base_url, line_check

        url = self.settings().get("service_url") or env_base_url()
        if not url:
            raise ValueError("no service URL")
        return line_check(str(url), seconds=3.0).as_dict()

    def warmup(self, model: str) -> None:
        """Start enrolling / downloading / connecting ``model`` in the background (idempotent)."""
        with self._mu:
            t = self._warming.get(model)
            if t is not None and t.is_alive():
                return
            self._warm_error.pop(model, None)

            def run() -> None:
                try:
                    self.client.warmup(model)
                except Exception as exc:
                    with self._mu:
                        self._warm_error[model] = error_view(exc)

            t = threading.Thread(target=run, name=f"pgw-chat-warmup-{model}", daemon=True)
            self._warming[model] = t
            t.start()

    def stream(self, model: str, messages: list[dict[str, str]], params: dict[str, Any],
               conversation_id: str | None) -> ChatStream:
        kw: dict[str, Any] = {"model": model, "messages": messages, "stream": True,
                              "stream_options": {"include_usage": True}, **_bounded(params)}
        extra = dict(self._overrides.get("extra_body") or {})
        if conversation_id:
            extra["conversation_id"] = conversation_id  # exact prefix reuse, when the prefix cache is on
        kw.update({k: v for k, v in self._overrides.items() if k != "extra_body"})
        if extra:
            kw["extra_body"] = extra
        with self._mu:
            self._warm_error.pop(model, None)
        return _SDKStream(self.client.chat.completions.create(**kw))

    def stream_alternatives(self, model: str, messages: list[dict[str, str]], params: dict[str, Any],
                            n: int) -> _SDKAltStream:
        """``n`` alternative answers decoded together (``n`` of the client library, :mod:`pgw.sdk.alternatives`).
        No conversation prefix reuse: the alternatives share the prompt among themselves instead."""
        kw: dict[str, Any] = {"model": model, "messages": messages, "stream": True, "n": int(n),
                              "stream_options": {"include_usage": True}, **_bounded(params)}
        extra = dict(self._overrides.get("extra_body") or {})
        kw.update({k: v for k, v in self._overrides.items() if k != "extra_body"})
        if extra:
            kw["extra_body"] = extra
        with self._mu:
            self._warm_error.pop(model, None)
        return _SDKAltStream(self.client.chat.completions.create(**kw), int(n))

    def close(self) -> None:
        self.client.close()
