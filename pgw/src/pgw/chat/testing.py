"""A fake backend for tests, demos and screenshots: canned streamed answers, no model, no provider.

Used by ``pgw chat --demo`` (the page then shows a "demo: canned answers" banner) and by the tests. Special
messages drive the states the UI must show: ``/error <kind>`` raises the library's typed error of that kind
(``integrity``, ``stalled``, ``connection``, ``not_ready``, ``auth``), ``/slow`` streams slowly (for the stop button
and slow-link behaviour), ``/long`` streams a long markdown answer. Alternatives (``n``) stream canned variants
interleaved; the line check returns a canned report (no probe traffic).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

from pgw.chat.backend import MODEL_INFO

__all__ = ["FakeBackend"]

CANNED = ("Here is a short answer, streamed word by word.\n\n"
          "* Every linear layer ran on **masked** data on the GPU.\n"
          "* Every result was checked on this computer before use.\n\n"
          "```python\nprint('hello from a canned answer')\n```\n")

LONG = ("## Masking, in brief\n\nA one-time pad hides each activation: the provider computes on `x + r` and this "
        "computer removes `W r` afterwards.\n\n1. Draw a fresh mask.\n2. Send the masked row.\n3. Check the result "
        "with Freivalds' test.\n\n> Nothing in plaintext leaves this computer.\n\n| step | where |\n|---|---|\n"
        "| mask | this computer |\n| matrix product | GPU |\n| check | this computer |\n")


#: steps a pretend prompt pass takes (``/read`` and messages with long documents)
READ_STEPS = 10


class _Stream:
    def __init__(self, text: str, delay: float, exc: BaseException | None, read_rows: int = 0):
        self._text, self._delay, self._exc = text, delay, exc
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.closed = threading.Event()
        # a pretend prompt pass of this many rows before the first word (as the library's stream.progress)
        self._read = int(read_rows)
        self._progress: dict[str, Any] = {"phase": "queued"}

    def progress(self) -> dict[str, Any]:
        return dict(self._progress)

    def __iter__(self) -> Iterator[str]:
        if self._exc is not None:
            time.sleep(self._delay)
            raise self._exc
        if self._read:
            self._progress.update(phase="prompt", prompt_rows=self._read, prompt_rows_done=0, cached_tokens=0)
            for step in range(1, READ_STEPS + 1):
                if self.closed.wait(self._delay):
                    return
                self._progress["prompt_rows_done"] = self._read * step // READ_STEPS
        self._progress["phase"] = "answer"
        words = self._text.split(" ")
        for i, w in enumerate(words):
            if self.closed.wait(self._delay):
                return
            yield w + (" " if i < len(words) - 1 else "")
        self.finish_reason = "stop"
        self.usage = {"prompt_tokens": 20, "completion_tokens": len(words), "cached_tokens": 0}

    def close(self) -> None:
        self.closed.set()


VARIANTS = (
    "Here is one way to put it: every linear layer runs on **masked** numbers, and every result is checked here.",
    "Another take: the GPU only ever sees one-time-padded rows; this computer removes the pads and verifies.",
    "In short: plaintext stays on this computer, the provider computes on noise, and Freivalds' test checks it.",
    "Put simply: masks hide the inputs, a cheap random check catches a wrong answer, nothing leaves in clear.",
)

LINE_REPORT: dict[str, Any] = {
    "host": "gpu.example.com", "port": 443, "interface": "wifi", "idle_rtt_ms": 18.4, "loaded_down_rtt_ms": 61.0,
    "loaded_up_rtt_ms": 95.2, "down_mbit": 412.0, "up_mbit": 38.5, "grade": "D", "probe_endpoint": True,
    "advice": ["Bufferbloat: your RTT rises by 77 ms under load. Enable SQM / smart queue management on your router "
               "(fq_codel or cake), or avoid big uploads while chatting.",
               "You are on Wi-Fi: a cable to the router usually cuts a few ms of RTT and most of the jitter.",
               "Upload is 38 Mbit/s: answers stream faster with a faster uplink (each token sends a few MB up)."],
    "model_tok_s": 0.31,
}


class _AltStream:
    def __init__(self, texts: list[str], delay: float, exc: BaseException | None):
        self._texts, self._delay, self._exc = texts, delay, exc
        self.finish_reasons: list[str | None] = [None] * len(texts)
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.closed = threading.Event()

    def __iter__(self) -> Iterator[tuple[int, str]]:
        if self._exc is not None:
            time.sleep(self._delay)
            raise self._exc
        words = [t.split(" ") for t in self._texts]
        for step in range(max(len(w) for w in words)):  # one pass: one word of every variant still running
            if self.closed.wait(self._delay):
                return
            for i, w in enumerate(words):
                if step < len(w):
                    yield i, w[step] + (" " if step < len(w) - 1 else "")
                    if step == len(w) - 1:
                        self.finish_reasons[i] = "stop"
        self.finish_reason = self.finish_reasons[0]
        self.usage = {"prompt_tokens": 20, "completion_tokens": sum(len(w) for w in words), "cached_tokens": 0}

    def close(self) -> None:
        self.closed.set()


def _error(kind: str) -> BaseException:
    from pgw.sdk import errors as E

    return {"integrity": E.IntegrityError("result failed its Freivalds check"),
            "stalled": E.ProviderStalledError("the provider's mask generation made no progress for 31s"),
            "connection": E.APIConnectionError("connection failed (ConnectError)"),
            "not_ready": E.NotReadyError("no masks in stock after 120s"),
            "auth": E.AuthenticationError("invalid, revoked or expired SDK key")}.get(
        kind, E.InternalServerError("internal error (RuntimeError)"))


class FakeBackend:
    def __init__(self, *, delay: float = 0.02, phase: str = "ready"):
        self.delay = delay
        self.phase = phase
        self.requests: list[dict[str, Any]] = []
        self.verified = 0
        self.streams: list[Any] = []
        self.warmed: list[str] = []
        self.line_checks = 0
        self.last_messages: list[dict[str, str]] = []
        #: the context length this pretend model has (tests of the document budget change it)
        self.context = 32768
        #: the pretend library's ``mask_stock`` (``None``: no figures, as before the model is loaded)
        self.mask_stock: dict[str, Any] | None = None
        self.reuse = False
        #: rows of the pretend prompt pass of a message that starts with ``/read`` (its progress is shown)
        self.read_rows = 6000

    def mask_room(self, model: str, max_tokens: int) -> dict[str, Any] | None:
        from pgw.chat.status import mask_room

        return mask_room(self.mask_stock, max_tokens)

    def prefix_reuse(self, model: str) -> bool:
        return self.reuse

    def context_tokens(self, model: str) -> int | None:
        return self.context

    def settings(self) -> dict[str, Any]:
        return {"mask_scheme": "pks-v3", "masked_head": "auto", "prefix_cache": "auto", "speculation": "off",
                "factory_weights": "stream", "usage_reports": True, "service_url": "https://gpu.example.com"}

    def models(self) -> list[dict[str, Any]]:
        from pgw.sdk.options import SUPPORTED_MODELS

        return [{"id": m, **MODEL_INFO.get(m, {"label": m})} for m in SUPPORTED_MODELS]

    def status(self, model: str) -> dict[str, Any]:
        titles = {"ready": "Ready", "setup": "First-time setup on this machine", "stalled": "Provider unreachable",
                  "provisioning": "Downloading the public model files"}
        setup = self.phase == "setup"
        return {"model": model, "phase": self.phase, "title": titles.get(self.phase, self.phase),
                "detail": "Building the one-time pks-v3 hint, 42% done (about 6 min left), then the first mask "
                          "segment" if setup else None,
                "percent": 42.0 if setup else None, "eta_s": 360 if setup else None,
                "masks_available": 5000.0, "requests": self.verified, "verified_requests": self.verified,
                "integrity_failures": 0, "last_verified_at": time.time() if self.verified else None,
                "lane": "open", "masked_head": True, "prefix_cache": False, "mask_scheme": "pks-v3", "error": None}

    def warmup(self, model: str) -> None:
        self.warmed.append(model)

    def stream(self, model: str, messages: list[dict[str, str]], params: dict[str, Any],
               conversation_id: str | None) -> _Stream:
        self.requests.append({"model": model, "n_messages": len(messages), "params": dict(params),
                              "conversation_id": conversation_id})
        self.last_messages = [dict(m) for m in messages]  # tests look at what the model was given
        # the user's own words come last in a message that carries documents
        last = messages[-1]["content"].strip().rsplit("\n\n", 1)[-1].strip()
        exc, delay, text = None, self.delay, CANNED
        if last.startswith("/error"):
            exc = _error(last.split(" ", 1)[1].strip() if " " in last else "")
        elif last.startswith("/slow"):
            delay = max(delay, 0.4)
        elif last.startswith("/long"):
            text = LONG
        read = self.read_rows if last.startswith("/read") else 0
        if read:  # ten steps: about 4 s in the demo, half a second in tests
            delay = max(delay * 20, 0.05)
        st = _Stream(text, delay, exc, read)
        self.streams.append(st)
        if exc is None:
            self.verified += 1
        return st

    def stream_alternatives(self, model: str, messages: list[dict[str, str]], params: dict[str, Any],
                            n: int) -> _AltStream:
        self.requests.append({"model": model, "n_messages": len(messages), "params": dict(params),
                              "conversation_id": None, "n": n})
        last = messages[-1]["content"].strip()
        exc = _error(last.split(" ", 1)[1].strip() if " " in last else "") if last.startswith("/error") else None
        delay = max(self.delay, 0.4) if last.startswith("/slow") else self.delay
        st = _AltStream([VARIANTS[i % len(VARIANTS)] for i in range(n)], delay, exc)
        self.streams.append(st)
        if exc is None:
            self.verified += 1
        return st

    def line_check(self) -> dict[str, Any]:
        """A canned report (demo mode sends no probe traffic)."""
        self.line_checks += 1
        time.sleep(min(self.delay * 10, 0.5))
        return dict(LINE_REPORT, advice=list(LINE_REPORT["advice"]))

    def close(self) -> None:
        return None
