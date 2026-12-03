"""Readiness and error views of ``pgw chat`` (content-free mapping of ``client.status()`` and the SDK's errors)."""

from __future__ import annotations

from typing import Any

from pgw.chat.backend import recommended_model
from pgw.chat.status import error_view, mask_room, summarize, wait_words
from pgw.sdk import errors as E

M = "qwen2.5-0.5b-instruct"


def _st(**h: object) -> dict[str, object]:
    return {"mask_scheme": "pks-v3", "models": {M: h}}


def test_phases() -> None:
    assert summarize({"models": {}}, M)["phase"] == "idle"
    assert summarize({"models": {}}, M, warming=True)["phase"] == "starting"
    assert summarize(_st(state="enrolling"), M)["phase"] == "enrolling"
    p = summarize(_st(state="provisioning", progress="artifacts 12/100 MB"), M)
    assert p["phase"] == "provisioning" and p["detail"] == "artifacts 12/100 MB"
    assert summarize(_st(state="connecting"), M)["phase"] == "connecting"
    s = summarize(_st(state="ready", masks_available=0, factory={"health": {
        "phase": "hint_build", "setup": {"stage": "hint", "percent": 45.0, "eta_s": 540}}}), M)
    assert s["phase"] == "setup" and s["percent"] == 45.0 and s["eta_s"] == 540 and "45%" in s["detail"]
    assert summarize(_st(state="ready", masks_available=0, factory={"health": {"phase": "producing"}}), M)[
        "phase"] == "preparing"
    r = summarize(_st(state="ready", masks_available=900, verified_requests=3, requests=3, lane="open"), M)
    assert r["phase"] == "ready" and r["verified_requests"] == 3 and r["masks_available"] == 900


def test_stalled_provider_and_integrity_block() -> None:
    s = summarize(_st(state="ready", factory={"health": {"phase": "maskgen_stalled", "stalled": "no progress 31s"}}),
                  M)
    assert s["phase"] == "stalled" and s["error"]["kind"] == "provider_stalled"
    s = summarize(_st(state="ready", factory={"health": {"phase": "waiting_for_provider",
                                                         "stalled": "not answered for 130s"}}), M)
    assert s["phase"] == "stalled" and s["error"]["kind"] == "connection"
    assert summarize(_st(state="ready", integrity_halt={"halted": True}), M)["phase"] == "blocked"
    assert summarize(_st(state="ready", breaker={"open": True}), M)["phase"] == "blocked"


def test_failed_start_shows_the_typed_error() -> None:
    werr = error_view(E.AuthenticationError("invalid, revoked or expired SDK key"))
    s = summarize(_st(state="failed", error="x"), M, warm_error=werr)
    assert s["phase"] == "failed" and s["error"]["kind"] == "auth" and s["title"] == werr["title"]


def test_error_views() -> None:
    assert error_view(E.ProviderStalledError("x"))["kind"] == "provider_stalled"
    assert error_view(E.APITimeoutError("x"))["kind"] == "timeout"
    assert error_view(E.RateLimitError("x"))["retryable"] is True
    v = error_view(E.IntegrityError("freivalds"))
    assert v["kind"] == "integrity" and v["retryable"] is False and "security event" in v["message"]
    v = error_view(E.AuthenticationError("invalid bearer token"))
    assert v["kind"] == "auth" and "PGW_API_KEY" in v["message"] and "(invalid bearer token)" in v["message"]
    v = error_view(E.NotReadyError("compute service transport error (ConnectError)"))
    assert v["kind"] == "connection" and v["title"] == "Provider unreachable" and v["retryable"] is True
    assert error_view(E.NotReadyError("no masks in stock after 120s"))["kind"] == "not_ready"
    v = error_view(RuntimeError("secret prompt text"))
    assert v["kind"] == "internal" and "secret prompt text" not in v["message"]


def test_recommended_model_by_device() -> None:
    assert recommended_model({"cpus": 2, "memory_gb": 4}) == "qwen2.5-0.5b-instruct"
    assert recommended_model({"cpus": 8, "memory_gb": 16}) == "qwen2.5-3b-instruct"
    assert recommended_model({"cpus": 4, "memory_gb": 8}) == "qwen2.5-1.5b-instruct"
    assert recommended_model({"cpus": 64, "memory_gb": 256}) == "qwen2.5-3b-instruct"  # 7B is opt-in
    assert recommended_model({"cpus": 8, "memory_gb": 16}, free_disk_gb=10) == "qwen2.5-0.5b-instruct"


def test_recommended_variant_only_when_served(monkeypatch: Any) -> None:
    from pgw.sdk import options

    v = "qwen2.5-7b-instruct-fast"
    monkeypatch.setattr(options, "SUPPORTED_MODELS", (*options.SUPPORTED_MODELS, v) if v not in
                        options.SUPPORTED_MODELS else options.SUPPORTED_MODELS)
    big = {"cpus": 64, "memory_gb": 256}
    assert recommended_model(big) == "qwen2.5-3b-instruct"  # the provider's list unknown: never a variant
    assert recommended_model(big, served={"qwen2.5-3b-instruct"}) == "qwen2.5-3b-instruct"  # not served
    assert recommended_model(big, served={v}) == v
    assert recommended_model({"cpus": 8, "memory_gb": 16}, served={v}) == "qwen2.5-3b-instruct"  # too small


# ---- the stock of one-time encryption masks ---------------------------------------------------------------------
STOCK = {"stock_slots": 2603, "target_slots": 2475, "capacity_slots": 2603, "admission": "entitled",
         "chunk_slots": 8, "slots_per_s": 18.0, "wait_s": 120.0, "prompt_tokens_max": 2587, "waiting": None}


def test_mask_room_says_how_long_a_prompt_can_be_now_and_at_most() -> None:
    assert mask_room(None, 1024) is None and mask_room({"stock_slots": 5}, 1024) is None
    # the default admission keeps max_tokens in stock: the owner's case (2603 slots, 1024 for the answer)
    full = mask_room(STOCK, 1024)
    assert full is not None and full["prompt_tokens_max"] == full["prompt_tokens_now"] == 2603 - 1024 - 24
    assert full["ready_in_s"] is None and full["waiting"] is None
    # overcommit: only the prompt and two chunks
    over = mask_room({**STOCK, "admission": "overcommit"}, 1024)
    assert over is not None and over["prompt_tokens_max"] == over["prompt_tokens_now"] == 2587
    # a stock that is filling: what is there plus what the factory makes within the wait (at 80 % of its rate)
    low = mask_room({**STOCK, "admission": "overcommit", "stock_slots": 500}, 1024)
    assert low is not None and low["prompt_tokens_now"] == 500 + int(18 * 120 * 0.8) - 16 == 2212
    assert low["prompt_tokens_max"] == 2587 and round(low["ready_in_s"]) == round(2103 / 14.4 - 120) == 26
    # no rate known yet: what is in stock
    cold = mask_room({**STOCK, "admission": "overcommit", "stock_slots": 500, "slots_per_s": None}, 1024)
    assert cold is not None and cold["prompt_tokens_now"] == 484 and cold["ready_in_s"] is None
    empty = mask_room({**STOCK, "stock_slots": 0, "slots_per_s": None}, 1024)
    assert empty is not None and empty["prompt_tokens_now"] == 0
    # the stock unknown: the capacity
    blind = mask_room({**STOCK, "stock_slots": None, "admission": "overcommit"}, 1024)
    assert blind is not None and blind["prompt_tokens_now"] == 2587
    w = mask_room({**STOCK, "waiting": {"needed": 5557, "available": 1200, "since": 1.0}}, 1024)
    assert w is not None and w["waiting"] == {"needed": 5557, "available": 1200}
    assert (wait_words(20), wait_words(70), wait_words(240), wait_words(None)) == (
        "under a minute", "about a minute", "about 4 minutes", "a few minutes")


def test_with_streamed_prompt_masks_the_stock_does_not_limit_a_prompt() -> None:
    """``PGW_PROMPT_STREAM=1``: a prompt starts on its first chunk's masks and takes the rest as they are made, so
    what a message can bring is what the model's context allows, whatever the stock holds."""
    s = {**STOCK, "admission": "overcommit", "prompt_stream": True, "prompt_stream_rows": 256,
         "prompt_tokens_max": 32767}
    full = mask_room(s, 1024)
    assert full is not None and full["stream"] is True and full["capacity_slots"] == 2603
    assert full["prompt_tokens_max"] == full["prompt_tokens_now"] == 32767 and full["ready_in_s"] is None
    # the first chunk and two decode chunks must be there (or be made within the wait), nothing more
    assert mask_room({**s, "stock_slots": 272, "slots_per_s": None}, 1024)["prompt_tokens_now"] == 32767  # type: ignore[index]
    low = mask_room({**s, "stock_slots": 100, "slots_per_s": None}, 1024)
    assert low is not None and low["prompt_tokens_now"] == 0 and low["ready_in_s"] is None
    slow = mask_room({**s, "stock_slots": 100, "slots_per_s": 1.0, "wait_s": 10.0}, 1024)
    assert slow is not None and slow["prompt_tokens_now"] == 0 and round(slow["ready_in_s"]) == round(172 / 0.8 - 10)
    assert mask_room({**s, "stock_slots": 100}, 1024)["prompt_tokens_now"] == 32767  # type: ignore[index]
    # the entitled admission never streams, whatever the stock says; nor does a stock without the flag
    assert mask_room({**s, "admission": "entitled"}, 1024)["stream"] is False  # type: ignore[index]
    assert mask_room(STOCK, 1024)["stream"] is False  # type: ignore[index]


def test_status_shows_the_stock_level_and_a_waiting_request() -> None:
    s = summarize(_st(state="ready", masks_available=1200, mask_stock={
        **STOCK, "stock_slots": 1200, "waiting": {"needed": 5557, "available": 1200, "since": 1.0}}), M)
    assert s["phase"] == "ready" and s["mask_stock"] == {
        "ready": 1200.0, "capacity": 2603.0, "prompt_tokens_max": 2587.0, "slots_per_s": 18.0, "stream": False,
        "waiting": {"needed": 5557, "available": 1200}}
    assert summarize(_st(state="ready", mask_stock={**STOCK, "prompt_stream": True}), M)["mask_stock"]["stream"]
    assert summarize(_st(state="ready", masks_available=900), M)["mask_stock"] is None
    p = summarize(_st(state="ready", masks_available=0, factory={"health": {"phase": "producing"}}), M)
    assert p["phase"] == "preparing" and p["title"] == "Preparing encryption masks"


#: the sentence the client library raised on a managed endpoint (2026-12-03), word for word
RAW = ("this request may use up to 5557 mask slots (prompt + max_tokens), more than the 2603 the mask stock of model "
       "'qwen2.5-7b-instruct' can hold; lower max_tokens or raise mask_store_gb (docs/sdk/scaling.md)")


def test_errors_about_the_mask_stock_are_said_in_plain_words() -> None:
    def plain(v: dict[str, Any]) -> None:
        for raw in ("mask slots", "mask_store_gb", "max_tokens", "docs/sdk", "mask_admission", "pgw sdk"):
            assert raw not in v["message"], v["message"]
        assert "encrypt" in v["message"] and "Nothing of this message left this server." in v["message"]

    # a release that carries no details: recognised by its words
    v = error_view(E.BadRequestError(RAW, code="payload_too_large"))
    assert (v["kind"], v["title"], v["retryable"]) == ("bad_request", "Too long to encrypt in one message", False)
    assert "keeps 2,603 of them ready at most" in v["message"] and "up to about 2,587 tokens" in v["message"]
    plain(v)
    # this release: by its details
    v = error_view(E.BadRequestError("this request's prompt takes 40016 mask slots at once ...", details={
        "reason": "mask_stock_capacity", "stock_capacity": 32896, "prompt_tokens_max": 32880,
        "admission": "overcommit", "required": 40016}))
    assert v["title"] == "Too long to encrypt in one message" and "32,896" in v["message"]
    assert "the conversation before it, is longer than this server can encrypt at once" in v["message"]
    plain(v)
    v = error_view(E.NotReadyError(
        "this request needs 21000 mask slots in stock to start and 1000 are there; the mask factory of model 'm' "
        "makes the rest in about 21 minutes, longer than this request may wait (20s). Retry then, or send a shorter "
        "prompt now (pgw sdk status shows the stock)", code="mask_exhausted",
        details={"reason": "mask_stock_filling", "needed": 21000, "available": 1000, "eta_s": 1250.0,
                 "prompt_tokens_now": 984}))
    assert (v["kind"], v["title"], v["retryable"]) == ("not_ready", "Encryption masks are still being prepared", True)
    assert "needs 21,000 encryption masks and 1,000 are ready" in v["message"] and "about 21 minutes" in v["message"]
    assert "up to about 984 tokens" in v["message"]
    plain(v)
    v = error_view(E.NotReadyError("no masks in stock for model 'm' after waiting 120s; the mask factory is making "
                                   "128 more mask slots, due in about 6s (retry then, raise mask_wait_s, or lower "
                                   "max_tokens)", code="mask_exhausted"))
    assert v["title"] == "Encryption masks are still being prepared" and v["retryable"] is True
    plain(v)
    # what is not about the stock keeps its own words: a failing factory, an unreachable provider
    v = error_view(E.NotReadyError("no masks in stock for model 'm' after waiting 5s; the mask factory is failing: "
                                   "exit 1"))
    assert v["title"] == "Not ready yet" and "factory is failing" in v["message"]
    assert error_view(E.NotReadyError("no masks: transport error (ConnectError)"))["kind"] == "connection"
    assert error_view(E.BadRequestError("temperature must be >= 0"))["message"] == "temperature must be >= 0"
