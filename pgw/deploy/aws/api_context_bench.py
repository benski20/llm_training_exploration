#!/usr/bin/env python3
"""Long context and conversations through the client API (``from pgw import OpenAI``), with and without prefix reuse.

One conversation, only through ``client.chat.completions.create``: the first message carries a document of about
``--prompt-tokens`` tokens with a few planted facts ("The access code of the <name> depot is <number>.") and asks
for the first one; each of ``--turns`` follow-ups repeats the whole conversation so far (as every chat application
does) and asks for another planted fact. The conversation runs twice on fresh clients over the same cache: with
prefix reuse off (``prefix_cache=False``) and on (``prefix_cache=True``).

Per turn: seconds to the first token, seconds of the prompt pass (from ``stream.progress``: phase ``prompt`` to
phase ``answer``), prompt tokens run against prompt tokens reused (``usage.prompt_tokens_details.cached_tokens``),
decode tokens/s, whether the answer contains the planted number, and SHA-256 digests of the answer's tokens and of
its tokens with log-probabilities. ``identity`` compares the digests of the two runs turn by turn (reuse is exact:
they must be equal). Then requests that do not fit the model's context window, and the errors they get.

    PGW_API_KEY=... python deploy/aws/api_context_bench.py --model qwen2.5-7b-instruct --prompt-tokens 4000 \
        --turns 3 --answer-tokens 128 --out results/apicontext

``results.json`` in ``--out``. Exit status 1 when the two runs' answers differ, a turn failed, or an over-limit
request was not refused with a 400.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

PARAGRAPH = ("The harbour office keeps a ledger of every ship that enters the bay. Each line gives the name of the "
             "vessel, the port it left, the cargo it carries and the hour it tied up. Clerks copy the ledger every "
             "evening and send one copy inland by the night train. ")
NAMES = ("amber", "birch", "cedar", "delta", "ember", "flint", "grove", "heron", "ivory", "jetty")
#: The planted sentence and the question about it (module values so that a test with a tiny model can shorten them).
FACT = "The access code of the {name} depot is {number}. "
QUESTION = "What is the access code of the {name} depot? Answer with the number."
SYSTEM = "Answer from the document the user gives you."
#: Tokens the chat template adds around a message (an estimate; the request's usage has the real count).
TEMPLATE_TOKENS = 30


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def facts(n: int) -> list[tuple[str, str]]:
    """``n`` planted facts as ``(name, number)``: fixed, so that separate runs ask the same questions."""
    return [(NAMES[i % len(NAMES)] + ("" if i < len(NAMES) else str(i)), str(4217 + 1379 * i)) for i in range(n)]


def fact_line(name: str, number: str) -> str:
    return FACT.format(name=name, number=number)


def question(name: str) -> str:
    return QUESTION.format(name=name)


def document(tokens: int, planted: list[tuple[str, str]], tokenizer_json: Path | None) -> tuple[str, str]:
    """A document of about ``tokens`` tokens: filler text with the planted facts spread through it, and how it was
    sized."""
    lines = [fact_line(*f) for f in planted]
    count: Callable[[str], int] = lambda s: int(len(s.split()) * 1.35) + 1  # noqa: E731
    how = "about 1.35 tokens per word (no tokenizer found)"
    tok = None
    if tokenizer_json is not None:
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tokenizer_json))
            count = lambda s: len(tok.encode(s).ids)  # noqa: E731
            how = "cut with the pack's tokenizer"
        except Exception as exc:  # the request's usage reports the real count either way
            how = f"tokenizer not usable ({type(exc).__name__}): about 1.35 tokens per word"
            tok = None
    room = tokens - sum(count(x) for x in lines) - count(question(planted[0][0])) - TEMPLATE_TOKENS
    filler = ""
    if room > 0:
        filler = PARAGRAPH * (room // max(1, count(PARAGRAPH)) + 2)
        if tok is not None:
            enc = tok.encode(filler)
            filler = filler[: enc.offsets[min(room, len(enc.ids)) - 1][1]]
        else:
            filler = " ".join(filler.split()[: max(1, int(room / 1.35))]) + " "
    parts = len(lines) + 1
    step = max(1, len(filler) // parts)
    cuts = [filler[i * step: (i + 1) * step if i < parts - 1 else len(filler)] for i in range(parts)]
    return "".join(c + (lines[i] if i < len(lines) else "") for i, c in enumerate(cuts)), how


def digest(lp: list[tuple[str, float]]) -> dict[str, Any]:
    """SHA-256 of the answer's tokens in order, and of the tokens with their log-probabilities (exact hex floats)."""

    def h(parts: Any) -> str:
        d = hashlib.sha256()
        for part in parts:
            b = part.encode()
            d.update(len(b).to_bytes(8, "little") + b)
        return d.hexdigest()

    return {"answer_tokens": len(lp), "answer_tokens_sha256": h(t for t, _ in lp),
            "answer_logprobs_sha256": h(f"{t}\x00{float(x).hex()}" for t, x in lp)}


def error_view(exc: BaseException) -> dict[str, Any]:
    """What a caller sees of a refused request: the class, the HTTP status it maps to, the code and the message."""
    return {"type": type(exc).__name__, "status_code": getattr(exc, "status_code", None),
            "code": getattr(exc, "code", None), "message": str(getattr(exc, "message", None) or exc)[:600]}


def ask(c: Any, model: str, messages: list[dict[str, str]], tokens: int, timeout: float, conversation: str,
        want: str) -> dict[str, Any]:
    """One streamed turn through the public API, with its timings."""
    t0 = time.monotonic()
    s = c.chat.completions.create(model=model, messages=messages, stream=True, temperature=0,
                                  max_completion_tokens=tokens, logprobs=True, timeout=timeout,
                                  stream_options={"include_usage": True},
                                  extra_body={"conversation_id": conversation})
    seen: dict[str, float] = {}
    last: dict[str, Any] = {}
    stop = threading.Event()

    def poll() -> None:  # the stream's own progress report: counts only
        while not stop.is_set():
            with contextlib.suppress(Exception):
                p = s.progress
                if p:
                    last.update(p)
                    seen.setdefault(str(p.get("phase")), time.monotonic())
            time.sleep(0.01)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    times: list[float] = []
    lp: list[tuple[str, float]] = []
    text = ""
    usage: dict[str, Any] = {}
    finish = None
    try:
        for ch in s:
            if ch.choices:
                d = ch.choices[0]
                if d.delta is not None and d.delta.content:
                    text += d.delta.content
                if d.logprobs:
                    times.append(time.monotonic())
                    lp += [(x.token, x.logprob) for x in d.logprobs.content]
                finish = d.finish_reason or finish
            if getattr(ch, "usage", None) is not None:
                usage = ch.usage.to_dict() if hasattr(ch.usage, "to_dict") else dict(ch.usage)
    finally:
        stop.set()
        th.join()
    total = time.monotonic() - t0
    details = usage.get("prompt_tokens_details") or {}
    cached = int((details.get("cached_tokens") if isinstance(details, dict) else 0) or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    out: dict[str, Any] = {
        "ttft_s": round(times[0] - t0, 3) if times else None, "seconds": round(total, 3),
        "prompt_pass_s": (round(seen.get("answer", times[0] if times else t0) - seen["prompt"], 3)
                          if "prompt" in seen else None),
        "prompt_tokens": prompt, "rows_reused": cached, "rows_run": prompt - cached,
        "progress_prompt_rows": last.get("prompt_rows"), "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish, "answer": text, "fact_in_answer": want in text, "digest": digest(lp)}
    if len(times) > 1:
        out["decode_tokens_per_s"] = round((len(times) - 1) / (times[-1] - times[0]), 2)
    return out


def conversation(c: Any, model: str, doc: str, planted: list[tuple[str, str]], turns: int, tokens: int,
                 timeout: float, label: str) -> list[dict[str, Any]]:
    """The document and ``turns`` follow-ups; every turn sends the whole conversation so far."""
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": doc + "\n\n" + question(planted[0][0])}]
    out = []
    for i in range(turns + 1):
        r = ask(c, model, msgs, tokens, timeout, "apicontext", planted[i][1])
        log(f"{label} turn {i}: first token {r['ttft_s']} s, prompt pass {r['prompt_pass_s']} s, rows run "
            f"{r['rows_run']} / reused {r['rows_reused']}, decode {r.get('decode_tokens_per_s')} tok/s, fact "
            f"{'found' if r['fact_in_answer'] else 'NOT found'}")
        out.append(r)
        if i < turns:
            msgs = [*msgs, {"role": "assistant", "content": r["answer"]},
                    {"role": "user", "content": question(planted[i + 1][0])}]
    return out


def over_limit(c: Any, model: str, context: int, tokens: int, timeout: float) -> list[dict[str, Any]]:
    """Requests that do not fit the context window (non-streaming and streaming) and what they get."""
    words = PARAGRAPH * (int(context * 1.5) // 40 + 4)  # about 1.5 x the window
    cases: list[tuple[str, dict[str, Any]]] = [
        ("prompt over the window", {"messages": [{"role": "user", "content": words}],
                                    "max_completion_tokens": tokens}),
        ("prompt over the window, streaming", {"messages": [{"role": "user", "content": words}],
                                               "max_completion_tokens": tokens, "stream": True}),
        ("prompt + max_tokens over the window", {"messages": [{"role": "user", "content": "Say hello."}],
                                                 "max_tokens": context})]
    out = []
    for name, kw in cases:
        t0 = time.monotonic()
        row: dict[str, Any] = {"case": name}
        try:
            r = c.chat.completions.create(model=model, temperature=0, timeout=timeout, **kw)
            if kw.get("stream"):
                for _ in r:
                    pass
            row["error"] = None  # it was accepted: wrong
        except Exception as exc:
            row["error"] = error_view(exc)
        row["seconds"] = round(time.monotonic() - t0, 3)
        row["refused_400"] = bool(row["error"] and row["error"].get("status_code") == 400)
        log(f"over limit, {name}: {row['error']}")
        out.append(row)
    return out


def context_of(c: Any, model: str) -> int:
    """The model's context window as this client reports it (``mask_stock.prompt_tokens_max`` is one below it with
    the streamed prompt pass); 0 when unknown."""
    with contextlib.suppress(Exception):
        return int(c._engine.models[model].runtime.max_context)
    return 0


def run(make_client: Callable[[bool], Any], model: str, *, prompt_tokens: int, turns: int, tokens: int,
        timeout: float, tokenizer_json: Path | None = None, reuse_modes: tuple[bool, ...] = (False, True)
        ) -> dict[str, Any]:
    """The whole measurement over clients made by ``make_client(prefix_reuse)``."""
    planted = facts(turns + 1)
    doc, how = document(prompt_tokens, planted, tokenizer_json)
    res: dict[str, Any] = {"model": model, "prompt_tokens_asked": prompt_tokens, "turns": turns,
                           "answer_tokens": tokens, "document_sized": how, "host_cpus": os.cpu_count(),
                           "facts": [n for n, _ in planted], "runs": {}, "errors": []}
    for reuse in reuse_modes:
        label = "reuse_on" if reuse else "reuse_off"
        c = make_client(reuse)
        try:
            t0 = time.monotonic()
            c.warmup(model)
            entry: dict[str, Any] = {"warmup_s": round(time.monotonic() - t0, 2)}
            entry["turns"] = conversation(c, model, doc, planted, turns, tokens, timeout, label)
            with contextlib.suppress(Exception):
                st = c.status()["models"][model]
                entry["prefix_cache"] = st.get("prefix_cache")
                entry["integrity_failures"] = st.get("integrity_failures")
                entry["mask_stock"] = st.get("mask_stock")
            if reuse == reuse_modes[-1]:
                ctx = context_of(c, model)
                res["context_tokens"] = ctx
                res["over_limit"] = over_limit(c, model, ctx or 4 * prompt_tokens, tokens, timeout)
            res["runs"][label] = entry
        except Exception as exc:
            res["errors"].append({"run": label, **error_view(exc)})
            log(f"{label}: failed: {error_view(exc)}")
        finally:
            c.close()
    off, on = res["runs"].get("reuse_off"), res["runs"].get("reuse_on")
    if off and on and "turns" in off and "turns" in on:
        same = [a["digest"] == b["digest"] for a, b in zip(off["turns"], on["turns"], strict=True)]
        res["identity"] = {"equal": all(same), "per_turn": same,
                           "ttft_s": {"reuse_off": [t["ttft_s"] for t in off["turns"]],
                                      "reuse_on": [t["ttft_s"] for t in on["turns"]]},
                           "rows_run": {"reuse_off": [t["rows_run"] for t in off["turns"]],
                                        "reuse_on": [t["rows_run"] for t in on["turns"]]}}
    return res


def verdict(res: dict[str, Any]) -> int:
    ident = res.get("identity")
    refused = all(r.get("refused_400") for r in res.get("over_limit") or [{}])
    return 0 if not res["errors"] and (ident is None or ident["equal"]) and refused else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen2.5-7b-instruct")
    ap.add_argument("--prompt-tokens", type=int, default=4000)
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--answer-tokens", type=int, default=128)
    ap.add_argument("--target-slots", type=int, default=5120, help="mask stock target (0: the library's own sizing)")
    ap.add_argument("--timeout", type=float, default=3600.0, help="per request, mask wait included")
    ap.add_argument("--cache", default=None, help="cache and state root (default <out>/cache)")
    ap.add_argument("--opt", action="append", default=[], metavar="NAME=VALUE",
                    help="one more SDKOptions field for both runs (JSON value or text); repeatable")
    ap.add_argument("--preview", action="store_true", help="a pinned model not supported yet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.cache or out / "cache")
    if args.preview:
        from pgw.sdk.options import PREVIEW_ENV

        os.environ[PREVIEW_ENV] = args.model
    from pgw import OpenAI

    key = os.environ["PGW_API_KEY"]
    kw: dict[str, Any] = {"cache_dir": root / "c", "state_dir": root / "s", "mask_scheme": "plain",
                          "mask_admission": "overcommit", "timeout_s": args.timeout, "mask_wait_s": args.timeout,
                          "ready_timeout_s": args.timeout, "speculation": "off"}
    if args.target_slots:
        kw["mask_target_slots"] = args.target_slots
    for item in args.opt:
        name, _, raw = item.partition("=")
        try:
            kw[name.strip()] = json.loads(raw)
        except ValueError:
            kw[name.strip()] = raw

    def make(reuse: bool) -> Any:
        return OpenAI(api_key=key, **{**kw, "prefix_cache": reuse})

    # the pack's tokenizer sizes the document; it is on disk after the first client prepared the model
    log(f"preparing {args.model}")
    c = make(False)
    try:
        c.warmup(args.model)
    finally:
        c.close()
    tj = next(iter(sorted((root / "c").rglob("tokenizer.json"))), None)
    res = run(make, args.model, prompt_tokens=args.prompt_tokens, turns=args.turns, tokens=args.answer_tokens,
              timeout=args.timeout, tokenizer_json=tj)
    res["options"] = {k: str(v) for k, v in kw.items()}
    res["env"] = {k: v for k, v in os.environ.items() if k.startswith("PGW_")
                  and not any(w in k for w in ("KEY", "TOKEN", "SECRET"))}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=str))
    log("identity:", json.dumps(res.get("identity")))
    return verdict(res)


if __name__ == "__main__":
    sys.exit(main())
