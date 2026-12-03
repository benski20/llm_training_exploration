# HTML templates: long markup lines and typographic dashes are intended.
# ruff: noqa: E501, RUF001
"""Page bodies of the developer platform (pure functions of already-fetched, content-free data)."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qsl, urlencode

from pgw.platform import diagrams, papers
from pgw.platform.client import (
    AuditEvent,
    CreatedKey,
    Endpoint,
    ModelInfo,
    Org,
    Principal,
    RequestPage,
    SdkKey,
    UsageRow,
)
from pgw.platform.ui import (
    PRODUCT_ONE_LINE,
    PRODUCT_THREE_LINES,
    REVIEW_STATUS,
    badge,
    bar_chart,
    callout,
    card,
    code_block,
    compact,
    copy_button,
    delta,
    e,
    empty_state,
    fmt_ms,
    icon,
    integer,
    page_head,
    pct,
    private_pill,
    segmented,
    share_bar,
    stat,
    table,
    time_tag,
    utc,
)
from pgw.sdk.options import DEFAULT_MODEL, MODEL_VARIANTS, default_model

__all__ = ["RANGES", "Ctx", "day_span"]

#: Usage ranges (days).
RANGES = {"7d": 7, "30d": 30, "90d": 90}
_MODEL_STATUS = {"available": ("Available", "ok"), "degraded": ("Degraded", "warn"),
                 "unavailable": ("Unavailable", "bad"), "preview": ("Preview", "accent")}


@dataclass(frozen=True)
class Ctx:
    prefix: str
    principal: Principal
    org: Org
    csrf: str
    now: float

    @property
    def admin(self) -> bool:
        return self.principal.role == "admin"

    def url(self, path: str, **q: str | None) -> str:
        qs = urlencode({k: v for k, v in q.items() if v})
        return f"{self.prefix}{path}" + (f"?{qs}" if qs else "")


def day_span(now: float, days: int, *, offset: int = 0) -> list[str]:
    """The last ``days`` UTC days ending today (shifted back ``offset`` days), oldest first."""
    today = datetime.fromtimestamp(now, UTC).date() - timedelta(days=offset)
    return [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]


@dataclass
class _Totals:
    """Sums over usage rows; ``None`` where no row carries the metric (the provider does not meter it)."""

    requests: int | None = None
    prompt: int | None = None
    completion: int | None = None
    verified: int | None = None
    tokens: int = 0
    errors: int = 0

    def add(self, r: UsageRow) -> None:
        def plus(a: int | None, b: int | None) -> int | None:
            return a if b is None else (a or 0) + b

        self.requests = plus(self.requests, r.requests)
        self.prompt = plus(self.prompt, r.prompt_tokens)
        self.completion = plus(self.completion, r.completion_tokens)
        self.verified = plus(self.verified, r.verified)
        self.tokens += r.tokens
        self.errors += r.errors

    @property
    def verified_rate(self) -> str:
        return pct(self.verified, self.requests) if self.verified is not None and self.requests else "–"


def _sum(rows: Sequence[UsageRow]) -> _Totals:
    t = _Totals()
    for r in rows:
        t.add(r)
    return t


def _n(v: int | None, fmt: Callable[[float], str] = integer) -> str:
    return "–" if v is None else fmt(v)


def _key_label(keys: dict[str, SdkKey], key_id: str) -> str:
    k = keys.get(key_id)
    return k.name if k else key_id


def _model_chips(k: SdkKey) -> str:
    if not k.models:
        return '<span class="muted">All models</span>'
    return '<span class="badges">' + "".join(f'<code class="chip">{e(m)}</code>' for m in k.models) + "</span>"


def _hidden_csrf(ctx: Ctx) -> str:
    return f'<input type="hidden" name="csrf" value="{e(ctx.csrf)}">'


# =====================================================================================================
# Overview
# =====================================================================================================
def overview(ctx: Ctx, *, rng: str, usage: Sequence[UsageRow], prev: Sequence[UsageRow], keys: Sequence[SdkKey],
             recent: RequestPage | None, models: Sequence[ModelInfo]) -> str:
    days = day_span(ctx.now, RANGES[rng])
    cur, before = _sum(usage), _sum(prev)
    metered_requests = cur.requests is not None
    active = [k for k in keys if k.active]
    by_key = {k.id: k for k in keys}
    head = page_head(
        "Overview", f"Activity for {e(ctx.org.name)} over the last {RANGES[rng]} days.",
        segmented([(r, ctx.url("/", range=r), r == rng) for r in RANGES], "Time range"))

    verified_rate = cur.verified_rate
    verified_head = (f"{verified_rate} checked client-side" if cur.verified is not None
                     else "Checked in your process")
    posture = (
        '<section class="posture-strip" aria-label="Encryption and integrity">'
        f'<div class="posture-item">{icon("lock", 14)}<span><strong>Encrypted on your server</strong>'
        '<span class="muted"> Our GPUs compute on encrypted data and never hold the keys</span></span></div>'
        f'<div class="posture-item">{icon("shield", 14)}<span><strong>{e(verified_head)}</strong>'
        '<span class="muted"> A cryptographic integrity check on every result, by your client</span></span></div>'
        f'<div class="posture-item">{icon("check", 14)}<span><strong>No content stored</strong>'
        '<span class="muted"> Only metadata is logged</span></span></div>'
        '</section>'
    )
    stats = (
        '<div class="stats-grid stats-4">'
        + (stat("Requests", compact(cur.requests), f'{integer(cur.requests)} {delta(cur.requests, before.requests or 0)}')
           if cur.requests is not None else stat("Requests", "–", "Counted by the client library"))
        + stat("Tokens", compact(cur.tokens),
               f'{compact(cur.prompt)} in · {compact(cur.completion)} out' if cur.prompt is not None
               else f'{integer(cur.tokens)} {delta(cur.tokens, before.tokens)}')
        + (stat("Checked results", e(verified_rate),
                f'{integer(cur.verified)} of {integer(cur.requests or 0)} requests, reported by your client',
                tone="ok" if cur.requests else "")
           if cur.verified is not None else stat("Checked results", "–", "Checked in your process, per result"))
        + stat("Active keys", str(len(active)), f"{len(keys) - len(active)} revoked" if len(keys) != len(active)
               else "none revoked")
        + "</div>"
    )
    per_day: dict[str, int] = defaultdict(int)
    for r in usage:
        per_day[r.day] += r.requests if metered_requests and r.requests is not None else r.tokens
    what = "Requests" if metered_requests else "Tokens"
    chart = card(bar_chart(days, [(what, [per_day.get(d, 0) for d in days])], label=f"{what} per day",
                           unit=what.lower()),
                 title=what, desc="Per UTC day", aside=f'<a class="card-link" href="{e(ctx.url("/usage", range=rng))}">'
                 f'Usage {icon("arrow-right", 12)}</a>')

    if recent is None:
        recent_html = empty_state("Request log not available", "This service does not keep a log of single "
                                  "requests. Usage is counted per key, model and day.", icon_name="list")
    elif recent.records:
        rows = "".join(
            f'<tr><td>{time_tag(r.ts, ctx.now)}</td><td class="hide-sm">{e(_key_label(by_key, r.key_id))}</td>'
            f'<td class="hide-sm"><code class="cell-model">{e(r.model)}</code></td><td>{private_pill(r.verified, r.private)}</td>'
            f'<td class="al-right num hide-sm">{integer(r.prompt_tokens)}<span class="muted"> → </span>'
            f'{integer(r.completion_tokens)}</td>'
            f'<td class="al-right num">{e(fmt_ms(r.latency_ms))}</td></tr>' for r in recent.records)
        recent_html = table([("Time", ""), ("Key", "hide-sm"), ("Model", "hide-sm"), ("Encryption", ""),
                             ("Tokens in → out", "al-right hide-sm"), ("Latency", "al-right")],
                            [rows], caption="Most recent requests")
    else:
        recent_html = empty_state("No requests yet", "Requests made with your keys appear here within seconds.",
                                  icon_name="list")
    recent_card = card(recent_html, title="Recent requests", desc="Metadata only", flush=True,
                       aside=f'<a class="card-link" href="{e(ctx.url("/requests"))}">View all {icon("arrow-right", 12)}</a>')

    key_req: dict[str, int] = defaultdict(int)
    for r in usage:
        key_req[r.key_id] += r.requests if metered_requests and r.requests is not None else r.tokens
    top = sorted(key_req.items(), key=lambda kv: -kv[1])[:5]
    if top:
        total = sum(key_req.values()) or 1
        items = "".join(
            f'<li class="rank-row"><div class="rank-head"><span class="rank-name">{e(_key_label(by_key, kid))}</span>'
            f'<span class="num muted">{compact(n)}</span></div>{share_bar(n / total)}</li>' for kid, n in top)
        top_html = f'<ul class="rank">{items}</ul>'
    else:
        top_html = empty_state("No usage yet", "Usage appears here after your first request.", icon_name="chart")
    top_card = card(top_html, title="Top keys", desc=f"By {what.lower()}",
                    aside=f'<a class="card-link" href="{e(ctx.url("/keys"))}">Keys {icon("arrow-right", 12)}</a>')

    notice = ""
    down = [m for m in models if m.status in ("degraded", "unavailable")]
    if down:
        notice = callout(", ".join(f"<strong>{e(m.name)}</strong> is {e(m.status)}" for m in down) + ".", tone="warn")
    if not keys and not usage:  # a new organisation: one thing to do, nothing to read off empty charts
        return head + notice + start_card(ctx) + posture + learn_strip(ctx)
    return (head + notice + posture + stats + f'<div class="grid-2 grid-wide-left">{chart}{top_card}</div>'
            + recent_card + learn_strip(ctx))


def start_card(ctx: Ctx) -> str:
    """The first screen of a new organisation: the one next action."""
    key = (f'<a class="card-link" href="{e(ctx.url("/keys/new"))}">Create an API key {icon("arrow-right", 12)}</a>'
           if ctx.admin else '<span class="muted">Ask an admin of your organisation for an API key.</span>')
    return (
        '<section class="card start" aria-labelledby="start-title"><div>'
        '<h2 class="start-title" id="start-title">Start with one command</h2>'
        '<p class="start-text">Run one line on a server in the same cloud region as this service. Then make your '
        'first encrypted request.</p>'
        f'<div class="start-actions"><a class="btn btn-primary btn-lg" href="{e(ctx.url("/quickstart"))}">'
        f'Open the quickstart{icon("arrow-right", 14)}</a>{key}</div></div>'
        f'{diagrams.two_ways()}</section>'
    )


def learn_strip(ctx: Ctx) -> str:
    """Three links to the papers and the review status, at the foot of the overview."""
    items = "".join(
        f'<a class="learn-item" href="{e(ctx.url("/resources/" + p.slug))}"><span class="learn-kicker">Paper</span>'
        f'<span class="learn-title">{e(p.title)}</span><span class="learn-text">{e(p.teaser)}</span></a>'
        for p in papers.PAPERS)
    status = (f'<p class="review-status" id="review-status">{icon("info", 14)}<span>{e(REVIEW_STATUS)} '
              f'<a href="{e(ctx.url("/resources/security"))}#review">Review status and limits</a></span></p>')
    return f'<section class="card" aria-label="Papers"><div class="learn">{items}</div></section>{status}'


# =====================================================================================================
# API keys
# =====================================================================================================
def keys_page(ctx: Ctx, *, keys: Sequence[SdkKey], created: CreatedKey | None = None,
              flash: str | None = None, welcome: str = "") -> str:
    action = (f'<a class="btn btn-primary" href="{e(ctx.url("/keys/new"))}">{icon("plus", 14)}Create key</a>'
              if ctx.admin else "")
    head = page_head("API keys", "Your code signs in to PGW with an API key. A key is shown once, when you create "
                     "it. PGW stores only a hash of it.", action) + welcome
    reveal = ""
    if created is not None:
        reveal = (
            '<section class="card reveal" aria-labelledby="reveal-title">'
            f'<div class="reveal-head">{icon("check", 16, "text-ok")}<div><h2 class="card-title" id="reveal-title">'
            f'Key “{e(created.key.name)}” created</h2><p class="card-desc">Copy it now. For your security it will '
            'not be shown again.</p></div></div>'
            '<div class="secret"><code class="secret-value mono" id="new-key">'
            f'{e(created.secret)}</code>{copy_button("new-key", "Copy key", text=True)}</div>'
            + '<p class="card-desc">Paste it when <code>pgw setup</code> asks (or, with a secret manager, set it '
            'as <code>PGW_API_KEY</code>).</p>'
            + f'<div class="reveal-foot"><a class="btn btn-secondary btn-sm" href="{e(ctx.url("/keys"))}">Done</a>'
            f'<a class="btn btn-ghost btn-sm" href="{e(ctx.url("/quickstart"))}">Quickstart {icon("arrow-right", 12)}</a>'
            '</div></section>'
        )
    msg = callout(e(flash), tone="ok") if flash else ""
    if not keys:
        hint = ("Create a key, then follow the quickstart." if ctx.admin
                else "Ask an admin of your organisation to create one.")
        body = card(empty_state("No API keys yet", hint, action, icon_name="key"))
        return head + reveal + msg + body
    rows = []
    for k in keys:
        status = badge("Active", "ok", dot=True) if k.active else badge("Revoked", title=f"Revoked {utc(k.revoked_at)}")
        env = badge("Live", "accent") if k.env == "live" else badge(k.env.capitalize())
        revoke = ""
        if ctx.admin and k.active:
            revoke = (f'<a class="btn btn-ghost btn-sm btn-danger-ghost" href="{e(ctx.url(f"/keys/{k.id}/revoke"))}" '
                      f'aria-label="Revoke {e(k.name)}">Revoke</a>')
        by = f'<span class="cell-sub">{e(k.created_by)}</span>' if k.created_by else ""
        rows.append(
            f'<tr class="{"" if k.active else "is-revoked"}"><td><div class="cell-stack"><span class="cell-strong">'
            f'{e(k.name)}</span>{by}</div></td><td class="hide-sm"><code class="key-prefix">{e(k.prefix)}</code></td>'
            f'<td class="hide-sm">{env}</td><td class="wrap hide-sm">{_model_chips(k)}</td>'
            f'<td class="hide-sm">{time_tag(k.last_used_at, ctx.now)}</td>'
            f'<td class="hide-md">{time_tag(k.created_at, ctx.now)}</td><td>{status}</td>'
            f'<td class="al-right">{revoke}</td></tr>')
    tbl = table([("Name", ""), ("Key", "hide-sm"), ("Env", "hide-sm"), ("Models", "hide-sm"),
                 ("Last used", "hide-sm"), ("Created", "hide-md"),
                 ("Status", ""), ("", "al-right")], rows, caption="API keys")
    return head + reveal + msg + card(tbl, flush=True)


def key_new_page(ctx: Ctx, *, models: Sequence[ModelInfo], error: str | None = None, name: str = "",
                 env: str = "live", scoped: Sequence[str] = ()) -> str:
    head = page_head("Create API key", "Name the key so that you recognise it in the usage and request logs.")
    err = callout(e(error), tone="bad") if error else ""
    model_opts = "".join(
        f'<label class="check"><input type="checkbox" name="models" value="{e(m.id)}"'
        f'{" checked" if m.id in scoped else ""}><span class="check-box" aria-hidden="true">{icon("check", 12)}</span>'
        f'<span class="check-text"><span class="check-label mono">{e(m.id)}</span>'
        f'<span class="check-hint">{e(m.params or "")} · {e(_MODEL_STATUS.get(m.status, (m.status, ""))[0])}</span>'
        f'</span></label>' for m in models)
    env_opts = "".join(
        f'<label class="radio-card"><input type="radio" name="env" value="{v}"{" checked" if env == v else ""}>'
        f'<span class="radio-card-body"><span class="radio-card-title">{t}</span><span class="radio-card-text">{d}'
        f'</span></span></label>'
        for v, t, d in (("live", "Live", "For production traffic."),
                        ("test", "Test", "For development and CI. The same encryption.")))
    form = (
        f'<form class="form" method="post" action="{e(ctx.url("/keys"))}">{_hidden_csrf(ctx)}'
        '<div class="field"><label class="field-label" for="key-name">Name</label>'
        f'<input class="input" id="key-name" name="name" required maxlength="64" autocomplete="off" '
        f'placeholder="e.g. Production backend" value="{e(name)}" autofocus></div>'
        f'<fieldset class="fieldset"><legend class="field-label">Environment</legend><div class="radio-cards">{env_opts}'
        '</div></fieldset>'
        '<fieldset class="fieldset"><legend class="field-label">Models</legend>'
        '<p class="field-hint">Leave all unchecked to allow every model, including models added later.</p>'
        f'<div class="check-list">{model_opts}</div></fieldset>'
        f'<div class="form-actions"><a class="btn btn-ghost" href="{e(ctx.url("/keys"))}">Cancel</a>'
        '<button class="btn btn-primary" type="submit">Create key</button></div></form>'
    )
    return head + err + f'<div class="narrow">{card(form)}</div>'


def key_revoke_page(ctx: Ctx, key: SdkKey) -> str:
    head = page_head("Revoke key")
    body = (
        f'<p class="confirm-text">Revoke <strong>{e(key.name)}</strong> (<code>{e(key.prefix)}</code>)? Applications '
        'using it stop working within a minute. This cannot be undone.</p>'
        f'<form class="form-actions" method="post" action="{e(ctx.url(f"/keys/{key.id}/revoke"))}">{_hidden_csrf(ctx)}'
        f'<a class="btn btn-ghost" href="{e(ctx.url("/keys"))}">Cancel</a>'
        '<button class="btn btn-danger" type="submit">Revoke key</button></form>'
    )
    return head + f'<div class="narrow">{card(body)}</div>'


# =====================================================================================================
# Usage
# =====================================================================================================
def usage_page(ctx: Ctx, *, rng: str, by: str, usage: Sequence[UsageRow], keys: Sequence[SdkKey],
               models: Sequence[ModelInfo]) -> str:
    days = day_span(ctx.now, RANGES[rng])
    t = _sum(usage)
    metered_requests = t.requests is not None
    split = t.prompt is not None
    by_key = {k.id: k for k in keys}
    controls = (segmented([(r, ctx.url("/usage", range=r, by=by), r == rng) for r in RANGES], "Time range")
                + f'<a class="btn btn-secondary btn-sm" href="{e(ctx.url("/usage.csv", range=rng))}" download>'
                f'{icon("download", 14)}Export CSV</a>')
    head = page_head("Usage", "Requests and tokens per UTC day. Counts are final about a minute after a request "
                     "ends.", controls)
    if split:
        tok_stats = (stat("Input tokens", compact(t.prompt), integer(t.prompt))
                     + stat("Output tokens", compact(t.completion), _n(t.completion)))
    else:
        trips = sum(r.trips or 0 for r in usage)
        tok_stats = (stat("Tokens", compact(t.tokens), "Input and output positions")
                     + stat("Compute round trips", compact(trips), integer(trips)))
    stats = (
        '<div class="stats-grid stats-4">'
        + stat("Requests", compact(t.requests) if metered_requests else "–",
               integer(t.requests) if t.requests is not None else "Counted by the client library")
        + tok_stats
        + (stat("Checked results", e(t.verified_rate), f'{integer(t.errors)} failed requests (client-reported)',
                tone="ok" if t.requests else "")
           if t.verified is not None else stat("Checked results", "–", "Checked in your process, per result"))
        + "</div>"
    )
    what = "Requests" if metered_requests else "Tokens"
    model_ids = [m.id for m in models]
    seen = {r.model for r in usage}
    ordered = [m for m in model_ids if m in seen] + sorted(seen - set(model_ids))
    grid: dict[tuple[str, str], int] = defaultdict(int)
    for r in usage:
        grid[(r.model, r.day)] += (r.requests or 0) if metered_requests else r.tokens
    series = [(m, [grid.get((m, d), 0) for d in days]) for m in ordered] or [(what, [0] * len(days))]
    chart = card(bar_chart(days, series, label=f"{what} per day by model", unit=what.lower()),
                 title=f"{what} by model")

    tabs = segmented([(lbl, ctx.url("/usage", range=rng, by=v), v == by)
                      for v, lbl in (("day", "By day"), ("key", "By key"), ("model", "By model"))], "Group usage")
    agg: dict[str, _Totals] = defaultdict(_Totals)
    for r in usage:
        agg[{"day": r.day, "key": r.key_id, "model": r.model}[by]].add(r)

    def measure(a: _Totals) -> int:
        return (a.requests or 0) if metered_requests else a.tokens

    if by == "day":
        order = sorted(agg, reverse=True)
        first = ("Date", "")
    else:
        order = sorted(agg, key=lambda g: -measure(agg[g]))
        first = ("Key", "") if by == "key" else ("Model", "")
    total = measure(t) or 1
    rows = []
    for g in order:
        a = agg[g]
        if by == "day":
            label = e(datetime.strptime(g, "%Y-%m-%d").strftime("%a, %b %d").replace(" 0", " "))
        elif by == "key":
            k = by_key.get(g)
            label = (f'<div class="cell-stack"><span class="cell-strong">{e(_key_label(by_key, g))}</span>'
                     f'<code class="cell-sub">{e(k.prefix if k else g)}</code></div>')
        else:
            label = f'<code class="cell-model">{e(g)}</code>'
        share = "" if by == "day" else (
            f'<td class="share-cell hide-sm"><div class="share-wrap">{share_bar(measure(a) / total)}'
            f'<span class="num muted">{pct(measure(a), total, 1)}</span></div></td>')
        cells = [f'<td class="al-right num">{_n(a.requests)}</td>']
        if split:
            cells += [f'<td class="al-right num">{_n(a.prompt)}</td>', f'<td class="al-right num">{_n(a.completion)}</td>']
        else:
            cells += [f'<td class="al-right num">{integer(a.tokens)}</td>']
        cells += [f'<td class="al-right num hide-sm">{e(a.verified_rate)}</td>']
        rows.append(f'<tr><td>{label}</td>{"".join(cells)}{share}</tr>')
    cols = [first, ("Requests", "al-right")]
    cols += [("Input tokens", "al-right"), ("Output tokens", "al-right")] if split else [("Tokens", "al-right")]
    cols += [("Checked", "al-right hide-sm")] + ([] if by == "day" else [("Share", "hide-sm")])
    if rows:
        tbl = table(cols, rows, caption="Usage breakdown")
    else:
        tbl = empty_state("No usage in this period", "Choose a longer period, or make a request with one of your "
                          "keys.", icon_name="chart")
    breakdown = (f'<section class="card"><div class="card-head card-head-bar">{tabs}</div>'
                 f'<div class="card-body-flush">{tbl}</div></section>')
    return head + stats + chart + breakdown


def usage_csv(usage: Sequence[UsageRow], keys: Sequence[SdkKey]) -> str:
    names = {k.id: k.name for k in keys}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["day", "key_id", "key_name", "model", "requests", "input_tokens", "output_tokens", "tokens",
                "verified", "errors", "trips"])
    for r in sorted(usage, key=lambda r: (r.day, r.key_id, r.model)):
        name = names.get(r.key_id, "")
        if name[:1] in ("=", "+", "-", "@"):  # spreadsheet formula injection
            name = "'" + name
        w.writerow([r.day, r.key_id, name, r.model, *("" if v is None else v for v in (
            r.requests, r.prompt_tokens, r.completion_tokens)), r.tokens, "" if r.verified is None else r.verified,
            r.errors, "" if r.trips is None else r.trips])
    return buf.getvalue()


# =====================================================================================================
# Request log
# =====================================================================================================
def requests_page(ctx: Ctx, *, page: RequestPage | None, keys: Sequence[SdkKey], models: Sequence[ModelInfo],
                  key_id: str | None, model: str | None, status: str | None, before: str | None) -> str:
    by_key = {k.id: k for k in keys}
    head = page_head("Requests", "One line of metadata for every request made with your keys. Prompts and "
                     "completions are encrypted on your own server and never reach PGW in readable form, so "
                     "there is nothing to show or store.")

    def opts(values: Sequence[tuple[str, str]], cur: str | None, all_label: str) -> str:
        o = [f'<option value="">{e(all_label)}</option>']
        o += [f'<option value="{e(v)}"{" selected" if v == cur else ""}>{e(t)}</option>' for v, t in values]
        return "".join(o)

    def sel(name: str, label: str, options: str) -> str:
        return (f'<label class="filter"><span class="sr-only">{e(label)}</span><span class="select-wrap">'
                f'<select class="input select" name="{name}" data-autosubmit>{options}</select>'
                f'<span class="select-chevron" aria-hidden="true"><svg width="12" height="12" viewBox="0 0 16 16" '
                f'fill="none" stroke="currentColor" stroke-width="1.5"><path d="m4 6 4 4 4-4"/></svg></span></span></label>')

    filters = (
        f'<form class="filters" method="get" action="{e(ctx.url("/requests"))}" role="search">'
        + sel("key", "Key", opts([(k.id, k.name) for k in keys], key_id, "All keys"))
        + sel("model", "Model", opts([(m.id, m.id) for m in models], model, "All models"))
        + sel("status", "Status", opts([("ok", "Succeeded"), ("error", "Failed")], status, "All statuses"))
        + '<button class="btn btn-secondary btn-sm filter-apply" type="submit">Apply</button>'
        + (f'<a class="btn btn-ghost btn-sm" href="{e(ctx.url("/requests"))}">Clear</a>' if (key_id or model or status)
           else "")
        + "</form>"
    )
    if page is None:
        return head + card(empty_state(
            "Request log not available", "This service does not keep a log of single requests. Usage is counted "
            "per key, model and day.", f'<a class="btn btn-secondary btn-sm" '
            f'href="{e(ctx.url("/usage"))}">Open usage</a>', icon_name="list"))
    if page.records:
        rows = []
        for r in page.records:
            st = ("" if r.status == "ok"
                  else " " + badge(r.error_code.replace("_", " ") if r.error_code else "failed", "bad"))
            toks = (f'{integer(r.prompt_tokens)}<span class="muted"> → </span>{integer(r.completion_tokens)}')
            rows.append(
                f'<tr><td>{time_tag(r.ts, ctx.now)}</td><td class="hide-md"><code class="req-id">{e(r.id)}</code></td>'
                f'<td class="hide-sm">{e(_key_label(by_key, r.key_id))}</td><td class="hide-sm"><code class="cell-model">{e(r.model)}'
                f'</code></td><td class="wrap"><div class="privacy-cell">{private_pill(r.verified, r.private)}{st}</div></td>'
                f'<td class="al-right num hide-sm">{toks}</td>'
                f'<td class="al-right num hide-sm">{e(fmt_ms(r.ttft_ms))}</td><td class="al-right num">'
                f'{e(fmt_ms(r.latency_ms))}</td></tr>')
        tbl = table([("Time", ""), ("Request", "hide-md"), ("Key", "hide-sm"), ("Model", "hide-sm"), ("Encryption", ""),
                     ("Tokens in → out", "al-right hide-sm"), ("TTFT", "al-right hide-sm"), ("Latency", "al-right")], rows,
                    caption="Request log")
    else:
        tbl = empty_state("No matching requests", "Change the filters, or make a request with one of your keys.",
                          icon_name="list")
    pager = ""
    if before or page.next_before:
        newest = (f'<a class="btn btn-secondary btn-sm" href="{e(ctx.url("/requests", key=key_id, model=model, status=status))}">'
                  f'{icon("arrow-left", 14)}Newest</a>' if before else "")
        older = (f'<a class="btn btn-secondary btn-sm" href="{e(ctx.url("/requests", key=key_id, model=model, status=status, before=page.next_before))}">'
                 f'Older{icon("arrow-right", 14)}</a>' if page.next_before else "")
        pager = f'<div class="pager"><span class="muted small">{len(page.records)} requests</span><div class="pager-btns">{newest}{older}</div></div>'
    return head + f'<section class="card">{filters}<div class="card-body-flush">{tbl}</div>{pager}</section>'


# =====================================================================================================
# Models
# =====================================================================================================
def models_page(ctx: Ctx, *, models: Sequence[ModelInfo]) -> str:
    head = page_head("Models", "Open-weight models, served by encrypted inference: the weights are public, and your "
                     "data is encrypted on your server before our GPUs compute on it. Outputs are identical to "
                     "the reference model.")
    if not models:
        return head + card(empty_state("No models yet", "No model is enabled for your organisation. Ask your PGW "
                                       "contact to enable one.", icon_name="cube"))
    cards = []
    for i, m in enumerate(models):
        label, tone = _MODEL_STATUS.get(m.status, (m.status.capitalize(), "neutral"))
        facts = "".join(
            f'<div class="fact"><dt>{e(k)}</dt><dd class="num">{e(v)}</dd></div>'
            for k, v in (("Parameters", m.params or "–"),
                         ("Context", f"{m.context_length // 1024}k tokens" if m.context_length else "–"),
                         ("Time to first token", fmt_ms(m.ttft_ms) if m.ttft_ms else "–"),
                         ("Throughput", f"{m.tokens_per_s:.0f} tok/s" if m.tokens_per_s else "–")))
        cards.append(
            '<section class="card model-card"><div class="card-body">'
            f'<div class="model-card-head"><h2 class="card-title">{e(m.name)}</h2>{badge(label, tone, dot=True)}</div>'
            f'<div class="model-id"><code id="model-{i}">{e(m.id)}</code>{copy_button(f"model-{i}", "Copy model ID")}</div>'
            + (f'<p class="model-desc">{e(m.description)}</p>' if m.description else "")
            + f'<dl class="facts">{facts}</dl></div></section>')
    return head + f'<div class="model-grid">{"".join(cards)}</div>'


# =====================================================================================================
# Quickstart
# =====================================================================================================
#: The model the quickstart uses when the provider serves it: the 7B itself (standard schedule, masks made on the
#: customer's machine: it works out of the box next to this service). Its faster variant is an opt-in the page
#: offers in the model picker (under Details), with its first-use setup time stated; it is the page's model only
#: when the provider serves no other. The rule is ``pgw.sdk.options.default_model``: ``pgw setup`` without
#: ``--model`` picks the same model.
DEFAULT_MODELS = (DEFAULT_MODEL,)
#: Model variants (``pgw.sdk.options.MODEL_VARIANTS``): opt-in, never the default next to another served model.
VARIANT_MODELS = tuple(MODEL_VARIANTS)
#: The package on the public index. Plain ``pip`` on Linux x86_64 installs PyTorch's default build, which works and
#: is several GB larger than the CPU build; the smaller install is under Details.
PACKAGE = "pgw-sdk"
TORCH_CPU = "--extra-index-url https://download.pytorch.org/whl/cpu"
#: ``pgw sdk serve`` listens here by default and prints ``ready: http://127.0.0.1:8000/v1``.
SERVE_URL = "http://127.0.0.1:8000/v1"
#: The launch template (``deploy/aws/customer``, version 2): the stack's name must start with ``pgw-ep-``; the
#: models its ``Model`` parameter takes besides ``default``; its first-choice server (32 vCPUs) and the on-demand
#: price ``docs/sdk/managed-endpoint.md`` records for it (us-east-2, 2026-12-01).
AWS_STACK = "pgw-ep-endpoint"
AWS_MODELS = ("qwen2.5-7b-instruct", "qwen2.5-14b-instruct", "qwen2.5-32b-instruct")
AWS_SERVER = ("c8i.8xlarge", 32, "$1.50", "us-east-2", "2026-12-01")
_AWS_REGION = re.compile(r"^(us|eu|ap|sa|ca|me|af|il|mx)(-gov)?-[a-z]+-\d$")


@dataclass(frozen=True)
class QuickstartConfig:
    """What the provider configured for the quickstart (``PGW_PLATFORM_*``; all public, checked by
    ``PlatformSettings.quickstart_config``): where the client package is installed from, and the launch of a
    server in the customer's own AWS account."""

    package_url: str | None = None
    package_sha256: str | None = None
    package_version: str | None = None
    template_url: str | None = None
    zone_id: str | None = None
    provider_cidr: str | None = None
    #: The AWS region of this service: used for an organisation that has no region of its own.
    region: str | None = None
    #: More pre-filled, non-secret parameters of the launch template, as ``Name=value&Name=value`` (for example the
    #: VPC and subnet next to a provider that is reached on a private address).
    launch_params: str | None = None
    #: This platform's public address (``PGW_PLATFORM_PUBLIC_URL``): the launched endpoint's chat links back to it.
    platform_url: str | None = None
    #: The platform's Chat section is on (``PGW_PLATFORM_CHAT_PAGE``): the quickstart then mentions it.
    chat: bool = True

    @property
    def package(self) -> str:
        """What ``pip install`` takes: the release's wheel address when configured, else the package's name."""
        return self.package_url or PACKAGE

    @property
    def can_launch(self) -> bool:
        """The launch button's conditions: the template's address, the zone, and a stated package source."""
        source = bool(self.package_url and self.package_sha256) or bool(self.package_version and not self.package_url)
        return bool(self.template_url and self.zone_id and source)


def quickstart_model(models: Sequence[ModelInfo]) -> str:
    """The model id the quickstart's commands and code use: the 7B when served, else the first available model of
    the catalogue that is not a variant, else the first available one (``pgw.sdk.options.default_model``)."""
    ids = [m.id for m in models if m.status != "unavailable"] or [m.id for m in models]
    return default_model(ids) or DEFAULT_MODEL


#: First-use setup of the fused variant, as measured (``pgw.sdk.firstuse``; RunPod 2026-12-01, 16 vCPUs in the
#: provider's data centre).
FAST_SETUP_TEXT = ("Its first use is long: on 2026-12-01 a 16-vCPU server in our data center was not ready after 33 "
                   "minutes. With the changes made since, the measured parts add up to about 8 minutes (download 2, "
                   "tables 3, one-time mask setup 3 on 4 AMX cores) plus its first masks, which we have not measured; "
                   "the whole has not been timed against a live service yet.")


def _setup_expectation(model: str) -> str:
    if model in VARIANT_MODELS:
        return ("For <code>" + e(model) + "</code>: about 13 GB of public model data to download (the 7B's files "
                "plus 1.9 GB of tables), checked against the fingerprint the library pins, then tables derived on "
                "your CPU and a one-time mask setup. " + FAST_SETUP_TEXT)
    if "7b" in model:
        return ("For the 7B: about 11 GB of public model data to download (6.5 GB of it the int8 weights), checked "
                "against the fingerprint the library pins, and no mask setup: your machine makes the masks itself "
                "from the public weights. "
                "Measured on 2026-12-01 on a 16-vCPU server in our data center: 904 mask slots in stock 2.3 minutes "
                "after a cold start, download included. Smaller models are faster.")
    return ("A download of the public model data (checked against the fingerprint the library pins); your machine "
            "then makes the masks itself from the public weights. A few minutes at most: the 7B takes 2 to 3.")


def setup_command(model: str, default: str, package: str = PACKAGE) -> str:
    """The one line from an empty machine to one that is ready for the first call (``--model`` only when the
    chosen model is not the one ``pgw setup`` picks by itself)."""
    return f"pip install {package} && pgw setup" + ("" if model == default else f" --model {model}")


def first_call(model: str) -> str:
    """Step 2: the smallest call, as with the OpenAI SDK (the key comes from ``pgw setup`` or ``PGW_API_KEY``)."""
    return ("from pgw import OpenAI\n\n"
            "client = OpenAI()\n"
            "reply = client.chat.completions.create(\n"
            f'    model="{model}",\n'
            '    messages=[{"role": "user", "content": "Say hello."}],\n'
            ")\n"
            "print(reply.choices[0].message.content)\n")


def aws_launch_url(config: QuickstartConfig, region: str | None, model: str, default: str) -> str | None:
    """The AWS console's stack form for the customer's own account, with the template, the region and every
    parameter that is not secret filled in (``None``: the provider has not configured the launch, or the region is
    not an AWS region). The API key and the endpoint's access token are never part of it: the form has a hidden
    field for each (and AWS ignores hidden fields in such a link)."""
    if not config.can_launch or not region or not _AWS_REGION.match(region):
        return None
    q = {"templateURL": config.template_url, "stackName": AWS_STACK, "param_ServiceZoneId": config.zone_id,
         "param_Model": model if model != default and model in AWS_MODELS else "default",
         "param_ProviderCidr": config.provider_cidr, "param_PackageVersion": config.package_version,
         "param_PackageUrl": config.package_url, "param_PackageSha256": config.package_sha256,
         "param_PlatformUrl": config.platform_url if config.chat else None}
    for name, value in parse_qsl(config.launch_params or "", keep_blank_values=False):
        q["param_" + name] = value
    query = urlencode({k: v for k, v in q.items() if v})
    return f"https://console.aws.amazon.com/cloudformation/home?region={region}#/stacks/quickcreate?{query}"


def launch_is_public(config: QuickstartConfig) -> bool:
    """Whether the operator's launch link presets ``Access=public`` (``PGW_PLATFORM_LAUNCH_PARAMS``): the endpoint
    then gets an https address at Amazon CloudFront in the customer's account that works from anywhere."""
    return dict(parse_qsl(config.launch_params or "")).get("Access") == "public"


def endpoint_connect(region: str, stack: str = AWS_STACK) -> str:
    """Step 2 for a launched server: one line that takes the finished stack's ``Connect`` output (an ``export`` of
    the endpoint's address and of the access token, which the customer's own AWS command line reads from their
    Secrets Manager when the line runs) into the current shell. No secret is in the line or in the output."""
    return (f'eval "$(aws cloudformation describe-stacks --region {region} --stack-name {stack} '
            "--query \"Stacks[0].Outputs[?OutputKey=='Connect'].OutputValue\" --output text)\"")


def _command(code: str, block_id: str, label: str) -> str:
    """One large copyable command line."""
    return (f'<div class="qs-cmd"><pre class="qs-cmd-pre" tabindex="0" aria-label="{e(label)}"><code id="{e(block_id)}">'
            f'{e(code)}</code></pre>{copy_button(block_id, "Copy", text=True)}</div>')


def _key_box(ctx: Ctx, *, created: CreatedKey | None, model: str | None, path: str, suffix: str, ask: str,
             paste: str) -> str:
    """The API key next to the step that asks for it: a button that creates one and shows it here, once."""
    if created is not None:
        kid = f"qs-key{suffix}"
        return (f'<div class="qs-key" role="status"><p class="qs-key-note">{icon("check", 14, "text-ok")}'
                f'<span><strong>Your API key.</strong> Copy it now: it is shown once. {paste}</span></p>'
                f'<div class="secret"><code class="secret-value mono" id="{kid}">{e(created.secret)}</code>'
                f'{copy_button(kid, "Copy key", text=True)}</div></div>')
    if not ctx.admin:
        return f'<p class="qs-note">{ask} Ask an admin of your organisation for one.</p>'
    hidden = (f'<input type="hidden" name="path" value="{e(path)}">'
              + (f'<input type="hidden" name="model" value="{e(model)}">' if model else ""))
    return (f'<form class="qs-keyform" method="post" action="{e(ctx.url("/quickstart/key"))}">{_hidden_csrf(ctx)}{hidden}'
            f'<span class="qs-note">{ask}</span>'
            f'<button class="btn btn-secondary btn-sm" type="submit">{icon("key", 14)}Create API key</button></form>')


def _token_box(ctx: Ctx) -> str:
    """The endpoint's access token, made by ``endpoint-token.js`` in the browser (never by this server, and never
    sent to it): shown for pasting into the AWS form's ``AccessToken`` field and kept in this browser, so that the
    Chat page opens the endpoint's chat signed in. AWS does not take secret fields from a link, hence the paste.
    Without JavaScript, or with the field left empty, the stack makes a token itself."""
    return (
        f'<div class="qs-token" id="qs-token" data-stack="{e(AWS_STACK)}" hidden>'
        '<p class="qs-note" id="qs-token-ask">Second field, optional: an access token for your endpoint, made in '
        'this browser. With it, <strong>Chat</strong> here opens your chat without asking for a token. '
        '<button type="button" class="btn btn-secondary btn-sm" id="qs-token-make">'
        f'{icon("key", 14)}Make access token</button></p>'
        '<div class="qs-key" id="qs-token-made" role="status" hidden>'
        f'<p class="qs-key-note">{icon("check", 14, "text-ok")}<span><strong>Your endpoint\'s access token.'
        '</strong> Paste it into the AccessToken field of the AWS form. It was made in this browser and is kept '
        'here only; it is never sent to us. AWS stores it as a secret in your account.</span></p>'
        '<div class="secret"><code class="secret-value mono" id="qs-token-value"></code>'
        f'{copy_button("qs-token-value", "Copy token", text=True)}</div></div>'
        '<p class="field-error" id="qs-token-error" role="alert" hidden>This browser cannot make or keep a token '
        '(storage is blocked). Leave the AccessToken field empty: the stack makes one, and you read it from the '
        'stack\'s secret.</p></div>'
        f'<script src="{e(ctx.prefix)}/assets/endpoint-token.js" defer></script>')


def _step(n: int, title: str, body: str) -> str:
    return (f'<section class="qs-step2"><h2 class="qs-h"><span class="step-n" aria-hidden="true">{n}</span>'
            f'{e(title)}</h2>{body}</section>')


def _review_line(ctx: Ctx) -> str:
    """The review status, once per page, where a reader sees it without opening anything."""
    return (f'<p class="review-status" id="review-status">{icon("info", 14)}<span>{e(REVIEW_STATUS)} '
            f'<a href="{e(ctx.url("/resources/security"))}#review">Review status and limits</a></span></p>')


def _facts(items: Sequence[str], cls: str = "qs-facts") -> str:
    return f'<ul class="{cls}">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def _details(ctx: Ctx, *, model: str, default: str, models: Sequence[ModelInfo], region: str, aws: bool,
             opened: bool, config: QuickstartConfig) -> str:
    """Everything that is not needed for the two steps, in one closed disclosure: each fact once."""
    ids = [m.id for m in models if m.status != "unavailable"] or [model]
    options = "".join(f'<option value="{e(i)}"{" selected" if i == model else ""}>{e(i)}</option>' for i in ids)
    picker = (f'<form class="qs-pick" method="get" action="{e(ctx.url("/quickstart"))}">'
              '<label class="field-label" for="qs-model">Model</label>'
              f'<select class="input select" id="qs-model" name="model" data-autosubmit>{options}</select>'
              '<noscript><button class="btn btn-ghost btn-sm" type="submit">Show</button></noscript></form>')
    all_ids = {m.id for m in models}
    variant_note = ""
    if model in VARIANT_MODELS:
        variant_note = (f"<code>{e(model)}</code> is an opt-in variant: about half the round trips per token, with "
                        "slightly different answers than the original. " + FAST_SETUP_TEXT
                        + (f" <code>{e(DEFAULT_MODEL)}</code>, the exact original model, works out of the box and "
                           "is the default." if DEFAULT_MODEL in all_ids else ""))
    elif any(v in all_ids for v in VARIANT_MODELS) and model in DEFAULT_MODELS:
        v = next(v for v in VARIANT_MODELS if v in all_ids)
        variant_note = (f"Opt-in: <code>{e(v)}</code> needs about half the round trips per token and gives slightly "
                        "different answers. " + FAST_SETUP_TEXT + " Choose it above when you want it.")
    stream = (
        "from pgw import OpenAI\n\n"
        "client = OpenAI()  # create one client per process and reuse it\n\n"
        "stream = client.chat.completions.create(\n"
        f'    model="{model}",\n'
        '    messages=[{"role": "user", "content": "Summarise this contract in three bullet points."}],\n'
        "    stream=True,\n"
        ")\n"
        "for chunk in stream:\n"
        "    if chunk.choices and chunk.choices[0].delta.content:\n"
        '        print(chunk.choices[0].delta.content, end="", flush=True)\n'
    )
    how = (
        '<ul class="how">'
        f'<li>{icon("lock", 14)}<span><strong>Encrypted before it leaves.</strong> Your server encrypts every value '
        'it sends with a fresh one-time mask (a one-time key). Our GPUs compute on encrypted data and never hold '
        'the keys.</span></li>'
        f'<li>{icon("shield", 14)}<span><strong>Every result checked.</strong> Your server runs a cryptographic '
        'integrity check on each result before it decrypts it. A wrong answer from our side is caught, not '
        'returned.</span></li>'
        f'<li>{icon("check", 14)}<span><strong>Nothing stored.</strong> We log metadata only: time, key, model, '
        'token counts and timing.</span></li></ul>'
    )
    itype, vcpus, price, price_region, price_date = AWS_SERVER
    template = e(ctx.url("/customer-template.yaml"))
    install = ("python3 -m venv .venv && . .venv/bin/activate\n"
               "pip install --upgrade pip\n"
               f"pip install {config.package} {TORCH_CPU}\n"
               "pgw setup")
    source = ""
    if config.package_url:
        wheel = config.package_url.split("?", 1)[0].rsplit("/", 1)[-1]
        tag = wheel[:-4].split("-")[-1] if wheel.count("-") >= 4 else ""
        source = ("<p>The package is installed from the release file this service names"
                  + (f" (the build for <code>{e(tag)}</code>)" if tag else "")
                  + (f". Its SHA-256 is <code class=\"qs-hash\" id=\"qs-sha256\">{e(config.package_sha256)}</code>. "
                     "To check it first: <code>pip download --no-deps</code> the same address and compare with "
                     "<code>sha256sum</code>" if config.package_sha256 else "") + ".</p>")
    sections: list[tuple[str, str]] = [
        ("Requirements", _facts((
            "Linux x86_64 with glibc 2.34 or newer (Amazon Linux 2023, Ubuntu 22.04 and later, Debian 12, RHEL 9). "
            "Linux aarch64, Linux with an older glibc and macOS are planned and not yet released.",
            "Python 3.11 to 3.13. Outbound HTTPS. No GPU.",
            "For a 7B model: 16 vCPUs, 32 GB of memory and 30 GB of free disk.",
            f"In {region}, the same data center as our GPU service. Every generated token needs about a hundred "
            "round trips to it, so a server in another region is many times slower. Your users can be anywhere. "
            "<code>pgw sdk netcheck</code> measures the connection."))),
        ("What pgw setup does, and how long it takes",
         "<p>It checks the machine, measures the connection, downloads and verifies the model, sizes and starts the "
         "mask supply, and prints the code for the first call.</p><p>" + _setup_expectation(model)
         + "</p><p>Later starts take seconds. Run it before real traffic: without it, the first request waits for "
         "the setup. <code>pgw status</code> shows the mask supply.</p>"),
        ("Model",
         picker + (f"<p>{variant_note}</p>" if variant_note else "")
         + f"<p><code>pgw setup</code> sets up <code>{e(default)}</code>, the default for your key. "
         "<code>pgw setup --model NAME</code> sets up another.</p>"),
        ("Your API key",
         "<p><code>pgw setup</code> asks for the key once (hidden input) and saves it in "
         "<code>~/.local/state/pgw/api-key</code>, readable by your user only. <code>pgw logout</code> removes it. "
         "With a secret manager, set <code>PGW_API_KEY</code> instead: it takes precedence and nothing is written "
         "to disk. The key carries this service's address and pins its certificate: there is no "
         "<code>base_url</code> to set.</p>"),
        ("Step by step",
         "<p>A smaller install: the CPU build of PyTorch in a virtual environment, about 1.3 GB instead of several "
         "GB. The package is <code>pgw-sdk</code>; the <code>pgw</code> project on PyPI is unrelated.</p>" + source
         + code_block(install, lang="shell", block_id="qs-install", title="Terminal")
         + "<p>One command at a time:</p>"
         + code_block("pgw doctor                          # the installation: must report no FAIL\n"
                      "export PGW_API_KEY='pgw_live_…'     # or let pgw setup ask for it\n"
                      "pgw sdk doctor --online             # checks the key and reaches this service\n"
                      "pgw sdk netcheck                    # round-trip time to this service: is it close enough?\n"
                      f"pgw sdk prepare --model {model}  # downloads and verifies the model, first masks\n"
                      "pgw sdk status                      # progress of a running setup",
                      lang="shell", block_id="qs-manual", title="Terminal")),
        ("Other ways to call it",
         "<p><strong>Keep your OpenAI code.</strong> <code>pgw sdk serve</code> serves the OpenAI API on this "
         "machine at <code>" + e(SERVE_URL) + "</code> (<code>--host</code> and <code>--port</code> change the "
         "address). Prompts and answers are plain text on that port: keep it inside your own network, and require "
         "a bearer token with <code>--token-file</code>.</p>"
         "<p><strong>Streaming and async.</strong> As with the OpenAI SDK (<code>from pgw import AsyncOpenAI"
         "</code>). Create one client per process and reuse it.</p>"
         + code_block(stream, lang="python", block_id="qs-full", title="example.py")),
    ]
    if aws:
        outputs = "".join(f'<div class="desc-row"><dt><code>{k}</code></dt><dd>{v}</dd></div>' for k, v in (
            ("Connect", "One line for your shell. It sets <code>OPENAI_BASE_URL</code> and <code>OPENAI_API_KEY"
                        "</code>, reading the token with your own AWS sign-in."),
            ("EndpointUrl", "The <code>base_url</code> for your OpenAI client."),
            ("ChatUrl", "The chat page."),
            ("AccessTokenConsole", "A link to the access token in your AWS console."),
            ("AccessTokenSecret", "The secret itself, for applications that read it."),
            ("TryIt", "A ready <code>curl</code> line.")))
        sections.append((
            "The server in your AWS account",
            f"<p>Our <a href=\"{template}\">launch template</a> (AWS CloudFormation) creates everything in your "
            "account. We get no role, login or data access there. Updates wait for your approval by default. "
            "Deleting the stack removes all of it.</p>"
            "<p><strong>It creates</strong></p>"
            + _facts((
                f"One server ({vcpus} CPUs; {itype} first, four fallback types) in the zone of our GPUs. It is "
                "replaced automatically when it stops answering.",
                "An internal load balancer: one address that stays the same.",
                "Two secrets in your Secrets Manager: your API key and the endpoint's access token. We never see "
                "the token.",
                "Firewall rules that admit your private network only. No SSH.",
                "A role for the server: it may read those two secrets and write its own logs, nothing else.",
                "A log group in your CloudWatch, and a small network when you name none."))
            + f"<p><strong>Cost.</strong> You pay AWS: the server (on-demand {itype} in {price_region} on "
            f"{price_date}: {price} an hour; check the price for your region), its disk, the load balancer, the "
            "two secrets, the logs, and the traffic between the server and our service, which can be a real item "
            "at volume.</p>"
            "<p><strong>Who can reach it.</strong> One field in the AWS form, <code>Access</code>. Every request "
            "must carry the access token.</p>"
            + _facts((
                "<strong>Private</strong> (the default): reachable from the same VPC, or over peering, a transit "
                "gateway or your VPN. Requests inside your network are plain HTTP unless you add a certificate "
                "(<code>CertificateArn</code>).",
                "<strong>Public</strong> (<code>Access=public</code>): an https address at Amazon CloudFront in "
                "your own account. No domain or certificate needed, and we are not in its path. From CloudFront "
                "to your server the request is plain HTTP inside your VPC.",
                "<strong>Your own name</strong>: a certificate (<code>CertificateArn</code>) and the addresses "
                "that may call (<code>AllowedCidr</code>). A public address is never plain HTTP."))
            + diagrams.public_path()
            + f'<p><strong>The stack\'s Outputs tab</strong></p><dl class="desc qs-outputs">{outputs}</dl>'))
    sections += [
        ("How it works", how + diagrams.request_flow()),
        ("Help",
         "<p><code>pgw setup</code> and <code>pgw status</code> say what to fix in one sentence each. <code>pgw "
         "doctor</code> checks the installation. <code>--verbose</code> shows every detail.</p>"
         + papers.links(ctx.prefix)),
    ]
    body = "".join(f'<section class="qs-d"><h3 class="qs-d-title">{e(t)}</h3>{b}</section>' for t, b in sections)
    return (f'<details class="qs-details" id="qs-details"{" open" if opened else ""}><summary class="qs-summary">'
            f'<span>Details</span><span class="qs-summary-hint">requirements, model '
            f'choice, step by step, how it works</span></summary><div class="qs-details-body">{body}</div></details>')


def quickstart_page(ctx: Ctx, *, models: Sequence[ModelInfo], has_keys: bool, model: str | None = None,
                    config: QuickstartConfig | None = None, path: str | None = None,
                    created: CreatedKey | None = None) -> str:
    """Two steps on one screen, for a customer with a server and for one without; everything else under Details."""
    config = config or QuickstartConfig()
    ids = {m.id for m in models}
    default = quickstart_model(models)
    chosen = model in ids
    model = model if model in ids and model is not None else default
    path = "need" if path == "need" else "have"
    region_name = ctx.org.region or config.region or ""
    region = f"<strong>{e(region_name)}</strong>" if region_name else "the region of this service"
    aws = bool(_AWS_REGION.match(region_name))
    head = page_head("Quickstart", "Two steps to your first answer, computed on encrypted data.")
    picked = model if chosen else None
    one_line = setup_command(model, default, config.package)

    # ---- I have a server ---------------------------------------------------------------------------
    have1 = (
        _command(one_line, "qs-command", "Command")
        + f'<p class="qs-note" id="qs-region">Run it on a server in {region}, the same cloud region as this '
        'service.</p>'
        + _key_box(ctx, created=created, model=picked, path="have", suffix="",
                   ask="<code>pgw setup</code> asks for your API key.",
                   paste="Paste it when <code>pgw setup</code> asks.")
        + '<p class="qs-note" id="qs-ready">It ends with <code>Ready.</code> and the speed to expect. If it '
        'stops earlier, it says what to fix.</p>'
    )
    also = ['Keep your OpenAI code instead: run <code>pgw sdk serve</code> and set '
            f'<code id="qs-base-url">base_url="{e(SERVE_URL)}"</code> in your OpenAI client.']
    if config.chat:
        also.append('<span id="qs-chat">Or talk to it: <code>pgw sdk serve</code> also serves a chat with document '
                    f'upload, by the same encrypted inference. <a href="{e(ctx.url("/chat"))}">Open Chat</a>.</span>')
    have2 = (
        code_block(first_call(model), lang="python", block_id="qs-first", title="Python")
        + '<p class="qs-note">The same interface as the OpenAI SDK: change one import.</p>'
        + _facts(also)
    )
    have = _step(1, "Run this on your server", have1) + _step(2, "Use it", have2)

    # ---- I need a server ---------------------------------------------------------------------------
    itype, vcpus, price, price_region, price_date = AWS_SERVER
    launch = aws_launch_url(config, region_name, model, default)
    if launch is not None:  # only when the provider turned it on: template address, zone and package source
        public = launch_is_public(config)
        address = ("an https address that works from anywhere (at Amazon CloudFront in your account, protected by "
                   "an access token)" if public else "an internal address")
        where = ("from anywhere (the endpoint has an https address; the access token protects it)" if public
                 else "on a machine inside your network (the endpoint has a private address)")
        transport = ("From CloudFront to your server the request is plain HTTP inside your VPC."
                     if public else "Requests inside your network are plain HTTP unless you add a certificate.")
        need1 = (
            diagrams.launch_flow()
            + _key_box(ctx, created=created, model=picked, path="need", suffix="-aws",
                       ask="First: the AWS form has an empty field for your API key.",
                       paste="Paste it into the ApiKey field of the AWS form.")
            + (_token_box(ctx) if config.chat else "")
            + f'<div class="qs-actions"><a class="btn btn-primary qs-launch" id="qs-launch" href="{e(launch)}" '
            f'target="_blank" rel="noopener noreferrer">Launch in AWS{icon("arrow-right", 14)}</a></div>'
            + '<div id="qs-creates">' + _facts((
                f'Creates, in your own AWS account: one {vcpus}-CPU server next to our GPUs, {address} for it, '
                'and your API key as a secret in your Secrets Manager. We get no access.',
                f'AWS bills you for it: about {price} an hour for the server (on-demand {itype} in '
                f'{price_region} on {price_date}; check your region), plus disk, load balancer and data transfer.',
                "If the stack fails, its Events tab in AWS names the reason. Delete the stack and launch "
                "again.")) + '</div>')
        notes = [
            f'Run the line once the stack is complete, in a shell signed in to your AWS account, {where}.',
            'It sets <code>OPENAI_BASE_URL</code> and <code>OPENAI_API_KEY</code> from your own Secrets Manager. '
            'Your existing OpenAI code then runs unchanged.',
            "No AWS command line? Copy <code>EndpointUrl</code> and open <code>AccessTokenConsole</code> in the "
            "stack's Outputs tab.",
            transport]
        if config.chat:
            notes.append('To chat with documents, open the <code>ChatUrl</code> output in a browser, or use '
                         f'<a href="{e(ctx.url("/chat"))}">Chat</a>.')
        need2 = (
            _command(endpoint_connect(region_name), "qs-aws-connect", "Command")
            + code_block("from openai import OpenAI\n\n"
                         "client = OpenAI()\n"
                         "reply = client.chat.completions.create(\n"
                         f'    model="{model}",\n'
                         '    messages=[{"role": "user", "content": "Say hello."}],\n'
                         ")\n"
                         "print(reply.choices[0].message.content)\n",
                         lang="python", block_id="qs-aws-call", title="Python")
            + f'<div id="qs-aws-note">{_facts(notes)}</div>')
        need = _step(1, "Launch one in your AWS account", need1) + _step(2, "Use it", need2)
    else:
        need = _step(1, "Start a server next to this service",
                     '<p class="qs-lead">One Linux server '
                     + (f'in {region}, ' if region_name else 'in ')
                     + 'the same cloud region as this service: '
                     '16 vCPUs, 32 GB of memory, 30 GB of free disk, Python 3.11 to 3.13. No GPU.</p>'
                     '<p class="qs-note">Not sure which provider and zone that is? Ask us.</p>') \
            + _step(2, "Then run the one line", _command(one_line, "qs-command-need", "Command"))

    def tab(key: str, label: str) -> str:
        return (f'<input class="qs-tab-input sr-only" type="radio" name="qs-path" id="qs-tab-{key}"'
                f'{" checked" if path == key else ""}>')

    tabs = (tab("have", "") + tab("need", "")
            + '<div class="qs-tabs"><label class="qs-tab" for="qs-tab-have">I have a server</label>'
            '<label class="qs-tab" for="qs-tab-need">I need a server</label></div>')
    main = (f'<div class="qs">{tabs}<div class="qs-panel" id="qs-have">{have}</div>'
            f'<div class="qs-panel" id="qs-need">{need}</div></div>')
    return (head + '<div class="qs-page">' + main
            + _details(ctx, model=model, default=default, models=models, region=region, aws=aws,
                       opened=chosen and created is None, config=config)
            + "</div>" + _review_line(ctx))


# =====================================================================================================
# Chat
# =====================================================================================================
#: The one sentence that states who runs the chat.
CHAT_TRUST = ("Your chat runs on your own server. What it sends to our GPUs is encrypted there; we never see "
              "your words.")


def chat_ready(keys: Sequence[SdkKey]) -> tuple[bool, bool]:
    """``(an API key exists, a server has connected with one)``: when both hold, the quickstart is done and the
    Chat page opens.

    This is all the platform can truthfully know. A key's ``last_used_at`` is set when a client library enrols
    with it and whenever it computes with it (the accounts service records that; it never records what was
    said), so "used" means a server of this organisation has run the SDK with a live key. Whether that server
    also serves the chat, and where, the platform cannot see: the address stays in the customer's browser.
    """
    live = [k for k in keys if k.active]
    return bool(live), any(k.last_used_at is not None for k in live)


#: An endpoint that has not renewed its registration for this long is shown as not seen (it renews every minute).
ENDPOINT_STALE_S = 300.0
#: Where the access token is when this browser does not hold it.
HANDOFF_WHERE = ("This browser has no access token for this endpoint. It is in your AWS account: the secret that "
               "the stack's <code>AccessTokenSecret</code> output names. The chat asks for it.")
#: What happens to the access token on these pages (also in docs/sdk/chat.md and the security page).
HANDOFF_FACT = ("Our servers never receive the access token or anything you say in the chat. The token is made and "
              "kept by this page's code inside your browser and handed to your server in the part of the address "
              "that browsers do not send.")


def _endpoint_state(ep: Endpoint, now: float) -> tuple[str, str]:
    """``(state, badge)`` of one endpoint: ``ready``, ``setup``, ``starting`` or ``stale``."""
    age = max(0.0, now - ep.last_seen)
    if age > ENDPOINT_STALE_S:
        mins = int(age // 60)
        ago = f"{mins} min" if mins < 120 else (f"{mins // 60} h" if mins < 2880 else f"{mins // 1440} days")
        return "stale", badge(f"Not seen for {ago}", "warn", dot=True,
                              title="The server stopped, or it cannot reach our service")
    if ep.status == "ready":
        return "ready", badge("Ready", "ok", dot=True)
    if ep.status == "setup":
        pct_ = f" {round(ep.progress * 100)}%" if ep.progress is not None else ""
        return "setup", badge(f"Setting up{pct_}", dot=True,
                              title="First start: the model is downloaded and prepared")
    return "starting", badge("Starting", dot=True)


def _endpoint_row(ep: Endpoint, now: float) -> str:
    state, mark = _endpoint_state(ep, now)
    host = ep.chat_url.split("//", 1)[1].split("/", 1)[0]
    plain = ('<span class="chat-endpoint-plain" title="No certificate: the token and your text cross your network '
             'unencrypted">http</span> ' if ep.chat_url.startswith("http://") else "")
    meta = " · ".join(x for x in (e(ep.model) if ep.model else "", f'{plain}<span class="mono">{e(host)}</span>',
                                  f"seen {time_tag(ep.last_seen, now)}") if x)
    bar = ""
    if state == "setup" and ep.progress is not None:
        bar = f'<div class="chat-endpoint-bar" aria-hidden="true">{share_bar(ep.progress)}</div>'
    look = "btn-primary" if state == "ready" else "btn-secondary"
    # the same tab; no Referer; the script adds the access token as the address's fragment when this browser has it
    return (f'<li class="chat-endpoint" data-endpoint="{e(ep.name)}" data-state="{state}">'
            f'<div class="chat-endpoint-main"><div class="chat-endpoint-name">{e(ep.name)} {mark}</div>'
            f'<div class="chat-endpoint-meta">{meta}</div>{bar}'
            f'<p class="field-hint chat-endpoint-note" data-token-note hidden>{HANDOFF_WHERE}</p>'
            '<p class="field-hint chat-endpoint-note" data-token-moved hidden>This endpoint\'s address is not the '
            'one this browser\'s token was first used with, so the token is not handed over. Sign in with the '
            'token from your AWS account.</p>'
            '<p class="field-hint chat-endpoint-note" data-token-held hidden>This browser holds its access token: '
            'the chat opens signed in. <button type="button" class="link-button" data-token-forget>Forget it'
            '</button></p></div>'
            f'<a class="btn {look} chat-endpoint-open" href="{e(ep.chat_url)}" rel="noreferrer" data-chat-open>'
            f'Open chat{icon("arrow-right", 14)}</a></li>')


def _other_address() -> str:
    """The fallback: an address typed by the user (an endpoint that did not register). It stays in this browser."""
    return (
        '<details class="chat-other" id="chat-other"><summary>Another address</summary>'
        '<div class="chat-open" id="chat-open">'
        '<label class="field-label" for="chat-address">Address of your chat</label>'
        '<div class="chat-open-row">'
        # no name attribute and no <form>: nothing can submit this value to the platform
        '<input class="input" id="chat-address" type="url" inputmode="url" autocomplete="off" spellcheck="false" '
        'placeholder="https://your-endpoint.example/chat/" aria-describedby="chat-address-hint chat-address-note">'
        '<a class="btn btn-secondary" id="chat-go" rel="noreferrer" aria-disabled="true">'
        f'Open chat{icon("arrow-right", 14)}</a></div>'
        '<p class="field-hint" id="chat-address-hint">For an endpoint that is not listed: the <code>ChatUrl</code> '
        'output of your stack, or <code>http://SERVER:8000/chat/</code> of your own <code>pgw sdk serve</code>.'
        '</p>'
        '<p class="field-hint" id="chat-address-note">An address typed here is remembered in this browser only. It '
        'is not sent to us.</p>'
        '<p class="field-error" id="chat-address-error" role="alert" hidden></p>'
        '<p class="field-hint" id="chat-remembered" hidden>Remembered in this browser. '
        '<button type="button" class="link-button" id="chat-forget">Forget it</button></p>'
        '</div></details>')


def chat_page(ctx: Ctx, *, keys: Sequence[SdkKey], endpoints: Sequence[Endpoint] | None = None) -> str:
    """The Chat section: the organisation's endpoints, each a door to the chat that its server serves.

    The chat itself (its pages, conversations, documents and the SDK) is served by the customer's endpoint
    server (``pgw sdk serve``, under ``/chat``), never by this platform. This page lists where those chats are:

    * An endpoint registers its chat address, name, model and start-up state with the service, with the
      organisation's API key (``endpoints``; ``None``: the accounts service does not offer the list). That is all
      the platform learns of it.
    * The endpoint's access token is made by ``endpoint-token.js`` in the browser at launch and kept in this
      browser's storage. It is never part of a request to the platform: no form field, no query string. Opening
      a chat adds it to the chat's address as the fragment, which browsers do not send; the chat's page signs in
      with it and removes it from the address.
    * The chat opens in this tab, on the customer's server (the address bar shows it), with no ``Referer``.
    * Nothing of the chat is embedded here. An ``<iframe>`` of the customer's chat inside a provider page would
      put the provider's page around the customer's plaintext: it could draw over it or trick clicks into it,
      and the user could no longer tell from the address bar whose page they type into. The chat refuses to be
      framed anyway (``frame-ancestors 'none'``), and this platform's own policy allows no foreign frame.
    """
    has_key, connected = chat_ready(keys)
    head = page_head("Chat", CHAT_TRUST)
    eps = list(endpoints or ())
    scripts = (f'<script src="{e(ctx.prefix)}/assets/endpoint-token.js" defer></script>'
               f'<script src="{e(ctx.prefix)}/assets/chat-link.js" defer></script>')
    if not eps and not (has_key and connected):
        def item(done: bool, title: str, text: str) -> str:
            mark = (f'<span class="chat-step-mark is-done">{icon("check", 14)}</span>' if done
                    else f'<span class="chat-step-mark">{icon("circle", 14)}</span>')
            state = '<span class="sr-only"> (done)</span>' if done else '<span class="sr-only"> (to do)</span>'
            return (f'<li class="chat-step{" is-done" if done else ""}">{mark}<div><div class="chat-step-title">'
                    f'{e(title)}{state}</div><div class="chat-step-text">{text}</div></div></li>')

        steps = (item(has_key, "Create an API key", "The quickstart makes one for you.")
                 + item(connected, "Launch a server",
                        "Chat opens here as soon as a server of yours is running. We see that it runs and where "
                        "its chat is, never what is said."))
        body = (f'<div class="chat-locked" id="chat-locked"><div class="chat-locked-icon">{icon("lock", 20)}</div>'
                '<h2 class="chat-locked-title">No endpoint yet</h2>'
                '<p class="chat-locked-text">A chat with document upload comes with your server. It '
                'answers by encrypted inference: our GPUs compute on encrypted data. Two steps to go:</p>'
                f'<ol class="chat-steps">{steps}</ol>'
                f'<a class="btn btn-primary" href="{e(ctx.url("/quickstart"))}?path=need">Launch a server'
                f'{icon("arrow-right", 14)}</a></div>')
        return head + card(body)
    if eps:
        rows = "".join(_endpoint_row(ep, ctx.now) for ep in eps)
        listing = (f'<ul class="chat-endpoints" id="chat-endpoints">{rows}</ul>'
                   '<noscript><p class="field-hint">Without JavaScript the chat asks for the access token: it is '
                   'in your AWS account, in the secret that the stack\'s <code>AccessTokenSecret</code> output '
                   'names.</p></noscript>')
        title = "Your endpoint" if len(eps) == 1 else "Your endpoints"
    else:
        listing = (
            '<div class="chat-none" id="chat-none"><p class="chat-none-text"><strong>No endpoint has registered '
            'yet.</strong> A server launched from the quickstart appears here a few minutes after its stack is '
            'complete. A server you run yourself appears when <code>pgw sdk serve</code> is started with '
            '<code>--public-url</code>.</p>'
            f'<a class="btn btn-primary" href="{e(ctx.url("/quickstart"))}?path=need">Launch a server'
            f'{icon("arrow-right", 14)}</a></div>')
        title = "Your endpoints"
    body = listing + _other_address() + scripts
    steps = ('<ul class="chat-facts">'
             '<li><strong>Open chat</strong> takes this tab to your server. The address bar then shows your '
             'server, not ours.</li>'
             f'<li id="chat-token-fact">{HANDOFF_FACT}</li>'
             '<li>Another browser, or a colleague: the token is in your AWS account, in the secret that the '
             'stack\'s <code>AccessTokenSecret</code> output names. The chat asks for it once.</li>'
             '<li>Stricter: keep the token out of every browser\'s storage by giving the stack a secret of your '
             'own (<code>AccessTokenSecretArn</code>) and signing in by hand.</li></ul>')
    limits = ('<ul class="chat-facts">'
              '<li><strong>No user accounts.</strong> The chat has one access token. Everyone who signs in sees '
              'the same conversations.</li>'
              '<li><strong>One server only.</strong> Conversations, documents and sessions are kept by the server '
              'that received them. With more than one server behind the load balancer, a browser can lose its '
              'session and its conversations.</li>'
              '<li><strong>Plain HTTP without a certificate.</strong> A private endpoint without a certificate '
              'sends the token and your text unencrypted inside your network. The chat then shows a red '
              'banner.</li>'
              '<li>Conversations and the text of uploaded documents stay on your server. You delete them '
              'there.</li></ul>')
    return (head + card(body, title=title) + f'<div class="grid-2">{card(steps, title="How it opens")}'
            f'{card(limits, title="Limits")}</div>' + _review_line(ctx))


# =====================================================================================================
# Settings
# =====================================================================================================
def settings_page(ctx: Ctx, *, auth: str, expires_at: float | None, audit: Sequence[AuditEvent] | None = None,
                  keys: Sequence[SdkKey] = ()) -> str:
    o, p = ctx.org, ctx.principal
    head = page_head("Settings", "Your organisation, your session and the appearance of this platform.")

    def rows(items: Sequence[tuple[str, str]]) -> str:
        return '<dl class="desc">' + "".join(f'<div class="desc-row"><dt>{e(k)}</dt><dd>{v}</dd></div>'
                                             for k, v in items) + "</dl>"

    org = card(rows([
        ("Name", e(o.name)),
        ("Organisation ID", f'<span class="mono-val"><code id="org-id">{e(o.id)}</code>{copy_button("org-id", "Copy ID")}</span>'),
        ("Plan", e(o.plan or "–")),
        ("Region", e(o.region or "–")),
        ("Created", e(utc(o.created_at, "%b %d, %Y"))),
        ("Request metadata kept", e(f"{o.retention_days} days" if o.retention_days else "–")),
        ("Prompt and completion content", '<span class="text-ok">Never stored</span>'),
    ]), title="Organisation")
    you = card(rows([
        ("Name", e(p.name or "–")),
        ("Email", e(p.email or "–")),
        ("Role", "Admin" if p.role == "admin" else "Viewer (read-only)"),
        ("Signed in with", "Single sign-on" if auth == "oidc" else "Access token"),
        ("Session expires", e(utc(expires_at, "%b %d, %H:%M UTC")) if expires_at else "–"),
    ]), title="Your session", aside=(
        f'<form method="post" action="{e(ctx.url("/logout"))}">{_hidden_csrf(ctx)}'
        f'<button class="btn btn-secondary btn-sm" type="submit">{icon("logout", 14)}Sign out</button></form>'))
    theme_opts = "".join(
        f'<label class="radio-card"><input type="radio" name="theme" value="{v}" data-theme-choice>'
        f'<span class="radio-card-body"><span class="theme-swatch theme-swatch-{v}" aria-hidden="true"></span>'
        f'<span class="radio-card-title">{t}</span></span></label>'
        for v, t in (("light", "Light"), ("dark", "Dark"), ("system", "Match my device")))
    appearance = card(
        f'<fieldset class="fieldset"><legend class="sr-only">Theme</legend><div class="radio-cards radio-cards-3">'
        f'{theme_opts}</div></fieldset><noscript><p class="field-hint">Choosing a theme needs JavaScript. Without it the '
        'platform is light.</p></noscript>',
        title="Appearance", desc="Light is the default. Your choice is saved in this browser.")
    activity = ""
    if audit is not None:
        names = {k.id: k.name for k in keys}
        if audit:
            audit_rows = [f'<tr><td>{time_tag(ev.ts, ctx.now)}</td><td>{e(_event_label(ev.event))}'
                    + (f' <span class="muted">({e(ev.reason.replace("_", " "))})</span>' if ev.reason else "")
                    + f'</td><td class="hide-sm">{e(names.get(ev.key_id or "", ev.key_id or ""))}</td>'
                    f'<td class="hide-sm muted">{e(ev.actor or "")}</td></tr>' for ev in audit]
            body = table([("Time", ""), ("Event", ""), ("Key", "hide-sm"), ("By", "hide-sm")], audit_rows,
                         caption="Audit log")
        else:
            body = empty_state("No activity yet", "Key changes and sign-ins of your organisation appear here.",
                               icon_name="list")
        activity = card(body, title="Audit log", desc="Key, enrollment and quota events of your organisation.",
                        flush=True)
    return head + f'<div class="settings-grid">{org}{you}{appearance}</div>' + activity


_EVENTS = {"key.created": "Key created", "key.revoked": "Key revoked", "sdk.enroll.ok": "Client enrolled",
           "sdk.enroll.failed": "Enrollment refused", "quota.exceeded": "Quota exceeded", "org.created":
           "Organisation created", "org.disabled": "Organisation disabled", "admin.denied": "Admin access denied",
           "admin_token.created": "Admin token created", "admin_token.revoked": "Admin token revoked"}


def _event_label(event: str) -> str:
    return _EVENTS.get(event, event.replace("_", " ").replace(".", " "))


# =====================================================================================================
# Sign-in
# =====================================================================================================
def login_page(*, prefix: str, token_enabled: bool, sso_label: str | None, error: str | None = None,
               unavailable: str | None = None) -> str:
    from pgw.platform.ui import WORDMARK

    err = callout(e(error), tone="bad") if error else ""
    body = ""
    if unavailable:
        body = callout(e(unavailable), tone="warn", title="Sign-in unavailable")
    else:
        if sso_label:
            body += (f'<div class="login-sso"><a class="btn btn-secondary login-submit" href="{e(prefix)}/sso/start">'
                     f'Continue with {e(sso_label)}</a></div>')
        if sso_label and token_enabled:
            body += '<div class="login-divider">or</div>'
        if token_enabled:
            body += (
                f'<form class="login-form" method="post" action="{e(prefix)}/login">'
                '<div class="field"><label class="field-label" for="token">Access token</label>'
                '<input class="input input-lg" id="token" name="token" type="password" required autocomplete="off" '
                'spellcheck="false" autofocus aria-describedby="token-hint">'
                '<p class="field-hint" id="token-hint">The organisation access token (<code>pgwa-…</code>) your PGW '
                'contact sent you. Here you create the SDK keys (<code>pgw_…</code>) your code uses. No token yet? '
                'Ask your PGW contact for one.</p></div>'
                '<button class="btn btn-primary login-submit" type="submit">Sign in</button></form>'
            )
    return (
        '<main class="login" id="main">'
        '<div class="login-card">'
        f'<div class="login-brand">{WORDMARK}</div>'
        '<h1 class="login-title">Sign in to PGW</h1>'
        '<p class="login-sub">Keys, usage and request logs for your organisation.</p>'
        f'<div class="login-callout">{err}</div>{body}'
        f'<div class="login-foot">{icon("lock", 14)}<span>This console shows metadata only. Prompts and completions '
        'are encrypted on your own server and never stored by PGW.</span></div>'
        f'<p class="login-links"><a href="{e(prefix)}/resources/security">Read the encryption and security paper</a></p>'
        '</div></main>'
    )


def signup_page(*, prefix: str, error: str | None = None, code: str = "", org_name: str = "",
                unavailable: str | None = None) -> str:
    """Sign-up with a link ``<prefix>/signup#<code>``. The code is in the URL fragment, which browsers never send:
    ``platform.js`` moves it into the form's hidden field and removes it from the address bar."""
    from pgw.platform.ui import WORDMARK

    err = callout(e(error), tone="bad") if error else ""
    if unavailable:
        body = callout(e(unavailable), tone="warn", title="Sign-up unavailable")
    else:
        body = (
            f'<form class="login-form" method="post" action="{e(prefix)}/signup" id="signup-form">'
            f'<input type="hidden" name="code" id="signup-code" value="{e(code)}">'
            '<div class="field"><label class="field-label" for="org-name">Organisation name</label>'
            f'<input class="input input-lg" id="org-name" name="org_name" required maxlength="64" autocomplete="organization" '
            f'value="{e(org_name)}" autofocus aria-describedby="org-hint">'
            '<p class="field-hint" id="org-hint">Your company or team, as your colleagues will recognise it.</p></div>'
            '<button class="btn btn-primary login-submit" type="submit">Create organisation</button></form>'
            '<p class="field-hint" id="signup-missing" hidden>This page needs the complete sign-up link you were sent '
            '(the part after <code>#</code> is missing). Open the link again, or ask your PGW contact for a new one.</p>'
            '<noscript><p class="field-hint">Sign-up needs JavaScript to read the code from your link. If you have an '
            f'access token, <a href="{e(prefix)}/login">sign in</a> instead.</p></noscript>'
        )
    return (
        '<main class="login" id="main">'
        '<div class="login-card">'
        f'<div class="login-brand">{WORDMARK}</div>'
        '<h1 class="login-title">Get started with PGW</h1>'
        '<p class="login-sub">Create your organisation. You can then create the API keys your code uses.</p>'
        f'<div class="login-pitch" id="product"><p class="login-pitch-lead">{e(PRODUCT_ONE_LINE)}</p>'
        '<ul>' + "".join(f"<li>{e(line)}</li>" for line in PRODUCT_THREE_LINES) + '</ul>'
        f'<p class="login-pitch-status">{e(REVIEW_STATUS)} '
        f'<a href="{e(prefix)}/resources/security">Encryption and security paper</a></p></div>'
        f'<div class="login-callout">{err}</div>{body}'
        f'<div class="login-foot">{icon("lock", 14)}<span>Already have an access token? '
        f'<a href="{e(prefix)}/login">Sign in</a>.</span></div>'
        '</div></main>'
    )


def welcome_card(ctx: Ctx, *, token: str, org_name: str) -> str:
    """The organisation access token a sign-up link created, shown once, and the first steps."""
    steps = (
        '<ol class="welcome-steps">'
        f'<li><strong>Save the access token</strong> above in your password manager. You sign in with it at '
        f'<code>{e(ctx.url("/login"))}</code>.</li>'
        f'<li><a href="{e(ctx.url("/keys/new"))}">Create an API key</a> for your code (<code>pgw_…</code>).</li>'
        f'<li>Follow the <a href="{e(ctx.url("/quickstart"))}">quickstart</a>: one command on your server, then '
        'your first encrypted call. You can create the key there too.</li></ol>'
    )
    return (
        '<section class="card reveal" aria-labelledby="welcome-title">'
        f'<div class="reveal-head">{icon("check", 16, "text-ok")}<div><h2 class="card-title" id="welcome-title">'
        f'Welcome, {e(org_name)}</h2><p class="card-desc"><strong>Save this access token now.</strong> It is how you '
        'sign in to this platform, and for your security it will not be shown again.</p></div></div>'
        '<div class="secret"><code class="secret-value mono" id="access-token">'
        f'{e(token)}</code>{copy_button("access-token", "Copy token", text=True)}</div>'
        + steps + '</section>'
    )


def error_page(*, prefix: str, title: str, message: str) -> str:
    return (f'<main class="login" id="main"><div class="login-card"><h1 class="login-title">{e(title)}</h1>'
            f'<p class="login-sub">{e(message)}</p><div class="login-foot"><a href="{e(prefix)}/">Back to the overview'
            '</a></div></div></main>')


def models_scope_valid(scoped: Sequence[str], models: Sequence[ModelInfo]) -> bool:
    known = {m.id for m in models}
    return all(m in known for m in scoped)


def today(now: float) -> date:
    return datetime.fromtimestamp(now, UTC).date()
