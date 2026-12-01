"""Cost-aware choice of ``spec_rows`` (R) from public inputs only.

Every strict pass sends R rows and takes R masks whatever is accepted, so R trades tokens per pass against
provider work, traffic, client drafting and mask supply. This module holds the small model of that trade and
picks R:

    pass time(R)  = fixed + trips x (trip + (R - 1) x row_trip) + (R - 1) x draft_row
    tokens/s(R)   = min( tau(R) / pass time(R),  tau(R) x mask_slots_per_s / (R x duty) )

``tau(R)`` is the measured tokens per pass at R (R = 1: 1.0); the second term is the mask supply: a pass takes R
slots, the factory makes ``mask_slots_per_s``, and ``duty`` is the share of time the deployment generates (masks
made while idle are stock).

**The policy is public.** R is visible to the provider (it is the row count of every pass), so it must not carry
anything about a request. :func:`choose_spec_rows` therefore takes only inputs that are public or that describe
the deployment, never the text: the acceptance table measured on public prompts (:data:`PUBLIC_TAUS`, from
``benchmarks/spec_engine_bench.py``; or the caller's own table measured the same way), the round trips per pass
of the model and schedule, and measured link, provider and factory rates. The result is one fixed R per
deployment, chosen at setup and passed as ``spec_rows``; the library never changes R during a request, between
requests, or from anything it observed in the user's text (no feedback from the live acceptance rate: that rate
is private).

    from pgw.sdk.spec_policy import PassCosts, choose_spec_rows, public_taus

    costs = PassCosts(trips=113, trip_ms=0.45, row_trip_ms=0.06, draft_row_ms=0.6, mask_slots_per_s=30)
    choice = choose_spec_rows(public_taus("engine", {"chat": 0.6, "extract": 0.2, "code": 0.2}), costs)
    client = pgw.OpenAI(speculation="engine", spec_rows=choice.rows)

``python -m pgw.sdk.spec_policy --trips 113 --trip-ms 0.45 --row-trip-ms 0.06 --draft-row-ms 0.6
--mask-slots-per-s 30`` prints the table.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = ["PUBLIC_TAUS", "PassCosts", "RowsChoice", "choose_spec_rows", "public_taus", "tokens_per_s"]

#: Tokens per pass by mode, kind of text and R: replay of the exact greedy answers of Qwen2.5-0.5B-Instruct to
#: the public prompts of ``benchmarks/spec_engine_prompts.py`` with its shipped head (2026-12-01,
#: ``benchmarks/results/spec-engine-20261201/``; lookup + head, no draft model). The 7B head has the same held-out
#: chat acceptance as the 0.5B head (0.47) and a higher one on code (0.64 against 0.56), so these are the planning
#: numbers for 7B too until a 7B replay is run on a GPU (an estimate there, not a measurement).
PUBLIC_TAUS: dict[str, dict[str, dict[int, float]]] = {
    "engine": {
        "chat": {2: 1.434, 3: 1.641, 4: 1.735, 6: 1.905, 8: 1.990},
        "extract": {2: 1.829, 3: 2.515, 4: 3.124, 6: 4.056, 8: 5.030},
        "code": {2: 1.776, 3: 2.405, 4: 2.868, 6: 3.535, 8: 3.958},
    },
    "draft_head": {
        "chat": {2: 1.431, 3: 1.620, 4: 1.708, 6: 1.747, 8: 1.767},
        "extract": {2: 1.822, 3: 2.407, 4: 2.976, 6: 3.699, 8: 4.336},
        "code": {2: 1.723, 3: 2.249, 4: 2.568, 6: 3.089, 8: 3.393},
    },
}


@dataclass(frozen=True)
class PassCosts:
    """What a pass costs in a deployment (measured; nothing here depends on a request's text).

    Attributes:
        trips: Sequential round trips per pass (``4 x layers + 1`` on the standard schedule: 113 at 7B, 97 at
            0.5B; ``2 x layers + 1`` on the fused schedule).
        trip_ms: One round trip at one row: link round-trip time plus provider and client work.
        row_trip_ms: What one more row adds to one round trip (provider product, wire, client decode).
        draft_row_ms: Client drafting per draft row and pass (the engine without a draft model: one head row and
            one lookup update; with the draft model: one draft-model step more).
        fixed_ms: Per pass, whatever R: sampling, pacing (``spec_pass_gap_ms``), hand-over.
        mask_slots_per_s: Mask slots the factory makes per second (``None``: masks are not the limit).
        duty: Share of time the deployment generates (1.0: continuously).
    """

    trips: int
    trip_ms: float
    row_trip_ms: float = 0.0
    draft_row_ms: float = 0.0
    fixed_ms: float = 0.0
    mask_slots_per_s: float | None = None
    duty: float = 1.0

    def pass_ms(self, rows: int) -> float:
        extra = max(0, int(rows) - 1)
        return self.fixed_ms + self.trips * (self.trip_ms + extra * self.row_trip_ms) + extra * self.draft_row_ms


@dataclass(frozen=True)
class RowsChoice:
    """The chosen R and the modelled tokens per second of every candidate (``limit``: ``"time"`` or ``"masks"``)."""

    rows: int
    tokens_per_s: float
    table: tuple[tuple[int, float, float, str], ...]  # (R, tau, tokens/s, limit)


def tokens_per_s(tau: float, rows: int, costs: PassCosts) -> tuple[float, str]:
    """Modelled tokens per second at ``rows`` rows per pass and ``tau`` tokens per pass, and what limits it."""
    if rows < 1 or tau <= 0 or costs.pass_ms(rows) <= 0:
        raise ValueError("rows >= 1, tau > 0 and a positive pass time are needed")
    by_time = tau / costs.pass_ms(rows) * 1e3
    if costs.mask_slots_per_s is None:
        return by_time, "time"
    by_masks = tau * costs.mask_slots_per_s / (rows * max(costs.duty, 1e-9))
    return (by_time, "time") if by_time <= by_masks else (by_masks, "masks")


def public_taus(mode: str = "engine", mix: Mapping[str, float] | None = None) -> dict[int, float]:
    """Tokens per pass by R for ``mode`` on a public mix of text kinds (default: open chat only, the lowest),
    from :data:`PUBLIC_TAUS`. Passes are averaged per token: ``1 / tau`` is mixed, not ``tau``."""
    if mode not in PUBLIC_TAUS:
        raise ValueError(f"no public acceptance table for mode {mode!r} (tables: {', '.join(sorted(PUBLIC_TAUS))})")
    table = PUBLIC_TAUS[mode]
    mix = dict(mix or {"chat": 1.0})
    total = sum(mix.values())
    if total <= 0 or any(k not in table for k in mix):
        raise ValueError(f"mix must weigh kinds of {sorted(table)} with a positive total")
    rows = sorted(set.intersection(*(set(table[k]) for k in mix)))
    return {r: total / sum(w / table[k][r] for k, w in mix.items()) for r in rows}


def choose_spec_rows(taus: Mapping[int, float], costs: PassCosts,
                     candidates: Sequence[int] = (1, 2, 3, 4, 6, 8), min_gain: float = 0.03) -> RowsChoice:
    """The R with the highest modelled tokens per second among ``candidates`` (R = 1: no speculation, tau 1.0).
    A larger R is taken only when it is at least ``min_gain`` faster than the best smaller one (rows cost masks
    and provider work even where the model says they are free)."""
    table: list[tuple[int, float, float, str]] = []
    best: tuple[int, float] | None = None
    for r in sorted(set(int(c) for c in candidates)):
        tau = 1.0 if r == 1 else taus.get(r)
        if tau is None:
            continue
        tps, limit = tokens_per_s(float(tau), r, costs)
        table.append((r, float(tau), tps, limit))
        if best is None or tps > best[1] * (1.0 + min_gain):
            best = (r, tps)
    if best is None:
        raise ValueError("no candidate R has a measured tau")
    return RowsChoice(best[0], best[1], tuple(table))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pick spec_rows from public acceptance tables and measured costs")
    ap.add_argument("--mode", default="engine", choices=sorted(PUBLIC_TAUS))
    ap.add_argument("--mix", default="chat=1", help="kind=weight,... over chat, extract, code")
    ap.add_argument("--trips", type=int, required=True)
    ap.add_argument("--trip-ms", type=float, required=True)
    ap.add_argument("--row-trip-ms", type=float, default=0.0)
    ap.add_argument("--draft-row-ms", type=float, default=0.0)
    ap.add_argument("--fixed-ms", type=float, default=0.0)
    ap.add_argument("--mask-slots-per-s", type=float)
    ap.add_argument("--duty", type=float, default=1.0)
    a = ap.parse_args(argv)
    mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    costs = PassCosts(a.trips, a.trip_ms, a.row_trip_ms, a.draft_row_ms, a.fixed_ms, a.mask_slots_per_s, a.duty)
    choice = choose_spec_rows(public_taus(a.mode, mix), costs)
    print("  R   tokens/pass   pass ms   tokens/s   limit")
    for r, tau, tps, limit in choice.table:
        print(f"{r:3d}   {tau:11.2f}   {costs.pass_ms(r):7.1f}   {tps:8.2f}   {limit}")
    print(f"spec_rows = {choice.rows}" if choice.rows > 1 else "speculation off (R = 1) is fastest here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
