"""Numbers for ``research/reviews/consumer-design-search.md``: every candidate, its trips, bytes and tok/s.

Run from ``pgw/``: ``python research/design_search/design_numbers.py [--json out.json]``. Standard library plus
the repo's ``benchmarks/round_trip_model.py`` (through ``fanout_sim``). Marks:

* ``[est]``: derived here or by the repo's models (round_trip_model: measured H100 device time scaled by weight
  bytes, measured one-core client work, RTT x trips);
* ``[pgw]``: copied from another repo review (named in ``src``), itself [est] unless that review measured it;
* ``[pub]``: a published figure (``[pub, unverified]`` when recalled, not re-read here);
* ``[measured]``: measured on this box (only ``fanout_engine.py`` results; loaded if present).

Constraint set (the brief plus the coordinator's update of 2026-11-28): no trusted hardware, no non-collusion,
zero content leakage, exact (new pinned integer reference allowed), integrity, no retraining, **weight-free client
that does no heavy compute beyond today's (masking, non-linear stages, checks)**, speculation excluded.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def _load(name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fs() -> Any:
    if "fanout_sim" in sys.modules:
        return sys.modules["fanout_sim"]
    spec = importlib.util.spec_from_file_location("fanout_sim", _HERE / "fanout_sim.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fanout_sim"] = mod
    spec.loader.exec_module(mod)
    return mod


MODELS = ("7B", "32B")
RTT = 20.0


def tok_s(model: str, rtt: float = RTT, schedule: str | None = None, **kw: Any) -> float:
    fs = _fs()
    rtm = fs.ensure_shapes()
    return float(rtm.consumer_tok_s(model, schedule or fs.FUSED2, rtt, **kw))


def baseline() -> dict[str, float]:
    return {m: tok_s(m) for m in MODELS}


def trips(model: str, schedule: str | None = None) -> int:
    fs = _fs()
    rtm = fs.ensure_shapes()
    return int(rtm.consumer_pass_ms(model, schedule or fs.FUSED2, RTT)["trips"])


def mb_per_token(model: str) -> float:
    fs = _fs()
    up, down = fs.ensure_shapes().row_bytes(model, fs.FUSED2)
    return (up + down) / 1e6


def no_client_critical_path(model: str) -> float:
    """Upper bound of C03: the client step and per-trip transport fully hidden behind the RTT."""
    fs = _fs()
    p = fs.ensure_shapes().consumer_pass_ms(model, fs.FUSED2, RTT)
    return 1e3 / (p["pass_ms"] - p["client"] - p["transport"])


def fanout(model: str, width: int, link: Any) -> dict[str, float]:
    fs = _fs()
    g, r = fs.best_grouping(model, width, link)
    return {"groups": g, **r}


def candidates() -> list[dict[str, Any]]:
    fs = _fs()
    b = baseline()
    T = {m: trips(m) for m in MODELS}
    PAR = "parallel blocks fused (L+1)"
    unl = fs.Link(RTT)
    fib = fs.Link(RTT, 1000, 1000)
    cab = fs.Link(RTT, 1000, 50)
    fo: dict[tuple[str, str], dict[str, float]] = {}
    for m in MODELS:
        for name, lk in (("unl", unl), ("fib", fib), ("cab", cab)):
            fo[(m, name)] = fanout(m, 4, lk)
    q3 = tok_s("14B-q3")
    E = "[est]"
    rows: list[dict[str, Any]] = []

    def add(cid: str, layer: str, name: str, fits: str, trips_: Any, mb: Any, client: str, t7: Any, t32: Any,
            marks: dict[str, str], verdict: str, reason: str) -> None:
        rows.append({"id": cid, "layer": layer, "name": name, "fits": fits, "trips": trips_, "mb_per_token_7b": mb,
                     "client": client, "tok_s": {"7B": t7, "32B": t32}, "marks": marks, "verdict": verdict,
                     "reason": reason})

    add("C00", "baseline", "fused2 + folded head + local qkv0", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "orthogonal",
        "reference; 2L trips is proven minimal for a weight-free client (mask-conversion-algebra.md, re-run lemma)")
    # --- protocol / transport
    add("C01", "protocol", "send trip k+1's request before trip k's reply", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "every payload byte of trip k+1 except its mask is a non-affine function of reply k (round-trips sec. 5); "
        "only mask material can be sent early, which moves bytes, not RTTs: 0 trips saved")
    add("C02", "protocol", "stream replies in chunks, overlap the client step, defer checks to end of pass", "all "
        "(checks still gate every release; client steps must be total on garbage)", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", no_client_critical_path("7B"), no_client_critical_path("32B"),
        {"7B": E, "32B": E}, "killed",
        f"upper bound +{(no_client_critical_path('7B') / b['7B'] - 1) * 100:.1f} % / "
        f"+{(no_client_critical_path('32B') / b['32B'] - 1) * 100:.1f} %: the client step is 2-3 % of a 20 ms pass")
    add("C03", "transport", "QUIC + BBR, FEC, multipath duplicate send", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "orthogonal",
        "no gain on the lossless baseline; protects it under loss: TCP trip 49 ms at 0.1 % loss and 118 ms at 1 % "
        "vs 21 ms clean, quinn+BBR 32-36 ms at 1 % (wan.md, [measured] there)")
    add("C04", "protocol", "asynchronous mask refresh / masks in idle time", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "moves mask bytes off the chat window; no trip removed (it is a prerequisite of S1, not a speed-up)")
    # --- algebra
    add("C05", "algebra", "provider-held masked KV, attention on the provider", "zero leakage needs FHE-class "
        "products of two secrets", "~L x 45 HE rounds", "-", "today's", 0.0, 0.0, {"7B": "[pgw]", "32B": "[pgw]"},
        "killed", "q.K^T of two secrets: 600-7500 GPU-s per token under exact LUTs (consumer-he-islands.md S3)")
    add("C06", "algebra", "absorb W_o into a cached 'o.v' KV so the client skips the o trip", "violates the "
        "weight-free / light-client rule", (T["7B"], T["32B"]), "-", "ctx x heads x d MACs per layer: 2.8 G per 7B "
        "token at 1k ctx (~0.4x the whole model)", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "still two non-linear stages in series (attention, SiLU) with provider linears between: 2L; and heavy client")
    add("C07", "algebra", "RoPE / GQA / q-k norm moved to the provider (public-linear)", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "slightly less", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "trip-neutral: the next client step (softmax) still needs q, K in the clear")
    add("C08", "algebra", "data-independent sparse attention (sliding window, sinks)", "changes the model "
        "(quality) unless the model was trained so", (T["7B"], T["32B"]), round(mb_per_token("7B"), 1),
        "less KV work", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed", "trip-neutral; cuts client compute only")
    add("C09", "algebra/FHE", "HE islands with exact 12-bit LUT bootstrapping", "all (approx. if 4-bit)",
        (T["7B"] // 2, T["32B"] // 2), "small", "decrypt / re-encrypt", 0.14, 0.05,
        {"7B": "[pgw]", "32B": "[pgw]"}, "killed",
        "4 sequential LUT rounds per layer at 55-89 ms each cost more than the trips saved (consumer-he-islands.md)")
    add("C10", "algebra/FHE", "full FHE (CKKS), one round trip per token", "approximate, no integrity", (1, 1),
        0.1, "keygen", 0.09, 0.023, {"7B": "[pgw]", "32B": "[pgw]"}, "killed",
        "~10^5x plaintext compute; latency floor 0.5-1.9 s per 32B token (consumer-crypto-alternatives.md)")
    add("C11", "algebra/GC", "garbled MLP island from prepared material", "all", (T["7B"] // 2, T["32B"] // 2),
        "2300-7000", "garble 5-15 core-s per token (heavy)", 0.05, 0.016, {"7B": "[pgw]", "32B": "[pgw]"},
        "killed", "material GB per token; 1.44 / 0.60 tok/s only if pre-delivered (consumer-prepared-material.md)")
    # --- model choice
    add("C12", "model", "wide-shallow model of the same quality class (Qwen3-14B, 40 L, for 32B class)",
        "new pinned reference; quality per model card", ("-", trips("14B-q3")), round(mb_per_token("14B-q3"), 1),
        "today's", b["7B"], q3, {"7B": E, "32B": E}, "orthogonal",
        f"32B class {q3:.2f} tok/s = {q3 / b['32B']:.2f}x; 7B class: Qwen2.5-7B (28 L) is already the shallowest; "
        "owned by the model-survey sibling, a stacking multiplier")
    add("C13", "model", "natively parallel-block models (GPT-J, Pythia, Falcon, GPT-NeoX)", "exact; but a "
        "much weaker model (MMLU ~0.25-0.3 vs 0.74 for Qwen2.5-7B [pub, unverified])",
        (trips("7B", PAR), trips("32B", PAR)), round(mb_per_token("7B") * 0.98, 1), "today's",
        tok_s("7B", schedule=PAR), tok_s("32B", schedule=PAR), {"7B": E, "32B": E}, "killed",
        "L + 1 trips gives 1.9x at equal shapes, but no competitive chat model has parallel blocks; "
        "training-free conversion fails (parallel-conversion.md)")
    add("C14", "model", "training-free layer dropping (25 %)", "new reference; quality loss",
        (round(T["7B"] * 0.75), round(T["32B"] * 0.75)), "-", "today's", b["7B"] / 0.76, b["32B"] / 0.76,
        {"7B": E, "32B": E}, "killed", "<= 1.33x, and MMLU collapses even after healing at 0.5B "
        "(consumer-model-depth.md)")
    add("C15", "model", "larger-vocabulary tokenizer (fewer tokens per word)", "different model",
        (T["7B"], T["32B"]), "-", "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "~1.1x characters/s at best [est]; not a tok/s change")
    # --- placement
    add("C16", "placement", "metro-edge GPUs (S2): provider pods within the user's metro, RTT 8 ms",
        "all security constraints; bends the 20 ms premise (provider capex, GPU fragmentation)",
        (T["7B"], T["32B"]), round(mb_per_token("7B"), 1), "today's", tok_s("7B", 8.0), tok_s("32B", 8.0),
        {"7B": E, "32B": E}, "survives",
        "2x needs RTT <= ~9.5 ms (7B) / ~9.8 ms (32B): reachable from fibre and good cable to an in-metro GPU")
    add("C17", "placement", "user-owned cloud VM in the provider's region acts as the client",
        "BENDS trust: the VM's operator sees plaintext (a trusted third party); ruled out by the user",
        (T["7B"], T["32B"]), "text only on the WAN", "the VM's (8 vCPU)", tok_s("7B", 0.5, gw="target"),
        tok_s("32B", 0.5, gw="target", tp=2), {"7B": E, "32B": E}, "killed",
        "ruled out by the user (2026-11-28); RTT 0.5 ms in-region would give ~26x")
    add("C18", "placement", "the same relay inside a confidential VM (SEV-SNP / TDX)", "violates no trusted "
        "hardware", (T["7B"], T["32B"]), "text only", "the VM's", tok_s("7B", 0.5, gw="target"),
        tok_s("32B", 0.5, gw="target", tp=2), {"7B": E, "32B": E}, "excluded", "trusted hardware")
    add("C19", "placement", "user's home box (NAS / router with GPU) as relay", "weight-free rule: the box is a "
        "client device", (T["7B"], T["32B"]), round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"],
        {"7B": E, "32B": E}, "killed", "its RTT to the GPU is the same last mile; holding weights there is the "
        "cancelled weight-split")
    add("C20", "placement", "the user's GPU co-located in the provider's data centre", "trust in the DC operator; "
        "not a consumer setup", (T["7B"], T["32B"]), "-", "-", tok_s("7B", 0.5, gw="target"),
        tok_s("32B", 0.5, gw="target", tp=2), {"7B": E, "32B": E}, "killed", "same trust bend as C17, worse product")
    add("C21", "placement", "split rows / shares across two providers", "violates no non-collusion",
        (T["7B"], T["32B"]), "-", "-", b["7B"], b["32B"], {"7B": E, "32B": E}, "excluded", "non-collusion")
    # --- hybrids
    add("C22", "hybrid", "on-device small model + hosted big model, per-token routing", "violates weight-free "
        "client; routing leaks unless padded", (T["7B"], T["32B"]), "-", "a local model", b["7B"], b["32B"],
        {"7B": E, "32B": E}, "killed", "padded to a public schedule it saves nothing; unpadded it leaks; and it "
        "needs client weights")
    add("C23", "hybrid", "weight-split / layer offload (client computes some linears)", "violates the updated "
        "weight-free rule", ("L", "L"), "-", "36 % of the weights per token", 1.6, 0.69, {"7B": E, "32B": E},
        "killed", "cancelled by the coordinator (2026-11-28)")
    # --- product
    add("C24", "product", "lockstep fan-out of independent requests, P = 4 (S1)",
        "all; exact per row; per-token client work unchanged", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's per token (x P per second, over cores)",
        fo[("7B", "unl")]["tok_s"], fo[("32B", "unl")]["tok_s"], {"7B": E, "32B": E}, "survives",
        f"aggregate; per answer unchanged. 1G fibre {fo[('7B', 'fib')]['tok_s']:.2f} / "
        f"{fo[('32B', 'fib')]['tok_s']:.2f}; cable 1000/50 {fo[('7B', 'cab')]['tok_s']:.2f} / "
        f"{fo[('32B', 'cab')]['tok_s']:.2f} (upload-bound)")
    add("C25", "product", "parallel answer streams (outline-then-expand) on S1's transport",
        "bends answer-equivalence", (T["7B"], T["32B"]), round(mb_per_token("7B"), 1), "as S1", "sibling",
        "sibling", {"7B": "[sibling]", "32B": "[sibling]"}, "orthogonal",
        "covered by a sibling study; S1's staggered groups and dummy-row padding are the transport it would use")
    add("C26", "product", "streaming partial answers / reading-speed pacing", "all", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's", b["7B"], b["32B"], {"7B": E, "32B": E}, "killed",
        "already streamed; 0.87 tok/s is below reading speed (~4-6 tok/s), so pacing hides nothing")
    ta = _load("typeahead_model")
    lk_f = fs.Link(RTT, 1000, 1000)
    t7, t32 = ta.ttft("7B", 100, lk_f), ta.ttft("32B", 100, lk_f)
    add("C27", "product", "typing-ahead prefill (padded slots while composing)", "all if padded to c rows per "
        "slot (section 8); unpadded it leaks keystroke cadence and edits", (T["7B"], T["32B"]), "c x 15.6 / s",
        "today's per row", b["7B"], b["32B"], {"7B": E, "32B": E}, "orthogonal",
        f"TTFT, not tok/s: 100-token prompt on 1G fibre {t7['today_s']:.0f} s -> {t7['typing_ahead_s']:.1f} s (7B), "
        f"{t32['today_s']:.0f} s -> {t32['typing_ahead_s']:.1f} s (32B); padded c = 1-2 rows/s needs 47-93 Mbit/s "
        "up at 7B: fibre only")
    sm = _load("streaming_model")
    s100 = fs.Link(RTT, 100, 100)
    add("C29", "transport", "sub-vector streaming within and across trips (cut-through at SiLU / KV groups)",
        "all (checks deferred to the trip's last chunk, before any release)", (T["7B"], T["32B"]),
        round(mb_per_token("7B"), 1), "today's, chunked", sm.tok_s("7B", lk_f, "cut"), sm.tok_s("32B", lk_f, "cut"),
        {"7B": E, "32B": E}, "orthogonal",
        f"1G fibre x{sm.tok_s('7B', lk_f, 'cut') / sm.tok_s('7B', lk_f, 'frame'):.2f}, 100/100 "
        f"x{sm.tok_s('7B', s100, 'cut') / sm.tok_s('7B', s100, 'frame'):.2f} (7B); bounded by 1.5x; "
        "within one trip a GEMV cannot overlap up and down; the lane is frame-based today")
    add("C30", "placement", "GPUs inside ISP networks (MEC / access edge)", "ruled out by the user (not "
        "commercially feasible)", (T["7B"], T["32B"]), round(mb_per_token("7B"), 1), "today's", tok_s("7B", 3.0),
        tok_s("32B", 3.0), {"7B": E, "32B": E}, "killed", "ruled out by the user (2026-11-28); RTT ~3 ms")
    add("C28", "protocol", "speculation (strict, T tokens per pass)", "excluded by the user", (T["7B"], T["32B"]),
        "-", "a draft", "x1.5-2.8", "x1.5-2.8", {"7B": "[pgw]", "32B": "[pgw]"}, "excluded",
        "known multiplier (consumer-round-trips.md sec. 9)")
    return rows


def survivors_detail() -> dict[str, Any]:
    fs = _fs()
    rtm = fs.ensure_shapes()
    out: dict[str, Any] = {"S1_fanout": {}, "S2_metro_rtt": {}, "stacks": {},
                           "C29_streaming": _load("streaming_model").table(),
                           "C27_typeahead": _load("typeahead_model").table()}
    links = {"unlimited": fs.Link(RTT), "fibre 1000/1000": fs.Link(RTT, 1000, 1000),
             "cable 1000/50": fs.Link(RTT, 1000, 50), "cable 300/30": fs.Link(RTT, 300, 30)}
    for m in (*MODELS, "14B-q3"):
        for ln, lk in links.items():
            for P in (1, 2, 4, 8):
                g, r = fs.best_grouping(m, P, lk)
                lock = fs.simulate(m, P, 1, lk, cores=4)
                out["S1_fanout"][f"{m} | {ln} | P={P}"] = {"tok_s": r["tok_s"], "groups": g,
                                                           "tok_s_one_group": lock["tok_s"],
                                                           "up_util": r["up_util"], "down_util": r["down_util"]}
        # masks fetched online during the chat (direct K56 estimate: 1.43x up, 1.67x down of a K32 pks-v3 slot)
        if m in MODELS:
            mu, md = rtm.mask_bytes_per_slot(m)
            r = fs.best_grouping(m, 4, links["fibre 1000/1000"], mask_bytes=(1.43 * mu, 1.67 * md))[1]
            out["S1_fanout"][f"{m} | fibre 1000/1000 | P=4 | masks online"] = {"tok_s": r["tok_s"]}
        for rtt in (2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0):
            out["S2_metro_rtt"][f"{m} | {rtt:g} ms"] = tok_s(m, rtt)
    for m in (*MODELS, "14B-q3"):
        g, r = fs.best_grouping(m, 4, fs.Link(8.0, 1000, 1000))
        out["stacks"][f"S1 P=4 x S2 8 ms, fibre | {m}"] = r["tok_s"]
    # RTT that gives 2x the 20 ms baseline
    for m in MODELS:
        goal = 2 * tok_s(m)
        lo, hi = 0.1, 20.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if tok_s(m, mid) >= goal else (lo, mid)
        out["S2_metro_rtt"][f"{m} | RTT for 2x"] = lo
    return out


def _fmt(v: Any) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(_HERE / "results" / "design_numbers.json"))
    args = ap.parse_args()
    rows = candidates()
    for r in rows:
        t = r["tok_s"]
        print(f"{r['id']} {r['verdict']:10s} 7B {_fmt(t['7B']):>8s} 32B {_fmt(t['32B']):>8s}  {r['name']}")
    det = survivors_detail()
    print(json.dumps(det, indent=1))
    Path(args.json).write_text(json.dumps({"candidates": rows, "survivors": det}, indent=1, default=str))


if __name__ == "__main__":
    main()
