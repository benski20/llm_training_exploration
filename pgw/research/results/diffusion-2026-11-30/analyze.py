"""Cost-model table from results.json (Kaggle run). trips/pass = 2*L+1 (L=28 for both Qwen2.5-7B and Dream-7B -> 57);
pgw fast variant = 49/pass."""
import json, sys, statistics as st

r = json.load(open(sys.argv[1]))
for extra in sys.argv[2:]:      # merge Dream settings from other kernels (same questions)
    e = json.load(open(extra))
    r["dream"] += e["dream"]
    r["meta"]["steps"] = sorted(set(r["meta"]["steps"]) | set(e["meta"].get("dream_settings_done", e["meta"]["steps"])))
L = 28
TP, TP_FAST = 2 * L + 1, 49
RTTS = [0.5, 5, 26]
GEN = r["meta"]["gen_len"]
SPEC_TPP, SPEC_K = 3.5, 4   # spec decoding: 3.5 accepted tokens per pass; assumed verify width k+1 = 5 rows

dream = r["dream"]
qids = sorted({d["i"] for d in dream})  # settings each report their own n
qw = {q["i"]: q for q in r["qwen"]}
rows = []


def row(name, acc, n, passes, trips, mask_rows, wall, extra=""):
    rows.append((name, acc, n, passes, trips, mask_rows, wall, extra))


def summarize(sub_q):
    qq = [qw[i] for i in sub_q]
    acc = sum(q["correct"] for q in qq) / len(qq)
    T = st.mean(q["gen_tokens"] for q in qq); P = st.mean(q["prompt_len"] for q in qq)
    wall = st.mean(q["wall_s"] for q in qq)
    return acc, T, P, wall, len(qq)


for label, sub in (("all", sorted(qw)), ("dream-subset", qids)):
    if not sub:
        continue
    acc, T, P, wall, n = summarize(sub)
    p = T + 1
    row(f"Qwen2.5-7B AR greedy [{label}]", acc, n, p, p * TP, P + T, wall, f"T={T:.0f} P={P:.0f}")
    row(f"  same, fast variant 49/pass [{label}]", acc, n, p, p * TP_FAST, P + T, wall)
    ps = T / SPEC_TPP + 1
    row(f"  AR + spec 3.5 tok/pass [{label}]", acc, n, ps, ps * TP, P + (T / SPEC_TPP) * (SPEC_K + 1), None,
        "rows assume k=4 verify width; draft cost not counted")
    row(f"  AR + spec, fast variant [{label}]", acc, n, ps, ps * TP_FAST, P + (T / SPEC_TPP) * (SPEC_K + 1), None)

for s in r["meta"]["steps"]:
    dd = [d for d in dream if d["steps"] == s and d["i"] in qids]
    if not dd:
        continue
    acc = sum(d["correct"] for d in dd) / len(dd)
    P = st.mean(d["prompt_len"] for d in dd); seq = st.mean(d["seq_len"] for d in dd)
    nfe = st.mean(d["nfe"] for d in dd); wall = st.mean(d["wall_s"] for d in dd)
    ct = st.mean(d["content_tokens"] for d in dd)
    row(f"Dream-7B steps={s} (gen {GEN})", acc, len(dd), nfe, nfe * TP, nfe * seq, wall,
        f"rows/pass={seq:.0f} (prompt {P:.0f} + {GEN}), content tok={ct:.0f}")
    row(f"  same, fast variant 49/pass", acc, len(dd), nfe, nfe * TP_FAST, nfe * seq, wall)
    row(f"  hypothetical prompt-cached", acc, len(dd), nfe + 1, (nfe + 1) * TP, P + nfe * GEN, wall,
        "not in official code")

hdr = "| setting | acc | n | passes | trips | mask rows | net @0.5ms | net @5ms | net @26ms | wall s (plaintext 2xT4) | notes |"
print(hdr); print("|" + "---|" * 11)
for name, acc, n, p, t, m, w, ex in rows:
    nets = " | ".join(f"{t * x / 1000:.2f} s" for x in RTTS)
    print(f"| {name} | {acc:.0%} | {n} | {p:.0f} | {t:.0f} | {m:.0f} | {nets} | {'' if w is None else f'{w:.1f}'} | {ex} |")

# paired agreement
if qids:
    print("\nper-question correct on dream subset:")
    print("qwen", sum(qw[i]["correct"] for i in qids), "/", len(qids))
    for s in r["meta"]["steps"]:
        print("dream", s, sum(d["correct"] for d in dream if d["steps"] == s and d["i"] in qids), "/", len(qids))
print("meta", {k: v for k, v in r["meta"].items()})
