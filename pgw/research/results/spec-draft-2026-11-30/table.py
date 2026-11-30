import json, sys
r = json.load(open(sys.argv[1]))
print("meta:", {k: v for k, v in r["meta"].items()}, "skipped:", r.get("skipped"))
hdr = "| method | k | workload | tok/ans | passes/ans | tok/pass | identical | cap hits | draft fwd/ans | GSM ok | trips49 | trips57 | net@0.5ms (49/57) | net@5ms (49/57) | net@26ms (49/57) | wall s/ans |"
print(hdr); print("|" + "---|" * hdr.count("|")[:-1] if False else "|" + "---|" * (hdr.count("|") - 1))
for name, s in r["settings"].items():
    if "error" in s:
        print(f"| {name} | ERROR {s['error'][:80]} |"); continue
    for wl, m in s["summary"].items():
        p = m["passes_per_answer"]
        t49, t57 = p * 49, p * 57
        f = lambda rtt: f"{t49 * rtt / 1000:.2f}/{t57 * rtt / 1000:.2f}s"
        meth = {"plain": "plain greedy", "pld": "prompt lookup", "assist": f"draft {str(s['draft']).split('-')[1] if s['draft'] else ''} {s['schedule']}"}[s["kind"]]
        print(f"| {meth} | {s['k'] or '-'} | {wl} | {m['tokens_per_answer']:.1f} | {p:.1f} | {m['tokens_per_pass']:.2f} | "
              f"{m['identical']}/{m['n']} | {m['hit_cap']} | {m['draft_passes_per_answer']:.0f} | {m.get('correct', '-')} | "
              f"{t49:.0f} | {t57:.0f} | {f(0.5)} | {f(5)} | {f(26)} | {m['wall_s_per_answer']:.1f} |")
for name, s in r["settings"].items():
    for wl, rows in s.get("rows", {}).items():
        bad = [(x["i"], x.get("first_diff"), x.get("len_ref")) for x in rows if not x["identical"]]
        if bad: print("nonidentical", name, wl, bad)
