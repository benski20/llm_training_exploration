"""Interleaved A/B of lane_token_bench over environment settings.

ab.py MODEL ROUNDS [--bench-arg value ...] label:K=V,K=V ...
"""
import json
import os
import statistics
import subprocess
import sys

LINK = os.environ.get("AB_LINK", "loopback")
model, rounds = sys.argv[1], int(sys.argv[2])
extra: list[str] = []
cfgs = []
args = sys.argv[3:]
i = 0
while i < len(args):
    a = args[i]
    if a.startswith("--"):
        extra.append(a)
        if i + 1 < len(args) and not args[i + 1].startswith("--") and ":" not in args[i + 1]:
            extra.append(args[i + 1])
            i += 1
    else:
        label, _, kv = a.partition(":")
        cfgs.append((label, dict(x.split("=", 1) for x in kv.split(",") if x)))
    i += 1
res: dict[str, list] = {c[0]: [] for c in cfgs}
base = ["--tokens", "6", "--warm-tokens", "2", "--stub-us", "150", "--read-spin-us", "1000",
        "--spin-auto-us", "4000", "--modes", "tls"]
for _r in range(rounds):
    for label, env in cfgs:
        out = subprocess.run([sys.executable, "benchmarks/lane_token_bench.py", "--model", model, "--link",  # noqa: S603
                              LINK, "--repeat", "1", *base, *extra],
                             env={**os.environ, **env}, capture_output=True, text=True)
        try:
            d = json.loads(out.stdout[out.stdout.index("{\n"):])
        except Exception:
            print(out.stdout[-500:], out.stderr[-2000:])
            raise
        res[label].append(d["links"][LINK]["median"])
for label, v in res.items():
    for mode in v[0]:
        kinds = {k: round(statistics.median(x[mode]["kind_us"][k] for x in v), 1) for k in v[0][mode]["kind_us"]}
        trips = sorted(x[mode]["trip_us"] for x in v)
        print(f"{label:>12} {mode:>5}: trip median {statistics.median(trips):6.1f} min {trips[0]:6.1f}  {kinds}")
print("load", os.getloadavg())
