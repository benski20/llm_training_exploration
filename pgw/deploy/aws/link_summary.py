#!/usr/bin/env python3
"""Print the numbers of a link-test directory (net_probe.py and iperf3 JSON files). Stdlib only."""

from __future__ import annotations

import glob
import json
import sys


def main(d: str) -> int:
    for f in sorted(glob.glob(d + "/netprobe-*.json")):
        with open(f) as fh:
            r = json.load(fh)
        print(f.rsplit("/", 1)[1], {k: r[k] for k in ("down_mbit", "up_mbit", "down4_mbit", "up4_mbit", "token_ms_7b")},
              {k: (v["p50_ms"], v["p90_ms"]) for k, v in r["exchanges"].items()})
    for f in sorted(glob.glob(d + "/iperf3-*.json")):
        try:
            with open(f) as fh:
                e = json.load(fh)["end"]
            print(f.rsplit("/", 1)[1], round(e["sum_received"]["bits_per_second"] / 1e9, 2), "Gbit/s, retransmits",
                  e["sum_sent"].get("retransmits"))
        except (OSError, ValueError, KeyError) as exc:
            print(f.rsplit("/", 1)[1], "unreadable", type(exc).__name__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
