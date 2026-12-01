#!/usr/bin/env python3
"""Block until process PID looks like a client that is decoding: one thread at >= 70 % of a core while the whole
process uses <= 3 cores (start-up runs many threads at once), ``--hold`` seconds in a row. Exit 1 on timeout.

Python 3.12 does not give its threads kernel names, so the decode thread cannot be found by name. Stdlib only.

    wait_decoding.py PID [--hold 6] [--timeout 900]
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def ticks(pid: int) -> dict[str, int]:
    out = {}
    try:
        for t in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{t}/stat") as f:
                    p = f.read().rsplit(")", 1)[1].split()
                out[t] = int(p[11]) + int(p[12])  # utime + stime
            except (OSError, IndexError, ValueError):
                pass
    except OSError:
        pass
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pid", type=int)
    ap.add_argument("--hold", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=900.0)
    a = ap.parse_args(argv)
    hz = os.sysconf("SC_CLK_TCK")
    end = time.time() + a.timeout
    run = 0
    prev = ticks(a.pid)
    while time.time() < end:
        time.sleep(1.0)
        cur = ticks(a.pid)
        if not cur:
            return 1
        d = [cur[t] - prev.get(t, cur[t]) for t in cur]
        prev = cur
        run = run + 1 if d and max(d) >= 0.7 * hz and sum(d) <= 3.0 * hz else 0
        if run >= a.hold:
            return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
