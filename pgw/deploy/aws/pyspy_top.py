#!/usr/bin/env python3
"""Top leaf frames and top inclusive frames per thread of a ``py-spy record --format raw --threads`` file."""

from __future__ import annotations

import collections
import sys


def main(path: str, top: int = 22) -> int:
    threads: dict[str, int] = collections.Counter()
    leaf: dict[str, dict[str, int]] = collections.defaultdict(collections.Counter)
    incl: dict[str, dict[str, int]] = collections.defaultdict(collections.Counter)
    with open(path, errors="replace") as f:
        for line in f:
            stack, _, n = line.rstrip().rpartition(" ")
            if not n.isdigit():
                continue
            frames = stack.split(";")
            th = frames[0][:60]
            threads[th] += int(n)
            leaf[th][frames[-1][:110]] += int(n)
            for fr in set(frames[1:]):
                incl[th][fr[:110]] += int(n)
    total = sum(threads.values()) or 1
    print(f"samples {total}")
    for th, n in sorted(threads.items(), key=lambda kv: -kv[1])[:6]:
        print(f"\n== {th}: {n} samples ({100 * n / total:.0f} % of all)")
        print(" leaf:")
        for fr, c in leaf[th].most_common(top):
            print(f"  {100 * c / n:5.1f} %  {fr}")
        print(" inclusive:")
        for fr, c in incl[th].most_common(top + 14):
            print(f"  {100 * c / n:5.1f} %  {fr}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
