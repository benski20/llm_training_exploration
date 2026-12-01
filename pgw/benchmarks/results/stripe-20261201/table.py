#!/usr/bin/env python3
"""Print the tables of this directory's README from the JSON lines ``run_matrix.py`` wrote.

    python benchmarks/results/stripe-20261201/table.py benchmarks/results/stripe-20261201/matrix.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from typing import Any


def main() -> None:
    cells: dict[tuple[str, int], dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    for path in sys.argv[1:]:
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                cells[(d["link"], d["rows"])][(d["connections"], d["threshold"])] = d
    for (link, rows), by in sorted(cells.items()):
        base = by.get((1, 0))
        for (conns, thr), d in sorted(by.items()):
            runs = d["trip_us_runs"]
            gain = f"{100 * (d['trip_us'] / base['trip_us'] - 1):+.0f} %" if base and conns > 1 else ""
            print(f"| {link} | {rows} | {conns} | {thr or 'default'} | {d['trip_us']:.0f} "
                  f"| {min(runs):.0f}-{max(runs):.0f} "
                  f"| {d.get('bytes_us', float('nan')):.0f} | {gain} | {d['striped_up_frac']:.2f} / "
                  f"{d['striped_down_frac']:.2f} |")


if __name__ == "__main__":
    main()
