#!/usr/bin/env python3
"""What ``jobs/serve_restart.sh`` prints about the path a long-running client is on (stdlib only).

    pgw sdk status --no-masks --json ... | serve_restart_report.py path LABEL MODEL OUT_DIR
    serve_restart_report.py verdict OUT_DIR

``path`` reads the client's status (written by the client after every answer and whenever its fast lane is lost
or back) and prints one line: the lane state, the native flags (``trip_engine``, ``trip_native``,
``decode_native``), the round trips on the lane and on the slower channel since the previous ``path`` line, the
outages / recoveries / attempts and the fallback reasons. It appends the same as JSON to ``OUT_DIR/path.jsonl``.

``verdict`` reads ``OUT_DIR/measure.txt`` (the ``<label>: median <x> tokens/s`` lines of the job) and
``path.jsonl`` and prints ``RESULT serve-restart: ... PASS|FAIL``. PASS: 60 s after the restart the same process
answers at 0.8 of its earlier speed or better, every round trip of that measurement was on the lane, and the
native flags are what they were before. Exit 0 either way (the job's log carries the line).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

FLAGS = ("trip_engine", "trip_native", "decode_native")
#: after / before tokens per second at or above which the speed counts as back
BACK_RATIO = 0.8


def model_status(report: Any, model: str) -> dict[str, Any]:
    """The model's entry of ``pgw sdk status --json`` (the newest session that has it)."""
    found: dict[str, Any] = {}
    for s in (report.get("sessions") or []) if isinstance(report, dict) else []:
        m = ((s.get("status") or {}).get("models") or {}).get(model)
        if isinstance(m, dict) and float(m.get("updated_at") or 0) >= float(found.get("updated_at") or 0):
            found = m
    return found


def path_record(label: str, m: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    h: dict[str, Any] = m["lane_health"] if isinstance(m.get("lane_health"), dict) else {}
    n: dict[str, Any] = m["native"] if isinstance(m.get("native"), dict) else {}
    trips, slow = int(h.get("trips") or 0), int(h.get("fallbacks") or 0)
    dt, ds = trips - int(prev.get("trips") or 0), slow - int(prev.get("fallbacks") or 0)
    return {"label": label, "lane": m.get("lane"), "lane_state": h.get("state"), "reason": h.get("reason"),
            **{k: n.get(k) for k in FLAGS}, "trips": trips, "fallbacks": slow, "lane_trips": dt,
            "slow_channel_trips": ds, "lane_share": round(dt / (dt + ds), 4) if dt + ds > 0 else None,
            "outages": h.get("outages"), "recoveries": h.get("recoveries"),
            "recover_attempts": h.get("recover_attempts"), "fallback_reasons": h.get("fallback_reasons"),
            "slow_path": m.get("slow_path"), "last_tokens_per_s": (m.get("speed") or {}).get("tokens_per_s")}


def path_line(r: dict[str, Any]) -> str:
    share = "n/a" if r["lane_share"] is None else f"{100.0 * r['lane_share']:.1f} %"
    line = (f"path {r['label']}: lane={r['lane']} " + " ".join(f"{k}={r[k]}" for k in FLAGS)
            + f" | since the last path line: {r['lane_trips']} round trips on the lane, {r['slow_channel_trips']} "
            f"on the slower channel (lane share {share}) | outages {r['outages']}, recoveries {r['recoveries']}, "
            f"attempts {r['recover_attempts']} | fallback reasons {r['fallback_reasons']}")
    if r.get("slow_path"):
        line += f" | SLOW PATH: {r['slow_path']}"
    return line


def verdict(measure_text: str, records: list[dict[str, Any]]) -> tuple[bool, str]:
    med = {m.group(1): float(m.group(2))
           for m in re.finditer(r"^(\S+): median ([0-9.]+) tokens/s", measure_text, re.M)}
    by = {r["label"]: r for r in records}
    first, last = by.get("before") or {}, by.get("after-restart-plus-60s") or {}
    b, a = med.get("before"), med.get("after-restart-plus-60s")
    flags = bool(first) and all(last.get(k) == first.get(k) for k in FLAGS)
    on_lane = (last.get("lane") == "open" and last.get("slow_channel_trips") == 0
               and int(last.get("lane_trips") or 0) > 0)
    ok = bool(b and a and a >= BACK_RATIO * b and on_lane and flags)

    def share(r: dict[str, Any]) -> str:
        return "n/a" if r.get("lane_share") is None else f"{100.0 * r['lane_share']:.1f} %"

    return ok, (f"RESULT serve-restart: before {b} tokens/s, right after the restart {med.get('after-restart')} "
                f"tokens/s, 60 s later {a} tokens/s; lane 60 s later: {last.get('lane')} ({share(last)} of the round "
                f"trips on it; before: {share(first)}); native flags unchanged: {flags}; outages "
                f"{last.get('outages')}, recoveries {last.get('recoveries')}; fallback reasons "
                f"{last.get('fallback_reasons')}: {'PASS' if ok else 'FAIL'}")


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "path":
        label, model, out = argv[1], argv[2], Path(argv[3])
        try:
            m = model_status(json.load(sys.stdin), model)
        except ValueError:
            print(f"path {label}: the client's status is not readable yet", flush=True)
            return 0
        prev_file = out / "path-prev.json"
        try:
            prev = json.loads(prev_file.read_text())
        except (OSError, ValueError):
            prev = {}
        rec = path_record(label, m, prev)
        prev_file.write_text(json.dumps({"trips": rec["trips"], "fallbacks": rec["fallbacks"]}))
        with (out / "path.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(path_line(rec), flush=True)
        return 0
    if len(argv) == 2 and argv[0] == "verdict":
        out = Path(argv[1])
        try:
            records = [json.loads(x) for x in (out / "path.jsonl").read_text().splitlines() if x.strip()]
            text = (out / "measure.txt").read_text()
        except (OSError, ValueError) as exc:
            print(f"RESULT serve-restart: no measurements to judge ({type(exc).__name__}): FAIL", flush=True)
            return 0
        print(verdict(text, records)[1], flush=True)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
