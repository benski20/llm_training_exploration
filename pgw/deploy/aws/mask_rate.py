#!/opt/pgw/bin/python
"""Mask supply of this client while it does not decode: slots/s of the local factory (or of a mask box), and the
size of a slot on disk.

    PGW_API_KEY=... mask_rate.py --model qwen2.5-32b-instruct --cache /workspace/pgw-client --seconds 150 \
        [--mask-store-gb 16] [--mask-threads N] [--preview] --json out.json

The stock (``status()["models"][model]["masks_available"]``) is sampled every second; it grows by whole segments.
The rate is taken between the first and the last growth step seen (so a partial segment at either end does not
count); the slot size is the growth of the store directory divided by the slots made. The key is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def du_bytes(p: Path) -> int:
    r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, check=False)  # noqa: S603, S607
    return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", default="/workspace/pgw-client")
    ap.add_argument("--seconds", type=float, default=150.0)
    ap.add_argument("--mask-store-gb", type=float, default=16.0)
    ap.add_argument("--mask-threads", type=int, default=0)
    ap.add_argument("--mask-scheme", default="plain")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    if args.preview:
        from pgw.sdk.options import PREVIEW_ENV

        os.environ[PREVIEW_ENV] = args.model
    from pgw import OpenAI

    kw: dict[str, Any] = {"cache_dir": Path(args.cache) / "c", "state_dir": Path(args.cache) / "s",
                          "mask_store_gb": args.mask_store_gb, "mask_scheme": args.mask_scheme}
    if args.mask_threads:
        kw["mask_threads"] = args.mask_threads
    c = OpenAI(api_key=os.environ["PGW_API_KEY"], **kw)
    c.warmup(args.model)

    def stock() -> int:
        try:
            return int(c.status()["models"][args.model].get("masks_available") or 0)
        except Exception:
            return 0

    store = Path(args.cache)
    t0, n0, b0 = time.monotonic(), stock(), du_bytes(store)
    steps: list[tuple[float, int]] = []
    last = n0
    while time.monotonic() - t0 < args.seconds:
        time.sleep(1.0)
        n = stock()
        if n > last:
            steps.append((round(time.monotonic() - t0, 1), n))
            print(f"[{steps[-1][0]:6.1f} s] stock {last} -> {n}", flush=True)
        last = n
    b1 = du_bytes(store)
    out: dict[str, Any] = {"model": args.model, "seconds": args.seconds, "stock_start": n0, "stock_end": last,
                           "steps": steps, "cpus": os.cpu_count(), "mask_threads": args.mask_threads or "default",
                           "mask_box": bool(os.environ.get("PGW_MASK_BOX"))}
    if len(steps) >= 2:
        made = steps[-1][1] - steps[0][1]
        out["slots_per_s"] = round(made / (steps[-1][0] - steps[0][0]), 2)
    if last > n0:
        out["mb_per_slot_on_disk"] = round((b1 - b0) / (last - n0) / 1e6, 2)
    try:
        st = c.status()["models"][args.model]
        out["status"] = {k: v for k, v in st.items() if k.startswith(("mask", "factory", "schedule", "ring"))}
    except Exception as exc:  # the rate above is the result; the status is extra
        out["status_error"] = type(exc).__name__
    c.close()
    print(json.dumps({k: v for k, v in out.items() if k != "status"}), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
