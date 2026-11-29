#!/usr/bin/env python3
"""The provider's public endpoints from a client's side, TLS pinned to the provider CA (run on a client pod):
``/healthz``, ``/readyz``, ``/pgw/v1/models``, the developer console page (``/platform/``), and the line check
(``pgw.sdk.netcheck``: idle / loaded RTT, throughput through ``/v1/netprobe``, advice). Nothing secret is sent.

    python endpoint_probe.py https://203.0.113.7:41234 --ca-sha256 <64 hex> --out probe.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtt_probe import _pinned_context


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url")
    ap.add_argument("--ca-sha256", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from urllib.parse import urlsplit

    u = urlsplit(a.url)
    ctx, _ = _pinned_context(u.hostname or "", u.port or 443, a.ca_sha256)
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    res: dict[str, object] = {"url": a.url, "t": time.time()}
    for path in ("/healthz", "/readyz", "/pgw/v1/models", "/platform/"):
        t0 = time.perf_counter()
        try:
            with opener.open(a.url.rstrip("/") + path, timeout=20) as r:
                body = r.read()
                res[path] = {"status": r.status, "bytes": len(body), "ms": round((time.perf_counter() - t0) * 1e3, 1),
                             "head": body[:120].decode("utf-8", "replace")}
        except urllib.error.HTTPError as exc:
            res[path] = {"status": exc.code, "ms": round((time.perf_counter() - t0) * 1e3, 1)}
        except Exception as exc:
            res[path] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        from pgw.sdk.netcheck import format_report, line_check

        rep = line_check(a.url, ssl_context=ctx)
        res["line_check"] = rep.as_dict()
        print(format_report(rep), flush=True)
    except Exception as exc:
        res["line_check"] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "line_check"}, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
