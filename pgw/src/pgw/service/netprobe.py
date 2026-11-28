"""``/v1/netprobe``: the speed test behind the client's line check (``pgw sdk netcheck``, PGW Chat's line check).

    GET  /v1/netprobe?bytes=N   N zero bytes (N <= 16 MiB)
    POST /v1/netprobe           reads and discards the body (<= 16 MiB), answers its length

Nothing of anyone's data is involved: the payloads are zeros both ways, and nothing is logged or stored. The route
is unauthenticated (the check runs before or without a key), so it is bounded: at most :data:`MAX_BYTES` per
request and :data:`BUDGET_BYTES` per client address per :data:`WINDOW_S` (both directions counted; over it, 429).
``PGW_SERVICE_NETPROBE=0`` turns it off (404).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

__all__ = ["BUDGET_BYTES", "MAX_BYTES", "WINDOW_S", "ProbeBudget", "add_netprobe_route"]

MAX_BYTES = 16 << 20
BUDGET_BYTES = 512 << 20
WINDOW_S = 60.0
_ZEROS = bytes(1 << 20)


class ProbeBudget:
    """Bytes per client address in a fixed window (a few thousand addresses at most are kept)."""

    def __init__(self, budget: int = BUDGET_BYTES, window_s: float = WINDOW_S, max_clients: int = 4096) -> None:
        self.budget, self.window_s, self.max_clients = budget, window_s, max_clients
        self._used: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def take(self, client: str, nbytes: int, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            start, used = self._used.get(client, (now, 0))
            if now - start >= self.window_s:
                start, used = now, 0
            if used + nbytes > self.budget:
                return False
            if client not in self._used and len(self._used) >= self.max_clients:
                self._used = {k: v for k, v in self._used.items() if now - v[0] < self.window_s}
                if len(self._used) >= self.max_clients:
                    return False
            self._used[client] = (start, used + nbytes)
            return True


def enabled() -> bool:
    return os.environ.get("PGW_SERVICE_NETPROBE", "1").strip().lower() not in ("0", "false", "no", "off")


def add_netprobe_route(app: Any, budget: ProbeBudget | None = None) -> None:
    from starlette.requests import Request
    from starlette.responses import PlainTextResponse, Response, StreamingResponse

    if not enabled():
        return
    bud = budget or ProbeBudget()

    async def netprobe(request: Request) -> Response:
        client = request.client.host if request.client else "?"
        headers = {"Cache-Control": "no-store"}
        if request.method == "GET":
            try:
                n = int(request.query_params.get("bytes", str(1 << 20)))
            except ValueError:
                return PlainTextResponse("bytes: an integer", status_code=400, headers=headers)
            if not 0 <= n <= MAX_BYTES:
                return PlainTextResponse(f"bytes: 0..{MAX_BYTES}", status_code=400, headers=headers)
            if not bud.take(client, n):
                return PlainTextResponse("probe budget exceeded", status_code=429, headers=headers)

            async def body() -> Any:
                left = n
                while left:
                    k = min(left, len(_ZEROS))
                    yield _ZEROS[:k]
                    left -= k

            headers["Content-Length"] = str(n)
            return StreamingResponse(body(), media_type="application/octet-stream", headers=headers)
        declared = request.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > MAX_BYTES):
            return PlainTextResponse(f"body: at most {MAX_BYTES} bytes", status_code=413, headers=headers)
        got = 0
        async for chunk in request.stream():
            got += len(chunk)
            if got > MAX_BYTES:
                return PlainTextResponse(f"body: at most {MAX_BYTES} bytes", status_code=413, headers=headers)
        if not bud.take(client, got):
            return PlainTextResponse("probe budget exceeded", status_code=429, headers=headers)
        return PlainTextResponse(str(got), headers=headers)

    app.add_route("/v1/netprobe", netprobe, methods=["GET", "POST"], include_in_schema=False)
