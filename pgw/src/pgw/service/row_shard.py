"""Provider side of the row split (``PGW_SERVICE_ROW_SHARD="i/n"``; ``docs/sdk/row-split.md``).

A service with ``row_shard = "i/n"`` loads output-row slice ``i`` of ``n`` of every int8 weight
(:class:`pgw.service.ModelRegistry`) and answers every product with that slice of the result. It says so in its
model list (``row_shard`` of each model, with the slices' sizes) and in every lane ticket.

A client of a row split names the shard it expects from this provider on every request that leads to a product:
``PGW-Row-Shard: i/n`` on ``POST /pgw/v1/compute``, on the stream channel's WebSocket handshake and on
``POST /pgw/v1/lane/open`` (every lane connection needs a ticket from it, so every lane trip is covered).
:class:`RowShardGuard` refuses, before authentication or any other work,

* a request that names another shard or another shard count than this service's (the client would put slices
  together that do not belong together; its integrity check would reject the result, but the mistake is refused
  here, where it is cheap and says what is wrong), and
* on a shard of a split (``n > 1``), a request that names none (a client that expects the whole product).

A service that holds the whole model (``0/1``, the default) accepts requests without the header, as before.
The header carries two small public numbers: the layout the operator configured.
"""

from __future__ import annotations

from typing import Any

from pgw.core.errors import ProtocolError
from pgw.core.rowsplit import ROW_SHARD_HEADER, format_row_shard

__all__ = ["GUARDED_PATHS", "RowShardGuard"]

#: Requests that lead to a product (compute, the stream channel, lane tickets).
GUARDED_PATHS = frozenset({"/pgw/v1/compute", "/pgw/v1/stream", "/pgw/v1/lane/open"})


class RowShardGuard:
    """ASGI middleware: see the module docstring. ``shard`` is this service's ``(i, n)``."""

    def __init__(self, app: Any, shard: tuple[int, int] = (0, 1)):
        self.app = app
        self.shard = (int(shard[0]), int(shard[1]))
        self._own = format_row_shard(self.shard).encode("ascii")
        self._name = ROW_SHARD_HEADER.lower().encode("ascii")

    def _refusal(self, scope: Any) -> ProtocolError | None:
        got: bytes | None = None
        for k, v in scope.get("headers") or ():
            if k == self._name:
                got = bytes(v).strip()
                break
        if got is None:
            if self.shard[1] == 1:
                return None
            return ProtocolError(
                f"this service holds shard {self._own.decode()} of a row split: it answers only clients that "
                f"use the split (they send {ROW_SHARD_HEADER})", details={"row_shard": self._own.decode()})
        if got.replace(b" ", b"") == self._own:
            return None
        return ProtocolError(
            f"row split layout mismatch: this service holds shard {self._own.decode()}, the request expects "
            "another one", details={"row_shard": self._own.decode(), "expected": got[:16].decode("ascii", "replace")})

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") in ("http", "websocket") and scope.get("path") in GUARDED_PATHS:
            exc = self._refusal(scope)
            if exc is not None:
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008, "reason": "row split layout mismatch"})
                    return
                from starlette.responses import Response

                from pgw.wire.server import error_headers, error_response_bytes

                status, body = error_response_bytes(exc, None, json_body=True)
                resp = Response(content=body, status_code=status, media_type="application/json",
                                headers=error_headers(exc))
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)
