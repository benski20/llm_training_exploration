"""The per-model request gate of the client library: a FIFO readers-writer lock on the event loop.

Ordinary requests take the model *shared* (any number at once; the engine's batching loop interleaves them). A
request that decodes several branches in its own lockstep passes (``n > 1`` alternatives, :mod:`pgw.sdk.alternatives`;
the experimental outline-then-expand answer, :mod:`pgw.sdk.parallel`) takes it *exclusive*: its passes run on the
model's plaintext worker thread outside the batching loop, so nothing else may run on the model meanwhile.

Fairness: waiters are served strictly in arrival order. A waiting exclusive request blocks shared requests that arrive
after it (it is never starved by a stream of short requests), and shared requests that queued behind it start as soon
as it ends (they are never starved by a stream of exclusive ones). Waiting is on futures (no polling), bounded by the
caller's timeout, and cancellable: a cancelled or timed-out waiter leaves the queue and the requests behind it move up.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

__all__ = ["GateTimeoutError", "ModelGate"]


class GateTimeoutError(TimeoutError):
    """The model did not become free within the waiter's timeout."""


@dataclass(eq=False)
class _Waiter:
    exclusive: bool
    fut: asyncio.Future[None]


@dataclass
class ModelGate:
    """FIFO readers-writer gate (see the module docstring). Use from one event loop."""

    shared: int = 0
    exclusive: bool = False
    _queue: deque[_Waiter] = field(default_factory=deque)

    @property
    def waiting(self) -> int:
        return sum(1 for w in self._queue if not w.fut.done())

    def public(self) -> dict[str, Any]:
        return {"shared": self.shared, "exclusive": self.exclusive, "waiting": self.waiting}

    def _free_for(self, exclusive: bool) -> bool:
        return (not self.exclusive and self.shared == 0) if exclusive else not self.exclusive

    def _take(self, exclusive: bool) -> None:
        if exclusive:
            self.exclusive = True
        else:
            self.shared += 1

    def _grant(self) -> None:
        """Wake the waiters at the head of the queue that can run now (in order; stop at the first that cannot)."""
        q = self._queue
        while q:
            w = q[0]
            if w.fut.done():  # cancelled or timed out: gone
                q.popleft()
                continue
            if not self._free_for(w.exclusive):
                return
            q.popleft()
            self._take(w.exclusive)
            w.fut.set_result(None)

    def try_acquire(self, exclusive: bool) -> bool:
        """Take the gate now if nobody waits and it is free for this kind of holder."""
        if self.waiting == 0 and self._free_for(exclusive):
            self._take(exclusive)
            return True
        return False

    async def acquire(self, exclusive: bool, timeout_s: float | None = None) -> None:
        """Take the gate (``exclusive`` or shared), waiting in arrival order for at most ``timeout_s`` seconds.

        Raises:
            GateTimeoutError: not granted in time (the waiter has left the queue).
        """
        if self.try_acquire(exclusive):
            return
        w = _Waiter(exclusive, asyncio.get_running_loop().create_future())
        self._queue.append(w)
        try:
            if timeout_s is None:
                await asyncio.shield(w.fut)
            else:
                async with asyncio.timeout(max(0.0, timeout_s)):
                    await asyncio.shield(w.fut)
        except BaseException as exc:
            if w.fut.done() and not w.fut.cancelled():
                self.release(exclusive)  # granted just as the wait ended: give it back
            else:
                w.fut.cancel()
                with contextlib.suppress(ValueError):
                    self._queue.remove(w)
                self._grant()  # an exclusive waiter at the head may have held shared ones back
            if isinstance(exc, TimeoutError):
                raise GateTimeoutError("the model is busy") from exc
            raise

    def release(self, exclusive: bool) -> None:
        if exclusive:
            self.exclusive = False
        else:
            self.shared = max(0, self.shared - 1)
        self._grant()

    @contextlib.asynccontextmanager
    async def hold(self, exclusive: bool, timeout_s: float | None = None) -> AsyncIterator[None]:
        await self.acquire(exclusive, timeout_s)
        try:
            yield
        finally:
            self.release(exclusive)
