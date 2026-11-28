"""Opt-in traffic pacing and queue-friendly socket options of client TCP lane sockets (docs/sdk/wan.md).

Every decode token moves megabytes per pass in one burst per trip. A sender that pushes a burst at its own line rate
into a slower access link fills the modem's / router's buffer (bufferbloat): later packets, the other direction's
ACKs and every other flow of the household wait behind the queue, and a deep drop-tail buffer that overflows costs
retransmissions. Pacing the upload slightly *below* the measured uplink keeps that queue empty; clamping the
receive window to about two bandwidth-delay products keeps the provider's download burst from building a standing
queue in the ISP's downstream buffer.

Exactness and timing: no byte of the stream changes (the kernel or :class:`Pacer` only spreads the same ``send``
calls over time). Every rate here comes from link settings or measurements (environment variables, normally the
values ``pgw sdk netcheck`` prints), never from data: the time to send ``n`` bytes depends on ``n`` (fixed by the
model shape) and the configured rate only, so pacing adds no content-dependent timing.

Settings (all off unless set; unknown or refused options are skipped silently):

* ``PGW_LANE_PACE_UP_MBIT`` - measured uplink capacity; the socket is paced at ``PGW_LANE_PACE_FRACTION`` (default
  0.95) of it: Linux ``SO_MAX_PACING_RATE`` (kernel pacing, also used by BBR), else a user-space token bucket;
* ``PGW_LANE_PACE_DOWN_MBIT`` + ``PGW_LANE_RTT_MS`` - clamp the advertised receive window (``TCP_WINDOW_CLAMP``) to
  ``2 x`` the bandwidth-delay product (at least 256 KiB), bounding the provider's in-flight data;
* ``PGW_LANE_CC`` - congestion control (``TCP_CONGESTION``), e.g. ``bbr``; ``auto`` = ``prague`` if the kernel has
  it (TCP Prague is the Linux L4S sender: it marks ECT(1)), else ``bbr``, else unchanged;
* ``PGW_LANE_NOTSENT_LOWAT`` - ``TCP_NOTSENT_LOWAT`` in bytes (``1`` = auto, 128 KiB): less unsent data queued in
  the kernel, so the pacing and the congestion controller act on fresh data;
* ``PGW_LANE_PACE_USERSPACE=1`` - force the user-space pacer (the Python channel) even where the kernel paces.

ECN / L4S: Linux and macOS set the ECN bits of TCP packets themselves (``IP_TOS`` writes to the ECN field of a
TCP socket are masked by the kernel), so ECT(1) cannot be requested per socket from user space: it follows from the
congestion control (Prague) or the system's L4S switch (macOS enables L4S by default since 14 / iOS 17; Linux needs
``net.ipv4.tcp_ecn``). The DSCP bits are left alone (most ISPs bleach or ignore them).
"""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

__all__ = ["Pacer", "PacingSettings", "apply_pacing", "pacing_settings"]

#: Linux socket option numbers Python's ``socket`` module does not export.
SO_MAX_PACING_RATE = 47
TCP_WINDOW_CLAMP = getattr(socket, "TCP_WINDOW_CLAMP", 10)
TCP_NOTSENT_LOWAT = getattr(socket, "TCP_NOTSENT_LOWAT", 25)


def _env_float(name: str, lo: float, hi: float) -> float | None:
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    if x != x or x <= 0:  # NaN / off
        return None
    return min(hi, max(lo, x))


@dataclass(frozen=True)
class PacingSettings:
    """What :func:`apply_pacing` sets (``None`` = leave the OS default)."""

    up_mbit: float | None = None
    fraction: float = 0.95
    down_mbit: float | None = None
    rtt_ms: float | None = None
    cc: str | None = None
    notsent_lowat: int | None = None
    userspace: bool = False

    @property
    def active(self) -> bool:
        return any(v is not None for v in (self.up_mbit, self.window_clamp, self.cc, self.notsent_lowat))

    @property
    def pace_bytes_per_s(self) -> int | None:
        """Upload pacing rate in bytes per second (a function of the settings only)."""
        if self.up_mbit is None:
            return None
        return max(1, int(self.up_mbit * self.fraction * 1e6 / 8))

    @property
    def window_clamp(self) -> int | None:
        """Receive-window clamp in bytes: 2 x down BDP, at least 256 KiB (``None`` without both settings)."""
        if self.down_mbit is None or self.rtt_ms is None:
            return None
        bdp = self.down_mbit * 1e6 / 8 * self.rtt_ms / 1e3
        return int(min(1 << 30, max(256 << 10, 2 * bdp)))

    def env(self) -> dict[str, str]:
        """The environment variables that reproduce these settings (what ``pgw sdk netcheck`` suggests)."""
        out: dict[str, str] = {}
        if self.up_mbit is not None:
            out["PGW_LANE_PACE_UP_MBIT"] = f"{self.up_mbit:g}"
            if self.fraction != 0.95:
                out["PGW_LANE_PACE_FRACTION"] = f"{self.fraction:g}"
        if self.down_mbit is not None and self.rtt_ms is not None:
            out["PGW_LANE_PACE_DOWN_MBIT"] = f"{self.down_mbit:g}"
            out["PGW_LANE_RTT_MS"] = f"{self.rtt_ms:g}"
        if self.cc:
            out["PGW_LANE_CC"] = self.cc
        if self.notsent_lowat is not None:
            out["PGW_LANE_NOTSENT_LOWAT"] = str(self.notsent_lowat)
        return out


def pacing_settings() -> PacingSettings:
    """The settings from the ``PGW_LANE_PACE_*`` / ``PGW_LANE_CC`` / ``PGW_LANE_NOTSENT_LOWAT`` environment."""
    cc = os.environ.get("PGW_LANE_CC", "").strip().lower() or None
    if cc is not None and (len(cc) > 15 or not cc.replace("_", "").isalnum()):
        cc = None
    lowat = _env_float("PGW_LANE_NOTSENT_LOWAT", 1, 1 << 30)
    return PacingSettings(
        up_mbit=_env_float("PGW_LANE_PACE_UP_MBIT", 0.1, 400_000),
        fraction=_env_float("PGW_LANE_PACE_FRACTION", 0.5, 1.0) or 0.95,
        down_mbit=_env_float("PGW_LANE_PACE_DOWN_MBIT", 0.1, 400_000),
        rtt_ms=_env_float("PGW_LANE_RTT_MS", 0.05, 2000),
        cc=cc,
        notsent_lowat=None if lowat is None else (128 << 10 if int(lowat) == 1 else int(lowat)),
        userspace=os.environ.get("PGW_LANE_PACE_USERSPACE", "").strip() in ("1", "true", "yes", "on"),
    )


def available_cc() -> list[str]:
    try:
        with open("/proc/sys/net/ipv4/tcp_available_congestion_control") as f:
            return f.read().split()
    except OSError:
        return []


def _set(sock: socket.socket, level: int, opt: int, val: Any) -> bool:
    try:
        sock.setsockopt(level, opt, val)
        return True
    except (OSError, TypeError, ValueError):
        return False


def apply_pacing(sock: socket.socket, s: PacingSettings | None = None) -> dict[str, Any]:
    """Apply ``s`` (default :func:`pacing_settings`) to a connected TCP socket. Returns what took effect, e.g.
    ``{"kernel_pacing": 11875000, "cc": "bbr"}``; ``"userspace_pacing"`` holds the rate the caller must pace at
    with :class:`Pacer` (the kernel could not, or ``PGW_LANE_PACE_USERSPACE``). Never raises."""
    s = s if s is not None else pacing_settings()
    done: dict[str, Any] = {}
    if not s.active:
        return done
    linux = sys.platform.startswith("linux")
    if s.cc:
        want = s.cc
        if want == "auto":
            have = available_cc()
            want = "prague" if "prague" in have else "bbr" if "bbr" in have else ""
        if want and hasattr(socket, "TCP_CONGESTION") and _set(sock, socket.IPPROTO_TCP, socket.TCP_CONGESTION,
                                                               want.encode()):
            done["cc"] = want
    if s.notsent_lowat is not None and (linux or sys.platform == "darwin"):
        if _set(sock, socket.IPPROTO_TCP, TCP_NOTSENT_LOWAT, int(s.notsent_lowat)):
            done["notsent_lowat"] = int(s.notsent_lowat)
    clamp = s.window_clamp
    if clamp is not None and linux and _set(sock, socket.IPPROTO_TCP, TCP_WINDOW_CLAMP, clamp):
        done["window_clamp"] = clamp
    rate = s.pace_bytes_per_s
    if rate is not None:
        kernel = False
        if linux and not s.userspace:
            kernel = _set(sock, socket.SOL_SOCKET, SO_MAX_PACING_RATE, min(rate, 0xFFFFFFFE))
        if kernel:
            done["kernel_pacing"] = rate
        else:
            done["userspace_pacing"] = rate
    return done


class Pacer:
    """User-space token bucket for the send side: :meth:`sendall` writes the same bytes in slices of about 2 ms
    at ``rate`` bytes/s, sleeping between slices. The schedule depends on the byte count and the rate only.

    Burst allowance: one slice. Idle time does not bank credit beyond one slice (a burst after a pause is paced too).
    """

    def __init__(self, rate: int, *, slice_s: float = 0.002, clock: Any = time.monotonic, sleep: Any = time.sleep):
        if rate <= 0:
            raise ValueError("pacing rate must be positive")
        self.rate = int(rate)
        self.chunk = max(1460, min(1 << 20, int(rate * slice_s)))
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0  # when the next slice may start
        self._lock = threading.Lock()

    def wait_slice(self, n: int) -> None:
        """Wait until a slice of ``n`` bytes may go, and book it."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + n / self.rate
        if start > now:
            self._sleep(start - now)

    def sendall(self, sock: Any, data: Any) -> None:
        view = memoryview(data).cast("B")
        for off in range(0, len(view), self.chunk):
            piece = view[off: off + self.chunk]
            self.wait_slice(len(piece))
            sock.sendall(piece)


def pacer_for(sock: socket.socket) -> Pacer | None:
    """Apply the environment's settings to ``sock``; a :class:`Pacer` when the caller must pace in user space."""
    with contextlib.suppress(Exception):
        done = apply_pacing(sock)
        rate = done.get("userspace_pacing")
        if rate:
            return Pacer(int(rate))
    return None
