# ruff: noqa: S607, S110
"""Line check (``pgw sdk netcheck``): idle and loaded RTT (bufferbloat grade), throughput up and down, Wi-Fi vs
wired, and concrete advice with the modelled decode tok/s (benchmarks/wan_model.py).

Local only: the result is printed (or returned to the local chat app); nothing is sent anywhere except the probe
traffic itself (TCP handshakes to the provider's host and port, and zero-filled probe bodies), no telemetry.

Probe endpoint (provider side): ``GET <base>/v1/netprobe?bytes=N`` answers ``N`` zero bytes and ``POST
<base>/v1/netprobe`` discards the body. Without it (404 or no answer) only the RTTs are measured: RTT is the TCP
handshake time to the provider's host and port, which needs no server support.
"""

from __future__ import annotations

import http.client
import os
import socket
import ssl
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

__all__ = ["LineReport", "advice", "bloat_grade", "interface_kind", "line_check", "model_tok_s"]

#: 7B fused2 at K56 (~7 bytes per element), 1 row, masked head: wan_model.pass_ms('7B', fused=True, bpe=7)
_7B = {"trips": 57, "up_mb": 5.83, "down_mb": 10.34, "device_ms": 6.43, "o_ms": 0.15}


def model_tok_s(rtt_ms: float, down_mbit: float, up_mbit: float) -> float:
    """Modelled 7B fused2 (K56) decode tok/s without speculation: wan_model.pass_ms when the repo's benchmarks are
    importable, else the same formula with its 7B constants."""
    try:
        root = Path(__file__).resolve().parents[3] / "benchmarks"
        if (root / "wan_model.py").exists() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import wan_model  # type: ignore[import-not-found,unused-ignore]

        p = wan_model.pass_ms("7B", rtt_ms, down_mbit, up_mbit, fused=True, bpe=7.0)
        return 1e3 / float(p["pass_ms"])
    except Exception:
        c = _7B
        ser_ms = (c["up_mb"] * 8 / up_mbit + c["down_mb"] * 8 / down_mbit) * 1e3  # MB * 8 / Mbit/s = s
        ms = c["trips"] * (rtt_ms + c["o_ms"]) + c["device_ms"] + ser_ms
        return 1e3 / ms


def bloat_grade(idle_ms: float | None, loaded_ms: float | None) -> str:
    """A-F from the RTT added under load (the common bufferbloat scale: <5 ms A, <30 B, <60 C, <200 D, else F)."""
    if idle_ms is None or loaded_ms is None:
        return "?"
    d = max(0.0, loaded_ms - idle_ms)
    for g, lim in (("A", 5), ("B", 30), ("C", 60), ("D", 200)):
        if d < lim:
            return g
    return "F"


def interface_kind(sys_class_net: Path = Path("/sys/class/net"), proc_route: Path = Path("/proc/net/route")) -> str:
    """``wifi``, ``wired`` or ``unknown`` for the default route's interface. Best effort; never raises."""
    try:
        if sys.platform.startswith("linux"):
            dev = None
            for line in proc_route.read_text().splitlines()[1:]:
                f = line.split()
                if len(f) > 2 and f[1] == "00000000":
                    dev = f[0]
                    break
            if dev is None:
                return "unknown"
            d = sys_class_net / dev
            if (d / "wireless").exists() or (d / "phy80211").exists():
                return "wifi"
            if (d / "device").exists():
                return "wired"
            return "unknown"  # virtual (VPN, bridge, container)
        if sys.platform == "darwin":
            r = subprocess.run(["route", "-n", "get", "default"], capture_output=True, text=True, timeout=3)
            dev = next((ln.split(":")[1].strip() for ln in r.stdout.splitlines() if "interface:" in ln), None)
            ports = subprocess.run(["networksetup", "-listallhardwareports"], capture_output=True, text=True,
                                   timeout=3).stdout
            blocks = ports.split("\n\n")
            for b in blocks:
                if dev and f"Device: {dev}" in b:
                    return "wifi" if ("Wi-Fi" in b or "AirPort" in b) else "wired"
            return "unknown"
        if sys.platform == "win32":
            r = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True, timeout=3)
            return "wifi" if " connected" in r.stdout.lower() else "unknown"
    except Exception:
        pass
    return "unknown"


def _connect_rtt(host: str, port: int, timeout: float) -> float | None:
    t0 = time.perf_counter()
    try:
        s = socket.create_connection((host, port), timeout=timeout)
    except OSError:
        return None
    dt = (time.perf_counter() - t0) * 1e3
    s.close()
    return dt


def _rtts(host: str, port: int, n: int, gap_s: float, timeout: float, stop: threading.Event | None = None
          ) -> list[float]:
    out: list[float] = []
    for _ in range(n):
        if stop is not None and stop.is_set():
            break
        r = _connect_rtt(host, port, timeout)
        if r is not None:
            out.append(r)
        time.sleep(gap_s)
    return out


@dataclass
class LineReport:
    host: str
    port: int
    interface: str
    idle_rtt_ms: float | None
    loaded_down_rtt_ms: float | None
    loaded_up_rtt_ms: float | None
    down_mbit: float | None
    up_mbit: float | None
    grade: str
    probe_endpoint: bool
    advice: list[str]
    model_tok_s: float | None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class _Probe:
    def __init__(self, base_url: str, ssl_context: ssl.SSLContext | None, timeout: float):
        u = urlsplit(base_url)
        self.https = u.scheme == "https"
        self.host = u.hostname or ""
        self.port = u.port or (443 if self.https else 80)
        self.path = (u.path.rstrip("/") or "") + "/v1/netprobe"
        self.ctx = ssl_context if ssl_context is not None else (ssl.create_default_context() if self.https else None)
        self.timeout = timeout

    def _conn(self) -> http.client.HTTPConnection:
        if self.https:
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout, context=self.ctx)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def down(self, nbytes: int, seconds: float) -> float | None:
        """Mbit/s of repeated probe downloads for about ``seconds``; None without the endpoint.

        A refusal after some probes (the endpoint's per-address byte budget, HTTP 429: a fast line in the same data
        center spends it in well under a second) ends the test early with the rate measured so far."""
        got, t0 = 0, time.perf_counter()
        t_end = t0
        c = self._conn()
        try:
            while time.perf_counter() - t0 < seconds:
                c.request("GET", f"{self.path}?bytes={nbytes}")
                r = c.getresponse()
                if r.status != 200:
                    r.read()
                    if not got:
                        return None
                    break
                while True:
                    b = r.read(1 << 16)
                    if not b:
                        break
                    got += len(b)
                t_end = time.perf_counter()
        except (OSError, http.client.HTTPException):
            if not got:
                return None
            t_end = time.perf_counter()
        finally:
            c.close()
        return got * 8 / 1e6 / max(1e-6, t_end - t0)

    def up(self, nbytes: int, seconds: float) -> float | None:
        body = bytes(nbytes)  # zeros: the probe carries nothing of the user's
        sent, t0 = 0, time.perf_counter()
        t_end = t0
        c = self._conn()
        try:
            while time.perf_counter() - t0 < seconds:
                c.request("POST", self.path, body=body, headers={"Content-Type": "application/octet-stream"})
                r = c.getresponse()
                r.read()
                if r.status != 200:
                    if not sent:
                        return None
                    break  # the probe budget is spent: the rate so far (see down)
                sent += nbytes
                t_end = time.perf_counter()
        except (OSError, http.client.HTTPException):
            if not sent:
                return None
            t_end = time.perf_counter()
        finally:
            c.close()
        return sent * 8 / 1e6 / max(1e-6, t_end - t0)


def _loaded(fn: Any, host: str, port: int, seconds: float, timeout: float) -> tuple[float | None, float | None]:
    res: dict[str, float | None] = {}
    t = threading.Thread(target=lambda: res.__setitem__("bw", fn(seconds)), daemon=True)
    t.start()
    time.sleep(min(0.5, seconds / 4))  # let the transfer fill the queue
    rt = _rtts(host, port, max(3, int(seconds / 0.2)), 0.15, timeout)
    t.join(seconds + timeout + 5)
    return res.get("bw"), (statistics.median(rt) if rt else None)


def advice(r: LineReport) -> list[str]:
    """Concrete steps, each with its modelled 7B gain (estimates from wan_model; not measurements)."""
    out: list[str] = []
    if r.idle_rtt_ms is None:
        return ["the provider endpoint did not answer: check the service URL and your connection"]
    down = r.down_mbit or 1000.0
    up = r.up_mbit or 1000.0
    base = model_tok_s(r.idle_rtt_ms, down, up)
    worst_loaded = max(x for x in (r.loaded_down_rtt_ms, r.loaded_up_rtt_ms, r.idle_rtt_ms) if x is not None)
    if r.interface == "wifi":
        wired = max(0.5, r.idle_rtt_ms - 2.0)  # typical Wi-Fi share of idle RTT (estimate: 1-4 ms, more when busy)
        gain = model_tok_s(wired, down, up) - base
        out.append(f"you are on Wi-Fi: plug in a cable (est. +{gain:.1f} tok/s at ~2 ms less RTT; Wi-Fi also adds "
                   "jitter under load)")
    if r.grade in ("C", "D", "F"):
        loss = base - model_tok_s(worst_loaded, down, up)
        out.append(f"bufferbloat grade {r.grade} (+{worst_loaded - r.idle_rtt_ms:.0f} ms under load): enable SQM "
                   f"(cake / fq_codel) or the router's low-latency / L4S mode, shaped to ~90% of the line; other "
                   f"traffic in the house would cost up to {loss:.1f} tok/s")
    if r.up_mbit and r.down_mbit:
        up_ms = _7B["up_mb"] * 8 / r.up_mbit * 1e3
        down_ms = _7B["down_mb"] * 8 / r.down_mbit * 1e3
        pass_ms = 1e3 / max(base, 1e-9)
        if up_ms > down_ms and up_ms > 0.25 * pass_ms:
            gain = model_tok_s(r.idle_rtt_ms, down, max(up, down)) - base
            out.append(f"your line is upload-limited ({r.up_mbit:.0f} Mbit/s up: {up_ms:.0f} ms of every "
                       f"{pass_ms:.0f} ms token); a symmetric plan would give est. +{gain:.1f} tok/s")
        if r.grade not in ("A", "?"):
            out.append(f"optional: PGW_LANE_CC=bbr, or PGW_LANE_PACE_UP_MBIT={r.up_mbit * 0.95:.0f} to keep the "
                       "lane from filling your uplink buffer (lowers RTT for everything else; costs a few % of "
                       "upload time, see docs/sdk/wan.md)")
    if r.idle_rtt_ms > 15:
        gain = model_tok_s(max(1.5, r.idle_rtt_ms / 4), down, up) - base
        out.append(f"idle RTT {r.idle_rtt_ms:.0f} ms is far for 57 trips per token: a GPU site in your metro would "
                   f"give est. +{gain:.1f} tok/s")
    if not r.probe_endpoint:
        out.append("the provider offers no throughput probe: the model above assumes 1 Gbit/s both ways")
    if not out:
        out.append("your line is in good shape for this service")
    return out


def line_check(base_url: str, *, seconds: float = 4.0, probe_bytes: int = 4 << 20, timeout: float = 3.0,
               ssl_context: ssl.SSLContext | None = None, idle_samples: int = 10) -> LineReport:
    """Run the line check against ``base_url`` (the provider's service URL)."""
    p = _Probe(base_url, ssl_context, timeout)
    iface = interface_kind()
    idle = _rtts(p.host, p.port, idle_samples, 0.05, timeout)
    idle_ms = min(idle) if idle else None  # the floor: no queueing
    down = up = None
    ld = lu = None
    if idle_ms is not None:
        down, ld = _loaded(lambda s: p.down(probe_bytes, s), p.host, p.port, seconds, timeout)
        if down is not None:
            up, lu = _loaded(lambda s: p.up(min(probe_bytes, 1 << 20), s), p.host, p.port, seconds, timeout)
    probe = down is not None
    loaded = max((x for x in (ld, lu) if x is not None), default=None) if probe else None
    rep = LineReport(host=p.host, port=p.port, interface=iface, idle_rtt_ms=idle_ms,
                     loaded_down_rtt_ms=ld if probe else None, loaded_up_rtt_ms=lu if probe else None,
                     down_mbit=down, up_mbit=up, grade=bloat_grade(idle_ms, loaded), probe_endpoint=probe,
                     advice=[], model_tok_s=None)
    if idle_ms is not None:
        rep.model_tok_s = model_tok_s(idle_ms, down or 1000.0, up or 1000.0)
    rep.advice = advice(rep)
    return rep


def format_report(r: LineReport) -> str:
    def f(v: float | None, u: str) -> str:
        return "-" if v is None else f"{v:.1f} {u}"

    lines = [f"line check to {r.host}:{r.port} ({r.interface})",
             f"  idle RTT      {f(r.idle_rtt_ms, 'ms')}",
             f"  loaded RTT    down {f(r.loaded_down_rtt_ms, 'ms')}, up {f(r.loaded_up_rtt_ms, 'ms')}  "
             f"(bufferbloat grade {r.grade})",
             f"  throughput    down {f(r.down_mbit, 'Mbit/s')}, up {f(r.up_mbit, 'Mbit/s')}",
             f"  model         7B fused2: est. {f(r.model_tok_s, 'tok/s')} (wan_model, no speculation)",
             "advice:"]
    lines += [f"  - {a}" for a in r.advice]
    lines.append("(nothing from this check is sent anywhere; only the probe traffic itself)")
    return "\n".join(lines)


def env_base_url() -> str | None:
    return os.environ.get("PGW_SERVICE_URL") or os.environ.get("PGW_BASE_URL")
