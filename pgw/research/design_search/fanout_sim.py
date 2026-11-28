"""Discrete-event model of P lockstep rows over a consumer WAN, optionally split into G staggered groups.

Survivor S1 of ``research/reviews/consumer-design-search.md``. One *group* is a set of rows that travel together
(one lockstep pass of ``forward_batch``). A group's pass is the fused2 chain of 2L trips; each trip is

    client step (masking, non-linear stages, checks; rows x per-row work on one core of a ``cores``-server pool)
    -> uplink (FIFO, serial, bytes / goodput) -> RTT / 2 -> GPU (FIFO, device time of that trip at the group's rows)
    -> downlink (FIFO) -> RTT / 2 -> the next trip,

with a per-pass serve overhead on the GPU at the end of the pass. Groups contend for the client cores, the two link
directions and the GPU; nothing else couples them (independent sequences). With G = 1 the model reduces exactly to
``benchmarks/round_trip_model.py``'s consumer pass (trips x (RTT + o + client) + device + serve) plus its link term
(``link_ms``); the tests check that.

Shapes, device and client constants come from ``benchmarks/round_trip_model.py`` (measured H100 device time scaled
by weight bytes, measured one-core client work); bytes per trip are the fused2 element counts at 7 bytes (K56).
Everything this module returns is an estimate [est].
"""

from __future__ import annotations

import heapq
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_RTM_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "round_trip_model.py"


def _rtm() -> Any:
    if "round_trip_model" in sys.modules:
        return sys.modules["round_trip_model"]
    spec = importlib.util.spec_from_file_location("round_trip_model", _RTM_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["round_trip_model"] = mod
    spec.loader.exec_module(mod)
    return mod


FUSED2 = "fused2 folded head, local qkv0 (2L)"
#: extra shapes (layers, hidden, intermediate, qkv out, vocab) not in round_trip_model: Qwen3-14B (40 layers,
#: public config.json) as the shallow 32B-class model of ``consumer-model-depth.md``.
EXTRA_SHAPES = {"14B-q3": (40, 5120, 17408, 7168, 151936)}


def ensure_shapes() -> Any:
    rtm = _rtm()
    for k, v in EXTRA_SHAPES.items():
        rtm.C_SHAPES.setdefault(k, v)
    return rtm


def trip_bytes(model: str, bpe: int = 7) -> list[tuple[float, float]]:
    """(up, down) payload bytes per row of each fused2 trip of a pass, in order (layer 0's qkv is local)."""
    rtm = ensure_shapes()
    L, d, inter, q, vocab = rtm.C_SHAPES[model]
    out = []
    for layer in range(L):
        out.append(((d + d) * bpe, (d + 2 * inter) * bpe))                    # o + gate_up: up a, R; down H, Z
        z = vocab if layer == L - 1 else q                                    # down + next qkv (or folded head)
        out.append(((inter + d) * bpe, (d + z) * bpe))
    return out


@dataclass(frozen=True)
class Link:
    rtt_ms: float
    down_mbit: float | None = None   # None = unlimited
    up_mbit: float | None = None

    def tx_ms(self, up_bytes: float, down_bytes: float) -> tuple[float, float]:
        rtm = _rtm()
        up = down = 0.0
        if self.up_mbit:
            up = (up_bytes + rtm.ACK_UP * down_bytes) * 8 / (self.up_mbit * 1e6 * rtm.LINK_EFF) * 1e3
        if self.down_mbit:
            down = down_bytes * 8 / (self.down_mbit * 1e6 * rtm.LINK_EFF) * 1e3
        return up, down


@dataclass(frozen=True)
class Costs:
    """Per-trip costs of one group of ``rows`` rows."""
    trips: int
    client_ms: list[float]       # per trip
    up_bytes: list[float]
    down_bytes: list[float]
    device_ms: list[float]
    serve_ms: float
    o_wan_ms: float


def costs(model: str, rows: int, *, gw: str = "measured", rows_free: bool = False,
          mask_bytes: tuple[float, float] = (0.0, 0.0)) -> Costs:
    """Costs of a fused2 pass of ``rows`` rows, split per trip. ``mask_bytes``: (up, down) mask traffic per row
    per pass carried on the same link while chatting (0 when the stock was filled in idle time)."""
    rtm = ensure_shapes()
    base = rtm.consumer_pass_ms(model, FUSED2, 0.0, rows, gw=gw, rows_free=rows_free)
    tb = trip_bytes(model)
    n = len(tb)
    assert n == int(base["trips"])
    tot_up = sum(u for u, _ in tb)
    tot_dn = sum(d for _, d in tb)
    up = [rows * (u + mask_bytes[0] * u / tot_up) for u, _ in tb]
    dn = [rows * (d + mask_bytes[1] * d / tot_dn) for _, d in tb]
    # client and device time spread over trips in proportion to the elements each trip moves
    w = [(u + d) / (tot_up + tot_dn) for u, d in tb]
    return Costs(trips=n, client_ms=[base["client"] * x for x in w], up_bytes=up, down_bytes=dn,
                 device_ms=[base["device"] * x for x in w], serve_ms=base["serve"], o_wan_ms=rtm.C_WAN_O_MS)


def simulate(model: str, width: int, groups: int, link: Link, passes: int = 4, cores: int = 1,
             **kw: Any) -> dict[str, float]:
    """Run ``passes`` passes of ``width`` rows split into ``groups`` groups; returns tokens/s and utilisations."""
    if width % groups:
        raise ValueError("width must be a multiple of groups")
    c = costs(model, width // groups, **kw)
    free = {"up": 0.0, "gpu": 0.0, "down": 0.0}
    cpu = [0.0] * cores
    busy = {"up": 0.0, "gpu": 0.0, "down": 0.0}
    # event: (ready time, seq, group, pass, trip, stage)
    ev: list[tuple[float, int, int, int, int, int]] = []
    seq = 0
    for g in range(groups):
        heapq.heappush(ev, (0.0, seq, g, 0, 0, 0))
        seq += 1
    done = [0.0] * groups
    while ev:
        t, _s, g, p, j, stage = heapq.heappop(ev)
        if stage == 0:      # client step
            k = min(range(cores), key=lambda i: cpu[i])
            start = max(t, cpu[k])
            cpu[k] = start + c.client_ms[j] + c.o_wan_ms
            nxt = cpu[k]
        elif stage == 1:    # uplink
            up_ms, _ = link.tx_ms(c.up_bytes[j], c.down_bytes[j])
            start = max(t, free["up"])
            free["up"] = start + up_ms
            busy["up"] += up_ms
            nxt = free["up"] + link.rtt_ms / 2
        elif stage == 2:    # GPU
            dev = c.device_ms[j] + (c.serve_ms if j == c.trips - 1 else 0.0)
            start = max(t, free["gpu"])
            free["gpu"] = start + dev
            busy["gpu"] += dev
            nxt = free["gpu"]
        else:               # downlink
            _, dn_ms = link.tx_ms(c.up_bytes[j], c.down_bytes[j])
            start = max(t, free["down"])
            free["down"] = start + dn_ms
            busy["down"] += dn_ms
            nxt = free["down"] + link.rtt_ms / 2
            j += 1
            if j == c.trips:
                j, p = 0, p + 1
                if p == passes:
                    done[g] = nxt
                    continue
            heapq.heappush(ev, (nxt, seq, g, p, j, 0))
            seq += 1
            continue
        heapq.heappush(ev, (nxt, seq, g, p, j, stage + 1))
        seq += 1
    total = max(done)
    return {"tok_s": width * passes / total * 1e3, "pass_ms": total / passes,
            "up_util": busy["up"] / total, "down_util": busy["down"] / total, "gpu_util": busy["gpu"] / total}


def closed_form_pass_ms(model: str, rows: int, link: Link, **kw: Any) -> float:
    """G = 1: the round-trip model's pass plus its link term (no overlap)."""
    c = costs(model, rows, **kw)
    up = sum(link.tx_ms(u, d)[0] for u, d in zip(c.up_bytes, c.down_bytes, strict=True))
    dn = sum(link.tx_ms(u, d)[1] for u, d in zip(c.up_bytes, c.down_bytes, strict=True))
    return (c.trips * (link.rtt_ms + c.o_wan_ms) + sum(c.client_ms) + sum(c.device_ms) + c.serve_ms + up + dn)


def best_grouping(model: str, width: int, link: Link, cores: int = 4, **kw: Any) -> tuple[int, dict[str, float]]:
    best: tuple[int, dict[str, float]] | None = None
    for g in range(1, width + 1):
        if width % g:
            continue
        r = simulate(model, width, g, link, cores=cores, **kw)
        if best is None or r["tok_s"] > best[1]["tok_s"]:
            best = (g, r)
    assert best is not None
    return best


if __name__ == "__main__":
    import json

    out = {}
    for m in ("7B", "32B"):
        for lk in (Link(20.0), Link(20.0, 1000, 1000), Link(20.0, 1000, 50), Link(20.0, 300, 30)):
            for P in (1, 2, 4, 8):
                g, r = best_grouping(m, P, lk)
                key = f"{m} rtt{lk.rtt_ms:g} {lk.down_mbit}/{lk.up_mbit} P={P}"
                out[key] = {"groups": g, **{k: round(v, 3) for k, v in r.items()}}
                print(key, out[key])
    print(json.dumps(out)[:200])
