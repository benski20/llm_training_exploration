"""Sub-vector streaming of fused2 trips: what overlapping serialisation with propagation can buy (candidate C29).

The lane today is frame-based (``rust/pgw-lane/src/proto.rs``): a request is a 48-byte header plus the whole body.
The service computes only once the body is complete, and the client uses a reply only once the whole reply frame
has arrived. Per trip, then:

    frame:  client + up + RTT + device + down                     (round_trip_model + link term)

Two streaming variants are modelled for one lockstep group:

* ``intra`` (streaming within a trip). The client sends input chunks as they become ready, the GPU accumulates
  column blocks as they arrive, and the client starts its non-linear work on early reply chunks. Every output of
  a GEMV needs *every* input (``H_i = R_i + sum_k W_ik x_k``), so the first output byte cannot leave before the
  last input byte has arrived. Up and down therefore stay in series inside a trip. Only the client work and the
  device time hide behind the transfers (to 1/n of them).
* ``cut`` (cut-through across trips). The non-linear stages allow chunk-wise progress:
  * SiLU * up is elementwise. After ``H`` (sent first: the client needs ``rms(H)``), each ``[gate_i | up_i]``
    chunk gives ``m_i``, i.e. a chunk of the next trip's upload.
  * Attention is per KV group. When ``qkv`` rows arrive group by group, each group gives its heads' outputs
    ``a_h``, i.e. a chunk of the next ``o`` input.

  The next trip's upload thus overlaps this trip's download. Per trip boundary the cost becomes
  ``max(down_j, up_{j+1}) + tail`` instead of ``down_j + up_{j+1}``. That is the user's "RTT + max(up, down)",
  obtained across trips rather than within one. The Freivalds and range checks of a trip run when its last chunk
  is in, before any release (deferred checks, C02). The uploads derived from unchecked chunks are freshly masked,
  so they are uniform whatever the chunk held.

``ideal`` is the literal "RTT + max(up, down) per trip" upper bound: unattainable for one GEMV trip, shown for
reference. Everything here is an estimate [est].
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent


def _fs() -> Any:
    if "fanout_sim" in sys.modules:
        return sys.modules["fanout_sim"]
    spec = importlib.util.spec_from_file_location("fanout_sim", _HERE / "fanout_sim.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fanout_sim"] = mod
    spec.loader.exec_module(mod)
    return mod


#: KV heads (attention can progress per KV group) of the models in the tables (public config.json)
KV_GROUPS = {"0.5B": 2, "3B": 2, "7B": 4, "32B": 8, "72B": 8, "14B-q3": 8}
SILU_CHUNKS = 16


def pass_ms(model: str, link: Any, mode: str = "frame", rows: int = 1, silu_chunks: int = SILU_CHUNKS,
            **kw: Any) -> float:
    """One decode pass of ``rows`` rows (one lockstep group) under ``mode`` in {frame, intra, cut, ideal}."""
    fs = _fs()
    c = fs.costs(model, rows, **kw)
    n = c.trips
    tx = [link.tx_ms(u, d) for u, d in zip(c.up_bytes, c.down_bytes, strict=True)]
    U = [t[0] for t in tx]
    D = [t[1] for t in tx]
    cl = [c.client_ms[j] + c.o_wan_ms for j in range(n)]
    half = link.rtt_ms / 2
    if mode == "ideal":
        return sum(cl[j] + c.device_ms[j] + link.rtt_ms + max(U[j], D[j]) for j in range(n)) + c.serve_ms
    t_up_end = cl[0] + U[0]
    last_arr = 0.0
    for j in range(n):
        recv = t_up_end + half
        dev = c.device_ms[j]
        if mode == "intra":      # column blocks accumulate while the upload arrives (hidden up to its length)
            dev = max(dev / silu_chunks, dev - U[j])
        if j == n - 1:
            dev += c.serve_ms
        start = recv + dev
        chunks = KV_GROUPS[model] if j % 2 == 1 else silu_chunks     # B trips return qkv; A trips gate|up
        first_arr = start + half + D[j] / chunks
        last_arr = start + half + D[j]
        if j == n - 1:
            break
        if mode == "frame":
            t_up_end = last_arr + cl[j + 1] + U[j + 1]
        else:
            # the client works on chunks as they arrive: done at max(last chunk + its share, first chunk + all)
            proc_end = max(last_arr + cl[j + 1] / chunks, first_arr + cl[j + 1])
            if mode == "intra":  # up / down stay in series: the upload starts once the step is done
                t_up_end = proc_end + U[j + 1]
            elif mode == "cut":  # the next upload streams while this download arrives
                t_up_end = max(first_arr + cl[j + 1] / chunks + U[j + 1], proc_end + U[j + 1] / chunks)
            else:
                raise ValueError(mode)
    return last_arr  # the next pass's first client step is counted in that pass (cl[0])


def tok_s(model: str, link: Any, mode: str, rows: int = 1, **kw: Any) -> float:
    return rows * 1e3 / pass_ms(model, link, mode, rows, **kw)


def table(rtt: float = 20.0) -> dict[str, Any]:
    fs = _fs()
    links = {"unlimited": fs.Link(rtt), "1000/1000": fs.Link(rtt, 1000, 1000), "100/100": fs.Link(rtt, 100, 100),
             "1000/50": fs.Link(rtt, 1000, 50), "100/10": fs.Link(rtt, 100, 10)}
    out: dict[str, Any] = {}
    for m in ("7B", "32B"):
        for ln, lk in links.items():
            out[f"{m} | {ln}"] = {mode: tok_s(m, lk, mode) for mode in ("frame", "intra", "cut", "ideal")}
            out[f"{m} | {ln} | P=4 one group"] = {mode: tok_s(m, lk, mode, rows=4) for mode in ("frame", "cut")}
    return out


if __name__ == "__main__":
    import json

    for k, v in table().items():
        print(k, json.dumps({a: round(b, 3) for a, b in v.items()}))
