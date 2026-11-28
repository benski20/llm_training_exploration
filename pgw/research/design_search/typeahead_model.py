"""Typing-ahead prefill (candidate C27): prefill the prompt while the user types, so that only the last chunk is
left when they press send. This changes time to first token (TTFT), not tok/s.

The model has three parts, all [est]:

* **TTFT today.** One fused2 prefill pass of N rows (2L trips, frame lane). Each row moves the fused2 element
  counts at 7 B; only the last row gets logits. The device time is the larger of the memory-bound decode time
  and int8 compute (2 x params x N at an effective 400 TOPS on an H100). Client work is rows x today's per-row
  work.
* **TTFT with typing-ahead.** Everything typed before the last slot is already in the KV cache, so TTFT is one
  pass of the final chunk (the last ``c`` rows plus the partial word). Consecutive chunks of one sequence pipeline
  as a wavefront: chunk k+1 can start layer l once chunk k has finished layer l. The prefill therefore keeps up as
  long as each slot's bytes fit the link.
* **The padded schedule**, needed for privacy. While a compose session is open, the client sends one pass of
  exactly ``c`` rows every ``slot_s`` seconds: real tokens plus dummy rows. Rows are independent for the provider
  (row-wise masked linears), so real and dummy rows travel in one item and the split is invisible. The cost is
  ``c / slot_s`` row-tokens per second of bandwidth, masks and GPU, while composing.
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


EFF_TOPS = 400e12          # effective int8 throughput of one H100 in prefill [est]
TOKENS_PER_WORD = 1.33     # English, BPE [est]
TYPING_WPM = 40            # typical typing speed [est]


def prefill_ms(model: str, rows: int, link: Any) -> dict[str, float]:
    """One fused2 prefill pass of ``rows`` rows (only the last row gets logits), frame lane."""
    fs = _fs()
    rtm = fs.ensure_shapes()
    L, d, _inter, _q, vocab = rtm.C_SHAPES[model]
    base = rtm.consumer_pass_ms(model, fs.FUSED2, link.rtt_ms, 1)
    up1, down1 = rtm.row_bytes(model, fs.FUSED2, logits=False)
    up_l, down_l = rtm.row_bytes(model, fs.FUSED2, logits=True)
    up = (rows - 1) * up1 + up_l
    down = (rows - 1) * down1 + down_l
    u_ms, d_ms = link.tx_ms(up, down)
    params = L * rtm.c_layer_elems(model)[2] + d * vocab
    device = max(base["device"], 2 * params * rows / EFF_TOPS * 1e3)
    client = base["client"] * rows
    total = base["network"] + base["transport"] + u_ms + d_ms + device + client + base["serve"]
    return {"ms": total, "link_ms": u_ms + d_ms, "network_ms": base["network"], "device_ms": device,
            "client_ms": client, "bytes": up + down, "up_bytes": up}


def typing_rate_tok_s(wpm: float = TYPING_WPM) -> float:
    return wpm * TOKENS_PER_WORD / 60.0


def padded_cost(model: str, c: int, slot_s: float) -> dict[str, float]:
    """Bandwidth (Mbit/s up / down), mask slots per second and fraction of a pass per slot while composing."""
    fs = _fs()
    rtm = fs.ensure_shapes()
    up1, down1 = rtm.row_bytes(model, fs.FUSED2, logits=False)
    rate = c / slot_s
    return {"rows_per_s": rate, "up_mbit": rate * up1 * 8 / 1e6, "down_mbit": rate * down1 * 8 / 1e6,
            "mask_slots_per_s": rate,
            "mask_cores_7digit": rate * rtm.C_MASK_MS.get(model, 0.0) * rtm.C_MASK_K56_FACTOR / 1e3}


def ttft(model: str, prompt_tokens: int, link: Any, c: int = 2) -> dict[str, float]:
    """TTFT today (whole prompt at send) and with typing-ahead (the final chunk of ``c`` rows + 1 partial word)."""
    today = prefill_ms(model, prompt_tokens, link)["ms"]
    ahead = prefill_ms(model, min(prompt_tokens, c + 2), link)["ms"]
    return {"today_s": today / 1e3, "typing_ahead_s": ahead / 1e3, "speedup": today / ahead}


def keeps_up(model: str, link: Any, c: int, slot_s: float) -> bool:
    """Whether the link carries ``c`` rows per slot (both directions under 90 % of the line)."""
    p = padded_cost(model, c, slot_s)
    up_ok = link.up_mbit is None or p["up_mbit"] <= 0.9 * link.up_mbit
    down_ok = link.down_mbit is None or p["down_mbit"] <= 0.9 * link.down_mbit
    return up_ok and down_ok


def table() -> dict[str, Any]:
    fs = _fs()
    links = {"1000/1000": fs.Link(20.0, 1000, 1000), "1000/50": fs.Link(20.0, 1000, 50),
             "100/100": fs.Link(20.0, 100, 100)}
    out: dict[str, Any] = {"typing_tok_s": typing_rate_tok_s()}
    for m in ("7B", "32B"):
        for ln, lk in links.items():
            for n in (30, 100, 300):
                out[f"{m} | {ln} | N={n}"] = ttft(m, n, lk)
            for c, slot in ((1, 1.0), (2, 1.0)):
                out[f"{m} | {ln} | pad c={c}/{slot:g}s"] = {**padded_cost(m, c, slot),
                                                           "keeps_up": keeps_up(m, lk, c, slot)}
    return out


if __name__ == "__main__":
    import json

    for k, v in table().items():
        print(k, json.dumps({a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
              if isinstance(v, dict) else round(v, 3))
