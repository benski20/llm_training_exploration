"""Arithmetic behind the tables of ``pgw/docs/research/no-download-masks.md`` (no measurement, no pack needed).

    python experiments/no-download-masks/sizes.py

Inputs: the public shapes of Qwen2.5-0.5B and 7B, pks-v3's wire widths (7 bytes per uploaded value, 36 bits per
reply value, 6 bytes of hint per output row and slot, 108-bit key-switching modulus at degree 8192) and
today's online widths (4 bytes per value each way).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

NU, NR = 4096, 8192
KEY_BITS = 108
UP_B, REPLY_B, HINT_B, ONLINE_B = 7.0, 4.5, 6.0, 4.0
CHECK_OVERHEAD = 256 / (256 - 14)  # 14 check slots per 256 slots (a check set may span groups)
MB = 1e6


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    hidden: int
    inter: int
    qkv: int
    vocab: int
    download_today_mb: float
    weights_mb: float
    attention_mb: float
    down_mb: float

    @property
    def ins(self) -> int:  # values the client sends per token position (4 trips per layer)
        return self.layers * (3 * self.hidden + self.inter)

    @property
    def outs(self) -> int:  # values the client receives per token position
        return self.layers * (self.qkv + 2 * self.hidden + 2 * self.inter)

    @property
    def emb_side(self) -> int:  # the embedding table (bf16 bytes) as a square int8 matrix
        return 512 * math.ceil(math.sqrt(self.vocab * self.hidden * 2) / 512)


M05 = Model("0.5B", 24, 896, 4864, 1152, 151936, 637, 359, 44, 105)
M7 = Model("7B", 28, 3584, 18944, 4608, 152064, 7600, 6530, 800, 1900)


def key_mb(d: int) -> float:
    return (NU // d) * NR * KEY_BITS / 8 / MB


def hints_mb(m: Model, d: int, d_t: int = 16) -> dict[str, float]:
    return {
        "decoder": HINT_B * d * m.outs / MB,
        "head": HINT_B * d * m.vocab / MB,
        "embedding lookup": HINT_B * d * m.emb_side / MB,
        "transposed (check values)": HINT_B * d_t * (m.ins + m.hidden + m.emb_side) / MB,
        "tokenizer and small tables": 9.0,
    }


def per_position_mb(m: Model, d: int, remote_head: bool = False) -> dict[str, float]:
    up = UP_B * m.ins * CHECK_OVERHEAD / MB + key_mb(d) / d * CHECK_OVERHEAD
    down = REPLY_B * m.outs * CHECK_OVERHEAD / MB
    emb_up = (UP_B * CHECK_OVERHEAD + ONLINE_B) * m.emb_side / MB
    emb_down = (REPLY_B * CHECK_OVERHEAD + ONLINE_B) * m.emb_side / MB
    out = {
        "masks up": up, "masks down": down,
        "online up": ONLINE_B * m.ins / MB, "online down": ONLINE_B * m.outs / MB,
        "embedding up": emb_up, "embedding down": emb_down,
    }
    if remote_head:
        out["head down (generated tokens)"] = (REPLY_B * CHECK_OVERHEAD + ONLINE_B) * m.vocab / MB
    return out


def tokens_per_s(trips: int, up_mb: float, down_mb: float, rtt_ms: float, line: tuple[float, float],
                 page_s: float = 0.05) -> float:
    t = trips * (rtt_ms + 0.3) / 1e3 + up_mb * 8 / line[0] + down_mb * 8 / line[1] + page_s
    return 1 / t


def main() -> None:
    for m in (M05, M7):
        print(f"\n== {m.name}: {m.ins} values up, {m.outs} values down per position; today {m.download_today_mb:.0f} MB"
              f" (int8 weights {m.weights_mb:.0f} MB) ==")
        print(f"floor: W8 r alone is {4 * m.outs / MB:.2f} MB per position; "
              f"positions until that equals the int8 weights: {m.weights_mb * MB / (4 * m.outs):.0f}")
        print("slots/group | reply key MB (per group, per position) | hint decoder MB | all pinned files MB | "
              "x smaller than today")
        for d in (16, 32, 64, 128, 256):
            h = hints_mb(m, d)
            total = sum(h.values())
            print(f"  {d:4d} | {key_mb(d):6.2f} {key_mb(d) / d:6.3f} | {h['decoder']:7.1f} | {total:7.1f} | "
                  f"{m.download_today_mb / total:5.1f}")
        for d in (32, 64):
            h = hints_mb(m, d)
            print(f"  hints at {d} slots:", ", ".join(f"{k} {v:.1f}" for k, v in h.items()))
            p = per_position_mb(m, d, remote_head=True)
            print(f"  per position at {d} slots:", ", ".join(f"{k} {v:.2f}" for k, v in p.items()))
            up = p["masks up"] + p["online up"] + p["embedding up"]
            down = p["masks down"] + p["online down"] + p["embedding down"]
            print(f"    total up {up:.2f} MB, down {down:.2f} MB (+ {p['head down (generated tokens)']:.2f} MB down "
                  f"per generated token with a remote head)")
            # wire refinement (design, "Bytes"): public high bits, 3 bytes up per mask value instead of 7
            up2 = (3.0 * CHECK_OVERHEAD + ONLINE_B) * (m.ins + m.emb_side) / MB + key_mb(d) / d
            print(f"    with public high bits of the upload: up {up2:.2f} MB, down unchanged")
            trips = 4 * m.layers + 1
            for line in ((20.0, 100.0), (1000.0, 1000.0)):
                ahead = tokens_per_s(trips, p["online up"] + ONLINE_B * m.emb_side / MB,
                                     p["online down"] + ONLINE_B * m.emb_side / MB, 20, line)
                during = tokens_per_s(trips, up, down, 20, line)
                print(f"    tokens/s at RTT 20 ms, {trips} trips, line {line[0]:.0f}/{line[1]:.0f}: "
                      f"{ahead:.2f} (masks made ahead), {during:.2f} (masks made during the answer)")
        d_t = 16
        setup_up = UP_B * 8 * (m.outs + m.vocab + m.emb_side) / MB + key_mb(d_t)
        setup_down = REPLY_B * 8 * (m.ins + m.hidden + m.emb_side) / MB
        print(f"  check values, once per session (2 basis vectors, 8 digit slots, {d_t}-slot groups): "
              f"up {setup_up:.1f} MB, down {setup_down:.1f} MB")
        print(f"  weights added back for fewer trips: attention {m.attention_mb:.0f} MB -> {2 * m.layers} trips, "
              f"attention + down {m.attention_mb + m.down_mb:.0f} MB -> {m.layers} trips")
        gate_up_rows = m.layers * 2 * m.inter
        for d in (32, 64):
            print(f"  gate_up-only hint at {d} slots: {HINT_B * d * gate_up_rows / MB:.1f} MB")


if __name__ == "__main__":
    main()
