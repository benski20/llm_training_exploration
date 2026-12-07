#!/usr/bin/env python3
"""Arithmetic for the no-weights mode of the no-download-masks experiment (NDM.md): downloads, bytes, provider
work and memory for the public shapes of Qwen2.5 0.5B, 7B and 32B, at 64 slots per group.

Everything printed is ARITHMETIC from the shapes and from the constants below, which were MEASURED on the 0.5B
model on 4 shared vCPUs (AVX-512, no GPU): `speed/ndm_driver.py` and `speed/ndm_provider_bench.py`. Nothing
here was run at 7B or 32B.

The key `gpu_provider_ARITHMETIC` is the torch provider (`pgw.service.ndm_torch`) projected from the kernel's
operation counts and from rates MEASURED on one L40S on the whole 0.5B model (`speed/ndm_gpu_bench.py --layers
all`), except the float matmul rate, which is an ASSUMPTION (its share was too small at 0.5B to measure).
Nothing of it was run at 7B or at 32B.

    python speed/ndm_sizes.py
"""

from __future__ import annotations

import json

NU, NR = 4096, 8192
SLOTS, CHECK_SLOTS, CHECKS = 64, 14, 7
GROUP = SLOTS - CHECK_SLOTS
KEY_BYTES = (NU // SLOTS) * NR * 108 // 8

# ---- measured at 0.5B, 4 vCPU (see NDM.md, "Provider cost"; speed/ndm_provider_bench.py, one thread) ----
#: multiply-adds of the key-switch operand per core-second (operand not held: 76.7 core-s for 2.56e11)
OPERAND_MULADDS_PER_CORE_S = 3.35e9
#: 56-bit multiply-adds of the GEMM on the bodies per core-second (1.27 core-s for 3.8e9)
GEMM_MULADDS_PER_CORE_S = 3.0e9
#: core-seconds of switch + pack + key switch per output row and group, operand in memory (1.32 core-s / 50,688)
KEYSWITCH_CORE_S_PER_ROW = 2.6e-5
#: wall seconds of one token's online work (97 trips and a lookup on localhost, provider and client compute; no
#: network) per int8 value the provider multiplies: 0.228 s for decoder + head + lookup table at 0.5B
ONLINE_WALL_S_PER_WEIGHT = 0.228 / (357_826_560 + 151_936 * 896 + 16_128 * 16_882)
#: client CPU seconds per position for masks, per (input + output) value (native: 0.088 s at 0.5B)
CLIENT_S_PER_VALUE = 0.088 / (181_248 + 16_896 + 1024 + 304_128 + 152_064 + 16_128)

# ---- measured on one L40S on the whole 0.5B model, 472,192 mask rows (speed/ndm_gpu_bench.py; NDM.md 6a) ----
#: seconds per padded output row of the operand's elementwise part (digits, modulus switch, residues, 2 forward
#: transforms of 8192 per row and prime pair): 18.9 s of operand per group, less the matmul at the assumed rate
GPU_OPERAND_S_PER_ROW = (18.9 - 7 * 3.14e12 / 2.5e13) / 472_192
#: ASSUMED: float32 multiply-adds per second of the limb matmul (an L40S is about 4.6e13 at its nominal peak)
GPU_FMA_PER_S = 2.5e13
#: float matmuls per integer product: 7 digit planes of 8 bits for the 56-bit operand
GPU_LIMBS = 7
#: seconds per output row and group with the operand in device memory: GEMM 0.12 s, wire 0.23 s (once per pass)
#: and key switch 0.68 s (once per group) for the 472,192 rows
GPU_HELD_S_PER_ROW = (0.12 + 0.23 + 0.68) / 472_192
GPU_KEYSWITCH_S_PER_ROW = 0.68 / 472_192
#: bytes of operand per output row (4 primes x 4096 values x 4 bytes)
OPERAND_BYTES_PER_ROW = 65536
#: device memory for pinned operands on a 48 GB and an 80 GB card: 12 GB for the live models, 6 GB for the working
#: set, keys and weights
GPU_CARDS_GB = {"48GB_card": 30, "80GB_card": 62}

MODELS = {
    "qwen2.5-0.5b": dict(layers=24, hidden=896, inter=4864, kv=128, vocab=151936),
    "qwen2.5-7b": dict(layers=28, hidden=3584, inter=18944, kv=512, vocab=152064),
    "qwen2.5-32b": dict(layers=64, hidden=5120, inter=27648, kv=1024, vocab=152064),
}


def pad(x: int, to: int) -> int:
    return -(-x // to) * to


def model(layers: int, hidden: int, inter: int, kv: int, vocab: int) -> dict[str, object]:
    rank, pack = NU // SLOTS, NR // SLOTS
    layer = [(hidden + 2 * kv, hidden), (hidden, hidden), (2 * inter, hidden), (hidden, inter)]  # qkv, o, gate_up, down
    per = max(1, round((vocab / (2 * hidden)) ** 0.5))
    embed = (per * 2 * hidden, -(-vocab // per))
    head = (vocab, hidden)
    dec = layer * layers
    fwd = [*dec, head, embed]
    tr = [(n, m) for m, n in fwd]

    def rows(ms: list[tuple[int, int]]) -> int:
        return sum(pad(m, pack) for m, _ in ms)

    def cols(ms: list[tuple[int, int]]) -> int:
        return sum(pad(n, rank) for _, n in ms)

    def operand(ms: list[tuple[int, int]]) -> float:
        return float(sum(pad(m, pack) * pad(n, rank) * NU for m, n in ms))

    def gemm(ms: list[tuple[int, int]], slots: int) -> float:
        return float(sum(m * n * slots for m, n in ms))

    weights = sum(m * n for m, n in dec)
    hint_f, hint_t = 6 * SLOTS * rows(fwd), 6 * SLOTS * rows(tr)
    up_group = cols(fwd) * SLOTS * 7 + KEY_BYTES
    down_group = rows(fwd) * SLOTS * 36 // 8
    online_up = 4 * (sum(n for _, n in dec) + hidden + pad(embed[1], rank))
    online_down = 4 * (sum(m for m, _ in dec) + vocab + pad(embed[0], pack))
    cached_core_s = gemm(fwd, SLOTS) / GEMM_MULADDS_PER_CORE_S + KEYSWITCH_CORE_S_PER_ROW * rows(fwd)
    cold_core_s = operand(fwd) / OPERAND_MULADDS_PER_CORE_S + cached_core_s
    online_wall_s = ONLINE_WALL_S_PER_WEIGHT * (weights + vocab * hidden + embed[0] * embed[1])
    trips = 4 * layers + 2
    client_mask_s = CLIENT_S_PER_VALUE * (cols(fwd) + rows(fwd))
    # ---- the torch provider on a GPU: ARITHMETIC (see the constants) ----
    def gpu_operand_s(ms: list[tuple[int, int]]) -> float:
        return GPU_OPERAND_S_PER_ROW * rows(ms) + GPU_LIMBS * operand(ms) / GPU_FMA_PER_S

    def gpu(ms: list[tuple[int, int]], per: int) -> dict[str, object]:
        held, cold = GPU_HELD_S_PER_ROW * rows(ms), gpu_operand_s(ms)
        need = rows(ms) * OPERAND_BYTES_PER_ROW / 2**30
        r: dict[str, object] = {
            "operand_GB": round(need, 1), "float_muladds_of_the_operand": f"{GPU_LIMBS * operand(ms):.2e}",
            "recompute_s": round(cold + held, 1), "recompute_s_per_position": round((cold + held) / per, 3),
            "all_pinned_s": round(held, 2), "all_pinned_s_per_position": round(held / per, 4)}
        for card, gb in GPU_CARDS_GB.items():
            f = min(1.0, gb / need)
            mixed = held + (1 - f) * cold
            r[card] = {"pinned_fraction": round(f, 2), "mix_s": round(mixed, 1),
                       "mix_s_per_position": round(mixed / per, 3),
                       # G groups of different visitors against one pass over the operand (masks_batch)
                       "mix_s_per_position_8_groups_per_pass": round(
                           (GPU_KEYSWITCH_S_PER_ROW * rows(ms) + ((held - GPU_KEYSWITCH_S_PER_ROW * rows(ms))
                                                                  + (1 - f) * cold) / 8) / per, 3)}
        return r

    gpu_out = {"masks_per_group_of_50_positions": gpu(fwd, GROUP),
               "check_values_once_per_session_not_pinned_s": round(
                   gpu_operand_s(tr) + GPU_HELD_S_PER_ROW * rows(tr), 1)}
    out: dict[str, object] = {
        "int8_weights_GB": round(weights / 1e9, 2),
        "hint_download_GB": {"masks": round(hint_f / 1e9, 3), "check_values": round(hint_t / 1e9, 3),
                             "total": round((hint_f + hint_t) / 1e9, 3)},
        "output_values_per_position": rows(fwd),
        "per_position_MB": {"masks_up": round(up_group / GROUP / 1e6, 2), "masks_down": round(down_group / GROUP / 1e6, 2),
                            "online_up": round(online_up / 1e6, 2), "online_down": round(online_down / 1e6, 2),
                            "total_up": round((up_group / GROUP + online_up) / 1e6, 2),
                            "total_down": round((down_group / GROUP + online_down) / 1e6, 2)},
        "per_group_MB": {"up": round(up_group / 1e6, 1), "down": round(down_group / 1e6, 1)},
        "check_values_once_per_session": {
            "up_MB": round((cols(tr) * (CHECKS + CHECK_SLOTS) * 7 + KEY_BYTES) / 1e6, 1),
            "down_MB": round(rows(tr) * (CHECKS + CHECK_SLOTS) * 4.5 / 1e6, 1),
            "provider_core_s_operand_not_held": round(operand(tr) / OPERAND_MULADDS_PER_CORE_S),
        },
        "operand_memory_GB": {"masks": round(rows(fwd) * 65536 / 1e9, 1), "check_values": round(rows(tr) * 65536 / 1e9, 1)},
        "provider_core_s_per_position": {"operand_not_held": round(cold_core_s / GROUP, 2),
                                         "operand_in_memory": round(cached_core_s / GROUP, 3),
                                         },
        "online_wall_s_per_token_4vcpu_cpu_provider_no_network": round(online_wall_s, 2),
        "operand_muladds_per_group": f"{operand(fwd):.2e}",
        "positions_per_s_per_core_masks_only_operand_in_memory": round(GROUP / cached_core_s, 2),
        "client_mask_cpu_s_per_position_native": round(client_mask_s, 3),
        "trips_per_token": {"stream": 4 * layers + 1, "lookup": 1, "masks_amortised": round((4 * layers + 3) / GROUP, 2)},
        "tokens_per_s_fast_line_masks_ahead": {
            f"rtt_{r}ms": {"trips_only_upper_bound": round(1 / (trips * r / 1e3), 2),
                           "with_online_compute_of_this_4vcpu_cpu_provider": round(1 / (trips * r / 1e3 + online_wall_s), 2)}
            for r in (5, 20)},
        "gpu_provider_ARITHMETIC": gpu_out,
    }
    return out


def main() -> None:
    print(json.dumps({name: model(**m) for name, m in MODELS.items()}, indent=1))


if __name__ == "__main__":
    main()
