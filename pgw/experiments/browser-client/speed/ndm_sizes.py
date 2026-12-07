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


# ---- "downloadless": bytes before the first token and per generated token (ARITHMETIC) ----------------------
#
# Research note section 12 (docs/research/no-download-masks.md). Every figure below is ARITHMETIC from the
# public shapes and the wire formats; the 0.5B column of the options marked "built" is also MEASURED
# (NDM.md section 12). A prompt of PROMPT token positions, then one generated token at a time.

PROMPT = 20
REPLY_BYTES = 4.5  # 36 bits per reply value


def downloadless(layers: int, hidden: int, inter: int, kv: int, vocab: int, *, slots: int = SLOTS,
                 t_slots: int = SLOTS, check_slots: int = CHECK_SLOTS, t_check_slots: int = CHECK_SLOTS,
                 short: bool = False, on_demand: bool = True, ahead: int = 0, min_first: int = 0,
                 c1_bits: int = 48, group_rows: int = 0) -> dict[str, object]:
    """Bytes for one option.

    ``slots`` / ``t_slots``: the layout of mask requests / of check-value requests. ``check_slots`` /
    ``t_check_slots``: check slots per request (``t_check_slots = 0``: check values verified against verified
    mask pairs instead; then ``min_first`` rows are needed first). ``short``: real slots upload 3 bytes per
    value instead of 7 (section 12.3). ``on_demand``: nothing is fetched before the prompt and the first group
    carries only the prompt's rows (plus ``ahead``); otherwise today's file mode: every hint file and the check
    values before the page is ready, groups of ``group_rows`` rows for every matrix.
    """
    layer = [(hidden + 2 * kv, hidden), (hidden, hidden), (2 * inter, hidden), (hidden, inter)]
    per = max(1, round((vocab / (2 * hidden)) ** 0.5))
    embed = (per * 2 * hidden, -(-vocab // per))
    head = (vocab, hidden)
    dec = layer * layers
    fwd = [*dec, head, embed]

    def cols(ms: list[tuple[int, int]], d: int) -> int:
        return sum(pad(n, NU // d) for _, n in ms)

    def rows(ms: list[tuple[int, int]], d: int) -> int:
        return sum(pad(m, NR // d) for m, _ in ms)

    def key(d: int) -> int:
        return (NU // d) * NR * 108 // 8

    real = 3 if short else 7
    cap = slots - check_slots
    tr = [(n, m) for m, n in fwd]

    def request(ms: list[tuple[int, int]], r: int) -> tuple[float, float]:
        """(up, down) of one mask request of ``r`` real rows on each matrix of ``ms``."""
        return (cols(ms, slots) * (r * real + check_slots * 7), rows(ms, slots) * (r + check_slots) * REPLY_BYTES)

    hints_f = 6 * slots * rows(fwd, slots) * c1_bits / 48
    hints_t = 6 * t_slots * rows(tr, t_slots) * c1_bits / 48
    cv_up = key(t_slots) + cols(tr, t_slots) * (CHECKS * real + t_check_slots * 7)
    cv_down = rows(tr, t_slots) * (CHECKS + t_check_slots) * REPLY_BYTES
    online_row_up = 4 * (sum(n for _, n in dec) + pad(embed[1], NU // slots))
    online_row_down = 4 * (sum(m for m, _ in dec) + pad(embed[0], NR // slots))
    head_up, head_down = 4 * hidden, 4 * vocab

    # ---- before the first token ----
    first = max(PROMPT + ahead, min_first) if on_demand else 0
    up = float(cv_up)
    down = float(cv_down)
    groups = 0
    if on_demand:
        left, head_left = first, max(1 + ahead, min_first)
        while left > 0:
            r = min(left, cap)
            u1, d1 = request([*dec, embed], r)
            u2, d2 = request([head], min(max(head_left, 1), cap))
            up += key(slots) + u1 + u2
            down += d1 + d2
            left -= r
            head_left -= cap
            groups += 1
    else:
        g = group_rows or cap
        need = PROMPT
        while need > 0:
            u1, d1 = request(fwd, g)
            up += key(slots) + u1
            down += d1
            need -= g
            groups += 1
    up += PROMPT * online_row_up + head_up
    down += PROMPT * online_row_down + head_down

    # ---- per generated token, groups full ----
    g = cap if on_demand else (group_rows or cap)
    gu, gd = request(fwd, g)
    tok_up = (key(slots) + gu) / g + online_row_up + head_up
    tok_down = gd / g + online_row_down + head_down
    MB = 1e6
    return {
        "before_the_page_accepts_a_prompt_MB": 0.0 if on_demand else round((hints_f + hints_t) / MB, 1),
        "first_token_up_MB": round(up / MB, 1),
        "first_token_down_MB": round((down + hints_f + hints_t) / MB, 1),
        "of_which_hints_MB": round((hints_f + hints_t) / MB, 1),
        "of_which_check_values_up_down_MB": [round(cv_up / MB, 1), round(cv_down / MB, 1)],
        "mask_groups_before_the_first_token": groups,
        "per_generated_token_up_MB": round(tok_up / MB, 2),
        "per_generated_token_down_MB": round(tok_down / MB, 2),
        "reply_key_MB": round(key(slots) / MB, 1),
    }


def two_providers(layers: int, hidden: int, inter: int, kv: int, vocab: int) -> dict[str, object]:
    """NOT BUILT, a different trust model (section 12.5): a second operator that does not collude with the
    first makes the masks in the clear from a seed and sends ``W r`` and ``u W``; no lattice cryptography."""
    layer = [(hidden + 2 * kv, hidden), (hidden, hidden), (2 * inter, hidden), (hidden, inter)]
    per = max(1, round((vocab / (2 * hidden)) ** 0.5))
    embed = (per * 2 * hidden, -(-vocab // per))
    dec = layer * layers
    m_dec, n_dec = sum(m for m, _ in dec), sum(n for _, n in dec)
    row_up = 4 * (n_dec + embed[1])
    row_down = 2 * 4 * (m_dec + embed[0])          # W r from the second operator, W (x + r) from the first
    cv_down = CHECKS * 4 * (n_dec + hidden + embed[1])
    MB = 1e6
    return {
        "before_the_page_accepts_a_prompt_MB": 0.0,
        "first_token_up_MB": round((PROMPT * row_up + 4 * hidden) / MB, 1),
        "first_token_down_MB": round((cv_down + PROMPT * row_down + 2 * 4 * vocab) / MB, 1),
        "of_which_hints_MB": 0.0,
        "per_generated_token_up_MB": round((row_up + 4 * hidden) / MB, 2),
        "per_generated_token_down_MB": round((row_down + 2 * 4 * vocab) / MB, 2),
    }


#: The options of section 12 of the research note. "built": in this repository, off by default.
OPTIONS: dict[str, dict[str, object]] = {
    "A0 today: hint files and check values before the page is ready (built)":
        dict(on_demand=False, group_rows=GROUP),
    "A1 on demand, rows as the prompt needs them (built)": dict(),
    "A2 = A1 + short bodies for mask rows (built; what the page's on-demand mode does)": dict(short=True),
    "A3 = A2 + 8 more rows in the first group (the page's default: the next 8 tokens need no new group)":
        dict(short=True, ahead=8),
    "B1 = A2 + 11 check slots on forward requests (not on: needs the range-check argument of 12.2)":
        dict(short=True, check_slots=11),
    "B2 = A2 + check values verified against 40 mask pairs, no check slots there (not on: 12.3)":
        dict(short=True, t_check_slots=0, min_first=40),
    "B3 = A2 + check values in a 32-slot layout (not built)": dict(short=True, t_slots=32),
    "B4 = A2 + c1 stored with 45 bits (not built: 12.1)": dict(short=True, c1_bits=45),
    "C1 = A2 with 32 slots per group everywhere (an export setting; hints halve, keys double)":
        dict(short=True, slots=32, t_slots=32),
    "C2 = B1 + B2 + B4 with 32 slots (not on)":
        dict(short=True, slots=32, t_slots=32, check_slots=11, t_check_slots=0, min_first=40, c1_bits=45),
}


def main() -> None:
    out: dict[str, object] = {name: model(**m) for name, m in MODELS.items()}
    out["downloadless_ARITHMETIC_prompt_of_20_positions"] = {
        name: {**{o: downloadless(**m, **kw) for o, kw in OPTIONS.items()},  # type: ignore[arg-type]
               "D two operators that do not collude, masks in the clear at the second (NOT BUILT, other trust "
               "model)": two_providers(**m)}
        for name, m in MODELS.items()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
