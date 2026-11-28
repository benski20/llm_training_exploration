#!/usr/bin/env python3
"""Numbers of ``consumer-packed-luts.md``: exact packed lookup tables (BGV/BFV interpolation, CKKS functional
bootstrapping) for pgw's non-linear stages, element counts, GPU-seconds, schedules and the gap to 3 tok/s.

Run from ``pgw/``: ``python research/reviews/consumer_packed_luts_numbers.py [--json out.json]``.

Standard library only. Three kinds of constant:

* ``M_*``  measured here on CPU (OpenFHE 1.6.1 Python wheel, 1 thread, shared 4-vCPU Xeon @ 2.1 GHz under load);
  the raw JSON is in ``research/packed_luts/results/`` (re-read and cross-checked when present);
* ``A_*``  published anchors (source in the note's citations);
* everything else is an estimate derived from those by the rule written next to it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

# ---------------------------------------------------------------------------------------------------------------
# Shapes: (layers, d_model, intermediate, q_heads, head_dim, kv_heads, params)
SHAPES = {
    "qwen2.5-7b": (28, 3584, 18944, 28, 128, 4, 7.62e9),
    "qwen2.5-14b": (48, 5120, 13824, 40, 128, 8, 14.7e9),
    "qwen2.5-32b": (64, 5120, 27648, 40, 128, 8, 32.8e9),
}

# ---------------------------------------------------------------------------------------------------------------
# Measured here (research/packed_luts/results/*.json). CPU, 1 thread, insecure small rings for the FBT runs whose
# modulus chain equals the secure configuration's (same depth, same moduli; cost per ciphertext ~ N log N, so the
# per-value time carries over; the secure ring is 2^16 for <= 8-bit LUTs and 2^17 for 12-bit, see --params-only).
M_BGV_PS = {  # exact SiLU table by Paterson-Stockmeyer interpolation, BGV t = 65537, N = 2^15 (128-bit secure)
    8: {"slots": 32768, "total_s": 13.452, "ct_ct": 33, "ct_pt": 240, "add": 254, "ms_ct_ct": 75.8,
        "ms_ct_pt": 27.6, "log2_q": 430.6, "depth": 10},
    12: {"slots": 32768, "total_s": 240.794, "encode_s": 53.689, "ct_ct": 131, "ct_pt": 4032, "add": 4094,
         "ms_ct_ct": 99.6, "ms_ct_pt": 37.8, "ms_add": 5.19, "log2_q": 582.6, "depth": 14},
}
M_BGV_OPS_N15 = {"ms_add": 1.54, "ms_ct_pt": 26.9, "ms_ct_ct": 104.0, "ms_rotate": 72.8}  # depth 10, 1 thread
#: CKKS functional bootstrapping (AKP25, OpenFHE EvalFBT), full packing of N values, SiLU table, all exact:
M_FBT = {4: {"N": 4096, "s": 1.469}, 8: {"N": 4096, "s": 4.931}, 12: {"N": 4096, "s": 22.296}}
M_FBT_8_N13 = {"N": 8192, "s": 9.979}  # linear in N: per-value time flat (1.207 vs 1.222 ms)
M_BOOT_N12 = 1.615  # plain CKKS bootstrap, N = 2^12 (2048 complex slots), same chain style, 1 thread
#: secure ring OpenFHE picks (HEStd_128_classic, dnum 3, lvlb 3/3): 2^16 for 4- and 8-bit LUTs, 2^17 for 12-bit.
M_SECURE_LOGN = {4: 16, 8: 16, 12: 17}

# ---------------------------------------------------------------------------------------------------------------
# Published anchors.
A_BOOT_GPU_MS = {  # full-slot CKKS bootstrapping, N = 2^16
    "cerium_dc_gpu": 7.5,  # Cerium (SOSP'26), as in consumer-crypto-alternatives.md
    "ouyang26_rtxpro6000_single": 8.2,  # ePrint 2026/2119 abstract (4.6 ms amortised over a batch of 64)
    "cheddar_rtx5090": 22.1,  # Cheddar (arXiv 2407.13055v2) Table 5
    "cheddar_h100": 31.2,
}
A_HMULT_GPU_US = {"cheddar_4090_24limb": 222, "phantom_4090_12limb": 380}  # N = 2^16, Cheddar Table 7
A_HADD_GPU_US = {"cheddar_4090_24limb": 11, "phantom_4090_12limb": 18}
A_AKP_8BIT_MS_PER_VALUE = 0.72  # Alexandru-Kim-Polyakov (CRYPTO'25) abstract, CPU
A_CHUNG_8BIT_GPU_US_PER_SLOT = 29.0  # Chung-Kim-Kim-Lee ePrint 2024/274 abstract, 1 GPU, 8-in/8-out LUT
A_LIUWANG_9BIT_MS = 6.7  # Liu-Wang ASIACRYPT'23, per LWE ciphertext, amortised, CPU
A_TFHE_PBS_S_H100 = 47_900  # Zama vendor figure (as in consumer-crypto-alternatives.md)
A_PARK_DECODE_S_7B = 10.8  # CKKS approximate, scaled to Qwen2.5-7B in consumer-crypto-alternatives.md
A_PARK_PROJ_MS_PER_LAYER_8B = 419.0  # Park et al. 2026 Table VI, projections per layer, 1 GPU

# ---------------------------------------------------------------------------------------------------------------
# pgw reference: fused2 is 2L trips per pass; parallel blocks L + 1 (consumer-round-trips.md).
TRIP_WORK_MS = 0.5  # device + client work per trip at 7B-32B decode (consumer-round-trips.md section 9, rounded)
RTTS_MS = (5, 20, 50)
TARGET_TOKS = 3.0


def _load_results() -> dict[str, Any]:
    """Cross-check the embedded measurements against the JSON files when they are present."""
    here = os.path.dirname(os.path.abspath(__file__))
    d = os.path.join(here, "..", "packed_luts", "results")
    out: dict[str, Any] = {}
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                out[f[:-5]] = json.load(fh)
    return out


def measured_summary() -> dict[str, Any]:
    """Per-value CPU times and the ratios FBT / plain bootstrap that carry the CPU results to GPUs."""
    r: dict[str, Any] = {}
    for b, m in M_BGV_PS.items():
        r[f"bgv_ps_{b}bit_us_per_slot"] = round(1e6 * m["total_s"] / m["slots"], 1)
    # BGV-PS with an ideal scalar multiply (elementwise, ~2 adds) instead of OpenFHE's plaintext NTT per scalar:
    m12 = M_BGV_PS[12]
    ideal = m12["ct_ct"] * m12["ms_ct_ct"] + (m12["ct_pt"] * 2 + m12["add"]) * M_BGV_OPS_N15["ms_add"]
    r["bgv_ps_12bit_ideal_scalar_s"] = round(ideal / 1e3, 1)
    for b, m in M_FBT.items():
        r[f"fbt_{b}bit_ms_per_value"] = round(1e3 * m["s"] / m["N"], 3)
        r[f"fbt_{b}bit_over_boot"] = round(m["s"] / M_BOOT_N12, 2)
    r["fbt_8bit_vs_akp_published"] = round(r["fbt_8bit_ms_per_value"] / A_AKP_8BIT_MS_PER_VALUE, 2)
    # CPU latency of one secure-ring FBT (linear in N from the N = 2^12 runs; log factor ignored)
    for b, m in M_FBT.items():
        n_sec = 1 << M_SECURE_LOGN[b]
        r[f"fbt_{b}bit_cpu_s_secure_ring"] = round(m["s"] * n_sec / m["N"], 1)
    return r


def gpu_fbt(bits: int) -> dict[str, float]:
    """GPU latency of one FBT on a full secure-ring ciphertext and the per-value time [est].

    Rule: t_FBT,GPU = (t_FBT / t_boot measured on CPU at the same chain) x t_boot,GPU(N = 2^16) x (N_sec / 2^16).
    Range: fastest (7.5 ms) to Cheddar-H100 (31.2 ms) bootstrap; geometric mean as the central value."""
    ratio = M_FBT[bits]["s"] / M_BOOT_N12
    scale = (1 << M_SECURE_LOGN[bits]) / (1 << 16)
    lo, hi = min(A_BOOT_GPU_MS.values()), A_BOOT_GPU_MS["cheddar_h100"]
    mid = math.sqrt(lo * hi)
    n = 1 << M_SECURE_LOGN[bits]
    return {"values_per_ct": n, "ms_lo": round(ratio * scale * lo, 1), "ms_mid": round(ratio * scale * mid, 1),
            "ms_hi": round(ratio * scale * hi, 1), "us_per_value_lo": round(1e3 * ratio * scale * lo / n, 2),
            "us_per_value_hi": round(1e3 * ratio * scale * hi / n, 2)}


def gpu_bgv_ps(bits: int) -> dict[str, float]:
    """GPU time of the BGV interpolation LUT on N = 2^15 [est]: ct-ct products at half the N = 2^16 HMult time,
    scalar products and adds at half the N = 2^16 HAdd time (elementwise). No bootstrapping included."""
    m = M_BGV_PS[bits]
    hm = [v / 2 for v in A_HMULT_GPU_US.values()]
    ha = [v / 2 for v in A_HADD_GPU_US.values()]
    adds = m["ct_pt"] * 2 + m["add"]
    lo = (m["ct_ct"] * min(hm) + adds * min(ha)) / 1e3
    hi = (m["ct_ct"] * max(hm) + adds * max(ha)) / 1e3
    return {"ms_lo": round(lo, 1), "ms_hi": round(hi, 1), "us_per_slot_lo": round(1e3 * lo / m["slots"], 2),
            "us_per_slot_hi": round(1e3 * hi / m["slots"], 2), "depth": m["depth"],
            "fresh_input_B_per_value_seeded": round(m["log2_q"] / 8, 0)}


# ---------------------------------------------------------------------------------------------------------------
# Element counts per decoded token (exact integer pipeline under HE; the "HE-pinned reference" of the note).
def elements(name: str, ctx: int) -> dict[str, int]:
    """Values that pass a non-linear stage per token, by class.

    wide: requantisation of a wide integer (>= 24-32 bits) to 12 bits (digit chain);
    lut12: a 12-bit unary table (SiLU, exp, and the final table of rsqrt / reciprocal)."""
    L, d, inter, hq, hd, hkv, _ = SHAPES[name]
    qw, kvw = hq * hd, hkv * hd
    scores = hq * ctx
    wide = (2 * d  # residual requant before each of the two norms
            + (qw + 2 * kvw)  # qkv outputs
            + 2 * inter  # gate, up outputs
            + 2 * scores  # scores, probabilities
            + qw  # attention output (A V)
            + inter  # silu(gate) * up
            + 2 * hq + 2)  # softmax sums, norm sums
    lut12 = scores + inter + hq + 2  # exp, silu, reciprocal, rsqrt
    return {"wide_per_layer": wide, "lut12_per_layer": lut12, "wide_per_token": L * wide,
            "lut12_per_token": L * lut12, "max_values_per_stage": max(2 * inter, scores)}


#: sequential stages per layer (full HE, no max subtraction in softmax): wide requants and 12-bit tables.
CHAIN = {"norm": (3, 1), "attention": (4, 2), "mlp": (4, 2)}  # (wide, lut12) per block; norm counted once more
CHAIN_FULL = (3 + 4 + 3 + 1, 1 + 2 + 1 + 1)  # norm1 + attention + norm2 + product requant: 11 wide, 5 lut12


def wide_ms(case: str) -> float:
    """One wide requant (32-bit grid -> 12 bits) = ceil(20 / 4) sequential 4-bit digit FBTs [est]."""
    g = gpu_fbt(4)
    return 5 * g[{"opt": "ms_lo", "mid": "ms_mid", "pess": "ms_hi"}[case]]


def lut12_ms(case: str) -> float:
    """One 12-bit table. opt: two 6-bit digits with multi-value bootstrapping, ~2 x (1.6 x t_boot) [est,
    unmeasured]; mid / pess: the measured direct 12-bit FBT scaled to the GPU."""
    if case == "opt":
        return 2 * 1.6 * min(A_BOOT_GPU_MS.values())
    g = gpu_fbt(12)
    return g["ms_mid"] if case == "mid" else g["ms_hi"]


def he_linear_ms_per_token(name: str) -> tuple[float, float]:
    """Coefficient-encoded RLWE linears at small Q (1-2 64-bit limbs), weights pre-NTT'd (8-16 B per weight read
    per token at 3.35 TB/s) plus packing key switches; a range [est]. Published CKKS slot-encoded projections
    (Park et al.) are ~100x slower; see he_linear_published_s."""
    p = SHAPES[name][6]
    lo = p * 8 / 3.35e12 * 1e3 + 10
    hi = p * 16 / 3.35e12 * 1e3 + 60
    return round(lo, 0), round(hi, 0)


def he_linear_published_s(name: str) -> float:
    L, d, inter, hq, hd, hkv, params = SHAPES[name]
    return round(A_PARK_PROJ_MS_PER_LAYER_8B * (params / 8.03e9) * 32 / 1e3, 1)


#: GPU key-switching op (HMult or HRot) at N = 2^16, Cheddar RTX 4090, 24 and 48 limbs (Table 7).
KS_MS = {"opt": 0.19, "mid": 0.35, "pess": 0.53}


def attention_products_s(name: str, ctx: int, case: str) -> float:
    """Encrypted q K^T and P V for one token, all layers [est]: slot products of q (replicated) with the cached K
    and of P with V, H * ctx * head_dim values each, N/2 = 32768 complex slots per ciphertext, one product plus
    log2(head_dim) rotations per ciphertext for the inner sums. Parallel across GPUs; counted in GPU-seconds and,
    on one GPU, in latency."""
    L, d, inter, hq, hd, hkv, _ = SHAPES[name]
    cts = math.ceil(hq * ctx * hd / 32768)
    ops = 2 * cts * (1 + int(math.log2(hd)))
    if case == "opt":  # coefficient-encoded q K^T / P V (products, no rotations) + trace repacking: ~1/3 [est]
        ops /= 3
    return L * ops * KS_MS[case] / 1e3


PLANS = {
    # label: (trips per pass as a function of L, (wide, lut12) under HE per layer, linears under HE, attention
    #         products under HE, values per stage key)
    "S0 pgw fused2: client does every non-linear": (lambda L: 2 * L, (0, 0), 0.0, False),
    "S1 MLP island: norm2 + SiLU + product on GPU, attention on client": (lambda L: L, (4, 2), 0.5, False),
    "S2 attention island: KV encrypted on GPU, SiLU on client": (lambda L: L, (7, 3), 0.5, True),
    "S3 full packed HE: 1 trip per token": (lambda L: 1, CHAIN_FULL, 1.0, True),
}


def schedules(name: str, ctx: int, case: str) -> dict[str, Any]:
    """Trips per pass, sequential HE latency on one GPU, GPU-s and tok/s for the four schedules (T = 1)."""
    L, d, inter, hq, hd, hkv, _ = SHAPES[name]
    w, l12 = wide_ms(case), lut12_ms(case)
    lin_lo, lin_hi = he_linear_ms_per_token(name)
    lin = {"opt": lin_lo, "mid": (lin_lo + lin_hi) / 2, "pess": lin_hi}[case]
    s: dict[str, Any] = {}
    for label, (trips_f, (nw, nl), lin_frac, attn) in PLANS.items():
        trips = trips_f(L)
        vals = max(2 * inter, hq * ctx) if attn else 2 * inter
        cts = 0 if nw == 0 else max(1, math.ceil(vals / (1 << 16)))  # ciphertexts per stage (widest stage)
        chain_s = L * (nw * w + nl * l12) / 1e3
        att_s = attention_products_s(name, ctx, case) if attn else 0.0
        he_s = chain_s + lin_frac * lin / 1e3 + att_s
        row: dict[str, Any] = {"trips": trips, "he_chain_s": round(chain_s, 2), "he_attn_products_s": round(att_s, 2),
                               "he_latency_s": round(he_s, 2),
                               "gpu_s_per_token": round(chain_s * cts + lin_frac * lin / 1e3 + att_s, 1)}
        for rtt in RTTS_MS:
            row[f"tok_s@{rtt}ms"] = round(1 / (trips * (rtt + TRIP_WORK_MS) / 1e3 + he_s), 3)
        s[label] = row
    return s


def required_for_target(name: str, rtt_ms: float = 20.0) -> dict[str, Any]:
    """What 3 tok/s needs. S3: a uniform speedup of every HE operation over the 'opt' case (fastest published
    bootstrap, 4-bit digit chains, 6-bit-digit 12-bit tables); the bootstrap time that implies. S1: the island
    breaks even with the trip it removes when its per-layer chain is shorter than one RTT."""
    L = SHAPES[name][0]
    budget_s = 1 / TARGET_TOKS - (rtt_ms + TRIP_WORK_MS) / 1e3
    out: dict[str, Any] = {}
    for ctx in (1024, 4096):
        s3 = schedules(name, ctx, "opt")["S3 full packed HE: 1 trip per token"]["he_latency_s"]
        sp = s3 / budget_s
        out[f"S3_ctx{ctx}_speedup_needed"] = round(sp, 0)
        out[f"S3_ctx{ctx}_orders"] = round(math.log10(sp), 2)
        out[f"S3_ctx{ctx}_t_boot_needed_ms"] = round(min(A_BOOT_GPU_MS.values()) / sp, 3)
    s1 = schedules(name, 1024, "opt")["S1 MLP island: norm2 + SiLU + product on GPU, attention on client"]
    per_layer = s1["he_chain_s"] / L
    out["S1_chain_per_layer_ms_opt"] = round(1e3 * per_layer, 0)
    out["S1_breakeven_speedup_at_rtt"] = round(per_layer / (rtt_ms / 1e3), 1)
    return out


def amortised(name: str, ctx: int) -> dict[str, Any]:
    """GPU-seconds per token if every slot were filled (prefill, many speculated tokens): elements x per-value
    cost [est]; the decode regime is in schedules() (one ciphertext per stage, mostly empty)."""
    e = elements(name, ctx)
    g4, g12 = gpu_fbt(4), gpu_fbt(12)
    w_lo, w_hi = 5 * g4["us_per_value_lo"], 5 * g4["us_per_value_hi"]
    out = {}
    for lab, wv, lv in (("lo", w_lo, 3.2 * min(A_BOOT_GPU_MS.values()) * 1e3 / 65536), ("hi", w_hi,
                                                                                         g12["us_per_value_hi"])):
        out[f"gpu_s_{lab}"] = round((e["wide_per_token"] * wv + e["lut12_per_token"] * lv) / 1e6, 2)
    tfhe = (e["wide_per_token"] * 5 + e["lut12_per_token"]) / A_TFHE_PBS_S_H100
    out["tfhe_pbs_equiv_gpu_s"] = round(tfhe, 0)
    return out


def bytes_per_token(name: str) -> dict[str, Any]:
    """Full HE: one seeded RLWE upload (Q ~ 2^47-2^71 -> 6-9 B per value) and one download of the last hidden state
    (~8 B per value after a modulus switch); KV encrypted on the GPU at ~16 B per value [est]."""
    L, d, inter, hq, hd, hkv, _ = SHAPES[name]
    up = (d * 6, d * 9)
    down = d * 8
    kv_per_tok = 2 * L * hkv * hd * 16
    return {"up_kB": (round(up[0] / 1e3, 0), round(up[1] / 1e3, 0)), "down_kB": round(down / 1e3, 0),
            "kv_MB_per_cached_token": round(kv_per_tok / 1e6, 2),
            "island_entry_B_per_value_seeded_offline": "6-9 (Enc(r), RLWE mod 2^K matches pgw's ring)",
            "island_exit_B_per_value": "8-16 (RLWE ciphertext to the client, decrypted there: one trip)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = _load_results()
    out: dict[str, Any] = {"measured": measured_summary(), "loaded_results": sorted(res)}
    if "fbt_ckks_12bit_n12_q53_insecure_1t" in res:
        assert abs(res["fbt_ckks_12bit_n12_q53_insecure_1t"]["s_fbt"] - M_FBT[12]["s"]) < 0.05
    out["gpu_fbt"] = {b: gpu_fbt(b) for b in (4, 8, 12)}
    out["gpu_bgv_ps"] = {b: gpu_bgv_ps(b) for b in (8, 12)}
    out["published_8bit_gpu_us_per_slot_chung"] = A_CHUNG_8BIT_GPU_US_PER_SLOT
    out["tfhe_pbs_us_h100"] = round(1e6 / A_TFHE_PBS_S_H100, 1)
    for name in SHAPES:
        m: dict[str, Any] = {}
        for ctx in (1024, 4096):
            m[f"ctx{ctx}"] = {"elements": elements(name, ctx), "amortised_full_slots": amortised(name, ctx),
                              "schedules_opt": schedules(name, ctx, "opt"),
                              "schedules_mid": schedules(name, ctx, "mid"),
                              "schedules_pess": schedules(name, ctx, "pess")}
        m["he_linear_ms_per_token_est"] = he_linear_ms_per_token(name)
        m["he_linear_published_ckks_s_per_token"] = he_linear_published_s(name)
        m["bytes"] = bytes_per_token(name)
        m["target_3toks_S3"] = required_for_target(name)
        out[name] = m

    print("== measured (CPU, 1 thread) ==")
    for k, v in out["measured"].items():
        print(f"  {k:36s} {v}")
    print("== GPU FBT per secure-ring ciphertext [est]: ms lo/mid/hi, us per value lo-hi ==")
    for b, g in out["gpu_fbt"].items():
        print(f"  {b:2d}-bit  N={g['values_per_ct']:6d}  {g['ms_lo']:6.1f} / {g['ms_mid']:6.1f} / {g['ms_hi']:6.1f} ms"
              f"   {g['us_per_value_lo']}-{g['us_per_value_hi']} us")
    for b, g in out["gpu_bgv_ps"].items():
        print(f"  BGV-PS {b}-bit N=32768: {g['ms_lo']}-{g['ms_hi']} ms, {g['us_per_slot_lo']}-{g['us_per_slot_hi']} us/slot,"
              f" depth {g['depth']}, fresh input {g['fresh_input_B_per_value_seeded']} B/value (seeded)")
    print(f"  published: Chung'24 8-bit GPU {A_CHUNG_8BIT_GPU_US_PER_SLOT} us/slot; TFHE PBS H100 {out['tfhe_pbs_us_h100']} us")
    for name in SHAPES:
        m = out[name]
        print(f"== {name} ==  HE linears [est] {m['he_linear_ms_per_token_est']} ms/token (coefficient RLWE);"
              f" published CKKS-slot projections scaled {m['he_linear_published_ckks_s_per_token']} s/token")
        for ctx in (1024, 4096):
            c = m[f"ctx{ctx}"]
            e = c["elements"]
            print(f"  ctx {ctx}: wide requants/token {e['wide_per_token']/1e6:.2f} M, 12-bit LUTs/token "
                  f"{e['lut12_per_token']/1e6:.2f} M; full-slot amortised GPU-s/token "
                  f"{c['amortised_full_slots']['gpu_s_lo']}-{c['amortised_full_slots']['gpu_s_hi']}"
                  f" (TFHE PBS equivalent {c['amortised_full_slots']['tfhe_pbs_equiv_gpu_s']})")
            for case in ("opt", "mid", "pess"):
                for label, r in c[f"schedules_{case}"].items():
                    if case != "opt" and label.startswith("S0"):
                        continue
                    print(f"    [{case:4s}] {label[:60]:60s} trips {r['trips']:3d}  HE {r['he_latency_s']:7.2f} s"
                          f"  GPU-s {r['gpu_s_per_token']:7.1f}  tok/s@5/20/50 {r['tok_s@5ms']}/{r['tok_s@20ms']}/"
                          f"{r['tok_s@50ms']}")
        t = m["target_3toks_S3"]
        print(f"  3 tok/s @20 ms: S3 needs {t['S3_ctx1024_speedup_needed']}x ({t['S3_ctx1024_orders']} orders) at 1k,"
              f" {t['S3_ctx4096_speedup_needed']}x ({t['S3_ctx4096_orders']}) at 4k over 'opt'"
              f" (t_boot {t['S3_ctx1024_t_boot_needed_ms']} / {t['S3_ctx4096_t_boot_needed_ms']} ms);"
              f" S1 chain {t['S1_chain_per_layer_ms_opt']} ms/layer = {t['S1_breakeven_speedup_at_rtt']}x one RTT")
        L = SHAPES[name][0]
        for lab, trips in (("pgw parallel blocks L+1", L + 1), ("pgw fused2 + speculation T=3", 2 * L / 3),
                           ("pgw parallel + T=3", (L + 1) / 3)):
            ts = "/".join(str(round(1e3 / (trips * (r + TRIP_WORK_MS)), 2)) for r in RTTS_MS)
            print(f"  reference {lab:30s} tok/s@5/20/50 {ts}")
        b = m["bytes"]
        print(f"  bytes: up {b['up_kB']} kB, down {b['down_kB']} kB per token; encrypted KV "
              f"{b['kv_MB_per_cached_token']} MB per cached token")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
