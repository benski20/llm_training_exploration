#!/usr/bin/env python3
"""Numbers of ``consumer-he-islands.md``: can the provider evaluate whole blocks under HE between client trips?

Run from ``pgw/``: ``python research/reviews/consumer_he_islands_numbers.py [--json out.json]``.

Standard library only. Constants named ``A_*`` are published anchors (source in the note, section 11); ``M_*`` are
measured here (CPU, this box); everything else is an estimate derived by the rule written next to it. pgw reference
numbers (trips, per-trip overhead) come from ``consumer-round-trips.md`` section 9.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

# ---------------------------------------------------------------------------------------------------------------
# Shapes: (layers, d_model, intermediate, q width = heads*head_dim, kv width, q heads, vocab)
SHAPES = {
    "7B": (28, 3584, 18944, 3584, 512, 28, 152064),
    "14B": (48, 5120, 13824, 5120, 1024, 40, 152064),
    "32B": (64, 5120, 27648, 5120, 1024, 40, 152064),
}
CTX = (1024, 4096)
RTTS = (5.0, 20.0, 50.0)

# ---------------------------------------------------------------------------------------------------------------
# Published anchors.
#: Agullo-Domingo, Pascoe, Vera-Lopez, Alexandru, Al Badawi, Abellan, Polyakov, "High Throughput Meets Low Latency:
#: CKKS Functional Bootstrapping on GPUs", arXiv 2611.31335 / ePrint 2026/2989, Table 7: latency [ms] of ONE
#: discrete-CKKS functional bootstrapping (exact LUT Z_p -> Z_p, failure <= 2^-40 per value, 128-bit) for
#: n = 1, 64, 1024, N/2, N values; best of the HT / SE rows; N = 2^14 (1 bit), 2^15 (2-6 bits), 2^16 (8-12 bits).
A_DCKKS_N = {1: 1 << 14, 2: 1 << 15, 4: 1 << 15, 6: 1 << 15, 8: 1 << 16, 10: 1 << 16, 12: 1 << 16}
A_DCKKS_MS = {
    "RTX PRO 6000": {1: (2.05, 2.33, 3.14, 3.83, 5.05), 2: (2.33, 2.49, 4.18, 4.90, 6.24),
                     4: (3.08, 3.73, 5.06, 6.41, 8.46), 6: (4.24, 5.05, 9.38, 18.0, 23.0),
                     8: (13.1, 15.5, 19.8, 23.1, 34.3), 10: (20.4, 23.5, 28.6, 32.9, 51.7),
                     12: (36.1, 39.2, 46.7, 54.7, 88.7)},
    "B200": {1: (2.38, 2.70, 3.64, 4.32, 5.81), 2: (2.70, 2.77, 4.44, 5.25, 6.92),
             4: (3.54, 4.02, 5.35, 6.65, 9.07), 6: (4.76, 5.10, 10.1, 17.6, 23.0),
             8: (14.3, 15.7, 19.7, 22.9, 35.3), 10: (22.2, 24.1, 29.0, 32.6, 53.4),
             12: (40.3, 41.5, 51.1, 56.8, 95.5)},
}
#: same paper, Table 2 (continuous CKKS, APPROXIMATE, RTX PRO 6000, N = 2^15, one level left): 32,768 slots,
#: sigmoid 7.02 ms at 7.5 bits, GELU 7.36 ms at 7.5 bits; 16,384 slots: 5.48 / 5.55 ms at 7.4 bits.
A_CKKS_ACT_MS = {"n16k": 5.55, "n32k": 7.36, "bits": 7.4}
#: TFHE-rs (Zama). Single-value PBS latency on H100: 0.874 / 0.971 / 9.9 ms for 2 / 4 / 6-bit messages (TFHE-rs GPU
#: docs, quoted by the paper above); on B200 0.92 / 1.01 / 5.01 ms for 2 / 4 / 6 bits (the paper's Table 7);
#: no TFHE-rs parameter set for one PBS of 10 or 12 bits. Throughput: 47,900 PBS/s per H100, degree-2048
#: polynomials (v1.7, Zama blog 2026-07-27); 189,000 4-bit PBS/s on 8x H100 (Zama blog 2025-09-17).
A_TFHE_LAT_MS_H100 = {2: 0.874, 4: 0.971, 6: 9.9}
A_TFHE_LAT_MS_B200 = {2: 0.92, 4: 1.01, 6: 5.01}
A_TFHE_PBS_S_H100 = 47_900
#: Park et al. 2026 (arXiv 2601.18511v2) Table VI, Llama-3-8B, CKKS decode, 1 GPU: linear projections take
#: 135 + 80 + 133 + 71 = 419 ms per layer (218M weights per layer).
A_CKKS_PROJ_MS_PER_LAYER = 419.0
A_LLAMA8B_LAYER_WEIGHTS = 4096 * 6144 + 4096 * 4096 + 3 * 4096 * 14336
#: GPU datasheets (dense INT8 tensor TOPS, HBM GB/s): H100 SXM 1979 / 3350, T4 130 / 320, B200 4500 / 8000.
A_GPU = {"H100": (1979e12, 3.35e12), "T4": (130e12, 0.32e12), "B200": (4500e12, 8.0e12)}
#: HE standard (2018), 128-bit classical, ternary secret, sigma 3.2: max log2 q per LWE/RLWE dimension.
A_HE_STD_LOGQ = {1024: 27, 2048: 54, 4096: 109, 8192: 218, 16384: 438, 32768: 881}

# Measured here: Concrete-python 2.11.0 (CPU, 4 vCPU of a shared box), one univariate TLU per element
# (KS + PBS), vectors of 32 (4-8 bits) / 4 (10 bits) values, exact on every value; see the note, section 3.4.
M_CONCRETE_CPU = {
    4: {"pbs_per_s": 68.9, "N": 1024, "k": 2, "n": 822, "bsk_mb": 121.2, "ksk_mb": 40.5, "keygen_s": 1.1},
    6: {"pbs_per_s": 22.5, "N": 4096, "k": 1, "n": 899, "bsk_mb": 117.8, "ksk_mb": 118.0, "keygen_s": 3.4},
    8: {"pbs_per_s": 4.44, "N": 16384, "k": 1, "n": 1031, "bsk_mb": 540.5, "ksk_mb": 676.3, "keygen_s": 31.3},
}

# pgw references: per-trip overhead beyond the RTT (client work + transport + device), from the tok/s table of
# consumer-round-trips.md section 9 (fused2 folded, T = 1): 7B 56 trips at 0.87 tok/s @ 20 ms -> ~0.5 ms; 32B 128
# trips at 0.37 tok/s -> ~1.1 ms. 14B interpolated.
PGW_TRIP_OVERHEAD_MS = {"7B": 0.55, "14B": 0.8, "32B": 1.1}
GPU_EFF = 0.6  # fraction of dense INT8 peak a well-tuned GEMM reaches (assumption)
GPU_HOUR_USD = (2.0, 3.5)  # H100-class rental range (assumption)


# ---------------------------------------------------------------------------------------------------------------
def nonlinear_counts(name: str, ctx: int) -> dict[str, Any]:
    """Non-linear elements per decoded token (one row), whole model (item 3)."""
    L, d, inter, qw, kvw, heads, _ = SHAPES[name]
    per_layer = {
        "silu": inter,
        "glu_product (ct x ct)": inter,
        "requant gate/up (wide -> 12 bit)": 2 * inter,
        "rmsnorm squares (2 norms)": 2 * d,
        "rmsnorm rsqrt": 2,
        "rmsnorm scaling (ct x ct)": 2 * d,
        "softmax exp": heads * ctx,
        "softmax max (comparisons)": heads * ctx,
        "softmax reciprocal": heads,
        "softmax normalise (ct x ct)": heads * ctx,
        "QK^T products (ct x ct, server-held KV)": qw * ctx,
        "AV products (ct x ct, server-held KV)": qw * ctx,
    }
    tot = {k: v * L for k, v in per_layer.items()}
    mlp = sum(tot[k] for k in ("silu", "glu_product (ct x ct)", "requant gate/up (wide -> 12 bit)"))
    norm = sum(v for k, v in tot.items() if k.startswith("rmsnorm"))
    soft = sum(v for k, v in tot.items() if k.startswith("softmax"))
    attn = tot["QK^T products (ct x ct, server-held KV)"] + tot["AV products (ct x ct, server-held KV)"]
    return {"per_token": tot, "mlp": mlp, "norm": norm, "softmax": soft, "attention_products": attn,
            "all": mlp + norm + soft + attn}


def dckks_ms(bits: int, values: int, gpu: str = "RTX PRO 6000") -> float:
    """Latency of one discrete-CKKS LUT stage over `values` values on one GPU: interpolate Table 7 in n, and run
    ceil(values / N) ciphertexts back to back when more than N values."""
    N = A_DCKKS_N[bits]
    row = A_DCKKS_MS[gpu][bits]
    if values > N:
        return math.ceil(values / N) * row[4]
    pts = (1, 64, 1024, N // 2, N)
    for (n0, t0), (n1, t1) in zip(zip(pts, row), zip(pts[1:], row[1:])):
        if values <= n1:
            f = (math.log2(max(values, 1)) - math.log2(n0)) / (math.log2(n1) - math.log2(n0))
            return t0 + f * (t1 - t0)
    return row[4]


def dckks_stage(bits: int, values: int, gpus: int = 1, gpu: str = "RTX PRO 6000") -> dict[str, float]:
    """One LUT stage spread over `gpus` GPUs (ciphertexts split; one ciphertext cannot be split)."""
    N = A_DCKKS_N[bits]
    cts = max(1, math.ceil(values / N))
    per_gpu = math.ceil(cts / gpus)
    per_ct_values = min(values, N)
    t_ct = dckks_ms(bits, per_ct_values, gpu)
    return {"latency_ms": per_gpu * t_ct, "gpu_ms": cts * t_ct, "cts": cts}


def lut_throughput() -> dict[str, Any]:
    """Item 3: exact-LUT throughput per GPU (values/s) at full packing vs TFHE-rs PBS."""
    out: dict[str, Any] = {}
    for gpu, rows in A_DCKKS_MS.items():
        out[f"dckks_{gpu}"] = {b: round(A_DCKKS_N[b] / (r[4] / 1e3)) for b, r in rows.items()}
        out[f"dckks_{gpu}_single_value_ms"] = {b: r[0] for b, r in rows.items()}
    out["tfhe_h100_pbs_per_s"] = {4: A_TFHE_PBS_S_H100, 6: round(A_TFHE_PBS_S_H100 * A_TFHE_LAT_MS_H100[4]
                                                                   / A_TFHE_LAT_MS_H100[6])}
    out["concrete_cpu_4vcpu_pbs_per_s [measured]"] = {b: v["pbs_per_s"] for b, v in M_CONCRETE_CPU.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
def lwe_dimension_needed(msg_bits: int, w_norm_bits: float, tail_bits: float = 3.2) -> dict[str, Any]:
    """Item 2: the smallest HE-standard dimension whose log(q / sigma) holds message + W-noise growth + tail."""
    need = msg_bits + w_norm_bits + tail_bits + 1
    for n, logq in sorted(A_HE_STD_LOGQ.items()):
        if logq - math.log2(3.2) >= need:
            return {"need_log_q_over_sigma": round(need, 1), "n": n, "log_q": logq}
    return {"need_log_q_over_sigma": round(need, 1), "n": None}


def linear_cost(name: str) -> dict[str, Any]:
    """Item 2: int8 x LWE GEMM time per token: public a (precomputed hint; only the b-part online) vs data-dependent
    a (n + 1 columns x byte planes), for every linear of the model and for the island's data-dependent set."""
    L, d, inter, qw, kvw, _, vocab = SHAPES[name]
    w_all = L * (d * (qw + 2 * kvw) + qw * d + 3 * d * inter)
    w_dd = L * (d * inter + d * (qw + 2 * kvw))  # S1: down + next qkv see bootstrap outputs
    w_norm_bits = math.log2(127 * math.sqrt(max(d, inter)))  # worst-case int8 row of the widest input
    k32 = lwe_dimension_needed(32, w_norm_bits)
    k56 = lwe_dimension_needed(56, w_norm_bits)
    cases = {"K32 (n=2048, q=2^64, 8 planes)": (2048, 8), "K56 (n=4096, q=2^96, 12 planes)": (4096, 12)}
    res: dict[str, Any] = {"weights_all": w_all, "weights_island_dd": w_dd, "k32_dim": k32, "k56_dim": k56,
                           "w_norm_bits_worst": round(w_norm_bits, 1)}
    for gpu, (tops, bw) in A_GPU.items():
        ridge = tops / (2 * bw)
        g: dict[str, Any] = {"ridge_columns": round(ridge), "plaintext_ms": round(w_all / bw * 1e3, 2),
                             "fits_int8_16GB": w_all < 14e9}
        for label, (n, planes) in cases.items():
            cols = (n + 1) * planes
            pub = max(w_all / bw, 2 * w_all * planes / (tops * GPU_EFF))  # public a: b-part only (planes cols)
            dd_all = max(w_all / bw, 2 * w_all * cols / (tops * GPU_EFF))
            dd_isl = max(w_dd / bw, 2 * w_dd * cols / (tops * GPU_EFF))
            g[label] = {"columns": cols, "public_a_ms": round(pub * 1e3, 2),
                        "data_dep_all_linears_ms": round(dd_all * 1e3, 1),
                        "data_dep_island_set_ms": round(dd_isl * 1e3, 1)}
        res[gpu] = g
    ckks_ns_per_w = A_CKKS_PROJ_MS_PER_LAYER * 1e6 / A_LLAMA8B_LAYER_WEIGHTS
    res["ckks_slot_matvec_island_set_ms (Park anchor, B200-class)"] = round(w_dd * ckks_ns_per_w / 1e6)
    # plain-LWE hint storage for public a (W A, m x n x 8 B) vs pks-v3's compact hint (1.5 KB per output row)
    rows_out = L * (qw + 2 * kvw + d + 2 * inter + d)
    res["public_a_hint_GB_plain_lwe_n2048"] = round(rows_out * 2048 * 8 / 1e9, 1)
    res["public_a_hint_GB_pks_v3_compact"] = round(rows_out * 1536 / 1e9, 2)
    return res


# ---------------------------------------------------------------------------------------------------------------
def island_stages(name: str, scheme: str, rows: int = 1) -> list[tuple[str, int]]:
    """(stage, values) of the HE work in ONE layer for each schedule; every stage is one sequential LUT round.

    S1 "SiLU island" (client computes o-proj locally and sends n2 = norm(h1) masked):
      requant gate/up (exact digit extraction, 31 -> 12 bits: 2 rounds) on 2I, SiLU on I, the GLU product as two
      quarter-square LUTs that output the rounded 12-bit m directly on 2I values.
    S2 "MLP + norm island" (no local o-proj): S1 plus norm2 under HE: requant h1 (41-bit residual grid: 3 rounds)
      on d, squares on d, rsqrt of the wide sum (3 + 1 rounds on 1 value), n2 = h1 x rho (one product round, 2d).
    S3 "whole layer" (server-held encrypted KV, ctx tokens): S2 + norm1 (same 8 rounds) + attention.
    """
    L, d, inter, qw, kvw, heads, _ = SHAPES[name]
    I = inter * rows
    dd = d * rows
    s1 = [("requant gate/up 1", 2 * I), ("requant gate/up 2", 2 * I), ("silu", I), ("glu product", 2 * I)]
    norm = [("requant h 1", dd), ("requant h 2", dd), ("requant h 3", dd), ("square", dd),
            ("rsqrt requant 1", rows), ("rsqrt requant 2", rows), ("rsqrt requant 3", rows), ("rsqrt", rows),
            ("scale (product)", 2 * dd)]
    if scheme == "S1":
        return s1
    if scheme == "S2":
        return norm + s1
    raise ValueError(scheme)


def attention_stages(name: str, ctx: int, rows: int = 1) -> list[tuple[str, int]]:
    L, d, inter, qw, kvw, heads, _ = SHAPES[name]
    hc = heads * ctx * rows
    st = [("q requant 1", qw * rows), ("q requant 2", qw * rows), ("QK quarter squares", 2 * qw * ctx * rows),
          ("score requant 1", hc), ("score requant 2", hc)]
    st += [(f"max tree {i}", hc >> i) for i in range(1, int(math.log2(ctx)) + 1)]
    st += [("exp", hc), ("sum requant 1", heads * rows), ("sum requant 2", heads * rows), ("reciprocal", heads * rows),
           ("normalise product", 2 * hc), ("AV quarter squares", 2 * qw * ctx * rows), ("out requant 1", qw * rows),
           ("out requant 2", qw * rows)]
    return st


def he_layer(stages: list[tuple[str, int]], bits: int, gpus: int, gpu: str = "RTX PRO 6000") -> dict[str, float]:
    lat = gms = 0.0
    luts = 0
    for _, v in stages:
        s = dckks_stage(bits, v, gpus, gpu)
        lat += s["latency_ms"]
        gms += s["gpu_ms"]
        luts += v
    return {"latency_ms": lat, "gpu_ms": gms, "luts": luts, "stages": len(stages)}


def tok_s(trips: int, rtt: float, per_trip_extra_ms: float, overhead: float, rows: int = 1) -> float:
    return rows / (trips * (rtt + overhead + per_trip_extra_ms) / 1e3)


def schedules(name: str, bits: int = 12, gpus: int = 1, ctx: int = 1024, rows: int = 1,
              lin_gpu: str = "H100") -> dict[str, Any]:
    """Item 5: trips, per-trip HE latency, tok/s at 5 / 20 / 50 ms, GPU-seconds per token (one stream)."""
    L, d, inter, qw, kvw, heads, vocab = SHAPES[name]
    ov = PGW_TRIP_OVERHEAD_MS[name]
    lin = linear_cost(name)[lin_gpu]["K32 (n=2048, q=2^64, 8 planes)"]["data_dep_island_set_ms"] / L
    out: dict[str, Any] = {}
    out["fused2 (2L, today)"] = {"trips": 2 * L, "he_ms_per_layer": 0.0, "gpu_s_per_token": 0.0,
                                 "tok_s": {r: round(tok_s(2 * L, r, 0, ov, rows), 3) for r in RTTS}}
    out["parallel blocks (L+1; needs a different model)"] = {
        "trips": L + 1, "he_ms_per_layer": 0.0, "gpu_s_per_token": 0.0,
        "tok_s": {r: round(tok_s(L + 1, r, 0, ov, rows), 3) for r in RTTS}}
    out["S1 with free HE (lower bound on trips: L)"] = {
        "trips": L, "he_ms_per_layer": 0.0, "gpu_s_per_token": 0.0,
        "tok_s": {r: round(tok_s(L, r, 0, ov, rows), 3) for r in RTTS}}
    for sch in ("S1", "S2"):
        h = he_layer(island_stages(name, sch, rows), bits, gpus)
        extra = h["latency_ms"] + lin
        out[f"{sch} {bits}-bit exact, {gpus} GPU"] = {
            "trips": L, "stages_per_layer": h["stages"], "luts_per_token": h["luts"] * L,
            "he_ms_per_layer": round(extra, 1), "gpu_s_per_token": round((h["gpu_ms"] + lin) * L / 1e3, 2),
            "tok_s": {r: round(tok_s(L, r, extra, ov, rows), 3) for r in RTTS},
            "crossover_rtt_ms_vs_fused2": round(extra - ov, 1)}
    # S3: everything incl. attention under HE, one trip per token (k = L layers per island)
    h2 = he_layer(island_stages(name, "S2", rows) + island_stages(name, "S2", rows)[:9]
                  + attention_stages(name, ctx, rows), bits, gpus)
    lat_tok = h2["latency_ms"] * L
    out[f"S3 whole model {bits}-bit, ctx {ctx}, {gpus} GPU"] = {
        "trips": 1, "stages_per_layer": h2["stages"], "luts_per_token": h2["luts"] * L,
        "he_s_per_token": round(lat_tok / 1e3, 1), "gpu_s_per_token": round(h2["gpu_ms"] * L / 1e3),
        "tok_s": {r: round(rows / ((lat_tok + r + ov) / 1e3), 4) for r in RTTS}}
    # S4 (NOT EXACT): S1 with continuous-CKKS SiLU (7.4 bits) and CKKS products; linears either as Park's
    # slot-packed matvec (anchored) or, optimistically, as the LWE GEMM above.
    act = A_CKKS_ACT_MS["n32k"] * max(1, math.ceil(2 * inter * rows / 32768))
    park = linear_cost(name)["ckks_slot_matvec_island_set_ms (Park anchor, B200-class)"] / L
    for lab, lin_ms in (("Park-anchored matvec", park), ("optimistic LWE-GEMM linears", lin)):
        extra = act + lin_ms
        out[f"S4 CKKS approx ({lab})"] = {
            "trips": L, "he_ms_per_layer": round(extra, 1),
            "tok_s": {r: round(tok_s(L, r, extra, ov, rows), 3) for r in RTTS}}
    return out


def low_precision(name: str) -> dict[str, Any]:
    """S1 at 4 / 6 / 8 / 10 bits (a different, unmeasured quantisation: not pgw's 12-bit reference)."""
    res = {}
    for bits in (4, 6, 8, 10, 12):
        for gpus in (1, 8):
            s = schedules(name, bits, gpus)[f"S1 {bits}-bit exact, {gpus} GPU"]
            res[f"{bits}-bit, {gpus} GPU"] = {"he_ms_per_layer": s["he_ms_per_layer"],
                                              "gpu_s_per_token": s["gpu_s_per_token"], "tok_s": s["tok_s"]}
    # TFHE-rs alternative at 4 bits on H100: throughput-bound (7I PBS per layer)
    L, d, inter, *_ = SHAPES[name]
    for gpus in (1, 8, 64):
        stage_ms = [max(A_TFHE_LAT_MS_H100[4], v / (A_TFHE_PBS_S_H100 * gpus) * 1e3)
                    for _, v in island_stages(name, "S1")]
        res[f"TFHE-rs 4-bit, {gpus} H100"] = {"he_ms_per_layer": round(sum(stage_ms), 1),
                                              "gpu_s_per_token": round(7 * inter * L / A_TFHE_PBS_S_H100, 1)}
    return res


def bytes_s1(name: str, rows: int = 1) -> dict[str, Any]:
    """Item 5: bytes per token of S1 [est]. Up: masked n2 (K32, 4 B) and residual h1 (K56, 7 B) per layer, plus
    offline Enc(r) b-parts (8 B at q = 2^64; 12 B at q = 2^96 for K56). Down: packed RLWE replies after modulus
    switching (2 ring elements per N values, ~(message + 10) bits each): h2 (K56) 16.5 B, raw qkv (K32) 10.5 B;
    the integrity transcript (gate/up 10.5 B, m 5.5 B) is optional (section 6)."""
    L, d, inter, qw, kvw, heads, vocab = SHAPES[name]
    up_online = L * d * (4 + 7)
    up_offline = L * d * (8 + 12)
    down = L * (d * 16.5 + (qw + 2 * kvw) * 10.5)
    transcript = L * (2 * inter * 10.5 + inter * 5.5)
    lwe_unpacked = L * (d + qw + 2 * kvw) * 2049 * 8
    return {"up_online_MB": round(rows * up_online / 1e6, 2), "up_offline_MB": round(rows * up_offline / 1e6, 2),
            "down_MB": round(rows * down / 1e6, 2), "transcript_MB": round(rows * transcript / 1e6, 2),
            "down_if_unpacked_lwe_MB": round(rows * lwe_unpacked / 1e6), "eval_keys_GB_once [est]": "2-6"}


def hardware_needed(name: str, target: float, rtt: float = 20.0, rows: int = 1) -> dict[str, Any]:
    """Item 7: the per-stage LUT latency S1 needs to reach `target` tok/s at `rtt`, vs today's best GPU."""
    L, d, inter, *_ = SHAPES[name]
    ov = PGW_TRIP_OVERHEAD_MS[name]
    budget_per_trip = rows * 1e3 / target / L
    per_stage = (budget_per_trip - rtt - ov) / 4
    today = he_layer(island_stages(name, "S1", rows), 12, 8)["latency_ms"] / 4
    return {"budget_ms_per_trip": round(budget_per_trip, 1), "needed_ms_per_stage": round(per_stage, 2),
            "today_ms_per_stage_12bit_8gpu": round(today, 1),
            "speedup_needed": (round(today / per_stage, 1) if per_stage > 0 else "impossible at this T")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    out: dict[str, Any] = {"lut_throughput": lut_throughput()}
    for name in SHAPES:
        out[name] = {
            "nonlinear": {c: nonlinear_counts(name, c) for c in CTX},
            "linear": linear_cost(name),
            "schedules_12bit_1gpu": schedules(name, 12, 1),
            "schedules_12bit_8gpu": schedules(name, 12, 8),
            "schedules_12bit_8gpu_T3": schedules(name, 12, 8, rows=3),
            "s3_ctx4k_8gpu": schedules(name, 12, 8, ctx=4096)[f"S3 whole model 12-bit, ctx 4096, 8 GPU"],
            "low_precision": low_precision(name),
            "bytes_s1": bytes_s1(name),
            "hardware": {f"{t} tok/s, T={T}": hardware_needed(name, t, rows=T)
                         for t in ((3.0,) if name == "7B" else (1.0,)) for T in (1, 2, 3)},
        }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, default=str)

    print("== exact LUT throughput per GPU at full packing (values/s) and single-value latency (ms)")
    for k, v in out["lut_throughput"].items():
        print(f"  {k}: {v}")
    for name in SHAPES:
        o = out[name]
        print(f"\n===== {name}")
        for c in CTX:
            n = o["nonlinear"][c]
            print(f"  ctx {c}: non-linear elements/token: MLP {n['mlp']/1e6:.2f}M, norms {n['norm']/1e6:.3f}M, "
                  f"softmax {n['softmax']/1e6:.2f}M, attention ct x ct products {n['attention_products']/1e6:.0f}M")
        lc = o["linear"]
        print(f"  linear: weights {lc['weights_all']/1e9:.2f}G, worst ||w|| 2^{lc['w_norm_bits_worst']}, "
              f"K32 needs {lc['k32_dim']}, K56 needs {lc['k56_dim']}")
        for gpu in A_GPU:
            g = lc[gpu]
            print(f"    {gpu}: ridge {g['ridge_columns']} cols, plaintext {g['plaintext_ms']} ms/token, "
                  f"fits 16GB {g['fits_int8_16GB']}")
            for lab in ("K32 (n=2048, q=2^64, 8 planes)", "K56 (n=4096, q=2^96, 12 planes)"):
                print(f"      {lab}: {g[lab]}")
        print(f"    CKKS slot matvec (Park anchor) island set: {lc['ckks_slot_matvec_island_set_ms (Park anchor, B200-class)']} ms/token;"
              f" public-a hint: plain LWE {lc['public_a_hint_GB_plain_lwe_n2048']} GB vs pks-v3 {lc['public_a_hint_GB_pks_v3_compact']} GB")
        for lab in ("schedules_12bit_1gpu", "schedules_12bit_8gpu", "schedules_12bit_8gpu_T3"):
            print(f"  -- {lab}")
            for k, v in o[lab].items():
                print(f"    {k}: {v}")
        print(f"  -- S3 ctx 4k, 8 GPU: {o['s3_ctx4k_8gpu']}")
        print("  -- S1 by precision")
        for k, v in o["low_precision"].items():
            print(f"    {k}: {v}")
        print(f"  -- bytes S1: {o['bytes_s1']}")
        for k, v in o["hardware"].items():
            print(f"  -- hardware for {k}: {v}")


if __name__ == "__main__":
    main()
