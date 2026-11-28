#!/usr/bin/env python3
"""Numbers of ``consumer-prepared-material.md``: material per token for non-interactive non-linear evaluation.

Run from ``pgw/``: ``python research/reviews/consumer_prepared_material_numbers.py [--json out.json] [--section S]``.

Standard library only. Nothing here is measured. Each constant is one of three kinds:
  * a published formula or figure (``P_*``, source in the note's section 10);
  * an estimate (``E_*``), with the reason written next to it;
  * a pgw figure copied from ``consumer-round-trips.md`` / ``consumer-bandwidth.md`` (``PGW_*``).
The note marks the derived numbers [est].

Model. A "non-linear value" is one output of a stage the client computes today (SiLU*up, softmax, RMSNorm). For
each stage and each technique the material is a count of gadgets times a size per gadget in bits:
  DECOMP(B)  arithmetic label of a B-bit integer -> B Boolean labels;
  LUT(n, m)  garbled lookup table, n input bits -> m output bits (Boolean labels out);
  MULT(l)    product of two secret l-bit values;
  B2A(m)     m Boolean labels -> one arithmetic label (one projection ciphertext per bit).
GEMMs run free on arithmetic labels (label = A + x * Delta over Z_2^64 lanes; W * label is the label of W x).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

KAPPA = 128  # computational security parameter, bits (label length)

# ---------------------------------------------------------------------------------------------------------------
# Shapes, Qwen2.5 instruct: (layers, d_model, intermediate, q heads, kv heads, head_dim, vocab, int8 weight GB)
SHAPES = {
    "7B": (28, 3584, 18944, 28, 4, 128, 152064, 7.6),
    "14B": (48, 5120, 13824, 40, 8, 128, 152064, 14.7),
    "32B": (64, 5120, 27648, 40, 8, 128, 152064, 32.8),
}
CONTEXTS = (1024, 4096)

# ---------------------------------------------------------------------------------------------------------------
# Published gadget costs (bits). See the note's section 10.
P_AND_HALFGATES = 2 * KAPPA  # Zahur-Rosulek-Evans, Eurocrypt'15
P_AND_THREEHALVES = 1.5 * KAPPA + 5  # Rosulek-Roy, Crypto'21 (1.5 kappa + 5)
P_AND_BITGC = 6  # BitGC concrete variant (Liu-Wang-Yang-Yu, Eurocrypt'25; Wang, Simons 2025 slides): AND = 6 bits
P_BITGC_MS_PER_GATE_CPU = (1.0 + 3.0, 7.0 + 3.0)  # offline 1-7 ms + garbling 3 ms per gate, one CPU thread [slides]
P_BITGC_US_PER_GATE_FPGA = (0.1 + 0.2, 0.4 + 0.2)  # FPGA estimate in the same slides


def lut_naive(n: int, m: int, arith_out: bool = False) -> float:
    """Classical point-and-permute garbled table with row reduction: 2^n - 1 rows; each row carries m output
    labels (Boolean out) or one kappa-bit arithmetic label (arithmetic out)."""
    return (2 ** n - 1) * (KAPPA if arith_out else m * KAPPA)


def lut_logrow(n: int, m: int) -> float:
    """Heath-Kolesnikov-Ng, Eurocrypt'24 (ePrint 2024/369), abstract: (n-1) kappa + n m kappa + 2^n m bits."""
    return (n - 1) * KAPPA + n * m * KAPPA + 2 ** n * m


#: Toss (Ng-Kolesnikov, ePrint 2025/1685): O(sqrt(N) m sqrt(kappa)) "with a small constant". The constant is not
#: in the abstract; E_TOSS_C brackets it (estimate). The scheme targets large N; at N = 2^12 it may not apply.
E_TOSS_C = (2.0, 3.0, 6.0)


def lut_toss(n: int, m: int, c: float) -> float:
    return c * math.sqrt(2 ** n) * m * math.sqrt(KAPPA) + n * KAPPA  # + input labels (estimate)


#: Liu-Liu-Peng (ePrint 2025/254), HSS-based garbled LUT under DCR: O(n lambda_DCR + m lambda). lambda_DCR is the
#: size of a DCR group element: Z_{N^2} with |N| = 2048-3072 (estimate 4096-6144 bits); constant 1 (estimate).
E_LAMBDA_DCR = (4096, 6144)


def lut_hss(n: int, m: int, lam_dcr: int) -> float:
    return n * lam_dcr + m * KAPPA


def lut_bool_ands(n: int, m: int) -> float:
    """AND count of a generic n -> m function as a Boolean circuit (Lupanov order m 2^n / n; estimate)."""
    return m * 2 ** n / n


def mult_bool_ands(l: int) -> float:
    """Schoolbook l x l -> 2l multiplier: l^2 partial-product ANDs + ~l^2 adder ANDs (estimate)."""
    return 2 * l * l - l


#: Heath, Eurocrypt'24 (ePrint 2024/139): arithmetic gates over Z_m in O(l kappa) bits, hash-based. The constant is
#: not in the abstract (estimate 2-8, central 4).
E_MULT_ARITH_C = (2.0, 4.0, 8.0)
#: Arithmetic -> Boolean bit decomposition, O(B kappa) class (Li-Liu Eurocrypt'23 and Heath'24 give efficient
#: decomposition; their exact constants are not used here). Estimate: c_D in 1-4, central 2.
E_DECOMP_C = (1.0, 2.0, 4.0)

# ---------------------------------------------------------------------------------------------------------------
# Bit widths in the integer reference a garbled stage would pin (estimates; section 1.1 of the note).
W_ACT = 12  # activation bits (pgw's A12)
W_GATE_ACC = 27  # gate/up accumulator of a 12-bit x int8 GEMM, K32A12C27
W_RESID = 41  # residual on a linear's output grid, measured max |H| (consumer-round-trips.md 2.3)
W_SCORE = 31  # q.k score accumulator (12 + 12 + log2(128) bits), estimate
E_FSS_DCF_BITS = lambda n, l: n * (KAPPA + l + 2)  # noqa: E731 DCF key, BCG+21 style (from memory; estimate)
E_FSS_DPF_BITS = lambda n: n * (KAPPA + 2) + KAPPA  # noqa: E731 DPF key, BGI'16 style (from memory; estimate)


def profiles() -> dict[str, dict[str, Any]]:
    """Technique profiles: bits per gadget, three points (optimistic, central, pessimistic) where uncertain."""
    out: dict[str, dict[str, Any]] = {}
    for name, and_bits in (("half-gates (all-Boolean gadgets)", P_AND_HALFGATES),
                           ("three-halves (all-Boolean gadgets)", P_AND_THREEHALVES)):
        out[name] = {
            "DECOMP": lambda B, k, a=and_bits: E_DECOMP_C[k] * B * KAPPA,
            "LUT": lambda n, m, k, a=and_bits: lut_bool_ands(n, m) * a,
            "MULT": lambda l, k, a=and_bits: mult_bool_ands(l) * a,
            "B2A": lambda m, k: m * KAPPA,
            "assumption": "hash (circular correlation robust)", "class": "MiniCrypt",
        }
    out["three-halves + naive garbled table (arith out)"] = {
        "DECOMP": lambda B, k: E_DECOMP_C[k] * B * KAPPA,
        "LUT": lambda n, m, k: lut_naive(n, m, arith_out=True),
        "MULT": lambda l, k: mult_bool_ands(l) * P_AND_THREEHALVES,
        "B2A": lambda m, k: 0.0 if m == W_ACT else m * KAPPA,  # the LUT already outputs an arithmetic label
        "assumption": "hash", "class": "MiniCrypt",
    }
    out["logrow LUT + arithmetic mult (best published hash-based)"] = {
        "DECOMP": lambda B, k: E_DECOMP_C[k] * B * KAPPA,
        "LUT": lambda n, m, k: lut_logrow(n, m),
        "MULT": lambda l, k: E_MULT_ARITH_C[k] * l * KAPPA,
        "B2A": lambda m, k: m * KAPPA,
        "assumption": "hash", "class": "MiniCrypt",
    }
    out["Toss LUT + arithmetic mult (hash-based, constant estimated)"] = {
        "DECOMP": lambda B, k: E_DECOMP_C[k] * B * KAPPA,
        "LUT": lambda n, m, k: lut_toss(n, m, E_TOSS_C[k]),
        "MULT": lambda l, k: E_MULT_ARITH_C[k] * l * KAPPA,
        "B2A": lambda m, k: m * KAPPA,
        "assumption": "hash", "class": "MiniCrypt",
    }
    out["HSS LUT (DCR) + arithmetic mult"] = {
        "DECOMP": lambda B, k: E_DECOMP_C[k] * B * KAPPA,
        "LUT": lambda n, m, k: lut_hss(n, m, E_LAMBDA_DCR[min(k, 1)]),
        "MULT": lambda l, k: E_MULT_ARITH_C[k] * l * KAPPA,
        "B2A": lambda m, k: m * KAPPA,
        "assumption": "DCR (+ hash)", "class": "public-key",
    }
    out["BitGC (RLWE, 6 bits per AND, everything Boolean)"] = {
        "DECOMP": lambda B, k: E_DECOMP_C[k] * B * P_AND_BITGC * 2,  # a B-bit adder-like circuit, ~2B ANDs
        "LUT": lambda n, m, k: lut_bool_ands(n, m) * P_AND_BITGC,
        "MULT": lambda l, k: mult_bool_ands(l) * P_AND_BITGC,
        "B2A": lambda m, k: m * P_AND_BITGC,
        "assumption": "circular-secure RLWE", "class": "public-key",
    }
    return out


def gadget_counts(model: str, ctx: int) -> dict[str, dict[str, float]]:
    """Gadget counts per decode token (one row), per stage, as a dict {gadget-key: count}.

    Keys: ('DECOMP', B), ('LUT', n, m), ('MULT', l), ('B2A', m). The stages are what the client computes today.
    """
    L, d, inter, nq, nkv, hd, vocab, _ = SHAPES[model]
    silu = {("DECOMP", W_GATE_ACC): 2 * L * inter, ("LUT", 12, 12): L * inter, ("MULT", 12): L * inter,
            ("B2A", 24): L * inter}
    # RMSNorm (both norms of a layer): squares of the 12-bit-truncated residual, one rsqrt LUT, the scaling of
    # the d inputs before the next linear, back to arithmetic labels.
    norm = {("DECOMP", W_RESID): 2 * L * d, ("MULT", 12): 2 * L * 2 * d, ("B2A", 24): 2 * L * d,
            ("B2A", 12): 2 * L * d, ("LUT", 16, 12): 2 * L, ("DECOMP", 36): 2 * L}
    # softmax per head: exp of every score (after max-subtraction: a comparison per score), one reciprocal per
    # head, the normalisation product per score.
    sc = L * nq * ctx
    soft = {("DECOMP", W_SCORE): sc, ("LUT", 12, 12): sc, ("B2A", 12): sc, ("MULT", 12): sc,
            ("LUT", 16, 12): L * nq, ("DECOMP", 36): L * nq, ("CMP", W_SCORE): sc}
    # the two secret x secret products of attention (q K^T and P V) if attention ran on the server
    attn_core = {("MULT", 12): 2 * L * nq * hd * ctx}
    return {"silu_up": silu, "rmsnorm": norm, "softmax": soft, "attn_products": attn_core}


def stage_bits(counts: dict, prof: dict, k: int) -> float:
    tot = 0.0
    for key, c in counts.items():
        kind = key[0]
        if kind == "DECOMP":
            tot += c * prof["DECOMP"](key[1], k)
        elif kind == "LUT":
            tot += c * prof["LUT"](key[1], key[2], k)
        elif kind == "MULT":
            tot += c * prof["MULT"](key[1], k)
        elif kind == "B2A":
            tot += c * prof["B2A"](key[1], k)
        elif kind == "CMP":  # comparison of a B-bit value with a running max: decomposition is already counted;
            tot += c * key[1] * P_AND_THREEHALVES  # B ANDs (estimate)
    return tot


def accounting() -> dict[str, Any]:
    """Section 1: material per token, GB, per model x context x stage x technique (opt / central / pess)."""
    res: dict[str, Any] = {}
    for model in SHAPES:
        for ctx in CONTEXTS:
            g = gadget_counts(model, ctx)
            row: dict[str, Any] = {"counts": {s: _ncount(c) for s, c in g.items()}}
            for pname, prof in profiles().items():
                row[pname] = {s: tuple(round(stage_bits(c, prof, k) / 8e9, 3) for k in (0, 1, 2))
                              for s, c in g.items()}
            res[f"{model}@{ctx}"] = row
    return res


def _ncount(c: dict) -> int:
    """The number of non-linear outputs of a stage (LUT outputs, or products for attention)."""
    luts = sum(v for k, v in c.items() if k[0] == "LUT")
    return int(luts if luts else sum(c.values()))


def per_value() -> dict[str, Any]:
    """Bytes of material per SiLU*up output, per technique (central), with the split by gadget."""
    out = {}
    for pname, prof in profiles().items():
        parts = {"2 x DECOMP(27)": 2 * prof["DECOMP"](W_GATE_ACC, 1), "LUT(12,12)": prof["LUT"](12, 12, 1),
                 "MULT(12)": prof["MULT"](12, 1), "B2A(24)": prof["B2A"](24, 1)}
        out[pname] = {k: round(v / 8) for k, v in parts.items()} | {"total_B": round(sum(parts.values()) / 8)}
    out["one-time truth table, plaintext (INSECURE with one evaluator)"] = {"total_B": 2 ** 12 * 12 // 8}
    out["FSS keys, server's share (two evaluators: NOT non-interactive)"] = {
        "total_B": round((E_FSS_DCF_BITS(W_GATE_ACC, 12) * 2 + E_FSS_DPF_BITS(12) + 3 * 64) / 8)}
    out["floor illustration: one kappa-bit label per value"] = {"total_B": KAPPA // 8}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Section 3: hybrid designs, trips x RTT + bytes / link.
PGW_CLIENT_MS_PER_TRIP = 0.65  # fused pair trip client work 0.58 ms (32B, measured) + 0.05 ms transport
HBM_TBS, PAIR_FACTOR = 1.25, 1.22  # measured H100 effective rate and pair-op factor (consumer-round-trips.md 9)
E_LABEL_GEMM_FACTOR = 1.3  # GEMM on 64-bit label lanes instead of int8 x int32: memory-bound, wider columns (est)
E_GPU_HASH_PER_S = 5e10  # fixed-key AES / hash blocks per second per H100 (estimate)
E_CPU_HASH_PER_S = 5e8  # fixed-key AES-NI blocks per second per client core (estimate)
LINKS_MBIT = (100, 1000)
RTTS_MS = (5, 20, 50)


def online_bytes(model: str, design: str) -> tuple[float, float]:
    """Online bytes per decode token (up, down), excluding masks / material (made offline)."""
    L, d, inter, nq, nkv, hd, vocab, _ = SHAPES[model]
    q = (nq + 2 * nkv) * hd
    if design == "fused2":  # K56, 7 B per element (consumer-bandwidth.md section 1)
        return 7 * L * (3 * d + inter), 7 * (L * (2 * d + 2 * inter + q) + vocab)
    if design == "parallel":
        return 7 * L * (2 * d + inter), 7 * (L * (d + q + 2 * inter) + vocab)
    if design == "island":  # labels 16 B: up a (d); down qkv' + h2 (d); logits as labels at the end
        return 16 * L * d, 16 * (L * (q + d) + vocab)
    raise ValueError(design)


def pass_ms(model: str, design: str, rtt: float, link_mbit: float, material_online_B: float = 0.0,
            gpu_extra_ms: float = 0.0) -> float:
    L = SHAPES[model][0]
    trips = {"fused2": 2 * L, "parallel": L + 1, "island": L}[design]
    dev = SHAPES[model][7] / HBM_TBS * PAIR_FACTOR * (E_LABEL_GEMM_FACTOR if design == "island" else 1.0)
    up, down = online_bytes(model, design)
    bw = link_mbit * 1e6 / 8
    return (trips * (rtt + PGW_CLIENT_MS_PER_TRIP) + dev + gpu_extra_ms
            + 1e3 * (up + down + material_online_B) / bw)


def island_material_B(model: str, prof_name: str, k: int) -> float:
    """Material of the 'MLP island': norm2 + SiLU*up garbled per layer (norm1 handled by the client)."""
    L, d, inter, *_ = SHAPES[model]
    prof = profiles()[prof_name]
    g = gadget_counts(model, 1024)
    norm_half = {key: v / 2 for key, v in g["rmsnorm"].items()}  # one of the two norms per layer
    return (stage_bits(g["silu_up"], prof, k) + stage_bits(norm_half, prof, k)) / 8


def hybrids() -> dict[str, Any]:
    best = "Toss LUT + arithmetic mult (hash-based, constant estimated)"
    ref = "logrow LUT + arithmetic mult (best published hash-based)"
    out: dict[str, Any] = {}
    for model in SHAPES:
        L = SHAPES[model][0]
        mat = {name: [island_material_B(model, name, k) for k in (0, 1, 2)] for name in (best, ref)}
        m_opt = mat[best][0]
        # GPU and client work for the island, from hash counts: ~material/16 B + 2^12 per LUT (estimate)
        luts = L * SHAPES[model][2]
        hashes = m_opt / 16 + luts * 2 ** 12
        gpu_ms = 1e3 * hashes / E_GPU_HASH_PER_S
        client_core_s = hashes / E_CPU_HASH_PER_S
        rows = {}
        for link in LINKS_MBIT:
            for rtt in RTTS_MS:
                f2 = pass_ms(model, "fused2", rtt, link)
                par = pass_ms(model, "parallel", rtt, link)
                isl_off = pass_ms(model, "island", rtt, link, 0.0, gpu_ms)
                isl_on = pass_ms(model, "island", rtt, link, m_opt, gpu_ms)
                rows[f"{link}Mbit/{rtt}ms"] = {"fused2": round(1e3 / f2, 3), "parallel(no Qwen ckpt)": round(1e3 / par, 3),
                                               "island, material prefetched": round(1e3 / isl_off, 3),
                                               "island, material online": round(1e3 / isl_on, 5)}
        # offline budget: material per hour of chat at the prefetched island rate (20 ms, 1 Gbit/s)
        isl20 = pass_ms(model, "island", 20, 1000, 0.0, gpu_ms)
        saved_ms = pass_ms(model, "fused2", 20, 1000) - isl20  # time the island saves per token at 20 ms, 1 Gbit/s
        r = 1e3 / isl20
        gb_hour = m_opt * r * 3600 / 1e9
        out[model] = {
            "trips fused2 / parallel / island": (2 * L, L + 1, L),
            "island material per token GB (optimistic / central / pess), " + best: tuple(round(x / 1e9, 2) for x in mat[best]),
            "island material per token GB (opt / central / pess), " + ref: tuple(round(x / 1e9, 2) for x in mat[ref]),
            "online bytes per token MB up/down: fused2": tuple(round(x / 1e6, 2) for x in online_bytes(model, "fused2")),
            "online bytes per token MB up/down: island": tuple(round(x / 1e6, 2) for x in online_bytes(model, "island")),
            "island GPU ms per token (hashing, est)": round(gpu_ms, 1),
            "island client garbling core-seconds per token (est)": round(client_core_s, 1),
            "tok/s": rows,
            "island: material GB per hour of chat at 20 ms / 1 Gbit (prefetched rate)": round(gb_hour),
            "island: hours of 1 Gbit/s upload per hour of chat": round(gb_hour * 1e9 * 8 / 1e9 / 3600, 1),
            "island: hours of 100 Mbit/s upload per hour of chat": round(gb_hour * 1e9 * 8 / 1e8 / 3600, 1),
            "break-even material per token (island = fused2) MB, 1 Gbit / 20 ms":
                round(saved_ms * 1e-3 * 1e9 / 8 / 1e6, 1),
            "break-even material per SiLU*up value, bytes":
                round(saved_ms * 1e-3 * 1e9 / 8 / (L * SHAPES[model][2])),
        }
    return out


def bitgc_compute() -> dict[str, Any]:
    """Section 2: BitGC compute for the SiLU*up stage (gates per token x ms per gate)."""
    out = {}
    for model in SHAPES:
        L, d, inter, *_ = SHAPES[model]
        gates = L * inter * (2 * 2 * W_GATE_ACC + lut_bool_ands(12, 12) + mult_bool_ands(12) + 24)
        out[model] = {"AND gates per token (SiLU*up)": f"{gates:.2e}",
                      "CPU core-hours per token": tuple(round(gates * ms / 1e3 / 3600, 1) for ms in P_BITGC_MS_PER_GATE_CPU),
                      "FPGA seconds per token (est in slides)": tuple(round(gates * us / 1e6, 1) for us in P_BITGC_US_PER_GATE_FPGA),
                      "material GB per token": round(gates * P_AND_BITGC / 8e9, 2)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--section", choices=("accounting", "per_value", "hybrids", "bitgc", "all"), default="all")
    a = ap.parse_args()
    res: dict[str, Any] = {}
    if a.section in ("per_value", "all"):
        res["per_value_B"] = per_value()
    if a.section in ("accounting", "all"):
        res["accounting_GB_per_token"] = accounting()
    if a.section in ("bitgc", "all"):
        res["bitgc"] = bitgc_compute()
    if a.section in ("hybrids", "all"):
        res["hybrids"] = hybrids()
    s = json.dumps(res, indent=1, default=str)
    if a.json:
        with open(a.json, "w") as f:
            f.write(s)
    print(s)


if __name__ == "__main__":
    main()
