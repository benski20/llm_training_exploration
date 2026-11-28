"""Cost tables of research/reviews/mask-conversion-algebra.md. Standard library + the repo's trips x RTT model.

    cd pgw && python research/mask_conversion/cost_tables.py

Marks: [pub] published spec, [pgw] the repo's measured/modelled inputs (benchmarks/round_trip_model.py),
[est] derived here by the rule in the code. No measurements are made by this script.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import round_trip_model as rtm

from mask_conversion.lwe_beaver import required_q_bits

# Qwen2.5-14B-Instruct: 48 layers, hidden 5120, intermediate 13824, 40 q heads / 8 kv heads of 128 [pub, config]
rtm.C_SHAPES.setdefault("14B", (48, 5120, 13824, 5120 + 2 * 1024, 152064))
MODELS = ("7B", "14B", "32B")
RTTS = (5.0, 20.0, 50.0)

#: H100 SXM dense int8 tensor throughput: 1979 TOPS with sparsity, 989.5 dense [pub, NVIDIA datasheet];
#: 50 % of dense as the sustained rate of a modular-slice GEMM [est].
H100_INT8_MAC_S = 989.5e12 / 2 * 0.5
#: LWE dimension for log q in (64, 109]: 4096 (HomomorphicEncryption.org table, 128-bit, ternary) [pub]
LWE_N = 4096
#: client memory bandwidth for local int8 GEMVs: one thread as in the repo (10 GB/s) [pgw]; a laptop's
#: multi-threaded int8 GEMV ~60 GB/s [est]
CLIENT_GBS = (10.0, 60.0)


def shapes(model: str) -> tuple[int, int, int, int, int]:
    return rtm.C_SHAPES[model]


def beaver_site_cost(model: str, k: int = 56) -> dict[str, float]:
    """A server-side product x * y (I elements, e.g. silu(gate) * up) followed by W_down, per token, all layers."""
    L, d, inter, _q, _v = shapes(model)
    w_inf = 127 * inter  # worst-case row L1 norm of int8 W_down
    qb = required_q_bits(k, w_inf)
    q_word = 8 * math.ceil(qb / 8)
    slices = q_word // 8  # 8-bit slices of the 64..128-bit A-part against int8 weights
    w_down = d * inter
    extra_macs = L * w_down * (LWE_N + 1) * slices  # W A_out: the data-dependent A-part is an n-column GEMM
    plain_ms = L * w_down / 1e6 * rtm.C_DEVICE_MS_PER_MB  # today's masked GEMV of the same weights [pgw]
    digits = math.ceil(k / 8)
    up_bytes = L * inter * (2 * digits + 1) * q_word / 8  # pre-sent b-parts (A from a seed)
    reply_raw = L * d * (LWE_N + 1) * q_word / 8  # the output ciphertexts with their data-dependent A-parts
    return {"q_bits_needed": qb, "q_word": q_word, "gpu_ms": extra_macs / H100_INT8_MAC_S * 1e3,
            "plain_ms": plain_ms, "presend_MB": up_bytes / 1e6, "reply_raw_GB": reply_raw / 1e9}


def table_lookup_lower_bound(model: str, L_dom_bits: int = 12, b_bytes: int = 8) -> dict[str, float]:
    """M_lin floor for a server-side elementwise SiLU on type-A inputs (ignores the norm coupling, which only makes
    it worse): >= L_dom / 2 pre-sent scalars per element (Berlekamp-Massey bound), L_dom with the Fourier extension."""
    L, _d, inter, _q, _v = shapes(model)
    lo = L * inter * (2 ** L_dom_bits) / 2 * b_bytes
    hi = L * inter * (2 ** L_dom_bits) * b_bytes
    return {"presend_GB_lower": lo / 1e9, "presend_GB_fourier": hi / 1e9}


def client_local_weights(model: str) -> tuple[float, float]:
    """(bytes per token, share of layer weights) for the client holding W_down + W_qkv (int8)."""
    L, d, inter, q, _v = shapes(model)
    _ins, _outs, w = rtm.c_layer_elems(model)
    local = d * inter + d * q
    return L * local, local / w


def schedule_rows(model: str, rtt: float, gw: str = "measured") -> list[tuple[str, float, float, float, float]]:
    """(schedule, trips, device ms, MB per token up+down, tok/s) at T = 1."""
    out = []
    for name in ("standard (today, 4L+1)", "fused2 folded head, local qkv0 (2L)"):
        r = rtm.consumer_pass_ms(model, name, rtt, gw=gw)
        up, down = rtm.row_bytes(model, name, "k32")
        out.append((name, r["trips"], r["device"], (up + down) / 1e6, 1e3 / r["pass_ms"]))
    # fused2 folded + server-side Beaver products for silu*up (same trips; GPU and bytes added)
    base = rtm.consumer_pass_ms(model, "fused2 folded head, local qkv0 (2L)", rtt, gw=gw)
    bc = beaver_site_cost(model)
    up, down = rtm.row_bytes(model, "fused2 folded head, local qkv0 (2L)", "k32")
    out.append(("fused2 folded + server Beaver silu*up", base["trips"], base["device"] + bc["gpu_ms"],
                (up + down) / 1e6 + bc["presend_MB"] + bc["reply_raw_GB"] * 1e3,
                1e3 / (base["pass_ms"] + bc["gpu_ms"])))
    # outside the algebra: client holds W_down + W_qkv; provider does o + gate_up (fused pair) per layer + head
    L, d, inter, _q, vocab = shapes(model)
    local_b, _share = client_local_weights(model)
    trips = L + 1
    dev = (L * (d * d + 2 * inter * d) / 1e6 * 1.22 + d * vocab / 1e6) * rtm.C_DEVICE_MS_PER_MB
    client_fixed = (L * (2 * d + d + 2 * inter) * rtm.C_GW["f2"]) + rtm.C_GW_HEAD_MS
    for gbs in CLIENT_GBS:
        local_ms = local_b / (gbs * 1e9) * 1e3
        pass_ms = trips * (rtt + rtm.C_WAN_O_MS) + dev + client_fixed + local_ms + rtm.SDK_SERVE_MS
        mb = (L * (2 * d) * 7 + L * (d + 2 * inter) * 7 + d * 4 + vocab * 4) / 1e6
        out.append((f"client holds W_down+W_qkv ({gbs:.0f} GB/s), L+1", trips, dev, mb, 1e3 / pass_ms))
    return out


def main() -> None:
    print("## Beaver product (silu*up) on the provider, then W_down, per token, K56 masks [est]\n")
    print("| model | q bits needed (worst case) | word | extra H100 ms/token | today's GEMV ms/token |"
          " pre-sent MB/token |"
          " raw reply GB/token |")
    print("|---|---|---|---|---|---|---|")
    for m in MODELS:
        c = beaver_site_cost(m)
        print(f"| {m} | {c['q_bits_needed']} | {c['q_word']} | {c['gpu_ms']:.0f} | {c['plain_ms']:.2f} |"
              f" {c['presend_MB']:.0f} | {c['reply_raw_GB']:.1f} |")
    print("\n## M_lin floor for a server-side SiLU on type-A inputs (12-bit domain, 8-byte b-parts) [est]\n")
    print("| model | pre-sent GB/token, lower bound (L/2) | with the Fourier extension (L) |")
    print("|---|---|---|")
    for m in MODELS:
        t = table_lookup_lower_bound(m)
        print(f"| {m} | {t['presend_GB_lower']:.0f} | {t['presend_GB_fourier']:.0f} |")
    print("\n## Client-held W_down + W_qkv (outside the algebra) [est]\n")
    for m in MODELS:
        b, s = client_local_weights(m)
        print(f"- {m}: {b / 1e9:.2f} GB int8 read per token, {100 * s:.0f} % of the layer weights")
    for gw in ("measured", "target"):
        print(f"\n## Schedules, T = 1, client work '{gw}' [pgw model + est]\n")
        print("| model | schedule | trips/token | H100 ms/token | MB/token (online) | tok/s @5 | @20 | @50 ms |")
        print("|---|---|---|---|---|---|---|---|")
        for m in MODELS:
            rows = {rtt: schedule_rows(m, rtt, gw) for rtt in RTTS}
            for i, (name, trips, dev, mb, _t) in enumerate(rows[RTTS[0]]):
                tps = " | ".join(f"{rows[r][i][4]:.2f}" for r in RTTS)
                print(f"| {m} | {name} | {trips:.0f} | {dev:.1f} | {mb:.1f} | {tps} |")


if __name__ == "__main__":
    main()
