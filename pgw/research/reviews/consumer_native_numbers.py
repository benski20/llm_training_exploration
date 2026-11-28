#!/usr/bin/env python3
"""Tables of ``research/reviews/consumer-native-architectures.md`` (stdlib only; no I/O beyond printing).

    python research/reviews/consumer_native_numbers.py

Shapes are copied from each checkpoint's public ``config.json`` (fetched 2026-11-28; gated Cohere repos through public
mirrors whose config is the original's, see the review's sources). Trips, bytes and tok/s use the shared consumer
model of ``benchmarks/round_trip_model.py`` (``consumer_pass_ms``: trips x (RTT + 0.05 ms) + H100 device time + client
work + serve; ``row_bytes`` / ``link_ms``: fused K56 ring, 7 bytes per element, masks made off-line). Quality numbers
are published ([pub]); every derived number is [est] (a model, not a measurement).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))

import round_trip_model as rtm  # noqa: E402

RTT = 20.0
#: name -> (layers, hidden, intermediate (per expert for MoE), qkv out features, vocab, params B, block, licence)
#: block: "par" (parallel-native, L + 1 trips), "seq" (2 L + 1), "sand" (sequential with sandwich / post norms: 2 L + 1
#: with an extra product per trip, see the review section 4), "moe" (handled by moe_rows()).
MODELS: dict[str, tuple[int, int, int, int, int, float, str, str]] = {
    # parallel-native
    "Command R7B (cohere2)": (32, 4096, 14336, 6144, 256000, 8.03, "par", "CC-BY-NC-4.0"),
    "Aya Expanse 8B (cohere)": (32, 4096, 14336, 6144, 256000, 8.03, "par", "CC-BY-NC-4.0"),
    "Tiny Aya 3.35B (cohere2)": (36, 2048, 11008, 3072, 262144, 3.35, "par", "CC-BY-NC-4.0"),
    "Aya Expanse 32B (cohere)": (40, 8192, 24576, 10240, 256000, 32.3, "par", "CC-BY-NC-4.0"),
    "Command R 08-2024 (cohere)": (40, 8192, 24576, 10240, 256000, 32.3, "par", "CC-BY-NC-4.0"),
    "Command A 111B (cohere2)": (64, 12288, 36864, 14336, 256000, 111.0, "par", "CC-BY-NC-4.0"),
    "StableLM-2-12B-chat": (40, 5120, 13824, 7680, 100352, 12.1, "par", "Stability non-commercial"),
    "Falcon2-11B": (60, 4096, 16384, 6144, 65024, 11.1, "par", "TII Falcon 2.0 (Apache-based)"),
    "Phi-2 2.7B": (32, 2560, 10240, 7680, 51200, 2.78, "par", "MIT"),
    # sequential, commercial licences
    "Qwen3-4B-Instruct-2507": (36, 2560, 9728, 6144, 151936, 4.02, "seq", "Apache-2.0"),
    "Qwen3-8B": (36, 4096, 12288, 6144, 151936, 8.19, "seq", "Apache-2.0"),
    "Qwen3-14B": (40, 5120, 17408, 7168, 151936, 14.8, "seq", "Apache-2.0"),
    "Qwen3-32B": (64, 5120, 25600, 10240, 151936, 32.8, "seq", "Apache-2.0"),
    "Ministral-3-8B-2512": (34, 4096, 14336, 6144, 131072, 8.9, "seq", "Apache-2.0"),
    "Ministral-3-14B-2512": (40, 5120, 16384, 6144, 131072, 13.9, "seq", "Apache-2.0"),
    "Mistral-Small-3.2-24B": (40, 5120, 32768, 6144, 131072, 23.6, "seq", "Apache-2.0"),
    "Phi-4 14B": (40, 5120, 17920, 7680, 100352, 14.7, "seq", "MIT"),
    "Llama-3.1-8B": (32, 4096, 14336, 6144, 128256, 8.03, "seq", "Llama 3.1 Community"),
    "Qwen2.5-7B": (28, 3584, 18944, 4608, 152064, 7.6, "seq", "Apache-2.0"),
    "Qwen2.5-14B": (48, 5120, 13824, 7168, 152064, 14.8, "seq", "Apache-2.0"),
    "Granite-3.3-8B": (40, 4096, 12800, 6144, 49159, 8.2, "seq", "Apache-2.0"),
    "Gemma-3-12B": (48, 3840, 15360, 8192, 262208, 12.2, "sand", "Gemma Terms"),
    "Gemma-3-27B": (62, 5376, 21504, 8192, 262208, 27.0, "sand", "Gemma Terms"),
    "OLMo-3-32B": (64, 5120, 27648, 7168, 100278, 32.2, "sand", "Apache-2.0"),
}

#: MoE: name -> (layers, hidden, expert intermediate, experts, active, qkv out, attention out (o input), vocab,
#: total params B, active params B, licence)
MOE: dict[str, tuple[int, int, int, int, int, int, int, int, float, float, str]] = {
    "gpt-oss-20b": (24, 2880, 2880, 32, 4, 5120, 4096, 201088, 20.9, 3.6, "Apache-2.0"),
    "Qwen3-30B-A3B-2507": (48, 2048, 768, 128, 8, 5120, 4096, 151936, 30.5, 3.3, "Apache-2.0"),
    "Mixtral-8x7B": (32, 4096, 14336, 8, 2, 6144, 4096, 32000, 46.7, 12.9, "Apache-2.0"),
}

LINKS = {"fibre 1000/1000": rtm.LINKS["fibre 1000/1000"], "cable 300/30": rtm.LINKS["cable 300/30"]}


def trips(L: int, block: str) -> int:
    return L + 1 if block == "par" else 2 * L + 1


def sched_for(L: int, block: str) -> str:
    """The round-trip model's mixed schedule: all parallel (L + 1) or all sequential (2 L + 1), head folded, layer 0's
    input trip kept (``pgw.engine.fused_mixed.trips_per_pass``)."""
    return rtm.add_layer_map("100%" if block == "par" else "0%")


def dense_rows() -> list[dict[str, object]]:
    out = []
    for name, (L, d, inter, q, vocab, params, block, lic) in MODELS.items():
        rtm.C_SHAPES[name] = (L, d, inter, q, vocab)
        s = sched_for(L, block)
        tp = 2 if params > 20 else 1
        p = rtm.consumer_pass_ms(name, s, RTT, 1, tp=tp)
        up, down = rtm.row_bytes(name, s, "k32")
        if block == "sand":  # the sandwich-norm trip: a second product of the residual per trip (2 L x (q | 2I) more)
            extra = L * (2 * inter + q) * 7.0
            down += extra
        row = {"name": name, "L": L, "d": d, "params": params, "block": block, "licence": lic, "trips": trips(L, block),
               "ideal": 1e3 / (trips(L, block) * RTT), "model": 1e3 / p["pass_ms"], "up_mb": up / 1e6,
               "down_mb": down / 1e6, "per_trip_kb": (up + down) / trips(L, block) / 1e3}
        for lk, link in LINKS.items():
            dn_bps, up_bps = link[0] * 1e6 * rtm.LINK_EFF / 8, link[1] * 1e6 * rtm.LINK_EFF / 8
            lms = ((up + rtm.ACK_UP * down) / up_bps + down / dn_bps) * 1e3
            row[lk] = 1e3 / (p["pass_ms"] + lms)
        out.append(row)
    return out


def moe_rows() -> list[dict[str, object]]:
    """Per decode row and pass, fused2 schedule with the router folded into trip A's second stage: hidden routing
    (every expert computed and moved, the combine weights applied by the client before the down trip) vs routed
    (only the k chosen experts: the provider learns the choice)."""
    out = []
    for name, (L, d, mi, E, k, q, oin, vocab, ptot, pact, lic) in MOE.items():
        for mode, n in (("hidden (all experts)", E), ("routed (leaks choice)", k)):
            up = L * (oin + d + n * mi + d) * 7.0  # [a | R] trip A, [u_1..u_n | R] trip B
            # H + [gate_up of the n experts | router logits], then H + next qkv (the head on the last trip)
            down = (L * (d + 2 * n * mi + E + d + q) - q + vocab) * 7.0
            t = 2 * L + 1
            dev = (ptot if mode.startswith("hidden") else pact) * 1e3 * rtm.C_DEVICE_MS_PER_MB  # int8 bytes ~ params
            client = (up + down) / 7.0 * rtm.C_GW["f2"]
            pass_ms = t * (RTT + rtm.C_WAN_O_MS) + dev + client + rtm.SDK_SERVE_MS
            row = {"name": name, "mode": mode, "L": L, "trips": t, "up_mb": up / 1e6, "down_mb": down / 1e6,
                   "device_ms": dev, "model": 1e3 / pass_ms, "params": ptot, "active": pact, "licence": lic,
                   "experts": f"{k}/{E}"}
            for lk, link in LINKS.items():
                dn_bps, up_bps = link[0] * 1e6 * rtm.LINK_EFF / 8, link[1] * 1e6 * rtm.LINK_EFF / 8
                row[lk] = 1e3 / (pass_ms + ((up + rtm.ACK_UP * down) / up_bps + down / dn_bps) * 1e3)
            out.append(row)
    return out


def main() -> None:
    rows = dense_rows()
    print(f"\nTrips and tok/s per model, one stream, RTT {RTT:g} ms, no speculation (tokens per pass 1) [est]")
    print("| model | block | layers | hidden | params B | trips | tok/s = 1/(trips x RTT) | tok/s, model (RTT + "
          "device + client) | MB up / down per token | kB per trip | tok/s fibre 1000/1000 | tok/s cable 300/30 | "
          "licence |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|")
    for r in rows:
        print(f"| {r['name']} | {r['block']} | {r['L']} | {r['d']} | {r['params']:.1f} | {r['trips']} | "
              f"{r['ideal']:.2f} | {r['model']:.2f} | {r['up_mb']:.1f} / {r['down_mb']:.1f} | {r['per_trip_kb']:.0f} | "
              f"{r['fibre 1000/1000']:.2f} | {r['cable 300/30']:.2f} | {r['licence']} |")
    print("\nMoE under hidden routing vs routed experts (fused2 2L + 1, router folded into trip A) [est]")
    print("| model | experts k/E | mode | trips | MB up / down per token | H100 device ms per token | tok/s RTT only + "
          "device | tok/s fibre 1000/1000 | tok/s cable 300/30 |")
    print("|---|---|---|---:|---|---:|---:|---:|---:|")
    for r in moe_rows():
        print(f"| {r['name']} | {r['experts']} | {r['mode']} | {r['trips']} | {r['up_mb']:.1f} / {r['down_mb']:.1f} | "
              f"{r['device_ms']:.1f} | {r['model']:.2f} | {r['fibre 1000/1000']:.2f} | {r['cable 300/30']:.2f} |")


if __name__ == "__main__":
    main()
