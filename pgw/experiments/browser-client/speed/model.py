#!/usr/bin/env python3
"""Arithmetic behind speed/SPEED.md: tokens/s of a browser client per schedule, link and RTT. No measurement here.

    pass  = trips x (RTT + o) + R x (up_bytes / uplink + down_bytes / downlink) + R x client_row + client_fixed
    tok/s = tau / pass

(the formula of the browser README and ``benchmarks/wan_model.py``, plus the page's own work, which stops being
negligible once it computes linears itself). ``R`` rows per pass, ``tau`` tokens accepted per pass.

Inputs and where they come from (M measured in this directory, R repository, A arithmetic):

* trips and ring elements per row: the layer shapes (A). Standard: 4L trips; ``attention`` local: 2L;
  ``attention_down`` local: L; fused2: 2L + 1, the standard element counts, 7 bytes per element (K56A12C53, the
  ring the fused lane ships with; R) against 4 (K32A12C27);
* ``o`` = 0.3 ms per trip beyond the RTT (a GPU provider; the browser README's figure);
* the page's work per row (single wasm thread, simd128; M at 0.5B in headless Chromium, scaled by multiply-adds
  for 7B: A): exact local products 4 G multiply-adds/s, the int8 LM head 42 ms at 0.5B, mask/check/unmask
  0.2 ms per remote trip at 0.5B (scaled by width at 7B);
* tau: ``benchmarks/results/spec-engine-20261201`` (0.5B) and ``src/pgw/sdk/draft_heads/README.md`` (7B head),
  ``research/results/spec-draft-2026-11-30`` (7B prompt lookup) (R).

Mask making is NOT in the pass (masks are made while the visitor types or in a worker); its cost per slot is
printed separately.
"""

from __future__ import annotations

from dataclasses import dataclass

O_MS = 0.3
LOCAL_MACS_PER_S = 4.0e9  # exact int8 x int16 products in wasm simd128, one thread (M at 0.5B)
MASK_MACS_PER_S = 4.9e9  # W8 r mod 2^32 in wasm, one thread (R: 74 ms per slot at 0.5B, 0.36 G multiply-adds)


@dataclass(frozen=True)
class Shape:
    name: str
    L: int
    h: int
    inter: int
    q: int  # qkv output width
    vocab: int

    def macs(self, kinds: str) -> float:
        per = {"qkv": self.q * self.h, "o": self.h * self.h, "gate_up": 2 * self.inter * self.h,
               "down": self.h * self.inter}
        return self.L * sum(per[k] for k in kinds.split("+") if k)


SHAPES = {"0.5B": Shape("0.5B", 24, 896, 4864, 1152, 151936), "7B": Shape("7B", 28, 3584, 18944, 4608, 152064)}
ALL = "qkv+o+gate_up+down"


@dataclass(frozen=True)
class Sched:
    name: str
    local: str  # kinds computed in the page
    fused: bool = False

    def trips(self, s: Shape) -> int:
        if self.fused:
            return 2 * s.L + 1
        return s.L * (4 - len([k for k in self.local.split("+") if k]))

    def elements(self, s: Shape) -> tuple[int, int]:
        """Ring elements per row and pass (up, down)."""
        up = {"qkv": s.h, "o": s.h, "gate_up": s.h, "down": s.inter}
        dn = {"qkv": s.q, "o": s.h, "gate_up": 2 * s.inter, "down": s.h}
        rem = [k for k in ALL.split("+") if k not in self.local.split("+")]
        return s.L * sum(up[k] for k in rem), s.L * sum(dn[k] for k in rem)

    def bytes(self, s: Shape) -> tuple[float, float]:
        u, d = self.elements(s)
        b = 7 if self.fused else 4
        return u * b, d * b

    def client_row_ms(self, s: Shape) -> float:
        head = 42.0 * (s.vocab * s.h) / (151936 * 896)
        local = 1e3 * s.macs(self.local) / LOCAL_MACS_PER_S
        per_trip = 0.2 * s.h / 896 * (1.75 if self.fused else 1.0)
        return head + local + per_trip * self.trips(s)

    def mask_ms_per_slot(self, s: Shape) -> float:
        rem = "+".join(k for k in ALL.split("+") if k not in self.local.split("+"))
        # 64-bit products for the K56 fused masks: about half the 32-bit rate in wasm (A, not measured)
        return 1e3 * s.macs(rem) / (MASK_MACS_PER_S / (2.0 if self.fused else 1.0))


STANDARD = Sched("standard (today)", "")
ATT = Sched("attention local", "qkv+o")
ATT_DOWN = Sched("attention + down local", "qkv+o+down")
FUSED = Sched("fused2 (K56)", "", fused=True)


def tok_s(s: Shape, sc: Sched, rtt: float, up_mbit: float, down_mbit: float, rows: int = 1, tau: float = 1.0) -> float:
    up, down = sc.bytes(s)
    ms = sc.trips(s) * (rtt + O_MS) + rows * (up * 8 / (up_mbit * 1e3) + down * 8 / (down_mbit * 1e3)) \
        + rows * sc.client_row_ms(s)
    return 1e3 * tau / ms


LINES = [(20, 100), (100, 100), (1000, 1000)]
RTTS = [5, 20, 50]

# (label, schedule, rows, tau)
CASES = {
    "0.5B": [
        ("standard, 1 row", STANDARD, 1, 1.0),
        ("fused2, 1 row", FUSED, 1, 1.0),
        ("fused2, R=3 head+lookup (tau 1.64)", FUSED, 3, 1.64),
        ("attention local, 1 row", ATT, 1, 1.0),
        ("attention + down local, 1 row", ATT_DOWN, 1, 1.0),
        ("attention + down local, R=2 head+lookup (tau 1.43)", ATT_DOWN, 2, 1.43),
        ("attention + down local, R=3 head+lookup (tau 1.64)", ATT_DOWN, 3, 1.64),
        ("attention + down local, R=4 lookup, extraction (tau 2.66)", ATT_DOWN, 4, 2.66),
        ("attention + down local, R=4 head+lookup, extraction (tau 3.12)", ATT_DOWN, 4, 3.12),
    ],
    "7B": [
        ("standard, 1 row", STANDARD, 1, 1.0),
        ("fused2, 1 row", FUSED, 1, 1.0),
        ("fused2, R=3 lookup only, chat (tau 1.20)", FUSED, 3, 1.20),
        ("fused2, R=3 head+lookup, chat (tau 1.64)", FUSED, 3, 1.64),
        ("fused2, R=5, 4 tokens per pass (needs a draft model)", FUSED, 5, 4.0),
        ("attention local, 1 row", ATT, 1, 1.0),
        ("attention + down local, 1 row", ATT_DOWN, 1, 1.0),
        ("attention + down local, R=3 lookup only, chat (tau 1.20)", ATT_DOWN, 3, 1.20),
        ("attention + down local, R=3 head+lookup, chat (tau 1.64)", ATT_DOWN, 3, 1.64),
        ("attention + down local, R=5, 4 tokens per pass (needs a draft model)", ATT_DOWN, 5, 4.0),
    ],
}


def main() -> None:
    for name, s in SHAPES.items():
        print(f"\n### {name}: per row and pass\n")
        print("| schedule | trips | MB up | MB down | page work per row, ms (1 thread) | mask making per slot, ms |")
        print("|---|---|---|---|---|---|")
        for sc in (STANDARD, FUSED, ATT, ATT_DOWN):
            u, d = sc.bytes(s)
            print(f"| {sc.name} | {sc.trips(s)} | {u / 1e6:.2f} | {d / 1e6:.2f} | {sc.client_row_ms(s):.0f} | "
                  f"{sc.mask_ms_per_slot(s):.0f} |")
        print(f"\n### {name}: tokens/s (A)\n")
        print("| schedule | " + " | ".join(f"{u}/{d} RTT {r}" for u, d in LINES for r in RTTS) + " |")
        print("|---|" + "---|" * (len(LINES) * len(RTTS)))
        for label, sc, rows, tau in CASES[name]:
            cells = [f"{tok_s(s, sc, r, u, d, rows, tau):.2f}" for u, d in LINES for r in RTTS]
            print(f"| {label} | " + " | ".join(cells) + " |")
        if name == "7B":
            print("\nThe same with the page's work on 4 wasm threads (page work / 4; needs a threaded core):\n")
            print("| schedule | " + " | ".join(f"{u}/{d} RTT {r}" for u, d in LINES for r in RTTS) + " |")
            print("|---|" + "---|" * (len(LINES) * len(RTTS)))
            for label, sc, rows, tau in CASES[name]:
                cells = []
                for u, d in LINES:
                    for r in RTTS:
                        up, down = sc.bytes(s)
                        ms = sc.trips(s) * (r + O_MS) + rows * (up * 8 / (u * 1e3) + down * 8 / (d * 1e3)) \
                            + rows * sc.client_row_ms(s) / 4
                        cells.append(f"{1e3 * tau / ms:.2f}")
                print(f"| {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
