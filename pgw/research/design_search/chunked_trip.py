"""Chunked (streamed) fused2 pair trip, exact, with deferred checks: a toy prototype of C29's cut-through.

One fused2 pair trip over ``Z_(2^56)``, as in ``pgw.engine.fused2``:
* the provider gets ``x_hat = x + r_x`` and ``R_hat = R + v - W1 r_x``;
* it returns ``H_hat = R_hat + W1 x_hat = H + v`` and ``Z_hat = W2 H_hat = Z + W2 v``.

Streaming changes only *when* pieces move:
* the provider accumulates ``W1 x_hat`` over column blocks as input chunks arrive;
* it returns ``H_hat`` first, then ``Z_hat`` in row chunks;
* the client unmasks each chunk with the matching rows of the factory correction ``W2 v``, applies the
  elementwise non-linear stage (SiLU * up on dequantised values) and masks the result with a fresh mask chunk.
  That chunk is the next trip's input, sent before the rest of ``Z`` has arrived.

The range and Freivalds checks (``u . Z == (u W2) . H mod p``, ``p = 2^61 - 1``) run once the last chunk is in,
before anything derived from ``Z`` leaves the client unmasked. Python integers make every step exact. The client
holds no weights: ``W2 v`` and ``u W2`` come from the mask factory, as in fused2.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

K = 56
MOD = 1 << K
P61 = (1 << 61) - 1


def _center(v: int) -> int:
    v %= MOD
    return v - MOD if v >= MOD // 2 else v


@dataclass
class Toy:
    d: int
    n: int
    m: int
    seed: int = 0

    def __post_init__(self) -> None:
        g = random.Random(self.seed)  # noqa: S311 (toy test data, not masks of a real run)
        self.W1 = [[g.randint(-127, 127) for _ in range(self.n)] for _ in range(self.d)]
        self.W2 = [[g.randint(-127, 127) for _ in range(self.d)] for _ in range(self.m)]
        self.g = g


def matvec(W: list[list[int]], x: list[int]) -> list[int]:
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in W]


def provider_streamed(t: Toy, x_chunks: list[list[int]], r_hat: list[int], z_chunks: int,
                      tamper: tuple[int, int] | None = None) -> tuple[list[int], list[list[int]]]:
    """Column-block accumulation of ``W1 x_hat`` as chunks arrive, then ``H_hat``, then ``Z_hat`` in row chunks."""
    acc = [0] * t.d
    col = 0
    for ch in x_chunks:  # arrives chunk by chunk
        for i in range(t.d):
            acc[i] += sum(t.W1[i][col + k] * ch[k] for k in range(len(ch)))
        col += len(ch)
    h_hat = [(r + a) % MOD for r, a in zip(r_hat, acc, strict=True)]
    z = [s % MOD for s in matvec(t.W2, h_hat)]
    if tamper is not None:
        z[tamper[0]] = (z[tamper[0]] + tamper[1]) % MOD
    step = math.ceil(t.m / z_chunks)
    return h_hat, [z[i:i + step] for i in range(0, t.m, step)]


def silu(v: float) -> float:
    return v / (1.0 + math.exp(-v))


def run(t: Toy, x: list[int], R: list[int], in_chunks: int = 4, z_chunks: int = 8, scale: float = 2.0 ** -40,
        tamper: tuple[int, int] | None = None) -> dict[str, object]:
    """One streamed pair trip plus the cut-through next-trip upload. Returns the outputs, the plain reference and
    whether the deferred check passed."""
    g = t.g
    r_x = [g.randrange(MOD) for _ in range(t.n)]
    v = [g.randrange(MOD) for _ in range(t.d)]
    w1r = matvec(t.W1, r_x)               # factory corrections (the client receives them, holds no weights)
    w2v = matvec(t.W2, v)
    u = [g.randrange(P61) for _ in range(t.m)]
    uW2 = [sum(u[i] * t.W2[i][j] for i in range(t.m)) % P61 for j in range(t.d)]
    x_hat = [(a + b) % MOD for a, b in zip(x, r_x, strict=True)]
    r_hat = [(a + b - c) % MOD for a, b, c in zip(R, v, w1r, strict=True)]
    step = math.ceil(t.n / in_chunks)
    h_hat, zc = provider_streamed(t, [x_hat[i:i + step] for i in range(0, t.n, step)], r_hat, z_chunks, tamper)
    H = [_center(a - b) for a, b in zip(h_hat, v, strict=True)]
    Z: list[int] = []
    upload: list[int] = []
    half = t.m // 2  # rows [gate | up]: chunk i of gate pairs with chunk i of up (row order chosen so)
    row = 0
    for ch in zc:  # streamed: unmask, non-linear stage, mask, send -- before the next chunk arrives
        for k, val in enumerate(ch):
            Z.append(_center(val - w2v[row + k]))
        row += len(ch)
    # elementwise SiLU * up per available pair (here after unmasking; in the stream each pair is ready as soon as
    # both of its rows are in, which the row order [g0 u0 g1 u1 ...] makes immediate)
    m_vals = [silu(Z[i] * scale) * (Z[half + i] * scale) for i in range(half)]
    r_next = [g.randrange(MOD) for _ in range(half)]
    for mv, rn in zip(m_vals, r_next, strict=True):
        upload.append((round(mv * 4096) + rn) % MOD)
    # deferred checks, before anything is released
    ok_range = all(abs(z) < (1 << 53) for z in Z) and all(abs(h) < (1 << 53) for h in H)
    ok_frei = sum(a * (b % P61) for a, b in zip(u, Z, strict=True)) % P61 == \
        sum(a * (b % P61) for a, b in zip(uW2, H, strict=True)) % P61
    # plain reference
    H_ref = [a + b for a, b in zip(R, matvec(t.W1, x), strict=True)]
    Z_ref = matvec(t.W2, H_ref)
    return {"H": H, "Z": Z, "H_ref": H_ref, "Z_ref": Z_ref, "checks_pass": ok_range and ok_frei,
            "upload": upload, "x_hat": x_hat, "r_hat": r_hat}


def demo(seed: int = 0) -> dict[str, object]:
    t = Toy(d=32, n=48, m=64, seed=seed)
    g = random.Random(seed + 1)  # noqa: S311 (toy test data, not masks of a real run)
    x = [g.randint(-2047, 2047) for _ in range(t.n)]
    R = [g.randint(-(1 << 30), 1 << 30) for _ in range(t.d)]
    return run(t, x, R)
