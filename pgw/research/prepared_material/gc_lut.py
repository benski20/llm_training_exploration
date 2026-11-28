"""Garbled lookup table for one activation (12-bit SiLU), and why a plaintext masked table leaks.

Research prototype for ``research/reviews/consumer-prepared-material.md``. Numpy + hashlib only, CPU, not
constant time, not for production. Three pieces:

1. ``masked_table`` / ``recover_shift``: the single-evaluator "one-time truth table" ``T[u] = f(u - r) + s``.
   The server holds every entry, so it sees ``f`` shifted by ``r``; finite differences cancel ``s`` and expose
   ``r``, hence the activation ``x = u - r`` (section 1.3 of the note).
2. ``garble_lut`` / ``eval_lut`` / ``decode_bits``: a classical point-and-permute garbled table with free-XOR
   labels (kappa = 128). The client (garbler) makes the material ahead of time; the server (evaluator) holds
   one label per input bit and opens exactly one row. Output modes: Boolean output labels (authenticated: a
   forged label fails decoding), or a plaintext value masked by a fresh one-time pad ``s``. Material is
   ``2^n x payload`` bytes: the naive cost the note's section 1 starts from.
3. ``ArithLabels``: arithmetic labels ``L = A + x * Delta`` over two Z_2^64 lanes. A GEMM by a public matrix is
   free on labels (``W L = W A + (W x) Delta``) and the label is a MAC: a server that applies another matrix or
   adds labels is caught when the client decodes (section 4).

Not prototyped: the arithmetic -> Boolean bit decomposition between (3) and (2), which the note counts as the
DECOMP gadget, and the logrow / Toss table compression.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

KAPPA_BYTES = 16


class IntegrityError(Exception):
    """A returned label is not a valid label of any value."""


# ---------------------------------------------------------------------------------------------------------------
# The activation: 12-bit two's complement fixed point, 8 fractional bits (x in [-8, 8)).
N_BITS, M_BITS, FRAC = 12, 12, 8


def silu_table(n: int = N_BITS, m: int = M_BITS, frac: int = FRAC) -> np.ndarray:
    """f[u] for u in Z_{2^n} read as signed: round(silu(x) * 2^frac) clipped to m signed bits, as Z_{2^m}."""
    u = np.arange(2 ** n, dtype=np.int64)
    x = np.where(u >= 2 ** (n - 1), u - 2 ** n, u) / 2.0 ** frac
    y = np.rint(x / (1.0 + np.exp(-x)) * 2.0 ** frac).astype(np.int64)
    y = np.clip(y, -(2 ** (m - 1)), 2 ** (m - 1) - 1)
    return np.mod(y, 2 ** m)


# ---------------------------------------------------------------------------------------------------------------
# 1. The plaintext masked table and the attack.
def masked_table(f: np.ndarray, r: int, s: int, m: int = M_BITS) -> np.ndarray:
    """T[u] = f(u - r) + s mod 2^m for every u: what a single evaluator would hold."""
    n = len(f)
    return np.mod(f[np.mod(np.arange(n) - r, n)] + s, 2 ** m)


def recover_shift(table: np.ndarray, f: np.ndarray, m: int = M_BITS) -> list[int]:
    """All shifts r consistent with ``table`` (differences cancel s). One element means r is fully exposed."""
    n = len(f)
    dt = np.mod(np.roll(table, -1) - table, 2 ** m)
    df = np.mod(np.roll(f, -1) - f, 2 ** m)
    # dt[u] = df[u - r]  <=>  roll(df, r) == dt
    return [r for r in range(n) if np.array_equal(np.roll(df, r), dt)]


# ---------------------------------------------------------------------------------------------------------------
# 2. Garbled lookup table.
def _h(tag: bytes, label: bytes) -> bytes:
    return hashlib.blake2b(label, digest_size=KAPPA_BYTES, person=tag[:16].ljust(16, b"\0")).digest()


def _xor(a: bytes, b: bytes) -> bytes:
    return (np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).tobytes()


def _pad(key: bytes, gate: int, nbytes: int) -> bytes:
    return hashlib.shake_128(key + gate.to_bytes(8, "little")).digest(nbytes)


def _lsb(label: bytes) -> int:
    return label[0] & 1


@dataclass
class Wires:
    """Free-XOR labels of a bundle of Boolean wires: zero labels; the label of bit b is zero ^ b * delta."""

    zero: list[bytes]
    delta: bytes

    def label(self, i: int, bit: int) -> bytes:
        return _xor(self.zero[i], self.delta) if bit else self.zero[i]


def new_delta(rng: np.random.Generator) -> bytes:
    d = bytearray(rng.bytes(KAPPA_BYTES))
    d[0] |= 1  # point-and-permute: the colour bit is the label's lsb, and delta flips it
    return bytes(d)


def new_wires(k: int, delta: bytes, rng: np.random.Generator) -> Wires:
    return Wires([rng.bytes(KAPPA_BYTES) for _ in range(k)], delta)


@dataclass
class GarbledLUT:
    gate: int
    n: int
    rows: list[bytes]  # 2^n ciphertexts, indexed by the colour vector the evaluator sees

    @property
    def nbytes(self) -> int:
        return sum(len(r) for r in self.rows)


def _bits(v: int, k: int) -> list[int]:
    return [(v >> i) & 1 for i in range(k)]


def garble_lut(table: np.ndarray, inp: Wires, gate: int, mode: str, out: Wires | None = None,
               out_mask: int = 0, m: int = M_BITS) -> GarbledLUT:
    """Garble x -> table[x] for the n input wires of ``inp`` (the client's offline work).

    mode 'labels': row payload = the m output labels of table[x] (out must be given; 16 m bytes per row).
    mode 'masked': row payload = (table[x] + out_mask) mod 2^m in 8 bytes (a one-time-padded plaintext).
    Row key = XOR over input bits of H(i, label of the bit): a row the evaluator does not hold needs at least one
    hash of a label it does not know.
    """
    n = len(inp.zero)
    tag = f"g{gate}".encode()
    hz = [_h(tag + bytes([i]), inp.zero[i]) for i in range(n)]
    ho = [_h(tag + bytes([i]), inp.label(i, 1)) for i in range(n)]
    lam = [_lsb(z) for z in inp.zero]
    rows = []
    for c in range(2 ** n):
        cb = _bits(c, n)
        v = [cb[i] ^ lam[i] for i in range(n)]  # the true bits behind colour vector c
        key = bytes(KAPPA_BYTES)
        for i in range(n):
            key = _xor(key, ho[i] if v[i] else hz[i])
        x = sum(b << i for i, b in enumerate(v))
        y = int(table[x])
        if mode == "labels":
            assert out is not None
            payload = b"".join(out.label(j, (y >> j) & 1) for j in range(m))
        elif mode == "masked":
            payload = int((y + out_mask) % 2 ** m).to_bytes(8, "little")
        else:
            raise ValueError(mode)
        rows.append(_xor(_pad(key, gate, len(payload)), payload))
    return GarbledLUT(gate, n, rows)


def encode_input(x: int, inp: Wires) -> list[bytes]:
    """Labels of x's bits. In the full design they come from the DECOMP gadget, never from the client online."""
    return [inp.label(i, b) for i, b in enumerate(_bits(x, len(inp.zero)))]


def eval_lut(g: GarbledLUT, labels: list[bytes]) -> bytes:
    """The server's work: open the one row its labels select."""
    tag = f"g{g.gate}".encode()
    c = sum(_lsb(l) << i for i, l in enumerate(labels))
    key = bytes(KAPPA_BYTES)
    for i, l in enumerate(labels):
        key = _xor(key, _h(tag + bytes([i]), l))
    row = g.rows[c]
    return _xor(_pad(key, g.gate, len(row)), row)


def decode_bits(payload: bytes, out: Wires) -> int:
    """Client: map output labels back to the value; any label that is neither of the two valid ones fails."""
    y = 0
    for j in range(len(out.zero)):
        lab = payload[KAPPA_BYTES * j:KAPPA_BYTES * (j + 1)]
        if lab == out.zero[j]:
            continue
        if lab == out.label(j, 1):
            y |= 1 << j
            continue
        raise IntegrityError(f"output label {j} is not valid")
    return y


# ---------------------------------------------------------------------------------------------------------------
# 3. Arithmetic labels: free GEMM by a public matrix, and a MAC.
class ArithLabels:
    """L = A + x * Delta (mod 2^64) on two lanes (128-bit labels); Delta odd per lane so it is invertible."""

    LANES = 2

    def __init__(self, rng: np.random.Generator):
        self.delta = rng.integers(0, 2 ** 63, size=self.LANES, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
        self._rng = rng

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(labels to send to the server, offsets A the client keeps); x int64 vector."""
        a = self._rng.integers(0, 2 ** 64 - 1, size=(len(x), self.LANES), dtype=np.uint64, endpoint=True)
        lab = a + x.astype(np.uint64)[:, None] * self.delta[None, :]  # wraps mod 2^64
        return lab, a

    @staticmethod
    def gemm(w: np.ndarray, lab: np.ndarray) -> np.ndarray:
        """Server: W (int8) times labels, mod 2^64 (exact wraparound in uint64)."""
        return w.astype(np.int64).astype(np.uint64) @ lab

    def decode(self, lab_out: np.ndarray, a_out: np.ndarray) -> np.ndarray:
        """Client: y from W L - W A = y Delta on lane 0, checked on lane 1."""
        diff = lab_out - a_out
        inv0 = pow(int(self.delta[0]), -1, 2 ** 64)
        y = (diff[:, 0] * np.uint64(inv0))  # mod 2^64
        if not np.array_equal(y * self.delta[1], diff[:, 1]):
            raise IntegrityError("arithmetic label MAC check failed")
        return y.astype(np.int64)  # two's complement view

    @staticmethod
    def expected_offsets(w: np.ndarray, a: np.ndarray) -> np.ndarray:
        """W A: the client's (or the mask factory's) correction, the analogue of pgw's W r."""
        return w.astype(np.int64).astype(np.uint64) @ a
