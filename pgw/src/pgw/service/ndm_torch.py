"""PyTorch kernels and provider for the no-download masks experiment (``ndm``), for a GPU. UNREVIEWED DESIGN.

Design: ``docs/research/no-download-masks.md``; interface and measurements: ``experiments/browser-client/NDM.md``
(section 6). Used only when ``PGW_BROWSER_NDM_DEVICE`` names a torch device (:mod:`pgw.service.browser_ndm`); the
default provider (:class:`pgw.service.ndm_provider.NdmProvider`, the Rust kernels on the CPU) does not import this.

What is here is the provider's arithmetic of ``rust/pgw-ndm/src/provider.rs`` again, bit for bit, in tensor
operations that exist for CUDA: the key-switch operand (``operand_ntt``), the GEMM on the bodies (``gemm``) and
the key switch (``reply``). It sees what the Rust provider sees (public weights, public hash-derived ring
elements, ciphertext bodies, reply keys) and nothing else. The reply key's unpacking, the public ring elements,
the online lookup product and the hints stay with the Rust library.

Exactness (no floating-point rounding can reach a result):

* **Matrix products** (``int8`` weights times 56-bit values, modulo ``2^56``). CUDA has no integer matmul, so
  the 56-bit operand is written in signed digits of ``limb_bits`` bits, ``v = sum_l d_l 2^(L l) mod 2^56`` with
  ``|d_l| <= 2^(L-1)``, and each digit plane is one float matmul over a stretch of columns. For one output
  entry of one stretch the terms are ``w_k d_k`` with integer ``w_k`` (``|w_k| <= 128``) and integer ``d_k``:
  every term and every partial sum of any subset of the terms is an integer of absolute value at most
  ``sum_k |w_k| |d_k| <= 2^(L-1) * max_row sum_k |w_k|``. The stretches are chosen from the weights themselves
  (:meth:`Kernels.plan`) so that this is at most ``2^24`` (float32) or ``2^53`` (float64). Every integer of
  that size is a float of that type, and IEEE addition, multiplication and fused multiply-add return the exact
  result whenever it is representable, in any order of summation. So a GEMM that only adds products of the
  given entries (the classical algorithm, with or without FMA, in any blocking: what cuBLAS, MKL and OpenBLAS
  do) returns the exact integers. TF32 (inputs rounded to 10 bits in tensor cores) is refused. The digit planes
  are then recombined in int64 with masks, so no int64 operation overflows either (bounds at each line).
  With the default 8-bit digits and float32 a stretch is at least 1,024 columns for any int8 matrix.
* **Everything else** is int64 tensor arithmetic with stated bounds below ``2^63``: the modulus switch
  (``round(q1 x / 2^56)`` by 28-bit halves), residues, number-theoretic transforms with Shoup multiplication
  (no division in the butterflies), the key-switch sums, ModDown, CRT and the final rounding.

``Kernels(check=True)`` (the bench's ``--selfcheck``) asserts the bounds on the data as it goes: the stretch
bound, that every float matmul result is an integer inside the exact range, the ranges inside the transforms,
and a sample of rows of every matrix product against int64 arithmetic on the CPU.

Where the key-switch operand lives (:class:`TorchNdmProvider`, ``strategy``): recomputed for every request
(``recompute``), on local disk (``disk``: built once, memory-mapped, content-hashed), or pinned in device memory
up to a budget with the rest from disk or recomputed (``mix``). An operand is a deterministic function of public
data; a wrong one (a damaged file) gives a reply the client refuses, like any wrong reply.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pgw.core.errors import ConfigError
from pgw.service.ndm_provider import NR, NU, SLOTS, NdmLib, NdmProvider, PackMatrices

__all__ = ["STRATEGIES", "Kernels", "OperandStore", "TorchNdmProvider"]

STRATEGIES = ("recompute", "disk", "mix")
STORE_FORMAT = "pgw-ndm-operand/0"

Q1 = (16760833, 16580609)
PS = (1073692673, 1073643521)
QP = (*Q1, *PS)
Q1M = Q1[0] * Q1[1]
PM = PS[0] * PS[1]
M56 = (1 << 56) - 1
_M28 = (1 << 28) - 1

Tensor = torch.Tensor
Right = Callable[[int, int], Tensor]


def _primitive_root(p: int) -> int:
    n, fac, f = p - 1, [], 2
    while f * f <= n:
        if n % f == 0:
            fac.append(f)
            while n % f == 0:
                n //= f
        f += 1
    if n > 1:
        fac.append(n)
    return next(g for g in range(2, p) if all(pow(g, (p - 1) // q, p) != 1 for q in fac))


def _twiddles(p: int, n: int) -> tuple[list[int], list[int]]:
    """``psi^brv(k)`` and its inverses, plain residues (the tables of ``arith.rs``, without the Montgomery form)."""
    lg = n.bit_length() - 1
    psi = pow(_primitive_root(p), (p - 1) // (2 * n), p)
    assert pow(psi, n, p) == p - 1
    pw = [1] * n
    for i in range(1, n):
        pw[i] = pw[i - 1] * psi % p
    z = [pw[int(format(k, f"0{lg}b")[::-1], 2)] for k in range(n)]
    return z, [pow(v, -1, p) for v in z]


class Kernels:
    """The provider's three kernels for one layout (``d`` slots per group) on one torch device.

    Args:
        d: Slots per group.
        device: A torch device (``"cuda"``, ``"cuda:0"``, ``"cpu"``).
        limb_bits: Bits of one digit of the 56-bit operand in the float matmul.
        float64: Use float64 matmuls (exact to ``2^53``; slow on most GPUs) instead of float32 (``2^24``).
        check: Assert every bound on the data (slower; the bench's ``--selfcheck``).
        allow_tf32: Do not refuse TF32 matmuls. Not covered by the exactness argument: for measuring only.
    """

    def __init__(self, d: int = SLOTS, device: str | torch.device = "cpu", *, limb_bits: int = 8,
                 float64: bool = False, check: bool = False, allow_tf32: bool = False):
        if d not in (16, 32, 64, 128, 256):
            raise ConfigError("ndm: slots per group must be 16, 32, 64, 128 or 256")
        self.d, self.rank, self.pack = d, NU // d, NR // d
        self.device = torch.device(device)
        self.check, self.allow_tf32 = check, allow_tf32
        self.ftype = torch.float64 if float64 else torch.float32
        exact = 53 if float64 else 24
        if not 2 <= limb_bits <= exact - 13:
            raise ConfigError(f"ndm: limb_bits must be 2..{exact - 13} for this float type")
        self.limb_bits = limb_bits
        self.limbs = -(-56 // limb_bits)
        #: the largest ``sum_k |w_k|`` of one row over one stretch of columns (see the module docstring)
        self.l1_limit = (1 << exact) >> (limb_bits - 1)
        self.exact = 1 << exact
        assert self.l1_limit >= self.rank * 128  # one block of `rank` columns always fits
        dev = self.device

        def t(x: Any) -> Tensor:
            return torch.tensor(x, dtype=torch.int64, device=dev)

        fw, iw = zip(*(_twiddles(p, NR) for p in QP), strict=True)
        self.p = t(QP)
        self.fw, self.iw = t(fw), t(iw)
        # Shoup companions floor(w 2^32 / p) < 2^32
        self.fws = t([[(w << 32) // p for w in row] for row, p in zip(fw, QP, strict=True)])
        self.iws = t([[(w << 32) // p for w in row] for row, p in zip(iw, QP, strict=True)])
        ninv = [pow(NR, -1, p) for p in QP]
        self.ninv, self.ninvs = t(ninv), t([(w << 32) // p for w, p in zip(ninv, QP, strict=True)])
        self.r_inv = t([pow(1 << 32, -1, p) for p in QP])  # out of Montgomery form
        self.pmod = t([PM % p for p in QP])
        self.inv_q0_q1 = pow(Q1[0], -1, Q1[1])
        self.inv_p0_p1 = pow(PS[0], -1, PS[1])
        self.pinv_q = [pow(PM % q, -1, q) for q in Q1]
        # hs[l * d + u] = g[rank u - l], or -g[4096 - l] when rank u < l (u = 0, l > 0)
        lu = [(ll, u) for ll in range(self.rank) for u in range(d)]
        self.h_idx = t([(self.rank * u - ll) % NU for ll, u in lu])
        self.h_neg = torch.tensor([self.rank * u < ll for ll, u in lu], dtype=torch.bool, device=dev)
        self.shift_mask = t([(1 << max(0, 56 - limb_bits * i)) - 1 for i in range(self.limbs)]).view(1, -1, 1)
        self.shift_mul = t([1 << (limb_bits * i) for i in range(self.limbs)]).view(1, -1, 1)

    # ---- helpers -----------------------------------------------------------------------------------------------
    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _guard(self) -> None:
        if self.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32 and not self.allow_tf32:
            raise ConfigError("ndm: torch.backends.cuda.matmul.allow_tf32 is on; the exact integer matmul needs "
                              "IEEE float32 products")

    @staticmethod
    def _rms(x: Tensor) -> Tensor:
        """``floor((x q1 + 2^55) / 2^56) mod q1`` for ``0 <= x < 2^56`` (``round_mul_shift`` then ``% q1``).

        With ``x = xh 2^28 + xl`` and ``q1 = qh 2^28 + ql`` (``qh < 2^20``): ``x q1 = xh qh 2^56 + mid 2^28 +
        xl ql``, ``mid = xh ql + xl qh < 2^57``. ``low = xl ql + (mid mod 2^28) 2^28 + 2^55 < 2^58``.
        """
        qh, ql = Q1M >> 28, Q1M & _M28
        xh, xl = x >> 28, x & _M28
        mid = xh * ql
        mid.addcmul_(xl, torch.tensor(qh, dtype=torch.int64, device=x.device))
        low = xl.mul_(ql)
        low.add_((mid & _M28) << 28).add_(1 << 55)
        res = xh.mul_(qh).add_(mid >> 28).add_(low >> 56)
        return res.masked_fill_(res >= Q1M, 0)

    def digits(self, v: Tensor) -> Tensor:
        """``(c, K)`` int64 in ``[0, 2^56)`` -> float ``(c, limbs * K)``: the signed digits, plane after plane."""
        bits, half = self.limb_bits, 1 << (self.limb_bits - 1)
        mask = (1 << bits) - 1
        out = torch.empty((v.shape[0], self.limbs, v.shape[1]), dtype=self.ftype, device=v.device)
        v = v.clone()
        for i in range(self.limbs):
            dgt = ((v + half) & mask) - half  # in [-half, half); v - dgt is a non-negative multiple of 2^bits
            out[:, i] = dgt
            v.sub_(dgt).bitwise_right_shift_(bits)
        return out.view(v.shape[0], -1)

    def plan(self, w: Tensor, n_pad: int) -> list[tuple[int, int]]:
        """The stretches of columns ``[c0, c1)`` (multiples of the rank) of the float matmul for the ``m x n``
        int8 matrix ``w``: the longest ones over which every row's ``sum |w|`` stays within ``l1_limit``."""
        m, n = w.shape
        blocks = n_pad // self.rank
        a = torch.zeros((m, n_pad), dtype=torch.int16, device=w.device)
        a[:, :n] = w
        cs = a.abs_().view(m, blocks, self.rank).sum(-1, dtype=torch.int64).cumsum_(1)
        cs = torch.cat([torch.zeros((m, 1), dtype=torch.int64, device=w.device), cs], dim=1)
        out, s = [], 0
        while s < blocks:
            worst = (cs[:, s + 1:] - cs[:, s:s + 1]).amax(0)  # non-decreasing along the blocks
            e = s + int((worst <= self.l1_limit).sum())
            assert e > s
            out.append((s * self.rank, e * self.rank))
            s = e
        return out

    def matmul56(self, w: Tensor, plan: Sequence[tuple[int, int]], right: Right, k: int) -> Tensor:
        """``w R mod 2^56``: ``w`` is ``rows x n`` int8, ``right(c0, c1)`` the digits (:meth:`digits`) of rows
        ``c0 .. c1`` of the ``n x k`` right factor. ``plan`` from :meth:`plan` for a matrix that contains ``w``."""
        self._guard()
        rows, n = w.shape
        g = torch.zeros((rows, k), dtype=torch.int64, device=w.device)
        for c0, c1 in plan:
            c1 = min(c1, n)
            if c0 >= c1:
                break
            wc = w[:, c0:c1]
            dg = right(c0, c1)
            out = torch.matmul(wc.to(self.ftype), dg)
            if self.check:
                l1 = int(wc.to(torch.int16).abs_().sum(1, dtype=torch.int64).max())
                assert l1 <= self.l1_limit, f"stretch [{c0}, {c1}): row sum {l1} over {self.l1_limit}"
                assert float(dg.abs().max()) <= (1 << (self.limb_bits - 1)), "a digit out of range"
                assert float(out.abs().max()) <= self.exact, "a float matmul result outside the exact range"
                assert bool((out == out.round()).all()), "a float matmul result that is not an integer"
                ref = wc[:2].cpu().to(torch.int64) @ dg.cpu().to(torch.int64)  # exact: int64 on the CPU
                assert torch.equal(out[:2].cpu().to(torch.int64), ref), "float matmul differs from int64"
            # |entry| <= 2^53 as int64; masked to 56 - L i bits and shifted by L i it is below 2^56, and the
            # sum of the planes below limbs * 2^56 < 2^60; g stays below 2^56 after its mask
            part = out.to(torch.int64).view(rows, self.limbs, k)
            part.bitwise_and_(self.shift_mask).mul_(self.shift_mul)
            g.add_(part.sum(1)).bitwise_and_(M56)
        return g

    def ring_right(self, a_ring: Tensor) -> Right:
        """The right factor of the operand: row ``rank C + k`` is ring element ``C`` rotated by ``k`` in the
        negacyclic ring (``g[p] += w a[p + k]``, with the sign flipped past the end). ``a_ring`` is ``(n_pad /
        rank, 4096)`` int64 below ``2^56``."""
        rank = self.rank

        def right(c0: int, c1: int) -> Tensor:
            a = a_ring[c0 // rank:-(-c1 // rank)]
            ext = torch.cat([a, (-a) & M56], dim=1)
            rows = ext.unfold(1, NU, 1)[:, :rank].reshape(-1, NU)
            return self.digits(rows[:c1 - c0])

        return right

    def body_right(self, b: Tensor) -> Right:
        """The right factor of the GEMM on the bodies: ``b`` is ``n_pad x slots`` int64 below ``2^56``."""
        return lambda c0, c1: self.digits(b[c0:c1])

    # ---- the wire ---------------------------------------------------------------------------------------------------
    def unpack_bodies(self, wire: bytes, n_pad: int, slots: int) -> Tensor:
        """Upload bodies (``n_pad * slots`` values of 7 bytes, little-endian; ``ndm_unpack_bodies``) as int64
        ``(n_pad, slots)`` on the device."""
        raw = torch.frombuffer(bytearray(wire), dtype=torch.uint8).to(self.device).view(-1, 7)
        wide = torch.zeros((raw.shape[0], 8), dtype=torch.uint8, device=self.device)
        wide[:, :7] = raw
        return wide.view(-1).view(torch.int64).view(n_pad, slots)

    @staticmethod
    def pack_reply(vals: Tensor) -> bytes:
        """Reply values below ``2^36`` (an even number of them) to the wire: value ``i`` at bit ``36 i``
        (``ndm_pack_reply``). Two values are nine bytes."""
        v = vals.reshape(-1, 2)
        a, b = v[:, 0], v[:, 1]
        out = torch.empty((v.shape[0], 9), dtype=torch.uint8, device=vals.device)
        for i in range(4):
            out[:, i] = (a >> (8 * i)) & 0xFF
            out[:, 5 + i] = (b >> (4 + 8 * i)) & 0xFF
        out[:, 4] = ((a >> 32) & 0xF) | ((b & 0xF) << 4)
        return out.cpu().numpy().tobytes()

    # ---- transforms ---------------------------------------------------------------------------------------------
    @staticmethod
    def _shoup(y: Tensor, w: Tensor, ws: Tensor, negp: Tensor) -> Tensor:
        """``y w - floor(y ws / 2^32) p`` with ``ws = floor(w 2^32 / p)``: congruent to ``y w`` and in
        ``[0, p (1 + y / 2^32))`` for ``y >= 0``, in ``(p y / 2^32, p)`` for ``y < 0``. Needs ``|y| < 2^31``
        (then ``|y ws| < 2^63`` and ``|y w| < 2^61``)."""
        q = (y * ws).bitwise_right_shift_(32)
        return (y * w).addcmul_(q, negp)

    def _range(self, x: Tensor, lo: int, hi: int, what: str) -> None:
        if self.check:
            assert int(x.min()) >= lo and int(x.max()) < hi, f"{what}: outside [{lo}, {hi})"

    def ntt_fwd(self, a: Tensor) -> Tensor:
        """Forward negacyclic NTT of length 8192 along the last axis, in place: ``a`` is ``(B, 4, R, 8192)`` int64
        in ``[0, p)`` (axis 1: the primes of ``QP``). Same evaluation order as ``Prime::fwd``; result in ``[0, p)``.

        The two 24-bit primes run without any reduction between stages: values are signed, and a stage adds at
        most ``p (1 + |y| / 2^32) < 1.08 p`` to the bound, so after 13 stages ``|a| < 16 p < 2^28``.
        The two 30-bit primes keep every value in ``[0, 2^31)``: ``t < 1.5 p``, ``x + t`` and ``x - t + 2 p`` are
        in ``[0, 2^31 + 2 p) < 2^32``, and subtracting ``2 p`` from those at or above ``2^31`` (their bit 31)
        lands in ``[2^31 - 2 p, 2^31)``.
        """
        n = a.shape[-1]
        lo, hi = a[:, :2], a[:, 2:]
        negp = (-self.p).view(4, 1, 1, 1)
        twop = (2 * self.p[2:]).view(2, 1, 1, 1)
        s = 0
        while (1 << s) < n:
            nb, ln = 1 << s, n >> (s + 1)
            w, ws = self.fw[:, nb:2 * nb].reshape(4, 1, nb, 1), self.fws[:, nb:2 * nb].reshape(4, 1, nb, 1)
            v = lo.unflatten(-1, (nb, 2, ln))
            x, y = v[..., 0, :], v[..., 1, :]
            self._range(y, -(1 << 28), 1 << 28, "lazy NTT")
            t = self._shoup(y, w[:2], ws[:2], negp[:2])
            y.copy_(x).sub_(t)
            x.add_(t)
            v = hi.unflatten(-1, (nb, 2, ln))
            x, y = v[..., 0, :], v[..., 1, :]
            self._range(y, 0, 1 << 31, "NTT")
            t = self._shoup(y, w[2:], ws[2:], negp[2:])
            y.copy_(x).sub_(t).add_(twop)
            y.addcmul_(y >> 31, -twop)
            x.add_(t)
            x.addcmul_(x >> 31, -twop)
            s += 1
        return a.remainder_(self.p.view(4, 1, 1))

    def ntt_inv(self, a: Tensor) -> Tensor:
        """Inverse NTT (with the ``1 / 8192``) along the last axis, in place: ``a`` is ``(B, 4, 8192)`` int64 in
        ``[0, p)``; the result is in ``[0, p)``. Same order as ``Prime::inv``.

        Every value stays in ``[0, 2 p)``: ``u + v`` and ``u - v + 2 p`` are in ``[0, 4 p)``, and ``x + (2^31 -
        2 p) < 2^32`` has bit 31 set exactly when ``x >= 2 p``; the product is in ``[0, 1.5 p)``.
        """
        n = a.shape[-1]
        negp = (-self.p).view(4, 1, 1)
        twop = (2 * self.p).view(4, 1, 1)
        c = (1 << 31) - twop
        ln = 1
        while ln < n:
            nb = n // (2 * ln)
            w, ws = self.iw[:, nb:2 * nb].reshape(4, nb, 1), self.iws[:, nb:2 * nb].reshape(4, nb, 1)
            v = a.unflatten(-1, (nb, 2, ln))
            x, y = v[..., 0, :], v[..., 1, :]
            self._range(v, 0, 1 << 31, "inverse NTT")
            dd = (x - y).add_(twop)
            dd.addcmul_((dd + c).bitwise_right_shift_(31), -twop)
            x.add_(y)
            x.addcmul_((x + c).bitwise_right_shift_(31), -twop)
            y.copy_(self._shoup(dd, w, ws, negp))
            ln *= 2
        a.copy_(self._shoup(a, self.ninv.view(4, 1), self.ninvs.view(4, 1), self.p.neg().view(4, 1)))
        return a.remainder_(self.p.view(4, 1))

    # ---- the three kernels ---------------------------------------------------------------------------------------
    def operand(self, g: Tensor) -> Tensor:
        """``operand_ntt`` after its correlation: ``g`` is ``(rows, 4096)`` int64 mod ``2^56`` (``w A`` over the
        module, :meth:`matmul56` with :meth:`ring_right`; zero rows for padding), ``rows`` a multiple of the
        pack. Returns ``(rows / pack, 4, rank, 8192)`` int32, the layout of ``ndm_operand``."""
        rows = g.shape[0]
        h = g.index_select(1, self.h_idx)
        h = torch.where(self.h_neg, (-h) & M56, h)
        hs = self._rms(h)
        hs.sub_((hs >= (Q1M + 1) // 2) * Q1M)  # centred lift: |hs| < 2^47
        res = torch.remainder(hs.unsqueeze(1), self.p.view(1, 4, 1))
        del h, hs
        a = res.view(rows // self.pack, self.pack, 4, self.rank, self.d).permute(0, 2, 3, 4, 1) \
               .reshape(rows // self.pack, 4, self.rank, NR)
        del res
        return self.ntt_fwd(a).to(torch.int32)

    def key(self, beta_mont: np.ndarray) -> dict[str, Tensor]:
        """A reply key from ``ndm_unpack_key`` (``4 * rank * 8192`` residues in Montgomery form) to the plain
        residues the key switch multiplies with: the 24-bit primes whole, the 30-bit primes in two 15-bit halves."""
        b = torch.from_numpy(beta_mont.astype(np.int64)).to(self.device).view(4, self.rank, NR)
        b = (b * self.r_inv.view(4, 1, 1)).remainder_(self.p.view(4, 1, 1))  # < 2^30 * 2^30
        return {"q": b[:2].contiguous(), "lo": b[2:] & 0x7FFF, "hi": b[2:] >> 15}

    def reply(self, y: Tensor, op: Tensor, key: dict[str, Tensor]) -> Tensor:
        """``provider::reply``: ``y`` is ``(rows, slots)`` int64 mod ``2^56``, ``op`` the rows' operand
        (``(rows / pack, 4, rank, 8192)`` int32), ``key`` from :meth:`key`. Returns ``(rows, slots)`` int64
        below ``2^36``."""
        rows, slots = y.shape
        blocks, pack = rows // self.pack, self.pack
        p = self.p.view(1, 4, 1)
        # sum_l op_l beta_l: below rank * 2^24 * 2^24 <= 2^56 (24-bit primes), rank * 2^30 * 2^15 <= 2^53 (halves)
        s01 = (op[:, :2] * key["q"]).sum(2)
        s23 = (op[:, 2:] * key["lo"]).sum(2).remainder_(p[:, 2:])
        hi = (op[:, 2:] * key["hi"]).sum(2).remainder_(p[:, 2:])
        s23.add_(hi << 15)
        acc = torch.cat([s01, s23], dim=1).remainder_(p)
        del s01, s23, hi
        sp = self.ntt_inv(acc)
        z = pack * slots
        body = self._rms(y.view(blocks, pack, slots).permute(0, 2, 1).reshape(blocks, z))
        # (body mod p) (P mod p) - sp: the product is below 2^60
        res = (torch.remainder(body.unsqueeze(1), p) * self.pmod.view(1, 4, 1)).sub_(sp[:, :, :z]).remainder_(p)
        r0, r1, r2, r3 = res[:, 0], res[:, 1], res[:, 2], res[:, 3]
        # ModDown (Ctx::mod_down): cp = [C]_P centred, then (r_i - cp) P^-1 mod q_i
        p3, p4 = PS
        k = (((r3 + p4 - r2 % p4) % p4) * self.inv_p0_p1) % p4
        cp = r2 + p3 * k
        cp.sub_((cp >= (PM + 1) // 2) * PM)
        o0 = (((r0 - cp % Q1[0]) % Q1[0]) * self.pinv_q[0]) % Q1[0]
        o1 = (((r1 - cp % Q1[1]) % Q1[1]) * self.pinv_q[1]) % Q1[1]
        # Garner CRT into [0, q1)
        k = (((o1 + Q1[1] - o0 % Q1[1]) % Q1[1]) * self.inv_q0_q1) % Q1[1]
        x = o0 + Q1[0] * k
        # floor((x 2^36 + floor(q1 / 2)) / q1) by long division in base 2^12 (x < 2^48: every dividend < 2^60)
        a = x << 12
        q0, a = a // Q1M, (a % Q1M) << 12
        q1, a = a // Q1M, ((a % Q1M) << 12) + Q1M // 2
        out = (((q0 << 12) + q1) << 12) + a // Q1M
        out.bitwise_and_((1 << 36) - 1)
        return out.view(blocks, slots, pack).permute(0, 2, 1).reshape(rows, slots)


class OperandStore:
    """Key-switch operands of one model on local disk: one file per matrix, the ``uint32`` array of
    ``ndm_operand`` for all its blocks (64 KB per padded output row at 64 slots), named by the SHA-256 of its
    content, listed in ``index.json``. Files are written once, in order, and renamed when complete.

    Args:
        root: The directory (one per model and layout; created).
        fingerprint: The model's fingerprint.
        d: Slots per group.
        max_bytes: Stop adding files beyond this size (0: no limit).
    """

    def __init__(self, root: str | Path, fingerprint: str, d: int, max_bytes: int = 0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint, self.d, self.max_bytes = fingerprint, d, int(max_bytes)
        self.block_bytes = 4 * (NU // d) * NR * 4
        self._index = self.root / "index.json"
        self.files: dict[str, dict[str, Any]] = {}
        self._maps: dict[str, np.memmap] = {}
        self._part: tuple[str, Any, Any, int, Path] | None = None
        if self._index.exists():
            doc = json.loads(self._index.read_text())
            if doc.get("format") != STORE_FORMAT or doc.get("fingerprint") != fingerprint or doc.get("d") != d:
                raise ConfigError(f"ndm: {self.root} holds operands of another model, layout or format")
            for mid, e in doc.get("files", {}).items():
                f = self.root / str(e["file"])
                if f.exists() and f.stat().st_size == int(e["bytes"]):
                    self.files[mid] = e

    def bytes_used(self) -> int:
        return sum(int(e["bytes"]) for e in self.files.values())

    def has(self, mid: str) -> bool:
        return mid in self.files

    def read(self, mid: str, b0: int, b1: int) -> np.ndarray:
        """Blocks ``b0 .. b1`` of matrix ``mid`` as int32 ``(b1 - b0, 4, rank, 8192)`` (a copy)."""
        mm = self._maps.get(mid)
        if mm is None:
            mm = self._maps[mid] = np.memmap(self.root / self.files[mid]["file"], dtype="<i4", mode="r")
        per = self.block_bytes // 4
        return np.array(mm[b0 * per:b1 * per]).reshape(b1 - b0, 4, NU // self.d, NR)

    def room_for(self, mid: str, blocks: int) -> bool:
        return not self.max_bytes or self.bytes_used() + blocks * self.block_bytes <= self.max_bytes

    def write(self, mid: str, b0: int, blocks: int, op: np.ndarray) -> None:
        """Append blocks ``b0 ..`` of ``mid`` (in order from 0; ``blocks`` is the matrix's total). The file
        appears in the store when its last block is written."""
        if b0 == 0:
            self.abort()
            tmp = self.root / f".{os.getpid()}.part"
            self._part = (mid, tmp.open("wb"), hashlib.sha256(), 0, tmp)
        if self._part is None or self._part[0] != mid or self._part[3] != b0:
            self.abort()
            return
        _mid, fh, h, done, tmp = self._part
        raw = np.ascontiguousarray(op, dtype="<i4")
        fh.write(raw.data)
        h.update(raw.data)
        done += raw.shape[0]
        self._part = (mid, fh, h, done, tmp)
        if done == blocks:
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
            self._part = None
            digest = h.hexdigest()
            name = f"{self.fingerprint[:8]}-{mid.replace('/', '_')}-{digest[:12]}.op"
            tmp.replace(self.root / name)
            self.files[mid] = {"file": name, "bytes": blocks * self.block_bytes, "sha256": digest}
            doc = {"format": STORE_FORMAT, "fingerprint": self.fingerprint, "d": self.d, "files": self.files}
            new = self.root / f".{os.getpid()}.index"
            new.write_text(json.dumps(doc, indent=1))
            new.replace(self._index)

    def abort(self) -> None:
        if self._part is not None:
            self._part[1].close()
            self._part[4].unlink(missing_ok=True)
            self._part = None

    def verify(self, mid: str) -> bool:
        """Whether the file of ``mid`` still has its recorded SHA-256 (reads all of it)."""
        h = hashlib.sha256()
        with (self.root / self.files[mid]["file"]).open("rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        return h.hexdigest() == self.files[mid]["sha256"]


class TorchNdmProvider(NdmProvider):
    """:class:`pgw.service.ndm_provider.NdmProvider` with the mask requests on a torch device.

    Same requests, same replies (bit for bit), same things seen. The hints (publisher) and the online lookup
    product stay with the Rust kernels.

    Args:
        lib: The Rust kernels (wire packing, public ring elements, the lookup product, hints).
        mats: The model's matrices.
        d: Slots per group.
        device: The torch device.
        strategy: Where key-switch operands live: ``"recompute"``, ``"disk"`` or ``"mix"`` (module docstring).
        vram_bytes: ``mix``: device memory for pinned operands (first come, never evicted; forward matrices
            only, check values are once per session).
        store_dir: ``disk`` (required) and ``mix`` (optional): the directory of the :class:`OperandStore`.
        store_bytes: Largest size of that directory (0: no limit).
        work_bytes: Device memory one request may use for its working set (decides the rows per step).
        weights_bytes: Device memory for int8 weight matrices kept between requests.
        kernels: Options of :class:`Kernels` (``limb_bits``, ``float64``, ``check``, ``allow_tf32``).
    """

    def __init__(self, lib: NdmLib, mats: PackMatrices, *, d: int = SLOTS, device: str = "cuda",
                 strategy: str = "recompute", vram_bytes: int = 0, store_dir: str | Path | None = None,
                 store_bytes: int = 0, work_bytes: int = 3 << 30, weights_bytes: int = 2 << 30, threads: int = 0,
                 kernels: dict[str, Any] | None = None):
        super().__init__(lib, mats, d=d, threads=threads, cache_bytes=0)
        if strategy not in STRATEGIES:
            raise ConfigError(f"ndm: strategy must be one of {', '.join(STRATEGIES)}")
        if strategy == "disk" and not store_dir:
            raise ConfigError("ndm: the disk strategy needs a directory for the operands")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ConfigError("ndm: no CUDA device for the torch provider")
        self.k = Kernels(d, device, **(kernels or {}))
        self.strategy = strategy
        self.vram_bytes = int(vram_bytes) if strategy == "mix" else 0
        self.store = OperandStore(store_dir, self.fingerprint, d, store_bytes) \
            if store_dir and strategy != "recompute" else None
        # about 0.6 MB of working memory per row: digit planes of the product (float and int64) and the transform
        self.rows_step = max(self.pack, min(8192, int(work_bytes) // (600 << 10)) // self.pack * self.pack)
        self.digit_cache_bytes = int(work_bytes) // 3
        self.weights_bytes = int(weights_bytes)
        self._w: OrderedDict[str, Tensor] = OrderedDict()
        self._plans: dict[str, list[tuple[int, int]]] = {}
        self._pinned: dict[tuple[str, int], Tensor] = {}
        self.pinned_bytes = 0
        self._tlock = threading.Lock()  # one request at a time on the device

    # ---- public data on the device --------------------------------------------------------------------------------
    def _weights(self, mid: str) -> Tensor:
        w = self._w.get(mid)
        if w is not None:
            self._w.move_to_end(mid)
            return w
        w = torch.from_numpy(self.mats.get(mid)).to(self.k.device)
        if w.numel() <= self.weights_bytes:
            self._w[mid] = w
            while sum(x.numel() for x in self._w.values()) > self.weights_bytes:
                self._w.popitem(last=False)
        return w

    def _plan(self, mid: str, w: Tensor, n_pad: int) -> list[tuple[int, int]]:
        plan = self._plans.get(mid)
        if plan is None:
            plan = self._plans[mid] = self.k.plan(w, n_pad)
        return plan

    def _cached(self, right: Right) -> Right:
        """``right`` with its digit planes kept for the steps of one request, while they fit."""
        held: dict[tuple[int, int], Tensor] = {}
        used = 0

        def get(c0: int, c1: int) -> Tensor:
            nonlocal used
            hit = held.get((c0, c1))
            if hit is None:
                hit = right(c0, c1)
                size = hit.numel() * hit.element_size()
                if used + size <= self.digit_cache_bytes:
                    held[(c0, c1)] = hit
                    used += size
            return hit

        return get

    # ---- operands --------------------------------------------------------------------------------------------------
    def _compute_operand(self, mid: str, w: Tensor, plan: list[tuple[int, int]], ring: list[Right | None],
                         r0: int, r1: int, n_pad: int) -> Tensor:
        k = self.k
        if ring[0] is None:
            a = self.lib.ring_rows(self.fingerprint, mid, n_pad // self.rank).view(np.int64)
            ring[0] = self._cached(k.ring_right(torch.from_numpy(a).to(k.device).view(-1, NU)))
        g = torch.zeros((r1 - r0, NU), dtype=torch.int64, device=k.device)
        real = min(r1, w.shape[0]) - r0
        if real > 0:
            g[:real] = k.matmul56(w[r0:r0 + real], plan, ring[0], NU)
        return k.operand(g)

    def _operand(self, mid: str, w: Tensor, plan: list[tuple[int, int]], ring: list[Right | None], r0: int, r1: int,
                 m_pad: int, n_pad: int, stats: dict[str, float]) -> Tensor:
        """The operand of rows ``r0 .. r1``: pinned, from disk, or computed (and then pinned or written)."""
        k = self.k
        op = self._pinned.get((mid, r0))
        if op is not None:
            return op
        t0 = time.perf_counter()
        size = (r1 - r0) // self.pack * self.block_bytes
        pin = self.vram_bytes > 0 and not mid.startswith("t/") and self.pinned_bytes + size <= self.vram_bytes
        blocks = m_pad // self.pack
        st = self.store
        if st is not None and st.has(mid) and not pin:
            op = torch.from_numpy(st.read(mid, r0 // self.pack, r1 // self.pack)).to(k.device)
            k.sync()
            stats["read_s"] = stats.get("read_s", 0.0) + time.perf_counter() - t0
            return op
        op = self._compute_operand(mid, w, plan, ring, r0, r1, n_pad)
        k.sync()
        stats["operand_s"] = stats.get("operand_s", 0.0) + time.perf_counter() - t0
        stats["operand_rows"] = stats.get("operand_rows", 0.0) + (r1 - r0)
        if pin:
            self._pinned[(mid, r0)] = op
            self.pinned_bytes += size
        elif st is not None and not st.has(mid) and (r0 > 0 or st.room_for(mid, blocks)):
            t1 = time.perf_counter()
            st.write(mid, r0 // self.pack, blocks, op.cpu().numpy())
            stats["write_s"] = stats.get("write_s", 0.0) + time.perf_counter() - t1
        return op

    def prepare(self, mids: Sequence[str]) -> dict[str, float]:
        """Fill the tiers for ``mids`` ahead of requests (pins and disk files); returns the seconds per stage."""
        stats: dict[str, float] = {}
        with self._tlock, torch.no_grad():
            for mid in mids:
                _m, _n, m_pad, n_pad = self.pads(mid)
                w = self._weights(mid)
                plan = self._plan(mid, w, n_pad)
                ring: list[Right | None] = [None]
                for r0 in range(0, m_pad, self.rows_step):
                    self._operand(mid, w, plan, ring, r0, min(m_pad, r0 + self.rows_step), m_pad, n_pad, stats)
        return stats

    # ---- requests ----------------------------------------------------------------------------------------------------
    def unpack_key(self, wire: bytes) -> Any:
        """A reply key from the wire, ready for the device; ``None`` when it is malformed."""
        beta = self.lib.unpack_key(wire, self.d)
        if beta is None:
            return None
        with torch.no_grad():
            return self.k.key(beta)

    def masks(self, mid: str, beta: Any, bodies: bytes, slots: int) -> tuple[bytes, dict[str, float]]:
        """One mask request (:meth:`NdmProvider.masks`)."""
        return self.masks_batch(mid, [(beta, bodies, slots)])[0]

    def masks_batch(self, mid: str, reqs: Sequence[tuple[Any, bytes, int]]) -> list[tuple[bytes, dict[str, float]]]:
        """Several mask requests on one matrix (of different groups) at once: one pass over the operand, one
        GEMM. Each reply is what :meth:`masks` gives alone; the stage seconds are those of the whole batch.

        Raises:
            KeyError: an unknown matrix.
            ValueError: a slot count or a body length that cannot be right.
        """
        _m, _n, m_pad, n_pad = self.pads(mid)
        for _key, bodies, slots in reqs:
            if not 1 <= slots <= self.d or len(bodies) != n_pad * slots * 7:
                raise ValueError("ndm: wrong slot count or body length")
        k = self.k
        stats: dict[str, float] = {"operand_s": 0.0}
        with self._tlock, torch.no_grad():
            t0 = time.perf_counter()
            w = self._weights(mid)
            plan = self._plan(mid, w, n_pad)
            b = torch.cat([k.unpack_bodies(bodies, n_pad, slots) for _key, bodies, slots in reqs], dim=1)
            total = b.shape[1]
            right = self._cached(k.body_right(b))
            k.sync()
            stats["load_s"] = time.perf_counter() - t0
            outs = [torch.empty((m_pad, slots), dtype=torch.int64, device=k.device) for _k, _b, slots in reqs]
            ring: list[Right | None] = [None]
            gemm_s = ks_s = 0.0
            for r0 in range(0, m_pad, self.rows_step):
                r1 = min(m_pad, r0 + self.rows_step)
                op = self._operand(mid, w, plan, ring, r0, r1, m_pad, n_pad, stats)
                t1 = time.perf_counter()
                y = torch.zeros((r1 - r0, total), dtype=torch.int64, device=k.device)
                real = min(r1, w.shape[0]) - r0
                if real > 0:
                    y[:real] = k.matmul56(w[r0:r0 + real], plan, right, total)
                k.sync()
                t2 = time.perf_counter()
                col = 0
                for (key, _b, slots), out in zip(reqs, outs, strict=True):
                    out[r0:r1] = k.reply(y[:, col:col + slots], op, key)
                    col += slots
                k.sync()
                gemm_s += t2 - t1
                ks_s += time.perf_counter() - t2
            t3 = time.perf_counter()
            replies = [k.pack_reply(out) for out in outs]
            stats["load_s"] += time.perf_counter() - t3
            stats["gemm_s"], stats["keyswitch_s"] = gemm_s, ks_s
            stats["rows"] = float(m_pad)
            stats["total_s"] = time.perf_counter() - t0
        return [(r, dict(stats)) for r in replies]

    def cached_rows(self) -> int:
        return self.pinned_bytes // self.block_bytes * self.pack
