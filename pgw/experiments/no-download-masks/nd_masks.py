"""No-download masks: a client that never reads ``W8`` gets ``W8 r mod 2^32`` (prototype, numpy reference).

UNREVIEWED DESIGN. Experiment only: nothing here is used by the SDK, the service or the browser client.
Design and security argument: ``pgw/docs/research/no-download-masks.md``.

The algebra is pks-v3's (``pgw.hemask.pks``): module-LWE upload mod 2^56, provider GEMM, modulus switch to
``q1``, row packing into ``Z[Z]/(Z^8192 + 1)``, hybrid key switch to a fresh reply secret. Two things change:

1. **Slots per group** ``d`` is a parameter (pks-v3: 256). The module rank is ``4096 / d`` and one reply
   ciphertext packs ``8192 / d`` output rows. The hint is ``6 d`` bytes per output row, so it shrinks with ``d``.
2. **Public seeds.** The upload ``a``-parts and the key-switching ``a``-parts come from seeds that are a hash
   of the model fingerprint. The compact hint ``c1`` is then one public file per model: a publisher builds it
   from the public weights, the client pins its SHA-256 and never needs the weights.

One group has one upload secret ``t`` and one reply secret ``t'`` for all linears (pks-v3: one pair per linear
and group). Everything that does not depend on the layout is imported from ``pgw.hemask.pks``; at ``d = 256``
the functions here equal pks-v3's bit for bit (``test_nd_masks.py``).

Roles (each function says who runs it):

* publisher: anyone with the public weights. Builds the hint once per model.
* provider: holds ``W8`` and the switched hint operand ``hs``. Sees ciphertexts only.
* client: holds the pinned hint and its own secrets. Never calls anything that takes ``W8``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from pgw.core.errors import ConfigError, IntegrityError
from pgw.core.prng import SeedExpander, new_seed
from pgw.hemask import pks
from pgw.hemask.lwe import _cbd, _ternary, matmul_mod64

NU, NR = pks.NU, pks.NR
U64 = np.uint64
M56 = U64((1 << 56) - 1)
M32 = U64(0xFFFFFFFF)
PAR = pks.PKSParams()
P31 = (1 << 31) - 1

SEED_DOMAIN = b"pgw/experiments/no-download-masks/v0\x00"


@dataclass(frozen=True)
class Layout:
    """``d`` slots per group; ``rank = 4096 / d`` module components; ``pack = 8192 / d`` rows per reply block."""

    d: int = 64

    def __post_init__(self) -> None:
        if self.d not in (16, 32, 64, 128, 256):
            raise ConfigError("slots per group must be 16, 32, 64, 128 or 256")

    @property
    def rank(self) -> int:
        return NU // self.d

    @property
    def pack(self) -> int:
        return NR // self.d

    # ---- sizes on the wire (bytes) -------------------------------------------------------------
    @property
    def reply_key_bytes(self) -> int:
        """One reply key: ``rank`` ring elements of degree 8192 modulo the four key-switching primes."""
        bits = sum(int(p).bit_length() for p in pks.QP)
        return self.rank * NR * bits // 8

    def hint_bytes(self, out_rows: int) -> int:
        return out_rows * self.d * 6

    @staticmethod
    def upload_bytes(in_features: int, slots: int) -> int:
        return in_features * slots * 7

    @staticmethod
    def reply_bytes(out_rows: int, slots: int) -> int:
        return (out_rows * slots * PAR.yb + 7) // 8

    def noise_bound(self, max_row_l2: float) -> float:
        """pks-v3's bound (``PKSParams.noise_terms``) with this layout's rank in the key-switch term."""
        terms = PAR.noise_terms(max_row_l2)
        terms["key switch sum A~ e / P"] *= (self.rank / pks.RANK) ** 0.5
        return float(sum(terms.values()))

    def noise_ok(self, max_row_l2: float, margin_bits: float = 1.0) -> bool:
        return self.noise_bound(max_row_l2) < PAR.budget(margin_bits)


# ------------------------------------------------------------------------------------------------
# Public material (anyone)
# ------------------------------------------------------------------------------------------------

def public_seeds(fingerprint: str) -> tuple[bytes, bytes]:
    """``(a_seed, ks_seed)``: nothing-up-my-sleeve hashes of the model fingerprint. Derived locally by every
    party, never accepted from the provider."""
    fp = fingerprint.encode()
    return (hashlib.sha256(SEED_DOMAIN + b"a\x00" + fp).digest(),
            hashlib.sha256(SEED_DOMAIN + b"ks\x00" + fp).digest())


def ring_rows(seed: bytes, n: int, linear: str, lay: Layout) -> np.ndarray:
    """Public upload ring elements of one linear, ``(n / rank, 4096)`` mod 2^56 (pks-v3's stream)."""
    if n % lay.rank:
        raise ConfigError(f"in_features {n} is not a multiple of the module rank {lay.rank}")
    raw = SeedExpander(seed).random_bytes((n // lay.rank) * NU * 8, pks.A_LABEL, linear)
    return np.frombuffer(raw, dtype="<u8").reshape(n // lay.rank, NU) & M56


def _neg_shift(p: np.ndarray) -> np.ndarray:
    out = np.roll(p, 1, axis=-1)
    out[..., 0] = (U64(0) - out[..., 0]) & M56
    return out


def module_rows(a_ring: np.ndarray, lay: Layout) -> np.ndarray:
    """Provider-view ``a``-parts, ``n x 4096`` (``pks.a_mlwe_rows`` for any rank)."""
    nb, r, d = a_ring.shape[0], lay.rank, lay.d
    comps = a_ring.reshape(nb, d, r).transpose(0, 2, 1)
    xcomps = _neg_shift(comps)
    out = np.empty((nb, r, r, d), dtype=U64)
    for k in range(r):
        for li in range(r):
            out[:, k, li] = comps[:, k - li] if li <= k else xcomps[:, k - li + r]
    return out.reshape(nb * r, r * d)


def ks_a(seed: bytes, lay: Layout) -> np.ndarray:
    """Public key-switching ``a``-parts in the NTT domain, ``(4, rank, 8192)`` (``pks.ks_a`` for any rank)."""
    out = np.empty((len(pks.QP), lay.rank, NR), dtype=U64)
    sx = SeedExpander(seed)
    for i, p in enumerate(pks.QP):
        raw = np.frombuffer(sx.random_bytes(lay.rank * NR * 16, pks.KS_LABEL, i), dtype="<u8").reshape(-1, 2)
        pp = U64(p)
        lo, hi = raw[:, 0] % pp, raw[:, 1] % pp
        out[i] = ((hi * U64((1 << 64) % p) % pp + lo) % pp).reshape(lay.rank, NR)
    return out


def _pack(rows_u: np.ndarray, lay: Layout) -> np.ndarray:
    m = rows_u.shape[0]
    return rows_u.reshape(m // lay.pack, lay.pack, lay.d).transpose(0, 2, 1).reshape(m // lay.pack, NR).copy()


def _unpack(packed: np.ndarray, lay: Layout) -> np.ndarray:
    nb = packed.shape[0]
    return packed.reshape(nb, lay.d, lay.pack).transpose(0, 2, 1).reshape(nb * lay.pack, lay.d)


def _atilde_hat(hs: np.ndarray, lay: Layout) -> np.ndarray:
    """NTTs of the centred packed operand modulo the four key-switching primes, ``(4, m / pack, rank, 8192)``."""
    m = hs.shape[0]
    comp = hs.reshape(m, lay.rank, lay.d)
    at = np.empty((m // lay.pack, lay.rank, NR), dtype=np.int64)
    for li in range(lay.rank):
        at[:, li] = pks._lift_centered(_pack(comp[:, li, :], lay), PAR.q1)
    return np.stack([pks.Ntt.of(p).fwd(pks._residues(at, p)) for p in pks.QP])


def _sum_products(a_hat: np.ndarray, b_hat: np.ndarray, p: int) -> np.ndarray:
    """``sum_l a_l b_l mod p`` (``a_hat (nb, rank, 8192)``, ``b_hat (rank, 8192)``; every term is below 2^30)."""
    pp = U64(p)
    return (a_hat * b_hat[None] % pp).sum(axis=1, dtype=U64) % pp


# ------------------------------------------------------------------------------------------------
# Publisher and provider (both hold W8)
# ------------------------------------------------------------------------------------------------

def switched_operand(w8: np.ndarray, a_ring: np.ndarray, lay: Layout, block_rows: int = 1024) -> np.ndarray:
    """``hs = round(q1 (W8 A mod 2^56) / 2^56)``, ``m x 4096``: the key-switch operand of one linear. Public
    data (weights and seed). The provider keeps it; the publisher uses it once to build the hint."""
    m = w8.shape[0]
    if m % lay.pack:
        raise ConfigError(f"out_features {m} is not a multiple of {lay.pack}")
    a = module_rows(a_ring, lay)
    out = np.empty((m, NU), dtype=U64)
    for i in range(0, m, block_rows):
        out[i:i + block_rows] = pks.switch_hint(matmul_mod64(w8[i:i + block_rows], a) & M56, PAR)
    return out


def build_hint(hs: np.ndarray, k_hat: np.ndarray, lay: Layout, blocks_per_step: int = 4) -> np.ndarray:
    """Publisher: the public hint ``c1 = round(sum_l A~_l k_l / P) mod q1`` of one linear, in pks-v3's stored
    form ``(m / pack, 2, 8192, 3)`` uint8 (``6 d`` bytes per output row)."""
    step = blocks_per_step * lay.pack
    parts = []
    for i in range(0, hs.shape[0], step):
        ah = _atilde_hat(hs[i:i + step], lay)
        res = [pks.Ntt.of(p).inv(_sum_products(ah[j], k_hat[j], p)) for j, p in enumerate(pks.QP)]
        parts.append(pks.hint_form(pks._mod_down(res, PAR)))
    return np.concatenate(parts)


def hint_digest(hint: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(hint).tobytes()).hexdigest()


def provider_gemm(w8: np.ndarray, b_cols: np.ndarray) -> np.ndarray:
    """Provider: ``y = W8 b mod 2^56`` for the slots the client sent (``b_cols``: ``n x slots``)."""
    return matmul_mod64(w8, b_cols) & M56


def provider_reply(y: np.ndarray, hs: np.ndarray, beta_hat: np.ndarray, lay: Layout,
                   blocks_per_step: int = 4) -> np.ndarray:
    """Provider: modulus switch, pack, key switch with the client's reply key, round to 36 bits. ``y`` is
    ``m x slots``; returns ``m x slots`` values below 2^36 (the other coefficients are not sent)."""
    m, slots = y.shape
    q1 = PAR.q1
    ys = np.zeros((m, lay.d), dtype=U64)
    ys[:, :slots] = pks.round_mul_shift(np.asarray(y, dtype=U64) & M56, q1, PAR.q) % U64(q1)
    out = np.empty((m, slots), dtype=U64)
    step = blocks_per_step * lay.pack
    for i in range(0, m, step):
        body = _pack(ys[i:i + step], lay)
        h_hat = _atilde_hat(hs[i:i + step], lay)
        res = []
        for j, p in enumerate(pks.QP):
            pp = U64(p)
            acc = pks.Ntt.of(p).inv(_sum_products(h_hat[j], beta_hat[j], p))
            res.append(((body % pp) * U64(PAR.pmod % p) % pp + pp - acc) % pp)
        c0 = pks._crt_q1(pks._mod_down(res, PAR))
        c0r = pks.round_pow2_div(c0, PAR.yb, q1) & U64((1 << PAR.yb) - 1)
        out[i:i + step] = _unpack(c0r, lay)[:, :slots]
    return out


# ------------------------------------------------------------------------------------------------
# Client (never sees W8)
# ------------------------------------------------------------------------------------------------

@dataclass
class GroupKey:
    """One group's secrets (client only) and its reply key (sent once per group, for every linear)."""

    t: np.ndarray  # (4096,) ternary upload secret
    t_reply: np.ndarray  # (8192,) ternary reply secret
    beta_hat: np.ndarray  # (4, rank, 8192) reply key, NTT domain
    seed: bytes

    def wipe(self) -> None:
        self.t.fill(0)
        self.t_reply.fill(0)


def group_keygen(k_hat: np.ndarray, lay: Layout, seed: bytes | None = None) -> GroupKey:
    """Client: fresh ``t`` and ``t'`` and the reply key ``beta_l = k_l t' + e_l + P iota(t_l) mod q1 P``."""
    seed = new_seed() if seed is None else seed
    sx = SeedExpander(seed)
    t = _ternary(sx, (NU,), "pks-t").astype(np.int64)
    tr = _ternary(sx, (NR,), "pks-t-reply").astype(np.int64)
    e = _cbd(sx, (lay.rank, NR), PAR.eta, "pks-e-ksk").astype(np.int64)
    emb = np.zeros((lay.rank, NR), dtype=np.int64)
    emb[:, ::lay.pack] = t.reshape(lay.d, lay.rank).T  # iota(t_l): X -> Z^pack
    beta_hat = np.empty_like(k_hat)
    for i, p in enumerate(pks.QP):
        nt = pks.Ntt.of(p)
        pp = U64(p)
        kt = nt.inv(k_hat[i] * nt.fwd(pks._residues(tr, p)) % pp)
        msg = (pks._residues(emb, p) * U64(PAR.pmod % p)) % pp
        beta_hat[i] = nt.fwd((kt + pks._residues(e, p) + msg) % pp)
    return GroupKey(t=t, t_reply=tr, beta_hat=beta_hat, seed=seed)


def client_encrypt(r: np.ndarray, a_ring: np.ndarray, key: GroupKey, linear: str, lay: Layout) -> np.ndarray:
    """Client: bodies ``b`` (``n x slots``, mod 2^56) of the masks ``r`` (``slots x n``) of one linear. Only
    the used slots are sent: the provider's product needs no other column."""
    slots, n = r.shape
    if slots > lay.d or a_ring.shape != (n // lay.rank, NU):
        raise ConfigError("client_encrypt: bad shapes")
    e = _cbd(SeedExpander(key.seed), (n, slots), PAR.eta, "pks-e/" + linear).astype(np.int64)
    pad = pks.negacyclic_mul_mod2(a_ring, key.t)
    b = pad.reshape(n // lay.rank, lay.d, lay.rank).transpose(0, 2, 1).reshape(n, lay.d)[:, :slots]
    msg = (np.asarray(r, dtype=np.int64) & 0xFFFFFFFF).astype(U64).T
    return (b + e.astype(U64) + (msg << U64(PAR.q - PAR.k))) & M56


def client_decrypt(c0r: np.ndarray, hint: np.ndarray, key: GroupKey, lay: Layout) -> np.ndarray:
    """Client: ``W8 r mod 2^32`` (``slots x m`` int64) from the 36-bit reply, the pinned hint and ``t'``."""
    m, slots = c0r.shape
    q1 = PAR.q1
    c0 = np.zeros((m, lay.d), dtype=U64)
    c0[:, :slots] = pks.round_mul_shift(np.asarray(c0r, dtype=U64), q1, PAR.yb) % U64(q1)
    body = _pack(c0, lay)
    hr = pks.hint_residues(hint)
    res = []
    for i, p in enumerate(pks.Q1):
        nt = pks.Ntt.of(p)
        pp = U64(p)
        res.append((body % pp + nt.inv(hr[i] * nt.fwd(pks._residues(key.t_reply, p)) % pp)) % pp)
    v = pks._crt_q1(res)
    msk = pks.round_pow2_div(v, PAR.k, q1) & M32
    return _unpack(msk, lay)[:, :slots].T.astype(np.int64)


# ---- weight-free checks ------------------------------------------------------------------------

def uniform_u32(shape: tuple[int, ...], seed: bytes | None = None, label: str = "r") -> np.ndarray:
    """Uniform values mod 2^32 from the repository's ChaCha20 seed expander (fresh OS seed by default)."""
    n = int(np.prod(shape))
    raw = SeedExpander(new_seed() if seed is None else seed).random_bytes(4 * n, label)
    return np.frombuffer(raw, dtype="<u4").astype(np.int64).reshape(shape)


def add_check_slots(r_real: np.ndarray, checks: int) -> tuple[np.ndarray, np.ndarray]:
    """Client: append ``checks`` slots that hold secret combinations ``sum_u alpha[c, u] r[u] mod 2^32`` of
    the real slots. Returns the full slot matrix and ``alpha`` (kept secret)."""
    alpha = uniform_u32((checks, r_real.shape[0]), label="alpha")
    comb = (alpha.astype(U64) @ r_real.astype(U64)) & M32  # wraps mod 2^64, low 32 bits are exact
    return np.concatenate([r_real, comb.astype(np.int64)]), alpha


def linearity_ok(masks: np.ndarray, alpha: np.ndarray) -> bool:
    """Client: do the check slots' masks equal the same combinations of the real slots' masks, for every
    output row? Needs no weights. An additive error on any real slot passes one check with probability
    ``2^-(32 - val2(error))``."""
    real = alpha.shape[1]
    want = (alpha.astype(U64) @ masks[:real].astype(U64)) & M32
    return bool(np.array_equal(want, masks[real:].astype(U64) & M32))


def require_linearity(masks: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The real slots' masks, or :class:`IntegrityError` (the whole group is then discarded)."""
    if not linearity_ok(masks, alpha):
        raise IntegrityError("mask group failed its weight-free linearity check: not used")
    return masks[:alpha.shape[1]]


# ---- check values u W8 without W8 (transposed products) -----------------------------------------

LIMBS = 4  # byte digits of a 31-bit basis entry


def basis_digits(vectors: int, m: int, seed: bytes | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Client: a secret basis ``B`` (``vectors x m``, entries below 2^31 - 1) and its byte digits
    (``vectors * 4 x m``, values 0..255): the plaintexts of the transposed product's slots."""
    b = uniform_u32((vectors, m), seed, "basis") % P31
    digits = np.stack([(b >> (8 * i)) & 0xFF for i in range(LIMBS)], axis=1).reshape(vectors * LIMBS, m)
    return b, digits


def centred32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64) & 0xFFFFFFFF
    return np.where(x >= 1 << 31, x - (1 << 32), x)


def cross_check_digits(digits: np.ndarray, g_digits: np.ndarray, r: np.ndarray, masks: np.ndarray) -> bool:
    """Client: every digit row ``d`` and its decrypted ``g = d W8`` must satisfy ``d . (W8 r) = g . r mod 2^32``
    for the verified mask pairs ``(r, W8 r)`` (``pairs x n``, ``pairs x m``). Needs no weights."""
    lhs = (digits.astype(U64) @ masks.astype(U64).T) & M32
    rhs = (g_digits.astype(U64) @ r.astype(U64).T) & M32
    return bool(np.array_equal(lhs, rhs))


def assemble_basis_products(g_digits: np.ndarray) -> np.ndarray:
    """``B W8`` over the integers (``vectors x n`` int64) from the centred digit products."""
    g = centred32(g_digits).reshape(-1, LIMBS, g_digits.shape[1])
    return sum(g[:, i] << (8 * i) for i in range(LIMBS))


def freivalds_ok(c: np.ndarray, basis: np.ndarray, g_int: np.ndarray, xq: np.ndarray, yq: np.ndarray) -> bool:
    """Client: ``u . yq == (u W8) . xq mod p`` with ``u = c B mod p`` (``p = 2^31 - 1``), exact in Python ints.
    ``xq`` and ``yq`` are the unmasked integer input and output of one row."""
    u = [int(v) % P31 for v in (np.asarray(c, dtype=object) @ basis.astype(object))]
    uw = [int(v) % P31 for v in (np.asarray(c, dtype=object) @ g_int.astype(object))]
    lhs = sum(a * int(b) for a, b in zip(u, yq, strict=True)) % P31
    rhs = sum(a * int(b) for a, b in zip(uw, xq, strict=True)) % P31
    return lhs == rhs
