"""Provider and publisher side of the no-download masks experiment (``ndm``). UNREVIEWED DESIGN.

Design: ``docs/research/no-download-masks.md``; interface: ``experiments/browser-client/NDM.md``. Off unless
``PGW_BROWSER_NDM=1`` (:mod:`pgw.service.browser_ndm`); nothing else imports this module.

A client that holds no weights sends ring-LWE ciphertexts of its one-time masks; this side computes
``W8 b mod 2^56`` on the bodies, switches modulus, packs rows and key-switches with the client's reply key. It
sees bodies and reply keys only: no mask, no key, no token id, no plaintext. The same class builds the public
hints (the publisher's job: anyone with the public weights can redo it and compare).

The kernels are ``rust/pgw-ndm`` (portable Rust, a C ABI loaded with ``ctypes``; build it with
``cargo build --release`` in that directory and point ``PGW_NDM_LIB`` at ``libpgw_ndm.so``). This module is the
CPU provider; :func:`make_provider` returns the torch one (:mod:`pgw.service.ndm_torch`, for a GPU: same
requests, same replies bit for bit) when a torch device is asked for, and imports it only then.

Cost, and why there is a cache: the key switch needs, per output row, the *operand* (the row's product with
the public upload ring elements, switched to the reply modulus, in transform form: ``16 * 4096`` bytes per
row and key-switching prime, 64 KB per row). Computing it costs ``in_features * 4096`` multiply-adds per row;
holding it for a whole model costs tens of gigabytes. :class:`NdmProvider` keeps what fits in
``cache_bytes`` and recomputes the rest on every request.
"""

from __future__ import annotations

import ctypes as C
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from pgw.core.errors import ConfigError

__all__ = ["CHECK_SLOTS", "DEVICES", "FORMAT", "NR", "NU", "SLOTS", "NdmLib", "NdmProvider", "PackMatrices",
           "embed_layout", "embed_matrix", "expand_short_bodies", "load_lib", "make_provider",
           "short_bodies_len"]

FORMAT = "pgw-ndm/0"
NU, NR = 4096, 8192
SLOTS = 64  # slots per group (the layout parameter d)
CHECK_SLOTS = 14
_KEY_BYTES_PER_COMPONENT = NR * 108 // 8


def _ptr(a: np.ndarray, t: Any) -> Any:
    return a.ctypes.data_as(C.POINTER(t))


class NdmLib:
    """``libpgw_ndm``'s provider ABI (``rust/pgw-ndm/src/ffi.rs``)."""

    def __init__(self, path: str | Path):
        try:
            ex = self.ex = C.CDLL(str(path))
        except OSError as exc:
            raise ConfigError(f"cannot load the ndm kernels from {path}: {exc}") from exc
        z, p = C.c_size_t, C.c_void_p
        for name, args in {
            "ndm_ks_a": [p, z, C.c_uint32, p], "ndm_ring_rows": [p, z, p, z, z, p],
            "ndm_unpack_key": [p, z, C.c_uint32, p], "ndm_unpack_bodies": [p, z, p], "ndm_pack_reply": [p, z, p],
            "ndm_gemm": [p, z, z, p, z, p, z], "ndm_operand": [p, z, z, p, C.c_uint32, p, z],
            "ndm_hint": [p, z, p, C.c_uint32, p, z], "ndm_reply": [p, z, z, p, p, C.c_uint32, p, z],
            "ndm_apply32": [p, z, z, p, z, p, z],
        }.items():
            fn = getattr(ex, name)
            fn.argtypes, fn.restype = args, C.c_int32

    @staticmethod
    def _v(a: np.ndarray) -> Any:
        return C.c_void_p(a.ctypes.data)

    def ks_a(self, fingerprint: str, d: int) -> np.ndarray:
        out = np.empty(4 * (NU // d) * NR, dtype=np.uint32)
        fp = fingerprint.encode()
        if self.ex.ndm_ks_a(fp, len(fp), d, self._v(out)) != 0:
            raise ConfigError("ndm: bad layout")
        return out

    def ring_rows(self, fingerprint: str, linear: str, count: int) -> np.ndarray:
        out = np.empty(count * NU, dtype=np.uint64)
        fp, li = fingerprint.encode(), linear.encode()
        self.ex.ndm_ring_rows(fp, len(fp), li, len(li), count, self._v(out))
        return out

    def unpack_key(self, wire: bytes, d: int) -> np.ndarray | None:
        if len(wire) != (NU // d) * _KEY_BYTES_PER_COMPONENT:
            return None
        out = np.empty(4 * (NU // d) * NR, dtype=np.uint32)
        return out if self.ex.ndm_unpack_key(wire, len(wire), d, self._v(out)) == 0 else None

    def unpack_bodies(self, wire: bytes, count: int) -> np.ndarray:
        out = np.empty(count, dtype=np.uint64)
        self.ex.ndm_unpack_bodies(wire, count, self._v(out))
        return out

    def pack_reply(self, vals: np.ndarray) -> bytes:
        vals = np.ascontiguousarray(vals, dtype=np.uint64).reshape(-1)
        out = np.empty((vals.size * 36 + 7) // 8, dtype=np.uint8)
        self.ex.ndm_pack_reply(self._v(vals), vals.size, self._v(out))
        return out.tobytes()

    def gemm(self, w: np.ndarray, b: np.ndarray, slots: int, threads: int) -> np.ndarray:
        m, n = w.shape
        y = np.empty(m * slots, dtype=np.uint64)
        self.ex.ndm_gemm(self._v(w), m, n, self._v(b), slots, self._v(y), threads)
        return y

    def operand(self, w: np.ndarray, a_ring: np.ndarray, d: int, threads: int) -> np.ndarray:
        rows, n_pad = w.shape
        out = np.empty(rows // (NR // d) * 4 * (NU // d) * NR, dtype=np.uint32)
        if self.ex.ndm_operand(self._v(w), rows, n_pad, self._v(a_ring), d, self._v(out), threads) != 0:
            raise ConfigError("ndm: bad operand shapes")
        return out

    def hint(self, op: np.ndarray, k_mont: np.ndarray, d: int, threads: int) -> bytes:
        blocks = op.size // (4 * (NU // d) * NR)
        out = np.empty(blocks * 2 * NR * 3, dtype=np.uint8)
        self.ex.ndm_hint(self._v(op), blocks, self._v(k_mont), d, self._v(out), threads)
        return out.tobytes()

    def reply(self, y: np.ndarray, slots: int, op: np.ndarray, beta: np.ndarray, d: int, threads: int) -> np.ndarray:
        rows = y.size // slots
        out = np.empty(rows * slots, dtype=np.uint64)
        if self.ex.ndm_reply(self._v(y), rows, slots, self._v(op), self._v(beta), d, self._v(out), threads) != 0:
            raise ConfigError("ndm: bad reply shapes")
        return out

    def apply32(self, w: np.ndarray, x: np.ndarray, rows: int, threads: int) -> np.ndarray:
        m, n = w.shape
        y = np.empty(rows * m, dtype=np.uint32)
        self.ex.ndm_apply32(self._v(w), m, n, self._v(x), rows, self._v(y), threads)
        return y


def short_bodies_len(n_pad: int, short: int, slots: int) -> int:
    """Bytes of a request whose first ``short`` slots carry 3-byte bodies and the other slots 7-byte ones."""
    return n_pad * (short * 3 + (slots - short) * 7)


def expand_short_bodies(payload: bytes, n_pad: int, short: int, slots: int) -> bytes:
    """The short wire form of a mask request as whole bodies (``n_pad x slots`` values of 7 bytes).

    Wire: ``n_pad x short`` values of 3 bytes (feature-major), then ``n_pad x (slots - short)`` values of 7
    bytes. A short body is a body whose high 32 bits are zero: the client chose that slot's mask row so
    (research note, section 12.3). The provider computes exactly what it computes on whole bodies; it learns
    which slots are mask rows and which are check slots, which the header's ``slots`` and the public number of
    check slots already told it.

    Raises:
        ValueError: a slot split or a length that cannot be right.
    """
    if not 0 <= short <= slots or len(payload) != short_bodies_len(n_pad, short, slots):
        raise ValueError("ndm: wrong short-body split or length")
    out = np.zeros((n_pad, slots, 7), dtype=np.uint8)
    cut = n_pad * short * 3
    raw = np.frombuffer(payload, dtype=np.uint8)
    out[:, :short, :3] = raw[:cut].reshape(n_pad, short, 3)
    out[:, short:, :] = raw[cut:].reshape(n_pad, slots - short, 7)
    return out.tobytes()


def load_lib(path: str | None = None) -> NdmLib:
    """The kernels from ``path`` or ``PGW_NDM_LIB``.

    Raises:
        ConfigError: no path, or a library that does not load.
    """
    p = path or os.environ.get("PGW_NDM_LIB", "").strip()
    if not p:
        raise ConfigError("PGW_NDM_LIB is not set: build rust/pgw-ndm and point it at libpgw_ndm.so")
    return NdmLib(p)


def embed_layout(vocab: int, hidden: int) -> tuple[int, int, int]:
    """``(tokens per column, m, n)`` of the embedding table as a byte matrix that is close to square: a column
    holds the ``2 * hidden`` bfloat16 bytes of ``per`` consecutive tokens."""
    per = max(1, round((vocab / (2 * hidden)) ** 0.5))
    return per, per * 2 * hidden, -(-vocab // per)


def embed_matrix(bits: np.ndarray, per: int) -> np.ndarray:
    """The table (``vocab x hidden`` bfloat16 bit patterns, uint16) as int8 ``(per * 2 * hidden) x ceil(vocab / per)``:
    entry ``(i, c)`` is byte ``i`` of the little-endian rows of tokens ``c * per .. c * per + per - 1``."""
    vocab, hidden = bits.shape
    n = -(-vocab // per)
    raw = np.zeros((n * per, 2 * hidden), dtype=np.uint8)
    raw[:vocab] = np.ascontiguousarray(bits, dtype="<u2").view(np.uint8).reshape(vocab, 2 * hidden)
    return np.ascontiguousarray(raw.reshape(n, per * 2 * hidden).T).view(np.int8)


class PackMatrices:
    """The int8 matrices of one model pack by id: the decoder linears (``"<layer>.<kind>"``), the int8 LM head
    (``"<layers>.lm_head"``), the embedding table as a byte matrix (``"embed"``), and ``"t/<id>"`` for the
    transposed matrix of any of them. Everything is public data, read from the pack the provider verified."""

    def __init__(self, pack_path: str | Path):
        import torch

        from pgw.modelpack.loader import ModelPack
        from pgw.modelpack.masked_head import MaskedHeadPack

        self._torch = torch
        self.base = ModelPack.open(str(pack_path), verify="fingerprint")
        self.pack = MaskedHeadPack(self.base)
        self.fingerprint = str(self.base.fingerprint)
        arch = self.base.arch
        self.vocab, self.hidden = int(arch.vocab_size), int(arch.hidden_size)
        self.head_id = str(self.pack.head_id.key)
        self._ids = {str(s.id.key): s.id for s in self.base.linear_specs()}
        self.shapes: dict[str, tuple[int, int]] = {
            str(s.id.key): (int(s.out_features), int(s.in_features)) for s in self.base.linear_specs()}
        self.shapes[self.head_id] = (self.vocab, self.hidden)
        self.per_col, em, en = embed_layout(self.vocab, self.hidden)
        self.shapes["embed"] = (em, en)
        self.decoder_ids = [k for k in self._ids]
        self.decoder_rows = sum(self.shapes[k][0] for k in self.decoder_ids)
        self.decoder_weights = sum(self.shapes[k][0] * self.shapes[k][1] for k in self.decoder_ids)
        self._lock = threading.Lock()
        self._big: OrderedDict[str, np.ndarray] = OrderedDict()  # head, embed and transposed copies: a few

    def ids(self) -> list[str]:
        fwd = [*self.decoder_ids, self.head_id, "embed"]
        return fwd + ["t/" + k for k in fwd]

    def shape(self, mid: str) -> tuple[int, int]:
        """``(m, n)`` of matrix ``mid``.

        Raises:
            KeyError: an id this pack does not have.
        """
        if mid.startswith("t/"):
            m, n = self.shapes[mid[2:]]
            return n, m
        return self.shapes[mid]

    def _forward(self, mid: str) -> np.ndarray:
        torch = self._torch
        if mid == "embed":
            emb = self.base.load_plain("embed_tokens", dtype=torch.float32).numpy()
            bits = emb.view(np.uint32)
            if not bool((bits & 0xFFFF == 0).all()):
                raise ConfigError("embeddings are not bfloat16 values")
            return embed_matrix((bits >> 16).astype("<u2"), self.per_col)
        lw = self.pack.load_linear(self.pack.head_id) if mid == self.head_id else \
            self.base.load_linear(self._ids[mid], check_hash=True)
        w: np.ndarray = lw.w8.contiguous().numpy()
        return w

    def get(self, mid: str) -> np.ndarray:
        """Matrix ``mid`` as C-contiguous int8 ``(m, n)`` (not padded)."""
        self.shape(mid)
        with self._lock:
            hit = self._big.get(mid)
            if hit is not None:
                self._big.move_to_end(mid)
                return hit
        base = mid[2:] if mid.startswith("t/") else mid
        w = self._forward(base)
        if mid.startswith("t/"):
            w = np.ascontiguousarray(w.T)
        with self._lock:
            self._big[mid] = w
            while len(self._big) > 4:
                self._big.popitem(last=False)
        return w


class NdmProvider:
    """Mask products and hints for the matrices of one model.

    Args:
        lib: The kernels.
        mats: The model's matrices.
        d: Slots per group.
        threads: Worker threads of one request.
        cache_bytes: Memory for key-switch operands (64 KB per output row); the rest is recomputed per request.
    """

    def __init__(self, lib: NdmLib, mats: PackMatrices, *, d: int = SLOTS, threads: int = 0,
                 cache_bytes: int = 1 << 30):
        if d not in (16, 32, 64, 128, 256):
            raise ConfigError("ndm: slots per group must be 16, 32, 64, 128 or 256")
        self.lib, self.mats, self.d = lib, mats, d
        self.rank, self.pack = NU // d, NR // d
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)
        self.fingerprint = mats.fingerprint
        self.cache_bytes = int(cache_bytes)
        self._k: np.ndarray | None = None
        self._ops: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._ops_bytes = 0
        self._lock = threading.Lock()
        self.block_bytes = 4 * self.rank * NR * 4
        #: blocks whose operand is computed in one call (bounds the working memory to about 270 MB)
        self.step = max(1, (256 << 20) // self.block_bytes)

    def pads(self, mid: str) -> tuple[int, int, int, int]:
        """``(m, n, m_pad, n_pad)`` of matrix ``mid``."""
        m, n = self.mats.shape(mid)
        return m, n, -(-m // self.pack) * self.pack, -(-n // self.rank) * self.rank

    def _padded_rows(self, w: np.ndarray, r0: int, r1: int, n_pad: int) -> np.ndarray:
        m, n = w.shape
        out = np.zeros((r1 - r0, n_pad), dtype=np.int8)
        if r0 < m:
            out[:min(r1, m) - r0, :n] = w[r0:min(r1, m)]
        return out

    def _operands(self, mid: str, w: np.ndarray, m_pad: int, n_pad: int, stats: dict[str, float] | None = None
                  ) -> Iterator[tuple[int, int, np.ndarray]]:
        """``(first row, rows, operand)`` for consecutive steps of the matrix, from the cache or computed."""
        a_ring: np.ndarray | None = None
        rows_step = self.step * self.pack
        for r0 in range(0, m_pad, rows_step):
            r1 = min(m_pad, r0 + rows_step)
            with self._lock:
                op = self._ops.get((mid, r0))
                if op is not None:
                    self._ops.move_to_end((mid, r0))
            if op is None:
                t0 = time.perf_counter()
                if a_ring is None:
                    a_ring = self.lib.ring_rows(self.fingerprint, mid, n_pad // self.rank)
                op = self.lib.operand(self._padded_rows(w, r0, r1, n_pad), a_ring, self.d, self.threads)
                if stats is not None:
                    stats["operand_s"] = stats.get("operand_s", 0.0) + time.perf_counter() - t0
                    stats["operand_rows"] = stats.get("operand_rows", 0.0) + (r1 - r0)
                if op.nbytes <= self.cache_bytes:
                    with self._lock:
                        self._ops[(mid, r0)] = op
                        self._ops_bytes += op.nbytes
                        while self._ops_bytes > self.cache_bytes:
                            _, old = self._ops.popitem(last=False)
                            self._ops_bytes -= old.nbytes
            yield r0, r1 - r0, op

    def hint(self, mid: str) -> bytes:
        """Publisher: the public hint of matrix ``mid`` (``m_pad * 6 * d`` bytes)."""
        if self._k is None:
            self._k = self.lib.ks_a(self.fingerprint, self.d)
        _m, _n, m_pad, n_pad = self.pads(mid)
        w = self.mats.get(mid)
        return b"".join(self.lib.hint(op, self._k, self.d, self.threads) for _r0, _rows, op in
                        self._operands(mid, w, m_pad, n_pad))

    def unpack_key(self, wire: bytes) -> np.ndarray | None:
        """A reply key from the wire; ``None`` when it is malformed."""
        return self.lib.unpack_key(wire, self.d)

    def masks(self, mid: str, beta: np.ndarray, bodies: bytes, slots: int) -> tuple[bytes, dict[str, float]]:
        """One mask request: bodies (``n_pad x slots`` values of 7 bytes) in, the 36-bit reply values
        (``m_pad x slots``) out, with the seconds of each stage.

        Raises:
            KeyError: an unknown matrix.
            ValueError: a slot count or a body length that cannot be right.
        """
        _m, _n, m_pad, n_pad = self.pads(mid)
        if not 1 <= slots <= self.d or len(bodies) != n_pad * slots * 7:
            raise ValueError("ndm: wrong slot count or body length")
        stats: dict[str, float] = {}
        t0 = time.perf_counter()
        w = self.mats.get(mid)
        b = self.lib.unpack_bodies(bodies, n_pad * slots)
        stats["load_s"] = time.perf_counter() - t0
        out = np.empty((m_pad, slots), dtype=np.uint64)
        gemm_s = ks_s = 0.0
        for r0, rows, op in self._operands(mid, w, m_pad, n_pad, stats):
            t1 = time.perf_counter()
            y = self.lib.gemm(self._padded_rows(w, r0, r0 + rows, n_pad), b, slots, self.threads)
            t2 = time.perf_counter()
            out[r0:r0 + rows] = self.lib.reply(y, slots, op, beta, self.d, self.threads).reshape(rows, slots)
            gemm_s += t2 - t1
            ks_s += time.perf_counter() - t2
        stats["gemm_s"], stats["keyswitch_s"] = gemm_s, ks_s
        stats.setdefault("operand_s", 0.0)
        stats["rows"] = float(m_pad)
        stats["total_s"] = time.perf_counter() - t0
        return self.lib.pack_reply(out), stats

    def apply(self, mid: str, x: bytes, rows: int) -> bytes:
        """``M x_hat mod 2^32`` for ``rows`` masked rows (``rows x n_pad`` uint32 in, ``rows x m_pad`` out).

        Raises:
            KeyError: an unknown matrix.
            ValueError: a length that cannot be right.
        """
        m, n, m_pad, n_pad = self.pads(mid)
        if rows < 1 or len(x) != rows * n_pad * 4:
            raise ValueError("ndm: wrong input length")
        xs = np.ascontiguousarray(np.frombuffer(x, dtype="<u4").reshape(rows, n_pad)[:, :n])
        y = self.lib.apply32(self.mats.get(mid), xs, rows, self.threads).reshape(rows, m)
        out = np.zeros((rows, m_pad), dtype="<u4")
        out[:, :m] = y
        return out.tobytes()

    def cached_rows(self) -> int:
        return self._ops_bytes // self.block_bytes * self.pack



#: ``cpu``: the Rust kernels (default). ``cuda`` / ``cuda:<n>``: the torch kernels on that GPU. ``torch-cpu``: the
#: torch kernels on the CPU (for tests: the GPU code path without a GPU).
DEVICES = ("cpu", "cuda", "cuda:<n>", "torch-cpu")


def make_provider(lib: NdmLib, mats: PackMatrices, *, d: int = SLOTS, threads: int = 0, cache_bytes: int = 1 << 30,
                  device: str = "cpu", strategy: str = "recompute", vram_bytes: int = 0,
                  store_dir: str | Path | None = None, store_bytes: int = 0) -> NdmProvider:
    """The provider for ``device``: :class:`NdmProvider` (``"cpu"``, the default: nothing else is imported) or
    :class:`pgw.service.ndm_torch.TorchNdmProvider`. ``strategy``, ``vram_bytes``, ``store_dir`` and
    ``store_bytes`` are the torch provider's (where the key-switch operands live); the operands of one model
    and layout go to their own directory under ``store_dir``.

    Raises:
        ConfigError: an unknown device or strategy, or no such device.
    """
    dev = (device or "cpu").strip().lower()
    if dev == "cpu":
        return NdmProvider(lib, mats, d=d, threads=threads, cache_bytes=cache_bytes)
    if dev != "torch-cpu" and dev != "cuda" and not (dev.startswith("cuda:") and dev[5:].isdigit()):
        raise ConfigError(f"ndm: device must be one of {', '.join(DEVICES)}, not {device!r}")
    from pgw.service.ndm_torch import TorchNdmProvider

    sub = Path(store_dir) / f"{mats.fingerprint[:16]}-d{d}" if store_dir else None
    return TorchNdmProvider(lib, mats, d=d, device="cpu" if dev == "torch-cpu" else dev, strategy=strategy,
                            vram_bytes=vram_bytes, store_dir=sub, store_bytes=store_bytes, threads=threads)
