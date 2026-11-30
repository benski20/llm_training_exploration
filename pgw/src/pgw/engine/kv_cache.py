"""Per-sequence KV cache (plaintext, gateway memory only; never leaves the customer side)."""

from __future__ import annotations

from typing import Any

import torch

from pgw.core.errors import ConfigError, ErrorCode, PGWError

__all__ = ["ContextOverflowError", "KVCache", "QuantKVCache"]


class ContextOverflowError(PGWError):
    """The sequence would exceed the cache capacity (context length)."""

    code = ErrorCode.BAD_SHAPE


class KVCache:
    """Key/value cache for one sequence.

    Shapes per layer: ``(seq_len, num_kv_heads, head_dim)`` (keys stored *after* RoPE).

    Writes for a forward pass go to positions ``[length, length + T)`` in every layer, but
    :attr:`length` only moves when :meth:`advance` commits them. A forward pass that fails halfway
    therefore leaves the cache logically unchanged; its partial writes are overwritten next time.

    Storage grows geometrically up to ``max_len`` so a large context limit does not preallocate
    memory that a short request never uses.

    Args:
        num_layers, num_kv_heads, head_dim: From :class:`pgw.modelpack.ArchConfig`.
        max_len: Capacity in positions (raises :class:`ContextOverflowError` beyond it).
        dtype, device: Storage dtype/device.
        initial_len: Initial allocation (defaults to ``min(max_len, 256)``).
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_len: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
        *,
        initial_len: int | None = None,
    ):
        if min(num_layers, num_kv_heads, head_dim, max_len) <= 0:
            raise ConfigError("KVCache dimensions and max_len must be positive")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self.dtype = dtype
        self.device = torch.device(device)
        cap = min(max_len, initial_len if initial_len is not None else 256)
        self._k = torch.zeros((num_layers, max(cap, 1), num_kv_heads, head_dim), dtype=dtype, device=self.device)
        self._v = torch.zeros_like(self._k)
        self._len = 0
        self._hi = 0  # highest committed length since the last clear (positions still hold valid K/V)
        self._np: tuple[Any, Any, Any] | None = None  # (storage tensor, k numpy view, v numpy view)

    @property
    def length(self) -> int:
        """Number of committed positions."""
        return self._len

    @property
    def capacity(self) -> int:
        """Currently allocated positions."""
        return int(self._k.shape[1])

    @property
    def remaining(self) -> int:
        """Positions that can still be appended."""
        return self.max_len - self._len

    def reserve(self, total: int) -> None:
        """Ensure storage for ``total`` positions (``<= max_len``)."""
        if total > self.max_len:
            raise ContextOverflowError(
                f"sequence length {total} exceeds the context capacity {self.max_len}",
                details={"length": total, "max_len": self.max_len},
            )
        if total <= self.capacity:
            return
        new_cap = max(total, 2 * self.capacity)
        if new_cap + new_cap // 4 >= self.max_len:
            # close to the limit (e.g. a long prompt's pass with max_tokens to go): allocate the limit now, so
            # the first decode step does not copy the whole cache into a doubled buffer (2x peak memory)
            new_cap = self.max_len
        new_cap = min(self.max_len, new_cap)
        shape = (self.num_layers, new_cap, self.num_kv_heads, self.head_dim)
        k = torch.zeros(shape, dtype=self.dtype, device=self.device)
        v = torch.zeros_like(k)
        k[:, : self._len] = self._k[:, : self._len]
        v[:, : self._len] = self._v[:, : self._len]
        self._k, self._v = k, v

    def numpy_views(self) -> tuple[Any, Any]:
        """``(k, v)`` numpy views ``(layers, capacity, kvh, hd)`` of the storage (CPU only; the native float
        path writes a pass's keys and values into them; a bfloat16 cache as ``uint16`` bit patterns). Valid
        until :meth:`reserve` grows the storage."""
        hit = self._np
        if hit is None or hit[0] is not self._k:
            if self.dtype == torch.bfloat16:  # numpy has no bfloat16: the bit patterns as uint16
                hit = self._np = (self._k, self._k.view(torch.uint16).numpy(), self._v.view(torch.uint16).numpy())
            else:
                hit = self._np = (self._k, self._k.numpy(), self._v.numpy())
        return hit[1], hit[2]

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``(T, kvh, hd)`` keys/values for ``layer``; return full ``(length + T, kvh, hd)`` views.

        The position counter advances once per forward pass via :meth:`advance`, not per layer.
        """
        if not 0 <= layer < self.num_layers:
            raise ConfigError(f"layer {layer} out of range [0, {self.num_layers})")
        if k.shape != v.shape or k.ndim != 3 or k.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ConfigError(f"bad k/v shapes {tuple(k.shape)} {tuple(v.shape)}")
        t = int(k.shape[0])
        end = self._len + t
        self.reserve(end)
        self._k[layer, self._len : end] = k.to(self.dtype)
        self._v[layer, self._len : end] = v.to(self.dtype)
        return self._k[layer, :end], self._v[layer, :end]

    def layer_storage(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(k, v)`` views ``(capacity, kvh, hd)`` of one layer's whole storage (tree attention writes
        ancestors and node rows into it directly). Valid until :meth:`reserve` grows the storage."""
        if not 0 <= layer < self.num_layers:
            raise ConfigError(f"layer {layer} out of range [0, {self.num_layers})")
        return self._k[layer], self._v[layer]

    def keep_path(self, base: int, nodes: list[int], copies: int = 0) -> None:
        """Token-tree speculation: after a tree pass stored node ``i`` at ``base + i``, move the accepted
        root-to-leaf path ``nodes`` (increasing node indices) to ``base, base + 1, ...`` in every layer.
        The caller then sets the length to ``base + len(nodes)``. ``copies``: make exactly this many
        position copies (at least ``len(nodes) - 1``; the rest copy a position onto itself), so the work does
        not depend on how long the accepted path is."""
        prev = -1
        top = max(self._hi, self._len)
        for e, n in enumerate(nodes):
            n = int(n)
            if n < e or n <= prev or base + n >= top:
                raise ConfigError(f"keep_path: bad node {n} at depth {e}")
            prev = n
        total = max(int(copies), len(nodes) - 1)
        for e in range(1, total + 1):
            n = int(nodes[e]) if e < len(nodes) else min(e, top - 1 - base)
            self._k[:, base + e] = self._k[:, base + n]
            self._v[:, base + e] = self._v[:, base + n]
        stale = getattr(self, "_pgw_stale_kv", None)  # the hybrid fused schedule's stale KV cache follows this one
        if stale is not None and max(stale._hi, stale._len) > base:
            stale.keep_path(base, nodes, copies)

    def advance(self, tokens: int) -> None:
        """Commit ``tokens`` new positions after all layers appended."""
        if tokens < 0 or self._len + tokens > self.max_len:
            raise ContextOverflowError(f"cannot advance by {tokens} from {self._len} (max {self.max_len})")
        if self._len + tokens > self.capacity:
            raise ConfigError("advance() beyond written positions")
        self._len += tokens
        self._hi = max(self._hi, self._len)

    def set_length(self, length: int) -> None:
        """Move the committed length within positions written since the last :meth:`clear`.

        Speculative decoding verifies several drafted positions in one pass and then walks the
        committed length forward position by position while it accepts them.
        """
        if not 0 <= length <= self._hi:
            raise ConfigError(f"set_length {length} outside [0, {self._hi}]")
        self._len = length

    def truncate(self, length: int) -> None:
        """Drop positions ``>= length`` (used for stop-sequence rollback / prefix reuse)."""
        if not 0 <= length <= self._len:
            raise ConfigError(f"truncate length {length} outside [0, {self._len}]")
        self._len = length
        self._hi = length

    def rebind(self, length: int, max_len: int) -> None:
        """Keep the first ``length`` committed positions for a new request whose context limit is ``max_len``
        (conversation prefix reuse, :mod:`pgw.engine.prefix_cache`): positions ``>= length`` are dropped and
        the storage grows on demand up to the new limit."""
        if not 0 <= length <= self._len:
            raise ConfigError(f"rebind length {length} outside [0, {self._len}]")
        if max_len < length or max_len <= 0:
            raise ConfigError(f"rebind max_len {max_len} below the kept length {length}")
        self.truncate(length)
        self.max_len = int(max_len)

    def fork(self, max_len: int | None = None) -> KVCache:
        """A new cache holding a copy of this cache's committed positions (parallel answer branches,
        :mod:`pgw.engine.branches`): each branch continues from the shared prefix in its own storage, so no
        branch's rows ever change another's. ``max_len``: the copy's context limit (default: this one's)."""
        cap = int(self.max_len if max_len is None else max_len)
        if cap < self._len or cap <= 0:
            raise ConfigError(f"fork max_len {cap} below the committed length {self._len}")
        out = KVCache(self.num_layers, self.num_kv_heads, self.head_dim, cap, self.dtype, self.device,
                      initial_len=max(self._len, 1))
        out._k[:, : self._len] = self._k[:, : self._len]
        out._v[:, : self._len] = self._v[:, : self._len]
        out._len = out._hi = self._len
        return out

    def compact(self) -> None:
        """Shrink the storage to the committed positions (plus none): the old storage is zeroed first, so a
        cache kept between requests holds exactly its committed positions."""
        n = max(self._len, 1)
        if n >= self.capacity:
            return
        k = self._k[:, :n].clone()
        v = self._v[:, :n].clone()
        self._k.zero_()
        self._v.zero_()
        self._k, self._v = k, v
        self._np = None
        self._hi = self._len

    def clear(self) -> None:
        """Zero the storage (plaintext hygiene) and reset the length."""
        self._k.zero_()
        self._v.zero_()
        self._len = 0
        self._hi = 0

    def nbytes(self) -> int:
        """Memory allocated."""
        return int(self._k.numel() * self._k.element_size() * 2)


#: Elements per int8 block of the quantized KV cache (llama.cpp's q8_0 uses 32): one absmax scale per block.
KV_BLOCK = 32


def _block(hd: int) -> int:
    return KV_BLOCK if hd % KV_BLOCK == 0 else hd


def _quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(T, kvh, hd)`` as int8 in blocks of :data:`KV_BLOCK` values with one float32 absmax scale each
    (``(T, kvh, hd / block)``); llama.cpp's q8_0 rule (``scale = max|x| / 127``, round to nearest)."""
    t, h, d = (int(s) for s in x.shape)
    b = _block(d)
    xf = x.to(torch.float32).reshape(t, h, d // b, b)
    s = xf.abs().amax(dim=-1) / 127.0
    inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    q = torch.round(xf * inv[..., None]).clamp_(-127, 127).to(torch.int8)
    return q.reshape(t, h, d), s


class QuantKVCache(KVCache):
    """An int8 KV cache (opt-in ``kv_cache = "int8"``): keys (after RoPE) and values stored as int8 in blocks of 32
    values with one float32 scale each (llama.cpp's q8_0 layout), ``32 / 9`` = 3.56 times less memory than float32.

    **Not bit-exact**: attention reads the dequantized values (``q * scale``), so logits differ slightly from the
    exact cache's (the pinned reference; measured agreement in ``docs/sdk/memory.md``). Only the client's own
    plaintext attention changes: nothing the provider sees or the client checks (masks, ring arithmetic, Freivalds /
    range checks) depends on it.

    Same interface as :class:`KVCache` for the Python attention paths (:meth:`append` returns dequantized float32
    tensors); the native paths that write into the float storage (:meth:`numpy_views`, :meth:`layer_storage`) are
    refused, so the engine runs attention through :meth:`append` (no native decode driver, no token trees).
    """

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, max_len: int,
                 dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu", *,
                 initial_len: int | None = None):
        if min(num_layers, num_kv_heads, head_dim, max_len) <= 0:
            raise ConfigError("KVCache dimensions and max_len must be positive")
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_len = max_len
        self.dtype = torch.float32  # what attention reads
        self.device = torch.device(device)
        self._alloc(max(1, min(max_len, initial_len if initial_len is not None else 256)))
        self._len = 0
        self._hi = 0
        self._np = None

    def _alloc(self, cap: int) -> None:
        shape = (self.num_layers, cap, self.num_kv_heads, self.head_dim)
        self._k8 = torch.zeros(shape, dtype=torch.int8, device=self.device)
        self._v8 = torch.zeros_like(self._k8)
        self._ks = torch.zeros((*shape[:3], self.head_dim // _block(self.head_dim)), dtype=torch.float32,
                               device=self.device)
        self._vs = torch.zeros_like(self._ks)

    def _parts(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._k8, self._v8, self._ks, self._vs

    @property
    def capacity(self) -> int:
        return int(self._k8.shape[1])

    def reserve(self, total: int) -> None:
        if total > self.max_len:
            raise ContextOverflowError(
                f"sequence length {total} exceeds the context capacity {self.max_len}",
                details={"length": total, "max_len": self.max_len},
            )
        if total <= self.capacity:
            return
        new_cap = max(total, 2 * self.capacity)
        if new_cap + new_cap // 4 >= self.max_len:
            new_cap = self.max_len
        old = self._parts()
        self._alloc(min(self.max_len, new_cap))
        n = min(max(self._hi, self._len), int(old[0].shape[1]))
        for dst, src in zip(self._parts(), old, strict=True):
            dst[:, :n] = src[:, :n]

    def numpy_views(self) -> tuple[Any, Any]:
        raise ConfigError("an int8 KV cache has no float storage for the native attention paths")

    def layer_storage(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise ConfigError("an int8 KV cache does not support token-tree speculation")

    def keep_path(self, base: int, nodes: list[int], copies: int = 0) -> None:
        raise ConfigError("an int8 KV cache does not support token-tree speculation")

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer < self.num_layers:
            raise ConfigError(f"layer {layer} out of range [0, {self.num_layers})")
        if k.shape != v.shape or k.ndim != 3 or k.shape[1:] != (self.num_kv_heads, self.head_dim):
            raise ConfigError(f"bad k/v shapes {tuple(k.shape)} {tuple(v.shape)}")
        end = self._len + int(k.shape[0])
        self.reserve(end)
        self._k8[layer, self._len : end], self._ks[layer, self._len : end] = _quant_rows(k)
        self._v8[layer, self._len : end], self._vs[layer, self._len : end] = _quant_rows(v)
        return self._deq(self._k8[layer, :end], self._ks[layer, :end]), \
            self._deq(self._v8[layer, :end], self._vs[layer, :end])

    def _deq(self, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        t, h, d = (int(x) for x in q.shape)
        b = _block(d)
        return q.to(torch.float32).reshape(t, h, d // b, b).mul_(s[..., None]).reshape(t, h, d)

    def copy_prefix(self, length: int) -> QuantKVCache:
        """A new int8 cache with this cache's first ``length`` committed positions (the stored integers and scales,
        no second rounding)."""
        if not 0 <= length <= self._len:
            raise ConfigError(f"copy_prefix length {length} outside [0, {self._len}]")
        out = QuantKVCache(self.num_layers, self.num_kv_heads, self.head_dim, self.max_len, device=self.device,
                           initial_len=max(length, 1))
        for dst, src in zip(out._parts(), self._parts(), strict=True):
            dst[:, :length] = src[:, :length]
        out._len = out._hi = length
        return out

    def fork(self, max_len: int | None = None) -> QuantKVCache:
        cap = int(self.max_len if max_len is None else max_len)
        if cap < self._len or cap <= 0:
            raise ConfigError(f"fork max_len {cap} below the committed length {self._len}")
        out = self.copy_prefix(self._len)
        out.max_len = cap
        return out

    def compact(self) -> None:
        n = max(self._len, 1)
        if n >= self.capacity:
            return
        keep = [t[:, :n].clone() for t in self._parts()]
        for t in self._parts():
            t.zero_()
        self._k8, self._v8, self._ks, self._vs = keep
        self._hi = self._len

    def clear(self) -> None:
        for t in self._parts():
            t.zero_()
        self._len = 0
        self._hi = 0

    def nbytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self._parts()))
