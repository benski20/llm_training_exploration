"""Public fused2 weight tables: pack-time derivation shared by the provider service and the gateway engine.

The fused2 reference (``pgw.engine.fused2``; design in ``research/plans/fused2-two-trips-per-layer.md``) is a pinned
model built from public weights only: ``o`` and ``down`` are the pack's int8 linears (with optional residual-grid
multipliers ``hmul``), ``gate_up`` and ``qkv`` are int8 folds of the following RMSNorm gain into the weight. This
module holds that derivation (:class:`Fused2Weights`, :func:`migration_multipliers`, :class:`F2Linear`) with no
engine imports, so the compute service can derive its lane tables (``pgw.service.fused2_lane``) without importing
the gateway engine, exactly as the masked LM head's derivation lives in :mod:`pgw.modelpack.masked_head`.
``pgw.engine.fused2`` re-exports every name; the code moved unchanged, so the tables are bit-identical.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import hashlib
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from pgw.core.errors import ConfigError
from pgw.core.ring import quantize_weight_rows
from pgw.core.types import LinearId, LinearKind
from pgw.modelpack.table_cache import kept

__all__ = ["F2Linear", "Fused2Weights", "hf_float_linears", "migration_multipliers", "select_gateway_columns"]

#: Relative margin on the float64 spectral norm (SVD backward error is ~n * 2^-52 relative).
_SIGMA_MARGIN = 1.0 + 1e-6

# ---- spectral norms: precomputed tables ----------------------------------------------------------------
# The spectral norms (``sigma``) are public numbers of public weights, used only as upper bounds in the Z check.
# Computing them takes full float64 SVDs of every matrix: ~25 CPU-minutes and several GB at 7B on a client.
# A table computed once (:func:`record_sigmas`) and shipped with the library (:func:`find_sigma_table`) replaces
# them; a key the table lacks is computed as before.
_SIGMA_TABLE: contextvars.ContextVar[Mapping[str, float] | None] = contextvars.ContextVar(
    "pgw_sigma_table", default=None)
_SIGMA_RECORD: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "pgw_sigma_record", default=None)
#: Packaged tables: ``sigmas/<name>.json`` next to this module.
SIGMA_DIR = os.path.join(os.path.dirname(__file__), "sigmas")


def _spectral(key: str, w64: torch.Tensor | Callable[[], torch.Tensor]) -> float:
    tab = _SIGMA_TABLE.get()
    if tab is not None and key in tab:
        return float(tab[key])
    if callable(w64):  # the float64 matrix, built only when no table has the value
        w64 = w64()
    v = float(torch.linalg.matrix_norm(w64, ord=2)) * _SIGMA_MARGIN
    rec = _SIGMA_RECORD.get()
    if rec is not None:
        rec[key] = v
    return v


@contextlib.contextmanager
def use_sigmas(table: Mapping[str, float] | None) -> Iterator[None]:
    """Derivations inside take ``sigma`` values from ``table`` (keys :func:`_make_linear` / :func:`_sigma_rows`)."""
    tok = _SIGMA_TABLE.set(table)
    try:
        yield
    finally:
        _SIGMA_TABLE.reset(tok)


@contextlib.contextmanager
def record_sigmas() -> Iterator[dict[str, float]]:
    """Collect every ``sigma`` computed inside (to write a table with :func:`sigma_table_doc`)."""
    out: dict[str, float] = {}
    tok = _SIGMA_RECORD.set(out)
    try:
        yield out
    finally:
        _SIGMA_RECORD.reset(tok)


def sigma_table_name(base_fingerprint: str, variant_fingerprint: str | None, *, bits: int, head: bool) -> str:
    v = (variant_fingerprint or "base")[:16]
    return f"{str(base_fingerprint)[:16]}-{v}-b{int(bits)}-{'head' if head else 'nohead'}"


def sigma_table_doc(sigmas: Mapping[str, float], *, base_fingerprint: str, variant_fingerprint: str | None,
                    bits: int, head: bool) -> dict[str, Any]:
    return {"format": "pgw-sigmas-v1", "base_fingerprint": str(base_fingerprint),
            "variant_fingerprint": variant_fingerprint, "bits": int(bits), "head": bool(head),
            "margin": _SIGMA_MARGIN, "sigmas": {k: float(v) for k, v in sorted(sigmas.items())}}


def find_sigma_table(base_fingerprint: str, variant_fingerprint: str | None, *, bits: int, head: bool,
                     directory: str | None = None) -> dict[str, float] | None:
    """The packaged table for this derivation, or None. A file whose header names another derivation is ignored."""
    path = os.path.join(directory or SIGMA_DIR, sigma_table_name(base_fingerprint, variant_fingerprint, bits=bits,
                                                                 head=head) + ".json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    if (doc.get("format") != "pgw-sigmas-v1" or doc.get("base_fingerprint") != str(base_fingerprint)
            or doc.get("variant_fingerprint") != variant_fingerprint or int(doc.get("bits", -1)) != int(bits)
            or bool(doc.get("head")) != bool(head)):
        return None
    sig = doc.get("sigmas") or {}
    if not all(isinstance(v, (int, float)) and v > 0 for v in sig.values()):
        return None
    return {str(k): float(v) for k, v in sig.items()}

# ---- public weights ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class F2Linear:
    """One public int8 linear of the fused2 reference.

    Attributes:
        key: Name, e.g. ``"3.o"``, ``"3.gate_up/f2"`` (folded), ``"4.qkv/f2"``.
        w8: int8 ``(m, n)``.
        scale: float64 ``(m,)`` row scales (the float32 scales widened).
        bias: float64 ``(m,)`` or None.
        wnorm: ``max_i ||w8_i||_2`` (``max_i hmul_i ||w8_i||_2`` with ``hmul``).
        sigma: Upper bound on the spectral norm of ``w8`` (of ``diag(hmul) w8`` with ``hmul``; 0 when
            not needed).
        hmul: Residual-grid multipliers of a trip's first linear (o, down; int64 ``(m,)``) or None. The
            provider returns ``H = R + hmul * (w8 x)``, so the residual lives on the finer grid
            ``scale / hmul`` (:attr:`grid`): a per-channel migration of the next RMSNorm gain out of the
            folded weight into the residual's fixed-point grid (see :func:`calibrate_fused2`).
        sigma_in: On a folded linear with gateway columns: upper bound on the spectral norm of the
            previous first linear's ``diag(hmul) w8`` restricted to the provider's (non-gateway) channels,
            for the tighter bound ``|Z| <= wnorm (||R_keep|| + sigma_in ||aq||)`` (0: not set).
        gcols: Gateway columns of a folded linear (int64 ``(g,)``, sorted) or None. ``w8`` is zero on
            them (the provider's product skips them); the gateway adds ``gw @ H[:, gcols]`` itself from
            the verified ``H`` it gets back in the same trip (see :func:`gateway_product`).
        gw: int64 ``(m, g)`` integer weights of the gateway columns (``gbits``-bit, per-row scales).
        gscale: float64 ``(m,)`` row scales of ``gw``.
        gbits: Bits of ``gw`` (0 without gateway columns).
    """

    key: str
    w8: torch.Tensor
    scale: torch.Tensor
    bias: torch.Tensor | None
    wnorm: float
    sigma: float = 0.0
    gcols: torch.Tensor | None = None
    gw: torch.Tensor | None = None
    gscale: torch.Tensor | None = None
    gbits: int = 0
    hmul: torch.Tensor | None = None
    sigma_in: float = 0.0

    @property
    def grid(self) -> torch.Tensor:
        """float64 ``(m,)`` residual grid of a first linear's output channels: ``scale / hmul``."""
        return self.scale if self.hmul is None else self.scale / self.hmul.to(torch.float64)

    @property
    def keep(self) -> torch.Tensor | None:
        """bool ``(n,)`` mask of the provider's input columns of a split fold (None: all)."""
        if self.gcols is None:
            return None
        k = torch.ones(self.n, dtype=torch.bool)
        k[self.gcols] = False
        return k

    @property
    def w8t(self) -> torch.Tensor:
        """``(n, m)`` view of ``w8`` (the exact digit product reads ``w8`` itself)."""
        return self.w8.t()

    @property
    def m(self) -> int:
        return int(self.w8.shape[0])

    @property
    def n(self) -> int:
        return int(self.w8.shape[1])


#: Elements per row block of the derivations' float64 temporaries (128 MB each, whatever the matrix size: a 7B head
#: or gate_up never gets a whole-matrix float64 copy). Every row's values depend only on that row, so the blocked
#: derivations are bit-identical to whole-matrix ones (tests/modelpack/test_table_cache.py).
_BLOCK_ELEMS = 1 << 24


def _row_step(n: int) -> int:
    return max(1, _BLOCK_ELEMS // max(1, int(n)))


class RowSource:
    """A float64 ``(m, n)`` matrix produced one row block at a time (``rows(a, b)``: rows ``a:b``, float64)."""

    def __init__(self, m: int, n: int, rows: Callable[[int, int], torch.Tensor]):
        self.m, self.n, self._rows = int(m), int(n), rows

    @property
    def shape(self) -> tuple[int, int]:
        return self.m, self.n

    def rows(self, a: int, b: int) -> torch.Tensor:
        return self._rows(a, b)

    def full(self) -> torch.Tensor:
        return self._rows(0, self.m)

    def map(self, fn: Callable[[torch.Tensor], torch.Tensor], n: int | None = None) -> RowSource:
        """Row-wise ``fn`` (each block of rows on its own)."""
        return RowSource(self.m, self.n if n is None else n, lambda a, b: fn(self._rows(a, b)))

    @staticmethod
    def of(w: torch.Tensor | RowSource) -> RowSource:
        """A tensor (any float dtype, e.g. a memory-mapped bfloat16 head: each block widened to float64 exactly)."""
        if isinstance(w, RowSource):
            return w
        return RowSource(int(w.shape[0]), int(w.shape[1]), lambda a, b: w[a:b].to(torch.float64))

    @staticmethod
    def hcat(*parts: RowSource) -> RowSource:
        """``torch.cat([p.full() ...], dim=1)`` row block by row block."""
        return RowSource(parts[0].m, sum(p.n for p in parts),
                         lambda a, b: torch.cat([p.rows(a, b) for p in parts], dim=1))


def quantize_rows_blocked(w: torch.Tensor | RowSource) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`quantize_weight_rows` in row blocks (bit-identical: per-row max, division and rounding)."""
    src = RowSource.of(w)
    m, n = src.shape
    if m == 0:
        return quantize_weight_rows(src.full())
    w8 = torch.empty((m, n), dtype=torch.int8)
    sw = torch.empty(m, dtype=torch.float32)
    step = _row_step(n)
    for a in range(0, m, step):
        b = min(m, a + step)
        w8[a:b], sw[a:b] = quantize_weight_rows(src.rows(a, b))
    return w8, sw


def _make_linear(key: str, w8: torch.Tensor, sw: torch.Tensor, bias: torch.Tensor | None,
                 sigma: bool = False, hmul: torch.Tensor | None = None) -> F2Linear:
    w8 = w8.to(torch.int8).contiguous()
    if hmul is not None:
        hmul = torch.as_tensor(hmul, dtype=torch.int64).contiguous()
        if hmul.shape != (w8.shape[0],) or int(hmul.min()) < 1 or int(hmul.max()) >= 1 << 20:
            raise ConfigError(f"fused2 {key}: multipliers must be integers in [1, 2^20), one per row")
        if int(hmul.max()) == 1:
            hmul = None
    hm = hmul

    def w64_rows(a: int, b: int) -> torch.Tensor:
        w64 = w8[a:b].to(torch.float64)
        return w64 if hm is None else w64 * hm[a:b].to(torch.float64)[:, None]

    m = int(w8.shape[0])
    if m == 0 or int(w8.shape[1]) == 0:
        wnorm = float(w64_rows(0, m).pow(2).sum(dim=1).sqrt().max())
    else:  # per-row sums in row blocks (each row's float64 sum is the same in any block)
        step = _row_step(int(w8.shape[1]))
        wnorm = max(float(w64_rows(a, min(m, a + step)).pow(2).sum(dim=1).sqrt().max()) for a in range(0, m, step))
    sig = _spectral(key, lambda: w64_rows(0, m)) if sigma else 0.0
    return F2Linear(key, w8, sw.to(torch.float32).to(torch.float64), None if bias is None
                    else bias.to(torch.float32).to(torch.float64), wnorm, sig, hmul=hmul)


def _sigma_rows(lin: F2Linear, keep: torch.Tensor) -> float:
    """Spectral norm bound of ``diag(hmul) w8`` restricted to the rows in ``keep``."""
    k = torch.as_tensor(keep)
    key = f"{lin.key}#rows:{hashlib.sha256(k.to(torch.int64).numpy().tobytes()).hexdigest()[:16]}"
    tab = _SIGMA_TABLE.get()
    if tab is not None and key in tab:
        return float(tab[key])
    w64 = lin.w8.to(torch.float64)
    if lin.hmul is not None:
        w64 = w64 * lin.hmul.to(torch.float64)[:, None]
    return _spectral(key, w64[keep])


def _quantize_rows_bits(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row absmax quantization of float64 ``w`` to signed ``bits``-bit integers (int64, float32 scales
    widened to float64), the same rule as :func:`quantize_weight_rows` with ``qmax = 2^(bits-1) - 1``."""
    qmax = (1 << (bits - 1)) - 1
    amax = w.abs().amax(dim=1)
    sw = torch.where(amax > 0, amax / qmax, torch.ones_like(amax)).to(torch.float32).to(torch.float64)
    q = torch.round(w / sw[:, None]).clamp_(-qmax, qmax).to(torch.int64)
    return q, sw


def _fold(key: str, w: torch.Tensor | RowSource, d: torch.Tensor, bias: torch.Tensor | None,
          gcols: torch.Tensor | None = None, gbits: int = 16) -> F2Linear:
    """int8 per-row quantization of ``w diag(d)`` (float64 product, then :func:`quantize_weight_rows`; in row
    blocks: ``w`` may be a :class:`RowSource` and is never widened whole).

    With ``gcols`` those columns are cut out of the int8 matrix before its row scales are taken (they are
    zero in ``w8``) and quantized on their own, per row, to ``gbits``-bit integers for the gateway.
    """
    d64 = d.to(torch.float64)
    src = RowSource.of(w).map(lambda r: r * d64[None, :])
    if gcols is None or not len(gcols):
        w8, sw = quantize_rows_blocked(src)
        return _make_linear(key, w8, sw, bias)
    wf = src.full()
    gcols = torch.as_tensor(gcols, dtype=torch.int64).unique(sorted=True)  # type: ignore[no-untyped-call]
    main = wf.clone()
    main[:, gcols] = 0.0
    w8, sw = quantize_weight_rows(main)
    gw, gs = _quantize_rows_bits(wf[:, gcols], gbits)
    lin = _make_linear(key, w8, sw, bias)
    return F2Linear(lin.key, lin.w8, lin.scale, lin.bias, lin.wnorm, lin.sigma, gcols, gw.contiguous(), gs, gbits)


def select_gateway_columns(w: torch.Tensor, g: torch.Tensor, count: int) -> torch.Tensor:
    """Pack-time choice of a folded linear's gateway columns, from public weights only.

    The ``count`` columns with the largest absmax of ``w diag(g)`` (``g`` the RMSNorm gain): the columns
    that set the int8 row scales of the folded matrix (Qwen's gain outliers) and so coarsen all others.
    """
    if count <= 0:
        return torch.zeros(0, dtype=torch.int64)
    score = (w.to(torch.float64).abs() * g.to(torch.float64).abs()[None, :]).amax(dim=0)
    return score.topk(min(count, int(score.numel()))).indices.sort().values


def dequantized_rows(lw: Any) -> RowSource:
    """``w8 * scale[:, None]`` in float64 of a pack linear, row block by row block (the memory-mapped ``w8``)."""
    w8, sc = lw.w8, lw.scale
    return RowSource(int(w8.shape[0]), int(w8.shape[1]),
                     lambda a, b: w8[a:b].to(torch.float64) * sc[a:b].to(torch.float64)[:, None])


def plain_head(pack: Any) -> torch.Tensor:
    """The pack's float LM head (``embed_tokens`` when tied) as stored: the memory-mapped tensor (bfloat16 /
    float16 / float32; every value widens to float64 exactly, as through ``load_plain``'s float32), so a
    derivation never makes a float32 copy of the whole head. Packs without raw tensors: ``load_plain``."""
    from pgw.modelpack.loader import ModelPack

    a = pack.arch
    name = "embed_tokens" if getattr(a, "tie_word_embeddings", False) else "lm_head"
    if isinstance(pack, ModelPack) and name in pack.manifest.tensors:  # (wrappers keep their own load_plain)
        t = pack.load_tensor(name)
        if t.dtype in (torch.bfloat16, torch.float16, torch.float32):
            return t
    return cast(torch.Tensor, pack.load_plain(name, dtype=torch.float32))


class _LazyFloat(Mapping[str, torch.Tensor]):
    def __init__(self, keys: list[str], load: Any):
        self._keys, self._load = keys, load

    def __getitem__(self, key: str) -> torch.Tensor:
        if key not in self._keys:
            raise KeyError(key)
        return cast(torch.Tensor, self._load(key))

    def __iter__(self) -> Any:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


def hf_float_linears(state_dict: Mapping[str, torch.Tensor] | Any, arch: Any) -> Mapping[str, torch.Tensor]:
    """Float weights of the folded linears (qkv and gate_up of every layer) from an HF state dict.

    ``state_dict`` is a mapping or a safetensors file path; either way each linear is materialized only
    when :class:`Fused2Weights` asks for it (low memory)."""
    from pgw.modelpack.arch import hf_linear_parts

    if not isinstance(state_dict, Mapping):
        from pathlib import Path

        from safetensors import safe_open

        root = Path(state_dict)
        files = sorted(root.glob("*.safetensors")) if root.is_dir() else [root]  # a file, or a sharded dir
        where: dict[str, str] = {}
        for fp in files:
            with safe_open(str(fp), framework="pt") as f:
                where.update({k: str(fp) for k in f.keys()})

        def get(name: str) -> torch.Tensor:
            with safe_open(where[name], framework="pt") as f:
                return cast(torch.Tensor, f.get_tensor(name))
    else:
        def get(name: str) -> torch.Tensor:
            return state_dict[name]

    kinds = (LinearKind.QKV, LinearKind.GATE_UP)
    keys = [f"{layer}.{kind.value}" for layer in range(arch.num_layers) for kind in kinds]

    def load(key: str) -> torch.Tensor:
        layer, kind = key.split(".")
        parts = hf_linear_parts(arch.arch, int(layer), LinearKind(kind))
        return torch.cat([get(wn).detach().float() for _, wn, _ in parts], dim=0)

    return _LazyFloat(keys, load)


class Fused2Weights:
    """Public weights of the fused2 reference, derived from a pack (pack time; no secret).

    ``o`` and ``down`` are the pack's int8 linears unchanged. ``gu[l]`` folds ``post_attn_norm[l] *
    sw_o[l]`` into gate_up; ``qkv[l]`` folds ``input_norm[l] * sw_down[l-1]`` (``input_norm[0]`` for layer
    0) into qkv. ``float_linears`` (from :func:`hf_float_linears`) folds the original float weights;
    without it the pack's dequantized int8 weights are folded (a second rounding; measured slightly worse).

    ``gateway_columns`` (default 0: none, the original reference) splits the fold: per folded linear,
    that many columns (chosen by :func:`select_gateway_columns`, or an explicit ``{key: columns}``
    mapping with keys like ``"3.gate_up/f2"``) are taken out of the provider's int8 matrix and multiplied
    by the gateway itself, as ``gateway_bits``-bit integers, with the verified ``H`` of the same trip.
    Trips, wire bytes and masks are unchanged; the gateway does ``m * g`` extra integer MACs per row.

    ``multipliers`` (``{"3.o": hmul, "3.down": hmul}``, int ``>= 1``; default none) puts the residual of
    the trips started by that first linear on the finer grid ``sw / hmul`` (see :attr:`F2Linear.hmul`);
    the following fold then uses ``g * sw / hmul``. :func:`calibrate_fused2` chooses both maps. The last
    layer's down (a single trip) takes no multipliers.

    ``sigma=False`` skips the spectral-norm bounds ``sigma`` of the trips' first linears (one dense SVD per ``o`` and
    ``down``: about 27 s each at Qwen2.5-32B widths on a 4-vCPU box, the whole derivation's cost) and leaves them 0.
    Only the gateway's quantization (and the plaintext reference) reads ``sigma``; the provider's pair op, the
    lane fingerprint (``w8`` and ``hmul``) and the mask factory do not, so they derive their tables without it.
    """

    def __init__(self, pack: Any, float_linears: Mapping[str, torch.Tensor] | None = None, *,
                 gateway_columns: int | Mapping[str, Sequence[int]] = 0, gateway_bits: int = 16,
                 multipliers: Mapping[str, Any] | None = None, sigma: bool = True,
                 head: bool = False, float_head: torch.Tensor | None = None):
        a = pack.arch
        self.num_layers = int(a.num_layers)
        self.fingerprint = str(getattr(pack, "fingerprint", ""))
        self.folded_from = "float" if float_linears is not None else "int8"
        if not 2 <= int(gateway_bits) <= 32:
            raise ConfigError("gateway_bits must be in [2, 32]")
        self.gateway_bits = int(gateway_bits)
        self.gateway_columns = gateway_columns if isinstance(gateway_columns, int) else dict(gateway_columns)
        mults = dict(multipliers or {})
        if f"{self.num_layers - 1}.down" in mults and not head:
            raise ConfigError("fused2: the last layer's down (a single trip) takes no multipliers")
        self.migrated = bool(mults)
        self.o: list[F2Linear] = []
        self.down: list[F2Linear] = []
        self.gu: list[F2Linear] = []
        self.qkv: list[F2Linear] = []
        #: The LM head folded into the last trip (``head=True``, opt-in): ``int8(W_head diag(g_final * grid))``
        #: with ``g_final`` the final RMSNorm gain and ``grid`` the last down's residual grid; None by default.
        self.head: F2Linear | None = None
        g_in = [pack.load_plain(f"layers.{i}.input_norm", dtype=torch.float32) for i in range(self.num_layers)]
        g_post = [pack.load_plain(f"layers.{i}.post_attn_norm", dtype=torch.float32) for i in range(self.num_layers)]

        def lin(layer: int, kind: LinearKind) -> Any:
            return pack.load_linear(LinearId(layer, kind), device="cpu")

        def float_w(layer: int, kind: LinearKind) -> torch.Tensor | RowSource:
            if float_linears is not None:
                return float_linears[f"{layer}.{kind.value}"]
            return dequantized_rows(lin(layer, kind))

        for i in range(self.num_layers):
            lo, ld = lin(i, LinearKind.O), lin(i, LinearKind.DOWN)
            self.o.append(kept(_make_linear(f"{i}.o", lo.w8, lo.scale, lo.bias, sigma=sigma,
                                            hmul=mults.get(f"{i}.o"))))
            self.down.append(kept(_make_linear(f"{i}.down", ld.w8, ld.scale, ld.bias, sigma=sigma,
                                               hmul=mults.get(f"{i}.down"))))
        def cols(key: str, wf: torch.Tensor | RowSource, g: torch.Tensor) -> torch.Tensor | None:
            gc = self.gateway_columns
            if isinstance(gc, int):
                return select_gateway_columns(RowSource.of(wf).full(), g, gc) if gc > 0 else None
            sel = gc.get(key)
            return None if sel is None else torch.as_tensor(list(sel), dtype=torch.int64)

        for i in range(self.num_layers):
            lq, lg = lin(i, LinearKind.QKV), lin(i, LinearKind.GATE_UP)
            c_in = g_in[i].to(torch.float64) * (self.down[i - 1].grid if i else 1.0)
            wq = float_w(i, LinearKind.QKV)
            key = f"{i}.qkv/f2"
            self.qkv.append(kept(_fold(key, wq, c_in, lq.bias, cols(key, wq, g_in[i]), self.gateway_bits)))
            del wq
            c_post = g_post[i].to(torch.float64) * self.o[i].grid
            wg = float_w(i, LinearKind.GATE_UP)
            key = f"{i}.gate_up/f2"
            self.gu.append(kept(_fold(key, wg, c_post, lg.bias, cols(key, wg, g_post[i]), self.gateway_bits)))
            del wg
        if head:
            # the head as the second stage of the last trip (down + head): the final norm folded like the
            # layers' norms. Float source: ``float_head`` (the checkpoint's head; the tied embedding when tied),
            # else the pack's plain head (``lm_head``, or ``embed_tokens`` when tied).
            head_src: torch.Tensor = float_head if float_head is not None else plain_head(pack)
            g_fin = pack.load_plain("final_norm", dtype=torch.float32).to(torch.float64)
            nl = self.num_layers
            self.head = kept(_fold(f"{nl}.lm_head/f2", head_src, g_fin * self.down[nl - 1].grid, None))
        # tighter Z bounds for split folds: only the provider's channels of H enter Z
        for i in range(self.num_layers):
            pairs = [(self.o[i], self.gu, i)] + ([(self.down[i], self.qkv, i + 1)] if i + 1 < self.num_layers else [])
            for l1, folds, j in pairs:
                keep = folds[j].keep
                if keep is not None:
                    folds[j] = dataclasses.replace(folds[j], sigma_in=_sigma_rows(l1, keep))

    _META = ("num_layers", "fingerprint", "folded_from", "gateway_bits", "migrated")

    def save(self, path: str | os.PathLike[str], *, provider_only: bool = False) -> None:
        """Write the public weights (tensors and numbers only; ``torch.load(weights_only=True)`` reads it).

        ``provider_only``: just what the provider's pair op needs (``w8`` and ``hmul`` per key).
        """
        def one(lin: F2Linear) -> dict[str, Any]:
            if provider_only:
                return {"key": lin.key, "w8": lin.w8, "hmul": lin.hmul}
            return {f.name: getattr(lin, f.name) for f in dataclasses.fields(F2Linear)}

        blob: dict[str, Any] = {name: getattr(self, name) for name in self._META}
        blob["provider_only"] = provider_only
        for part in ("qkv", "o", "gu", "down"):
            blob[part] = [one(lin) for lin in getattr(self, part)]
        if self.head is not None:
            blob["head"] = one(self.head)
        torch.save(blob, os.fspath(path))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Fused2Weights:
        """Read :meth:`save`'s file. A provider-only file has ``w8`` / ``hmul`` and zero scales and norms
        (enough for :class:`Fused2Provider`, not for a gateway)."""
        blob = torch.load(os.fspath(path), weights_only=True)
        self = cls.__new__(cls)
        for name in cls._META:
            setattr(self, name, blob[name])
        self.gateway_columns = 0
        for part in ("qkv", "o", "gu", "down"):
            lins = []
            for d in blob[part]:
                if blob.get("provider_only"):
                    m = int(d["w8"].shape[0])
                    d = {"key": d["key"], "w8": d["w8"], "hmul": d["hmul"],
                         "scale": torch.zeros(m, dtype=torch.float64), "bias": None, "wnorm": 0.0}
                lins.append(F2Linear(**d))
            setattr(self, part, lins)
        self.head = None
        hd = blob.get("head")
        if hd is not None:
            if blob.get("provider_only"):
                m = int(hd["w8"].shape[0])
                hd = {"key": hd["key"], "w8": hd["w8"], "hmul": hd["hmul"],
                      "scale": torch.zeros(m, dtype=torch.float64), "bias": None, "wnorm": 0.0}
            self.head = F2Linear(**hd)
        return self

    def linears(self) -> list[F2Linear]:
        out: list[F2Linear] = []
        for i in range(self.num_layers):
            out += [self.qkv[i], self.o[i], self.gu[i], self.down[i]]
        return out

    def all_linears(self) -> list[F2Linear]:
        """:meth:`linears` plus the folded head (``head=True``), last."""
        return self.linears() + ([self.head] if self.head is not None else [])

    def gateway_cost(self) -> dict[str, int]:
        """Gateway side of the split fold: columns, public weight bytes it holds, integer MACs per token."""
        gws = [(lin.gw, lin.gbits) for lin in self.qkv + self.gu if lin.gw is not None]
        return {
            "columns": sum(int(gw.shape[1]) for gw, _ in gws),
            "weight_bytes": sum(int(gw.numel()) * ((gbits + 7) // 8) for gw, gbits in gws),
            "macs_per_token": sum(int(gw.numel()) for gw, _ in gws),
        }


def migration_multipliers(pack: Any, bits: int = 8, *, sw: Mapping[str, torch.Tensor] | None = None,
                          head: bool = False) -> dict[str, torch.Tensor]:
    """Pure pack-time migration (no calibration data, no gateway columns): public integer multipliers.

    Per trip's first linear ``l1`` (every ``o``, every ``down`` but the last) and the gain ``g`` of the norm
    folded after it, with ``c_j = |g_j| * sw1_j`` and ``kappa = max_j c_j / 2^bits``:
    ``hmul_j = max(1, floor(c_j / kappa))``. The folded matrix then sees column scales ``c_j / hmul_j`` within
    a factor 2 of each other above ``kappa`` (its per-row int8 grid is as fine as today's int8 weights for
    those columns), and the residual of the trip lives on the ``bits``-finer grid ``sw1 / hmul``. Costs about
    ``bits`` more bits in ``H`` and ``Z`` (Qwen2.5-0.5B, 8 bits: ``|H|`` 41.5, ``|Z|`` 48.6 bits; ring K56C53).
    """
    nl = int(pack.arch.num_layers)
    out: dict[str, torch.Tensor] = {}
    for i in range(nl):
        pairs = [(LinearId(i, LinearKind.O), f"layers.{i}.post_attn_norm")]
        if i + 1 < nl:
            pairs.append((LinearId(i, LinearKind.DOWN), f"layers.{i + 1}.input_norm"))
        elif head:  # the last down starts the head trip (down + head, opt-in): its gain is the final norm's
            pairs.append((LinearId(i, LinearKind.DOWN), "final_norm"))
        for lid, gname in pairs:
            g = pack.load_plain(gname, dtype=torch.float32).to(torch.float64).abs()
            key = f"{i}.{'o' if lid.kind == LinearKind.O else 'down'}"
            s1 = (sw[key] if sw is not None else pack.load_linear(lid, device="cpu").scale).to(torch.float32)
            c = g * s1.to(torch.float64)
            kappa = float(c.max()) / 2.0 ** bits
            out[key] = (torch.floor(c / kappa).clamp(min=1.0) if kappa > 0 else torch.ones_like(c)).to(torch.int64)
    return out


# ---- shared, memory-mapped tables (pgw.modelpack.table_cache) -----------------------------------------------
def sigma_source(sigma: bool) -> bool | str:
    """The table cache's ``sigma`` argument: False, or where the bounds come from (the active packaged table, by
    its SHA-256, or ``"computed"``)."""
    if not sigma:
        return False
    tab = _SIGMA_TABLE.get()
    if tab is None:
        return "computed"
    return "table:" + hashlib.sha256(json.dumps(dict(sorted(tab.items()))).encode()).hexdigest()


def _tensor_key(t: Any) -> str:
    x = torch.as_tensor(t).detach().contiguous()
    return f"{x.dtype}{list(x.shape)}:" + hashlib.sha256(x.numpy().tobytes()).hexdigest()


def derivation_code_digest() -> str:
    """SHA-256 of the derivation code (another release derives its tables again)."""
    import sys

    from pgw.core import ring
    from pgw.modelpack import table_cache

    return table_cache.source_digest(sys.modules[__name__], ring, table_cache)


def derive_fused2_weights(pack: Any, *, multipliers: Mapping[str, Any] | None = None, sigma: bool = True,
                          head: bool = False, cache_dir: str | os.PathLike[str] | None = None) -> Fused2Weights:
    """``Fused2Weights(pack, None, multipliers=..., sigma=..., head=...)``; with ``cache_dir`` derived once there and
    memory-mapped by every process (:func:`pgw.modelpack.table_cache.cached_tables`; the same tensors)."""
    from pgw.modelpack.table_cache import cached_tables

    def build() -> Fused2Weights:
        return Fused2Weights(pack, None, multipliers=multipliers, sigma=sigma, head=head)

    if cache_dir is None:
        return build()
    key = {"kind": "fused2", "base": str(getattr(pack, "fingerprint", "")), "head": bool(head),
           "multipliers": {k: _tensor_key(v) for k, v in sorted((multipliers or {}).items())},
           "code": derivation_code_digest()}
    return cast(Fused2Weights, cached_tables(cache_dir, key, Fused2Weights, build, sigma=sigma_source(sigma)))
