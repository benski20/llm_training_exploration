"""Parallel attention + MLP blocks with the RMSNorm fusion: ONE provider trip per layer (prototype, default off).

A parallel block (GPT-J / GPT-NeoX / PaLM / Falcon style) is ``h' = h + o(attn(n1(h))) + down(silu(gate) * up)``
with ``[gate | up] = gate_up(n2(h))``: attention and MLP read the same residual. With the fused2 machinery
(:mod:`pgw.engine.fused2`) a whole layer is one pair trip:

* stage 1 (first linear): ``H = R + hmul * (W1_8 x)`` with ``W1 = [W_o | W_down]`` (one int8 matrix, per-row scales over
  both parts) and ``x = quant([a_attn | m])`` (one per-row activation scale): the residual delta of the layer, added
  on the provider in the ring, exactly as fused2 adds ``W_o a``;
* stage 2: ``Z = W2'_8 H`` with ``W2' = [W_qkv diag(g1 * grid) ; W_gate_up diag(g2 * grid)]`` (the next layer's two
  norm gains folded, rows stacked; per-row int8 as two separate folds would be);
* the client computes ``rms(h')`` from the verified ``H``, scales ``Z``, runs RoPE + softmax attention and SiLU,
  quantizes ``[a | m]`` of the next layer and sends the next trip.

Trips per pass: layer 0's ``[qkv | gate_up]`` (one single trip on the quantized embedding), then one pair per layer;
the last layer's trip is ``W1`` alone, or with :attr:`ParallelFusedSchedule.head_fold` the folded LM head as its
second stage: **L + 1** trips with the head on the provider (standard sequential layers: 4L + 1; fused2: 2L + 1).

Exactness, masks, privacy and integrity are fused2's (same trip kinds, the same :class:`Fused2MaskedBackend`): the
provider gets ``(R + v - hmul * W1 r_x, x + r_x)``, uniform for any data, each mask row once; the corrections ``W1 r_x``
and ``W2' v`` are two single-stage products (no product chain), with ``sum(in) = d + I`` input and ``d + (qkv + 2I)``
output elements per layer and slot: the same element counts as one standard slot of the four linears; every returned
value (``H``, ``Z``, the head's logits) passes the range check and the ``F_(2^61-1)`` Freivalds check before use.

Scope of this prototype: the engine reads a Qwen2 / Llama pack **as if** it were a parallel-block model (a different
model: the outputs are not the sequential checkpoint's; only exactness, trips, privacy and integrity are meaningful on
such a pack). A real parallel-block checkpoint (Pythia / GPT-NeoX: LayerNorm, GELU, partial rotary, biases) needs its
architecture in :mod:`pgw.engine.model` first; LayerNorm folds the same way (``LN(x) = g * C x / std + b`` with the
centering matrix ``C``, linear: ``W diag(g) C`` is folded, ``W b`` joins the bias, ``std`` comes from ``H``). See
``research/reviews/consumer-round-trips.md``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from pgw.core.errors import ConfigError
from pgw.core.ring import RingParams, quantize_weight_rows
from pgw.core.types import LinearId, LinearKind
from pgw.engine.backends import LinearCall
from pgw.engine.fused2 import (
    FUSED2_META,
    F2Linear,
    Fused2FoldedHead,
    Fused2Schedule,
    Fused2Trip,
    normed_output,
    quantize_pair,
    quantize_single,
    residual_from,
    rinv_rows,
)
from pgw.modelpack.fused2_weights import (
    RowSource,
    _fold,
    _make_linear,
    dequantized_rows,
    plain_head,
    quantize_rows_blocked,
)
from pgw.modelpack.table_cache import kept

__all__ = ["HybridFusedSchedule", "HybridWeights", "ParallelFusedSchedule", "ParallelWeights", "enable_fused_hybrid",
           "enable_fused_parallel", "hybrid_float_reference", "parallel_float_reference"]


def _float_linear(pack: Any, layer: int, kind: LinearKind) -> tuple[torch.Tensor, torch.Tensor | None]:
    lw = pack.load_linear(LinearId(layer, kind), device="cpu")
    return lw.w8.to(torch.float64) * lw.scale.to(torch.float64)[:, None], lw.bias


class ParallelWeights:
    """Public tables of the parallel-block fused reference, derived from a pack's linears (pack time; no secret).

    ``first[l]`` = int8 ``[W_o | W_down]`` of layer ``l`` (with residual-grid multipliers ``hmul`` from ``bits``-bit
    migration over both next gains); ``second[l]`` = the stacked fold ``[W_qkv diag(g_in * grid) ; W_gate_up
    diag(g_post * grid)]`` of layer ``l``'s input (``grid`` = the previous first linear's residual grid; 1 for layer
    0: the quantized embedding); ``head`` (``head=True``) = ``int8(W_head diag(g_final * grid))``. Float sources: the
    pack's dequantized int8 weights (a second rounding; a real deployment folds the checkpoint's float weights).
    """

    def __init__(self, pack: Any, *, bits: int = 8, head: bool = False, sigma: bool = True):
        a = pack.arch
        self.num_layers = nl = int(a.num_layers)
        self.fingerprint = str(getattr(pack, "fingerprint", ""))
        self.split_qkv = None
        load = pack.load_plain
        g_in = [load(f"layers.{i}.input_norm", dtype=torch.float32).to(torch.float64) for i in range(nl)]
        g_post = [load(f"layers.{i}.post_attn_norm", dtype=torch.float32).to(torch.float64) for i in range(nl)]
        g_fin = load("final_norm", dtype=torch.float32).to(torch.float64)
        self.first: list[F2Linear] = []
        self.second: list[F2Linear] = []
        self.head: F2Linear | None = None
        self.qkv_rows = 0
        for i in range(nl):
            wo, bo = _float_linear(pack, i, LinearKind.O)
            wd, bd = _float_linear(pack, i, LinearKind.DOWN)
            if bo is not None or bd is not None:
                raise ConfigError("parallel fused prototype: o / down biases are not supported")
            w8, sw = quantize_weight_rows(torch.cat([wo, wd], dim=1))
            gain: torch.Tensor | None
            if i + 1 < nl:
                gain = torch.maximum(g_in[i + 1].abs(), g_post[i + 1].abs())
            else:
                gain = g_fin.abs() if head else None
            hmul = None
            if gain is not None and bits > 0:
                c = gain * sw.to(torch.float32).to(torch.float64)
                kappa = float(c.max()) / 2.0 ** bits
                hmul = torch.floor(c / kappa).clamp(min=1.0).to(torch.int64) if kappa > 0 else None
            self.first.append(_make_linear(f"{i}.o+down/p", w8, sw, None, sigma=sigma, hmul=hmul))
        for i in range(nl):
            grid = self.first[i - 1].grid if i else torch.ones(int(a.hidden_size), dtype=torch.float64)
            wq, bq = _float_linear(pack, i, LinearKind.QKV)
            wg, bg = _float_linear(pack, i, LinearKind.GATE_UP)
            fq = _fold(f"{i}.qkv/p", wq, g_in[i] * grid, bq)
            fg = _fold(f"{i}.gate_up/p", wg, g_post[i] * grid, bg)
            self.qkv_rows = fq.m
            bias = None
            if fq.bias is not None or fg.bias is not None:
                bias = torch.cat([fq.bias if fq.bias is not None else torch.zeros(fq.m, dtype=torch.float64),
                                  fg.bias if fg.bias is not None else torch.zeros(fg.m, dtype=torch.float64)])
            w8 = torch.cat([fq.w8, fg.w8], dim=0)
            sc = torch.cat([fq.scale, fg.scale])
            st = _make_linear(f"{i}.qkv+gate_up/p", w8, sc.to(torch.float32), bias)
            self.second.append(F2Linear(st.key, st.w8, sc, bias, st.wnorm, st.sigma))
        if head:
            name = "embed_tokens" if getattr(a, "tie_word_embeddings", False) else "lm_head"
            fh = load(name, dtype=torch.float32)
            self.head = _fold(f"{nl}.lm_head/p", fh, g_fin * self.first[-1].grid, None)

    def all_linears(self) -> list[F2Linear]:
        return self.second + self.first + ([self.head] if self.head is not None else [])

    def linears(self) -> list[F2Linear]:
        return self.all_linears()


class ParallelFusedSchedule(Fused2Schedule):
    """:class:`pgw.engine.model.Schedule` of the parallel-block fused reference: one trip per layer (+ layer 0's)."""

    name = "fused_parallel"

    def __init__(self, weights: ParallelWeights, ring: RingParams, *, head_fold: bool = False):
        if not ring.cap or ring.cap + 1 >= 61:
            raise ConfigError("the parallel fused schedule needs a capped ring with 2^(C+1) < 2^61 - 1")
        if head_fold and weights.head is None:
            raise ConfigError("head_fold needs ParallelWeights(head=True)")
        self.w = weights  # type: ignore[assignment]
        self.ring = ring
        self.head_fold = bool(head_fold)
        self.local_qkv0 = False
        self.head_rows = 0
        self.gateway_macs = 0
        self.h_absmax = None
        self.bits_hist: dict[int, int] = {}
        self.native_decode = None
        self._lock = threading.Lock()

    def linears(self, model: Any, layer: int) -> Sequence[LinearId]:
        lids = [LinearId(layer, LinearKind.O)]
        return [LinearId(0, LinearKind.QKV), *lids] if layer == 0 else lids

    def _split(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.w.qkv_rows  # type: ignore[attr-defined]
        return z[:, :q], z[:, q:]

    def layer(self, model: Any, layer: int, st: Any) -> Any:
        w, ring, eps = self.w, self.ring, float(model.eps)
        ex = st.extra.setdefault(FUSED2_META, {})
        if layer == 0:
            hs = [h.detach().to(torch.float64).numpy() for h in st.hs]
            lin = w.second[0]  # type: ignore[attr-defined]
            trips = []
            for h in hs:
                xq, s = quantize_single(torch.from_numpy(h), lin, ring)
                trips.append((Fused2Trip("single", lin, xq, ring.cap), s))
            ys = yield [LinearCall(LinearId(0, LinearKind.QKV), t.x, sess, {FUSED2_META: t})
                        for (t, _), sess in zip(trips, st.sessions, strict=True)]
            zs = [normed_output(y, lin, s, rinv_rows(h, eps)) for y, (_, s), h in zip(ys, trips, hs, strict=True)]
        else:
            hs, zs = ex["h"], ex["z"]
        qkv, gus = zip(*(self._split(z) for z in zs), strict=True)
        attn = model._fused2_attention(layer, st, list(qkv))
        inter = model.split_gate_up[0]
        acts = [st.ops.silu_mul(g[:, :inter].to(model.dtype), g[:, inter:].to(model.dtype)) for g in gus]
        xs = [torch.cat([a.to(torch.float32), m.to(torch.float32)], dim=1) for a, m in zip(attn, acts, strict=True)]
        l1 = w.first[layer]  # type: ignore[attr-defined]
        last = layer + 1 >= w.num_layers
        if last and self.head_fold:
            yield from self._last_with_head(model, st, xs, hs, l1=l1, hd=w.head, lid=LinearId(layer, LinearKind.O))
            return
        l2 = None if last else w.second[layer + 1]  # type: ignore[attr-defined]
        trips = []
        for x, h in zip(xs, hs, strict=True):
            aq, rq, s, bits = quantize_pair(x, h, l1, l2, ring)
            self._hist(bits)
            kind = "single" if last else "pair"
            trips.append((Fused2Trip(kind, l1, aq, ring.cap, l2, rq), s))
        outs = yield [LinearCall(LinearId(layer, LinearKind.O), t.x, sess, {FUSED2_META: t})
                      for (t, _), sess in zip(trips, st.sessions, strict=True)]
        hs2, nz = [], []
        for y, (t, s) in zip(outs, trips, strict=True):
            if last:
                hs2.append(residual_from(y + t.r, l1, s))  # single: y = hmul * W1 x (no multipliers here)
            else:
                h2 = residual_from(y[:, : l1.m], l1, s)
                hs2.append(h2)
                assert l2 is not None
                nz.append(normed_output(y[:, l1.m :], l2, s, rinv_rows(h2, eps)))
        ex["h"], ex["z"] = hs2, nz
        st.hs = [torch.from_numpy(h.astype(np.float32)).to(model.dtype) for h in hs2]


def enable_fused_parallel(model: Any, weights: ParallelWeights, ring: RingParams, *,
                          head_fold: bool = False) -> ParallelFusedSchedule:
    """Install the parallel-block fused schedule (its backend must take fused2 calls; torch float ops only)."""
    if not getattr(model.backend, "fused2", False):
        raise ConfigError("the model's backend does not take fused2 calls")
    if model.float_ops is not None:
        raise ConfigError("the parallel fused prototype runs on the torch float ops")
    sched = ParallelFusedSchedule(weights, ring, head_fold=head_fold)
    if head_fold:
        model.head_mode = Fused2FoldedHead()
    model.schedule = sched
    return sched


@torch.no_grad()
def parallel_float_reference(pack: Any, ids: torch.Tensor) -> torch.Tensor:
    """Float64 forward of the pack read as a parallel-block model (dequantized int8 linears; all rows' logits).
    The semantic reference the fixed-point schedule approximates (tests: closeness only)."""
    from pgw.engine.rope import RotaryEmbedding

    a = pack.arch
    dt = torch.float64
    load = pack.load_plain
    nh, kvh, hd = a.num_heads, a.num_kv_heads, a.head_dim
    eps = a.rms_norm_eps

    def norm(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return g * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)

    def lin(i: int, k: LinearKind, x: torch.Tensor) -> torch.Tensor:
        w, b = _float_linear(pack, i, k)
        y = x @ w.t()
        return y if b is None else y + b.to(dt)

    T = int(ids.numel())
    h = load("embed_tokens", dtype=torch.float32)[ids].to(dt)
    rope = RotaryEmbedding(hd, a.rope_theta, a.rope_scaling, a.max_position_embeddings, "cpu")
    cos, sin = rope.cos_sin(0, T, torch.float64)
    from pgw.engine.rope import apply_rope_reference as apply_rope

    mask = torch.full((T, T), float("-inf"), dtype=dt).triu(1)
    nq = nh * hd
    nk = kvh * hd
    for i in range(a.num_layers):
        g1 = load(f"layers.{i}.input_norm", dtype=torch.float32).to(dt)
        g2 = load(f"layers.{i}.post_attn_norm", dtype=torch.float32).to(dt)
        y = lin(i, LinearKind.QKV, norm(h, g1))
        q = apply_rope(y[:, :nq].reshape(T, nh, hd), cos, sin)
        k = apply_rope(y[:, nq : nq + nk].reshape(T, kvh, hd), cos, sin)
        v = y[:, nq + nk :].reshape(T, kvh, hd)
        rep = nh // kvh
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = torch.einsum("thd,shd->hts", q, k) / hd**0.5 + mask
        o = torch.einsum("hts,shd->thd", att.softmax(-1), v).reshape(T, nq)
        gu = lin(i, LinearKind.GATE_UP, norm(h, g2))
        inter = gu.shape[1] // 2
        m = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        h = h + lin(i, LinearKind.O, o) + lin(i, LinearKind.DOWN, m)
    hn = norm(h, load("final_norm", dtype=torch.float32).to(dt))
    name = "embed_tokens" if getattr(a, "tie_word_embeddings", False) else "lm_head"
    return cast(torch.Tensor, hn @ load(name, dtype=torch.float32).to(dt).t())


# ---- hybrid: sequential layers (2 trips) and converted parallel layers with closed-form surrogates (1 trip) ----
def _migration(sw: torch.Tensor, gain: torch.Tensor | None, bits: int) -> torch.Tensor | None:
    """Residual-grid multipliers of a trip's first linear over the next fold's gain (ParallelWeights' rule)."""
    if gain is None or bits <= 0:
        return None
    c = gain * sw.to(torch.float32).to(torch.float64)
    kappa = float(c.max()) / 2.0 ** bits
    return torch.floor(c / kappa).clamp(min=1.0).to(torch.int64) if kappa > 0 else None


def _float_rows(pack: Any, layer: int, kind: LinearKind) -> tuple[RowSource, torch.Tensor | None]:
    """:func:`_float_linear` as a :class:`RowSource` (row blocks of the memory-mapped int8 weight; same values)."""
    lw = pack.load_linear(LinearId(layer, kind), device="cpu")
    return dequantized_rows(lw), lw.bias


def _blockdiag8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``_blockdiag`` of two int8 matrices, in int8 (the same integers, no float64 copy)."""
    out = torch.zeros(a.shape[0] + b.shape[0], a.shape[1] + b.shape[1], dtype=torch.int8)
    out[: a.shape[0], : a.shape[1]] = a
    out[a.shape[0] :, a.shape[1] :] = b
    return out


def _blockdiag(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(a.shape[0] + b.shape[0], a.shape[1] + b.shape[1], dtype=torch.float64)
    out[: a.shape[0], : a.shape[1]] = a
    out[a.shape[0] :, a.shape[1] :] = b
    return out


class HybridWeights:
    """Public tables of a model whose layers are each either **sequential** (fused2's two trips: ``o -> gate_up``,
    then ``down -> next input``) or **parallel** (one trip: ``[o | down] -> next input``), the converted layers
    optionally with closed-form surrogate tables (:class:`pgw.modelpack.parallel_surrogate.ParallelSurrogate`).

    ``second[l]`` is the stage-2 matrix that starts layer ``l`` (on the previous trip's verified residual), in row
    blocks (:attr:`blocks`): ``qkv`` (the folded ``W_qkv diag(g_in * grid)``); for a parallel layer ``gu``: the
    checkpoint's ``W_gu diag(g_post * grid)`` (plain conversion), or the surrogate's ``G diag(grid)`` plus its bias
    (``G`` acts on ``h / rms(h)``, the gain is in ``G``); and ``sqkv`` when layer ``l + 1`` is a stale-attention layer
    (below). ``first[l]`` closes layer ``l``: ``[W_o | W_down']`` (parallel; ``W_down'`` a refit down if present) or
    ``W_down`` (sequential, or its refit). A sequential layer's middle trip is ``(o[l], gu[l])`` as in fused2.

    **Stale-attention layers** (surrogate form ``T``, extra masked inputs): the converted layer ``l``'s MLP reads
    ``n2(h_l + W_o^l a~_l)`` with ``a~_l = Attn_l(n1_l(h_(l-1)))``, the layer's own attention on the previous layer's
    input. The trip that starts layer ``l - 1`` also returns ``sqkv = W_qkv^l n1_l(h_(l-1))`` (extra stage-2 rows on
    the same verified residual); the client runs that attention against a second, stale KV cache and uploads
    ``a~_l`` (``nq`` extra masked inputs) with the trip that closes layer ``l - 1``, whose first linear is extended
    block-diagonally by ``W_o^l``: ``H = [h_l ; W_o^l a~_l]`` (``d`` extra outputs, verified like every ``H``), and
    ``second[l]``'s ``gu`` rows read both halves (``W_gu diag(g_post grid_h) | W_gu diag(g_post grid_e)``). The client
    normalizes the ``gu`` rows by ``rms(h_l + W_o a~_l)`` and the others by ``rms(h_l)``. Everything the provider
    computes stays linear in masked inputs; trips do not change.

    Residual-grid multipliers follow :class:`ParallelWeights` (``bits``; the gain of the next fold, the larger of both
    norms' for a parallel next layer), so with every layer parallel and no surrogate the tables equal
    :class:`ParallelWeights`' bit for bit. Trips per pass: ``1 + L + (number of sequential layers)`` with the head
    folded into the last trip (``2L + 1`` all sequential, ``L + 1`` all parallel). ``G`` / refit-down surrogates add
    no provider weights, wire elements or mask products (same shapes); stale layers add the elements above.
    """

    def __init__(self, pack: Any, *, parallel: Sequence[int] | None = None, surrogate: Any = None, bits: int = 8,
                 head: bool = False, sigma: bool = True):
        a = pack.arch
        self.num_layers = nl = int(a.num_layers)
        d = int(a.hidden_size)
        base_fp = str(getattr(pack, "fingerprint", ""))
        if surrogate is not None:
            if int(surrogate.num_layers) != nl:
                raise ConfigError("hybrid weights: the surrogate was fit for another layer count")
            if surrogate.base_fingerprint and base_fp and surrogate.base_fingerprint != base_fp:
                raise ConfigError("hybrid weights: the surrogate was fit on a different pack")
            if parallel is not None and sorted(set(parallel)) != list(surrogate.parallel):
                raise ConfigError("hybrid weights: parallel layers differ from the surrogate's")
            parallel = surrogate.parallel
            surrogate.check_shapes(d, int(a.intermediate_size))
        par = sorted({int(i) for i in (parallel if parallel is not None else range(nl))})
        if any(i < 0 or i >= nl for i in par):
            raise ConfigError("hybrid weights: parallel layer out of range")
        self.kinds = ["par" if i in par else "seq" for i in range(nl)]
        tabs = dict(surrogate.layers) if surrogate is not None else {}
        self.stale = [bool(i in tabs and tabs[i].stale) for i in range(nl)]
        #: ``"stale"`` (form T, pass-independent: a second KV cache) or ``"exact"`` (form S: earlier passes' k, v
        #: from the real KV cache; the stale rows written there are overwritten by the layer's exact attention later
        #: in the same pass).
        self.stale_past = str(getattr(surrogate, "stale_past", "stale")) if surrogate is not None else "stale"
        if any(self.stale[i] and (i == 0 or self.kinds[i] != "par") for i in range(nl)):
            raise ConfigError("hybrid weights: a stale-attention layer must be a converted layer >= 1")
        self.surrogate = surrogate
        tag = "".join(("t" if self.stale[i] else "p") if k == "par" else "s" for i, k in enumerate(self.kinds))
        self.fingerprint = base_fp + f"+hybrid:{tag}" + (f"+surrogate:{surrogate.fingerprint}" if surrogate else "")
        self.split_qkv = None
        load = pack.load_plain
        g_in = [load(f"layers.{i}.input_norm", dtype=torch.float32).to(torch.float64) for i in range(nl)]
        g_post = [load(f"layers.{i}.post_attn_norm", dtype=torch.float32).to(torch.float64) for i in range(nl)]
        g_fin = load("final_norm", dtype=torch.float32).to(torch.float64)
        self.qkv_rows = int(_float_rows(pack, 0, LinearKind.QKV)[0].m)
        self.attn_width = int(_float_rows(pack, 0, LinearKind.O)[0].n)

        def next_gain(i: int) -> torch.Tensor | None:
            if i + 1 < nl:
                j = i + 1
                return torch.maximum(g_in[j].abs(), g_post[j].abs()) if self.kinds[j] == "par" else g_in[j].abs()
            return g_fin.abs() if head else None

        self.o: dict[int, F2Linear] = {}
        self.gu: dict[int, F2Linear] = {}
        self.first: list[F2Linear] = []
        self.second: list[F2Linear] = []
        #: Row blocks of ``second[l]``: ``{"qkv": (a, b), "gu": (a, b) | None, "sqkv": (a, b) | None}``.
        self.blocks: list[dict[str, tuple[int, int] | None]] = []
        self.head: F2Linear | None = None
        for i in range(nl):
            wo, bo = _float_rows(pack, i, LinearKind.O)
            wd, bd = _float_rows(pack, i, LinearKind.DOWN)
            if bo is not None or bd is not None:
                raise ConfigError("hybrid weights: o / down biases are not supported")
            ts = tabs.get(i)
            refit = ts is not None and ts.down is not None
            if refit:
                wd = RowSource.of(cast(Any, ts).down)
            if self.kinds[i] == "par":
                w1, key = RowSource.hcat(wo, wd), f"{i}.o+down/" + ("s" if refit else "p")
            else:
                w8, sw = quantize_rows_blocked(wo)
                o = kept(_make_linear(f"{i}.o/h", w8, sw, None, sigma=sigma,
                                      hmul=_migration(sw, g_post[i].abs(), bits)))
                wg, bg = _float_rows(pack, i, LinearKind.GATE_UP)
                self.o[i] = o
                self.gu[i] = kept(_fold(f"{i}.gate_up/h", wg, g_post[i] * o.grid, bg))
                w1, key = wd, f"{i}.down/" + ("s" if refit else "h")
            w8, sw = quantize_rows_blocked(w1)
            hmul = _migration(sw, next_gain(i), bits)
            if i + 1 < nl and self.stale[i + 1]:  # extended by W_o of the next layer on the stale attention output
                wo2 = _float_rows(pack, i + 1, LinearKind.O)[0]
                w8e, swe = quantize_rows_blocked(wo2)
                he = _migration(swe, g_post[i + 1].abs(), bits)
                ones = torch.ones(int(w8.shape[0]), dtype=torch.int64)
                hm = None
                if hmul is not None or he is not None:
                    hm = torch.cat([hmul if hmul is not None else ones,
                                    he if he is not None else torch.ones(int(w8e.shape[0]), dtype=torch.int64)])
                w8 = _blockdiag8(w8, w8e)
                sw, hmul, key = torch.cat([sw, swe]), hm, key + "+sa"
            self.first.append(kept(_make_linear(key, w8, sw, None, sigma=sigma, hmul=hmul)))
        for i in range(nl):
            grid = self.first[i - 1].grid if i else torch.ones(d, dtype=torch.float64)
            ext = i > 0 and self.stale[i]
            gh, ge = grid[:d], (grid[d:] if ext else None)
            zeros_e = torch.zeros(0, dtype=torch.float64) if not ext else torch.zeros(d, dtype=torch.float64)

            def cols(w: torch.Tensor | RowSource, scale_h: torch.Tensor, scale_e: torch.Tensor | None = None,
                     ext: bool = ext) -> RowSource:
                """``[w diag(scale_h) | w diag(scale_e) or 0]`` (the e half only for a stale layer's input), row
                block by row block."""
                src = RowSource.of(w)

                def rows(a: int, b: int) -> torch.Tensor:
                    r = src.rows(a, b)
                    left = r * scale_h[None, :]
                    if not ext:
                        return left
                    right = r * scale_e[None, :] if scale_e is not None else \
                        torch.zeros(r.shape[0], d, dtype=torch.float64)
                    return torch.cat([left, right], dim=1)

                return RowSource(src.m, src.n + (d if ext else 0), rows)

            ones_n = torch.ones(d + int(zeros_e.numel()), dtype=torch.float64)
            parts: list[tuple[str, F2Linear]] = []
            wq, bq = _float_rows(pack, i, LinearKind.QKV)
            parts.append(("qkv", _fold(f"{i}.qkv", cols(wq, g_in[i] * gh), ones_n, bq)))
            if self.kinds[i] == "par":
                ts = tabs.get(i)
                if ts is not None and ts.gate_up is not None:
                    fg = _fold(f"{i}.gate_up/s", cols(ts.gate_up, gh), ones_n,
                               None if ts.gate_up_bias is None else ts.gate_up_bias.to(torch.float64))
                else:
                    wg, bg = _float_rows(pack, i, LinearKind.GATE_UP)
                    fg = _fold(f"{i}.gate_up/" + ("t" if ext else "p"),
                               cols(wg, g_post[i] * gh, g_post[i] * ge if ext else None), ones_n, bg)
                parts.append(("gu", fg))
            if i + 1 < nl and self.stale[i + 1]:
                wq2, bq2 = _float_rows(pack, i + 1, LinearKind.QKV)
                parts.append(("sqkv", _fold(f"{i + 1}.sqkv", cols(wq2, g_in[i + 1] * gh), ones_n, bq2)))
            blocks: dict[str, tuple[int, int] | None] = {"qkv": None, "gu": None, "sqkv": None}
            at = 0
            for name, lin in parts:
                blocks[name] = (at, at + lin.m)
                at += lin.m
            self.blocks.append(blocks)
            if len(parts) == 1:
                lin = parts[0][1]
                self.second.append(kept(F2Linear(f"{i}.qkv/h" if self.kinds[i] == "seq" else lin.key, lin.w8,
                                                 lin.scale, lin.bias, lin.wnorm, lin.sigma)))
                continue
            bias = None
            if any(lin.bias is not None for _, lin in parts):
                bias = torch.cat([lin.bias if lin.bias is not None else torch.zeros(lin.m, dtype=torch.float64)
                                  for _, lin in parts])
            sc = torch.cat([lin.scale for _, lin in parts])
            key = f"{i}." + "+".join(lin.key.split(".", 1)[1] for _, lin in parts)
            st = _make_linear(key, torch.cat([lin.w8 for _, lin in parts], dim=0), sc.to(torch.float32), bias)
            self.second.append(kept(F2Linear(st.key, st.w8, sc, bias, st.wnorm, st.sigma)))
            del parts, st
        if head:
            self.head = kept(_fold(f"{nl}.lm_head/p", plain_head(pack), g_fin * self.first[-1].grid, None))

    def trips_per_pass(self, *, local_qkv0: bool = False) -> int:
        """Provider trips of one pass with the head folded: ``1 + L + sequential layers`` (``local_qkv0``: one
        less, layer 0's input stage computed on the gateway)."""
        return (0 if local_qkv0 else 1) + self.num_layers + sum(k == "seq" for k in self.kinds)

    def gateway_tables(self, *, keep_qkv0: bool = False) -> HybridWeights:
        """A copy without the int8 matrices (stride-0 zero views of the same shapes; scales, biases, bounds and
        multipliers kept): what a weight-free gateway holds (:func:`pgw.engine.fused2_masks.gateway_tables`).
        ``keep_qkv0``: layer 0's input matrix stays (``local_qkv0``)."""
        import copy
        import dataclasses

        def blank(lin: F2Linear) -> F2Linear:
            return dataclasses.replace(lin, w8=torch.zeros((), dtype=torch.int8).expand(lin.m, lin.n))

        w = copy.copy(self)
        w.second = [lin if keep_qkv0 and i == 0 else blank(lin) for i, lin in enumerate(self.second)]
        w.first = [blank(lin) for lin in self.first]
        w.o = {i: blank(lin) for i, lin in self.o.items()}
        w.gu = {i: blank(lin) for i, lin in self.gu.items()}
        w.head = blank(self.head) if self.head is not None else None
        return w

    def gateway_cost(self) -> dict[str, int]:
        """No split-fold gateway columns (the interface of ``Fused2Weights.gateway_cost``)."""
        return {"columns": 0, "weight_bytes": 0, "macs_per_token": 0}

    def trip_plan(self) -> list[tuple[F2Linear, F2Linear | None]]:
        """``(l1, l2)`` of every trip of one pass in order (``l2`` None: single); with the head, the last trip's
        logit rows are a ``(first[-1], head)`` pair of their own key (as fused2's)."""
        L = self.num_layers
        plan: list[tuple[F2Linear, F2Linear | None]] = [(self.second[0], None)]
        for i in range(L):
            if self.kinds[i] == "seq":
                plan.append((self.o[i], self.gu[i]))
            plan.append((self.first[i], self.second[i + 1] if i + 1 < L else None))
        if self.head is not None:
            plan.append((self.first[-1], self.head))
        return plan

    def all_linears(self) -> list[F2Linear]:
        seq = [x for i in sorted(self.o) for x in (self.o[i], self.gu[i])]
        return self.second + seq + self.first + ([self.head] if self.head is not None else [])

    def linears(self) -> list[F2Linear]:
        return self.all_linears()

    def extra_elements(self) -> dict[str, int]:
        """Per pass and row, the wire elements the stale-attention layers add (``up``: the stale outputs and the zero
        half of the residual, masked like the rest (the mask reparametrization needs it); ``down``:
        the echoed ``W_o a~`` and the stale q/k/v rows) and the provider MACs they add."""
        up = down = macs = 0
        for i in range(1, self.num_layers):
            if self.stale[i]:
                sq = self.blocks[i - 1]["sqkv"]
                assert sq is not None
                hidden = int(self.second[i].n) // 2
                up += self.attn_width + hidden  # the stale output and the residual's (masked) zero half
                down += hidden + (sq[1] - sq[0])
                macs += hidden * self.attn_width + (sq[1] - sq[0]) * int(self.second[i - 1].n)
        return {"up": up, "down": down, "provider_macs": macs}


class _StaleView:
    """The pass state as :meth:`TransformerModel._fused2_attention` reads it, with each sequence's stale KV cache."""

    __slots__ = ("caches", "ops", "rope", "seqs", "starts", "trees")

    def __init__(self, st: Any, caches: list[Any]):
        self.caches, self.ops, self.rope, self.seqs, self.starts = caches, st.ops, st.rope, st.seqs, st.starts
        # a tree pass: the stale cache holds the same positions from the same start, so the same plan applies (and
        # KVCache.keep_path moves the accepted path in the stale cache too)
        self.trees = getattr(st, "trees", None)


def _stale_caches(model: Any, st: Any) -> list[Any]:
    """Per sequence, a second KV cache for the stale attention (kept on the real cache object; its write position is
    the pass's start, so it follows the real cache through commits, rollbacks and truncations)."""
    out = []
    for c, start in zip(st.caches, st.starts, strict=True):
        sc = getattr(c, "_pgw_stale_kv", None)
        if sc is None:
            sc = model.new_cache(c.max_len)
            c._pgw_stale_kv = sc
        if start > sc._hi and start > 0:
            raise ConfigError("hybrid stale attention: the stale KV cache is missing earlier positions")
        sc._len = int(start)
        out.append(sc)
    return out


class HybridFusedSchedule(Fused2Schedule):
    """:class:`pgw.engine.model.Schedule` of :class:`HybridWeights`: two trips per sequential layer, one per
    parallel layer, plus layer 0's input trip. Same trip kinds, masks, checks and backends as fused2."""

    name = "fused_hybrid"

    def __init__(self, weights: HybridWeights, ring: RingParams, *, head_fold: bool = False,
                 local_qkv0: bool = False):
        if not ring.cap or ring.cap + 1 >= 61:
            raise ConfigError("the hybrid fused schedule needs a capped ring with 2^(C+1) < 2^61 - 1")
        if head_fold and weights.head is None:
            raise ConfigError("head_fold needs HybridWeights(head=True)")
        self.w = weights  # type: ignore[assignment]
        self.ring = ring
        self.head_fold = bool(head_fold)
        #: layer 0's input stage computed exactly on the gateway from its public folded matrix (no mask, no trip):
        #: ``L + sequential layers`` trips per pass
        self.local_qkv0 = bool(local_qkv0)
        self.head_rows = 0
        self.gateway_macs = 0
        self.h_absmax = None
        self.bits_hist: dict[int, int] = {}
        self.native_decode = None
        self._lock = threading.Lock()

    def linears(self, model: Any, layer: int) -> Sequence[LinearId]:
        w: HybridWeights = self.w  # type: ignore[assignment]
        lids = [LinearId(layer, LinearKind.O)]
        if w.kinds[layer] == "seq":
            lids.append(LinearId(layer, LinearKind.DOWN))
        return [LinearId(0, LinearKind.QKV), *lids] if layer == 0 and not self.local_qkv0 else lids

    def _outputs(self, i: int, zq: torch.Tensor, s: np.ndarray, hfull: np.ndarray, eps: float) -> torch.Tensor:
        """Layer ``i``'s stage-2 outputs as floats: every block normalized by ``rms(h)``, a stale layer's ``gu``
        block by ``rms(h + W_o a~)`` (``hfull = [h | W_o a~]``)."""
        w: HybridWeights = self.w  # type: ignore[assignment]
        lin = w.second[i]
        d = int(lin.n) // 2 if (i > 0 and w.stale[i]) else int(lin.n)
        h = hfull[:, :d]
        zf = zq.numpy().astype(np.float64) * lin.scale.numpy()[None, :] * s[:, None]
        r = rinv_rows(h, eps)
        mult = np.repeat(r[:, None], zf.shape[1], axis=1)
        gu = w.blocks[i]["gu"]
        if i > 0 and w.stale[i] and gu is not None:
            mult[:, gu[0] : gu[1]] = rinv_rows(h + hfull[:, d:], eps)[:, None]
        z = zf * mult
        if lin.bias is not None:
            z = z + lin.bias.numpy()[None, :]
        return torch.from_numpy(z.astype(np.float32))

    def layer(self, model: Any, layer: int, st: Any) -> Any:
        w: HybridWeights = self.w  # type: ignore[assignment]
        ring, eps = self.ring, float(model.eps)
        ex = st.extra.setdefault(FUSED2_META, {})
        kind = w.kinds[layer]
        blk = w.blocks[layer]
        if layer == 0:
            hs = [h.detach().to(torch.float64).numpy() for h in st.hs]
            lin = w.second[0]
            trips = []
            for h in hs:
                xq, s = quantize_single(torch.from_numpy(h), lin, ring)
                trips.append((Fused2Trip("single", lin, xq, ring.cap), s))
            if self.local_qkv0:  # the same exact integers as the provider's product (no trip, no mask)
                from pgw.engine.fused2 import _exact

                ys = [_exact(t.x, lin, ring) for t, _ in trips]
            else:
                ys = yield [LinearCall(LinearId(0, LinearKind.QKV), t.x, sess, {FUSED2_META: t})
                            for (t, _), sess in zip(trips, st.sessions, strict=True)]
            zs = [self._outputs(0, y, s, h, eps) for y, (_, s), h in zip(ys, trips, hs, strict=True)]
        else:
            hs, zs = ex["h"], ex["z"]
        qa, qb = blk["qkv"]  # type: ignore[misc]
        attn = model._fused2_attention(layer, st, [z[:, qa:qb] for z in zs])
        stale_out = None
        nxt_stale = layer + 1 < w.num_layers and w.stale[layer + 1]
        if nxt_stale:  # the next layer's attention on this layer's input, against the stale KV cache
            sa, sb = blk["sqkv"]  # type: ignore[misc]
            view = _StaleView(st, list(st.caches) if w.stale_past == "exact" else _stale_caches(model, st))
            stale_out = [x.to(torch.float32) for x in model._fused2_attention(layer + 1, view,
                                                                             [z[:, sa:sb] for z in zs])]
            if w.stale_past != "exact":
                for c, z in zip(view.caches, zs, strict=True):
                    c._hi = max(c._hi, c._len + int(z.shape[0]))
        inter = model.split_gate_up[0]
        if kind == "par":
            ga, gb = blk["gu"]  # type: ignore[misc]
            acts = [st.ops.silu_mul(z[:, ga : ga + inter].to(model.dtype), z[:, ga + inter : gb].to(model.dtype))
                    for z in zs]
            xs = [torch.cat([a.to(torch.float32), m.to(torch.float32)], dim=1) for a, m in zip(attn, acts, strict=True)]
            hcur = list(hs)
            lid = LinearId(layer, LinearKind.O)
        else:  # fused2's trip A: o + residual add -> gate_up (post-attention norm folded)
            l1, l2 = w.o[layer], w.gu[layer]
            trips = []
            for a, h in zip(attn, hs, strict=True):
                aq, rq, s, bits = quantize_pair(a, h, l1, l2, ring)
                self._hist(bits)
                trips.append((Fused2Trip("pair", l1, aq, ring.cap, l2, rq), s))
            outs = yield [LinearCall(LinearId(layer, LinearKind.O), t.x, sess, {FUSED2_META: t})
                          for (t, _), sess in zip(trips, st.sessions, strict=True)]
            hcur, xs = [], []
            for y, (_, s) in zip(outs, trips, strict=True):
                h1 = residual_from(y[:, : l1.m], l1, s)
                gu = normed_output(y[:, l1.m :], l2, s, rinv_rows(h1, eps))
                hcur.append(h1)
                xs.append(st.ops.silu_mul(gu[:, :inter].to(model.dtype), gu[:, inter:].to(model.dtype)))
            lid = LinearId(layer, LinearKind.DOWN)
        l1 = w.first[layer]
        last = layer + 1 >= w.num_layers
        if last and self.head_fold:
            yield from self._last_with_head(model, st, xs, hcur, l1=l1, hd=w.head, lid=lid)
            return
        l2 = None if last else w.second[layer + 1]  # type: ignore[assignment]  # None: the pass's last trip
        if stale_out is not None:  # extra masked inputs: the stale attention output; the residual's e half is 0
            xs = [torch.cat([x.to(torch.float32), a], dim=1) for x, a in zip(xs, stale_out, strict=True)]
            hcur = [np.concatenate([h, np.zeros_like(h)], axis=1) for h in hcur]
        trips = []
        for x, h in zip(xs, hcur, strict=True):
            aq, rq, s, bits = quantize_pair(x, h, l1, l2, ring)
            self._hist(bits)
            trips.append((Fused2Trip("single" if last else "pair", l1, aq, ring.cap, l2, rq), s))
        outs = yield [LinearCall(lid, t.x, sess, {FUSED2_META: t}) for (t, _), sess in zip(trips, st.sessions,
                                                                                          strict=True)]
        hs2, nz = [], []
        for y, (t, s) in zip(outs, trips, strict=True):
            if last:
                hs2.append(residual_from(y + t.r, l1, s))
            else:
                hfull = residual_from(y[:, : l1.m], l1, s)
                d = int(hcur[0].shape[1]) // 2 if stale_out is not None else int(hcur[0].shape[1])
                hs2.append(hfull[:, :d])
                nz.append(self._outputs(layer + 1, y[:, l1.m :], s, hfull, eps))
        ex["h"], ex["z"] = hs2, nz
        st.hs = [torch.from_numpy(h.astype(np.float32)).to(model.dtype) for h in hs2]


def enable_fused_hybrid(model: Any, weights: HybridWeights, ring: RingParams, *,
                        head_fold: bool = False, local_qkv0: bool = False) -> HybridFusedSchedule:
    """Install the hybrid fused schedule (its backend must take fused2 calls; torch or native float ops: the native
    ones are the reference the native fused2 driver reproduces bit for bit, :mod:`pgw.engine.fused2_native`)."""
    if not getattr(model.backend, "fused2", False):
        raise ConfigError("the model's backend does not take fused2 calls")
    if model.float_ops is not None:
        from pgw.engine.model import NativeFloatOps

        if not isinstance(model.float_ops, NativeFloatOps):
            raise ConfigError("the hybrid fused schedule runs on the torch or the native float ops")
    if int(model.num_layers) != weights.num_layers:
        raise ConfigError("hybrid fused weights of another depth")
    if local_qkv0:
        w0 = weights.second[0].w8
        if w0.numel() and 0 in tuple(w0.stride()):
            raise ConfigError("local_qkv0 needs layer 0's folded input matrix (gateway_tables(keep_qkv0=True))")
    sched = HybridFusedSchedule(weights, ring, head_fold=head_fold, local_qkv0=local_qkv0)
    if head_fold:
        if getattr(model, "lm_head_fn", None) is not None:
            raise ConfigError("the folded head does not combine with a draft head (lm_head_fn)")
        model.head_mode = Fused2FoldedHead()
    model.schedule = sched
    return sched


@torch.no_grad()
def hybrid_float_reference(pack: Any, ids: torch.Tensor, parallel: Sequence[int] = (),
                           surrogate: Any = None) -> torch.Tensor:
    """Float64 forward of the hybrid model (dequantized int8 linears; the surrogate's float tables): sequential
    layers ``h + a + down(mlp(n2(h + a)))``, converted layers ``h + a + down'(silu * up)`` with ``[gate | up] =
    G [h / rms(h)] + b`` (or ``W_gu n2(h)`` without a surrogate, or ``W_gu n2(h + W_o Attn(n1(h_prev)))`` for a stale
    layer). All rows' logits; tests check closeness."""
    from pgw.engine.rope import RotaryEmbedding
    from pgw.engine.rope import apply_rope_reference as apply_rope

    a = pack.arch
    dt = torch.float64
    load = pack.load_plain
    nh, kvh, hd = a.num_heads, a.num_kv_heads, a.head_dim
    eps = a.rms_norm_eps
    par = set(surrogate.parallel if surrogate is not None else parallel)
    tabs = surrogate.layers if surrogate is not None else {}

    def rms(x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)

    def lin(i: int, k: LinearKind, x: torch.Tensor) -> torch.Tensor:
        w, b = _float_linear(pack, i, k)
        y = x @ w.t()
        return y if b is None else y + b.to(dt)

    T = int(ids.numel())
    h = load("embed_tokens", dtype=torch.float32)[ids].to(dt)
    rope = RotaryEmbedding(hd, a.rope_theta, a.rope_scaling, a.max_position_embeddings, "cpu")
    cos, sin = rope.cos_sin(0, T, torch.float64)
    mask = torch.full((T, T), float("-inf"), dtype=dt).triu(1)
    nq, nk = nh * hd, kvh * hd

    def attention(i: int, x: torch.Tensor) -> torch.Tensor:
        g1 = load(f"layers.{i}.input_norm", dtype=torch.float32).to(dt)
        y = lin(i, LinearKind.QKV, g1 * rms(x))
        q = apply_rope(y[:, :nq].reshape(T, nh, hd), cos, sin)
        k = apply_rope(y[:, nq : nq + nk].reshape(T, kvh, hd), cos, sin)
        v = y[:, nq + nk :].reshape(T, kvh, hd)
        rep = nh // kvh
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        att = torch.einsum("thd,shd->hts", q, k) / hd**0.5 + mask
        return lin(i, LinearKind.O, torch.einsum("hts,shd->thd", att.softmax(-1), v).reshape(T, nq))

    h_prev = h
    for i in range(a.num_layers):
        g2 = load(f"layers.{i}.post_attn_norm", dtype=torch.float32).to(dt)
        ao = attention(i, h)
        ts = tabs.get(i)
        if i not in par:
            gu = lin(i, LinearKind.GATE_UP, g2 * rms(h + ao))
        elif ts is not None and ts.stale:
            gu = lin(i, LinearKind.GATE_UP, g2 * rms(h + attention(i, h_prev)))
        elif ts is not None and ts.gate_up is not None:
            gu = rms(h) @ ts.gate_up.to(dt).t() + (0 if ts.gate_up_bias is None else ts.gate_up_bias.to(dt))
        else:
            gu = lin(i, LinearKind.GATE_UP, g2 * rms(h))
        inter = gu.shape[1] // 2
        m = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
        dm = m @ ts.down.to(dt).t() if ts is not None and ts.down is not None else lin(i, LinearKind.DOWN, m)
        h_prev = h
        h = h + ao + dm
    hn = load("final_norm", dtype=torch.float32).to(dt) * rms(h)
    name = "embed_tokens" if getattr(a, "tie_word_embeddings", False) else "lm_head"
    return cast(torch.Tensor, hn @ load(name, dtype=torch.float32).to(dt).t())
