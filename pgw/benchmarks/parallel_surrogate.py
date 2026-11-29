#!/usr/bin/env python3
"""Sequential layers -> one trip per layer by closed-form calibration (no gradient training).

Research script for ``research/reviews/parallel-conversion.md`` (section "closed-form surrogates"). Kaggle T4 x 2
(``benchmarks/kaggle/build_surrogate.py``); ``--smoke`` runs a tiny random model on the CPU.

A sequential layer's MLP reads ``n2(h + a)`` with ``a`` the attention output, which needs the client's softmax: two
trips per layer. A parallel layer's MLP reads only values the provider holds (masked) at the start of the trip, so
the whole layer is one trip (``pgw.engine.fused_parallel``). Plain conversion (MLP reads ``n2(h)``) destroys the
model without training (``depth_prune_heal.py``: ppl 2e6 at 0.5B). Here the MLP of a converted layer reads a
*surrogate* the provider can compute linearly within the same trip, fit in closed form (ridge regression on
calibration activations, prior = the plain parallel layer, ridge strength picked per layer on held-out tokens):

* ``zero``   ``mlp(n2(h))`` (plain parallel; no fit);
* ``mean``   ``mlp(n2(h + c))``, ``c`` the mean attention output;
* ``ridge``  ``mlp(n2(h + P h + c))``, ``[P | c]`` ridge regression of ``a`` on ``h`` (the client computes the rms of
  ``(I + P) h + c`` itself: d^2 extra client MACs per layer; the provider's matrix is ``W_gu diag(g2) (I + P)``);
* ``G``      ``mlp`` with ``[gate | up] = G [h / rms(h); 1]``: the gate_up matrix itself refit to the sequential
  pre-activations ``W_gu n2(h + a)`` (prior ``W_gu diag(g2)``). Same shape as ``W_gu``: no extra provider, wire or
  client cost;
* ``Gprev``  as ``G`` with the *previous position's* attention output of the same layer as extra features
  (``G [h; a_{t-1}] / rms(h)``): plaintext on the client before the trip, so it can be uploaded masked (+d elements
  up per layer and row, +2I x d provider weights);
* ``S``      ``mlp(n2(h + a_stale))``: the layer's attention with the current token's q, k, v from the previous
  layer's input ``h_(l-1)`` and the earlier tokens' k, v exact (needs those earlier tokens' layer-l k, v before the
  trip: one row per pass, i.e. token-serial prefill and verify);
* ``T``      ``mlp(n2(h + Attn_l(n1(h_(l-1)))))``: the layer's attention evaluated entirely on the previous layer's
  input (all positions): pass-independent, so prefill and multi-row passes stay parallel; the provider adds the
  next-but-one layer's qkv rows to a trip and ``W_o`` on the stale output, the client a second attention and KV
  cache per layer;
* suffix ``D``  the down projection refit as well (``W_down'``, prior ``W_down``) to the teacher's next residual
  (``h_teacher(l+1) - h(l) - a(l)``: absorbs this layer's error and the drift of the layers before it);
  suffix ``Dl``: refit to the local sequential MLP output instead (no drift term).

Every fit is layer-wise on the *student's own* states (lockstep with the teacher over the calibration tokens), so a
layer sees the drift of the converted layers before it. Layer selection for partial conversion: the layers whose
surrogate's local output error (teacher states, held-out tokens) is smallest. Calibration data: FineWeb-Edu
(ODC-By 1.0) and UltraChat prompts (MIT) answered by the model itself. Evaluation: the functions of
``depth_prune_heal.py`` (same data selection and seeds): FineWeb-Edu perplexity, teacher-forced chat agreement and KL
on held-out UltraChat test prompts answered by the teacher, MMLU and HellaSwag (0-shot).

Outputs (``--out``): ``results.json``, ``log.txt``, per-layer fit diagnostics, the fitted tensors of ``--save``
configs (``surrogate_<cfg>.pt``, for the engine).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_prune_heal as dph  # noqa: E402

T0 = time.time()
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def log(msg: str) -> None:
    dph.log(msg)


# ---- model plumbing ------------------------------------------------------------------------------------------
def _norm_eps(norm: nn.Module) -> float:
    return float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))


def rinv(h: torch.Tensor, eps: float) -> torch.Tensor:
    """``1 / sqrt(mean(h^2) + eps)`` per row (float32), the engine's ``rinv_rows``."""
    h = h.float()
    return torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)


def causal_mask(T: int, dtype: torch.dtype, dev) -> torch.Tensor:
    return torch.full((T, T), torch.finfo(dtype).min, dtype=dtype, device=dev).triu(1)[None, None]


def attn_out(layer, h: torch.Tensor, pe, mask) -> torch.Tensor:
    """``a = W_o attn(n1(h))`` (the model dtype in, float32 out)."""
    dt = layer.input_layernorm.weight.dtype
    x = layer.input_layernorm(h.to(dt))
    out = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=mask)
    return (out[0] if isinstance(out, tuple) else out).float()


def mlp_from_gu(layer, gu: torch.Tensor, down: torch.Tensor | None = None) -> torch.Tensor:
    mlp = layer.mlp
    inter = mlp.down_proj.weight.shape[1]
    m = mlp.act_fn(gu[..., :inter]) * gu[..., inter:]
    return m if down is None else F.linear(m, down)


def gate_up_weight(layer) -> torch.Tensor:
    return torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], 0)


def shift_prev(a: torch.Tensor) -> torch.Tensor:
    """``a_{t-1}`` per position (zeros at position 0); ``a`` is (B, T, d)."""
    return torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1)


def stale_attn(layer, h: torch.Tensor, h_prev: torch.Tensor, pe) -> torch.Tensor:
    """Layer ``l``'s attention output with the *current* token's q, k, v from the previous layer's input
    ``h_prev`` (``h_(l-1)``, plaintext on the client before trip ``l - 1`` returns) and the earlier tokens' k, v exact
    (from ``h``, the client's KV cache): what the client can compute before the trip that starts layer ``l``.
    (B, T, d) in, float32 out (after ``o_proj``)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    att = layer.self_attn
    dt = layer.input_layernorm.weight.dtype
    B, T, _ = h.shape
    hd = att.head_dim
    nh = att.q_proj.weight.shape[0] // hd
    nkv = att.k_proj.weight.shape[0] // hd
    xe, xs = layer.input_layernorm(h.to(dt)), layer.input_layernorm(h_prev.to(dt))

    def proj(lin, x, n, norm=None):
        y = lin(x).view(B, T, n, hd)
        if norm is not None:
            y = norm(y)
        return y.transpose(1, 2)

    qn, kn = getattr(att, "q_norm", None), getattr(att, "k_norm", None)
    q = proj(att.q_proj, xs, nh, qn)
    ke, ks = proj(att.k_proj, xe, nkv, kn), proj(att.k_proj, xs, nkv, kn)
    ve, vs = proj(att.v_proj, xe, nkv), proj(att.v_proj, xs, nkv)
    cos, sin = pe
    q, ke = apply_rotary_pos_emb(q, ke, cos, sin)
    _, ks = apply_rotary_pos_emb(ks, ks, cos, sin)
    rep = nh // nkv
    ke, ks, ve, vs = (t.repeat_interleave(rep, 1).float() for t in (ke, ks, ve, vs))
    q = q.float() * float(getattr(att, "scaling", hd ** -0.5))
    sc = q @ ke.transpose(-1, -2)
    sc = sc.masked_fill(torch.ones(T, T, dtype=torch.bool, device=h.device).triu(0), float("-inf"))
    full = torch.cat([sc, (q * ks).sum(-1, keepdim=True)], -1).softmax(-1)
    o = full[..., :T] @ ve + full[..., T:] * vs
    o = o.transpose(1, 2).reshape(B, T, nh * hd)
    return F.linear(o.to(dt), att.o_proj.weight, att.o_proj.bias).float()


class Surrogate:
    """One converted layer: the MLP input / gate_up / down replacement of a form (tensors float32, on device)."""

    def __init__(self, form: str):
        self.form = form
        self.base = form.removesuffix("Dl").removesuffix("D") if form.endswith(("D", "Dl")) else form
        self.c: torch.Tensor | None = None  # mean / ridge bias (d)
        self.P: torch.Tensor | None = None  # ridge (d, d)
        self.G: torch.Tensor | None = None  # (2I, f) gate_up on features, f = d (+ d) + 1
        self.down: torch.Tensor | None = None  # (d, I)
        self.diag: dict = {}

    def features(self, h: torch.Tensor, a_prev: torch.Tensor | None, eps: float) -> torch.Tensor:
        """``[h; a_prev] / rms(h)`` and a constant 1 (float32)."""
        r = rinv(h, eps)
        parts = [h.float() * r]
        if self.base == "Gprev":
            assert a_prev is not None
            parts.append(a_prev.float() * r)
        parts.append(torch.ones_like(r))
        return torch.cat(parts, -1)

    def gate_up(self, norm: nn.Module, wgu: torch.Tensor, h: torch.Tensor, a: torch.Tensor,
                eps: float, ctx: dict | None = None) -> torch.Tensor:
        """Pre-activations ``[gate | up]`` of the converted layer (float32); ``norm`` / ``wgu`` the layer's original
        post-attention norm and gate_up weight; ``a`` the exact attention output (B, T, d) (only ``a_{t-1}`` is used,
        by ``Gprev``)."""
        dt = wgu.dtype
        if self.base in ("G", "Gprev"):
            assert self.G is not None
            x = self.features(h, shift_prev(a) if self.base == "Gprev" else None, eps)
            return F.linear(x.to(dt), self.G.to(dt)).float()
        v = h.float()
        if self.base == "S":  # the stale attention (layer 0: h_prev = h, exact; needs the local layer-0 qkv)
            assert ctx is not None
            v = v + stale_attn(ctx["layer"], h, ctx["h_prev"].to(h.device), ctx["pe"])
        elif self.base == "T":  # fully stale: this layer's attention on the previous layer's input (all positions)
            assert ctx is not None
            hp = ctx["h_prev"].to(h.device)
            v = v + attn_out(ctx["layer"], hp, ctx["pe"], causal_mask(hp.shape[1], ctx["layer"].input_layernorm.weight.dtype, hp.device))
        elif self.base == "ridge":
            v = v + F.linear(v, self.P) + self.c
        elif self.base == "mean":
            v = v + self.c
        return F.linear(norm(v.to(dt)), wgu).float()

    def down_w(self, wd: torch.Tensor) -> torch.Tensor:
        return (self.down if self.down is not None else wd).to(wd.dtype)


class _SurrogateNorm(nn.Module):
    """Replaces ``post_attention_layernorm`` of a converted layer in an HF model: returns the converted MLP's
    pre-activations from the layer input (stashed by a pre-hook) and ``u = h + a`` (the norm's input); the layer's
    ``mlp`` is replaced by :class:`_SurrogateMLP` (SiLU * up, then the possibly refit down)."""

    def __init__(self, norm: nn.Module, wgu: torch.Tensor, s: Surrogate, eps: float):
        super().__init__()
        self.norm, self.s, self.eps = norm, s, eps
        self.wgu = nn.Parameter(wgu, requires_grad=False)
        self.stash: torch.Tensor | None = None
        self.layer: list = []
        self.shared: dict = {}
        self.idx = -1

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.stash
        assert h is not None
        a = u.float() - h.float()
        ctx = None
        if self.s.base in ("S", "T"):
            ctx = {"layer": self.layer[0], "pe": self.shared["pe"],
                   "h_prev": self.shared["in"].get(self.idx - 1, h)}
        return self.s.gate_up(self.norm, self.wgu, h, a, self.eps, ctx).to(u.dtype)


class _SurrogateMLP(nn.Module):
    def __init__(self, mlp: nn.Module, down: torch.Tensor):
        super().__init__()
        self.act_fn = mlp.act_fn
        self.down = nn.Parameter(down, requires_grad=False)

    def forward(self, gu: torch.Tensor) -> torch.Tensor:
        inter = self.down.shape[1]
        return F.linear(self.act_fn(gu[..., :inter]) * gu[..., inter:], self.down)


def install(model, surr: dict[int, Surrogate]) -> None:
    """Patch an HF model in place: every layer in ``surr`` becomes its converted form."""
    layers = model.model.layers
    shared: dict = {"in": {}, "pe": None}
    if any(s.base in ("S", "T") for s in surr.values()):  # every layer's input (the stale attention reads h_(l-1))
        for j, layer in enumerate(layers):
            def pre_all(mod, args, kwargs, j=j):
                shared["in"][j] = args[0] if args else kwargs["hidden_states"]
                shared["pe"] = kwargs.get("position_embeddings", shared["pe"])

            layer.register_forward_pre_hook(pre_all, with_kwargs=True)
    for i, s in surr.items():
        layer = layers[i]
        dev = next(layer.parameters()).device
        eps = _norm_eps(layer.post_attention_layernorm)
        for name in ("c", "P", "G", "down"):
            t = getattr(s, name)
            if t is not None:
                setattr(s, name, t.to(dev))
        wgu = gate_up_weight(layer).detach() if s.base not in ("G", "Gprev") else torch.empty(0, device=dev)
        down = s.down_w(layer.mlp.down_proj.weight.detach()).clone()
        sn = _SurrogateNorm(layer.post_attention_layernorm, wgu, s, eps)
        sn.layer, sn.shared, sn.idx = [layer], shared, i
        smlp = _SurrogateMLP(layer.mlp, down)
        layer.post_attention_layernorm = sn
        layer.mlp = smlp

        def pre(mod, args, kwargs, sn=sn):
            sn.stash = args[0] if args else kwargs["hidden_states"]

        layer.register_forward_pre_hook(pre, with_kwargs=True)


# ---- closed-form fits ----------------------------------------------------------------------------------------
class Gram:
    """Accumulates ``X^T X``, ``X^T Y`` and ``sum |Y|^2`` for fit (0) and held-out (1) rows."""

    def __init__(self, f: int, o: int, dev, dt=torch.float32):
        self.xx = [torch.zeros(f, f, device=dev, dtype=dt) for _ in range(2)]
        self.xy = [torch.zeros(f, o, device=dev, dtype=dt) for _ in range(2)]
        self.yy = [0.0, 0.0]
        self.n = [0, 0]

    def add(self, x: torch.Tensor, y: torch.Tensor, split: int) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        y = y.reshape(-1, y.shape[-1]).float()
        self.xx[split].addmm_(x.t(), x)
        self.xy[split].addmm_(x.t(), y)
        self.yy[split] += float(y.pow(2).sum())
        self.n[split] += x.shape[0]


def ridge_fit(g: Gram, w0t: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    """``W^T = (Sxx + lam I)^-1 (Sxy + lam W0^T)`` (prior ``W0``; zeros if None) on the fit rows,
    ``lam = alpha * mean diag Sxx`` with ``alpha`` minimizing the held-out error (one eigendecomposition serves
    every ``alpha``; the prior itself is kept if nothing beats it). Returns ``W^T`` (f, o) float32 and diagnostics."""
    dev = g.xx[0].device
    f = g.xx[0].shape[0]
    if f > CHOL_MIN:
        return ridge_fit_chol(g, w0t)
    if dev.type == "cuda" and f * g.xy[0].shape[1] > HOST_SOLVE_ELEMS:
        # a wide output (the G fit's 2I columns at 7B: ~1 GiB per fp64 copy) next to the weights on one T4 ran out
        # of memory (Kaggle run pgw-surrogate-7b v2): solve on the host (fp64 eigh of a small f x f Gram)
        g.xx, g.xy = [x.cpu() for x in g.xx], [x.cpu() for x in g.xy]
        w, diag = ridge_fit(g, None if w0t is None else w0t.cpu())
        return w.to(dev), diag
    big = f > 6144
    wt = torch.float32 if big else torch.float64
    xx_t = g.xx[0].to(wt)
    md = float(torch.diagonal(xx_t).mean())
    lam_ev, Q = torch.linalg.eigh(xx_t / md)
    del xx_t
    w0 = torch.zeros(f, g.xy[0].shape[1], device=dev, dtype=wt) if w0t is None else w0t.to(dev, wt)
    qb = Q.t() @ (g.xy[0].to(wt) / md)
    qw = Q.t() @ w0
    xx_v, xy_v = g.xx[1].to(wt), g.xy[1].to(wt)

    def solve(al):
        return Q @ ((qb + al * qw) / (lam_ev.clamp(min=0) + al)[:, None])

    def err(w):
        return float((w * (xx_v @ w)).sum() - 2 * (w * xy_v).sum()) + g.yy[1]

    e0 = err(w0)
    best = None
    for al in ALPHAS:
        if big and al < 1e-5:
            continue
        e = err(solve(al))
        if math.isfinite(e) and (best is None or e < best[1]):
            best = (al, e)
    if best is None or best[1] >= e0:
        best, w = (float("inf"), e0), w0
    else:
        w = solve(best[0])
    yy = max(g.yy[1], 1e-30)
    return w.float(), {"alpha": best[0], "val_err_prior": e0 / yy, "val_err": best[1] / yy, "n": list(g.n)}


#: Features above this width take :func:`ridge_fit_chol` (the eigendecomposition's workspace of a 9728- or
#: 18944-wide Gram ran out of T4 memory).
CHOL_MIN = int(os.environ.get("PGW_SURROGATE_CHOL_MIN", "8192"))
#: Fits with more ``features x outputs`` than this run on the host (see :func:`ridge_fit`).
HOST_ALPHAS = [float(x) for x in os.environ.get("PGW_SURROGATE_HOST_ALPHAS", "0.1,0.3,1,3,10,30").split(",")]
HOST_SOLVE_ELEMS = int(os.environ.get("PGW_SURROGATE_HOST_SOLVE_ELEMS", str(48 << 20)))


def ridge_fit_chol(g: Gram, w0t: torch.Tensor | None) -> tuple[torch.Tensor, dict]:
    """:func:`ridge_fit` for wide features without an eigendecomposition: one fp32 Cholesky factorization per
    ``alpha`` (``cholesky_ex``; an ``alpha`` whose factorization fails is skipped), the fit Gram normalized in
    place: about three ``f x f`` matrices of memory. Same objective, prior and selection rule."""
    dev = g.xx[0].device
    f = g.xx[0].shape[0]
    home = dev
    if dev.type == "cuda":
        # the factor, its normalized Gram and the held-out Gram stay resident, plus the right-hand sides: solve on
        # the host when that does not fit next to the weights (an OOM retry leaks the failed frame's tensors)
        need = 2 * f * f * 4 + 4 * f * int(g.xy[0].shape[1]) * 4
        if torch.cuda.mem_get_info(dev)[0] < need + (512 << 20):
            log(f"  ridge fit f={f}: solving on the host (GPU memory)")
            g.xx, g.xy = [x.cpu() for x in g.xx], [x.cpu() for x in g.xy]
            torch.cuda.empty_cache()
            dev = torch.device("cpu")
    A = g.xx[0]  # normalized in place (not used afterwards)
    md = float(torch.diagonal(A).mean())
    A.div_(md)
    w0 = torch.zeros(f, g.xy[0].shape[1], device=dev) if w0t is None else w0t.to(dev, torch.float32)
    b = g.xy[0].div_(md)
    xx_v, xy_v = g.xx[1], g.xy[1]
    g.xx, g.xy = [], []  # the caller's Gram is consumed (references dropped so a host fallback frees the GPU)

    def core(A, b, w0, xx_v, xy_v, alphas):
        def err(w):
            return float((w * (xx_v @ w)).sum() - 2 * (w * xy_v).sum()) + g.yy[1]

        e0 = err(w0)
        best: tuple[float, float] | None = None
        best_w = None
        for al in alphas:
            A.diagonal().add_(al)
            try:
                Lc, info = torch.linalg.cholesky_ex(A)
            finally:
                A.diagonal().sub_(al)
            if int(info) != 0:
                del Lc
                continue
            w = torch.cholesky_solve(b + al * w0, Lc)
            del Lc
            e = err(w)
            if math.isfinite(e) and (best is None or e < best[1]):
                best, best_w = (al, e), w
            else:
                del w
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return e0, best, best_w

    # host: fewer factorizations (each ~40 s at f = 18944 on 4 cores), around the optimum the 7B fits found (the
    # largest of 1e-3..1 every time, v4): extended to 30
    alphas = [a for a in ALPHAS if a >= 1e-5] if dev.type == "cuda" else list(HOST_ALPHAS)
    e0, best, best_w = core(A, b, w0, xx_v, xy_v, alphas)
    del A, b, xx_v, xy_v
    if best is None or best_w is None or best[1] >= e0:
        best, best_w = (float("inf"), e0), w0
    best_w = best_w.to(home)
    yy = max(g.yy[1], 1e-30)
    return best_w.float(), {"alpha": best[0], "val_err_prior": e0 / yy, "val_err": best[1] / yy, "n": list(g.n),
                            "solver": "cholesky"}


def _ldev(layer) -> torch.device:
    return next(layer.parameters()).device


def _multi_device(model) -> bool:
    return len({str(p.device) for p in model.parameters()}) > 1


# ---- calibration (lockstep teacher / student over the calibration tokens) ----------------------------------------
def _chunks(N: int, bs: int):
    for s in range(0, N, bs):
        yield s, min(N, s + bs)


@torch.no_grad()
def calibrate(model, data: torch.Tensor, plan: dict[int, str], args, *, score_only: bool = False) -> dict:
    """Fit the converted layers ``plan`` ({layer: form}) layer by layer.

    State per calibration sequence (model dtype, as the HF forward keeps it): the teacher residual ``hT`` and the
    student residual ``hS``. With ``score_only`` the student is the teacher (no drift) and every layer gets the
    local error of the ``zero`` and ``G`` surrogates on held-out sequences (the selection scores). Sequences are
    split 90 / 10 into fit and held-out rows (the ridge strength is picked on the held-out rows).
    Returns ``{layer: Surrogate}`` (or ``{layer: scores}``)."""
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    N, T = data.shape
    nval = max(1, N // 10)
    split = [0] * (N - nval) + [1] * nval
    bs = args.calib_batch
    sdev = torch.device("cpu") if _multi_device(model) else dev  # where the per-sequence states live
    hT = torch.cat([model.model.embed_tokens(data[s:e].to(dev)).to(sdev) for s, e in _chunks(N, bs)])
    hS = hT if score_only else hT.clone()
    pes: dict = {}
    masks: dict = {}
    aS = torch.empty_like(hS)
    stale = any(f.startswith(("S", "T")) for f in plan.values())
    hP = hS.clone() if stale else None  # the student's input of the previous layer (the stale attention's h_prev)
    out: dict[int, Surrogate] = {}
    scores: dict[int, dict] = {}
    d = hT.shape[2]
    for li, layer in enumerate(model.model.layers):
        ldev = _ldev(layer)
        if str(ldev) not in pes:
            x0 = hT[:1].to(ldev)
            pes[str(ldev)] = model.model.rotary_emb(x0, torch.arange(T, device=ldev)[None])
            masks[str(ldev)] = causal_mask(T, dt, ldev)
        pe, mask = pes[str(ldev)], masks[str(ldev)]

        def X(t, ldev=ldev):
            return t.to(ldev, non_blocking=True)

        norm2 = layer.post_attention_layernorm
        eps = _norm_eps(norm2)
        Wgu = gate_up_weight(layer)
        Wd = layer.mlp.down_proj.weight
        g2 = norm2.weight.float()
        form = "G" if score_only else plan.get(li)
        s_ = Surrogate(form) if form else None

        def seq_gu(u, norm2=norm2, Wgu=Wgu):
            return F.linear(norm2(u.to(dt)), Wgu)

        # pass 1: the teacher's layer, the student's attention, the surrogate's grams
        gG = gR = None
        if s_ is not None and s_.base in ("G", "Gprev"):
            gG = Gram(d * (2 if s_.base == "Gprev" else 1) + 1, Wgu.shape[0], ldev)
        if s_ is not None and s_.base == "ridge":
            gR = Gram(d + 1, d, ldev)
        g_mean = torch.zeros(d, device=ldev, dtype=torch.float64)
        hT_next = None if score_only else torch.empty_like(hT)
        for s, e in _chunks(N, bs):
            if not score_only:
                hTc = X(hT[s:e])
                uT = hTc.float() + attn_out(layer, hTc, pe, mask)
                hT_next[s:e] = (uT + F.linear(mlp_from_gu(layer, seq_gu(uT)), Wd).float()).to(dt).to(sdev)
            hSc = X(hS[s:e])
            a_c = attn_out(layer, hSc, pe, mask).to(dt)
            aS[s:e] = a_c.to(sdev)
            if s_ is None:
                continue
            a = a_c.float()
            h = hSc
            u = h.float() + a
            for j in range(s, e):
                sp, k = split[j], j - s
                if gG is not None:
                    x = s_.features(h[k:k + 1], shift_prev(a[k:k + 1]) if s_.base == "Gprev" else None, eps)
                    gG.add(x, seq_gu(u[k:k + 1]), sp)
                if gR is not None:
                    gR.add(torch.cat([h[k].float(), torch.ones_like(a[k][:, :1])], -1), a[k], sp)
                if sp == 0:
                    g_mean += a[k].double().sum(0)
        if s_ is not None:
            if s_.base == "mean":
                s_.c = (g_mean / ((N - nval) * T)).float()
            elif s_.base == "ridge":
                wt, s_.diag["ridge"] = ridge_fit(gR, None)
                s_.P, s_.c = wt[:-1].t().contiguous(), wt[-1].contiguous()
            elif gG is not None:
                w0 = torch.zeros(Wgu.shape[0], gG.xx[0].shape[0], device=ldev)
                w0[:, :d] = Wgu.float() * g2[None, :]  # the plain parallel layer's gate_up on h / rms(h)
                wt, s_.diag["G"] = ridge_fit(gG, w0.t())
                s_.G = wt.t().contiguous()
            del gG, gR
        # pass 2: the down refit's grams, or the selection scores
        gD = None
        if s_ is not None and not score_only and s_.form.endswith(("D", "Dl")):
            gD = Gram(Wd.shape[1], d, ldev)
        sc = {"err_zero": 0.0, "err_G": 0.0, "n": 0}
        if score_only or gD is not None:
            for s, e in _chunks(N, bs):
                if score_only and split[e - 1] == 0:
                    continue
                a, h = X(aS[s:e]).float(), X(hS[s:e])
                u = h.float() + a
                m_seq = mlp_from_gu(layer, seq_gu(u))
                ctx = {"layer": layer, "pe": pe, "h_prev": X(hP[s:e])} if stale else None
                m = mlp_from_gu(layer, s_.gate_up(norm2, Wgu, h, a, eps, ctx).to(dt))
                if score_only:
                    ref = F.linear(m_seq, Wd).float()
                    y_g = F.linear(m, Wd).float()
                    y_0 = F.linear(mlp_from_gu(layer, seq_gu(h)), Wd).float()
                    nrm = (u + ref).pow(2).sum(-1)  # |h_(l+1)|^2 per token
                    sel = torch.tensor(split[s:e], device=ldev) == 1
                    sc["err_G"] += float(((y_g - ref).pow(2).sum(-1) / nrm)[sel].sum())
                    sc["err_zero"] += float(((y_0 - ref).pow(2).sum(-1) / nrm)[sel].sum())
                    sc["n"] += int(sel.sum()) * T
                else:
                    tgt = (F.linear(m_seq, Wd).float() if s_.form.endswith("Dl")
                           else X(hT_next[s:e]).float() - u)
                    for j in range(s, e):
                        gD.add(m[j - s], tgt[j - s], split[j])
            if gD is not None:
                wt, s_.diag["D"] = ridge_fit(gD, Wd.float().t())
                s_.down = wt.t().contiguous()
                del gD
        if score_only:
            scores[li] = {"err_zero": sc["err_zero"] / sc["n"], "err_G": sc["err_G"] / sc["n"], **s_.diag["G"]}
            log(f"  score layer {li}: err_zero {scores[li]['err_zero']:.3e} err_G {scores[li]['err_G']:.3e} "
                f"G alpha {s_.diag['G']['alpha']:.0e} val err {s_.diag['G']['val_err']:.3f} "
                f"(prior {s_.diag['G']['val_err_prior']:.3f})")
        # pass 3: advance the student (the teacher is the student when scoring)
        for s, e in _chunks(N, bs):
            a, h = X(aS[s:e]).float(), X(hS[s:e])
            u = h.float() + a
            if s_ is None or score_only:
                y = F.linear(mlp_from_gu(layer, seq_gu(u)), Wd).float()
            else:
                ctx = {"layer": layer, "pe": pe, "h_prev": X(hP[s:e])} if stale else None
                y = F.linear(mlp_from_gu(layer, s_.gate_up(norm2, Wgu, h, a, eps, ctx).to(dt)),
                             s_.down_w(Wd)).float()
            if hP is not None:
                hP[s:e] = hS[s:e]
            hS[s:e] = (u + y).to(dt).to(sdev)
        if not score_only:
            hT.copy_(hT_next)
            del hT_next
        if s_ is not None and not score_only:
            out[li] = s_
            gap = 0.0
            for s, e in _chunks(N, bs):
                gap += float(((X(hS[s:e]).float() - X(hT[s:e]).float()).pow(2).sum(-1)
                              / X(hT[s:e]).float().pow(2).sum(-1)).sum())
            s_.diag["drift"] = gap / (N * T)
            dg = " ".join(f"{k} a={v['alpha']:.0e} val {v['val_err']:.3f}/{v['val_err_prior']:.3f}"
                          for k, v in s_.diag.items() if isinstance(v, dict))
            log(f"  fit layer {li} {s_.form}: {dg}; student drift |hS - hT|^2/|hT|^2 {s_.diag['drift']:.3e}")
    return scores if score_only else out


@torch.no_grad()
def lockstep_logits(model, x: torch.Tensor, surr: dict[int, Surrogate] | None = None) -> torch.Tensor:
    """Logits of the lockstep layer application (the calibration's arithmetic) on an *unpatched* model, with the
    converted layers ``surr``: the reference the patched HF model must reproduce."""
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    x = x.to(dev)
    T = x.shape[1]
    h = model.model.embed_tokens(x)
    pe = model.model.rotary_emb(h, torch.arange(T, device=dev)[None])
    mask = causal_mask(T, dt, dev)
    h_prev = None
    for i, layer in enumerate(model.model.layers):
        ldev = _ldev(layer)
        if h.device != ldev:
            h = h.to(ldev)
            h_prev = None if h_prev is None else h_prev.to(ldev)
            pe = tuple(t.to(ldev) for t in pe)
            mask = mask.to(ldev)
        norm2, Wgu, Wd = layer.post_attention_layernorm, gate_up_weight(layer), layer.mlp.down_proj.weight
        a = attn_out(layer, h, pe, mask).to(dt).float()
        u = h.float() + a
        s_ = (surr or {}).get(i)
        if s_ is None:
            y = F.linear(mlp_from_gu(layer, F.linear(norm2(u.to(dt)), Wgu)), Wd).float()
        else:
            ctx = {"layer": layer, "pe": pe, "h_prev": h if h_prev is None else h_prev}
            y = F.linear(mlp_from_gu(layer, s_.gate_up(norm2, Wgu, h, a, _norm_eps(norm2), ctx).to(dt)),
                         s_.down_w(Wd)).float()
        h_prev = h
        h = (u + y).to(dt)
    return model.lm_head(model.model.norm(h.to(_ldev(model.model.norm)))
                         .to(_ldev(model.lm_head))).float()


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    b = b.float().to(a.device)
    return float((a.float() - b).abs().max() / b.abs().max())


class _Rows:
    def __init__(self, t: torch.Tensor):
        self.t = t

    def __getitem__(self, idx) -> torch.Tensor:  # chat_agreement reads logits[0, plen - 1:-1]: the cached rows
        return self.t


class CachedTeacher(nn.Module):
    """Stands in for the teacher in ``depth_prune_heal.chat_agreement``: the teacher's fp16 logits of each chat item's
    answer rows, computed once (the teacher runs in fp16, so the values are the same)."""

    def __init__(self, teacher, items):
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.cache = {}
        dev = next(teacher.parameters()).device
        with torch.no_grad():
            for ids, plen in items:
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    lg = teacher(input_ids=torch.tensor([ids], device=dev)).logits[0, plen - 1:-1]
                self.cache[tuple(ids)] = lg.half().cpu()

    def forward(self, input_ids):
        class _Out:
            pass

        o = _Out()
        o.logits = _Rows(self.cache[tuple(input_ids[0].tolist())])
        return o


# ---- driver ------------------------------------------------------------------------------------------------------
def load(args, dev):
    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(vocab_size=args.smoke_vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                          max_position_embeddings=2048)
        torch.manual_seed(0)
        m = Qwen2ForCausalLM(cfg)
        return m.to(dev)
    from transformers import AutoModelForCausalLM

    dt = torch.float16 if str(dev).startswith("cuda") else torch.float32
    kw: dict = {"attn_implementation": "sdpa"}
    if getattr(args, "device_map", "") and torch.cuda.device_count() > 1:  # dispatched over the GPUs (7B on T4 x 2)
        n = torch.cuda.device_count()
        kw["device_map"] = "auto"
        kw["max_memory"] = {i: args.gpu_mem for i in range(n)} | {"cpu": "24GiB"}
    try:
        m = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dt, **kw)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dt, **kw)
    return (m if "device_map" in kw else m.to(dev)).eval()


def parse_cfg(c: str, L: int) -> tuple[str, int]:
    form, _, frac = c.partition("@")
    n = L if not frac else round(L * float(frac) / 100)
    return form, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--configs", default="zero@100,G@100,GD@100")
    ap.add_argument("--save", default="", help="comma-separated configs whose fitted tensors are saved")
    ap.add_argument("--out", default="out_surrogate")
    ap.add_argument("--dev", default="cuda:0")
    ap.add_argument("--teacher-dev", default=None)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-cal-web", type=int, default=48)
    ap.add_argument("--n-cal-chat", type=int, default=48)
    ap.add_argument("--n-chat-train", type=int, default=200)
    ap.add_argument("--n-chat-eval", type=int, default=150)
    ap.add_argument("--n-ppl-docs", type=int, default=400)
    ap.add_argument("--n-mc", type=int, default=600)
    ap.add_argument("--mc", default="mmlu,hellaswag")
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--calib-batch", type=int, default=4)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--cache-teacher", action="store_true",
                    help="keep the teacher's chat-eval logits in host memory (fp16) and free the teacher: one GPU")
    ap.add_argument("--order", default="", help="comma-separated layer order (skips the scoring pass)")
    ap.add_argument("--original-eval", default="", help="JSON eval of the original from an earlier run (skips it)")
    ap.add_argument("--device-map", action="store_true",
                    help="dispatch the model over every visible GPU (device_map, --gpu-mem each; states on the host)")
    ap.add_argument("--gpu-mem", default="8GiB")
    ap.add_argument("--save-fp32", action="store_true", help="save the fitted tensors as float32 (default fp16)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-vocab", type=int, default=151936)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dph.LOG = open(os.path.join(args.out, "log.txt"), "a")
    from transformers import AutoTokenizer

    dev = args.dev if torch.cuda.is_available() else "cpu"
    tdev = args.teacher_dev or dev
    if not torch.cuda.is_available():
        tdev = "cpu"
    tok = AutoTokenizer.from_pretrained(args.model if not args.smoke else "Qwen/Qwen2.5-0.5B-Instruct",
                                        revision=None if args.smoke else args.revision)
    sep = tok.eos_token_id
    rev_sha = args.revision
    if not args.smoke:
        try:
            from huggingface_hub import model_info

            rev_sha = model_info(args.model, revision=args.revision).sha
        except Exception as exc:  # record what we have
            log(f"revision lookup failed: {exc}")
    log(f"model {args.model} @ {rev_sha} student {dev} teacher {tdev}")
    # data: the harness's selection (same files, seeds and order)
    n_web_docs = 6 * args.n_cal_web
    if args.smoke:
        rnd = random.Random(0)
        words = "the a model layer token round trip client provider mask attention gate norm".split()
        docs = [" ".join(rnd.choice(words) for _ in range(1500)) for _ in range(args.n_ppl_docs + n_web_docs)]
        chat_train_p = [f"Tell me about item {i}." for i in range(args.n_chat_train)]
        chat_eval_p = [f"Explain topic {i} briefly." for i in range(args.n_chat_eval)]
    else:
        docs = dph.fineweb_docs(args.n_ppl_docs + n_web_docs)
        chat_train_p = dph.ultrachat_prompts("train_sft", args.n_chat_train, seed=1)
        chat_eval_p = dph.ultrachat_prompts("test_sft", args.n_chat_eval, seed=2)
    ppl_docs, train_docs = docs[: args.n_ppl_docs], docs[args.n_ppl_docs:]
    ppl_data = torch.stack([torch.tensor(t[: args.seq_len]) for t in
                            (tok(d, add_special_tokens=False)["input_ids"] for d in ppl_docs) if len(t) >= args.seq_len])
    teacher = load(args, tdev)
    if args.smoke:
        teacher = teacher.to(tdev).eval()
    ans_eval = dph.teacher_answers(teacher, tok, chat_eval_p, args.answer_tokens, args.gen_batch)
    ans_train = dph.teacher_answers(teacher, tok, chat_train_p, args.answer_tokens, args.gen_batch)
    chat_eval = [dph.chat_ids(tok, p, a) for p, a in zip(chat_eval_p, ans_eval)]
    chat_train = [dph.chat_ids(tok, p, a)[0] for p, a in zip(chat_train_p, ans_train)]
    web = [t for t in (tok(d, add_special_tokens=False)["input_ids"] for d in train_docs)]
    cal_web = dph.pack(web, args.seq_len, sep)[: args.n_cal_web]
    cal_chat = dph.pack(chat_train, args.seq_len, sep)[: args.n_cal_chat]
    cal = torch.cat([cal_web, cal_chat])
    cal = cal[torch.randperm(len(cal), generator=torch.Generator().manual_seed(4))]
    log(f"calibration: {len(cal_web)} FineWeb-Edu + {len(cal_chat)} chat sequences x {args.seq_len} tokens; "
        f"ppl eval {len(ppl_data)} docs; chat eval {len(chat_eval)}")
    mc = {}
    if not args.smoke and args.mc:
        try:
            sets = dph.mc_sets(args.n_mc)
            mc = {k: v for k, v in sets.items() if k in args.mc.split(",")}
        except Exception as exc:
            log(f"multiple-choice sets failed to load: {type(exc).__name__}: {exc}")
    ev = {"ppl": ppl_data, "bs": 1, "chat": chat_eval, "mc": mc, "sample_prompts": chat_eval_p[: args.samples],
          "sample_tokens": 64}
    L = teacher.config.num_hidden_layers
    results = {"model": args.model, "revision": rev_sha, "layers": L, "args": vars(args), "configs": []}
    if True:
        with torch.no_grad():
            results["lockstep_rel_err"] = rel_err(lockstep_logits(teacher, cal[:2]),
                                                  teacher(input_ids=cal[:2].to(tdev)).logits)
        log(f"lockstep plumbing check: max rel logit err {results['lockstep_rel_err']:.2e}")
    t1 = time.time()
    if args.order:  # the layer order of an earlier run's scoring pass (the same data selection and seeds)
        order = [int(x) for x in args.order.split(",")]
        if sorted(order) != list(range(L)):
            raise SystemExit("--order must list every layer once")
        rank = {"zero": order, "fit": order}
        results["order_given"] = order
    else:
        scores = calibrate(teacher, cal, {}, args, score_only=True)
        results["scores"] = scores
        results["score_minutes"] = (time.time() - t1) / 60
        rank = {"zero": sorted(range(L), key=lambda i: scores[i]["err_zero"]),
                "fit": sorted(range(L), key=lambda i: scores[i]["err_G"])}
    log(f"layer order zero {rank['zero']}; fitted {rank['fit']}")

    ref_model = {"m": teacher}

    def evaluate(model, label):
        ev2 = dict(ev)
        r = dph.evaluate(model, ref_model["m"], tok, ev2, label)
        return r

    if args.original_eval:  # an earlier run's numbers of the original (same harness, data and seeds)
        base = json.loads(args.original_eval)
        log(f"  original (given): {base}")
    else:
        base = evaluate(teacher, "original")
    results["configs"].append({"config": "original", "converted": [], "trips": 2 * L + 1, "eval": base})
    if args.cache_teacher:  # the teacher's chat logits (the only thing evaluation needs it for), then free it
        ref_model["m"] = CachedTeacher(teacher, chat_eval)
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    saves = set(c for c in args.save.split(",") if c)
    for c in [c for c in args.configs.split(",") if c]:
        form, n = parse_cfg(c, L)
        order = rank["zero"] if form == "zero" else rank["fit"]
        if form.startswith(("S", "T")):  # the stale forms need an earlier layer (the engine refuses layer 0)
            order = [i for i in order if i != 0]
        conv = sorted(order[:n])
        t1 = time.time()
        student = load(args, dev)
        if form == "zero":
            surr = {i: Surrogate("zero") for i in conv}
        else:
            surr = calibrate(student, cal, {i: form for i in conv}, args)
        cal_min = (time.time() - t1) / 60
        with torch.no_grad():
            ref = lockstep_logits(student, cal[:2], surr)
            install(student, surr)
            inst_err = rel_err(student(input_ids=cal[:2].to(dev)).logits, ref)
        log(f"  installed model vs lockstep arithmetic: max rel logit err {inst_err:.2e}")
        no_cache = form.startswith(("Gprev", "S", "T"))  # these read a_(t-1) / h_(l-1): no HF KV-cache generation
        if no_cache:
            ev["sample_prompts"], keep = [], ev["sample_prompts"]
        r = evaluate(student, f"{c} ({n}/{L} converted, {2 * L + 1 - n} trips)")
        if no_cache:
            ev["sample_prompts"] = keep
        rec = {"config": c, "form": form, "converted": conv, "n_converted": n, "trips": 2 * L + 1 - n,
               "calib_minutes": cal_min, "install_rel_err": inst_err, "eval": r,
               "fit": {i: {k: v for k, v in s.diag.items()} for i, s in surr.items()}}
        results["configs"].append(rec)
        if c in saves:
            torch.save({"model": args.model, "revision": rev_sha, "form": form, "converted": conv,
                        "layers": {i: {k: ((getattr(s, k).float() if args.save_fp32 else getattr(s, k).half()).cpu()
                                           if getattr(s, k) is not None else None)
                                       for k in ("c", "P", "G", "down")} for i, s in surr.items()}},
                       os.path.join(args.out, f"surrogate_{c.replace('@', '_')}.pt"))
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
        del student, surr, ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
