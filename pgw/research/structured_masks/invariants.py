"""Structured masks, the best-case "masked stage" evaluation, and the maximal invariants the server can compute.

Group actions per token row (fresh, independent per row and per stage):

* RMSNorm input ``x`` (gain folded away): ``x_hat = c * x[pi]``; ``pi`` uniform in S_d, ``c = +-exp(u)``,
  ``u ~ U[-a, a]``. Server: ``y_hat = x_hat / rms(x_hat)`` (with ``eps * c^2``, see ``rmsnorm_eps_note``);
  client: ``y = sign(c) * y_hat[pi^-1]``.
* softmax row ``s`` (valid keys only): ``s_hat = s[pi] + beta``; server: ``softmax(s_hat)``; client: un-permute.
* SiLU * up: ``(g_hat, u_hat) = (g[pi], c * u[pi])`` (SiLU is not homogeneous, so ``g`` cannot be scaled);
  server: ``silu(g_hat) * u_hat``; client: ``/ c``, un-permute.

These are the largest affine groups the three functions are equivariant under (Theorem 3 of the review), so this
is the *best case* for structured masking: any smaller group leaks more.

Maximal invariants (two views are in the same orbit iff their canonical forms are equal, up to ties of measure
zero): ``canon_perm_scale`` (sort after fixing the sign by the largest-magnitude entry, divide by rms),
``canon_perm_shift`` (sort descending, subtract the max), ``canon_perm`` (sort), ``canon_gate_up`` (sort the pairs
by gate, scale-normalise up).
"""
from __future__ import annotations


import torch

# ---------------------------------------------------------------------------------------------------------------
# mask sampling
# ---------------------------------------------------------------------------------------------------------------


def rand_perm(n: int, rows: int, gen: torch.Generator) -> torch.Tensor:
    return torch.argsort(torch.rand(rows, n, generator=gen), -1)


def rand_scale(rows: int, gen: torch.Generator, a: float = 3.0, signed: bool = True) -> torch.Tensor:
    c = torch.exp((torch.rand(rows, generator=gen) * 2 - 1) * a)
    if signed:
        c = c * torch.where(torch.rand(rows, generator=gen) < 0.5, -1.0, 1.0)
    return c


def inv_perm(pi: torch.Tensor) -> torch.Tensor:
    return torch.argsort(pi, -1)


def mask_res(x: torch.Tensor, gen: torch.Generator, a: float = 3.0):
    """x [N, d] -> (x_hat, pi, c)."""
    pi = rand_perm(x.shape[-1], x.shape[0], gen)
    c = rand_scale(x.shape[0], gen, a)
    return c[:, None] * torch.gather(x, -1, pi), pi, c


def mask_scores(s: torch.Tensor, gen: torch.Generator, b: float = 1e3):
    """s [N, S] (finite entries only) -> (s_hat, pi, beta)."""
    pi = rand_perm(s.shape[-1], s.shape[0], gen)
    beta = (torch.rand(s.shape[0], generator=gen) * 2 - 1) * b
    return torch.gather(s, -1, pi) + beta[:, None], pi, beta


def mask_gate_up(g: torch.Tensor, u: torch.Tensor, gen: torch.Generator, a: float = 3.0):
    pi = rand_perm(g.shape[-1], g.shape[0], gen)
    c = rand_scale(g.shape[0], gen, a)
    return torch.gather(g, -1, pi), c[:, None] * torch.gather(u, -1, pi), pi, c


# ---------------------------------------------------------------------------------------------------------------
# best-case masked evaluation of each stage (server computes the true function on the view; client decodes)
# ---------------------------------------------------------------------------------------------------------------


def masked_rmsnorm(x: torch.Tensor, eps: float, gen: torch.Generator, a: float = 3.0):
    """Returns (decoded y, server view x_hat). Exact: rms(c x) with eps c^2 equals |c| rms(x) with eps.
    Note: the server must be told eps * c^2, i.e. |c|; with eps -> 0 (or eps folded) this is moot."""
    xh, pi, c = mask_res(x, gen, a)
    yh = xh * torch.rsqrt(xh.pow(2).mean(-1, keepdim=True) + eps * (c * c)[:, None])  # server
    y = torch.sign(c)[:, None] * torch.gather(yh, -1, inv_perm(pi))  # client
    return y, xh


def masked_softmax_rows(s: torch.Tensor, gen: torch.Generator, b: float = 1e3):
    sh, pi, _ = mask_scores(s, gen, b)
    ph = torch.softmax(sh, -1)
    return torch.gather(ph, -1, inv_perm(pi)), sh


def masked_silu_mul(g: torch.Tensor, u: torch.Tensor, gen: torch.Generator, a: float = 3.0):
    gh, uh, pi, c = mask_gate_up(g, u, gen, a)
    mh = torch.nn.functional.silu(gh) * uh
    return torch.gather(mh / c[:, None], -1, inv_perm(pi)), (gh, uh)


class MaskedStages:
    """A ``stage_fn`` for ``qwen_ref.forward`` that evaluates the chosen stages on fresh structured masks.
    ``stages``: set of (stage, layer) with stage in {'rmsnorm1', 'rmsnorm2', 'softmax', 'silu_mul'}.
    Records every server view in ``self.views``."""

    def __init__(self, stages, eps: float, seed: int = 0, b_shift: float = 1e3):
        self.stages = set(stages)
        self.eps = eps
        self.gen = torch.Generator().manual_seed(seed)
        self.b = b_shift
        self.views = {}

    def __call__(self, stage, layer, x):
        from .qwen_ref import default_stage

        if (stage, layer) not in self.stages:
            return default_stage(stage, layer, x, self.eps)
        if stage in ("rmsnorm1", "rmsnorm2"):
            y, v = masked_rmsnorm(x, self.eps, self.gen)
        elif stage == "silu_mul":
            y, v = masked_silu_mul(x[0], x[1], self.gen)
        elif stage == "softmax":  # x [H, T, T] with -inf above the diagonal: mask each row's valid prefix
            H, T, _ = x.shape
            y = torch.zeros_like(x)
            v = []
            for t in range(T):
                yt, vt = masked_softmax_rows(x[:, t, : t + 1], self.gen, self.b)
                y[:, t, : t + 1] = yt
                v.append(vt)
        else:
            raise ValueError(stage)
        self.views[(stage, layer)] = v
        return y


# ---------------------------------------------------------------------------------------------------------------
# maximal invariants (what the server can compute from its view, for free)
# ---------------------------------------------------------------------------------------------------------------


def canon_perm_scale(x: torch.Tensor) -> torch.Tensor:
    """Maximal invariant of S_d x R^* on R^d minus a null set: sort(s x) / rms(x), s = sign of the largest |x_i|."""
    idx = x.abs().argmax(-1, keepdim=True)
    s = torch.sign(torch.gather(x, -1, idx))
    y = (s * x).sort(-1).values
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True))


def canon_perm_shift(s: torch.Tensor) -> torch.Tensor:
    """Maximal invariant of S_n x R (shift by beta * 1): sort descending, subtract the max."""
    y = s.sort(-1, descending=True).values
    return y - y[..., :1]


def canon_perm(x: torch.Tensor) -> torch.Tensor:
    return x.sort(-1).values


def canon_gate_up(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Maximal invariant of (pi, c) acting as (g[pi], c u[pi]): pairs sorted by g, u normalised by rms and the sign
    of its largest entry. Returns [N, 2I] (sorted g, then u in that order)."""
    o = g.argsort(-1)
    gs, us = torch.gather(g, -1, o), torch.gather(u, -1, o)
    idx = us.abs().argmax(-1, keepdim=True)
    us = us * torch.sign(torch.gather(us, -1, idx))
    us = us * torch.rsqrt(us.pow(2).mean(-1, keepdim=True))
    return torch.cat([gs, us], -1)


def quantiles(sorted_x: torch.Tensor, k: int) -> torch.Tensor:
    """k evenly spaced order statistics of an already sorted last axis (a fixed-size summary for the learner)."""
    n = sorted_x.shape[-1]
    idx = torch.linspace(0, n - 1, k).round().long()
    return sorted_x[..., idx]


def gram(X: torch.Tensor) -> torch.Tensor:
    """Maximal invariant of O(d) acting on a batch X [N, d] by X Q^T (shared rotation): the Gram matrix."""
    return X @ X.T

