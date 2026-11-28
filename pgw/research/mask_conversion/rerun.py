"""The re-run argument (review, theorem 2), executable.

A server-only procedure is a function ``P(view)`` of what the server holds. If the client's masked input is
``u = x + a`` and everything else in the view is independent of ``x``, then ``P(view with u + delta)`` is exactly
what the server would compute for data ``x + delta`` under the *same* client randomness. So a procedure that
outputs a fixed-mask ("type A") encoding ``w = F(x) + rho`` (``rho`` a function of the client's randomness only)
lets the server compute ``P(u + delta) - P(u) = F(x + delta) - F(x)`` in the clear. Zero leakage forces this to
be independent of the data, i.e. ``F`` affine with a public linear part.

This module plays the argument against the natural candidate for a server-side attention logit ``q . k``
(``q`` fresh and masked, ``k`` a cached key the client knows):

* :func:`fixed_mask_logit` is the *specification* of a type-A logit; any implementation of it lets the server
  recover ``k`` coordinate by coordinate (:func:`recover_key`);
* :func:`masked_key_logit` is what pre-sent material actually allows (``u . (k + beta)`` with a one-time
  ``beta``): its mask ``a . k + u . beta`` depends on ``u``, so it is *not* type A, and differencing yields only
  ``k_j + beta_j`` (uniform).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

MOD = 1 << 32


def _dot(x: np.ndarray, y: np.ndarray) -> int:
    return sum(int(a) * int(b) for a, b in zip(x, y, strict=True))


def fixed_mask_logit(a: np.ndarray, k: np.ndarray, rho: int) -> Callable[[np.ndarray], int]:
    """The behaviour of any server procedure that outputs q.k + rho with rho fixed before q exists."""

    def P(u: np.ndarray) -> int:
        q = (u - a) % MOD
        return (_dot(q, k) + rho) % MOD

    return P


def recover_key(P: Callable[[np.ndarray], int], u: np.ndarray) -> np.ndarray:
    """Re-run P on u + e_j: the differences are k_j."""
    base = P(u)
    out = np.empty(len(u), dtype=np.int64)
    for j in range(len(u)):
        e = np.zeros_like(u)
        e[j] = 1
        out[j] = (P((u + e) % MOD) - base) % MOD
    return out


def masked_key_logit(k_plus_beta: np.ndarray) -> Callable[[np.ndarray], int]:
    """What a server can really do with a pre-sent one-time masked key: w = u . (k + beta)."""

    def P(u: np.ndarray) -> int:
        return _dot(u, k_plus_beta) % MOD

    return P
