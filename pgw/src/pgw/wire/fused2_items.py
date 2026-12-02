"""The item table of a fused2 weight set: one item per provider trip of a pass (public, shared by both sides).

The client (its engine, mask factory and mask box) and the compute service must derive the same table, the same
item-table version and the same lane fingerprint from a weight set: the client pins the fingerprint and sizes its
masks by the table, the service serves it. This module is that shared derivation and nothing else. It was part of
``pgw.service.fused2_lane`` (which still exports every name); it lives here so that the client distribution, which
does not ship ``pgw.service``, has it. The layout of a table is described in ``pgw.service.fused2_lane``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from pgw.core.ring import RingParams

__all__ = [
    "ITEMS_V1",
    "ITEMS_V2",
    "ITEMS_V3",
    "ITEMS_V4",
    "ITEMS_V5",
    "KIND_PAIR",
    "KIND_SINGLE",
    "Fused2Item",
    "fused2_fingerprint",
    "fused2_items",
    "items_version",
    "mixed_items",
    "parallel_items",
    "plan_items",
]

KIND_PAIR = "f2pair"
KIND_SINGLE = "f2single"


@dataclass(frozen=True)
class Fused2Item:
    """One provider trip of a fused2 pass (public)."""

    name: str  # "0.qkv/f2", "3.o+3.gate_up/f2", "(L-1).down"
    k1: str
    k2: str | None
    n1: int
    m1: int
    m2: int

    @property
    def kind(self) -> str:
        return KIND_PAIR if self.k2 is not None else KIND_SINGLE

    @property
    def n(self) -> int:
        """Lane table input width (``n1 + m1`` for a pair: ``x_hat`` then ``R_hat``)."""
        return self.n1 + (self.m1 if self.k2 is not None else 0)

    @property
    def m(self) -> int:
        """Lane table output width (``m1 + m2`` for a pair: ``H_hat`` then ``Z_hat``)."""
        return self.m1 + self.m2


def parallel_items(w: Any) -> list[Fused2Item]:
    """Item table v3 of a parallel-block weight set (:class:`pgw.engine.fused_parallel.ParallelWeights`, opt-in
    prototype: one trip per layer): layer 0's ``[qkv ; gate_up]`` single, per layer the pair ``([o | down], next
    [qkv ; gate_up])``, the last layer's ``[o | down]`` single and, with the folded head, its pair with the head."""
    L = int(w.num_layers)
    s0 = w.second[0]
    out = [Fused2Item(s0.key, s0.key, None, s0.n, s0.m, 0)]
    for i in range(L):
        f = w.first[i]
        if i + 1 < L:
            s = w.second[i + 1]
            out.append(Fused2Item(f"{f.key}+{s.key}", f.key, s.key, f.n, f.m, s.m))
        else:
            out.append(Fused2Item(f.key, f.key, None, f.n, f.m, 0))
    hd = getattr(w, "head", None)
    if hd is not None:
        f = w.first[-1]
        out.append(Fused2Item(f"{f.key}+{hd.key}", f.key, hd.key, f.n, f.m, hd.m))
    return out


def mixed_items(w: Any) -> list[Fused2Item]:
    """Item table v4 of a mixed sequential / parallel weight set (:class:`pgw.engine.fused_mixed.MixedWeights`,
    opt-in): layer 0's input stage single; per sequential layer the pairs ``(o, gate_up)`` and ``(down, next input)``,
    per parallel layer the pair ``([o | down], next input)``; the last layer's end linear single and, with the folded
    head, its pair with the head. The layer map is implied by the item names (and bound by the lane fingerprint)."""
    L = int(w.num_layers)
    s0 = w.inp[0]
    out = [Fused2Item(s0.key, s0.key, None, s0.n, s0.m, 0)]
    for i in range(L):
        o, gu = w.o[i], w.gu[i]
        if o is not None and gu is not None:
            out.append(Fused2Item(f"{o.key}+{gu.key}", o.key, gu.key, o.n, o.m, gu.m))
        e = w.end[i]
        if i + 1 < L:
            q = w.inp[i + 1]
            out.append(Fused2Item(f"{e.key}+{q.key}", e.key, q.key, e.n, e.m, q.m))
        else:
            out.append(Fused2Item(e.key, e.key, None, e.n, e.m, 0))
    hd = getattr(w, "head", None)
    if hd is not None:
        e = w.end[-1]
        out.append(Fused2Item(f"{e.key}+{hd.key}", e.key, hd.key, e.n, e.m, hd.m))
    return out


def plan_items(w: Any) -> list[Fused2Item]:
    """Item table v5 of a weight set with its own trip plan (:class:`pgw.engine.fused_parallel.HybridWeights`, opt-in
    prototype: sequential and converted parallel layers): one item per ``(l1, l2)`` of ``w.trip_plan()``, in order."""
    return [Fused2Item(l1.key + ("+" + l2.key if l2 is not None else ""), l1.key, None if l2 is None else l2.key,
                       l1.n, l1.m, 0 if l2 is None else l2.m) for l1, l2 in w.trip_plan()]


def fused2_items(weights: Any) -> list[Fused2Item]:
    """The trip items of a :class:`pgw.modelpack.fused2_weights.Fused2Weights` in pass order (gateway and service
    agree); a parallel-block weight set (``first`` / ``second``) gives :func:`parallel_items`, a mixed layer map
    :func:`mixed_items`, a hybrid one (``fused_parallel.HybridWeights``, its own ``trip_plan``) :func:`plan_items`."""
    w = weights
    if hasattr(w, "layer_map") and hasattr(w, "end"):
        return mixed_items(w)
    if callable(getattr(w, "trip_plan", None)):
        return plan_items(w)
    if hasattr(w, "first") and hasattr(w, "second"):
        return parallel_items(w)
    out = [Fused2Item(w.qkv[0].key, w.qkv[0].key, None, w.qkv[0].n, w.qkv[0].m, 0)]
    for i in range(w.num_layers):
        o, gu = w.o[i], w.gu[i]
        out.append(Fused2Item(f"{o.key}+{gu.key}", o.key, gu.key, o.n, o.m, gu.m))
        d = w.down[i]
        if i + 1 < w.num_layers:
            q = w.qkv[i + 1]
            out.append(Fused2Item(f"{d.key}+{q.key}", d.key, q.key, d.n, d.m, q.m))
        else:
            out.append(Fused2Item(d.key, d.key, None, d.n, d.m, 0))
    hd = getattr(w, "head", None)
    if hd is not None:  # head_fold (item table v2): the last down's logit rows as a (down, folded head) pair
        d = w.down[-1]
        out.append(Fused2Item(f"{d.key}+{hd.key}", d.key, hd.key, d.n, d.m, hd.m))
    return out


#: Version of the fused2 item table a lane ticket offers (``fused2_items`` field): 1 = the 2026-11-23 table (2L + 1
#: items); 2 = with the folded-head pair item ``(L-1).down+L.lm_head/f2`` appended (``head_fold``). A gateway checks
#: the whole table by name and the version, so a version-1 service is refused by a head-fold gateway (fail closed).
ITEMS_V1, ITEMS_V2 = 1, 2


#: Item table v3: parallel-block weights (one pair item per layer; :func:`parallel_items`; opt-in prototype).
ITEMS_V3 = 3
#: Item table v4: a mixed sequential / parallel layer map (:func:`mixed_items`; opt-in).
ITEMS_V4 = 4
#: Item table v5: hybrid weights with closed-form surrogate tables (:func:`plan_items`; opt-in prototype).
ITEMS_V5 = 5


def items_version(weights: Any) -> int:
    """The item-table version of a fused2 weight set (2 with the folded head, 3 for parallel blocks, 4 for a mixed
    layer map, 5 for hybrid weights with surrogate tables)."""
    if callable(getattr(weights, "trip_plan", None)) and not hasattr(weights, "layer_map"):
        return ITEMS_V5
    if hasattr(weights, "layer_map") and hasattr(weights, "end"):
        return ITEMS_V4
    if hasattr(weights, "first") and hasattr(weights, "second"):
        return ITEMS_V3
    return ITEMS_V2 if getattr(weights, "head", None) is not None else ITEMS_V1


def fused2_fingerprint(weights: Any, ring: RingParams | str) -> str:
    """Lane fingerprint of a fused2 weight set: SHA-256 over the base pack fingerprint, the ring, and every
    item's public weights (``w8`` bytes and ``hmul``) in table order. 64 hex characters."""
    rp = ring if isinstance(ring, RingParams) else RingParams.from_name(ring)
    h = hashlib.sha256(b"pgw-fused2-lane-v1\0")
    h.update(str(getattr(weights, "fingerprint", "")).encode() + b"\0" + rp.name.encode() + b"\0")
    by_key = {lin.key: lin for lin in weights.all_linears()}
    for it in fused2_items(weights):
        h.update(it.name.encode() + b"\0")
        for key in (it.k1, it.k2):
            if key is None:
                continue
            lin = by_key[key]
            h.update(np.asarray(lin.w8.shape, dtype="<i8").tobytes())
            h.update(hashlib.sha256(lin.w8.contiguous().numpy().tobytes()).digest())
            hm = lin.hmul if it.k2 is not None and key == it.k1 else None
            h.update(b"\0" if hm is None
                     else hashlib.sha256(hm.to(torch.int64).numpy().astype("<i8").tobytes()).digest())
    return h.hexdigest()
