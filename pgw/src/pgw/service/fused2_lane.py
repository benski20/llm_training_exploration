"""fused2 on the service trip lane: pair items (opt-in, default off).

A fused2 weight set (``research/plans/fused2-two-trips-per-layer.md``) is served as its own lane model whose
table holds one **item** per provider trip of a pass, in trip order::

    0.qkv/f2                     single  (n = n_qkv,      m = m_qkv)
    0.o+0.gate_up/f2             pair    (n = n_o + m_o,  m = m_o + m_gu)
    0.down+1.qkv/f2              pair    (n = n_d + m_d,  m = m_d + m_qkv)
    ...
    (L-1).down                   single

A **pair item** is the op ``(x_hat, R_hat) -> (H_hat, Z_hat)`` with ``H_hat = R_hat + hmul * (W1 x_hat)`` and
``Z_hat = W2' H_hat`` (mod ``2^K``). It rides the lane unchanged: the table entry's ``n`` / ``m`` are the
concatenated widths, the request body is ``pack(x_hat) || pack(R_hat)`` (``rows * n1`` then ``rows * m1``
elements of ``K/8`` bytes) and the OK reply ``pack(H_hat) || pack(Z_hat)``. Same headers, tickets, admission,
deadlines, UDS / shared-memory / TLS transports and fallback statuses as every lane call; the provider still sees
only uniformly masked ring elements of public shapes (exactly what the socket harness carried).

Weights are public: ``w8`` of ``o`` / ``down``, their multipliers ``hmul`` and the folded ``W2'`` (``qkv/f2``,
``gate_up/f2``), from :meth:`pgw.modelpack.fused2_weights.Fused2Weights.save` (``provider_only=True``) or derived
here from the provider's own pack (:meth:`Fused2LaneEntry.from_pack`: the int8 fold with pack-time migration
multipliers).
The entry's lane fingerprint (:func:`fused2_fingerprint`) binds the base pack, the ring and every item's weights;
a gateway pins it like a pack fingerprint.

Execution: :class:`pgw.core.ring64.PairOp` per item (Triton kernels; on CUDA one graph per (item, rows) that the
native lane replays with no Python, see :func:`capture_fused2_graphs`), self-checked at start-up against the
Python-int reference (:func:`pgw.core.ring64.self_check`) and each captured graph through the native serving path
against the eager op.

Opt-in: ``PGW_SERVICE_FUSED2_WEIGHTS=/path/a.pt[,/path/b.pt]`` (provider-only weight files) or
``PGW_SERVICE_FUSED2_FROM_PACK=<migration bits>`` (derive from every loaded pack), with
``PGW_SERVICE_FUSED2_RING`` (default ``K56A12C53``). Without them nothing changes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pgw.core.errors import ConfigError, ProtocolError
from pgw.core.ring import RingParams
from pgw.core.ring64 import PairOp

__all__ = [
    "ENV_FROM_PACK",
    "ENV_RING",
    "ENV_WEIGHTS",
    "Fused2Item",
    "Fused2LaneEntry",
    "fused2_fingerprint",
    "fused2_items",
    "load_fused2_entries",
]

log = logging.getLogger(__name__)

ENV_WEIGHTS = "PGW_SERVICE_FUSED2_WEIGHTS"
ENV_FROM_PACK = "PGW_SERVICE_FUSED2_FROM_PACK"
ENV_RING = "PGW_SERVICE_FUSED2_RING"
#: With ``PGW_SERVICE_FUSED2_FROM_PACK``: ``off`` (default) the 2L + 1 item table (head on the gateway), ``on`` the
#: head-fold table only (item table v2: the client library's ``schedule = "fused"``), ``also`` both entries per pack.
ENV_HEAD = "PGW_SERVICE_FUSED2_HEAD"
DEFAULT_RING = "K56A12C53"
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


@dataclass
class Fused2LaneEntry:
    """A fused2 weight set served on the lane: its fingerprint, ring, item table and one op per item."""

    fingerprint: str
    ring: RingParams
    items: list[Fused2Item]
    ops: list[PairOp]
    device: torch.device
    base_fingerprint: str = ""
    lock: Any = field(default_factory=threading.RLock)
    #: The item table's version (:data:`ITEMS_V1` / :data:`ITEMS_V2`), offered in the lane ticket.
    items_version: int = 1
    calls: int = 0
    #: A model variant's entry (:class:`pgw.modelpack.variant.ModelVariant`) and its directory; None: a base entry.
    variant: Any = None
    variant_dir: Any = None
    #: ``{file name: (size, SHA-256)}`` of the variant directory, hashed once at start-up (the table route streams)
    variant_files: Any = None

    @classmethod
    def from_weights(cls, weights: Any, ring: RingParams | str = DEFAULT_RING, *, device: str | torch.device = "cpu",
                     max_rows: int = 8, variant: str | None = None) -> Fused2LaneEntry:
        rp = ring if isinstance(ring, RingParams) else RingParams.from_name(ring)
        if rp.k % 8 or rp.k > 64:
            raise ConfigError(f"fused2 lane: ring {rp.name} is not served (K must be a multiple of 8, <= 64)")
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:  # one spelling per device (locks and executors are per device)
            dev = torch.device("cuda", torch.cuda.current_device())
        by_key = {lin.key: lin for lin in weights.all_linears()}
        items = fused2_items(weights)
        ops = []
        for it in items:
            l1 = by_key[it.k1]
            if it.k2 is None:
                ops.append(PairOp(rp.k, l1.w8, device=dev, max_rows=max_rows, variant=variant))
            else:
                ops.append(PairOp(rp.k, l1.w8, by_key[it.k2].w8, l1.hmul, device=dev, max_rows=max_rows,
                                  variant=variant))
        return cls(fused2_fingerprint(weights, rp), rp, items, ops, dev, str(getattr(weights, "fingerprint", "")),
                   items_version=items_version(weights))

    @classmethod
    def from_pack(cls, pack: Any, migrate_bits: int = 8, ring: RingParams | str = DEFAULT_RING, *,
                  head: bool = False, **kw: Any) -> Fused2LaneEntry:
        """Derive the public fused2 weights from the provider's own pack (int8 fold, pack-time migration
        multipliers :func:`pgw.modelpack.fused2_weights.migration_multipliers`; no calibration text, no float
        checkpoint). Pure table derivation from :mod:`pgw.modelpack` (the service never imports the engine).
        ``head``: the folded LM head as the last trip's second stage (item table v2, the client library's
        ``schedule = "fused"``); the last down then takes migration multipliers too (the final norm's gain)."""
        from pgw.modelpack.fused2_weights import Fused2Weights, migration_multipliers

        mults = migration_multipliers(pack, int(migrate_bits), head=head) if migrate_bits else None
        # sigma=False: the pair op and the fingerprint use w8 and hmul only (no SVDs on the provider)
        return cls.from_weights(Fused2Weights(pack, None, multipliers=mults, sigma=False, head=head), ring, **kw)

    def table(self) -> list[tuple[int, int, str]]:
        """``[(n, m, kind)]`` for :meth:`LaneService.set_model`."""
        return [(it.n, it.m, it.kind) for it in self.items]

    def names(self) -> list[str]:
        return [it.name for it in self.items]

    def run(self, index: int, rows: int, body: bytes | bytearray | memoryview) -> bytes:
        """Eager call of item ``index`` (the lane's executor for calls without a graph)."""
        if not 0 <= index < len(self.ops):
            raise ProtocolError(f"fused2 lane: unknown item {index}")
        op = self.ops[index]
        with self.lock:
            self.calls += 1
            if rows <= op.max_rows:
                return op.run(rows, body)
            # a lane multi frame merged consecutive single items of one linear into more rows than the op's
            # buffers: the same rows in pieces (rows are independent; a pair item is never merged, see pgw-lane)
            if op.pair:
                raise ProtocolError("fused2 lane: a pair item above the op's rows")
            bpe = self.ring.k // 8
            mv = memoryview(body)
            out = bytearray()
            for a in range(0, rows, op.max_rows):
                r = min(op.max_rows, rows - a)
                out += op.run(r, mv[a * op.n1 * bpe : (a + r) * op.n1 * bpe])
            return bytes(out)

    def self_check(self) -> list[str]:
        """Kernels vs the Python-int reference on small random and extreme pairs (start-up gate)."""
        from pgw.core.ring64 import self_check

        return self_check(self.device, k=self.ring.k)


#: Opt-in: model variant directories (:mod:`pgw.modelpack.variant`: variant.json + surrogate tables), comma
#: separated. Each is served on the lane from its base pack (which the service must serve) as its own entry.
ENV_VARIANTS = "PGW_SERVICE_VARIANTS"


def _file_sha256(path: Path, chunk: int = 8 << 20) -> tuple[int, str]:
    """``(size, SHA-256 hex)`` of a file, read in chunks."""
    h = hashlib.sha256()
    n = 0
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
            n += len(b)
    return n, h.hexdigest()


#: What the service does when the memory plan says a fused lane entry (the fused schedule of a pack, a model
#: variant) does not fit its GPU next to the models already loaded: ``enforce`` (default) refuses that entry (an
#: error in the log, the reason in ``/readyz`` under ``refused`` and in the client's error; the other models are
#: served), ``strict`` refuses to start, ``warn`` logs the plan and loads it anyway (the behaviour before
#: 2026-12-01, when a 24 GB card ran out of memory after the service had reported ready).
ENV_MEMPLAN = "PGW_SERVICE_MEMPLAN"


def _memplan_mode() -> str:
    mode = os.environ.get(ENV_MEMPLAN, "enforce").strip().lower() or "enforce"
    if mode not in ("enforce", "strict", "warn"):
        raise ConfigError(f"{ENV_MEMPLAN} must be enforce, strict or warn, got {mode!r}")
    return mode


def _device_memory(device: torch.device) -> tuple[str, int, int] | None:
    """``(name, total bytes, bytes allocated by this process)`` of a CUDA device; ``None`` on the CPU (no plan)."""
    if device.type != "cuda":
        return None
    props = torch.cuda.get_device_properties(device)  # pragma: no cover - GPU only
    return str(props.name), int(props.total_memory), int(torch.cuda.memory_allocated(device))  # pragma: no cover


def _maskgen_on() -> bool:
    return os.environ.get(ENV_MASKGEN, "0").strip().lower() in ("1", "true", "yes", "on")


class MemoryGate:
    """Admits fused lane entries against the device's memory before their weights are uploaded
    (:func:`pgw.service.memplan.admit_live`): what the device holds now, what the base model still needs while
    serving (its lane graphs, serving transients, a provisioning hint block) and what the entries admitted so far
    allocate later (their lane graphs, their maskgen kernels' weight copies). Refusals are recorded in
    ``state.refused`` (``{public name: reason}``), which ``/readyz`` reports."""

    def __init__(self, state: Any, device: str | torch.device, *, max_rows: int = 8, maskgen: bool | None = None):
        self.state = state
        self.device = torch.device(device)
        self.max_rows = int(max_rows)
        self.maskgen = _maskgen_on() if maskgen is None else bool(maskgen)
        self.mode = _memplan_mode()
        # the plan below is for one device holding the base model and the entries. A registry spread over several
        # GPUs (tensor parallel, by-layer placement) holds only a part of the base model next to the entries, so
        # the plan would overstate what is taken: there it only logs (strict stays strict)
        if self.mode == "enforce" and len(getattr(getattr(state, "registry", None), "devices", ()) or ()) > 1:
            self.mode = "warn"
        self.pending = 0
        self.decisions: list[Any] = []

    def _config(self) -> tuple[Any, list[tuple[str, int, int]]]:
        from pgw.service import memplan

        reg = self.state.registry
        models = list(reg.models())
        fps = {m.fingerprint for m in models}
        lins: list[tuple[str, int, int]] = []
        for m in models:
            # a masked-head entry repeats its base's linears: count the base once, plus the head linear
            specs = m.specs if not (m.base_fingerprint and m.base_fingerprint in fps) else m.specs[-1:]
            lins += [(s.id.key, int(s.out_features), int(s.in_features)) for s in specs]
        settings = getattr(self.state, "settings", None)
        rings = tuple(RingParams.from_name(r).k for r in getattr(reg, "rings", ())) or (32,)
        cfg = memplan.MemConfig(
            masked_head=False, rings_k=rings, lane_max_rows=self.max_rows,
            cuda_graphs=bool(getattr(reg, "cuda_graphs", True)),
            graph_buckets=tuple(getattr(reg, "cuda_graph_buckets", (32, 64, 128))),
            provision_hint=bool(getattr(settings, "provision", True)))
        return cfg, lins

    def admit(self, weights: Any, name: str, *, variant: bool = False, k: int = 56) -> str | None:
        """``None`` when the entry may load, else the refusal reason (already logged and recorded). On the CPU, or
        when the plan cannot be computed, every entry is admitted."""
        from pgw.service import memplan

        try:
            mem = _device_memory(self.device)
            if mem is None:
                return None
            gpu_name, total, resident = mem
            cfg, lins = self._config()
            items = tuple((int(it.n1), int(it.m1), int(it.m2)) for it in fused2_items(weights))
            shape = memplan.LaneEntryShape(name, items, k=k, maskgen=self.maskgen, variant=variant)
            gpu = memplan.GpuSpec(gpu_name, total, True, 16, "live device")
            widest = max([n for _, _, n in lins] + [max(n1, m1) for n1, m1, _ in items])
            reserve = memplan.service_reserve_bytes(lins, gpu, cfg, n_max=widest) if lins else {}
            d = memplan.admit_live(total, resident, sum(reserve.values()), self.pending, shape, cfg)
        except ConfigError:
            raise
        except Exception as exc:  # the plan is a safeguard: a failure to compute it never stops the service
            log.warning("memory plan unavailable for %s (%s: %s); loading it unchecked", name, type(exc).__name__, exc)
            return None
        self.decisions.append(d)
        gib = float(memplan.GIB)
        held = (f"{gpu_name} ({total / gib:.2f} GiB): {resident / gib:.2f} GiB allocated, "
                f"{sum(reserve.values()) / gib:.2f} GiB reserved for the loaded models' serving ("
                + ", ".join(f"{kk} {v / gib:.2f}" for kk, v in reserve.items() if v >= 0.05 * gib)
                + f"), {self.pending / gib:.2f} GiB for admitted entries' later allocations")
        if d.fits or self.mode == "warn":
            log.log(logging.INFO if d.fits else logging.ERROR, "memory plan: %s; %s%s", d.message(gpu_name), held,
                    "" if d.fits else f"; loading it anyway ({ENV_MEMPLAN}=warn)")
            self.pending += sum(d.parts.get(p, 0) for p in memplan.ENTRY_LATER_PARTS)
            return None
        msg = d.message(gpu_name)
        log.error("memory plan: %s; %s; not served (%s=warn loads it anyway)", msg, held, ENV_MEMPLAN)
        refused = getattr(self.state, "refused", None)
        if refused is None:
            refused = {}
            try:
                self.state.refused = refused
            except Exception:  # noqa: S110 - a state object without the attribute: the log line stands
                pass
        refused[name] = msg
        if self.mode == "strict":
            raise ConfigError(f"{msg} ({ENV_MEMPLAN}=strict: the service does not start)")
        return msg


def variant_entries(state: Any, ring: RingParams, bits: int = 8, *, device: str | torch.device = "cpu",
                    max_rows: int = 8, gate: MemoryGate | None = None) -> list[Fused2LaneEntry]:
    """The lane entries of ``PGW_SERVICE_VARIANTS`` (item table v5 with the folded head), each derived from its
    verified base pack plus the verified surrogate tables (the base pack is the one the base model is served
    from: only the tables are extra). A variant whose base pack is not served is refused (logged, not served), and
    so is one whose tables do not fit the device (``gate``: :class:`MemoryGate`)."""
    from pgw.modelpack import ModelPack
    from pgw.modelpack.variant import VARIANT_FILES, hybrid_weights, load_variant

    dirs =[p.strip() for p in os.environ.get(ENV_VARIANTS, "").split(",") if p.strip()]
    out: list[Fused2LaneEntry] = []
    for d in dirs:
        v, s = load_variant(d)
        base = [m for m in state.registry.models()
                if m.pack_path is not None and not m.masked_head and m.fingerprint == v.base_fingerprint]
        if not base:
            log.error("model variant %s not served: its base pack %s is not served here", v.name,
                      v.base_fingerprint[:12])
            continue
        pack = ModelPack.open(base[0].pack_path, verify="fingerprint")
        try:
            w = hybrid_weights(pack, s, head=True, bits=bits, sigma=False)
        finally:
            pack.close()
        if gate is not None and gate.admit(w, str(v.name), variant=True, k=ring.k) is not None:
            continue  # does not fit the device: refused before any of its tables is uploaded
        e = Fused2LaneEntry.from_weights(w, ring, device=device, max_rows=max_rows)
        e.variant, e.variant_dir = v, Path(d)
        e.variant_files = {name: _file_sha256(Path(d) / name) for name in VARIANT_FILES}
        out.append(e)
        log.info("model variant %s (%s) on base %s: lane %s, %d trips per pass", v.name, v.fingerprint[:12],
                 v.base_fingerprint[:12], e.fingerprint[:12], w.trips_per_pass(local_qkv0=True))
    return out


def served_variants(state: Any) -> list[tuple[Any, Fused2LaneEntry]]:
    """``(ModelVariant, lane entry)`` of every variant this service serves on its lane."""
    lane = getattr(state, "lane", None)
    f2 = getattr(lane, "fused2", None) or {}
    return [(e.variant, e) for e in f2.values() if getattr(e, "variant", None) is not None]


def load_fused2_entries(state: Any, *, device: str | torch.device | None = None, max_rows: int = 8
                        ) -> dict[str, Fused2LaneEntry]:
    """Entries the environment asks for (empty without ``PGW_SERVICE_FUSED2_WEIGHTS`` / ``..._FROM_PACK``).

    Every entry passes :meth:`Fused2LaneEntry.self_check` or is not served (logged)."""
    files = [p for p in os.environ.get(ENV_WEIGHTS, "").split(",") if p.strip()]
    from_pack = os.environ.get(ENV_FROM_PACK, "").strip()
    if not files and not from_pack and not os.environ.get(ENV_VARIANTS, "").strip():
        return {}
    ring = RingParams.from_name(os.environ.get(ENV_RING, DEFAULT_RING))
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out: dict[str, Fused2LaneEntry] = {}
    t0 = time.perf_counter()
    entries: list[Fused2LaneEntry] = []
    from pgw.modelpack.fused2_weights import Fused2Weights, migration_multipliers

    gate = MemoryGate(state, device, max_rows=max_rows)
    # model variants are asked for by name, the fused entries below are an option of models already served: when
    # the device cannot hold everything, the variants get the memory first (the table order below is unchanged)
    variants = variant_entries(state, ring, int(from_pack or 8), device=device, max_rows=max_rows, gate=gate)
    for path in files:
        wf = Fused2Weights.load(path.strip())
        if gate.admit(wf, f"fused weights {Path(path.strip()).name}", k=ring.k) is None:
            entries.append(Fused2LaneEntry.from_weights(wf, ring, device=device, max_rows=max_rows))
    if from_pack:
        from pgw.modelpack import ModelPack

        head_mode = os.environ.get(ENV_HEAD, "off").strip().lower() or "off"
        if head_mode not in ("off", "on", "also"):
            raise ConfigError(f"{ENV_HEAD} must be off, on or also, got {head_mode!r}")
        heads = {"off": (False,), "on": (True,), "also": (False, True)}[head_mode]
        for m in state.registry.models():
            if m.pack_path is None or m.masked_head:
                continue
            pack = ModelPack.open(m.pack_path, verify="fingerprint")
            try:
                for hd in heads:
                    # as Fused2LaneEntry.from_pack, with the memory plan between the derivation and the upload
                    mults = migration_multipliers(pack, int(from_pack), head=hd) if int(from_pack) else None
                    wp = Fused2Weights(pack, None, multipliers=mults, sigma=False, head=hd)
                    label = f"the fused schedule of {m.name}" + ("" if hd else " (without the folded head)")
                    if gate.admit(wp, label, k=ring.k) is None:
                        entries.append(Fused2LaneEntry.from_weights(wp, ring, device=device, max_rows=max_rows))
                    del wp
            finally:
                pack.close()
    entries += variants
    for e in entries:
        try:
            fails = e.self_check()
        except Exception as exc:  # a kernel that does not even compile here: this entry only, not the service
            fails = [f"{type(exc).__name__}: {str(exc)[-300:]}"]
        if fails:
            log.error("fused2 lane entry %s not served: kernel self-check failed (%s)", e.fingerprint[:12], fails[:3])
            continue
        out[e.fingerprint] = e
        log.info("fused2 lane entry %s (base %s, %s, %d items) on %s", e.fingerprint[:12], e.base_fingerprint[:12],
                 e.ring.name, len(e.items), e.device)
    log.info("fused2 lane: %d entries in %.1f s", len(out), time.perf_counter() - t0)
    return out


#: Opt-in: serve encrypted maskgen (v1/v2/v3) for the fused2 linears of every lane entry under its lane fingerprint.
ENV_MASKGEN = "PGW_SERVICE_FUSED2_MASKGEN"


class Fused2MaskgenModel:
    """The fused2 linears of a lane entry as a maskgen model (``linear_dims`` / ``kernel``), for the customer's
    encrypted fused2 factory (:mod:`pgw.factory.fused2_he`: K56 masks as digits on the existing schemes).

    Linear names are the file-safe fused2 keys (``"3.gate_up-f2"``); each kernel is an ordinary
    :class:`pgw.service.kernels.ComputeKernel` over the entry's public int8 weight (the same matrix the pair op
    holds), built on first use. The provider computes exactly what a standard maskgen request asks
    (``W8 b mod 2^64`` on MLWE ciphertexts / the pks-v3 item): the requests carry ciphertexts only."""

    def __init__(self, entry: Fused2LaneEntry):
        self.fingerprint = entry.fingerprint
        self.device = entry.device
        self._w: dict[str, torch.Tensor] = {}
        for it, op in zip(entry.items, entry.ops, strict=True):
            self._w[it.k1.replace("/", "-")] = op.w1
            if it.k2 is not None:
                self._w[it.k2.replace("/", "-")] = op.w2  # type: ignore[assignment]
        self._kern: dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def linear_dims(self) -> dict[str, tuple[int, int]]:
        return {k: (int(w.shape[0]), int(w.shape[1])) for k, w in self._w.items()}

    def weight(self, linear: str) -> np.ndarray:
        """The public int8 weight of a fused2 linear (CPU copy; the provisioning hint job's ``H = W8 A``)."""
        w = self._w.get(linear)
        if w is None:
            raise ProtocolError(f"unknown fused2 linear {linear!r}")
        return np.ascontiguousarray(w.detach().cpu().numpy())

    def kernel(self, linear: str) -> Any:
        from types import SimpleNamespace

        from pgw.service.kernels import ComputeKernel

        with self._lock:
            k = self._kern.get(linear)
            if k is None:
                w = self._w.get(linear)
                if w is None:
                    raise ProtocolError(f"unknown fused2 linear {linear!r}")
                spec = SimpleNamespace(id=SimpleNamespace(key=linear, kind=SimpleNamespace(value="f2")),
                                       out_features=int(w.shape[0]), in_features=int(w.shape[1]))
                k = self._kern[linear] = ComputeKernel(spec, w.cpu(), device=str(self.device))  # type: ignore[arg-type]
            return k


def fused2_maskgen_models(entries: dict[str, Fused2LaneEntry]) -> dict[str, Fused2MaskgenModel]:
    """``{lane fingerprint: Fused2MaskgenModel}`` when ``PGW_SERVICE_FUSED2_MASKGEN`` is on (else empty)."""
    if os.environ.get(ENV_MASKGEN, "0").strip().lower() not in ("1", "true", "yes", "on"):
        return {}
    return {fp: Fused2MaskgenModel(e) for fp, e in entries.items()}


def capture_fused2_graphs(mgr: Any, entry: Fused2LaneEntry, slot: int, rows_list: list[int], rep: Any
                          ) -> None:  # pragma: no cover - GPU only
    """Per (item, rows) one CUDA graph ``[H2D, unpack, gemv, epilogue, (gemv, epilogue), D2H]`` registered with
    the native lane, then replayed once through the native serving path on random and extreme bodies and
    compared byte for byte with the eager op (itself self-checked against the Python-int reference). Any
    mismatch sets ``rep.disabled`` (the caller turns graph replay off for the whole lane)."""
    from pgw.core.packing import pack_ring
    from pgw.core.ring64 import _rand_ring
    from pgw.service.gpu_exec import trip_stream
    from pgw.service.lane import _as_ptr

    dev = entry.device
    rmax = max(rows_list)
    in_max = max(op.in_bytes(rmax) for op in entry.ops)
    out_max = max(op.out_bytes(rmax) for op in entry.ops)
    gen = np.random.default_rng(0xF2)
    k = entry.ring.k
    with torch.cuda.device(dev):
        stream = trip_stream(dev)
        pool = torch.cuda.graph_pool_handle()
        h_in = torch.zeros(in_max, dtype=torch.uint8, pin_memory=True)
        h_out = torch.zeros(out_max, dtype=torch.uint8, pin_memory=True)
        mgr._graphs.extend([h_in, h_out, stream])
        for li, op in enumerate(entry.ops):
            for rows in rows_list:
                with mgr._f2_lock(entry):
                    g = op.capture(rows, h_in, h_out, stream=stream, pool=pool)
                exec_ptr = _as_ptr(g.raw_cuda_graph_exec())
                mgr._graphs.extend([g, op])
                mgr.svc.register_graph(slot, li, 0, rows, int(dev.index or 0), exec_ptr, int(stream.cuda_stream),
                                       int(h_in.data_ptr()), op.in_bytes(rows), int(h_out.data_ptr()),
                                       op.out_bytes(rows))
                rep.captured += 1
                for case in range(2):
                    if case == 0:
                        x = _rand_ring(gen, (rows, op.in_elems), k)
                    else:
                        x = torch.from_numpy(np.full((rows * op.in_elems,), (1 << k) - 1, dtype=np.uint64)
                                             .view(np.int64).reshape(rows, op.in_elems))
                    # the body layout is x rows then R rows: random bytes of the right length serve either way
                    body = pack_ring(x, k)
                    got = bytes(mgr.svc.run_graph(slot, li, 0, rows, body))
                    with mgr._f2_lock(entry):
                        want = entry.run(li, rows, body)
                    if got != want:
                        rep.disabled = ("fused2 graph replay differs from the eager op "
                                        f"({entry.items[li].name}, rows={rows})")
                        return
                rep.checked += 1
    from pgw.service.lane import capture_prefetch

    # PGW_SERVICE_LANE_PREFETCH: a pair item reads w1 (o / down) then the folded w2 (gate_up / qkv)
    capture_prefetch(mgr, dev, [(slot, li, [w for w in (op.w1, op.w2) if w is not None])
                                for li, op in enumerate(entry.ops)], lambda: mgr._f2_lock(entry), rep)


def serve(argv: list[str] | None = None) -> None:  # pragma: no cover - process entry point (e2e harness)
    """``python -m pgw.service.fused2_lane serve``: one fused2 weight set on the production native lane (Unix socket,
    ``PGW_SERVICE_LANE_SHM=1`` for the shared-memory transport, CUDA graphs per (item, rows) on CUDA), with no HTTP
    front end: it writes one lane ticket (JSON, mode 0600) to ``--ticket-file`` for the co-located gateway, then
    serves until killed. Opt-in harness for the fused2 e2e run (``benchmarks/fused2_e2e.py --transport lane``).
    """
    import argparse
    import asyncio
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from pgw.modelpack.fused2_weights import Fused2Weights
    from pgw.service import ModelRegistry, ServiceMetrics, ServiceSettings
    from pgw.service.lane import LaneManager

    ap = argparse.ArgumentParser(description="fused2 pair items on the native trip lane (opt-in harness)")
    ap.add_argument("serve", choices=["serve"])
    ap.add_argument("--weights", required=True, help="Fused2Weights.save(provider_only=True) file")
    ap.add_argument("--ring", default=DEFAULT_RING)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--ticket-file", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-rows", type=int, default=8)
    args = ap.parse_args(argv)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    t0 = time.perf_counter()
    entry = Fused2LaneEntry.from_weights(Fused2Weights.load(args.weights), args.ring, device=dev,
                                         max_rows=args.max_rows)
    fails = entry.self_check()
    if fails:
        raise SystemExit(f"fused2 kernels failed the self-check: {fails[:3]}")
    state = SimpleNamespace(registry=ModelRegistry("cpu"), metrics=ServiceMetrics(enabled=False),
                            handler=SimpleNamespace(lane_admission=None, draining=False),
                            fused2={entry.fingerprint: entry})
    s = ServiceSettings(device="cpu", allow_unauthenticated=True, lane="uds", lane_socket=Path(args.socket),
                        lane_max_rows=args.max_rows)
    mgr = LaneManager(s, state)
    loop = asyncio.new_event_loop()
    if not mgr._start_sync(loop):
        raise SystemExit(f"lane unavailable: {mgr.unavailable_reason}")
    rep = mgr.graph_report
    t = mgr.open_ticket(None, entry.fingerprint)
    t["graphs"] = {"captured": rep.captured, "checked": rep.checked, "disabled": rep.disabled,
                   "skipped": rep.skipped, "s": round(rep.seconds, 1)}
    t["startup_s"] = round(time.perf_counter() - t0, 1)
    old = os.umask(0o177)
    try:
        Path(args.ticket_file).write_text(json.dumps(t))
    finally:
        os.umask(old)
    print(f"fused2 lane: {len(entry.items)} items, {entry.ring.name}, {dev}, graphs {rep.captured} "
          f"(checked {rep.checked}, off: {rep.disabled}), {args.socket}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":  # pragma: no cover
    serve()
