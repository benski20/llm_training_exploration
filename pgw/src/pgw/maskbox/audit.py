"""The laptop's audit of a mask-box segment, with randomness the box never sees (before the segment is imported).

Why an audit: the box draws each segment's seed, so it knows the segment's check vectors ``u``. The laptop's online
checks of the GPU's results (the p31 / ring Freivalds checks and the output range check) catch a *wrong* mask that
was wrong by accident, but a malicious box could choose an error ``e`` in ``W r`` with ``u . e = 0`` that passes
them (and a wrong ``u W`` would make the laptop blame the GPU provider for the box's fault). The audit closes both
with material that exists only on the laptop:

* ``u W`` (the check words) is recomputed from the segment's seed and the laptop's own copy of the public int8
  weights and compared **bit for bit** (exact integer products: :func:`xw_exact`, and ``p61_uw`` for fused2).
* ``W r`` is checked with a fresh secret vector ``v`` per linear and segment (``os.urandom``, never stored or sent):
  for every audited slot ``s``, ``(W r_s) . v == r_s . (v W)  (mod 2^K)``, where ``r_s`` is re-expanded from the
  seed. A wrong row ``e != 0`` passes with probability at most ``2^-(K - val2(e))`` (``val2``: the 2-adic valuation
  of ``e``; errors that are multiples of a large power of two are caught by the gateway's output range check), and
  the box learns nothing about ``v``: a rejected segment stops every further pull from that box.

``mode = "full"`` audits every slot of every linear (cost per segment: two GEMV-equivalents over the weights plus
re-expanding ``r``, roughly the PRNG share of making the segment); ``"sample"`` audits ``sample_chunks`` random
chunks per linear (chosen with laptop randomness after the segment arrived).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pgw.core.errors import ConfigError, IntegrityError
from pgw.maskbox.common import LaneSpec

__all__ = ["SegmentAuditor", "xw_exact"]

log = logging.getLogger(__name__)

#: Rows of ``W8`` per int8 product block: ``|digit . column| <= 128 * 128 * 2^16 < 2^31`` (exact in int32).
_BLOCK = 1 << 16


def xw_exact(x: np.ndarray, w8: torch.Tensor, bits: int) -> np.ndarray:
    """``x @ W8`` for non-negative integers ``x (c, m) < 2^bits`` and int8 ``W8 (m, n)``, as uint64 ``(c, n)``
    exact modulo ``2^64`` (exact as signed int64 when ``bits + 7 + log2(m) < 63``).

    ``x`` is split into balanced base-256 digits in ``[-128, 127]``; each digit row times ``W8`` is one int8 product
    (``torch._int_mm``, int32 accumulation, exact in blocks of ``2^16`` rows), recombined with shifts in wrapping
    uint64 arithmetic. It reads ``W8`` once per call in its own layout (no transposed or float64 copy)."""
    c, m = x.shape
    nd = -(-int(bits) // 8) + 1  # one more digit for the balanced carry
    digits = np.empty((c * nd, m), dtype=np.int8)
    rest = x.astype(np.int64, copy=True)
    for i in range(nd):
        d = ((rest + 128) & 0xFF) - 128
        digits[i::nd] = d.astype(np.int8)
        rest = (rest - d) >> 8
    if np.any(rest):
        raise ConfigError("xw_exact: values exceed the given bit width")
    dt = torch.from_numpy(digits)
    acc = np.zeros((c * nd, int(w8.shape[1])), dtype=np.int64)
    for r0 in range(0, m, _BLOCK):
        r1 = min(m, r0 + _BLOCK)
        acc += torch._int_mm(dt[:, r0:r1].contiguous(), w8[r0:r1]).numpy().astype(np.int64)
    digits.fill(0)
    rest.fill(0)
    out = np.zeros((c, int(w8.shape[1])), dtype=np.uint64)
    accu = acc.view(np.uint64)
    for i in range(nd):
        out += accu[i::nd] << np.uint64(8 * i)
    acc.fill(0)
    return out


class SegmentAuditor:
    """Audits the segments of one lane (see the module docstring).

    Args:
        spec: The lane (what the laptop's gateway reserves under).
        pack_path: The laptop's full int8 pack of ``spec.pack_fingerprint`` (the factory pack).
        variant_path: The model variant directory (fused2 variant lanes).
        tables_cache_dir: The shared fused2 tables directory (memory-mapped; fused2 lanes).
        mode: ``"full"`` or ``"sample"``.
        sample_chunks: Chunks per linear audited with ``mode = "sample"``.
    """

    def __init__(self, spec: LaneSpec, pack_path: Path, *, variant_path: Path | None = None,
                 tables_cache_dir: Path | None = None, mode: str = "full", sample_chunks: int = 2):
        if mode not in ("full", "sample"):
            raise ConfigError("mask box audit mode must be 'full' or 'sample'")
        self.spec = spec
        self.pack_path = Path(pack_path)
        self.variant_path = variant_path
        self.tables_cache_dir = tables_cache_dir
        self.mode = mode
        self.sample_chunks = max(1, int(sample_chunks))
        self._weights: dict[str, tuple[torch.Tensor, Any]] | None = None
        self.segments = 0
        self.slots = 0
        self.seconds = 0.0

    # ---- the laptop's own copy of the weights ------------------------------------------------------------------
    def _load(self) -> dict[str, tuple[torch.Tensor, Any]]:
        """``{linear key: (w8, hmul or None)}`` of the lane, from the laptop's verified pack (lazy, once)."""
        if self._weights is not None:
            return self._weights
        from pgw.factory.config import FactorySettings
        from pgw.factory.runtime import open_packs

        spec = self.spec
        kw: dict[str, Any] = {"pack_path": self.pack_path, "ring": spec.ring, "rings": (spec.ring,), "device": "cpu",
                              "pack_fingerprint": spec.pack_fingerprint, "he_service_url": None}
        if spec.schedule == "fused2":
            kw.update({"schedule": "fused2", "fused2_head": True, "fused2_migrate_bits": 8, "check_field": "auto",
                       "fused2_expect_fingerprint": spec.fingerprint, "fused2_tables_cache_dir": self.tables_cache_dir,
                       "fused2_variant_path": self.variant_path})
        else:
            kw.update({"check_field": spec.check_field, "masked_head": spec.masked_head})
        s = FactorySettings(**kw)
        out: dict[str, tuple[torch.Tensor, Any]] = {}
        if spec.schedule == "fused2":
            # the public fused tables, memory-mapped from the shared cache the gateway already derived: no mask
            # generator (its start-up self-check keeps float copies of large matrices, GBs at 7B, in the laptop's
            # own process: the 8 GB laptop of the 2026-11-30 live run was killed for memory)
            from pgw.engine.fused2 import migration_multipliers
            from pgw.modelpack import ModelPack
            from pgw.service.fused2_lane import fused2_fingerprint

            pack = ModelPack.open(self.pack_path, verify="fingerprint", components=None,
                                  expected_fingerprint=spec.pack_fingerprint)
            if self.variant_path is not None:
                from pgw.modelpack.variant import hybrid_weights, load_variant

                _v, sur = load_variant(self.variant_path, base_fingerprint=str(pack.fingerprint))
                w = hybrid_weights(pack, sur, head=True, bits=8, sigma=False, cache_dir=self.tables_cache_dir)
            else:
                from pgw.modelpack.fused2_weights import derive_fused2_weights

                w = derive_fused2_weights(pack, multipliers=migration_multipliers(pack, 8, head=True), sigma=False,
                                          head=True, cache_dir=self.tables_cache_dir)
            if fused2_fingerprint(w, spec.ring) != spec.fingerprint:
                raise ConfigError("the laptop's fused tables do not give the lane's fingerprint")
            for lin in w.all_linears():
                out[str(lin.key)] = (lin.w8, lin.hmul)
        else:
            pack = open_packs(s)[0]
            if str(pack.fingerprint) != spec.fingerprint:
                raise ConfigError(f"the laptop's pack gives fingerprint {str(pack.fingerprint)[:12]}, not the lane's "
                                  f"{spec.fingerprint[:12]}")
            for sp in pack.linear_specs():
                out[sp.id.key] = (pack.load_linear(sp.id, device="cpu").w8, None)
        self._weights = out
        return out

    # ---- the audit ---------------------------------------------------------------------------------------------
    def audit(self, path: Path, recipient: Any) -> dict[str, Any]:
        """Audit the sealed segment file ``path`` (opened with the laptop store's ``recipient`` key pair).

        Raises:
            IntegrityError: the segment's ``u W`` or ``W r`` differs from the public weights, or it is not a segment
                of this lane. The caller must not import it and must stop trusting the box.
        """
        from pgw.core.freivalds import P31, prime_check_vectors
        from pgw.core.packing import unpack_ring, unpack_ring_u64
        from pgw.core.prng import SeedExpander
        from pgw.maskstore.format import SegmentFile
        from pgw.maskstore.keys import WrappedKey
        from pgw.maskstore.store import _mask_rows

        t0 = time.perf_counter()
        weights = self._load()
        spec = self.spec
        with SegmentFile(path) as src:
            h = src.header
            field = h.check_field or "ring"
            sched = h.schedule or "standard"
            if (h.fingerprint != spec.fingerprint or h.ring.upper() != spec.ring.upper() or field != spec.check_field
                    or sched != spec.schedule):
                raise IntegrityError("mask box segment is not for this lane (fingerprint, ring, check format or "
                                     "schedule differ)", details={"segment_id": h.segment_id})
            src.set_dek(recipient.unwrap(WrappedKey(h.kek_id, h.wrapped_dek_bytes)))
            layout = src.layout
            ring = h.ring_params
            k = ring.k
            mask = np.uint64(ring.mask)
            secrets = bytearray(src.decrypt(layout.secrets_chunk()))
            try:
                seed, uw_views = layout.secrets_split(secrets)
                if {lin.id for lin in h.linears} != set(weights):
                    raise IntegrityError("mask box segment covers other linears than the model",
                                         details={"segment_id": h.segment_id})
                audited = 0
                for li, lin in enumerate(h.linears):
                    w8, hmul = weights[lin.id]
                    m, n = int(lin.out_features), int(lin.in_features)
                    if tuple(w8.shape) != (m, n):
                        raise IntegrityError(f"mask box segment: {lin.id} has the wrong shape",
                                             details={"segment_id": h.segment_id})
                    # ---- u W, recomputed exactly from the seed and the public weights ----
                    if h.checks:
                        if field == "p61":
                            from pgw.factory.fused2_gen import p61_uw
                            from pgw.maskstore.fused2 import p61_check_vectors, unpack_p61

                            u = p61_check_vectors(seed, h.checks, m, lin.id)
                            want = p61_uw(u, w8, hmul).numpy().astype(np.uint64)
                            got = unpack_p61(uw_views[li], (h.checks, n), f"{lin.id} uW").numpy().astype(np.uint64)
                        elif field == "p31":
                            u = prime_check_vectors(seed, h.checks, m, lin.id)
                            exact = xw_exact(u.numpy(), w8, 31).view(np.int64)  # |u W| < 2^56: exact
                            want = np.mod(exact, P31).astype(np.uint64)
                            exact.fill(0)
                            got = unpack_ring(uw_views[li], (h.checks, n), ring).numpy().astype(np.uint64)
                        else:
                            u = SeedExpander(seed).ring_uniform((h.checks, m), k, "u", lin.id)
                            want = xw_exact(u.numpy(), w8, k) & mask
                            got = unpack_ring(uw_views[li], (h.checks, n), ring).numpy().astype(np.uint64) & mask
                        u.zero_()
                        bad = not np.array_equal(want, got)
                        want.fill(0)
                        got.fill(0)
                        if bad:
                            raise IntegrityError(f"mask box segment: the check words u W of {lin.id} do not match the "
                                                 "public weights (wrong or forged check material)",
                                                 details={"segment_id": h.segment_id, "linear": lin.id})
                    # ---- W r, by a Freivalds check with a secret vector the box never sees ----
                    v64 = np.frombuffer(os.urandom(8 * m), dtype=np.uint64) & mask
                    vw = xw_exact(v64.reshape(1, m), w8, k).reshape(n) & mask
                    chunks = range(layout.chunks_per_linear)
                    if self.mode == "sample" and layout.chunks_per_linear > self.sample_chunks:
                        pick = np.frombuffer(os.urandom(8 * self.sample_chunks), dtype=np.uint64)
                        chunks = sorted({int(x % np.uint64(layout.chunks_per_linear)) for x in pick})  # type: ignore[assignment]
                    for j in chunks:
                        rows = layout.chunk_rows(j)
                        plain = bytearray(src.decrypt(layout.wr_chunk(li, j)))
                        wr = unpack_ring_u64(plain, (rows, m), ring)
                        plain[:] = bytes(len(plain))
                        r = _mask_rows(seed, n, k, j * h.chunk_slots, rows, lin.id).numpy().view(np.uint64)
                        lhs = (wr @ v64) & mask
                        rhs = (r @ vw) & mask
                        wr.fill(0)
                        r.fill(0)
                        if not np.array_equal(lhs, rhs):
                            raise IntegrityError(
                                f"mask box segment: W r of {lin.id} is wrong in "
                                f"{int((lhs != rhs).sum())} of {rows} slot(s) of chunk {j}",
                                details={"segment_id": h.segment_id, "linear": lin.id})
                        audited += rows if li == 0 else 0
                    v64.fill(0)
                    vw.fill(0)
            finally:
                secrets[:] = bytes(len(secrets))
        dt = time.perf_counter() - t0
        self.segments += 1
        self.slots += int(h.slots)
        self.seconds += dt
        return {"segment_id": h.segment_id, "slots": int(h.slots), "audited_slots": audited, "seconds": dt,
                "mode": self.mode}
