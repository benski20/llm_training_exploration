"""Provider GPU memory plan: peak device memory per model and GPU, computed from tensor shapes.

The provider's device memory is a function of public shapes and settings only (weights are int8 ``(m, n)``
matrices padded to multiples of 32; every buffer and temporary has a size fixed by ``m``, ``n``, the ring, the row
buckets and the maskgen block budget). This module adds them up the way the code allocates them, so an
out-of-memory start-up or request is caught before a GPU is rented: ``python -m pgw.service.memplan --table``.

Components per device (bytes):

* **steady** -- held from start-up on: padded weights (one copy each), row sums, maskgen per-row constants, the
  executor's static graph arenas, the CUDA-graph memory pool (the largest graph body's temporaries; graphs share
  one pool), the trip lane's graph buffers, the persistent worker's buffers (opt-in), the CUDA context and cuBLAS
  workspaces (a fixed reserve: :attr:`MemConfig.context_bytes`, measured ~0.1-0.5 GiB).
* **load** -- transients while packs load and warm up (weight upload, row sums, the Triton timing gate on GPUs
  without the int8 tensor-core variant), on top of what is already resident.
* **serving** -- transients while serving: one eager (prefill-sized) call per device (the device lock) plus
  ``maskgen_concurrency`` encrypted-maskgen items at once on their own streams (they do not take the device lock).

The model of every transient is the code's own (:func:`pgw.core.ringmm.offset_byte_work_bytes`,
:func:`pgw.service.gpu_exec.eager_work_bytes`); those are checked against allocations measured on CPU, where the
same torch code allocates the same tensors (``tests/core/test_ringmm_memory.py``). ``rev`` reproduces earlier
revisions: ``"run1"`` is the code of the Kaggle 7B run that ran out of memory (two weight copies, an int64 copy of
the LM head for its row sums), ``"bfee514"`` the first fix (one resident copy, but unbounded eager calls, an
upload transient and int64 copies in maskgen), ``"current"`` this revision. ``tests/service/test_memplan.py``
checks the ``run1`` plan against the numbers in that run's log.

GPU capacities are what ``torch.cuda.get_device_properties(i).total_memory`` reports (T4: measured on Kaggle;
others from NVIDIA's datasheets in MiB as the driver reports them).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pgw.core.ringmm import (
    EAGER_WORK_BYTES,
    chunk_rows_for,
    offset_byte_rows,
    offset_byte_work_bytes,
    padded_shape,
)

__all__ = [
    "ENTRY_LATER_PARTS",
    "GPUS",
    "H100_RATES",
    "MODELS",
    "EntryDecision",
    "GpuSpec",
    "LaneEntryShape",
    "MemConfig",
    "MemPlan",
    "ModelShape",
    "PksRates",
    "ServicePlan",
    "admit_entries",
    "admit_live",
    "check_fit",
    "fused_entry_shape",
    "hint_job_bytes",
    "lane_entry_bytes",
    "lane_graph_count",
    "main",
    "pks_device_hint",
    "pks_item_seconds",
    "pks_model_hint_bytes",
    "pks_throughput",
    "pks_throughput_table",
    "plan",
    "plan_model",
    "plan_service",
    "plan_table",
    "service_reserve_bytes",
]

GIB = 1 << 30
MIB = 1 << 20
MASKGEN_PART_BYTES_CUDA = 512 * MIB  # pgw.service.kernels.MASKGEN_PART_BYTES_CUDA (mulmod64 column blocks)

Rev = Literal["current", "bfee514", "run1"]


# ---- shapes -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelShape:
    """Public architecture of a dense decoder (the published config)."""

    name: str
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    vocab: int

    def linears(self, masked_head: bool = True) -> list[tuple[str, int, int]]:
        """``(key, m, n)`` of every linear the provider serves (``qkv, o, gate_up, down`` per layer, then the
        masked LM head when ``masked_head``)."""
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        out: list[tuple[str, int, int]] = []
        for i in range(self.layers):
            out += [(f"{i}.qkv", q + 2 * kv, self.hidden), (f"{i}.o", self.hidden, q),
                    (f"{i}.gate_up", 2 * self.intermediate, self.hidden), (f"{i}.down", self.hidden, self.intermediate)]
        if masked_head:
            out.append((f"{self.layers}.head", self.vocab, self.hidden))
        return out


#: Qwen2.5 instruct models (config.json of each checkpoint).
MODELS: dict[str, ModelShape] = {
    "qwen2.5-0.5b": ModelShape("qwen2.5-0.5b", 896, 4864, 14, 2, 64, 24, 151936),
    "qwen2.5-1.5b": ModelShape("qwen2.5-1.5b", 1536, 8960, 12, 2, 128, 28, 151936),
    "qwen2.5-3b": ModelShape("qwen2.5-3b", 2048, 11008, 16, 2, 128, 36, 151936),
    "qwen2.5-7b": ModelShape("qwen2.5-7b", 3584, 18944, 28, 4, 128, 28, 152064),
    "qwen2.5-14b": ModelShape("qwen2.5-14b", 5120, 13824, 40, 8, 128, 48, 152064),
    "qwen2.5-32b": ModelShape("qwen2.5-32b", 5120, 27648, 40, 8, 128, 64, 152064),
    "qwen2.5-72b": ModelShape("qwen2.5-72b", 8192, 29568, 64, 8, 128, 80, 152064),
}


@dataclass(frozen=True)
class GpuSpec:
    """A GPU as torch sees it."""

    name: str
    total_bytes: int  #: ``torch.cuda.get_device_properties().total_memory``
    int8_tensor_cores_triton: bool  #: Triton's int8 dot (compute capability >= 8.0): the fused GEMV's fast variant
    gemv_max_rows: int  #: rows the fused ring GEMV serves (16; 1 on a T4, measured on Kaggle)
    source: str = "datasheet"


GPUS: dict[str, GpuSpec] = {
    "t4": GpuSpec("Tesla T4 16GB", int(14.56 * GIB), False, 1, "measured (Kaggle, torch total capacity)"),
    "l4": GpuSpec("L4 24GB", 22_563 * MIB, True, 16),
    "a10g": GpuSpec("A10G 24GB", 22_563 * MIB, True, 16),
    "rtx4090": GpuSpec("RTX 4090 24GB", 24_082 * MIB, True, 16),
    "l40s": GpuSpec("L40S 48GB", 45_589 * MIB, True, 16),
    "a100-40": GpuSpec("A100 40GB", 40_442 * MIB, True, 16),
    "a100-80": GpuSpec("A100 80GB", 81_051 * MIB, True, 16),
    "h100-80": GpuSpec("H100 80GB HBM3", 81_559 * MIB, True, 16),
    "h200": GpuSpec("H200 141GB", 143_771 * MIB, True, 16),
}


# ---- settings ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MemConfig:
    """Provider settings that size device memory (defaults: the service's defaults with the RunPod tuning:
    masked head served, trip lane on)."""

    masked_head: bool = True
    tp: int = 1  #: output-row tensor parallel degree (``tp_devices``)
    pipeline: int = 1  #: by-layer placement over this many GPUs (``devices``, ``placement=by_layer``)
    rings_k: tuple[int, ...] = (32, 40, 48, 32)  #: K of the served rings (``rings``; the first one is warmed up)
    graph_buckets: tuple[int, ...] = (32, 64, 128)
    cuda_graphs: bool = True
    warmup: bool = True
    lane: bool = True
    lane_max_rows: int = 8
    persistent: bool = False
    max_batch_rows: int = 4096
    eager_work_bytes: int = EAGER_WORK_BYTES
    maskgen: bool = True
    maskgen_concurrency: int = 2
    #: ``v3``: the SDK's pks-v3 (GEMM + key switch, hint built per customer seed and linear; the RunPod tuning
    #: serves it); ``v2``: the bit-packed v1/v2 wire (:mod:`pgw.service.maskgen_gpu`)
    maskgen_wire: Literal["v2", "v3"] = "v3"
    maskgen_cols: int = 1024  #: columns per maskgen item (256 per group; the SDK's 1024-slot segments: 4 groups)
    maskgen_b_bits: int = 53  #: wire v2 upload bits (the default)
    maskgen_y_bits: int = 35
    maskgen_part_bytes: int = 512 * MIB
    #: where the pks-v3 provider hint comes from (``PGW_SERVICE_PKS_DEVICE_HINT``): ``auto`` recomputes it per item
    #: on the device when one seed's hints for the model exceed ``pks_cache_bytes``, else caches it on the host
    pks_hint: Literal["auto", "device", "cache"] = "auto"
    pks_cache_bytes: int = 8_000_000_000  #: ``PGW_SERVICE_PKS_CACHE_GB`` (host RAM)
    pks_work_bytes: int = 512 * MIB  #: ``PGW_SERVICE_PKS_GPU_WORK_MB`` (row blocks of the key switch / device item)
    #: the key switch's NTTs (``PGW_SERVICE_PKS_GPU_NTT``): ``fused`` Triton kernels (what ``auto`` picks on CUDA after
    #: its self-test) or eager ``torch`` operators
    pks_ntt: Literal["torch", "fused"] = "fused"
    #: the device item's other fused kernels (``PGW_SERVICE_PKS_GPU_FWD4`` / ``_SWITCH`` / ``_RING`` /
    #: ``PGW_SERVICE_PKS_PINNED``): ``all`` (what ``auto`` picks on CUDA after their self-tests: the 4-prime forward
    #: NTT, the fused recombination + hint switch, the device ChaCha20 ring rows, pinned overlapped copies) or
    #: ``ntt`` (the fused NTTs only: the state before 2026-11-26's second round); ``r2``: the second round without the
    #: third (the reply keys unpacked on the host, uploads staged by one host thread before their transfer)
    pks_kernels: Literal["all", "r2", "ntt"] = "all"
    context_bytes: int = 512 * MIB  #: CUDA context, cuBLAS/cuBLASLt handles, Triton modules
    cublas_workspace_bytes: int = 32 * MIB  #: per stream that runs GEMMs
    fragmentation: float = 0.03  #: caching-allocator slack on non-weight memory
    #: device memory of one captured trip-lane CUDA graph (its launch records and its share of the graph pool). An
    #: ESTIMATE from one run, not a measurement of single graphs: RunPod 2026-12-01 run 2 (RTX 4090, the 7B, its
    #: fused entry and a variant's) ran out of memory at graph 4,274 with about 2.3 GiB that weights and buffers do
    #: not explain
    lane_graph_bytes: int = 640 * 1024
    #: the provisioning hint job runs on the device (``provision = true`` and CUDA: ``H = W8 A`` in row blocks)
    provision_hint: bool = True
    hint_block_rows: int = 2048  #: ``pgw.service.provision._H_BLOCK_ROWS``
    #: split-K partial buffers of a fused pair op (``pgw.core.ring64.pair_config``: a few on real GPUs)
    fused_split: int = 8
    rev: Rev = "current"


@dataclass
class DevicePlan:
    """One device's memory plan (bytes)."""

    device: int
    steady: dict[str, int] = field(default_factory=dict)
    load: dict[str, int] = field(default_factory=dict)
    serving: dict[str, int] = field(default_factory=dict)

    @property
    def steady_bytes(self) -> int:
        return sum(self.steady.values())

    @property
    def peak_load(self) -> int:
        return self.steady_bytes + max(self.load.values(), default=0)

    @property
    def peak_serving(self) -> int:
        return self.steady_bytes + sum(self.serving.values())

    @property
    def peak(self) -> int:
        return max(self.peak_load, self.peak_serving)


@dataclass
class MemPlan:
    """The plan of one model on a set of identical GPUs."""

    model: str
    gpu: GpuSpec
    config: MemConfig
    devices: list[DevicePlan]

    @property
    def peak(self) -> int:
        return max(d.peak for d in self.devices)

    @property
    def headroom(self) -> int:
        return self.gpu.total_bytes - self.peak

    @property
    def fits(self) -> bool:
        return self.headroom >= 0

    def summary(self) -> dict[str, object]:
        d = max(self.devices, key=lambda x: x.peak)
        return {
            "model": self.model, "gpu": self.gpu.name, "gpus": len(self.devices), "rev": self.config.rev,
            "tp": self.config.tp, "pipeline": self.config.pipeline, "masked_head": self.config.masked_head,
            "weights_gib": round(d.steady.get("weights", 0) / GIB, 2),
            "steady_gib": round(d.steady_bytes / GIB, 2), "peak_load_gib": round(d.peak_load / GIB, 2),
            "peak_serving_gib": round(d.peak_serving / GIB, 2), "peak_gib": round(d.peak / GIB, 2),
            "capacity_gib": round(self.gpu.total_bytes / GIB, 2), "headroom_gib": round(self.headroom / GIB, 2),
            "fits": self.fits,
            "steady": {k: round(v / GIB, 3) for k, v in d.steady.items()},
            "load": {k: round(v / GIB, 3) for k, v in d.load.items()},
            "serving": {k: round(v / GIB, 3) for k, v in d.serving.items()},
        }


# ---- transient models -------------------------------------------------------------------------------------
def _legacy_core_bytes(k: int, b: int, n: int, np_: int, mp: int) -> int:
    """Peak of the pre-2026-11-26 offset-byte combine (three ``(K/8, b, mp)`` int64 temporaries at once)."""
    nb = k // 8
    rows, p = nb * b, offset_byte_rows(k, b)
    # the planes and the digit operand stayed referenced to the end; the int64 planes ``y`` too
    return b * n * nb + p * np_ + max(12 * p * mp, 24 * rows * mp, 8 * rows * mp + 24 * b * mp)


def _compact_bytes(k: int, b: int, mp: int, m: int) -> int:
    if k == 32:
        return 8 * b * mp + 16 * b * m
    if k < 32:
        return 8 * b * mp + 4 * b * m
    return 8 * b * mp + (8 * b * m if m != mp else 0)


def _eager_bytes(k: int, b: int, n: int, np_: int, mp: int, m: int, legacy: bool) -> int:
    core = _legacy_core_bytes(k, b, n, np_, mp) if legacy else offset_byte_work_bytes(k, b, n, np_, mp)
    return 8 * b * n + max(core, _compact_bytes(k, b, mp, m))


def _graph_body_bytes(k: int, p: int, n: int, np_: int, mp: int, m: int, legacy: bool) -> int:
    b = p // (k // 8)
    core = _legacy_core_bytes(k, b, n, np_, mp) if legacy else offset_byte_work_bytes(k, b, n, np_, mp, p)
    return max(core, _compact_bytes(k, b, mp, m))


def _mulmod64_bytes(m: int, n: int, cols: int, nb: int, part_bytes: int, legacy: bool) -> int:
    """Device bytes of :meth:`ComputeKernel.mulmod64` (the v3 GEMM and hint build): the uploaded byte planes, the
    ``(m, cols, 8)`` result (held whole only up to ``MASKGEN_OUT_DEVICE_BYTES`` since 2026-11-26), one column
    block's planes, int32 partials and int64 combine."""
    from pgw.service.kernels import MASKGEN_OUT_DEVICE_BYTES, _maskgen_block_cols

    mp, np_ = padded_shape(m, n)
    step = _maskgen_block_cols(mp, nb, cols, part_bytes, 32)
    cb = min(step, cols)
    cbp = -(-cb // 32) * 32
    block = nb * cbp * np_ + 4 * mp * nb * cbp + 2 * 8 * m * cb
    whole = 8 * m * cols
    held = whole if legacy or whole <= MASKGEN_OUT_DEVICE_BYTES else 8 * m * cb
    return n * cols * nb + held + block


def pks_model_hint_bytes(linears: Sequence[tuple[str, int, int]]) -> int:
    """Host bytes of one customer seed's switched pks-v3 hints for every linear (``m x 4096`` uint64 each)."""
    return sum(m for _, m, _ in linears) * 4096 * 8


def pks_device_hint(cfg: MemConfig, linears: Sequence[tuple[str, int, int]]) -> bool:
    """True when the provider recomputes the pks-v3 hint per item on the device (``PKSProvider``'s policy)."""
    if cfg.maskgen_wire != "v3" or cfg.rev != "current" or cfg.pks_hint == "cache":
        return False
    return cfg.pks_hint == "device" or pks_model_hint_bytes(linears) > cfg.pks_cache_bytes


def _maskgen_v3_bytes(m: int, n: int, cfg: MemConfig, legacy: bool, device_hint: bool = False) -> int:
    """One pks-v3 item (:class:`pgw.service.pks_provider.PKSProvider`): the hint build for a new customer seed
    (a 4096-column GEMM, once per seed and linear) or the item's GEMM, then the device key switch (row blocks of
    :data:`pgw.service.pks_gpu.WORK_BYTES`; unblocked before 2026-11-26). With ``device_hint``: the whole item on
    the device in row blocks (:func:`pgw.service.pks_gpu.item_bytes`)."""
    from pgw.hemask.pks import NU, PACK, D
    from pgw.service.pks_gpu import WORK_BYTES, _block_bytes, item_bytes

    groups = max(1, cfg.maskgen_cols // 256)
    if device_hint and not legacy:
        return item_bytes(m, n, padded_shape(m, n)[1], cfg.maskgen_cols, groups, cfg.pks_work_bytes)
    gemm = max(_mulmod64_bytes(m, n, NU, 7, MASKGEN_PART_BYTES_CUDA, legacy),
               _mulmod64_bytes(m, n, cfg.maskgen_cols, 7, MASKGEN_PART_BYTES_CUDA, legacy))
    blocks = m // PACK
    ks = blocks * _block_bytes(groups) if legacy else min(blocks, max(1, WORK_BYTES // _block_bytes(groups))) \
        * _block_bytes(groups)
    return max(gemm, ks + 8 * D * groups * PACK * min(blocks, max(1, WORK_BYTES // _block_bytes(groups))))


def _maskgen_item_bytes(m: int, n: int, cfg: MemConfig, legacy: bool, device_hint: bool = False) -> int:
    """Device bytes of one maskgen item of ``cfg.maskgen_cols`` columns (v2: :mod:`pgw.service.maskgen_gpu`)."""
    if cfg.maskgen_wire == "v3":
        return _maskgen_v3_bytes(m, n, cfg, legacy, device_hint)
    from pgw.service.kernels import _maskgen_block_cols

    cols, bb, yb = cfg.maskgen_cols, cfg.maskgen_b_bits, cfg.maskgen_y_bits
    mp, np_ = padded_shape(m, n)
    nb = -(-bb // 8)
    count = n * cols
    data_in = count * bb // 8
    data_out = m * cols * yb // 8
    t = bb % 8
    vals = count if t else 0
    if not t:
        tail = 0
    elif legacy:
        tail = count * (t + 17)
    else:
        groups = min(count // 8, 1 << 20)
        tail = groups * (8 * t + 8 + 64 + 64 + 8)
    step = _maskgen_block_cols(mp, nb, cols, cfg.maskgen_part_bytes, 32)
    cb = min(step, cols)
    cbp = -(-cb // 32) * 32
    planes, part, y = nb * cbp * np_, 4 * mp * nb * cbp, 8 * m * cb
    block = max(planes + part, part + y, 3 * y)
    if legacy:  # the previous block's planes, partials and result stayed referenced while the next allocated
        block = planes + part + y + max(planes + part, part + y, 3 * y)
    return data_in + data_out + vals + max(tail, block)


# ---- pks-v3 item time (ESTIMATES) ---------------------------------------------------------------------------
#: Bytes read + written by the device torch code per unit, counted operator by operator on CPU (the same torch code
#: runs on CUDA; ``tests/service/test_pks_device_item.py`` recounts them): the key switch per output row is
#: ``KS_ROW_BYTES[0] + KS_ROW_BYTES[1] G`` (16 + G NTTs of 8192 over 4 primes, ~4.5 KB per hint value: the
#: dominant term), the 14-bit-digit modulus switch per hint value, the int64 recombination of the 7 GEMM planes
#: per result value, the hint operand's plane build per input feature, the upload's per value.
KS_ROW_BYTES = (11_681_791, 1_659_392)
SWITCH_VALUE_BYTES = 488
COMBINE_VALUE_BYTES = 140
A_PLANES_FEATURE_BYTES = 163_901
B_PLANES_VALUE_BYTES = 21
#: torch operators per row block of the device item (key switch ~871, switch and recombination per column block)
ITEM_OPS_PER_BLOCK = 871 + 8 * (28 + 13) + 2 * 13
#: The fused key switch (:mod:`pgw.service.pks_ntt`, ``PGW_SERVICE_PKS_GPU_NTT=fused``) per output row, counted from
#: its kernels' loads and stores: ``FUSED_KS_ROW_BYTES[0] + FUSED_KS_ROW_BYTES[1] G`` bytes (per prime the forward
#: kernel gathers the int64 hint row, 32 KiB per row, and writes 16 uint32 transforms per 32 rows, 16 KiB per row;
#: per group and prime the MAC + inverse kernel reads those transforms, 16 KiB per row, the keys stay in L2, and
#: writes 1 KiB; the tail reads 4 KiB of residues and 2 KiB of ``y`` and writes 2 KiB per group), and
#: ``FUSED_KS_ROW_OPS`` "SM work" in 32-bit-instruction equivalents, CALIBRATED on a Kaggle T4 (times
#: :data:`T4_INT32_OPS_S`): the first run (``results/kaggle/pks-ntt-t4``) measured 3.59 us per output row for 4
#: groups, the second (``results/kaggle/pks-ntt-t4-r2``, another T4 instance, the same kernels) 2.50 us for 4 groups
#: and 1.93 us for 1 group (medians of 5, 2048 rows), which :data:`T4_R2_S` uses. The T4 ran at about 40 % of its
#: memory bandwidth, so the kernels are bound by the SMs (shuffles, shared-memory layout changes), not by HBM: other
#: GPUs scale with SM count x clock. 9 launches per row block.
FUSED_KS_ROW_BYTES = (4 * (32 + 16) * 1024, (4 * (16 + 1) + 8) * 1024)
T4_INT32_OPS_S = 0.6 * 40 * 64 * 1.59e9  #: the T4's rate in the same convention as ``PksRates.int32_ops_s``
FUSED_KS_LAUNCHES = 9
#: The second round's kernels, CALIBRATED on a Kaggle T4 (``results/kaggle/pks-ntt-t4-r2``, ``keyswitch`` and
#: ``stages``: medians of 5 at 72B's gate_up shape, 2048-row blocks; seconds per unit). Each kernel's time is
#: modelled as the larger of its memory traffic (counted from its loads and stores) and its "SM work" (the T4 time
#: times :data:`T4_INT32_OPS_S`, the convention of :data:`FUSED_KS_ROW_OPS`): an upper bound where the T4 was bound
#: by memory (the fused switch moved 36 B per value at ~72 % of the T4's 320 GB/s).
T4_R2_S = {
    "ks_row_g1": 1.931e-6,  # fused key switch (per-prime forward), per output row, 1 group
    "ks_row_g4": 2.504e-6,  # ... 4 groups (the first T4 run measured 3.59 on another T4 instance; this run is used)
    "ks_row_g1_fwd4": 2.460e-6,  # with the 4-prime forward NTT (PGW_SERVICE_PKS_GPU_FWD4, off by default)
    "ks_row_g4_fwd4": 3.140e-6,
    "switch_value_fused": 0.6371e-6 / 4096,  # recombination + hint switch, per hint value (torch: 12.53 us per row)
    "combine_value_fused": 0.1771e-6 / 1024,  # recombination of y, per value (torch: 0.987 us per 1024-value row)
    "ring_feature_device": 3.481e-8,  # device ChaCha20 ring rows, per input feature (host, one thread: 1.445e-6)
}


def _ks_ops(g1: float, g4: float) -> tuple[float, float]:
    per_group = (g4 - g1) / 3
    return ((g1 - per_group) * T4_INT32_OPS_S, per_group * T4_INT32_OPS_S)


FUSED_KS_ROW_OPS = _ks_ops(T4_R2_S["ks_row_g1"], T4_R2_S["ks_row_g4"])
#: per output row: the 4-prime forward reads the int64 hint row once (32 KiB) and writes 4 x 16 KiB of transforms;
#: per group as :data:`FUSED_KS_ROW_BYTES`
FUSED4_KS_ROW_BYTES = ((32 + 4 * 16) * 1024, (4 * (16 + 1) + 8) * 1024)
FUSED4_KS_ROW_OPS = _ks_ops(T4_R2_S["ks_row_g1_fwd4"], T4_R2_S["ks_row_g4_fwd4"])
FUSED4_KS_LAUNCHES = 6
FUSED_COMBINE_VALUE_BYTES = 7 * 4 + 8  #: the fused recombination (+ switch): 7 int32 partials read, one int64 written
FUSED_SWITCH_VALUE_OPS = T4_R2_S["switch_value_fused"] * T4_INT32_OPS_S
FUSED_COMBINE_VALUE_OPS = T4_R2_S["combine_value_fused"] * T4_INT32_OPS_S
RING_FEATURE_BYTES = 256 * 8  #: the device ring rows write 256 int64 per input feature
RING_FEATURE_OPS = T4_R2_S["ring_feature_device"] * T4_INT32_OPS_S
#: the wire forms on the device (``PGW_SERVICE_PKS_GPU_WIRE``): the upload's unpack reads 7 and writes 8 bytes per
#: value, the reply's pack reads 8 and writes 4.5
WIRE_UNPACK_VALUE_BYTES = 15
WIRE_PACK_VALUE_BYTES = 12.5
#: the reply keys unpacked and range-checked on the device (``PGW_SERVICE_PKS_GPU_KEYS``,
#: :func:`pgw.service.pks_gpu._unpack_ksk_dev`): torch operators and bytes read + written per residue, counted
#: operator by operator on CPU (``tests/service/test_pks_keys_upload.py``); 47 launches per item
KEYS_RESIDUE_BYTES = 140
KEYS_LAUNCHES = 47


@dataclass(frozen=True)
class PksRates:
    """Rates of the pks-v3 item time model. Device rates are ESTIMATES from datasheets (the session's ``maskgen``
    phase measures the real ones on an H100); host rates were measured on the 4-vCPU development container (a
    loaded one: treat as order of magnitude)."""

    name: str = "H100 SXM (estimate)"
    int8_ops_s: float = 1.2e15  #: dense int8 GEMM (``torch._int_mm``): ~60 % of 1979 TOPS
    hbm_bytes_s: float = 2.3e12  #: torch int64 element-wise kernels: ~70 % of 3.35 TB/s
    launch_s: float = 5e-6  #: host time per eager torch operator (the floor when kernels are small)
    h2d_pageable_s: float = 10e9  #: numpy -> device (pageable)
    h2d_pinned_s: float = 20e9
    d2h_s: float = 20e9
    host_switch_row_s: float = 1.62 / 4096  #: ``pks.switch_hint`` numpy, one thread, per 4096-value row (measured)
    host_native_switch_row_s: float = 0.115 / 4096  #: ``pgw_pks.switch_hint``, 4 threads (measured)
    host_amlwe_feature_s: float = 0.46 / 8192  #: ``pks.a_mlwe_rows`` numpy per input feature (measured)
    host_stream_bytes_s: float = 1.0e9  #: ``public_ring_rows`` ChaCha20, GIL held (measured)
    host_copy_bytes_s: float = 10e9  #: numpy -> pinned staging buffer (one thread)
    #: the same on the host thread pool (:func:`pgw.service.pks_gpu.staged_copy`, 4 threads): 1.7x one thread, the
    #: lower of the ratios measured on the Kaggle T4 VM (9.2 against 5.4 GB/s at 59-212 MB, 4 vCPUs) and on the
    #: development box (17.3 against 7.6 GB/s)
    host_copy_mt_bytes_s: float = 17e9
    #: the wire forms on the host, one thread (measured on the development box): ``unpack_bits(b, 56)`` per value,
    #: ``pack_bits(reply, 36)`` per value, ``unpack_ksk`` per key residue
    host_unpack_value_s: float = 8.4e-9
    host_pack_value_s: float = 20.5e-9
    host_ksk_value_s: float = 4.4e-9
    #: SM rate of the fused NTT kernels (32-bit-instruction equivalents per second): 60 % of 132 SMs x 64 lanes x
    #: 1.83 GHz, the convention :data:`FUSED_KS_ROW_OPS` was calibrated in on a T4 (:data:`T4_INT32_OPS_S`)
    int32_ops_s: float = 0.6 * 132 * 64 * 1.83e9


H100_RATES = PksRates()
#: The Kaggle T4 of ``results/kaggle/pks-ntt-t4-r2`` (``stages``): int8 GEMM 35.7 TOPS (the hint GEMM at 72B's
#: gate_up shape), pageable upload 2.85 GB/s, pinned upload incl. the host staging copy 3.6 GB/s, reply copy 3.25
#: GB/s, host ChaCha20 1.42 GB/s; HBM 70 % of 320 GB/s. With these rates the model reproduces the run's whole items
#: (``items``: 7 linears of 7B / 32B / 72B, before and after) within about 25 % (``test_pks_fused.py``). The host
#: copy pool (``results/kaggle/pks-r3-t4``, ``round3``): 9.2 GB/s on the T4 VM's 4 vCPUs.
T4_RATES = PksRates(name="Kaggle T4 (measured)", int8_ops_s=35.7e12, hbm_bytes_s=0.7 * 320e9,
                    int32_ops_s=T4_INT32_OPS_S, h2d_pageable_s=2.85e9, h2d_pinned_s=7.2e9, host_copy_bytes_s=7.2e9,
                    host_copy_mt_bytes_s=9.2e9, d2h_s=3.25e9, host_stream_bytes_s=1.42e9)
PKS_RATES = {"h100": H100_RATES, "t4": T4_RATES}


def fused_keyswitch_row_seconds(groups: int, rates: PksRates = H100_RATES) -> float:
    """ESTIMATED seconds per output row of the fused key switch: the larger of its memory traffic and its integer
    instructions (the kernels overlap both)."""
    return max((FUSED_KS_ROW_BYTES[0] + FUSED_KS_ROW_BYTES[1] * groups) / rates.hbm_bytes_s,
               (FUSED_KS_ROW_OPS[0] + FUSED_KS_ROW_OPS[1] * groups) / rates.int32_ops_s)


def fused4_keyswitch_row_seconds(groups: int, rates: PksRates = H100_RATES) -> float:
    """ESTIMATED seconds per output row of the fused key switch with the 4-prime forward NTT."""
    return max((FUSED4_KS_ROW_BYTES[0] + FUSED4_KS_ROW_BYTES[1] * groups) / rates.hbm_bytes_s,
               (FUSED4_KS_ROW_OPS[0] + FUSED4_KS_ROW_OPS[1] * groups) / rates.int32_ops_s)


def pks_item_seconds(m: int, n: int, cols: int, path: str, rates: PksRates = H100_RATES,
                     work_bytes: int = 512 * MIB, ntt: str = "torch", kernels: str = "ntt", fwd4: bool = False
                     ) -> dict[str, float]:
    """ESTIMATED seconds of one pks-v3 item (``cols`` columns of one ``m x n`` linear) by stage, for ``path``:

    * ``"miss"``: the cache path when the hint is not cached (every item at 32B+ before 2026-11-26, and at 7B with
      the default 8 GB cache): public ``A`` on the host, its 4096-column GEMM, ``H`` to the host, the numpy switch,
      the switched hint back to the device for the key switch; ``"miss_native"``: the same with the native switch;
    * ``"hit"``: the cached hint (host) copied to the device for the key switch every item;
    * ``"device"``: :func:`pgw.service.pks_gpu.item` (only the ring rows and ``b`` go up, the reply comes back).

    Every path also does the item's GEMM and the device key switch (the same code), whose NTTs are ``ntt``: eager
    ``"torch"`` operators or the ``"fused"`` kernels (:func:`fused_keyswitch_row_seconds`). Element-wise device work
    is ``max(bytes / hbm, operators x launch_s)``. Every path includes the host's wire work (``wire_host``: the
    upload's unpack and the reply's pack, ``keys_host``: the reply keys' unpack).

    ``kernels="all"`` (the device path with ``ntt="fused"``): the second round's kernels too: the fused
    recombination + switch, the ring rows generated on the device, the wire forms on the device (``wire_host``
    disappears), and pinned copies overlapped with device work (the upload exposed only beyond the ring rows, the
    planes and the first row block's hint, the packed reply only for the last row block); and the third round's
    (2026-11-26): the reply keys unpacked and range-checked on the device (``keys_device`` instead of
    ``keys_host``), the uploads staged in pieces by the host thread pool with each piece's transfer queued as soon as
    it is in pinned memory (the host copy and PCIe overlap: ``max`` instead of their sum). ``kernels="r2"``: the second
    round without the third. ``fwd4``: the key switch
    with the 4-prime forward NTT (:func:`fused4_keyswitch_row_seconds`; off by default, slower on the T4)."""
    if kernels not in ("ntt", "r2", "all"):
        raise ValueError(f"unknown kernels {kernels!r}")
    from pgw.hemask.pks import NR, NU, PACK
    from pgw.hemask.wire import V3_KSK_BYTES
    from pgw.service.pks_gpu import UPLOAD_CHUNK, _block_bytes, item_rows

    r = rates
    groups = cols // 256
    np_ = padded_shape(m, n)[1]

    def gemm(c: int) -> float:
        return 2 * m * np_ * c * 7 / r.int8_ops_s

    def elementwise(nbytes: float, ops: float) -> float:
        return max(nbytes / r.hbm_bytes_s, ops * r.launch_s)

    ks_blocks = -(-m // (max(1, work_bytes // _block_bytes(groups)) * PACK))  # pks_gpu.keyswitch's row blocks
    if ntt not in ("torch", "fused"):
        raise ValueError(f"unknown ntt {ntt!r}")

    def key_switch(blocks: int) -> float:
        if ntt == "fused":
            return max(m * fused_keyswitch_row_seconds(groups, r), FUSED_KS_LAUNCHES * blocks * r.launch_s)
        return elementwise(m * (KS_ROW_BYTES[0] + KS_ROW_BYTES[1] * groups), 871 * blocks)

    keys = groups * 4 * 16 * NR * 8  # the item's reply keys (int64 on the device)
    t: dict[str, float] = {}
    t["y_gemm"] = gemm(cols) + m * cols * COMBINE_VALUE_BYTES / r.hbm_bytes_s
    t["key_switch"] = key_switch(ks_blocks)
    t["reply_d2h"] = groups * m * D_REPLY * 8 / r.d2h_s
    if path == "device" and kernels in ("all", "r2") and ntt == "fused":
        rows = item_rows(m, np_, cols, groups, work_bytes)
        blocks = -(-m // rows)
        reply_vals = groups * m * D_REPLY

        def fused(nbytes: float, ops: float, launches: float) -> float:
            return max(nbytes / r.hbm_bytes_s, ops / r.int32_ops_s, launches * r.launch_s)

        if kernels == "all":  # the keys' wire bytes go up and the device unpacks and range-checks them
            t["keys_device"] = fused(keys // 8 * KEYS_RESIDUE_BYTES, 0, KEYS_LAUNCHES)
        else:
            t["keys_host"] = keys // 8 * r.host_ksk_value_s
        t["ring_rows_device"] = fused(n * RING_FEATURE_BYTES, n * RING_FEATURE_OPS, 1)
        t["planes"] = (n * A_PLANES_FEATURE_BYTES + n * cols * (B_PLANES_VALUE_BYTES + WIRE_UNPACK_VALUE_BYTES)) \
            / r.hbm_bytes_s
        t["y_gemm"] = gemm(cols) + fused(m * cols * FUSED_COMBINE_VALUE_BYTES, m * cols * FUSED_COMBINE_VALUE_OPS,
                                         blocks * cols // 512)
        hint = gemm(NU) + fused(m * NU * FUSED_COMBINE_VALUE_BYTES, m * NU * FUSED_SWITCH_VALUE_OPS, blocks * 8)
        t["hint_gemm_switch"] = hint
        t["key_switch"] = max(m * (fused4_keyswitch_row_seconds(groups, r) if fwd4 else
                                   fused_keyswitch_row_seconds(groups, r)),
                              (FUSED4_KS_LAUNCHES if fwd4 else FUSED_KS_LAUNCHES) * blocks * r.launch_s)
        t["reply_pack_device"] = reply_vals * WIRE_PACK_VALUE_BYTES / r.hbm_bytes_s
        # the upload's wire bytes (7 per value) and the keys (uint32) through pinned memory on a side stream: exposed
        # only beyond the ring rows, the planes and the first row block's hint
        if kernels == "all":  # staged in pieces by the host thread pool, each piece's transfer queued when it is there
            up = n * cols * 7 + groups * V3_KSK_BYTES
            upload = max(up / r.h2d_pinned_s, up / r.host_copy_mt_bytes_s) + min(up, UPLOAD_CHUNK) / \
                r.host_copy_mt_bytes_s
        else:
            upload = (n * cols * 7 + keys // 2) * (1 / r.h2d_pinned_s + 1 / r.host_copy_bytes_s)
        t["upload_h2d"] = max(0.0, upload - (t["ring_rows_device"] + t["planes"] + hint * min(1.0, rows / m)))
        # the packed reply (4.5 bytes per value) back and into the wire buffer: every row block's copy but the last
        # overlaps the next block
        t["reply_d2h"] = reply_vals * 4.5 * (1 / r.d2h_s + 1 / r.host_copy_bytes_s) * min(1.0, rows / m)
        return t
    # the wire forms on the host (every path but the device one with ``kernels="all"``): the upload's unpack, the
    # reply's pack, the keys' unpack (``PKSProvider.run_item``; not modelled before this round)
    t["wire_host"] = n * cols * r.host_unpack_value_s + groups * m * D_REPLY * r.host_pack_value_s
    t["keys_host"] = keys // 8 * r.host_ksk_value_s
    if path == "device":
        blocks = -(-m // item_rows(m, np_, cols, groups, work_bytes))
        t["ring_rows_host"] = n * 2048 / r.host_stream_bytes_s
        t["upload_h2d"] = (n * 2048 + n * cols * 8 + keys) / r.h2d_pageable_s
        t["planes"] = (n * A_PLANES_FEATURE_BYTES + n * cols * B_PLANES_VALUE_BYTES) / r.hbm_bytes_s
        t["hint_gemm_switch"] = gemm(NU) + elementwise(m * NU * (COMBINE_VALUE_BYTES + SWITCH_VALUE_BYTES),
                                                       blocks * (ITEM_OPS_PER_BLOCK - 871))
        t["key_switch"] = key_switch(blocks)
        return t
    t["y_roundtrip"] = m * cols * 8 / r.d2h_s + m * cols * 8 / r.h2d_pageable_s
    t["hint_h2d"] = m * NU * 8 / r.h2d_pageable_s + keys / r.h2d_pageable_s  # + the reply keys
    if path == "hit":
        return t
    if path not in ("miss", "miss_native"):
        raise ValueError(f"unknown path {path!r}")
    t["a_host"] = n * 2048 / r.host_stream_bytes_s + n * r.host_amlwe_feature_s
    t["a_h2d"] = n * NU * 7 / r.h2d_pinned_s
    t["hint_gemm"] = gemm(NU) + m * NU * COMBINE_VALUE_BYTES / r.hbm_bytes_s
    t["hint_d2h"] = m * NU * 8 / r.d2h_s
    t["host_switch"] = m * (r.host_switch_row_s if path == "miss" else r.host_native_switch_row_s)
    return t


D_REPLY = 256  # reply values per output row and group (8192 per 32 rows)


def pks_throughput(model: str, path: str, cfg: MemConfig | None = None, rates: PksRates = H100_RATES
                   ) -> dict[str, object]:
    """ESTIMATED mask slots per second of one GPU serving pks-v3 items of ``cfg.maskgen_cols`` columns for every
    linear of ``model`` in turn (one decode cycle: ``cols`` slots of every linear), items one after another."""
    cfg = cfg or MemConfig()
    lins = MODELS[model].linears(cfg.masked_head)
    total = 0.0
    stages: dict[str, float] = {}
    for _, m, n in lins:
        for k, v in pks_item_seconds(m, n, cfg.maskgen_cols, path, rates, cfg.pks_work_bytes, cfg.pks_ntt,
                                     cfg.pks_kernels).items():
            stages[k] = stages.get(k, 0.0) + v
            total += v
    return {"model": model, "path": path, "ntt": cfg.pks_ntt, "kernels": cfg.pks_kernels, "cycle_s": round(total, 1),
            "slots_per_s": round(cfg.maskgen_cols / total, 2),
            "hint_gb_per_seed": round(pks_model_hint_bytes(lins) / 1e9, 1),
            "stages_s": {k: round(v, 2) for k, v in sorted(stages.items(), key=lambda kv: -kv[1])}}


def pks_throughput_table(models: Sequence[str], cfg: MemConfig | None = None, rates: PksRates = H100_RATES) -> str:
    cfg = cfg or MemConfig()
    rows = [f"ESTIMATES ({rates.name}; host rates measured on a loaded 4-vCPU box; "
            f"key-switch NTTs: {cfg.pks_ntt}; device-item kernels: {cfg.pks_kernels})",
            "| model | hint GB / seed | path | s per cycle | slots/s | largest stages (s per cycle) |",
            "|---|---|---|---|---|---|"]
    for model in models:
        for path in ("miss", "miss_native", "hit", "device"):
            s = pks_throughput(model, path, cfg, rates)
            top = ", ".join(f"{k} {v}" for k, v in list(s["stages_s"].items())[:3])  # type: ignore[attr-defined]
            rows.append(f"| {model} | {s['hint_gb_per_seed']} | {path} | {s['cycle_s']} | {s['slots_per_s']} | {top} |")
    return "\n".join(rows)


# ---- the plan ---------------------------------------------------------------------------------------------
def _device_lists(linears: Sequence[tuple[str, int, int]], cfg: MemConfig) -> list[list[tuple[str, int, int]]]:
    """Per device, the ``(key, m_shard, n)`` it holds."""
    if cfg.tp > 1 and cfg.pipeline > 1:
        raise ValueError("tensor parallel and by-layer placement do not combine")
    if cfg.tp > 1:
        from pgw.service.tensor_parallel import shard_bounds

        devs: list[list[tuple[str, int, int]]] = [[] for _ in range(cfg.tp)]
        for key, m, n in linears:
            if key.endswith(".head"):  # the masked head is one ComputeKernel on the group's first device
                devs[0].append((key, m, n))
                continue
            for j, (m0, m1) in enumerate(shard_bounds(m, cfg.tp)):
                devs[j].append((key, m1 - m0, n))
        return devs
    if cfg.pipeline > 1:
        from pgw.service.registry import place_layers

        layer_of = [int(k.split(".")[0]) for k, _, _ in linears]
        nlayers = max(layer_of) + 1
        lb = [0] * nlayers
        for (_, m, n), li in zip(linears, layer_of, strict=True):
            lb[li] += m * n
        placement = place_layers(lb, [f"cuda:{i}" for i in range(cfg.pipeline)])
        devs = [[] for _ in range(cfg.pipeline)]
        for lin, li in zip(linears, layer_of, strict=True):
            devs[int(str(placement[li]).split(":")[1])].append(lin)
        return devs
    return [list(linears)]


def plan(model: str, linears: Sequence[tuple[str, int, int]], gpu: GpuSpec, cfg: MemConfig | None = None) -> MemPlan:
    """Memory plan of serving ``linears`` (``(key, m, n)``) on ``gpu`` (``cfg.tp`` / ``cfg.pipeline`` of them)."""
    cfg = cfg or MemConfig()
    legacy = cfg.rev != "current"
    device_hint = pks_device_hint(cfg, linears)
    plans = []
    ks = sorted(set(cfg.rings_k))
    warm_k = cfg.rings_k[0]
    gemv_rows = gpu.gemv_max_rows
    for di, lins in enumerate(_device_lists(linears, cfg)):
        dp = DevicePlan(di)
        if not lins:
            plans.append(dp)
            continue
        pads = [(m, n, *padded_shape(m, n)) for _, m, n in lins]
        weights = sum(mp * np_ for _, _, mp, np_ in pads)
        n_max = max(n for _, n, _, _ in pads)
        m_max = max(m for m, _, _, _ in pads)
        st = dp.steady
        st["weights"] = weights * (2 if cfg.rev == "run1" else 1)  # run1 kept the unpadded copy too
        st["rowsums"] = sum(8 * mp for _, _, mp, _ in pads)
        if cfg.maskgen:
            st["maskgen_consts"] = sum(2 * 8 * m for m, _, _, _ in pads)
        streams = 2  # the default stream and the executor's graph stream
        if cfg.cuda_graphs and cfg.graph_buckets:
            bcap = max(cfg.graph_buckets) // 4
            st["graph_arenas"] = bcap * n_max * 8 + bcap * m_max * 8
            # graphs are captured lazily for any served K whose rows the fused GEMV does not take (warm-up
            # captures the first ring's); they share one pool sized by the largest body
            pool = 0
            for k in ks if not legacy else [warm_k, *ks]:
                for p in cfg.graph_buckets:
                    if p // (k // 8) <= (gemv_rows if k <= 32 else 0):
                        continue
                    for m, n, mp, np_ in pads:
                        pool = max(pool, _graph_body_bytes(k, p, n, np_, mp, m, legacy))
            st["graph_pool"] = pool
        if cfg.lane:
            rmax = min(cfg.lane_max_rows, gemv_rows)
            st["lane_buffers"] = rmax * n_max * 4 + rmax * m_max * 4
            streams += 1
        if cfg.persistent:
            st["persistent"] = 4 * n_max * 4 + 4 * m_max * 4 + 256
        if cfg.maskgen:
            streams += cfg.maskgen_concurrency
        st["context_workspaces"] = cfg.context_bytes + streams * cfg.cublas_workspace_bytes
        non_weight = sum(v for kk, v in st.items() if kk != "weights")
        st["allocator_slack"] = int(cfg.fragmentation * non_weight)

        # ---- load / warm-up transients
        big_m, big_n, big_mp, big_np = max(pads, key=lambda t: t[2] * t[3])
        if cfg.rev == "run1":
            dp.load["rowsum_int64_weight_copy"] = 8 * big_mp * big_np
        elif cfg.rev == "bfee514":
            dp.load["upload_unpadded_copy"] = big_m * big_n
            dp.load["rowsum_chunk"] = max(8 * min(4096, mp) * np_ for _, _, mp, np_ in pads)
        else:
            dp.load["rowsum_chunk"] = 32 * MIB
        if not gpu.int8_tensor_cores_triton and di == 0:  # the stream variant's timing gate (T4 class)
            gate = 2 * 64 * MIB + (2 * 8 * 64 * MIB if legacy else 2 * 32 * MIB)
            dp.load["triton_timing_gate"] = gate

        # ---- serving transients (one eager call per device; maskgen items concurrently)
        eager = 0
        for k in ks:
            for m, n, mp, np_ in pads:
                b = cfg.max_batch_rows
                if not legacy:
                    def work(r: int, k: int = k, n: int = n, np_: int = np_, mp: int = mp, m: int = m) -> int:
                        return _eager_bytes(k, r, n, np_, mp, m, False)

                    b = chunk_rows_for(cfg.eager_work_bytes, work, b)
                eager = max(eager, _eager_bytes(k, b, n, np_, mp, m, legacy))
        dp.serving["eager_call"] = eager
        if cfg.maskgen:
            item = max(_maskgen_item_bytes(m, n, cfg, legacy, device_hint) for m, n, _, _ in pads)
            dp.serving["maskgen_items"] = cfg.maskgen_concurrency * item
            if cfg.rev == "bfee514" and not cfg.warmup:  # row sums for the maskgen constant via an int64 copy
                dp.serving["maskgen_const_int64_copy"] = 8 * big_mp * big_np
        plans.append(dp)
    return MemPlan(model, gpu, cfg, plans)


# ---- the whole service: the base model plus fused lane entries (model variants) ------------------------------
@dataclass(frozen=True)
class LaneEntryShape:
    """A fused lane entry (:class:`pgw.service.fused2_lane.Fused2LaneEntry`) by its public shapes: one
    ``(n1, m1, m2)`` per trip item (``m2 = 0``: a single item). ``maskgen``: the service also serves encrypted
    maskgen for its linears (``PGW_SERVICE_FUSED2_MASKGEN``), which keeps a second, padded copy of every linear on
    the device (:meth:`pgw.service.fused2_lane.Fused2MaskgenModel.kernel`, built on a linear's first use)."""

    name: str
    items: tuple[tuple[int, int, int], ...]
    k: int = 56
    maskgen: bool = True
    variant: bool = False


def fused_entry_shape(model: str, *, head: bool = True, maskgen: bool = True, name: str | None = None,
                      variant: bool = False) -> LaneEntryShape:
    """The fused (two trips per layer) entry of a preset model, as ``PGW_SERVICE_FUSED2_FROM_PACK`` derives it:
    layer 0's ``qkv`` single, per layer the pairs ``(o, gate_up)`` and ``(down, next qkv)``, the last ``down``
    single and, with ``head``, its pair with the folded LM head. A model variant converts some layers to one trip
    with tables of about the same size, so a preset plans its entry with the same shapes (``variant=True`` only
    labels it; a live service plans a variant from its real item table)."""
    s = MODELS[model]
    q, kv = s.heads * s.head_dim, s.kv_heads * s.head_dim
    m_qkv, m_gu = q + 2 * kv, 2 * s.intermediate
    items: list[tuple[int, int, int]] = [(s.hidden, m_qkv, 0)]
    for i in range(s.layers):
        items.append((q, s.hidden, m_gu))
        items.append((s.intermediate, s.hidden, m_qkv if i + 1 < s.layers else 0))
    if head:
        items.append((s.intermediate, s.hidden, s.vocab))
    return LaneEntryShape(name or f"{model}-fused", tuple(items), maskgen=maskgen, variant=variant)


def lane_entry_bytes(entry: LaneEntryShape, cfg: MemConfig | None = None) -> dict[str, int]:
    """Device bytes a fused lane entry holds, by part: the pair ops' int8 weights (unpadded, one copy per item:
    :class:`pgw.core.ring64.PairOp`), their int64 multipliers and row buffers, the lane graphs (one per item and
    row count) and, with ``entry.maskgen``, the maskgen kernels' padded weight copies with their per-row
    constants."""
    cfg = cfg or MemConfig()
    r = cfg.lane_max_rows
    bpe = entry.k // 8
    weights = hmul = bufs = copies = 0
    prev: tuple[int, int, int] | None = None
    for n1, m1, m2 in entry.items:
        weights += m1 * n1 + m2 * m1
        pair = m2 > 0
        if pair:
            hmul += 8 * m1
        in_e, out_e = n1 + (m1 if pair else 0), m1 + m2
        bufs += r * in_e * bpe + r * in_e * 8 + r * m1 * 8 + r * out_e * bpe
        # split-K partials: several for a short stage, one for a long one (pair_config aims at a few programs per SM)
        bufs += sum(max(1, min(cfg.fused_split, -(-cfg.fused_split * 2048 // max(1, m)))) * r * 8 * max(1, m)
                    for m in (m1, m2))
        # one maskgen kernel per linear: the last down is the first stage of two items (alone, then with the head)
        first_again = prev is not None and prev[2] == 0 and prev[:2] == (n1, m1)
        for m, n in (() if first_again else ((m1, n1),)) + (((m2, m1),) if pair else ()):
            mp, np_ = padded_shape(m, n)
            copies += mp * np_ + 8 * mp + 2 * 8 * m
        prev = (n1, m1, m2)
    out = {"weights": weights, "multipliers": hmul, "row_buffers": bufs,
           "lane_graphs": len(entry.items) * r * cfg.lane_graph_bytes if cfg.cuda_graphs and cfg.lane else 0}
    if entry.maskgen:
        out["maskgen_weight_copies"] = copies
    return out


def lane_graph_count(linears: Sequence[tuple[str, int, int]], cfg: MemConfig | None = None) -> int:
    """Trip-lane CUDA graphs of a base model: one per linear, served ring and row count."""
    cfg = cfg or MemConfig()
    if not (cfg.lane and cfg.cuda_graphs):
        return 0
    return len(linears) * len(cfg.rings_k) * cfg.lane_max_rows


def hint_job_bytes(n_max: int, cfg: MemConfig | None = None, cols: int = 4096) -> int:
    """Transient device bytes of one provisioning hint block (:class:`pgw.hemask.hint_gpu.GpuHintPlanes` on
    ``hint_block_rows`` rows of a linear with ``n_max`` inputs): the block's weights, ``A``'s byte planes (uint8,
    then the int16 and int8 copies of one plane and its transpose), the int32 product, the int64 accumulator with
    two temporaries and the output planes."""
    cfg = cfg or MemConfig()
    rows = cfg.hint_block_rows
    return rows * n_max + n_max * cols * (8 + 2 + 1 + 1) + rows * cols * (4 + 3 * 8 + 8)


def service_reserve_bytes(linears: Sequence[tuple[str, int, int]], gpu: GpuSpec, cfg: MemConfig | None = None,
                          n_max: int | None = None) -> dict[str, int]:
    """What a service still needs on the device beyond its base model's resident tensors, before any fused entry:
    the CUDA context and workspaces, the base model's serving transients, its lane graphs and one provisioning
    hint block."""
    cfg = cfg or MemConfig()
    d = plan("base", linears, gpu, cfg).devices[0]
    out = {"context_workspaces": d.steady.get("context_workspaces", 0), "graph_pool": d.steady.get("graph_pool", 0),
           "eager_call": d.serving.get("eager_call", 0), "maskgen_items": d.serving.get("maskgen_items", 0),
           "lane_graphs": lane_graph_count(linears, cfg) * cfg.lane_graph_bytes}
    if cfg.provision_hint:
        out["hint_job"] = hint_job_bytes(n_max or max(n for _, _, n in linears), cfg)
    return out


@dataclass
class EntryDecision:
    """One fused lane entry in a :class:`ServicePlan`: what it needs and whether it is served."""

    name: str
    parts: dict[str, int]
    fits: bool
    free_before: int
    variant: bool = False

    @property
    def need(self) -> int:
        return sum(self.parts.values())

    def message(self, gpu: str = "the GPU") -> str:
        """One line for the log, ``/readyz`` and the client (public shapes only)."""
        parts = ", ".join(f"{k} {v / GIB:.2f}" for k, v in self.parts.items() if v >= 0.05 * GIB)
        if self.fits:
            return (f"{self.name} needs {self.need / GIB:.2f} GiB of GPU memory ({parts}); "
                    f"{self.free_before / GIB:.2f} GiB were free on {gpu}")
        return (f"{self.name} does not fit {gpu}: it needs {self.need / GIB:.2f} GiB of GPU memory ({parts}) next "
                f"to the models already served, and {max(0, self.free_before) / GIB:.2f} GiB are free "
                f"({(self.need - self.free_before) / GIB:.2f} GiB short); serve it on a GPU with more memory")


@dataclass
class ServicePlan:
    """The base model plus every enabled fused lane entry on one device."""

    gpu: GpuSpec
    base: dict[str, int]
    entries: list[EntryDecision]

    @property
    def base_bytes(self) -> int:
        return sum(self.base.values())

    @property
    def peak(self) -> int:
        return self.base_bytes + sum(e.need for e in self.entries if e.fits)

    @property
    def headroom(self) -> int:
        return self.gpu.total_bytes - self.peak

    @property
    def refused(self) -> list[EntryDecision]:
        return [e for e in self.entries if not e.fits]

    @property
    def fits(self) -> bool:
        return self.base_bytes <= self.gpu.total_bytes and not self.refused

    def summary(self) -> dict[str, object]:
        return {"gpu": self.gpu.name, "capacity_gib": round(self.gpu.total_bytes / GIB, 2),
                "base_gib": round(self.base_bytes / GIB, 2), "peak_gib": round(self.peak / GIB, 2),
                "headroom_gib": round(self.headroom / GIB, 2), "fits": self.fits,
                "base": {k: round(v / GIB, 3) for k, v in self.base.items()},
                "entries": [{"name": e.name, "need_gib": round(e.need / GIB, 2), "fits": e.fits,
                             "variant": e.variant, "parts": {k: round(v / GIB, 3) for k, v in e.parts.items()}}
                            for e in self.entries]}

    def lines(self) -> list[str]:
        """The plan as log lines: the base, one line per entry, the total."""
        g = self.gpu
        out = [f"{g.name} ({g.total_bytes / GIB:.2f} GiB): base model with its serving reserve "
               f"{self.base_bytes / GIB:.2f} GiB ("
               + ", ".join(f"{k} {v / GIB:.2f}" for k, v in self.base.items() if v >= 0.05 * GIB) + ")"]
        out += [e.message(g.name) for e in self.entries]
        out.append(f"planned peak {self.peak / GIB:.2f} GiB, headroom {self.headroom / GIB:.2f} GiB"
                   + (f"; refused: {', '.join(e.name for e in self.refused)}" if self.refused else ""))
        return out


def admit_entries(capacity: int, committed: int, entries: Sequence[LaneEntryShape], cfg: MemConfig | None = None
                  ) -> list[EntryDecision]:
    """Admit fused lane entries in order next to ``committed`` bytes (resident plus reserved): an entry that does
    not fit in what is left is refused and takes nothing (a later, smaller one may still fit)."""
    cfg = cfg or MemConfig()
    out: list[EntryDecision] = []
    used = int(committed)
    for e in entries:
        parts = lane_entry_bytes(e, cfg)
        need = sum(parts.values())
        free = int(capacity) - used
        ok = need <= free
        out.append(EntryDecision(e.name, parts, ok, free, e.variant))
        if ok:
            used += need
    return out


#: Parts of a fused entry that are allocated after it loads (lane graphs at the lane's start, a maskgen kernel's
#: weight copy on the linear's first maskgen item): a live service keeps them reserved for the entries it admitted.
ENTRY_LATER_PARTS = ("lane_graphs", "maskgen_weight_copies")


def admit_live(capacity: int, resident: int, reserve: int, pending: int, entry: LaneEntryShape,
               cfg: MemConfig | None = None) -> EntryDecision:
    """The decision for one fused entry on a live device: ``capacity`` (the device's total), ``resident`` bytes
    allocated now (the base model and the entries loaded so far), ``reserve`` (:func:`service_reserve_bytes`, summed)
    and ``pending`` (the :data:`ENTRY_LATER_PARTS` of the entries admitted so far)."""
    parts = lane_entry_bytes(entry, cfg)
    free = int(capacity) - int(resident) - int(reserve) - int(pending)
    return EntryDecision(entry.name, parts, sum(parts.values()) <= free, free, entry.variant)


def plan_service(linears: Sequence[tuple[str, int, int]], gpu: GpuSpec, entries: Sequence[LaneEntryShape],
                 cfg: MemConfig | None = None, *, resident: int | None = None) -> ServicePlan:
    """The memory plan of a service on one device: its base model (``linears``, with the masked head when served),
    then each fused lane entry in order (:func:`admit_entries`).

    ``resident``: bytes the live device already holds (``torch.cuda.memory_allocated`` after the base model
    loaded); the plan then counts them in place of the planned resident tensors and adds what is still to come
    (:func:`service_reserve_bytes`). Without it everything is planned from shapes."""
    cfg = cfg or MemConfig()
    widest = max([n for _, _, n in linears] + [max(n1, m1) for e in entries for n1, m1, _ in e.items])
    reserve = service_reserve_bytes(linears, gpu, cfg, n_max=widest)
    if resident is not None:
        base = {"resident": int(resident), **reserve}
    else:
        d = plan("base", linears, gpu, cfg).devices[0]
        base = {k: v for k, v in d.steady.items() if k not in reserve}
        base.update(reserve)
    return ServicePlan(gpu, base, admit_entries(gpu.total_bytes, sum(base.values()), entries, cfg))


def plan_model(model: str, gpu: str, cfg: MemConfig | None = None) -> MemPlan:
    """:func:`plan` for a preset model (:data:`MODELS`) and GPU (:data:`GPUS`)."""
    cfg = cfg or MemConfig()
    return plan(model, MODELS[model].linears(cfg.masked_head), GPUS[gpu], cfg)


def plan_table(models: Sequence[str], gpus: Sequence[str], cfg: MemConfig | None = None,
               tps: Sequence[int] = (1,)) -> str:
    """Markdown table: peak GiB per device (load / serving), headroom, fits."""
    cfg = cfg or MemConfig()
    rows = ["| model | GPU | TP | weights/dev | steady | peak load | peak serving | capacity | headroom | fits |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for model in models:
        for g in gpus:
            for tp in tps:
                s = plan_model(model, g, replace(cfg, tp=tp)).summary()
                rows.append(f"| {model} | {g} | {tp} | {s['weights_gib']} | {s['steady_gib']} | {s['peak_load_gib']} "
                            f"| {s['peak_serving_gib']} | {s['capacity_gib']} | {s['headroom_gib']} "
                            f"| {'yes' if s['fits'] else '**no**'} |")
    return "\n".join(rows)


def gpu_spec_of(device: object) -> GpuSpec:  # pragma: no cover - GPU only
    """The :class:`GpuSpec` of a live CUDA device (its reported capacity; Triton's int8 dot needs cc >= 8.0)."""
    import torch

    props = torch.cuda.get_device_properties(device)  # type: ignore[arg-type]
    tc = int(props.major) >= 8
    return GpuSpec(str(props.name), int(props.total_memory), tc, 16 if tc else 1, "live device")


def check_fit(model: str, linears: Sequence[tuple[str, int, int]], gpu: GpuSpec, cfg: MemConfig,
              resident: Sequence[int] = ()) -> str | None:
    """``None`` if ``linears`` fit on the device(s) next to ``resident`` bytes already allocated per device
    (index-aligned with the plan's devices), else a one-line explanation with the planned breakdown."""
    p = plan(model, linears, gpu, cfg)
    worst = None
    for d in p.devices:
        extra = resident[d.device] if d.device < len(resident) else 0
        over = d.peak + extra - gpu.total_bytes
        if over > 0 and (worst is None or over > worst[0]):
            worst = (over, d, extra)
    if worst is None:
        return None
    over, d, extra = worst
    parts = ", ".join(f"{k} {v / GIB:.2f}" for k, v in {**d.steady, **d.load, **d.serving}.items() if v >= 0.05 * GIB)
    return (f"model {model} is planned to need {(d.peak + extra) / GIB:.2f} GiB on device {d.device} "
            f"({gpu.name}, {gpu.total_bytes / GIB:.2f} GiB; already allocated {extra / GIB:.2f} GiB): "
            f"{over / GIB:.2f} GiB short [GiB: {parts}]; see python -m pgw.service.memplan")


def max_fitting(model: str, gpu: str, cfg: MemConfig, field_name: str, candidates: Sequence[int]) -> int | None:
    """The largest of ``candidates`` for ``cfg.<field_name>`` with which the plan fits (``None``: none)."""
    best = None
    for c in sorted(candidates):
        kw: dict[str, Any] = {field_name: c}
        if plan_model(model, gpu, replace(cfg, **kw)).fits:
            best = c
    return best


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pgw.service.memplan", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", action="append", help=f"one of {sorted(MODELS)} (repeat; default: all)")
    ap.add_argument("--gpu", action="append", help=f"one of {sorted(GPUS)} (repeat; default: all)")
    ap.add_argument("--tp", default="1", help="tensor-parallel degrees, comma separated")
    ap.add_argument("--pipeline", type=int, default=1, help="by-layer placement over this many GPUs")
    ap.add_argument("--rev", default="current", choices=["current", "bfee514", "run1"])
    ap.add_argument("--no-masked-head", action="store_true")
    ap.add_argument("--no-lane", action="store_true")
    ap.add_argument("--persistent", action="store_true")
    ap.add_argument("--max-batch-rows", type=int, default=4096)
    ap.add_argument("--eager-work-mb", type=int, default=EAGER_WORK_BYTES >> 20)
    ap.add_argument("--maskgen-concurrency", type=int, default=2)
    ap.add_argument("--maskgen-cols", type=int, default=1024)
    ap.add_argument("--maskgen-wire", default="v3", choices=["v2", "v3"])
    ap.add_argument("--pks-hint", default="auto", choices=["auto", "device", "cache"],
                    help="pks-v3 provider hint: recomputed per item on the device, or cached on the host")
    ap.add_argument("--pks-cache-gb", type=float, default=8.0)
    ap.add_argument("--pks-work-mb", type=int, default=512)
    ap.add_argument("--pks-ntt", default="fused", choices=["torch", "fused"],
                    help="pks-v3 key-switch NTTs: fused Triton kernels (auto on CUDA after the self-test) or torch")
    ap.add_argument("--pks-kernels", default="all", choices=["all", "r2", "ntt"],
                    help="pks-v3 device item: every device step (auto on CUDA after the self-tests), the second "
                         "round's (host reply keys, unstaged uploads) or the fused NTTs only")
    ap.add_argument("--pks-gpu", default="h100", choices=sorted(PKS_RATES),
                    help="--pks-throughput rates: h100 (datasheet estimates) or t4 (the Kaggle T4 measurements)")
    ap.add_argument("--pks-throughput", action="store_true",
                    help="ESTIMATED pks-v3 mask slots/s per GPU by hint path (H100 rates) instead of the memory plan")
    ap.add_argument("--fused-entries", type=int, default=0,
                    help="plan the whole service on one GPU: the base model plus this many fused lane entries with "
                         "maskgen (1: the fused schedule; 2: plus one model variant such as qwen2.5-7b-instruct-fast)")
    ap.add_argument("--json", action="store_true", help="one JSON object per (model, GPU, TP) with the breakdown")
    a = ap.parse_args(argv)
    cfg = MemConfig(masked_head=not a.no_masked_head, lane=not a.no_lane, persistent=a.persistent,
                    max_batch_rows=a.max_batch_rows, eager_work_bytes=a.eager_work_mb << 20,
                    maskgen_concurrency=a.maskgen_concurrency, maskgen_cols=a.maskgen_cols, rev=a.rev,
                    maskgen_wire=a.maskgen_wire, pks_hint=a.pks_hint, pks_cache_bytes=int(a.pks_cache_gb * 1e9),
                    pks_work_bytes=a.pks_work_mb << 20, pks_ntt=a.pks_ntt, pks_kernels=a.pks_kernels,
                    pipeline=a.pipeline)
    models = a.model or list(MODELS)
    gpus = a.gpu or list(GPUS)
    tps = [int(t) for t in a.tp.split(",")]
    for m in models + gpus:
        if m not in MODELS and m not in GPUS:
            ap.error(f"unknown model or GPU {m!r}")
    if a.pks_throughput:
        if a.json:
            for model in models:
                for path in ("miss", "miss_native", "hit", "device"):
                    print(json.dumps(pks_throughput(model, path, cfg, PKS_RATES[a.pks_gpu])))
        else:
            print(pks_throughput_table(models, cfg, PKS_RATES[a.pks_gpu]))
        return 0
    if a.fused_entries:
        # the whole service: the base model, its fused entry and model variants (each one more fused entry)
        for model in models:
            ents = [fused_entry_shape(model, name=f"{model} fused entry {i + 1}", variant=i > 0)
                    for i in range(a.fused_entries)]
            for g in gpus:
                sp = plan_service(MODELS[model].linears(cfg.masked_head), GPUS[g], ents, cfg)
                print(json.dumps(sp.summary()) if a.json else "\n".join(sp.lines()))
        return 0
    if a.json:
        for model in models:
            for g in gpus:
                for tp in tps:
                    s = plan_model(model, g, replace(cfg, tp=tp)).summary()
                    print(json.dumps(s))
        return 0
    print(plan_table(models, gpus, cfg, tps))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
