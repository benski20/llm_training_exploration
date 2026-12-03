"""Automatic mask supply: what a machine and a link can sustain, and the mask method and sizes that follow.

Pure functions (no I/O except :func:`detect_machine` and :func:`shape_from_pack`), used by ``pgw setup``, the status
view and the run-time scaler of the client library. Every size comes from the model's own shape (its pack's linear
specs), never from a model name: a 32B pack gets 32B numbers.

**The network model** (:func:`pass_ms`; the same formula as ``benchmarks/wan_model.py``, which imports it)::

    pass = trips x (RTT + o) + device + up_bytes / up_bw + down_bytes / down_bw       tok/s = tau / pass

**The mask rule** (:func:`plan_masks`; the numbers are the module constants below, measured at 7B and scaled by the
model's shape):

1. *Demand*: ``streams x rows x passes/s x 1.25``, where ``passes/s`` is what the link allows (:func:`pass_ms` plus
   the client's own work per pass) and ``rows`` is the mask rows per pass (1, or ``spec_rows`` with speculation). The
   1.25 covers prompts (one slot per prompt token).
2. *CPU budget*: every physical core but one (but two from 8 cores) for the mask factory, at the lowest priority;
   under the same-zone profile the cores its thread split leaves beside the decode cores.
3. *Plain supply* (:func:`plain_layout`): one factory process with a thread per budgeted core (one process per
   16 threads). Threads inside one process stop adding (2.4x at 4 threads and by that measure 3.4x at 12) where
   processes add up (measured at 7B shapes on 4 AMX cores: 82 slots/s from one process of 3 threads, 116 from 3
   processes of one), but a process per core is opt-in (``per_core``, the ``mask_per_core`` option): on a
   32-vCPU client at 7B twelve processes filled a cold stock at 75 slots/s against 62, and slowed the requests
   themselves (the prompt pass of 4,000 tokens 215 s against 174 s, a short answer 8.6 against 18.5 tokens/s,
   also while the processes were paused). The rest of this rule is the ``per_core`` layout:
   One process takes ``0.00314 ms x MB of int8 weights + 11.8 ms x million output elements`` per slot with AMX
   (36.8 ms at 7B, 4.7 ms at 0.5B, 160 ms at 32B measured), the weight part slower in proportion without AMX;
   several processes together reach 86 % of the sum. Fewer processes when memory does not hold them (a third of
   what is left beside the model's files and the client is theirs, the rest the stock's; the spare cores then
   become threads of the processes that fit) or when the stock's
   disk takes fewer slots per second than they make (90 % of its measured write rate; the factory is then also
   rate-limited to that, so that it never fills the page cache faster than the disk empties it).
4. *Provider-assisted supply* (``pks-v3``): the smaller of the CPU bound (35 ms of one core per slot at 7B, scaled by
   the model's output elements) and the link bound (12.9 MB per slot at 7B, scaled the same way, on at most half of
   the measured throughput in each direction).
5. *Choice*: plain when it covers the demand. Otherwise ``pks-v3`` only when it is allowed, the link's throughput
   was measured and it gives at least 1.5 times the plain supply. Otherwise plain, with a warning and the fix.
6. *Workers and threads*: plain as rule 3; ``pks-v3`` one single-threaded worker per budgeted CPU (at most 64).
   While a request decodes, a plain factory that runs at all (the stock is short) keeps to the cores that are not
   the decode's (:func:`reserved_cores`; ``decode_threads`` of the plan, applied through the yield directory of
   :mod:`pgw.sdk.maskyield`).
7. *Stock*: the target is four typical requests per stream (256 prompt + 256 answer tokens times ``rows``), at
   least two minutes of demand, at most 16384 slots and at most half of the free disk; the initial stock is one
   typical request.

**The run-time scaler** (:class:`SupplyTracker`, :func:`scale_step`): when requests wait for masks, or consumption
outruns production while the stock is below a quarter of its target, for 20 s, the factory is given every core; when
that is not enough and ``mask_assist="auto"`` and the measured link allow it, it switches to ``pks-v3``.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

__all__ = ["REF_7B", "LinkInfo", "MachineInfo", "MaskPlan", "ModelShape", "StockFit", "SupplyTracker",
           "WorkerLayout", "context_of_pack", "detect_machine", "layout_line", "measure_disk_mbps", "on_disk_target",
           "pass_ms", "pks_slots_per_s", "plain_layout", "plain_slots_per_s", "plan_masks", "prompt_room",
           "reserved_cores", "same_zone_tok_s", "scale_step", "shape_from_pack", "stock_fit", "supply_warning",
           "tok_s", "worker_ms_per_slot"]

MB = 1e6
#: H100 time per MB of int8 weights read by a trip (``benchmarks/scaling_model.py``, the measured 7B calibration).
DEVICE_MS_PER_MB = 0.186 / 233.0
#: Client (gateway) work per pass and row at 7B, measured (``scaling_model.GW_7B_MS_PER_TOKEN``); scaled by the
#: model's output elements.
CLIENT_7B_MS_PER_ROW = 10.8
#: The same-zone server profile, calibrated on what was measured on AWS on 2026-12-01 (7B, one row per pass, an
#: L40S provider with weight prefetch, a 16-core / 32-vCPU client in the provider's zone, CPUs kept awake on both
#: sides: 19-21 tokens/s in the benchmarks, 17-19 through `pgw sdk serve` and PGW Chat): per token the provider's
#: device 8.5 ms, the network and the lane 22-26 ms over 113 trips, the client 18 ms. The lane figure is what a
#: trip costs on top of the measured handshake round trip (0.10 ms there). Chosen to err low.
SAME_ZONE_DEVICE_7B_MS = 8.5
SAME_ZONE_DEVICE_ROW_GROWTH = 0.27  # each further row per pass: 8.5 / 11.6 / 13.1 / 15.4 ms at 1 / 2 / 3 / 4 rows
SAME_ZONE_LANE_MS_PER_TRIP = 0.13
SAME_ZONE_CLIENT_7B_MS_PER_ROW = 18.0
#: Plain masks at 7B, slots/s per factory thread (4 threads on 4 vCPUs, ``benchmarks/results/
#: laptop-masks-20261130``: 31.1 / 24.0 / 18.4 / 16.0 slots/s; without AVX2 the float64 path, 3.6).
PLAIN_7B_SLOTS_PER_THREAD: dict[str, float] = {"amx": 7.8, "avx512_vnni": 6.0, "avx_vnni": 4.6, "avx2": 4.0,
                                               "none": 0.9}
#: Plain masks from single-thread factory processes (``benchmarks/results/he-masks-20261203`` and
#: ``mask-workers-20261203``, an AMX machine with 4 cores, the store in memory): one process takes per slot
#: ``PLAIN_WORKER_MS_PER_WEIGHT_MB`` ms per MB of int8 weights (the products) plus ``PLAIN_WORKER_MS_PER_M_OUT`` ms
#: per million output elements (drawing, sealing and writing the masks): 4.7 / 36.8 / 160 ms at 0.5B / 7B / 32B
#: measured, 4.7 / 36.8 / 153 by this fit. Without AMX the weight part is slower by the ratio of
#: :data:`PLAIN_7B_SLOTS_PER_THREAD` (an estimate: only AMX was measured with several processes).
PLAIN_WORKER_MS_PER_WEIGHT_MB = 0.00314
PLAIN_WORKER_MS_PER_M_OUT = 11.8
#: One thread's time per slot without AMX, against AMX (whole 7B model, one thread, ``benchmarks/results/
#: laptop-masks-20261130``: 12.1 slots/s with AMX, 9.3 AVX-512 VNNI, 5.3 AVX-VNNI, 4.7 AVX2; without AVX2 the
#: float64 path at the old ratio of the per-thread rates).
PLAIN_WORKER_SLOWDOWN: dict[str, float] = {"amx": 1.0, "avx512_vnni": 1.3, "avx_vnni": 2.3, "avx2": 2.6,
                                           "none": 8.7}
#: Several processes at once make this share of the sum of their single rates (4 processes on 4 cores: 92.8 of
#: 4 x 26.9 slots/s at 7B shapes; 2 and 3 processes lost nothing). Not measured beyond 4 cores.
WORKER_EFFICIENCY = 0.86
#: What ``t`` threads inside one process give over one thread: ``1 / (s + (1 - s) / t)`` with this share ``s`` of
#: a slot's work that stays on one thread (measured at 7B shapes: 2.1x at 3 threads, 2.4x at 4; so 3.4x at 12 and
#: never 4.4x, where 12 processes give about 10x).
THREAD_SERIAL_SHARE = 0.23
#: Private memory of one plain factory process: the interpreter and kernels, plus the segment it is making
#: (``WORKER_SEGMENT_SHARE`` of its bytes: the chunk being computed and sealed). Measured peaks (VmHWM, 128-slot
#: segments): see ``benchmarks/results/mask-workers-20261203``.
WORKER_BASE_BYTES = 700 << 20
WORKER_SEGMENT_SHARE = 0.5
#: The factory's processes may take this share of the memory left beside the model's files and the client; the
#: rest is the mask stock's (kept in the page cache, :func:`stock_fit`).
WORKER_MEM_SHARE = 0.34
#: Share of the stock disk's measured write rate that new masks may take while the machine is idle (the rest:
#: the store's own bookkeeping, and the zero-fill of consumed segments, which writes each consumed slot once more).
DISK_WRITE_SHARE = 0.9
#: pks-v3 at 7B: client CPU per slot on one core (1024-slot segments) and bytes on the wire per slot (up + down).
PKS_7B_CLIENT_MS_PER_SLOT = 35.0
PKS_7B_WIRE_UP_MB = 6.6
PKS_7B_WIRE_DOWN_MB = 6.3
#: pks-v3 may use this share of the measured throughput (the rest stays for the answers' own traffic).
PKS_LINK_SHARE = 0.5
#: pks-v3 is chosen only when it gives at least this many times the plain supply.
PKS_MIN_GAIN = 1.5
#: Demand headroom for prompts (one mask slot per prompt token).
DEMAND_HEADROOM = 1.25
#: Stock sizing: typical requests per stream in the target, seconds of demand, the largest target, the disk share.
STOCK_REQUESTS = 4
STOCK_DEMAND_S = 120.0
STOCK_MAX_SLOTS = 16384
STOCK_DISK_SHARE = 0.5
#: The stock and memory (:func:`stock_fit`). Mask segments are written once and read once, so the kernel keeps
#: the whole stock in its page cache when it can and pushes other files out when it cannot. Live on AWS (61 GB
#: client, 33 GB of 32B model files, 2026-12-01): a 40 GB stock (2112 slots of 19.3 MB) pushed model files out, IO
#: pressure rose to 15-29 % and the 32B chat fell from 6.75 to 4.66 tokens/s; with 16 GB it did not. So the model
#: files that must stay cached, the client's working memory and the stock together stay under physical memory
#: less this margin. Which part of a stock is really hot is not measured: all of it is counted.
STOCK_MEM_MARGIN = 0.15
STOCK_HOT_SHARE = 1.0
CLIENT_WORK_BYTES = 4 << 30
#: The stock on disk (``mask_store_on_disk``, :func:`on_disk_target`; the managed endpoint runs with it). Sized so
#: that one request of the model's whole context finds its masks (one slot per prompt or answer token), at most
#: this many GB: 32768 slots are 202 GB at 7B, 303 GB at 14B and 630 GB at 32B, which the factory of the
#: recommended server fills in about 30 / 55 / 100 minutes; the cap keeps a 32B stock at about half its context
#: (16,600 slots, under an hour to fill). ``mask_store_gb`` asks for another size. Such a stock may take this
#: share of the disk that is free without it; memory does not limit it: the segments beyond what memory holds
#: beside the model are dropped from the page cache as they are written (``cold_above_slots`` of the mask store)
#: and read back from the volume when used. Not yet measured on a real server.
ON_DISK_MAX_GB = 320.0
ON_DISK_DISK_SHARE = 0.9
#: The most slots an on-disk stock is ever given (four whole contexts of a 32k model).
ON_DISK_MAX_SLOTS = 131072
#: Slots of one mask chunk of the client library (its gateway's ``mask_chunk_slots``).
CHUNK_SLOTS = 8
#: Slots of a plain segment in steady state (the client library's default, ``PLAIN_SEGMENT_SLOTS`` there).
PLAIN_SEGMENT_SLOTS = 128
#: Most threads of one plain worker, most workers.
PLAIN_THREADS_PER_WORKER = 16
MAX_WORKERS = 64
#: Tokens accepted per pass by speculation mode (estimates: docs/sdk/wan.md, docs/sdk/configuration.md).
TAU_ESTIMATE: dict[str, float] = {"off": 1.0, "lookup": 1.05, "draft_head": 1.64, "draft": 2.8, "tree": 2.8}
#: The run-time scaler: sampling window, the time a shortage must last, and the low-stock share of the target.
SCALE_WINDOW_S = 60.0
SCALE_SUSTAIN_S = 20.0
SCALE_LOW_STOCK = 0.25
#: Most restarts of one factory by the scaler in a client's life (each costs the child's start: the pack check, the
#: int8 head, the segment in progress), and how long a restart waits for the segment being made to be committed.
MAX_SCALE_STEPS = 3
SCALE_DEFER_S = 180.0


# ---- the model's shape -------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelShape:
    """What the sizing needs of a model: per row, the elements that go up (``sum_n``) and come down (``sum_m``) over
    the layers' masked linears, their int8 weights (``sum_mn``) and the LM head (``head_n`` x ``head_m``)."""

    name: str
    layers: int
    sum_n: int
    sum_m: int
    sum_mn: int
    head_n: int = 0
    head_m: int = 0

    @classmethod
    def from_arch(cls, name: str, layers: int, hidden: int, inter: int, heads: int, kv_heads: int, head_dim: int,
                  vocab: int) -> ModelShape:
        """A Qwen2 / Llama style decoder (qkv, o, gate_up, down per layer; SPEC 2)."""
        q, kv = heads * head_dim, kv_heads * head_dim
        lin = [(hidden, q + 2 * kv), (q, hidden), (hidden, 2 * inter), (inter, hidden)]
        return cls(name, layers, layers * sum(n for n, _ in lin), layers * sum(m for _, m in lin),
                   layers * sum(n * m for n, m in lin), hidden, vocab)

    @classmethod
    def from_linears(cls, name: str, linears: Iterable[tuple[str, int, int]], *, head: tuple[int, int] | None = None
                     ) -> ModelShape:
        """From ``(key "<layer>.<kind>", out_features, in_features)`` of every masked linear; a ``lm_head`` entry (or
        ``head = (in, out)``) is the LM head."""
        layers = sum_n = sum_m = sum_mn = 0
        hn, hm = head if head is not None else (0, 0)
        for key, m, n in linears:
            layer, _, kind = str(key).partition(".")
            if kind == "lm_head":
                hn, hm = int(n), int(m)
                continue
            layers = max(layers, int(layer) + 1)
            sum_n, sum_m, sum_mn = sum_n + int(n), sum_m + int(m), sum_mn + int(n) * int(m)
        return cls(name, layers, sum_n, sum_m, sum_mn, hn, hm)

    def out_elements(self, head: bool = True) -> int:
        """Output elements per row (one mask word each)."""
        return self.sum_m + (self.head_m if head else 0)

    def in_elements(self, head: bool = True) -> int:
        return self.sum_n + (self.head_n if head else 0)

    def weight_bytes(self, head: bool = True) -> int:
        """Int8 weights of the masked linears (one byte each)."""
        return self.sum_mn + (self.head_n * self.head_m if head else 0)

    def slot_bytes(self, head: bool = True, k: int = 32) -> int:
        """Disk bytes of one mask slot (``k`` bits per output element)."""
        return self.out_elements(head) * k // 8


#: Qwen2.5-7B-Instruct: the shape the measured constants refer to.
REF_7B = ModelShape.from_arch("qwen2.5-7b", 28, 3584, 18944, 28, 4, 128, 152064)


def shape_from_pack(path: Path | str, name: str | None = None) -> ModelShape:
    """The shape of a model pack, from its manifest (no weights are read)."""
    from pgw.modelpack import ModelPack

    with ModelPack.open(Path(path)) as pack:
        specs = [(str(s.id.key), int(s.out_features), int(s.in_features)) for s in pack.linear_specs()]
        arch = pack.arch
        head = (int(arch.hidden_size), int(arch.vocab_size))
        return ModelShape.from_linears(name or str(pack.name), specs, head=head)


def context_of_pack(path: Path | str) -> int | None:
    """The model's context length in tokens, from its pack's manifest; ``None`` when it cannot be read."""
    from pgw.modelpack import ModelPack

    try:
        with ModelPack.open(Path(path)) as pack:
            n = int(pack.arch.max_position_embeddings)
            return n if n > 0 else None
    except Exception:  # sizing only: an unknown context means the on-disk cap
        return None


# ---- the machine and the link ------------------------------------------------------------------------------
@dataclass(frozen=True)
class MachineInfo:
    cpus: int
    kernel: str  # the best int8 kernel: "amx", "avx512_vnni", "avx_vnni", "avx2" or "none"
    mem_bytes: int | None = None
    disk_free_bytes: int | None = None
    features: tuple[str, ...] = ()
    #: physical cores (``None``: not known; every CPU then counts as a core)
    cores: int | None = None
    #: sequential write rate of the disk under the mask stock in MB/s (:func:`measure_disk_mbps`; ``None``: not
    #: measured, or not a disk)
    disk_write_mbps: float | None = None

    def kernel_label(self) -> str:
        return {"amx": "AMX", "avx512_vnni": "AVX-512 VNNI", "avx_vnni": "AVX-VNNI", "avx2": "AVX2",
                "none": "no AVX2"}.get(self.kernel, self.kernel)


def kernel_of(flags: Iterable[str]) -> str:
    """The best int8 kernel the CPU flags allow."""
    f = set(flags)
    if {"amx_int8", "amx_tile"} <= f:
        return "amx"
    if "avx512_vnni" in f:
        return "avx512_vnni"
    if "avx_vnni" in f:
        return "avx_vnni"
    return "avx2" if "avx2" in f else "none"


def _cpu_flags(cpuinfo: Path = Path("/proc/cpuinfo")) -> tuple[str, ...]:
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("flags", "Features")):
                return tuple(sorted(line.partition(":")[2].split()))
    except OSError:
        pass
    return ()


def _memory_bytes(cgroup: Path = Path("/sys/fs/cgroup")) -> int | None:
    total = None
    try:
        total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        pass
    try:
        raw = (cgroup / "memory.max").read_text().strip()
        if raw.isdigit():
            total = min(total, int(raw)) if total else int(raw)
    except OSError:
        pass
    return total


def detect_machine(disk_path: Path | None = None) -> MachineInfo:
    """This machine: usable CPUs (affinity and container quota), int8 kernel, memory and the free disk at
    ``disk_path`` (its nearest existing parent)."""
    from pgw.core.cpus import available_cpus

    flags = _cpu_flags() if sys.platform.startswith("linux") else ()
    free = None
    if disk_path is not None:
        probe = Path(disk_path).expanduser()
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            free = int(shutil.disk_usage(probe).free)
        except OSError:
            free = None
    keep = ("amx_int8", "amx_tile", "avx512_vnni", "avx_vnni", "avx512f", "avx2", "asimd", "sve")
    cpus = available_cpus() or 1
    cores = None
    try:
        from pgw.core.latency import cpu_cores

        n = len(cpu_cores())
        logical = sum(len(c) for c in cpu_cores())
        # a container CPU quota below the CPU set scales the cores with it
        cores = max(1, min(n, round(n * cpus / logical))) if n and logical else None
    except Exception:  # sizing only: unknown topology means every CPU is a core
        cores = None
    return MachineInfo(cpus=cpus, kernel=kernel_of(flags), mem_bytes=_memory_bytes(),
                       disk_free_bytes=free, features=tuple(f for f in keep if f in flags), cores=cores)


def measure_disk_mbps(path: Path | str, *, size_mb: int = 512, max_s: float = 3.0, block_mb: int = 8
                      ) -> float | None:
    """Sequential write rate in MB/s of the disk under ``path`` (its nearest existing parent): up to ``size_mb``
    MB (at most ``max_s`` seconds) written past the page cache (``O_DIRECT``) into a temporary file that is then
    removed. ``None`` where that is not possible: a memory filesystem, no ``O_DIRECT``, no room (twice the file
    must be free), any error. The bytes written are zeros and say nothing about the machine's data."""
    import mmap
    import time

    direct = getattr(os, "O_DIRECT", 0)
    if not direct:
        return None
    probe = Path(path).expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    block = max(1, int(block_mb)) << 20
    try:
        if shutil.disk_usage(probe).free < 2 * (int(size_mb) << 20) + (1 << 30):
            return None
    except OSError:
        return None
    tmp = probe / f".pgw-disk-probe-{os.getpid()}"
    fd = -1
    buf = None
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | direct | getattr(os, "O_NOFOLLOW", 0), 0o600)
        buf = mmap.mmap(-1, block)  # page-aligned, as O_DIRECT needs
        done, t0 = 0, time.perf_counter()
        while done < (int(size_mb) << 20) and time.perf_counter() - t0 < max_s:
            done += os.write(fd, buf)
        os.fsync(fd)
        dt = time.perf_counter() - t0
        if done < 4 * block or dt <= 0:
            return None
        return round(done / 1e6 / dt, 1)
    except OSError:  # EINVAL on tmpfs and some overlay filesystems: not a disk whose rate limits anything
        return None
    finally:
        if buf is not None:
            buf.close()
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass


@dataclass(frozen=True)
class LinkInfo:
    """The measured link to the provider. ``down_mbit`` / ``up_mbit`` are ``None`` when the provider offers no
    throughput probe (the network model then assumes ``assumed_mbit`` both ways)."""

    rtt_ms: float
    down_mbit: float | None = None
    up_mbit: float | None = None
    assumed_mbit: float = 1000.0

    @property
    def measured(self) -> bool:
        return self.down_mbit is not None and self.up_mbit is not None

    @property
    def down(self) -> float:
        return float(self.down_mbit or self.assumed_mbit)

    @property
    def up(self) -> float:
        return float(self.up_mbit or self.assumed_mbit)


# ---- the network model -------------------------------------------------------------------------------------
def pass_ms(shape: ModelShape, rtt_ms: float, down_mbit: float, up_mbit: float, *, rows: int = 1, fused: bool = False,
            o_ms: float = 0.15, bpe: float | None = None, head: bool = True) -> dict[str, float]:
    """One verify pass over a link (see the module docstring): its parts in ms, and the MB each way."""
    trips = (2 if fused else 4) * shape.layers + (1 if head else 0)
    bpe = bpe if bpe is not None else (5.0 if fused else 4.0)
    device = shape.sum_mn / MB * DEVICE_MS_PER_MB * (1.0 if not fused else 1.15)
    if head:
        device += shape.head_n * shape.head_m / MB * DEVICE_MS_PER_MB
    up = rows * (shape.sum_n * bpe + (shape.head_n * 4 if head else 0))
    down = rows * (shape.sum_m * bpe + (shape.head_m * 4 if head else 0))
    net = trips * rtt_ms
    ser = (up * 8 / (up_mbit * 1e6) + down * 8 / (down_mbit * 1e6)) * 1e3
    total = net + trips * o_ms + device + ser
    return {"trips": trips, "network_ms": net, "o_ms": trips * o_ms, "device_ms": device, "serialise_ms": ser,
            "up_mb": up / 1e6, "down_mb": down / 1e6, "pass_ms": total}


def client_ms(shape: ModelShape, rows: int = 1) -> float:
    """The client's own work per pass (masking, checks, attention), scaled from the measured 7B figure."""
    return CLIENT_7B_MS_PER_ROW * rows * shape.out_elements() / REF_7B.out_elements()


def same_zone_tok_s(shape: ModelShape, rtt_ms: float, *, rows: int = 1, tau: float = 1.0, fused: bool = False,
                    head: bool = True) -> float:
    """Decode tokens/s of one stream under the same-zone server profile, from the split measured on AWS (the
    ``SAME_ZONE_*`` constants): device time scaled by the model's weight bytes, a trip at the measured round trip
    plus the lane's own time, the client's work scaled by the model's output elements. ``rtt_ms`` is the round
    trip as the client will see it (measured with the CPUs kept awake when the client can keep them awake)."""
    rows = max(1, int(rows))
    trips = (2 if fused else 4) * shape.layers + (1 if head else 0)
    device = (SAME_ZONE_DEVICE_7B_MS * shape.weight_bytes(head) / max(1, REF_7B.weight_bytes(head))
              * (1.0 + SAME_ZONE_DEVICE_ROW_GROWTH * (rows - 1)) * (1.15 if fused else 1.0))
    lane = trips * (max(0.0, rtt_ms) + SAME_ZONE_LANE_MS_PER_TRIP)
    client = SAME_ZONE_CLIENT_7B_MS_PER_ROW * rows * shape.out_elements() / REF_7B.out_elements()
    return 1e3 * max(tau, 1e-9) / (device + lane + client)


def tok_s(shape: ModelShape, link: LinkInfo, *, rows: int = 1, tau: float = 1.0, fused: bool = False,
          head: bool = True, same_zone: bool = False) -> float:
    """Modelled decode tokens/s of one stream on ``link`` (mask supply not considered). ``same_zone``: the
    same-zone server profile applies, so the figure comes from :func:`same_zone_tok_s`."""
    if same_zone:
        return same_zone_tok_s(shape, link.rtt_ms, rows=rows, tau=tau, fused=fused, head=head)
    p = pass_ms(shape, link.rtt_ms, link.down, link.up, rows=rows, fused=fused, head=head)
    return 1e3 * max(tau, 1e-9) / (p["pass_ms"] + client_ms(shape, rows))


# ---- mask supply -------------------------------------------------------------------------------------------
def factory_threads(cpus: int) -> int:
    """The factory's CPU budget: every CPU but one, but two from 8 CPUs (the client's own work comes first)."""
    return max(1, cpus - (2 if cpus >= 8 else 1))


def reserved_cores(cores: int) -> int:
    """Physical cores kept for decoding (the decode thread, its check helper, the polling thread, the draft
    model): 4 from 12 cores, 3 from 8, 2 from 4, else 1; never every core."""
    want = 4 if cores >= 12 else 3 if cores >= 8 else 2 if cores >= 4 else 1
    return max(0, min(want, cores - 1))


def worker_ms_per_slot(shape: ModelShape, kernel: str, head: bool = True) -> float:
    """Milliseconds one single-thread plain factory process takes per mask slot (the module constants)."""
    amx = (PLAIN_WORKER_MS_PER_WEIGHT_MB * shape.weight_bytes(head) / MB
           + PLAIN_WORKER_MS_PER_M_OUT * shape.out_elements(head) / 1e6)
    return max(1e-6, amx * PLAIN_WORKER_SLOWDOWN.get(kernel, PLAIN_WORKER_SLOWDOWN["none"]))


def _thread_gain(threads: int) -> float:
    return 1.0 / (THREAD_SERIAL_SHARE + (1.0 - THREAD_SERIAL_SHARE) / max(1, int(threads)))


def layout_slots_per_s(shape: ModelShape, kernel: str, workers: int, threads: int = 1, head: bool = True) -> float:
    """Plain mask slots/s of ``workers`` factory processes of ``threads`` threads each (CPU side only)."""
    w = max(1, int(workers))
    one = 1e3 / worker_ms_per_slot(shape, kernel, head) * _thread_gain(threads)
    return w * one * (WORKER_EFFICIENCY if w > 1 else 1.0)


def plain_slots_per_s(shape: ModelShape, kernel: str, threads: int, head: bool = True) -> float:
    """Plain (local) mask slots/s of ``threads`` cores: one single-thread factory process on each."""
    return layout_slots_per_s(shape, kernel, threads, 1, head)


def worker_bytes(shape: ModelShape, head: bool = True, segment_slots: int = PLAIN_SEGMENT_SLOTS, k: int = 32) -> int:
    """Private memory of one plain factory process (the module constants)."""
    return int(WORKER_BASE_BYTES + WORKER_SEGMENT_SHARE * segment_slots * shape.slot_bytes(head, k))


@dataclass(frozen=True)
class WorkerLayout:
    """How a plain mask factory uses a machine (:func:`plain_layout`)."""

    workers: int
    threads: int
    #: threads of the whole factory while a request decodes and the stock still needs the factory (the cores that
    #: are not the decode's); equal to ``workers x threads`` when nothing is taken away
    decode_threads: int
    #: expected slots/s while the machine is idle (the CPU side, at most what the disk takes)
    slots_per_s: float
    cpu_slots_per_s: float
    #: what the stock's disk takes (``None``: its write rate is not known)
    disk_slots_per_s: float | None
    #: the rate limit handed to the factory, slots/s (0: none)
    max_slots_per_s: float
    #: what set the number of processes: ``"cpu"``, ``"memory"`` or ``"disk"``
    limit: str
    reason: str
    #: the cores for masks while the machine is idle, and while a request decodes
    idle_cores: int = 1
    decode_cores: int = 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def explicit(self, shape: ModelShape, kernel: str, workers: int | None, threads: int | None,
                 head: bool = True) -> WorkerLayout:
        """This layout with the processes and / or threads the user set (``mask_workers``, ``mask_threads``). One
        of them alone: the other takes the rest of the idle cores (``mask_workers=1`` on 12 cores: 1 x 12;
        ``mask_threads=2``: 6 x 2). The rate limit for the disk and the cores kept for decoding stay."""
        if not workers and not threads:
            return self
        if workers and threads:
            w, t = int(workers), int(threads)
        elif workers:
            w = int(workers)
            t = max(1, min(PLAIN_THREADS_PER_WORKER, self.idle_cores // w))
        else:
            t = int(threads or 1)
            w = max(1, min(MAX_WORKERS, self.idle_cores // t))
        cpu = layout_slots_per_s(shape, kernel, w, t, head)
        rate = min(cpu, self.disk_slots_per_s) if self.disk_slots_per_s else cpu
        what = " and ".join(n for n, v in (("mask_workers", workers), ("mask_threads", threads)) if v)
        return replace(self, workers=w, threads=t, decode_threads=max(1, min(w * t, self.decode_cores)),
                       slots_per_s=round(rate, 2), cpu_slots_per_s=round(cpu, 2), limit="explicit",
                       reason=f"{what} set explicitly")


def plain_layout(shape: ModelShape, machine: MachineInfo, *, head: bool = True, budget: int | None = None,
                 decode_budget: int | None = None, model_bytes: int | None = None,
                 segment_slots: int = PLAIN_SEGMENT_SLOTS, k: int = 32, disk_mbps: float | None = None,
                 per_core: bool = False) -> WorkerLayout:
    """Processes and threads of a plain mask factory on ``machine`` (rule 3 of the module docstring).

    Args:
        per_core: One single-thread process per mask core (fewer when memory or the disk carry fewer) instead of
            one process with a thread per core (one per 16 threads). Not the default: see ``SDKOptions.
            mask_per_core``.
        budget: Cores for masks while the machine is idle (default: every physical core but one, but two from 8
            cores; the same-zone profile passes the cores its thread split leaves).
        decode_budget: Cores for masks while a request decodes (default: the cores :func:`reserved_cores` does not
            keep, never more than ``budget``).
        model_bytes: The model's files that stay in the page cache (default: its int8 weights).
        disk_mbps: The stock disk's write rate (default: ``machine.disk_write_mbps``; ``0``: no limit).
    """
    cores = max(1, int(machine.cores or machine.cpus))
    idle = max(1, int(budget)) if budget else max(1, cores - (2 if cores >= 8 else 1))
    dec = max(1, int(decode_budget)) if decode_budget else max(1, cores - reserved_cores(cores))
    dec = min(dec, idle)
    why = [f"{idle} of {cores} core(s) for masks"]
    if not per_core:
        workers = max(1, -(-idle // PLAIN_THREADS_PER_WORKER))
        threads = max(1, idle // workers)
        cpu = layout_slots_per_s(shape, machine.kernel, workers, threads, head)
        mbps = machine.disk_write_mbps if disk_mbps is None else float(disk_mbps)
        disk = DISK_WRITE_SHARE * mbps * 1e6 / max(1, shape.slot_bytes(head, k)) if mbps and mbps > 0 else None
        if disk is not None and cpu > disk:
            why.append(f"the disk takes {_n(disk)} slots/s ({mbps:.0f} MB/s measured, {DISK_WRITE_SHARE:.0%} of "
                       "it for new masks)")
        total = workers * threads
        # (no budget of its own while a request decodes: the request-aware production alone holds it back)
        return WorkerLayout(workers=workers, threads=threads, decode_threads=total,
                            slots_per_s=round(min(cpu, disk) if disk else cpu, 2), cpu_slots_per_s=round(cpu, 2),
                            disk_slots_per_s=None if disk is None else round(disk, 2),
                            max_slots_per_s=round(disk, 2) if disk else 0.0,
                            limit="disk" if disk is not None and cpu > disk else "cpu", reason="; ".join(why),
                            idle_cores=idle, decode_cores=dec)
    workers, limit = min(MAX_WORKERS, idle), "cpu"
    # memory: every process keeps the segment it is making
    per = worker_bytes(shape, head, segment_slots, k)
    if machine.mem_bytes:
        files = int(model_bytes) if model_bytes is not None else shape.weight_bytes(head)
        room = machine.mem_bytes * (1.0 - STOCK_MEM_MARGIN) - files - CLIENT_WORK_BYTES
        fit = max(1, int(room * WORKER_MEM_SHARE // per))
        if fit < workers:
            workers, limit = fit, "memory"
            why.append(f"memory holds {fit} mask process(es) of {per / 2**30:.1f} GiB beside the model and the "
                       f"mask stock ({machine.mem_bytes / 2**30:.0f} GiB RAM)")
    threads = 1 if limit != "memory" else max(1, min(PLAIN_THREADS_PER_WORKER, idle // workers))
    cpu = layout_slots_per_s(shape, machine.kernel, workers, threads, head)
    # the disk: never more processes than it takes slots, and a rate limit at what it takes
    mbps = machine.disk_write_mbps if disk_mbps is None else float(disk_mbps)
    disk = None
    if mbps and mbps > 0:
        disk = DISK_WRITE_SHARE * mbps * 1e6 / max(1, shape.slot_bytes(head, k))
        if cpu > disk:
            need = workers
            while need > 1 and layout_slots_per_s(shape, machine.kernel, need - 1, threads, head) >= disk:
                need -= 1
            if need < workers:
                workers, limit = need, "disk"
            cpu = layout_slots_per_s(shape, machine.kernel, workers, threads, head)
            why.append(f"the disk takes {_n(disk)} slots/s ({mbps:.0f} MB/s measured, {DISK_WRITE_SHARE:.0%} of "
                       "it for new masks)")
    total = workers * threads
    return WorkerLayout(workers=workers, threads=threads, decode_threads=max(1, min(total, dec * threads)),
                        slots_per_s=round(min(cpu, disk) if disk else cpu, 2), cpu_slots_per_s=round(cpu, 2),
                        disk_slots_per_s=None if disk is None else round(disk, 2),
                        max_slots_per_s=round(disk, 2) if disk else 0.0, limit=limit, reason="; ".join(why),
                        idle_cores=idle, decode_cores=dec)


def layout_line(workers: int, threads: int, *, slots_per_s: float | None = None, decode_threads: int | None = None,
                max_slots_per_s: float | None = None, reason: str = "", explicit: bool = False) -> str:
    """One line for ``pgw setup`` and the status view: the processes and threads of the mask factory, why, the
    expected fill rate and what it keeps to while a request decodes."""
    out = f"{workers} worker(s) x {threads} thread(s)"
    if explicit:
        out += " (set explicitly)"
    elif reason:
        out += f" ({reason})"
    if slots_per_s:
        out += f"; expected fill while idle about {_n(float(slots_per_s))} slots/s"
    if max_slots_per_s:
        out += f", never more than {_n(float(max_slots_per_s))} slots/s (the disk's rate)"
    total = int(workers) * int(threads)
    if decode_threads and int(decode_threads) < total:
        out += f"; while a request decodes at most {int(decode_threads)} thread(s) make masks"
    return out


def pks_slots_per_s(shape: ModelShape, workers: int, link: LinkInfo | None, head: bool = True) -> float:
    """Provider-assisted (pks-v3) mask slots/s: the CPU bound of ``workers`` cores, and the link bound when the
    link's throughput was measured (else 0: an unmeasured link never justifies pks-v3)."""
    scale = shape.out_elements(head) / REF_7B.out_elements()
    cpu = workers * 1e3 / (PKS_7B_CLIENT_MS_PER_SLOT * scale)
    if link is None or not link.measured:
        return 0.0
    up = PKS_LINK_SHARE * link.up / (PKS_7B_WIRE_UP_MB * scale * 8)
    down = PKS_LINK_SHARE * link.down / (PKS_7B_WIRE_DOWN_MB * scale * 8)
    return min(cpu, up, down)


@dataclass(frozen=True)
class MaskPlan:
    """The outcome of :func:`plan_masks` (public values only)."""

    scheme: str
    workers: int
    threads: int
    target_slots: int
    stock_slots: int
    supply_slots_per_s: float
    demand_slots_per_s: float
    link_tok_s: float
    sustained_tok_s: float
    keeps_up: bool
    reason: str
    warnings: tuple[str, ...] = ()
    alternatives: dict[str, float] = field(default_factory=dict)
    #: The stock target on disk (bytes) and what set it ("limited by memory: 61 GB RAM, 33 GB model", ...).
    target_bytes: int = 0
    target_reason: str = ""
    #: Plain masks (:func:`plain_layout`): the factory's thread budget while a request decodes, its rate limit for
    #: the stock's disk (slots/s; 0: none), the expected fill rate while idle, why this many processes, and the
    #: measured write rate of the stock's disk (MB/s; ``None``: not measured).
    decode_threads: int = 0
    max_slots_per_s: float = 0.0
    fill_slots_per_s: float = 0.0
    layout_reason: str = ""
    disk_write_mbps: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def options(self) -> dict[str, Any]:
        """The client options this plan sets (``SDKOptions`` names)."""
        return {"mask_scheme": self.scheme, "mask_workers": self.workers, "mask_threads": self.threads,
                "mask_target_slots": self.target_slots}


def _n(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"


@dataclass(frozen=True)
class StockFit:
    """The largest mask stock a machine carries (:func:`stock_fit`). ``slots``: ``None`` when neither the memory
    nor the disk is known; ``limit``: ``"memory"`` or ``"disk"``, whichever is tighter; ``reason``: the plain
    words for it."""

    slots: int | None
    limit: str = ""
    reason: str = ""

    def cap(self, target: int, floor: int = 64) -> tuple[int, str]:
        """``(target, reason)``: ``target`` unless the machine carries less (never under ``floor``); the reason is
        empty when the machine does not limit it."""
        if self.slots is None or self.slots >= target:
            return int(target), ""
        return int(max(min(floor, target), self.slots)), self.reason


def stock_fit(slot_bytes: int, *, mem_bytes: int | None = None, model_bytes: int = 0,
              disk_free_bytes: int | None = None, stock_bytes_on_disk: int = 0,
              disk_share: float = STOCK_DISK_SHARE, other_bytes: int = 0) -> StockFit:
    """The largest mask stock (slots of ``slot_bytes``) that fits this machine.

    Memory: ``model_bytes`` (the model files that must stay in the page cache), the client's working memory
    (:data:`CLIENT_WORK_BYTES`), ``other_bytes`` (the mask factory's own processes) and the stock stay under
    ``mem_bytes`` less :data:`STOCK_MEM_MARGIN`. Disk: the
    stock takes at most ``disk_share`` (:data:`STOCK_DISK_SHARE`) of the disk that is free without it
    (``stock_bytes_on_disk``: the stock already there, so a full stock does not halve its own target at the next
    start)."""
    slot = max(1, int(slot_bytes))
    best: tuple[int, str, str] | None = None
    if mem_bytes:
        room = mem_bytes * (1.0 - STOCK_MEM_MARGIN) - model_bytes - CLIENT_WORK_BYTES - max(0, int(other_bytes))
        best = (max(0, int(room / (slot * STOCK_HOT_SHARE))), "memory",
                f"limited by memory: {mem_bytes / 2**30:.0f} GB RAM, {model_bytes / 2**30:.0f} GB model")
    if disk_free_bytes is not None:
        free = disk_free_bytes + max(0, int(stock_bytes_on_disk))
        fit = int(free * disk_share // slot)
        if best is None or fit < best[0]:
            best = (fit, "disk", f"limited by the disk: {free / 2**30:.0f} GB free, "
                    f"{disk_share:.0%} of it for masks")
    return StockFit(None) if best is None else StockFit(*best)


def on_disk_target(slot_bytes: int, context: int | None, *, budget_gb: float | None = None,
                   disk: StockFit | None = None, at_least: int = 0, floor: int = 528) -> tuple[int, str]:
    """``(target slots, why)`` of a mask stock kept on disk (``mask_store_on_disk``).

    Without ``budget_gb`` (no ``mask_store_gb`` asked for): one request of the model's whole ``context`` (one slot
    per prompt or answer token), at most :data:`ON_DISK_MAX_GB`, and never less than ``at_least`` (what ``pgw
    setup`` sized for the demand). With it: that budget. Either way at most :data:`ON_DISK_MAX_SLOTS` and what
    ``disk`` holds (:func:`stock_fit` of the disk alone, never under ``floor``: one typical request)."""
    slot = max(1, int(slot_bytes))
    if budget_gb is not None:
        target = int(budget_gb * 1e9 // slot)
        why = f"the mask_store_gb budget of {budget_gb:g} GB, kept on disk"
    else:
        ctx = int(context) if context else 0
        cap = int(ON_DISK_MAX_GB * 1e9 // slot)
        if ctx and ctx <= cap:
            target, why = ctx, f"one request of the model's whole context ({ctx} tokens), kept on disk"
        elif ctx:
            target = cap
            why = (f"{ON_DISK_MAX_GB:g} GB kept on disk: {cap} of the {ctx} tokens of the model's context "
                   "(mask_store_gb asks for more)")
        else:
            target, why = cap, f"{ON_DISK_MAX_GB:g} GB kept on disk (the model's context is not known)"
        if at_least > target:
            target, why = int(at_least), "sized by pgw setup"
    target = max(64, min(int(target), ON_DISK_MAX_SLOTS))
    if disk is not None:
        target, limited = disk.cap(target, floor=floor)
        why = limited or why
    return int(target), why


def prompt_room(capacity_slots: int, admission: str, max_tokens: int = 0, chunk: int = CHUNK_SLOTS) -> int:
    """The longest prompt (tokens that take a mask: those not reused from an earlier turn) a stock of
    ``capacity_slots`` can ever admit. ``overcommit``: the prompt and two chunks must be in stock at once.
    ``entitled``: the prompt, ``max_tokens`` (rounded up to whole chunks) and two chunks."""
    c = max(1, int(chunk))
    if admission == "overcommit":
        return max(0, int(capacity_slots) - 2 * c)
    return max(0, int(capacity_slots) - (-(-max(0, int(max_tokens)) // c) * c) - 3 * c)


def budget_set(options: Any, env: Any = None) -> bool:
    """Whether the user asked for a mask stock budget (``PGW_MASK_STORE_GB``, or a ``mask_store_gb`` other than
    the default): a budget that was asked for wins over a larger size chosen by ``pgw setup``."""
    e = os.environ if env is None else env
    try:
        return bool(str(e.get("PGW_MASK_STORE_GB", "")).strip()) or (
            float(options.mask_store_gb) != float(type(options).mask_store_gb))
    except (AttributeError, TypeError, ValueError):
        return False


def plan_masks(shape: ModelShape, machine: MachineInfo, link: LinkInfo, *, rows: int = 1, tau: float = 1.0,
               streams: int = 1, allow_assist: bool = False, scheme: str = "auto", fused: bool = False,
               head: bool = True, threads_budget: int | None = None, cpus_for: Any = None,
               same_zone: bool = False, model_bytes: int | None = None,
               segment_slots: int = PLAIN_SEGMENT_SLOTS, workers: int | None = None, threads: int | None = None
               , per_core: bool = False) -> MaskPlan:
    """The mask method and sizes for ``shape`` on ``machine`` over ``link`` (the rule of the module docstring).

    Args:
        rows: Mask rows per pass (1; ``spec_rows`` with speculation). tau: tokens accepted per pass.
        streams: Answers generated at once that the supply should carry.
        allow_assist: Whether provider-assisted ``pks-v3`` masks may be chosen.
        scheme: ``"auto"``, or a scheme the user fixed (sized, not replaced).
        fused: The fused schedule (model variants): its masks are ``pks-v3`` unless the user fixed a scheme.
        threads_budget: The factory's budget of cores instead of rule 2 (the same-zone profile's thread split,
            :mod:`pgw.sdk.profile`: the cores left after the decode cores). cpus_for: with it, the machine size
            (CPUs) that gives a number of factory cores, for the warning's fix.
        same_zone: The same-zone server profile applies: the speed comes from :func:`same_zone_tok_s`.
        model_bytes: The model's files on disk that must stay in the page cache (default: the int8 weights). The
            stock target is kept under what memory leaves beside them (:func:`stock_fit`), never under one
            typical request.
        workers, threads: Plain masks: ``mask_workers`` / ``mask_threads`` when the user set them
            (:meth:`WorkerLayout.explicit`); the supply is then what that layout makes.
    """
    rows, streams = max(1, int(rows)), max(1, int(streams))
    link_tok = tok_s(shape, link, rows=rows, tau=tau, fused=fused, head=head, same_zone=same_zone)
    passes = link_tok / max(tau, 1e-9)
    demand = streams * rows * passes * DEMAND_HEADROOM
    budget = max(1, int(threads_budget)) if threads_budget else factory_threads(machine.cpus)
    # plain: processes and threads from the cores, the memory and the stock's disk (rule 3)
    layout = plain_layout(shape, machine, head=head, budget=int(threads_budget) if threads_budget else None,
                          model_bytes=model_bytes, segment_slots=segment_slots, k=56 if fused else 32,
                          per_core=per_core)
    layout = layout.explicit(shape, machine.kernel, workers, threads, head)
    plain = layout.slots_per_s
    pks = pks_slots_per_s(shape, budget, link, head)
    warnings: list[str] = []
    if fused and scheme == "auto":
        # the fused schedule's masks cost 1.0-1.2 s of one core per slot at 7B (docs/sdk/mask-box.md)
        scale = shape.out_elements(head) / REF_7B.out_elements()
        chosen, supply = "pks-v3", budget / (1.1 * scale)
        reason = "the fused schedule (a model variant) makes its masks with the provider's help (pks-v3)"
    elif scheme not in ("auto", "plain"):
        chosen, supply = scheme, pks if scheme == "pks-v3" else 0.0
        reason = f"mask_scheme={scheme} was set explicitly"
        if scheme == "pks-v3" and not link.measured:
            supply = budget * 1e3 / (PKS_7B_CLIENT_MS_PER_SLOT * shape.out_elements(head) / REF_7B.out_elements())
    elif scheme == "plain" or plain >= demand:
        chosen, supply = "plain", plain
        reason = ("mask_scheme=plain was set explicitly" if scheme == "plain" else
                  f"local masks cover the demand ({_n(plain)} of {_n(demand)} slots/s needed)")
    elif allow_assist and link.measured and pks >= PKS_MIN_GAIN * plain:
        chosen, supply = "pks-v3", pks
        reason = (f"local masks give {_n(plain)} of {_n(demand)} slots/s needed; provider-assisted masks give "
                  f"{_n(pks)} on this link")
    else:
        chosen, supply = "plain", plain
        if not allow_assist and link.measured and pks >= PKS_MIN_GAIN * plain:
            reason = (f"local masks give {_n(plain)} of {_n(demand)} slots/s needed; provider-assisted masks would "
                      f"give {_n(pks)} but are not allowed")
        elif not link.measured:
            reason = (f"local masks give {_n(plain)} of {_n(demand)} slots/s needed; the link's throughput is not "
                      "measured, so provider-assisted masks are not considered")
        else:
            reason = (f"local masks give {_n(plain)} of {_n(demand)} slots/s needed; provider-assisted masks would "
                      f"give {_n(pks)} on this link, which is not enough of a gain")
    if chosen == "plain":
        workers, threads = layout.workers, layout.threads
    else:
        workers, threads = int(workers or min(MAX_WORKERS, budget)), int(threads or 1)
    keeps_up = supply >= demand
    # one stream cannot run faster than the link; the masks bound the total over all streams
    sustained = min(link_tok, supply / (rows * DEMAND_HEADROOM * streams) * tau) if supply > 0 else 0.0
    typical = 256 + 256 * rows + 16
    by_requests, by_demand = STOCK_REQUESTS * streams * typical, math.ceil(demand * STOCK_DEMAND_S)
    target = min(max(by_requests, by_demand), STOCK_MAX_SLOTS)
    sized_by = (f"the largest stock, {STOCK_MAX_SLOTS} slots" if target == STOCK_MAX_SLOTS else
                f"{STOCK_DEMAND_S:.0f} s of demand" if by_demand > by_requests else
                f"{STOCK_REQUESTS} typical requests per answer at once")
    slot = max(1, shape.slot_bytes(head, 56 if fused else 32))
    if machine.disk_free_bytes is not None:
        fit = int(machine.disk_free_bytes * STOCK_DISK_SHARE // slot)
        if fit < target:
            warnings.append(f"the free disk holds a mask stock of {fit} slots, not the {target} wanted "
                            f"({slot / 1e6:.1f} MB per slot): free disk space for longer bursts")
            target = fit
        if fit < typical:
            warnings.append("the free disk cannot hold the masks of one typical request (256 prompt + 256 answer "
                            "tokens): requests of that size will fail until disk space is freed")
    target = max(64, target)
    target_reason = "limited by the disk" if any("free disk holds" in w for w in warnings) else sized_by
    if target_reason == "limited by the disk" and machine.disk_free_bytes is not None:
        target_reason = (f"limited by the disk: {machine.disk_free_bytes / 2**30:.0f} GB free, "
                         f"{STOCK_DISK_SHARE:.0%} of it for masks")
    # memory: a stock larger than what is left beside the model files pushes them out of the page cache
    files = int(model_bytes) if model_bytes is not None else shape.weight_bytes(head)
    # and, plain, the factory's own processes beyond the first (each keeps the segment it is making; one process
    # was always there and is part of the client's working memory)
    extra = (workers - 1) * worker_bytes(shape, head, segment_slots, 56 if fused else 32) if chosen == "plain" else 0
    mem_fit = stock_fit(slot, mem_bytes=machine.mem_bytes, model_bytes=files, other_bytes=extra)
    capped, why = mem_fit.cap(target, floor=typical)
    if why:
        if (mem_fit.slots or 0) < typical and machine.mem_bytes:
            warnings.append(f"{machine.mem_bytes / 2**30:.0f} GiB of memory does not hold the model's files "
                            f"({files / 2**30:.0f} GiB), the client and the masks of one typical request together: "
                            "the stock is kept at one request")
        target, target_reason = capped, why
    if machine.mem_bytes is not None and chosen == "plain":
        need = shape.weight_bytes(head) * 1.3 + (4 << 30)
        if machine.mem_bytes < need:
            warnings.append(f"{machine.mem_bytes / 2**30:.0f} GiB of memory is less than the {need / 2**30:.0f} GiB "
                            "this model's local masks and the client want together; expect swapping")
    if not keeps_up:
        if threads_budget:  # never "every CPU" here: the decode cores stay free
            need_threads = math.ceil(workers * threads * demand / max(supply, 1e-9))
            need = int(cpus_for(need_threads)) if cpus_for is not None else need_threads + 8
            warnings.append(supply_warning(chosen, supply, demand, need, workers * threads, machine_cpus=need))
        else:
            warnings.append(supply_warning(chosen, supply, demand, machine.cpus, workers * threads))
    return MaskPlan(scheme=chosen, workers=workers, threads=threads, target_slots=int(target),
                    stock_slots=int(min(typical, target)), supply_slots_per_s=round(supply, 2),
                    demand_slots_per_s=round(demand, 2), link_tok_s=round(link_tok, 2),
                    sustained_tok_s=round(sustained, 2), keeps_up=keeps_up, reason=reason,
                    warnings=tuple(warnings),
                    alternatives={"plain": round(plain, 2), "pks-v3": round(pks, 2)},
                    target_bytes=int(target) * slot, target_reason=target_reason,
                    decode_threads=layout.decode_threads if chosen == "plain" else workers * threads,
                    max_slots_per_s=layout.max_slots_per_s if chosen == "plain" else 0.0,
                    fill_slots_per_s=round(supply, 2), layout_reason=layout.reason if chosen == "plain" else "",
                    disk_write_mbps=machine.disk_write_mbps)


def supply_warning(scheme: str, supply: float, demand: float, cpus: int, threads_total: int,
                   assist: str = "off", machine_cpus: int | None = None) -> str:
    """One plain line for a supply that does not cover the demand, with the exact fix. ``machine_cpus``: the
    machine size to name (the same-zone profile's split; "every CPU" is then not offered)."""
    need = math.ceil(threads_total * demand / max(supply, 1e-9)) + (2 if cpus >= 8 else 1) if supply > 0 else 0
    fixes = []
    if machine_cpus is not None:
        need, cpus = int(machine_cpus), 0
    elif threads_total < cpus:
        fixes.append(f"give the mask factory every CPU: PGW_MASK_WORKERS={cpus}")
    if need > cpus:
        fixes.append(f"run on a machine with about {need} CPUs")
    fixes.append("or run extra mask workers beside the application: pgw maskbox serve --api-key-file KEYFILE "
                 "(docs/sdk/mask-box.md)")
    if scheme == "plain" and assist != "auto":
        fixes.append("or allow provider-assisted masks on a fast link: PGW_MASK_ASSIST=auto")
    return (f"mask demand ({_n(demand)} slots/s) exceeds supply ({_n(supply)} slots/s): answers slow down to the "
            f"masks' rate. Fix: " + "; ".join(fixes))


# ---- the run-time scaler -----------------------------------------------------------------------------------
class SupplyTracker:
    """Production and consumption of a mask stock over a sliding window, from periodic samples of the stock, the
    factory's total of slots made and the number of requests waiting for masks."""

    def __init__(self, window_s: float = SCALE_WINDOW_S, sustain_s: float = SCALE_SUSTAIN_S):
        self.window_s, self.sustain_s = float(window_s), float(sustain_s)
        self._s: deque[tuple[float, int, int, int]] = deque()
        self._short_since: float | None = None

    def reset(self) -> None:
        self._s.clear()
        self._short_since = None

    def observe(self, t: float, available: int, produced: int, waiting: int = 0, target: int = 0) -> None:
        """A sample at time ``t`` (seconds, monotonic)."""
        if self._s and produced < self._s[-1][2]:
            self._s.clear()  # the factory's counters started again
        self._s.append((float(t), int(available), int(produced), int(waiting)))
        while len(self._s) > 2 and t - self._s[0][0] > self.window_s:
            self._s.popleft()
        prod, dem = self.rates()
        low = target > 0 and available < SCALE_LOW_STOCK * target
        short_now = waiting > 0 or (low and dem > 1.05 * prod and dem > 0)
        if not short_now:
            self._short_since = None
        elif self._short_since is None:
            self._short_since = float(t)

    def rates(self) -> tuple[float, float]:
        """``(production, demand)`` in slots/s over the window (0, 0 before two samples)."""
        if len(self._s) < 2:
            return 0.0, 0.0
        (t0, a0, p0, _), (t1, a1, p1, _) = self._s[0], self._s[-1]
        dt = t1 - t0
        if dt <= 0:
            return 0.0, 0.0
        made = (p1 - p0) / dt
        return made, max(0.0, made - (a1 - a0) / dt)

    @property
    def short(self) -> bool:
        """Demand has outrun supply for ``sustain_s``."""
        return (self._short_since is not None and bool(self._s)
                and self._s[-1][0] - self._short_since >= self.sustain_s)


def scale_step(scheme: str, workers: int, threads: int, cpus: int, *, assist_ok: bool = False
               ) -> tuple[str, int, int, str] | None:
    """The next step of a factory that cannot keep up: ``(scheme, workers, threads, what changed)`` or ``None``
    when the machine has nothing more to give. Plain: every CPU, as more threads in the processes it has (their
    number was set by the cores, the memory or the disk: :func:`plain_layout`), and more processes only where 16
    threads in each do not cover the CPUs; then, with ``assist_ok``, ``pks-v3`` on every CPU. Encrypted schemes:
    twice the workers, up to one per CPU. A step always gives the factory more than it has: never the plan it
    already runs (a restart for nothing), never fewer threads."""
    total = workers * threads
    if scheme == "plain":
        w = max(1, int(workers), -(-cpus // PLAIN_THREADS_PER_WORKER))
        t = max(1, min(PLAIN_THREADS_PER_WORKER, cpus // w))
        if total < cpus and w * t > total:
            return "plain", w, t, f"{workers} x {threads} -> {w} x {t} worker(s) x thread(s) (every CPU)"
        if assist_ok:
            w = min(MAX_WORKERS, max(1, cpus))
            return "pks-v3", w, 1, f"plain -> provider-assisted pks-v3 masks, {w} worker(s)"
        return None
    if workers < min(MAX_WORKERS, cpus):
        w = min(MAX_WORKERS, cpus, max(workers + 1, workers * 2))
        return scheme, w, max(1, threads), f"{workers} -> {w} worker(s)"
    return None


def assist_ok(shape: ModelShape, machine: MachineInfo, link: LinkInfo | None, head: bool = True) -> bool:
    """Whether the measured link makes provider-assisted masks worth it on this machine (rule 5)."""
    if link is None or not link.measured:
        return False
    return pks_slots_per_s(shape, machine.cpus, link, head) >= PKS_MIN_GAIN * plain_slots_per_s(
        shape, machine.kernel, int(machine.cores or machine.cpus), head)
