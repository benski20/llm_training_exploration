# Laptop mask rate investigation (2026-11-30)

**Live (`runpod/20261130-laptop`):**

- The laptop's pks-v3 factory made 0.59 slots/s (128 slots in 281 s; 1 worker, 1 thread, 64-slot segments).
- The provider's maskgen was busy 2 % of the time.

**Wire bytes per pks-v3 slot at 7B** (`benchmarks/pks_wire_bytes.py`, stand-in provider):

| segment | up | down | per slot |
|---|---|---|---|
| 256 or 1024 slots | 6.6 MB | 6.3 MB | 12.9 MB |
| 64 slots (pays a whole 256-slot group) | | | 51.4 MB |

So the live laptop moved about 23 MB/s, and was network bound.

**Client CPU per slot, pks-v3, 7B, one core** (`pks_factory_e2e.py`):

| segment | ms per slot |
|---|---|
| 64 slots | 131 |
| 256 slots | 40 |
| 1024 slots | 32 |

**Plain masks (local W8 r from the public weights; no provider, no network)**, 7B full model on 4 vCPU
(`mask_service_bench.py --device cpu`, `plain_*.json`):

| CPU | slots/s |
|---|---|
| AMX | 30 |
| AVX2-VNNI or AVX2 (`ONEDNN_MAX_CPU_ISA`) | 3.6 |

On AVX2 and AVX2-VNNI the int8 GEMM falls back to exact float64 (`backend cpu_f64`).
