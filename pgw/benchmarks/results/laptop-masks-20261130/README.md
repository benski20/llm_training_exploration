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

## Native plain-mask kernel (`cpu_native`), before / after

Where the 5.0 s went (AVX2, 4 threads, 256 slots, 2 layers, `cpu_f64`): 2.0 s float64 GEMM, 2.5 s for the
transposing copy of each float64 weight, 0.5 s converting the weight to float64. The factory rebuilds that copy
per linear per segment. Fixes:

* `PreparedWeight` keeps the transposed *view* of a row-major float weight. BLAS takes it as is, just as fast.
* New factory backend `cpu_native`: `pgw_pks.ringmm_wrap32` (`rust/pgw-pks/src/ringmm.rs`). It computes
  `W8 r mod 2^32` in wrapping int32 lanes from two int16 limbs of `r`, with `vpmaddwd` (AVX2) or `vpdpwssd`
  (AVX-VNNI, AVX-512 VNNI). It is exact for every `K <= 32` and needs no weight copy.
* `auto` selects it after a start-up exactness probe. Where `torch._int_mm` is exact and fast, a timing gate keeps
  whichever path is faster: `cpu_int8` on AMX, `cpu_native` on oneDNN AVX-VNNI and AVX-512 VNNI.

Full 7B model, slots/s, `mask_service_bench.py --preset qwen2.5-7b --layers 2 --device cpu --slots 256 --no-store`.
Setup for the `plain_{before,after}_<ONEDNN_MAX_CPU_ISA>_t<threads>_mkl-<...>.json` runs:

* `OMP_NUM_THREADS` is set to the thread count.
* `PGW_RINGMM_ISA` caps the native kernel at the same ISA as oneDNN.
* `MKL_ENABLE_INSTRUCTIONS=AVX2` makes the float64 path run as on a laptop. Two `mkl-default` runs keep this
  host's AVX-512 BLAS for comparison with `plain_AVX2.json`.
* Each number is the best of 2 runs. Another workload was sharing the 4 vCPUs, so the numbers are noisy.

| CPU (oneDNN cap) | threads | before | after | after backend |
|---|---|---|---|---|
| AVX2 | 4 | 3.4 (3.8 with AVX-512 BLAS) | **16.0** | cpu_native (avx2) |
| AVX2 | 1 | 1.6 (2.0 with AVX-512 BLAS) | **4.7** | cpu_native (avx2) |
| AVX2-VNNI | 4 | 15.2 (`cpu_int8`: oneDNN's VNNI int8 passed the probe here) | **18.4** | cpu_native (avxvnni) |
| AVX2-VNNI | 1 | 4.8 | **5.3** | cpu_native (avxvnni) |
| AVX-512 VNNI | 4 | 23.1 (`cpu_int8`) | **24.0** | cpu_native (avx512vnni) |
| AVX-512 VNNI | 1 | 8.2 | **9.3** | cpu_native (avx512vnni) |
| AMX (default) | 4 | 31.3 | 31.1 | cpu_int8 (unchanged) |
| AMX (default) | 1 | 12.0 | 12.1 | cpu_int8 (unchanged) |

The p31 check field gives the same rates within noise (see the JSONs). Kernel alone, 7B shapes, 256 rows, 4 threads:

| ISA | throughput |
|---|---|
| AVX2 | 90-125 GMAC/s |
| AVX-VNNI | ~150 GMAC/s |
| AVX-512 VNNI | ~210 GMAC/s |
| float64 with AVX-512 BLAS (single limb) | 36-100 GMAC/s |

Remaining AVX-VNNI overhead, at one thread: when oneDNN's int8 is exact and "fast", the 14 private self-check vectors
use it (`check` ~0.7 s per segment).
