# Local (plain) masks by default on laptops (2026-11-30)

Follow-up of `../laptop-masks-20261130/` (pks-v3 on a 4-vCPU laptop: about 13 MB of wire per mask slot at 7B,
0.59 slots/s live, a 19-minute hint build before the first mask). The client library now picks `plain` masks on
the standard schedule by default (`mask_scheme="auto"`), sized for a laptop: 1 worker, every CPU but one, `nice 19`,
128-slot segments (first 32), low water one segment under the target, a waiting request's shortfall as the next
segment, and a ready stock from `pgw sdk prepare`.

All runs: `benchmarks/plain_laptop_bench.py`, Qwen2.5-0.5B-Instruct pack, a 4-vCPU Xeon (AMX) VM that another
job was using at the same time (about one busy core), so single numbers are noisy (about +-3 %). `AVX2` rows set
`ONEDNN_MAX_CPU_ISA=AVX2` to stand in for a laptop without AMX. The plain int8 GEMM kernel was the one before the
parallel kernel work (`cpu_f64` without AMX).

## Mask rate, 3 threads (`rate`)

| schedule | CPU | slots/s (0.5B) | cold start to the first 32 slots |
|---|---|---|---|
| standard (K32) | AMX | 56-157 | 0.8 s (18 s on the very first run: the pack paged in from disk) |
| standard (K32) | AVX2 | 18-25 | 3.4-4.5 s |
| fused (K56 pair masks) | AMX | 3.1-7.5 | 31 s (19 s deriving the fused tables) |
| fused (K56 pair masks) | AVX2 | 4.8 | 25 s |

The fused plain generator also peaked at 6.4 GB of resident memory at 0.5B (standard: 0.6 GB): it keeps float
copies of every fused linear (`PreparedWeight(cache_float=True)`, docs/sdk/memory.md: about 28 GB at 7B). That is
why `mask_scheme="auto"` keeps `pks-v3` on the fused schedule (the `-fast` variants); `mask_scheme="plain"` there
stays available.

Scaling to 7B (about 18x the linear work of 0.5B): standard plain about 1-1.4 slots/s on 3 AVX2 threads, matching
the earlier 3.6 slots/s on all 4 vCPUs (`../laptop-masks-20261130/plain_*.json`), and about 30 slots/s with AMX.

## Does the factory slow decoding? (`decode-sim`)

A stand-in gateway pass: 25 trips of 2 ms single-threaded CPU work + 26 ms waiting (a round trip), plus 20 ms per
pass (a draft model), 20 passes; alone, then next to a factory process (AVX2, 0.5B, 32-slot segments).

| factory | pass alone (s) | pass with factory (s) | change | factory slots/s meanwhile |
|---|---|---|---|---|
| 3 threads, nice 19 (the default) | 0.733 | 0.760 | +3.7 % | 10.1 |
| 3 threads, nice 19 (repeat) | 0.743 | 0.770 | +3.6 % | 6.5 |
| 3 threads, nice 19 (two more repeats) | 0.733 / 0.737 | 0.728 / 0.737 | -0.7 / +0.1 % | 10.1 / 6.1 |
| 2 threads, nice 19 | 0.720 | 0.759 | +5.5 % | 8.2 |
| 4 threads, nice 19 | 0.723 | 0.749 | +3.6 % | 6.6 |
| 4 threads, nice 0 | 0.735 | 0.794 | +8.1 % | 4.4 |
| 3 threads, nice 19 + `SCHED_IDLE` | 0.748 / 0.736 | 0.754 / 0.756 | +0.8 / +2.6 % | 9.7 / 8.3 |

At the lowest priority the factory costs the simulated decode 0-4 % (within the noise of the shared machine) and
makes 6-10 slots/s at 0.5B meanwhile (18-25 alone); without the lower priority (nice 0, all 4 threads) it costs
8 % and makes less. `SCHED_IDLE` was not clearly better and would starve the factory (and its heartbeat) on a busy
machine, so the default is `nice 19` with CPUs - 1 threads.

## End to end (tiny model, `tests/sdk/test_local_masks.py`)

`pgw sdk prepare` with the defaults: plain, no hint, a ready stock of 528 slots (one typical request) in 2.9 s;
the first answer of a client with the library's defaults 0.5 s, bit-identical to the gateway reference; the stock
was topped back up to the target in the background afterwards.

## Time to the first masks (`first-masks`)

The SDK's own factory child with the library's plain defaults (3 threads, nice 19, first segment 32, then the ramp)
on an empty store, 0.5B, AMX (`ONEDNN_MAX_CPU_ISA` does not reach the child: its environment is filtered):

| first segment in stock | 96 slots | 224 slots |
|---|---|---|
| 2.0 s (32 slots; process start and weights included) | 2.7 s | 3.6 s |

At 7B the first 32 slots take a few seconds at AMX rates (about 30 slots/s) and about 10-30 s on AVX2 only (1-3.6
slots/s), plus reading the 6.5 GB of int8 weights once; `pgw sdk prepare` removes the wait from the first chat.

With less than 2 GiB of free disk the factory makes nothing (its disk reserve, `PGW_FACTORY_MIN_FREE_BYTES`); the
first attempt of this run hit that on the shared VM.
