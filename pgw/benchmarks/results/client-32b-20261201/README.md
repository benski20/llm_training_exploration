# The client's time per round trip at Qwen2.5-32B widths, 2026-12-01

Machine: 4 shared vCPUs (Xeon, AVX-512, 2.3 GHz), 15 GB, other jobs running the whole time (load 1-6). Nothing here
ran on a GPU, over a network or with 32B weights: `benchmarks/decode_cpu_bench.py` builds two decoder layers with the
real widths (32B: hidden 5120, MLP 27648, 40 heads / 8 KV heads; 7B: 3584, 18944, 28 / 4) and an 8192-token
vocabulary; the provider is a stub in another process that answers 0.2 ms after the request (a stand-in for GPU +
lane, so helper threads get the wait they get live). Run-to-run scatter is 10-25 %: `before` and `after` were run
interleaved, three rounds (two at the 300-token prompt), and the tables give the median with the best in brackets.
**Wall time per token is within the scatter on this machine and is not claimed**; what is shown is the time the
decode thread spends in the native driver between trips (prepare + finish + float work), per phase. Four layers at
32B widths do not fit this machine's memory, so per-token figures are 2-layer figures scaled, not measured.

    PGW_BENCH_VOCAB=8192 PYTHONPATH=src python benchmarks/decode_cpu_bench.py --preset 32b|7b --layers 2 --local off \
        --masked-head --float-ops native --lane-proc --native-env --prime --wnorm-frac 0.3 --tokens 64 --repeat 3 \
        --service-delay-ms 0.2 --window 8 --window-ahead [--prompt-len 300 --tokens 16] [--breakdown]

`before` = this tree with `PGW_DECODE_LEASE_AHEAD=0 PGW_TRIP_R_NEXT=0 PGW_TRIP_WAIT_PREFETCH_WIDE=0
PGW_TRIP_QUANT512=0 PGW_ATTN_MIN_WORK=0` (the faster zeroing of commit 0a53d43 has no switch and is in both).

## 1. Where the time was (32B widths, one row, before)

Per layer (4 trips), microseconds on the decode thread, median of three runs:

| part | 7B widths | 32B widths | growth | note |
|---|---|---|---|---|
| take rows, wake the pad helper (`scan_and_rows`) | 75-129 | 76-160 | 1.0-2.1x | not element work: the helper thread's wake-up (a sleeping thread woken at the start of every prepare, on this VM about 25 us per trip) |
| pads derived on the decode thread (helper too late) | 12-26 | 17-35 | | 77-108 per layer when the helper is off |
| quantize + mask + pack | 141-190 | 206-280 | 1.46x | widths grow 1.43-1.46x |
| prime check (output half) | 58-65 | 78-95 | 1.4x | |
| unmask + rescale | 57-65 | 76-96 | 1.4x | |
| float work (attention at 70 tokens of context, SiLU, norms) | 81-119 | 107-165 | 1.4x | attention grows with context, section 4 |
| **native total per trip** | **117-165** | **188-208** | | live c8i: 0.17 and 0.308 ms per trip including Python |

Python per token, 2 layers: mask leases 0.65 ms (one new lease per linear every 8 rows, 190-300 us each, all on the
decode thread: `PGW_TRIP_LEASE_AHEAD` was only wired to several-answer passes); the per-call wrapper 0.14 ms per
driver call (one call per sampled trip: 5 % of trips); sampled noise statistics 0.09 ms per sampled trip; the head
trip and sampling about 1 ms. At 64 layers the leases alone are 32 renewals per token.

Kernels alone, hot caches, one core (min of 400 calls; `kernel_bench.py` and `float_bench.py` in this directory):
what the element work costs when nothing else interferes.

| kernel (us) | 7B qkv/o/gate_up in (3584) | 7B down in (18944) | 32B (5120) | 32B down in (27648) |
|---|---|---|---|---|
| pad `r` (ChaCha20, 8 bytes per element) | 5.8 | 29.3 | 7.7 | 44.4 |
| prepare with the p31 half, before | 11.6 | 56.8 | 15.5 | 87.1 |
| prepare with the p31 half, after | 8.3-8.7 | 40.9-42.2 | 11.4-11.7 | 57.1-62.7 |
| prime check, gate_up out (37888 / 55296) | 15-20 | | 22-29 | |
| unmask + rescale, gate_up out | 20-27 | | 29-40 | |
| SiLU gate (18944 / 27648) | 28.5 | | 41-42 | |

After this work the hot floor at 32B is about 92 (prepare) + 76 (check + unmask) + 45 (SiLU, norms) + attention per
layer, with the pad off the decode thread: about 215 us per layer plus attention, 14 ms per token over 64 layers on
this 2.3 GHz core. The prepare is now bound by the two float64 divisions per element that the constant-time width
selection requires (about 2.7 of its 4.7 cycles per element).

## 2. What changed (each exact: same rows, payload bytes, checks, logits)

| commit | change | switch |
|---|---|---|
| 37f9018 | one-answer decode passes renew mask leases on the lease-ahead thread | `PGW_DECODE_LEASE_AHEAD=0` |
| 4ba1ae0 | the next trip's pad is asked for when a trip's request leaves (not by every lease a token ahead); the pad helper polls between trips (`PGW_TRIP_R_SPIN_US`, default 2000 with 8+ CPUs) and can be pinned (`PGW_TRIP_R_CPUS`); a trip's wait also prefetches the rescale constants, the next norm's weights and the layer's keys and values | `PGW_TRIP_R_NEXT=0`, `PGW_TRIP_R_SPIN_US=0`, `PGW_TRIP_WAIT_PREFETCH_WIDE=0` |
| 0a53d43 | AVX-512 row kernel for quantize / mask / pack (16-bit candidates, payload written as words, one fused select + mask + pack pass); zeroing of secret buffers as one vector fill instead of a volatile write per word | `PGW_TRIP_QUANT512=0` |
| 8bd9f3b | attention of a one-row pass uses the pool by work (context x heads x head size >= 2^20), not only from 4096 tokens of context | `PGW_ATTN_MIN_WORK=0` |

## 3. Before / after (decode thread, native work, microseconds; median, best in brackets)

| shapes, context | | per trip | prepare per layer | of which take rows | of which quantize + mask + pack | finish per layer | float per layer |
|---|---|---|---|---|---|---|---|
| 32B, 70 tokens | before | 194 (179) | 395 (353) | 86 (76) | 280 (256) | 165 (148) | 165 (147) |
| | after | 157 (151) | 240 (234) | 38 (37) | 183 (175) | 171 (170) | 166 (164) |
| 32B, 300-token prompt | before | 241 (231) | 396 (372) | 99 (94) | 284 (267) | 161 (149) | 394 (369) |
| | after | 173 (168) | 221 (209) | 34 (34) | 176 (165) | 162 (142) | 286 (285) |
| 7B, 70 tokens | before | 165 (154) | 357 (296) | 129 (117) | 191 (172) | 111 (109) | 119 (118) |
| | after | 111 (107) | 170 (166) | 41 (37) | 116 (112) | 116 (115) | 121 (112) |
| 7B, 300-token prompt | before | 188 (176) | 312 (307) | 112 (103) | 186 (183) | 127 (121) | 292 (288) |
| | after | 127 (121) | 175 (151) | 56 (38) | 114 (108) | 115 (114) | 223 (221) |

Mask leases made on the decode thread in steady state: 1.39 per token (2 layers) before, 0 after (the 0.23 per token
left in the bench are the first leases of each new request, which build the segment's check vectors). Outputs of
repeated runs identical in every run.

Scaled to 64 layers on this machine: native work 50 -> 40 ms per token at 70 tokens of context, 62 -> 44 ms at 300,
plus about 6 ms of lease renewals removed from the decode thread. This machine's cores are shared by the stub
provider, the helper threads and other jobs, so the in-place figures are about twice the hot kernel floor of
section 1.

## 4. Attention at 32B (40 heads; grows with context)

One row, one layer, kernel alone (`float_rope_attend`, v1 formulation, min of 60 calls over 4 layers' caches):

| context | 7B, 1 thread | 7B, 2 / 4 threads | 32B, 1 thread | 32B, 2 / 4 threads |
|---|---|---|---|---|
| 64 | 27 us | 26 / 27 | 53 us | 49 / 33 |
| 256 | 127 | 94 / 47 | 216 | 130 / 78 |
| 512 | 255 | 151 / 136 | 436 | 241 / 144 |
| 1024 | 509 | 260 / 196 | 1174 | 539 / 374 |
| 2048 | 1204 | 731 / 376 | 2999 | 1524 / 717 |

On one thread 32B costs about 0.85 us per position and layer (1.2-1.5 above 1000 positions, where a layer's keys and
values no longer fit the second-level cache): **14 ms per token at 256 tokens of context, 28 ms at 512, 75 ms at
1024, 190 ms at 2048** over 64 layers, more than every other client cost together from a few hundred tokens on. The
driver used one thread below 4096 positions. It now uses 2 threads from 205 positions at 32B (293 at 7B) and up to
8 (half the CPUs) as the context grows; in the decode bench at a 300-token prompt on this 4-vCPU machine the float
work per layer fell from 394 to 286 us with 2 threads (3 threads were worse here: 324; warm polling pool workers,
`PGW_POOL_ACTIVE_SPIN_US`, were far worse on 4 shared vCPUs and are untested on a machine with idle cores). A trip's
wait now also prefetches the layer's keys and values (up to the lane's 4 MB limit per trip).

## 5. Tried and not kept, or not done

* `PGW_TRIP_SPLIT` (one trip's prepare / finish over 2-3 pool threads) at 32B widths on this machine: no gain at 2
  (per trip 154 -> 162-182 us, finish per layer 177 -> 207) and far worse at 3 when the cores are busy (per trip
  493 us median). Not enabled by width. It may differ on a client with idle pinned cores: not measured.
* Doing the next trip's pad on the decode thread inside the lane wait needs a hook in the lane's wait (one call
  after the request has left); the lane file was not mine to edit, so the pad stays on a helper thread.
* The p31 output check could run on a second thread beside unmask + float + the next prepare and be joined before
  the next request leaves (about 34 us per layer at 32B). It changes the rule that a checked result is not used
  before its check: a decision, not made here.
* A division-free exact quantize (reciprocal multiply plus an exact FMA test at half-integers) would take the
  prepare from about 92 to about 65 us per layer: designed, not written.
* A native lease manager: with renewals off the decode thread the per-trip lease lookup left in Python is about
  8 us per trip in the bench (timers included); the window's `ensure` costs 0.16-0.28 ms per token. Not done.
* Not measured: anything on the c8i or against a real provider; 2 or more rows; the fused schedule; `kv_cache="bf16"`.

## 6. Second round, the same day: what the client does per trip whatever the width

Same machine, same bench. Two shapes: `--preset 32b --layers 2` (full widths: the native work per trip) and the
new `--preset 32b-thin --layers 64` (257 round trips per token at an eighth of the widths: mask leases, the Python
around the driver, noise sampling at the real trip count); `7b` / `7b-thin --layers 28` likewise. `--chunked` is the
client library's reservation mode. Before = b39f52c, after = 294ca58, interleaved runs, ranges over the rounds.

    PGW_BENCH_VOCAB=8192 PYTHONPATH=src python benchmarks/decode_cpu_bench.py --preset 32b --layers 2 --local off \
        --masked-head --float-ops native --lane-proc --native-env --prime --wnorm-frac 0.3 --tokens 64 --repeat 3 \
        --service-delay-ms 0.2 --window 8 --window-ahead --chunked --breakdown --workdir /dev/shm/pgw-dec --json out.json
    # trip count: --preset 32b-thin --layers 64 --tokens 48 --repeat 2

| shape | measure | before | after |
|---|---|---|---|
| 32B trip count (thin, 64 layers) | client per token | 27.9-28.5 ms | 15.1-16.3 ms |
| | driver calls per run | 3754-3816 | 241-249 |
| | native work per trip | 40-45 us | 27-29 us |
| | pad helper thread CPU per token | 2.7-3.4 ms | none |
| 32B widths, 2 layers | native work per trip | 153-157 us | 140-144 us |
| | qkv float work per layer (attention, about 40 tokens of context) | 99-131 us | 52-54 us |
| | driver calls per run | 456 | 295 |
| 7B trip count (thin, 28 layers) | client per token | 12.8 ms | 7.9 ms |
| 7B widths, 2 layers | native work per trip | 116.8 us | 88.9 us |

What changed (each exact: same rows, payload bytes, draws, checks, statistics, logits):

| commit | change | switch |
|---|---|---|
| bed56ad | the CPU count is asked once, not at every layer's attention (`available_parallelism` reads cgroup files: 40-50 us per layer) | |
| 306be7d, 0fd2619 | the next trip's pad is derived by the decode thread inside the trip's wait, after the request has left; a decode no longer wakes the pad helper thread | `PGW_TRIP_R_WAIT=0` |
| 73eea49 | attached leases are taken from the reservation's table without a Python call per trip; lease-ahead jobs are handed over once per burst | |
| 0fd2619 | a lease keeps the check-vector words it validated at creation (no array look-up per trip and call) | |
| bdfb8cd | a sampled trip whose statistics close no window of the noise monitor (so cannot alarm) stays in the driver call; its statistics run right after the call. A trip that closes a window is held as before | `PGW_NOISE_DEFER_SAMPLED=0` |

At 32B widths about one sampled trip in six closes the statistical window (65536 values) and is still held.

Not what this bench measures: the client's share of the lane. Its stub provider waits with `time.sleep(0.2 ms)`,
which takes about 0.28 ms here, so `lane_us_per_trip` minus the delay is the stub's overshoot, not lane work; use
`lane_token_bench.py --model 32b` for the lane.

Found and left: `rust/pgw-fast/src/writer.rs` `thread_count` asks for the CPU count once per sealed linear in the
mask factory (the same 40-50 us). The first decode pass of a request builds one lease per linear on the decode
thread (257 at 32B); preparing them during the prompt pass is not done. Splitting the wide kernels over idle cores
(`PGW_TRIP_SPLIT=2` with `PGW_POOL_ACTIVE_SPIN_US`) remains unmeasured on a machine with idle cores.
