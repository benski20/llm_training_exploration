# 7B decode rate, client in the provider's data centre (RunPod EUR-IS-1, 2026-12-01)

Three live runs of the shipped additive-mask protocol at Qwen2.5-7B-Instruct with the client library on a CPU pod in
the **same RunPod data centre** as the GPU pod. Target: 15 tokens/s. **Measured: 7.7-8.9 tokens/s without
speculation, at most 9.0 with it** (medians of 3 runs). Every answer was bit-identical to speculation off.

## What ran

| | run 1 (`colo7b`) | run 2 (`colo7bfast`) | run 3 (`colo7bfast --steps 2`) |
|---|---|---|---|
| when (UTC) | 02:55-03:37 | 03:44-04:30 | 04:37-05:28 |
| GPU pod | 1 x RTX 4090 24 GB, Secure Cloud, EUR-IS-1 | the same type, same host address | 1 x L40S 48 GB, EUR-IS-1 |
| client pod | 16 vCPU `cpu5c-16-32` (AMD EPYC 9575F, AVX-512, no AMX), 32 GB, EUR-IS-1 | the same type | the same type |
| model | qwen2.5-7b-instruct, standard schedule (113 round trips per token), plain local masks | the same, provider with `PGW_SERVICE_LANE_READ_SPIN_US=500`; then qwen2.5-7b-instruct-fast | qwen2.5-7b-instruct-fast (fused, pks-v3 masks) |
| stages | speculation off, `draft_head` (3 rows), `draft` at 2 / 3 / 4 rows; 64 tokens, 3 measured runs, two prompts (open chat, a code edit); reruns: 2 mask-factory threads, a 2 ms client reply spin | `netprobe` (the path alone); off, `draft` 2 / 3 rows on the chat prompt; the fused variant (no result) | the fused variant: off, `draft` 2 rows (no result) |
| cost (account balance before - after) | $1.04 | $1.13 | $1.39 |

Total $3.56 of the $4.00 cap; every run ended with `teardown-check` reporting no pods.

The session's default GPU is an A40. No data centre had an A40 or L40S together with CPU pods that night (A40 only
in EU-SE-1, which had no CPU pods at all), so both runs used an RTX 4090 where a 16-vCPU CPU pod was in stock. A
4090 has more memory bandwidth than an A40 (the one-row masked GEMV is bandwidth-bound), so the **device share below
is a lower bound for an A40** (not measured; by bandwidth about 1.4x).

Commands (from `pgw/`, `RUNPOD_API_KEY` exported):

```bash
python deploy/runpod/jobs.py launch colo7b --dc EUR-IS-1 --gpu "NVIDIA GeForce RTX 4090" --max-usd 2 --ttl-min 60
python deploy/runpod/jobs.py wait colo7b --terminate      # polls, fetches, terminates both pods, checks none is left
python deploy/runpod/jobs.py launch colo7bfast --dc EUR-IS-1 --gpu "NVIDIA GeForce RTX 4090" --max-usd 2 --ttl-min 60
python deploy/runpod/jobs.py wait colo7bfast --terminate
python deploy/runpod/jobs.py launch colo7bfast --dc EUR-IS-1 --gpu "NVIDIA L40S" --steps 2 --max-usd 2 --ttl-min 55
python deploy/runpod/jobs.py wait colo7bfast --terminate
```

The standard-schedule numbers repeat with the first pair alone (about $1.05, 42 minutes). Check the stock first:
it changed within minutes that night.

```bash
python deploy/runpod/jobs.py datacenters --cpu-instance cpu5c-16-32 --secure-gpu "NVIDIA GeForce RTX 4090"
```

## The path and its round-trip time

The client reaches the provider at the GPU pod's **public IP and RunPod's mapped TCP ports** (service 8443, lane
8444; TLS 1.3 pinned to the provider CA, as for any customer). This was already the case before this run: RunPod's
HTTPS proxy (`<pod>-8888.proxy.runpod.net`) carries only the tool's control and peer channel, never a trip. The
provider sees the client's connections coming from a private address (10.0.x.x): the path stays inside the data
centre. RunPod's global networking (a private `<pod id>.runpod.internal` address) was asked for with
`--global-network` in run 1 and **refused: EUR-IS-1 does not have it** (the pods were then created without it, as
the tool does). The public address is therefore the only direct path there.

| measurement (client pod to GPU pod) | p50 | p90 |
|---|---|---|
| TCP connect (SYN / SYN-ACK), run 1 / run 2 / run 3 | 0.260 / 0.275 / 0.238 ms | 0.327 ms |
| 64-byte request / reply on a warm plain-TCP connection (`netprobe`) | 0.177 ms | 0.235 ms |
| `GET /healthz` on a kept-alive TLS connection (`rtt_probe.py`; includes the service's HTTP handling) | 0.505 / 0.529 ms | 0.548 ms |
| plain-TCP exchange of 7B's mean trip (29 KB up, 55 KB down) | 0.472 ms | 0.530 ms |
| plain-TCP exchange of the largest request (74 KB up, 14.5 KB down) | 0.493 ms | 0.543 ms |
| plain-TCP exchange of a `gate_up` reply (14.5 KB up, 148 KB down) | 0.713 ms | 0.848 ms |
| bulk TCP, one connection (300 MB): GPU pod to client / client to GPU pod | 3.03 / 1.45 Gbit/s | |
| bulk TCP, four connections: down / up | 3.88 / 2.56 Gbit/s | |

So the path has a 0.18 ms round trip but only about 1.5-3 Gbit/s, and a 7B trip carries 84 KB on average: **the
bytes of a trip take longer on this path (0.30 ms) than its round trip (0.18 ms)**.

## Tokens per second

Decode tokens/s after the first token, median of 3 measured runs (a fourth, first run discarded), 64 tokens each;
min-max in brackets. `ms/pass`: wall time of a pass (113 trips); a token costs a pass divided by the tokens per pass.

| run | setting | prompt | tokens/s | tokens/pass | ms/pass | device us/trip | draft ms/pass | stock before -> after |
|---|---|---|---|---|---|---|---|---|
| 1 | off | chat | **7.70** (7.65-8.00) | 1.00 | 130 | 109 | - | 1720 -> 2664 |
| 1 | off | edit | **8.14** (6.75-8.15) | 1.00 | 123 | 109 | - | 3079 -> 3238 |
| 1 | draft_head, 3 rows | chat | **4.04** (4.04-4.34) | 1.29 | 319 | 153 | 4 | 3286 -> 3212 |
| 1 | draft_head, 3 rows | edit | **7.63** (7.17-7.68) | 2.25 | 295 | 153 | 4 | 3115 -> 3152 |
| 1 | draft, 2 rows | chat | **7.83** (7.39-8.03) | 1.70 | 217 | 135 | 36 | 3136 -> 3120 |
| 1 | draft, 2 rows | edit | **8.39** (7.96-8.75) | 1.97 | 235 | 134 | 36 | 3215 -> 3182 |
| 1 | draft, 3 rows | chat | **7.49** (7.35-7.78) | 2.33 | 311 | 153 | 57 | 3102 -> 3156 |
| 1 | draft, 3 rows | edit | **9.03** (8.35-9.18) | 3.00 | 332 | 155 | 57 | 3187 -> 3096 |
| 1 | draft, 4 rows | chat | **5.27** (4.45-5.96) | 2.62 | 497 | 171 | 70 | 3216 -> 3096 |
| 1 | draft, 4 rows | edit | **8.70** (8.09-8.90) | 3.71 | 426 | 169 | 70 | 3071 -> 3190 |
| 1, 2 factory threads | off | chat | **8.45** (7.92-9.36) | 1.00 | 118 | 109 | - | 3110 -> 3158 |
| 1, 2 factory threads | off | edit | **8.37** (6.72-9.16) | 1.00 | 120 | 109 | - | 3061 -> 3092 |
| 1, 2 factory threads | draft, 3 rows | chat | **7.44** (6.96-8.71) | 2.33 | 313 | 155 | 51 | 3268 -> 3194 |
| 1, 2 factory threads | draft, 3 rows | edit | **8.73** (8.48-10.17) | 3.00 | 344 | 151 | 51 | 3097 -> 3134 |
| 1, client spin 2 ms | off | chat | **8.20** (8.12-10.29) | 1.00 | 122 | 108 | - | 3054 -> 3102 |
| 1, client spin 2 ms | off | edit | **8.11** (8.06-8.93) | 1.00 | 123 | 110 | - | 3261 -> 3292 |
| 2, provider read spin | off | chat | **8.89** (7.63-10.57) | 1.00 | 112 | 98 | - | 1336 -> 1256 |
| 2, provider read spin | draft, 2 rows | chat | **7.98** (7.06-8.09) | 1.70 | 213 | 139 | 28 | 1240 -> 1224 |
| 2, provider read spin | draft, 3 rows | chat | **7.01** (6.73-7.55) | 2.33 | 332 | 139 | 44 | 1272 -> 1326 |

* **Masks kept up.** Plain masks from the 16-vCPU client (15 factory threads, AVX-512 without AMX) filled the
  20 GB store (about 3,240 slots of 6.2 MB) within the first stage and held it there under every setting (the
  stock column). The stock held 904 slots 2.3 minutes after the cold start (weights download included) and grew
  by 2,300 more during the first stage's 3.6 minutes while that stage used about 2,500: roughly 20 slots/s
  (an estimate from the stock, not a factory counter).
* Time to first token was 3.4-14 s (chat prompt 3.4-10 s, edit prompt 5.9-14 s): not examined here.
* With speculation the trips per generated token stay 113 by design (dummy passes after the answer).

## Where a token's 118 ms goes (speculation off)

From run 1's steadiest stage (2 factory threads, chat: 118.3 ms per token, the channel's own counters) and run 2's
`netprobe` on the same path, per trip and per token (113 trips):

| part | per trip | per token | how it is known |
|---|---|---|---|
| GPU (provider `compute_us`: lock, copies, launch, wait) | 0.109 ms | 12.3 ms | provider's counter in every reply |
| network round trip | 0.177 ms | 20.0 ms | `netprobe` 64-byte exchange |
| the trip's bytes on the wire (29 KB up, 55 KB down at 1.5-3 Gbit/s) | 0.295 ms | 33.3 ms | `netprobe` mean-trip exchange minus the round trip |
| lane beyond the plain-TCP exchange (TLS both ends, frames, the provider's read wake-up and reply path, the client's wake-up) | 0.300 ms | 33.9 ms | channel trip time minus `compute_us` (0.772 ms) minus the plain-TCP exchange |
| client between trips (masks, unmasking, checks, float layers, sampling) | 0.162 ms | 18.3 ms | wall time minus the channel's trip time |
| **total** | **1.047 ms** | **118.3 ms** | 8.45 tokens/s |

The per-trip lane figure comes from counters with the prompt's trips subtracted and moves by about +-0.3 ms from
stage to stage (0.67-1.09 ms over the speculation-off stages); the wall time per pass and the device time are
solid. 15 tokens/s needs 0.59 ms per trip: the network alone (round trip plus bytes) already takes 0.47 ms.

## Why speculation did not help

A pass with R rows carries R times the bytes, and on this path bytes are the largest part of a trip:

| rows | ms/pass (chat) | lane beyond the device, per trip | device per trip | draft model per pass |
|---|---|---|---|---|
| 1 | 112-130 | 0.67-1.09 ms | 0.10-0.11 ms | - |
| 2 | 213-217 | 0.98-1.15 ms | 0.14 ms | 28-36 ms |
| 3 | 311-332 | 1.08-1.76 ms | 0.14-0.16 ms | 44-57 ms |
| 4 | 426-497 | 1.39-2.78 ms | 0.17 ms | 70 ms |

Each extra row adds about 100 ms to a pass (bytes over the path and their TLS, the client's work on the row, and
18-30 ms of the draft model per draft step, which runs on 4 llama.cpp threads however many cores the machine has), almost as
much as a whole one-row pass (112-130 ms). The draft model accepts 0.70 / 1.33 / 1.62 extra tokens per pass at 2 /
3 / 4 rows on open chat, so the gain and the cost cancel: 7.0-7.8 tokens/s on chat, 8.4-9.0 on the copy-heavy edit
prompt. `draft_head` at 3 rows accepts only 0.29 extra tokens per pass on chat and is half as fast as no
speculation.

## What was tried as a fix

| change | result (speculation off, chat) |
|---|---|
| direct path instead of the proxy | already direct; global networking not available in EUR-IS-1 |
| mask factory on 2 threads instead of 15 (CPU contention) | 7.70 -> 8.45, but the store was full by then (the factory idle either way); within run-to-run spread |
| client reply spin 2 ms instead of 0.4 ms (`PGW_LANE_SPIN_AUTO_US`) | 8.20: no gain |
| provider polls the lane socket for the next request (`PGW_SERVICE_LANE_READ_SPIN_US=500`) | 8.89 (7.63-10.57) on a new pair of pods: at most +5 % over 8.45, inside the spread |
| fused schedule (57 trips per token; runs 2 and 3) | **no decode rate obtained**, see below |

None of the cheap settings moves the rate, which fits the breakdown: no wake-up or thread count is the bound.

### The fused variant (qwen2.5-7b-instruct-fast)

* **Run 2, RTX 4090 (24 GB): the provider cannot serve it.** With the base 7B, the variant's tables and both
  masked heads loaded the card was full (23.5 of 23.5 GiB): the lane's CUDA-graph capture failed (the lane fell
  back to its slower path), the GPU hint build failed with out-of-memory, the device check failed 79 times with
  `CUBLAS_STATUS_ALLOC_FAILED` and every hint request of the client ended in `provision internal error`. The
  provider still reported ready: its start-up memory plan checks the base model only
  (`run2/gpu/results/provider-qwen2.5-7b-instruct-fast.log`). The client never finished its setup.
* **Run 3, L40S (48 GB): the provider started cleanly** (ready 12 minutes after its boot began: pack 244 s,
  variant and service 477 s; 4,472 lane graphs; the hint job ran on the GPU). The client downloaded the weights
  and the variant's tables in about 5 minutes and was then still in its first-use setup (hint, first pks-v3
  masks) **33 minutes after it started**, when the TTL ended; the provider had been asked for no mask yet.
  `sdk_remote_bench.py` writes nothing before its setup stage ends, so there is no client-side detail.
* So the fused schedule has no measured same-data-centre rate. On this evidence it needs a 48 GB card and a
  first-use setup of more than half an hour on a 16-vCPU client before the first token.

## What bounds the rate

1. **Bytes per row per pass over a 1.5-3 Gbit/s pod-to-pod path** (9.5 MB per token-row; 33 ms per token on the
   wire, plus most of the 34 ms the lane adds, which is TLS and copies of the same bytes). It also makes every
   extra speculation row cost nearly a whole pass.
2. The 113 sequential round trips (20 ms per token at 0.18 ms).
3. Client work between trips (18 ms) and the GPU (12 ms on a 4090).

What would reach 15 tokens/s on this path: fewer bytes per token (rows the provider need not return, a narrower
wire; docs/sdk/wan.md "What would change this"), fewer trips per token (the fused schedule, once its setup and mask
supply are workable), or a data centre whose pod-to-pod path gives 10 Gbit/s or more. Not tested: an A40 or L40S, another data
centre, a client on the GPU pod itself (the `loopback` step option exists and is unit-tested only).

## Files

* `run1/cpu/results/sdk-qwen2.5-7b-instruct/results.json`: the main matrix; `...-factory2/`, `...-spin2ms/`: the
  reruns; `rtt-*.log`, `rtt-tcp-*.log`, `client-box.json`.
* `run2/cpu/results/netprobe.json`: the path; `sdk-qwen2.5-7b-instruct/results.json`: the standard schedule with
  the provider's read spin; `sdk-qwen2.5-7b-instruct-fast.log` and the provider's log: the fused variant on 24 GB.
* `run3/`: the fused variant on an L40S (provider and client logs; no results file).
* `run*/gpu/results/`: the provider's boot and service logs, maskgen progress.
* In run 1's `results.json` the fields `*_ms_per_token` of the speculation stages are sums over all trips including
  the dummy passes after the answer, not per token: use `decode_tok_s`, `tokens_per_pass`, `provider_compute_us`
  and `lane_trip_us`. Run 2 writes per-pass fields (`*_ms_per_pass`).
