# First-use setup of the fused variant: where the time goes (2026-12-01)

On RunPod (`../runpod/20261201-colo7b`, run 3) a 16-vCPU client next to an L40S was not ready 33 minutes after it
started with `qwen2.5-7b-instruct-fast`. This directory has the per-phase measurement made afterwards on the
4-vCPU AMX build machine with synthetic layers of the 7B's shapes, and what changed.

    python benchmarks/fused_setup_profile.py --rows 2048 --reps 3 --compare \
        --out benchmarks/results/fused_setup/profile_4vcpu_amx_2026-12-01.json

No GPU and no live service were used: the provider's GPU GEMM is an assumed 20,000 rows of `H` per second in the
model below, and nothing here was timed end to end against a provider.

## What the client did in those 33 minutes (run 3's logs)

| phase | time | source |
|---|---|---|
| enrol, download 6.5 GB of weights and the variant's tables | about 2 min | client log: `weights: 3991 / 6525 MB` at 60 s, tables at 120 s |
| derive the fused tables, start the gateway (`state: connecting`) | about 2.6 min | client log 120-240 s; the provider logs the hint job 4 min 37 s after the client's start |
| one-time `pks-v3` setup: the provider's `H = W8 A` (99 linears, 1.54 M rows, 44 GB on the wire), checked and finished by the client | **not finished after 28 min** | provider log: hint job at 05:00:16, no mask request before the pod's end |
| first encrypted masks, first answer | never reached | provider's maskgen counter stayed 0 |

The benchmark's heartbeat ran only during `warmup()` and its last line is at 240 s, which fits `warmup()` having
returned after the second row (the model connected) and the first request then waiting for masks without a log
line. That is an inference from the two logs, not something the client recorded.

## Per phase, measured here (4 vCPUs, AMX, load below 1)

Client, microseconds per row of `H`:

| step | n = 3584 | n = 18944 |
|---|---|---|
| decode the 56-bit wire form | 10 | 16 |
| check (`U^T (H X)`) | 44 | 51 |
| key switch (the stored hint rows) | 39 | 29 |
| `U^T W8` and row norm | 12 | 62 |
| per linear: the challenge | 0.05 s | 0.18 s |
| the pipeline for one 8,192-row linear, `H` held in memory: before -> after | **121 -> 83** (stores byte-identical) | not run |

Provider host CPU per 2,048-row block of `H` (the GPU's GEMM not included):

| step | n = 3584 | n = 18944 |
|---|---|---|
| lay `A`'s bytes out for the device and upload them: again for every block | 0.19 s | 1.84 s |
| device planes to uint64, mask, 7-byte wire form | 0.13 s | 0.14 s |
| copy the whole linear's weight to the host: again for every block | 0.03 s | 0.01 s |
| **before, per block** | **0.34 s** | **1.99 s** |
| **after** (`A` and the weight kept per linear, one pass to the wire form) | **0.065 s** | **0.066 s** |

The whole one-time setup computed on the client instead (`hint="local"`: GEMM, key switch, file, digest): 105 us
per row at n = 3584 and 383 at n = 18944, **189 s (3.2 minutes) for the 7B's fused linears** on these 4 vCPUs.

## The model of the whole 7B setup (seconds; not a measurement)

| | provider side (host + assumed GPU + wire) | client | total |
|---|---|---|---|
| before, 16 vCPUs, 3 Gbit/s | 559 | 45 | 604 |
| after, 16 vCPUs, 3 Gbit/s | 253 | 45 (next to the provider side) | 253 |
| before, 4 vCPUs, 1 Gbit/s | 794 | 178 | 972 |
| after, 4 vCPUs, 1 Gbit/s | 489 | 178 (next to the provider side) | 489 |

The model's "before" (10 minutes) is well below what the live run showed (more than 28 minutes), so something on
the provider's side that this machine cannot measure (its GPU path, its host CPU, the HTTP path for 6,026 requests of
7 MB) cost more than the model assumes. That is why the client no longer depends on it: see the next section.

## What changed

* **`hint="auto"` on the fused schedule measures both sources.** The first linear's `H` comes from the provider
  (checked as before), the second is computed on the client (when its CPU has the exact int8 kernels), and each
  further linear takes the faster source for its shape; the unused source is timed again every 8 linears on a short
  linear. `H` is the same matrix either way, so the store is identical (tested file for file). On a client with AMX
  the local source needs 3.2 minutes for everything, whatever the provider does.
* **Provider:** `A`'s bytes and the weight are kept per linear, the wire form is written in one pass, `A` is built
  on every core; a request may cover a whole computed block (2,048 rows instead of 256: 753 requests instead of
  6,026).
* **Client:** blocks are decoded on the fetch threads, a block's check runs next to the previous block's key
  switch, the next linear's challenge is prepared ahead. Every row of a provider's `H` still passes the same check.
* The live benchmark's setup stage now logs the setup's progress and the time left every minute until the first
  answer.

## Before and after, first use of `qwen2.5-7b-instruct-fast`

| | before | after |
|---|---|---|
| download (2 min), fused tables and connecting (2.6 min) | 4.6 min (live) | the same |
| one-time `pks-v3` setup | more than 28 min, unfinished (live) | 3.2 min computed on 4 AMX vCPUs (measured here, synthetic layers); 4 to 8 min from the provider (modelled) |
| first encrypted masks | never reached | not measured |
| total | more than 33 min, no answer | about 8 min for the measured parts, plus the first masks: **not yet measured live** |

What remains: a live run to time the whole (it needs a 48 GB GPU), the first encrypted masks, and the fused table
derivation (about 3 minutes on 16 vCPUs, 4 on 4), which this work did not touch.
