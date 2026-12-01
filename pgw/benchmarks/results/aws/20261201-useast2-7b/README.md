# 7B decode rate on AWS, client in the provider's availability zone (us-east-2b, 2026-12-01)

Live runs of the shipped additive-mask protocol at Qwen2.5-7B-Instruct with the client library on a CPU instance in
the **same zone and subnet** as the GPU instance, **without a cluster placement group** (ordinary same-zone
instances, as a customer's own account would have). Targets during the night: 15, then 20, then 25 tokens/s.

**Measured, speculation off, standard schedule (113 round trips per token), every answer bit-identical:**

| code and settings | client | chat | edit |
|---|---|---|---|
| first run, defaults | c7i.8xlarge | 13.35 | 13.03 |
| + CPU idle states held off on both machines | c7i.8xlarge | 13.90 | 13.59 |
| + lane speed-ups (bundle 2), provider read spin, client spin 4 ms | c7i.8xlarge | 15.19 | 14.72 |
| the same on a newer client CPU (`c3`) | c8i.8xlarge | 17.43 | 16.87 |
| + 1 mask-factory thread during decode (prefilled stock) | c8i.8xlarge | 18.24 | 17.97 |
| + provider prefetch `PGW_SERVICE_LANE_PREFETCH=1` (bundle 4) | c8i.8xlarge | 18.97 | 18.74 |
| + native noise monitor, AVX-512 client kernels (bundle 6), 12 factory threads | c8i.8xlarge | **20.02** | **19.11** |
| the same, repeated (3 processes; one with `OMP_NUM_THREADS=1`) | c8i.8xlarge | 19.70-20.77 | 18.39-19.11 |
| bundle 7-10 + provider zero copy, on a second c8i.8xlarge (round trip 0.112 instead of 0.080 ms) | c8i.8xlarge | 18.05-18.99 | 16.56-18.70 |

RunPod the same night (RTX 4090, 1.5-3 Gbit/s path): 7.7-8.9.

* **20 tokens/s was reached on open chat with speculation off**: 20.02 (19.06-20.10 over its three runs), repeats
  19.70 and 20.77, on the first c8i instance; 18.1-19.0 on a second instance of the same type whose path to the GPU
  happened to be 0.03 ms longer per round trip. 50 ms per token = GPU 8.7 + lane 23.4 + client 18.5.
* **25 tokens/s was not reached.** On the copy-heavy edit prompt `speculation="engine"` gave **23.56** tokens/s at
  4 rows (bundle 6) and 22.4-23.0 at 3-4 rows on the last bundle; on open chat every speculation setting was slower
  than off (best: engine + draft model + draft-ahead at 2 rows, 16.4; engine at 2 rows on the last bundle, 15.4).
* The fused variant (`-fast`) decoded at 13.6 tokens/s after a 14-minute first-use setup and is bound by its
  mask supply. Lane striping over 4 connections gave nothing on this path. Qwen2.5-32B ran at 5.17 tokens/s.
* When the client's model files and mask store no longer fit its page cache, the client's time between trips
  rises from 18-20 to 33-37 ms per token (the page-cache finding below).

## What ran

| | |
|---|---|
| when (UTC) | 05:29-10:44 |
| region / zone | us-east-2 / us-east-2b (use2-az2), default VPC, one subnet, one security group that admits only its own members |
| GPU instance | **g6e.xlarge**: 1 x NVIDIA L40S 48 GB, 4 vCPU AMD EPYC 7R13, 32 GB, "up to 20 Gigabit"; Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261120, kernel 7.0.0-1018-aws. g6e.2xlarge (8 vCPU) had **no capacity in any of the three zones** all night (tried five times) |
| client 1 (`c1`) | c7i.8xlarge: 32 vCPU Intel Xeon Platinum 8488C (Sapphire Rapids, AMX), 64 GB, 12.5 Gigabit; Ubuntu 24.04 |
| client 2 (`c3`, 05:51-08:09) and client 3 (`c5`, from 08:09) | **c8i.8xlarge**: 32 vCPU Intel Xeon 6975P-C (Granite Rapids, 3.9 GHz, AMX), 64 GB, 15 Gigabit; Ubuntu 24.04. `c5` replaced `c3` when `c3` had used its 40 pre-signed job slots (the tool now signs 200) |
| link-test peer (`c2`) | c7i.8xlarge, 20 minutes |
| disks | gp3, 6,000 IOPS, 750 MB/s (150 GB clients, 220 GB GPU instance) |
| model | qwen2.5-7b-instruct, pack `f7c6fb4f5f8f...` derived on the instance from the pinned public checkpoint (225 s), served by `deploy/runpod/pod_boot.py` unchanged at the instance's private address: TLS 1.3 on 8443, the trip lane on 8444, the client pinned to the provider CA |
| masks | plain local masks (the library's default on the standard schedule), 20 GB store (about 3,240 slots of 6.2 MB) |
| measurement | `deploy/aws/sdk_bench.py`: 64 tokens, 3 measured runs after one discarded, median (min-max), two prompts (open chat; a code edit) |
| tooling | `deploy/aws/` ([README](../../../../deploy/aws/README.md)): EC2 API + S3 only, no inbound connection, no AWS credential on any instance |

### Prices and spend

On-demand Linux prices in us-east-2 on 2026-12-01 (doit.com/compute per-instance pages, which mirror the AWS price
list; the c7i figure is 4x the listed c7i.2xlarge):

| instance | $/h |
|---|---|
| g6e.2xlarge (L40S, 8 vCPU) | 2.2421 |
| g6e.xlarge (L40S, 4 vCPU) | 1.8610 |
| g5.2xlarge (A10G) | 1.2120 |
| g6.2xlarge (L4) | 0.9776 |
| c7i.8xlarge / c7i.4xlarge | 1.4280 / 0.7140 |
| c8i.8xlarge / c8i.4xlarge | 1.4994 / 0.7497 |
| c8a.8xlarge (AMD, no AMX; not run) | 1.7243 |

Spent: **about $18** of instance time by the tool's own record (g6e.xlarge 5 h 10 min, c8i.8xlarge 2 h 18 min + 2 h 35 min, c7i.8xlarge 34 min + 7 min; EBS gp3 with provisioned throughput and S3 add well under $1). Cap for the night: $55 for this engineer.

## The link (no placement group)

`deploy/aws/net_probe.py` (plain TCP, random bytes) and iperf3, client instance to the other instance:

| pair and settings | 64-byte round trip p50 / p90 | 7B mean trip (29 KB up, 55 KB down) p50 | largest request (74 KB up) | `gate_up` reply (148 KB down) | bulk TCP, 1 connection | 4 connections |
|---|---|---|---|---|---|---|
| c7i <-> c7i, defaults | 0.51 / 0.61 ms | 0.20-0.55 ms | 0.58 ms | 0.57 ms | 4.96 Gbit/s | 12.4 Gbit/s |
| c7i <-> c7i, ENA interrupt moderation off both ends | 0.53 / 0.70 ms | 0.46-0.53 ms | 0.62 ms | 0.50 ms | 4.9 | 10.9 |
| c7i <-> c7i, + idle states held off on the client only | 0.28 / 0.41 ms | 0.15-0.28 ms | 0.28 ms | 0.33 ms | 4.97 | 11.9 |
| c7i <-> c7i, idle states held off on **both** (+ busy polling on the server) | **0.10 / 0.11 ms** | **0.15 ms** | 0.16 ms | 0.24 ms | 5.0 | 12.2 |
| c7i client <-> g6e.xlarge, defaults | 0.16 / 0.39 ms | 0.21-0.26 ms | 0.38 ms | 0.34 ms | 4.96 | 11.8 |
| c7i client <-> g6e.xlarge, idle states held off on both | 0.117 / 0.127 ms | 0.19 ms | 0.19 ms | 0.24 ms | 4.97 | 11.5 |
| c8i client `c3` <-> g6e.xlarge, idle states held off on both | **0.080 / 0.085 ms** | 0.14-0.26 ms | 0.15 ms | 0.26 ms | 4.97 | 14.9 |
| c8i client `c5` <-> the same g6e.xlarge, idle states held off on both | 0.112 / 0.124 ms | 0.19-0.20 ms | 0.24 ms | 0.26 ms | 4.96 | 12.2-14.9 |

* **CPU idle states are the round trip.** Between two idle instances a 64-byte exchange takes 0.5 ms; holding
  `/dev/cpu_dma_latency` at 0 on both (`jobs/tune.sh WHAT=cstate`: no C1E / C6) brings it to 0.10 ms. ENA interrupt
  moderation (`ethtool -C adaptive-rx off rx-usecs 0`) and socket busy polling (`net.core.busy_read/busy_poll=50`)
  added nothing measurable beyond that. In a live decode the effect is smaller, because both ends are busy: 13.35
  -> 13.90 tokens/s (lane 34.1 -> 29.3 ms per token).
* **One TCP connection carries 4.96 Gbit/s whatever the instance pair** (the per-flow limit AWS applies outside a
  cluster placement group; 12.4-14.9 Gbit/s over four connections). The account could not create a placement group
  for most of the night and the owner then decided the headline must not rely on one, so none was used. At 4.96
  Gbit/s the 84 KB of a 7B trip take about 0.07 ms on the wire (RunPod: 0.30 ms).
* The path alone costs a 7B token 113 x 0.15-0.19 ms = **17-22 ms** (RunPod: 53 ms).
* **Two instances of the same type do not get the same path.** The second c8i.8xlarge, launched into the same
  subnet two hours later, measured 0.112 ms per round trip to the same GPU instance instead of 0.080 ms; its
  runs show 25.8-26.6 ms of lane per token instead of 21.3-23.4 and 18.4-19.0 tokens/s instead of 19.7-20.8.
  Without a placement group this is luck of placement.

### The lane on this path without the model (`benchmarks/lane_token_bench.py`, c7i client, stub GPU 120 us, 162 us of client work per trip)

| provider read spin / client spin cap | round trip | bytes | lane beyond a plain exchange | trip total | tokens/s |
|---|---|---|---|---|---|
| 1000 us / 4000 us | 106 us | 75 us | 29 us | 491 us | 18.0 |
| 1000 us / 400 us | 102 us | 79 us | 25 us | 488 us | 18.1 |
| 0 / 4000 us | 120 us | 71 us | 30 us | 503 us | 17.6 |
| 0 / 400 us | 119 us | 76 us | 27 us | 504 us | 17.6 |

The lane (TLS 1.3, frames, wake-ups) adds 25-30 us to a plain TCP exchange of the same bytes. The provider's read
spin takes about 16 us off the round trip; the client's spin cap makes no difference here.

## Tokens per second

Decode tokens/s after the first token. `ms/pass` = GPU + lane + client: the provider's device time, the channel's
trip time beyond it (network both ways, TLS, frames, wake-ups), and the client's time between trips (masks,
unmasking, checks, float layers, sampling, drafting). A token costs a pass divided by the tokens per pass. `c1` =
c7i.8xlarge, `c3` = c8i.8xlarge. Idle states were held off on both machines in every run after `untuned`.

| machine / job | run | setting | prompt | tokens/s | tokens/pass | ms/pass | GPU | lane | client | device us/trip | draft ms/token | stock before -> after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c1/job-013 | untuned | off | chat | **13.35** (13.04-13.67) | 1.00 | 74.9 | 13.7 | 34.1 | 27.1 | 121 | 0.0 | 968 -> 742 |
| c1/job-013 | untuned | off | edit | **13.03** (12.31-13.44) | 1.00 | 76.8 | 13.6 | 33.0 | 30.1 | 120 | 0.0 | 968 -> 742 |
| c1/job-015 | cstate-off | off | chat | **13.90** (13.78-14.09) | 1.00 | 71.9 | 13.7 | 29.3 | 28.0 | 121 | 0.0 | 998 -> 644 |
| c1/job-015 | cstate-off | off | edit | **13.59** (13.17-13.77) | 1.00 | 73.6 | 13.7 | 30.2 | 29.6 | 121 | 0.0 | 998 -> 644 |
| c1/job-021 | new-off-spin400 | off | chat | **15.14** (14.85-15.22) | 1.00 | 66.1 | 13.4 | 25.5 | 27.0 | 118 | 0.0 | 992 -> 638 |
| c1/job-021 | new-off-spin400 | off | edit | **14.49** (14.10-14.57) | 1.00 | 69.0 | 13.3 | 26.0 | 30.7 | 118 | 0.0 | 992 -> 638 |
| c1/job-022 | new-off-spin4000 | off | chat | **15.19** (14.75-15.30) | 1.00 | 65.8 | 13.3 | 24.2 | 28.4 | 118 | 0.0 | 894 -> 540 |
| c1/job-022 | new-off-spin4000 | off | edit | **14.72** (14.32-14.85) | 1.00 | 67.9 | 13.4 | 25.1 | 29.4 | 119 | 0.0 | 894 -> 540 |
| c1/job-023 | new-off-spin4000-split4 | off | chat | **15.55** (15.22-15.64) | 1.00 | 64.3 | 13.4 | 25.1 | 25.8 | 119 | 0.0 | 924 -> 570 |
| c1/job-023 | new-off-spin4000-split4 | off | edit | **14.93** (14.34-14.94) | 1.00 | 67.0 | 13.4 | 24.6 | 28.9 | 119 | 0.0 | 924 -> 570 |
| c1/job-024 | new-off-spin4000-mask8 | off | chat | **15.39** (14.60-15.47) | 1.00 | 65.0 | 13.3 | 25.4 | 26.2 | 118 | 0.0 | 954 -> 1112 |
| c1/job-024 | new-off-spin4000-mask8 | off | edit | **14.54** (14.12-14.96) | 1.00 | 68.8 | 13.5 | 25.9 | 29.3 | 119 | 0.0 | 954 -> 1112 |
| c1/job-027 | new-off-spin4000-mask12 | off | chat | **15.60** (15.49-15.72) | 1.00 | 64.1 | 13.4 | 24.6 | 25.6 | 119 | 0.0 | 1112 -> 374 |
| c1/job-027 | new-off-spin4000-mask12 | off | edit | **13.61** (13.08-15.45) | 1.00 | 73.5 | 13.5 | 26.7 | 32.0 | 120 | 0.0 | 1112 -> 374 |
| c3/job-004 | c8i-off-spin4000 | off | chat | **17.43** (17.31-17.51) | 1.00 | 57.4 | 13.4 | 21.8 | 22.1 | 119 | 0.0 | 968 -> 614 |
| c3/job-004 | c8i-off-spin4000 | off | edit | **16.87** (16.50-17.24) | 1.00 | 59.3 | 13.2 | 22.1 | 24.2 | 117 | 0.0 | 968 -> 614 |
| c3/job-006 | c8i-off-mask12 | off | chat | **17.75** (17.51-18.01) | 1.00 | 56.3 | 13.3 | 22.4 | 21.5 | 117 | 0.0 | 998 -> 388 |
| c3/job-006 | c8i-off-mask12 | off | edit | **17.58** (17.03-17.90) | 1.00 | 56.9 | 13.3 | 21.3 | 22.3 | 117 | 0.0 | 998 -> 388 |
| c3/job-007 | c8i-sweep | off | chat | **16.83** (16.76-17.16) | 1.00 | 59.4 | 13.2 | 22.1 | 24.0 | 117 | 0.0 | 900 -> 1570 |
| c3/job-007 | c8i-sweep | off | edit | **16.06** (15.30-16.12) | 1.00 | 62.3 | 13.5 | 23.7 | 25.9 | 119 | 0.0 | 900 -> 1570 |
| c3/job-007 | c8i-sweep | draft_head, rows 2 | chat | **11.51** (11.09-11.58) | 1.24 | 107.3 | 16.7 | 30.6 | 59.6 | 148 | 1.8 | 1826 -> 1344 |
| c3/job-007 | c8i-sweep | draft_head, rows 2 | edit | **16.09** (15.77-16.51) | 1.75 | 108.7 | 16.8 | 31.0 | 59.3 | 148 | 1.6 | 1826 -> 1344 |
| c3/job-007 | c8i-sweep | draft_head, rows 3 | chat | **9.22** (9.09-9.24) | 1.29 | 139.4 | 18.3 | 40.0 | 81.3 | 162 | 2.7 | 2624 -> 2026 |
| c3/job-007 | c8i-sweep | draft_head, rows 3 | edit | **16.09** (15.64-16.10) | 2.25 | 139.8 | 18.4 | 41.9 | 79.7 | 163 | 2.8 | 2624 -> 2026 |
| c3/job-007 | c8i-sweep | draft, rows 2 | chat | **12.54** (11.94-13.32) | 1.70 | 135.8 | 16.8 | 33.6 | 85.5 | 148 | 29.6 | 2026 -> 1672 |
| c3/job-007 | c8i-sweep | draft, rows 2 | edit | **13.19** (13.16-13.55) | 1.97 | 149.2 | 16.8 | 32.1 | 99.5 | 149 | 34.6 | 2026 -> 1672 |
| c3/job-007 | c8i-sweep | draft, rows 3 | chat | **11.54** (11.07-11.95) | 2.33 | 202.3 | 18.4 | 40.8 | 143.2 | 162 | 56.5 | 2696 -> 3122 |
| c3/job-007 | c8i-sweep | draft, rows 3 | edit | **13.61** (13.35-13.95) | 3.00 | 220.4 | 18.4 | 39.4 | 162.8 | 163 | 61.3 | 2696 -> 3122 |
| c3/job-007 | c8i-sweep | engine, rows 2 | chat | **9.21** (9.16-9.81) | 1.24 | 134.1 | 16.8 | 33.2 | 84.0 | 149 | 1.5 | 3122 -> 3152 |
| c3/job-007 | c8i-sweep | engine, rows 2 | edit | **13.27** (13.12-13.97) | 1.75 | 131.9 | 16.9 | 34.3 | 78.6 | 150 | 1.4 | 3122 -> 3152 |
| c3/job-007 | c8i-sweep | engine, rows 3 | chat | **8.13** (7.86-8.36) | 1.34 | 164.8 | 18.4 | 42.1 | 102.3 | 163 | 2.3 | 3152 -> 3194 |
| c3/job-007 | c8i-sweep | engine, rows 3 | edit | **14.30** (13.79-14.56) | 2.42 | 169.4 | 18.5 | 45.2 | 105.4 | 164 | 2.4 | 3152 -> 3194 |
| c3/job-007 | c8i-sweep | engine, rows 4 | chat | **7.20** (7.00-7.25) | 1.47 | 203.4 | 19.6 | 54.0 | 130.8 | 174 | 3.1 | 3194 -> 2648 |
| c3/job-007 | c8i-sweep | engine, rows 4 | edit | **16.08** (15.57-16.32) | 3.15 | 195.9 | 19.6 | 52.5 | 123.8 | 173 | 3.3 | 3194 -> 2648 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 2 | chat | **10.77** (10.38-11.65) | 1.70 | 158.1 | 16.9 | 33.2 | 109.0 | 149 | 34.5 | 2648 -> 3190 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 2 | edit | **11.16** (11.02-11.37) | 1.97 | 176.4 | 17.0 | 32.8 | 126.3 | 150 | 36.7 | 2648 -> 3190 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 3 | chat | **10.18** (9.92-10.22) | 2.25 | 221.0 | 18.5 | 42.6 | 160.9 | 163 | 60.3 | 3190 -> 3104 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 3 | edit | **12.61** (12.13-12.62) | 3.00 | 237.9 | 18.4 | 41.9 | 178.9 | 162 | 66.0 | 3190 -> 3104 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 4 | chat | **9.39** (9.14-9.76) | 2.74 | 291.8 | 19.6 | 49.8 | 221.5 | 174 | 86.8 | 3104 -> 3070 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 4 | edit | **11.37** (11.36-11.58) | 3.71 | 325.9 | 19.7 | 51.0 | 254.5 | 174 | 92.9 | 3104 -> 3070 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 6 | chat | **7.97** (7.95-8.29) | 3.15 | 395.1 | 22.5 | 68.6 | 304.0 | 199 | 140.6 | 3070 -> 3148 |
| c3/job-007 | c8i-sweep | engine + draft model, rows 6 | edit | **13.42** (13.11-13.51) | 5.73 | 426.8 | 22.5 | 70.1 | 334.2 | 199 | 148.8 | 3070 -> 3148 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 2 | chat | **10.75** (10.54-11.98) | 1.47 | 136.3 | 16.9 | 32.9 | 83.9 | 150 | 2.5 | 3148 -> 3178 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 2 | edit | **12.89** (12.52-14.19) | 1.91 | 148.2 | 16.9 | 33.8 | 97.4 | 149 | 7.8 | 3148 -> 3178 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 3 | chat | **10.27** (9.76-10.39) | 1.75 | 170.4 | 18.5 | 43.3 | 108.2 | 164 | 4.4 | 3178 -> 2708 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 3 | edit | **14.53** (14.34-14.79) | 2.74 | 188.5 | 18.5 | 44.2 | 125.9 | 163 | 10.1 | 3178 -> 2708 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 4 | chat | **9.16** (9.12-9.20) | 1.85 | 202.2 | 19.7 | 51.8 | 130.4 | 174 | 4.4 | 3092 -> 2674 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 4 | edit | **16.39** (15.87-16.39) | 3.71 | 226.1 | 19.7 | 54.4 | 152.9 | 174 | 10.4 | 3092 -> 2674 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 6 | chat | **8.49** (8.46-8.81) | 2.25 | 265.2 | 22.5 | 67.7 | 170.3 | 199 | 6.5 | 3058 -> 2240 |
| c3/job-008 | c8i-sweep-ahead | engine + draft model, rows 6 | edit | **16.00** (15.13-17.47) | 4.85 | 303.0 | 22.6 | 74.5 | 205.9 | 200 | 10.9 | 3058 -> 2240 |
| c3/job-011 | c8i-off-mask1 | off | chat | **18.24** (17.41-18.71) | 1.00 | 54.8 | 13.4 | 22.1 | 19.3 | 118 | 0.0 | 3232 -> 1854 |
| c3/job-011 | c8i-off-mask1 | off | edit | **17.97** (17.69-18.04) | 1.00 | 55.6 | 13.2 | 21.3 | 21.4 | 117 | 0.0 | 3232 -> 1854 |
| c3/job-012 | c8i-off-mask4 | off | chat | **18.06** (17.33-18.13) | 1.00 | 55.4 | 13.3 | 21.4 | 20.6 | 118 | 0.0 | 1854 -> 1372 |
| c3/job-012 | c8i-off-mask4 | off | edit | **16.75** (16.38-16.88) | 1.00 | 59.7 | 13.3 | 22.1 | 24.3 | 118 | 0.0 | 1854 -> 1372 |
| c3/job-014 | c8i-off-tmpfs-mask12 | off | chat | **16.47** (15.49-16.54) | 1.00 | 60.7 | 13.2 | 22.9 | 25.3 | 117 | 0.0 | 1372 -> 2170 |
| c3/job-014 | c8i-off-tmpfs-mask12 | off | edit | **15.39** (15.22-16.00) | 1.00 | 65.0 | 13.3 | 24.5 | 27.3 | 118 | 0.0 | 1372 -> 2170 |
| c3/job-015 | c8i-off-tmpfs-mask1 | off | chat | **17.94** (17.89-18.46) | 1.00 | 55.7 | 13.3 | 22.2 | 20.2 | 118 | 0.0 | 2170 -> 792 |
| c3/job-015 | c8i-off-tmpfs-mask1 | off | edit | **17.57** (17.01-17.66) | 1.00 | 56.9 | 13.4 | 22.4 | 22.1 | 119 | 0.0 | 2170 -> 792 |
| c3/job-023 | prefetch-off-mask2 | off | chat | **18.97** (18.63-19.94) | 1.00 | 52.7 | 8.8 | 24.6 | 19.4 | 78 | 0.0 | 992 -> 254 |
| c3/job-023 | prefetch-off-mask2 | off | edit | **18.74** (17.14-18.92) | 1.00 | 53.4 | 8.8 | 22.7 | 21.9 | 78 | 0.0 | 992 -> 254 |
| c3/job-028 | prefetch-off-mask12 | off | chat | **19.02** (18.78-19.19) | 1.00 | 52.6 | 8.7 | 23.2 | 20.7 | 77 | 0.0 | 2814 -> 2076 |
| c3/job-028 | prefetch-off-mask12 | off | edit | **18.50** (17.93-19.38) | 1.00 | 54.0 | 8.7 | 21.9 | 22.3 | 77 | 0.0 | 2814 -> 2076 |
| c3/job-031 | b5-sweep | off | chat | **17.89** (17.66-18.22) | 1.00 | 55.9 | 8.8 | 22.8 | 23.3 | 78 | 0.0 | 2076 -> 2234 |
| c3/job-031 | b5-sweep | off | edit | **17.06** (16.77-18.01) | 1.00 | 58.6 | 8.8 | 23.8 | 26.0 | 78 | 0.0 | 2076 -> 2234 |
| c3/job-031 | b5-sweep | draft_head, rows 2 | chat | **12.83** (12.64-12.96) | 1.24 | 96.3 | 12.9 | 33.2 | 49.6 | 114 | 2.0 | 2234 -> 2904 |
| c3/job-031 | b5-sweep | draft_head, rows 2 | edit | **18.29** (17.88-18.37) | 1.75 | 95.7 | 12.9 | 32.7 | 51.5 | 114 | 2.2 | 2234 -> 2904 |
| c3/job-031 | b5-sweep | draft_head, rows 3 | chat | **10.57** (10.03-10.57) | 1.29 | 121.7 | 14.4 | 41.6 | 66.1 | 128 | 3.6 | 2904 -> 3202 |
| c3/job-031 | b5-sweep | draft_head, rows 3 | edit | **18.34** (18.03-18.83) | 2.25 | 122.7 | 14.4 | 39.9 | 68.4 | 128 | 3.0 | 2904 -> 3202 |
| c3/job-031 | b5-sweep | draft_head, rows 4 | chat | **8.59** (8.40-8.95) | 1.31 | 152.8 | 15.6 | 48.6 | 88.8 | 138 | 4.0 | 3202 -> 3040 |
| c3/job-031 | b5-sweep | draft_head, rows 4 | edit | **17.38** (17.01-18.14) | 2.62 | 151.0 | 15.7 | 50.6 | 84.7 | 139 | 3.8 | 3202 -> 3040 |
| c3/job-031 | b5-sweep | engine, rows 2 | chat | **12.88** (12.82-12.91) | 1.24 | 95.9 | 12.8 | 33.3 | 50.1 | 113 | 1.9 | 3040 -> 3198 |
| c3/job-031 | b5-sweep | engine, rows 2 | edit | **17.70** (16.29-18.21) | 1.75 | 98.8 | 12.9 | 31.8 | 53.5 | 114 | 1.6 | 3040 -> 3198 |
| c3/job-031 | b5-sweep | engine, rows 3 | chat | **11.42** (11.30-11.84) | 1.34 | 117.3 | 14.4 | 41.1 | 61.3 | 127 | 2.5 | 3198 -> 2088 |
| c3/job-031 | b5-sweep | engine, rows 3 | edit | **20.38** (19.70-21.49) | 2.42 | 118.9 | 14.3 | 40.6 | 64.0 | 127 | 2.4 | 3198 -> 2088 |
| c3/job-031 | b5-sweep | engine, rows 4 | chat | **10.18** (10.17-10.58) | 1.47 | 143.9 | 15.6 | 50.3 | 77.7 | 138 | 3.2 | 3112 -> 2054 |
| c3/job-031 | b5-sweep | engine, rows 4 | edit | **21.09** (19.94-22.03) | 3.15 | 149.4 | 15.6 | 48.3 | 83.4 | 138 | 3.3 | 3112 -> 2054 |
| c3/job-035 | b6-sweep | off | chat | **20.02** (19.06-20.10) | 1.00 | 49.9 | 8.7 | 23.4 | 18.5 | 77 | 0.0 | 2054 -> 1188 |
| c3/job-035 | b6-sweep | off | edit | **19.11** (18.50-19.51) | 1.00 | 52.3 | 8.9 | 22.0 | 20.7 | 79 | 0.0 | 2054 -> 1188 |
| c3/job-035 | b6-sweep | draft_head, rows 2 | chat | **13.73** (12.74-13.99) | 1.24 | 90.0 | 12.8 | 32.9 | 43.7 | 114 | 2.1 | 1828 -> 2754 |
| c3/job-035 | b6-sweep | draft_head, rows 2 | edit | **19.66** (18.72-20.53) | 1.75 | 89.0 | 12.9 | 31.0 | 45.1 | 114 | 2.0 | 1828 -> 2754 |
| c3/job-035 | b6-sweep | draft_head, rows 3 | chat | **11.32** (10.73-11.39) | 1.29 | 113.5 | 14.2 | 41.6 | 58.0 | 126 | 3.5 | 2754 -> 3180 |
| c3/job-035 | b6-sweep | draft_head, rows 3 | edit | **18.49** (18.20-19.79) | 2.25 | 121.7 | 14.3 | 40.7 | 66.7 | 127 | 3.6 | 2754 -> 3180 |
| c3/job-035 | b6-sweep | draft_head, rows 4 | chat | **9.76** (9.45-9.90) | 1.31 | 134.5 | 15.5 | 47.7 | 71.1 | 137 | 3.5 | 3180 -> 1866 |
| c3/job-035 | b6-sweep | draft_head, rows 4 | edit | **18.43** (18.28-18.72) | 2.62 | 142.4 | 15.4 | 47.1 | 79.5 | 136 | 3.8 | 3180 -> 1866 |
| c3/job-035 | b6-sweep | engine, rows 2 | chat | **13.77** (13.35-14.22) | 1.24 | 89.7 | 12.8 | 33.1 | 43.8 | 113 | 1.9 | 1866 -> 2280 |
| c3/job-035 | b6-sweep | engine, rows 2 | edit | **19.33** (18.43-19.56) | 1.75 | 90.5 | 12.9 | 31.4 | 46.2 | 114 | 1.8 | 1866 -> 2280 |
| c3/job-035 | b6-sweep | engine, rows 3 | chat | **12.28** (11.19-12.30) | 1.34 | 109.1 | 14.2 | 41.2 | 54.5 | 126 | 2.6 | 2664 -> 1682 |
| c3/job-035 | b6-sweep | engine, rows 3 | edit | **21.58** (21.01-21.67) | 2.42 | 112.3 | 14.3 | 42.7 | 55.0 | 127 | 2.6 | 2664 -> 1682 |
| c3/job-035 | b6-sweep | engine, rows 4 | chat | **10.68** (10.51-10.75) | 1.47 | 137.2 | 15.5 | 47.9 | 73.1 | 138 | 3.2 | 3090 -> 2032 |
| c3/job-035 | b6-sweep | engine, rows 4 | edit | **23.56** (23.34-23.71) | 3.15 | 133.7 | 15.5 | 47.1 | 70.9 | 137 | 3.0 | 3090 -> 2032 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 2 | chat | **16.39** (15.76-16.68) | 1.47 | 89.4 | 12.9 | 31.3 | 45.4 | 114 | 3.8 | 2032 -> 2446 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 2 | edit | **17.99** (17.13-18.58) | 1.91 | 106.1 | 12.8 | 30.9 | 62.5 | 113 | 9.1 | 2032 -> 2446 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 3 | chat | **14.08** (13.57-15.07) | 1.75 | 124.3 | 14.4 | 39.4 | 69.1 | 127 | 5.6 | 2702 -> 3128 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 3 | edit | **20.48** (18.29-20.55) | 2.74 | 133.7 | 14.2 | 39.5 | 79.9 | 126 | 11.9 | 2702 -> 3128 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 4 | chat | **13.35** (12.98-13.39) | 1.85 | 138.8 | 15.3 | 47.9 | 75.8 | 136 | 6.0 | 3256 -> 1942 |
| c3/job-036 | b6-sweep-ahead | engine + draft model, rows 4 | edit | **21.56** (21.29-22.56) | 3.71 | 171.9 | 15.5 | 48.1 | 106.8 | 137 | 11.9 | 3256 -> 1942 |
| c3/job-037 | b6-omp1 | off | chat | **20.77** (20.63-21.00) | 1.00 | 48.1 | 8.7 | 21.3 | 18.2 | 77 | 0.0 | 1942 -> 1076 |
| c3/job-037 | b6-omp1 | off | edit | **18.71** (18.43-19.43) | 1.00 | 53.5 | 8.8 | 22.6 | 21.2 | 78 | 0.0 | 1942 -> 1076 |
| c3/job-037 | b6-omp1 | draft_head, rows 2 | chat | **14.74** (13.71-14.96) | 1.24 | 83.8 | 12.8 | 31.3 | 40.5 | 113 | 2.2 | 1844 -> 1106 |
| c3/job-037 | b6-omp1 | draft_head, rows 2 | edit | **20.49** (20.38-20.70) | 1.75 | 85.4 | 12.8 | 31.7 | 41.4 | 113 | 2.2 | 1844 -> 1106 |
| c3/job-037 | b6-omp1 | engine, rows 3 | chat | **11.88** (11.68-12.33) | 1.34 | 112.9 | 14.2 | 40.7 | 56.8 | 126 | 4.3 | 2642 -> 3068 |
| c3/job-037 | b6-omp1 | engine, rows 3 | edit | **20.42** (20.33-21.47) | 2.42 | 118.7 | 14.3 | 39.2 | 64.9 | 127 | 4.1 | 2642 -> 3068 |
| c3/job-039 | b6-wide | off | chat | **19.70** (18.69-19.95) | 1.00 | 50.8 | 8.9 | 21.7 | 20.5 | 79 | 0.0 | 3196 -> 3226 |
| c3/job-039 | b6-wide | off | edit | **18.39** (17.45-19.52) | 1.00 | 54.4 | 8.7 | 22.3 | 23.4 | 77 | 0.0 | 3196 -> 3226 |
| c3/job-039 | b6-wide | engine, rows 6 | chat | **8.49** (7.87-8.62) | 1.57 | 185.6 | 18.2 | 67.3 | 100.5 | 161 | 5.6 | 3226 -> 3176 |
| c3/job-039 | b6-wide | engine, rows 6 | edit | **19.25** (18.91-19.50) | 3.71 | 192.5 | 19.2 | 72.8 | 98.7 | 170 | 5.4 | 3226 -> 3176 |
| c3/job-039 | b6-wide | engine, rows 8 | chat | **5.92** (5.63-6.14) | 1.62 | 272.8 | 21.9 | 94.2 | 156.6 | 194 | 6.8 | 3176 -> 3014 |
| c3/job-039 | b6-wide | engine, rows 8 | edit | **15.69** (15.11-16.12) | 4.50 | 286.8 | 22.2 | 93.1 | 172.0 | 197 | 6.2 | 3176 -> 3014 |
| c3/job-040 | b6-wide-ahead | engine + draft model, rows 6 | chat | **11.10** (11.00-12.22) | 2.25 | 202.7 | 18.6 | 72.2 | 111.6 | 165 | 7.4 | 3014 -> 1172 |
| c3/job-040 | b6-wide-ahead | engine + draft model, rows 6 | edit | **21.03** (19.84-21.05) | 4.85 | 230.4 | 18.1 | 70.6 | 141.9 | 160 | 12.8 | 3014 -> 1172 |
| c5/job-003 | b7-sweep | off | chat | **18.99** (18.78-19.15) | 1.00 | 52.7 | 8.5 | 26.6 | 17.7 | 75 | 0.0 | 968 -> 358 |
| c5/job-003 | b7-sweep | off | edit | **17.51** (17.50-17.64) | 1.00 | 57.1 | 8.4 | 28.4 | 20.2 | 74 | 0.0 | 968 -> 358 |
| c5/job-003 | b7-sweep | draft_head, rows 2 | chat | **14.41** (13.79-14.91) | 1.24 | 85.8 | 10.8 | 35.7 | 39.4 | 96 | 1.6 | 1766 -> 1028 |
| c5/job-003 | b7-sweep | draft_head, rows 2 | edit | **19.44** (19.38-19.91) | 1.75 | 90.0 | 10.9 | 35.9 | 43.4 | 96 | 1.8 | 1766 -> 1028 |
| c5/job-003 | b7-sweep | engine, rows 2 | chat | **14.61** (14.09-14.70) | 1.24 | 84.5 | 11.0 | 34.5 | 39.0 | 97 | 1.4 | 1796 -> 1058 |
| c5/job-003 | b7-sweep | engine, rows 2 | edit | **19.58** (19.27-20.11) | 1.75 | 89.4 | 11.1 | 34.6 | 43.8 | 98 | 1.5 | 1796 -> 1058 |
| c5/job-003 | b7-sweep | engine, rows 3 | chat | **12.13** (11.82-12.55) | 1.34 | 110.5 | 12.3 | 44.4 | 53.7 | 109 | 2.5 | 2722 -> 1740 |
| c5/job-003 | b7-sweep | engine, rows 3 | edit | **22.41** (20.89-22.57) | 2.42 | 108.1 | 12.3 | 43.0 | 54.0 | 109 | 2.4 | 2722 -> 1740 |
| c5/job-003 | b7-sweep | engine, rows 4 | chat | **11.22** (10.40-11.73) | 1.47 | 130.6 | 14.1 | 51.4 | 66.7 | 125 | 2.5 | 3020 -> 3242 |
| c5/job-003 | b7-sweep | engine, rows 4 | edit | **20.87** (20.22-21.88) | 3.15 | 150.9 | 14.0 | 52.7 | 83.8 | 124 | 3.7 | 3020 -> 3242 |
| c5/job-012 
| c5/job-012 
| c5/job-012 | b7-ahead-pinned | off | chat | **18.40** (17.70-18.59) | 1.00 | 54.3 | 8.4 | 25.8 | 20.4 | 75 | 0.0 | 3178 -> 3208 |
| c5/job-012 | b7-ahead-pinned | off | edit | **17.56** (17.03-17.79) | 1.00 | 56.9 | 8.4 | 26.0 | 22.4 | 74 | 0.0 | 3178 -> 3208 |
| c5/job-012 | b7-ahead-pinned | engine + draft model, rows 2 | chat | **16.07** (15.47-16.83) | 1.47 | 91.2 | 11.0 | 34.3 | 43.9 | 98 | 4.6 | 3208 -> 2214 |
| c5/job-012 | b7-ahead-pinned | engine + draft model, rows 2 | edit | **18.68** (17.80-19.60) | 1.91 | 102.2 | 11.1 | 34.0 | 57.2 | 98 | 10.8 | 3208 -> 2214 |
| c5/job-012 | b7-ahead-pinned | engine + draft model, rows 3 | chat | **14.90** (14.52-14.97) | 1.75 | 117.5 | 12.3 | 42.5 | 62.1 | 109 | 11.2 | 2726 -> 1744 |
| c5/job-012 | b7-ahead-pinned | engine + draft model, rows 3 | edit | **19.20** (18.62-20.16) | 2.74 | 142.7 | 12.4 | 43.7 | 86.3 | 110 | 15.3 | 2726 -> 1744 |
| c5/job-021 | b7-ahead-pinned | engine + draft model, rows 4 | chat | **12.20** (11.88-12.59) | 1.85 | 151.9 | 14.2 | 53.3 | 84.2 | 125 | 15.6 | 3024 -> 1966 |
| c5/job-021 | b7-ahead-pinned | engine + draft model, rows 4 | edit | **20.54** (20.34-21.53) | 3.71 | 180.4 | 14.2 | 53.4 | 112.5 | 126 | 16.7 | 3024 -> 1966 |
| c5/job-021 | b8-stripes-off | off | chat | **18.87** (18.09-19.01) | 1.00 | 53.0 | 8.1 | 27.2 | 17.8 | 71 | 0.0 | 992 -> 382 |
| c5/job-021 | b8-stripes-off | off | edit | **18.25** (17.87-19.01) | 1.00 | 54.8 | 8.3 | 26.1 | 20.5 | 74 | 0.0 | 992 -> 382 |
| c5/job-021 | b8-stripes-off | engine, rows 3 | chat | **12.22** (11.99-12.26) | 1.34 | 109.7 | 12.7 | 43.5 | 53.8 | 112 | 2.5 | 2686 -> 1704 |
| c5/job-021 | b8-stripes-off | engine, rows 3 | edit | **21.16** (21.04-21.72) | 2.42 | 114.5 | 12.8 | 44.0 | 57.8 | 113 | 2.4 | 2686 -> 1704 |
| c5/job-033 | b8-stripes-off | engine, rows 4 | chat | **10.75** (10.35-11.05) | 1.47 | 136.3 | 14.2 | 51.6 | 70.2 | 126 | 3.1 | 3112 -> 1926 |
| c5/job-035 | b8-stripes-off | engine, rows 4 | edit | **21.94** (21.74-23.05) | 3.15 | 143.6 | 14.4 | 51.6 | 77.5 | 127 | 3.1 | 3112 -> 1926 |
| c5/job-035 | 32b-off | off | chat | **5.17** (4.76-5.29) | 1.00 | 193.6 | 40.6 | 70.4 | 79.1 | 158 | 0.0 | 456 -> 360 |
| c5/job-035 | b9-final | off | chat | **18.71** (17.99-19.19) | 1.00 | 53.5 | 8.3 | 27.1 | 18.7 | 74 | 0.0 | 992 -> 382 |
| c5/job-035 | b9-final | off | edit | **18.70** (18.45-18.87) | 1.00 | 53.5 | 8.4 | 25.2 | 20.2 | 74 | 0.0 | 992 -> 382 |
| c5/job-035 | b9-final | engine, rows 2 | chat | **13.29** (12.63-13.54) | 1.24 | 92.9 | 10.8 | 33.8 | 49.6 | 96 | 1.5 | 1790 -> 1564 |
| c5/job-035 | b9-final | engine, rows 2 | edit | **19.18** (18.70-20.18) | 1.75 | 91.3 | 11.1 | 35.9 | 46.1 | 98 | 1.4 | 1790 -> 1564 |
| c5/job-035 | b9-final | engine, rows 3 | chat | **11.09** (10.61-11.70) | 1.34 | 120.9 | 12.4 | 42.5 | 65.5 | 110 | 2.5 | 2716 -> 2374 |
| c5/job-035 | b9-final | engine, rows 3 | edit | **19.50** (19.43-20.94) | 2.42 | 124.3 | 12.4 | 42.5 | 69.0 | 110 | 2.7 | 2716 -> 2374 |
| c5/job-036 | b9-final | engine, rows 4 | chat | **8.45** (8.40-8.47) | 1.47 | 173.5 | 14.2 | 52.0 | 108.1 | 125 | 3.4 | 3014 -> 2852 |
| c5/job-036 | b9-final | engine, rows 4 | edit | **17.60** (17.02-18.44) | 3.15 | 178.9 | 14.1 | 52.1 | 113.8 | 125 | 3.5 | 3014 -> 2852 |
| c5/job-036 | b9-final-gap0 | off | chat | **14.89** (14.78-14.90) | 1.00 | 67.2 | 8.5 | 26.0 | 32.7 | 75 | 0.0 | 2852 -> 2754 |
| c5/job-036 | b9-final-gap0 | off | edit | **13.83** (13.57-14.27) | 1.00 | 72.3 | 8.5 | 26.4 | 36.8 | 75 | 0.0 | 2852 -> 2754 |
| c5/job-038 | b9-final-gap0 | engine, rows 3 | chat | **11.22** (11.11-11.31) | 1.34 | 119.5 | 12.6 | 43.3 | 63.5 | 112 | 2.7 | 2754 -> 2284 |
| c5/job-038 | b9-final-gap0 | engine, rows 3 | edit | **20.27** (19.67-21.47) | 2.42 | 119.5 | 12.5 | 42.2 | 64.9 | 111 | 2.4 | 2754 -> 2284 |
| c5/job-038 | b10-final | off | chat | **13.59** (13.06-14.67) | 1.00 | 73.6 | 8.2 | 27.9 | 37.5 | 72 | 0.0 | 2284 -> 3082 |
| c5/job-038 | b10-final | off | edit | **15.27** (13.73-15.42) | 1.00 | 65.5 | 8.3 | 25.0 | 32.4 | 74 | 0.0 | 2284 -> 3082 |
| c5/job-038 | b10-final | engine, rows 2 | chat | **12.79** (12.26-14.58) | 1.24 | 96.6 | 10.9 | 34.4 | 51.4 | 96 | 1.3 | 3082 -> 3240 |
| c5/job-038 | b10-final | engine, rows 2 | edit | **17.34** (16.77-18.90) | 1.75 | 101.0 | 10.8 | 31.2 | 59.0 | 96 | 0.9 | 3082 -> 3240 |
| c5/job-038 | b10-final | engine, rows 3 | chat | **11.35** (11.29-11.80) | 1.34 | 118.1 | 12.6 | 42.6 | 62.3 | 111 | 2.5 | 3240 -> 2642 |
| c5/job-038 | b10-final | engine, rows 3 | edit | **19.04** (18.45-21.03) | 2.42 | 127.2 | 12.6 | 43.3 | 71.3 | 112 | 2.6 | 3240 -> 2642 |
| c5/job-042 | b10-final | engine, rows 4 | chat | **8.51** (8.19-8.66) | 1.47 | 172.1 | 14.3 | 51.6 | 104.5 | 126 | 3.3 | 3026 -> 2992 |
| c5/job-042 | b10-final | engine, rows 4 | edit | **17.54** (16.52-17.59) | 3.15 | 179.6 | 14.2 | 52.5 | 114.7 | 126 | 3.2 | 3026 -> 2992 |
| c5/job-042 | b8-recheck | off | chat | **14.54** (13.86-14.84) | 1.00 | 68.8 | 8.3 | 27.3 | 32.9 | 74 | 0.0 | 2992 -> 2894 |
| c5/job-042 | b8-recheck | off | edit | **13.54** (13.42-13.72) | 1.00 | 73.9 | 8.3 | 32.3 | 33.2 | 73 | 0.0 | 2992 -> 2894 |
| c5/job-042 | b8-recheck | engine, rows 3 | chat | **11.67** (10.92-11.71) | 1.34 | 114.9 | 12.6 | 43.2 | 59.0 | 112 | 2.5 | 2894 -> 2296 |
| c5/job-042 | b8-recheck | engine, rows 3 | edit | **19.37** (18.97-20.68) | 2.42 | 125.1 | 12.5 | 44.7 | 67.2 | 111 | 2.5 | 2894 -> 2296 |
| c5/job-047 | b8-recheck | engine, rows 4 | chat | **9.29** (9.14-9.37) | 1.47 | 157.8 | 14.2 | 51.4 | 92.1 | 126 | 3.1 | 3064 -> 3158 |
| c5/job-047 | b8-recheck | engine, rows 4 | edit | **22.74** (22.60-22.97) | 3.15 | 138.5 | 14.2 | 51.5 | 73.0 | 126 | 2.7 | 3064 -> 3158 |
| c5/job-047 | b10-clean | off | chat | **18.65** (17.46-18.66) | 1.00 | 53.6 | 8.4 | 26.1 | 19.4 | 74 | 0.0 | 968 -> 1510 |
| c5/job-047 | b10-clean | off | edit | **16.83** (16.49-17.98) | 1.00 | 59.4 | 8.3 | 28.8 | 22.3 | 74 | 0.0 | 968 -> 1510 |
| c5/job-047 | b10-clean | engine, rows 2 | chat | **15.38** (14.45-15.54) | 1.24 | 80.3 | 10.9 | 35.3 | 35.4 | 96 | 1.5 | 1766 -> 900 |
| c5/job-047 | b10-clean | engine, rows 2 | edit | **21.00** (19.27-21.16) | 1.75 | 83.3 | 10.9 | 32.3 | 40.2 | 96 | 1.4 | 1766 -> 900 |
| c5/job-047 | b10-clean | engine, rows 3 | chat | **13.10** (12.11-13.21) | 1.34 | 102.4 | 12.6 | 43.1 | 48.2 | 112 | 2.4 | 2692 -> 1710 |
| c5/job-047 | b10-clean | engine, rows 3 | edit | **22.99** (21.46-23.23) | 2.42 | 105.4 | 12.6 | 43.6 | 49.8 | 112 | 2.6 | 2692 -> 1710 |
| c5/job-048 | b10-clean | engine, rows 4 | chat | **11.03** (10.98-11.18) | 1.47 | 132.8 | 14.0 | 50.4 | 68.2 | 124 | 3.0 | 3118 -> 1932 |
| c5/job-048 | b10-clean | engine, rows 4 | edit | **22.42** (21.33-22.93) | 3.15 | 140.5 | 14.2 | 52.3 | 74.5 | 126 | 3.1 | 3118 -> 1932 |
| c5/job-048 | b10-clean-gap0 | off | chat | **18.05** (18.01-18.48) | 1.00 | 55.4 | 8.2 | 25.8 | 20.9 | 72 | 0.0 | 1932 -> 2218 |
| c5/job-048 | b10-clean-gap0 | off | edit | **16.56** (16.47-17.28) | 1.00 | 60.4 | 8.4 | 28.0 | 22.6 | 75 | 0.0 | 1932 -> 2218 |

Run names: `new-*` = bundle 2 (first lane speed-ups) with the provider's read spin 1000 us; `spin400/4000` = the
client's `PGW_LANE_SPIN_AUTO_US`; `split4` = `PGW_TRIP_SPLIT=4` (the lane agent later measured it as harmful: not
used again); `maskN` = N mask-factory threads; `tmpfs` = the client cache and mask store on `/dev/shm`; `c8i-sweep*`
= bundle 2 with 12 factory threads; `*-ahead` = `PGW_ENGINE_DRAFT_AHEAD=1`; `prefetch-*` = bundle 4 with
`PGW_SERVICE_LANE_PREFETCH=1` on the provider; `b5-*` = bundle 5 (engine / tree passes on the native driver, the
multi-row unmask fix) against the same provider; `b6-*` = bundle 6 (native noise monitor, AVX-512 kernels); `omp1` =
`OMP_NUM_THREADS=1` in the client; `b7-*` (client `c5`) = bundle 7 with the provider's zero copy; `pinned` =
`PGW_DRAFT_CPUS=28-31`; `fused-*` = the `-fast` variant (its channel counters are zero: GPU / lane / client columns are
not a split there); `b8-stripes-off` = bundle 8 (striping available, not used); `32b-off` = Qwen2.5-32B; `b9-final*` and
`b10-final`, `b8-recheck` = the runs on a client whose cache no longer fitted its memory (see the page-cache finding);
`b10-clean*` = the last bundle on a wiped client cache; `gap0` = `PGW_SPEC_GAP_PREPARE=0`. Rows named `off` inside a
sweep are that process's own reference. The `sdk` rows of `c3/job-009`, `c3/job-018`, `c3/job-027` and `c5/job-010` are the
800-token profile streams (py-spy attached).

## Where a token's time goes (speculation off, c8i client)

| part | per trip | per token | bundle 2 (18.24 tok/s) | how it is known |
|---|---|---|---|---|
| GPU (provider `compute_us`) | 0.078 ms | **8.8 ms** | 13.4 ms (0.118 ms) | the provider's counter in every reply |
| network round trip | 0.080 ms | 9.0 ms | 9.0 ms | `net_probe` 64-byte exchange |
| the trip's bytes on the wire | 0.06-0.10 ms | 7-11 ms | 7-11 ms | `net_probe` mean-trip exchange minus the round trip; `lane_token_bench` 71-79 us |
| lane beyond a plain exchange (TLS, frames, wake-ups) | 0.03-0.06 ms | 4-7 ms | 2-6 ms | channel trip time minus GPU minus the two rows above |
| client between trips | 0.172 ms | **19.4 ms** | 19.3 ms | wall time minus the channel's trip time |
| **total** | **0.466 ms** | **52.7 ms** | 54.8 ms | 18.97 tokens/s |

The prefetch took 4.6 ms per token off the GPU, but the channel's time beyond the GPU rose by about 2.5 ms (24.6
against 22.1 ms), so the token gained 2.1 ms. (The provider engineer measured the provider's own share of the
lane as unchanged; the client-side lane figure moves by 2-3 ms between provider starts with nothing changed.)
Bundle 6 then cut the client's share: **20.02 tokens/s = 49.9 ms = GPU 8.7 + lane 23.4 + client 18.5**.

**What 20 and 25 tokens/s need on this pair** (113 trips, one row):

| target | per token | per trip | GPU + lane today | left for the client | client today |
|---|---|---|---|---|---|
| 20 tokens/s | 50 ms | 0.44 ms | 8.8 + 23-24.6 = 32-33 ms | 17-18 ms | 19.4-20.7 ms |
| 25 tokens/s | 40 ms | 0.35 ms | 32-33 ms | 7-8 ms | 19.4-20.7 ms |

20 tokens/s was reached once bundle 6 took the per-token Python down (client 18.5 ms). 25 tokens/s at one row
needs the client's time cut by another 11 ms **and** nothing else to grow, or fewer trips per token (the fused
schedule, which is not on the native path yet), or speculation whose extra rows cost far less than they do now
(a 2-row pass costs 80 ms on the last bundle; at 1.24 tokens per pass it would have to cost 50).

### Inside the client's 19-22 ms (py-spy `--native`, live decode, bundle 2)

Share of the decode thread's time inside the native decode call, c8i client, 12 factory threads (the sample also
caught part of start-up, so shares are of `NativeDecode.run` only; `c3/job-009/profile-c8i-ebs/pyspy.raw.gz`):

| where | share | about, per token |
|---|---|---|
| lane trip (send, wait for the reply) | 62 % | GPU + lane |
| `TripLease::prepare_core` (mask the request) | 9.9 % | 5.6 ms |
| `TripTicket::finish_core` (unmask, check) | 6.6 % | 3.8 ms |
| `DecodeDriver::after_trip` / `rope_attend` (attention over the KV cache) | 3.4 % | 1.9 ms |
| `silu_rows` | 2.2 % | 1.2 ms |
| Python per token: `OutboundNoiseMonitor.inspect_planned` (from `NativeDecode._sampled`) | 6 % | 3.5 ms |
| Python per token: `MaskedBackend._trip_lease_for` -> `MaskReservation.trip_lease` | 4.3 % | 2.7 ms |
| other Python around the driver | ~4 % | ~2.5 ms |

About 13 ms of native per-trip work (0.115 ms per trip) and 6-9 ms of per-token Python. Two later attempts at a
clean decode-only sample failed (the trigger fired on an idle process; Python 3.12 does not name threads for the
kernel), and `benchmarks/decode_cpu_bench.py --lane-proc` did not run on the instance (first `pytest` missing, then
`/dev/shm` full from the tmpfs test); it ran later on the second c8i, quiet (no factory, no provider; `c5/job-024`). Its configuration is not
the client library's (attention linears computed locally: 57 trips per token, torch float layers), so its absolute
numbers are not the live client's; what it shows is the growth with rows:

| per token, c8i.8xlarge, quiet | 1 row | 2 rows | 3 rows |
|---|---|---|---|
| wall | 81.4 ms | 107.3 ms | 136.6 ms |
| `trip_prepare.down` | 18.0 | 28.5 | 39.8 |
| `trip_prepare.gate_up` | 8.2 | 12.2 | 15.2 |
| local linears | 30.8 | 35.3 | 43.5 |
| mask leases (`driver_leases`) | 3.5 | 5.4 | 7.7 |

A clean decode-only py-spy sample at one row was **not obtained** (the 2-row one below was).

### Inside a 2-row pass (py-spy `--native`, 30 s inside one 800-token `engine` stream, bundle 7, client `c5`)

That stream: 14.59 tokens/s, 1.41 tokens per pass, 96.9 ms per pass = GPU 11.1 + lane 35.3 + client 50.5
(`c5/job-010/profile-c8i-engine-r2/pyspy.raw.gz`). The decode thread was busy 89 ms of the pass; the lane trip is
52.1 % of that (the 46.4 ms of GPU + lane), so 1 % is 0.89 ms:

| where | share | per pass | at one row (above) |
|---|---|---|---|
| lane trip (`recv` wait 44.0 %, send 4.0 %, TLS open 1.7 %) | 52.1 % | 46.4 ms | |
| attention over the KV cache (`after_trip` -> `rope_attend`: `scores_512`, `values_512`) | 12.6 % | 11.2 ms | 1.9 ms (a short context; this one grows to 800 tokens) |
| `TripLease::prepare_core` (`prepare_block_avx512` 8.2 %) | 11.5 % | 10.2 ms | 5.6 ms |
| `TripTicket::finish_core` | 5.4 % | 4.8 ms | 3.8 ms |
| `silu_rows` | 2.8 % | 2.5 ms | 1.2 ms |
| Python: mask lease (`_trip_lease_for` -> `MaskReservation.trip_lease`) | 5.6 % | 5.0 ms | 2.7 ms |
| Python: noise monitor (native since bundle 6) | 1.6 % | 1.4 ms | 3.5 ms |
| Python: the LM-head trip outside the driver (`forward_many` -> `compute_sync`) | 3.8 % | 3.4 ms | |
| idle: the pass gap floor `spec_pass_gap_ms` (a privacy floor; absent with speculation off) | - | 8 ms | 0 |

So the client's step from one row to two (+21 to +32 ms on this machine) is the 8 ms pass gap, +4.6 ms of
request masking, +2 to +9 ms of attention depending on the context length, +2.3 ms of mask lease, about 3 ms for
the head trip and 1-2 ms each of unmasking and SiLU. During that stream the client's disk was saturated (5.0 GB
read and 11.1 GB written in 21 s, device busy the whole interval, I/O pressure 1.3 %): at 2+ rows the mask
read-ahead thread reads fresh segments from the volume (236 MB/s) because they no longer stay in the page cache.

### What did not matter

* **Disk.** During decode with 12 factory threads the client wrote 4.0 GB in 21 s (190 MB/s, about 30 mask slots/s)
  and read 10 MB (masks come from the page cache); the device was busy 8 % of the time, I/O pressure 0.02. With the
  cache and mask store on tmpfs: 17.9 / 17.6 tokens/s with 1 factory thread (EBS 18.2 / 18.0) and 16.5 / 15.4 with
  12 threads (worse: 17 GB of tmpfs beside the page cache).
* **Factory threads.** c8i, bundle 2: 1 thread 18.24 / 17.97, 4 threads 18.06 / 16.75, 12 threads 17.75 / 17.58,
  16 threads (the library's default on 32 vCPUs) 17.43 / 16.87; with the prefetch 2 threads 18.97 / 18.74, 12
  threads 19.02 / 18.50. At most 1 ms per token.
* `PGW_LANE_SPIN_AUTO_US` 400 against 4000: 15.14 against 15.19.

## Mask supply

Plain masks, standard schedule, one factory worker:

| client | threads | slots/s while producing | note |
|---|---|---|---|
| c7i.8xlarge | 16 (default) | 21 | during decode |
| c8i.8xlarge | 16 (default) | 24 | during decode |
| c8i.8xlarge | 12 | 23-28 (up to 42 with the decode idle) | during the sweeps |

A stream at 19 tokens/s draws 19 slots/s per row (plus one slot per prompt token and row), so **one client's
factory keeps up with one stream at one row** (the stock columns above: level or rising with 8-12 threads) and
falls behind at 2+ rows sustained (20 passes/s x R rows). The 64-token runs above lived off the prefilled stock in
those cases. A dedicated mask box (a second client-side instance) was not tried: no speculation setting was
faster than off, so there was no demand to supply.

## Speculation

Strict speculation verifies R rows per pass; a pass with R rows carries R times the bytes and R times the client's
row work, and yields the accepted tokens. All answers were bit-identical to speculation off (in the two
`*-ahead` runs of bundle 6 the `off` stage itself was refused, `engine_draft_ahead needs engine_draft_model`, so
those runs were compared with their own first stage). c8i client, 12 factory threads, provider with read spin and
(bundles 5, 6) prefetch.

**Best settings (bundle 6), tokens/s:**

| setting | chat | edit |
|---|---|---|
| off | **20.02** (19.7-20.8 over three runs) | 19.11 (18.4-19.1) |
| draft_head, 2 rows | 13.73 | 19.66 |
| engine, 2 rows | 13.77 | 19.33 |
| engine, 3 rows | 12.28 | 21.58 |
| engine, 4 rows | 10.68 | **23.56** |
| engine, 6 / 8 rows | 8.49 / 5.92 | 19.25 / 15.69 |
| engine + draft model + draft-ahead, 2 rows | 16.39 | 17.99 |
| engine + draft model + draft-ahead, 3 / 4 / 6 rows | 14.08 / 13.35 / 11.10 | 20.48 / 21.56 / 21.03 |

So: **on open chat nothing beats speculation off (20 tokens/s); on the copy-heavy edit prompt `engine` at 4 rows
gives 23.6 tokens/s** (3.15 tokens per pass of 134 ms). The best chat speculation is engine + draft model with
draft-ahead at 2 rows (16.4: 1.47 tokens per 89 ms pass).

**What a row costs per pass** (chat prompt; ms per pass = GPU + lane + client):

| rows | bundle 2 (`draft_head`; `engine` not on the native driver) | bundle 5 (`engine` native, unmask fix) | bundle 6 (`engine`; native noise monitor, AVX-512) |
|---|---|---|---|
| 1 | 56-59 = 13.3 + 22 + 22-24 | 55.9 = 8.8 + 22.8 + 23.3 | 49.9 = 8.7 + 23.4 + 18.5 |
| 2 | 107 = 16.7 + 30.6 + 59.6 (`engine` 134) | 95.9 = 12.8 + 33.3 + 50.1 | 89.7 = 12.8 + 33.1 + 43.8 |
| 3 | 139 = 18.3 + 40.0 + 81.3 (`engine` 165) | 117.3 = 14.4 + 41.1 + 61.3 | 109.1 = 14.2 + 41.2 + 54.5 |
| 4 | (`engine` 203 = 19.6 + 54.0 + 130.8) | 143.9 = 15.6 + 50.3 + 77.7 | 137.2 = 15.5 + 47.9 + 73.1 |
| 6 | - | - | 185.6 = 18.2 + 67.3 + 100.5 |
| 8 | - | - | 272.8 = 21.9 + 94.2 + 156.6 |

On bundle 6 the second row costs +40 ms (GPU +4.1, lane +9.7, client +25.3), the third +19 ms (GPU +1.4, lane +8.1,
client +10.7), the fourth +28 ms (GPU +1.3, lane +6.7, client +18.6). The fast link did what was hoped for the
wire (+7 to +10 ms per row against +100 ms on RunPod); the client's second row still costs more than its first
(25 against 18.5 ms), and the GPU's second row costs 4 ms on bundle 6 (the older multi-row kernel: 78 us per trip
at one row, 113 us at two; with the kernel presets and zero copy of bundle 7 the GPU costs 8.5 / 10.9 / 12.3 ms
per pass at 1 / 2 / 3 rows).

For 25 tokens/s on chat with these acceptance rates a pass would have to cost at most 50 ms at 2 rows with
`engine` (1.24 tokens per pass) or 59 ms with the draft model (1.47); it costs 89-90 ms.

**Draft model.** In series it costs 45-50 ms per drafted token beside 12 factory threads (llama.cpp, 0.5B):
`draft` 2 / 3 rows 12.5 / 11.5 tokens/s on chat (bundle 2). `PGW_ENGINE_DRAFT_AHEAD=1` takes it out of the pass
(bundle 2, 3 rows: 221 -> 170 ms) at the price of acceptance (chat 1.70 -> 1.47 tokens per pass at 2 rows, 2.25 ->
1.75 at 3).

**`OMP_NUM_THREADS=1` in the client process** (bundle 6): off 20.77 / 18.71, draft_head 2 rows 14.74 / 20.49
(pass 83.8 against 90.0 ms), engine 3 rows 11.88 / 20.42. A small gain at 2 rows, none elsewhere; the factory kept
its 12 threads (stock level).

**Masks under speculation.** Stock stayed level through 4 rows; at 6 rows with the draft model it fell from 3,014
to 1,172 slots over the stage (two prompts, about 500 tokens): one client's factory (23-28 slots/s) does not sustain
6 rows.

### The last bundles (7 to 10) on the second c8i (`c5`), per provider start

`c5` has the longer path (lane 25-27 ms per token at one row), so compare within this table. Chat | edit
tokens/s; chat pass = GPU + lane + client:

| bundle | off | engine, 2 rows | engine, 3 rows | engine, 4 rows |
|---|---|---|---|---|
| 7 (zero copy) | 18.99 \| 17.51 (52.7 = 8.5 + 26.6 + 17.7) | 14.61 \| 19.58 (84.5 = 11.0 + 34.5 + 39.0) | 12.13 \| 22.41 (110.5 = 12.3 + 44.4 + 53.7) | - |
| 8 | 18.87 \| 18.25 (53.0 = 8.1 + 27.2 + 17.8) | - | 12.22 \| 21.16 (109.7 = 12.7 + 43.5 + 53.8) | 10.75 \| 21.94 (136.3 = 14.2 + 51.6 + 70.2) |
| 10 (leases in the pass gap, native lease for multi-row head calls), clean cache | 18.65 \| 16.83 (53.6 = 8.4 + 26.1 + 19.4) | **15.38 \| 21.00** (80.3 = 10.9 + 35.3 + 35.4) | **13.10 \| 22.99** (102.4 = 12.6 + 43.1 + 48.2) | 11.03 \| 22.42 (132.8 = 14.0 + 50.4 + 68.2) |
| 10 with `PGW_SPEC_GAP_PREPARE=0` | 18.05 \| 16.56 | - | 12.26 \| 21.40 (109.3 = 12.4 + 41.6 + 53.0) | - |

Preparing the next pass's mask leases inside the pass gap is worth about 7 ms per 3-row pass here (109.3 -> 102.4;
client 53.0 -> 48.2); bundle 10 against bundle 7 at 2 rows: 84.5 -> 80.3 ms. With zero copy the GPU costs 8.4 /
10.9 / 12.6 / 14.1 ms per pass at 1 / 2 / 3 / 4 rows.

### The page-cache finding (client disk)

After the 32B stage the client's cache directory held 106 GB (54 GB of model files, 52 GB of masks) on a machine
with 61 GB of memory. The 7B runs that followed, on three different bundles including one that had measured 18.87
tokens/s an hour before, were all slow:

| run, client state | off | engine, 3 rows | engine, 4 rows | I/O pressure |
|---|---|---|---|---|
| bundle 8, before the 32B stage | 18.87 \| 18.25 (client 17.8 ms) | 12.22 \| 21.16 (109.7 ms pass) | 10.75 \| 21.94 (136.3) | 0.02-1.3 % |
| bundle 9, first process after 32B (fresh stock) | 18.71 \| 18.70 | 11.09 \| 19.50 (120.9) | 8.45 \| 17.60 (173.5) | |
| bundle 9, `PGW_SPEC_GAP_PREPARE=0`, next process | 14.89 \| 13.83 (client 32.7 ms) | 11.22 \| 20.27 (119.5) | - | |
| bundle 10 | 13.59 \| 15.27 (client 37.5 ms) | 11.35 \| 19.04 (118.1) | 8.51 \| 17.54 (172.1) | |
| bundle 8 again, same state | 14.54 \| 13.54 (client 32.9 ms) | 11.67 \| 19.37 (114.9) | 9.29 \| 22.74 (157.8) | 11.4 % (`full avg10`) |
| bundle 10 after wiping the cache and the page cache | 18.65 \| 16.83 (client 19.4 ms) | 13.10 \| 22.99 (102.4) | 11.03 \| 22.42 (132.8) | 0.3 % |

So this was the machine, not the code: **when the masks a stream consumes are not in the page cache the client
waits on the volume** (gp3, 750 MB/s, 6,000 IOPS) and its time between trips goes from 18-20 to 33-37 ms per
token. A client needs memory for its mask store plus its model files, or a faster volume; the 2-row profile above
shows the same pressure starting at 2 rows even with a 20 GB store.

## The fused variant (qwen2.5-7b-instruct-fast)

Provider: base 7B + the variant on the L40S, 24.2 of 46.1 GB used, ready 8-11 minutes after a restart (variant
tables rebuilt and verified, fused lane entries). Client `c5`, bundle 7, default mask scheme (pks-v3, encrypted,
provider-assisted), `c5/job-008`, `c5/job-009`:

* **First-use setup: 841 s (14 min)**: enrolment, weights and variant tables 135 s, then 706 s until the first
  token (hint build and the first masks). The client's status file was not written during it, so no finer phases.
* **Decode: 13.58 tokens/s** on the chat prompt (73.6 ms per token, time to first token 3.75 s; 64 tokens, 3
  runs), against 18.99 for the standard schedule on the same client and provider start. The channel counters were
  all zero and the client reported `trip_engine`, `trip_native` and `decode_native` false: **the variant does not
  run on the native trip channel or decode driver**, so there is no GPU / lane / client split and half the round
  trips did not make it faster. Client CPU 188 ms per token (standard about 100).
* **Masks bound it.** The stock stopped at 336 slots (a 20 GB store: about 60 MB per slot) and each 64-token stream
  first waited for masks: the 4-stream stage took 16 minutes (about one slot every 2-3 s). The edit prompt and
  `engine` at 2-3 rows did not run inside the 20-minute limit.

So the fused schedule is not a route to 25 tokens/s today: it needs its trips on the native path and a mask
supply two orders of magnitude faster.

## Lane striping (4 TLS connections per session)

Path test without the model (`lane_token_bench.py --lane-stripes 4`, provider stub 78 us, read spin 1000; client
`c5`, 162 us of client work per trip; about a quarter of the messages striped at the default 24,576-byte
threshold; `c5/job-015..020`):

| rows | one connection: trip (round trip + bytes + lane beyond plain) | 4 stripes | change |
|---|---|---|---|
| 1 | 456.0 us (95 + 120 + 1) = 19.4 tokens/s | 471.9 us (99 + 100 + 33) = 18.8 | +16 us |
| 2 | 566.3 us (96 + 177 + 52) | 574.1 us (98 + 177 + 59) | +8 us |
| 4 | 741.1 us (102 + 255 + 144) | 737.8 us (100 + 272 + 126) | -3 us |

**No gain**: the bytes of a trip on this path are latency-bound, not rate-bound (a 4.96 Gbit/s flow carries a
168 KB two-row trip in a fraction of the time the trip takes). The model runs with stripes were therefore
skipped. The same test gives the wire cost of a row here: +58 us of bytes and +50 us of lane per trip for the
second row (about +12 ms per pass), +39 and +46 us per row after that.

## Qwen2.5-32B on the same pair (a short stage)

qwen2.5-32b-instruct through the measurement-only preview (`PGW_SDK_PREVIEW_MODELS`), standard schedule (257 round
trips per token), speculation off, chat prompt, 48 tokens, 3 measured runs; provider with prefetch, zero copy and
read spin; client `c5` with the default 16 factory threads (`c5/job-033`):

| | |
|---|---|
| tokens/s | **5.17** (4.76 / 5.17 / 5.29), runs bit-identical |
| per token | 193.6 ms = GPU 40.6 + lane 70.4 + client 79.1 |
| per trip | 0.753 ms = GPU 0.158 + lane 0.274 + client 0.308 (7B: 0.47 = 0.078 + 0.23 + 0.17) |
| time to first token | 5.9-8.2 s |
| provider pack | built on the instance in 951 s on 2 low-priority cores (65.5 GB fetched in 281 s; 32 GB pack) |
| GPU memory | memory plan: "fits on cuda:0 (L40S, 44.44 GiB: planned peak 34.45 GiB = weights 29.79 + other resident 0.79 + serving 3.87)"; 32.2 of 46.1 GB in use; service start-up 191 s on an instance with 30 GB of RAM |
| client first use | 378 s to the first answer (31.2 GB of weights from the provider at about 115 MB/s; first TTFT 27 s) |
| masks | plain, 5.8 slots/s while producing on 16 threads (128-slot segments in about 22 s) against 5.2 slots/s of demand: it just keeps up with one stream. Slot size not measured (by the shapes about 3.3x the 7B slot, about 20 MB) |

Not measured at 32B: speculation, the edit prompt, more than 48 tokens.

## Settings used, and which need root on the client

| setting | where | needs root | effect here |
|---|---|---|---|
| `/dev/cpu_dma_latency` held at 0 (`jobs/tune.sh WHAT=cstate`) | both machines | **yes** (the device is root-only by default; a udev rule or a small privileged helper can grant it) | idle round trip 0.5 -> 0.1 ms; live 13.35 -> 13.90 tokens/s |
| `PGW_LANE_SPIN_AUTO_US=4000` | client process | no | none measurable (15.14 -> 15.19) |
| `PGW_MASK_THREADS=1..12` | client process | no | up to 1 ms per token |
| `PGW_SERVICE_LANE_READ_SPIN_US=1000` | provider | no (provider's own service) | about -16 us per trip |
| `PGW_SERVICE_LANE_PREFETCH=1` | provider | no | GPU 118 -> 78 us per trip |
| ENA interrupt moderation off (`ethtool -C`), `net.core.busy_read` | both | yes | none: not kept |
| c8i instead of c7i | client | - | 15.2 -> 17.4 tokens/s (client 28 -> 22 ms, round trip 0.117 -> 0.080 ms) |

The automatic same-zone profile merged later that night (`pgw setup` on a fast link; `PGW_PROFILE=off` turns it
off) was switched off in these runs so that settings stayed explicit. It was not compared with them: **not tested**.

## What bounds the rate

1. **The client's work per trip and per pass**: 18.5-20 ms of a 50-53 ms token at one row, and 35 / 48 / 68 ms
   per pass at 2 / 3 / 4 rows on the last bundle (of which 8 ms is the pass-gap privacy floor), which is why
   speculation only pays on copy-heavy text here. It also needs the masks in memory (the page-cache finding).
2. **The 113 sequential round trips over an ordinary same-zone path**: 0.08 ms round trip + 0.06-0.10 ms of bytes
   + 0.03-0.06 ms of lane per trip = 23-25 ms per token. A cluster placement group would lift the 5 Gbit/s
   per-flow limit and shorten the path; not used (owner's decision), **not measured**.
3. The GPU: 8.8 ms per token on an L40S with the prefetch.

## Not done, not tested

* g6e.2xlarge (no capacity); an A10G (g5) or an H100; a c8a (AMD, 4.5 GHz, no AMX) client.
* A cluster placement group comparison.
* 32B beyond the short stage above (no speculation, one prompt).
* A mask box; sustained decode longer than 64 tokens per run (800 tokens in the profile runs: 14.5-16.4 tokens/s
  with py-spy attached); several concurrent streams.
* The automatic same-zone profile against the explicit settings; the last two bundles on the first (faster-path)
  c8i instance, which had been replaced by then.
* A clean decode-only py-spy sample at one row (the 2-row one exists); `decode_cpu_bench.py` beside a running
  factory.

## Commands

The whole run, from `pgw/` ([deploy/aws/README.md](../../../../deploy/aws/README.md) explains each step):

```bash
export PGW_AWS_ENV_FILE=/path/to/env.sh PGW_AWS_OWNER=client-eng
A="python3 deploy/aws/awsrun.py"; J=deploy/aws/jobs; M=qwen2.5-7b-instruct
$A init && $A bundle                                                     # bundle-01
$A launch g1 --type g6e.xlarge --az us-east-2b,us-east-2a,us-east-2c --ttl-min 150 --max-usd 6 --disk-gb 220
$A launch c3 --type c8i.8xlarge --az us-east-2b --ttl-min 150 --max-usd 4          # the zone g1 got
$A job g1 $J/setup.sh --var BUNDLE=bundle-01 --var ROLE=gpu
$A job g1 $J/tune.sh --var WHAT=cstate
$A job g1 $J/provider.sh --var MODEL=$M --var PEER=peer-01 \
    --var 'SERVICE_ENV={"PGW_SERVICE_LANE_READ_SPIN_US": "1000", "PGW_SERVICE_LANE_PREFETCH": "1"}'
$A job c3 $J/setup.sh --var BUNDLE=bundle-01 --var ROLE=cpu
$A job c3 $J/tune.sh --var WHAT=cstate
$A job c3 $J/bench.sh --var PEER=peer-01 --var MODEL=$M --var NAME=off --var SPEC=off --var STAGES=setup,spec \
    --var PROBE=1 --var PGW_LANE_SPIN_AUTO_US=4000 --var PGW_MASK_THREADS=12 --var PGW_PROFILE=off
$A job c3 $J/bench.sh --var PEER=peer-01 --var MODEL=$M --var NAME=sweep --var PGW_LANE_SPIN_AUTO_US=4000 \
    --var PGW_MASK_THREADS=12 --var PGW_PROFILE=off \
    --var SPEC=off,draft_head:2,draft_head:3,draft_head:4,engine:2,engine:3,engine:4
$A job c3 $J/bench.sh --var PEER=peer-01 --var MODEL=$M --var NAME=sweep-ahead --var PGW_LANE_SPIN_AUTO_US=4000 \
    --var PGW_MASK_THREADS=12 --var PGW_PROFILE=off --var PGW_ENGINE_DRAFT_AHEAD=1 \
    --var SPEC=off,enginedraft:2,enginedraft:3,enginedraft:4
$A wait c3 --timeout 100          # repeat; $A status; $A log c3 [N]; $A fetch c3 N benchmarks/results/aws/<dir>/c3
$A terminate-all && $A cleanup    # verifies that zero tagged instances remain
```

For the owner, a provider and a same-zone client with PGW Chat and the OpenAI-compatible example endpoint:

```bash
$A demo-up --ssh-pubkey ~/.ssh/id_ed25519.pub --allow-cidr <your public address>/32     # about 12 min to ready
$A demo-status      # prints: ssh -L 8765:127.0.0.1:8765 -L 8000:127.0.0.1:8000 ubuntu@<address>; then cat ~/pgw-demo.txt
$A demo-down        # terminate both, delete the bucket and the security group (they also self-terminate after 150 min)
```

`demo-up` was written this night and **not run end to end**: its instance-side job (`jobs/demo.sh`: PGW Chat on 127.0.0.1:8765 and `examples/fastapi_app.py` on 127.0.0.1:8000, links and bearer token written to `/home/ubuntu/pgw-demo.txt` on the client only) was run on the measurement client and its endpoint answered HTTP 200; the launch path with an SSH key, the port-22 rule and the tunnel could not be tested from the sandbox (no SSH).

## Files

* `link/c1/job-*/link-*/`: the c7i <-> c7i link tests (`netprobe-*.json`, `iperf3-*.json`, `ping.txt`).
* `c1/job-013`, `c1/job-015`, `c3/job-004`: first runs with the client <-> GPU link probes (`link/`, `rtt.log`).
* `c1/job-017..020/lanebench-*`: the lane path test. `c1/job-021..027`: bundle 2 on the c7i.
* `c3/job-006..015`: bundle 2 on the c8i (sweeps in `job-007`, `job-008`); `c3/job-009`: the profile.
* `c3/job-023`, `c3/job-028`: the prefetch runs; `c3/job-031`: bundle 5; `c3/job-035..040`: bundle 6.
* `c5/job-003`: bundle 7 reference with link probes; `c5/job-008`, `job-009`: the fused variant; `c5/job-010`: the
  2-row profile; `c5/job-012`: pinned draft cores; `c5/job-015..020`: the striping path test; `c5/job-021`: bundle 8;
  `c5/job-024`: `decode_cpu_bench`; `c5/job-033`: 32B; `c5/job-035..042`: the runs on the over-full cache;
  `c5/job-047`, `job-048`: the last bundle on a clean cache.
* `g1/`: GPU instance facts (`nvidia-smi.txt`, `box.txt`), each provider start's `provider-*.json` and `gpu.csv`.
* Every `job-NNN/job.log` is the job's own output; `sdk-*/results.json` the measurements; `status.jsonl` the
  client's status every 30 s (mask supply).
