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
| the same on a newer client CPU | c8i.8xlarge | 17.43 | 16.87 |
| + 1 mask-factory thread during decode (prefilled stock) | c8i.8xlarge | 18.24 | 17.97 |
| + provider prefetch `PGW_SERVICE_LANE_PREFETCH=1` (bundle 4) | c8i.8xlarge | **18.97** | **18.74** |
| the same with 12 factory threads (masks keep up) | c8i.8xlarge | **19.02** | **18.50** |

RunPod the same night (RTX 4090, 1.5-3 Gbit/s path): 7.7-8.9. **20 tokens/s was not reached; 25 was not reached.**
No speculation setting beat speculation off on the open-chat prompt (see below); on the copy-heavy edit prompt
`draft_head` at 2-3 rows FILL_SPEC_HEADLINE.

## What ran

| | |
|---|---|
| when (UTC) | 05:29-FILL |
| region / zone | us-east-2 / us-east-2b (use2-az2), default VPC, one subnet, one security group that admits only its own members |
| GPU instance | **g6e.xlarge**: 1 x NVIDIA L40S 48 GB, 4 vCPU AMD EPYC 7R13, 32 GB, "up to 20 Gigabit"; Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261120, kernel 7.0.0-1018-aws. g6e.2xlarge (8 vCPU) had **no capacity in any of the three zones** all night (tried five times) |
| client 1 (`c1`) | c7i.8xlarge: 32 vCPU Intel Xeon Platinum 8488C (Sapphire Rapids, AMX), 64 GB, 12.5 Gigabit; Ubuntu 24.04 |
| client 2 (`c3`) | **c8i.8xlarge**: 32 vCPU Intel Xeon 6975P-C (Granite Rapids, 3.9 GHz, AMX), 64 GB, 15 Gigabit; Ubuntu 24.04 |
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

Spent: FILL_SPEND (instances; EBS and S3 add cents). Cap for the night: $55 for this engineer.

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
| c8i client <-> g6e.xlarge, idle states held off on both | **0.080 / 0.085 ms** | 0.14-0.26 ms | 0.15 ms | 0.26 ms | 4.97 | 14.9 |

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

FILL_TABLE

Run names: `new-*` = bundle 2 (first lane speed-ups) with the provider's read spin 1000 us; `spin400/4000` = the
client's `PGW_LANE_SPIN_AUTO_US`; `split4` = `PGW_TRIP_SPLIT=4` (the lane agent later measured it as harmful: not
used again); `maskN` = N mask-factory threads; `tmpfs` = the client cache and mask store on `/dev/shm`; `c8i-sweep*`
= bundle 2 with 12 factory threads; `*-ahead` = `PGW_ENGINE_DRAFT_AHEAD=1`; `prefetch-*` = bundle 4 with
`PGW_SERVICE_LANE_PREFETCH=1` on the provider; `b5-*` = bundle 5 (engine / tree passes on the native driver, the
multi-row unmask fix) against the same provider.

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
against 22.1 ms), so the token gained 2.1 ms.

**What 20 and 25 tokens/s need on this pair** (113 trips, one row):

| target | per token | per trip | GPU + lane today | left for the client | client today |
|---|---|---|---|---|---|
| 20 tokens/s | 50 ms | 0.44 ms | 8.8 + 23-24.6 = 32-33 ms | 17-18 ms | 19.4-20.7 ms |
| 25 tokens/s | 40 ms | 0.35 ms | 32-33 ms | 7-8 ms | 19.4-20.7 ms |

So 20 tokens/s is 2-3 ms away (the per-token Python below would cover it); 25 tokens/s at one row needs the
client's time cut by 12 ms **and** nothing else to grow, or fewer trips per token (the fused schedule), or
speculation whose extra rows cost the client far less than they do now.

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
`/dev/shm` full from the tmpfs test): **not measured**.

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

FILL_SPEC

## The fused variant (qwen2.5-7b-instruct-fast)

FILL_FUSED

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

1. **The client's work per trip and per token**: 19-21 ms of a 52.7 ms token at one row (0.115 ms of native work
   per trip plus 6-9 ms of Python per token), and far more per extra speculation row (below).
2. **The 113 sequential round trips over an ordinary same-zone path**: 0.08 ms round trip + 0.06-0.10 ms of bytes
   + 0.03-0.06 ms of lane per trip = 23-25 ms per token. A cluster placement group would lift the 5 Gbit/s
   per-flow limit and shorten the path; not used (owner's decision), **not measured**.
3. The GPU: 8.8 ms per token on an L40S with the prefetch.

## Not done, not tested

* g6e.2xlarge (no capacity); an A10G (g5) or an H100; a c8a (AMD, 4.5 GHz, no AMX) client.
* A cluster placement group comparison.
* Qwen2.5-32B.
* A mask box; sustained decode longer than 64 tokens per run (800 tokens in the profile runs: 16.2-16.4 tokens/s
  with py-spy attached).
* `benchmarks/decode_cpu_bench.py --lane-proc` on the c8i; a clean decode-only py-spy sample.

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

`demo-up` was written this night and FILL_DEMO.

## Files

* `link/c1/job-*/link-*/`: the c7i <-> c7i link tests (`netprobe-*.json`, `iperf3-*.json`, `ping.txt`).
* `c1/job-013`, `c1/job-015`, `c3/job-004`: first runs with the client <-> GPU link probes (`link/`, `rtt.log`).
* `c1/job-017..020/lanebench-*`: the lane path test. `c1/job-021..027`: bundle 2 on the c7i.
* `c3/job-006..015`: bundle 2 on the c8i (sweeps in `job-007`, `job-008`); `c3/job-009`: the profile.
* `c3/job-023`, `c3/job-028`: the prefetch runs; `c3/job-031..`: bundle 5.
* `g1/`: GPU instance facts (`nvidia-smi.txt`, `box.txt`), each provider start's `provider-*.json` and `gpu.csv`.
* Every `job-NNN/job.log` is the job's own output; `sdk-*/results.json` the measurements; `status.jsonl` the
  client's status every 30 s (mask supply).
