# Qwen2.5-32B on AWS, client in the provider's availability zone (us-east-2a, 2026-12-01, day)

Live runs of the shipped additive-mask protocol (cryptographic mode) at Qwen2.5-32B-Instruct through the
measurement-only preview (`PGW_SDK_PREVIEW_MODELS=qwen2.5-32b-instruct`), standard schedule (257 round trips per
token), client library on a CPU instance in the **same zone and subnet** as the GPU instance, no placement group.
Start: 5.17 tokens/s the night before ([20261201-useast2-7b](../20261201-useast2-7b/README.md)). Target: 15-20.

**Results (speculation off, one stream, bit-identical):**

* **32B: 7.67 tokens/s on chat** on the evening's head (130.4 ms per token = GPU 40.9 + lane 52.9 + client 36.7; third
  pair, c7i client); 7.52 at 17:30 with the mask factory idle (132.9 = 40.0 + 56.2 + 39.3); 7.17 at midday on the
  first pair (139.4 = 40.1 + 53.4 + 46.5; c8i client); 6.5-6.7 on the edit prompt; 7.82 on the edit prompt with the
  engine at 2 rows. Start: 5.17.
  **The 15-20 target was not reached at 32B**: the GPU part is the L40S's memory rate (40 ms) and the card that would
  move it (g7e.2xlarge, RTX PRO 6000 Blackwell) had no capacity all day.
* **14B: 15.36 tokens/s on chat** with the factory idle (65.1 ms = GPU 15.2 + lane 28.4 + client 22.3) and 15.43 on
  the edit prompt with the engine at 2 rows; 8.96 on chat when the factory runs beside the decode.
* **7B: 28.7 tokens/s on chat** on the evening's head with a c8in.8xlarge client (34.9 ms = GPU 8.4 + lane 16.9 +
  client 9.3; 26.1 on a c7i.8xlarge); 23.50 at midday
  with the two NIC settings found today (was 20.0-21.2).

What moved the numbers: the same-zone profile's thread split (client 79 -> 52 ms at 32B), NIC interrupt coalescing
off or socket busy polling on both instances (lane -12 ms per 32B token, -5.6 at 7B), an AMX mask kernel with a fused
check (live supply 5.3 -> 18.6 slots/s), and keeping the mask factory from running beside the decode (client -10 ms
at 32B, -43 ms at 14B).

| step (speculation off, one stream, 64 tokens x 3 runs, median) | chat tokens/s | ms/token = GPU + lane + client | edit tokens/s | ms/token = GPU + lane + client |
|---|---|---|---|---|
| the night before (16 factory threads, no profile) | 5.17 | 193.6 = 40.6 + 70.4 + 79.1 | - | - |
| baseline today: same-zone profile (12 factory threads, spin 4000), main@4428496 | 6.47 | 154.6 = 40.6 + 62.4 + 51.6 | 5.89 | 169.9 = 40.8 + 63.1 + 66.3 |
| + lease-ahead thread, next pad requested early, AWS-LC for the lane's TLS (main@33b0c4f) | 6.66 | 150.1 = 40.0 + 62.3 + 47.8 | 6.22 | 160.8 = 40.6 + 66.5 + 53.7 |
| + attention change (main@de03516) | 6.61 | 151.3 = 40.6 + 63.8 + 49.1 | 6.26 | 159.8 = 40.2 + 65.9 + 53.4 |
| the same with 2 lane stripes, a thread per stripe on both ends | 6.76 | 147.8 = 40.7 + 60.5 + 46.7 | 6.44 | 155.2 = 40.7 + 58.3 + 54.0 |
| one connection + NIC interrupt coalescing off and busy polling on both instances | 7.04 | 142.1 = 40.4 + 51.5 + 46.8 | 6.73 | 148.6 = 40.3 + 55.5 + 52.5 |
| the same on main with 9f7fb1a (mask factory scaling fix), repeated | **7.17** | 139.4 = 40.1 + 53.4 + 46.5 | 6.54 | 152.8 = 40.4 + 56.7 + 56.3 |

Speculation, edit prompt, engine (main@de03516, ENA defaults, one connection; `c1/job-041`):

| rows | tokens/s | tokens/pass | ms/pass = GPU + lane + client | TTFT |
|---|---|---|---|---|
| off | 6.43 (6.35-6.62) | 1.00 | 155.5 = 40.1 + 61.7 + 52.4 | 8.7 s |
| 2 | **7.82** (7.42-7.86) | 1.85 | 237.1 = 54.3 + 91.2 + 95.4 | 19 s |
| 3 | 7.36 (7.27-7.59) | 2.42 | 329.3 = 58.8 + 126.3 + 142.8 | 28 s |
| 4 | 7.63 (7.23-7.98) | 3.00 | 393.1 = 62.5 + 153.6 + 176.9 | 47 s |

The long first-token times are the prompt waiting for masks (rows x prompt slots at 5.3 slots/s, see "Mask supply").

7B on the same pair, same day (`c1/job-072`, `c1/job-075`; provider main@de03516, client main with 9f7fb1a,
same-zone profile, speculation off):

| NIC settings on both instances | chat | ms/token = GPU + lane + client | edit | ms/token |
|---|---|---|---|---|
| ENA defaults | 21.19 (20.82-21.33) | 47.2 = 8.2 + 23.8 + 15.6 | 20.17 (19.38-20.41) | 49.6 = 8.1 + 24.5 + 17.1 |
| coalescing off + busy polling | **23.50** (22.04-23.87) | 42.5 = 8.1 + 18.2 + 16.5 | 21.90 (21.03-22.77) | 45.7 = 8.4 + 20.4 + 17.0 |

## The second pair (16:41-18:07 UTC, us-east-2b): newest code, 32B and 14B

After the first L40S was given up for a g7e attempt (see "Not done") the next GPU instance to launch was another
g6e.xlarge, in us-east-2b, where no c8i.8xlarge was available: **the client was a c7i.8xlarge** (Xeon Platinum 8488C,
Sapphire Rapids, 12.5 Gbit), a slower CPU than the morning's c8i (at 7B the night before: client 28 against 22 ms).
One connection carried 9.53 Gbit/s on this pair (4.96 in the morning), 64-byte round trip 0.06-0.07 ms. Coalescing off
and busy polling on both ends (the client by its automatic profile, the provider by hand). Code: main with 06c08ff
unless noted. `c3/`, `g2/`.

| run (32B unless noted; speculation off unless noted) | prompt | tokens/s | tokens/pass | ms/pass = GPU + lane + client |
|---|---|---|---|---|
| right after `pgw sdk setup`: mask store grown to 40 GB beside 33 GB of model files on 61 GB | chat | 4.66 | 1.00 | 214.6 = 39.8 + 45.9 + 130.6 |
| the same | edit | 5.78 | 1.00 | 173.0 = 39.9 + 51.8 + 81.6 |
| sessions deleted, 12 GB store, factory producing beside the decode (11 slots/s) | chat | 6.75 (6.68-6.89) | 1.00 | 148.1 = 40.7 + 57.8 + 49.8 |
| the same | edit | 6.52 (6.32-6.58) | 1.00 | 153.3 = 40.4 + 64.0 + 51.3 |
| `PGW_NOISE_DEFER_SAMPLED=0` | chat | 6.61 (6.20-6.78) | 1.00 | 151.4 = 40.6 + 60.0 + 50.5 |
| the same | edit | 6.33 (6.20-6.40) | 1.00 | 158.0 = 39.9 + 58.9 + 59.0 |
| **factory mostly idle** (stock pre-filled, store budget below the stock, `PGW_MASK_AUTOSCALE=0`) | chat | **7.52** (7.37-7.59) | 1.00 | 132.9 = 40.0 + 56.2 + 39.3 |
| `PGW_MASK_THREADS=8` + `PGW_TRIP_SPLIT=2` (factory idle in the measured runs) | chat | 7.19 (7.01-7.55) | 1.00 | 139.1 = 40.4 + 57.3 + 41.9 |
| engine, 20 GB store with 900+ slots, factory refilling | edit, off | 5.97 (5.18-6.76) | 1.00 | 167.4 = 39.7 + 59.2 + 71.3 |
| | edit, 2 rows | 6.71 (6.46-6.87) | 1.85 | 276.0 = 54.2 + 102.7 + 118.1 |
| | edit, 3 rows | 5.99 (5.59-6.16) | 2.42 | 404.4 = 57.5 + 125.2 + 222.1 |
| **14B**, factory refilling a 12 GB store | chat | 8.96 (7.27-9.17) | 1.00 | 111.5 = 15.4 + 30.2 + 65.8 |
| 14B, the same | edit | 7.98 (7.88-8.01) | 1.00 | 125.3 = 15.5 + 33.4 + 76.3 |
| **14B, factory idle** | chat | **15.36** (14.90-15.40) | 1.00 | 65.1 = 15.2 + 28.4 + 22.3 |
| 14B, engine 2 rows | edit | **15.43** (13.14-16.05) | 1.85 | 120.1 = 23.2 + 44.0 + 52.0 |
| 14B, engine 3 rows | edit | 14.64 (14.49-16.63) | 2.42 | 165.5 = 24.4 + 58.0 + 82.7 |
| 14B, engine 2 / 3 rows | chat | 5.82 / 6.84 | 1.00 | 171.9 / 146.1 |

* **The mask factory beside the decode costs the client memory bandwidth**: 10.5 ms per 32B token (49.8 -> 39.3; the
  factory still ran for a third of that "idle" window) and 43 ms per 14B token (65.8 -> 22.3). Every decode phase is
  about 20 % slower with it running. The product needs to hold the factory back while a request is in flight.
* **A mask store that does not fit beside the model files halves the rate** (the page-cache trap of the night
  before): a session first opened by `pgw sdk setup` took a 2,112-slot target (40.6 GB) whatever store size the later
  client asked for. Fixed size used afterwards: 12 GB.
* More decode cores and `PGW_TRIP_SPLIT=2` do not shorten the wide single-row loops (quantize, mask and pack 160-200
  us per layer; prime check 106-114 us).
* With supply no longer the limit, speculation at 32B gives +12 % at 2 rows on the edit prompt on this client and
  nothing at 3; the long first-token time (17-24 s) is the prompt pass at several rows, not mask starvation.
* Answers were identical across builds and settings (digest of tokens and log-probabilities: chat `5bda856edc15c572`,
  edit `1fecb96d78f89c0f` in every 32B run on this pair).
* 14B: provider pack `d4afbe77ff07ee3e` (equal to the client's pin), ready 7 minutes after its start, 14.8 GB of GPU
  memory, 79 us of device time per trip; client first use 139.7 s. Served through `deploy/aws/aws_job.py`, which adds
  the client's pin to the provider's model table at boot (the table does not list 14B).

Client phases from the native decode driver over the measured runs (`pgw_fast.decode_phase_ns`; us per trip of that
linear, prompt passes of those runs included), 32B chat:

| | qkv prepare / finish / float | o | gate_up | down | prime check, unmask + rescale per layer | quantize + mask + pack per layer |
|---|---|---|---|---|---|---|
| factory producing | 26.5 / 20.6 / 67.2 | 27.1 / 12.8 / 3.4 | 24.5 / 115.1 / 57.8 | 131.5 / 15.7 / 4.2 | 131.9, 101.1 | 199.4 |
| factory mostly idle | 20.2 / 16.2 / 53.0 | 20.7 / 10.2 / 2.9 | 19.0 / 91.7 / 46.6 | 103.7 / 11.9 / 3.4 | 113.7, 86.3 | 160.3 |

`benchmarks/decode_cpu_bench.py --preset 32b-thin` (64 layers of one-eighth width; `c2/job-008`) reports 18.7 us of
native work per trip and 12.99 ms of client per token: the live widths cost 6-10 times more per trip.

Automatic profile (main with 35aee03) on real ENA cards (`c3/job-002`, `g2/job-004`, `g2/job-005`):
`pgw sdk setup --verbose` names the three settings; while a client runs the card really has adaptive-rx off, rx-usecs
0, tx-usecs 0 and busy_read = busy_poll = 50; **after the client exits they are not restored**; **the provider on a
4-vCPU instance applies nothing** ("latency profile: not applied (4 CPU(s) is fewer than 8)", and the service is not
root). Both were reported and fixed later that day; the fix was not re-tested here.

ENA allowance counters (`ethtool -S`): provider 2,684 inbound / 0 outbound bandwidth events and 392,439 packet-rate
events after its model download, unchanged over two 32B decode stages; client +20,375 inbound bandwidth events during
one chat + edit stage (about 1.5 % of the reply packets). Shaping, where there is any, is at the client's NIC.

## The third pair (18:42 UTC onwards, us-east-2b): heads bfcdc84 and e40fc1f

g6e.xlarge + c7i.8xlarge again (no c8i.8xlarge in 2b), a worse path than the second pair's (one flow 4.96 Gbit/s,
64-byte round trip 0.09 ms). `PGW_PROFILE=same-zone` on the client unless noted; the provider's own helper set its
NIC options (no manual tune). Speculation off, chat prompt, 64 tokens x 3, bit-identical (`c5/`, `g4/`).

| model, run | tokens/s | ms/token = GPU + lane + client |
|---|---|---|
| 32B, bfcdc84, `PGW_MASK_YIELD=0`, factory producing | 7.66 (7.49-7.69) | 130.5 = 40.9 + 53.4 + 38.2 |
| 32B, yield on (default) | **7.67** (7.37-7.75) | 130.4 = 40.9 + 52.9 + 36.7 |
| 32B, yield on, `PGW_TRIP_SPLIT=0` | 7.35 (7.08-7.43) | 136.0 = 40.7 + 53.9 + 43.5 |
| 32B, yield on, `PGW_TRIP_PRIME_ONE_PASS=0` | 7.34 (7.19-7.35) | 136.3 = 41.1 + 58.5 + 38.1 |
| 14B, bfcdc84, 40 GB store (factory producing throughout), yield off | 14.08 (13.56-14.14) | 71.0 = 15.6 + 34.2 + 21.4 |
| 14B, the same, yield on | 14.62 (14.05-15.25) | 68.4 = 15.5 + 33.2 + 19.9 |
| 14B, 600-token answer starting at 250 slots (overcommit), yield on | 12.05 | 83.0 = 15.6 + 39.9 + 27.5 |
| 7B, provider e40fc1f, client bfcdc84 (older than the provider) | **26.12** (25.89-27.08) | 38.3 = 8.3 + 18.9 + 11.1 |
| 7B, client e40fc1f | 25.71 (24.44-26.59) | 38.9 = 8.3 + 19.2 + 12.2 |
| 7B, client 06c08ff (two heads older) | 23.97 (23.85-25.55) | 41.7 = 8.3 + 18.8 + 14.0 |

* **A 50 Gbit client does not shorten the lane** (`c13/`; us-east-2 has no c7in: a c8in.8xlarge, the c8i's CPU): 7B
  chat 26.72 and 28.67 tokens/s (37.4 = 8.4 + 19.9 + 8.8; 34.9 = 8.4 + 16.9 + 9.3), edit 26.88; lane 16.9-19.9 ms
  against 18.9-19.2 on the 12.5 Gbit c7i; its ENA allowance counters stayed at zero. Path test at 7B sizes: round
  trip 60.6, bytes 44.5, lane beyond a plain exchange 40.1 us per trip. One flow 9.53 Gbit/s, four flows 17-20.
* On these heads the factory beside the decode no longer costs the client what it did on 06c08ff: yield on against
  off is 1.5 ms at both sizes. The automatic trip split is worth 6.8 ms per 32B token; the one-pass prime check
  shows in the lane part (its work sits inside the wait for the reply).
* An older client against a newer provider stays on the native lane (113 lane trips per pass, lane "open").
* **The same 14B runs with the standard profile** (my mistake: this client had no `pgw sdk setup` and no
  `PGW_PROFILE`; `c5/job-010..022`): 13.82 / 13.37 with the factory producing and 11.49 / 10.44 with it held: with
  no idle-state hold, a paused factory lets the machine go idle and the lane rises by 10-20 ms. Customers without
  the idle hold lose speed when the factory yields.
* `PGW_DECODE_PROFILE=1` at 32B (`c5/job-023`): 132.6 ms per pass = lane 94.8 + client 37.8 (native local 23.7,
  driver before run 5.7, after run 4.0, noise statistics 3.6); its `native_ms` and `lane_channel_ms` blocks were
  all zero in this build.
* The provider helper on a 4-vCPU instance now sets adaptive-rx off and busy polling 50 by itself; its log line
  "interrupt coalescing: not changed (the ethtool program is not installed)" is wrong (it was changed).

## The customer launch (one-click template): what was proved on real servers

`deploy/aws/customer/` (`c6/`..`c12/`). Provider: the third pair's L40S with 7B and the platform on.

| test | result |
|---|---|
| `runinstances_test.sh` on a kit client with `/opt/pgw` from the bundle | bootstrap.sh 97 s, 11 of 11 checks pass |
| the same on a fresh Ubuntu 24.04 server with a wheel link | **failed**: `/opt/pgw/bin/pgw: Permission denied` (venv root-only under the caller's umask 077). Fixed: bootstrap.sh sets `umask 022` |
| fresh Amazon Linux 2023 and Ubuntu 24.04 after that fix | **failed**: `Error: No module named 'fastapi'` (the wheel was installed without its `gateway` extra). Fixed: `pip install "${WHEEL}[gateway]"` |
| both servers after both fixes | AL2023: 118 s, 11 / 11; Ubuntu: 114 s, 11 / 11 |
| a brand-new AL2023 server, one pass | **164 s from the start of bootstrap.sh to READY, 11 / 11** |
| a brand-new AL2023 server with a key made through the sign-up flow (headless browser, Keys page) | 186 s, 11 / 11; the key "binds clients to" the provider's private address |

The release wheel: a wheel built on Ubuntu 24.04 needs `GLIBC_2.38` for `pgw_fast` and does not load on Amazon
Linux 2023 (glibc 2.34): `ImportError: /lib64/libc.so.6: version 'GLIBC_2.38' not found`. `build_wheel.sh` builds it
on Amazon Linux 2023 and fails when an extension needs more than 2.34: `pgw_sdk-0.1.0-cp311-abi3-linux_x86_64.whl`,
23,352,930 bytes, sha256 `23ee8758f6facf6026916e7cbc5df4f4187c02811a60540dff02d477f6b33f2f` (CPython 3.11-3.13;
91 s with a warm toolchain). Two builds of the same source differ in their hash (not reproducible bit for bit).

Not run: the CloudFormation stack itself (Secrets Manager through the instance role, CloudWatch agent, the signal,
the load balancer and its health check, the Auto Scaling group). The session could not add the two inbound rules
the launch needs on the provider's security group (refused by its permission system); they are the owner's step 0.

## What ran

| | |
|---|---|
| when (UTC) | first pair 12:24-15:09 (this table), second pair 16:41-18:07 (its own section above) |
| region / zone | us-east-2 / us-east-2a (use2-az1), default VPC, one subnet, a security group that admits only its own members, no placement group |
| GPU instance | **g6e.xlarge**: 1 x NVIDIA L40S 48 GB, 4 vCPU AMD EPYC 7R13, 32 GB; driver 620.70.06, Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261120, kernel 7.0.0-1018-aws, torch 2.15.0+cu132 |
| GPU instance wanted | g7e.2xlarge (1 x RTX PRO 6000 Blackwell 96 GB, 8 vCPU, 64 GB, 50 Gbit): `InsufficientInstanceCapacity` in us-east-2a, b and c from 11:56 to 12:23 (every 45 s) and again from 15:16; g6e.2xlarge had none either. The G quota (8 vCPUs) cannot hold an L40S and a g7e attempt at once |
| client | c8i.8xlarge: 32 vCPU Intel Xeon 6975P-C (Granite Rapids, AMX), 64 GB (61 GB usable), 15 Gbit; Ubuntu 24.04, 150 GB gp3 (6,000 IOPS, 750 MB/s) |
| model | qwen2.5-32b-instruct, pack `a4cf6ba9ac2b...` derived on the instance from the pinned public checkpoint; provider ready 1,029 s after its job started; `PGW_SERVICE_LANE_PREFETCH=1`, `PGW_SERVICE_LANE_ZERO_COPY=1`, `PGW_SERVICE_LANE_READ_SPIN_US=1000`; CPU idle states held at 0 on both instances |
| GPU memory | 32.2 of 46.1 GB in use with the model loaded |
| client settings | `PGW_PROFILE=same-zone` (1 factory worker x 12 threads, `PGW_LANE_SPIN_AUTO_US=4000`), plain masks, 16 GB mask store, 64 tokens, 3 measured runs after one discarded |
| first use | 416.6 s to the first answer: 358.8 s warm-up (31.2 GB of weights from the provider in about 300 s) and a first TTFT of 56.7 s waiting for the first masks. Client model files: 33 GB |
| link | ping 0.155 ms average; 64-byte TCP round trip 0.08-0.09 ms; one connection 4.96 Gbit/s each way; four connections 11.3-14.9 Gbit/s; MTU 9001 on both ends, path MTU 9001 (DF ping of 8,973 bytes passes); ENA: TSO off (cannot be turned on), GRO on, mq + fq_codel, cubic, adaptive-rx on, rx-usecs 20, tx-usecs 64 |
| provider CPU during a decode | 23-25 % of the 4 vCPUs (15 % user + 10 % system): about one core (`g1/job-013/vmstat.txt`) |
| tooling | `deploy/aws/` (owner `eng32`); new today: `jobs/gpubench.sh`, `maskrate.sh`, `maskprofile.sh`, `nettoggle.sh`, `factorylog.sh`, `kernelbench.sh`, `pybench.sh`, `mask_rate.py`, `xchg_probe.py`; `--preset 32b` in `benchmarks/provider_trip_anatomy.py` |

## The GPU: at the card's memory rate

`benchmarks/provider_trip_anatomy.py --preset 32b` on the L40S beside the idle provider (`g1/job-004`, `g1/job-005`).

Kernel alone, one row, the same weight repeated (device us per launch): qkv (7168 x 5120) 17.4 (best tile 12.5),
o (5120 x 5120) 13.7 (10.9), gate_up (55296 x 5120, 283 MB) 384, down (5120 x 27648, 142 MB) 193, head
(152064 x 5120, 779 MB) 1,044. The three large ones run at 0.75 TB/s, the memory's rate: **31.2 GB per token /
0.75 TB/s = 41.6 ms**. Live: 40.0-40.8 ms per token (156-159 us per trip). No launch configuration changes that
(the sweep's best tiles gain 5 us on qkv and 3 us on o; gate_up, down and the head gain under 2 %).

Trips in decode order over three distinct layers (every weight cold when its trip comes), trip wall time in us:

| prefetch between trips | qkv | o | gate_up | down | head | layer | per token |
|---|---|---|---|---|---|---|---|
| off | 87 | 70 | 442 | 242 | 1,144 | 841 | 55.0 ms |
| first 80 MB (`PGW_SERVICE_LANE_PREFETCH=1`, the default size) | 48 | 44 | 385 | 183 | 1,051 | 660 | 43.3 ms |
| first 160 MB | 48 | 44 | 439 | 241 | 1,133 | 773 | 50.6 ms |
| first 240 MB | 48 | 45 | 454 | 241 | 1,160 | 788 | 51.6 ms |
| first 320 MB | 48 | 45 | 511 | 241 | 1,268 | 845 | 55.3 ms |
| whole weight | 49 | 44 | 512 | 241 | 1,881 | 846 | 56.0 ms |

(300 us between trips; with 600 us the numbers are within 10 us.) The prefetch helps at 32B as it did at 7B, and
its default size is the right one: a larger read pushes out what it just fetched. With it the provider is within
2 ms of the memory floor. Only a card with a higher memory rate, or fewer weight bytes per token, moves this part.
The RTX PRO 6000 could not be measured (no capacity); its kernel presets and `PGW_SERVICE_TRITON_GEMV_TUNE_ROWS`
were therefore not run.

## The lane

### Path test at 32B message sizes without the model

`benchmarks/lane_token_bench.py --model 32b` (the lane agent's version), provider side a stub of 158 us, client
gap 308 us, `--spin-auto-us 4000`, provider read spin 1000, 12 tokens x 5 (us per trip):

| setting | round trip | bytes | lane beyond a plain exchange | trip total | plain trip |
|---|---|---|---|---|---|
| one connection, ring (old bundle) | 69.2 | 146.4 | 28.6 | 710.2 | 373.6 |
| one connection, no provider read spin | 93.8 | 170.1 | 2.3 | 732.2 | 421.9 |
| 4 stripes, no threads (old bundle) | 77.0 | 129.4 | 27.8 | 700.2 | 364.4 |
| one connection, AWS-LC (main@33b0c4f) | 67.2 | 148.3 | 38.8 | 720.3 | 373.5 |
| one connection, ring on both ends (same bundle) | 67.4 | 132.3 | 51.7 | 717.4 | 357.7 |
| 4 stripes, no threads | 68.5 | 156.0 | 17.1 | 707.6 | 382.5 |
| 2 stripes, a thread per stripe on both ends | 72.3 | 147.5 | -14.3 | 671.5 | 377.8 |
| 4 stripes, threads on the client only | 67.7 | 165.0 | -13.3 | 685.4 | 390.7 |
| one connection, ENA defaults (later listener) | 70.3 | 148.8 | 22.3 | 707.4 | 377.1 |
| busy_read = busy_poll = 50 us on both ends | 66.5 | 73.6 | 59.5 | 665.6 | 298.1 |
| coalescing off on both ends (adaptive-rx off, rx-usecs 0, tx-usecs 0) | 70.8 | 75.4 | 44.4 | 656.6 | 304.2 |
| both | 68.8 | 74.3 | 51.8 | 660.9 | 301.1 |
| both, busy 100 us | 66.4 | 77.3 | 42.7 | 652.4 | 301.7 |
| both + 2 stripes with threads (earlier listener) | 72.9 | 83.6 | 28.8 | 651.3 | 314.5 |

* AWS-LC against ring: no difference on this path (717-720 us per trip either way).
* Stripes with a thread per connection take 48 us off a trip in the path test at ENA defaults, but only 3 ms per
  token in the live decode (25 % of requests and 50 % of replies were striped; a lower threshold changed nothing),
  and 8 us per trip once coalescing is off. Not used.
* **Interrupt coalescing off, or busy polling, on both instances takes 75 us off the plain exchange** (bytes 147 ->
  75 us). Either alone gives the whole effect; they do not add; 50 and 100 us are the same. Live: lane 63.8 -> 51.5
  ms per 32B token (chat), 65.9 -> 55.5 (edit); at 7B 23.8 -> 18.2 and 24.5 -> 20.4. The night before judged both
  settings on the 64-byte ping, where they do nothing.
* At rest neither setting costs CPU: the client instance shows 0.00-0.01 % of its CPUs busy, the provider 0.3-0.6 %,
  as at defaults.

Exact settings (root, both instances; `deploy/aws/jobs/tune.sh WHAT="coalesce busypoll"`):

```bash
ethtool -C <device of the route to the peer> adaptive-rx off rx-usecs 0 tx-usecs 0
sysctl -w net.core.busy_read=50 net.core.busy_poll=50
```

Care: the ENA defaults are adaptive-rx on, rx-usecs 20, tx-usecs 64, and restoring only `adaptive-rx on` leaves the
two values at 0 (harmless: with adaptive-rx on they measured the same as the defaults); neither setting survives a
reboot; both are machine-wide.

### Where the per-exchange cost comes from (`deploy/aws/xchg_probe.py`, plain TCP, both ends polling; p50 us)

| exchange | time |
|---|---|
| 64 B each way, back to back | 72-84 |
| 1 KB / 1.4 KB / 3 KB each way | 77-87 |
| 9 KB / 18 KB / 36 KB / 72 KB each way | 92-126 / 105-144 / 128-135 / 170-207 |
| 64 B with a 158 us stub on the server and a 308 us gap on the client | 94-104 |
| 20 KB up, 25 KB down, back to back | 107-118 |
| the same with the server stub only | 106-121 |
| the same with the client gap only | 127-179 (mean 153) |
| the same with both (as a trip) | 130-195 (mean 155) |

No step at one segment or at the MTU: the time grows by about 0.7 us per KB per direction (per-byte stack work
without TSO), and a further 40 us appears when the connection idles between messages, which is what coalescing off
or busy polling removes. One toggle at a time on both ends (trip-like exchange; the base spread is as large as most
effects, so only the path test above is conclusive): slow_start_after_idle=0, fq, pfifo_fast, initcwnd 100, GRO off,
GSO off, bbr, dctcp, autocorking off, RFS, tcp_limit_output_bytes, TCP_QUICKACK, SO_BUSY_POLL, 4 MB buffers: nothing
clear (`c1/job-026`, `c1/job-035`, `c1/job-071`, `c1/job-080`).

## The client

py-spy --native of the decode thread during a 300-token chat answer (main@de03516, 179 ms per token with
py-spy attached; `c1/job-033/profile-b5`), share of the thread's samples and ms per token at that run:

| part | share | ms per token |
|---|---|---|
| waiting for the reply (polling `recv`) | 53.2 % | (lane and GPU) |
| sending the request (TLS records, `writev`) | 9.4 % | 16.8 (counted in the lane part) |
| attention | 8.3 % | 14.9 |
| prepare (mask and quantise) | 7.2 % | 12.9 |
| finish (unmask, checks) | 6.4 % | 11.5 |
| mask leases and store | 4.8 % | 8.6 |
| Python and other | 4.2 % | 7.5 |
| SiLU / MLP float | 2.6 % | 4.7 |
| LM head and sampling | 1.8 % | 3.2 |
| decode driver | 1.2 % | 2.2 |
| noise monitor | 1.0 % | 1.8 |

`benchmarks/decode_cpu_bench.py --preset 32b --layers 4 --local off --breakdown` does not reproduce the live client
(12.1 ms per 4 layers, 188 ms per token extrapolated, against 46-52 ms live; `c1/job-013`): not usable at 32B as is.

When the factory produces during a run (the edit prompt uses more slots) the client part rises by 6-10 ms per token.

## Mask supply

* A slot is 19.2 MB (19.3 MB on disk). One stream at 7 tokens/s needs 7 slots/s plus the prompt.
* Live factory with the AMX kernel and fused check (second pair, c7i, 12 threads, idle client; `c3/job-019`,
  `c3/job-022`): **18.6 slots/s** when the start chose the native kernel ("128 slots in 6.87s; rng 0.33, gemm 3.75,
  check 0.50, write 3.34"), 12.3 when it chose torch int8 (10.43 s; gemm 5.51, check 2.28, write 3.26): on this CPU
  the start-up gate still flipped between the two, and the int8 path has no fused check. Write is now half a segment
  on the gp3 volume; `PGW_MASKSTORE_EARLY_WRITEBACK=1` showed no gain in the live write time.
* Before the kernel work (first pair, c8i), idle supply with the profile's 12 threads: **5.33 slots/s** (128-slot segments every 24.0 s), the
  same with `PGW_MASK_AUTOSCALE=0` (5.31-5.39) and on main with 9f7fb1a (5.33). With all 31 threads: 6.2. The stock
  fell by 100-350 slots in every 5-minute decode stage: **supply bounds a long answer** at these speeds, and
  speculation more so.
* The factory's own line for a segment (main with 9f7fb1a): 128 slots in 24.07 s = rng 0.46 + gemm 17.3 + check 4.1 +
  write 3.25 s. Its kernel was `avx512vnni` although the CPU has AMX.
* Factory starts in the day's logs (`c1/job-059`): 28 starts for 137 committed segments; in decode stages one scaling
  restart to a fleet of 2 workers 2-4 minutes after each client start; a start takes about 39 s before its first
  segment (the pack is verified in full). A py-spy sample taken in that window showed 76 % of the time in the LM
  head's quantisation: a start-up cost, not a per-segment one (`c1/job-038`).
* Each provider restart makes a new key and leaves the old session's mask store behind: 24 GB of sessions next to
  33 GB of model files on this 61 GB machine. Old sessions were deleted before each restart from then on.

Kernel (`benchmarks/factory_kernel_bench.py`, 32B shapes, 128 slots; GMAC/s and slots/s of the kernel alone):

| code | backend | 12 threads | 24 threads |
|---|---|---|---|
| main@8130395 (`c1/job-077`) | native avx512vnni (what `auto` chose) | 338 (10.8 slots/s) | 383 (12.3) |
| | torch int8 (AMX) | 1,418 (45.4) | 1,308 (41.9) |
| | float64 | 247 (7.9) | 233 (7.5) |
| main@005bff1 (`c1/job-083`) | native AMX | 1,127 (36.1) | 1,563 (50.1) |
| | native AMX, `PGW_RINGMM_AMX_KS=4` | 1,409 (45.1) | 1,696 (54.4) |
| | torch int8 | 1,396 (44.7) | 1,316 (42.2) |
| main@c30c762, three starts (`c1/job-087..089`) | auto = native AMX every time | 1,507-1,531 (48.3-49.1) | 1,746-1,774 (56.0-56.8) |

On 005bff1 the `auto` gate flipped between native and torch int8 from start to start (1,143 against 1,153, then 974
against 1,148 GMAC/s); on c30c762 it chose native AMX in three of three starts.

Segment path without a model (`benchmarks/factory_segment_bench.py --layers 4`, main@b39f52c, scaled to 64 layers;
`c1/job-091..096`), slots/s:

| variant | 12 threads | 16 | 24 |
|---|---|---|---|
| weights from a file, store in /dev/shm | 18.5 | 17.0 | 26.1 |
| weights in memory | 19.9 | 18.2 | 27.6 |
| no store | 18.6 | 16.7 | 24.9 |
| `PGW_FACTORY_FUSED_CHECKS=1` | 20.7 | 21.3 | 29.9 |
| store on the EBS volume | 15.9 | 15.3 | 22.1 |

| main with a62c85b (one-pass check, buffers reused; `c1/job-099`), store in /dev/shm | 29.1 | 28.8 | 26.6 |
| the same, store on the EBS volume (`c1/job-100`) | 25.8 | 23.2 | 22.6 |

At 12 threads a segment went from 6.9 s (rng 0.34 + gemm 2.98 + check 3.46 + write 1.18) to 4.4 s (0.27 + 2.39 + 1.68 +
1.04); more than 12 threads no longer helps, and on EBS the write (1.9 s) is as large as the check. On the final head (fused check; `c2/job-004..007`): 30.9 / 37.6 / 36.1 slots/s in memory at 12 / 16 / 24 threads,
27.4 / 28.1 / 29.4 on EBS, 30.6 / 32.5 / 33.0 on EBS with early writeback. Live: 18.6 slots/s (above).

## Not done, not tested

* **The RTX PRO 6000 (g7e.2xlarge): no capacity at any time** it was tried (11:56-12:23 and 15:16 onwards, zones a,
  b, c, every 25-45 s; always `InsufficientInstanceCapacity`, never a quota error). Its kernel tuning, memory rate and
  every 32B number on it: not measured.
* **From 15:09 to 16:41 UTC there was no GPU instance at all.** The first L40S was terminated for the g7e attempt
  (the G quota was 8 vCPUs then) and no type had capacity until a g6e.xlarge launched in us-east-2b at 16:41. That
  one was released at 18:07 for the owner's 7B test kit, the only other use of the account's GPU capacity.
* Not measured for lack of GPU time: 32B on the newest head with `PGW_DECODE_PROFILE=1`; the lane's streaming writes
  (d9684cb); the factory-yield build; a network-optimised client (c7in / c6in); a g6e.2xlarge provider; the row split
  over two or four providers; the fixes to the automatic profile and the store size guard; 32B and 14B on a c8i
  client with the newest code (the second pair's client was a c7i).
* A mask box instance: not launched (the kernel work made the local factory 5 times faster in the segment bench).
* The provider's few-row kernel presets at 32B shapes; speculation on the chat prompt; more than one stream.
* `decode_cpu_bench.py` at 32B shapes does not match the live client and was not fixed.

## Dollars

On-demand prices, us-east-2 (third-party mirrors of the AWS list: aws-pricing.com, vantage, devzero, cloud-mercato):
g7e.2xlarge $3.3631/h, g7e.4xlarge $3.9982, g6e.4xlarge $3.0042, g6e.2xlarge $2.2421, g6e.xlarge $1.861,
c8i.8xlarge $1.4994.

Spent by the tool's record at 18:15 UTC: **about $15.9** (g6e.xlarge 12:24-15:09 and 16:41-18:07, c8i.8xlarge
12:24-16:17 and 16:28-16:43, c7i.8xlarge from 16:49; EBS gp3 and S3 add well under $1). Cap: $40, raised to $60
during the day.
