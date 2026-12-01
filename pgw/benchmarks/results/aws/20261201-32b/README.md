# Qwen2.5-32B on AWS, client in the provider's availability zone (us-east-2a, 2026-12-01, day)

Live runs of the shipped additive-mask protocol (cryptographic mode) at Qwen2.5-32B-Instruct through the
measurement-only preview (`PGW_SDK_PREVIEW_MODELS=qwen2.5-32b-instruct`), standard schedule (257 round trips per
token), client library on a CPU instance in the **same zone and subnet** as the GPU instance, no placement group.
Start: 5.17 tokens/s the night before ([20261201-useast2-7b](../20261201-useast2-7b/README.md)). Target: 15-20.

**Result so far: 7.17 tokens/s on chat, 6.54-6.73 on the edit prompt (speculation off, bit-identical), 7.82 on the
edit prompt with the engine at 2 rows.** Per token at 7.17: 139.4 ms = GPU 40.1 + lane 53.4 + client 46.5.
The target was not reached. The GPU part is the L40S's memory rate and did not move; the card that would move it
(g7e.2xlarge, RTX PRO 6000 Blackwell) had no capacity all day.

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

## What ran

| | |
|---|---|
| when (UTC) | 12:24 - (see "Dollars") |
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
* Idle supply of this client with the profile's 12 threads: **5.33 slots/s** (128-slot segments every 24.0 s), the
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
1.04); more than 12 threads no longer helps, and on EBS the write (1.9 s) is as large as the check. **The live
factory rate with these changes was not measured** (no GPU instance after 15:09, see below): 5.33 slots/s is the
last live number.

## Not done, not tested

* **The RTX PRO 6000 (g7e.2xlarge): no capacity at any time** it was tried (11:56-12:23 and 15:16 onwards, zones a,
  b, c, every 25-45 s; always `InsufficientInstanceCapacity`, never a quota error). Its kernel tuning, memory rate and
  every 32B number on it: not measured.
* **After 15:09 UTC there was no GPU instance at all.** The L40S was terminated for the g7e attempt (the G quota was
  8 vCPUs then) and neither it nor any other type (g6e.xlarge, 2xlarge, 4xlarge, g7e.2xlarge, 4xlarge) had capacity
  afterwards. Not measured because of that: the automatic NIC settings of the same-zone profile (35aee03) on real ENA
  cards; the live factory rate with the AMX kernel and the one-pass check; the client share after the int8 gate
  change; the engine on the edit prompt with a full mask stock; Qwen2.5-14B; the row split over two or four
  providers; ENA allowance counters during a decode.
* A mask box instance: not launched (the kernel work made the local factory 5 times faster in the segment bench).
* The provider's few-row kernel presets at 32B shapes; speculation on the chat prompt; more than one stream.
* `decode_cpu_bench.py` at 32B shapes does not match the live client and was not fixed.

## Dollars

On-demand prices, us-east-2 (third-party mirrors of the AWS list: aws-pricing.com, vantage, devzero, cloud-mercato):
g7e.2xlarge $3.3631/h, g7e.4xlarge $3.9982, g6e.4xlarge $3.0042, g6e.2xlarge $2.2421, g6e.xlarge $1.861,
c8i.8xlarge $1.4994.

Spent by the tool's record: see the last line of this section (g6e.xlarge 12:24-15:09, c8i.8xlarge 12:24-16:17; EBS
gp3 and S3 add well under $1). Cap: $40, raised to $60 during the day.
