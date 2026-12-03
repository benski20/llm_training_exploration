# Plain mask factory: one process with threads against a process per core (2026-12-03)

## AWS, measured (one run each)

c7i.8xlarge client (32 vCPU, 16 cores, AMX, 61 GB), L40S provider in the same zone, Qwen2.5 7B, same-zone profile
(12 mask cores), a cold request of 3,999 prompt + 256 answer tokens, stock target 5,120 slots.
`deploy/aws/jobs/hemasks.sh`, `SCHEMES=plain,plain:1:12` at commit c102339, where `plain` was 12 x 1.
Log: `aws-c7i8xlarge-7b-job004.log`.

| | 12 processes x 1 thread | 1 process x 12 threads |
|---|---|---|
| wait for masks (cold, 4,255 slots) | 59.9 s | 70.8 s |
| fill while waiting | 74.6 slots/s | 62.1 slots/s |
| first masks after | 20.6 s | 6.0 s |
| prompt pass, cold / masks in stock | 214.6 / 204.9 s | 174.0 / 165.1 s |
| decode after the long prompt | 9.94 tokens/s | 10.65 tokens/s |
| short answer while the stock refills | 8.05 tokens/s | 16.7 tokens/s |
| short answer, factory paused | 8.6 tokens/s | 18.5 tokens/s |
| refill between requests | 93.9 slots/s | 34.6 slots/s |

Answers bit-identical between the two. Twelve processes shorten the wait for masks by 11 s and cost 40 s of
prompt pass and half of a short answer's speed, also while they are paused. So the default stays one process
with a thread per mask core; `mask_per_core` (`PGW_MASK_PER_CORE=1`) is the opt-in.

Why the paused processes cost speed is not established. The same comparison on the tiny test model on this
machine (12 x 1 against 1 x 3, factory paused, `he_masks_bench.py --local-pack`) shows no difference (58.8
tokens/s both), so it is not the workers' polling or the store's locks. Not ruled out: memory (twelve processes
beside a 32 GB stock and 11 GB of model files on 61 GB push masks or weights out of the page cache), which this
machine cannot reproduce.

An earlier run (job 002, before c102339) had the run-time scaler restart the factory during the cold fill
("1 x 12 -> 2 x 12", and explicit 4 x 4 and 8 x 2 replaced by 2 x 12). The scaler now counts cores, not
hyperthreads, and keeps the number of processes.

## This machine, measured (4 cores, AMX, no hyperthreads, shared; store in /dev/shm)

The SDK's factory child (`benchmarks/mask_workers_bench.py`), slots/s once every process is past its first
segment. 7B shape: one synthetic decoder layer of the 7B widths, scaled by 1/28, no masked head.

| layout (processes x threads) | 7B shape | 0.5B real pack, masked head |
|---|---|---|
| 1 x 1 | 38.6 | 214 |
| 1 x 3 | 82.1 | 255 |
| 1 x 4 | 91.9 | |
| 2 x 1 | 89.7 | 414 |
| 3 x 1 | 116.1 | 542 |
| 4 x 1 | 122.7 | 653 |

CPU per slot at the 7B shape: 33 to 37 ms. Private memory per process at 0.5B: 500 to 630 MB.
The effect of the factory on a decode was not measured here (the stand-in run of `--decode` was killed with the
container and is untested); the AWS table above is the measurement.
