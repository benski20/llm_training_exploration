# Request-aware mask production (`PGW_MASK_YIELD`), 2026-12-01

What it was built for (live, AWS, Qwen2.5-32B, c7i.8xlarge client, same zone, factory on 12 threads on its own
cores, an earlier build): 6.75 tokens/s beside a producing plain-mask factory (148.1 ms per token = GPU 40.7 +
lane 57.8 + client 49.8) against 7.52 with the factory idle (132.9 = 40.0 + 56.2 + 39.3).

## 0. Live result and the rule that follows (2026-12-01, L40S provider + c7i.8xlarge client, same zone)

Speculation off, the factory producing throughout, answers bit-identical in every run. Per token: total = GPU +
lane + client, in ms.

| model | CPU idle states | `PGW_MASK_YIELD=0` | `PGW_MASK_YIELD=1` |
|---|---|---|---|
| Qwen2.5-14B | held (same-zone profile) | 14.08 tok/s (71.0 = 15.6 + 34.2 + 21.4) | 14.62 tok/s (68.4 = 15.5 + 33.2 + 19.9) |
| Qwen2.5-32B | held (same-zone profile) | 7.66 tok/s (130.5 = 40.9 + 53.4 + 38.2) | 7.67 tok/s (130.4 = 40.9 + 52.9 + 36.7) |
| Qwen2.5-14B | not held (standard profile) | 13.37 tok/s (74.8 = 16.0 + 40.4 + 18.1) | 10.44 tok/s (95.8 = 15.6 + 61.5 + 19.9) |

A 600-token answer that started with 250 slots in stock (32B, `--admission overcommit`) completed with the
policy on and off (12.05 / 11.99 tok/s), without a stall.

Reading: with the idle states held, yielding gives 2.6 ms per token at 14B and nothing measurable at 32B (the
client part falls by 1.5 ms, inside the run-to-run scatter of the total): far less than the 20 % of the earlier
finding. Without the hold, yielding costs 21 ms per token, all of it in the lane: a held factory leaves the
machine quiet, cores drop into idle states, and every reply wakes a sleeping core.

The rule since then: `mask_yield` unset is automatic, on only while the CPU idle states are held for the client
process (`pgw.core.latency.idle_held`: this process's hold from the same-zone profile, the `pgw sdk hold-idle`
helper, or a machine with no deep idle state; looked at again every 5 s), off otherwise. `PGW_MASK_YIELD=1`
forces it on, `=0` off. The alternative (never pausing fully where the hold is missing, only slowing) was not
taken: this machine exposes no CPU idle states, so its neutrality could not be measured here.

## 1. This machine: the mechanism works, the contention does not show here

Machine: 4 shared vCPUs (Xeon, 2.3 GHz, one 504 MB L3), 15 GB, other jobs running the whole time. No GPU, no
network, no 32B weights. `benchmarks/mask_yield_bench.py` runs the factory's real segment path at 32B widths
(2 layers, 128-slot segments, 2 threads on CPUs 0-1, the factory's throttle and yield gate) in one process and
`benchmarks/decode_cpu_bench.py` at 32B widths (2 layers, CPUs 2-3) beside it, five interleaved rounds:

    PGW_BENCH_VOCAB=8192 PYTHONPATH=$PWD/src python benchmarks/mask_yield_bench.py --shape 32b --factory-threads 2 \
        --factory-cpus 0-1 --decode-cpus 2-3 --rounds 5 --gap-s 4 --work /dev/shm/yield-bench --json out.json -- \
        --preset 32b --layers 2 --local off --masked-head --float-ops native --lane-proc --native-env --prime \
        --wnorm-frac 0.3 --tokens 64 --repeat 3 --service-delay-ms 0.2 --window 8 --window-ahead --chunked

| condition | decode native time per round trip, median (best) | wall per token, median (best) | factory during the decode | factory in the gaps |
|---|---|---|---|---|
| `alone` (factory process stopped) | 148.7 us (129.1) | 7.67 ms (7.57) | 0 | 288 |
| `beside` (no directive: `PGW_MASK_YIELD=0`) | 139.8 us (125.5) | 7.35 ms (7.20) | 281 | 256 |
| `pause` (directive `threads = 0`) | 132.6 us (127.9) | 7.72 ms (7.21) | 0 (paused 13.3-16.8 s of 13.3-16.8 s) | 245 |
| `slow` (directive `threads = 1` of 2) | 133.8 us (127.6) | 8.03 ms (7.12) | 184 | 288 |

Factory figures are slot-equivalents of its two layers per second (divide by 32 for whole-model slots: 8.8
slots/s on two threads). Raw rows: `yield32b-2x2.json`.

What this shows: the directive is obeyed (a paused factory makes nothing for the whole decode and is back at
full rate in the gap; one thread of two makes 65 % of the full rate). What it does **not** show: the decode's
time per round trip is the same in all four conditions within this machine's scatter (the `alone` runs range
from 129 to 154 us). Two factory threads do not saturate this host's memory, and a two-layer decode touches
0.6 MB of masks per token, which stays in cache; the live decode streams about 19 MB of masks per token through
64 layers. The 20 % of the live finding cannot be reproduced on this machine, so the recovery has to be
measured live (section 3).

## 2. Soak with the tiny test model (a real provider process on loopback)

`tests/sdk/test_maskyield.py::test_soak_long_answers_outlast_the_stock_with_the_factory_yielding`: a stock of 448
slots, answers of 180 tokens (`mask_admission="overcommit"`), three back to back and then three at once (570 slots
against the 448 in stock). All answers complete and are identical between the three clients:

| client | 6 answers | factory paused | slowed | made while requests ran | lowest stock | released to full rate |
|---|---|---|---|---|---|---|
| default | 16.4 s | 5.8 s (3 pauses) | 704 slots on 1 of 2 threads | 992 of 1728 slots | 218 | once |
| `mask_yield_reserve_slots=0` | 15.4 s | 9.2 s (5 pauses) | 0 | 790 of 1728 | 45 | 2 times |
| `mask_yield=False` | 15.5 s | - | - | - | - | - |

The tiny model's factory makes 2100-4100 slots/s against 100 taken, so the wall times say nothing about speed;
the run shows that long answers that outlast the stock complete with the factory paced, and that it produces
during the requests when it has to.

A simulation of the policy at the live figures (factory 18.6 slots/s on 12 threads, 128-slot segments, 7.5
tokens/s per stream) is in the same test file: a 600-token answer against a stock of 380 never waits for a mask
and the factory runs on 4-9 of its 12 threads; two streams, and one stream with speculation rows, never wait;
three streams with speculation rows (33.75 slots/s, above the factory's capacity) wait no longer than with the
policy off.

## 3. Live A/B (for the AWS engineer)

`deploy/aws/jobs/bench.sh` passes any `PGW_*` variable to the client. The same provider, the same client, the
jobs below. With `STORE_GB=20` the stock target at 32B is about 1040 slots; `--max-fill-slots 600` starts the
answers at 600 slots, so the factory has about 440 slots to make and is producing through all four answers of a
stage (64 tokens each) when it is not held back:

    # A: factory producing beside the decode (the 6.75 tokens/s condition)
    $A job c1 deploy/aws/jobs/bench.sh --var PEER=<peer> --var MODEL=qwen2.5-32b-instruct --var NAME=yield-off \
        --var SPEC=off --var STAGES=spec --var PROMPTS=chat --var TOKENS=64 --var RUNS=3 --var STORE_GB=20 \
        --var 'EXTRA=--max-fill-slots 600' --var PGW_MASK_YIELD=0 <the usual variables of a 32B bench>
    # B: the same with the policy on (the default)
    ... --var NAME=yield-on --var PGW_MASK_YIELD=1
    # C: a 600-token answer that outlasts the stock in hand (250 slots when it starts): policy on, then off
    ... --var NAME=yield-long-on --var TOKENS=600 --var RUNS=1 --var PGW_MASK_YIELD=1 \
        --var 'EXTRA=--max-fill-slots 250 --admission overcommit'
    ... --var NAME=yield-long-off --var TOKENS=600 --var RUNS=1 --var PGW_MASK_YIELD=0 \
        --var 'EXTRA=--max-fill-slots 250 --admission overcommit'

(`--admission overcommit` in C: with the default admission a request waits until the stock covers its whole
`max_tokens`, so an answer never outlasts the stock. Use a fresh `CACHE` directory, or let the stock drain,
between jobs: a stock left full by the previous job leaves the factory idle. `PGW_MASK_YIELD_RESERVE_SLOTS=0`
makes the factory pause whenever the running answers are covered, without keeping stock for the next request.)

Each run row of `results.json` carries `mask_yield`: `paused_s`, `slowed_s`, `slots_during_requests` (what the
factory made while that answer ran), `full_overrides`, `stock_low_slots`; the stage carries the totals. Expect in
B: `paused_s` about the answer's length and `slots_during_requests` near 0 for the first answers (the later
ones are slowed once the stock is under the next request's size plus about 90 slots), with `decode_tok_s` at
the idle-factory figure; in C with the policy on: `slowed_s` > 0, `slots_during_requests` of a few hundred, no
error, `stock_after` above 0, and `decode_tok_s` between A's and B's.
The Rust extensions need no rebuild for this change.
