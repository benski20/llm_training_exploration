# What an extra row per pass costs the client, 2026-12-01

Machine: 4 shared vCPUs (AVX-512), 15 GB, other jobs running the whole time (load 1-5). Nothing here ran on a GPU,
over a network or at 7B weights: `benchmarks/decode_cpu_bench.py` builds two decoder layers with Qwen2.5-7B's widths
and an 8192-token vocabulary, the provider is a stub in another process that answers at once, and the draft source
is a stand-in that costs nothing and whose drafts the target rejects (one token per pass, the work of R rows).
Run-to-run scatter is 15-30 %; `before` and `after` were not measured at the same hour. Treat differences below
20 % as not shown.

    PGW_BENCH_VOCAB=8192 PYTHONPATH=src python benchmarks/decode_cpu_bench.py --preset 7b --layers 2 --local off \
        --masked-head --float-ops native --lane-proc --native-env --prime --wnorm-frac 0.3 --tokens 32 --repeat 3 \
        --spin-auto-us 400 --rows R --spec-mode chain|draft_head|tree [--window 8 --window-ahead --breakdown]

Files: `before_*.json` (the tree before this work, one run each), `after_rows_7b_shapes.json` (best of up to four
interleaved runs per cell, with every run's client time), `draft_llamacpp_*.json` (the draft model).

## 1. Why rows 2 and later cost more than row 1

| cause | where | size |
|---|---|---|
| the noise monitor's sampled inspection ran on torch's thread pool above 32768 values, i.e. from 2 rows of the MLP input | Python, per sampled trip (5 % of trips) | per sampled call of the widest linear: 0.45 ms at 1 row; at 2 / 3 / 4 rows 0.9 / 1.4 / 1.4 ms with torch on one thread, **4 / 35 / 70 ms** with torch's 4 threads on this busy machine. Now 0.17 / 0.33 / 0.46 / 0.50 ms |
| a trip whose rows span two chunks of the mask store copied its `W r` byte by byte before the unmask | native finish, every linear | a quarter of all trips at 2 rows, half at 3-4 (store chunks hold 4 rows at 7B). gate_up finish 51 / 161 / 338 / 535 us at 1-4 rows, now 56 / 106 / 167 / 222 |
| token-tree passes (`engine`, `tree`) were not on the native driver | Python per trip | client per 2-layer pass at 2 / 3 / 4 rows 5.8 / 8.8 / 8.7 ms, now 4.2 / 5.5 / 7.0 |
| passes of 4 or more rows were not on the native driver at 7B widths (noise-monitor block rule) | Python per trip | chain at 4 rows 9.6 ms per 2-layer pass, now 6.4 |
| mask leases: one new lease per linear every 8 rows (6 for gate_up), about 0.19 ms each on the pass's thread | Python | 14 per row at 28 layers: 2.7 ms per row per pass (the lead's live profile). **Not fixed** |
| the element-wise work itself is linear in rows | native | per layer and row: quantize + mask + pack 85 us, deriving `r` 59 us (or a helper thread that costs 16 us per trip to wake), unmask 45 us, prime check 31 us, SiLU 44 us (31 with AVX-512), attention 12 us |
| the native pool (`PGW_TRIP_SPLIT`, `PGW_POOL_ACTIVE_SPIN_US`) | native | makes it worse on shared cores: gate_up finish at 2 rows 138 -> 375 us, down prepare 139 -> 553 us |
| the draft model's threads on shared cores | llama.cpp | section 3 |

Not the cause: page faults (20 per pass), cache size, the lane (an extra row costs the stub lane 0.1 ms per pass).

## 2. Client time per pass and per kind of trip, after

Microseconds per trip (prepare + finish + the float work after it) and milliseconds per 2-layer pass; `leases` to
`sampling` are the Python around the driver on the pass's thread.

| mode | rows | client ms | layer us | qkv | o | gate_up | down | leases ms | noise ms | head prepare ms | sampling ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chain | 1 | 3.03 | 379 | 80 | 46 | 107 | 145 | 0.44 | 0.09 | 0.20 | 0.07 |
| chain | 2 | 3.89 | 559 | 102 | 61 | 186 | 210 | 0.64 | 0.09 | 0.32 | 0.10 |
| draft_head | 2 | 4.88 | 641 | 118 | 69 | 215 | 238 | 0.74 | 0.16 | 0.41 | 0.11 |
| tree | 2 | 4.17 | 600 | 109 | 63 | 200 | 228 | 0.63 | 0.17 | 0.30 | 0.09 |
| chain | 3 | 5.15 | 817 | 137 | 80 | 297 | 303 | 0.92 | 0.14 | 0.46 | 0.13 |
| draft_head | 3 | 6.49 | 945 | 162 | 96 | 338 | 349 | 1.10 | 0.16 | 0.57 | 0.16 |
| tree | 3 | 5.50 | 827 | 145 | 83 | 290 | 310 | 0.96 | 0.11 | 0.51 | 0.13 |
| chain | 4 | 6.41 | 1100 | 168 | 100 | 390 | 441 | 1.29 | 0.22 | 0.56 | 0.17 |
| draft_head | 4 | 7.87 | 1223 | 185 | 106 | 433 | 499 | 1.60 | 0.26 | 0.72 | 0.20 |
| tree | 4 | 7.02 | 1179 | 183 | 107 | 426 | 464 | 1.42 | 0.14 | 0.64 | 0.14 |

`draft_head` and `tree` differ from `chain` by scatter only (one run of `draft_head` per cell); all three are on
the native driver. The head trip itself is not: it runs through Python, and at the real vocabulary its finish is
152064 values per row (not measured after the changes: the full-vocabulary pack was deleted to save disk; before
them an extra row cost 1.9 ms outside the layers at the full vocabulary).

Before, same shapes (one run each, a quieter hour): layer 319 / 565 / 1002 us at 1 / 2 / 3 rows, chain at 4 rows and
every tree pass off the driver.

**Against the target** (row 2 and later at most 40 % of row 1): not met. In the layers' native work a further
row costs 180 / 258 / 283 us against 379 for the first: 47-75 % (before: 77-135 %, and far more for trees and
4 rows). A quiet pair of runs before the AVX-512 build gave 395 / 630 / 896 / 1159 us (60-67 %). What is left is
element-wise work in proportion to the rows; getting under 40 % needs the prepare kernel (quantize, mask, pack:
the largest item) roughly twice as fast, or `r` derived for whole passes off the pass's thread, plus leases that do
not cost Python per row.

## 3. The draft model (llama.cpp, Qwen2.5-0.5B q8_0, 600-token context, one accepted token then k drafts)

| threads | quiet, ms per drafted token | beside 4 busy threads on the 4 vCPUs |
|---|---|---|
| 1 | 47 | 73-95 |
| 2 | 25 | 62-98 |
| 4 | 14.6 (37-65 when another job took a core) | **3800-4900** |

llama.cpp's threads wait busily; when they share cores the step time collapses. The live 45-50 ms per drafted
token beside 12 mask threads is what one thread achieves here: the draft model is not getting its four cores.
Eight threads could not be measured on four vCPUs (expect under 10 ms if 4 -> 8 scales as 2 -> 4 did).
`PGW_DRAFT_CPUS` (new) pins the draft model's threads; the mask factory's threads must stay off those CPUs.

`engine_draft_ahead` for `"draft"` / `"tree"`: not built. A miss would leave such a pass with filler rows only;
`speculation="engine"` with `engine_draft_model` and `engine_draft_ahead` is that mode with the head and the
lookup filling the misses, so it is the better form of the same thing.

Head and lookup without a draft model against the draft model (tokens per pass from
`../spec-engine-20261201`, chat; client cost per pass from `docs/sdk/configuration.md` and the table above):

| source | R=2 | R=3 | R=4 | client cost per pass |
|---|---|---|---|---|
| head + lookup (`draft_head`, `engine`) | 1.43 | 1.62-1.64 | 1.71-1.74 (0.5B replay) | 1.2 ms per draft row, on the pass's thread |
| draft model in series (`draft`, `engine` + draft model) | 1.75 | 2.31 | 2.77 (3B replay) | 15 ms per draft row on 4 cores of its own, 45-50 ms on shared cores |
| draft model ahead (`engine_draft_ahead`) | between the two rows above | | | nothing in series when it has its cores |

## 4. Tokens per second on the AWS path

Live figures from the lead on 2026-12-01 (c8i client, 113 trips per pass): speculation off 20.0 tokens/s with a
client time of 18.5 ms per pass; client 43.7 ms at 2 rows and 58.0 ms at 3 rows with `draft_head`; lane +8 to +10
ms per extra row; GPU 12.8 ms, +4.1 ms for row 2, +1.2 to +1.5 after.

This machine's numbers scaled to 28 layers do not reproduce the live step from 1 to 2 rows. They give for row 2:
layers +5.0 ms, leases +2.7, head trip and sampling +0.6, the draft head 1.2, noise +0.3, about 10 ms where 25
were measured. Candidates for the rest, none measured here: the pass gap floor of strict speculation
(`spec_pass_gap_ms` = 8 ms: a pass starts no earlier than 8 ms after the previous one ended, so up to 8 ms where
the client's own work between passes is shorter; a privacy setting, see `Engine._pace_strict_passes`); torch's
thread pool under the sampler and the draft head (every call on more than 32768 values, per row); the LM head
trip's finish on the native pool (fixed in cc75223, later than the live bundle); mask supply at twice the row rate
(a session waiting for its next chunk counts as client time).

| setting | tokens per pass | pass now, ms (GPU + lane + client) | tokens/s now | client needed for 25 tokens/s |
|---|---|---|---|---|
| off | 1.0 | 12.8 + 22 + 18.5 = 53 (50 live) | 20.0 live | 5 ms |
| `draft_head`, 2 rows | 1.43 | 16.9 + 31 + 43.7 = 92 | 15.6 | 9 ms |
| `engine` + draft model ahead, 2 rows | 1.43-1.75 | 92 | 15.6-19.0 | 9-22 ms |
| `draft_head`, 3 rows | 1.62 | 18.3 + 41 + 58 = 117 | 13.8 | 6 ms |
| `engine` + draft model ahead, 3 rows | 1.62-2.31 | 117 | 13.8-19.7 | 6-33 ms |
| `engine` + draft model ahead, 4 rows | 1.71-2.77 | about 141 (client 70) | 12.1-19.6 | 0-41 ms |

No setting reaches 25 tokens/s with the client times measured live, and none beats speculation off. The setting
that could: `speculation="engine"`, `spec_rows=3`, `engine_draft_model` with `engine_draft_ahead`, the draft model
on four cores of its own, if it keeps about 2.3 tokens per pass and the client comes down from 58 to about 33 ms
per pass, i.e. rows 2 and 3 at +7 ms each on top of 18.5. With this work an extra row costs about +10 ms by this
machine's numbers (layers 5-7, leases 2.7, the rest 2), so that needs the leases out of Python and the pass gap
looked at as well. At 2 rows the draft model must hold 1.75 tokens per pass with a client of 22 ms: an extra row
at +3.5 ms, not in reach.
