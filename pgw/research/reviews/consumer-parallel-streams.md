# Consumer devices: several answer streams of one user in one pass (outline-then-expand, alternatives, sub-tasks)

Date: 2026-11-28. Scope (from the coordinator): over a consumer link one decode pass is round-trip bound (fused2,
2L trips; 7B at RTT 20 ms: 0.87 tok/s [est, `round_trip_model.py`]) and the round-trip count per pass is proven
minimal under the constraints (plaintext only on the device, light client, no speculation, no retraining, no
trusted hardware, no second party; `mask-conversion-algebra.md`). A pass of R rows costs about the trips and RTT
of one row; only bytes and GPU time grow (rows curve 1 / 1.62 / 2.83 / 5.37 at 1 / 2 / 4 / 8 rows [measured, H100,
`consumer-round-trips.md`]). This review evaluates the one lever left inside the constraints: **K independent token
streams of the same user decoded in one pass** — every row a real token of its own stream, nothing drafted or
rejected, each stream exact with respect to the model. The design-search sibling (`consumer-design-search.md`,
`research/design_search/fanout_engine.py`) showed lockstep fan-out on the fused2 engine is exact with 2L trips at
any width; this review adds what the streams should *be* for one user (quality), what it buys on real home links
(speed, bytes), how to hide the structure (leakage), and the engine and client pieces (shared-prefix branches,
fixed-width padding, the orchestrator).

Every number is marked **[measured]** (run here or on Kaggle for this review), **[est]** (model output from measured
inputs, or an assumption) or **[pub]** (published).

## 0. Summary

**Quality (prompting only, Qwen2.5-0.5B / 1.5B-Instruct and Qwen3-1.7B non-thinking, 42 tasks, judge-free
metrics plus a Qwen2.5-7B-Instruct pairwise judge; all [measured], Kaggle T4).** At this model size,
outline-then-expand (Skeleton-of-Thought) is **at best neutral on lists and how-tos, worse on multi-part questions,
and broken on reasoning and code**:

| task type | best SoT setting (Qwen2.5-1.5B, shared-system-prompt variant) | verdict |
|---|---|---|
| lists (8) | coverage of reference points 0.89 vs 0.85 sequential (SoT better 3, tie 4, worse 1); 7B judge: 0 SoT wins, 7 ties, 1 sequential | works (neutral to slightly better) |
| how-tos (6) | 0.78 vs 0.80 (3 / 0 / 3); judge 0 / 4 ties / 2 | neutral to slightly worse |
| multi-part (6) | 0.93 vs 0.97 (1 / 3 / 2); judge 0 / 2 / 4 | worse |
| reasoning (12 word problems) | exact match 7/12 vs 10/12 (other settings 1-3/12) | fails (steps cannot see each other) |
| code (10 MBPP) | tests pass 0/10 vs 5/10 | fails (fragments do not assemble) |

The other two models do worse with SoT everywhere (0.5B: lists 0.66-0.82 vs 0.86; Qwen3-1.7B: lists 0.70 vs 0.96, it
rewrites the whole answer in each branch: 4-gram redundancy 0.35 vs 0.002), and the 7B judge preferred the
sequential answer or tied on every one of the 120 descriptive pairs (no SoT win). **Where quality is unchanged by
construction** — K alternative replies, an agent's independent sub-tasks, self-consistency votes (K = 4 sampled
answers, majority: 9-12/12 on reasoning, equal to or one better than a single sample) — the same lever applies
with no quality question at all; that is where it should be used first. SoT itself: opt-in, for list-like
questions, with a model that follows "write only point N" (Qwen2.5-1.5B did with the short prompts; larger models
are expected to do better [pub: SoT reports neutral-to-better quality on generic and knowledge questions with 7B-70B
and API models], not measured here).

**Speed (7B, RTT 20 ms; fused2 folded, K56 wire: 5.8 MB up + 10.8 MB down per row per pass; stock masks).**

| link | 1 row | K = 2 | K = 4 | K = 8 | best K for one list answer (completion time vs sequential) |
|---|---|---|---|---|---|
| no link term (bandwidth unconstrained) | 0.87 tok/s | 1.70 | 3.26 | 6.06 | 8 |
| fibre 1000/1000 | 0.77 | 1.37 | 2.22 | **3.24** | **8: 356 s vs 569 s (1.60x), 1.50 answer tok/s** |
| fibre 100/100 | 0.39 | 0.49 | 0.58 | 0.63 | 1 (SoT 1.4-1.5x slower) |
| cable 1000/50 | 0.44 | 0.58 | 0.70 | 0.78 | 1 (no gain) |
| cable 100/10 | 0.14 | 0.15 | 0.16 | 0.16 | 1 (no gain) |

(tok/s of K streams = K tokens per pass; all [est] from the measured pass model; the per-answer column uses the
measured answer lengths of §1.) **The lever is real but bandwidth-gated**: a row moves 16.6 MB per pass at 7B, so
at 100 Mbit/s (or any cable uplink) one row alone already saturates the link and K rows take K times as long. It
pays only where the link carries ~K x 16.6 MB per pass in less than the pass's 1.1 s of RTT: symmetric gigabit fibre
(K = 8: 4.2x the per-pass token rate, 1.6x faster complete answers) or a future narrower wire. Same shape at 14B and
32B (1G fibre, K = 8: 1.98 and 1.17 tok/s of streams vs 0.45 and 0.32 [est]).

**Leakage: fixed width, filler rows that are ordinary masked rows.** Every pass carries exactly K sequences; the
first branch pass carries exactly S rows per sequence; an ended branch and every unused slot keep sending one row per
pass — a random token through the same masked code path with its own fresh one-time mask, verified like a live row.
The outline phase is padded to its public budget with filler passes. The provider then sees only public constants
(K, S, the outline budget, the prompt length) and the longest branch's length (the same kind of information as one
plain answer's length); `pad_to_budget` hides that too. A filler row *is* a masked row (fresh uniform mask over the
ring, same kernels, same Freivalds check), so indistinguishability holds by construction; tests check the masks per
slot, the payload distribution and that no payload row ever repeats, even for two identical branches. Cost [est,
measured lengths]: 32 % of the rows at K = 2-4 and 38 % at K = 8 are filler (1.5x / 1.6x the rows of an unpadded
run), plus ~26 outline filler passes; in time on 1G fibre at 7B / 20 ms, 356 s padded vs 294 s unpadded (+21 %).

**Engine.** pgw already decodes several independent sequences in one pass (`TransformerModel.forward_batch`: one
LinearCall per sequence per trip, each with its own KV cache and mask session; the batching loop does it for
concurrent requests; the sibling's fused2 fan-out). It did not have branches of one request sharing a prefix KV, nor
a fixed-shape mode. Added, opt-in: `KVCache.fork`, `pgw.engine.branches.BranchDecoder` (capture the shared prefix
from a clean request, fork it per slot, fixed-width lockstep with filler rows), `pgw.engine.skeleton.
SkeletonOrchestrator` (outline, padded outline phase, expand turns, assemble) and the client library's opt-in
`OpenAI.parallel_answer(...)` (`pgw.sdk.parallel`). Tested: masked == plain bit for bit for every branch (greedy and
seeded sampling; tiny model, and Qwen2.5-0.5B end to end [measured]), the provider transcript is identical whatever
the branch count, suffix lengths and branch lengths, tampering with one row of a live branch, an ended branch or an
unused slot raises `IntegrityError`, no repeated masked payloads.

## 1. Quality: outline-then-expand vs a sequential answer, prompting only

### 1.1 Setup

`benchmarks/parallel_streams_quality.py` (plain HF transformers; nothing of pgw is needed for quality, since the
engine's branches are bit-identical to generating each branch's prompt alone, §4). Kaggle T4 (fp16), greedy, repetition
penalty 1.05, budgets: sequential 768 tokens, outline 80, each point 128. Tasks (`TASKS` in the script; written for
this review): 8 lists, 6 how-tos, 6 multi-part questions, each with 8-10 hand-written reference points as keyword
regexes; 12 arithmetic word problems with numeric answers; 10 MBPP test-split problems with their asserts.

* **Sequential**: the question as the user turn.
* **SoT "long"**: SoT's own prompts (Ning et al.): the skeleton instruction wraps the question; each branch adds a
  user turn "Now write one point ... The point is: i. p" (suffix 16-25 tokens).
* **SoT "short"** (what `pgw.engine.skeleton` runs): the skeleton and expand instructions in a system message shared by
  every request (the client's prefix cache keeps its KV rows), the question as the user turn, each branch adds only
  "Expand point i: p" (suffix 13-27 tokens; S = 24 fits Qwen2.5, Qwen3's template needs S = 32).
* Both run in the KV-sharing form the engine uses: every branch is the outline conversation plus one more turn.
* **Self-consistency** (reasoning): K = 4 samples (T = 0.7, top-p 0.9), majority of the last number.

Metrics: coverage = share of reference points matched; redundancy = share of repeated word 4-grams; exact match of the
last number; MBPP asserts in a subprocess. Judge: Qwen2.5-7B-Instruct, "which answer is more helpful, complete and
accurate", both orders (A/B by next-token logit); a win needs both orders, otherwise a tie.

### 1.2 Results ([measured], `benchmarks/results/parallel_streams/quality_*_gpu.jsonl`, `judge_qwen25_7b.jsonl`)

Coverage (sequential vs SoT; SoT better / tie / worse):

| model | variant | lists (8) | how-tos (6) | multi-part (6) | 4-gram redundancy seq / SoT (lists) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | long | 0.86 vs 0.66 (0/1/7) | 0.73 vs 0.55 (1/1/4) | 0.86 vs 0.74 (0/2/4) | 0.010 / 0.124 |
| Qwen2.5-0.5B | short | 0.86 vs 0.82 (2/2/4) | 0.73 vs 0.67 (2/1/3) | 0.86 vs 0.67 (1/0/5) | 0.010 / 0.081 |
| Qwen2.5-1.5B | long | 0.85 vs 0.79 (1/3/4) | 0.80 vs 0.77 (2/1/3) | 0.97 vs 0.93 (1/2/3) | 0.006 / 0.034 |
| **Qwen2.5-1.5B** | **short** | **0.85 vs 0.89 (3/4/1)** | 0.80 vs 0.78 (3/0/3) | 0.97 vs 0.93 (1/3/2) | 0.006 / 0.029 |
| Qwen3-1.7B | long | 0.96 vs 0.70 (0/1/7) | 0.93 vs 0.72 (0/1/5) | 0.97 vs 0.86 (0/4/2) | 0.002 / 0.037 |
| Qwen3-1.7B | short | 0.96 vs 0.71 (0/0/8) | 0.93 vs 0.50 (0/0/6) | 0.97 vs 0.74 (0/0/6) | 0.002 / 0.349 |

Judge (Qwen2.5-7B, 20 descriptive questions per setting; SoT win / tie / sequential win): 0.5B long 0/1/19, short
0/2/18; 1.5B long 0/7/13, **short 0/13/7** (lists 0/7/1, how-tos 0/4/2, multi-part 0/2/4); Qwen3 long 0/2/18, short
0/0/20.

Reasoning (exact match of 12) and code (MBPP asserts of 10):

| model | sequential | SoT long | SoT short | self-consistency K = 4 (one sample) | code: sequential / SoT long / SoT short |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 11 | 2 | 1 | 9 (10) | 5 / 0 / 4 |
| Qwen2.5-1.5B | 10 | 3 | 7 | 10 (9) | 5 / 0 / 0 |
| Qwen3-1.7B | 11 | 3 | 7 | 12 (12) | 5 / 0 / 0 |

Lengths (descriptive questions, mean): sequential answers 432 tokens (Qwen2.5-1.5B; 0.5B 476; Qwen3 716, 13 of 20 hit
the 768 budget), outlines 52-74 tokens, 5.2-7.3 points, points 18-67 tokens (longest 35-104); the SoT answer of
the best setting is 537 tokens (outline + points), 24 % longer than the sequential one. Provider passes per answer:
sequential 432, SoT 54 + 1 + 95 = 150 (unpadded) for the same setting.

### 1.3 Reading

* **Where it works: lists** (and with one model, how-tos). Each point stands alone; the outline is the answer's
  structure. With the short prompts Qwen2.5-1.5B covers as many reference points as its sequential answer and the
  judge ties 7 of 8. It does not *improve* quality at this size, as SoT reported for strong models; it keeps it.
* **Where it fails: reasoning and code.** Steps of a derivation and parts of a program depend on each other; expanded
  independently, the last branch does not know the earlier results (math 1-7/12 vs 10-11) and the fragments do not
  form a program (0/10). Multi-part questions lose a little (the parts overlap and the model repeats context).
* **Small models do not follow the branch instruction reliably.** 0.5B writes short, repetitive points; Qwen3-1.7B
  in non-thinking mode rewrites all points in every branch (redundancy 0.35), which also defeats the speed-up (every
  branch as long as the answer). A deployment must check the model's instruction following before enabling SoT.
* **Self-consistency** uses the same K rows to buy reliability instead of speed: equal or +1 of 12 over one sample
  here; with larger models and harder problems it is the published gain [pub: Wang et al. 2023].
* A CPU cross-check (Qwen2.5-1.5B bf16, long variant, 4 list questions, sequential cut at 512 tokens;
  `quality_qwen25_15b.jsonl`) gave SoT coverage >= sequential on 3 of 4 [measured]; the GPU run (no cut) is the
  reference.

## 2. Speed

### 2.1 The pass model

`research/reviews/consumer_parallel_streams_numbers.py` uses `benchmarks/round_trip_model.py`'s consumer pass
(trips x (RTT + 0.05 ms transport) + client work(rows) + H100 device time(rows) + serve) for the fused2 folded
schedule (2L trips: 56 at 7B, 96 at 14B, 128 at 32B; 32B on two H100s), plus the access link's time for every
row's bytes (`link_ms`: Ethernet/TCP/TLS goodput, ACKs; masks from stock, no mask traffic while chatting). Inputs:
device time and the rows curve [measured, H100], client work per trip [measured, one core], row bytes [exact from
the wire format], 14B shape [pub, config]; outputs [est]. One 7B pass at RTT 20 ms: 1156 ms at 1 row, 1180 / 1228 /
1327 ms at 2 / 4 / 8 rows without the link term (the 56 trips' 1120 ms of RTT dominate); on 1G fibre each row adds
~136 ms of link time.

### 2.2 Tokens per second of K streams (every row a real token)

| model | RTT | link | 1 row | K = 2 | K = 4 | K = 8 |
|---|---|---|---|---|---|---|
| 7B | 5 | no link term | 3.17 | 5.90 | 10.4 | 16.6 |
| 7B | 5 | 1000/1000 | 2.18 | 3.20 | 4.18 | 4.92 |
| 7B | 5 | 100/100 | 0.57 | 0.62 | 0.65 | 0.67 |
| 7B | 20 | no link term | 0.87 | 1.70 | 3.26 | 6.06 |
| 7B | 20 | 1000/1000 | 0.77 | 1.37 | 2.22 | 3.24 |
| 7B | 20 | 100/100 | 0.39 | 0.49 | 0.58 | 0.63 |
| 7B | 20 | cable 1000/50 | 0.44 | 0.58 | 0.70 | 0.78 |
| 7B | 20 | cable 100/10 | 0.14 | 0.15 | 0.16 | 0.16 |
| 7B | 50 | no link term | 0.35 | 0.70 | 1.38 | 2.67 |
| 7B | 50 | 1000/1000 | 0.34 | 0.64 | 1.15 | 1.93 |
| 7B | 50 | 100/100 | 0.23 | 0.35 | 0.46 | 0.55 |
| 14B | 20 | no link term | 0.51 | 0.99 | 1.91 | 3.55 |
| 14B | 20 | 1000/1000 | 0.45 | 0.81 | 1.34 | 1.98 |
| 14B | 20 | 100/100 | 0.24 | 0.31 | 0.36 | 0.40 |
| 14B | 50 | 1000/1000 | 0.20 | 0.37 | 0.68 | 1.15 |
| 32B | 20 | no link term | 0.38 | 0.73 | 1.39 | 2.52 |
| 32B | 20 | 1000/1000 | 0.32 | 0.55 | 0.85 | 1.17 |
| 32B | 20 | 100/100 | 0.14 | 0.17 | 0.19 | 0.20 |
| 32B | 50 | 1000/1000 | 0.14 | 0.27 | 0.47 | 0.75 |

All [est]; the full grid (RTT 5 / 20 / 50, five link classes, three sizes) is the script's first table. Extra bytes:
K rows move exactly K times one row's bytes (7B 16.6 MB, 14B ~26 MB, 32B 52.9 MB per row per pass [exact]); extra GPU
time follows the rows curve (7B device 6.8 ms at 1 row, 36.5 ms at 8 rows [est from measured]): small next to the
RTT term. The client's work grows linearly in rows (24 -> 158 ms per 7B pass at 1 -> 8 rows with the measured
one-core driver [est]); at K = 8 it is the second-largest term, so a multi-core client split matters.

### 2.3 One complete answer: sequential vs outline-then-expand

Lengths measured in §1 (Qwen2.5-1.5B, short variant, 20 descriptive questions): prompt 42 tokens, sequential
answer 432, outline 54 of an 80-token budget, 7.3 points of 65 tokens mean / 95 longest, expand turn 15 of S = 24
rows. SoT time = prompt pass + outline passes (padded to the budget) + one first branch pass of K x S rows + (longest
point - 1) passes of K rows; the K points share the body (the longest point = longest/mean x body / K).

| model | RTT | link | sequential s (tok/s) | K = 2 | K = 4 | K = 8 | best K | K = 8, outline public | K = 8, no padding |
|---|---|---|---|---|---|---|---|---|---|
| 7B | 20 | 1000/1000 | 569 (0.76) | 629 (0.85) | 439 (1.21) | **356 (1.50)** | 8 | 322 | 294 |
| 7B | 20 | 100/100 | 1180 (0.37) | 1741 | 1610 | 1646 | 1 | 1579 | 1331 |
| 7B | 20 | cable 1000/50 | 1033 (0.42) | 1473 | 1329 | 1336 | 1 | 1277 | 1081 |
| 7B | 20 | cable 100/10 | 3376 (0.13) | 5742 | 5825 | 6286 | 1 | 6099 | 5061 |
| 7B | 50 | 1000/1000 | 1297 (0.33) | 1348 | 866 | **637 (0.84)** | 8 | 559 | 531 |
| 7B | 50 | cable 1000/50 | 1760 (0.25) | 2193 | 1756 | **1616 (0.33)** | 8 | 1514 | 1318 |
| 7B | 5 | 1000/1000 | 206 (2.10) | 269 | 226 | 216 | 1 | 204 | 175 |
| 14B | 20 | 1000/1000 | 965 (0.45) | 1058 | 732 | **588 (0.91)** | 8 | 531 | 486 |
| 14B | 50 | 1000/1000 | 2212 (0.20) | 2291 | 1464 | **1069 (0.50)** | 8 | 937 | 892 |
| 32B | 20 | 1000/1000 | 1372 (0.32) | 1565 | 1139 | **962 (0.55)** | 8 | 881 | 791 |
| 32B | 50 | 1000/1000 | 3035 (0.14) | 3210 | 2114 | **1604 (0.33)** | 8 | 1423 | 1332 |

All [est]. (tok/s in brackets: answer tokens / completion time; the SoT answer has the outline plus the points.)
**Best K on typical home links: K = 8 on symmetric gigabit fibre at RTT >= 20 ms (1.5x faster to a complete
answer, 2.0x the answer tok/s; at RTT 50 ms 2.0x faster); K = 1 (do not use) on 100 Mbit/s or any cable
link at RTT <= 20 ms** (at 50 ms cable 1000/50 gains 1.09x), where the extra rows (filler
rows, the first pass's K x S rows, a longer answer) cost more link time than the RTT they save. At RTT 5 ms even fibre
gains nothing: the RTT term is small. Times are long because a whole 7B answer over a consumer link is long (569 s
sequential on fibre at 20 ms): the lever shortens it, it does not make it interactive.

### 2.4 K alternative replies / K agent sub-tasks (independent answers, no outline)

| 7B, RTT 20, 300-token replies | K = 2 | K = 4 | K = 8 |
|---|---|---|---|
| 1000/1000: one after another -> together | 795 -> 447 s (1.78x) | 1590 -> 547 s (2.91x) | 3180 -> 747 s (4.25x) |
| cable 1000/50 | 1.36x | 1.66x | 1.86x |
| 100/100 | 1.31x | 1.56x | 1.72x |
| cable 100/10 | 1.14x | 1.22x | 1.27x |

[est]. When the product wants K complete answers anyway (alternatives to pick from, an agent's independent sub-tasks,
self-consistency votes), decoding them together is always faster, by up to 4.25x on fibre and still 1.3-1.9x on
cable: the comparison is K answers vs K answers, not one answer vs a padded structure.

## 3. Leakage: what the provider sees, and the fix

**What leaks without care.** The provider sees, per pass, how many items each trip carries and how many rows each
has. Unpadded branches reveal: the number of outline points (items per trip), each point's length (when its item
disappears), each expand turn's length (first-pass rows), the outline's length (passes before the branch pass).
That is answer structure beyond what one plain stream leaks (its length).

**The fix (implemented, `pgw.engine.branches`).**

* *Fixed width K*: every pass carries exactly K sequences, whatever the outline said; at most K points are expanded
  (a shorter outline leaves slots unused; an outline without two points runs one "answer in full" branch).
* *Fixed first pass*: every sequence's first branch pass has exactly S rows (its real expand turn, then filler rows
  whose cache positions are dropped again: causal attention, so the real rows never see them; all S rows take logits,
  so the head's rows say nothing either).
* *Filler rows are masked rows*: an ended branch keeps sending one row per pass on its own cache (a random token), an
  unused slot does the same on a fork of the prefix; each takes a fresh mask from its own slot's reservation, goes
  through the same prepare / finish kernels and Freivalds check, and its output is discarded. On the wire it is a
  uniform ring element `x + r mod 2^K` with a one-time `r`, exactly like a live row; the provider cannot tell them
  apart by value, size, position or check behaviour. Dropping or corrupting a filler row fails the check like any
  row (a provider that tampers only with filler rows to learn which are fillers gets caught exactly as often).
* *Padded outline*: the outline phase lasts its public budget (filler passes on a scratch cache at the outline's
  position, one mask each).
* What remains visible: K, S, the outline budget, the prompt length (as for any request) and the number of branch
  passes (the longest point; one stream's answer length). `pad_to_budget=True` runs `branch_tokens` passes always.

**Alternative considered: mask-free padding rows** (`PAD_ROWS` / `DUMMY` calls, the strict-speculation L3 path): the
filler payload is fresh uniform randomness without a mask, cheaper on the mask factory. It only exists on the
standard schedule (`supports_pad_rows`), not on fused2, and on the fixed-structure path a dummy call still takes a
mask row for timing; the filler-as-masked-row design works on every schedule (the sibling's fused2 fan-out does the
same) and is indistinguishable by construction rather than by argument. Worth revisiting when fused2 gains padding
rows.

**Cost** ([est], measured lengths, `leakage` table of the script): rows moved per answer vs live rows:

| K | live rows | padded rows | filler share | vs unpadded run |
|---|---|---|---|---|
| 2 | 560 | 822 | 32 % | 1.47x |
| 4 | 588 | 868 | 32 % | 1.48x |
| 8 | 635 | 1022 | 38 % | 1.61x |

plus ~26 outline filler passes (one row each). In time, on 7B / RTT 20 / 1G fibre: K = 8 padded 356 s, outline
length public 322 s, fully unpadded 294 s. In masks: K x (S + longest point) + the outline budget per answer, all
consumed (a filler row's mask is burned like a live row's); at K56 a 7B mask costs ~210 ms of one client core [est,
`round_trip_model.C_MASK_MS` x 6], so K = 8 at ~2.4 s per pass needs ~0.7 cores of mask factory while the answer
runs (or a stock filled while idle).

**Checks that filler masks are indistinguishable** (tests, [measured]): every slot's reservation loses exactly one
row per row it sent, live or filler (`test_filler_rows_are_masked_rows`); the decode-pass payloads of live and
filler slots both have mean 0.5 / variance 1/12 of the ring and the top bit set 40-60 % of the time; no payload row
repeats across the whole run, including two branches that feed identical plaintext rows
(`test_identical_branches_never_repeat_a_masked_row`); the item / row transcript is identical for 1 or 3 branches
with different suffix and branch lengths (`test_fixed_shape_hides_branch_count_and_lengths`).

## 4. Engine and client

**What existed.** `TransformerModel.forward_batch(seqs)` runs several sequences in lockstep: per trip one
`LinearCall` per sequence (own KV cache, own mask session), so K sequences cost the trips of one; the generator's
batching loop uses it for concurrent requests; the sibling's `fanout_engine.py` proved the same on fused2 (2L trips
at P = 1..8, exact vs solo, no repeated payload rows). Missing: branches of *one* request sharing a prefix KV, a
fixed public shape, and an orchestrator.

**Added (opt-in; nothing changes unless called).**

* `KVCache.fork(max_len)`: a private copy of the committed positions.
* `pgw.engine.branches.BranchDecoder(generator, width=K, suffix_rows=S, pad_to_budget=False)`:
  `capture(prompt, params, session)` runs one ordinary request and keeps its KV cache only on a clean end (the same
  rule as conversation prefix reuse: session checks joined); `run(prefix, shared_ids, suffixes, params, sessions)`
  forks the prefix per slot, builds each branch's state through the generator (its sampler, stop rules, logprobs),
  runs fixed-width lockstep passes with filler rows, and returns one `GenerationResult` per branch plus the public
  shape. Refuses speculation (branches replace it), more branches than K, a suffix longer than S, a shared prompt that
  does not extend the captured prefix. Each slot has its own reservation of S + max_tokens rows.
* `pgw.engine.skeleton.SkeletonOrchestrator`: the outline request with the skeleton instruction in the system
  message (shared by all requests, so the client's prefix cache keeps its KV rows and the instruction costs no prompt
  rows after the first request), the padded outline phase, the expand turns rendered by the model's chat template
  around the *generated* outline tokens (never re-tokenized), the fallback, the assembled answer.
* `pgw.sdk.parallel.run_parallel` and `OpenAI.parallel_answer(model, messages, width=4, suffix_rows=24,
  outline_tokens=64, branch_tokens=128, pad_to_budget=False)`: reservations through the runtime's own admission
  and reservation path (public sizes), the run on the model's plaintext worker thread, the model held while it runs
  (requests that arrive meanwhile wait; a parallel answer waits for requests in flight).

**Tests** (`tests/engine/test_branches.py` 10, `tests/engine/test_skeleton.py` 4, `tests/sdk/test_parallel.py` 1;
all pass with the padding-row, prefix-cache, generate and SDK unit suites): masked branches == each branch's whole
prompt generated alone by the plain engine, tokens and log-probabilities, greedy and seeded sampling, different
budgets per branch; the same for every expanded point of the orchestrator (with points supplied, and the fallback);
fixed transcript; `pad_to_budget`; per-row integrity for a live branch, an ended branch and an unused slot; filler
masks and payload statistics; no repeated payloads; refusals; reservations all closed; the SDK path holds the model.

**End to end on a real model** (`benchmarks/parallel_streams_e2e.py`, Qwen2.5-0.5B-Instruct, masked backend with an
in-process CPU provider, K = 4, S = 24, outline 48, points 24 tokens; `results/parallel_streams/e2e_qwen05b.json`)
[measured]: the model wrote an 8-point outline for "What are good ways to save money on groceries?", the first 4
were expanded; every branch bit-identical to its prompt alone (`exact_vs_solo_plain: true`); 72 passes (48 outline
+ 24 branch), branch passes 96 rows then 4 rows each; 169 live and 19 filler rows in the branch phase; 32,544 payload
rows, none repeated. (Wall time 338 s is the in-process CPU provider, not a speed.)

## 5. What would change this

* **Bytes per row.** The gain is capped by link time; the narrow wire (54-bit fused residuals) or the sibling's
  sub-vector streaming shrink a row, and every byte saved per row is saved K times. With bandwidth out of the way the
  per-pass rate grows almost linearly to K = 8 (7.0x at 7B / 20 ms).
* **Staggered groups** (sibling, `fanout_sim.py`): interleaving several lockstep groups hides the RTT further for
  many independent streams; for one user's single answer the branch count is the limit.
* **Routing.** SoT should run only for questions that suit it (§1); the router here is the user's choice (an opt-in
  call); a client-side classifier (keywords, the outline's own shape) is future work.
* **Hogwild!-style shared caches** [pub: Rodionov et al., NeurIPS 2025, no fine-tuning]: workers that attend to each
  other's tokens could repair SoT's independence failure (reasoning); in pgw the attention is client-side plaintext,
  so a cross-branch attention mask is a client change only (every row still one real token, the rows per pass stay
  K). Not built; their reported coordination needs strong reasoning models (QwQ, R1), not 1.5B.

## 6. Related work

* Skeleton-of-Thought (Ning et al., ICLR 2024) [pub]: prompting only; up to 2.39x speed-up on 12 models; quality
  better or equal on generic, knowledge, common-sense, role-play and counterfactual questions, worse on math, coding,
  Fermi and writing; SoT-R adds a router.
* APAR (Liu et al., 2024) [pub]: instruct-tuned [Fork] / [Child] tokens: needs retraining.
* Multiverse (Yang et al., NeurIPS 2025) [pub]: MapReduce-style parallel generation with its own attention mask,
  fine-tuned (Multiverse-32B, 1K examples): needs retraining.
* Parallel-thinking models (ParaThinker and similar, 2025) [pub]: trained.
* Hogwild! Inference (Rodionov et al., NeurIPS 2025) [pub]: parallel workers sharing a KV cache, no fine-tuning.
* ParallelPrompt (Kolawole et al., NeurIPS 2025 D&B) [pub]: ~10 % of real user queries (LMSYS-Chat-1M, WildChat-1M)
  have decomposable structure; up to 5x on translation, comprehension, comparisons.
* Self-consistency (Wang et al., ICLR 2023) [pub]: K sampled answers, majority vote; prompting only.

## 7. Reproduce

```bash
python benchmarks/parallel_streams_quality.py --model Qwen/Qwen2.5-1.5B-Instruct --variant short \
    --out benchmarks/results/parallel_streams/quality.jsonl          # CPU (slow); or the Kaggle kernel:
python benchmarks/kaggle/build_parallel_streams.py <dir> && kaggle kernels push -p <dir>/pgw-parallel-streams
python benchmarks/parallel_streams_quality.py --report benchmarks/results/parallel_streams/quality_*_gpu.jsonl
python research/reviews/consumer_parallel_streams_numbers.py --lengths benchmarks/results/parallel_streams/quality_qwen25_15b_short_gpu.jsonl
python benchmarks/parallel_streams_e2e.py --hf-dir <Qwen2.5-0.5B-Instruct snapshot>
python -m pytest -q tests/engine/test_branches.py tests/engine/test_skeleton.py tests/sdk/test_parallel.py
```
