# Consumer design search: 31 candidates against fused2, killed with numbers; two tok/s survivors and one TTFT survivor

Date: 2026-11-28. **Brief:** find a design **substantively better (>= 2x tok/s)** than today's fused2 schedule
(fused2 + folded head + local qkv0, 2L trips) for a consumer device talking to a hosted GPU. At 20 ms RTT fused2
gives 0.87 tok/s at 7B and 0.37 tok/s at 32B.

Constraints:
* no trusted hardware;
* no non-collusion assumption;
* zero content leakage;
* exact outputs (a new pinned integer reference is allowed);
* integrity checks;
* no retraining;
* open-weight models;
* speculation excluded.

The coordinator updated the constraints twice while this work ran (2026-11-28):

1. **Weight-free client.** The client device holds no model weights and does no heavy compute beyond today's
   pgw client (masking, the non-linear stages, checks). The weight-split schedule is cancelled.
   * Under that rule `mask-conversion-algebra.md` (commit `57559ef`) proves that 2 trips per sequential layer
     are minimal against *any* pre-sent material (the re-run lemma).
2. **Ruled out by the user:**
   * a relay VM under the user's cloud account (the provider sees plaintext);
   * GPUs inside ISP networks (not commercially feasible).
   * Parallel answer streams (outline-then-expand) belong to a sibling and are not costed here.
   * Two candidates were added and are quantified below: **sub-vector streaming** (C29) and **typing-ahead
     prefill** (C27).

Files (under `research/design_search/`, run from `pgw/`):

| file | what it does |
|---|---|
| `design_numbers.py` | Every candidate's trips, bytes and tok/s, and the survivor tables. Writes `results/design_numbers.json`. Builds on `benchmarks/round_trip_model.py`: measured H100 device time, measured one-core client work, trips x RTT. |
| `fanout_sim.py` | A discrete-event model of P rows in G staggered groups over FIFO resources (client cores, uplink, GPU, downlink). At G = 1 it equals the round-trip model plus its link term (tested). |
| `fanout_engine.py` | S1 on the real fused2 engine: exact K56C53 integer pipeline, masked provider, Freivalds checks. Writes `results/fanout_engine_qwen05b.json`. |
| `streaming_model.py` | C29: frame, intra-trip and cut-through timing of a pass. |
| `chunked_trip.py` | C29: an exact toy of a streamed fused2 pair trip with deferred checks. |
| `typeahead_model.py` | C27: time to first token and the padded schedule's cost. |
| `test_design_search.py` | 40 tests, all pass in ~20 s: `python -m pytest research/design_search -q`. |

Marks:
* **[measured]**: run on this box (4 vCPU, CPU only);
* **[est]**: derived here or by the repo's models (rule in the scripts);
* **[pgw]**: copied from another repo review (named);
* **[pub]**: a published figure; **[pub, unverified]** when recalled, not re-read for this note.

No GPU, no paid compute and no credentials were used.

## 0. Verdict

1. **No design clears 2x for a single answer at a fixed 20 ms RTT, under these constraints.** This holds for the
   same sequential model, a weight-free client and T = 1. fused2 already sits at 96-97 % of the bound.
   * The bound is >= 2L client round trips per pass:
     * two non-linear stages in series per layer (`consumer-round-trips.md` section 5);
     * the re-run lemma against pre-sent material (`mask-conversion-algebra.md` Theorem 5.1);
     * the client holds the KV cache.
   * So tok/s <= 1 / (2L x RTT): **0.89 at 7B, 0.39 at 32B**. fused2 reaches 0.865 / 0.373 **[est]**.
   * No trick that keeps the dependency chain can win more than the remaining 3-4 % on an unlimited link
     (C01-C04).
   * Sub-vector streaming (C29) wins only on bandwidth-limited links: x1.05 on 1 Gbit/s, x1.23 on 100/100. It is
     provably at most 1.5x.
   * Every crypto route that breaks the chain is 6-40x *slower* today (C05, C09-C11).
2. **A >= 2x needs one of the following, and each survivor says which one it uses:**
   * more independent rows per round trip;
   * a smaller RTT;
   * a shallower model;
   * faster FHE;
   * speculation, which is excluded.

   Survivors:

   | rank | survivor | what it bends | trips per pass | 7B tok/s | 32B tok/s | x fused2 | prototype |
   |---|---|---|---|---|---|---|---|
   | 1 | **S1. Staggered lockstep fan-out.** P independent rows share every round trip, split into G staggered groups. | No security constraint: exact, no new leakage, every row checked. It speeds up the user's *aggregate* work (concurrent requests, agent fan-out, multi-document jobs, `n > 1`). A single answer is no faster. | 2L, independent of P [measured] | **3.46** (P = 4, link not limiting); **3.05** on 1 Gbit/s fibre; 0.97 on cable 1000/50 [est] | **1.49**; **1.27** on fibre; 0.29 on cable [est] | 4.0 / 4.0 (3.5 / 3.4 on fibre) | engine-level, exact, 40 tests; Qwen2.5-0.5B measured at P = 1, 2, 4 |
   | 2 | **S2. Metro-region GPUs.** Pods in metro data centres or cloud regions near the users (*not* inside ISP networks), using the existing signed region routing. | No security constraint. It bends the *20 ms premise*: 2x needs RTT <= 9.7 ms (7B) / 9.5 ms (32B), reachable from fibre in a metro with a pod. | 2L | **2.07** at 8 ms; 1.68 at 10 ms [est] | **0.88** at 8 ms [est] | 2.4 at 8 ms | the model only; routing is built (`docs/sdk/wan.md`) |
   | stack | S1 (P = 4) x S2 (8 ms), 1 Gbit/s fibre | as S1 + S2 | 2L | **6.2** [est] | **2.4** [est] | 7.1 / 6.4 | - |
   | TTFT | **T1. Typing-ahead prefill, padded** (C27) | No security constraint *if* padded to a fixed number of rows per slot while composing (section 8). It changes time to first token, not tok/s, and only fibre uplinks carry the padding. | - | TTFT of a 100-token prompt on fibre: **17 s -> 1.8 s** [est] | **55 s -> 4.7 s** [est] | 9-12x on TTFT | the model only |

3. **S1 is prototyped on the real engine [measured].**
   * Checked on tiny Qwen2 and Llama, and on Qwen2.5-0.5B:
     * round trips per pass are exactly 2L at every width;
     * every live row's logits are bit-identical to the same sequence decoded alone;
     * no payload row repeats;
     * a tampered element in a lockstep pass raises `IntegrityError`.
   * With finished branches padded with dummy rows to a fixed public width, the provider transcript (keys, shapes,
     order, bytes) is identical for different prompts and different branch stop times.
   * **Staggering matters.** At P = 8 on 1 Gbit/s fibre, 8 interleaved groups give 5.9 tok/s at 7B, against
     3.2 tok/s for one lockstep group (1.8x) [est].
4. **Neither S1 nor S2 fixes the bytes or the uplink.**
   * fused2 at K56 moves 16.6 MB per 7B row-token: 5.8 MB up, 10.8 MB down [est; matches the measured bytes at
     0.5B exactly]. The brief's "~9 MB" is today's K32 standard schedule.
   * A 50 Mbit/s uplink saturates S1 at ~1 tok/s (7B).
   * Masks fetched during the chat cost a further 14-16 % on fibre. Fill the stock while idle (C04).
5. **Recommendation.**
   * **Build S1** into the SDK as a job API: a fixed public width, dummy-row padding, staggered async groups
     (section 4.5).
   * **Build C29's cut-through** into the lane, as a cheap 5-25 % win wherever bytes matter, and mandatory once
     S1 multiplies the bytes (P = 4 on 100/100: +37 %).
   * **Build typing-ahead (T1) for fibre clients**, padded.
   * **Place pods in metros (S2)**: it is the only constraint-clean lever for single-answer latency.
   * Speculation (excluded here) would multiply all of them: T = 1.5-2.8 tokens per pass [pgw].

## 1. The bound every candidate meets

Per decoded token the client holds the KV cache and every plaintext, and it evaluates softmax, SiLU and RMSNorm.

* **(a) Two stops per layer.** A sequential layer has two non-linear stages in series, with a provider linear
  between them on each side (`o -> gate_up`, `down -> qkv`). Each stage therefore ends a round trip.
* **(b) Pre-sent material does not help.** No material sent earlier lets the provider carry a value through a
  non-affine map without the client (Theorem 5.1).
* **(c) The KV cache stays on the client.** Moving it to the provider needs ciphertext x ciphertext attention:
  600-7500 GPU-s per token [pgw, `consumer-he-islands.md`].

Hence with T = 1 a pass takes at least `2L x RTT`, and **tok/s <= 1 / (2 L RTT) = 0.893 (7B) / 0.391 (32B) at
20 ms**.

fused2 is at 96.9 % / 95.5 % of the bound. What remains per pass is device time (6.8 / 31 ms), client work
(24 / 78 ms) and serve time (2 ms) [est].

| lever | how it escapes the bound | relaxes | here |
|---|---|---|---|
| more rows per round trip | the bound is per *sequence* | the workload must have parallel work | S1 |
| smaller RTT | the bound scales with RTT | the 20 ms premise | S2 |
| move the client next to the GPU | RTT -> 0.5 ms | trust | C17, ruled out |
| fewer sequential stops | L + 1 or fewer layers | the model | C12, C13 |
| non-interactive crypto | no client step | cost: 6-40x slower today | C09-C11 |
| speculation | T > 1 per sequence | excluded | C28 |

## 2. Candidates and why they die

All rows are at RTT 20 ms on an unlimited link unless noted. fused2 needs 56 / 128 trips (7B / 32B) and moves
16.6 / 52.9 MB per row-token [est]. "Fits?" applies the updated constraint set strictly.

### 2.1 Protocol and transport

| id | idea | fits? | trips 7B / 32B | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|---|
| C01 | send trip k+1's request before trip k's reply | yes | 56 / 128 | 0.87 / 0.37 [est] | **killed.** Every payload byte of trip k+1 except its mask is a non-affine function of reply k, so only mask bytes can go early. 0 trips saved. |
| C02 | overlap the client step with arrival; defer checks to the end of a trip or pass | yes, if checks gate every release and client steps are total on garbage | 56 / 128 | <= 0.89 / 0.39 [est] | **killed** as a design. Upper bound +2.4 % / +3.5 %: the client step is a small share of a 20 ms pass. It is a prerequisite of C29. |
| C03 | QUIC + BBR, FEC, multipath duplicate send | yes | 56 / 128 | 0.87 / 0.37 [est] | **orthogonal.** No gain on a lossless baseline. Under loss it protects the baseline: a TCP trip takes 49 ms at 0.1 % loss and 118 ms at 1 %, against 21 ms clean; quinn + BBR does 32-36 ms at 1 % ([measured] in `docs/sdk/wan.md`). |
| C04 | asynchronous mask refresh: fill the stock while idle | yes | 56 / 128 | 0.87 / 0.37 [est] | **killed** as a speed-up. It moves mask bytes out of the chat window and is a prerequisite of S1. |
| C29 | **sub-vector streaming** within and across trips | yes (section 7) | 56 / 128 | 0.81 / 0.34 on 1G fibre (frame: 0.77 / 0.32) [est] | **orthogonal**, < 2x: x1.05 (1G), x1.23 (100/100), x1.12 (100/10); bounded by 1.5x. The lane is frame-based today. |
| C28 | speculation | **excluded** | per pass | x1.5-2.8 [pgw] | **excluded** by the user; a known multiplier |

### 2.2 Algebra

| id | idea | fits? | trips | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|---|
| C05 | KV on the provider under masks, attention there | needs FHE-class products of two secrets | ~45 HE rounds per layer | << 0.01 [pgw] | **killed:** 600-7500 GPU-s per token (`consumer-he-islands.md` S3) |
| C06 | absorb `W_o` into a cached "o.v" vector per position | **no**: heavy client | 56 / 128 | 0.87 / 0.37 [est] | **killed.** Still two stops per layer. The client would do `ctx x heads x d` MACs per layer: 2.8 G per 7B token at 1k context [est]. |
| C07 | RoPE / GQA / q-k norm on the provider (public-linear) | yes | 56 / 128 | 0.87 / 0.37 | **killed:** trip-neutral, because softmax still needs q and K in the clear on the client |
| C08 | data-independent sparse attention | changes the model | 56 / 128 | 0.87 / 0.37 | **killed:** trip-neutral |
| C09 | HE islands, exact 12-bit LUT bootstrapping | yes | 28 / 64 | 0.14 / 0.05 [pgw] | **killed:** four 55-89 ms LUT rounds per layer to save one 20 ms trip |
| C10 | full FHE (CKKS) | approximate, no integrity | 1 | 0.09 / 0.023 [pgw] | **killed:** ~10^5x plaintext compute (`consumer-crypto-alternatives.md`) |
| C11 | garbled MLP island from prepared material | heavy client (garbling) | 28 / 64 | 0.05 / 0.016 online [pgw] | **killed:** 2.3-7 GB of material per 7B token (`consumer-prepared-material.md`) |

### 2.3 Model choice

| id | idea | fits? | trips 7B / 32B | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|---|
| C12 | wide-shallow model of the same quality class: Qwen3-14B (40 L) for the 32B class | new pinned reference [pgw, `consumer-model-depth.md`] | - / 80 | 0.87 / **0.60** [est] | **orthogonal:** 1.62x for the 32B class, nothing for 7B. This is the model-survey sibling's area. With S1 (P = 4, fibre) it gives 2.1 tok/s. |
| C13 | natively parallel-block models (GPT-J, Pythia, Falcon, GPT-NeoX) | exact, but far weaker: MMLU ~0.25-0.3 against 0.74 [pub, unverified] | 29 / 65 | 1.63 / 0.71 [est] | **killed:** there is no competitive parallel-block chat model, and training-free conversion fails (`parallel-conversion.md`) |
| C14 | training-free layer dropping (25 %) | new reference, quality loss | 42 / 96 | <= 1.14 / 0.49 [est] | **killed:** at most 1.33x, and MMLU collapses (`consumer-model-depth.md`) |
| C15 | a larger-vocabulary tokenizer | a different model | 56 / 128 | 0.87 / 0.37 | **killed:** ~1.1x characters per second [est] |

### 2.4 Placement

| id | idea | fits? | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|
| C16 | **metro-region GPUs (S2)** | all security constraints; bends the RTT premise | 2.07 / 0.88 at 8 ms [est] | **survives** (section 5) |
| C17 | relay VM under the user's own cloud account | bends trust: the VM operator sees plaintext, a trusted third party | 22.8 / 9.9 at 0.5 ms [est] | **killed:** ruled out by the user |
| C18 | the same relay in a confidential VM | **no**: trusted hardware | as C17 | **excluded** |
| C19 | user's home box (NAS / router) as relay | the box is a client device: weights there are the cancelled weight-split | 0.87 / 0.37 | **killed:** same last mile, so the same RTT |
| C20 | the user's GPU co-located in the provider's DC | trust in the DC operator | as C17 | **killed** |
| C21 | shares across two providers | **no**: non-collusion | - | **excluded** |
| C30 | GPUs inside ISP networks (access edge, MEC) | security OK; not commercially feasible | 4.9 / 2.0 at 3 ms [est] | **killed:** ruled out by the user |

### 2.5 Hybrids

| id | idea | fits? | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|
| C22 | small on-device model + hosted big model, per-token routing | **no**: client weights; routing leaks | 0.87 / 0.37 when padded | **killed** |
| C23 | weight-split / layer offload (L trips) | **no**: cancelled | ~1.6 / ~0.69 [est] | **killed** (it would have been <= 1.85x: the local GEMVs sit on the critical path) |

### 2.6 Product level

| id | idea | fits? | 7B / 32B tok/s | verdict and reason |
|---|---|---|---|---|
| C24 | **lockstep fan-out of independent requests (S1)** | all | 3.46 / 1.49 aggregate at P = 4 [est] | **survives** (section 4) |
| C25 | parallel answer streams (outline-then-expand) | bends answer equivalence | sibling | **orthogonal:** a sibling study. It would run on S1's staggered groups and dummy-row padding. |
| C26 | streaming partial answers, reading-speed pacing | yes | 0.87 / 0.37 | **killed:** already streamed, and below reading speed |
| C27 | **typing-ahead prefill (T1)** | yes, if padded (section 8) | TTFT only | **survives on TTFT**: 9-12x on a 100-token prompt on fibre |

## 3. Measured: fan-out on the real engine

`fanout_engine.run_fanout` runs production fused2:
* migration 8, the folded head and local qkv0, at K56C53;
* `Fused2MaskedBackend` over a recording in-process `Fused2Provider`;
* `forward_batch` for the lockstep pass.

A round trip is one backend step (`forward_many`). The lane sends a step's items as one multi call
(`Fused2MaskedBackend.forward_many_multi`).

**Tiny Qwen2 and Llama (2 layers), `test_design_search.py` [measured]:**

| property | result |
|---|---|
| round trips per decode pass, P = 1 / 2 / 4 | 4 / 4 / 4 (= 2L) |
| provider items / checks per pass | 2L x P / 2 x 2L x P |
| live rows vs the same sequence decoded alone | bit-identical |
| payload rows repeated | 0 |
| transcript, 3 branches, different prompts, stop times (4, 4, 4) vs (1, 4, 2) | identical keys, shapes, order, bytes |
| bytes per pass, P = 4 vs P = 1 | exactly 4x |
| one element of one row of a 3-wide pass tampered | `IntegrityError` before use |

**Qwen2.5-0.5B-Instruct (24 layers), 3 greedy lockstep decode passes per width,
`results/fanout_engine_qwen05b.json` [measured]:**

| P | round trips per pass | provider items per pass | bytes up / down per pass | checks per pass | live rows == solo | repeated rows |
|---|---|---|---|---|---|---|
| 1 | 48 | 48 | 1.27 / 3.18 MB | 96 | yes | 0 |
| 2 | 48 | 96 | 2.54 / 6.37 MB | 192 | yes | 0 |
| 4 | 48 | 192 | 5.07 / 12.74 MB | 384 | yes | 0 |

Notes:
* The bytes per row-token (4.45 MB) equal the model's `row_bytes` for 0.5B exactly. The model's byte counts are
  therefore the engine's.
* The P = 8 run was killed by the shared box's memory pressure (exit 137) and is not reported.
* The CPU provider's seconds (13.6 / 28.2 / 55.3 s per pass) are a CPU-only K56 product, not a speed measurement.
  On an H100 the device time grows 2.83x for 4x the rows ([measured] in `round_trip_model.py`).

## 4. Survivor S1: staggered lockstep fan-out

### 4.1 Idea

The 2L bound is per sequence. A fused2 round trip carries any number of rows at the same RTT, and the device cost
grows sub-linearly in rows. Independent sequences of one user therefore share every round trip.

**Staggering** splits the P rows into G groups. Each group runs its own lockstep chain, so one group's bytes cross
the link while another group's request is in flight, and their client steps run on different cores.

Where the parallel work comes from (exact: each answer is what that request would get alone):
* concurrent requests (several chats or tabs);
* agent fan-out (N tool results or sub-questions);
* multi-document jobs;
* `n > 1` sampling;
* regenerations.

### 4.2 Constraints, strictly

* **Exact.** Rows are independent in every integer stage (per-row scales, masks), and live rows match solo
  decoding [measured].
* **Leakage.** The provider sees:
  * P, as a fixed public width per job. Separate requests reveal that count today.
  * The job's pass count, i.e. the longest branch. Today every answer's length is revealed, so this is strictly
    less.
  * Not the branch stop times: dummy rows hide them (tested: identical transcripts).
  * Fresh masks only: no repeated rows [measured].
  * A group schedule that is a function of public shapes, as the trip timing is today.
* **Integrity.** Every item is range- and Freivalds-checked, and tampering in a lockstep pass is caught [measured].
* **Client.** Per token the client does exactly today's work; per second it does P x that, over cores:
  * 7B, P = 8: 24 ms x 8 per 1.16 s pass, i.e. 0.17 cores;
  * 32B, P = 4: 0.12 cores;
  * the K56 mask factory: 0.6-0.9 cores at P = 4 with the 7-digit factory; ~1.2-1.6x a K32 slot with the stacked
    top-digit plan (`mask-cost-consumer.md` 12.1) [est].

  It needs no weights and no new kind of compute.

### 4.3 Numbers (RTT 20 ms, `fanout_sim.best_grouping`, 4 client cores, aggregate tok/s [est])

| model | link | P = 1 | P = 2 | P = 4 | P = 8 | P = 8 as one lockstep group |
|---|---|---|---|---|---|---|
| 7B | unlimited | 0.87 | 1.73 | 3.46 | 6.90 | 6.06 |
| 7B | fibre 1000/1000 | 0.77 | 1.54 | **3.05** | 5.94 | 3.24 |
| 7B | cable 1000/50 | 0.44 | 0.82 | 0.97 | 0.97 (uplink 100 %) | 0.78 |
| 7B | cable 300/30 | 0.31 | 0.52 | 0.58 | 0.58 (uplink 100 %) | 0.46 |
| 32B | unlimited | 0.37 | 0.75 | 1.49 | 2.98 | 2.46 |
| 32B | fibre 1000/1000 | 0.32 | 0.64 | **1.27** | 2.35 | 1.16 |
| 32B | cable 1000/50 | 0.16 | 0.27 | 0.29 | 0.29 | 0.24 |
| Qwen3-14B (32B class) | fibre 1000/1000 | 0.53 | 1.07 | 2.12 | 4.17 | 2.20 |

With masks fetched online during the chat (direct-K56 estimate), fibre at P = 4 gives 2.63 (7B) / 1.07 (32B):
-14 % / -16 %.

### 4.4 What production needs

* **An SDK job API.** A fixed public width with dummy-row padding of finished branches. The engine already accepts
  any row mix.
* **G concurrent lockstep groups per user**, with one async pass driver per group. Today `forward_batch` is a
  single synchronous group.
* **Mask stock** reservations of P x the slots, filled while idle.
* **A GPU check of the lane split.** The lane splits calls above 8 rows (`test_fused2_lane.py`); check that the
  split frames stay within one RTT.
* **Provider capacity planning.**
  * The GPU becomes cheaper per row-token: 2.83x the time for 4x the rows today.
  * Maskgen slots per second rise P x while the user is active.

## 5. Survivor S2: metro-region GPUs

tok/s against RTT, fused2 [est]:

| RTT (ms) | 2 | 5 | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|
| 7B | 6.77 | 3.17 | 2.07 | 1.68 | 1.41 | 1.14 | 0.87 |
| 32B | 2.68 | 1.32 | 0.88 | 0.72 | 0.61 | 0.49 | 0.37 |
| Qwen3-14B | 4.60 | 2.19 | 1.43 | 1.17 | 0.98 | 0.80 | 0.60 |

**2x needs RTT <= 9.7 ms (7B) / 9.5 ms (32B).** This is a provider-placement decision: pods in metro data centres
or cloud regions. Placement inside ISP networks (C30) is ruled out.

Typical access latency to an in-metro server [pub, unverified: FCC Measuring Broadband America style figures,
operator reports]:
* ~3-10 ms on fibre;
* ~10-20 ms on DOCSIS cable;
* 15-40 ms on 5G.

So S2 doubles the speed for fibre users in a metro with a pod. For the others the 20 ms is mostly last mile.

Security is unchanged. The signed endpoint directory, region routing and placement controller exist
(`docs/sdk/wan.md`, `docs/operations/placement.md`), and the mask stock moves between endpoints of the same pack.

Costs:
* pods per metro;
* lower utilisation per pod;
* `tcp_slow_start_after_idle = 0` everywhere.

It stacks with S1: P = 4 at 8 ms on fibre gives **6.2 (7B) and 2.4 (32B)** tok/s [est].

## 6. The killed placement rows, argued

* **C17, a relay VM under the user's cloud account** (ruled out by the user).
  * Its operator can read the VM's memory, so confidentiality would rest on a trusted third party. That is
    stronger than non-collusion: that party alone breaks confidentiality.
  * If the VM sits on the GPUs' own cloud, the same infrastructure sees both halves.
  * It would have been 22.8 / 9.9 tok/s [est].
* **C30, GPUs in ISP networks** (ruled out). They would give RTT ~3 ms: 4.9 / 2.0 tok/s [est].
* **C19, a home box.** Its RTT is the same last mile, and holding weights there is the cancelled weight-split.

## 7. C29: sub-vector streaming (requested): what it buys, and whether the lane does it

**Does the lane stream today? No.**
* The lane wire format (`rust/pgw-lane/src/proto.rs`, versions 1-2) is frame-based: a 48-byte header carries
  `body_len`, and the body follows.
* The service runs the item only when the whole body is in. The client uses a reply only when the whole reply
  frame is in.
* TCP pipelines the bytes of one frame, but nothing consumes them early.

**Within one trip, up and down cannot overlap.** Every output of a GEMV needs every input:
`H_i = R_i + sum_k W1_ik x_k`, and stage 2 (`Z = W2 H`) needs every `H`. So the first reply byte cannot leave
before the last request byte has arrived. "RTT + max(up, down)" is unattainable for one trip. Intra-trip streaming
only hides the client's non-linear work and the GPU's column-block accumulation behind the transfers (`intra`
below).

**Across trips it does work (cut-through).** Both non-linear stages progress chunk by chunk:
* **SiLU x up is elementwise.**
  1. The provider returns `H` first; the client needs `rms(H)`.
  2. It then returns the `[gate_i | up_i]` rows interleaved.
  3. Each chunk gives `m_i`, which is a chunk of the next trip's upload. The residual `R` for the next trip is
     ready right after `H`.
* **Attention is per KV group.** With `qkv` rows ordered by KV group, each group gives its heads' `a_h`: a chunk
  of the next `o` input. That is 4 chunks at 7B and 8 at 32B.

So trip j+1's upload streams while trip j's download arrives. A boundary costs about `max(down_j, up_{j+1}) +
tail` instead of `down_j + up_{j+1}`.

Safety:
* Checks run when a trip's last chunk is in, before anything is released.
* The uploads derived from unchecked chunks are freshly masked, so they are uniform whatever the chunk held.
* `chunked_trip.py` shows the streamed pair trip is bit-identical to the plain one at every chunking, and that
  one tampered element in one streamed chunk fails the deferred Freivalds check (tested).

tok/s, RTT 20 ms, one row (`streaming_model.py`) [est]:

| link | 7B frame (today) | 7B intra | 7B cut-through | 32B frame | 32B cut-through | 7B P = 4 one group, frame -> cut |
|---|---|---|---|---|---|---|
| unlimited | 0.865 | 0.865 | 0.865 | 0.373 | 0.373 | 3.26 -> 3.26 |
| 1000/1000 (1 Gbit/s) | 0.770 | 0.786 | **0.811** (x1.05) | 0.319 | 0.344 (x1.08) | 2.23 -> 2.58 (x1.16) |
| 100/100 (100 Mbit/s) | 0.387 | 0.391 | **0.474** (x1.23) | 0.138 | 0.179 (x1.30) | 0.58 -> 0.79 (x1.37) |
| 1000/50 cable | 0.439 | 0.444 | 0.459 (x1.05) | 0.157 | 0.166 | 0.70 -> 0.75 |
| 100/10 | 0.138 | 0.139 | 0.155 (x1.12) | 0.044 | 0.050 | 0.16 -> 0.18 |

Reading:
* Because `max(U, D) >= (U + D) / 2`, the gain is bounded by 1.5x even with RTT -> 0 (tested).
* It is largest where up and down are balanced and comparable to the RTT, i.e. symmetric 100 Mbit/s.
* It is small on asymmetric cable, where the upload dominates, and on 1 Gbit/s, where the bytes are small next to
  the RTT.

**Verdict:** worth building as lane format 3 (chunked frames with a per-chunk header, `H` first, row order by KV
group and gate/up pairs). It is cheap, constraint-clean and exact, and it grows with S1's bytes. It is not a 2x
design.

## 8. T1 = C27: typing-ahead prefill (requested)

**Idea.** While the user types, the client commits stable tokens (at word boundaries, since tokenisation of the
current word is unstable) and prefills them into its KV cache. At send, only the last chunk is left.

Chunks of one sequence pipeline as a wavefront: chunk k+1 can start layer l once chunk k has finished it. The
prefill therefore keeps up as long as the link carries the slot rate.

The rate needed [est]: 40 wpm x 1.33 tokens per word = **0.89 tokens/s**.

TTFT on a 20 ms RTT, frame lane, one prefill pass (`typeahead_model.py`) [est]:

| model | link | prompt tokens | TTFT today | TTFT typing-ahead (final chunk) | x |
|---|---|---|---|---|---|
| 7B | 1000/1000 | 30 / 100 / 300 | 5.9 / 16.9 / 48.6 s | 1.8 s | 3.3 / 9.6 / 27 |
| 7B | 1000/50 | 30 / 100 / 300 | 35 / 114 / 341 s | 5.7 s | 6 / 20 / 60 |
| 32B | 1000/1000 | 30 / 100 / 300 | 18 / 55 / 160 s | 4.7 s | 3.9 / 11.7 / 34 |

TTFT today is bandwidth-bound: about 15.6 MB per prompt row at 7B.

**What it leaks, unpadded.**
* **Row counts per interval.** These give the typing cadence and word lengths. Keystroke timing is a known side
  channel for content and identity (SSH keystroke timing, Song, Wagner and Tian, USENIX Security 2001 [pub,
  unverified]; keystroke-dynamics biometrics).
* **Edits.** Backspace means the client truncates its KV cache locally, and the rewritten tokens appear as extra
  rows, so the volume of corrections shows.
* **Pastes**, as bursts.
* **The compose session's start, end and duration.**

**How to pad.**
* While a compose session is open, send one pass of exactly `c` rows every `slot` seconds: real committed tokens
  plus dummy rows.
* For the provider every linear is row-wise. Real and dummy rows therefore travel in **one item** of a fixed row
  count, so the item table shows no split. The engine change: dummy rows inside one sequence's item whose
  attention outputs are discarded and never written to the KV.
* Edits and rewrites draw on the same budget, so they are invisible while the backlog stays under `c` per slot.
* At send, flush the remaining backlog B padded up to a public bucket, e.g. the next of {c, 4c, 16c, ...}.
* **What remains visible:**
  * the compose session's duration;
  * the flush bucket, which is coarser than today's exact prompt length (revealed today at send);
  * a coarse "typed vs pasted" signal: a large backlog at send means a paste.
* Closing these needs either a slot clock that runs whenever the app is open, at a cost, or padding every send
  to a fixed bucket. Both are product choices.

**Cost of the padding** [est]:

| | 7B up / down per row-per-second | 32B up / down per row-per-second | masks |
|---|---|---|---|
| per row-token | 47 / 78 Mbit/s | 154 / 260 Mbit/s | 1 K56 slot per row: 0.21 / 0.67 cores with the 7-digit factory |

* c = 1 row/s (just above 0.89 tok/s) fits 1 Gbit/s fibre at both sizes, and 100/100 at 7B.
* It does **not** fit any cable uplink (50 Mbit/s or less).
* c = 2 needs 93 / 308 Mbit/s up.

**Verdict.** It survives on its metric: 9-12x TTFT for a 100-token prompt on fibre, and the only lever here that
moves TTFT by an order of magnitude. Opt-in, padded, fibre-class links only. It does not change tok/s.

## 9. What would reopen the killed rows

* **C09:** an exact 12-bit LUT round in <= 5 ms (the FHE gate). Its ceiling is still L trips, i.e. 2x.
* **C13:** a competitive chat model trained with parallel blocks: L + 1 trips, 1.9x, and it stacks with S1, S2
  and C29.
* **C12:** a 32B-class model at <= 32 layers would give 2x on its own.
* **The S1 / T1 uplink limit:** a narrower exact fused ring. No K32 stage exists (`mask-cost-consumer.md` 12).

## 10. Reproduce

```bash
cd pgw
python research/design_search/design_numbers.py      # all tables -> results/design_numbers.json
python research/design_search/fanout_sim.py          # S1 grid
python research/design_search/streaming_model.py     # C29
python research/design_search/typeahead_model.py     # C27 / T1
python -m pytest research/design_search -q           # 40 tests
python research/design_search/fanout_engine.py --hf-dir <Qwen2.5-0.5B-Instruct snapshot> --widths 1,2,4
```
