# Consumer chat: quality per round trip from existing open weights (parallel-native, sequential, MoE)

Date: 2026-11-28. The question: which pretrained open-weight models give the best output quality per client-GPU round
trip, with no training, no trusted hardware, and the privacy and integrity guarantees unchanged. The client runs every
non-linear stage, so a pass costs one trip per sequential non-linear stop. That is `2L + 1` for a standard
(sequential) block with the fused2 schedule and the head folded, and `L + 1` for a parallel attention+MLP block
(`pgw.engine.fused_mixed`). At a consumer RTT of 15-30 ms, `tok/s ~ 1 / (trips x RTT)`.

Builds on `parallel-conversion.md` (converting sequential models costs quality), `consumer-model-depth.md` (the first
survey; this file updates it with config-verified shapes, 2025-26 models and engine support) and
`consumer-round-trips.md` / `consumer-bandwidth.md` (the trip and byte model, used as is).

Tags: **[pub]** published number, with its source and harness; **[est]** derived from shapes and the shared model in
`benchmarks/round_trip_model.py` (not measured); **[measured]** run here (CPU, tiny random packs; no GPU was used).
Shapes come from each checkpoint's `config.json`, and architecture details from the HF modeling code
(transformers 5.23.0: `modeling_cohere.py`, `modeling_cohere2.py`, `modeling_stablelm.py`, `modeling_phi.py`,
`modeling_falcon_h1.py`, `modeling_ministral3.py`). The gated Cohere repos serve their model cards but not their
`config.json`, so the Cohere shapes were read from public mirrors that copy the original config (listed under Sources).
Tables: `python research/reviews/consumer_native_numbers.py`.

## 0. Summary

1. **The best quality per round trip of any pretrained open model is Cohere Command R7B: 33 trips per pass, about
   1.4 tok/s at RTT 20 ms [est], at Llama-3.1-8B-class quality [pub]. It is CC-BY-NC-4.0: non-commercial only.**
   Command R7B is natively parallel (one LayerNorm per layer, read by attention and the MLP; verified in
   `Cohere2DecoderLayer`), 32 layers. On the Open LLM Leaderboard v2 harness it averages 31.6, against 35.2 for
   Qwen2.5-7B (57 trips) and 23.8 for Llama-3.1-8B (65 trips). On Cohere's simple-evals it scores MMLU 65.2 and
   MMLU-Pro 42.4, against 71.1 / 46.5 for Llama-3.1-8B. Every 40-layer 14B-class sequential model costs 81 trips
   (0.60 tok/s), so R7B is 2.4x faster than any of them. It is also a generation weaker than Qwen3-8B/14B.
2. **No natively parallel model with a commercial licence is worth serving.** Every parallel-native family was checked
   from its config and modeling code. All Cohere models (Command R / R7B / R+ / A / A Reasoning, Aya 23, Aya Expanse,
   Tiny Aya) are CC-BY-NC. StableLM-2-12B-chat is non-commercial too, and weak (OLB 16.8). The commercially licensed
   ones are 2-3 generations behind: Falcon2-11B (60 layers, OLB 13.9), Phi-2 (OLB 15.5, no chat tune), GPT-J,
   GPT-NeoX and Pythia (OLB about 6, near chance). The 2025-26 releases checked here (Qwen3, Gemma 3, Mistral Small
   3.x, Ministral 3, Phi-4, OLMo 3, EXAONE 4, GLM-4-0414, Granite 3.3, SmolLM3, Seed-OSS, Apertus) are all
   sequential. Falcon-H1 is a hybrid with the attention and Mamba mixer in parallel, but its MLP is sequential, so it
   has two stops per layer plus an SSM.
3. **Engine support for the Cohere family is done, opt-in and exact [measured].** It covers `cohere` (Command R,
   Aya Expanse) and `cohere2` (R7B, Command A, Tiny Aya), and runs as all-parallel maps on the mixed engine,
   `L + 1` trips per pass. Four pieces:
   * **LayerNorm centring** is folded into the following linear.
   * **Interleaved RoPE**: the q/k rows of each head are permuted at pack time.
   * **`logit_scale`** is folded into the final norm.
   * **cohere2 attention**: sliding-window attention plus NoPE full-attention layers, on the client.

   On tiny random HF checkpoints the pack's float reference equals Hugging Face's logits to 1e-4 relative.
   Masked == plain bit for bit, including over the trip lane. Every pass makes exactly `L + 1` trips, and tampering
   with any single trip of a pass raises. No existing output or fingerprint changes. Section 3 has the details.
4. **Sequential models, 10-30B: the depth sets the speed, and the 40-layer class wins.** Qwen3-14B,
   Ministral-3-14B-2512, Mistral-Small-3.2-24B, Magistral-Small and Phi-4 all have 40 layers (81 trips,
   0.59-0.60 tok/s [est]). A 24B model therefore costs the same trips as Qwen3-14B and differs only in wire: 37 MB per
   token against 25 MB. Gemma-3-27B has 62 layers (125 trips), Qwen3-32B / OLMo-3-32B / EXAONE-4-32B / Seed-OSS-36B
   have 64 (129), and Qwen2.5-14B / Gemma-3-12B have 48 (97).
   * **Recommendation: Qwen3-14B** (Apache-2.0, already supported).
   * **Co-equal alternative: Ministral-3-14B-2512** (Apache-2.0, 4 % less wire). Mistral's own harness rates it above
     Qwen3-14B on Arena-Hard (55.1 vs 42.7) [pub]. It is now packable as a Llama pack: the text tower only, BF16
     weights, at most 16k tokens of context.
   * **Mistral Small 3 / 3.1 / 3.2 and Magistral** are packable too, through the same new adapter (tiny-pack tests,
     section 4).
5. **MoE (paper only): computing only the chosen experts leaks the routing, which is not acceptable.** Hiding the
   routing keeps `2L + 1` trips and needs no extra trip and no secure multiplication: the router is folded into the
   gate_up stage, and the client weights its activations before the down trip. It does multiply the expert wire by
   `E / k`: 51 MB per token for gpt-oss-20b and 106 MB for Qwen3-30B-A3B. Only gpt-oss-20b (24 layers, 49 trips)
   comes close: 0.66 tok/s on symmetric gigabit fibre, against 0.53 for Qwen3-14B, and 0.14 on a 300/30 cable line,
   against 0.21 [est]. Verdict: not for the consumer product now. Section 5 has the details.

| candidate | licence | trips / pass | tok/s at 20 ms, `1/(trips x RTT)` | tok/s, full model [est] | quality [pub] | engine |
|---|---|---:|---:|---:|---|---|
| **Command R7B** (cohere2, 32L) | **CC-BY-NC-4.0** | **33** | 1.52 | **1.44** (1.21 on fibre 1000/1000) | OLB v2 avg 31.6; MMLU 65.2, MMLU-Pro 42.4, IFEval 77.9 | **done here** (all-parallel map) |
| Aya Expanse 32B / Command R 08-2024 (cohere, 40L) | **CC-BY-NC-4.0** | 41 | 1.22 | 1.12 | OLB v2 avg 29.7 (AE-32B), MMLU-Pro raw 41.3 | done here |
| **Qwen3-14B** (40L) | Apache-2.0 | 81 | 0.62 | **0.60** (0.53) | Arena-Hard v1 86.3, MMLU-Redux 82.0 | supported |
| **Ministral-3-14B-2512** (40L) | Apache-2.0 | 81 | 0.62 | 0.60 (0.53) | Arena-Hard 55.1 vs Qwen3-14B 42.7 (Mistral's harness); MMLU-Redux (base) 82.0 | done here (text tower, BF16, 16k) |
| Mistral-Small-3.2-24B (40L) | Apache-2.0 | 81 | 0.62 | 0.59 (0.50) | MMLU-Pro 69.1, Arena-Hard v2 43.1 | done here (text tower) |
| Qwen3-8B (36L) | Apache-2.0 | 73 | 0.68 | 0.67 (0.61) | Arena-Hard v1 79.6, MMLU-Redux 79.5 | supported |
| Qwen3-14B + 25 % training-free conversion | Apache-2.0 | 65-71 | 0.70-0.77 | ~0.68-0.74 | chat top-1 ~0.9 of the original (extrapolated, `parallel-conversion.md`) | done (mixed map) |

With the shipped draft head (1.7 tokens per pass, 3 rows) every figure rises about 1.6x, and the wire term about
3x. The table leaves that out to keep the comparison simple.

## 1. Cost model (shared, unchanged)

* Trips: `L + 1` for parallel blocks and `2L + 1` for sequential ones. The head is folded into the last trip, and
  layer 0's input trip is kept (it disappears with `local_qkv0`). Mixed maps cost `1 + 2S + P`. These counts are
  exact (engine tests).
* tok/s [est]: `benchmarks/round_trip_model.consumer_pass_ms`. A pass costs `trips x (RTT + 0.05 ms)`, plus H100
  device time (weights read once; 2 GPUs above 20B), the measured client work per element, and 2 ms of serving.
* Wire [est]: `row_bytes` for one decode row: fused K56 ring, 7 bytes per element, masks made ahead of time.
  `link_ms` adds the link classes of `consumer-bandwidth.md` (TCP and TLS overhead, ACKs).
* **A parallel trip moves about twice the bytes of a sequential one, but a token moves about the same bytes.** A
  parallel trip carries `[attn | mlp]` up and `[qkv | gate_up]` down, so parallel blocks halve the trips and leave the
  bytes per token alone. For example, Command R7B moves 472 kB per trip and 15.6 MB per token, against 234 kB and
  17.1 MB for Qwen3-8B. Bytes per token scale with `L x (d + I)`, so they track parameters divided by width.
* Cohere's 256k vocabulary costs 1.8 MB per token of logits download (the folded head's `Z`), against 1.1 MB for
  Qwen's 152k.

## 2. Natively parallel-block models (verified from config and modeling code)

"Parallel" means attention and the MLP read the same normalised input and are added to the same residual. In HF code
that is `h + attn(ln(h)) + mlp(ln(h))` with one norm (Cohere, GPT-J, Phi-2, StableLM with `use_parallel_residual`,
Falcon-7B/11B with `num_ln_in_parallel_attn = 1`). The two-norm form is `h + attn(ln1 h) + mlp(ln2 h)` (GPT-NeoX/Pythia,
Falcon-40B). The mixed engine runs both forms; the gains of `ln1` and `ln2` fold into the stacked `[qkv ; gate_up]`.

| model | `model_type` | layers | hidden / inter. | heads q/kv x hd | params B [pub] | licence | quality [pub] | details the engine needs |
|---|---|---:|---|---|---:|---|---|---|
| **Command R7B** (12-2024) | cohere2 | 32 | 4096 / 14336 | 32/8 x 128 | 8.03 | **CC-BY-NC-4.0** | OLB v2 avg 31.6: IFEval 77.1, BBH 36.0, MATH-L5 29.9, GPQA 7.8, MuSR 10.2, MMLU-Pro 35.7 raw. Cohere simple-evals: MMLU 65.2, MMLU-Pro 42.4, GPQA 26.3, IFEval 77.9 | LayerNorm without bias (eps 1e-5); `logit_scale` 0.25; tied head; interleaved RoPE (θ 5e4); layers 1-3 of each 4 slide (window 4096) with RoPE, every 4th is full attention without RoPE (NoPE); no QK-norm; config context 8192 (card: 128K) |
| Command R7B Arabic (02-2025) | cohere2 | (R7B) | | | 8 | **CC-BY-NC** | Arabic variant | config not fetched (no mirror) |
| **Aya Expanse 8B** | cohere | 32 | 4096 / 14336 | 32/8 x 128 | 8.03 | **CC-BY-NC-4.0** | OLB v2 avg 22.4, IFEval 63.6, MMLU-Pro 30.0 raw | LayerNorm; `logit_scale` 0.125; tied (the HF default); interleaved RoPE θ 1e4; full attention, context 8192 |
| **Aya Expanse 32B** | cohere | 40 | 8192 / 24576 | 64/8 x 128 | 32.3 | **CC-BY-NC-4.0** | OLB v2 avg 29.7, IFEval 73.0, MMLU-Pro 41.3 raw | `logit_scale` 0.0625; θ 4e6; context 8192 |
| Command R (08-2024) | cohere | 40 | 8192 / 24576 | 64/8 x 128 | 32 | **CC-BY-NC-4.0** | no common-harness numbers found | as Aya Expanse 32B, context 131072 |
| Command R (v01) | cohere | 40 | 8192 / 22528 | 64/64 x 128 (MHA) | 35.0 | **CC-BY-NC-4.0** | OLB v2 avg 25.9, MMLU-Pro 33.7 raw | tied; θ 8e6 |
| Command R+ (04 / 08-2024) | cohere | (not verified: gated) | | | 103.8 | **CC-BY-NC-4.0** | OLB v2 avg 30.9 / 33.6 | `use_qk_norm` (per-head LayerNorm): refused by the adapter |
| **Command A** (03-2025) | cohere2 | 64 | 12288 / 36864 | 96/8 x 128 | 111 | **CC-BY-NC-4.0** | Cohere simple-evals: MMLU 85.5, MMLU-Pro 69.6, GPQA 50.8, IFEval 90.9 | as R7B, `logit_scale` 0.25, context 262144 |
| Command A Reasoning (08-2025) | cohere2 | 64 | as Command A | | 111 | **CC-BY-NC-4.0** | (not collected) | as Command A |
| Tiny Aya 3.35B (2026) | cohere2 | 36 | 2048 / 11008 | 16/4 x 128 | 3.35 | **CC-BY-NC-4.0** | multilingual; no common-harness numbers | `logit_scale` 1.0, tied, window 4096, 3 sliding : 1 NoPE |
| Aya 23 8B / 35B | cohere | | | | 8 / 35 | **CC-BY-NC-4.0** | OLB v2 avg 16.0 / 24.8 | |
| StableLM-2-12B(-chat) | stablelm | 40 | 5120 / 13824 | 32/8 x 160 | 12.1 | **Stability non-commercial research** | OLB v2 avg 16.8 (chat) / 14.0 (base) | one LayerNorm with bias; per-head QK LayerNorm; partial rotary 25 %; SwiGLU |
| Falcon2-11B | falcon | 60 | 4096 / 16384 (GELU) | 32/8 x 128 | 11.1 | TII Falcon 2.0 (Apache-based, AUP) | OLB v2 avg 13.9; MMLU 58.4 (card) | LayerNorm with bias, GELU MLP (no gate), one norm, θ 5e5 |
| Falcon-7B / 40B | falcon | 32 / 60 | 4544 / 8192 | MQA / 128 q 8 kv | 7 / 40 | Apache-2.0 | OLB v2 avg 5.1 (7B-instruct) / 11.4 | as Falcon2; 40B has two norms |
| GPT-J-6B | gptj | 28 | 4096 / 16384 (GELU) | 16 MHA | 6.0 | Apache-2.0 | OLB v2 avg 6.6 | LayerNorm with bias, partial interleaved rotary (64 of 256), head with bias |
| Pythia-12B / GPT-NeoX-20B | gpt_neox | 36 / 44 | 5120 / 6144 | 40 / 64 MHA | 12 / 20.7 | Apache-2.0 | OLB v2 avg 6.1 / 6.1 | two LayerNorms with bias (`use_parallel_residual`), GELU, rotary 25 % |
| Phi-2 | phi | 32 | 2560 / 10240 (GELU) | 32 MHA | 2.78 | MIT | OLB v2 avg 15.5 (base, no official chat) | one LayerNorm with bias, partial rotary 0.4, head with bias |
| Falcon-H1 7B / 34B | falcon_h1 | 44 / 72 | 3072 / 5120 | | 7 / 34 | Falcon LLM licence | | **not parallel-native**: attention parallel with a Mamba2 mixer, then a sequential MLP. Two stops plus the SSM's recurrent state |

The OLB v2 entries all come from one harness (Open LLM Leaderboard v2, `open-llm-leaderboard/contents`, archived
2025-03). The MMLU-Pro "raw" column is the plain accuracy before the leaderboard's normalisation. Comparison points on
the same harness:

| model | OLB avg | IFEval | MMLU-Pro raw |
|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | 35.2 | 75.9 | 42.9 |
| Qwen2.5-14B-Instruct | 41.3 | 81.6 | 49.0 |
| Qwen2.5-32B-Instruct | 46.6 | 83.5 | 56.7 |
| Llama-3.1-8B-Instruct | 23.8 | 49.2 | 38.0 |
| Gemma-2-9B-it | 32.1 | 74.4 | 38.8 |
| Phi-4 | 30.4 | 5.9 (template issue) | 52.9 |
| Falcon3-10B-Instruct | 35.5 | 78.2 | 44.3 |

Qwen3, Gemma 3 and Mistral 3.x came after the leaderboard closed.

**Reading.** The Cohere family is the only parallel-native line with modern quality, and all of it is non-commercial.
Command R7B is the best of it per trip: it beats Aya Expanse 32B on the OLB average at 33 trips instead of 41.
Command A is frontier-class (MMLU-Pro 69.6) at 65 trips, but it is 111B, so 74 MB per token on the wire and a
multi-GPU provider. StableLM-2-12B would be the next-easiest family for the engine (one LayerNorm with a bias, which
folds into the next linear's bias like the gain), but it is non-commercial and weak. Falcon / GPT-J / NeoX / Phi-2
would need a GELU MLP on the client (cheap) and bias handling, for no useful quality. **Verdict: Cohere is the one
parallel-native family worth engine support, and only for research or under a commercial licence negotiated with
Cohere.** Cohere's cards point to its sales team for commercial use.

## 3. Engine support: Cohere on the mixed engine (implemented, opt-in) [measured]

**Pack adapter** (`pgw.modelpack.cohere`; used by `InMemoryPack.from_hf` and `pack_checkpoint`; the shard-wise packer
refuses Cohere checkpoints for now). It presents a Cohere checkpoint in the Llama layout the packer already reads:
* `layers.{i}.input_norm` and `layers.{i}.post_attn_norm` both hold the layer's `input_layernorm` gain. There is one
  norm, so the parallel path's two gains coincide and the stacked fold uses it once.
* `arch.parallel_layers` lists every layer and is pinned by the fingerprint. The standard schedule, fused2, the
  parallel prototype and any other map all refuse the pack (tested), so it can never run as sequential blocks.
  `pack_checkpoint(parallel_layers=...)` cannot change that.
* **Interleaved RoPE.** HF's Cohere `rotate_half` pairs dimensions `(2j, 2j + 1)`, and the frequencies are
  `repeat_interleave`-d. The adapter reorders the rows of every q and k head to `[0, 2, ..., 1, 3, ...]`. The
  engine's half-split RoPE then rotates exactly the pairs HF rotates, and a permutation shared by q and k leaves
  every attention score unchanged. `v` is not touched.
* **`logit_scale`** is folded into the final norm's gain: `s E (g . x) = E ((s g) . x)`. The head stays tied, and every
  path that reads the final norm gets the scale.
* **Refused (fail closed):** `use_qk_norm` (Command R+), linear biases, partial rotary, other position-embedding
  types.

**Arch fields** (`ArchConfig`, all optional; each is dropped from the serialised manifest when unset, so every
existing pack keeps its fingerprint, tested):
* `sliding_window` and `sliding_layers` (cohere2's `sliding_attention` layers);
* `nope_layers` (cohere2's full-attention layers; HF's `Cohere2Attention` applies RoPE on sliding layers only).

The norm type follows from the arch (`uses_layer_norm`). `rms_norm_eps` holds `layer_norm_eps`.

**Mixed engine** (`pgw.engine.fused_mixed`, `pgw.engine.model`):
* **LayerNorm, mean-centred and without bias.** Centring is linear, `C = I - 11^T / d`. Every norm's following linear
  is folded as `int8(W diag(g) C diag(grid))`: `W diag(g)` minus its row means, then the residual grid. This covers
  every parallel layer's stacked `[qkv ; gate_up]`, layer 0's input stage and the folded head. The provider's `Z`
  is therefore the product with the centred residual, and the client scales it by `1 / sqrt(var(h) + eps)`
  (`ln_rinv_rows`) instead of `1 / rms(h)`. Only public weights change. The masks, the Freivalds checks over
  `F_(2^61-1)` and the range checks are fused2's, unchanged.
* **cohere2 attention.** Sliding-window attention (keys `p - W < k <= p`, HF's `sliding_window_overlay`) and NoPE
  layers run in the client's attention. This adds no trip and changes nothing on the provider.
* **Guards.** A pack with these features runs only under a schedule that declares `cohere_features`. It needs the
  folded head (the gateway's float head applies RMSNorm) and the torch float ops (the native float ops and the
  native decode drivers have no LayerNorm or windows). The existing RMSNorm folds are unchanged bit for bit
  (`_fold_norm` calls fused2's `_fold` with the same operands).

**Tests (this box, CPU):**
* `tests/engine/test_cohere.py`: 58 tests on 4-layer random `CohereForCausalLM` and `Cohere2ForCausalLM`. They use
  non-unit norms, `logit_scale` 0.25, and for cohere2 a 4-key window on layers 0-2 with NoPE on layer 3, so 10-token
  prompts and decode steps cross the window.
  * The float64 reference of the pack equals HF's logits within 1e-4 relative, with HF carrying the pack's dequantized
    weights and the heads permuted back. A sequential reading of the same pack is more than 1e-2 off, so the parallel
    semantics matter.
  * The fixed-point engine is within 3 % of that reference, with argmax agreement of at least 0.8. One-token decoding
    across the window matches the prefill rows. Turning the window off moves the output 0.51 relative, against 0.008
    with it on, so the window is really applied.
  * Masked == plain bit for bit: two sequences, prefill plus decode across the window, with and without local qkv0,
    and with prefilled mask stock.
  * Exactly `L + 1` trips per decode pass (`L` with local qkv0), and every pair trip checks both `H` and `Z`.
  * No masked payload row repeats, and every provider value is a uniform ring element.
  * Tampering is caught on every trip: for each of the `L + 2` provider calls of a pass (layer 0's input; each
    layer's pair; the last trip's rows without logits; the head pair), tampering with `H`, with `Z`, or with `H` while
    recomputing `Z` raises `IntegrityError`.
  * An on-disk `pack_checkpoint` pack gives the same outputs bit for bit. The declared map is pinned, the refusals
    hold, and the existing archs' manifests are unchanged.
* `tests/engine/test_fused_mixed_lane.py` (+2): both Cohere archs over a real `LaneManager`. Item table v4 ends with
  `3.o+down/p+4.lm_head/p`. Exactly `4 x (L + 1)` lane calls for 4 passes, masked == plain bit for bit, and a tampering
  lane is caught.

What the real checkpoints need beyond this (not done):
* Command R7B: a bf16 download (gated) and a pinned pack.
* A K56 encrypted-factory run on the stacked parallel items.
* A GPU quality check of the fixed point at R7B's widths. At Qwen2.5-0.5B the exact pipeline of a mixed map stays
  within 0.5 % perplexity of float, but LayerNorm centring has not been measured at scale.
* The native fused2 decode driver does not run mixed maps (true of every mixed map).

## 4. Quality per layer among sequential models (10-30B focus)

Layer counts and widths come from `config.json`, verified 2026-11-28. Trips are `2L + 1` [est from exact counts].
Bandwidth is per token for one decode row. Quality comes from each vendor's harness [pub]:
* **AH1 / MR**: Arena-Hard v1 and MMLU-Redux, non-thinking, from the Qwen3 technical report's tables (one harness for
  every model in them; as cited in `consumer-model-depth.md`).
* **AH2**: Arena-Hard v2 from the model cards.
* **AH(M)**: the Arena-Hard column on the Ministral 3 card (Mistral's harness, where Qwen3-14B non-thinking scores
  42.7, so a v2-like scale).

| model | layers | hidden / inter. | params B | trips | tok/s at 20 ms (full model) [est] | MB up / down per token [est] | quality [pub] | licence | engine |
|---|---:|---|---:|---:|---:|---|---|---|---|
| Qwen2.5-7B-Instruct | 28 | 3584 / 18944 | 7.6 | 57 | 0.85 | 5.8 / 10.8 | AH1 52.0, MR 75.4 | Apache-2.0 | supported |
| Llama-3.1-8B-Instruct | 32 | 4096 / 14336 | 8.0 | 65 | 0.75 | 6.0 / 10.5 | AH1 30.1, MR 61.7 | Llama 3.1 | supported (llama) |
| Ministral-3-8B-2512 | 34 | 4096 / 14336 | 8.9 | 69 | 0.71 | 6.4 / 11.2 | AH(M) 50.9; MMLU-Redux (base) 79.3 | Apache-2.0 | done here (text tower) |
| Qwen3-8B | 36 | 4096 / 12288 | 8.2 | 73 | 0.67 | 6.2 / 10.9 | AH1 79.6, MR 79.5 | Apache-2.0 | supported (qwen3) |
| Qwen3-4B-Instruct-2507 | 36 | 2560 / 9728 | 4.0 | 73 | 0.67 | 4.4 / 8.8 | AH2 43.4, MMLU-Pro 69.6 | Apache-2.0 | supported (qwen3) |
| **Qwen3-14B** | **40** | 5120 / 17408 | 14.8 | **81** | **0.60** | 9.2 / 15.7 | **AH1 86.3, MR 82.0**; AH(M) 42.7 | Apache-2.0 | supported (qwen3) |
| **Ministral-3-14B-2512** | **40** | 5120 / 16384 | 13.9 | **81** | **0.60** | 8.9 / 14.7 | **AH(M) 55.1**, WildBench 68.5 (Qwen3-14B 65.1); MMLU-Redux (base) 82.0 (Qwen3-14B base 83.7) | Apache-2.0 | done here (text tower, BF16, 16k) |
| Mistral-Small-3.2-24B-2506 | 40 | 5120 / 32768 | 23.6 | 81 | 0.59 | 13.5 / 23.9 | MMLU 80.5, MMLU-Pro 69.1, GPQA-D 46.1, AH2 43.1 | Apache-2.0 | done here (text tower) |
| Mistral-Small-24B-2501 / Magistral-Small-2509 | 40 | 5120 / 32768 | 23.6 | 81 | 0.59 | 13.5 / 23.9 | 2501: MMLU-Pro 66.3, AH (Mistral) 87.3, IFEval 82.9 | Apache-2.0 | done here (`mistral` / text tower) |
| Phi-4 | 40 | 5120 / 17920 | 14.7 | 81 | 0.60 | 9.4 / 15.8 | AH1 75.4, MR 85.3; OLB IFEval 5.9 | MIT | not yet (`phi3`: fused `qkv_proj` / `gate_up_proj`; a row-split adapter like the Mistral one) |
| Granite-3.3-8B | 40 | 4096 / 12800 | 8.2 | 81 | 0.60 | 7.1 / 11.5 | (OLB, 3.2-8B: avg 30.8) | Apache-2.0 | not done (scalar multipliers, foldable) |
| Qwen2.5-14B / DeepSeek-R1-Distill-Qwen-14B | 48 | 5120 / 13824 | 14.8 | 97 | 0.50 | 9.8 / 16.2 | AH1 68.3, MR 80.0 | Apache-2.0 / MIT | supported |
| Gemma-3-12B | 48 | 3840 / 15360 | 12.2 | 97 | 0.50 | 9.1 / 30.6 | AH1 82.6, MR 77.8 | Gemma Terms | not done (sandwich norms) |
| Gemma-3-27B | 62 | 5376 / 21504 | 27.0 | 125 | 0.39 | 16.4 / 50.9 | AH1 86.8, MR 82.6 | Gemma Terms | not done |
| Qwen3-32B | 64 | 5120 / 25600 | 32.8 | 129 | 0.37 | 18.4 / 33.2 | AH1 92.8, MR 85.7 | Apache-2.0 | supported |
| OLMo-3-32B / EXAONE-4.0-32B / Seed-OSS-36B | 64 | 5120 / 27392-27648 | 32-36 | 129 | 0.37 | about 19 / 33-61 | | Apache-2.0 / EXAONE NC / Apache-2.0 | not done (post-norms / sliding / biases) |

**Reading.**
* **At 40 layers there are now five strong Apache-2.0 / MIT models.** Their trip cost is identical, so the choice is
  quality and wire. Mistral-Small-3.2 / Magistral move 1.5x the bytes of Qwen3-14B (`I = 32768`). On a 300/30 cable
  line that is 0.16 against 0.21 tok/s; on symmetric fibre, 0.50 against 0.53 [est]. Ministral-3-14B moves 4 % fewer
  bytes than Qwen3-14B.
* **Quality.** Qwen3-14B leads on Qwen's harness. Ministral-3-14B leads on Mistral's (AH 55.1 vs 42.7, WildBench 68.5
  vs 65.1). There is no common chat harness for the two, so on chat they should be treated as peers until a local A/B
  test exists. Mistral-Small-3.2 has more knowledge (MMLU-Pro 69.1) for 1.5x the wire.
* **Deeper models lose per trip.** Gemma-3-27B (62 layers) and every 64-layer 32B model buy a few points of
  Arena-Hard for 1.55-1.6x the trips. Qwen3-8B (36 layers, 73 trips) costs only 10 % fewer trips than Qwen3-14B and
  is clearly weaker, so it is not a better trade.
* **The Gemma 3 sandwich norms do not need a third trip [est; design, not built].** This corrects
  `consumer-model-depth.md`. The trip returns `H_o = W_o a` without the residual, and separately
  `Z1 = W_gu' R` (the residual alone) and `Z2 = W_gu'' H_o`. The client then forms
  `z = (Z1 + c Z2) / rms(h1)`, where `c = 1 / rms(o_out)` comes from the same trip. Masking keeps fused2's
  single-depth corrections: a fresh `v` is added to `H_o` as fused2 adds it to `R`. The cost is one extra product per
  trip, about 1.5-3x the download. Gemma 3 thus stays at `2L + 1`, but it has 48-62 layers, so it still loses per
  trip.

**Engine check of the top picks.**
* **Qwen3-14B**: supported (qwen3 arch, tested before).
* **Ministral-3-14B / 8B, Mistral Small 3 / 3.1 / 3.2, Magistral Small**: these are Llama decoders, and an adapter
  now packs them as Llama packs (`pgw.modelpack.mistral`):
  * `mistral` without a short sliding window maps to llama.
  * `mistral3` loads the text tower only (`language_model.model.*` or `model.language_model.*`; vision tensors are
    never read).
  * `ministral3` adds a Llama-4 query scale `1 + 0.1 log(1 + floor(pos / 16384))`, which is exactly 1 below 16384.
    The pack serves 16384 positions; yarn's frequencies use its own factor, so they are unchanged.
  * Refused: a sliding window shorter than the context, other text towers, and FP8 checkpoints (Ministral 3
    Instruct ships FP8; its BF16 weights are a separate repo).

  `tests/engine/test_mistral.py` (6, [measured]):
  * `MistralForCausalLM` with an explicit `head_dim` gives a llama pack whose int8 reference matches HF within 2 %
    (argmax at least 0.9), and fused2 masked == plain bit for bit with `2L + 1` trips.
  * Both `mistral3` layouts, with dummy vision tensors, give the same pack fingerprint as the plain decoder, on disk
    too.
  * `Ministral3ForCausalLM` with yarn plus Llama-4 scaling matches HF below its original context.
  * The refusals hold.
* **Phi-4**: not done. Its `phi3` arch stores `qkv_proj` and `gate_up_proj` fused, in exactly the pack's row order
  (q, k, v and gate, up), so an adapter that slices them into virtual `q_proj` / ... tensors is all it needs.

## 5. MoE on paper (Mixtral-8x7B, Qwen3-30B-A3B, gpt-oss-20b)

**Selected experts only: this leaks the routing.** The provider would learn the expert choice of every token at every
layer: about `L log2 C(E, k)` bits per token. That is 24 x 15 = 360 bits for gpt-oss-20b (32 experts, top-4), about
2000 bits for Qwen3-30B-A3B (128, top-8) and 160 for Mixtral (8, top-2). This is far more than a token's entropy, and
routing patterns are known to identify tokens. It breaks pgw's statement that the provider sees only uniform values
of public shapes. **Not acceptable.**

**All experts on the provider ("hidden routing").** It works with the existing trip structure:
1. **The router is a linear on the same normalised input as the experts' gate_up.** Its `E` logits are extra rows of
   trip A's second stage: `Z = [W_gu(all experts) ; W_router] n2(h1)`. The client gets the router logits and every
   expert's gate/up in the same trip, chooses top-k, and computes `act_e = silu(gate_e) * up_e` for the chosen
   experts only.
2. **The gate-weighted combine is linear for the provider.** The client knows the weights `g_e` in plaintext, so it
   sends `u = [g_1 act_1, ..., g_E act_E]` with zeros for the unchosen experts, masked. The provider applies the
   concatenated `[down_1 ... down_E]` and adds the residual: one fused2 trip B, followed by the next layer's qkv. So
   there is **no extra trip and no secure multiplication**. The zeros are masked like every other value, and the
   Freivalds and range checks cover the larger matrices unchanged.
3. **The cost is wire and GPU** [est, `consumer_native_numbers.py`]:

| model | experts | layers | trips | MB up / down per token: hidden | MB up / down: routed (leaky) | H100 ms per token, hidden | tok/s at 20 ms: RTT + device, fibre 1000/1000, cable 300/30 |
|---|---|---:|---:|---|---|---:|---|
| gpt-oss-20b | 4 / 32 | 24 | 49 | 17.1 / 34.2 | 3.6 / 7.1 | 16.7 | 0.93 / 0.66 / 0.14 |
| Qwen3-30B-A3B-2507 | 8 / 128 | 48 | 97 | 35.8 / 70.2 | 4.8 / 8.3 | 24.3 | 0.47 / 0.33 / 0.07 |
| Mixtral-8x7B | 2 / 8 | 32 | 65 | 28.4 / 54.8 | 9.2 / 16.2 | 37.3 | 0.68 / 0.46 / 0.09 |
| (dense) Qwen3-14B | - | 40 | 81 | 9.2 / 15.7 | - | 13.5 | 0.60 / 0.53 / 0.21 |

* The upload grows with `E x moe_inter` per layer (all of `u`) and the download with `2 E x moe_inter`, which are
  `E / k` times the routed bytes on the expert linears. Device time is reading every expert once per token: 6x the
  routed GPU time per user, so fewer users per GPU. The mask factory grows by `E / k` on the expert linears too.
* PIR-style retrieval of only the chosen experts' outputs does not help. The outputs are fresh every token, so
  single-server PIR still makes the provider compute everything, and it adds homomorphic work per token.

**Verdict.**
* Qwen3-30B-A3B and Mixtral are worse than dense models on every axis here: more layers or more bytes for their
  quality.
* gpt-oss-20b (Apache-2.0) is the one interesting case. With 24 layers it needs 49 trips, the fewest of any
  32B-class model, and on symmetric gigabit it edges Qwen3-14B (0.66 vs 0.53 tok/s). But it needs 51 MB per token,
  so it loses badly on asymmetric consumer lines (0.14 vs 0.21 on 300/30). It is a reasoning model with long traces.
  It also needs large engine work: attention sinks, alternating 128-token windows, linear biases, the clamped SwiGLU,
  MXFP4 weights requantised to int8 (a new quality risk), and a large item table.
* **Not for the consumer product now.** Revisit gpt-oss-20b only if symmetric fibre is the target link and a
  quality run at int8 holds up.

## 6. Recommendation (consumer chat, about 10-30B)

1. **Commercial default: Qwen3-14B.** 81 trips, 0.60 tok/s at 20 ms, about 1.0 with the shipped draft head [est].
   Apache-2.0, supported. Add the training-free 25 % parallel map (65-71 trips, +10-20 %) only after a chat-quality
   check (`parallel-conversion.md`).
2. **Evaluate Ministral-3-14B-2512 against it** (same trips, 4 % less wire, stronger on Mistral's chat evals). It is
   packable now (BF16 weights, text only, 16k context). The check is a local A/B on our chat prompts against
   Qwen3-14B. It needs a GPU (Kaggle) and was not run here: the Kaggle slots were held.
3. **Mistral-Small-3.2-24B** only if knowledge matters more than upload bandwidth (1.5x the bytes, same trips).
4. **Fast research mode: Command R7B** (33 trips, 1.44 tok/s [est], 2.4x the 40-layer models). It is CC-BY-NC, so it
   is usable for research and demos only, unless Cohere grants a commercial licence. The engine is ready; a pinned
   pack and a GPU quality run of the fixed point at its widths remain. Aya Expanse 32B / Command R 08-2024 (41 trips,
   1.12 tok/s) are the larger multilingual option under the same licence.
5. **Do not pursue** natively parallel commercial models (all weak), MoE for consumers (wire), Gemma 3 or 64-layer
   32B models (depth).

## 7. What remains

* GPU quality checks (none were run: both Kaggle slots were held by the higher-priority agent):
  * Command R7B through the exact pipeline (LayerNorm centring and the 256k head at 12 activation bits on K56A12C53).
  * Ministral-3-14B against Qwen3-14B on our chat set.
* Pinned packs and SDK sizing for Command R7B and Ministral-3-14B. The shard-wise packer takes neither Cohere nor the
  `mistral3` text tower yet (`pack_checkpoint` takes both).
* Mistral's `tekken` tokenizer: the packer copies HF tokenizer files only. Check that the BF16 repos ship
  `tokenizer.json`.
* Phi-4 adapter (row split of the fused `qkv_proj` / `gate_up_proj`), Granite multipliers, and Gemma 3 sandwich norms
  (design in section 4).
* The native fused2 decode driver for mixed / parallel maps, and the K56 encrypted factory on the stacked parallel
  items.

## Sources

* Configs (`config.json`, fetched 2026-11-28):
  * Gated Cohere originals through mirrors copying the original config: `mlx-community/c4ai-command-r7b-12-2024-bf16`,
    `SillyTilly/c4ai-command-r-08-2024`, `adalbertojunior/c4ai-command-r-v01`, `Cossale/aya-expanse-8b-formal`,
    `Andrewwwwww/aya-expanse-32b`, `unsloth/c4ai-command-a-03-2025`, `mlx-community/command-a-reasoning-08-2025-bf16`,
    `SushiOrbit/tinyaya-global-medical-fp16`. The Cohere model cards themselves are public.
  * Originals: `EleutherAI/gpt-j-6b`, `EleutherAI/pythia-12b`, `EleutherAI/gpt-neox-20b`, `tiiuae/falcon-7b`,
    `tiiuae/falcon-40b`, `tiiuae/falcon-11B`, `tiiuae/Falcon-H1-{7B,34B}-Instruct`, `stabilityai/stablelm-2-12b(-chat)`,
    `microsoft/phi-2`, `microsoft/phi-4`, `Qwen/Qwen3-{4B-Instruct-2507,8B,14B,32B,30B-A3B-Instruct-2507}`,
    `mistralai/{Mistral-Small-3.2-24B-Instruct-2506, Mistral-Small-24B-Instruct-2501, Magistral-Small-2509,
    Ministral-3-{8B,14B}-Instruct-2512, Ministral-8B-Instruct-2410, Mixtral-8x7B-Instruct-v0.1}`,
    `unsloth/gemma-3-{4b,12b,27b}-it`, `unsloth/Meta-Llama-3.1-8B-Instruct`, `unsloth/Llama-3.2-3B-Instruct`,
    `openai/gpt-oss-20b`, `allenai/Olmo-3-{7B-Instruct,32B-Think}`, `LGAI-EXAONE/EXAONE-4.0-32B`,
    `THUDM/GLM-4-9B-0414`, `ibm-granite/granite-3.3-8b-instruct`, `ByteDance-Seed/Seed-OSS-36B-Instruct`,
    `swiss-ai/Apertus-8B-Instruct-2509`, `HuggingFaceTB/SmolLM3-3B`.
* Architecture: transformers 5.23.0 modeling code (files listed at the top). In particular:
  * `Cohere2DecoderLayer` (one `input_layernorm`, `residual + attn + mlp`); `Cohere2Attention` (RoPE only when
    `sliding_window` is set); `Cohere2LayerNorm` (mean-centred, no bias); `rotate_half` interleaved;
    `logits * logit_scale`;
  * `masking_utils.sliding_window_overlay` (`kv > q - W`);
  * `Ministral3Attention` (`get_llama_4_attn_scale`).
* Quality:
  * Open LLM Leaderboard v2 contents (`open-llm-leaderboard/contents`, parquet, last submission 2025-03-13).
  * Cohere, "Command A: An Enterprise-Ready Large Language Model" (arXiv 2504.00698), Tables 1 and 3 (simple-evals:
    MMLU, MMLU-Pro, GPQA, IFEval, for Command A, Command R7B, Llama-3.1-8B, Ministral 8B, Gemma-2-9B).
  * Command R7B model card (OLB-style table).
  * Qwen3 technical report (arXiv 2505.09388), Tables 14-20, as cited in `consumer-model-depth.md`.
  * Model cards: Qwen3-4B-Instruct-2507, Mistral-Small-3.2-24B-Instruct-2506, Mistral-Small-24B-Instruct-2501,
    Ministral-3-14B-Instruct-2512, Falcon2-11B.
* Licences: the model cards (`license:` metadata and text). StableLM-2-12B-chat: "StabilityAI Non-Commercial Research
  Community License". Falcon2-11B: "TII Falcon License 2.0". Cohere: CC-BY-NC-4.0 with the Cohere Labs acceptable
  use policy.
