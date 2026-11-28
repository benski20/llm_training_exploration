# Converting sequential chat models to parallel attention+MLP blocks

Sibling studies write their own sections in this file (training-free layer selection, closed-form surrogates, ...).
Each section stands alone; all use the shared harness (`benchmarks/depth_prune_heal.py`), so the numbers compare.

<!-- angle 3 section begins -->
## Angle 3: the cheapest healing recipe (LoRA, partial and progressive conversion; free Kaggle T4s)

Date 2026-11-28. Script `benchmarks/parallel_heal.py` (on top of the shared harness), Kaggle builder
`benchmarks/kaggle/build_parallel.py`, tables `benchmarks/parallel_heal_report.py`, results
`benchmarks/results/parallel_heal/{kaggle_05b_r1,kaggle_2b_r1,kaggle_r3}/`. Everything below is **measured** unless
marked *estimate*: one seed, one short heal per variant, n = 400 per multiple-choice set (95 % interval about
+-0.05 near 0.5), 150 held-out chat prompts, about 100 held-out FineWeb-Edu documents x 1,024 tokens.

### Summary

1. **Partial conversion healed by LoRA distillation is cheap and works; full conversion is not cheap.** With 10-20
   minutes on one T4 (0.5-0.8M distillation tokens) per model:
   * **25 % of the layers parallel** (Qwen2.5-1.5B: 57 -> 50 trips): perplexity +3.6 %, chat top-1 agreement 0.92,
     MMLU / ARC / HellaSwag unchanged within noise (Qwen3-1.7B: +0.9 %, 0.93, unchanged).
   * **50 %** (57 -> 43 trips, -25 %): Qwen2.5-1.5B perplexity +9.5 %, agreement 0.87, MMLU -0.06, ARC and HellaSwag
     unchanged; Qwen3-1.7B +1.1 %, 0.85, MMLU -0.02, ARC-E -0.05. Healing roughly halves the training-free loss
     (agreement 0.67 -> 0.87) and is about as good as the sibling's best *training-free* 25 % map (1.5B: ppl 11.40 vs
     11.29, agreement 0.870 vs 0.864, KL 0.097 vs 0.099) at twice the trips saved.
   * **75 %** (57 -> 36): perplexity +18 %, agreement 0.82, MMLU -0.08 (Qwen2.5-1.5B).
   * **100 %** (L + 1 trips: 29): after 45 minutes (1.4-1.9M tokens) perplexity 1.4-1.7x, agreement 0.70-0.72,
     **MMLU at chance** for both 1.5B-class models (as at 0.5B, here and in `consumer-model-depth.md`).
2. **LoRA (rank 64 on q/k/v/o/gate/up/down) + trainable RMSNorm gains matches full-weight distillation at equal time**
   (0.5B, 50 %: ppl 16.13 vs 16.24, agreement 0.830 vs 0.825; 100 %: 27.2 vs 26.4, 0.677 vs 0.698) with 10 % of the
   trainable parameters. It is **not faster** on a T4 (the teacher pass and the full-vocabulary KL dominate: 1,290 vs
   1,340 tokens/s at 0.5B); its value is memory (1.5B-1.7B fits a 16 GB T4 next to its teacher; 14B fits one H100).
3. **QLoRA works for this, merged into the original weights**: training against an NF4 base (simulated) and merging
   the adapter into the bf16 weights costs little (1.5B, 50 %: ppl 11.57 vs 11.40, agreement 0.857 vs 0.870, MMLU
   0.537 vs 0.540); the merged model is better than the NF4 model it was trained on (11.88).
4. **Merged + int8 pack costs nothing extra**: every healed model loses <= 0.1 perplexity and <= 0.01 agreement after the
   int8 pack simulation (the same as the original model: 10.41 -> 10.43). Adapters merge into plain weights exactly
   (max logit difference 3e-7 on a test model); the GPU still only applies plain linear maps.
5. **What did not help** (0.5B, full conversion, 25 minutes): hidden-state matching on every layer output (weight 1:
   ppl 27.7 vs 27.2), a 3x higher LoRA learning rate (1e-3 vs 3e-4: no change), and **progressive conversion was much
   worse** (3 stages, least sensitive layers first: ppl 142 vs 27): the last stage converts the most sensitive layers
   (0, 1, ...) with a third of the budget left, the KL jumps from 0.19 to ~3 and does not recover in time.
6. **Best recipe:** pick the map (least sensitive layers; never layer 0 or 1), convert it in one step, heal with
   rank-64 LoRA + norm gains by full-vocabulary KL distillation from the original on the model's own chat answers
   (UltraChat prompts) mixed 1:2 with FineWeb-Edu, peak lr 3e-4, warmup + cosine over a fixed time budget; merge;
   pack int8 as usual. At 25-50 % this needs about 1M tokens at 1.5B.
7. **Cost estimate (not measured), one-time healing at 50 % converted**: Qwen3-4B ~0.5-1 H100-hour (or one ~5-6 h
   free Kaggle T4 x 2 session); **Qwen3-14B ~2-4 H100-hours** (QLoRA, one H100 80 GB, 10-20M tokens). Full conversion
   of Qwen3-14B (41 trips) is a different regime: 100M-1B tokens, ~15-150 H100-hours, and no evidence yet that MMLU
   recovers at any budget we could afford.

GPU used by this section: 9.8 T4-GPU-hours (three Kaggle T4 x 2 kernels: 95, 125 and 75 minutes; about 1 GPU-hour of
that idle after a variant-name parsing bug ended lane 1 of the first kernel early, since fixed and checked up front).

### Method

* **Conversion** (the harness's `make_parallel`): layer `l` computes `x + attn(n1 x) + mlp(n2 x)`; the MLP reads the
  layer input instead of `x + attn`. Converting `n` of `L` layers gives `2L - n` sequential stops, `2L - n + 1` trips
  per pass (the harness's convention; the sibling's mixed-map engine counts `1 + 2S + P`, the same number).
* **Map**: layers ranked by the MLP-input change `||n2(x) - n2(x + a)|| / ||n2(x + a)||` on the teacher (8 x 2
  calibration sequences), least sensitive first, as briefed. The sibling's section shows the MLP-*output* change and
  the greedy measured-KL order are better rankings, so healed numbers here are, if anything, pessimistic for a given
  share. Layer 0 is an outlier everywhere (1.6-1.7 at 1.5B-1.7B against <= 0.43 for every other layer).
* **Healing**: student = original weights, frozen fp16 base (LoRA) or fp32 (full; embeddings frozen); loss = KL(teacher
  || student) over the full vocabulary at every position (+ optional relative squared error of every layer's output
  residual); AdamW (0.9, 0.95), grad clip 1, batch 8 x 1,024 tokens, gradient checkpointing, fp16 autocast; schedule by
  wall time (5 % warmup, cosine to 2 %), so a variant uses exactly its budget. LoRA alpha = rank, B initialised to 0.
  QLoRA is simulated: the frozen base is replaced by its NF4 dequantization (blocks of 64, absmax, QLoRA's levels) and the
  adapter is merged into the original weights; the memory saving is not realized here, the quality effect is.
* **Data** (permissive only): UltraChat 200k prompts (MIT; revision pinned in the harness) answered greedily by the
  original model itself (no third-party model outputs; Qwen3 with `enable_thinking=False`), 0.87-0.89M tokens, plus
  FineWeb-Edu (ODC-By 1.0) at twice that; 2.6M tokens in all, of which a heal sees 0.5-2M (no repetition). OASST2 was
  not needed. Evaluation never trained on: held-out FineWeb-Edu perplexity, UltraChat `test_sft` prompts answered by the
  original (teacher-forced top-1 agreement and KL), MMLU (MIT), ARC (CC BY-SA 4.0), HellaSwag (MIT).
* **int8**: every decoder linear and the (untied) LM head per-row int8 as `pgw.core.ring.quantize_weight_rows`, with the
  preceding RMSNorm gain folded into the columns first (as the fused schedules fold it), 12-bit per-token activations at
  every linear input. A simulation of the pack, not the masked integer pipeline (the sibling measured that pipeline on a
  mixed map at 0.5B within 0.5 % perplexity of the float conversion).
* **Models (pinned)**: Qwen2.5-0.5B-Instruct `7ae5576`, Qwen2.5-1.5B-Instruct `989aa79`, Qwen3-1.7B `70d244c`
  (Apache-2.0). 3B / 4B were not run (deprioritised before the budget was spent).

### Results: quality vs trips vs healing time (merged, fp16; int8 columns after the pack simulation)

Heal minutes are on one T4 (teacher and student share it); tokens are distillation tokens seen. "ppl before" is the
converted model before healing (on the NF4 base for QLoRA).

| model | variant | parallel | trips | heal min | tokens | ppl before | ppl | chat top-1 | chat KL | MMLU | ARC-E | ARC-C | HellaSwag | int8 ppl | int8 top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | original | 0/24 | 49 | | | | 14.34 | 1.000 | 0.000 | 0.502 | 0.625 | 0.320 | 0.535 | 14.38 | 0.969 |
| Qwen2.5-0.5B | 25 % LoRA | 6/24 | 43 | 10 | 0.76M | 16.41 | 14.91 | 0.910 | 0.043 | 0.505 | 0.635 | 0.312 | 0.525 | 14.96 | 0.906 |
| Qwen2.5-0.5B | 50 % LoRA | 12/24 | 37 | 10 | 0.76M | 46.66 | 16.13 | 0.830 | 0.144 | 0.448 | 0.632 | 0.318 | 0.497 | 16.21 | 0.827 |
| Qwen2.5-0.5B | 50 % LoRA lr 1e-3 | 12/24 | 37 | 10 | 0.76M | 46.66 | 16.20 | 0.832 | 0.147 | 0.420 | 0.640 | 0.310 | 0.515 | 16.26 | 0.830 |
| Qwen2.5-0.5B | 50 % full weights | 12/24 | 37 | 10 | 0.77M | 46.65 | 16.24 | 0.825 | 0.158 | 0.443 | 0.655 | 0.315 | 0.502 | 16.28 | 0.824 |
| Qwen2.5-0.5B | 75 % LoRA | 18/24 | 31 | 10 | 0.76M | 94.97 | 17.99 | 0.770 | 0.268 | 0.390 | 0.598 | 0.310 | 0.463 | 18.07 | 0.768 |
| Qwen2.5-0.5B | 100 % LoRA | 24/24 | 25 | 25 | 1.94M | 1.7e6 | 27.22 | 0.677 | 0.589 | 0.250 | 0.450 | 0.230 | 0.383 | 27.33 | 0.677 |
| Qwen2.5-0.5B | 100 % LoRA + hidden-state loss | 24/24 | 25 | 25 | 1.92M | 1.7e6 | 27.72 | 0.657 | 0.646 | 0.242 | 0.415 | 0.228 | 0.372 | 27.84 | 0.656 |
| Qwen2.5-0.5B | 100 % LoRA progressive (3 stages) | 24/24 | 25 | 25 | 1.94M | | 142.4 | 0.356 | 2.577 | 0.247 | 0.312 | 0.200 | 0.302 | 143.7 | 0.356 |
| Qwen2.5-0.5B | 100 % full weights | 24/24 | 25 | 25 | 2.02M | 1.7e6 | 26.42 | 0.698 | 0.523 | 0.235 | 0.425 | 0.210 | 0.388 | 26.51 | 0.696 |
| Qwen2.5-1.5B | original | 0/28 | 57 | | | | 10.41 | 1.000 | 0.000 | 0.598 | 0.797 | 0.443 | 0.698 | 10.43 | 0.977 |
| Qwen2.5-1.5B | 25 % LoRA | 7/28 | 50 | 15 | 0.64M | 13.85 | 10.79 | 0.922 | 0.035 | 0.595 | 0.810 | 0.458 | 0.693 | 10.82 | 0.920 |
| Qwen2.5-1.5B | 50 % LoRA | 14/28 | 43 | 20 | 0.84M | 16.59 | 11.40 | 0.870 | 0.097 | 0.540 | 0.805 | 0.443 | 0.685 | 11.42 | 0.867 |
| Qwen2.5-1.5B | 50 % QLoRA (NF4 sim) | 14/28 | 43 | 20 | 0.83M | 18.34 | 11.57 | 0.857 | 0.113 | 0.537 | 0.800 | 0.448 | 0.680 | 11.59 | 0.856 |
| Qwen2.5-1.5B | 75 % LoRA | 21/28 | 36 | 20 | 0.83M | 23.23 | 12.28 | 0.817 | 0.196 | 0.517 | 0.740 | 0.407 | 0.657 | 12.31 | 0.815 |
| Qwen2.5-1.5B | 100 % LoRA | 28/28 | 29 | 45 | 1.90M | 4.0e5 | 18.14 | 0.716 | 0.504 | 0.245 | 0.568 | 0.295 | 0.505 | 18.17 | 0.716 |
| Qwen3-1.7B | original | 0/28 | 57 | | | | 15.68 | 1.000 | 0.000 | 0.557 | 0.738 | 0.407 | 0.623 | 15.33 | 0.966 |
| Qwen3-1.7B | 25 % LoRA | 7/28 | 50 | 15 | 0.47M | 18.52 | 15.82 | 0.935 | 0.041 | 0.565 | 0.735 | 0.405 | 0.632 | 15.73 | 0.927 |
| Qwen3-1.7B | 50 % LoRA | 14/28 | 43 | 20 | 0.62M | 25.09 | 15.86 | 0.853 | 0.197 | 0.537 | 0.685 | 0.385 | 0.618 | 15.75 | 0.851 |
| Qwen3-1.7B | 100 % LoRA | 28/28 | 29 | 45 | 1.39M | 1739 | 22.15 | 0.697 | 0.729 | 0.235 | 0.583 | 0.282 | 0.505 | 22.07 | 0.694 |

Notes. The original's perplexity here (0.5B: 14.34) differs from `consumer-model-depth.md` (13.57: older transformers,
fp32 student); compare within a table. Qwen3-1.7B's FineWeb perplexity is high for its size (a chat-tuned thinking
model) and drops slightly under int8; its chat agreement is the more meaningful metric. Chat agreement of the int8
original (0.97-0.98) is the floor any packed model sits at. The distillation KL was still falling at the end of
every heal (Qwen2.5-1.5B, 50 %: 0.59 -> 0.13 at half time -> 0.09 at the end; 100 %: 12.0 -> 0.73 -> 0.51), so none
of these points is converged.

**Quality vs trips (Qwen2.5-1.5B, chat top-1 agreement; healed ~1M tokens / untrained with the same map / the
sibling's best training-free map):** 57 trips 1.00; 50 trips 0.92 / 0.74 / 0.86; 43 trips 0.87 / 0.67 / 0.77; 36 trips
0.82 / 0.59 / 0.67; 29 trips 0.72 (2M tokens) / 0.02 / 0.02. Healing moves the knee from ~25 % to ~50-75 % of the
layers; MMLU stays within 0.06 up to 50 % and collapses only for the full conversion.

**Quality vs GPU time (full conversion, Qwen2.5-0.5B, perplexity / agreement):** 25 T4-minutes 26.4-27.2 / 0.68-0.70
(this section); 55 T4-minutes, 7M tokens, full weights 20.4 / 0.765 (`consumer-model-depth.md`; another transformers
version). Fitting KL ~ tokens^-a between those two points gives a ~ 0.4: reaching the 50 % map's KL (~0.1-0.15) would
take ~25-100x more tokens (50-200M at 0.5B), and whether MMLU returns at that KL with every layer converted is unknown.

### Extrapolation: healing Qwen3-4B and Qwen3-14B (estimate, not measured)

Throughput model: a LoRA heal costs ~8N FLOPs per token (teacher forward 2N, student forward 2N, recompute 2N,
activation gradients 2N; N counts the LM head). Measured on a T4: 0.5B 1,290 tokens/s (~5 TFLOP/s, 8 % of fp16 peak),
1.5B 700 tokens/s (8.6 TFLOP/s, 13 %), Qwen3-1.7B 513 tokens/s (~7 TFLOP/s). Assumed on an H100 with a QLoRA student
and a bf16 teacher on the same GPU (30 + ~9 GB + activations, fits 80 GB): 150-300 TFLOP/s effective (15-30 % of dense
bf16 peak; dequantization and the 152k-vocabulary KL keep it low).

Token need: at 0.5B-1.7B a 50 % map reaches KL 0.10-0.20, agreement 0.85-0.87 and MMLU within 0.02-0.06 after
0.6-0.8M tokens, still improving. Larger models tolerate conversion slightly better (the sibling's training-free
curves), so the same tokens should do at least as well; we budget 10-20M tokens (10-30x the measured point) to buy
convergence and a margin, plus teacher answers for ~5-10k prompts.

| model | trips at 50 % (from) | tokens | one-time GPU cost (estimate) |
|---|---|---|---|
| Qwen3-4B (36 layers) | 55 (73) | 5-20M | ~0.5-1 H100-hour; on free Kaggle: T4 x 2 (teacher on one T4, student on the other: a small change to the script), ~250 tokens/s, one 6-12 h session for 5-10M tokens |
| Qwen3-14B (40 layers) | 61 (81) | 10-20M | **~2-4 H100-hours** (QLoRA, one H100 80 GB; ~1.7k tokens/s at 200 TFLOP/s), plus ~0.5 h for teacher answers and evaluation; at 10 % effective it is ~3-7 h |
| Qwen3-14B, 100 % (41 trips) | 41 (81) | 100M-1B (from a ~ 0.4 above; may not suffice) | ~15-150 H100-hours, outcome on MMLU unknown |

So 50 % conversion of a 14B is cheap (a few H100-hours, one-time, about the price of a lunch at cloud rates); what is
expensive and uncertain is the full conversion. This agrees with the 250 H100-hours `consumer-model-depth.md`
estimated for 3B tokens of full distillation.

### Not done / caveats

* No 3B / 4B / 14B run (the work was deprioritised before the budget was spent); the 14B numbers are extrapolations.
* One seed; MC sets of 400; chat agreement on 150 prompts. Healing budgets differ between rows (10 / 15 / 20 / 45
  minutes); the variants inside one comparison (LoRA vs full, lr, QLoRA, hidden-state, progressive) share a budget.
* The map ranking is the weaker MLP-input proxy; healing the sibling's greedy map (or keeping only layer 0 sequential
  for a near-full conversion, `L + 2` trips) was planned and not run.
* Progressive conversion was tested in one form (equal stages, least sensitive first); a schedule that ends with a long
  phase after the last conversion might do better; there was no sign that it beats a one-step conversion.
* LoRA rank was not swept (64 only); rank matters more for full conversion, where full weights were slightly ahead.
<!-- angle 3 section ends -->
