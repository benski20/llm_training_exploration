# Partial parallel conversion: one round trip for the layers that tolerate it

Date: 2026-11-28. Angle 1 of the parallel-block study: get part of the parallel-block saving (1 fused round trip per
layer instead of 2) **without retraining**, by converting only the layers whose MLP barely notices the change.
Other angles (healing, surrogates) write their own sections or files; sections 0-5 of this file are this angle's; other
angles append their own sections below.

Tags: **measured** (Kaggle T4 or this box), **derived** (arithmetic), **estimate** (rests on an assumption).

## 0. Summary

1. **Training-free conversion buys little: about a quarter of the layers, ~12 % of the trips, at a visible quality
   cost.** Converting the best quarter of the layers (measured, held-out sets) costs **+3.6-8.4 % FineWeb-Edu perplexity
   and leaves chat top-1 agreement with the original at 0.86-0.92** on its own answers; MMLU is flat at 3B / 4B
   (-0.005) and Qwen3-1.7B (0.000) but drops 0.02-0.06 at 0.5B / 1.5B. Trips: 49 -> 43 (0.5B), 57 -> 50 (1.5B,
   Qwen3-1.7B), 73 -> 64 (3B, Qwen3-4B). Half the layers is already far off (chat agreement 0.74-0.81, MMLU -0.05 to
   -0.15) and converting every layer destroys every model (perplexity 10^3-10^6). For reference, the fused2 fixed-point
   reference itself agrees with the float model on 96-97 % of positions.
2. **The damage is nearly additive across layers**, so the map is cheap to choose: the sum of the single-layer KLs
   predicts the KL of the combined conversion within 10-20 % up to a third of the layers (e.g. Qwen3-4B, 12 layers:
   0.083 predicted, 0.092 measured), mildly super-additive beyond. The greedy search on the actual marginal KL is only
   0-3 % better than ranking by the single-layer KL (the area under the curve, section 3).
3. **A training-free, evaluation-free proxy works for the first layers**: the relative change of the MLP *output*
   (`||mlp(n2 h) - mlp(n2(h + a))|| / ||y||`, one forward pass on 16 calibration sequences) ranks layers with Spearman
   0.61-0.94 against the measured single-layer KL. On Qwen3 it gives the measured ranking's curve up to k ~ L/4
   (Qwen3-4B: identical to k = 9); on Qwen2.5 it diverges after the first 2-4 layers (Qwen2.5-3B, k = 3: KL 0.060 vs
   0.011), so the L single-layer evaluations are worth their cost there. The cosine of the MLP *input* alone is a
   weaker predictor (0.53-0.76). Position heuristics fail: "last layers first" is 1.1-1.3x
   worse than sensitivity order, and "first layers first" is catastrophic (layer 0 alone: KL 0.6-8.4).
4. **Where the tolerant layers are**: never layer 0 or 1 (or the last layer); in Qwen3 a contiguous late block
   (Qwen3-1.7B: 20-25; Qwen3-4B: 25-33) plus 2-4 in 4B; in Qwen2.5 scattered: late-middle at 0.5B / 1.5B (16-25), early
   (2-10) plus 25-30 at 3B. Qwen3 tolerates conversion slightly better than Qwen2.5 at equal size (1.7B vs 1.5B:
   perplexity +3.6 % vs +8.4 %, MMLU 0.000 vs -0.060 at 25 %).
5. **The tolerated share grows slowly with size** (KL <= 0.1 on the selection set: 25 % of layers at 0.5B-1.7B, 33-36 % at
   3B-4B; KL <= 0.05: 14-18 % at 0.5B-1.7B, 19-25 % at 3B-4B). **Estimate for Qwen3-14B (40 layers): 10-16 layers, 81 ->
   65-71 trips (12-20 % fewer), about 1.1-1.2x tok/s at consumer RTTs** (`round_trip_model.py --mixed`: 0.60 -> 0.68-0.74
   tok/s at RTT 20 ms, one stream), at chat agreement around 0.9 (extrapolated from five models of 0.5B-4B; not
   measured; the trend is weak and two-point at the large end).
6. **Engine and protocol are done and exact** (section 5): any per-layer map runs on the fused schedule with
   `1 + 2S + P` trips, pinned in the pack manifest, item table v4 on the lane, masked == plain bit for bit, every value
   Freivalds-checked. At Qwen2.5-0.5B the exact integer pipeline of a mixed map matches the float conversion within
   0.5 % perplexity (section 4), so the conversion, not the fixed point, sets the quality.

**Verdict.** Training-free partial conversion is a small, real lever (one in six to one in eight trips at ~5 % perplexity
and ~10 % chat-token divergence) and the right *starting point* for healing: the near-additive per-layer cost gives the
map, and healing (other angles) decides whether a larger share becomes usable. Shipping it without healing is not
recommended for chat: the agreement drop is larger than any other approximation in the stack.

## 1. The change and what it costs

A sequential pre-norm block is `h1 = h + attn(n1 h); y = h1 + mlp(n2 h1)`: two non-linear stops, two fused trips.
Its parallel form reads the MLP input from the layer input, `y = h + attn(n1 h) + mlp(n2 h)`: one stop, one trip,
the same weights. With a per-layer map (`s` sequential, `p` parallel) a pass costs **`1 + 2S + P` trips** with the head
folded into the last trip (`S + P = L`; the `1` is layer 0's input trip, 0 with `local_qkv0`). All sequential:
`2L + 1` (fused2); all parallel: `L + 1`.

The only thing that changes for a converted layer is the MLP's input: `n2(h)` instead of `n2(h + attn)`. So the
damage is bounded by how much attention moves the residual *in the directions the MLP reads*.

## 2. Method (measured: Kaggle T4, kernel `bensliv/pgw-parconv-r2`, `benchmarks/parallel_conversion.py`)

Models (float16 on one T4; revisions recorded in each result file): Qwen2.5-0.5B / 1.5B / 3B-Instruct, Qwen3-1.7B / 4B
(chat template with thinking off). Per model, with a switch per layer (`post_attention_layernorm` reads the stashed
layer input when on; verified identical to the harness's `make_parallel`):

* **Sensitivity** (no evaluation): on 8 FineWeb-Edu documents (512 tokens) and 8 UltraChat `train_sft` prompts with the
  model's own answers, per layer: cosine and relative norm of `n2(h)` vs `n2(h + attn)`, and the relative change of
  the MLP output (`rel_mlp`, and `rel_out` relative to the layer's output residual).
* **Selection set** (for choosing maps): 16 held-out FineWeb-Edu documents x 512 tokens and 40 UltraChat `test_sft`
  prompts (not the report prompts) with the original's greedy answers (160 tokens). KL to the original over the
  original's top-64 tokens plus one "rest" bucket (a lower bound of the full KL), top-1 agreement, perplexity.
* **Orderings**, k = 0..L: by `rel_out`, by single-layer KL, last-first, first-last, and greedy marginal KL (shortlist
  of 3 by single-layer KL, half the selection set; for Qwen3-4B the time budget stopped the greedy search at k = 4 and
  the rest follows the single-layer order).
* **Report points** (the harness's metrics, `benchmarks/depth_prune_heal.py`; disjoint from the selection set): FineWeb-
  Edu perplexity (50 documents x 1024 tokens), chat top-1 agreement and full KL on 150 UltraChat `test_sft` prompts
  answered by the original (256 tokens), MMLU / ARC-Easy / ARC-Challenge / HellaSwag (200 each), at 25 / 50 / 75 / 100 %
  of the layers in the best ordering. 3B and 4B stopped after the 50 % / 25 % points (time budget).
* Data: FineWeb-Edu (ODC-By 1.0), UltraChat 200k prompts (MIT; answers by the model itself), MMLU (MIT), ARC (CC BY-SA
  4.0), HellaSwag (MIT); evaluation only, nothing trained. Comparability: same harness functions and data sources as
  the depth / healing runs, but float16 weights and 50 perplexity documents (the 0.5B original reads 14.34 here vs
  13.57 in `kaggle_05b_r1`, float32 weights with autocast and 107 documents): compare deltas, not absolute values.

Results: `benchmarks/results/parallel_conversion/kaggle_t4_r2/` (one JSON per model with every curve, the sensitivity
and single-layer tables and the report points; `log.txt`). Tables below: `python
research/reviews/parallel_conversion_numbers.py`.

## 3. Results

### Sensitivity vs measured single-layer KL (Spearman over layers)

| model | L | rel_out | rel_mlp | rel_in | 1 - cos_in | most tolerant layers (single-layer KL) | least tolerant |
|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 24 | 0.77 | 0.89 | 0.76 | 0.68 | 22 (0.004), 16 (0.007), 18 (0.007), 19 (0.011), 7 (0.020), 6 (0.020) | 0 (3.27), 1 (1.28), 23 (0.62) |
| qwen2.5-1.5b | 28 | 0.67 | 0.70 | 0.59 | 0.54 | 22 (0.008), 24 (0.009), 25 (0.011), 14 (0.013), 6 (0.014), 23 (0.015) | 0 (8.39), 1 (0.93), 27 (0.36) |
| qwen3-1.7b | 28 | 0.94 | 0.81 | 0.53 | 0.54 | 24 (0.004), 23 (0.005), 25 (0.007), 22 (0.008), 21 (0.010), 20 (0.026) | 0 (3.07), 2 (0.11), 6 (0.10) |
| qwen2.5-3b | 36 | 0.61 | 0.52 | 0.63 | 0.53 | 5 (0.002), 3 (0.003), 30 (0.005), 29 (0.005), 2 (0.005), 7 (0.006) | 1 (7.04), 0 (1.09), 35 (0.20) |
| qwen3-4b | 36 | 0.78 | 0.74 | 0.76 | 0.76 | 32 (0.004), 27 (0.004), 31 (0.004), 29 (0.005), 26 (0.005), 28 (0.005) | 0 (0.62), 35 (0.07), 12 (0.05) |

### Orderings: mean selection KL over k = 0, 2, 4, ..., L (lower is better)

| model | sensitivity | single_kl | greedy | late_first | early_first |
|---|---|---|---|---|---|
| qwen2.5-0.5b | 1.868 | 1.517 | 1.505 | 2.372 | 8.550 |
| qwen2.5-1.5b | 1.090 | 1.040 | 1.033 | 1.274 | 8.369 |
| qwen3-1.7b | 0.743 | 0.735 | 0.724 | 0.806 | 5.040 |
| qwen2.5-3b | 0.868 | 0.709 | 0.688 | 1.098 | 7.339 |
| qwen3-4b | 0.788 | 0.751 | 0.751 | 0.994 | 5.016 |

### Training-free budget: most layers converted (greedy order) within a selection-KL budget

| model | L | trips 2L+1 | KL <= 0.02: k / trips / chat top-1 / ppl x | KL <= 0.05: k / trips / chat top-1 / ppl x | KL <= 0.1: k / trips / chat top-1 / ppl x | KL <= 0.2: k / trips / chat top-1 / ppl x |
|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 24 | 49 | 3 / 46 / 0.936 / 1.022 | 4 / 45 / 0.914 / 1.033 | 6 / 43 / 0.854 / 1.071 | 9 / 40 / 0.803 / 1.195 |
| qwen2.5-1.5b | 28 | 57 | 2 / 55 / 0.947 / 1.016 | 4 / 53 / 0.909 / 1.043 | 7 / 50 / 0.859 / 1.083 | 11 / 46 / 0.805 / 1.173 |
| qwen3-1.7b | 28 | 57 | 3 / 54 / 0.948 / 1.030 | 5 / 52 / 0.928 / 1.047 | 7 / 50 / 0.880 / 1.043 | 10 / 47 / 0.834 / 1.048 |
| qwen2.5-3b | 36 | 73 | 4 / 69 / 0.941 / 1.013 | 7 / 66 / 0.905 / 1.025 | 13 / 60 / 0.859 / 1.062 | 20 / 53 / 0.790 / 1.155 |
| qwen3-4b | 36 | 73 | 4 / 69 / 0.955 / 1.010 | 9 / 64 / 0.918 / 1.050 | 12 / 61 / 0.899 / 1.081 | 17 / 56 / 0.859 / 1.098 |

### Quality vs trips (greedy order, selection set): k / trips / KL / chat top-1 / web ppl

* **qwen2.5-0.5b** (L = 24): 0 / 49 / 0.000 / 1.00 / 15.9; 2 / 47 / 0.011 / 0.95 / 16.1; 4 / 45 / 0.030 / 0.91 / 16.4; 6 / 43 / 0.076 / 0.85 / 17.0; 8 / 41 / 0.135 / 0.81 / 18.2; 10 / 39 / 0.231 / 0.78 / 20.0; 12 / 37 / 0.329 / 0.73 / 22.1; 14 / 35 / 0.455 / 0.68 / 25.1; 16 / 33 / 0.604 / 0.63 / 29.1; 18 / 31 / 0.845 / 0.58 / 36.0; 20 / 29 / 1.418 / 0.46 / 62.9; 22 / 27 / 3.176 / 0.17 / 314.6; 24 / 25 / 12.247 / 0.01 / 2556916.9
* **qwen2.5-1.5b** (L = 28): 0 / 57 / 0.000 / 1.00 / 11.5; 2 / 55 / 0.017 / 0.95 / 11.7; 4 / 53 / 0.043 / 0.91 / 12.0; 6 / 51 / 0.073 / 0.87 / 12.2; 8 / 49 / 0.108 / 0.85 / 12.6; 10 / 47 / 0.155 / 0.82 / 13.2; 12 / 45 / 0.209 / 0.79 / 13.8; 14 / 43 / 0.264 / 0.76 / 14.5; 16 / 41 / 0.345 / 0.74 / 15.7; 18 / 39 / 0.418 / 0.72 / 17.0; 20 / 37 / 0.524 / 0.68 / 18.6; 22 / 35 / 0.654 / 0.64 / 20.9; 24 / 33 / 0.920 / 0.59 / 28.0; 26 / 31 / 1.461 / 0.46 / 47.1; 28 / 29 / 10.302 / 0.03 / 1060550.1
* **qwen3-1.7b** (L = 28): 0 / 57 / 0.000 / 1.00 / 18.2; 2 / 55 / 0.009 / 0.96 / 18.4; 4 / 53 / 0.026 / 0.94 / 18.9; 6 / 51 / 0.064 / 0.90 / 18.7; 8 / 49 / 0.119 / 0.86 / 19.3; 10 / 47 / 0.174 / 0.83 / 19.0; 12 / 45 / 0.235 / 0.81 / 19.4; 14 / 43 / 0.305 / 0.78 / 19.8; 16 / 41 / 0.386 / 0.76 / 20.1; 18 / 39 / 0.489 / 0.74 / 21.5; 20 / 37 / 0.620 / 0.70 / 23.6; 22 / 35 / 0.770 / 0.66 / 29.0; 24 / 33 / 0.981 / 0.64 / 35.8; 26 / 31 / 1.364 / 0.57 / 49.5; 28 / 29 / 5.311 / 0.18 / 2078.8
* **qwen2.5-3b** (L = 36): 0 / 73 / 0.000 / 1.00 / 10.3; 3 / 70 / 0.011 / 0.95 / 10.4; 6 / 67 / 0.033 / 0.92 / 10.5; 9 / 64 / 0.061 / 0.88 / 10.7; 12 / 61 / 0.089 / 0.87 / 10.9; 15 / 58 / 0.113 / 0.85 / 11.2; 18 / 55 / 0.163 / 0.82 / 11.5; 21 / 52 / 0.221 / 0.78 / 12.1; 24 / 49 / 0.308 / 0.75 / 13.1; 27 / 46 / 0.415 / 0.71 / 14.3; 30 / 43 / 0.570 / 0.66 / 16.3; 33 / 40 / 0.925 / 0.59 / 22.7; 36 / 37 / 8.331 / 0.00 / 26515.2
* **qwen3-4b** (L = 36): 0 / 73 / 0.000 / 1.00 / 15.2; 3 / 70 / 0.012 / 0.96 / 15.4; 6 / 67 / 0.027 / 0.94 / 15.6; 9 / 64 / 0.050 / 0.92 / 16.0; 12 / 61 / 0.092 / 0.90 / 16.5; 15 / 58 / 0.146 / 0.87 / 16.5; 18 / 55 / 0.215 / 0.85 / 16.2; 21 / 52 / 0.294 / 0.82 / 16.8; 24 / 49 / 0.431 / 0.78 / 17.9; 27 / 46 / 0.571 / 0.74 / 19.9; 30 / 43 / 0.847 / 0.69 / 25.2; 33 / 40 / 1.387 / 0.62 / 47.0; 36 / 37 / 7.503 / 0.12 / 8375.1

### Report points (held-out harness sets, full KL; best ordering)

| model | k (share) | trips | FineWeb ppl | chat top-1 | chat KL | MMLU | ARC-E | ARC-C | HellaSwag |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | 0 (0 %) | 49 | 14.34 | 1.000 | -0.000 | 0.475 | 0.630 | 0.345 | 0.585 |
| qwen2.5-0.5b | 6 (25 %) | 43 | 15.34 | 0.866 | 0.089 | 0.455 | 0.600 | 0.310 | 0.565 |
| qwen2.5-0.5b | 12 (50 %) | 37 | 20.03 | 0.738 | 0.358 | 0.325 | 0.555 | 0.270 | 0.510 |
| qwen2.5-0.5b | 18 (75 %) | 31 | 32.57 | 0.591 | 0.946 | 0.260 | 0.455 | 0.280 | 0.425 |
| qwen2.5-0.5b | 24 (100 %) | 25 | 1730317.98 | 0.008 | 13.637 | 0.215 | 0.285 | 0.290 | 0.215 |
| qwen2.5-1.5b | 0 (0 %) | 57 | 10.41 | 1.000 | -0.000 | 0.575 | 0.750 | 0.455 | 0.735 |
| qwen2.5-1.5b | 7 (25 %) | 50 | 11.29 | 0.864 | 0.099 | 0.515 | 0.760 | 0.480 | 0.730 |
| qwen2.5-1.5b | 14 (50 %) | 43 | 13.31 | 0.774 | 0.301 | 0.460 | 0.680 | 0.420 | 0.690 |
| qwen2.5-1.5b | 21 (75 %) | 36 | 18.19 | 0.666 | 0.662 | 0.360 | 0.545 | 0.390 | 0.600 |
| qwen2.5-1.5b | 28 (100 %) | 29 | 404073.12 | 0.021 | 10.085 | 0.220 | 0.295 | 0.280 | 0.255 |
| qwen3-1.7b | 0 (0 %) | 57 | 15.68 | 1.000 | -0.000 | 0.535 | 0.695 | 0.425 | 0.635 |
| qwen3-1.7b | 7 (25 %) | 50 | 16.24 | 0.885 | 0.127 | 0.535 | 0.665 | 0.420 | 0.655 |
| qwen3-1.7b | 14 (50 %) | 43 | 17.24 | 0.783 | 0.395 | 0.485 | 0.530 | 0.345 | 0.595 |
| qwen3-1.7b | 21 (75 %) | 36 | 22.50 | 0.697 | 0.774 | 0.350 | 0.460 | 0.315 | 0.485 |
| qwen3-1.7b | 28 (100 %) | 29 | 1738.72 | 0.217 | 5.276 | 0.225 | 0.315 | 0.180 | 0.330 |
| qwen2.5-3b | 0 (0 %) | 73 | 9.26 | 1.000 | 0.000 | 0.625 | 0.745 | 0.465 | 0.810 |
| qwen2.5-3b | 9 (25 %) | 64 | 9.69 | 0.884 | 0.075 | 0.620 | 0.775 | 0.500 | 0.785 |
| qwen2.5-3b | 18 (50 %) | 55 | 10.53 | 0.814 | 0.197 | 0.565 | 0.665 | 0.365 | 0.755 |
| qwen3-4b | 0 (0 %) | 73 | 13.27 | 1.000 | -0.000 | 0.660 | 0.805 | 0.555 | 0.685 |
| qwen3-4b | 9 (25 %) | 64 | 13.89 | 0.922 | 0.069 | 0.655 | 0.780 | 0.505 | 0.690 |

### Best training-free map per model (greedy order, selection KL <= 0.1)

* qwen2.5-0.5b: k = 6, 43 trips (from 49), parallel layers [7, 13, 16, 18, 19, 22], map `ssssssspssssspsspsppssps`
* qwen2.5-1.5b: k = 7, 50 trips (from 57), parallel layers [5, 6, 14, 19, 22, 24, 25], map `sssssppssssssspsssspsspsppss`
* qwen3-1.7b: k = 7, 50 trips (from 57), parallel layers [16, 20, 21, 22, 23, 24, 25], map `sssssssssssssssspsssppppppss`
* qwen2.5-3b: k = 13, 60 trips (from 73), parallel layers [2, 3, 5, 7, 8, 9, 10, 13, 25, 26, 28, 29, 30], map `ssppspsppppsspsssssssssssppspppsssss`
* qwen3-4b: k = 12, 61 trips (from 73), parallel layers [2, 3, 4, 25, 26, 27, 28, 29, 30, 31, 32, 33], map `sspppsssssssssssssssssssspppppppppss`

## 4. The exact integer pipeline on a mixed map (measured, this box, Qwen2.5-0.5B-Instruct)

`benchmarks/fused2_quality.py --configs f2i8mighead8:K56A12C53 mix8=<map>:K56A12C53` (the production derivation: int8 fold
from the pack, 8-bit migration, folded head, local qkv0), 2044 wikitext-2 test tokens, maps = the 4 / 8 / 12 lowest
single-layer-KL layers of a local CPU sweep (wikitext; `benchmarks/results/parallel_conversion/local_cpu/`):

| map (parallel layers) | trips | float32 HF conversion ppl | exact mixed pipeline ppl | top-1 vs float original | max \|H\| / \|Z\| bits |
|---|---|---|---|---|---|
| none (fused2) | 49 | 19.22 | 19.19 | 0.960 | 41.3 / 48.4 |
| 16, 18, 19, 22 | 45 | 20.06 | 20.00 | 0.890 | 40.2 / 47.3 |
| + 3, 6, 7, 13 | 41 | 22.27 | 22.29 | 0.785 | 39.3 / 46.6 |
| + 9, 14, 15, 17 | 37 | 27.88 | 27.77 | 0.666 | 39.3 / 46.6 |

Every trip row kept 12 activation bits on ring K56A12C53. The fixed point adds nothing measurable on top of the
conversion. (The local CPU sweep was cut short by a container restart after its single-layer pass; its sensitivity and
single-layer numbers agree with the Kaggle run on the most tolerant layers: 22, 18, 16, 19.)


## 5. Engine and protocol (implemented, opt-in, default off)

* **`pgw.engine.fused_mixed`**: `MixedWeights(pack, layer_map, bits=8, head=True)` and `MixedFusedSchedule`
  (`enable_fused_mixed(model, weights, ring, head_fold=True, local_qkv0=...)`). Per layer: sequential = fused2's two
  pair trips (`o` + residual -> `gate_up`; `down` + residual -> next input stage); parallel = one pair trip
  (`[o | down]` + residual -> next input stage). The next input stage is `qkv` (norm gain folded) before a sequential
  layer and the stacked `[qkv ; gate_up]` (both gains folded) before a parallel one; the residual-grid migration of
  each trip's first linear is taken over the gains of the stage that follows it. An all-`s` map gives fused2's tables
  and outputs bit for bit, an all-`p` map the parallel prototype's (tested), so nothing existing changes.
* **Pinned map**: `ArchConfig.parallel_layers` (sorted layer indices) in the pack manifest, covered by the pack
  fingerprint; absent and fingerprint-neutral when unset (every existing pack keeps its fingerprint; tested on
  in-memory and on-disk packs). `pack_checkpoint(..., parallel_layers=[...])` writes it. A pack that declares a map is
  refused by every schedule that does not compute exactly that map (standard, fused2, parallel prototype, a mixed
  schedule with another map): it can never run silently as sequential blocks. `MixedWeights(pack)` takes the
  declared map; an explicit map must equal it.
* **Lane**: item table **v4** (`pgw.service.fused2_lane.mixed_items`): layer 0's input single, per sequential layer the
  pairs `(o, gate_up)` and `(down, next input)`, per parallel layer `([o | down], next input)`, the last trip and the
  folded head's pair. The ticket offers `fused2_items = 4`; the gateway checks the version and every item name (so
  the map) and the lane fingerprint binds the item table and every item's public weights; v1-v3 peers are refused
  (fail closed).
* **Privacy / integrity**: unchanged from fused2. The provider gets `(R + v - hmul W1 r_x, x + r_x)` per trip, uniform
  for any data; each mask row is used once; every returned `H`, `Z` and logit row passes the range check and the
  Freivalds check over `F_(2^61-1)` before use. The map is public: the provider already sees the trip count and item
  shapes.
* **Round-trip model**: `benchmarks/round_trip_model.py --consumer --layer-map 40%,sspp...` adds mixed schedules
  (a share of parallel layers or an explicit map); `--mixed` prints trips and tok/s vs the share for 0.5B-72B and
  Qwen3-14B.
* **Not done**: the native fused2 decode driver does not run mixed maps (the Python fused path does; the driver is
  not engaged for this schedule), the client library does not expose the schedule (no pinned mixed pack yet), the
  shard-wise packer does not take `parallel_layers`, and the K56 mask factory's encrypted path was not exercised for
  mixed keys (the in-process factory and the lane were).

**Tests** (this box, one directory at a time, absolute `PYTHONPATH`): `tests/engine/test_fused_mixed.py` (95: on 4-layer
Qwen2 / Llama / Qwen3 packs, all-`s` == fused2 and all-`p` == parallel prototype bit for bit; masked == plain bit for
bit for five mixed maps with and without the folded head; `1 + 2S + P` trips per decode pass; 2 checks per pair trip;
no masked payload row ever repeats; every provider value a uniform ring element; prefilled mask stock and local
qkv0; tamper of `H`, `Z`, consistent `H`, dropped residual delta on a parallel trip, a sequential `down` trip and a
sequential `o` trip all raise `IntegrityError`; close to the float64 reference of the same map; the declared map is
pinned and enforced), `tests/engine/test_fused_mixed_lane.py` (4: item table v4 over a real `LaneManager`, masked ==
plain, exactly `4 x (1 + 2S + P)` lane calls for 4 passes, no row sent twice, tamper caught, another map has another
lane fingerprint), `tests/modelpack/test_parallel_layers.py` (2), `tests/benchmarks/test_round_trip_model.py` (+2).
Suites: `tests/engine` 1389 passed, 15 skipped (CUDA); `tests/modelpack` 131 passed, 1 skipped;
`tests/service -k "lane or multi or fused"` 121 passed.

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

<!-- angle 2 section begins -->
## Angle 2: closed-form surrogates (no training): the stale-attention hybrid

Date: 2026-11-28. Make a sequential layer a one-trip layer by giving its MLP, instead of the attention output `a`
(which needs the client's softmax, hence the second trip), a **surrogate the provider computes linearly inside the
same trip** from values it already holds masked or that the client uploads masked, fitted **in closed form** (ridge
regressions on calibration activations, minutes, no backprop). Everything the provider evaluates stays linear in
masked inputs: the converted model is a new pinned model computed exactly (masked == plain bit for bit, every returned
value range- and Freivalds-checked); only its quality differs from the checkpoint. Tags: **measured** (Kaggle T4 or this
box), **derived**.

Code: `benchmarks/parallel_surrogate.py` (fits + evaluation with `depth_prune_heal.py`'s data selection, seeds and
metric functions), `benchmarks/kaggle/build_surrogate.py`, `benchmarks/hybrid_quality.py` (engine vs float),
`research/reviews/parallel_surrogate_numbers.py` (wire and provider costs). Engine: `pgw.engine.fused_parallel`
(`HybridWeights`, `HybridFusedSchedule`, `hybrid_float_reference`), tables `pgw.modelpack.parallel_surrogate`.
Results: `benchmarks/results/parallel_surrogate/` (Kaggle kernels `bensliv/pgw-surrogate-r1`, `-r2`, `-r3a`, `-r3b`).

### Summary

1. **The stale-attention surrogate with a refit down beats training-free plain conversion at every share, and holds
   up where plain conversion collapses.** The converted layer's MLP reads `n2(h_l + W_o Attn_l(n1(h_(l-1))))`: the
   layer's *own* attention evaluated on the previous layer's input (which the client has before the trip), and its
   `down` is refit by ridge regression to the teacher's next residual (absorbing the layer's error and the drift of the
   converted layers before it). Measured, harness evaluation (relative to each run's own original, since angle 1's
   runs used another perplexity document count):

   | model | share converted | trips | angle 1 plain (ppl, chat top-1, KL) | **SD** stale attention + refit down | GD (linear G + refit down, zero extra cost) |
   |---|---|---|---|---|---|
   | Qwen2.5-0.5B | 25 % | 43 / 49 | +7.0 %, 0.866, 0.089 | **+0.8 %, 0.959, 0.008** | +4.5 %, 0.918, 0.041 |
   | Qwen2.5-0.5B | 50 % | 37 | +39.7 %, 0.738, 0.358 | **+7.4 %, 0.882, 0.065** | +12.4 %, 0.851, 0.118 |
   | Qwen2.5-0.5B | 75 % | 31 | +127 %, 0.591, 0.946 | **+11.9 %, 0.843, 0.120** | +24.1 %, 0.786, 0.243 |
   | Qwen2.5-0.5B | 100 % | 25 | 1.7e6 ppl | **+22.8 %, 0.811, 0.186** | (r1: ppl 58.4, 0.502) |
   | Qwen3-1.7B | 25 % | 50 / 57 | +3.6 %, 0.885, 0.127 | **+2.5 %, 0.971, 0.009** | |
   | Qwen3-1.7B | 50 % | 43 | +10.0 %, 0.783, 0.395 | **+3.8 %, 0.925, 0.056** | +6.6 %, 0.877, 0.154 |
   | Qwen3-1.7B | 100 % | 29 | ppl 1739 | **+25.1 %, 0.800, 0.470** | |
   | Qwen2.5-1.5B | 100 % | 29 / 57 | ppl 4e5 | **+33.1 %, 0.819, 0.215** | |
   | Qwen3-4B | 25 % | 64 / 73 | +4.7 %, 0.922, 0.069 | (TD, pass-independent) **+1.1 %, 0.972, 0.010** | |

   MMLU (600 items) follows: 0.5B at 25 % 0.490 vs 0.492 original (angle 1: -0.020), at 50 % 0.448 (-0.044; angle 1
   -0.150); Qwen3-1.7B at 50 % 0.545 vs 0.550 (angle 1 -0.050), at 25 % 0.552. **For comparison, healing by
   distillation** (`consumer-model-depth.md`, 0.5B, all 24 layers, 7M tokens of training): ppl 20.4 / chat 0.765;
   closed-form SD at 100 % (no training, 4 GPU-minutes of fitting): 16.7 / 0.811.
2. **The form that wins (S) must fix the pass split; its pass-independent twin (T) costs some quality.** `S` takes
   the current token's q, k, v from `h_(l-1)` and *earlier tokens'* k, v exact from the KV cache. A one-row decode
   pass computes it exactly, but rows of the same pass cannot see each other's exact layer-`l` k, v before the trip.
   The engine implements it as `stale_past="exact"`: earlier *passes* exact, earlier rows of the same pass stale; the
   logits then depend on the pass split, so the client fixes it (prompt in one pass, one generated token per pass: the
   chat-decode tokens, which the chat agreement column measures, are then exactly `S`; strict speculation's multi-row
   verify passes would see the stale variant for in-pass rows). `T` (`stale_past="stale"`: a second, stale KV cache for
   all positions) is pass-independent. Measured TD (T + refit down) vs angle 1's plain conversion at
   the same share: **Qwen3-4B, 25 % (64 of 73 trips): ppl +1.1 %, chat top-1 0.972, KL 0.010, MMLU 0.675 vs 0.678**
   (angle 1: +4.7 %, 0.922, 0.069, -0.005); Qwen3-1.7B 25 / 37 / 50 % (50 / 47 / 43 trips): +3.3 % / +4.1 % / +6.3 %,
   chat 0.961 / 0.939 / 0.896, KL 0.018 / 0.037 / 0.115, MMLU 0.553 / 0.552 / 0.527 (angle 1 at 25 / 50 %: +3.6 % /
   +10.0 %, 0.885 / 0.783, 0.127 / 0.395); Qwen2.5-0.5B 25 / 50 %: +2.7 % / +11.1 %, 0.934 / 0.853. So TD keeps most
   of SD's chat advantage (KL 3-12x below plain conversion at equal trips) at a somewhat higher perplexity cost; at
   37 % of the layers Qwen3-1.7B TD (47 trips) is better on every metric than plain conversion at 25 % (50 trips).
3. **Linear-in-h surrogates are weak, the down refit is strong.** Fitting the MLP input linearly from the layer input
   (mean, ridge `P h + c`, or the gate_up matrix itself, `G`) only reduces the full-conversion collapse (0.5B at 100 %:
   plain 1.7e6, mean 926, ridge 672, G 584); the drift-correcting down refit takes G to 58.4 (GD), and is what makes the
   stale forms work (S alone 37.7, SD 16.7). The attention output is not linearly predictable from the residual
   (held-out pre-activation error 5-15 % per layer after the fit), but its *staleness* error is small.
4. **Costs.** GD: none (the refit matrices have the shapes they replace). Stale attention (S or T), per converted layer
   and row: up `nq + d` elements, down `nq + 2nk + d`, provider `d x nq + d x (nq + 2nk)` MACs: +12-22 % wire and
   +12-26 % provider work *per converted layer* relative to that layer staying sequential, for one round trip less
   (table below); the client runs a second attention per converted layer (T also keeps a second KV cache). Calibration:
   1-12 GPU-minutes per configuration on a T4 (0.5B-1.7B).
5. **Not deployable:** `Gprev` (the previous token's attention output of the layer as a feature) is token-serial for
   every pass and dominated by SD (0.5B 50 %: +7.8 % vs SD +7.4 %).

### Forms (per converted layer `l`; `h` its input, `a` its exact attention output)

| form | MLP pre-activations | fit | pass split |
|---|---|---|---|
| `zero` | `W_gu n2(h)` (plain parallel, angle 1) | none | free |
| `mean` / `ridge` | `W_gu n2(h + c)` / `W_gu n2(h + P h + c)` | `a ~ c` / `a ~ P h + c` | free |
| `G` | `G [h / rms(h); 1]` | `W_gu n2(h + a) ~ G [h / rms(h); 1]` | free |
| `Gprev` | `G [h; a_(t-1)] / rms(h)` | as G | token-serial |
| `S` | `W_gu n2(h + W_o Attn(q, k, v of row t from h_(l-1); k, v of rows < t exact))` | none | fixed split (`stale_past="exact"`) |
| `T` | `W_gu n2(h + W_o Attn_l(n1(h_(l-1))))` (all positions stale) | none | free (`stale_past="stale"`) |
| suffix `D` | then `W_down'` | `h_teacher(l+1) - h(l) - a(l) ~ W_down' m` | |

Fit details: lockstep teacher / student over the calibration tokens (a layer is fit on the student's own drifted
inputs), 96 sequences x 1024 tokens (48 FineWeb-Edu, ODC-By 1.0; 48 packed UltraChat prompts, MIT, answered greedily by
the model itself), 90 / 10 fit / held-out split; ridge with the unconverted matrix as prior (`lam -> inf` keeps it),
strength chosen per layer on the held-out rows from one eigendecomposition. Layer selection: the layers with the
smallest held-out local error of the `G` fit on teacher states (training-free; it never picks layers 0-2 early).
Layer 0 of an `S` / `T` fit is the exact layer (no earlier input), i.e. a sequential layer with a refit down (or one
trip with angle 1's `local_qkv0`).

### Results (measured, Kaggle T4, one seed)

Harness evaluation: FineWeb-Edu perplexity on 107 held-out docs, 150 UltraChat test prompts answered by the teacher
(teacher-forced top-1 agreement and KL), MMLU / HellaSwag 600 items, 0-shot.

Qwen2.5-0.5B-Instruct (24 layers):

| config | converted | trips | ppl | chat top-1 | chat KL | MMLU | HellaSwag |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 49 | 13.57 | 1.000 | 0.000 | 0.492 | 0.522 |
| zero (this selection) | 6 | 43 | 15.09 | 0.838 | 0.127 | 0.455 | 0.515 |
| GD | 6 | 43 | 14.18 | 0.918 | 0.041 | 0.488 | 0.517 |
| **SD** | 6 | 43 | **13.68** | **0.959** | **0.008** | 0.490 | 0.513 |
| GD | 12 | 37 | 15.26 | 0.851 | 0.118 | 0.418 | 0.477 |
| GprevD | 12 | 37 | 14.63 | 0.883 | 0.071 | 0.458 | 0.498 |
| **SD** | 12 | 37 | **14.58** | 0.882 | **0.065** | 0.448 | 0.502 |
| GD | 18 | 31 | 16.84 | 0.786 | 0.243 | 0.320 | 0.413 |
| **SD** | 18 | 31 | **15.19** | **0.843** | **0.120** | 0.377 | 0.463 |
| S (no refit) | 24 | 25 | 37.68 | 0.596 | 0.938 | 0.215 | 0.383 |
| GprevD | 24 | 25 | 35.39 | 0.606 | 0.941 | 0.240 | 0.343 |
| **SD** | 24 | 25 | **16.67** | **0.811** | **0.186** | 0.328 | 0.447 |

Run 1 (same model; 50 perplexity docs, original 14.34) at 100 %: zero 1.7e6, mean 926, ridge 672, G 584, GDl (local
down target) 153, GD 58.4 (chat 0.502), Gprev 255 (chat 0.628).

Qwen3-1.7B (28 layers, revision `70d244cc`):

| config | converted | trips | ppl | chat top-1 | chat KL | MMLU | HellaSwag |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 0 | 57 | 14.79 | 1.000 | 0.000 | 0.550 | 0.585 |
| **SD** | 7 | 50 | **15.16** | **0.971** | **0.009** | 0.552 | 0.583 |
| GD | 14 | 43 | 15.77 | 0.877 | 0.154 | 0.525 | 0.577 |
| **SD** | 14 | 43 | **15.36** | **0.925** | **0.056** | 0.545 | 0.575 |
| zero | 28 | 29 | 1508.5 | 0.224 | 4.924 | 0.227 | 0.287 |
| **SD** | 28 | 29 | **18.50** | **0.800** | 0.470 | 0.327 | 0.485 |

Qwen2.5-1.5B-Instruct (28 layers): original 9.79; SD at 100 % (29 trips instead of 57): 13.03, chat 0.819, KL 0.215,
MMLU 0.385, HellaSwag 0.585 (the GD runs of this lane ran out of T4 memory in the 8960-wide down refit).

TD (pass-independent stale attention + refit down; runs 3b / 3c, single T4 with the teacher's chat logits cached;
same evaluation):

| model | config | converted | trips | ppl (vs original) | chat top-1 | chat KL | MMLU | HellaSwag |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | TD | 6 | 43 / 49 | 13.93 (+2.7 %) | 0.934 | 0.025 | 0.502 | 0.510 |
| Qwen2.5-0.5B | TD | 12 | 37 | 15.08 (+11.1 %) | 0.853 | 0.109 | 0.390 | 0.487 |
| Qwen3-1.7B | TD | 7 | 50 / 57 | 15.27 (+3.3 %) | 0.961 | 0.018 | 0.553 | 0.582 |
| Qwen3-1.7B | TD | 10 | 47 | 15.39 (+4.1 %) | 0.939 | 0.037 | 0.552 | 0.578 |
| Qwen3-1.7B | TD | 14 | 43 | 15.72 (+6.3 %) | 0.896 | 0.115 | 0.527 | 0.575 |
| Qwen3-4B (rev `1cfa9a72`) | original | 0 | 73 | 12.45 | 1.000 | 0.000 | 0.678 | 0.688 |
| Qwen3-4B | TD | 9 | 64 | 12.59 (+1.1 %) | 0.972 | 0.010 | 0.675 | 0.680 |
| Qwen2.5-7B-Instruct (rev `a09a3545`) | original | 0 | 57 | 7.740 | 1.000 | 0.000 | 0.723 | - |
| Qwen2.5-7B-Instruct | TD (layers 17, 20, 22-26) | 7 | 50 / 57 | 7.995 (+3.3 %) | **0.931** | 0.048 | 0.702 (-2.2) | - |

Qwen2.5-7B (2026-11-29, Kaggle T4 x 2, kernel `bensliv/pgw-surrogate-7b` v3 + v4, model dispatched over both GPUs,
64 calibration sequences instead of 96, the 18944-wide down refits solved on the host with alphas up to 1 only;
`benchmarks/results/parallel_surrogate/kaggle_7b/`): **TD at 25 % misses the release bar** (chat top-1 >= 0.95,
MMLU within ~1 point, perplexity within ~+3 %) on every metric, unlike Qwen3-4B at 25 % (0.972, -0.3 points). The
7B variant is therefore wired but not pinned and not the default. Untried, in order of expected value: SD
(``stale_past="exact"``, the stronger form, needs the fixed pass split), a smaller share (TD at 18 %), the full 96
calibration sequences, and the host refit's alpha grid extended to 10 (every 7B layer chose the largest alpha
tried, 1.0, so the optimum was likely cut off).

Not measured (GPU budget, out-of-memory): Qwen3-4B at 37 / 50 % (the 9728-wide down refit's eigendecomposition ran out
of T4 memory after the first configuration; a CPU or fp64-blocked solve fixes it), Qwen2.5-3B, SD on Qwen3-4B. Local CPU
runs (`local_cpu_05b/`, 8K calibration tokens, wikitext perplexity) agree in direction: at 100 % TD 44.7 vs GD 293 vs
plain 2.7e6 (original 24.3).

Engine check (this box, CPU, Qwen2.5-0.5B, the engine's exact fixed-point hybrid schedule with the fitted tables, int8
folds, K56A12C53, folded head; local fits on 8K calibration tokens; 1020 wikitext-2 test tokens;
`benchmarks/hybrid_quality.py`, `results/parallel_surrogate/local_cpu_05b/hq_*.json`): TD at 50 %: float 27.68, engine
**27.97**; GD at 50 %: float 26.44, engine **26.85**; unconverted engine reference 23.64 vs float 23.67; top-1 of the
engine = float-converted model at 93-94 % of positions. The fixed point adds the usual ~1 %.

### Engine (implemented, exact, default off)

* `HybridWeights(pack, surrogate=ParallelSurrogate)` + `enable_fused_hybrid(model, w, ring, head_fold=True)`: per layer
  sequential (fused2's two trips) or converted (one trip); `1 + L + sequential layers` trips per pass. **Without a
  surrogate it computes angle 1's `fused_mixed` map bit for bit** (tested), and all-parallel equals `ParallelWeights`.
* `G` / refit-down tables replace the folded gate_up rows and the down part of the trip's first linear: no new
  elements anywhere. A sequential layer may carry a refit down.
* **Stale attention as extra masked inputs in the same trip, no new trip kind:** the trip that starts layer `l - 1`
  also returns `W_qkv^l n1_l(h_(l-1))` (extra stage-2 rows on the verified residual); the client runs layer `l`'s
  attention on it (against the real KV cache for earlier passes with `stale_past="exact"`, or a second stale cache with
  `"stale"`) and uploads `a~_l` masked in the trip that closes layer `l - 1`, whose first linear is extended
  block-diagonally by `W_o^l`: `H = [h_l ; W_o^l a~_l]`, both halves verified; layer `l`'s gate_up rows read both halves
  and the client normalizes them by `rms(h_l + W_o a~_l)`. The extra residual half is zero but uploaded masked: the
  fused2 reparametrization `r_R = v - W1 r_x` needs it to keep the mask corrections single-stage (no product chain).
* Tables: `surrogate.json` (format, base pack fingerprint, converted and stale layers, `stale_past`, per-tensor SHA-256,
  manifest fingerprint) + `surrogate.safetensors`, verified at load, fail closed; the weight set's fingerprint includes
  it; lane item table **v5** (`plan_items`, from `trip_plan()`; v4 stays angle 1's mixed map).
* Privacy: per trip the provider sees fused2's view with wider rows, `(R + v - hmul W1 r_x, x + r_x)` with
  `x = [a | m | a~]`: uniform for any data, each mask row once (tested: no payload row repeats, in-process and over a real
  `LaneManager`). Integrity: every returned value (`H` with its `W_o a~` half, every `Z` row block incl. the stale
  q/k/v rows, the head) passes range + Freivalds over `F_(2^61-1)` before use (tested: 2 checks per pair trip, 1 per
  single; tampering `H`, `Z` or a consistent `H`/`Z` on sequential, parallel and stale-extended trips raises).
* Tests: `tests/engine/test_fused_hybrid.py` (104) and `test_fused_hybrid_lane.py` (8). `T` pass independence and `S`'s
  pass-split dependence are tested; bytes up / down per pass match `extra_elements()` exactly.

### Bandwidth and provider cost per row (derived, `parallel_surrogate_numbers.py`; K56, 7 bytes per element)

| model | sequential layer up / down (KiB) | converted G/GD | converted S/T | S/T provider weights vs sequential |
|---|---|---|---|---|
| Qwen2.5-0.5B | 51.6 / 86.6 | 45.5 / 80.5 | 57.8 / 94.5 (1.12x / 1.09x) | 1.12x |
| Qwen2.5-1.5B | 92.8 / 157.5 | 82.2 / 147.0 | 103.2 / 171.5 | 1.12x |
| Qwen2.5-3B | 117.2 / 196.0 | 103.2 / 182.0 | 131.2 / 213.5 | 1.12x |
| Qwen3-1.7B | 84.0 / 140.0 | 70.0 / 126.0 | 98.0 / 168.0 (1.17x / 1.20x) | 1.25x |
| Qwen3-4B | 129.5 / 210.0 | 112.0 / 192.5 | 157.5 / 252.0 (1.22x / 1.20x) | 1.26x |

So converting half the layers of Qwen3-4B with the stale form saves 18 of 73 trips (25 %) for about +10 % wire per token
row; the GD form saves the same trips and *reduces* the wire by ~6 %.

### Recommendation

* **Use the stale-attention hybrid (SD) for conversion without training**: at 25 % of the layers it is within 1-3 %
  perplexity of the original with chat agreement 0.96-0.97 (angle 1's plain conversion: 0.87-0.89); at 50 % it is where
  plain conversion is at 25 % or better. For chat decode use `stale_past="exact"` with the canonical pass split; where
  multi-row passes must be exact independently of the split, use T (Qwen3-4B at 25 %: +1.1 % perplexity, chat agreement 0.97).
* GD is the zero-cost fallback (no extra wire or provider work), better than plain conversion at every share.
* SD at 100 % (L + 1 trips, every layer one trip) is usable at 0.5B-1.7B for chat agreement (~0.8) but loses MMLU
  (0.33 vs 0.49-0.55): it is the natural initialization for any later healing, not a release candidate by itself.

GPU used by this section: Kaggle kernels `pgw-surrogate-r1` (T4 x 2, 36 min), `-r2` (T4 x 2, 97 min), `-r3a` (T4,
5 min, out of memory in generation), `-r3b` (T4, 49 min), `-r3c` (T4, 56 min): **about 6.3 T4-hours** (the budget was 6;
`-r2` ran longer than planned after five hours in the T4 x 2 queue).
<!-- angle 2 section ends -->
