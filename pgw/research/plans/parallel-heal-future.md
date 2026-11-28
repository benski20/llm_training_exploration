# Future possibility: partial parallel conversion with light healing (parked)

Status (2026-11-28): **parked by decision.** It is not being pursued now; the current priority is a cheaper change to
the encryption itself (see the consumer-* reviews in `research/reviews/`). This page records what is known so the
option can be picked up later without redoing the work.

## The idea

Convert some of a model's layers to parallel blocks, where attention and the MLP read the same normalised input.
Each converted layer then costs 1 client round trip instead of 2 (`1 + 2S + P` trips per pass, with S sequential
and P parallel layers). After the conversion, heal the model briefly, by distillation from the original, so that its
quality comes back. The engine already runs such mixed maps, opt-in and default off: `pgw.engine.fused_mixed`, and
`ArchConfig.parallel_layers` in the pack manifest.

## What was measured (Kaggle T4, 2026-11-28)

Details: `research/reviews/parallel-conversion.md` (sections 0-5 without training; "Angle 3" with healing).

| model | layers converted | trips / token | heal (1 T4) | ppl | chat top-1 vs original | MMLU |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0 % | 57 | - | 15.68 | 1.00 | 0.557 |
| Qwen3-1.7B | 25 %, no training | 50 | - | +3.6 % | 0.86-0.92 | 0.557 |
| Qwen3-1.7B | 50 %, healed | 43 | 20 min | 15.86 | 0.85 | 0.537 |
| Qwen2.5-1.5B | 75 %, healed | 36 | 20 min | 12.28 (vs 10.41) | 0.82 | 0.517 (vs 0.598) |
| both | 100 %, healed | 29 | 45 min | much worse | ~0.70 | chance |

* **Recipe:**
  - pick the least sensitive layers, and never layers 0-1 or the last layer;
  - convert them in one step;
  - heal with rank-64 LoRA plus norm gains, on full-vocabulary KL against the original;
  - learning rate 3e-4 with cosine decay;
  - merge the adapter, then int8-pack as usual.
* About 1M tokens was enough at 1.5B.
* **What didn't work:**
  - progressive conversion;
  - hidden-state matching;
  - a higher learning rate;
  - full conversion with short healing.
* **Effect:** about 25 % fewer trips at 50 % converted, so roughly 1.3x tok/s over a WAN link. The answers change
  slightly (85 % top-1 agreement with the original), so this would ship as an opt-in model variant, never as a
  silent swap.

## Estimated one-time cost per model (not measured)

| model | converted | trips | estimate |
|---|---|---|---|
| Qwen3-4B | 50 % | ~73 -> ~55 | 0.5-1 H100-h, or one free Kaggle T4x2 session |
| Qwen3-14B | 50 % | 81 -> 61 | 2-4 H100-h (QLoRA on 1x H100 80 GB, 10-20M tokens) |
| Qwen3-14B | 100 % | 41 | 15-150 H100-h, with no evidence that MMLU recovers |

## To resume

1. Heal Qwen3-4B at 50 % on a free Kaggle T4x2, using the greedy layer order from the training-free study (it
   ranks better than the MLP-input proxy used for healing).
2. Try keeping only layer 0 sequential (L + 2 trips) with a longer heal.
3. Run Qwen3-14B at 50 % on RunPod within its budget.
4. Add mixed-map support where it is still missing: the native fused2 decode driver, SDK pins, the shard-wise packer
   and the K56 mask factory on mixed keys.
