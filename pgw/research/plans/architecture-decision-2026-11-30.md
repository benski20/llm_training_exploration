# Architecture decision: diffusion, non-transformer models and other ways to speed up pgw (2026-11-30)

**Decision.**

- Keep autoregressive transformers.
- Do **not** pursue diffusion LLMs, state-space models or mixture-of-experts for pgw.
- Get speed from fewer round trips per answer and lower per-trip overhead, in this order:
  1. speculative decoding with a local draft;
  2. a native per-token client loop;
  3. placing GPUs near users;
  4. llama.cpp-style engineering on the client.

## Why: the cost model

In pgw the GPU computes masked linear layers. Every nonlinear step runs on the user's client in plaintext. A pass
through the model therefore costs about 2 round trips per layer: 57 for Qwen2.5-7B, 49 for the fast variant.

- **Latency per answer:** sequential passes × trips per pass × (RTT + per-trip overhead).
- **Mask work:** activation rows processed per answer. Masks are generated for every row, and that is the
  client-side bottleneck.

## Diffusion LLMs: measured, rejected

Kaggle 2×T4, first 20 GSM8K test questions, exact match.

- **Models:** Dream-v0-Instruct-7B (Qwen2.5-7B backbone, 28 layers) against Qwen2.5-7B-Instruct greedy.
- **Data:** `research/results/diffusion-2026-11-30/`.

| setting | accuracy | passes | trips | mask rows |
|---|---|---|---|---|
| Qwen2.5-7B autoregressive | 95% | 350 | 19,924 | 454 |
| Qwen + speculation (3.5 tok/pass, cost model) | 95% | 101 | 5,733 | ~603 |
| Dream, 256 steps (quality setting) | 80% | 256 | 14,592 | 89,946 |
| Dream, 128 steps | 55% | 128 | 7,296 | 44,973 |
| Dream, 64 steps | 25% | 64 | 3,648 | 22,486 |
| Dream, 32 steps | 5% | 32 | 1,824 | 11,243 |

**Findings:**

- Diffusion only saves round trips when its steps are cut, and cutting steps collapses accuracy.
- At its quality setting it is less accurate, saves only 27% of trips, and needs about 200× the mask rows. Every
  step reprocesses the prompt and the whole block, with no cache.
- Speculative decoding on the autoregressive model beats every usable diffusion setting.

## Other model families (reasoned, not measured)

- **State-space or recurrent models (Mamba, RWKV).** Still one pass per token at similar depth, so no fewer
  round trips. Their fixed-size state does help long-context client cost.
- **Mixture-of-experts.** The routing decision would be visible to the GPU and leak information about the input.
  Rejected on privacy grounds.
- **Parallel-block models (attention and MLP side by side; Falcon, GPT-J, Pythia, Cohere Command R7B).** These
  need about 1 trip per layer instead of 2. Open ones are older and weaker than Qwen2.5, and Command R7B's licence
  is non-commercial. Our fast variant already gets part of this effect on Qwen.

## What to do instead (no training)

1. **Speculative decoding with a local draft model.**
   - Qwen2.5-0.5B, same tokenizer, running on the client in plaintext. The target verifies exactly, so outputs
     are unchanged.
   - Chain and tree verification, with a fixed row count per pass so acceptance does not leak.
   - Built tonight (`speculation="draft"` and `"tree"`). Tokens per pass is being measured on Kaggle.
   - llama.cpp is being evaluated as a lighter, faster draft engine.
2. **Native per-token client loop.**
   - Per-trip overhead beyond RTT is about 2.2 ms at 7B (earlier measurement), against a 0.5 ms same-datacenter
     RTT, so overhead dominates there.
   - Moving the client's trip loop fully into the Rust extension could make same-datacenter decode about 2.5×
     faster. This is an estimate.
3. **Placement.**
   - GPUs where customers already run; the SDK line check picks the nearest site.
   - Measured round trips: 0.52 ms same datacenter, 26 ms Amsterdam–Stockholm, 73 ms Iceland–Iceland.
4. **llama.cpp lessons for the client.**
   - Memory-map weights shared across the client's processes.
   - SIMD or quantized kernels, and Metal on Macs, for the client's own float work (about 94 ms per token at 7B).
   - A quantized client-side KV cache.
5. **Later.**
   - Prefill on the GPU with local decode for far-away users. Exact local linears already exist (`local_linears`
     all / auto_kinds with `local_max_rows`), but this is too heavy for laptops.
   - An opt-in two-server tier (non-collusion trust model) for near-instant laptops.
   - 4-bit provider weights for cost.

## Open

- Measured tokens per pass for draft and tree speculation on the live 7B (combined live run).
- Client CPU, RAM and setup on a laptop-class 4 vCPU / 8 GB client (combined live run).

## Client weights (decided 2026-11-30)

**Decision.** At 7B the client keeps the public int8 weights (about 6.5 GB, one-time). They are needed only for
the secret, per-segment check vectors (`u·W8`, `v·W8`, `Uᵀ·W8`) that verify every provider result.

**Why there is no smaller substitute.** A public or long-lived substitute smaller than W8 admits errors e with
`u·e = 0` (`research/reviews/weight-free-client-checks.md`).

**Owner's call.** Keep full verification; no integrity-light mode. Proof-based checking without the weights is
future research.

## Speculation, measured (2026-11-30, Kaggle T4×2, `research/results/spec-draft-2026-11-30`)

Qwen2.5-7B-Instruct target, Qwen2.5-0.5B-Instruct draft, greedy, 20 GSM8K and 20 chat prompts, up to 384 tokens.

| method | tokens/pass GSM8K | tokens/pass chat |
|---|---|---|
| plain | 1.00 | 1.00 |
| draft k=3 | 3.48 | 2.78 |
| **draft k=5** | **4.82** | **3.39** |
| draft k=8 | 6.25 | 3.78 |
| prompt lookup | 1.53–1.66 | 1.20–1.22 |

**Decision.**

- Use draft speculation with k=5 (`spec_rows` 6). On the llama.cpp q8_0 draft it cuts round trips by 3.4–4.8×.
- Make it the SDK default for the fast variant if the live masked run confirms the gain.
- **Mask cost.** Mask rows per token rise by spec_rows / (tokens per pass), about 1.3–1.8×.
- **Next.** Community EAGLE-3 heads exist for Qwen2.5-7B-Instruct (`thoughtworks/Qwen2.5-7B-Instruct-Eagle3`) and
  could do better still.

## Live findings (2026-11-30, three combined runs, A40 in Stockholm)

**Measured:**

- Endpoints and platform up; the operator sign-in token works.
- Round trip 26 ms from Amsterdam.
- A 4 vCPU / 8 GB client:
  - ready in 7 min (6.5 GB download in under 3 min, tables 241 s, 8.6 GB on disk);
  - peak RSS 7.2 GB;
  - first answer at 28 min.

**Bugs found and fixed (`139cb9f`, the provision fix):**

- An SDK key scoped to a model variant was refused on the variant's trip lane.
- The variant's provider hint ran on the provider's CPU (17 min) instead of its GPU.

**Not measured live:** decode tokens/s and the speculation gain.

- On 4 vCPU, the client's mask stock filled too slowly to finish a decode stage within the session.
- A 16 vCPU retry lost its client pod to a RunPod connectivity failure.

**Consequence:**

- Recommend 8+ cores for the 7B client.
- `speculation="draft"` stays opt-in until a live run confirms it.

**Next:**

- One run on an 8–16 vCPU client, with the two fixes, to measure decode.
- Client mask-generation throughput is now the laptop bottleneck, ahead of round trips.

## Live findings, mask box run 2 (2026-11-30, `benchmarks/results/runpod/20261130-maskbox2`)

A40 provider (EU-SE-1), 4 vCPU / 8 GB laptop (EU-NL-1, RTT 26 ms), 16 vCPU CPU-only mask box (EU-RO-1).

**Measured:**

- Sign-up link to SDK key in a real browser: all checks pass. The box enrolled with the customer's key and paired
  with the laptop (13 s).
- The box lane was ready 472 s after start (run 1: about 22 min). It built the fused pks-v3 hint locally (176 s,
  2.42 GB) instead of streaming the provider's H.
- The laptop was not killed for memory (run 1: killed at 7.2 GB).
- Laptop setup 462 s. First answer 1373 s, TTFT 898 s: the laptop waited for the box's first masks.
- Decode, first answer only: 7 tokens in 12.4 s, about 1.8 s per token (0.56 tokens/s). This is one small
  sample, not a decode benchmark.

**Not measured:**

- Speculation off vs draft, and the laptop alone on the standard model: the run reached its TTL first. PGW Chat
  was not run either.
- Cause, a bench bug: the spec stage waits for `min(1.2 x rows x (tokens + 300) x 2, max_fill_slots)` = 873
  slots, more than the laptop's 5 GB store holds (about 453 fused slots). So it waited the full 1800 s fill
  timeout.

**Box throughput with one laptop:**

- 16 workers were alive, but only 0-1 were busy: the box made 1024 slots in about 50 min.
- Production was demand-capped by the one laptop: its stock was full (about 450-500 of 453) and the outbox at or
  above its 128 cap.
- So the box's capacity with 16 workers is still not measured live. It needs several laptops, or a larger laptop
  stock.

**Implication:** at 26 ms RTT, decode on the fast model is round-trip bound (about 1.8 s per token), not mask bound,
once a stock exists. Speculation, which needs spec_rows masks per pass, is the lever for that. It is not yet
measured live.

## Live findings, laptop alone on the standard 7B (2026-11-30, `benchmarks/results/runpod/20261130-laptop`)

A40 provider (EU-SE-1) and a 4 vCPU / 8 GB laptop (EU-NL-1), with no mask box: the laptop makes its own pks-v3
masks.

**Measured:**

- Setup: 214 s.
- First answer: 1677 s. TTFT was 1398 s, mostly the local hint build and the first masks; 7 more tokens took about
  65 s.
- **PGW Chat in a real browser: every check passes.** Verified answers, the "computed privately" tags, no key in
  the page or the log, and no overflow at phone or laptop widths.
  - Turn 1: TTFT 34 s, 3 tokens in 54 s.
  - Turn 2: TTFT 41 s, 3 tokens in 71 s.
  - Status after: 2 verified requests, 0 integrity failures.

**Not measured:** speculation (draft). The bench step reached its time limit right after the first answer.

**Conclusion:**

- A 4-core laptop alone works and is correct, but it is far from API-like: about 7-10 s per token while it makes
  its own masks.
- The live mask rate is far below what the 35-46 ms per slot single-core benchmark suggests. Why is not yet known.
