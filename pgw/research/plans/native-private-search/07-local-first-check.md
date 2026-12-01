# 07 - Local-first check: local open model, masked consultation of a cloud model for hard sub-questions

Desk check, 2026-12-01. No code changed, nothing run on a model. Labels: **[repo]** measured or analytic in this
repository, **[pub]** published elsewhere (links at the end), **[est]** my arithmetic or judgement.

## Verdict

1. **Works today: no**, for nobody as a product. The local half works on Macs and GPU laptops; the consultation
   half costs 2-40 minutes per call on home internet and gives no quality gain, because the cloud model is the
   same size as the local one.
2. **Binding limit:** bytes per prompt token (4.2 MB up, 7.6 MB down per token at 7B [repo]) against the uplink.
   On office fibre the laptop's mask rate without AMX binds instead. Round trips never bind for a consultation.
3. **The one change:** cut upload per prompt token by 10x or more *and* serve a model of 32B or larger. Either
   alone is not enough: a faster 7B consult is still pointless, and a 32B+ consult at today's bytes takes 6
   minutes to 2 hours on home internet.

## 1. Local speed (published)

Generation speed, 4-bit quantised, llama.cpp or Ollama. Most sources are community benchmarks or estimator sites;
treat as +/- 30 %.

| laptop class | 7-8B Q4 | 13-14B Q4 | source quality |
|---|---|---|---|
| Apple M2/M3 base (100 GB/s memory, 16-24 GB) | 28-33 tok/s [pub] | ~12-17 tok/s [est, scaled by model size; no direct figure found] | secondary |
| Apple M3 Pro 36 GB | 32 tok/s (Llama 3.1 8B) [pub] | ~15-18 tok/s [est] | secondary |
| Apple M4 Max (upper bound, not a 16-32 GB machine) | 42-48 tok/s Q4_K_M; 70-83 tok/s Q4_0 [pub] | 24-28 tok/s (Qwen2.5-14B, Nemo 12B) [pub] | primary thread for Q4_0 |
| Windows, RTX 4060 laptop 8 GB | 26-40 tok/s (estimators 28-53; one measured 9B at 26) [pub] | does not fit 8 GB (14B Q4 needs ~12 GB); CPU offload, a few tok/s [pub, no reliable figure] | mixed |
| Windows, RTX 4070 laptop 8 GB | no figure found; same 8 GB limit, expect 4060 + 10-30 % [est] | same as 4060 [est] | none |
| CPU only, no discrete GPU | 5-18 tok/s measured (5.6, 8, 18 on three laptops) [pub] | 1-4 tok/s [pub] | hands-on tests |

Share of business laptops per class: **unknown** as a three-way split. The only figures found: Apple at 15.3 % of
US business-segment PC shipments in 1Q26 [pub, shipments not installed base, US only]; "AI-capable" PCs 44 % of US
shipments in 1Q26 [pub, loose definition, means an NPU, not a discrete GPU]. No figure found for discrete-GPU
share of business notebooks; it is a small minority (workstation and engineering models) [est]. So the default
business laptop is the CPU-only row: usable at 7B (5-18 tok/s), not at 13B.

## 2. Cost of one private consultation of a 7B cloud model

Model [repo, same formula as 03 and `docs/sdk/wan.md`]: `time = passes x 57 trips x RTT + rows x (4.2 MB / up +
7.6 MB / down)`. The prompt goes through in one pass (prompt tokens share round trips, `sizing.md`); every further
answer token is one more pass of one row. `rows = prompt + answer - 1`; each row burns one mask slot. fused2 K40
bytes. Office download is not given in the question: assumed 500 Mbit/s [est]. No conversation prefix cache (a
consultation is a fresh prompt). All cell values are [est] arithmetic from [repo] constants.

Masks: plain masks at 7B on 4 vCPU are 3.6 slots/s without AMX and 30 with [repo]. No laptop CPU has AMX today
(server Xeons only), and Apple Silicon is unmeasured, so 3.6 slots/s is the laptop figure, and it competes with
the local model for the same cores [est]. Masks can be made while idle; a stock costs 6.95 MB per slot [repo,
analytic], so 1,000 slots is 7 GB.

### (i) Home: 26 ms RTT, 20 Mbit/s up, 100 Mbit/s down

| prompt / answer tokens | upload | download | time | of which RTT | masks at 3.6/s | binding limit |
|---|---|---|---|---|---|---|
| 50 / 1 | 0.21 GB | 0.38 GB | 1.9 min | 1 s | 14 s | uplink |
| 50 / 10 | 0.25 GB | 0.45 GB | 2.5 min | 15 s | 16 s | uplink |
| 50 / 30 | 0.33 GB | 0.60 GB | 3.8 min | 44 s | 22 s | uplink |
| 200 / 1 | 0.84 GB | 1.52 GB | 7.7 min | 1 s | 56 s | uplink |
| 200 / 10 | 0.88 GB | 1.59 GB | 8.2 min | 15 s | 58 s | uplink |
| 200 / 30 | 0.96 GB | 1.74 GB | 9.5 min | 44 s | 64 s | uplink |
| 1,000 / 1 | 4.20 GB | 7.60 GB | 38 min | 1 s | 4.6 min | uplink |
| 1,000 / 10 | 4.24 GB | 7.67 GB | 39 min | 15 s | 4.7 min | uplink |
| 1,000 / 30 | 4.32 GB | 7.82 GB | 40 min | 44 s | 4.8 min | uplink |

Per row the link needs 2.29 s (1.68 s up, 0.61 s down) against 0.28 s for a mask, so the uplink binds in every
cell, with or without AMX. Answer length barely matters; prompt length is everything.

### (ii) Office / fibre: 10 ms RTT, 500 Mbit/s up (500 down assumed)

| prompt / answer tokens | link time (RTT + bytes) | of which RTT | masks at 3.6/s (no AMX) | masks at 30/s (AMX) | binding limit |
|---|---|---|---|---|---|
| 50 / 1 | 10 s | 1 s | 14 s | 2 s | masks without AMX; bytes with |
| 50 / 10 | 17 s | 6 s | 16 s | 2 s | tie (bytes, masks, RTT each about a third) |
| 50 / 30 | 32 s | 17 s | 22 s | 3 s | RTT (17 s of 32 s) |
| 200 / 1 | 38 s | 1 s | 56 s | 7 s | masks without AMX; bytes with |
| 200 / 10 | 45 s | 6 s | 58 s | 7 s | masks without AMX; bytes with |
| 200 / 30 | 60 s | 17 s | 64 s | 8 s | masks without AMX; bytes with |
| 1,000 / 1 | 3.2 min | 1 s | 4.6 min | 33 s | masks without AMX; bytes with |
| 1,000 / 10 | 3.3 min | 6 s | 4.7 min | 34 s | masks without AMX; bytes with |
| 1,000 / 30 | 3.5 min | 17 s | 4.8 min | 34 s | masks without AMX; bytes with |

Upload and download volumes are the same as in (i). Per row the link needs 0.19 s and a non-AMX mask 0.28 s, so
on fibre the laptop's mask rate is the limit unless a stock was made while idle (then bytes bind). If masks are
made in parallel with the transfer the total is about the larger of the two columns, not the sum [est]. Only the
50 / 30 cell is RTT-bound.

Reading: the only cells a user would wait for are 50-token prompts on fibre (10-30 s). A 50-token prompt holds one
short question with almost no context.

## 3. Does the pattern help quality?

Published evidence, all without training the models:

| pattern | result | large-model tokens |
|---|---|---|
| Local 8B + frontier cloud, free chat ("Minion") | recovers 87 % of cloud-only quality at 30x lower cloud cost [pub] | cloud still reads and writes several messages per task; hundreds to thousands of tokens [est from the 30x figure on long-document tasks] |
| Local 8B + frontier cloud, decompose and aggregate ("MinionS") | 97.9 % at 18 % of cloud cost (3B local: 93.4 %) [pub] | 18 % of a long-document cloud bill: thousands of tokens [est] |
| Executor + stronger advisor tool | mid-tier + top-tier advisor: +2.7 points on SWE-bench Multilingual at 11.9 % lower cost; small + top-tier advisor: 41.2 % vs 19.7 % alone on BrowseComp, still 29 % below the mid-tier model alone [pub, vendor's own numbers] | advisor writes 400-700 tokens per call and reads the shared context [pub] |
| Cascade (FrugalGPT) | matches the best single model at up to 98 % lower cost [pub] | the hard queries go to the large model in full (whole prompt, whole answer); the cascade's scorer is trained |
| Router (RouteLLM, Hybrid LLM) | ~95 % of the large model's quality at 3.7x lower cost; up to 40 % fewer large-model calls [pub, secondary summary; routers are trained] | routed queries are answered entirely by the large model |

Three things follow.

* **The pattern works only across a real capability gap.** Every result pairs a small model with a frontier or
  much larger one; the advisor documentation requires the advisor to be at least as capable as the executor
  [pub]. A local 7B consulting a cloud 7B has no gap. It is a second sample from an equal model, which the laptop
  can draw itself for free in a few seconds. **Consulting a 7B from a local 7B makes no sense** [est]. It makes
  sense only for a CPU-only laptop that cannot run 7B at all, and that is not this design.
* **The published token budgets do not fit.** The patterns that recover 87-98 % send hundreds to thousands of
  tokens to the large model and get hundreds back. The protocol affords about 50 in and 1-30 out. No published
  result shows a quality gain from a 30-token hint to a 50-token question [est; none found].
* **Which cloud size would be worth it.** At least 32B, realistically 70B-class, for a gap a user notices over a
  local 7-8B; a Mac running 14B locally needs the cloud to be larger still [est]. Costs scale with layers x width
  for bytes and with layers for trips:

| cloud model | trips per pass | up / down per token | 50 / 10, home | 50 / 10, fibre | 200 / 30, home | 200 / 30, fibre | laptop masks |
|---|---|---|---|---|---|---|---|
| 7B (today) | 57 | 4.2 / 7.6 MB [repo] | 2.5 min | 17 s | 9.5 min | 60 s | 3.6 slots/s [repo] |
| 32B | 129 [repo] | 13.8 / 23.9 MB [repo] | 7.9 min | 48 s | 30 min | 2.9 min | ~1.1 slots/s [est] |
| 70B | 320 unfused [repo]; ~161 fused [est] | 21.3 / 33.6 MB [repo, analytic] | 11.7 min | 68 s | 45 min | 4.2 min | ~0.7 slots/s [est] |

  At 1,000 prompt tokens: 32B 2.1 h home / 10 min fibre; 70B 3.2 h / 15 min; 14-21 GB uploaded per call [est].
  On fibre the mask rate binds harder at these sizes (54-83 s of masks for the 50 / 10 call).

So the model that would make the pattern worth doing is the one the protocol makes 3-5x more expensive per token,
on a per-token cost that is already 10-100x too high for prompts with real context.

## What would change the answer

* Upload per prompt token down 10x or more (the 28-trip "provider does gate_up only" variant in 03 uploads 0.40 MB
  per token, but the client then holds 2.7 GB of weights and does 42 % of the work [repo]; for a client that
  already runs a local model that objection is weaker than it was in 03, and this is the variant to look at).
* A 32B+ model served.
* A mask rate on laptops of 10+ slots/s without AMX, or masks stocked while idle.
* A measured quality gain from a short hint (50 tokens in, 30 out) from a 32B+ model to a local 7-8B. Without it
  the design has no evidence on the quality side even if the costs are fixed.

## Sources

Repository: `docs/sdk/wan.md`, `docs/operations/sizing.md`, `benchmarks/token_budget.py`,
`research/plans/native-private-search/03-hybrid-masks-permutation.md`.

Published:

* llama.cpp Apple Silicon benchmark thread: https://github.com/ggerganov/llama.cpp/discussions/4167
* Mac M1-M4 comparison (100 GB/s class, 7B Q4): https://mljourney.com/?p=4513
* M4 Max / M3 Pro Q4_K_M figures: https://markaicode.com/benchmarks/ollama-llama-31-m4-max-throughput-benchmark/
* RTX 4060 laptop estimates: https://llmconfigurator.com/en/gpu/rtx-4060-laptop , https://llmrun.dev/gpu/rtx-4060-laptop ,
  https://docs.bswen.com/blog/2026-03-27-rtx-4060-token-speed-benchmark-coding
* CPU-only tests: https://itsfoss.com/testing-local-llms-without-gpu ,
  https://dev.to/maximsaplin/running-local-llms-cpu-vs-gpu-a-quick-speed-test-2cjn ,
  https://insiderllm.com/guides/cpu-only-llms-what-actually-works/
* US PC shipments, Apple business share and AI-capable share, 1Q26:
  https://omdia.tech.informa.com/pr/2026/june/us-pc-shipments-fell-7percent-in-1q26-marking-steepest-decline-since-2023
* Minions (ICML 2025): https://arxiv.org/abs/2502.15964
* Advisor strategy and tool: https://claude.com/blog/the-advisor-strategy ,
  https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool
* FrugalGPT: https://arxiv.org/abs/2305.05176
* RouteLLM: https://arxiv.org/abs/2406.18665 ; review of routing and cascades:
  https://web.stanford.edu/~shuhuiq/blog/review-routing-cascades.html
