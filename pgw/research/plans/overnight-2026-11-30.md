# Overnight plan, 2026-11-30 (deadline: morning, ~10:30 UTC)

Owner's goals, verbatim intent:

1. Fully tested product plus something to send to clients.
2. A decision on diffusion models or other alternatives to standard transformers.
3. The pgw platform production-ready: a client opens a link and gets started immediately.
4. Laptop-light client: provider-side encrypted masks (item "1") and tree speculation with a local draft model (item "2"), wired, tested, merged into production.
5. PGW Chat checked in a headless browser, locally and live.
6. Everything usable from a regular laptop: onboarding, setup and chat.

Constraints:

- Total RunPod spend is capped at $12; real spend was $8.46 at 02:45 UTC, 0 pods.
- Run as few live tests as possible: one combined live run after all features merge.
- The live link is only for testing. An always-on deployment waits for the owner's go-ahead.
- No training tasks; use free Kaggle GPUs for prototypes.
- Privacy is never weakened: no TEE, no third party sees plaintext, no new host for the client.

## Workstreams and status

| # | Work | How | Status (02:40 UTC) |
|---|---|---|---|
| A | Precomputed spectral-norm tables, so the client skips its 25-min float64 SVDs and OOM | `modelpack/sigmas`, computed on an A40 (`jobs.py launch sigmas`) | **done** `e1ec7f5` (lane fingerprints match live providers); live check in the combined run |
| B | Platform onboarding: link, sign-in token, key, quickstart, first completion | agent, local browser e2e | merged `e39e9d0..4a8e5a5`; live TLS still needs a domain or proxy |
| C | Live provider session with per-org sign-in tokens | `jobs.py launch live` | code `7568ec3`, not run |
| D | Laptop-light masks (provider-side encrypted maskgen) for fused/variant | agent, worktree | in progress, due ~04:45 |
| E | Draft-model speculation (0.5B) and tree verification, exact | agent, worktree | in progress, due ~04:45 |
| F | PGW Chat headless browser: local test and `deploy/runpod/chat_check.py` for live | agent, worktree; adds laptop widths 1366/1440 and peak RSS | in progress, due ~04:45 |
| G | Diffusion prototype (Dream-7B vs Qwen2.5-7B, GSM8K-20) | Kaggle agent | main result in: 256 steps 80%, 64 steps 25%, 32 steps 5% → no |
| H | Training-free speculation acceptance (0.5B draft, prompt lookup, EAGLE check) | Kaggle agent | running |

## The combined live run (one launch, after A, D, E and F merge)

- **Machines:** A40 provider with the platform on; a laptop-class client of 4 vCPU / 8 GB in a nearby region (home-like RTT).
- **Measures:**
  - endpoints;
  - SDK setup time;
  - TTFT and tok/s at concurrency 1 and 4, speculation off vs draft vs tree;
  - laptop-light masks vs default;
  - client CPU and RAM;
  - PGW Chat in a browser (`chat_check.py`);
  - platform sign-in token (operator.json).
- **Afterwards:** terminate everything and verify 0 pods.

## Afterwards

- Architecture decision memo: diffusion, non-transformer models, speculation, phase split, two-server tier.
- Client document from measured results only, including laptop requirements as measured.
- Rotate the RunPod keys that were pasted in chat, and delete the local key file.

## Known not testable here

- macOS on Apple silicon (supported by docs, unverified).
- Windows (unsupported).
- Real home Wi-Fi (a nearby-region RTT stands in for it).

## Raised bar (02:45)

Laptop use must feel close to an API: pip install, set key, first answer after ~1-2 min of setup, no multi-GB
download, no long CPU job. Candidate: ship the weight-free fused/variant gateway tables precomputed and pinned (like
the sigma tables) and move the factory's weight-dependent work to the provider under encryption (workstream D).

## Update 03:15 UTC

- **Diffusion: rejected on measurements.**
  - Evidence in `research/results/diffusion-2026-11-30`.
  - Decision memo: `research/plans/architecture-decision-2026-11-30.md`.
- **PGW Chat browser checks: done.**
  - Local e2e passes; four bugs fixed.
  - `chat_check.py` is wired into the combined run.
  - The platform test now covers laptop widths.
- **Combined session configured** (`jobs.py launch combined`, `575ba1c`); not launched.
- **Agents restarted after an interruption:**
  - tree speculation, from `b0f1b79`;
  - laptop-light masks, from `4c111c3`;
  - llama.cpp draft backend, fresh;
  - Kaggle speculation measurement, resumed.
- **New: llama.cpp lessons, due ~07:15 UTC.**
  - Client per-token hot path: profile plus native/SIMD, exact.
  - Client memory: mmap and shared weights, plus an opt-in int8 KV cache.
- **Timeline:**
  - Merge everything around 07:15–07:30.
  - Run the local full suites.
  - One combined live run, ~07:30–08:45.
  - Client document and architecture decision finalised by ~09:30.

## Decision (owner, 03:40 UTC): keep full verification

**What the client keeps.** The 7B client keeps the public int8 weights (about 6.5 GB, downloaded once). It builds
the secret check vectors that catch a provider returning wrong results from them. There is no lighter mode that
skips those checks.

**What makes it laptop-friendly:**

- **Setup.** `pgw sdk prepare` does the download and setup at install time.
- **No SVDs.** Spectral norms ship precomputed (`e1ec7f5`).
- **Mask setup from the provider.** The fused schedule's mask hint comes from the provider and the client verifies
  it (`4c111c3`, `0c34c24`).
- **Gateway tables.** Pinned precomputed tables are opt-in (`925cfc4`).

**Draft engine.** The llama.cpp q8_0 draft is about 5x faster than the torch draft with about 3x less RAM
(`5ed7a42`). The speculation agent is wiring it in.

## Status at 09:55 UTC

**Merged and tested:**

- All workstreams: A–H, the llama.cpp draft, client speed (AVX2 kernels, mask pipeline) and client memory (shared mapped tables, bf16/int8 KV).
- Lint and mypy are clean.
- Every test that ran on the merged code passes, including the reruns after a full disk. Two tests from the agents' reports remain unverified (out of memory, and a full disk).

**Live runs (RunPod spend $10.38 of $12; 0 pods):**

- Two real bugs found and fixed: the variant key scope, and the variant hint running on the CPU.
- Setup and first answer measured.
- Decode token rates not measured live (see the architecture decision, "Live findings").

**Client document:** the Claude Docs guide (onboarding, security, measured setup, estimated speed, limits).
