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
