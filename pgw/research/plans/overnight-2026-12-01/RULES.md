# Overnight build, 2026-12-01: rules for every agent

Goal by morning: the cryptographic mode (the shipped additive-mask protocol) at 15 tokens/s or better on
Qwen2.5-7B with the customer's process in the same data centre as the GPU, a strong speculation engine, mask
supply that keeps up, and onboarding the owner can deploy and test. Design so it later scales to 32B.
Not in scope: any obfuscation or "sealed" mode, value encryption, 72B.

Hard rules
- Never weaken privacy or integrity: the provider never gets masks or plaintext; answers stay bit-identical to
  the reference unless an existing opt-in says otherwise; every existing check stays.
- Work only in your own git worktree. Commit there; do not push; do not open pull requests.
- Commit messages end with exactly these two lines and name no model id anywhere:
  Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_016VMCZ5cDMXDZfR9GrDifea
- Never print, log or commit secrets (API keys, tokens, pairing codes, operator.json). Never commit screenshots
  or pod boot logs. Never print ~/.modal.toml. Do not spend on Modal.
- This machine has 4 CPUs, 15 GB RAM and about 6 GB of free disk, shared by several agents. Run targeted tests
  only (the files you touched and their neighbours), never the whole suite, never pytest -n. Clean up large
  temporary files. Use the scratchpad for temporary files:
  /tmp/claude-0/-home-user-llm-training-exploration/ccb74ae1-1118-5730-a172-4d0053661708/scratchpad/<your-name>/
- Before you finish: `ruff check src tests deploy` and `python -m mypy src` clean (run from pgw/), your targeted
  tests pass, docs updated where behaviour changed (docs/sdk/*.md; docs tests in tests/docs must still pass for
  the files you changed).
- Report at most 350 words: what changed (files), what you measured (with numbers and how), what is not done,
  and anything the lead must decide. Say plainly what you did not test.

Useful facts (verify in the code, they may be stale)
- Client library: src/pgw/sdk (engine.py, options.py, cli.py, factory.py, prepare.py). Speculation options are
  documented in docs/sdk/configuration.md. Mask factory: src/pgw/factory. Provider: src/pgw/service.
  Platform and console: src/pgw/platform, src/pgw/console. Live-run tooling: deploy/runpod/jobs.py and
  deploy/runpod/sdk_remote_bench.py. Network model: benchmarks/wan_model.py and docs/sdk/wan.md.
- STATUS.md records 28 tokens/s at 7B on an H100 with the gateway on the same host over shared memory. Over a
  real network from a 4-vCPU client the only live number so far is about 0.56 tokens/s (one small sample), with
  pods talking through RunPod's HTTPS proxy.
- Plain masks (made locally from the public int8 weights) are the default on the standard schedule; about 30
  mask slots/s on 4 vCPUs with AMX at 7B. pks-v3 masks are provider-assisted (encrypted), about 13 MB per slot.
