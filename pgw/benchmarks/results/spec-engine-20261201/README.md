# Speculation engine: replay benchmark, 2026-12-01

`speculation="engine"` (`pgw.engine.spec_engine.LayeredDrafter`: prompt lookup + draft head + optional draft model,
a dynamic token tree of `spec_rows - 1` nodes per pass) against the existing modes. Machine: 4 vCPUs, 15 GB,
shared with other jobs (timings are indicative; counts are exact).

## Method

`benchmarks/spec_engine_bench.py`. For greedy decoding a strict pass is a function of the target's own answer:
the production drafter object is asked for its proposal given the true context (and, for the head, the target's
hidden state at the row that produced the pending token); the pass yields the pending row's token plus every
draft the answer confirms. One exact answer per prompt therefore replays every mode and every R.

* **Qwen2.5-0.5B-Instruct, end to end here** (`qwen05b_replay.json`): exact greedy answers on the plaintext
  reference path (`PlainBackend`, bit-identical to the masked path), 8 prompts of each kind
  (`benchmarks/spec_engine_prompts.py`), 96 answer tokens each (extraction answers end earlier: 503 tokens;
  chat and code 760 each). Shipped head, no draft model (the 0.5B is the draft model). `generator_check`: the
  real strict `Generator` with the engine on one prompt per kind (32 tokens, R = 4 and 8): tokens bit-identical
  to the plain answer, tokens per pass equal to the replay's in all six runs.
* **Saved exact answers of larger targets** (`qwen3b_answers_replay.json`, `qwen15b_answers_replay.json`): the 24
  chat answers of Kaggle run 28 (`benchmarks/results/kaggle/run28_spec_accept/tokens_q3.json`, `tokens_q15.json`;
  about 3,000 tokens each). No hidden states were saved, so no head: `engine` there is lookup + the 0.5B draft
  model (q8_0 GGUF on llama.cpp, 4 threads).
* **7B: not measured.** 7B does not run on this machine and the repository holds no saved 7B answers with hidden
  states (the 7B numbers in `docs/sdk/configuration.md` were replayed on Kaggle). See "Targets" below.

Tokens per row and per mask: every pass sends R rows and takes R masks (masked filler rows), so both equal
tokens per pass / R (1.0 without speculation). Cells are `tokens per pass / tokens per row`.

## Qwen2.5-0.5B-Instruct (head + lookup)

| text | mode | R=2 | R=3 | R=4 | R=6 | R=8 |
|---|---|---|---|---|---|---|
| chat | `lookup` | 1.06 / 0.53 | 1.08 / 0.36 | 1.09 / 0.27 | 1.10 / 0.18 | 1.10 / 0.14 |
| chat | `draft_head` | 1.43 / 0.72 | 1.62 / 0.54 | 1.71 / 0.43 | 1.75 / 0.29 | 1.77 / 0.22 |
| chat | `engine` | 1.43 / 0.72 | 1.64 / 0.55 | 1.74 / 0.43 | 1.91 / 0.32 | 1.99 / 0.25 |
| extraction | `lookup` | 1.72 / 0.86 | 2.21 / 0.73 | 2.66 / 0.67 | 3.27 / 0.54 | 3.73 / 0.47 |
| extraction | `draft_head` | 1.82 / 0.91 | 2.41 / 0.80 | 2.98 / 0.74 | 3.70 / 0.62 | 4.34 / 0.54 |
| extraction | `engine` | 1.83 / 0.91 | 2.52 / 0.84 | 3.12 / 0.78 | 4.06 / 0.68 | 5.03 / 0.63 |
| code editing | `lookup` | 1.52 / 0.76 | 1.84 / 0.61 | 2.04 / 0.51 | 2.35 / 0.39 | 2.49 / 0.31 |
| code editing | `draft_head` | 1.72 / 0.86 | 2.25 / 0.75 | 2.57 / 0.64 | 3.09 / 0.52 | 3.39 / 0.42 |
| code editing | `engine` | 1.78 / 0.89 | 2.40 / 0.80 | 2.87 / 0.72 | 3.54 / 0.59 | 3.96 / 0.49 |

The engine is at or above `draft_head` in all 15 cells (chat R = 2: 1.434 against 1.431, one pass in 531). The
JSON also has the engine with one source only (`engine (head only)`, `engine (lookup only)`).

## Larger targets, saved chat answers (lookup + 0.5B draft model, no head)

| target | mode | R=2 | R=3 | R=4 | R=6 | R=8 |
|---|---|---|---|---|---|---|
| 3B | `lookup` | 1.06 / 0.53 | 1.08 / 0.36 | 1.09 / 0.27 | 1.10 / 0.18 | 1.10 / 0.14 |
| 3B | `draft` | 1.75 / 0.88 | 2.31 / 0.77 | 2.77 / 0.69 | 3.25 / 0.54 | 3.64 / 0.46 |
| 3B | `tree` | | 1.85 / 0.62 | 2.42 / 0.61 | 2.93 / 0.49 | 3.30 / 0.41 |
| 3B | `engine` + draft model | 1.74 / 0.87 | 2.30 / 0.77 | 2.74 / 0.69 | 3.30 / 0.55 | 3.64 / 0.45 |
| 1.5B | `lookup` | 1.09 / 0.55 | 1.12 / 0.37 | 1.13 / 0.28 | 1.15 / 0.19 | 1.15 / 0.14 |
| 1.5B | `draft` | 1.78 / 0.89 | 2.43 / 0.81 | 2.90 / 0.73 | 3.62 / 0.60 | 4.06 / 0.51 |
| 1.5B | `tree` | | 1.89 / 0.63 | 2.55 / 0.64 | 3.09 / 0.52 | 3.54 / 0.44 |
| 1.5B | `engine` + draft model | 1.79 / 0.89 | 2.42 / 0.81 | 2.95 / 0.74 | 3.69 / 0.61 | 4.22 / 0.53 |

On open chat with a draft model this well aligned the chain is close to the best tree. On the 3B answers the
engine equals `draft` within 1.5 % (below it at R = 2 to 4: 1.744 / 2.301 / 2.744 against 1.751 / 2.307 / 2.769;
above at 6, level at 8). On the 1.5B answers it is 2 to 4 % above from R = 4 (in-sample for the draft-model table).

## Client CPU per pass

* Engine without a draft model at 7B shapes (shipped 7B head, hidden 3584, vocabulary 152,064, 1,024-token
  context, one thread, native int8 kernel; `cpu_7b_shapes.json`): median 1.24 / 2.38 / 3.55 / 5.82 / 8.10 ms at
  R = 2 / 3 / 4 / 6 / 8 (p95 within 3 %). `draft_head` on the same shapes: 1.31 / 2.46 / 3.63 / 5.93 / 8.25 ms.
  At 0.5B shapes: 0.78 / 1.43 / 2.08 / 3.38 / 4.68 ms (`cpu_05b_shapes.json`).
* Draft model (0.5B q8_0 GGUF, llama.cpp, 4 shared vCPUs): about 13 ms per draft row: 14 / 26 / 37 / 58 / 82 ms per
  pass at R = 2 / 3 / 4 / 6 / 8 (`draft` rows of the 3B replay). The engine adds about 1 to 5 ms to that (one softmax
  per draft step and the lookup).

## Calibration

`pgw.engine.spec_engine.DEFAULT_CALIBRATION` was measured with `--calibrate` on prompts separate from the
evaluation prompts (`CALIBRATION` in `spec_engine_prompts.py`: different questions, the same passages and code
files) for the head and the lookup, and on the 1.5B answers for the draft model; the 3B evaluation above uses
tables no 3B answer contributed to, the 1.5B evaluation is in-sample for the draft-model table.

## Targets

* **7B replay, 3 or more tokens per pass at R = 6 to 8 on chat: not shown.** Not measurable here. Estimates:
  without a draft model about 1.9 to 2.0 (the 7B head has the 0.5B head's held-out chat acceptance, 0.47, so the
  0.5B chat row applies): the target is **missed** in that configuration, and no tree can fix it, because half of
  the head's first proposals are wrong. With `engine_draft_model=True` the 3B row suggests 3.3 at R = 6 and 3.6
  at R = 8, at 58 to 82 ms of draft-model CPU per pass in series with the pass.
* **More on extraction and code: met at 0.5B** (5.03 and 3.96 at R = 8; 4.06 and 3.54 at R = 6).
* **Never below `draft_head` in tokens per row at equal R: met at 0.5B** in all 15 cells.
* Not measured: tokens per second. Tree passes and passes that capture the hidden state for the head leave the
  native decode driver (`pgw.engine.decode_native` handles "no tree, no captured hidden states"), as `draft_head`
  and `tree` passes already do; what that costs per pass at 7B on a fast link is open.
* Sampled requests (temperature > 0) were not benchmarked (exactness is tested for them; acceptance is not
  measured).
