# Long prompts: where the time goes, what was built, what still needs a run on AWS (2026-12-03)

Scope: a 7B model, a prompt of 4,000 tokens and an answer of 256, c7i.8xlarge client and L40S provider (the
measured figures quoted from earlier runs), plus local CPU-only measurements on a 4-vCPU machine made for this
note. Nothing here was run on AWS. "Measured" and "projected" are kept apart throughout.

## Where the time and the bytes go

* **A mask slot** is, per linear layer, the client's copy of `W8 . r` (the product of the weights with the one-time
  mask `r`) for one token row: the sum of the output widths x 4 bytes = 6.2 MB at 7B. `r` itself is not stored; it
  is derived from the slot's seed when the slot is used. The expensive part of a slot is `W8 . r`, not `r`.
* **A prompt token and an answer token cost the same**: one slot, and one row through every linear.
* **113 round trips** = 4 per layer (qkv, o, gate_up, down) x 28 layers + 1 for the masked LM head. That is per
  *pass*, not per token: the whole prompt goes through in one pass of 113 trips, each carrying all its rows.
* **About 9 MB of traffic per token** = 3.3 MB up (the masked inputs) + 5.6 MB down (the masked outputs; gate_up
  dominates). 4,000 tokens: about 36-40 GB. The bytes are uniformly random to anyone without the masks, so they do
  not compress (idea 5: nothing to gain, measured as "no" by construction).
* **Prompt rows of a trip travel in 4 blocks.** The provider's native trip lane (TCP+TLS, Rust both ends) takes at
  most 256 rows per call, so a prompt of more than 1,024 tokens falls off the lane onto the WebSocket stream
  channel, whose both ends are Python event loops. Prompts up to 1,024 tokens already use the lane.
* **Chat re-sends the whole conversation each turn.** The KV prefix cache (`prefix_cache`, SPEC 9.4b) already
  avoids recomputing a repeated prefix; it is opt-in because the provider can then tell a hit from a miss (one bit
  per request).

Measured locally (4 vCPU, loopback, stub provider at 7B shapes; `wire_7b_2048rows.json`):

| prompt rows per trip | stream channel, 4 blocks | lane, 256-row blocks | faster by |
|---|---|---|---|
| 1,536 | 424 MB/s | 1,027 MB/s | 2.42x |
| 2,048 | 420 MB/s (1.55 s/layer) | 1,205 MB/s (0.54 s/layer) | 2.87x |

Client CPU per GB moved: 1.78 s on the stream channel, 0.82 s on the lane. Client-side work of the prompt pass
without any transport (masking, unmasking, checks, attention; 7B shapes, 512 rows, 2 layers, 4 vCPU): 589 ms, or
0.575 ms per row per layer.

## What was built (all off by default, answers bit-identical, every check kept)

1. **`PGW_PROMPT_LANE=1`: lane-sized prompt blocks** (commit 2f3bc8f). A prompt trip whose 4 blocks do not fit the
   lane is cut into the fewest blocks that do (4,000 rows: 16 blocks of 250), with at most as many in flight as the
   lane has connections; each block is checked before its result is used. Security-neutral: the provider sees the
   same masked rows for the same linears, in more calls; masks are taken in row order, each once. What it adds to
   what the provider sees: nothing beyond the call boundaries (it already knows the prompt's row count).
   Tests: `tests/engine/test_prompt_lane_blocks.py`, `tests/sdk/test_prompt_lane.py`.
2. **`PGW_PROMPT_STREAM=1` (needs `mask_admission="overcommit"`): the prompt pass starts before all its masks
   exist** (commit fc46b77). The pass runs in chunks of 256 rows (the existing chunked prefill); each chunk takes
   its masks when it starts and waits for the factory if needed (up to 300 s per wait, factory kicked). The mask
   store's size is then no longer a limit on prompt length. Security-neutral: same masks, same derivation, each
   used once; the provider sees the prompt's rows in chunks of a fixed size, which depends only on the length it
   already sees. Timing between chunks now reflects the client's mask supply. Test: `tests/sdk/test_prompt_stream.py`
   (a 170-token prompt through a 96-slot stock: refused without, identical answer with).
3. **Measurement**: `benchmarks/long_prompt_wire_bench.py` (the table above); `deploy/aws/he_masks_bench.py` now
   records `cold.prompt_pass` (prompt-pass timings by phase, blocks, trips on the lane and fallbacks) for every
   configuration (commit 6462cd1). SPEC section 9.4d describes both settings.

## Expected at 4,000 tokens (projected, not measured)

* Lane blocks: the bytes' journey of the prompt pass projected from the local table is about 85-95 s on the stream
  channel against 33-39 s on the lane, on this machine's cores. If transport is what bounds the measured 165-215 s,
  the pass would lose roughly 50 s; if the client's own work or the GPU bounds it, less. The split is not known:
  that is what the AWS run is for.
* Mask stream: with an empty stock the 60-70 s wait for masks before the first trip goes away (the factory runs
  beside the pass at 62-75 slots/s; the pass needs about 20-25 rows/s). With a full stock it changes nothing.
* Open risk for lane blocks: a provider running CUDA graphs cuts a lane call of more than 8 rows into 8-row graph
  calls. Whether that is slower on the GPU than the stream channel's kernel path is unverified; this is why the
  setting is off by default.

## The AWS run that is needed

Same client and provider as the earlier runs, `SCHEMES=plain`, one job per line, compare `cold.prompt_pass` and
seconds to the first token; the job itself fails if answers differ between configurations.

    python3 deploy/aws/awsrun.py job c1 deploy/aws/jobs/hemasks.sh --var PEER=<peer> \
        --var MODEL=qwen2.5-7b-instruct --var NAME=lc-base --var SCHEMES=plain
    ... --var NAME=lc-lane --var PGW_PROMPT_LANE=1
    ... --var NAME=lc-stream --var PGW_PROMPT_STREAM=1 --var EXTRA="--opt mask_admission=overcommit"
    ... --var NAME=lc-both --var PGW_PROMPT_LANE=1 --var PGW_PROMPT_STREAM=1 \
        --var EXTRA="--opt mask_admission=overcommit"

Defaults: `PROMPT_TOKENS=4000`, `TOKENS=256`. Then `PROMPT_TOKENS=8000` and `16000` with `lc-both` only (the stock
no longer has to hold the prompt). If `lc-lane` is slower, the provider's handling of >8-row lane calls under
graphs is the cause to look at first (`prompt_pass.profile` shows the time per phase).

## Ideas tested and parked

* **Prefix reuse on by default** (idea 1): exists as `prefix_cache=True`. Question before turning it on in chat:
  the provider learns per request whether a prefix was reused (and so that two requests share a beginning). For a
  chat that visibly re-sends its history this may be acceptable; it is a change in what the provider sees, so it
  stays off until someone decides. Gain when on: turn N pays only for its new tokens.
* **Cheaper prompt tokens** (idea 2): every prompt row needs every linear to build the KV cache; only the LM head is
  skippable for non-final rows, and it already is. No safe saving found.
* **Seed-derived masks** (idea 3): `r` is already seed-derived; the stored 6.2 MB is `W8 . r`, which needs the
  weights. Shared, low-rank or structured masks would make it cheaper and leak
  (`research/reviews/structured-masks-leakage.md`). Not built; would be a new assumption.
* **Decode at long context** (10 tok/s at 4,000 against 18.5 short): the client's attention reads the whole KV
  cache per token (about 460 MB per token at 4,000 rows in f32). A half-width KV cache would not be bit-identical.
* **Provider side**: serve >8-row lane calls on the kernel path under graphs; more rows per lane call. Both change
  only performance, both need a GPU to test.
* **Product** (at the time of the first pass; done in the second pass below): the chat document limit stayed
  4,000 tokens per message, the chat's room estimate counted the stock as the limit with the mask stream on, and
  there was no progress display for the prompt pass.

## Second pass (same day): decode at long context, chat and SDK limits, prefix reuse

Three things, in the owner's order. Nothing here changes what the provider sees by default; answers are
bit-identical; every check is where it was.

### 1. Decode speed at long context

**Where the time goes (measured, local).** `benchmarks/decode_cpu_bench.py --context N` (new: a synthetic KV prefix
of N positions) with 7B shapes, 4 layers, the stub provider on the lane, native float path, 4 vCPUs. The only part
of a token's client work that grows with context is the attention after the q/k/v trip; it is compute-bound
(about 8-13 ns per head-position per phase per thread), already AVX-512, and its arithmetic order is fixed by
bit-identity. What was left was threads: the v1 kernel ran one unit per (row, KV head), so a decode row used
4 threads at 7B however many cores there were.

**What was built.** For a decode-sized pass on a long prefix the kernel now cuts one row's attention into units
smaller than a KV head's prefix: score chunks of 128 positions, exp chunks, and value units of (KV head, column
range). Each output element is still summed over positions in the same order with the same operations, so the
bits are the same (`tests/engine/test_native_attention_split.py`: kernel and model level, against the unsplit
kernel). The automatic thread count for decode follows the work: up to 8 threads from 8 x `PGW_ATTN_MIN_WORK`,
up to half the cores (at most 16) from 32 x; `PGW_ATTN_THREADS` still wins.

**Measured, local, 4 vCPUs** (wall ms per token for 4 layers, median of 3 x 16 tokens; attention us per layer;
"28 layers" is the 4-layer figure scaled, not a run):

| context | before: ms/token | attention us/layer | 28 layers | after: ms/token | attention us/layer | 28 layers |
|---|---|---|---|---|---|---|
| 512 | 14.56 | 224 | 97.1 | 13.15 | 220 | 87.0 |
| 4,000 | 21.53 | 2,020 | 146.2 | 18.58 | 1,237 | 124.4 |
| 16,000 | 45.57 | 7,490 | 314.5 | 37.85 | 5,224 | 260.5 |

First tokens identical before and after. The machine is noisy (+-10 % between runs); the 512 row is the same
within that. `benchmarks/attn_cpu_bench.py --split` (one layer, min us): at 4,000 positions 1 / 2 / 3 / 4 threads
3,766 / 1,891 / 1,758 / 1,044 before and 3,386 / 1,952 / 1,369 / 924 with the split; at 16,000 positions 13,325 /
7,547 / 7,109 / 4,015 and 12,776 / 7,322 / 5,360 / 4,296. On 4 vCPUs the gain is small because the old kernel
already had 4 units; the split matters when there are more cores than KV heads.

**Projected, not measured.** On the 32-vCPU client the decode attention goes from 4 threads to 8 at 4,000
positions and to 16 from about 9,400 positions. If the per-thread cost there is what was seen locally, the
46 ms a token gains between a short prompt and 4,000 positions on AWS (54 ms -> 100 ms) would roughly halve:
10 tok/s towards 12-13. This is an estimate from thread counts, not a measurement; memory bandwidth (460 MB read
per token at 4,000) and the mask factory using the same cores can take much of it back.

**Written up, not built** (not bit-identical, or not shown to help): a KV cache in bfloat16 or int8 (halves or
quarters the memory read; different bits); a (KV head, position, dim) layout (same bits, large change, gain
unclear once the units are per head anyway); prefetching the KV pages during the wait for a trip (the attention is
compute-bound here, not page-bound). Doing the attention "inside the wait for a trip" is not possible: it needs
the q/k/v the trip returns, and no result is used before its check.

### 2. Chat and SDK with long inputs

Built and tested locally (fake backend for the chat; the real `pgw service` process and the tiny model for the
SDK):

* **Limits follow capability.** With `PGW_PROMPT_STREAM=1` and `mask_admission="overcommit"` the library's
  `mask_stock` now says `prompt_stream: true`, the chunk a request needs in stock to start, and
  `prompt_tokens_max` = the model's context less one. PGW Chat's room estimate uses that: a message needs the
  first chunk's masks (256 + 16), not the whole prompt's. Without `--chat-document-tokens` the per-message
  document budget is then what the context allows (half of what the answer leaves: 15,872 tokens at 7B with a
  1,024-token answer) instead of 4,000; a configured number still wins. Without streaming nothing changes.
* **Messages.** `pgw sdk status` words the stock accordingly; the two admission errors no longer advise a shorter
  prompt when the prompt's length is not what the request waits for; an uploaded document over 4,000 tokens that
  goes in whole says that reading takes minutes.
* **Progress.** A prompt pass reports row-layers done of total to its caller (after each layer's last checked
  linear; chunked passes chunk by chunk). The SDK exposes it as `stream.progress` (`phase`, `prompt_rows`,
  `prompt_rows_done`, `cached_tokens`); the chat sends `progress` events and shows "Reading your document: 40%".
  Client-local: nothing is added to any trip. The chat bundle was rebuilt with `npm run lint`, `npm test`,
  `npm run build` (the steps of `scripts/build-chat.sh`; `npm ci` was replaced by the lockfile-identical
  `node_modules` of the main checkout to save disk).

Not measured: the wall time of a 16,000-token document through the chat on a GPU provider.

### 3. Prefix reuse for follow-ups: decision note

**What it is.** `prefix_cache=True` (SPEC 9.4b): the client keeps the plaintext KV state of a finished request in
its own RAM and the next request that starts with the same tokens runs only its new tokens. The default is
unchanged (`"auto"`: on only where the output layer runs in the client's process; off with the encrypted output
layer, which is the product default). `pgw chat --prefix-cache` existed; `pgw sdk serve --prefix-cache
auto|on|off` (`PGW_SERVE_PREFIX_CACHE`) is new, default `auto`.

**Does it work with the long-prompt settings?** Yes, tested: `tests/sdk/test_long_context_followup.py` runs three
turns on a prompt longer than the whole mask stock with `PGW_PROMPT_STREAM=1` and `PGW_PROMPT_LANE=1`. With reuse
the second and third turn's prompt pass has exactly `prompt_tokens - cached_tokens` rows (also when the new part
is itself chunked and streamed); tokens and log-probabilities equal the no-reuse client's on every turn; no check
fails.

**Gain, measured locally** (that test: tiny model, 96-slot stock, CPU provider on the same 4 vCPUs): turn 2
(more than 32 new tokens on a prompt of about 170) 5.99 s -> 2.28 s; turn 3 (a short follow-up, the conversation
then just under 256 tokens) 4.31 s -> 0.17 s. One run each; the time is mostly mask production.
**Projected at 7B** (not measured): a follow-up on a 4,000-token document re-runs 4,000 rows today (165-215 s and
4,000 masks, 25 GB of mask stock); with reuse about 30 rows, so seconds and 30 masks. This is the largest
single gain available for document chat.

**What the provider learns with it on.** No content: every row is still masked with a fresh single-use mask, and
masks, keys and plaintext never leave the client. What changes is one row count: a continued request's prompt
pass has `P - m` rows instead of `P`. From that the provider can tell (1) that this request continued an earlier
one, per request and without arithmetic; (2) how many tokens were new; (3) roughly the full context length
anyway, from the client's per-token turnaround during decode.

**Does it already learn the same from lengths and timing?** Mostly, not entirely. Today a chat re-sends its
history, so the provider sees `P(n+1) = P(n) + answer(n) + new message` and can link turns by arithmetic; with one
conversation per key at a time (the chat endpoint) that linking is already near certain, and the new-message
length follows from the same subtraction. What is new is certainty under concurrency (many conversations on one
key) and, with `prefix_cache_scope="client"` only, that two users share a beginning. The full analysis is
`research/reviews/prefix-cache.md`; padding the reused rows was examined there and neither hides the reuse nor
keeps the gain.

**State, bounds, invalidation.** Provider: holds nothing; it has no KV state and no notion of a prefix, so there
is nothing to invalidate on its side. Client: RAM only, never on disk, per model runtime; bounded by
`prefix_cache_mb` (1024 MiB, least recently used wiped first), an entry count and `prefix_cache_ttl_s` (600 s);
every eviction zeroes the tensors and the token array; all entries are wiped on an integrity failure, a noise
alarm, a model reload or stop; scopes are per OpenAI `user`. One finding for long contexts: a request whose KV
state exceeds the budget is not kept at all, and at 7B the state is 115 KB per token, so the default budget holds
one conversation of at most about 9,300 tokens (two of 4,000). `PGW_PREFIX_CACHE_MB` and
`PGW_PREFIX_CACHE_TTL_S` (new, client-local memory settings) let an endpoint size it; nothing was changed in the
defaults.

**Recommendation.** Turn it on for the chat endpoint (`--prefix-cache on`, user scope), with
`PGW_PREFIX_CACHE_MB` sized to the documents expected, and say so on the chat's privacy panel (it already names
the signal when reuse is on). Keep the library default as it is. Reason: on a single-conversation endpoint the
provider already links turns from lengths, so the added signal is small, and the gain is two orders of magnitude
on follow-ups. Keep it off where one key carries many unrelated users' conversations and unlinkability between a
user's requests matters more than follow-up latency.

### What needs a run on AWS (nothing below was measured there)

Same jobs as above; every `PGW_*` variable given with `--var` reaches the client.

1. Decode at long context, new kernel: `--var NAME=lc-dec --var PGW_PROMPT_LANE=1 --var PGW_PROMPT_STREAM=1 --var
   PGW_DECODE_PROFILE=1 --var EXTRA="--opt mask_admission=overcommit"` at `PROMPT_TOKENS=4000` and `16000`;
   compare tok/s after the prompt with the earlier 10 tok/s. Then the same with `--var PGW_ATTN_THREADS=4`
   (the old thread count), `8` and `16`, to see where the mask factory's cores start to cost more than the
   attention gains (the split itself is automatic; 4 threads is the old kernel's count at 7B).
2. Follow-ups with reuse at 7B: `benchmarks/sdk_prefix_cache_bench.py` against the GPU provider with a
   4,000-token first turn (it takes `--model tiny|0.5b` today; it needs a `--pack` of the 7B model on the client),
   or two requests by hand with `--opt prefix_cache=true` and `PGW_PREFIX_CACHE_MB=4096`; record seconds to first
   token and masks used for turn 2 with and without.
3. Chat with a 16,000-token document: `pgw sdk serve` with `PGW_PROMPT_STREAM=1`, `PGW_PROMPT_LANE=1`,
   `PGW_MASK_ADMISSION=overcommit`; check the progress line, the minutes to first token, and a follow-up with
   `PGW_SERVE_PREFIX_CACHE=on`, `PGW_PREFIX_CACHE_MB=4096`.
