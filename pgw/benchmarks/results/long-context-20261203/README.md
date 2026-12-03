# Long prompts: where the time goes, what was built, what was measured (2026-12-03)

Scope: a 7B model, a prompt of 3,999 tokens and an answer of 256, a c7i.8xlarge client (32 vCPU) beside an L40S
provider. "Measured on AWS" below means one run per configuration (no repeats, so differences of a few seconds
mean nothing). "Measured locally" means a 4-vCPU machine without a GPU. "Projected" is arithmetic from those.

## Measured on AWS (one run each)

Cold: an empty mask stock. Warm: the same request again with 5,208 slots in stock.

| configuration | wait for masks | prompt pass | first token (cold) | prompt pass (warm) | decode |
|---|---|---|---|---|---|
| before (stream channel, masks up front) | 70.8 s | 179.3 s | 258.1 s | 167.0 s | 10.8 tok/s |
| lane-sized blocks | 71.8 s | 98.6 s | 178.4 s | 89.3 s | 10.6 tok/s |
| streamed prompt masks | 10.2 s | 108.2 s | 126.4 s | 104.2 s | 10.7 tok/s |
| both | 10.2 s | 107.5 s | 125.7 s | 104.3 s | 10.6 tok/s |

Where the prompt pass went, from the client's own profile (seconds; they overlap, `hop` contains the three
before it):

| configuration | prepare | step | finish | hop | waiting for replies | blocks | lane fallbacks |
|---|---|---|---|---|---|---|---|
| before | 67.5 | 29.2 | 13.6 | 113.1 | 54.0 + 11.1 | 448 | 448 (too many rows) |
| lane-sized blocks | 43.8 | 29.2 | 16.3 | 92.4 | 3.5 + 1.5 | 1,792 | 1 |
| streamed prompt masks | 44.7 | 28.6 | 12.5 | 89.9 | 14.7 + 3.3 | 7,168 | 0 |

What the runs say:

* The lane was the large inefficiency: 54 s of waiting for replies on the stream channel fell to 3.5 s. The
  worry that a GPU provider with CUDA graphs would serve lane blocks slowly did not materialise.
* With masks streamed, the wait before the first trip fell from 71 s to 10 s. The stock grew during the pass
  (the factory made about 60 slots/s, the pass took about 37 rows/s): the pass was not held up by masks after its
  start.
* A chunked pass (256-row sub-passes) is about 15 s slower than one pass when the masks are in stock (104 s
  against 89 s): 1,793 trips instead of 113 cost about 11 s more waiting for replies, and the mask factory ran on
  11 to 12 threads for most of the pass because its pacing took the prompt's chunk reservations for the answers'
  consumption.
* After the lane, the pass is bound by the client: prepare + step + finish = 87 to 90 s of one thread's time out
  of 99 to 108 s. The provider is waited for 5 s.
* The 8,000- and 16,000-token jobs did not run: the bench refused a request larger than its stock
  (`--target-slots 5120 cannot hold the long request`). Fixed below.
* Bit-identity across these four jobs was not checked by the bench (one configuration per job). Fixed below.

## What is in the code now

On by default (answers bit-identical, every check kept; tests named in SPEC 9.4d):

1. **Lane-sized prompt blocks** whenever the lane takes them (`PGW_PROMPT_LANE=0` turns it off).
2. **Streamed prompt masks** whenever `mask_admission="overcommit"` (`PGW_PROMPT_STREAM=0` turns it off), **on
   demand**: a prompt whose masks are in stock at admission is reserved whole and runs as one pass (the 89 s
   path); only a prompt the stock does not cover runs chunked (`PGW_PROMPT_STREAM=always` chunks every long
   prompt). Provider-visible: which of the two trip patterns ran, which follows the client's stock and never the
   prompt's content.
3. **A shortfall in the middle of a streamed pass** (the factory supplies nothing for
   `PGW_PROMPT_STREAM_WAIT_S`, 300 s) ends the request with "the prompt pass ran out of masks: ..."; nothing of
   that chunk is sent, the reserved masks are burned, nothing of the request is reused, and the next request
   gives the reference answer (`tests/sdk/test_prompt_stream.py`).
4. **The mask factory during a streamed pass**: not held back while the stock is smaller than the prompt rows
   still to reserve; all of it while a chunk actually waits; the usual pacing once the stock covers the rest.
   The prompt's chunk reservations no longer count as the answers' consumption. Also fixed: the controller's
   decode thread budget was overwritten by a session's slot cap (the `full:4264` in the timelines).
5. **Client work of a prompt block on more threads** (client-local, nothing sent changes):
   * the block's `W r` chunks are read, authenticated and decoded side by side (`PGW_MASK_READ_THREADS`,
     default a quarter of the CPUs, 2 to 6). This read was single-threaded and about 42 % of prepare in the local
     profile;
   * the prime-field check of a block runs over column ranges on the native pool (`PGW_PROMPT_CHECK_SPLIT`,
     default 4). It was the one single-threaded kernel of finish.
   What prepare and finish do per block, for the record: prepare = take the block's masks (derive `r` from the
   seed, natively threaded; read and decrypt `W r` from the stock, was one thread), quantize + mask + pack
   (native pool), copy the payload, wipe. Finish = prime-field check (was one thread), unmask + range check +
   rescale (native pool), wipe. All of it runs on the model's one plaintext thread, block after block.
6. **The bench** (`deploy/aws/he_masks_bench.py`): `cold.digest`, `long_warm.digest` and `identity.digests` hold
   SHA-256 digests of the prompt text and of the answer's tokens and log-probabilities, so separate jobs can be
   compared; the warm long request records its prompt pass too; a stock smaller than the request is accepted
   when the prompt is streamed.

## Measured locally

* Transport, stub provider at 7B shapes (`wire_7b_2048rows.json`): 2,048 rows per trip, 420 MB/s on the stream
  channel against 1,205 MB/s on the lane (2.9x); 1,536 rows: 424 against 1,027 MB/s.
* `W r` read of 128 rows x 37,888 values from an encrypted segment file: 14.4 ms on one thread, 7.9 ms on two,
  9.0 ms on three (1.6 to 1.8x on a machine with 4 vCPUs that the bench shares with everything else).
* The whole local prompt pass (512 rows, 2 layers) did not get measurably faster on this machine: its 4 vCPUs are
  already taken by the native pool, and run-to-run noise is larger than the expected gain.

## Projected (not measured)

* Side-by-side reads: the read is about 18 s of the 44 s prepare at 3,999 rows (24.8 GB at about 1.3 GB/s on one
  thread). On 4 to 6 threads that would be 4 to 6 s: prepare about 31 s, the pass about 85 s instead of 99 s.
* Split check: a few seconds off the 13 to 16 s finish.
* On demand + factory pacing: a cold 4,000-token request should keep its 10 s wait and lose part of the 15 s the
  chunked pass cost; a warm one should run in about 89 s as with the lane alone.
* 8,000 and 16,000 tokens: about 25 ms of client time per prompt row for the pass, plus attention growing with
  the square of the length (the `step` part, 29 s at 4,000): roughly 3.5 to 4 minutes at 8,000 on this client.

## The AWS runs to make next

One job per line, same client and provider; compare `identity.digests` across jobs (they must be equal),
`cold.phases`, `cold.prompt_pass.profile.last` and `long_warm.prompt_pass`.

    python3 deploy/aws/awsrun.py job c1 deploy/aws/jobs/hemasks.sh --var PEER=<peer> \
        --var MODEL=qwen2.5-7b-instruct --var SCHEMES=plain --var EXTRA="--opt mask_admission=overcommit" \
        --var NAME=lc2-default
    ... --var NAME=lc2-serial --var PGW_MASK_READ_THREADS=0 --var PGW_PROMPT_CHECK_SPLIT=0     # A/B of item 5
    ... --var NAME=lc2-always --var PGW_PROMPT_STREAM=always                                   # chunked when warm
    ... --var NAME=lc2-off --var PGW_PROMPT_STREAM=0 --var PGW_PROMPT_LANE=0                   # the old path
    ... --var NAME=lc2-8k --var PROMPT_TOKENS=8000 --var TARGET_SLOTS=5120
    ... --var NAME=lc2-16k --var PROMPT_TOKENS=16000 --var TARGET_SLOTS=5120 --var TIMEOUT=5400
    ... --var NAME=lc2-prefetch --var PGW_PROMPT_PREFETCH=1    # existing switch: the next linear's first rows
                                                               # are read while the float step runs

`lc2-default` against `lc2-serial` is the measurement of item 5; `lc2-default` cold against the earlier `stream`
job is the measurement of items 2 and 4.

## Ideas tested and parked

* **Finish on a second thread while the next block is prepared.** The blocks of a trip are independent and
  finish is thread-safe for the native trip path, but the native pool serves one caller at a time (a second
  caller runs on its own thread alone), so two overlapping kernels would not both be fast. Needs a pool that
  shares its workers first. No security question; a GPU-side client is needed to measure it.
* **Larger chunks for the streamed pass** (512 or 1,024 rows): fewer trips (the 11 s above), a longer first
  wait (8 or 16 s instead of 4 s). `PGW_PREFILL_CHUNK_ROWS` sets it; not measured.
* **Prefix reuse on by default**: exists as `prefix_cache=True`. The provider then learns per request whether a
  prefix was reused. Another agent is on it; it needs a decision, not code.
* **Cheaper prompt tokens**: every prompt row needs every linear to build the KV cache; only the LM head is
  skippable for non-final rows, and it already is. No safe saving found.
* **Seed-derived masks**: `r` is already seed-derived; the stored 6.2 MB per token is `W8 . r`, which needs the
  weights. Shared, low-rank or structured masks would be cheaper and leak
  (`research/reviews/structured-masks-leakage.md`). Not built; it would be a new assumption.
* **Compression of the traffic**: the masked rows are uniformly random to anyone without the masks. Nothing to
  gain.
* **Decode at long context** (10.7 tok/s at 4,000 against 18.5 on short prompts): the client's attention reads
  the whole KV cache per token. Another agent is on it.
* **Chat**: `client.status()` now has `mask_stock.prompt_stream`; when it is true the stock's size is no limit on
  a document, only on what starts at once. The chat's room estimate still uses the stock (another agent's area).

Not run here: `tests/docs/test_numbers.py` needs research logs that are not in this worktree (19 cases fail for
that reason with or without these changes).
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

## Third round on AWS: the defaults as merged (one run each, 2026-12-03)

Same client (c7i.8xlarge) and provider (L40S), 7B, 256 answer tokens, lane blocks and the streamed prompt pass on by
default, mask stock capped at 5,120 slots, started empty. Raw results: `aws/lc2-*.json`; the earlier rounds:
`aws/lc-*.json`.

| prompt tokens | first token, cold | prompt pass, cold | prompt pass, second request | decode after | short answer after |
|---|---|---|---|---|---|
| 3,999 | 124.5 s | 106.2 s | 93.0 s (masks in stock, one pass) | 11.7 tok/s | 15.6 tok/s |
| 7,993 | 260.1 s | 243.3 s | 229.7 s | 9.3 tok/s | 16.8 tok/s |
| 15,833 | 652.0 s | 633.8 s | 778.3 s | 6.6 tok/s | 8.7 tok/s |

* **Identity across runs**: the 3,999-token request with both settings off (`lc2-off`) and with the defaults
  (`lc2-default`) gave the same answer-token digest and the same log-probability digest.
* **Decode** after the long prompt: 10.7 -> 11.7 tok/s at 4,000, 7.8 -> 9.3 at 8,000, 5.3 -> 6.6 at 16,000 (the
  attention threads of the second pass).
* **What bounds a prompt larger than the stock**: mask production beside the pass. The pass moved 25-33 rows/s
  while the factory, sharing the CPU with it, reported 32-38 slots/s (62-75 when nothing else runs). The second
  16,000-token request was slower than the first (778 s against 634 s; 406 s of it in `prepare`, which includes
  waiting for masks). A stock that already holds the prompt avoids this (the 4,000 case: 93 s).
* **What grows faster than the prompt**: the client's attention during the pass (`step`): 28 s at 4,000, 88 s at
  8,000, 296 s at 16,000.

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

## Fourth round: the client's float work in the prompt pass, masks beside a streamed pass

Nothing here was measured on AWS. Nothing here changes what the provider sees by default: the float work is the
client's own, its results are bit-identical (same answer tokens in every run below), every check stays where it
was, no mask is used twice, and the 8 ms `spec_pass_gap_ms` floor is untouched. **One switch does change what a
provider could observe and is therefore off unless asked for**: with provider-assisted masks (`pks-v3`) the timing
of mask-generation traffic would follow the prompt pass if the factory followed it, so the factory follows a
streamed pass by default only when it makes plain masks (no traffic); `PGW_MASK_YIELD_PROMPT_FOLLOW=1` opts a
provider-assisted factory in, `=0` turns it off everywhere.

### What the third-round runs say (read again from `aws/lc2-*.json`)

* `step` fits `3 n + n^2` seconds (n = prompt in thousands of tokens): 28 / 88 / 296 s at 4,000 / 8,000 / 16,000.
  The linear part (3 ms a row over 28 layers) is SiLU, norms and adds: `float_silu_mul` ran on one thread for
  several rows. The quadratic part (16 / 64 / 256 s) is attention over the earlier rows, on 8 threads
  (`min(cpus, 8)`), and it is bound by memory, not arithmetic: each row streamed every KV head's whole prefix.
* The streamed pass was **not** mask-bound after its first 10 seconds. At 16,000 tokens cold, reservations waited
  only in the first 10 s and the stock rose from then on. The factory made 3,320-3,456 slots a minute (55-58/s on
  its 12 threads) beside the pass, against 62-75/s alone: it does not halve. The 32-38 slots/s reported earlier
  are averages over a window in which the stock sat at its cap (from 221 s) or the factory was slowed for the
  answer. The pass's own rate (2,040, then 1,536, then 1,024 rows a minute as the context grows) is the client's
  work per row: `prepare` 11 ms, `finish` 2.5 ms, `step` 3 + 2 n ms, waits about 5 ms.
* So the bound of a long prompt is the client's serial work per row, and after this round its largest part is
  `prepare` (88 s at 8,000), not masks.
* The second 16,000-token request (778 s, `prepare` 406 s) did not wait for masks either: the stock never fell
  below about 3,992 slots and no reservation waited. About 55 s of the 144 s it lost fell in the first 4,100 rows,
  whose masks were made before the request, 78 s by row 8,200. Unconfirmed reading: those masks were read from the
  disk and not from memory (31.7 GB of stock, about 11 GB of model files and the processes on 64 GB). The 8,000
  second request shows no such loss. The new `io` record (below) settles it in one run.
* Factory at full rate against one thread beside the pass (the `prefill` modes of the timelines): `step` about
  11% slower, `prepare` about 3%, at 8,000. The operating system already gives the factory the cores the pass
  leaves idle during a hop, so a fixed core split has little left to win; the factory now gets told when the
  pass does not need it at full rate instead.
* What a slot does between production and use: written encrypted to the stock, read back, decrypted and
  unpacked. When the file is in memory that is about 1.35 GB/s a thread, about 1 ms a row on 6 read threads, a
  tenth of `prepare`. A direct path from the factory to the pass was not built: it would save at most that.

### What was built

1. **Attention of a prompt block in row blocks** (`pgw_fast`, native float path, AVX-512): 8 rows at a time per
   KV head, keys in tiles of 16 and values in tiles of 256, so a tile of the context is read once for 8 rows.
   Summation order per row unchanged, bit-identical to the old kernel (tested against it).
   `PGW_ATTN_ROWBLOCK=0` turns it off.
2. **Threads for it**: half the CPUs, at most 16, when the block's work is at least 32 times the smallest unit
   (16 on the 32-vCPU client; it was 8). `PGW_ATTN_PROMPT_THREADS` sets it; a `PGW_POOL_CPUS` list caps it.
3. **SiLU, norm and add of several rows** run in row ranges on the pool (`PGW_FLOAT_ROW_PAR=0` turns it off).
4. **The factory follows a streamed pass** (plain masks only by default, see above): it runs at full rate until
   the stock leads the pass by two chunks plus the pass's measured demand, then on fewer threads, and at full rate
   again when the lead shrinks. `prompt_stream_wait_s` reports any second the pass waited for it.
5. **Records for the next run**: `cold.io` and `long_warm.io` (bytes the client process read from storage,
   seconds and bytes of its mask reads, lowest `MemAvailable`, highest `Dirty`), `prompt_pass.prompt_stream_wait_s`
   and `prompt_stream_waits`, the thread count and the switches in force.

### Measured locally (4 vCPUs, 7B shapes, CPU only)

Attention kernel alone, 256 rows after a context, median ms, old -> new (all bit-identical):

| context | 1 thread | 4 threads |
|---|---|---|
| 4,000 | 590 -> 432 (x1.37) | 171 -> 111 (x1.55) |
| 8,000 | 1,282 -> 781 (x1.64) | 274 -> 200 (x1.37) |
| 16,000 | 3,059 -> 1,731 (x1.77) | 602 -> 482 (x1.25) |

One prompt block of 256 rows through 2 layers with a stub provider (`step` per block, median of 5; same first
tokens old and new in every pair):

| context | `step` old | `step` new | whole block old -> new |
|---|---|---|---|
| 0 | 79 ms | 35 ms | 432 -> 379 ms |
| 4,000 | 389 ms | 225 ms | 797 -> 536 ms |
| 8,000 | 704 ms | 533 ms | 1,142 -> 930 ms |
| 16,000 | 1,270 ms | 1,112 ms | 1,616 -> 1,477 ms |

The gain shrinks with the context on this machine: 4 threads already fill its memory bandwidth at 16,000.

### Projected for the 32-vCPU client (not measured)

From the fit above, with the local ratios (linear part x2 to x2.5; attention x1.25 to x1.55 from row blocks, and
up to x2 more from 16 threads if the cores are free and memory bandwidth allows):

| prompt tokens | `step` measured (round 3) | `step` projected | prompt pass measured | prompt pass projected |
|---|---|---|---|---|
| 4,000 | 28 s | 9-18 s | 106 s | 87-96 s |
| 8,000 | 88 s | 31-61 s | 243 s | 186-216 s |
| 16,000 | 296 s | 102-229 s | 634 s | 440-567 s |

The low ends need the 16 threads to scale; the local machine cannot show that. The follow rule should move
`step` a few percent more (less factory beside the pass) and is not in the table.

### Not built

Preparing several blocks side by side (`prepare`, serial on the plaintext thread: locally, per 256 rows and 2
layers, quantize, mask and pack 120 ms, mask read 77, wipes 25, mask derivation 14, joins and copies 24). It
is the largest remaining part; it touches the order in which masks are taken and noise is drawn, so it was left
for a round with an AWS run behind it.

### The AWS run to make (8,000 tokens)

    python3 deploy/aws/awsrun.py job c1 deploy/aws/jobs/hemasks.sh --var PEER=<peer> \
        --var MODEL=qwen2.5-7b-instruct --var SCHEMES=plain --var EXTRA="--opt mask_admission=overcommit" \
        --var PROMPT_TOKENS=8000 --var TARGET_SLOTS=5120 --var NAME=lc3-8k

Compare with `aws/lc2-8k.json`: `identity.digests` must be equal; `cold.prompt_pass.profile.last` (`step_ms` was
88 s, `prepare_ms` 88 s); first token (260.1 s); `cold.prompt_pass.prompt_stream_wait_s`; `cold.io` and
`long_warm.io` (`storage_read_mb` near zero means the masks came from memory). If a second run is affordable, the
same line with the old behaviour, for an A/B on the same day:

    ... --var NAME=lc3-8k-old --var PGW_ATTN_ROWBLOCK=0 --var PGW_ATTN_PROMPT_THREADS=8 \
        --var PGW_FLOAT_ROW_PAR=0 --var PGW_MASK_YIELD_PROMPT_FOLLOW=0

## Fourth round confirmed on AWS (one run, 2026-12-03)

`aws/lc3-8k.json`: 7,993 prompt tokens + 256, a fresh c7i.8xlarge client, the same L40S provider, stock capped at
5,120 slots and started empty, the fourth round's defaults.

| | third round (`lc2-8k`) | fourth round (`lc3-8k`) |
|---|---|---|
| first token, cold | 260.1 s | 241.7 s |
| prompt pass, cold / second request | 243.3 / 229.7 s | 223.4 / 218.7 s |
| `step` (client attention) in the cold pass | 88.3 s | 65.8 s |
| `prepare` in the cold pass | 88.3 s | 90.8 s |
| decode after the prompt | 9.3 tok/s | 8.8 tok/s |
| short answer afterwards | 16.8 tok/s | 17.6 tok/s |

The answer-token and log-probability digests equal those of `lc2-8k`. The gain is smaller than projected (186-216 s
for the pass): `step` fell by a quarter, not by half or more, and `prepare` (serial, 91 s, of which 41 s reading
42 GB of masks back from the stock) is now the largest part of the pass.
