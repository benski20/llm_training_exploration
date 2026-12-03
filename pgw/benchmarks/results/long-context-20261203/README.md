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
* **Product**: the chat document limit stays 4,000 tokens per message (`--chat-document-tokens`); with the mask
  stream on, the chat's room estimate still counts the stock as the limit (not changed). A progress display for the
  prompt pass needs the chat UI bundle rebuilt; not done.
