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
