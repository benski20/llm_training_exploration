# Unreviewed design: needs a cryptographer before it ships

# Remote weight source for the browser client (`ndm`: no-download masks)

Design and argument: [`docs/research/no-download-masks.md`](../../docs/research/no-download-masks.md). This file
is the interface (what the page calls, what the provider serves, what the export writes) and what was measured
with the real implementation. Experiment only: off unless `PGW_BROWSER_NDM=1`, behind an explicit choice in the
page, the full download stays the default.

Marks: **M** measured here (4 shared vCPUs with AVX-512, 15 GB of memory, no GPU, provider and client on one
machine), **G** measured on one L40S (48 GB, 36 GB free; torch 2.15 with CUDA) with `speed/ndm_gpu_bench.py`
on the real 0.5B pack (4 decoder layers, and the whole model), **A** arithmetic from the public shapes and M or G figures
(`speed/ndm_sizes.py` prints it), **E** estimate with stated inputs.

## 0. Result

* **Exact (M).** A client that holds no weight matrix, no embedding table and no LM head produces the same
  tokens as the native reference on the real Qwen2.5-0.5B pack (8 greedy tokens, first logits bit-identical):
  all 96 linears, the head and the embedding lookup are the provider's. Natively (`speed/ndm_driver.py`) and
  in headless Chromium with the page (`tools/run_thin.js --provider`).
* **Refused before use (M, real pack).** One flipped bit in a mask reply, in a check-value reply, in a
  linear's online reply, in an embedding lookup's reply, in a hint file; mask products, check values and an
  online reply computed with other weights (one int8 entry changed by one).
* **The same with the GPU provider's code (M, on CPU torch).** `speed/ndm_driver.py` against a provider started
  with `PGW_BROWSER_NDM_DEVICE=torch-cpu` (`mix`, 3 GB pinned): the 8 tokens equal the native reference, the
  first logits are bit-identical, and the eight tampered runs are refused as above.
* **Nothing fetched before the first message (M, off by default).** With `?hints=demand` the page is ready
  after 7.4 MB (tokenizer and small tables) and fetches hint parts, check values and masks when a message
  needs them, each checked against the pinned hashes; mask rows go up with 3 bytes per value instead of 7.
  Same tokens, same first logits; ten tampered runs refused. The first message still moves 363 MB down and
  115 MB up at 0.5B: the hints are fetched later, not avoided. Section 12.
* **The provider's cost decides whether this is usable, and here it is not (M).** One group of 50 token
  positions costs 945 CPU-seconds (269 s on 4 cores) when the key-switch operand is not held in memory, and
  about 28 CPU-seconds when it is. Holding it takes 31 GB for the masks and 13 GB for the check values at 0.5B.
  Section 6.
* **On one GPU the whole 0.5B model is 20 s per group with nothing held (G)**, 0.40 s per position, against
  269 s on the four cores; 5.4 s per group (0.11 s per position) with 23 GB of the 29 GB of mask operands
  pinned in device memory, and about 1 s with all of them (A). Check values of a session: 10 to 12.5 s. Same
  replies, bit for bit; off unless `PGW_BROWSER_NDM_DEVICE=cuda`. Section 6a.

## 1. Decisions

| point | decision |
|---|---|
| online check | Ring check over `Z_2^32`, `k = 7` secret vectors per linear, then the range check: what the core does in the full mode. `u` is uniform in `Z_2^32`; `u W8 mod 2^32` is one mask request on the transposed matrix (no digits, no prime basis: a deviation from section 5.2 of the research note, listed there). |
| LM head | A linear on `/c/stream` (`<layers>.lm_head`, the service's `masked_head`, under `manifest.head.fingerprint`), index `4L`. Its masks and check values come through `masks` / `checks` with `lin = 4L`. |
| embedding lookup | A masked one-hot product on the table written as a byte matrix (`POST /c/ndm/apply`); the token id never leaves the client in the clear. |
| channel | A route of its own, `POST /c/ndm/<op>`, `Authorization: Bearer <session token>`. Frames and routes that exist do not change. |
| hints | In the model manifest: `"hints": { "<name>": { bytes, pieces: [{ file, bytes, sha256 }] } }`, files `<fp8>-hint-<name>-<nnn>-<sha12>.bin`; names `attn`, `gate_up`, `down`, `head`, `embed` and `t_attn`, `t_gate_up`, `t_down`, `t_head`, `t_embed` (transposed matrices, for check values). Plus the key `ndm` (section 4). |
| group | 64 slots: 50 mask rows and 14 check slots; one upload secret and one reply key for all matrices of a group. Check values use the same layout (7 rows and 14 check slots). |
| cross-check | Once check values exist for a linear, every later mask pair must satisfy `u . (W r) = (u W) . r mod 2^32` for all 7 vectors, inside the source, before it is handed over. |

## 2. `web/ndm.js`

```js
import { open } from './ndm.js';
const source = await open(ctx);   // ctx = { meta, base, token, wasmUrl, hint(name) -> Promise<Uint8Array> }
```

`open` instantiates its own copy of the core's wasm (the `pgw_ndm_*` exports live in the same module), so the
source's secrets are in a memory of their own. It rejects with `Error.code = 'unavailable'` when the manifest
has no `ndm` key or the module has no source.

`lin`: index into `manifest.linears` (4 per layer: qkv, o, gate_up, down), or `4L` for the LM head.

| call | result | notes |
|---|---|---|
| `source.masks(lins, rows)` | per `lin`: `{ r: Uint32Array(rows*n), wr: Uint32Array(rows*m) }` | single-use rows, `wr = W8 r mod 2^32`. A group carries at most `ndm.group_rows` rows (50) and costs one reply key (7.1 MB up): ask for 50 at a time. All or nothing: rows of a group that failed are wiped. The lookup's own masks ride along in the same group when it is short. |
| `source.checks(lins)` | per `lin`: `{ u: Uint32Array(7*m), uw: Uint32Array(7*n) }` | once per session; runs before any waiting `masks` call. Also makes the lookup's check values. |
| `source.embed(ids)` | `Uint16Array(ids.length*hidden)` | bfloat16 rows of secret ids; verified (ring check, then every byte's range). Does not wait behind a mask group unless the lookup is out of masks. |
| `source.prepare({ embed })` | | makes lookup masks ahead. |
| `source.stats()`, `source.close()` | | bytes, requests, groups, client and provider milliseconds; `close` wipes everything. |

Errors: `Error.code` is `'integrity'` (a verification failed: nothing of that reply was returned, the source
refuses all further work), `'network'`, `'limit'` (`retry_after_s`), `'unavailable'`.

Rules the source keeps: all randomness is `crypto.getRandomValues` (a fresh 32-byte seed per group, wiped by
the module); a mask row leaves the source once; nothing of a reply is released before its checks pass; a
verdict is reached before any activation exists; the work of a lookup does not depend on the token id (every
entry of the one-hot row and every row of the returned column is touched the same way).

Memory: the page holds each hint file once and the module holds its own copy of each matrix's part: about
twice the hint download (0.5 GB at 0.5B) while the files are cached by the page.

## 3. Provider: `POST /c/ndm/<op>`

On when `PGW_BROWSER_NDM=1` (and `PGW_BROWSER_CLIENT=1`); `/c/config` then carries `"ndm": true`, and
`/c/stream` accepts the masked-head fingerprint (it needs `PGW_SERVICE_MASKED_HEAD=also`). Settings and the
operator's view: `docs/operations/browser-client.md`, "No-download masks". Code:
`src/pgw/service/browser_ndm.py` (route, token, budget), `src/pgw/service/ndm_provider.py` (computation),
`rust/pgw-ndm` (kernels, CPU), `src/pgw/service/ndm_torch.py` (the mask requests on a GPU, only with
`PGW_BROWSER_NDM_DEVICE=cuda`: the same replies bit for bit; section 6a).

Every body is `u32 LE length` + that many bytes of JSON + the binary payload. Errors are JSON
`{"error", "message"}` with 4xx (`429` with `Retry-After` for budgets). One mask computation runs at a time.

| op | header | payload | answer |
|---|---|---|---|
| `key` | `{fp, slots}` | reply key: `4096 / slots` components of 8192 coefficients, residues modulo the four key-switching primes packed at 24, 24, 30, 30 bits (110,592 bytes per component) | JSON `{"key": "<id>", "ttl_s"}`. Two keys per session; the oldest goes. |
| `masks` | `{fp, key, matrix, slots}` | bodies: `n_pad x slots` values of 56 bits, 7 bytes each | header `{"ms": {operand, gemm, keyswitch, load, total}}`, then `m_pad x slots` values of 36 bits, bit-packed |
| `masks`, short bodies | `{fp, key, matrix, slots, short}` with `0 <= short <= slots` | `n_pad x short` values of 3 bytes (feature-major), then `n_pad x (slots - short)` values of 7 bytes | as `masks`; the provider zero-extends the short values and computes the same reply (section 12) |
| `apply` | `{fp, matrix: "embed", rows}` | `rows x n_pad` uint32 (masked one-hot rows) | header `{"ms": {apply}}`, then `rows x m_pad` uint32 |
| `drop` | `{key}` | | the key is forgotten |

`matrix`: an id of `manifest.linears` (`"0.qkv"`, `"0.o"`, `"0.gate_up"`, `"0.down"`, ...), `manifest.head.linear`
(`"24.lm_head"` at 0.5B), `"embed"`, and `"t/<id>"` for the transposed matrix of any of them. `fp` is always
the model's own fingerprint.

What the provider receives: reply keys (encryptions of the group's upload secret under its reply secret),
bodies (ring-LWE samples), masked one-hot rows (uniform), lengths and timing. No mask, no key, no token id.

Budget: the stream's counters (rows per account per day and per minute, per address, in all). A mask request
is charged `PGW_BROWSER_NDM_ROW_COST` (4) budget rows per slot for a whole decoder, in proportion to the
matrix's output rows, the slots counted as at least half a group: `4 * max(slots, 32) * m_pad / decoder_rows`.
A group of 50 positions for decoder, head and lookup is about 400 budget rows at 0.5B. `apply` is charged
`rows * m_pad * n_pad / decoder_weights`; a head row on the stream half a budget row.

## 4. Manifest and hint files

`tools/export_ndm.py --pack PACK --out ASSETS --manifest ASSETS/manifest.json` (after `export_assets.py`)
writes the hint files and adds two keys; it refuses a matrix whose rows are outside the noise budget.

```json
"hints": { "attn": { "bytes": 18874368, "pieces": [{ "file": "...", "bytes": 0, "sha256": "..." }] }, "...": {} },
"ndm": { "format": "pgw-ndm/0", "slots": 64, "check_slots": 14, "checks": 7, "group_rows": 50,
         "seed_domain": "pgw/experiments/no-download-masks/v0",
         "embed": { "tokens_per_column": 9, "m": 16128, "n": 16882 },
         "matrices": { "<matrix id>": { "hint": "<name>", "off": 0, "bytes": 0, "sha256": "...",
                                        "m": 0, "n": 0, "m_pad": 0, "n_pad": 0 } } }
```

A hint file is the concatenation of the hints of its matrices; each is `m_pad / 128` blocks of `2 x 8192 x 3`
bytes (pks-v3's stored form): 384 bytes per padded output row. The page checks the pieces; the module checks
each matrix's part against `sha256` again when it is registered and keeps nothing that does not match.
Shapes are zero-padded: inputs to a multiple of 64, outputs to a multiple of 128; padded output rows must
decrypt to zero.

The embedding table is the matrix whose column `c` holds the `2 * hidden` little-endian bfloat16 bytes of
tokens `9c .. 9c + 8` one after another (close to square: 16,128 x 16,882 at 0.5B).

A hint is a deterministic function of the public weights and of seeds derived from the model fingerprint:
anyone with the pack can rerun the export and compare hashes.

| 0.5B, 64 slots (M) | MB |
|---|---|
| `attn` 18.9, `gate_up` 89.7, `down` 8.3, `head` 58.3, `embed` 6.2 | 181.3 (masks) |
| `t_attn` 16.5, `t_gate_up` 8.3, `t_down` 44.8, `t_head` 0.3, `t_embed` 6.5 | 76.4 (check values) |
| tokenizer, small tables, head row scales | 7.4 |
| **what the mode downloads** | **265.2** (full download: 637) |

Export: 656 s on 4 cores. The check-value hints would be half the size in a 32-slot layout (21 slots are
used); that needs a second layout in the client and is not built.

## 5. Core C ABI

One wasm module (and, natively, one shared library) exports both halves.

**The source** (`rust/pgw-ndm/src/client_abi.rs`; one global state; the caller only moves bytes):

```text
pgw_ndm_alloc(bytes) / pgw_ndm_free(ptr, bytes)
pgw_ndm_init(fp, fp_len, slots, check_slots) -> 0
h = pgw_ndm_matrix(id, id_len, m, n, hint, hint_len, sha256[32])    -8: not the pinned hint (not kept)
pgw_ndm_pair(h_forward, h_transposed)                                masks of h_forward are cross-checked
pgw_ndm_group_begin(seed[32])        out: the reply key; the seed is wiped
  pgw_ndm_request(h, rows)           out: bodies (rows + check_slots slots); once per matrix and group
  pgw_ndm_finish(h, reply, len)      decrypt with the pinned hint, check slots, padding rows, cross-check
  pgw_ndm_take(h, r, wr)             the verified rows, once (for a transposed matrix: u and u W)
  pgw_ndm_lookup_keep(h)             instead of take, for the lookup's two matrices
pgw_ndm_group_end()
pgw_ndm_lookup_init(h_embed, vocab, hidden, tokens_per_column)
pgw_ndm_lookup_prepare(ids, count)   out: masked one-hot rows; the mask rows are consumed here
pgw_ndm_lookup_finish(y, len, dst, dst_len)   ring check, range of every byte, then the bfloat16 rows
pgw_ndm_out_ptr() / pgw_ndm_out_len(), pgw_ndm_done_rows(h), pgw_ndm_lookup_left(), pgw_ndm_close()
```

Codes: `-1` ring check, `-2` range, `-3` shape or order of calls, `-4` no masks left, `-5` refused after an
earlier failure, `-7` check slots or cross-check, `-8` hint, `-9` a second use. After `-1`, `-2`, `-7` the
state is wiped and refuses everything.

**The core** (`core/src/ndm_core.rs`, `core/src/switch.rs`): `pgw_set_lin_source(li, 1)`,
`pgw_import_checks(li, u, uw)`, `pgw_import_masks(li, rows, r, wr)`, `pgw_masks_left_of(li)` (all with
`li = 4L` for the head), `pgw_head_remote(scale_off, wnorm)`, `pgw_head_prepare[_row]`,
`pgw_head_finish[_row]`, `pgw_pass_begin_rows(ids, n, emb, emb_len)`. The trip loop, both checks and the
single-use rule for mask rows are the full mode's.

## 6. Provider cost (the decisive part)

What a mask request is, for a matrix of `m x n` int8 and one 64-slot group:

1. **GEMM on the bodies**: `m * n * 64` multiply-adds on 56-bit values.
2. **Key switch**: per 128 output rows, a product of the *operand* with the client's reply key in transform
   form, and one inverse transform: a fixed cost per output row.
3. **The operand**: the matrix's product with the public upload ring elements, switched to the reply modulus,
   in transform form. It depends only on public data (weights and seeds), not on the request. It is
   `m * n * 4096` multiply-adds to compute and **64 KB per output row** to keep.

Measured at 0.5B (M; `speed/ndm_provider_bench.py` on layers 0-3, 50,688 output rows, and the whole model
in `speed/ndm_driver.py`):

| per 64-slot group (50 positions) | operand recomputed | operand in memory |
|---|---|---|
| 4 layers, 1 thread: operand / GEMM / key switch (core-s) | 76.7 / 1.22 / 1.38 | 0 / 1.27 / 1.32 |
| 4 layers, 4 threads, wall | 22.4 s | 0.94 s |
| CPU per output row | 1.56 ms | 0.059 ms |
| whole decoder, by rows | 475 core-s | 18 core-s |
| **decoder + head + lookup, whole model** | **945 core-s, 269 s wall on 4 cores (M, end to end)** | about 28 core-s (A from the rates above; the 44 GB do not fit this machine) |
| per token position | 18.9 core-s | about 0.57 core-s |
| positions per second and core (masks only) | 0.05 | about 1.75 |
| provider memory | 3.9 GB peak with a 1 GB operand cache (M) | 31 GB of operands for masks, 13 GB more for check values (A) |

Also M: check values for a session (all transposed matrices, 21 slots): 854 core-s, 253 s wall, operand not
held. A token's online work (97 stream trips, one lookup) on localhost: 228 ms wall, of which the provider's
int8 linears 101 ms and the lookup product 21 ms.

**What dominates: the operand, 97 % of a group when it is not held.** It is public and fixed per model, so
the question is only where it lives.

| what would cut it | effect | status |
|---|---|---|
| hold the operand in memory | 945 -> about 28 core-s per group at 0.5B. Needs 31 GB (masks) + 13 GB (check values) at 0.5B, 103 + 57 GB at 7B, 318 + 183 GB at 32B (A) | the provider has a bounded cache (`PGW_BROWSER_NDM_CACHE_MB`); with enough memory this is a setting, not new code |
| keep it on fast local disk and map it | the same work as in memory when the page cache holds it; otherwise 31 GB read per group at 0.5B | not built |
| keep the operand before the transform (48-bit coefficients, 24.6 KB per row instead of 64) | 2.6 x less memory, plus about 0.25 s of transforms per 128-row block and group on one core, about 3 x the cached cost (E) | not built |
| GPU | built (section 6a): on one L40S the whole 0.5B model is 20 s per group with nothing held and 5.4 s with 23 GB of operands in device memory (G), about 1 s with all 29 GB (A) | `PGW_BROWSER_NDM_DEVICE=cuda`, off by default |
| fewer check values | check values are once per session; their operand (13 GB at 0.5B) is the same problem again | |
| smaller groups (32 slots) | halves the hint and the operand per output row is unchanged: no help for the provider | |
| a different scheme with the same guarantee | none found that avoids a per-row public operand: it is the `a`-part of the product ciphertext, key-switched. A scheme without it sends that part with every reply (section 3a of the research note): more bytes, and weaker integrity | |

Nothing in this list is a modest change that makes a small CPU machine sufficient. With the operand in memory
the CPU provider's mask work per position (0.57 core-s at 0.5B) is still several times its online work. The GPU
provider changes the size of the problem, not its shape: section 6a.

## 6a. The provider on a GPU (`PGW_BROWSER_NDM_DEVICE=cuda`)

`src/pgw/service/ndm_torch.py`: the three kernels of a mask request (operand, GEMM on the bodies, key switch)
in PyTorch tensor operations, for mask requests and for check-value requests (the transposed matrix) alike.
Route, wire format, client, hints and every check are unchanged; the provider sees what the CPU provider sees.
The default (`PGW_BROWSER_NDM_DEVICE=cpu`) is the Rust path, and then this module is not imported.

**Bit-identical, and why no rounding can leak in.** CUDA has no integer matmul. The 56-bit factor of each
matrix product is written in 7 signed 8-bit digits; each digit plane is one float32 matmul over a stretch of
columns chosen from the weights so that `max over rows of sum |w| <= 2^17`; then every term and every partial
sum is an integer of absolute value at most `2^24`, which float32 represents, so the classical GEMM is exact
in any order, with or without FMA (TF32 is refused). The planes are recombined in int64 under masks. All the
rest (modulus switch, residues, transforms with Shoup multiplication, key-switch sums, ModDown, CRT, rounding)
is int64 with stated bounds below `2^63`. The argument with its bounds is the module's docstring and comments;
`--selfcheck` of the bench asserts each bound on the data. Tested on CPU torch against the Rust kernels
(`tests/service/test_ndm_torch.py`: replies byte for byte at 16, 32, 64 and 256 slots, padding, worst-case
weights, a real layer shape with its transposed matrix, the three strategies, and the client accepting the
result and refusing other weights), and on the L40S by the bench (`0.qkv` and `t/0.qkv` of the real pack equal
to the Rust kernels in every run, also with `--selfcheck`) (G).

**Where the operand lives** (`PGW_BROWSER_NDM_STRATEGY`):

| strategy | what it does | settings |
|---|---|---|
| `recompute` (default) | the operand of every request is computed on the GPU and dropped | none |
| `disk` | written once per model to local disk on first use (one file per matrix, named by its SHA-256, listed in `index.json`), then read for every request | `PGW_BROWSER_NDM_STORE_DIR`, `PGW_BROWSER_NDM_STORE_GB` |
| `mix` | operands of forward matrices are pinned in device memory, first come, up to `PGW_BROWSER_NDM_VRAM_MB`; the rest (and all check values, which are once per session) comes from disk when a directory is set, else is recomputed | `PGW_BROWSER_NDM_VRAM_MB`, optionally the directory |

An operand is a function of public data only. A damaged file gives a reply that fails the client's check slots
like any wrong reply, so the store is not trusted for integrity (`OperandStore.verify` re-hashes a file).

Measured on the L40S (G), one 64-slot group (50 positions). Whole model: every decoder linear, the head and
the lookup table, 472,192 mask rows and their transposed matrices. CPU columns from section 6.

| whole 0.5B model | CPU, 4 threads (M) | GPU `recompute` | GPU `mix`, `PGW_BROWSER_NDM_VRAM_MB=24000` |
|---|---|---|---|
| one group of 50 positions, wall | 269 s (945 core-s) | **20.0 s** | **5.41 s** |
| of which operand / key switch / GEMM / wire | 97 % operand | 18.9 / 0.68 / 0.12 / 0.23 s | 4.31 (the 19 % of rows not pinned) / 0.68 / 0.115 / 0.21 s |
| per position | 5.4 s wall, 18.9 core-s | 0.40 s | 0.108 s |
| check values per session | 253 s wall | 12.5 s (operand 9.5, loading the matrices 2.3) | 10.2 s (not pinned) |
| one-off preparation | | none | 32.4 s: 23.3 GB pinned (381,696 of 472,192 rows) |
| device memory peak, allocated / reserved | | 6.0 / 8.9 GB | 29.4 / 34.0 GB |

All mask operands pinned (28.8 GB; it did not fit next to the served models on this card): about 1.0 s per
group, 0.02 s per position (A: the 5.41 s less its operand).

| 4 decoder layers (50,688 mask rows) | CPU, 4 threads (M) | GPU `recompute` | GPU `mix`, all pinned (3.09 GB) | GPU `disk` |
|---|---|---|---|---|
| per group, wall | 22.4 s cold, 0.94 s held | 2.03 s | 0.118 s | 1.83 s |
| operand / read | 76.7 core-s | 1.91 s | 0 | 1.70 s read (about 1.8 GB/s) |
| GEMM / key switch / wire | 1.27 / 1.32 core-s | 0.013 / 0.076 / 0.017 s | 0.013 / 0.077 / 0.017 s | |
| per output row | 0.44 ms wall, 1.56 ms core | 0.040 ms | 0.0023 ms | 0.036 ms |
| one-off preparation | | none | 3.4 s (pinning) | 14.3 s (operand 3.1, write 10.9; 4.94 GB) |
| check values, these layers | | 1.46 s | 1.30 s (not pinned) | 1.12 s |

Reading: with nothing held the GPU is 13 times faster than the four cores (wall) and 47 times per
core-second; with 24 GB pinned, 50 times (wall). `disk` on this machine's volume is no faster than recomputing
(the read is the cost: 64 KB per row at 1.8 GB/s), so it only pays on storage several times faster. The
operand is 94 % of a recomputed group, and its float matmul is about 5 % of that (A: `2.2 x 10^13`
multiply-adds per group at an assumed `2.5 x 10^13` per second); the rest is elementwise int64, mostly the two
forward transforms per row and prime pair (about `3.4 x 10^9` butterflies per second). With the operand
pinned, the key switch is two thirds.

**Several visitors.** The operand does not depend on the request, so requests of different sessions for the
same matrix are answered with one pass over it (`TorchNdmProvider.masks_batch`: one operand, one GEMM, a key
switch each; the same bytes as alone). The route does this (`browser_ndm.py`): a page asks for its matrices
one after the other, so the route holds a request for at most `PGW_BROWSER_NDM_BATCH_WAIT_MS` (500) while
another session that just asked for an earlier matrix of the model can still arrive at this one, and not at
all otherwise; at most `PGW_BROWSER_NDM_BATCH_MAX` (8) requests per pass, one per session, oldest first; each
request is validated and charged before it waits, as alone. A lone visitor is never held. The route's part is
tested on CPU torch (`test_browser_ndm.py`); the passes themselves are measured on the L40S with the bench's
`--concurrent N` (G, whole 0.5B model):

| N visitors' groups per pass | `recompute`, N = 4 | `recompute`, N = 8 | `mix` 24,000 MB, N = 4 |
|---|---|---|---|
| one pass | 23.4 s (operand 18.9, key switch 2.69, wire 1.19, GEMM 0.18) | 27.6 s (18.9 / 5.30 / 2.11 / 0.37) | 8.85 s (operand 4.31, key switch 2.71, wire 1.21) |
| per group / per position | 5.86 s / 0.117 s | **3.44 s / 0.069 s** | **2.21 s / 0.044 s** |
| device memory peak | 5.5 GB | 5.9 GB | 28.8 GB |

So a pass is about `19 + 1.08 N` seconds with nothing held: the operand once, and per group 0.67 s of key
switch and 0.3 s of wire work (unpacking bodies and packing replies, then done by the Rust library on one
core; both are tensor operations on the device since, not measured again).

Not measured: 7B, 32B; several visitors through the route on a GPU (the bench calls the provider directly).

## 7. Bytes, trips, client (0.5B, M unless marked)

| | |
|---|---|
| trips per token | 97 on the stream (96 linears + head) + 1 lookup; masks: 98 requests and one key per 50 positions, never on a token's path when made ahead |
| online, per token | 0.81 MB up, 1.90 MB down |
| masks, per position | 2.07 MB up (of which the reply key 0.14), 2.72 MB down |
| one group of 50 positions | 96 MB up, 136 MB down |
| check values, once per session | 69 MB up, 19 MB down |
| a prompt of 15 rows | 11.9 MB up online, plus its 15 positions of masks |
| client CPU, native | masks 88 ms per position; online 20 ms per token (lookup 1 ms of it); check values 4.7 s once |
| client in the page (wasm, headless Chromium) | section 8 |

## 8. The page with the real source (M)

`node tools/run_thin.js --provider http://127.0.0.1:18642/c/ --assets ASSETS --ref REF.json`: the page of
`web/`, served by the provider, in headless Chromium, "No model download" chosen at sign-up; provider and
browser share the 4 vCPUs.

Result: **9 of 9 checks pass.** The provider offers both modes and the full download stays the default; the
page states the mode's download and that it is not reviewed; it becomes ready without any model file; it
downloads 265,142,587 bytes (tokenizer, small tables, head scales, hint files) and no weights; every linear
and the head are remote (97 round trips per token); **prompt ids, the 8 tokens and the first logits equal the
native reference** ("The sea is vast and blue, a"); mask rows used = prompt rows + tokens - 1 for the layers
(22) and one head row per token (8); no mask row dropped; no CSP violation or console error.

| the page, wasm, one prompt of 15 rows and 8 tokens | |
|---|---|
| ready after sign-up | 258 s: files 0.5 s, check values 258 s (the provider computes their operand) |
| wait for the first mask group (50 positions, operand recomputed) | 274 s |
| first token after sending | 276 s |
| the 8 tokens once masks are there | 12 s: 0.59 tokens/s (native harness: 0.228 s per token), browser and provider on the same 4 vCPUs |
| wasm memory | 356 MB |
| per token on the stream | 0.74 MB up, 1.84 MB down |

Both waits are the provider recomputing the key-switch operand (section 6); with the operand in memory they
are seconds, which needs the memory of section 6.

## 9. Extrapolation to larger models (A, nothing run)

`speed/ndm_sizes.py`, from the public shapes and the rates measured at 0.5B on this machine's CPU.

| 64 slots per group | 0.5B | 7B | 32B (64 layers, hidden 5120, intermediate 27648) |
|---|---|---|---|
| int8 decoder weights | 0.36 GB | 6.5 GB | 31.2 GB |
| hint download: masks + check values | 0.18 + 0.08 = 0.26 GB | 0.61 + 0.33 = 0.94 GB | 1.86 + 1.07 = 2.93 GB |
| bytes per position, masks, up / down | 1.9 / 2.7 MB | 7.9 / 9.1 MB | 25.2 / 27.9 MB |
| bytes per token, online, up / down | 0.8 / 1.9 MB | 3.5 / 6.3 MB | 11.2 / 19.4 MB |
| one group of 50 positions, up / down | 96 / 136 MB | 395 / 455 MB | 1.26 / 1.40 GB |
| check values per session, up / down | 77 / 19 MB | 239 / 82 MB | 720 / 264 MB |
| operand to hold: masks / check values | 31 / 13 GB | 103 / 57 GB | 318 / 183 GB |
| provider per position, operand recomputed | 19 core-s | 204 core-s | 837 core-s |
| provider per position, operand in memory | 0.57 core-s | 4.3 core-s | 16.8 core-s |
| client per position for masks, native | 0.09 s | 0.32 s | 1.0 s |
| trips per token (stream + lookup) | 97 + 1 | 113 + 1 | 257 + 1 |
| tokens/s at RTT 5 ms, fast line, masks made ahead: trips only (upper bound) | 2.0 | 1.75 | 0.78 |
| the same at RTT 20 ms | 0.51 | 0.44 | 0.19 |
| with this machine's CPU provider computing the online linears (0.23 / 2.4 / 10 s per token), RTT 5 / 20 ms | 1.4 / 0.46 | 0.33 / 0.21 | 0.09 / 0.07 |

The torch provider on a GPU (A: `gpu_provider_ARITHMETIC` of `speed/ndm_sizes.py`; rates G on the whole 0.5B
model, the float matmul rate of `2.5 x 10^13` multiply-adds per second is an assumption; nothing run at 7B or
32B). "48 GB card": 30 GB for pinned operands (12 GB live models, 6 GB working set); "80 GB card": 62 GB.

| one group of 50 positions, GPU | 0.5B | 7B | 32B |
|---|---|---|---|
| mask operands | 28.8 GB | 96.3 GB | 295.8 GB |
| float multiply-adds of the operand (7 digit planes) | `2.2 x 10^13` | `2.3 x 10^14` | `9.6 x 10^14` |
| `recompute`: per group / per position | 20 s / 0.40 s (G) | 73 s / 1.5 s | 234 s / 4.7 s |
| all pinned (if it fitted): per group / per position | 1.0 s / 0.02 s | 3.4 s / 0.07 s | 10.6 s / 0.21 s |
| `mix`, 48 GB card: pinned share, per position | 100 %, 0.02 s | 31 %, 1.0 s | 10 %, 4.2 s |
| `mix`, 80 GB card: pinned share, per position | 100 %, 0.02 s | 64 %, 0.57 s | 21 %, 3.7 s |
| the same with 8 visitors' groups per operand pass, 48 / 80 GB card, per position | 0.069 s with nothing pinned (G) | 0.17 / 0.11 s | 0.65 / 0.59 s |
| check values per session, not pinned | 10 to 12.5 s (G) | 44 s | 151 s |

Reading for 32B: the trips alone allow 0.2 to 0.8 tokens per second; each position moves 36 MB up and 47 MB
down in total (a 1 Gbit/s line carries about 2.6 positions per second down), costs the client a second of
CPU, and costs the provider 17 core-seconds with half a terabyte of operands in memory. On a 32-core provider
with that memory: about 2 positions per second of mask making in all (A). One GPU recomputing everything is at
0.2 positions per second at 32B (A): there it lives on one operand pass shared by several visitors (built,
section 6a) and would need a faster transform kernel (not built) for a visitor who is alone.

## 10. Commands

```bash
cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
(cd rust/pgw-ndm && CARGO_TARGET_DIR=/dev/shm/ndm-target RUSTFLAGS="-C target-cpu=native" cargo build --release)
(cd rust/pgw-ndm && CARGO_TARGET_DIR=/dev/shm/ndm-target cargo test --release)
(cd experiments/browser-client/core && CARGO_TARGET_DIR=/dev/shm/ndm-core-target cargo build --release)
export PGW_NDM_LIB=/dev/shm/ndm-target/release/libpgw_ndm.so
python -m pytest tests/service/test_ndm_kernels.py tests/service/test_browser_ndm.py     # 16 tests

cd experiments/browser-client
python tools/export_assets.py --pack $PACK --out /dev/shm/ndm/site
python tools/export_ndm.py --pack $PACK --out /dev/shm/ndm/site --manifest /dev/shm/ndm/site/manifest.json
python tools/reference.py --pack $PACK --tokens 8 --case "Write two sentences about the sea." --out /dev/shm/ndm/ref.json

# the provider (CPU, no TLS, local)
PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18643 PGW_SERVICE_WEB_PORT=18642 \
  PGW_SERVICE_DEVICE=cpu PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' PGW_SERVICE_MASKED_HEAD=also \
  PGW_BROWSER_CLIENT=1 PGW_BROWSER_DB=/dev/shm/ndm/browser.db PGW_BROWSER_CLIENT_DIR=$PWD/web \
  PGW_BROWSER_ASSETS_DIR=/dev/shm/ndm/site PGW_BROWSER_NDM=1 PGW_BROWSER_NDM_THREADS=4 PGW_BROWSER_NDM_CACHE_MB=1024 \
  PGW_BROWSER_ROWS_PER_DAY=10000000 PGW_BROWSER_ROWS_PER_MINUTE=1000000 PGW_BROWSER_ADDRESS_ROWS_PER_DAY=0 \
  PGW_BROWSER_SIGNUPS_PER_HOUR=1000 python -m pgw.cli service serve &

# the native harness: exactness, then the eight refusals
D="python speed/ndm_driver.py --lib /dev/shm/ndm-core-target/release/libpgw_web_core.so --pack $PACK \
   --hints /dev/shm/ndm/site --ref /dev/shm/ndm/ref.json --url http://127.0.0.1:18642 --tokens 8"
$D --provider-pid <pid of the provider>
for t in hint mask checks weights weights-checks apply online weights-online; do $D --ndm-lib $PGW_NDM_LIB --tamper $t; done

python -m pytest ../../tests/service/test_ndm_torch.py                               # the GPU provider's code on CPU torch
# the same harness against the GPU provider's code: start the provider with PGW_BROWSER_NDM_DEVICE=torch-cpu
# (a GPU box: PGW_BROWSER_NDM_DEVICE=cuda PGW_BROWSER_NDM_STRATEGY=mix PGW_BROWSER_NDM_VRAM_MB=26000)

python speed/ndm_provider_bench.py --pack $PACK --lib $PGW_NDM_LIB --layers 4       # provider cost per stage
# on a GPU box (torch with CUDA, libpgw_ndm.so; no hint files): verifies against the Rust kernels, then times
B="python speed/ndm_gpu_bench.py --pack $PACK --lib $PGW_NDM_LIB --device cuda"
$B --strategy recompute --layers 1 --groups 1 --selfcheck                           # every bound asserted
$B --strategy recompute --layers 4 --groups 3 --out /tmp/ndm_recompute4.json
$B --strategy mix --vram-mb 4000 --layers 4 --groups 3 --out /tmp/ndm_mix4.json
$B --strategy disk --store /workspace/ndm-store --layers 4 --groups 3 --out /tmp/ndm_disk4.json
$B --strategy recompute --layers all --groups 2 --out /tmp/ndm_recompute_all.json    # whole model
$B --strategy mix --vram-mb 24000 --layers all --groups 3 --out /tmp/ndm_mix_all.json
$B --strategy recompute --layers all --groups 2 --concurrent 4 --no-checks --out /tmp/ndm_c4.json   # 4 visitors per pass
python speed/ndm_sizes.py                                                          # the arithmetic of section 9
node tools/run_thin.js --provider http://127.0.0.1:18642/c/ --assets /dev/shm/ndm/site --ref /dev/shm/ndm/ref.json
```

## 11. Not built, not safe to assume

* The GPU provider is measured on the 0.5B model on one L40S, one visitor; 7B and 32B figures are arithmetic.
  It is not exercised on CUDA by the test suite (CPU torch only); the bench's verification is the
  check on a GPU. The exactness argument assumes a float GEMM that only adds products of the given entries.
* No 7B or 32B run; no measurement over a real network.
* One mask computation runs at a time. Visitors' requests share operand passes on the torch provider only
  (section 6a; the passes are measured on a GPU, the route's holding of requests only on CPU torch); on the
  CPU provider a second visitor waits behind the first.
* No fused transform kernel: the forward transforms are generic int64 tensor operations.
* Operands pinned in device memory are chosen first come, not by cost; the lookup product (`apply`) and the
  hints stay on the CPU.
* Nobody outside has reviewed the design; the reviewer's questions are in section 11 of the research note.

## 12. Nothing fetched before the first message (`?hints=demand`)

**Unreviewed design: needs a cryptographer before it ships.** Off by default: the page uses it only when its
URL has `hints=demand`, the route accepts short bodies only in requests that ask for them, and the file-based
mode of sections 2 to 8 is unchanged (same manifest, same hint files). Design study, the options that are not
switched on, and the arithmetic for 7B and 32B: `docs/research/no-download-masks.md` section 12.

What changes for the page:

* **Ready** after the tokenizer and the small tables (`modes.thin.blobs`). No hint file, no check value, no
  mask, no request to `/c/ndm/` before a message is sent.
* **First message.** For every matrix the message passes through, its part of the hint file by an HTTP Range
  request on `/c/assets/<piece>` (`ndm.matrices[id]`: `hint`, `off`, `bytes`, `sha256`), four at a time. The
  page checks the part's SHA-256 against the manifest and the module checks it again when the matrix is
  registered; a part that does not match is not used and the session stops (`integrity`). Then the check
  values (as before, 14 check slots against the pinned transposed hints), then one mask group that carries
  the prompt's rows plus `ahead` (URL `ahead=N`, default 8) for the layers and the lookup and `1 + ahead`
  rows for the head.
* **Generation.** Whole groups, asked for ahead of use, never more than the turn can still consume.
* **Short bodies.** Mask rows go out with 3 bytes per value (`pgw_ndm_request_short`, header `short`, section 3).
  The client takes each mask row as minus the high 32 bits of the group's own pad plus noise, so the body's
  high bits are zero; the check slots keep 7-byte bodies. The provider's reply and the client's checks are
  those of a whole-body request.
* **Storage (optional).** With `warm=1` verified hint parts are kept in the browser's Cache storage and read
  from there next time (checked again). Nothing depends on it.
* The compute channel is opened again if the provider closed it as idle while the first message waited.

`web/ndm.js`: `ctx.part(mid, entry) -> Promise<Uint8Array>` switches the source to on demand; `ctx.short`
asks for short bodies; `masksFor([{ li, rows }], embedRows)` makes one group with exactly those rows;
`lookupLeft()`. Core C ABI: `pgw_ndm_request_short(h, rows)`, same results and codes as `pgw_ndm_request`.

### Measured (M, 0.5B, CPU provider on 4 shared vCPUs, one prompt of 15 rows, 8 tokens, `ahead` 8)

Native harness (`speed/ndm_driver.py --ondemand`) against the file-based run of the same harness:

| | file-based | on demand |
|---|---|---|
| model-derived bytes before a prompt is accepted | 257.7 MB (21 hint files) | 0 |
| up, prompt sent to first token | 184.7 MB | 114.9 MB |
| of it: reply key / masks / check values / lookup / compute channel | 14.2 / 89.2 / 69.4 / 1.0 / 10.9 | 14.2 / 32.6 / 56.2 / 1.0 / 10.9 |
| down, prompt sent to first token | 174.7 MB (432.4 MB with the hint files) | 363.3 MB |
| of it: hint parts / masks / check values / lookup / compute channel | 0 / 136.0 / 18.8 / 1.0 / 18.9 | 257.8 (196 parts) / 66.9 / 18.8 / 1.0 / 18.9 |
| rows in the first group (layers, head) | 50, 50 | 22, 8 |
| compute channel per generated token, up / down | 0.81 / 1.90 MB | 0.81 / 1.90 MB |
| a whole group of 50 later (layers and head; the file-based one also carries 50 lookup rows): up / down | 96.3 / 136.0 MB, 1.93 / 2.72 MB per position | 52.3 / 131.4 MB, 1.05 / 2.63 MB per position |
| tokens equal native, first logits bit-identical | yes | yes |
| wall time to the first token (provider recomputes its operands) | 535 s | 538 s |

Refused before use, on demand (M): the eight cases of section 0, a hint part with one wrong bit (`--tamper
part`: not the pinned hint, not used) and one wrong bit in the reply to a short-body request (`--tamper
short`: the group is discarded). File-based mode after the change: exact as before.

The page in headless Chromium (`tools/run_thin.js --provider URL --ondemand`), **10 of 10 checks pass**:

| | |
|---|---|
| ready after sign-up | 0.8 s; 7,389,499 bytes (tokenizer, small tables, head scales); 0 hint requests, 0 mask service requests |
| up, message sent to first token | 114.9 MB (mask service 104.0, compute channel 10.9) |
| down, message sent to first token | 363.3 MB: 207 Range requests for 257.75 MB of hint parts, mask service 86.7, compute channel 18.9 |
| first token after sending | 544 s (the CPU provider recomputes the operands for the check values and for the group, section 6) |
| the 8 tokens once masks are there | 3.2 tokens/s; 0.74 MB up, 1.84 MB down per token on the compute channel |
| prompt ids, tokens, first logits | equal to the native reference |
| wasm memory | 331 MB |

The file-based page after the change (`tools/run_thin.js --provider URL`, section 8): 9 of 9 checks pass.

What this does not change: the bytes of the hints are fetched during the first message instead of before the
page opens (every position passes through every matrix, so the first message needs all 196 parts), and the
provider's cost per group is that of section 6. A visitor who never sends a message costs neither side
anything beyond the page.

Commands (provider as in section 10):

```bash
$D --ondemand --provider-pid <pid>                         # exactness, bytes to the first token
$D --ondemand --full-group --provider-pid <pid>            # and the bytes of a whole group with short bodies
for t in part short hint mask checks weights weights-checks apply online weights-online; do
  $D --ondemand --ndm-lib $PGW_NDM_LIB --tamper $t; done
node tools/run_thin.js --provider http://127.0.0.1:18642/c/ --assets /dev/shm/ndm/site --ref /dev/shm/ndm/ref.json --ondemand
python speed/ndm_sizes.py     # key downloadless_ARITHMETIC_prompt_of_20_positions: 0.5B, 7B, 32B (arithmetic)
```
