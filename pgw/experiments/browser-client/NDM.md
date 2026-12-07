# Unreviewed design: needs a cryptographer before it ships

# Remote weight source for the browser client (`ndm`: no-download masks)

Design and argument: [`docs/research/no-download-masks.md`](../../docs/research/no-download-masks.md). This file
is the interface (what the page calls, what the provider serves, what the export writes) and what was measured
with the real implementation. Experiment only: off unless `PGW_BROWSER_NDM=1`, behind an explicit choice in the
page, the full download stays the default.

Marks: **M** measured here (4 shared vCPUs with AVX-512, 15 GB of memory, no GPU, provider and client on one
machine), **A** arithmetic from the public shapes and M figures (`speed/ndm_sizes.py` prints it), **E**
estimate with stated inputs.

## 0. Result

* **Exact (M).** A client that holds no weight matrix, no embedding table and no LM head produces the same
  tokens as the native reference on the real Qwen2.5-0.5B pack (8 greedy tokens, first logits bit-identical):
  all 96 linears, the head and the embedding lookup are the provider's. Natively (`speed/ndm_driver.py`) and
  in headless Chromium with the page (`tools/run_thin.js --provider`).
* **Refused before use (M, real pack).** One flipped bit in a mask reply, in a check-value reply, in a
  linear's online reply, in an embedding lookup's reply, in a hint file; mask products, check values and an
  online reply computed with other weights (one int8 entry changed by one).
* **The provider's cost decides whether this is usable, and here it is not (M).** One group of 50 token
  positions costs 945 CPU-seconds (269 s on 4 cores) when the key-switch operand is not held in memory, and
  about 28 CPU-seconds when it is. Holding it takes 31 GB for the masks and 13 GB for the check values at 0.5B.
  Section 6.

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
`rust/pgw-ndm` (kernels; CPU only).

Every body is `u32 LE length` + that many bytes of JSON + the binary payload. Errors are JSON
`{"error", "message"}` with 4xx (`429` with `Retry-After` for budgets). One mask computation runs at a time.

| op | header | payload | answer |
|---|---|---|---|
| `key` | `{fp, slots}` | reply key: `4096 / slots` components of 8192 coefficients, residues modulo the four key-switching primes packed at 24, 24, 30, 30 bits (110,592 bytes per component) | JSON `{"key": "<id>", "ttl_s"}`. Two keys per session; the oldest goes. |
| `masks` | `{fp, key, matrix, slots}` | bodies: `n_pad x slots` values of 56 bits, 7 bytes each | header `{"ms": {operand, gemm, keyswitch, load, total}}`, then `m_pad x slots` values of 36 bits, bit-packed |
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
| GPU | the operand is an integer matrix product, `3.1 x 10^12` multiply-adds per group at 0.5B, `1.4 x 10^14` at 32B: the same kernel shape as the masked linears (int8 times wide integers, exact). At `10^11` to `10^12` exact multiply-adds per second (an assumption, not measured here) a group's operand is 3-30 s at 0.5B, and minutes at 32B: at 32B it has to be held, not recomputed. The key switch (number-theoretic transforms modulo 24- to 30-bit primes, and pointwise products) and the GEMM on the bodies are the kernels pks-v3's GPU path already has for another layout | not built; CPU only today |
| fewer check values | check values are once per session; their operand (13 GB at 0.5B) is the same problem again | |
| smaller groups (32 slots) | halves the hint and the operand per output row is unchanged: no help for the provider | |
| a different scheme with the same guarantee | none found that avoids a per-row public operand: it is the `a`-part of the product ciphertext, key-switched. A scheme without it sends that part with every reply (section 3a of the research note): more bytes, and weaker integrity | |

Nothing in this list is a modest change that makes a small machine sufficient. With the operand in memory the
provider's mask work per position (0.57 core-s at 0.5B) is still several times its online work.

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

Reading for 32B: the trips alone allow 0.2 to 0.8 tokens per second; each position moves 36 MB up and 47 MB
down in total (a 1 Gbit/s line carries about 2.6 positions per second down), costs the client a second of
CPU, and costs the provider 17 core-seconds with half a terabyte of operands in memory. On a 32-core provider
with that memory: about 2 positions per second of mask making in all (A). A GPU implementation of the three
kernels would be needed to serve more than one visitor; its speed is not measured.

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

python speed/ndm_provider_bench.py --pack $PACK --lib $PGW_NDM_LIB --layers 4       # provider cost per stage
python speed/ndm_sizes.py                                                          # the arithmetic of section 9
node tools/run_thin.js --provider http://127.0.0.1:18642/c/ --assets /dev/shm/ndm/site --ref /dev/shm/ndm/ref.json
```

## 11. Not built, not safe to assume

* No GPU provider; no 7B or 32B run; no measurement over a real network.
* The provider holds or recomputes operands per request; nothing persists them.
* A second visitor waits behind the first one's mask group (one computation at a time).
* Nobody outside has reviewed the design; the reviewer's questions are in section 11 of the research note.
