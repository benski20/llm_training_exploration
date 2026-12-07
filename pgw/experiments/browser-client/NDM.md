# Unreviewed design: needs a cryptographer before it ships

# Remote weight source for the browser client (`ndm`: no-download masks)

Design and argument: [`docs/research/no-download-masks.md`](../../docs/research/no-download-masks.md). This file
is the interface: what the page calls, what the provider serves, what the export writes. Experiment only, off
unless `PGW_BROWSER_NDM=1`, behind an explicit choice in the page.

Status of this file: interface fixed first (the page is built against it); sections marked *(measured)* are
filled in from the native harness.

## 1. Answers to the page's four open points

| point | decision |
|---|---|
| (a) online check | **Ring check over `Z_2^32`, `k` secret vectors per linear (the core's `checks`, 7 today)**, then the range check: exactly what the core does today. `u` is uniform in `Z_2^32`; `uw = u^T W8 mod 2^32` comes from one masked product on the transposed weights (no digits, no p31 basis). The page needs no new verifier. |
| (b) LM head | **A linear on `/c/stream`** (`<layers>.lm_head`, the service's `masked_head`), index `4L`. The source supplies its masks and check values through `masks` / `checks` with `lin = 4L`. No `source.head`. |
| (c) channel | **A route of its own: `POST /c/ndm/<op>`**, `Authorization: Bearer <session token>`, binary bodies. Not `ctx.send`: a mask request is megabytes and seconds of provider CPU and must not sit in front of a token's trips on the stream. Frames and routes that exist do not change. |
| (d) hints | **In the model manifest**, as proposed: `"hints": { "<name>": { bytes, pieces: [{ file, bytes, sha256 }] } }`, files `<fp8>-hint-<name>-<nnn>-<sha12>.bin`. Names: `attn`, `gate_up`, `down`, `head`, `embed`, `t_attn`, `t_gate_up`, `t_down`, `t_head`, `t_embed`. **`t_embed` is new** (check values of the embedding lookup): `light` needs `["gate_up","head","embed","t_gate_up","t_head","t_embed"]`, `instant` all ten. Plus one key `"ndm"` in the manifest (section 4). `tools/export_ndm.py` adds both keys to an existing manifest and writes the files; it does not touch anything else in it. |

## 2. `web/ndm.js`

```js
import { open } from './ndm.js';
const source = await open(ctx);
```

`ctx = { meta, base, token, wasmUrl, hint(name) -> Promise<Uint8Array>, send? }` as the page defines it.
`ctx.send` is not used. `open` instantiates its own copy of the core's wasm (`wasmUrl`; the `pgw_ndm_*` exports
live in the same module as the core), so the source's secrets are in a memory of their own. `open` refuses
(`Error.code = 'unavailable'`) when the manifest has no `ndm` key or `/c/config` does not say `"ndm": true`.

`lin`: index into `manifest.linears` (4 per layer: qkv, o, gate_up, down), or `4L` for the LM head.

| call | result | notes |
|---|---|---|
| `source.masks(lins, rows)` | `Promise<Array<{ r: Uint32Array(rows*n), wr: Uint32Array(rows*m) }>>` | single-use rows, `wr = W8 r mod 2^32`, row-major. One call is one or more slot groups: a group carries at most `ndm.slots - ndm.check_slots` rows (50), and costs one reply key (7.1 MB up) whatever its size, so **ask for 50 rows at a time** (or a multiple). Every pair is verified (check slots; and against the check values when `checks` ran for that linear) before the promise resolves. The source wipes its copies. |
| `source.checks(lins)` | `Promise<Array<{ u: Uint32Array(k*m), uw: Uint32Array(k*n) }>>` | once per session, `k = ndm.checks` (7): hand them to the core with `pgw_import_checks`. Verified before return. |
| `source.embed(ids)` | `Promise<Uint16Array(ids.length*hidden)>` | bfloat16 rows of secret ids, verified (ring check, then every byte's range) before return. The source keeps its own masks and check values for the lookup and refills them itself (a group per 50 ids); `source.prepare({ embed: rows })` makes them ahead of time. |
| `source.prepare({ embed })` | `Promise<void>` | optional; makes lookup masks for that many ids now. |
| `source.stats()` | `{ up, down, requests, groups, client_ms, provider_ms }` | bytes and times so far. |
| `source.close()` | | wipes everything. |

Errors: `Error.code` is `'integrity'` (a check failed: the source is dead, nothing of that reply was returned;
make a new source, and stop after a second failure), `'network'`, `'limit'` (budget or rate; `retry_after_s`),
`'unavailable'`.

Rules the source keeps: all randomness comes from `crypto.getRandomValues` (a fresh 32-byte seed per group,
wiped by the core); a mask row leaves the source once; nothing of a reply is released before its checks pass;
a verdict is reached before any activation exists.

### Core additions the page uses (in `core/src/ndm_core.rs`, exported from the same wasm)

| export | what |
|---|---|
| `pgw_import_checks(li, u: *const u32, uw: *const u32) -> i32` | check values of linear `li` from `source.checks` (`checks*m` and `checks*n` values), instead of `pgw_make_checks*`. |
| `pgw_head_remote(scale_off: u32, wnorm: f64) -> i32` | the head is the remote linear `4L`: per-row scales (`vocab` float32) at `scale_off` of the small blob, largest row norm `wnorm`. Call after the `4L` decoder linears were added; instead of `pgw_derive_head` / `pgw_head_rows*`. Then `pgw_import_masks(4L, ...)`, `pgw_import_checks(4L, ...)`, `pgw_masks_left_of(4L)` work as for any linear. |
| `pgw_head_prepare() -> i32` | after the last decoder linear of a pass: final norm and quantization of the last row, masked; the bytes to send are at `pgw_out_ptr/len` (`hidden` uint32). Returns `4L`. `pgw_head_prepare_row(t)` for row `t` of a pass with several rows. |
| `pgw_head_finish(y, len) -> i32` | the reply (`vocab` uint32): ring check, range check, then logits and the greedy token (as `pgw_head`). `pgw_head_finish_row(y, len)` keeps the pass open (as `pgw_head_row`). |

A pass begins with `pgw_pass_begin_rows(ids, n, emb, emb_len)` (exists) with the rows `source.embed` returned.

## 3. Provider: `POST /c/ndm/<op>`

On when `PGW_BROWSER_NDM=1` (and `PGW_BROWSER_CLIENT=1`). `/c/config` then carries `"ndm": true`.
`Authorization: Bearer <token>` (the session token of `/c/signup`); the account must exist; one request per
session at a time is computed, the rest wait. Bodies are `application/octet-stream`; errors are JSON
`{"error", "message"}` with 4xx/5xx (`429` with `Retry-After` for budgets).

Every body starts with a header: `u32 LE length` + that many bytes of JSON, then the binary payload.

| op | header | payload | answer |
|---|---|---|---|
| `key` | `{fp, slots}` | reply key, `rank` components of 8192 coefficients, residues modulo the four key-switching primes packed at 24, 24, 30, 30 bits (110,592 bytes per component) | JSON `{"key": "<id>", "ttl_s"}`. At most 2 keys per session; the oldest is dropped. |
| `masks` | `{fp, key, matrix, slots}` | bodies: `n_pad x slots` values of 56 bits, 7 bytes each, row-major | `m_pad x slots` values of 36 bits, bit-packed little endian, row-major; header `{"ms": {...}}` first |
| `apply` | `{fp, matrix, rows}` | `rows x n_pad` uint32 (masked input) | `rows x m_pad` uint32, `M x_hat mod 2^32` (only for `embed`; the decoder linears and the head use `/c/stream`) |
| `drop` | `{key}` | | the key is forgotten |

`matrix`: `layers.<i>.<kind>` (kind `qkv`, `o`, `gate_up`, `down`), `<L>.lm_head`... as in `manifest.linears`
ids and `manifest.head.linear`; `embed`; and `t/<id>` for the transposed matrix of any of them.

Budget: the same counters as the stream (rows per account per day and per minute, per address, in all). A mask
request is charged `PGW_BROWSER_NDM_ROW_COST` (default 4) budget rows per slot for the whole decoder, in
proportion to the matrix's output rows, with the slots counted as at least half a group (the provider's key
switch costs the same for any number of slots): `cost * max(slots, d/2) * m_pad / decoder_rows`. `apply` is
charged `rows * m_pad * n_pad / decoder_weights`.

## 4. Manifest key `ndm` and hint files

```json
"ndm": { "format": "pgw-ndm/0", "slots": 64, "check_slots": 14, "checks": 7,
         "seed_domain": "pgw/experiments/no-download-masks/v0",
         "embed": { "tokens_per_column": 9, "m": 16128, "n": 16882 },
         "matrices": { "<matrix id>": { "hint": "<name>", "off": 0, "bytes": 0, "sha256": "...",
                                        "m": 0, "n": 0, "m_pad": 0, "n_pad": 0 } } }
```

A hint file `<name>` is the concatenation of the hints of its matrices in manifest order; each is
`m_pad / pack` blocks of `2 x 8192 x 3` bytes (pks-v3's stored form), `6 * slots` bytes per padded output row.
The page checks the pieces; the core checks each matrix's `sha256` again when it is registered.

Shapes are zero-padded: inputs to a multiple of `4096 / slots`, outputs to a multiple of `8192 / slots`.

## 5. Core C ABI of the source (used by `web/ndm.js` and the native harness; may still change)

`pgw_ndm_init`, `pgw_ndm_matrix`, `pgw_ndm_group_begin`, `pgw_ndm_request`, `pgw_ndm_finish`, `pgw_ndm_take`,
`pgw_ndm_group_end`, `pgw_ndm_lookup_*`: documented in `core/src/ndm_abi.rs` once built.
