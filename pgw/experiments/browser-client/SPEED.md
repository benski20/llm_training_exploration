# Browser client: fewer round trips per token (2026-12-07)

Question: the fastest **safe** way to raise tokens/s for a page that is far from the GPU. Today a 0.5B token is
96 sequential WebSocket round trips (7B: 112), so speed is about `1 / (trips x RTT)`: 0.4-0.5 tokens/s at
RTT 20 ms. Target: above 1.7 tokens/s for RTT 20-50 ms.

Marks: **M** measured here (4 shared vCPUs, CPU provider on localhost, the repo's shaped link for RTT and
bandwidth), **R** from the repository, **A** arithmetic (`speed/model.py`).

## Answer

**Let the page compute the attention and `down` linears itself and ask the provider for `gate_up` only**
(`local = 11`). One round trip per layer: 24 per token at 0.5B instead of 96, 28 instead of 112 at 7B.

* It is the engine's existing `local_linears` setting (SPEC 9.4a; `attention` and `attention_down` in
  `engine/backends.py`), not a new design. The page already holds the public int8 weights, so it computes
  `W8 xq` with the same quantization, the same integer product and the same dequantization as the masked path.
  **Tokens and logits do not change by one bit** (M: bit-identical first logits, equal tokens, in headless
  Chromium).
* **The provider learns less, not more**: it no longer sees the (masked) inputs of qkv, o and down, and no reply
  for them exists that could be wrong. `gate_up` is masked and checked exactly as before. No change to the
  provider, the wire format, the masks or the checks. Nothing here needs a cryptographer.
* It also cuts the upload 8x (0.74 -> 0.09 MB per token at 0.5B; a 36-row prompt 26 -> 3.1 MB, M), mask making
  by 40 % and the mask memory, because only `gate_up` needs masks.
* Adoption: apply `speed/core-speed.patch` (one new file `core/src/local.rs`, 10 small hunks in `lib.rs`) and
  `speed/web-speed.patch` (3 lines), then open the page with `?local=11`. Under an hour (below).

Measured, 0.5B, RTT 20 ms (M; CPU provider, so each trip waits about 3 ms more than with a GPU):

| client | schedule | trips per token | tokens/s | equal to native |
|---|---|---|---|---|
| native engine over WebSocket, unlimited line | standard | 96 | 0.42 | yes |
| | attention local | 48 | 0.80 | yes |
| | **attention + down local** | **24** | **1.50** | yes |
| | attention + down local, 3 rows per pass (draft head + lookup, 1.63 tokens per pass) | 24 | **2.29** | yes |
| patched browser core in headless Chromium, 20/100 Mbit/s line | standard | 96 | 0.33 | yes, logits bit-identical |
| | attention local | 48 | 0.58 | yes, logits bit-identical |
| | **attention + down local** | **24** | **1.11** | yes, logits bit-identical |

What it does **not** reach: 1.7 tokens/s at RTT 50 ms on chat (24 x 50 ms = 1.2 s per pass: 0.77 tokens/s with
one row, about 1.0-1.1 with the draft head, A). At RTT 50 only copy-heavy tasks get there (extraction, 4 rows:
1.6-2.0, A). The honest statement for the page: at 0.5B with weights in the page, every linear the provider
still computes is there to show the protocol; the device could compute it too (README, "Verdict").

## Ranked options

Tokens/s for chat, single stream (A, `speed/model.py`: trips x (RTT + 0.3 ms) + bytes / line + the page's own
work; GPU provider; masks made while idle). Lines are up/down Mbit/s.

### 0.5B

| # | option | trips | MB up / down per row | 20/100 RTT 20 | 20/100 RTT 50 | 1000/1000 RTT 5 | 1000/1000 RTT 20 | 1000/1000 RTT 50 | exact against | safe / ready |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **attention + down local** (`local = 11`) | 24 | 0.09 / 0.93 | **1.47** | 0.71 | 4.56 | **1.73** | 0.77 | today's reference, bit for bit | safe; prototyped, patch ready |
| 2 | 1 + **2 rows per pass**, draft head + prompt lookup (5.3 MB download, 1.43 tokens per pass) | 24 | x2 | **1.64** | 0.90 | 4.59 | **2.13** | 1.03 | same | safe with fixed rows + one pass per token; **built: `?rows=2`**, measured below ("Rows per pass in the page") |
| 3 | 1 + 4 rows, extraction / summary of a pasted text (prompt lookup alone: 2.66 per pass; with head 3.12) | 24 | x4 | 2.11-2.48 | 1.34-1.58 | 5.4-6.3 | 3.1-3.7 | 1.7-2.0 | same | as 2; lookup needs no download |
| 4 | attention local (`local = 3`) | 48 | 0.55 / 1.02 | 0.75 | 0.36 | 3.03 | 0.95 | 0.40 | same | safe; same patch |
| 5 | fused2 | 49 | 1.27 / 2.13 | 0.58 | 0.31 | 2.89 | 0.93 | 0.39 | the native **fused** engine only (a different pinned model) | not available to a browser today; weeks |
| 6 | standard (today) | 96 | 0.72 / 1.22 | 0.42 | 0.19 | 1.71 | 0.49 | 0.20 | - | - |

The full grid (RTT 5/20/50 x 20/100, 100/100, 1000/1000) is printed by `python speed/model.py`.

### 7B (asked later; nothing measured at 7B here)

Shapes: 28 layers, hidden 3584, intermediate 18944. Standard schedule: 112 trips, 3.33 MB up / 5.56 MB down per
token without the provider head (A; R: 113 trips, 3.3 / 6.2 with it).

**Before any schedule: a 7B page has two problems of its own.** (a) The int8 weights are 6.5 GB (R); a wasm32
module addresses 4 GB, so the core cannot hold them as it does at 0.5B. It needs Memory64, or the weights in
OPFS read per layer. (b) The page's work is no longer small. One thread (A, from the 0.5B rates M): plain masks
1.3 s per slot (6.5 G multiply-adds), the int8 head 0.17 s per row, each local linear set 0.2-0.6 s per row.
A 7B page needs wasm threads (the page is already cross-origin isolated, M) and masks made ahead of time.

Tokens/s, chat (A). "1 thr" / "4 thr" = the page's work on one / four wasm threads.

| option | trips | MB up / down per row | page work per row | 20/100 RTT 5 / 20 / 50 | 100/100 RTT 5 / 20 / 50 | 1000/1000 RTT 5 / 20 / 50 |
|---|---|---|---|---|---|---|
| standard, 1 thr | 112 | 3.33 / 5.56 | 0.26 s | 0.38 / 0.23 / 0.13 | 0.64 / 0.31 / 0.15 | 1.08 / 0.38 / 0.17 |
| fused2 (K56), 1 thr | 57 | 5.82 / 9.73 | 0.25 s | 0.27 / 0.22 / 0.16 | 0.56 / 0.38 / 0.23 | 1.48 / 0.65 / 0.31 |
| fused2, 3 rows, prompt lookup only (1.20 per pass), 4 thr | 57 | x3 | | 0.12 / 0.11 / 0.10 | 0.28 / 0.24 / 0.18 | 1.39 / 0.70 / 0.35 |
| fused2, 3 rows, 11 MB draft head (1.64 per pass), 4 thr | 57 | x3 | | 0.17 / 0.15 / 0.13 | 0.39 / 0.32 / 0.24 | 1.90 / 0.96 / 0.48 |
| fused2, 5 rows, 4 tokens per pass (needs a draft model), 4 thr | 57 | x5 | | 0.25 / 0.24 / 0.21 | 0.59 / 0.52 / 0.43 | 3.24 / 1.91 / 1.05 |
| attention local, 1 thr | 56 | 2.52 / 4.64 | 0.42 s | 0.48 / 0.34 / 0.22 | 0.78 / 0.47 / 0.26 | 1.29 / 0.62 / 0.30 |
| **attention + down local, 1 thr** | 28 | 0.40 / 4.24 | 0.87 s | 0.66 / 0.52 / 0.36 | 0.72 / 0.55 / 0.38 | 0.95 / 0.68 / 0.43 |
| **attention + down local, 4 thr** | 28 | 0.40 / 4.24 | 0.22 s | **1.15 / 0.78 / 0.47** | **1.36 / 0.86 / 0.50** | **2.48 / 1.21 / 0.60** |
| attention + down local, 3 rows, draft head (1.64), 4 thr | 28 | x3 | | 0.71 / 0.60 / 0.46 | 0.86 / 0.70 / 0.52 | 1.80 / 1.23 / 0.75 |
| attention + down local, 5 rows, 4 per pass (draft model), 4 thr | 28 | x5 | | 1.07 / 0.96 / 0.80 | 1.29 / 1.14 / 0.92 | 2.81 / 2.17 / 1.49 |

Reading: at 7B the bytes decide on home lines. A fused row is 5.8 MB up: 2.3 s on a 20 Mbit/s uplink, so
fused2 is **slower** than today's schedule on 20/100 at RTT 5 and 20 ms, and more rows make it worse. Local
attention + down removes 88 % of the upload and three quarters of the trips but moves 0.9 s of work per token
into the page: on one thread it wins on 20/100 and from RTT 20 ms up, and loses to fused2 at RTT 5 ms on a fast
line; on four threads it is the best row for every line and RTT. 1.7 tokens/s at 7B is reached only at RTT 5 ms
on a 1 Gbit/s line (2.5), or at RTT 20 ms with a draft model in the page (2.2). Not on a 20/100 line at any RTT.

**(1) Can a page make fused-schedule masks itself, without pks-v3 and without a cryptographic change?** Yes.
The fused masks are not a product chain. With `r_x` and `v` uniform and independent and `r_R = v - W1 r_x`, the
corrections are `W1 r_x` and `W2' v`: two independent single products mod 2^56, the same kind the page makes
today (R: `research/plans/fused2-two-trips-per-layer.md` 2.2; `engine/fused2.py` `Fused2MaskSource` is this
plain factory; `mask_scheme="plain"` on the fused schedule exists, `sdk/options.py`). pks-v3 is the SDK's
default there for cost, not for security. Cost in a page (A, not measured): the same multiply-adds as standard
masks but with 64-bit accumulation, about 7/4 the bytes: roughly 0.15 s per slot at 0.5B and **2.7 s per slot
at 7B on one thread** (0.7 s on four), against 1.3 s for standard masks and 0.8 s for `gate_up`-only masks.
What it needs besides: the fused tables (`W2'` is a re-quantized folded weight, not in the pack: derive it in
the page from the pack plus the packaged spectral norms, minutes of CPU at 7B (R: 2.6-4 minutes natively), or
download 6.5 GB more), the K56 ring and the `F_p`, p = 2^61 - 1, check in the core, the fixed-point residual
path, and a provider route (below). And `qwen2.5-7b-instruct-fast` is not the 7B: 7 layers are replaced by
fitted tables, 93.1 % of chat tokens agree, MMLU -2.2 points, below the release bar (R: `sdk/provisioning.py`);
it saves 7 more trips (50 instead of 57).

**(2) Which draft source works at 7B with nothing extra to download?** Prompt lookup only (copy what followed
the longest earlier match of the last tokens): it uses the conversation itself. Measured at 7B (R:
`research/results/spec-draft-2026-11-30`): 1.20-1.22 tokens per pass on chat, 1.53-1.66 on GSM8K worked
answers; on extraction the 0.5B replay gives 1.7-3.7 (R; 7B not measured). On chat that does not pay for its
rows (table). The next step up is the shipped 7B draft head: 11.2 MB, 1.45 / 1.64 / 1.72 tokens per pass at
2 / 3 / 4 rows on chat, 1.61 / 1.94 / 2.12 on code (R). A draft model (the 0.5B: 3.4 tokens per pass on chat at
5 drafts, R) is a 0.36 GB download and one 0.5B forward per draft token in the page. The provider proposing
drafts would need plaintext: not allowed.

**(3) Tokens/s at 7B**: the table above (`python speed/model.py` prints both thread counts).

## The ideas, one by one

### 1. fused2 (the existing fused schedule)

* Per pair trip the provider computes `H_hat = R_hat + hmul * (W1 x_hat)` and `Z_hat = W2' H_hat` mod 2^K:
  the o-projection plus the residual add, then gate_up on the un-normalized residual (or down, then the next
  layer's qkv). 2L + 1 trips. The client applies `1/rms` afterwards, from the `H` it gets back (R).
* The client needs: the folded tables (`W2' = int8(W2 diag(g sw1 / hmul))`, multipliers, spectral norms), pair
  masks (`W1 r_x`, `W2' v`), ring K56A12C53 (7 bytes per element), Freivalds over `F_p` on both stages.
* Outputs equal the **native fused engine**, not the standard one. It is a new pinned fixed-point model: top-1
  agreement with float 96.8 % against 97.1 % for today's reference at 0.5B (R).
* The browser's channel does not carry it. Fused items are served on the trip lane only (Unix socket or TLS
  with ALPN `pgw-lane/1` and a ticket; `service/fused2_lane.py`); `/pgw/v1/stream` serves the standard linears.
  A browser cannot open the lane.
* Bytes: the standard element counts x 7/4: 1.27 / 2.13 MB per token at 0.5B.
* Work: provider WebSocket route for pair items (about a day, plus tests), core: K56 ring, p61 check, residual
  path, bit-exactness against the native fused engine (weeks, as the README said), new downloads.
* Privacy and integrity are those of the reviewed fused design. But for a page that holds the weights it is
  dominated: local attention gives 48 trips with the standard model, K32 and no provider change.

### 2. Several tokens per pass (speculation)

* A pass over rows `[pending, d1, .., d(R-1)]` returns the model's own next token after each row. Drafts are
  accepted only when equal to those. Exact by construction (M: harness and core driver).
* Sources in the repo (R): prompt lookup (0 bytes), the draft head on the model's last hidden state (5.3 MB at
  0.5B, 11.2 MB at 7B), a local draft model, the layered engine (head + lookup as a dynamic tree).
* Tokens per pass at 0.5B (R, `benchmarks/results/spec-engine-20261201`), rows 2 / 3 / 4 / 8: chat, lookup
  1.06 / 1.08 / 1.09 / 1.10; chat, head + lookup 1.43 / 1.64 / 1.74 / 1.99; extraction, lookup 1.72 / 2.21 /
  2.66 / 3.73; extraction, head + lookup 1.83 / 2.52 / 3.12 / 5.03. M here: 1.63 on a chat prompt at 3 rows
  with the engine, 1.07 with lookup alone.
* Cost: every row is a full row of bytes, a mask row (used once, accepted or not), the page's local linears
  and an LM head (42 ms at 0.5B in wasm, M). So on a 20 Mbit/s uplink rows only pay once the upload is small,
  which is what option 1 does. Two rows is the sweet spot for chat at 0.5B.
* **Privacy condition.** If the row count or the number of passes followed the drafts, the provider would learn
  how predictable the text is (SPEC 3.4). The reviewed rule (SPEC 9.4a, `spec_rows` + `spec_strict_passes`):
  always R rows (filler rows are masked like any row) and one pass per generated token (dummy passes after the
  answer). Then the provider's view depends on the prompt length and the answer length only, as today. The
  visitor sees the answer early; the dummy passes run behind it (M: 8.7 s after a 14 s answer) and cost
  traffic and masks. Speculation without that rule changes what the provider learns: do not ship it.
* In the page since: `?rows=N` ("Rows per pass in the page" below): `pgw_head_row`, `pgw_pass_keep`, the
  engine's `LookupIndex` and `FeatureHeadDrafter` ported to the core (`core/src/draft.rs`), the fixed-row loop.

### 3. Merging trips inside a layer

* The standard layer is `norm -> qkv -> attention -> o -> add -> norm -> gate_up -> SiLU x up -> down -> add`.
  Between any two linears the client does something a masked provider cannot: softmax attention, SiLU, and for
  the pinned reference also a per-row re-quantization (`round`, per-row absmax, the cap search).
* What can move: the norm is one scalar per row times a fixed diagonal, and scalars commute with linear maps.
  That is exactly fused2 (fold the gain into the next weight, apply `1/rms` after the product), and it merges
  `o` with `gate_up` and `down` with the next `qkv`. It costs the re-quantization between them, so the result is
  a different pinned model, a 56-bit ring (the un-normalized residual needs 41 bits; R) and the `F_p` check.
* The floor for an exact client/provider split is **2 trips per layer** while the provider computes all four
  linears: attention and SiLU each force a boundary. Nothing merges across SiLU.
* With the attention linears in the page, `gate_up` and `down` remain, with SiLU between them: 2 per layer. With
  `down` in the page too, 1 per layer. Below that the provider computes nothing.
* The repo's one-trip-per-layer variants (`fused_parallel`, the `-fast` model) change the model.

### 4. Row-parallel tricks

* Independent work can ride the same trips as extra rows; that is all speculation is. Evaluating k candidate
  next tokens in one pass is a tree of depth 1: it needs the candidates before the pass, i.e. a draft; the
  layered engine already spends rows on siblings where that pays (R).
* Several chats or several tabs share trips (batch mode in the README): total throughput, not one stream's.
* Items for different linears in one request do not help: each linear's input depends on the previous reply.

### 5. Others

* **Head in the page is 42-68 ms per row at 0.5B** (M). The patch's SIMD dot product cut it from 68 to 42 ms.
  With 24 trips at RTT 20 it is 8 % of a token. A top-k shortlist is not exact; leave it.
* **Wasm threads** for the local products and the head: needed at 7B (table), worth about 10 % at 0.5B.
* **Narrower wire** (29 instead of 32 bits, README): 9 % fewer bytes; a wire change, not done.
* `tcp_slow_start_after_idle = 0` on the provider (R, `docs/sdk/wan.md`): saves 2-4 RTTs on the first trips
  after a pause. A provider setting, no client change.
* Asking the provider for several layers at once, or for anything that needs plaintext or mask material:
  not possible without a new cryptographic design. **Unreviewed design, needs a cryptographer; not attempted.**

## What was built

| file | what |
|---|---|
| `speed/harness.py` | the native engine (`MaskedBackend` + `Generator`) against the real service over `/pgw/v1/stream` through `benchmarks/shaped_link.py`; fresh single-use plain masks, 7 Freivalds vectors, every reply checked; `local` = off / attention / attention_down, rows R with lookup / head / engine drafts in strict mode; fails unless tokens equal `PlainBackend`'s |
| `speed/core-speed.patch` | the browser core with local linears (`pgw_set_local`), per-row heads (`pgw_head_row`) and row keeping (`pgw_pass_keep`); adds `core/src/local.rs` (also at `speed/local.rs`) |
| `speed/web-speed.patch` | `client.js`, `index.html`, `tools/run.js`: `?local=` / `--local` |
| `speed/core_driver.py` | drives the patched core, built natively from the same Rust source, through its C ABI against the real service: tokens and first logits against `tools/reference.py`, trips per pass, tamper, rows with prompt lookup |
| `speed/run_browser.sh` | the patched page in headless Chromium |
| `speed/model.py` | the arithmetic of the tables |
| `speed/results/` | raw outputs |

Privacy and integrity of the patch, point by point:

* The provider receives: `x_hat` of `gate_up` (uniform, a fresh mask row per row), linear ids, row counts,
  timing. A subset of today's view. No mask, seed, key or plaintext leaves the page; no new message exists.
* A local linear has no reply, so nothing unchecked is used. The remote path (`trip_finish`: Freivalds, range
  check, then use; poison on failure) is untouched. M: a flipped bit in a `gate_up` reply is refused.
* Masks: local linears take none. Remote ones are unchanged: monotonic cursors, rows wiped when used. Rows of a
  pass that are dropped by `pgw_pass_keep` keep their mask rows spent.
* The local product cannot overflow: the capped quantization bounds the sum over any subset of columns by
  2^27; a range check on the result stays as a guard against a corrupted weight buffer.
* `pgw_set_local` is refused after masks exist or a pass ran: the split is fixed per session (public
  configuration, as SPEC 9.4a requires).
* Timing: the page's work per trip now depends on the layer shape, not on the data, except the cap search of
  the quantizer (as before).

## Measured

Raw outputs: `speed/results/`. Provider: `pgw service serve` on this box's CPU (1-2.5 ms per trip; a GPU is
about 0.3 ms), compute channel `/pgw/v1/stream`. Link: `benchmarks/shaped_link.py` (a relay; its timers add a
few ms per trip at RTT 20, so measured waits are above RTT + provider time).

**A. Native engine, RTT 20 ms, unlimited line, chat prompt, 32 tokens** (`harness_chat_rtt20.json`):

```bash
cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18556 PGW_SERVICE_DEVICE=cpu \
  PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' python -m pgw.cli service serve &
python experiments/browser-client/speed/harness.py --pack $PACK --port 18556 --rtt-ms 20 --tokens 32 --configs \
  off/1,attention/1,attention_down/1,attention/3/engine,attention_down/3/engine,attention_down/4/engine,attention_down/3/lookup
```

| config (local / rows / draft) | trips per pass | tokens per pass | answer tokens/s | ms per pass | first token, s | prompt MB up | MB up / down per pass | dummy passes after the answer, s | tokens = native |
|---|---|---|---|---|---|---|---|---|---|
| off / 1 | 96 | 1 | 0.42 | 2361 | 5.0 | 31.9 | 0.73 / 1.22 | 0 | yes |
| attention / 1 | 48 | 1 | 0.80 | 1250 | 3.3 | 24.3 | 0.55 / 1.02 | 0 | yes |
| attention_down / 1 | 24 | 1 | **1.50** | 667 | 2.9 | 3.8 | 0.09 / 0.93 | 0 | yes |
| attention / 3 / engine | 48 | 1.63 | 1.23 | 1332 | 3.5 | 24.3 | 1.66 / 3.06 | 16.1 | yes |
| attention_down / 3 / engine | 24 | 1.63 | **2.29** | 714 | 3.3 | 3.8 | 0.26 / 2.80 | 8.7 | yes |
| attention_down / 4 / engine | 24 | 1.63 | 2.23 | 733 | 2.8 | 3.8 | 0.34 / 3.74 | 9.0 | yes |
| attention_down / 3 / lookup | 24 | 1.07 | 1.55 | 691 | 3.2 | 3.8 | 0.26 / 2.80 | 1.4 | yes |

Every reply Freivalds-checked (`freivalds_skipped: 0`), every mask row used once (137 rows for 32 tokens at 3
rows). Waits were 23-25 ms per trip: 20 of RTT, the rest the CPU provider and the relay.

**B. The patched browser core in headless Chromium** (wasm, simd128; `browser_rtt20_local*.json`), 24 tokens,
RTT 20 ms on a 20/100 Mbit/s line:

```bash
python experiments/browser-client/tools/reference.py --pack $PACK --assets /dev/shm/speed/assets --tokens 24 \
  --prompt "Write two sentences about the sea." --out /dev/shm/speed/ref.json
python benchmarks/shaped_link.py --listen 127.0.0.1:19443 --target 127.0.0.1:18556 --delay-ms 10 &   # 20/100 default
experiments/browser-client/speed/run_browser.sh <patched copy of browser-client> /dev/shm/speed/assets \
  /dev/shm/speed/ref.json 19443 11 24        # local mask 0, 3, 11
```

| `local` | trips per token | tokens/s | ms per token | wait per trip, ms | page work per trip, ms | head, ms | first token (36 rows), s | prompt MB up | MB up / down per token | tokens = native | first logits bit-identical |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (today) | 96 | 0.33 | 2998 | 30.5 | 0.24 | 43 | 21.5 | 26.1 | 0.74 / 1.23 | yes | yes |
| 3 (attention) | 48 | 0.58 | 1724 | 34.3 | 0.69 | 46 | 17.3 | 19.9 | 0.56 / 1.03 | yes | yes |
| **11 (attention + down)** | **24** | **1.11** | 899 | 33.2 | 2.35 | 44 | **7.7** | 3.1 | 0.09 / 0.94 | yes | yes |

3.4x the tokens/s and 2.8x sooner to the first token. The same page on loopback: 3.3 tokens/s at `local = 0`
(before the SIMD head), 5.6 at `local = 11`. With a GPU provider and a real path the arithmetic gives 1.47
(`model.py`); the gap to 1.11 is the CPU provider (2.5 ms per trip) and the relay.

**C. The patched core, native build of the same Rust source, driven through its C ABI** (`driver_*.json`):

```bash
python experiments/browser-client/speed/core_driver.py --lib /dev/shm/speed/target/release/libpgw_web_core.so \
  --assets /dev/shm/speed/assets --ref /dev/shm/speed/ref.json --port 18556 --local 11 --tokens 24 [--rows 3] [--tamper]
```

| run | trips per pass | tokens per pass | tokens/s | tokens = native | first logits bit-identical |
|---|---|---|---|---|---|
| local 0, loopback | 96 | 1 | 4.43 | yes | yes |
| local 3, loopback | 48 | 1 | 5.88 | yes | yes |
| local 11, loopback | 24 | 1 | 5.71 | yes | yes |
| local 11, RTT 20, unlimited | 24 | 1 | 1.44 | yes | yes |
| local 11, RTT 20, 20/100 | 24 | 1 | 1.13 | yes | yes |
| local 0, RTT 20, 20/100 | 96 | 1 | 0.35 | yes | yes |
| local 11, 3 rows, prompt lookup, chat prompt | 24 | 1.00 | - | yes | yes |
| local 11, 3 rows, prompt lookup, "repeat this sentence three times" | 24 | 1.77 | - | yes | yes |
| local 11, `--tamper` (one bit of a `gate_up` reply) | - | - | - | refused: `integrity_check_failed (code -1): the reply was not used` | |

The page's work per token at `local = 11` (native build): 81 ms for the trips and local products, 36 ms for
the head; in wasm 56 + 44 ms. With 3 rows the heads and local products triple (117 + 184 ms per pass natively),
which is why 2 rows is the better setting for chat.

## Rows per pass in the page (`?rows=N`, built and measured)

Options 2 and 3 of the table above are in the page. `?rows=2` (1 to 4; the default stays 1) sends a fixed
number of rows in every decode pass: the pending token, then drafted next tokens, then filler rows.

**What was built**

| where | what |
|---|---|
| `core/src/draft.rs` | the two draft sources, ported from the engine (`draft_source.py`): `LookupIndex` (prompt lookup; window 4096, n-grams 8 down to 1, the same work whatever is found) and `FeatureHeadDrafter` (the model's shipped int8 draft head on the last hidden state: 4 small products per drafted token), merged per position with the engine's public calibration table. `pgw_draft_load`, `pgw_draft_take`, `pgw_draft` |
| `core/src/local.rs`, `lib.rs` | `pgw_head_row` only after the last linear of a pass; `pgw_pass_keep` ends the pass (kept once); the last hidden state of every row is kept for the draft head and wiped with the conversation; a pass given up after its last linear puts the position back |
| `tools/export_assets.py` | the draft head as one more content-hashed file (`<fp8>-draft-000-<sha12>.bin`, 5.3 MB at 0.5B, format `pgw-web-draft-head/1`), listed under `draft` in the manifest with its SHA-256 and the SHA-256 of the pack's file it was made from. Not part of `total_bytes`: a page with one row never fetches it. `--draft-head none` leaves it out |
| `web/client.js`, `worker.js`, `app.js` | `?rows=N`, `?draft=lookup` / `none`; the decode loop, the dummy passes and their accounting. No new element in the page: the speed line shows the tokens/s of the answer as before |
| `tools/run.js` (scenario `rows`, 18 checks), `tools/run_rows.js`, `tools/run_provider.js` (scenario `rows`), `tools/run_structure.sh` (3 rows on every structure), `core/src/flow_tests.rs` (2 tests) | the checks and the measurements below |

The draft head is verified like every other file (SHA-256 against the manifest, then a format and shape check
in the core; with one flipped bit it is refused and nothing runs, M). It is used in memory mode only (it reads the
embedding rows, which streaming mode keeps outside the module); a streaming page drafts by prompt lookup alone.
A page whose manifest lists no `draft` still works: prompt lookup alone, same tokens, same schedule (M).

**Exactness.** A pass returns the model's own next token after every row (`pgw_head_row`, the same head and
the same sampling as with one row). Row `r + 1` is kept only if the draft fed to it equals the token the model
chose after row `r`; the token shown is always the model's, never the draft. Greedy: prompt ids, tokens and
first logits equal the native reference in every run of the table below and for 2 rows (head + lookup), 3 rows
(lookup), 2 rows in streaming mode (`tools/run.js`), on the provider's own browser channel
(`tools/run_provider.js`) and with 3 rows on the four synthetic structures, tied and untied head
(`tools/run_structure.sh`). The core test feeds right, wrong, missing and half-right drafts: the same tokens
and the same last logits every time.

**The privacy rule, as built.** The row count is `rows` in every decode pass and there is one decode pass per
generated token: an answer of N tokens takes N - 1 decode passes whatever the drafts did. The passes that are
left when the answer is complete run as dummy passes: `rows` filler rows (uniform random token ids, masked with
fresh mask rows like any row), the same work in the page (draft, every row's head, every row's choice), every
reply checked, nothing kept (`pgw_pass_keep(0)`).

* The visitor has the answer early. The dummy passes then run in the worker; the next message and "New chat"
  wait for them. Stop does not cancel them: a stopped answer of N tokens also gets its N - 1 passes (the
  engine's rule, `passes < len(generated)`). If the connection is lost during them, the passes that are owed
  are kept and run before the next message.
* Checked at the server, not in the page: the requests the dev server relayed equal
  `trips x (prompt passes + tokens - 1)` in every run (column "schedule fixed"), also after Stop.
* What the provider sees is therefore the prompt length and the answer length, as with one row, plus the
  public setting `rows`. It does not see which rows were drafts, fillers or kept.
* Never after a failed check: an integrity error stops the conversation and sends nothing more, as before.
  A tampered reply in a decode pass and in a dummy pass is refused and not used (M, `tools/run.js`).
* Masks: every row of every pass, kept or not, dummy or not, takes its own mask row, used once (M, core test:
  `rows x passes` rows of the gate_up masks). Wire format, provider code, checks: unchanged. No new
  cryptography.

What the rule cannot cover, stated plainly:

* **Closing the tab during the dummy passes.** The provider then sees fewer passes than the answer had tokens
  and learns a lower bound on how many drafts were right. The page cannot prevent it; the dummy passes take
  12-31 s after a 33-64 token answer on a 20/100 line (below). A reload is the same.
* **Timing inside the page.** Per pass the page does the same steps, but showing a token costs a little
  (decoding the text, a message to the screen thread), and the lookup reads a window that grows with the tokens
  so far: well under a millisecond per pass, against tens of milliseconds of network time per trip. Not
  measured as a channel; not zero.
* **The row budget.** The provider's browser channel counts rows: with `rows = 2` an account's daily budget
  lasts half as many tokens.

**Measured** (M): headless Chromium, `tools/run_rows.js`, the page as committed, greedy, up to 64 new tokens,
CPU provider on this box, `benchmarks/shaped_link.py` between page and provider. Prompts: chat ("Explain in a
short paragraph why the sky is blue.", 64 tokens), repeat ("Repeat this text exactly, then stop: ...", a
4-sentence text, 48 tokens), summary ("Summarise this text in two sentences: ...", 33 tokens). tok/s is what
the visitor sees: tokens after the first over the time until the answer was complete. A token costs one pass
of traffic (dummy passes included), so bytes per token are `rows` x the one-row figure.

```bash
python tools/reference.py --pack $PACK --tokens 64 --out /dev/shm/bc/ref_speed.json --case "..." --case "..." --case "..."
python ../../benchmarks/shaped_link.py --listen 127.0.0.1:19443 --target 127.0.0.1:18571 --delay-ms 10 --up-mbps 20 --down-mbps 100 &
node tools/run_rows.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref_speed.json --rows 2 --upstream ws://127.0.0.1:19443/pgw/v1/stream
```

| line Mbit/s | RTT ms | rows | tok/s chat / repeat / summary | tokens per pass | MB up / down per token | wait ms per trip | dummy passes after the answer, s | tokens = native | schedule fixed |
|---|---|---|---|---|---|---|---|---|---|
| 20/100 | 20 | 1 | 1.17 / 1.15 / 1.14 | 1.00 / 1.00 / 1.00 | 0.09 / 0.94 | 32.3 | - | yes | yes |
| 20/100 | 20 | 2 | 1.24 / 1.39 / 1.39 (+6% / +21% / +22%) | 1.37 / 1.57 / 1.52 | 0.18 / 1.87 | 38.6 | 19 / 19 / 12 | yes | yes |
| 20/100 | 20 | 3 | 1.06 / 1.38 / 1.15 (-9% / +20% / +1%) | 1.47 / 1.88 / 1.60 | 0.26 / 2.80 | 47.2 | 27 / 31 / 17 | yes | yes |
| 20/100 | 50 | 1 | 0.62 / 0.62 / 0.63 | 1.00 / 1.00 / 1.00 | 0.09 / 0.94 | 62.6 | - | yes | yes |
| 20/100 | 50 | 2 | 0.75 / 0.85 / 0.83 (+21% / +37% / +32%) | 1.37 / 1.57 / 1.52 | 0.18 / 1.87 | 68.6 | 31 / 31 / 20 | yes | yes |
| 20/100 | 50 | 3 | 0.70 / 0.90 / 0.75 (+13% / +45% / +19%) | 1.47 / 1.88 / 1.60 | 0.26 / 2.80 | 77.1 | 41 / 46 / 25 | yes | yes |
| 1000/1000 | 20 | 1 | 1.25 / 1.29 / 1.28 | 1.00 / 1.00 / 1.00 | 0.09 / 0.94 | 28.9 | - | yes | yes |
| 1000/1000 | 20 | 2 | 1.42 / 1.61 / 1.58 (+14% / +25% / +23%) | 1.37 / 1.57 / 1.52 | 0.18 / 1.87 | 32.4 | 16 / 16 / 11 | yes | yes |
| 1000/1000 | 20 | 3 | 1.32 / 1.73 / 1.46 (+6% / +34% / +14%) | 1.47 / 1.88 / 1.60 | 0.26 / 2.80 | 35.8 | 22 / 24 / 13 | yes | yes |
| 1000/1000 | 50 | 1 | 0.66 / 0.66 / 0.66 | 1.00 / 1.00 / 1.00 | 0.09 / 0.94 | 59.6 | - | yes | yes |
| 1000/1000 | 50 | 2 | 0.82 / 0.92 / 0.90 (+24% / +39% / +36%) | 1.37 / 1.57 / 1.52 | 0.18 / 1.87 | 62.6 | 28 / 29 / 19 | yes | yes |
| 1000/1000 | 50 | 3 | 0.80 / 1.02 / 0.87 (+21% / +55% / +32%) | 1.47 / 1.88 / 1.60 | 0.26 / 2.80 | 66.1 | 37 / 40 / 22 | yes | yes |
| 20/100 | 20 | 2 (lookup alone) | 0.98 / 1.38 / 1.07 (-16% / +20% / -6%) | 1.05 / 1.47 / 1.19 | 0.18 / 1.87 | 37.9 | 3 / 16 / 6 | yes | yes |
| 20/100 | 20 | 2 (sampled, temperature 0.7) | 1.16 / 1.70 / 1.32 | 1.26 / 1.92 / 1.47 | 0.18 / 1.87 | 38.3 | 14 / 24 / 10 | not compared | yes |
| 1000/1000 | 50 | 4 | 0.77 / 1.07 / 0.86 (+17% / +62% / +30%) | 1.50 / 2.14 / 1.68 | 0.35 / 3.74 | 69.3 | 41 / 49 / 25 | yes | yes |

Tampered reply refused: yes (decode pass and dummy pass, `tools/run.js` scenario `rows`; the conversation
stops, nothing more is sent). Raw outputs: `speed/results/rows_*.json`.

Reading it:

* **Tokens per pass** (head + lookup): 1.37 on chat, 1.5-1.6 on the two text tasks at 2 rows; 1.47 / 1.88 /
  1.60 at 3 rows; 1.50 / 2.14 / 1.68 at 4. The repository's benchmark has 1.43 for chat at 2 rows (R). The
  "repeat" answer is not a copy (the model writes "8 AM" for "eight in the morning"), so it stays far from 2.
  Prompt lookup alone: 1.05 on chat (slower than one row there, because the second row is paid for and almost
  never used), 1.47 on repeat. The draft head is what makes 2 rows pay on chat.
* **2 rows, 20/100 line**: chat +6 % at RTT 20 (1.17 -> 1.24 tokens/s) and +21 % at RTT 50 (0.62 -> 0.75);
  the text tasks +21 % and +32-37 %. On 1000/1000: +14 % / +24 % for chat, +23-39 % for the text tasks.
* **3 rows** lose to 2 on chat everywhere here and lose to 1 row on chat at RTT 20 on 20/100 (-9 %): a third
  row adds 0.94 MB down per pass (the wait per trip goes 32 -> 39 -> 47 ms) and a third head (39 ms), for 0.1
  more token per pass. 3 and 4 rows win only on the repeat prompt
  at RTT 50.
* **Why the gain is below the arithmetic of "Ranked options"** (1.47 -> 1.64 at RTT 20 on 20/100): each row
  adds 6-8 ms per trip on 20/100 (about 3.5 ms on 1000/1000: this CPU provider, the relay and the page's
  own work; the rest is the line), the second head costs 39 ms per pass, and this chat prompt gave 1.37
  tokens per pass instead of 1.43.
* **The dummy passes** take 12-19 s after the answer at RTT 20 and 20-31 s at RTT 50 with 2 rows (a third to
  a half of the passes). The next message waits for them, so a visitor who answers at once waits longer for
  the next first token than with one row: the whole turn (answer + dummy passes) has as many passes as with
  one row, and each is 20-30 % longer at RTT 20, 10 % at RTT 50.
* **Sampling** (the page's default, temperature 0.7): drafts are accepted a little less often on chat (1.26
  per pass); the schedule holds the same way. Tokens are not comparable with a greedy reference.

**Recommended default: 1 row.** `?rows=2` is the setting to offer as an option; 3 and 4 are not worth it at
0.5B.

* The condition for changing the default was a clear win at RTT 20-50 ms on a 20/100 line. At RTT 20 chat gains
  6 %, which a visitor does not notice; at RTT 50 it gains 21 % of 0.62 tokens/s.
* The price is paid by everyone, whatever the gain: twice the bytes (1.87 MB down per token instead of 0.94),
  twice the mask rows and the provider's row budget, 5.3 MB more to download, and 12-31 s after every answer
  in which the next message waits and closing the tab tells the provider something (above).
* A page far from the provider (RTT 50 and more) on a text task is where `?rows=2` earns its cost: +32-39 %.
  A GPU provider on a fast line moves the numbers towards the 1000/1000 rows of the table.
* All checks pass with rows on (below), so this is a judgement on speed and on the residuals above, not on
  safety. If the default is ever changed, change it to 2, with the head.

**Time per round trip in the page** (the work between a reply and the next request), localhost, RTT 0, M:

| rows | tok/s (visitor) | ms per pass | prepare, ms per trip | wait, ms per trip | of it provider | mask making during the wait | check + unmask, ms per trip | heads, ms per pass | drafts, ms per pass |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5.01 | 200 | 1.74 | 4.62 | 1.71 | 4.06 | 0.28 | 39 | 0.0 |
| 2 | 4.58 | 320 | 3.08 | 6.30 | 1.98 | 5.26 | 0.45 | 80 | 2.0 |
| 3 | 3.89 | 419 | 3.74 | 7.89 | 2.27 | 6.66 | 0.57 | 120 | 3.6 |

* One row: 6.6 ms per trip (1.7 prepare: the three local products, quantization, the mask; 4.6
  wait; 0.3 Freivalds, range check and unmasking) and 39 ms per pass for the LM head. Nothing was changed
  here, so there is no "after" figure.
* **Found, not changed:** in memory mode the page makes one unit of mask rows on the worker thread right after
  sending each request (4.1 ms). The reply cannot be handled before that unit ends, so at RTT 0 the
  wait is 4.6 ms where the provider needs 1.7: about 2.3 ms per trip, 55 ms per pass, a quarter of the
  pass on localhost. It costs nothing once the reply takes longer than the unit (RTT above about 5 ms; the
  waits at RTT 20 and 50 show no trace of it), which is every real visitor. Moving mask making to a worker in
  memory mode (as streaming mode does) would remove it; that is a change to how masks are made and not small,
  so it was left alone.
* The LM head is the largest single piece of page work (39 ms per row, already SIMD): a fifth of a pass on
  localhost, under 5 % at RTT 20. Computing the heads of several rows together would save little (the product
  is bound by memory traffic over the 136 MB table) and was not built.
* On localhost more rows are slower for the visitor (5.0 -> 4.6 -> 3.9 tokens/s): the page's own work per row
  (prepare, head) is then most of a pass. Rows pay only where the wait per trip dominates.
* WebSocket compression is already off; requests are one binary frame; nothing between reply and next request
  awaits anything but the reply. A reply is never used before its check, so nothing can be overlapped there.
* The draft sources cost 2 ms per pass at 2 rows (3.6 at 3).

## Adopting it (core owner, under an hour)

```bash
cd pgw/experiments/browser-client
patch -p1 < speed/core-speed.patch     # core/src/lib.rs (10 hunks), core/src/local.rs (new)
patch -p1 < speed/web-speed.patch      # client.js +2 lines, index.html +1, tools/run.js +1
cd core && cargo test --release        # 2 tests, one new: local product == unmasked remote product
```

If `lib.rs` has moved on and the patch does not apply, copy `speed/local.rs` to `core/src/local.rs` and make
these edits by hand (each is in the patch):

1. `pub mod local;` next to `pub mod float;`.
2. `State`: fields `local: u32` and `pub stat_local_rows: u64`, both 0 in `State::new`.
3. `make_checks` and `make_masks`: `if self.is_local(li) { return; }` first.
4. `masks_left`: the minimum over the linears that are not local (`usize::MAX` if none).
5. `trip_prepare`: after the `poisoned` and `pending` checks, `while self.is_local(self.stage) { let rc =
   self.local_step(); if rc != 0 { return rc; } }`.
6. `head`: move its body into `pub(crate) fn head_of(&mut self, t: usize) -> i32` (row `t` instead of the last
   row, no `stage += 1`); `head` calls `head_of(rows - 1)` and then `stage += 1`. Optional: the inner loop
   becomes `local::dot_i8_i16` (SIMD; 68 -> 42 ms per head).
7. JavaScript: after `pgw_init`, `ex.pgw_set_local(11)`. The trip loop does not change: `pgw_trip_prepare`
   runs the local linears and returns the next remote linear.

Then: `node tools/run.js ... --local 11` must print `trips_per_token: 24`, `tokens_equal_native: true`,
`first_logits_bit_identical: true`. If the assets are chunked now, only the weight offsets passed to
`pgw_add_linear` matter; `local.rs` reads weights through the same `w_off`.

Multi-turn chat on the kept KV cache works as before (the local linears touch no cache state of their own).

For rows per pass (wired into the page since, `?rows=N`, see "Rows per pass in the page"): build passes as `[pending, drafts.., filler..]` with exactly R
ids, call `pgw_head_row(r)` for every row, accept as in `core_driver.py`, then `pgw_pass_keep(accepted + 1)`
(`0` after a dummy pass). Make `R x tokens` mask rows. Keep the fixed-row, one-pass-per-token rule.

## Not safe or not ready

* Speculation with a row count or pass count that follows the drafts: leaks predictability. Not implemented.
* Prompt lookup in `core_driver.py` is a demo: its search stops at the first match, so its time depends on the
  text (client-side only). The page does not use it: `core/src/draft.rs` is the engine's `LookupIndex`, which
  does fixed work, and the engine's draft head.
* fused2 in a browser: no channel, no core support; a different model. Weeks.
* 7B in a page at all: weights above wasm32's 4 GB, seconds of single-thread work per token. Needs Memory64 or
  OPFS streaming and a threaded core before any schedule matters. Nothing at 7B was run here.
* A thin client without weights (pks-v3 masks) cannot use local linears for free: it would have to download
  the attention and `down` weights (0.5B: 149 MB of the 359; 7B: 2.7 of 6.5 GB). The attention pair alone is
  44 MB at 0.5B and 0.8 GB at 7B.
* The harness uses the engine's float LM head, the browser core the int8 head; both are local and neither
  touches the trip schedule. Each is compared with its own native reference.
* All timings are from one shared 4-vCPU box with a CPU provider; the RTT part carries over, the compute part
  does not.
