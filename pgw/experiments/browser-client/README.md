# Browser client: a page that is the PGW client (2026-12-07)

A visitor's **browser is the PGW client**: no installation; keys, masks and plaintext stay in the page; the
provider sees masked data only. This directory holds the page for a public preview link (Qwen2.5-0.5B), the
path for models too large for one WebAssembly memory (7B shapes), and their tests. It is a preview, **not a
product**, and has had no independent security review.

Marks: **M** measured here (4 shared vCPUs, CPU provider on localhost, headless Chromium), **R** from the
repository's docs or code, **A** arithmetic from R and M figures.

## State

* **0.5B runs and is exact.** Sign-up, chat, multi-turn on the kept KV cache, sampling, stop. With greedy
  decoding the prompt ids, the tokens (two prompts and a two-turn conversation) and the first step's logits
  (SHA-256) equal the native reference (M, 51 driver checks, all pass).
* **Local linears are the default** (`SPEED.md`): the page computes qkv, o and down itself from the public int8
  weights, the provider computes gate_up only: 24 round trips per token at 0.5B (28 at 7B) instead of 96 (112).
  `?local=0` keeps the old schedule. Masks, checks and wire format are unchanged.
* **Several rows per pass is an option, off by default** (`?rows=2`, `SPEED.md` "Rows per pass in the page"):
  the page drafts the next tokens (prompt lookup, and the model's 5.3 MB draft head when the manifest lists
  it), sends a fixed number of rows in every decode pass and keeps the drafted tokens the model confirms. The
  tokens are the same (M). The schedule does not follow the drafts: one decode pass per generated token, the
  rest as dummy passes after the answer; the next message waits for them.
* **"No model download" is an option at sign-up, off unless the server offers it** (`MODES.md`): the page
  fetches 7.4 MB of small tables plus hint files and no weights; all four linears of a layer and the LM head
  run at the provider (97 round trips per token at 0.5B), and the masks, the check values and the embedding
  rows come from a *remote weight source* (`web/ndm.js`, the no-download-masks design, **unreviewed**; `NDM.md`).
  It is exact against the real source and a local CPU provider (M: 8 tokens and first logits equal the native
  reference, `tools/run_thin.js --provider`, 9 checks) and against a development-only test double of that
  source (M, 31 checks). The provider's work for the masks is the open cost (`NDM.md` section 6).
  The default, the full download, is unchanged.
* **Fail closed.** Every model file is checked against the manifest's SHA-256 before use (a file with one
  flipped bit is discarded, nothing runs, the download resumes on the next visit). A tampered reply fails its
  Freivalds check, is not used, and the conversation stops. A mask row is used once: cursors only grow, they
  advance before anything is sent, rows are wiped after use, and "New chat" keeps the cursors.
* **Two ways to hold the model.** *memory* (below 1.5 GB: files in the Cache API, everything in one wasm
  memory) and *streaming* (files in the browser's private file system (OPFS), never whole in wasm; head and
  check values built by streaming; masks made by background workers, each with its own seed from
  `crypto.getRandomValues`; local linears in workers that each hold a range of output rows). `?stream=1` forces
  streaming; the tests run 0.5B through it and it is exact (M). A synthetic model with 7B layer shapes (6 of 28
  layers, 2.5 GB) loads through it (M, `tools/run_synth.js`).
* **Real 7B runs and is exact on one prompt** (measured by the coordinator on a cloud machine against a GPU
  provider, `tools/run_public.js`, not here): tokens and first logits equal the native reference, 1.93
  tokens/s at 8.5 ms per trip, first token 5.5 s, browser 5.3 GB. Its first run gave wrong tokens: see
  "The LM head and the final norm".
* **Structures 0.5B does not have are tested** with small random packs against the native reference
  (`tools/run_structure.sh`, M): a head of its own, head_dim 128, other ratios of heads to key/value heads,
  sizes that are not multiples of 16.

Measured, localhost, 0.5B (M): 5.5 tokens/s (4.4-5.6 across runs), 0.09 MB up and 0.94 MB down per token, first
token 1.1-2.0 s, first visit 636.9 MB and ready in 7.5-9.4 s, return visit ready in 5-6 s with no model bytes
fetched, wasm memory 0.9-1.0 GB (streaming: 287 MB in the client plus the workers), two tabs 4.4 + 4.5 tokens/s.
Away from localhost the speed is about `1 / (24 x round-trip time)`: `SPEED.md` measured 1.13 tokens/s at RTT
20 ms on a 20/100 Mbit/s line.

## What is here

| path | what |
|---|---|
| `core/` | `pgw-web-core`: the client as one wasm module (C ABI, no wasm-bindgen). Reuses `rust/pgw-core-rs` (seed expansion, ring, Freivalds). `local.rs`: local linears and rows per pass; `draft.rs`: the draft sources. `switch.rs`: linears whose masks and check values come from a remote weight source; `ndm_core.rs`: the remote LM head and the `pgw_ndm_*` source of the no-download-masks experiment (`rust/pgw-ndm`, NDM.md, unreviewed). `cargo test --release`: 20 tests |
| `web/` | the page: `index.html`, `style.css`, `favicon.svg`, `app.js` (screens), `worker.js` + `client.js` (the client, in a Web Worker), `store.js` (verified files), `maskworker.js`, `localworker.js`, `tokenizer.js`, `pgw_web_core.wasm` (committed; `BUILD.md` has the build command and hashes). No inline script, no third-party host |
| `tools/export_assets.py` | pack -> public model files in 16 MB pieces + `manifest.json` (file, bytes, SHA-256, model, ring, pack fingerprint); also the model's shipped draft head, if there is one, as one more file (`manifest.draft`) |
| `tools/reference.py` | native reference tokens and logits hashes (gateway engine, `PlainBackend`) |
| `tools/devserver.js` | development server with the `/c/` contract (sign-up, config, assets, WebSocket relay to a compute service) |
| `tools/run.js` | headless Chromium checks against the dev server; `tools/run_public.js`: the same comparison against a deployed URL |
| `tools/run_rows.js` | `?rows=N` in headless Chromium: exactness, the fixed schedule (requests counted at the server) and the speed figures of `SPEED.md` |
| `MODES.md`, `tools/run_thin.js`, `tools/rws_double.js`, `tools/rws_double_server.js` | the mode without a model download: the interface of the remote weight source, the development-only test double (served only by `tools/devserver.js --rws-double`), its checks and measurements |
| `tools/synth_assets.py`, `tools/run_synth.js`, `tools/bench_shapes.js` | load test and kernel timings at a large model's shapes, no pack needed |
| `tools/synth_pack.py`, `tools/run_structure.sh` | exactness on other model structures: small random packs (real pack format, real tokenizer) run by the native engine, a CPU provider and the page; tokens and first logits must be equal |
| `tools/check_final_norm.py` | the core's final norm against torch on this machine, bit for bit |
| `SPEED.md`, `speed/` | the round-trip study that led to local linears |

## Reproduce

```bash
cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
# provider (CPU, loopback, no credentials: development only)
PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18571 PGW_SERVICE_DEVICE=cpu \
  PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' python -m pgw.cli service serve &
cd experiments/browser-client
python tools/export_assets.py --pack $PACK --out /dev/shm/bc/assets
python tools/reference.py --pack $PACK --tokens 24 --out /dev/shm/bc/ref.json \
  --case "What is the capital of France? Answer in one word." --case "Write two sentences about the sea." \
  --case "Name one large city in Italy.|||What country is it in? One word."
(cd core && CARGO_TARGET_DIR=/dev/shm/bc/target cargo test --release)
tools/build.sh                                   # only after a change in core/
node tools/run.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref.json \
  --upstream ws://127.0.0.1:18571/pgw/v1/stream  # [--only main,reload,stream,two_tabs,tamper,limits,corrupt_asset,picker,rows,phone]
tools/run_structure.sh                           # other model structures (own provider on --port, 4 small packs, a few minutes)
python tools/check_final_norm.py                 # the final norm against this machine's torch
```

The page takes test options in the URL: `temperature, top_p, top_k, max_tokens, chunk, logits=1, torchvec,
stream=1, local, workers, lworkers, model, rows` (1 to 4 rows per decode pass; default 1), `draft` (`lookup`:
do not fetch the draft head; `none`: filler rows only), `mode` (`thin`: the mode without a model download,
refused unless the server offers it; `MODES.md`).

## What a server must host

Under `/c/` (all with COOP same-origin, COEP require-corp, CORP same-origin and the CSP of the contract):

* `/c/` -> `web/index.html`, and next to it `app.js client.js favicon.svg localworker.js maskworker.js
  pgw_web_core.wasm store.js style.css tokenizer.js worker.js` (wasm as `application/wasm`). Not immutable:
  the page is trusted anew at each visit. Their bundle SHA-256 is in `web/BUILD.md` and under "About this preview".
* `/c/assets/` -> every file of the export directory, flat: `manifest.json` (**not** immutable, `no-cache`) and
  the `<fp8>-<group>-<nnn>-<sha12>.bin` pieces (immutable; the name carries the hash). 0.5B: 41 pieces, 636.9 MB,
  plus `<fp8>-draft-000-<sha12>.bin` (5.3 MB), which only a page opened with `?rows=N` fetches.
* `/c/config`, `/c/signup`, `/c/stream` as in the contract.

Asked of the contract, all optional: `limits` keys `max_prompt_tokens`, `max_new_tokens`, `max_context_tokens`
(the page falls back to 256 / 200 / the manifest's `max_pos`); `/c/config` may add
`"models":[{"model","ring","manifest"},...]` to offer more than one model (the first is the default); the
provider writes it when `PGW_BROWSER_MODELS` is set (`docs/operations/browser-client.md`, "Several models").

## The LM head and the final norm (what the first 7B run found)

* **LM head.** The page used to derive the int8 head from the embedding table. That is the model's head only
  when `tie_word_embeddings` is true (0.5B, 1.5B). Qwen2.5-7B has an `lm_head` tensor of its own, so the first
  real 7B run gave garbage with everything else right (prompt ids equal, no failed check, the same text with
  every `?local`). Now `export_assets.py` writes the engine's int8 head (`quantize_head` of the pack's
  `lm_head`) as a `head` blob (vocab x hidden bytes: 545 MB at 7B) with its scales and `arch.tied_head`; the
  core takes it with `pgw_head_rows_i8` / `pgw_head_scale` and computes the row norm itself. A manifest that
  says untied without a `head` blob is refused; a manifest without `tied_head` (exported before this) is
  treated as tied, so **assets of an untied model must be exported again**.
* **Final norm.** The reference leaves the final RMSNorm to torch. The core's emulation of torch's float32
  sum reduced the lanes in the wrong order and assumed 16 lanes; about one row in five differed from torch in
  the last bit of the logits (never in the token in any test; real 0.5B rows happened to agree). It now
  follows torch (elements after the last whole vector, then the lanes in order) and the default is 8 lanes:
  480 random rows of 12 lengths have torch's bits (M, torch 2.15, a CPU with AVX-512;
  `tools/check_final_norm.py`). Another torch build may use another lane count: `?torchvec=`.
* Nothing else in the page is taken from 0.5B: every shape comes from the manifest (R, code read; M for the
  structures of `tools/run_structure.sh`).

## 7B

There is no 7B pack or provider here; the real run was made elsewhere (see "State"). Here: the code path
(streaming, exact on 0.5B and on the synthetic structures) and a load at 7B shapes. Hard limits a browser sets: one wasm memory is 32-bit (4 GB), so weights can never sit in one
memory beyond about 3B: hence OPFS files, an int8 head (545 MB at 7B, a file of its own there) and local-linear weights split across
workers; storage quota (Chromium grants up to about 60 % of the disk; the picker reads
`navigator.storage.estimate()` and refuses a model that does not fit); phones are out for 7B (memory).

```bash
# (a) public files of a 7B pack, into the same flat directory as the 0.5B files (about 8.2 GB, a few minutes)
python tools/export_assets.py --pack <7B pack> --out <assets dir> --manifest-name manifest.qwen2.5-7b-instruct.json
#     then list it in /c/config: "models":[{0.5B entry},{"model":"qwen2.5-7b-instruct","ring":"K32A12C27",
#     "manifest":"/c/assets/manifest.qwen2.5-7b-instruct.json"}]; the provider must serve the 7B pack on that ring
# (b) native reference, on any machine with the pack
python tools/reference.py --pack <7B pack> --tokens 8 --case "What is the capital of France? Answer in one word." --out ref7b.json
# (c) headless run against the public link; exit code 0 only if prompt ids and tokens equal the reference
node tools/run_public.js --url https://HOST/c/ --email you@example.com --model qwen2.5-7b-instruct \
  --ref ref7b.json --profile /data/pgw-profile                   # --torchvec N only if check_final_norm.py asks for it
```

(d) Test machine: 8 cores, 16 GB memory, 20 GB free disk for the browser profile (the files take 8.2 GB), Node
with Playwright's Chromium. Expectations written before the real run (A from M at these shapes, one mask
worker and two local-linear workers; the download is 0.55 GB larger since the head has its own file):

| | 7B expectation | from |
|---|---|---|
| first-visit download | 7.6 GB: 11 min at 100 Mbit/s, 1-2 min at 1 Gbit/s (hashing and writing ran at 170 MB/s here) | M synthetic |
| every start | 1-2 min: read and hash 7.6 GB, head 6 s, check values 30 s (1.07 s per layer), load 2.7 GB into the local workers | M synthetic, A |
| memory | client wasm about 1.2 GB, local workers 2.7 GB, mask worker 0.3 GB: 5-6 GB for the browser | M 0.8 GB client and 2.7 GB browser at 6 layers, A |
| masks | 0.58 s per token on one thread (gate_up only), in the background; 64 tokens of masks kept ready (297 MB) | M `bench_shapes.js` |
| page work per token | local linears 0.46 s on one thread (0.23 s on two workers), head 0.17 s | M `bench_shapes.js`, A |
| bytes per token | 0.40 MB up, 4.24 MB down | A |
| tokens/s, 1 Gbit/s line | RTT 5 ms: 1.6; 20 ms: 1.0; 50 ms: 0.5 | A: 28 x (RTT + 1 ms) + 0.40 s + transfer |
| tokens/s, 20/100 Mbit/s line | RTT 5 ms: 0.9; 20 ms: 0.65; 50 ms: 0.4 | A |

One mask worker makes a token's masks in 0.58 s, so above about 1.7 tokens/s a second worker is needed
(`?workers=2`). Not tested at 7B: more than one prompt, multi-turn, sampling, a return visit, other
browsers, OPFS quota on small disks.

## Remaining risks for a public link

* The page's code is served by us and trusted at each visit; the manifest is fetched from the same server and
  is not pinned in the bundle. A changed server can change both. The bundle SHA-256 shown on the page only helps
  a visitor who compares it with `web/BUILD.md` out of band.
* No independent security review. The provider still sees network address, timing, lengths, and the email.
* The dev server's test hooks (`tamper+`, `budget+`, `busy+` email prefixes) exist only in `tools/devserver.js`.
* Only headless Chromium was tested. Safari: `connect-src 'self'` has not always covered `wss:` on the same
  host; workers started from a worker and OPFS sync handles need recent versions. Phones: 1 GB of wasm memory
  at 0.5B may be refused or the tab killed.
* Mask workers draw independent seeds from `crypto.getRandomValues`: same derivation as the core, not reviewed.
* A visitor at 0.5B downloads the whole public model (637 MB): their device could run it alone.

The sections below are the record of the first feasibility spike (96 round trips per token, greedy only);
figures there predate local linears.

## Findings

### 1. What the client needs at run time

* Native client: Python 3.11+, torch (CPU tensor work), numpy, tokenizers/transformers, cryptography, httpx,
  msgpack; `pgw_fast` for the trip engine and the pinned float path (R: `pyproject.toml`, `engine/model.py`).
* A browser needs none of it. Data (public, cacheable): tokenizer 7 MB, embeddings as bfloat16 (lossless, the
  checkpoint is bf16; M: every float32 value has 16 zero low bits) 272 MB at 0.5B, norms/scales/biases/RoPE table
  1.8 MB, and for this prototype the int8 weights, 359 MB. The embedding table cannot be fetched row by row: the
  rows requested would reveal the tokens.
* Embeddings (A, vocab x hidden x 2 B): 0.27 / 0.47 / 0.62 / 1.09 GB at 0.5B / 1.5B / 3B / 7B. This is a floor on
  the first-visit download for any exact design.
* Two float steps of the native reference are torch's, not pinned: the final RMSNorm (torch's float32 sum order
  depends on the build the CPU selects) and the RoPE table (`torch.cos/sin`). The spike emulates torch's AVX-512
  sum order (matches this box bit for bit) and ships the table as a public file. A product should pin both.

### 2. Transport

* Today: native TLS lane (client certificate), HTTP/2 + msgpack, and the WebSocket compute channel
  `/pgw/v1/stream` (R: SPEC 6.2). A browser can use only the last. It works unchanged from a page (M); a missing
  `PGW-Protocol` header is accepted.
* Gaps, none of which changes what the provider sees:
  * a browser cannot set `Authorization` on a WebSocket and cannot present our client certificate. The service
    refuses to start without credentials (`error [config]: no tenant credentials configured: set tokens_file
    and/or mtls_tenants_file (or allow_unauthenticated for development)`); the spike ran with
    `PGW_SERVICE_ALLOW_UNAUTHENTICATED=true` on loopback;
  * the web listener (`service/web_listener.py`) answers every non-platform path 421 and refuses WebSocket
    upgrades;
  * the provider's certificate chains to our private CA, which the SDK key pins. A browser needs a publicly
    trusted certificate and a DNS name (and `wss://`, since the page is https).

### 3. Masks: what a thin client would need (R, code read; nothing built)

* `pks-v3`'s compact hint `c1` is a function of the public weights, the public upload seed `a_seed` **and the
  client's private `ks_seed`** (`hemask/pks.py`, `research/reviews/pks-v3-adversarial-review.md` F13:
  "`ks_seed` never leaves the customer"). So it is **not** public data and cannot come from a CDN as designed.
* Building it needs either the weights and a GEMM of `m x n x 4096` multiply-adds mod 2^56, or the provider
  streaming `H` (7 bytes x 4096 per output row: about 9 GB at 0.5B, 44 GB at 7B) plus the weights for the check
  (`research/reviews/pks-v3-provider-hint.md`). Neither fits a first visit.
* The check values (`u^T W8` online, `v W8` for the 40-bit self-check of provider-made masks) need one pass over
  the int8 weights on the client (`factory_weights="stream"`): 0.36 / 6.5 GB at 0.5B / 7B, not stored.
* Hint size if it were servable (A, 1.5 KB per output row): 0.47 / 0.99 / 1.59 / 2.14 GB at 0.5B / 1.5B / 3B / 7B.
* Per-slot client work natively: 7.3 ms at 0.5B, 32.3 ms at 7B with AVX-512 IFMA (R). In wasm (no IFMA, 64-bit
  products): unmeasured; `rust/pgw-pks` uses x86 intrinsics and was not ported.
* Proposal, **unreviewed design, needs a cryptographer**: derive `ks_seed` (the key-switching key's `a`-parts) and
  `a_seed` from public nothing-up-my-sleeve hashes (the repo already has the opt-in common `a_seed`, review
  question Q8). The hint is then one public object per model, checkable by anyone and pinned by hash in the page.
  Assumption: ring-LWE with public `a`-parts shared by all users (textbook key-switching keys have a public
  `a`-part; the multi-user precomputation question of Q8 now applies to both seeds). The provider newly sees:
  `k` and hence `c1`, i.e. a complete RLWE ciphertext of each mask block instead of its `c0` half. Not shown safe
  here. The check values would still need the weight pass.
* Rejected on paper: reusing a mask or a pool of masks combined linearly (related masks), reusing the upload
  secret or reply key across linears, treating activations as noise.

### 4. Speed (A unless marked)

Bytes per decoded token, K32, local head: 0.5B 0.73 MB up / 1.22 down (M: 0.739 / 1.229); 1.5B 1.52 / 2.58;
3B 2.47 / 4.13; 7B 3.33 / 5.56 (R: 3.3 / 6.2 with the masked head); 7B fused2 4.2 / 7.0 (R). pks-v3 masks add per
slot 1.93 + 1.37 MB at 0.5B and 6.60 + 6.26 MB at 7B (R) unless made while idle.

`tok/s = tokens per pass / (trips x (RTT + 0.3 ms) + rows x (up / uplink + down / downlink))`:

| model | line up/down Mbit/s | bandwidth bound | RTT 5 ms | RTT 20 ms | RTT 50 ms | RTT 20 ms, 4 tokens per pass |
|---|---|---|---|---|---|---|
| 0.5B (96 trips) | 20/100 | 2.6 | 1.1 | 0.43 | 0.19 | 1.0 |
| 0.5B | 100/100 | 6.4 | 1.5 | 0.48 | 0.20 | 1.5 |
| 0.5B | 1000/1000 | 64 | 1.9 | 0.51 | 0.21 | 2.0 |
| 1.5B (112) | 20/100 | 1.2 | 0.71 | 0.32 | 0.16 | 0.63 |
| 1.5B | 100/100 | 3.1 | 1.1 | 0.38 | 0.17 | 1.0 |
| 3B (144) | 100/100 | 1.9 | 0.77 | 0.29 | 0.13 | 0.72 |
| 7B (112) | 20/100 | 0.56 | 0.42 | 0.25 | 0.13 | 0.36 |
| 7B | 100/100 | 1.4 | 0.77 | 0.34 | 0.16 | 0.69 |
| 7B | 1000/1000 | 14 | 1.5 | 0.43 | 0.18 | 1.5 |
| 7B fused2 (56, K40) | 1000/1000 | 11 | 2.6 | 0.82 | 0.34 | 2.5 |

* RTT binds on fast lines, the 20 Mbit/s uplink binds at home from 1.5B up. With pks-v3 masks made during the
  answer the bandwidth bound drops to about 0.4x (0.5B on 20/100: 0.79 tok/s).
* Prompts are the worst case: every prompt row costs a token's bytes in one pass. 0.5B: 41 rows moved 29.7 MB up
  (M): 12 s on a 20 Mbit/s uplink (A). 7B, 128 rows: 426 MB up, 170 s at 20 Mbit/s, 3.4 s at 1 Gbit/s (A).
* Wire width (R + A): at K32A12C27 the client needs `W8 x mod 2^29` (|yq| <= 2^27, sign, one spare bit); the three
  extra bits only feed the ring Freivalds check (3 bits per vector). With the prime-field check (`p31`, SPEC 5.1,
  which works on the unmasked value) a 29-bit ring would do: 9 % fewer bytes both ways. The provider would see
  fewer bits of the same uniform values (a wire and parameter change, K is a multiple of 8 today). Replies
  truncated to 29 bits are a pure encoding change. pks-v3 replies are already switched down to 35-36 bits (R).
* Where the bytes go: `gate_up`'s reply (2 x intermediate) is 64 % of the download and `down`'s input 67 % of the
  upload at 0.5B. The SiLU between them is evaluated in plaintext by the client, so both cross the wire. I know
  no exact way around it inside this protocol.
* Transport: one message is in flight at a time, so WebSocket has no head-of-line problem and parallel
  connections or WebTransport streams do not help decoding. They could stripe a prompt pass. A browser cannot
  choose its congestion controller either way.
* Batch mode (many jobs as rows of one pass): RTT stops mattering and the line's bandwidth bound applies: 2.6
  tok/s in total at 0.5B on 20/100, 64 on 1G/1G, then browser CPU (about 20 ms of client work + 65 ms head per
  row and token on one thread, M).
* Speculation is in the page as `?rows=N` (`SPEED.md`, "Rows per pass in the page"). Not examined: fused2 in the
  browser core.

### 5. Scorecard against Bel-0 (Llama 3.1 8B, 1.7 tok/s, 4.8 s to first token, 128/513 tokens, ~0.5 MB per request)

* (a) 7B above 1.7 tok/s needs fused2 + 4 tokens per pass on about 1 Gbit/s both ways at RTT <= 20 ms (2.5), or
  one token per pass at RTT <= about 4 ms (A). A 20 Mbit/s uplink gets 0.25-0.36 tok/s at any RTT up to 20 ms (A).
* (b) First token for a 128-token prompt at 7B: 3.4 s of upload + 112 x RTT at 1 Gbit/s (5.7 s at RTT 20 ms);
  170 s at 20 Mbit/s up (A).
* (c) Conversation memory works by construction (the KV cache is in the page; only new rows are sent). Longer
  prompts work but cost bytes linearly. Many visitors share one GPU (rows are batched; R).
* (d) First visit at 7B: 1.09 GB of embeddings plus 2.14 GB of hint (if the hint becomes public) or 6.5 GB of
  weights. At 0.5B: 0.64 GB, 51 s at 100 Mbit/s (A), then 5 s (M).
* (e) Per-visitor key: 32 bytes from `crypto.getRandomValues`, under 1 ms; every visitor has their own (M).
* Bel-0 stays ahead on traffic per request (0.5 MB against megabytes per token), on client work and download,
  and on speed for any visitor without a fibre line near the GPU. We are ahead on per-visitor keys, exactness
  (bit-identical to the plaintext int8 model), integrity checks, conversation memory and GPUs per visitor.

### 6. Security of a browser client (state it on the page)

* **The visitor trusts the page we serve, on every visit.** A changed script could send the prompt anywhere. This
  is weaker than an installed SDK. Mitigations and their limits: subresource integrity and a strict CSP stop a
  CDN or injected script, not us; a published bundle hash and reproducible build let others audit, but a visitor
  does not check; an installed PWA or extension pins the code until it updates. None makes the web server
  untrusted.
* Keys: one 32-byte seed from `crypto.getRandomValues`, expanded with HKDF-SHA256 + ChaCha20 (`pgw-core-rs`),
  held in wasm memory only, never stored; closing the tab destroys it. Mask rows are wiped after use.
* This spike does **not** verify the downloaded files against the model fingerprint (the native client does):
  the page must pin SHA-256 hashes of every file. A wrong weight or embedding file is otherwise undetected.
* Constant time: wasm gives no guarantees (JIT tiers); the checks here have no early exit on secret data, the
  capped quantizer's retry loop depends on the activation (as in the native path). Timing is visible to the
  provider only as request spacing.
* The provider sees what it sees today: uniform `x_hat`, linear ids, row counts, timing, the visitor's address.
* Not reviewed by anyone. pks-v3 remains pending external review (R).

