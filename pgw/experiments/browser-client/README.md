# Browser client: feasibility spike (2026-12-07)

Question: can a visitor's **browser be the PGW client** (no installation; keys, masks and plaintext only in the
page; our servers see masked data only)? This directory is a time-boxed spike, **not a product**.

Marks: **M** measured here (4 shared vCPUs, CPU provider on localhost, headless Chromium), **R** from the
repository's docs or code, **A** arithmetic from R and M figures.

## Verdict

* **Feasible, and it runs.** Qwen2.5-0.5B generates in headless Chromium against the unmodified compute service
  (`/pgw/v1/stream`, WebSocket): prompt token ids equal the native tokenizer's, generated tokens equal the native
  engine's (24 of 24, and a 2-token answer), and the first step's 151,936 logits are **bit-identical**
  (SHA-256) (M). A reply with one flipped bit is refused by the Freivalds check before it is used (M).
* **Architecture: (b) a Rust core compiled to WebAssembly with a thin JavaScript shell.** 100 KB of wasm, no
  wasm-bindgen, no Emscripten. It reuses the audited `rust/pgw-core-rs` unchanged (seed expansion, ring, Freivalds)
  and the pinned float kernels of `pgw-fast` (copied: `layer.rs`, `attn.rs` v1). (a) Pyodide is out: the client
  path imports torch (`pyproject.toml` base dependencies: numpy, torch, cryptography, pydantic, msgpack,
  safetensors, httpx, transformers, tokenizers, jinja2), and `pgw-fast` links pyo3, rustls and AWS-LC. (c)
  TypeScript/WebGPU would re-derive the bit-exact float path for no gain: the client's float work is 0.2 ms per
  round trip (M).
* **Speed is set by the network, not by the browser.** Localhost: 4.0-4.4 tokens/s at 0.5B, of which the browser
  spends 0.2 ms per round trip plus 65 ms per token on the LM head; the rest is the CPU provider and the socket
  (M). Over a WAN (A, same formula as `benchmarks/wan_model.py`; R: 0.35 tok/s measured natively at RTT 20 ms on
  100/20 Mbit/s): 0.5B about 0.45 tok/s at RTT 20 ms, 1.1-1.5 at RTT 5 ms. 7B: 0.25-0.34 tok/s at RTT 20 ms.
* **The thin client the owner asked for ("virtually no work", no weights in the page) does not exist yet.** See
  "Masks" below: `pks-v3`'s hint is per client today (it depends on a private seed), building it needs the weights
  or tens of GB of streaming, and the check values need one pass over the weights. This prototype makes masks with
  the `plain` scheme in the page (74 ms per mask slot at 0.5B, single thread, M), which needs the 359 MB of public
  int8 weights and costs the page as many integer multiply-adds per token as running the int8 model itself.
  That is honest to state on the page: at 0.5B the visitor's device could run the model alone.

## What is here

| path | what |
|---|---|
| `core/` | `pgw-web-core`: the client as one wasm module (C ABI). Embedding, RMSNorm, RoPE, attention, SiLU (pinned formulation), capped quantization (K32A12C27), masking, Freivalds (7 vectors) + range check before use, unmask, int8 LM head, greedy. Single-use masks: monotonic cursors, rows wiped when used; any failed check poisons the state |
| `web/` | `index.html` (minimal chat), `client.js` (fetch, WebSocket, msgpack framing), `tokenizer.js` (byte-level BPE + ChatML template) |
| `tools/reference.py` | the native reference (gateway engine, `PlainBackend`, `float_ops="native"`, int8 head) and the export of the public files the page downloads |
| `tools/run.js` | static server with cross-origin isolation headers + headless Chromium driver, compares with the reference |

## Reproduce

```bash
cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
# provider (CPU, loopback, no credentials: development only)
PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18555 PGW_SERVICE_DEVICE=cpu \
  PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' python -m pgw.cli service serve &
# native reference + public files
python experiments/browser-client/tools/reference.py --pack $PACK --assets /dev/shm/bc/assets --tokens 24 \
  --prompt "Write two sentences about the sea." --out /dev/shm/bc/ref2.json
# wasm (rustup target add wasm32-unknown-unknown)
cd experiments/browser-client/core && cargo test --release && \
  CARGO_TARGET_DIR=/dev/shm/bc/target RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown && cd ..
node tools/run.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref2.json --tokens 24 \
  --prompt "Write two sentences about the sea." \
  --wasm /dev/shm/bc/target/wasm32-unknown-unknown/release/pgw_web_core.wasm
node tools/run.js --assets /dev/shm/bc/assets --tokens 4 --tamper --wasm ...     # must fail closed
```

Output (M, abridged):

```text
"text": "The sea is vast and boundless, a vast expanse of blue and white, where the waves crash against the shore"
"prompt_ids_equal": true, "tokens_equal_native": true, "first_logits_bit_identical": true
"decode": {"tokens": 23, "trips_per_token": 96, "tok_per_s": 4.37, "ms_per_token": 228.6,
           "client_ms_per_trip": 0.194, "head_ms_per_token": 65, "wait_ms_per_trip": 1.51,
           "provider_ms_per_trip": 0.791, "up_MB_per_token": 0.739, "down_MB_per_token": 1.229}
first prompt ("capital of France", 41 prompt rows): startup 5.2 s after a 640 MB download from localhost
  (int8 head 1.7 s, check values 2.2 s), 48 mask slots 3.5 s, first token 2.2 s (29.7 MB up, 49.9 MB down),
  wasm memory 913 MB, JS heap 37 MB, crossOriginIsolated true
--tamper: "ok": false, "error": "Error: integrity_check_failed (code -1): the reply was not used"
```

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
* Not examined: fused2 and speculation in the browser core (the engine's `draft_source.py`).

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

## Remaining work (ordered)

1. Provider: anonymous browser channel on the web listener (session token without an account, WebSocket route,
   Origin check, per-address rate / concurrency / token caps, static files with COOP/COEP and immutable caching),
   public TLS certificate. About 4 h. The provider's part is built: `pgw.service.browser_channel`
   (`PGW_BROWSER_CLIENT=1`, paths under `/c/` on the web listener, sign-up with an e-mail address instead of no
   account at all; `docs/operations/browser-client.md`). The public certificate is the front's (nginx, CloudFront).
2. Page: pinned SHA-256 of every model file, Cache API / OPFS caching, a Web Worker around the core, multi-turn
   chat on the kept KV cache, sampling beyond greedy, masks made while the visitor types. About 4 h.
3. End-to-end tests in headless Chromium in CI (`tools/run.js`): tokens, tamper, two tabs, reload. About 2 h.
4. Pin the final norm and RoPE table in the native reference. About 2 h plus a reference change.
5. Thin client: port the `pks-v3` client kernels to wasm, measure per-slot work, decide the public-hint question
   with a cryptographer, weight-streaming check values. Weeks, with a review in the path.
6. fused2, speculation and a narrower wire in the browser core. Weeks.
