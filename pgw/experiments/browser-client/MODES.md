# Browser client: the mode without a model download (2026-12-07)

**Unreviewed design.** The cryptography this mode rests on is `docs/research/no-download-masks.md`: nobody outside
has reviewed it, and the page says so wherever it offers the mode. Everything measured here was measured with a
**test double** that protects nothing (below). The real source is `web/ndm.js` + `NDM.md` (another branch).

Marks: **M** measured here (4 shared vCPUs, CPU provider on localhost, headless Chromium), **R** from the
repository, **A** arithmetic.

## The interface: a remote weight source

One ES module, `web/ndm.js`, loaded by the client worker with `import('./ndm.js')` only when the visitor chose
the mode. `open(ctx) -> Promise<source>`, `ctx = { meta (the manifest), base ('/c/'), token (session token),
wasmUrl, hint(name) -> Promise<Uint8Array> }` (`hint` returns a hint file the page has checked against the
SHA-256 in the manifest). `lin` is an index into `manifest.linears` (4 per layer: qkv, o, gate_up, down), or
`4L` for the LM head (the provider's masked linear `<layers>.lm_head`, vocab x hidden).

| call | returns | contract |
|---|---|---|
| `source.masks(lins, rows)` | per `lin`: `{ r: Uint32Array(rows*n), wr: Uint32Array(rows*m) }` | `rows` single-use mask rows: `r` uniform in `Z_2^32`, `wr = W8 r mod 2^32`. `r` never leaves the page in the clear; every pair is verified inside the source before it is returned; a row is returned once. One call is one group: the page asks for `manifest.ndm.group_rows` rows (default 50) |
| `source.checks(lins)` | per `lin`: `{ u: Uint32Array(7*m), uw: Uint32Array(7*n) }` | check values of the online ring check, once per session: 7 secret vectors `u` and `u^T W8 mod 2^32`, verified before return |
| `source.embed(ids)` | `Uint16Array(ids.length * hidden)` | the bfloat16 embedding rows of secret token ids, verified; the ids never leave the page in the clear |
| `source.prepare({embed: rows})` | | optional: make the lookup's own masks ahead |
| `source.stats()`, `source.close()` | | |

Any call may reject with `Error.code`: `'integrity'` (a verification failed: the page poisons the core and
stops the conversation, as after a failed reply check), `'network'` and `'limit'` (`retry_after_s`; the page
keeps what it has, says that it waits, and asks again), `'unavailable'`.

The LM head is not a call: it is linear `4L` on the compute channel `/c/stream`, under the fingerprint
`manifest.head.fingerprint`; its masks and check values come through `masks` / `checks` with `lin = 4L`.

## What the page does

* **Sign-up.** The choice appears only when `/c/config` has `"ndm": true` and the manifest has
  `modes.thin`, `head` and every hint file the mode lists. "Download the model" stays selected. The text of
  "No model download" gives the download size computed from the manifest (the listed small blobs plus the
  hint files), the round trips per token (`4L + 1`), that the server must prepare masks and that this can take
  minutes, and that the design has not been reviewed. The choice is kept for the tab (`sessionStorage`).
* **Start.** Tokenizer, small blob, head row scales and the hint files (each checked against its SHA-256,
  kept in the Cache API); no weights, no embedding table, no head. All `4L` linears are marked as fed by the
  source (`pgw_set_lin_source`), the head is declared remote (`pgw_head_remote`). The first mask group is
  asked for at once; then the check values (`pgw_import_checks`). The page is ready when the check values are
  there; it does not wait for masks to say so.
* **Masks.** One request at a time. A group (`group_rows` rows of every listed linear) is asked for whenever a
  layer linear has fewer than one group left and room for one (the ring holds two groups); the head joins a
  group when it has fewer than half a group left, or gets one of its own below 8 rows. This runs from the
  start, while the visitor types, and during answers. A line under the header always says how many token
  positions are ready and whether a batch is being prepared; when a step has to wait it says "Waiting for our
  server to prepare encrypted masks ... This can take minutes"; when a request failed it says so and when it
  retries (2 s, doubling to 30 s, or `retry_after_s`). Stop ends a wait.
* **A pass.** `source.embed(ids)` -> `pgw_pass_begin_rows`; the unchanged trip loop over the `4L` linears;
  for the last pass of a prompt and every token `pgw_head_prepare` -> one more trip -> `pgw_head_finish`.
  Every reply is checked in the core before use (ring check, range check), as in the full mode.
* **Rows consumed** (M, counted by the page and by the double's server): per turn `prompt rows + tokens - 1`
  rows of every layer linear and one head row per generated token. A token position is one row of all `4L`
  linears: 304,128 output values at 0.5B; a head row is 151,936 more.
* One row per decode pass (`?rows` is ignored), models that fit in memory only (no streaming path).

## Manifest and export

`tools/export_assets.py` adds, and changes no existing file (the weights are **not** re-split; every piece of
an earlier export keeps its name and hash):

* `head: { linear: "<L>.lm_head", fingerprint: <masked-head fingerprint>, wnorm, scale: "head_scale" | "small" }`
* for a tied head a new file `<fp8>-head_scale-000-<sha12>.bin` (vocab float32: 0.61 MB at 0.5B),
  `blobs.head_scale`, not counted in `total_bytes`; an untied head already has `index.head_scale` in the small blob
* `modes: { thin: { blobs: ["tokenizer", "small", "head_scale"], hints: ["attn", "gate_up", "down", "head",
  "embed", "t_attn", "t_gate_up", "t_down", "t_head", "t_embed"] } }`

The hint files and the keys `hints` (`{ name: { bytes, pieces: [{file, bytes, sha256}] } }`) and `ndm` are
added to the same manifest by `tools/export_ndm.py` (NDM.md), run after this export.

## The core

* `core/src/switch.rs` (in the committed wasm): `pgw_set_lin_source(li, 1)` (a linear's masks and check values
  come from the source: the core then refuses to make them itself), `pgw_mask_room_of`, `pgw_poison`,
  `pgw_lin_state`. `trip_prepare` now refuses a linear that has no check values, before a mask row is spent.
  `head()` refuses when the head is not in the module.
* Expected from the no-download-masks core (`core/src/ndm_core.rs`, other branch): `pgw_import_checks`,
  `pgw_head_remote`, `pgw_head_prepare[_row]`, `pgw_head_finish[_row]`, and `pgw_import_masks` /
  `pgw_masks_left_of` accepting `4L`. Until it lands, `core/src/dev_shim.rs` implements these names behind the
  cargo feature `dev-shim`; `tools/build.sh --dev-shim OUT.wasm` builds it outside `web/`. **When that core is
  merged: delete `dev_shim.rs`, the feature, and the three `dev_shim::` hooks in `lib.rs`.**
* Left in, unused by the page (written before the owner dropped the "light" and "progressive" modes; tested in
  `core/src/switch_tests.rs`, off unless called): `pgw_set_lin_weights`, `pgw_set_lin_local`,
  `pgw_set_lin_source(li, 0)`, `pgw_derive_head_chunk`, `pgw_head_ready`: moving a linear, and the head, into
  the page between passes with the same bits.

## The test double

`tools/rws_double.js` (page half) and `tools/rws_double_server.js` (server half). **Development only; it
protects nothing**: the page sends the mask seed, the check vectors and the token ids to the development server
in the clear, and that server computes `W8 r`, `u^T W8` and the embedding rows from the model files. Replies
carry a SHA-256 that the page half checks, as a stand-in for the real source's verification.

It cannot be enabled on a deployed page, by a **dev-server-only substitution** (not a build flag):

* neither file is in `web/`; only `tools/devserver.js --rws-double` serves the page half in place of `/c/ndm.js`;
* the route it calls (`/c/dev/rws/<op>`) exists only in that server;
* the mode needs core calls that the committed `web/pgw_web_core.wasm` does not export until the real core
  lands (the dev-shim build is written outside `web/`); `tools/run_thin.js` checks that the double with the
  committed core is refused.

The page shows "Development server: a test double stands in for the encrypted mask service here; it protects
nothing" under "About this preview" when the source reports `kind = 'test-double'`.

## Tests

```bash
cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18571 PGW_SERVICE_DEVICE=cpu \
  PGW_SERVICE_MASKED_HEAD=also PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' python -m pgw.cli service serve &
cd experiments/browser-client
python tools/export_assets.py --pack $PACK --out /dev/shm/bc/assets
python tools/reference.py --pack $PACK --tokens 24 --out /dev/shm/bc/ref.json \
  --case "What is the capital of France? Answer in one word." --case "Write two sentences about the sea." \
  --case "Name one large city in Italy.|||What country is it in? One word."
(cd core && CARGO_TARGET_DIR=/dev/shm/bc/target cargo test --release)        # 20 tests
tools/build.sh --dev-shim /dev/shm/bc/core.dev.wasm
node tools/run_thin.js --assets /dev/shm/bc/assets --ref /dev/shm/bc/ref.json --wasm /dev/shm/bc/core.dev.wasm \
  --upstream ws://127.0.0.1:18571/pgw/v1/stream     # [--only thin,tamper,source_integrity,source_down,not_offered]
```

`run_thin.js`, 31 checks, all pass (M): the mode is offered beside the default; only 7.39 MB are fetched; two
prompts and a two-turn conversation on the kept cache give the reference's prompt ids, tokens and first-logits
SHA-256; the same after a reload (0 bytes fetched, a new key, new masks); a wrong bit in a layer reply and in
the head's reply is refused and the conversation stays stopped; an `'integrity'` error of the source stops the
conversation and nothing of that group is used; two failed mask requests are shown, retried, and the answer
is then the reference; a server without the mask service does not offer the mode and refuses `?mode=thin`.

The existing checks pass with these changes (M): `tools/run.js` 51, `tools/run_provider.js` 12 (provider's
browser channel), `tools/run_rows.js --rows 2`, `tools/run_structure.sh` 4 structures. One earlier run of `run_structure.sh` failed `untied-hd128` on the first
logits only (tokens equal); the same files passed twice afterwards, and the committed page passed in between.
Cause not found; the machine was shared at the time.

## Measurements (M, 0.5B, with the test double)

**What these exclude.** The double's mask traffic is not the real one: it sends a 32-byte seed up and gets
`W8 r` back in the clear (61 MB per group of 50 rows of all layer linears, 91 MB with the head), and it
computes in milliseconds per row. The real source uploads a 7.1 MB key per group, downloads ciphertexts, and
the provider's homomorphic work may take minutes per group on a CPU. So "ready", "mask wait" and "first token
of the first message" below are **not** forecasts for the real source; the compute-channel figures (round
trips, bytes, tokens/s once masks are there) and the row counts carry over.

| | localhost | `benchmarks/shaped_link.py`, RTT 20 ms, 20 up / 100 down Mbit/s (page <-> server, all traffic) |
|---|---|---|
| downloaded before the first message | 7.39 MB | 7.39 MB |
| sign-up to ready (of which check values, double) | 7-9 s (6.1-7.6 s) | 12.5 s (10.5 s) |
| round trips per token | 97 | 97 |
| tokens/s while decoding | 1.9-3.4 | 0.28-0.31 (33-36 ms waited per trip) |
| compute channel per token | 0.74 MB up, 1.84 MB down | the same |
| time to first token (15-20 prompt rows) | 1.3-2.3 s | 11-13 s; 21.5 s for the first message, 7.2 s of it waiting for the first mask group (the page said so) |
| wasm memory | 330 MB | 356 MB |

Default mode for comparison (R, README and `SPEED.md`): 636.9 MB downloaded, 24 trips, 5.5 tokens/s on
localhost, 1.13 tokens/s at RTT 20 ms. At RTT 20 ms this mode runs at about `1 / (97 x 33 ms)`: the
round-trip time decides, as in `SPEED.md`; the uplink is 0.3 s of each token (0.74 MB at 20 Mbit/s).

**Rows a conversation consumes** (the provider's cost). One *position* is one mask row of each of the `4L`
layer linears; a head row is one row of linear `4L`.

| turn | prompt rows fed | tokens | positions used | head rows used |
|---|---|---|---|---|
| "What is the capital of France? ..." | 20 | 2 | 21 | 2 |
| "Write two sentences about the sea." | 15 | 23 | 37 | 23 |
| conversation, turn 1 | 15 | 3 | 17 | 3 |
| conversation, turn 2 (kept cache: only the new rows) | 19 | 2 | 20 | 2 |
| all four | 69 | 30 | 95 | 30 |

Rule (checked in every turn): `positions = prompt rows fed + tokens - 1`, `head rows = tokens`. For these four
turns the page fetched 3 groups (150 positions, 50 head rows) and held 55 positions and 20 head rows at the
end: what a tab holds when it closes is wasted (at most two groups per linear). A message of 30 prompt rows
with a 100-token answer needs 129 positions and 100 head rows: 2.6 layer groups and 2 head groups.

## Waiting for the cryptographic core

* `web/ndm.js` (the real source) and `core/src/ndm_core.rs` with the exports named above; then `dev_shim.rs` goes.
* `tools/export_ndm.py`: the hint files, `hints` and `ndm` in the manifest; `/c/config` with `"ndm": true`
  (provider option `PGW_BROWSER_NDM=1`) and the route `POST /c/ndm/<op>`.
* The provider's browser channel must accept the masked-head fingerprint (`manifest.head.fingerprint`) on
  `/c/stream`, with `PGW_SERVICE_MASKED_HEAD=also`; today it refuses fingerprints other than the model's. The
  development server relays any fingerprint, so this was not exercised here.
* The page bundle hash includes `ndm.js` only on a server whose `/c/config` offers the mode (`web/BUILD.md`
  lists both values once the file exists).
* Not built: several rows per pass, the streaming path (large models) and drafts in this mode.
