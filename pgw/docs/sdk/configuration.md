# Configuration reference

The client library works with no configuration beyond the key. This page lists what you can change.

## Client options

`pgw.OpenAI(...)` and `pgw.AsyncOpenAI(...)` accept the following options. Anything not listed keeps the
behaviour of the OpenAI client it replaces.

| option | default | meaning |
|---|---|---|
| `api_key` | `PGW_API_KEY` from the environment, else the key `pgw setup` stored ([Security](security.md#where-the-api-key-is-kept)) | your SDK key (`pgw_<environment>_...`). It carries the provider address, the pinned certificate authority of our service and a revocable credential |
| `timeout` | 600 s | budget of one request in seconds (queueing and the wait for masks included). `create(timeout=...)` sets it for one request; the first request of a model additionally waits up to `ready_timeout_s` for the one-time preparation unless you pass `timeout` to `create` |
| `max_retries` | 2 | retries after a transport failure, only before the first token |
| `cache_dir` | `PGW_CACHE_DIR`, else `~/.cache/pgw` | where enrollment credentials, model data and the mask stock are kept ([below](#cache-directory)) |
| `state_dir` | `PGW_STATE_DIR`, else `~/.local/state/pgw` | the mask store's key and rollback counter (keep it next to the cache, on a persistent volume) |
| `mask_scheme` | `PGW_MASK_SCHEME`, else `"auto"` | how one-time masks are generated ([Concepts](concepts.md#mask-schemes), [below](#mask-generation-on-your-machine)). `"auto"`: `"plain"` on the standard schedule (masks made on your machine from the public int8 weights: no help from our service, no network, no one-time setup), `"pks-v3"` on the fused schedule (model variants such as `qwen2.5-7b-instruct-fast`, `schedule="fused"`) and with `factory_weights="stream"`. `"plain"`, `"pks-v3"` or `"mlwe"` force one scheme. `client.status()` shows the scheme each model's factory runs |
| `hint` | `"auto"` | `pks-v3` only (other schemes build or fetch no hint): how its one-time setup is built. `"auto"`: on the fused schedule (model variants such as `qwen2.5-7b-instruct-fast`, `schedule="fused"`) the first layer's part comes from our service as with `"provider"`, the second is computed on your machine as with `"local"` (when its CPU has the exact int8 kernels: AMX or AVX-512 VNNI), both are timed, and each further layer takes the faster source for its shape (the result is the same matrix either way; what comes from our service is always checked); `"local"` on the standard schedule. `"local"` builds it on your machine from the public weights (at 7B about 10-16 CPU-minutes with AMX or AVX-512 VNNI, 1.5-2 CPU-hours with AVX2 only; once, then cached; `pgw sdk prepare` does it ahead of time, [below](#preparing-a-model-ahead-of-time)); `"provider"` lets our GPU compute the expensive part (`H = W8 A`) for seeds your process chose, and your process accepts each linear only after a 41-bit check against the pinned weights and computes the rest itself (no local GEMM; it streams `H` once, about 40 GB at 7B, never stored). On the fused schedule the background factory does this at its first start; a service that cannot serve it fails the factory with a clear error instead of building locally. A model variant no longer builds a hint for its base pack, which it never used |
| `factory_weights` | `PGW_FACTORY_WEIGHTS`, else `"pack"` | where the background mask processes get their check values from. `"pack"` keeps the public int8 weights in the cache (6.5 / 31 / 70 GB at 7B / 32B / 72B). `"stream"` (opt-in; masks by `pks-v3`, which `mask_scheme="auto"` then means) keeps no int8 weights: whenever a small encrypted stock of check values runs low, the weights are streamed once more, checked against the pinned fingerprint and dropped. Trade: about 1-2 % more network and a stock of 0.6 / 1.9 / 3.1 GB instead of the weights ([below](#keeping-no-weights-factory_weightsstream)) |
| `factory_weights_source` | `PGW_FACTORY_WEIGHTS_SOURCE`, else `"provider"` | with `factory_weights="stream"`: stream the weights from our provisioning endpoint (`"provider"`) or pack the pinned public checkpoint from Hugging Face on each pass (`"hf"`; packed one checkpoint shard at a time, so it needs about one shard, 4 GB, plus the pack in temporary disk: 8.7 / 16 / 34 / 75 GB at 7B / 14B / 32B / 72B, not the bfloat16 checkpoint). Neither is trusted: every tensor is checked |
| `check_stock_segments` | `PGW_CHECK_STOCK_SEGMENTS`, else 64 | with `factory_weights="stream"`: segments of check values one weight pass prepares (one segment is 1024 mask slots); the next pass starts at a quarter |
| `mask_workers` | plain: 1; `pks-v3` / `mlwe`: a quarter of the CPUs (1 to 8) | background mask-generation processes per model. Set alone for plain masks, the processes share the mask cores as threads |
| `mask_threads` | plain: every core for masks (every CPU but one, at most 16; under the same-zone profile the cores not kept for decoding); `pks-v3` / `mlwe`: 1 | threads per mask-generation process |
| `mask_per_core` | `PGW_MASK_PER_CORE`, else off | plain masks from one single-thread process per mask core instead of one process with a thread per core (fewer processes when memory or the stock's disk carry fewer). It fills an empty stock faster and is off by default: on a 32-vCPU client at 7B (measured, one run each) twelve processes made 75 slots/s against 62 while a request waited, but the prompt pass of a 4,000-token prompt took 215 s against 174 s and a short answer ran at 8.6 against 18.5 tokens/s |
| `mask_store_mbps` | `PGW_MASK_STORE_MBPS`, else what `pgw setup` measured under the state directory | megabytes per second the mask stock's disk takes. A plain factory makes masks no faster than 90 % of it and runs no more processes than reach that rate. `0`: no limit |
| `mask_nice` | plain: 19 (the lowest priority); `pks-v3` / `mlwe`: 10 | priority of the mask-generation processes: your process's own work always runs first, the masks use the CPU it leaves idle (while it waits on round trips) |
| `mask_segment_slots` | plain: 128 (first segment 32); `pks-v3` / `mlwe`: 1024 (first 64) | masks per stored segment. A segment becomes usable as a whole, so smaller ones reach a waiting request sooner; while the stock is low or a request waits, segments are smaller still (a waiting request's shortfall, plain only) |
| `mask_low_water_slots` | plain: the target minus one segment; `pks-v3` / `mlwe`: half the target | below this stock the factory refills up to the target (`mask_target_slots`, else `mask_store_gb`). Plain: the stock is topped up whenever a segment fits, while idle and during answers |
| `mask_yield` | `PGW_MASK_YIELD` (`1` / `0`), else automatic (`None`) | request-aware mask production: while a request decodes, the mask factory pauses as long as the stock covers the running answers and the next request, runs on fewer threads at a rate just above consumption when it does not, and runs at full rate when a request waits for masks and between requests. Automatic: on only while the CPU idle states are held for this process (the same-zone profile, or `sudo pgw sdk hold-idle --install`), because without that hold a paused factory lets the cores sleep and answers get slower. `True`: always on. `False`: the factory also produces at full rate beside a decode. See [Onboarding](onboarding.md#the-mask-factory-yields-to-a-running-answer) |
| `mask_yield_reserve_slots` | `PGW_MASK_YIELD_RESERVE_SLOTS`, else the largest request of the last ten minutes (prompt + `max_tokens`) | the stock kept for the next request before the factory pauses during a request; `0`: pause whenever the running answers are covered |
| `mask_autoscale` | `PGW_MASK_AUTOSCALE`, else `True` | when requests wait for masks, or demand exceeds production while the stock is under a quarter of its target, for 20 s: give the mask factory every CPU (one log line; `status()` shows it). `False`: keep the configured size. See [Onboarding](onboarding.md#kept-healthy-while-it-runs) |
| `mask_assist` | `PGW_MASK_ASSIST`, else `"off"` | `"auto"`: a `plain` factory that cannot keep up on every CPU may switch to provider-assisted `pks-v3` masks, only when `pgw setup` measured a link that gives at least 1.5 times the local supply. Our service never receives masks either way |
| `mask_store_gb` | 8 | disk budget of the mask stock per model. A request starts only when the stock covers the prompt + `max_tokens` of every running request: at 7B the default holds about one such request at a time; size it for your concurrency ([Scaling](scaling.md)). The stock is also kept under what the machine's memory leaves beside the model's files, and under half of the free disk; a budget set here wins over a larger size `pgw setup` saved ([Onboarding](onboarding.md#the-mask-rule)) |
| `mask_store_on_disk` | `PGW_MASK_STORE_ON_DISK`, else `False` | `True`: size the stock for long prompts and keep it on disk: one request of the model's whole context (at most 320 GB; a `mask_store_gb` you set wins), limited by 90 % of the free disk and not by memory; segments written above what memory holds are dropped from the page cache. The managed endpoint sets it, with `mask_admission="overcommit"` ([Scaling](scaling.md#a-stock-on-disk-for-long-prompts-mask_store_on_disk)) |
| `mask_admission` | `PGW_MASK_ADMISSION`, else `"entitled"` | `"overcommit"` (opt-in): a request starts when the stock covers its prompt and one chunk per running answer; answers that find the stock short wait for the factory (up to 30 s) instead of new requests queueing ([Scaling](scaling.md#when-the-stock-runs-short-bursts)) |
| `mask_wait_s` | 120 s | how long a request waits for masks when the stock is short. Longer during a model's first fill on a machine while the setup makes progress (up to `ready_timeout_s`), and while the factory is visibly making the segment the request needs and expects it within the request's `timeout` |
| `factory_stall_s` | `PGW_FACTORY_STALL_S`, else 120 s | how long the background mask factory may make no progress because our service cannot be reached (or its runs keep failing) before requests waiting for masks fail with `APIConnectionError` naming the reason ([Reliability](reliability.md#the-background-mask-factory)); the factory keeps retrying and resumes by itself |
| `maskgen_stall_s` | `PGW_SDK_MASKGEN_STALL_S`, else 30 s; `0` turns it off | the maskgen watchdog: while the factory makes masks, how long one of its items may run on our service without finishing (at least 4x the slowest recent item; 300 s for the first item of a shape after the service starts) before the service's mask generation counts as stalled and requests waiting for masks fail with `ProviderStalledError` ([Reliability](reliability.md#the-background-mask-factory)). Your own CPU work (encryption, the one-time setup) never counts |
| `masked_head` | `"auto"` | the model's output layer as one more masked step on our GPU when we serve it (`"on"`, `"off"`) |
| `prefix_cache` | `"auto"` | exact reuse of prompt prefixes your process has already computed: the earlier turns of a conversation, a system prompt shared by several conversations, a regenerated answer. Cached tokens take no round-trip rows and no masks; answers and logprobs are bit-identical. `True`: on (with or without the masked output layer; opt-in, see [below](#prefix-cache)); `"auto"`: on only when the output layer runs in your process (`masked_head="off"` or not served); `False`: off |
| `prefix_cache_mb` | 1024 | memory budget of the cached KV states per model and process (MiB, RAM only; least recently used are wiped first). `"auto"` (what `pgw sdk serve` uses unless `PGW_PREFIX_CACHE_MB` is set): an eighth of the machine's memory, at most four conversations that fill the model's context, between 1 GiB and 16 GiB |
| `prefix_cache_ttl_s` | 600 | a cached KV state unused this long is wiped |
| `prefix_cache_scope` | `"user"` | which requests may reuse each other's prefixes: the same OpenAI `user` (`"user"`), or every request of this client (`"client"`, opt-in: a system prompt shared by all users is computed once) |
| `lane` | `"auto"` | our fast connection for the per-token round trips when the service offers it (`"stream"`, `"off"`) |
| `model_fingerprints` | `{}` | extra or replacement fingerprint pins `{model: fingerprint}`. The library pins every supported model itself and refuses a service that serves anything else; set this only for a custom model build you checked yourself |
| `usage_reports` | `True` | after each request, send the service a record without content (model, token counts, latency, status, whether every check passed) for your organisation's console. The service sees the same counts and timing in the masked traffic anyway. Requests that fail before reaching the service (for example no masks yet, or a prompt beyond the context) are not reported; they are counted in `client.status()["local_errors"]` only |
| `speculation` | `PGW_SPECULATION`, else `"off"`; with a `mask_box`, `"draft"` with `spec_rows=4` ([Mask box](mask-box.md#speed-speculation-is-on-and-masks-are-made-ahead-of-time); not for `qwen2.5-0.5b-instruct`, the draft itself; off with a log line when no draft model can be had) | strict speculative decoding: each round of round trips verifies `spec_rows` rows, so one round can yield up to `spec_rows` tokens. Answers are bit-identical; the service sees the same number of rounds and rows whatever the drafts (after the answer, your process runs the remaining rounds on random data, and the next request of the same `user` waits for them). `"draft_head"` drafts with a small trained head that ships with the library for `qwen2.5-0.5b-instruct` and `qwen2.5-7b-instruct` (checked against its pinned SHA-256; it runs on your CPU only and is never sent anywhere) plus prompt lookup: about 1.5-1.9 tokens per round on open chat and code. `"lookup"` drafts from the prompt and the conversation only (no model; about 2x tokens per round on a code edit, little on open chat). `"draft"` drafts with a local draft model of the same tokenizer (Qwen2.5-0.5B-Instruct for every Qwen2.5 target, the `-fast` variants included; plaintext on your CPU, never sent anywhere; its pack is derived once from the pinned public checkpoint and checked against the release pin, else start-up fails with a clear error). `"tree"`: the same draft model proposing a fixed public token tree of `spec_rows - 1` nodes (its top-2 at the first position, then greedy chains; needs `spec_rows` >= 3), verified in one round with tree attention computed on your side. `"engine"` (**recommended**, [below](#the-speculation-engine)): prompt lookup, the draft head and (with `engine_draft_model`) the local draft model each propose candidates, and every round verifies the token tree of `spec_rows - 1` nodes with the highest estimated acceptance: a chain through a quoted span, a wide first level where the next token is open. The tree's shape stays in your process (tree attention is computed there); the service gets `spec_rows` rows per round as in every other mode. Costs `spec_rows` masks per token and `spec_rows` times the per-round traffic. When to enable it: [below](#speculative-decoding-when-to-enable-it) |
| `spec_rows` | 3 (4 when a mask box turned speculation on) | rows per round with `speculation` (2 to 8). Public: the service sees it. Choose it once per deployment ([Choosing `spec_rows`](#choosing-spec_rows)) |
| `engine_draft_model` | `PGW_ENGINE_DRAFT_MODEL`, else off | with `speculation="engine"`: also run the local draft model (found as for `"draft"`: `draft_engine`, `draft_pack_path`). It adds `spec_rows - 1` draft steps to your CPU work per round (about 13 ms each for the 0.5B GGUF on 4 shared vCPUs; the head and the lookup together take about 1 ms per row) |
| `engine_draft_ahead` | `PGW_ENGINE_DRAFT_AHEAD`, else off | with `engine_draft_model`: the draft model's steps run while the round's round trips are in flight instead of between two rounds ([below](#the-speculation-engine)). During a round the draft model continues its own chain past the tokens being verified (`spec_rows` steps, every round); when the round's tokens begin that chain, the next round has the draft model's chain at no cost, otherwise the head and the lookup draft that round alone. Nothing of the draft model runs between two rounds, so the time between them does not depend on your text |
| `draft_head_path` | the shipped head | your own draft-head file for `speculation="draft_head"` (`benchmarks/feature_head_distill.py` trains one) |
| `draft_engine` | `"auto"` | how `"draft"` / `"tree"` run the draft model: `"auto"` = the pinned Qwen2.5-0.5B-Instruct q8_0 GGUF on llama.cpp when `llama-cpp-python` is installed (`pip install "pgw-sdk[llamacpp]"`) and the file is under `PGW_GGUF_DIR`, cached, or fetched from `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (checked against its pinned SHA-256), else the pgw draft pack with a warning in the log naming why; `"llamacpp"` = the GGUF only (start-up fails when it is unavailable); `"torch"` = the pgw pack only. Same answers either way |
| `draft_pack_path` | the pinned 0.5B pack | your own draft-model pack (a pgw pack of the target's tokenizer) for `speculation="draft"` / `"tree"` |
| `row_provider_keys` | `PGW_ROW_PROVIDER_KEYS`, else `()` | the API keys of the further providers of a [row split](row-split.md): one model on several providers, each holding a slice of the output rows of every weight. Answers, masks and checks are unchanged, and each provider sees what a single provider sees. Standard schedule, plain masks |
| `lane_stripes` | `PGW_LANE_STRIPES`, else 0 | carry each round trip's larger messages over this many TLS connections at once (2 to 8; `PGW_LANE_STRIPES=on` = 4), for networks that limit every single connection. Used only when the provider offers it; every connection is verified like the first, and the messages, their checks and the answers are unchanged. See [WAN](wan.md#the-other-extreme-a-link-inside-one-data-centre) |
| `spec_pass_gap_ms` | 8 | with `speculation`: the least time between the end of one round and the start of the next (0 = off). It hides from the service the small timing differences between the answer's rounds and the random rounds after it; it costs a few ms per round. The client uses the wait to get the next round's masks ready (nothing is sent and the rounds do not change), so part of that cost comes back as a shorter round |
| `schedule` | `PGW_SCHEDULE`, else `"standard"` | how the per-token round trips are grouped: `"standard"` (`4 x layers + 1` round trips per token), `"fused"` (opt-in: `2 x layers` round trips per token, values 1.75x larger; for high-latency links such as consumer devices on the internet) or `"auto"` (measures the link when the model starts and picks one). `"fused"` gives slightly different answers (a different fixed reference, not bit-identical to `"standard"`), so the choice is fixed per model for the life of the client: [below](#schedule-standard-or-fused) |
| `schedule_auto_rtt_ms` | 3 | `"auto"`: the least measured round-trip time (ms) at which `"fused"` may be picked |
| `schedule_auto_margin` | 0.1 | `"auto"`: `"fused"` must be estimated at least this much faster per token (fraction) |
| `routing` | `PGW_ROUTING`, else `"off"` | `"signed"` (opt-in): use the provider's signed endpoint directory (verified with the key pinned in the SDK key or at enrollment: signature, expiry, no rollback) and run each model on the nearest healthy endpoint serving its fingerprint; a model moves only between requests and fails over only before the first token; the mask stock is shared across endpoints of one fingerprint. `"off"`: the SDK key's provider URL only. [docs/sdk/wan.md](wan.md#region-routing), [placement](../operations/placement.md) |
| `routing_refresh_s` | 300 | `"signed"`: seconds between directory refreshes and probe rounds (a failure refreshes at once) |
| `shared_tables` | `True` | fused schedule (and model variants): derive the public fused tables once into the model cache and memory-map them in the client process and every mask-factory process, so they live once in the page cache instead of once per process. Bit-identical. `False`: each process derives its own copy in memory (no extra disk). [docs/sdk/memory.md](memory.md) |
| `kv_cache` | `"exact"` | the client's KV cache. `"bf16"` (opt-in): bfloat16 storage, 2x less memory per conversation, the native decode drivers kept (the pinned `native-bf16kv` formulation). `"int8"` (opt-in): int8 in blocks of 32 with one scale each (llama.cpp q8_0), 3.56x less memory; attention leaves the native decode driver and token-tree speculation is refused. **Both opt-ins change answers slightly**: they are no longer bit-identical to the default reference. Masking and every integrity check are unchanged. [docs/sdk/memory.md](memory.md) |
| `log_level` | `PGW_SDK_LOG`, else silent | structured (JSON) logs on stderr at this level |
| `mask_box` | `PGW_MASK_BOX`, else the string `pgw sdk join-mask-box` stored, else none | your organisation's [mask box](mask-box.md) pairing string (`pgwmb1:<host>:<port>:<pin>:<secret>`). The masks then come from that machine: the client pairs once (the box's certificate is pinned by the string), pulls segments sealed to its own mask store, audits each one and runs no local mask factory (`mask_scheme` is unused). `"off"` ignores a stored string. Needs `factory_weights="pack"` (the audit uses the int8 weights) |
| `mask_box_fallback` | `PGW_MASK_BOX_FALLBACK`, else `"none"` | when the box cannot deliver (unreachable, pairing refused, quarantined, it lacks the model) and the stock is empty: `"none"` fails the request at once with `APIConnectionError` naming the box; `"local"` starts the local mask factory instead |
| `mask_box_audit` | `PGW_MASK_BOX_AUDIT`, else `"full"` | how much of each box segment is checked before import: `"full"` (every slot's `W r` by a secret Freivalds vector; `u W` recomputed) or `"sample"` (two random chunks per linear; `u W` recomputed). [Mask box](mask-box.md#what-the-laptop-checks-the-audit) |

## Mask generation on your machine

With the default `mask_scheme="auto"` on the standard schedule, masks are made by a background process on your
machine from the public int8 weights (`plain`): nothing about them involves our service, so it needs no network and
no one-time setup, and it is as private as masking gets. The defaults are sized for a laptop or a small VM:

* **One process, every core but one, lowest priority** (`mask_workers` 1, `mask_threads` CPUs - 1, `mask_nice` 19;
  `pgw setup` and `pgw sdk status` say what runs, why, and the fill rate to expect).
  Decoding is limited by round trips to our GPU (about 57 per token at 7B), so your process mostly waits; the mask
  process uses those idle cores and yields at once when your process needs a core.
* **Small segments.** The first segment of a new or empty stock is 32 mask slots, then the size grows with the stock
  up to 128. A request waiting for masks gets the next segment sized to what it lacks, and is admitted as soon as it
  lands.
* **Topped up all the time.** The factory refills whenever a segment fits under the target (low water is the target
  minus one segment), so it keeps producing while an answer is being decoded and while the client is idle.
* **A ready stock.** `pgw sdk prepare` makes enough masks for one typical request before your first chat
  ([below](#preparing-a-model-ahead-of-time)).

Measured on 4 vCPUs at 7B: about 30 mask slots/s with AMX, 3.6 with AVX2 only; a token takes one mask slot
(`spec_rows` with speculation). `pks-v3` (opt-in) moves the products to our GPU on encrypted data, at about 13 MB of
network per mask slot at 7B and a one-time setup; it pays off on a machine with few cores and a fast link to our
service.

## Prefix cache

With `prefix_cache=True` the client keeps the plaintext KV state of finished requests in its own RAM (never on
disk, never sent anywhere) and a later request whose prompt starts with the same tokens runs only the rest of its
prompt. In a multi-turn chat every turn after the first then costs masks and round-trip rows only for the new
message and the answer, instead of the whole conversation; a shared system prompt is computed once per `user`
(or once per client with `prefix_cache_scope="client"`). `usage.prompt_tokens_details.cached_tokens` shows how
many prompt tokens came from the cache, and `client.status()["models"][model]["prefix_cache"]` the counters.

* **Exact.** Answers and logprobs are bit-identical to recomputing the prompt (greedy, seeded sampling,
  speculation), with the masked output layer and without.
* **What it costs in privacy.** Our service then sees a short first round of trips for a request that continued
  an earlier one (only the new tokens' rows), so it can tell *that* a request began with the same tokens as an
  earlier request of its `user` on your client within the cache's lifetime (the next turn of a conversation, a
  regenerated or edited turn, another conversation that starts with the same system prompt or document), how
  many of its tokens were new, and from timing roughly how long its context is; it can link a conversation's
  turns more surely than from token counts alone. It does not see how many tokens were reused (the usage report
  carries the new tokens only), and it never sees more content: every row it gets is still masked with a fresh
  single-use mask. This is why the cache is
  opt-in with the masked output layer (the default where served). The analysis:
  `research/reviews/prefix-cache.md`. With `prefix_cache_scope="client"` an application user can also tell from
  the response time whether another user's prompt started with the same tokens: keep `"user"` if your users are
  untrusted.
* **Memory.** About 25 KB per cached token at 0.5B and 115 KB at 7B (1 GiB holds about 43,000 / 9,300 tokens).
  A request whose KV state is larger than `prefix_cache_mb` is kept up to the tokens that fit (`truncated` in
  the counters; the KV state of a token depends only on the tokens before it, so the kept part is exact) and its
  next turn runs the rest again: for follow-ups on a 16,000-token document at 7B set `prefix_cache_mb` to 2048
  or more per conversation you expect at once, or `"auto"`. Our service then sees a follow-up whose new part
  starts where the budget ended, which is a fact about your machine's setting, not about the content.
* **On by default in one place.** `pgw sdk serve` turns the cache on when it serves PGW Chat
  (`--prefix-cache auto`; `--prefix-cache off` or `PGW_SERVE_PREFIX_CACHE=off` turns it off) and sizes it with
  `prefix_cache_mb="auto"`. It then applies to every request of that port. The library's default (`"auto"`: on
  only when the output layer runs in your process) is unchanged.
* **Long prompts.** Works with streamed prompt masks (`PGW_PROMPT_STREAM=1`) and lane prompt blocks
  (`PGW_PROMPT_LANE=1`): a follow-up's prompt pass covers its new tokens only, in chunks when they are many
  (`tests/sdk/test_long_context_followup.py`).
* **Several worker processes** each keep their own cache: route a conversation (or a `user`) to the same worker
  for hits.
* Everything cached is wiped on an integrity failure, a model reload and when the client closes.

There is no `base_url`: the provider address comes from the key. Use one client per process and share it
between threads or tasks; it is safe for concurrent use and batches concurrent requests. For many concurrent
users and several worker processes, see [Scaling](scaling.md).

## Request parameters (`chat.completions.create`)

| parameter | supported values | notes |
|---|---|---|
| `model` | `qwen2.5-0.5b-instruct`, `qwen2.5-1.5b-instruct`, `qwen2.5-3b-instruct`, `qwen2.5-7b-instruct` (the 7B: the exact original, the default in the quickstart and `pgw setup`), `qwen2.5-7b-instruct-fast` (opt-in variant: fewer round trips, slightly different answers, a long first-use setup) | see [Supported models](models.md) |
| `messages` | roles `system`, `developer`, `user`, `assistant`; text content (a string or a list of text parts) | images and other part types are rejected |
| `max_tokens` / `max_completion_tokens` | 1 to 8192 | `max_completion_tokens` is an upper bound, clamped to the context left after the prompt; a prompt plus `max_tokens` beyond the context window is refused with 400 `context_length_exceeded`, as is a prompt that fills the window ([Quickstart](quickstart.md#long-context-and-conversations)) |
| `temperature` | 0 to 2 (default 1.0) | 0 is greedy decoding and is reproducible |
| `top_p` | (0, 1] (default 1.0) | |
| `stop` | a string or up to 16 strings | |
| `seed` | integer | reproducible sampling |
| `presence_penalty`, `frequency_penalty` | -2 to 2 (default 0) | |
| `stream` | `true` or `false` | streaming yields OpenAI-style chunks |
| `stream_options` | `{"include_usage": true}` | a final chunk with token counts |
| (stream object) `stream.progress` | | where a streaming request is before its first token, for a progress display: `{"phase": "queued" / "prompt" / "answer", "prompt_rows", "prompt_rows_done", "cached_tokens"}` (a copy; poll it from another thread or task). A long prompt's pass takes minutes; `prompt_rows` counts the prompt tokens that are not reused. Counts our service sees anyway, nothing of the content |
| `logprobs`, `top_logprobs` | `true`/`false`, 0 to 20 | |
| `n` | 1 to 8 (default 1) | alternative answers of the same prompt, decoded together: see [Alternatives](#alternatives-n) |
| `user` | string | accepted and ignored (with `speculation`, requests of one `user` are ordered behind the previous one's remaining rounds) |

Not supported in this release: tool or function calling, structured output (`response_format` with a JSON
schema), and image or audio inputs. Such requests fail with a clear error instead of being silently ignored.

### Alternatives (`n`)

`n=K` (2 to 8) returns K independent answers to the same prompt in `choices[0..K-1]` (streamed: every chunk
carries one choice, by `index`; usage counts the prompt once and every choice's tokens). They are decoded
together: one pass over the shared prompt, then K rows per round trip, so over a high-RTT link K answers take
little longer than one (measured model: 1.8 to 4.3x faster than K separate requests on symmetric gigabit fibre;
little or no gain on cable or 100 Mbit/s links, where the bytes of K rows dominate). There is no quality cost:
choice `i` is bit-identical to a single request with `seed + i` (with `seed`; otherwise every choice draws its
own seed), greedy choices are identical to the greedy answer.

What the service sees: the prompt length, K and the number of rounds, which is the longest choice's length
(a finished choice keeps sending one masked filler row per round, checked like a real one, so it cannot tell
which choice ended when). `extra_body={"pad_to_budget": True}` always runs `max_tokens` rounds and hides the
longest length too.

Scheduling: a request with `n > 1` uses the model by itself while it runs. It waits its turn behind the requests
already running (within its `timeout`; cancelling it leaves the queue), requests that arrive meanwhile wait
behind it, and its K + 1 sequences go through the usual admission and mask reservation (so `n + 1` must not exceed
`max_concurrent`). Not available with `speculation` (refused with a clear error), with the `fused` schedule, or
together with conversation prefix reuse (the choices share the prompt among themselves instead).

## Environment variables

| variable | default | meaning |
|---|---|---|
| `PGW_API_KEY` | none | your SDK key, used when `api_key` is not passed; without it the client uses the key `pgw setup` stored in the state directory (`pgw logout` removes that) |
| `PGW_CACHE_DIR` | `~/.cache/pgw` | cache directory (`cache_dir`) |
| `PGW_STATE_DIR` | `~/.local/state/pgw` | state directory (`state_dir`) |
| `PGW_HINT` | `auto` | `hint` |
| `PGW_MASK_SCHEME` | `auto` | `mask_scheme` |
| `PGW_FACTORY_WEIGHTS` | `pack` | `factory_weights` |
| `PGW_FACTORY_WEIGHTS_SOURCE` | `provider` | `factory_weights_source` |
| `PGW_CHECK_STOCK_SEGMENTS` | `64` | `check_stock_segments` |
| `PGW_MASK_WORKERS` | plain: 1; encrypted: a quarter of the CPUs | `mask_workers` |
| `PGW_MASK_THREADS` | plain: every CPU but one; encrypted: 1 | `mask_threads` |
| `PGW_MASK_PER_CORE` | unset (off) | `mask_per_core` |
| `PGW_MASK_STORE_MBPS` | unset (what `pgw setup` measured) | `mask_store_mbps` |
| `PGW_MASK_YIELD` | unset (automatic) | `mask_yield`: unset or `auto` turns it on only while the CPU idle states are held; `1` forces it on; `0` lets the mask factory produce at full rate while a request decodes ([Onboarding](onboarding.md#the-mask-factory-yields-to-a-running-answer)) |
| `PGW_MASK_YIELD_RESERVE_SLOTS` | unset | `mask_yield_reserve_slots`: the stock kept for the next request before the factory pauses |
| `PGW_MASK_AUTOSCALE` | `1` | `mask_autoscale`: `0` keeps the mask factory at its configured size ([Onboarding](onboarding.md#kept-healthy-while-it-runs)) |
| `PGW_MASK_ASSIST` | `off` | `mask_assist`: `auto` lets a factory that cannot keep up switch to provider-assisted `pks-v3` masks when the link measured by `pgw setup` is fast enough |
| `PGW_PROFILE` | `auto` | the machine settings of a same-data-centre connection ([Onboarding](onboarding.md#the-same-zone-server-profile)): `auto` applies what `pgw setup` chose from its connection test, `off` never, `same-zone` always |
| `PGW_IDLE_HOLD` | `1` | `0`: under that profile, do not hold the CPUs' idle states |
| `PGW_NIC_COALESCE` | `1` | `0`: under that profile, leave the network card's interrupt coalescing as it is. Otherwise it is turned off on the card that routes to the service (more interrupts under bulk traffic). Needs root or `CAP_NET_ADMIN`, else the `pgw sdk hold-idle` helper, which reads the same variable when it is installed |
| `PGW_BUSY_POLL` | `1` | `0`: under that profile, leave socket busy polling as it is. Otherwise `net.core.busy_read` and `net.core.busy_poll` are set (kernel CPU time while a socket waits, machine-wide). Same rights and helper |
| `PGW_BUSY_POLL_US` | `50` | the busy-poll microseconds, 1 to 1000. Unset, a non-zero value an operator already set is kept. Both network settings are put back when the last pgw process that holds them ends, or with `sudo pgw sdk net-restore` ([Onboarding](onboarding.md#who-owns-the-network-settings-and-the-way-back)) |
| `PGW_PIN` | unset | under that profile: `0` pins nothing; `1` also keeps the calling process on the decode cores (`pgw sdk serve` does that by itself) |
| `PGW_SPECULATION` | `off` (`draft` with a mask box) | `speculation` |
| `PGW_ENGINE_DRAFT_MODEL` | off | `engine_draft_model` |
| `PGW_ENGINE_DRAFT_AHEAD` | off | `engine_draft_ahead` |
| `PGW_DRAFT_THREADS` | half the CPUs, at most 4 | threads of the local draft model (llama.cpp) |
| `PGW_DRAFT_CPUS` | unset | CPUs the draft model's threads are pinned to, e.g. `12-15` (Linux). Give it cores the mask factory does not use: see [The speculation engine](#the-speculation-engine) |
| `PGW_SCHEDULE` | `standard` | `schedule` |
| `PGW_ROUTING` | `off` | `routing` |
| `PGW_SDK_LINK_RTT_MS` | unset | `schedule="auto"`: use this round-trip time (ms) instead of measuring the link (tests, or a link you know) |
| `PGW_MASK_ADMISSION` | `entitled` | `mask_admission` |
| `PGW_PROMPT_STREAM` | unset (on with `mask_admission="overcommit"`) | a long prompt whose masks are not all in stock starts when the masks of its first 256 tokens exist and takes the rest as the factory makes them; the prompt may then be longer than the stock holds. `0` turns it off (the prompt needs its masks in stock at once); `always` also runs a prompt whose masks are in stock in chunks |
| `PGW_PROMPT_STREAM_WAIT_S` | `300` | how long a part of such a prompt waits for the mask factory before the request fails with a message that says so |
| `PGW_PROMPT_LANE` | unset (on) | the trips of a prompt of more than 1,024 tokens travel on the provider's fast trip lane in blocks it takes; `0` sends them on the stream channel as before |
| `PGW_MASK_READ_THREADS` | unset (a quarter of the CPUs, 2 to 6) | threads that read and decrypt a prompt block's masks from the stock side by side; `0`: one by one |
| `PGW_PROMPT_BLOCK_THREADS` | unset (a quarter of the CPUs, 2 to 8; `0` on a machine of fewer than 4) | threads that prepare and check the blocks of a long prompt's round trips side by side (reading the masks from the stock, masking, and after the reply the checks and unmasking). Speed only: every row takes the same mask as with `0`, the requests are the same bytes in the same order, and every check runs before its result is used. `0`: one block after the other, as before |
| `PGW_ATTN_PROMPT_THREADS` | unset (half the CPUs, at least what a short pass uses, at most 16) | threads of the client's attention during a prompt pass. Speed only: the answer does not depend on it |
| `PGW_ATTN_ROWBLOCK` | unset (on) | the client's attention during a prompt pass reads the keys and values once per eight prompt rows instead of once per row (the same bits, less memory traffic; AVX-512 CPUs); `0`: once per row, as before |
| `PGW_FLOAT_ROW_PAR` | unset (on) | the norms, the SiLU gate and the residual adds of a prompt pass run on the native thread pool in row ranges (the same bits); `0`: on one thread, as before |
| `PGW_MASK_YIELD_PROMPT_FOLLOW` | unset (on with plain masks, off with provider-assisted masks) | with request-aware mask production: during a long prompt that takes its masks as they are made, the mask factory runs on only the threads that keep the stock ahead of the prompt pass once it is ahead, and leaves the other cores to the pass; `0`: the factory is not held back for the whole pass, as before. `1` also turns it on with provider-assisted masks, where the provider then sees mask requests at the prompt's pace instead of the factory's full pace |
| `PGW_PREFIX_CACHE_MB` | `1024` (`pgw sdk serve`: `auto`) | `prefix_cache_mb` (memory of the prefix cache, or `auto`; whether it is on is `prefix_cache`, which has no environment default in the library) |
| `PGW_SERVE_PREFIX_CACHE` | `auto` | `pgw sdk serve --prefix-cache`: `auto` (reuse of a conversation's earlier turns is on when PGW Chat is served), `on`, `off` |
| `PGW_PREFIX_CACHE_TTL_S` | `600` | `prefix_cache_ttl_s` |
| `PGW_FACTORY_STALL_S` | `120` | `factory_stall_s` |
| `PGW_SDK_MASKGEN_STALL_S` | `30` | `maskgen_stall_s` (`0`: the maskgen watchdog is off) |
| `PGW_SDK_PREVIEW_MODELS` | unset (off) | measurement-only preview: a comma list of pinned models outside the supported list (e.g. `qwen2.5-32b-instruct`) that the library then accepts; still verified against their baked pins ([Models](models.md#planned)) |

| `PGW_DRAFT_HEAD_URL` | unset | a mirror to fetch the pinned draft heads from when the installed package does not carry them (`<url>/<file>`; checked against the pinned SHA-256 before use) |
| `PGW_MASK_STORE_GB` | `8` | `mask_store_gb` |
| `PGW_MASK_STORE_ON_DISK` | unset (off) | `mask_store_on_disk` |
| `PGW_MASK_BOX` | unset | `mask_box` (a pairing string; overrides the one `pgw sdk join-mask-box` stored) |
| `PGW_MASK_BOX_FALLBACK` | `none` | `mask_box_fallback` |
| `PGW_MASK_BOX_AUDIT` | `full` | `mask_box_audit` |
| `PGW_SDK_LOG` | unset | `log_level` |
| `PGW_FACTORY_MIN_FREE_BYTES` | `2147483648` (2 GiB) | free space the mask factory leaves on the cache volume; it stops producing below it ([Reliability](reliability.md#disk)) |
| `PGW_MASKSTORE_MIN_FREE_BYTES` | `1073741824` (1 GiB) | free space the mask store keeps when it writes a segment |
| `PGW_SDK_FACTORY_HANG_S` | `300` | a mask factory process without a heartbeat for this long is killed and restarted |
| `PGW_LANE_STRIPES` | unset (off) | `lane_stripes`: `on` = 4 connections, or a number from 2 to 8 |
| `PGW_LANE_RECOVER` | `1` (on) | re-establish a lost fast lane in the background with back-off (0.5 s doubling to 10 s); `0`: the first request 30 s after the loss asks for it instead. See [reliability](reliability.md) |
| `PGW_LANE_STRIPE_THRESHOLD` | `24576` | with `PGW_LANE_STRIPES`: messages smaller than this many bytes stay on one connection |
| `PGW_ROW_PROVIDER_KEYS` | unset | `row_provider_keys`: the keys of the further providers of a [row split](row-split.md), comma-separated |
| `PGW_ROW_SPLIT_THREADS` | unset (off) | with a row split: `1` gives every further provider's connection its own thread in your process. Each keeps one core busy while an answer is being generated; use it only with idle cores ([row split](row-split.md#how-the-client-drives-the-connections)) |
| `PGW_ROW_SPLIT_SPIN_US` | 2000 | with `PGW_ROW_SPLIT_THREADS`: how long each such thread polls for its next round trip before it sleeps |
| `PGW_LANE_STRIPE_THREADS` | unset (off) | with `PGW_LANE_STRIPES`: `1` gives every further connection its own thread in your process, so the parts of a message are encrypted and sent, received and decrypted at the same time on several cores. The same bytes on the same connections; our service needs no matching setting. Each such thread keeps one core busy while an answer is being generated (`lane_stripes - 1` cores); not measured on a real network yet |
| `PGW_LANE_STRIPE_SPIN_US` | `1000` | with `PGW_LANE_STRIPE_THREADS`: how long each of those threads polls without sleeping for its part of a reply and for the next round trip; `0` = they sleep in between (no busy core, a thread wake-up per part) |
| `PGW_LANE_TLS_CRYPTO` | unset (AWS-LC) | `ring` = the TLS records of the round-trip connection are encrypted by the `ring` library, as before 2026-12-01, instead of AWS-LC. The same TLS 1.3 cipher suites and checks either way |
| `PGW_LANE_TLS_STREAM` | `32768` | a long message of the round-trip connection (more than twice this many bytes) is written to the network while it is being encrypted: the first 32 KB, then 64 KB, then 128 KB and so on, instead of after all of it is encrypted. The same TLS records and bytes; only the moment they are written changes. `0` = encrypt the whole message first, as before 2026-12-01. Our service reads the same variable for its replies |
| `PGW_NATIVE` | `1` | `0` disables all native extensions (pure-Python path: same results, much slower). For diagnosis only |
| `PGW_NTT` | `1` | `0` disables only the native NTT products of mask generation |
| `PGW_PKS_NATIVE` | `1` | `0` disables only the native `pks-v3` kernels |
| `PGW_PKS_ISA` | `auto` | caps the instruction set of the native `pks-v3` and check-vector kernels (`avx512ifma`, `avx512`, `avx2`, `scalar`); the best one the CPU has is picked by default. Every setting gives the same bits. For diagnosis and benchmarks only |
| `PGW_FACTORY_BACKEND` | `auto` | the kernel that computes plain masks on a CPU: `cpu_native` (our own kernel: AMX on recent Xeons, else AVX-512 VNNI, AVX-VNNI or AVX2), `cpu_int8` or `cpu_f64`. `auto` measures and picks at start. Every setting gives the same masks. For diagnosis and benchmarks only |
| `PGW_RINGMM_ISA` | `auto` | caps the instruction set of the `cpu_native` kernel (`amx`, `avx512vnni`, `avxvnni`, `avx2`, `scalar`). Same masks. For diagnosis and benchmarks only |
| `PGW_RINGMM_AMX_KS` | from the CPU's cache sizes | block length of the AMX kernel along a weight's columns, in steps of 64 (2, 4 or 8 by default; `PGW_RINGMM_AMX_SG`, `_JC` and `_SC` set its other block sizes). Same masks. For tuning only |
| `PGW_FACTORY_FUSED_CHECKS` | on with the AMX kernel | `0`: the check vectors of a mask segment are computed in a pass of their own over each weight instead of inside the mask product's pass. Same masks and the same checks either way; the default is the faster one |
| `PGW_VECMAT_AMX` | `1` | `0`: when the check vectors take a pass of their own, use the older kernels (one pass per kind of vector) instead of the AMX one. Same values. For diagnosis only |
| `PGW_FACTORY_OUT_POOL_MB` | `1024` | memory (MiB) the mask factory may keep in zeroed result buffers for reuse between mask segments, so that it allocates nothing large while it runs. `0`: a fresh buffer per product, as before. Same masks |
| `PGW_MASKSTORE_EARLY_WRITEBACK` | `0` | `1`: the mask factory asks the operating system to start writing each part of a mask segment to disk as soon as it is made (Linux), instead of all at once when the segment is committed. For a mask store on a volume slower than about 1 GB/s; a segment is committed exactly as before |
| `PGW_REQUIRE_NATIVE` | `0` | build time only: `1` makes a source build fail when the native extensions cannot be compiled |

## Schedule: standard or fused

Every generated token needs a fixed number of sequential round trips to the service. On a link with a high
round-trip time (RTT), such as a laptop or phone on a home network, those round trips are most of the time per
token. `schedule="fused"` halves them:

| | round trips per token | 0.5B / 1.5B / 3B / 7B | bytes per value | answers |
|---|---|---|---|---|
| `"standard"` (default) | `4 x layers + 1` | 97 / 113 / 145 / 113 | 4 | the standard fixed reference |
| `"fused"` (opt-in) | `2 x layers` | 48 / 56 / 72 / 56 | 7 | the fused fixed reference |

How: each round trip carries two linear layers of the model (the service applies them one after the other to
masked values), the normalisation between them is folded into the second layer's public weights, the model's
output layer rides the last round trip, and the first layer's first linear runs on your machine (its input is the
token you just sampled, so nothing could be sent ahead of it). Privacy and checks are unchanged: the service sees
only one-time-masked values of public shapes, each mask is used once, and every value the service returns is
range- and Freivalds-checked (over the prime `2^61 - 1`) before it is used; a wrong value stops the answer with an
`IntegrityError`, as on the standard schedule.

**Answers are not bit-identical to `"standard"`.** The fused schedule rounds differently (a fixed-point residual
stream and folded int8 weights), so it is its own fixed reference: the same seed and prompt give the same tokens
and logprobs on every run of `"fused"`, but not the same as `"standard"`. Measured quality on Qwen2.5-0.5B-Instruct
(4088 wikitext tokens): perplexity 19.90 vs 19.85, the same top-1 token at 97.4 % of positions
(`benchmarks/results/fused2/quality_qwen05b_headfold_i8.json`); 7B in `STATUS.md`. Because of this, the schedule is
decided **once per model when the client starts it** and never changes while the client runs: not during an
answer, not between the turns of a conversation, not after a reconnect. Pin `"standard"` or `"fused"` when every
run of your application must use the same reference; `"auto"` may choose differently on another day or network.

**Costs.** Values on the wire are 7 bytes instead of 4: the same number of values per token, so 1.74x the bytes
per token (Qwen2.5-0.5B: 1.27 MB up and 3.18 MB down per token instead of 0.73 / 1.82 MB; 7B: 5.8 / 10.8 MB instead
of 3.3 / 6.2 MB). On a consumer link the bytes often cost more than the round trips (7B at 100 Mbit/s up: about
0.47 s per token for the upload alone), so `"fused"` helps most where the RTT is high and the bandwidth is not the
limit; `"auto"` weighs both. Mask generation
for the fused schedule costs more client and service CPU per token (the `pks-v3` factory makes each 56-bit mask from
3-4 ordinary 32-bit products), and its first use builds a second one-time mask hint. `mask_scheme="auto"` keeps
`pks-v3` on the fused schedule. Plain fused masks (`mask_scheme="plain"`) work and need no one-time mask setup: on a
CPU with AMX they are made with int8 products on the shared fused tables (7 per mask where the standard schedule
needs 4, no extra memory; `benchmarks/results/fused-32b-20261201`); on other CPUs the local 56-bit generator holds
float copies of every fused linear (6.4 GB peak at 0.5B, beyond a laptop at 7B) and made 3-7.5 mask slots/s at 0.5B
on 3 cores, 4-20x fewer than plain masks on the standard schedule. The service must offer it:
`client.status()["models"][model]` shows `schedule` and, with `"auto"`, the decision.

**`"auto"`.** When the model starts, the client measures the link to the service (the median round-trip time of a
few empty authenticated probes, then the upload and download time of 512 KiB each way; no content) and estimates
the time per token of both schedules from public shapes only: `round trips x RTT + bytes up / upload rate + bytes
down / download rate + client work per round trip`. It picks `"fused"` when the service offers it, the RTT is at
least `schedule_auto_rtt_ms` (3 ms) and the fused estimate is at least `schedule_auto_margin` (10 %) lower;
otherwise `"standard"`. On a slow uplink the larger values can cost more than the saved round trips, which is why
bandwidth counts. The decision with its inputs (`link.rtt_ms`, `link.up_mbps`, `link.down_mbps`, both estimates,
the reason) is in `client.status()["models"][model]["schedule_decision"]`. A service without the fused schedule
or the probe gives `"standard"` with the reason recorded; `schedule="fused"` against such a service fails with
`NotFoundError` (never a silent switch of reference).

Not combined with `"fused"` yet: `prefix_cache=True`, `factory_weights="stream"`, `lane` other than `"auto"`,
`masked_head="off"`. Strict `speculation` works on both schedules (every verify pass has `spec_rows` rows; filler
rows are masked rows on the fused schedule, so it costs `spec_rows` masks per pass).

## Speculative decoding: when to enable it

Speculation never changes an answer and never changes what the service sees (rounds, rows, bytes); it changes how
fast the answer reaches you and what it costs you. Measured on 2026-11-26 with the shipped heads (greedy decoding,
held-out prompts the heads were not trained on: open chat from UltraChat, code from MBPP):

| | open chat, tokens per round | code, tokens per round | decode speed vs off |
|---|---|---|---|
| `qwen2.5-0.5b-instruct`, `draft_head`, `spec_rows` 2 / 3 / 4 (end to end, CPU service) | 1.52 / 1.82 / 1.95 | 1.62 / 1.92 / 2.15 | chat +31 / +47 / +38 %, code +42 / +59 / +50 % |
| `qwen2.5-0.5b-instruct`, `lookup`, `spec_rows` 3 (same run) | 1.18 | 1.20 | -9 % (chat), -4 % (code) |
| `qwen2.5-7b-instruct`, `draft_head`, `spec_rows` 2 / 3 / 4 (replay of the model's own answers) | 1.45 / 1.64 / 1.72 | 1.61 / 1.94 / 2.12 | modelled at 0.2 ms round-trip time on a GPU service: +17 / +11 / +1 % (open chat) |
| `qwen2.5-7b-instruct`, `draft_head`, `spec_rows` 2 / 3 (end to end on one 4-vCPU T4 machine: service, your process and its mask factory together; earlier head of the same size, 5 prompts) | 1.53 / 1.69 | 1.59 / 1.81 | -27 / -62 %: on that machine every extra row costs the T4 (no int8 tensor-core GEMV) and the factory shares the 4 CPUs; it measures tokens per round, not a deployment |
| a code edit (the answer copies the prompt), 0.5B, `spec_rows` 3: `draft_head` / `lookup` | 2.16 / 1.98 | | +81 % / +58 % |

Enable `speculation="engine"` (or `"draft_head"`, the same head as a plain chain) when:

- one conversation at a time matters more than throughput (an interactive chat, an agent waiting on each answer);
- the mask stock keeps up with `spec_rows` times the tokens: each round takes `spec_rows` masks whatever is accepted,
  so the background factory must produce `spec_rows` times as fast as without speculation. At 7B on a small
  machine the factory, not decoding, is usually the limit (plain masks on 4 vCPUs: about 30 mask slots/s with AMX,
  3.6 with AVX2 only; `pks-v3` there was limited by about 13 MB of network per mask slot); check `client.status()` (`masks_available`) under
  your load first;
- the next request of the same `user` can wait for the previous answer's remaining rounds (they run after the answer
  streams, up to `(1 - 1 / tokens per round)` of its length).

Use `spec_rows=2` at 7B (the best measured trade on a fast service: the extra rows cost provider work and wire on
every round) and 3 at 0.5B. Use `"lookup"` only when answers mostly copy the prompt (code edits, rewrites,
retrieval); on open chat it is slower than off. Speculation stays off by default: it multiplies mask use and
per-round traffic by `spec_rows`, which makes it a loss when the mask factory or the link is the bottleneck, and it
orders requests of one `user` behind each other.

### The speculation engine

`speculation="engine"` is the recommended mode. It uses every draft source your process has and spends the
`spec_rows - 1` draft rows of a round where they are most likely to be accepted:

- **prompt lookup**: the longest run of 1 to 8 tokens at the end of the text so far that occurs earlier in the
  prompt or the conversation, and the token that followed it;
- **the draft head** on the model's own last hidden state (the head shipped for the model, or `draft_head_path`):
  its four most likely next tokens with their probabilities;
- **the local draft model**, with `engine_draft_model=True`: its chain of `spec_rows - 1` tokens with its
  probability for each, and its second choice at each step.

Each source's score is turned into an estimated acceptance probability by a small fixed table (measured on public
prompts, `pgw.engine.spec_engine.DEFAULT_CALIBRATION`). The round's rows then form a token tree grown one node at
a time: the candidate whose path is most likely to be accepted becomes the next node, and its own candidates join
the pool (the greedy expansion of the published dynamic-tree methods). Where one continuation is likely (a quoted
span, a copied line of code) the tree is a chain; where the next token is open it is wide at the first level.

Measured on 2026-12-01 (`benchmarks/spec_engine_bench.py`, greedy decoding, results and method in
`benchmarks/results/spec-engine-20261201/README.md`). Tokens per round, by `spec_rows` 2 / 3 / 4 / 6 / 8:

| text | `lookup` | `draft_head` | `engine` |
|---|---|---|---|
| `qwen2.5-0.5b-instruct`, open chat | 1.06 / 1.08 / 1.09 / 1.10 / 1.10 | 1.43 / 1.62 / 1.71 / 1.75 / 1.77 | 1.43 / 1.64 / 1.74 / 1.91 / 1.99 |
| `qwen2.5-0.5b-instruct`, document extraction with quoted spans | 1.72 / 2.21 / 2.66 / 3.27 / 3.73 | 1.82 / 2.41 / 2.98 / 3.70 / 4.34 | 1.83 / 2.52 / 3.12 / 4.06 / 5.03 |
| `qwen2.5-0.5b-instruct`, code editing | 1.52 / 1.84 / 2.04 / 2.35 / 2.49 | 1.72 / 2.25 / 2.57 / 3.09 / 3.39 | 1.78 / 2.40 / 2.87 / 3.54 / 3.96 |

These are replays of the model's exact answers to 8 prompts of each kind (96 answer tokens each) with the shipped
0.5B head and no draft model; the real client loop on the same answers gave the same counts and bit-identical
tokens. Tokens per row and per mask are these numbers divided by `spec_rows`. The engine was never below
`draft_head` at equal `spec_rows`.

With the draft model, on the saved exact chat answers of the 3B model (24 answers, 3,000 tokens; no head exists for
3B, so the engine ran on lookup and the 0.5B draft): `draft` 1.75 / 2.31 / 2.77 / 3.25 / 3.64, `tree` (from
`spec_rows` 3) 1.85 / 2.42 / 2.93 / 3.30, `engine` with `engine_draft_model=True` 1.74 / 2.30 / 2.74 / 3.30 / 3.64.
On open chat a draft model this well aligned leaves a tree little to add: the engine is within 1.5 % of the chain
(just below it up to `spec_rows` 4, at or above it from 6).

Not measured: 7B. The 7B model does not run on the benchmark machine and the repository holds no saved 7B answers
with their hidden states. The 7B head has the same held-out chat acceptance as the 0.5B head (0.47) and a higher
one on code (0.64 against 0.56), so the 0.5B rows above are the estimate for 7B without a draft model (about 2
tokens per round on open chat at `spec_rows` 8), and the 3B row is the estimate with one (3 or more from
`spec_rows` 6).

What your process spends per round, single-threaded, at 7B shapes (the shipped 7B head, a 1,024-token context,
`benchmarks/spec_engine_cpu_bench.py`): 1.2 / 2.4 / 3.6 / 5.8 / 8.1 ms at `spec_rows` 2 / 3 / 4 / 6 / 8, the same as
`draft_head`. The draft model adds about 13 ms per draft row (0.5B q8_0 GGUF on llama.cpp, 4 shared vCPUs): 37 ms at
`spec_rows` 4, 82 ms at 8, in series with the round. That is why `engine_draft_model` is off by default.

The 13 ms holds on quiet cores. llama.cpp's threads wait busily between operations, so on cores they share with
the mask factory a draft step takes three to four times as long (45-50 ms per drafted token was measured beside
12 mask threads) and the round trips next to it slow down too. Give the draft model cores of its own:
`PGW_DRAFT_CPUS=12-15` pins its threads to those CPUs and sets their number, `PGW_DRAFT_THREADS` sets the number
alone; size `PGW_MASK_THREADS` so the factory, the draft model and one core for your process's own thread do not
overlap.

`engine_draft_ahead=True` takes those steps out of the series. The draft model's next chain needs the round's
outcome (how many drafts were accepted and the model's own next token), so it cannot simply start earlier; what
can start earlier is a guess. While a round is in flight the draft model continues its own chain past the tokens
being verified: its next token (the guess for the model's next token if the whole chain is accepted) and
`spec_rows - 1` tokens after it, always `spec_rows` steps. If the tokens the round yields begin that chain, the next
round's draft-model chain is already there. If they do not, the draft model proposes nothing for that round and the
head and the lookup fill the tree as they do without a draft model: drafting again at that point would make the
time between two rounds depend on whether your text was guessed, which the service could see. So the work between
two rounds is the same on every round (the head, the lookup, and the wait for the background steps, which
normally end long before the round does), and the draft model costs CPU next to the round instead of time between
rounds. Measured end to end on `qwen2.5-0.5b-instruct` with `spec_rows` 3 on one 4-vCPU machine (service on the
same CPUs; the 0.5B pack as its own draft model, so nearly every guess holds): draft work between two rounds 165 ms
-> 6 ms, time from round to round 462 -> 393 ms, 5.7 -> 6.4 tokens/s
(`benchmarks/results/lane-20261201/README.md`). With a real draft model fewer guesses hold (a guess needs the whole
chain accepted and the next token right), so expect the draft model to contribute on roughly half of the rounds
at `spec_rows` 2 and fewer at larger `spec_rows`; it has not been measured at 7B. Not offered for `"draft"` /
`"tree"`: without the head and the lookup a round that was not guessed would carry no drafts.

What the service sees is what it sees in every strict mode: `spec_rows` rows per round, one round per generated
token, the same bytes. The tree's shape follows your text, so it stays private: tree attention is computed in your
process, a node the engine cannot fill is an ordinary masked filler row, and the work your process does per round
is fixed by `spec_rows` (`spec_rows - 1` head rows, lookup updates and draft-model steps on every round, the
rounds after the answer included; attention does the same copies for a chain as for a star). The tests compare the
service's metered round trips, rows and bytes for the same request under `"engine"` and `"lookup"`
(`tests/sdk/test_speculation.py`) and the row counts per layer for a chain, a star, a mixed tree and filler rows
only (`tests/engine/test_spec_engine.py`). Remaining timing differences are of the kind every strict mode has
(attention grows with the context; a row deeper in the tree attends to a few positions more than a shallow one).

Not available with `kv_cache="int8"` (no tree attention there) or on model variants (their heads are trained on the
base models; use `"draft"` or `"lookup"`). Rounds that carry a tree (`"engine"`, `"tree"`) run on the ordinary
round-trip path, not on the native decode driver (`pgw.engine.decode_native`): about 70 us more of your CPU per
round trip (measured at 0.5B with 3 rows: 213 against 141 us; 45 us at 7B shapes with 1 row). Chains do run on the
driver, `"draft_head"` included (reading the last hidden state for the head no longer leaves it).

### Choosing `spec_rows`

`spec_rows` is public: it is the number of rows of every round. So it must not follow your text. Choose it once per
deployment from public inputs, and leave it fixed: the library never changes it during a request, between requests,
or from the acceptance it observes (that rate is private). `pgw.sdk.spec_policy` holds the small cost model:

```
round time(R)  = fixed + round trips x (trip + (R - 1) x row_trip) + (R - 1) x draft_row
tokens/s(R)    = min( tokens per round(R) / round time(R),  tokens per round(R) x mask slots per second / R )
```

Its inputs are the acceptance table above (`PUBLIC_TAUS`, measured on public prompts; you can pass a table of your
own measured the same way), the round trips per round of the model and schedule, and rates you measure on your
deployment: the time of one round trip, what one more row adds to it, your process's drafting time per row, and
your mask factory's slots per second.

```python
from pgw.sdk.spec_policy import PassCosts, choose_spec_rows, public_taus

costs = PassCosts(trips=113, trip_ms=0.45, row_trip_ms=0.06, draft_row_ms=1.15, fixed_ms=8, mask_slots_per_s=30)
choice = choose_spec_rows(public_taus("engine", {"chat": 0.5, "extract": 0.25, "code": 0.25}), costs)
client = pgw.OpenAI(speculation="engine", spec_rows=choice.rows)
```

`python -m pgw.sdk.spec_policy --trips 113 --trip-ms 0.45 --row-trip-ms 0.06 --draft-row-ms 1.15 --fixed-ms 8
--mask-slots-per-s 30` prints the table. With these example inputs (they are not measurements of a deployment)
the policy picks `spec_rows=2` for open chat: every row past the second costs more round time than its tokens
return, and at 30 mask slots per second the masks cap `spec_rows=3` below `spec_rows=2`. Without the mask limit,
a mix with extraction and code gives 3. Larger values pay only where rows are cheap (a fast service, a
mask box that keeps up) and the text is copy-heavy.

32B: the engine needs a draft head trained for that model (`benchmarks/feature_head_distill.py`; none exists yet),
or it runs on lookup and the draft model only. A head row reads the head's weights once (11 MB at 7B, about 10 MB
per step at 32B by the size of the hidden state), so the head's cost per row stays near a millisecond; the draft
model's cost does not change with the target, but each extra row costs more provider work at 32B, which the
`row_trip` input above carries.

## Cache directory

The cache directory holds:

* **Enrollment credentials**: your client certificate and private key, created on your machine, and the
  service token. Files are created with owner-only permissions (0600). Treat the directory like an SSH key
  directory: do not share it, do not bake it into container images, do not copy it between machines.
* **Model data for your process**: tokenizer, chat template and the small plaintext parts of the model
  (embeddings, norms, per-row scales). No weights of the model's layers: those stay on our GPU. All of it is
  public and is checked against the model fingerprint the library pins (about 0.6 GB at 0.5B, 4.4 GB at 7B).
* **The public int8 weights, for mask generation only**: the background mask processes need them for their
  private check values and to build the one-time setup; they are downloaded once from us and checked against
  the same fingerprint (about 6.5 GB at 7B). The process that handles your requests never loads them. With
  `factory_weights="stream"` they are not kept ([below](#keeping-no-weights-factory_weightsstream)).
* **Mask setup** (`pks-v3` only: the fused schedule, or when chosen): the one-time material for mask generation
  (about 2.4 GB at 7B). Plain masks (the standard schedule's default) need none.
* **Fused tables** (model variants such as `qwen2.5-7b-instruct-fast`, and `schedule="fused"`): public tables
  derived once from the int8 weights and shared, memory-mapped, by your process and the mask processes
  (`<cache>/models/<fp16>/fused-tables/`; 8.6 GB and 241 s of CPU at 7B, measured on a 4 vCPU machine).
* **Mask stock**: masks prepared ahead of use, up to `mask_store_gb` (8 GB) per model.

First use of a model, once per machine: enrollment (seconds), the model data and the weights (about 11 GB at
7B, mostly the 6.5 GB of int8 weights), then the first masks. On the standard schedule (plain masks, the default)
there is no further setup: the first 32 mask slots are made on your machine right away. On the fused schedule
(`pks-v3`) the mask setup comes first: with the default `hint="auto"` your process takes the expensive part from
our service (and verifies it) or computes it itself, whichever it measures to be faster on the first two layers;
with `hint="local"` at 7B about 10 CPU-minutes on a CPU with AMX and 16 with AVX-512 VNNI (3.2 minutes on a 4-vCPU
AMX machine for the fused linears, measured 2026-12-01 on synthetic layers of the 7B's shapes); on CPUs with AVX2
only about 1.5-2 CPU-hours. On 2026-12-01, before `"auto"` chose between the two, a 16-vCPU server in our data
center was not ready 33 minutes after its first start with `qwen2.5-7b-instruct-fast`
([Supported models](models.md#first-use-setup-of-a-variant)). Later starts reuse everything and take seconds.

### Preparing a model ahead of time

**Recommended before the first traffic.** Without it, the first request of a fresh machine waits for the whole
setup (21 minutes at 7B on a 4-vCPU VM in our Kaggle run), and requests arriving during the first minutes of mask
production may be refused with `mask_exhausted`. Prepare the model beforehand, for example while the
application is being deployed:

```bash
export PGW_API_KEY=pgw_live_...
pgw sdk prepare --model qwen2.5-7b-instruct      # add --cache-dir / --state-dir if your client sets them
```

It downloads the model data and the weights and checks them against the pinned fingerprint. With plain masks (the
standard schedule's default) it then starts the model once and makes a **ready stock** of masks on this machine:
enough for one typical request (256 prompt + 256 answer tokens, times `spec_rows` with speculation; `--stock-slots
N` for another size, `0` for none), so the first chat does not wait for masks; the clients keep it topped up in
the background. With `pks-v3` it builds the mask setup in the same pass over the weights instead, on every core,
with progress lines. If it is interrupted, run it again: it continues
where it stopped (what was already built is re-checked, never trusted blindly). A client started later with
the same cache directory uses the prepared setup at once. Use the same `masked_head` setting as your clients
(`--masked-head`, default `auto`).

**Set up on a big machine once, then copy.** The mask setup depends only on public data and on values your
machine draws, so you can prepare a model on a large machine you control and copy the result to your
application hosts: copy `<cache>/models/<directory of the model>/` and (`pks-v3`) `<cache>/keys/pks-hint.key` to the same
places under the target's cache directory (nothing else: the enrollment credentials in the cache stay on their
machine). The key authenticates the setup's metadata (HMAC-SHA256 over its seeds, its noise bounds and the
SHA-256 of every file); the target uses the copied setup only if the metadata verifies under that key, and
re-hashes every file before use. Copy the key over a channel you trust and keep it readable by the client's
user only. Without the key the copied setup is ignored and rebuilt.

### Keeping no weights (`factory_weights="stream"`)

Opt-in, for hosts whose disk cannot hold the int8 weights. The mask processes need the weights only for check
values: per segment of masks, the segment's secret check vector times the weights, and per worker start (and after
every aborted segment) a set of private check values. With `"stream"` they prepare these ahead of time in passes:

1. The weights are streamed from `factory_weights_source` (our provisioning endpoint, or the public checkpoint).
   The source is not trusted: every tensor is checked against the SHA-256 in the manifest that the library's
   pinned fingerprint covers, and nothing from a pass is kept unless every tensor passed.
2. During the pass the processes draw fresh secret seeds from the operating system's random generator, exactly as
   they would on demand, and compute the check values of the next `check_stock_segments` segments and a few
   private sets with the same code. Masks, check vectors and answers are bit-identical to `"pack"`.
3. The check values go into an encrypted stock under the mask store's key (`<state>/.../factory/.../check-stock`,
   owner-only files, authenticated index). Each item is used once; its use is recorded on disk before it is read,
   so a crash or restart never hands one out twice. Tampered items are refused. The weights are dropped.
4. When the stock falls to a quarter, the next pass starts in the background.

The first setup streams the weights twice (once for the mask setup, once for the first stock). Requests always
run with checked material: if the stock is empty and no pass can reach a source, masks stop being made, and
requests wait for masks and then fail with a clear error naming the failing pass. `pgw sdk status` shows the
stock, its passes and the last error; `pgw sdk prepare --factory-weights stream` sets a model up this way and
removes a factory pack left by an earlier `"pack"` setup. Disk and network per model:
[Scaling](scaling.md#keeping-no-weights-on-the-client). Security note:
`research/reviews/weight-free-stock-security.md` (nothing weakens; the private check values now sit on disk inside
the mask store's encryption).

Plan the disk per model with [Supported models](models.md#resources-per-model). Deleting the directory is
safe: the next start enrolls again and prepares the model again. In containers, mount the cache directory
on a persistent volume so that a restart does not repeat the first-start work.

## The OpenAI-compatible port (`pgw sdk serve`)

`pgw sdk serve` puts the client library behind an HTTP port for applications that are not written in Python.
The routes are `POST /v1/chat/completions`, `GET /v1/models`, `GET /healthz`, and the chat app under `/chat`.

**Who gets an answer.** With `--token-file`, every `/v1` route needs `Authorization: Bearer <token>`, and the
chat's own calls need a session that was opened with the same token. Without a token these still answer:

| route | what it reveals |
|---|---|
| `GET /healthz` | `{"status": "ok"}`: the process is up. Nothing else, not even the model's name |
| `GET /chat`, `/chat/` and the page's files | the chat's sign-in page and its scripts, the same for everybody |
| `GET /chat/api/session`, `POST /chat/api/login` | whether this browser is signed in; the sign-in itself, which needs the token and is rate limited |

Any other path is `404`. No answer carries an `Access-Control-Allow-Origin` header, and there is no setting
that adds one, so a web page from another site cannot read an answer. API answers carry
`Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. Errors are fixed texts: they never repeat the
token or the request's messages. An error about a parameter may name that parameter.

**Limits.** Each is a flag of `pgw sdk serve` and an environment variable; the flag wins. `0` turns a limit
off, except for the timeouts and the header size.

| variable | flag | default | meaning |
|---|---|---|---|
| `PGW_SERVE_AUTH_FAILURES` | `--auth-failures` | 10 | wrong tokens one address may send before its first lockout. The lockout is 1 s, then doubles with every further wrong token. A locked-out address gets `429` with `Retry-After`, whatever token it sends. A right token after the lockout clears the count; so do 15 minutes without a wrong one. A request with no token at all is refused with `401` and is not counted |
| `PGW_SERVE_AUTH_LOCKOUT_MAX_S` | `--auth-lockout-max-s` | 900 | the longest lockout, seconds |
| `PGW_SERVE_AUTH_FAILURES_PER_MIN` | `--auth-failures-per-min` | 120 | wrong tokens per minute from all addresses together. Above it, only addresses that sent the right token within the last day are listened to; the others get `429` until the rate falls. This slows a guesser who uses many addresses without shutting your callers out |
| `PGW_SERVE_RATE_PER_MIN` | `--rate-per-min` | 600 | requests per minute with one token; beyond it `429` with `Retry-After` |
| `PGW_SERVE_RATE_TOTAL_PER_MIN` | `--rate-total-per-min` | 1200 | requests per minute with all tokens; beyond it `503` with `Retry-After` |
| `PGW_SERVE_MAX_REQUESTS` | `--max-requests` | 32 | requests in progress with one token (answering, or waiting for their turn); beyond it `429` |
| `PGW_SERVE_MAX_REQUESTS_TOTAL` | `--max-requests-total` | 64 | requests in progress with all tokens; beyond it `503` |
| `PGW_SERVE_MAX_CONNECTIONS` | `--max-connections` | 256 | open connections; one more gets `503` and is closed |
| `PGW_SERVE_MAX_HEADER_BYTES` | `--max-header-bytes` | 32768 | request line and headers together; beyond it `431`. A request body may have 8 MiB (`413` beyond; not a setting) |
| `PGW_SERVE_HEADER_TIMEOUT_S` | `--header-timeout-s` | 10 | seconds for the whole of a request's headers to arrive, however slowly they are sent |
| `PGW_SERVE_BODY_TIMEOUT_S` | `--body-timeout-s` | 120 | seconds for the whole body to arrive after the headers |
| `PGW_SERVE_IDLE_TIMEOUT_S` | `--idle-timeout-s` | 120 | seconds an idle connection stays open between two requests, and the longest a caller may stop reading an answer |
| `PGW_SERVE_TOKEN_GRACE_MIN` | `--token-grace-min` | 15 | minutes the previous token stays valid after the token file changed; `0`: it ends at once |
| `PGW_SERVE_FORWARDED_HOPS` | `--forwarded-hops` | 0 | proxies of your own in front of the port (read with `PGW_SERVE_FRONT_DOOR=proxy`, or when that is unset). `0`: the caller's address is the connection's, and no header is believed. `1`: it is the last entry of `X-Forwarded-For`, the one your proxy added; `2`: the entry before that. Entries further left were sent by the caller and are never used |
| `PGW_SERVE_PUBLIC_URL` | `--public-url` | unset | the address people reach the endpoint under (`https://llm.example.com`, with its port when it has one). With it and the chat, the endpoint tells our service the address of its chat, its name, its model and whether it is ready (at start, every minute, and when it stops), so that the platform's Chat page lists it. No token and no content is sent. A launched stack sets it |
| `PGW_SERVE_NAME` | `--name` | the host name | the endpoint's name on the platform's Chat page (a launched stack: the stack's name, which is also what a token made in the browser is kept under) |
| `PGW_SERVE_REGISTER` | `--register` / `--no-register` | on | `0`: tell the service nothing; the Chat page's *Another address* opens the chat from a typed address |
| `PGW_SERVE_PLATFORM_URL` | `--platform-url` | unset | the PGW platform's address (`https://console.example.com/platform`): the chat shows the platform's navigation as plain links to it. Nothing is loaded from there |
| `PGW_SERVE_TRUSTED_PROXY` | `--trusted-proxy` | unset | `1`: a proxy of yours ends TLS in front of the port. Unless `PGW_SERVE_FORWARDED_HOPS` is set, it also means one proxy (the same as `PGW_SERVE_FRONT_DOOR=proxy`). With `PGW_SERVE_FORWARDED_HOPS=0` it is the same as `PGW_SERVE_FRONT_DOOR=tls` |
| `PGW_SERVE_FRONT_DOOR` | `--front-door` | `direct` | what stands in front of the port. It alone decides which forwarded headers are believed, for the limits of the API and for the chat's cookie, `Origin` check and sign-in limit. `direct`: nothing; no header is believed. `tls`: a load balancer that ends TLS and adds no header (an AWS Network Load Balancer with a certificate); the scheme is https, the caller's address is the connection's, no header is believed. `cloudfront`: Amazon CloudFront; the caller's address is the last entry of `X-Forwarded-For` and the scheme is `CloudFront-Forwarded-Proto`, on requests that carry the origin secret. `proxy`: `PGW_SERVE_FORWARDED_HOPS` proxies of your own (default 1); `X-Forwarded-For`, `X-Forwarded-Proto` and `X-Forwarded-Host` are believed |
| `PGW_SERVE_ORIGIN_SECRET_FILE` | `--origin-secret-file` | unset | a file with the secret the front door adds to every request it passes on, in the header `X-PGW-Origin-Verify`. Required with `cloudfront`, optional with `proxy`. A request without it, with a wrong one, or with the header twice is treated as `direct`. The file is re-read when it changes; the secret is never logged |
| `PGW_SERVE_ORIGIN_SECRET_GRACE_MIN` | `--origin-secret-grace-min` | 60 | minutes the previous origin secret stays valid after that file changed; `0`: it ends at once |
| `PGW_SERVE_ACCESS_LOG` | `--access-log`, `--no-access-log` | on | the access log below; `0` turns it off |

How these sit with the client's own admission: one client generates up to `max_concurrent` (8) requests at a
time and queues the rest for up to `timeout`. The port admits 64 requests in progress, so eight generate and
the others wait their turn as before; the limit only stops an unbounded pile of waiting requests. The limits
count `/v1` requests. The chat under `/chat` has its own sign-in limit and is covered by the connection cap,
the size limits and the timeouts.

**Public preview of the chat.** `pgw sdk serve --chat-preview` (`PGW_CHAT_PREVIEW=1`; off by default) serves the
chat for a link that anyone may open: every browser session has its own conversations and documents, in memory
only, the page says that the client for the preview runs on this server (which sees the visitors' text), and
answers, prompts and requests per client address are limited. The API's routes and limits above do not change.
What it is for, what it does not hide, and its limits:
[PGW Chat, Public preview mode](chat.md#public-preview-mode).

| variable | flag | default | meaning |
|---|---|---|---|
| `PGW_CHAT_PREVIEW` | `--chat-preview` | off | `1`: public preview mode of the chat |
| `PGW_CHAT_PREVIEW_MAX_TOKENS` | | 512 | the longest answer of the preview's chat, tokens |
| `PGW_CHAT_PREVIEW_PROMPT_TOKENS` | | 4000 | the longest prompt of the preview's chat, tokens |
| `PGW_CHAT_PREVIEW_RATE_PER_MIN` | | 6 | chat requests per minute from one client address; the address is read as `PGW_SERVE_FRONT_DOOR` and `PGW_SERVE_FORWARDED_HOPS` say |

The other `PGW_CHAT_PREVIEW_*` limits (uploads and sign-ins per minute, answers in progress, sessions,
conversations and megabytes per session and in all, session lifetimes) are listed with their defaults in
[Public preview mode](chat.md#public-preview-mode).

**Rotating the token.** The token file is looked at when a request arrives, at most once a second, and read
again when it has changed (`kill -HUP` makes the server read it at once). From then on the new token is
accepted, and the previous one for `PGW_SERVE_TOKEN_GRACE_MIN` more minutes, so callers switch without an
outage. Replace the file in one step (write a new file, then rename it over the old one). A file that is
missing, empty or not one token (printable characters without spaces, at most 4096) changes nothing: the
last good token stays in force and one error is logged. The chat's sign-in takes the same tokens as the
API; browsers that are signed in stay so until the previous token ends, then sign in again.

**Access log.** One JSON line per request on standard output, and one more for each failed authentication:

```
{"event":"access","time":"2026-12-02T09:14:07.512Z","method":"POST","path":"/v1/chat/completions","status":200,"bytes_in":412,"bytes_out":2290,"duration_ms":5120.4,"client":"203.0.113.7","token":"5f2a9c1e"}
{"event":"auth_failure","time":"2026-12-02T09:14:09.120Z","path":"/v1/models","client":"203.0.113.9","reason":"wrong","status":401,"retry_after":0}
```

`path` has no query and is `/(other)` for anything that is not a route. `token` is the first eight hex digits
of the token's SHA-256: enough to tell the current token from the previous one, useless for guessing it.
`reason` is `missing`, `wrong`, `locked_out` or `too_many_failures`. A wrong token at the chat's sign-in
writes the same `auth_failure` line. The log never holds a header's value, a body, a prompt, an answer or a
file name. A successful `GET /healthz` is not logged, because a load balancer asks every few seconds.

## Logging

The library logs through Python's `logging` module under the `pgw` logger name. It does not log prompts,
answers, keys or credentials by design. Configure it like any other library logger:

```python
import logging
logging.getLogger("pgw").setLevel(logging.INFO)
```

## Command line

The `pgw` command installed with the package is for diagnosis:

```bash
pgw version                # library and protocol version
pgw doctor                 # environment, native extensions, exact arithmetic self-test
pgw doctor --json          # the same as JSON, for support requests
pgw setup                  # one-time setup: asks for the key once, then machine, link, model, mask plan, first stock (onboarding.md)
pgw setup --model qwen2.5-7b-instruct   # the same for a model you name (default: the default model of your key)
pgw logout                 # remove the key pgw setup stored for your user (model data and masks stay)
pgw status                 # the same as pgw sdk status
pgw sdk status             # enrolled keys, prepared models, mask stock and supply, last integrity check (no network)
pgw sdk doctor             # the key's format, the cache and state directories, the mask workers
pgw sdk doctor --online    # also contact the service and check its certificate authority against the key
pgw sdk netcheck           # line check to the service your key names (round-trip time, throughput, advice)
sudo pgw sdk hold-idle --install     # the root helper of the same-zone profile (onboarding.md); --uninstall removes it
sudo pgw sdk net-restore   # put the network card's and busy polling's previous values back now, whoever holds them
```

None of them prints your key or your service token.

### The provider's side

The provider has the same machine settings (`latency_profile`, `PGW_SERVICE_LATENCY_PROFILE`: `auto`, `on`,
`off`). Under `auto`, with a trip lane configured:

| setting | applied when | needs |
|---|---|---|
| the lane polls a connection for its next request (1000 us; one busy core per answering connection) | the host has at least 8 CPUs (or `on`) | nothing |
| CPU idle states held | always | root, or the helper |
| interrupt coalescing off, socket busy polling 50 us | always: they use no CPU at rest (0.3-0.6 % busy measured on a 4-vCPU provider, the same as the defaults); either one in effect is enough | root or `CAP_NET_ADMIN`, or the helper |

The provider's service process normally runs as an unprivileged user (uid 10001 in our images and on AWS) with no
capability, so it cannot set the last two rows itself. The root step belongs where the provider is started:
`sudo pgw sdk hold-idle --install` once on the host, before or after the service starts (the AWS provider job,
`deploy/aws/aws_job.py provider`, runs it before it starts the service). The helper is the smallest privilege
that works: the service keeps no capability at all, where `CAP_NET_ADMIN` would let a network-facing process
reconfigure the host's network. A service that may not set them logs one line and keeps serving:

```text
latency profile: network settings NOT applied: this service (uid 10001) may not change the network card's interrupt coalescing or socket busy polling (...). Run once as root on this host: sudo pgw sdk hold-idle --install   (it sets them for the whole machine and puts them back with --uninstall; no restart of the service is needed)
```

`GET /readyz` shows the state under `latency_profile`, read from the machine at most every 30 s, whoever set
them: `"network": "applied"` or `"not applied"` (then with `"network_fix": "sudo pgw sdk hold-idle --install"`),
`nic_coalesce`, `busy_poll`, `idle_states` and `read_spin_us` (`null` when the lane does not poll). A provider
that runs as root sets them itself, is a holder like a client, and puts them back when it stops
([who owns them](onboarding.md#who-owns-the-network-settings-and-the-way-back)).
