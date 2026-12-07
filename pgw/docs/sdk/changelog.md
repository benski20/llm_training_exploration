# Changelog

All notable changes to the PGW client library (`pgw-sdk`). Versions follow semantic versioning; while the
major version is 0, minor versions may change interfaces, and such changes are listed here.

## Unreleased: automatic machine settings, a short setup, an AWS launch template

* **Public preview mode of the chat** (`pgw sdk serve --chat-preview`, `PGW_CHAT_PREVIEW=1`; off by default), for
  a link that anyone may open. Every browser session has its own conversations and documents, in memory only;
  the page says on every screen that the client for the preview runs on the operator's server, which sees the
  visitors' text; answers (512 tokens), prompts (4,000 tokens) and chat requests per client address (6 per
  minute) are limited (`PGW_CHAT_PREVIEW_*`). It does not hide visitors' text from whoever runs the preview's
  client server. The API on the port is unchanged ([PGW Chat](chat.md#public-preview-mode)).
* **Chat is part of the platform.** The platform's Chat page lists your organisation's endpoints and opens one in
  the same tab; the chat, still served by your own server, shows the platform's navigation beside itself as links
  back. For the list, `pgw sdk serve --public-url URL` (set by a launched stack) tells our service the address of
  its chat, its name, its model and whether it is ready, every minute; nothing else, and `--no-register`
  (`ListOnPlatform=no`) turns it off. New options: `--public-url`, `--name`, `--no-register`, `--platform-url`.
* **The chat opens signed in.** The quickstart can make the endpoint's access token inside your browser; you
  paste it into the new hidden `AccessToken` field of the AWS form (AWS ignores hidden fields in a launch link,
  so it is never in the link), AWS stores it in the stack's secret, and the browser keeps it. The Chat page hands
  it to your server in the address's fragment, which browsers do not send; the chat signs in and removes it from
  the address and the history. Our servers never receive the token. An empty field keeps the old behaviour (the
  stack makes the token); `AccessTokenSecretArn` stays the stricter choice.
* **Launch template:** new parameters `AccessToken`, `ListOnPlatform`, `PlatformUrl` and `ConversationReuse`
  (`on` by default: with it our service can tell that a request began with the same tokens as an earlier one of
  your endpoint and how many of its tokens were new). Not launched with these yet.
* **Follow-up questions on an endpoint run only their new tokens.** `pgw sdk serve` now reuses the earlier turns
  of a conversation whenever it serves PGW Chat (`--prefix-cache auto`; before, `auto` meant the library's
  default, which is off with the encrypted output layer). The library's own default is unchanged. With reuse on,
  our service can tell that a request began with the same tokens as an earlier one of your server (it continued
  a conversation) and how many of its tokens were new, and estimate the conversation's length from timing;
  nothing about content. `--prefix-cache off` or `PGW_SERVE_PREFIX_CACHE=off` turns it off. The cache's memory
  is sized from the server (`prefix_cache_mb="auto"`: an eighth of its memory, at most four full contexts,
  1 to 16 GiB; `PGW_PREFIX_CACHE_MB` sets it), and a conversation larger than the budget is now kept up to the
  tokens that fit instead of not at all (`truncated` in the counters). Answers are bit-identical with reuse on
  or off.
* **Context through the API: clear limits, reuse reported.** A request whose messages fill the model's context
  window, or whose messages plus `max_tokens` go beyond it, is refused before anything is sent with 400
  `context_length_exceeded` (before: `bad_shape` for the first, and `max_tokens` was lowered silently for the
  second). The message names the window and the request's sizes. `max_completion_tokens` stays an upper bound
  that is clamped to the window; PGW Chat sends it. On an endpoint a streaming request that is refused or fails
  before its first token now gets the error's HTTP status and JSON body instead of status 200 with an error
  event. The endpoint's `/v1` API uses the same prefix reuse as its chat; `usage.prompt_tokens_details.cached_tokens`
  reports the reused prompt tokens. See
  [Long context and conversations](quickstart.md#long-context-and-conversations).
* **Long prompts start sooner and run faster** (measured once, 7B, a prompt of 3,999 tokens, a c7i.8xlarge
  client beside an L40S provider, empty stock: first token after 126 s instead of 258 s).
  * The trips of a prompt of more than 1,024 tokens now travel on the provider's trip lane in blocks it takes
    (prompt pass 179 s -> 99 s). `PGW_PROMPT_LANE=0` turns it off.
  * With `mask_admission="overcommit"` a long prompt whose masks are not all in stock starts when the masks of
    its first 256 tokens exist and takes the rest as the factory makes them (wait for masks 71 s -> 10 s); the
    prompt may be longer than the stock holds. A prompt whose masks are in stock runs as before. If the factory
    stops supplying masks in the middle, the request ends with a message that says so and nothing of it is
    reused. `PGW_PROMPT_STREAM=0` turns it off. `client.status()` shows `mask_stock.prompt_stream`.
  * A prompt block's masks are read and decrypted from the stock on several threads, and its check runs on the
    native pool (not yet measured on a server).
  * The blocks of a long prompt's round trips are prepared and checked on several threads side by side instead
    of one after the other (the masks of each block are read from the stock with one read and decrypted straight
    into place). The mask every row takes, the bytes sent and their order are unchanged, and every check runs
    before its result is used. Measured on a 4-vCPU machine at 7B shapes (two layers, no network): a 512-token
    prompt pass takes 0.44-0.51 s instead of 0.58-0.72 s. Not yet measured on a server.
    `PGW_PROMPT_BLOCK_THREADS=0` gives the old behaviour.
  * The client's own work inside a long prompt (its attention grows with the square of the length: 88 s of a
    243 s prompt pass at 8,000 tokens) is cheaper: the attention reads the keys and values once per eight prompt
    rows instead of once per row and may use up to 16 threads, and the norms, the SiLU gate and the residual adds
    run on the thread pool. Measured on a 4-vCPU machine at 7B shapes: that part of a 256-token step over 8,000
    tokens of context takes 475 ms instead of 673 ms (two layers). Not yet measured on a server.
    `PGW_ATTN_ROWBLOCK=0`, `PGW_ATTN_PROMPT_THREADS=8` and `PGW_FLOAT_ROW_PAR=0` give the old behaviour.
  * During a prompt that takes its masks as they are made, the mask factory no longer runs on all its threads
    for the whole pass: once the stock is ahead of the pass it makes what the pass takes and leaves the other
    cores to the pass (`PGW_MASK_YIELD_PROMPT_FOLLOW=0`: as before; with provider-assisted masks it is off
    unless set to `1`). Not yet measured on a server.
  * Answers are bit-identical with every one of these on or off; every check is as before.

* **Long prompts and documents: a mask stock on disk, and requests that start with what is in stock**
  ([Scaling](scaling.md#a-stock-on-disk-for-long-prompts-mask_store_on_disk)).
  * New option `mask_store_on_disk` (`PGW_MASK_STORE_ON_DISK`): the stock holds one request of the model's whole
    context (at most 320 GB; `mask_store_gb` overrides), limited by the disk and not by memory. The managed
    endpoint sets it with `mask_admission="overcommit"`, and its disk follows the model (270 / 370 / 390 GiB;
    template parameter `MaskStoreGB`).
  * A request that can never fit, or that would wait far beyond its time budget while the stock fills, fails
    at once with a message that says how long a prompt can start. `client.status()` and `pgw sdk status` show
    what the stock holds and admits (`mask_stock`).
  * PGW Chat budgets documents by the stock, says at upload how long a document it can take right now, shows
    "Preparing encryption masks: N of M" while an admitted message waits, and puts stock errors in plain words.
  * Why it was needed: `pgw setup` sized the stock for two minutes of demand (2,603 slots at 7B on the
    endpoint), so a prompt of a few thousand tokens was refused. Not yet run on a real server.

* **Long inputs in the SDK and in PGW Chat** ([chat](chat.md#documents), [prefix cache](configuration.md#prefix-cache)).
  * `stream.progress` on a streaming chat completion: `phase` (`queued`, `prompt`, `answer`) and the prompt
    pass's rows done of total, for a progress display while a long prompt is read. Counts only.
  * With streamed prompt masks (`PGW_PROMPT_STREAM=1`, `mask_admission="overcommit"`, both opt-in) `mask_stock`
    reports `prompt_stream` and the model's context as the longest prompt; PGW Chat's document budget follows the
    context when `--chat-document-tokens` is not set, and the chat shows "Reading your document: 40%".
  * `pgw sdk serve --prefix-cache auto|on|off` (`PGW_SERVE_PREFIX_CACHE`; default `auto`: unchanged) and
    `PGW_PREFIX_CACHE_MB` / `PGW_PREFIX_CACHE_TTL_S`. Prefix reuse is tested together with streamed prompt masks
    and lane prompt blocks: a follow-up runs only its new tokens, with the same answers.
  * A decoded token's attention on a long context uses more threads on machines with more cores than the model
    has KV heads (same results, bit for bit). Measured on 4 vCPUs only.

* **`pgw sdk serve` is held to the standard of a public API**
  ([settings](configuration.md#the-openai-compatible-port-pgw-sdk-serve)).
  * Wrong tokens are limited: after 10 from one address a lockout that starts at 1 s and doubles up to 15
    minutes (`429` with `Retry-After`), and a cap of 120 a minute over all addresses, above which only
    addresses that have authenticated before are listened to.
  * Request rate and requests in progress are limited per token and overall (600 and 1200 a minute, 32 and
    64 in progress), open connections to 256, a request's headers to 32 KiB within 10 s and its body to 120 s.
    All are `PGW_SERVE_*` variables and flags.
  * The token file is read again when it changes; the previous token stays valid for 15 minutes
    (`PGW_SERVE_TOKEN_GRACE_MIN`). A missing, empty or malformed file never turns authentication off. On the
    managed endpoint the servers read the secret again every minute, so changing it in Secrets Manager takes
    effect in about two minutes without replacing a server.
  * One line of metadata per request on standard output and a separate line per failed authentication; never
    a header, a body or a file name. The managed endpoint ships them to your CloudWatch log group.
  * Behind a proxy the caller's address is taken from `X-Forwarded-For` only as far as
    `PGW_SERVE_FORWARDED_HOPS` says.
  * Changed: a `--token-file` that is empty stops the command at start (it used to mean no token).
    `GET /healthz` answers `{"status": "ok"}` and no longer names the model (it needs no token). A
    request that is refused with `401`, `411`, `413` or `429` closes its connection. API answers carry
    `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.

* **A private chat with document upload on your endpoint** ([PGW Chat](chat.md#on-your-endpoint)).
  * `pgw sdk serve` now serves PGW Chat under `/chat/` on the API's port (`--no-chat` turns it off). Its sign-in
    takes the port's bearer token; without `--token-file` the chat is off except on `127.0.0.1`.
    The developer platform's new *Chat* page links to your address, which stays in your browser. Behind a
    reverse proxy of your own: `pgw sdk serve --trusted-proxy`.
  * Documents: attach text, Markdown, CSV, JSON, code, PDF and Word files; they are read on your machine, the
    original is not kept, and a message names what of a large document the model was given
    ([Documents](chat.md#documents)). `pypdf` joins the base dependencies and the hash-locked lists.
  * New in the app: search, rename, edit and resend, instructions per conversation, temperature and answer
    length, export, copy on code blocks, Esc to stop.
  * Changed: the open conversation is named in the address as `?c=<id>` (before: `/c/<id>`; old links
    redirect). `DELETE /api/conversations` also deletes the documents. The chat's API is otherwise as before.

* **Installing and verifying a release** ([new page](installing.md)).
  * `pip install pgw-sdk` alone is now enough for `pgw setup` and `pgw sdk serve`. Before, `pgw setup` stopped
    with `No module named 'fastapi'` unless the `gateway` extra was installed.
  * `pgw verify-release FILE --signer ...` checks a wheel or a locked requirements file against the release's
    signed `SHA256SUMS` (OpenPGP by key fingerprint, or Sigstore by workflow identity).
  * Each release carries one hash-locked requirements file per supported Python
    (`pip install --require-hashes --find-links . -r pgw-sdk-<version>-py312-linux-x86_64.txt`): the exact
    files of every dependency, with the CPU build of PyTorch, in one command.
  * Linux wheels carry a `manylinux` tag that states the oldest glibc they run on, and the build refuses a wheel
    whose native extensions need a newer one. Platforms are now listed as what has been built and run: Linux
    x86_64; Linux aarch64 and macOS on Apple silicon are planned (earlier pages named them as available).
  * `pgw doctor` says in its `packages` line when the CUDA build of PyTorch is installed on a machine without
    a GPU, and its `extras` warning says that it concerns server roles only.
  * The managed endpoint's servers check the release's signature before they install when the template
    parameter `PackageSigner` is set, and then install the dependencies hash-locked.
  * The wheel is the client only: the code of our compute service, developer platform and placement is no
    longer in it (it was, as unused modules). `pgw service serve` on a client install says that it needs the
    provider package. Nothing the client does has changed; `pgw doctor` no longer lists the service among the
    optional server roles.
  * Not yet: no release has been signed with a real release key, and `pgw-sdk` is not on the public package
    index ([what is signed and what is not](installing.md#what-is-signed-and-what-is-not)).

* **The fast lane comes back by itself after a provider restart, and a slow path is visible.** A long-running
  client (`pgw sdk serve`, an application that keeps its `pgw.OpenAI`) whose provider restarted used to leave the
  lane off for a fixed 30 seconds after every loss, answer on the slower channel meanwhile without saying so
  (`status()` kept reporting `lane: open`), and try again only when a request arrived. Now the client asks for a
  new ticket and connection in the background (0.5 s after the loss, then with back-off up to every 10 s, and at
  once when a round trip succeeds on the slower channel), logs one WARNING when the lane is lost and one when it is
  back, and reports `lane: down`, `lane_health` (reason and counters) and `slow_path` in `status()`; `pgw status`
  prints `Slow path: the fast lane is down, retrying ...`. Answers are bit-identical throughout; what happens to a
  round trip that was on the wire is unchanged. Also fixed: a striped lane session that failed while the provider
  was down no longer turns `lane_stripes` off for the life of the process. New variable `PGW_LANE_RECOVER`
  (`0`: the previous behaviour). On the fused schedule, whose lane has no slower channel behind it, a client
  used to fail every request after a provider restart until its own process was restarted; it now opens a new
  lane connection at the next round trip. See [reliability](reliability.md).
* **The developer platform has its own address for browsers.** Sign-up links and the platform now use the
  provider's web listener (port 8442 by default), which never asks a browser for a client certificate. Before, the
  platform was on the port SDK clients use, and Chrome on macOS could ask for an administrator password when the
  page opened. SDK keys are unchanged: they keep the service address.

* **Onboarding in two steps.** `pip install pgw-sdk && pgw setup`, then the code it prints. `pgw setup` without
  `PGW_API_KEY` asks for the key at a hidden prompt, checks it with our service and stores it for your user
  (`~/.local/state/pgw/api-key`, 0600 in a 0700 directory), so `OpenAI()`, `pgw sdk serve`, `pgw sdk doctor`,
  `pgw sdk netcheck` and `pgw chat` find it without an `export`; `PGW_API_KEY` and `api_key=` still take
  precedence, and `pgw logout` removes the stored key. Without a terminal and without a key it stops with one
  line that names `PGW_API_KEY` (it used to print a usage text). Without `--model` it sets up the default model
  of your key (`qwen2.5-7b-instruct` when served, else the first model that is not a variant) instead of asking
  you to choose when several are served. Its default view no longer shows the library's log lines (`--verbose`
  or `--log-level` brings them back). The developer platform's Quickstart page shows the same two steps, creates
  the key on the page, and has a second tab for customers without a server: where the provider has turned it on,
  a button that opens the AWS launch template's form with everything filled in except the API key. The page's
  install line names the release file while `pgw-sdk` is not on the public package index (provider settings
  `PGW_PLATFORM_PACKAGE_URL` and others, [CONTRACT](CONTRACT.md)). See [Onboarding](onboarding.md) and
  [Security](security.md#where-the-api-key-is-kept).

* **The mask factory yields to a running answer (automatic).** Making masks and decoding use the same memory.
  While a request decodes, the factory now pauses as long as the stock covers the running answers and the next
  request, runs on fewer threads at a rate just above consumption when it does not (a long answer, several
  answers at once, speculation), and runs at full rate when a request waits for masks and between requests. The
  masks, the checks and the one-time use of every slot are the same; a paused segment is the same segment,
  finished later. Measured on 2026-12-01, c7i.8xlarge client beside an L40S in our zone, speculation off, the
  factory producing throughout: with the CPU idle states held (the same-zone profile) Qwen2.5-14B went from
  14.08 to 14.62 tokens per second and Qwen2.5-32B stayed the same (7.66 and 7.67); a 600-token answer that
  started with 250 slots in stock completed without a wait. Without the idle-state hold yielding made 14B
  slower (13.37 to 10.44): a paused factory lets the cores sleep and every reply wakes one. So it is on only
  while the idle states are held for the client (the same-zone profile, or `sudo pgw sdk hold-idle --install`),
  and off otherwise; `pgw status --verbose` says which and why. `PGW_MASK_YIELD=1` forces it on, `=0` turns it
  off; `PGW_MASK_YIELD_RESERVE_SLOTS` sets the stock kept for the next request. No rebuild of the native
  extensions is needed. See [Onboarding](onboarding.md#the-mask-factory-yields-to-a-running-answer).
* **Long round-trip messages leave while they are encrypted.** A request or reply of more than 64 KB used to be
  encrypted whole and then written to the network. Now its first 32 KB are written as soon as they are encrypted,
  then 64 KB, 128 KB and so on, so the other side receives and decrypts while the rest is encrypted. The same TLS
  1.3 records and bytes in the same order. Measured between two processes on one 4-CPU machine (no GPU, no
  network): 4 us per round trip less at Qwen2.5-32B message sizes with one answer row (216 -> 212 us), 21 us less
  with two rows (276 -> 255 us), and the 608 KB reply of the last round trip of a token 230 us sooner. Not measured
  between two machines. `PGW_LANE_TLS_STREAM=0` turns it off (on your machine for requests; our service reads the
  same variable for replies). Needs the native extensions of this version on the side that sends.
* **Row split: one model on several providers (opt-in).** `row_provider_keys` (`PGW_ROW_PROVIDER_KEYS`) names
  the keys of further providers that each hold a slice of the output rows of every weight; every round trip goes
  to all of them at the same time and the replies are put together in row order, byte for byte the reply of one
  provider. Answers, masks and the integrity check are unchanged, and each provider sees what a single provider
  sees. For GPUs whose memory rate limits a token. Not measured on a GPU yet. See [Row split](row-split.md).
* **Mask factory: about 1.6 times the masks per second on servers with AMX, more with a current build.** Besides
  the mask products themselves, a mask segment used to spend as long again on its check vectors (two more reads
  of every weight), on fresh result buffers (4.8 GB of new memory pages per 128 answers' worth of masks at
  Qwen2.5-32B) and on thread-pool hand-offs between libraries. Now the check vectors are computed inside the mask
  product's own pass, from the weight block that is already in the CPU's cache; result buffers are zeroed and
  reused; and the hand-offs are gone. Measured on a 32-CPU server (Granite Rapids, 12 threads) at Qwen2.5-32B
  with the first of these changes: 18.5 -> 29.1 mask slots per second. The masks, the check vectors and every
  check are the same, bit for bit. Needs the native extensions of this version (`pip install` builds them; an
  older build keeps the previous speed). New switches, for diagnosis: `PGW_FACTORY_FUSED_CHECKS`, `PGW_VECMAT_AMX`,
  `PGW_FACTORY_OUT_POOL_MB`, `PGW_MASKSTORE_EARLY_WRITEBACK`; now documented: `PGW_FACTORY_BACKEND`,
  `PGW_RINGMM_ISA`, `PGW_RINGMM_AMX_KS` ([Configuration](configuration.md#environment-variables)).
* **Mask factory: cheaper starts, no restarts for nothing.** The int8 LM head the factory derives at every start
  (from the hash-checked float head; kept in memory for the life of the process) is quantized in cache-sized
  blocks on several threads: 7.8 s -> 1.3 s for the 32B head and 6.0 s -> 0.9 s for the 7B head on 4 cores (29 s
  -> 3 s on one), bit-identical. The run-time scaler no longer restarts the factory for the plan it already
  runs (with 17, 31 or any CPU count that does not divide into equal workers it restarted the factory after
  every 2-minute cool-down, each time losing the segment in progress), waits for the segment being made to be
  committed, and takes at most 3 steps.
* **The same-zone server profile.** When `pgw setup` measures a fast, low-latency connection (round trip at most
  0.5 ms, at least 8 CPUs), the client applies the machine settings that connection needs by itself at every
  start: the mask factory keeps to its own cores (12 threads on a 16-core machine, pinned away from the decode
  cores), the connection polls for replies (`PGW_LANE_SPIN_AUTO_US=4000`), and the CPUs' idle states are held
  while it runs. Nothing to set; `PGW_PROFILE=off` turns it off. A laptop or a slower connection is unchanged.
  See [Onboarding](onboarding.md#the-same-zone-server-profile).
* **The same-zone server profile also sets two network settings**: interrupt coalescing off on the network card
  that routes to our service, and socket busy polling (50 us). Measured together, on both machines, at
  Qwen2.5-32B: the connection's share of a token fell from 63.8 to 51.5 ms (6.61 to 7.04 tokens/s); not measured
  at 7B yet. A client with root or `CAP_NET_ADMIN` sets them at start; otherwise the `pgw sdk hold-idle` helper
  does, and `pgw setup --verbose` has a check line for each with the exact command. They cost kernel CPU time
  while a socket waits and more interrupts under bulk traffic, so they are set on that profile only. The
  previous values are recorded and put back by `sudo pgw sdk hold-idle --uninstall` and under `PGW_PROFILE=off`.
  Switches: `PGW_NIC_COALESCE=0`, `PGW_BUSY_POLL=0`, `PGW_BUSY_POLL_US`. **Changed:** `pgw sdk hold-idle` now
  also applies these two (and gains `--uninstall` and `--device`); run `sudo pgw sdk hold-idle --install` again
  on machines where an earlier version installed it.
* **The network settings have an owner and a way back.** Found live on AWS: a client running as root set them
  and left them set after a clean exit. Now `/run/pgw/net-tune.json` also lists the pgw processes that hold the
  settings (clients, the helper, a provider that runs as root; a process that has ended is ignored), and the
  last holder puts the recorded values back at its clean exit and on SIGTERM. A client never undoes what the
  helper or another client still holds, values that were set before pgw ran are never changed back, and
  nothing is changed when the record cannot be written. New: `sudo pgw sdk net-restore` puts them back at
  once; `pgw status --verbose` and `pgw setup --verbose` say whether they are in effect and who holds them.
  Either setting alone gives the whole gain (measured live), so nothing asks for the helper when one of them is
  in effect; `adaptive-rx off` is the option that matters on the card, and the static values are left alone when
  a driver refuses it. See [Onboarding](onboarding.md#who-owns-the-network-settings-and-the-way-back).
* **The provider's network settings no longer depend on its CPU count.** A 4-vCPU GPU host used to log "not
  applied (4 CPU(s) is fewer than 8)" and change nothing. Only the lane's polling needs spare cores; the
  idle-state hold and the two network settings are now applied on any host. A provider that does not run as
  root logs one line with the one root command (`sudo pgw sdk hold-idle --install`), `/readyz` shows
  `latency_profile.network`, and the AWS provider job installs the helper before it starts the service. See
  [Configuration](configuration.md#the-providers-side).
* **`pgw setup` uses the profile it has just measured** for the clients it starts itself, instead of logging
  "performance profile: standard (pgw setup has not measured this link)" until its record was saved.
* **The mask stock fits the machine's memory.** Found live on AWS: on a 61 GB client with 33 GB of 32B model
  files the stock grew to 40 GB (2112 slots), the model's files were pushed out of the file cache and the chat
  fell from 6.75 to 4.66 tokens/s. The stock target is now kept under what 85 % of the memory leaves beside the
  model's files and the client (829 slots, 15.9 GB, on that machine; never under one typical request), at
  setup and at every client start; a smaller `PGW_MASK_STORE_GB` asked for later wins over the size a setup
  saved; `pgw setup --verbose` and `pgw status --verbose` show the size and what set it. Not yet measured live
  with the new rule. See [Onboarding](onboarding.md#the-mask-rule).
* **`pgw setup` expects the right speed next to our GPUs**: on a same-data-centre link it measures the round
  trip again with the CPUs kept awake (as the running client keeps them) and takes the speed from the split
  measured on AWS; a 32-CPU server that printed 10.6 tokens/s and then did 18 now prints about 18 to 20.
* **`pgw setup` is short by default**: a few plain lines, one verdict (`Ready. Expect about N tokens per
  second.`) and three lines of code. A warning appears only when you can act on it, with the fix. The previous
  per-step lines, plus checks of the placement, the CPUs and the idle states, are under `--verbose`. **Changed:**
  scripts that read the `[n/6]` lines must pass `--verbose`.
* **`pgw status` is three lines by default** (speed, masks ready as a number of answers, healthy or the one thing
  to fix); the previous view is `pgw status --verbose`. **Changed:** scripts that read the old view must pass
  `--verbose` or `--json`. `client.status()` gains `speed` (the last answer's tokens per second) and `profile`.
* **New: `pgw sdk serve`**: the client behind an OpenAI-compatible HTTP port, for applications in other languages
  or on other machines of your network.
* **New: `pgw sdk hold-idle [--install]`**: a small root helper that keeps the CPUs out of their deep idle states
  for every process of the machine.
* **New: an AWS launch template** for the customer side (`deploy/aws/customer`). Version 2 is a managed private
  endpoint in your own account ([Managed private endpoint](managed-endpoint.md)): one input (the API key, kept in
  your Secrets Manager), the server chosen from the model with fallback types, placed by zone ID, behind an
  internal load balancer, replaced when it fails, updated after your approval or on a schedule. **Changed** from
  version 1: `Size`, `ApiKeySecretName`, `ApiKeyStore`, `MaskWorkers` and the mask box are gone; the outputs are
  `EndpointUrl`, `TryIt`, `AccessTokenSecret`, `Logs`, `Servers`, `Model`. Not yet launched for real.
* **Managed endpoint: reaching it and its access token**
  ([Reaching your endpoint](managed-endpoint.md#reaching-your-endpoint)).
  * A public address is only offered encrypted: `InternetFacing=yes` now needs `CertificateArn` and
    `AllowedCidr`, which takes up to eight address ranges; the listener accepts TLS 1.2 and 1.3 only.
    **Changed:** a stack that used `InternetFacing=yes` without a certificate is refused unless
    `AllowUnencryptedTest=yes` is set (for a functional test only). New parameters `DomainName` and
    `HostedZoneId` (the name on the certificate; an optional Route 53 record) and `AccessTokenSecretArn` (a
    secret of your own as the access token).
  * New outputs: `Connect` (one shell line that sets `OPENAI_BASE_URL` and `OPENAI_API_KEY`, reading the token
    from your Secrets Manager with your own AWS sign-in), `TryItPython`, `AccessTokenConsole` (a link to the
    token's page in your console), `ClientSecurityGroup` and `Encryption`. No output contains a secret.
  * New command `pgw endpoint env --stack NAME` and `pgw.sdk.endpoint.from_stack(NAME)`: the endpoint's address
    and token by stack name, for existing OpenAI code. They use `boto3` when it is installed; it is not a
    dependency.
* The provider applies the matching settings itself (`PGW_SERVICE_LATENCY_PROFILE`, default `auto`).
* New environment variables: `PGW_PROFILE`, `PGW_IDLE_HOLD`, `PGW_PIN`.
## Unreleased: more rows per round for less of your CPU

* Rounds of `speculation="engine"` and `"tree"` run on the native decode driver (they ran through Python, one
  call per round trip), as do rounds of four or more rows at 7B widths. The same answers.
* A round trip whose rows cross a chunk of the mask store no longer copies its masks before unmasking (at 7B a
  quarter of all round trips at 2 rows per round, half at 3-4): the MLP's unmask at 2 / 3 / 4 rows took
  161 / 338 / 535 us and takes 106 / 167 / 222 us.
* The outbound-noise monitor inspects a sampled round trip in one native pass on your process's own thread. It
  used torch's thread pool from two rows on, which cost milliseconds per sampled round trip when the mask factory
  had the cores (4 ms at 2 rows, 35 ms at 3, 70 ms at 4 on a busy 4-core machine; now 0.3-0.5 ms). Its counts
  are the same integers; its correlation sums are exact integer sums instead of rounded float products.
* The element-wise kernels use 512-bit lanes on CPUs with AVX-512 (same bits): a layer's work at 2 rows
  659 -> 579 us at 7B shapes.
* `PGW_DRAFT_THREADS` and `PGW_DRAFT_CPUS`: the local draft model's thread count and the CPUs its threads are
  pinned to. See [The speculation engine](configuration.md#the-speculation-engine).
* `benchmarks/decode_cpu_bench.py --rows R --spec-mode chain|draft_head|tree`: your process's time per round at
  1-8 rows, per kind of round trip; results in `benchmarks/results/client-rows-20261201/`.
* New environment variables: `PGW_PROFILE`, `PGW_IDLE_HOLD`, `PGW_PIN`, `PGW_LANE_STRIPES`,
  `PGW_LANE_STRIPE_THRESHOLD`.

## Unreleased: round trips on a data-centre link

* **New option `lane_stripes`** (`PGW_LANE_STRIPES`, off by default): each round trip's larger messages travel
  over several TLS connections at once (`lane_stripes=4`), for networks that limit every single connection, such
  as a cloud network outside a placement group. Used only when the provider offers it
  (`PGW_SERVICE_LANE_STRIPES`); every connection is verified like the first, the messages, their checks and the
  answers are unchanged, and how a message is cut depends on its length alone. If the extra connections cannot be
  opened the client continues on one connection and says so in the log. Measured on emulated paths only, not yet
  on a real one. See [WAN](wan.md#the-other-extreme-a-link-inside-one-data-centre).
* **New option `engine_draft_ahead`** (`PGW_ENGINE_DRAFT_AHEAD`, off by default; with `speculation="engine"` and
  `engine_draft_model`): the draft model's steps run while a round's round trips are in flight instead of between
  two rounds. The time between two rounds no longer includes the draft model and does not depend on your text.
  See [The speculation engine](configuration.md#the-speculation-engine).
* `speculation="draft_head"` rounds now run on the native decode driver (they left it to read the last hidden
  state): about 70 us less of your CPU per round trip, the same answers.
* The lane reads a message without sleeping inside it: the client's adaptive spin (`PGW_LANE_SPIN_AUTO_US`) now
  follows a reply body while its bytes keep arriving; the provider reads a request in one `recv` and, with
  `PGW_SERVICE_LANE_READ_SPIN_US`, polls its body the same way. Timing only: the same bytes on the wire.
  See [WAN](wan.md#the-other-extreme-a-link-inside-one-data-centre).
* `benchmarks/lane_token_bench.py`: one token's 113 round trips at 7B sizes through the real lane, on loopback,
  over a shaped link, over an emulated path, or between two machines.
## Unreleased: the 7B's default is the original model; the faster variant is an opt-in

Live runs on 2026-12-01 (`benchmarks/results/runpod/20261201-colo7b`) found that `qwen2.5-7b-instruct-fast` was not
ready 33 minutes after its first start on a 16-vCPU server in our data center, and that our service reported
ready on a 24 GB GPU that could not hold the variant.

* **Default changed:** the quickstart, the onboarding guide, the platform's quickstart page and `pgw setup` use
  `qwen2.5-7b-instruct` (standard schedule, masks made on your machine: first use 2 to 3 minutes, download
  included). `qwen2.5-7b-instruct-fast` stays available under its own name as an opt-in, with its first-use time
  stated wherever it is offered. Nothing changes for code that already names a model.
* **`pgw setup` prints the first-use setup time** of the chosen model in one line, from measurements
  (`pgw.sdk.firstuse`), and without `--model` never picks a variant next to its base model.
* **The variant's one-time mask setup is faster.** `hint="auto"` on the fused schedule now times our service's
  part on the first layer and your machine's own computation on the second, and takes the faster source for each
  further layer (same result; what comes from our service is checked as before). Our service prepares its part with
  about a fifth of the host work per block and serves it in larger requests; your machine checks a block while it
  converts the previous one. Measured on a 4-vCPU AMX machine with synthetic layers of the 7B's shapes: 3.2
  minutes when computed locally; client work per row of the service's part 121 -> 83 microseconds. Not yet timed
  against a live service.
* **The service refuses a variant that does not fit its GPU** instead of running out of memory later: the reason
  is in `/readyz` (`refused`) and in the client's `model_not_found` error ([Supported models](models.md)).

## Unreleased: one-command setup and automatic mask supply

* **New: `pgw setup --model MODEL`** (also `pgw sdk setup`). One command from an API key to a machine that is ready
  for the first call: it checks the machine, measures the link, downloads and verifies the model, chooses and sizes
  the mask method, fills a first stock, and prints the expected tokens/s and the code to copy. Safe to run again.
  It never prints the key. See [Onboarding](onboarding.md).
* **The mask supply sizes itself.** The rule (`pgw.sdk.sizing`) takes the model's size from the model's own
  metadata. A client started after `pgw setup` uses the saved plan (workers, threads, stock target) unless
  `mask_workers`, `mask_threads` or `mask_target_slots` are set.
* **Run-time scaling** (`mask_autoscale`, on by default): when demand outruns the mask supply for 20 s the client
  gives its factory every CPU and logs one line. `mask_assist="auto"` (off by default) also allows a switch to
  provider-assisted `pks-v3` masks on a fast measured link.
* **`pgw status`** (the same as `pgw sdk status`) and `client.status()` show masks in stock, the production rate,
  the recent demand, the method and workers, and a warning with the exact fix when demand exceeds supply.
* New environment variables: `PGW_MASK_THREADS`, `PGW_MASK_AUTOSCALE`, `PGW_MASK_ASSIST`.
* The platform's quickstart has a model picker, shows the region, and gives the three commands to run.

## Unreleased: local masks by default

* **Masks are made on your machine by default** (`mask_scheme="auto"`, the new default): `plain` on the standard
  schedule, i.e. `W8 r` from the fingerprint-checked public weights in a background process, with no help from our
  service, no network for masks and no one-time hint (no hint is built or fetched). The fused schedule (model
  variants such as `qwen2.5-7b-instruct-fast`) and `factory_weights="stream"` keep `pks-v3`. `"pks-v3"`, `"mlwe"`
  and `"plain"` remain selectable (`PGW_MASK_SCHEME`); `pks-v3` is still used only with the library's explicit
  acknowledgement. Why: on a 4-vCPU laptop at 7B, `pks-v3` moved about 13 MB of network per mask slot and made 0.59
  slots/s after a 19-minute hint build; plain makes about 30 slots/s with AMX and 3.6 with AVX2 only.
* Plain factory sizing: 1 worker with every CPU but one, at the lowest priority (`nice 19`), 128-slot segments (the
  first 32), low water one segment under the target (topped up while idle and during answers); a request waiting
  for masks gets the next segment sized to its shortfall. New options `mask_threads`, `mask_nice`,
  `mask_segment_slots` default to these (encrypted schemes: as before).
* `pgw sdk prepare` makes a ready stock of plain masks (one typical request: 256 prompt + 256 answer tokens, times
  `spec_rows` with speculation; `--stock-slots`, `--stock-timeout`, `--mask-scheme`), so the first chat does not
  wait for masks.

## Unreleased: customer mask box

* **New: the customer mask box.** One machine your organisation owns (on premises or in your own cloud account)
  makes the one-time masks for every laptop. Laptops then run no mask factory. The administrator runs
  `pgw maskbox serve` and `pgw maskbox pairing-code`; each user runs `pgw sdk join-mask-box <string>` once (or sets
  `PGW_MASK_BOX`). The box needs CPUs, not a GPU: by default it runs the laptops' own encrypted pks-v3 factory
  (our GPUs compute on ciphertexts; the box enrolls with your SDK key), standard and fused schedules.
  `--source plain` computes `W8 r` in plaintext on the box's own GPU instead (bit-exact start-up check; a CPU only
  with `--allow-cpu`). Segments are sealed to each laptop's store,
  signed by the box and bound to that store. Laptops pin the box's certificate, pull over HTTPS and **audit every
  segment** with randomness the box never sees (`u W` recomputed, `W r` by a secret Freivalds vector) before
  import. A box that sends a wrong mask is quarantined. See [Mask box](mask-box.md).
* With a mask box, speculation is on by default: `speculation="draft"`, `spec_rows=4` (bit-identical answers; an
  explicit `speculation` wins; not for `qwen2.5-0.5b-instruct`). The box keeps every laptop's outbox full ahead of
  time (sized for its masks per token) and fills the lowest stock first; laptops pull whenever their stock is below
  the `mask_store_gb` target. Stock levels and rates show in `client.status()`, `pgw sdk status` and
  `pgw maskbox status`.
* New options `mask_box`, `mask_box_fallback` (`"none"`: a clear `APIConnectionError` when the box cannot deliver
  and the stock is empty; `"local"`: start the local factory) and `mask_box_audit` (`"full"` / `"sample"`).
  `client.status()["mask_box"]` and `pgw sdk status` show the box.

## Unreleased: client memory (laptop-class clients)

* **Fused schedule and model variants: shared tables.** The public fused tables are derived once into the model
  cache and memory-mapped by the client process and every mask-factory process: one copy in the page cache
  instead of one private copy per process. The derivation runs in row blocks instead of whole-matrix float64
  copies. Everything is bit-identical. Measured on the 0.5B variant: setup peaks of 4.6 GB per process went down
  to 1.5 GB for the client and 0.9 GB for the factory. New option `shared_tables` (default `True`). See
  [memory](memory.md).
* **No float LM head with the folded head.** With the head folded into the last trip, the client no longer loads
  its unused float LM head, and a bfloat16 embedding table stays memory-mapped. Bit-identical.
* **New option `kv_cache`** (default `"exact"`).
  * `"bf16"` (opt-in): bfloat16 KV storage, 2x less memory, the native decode drivers kept.
  * `"int8"` (opt-in): q8_0 blocks, 3.56x less memory, Python attention path.

  Both change answers slightly, so they are not bit-identical to the reference. Masking and every integrity check
  are unchanged.

## Unreleased: alternatives (`n`) and the line check in PGW Chat

* `chat.completions.create(..., n=K)` (2 to 8) returns K alternative answers decoded together in fixed-width
  rounds; each is bit-identical to a single request with `seed + i`. See
  [Configuration](configuration.md#alternatives-n). Requests that need the model by themselves (`n > 1`, the
  experimental `parallel_answer`) now queue in arrival order with the other requests of the model instead of
  polling; `client.status()` shows the queue (`gate`).
* `OpenAI.parallel_answer` (outline-then-expand) is marked experimental: the research measured it to hurt quality
  at these model sizes. Prefer `n`.
* PGW Chat: Settings (sidebar) has a "Check my connection" line check (RTT idle and under load, bufferbloat grade,
  bandwidth, Wi-Fi or wired, expected speed, advice; it runs only when clicked) and an opt-in "Show alternatives"
  switch that regenerates an answer as 2 to 4 versions to flip between.

## Unreleased: prefix cache

* `prefix_cache=True` now works with the masked output layer (it used to turn the masked layer off) and keeps
  several cached prompts per `user`: the longest exact token prefix wins, so a system prompt shared by several
  conversations, a regenerated answer or an edited message reuse what they share. Answers and logprobs stay
  bit-identical. Opt-in with the masked output layer (`"auto"` is unchanged); see
  [Configuration](configuration.md#prefix-cache) for what the service can then infer.
* New options `prefix_cache_mb` (1024), `prefix_cache_ttl_s` (600) and `prefix_cache_scope` (`"user"`, or
  `"client"` to share across users). `client.status()` shows the cache's counters.

## Unreleased

* Worker processes with the same key and cache directory now share one admission ledger for the mask stock, so a
  request admitted in one worker never takes the masks a running answer of another worker needs.
* Requests waiting for masks are served in arrival order; a request that can never fit the stock fails at once.
* `mask_admission="overcommit"` (opt-in, `PGW_MASK_ADMISSION`).
* New page: [Scaling](scaling.md) (sizing per model and concurrency, worker processes, fairness).

## Unreleased: factory stalls and first use

* A provider that dies or cannot be reached while the mask factory makes masks no longer leaves requests waiting
  out their budget (a first request waited hours in the Kaggle 7B run): once the factory has made no progress for
  `factory_stall_s` (new option, default 120 s, `PGW_FACTORY_STALL_S`), waiting requests fail with
  `APIConnectionError` naming the provider and the factory's last error. The factory keeps retrying and, when the
  provider answers again, resumes at once instead of after its back-off. A long first-time setup that makes
  progress is still waited for.
* `pgw sdk status`, `client.status()` and request errors say `first-time setup in progress` with the share of the
  one-time hint built and an estimate of the time left, the segment being made, and whether the provider answers.
* A request that needs more masks than are in stock waits for the segment the factory is making, up to its
  `timeout`, when that segment is due in time (was: `mask_exhausted` after `mask_wait_s`).
* The docs recommend `pgw sdk prepare` before the first traffic.

## Unreleased: reliability

What happens on each failure is now written down in [Reliability](reliability.md), with a test for each.

* `close()` stops requests still running (their callers get `APIConnectionError` instead of waiting forever); a
  stream that is dropped, or whose consuming task is cancelled (an SSE client that disconnected), stops generating.
* The client certificate is renewed while the client runs; an expired one, damaged session files and a damaged
  cached model pack are replaced by themselves; a refused session enrolls again on the next request.
* The mask factory's processes never outlive the application (also after SIGKILL); a hung factory is restarted;
  a request waiting for masks makes the factory refill at once; a request that can never fit the mask stock fails
  at once (`payload_too_large`, 400).
* A key revoked mid-answer is reported as `AuthenticationError` (was a retryable 503); a full disk is reported as
  such (was a connection error).

## 0.1.0 (2026-11-25): pilot release

First release of the client library for pilot customers.

* `from pgw import OpenAI, AsyncOpenAI`: drop-in replacements for the OpenAI chat-completions client, with
  streaming and async support. The gateway runs in your process on CPU; our GPU service sees only masked data.
* Models: Qwen2.5-Instruct 0.5B, 1.5B, 3B and 7B.
* SDK keys (`pgw_...`, also from `PGW_API_KEY`) with automatic enrollment, pinned service certificate
  authority and a local cache.
* Mask schemes: `pks-v3` (default, **pending external review**), `mlwe` and `plain`.
* Integrity check (Freivalds and range check) of every result; self-check of all provider-assisted mask material.
* Prebuilt wheels with native extensions (`pgw_fast`, `pgw_ntt`, `pgw_pks`) for Linux x86_64, one wheel for
  CPython 3.11 to 3.13 (stable ABI). Linux aarch64 and macOS arm64 are planned (corrected on 2026-12-02: this
  line named them as available; no such wheel has been built).
* `pgw doctor` reports which native extensions are loaded; `pgw sdk status` and `pgw sdk doctor` show the
  enrolled keys, prepared models, mask stock and last integrity check (no secrets).
* Fingerprint pins for every supported model in the library; the one-time mask setup is built locally by
  default (`hint="local"`; `hint="provider"` is opt-in). Per-request `timeout` in `create()`.
* Content-free request reports (`usage_reports`, on by default) for the organisation's console.
* Distribution name `pgw-sdk` (import name `pgw`); proprietary license; type information included (`py.typed`).

Known limitations: no tool calling, structured output, `n > 1` or image inputs; request metadata (model,
token counts, timing) is visible to the service; no external security audit has been completed yet; the process
using the library must run in the same data center as the GPU service.
