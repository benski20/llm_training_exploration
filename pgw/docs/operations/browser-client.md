# Browser client channel (public preview)

A web page can be the PGW client: keys, masks and plaintext stay in the visitor's tab and the provider
receives masked rows only (`experiments/browser-client/README.md`). A browser cannot send an
`Authorization` header on a WebSocket and has no client certificate, so it cannot open the compute
channel `/pgw/v1/stream`. The browser channel is the provider's side of that page. It is an
authentication and transport front on the web listener and nothing else: after a session token is
checked, binary frames are handed unchanged to the same stream application and the same service
handler that serve `/pgw/v1/stream`.

It is off unless `PGW_BROWSER_CLIENT=1`. With it off, nothing is read, opened or created, and the
web listener answers every path under `/c/` with `421` as before.

Status: a preview for a public link on one GPU. Not reviewed by anyone outside the project.

## What it serves

All paths are on the web listener (`PGW_SERVICE_WEB_PORT`, default 8442), never on the main
listener.

| path | what |
|---|---|
| `POST /c/signup` | JSON `{"email": "..."}` gives `{"token", "expires_in", "limits"}`. One field, no password, no mail is sent |
| `GET /c/config` | `{"model", "ring", "manifest", "limits", "fingerprint", "rings", "stream", "signup", "subprotocol"}`; with `PGW_BROWSER_MODELS` also `"models"` (see "Several models") |
| `GET /c/`, `GET /c/<file>` | the page from `PGW_BROWSER_CLIENT_DIR` (`index.html` for `/c/`), `Cache-Control: no-cache` |
| `GET /c/assets/<file>` | public model files from `PGW_BROWSER_ASSETS_DIR`, streamed in 1 MiB pieces, `Range` supported, `Cache-Control: public, max-age=31536000, immutable`; `manifest.json` and `manifest.<name>.json`, which name the content-hashed files, are `no-cache` |
| WebSocket `/c/stream` | first message: text `{"token": "..."}`; answer: text `{"ok": true, "limits": {...}}` or a close with code 1008. After that, binary frames in both directions are the frames of `/pgw/v1/stream` |

Errors of the HTTP paths are JSON `{"error": "<code>", "message": "<sentence>"}` with status 400
(`invalid_request`, `invalid_email`), 403 (`forbidden_origin`), 404, 405, 416, 429 (`rate_limited`,
`busy`, with `Retry-After`) or 503 (`unavailable`: the model is still loading).

Every answer under `/c/` carries `Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp`, `Cross-Origin-Resource-Policy: same-origin`,
`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY` and this
policy:

```text
default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self';
connect-src 'self' wss://chat.example.org; style-src 'self'; img-src 'self'; font-src 'self';
manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
```

Scripts, workers, styles and images come from the same origin only, with nothing inline and no
`eval`; WebAssembly may be compiled. `connect-src` also spells out `wss://host` for browsers that
do not match a WebSocket against `'self'`: the hosts of `PGW_BROWSER_ORIGINS`, or, when that is
unset, the host the request named.

File names are plain segments (letters, digits, `.`, `_`, `-`; none starts with a dot), at most
eight deep. A name that leaves the directory, a hidden file, a directory and a link that points
outside the directory all answer 404. Nothing is listed.

### The stream

* The handshake is refused (HTTP 403) unless `Origin` is one of `PGW_BROWSER_ORIGINS`, or, when that
  is unset, the origin of the host the request named. This keeps other sites' pages out. A program
  that is not a browser can send any `Origin`; the token and the limits are what bind it.
* The subprotocol `pgw.v1` is selected when the client offers it.
* The first message must arrive within `PGW_BROWSER_HELLO_TIMEOUT_S`. A missing or malformed first
  message closes with 1008 and the reason `token_required` or `token_timeout`; a token that is not
  ours with `invalid_token`; an expired one with `expired_token`.
* A session that meets a limit receives a text frame `{"error": "<code>", "message": "...",
  "retry_after_s": N}` and then a close with 1008 and the code as the reason. Codes: `stream_open`
  (the session already has a connection), `too_many_streams` (this address), `busy` (all places
  taken, or the daily total used up), `budget_exhausted` (the account's or the address's day),
  `rate_limited` (the account's minute), `idle_timeout`, `session_expired`, `message_too_large`,
  `protocol` (a text frame after the first message), `unavailable` (the service is stopping).
* A compute request that is refused for a budget gets no compute-channel answer: the text frame
  and the close are the answer, so the page shows the sentence. Other compute errors (unknown
  linear, bad shape) are ordinary error frames of the compute channel and the session continues.
* The channel serves one model (`PGW_BROWSER_MODEL`, default: the first served) or the models of
  `PGW_BROWSER_MODELS`. A request for any other fingerprint is refused with `permission_denied`
  before any work and learns nothing about what else the provider serves.

### Several models

`PGW_BROWSER_MODELS` is a comma-separated list of model names or fingerprints. The first is the
default. Every listed model must be served by the service (its pack in `PGW_SERVICE_PACKS`), and
its manifest must be in `PGW_BROWSER_ASSETS_DIR`: `manifest.json` for the first model,
`manifest.<name>.json` for each other one, `<name>` being the model's name. All models share the
one flat assets directory. Once the packs are loaded the list is checked; a model that is not
served, a model listed twice, or a missing manifest ends the start with a message that names it.
Setting `PGW_BROWSER_MODELS` together with `PGW_BROWSER_MODEL` is refused.

`/c/config` then has one more key, and the page offers the choice on its sign-up screen:

```json
{"model": "qwen2.5-0.5b-instruct", "ring": "K32A12C27", "manifest": "/c/assets/manifest.json",
 "fingerprint": "...", "limits": {}, "rings": ["K32A12C27"], "stream": "/c/stream",
 "signup": "/c/signup", "subprotocol": "pgw.v1",
 "models": [
  {"model": "qwen2.5-0.5b-instruct", "ring": "K32A12C27", "manifest": "/c/assets/manifest.json", "fingerprint": "..."},
  {"model": "qwen2.5-7b-instruct", "ring": "K32A12C27", "manifest": "/c/assets/manifest.qwen2.5-7b-instruct.json", "fingerprint": "..."}]}
```

The top-level `model`, `ring`, `manifest`, `fingerprint` and `rings` are those of the first model.
The ring of an entry is `PGW_BROWSER_RING` when that model is served on it, else the model's
first ring. Without `PGW_BROWSER_MODELS` there is no `"models"` key and nothing about the
manifest is checked at the start, as before.

A session is not bound to a model: each compute request names its model by fingerprint, and any
listed model is accepted. The limits are the same for all models and are counted together; a
budget row of a request is its kernel rows divided by the number of linears of the model it names.

```bash
PGW_SERVICE_PACKS='["/srv/pgw/packs/qwen2.5-0.5b-instruct","/srv/pgw/packs/qwen2.5-7b-instruct"]'
PGW_BROWSER_MODELS=qwen2.5-0.5b-instruct,qwen2.5-7b-instruct
# in PGW_BROWSER_ASSETS_DIR: manifest.json (0.5B), manifest.qwen2.5-7b-instruct.json (7B), the files of both
```

## What it does not change

* Authentication of every other route is what it was. `allow_unauthenticated` stays off. The
  service's authenticator is not consulted on this path and gains no credential: the stream
  application behind `/c/stream` is a second instance whose only accepted credential is a random
  value made in the process for one connection, after that connection's session token was
  verified. Sending a session token, or that scheme, to `/pgw/v1/compute`, `/pgw/v1/models` or
  `/pgw/v1/stream` is refused as any unknown credential is.
* Browser sessions run as the tenant `web:<account id>`. A tenant id with a colon cannot be written
  in a tokens file, an mTLS map or an SDK key, so it cannot collide with a customer. The service's
  own tenant limits (`PGW_SERVICE_TENANT_MAX_INFLIGHT`, `PGW_SERVICE_TENANT_ROWS_PER_S`) apply to
  each such tenant as to any other. In the metrics all browser sessions are one series with the
  tenant label `web`.
* The provider learns nothing new about content. The channel reads of a request what the service
  reads to admit and bill it: the model fingerprint and the row counts. It does not log, store or
  decode a payload. The provider sees what it sees of any client: uniform masked rows, linear ids,
  row counts, timing and the visitor's network address.

## What is stored

One SQLite file (`PGW_BROWSER_DB`, mode 0600) with two tables: `accounts` (an id, the e-mail
address, when it was made and last used, how often) and `usage` per account and UTC day (`rows`:
budget rows, `kernel_rows`, `trips`, `bytes_in`, `bytes_out`, `streams`). Network addresses are held
in memory for the limits and are not written. Nothing is stored per session: a session is its
token (the account id, a random session id and the expiry, with an HMAC-SHA256 under the key in
`PGW_BROWSER_KEY_FILE`, mode 0600, made at the first start).

The e-mail address is not verified. It names the account that the budget is counted against; it
proves nothing about the visitor, and signing up with a known address gives a session of that
account (which holds no data, only a budget).

```bash
sqlite3 /var/lib/pgw/browser_accounts.db \
  "SELECT day, COUNT(*) AS accounts, ROUND(SUM(rows)) AS rows, SUM(trips) AS trips FROM usage GROUP BY day"
```

## Settings

| variable | default | meaning |
|---|---|---|
| `PGW_BROWSER_CLIENT` | off | `1` turns the channel on |
| `PGW_BROWSER_CLIENT_DIR` | none | directory of the page; unset: `/c/` answers 404 |
| `PGW_BROWSER_ASSETS_DIR` | none | directory of the public model files and `manifest.json` |
| `PGW_BROWSER_ORIGINS` | the request's host | comma-separated origins (`https://chat.example.org`) whose pages may sign up and connect |
| `PGW_BROWSER_MODEL` | first served | name or fingerprint of the one model the channel serves |
| `PGW_BROWSER_MODELS` | none | comma-separated names or fingerprints of the models the channel offers, the default first; not together with `PGW_BROWSER_MODEL` |
| `PGW_BROWSER_RING` | the model's first | ring named in `/c/config` (for every model served on it) |
| `PGW_BROWSER_DB` | `browser_accounts.db` beside the accounts database, else in `~/.pgw` | accounts and usage |
| `PGW_BROWSER_KEY_FILE` | the database's path with `.key` | session-signing key (0600); the service refuses a file others can read |
| `PGW_BROWSER_SESSION_TTL_S` | 43200 | lifetime of a session token (12 h) |
| `PGW_BROWSER_SIGNUPS_PER_HOUR` | 5 | sign-up requests per client address per hour (IPv6: per /64); malformed ones count |
| `PGW_BROWSER_SIGNUPS_PER_HOUR_TOTAL` | 300 | sign-ups per hour over all addresses |
| `PGW_BROWSER_MAX_STREAMS` | 8 | open streams in all |
| `PGW_BROWSER_MAX_STREAMS_PER_ADDRESS` | 2 | open streams per client address |
| `PGW_BROWSER_ROWS_PER_DAY` | 20000 | budget rows per account per UTC day |
| `PGW_BROWSER_ROWS_PER_MINUTE` | 1500 | budget rows per account per minute (a bucket of that size) |
| `PGW_BROWSER_ADDRESS_ROWS_PER_DAY` | 60000 | budget rows per client address per UTC day; 0: no limit. Kept in memory: a restart clears it |
| `PGW_BROWSER_TOTAL_ROWS_PER_DAY` | 2000000 | budget rows of all browser accounts per UTC day; 0: no limit |
| `PGW_BROWSER_IDLE_TIMEOUT_S` | 300 | a stream with no frame in either direction for this long is closed |
| `PGW_BROWSER_HELLO_TIMEOUT_S` | 10 | time a new connection has to send its token |
| `PGW_BROWSER_MAX_MESSAGE_BYTES` | 67108864 | largest frame; never above `PGW_SERVICE_MAX_REQUEST_BYTES` |
| `PGW_BROWSER_FORWARDED_HOPS` | 0 | reverse proxies of yours in front; see below |
| `PGW_BROWSER_MAX_PROMPT_TOKENS` | 256 | longest message the page accepts; sent to the page in `limits`, enforced by the page |
| `PGW_BROWSER_MAX_NEW_TOKENS` | 200 | longest answer the page generates; sent to the page in `limits`, enforced by the page |
| `PGW_BROWSER_MAX_CONTEXT_TOKENS` | 0 | longest conversation the page keeps; 0: not sent |

A budget row is one sequence position through the whole model: the rows of a request divided by
the number of linears of the model the request names. One prompt token or one generated token costs about one, which
is the unit the accounts meter calls a token for SDK keys. A request that names only some linears
is charged its share, so the budget bounds kernel work whatever a client sends.

The numbers the page may rely on are in `limits` of `/c/config`, of the sign-up answer and of the
stream's first answer (`rows_left_today` in the last two).

## Starting it

On one machine, CPU, no TLS, for development (the page at `http://127.0.0.1:8442/c/`):

```bash
install -d -m 700 /dev/shm/pgw-browser
pgw service token create --tenant ops --tokens-file /dev/shm/pgw-browser/tenants.txt --out /dev/shm/pgw-browser/ops.token
PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=8443 PGW_SERVICE_WEB_PORT=8442 PGW_SERVICE_DEVICE=cpu \
PGW_SERVICE_TOKENS_FILE=/dev/shm/pgw-browser/tenants.txt \
PGW_SERVICE_PACKS='["/srv/pgw/packs/qwen2.5-0.5b-instruct"]' PGW_SERVICE_RINGS='["K32A12C27"]' \
PGW_BROWSER_CLIENT=1 PGW_BROWSER_CLIENT_DIR=/srv/pgw/browser/web PGW_BROWSER_ASSETS_DIR=/srv/pgw/browser/assets \
PGW_BROWSER_DB=/dev/shm/pgw-browser/browser.db \
pgw service serve
```

The tokens file is there because the service does not start without a way to authenticate its own
clients; the browser channel does not use it.

The web listener runs for the browser client also when the developer platform is not mounted and
when the service has no TLS of its own. Without TLS it is meant for a TLS-terminating front only:
bind it to loopback or a private address (`PGW_SERVICE_WEB_HOST`). A page served over `https`
needs `wss`, a publicly trusted certificate and a DNS name; the front provides them.

For a GPU provider behind CloudFront and nginx, add to the service's environment:

```bash
PGW_SERVICE_WEB_HOST=127.0.0.1
PGW_SERVICE_WEB_PORT=8442
PGW_BROWSER_CLIENT=1
PGW_BROWSER_CLIENT_DIR=/srv/pgw/browser/web
PGW_BROWSER_ASSETS_DIR=/srv/pgw/browser/assets
PGW_BROWSER_ORIGINS=https://chat.example.org
PGW_BROWSER_FORWARDED_HOPS=2
PGW_BROWSER_DB=/var/lib/pgw/browser_accounts.db
PGW_BROWSER_MAX_MESSAGE_BYTES=33554432
```

If the service has TLS with your private CA, the web listener presents that certificate and nginx
proxies to `https://127.0.0.1:8442` with `proxy_ssl_trusted_certificate` set to the CA.

### The client's address behind a front

The limits per address need the visitor's address, not the proxy's.
`PGW_BROWSER_FORWARDED_HOPS` is the number of your own reverse proxies in front, each of which
appends the address it saw to `X-Forwarded-For`; the visitor is that entry from the right, and
whatever the visitor wrote further left is ignored (the same rule as `pgw sdk serve`). nginx
alone: 1. CloudFront, then nginx: 2. With 0, no header is believed and the connection's address
counts. With a value above 0, the host for the `Origin` check is `X-Forwarded-Host` when present,
else `Host`.

When hops are set, nothing but the front may reach the web listener's port: anything that reaches
it directly could write its own `X-Forwarded-For`.

### nginx

```nginx
server {
    listen 443 ssl;
    http2 on;
    server_name chat.example.org;
    ssl_certificate     /etc/ssl/chat.example.org/fullchain.pem;
    ssl_certificate_key /etc/ssl/chat.example.org/privkey.pem;

    proxy_http_version 1.1;
    proxy_set_header Host              $host;
    proxy_set_header X-Forwarded-Host  $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;

    location = / { return 308 /c/; }

    # sign-up and configuration: small JSON, never cached
    location = /c/signup {
        client_max_body_size 8k;
        proxy_set_header Connection "";
        proxy_pass http://127.0.0.1:8442;
    }
    location = /c/config {
        proxy_set_header Connection "";
        proxy_pass http://127.0.0.1:8442;
    }

    # the compute stream: WebSocket upgrade, no buffering, a read timeout above the idle timeout
    location = /c/stream {
        proxy_set_header Upgrade    $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_buffering off;
        proxy_read_timeout 360s;
        proxy_send_timeout 360s;
        proxy_pass http://127.0.0.1:8442;
    }

    # the page and the model files: from the listener, which sets the headers and answers Range
    location /c/ {
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_pass http://127.0.0.1:8442;
    }

    location / { return 404; }
}
```

The last `location /c/` may instead serve the two directories from disk (`alias`), which takes
large downloads off the service's event loop. nginx must then send the same headers on every
answer (the five isolation headers and the policy above, `no-cache` for the page and for
`/c/assets/manifest.json` and `/c/assets/manifest.*.json`, `public, max-age=31536000, immutable` for the other files of
`/c/assets/`) and `application/wasm` for `.wasm`; a page
without them is not cross-origin isolated and its client will not start.

In CloudFront: forward `Origin`, `Host` and the WebSocket headers to the origin for `/c/stream`
(the managed origin request policy for all viewer headers does), allow `POST` for `/c/signup`,
disable caching for `/c/signup`, `/c/config` and `/c/stream`, and cache `/c/assets/*` with the
origin's headers (the manifests are `no-cache` there). The model files have content hashes in their names, so they may be cached for a
year.

## No-download masks (experiment, unreviewed design)

**Unreviewed design: needs a cryptographer before it ships.** Design: `docs/research/no-download-masks.md`;
interface and measurements: `experiments/browser-client/NDM.md`. Off unless `PGW_BROWSER_NDM=1`; with it unset
nothing of it is imported, no route exists, `/c/config` is unchanged and the stream refuses the masked-head
fingerprint as before.

What it adds when on (the page's "No model download" choice; the full download stays the default):

* `POST /c/ndm/<op>` (`key`, `masks`, `apply`, `drop`), `Authorization: Bearer <session token>`: the provider
  computes, on ciphertexts of the page's one-time masks, the products a page without the weights cannot
  compute itself, and the embedding rows by a masked lookup. It receives ciphertext bodies, reply keys and
  masked one-hot rows: no mask, no key, no token id. Nothing of a request is logged or stored; reply keys
  live in memory (at most two per session, `PGW_BROWSER_NDM_KEY_TTL_S`).
* `/c/config` carries `"ndm": true`.
* A `masks` request may carry `"short": <rows>` in its header: the first `<rows>` slots then come with 3 bytes
  per value instead of 7 and the provider restores the 7-byte values by zero extension before the unchanged
  computation (same reply, same charge). Requests without the field are handled as before. The page uses it
  only when opened with `?hints=demand`: it then fetches nothing derived from the model before the first
  message, and takes the parts of the hint files it needs by HTTP Range requests on `/c/assets/` (the hint
  files and the manifest are the same). Unreviewed like the rest; design study:
  `docs/research/no-download-masks.md` section 12.
* `/c/stream` accepts the masked-head fingerprint of a served model (needs `PGW_SERVICE_MASKED_HEAD=also`):
  a page without the weights has no LM head. A head row is charged as half a budget row.
* Budget: the stream's counters. A mask request costs `PGW_BROWSER_NDM_ROW_COST` (4) budget rows per slot for a
  whole decoder, in proportion to the matrix's output rows, with at least half a group counted; a lookup its
  share of one decoder pass per row.

| setting | default | |
|---|---|---|
| `PGW_BROWSER_NDM` | off | the switch |
| `PGW_NDM_LIB` | none (required) | `libpgw_ndm.so`: `cd rust/pgw-ndm && RUSTFLAGS="-C target-cpu=native" cargo build --release` |
| `PGW_BROWSER_NDM_SLOTS` | 64 | slots per group; the hint files are built for one value |
| `PGW_BROWSER_NDM_THREADS` | cores - 1 | threads of one mask request (one request is computed at a time) |
| `PGW_BROWSER_NDM_CACHE_MB` | 1024 | memory for key-switch operands (64 KB per output row; see below) |
| `PGW_BROWSER_NDM_ROW_COST` | 4 | budget rows per mask slot through a whole decoder |
| `PGW_BROWSER_NDM_KEY_TTL_S`, `PGW_BROWSER_NDM_MAX_KEYS` | 900, 16 | reply keys (7.1 MB each) |
| `PGW_BROWSER_NDM_DEVICE` | `cpu` | `cpu`: the Rust kernels, as before. `cuda` or `cuda:<n>`: mask requests on that GPU (`pgw.service.ndm_torch`; the same replies bit for bit). `torch-cpu`: that code on the CPU, for tests |
| `PGW_BROWSER_NDM_STRATEGY` | `recompute` | GPU only: where key-switch operands live: `recompute` (nowhere), `disk`, `mix` (pinned in device memory, the rest from disk or recomputed) |
| `PGW_BROWSER_NDM_VRAM_MB` | 0 | `mix`: device memory for pinned operands (64 KB per output row; 28.8 GB holds all mask operands of the 0.5B model). Leave room for the served models, 3 GB of working set and 25 MB per reply key |
| `PGW_BROWSER_NDM_BATCH_MAX`, `PGW_BROWSER_NDM_BATCH_WAIT_MS` | 8, 500 | GPU only: mask requests of different sessions for one matrix answered with one pass over its operand (1: never), and the longest a request is held for another session's request to join it. A lone visitor is never held |
| `PGW_BROWSER_NDM_STORE_DIR`, `PGW_BROWSER_NDM_STORE_GB` | none, 0 (no limit) | `disk` (required) and `mix` (optional): a local directory for operands, one subdirectory per model, written on first use; 44 GB for the 0.5B model with its check values |

Files: `experiments/browser-client/tools/export_ndm.py --pack PACK --out ASSETS --manifest ASSETS/manifest.json`
writes the hint files next to the model files and adds `hints` and `ndm` to the manifest (about ten minutes on
four cores for the 0.5B model, 258 MB of hints).

**Cost. Read this before turning it on.** On the CPU (the default), making the masks of one 50-position group
for the 0.5B model costs minutes of all cores unless the key-switch operands are held in memory, and holding
them all takes about 44 GB for that model (`NDM.md`, "Provider cost"). With the default 1 GB cache every group
is recomputed. This is an experiment for measuring, not a mode to offer to visitors on a small machine.

**On a GPU** (`PGW_BROWSER_NDM_DEVICE=cuda`; still needs `PGW_NDM_LIB` for the reply keys, the public ring
elements, the lookup product and the hints). Measured on one L40S for the whole 0.5B model: 20 s per group
with `recompute` (6 GB of device memory at peak; the four cores need 269 s), 5.4 s with
`PGW_BROWSER_NDM_STRATEGY=mix` and `PGW_BROWSER_NDM_VRAM_MB=24000` (29 GB at peak; pinning takes 32 s, on first
use), about 1 s if all 28.8 GB of mask operands are pinned; the check values of a session take 10 to 12.5 s.
`disk` reads 64 KB per output row and group: at 1.8 GB/s that was no faster than recomputing. The GPU is shared
with the served models: one mask computation runs at a time and competes with inference for the device.
Requests of several visitors for the same matrix share one pass over its operand
(`PGW_BROWSER_NDM_BATCH_MAX`, `PGW_BROWSER_NDM_BATCH_WAIT_MS`); each is charged as alone. Pinned operands are
filled on first use and never evicted; they are freed when the process ends. Nothing the provider receives
changes (ciphertext bodies, reply keys, masked one-hot rows), and a wrong operand, from a damaged file or
otherwise, gives a reply the page refuses. `speed/ndm_gpu_bench.py` (in `experiments/browser-client`)
measures a machine and first verifies the GPU's replies against the Rust kernels. Larger models: `NDM.md`,
sections 6a and 9 (arithmetic).

## What remains open for a public link

* The e-mail address is not verified, so a budget per account is a budget per made-up address. What
  bounds one visitor is the sign-up limit and the row budget per network address, and what bounds
  everyone is the daily total. Visitors behind one address (a campus, a mobile carrier) share
  those.
* The service keeps a small state per tenant for its own limits, so memory grows by one record per
  browser account that computed since the start.
* Large downloads through the listener share the event loop with compute. Serve `/c/assets/` from
  nginx or the CDN when more than a few visitors arrive at once.
* The visitor trusts the page on every visit (`experiments/browser-client/README.md`, section 6).
  The headers keep other origins out of the page; they do not make the server that sends it
  untrusted.
