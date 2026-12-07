# PGW Chat: chat by encrypted inference, on your own computer

PGW Chat is a chat app with document upload, built on the client library. Your prompts and answers exist in
plaintext only on the machine that runs it. That machine encrypts what it sends to our GPUs with one-time masks and
keeps the keys. It checks every result with a cryptographic integrity check before it uses it. No server of ours
receives your words.

There are two ways to run it:

| | where it runs | how you open it |
|---|---|---|
| `pgw chat` | your own computer | the command opens it in your browser ([Start it](#start-it)) |
| on your endpoint | your server (`pgw sdk serve`, or a [managed endpoint](managed-endpoint.md)) | `http://server.internal:8000/chat/`, or the stack's `ChatUrl` output ([On your endpoint](#on-your-endpoint)) |

**Limits to know first**, for the chat on an endpoint:

- **No user accounts.** The chat has one access token. Everyone who signs in sees the same conversations
  (except in [public preview mode](#public-preview-mode), which keeps them per browser session).
- **One server only.** With more than one server behind the load balancer, a browser can lose its session and its
  conversations.
- **Plain HTTP without a certificate.** A private endpoint without a certificate sends the token and your text
  unencrypted inside your network. The page then shows a red banner.
- **No independent security review yet** of the protocol or its implementation ([Security model](security.md)).

## Start it

```bash
pipx install "pgw-sdk"              # or pip install in a virtual environment (Python 3.11+)
export PGW_API_KEY=pgw_live_...     # your key; pgw chat asks for it (hidden input) if it is not set
pgw chat                            # opens the chat in your browser
```

The first start sets the model up once on this computer, in the background, while the page shows the progress:

1. **Connecting your key** (seconds): enrollment with our service; your client key is generated here.
2. **Downloading the public model files**: checked against the fingerprint pinned in the library; an interrupted
   download resumes where it stopped.
3. **First-time setup on this machine**: the one-time mask setup, built on your CPU (at 7B 10-16 CPU-minutes on CPUs
   with AMX or AVX-512 VNNI, 1.5-2 CPU-hours with AVX2 only; smaller models proportionally less), then the first batch
   of masks.

You can close the tab during setup; it continues while `pgw chat` runs and resumes after a restart. Later starts take
seconds. `Ctrl-C` in the terminal stops the app (its background mask processes stop with it).

| option | default | meaning |
|---|---|---|
| `--model` | recommended for this computer | the model selected first; the page's model menu switches |
| `--port` | a free one | the port on 127.0.0.1 |
| `--no-browser` | off | print the link (with its one-time token) instead of opening the browser |
| `--no-history` | off | keep conversations in memory only |
| `--factory-weights stream` | `PGW_FACTORY_WEIGHTS`, else `pack` | keep no int8 weights on disk (about 6 GB less at 7B; slightly more network). Recommended on laptops |
| `--prefix-cache on` | `auto` (off with our masked output layer) | reuse earlier turns: faster long chats, but our service can tell that a request continued an earlier one ([below](#what-our-service-can-see)) |
| `--speculation engine` (or `draft_head`, `lookup`) | `PGW_SPECULATION`, else `off` | fewer round trips per token (0.5B and 7B; identical answers; `engine` is the [speculation engine](configuration.md#the-speculation-engine)); your next message waits for the previous answer's remaining rounds |
| `--schedule standard` / `fused` / `auto` | `PGW_SCHEDULE`, else **`auto`** (`standard` with `--prefix-cache on` or stream weights, which the fused schedule does not combine with yet) | `auto` measures your link once at start-up and uses the fused schedule only where it is faster: half the round trips per token (`2 x layers` instead of `4 x layers + 1`) but 1.74x the bytes, so it helps on fast links a few ms or more from the GPU and is skipped on slow uplinks or in the same data centre. Fused answers are slightly different from the standard schedule's (its own fixed, exactly computed reference; at 7B perplexity 9.45 vs 9.35, same top token 96.8 % of the time), so the choice is fixed for the life of the app and shown in its status; pass `--schedule standard` for answers identical to the library's default. The provider must offer the fused schedule, else `auto` uses standard ([Configuration](configuration.md#schedule-standard-or-fused)) |
| `--no-usage-reports` | reports on | stop sending the content-free per-request record (counts, timing, checks passed) |
| `--max-tokens` | 1024 | longest answer |
| `--cache-dir`, `--state-dir` | `PGW_CACHE_DIR`, `PGW_STATE_DIR` | where model data, masks and conversations live |
| `--demo` | off | canned answers, no model or GPU (for trying the interface; the page says "Demo") |

## Choosing a model

The model menu shows each model's memory, disk and first download, and marks the one recommended for this
computer (the largest of 0.5B / 1.5B / 3B that your cores, memory and free disk fit; 7B is your choice):

| model | memory | disk (stream mode / with weights) | first download | round trips per token |
|---|---|---|---|---|
| Qwen2.5 0.5B | 8 GB | 9 / 10 GB | 1 GB | 97 |
| Qwen2.5 1.5B | 8 GB | 11 / 13 GB | 3 GB | 113 |
| Qwen2.5 3B | 16 GB | 14 / 17 GB | 6 GB | 145 |
| Qwen2.5 7B | 32 GB | 20 / 26 GB | 11 GB | 113 |

Planning figures from [Supported models](models.md); the disk includes the mask stock (8 GB per model by default).

## How fast it is

Every token needs one masked round trip to our GPU per layer (97 to 145 trips, above). On a home connection the
round-trip time dominates: at 20 ms, a 7B or 1.5B token takes at least 2.3 s (about 1.3 s with
`--speculation draft_head`); at 5 ms, 0.6 s (0.3 s). Each answer shows its speed in tokens per second. While an
answer is slow to start, the page says it is waiting for the GPU. You can stop an answer at any time, and finished
answers are saved.

**Check my connection** (Settings, the gauge button at the bottom of the sidebar) measures the round-trip time to
the GPU service idle and under load (with a bufferbloat grade), your download and upload speed, whether you are on
Wi-Fi or a cable, and the speed to expect, with concrete advice (for example enabling smart queue management on the
router). It sends test traffic for about ten seconds, only when you click; nothing about your chats is sent and the
result stays on this computer.

**Show alternatives** (Settings, off by default) adds a button under the last answer that writes 2 to 4 versions of
it at once; flip between them with the arrows, and the conversation continues from the version you show. The
versions are computed together, so on a fast connection they take little longer than one answer; our service sees
how many versions you asked for. Not available with `--speculation`.

## What is private

The **Encrypted** indicator at the top opens "What is true right now":

* **Your words stay on this computer.** Prompts, answers, the model's working memory and its sampling exist only in
  the `pgw chat` process and the browser tab that `pgw chat` opened.
* **The GPU computes on encrypted data.** Every layer's input is encrypted with a fresh one-time mask before it
  leaves. The masks are the keys, and the GPU service never holds them.
* **Every GPU result is integrity-checked** here before use. "Computed on encrypted data" under an answer means the whole answer was
  produced with every check passing; a failed check discards the answer and pauses the model (treat it as a security
  event and tell us).
* **History** is saved as files readable only by your user account in `~/.local/state/pgw/chat/conversations/`
  (or `--state-dir`), protected at rest by your disk encryption. Delete a conversation from the sidebar (the trash
  icon), or everything with the trash icon at the bottom. `--no-history` saves nothing.

### What our service can see

Which model you use, how many tokens each request has, when you send requests and how much traffic they make, your
key (that is, your account) and your IP address. With `--prefix-cache on` (the default on an
[endpoint](#on-your-endpoint), off by default in the local app) it can also tell that a request continued an
earlier one and how many of its tokens were new, and estimate roughly how long the conversation is. It never
sees text. We do not describe this as
"end-to-end encrypted" or "anonymous": our GPUs compute on your (encrypted) data, and your key identifies your account.

## Security of the local app

* The server listens on `127.0.0.1` only. Each launch draws a random token; the page receives it in the link's
  fragment (never sent over the network) and every API call must carry it, so other users of the computer and other
  web pages cannot use your chat. Requests naming another host (DNS rebinding) or coming from another origin are
  refused.
* The page loads nothing from the internet: no fonts, scripts or images from elsewhere (strict Content-Security-
  Policy). Answers are shown as text with simple formatting; images in answers are never loaded, links open only when
  you click them and without a referrer.
* The app writes no logs containing your words, disables core dumps of its process, and never puts the token on a
  command line. Use full-disk encryption: the operating system may write memory to swap or hibernation files.

## Troubleshooting

| what the page says | what to do |
|---|---|
| "Open PGW Chat from your terminal" | the tab has no token (a bookmark, a new tab): run `pgw chat` again or use the link it printed |
| "Provider unreachable" / "Provider is not making progress" | our service cannot be reached or its GPU is stuck; your chats are safe, the app retries by itself ([Reliability](reliability.md)) |
| "Your API key was refused" | the key is wrong, revoked or expired: set a new `PGW_API_KEY` and restart |
| "Integrity check failed: answer discarded" | a GPU result failed its check; nothing unverified was shown. Report it with the time |
| setup is slow | the one-time setup is CPU-bound; on AVX2-only CPUs it takes hours at 7B; pick a smaller model or prepare it ahead with `pgw sdk prepare --model ...` |

`pgw sdk status` shows the same state from the terminal.

## On your endpoint

`pgw sdk serve` (and therefore a [managed endpoint](managed-endpoint.md)) serves the same app under `/chat/`, on
the port of the OpenAI-compatible API: `http://server.internal:8000/chat/`, or the stack's `ChatUrl` output. People in your
network open it in a browser; nothing is installed on their machines. `pgw sdk serve --no-chat` turns it off.

**Who serves what.** The chat's pages, its conversations, the reading of uploaded documents and the client
library all run on your server. Nothing of your chat is loaded from, or embedded in, a page of ours.

**Opened from the PGW platform.** The platform's *Chat* page lists your organisation's endpoints and opens one in
the same tab. From then on the address bar shows your server. The chat draws the platform's navigation beside
itself as plain links back to the platform, so the two read as one product; it loads nothing from the platform.

* *How the platform knows the address.* An endpoint with a public address (`pgw sdk serve --public-url
  https://llm.example.com`, set by a launched stack) tells our service the address of its chat, its name, the model and
  whether it is `starting`, in `setup` or `ready`: at start, every minute, and when it stops. That record is all
  the platform learns: no token and nothing of a conversation. An endpoint that has not been heard from for
  five minutes is shown as not seen, and is forgotten after a week. `--no-register` (`ListOnPlatform=no` in the
  stack) sends nothing; *Another address* on the Chat page then opens a chat from an address you type, which
  stays in your browser.
* *How the chat opens signed in.* **Our servers never receive the access token or anything you say in the
  chat.** The platform's quickstart can make the token inside your browser (256 random bits). You paste it into
  the `AccessToken` field of the AWS form, AWS stores it as a secret in your account, and the browser keeps it in
  its storage for the platform's site. *Open chat* adds it to the chat's address as the fragment (`#token=...`),
  the part of an address that browsers do not send to any server and that is not in a `Referer`. Your server's
  page takes it out of the address bar and the history before anything else runs, signs in with it as if you
  had typed it, and keeps only the session cookie. The token is handed to the first address it was used with
  and to no other. Before the first *Open chat*, check that the address shown for the endpoint is your stack's
  `ChatUrl`: the list holds what was registered with your organisation's API keys.
* *Another browser or a colleague.* The Chat page says where the token is (the secret that the stack's
  `AccessTokenSecret` output names, in your AWS account) and the chat asks for it once.
* *What you rely on.* The platform page's code handles the token inside your browser. We serve that code. It is
  one short script that makes no network request, and both pages forbid scripts from anywhere else
  (`Content-Security-Policy`) and send no `Referer`. It has not been independently reviewed. Anyone who can use
  the browser profile can open the chat. **The stricter option:** issue the token yourself, give the stack its
  secret (`AccessTokenSecretArn`), and sign in by hand; then no page of ours ever handles it.

**Sign-in.** The page asks once for the endpoint's access token (the `--token-file` token, the one your
applications send as `api_key`). The server answers with a session cookie: `HttpOnly`, `SameSite=Strict`, limited
to `/chat`, and `Secure` when the page was loaded over TLS. The token is not stored in the browser. Sessions live
in the server's memory: 12 hours without use or 7 days end one, and a restart of the service signs everyone out.
Wrong tokens at the sign-in are counted by the same lockout as wrong tokens on the API, per caller address: ten
are free, each further one locks that address out, for 1 second at first and twice as long each time, up to 15
minutes ([the limits](configuration.md)). The sign-in takes the current token and, for 15 minutes after a
rotation, the previous one; a session ends when the token it was opened with stops being accepted. Answers and
file uploads count against the port's limits on requests per minute and requests in progress, per session and
overall. Everyone who signs in sees the same conversations: the chat has one access token, not user accounts.

Without `--token-file` the chat is off on any address but `127.0.0.1`; on `127.0.0.1` it makes a token of its own
and prints the path of the 0600 file that holds it.

**Requests.** State-changing calls need the session's CSRF token and an `Origin` that is the host the browser
used; cross-site requests and CORS preflights are refused; every response carries a strict Content Security
Policy (scripts, styles and connections from the page's own origin only; no framing).

**TLS.** The server speaks plain HTTP; a load balancer or HTTPS front door in front ends TLS (`CertificateArn` on
a managed endpoint). The page judges the connection by the address the browser itself used: loaded over `https`
its cookie is `Secure`; loaded over plain `http` from another machine it shows a red banner on every screen, the
sign-in included, because the token and your text then cross the network in clear. Use that for a test only.

**Behind a reverse proxy.** When every request comes through a proxy of your own that ends TLS and sets
`X-Forwarded-Proto`, `X-Forwarded-Host` and `X-Forwarded-For`, start the service with `pgw sdk serve
--trusted-proxy` (or `PGW_SERVE_TRUSTED_PROXY=1`). The chat then takes the scheme from the proxy (the `Secure`
flag; an `http` origin is refused on an `https` deployment), checks `Origin` against the forwarded host when the
proxy rewrites `Host`, and counts wrong sign-ins per forwarded address. Do not set it when clients can reach the
port directly: they could then send those headers themselves. Without the setting the headers are ignored.
Answers are written and flushed token by token as `text/event-stream` with `Cache-Control: no-store,
no-transform` and `X-Accel-Buffering: no`; a proxy that buffers responses must have that turned off for
`/chat/api/chat` and `/v1/chat/completions`.

**One server.** Conversations, documents and sessions are kept by the server that received them. With more than
one server behind the load balancer (`Servers` above 1) a browser may reach a different one and find itself
signed out or without its conversations: use the chat with one server.

## Public preview mode

`pgw sdk serve --chat-preview` (or `PGW_CHAT_PREVIEW=1`; off by default) is for one purpose: a link that anyone
may open to try the chat with no setup, `https://<host>/chat/#token=<access token>`. The page reads the token from
the fragment, signs in and removes it from the address, as described above.

**What a preview does not do: it does not hide a visitor's text from whoever runs the preview's client server.**
In a real deployment the client library runs on your own machine, which alone sees plaintext and holds the keys.
In a preview the client runs on the server of whoever published the link, for every visitor. That server sees
every prompt, answer and uploaded document in plaintext. The GPU service still computes on encrypted data and
never sees the text, and every GPU result is still integrity-checked; the protocol is unchanged. Use test data
only, and say so to the people you give the link to.

What preview mode changes, and nothing else:

* **A notice on every screen.** The page shows one line at the top that cannot be dismissed: "Public preview: the
  client for this preview runs on our server, so use test data only. In a real deployment the client runs on your
  own machine and holds the keys." The sentences that say where plaintext lives are replaced by ones that stay
  true: the GPU computed on encrypted data and never saw the text; the preview's client server did.
* **Conversations and documents per browser session.** All visitors share one access token, so the chat's one
  store would show them each other's conversations. In preview mode each signed-in browser session has its own
  conversations and documents. A session cannot list, read, continue, rename or delete another session's, and
  another session's id answers `404` like an id that does not exist. The same holds for answers in progress.
* **Memory only.** Nothing of a preview's chats is written to disk. A session's data is dropped when the visitor
  signs out, when the session ends (2 hours without use, or 12 hours) or when the service restarts. The cookie
  is a cookie of the browser session. The page calls this "kept in memory for this browser session only".
* **Fair use limits**, per client address as the front door reports it (so state what stands in front with
  `--front-door` and `--forwarded-hops`; behind CloudFront and one proxy of your own that is `--front-door proxy
  --forwarded-hops 2`). A refusal says what the limit is and when to try again. There is no queue: when every
  answer slot is taken the page says the preview is busy.
* **Less of the server is shown and reachable.** One model (the one the service runs); no machine figures, no
  service address and no path in the page's data; no connection check; no alternatives; the free text of a failed
  start is left out of the status.

| variable | default | meaning |
|---|---|---|
| `PGW_CHAT_PREVIEW` (`--chat-preview`) | off | `1` turns preview mode on |
| `PGW_CHAT_PREVIEW_MAX_TOKENS` | 512 | the longest answer, tokens (a request for more gets this many) |
| `PGW_CHAT_PREVIEW_PROMPT_TOKENS` | 4000 | the longest prompt, tokens: the conversation, the message and what is used of its documents. A longer one is refused with "too long" before anything is sent |
| `PGW_CHAT_PREVIEW_RATE_PER_MIN` | 6 | chat requests per minute from one client address (`429` with `Retry-After`) |
| `PGW_CHAT_PREVIEW_UPLOADS_PER_MIN` | 12 | file uploads per minute from one client address |
| `PGW_CHAT_PREVIEW_SIGN_INS_PER_MIN` | 10 | sign-ins (new sessions) per minute from one client address |
| `PGW_CHAT_PREVIEW_MAX_ANSWERS` | 4 | answers in progress over all visitors (`503`, "the preview is busy") |
| `PGW_CHAT_PREVIEW_MAX_ANSWERS_PER_CLIENT` | 2 | answers in progress from one client address |
| `PGW_CHAT_PREVIEW_MAX_SESSIONS` | 500 | browser sessions kept; one more ends the session idle longest |
| `PGW_CHAT_PREVIEW_MAX_CONVERSATIONS` | 20 | conversations one session may hold |
| `PGW_CHAT_PREVIEW_SESSION_MB` | 4 | megabytes of conversations and document text one session may hold |
| `PGW_CHAT_PREVIEW_TOTAL_MB` | 512 | megabytes over all sessions; beyond it the sessions idle longest are ended |
| `PGW_CHAT_PREVIEW_UPLOAD_MB` | 5 | megabytes of one uploaded file |
| `PGW_CHAT_PREVIEW_SESSION_IDLE_MIN` | 120 | minutes without use after which a session and its data end |
| `PGW_CHAT_PREVIEW_SESSION_MAX_AGE_MIN` | 720 | minutes after sign-in at which every session ends |

`0` turns a rate or an in-progress limit off. The OpenAI-compatible API on the same port is unchanged: the
holder of the token calls it as before, under the port's own limits ([Configuration](configuration.md)). Since
the link carries that token, everyone who has the link can call the API too; a preview's token should be one
that is used for nothing else. On a [managed endpoint](managed-endpoint.md) set `PGW_CHAT_PREVIEW=1` (and any of
the limits) in `/etc/pgw/endpoint.conf` or the environment of the instance bootstrap, which passes them on to
the service.

## Documents

Attach files to a message with the paperclip, by dropping them on the page or by pasting them. Up to 8 files per
message, 20 MB each.

| type | how it is read |
|---|---|
| text, Markdown, CSV, JSON, YAML, source code and similar | decoded as UTF-8 (UTF-16 with a byte-order mark; old Windows text as a fallback); binary files are refused |
| PDF | `pypdf` (pure Python, part of the base install); the first 400 pages; password-protected files and scans without a text layer are refused |
| Word (`.docx`) | the standard library (`zipfile` and its XML parser); headers, footers and footnotes are not read |

The file is read on the machine that runs the chat (your computer with `pgw chat`, your server on an endpoint),
in a short-lived child process with a CPU-time limit, a memory limit and a time limit, so a damaged or hostile
file can only fail itself. A DOCX with a document type declaration is refused (no entity expansion, no external
entities); archives are size-checked while they are unpacked. **The original file is not kept**: only its name,
size, SHA-256 and extracted text, in a 0600 file under `<state_dir>/chat/documents/`. Deleting a conversation
deletes its documents; *Clear all data* deletes everything; a file that was attached but never sent is removed
after a day.

**How much the model reads.** Qwen2.5 7B reads 32,768 tokens at most, and every prompt token costs masked
compute, so a message brings at most 4,000 tokens of documents by default (`pgw sdk serve
--chat-document-tokens N`), and never more than half of what the model's context leaves after the answer. Each
attachment shows its size in tokens (the model's own tokenizer once the model is loaded, an estimate marked
"about" before).

With streamed prompt masks (`PGW_PROMPT_STREAM=1` and `mask_admission="overcommit"`, opt-in:
[Scaling](scaling.md)) a long message takes its masks as they are made, so the stock of masks no longer limits
its length. Without `--chat-document-tokens` the limit is then what the model's context allows: half of what the
answer leaves (about 15,800 tokens at 7B with a 1,024-token answer), the other half being for the conversation.
A number you set with `--chat-document-tokens` still wins. A document of more than 4,000 tokens that goes in
whole says so when it is uploaded ("This is a long document ... reading it takes several minutes before the
answer starts"), and while the model reads it the place of the answer shows **"Reading your document: 40%"**
with the tokens read so far (`progress` events of the chat's stream: rows done of total, counts only).

**Follow-up questions run only their new tokens.** On an endpoint the earlier turns of a conversation are
reused (`pgw sdk serve --prefix-cache auto`, the default, turns reuse on whenever the chat is served; the client
library's own default is unchanged). The second question on a long document then waits for its own few tokens,
not for the document again, and takes encryption masks only for them. Answers are bit-identical to reading the
whole conversation again.

* **What our service learns with it, stated plainly.** A reused request sends only its new tokens, so our service
  can tell that a request began with the same tokens as an earlier request of your server in the last ten minutes (the usual case: the next turn of a conversation; also a regenerated or edited turn, or a new conversation that starts with the same instructions and document), and how many of its tokens were new. From the timing of the answer it can also estimate roughly how long
  the whole conversation is (without reuse it sees that length exactly, on every turn). It learns nothing about
  what any token is: every row it receives is encrypted with a fresh one-time mask, as before. The analysis is in
  [Prefix cache](configuration.md#prefix-cache).
* **Turning it off:** `pgw sdk serve --prefix-cache off`, or `PGW_SERVE_PREFIX_CACHE=off` in the server's
  environment. Every turn then reads its whole conversation again, and our service sees every turn's full
  length instead.
* **Where it does not apply:** with a schedule other than `standard` (`PGW_SCHEDULE`) or a fused model variant
  the server starts without reuse and says so in one line at start-up.
* **Memory.** The earlier turns stay in the server's memory only (never on disk, never sent anywhere), about
  115 KB per token at 7B (460 MB at 4,000 tokens). The budget is sized from the server: an eighth of its memory,
  at most four conversations that fill the model's context, between 1 GiB and 16 GiB (8 GiB on a 64 GB server:
  about 74,000 tokens at 7B). `PGW_PREFIX_CACHE_MB` sets it yourself. Least recently used conversations are
  wiped first. A conversation larger than the whole budget is kept up to the tokens that fit, and its next turn
  reads the rest again. A conversation unused for ten minutes is wiped (`PGW_PREFIX_CACHE_TTL_S`, default 600):
  the next question after a longer pause reads the whole conversation once more.

* Documents that fit are sent whole.
* Larger ones are cut into passages of about 220 tokens and the passages closest to your message are sent, in
  reading order. "Closest" is lexical (BM25: shared words, rare words count more); there is no embedding model.
* When your message shares no word with the document ("summarise this"), the beginning is sent.

The message then says exactly what was used, for example "9 of 84 passages used, the ones closest to your
question (pages 2, 5-7)", and that notice stays with the conversation and its export. A question about a part
that was not sent cannot be answered from the document: ask more specifically, or raise the budget.

**Encryption masks set a second limit.** Every token sent to the model is protected by a one-time encryption
mask, made on your server ahead of use and kept in a stock ([Scaling](scaling.md#a-stock-on-disk-for-long-prompts-mask_store_on_disk)).
The chat budgets documents by that stock as well as by the model's context:

* The budget of a message is what the stock holds right now, less the conversation so far and a small reserve.
  A document that does not fit is cut to the closest passages as above, and the attachment says so when it is
  uploaded, for example "Right now a message can bring 1,800 tokens of documents, because the one-time
  encryption masks that protect every word sent to the model are still being prepared. 2,100 of 32,896 are
  ready. In about 4 minutes it can take 4,000 tokens."
* When not even a short passage fits, the message is not sent: the chat says when to try again, and the
  conversation stays as it was. A conversation that has grown beyond what the stock can ever hold is refused in
  the same way, with the advice to start a new one.
* A message that was admitted and waits for masks shows "Preparing encryption masks: N of M" where the answer
  will appear.
* With streamed prompt masks only the first 256 tokens' masks have to be ready for a message to start; the
  limits above then follow the model's context, and `limits.document_limit.stream` is `true`.
* `GET /chat/api/info` (`limits.document_limit`) carries the longest document a message can bring now and at
  most, and why.

An engine error about the mask stock that still reaches the chat is shown in plain words ("Too long to encrypt
in one message", "Encryption masks are still being prepared"), with the note that nothing of the message left
the server. On a [managed endpoint](managed-endpoint.md) the stock holds one request of the model's whole
context at 7B and 14B, so after its first fill the model's context is the limit that applies.

## What the app can do

Conversations with search (titles and messages), rename and delete; streaming answers with a stop button (or
Esc); regenerate; edit the last message and send it again; copy for messages, answers and code blocks; Markdown
with tables and code; instructions (a system prompt) per conversation; a model picker (on an endpoint: the models
your key serves); temperature and answer length under *Chat options, Advanced*; tokens per second under each
answer; light and dark; phone widths; export of a conversation as Markdown or JSON (written by the page, sent
nowhere); *Clear all data*. Enter sends, Shift+Enter starts a new line.

