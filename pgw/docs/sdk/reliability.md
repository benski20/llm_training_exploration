# Reliability: what happens when something fails

This page states what the client library (`from pgw import OpenAI`) does on each kind of failure, what your
application sees, and what recovers by itself. Error codes are those of [Troubleshooting](troubleshooting.md#errors-during-requests).
Every statement here is covered by a test in `tests/sdk/test_reliability.py` (end to end, against a real service
behind a fault-injection proxy) or `tests/sdk/test_reliability_unit.py`, unless marked otherwise.

## Rules that never change

* **A failed integrity check is final.** A provider result that fails its check (Freivalds, prime-field or range
  check, the outbound-noise monitor) raises `IntegrityError` and blocks the model until you call
  `reset_integrity_breaker()`. It is never retried, not by the library and not by a reconnect, so a provider
  cannot probe by answering wrongly and watching for a retry.
* **A mask is used once.** A request that stops for any reason (error, timeout, cancellation, `close()`, a dropped
  stream) burns the masks it reserved and did not use. A transport retry re-sends the *same* masked bytes of the
  same round trip (the provider learns nothing new from a copy); it never takes a new mask for old data.
* **Answers are bit-identical.** Every answer that completes is the answer of the plaintext reference, whatever
  failed and recovered on the way (the end-to-end tests compare every recovered answer bit for bit).
* **Retries stop at the first token.** Before the first token of an answer, transient failures
  (`backend_unavailable`, `unavailable`, `deadline_exceeded`) are retried `max_retries` times (default 2) with
  back-off. After the first token, the request fails: a streamed answer is never silently restarted.
* **Errors carry no secrets.** Messages and `details` never contain prompts, answers, keys, tokens or masks; the
  paths they name are your cache directories.

## Network and provider

| what happens | what you see | recovery |
|---|---|---|
| a connection is reset mid-answer (network blip, load balancer) | usually nothing: the round trip is sent again on a new connection (lane, then the stream channel, then HTTP); else a retryable error | automatic; the next request opens new connections |
| the provider is killed or restarts mid-answer | `APIConnectionError` or `NotReadyError` (`backend_unavailable` / `unavailable`, `retryable=True`) at once | the same client serves again as soon as the provider is back (new lane ticket, new connections); no restart of your process |
| the provider restarts, or the fast lane's connections are lost, while your process keeps running | answers stay bit-identical; until the lane is back they take the slower channel (several times slower on a fast link). One WARNING in the log (`the fast lane to the provider is down (...)`), `lane: down` and a `slow_path` sentence in `client.status()`, and `Slow path: the fast lane is down, retrying ...` in `pgw status` | automatic: the client asks for a new lane ticket and connection in the background (first after 0.5 s, then with back-off up to every 10 s, and at once when a round trip succeeds on the slower channel) and logs `the fast lane to the provider is back after N s`. No request has to ask for it, and none waits for an attempt. `PGW_LANE_RECOVER=0` turns the background attempts off (the first request 30 s after the loss then asks) |
| the provider is down when a request starts | retried `max_retries` times with back-off, then `NotReadyError` | as above |
| the network path hangs (packets dropped, no reset) | `APITimeoutError` when the request's `timeout` (or the client's) runs out | the next request reconnects |
| the provider refuses the session's credentials (its token store was lost, the certificate mapping is gone) | that request fails with `AuthenticationError` / `PermissionDeniedError` | the next request reconnects and enrolls again with your key (at most once a minute); no action needed |
| your key is revoked, also mid-answer | `AuthenticationError` (not retryable): the provider closes the key's connections | none: use a valid key |

## Certificates and clocks

* The mTLS client certificate the provider issues (30 days by default) is **renewed at 2/3 of its lifetime**
  while the client runs and loaded into the live connections; other processes sharing the cache pick the renewed
  pair up within 10 minutes. A renewal that fails is retried with back-off; requests keep working while the current
  certificate is valid.
* A certificate that has **expired** (a cache left idle, a machine that slept) is replaced by enrolling again:
  at the next start, or while running (the models then reconnect).
* **Clock skew.** The provider checks certificates with its own clock, so a client clock that is minutes off does
  not matter. A clock off by more than a certificate's lifetime makes fresh certificates look invalid: the library
  logs `the clock is wrong (check it, e.g. 'date -u', and enable NTP time sync)` and falls back to token
  authentication where the provider allows it. Server certificate checks follow your clock (standard TLS).

## The background mask factory

| what happens | what you see | recovery |
|---|---|---|
| the factory process crashes | nothing while masks are in stock | restarted with exponential back-off (3 s doubling to 5 min); after 3 failures in a row, a request that waits for masks fails at once with `NotReadyError` naming the factory's error |
| it is killed by the out-of-memory killer (SIGKILL) | as above; `pgw sdk status` shows `killed by SIGKILL (often the out-of-memory killer: lower mask_workers ...)` | restarted; its worker processes exit with it (never orphans) |
| it hangs (stopped, deadlocked) | as above | no heartbeat for 5 minutes (`PGW_SDK_FACTORY_HANG_S`): killed and restarted |
| your process dies, however it dies (SIGKILL included) | - | the factory and its workers stop within seconds (SIGTERM, then a hard exit after 20 s) |
| the factory halts after provider integrity failures | `NotReadyError` naming the halt once the stock is used up | operator action (`pgw factory clear-halt` after investigating), never automatic |
| a request needs more masks than are in stock | it waits up to `mask_wait_s` (default 120 s) while the factory refills now (the factory normally refills only below its low-water mark); longer, up to the request's `timeout`, while the factory is visibly making the segment it needs and expects it within that time; else `NotReadyError` (`mask_exhausted`) saying when the factory expects more masks | automatic |
| the provider dies, or cannot be reached, while the factory makes masks (connection refused or reset, TLS failure, 5xx, timeouts) | requests waiting for masks fail once the factory has made no progress for `factory_stall_s` (default 120 s): `APIConnectionError` (`backend_unavailable`, retryable) naming the provider, its probe result and the factory's last error. Detection takes `factory_stall_s` plus up to 10 s. Before 2026-11-26 a first request waited out `ready_timeout_s` (hours in the Kaggle 7B run) | the factory keeps retrying with back-off; when the provider answers again a factory waiting out a long back-off is restarted at once, and masks resume within seconds (5-8 s in the test). No action needed |
| the provider answers its health check but its mask generation stops making progress (a wedged GPU, a hung kernel) | requests waiting for masks fail with `ProviderStalledError` (an `APIConnectionError`, `backend_unavailable`, retryable; `details["reason"] = "provider_maskgen_stalled"`) once an item of your key has run on the provider for `maskgen_stall_s` (default 30 s; at least 4x the slowest recent item, 300 s for the first item of a shape after the provider starts) without finishing: detection takes the bound plus up to 5 s (4-5 s with a 4 s bound in the test). Before 2026-11-26: the factory's request waited out its 600 s budget | the factory waits; when the item finishes (the provider's operator restarts it) masks resume within seconds (1.8 s in the test) |
| the factory's runs keep failing while the provider answers (for example the provider returns 503 for mask generation) | after `factory_stall_s` without a segment: `NotReadyError` naming the factory's last error | automatic once the cause is gone |
| a request needs more masks than the stock ever holds (prompt plus `max_tokens` above `mask_target_slots`, set by `mask_store_gb`; with `mask_admission="overcommit"` the prompt alone) | `BadRequestError` (`payload_too_large`, 400) at once, naming the setting and, with `overcommit`, the longest prompt the stock takes | lower `max_tokens`, shorten the prompt or raise `mask_store_gb` |
| the stock can hold the request but is still filling, and the masks would take far longer than the request's time budget | `NotReadyError` (retryable) at once, with the slots in stock, the slots needed and about how long that takes | retry later, or send a shorter prompt now (`pgw sdk status` shows what can start) |

Several processes using the same key and cache share one factory: if its owner exits, another process takes over
within a few seconds.

**Slow is not stuck.** The library tells a long first-time setup from a stuck one by progress, not by elapsed
time: the share of the one-time hint already built, writes to the segment being made, completed segments, the
factory's heartbeat, and whether the provider answers its health check (`GET /readyz` with your session's pinned
CA and client certificate; no token and nothing else is sent; only while the first fill runs, the factory reports
an error, or a request waits). A first-time setup that keeps making progress is waited for, however long it
takes, up to `ready_timeout_s`; the request fails early only when the provider cannot be reached, or the factory
keeps failing, for `factory_stall_s`. `pgw sdk status` shows which it is:

```
  factory 2c6c430bdfeb748d: halted=False  provider_integrity_failures=0  last run never
    first-time setup in progress: building the one-time pks-v3 hint, 45% done (about 9 min left), then the first mask segment
```

or, when the provider is gone:

```
    provider not answering for 130 s: connection failed (ConnectError)
    STALLED (requests waiting for masks fail at once; the factory keeps retrying): the provider (https://provider.example.com:8443) has not answered for 130s ...
```

**The maskgen watchdog.** A provider can answer `/readyz` while its GPU no longer finishes mask generation. While
the factory makes a segment, the supervisor therefore reads your key's own maskgen progress from the provider
(`GET /pgw/v1/maskgen/status`, every 5 s, with the session's pinned CA, client certificate and token): items of
your key waiting and running there, the age of the oldest running one, the finished and failed ones and the
slowest recent one. Only your own numbers are served; the provider's public `/readyz` carries a single coarse
`"maskgen": "ok" | "stalled"` bit and nothing else (its operator sees totals on the metrics port). The bound is
progress-based: an item running longer than `maskgen_stall_s` and 4x the slowest recent item; the first item of a
(device, shape) after the provider starts gets 300 s (kernel compilation, device self-tests). Your own CPU work
(the pks-v3 encryption, the one-time hint build, a slow first segment at 32B/72B) is never on the provider's
clock, so it never counts. A provider without the endpoint (older than 2026-11-26) turns the watchdog off. The
stall shows as `phase: "maskgen_stalled"` (and the bound and item age under `maskgen`) in `supervisor.json` and
`pgw sdk status`. Tests: `tests/service/test_maskgen_progress.py` (the provider's accounting, the public bit, the
per-tenant view), `tests/sdk/test_factory_watch.py` (a fake provider that stalls; slow items that finish, a cold
first item, an idle factory and an older provider are never stalls) and `tests/sdk/test_factory_stall.py` (the
real service with a wedged maskgen item).

The same "first-time setup in progress" line is in the error a request gets if its `timeout` ends during the
setup. To keep the first requests from waiting for the setup at all, run `pgw sdk prepare` before the first
traffic ([Configuration](configuration.md#preparing-a-model-ahead-of-time)).

## Disk

* The factory never fills the disk: it stops producing when less than 2 GiB would remain free on the cache volume
  (`PGW_FACTORY_MIN_FREE_BYTES`), and the mask store keeps 1 GiB (`PGW_MASKSTORE_MIN_FREE_BYTES`). A request that
  then waits for masks fails with `NotReadyError` saying the disk is almost full and where.
* A full disk anywhere else (enrollment, provisioning, the mask store's database) gives an `InternalServerError`
  saying the disk holding the cache is full. Nothing half-written is used: provisioning resumes from its verified
  partial download (`pack.partial`), a half-written session file is detected and enrolled again. Once space is free
  the same client recovers (no restart needed).

## Damaged or partial cache

| file | what happens |
|---|---|
| session files (`enrollment.json`, the service token, `client.crt`, `client.key`, `service-ca.pem`) | checked when loaded (the CA against your key's pin, the certificate against its key); a damaged session is enrolled again |
| a cached model pack (default provisioner) | verified byte for byte against the pinned fingerprint at every start; a damaged copy is deleted and downloaded again once (checked the same way); a pack you supplied yourself (`LocalPackProvisioner`) is never touched |
| an interrupted download | resumed; bytes that failed verification are never resumed from |
| a mask segment | authenticated encryption: a damaged segment is never used as a mask |
| `status.json`, `factory-state.json` | rebuilt (the factory keeps a corrupt state file aside) |
| the mask store's database, key (`masks.kek`) or rollback counter (`masks.counter`) | **fatal, never repaired automatically**: the counter is what stops an old copy of the store from serving used masks again. The error names what to delete to start over (the stored masks are discarded) |

## Timeouts and cancellation

* `create(timeout=...)` bounds the whole request, waiting for masks and a model that is still starting included.
  The one-time setup of a model is not cancelled by a short timeout: the next request continues it.
* A stream stops generating (and burns its unused masks) when you `close()` it, leave its `with` block, stop
  iterating and drop it, or cancel the task that iterates it. A web framework that cancels its handler when the
  HTTP client disconnects therefore stops the generation too.
* Cancelling an `await client.chat.completions.create(...)` cancels the request.

## Shutdown

* `close()` (or the end of a `with` block, or interpreter exit through `atexit`) runs the dummy passes still due
  (strict speculation), then stops requests still running: their callers get `APIConnectionError` ("the request was
  stopped because the pgw client was closed") instead of waiting. It returns within about its timeout (30 s; 10 s
  at interpreter exit) and stops the factory, its workers and every thread of the library.
* Signals: Python ends a process on SIGTERM without running `atexit` unless the application handles SIGTERM (web
  servers such as uvicorn and gunicorn do, then exit normally). Without that, the factory still exits with the
  process, unused masks of running requests are never reused, but dummy passes still due (strict speculation only)
  are not run. Handle SIGTERM (`signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))`) or call `close()` to get
  them.

## Soak (2026-11-26, `benchmarks/sdk_soak.py`)

31 minutes on a 4-vCPU box: tiny model, the then-default mask scheme (pks-v3, masked head off), real service on loopback
behind the fault-injection proxy, every connection cut every 5 minutes. Per round: 4 sequential requests (greedy,
one in three streamed), 1 seeded sampled request, 4 concurrent requests from threads, 1 stream dropped after 3
chunks, 1 `AsyncOpenAI` opened and closed with one request and one stream whose consumer task is cancelled.

* 517 rounds: 5,170 answers, 517 dropped and 517 cancelled streams, 517 async clients, 6 faults; **0 errors, 0
  answers differing from the first one**.
* Client process: RSS 422 MB at 10 min, 406 / 412 / 414 / 420 MB at 15 / 20 / 25 / 31 min (the first minute
  includes warm-up at 547 MB); open file descriptors 26-48 with no trend (15 after `close()`); OS threads 45-47.
  The slow RSS drift is the masked backend's soundness caches, which are capped (65,536 entries each).
* Mask factory process: RSS 387-490 MB, 25-26 file descriptors, 5-7 threads, never restarted.
* Mask store on disk: segments 2-6 MB (bounded by the stock target); its state database grows by about 2 KB per
  request (closed reservation records, kept 30 days: `PGW_MASKSTORE_AUDIT_RETENTION_DAYS`).
* `close()` 0.44 s; no child process left afterwards.

## The fast lane after a provider restart

Every round trip of an answer normally travels on the provider's trip lane (TLS 1.3 on its own port, native code
on both ends). The lane's connections and tickets do not survive a provider restart. What the client does then:

* **An answer in progress** follows the rules of the table above: the round trip that was on the wire is sent again
  with the same bytes and the same request id on the stream channel or over HTTP (nothing new is revealed, no mask
  is used for a second input), or the request fails with a retryable error.
* **Later answers** are served on the slower channel while the lane is down. The client re-establishes the lane by
  itself, in the background, with bounded back-off, and returns to it as soon as one connection is up; measured on
  loopback with the test model, every round trip was on the lane again 1.1 to 1.5 s after the restarted provider
  answered `/readyz`.
* **You can see it.** `client.status()["models"][name]` has `lane` (`open` or `down`), `lane_health` (`state`,
  `reason`, `down_for_s`, and the counters `outages`, `recoveries`, `recover_attempts`, `slow_trips`: round trips
  the lane should have carried and did not) and, while it is not on the lane, `slow_path`. `pgw status` prints
  that sentence in place of "Everything is healthy."; `pgw status --verbose` prints it per model. The log has one
  WARNING when the lane is lost and one when it is back, not one per round trip.
* A lane that is open but refuses call after call (64 in a row) is reported the same way (`state: not_serving`
  with the provider's reason); the answers stay correct on the slower channel.

The fused schedule (model variants such as `qwen2.5-7b-instruct-fast`, `schedule="fused"`) has its own single
lane connection and no slower channel behind it. The request that finds the provider gone fails with a retryable
error (its round trip is never sent again with another mask); the next round trip opens a new connection on a new
ticket (back-off 0.5 s doubling to 5 s while the provider is down), so the library's own retry or your next
request is served. Before this release such a client failed every request until its process was restarted.
`status()` shows `lane: down` and `slow_path: the fused lane is down, retrying ...` meanwhile.
