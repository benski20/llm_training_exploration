# PGW (Private Gateway): Specification v1

Status: **normative for protocol version 1**. Owner: lead architect. Changes to anything marked
*normative* require an entry in `INTERFACE_NOTES.md` and a SPEC update in the same change.

PGW runs private LLM inference on public open-weight models (Qwen2.5, Llama 3). The heavy linear
algebra runs on our GPUs, but our compute service only ever sees uniformly random ring elements. The
customer keeps the plaintext and the small non-linear work, and holds the one-time masks.

---

## 1. Goals and non-goals

**Goals**
- Input privacy of every activation against the compute service: perfect secrecy for ideal one-time
  masks; computational at the PRG level as deployed (masks are expanded from ChaCha20 seeds, 7.3).
- Bit-exact results: masked inference gives exactly the logits of the same quantized model run locally.
- Integrity: wrong or malicious service results are detected with overwhelming probability.
- Production operations: an OpenAI-compatible API, API keys, rate limits, metrics, mTLS, crash-safe
  single-use mask accounting, reproducible model packs.
- Server cost close to ordinary int8 serving. Batching across sessions and tenants must work.

**Non-goals (v1)**
- Secret model weights. Weights are public; this is what makes the scheme cheap.
- Hiding metadata such as token counts and timing (see 3.4 for the mitigations offered).
- Protecting against a compromised gateway host. The gateway is inside the customer trust boundary.
- Training and fine-tuning. MoE and multimodal models.

## 2. Architecture

```
 customer trust boundary                                                   our infrastructure
┌──────────────────────────────────────────────────────────┐            ┌─────────────────────────┐
│  apps ──OpenAI API──▶ GATEWAY (pgw.gateway + pgw.engine)  │  x_hat     │  COMPUTE SERVICE        │
│                       plaintext: embed, norms, RoPE,      │ ─────────▶ │  (pgw.service)          │
│                       attention+KV cache, SiLU, LM head,  │  HTTP/2    │  y_hat = W8·x_hat mod2^K│
│                       sampling; mask/unmask; Freivalds    │ ◀───────── │  stateless, no logs     │
│                            ▲ reserve/take                 │  y_hat     │  public int8 weights    │
│                     MASK STORE (pgw.maskstore)            │            └─────────────────────────┘
│                     encrypted, single-use segments        │
│                            ▲ segments                     │
│   MASK FACTORY (pgw.factory) ── customer GPU/CPU, or ─────┼──▶ independent PARTNER factory
└──────────────────────────────────────────────────────────┘     (never the service operator)
          all three load the same MODEL PACK (pgw.modelpack), bound by its SHA-256 fingerprint
```

Per generated or prompt token, per layer, the four masked linear groups are `qkv` (q,k,v
concatenated), `o`, `gate_up` (gate,up concatenated) and `down`. That is `4·L` round trips per
forward pass. Prefill sends all prompt tokens of a group in one round trip.

**Protocol for one linear `y = W x (+ b)`**

| phase | where | operation |
|---|---|---|
| offline | factory | seed → `r ∈ Z_{2^K}^{n}` per slot. Store `W8·r mod 2^K` and the seed (encrypted). Store Freivalds `u`, `uᵀW8`. |
| online | gateway | `xq, sx = quantize(x)`; `x_hat = (xq + r) mod 2^K` → service |
| online | service | `y_hat = W8·x_hat mod 2^K` (K/8 int8 limb GEMMs) → gateway |
| online | gateway | check `u·y_hat == (uᵀW8)·x_hat`; `yq = centered(y_hat − W8 r)`; range check; `y = yq·sx·sw + b` |

## 3. Threat model (summary)

### 3.1 Parties and trust
| party | sees | trusted for |
|---|---|---|
| Gateway (customer) | everything in plaintext | everything (inside the customer boundary) |
| Mask store (customer) | masks, seeds | confidentiality of masks; single use |
| Mask factory (customer or partner) | seeds, masks, model | must **not collude** with the service operator |
| Compute service (us) | `x_hat`, `y_hat`, sizes, timing | nothing: assumed honest-but-curious **or malicious** |
| Network | TLS ciphertext | nothing |

### 3.2 Guarantees
- **Privacy.** Each `r` is uniform over `Z_{2^K}^n`, secret, and used exactly once, so `x_hat` is
  uniform and independent of `x`. For ideal masks this holds against unbounded adversaries; as
  deployed, masks come from HKDF-SHA-256 + ChaCha20 seeds (7.3), so the guarantee is computational at
  the PRG level (whitepaper 4.4). Either way it requires that (a) masks never reach the service, (b) no mask is reused, and (c) factory and service do
  not collude. The activation scales `sx` never leave the gateway.
- **Integrity.** Every result passes a range check and `c` Freivalds checks on every call.
  False-accept probability per call is at most `2^(−c·h)` with
  `h = K − ⌈log2(4·qmax·127·n)⌉` (`pgw.core.soundness_bits`). For K40A12, `h` is 8 at n = 4096,
  6 for Llama-3-8B `down_proj` (n = 14336) and 5 for Qwen2.5-7B `down` (n = 18944). The factory
  therefore picks `c` per pack by default (`checks` unset = smallest `c` in [2, 8] giving at least
  20 bits for the worst linear): `c = 3` for n = 4096 (24 bits) and `c = 4` for 8B-class layers
  (24 and 20 bits). Gateways and mask stores refuse segments whose checks give fewer than
  `min_soundness_bits` (default 20) before any mask row is used. **Any** failure aborts the
  request, raises `integrity_check_failed`, and trips a per-service circuit breaker (operator
  alert). An adaptive attacker who probes the check is caught with constant probability on each
  probe, and is then cut off.
  Freivalds covers the service product only. A wrong `W r` from the factory is caught by the
  factory's own self-check (7.4) and, for gross errors, by the gateway range check; an independent
  spot-check of `W r` by a party holding the weights is planned (threat model T-29). At K32A8 very
  wide layers have `h` of 1–2 bits, so even `c = 8` cannot reach the floor: such packs need K40A12
  or K48A20 (the factory warns and the gateway refuses the segments).
- **Correctness.** Results are exact modulo `2^K`. Decoding is unambiguous because
  `qmax·127·n < 2^(K−1)` (checked when a pack is loaded).

### 3.3 Catastrophic failures (must never happen; defended in depth)
1. **Mask reuse.** `x1_hat − x2_hat = x1 − x2` leaks. Defenses: durable consumption cursor before
   use (7.5), rollback detection (7.6), duplicate-row detection in the noise monitor (11.3).
2. **Unmasked send.** Defense: the outbound-noise monitor checks that payloads look uniform and fails closed.
3. **Masks or seeds reaching the service.** They are never in any wire message, and the service has no endpoint that accepts them.
4. **Factory/service collusion.** This is contractual: the partner factory must be independent of us, and customers can run the factory themselves.

### 3.4 Metadata leakage (accepted, with mitigations)
The service learns the model, the number of tokens per round (prompt length, generation length),
timing, and the tenant. Optional mitigations: batch several sessions per request (implemented),
pad prompt rows to buckets (`pad_rows_to`) and send constant-rate dummy rounds (both planned, not
implemented in v1). Each costs masks and compute. With conversation KV-prefix reuse (opt-in, 9.4b) the prompt
pass of a continued turn carries only the uncached rows, and the provider can tell that a request continued a
cached conversation.

## 4. Components and ownership

| package | dir | responsibility | runs at |
|---|---|---|---|
| `pgw.core` | `src/pgw/core` | ring math, exact ringmm (CPU/GPU), mask/unmask, Freivalds, CSPRNG, packing, fingerprints, errors, settings, logging | everywhere |
| `pgw.modelpack` | `src/pgw/modelpack` | HF checkpoint → int8 pack + manifest + fingerprint; loader | build time; all |
| `pgw.engine` | `src/pgw/engine` | plaintext transformer runtime (Qwen2, Llama), KV cache, sampling, generate/stream, `LinearBackend`s | gateway |
| `pgw.factory` | `src/pgw/factory` | mask generation (CPU/GPU), weight streaming, refill scheduler | customer / partner |
| `pgw.maskstore` | `src/pgw/maskstore` | encrypted single-use store, key providers, reservations, low-water alerts | customer |
| `pgw.wire` | `src/pgw/wire` | messages, msgpack codec, HTTP/2 client (pool, retries, mTLS), server helpers | gateway, service |
| `pgw.service` | `src/pgw/service` | stateless masked compute server: registry, kernels, batching, auth, health | us |
| `pgw.gateway` | `src/pgw/gateway` | OpenAI-compatible API, SSE, API keys, rate limits, admin | customer |
| `pgw.observability` | `src/pgw/observability` | Prometheus metrics, outbound-noise monitor, dashboard | all |
| `pgw.cli` | `src/pgw/cli` | `pgw pack/factory/maskstore/service/gateway/doctor` | all |

Dependency rule: `core` depends on nothing internal. `modelpack` depends on `core`. `wire` depends
on `core`. `maskstore` depends on `core`. `engine` depends on `core`, `modelpack`, `wire` and
`maskstore`. `factory` depends on `core`, `modelpack`, `maskstore`, `wire` and `hemask`. `hemask` (encrypted mask
generation) depends on `core` and `wire`. `service` depends on `core`, `modelpack`, `wire`, `hemask` and
`observability`. `gateway` depends on everything except `service` and
`factory`. `cli` may import anything, lazily. **`service` must never import `maskstore` or
`factory`.** CI enforces this with an import-graph test.

## 5. Arithmetic and quantization (normative)

- **Ring** `Z_{2^K}`, `K ∈ {32, 40, 48}`, multiple of 8 in [16, 56]. Presets: `K32A12C27`
  (**default**, see below), `K40A12` (previous default), `K48A20` (max quality), `K32A8` (cheapest, measured lossy: ppl 11.09 vs 10.93 for
  Qwen2.5-0.5B). `K32A12C27` (default): a 32-bit ring with a per-call output cap of 2^27. The gateway
  quantizes each token with the most activation bits (up to 12) for which the exact Cauchy-Schwarz bound
  `max_j ||W8_j||_2 * ||xq||_2 <= 2^27` holds. That makes any layer width decodable, and the range check
  and Freivalds use 2^27 (7 vectors give at least 20 bits). It is lossless on Qwen2.5-0.5B, 1.5B and 7B
  (perplexity identical to `K40A12`, no token reduced) and gives 20% less traffic, service work and mask
  storage. Encrypted mask generation uses q = 2^56 with it. Canonical values are `int64` in `[0, 2^K)`. Centered values are in `[−2^(K−1), 2^(K−1))`.
- **Weights:** int8, symmetric per output row: `sw[j] = max_i |W[j,i]| / 127` (1.0 for zero rows),
  `W8 = clamp(round(W/sw), −127, 127)`. The value −128 is never produced, but the kernels handle it.
- **Activations:** signed A-bit, per token: `qmax = 2^(A−1) − 1`, `sx[t] = max_i |x[t,i]| / qmax`
  (1.0 for zero rows), `xq = clamp(round(x/sx), −qmax, qmax)`. Non-finite input raises an error.
- **Output:** `y = yq · sx[t] · sw[j] + b[j]` in float64, then cast. Biases stay float and are applied by the gateway.
- **Headroom:** `qmax·127·n < 2^(K−1)`, checked by `RingParams.check_in_features`.
- **Ring matmul** (`pgw.core.ringmm`, exact mod `2^K` on every backend):
  - `cuda_int8`: K/8 `torch._int_mm` GEMMs on balanced base-256 digits `d ∈ [−128,127]`. Rows are
    padded to at least 32 and to a multiple of 8; `n` and `m` are padded to multiples of 8. Accumulation
    is int32, and the inner dimension is chunked at ≤131040 (a multiple of 32: CUDA operands are padded to multiples of 32).
  - `cpu_f64` (CPU default): wide balanced digits with `2^(b−1)·128·n ≤ 2^52`, giving 2 float64 GEMMs
    for K≤48 when n≤4096. Every partial sum is an exact integer.
  - `cpu_f32`: base-256 digits with float32 GEMMs over inner chunks of 1024 (partial sums ≤ 2^24).
  - Planned: fbgemm/oneDNN int8 path for CPU (0.3 TOPS measured), and a fused Triton kernel for GPU.
- **Integrity:** `check_output_range` (|yq| ≤ qmax·127·n) plus Freivalds over `Z_{2^K}` (`pgw.core.freivalds`),
  or, for segments in the opt-in prime-field format, Freivalds over `F_p` (5.1).

### 5.1 Prime-field Freivalds check (segment format `check_field = "p31"`; normative)
Factories write it with `PGW_FACTORY_CHECK_FIELD=p31`, and by default (`check_field = "auto"`, since the pks-v3
adversarial review, finding F4) whenever the masks come from an encrypted factory (`he_service_url`, standard
schedule, K32 rings): the ring check verifies only the masked product `y_hat`, so a wrong mask is visible online
only to the range check, whose reaction depends on the data (one bit of a private activation); the p31 check
verifies the unmasked output and catches it with the same reaction for every input (below). Masks the customer
computes itself (plain CPU / GPU factory, mask service) keep the ring format under `auto`. Gateways accept p31
with `prime_check = true` (`PGW_GATEWAY_PRIME_CHECK`), and by default (unset = auto) wherever the gateway already runs the TripEngine (trip lane or `PGW_TRIP_ENGINE`; auto never changes its code path) with the native prime
kernels, the ring is at most 32 bits and the model makes no padded speculation calls (`spec_rows`,
`spec_mask_rows`), which refuse prime extents; otherwise such segments are refused before any mask row is used
(deployments with padded speculation set the factory's `check_field = "ring"`; the setup wizard and the demo
launcher do). Old segments (no `check_field` in the header) keep the ring check; both formats can be served side
by side. Research note: `research/notes/prime-field-freivalds.md`.

- **Field.** `p = 2^31 − 1`. Only K32 rings (the `uW` words are stored like ring elements, 4 bytes each,
  every word `< p`; a reader refuses words `≥ p`).
- **Vectors.** `c ≥ 1` per linear (factory default 1). `u_i ∈ F_p^m` uniform and secret (derived from the
  segment seed, 7.3); the segment stores `uWp_i = u_i^T W8 mod p` (an exact integer product; the factory
  splits `u` into 16-bit limbs so float64 GEMMs are exact).
- **Check (every row `t`, every `i`).** With `xq` the gateway's quantized input and `yq =
  centered(y_hat − W r)` its decoded output: accept iff `|yq| ≤ B` (the range check, `B =
  output_bound(n)`: the cap or `qmax·127·n`) **and** `u_i · yq_t ≡ uWp_i · xq_t (mod p)`. The input half is
  computed at prepare (`trip_prepare_into(..., field=p)`), the output half after the reply and before the
  output is used (`trip_prime_output`, synchronous: never deferred).
- **Completeness.** The genuine `yq = W8 xq` exactly over `Z` (decoding is unambiguous: `|W8 xq| ≤ B <
  2^(K−1)`), so `u · W8 xq = Σ_l (u W8)_l xq_l ≡ uWp · xq (mod p)`: honest results always pass.
- **Soundness.** Suppose an accepted row has `yq ≠ W8 xq`. Let `e = yq − W8 xq ∈ Z^m \ {0}`. Both terms are
  bounded by `B` (range check; genuine bound), so `|e_j| ≤ 2B`, and the format requires `2B < p` per linear
  (else 0 bits: refused), so `e ≢ 0 (mod p)`. Acceptance needs `u_i · e ≡ 0 (mod p)` for every `i`. The
  provider's view (`x_hat`, uniform and independent of `u`) and the data (`xq`, `W8`) are independent of `u`,
  so `e` is independent of `u`; for a coordinate `j` with `e_j ≢ 0` and any fixed other coordinates exactly
  one value of `u_ij` satisfies the equation. Each `u_ij` is `u64 mod p` of a ChaCha20 word, whose point
  probability is at most `⌈2^64/p⌉/2^64 ≤ (1 + 2^−33)/p`. Hence per row and per call (the call is accepted
  only if every wrong row is):

  `Pr[accept a wrong result] ≤ ((1 + 2^−33)/p)^c`, i.e. at least `c·(log2 p − log2(1 + 2^−33)) ≈ 30.99999999·c` bits
  (`pgw.core.freivalds.prime_soundness_bits`).

  Today's ring check gives `c·h` bits with `h = K − ⌈log2(4B)⌉`: at K32A12C27 `h = 3`, so 7 vectors give 21
  bits. One prime vector gives 30.99 bits, more than seven ring vectors, at 1/7 of the check-vector storage
  and reads (7B: 66.6 → 9.5 MB per token, 23.4 → 3.3 MB of `uW` per segment). An adaptive provider that
  probes is caught with probability `≥ 1 − 1/p` per wrong call and then cut off (any failure aborts the
  request and trips the breaker), as with the ring check. `min_soundness_bits` applies unchanged.
- **Also covers `W r`.** The check runs on the unmasked `yq`, so a wrong `W r` row from the factory that
  moves `yq` is caught too (the ring check covers the service product only). For a mask wrong by `delta`
  (in any entry): either `|yq| > B` (range check) or `e = -delta` as an integer with `|e| <= 2B < p`, which the
  prime check rejects except with probability `<= (1 + 2^-33)/p` per vector; both trip the breaker, so the
  reaction does not depend on the data (tested: `tests/engine/test_prime_check.py::
  test_wrong_mask_caught_online_only_by_p31`, where the ring format lets the same wrong mask through silently).
  This backs up, and does not replace, the factory's 40-bit self-check of provider products (7.9).
- **Privacy.** Unchanged: the provider sees the same `x_hat` bytes; `u`, `uWp` stay in the encrypted
  segment / gateway memory and are wiped like the ring vectors; the kernels are constant time (loops over
  public sizes, every vector compared, masked final reduction).
- **Scope (v1).** The TripEngine paths (`trip_prepare_into` / `trip_finish_into`, one-call trips). Padded or
  fixed-structure calls (speculation), the non-trip fallbacks, the MoE oblivious path and the shared-memory
  mask ring (`ringshm`) do not run it and refuse prime extents (fail closed). The disk store and the
  in-process RAM ring carry the format.

## 6. Wire protocol (normative)

### 6.1 Transport: HTTP/2 + msgpack (chosen over gRPC)
- Payloads are a few large opaque byte blobs, up to hundreds of MB during prefill. msgpack `bin`
  decodes without per-element parsing and has no protobuf 2 GB / gRPC 4 MB default message ceilings.
- The gateway and OpenAI API already use FastAPI/hypercorn/httpx, so one stack covers TLS, mTLS,
  auth, metrics, load balancing and debugging (`curl`). gRPC would add a second stack and codegen.
- Plain HTTPS passes through corporate proxies, API gateways, PrivateLink/PSC and L7 load balancers
  that often mishandle gRPC trailers.
- HTTP/2 multiplexing gives the per-connection concurrency gRPC would. HTTP/1.1 keep-alive is
  supported as a fallback (uvicorn). Clients in Rust or Go need only an HTTP client and msgpack.
- Cost: there is no IDL. This spec plus strict codec validation and conformance tests
  (`tests/wire/`) serve as the schema.
- Server: uvicorn by default (HTTP/1.1 via httptools, and the `websockets` framing for the
  `/pgw/v1/stream` channel that clients use for compute calls: about half the per-frame CPU of
  hypercorn's pure-Python framing), or hypercorn (h2 and h2c) with `PGW_SERVICE_SERVER=hypercorn`
  for HTTP-only clients that want HTTP/2 multiplexing. Both publish the verified client-certificate
  subject to the app. Client: `httpx` with `http2=True` (ALPN falls back to HTTP/1.1) and a
  connection pool, plus the stream channel.

### 6.2 Endpoints (compute service)
| method | path | body | response |
|---|---|---|---|
| POST | `/pgw/v1/compute` | `ComputeRequest` | `ComputeResponse` or `ErrorResponse` |
| GET | `/pgw/v1/models` | – | `ModelsResponse` |
| GET (WebSocket) | `/pgw/v1/stream` | one `ComputeRequest` per binary frame | one `ComputeResponse` or `ErrorResponse` frame per request |
| GET | `/healthz` | – | `200 ok` (process alive) |
| GET | `/readyz` | – | `200` when packs are loaded and the device is OK, else `503` |
| GET | `/metrics` | – | Prometheus text (separate port or IP allowlist recommended) |

Headers: `Content-Type: application/vnd.pgw+msgpack`, `PGW-Protocol: 1`,
`Authorization: Bearer <tenant token>` (alongside or instead of mTLS), and optionally
`PGW-Request-Id`. Compression: none, because uniform data does not compress.

`/pgw/v1/stream` (v1.2) carries the same messages over one persistent WebSocket, removing the
per-call HTTP cost (about 1-3 ms per call; a 7B token makes 112 sequential calls). The handshake
carries the same `PGW-Protocol` and `Authorization` headers and the same mTLS identity, and is
refused (close 1008) when authentication or admission fails. Requests are multiplexed and replies
come in completion order, matched by the request `id`. Every frame passes the same limits, byte
budget, admission check, deadline (`deadline_ms`), response self-check and metrics hook as
`POST /pgw/v1/compute`. A frame whose `id` cannot be read closes the channel. Clients fall back
to `POST /pgw/v1/compute` when the channel cannot be opened, open a new channel after an
`unavailable` reply (e.g. draining), and retry requests that were in flight on a broken channel.
Over TLS the stream's ALPN offers only `http/1.1`. Services can turn the channel off
(`PGW_SERVICE_STREAM_CHANNEL=false`); clients with `stream=false`.

### 6.3 Messages (msgpack maps, string keys)
Ring tensors are `bin` in `pack_ring` format: K/8 little-endian bytes per element, row-major.

```
ComputeRequest  {"v":1,"type":"compute","id":str,"fp":hex64,"ring":"K40A12",
                 "items":[{"linear":"3.qkv","rows":int,"x_hat":bin(rows*n*K/8)}...],
                 "deadline_ms":int?}
ComputeResponse {"v":1,"type":"compute_result","id":str,
                 "items":[{"linear":"3.qkv","rows":int,"y_hat":bin(rows*m*K/8)}...],   # same order
                 "timing":{"queue_ms":f,"compute_ms":f,"batch_rows":int}}
ErrorResponse   {"v":1,"type":"error","id":str?,"code":str,"message":str,"retryable":bool,"details":map}
ModelsResponse  {"v":1,"type":"models","versions":[1],"server":str,
                 "models":[{"name":str,"fp":hex64,"rings":[str],"linears":[{"id","m","n"}],
                            "max_rows_per_item":int,"max_request_bytes":int}]}
```
The dataclasses are in `pgw.wire.messages`. The server validates `len(x_hat) == rows·n·K/8`.
Items in one request are independent and may target different linears. Requests are pure functions,
so retries are safe, and a retry resends the identical `x_hat` without consuming a new mask.

### 6.4 Versioning
- Major version `1` appears in the path (`/pgw/v1`), the `PGW-Protocol` header and the `"v"` key.
  A server rejects unknown majors with `426 version_mismatch` and lists `versions`.
- Within a major version, new optional keys may be added, and receivers ignore unknown keys.
  Removing or retyping a key requires a new major version.
- The model fingerprint binds weights. The gateway calls `/pgw/v1/models` at startup and refuses to
  run if the fingerprint or ring is not served.

### 6.5 Batching and limits
- Client side: the engine batches all prompt tokens per group (prefill) and concurrent sessions at
  the same group (`forward_many`) into one request.
- Server side: `BatchScheduler` coalesces rows across requests and tenants for the same
  `(fp, ring, linear)` while the batch waits for a device worker (plus an optional `batch_window_ms`, default 0: no idle wait), up to `max_batch_rows`. Mixing
  tenants is safe because every row is uniform noise.
- Defaults: `max_request_bytes` 256 MiB, `max_items` 256, `max_rows_per_item` 8192. The client
  splits larger requests by rows.

### 6.6 Error codes (`pgw.core.ErrorCode`; stable, never reused)
| code | HTTP | retry | meaning |
|---|---|---|---|
| `internal` | 500 | no | bug; details not leaked |
| `config` | 500 | no | invalid configuration |
| `bad_shape` | 400 | no | tensor shape/dtype/length mismatch |
| `ring_overflow` | 400 | no | value not representable in ring |
| `integrity_check_failed` | 502 | no | Freivalds/range check failed (gateway side) |
| `fingerprint_mismatch` | 409 | no | unknown/mismatched model fingerprint |
| `mask_exhausted` | 503 | no* | mask store empty (*retry after refill) |
| `mask_reuse` | 500 | never | attempted reuse; store must be investigated |
| `mask_store` | 500 | no | store I/O, decryption or format failure |
| `protocol` | 400 | no | malformed message |
| `version_mismatch` | 426 | no | unsupported protocol version |
| `backend_unavailable` | 503 | yes | compute backend not available |
| `unauthenticated` / `permission_denied` | 401/403 | no | auth |
| `rate_limited` | 429 | yes | honor `Retry-After` |
| `unavailable` | 503 | yes | overload/draining |
| `model_not_found` | 404 | no | unknown model |
| `payload_too_large` | 413 | no | exceeds limits |
| `deadline_exceeded` | 504 | yes | deadline passed |

### 6.7 Authentication
- Service: mTLS (customer client certificates issued by our CA, one per gateway) and/or bearer
  tenant tokens, stored server-side as SHA-256 hashes. The tenant id drives quotas and billing counters.
- Gateway: API keys `pgw-<key_id>-<secret>` (stored hashed) for apps, and a separate admin token
  for `/admin/*`.

## 7. Masks

### 7.1 Lifecycle
factory generates segment → store imports or writes it (encrypted) → gateway reserves slots
(durably consumed) → engine takes rows per linear → unused rows are burned at session end → fully
consumed segments are shredded (file deleted and wrapped DEK destroyed).
**Slot** = one token position. It contains one mask row for each of the `4·L` linears.

### 7.2 Segment file (`*.pgwm`)
```
magic "PGWMASK1" | u32le hlen | header JSON (SegmentHeader, canonical) | chunks...
chunk = AES-256-GCM(DEK, nonce = nonce_prefix(4) || u64be(chunk_index),
                    aad = SHA-256(header JSON) || u32be(chunk_index)) -> ciphertext || tag(16)
chunk 0          : seed(32) || for each linear in header order: uW packed (checks × n)
                   (check_field "p31": u W8 mod (2^31 - 1), same packing, K32 only)
chunks 1..       : for each linear (header order), for each run of chunk_slots slots:
                   W8·r rows packed (rows × m)
```
The header (`pgw.maskstore.format.SegmentHeader`) holds segment_id, fingerprint, ring, slots,
chunk_slots, checks, linears [{id, m, n}], kek_id, wrapped_dek, nonce_prefix, factory_id and
created_at, plus the optional `destination` (7.7) and `check_field` (5.1; omitted when unset, so older
headers keep their exact bytes; readers that do not know the field refuse the header). All chunk offsets are computable from the header, so a reader decrypts only the
chunks it needs. Size per slot is `Σ m · K/8` bytes, for example 1.5 MB for Qwen2.5-0.5B at K40 and
6.9 MB for Llama-3-8B at K40 (8.3 MB at K48). `r` is **not stored**; it is regenerated from the seed.

fused2 pair-mask segments (opt-in; `schedule = "fused2"`, omitted when unset; readers without the field refuse
the header): the same layout over the fused2 linears of a lane weight set in pass order (`0.qkv/f2, 0.o,
0.gate_up/f2, 0.down, 1.qkv/f2, ...`; `fingerprint` = the fused2 lane fingerprint; ring e.g. K56A12C53). Each
entry is one single-stage product: `r_x`, `W1·r_x` for a trip's first linear, `v`, `W2'·v` for a pair's second
(the gateway masks the residual with `r_R = v - hmul·W1·r_x`). `check_field = "p61"` is mandatory: chunk 0 holds
`(u·hmul)·W mod (2^61 - 1)` as 8-byte little-endian words, `u (p61) = ring_uniform((checks, m), 64, "u-p61",
linear_id) mod (2^61 - 1)`. One slot = one row of every entry. `reserve(..., schedule="fused2")` serves them;
a reservation of another schedule refuses them (`pgw.maskstore.fused2`, `pgw.factory.fused2_gen`).

### 7.3 Mask derivation (normative; `pgw.core.prng`)
```
key(labels) = HKDF-Expand(SHA-256, prk=seed, info="pgw/v1/prng" || Σ u32be(len)||typed(label), 32)
stream      = ChaCha20(key, counter=0, nonce=0)   ; ring elem = u64le(8 bytes) mod 2^K
r[slot, :]  = SeedExpander(seed).ring_uniform_rows(n, K, slot, 1, "r", linear_id)
u           = SeedExpander(seed).ring_uniform((checks, m), K, "u", linear_id)
u (p31)     = SeedExpander(seed).ring_uniform((checks, m), 64, "u-p31", linear_id) mod (2^31 - 1)
```
Known-answer vectors are in `tests/core/test_prng.py`. Every implementation (for example a Rust or
CUDA factory) must reproduce them. The segment seed comes from `os.urandom(32)` and is unique per segment.

### 7.4 Factory
`MaskGenerator` computes `W8·r` with `PreparedWeight` (GPU `cuda_int8`; measured T4 8B K48 0.0066 s
per slot, about 550k slots/h). Weight streaming covers models larger than device memory (70B on T4:
0.047 s per slot at batch ≥1024). `FactoryScheduler` keeps every `(fingerprint, ring)` between
`low_water_slots` and `target_slots`. Output goes to a local store or to exported files (partner).
On CUDA the Freivalds precomputation `u·W8 mod 2^K` uses the same exact int8 digit-plane kernel as `W8·r`
(on `W8^T`), not float64 GEMMs.

### 7.5 Single use (normative)
- The store keeps `state.sqlite` (WAL) with, per segment, `next_slot` and `status`, plus a global
  `generation` counter.
- `reserve(n)` runs `BEGIN IMMEDIATE` → advance cursors → bump generation → `COMMIT` + fsync,
  **before** any mask bytes are decrypted for the caller. A crash loses masks but never reuses them.
- A reservation hands out rows strictly in order, per linear. Rows are never returned. `close()` zeroizes buffers.
- A reservation that spans segments is split at extent boundaries, because `u` differs per segment.
- The gateway reserves `len(prompt) + max_tokens` slots per request. Unused slots are burned and counted in `pgw_masks_burned_slots_total`.
  By default it reserves them in windows (`mask_window_tokens`, 9.4); with `mask_reservation = "incremental"`
  (opt-in, 9.4c) in small public chunks as decoding proceeds, so unused `max_tokens` capacity is never consumed.

### 7.6 Keys and rollback
- Envelope encryption: a random 32-byte DEK per segment, wrapped by a KEK from a `KeyProvider`:
  `file` (0600 key file), `env` (base64), `pkcs11` (HSM, AES-KWP) or `kms` (AWS, GCP or Azure; stub in v1).
- Rollback protection: restoring an old `state.sqlite` would allow reuse. The generation counter is
  mirrored to a monotonic counter when `PGW_MASKSTORE_COUNTER` is set (`provider`, `file` on separate
  storage, `tpm` preliminary). MAC-capable providers also keep an HMAC-chained generation journal
  (default `<root>/generation.journal`). The journal detects a restore of the database alone, but
  not a restore of a snapshot of the whole volume (database and journal together): only a counter off
  the mask volume detects that. With `counter = none` the store refuses to hand out masks
  (`reserve()` raises `config`) unless `PGW_MASKSTORE_ALLOW_NO_EXTERNAL_COUNTER` is set (dev/staging
  only), and `pgw doctor` reports `fail`. Every shipped deployment configures a counter (Helm: a
  separate `<release>-counter` PVC excluded from backups; systemd/compose: a counter file on its own
  volume; VMware: an independent-persistent disk or the vTPM). If the mask volume is ever restored,
  burn every ACTIVE segment and rebind witnesses before serving.
- The store refuses to open on a network filesystem (NFS, CIFS, CephFS, GlusterFS, FUSE, ...):
  SQLite WAL and `flock` are unreliable there (`allow_network_filesystem` overrides). A store is
  never shared between hosts; factories on other hosts deliver segments for `import_segment`. A store with neither a MAC journal nor a counter refuses to open unless
  `allow_no_rollback_witness` is set (development, and the partner's write-only staging store).
  `verify_integrity()` runs at startup and refuses to serve on mismatch.

### 7.7 Partner delivery
The customer generates an X25519 `RecipientKeyPair` and gives the partner the public key. The
partner writes segments whose DEK is HPKE-sealed (RFC 9180, X25519/HKDF-SHA256/AES-256-GCM) with
`kek_id = "hpke:<key id>"`, and delivers them by any channel. `import_segment` verifies the header and
every chunk's AEAD, then re-wraps the DEK under the local KEK. The partner must be independent of the
service operator (3.1).
HPKE base mode does not authenticate the sender, so the partner also signs each segment with an
Ed25519 key (`pgw maskstore partner-key create`; factory `--partner-key` /
`PGW_FACTORY_PARTNER_SIGNING_KEY_FILE`). The signature sidecar `<file>.pgwm.sig` covers SHA-256 of the
header (which carries the sealed DEK and is the AAD of every chunk); the factory places it in the
outbox before the segment. Customers set `PGW_MASKSTORE_TRUSTED_PARTNER_KEYS`; unsigned, untrusted,
copied or invalid signatures are refused, and without trusted keys every HPKE segment is refused (fail
closed; `PGW_MASKSTORE_ALLOW_UNSIGNED_PARTNER_SEGMENTS` is a development-only escape hatch).
Each partner segment is also bound to exactly one store: the signed header carries
`destination = <store_id>` (factory `--destination-store` / `PGW_FACTORY_DESTINATION_STORE_ID`, taken
from `pgw maskstore status`), and `import_segment` refuses a missing or different destination
(`PGW_MASKSTORE_ALLOW_UNBOUND_PARTNER_SEGMENTS` for development). A recipient key pair must never be
shared by two stores. `pgw maskstore import` removes each imported file and its `.sig` by default
(`--keep-source` opts out). Segments whose Freivalds checks give fewer than `min_soundness_bits`
(default 20) for any linear are refused on import and by the gateway.

### 7.8 In-memory mask ring (optional; off by default)
`PGW_GATEWAY_MASK_RING__ENABLED=true` hands masks from a co-located factory to the gateway through
locked RAM (`pgw.maskstore.ringbuf`, design `research/plans/mask-ringbuffer-design.md`). Normative:
- **Never persisted, never exported, never demoted.** Ring bytes live only in `mlock`-ed,
  `MADV_DONTDUMP`, `MADV_DONTFORK` memory (each fails closed). No path leads from a ring slab to a
  file, the store, an export or a socket payload. A crash loses ring masks; nothing can be restored, so
  the external counter (7.6) applies only to persisted segments.
- **Slab rules.** R1: only FREE slabs are granted; only WIPING becomes FREE, after the wipe (v1:
  the arena slice is zeroed; v2: see below). R2:
  `reserve()` advances a slab's in-memory cursor under the ring lock **before** any byte is copied out
  (7.5); a fully reserved slab never becomes READY again. R3: a slab with open handles is never
  recycled. R4: every read checks, under the slab's own lock, that the ring is open, the slab
  generation matches and the slab is READY/DRAINING, and copies while holding that lock; closing the
  ring marks every slab WIPING first, so a late reader raises instead of reading zeros.
- **Seeds.** A fresh `os.urandom` seed per segment, unique across the ring and the store tier
  (shared registry plus the store's seed table). The registry pins the hashes of live ring slabs and
  keeps a bounded window of recent ones (memory does not grow with uptime). Every secrets read checks
  the seed against its hash recorded at publish and refuses an all-zero seed.
- **Process.** The gateway is non-dumpable (`PR_SET_DUMPABLE=0`) and refuses unencrypted disk swap
  (`swap_policy=warn` to override) whenever the ring is enabled. v2 (`factory_process`): the factory
  child gets one sealed-size memfd per granted slab over a private socketpair (no listening socket);
  publishing adds `F_SEAL_WRITE`, which fails while the child still maps the slab writable; the child
  is non-dumpable too, and on EOF the gateway kills and reaps it before dropping its slabs.
  **v2 freed slabs are not zeroed by the gateway**: a sealed slab cannot be written, so a consumed
  slab is only unmapped and closed, and its seed, `uW` and `W r` stay in the freed physical pages
  until the kernel reuses them (the kernel always zeroes a page before giving it to a process, but
  kernel-level readers can see it until then). Only a kernel booted with `init_on_free=1` clears
  them at free time; with v2 enabled the gateway warns at start-up when it cannot detect it
  (`init_on_free_policy=refuse` to refuse instead). Unsealed v2 slabs (aborted fills) are zeroed
  through the memfd before they are dropped. The supervisor takes the same host-wide per-device
  factory lock as the embedded factory, and the child inherits only `PGW_FACTORY_*` and runtime
  variables (no gateway secrets).
- **Persistence of ids.** Ring segment ids never reach a file: the factory's `factory-state.json`
  records ring segments as counts only.
- Freivalds vectors that are all zero (a reservation closed during a step) verify nothing: the
  engine treats them as `MaskReuseError`, never as a pass.

### 7.9 Encrypted mask generation (`pgw.hemask`; wire normative)
The factory can obtain `W8·r` from the compute service on module-LWE ciphertexts instead of
computing it itself (docs/operations/encrypted-masks.md). For each group of 256 slots of one
linear, the factory encrypts `b = A·s + e + 2^(q−K)·r mod 2^q`. A is public and expanded from a
seed the customer chooses. `s` is a fresh ternary secret, and `e` is fresh CBD(21) noise. The
modulus is q = 2^56 for K ≤ 32 and 2^64 for K = 40. The service returns `y = W8·b mod 2^q`. The
factory subtracts `H·s`, using the hint H = W8·A, which it builds locally. It then rounds away the
noise at the scaling factor Δ = 2^(q−K). Every decrypted row is verified with private check
vectors before it is stored. The online Freivalds and range checks do not change.

**Factory self-check of provider products (normative; pks-v3 adversarial review F1/F3).** The reply is
additively malleable: adding `Δ·δ` to one `y` entry moves one decrypted mask entry by exactly `δ`, with no noise
growth (every scheme here: v1, v2, v3). A uniform vector over `Z_{2^K}` misses an error of 2-adic valuation `v`
with probability `2^-(K-v)`, so two vectors let `δ = 2^31` through with probability 1/4. Therefore, for every
product that comes from a provider (any `remote`: mlwe v1/v2 over HTTP or the bulk channel, a fleet's sharded
remote, pks-v3, the encrypted fused2 digit split), the factory checks **every row** with
`ceil(40 / h)` private uniform vectors (`h = K − ⌈log2(4B)⌉`; 14 at capped K32 widths, never fewer than 2):
errors whose entries all exceed `2B` fail the gateway range check for every input, and every other error is
missed with probability at most `2^-40` (`pgw.core.freivalds.private_check_vectors_for`, `HE_SELF_CHECK_BITS`).
The vectors and `v W8` are kept across accepted segments and wiped and redrawn after any failed or aborted segment
(a provider never learns anything about the vectors in use). The check runs on 32-bit SIMD lanes for `K <= 32`
(`pgw_fast.he_check_rows`): 14 vectors cost less than the former 2 on the 64-bit path. Masks computed by the
customer itself (plain CPU / GPU factory, mask service) keep 2 vectors: their errors are faults, not choices.
A segment whose provider products fail the check (or whose reply is malformed) is aborted and counted as a
provider integrity failure: a CRITICAL alert, `pgw_factory_provider_integrity_failures_total`, a count in
`factory-state.json` that no success or restart resets, and after `max_provider_integrity_failures` (default 3)
the factory halts (fail closed, every fleet worker) until an operator runs `pgw factory clear-halt`. Transport
errors keep the exponential back-off.

`POST /pgw/v1/maskgen` (msgpack, same headers, auth, limits and error bodies as compute):

```
v1 request  {"v":1,"type":"maskgen","id":str,"fp":hex64,"vs":[int]?,
             "items":[{"linear":str,"cols":int,"b":bin(n·cols·q/8),"q":56|64?,"drop":0|16?}]}
v1 reply    {"v":1,"type":"maskgen_result","id":str,"vs":[int]?,
             "items":[{"linear":str,"cols":int,"y":bin(m·cols·(q−drop)/8)}]}       # bytes drop/8..q/8−1 of y + 2^(drop−1)
v2 request  {"v":2,"type":"maskgen","id":str,"fp":hex64,"vs":[int]?,
             "items":[{"linear":str,"cols":int,"bb":int,"yb":int,"b":bin(n·cols·bb/8)}]}
v2 reply    {"v":2,"type":"maskgen_result","id":str,"vs":[int]?,
             "items":[{"linear":str,"cols":int,"y":bin(m·cols·yb/8)}]}
```

- `cols` is a multiple of 256, at most 4096. Matrices are row-major `(n, cols)` and `(m, cols)`.
- **v2 semantics.** The provider computes `Y = W8·b mod 2^bb` and returns
  `floor((Y + 2^(d−1)) / 2^d) mod 2^yb` with `d = bb − yb` (no offset when `d = 0`), with
  `8 ≤ yb ≤ bb ≤ 64` and `bb ≥ 32` (the provider unpacks `b` to 64-bit words; the lower bound
  caps that expansion at 2x; a v2 item still needs about 2-3x a v1 item's provider host memory).
- **v2 bit packing.** Both operands use the same packing. The `w`-bit values are split into fields
  of 64, 32, 16 and 8 bits, from bit 0, taking the widest that fits each time. Each field is one
  contiguous little-endian `uint{width}` array over all values. The last `t = w mod 8` bits of each
  value follow as an LSB-first bit stream: eight values per `t` bytes. Examples: 35 bits = u32 +
  3-bit tail, 53 bits = u32 + u16 + 5-bit tail.
- **Negotiation.** `vs` lists the versions the sender speaks. The client sends it on requests, and
  the service on every reply. A client sends v2 only after a reply has advertised 2. It falls back
  to v1 when a v2 request fails with `protocol` or `version_mismatch` (for example after a rolling
  downgrade), and then ignores advertisements for 300 s. A service rejects a version it does not
  serve with `426 version_mismatch`, `details.versions`. `PGW_SERVICE_MASKGEN_V2=false` turns v2 off.
  v1 is always served.
- **Customer choice of `(bb, yb)`, per linear.** The reply carries `yb = K + 3` bits (35 for K32,
  43 for K40). The upload is either `bb = q` or `bb = q − 3` (53 at q = 2^56). For `bb = q − 3`,
  the customer switches its own ciphertext down with randomised rounding: `b' = floor((b + d) / 8)`,
  where `d` is uniform in [0, 8), fresh from a CSPRNG-seeded generator for each coefficient, and
  never stored. It decrypts `2^(q−yb)·reply mod 2^q` with the unchanged hint. Of the formats that
  pass the noise budget, it picks the one with the fewest bytes.
- **Noise budget (normative).** v2 is used for a linear only if
  `tail·σ·‖w‖ + [bb<q]·tail·2^(q−bb−1)·‖w‖ + [yb<bb]·2^(q−yb−1) + 255·dim < 2^(q−K−1−margin)`,
  with `tail = 24`, `margin = 1` bit, and `‖w‖` the largest int8 row norm of the linear (from the
  hint store). The terms are, in order, `W8·e`, the upload switch, the reply rounding, and the
  hint's dropped low byte. The client checks this for every linear at startup and otherwise uses
  v1 for that linear. `‖w‖` comes from the customer's own hint store, not from the provider. The
  re-check before each v2 request only asserts that the stored plan is consistent; it is not an
  independent guard. For Qwen2.5-7B at K32 (rank 16), the
  bound is about 2^21.3 for linears with hidden-size inputs and 2^21.6 for the down projection,
  against a budget of 2^22. These figures are estimates from Qwen2.5-1.5B int8 row norms
  (‖w‖ / (127·√n) ≤ 0.37). Every linear then uses `(53, 35)`. Even all-±127 rows pass, with
  `(56, 35)` or `(53, 39)` on the down projection.
- **Why the rounding leaks nothing.**
  - The reply rounding is a deterministic function of `y`, which the provider computes anyway. It
    reduces only what the customer receives.
  - The upload switch is a randomised function of `b` alone. Its randomness `d` is independent of
    `s`, `e`, `r` and the weights. A provider holding `b'` therefore learns nothing it could not
    simulate from `b`, and `b` is an MLWE sample. Lattice security is that of the 2^q ciphertext.
  - Correctness: `8·b' = b − ε`, where `ε ∈ {c−8, c}` for `c = b mod 8`, with `E[ε | b] = 0`. The
    `ε` are independent across coefficients, so by Hoeffding `|W8·ε| < 24·4·‖w‖` except with
    probability `2·e^(−288)`.
  - The scaling factor is unchanged. Decrypted masks are exact and bit-identical to v1. The
    every-row check and the Freivalds soundness argument do not change.
  - Status: the `bb = q − 3` upload replaces the plan's q = 2^53 (E5, after WP7) with a
    customer-side randomised switch. It needs explicit research-owner sign-off; until then
    `upload_switch=False` keeps `bb = q`. The factory runtime does not yet pass `params` and
    `row_norms` to `RemoteMulmod64`, so production factories still send v1.
  - Not used: an upload that redefines the mask from a public value (the rejected 25-bit variant,
    which leaks noise), and low-bit `W·r` downloads (these need a new Freivalds soundness argument).
- **Bytes per Qwen2.5-7B slot (K32).** Σn = 831,488 and Σm = 1,390,592.
  - v1: 7 B up and 5 B down, 12.77 MB in total.
  - v2 (53/35): 6.625 B up and 4.375 B down, 11.59 MB in total (−9.2%).

### 7.10 GPU mask service (customer-cloud standard deployment for 32B+; opt-in `mask_service`)
`pgw factory mask-service` (`PGW_FACTORY_MASK_SERVICE=true`; module `pgw.factory.mask_service`) is the plain
factory of 7.4 run on a GPU **in the customer's own cloud account**, from the customer's own copy of the public
pack: it computes `W8·r mod 2^K` and the check vectors itself (ring or `p31`, 5.1), with no hint, no ciphertexts and
no provider involvement. Derivation (7.3), segment format (7.2) and delivery are unchanged. In addition:
- **Start-up check (refuses to start).** Before the first segment, a throw-away segment with a fresh random seed and
  `chunk_slots + 3` slots (a full production chunk and a partial one) is generated on the production device and
  backend. For sampled linears (first and last layer plus evenly spaced ones; `mask_service_check_linears`, 0 = all)
  the sampled rows of `W8·r` (first, last, both sides of the chunk boundary, random) and the full `u·W8` are compared
  **bit for bit** with an independent CPU reference: `r` and `u` from the Python/OpenSSL expander, products with
  exact numpy integer arithmetic (mod 2^64, or exact int64 then mod p for `p31`). Any difference raises
  `IntegrityError` and no segment is produced. Every production chunk then passes the per-chunk output self-check
  (7.4; required, `self_check_rows != 0`).
- **Secrets stay in the process and device.** Seeds come from `os.urandom` per segment; `r`, digit planes, int32
  products and the device copy of `W8·r` are zeroed after use (existing generator behaviour), and after every
  segment and after the start-up check the GPU memory the caching allocator holds but no tensor uses is overwritten
  with zeros and released (`scrub_device_memory`; best effort for fragmented caches).
- **Refused configurations:** encrypted generation (`he_service_url`), `self_check_rows = 0`, a CPU device unless
  `mask_service_allow_cpu`, and export without `partner_signing_key_file`, `destination_store_id` or the recipient key.
- **Delivery.** Same host: `output = store` into the gateway's store. Another VM: `output = export` (7.7: HPKE-sealed
  to the gateway store's recipient key, Ed25519-signed, bound to the destination store id) and a courier
  (`pgw.factory.courier`): `pgw factory outbox-serve` lists, serves and (after import) deletes signed outbox files
  over HTTPS with a bearer token; `pgw maskstore pull --from URL` downloads segment + signature, imports them with
  the unchanged `import_segment` checks, deletes the local copy and then the remote one (a `mask_reuse` refusal is
  retired too), and stops pulling while the store holds `--max-available-slots`. Confidentiality and integrity do not
  depend on the channel; the token only stops other hosts from listing or deleting files.
- **Why privacy holds.** The provider never receives `r`, seeds or `u`; `W8` is the provider's public model already
  (pinned by the enrolled fingerprint). The mask service VM has no route to the provider. Deployment:
  `deploy/customer-cloud` (13).

## 8. Model pack

### 8.1 Layout
```
<pack>/manifest.json                     pgw.modelpack.Manifest
<pack>/linears-00000-of-0000N.safetensors   linears.<id>.weight int8 (m,n) | .scale f32 (m) | .bias f32 (m)
<pack>/plain.safetensors                 embed_tokens, final_norm, lm_head (absent if tied),
                                         layers.<i>.input_norm, layers.<i>.post_attn_norm
<pack>/tokenizer/                        tokenizer.json, tokenizer_config.json, ... (chat template)
```
The service and factory need only the `linears` shards. The gateway needs only `plain` and
`tokenizer`, plus `linears` for the `plain` and `float` dev modes.

Pack format (`manifest.version`, covered by the fingerprint): **2** (default, `quant.plain_dtype = "source"`)
stores `embed_tokens` / `lm_head` per tensor in the checkpoint's dtype when it is bfloat16 (its bytes, unconverted),
else float32; each tensor's `dtype` entry records the choice. Norms are float32. Loaders widen to float32, which is
exact, so all computation is bit-identical to format **1** (`plain_dtype` one of float32 / float16 / bfloat16 for
both), which is still written on request (`plain_dtype="float32"` reproduces the earlier fingerprints) and loaded.
An unknown version is refused with a "re-provision" message.

### 8.2 Architecture mapping
`pgw.modelpack.arch.HF_LINEAR_PARTS` is normative: `qkv` rows = [q_proj; k_proj; v_proj], `gate_up` rows =
[gate_proj; up_proj]. Each `LinearEntry.parts` records `row_start` and `rows` so the engine can split
outputs. Qwen2 has q/k/v biases, and Llama has none. Supported architectures are `qwen2` and `llama`
(including Llama-3 `rope_scaling`).

### 8.3 Fingerprint (normative; `pgw.core.fingerprint`)
`fingerprint = hex(SHA-256("pgw-modelpack-v1\0" || canonical_json(manifest − {fingerprint, created_at, tool, notes})))`.
The manifest includes the SHA-256 of every tensor and tokenizer file, so the fingerprint covers all
bytes. Canonical JSON uses sorted keys, `(",", ":")` separators, UTF-8 and no NaN. Display form is the first 12 hex characters.

### 8.4 Verification
`ModelPack.open(verify="fingerprint")` (default) checks manifest self-consistency. `verify="full"`
also hashes every file; it is used at install time, by the service at startup and by `pgw doctor`.
Every party compares fingerprints: gateway against service (`/pgw/v1/models`), and gateway against
each mask segment header.

## 9. Gateway and engine

### 9.1 Public API (OpenAI-compatible)
`POST /v1/chat/completions`, `POST /v1/completions` (`stream=true` gives SSE `data:` chunks ending
with `data: [DONE]`, and supports `stream_options.include_usage`), and `GET /v1/models`. `n=1` only.
Errors use the OpenAI shape `{"error":{"message","type","code","param"}}` with `code` set to an
`ErrorCode` value. `system_fingerprint` is the short model fingerprint.
`GET /v1/models/{name}` returns one model card.
Admin endpoints (admin token, or an API key with scope `admin`): `GET /admin/status`,
`GET /admin/masks`, `GET /admin/keys`, `POST /admin/keys`, `DELETE /admin/keys/{key_id}`,
`POST /admin/models/{name}/reload`, `POST /admin/models/{name}/reset` (`{"breaker": bool,
"noise": bool}`), and the console data views `GET /admin/overview`, `GET /admin/usage`,
`GET /admin/audit` (these admin endpoints also accept a console session cookie; console viewers may
only read). Ops endpoints: `/healthz`, `/readyz`, `/metrics`, `/dashboard`. Operator console:
`/console/` (contract: `docs/api/console-api.md`).

### 9.2 Engine loop
`TransformerModel.forward` runs, per layer: RMSNorm → `qkv` → split, RoPE, causal GQA attention
over the KV cache → `o` → residual → RMSNorm → `gate_up` → `silu(gate)·up` → `down` → residual.
After the last layer: final norm and LM head (float, plaintext) → `Sampler`. The plaintext
non-linear work is under 1% of FLOPs.

### 9.3 Backends
`LinearBackend.forward(LinearCall) -> float32 (T, m)` (bias included). The backends are
`PlainBackend` (exact local integers), `FloatBackend` (quality baseline) and `MaskedBackend`
(production). **Requirement:** `MaskedBackend` logits are bit-identical to `PlainBackend`; this is
an integration test.

### 9.4 Mask reservation
Each request gets one `MaskReservation` of `prompt_len + max_tokens` slots, passed to the backend as
`LinearCall.session`. The backend takes `T` rows per call for that linear and splits calls at
segment-extent boundaries. If the store has too few slots, the request fails fast with
`mask_exhausted` before any compute. The gateway reserves the prompt plus a first window (`mask_window_tokens`, default 64; 0 = everything up
front) and extends by windows while decoding (`pgw.gateway.masks.WindowedReservation`); admission then checks
that the store's stock covers `prompt + max_tokens` (a check, not a hold). Incremental chunks: 9.4c.

### 9.4a Chat-speed settings (phase A; per model, off by default)
None changes a bit of any answer (each is tested gateway-level against the plaintext reference) and none
sends the service anything it does not already see (`docs/operations/install-on-prem.md` has the list).
- `local_linears` (`attention` | `auto`): `qkv` and `o` computed exactly on the gateway (same int8 product,
  quantization and range check as the masked path); the service sees only `gate_up`/`down`. `auto` is
  decided once at start-up (public configuration) from `local_rtt_ms` or a few mask-free 1-row dummy trips.
- `lane` (`auto` | `required`): decode calls over the service's UDS trip lane (`PGW_SERVICE_LANE=uds`),
  the same `x_hat` bytes and public header fields; any refusal resends the byte-identical request on
  the stream channel. Turns on the TripEngine (constant-time masking kernels, deferred Freivalds output
  half joined before the session's next payload; the model's last linear always checked synchronously)
  and synchronous decode passes. `auto`/`required` take UDS tickets only.
- `lane = "tls"`: decode calls over the service's TCP+TLS trip lane (`PGW_SERVICE_LANE=tcp`,
  `PGW_SERVICE_LANE_PORT`): TLS 1.3 only (rustls on both ends, its cryptography from AWS-LC on Unix or, with
  `PGW_LANE_TLS_CRYPTO=ring` and elsewhere, from `ring`: the same suites and groups, either end interoperates
  with either; a message of more than 64 KB is written to the socket while its records are sealed, first 32 KB,
  then doubling chunks: the same records as sealing it whole, `PGW_LANE_TLS_STREAM=0` on the sending end turns
  it off; the service's own certificate; the gateway
  verifies it against `service_ca_file` as the `service_url` host and connects only to that host, on the
  ticket's port, and only when `https://<host>:<port>` is on the gateway's `egress_allowlist`, else the lane is
  not used; ALPN `pgw-lane/1`). The ticket comes from `lane/open` on the regular channel (bearer token
  and client certificate checked as for compute; revoking the token closes the lane connections). When the
  gateway presented a client certificate on `lane/open`, the ticket is bound to that certificate's SHA-256
  and only a TLS connection presenting the same certificate (verified against the service's client CA) can
  spend it; `tls.require_client_cert` is enforced in the lane's handshake too. Frames, request ids, body
  bytes and the call schedule are those of the UDS lane (the same public header fields as the stream
  channel's msgpack request); any call it cannot take goes byte-identically to the blocking stream lane
  (`stream`), then to the stream channel. TripEngine and synchronous decode as with `auto`.
- `spec_rows` + `spec_strict_passes` (both required together): every decode pass carries exactly
  `spec_rows` rows per sequence (masked random filler rows), and after the answer dummy passes run until
  the pass count equals the generated length, so neither row counts nor pass counts depend on the text
  (closes the speculation leak of 3.4). The reservation is `prompt + max_tokens + (max_tokens-1)(spec_rows-1)`.
  Requests of one API key and OpenAI `user` run as one conversation (each after the previous one's dummy passes).
- `float_threads`: decode float ops on that many torch threads, enabled only after a bit-identity self-check
  (default 1 on CPU engines; the check failing keeps the process thread count).
- `spec_mask_rows` C (+ optional `spec_mask_credit` B; needs `spec_rows` + `spec_strict_passes`; L3,
  `research/plans/speculation-no-compromise.md`): filler rows and dummy passes are padding rows (ChaCha20 ring
  elements read like a mask's `r`, no mask taken, Freivalds-checked against the item's vectors like real rows) and
  every decode pass, dummy passes included, charges the public schedule `prompt + j + min(B, floor((C-1) j))`
  (j = pass index): the reservation is extended only on that schedule (`WindowedReservation(public=True).charge_to`;
  no on-demand extension, no early part retirement) and drafts use at most the charged credit. Padded and dummy calls
  take a fixed-structure backend path (one prepare over all R rows, one Freivalds pass over all R rows, real and
  padding finishes together R rows; needs the native trip kernels), and every padded call is one wire item whatever
  mask extents its real rows span, so item sizes, mask demand and the gateway's work per call do not depend on the
  drafts. Masks per token: about `1 + B/L` (or C without a cap) instead of R.
- Ending or aborting a session waits for and drops its deferred checks (`release_session_checks`) before
  the reservation is burned; a deferred-check failure is an integrity failure (9.5) and the session and its
  KV cache are discarded, never resumed.

### 9.4b Conversation KV-prefix reuse (`prefix_cache = "conversation"`; opt-in, default off)
A chat client resends the whole conversation every turn. With `prefix_cache = "conversation"` the gateway keeps
the KV cache of a finished turn (prompt + generated tokens, i.e. every position that went through the model) and
a later request runs only the tokens after the longest common token prefix (after the chat template) through the
prompt pass (`pgw.engine.prefix_cache`, `Generator.generate/astream(..., prefix=, prefix_sink=)`).
- **Exactness.** The answer, logprobs and every sample are bit-identical to recomputing the whole prompt. This
  holds because each K/V row and each logit row depends only on its own token and the cache prefix it attends
  to, never on which rows share a pass: the native float path (`float_ops = "native"`: fixed-order per-row
  RMSNorm, RoPE, attention and SiLU, no FMA or libm) and `rows_exact` backends (per-row activation scales, exact
  integer products: `PlainBackend`, `MaskedBackend` incl. local linears). Since 2026-11-26 also with the masked LM head
  (`MaskedHead.rows_exact`: each logit row is its own row normed alone, quantized per row, an exact integer product;
  `tests/engine/test_prefix_cache_masked_head.py`). The earlier turn computed its generated
  tokens one row per pass; the recompute would put them inside one prompt block. torch's float kernels (SDPA,
  RMSNorm reductions) choose blockings by shape and thread count, so the configuration refuses `prefix_cache`
  without `float_ops = "native"` (and on a GPU target or with `mode = "float"`), and the engine refuses a prefix
  off that path (`Generator.prefix_reuse_supported`). Tests: `tests/engine/test_prefix_cache.py` (greedy, seeded
  sampling, variable-row and strict speculation, masked, padded strict), `tests/gateway/test_prefix_cache.py`.
- **Key and lifetime.** Key = API key id + OpenAI `user` + optional header `x-pgw-conversation-id` (at most 128
  characters; it only narrows the key). One entry per key; a request *takes* it (no two requests share a cache),
  a prompt that shares no token with it wipes it. An entry is stored only when the request ended `stop` or
  `length` (not cancelled, strict-mode dummy passes done) and its session's deferred checks were joined without
  a failure (`release_session_checks` returns `True`). A new turn waits up to `prefix_cache_wait_s` (30 s) for
  the previous turn's commit, then recomputes. Multi-prompt requests never reuse.
- **Storage.** Gateway RAM only, never spilled to disk or logged (the OS may still swap process memory: deploy
  without swap or with encrypted swap, as for the live KV caches). TTL `prefix_cache_ttl_s` (600 s; swept by a
  thread and on every use), budget `prefix_cache_max_mb` (1024 MiB) and `prefix_cache_max_entries` (1024) with
  LRU eviction. Every eviction, expiry, mismatch, refusal and failure zeroes the KV tensors and the token array.
  Any integrity failure or noise alarm of the model wipes every entry and bumps an epoch, so a request that was
  running at that moment cannot store its cache afterwards; reload and stop wipe as well.
- **Masks and schedule.** The reused positions take no prompt-pass row and no mask: the reservation is
  `(prompt - reused) + max_tokens` (strict speculation: `mask_rows_needed(prompt, max_tokens, reused)`, the same
  decode term; padded: the public charge `prompt - reused + j + min(B, floor((C - 1) j))`). Strict speculation is
  unchanged otherwise: one prompt pass, then exactly one pass per generated token with `spec_rows` rows each.
- **What the provider sees (privacy argument).** For a continued turn the provider sees a prompt pass of
  `prompt - reused` rows instead of `prompt` rows; the decode passes, their row counts and the pass count are
  unchanged. Row counts are public already (3.4), and so is turn linkability to a large extent: without reuse the
  prompt lengths of one conversation grow as `P(n+1) = P(n) + L(n) + new message + template`, which links turns
  by arithmetic on public counts, and in strict mode the turns of one API key and `user` are serialized behind
  each other's dummy passes (9.4a). What is **new** and stated plainly: (1) a continued turn's short prompt pass is
  followed by decode passes over a long context, and the gateway's per-trip turnaround grows with the context it
  attends over (already true for decode passes), so the provider can tell, with good confidence, that a request
  continued a cached conversation (a hit/miss bit per request) and roughly how long its context is; (2) the hit
  bit makes linking a turn to the previous turn of the same conversation more certain than length arithmetic
  alone (it shows *that* the request continues an earlier one, not which, but timing usually narrows it to one);
  (3) less is shown elsewhere: the full prompt length of a continued turn is no longer sent as a row count. No
  token, activation or mask information changes: every row is still masked with a fresh single-use mask.
  Because of (1) and (2) the setting stays opt-in; deployments that must hide conversation structure keep it off.
- **The client library and its endpoint** (`pgw.sdk.prefix_cache.ClientPrefixCache`,
  `research/reviews/prefix-cache.md`). The library's cache keeps several entries per scope (the OpenAI `user`) and
  the longest exact token prefix wins, so a hit means: the request begins with the same tokens as an earlier
  request of that scope within the TTL (the next turn of a conversation, a regenerated or edited turn, another
  conversation that starts with the same system prompt or document). The library's default is unchanged
  (`prefix_cache = "auto"`: on only without the masked LM head). **`pgw sdk serve` turns it on when it serves
  PGW Chat** (`--prefix-cache auto`, owner decision 2026-12-03; `--prefix-cache off` /
  `PGW_SERVE_PREFIX_CACHE=off`: off; not with a schedule other than `standard` or a fused model variant, where
  the library's default applies and a start-up line says so). *Provider-visible with it on, in full:* per request
  the hit bit of (1) and the rows of the new tokens (`prompt - reused`; the usage report carries the same
  difference, never `reused`), the context length only as an estimate from timing, and, when a conversation is
  larger than the cache, a new part that starts where the budget ended (a function of the client's memory
  setting). Nothing about any token, activation or mask.
  *Budget:* `prefix_cache_mb = "auto"` (the endpoint's default unless `PGW_PREFIX_CACHE_MB` is set): an eighth
  of the machine's memory, at most four conversations that fill the context, between 1 GiB and 16 GiB.
  *Larger than the budget:* a finished request whose KV state exceeds the whole budget is truncated to the
  positions that fit before it is stored (`KVCache.truncate` then `compact`, which zeroes the dropped storage).
  Exact for the same reason reuse is: a position's K/V depends only on the tokens up to it, so the kept
  positions are what a request of exactly those tokens would hold. TTL, eviction, the wipe on any integrity
  failure or noise alarm and the store-only-after-joined-checks rule are unchanged
  (`tests/sdk/test_prefix_cache.py`, `tests/sdk/test_long_context_followup.py`).

### 9.4c Incremental mask reservations (`mask_reservation = "incremental"`; opt-in, default off)
Mask demand per generated token is prompt-pass rows + one row per decode pass (R with strict speculation, or the
public charge schedule with `spec_mask_rows`) + **burned** slots. Up front (`mask_window_tokens = 0`) every request
burns `max_tokens - generated`; windows burn up to about 1.5 windows (64-96 slots with the ahead reservation of a
tiered store) per request. Incremental mode keeps single use and burn-on-close exactly as before and changes only
*how much is reserved when*:
- **Schedule.** The first reservation is `prompt rows + c` (c = `mask_chunk_slots`, default 8; with strict
  speculation rounded up to a multiple of `spec_rows`), never clipped to `max_tokens`. Later parts are whole chunks:
  at the start of a token step, when fewer than `c/2` reserved rows would be left after the step, the next chunk is
  reserved on a background thread (store transaction + fsync off the token step); a step that still lacks rows
  extends synchronously by `c * ceil(missing / c)` before any row of the step is taken (as windows do). Parts every
  linear has finished are closed (burned, zeroed, close recorded) on a background thread; closing the session joins
  those closes and burns the rest. `spec_mask_rows` keeps its public `charge_to` schedule with chunks as windows.
- **Burn.** At most the unused rows of the current chunk plus one ahead chunk: `< 1.5 c` slots per request
  (cancelled, failed and finished alike), instead of `max_tokens - generated`.
- **Admission (entitlement ledger).** An up-front reservation guaranteed that a running answer never runs out of
  masks. Incremental mode keeps that guarantee in gateway memory: each live session is entitled to
  `chunk_entitlement(prompt rows + c, cap, c) + c` slots (its cap rounded up to whole chunks, plus one spare chunk;
  the cap is `prompt rows + max_tokens` (x the speculation factor), or `mask_rows_needed` with strict speculation),
  and a request is admitted only when the store's available slots cover every live session's remaining entitlement
  plus its own (checked and the first part reserved under one lock), else `mask_exhausted` before any compute.
  Only this process reserves from its store for its fingerprint and ring (7.6) and factories only add, so the
  extensions find slots. The ledger is not durable: a crash loses entitlements, never consumed slots.
- **Exhaustion.** If an extension fails anyway (stock retired or lost, a tiered ring's fail-fast extension, a store
  fault after the durable commit), the step raises `MaskExhaustedError` (or the fault) before any of its rows is
  taken or sent: the provider sees no partial pass, the answer ends with an error event (`mask_exhausted`), every
  part is burned, nothing is reused; slots committed by a faulted transaction are lost, never handed out.
- **What the provider sees.** Unchanged in every channel: (1) *calls*: the prompt pass lies inside the first part,
  1-row decode passes never straddle a part, and strict passes of R rows never do either (chunks are multiples of
  R, part boundaries fall at `prompt rows + k c`), so items, row counts and order are those of an up-front
  reservation (tests compare them call by call); segment-extent splits are as before. (Windows of 64 with R = 3 do
  split some strict passes at window boundaries.) (2) *timing*: store transactions (reserve, close) happen at pass
  indices fixed by the rows taken, which are public in every mode that hides drafts, mostly on background
  threads; the spare chunk keeps the ahead reservation running to the end, so nothing changes when an answer
  nears `max_tokens`. (3) *mask generation traffic* (encrypted masks: the factory's `maskgen` requests reach the
  provider at a rate driven by consumption): consumption is now rows used + `< 1.5 c`, a function of the public
  row counts; with up-front reservations it was `prompt + max_tokens` per request, which put the (private)
  `max_tokens` into the factory's cadence. No token, activation, mask or acceptance information is involved.
- **Cost.** One store transaction per chunk instead of per window (both off the token step); a part re-decrypts
  the `W r` chunk its first slot lies in (segment chunks are `DEFAULT_CHUNK_BYTES` = 1 MiB for the widest linear:
  about 6 slots at 7B K32, 26 at 0.5B), so chunks of at least that many slots keep the decrypt overhead small.
  Measured: STATUS 2026-11-23.

### 9.4d Long prompts: lane-sized prompt blocks, streamed prompt masks, side-by-side mask reads
None of these changes a row's bytes, its mask, its checks or its result; each answer is bit-identical to the path
without them (`tests/engine/test_prompt_lane_blocks.py`, `tests/sdk/test_prompt_lane.py`,
`tests/sdk/test_prompt_stream.py`, `tests/maskstore/test_read_wr_many.py`, `tests/engine/test_prime_check.py`,
`tests/engine/test_prompt_block_plan.py`).
Live (7B, 3,999 prompt rows + 256 answer tokens, c7i.8xlarge client beside an L40S, one run each, 2026-12-03):
first token after 258 s without them, 178 s with lane-sized blocks, 126 s with both
(`benchmarks/results/long-context-20261203/`).
- **Lane-sized prompt blocks** (on by default; `PGW_PROMPT_LANE=0` turns it off, a number of 2 or more caps the
  rows per block; `TransformerModel.pipeline_lane`). The trip lane takes at most `max_multi_rows` (256) rows per
  call. A prompt trip is sent in `pipeline_blocks` (4) blocks, so a prompt of more than 1,024 rows would send
  blocks the lane refuses and they would travel on the stream channel. Such a trip is split in the fewest blocks
  that each fit one lane call, and at most as many blocks as the lane has connections are in flight (the next
  block is masked and sent when the oldest is checked). Masks are taken in row order. *Provider-visible:* the same
  rows and bytes per linear, in `ceil(rows / 256)` calls on the lane instead of 4 on the stream channel, a
  function of the public prompt length and public settings.
- **Streamed prompt masks** (`mask_prompt_stream`; the client library turns it on whenever
  `mask_admission="overcommit"` and `PGW_PROMPT_STREAM` is not `0`, with `prefill_chunk_rows` 256 unless
  `PGW_PREFILL_CHUNK_ROWS` is set). With a chunked prompt pass (9.2, `prefill_chunk_rows = c`) on the standard
  schedule and no fixed-row speculation, the first reservation of a prompt of more than `c` rows is `c + chunk`
  slots instead of `prompt rows + chunk`, and admission needs `c + 2 chunk` slots in stock. Each later sub-pass
  extends the reservation by the rows it lacks before any of its rows is taken (the existing extension path),
  waiting for the mask factory up to `mask_prompt_stream_wait_s` (300 s; the client library:
  `PGW_PROMPT_STREAM_WAIT_S`). After that the request fails closed with a message that says so: no row of that
  sub-pass is sent, every reserved mask is burned, the request's KV cache goes with it and nothing of it is
  reused (`tests/sdk/test_prompt_stream.py`). So the prompt pass starts while its masks are still being made, and
  a prompt may be longer than the mask stock can hold at once. Single use (7.5) is unchanged: every row takes a
  fresh slot from a durable reservation.
  *On demand* (`mask_prompt_stream_on_demand`; the client library's default, `PGW_PROMPT_STREAM=always` chunks
  every long prompt): a prompt whose masks are all in stock at admission is reserved whole and runs as one pass
  (fewer, larger trips: 89 s against 104 s for 3,999 rows live); only a prompt the stock does not cover runs
  chunked.
  *Provider-visible:* the chunked prompt pass (sub-passes of `c` rows: public sizes), whose sub-passes may be
  spaced by the client's mask production (with provider-assisted masks the provider already sees that
  production); with *on demand*, which of the two trip patterns a prompt gets, i.e. whether the client's mask
  stock held the prompt when it arrived (a fact about the client's stock and its recent use, never about a
  token, an activation or a mask); a request that fails for lack of masks stops after a whole number of
  sub-passes.
  *The mask factory during a streamed prompt pass* (`pgw.sdk.maskyield`): it is not held back while the stock is
  smaller than the prompt rows still to reserve (on all its cores while a sub-pass actually waits for masks), and
  paces itself as for any request once the stock covers them. The prompt's chunk reservations are not counted as
  the answers' consumption.
- **Side-by-side mask reads and checks for prompt blocks** (client-local; nothing sent changes). A take of at
  least 4 MB of `W r` rows from a segment file reads, authenticates and decodes its chunks on a small thread pool
  (`PGW_MASK_READ_THREADS`, default a quarter of the CPUs, between 2 and 6; 0 or 1: one by one): every chunk's
  tag is verified before any of its rows is used and a failure discards the whole read. The prime-field check of
  a block of at least 2^20 values runs over output-column ranges on the native pool (`PGW_PROMPT_CHECK_SPLIT`,
  default 4): exact sums mod p, the same verdict. Both were single-threaded parts of a prompt block.
- **The blocks of a prompt trip side by side** (client-local; nothing sent changes; `PGW_PROMPT_BLOCK_THREADS`,
  default a quarter of the CPUs, between 2 and 8, and 0 = one block after the other on a machine of fewer than 4;
  `PGW_PROMPT_BLOCK_PLAN=0` also gives the old path). Preparing a block was one thread's work, block after block:
  take the masks, read `W r` from the stock, quantize, mask, pack. It is now three steps
  (`MaskedBackend.plan_calls`, `run_plan`, `commit_plan`):
  1. *Plan*, on the one preparing thread, block after block in row order: everything that depends on that order.
     The deferred checks are joined, shapes and finite values checked, the reservation extended, and for every
     item the Freivalds draw, the noise-sampling draw and the take are made. The take is
     `MaskReservation.take_claim`: the reservation's cursor moves past the rows there, under its lock, with the
     same lease settling, limits and errors as `take_checked`. A claim names its slots; it holds its own copy of
     the extent's `r` stream key and no mask data. So the slot every row gets is fixed by the same sequence of
     calls on the same thread as before.
  2. *Run*, on a block thread, several blocks at once: `MaskClaim.derive()` derives `r` and reads `W r` of exactly
     the claimed slots (one native call per claim with the interpreter lock released: every chunk is authenticated
     with the same key, nonce and tag as any other read, whole chunks are decrypted in place in the result, and a
     failed tag zeroes the entire result and raises), then the same masking kernel with the same arguments. A
     claim is derived once or discarded (its key copy zeroed, the rows stay consumed); a second use raises;
     closing the reservation waits for a derivation in progress and burns the rest.
  3. *Commit*, on the preparing thread again, in block order: the outbound-noise monitor's checks in the order
     they always ran, then the request. Requests are sent in block order, at most as many in flight as before.
  After the reply, the block's checks (prime-field or Freivalds, soundness), unmasking and rescaling run on a
  block thread; a block's result exists only after its checks passed, and the trip's results are joined in block
  order. A failure in any block fails the pass: every other block is cancelled and what it holds is wiped
  (claims discarded). With identical stores the provider receives byte-identical requests in the same order as
  with the blocks one after the other (`tests/engine/test_prompt_block_plan.py`,
  `tests/maskstore/test_take_claim.py`, `tests/sdk/test_prompt_lane.py`).
  Not done, and why: (a) the masks a streamed prompt chunk's factory just produced are not kept in memory for the
  pass: they would exist in the clear outside the stock's encryption at rest and outside its burn-after-use
  bookkeeping, so they are written and read back as before; (b) the native thread pool still serves one caller at
  a time (a second caller runs its work on its own thread), which is what a block thread wants here: each block
  thread is one worker, and the pool stays with the float step.
- **The client's float work of a prompt pass** (client-local; nothing sent changes; the same bits). The
  attention of a prompt-sized pass in the v1 formulation runs in units of (eight consecutive rows, KV head)
  that read that head's keys and values once, tile by tile, for all eight rows (`attend_rowblock`; it was one
  unit per row, and each streamed the whole prefix from memory): every score is computed alone and every
  `(row, head, column)` sum adds `e_j v_j` in position order from 0, as before
  (`tests/engine/test_native_attention_rowblock.py` and the kernel's own tests compare with the original kernel
  bit for bit; `PGW_ATTN_ROWBLOCK=0`: the per-row units). Such a pass uses half the CPUs, at most 16 threads
  (`PGW_ATTN_PROMPT_THREADS`; it was at most 8). The norms, the SiLU gate and the residual adds of a multi-row
  pass run in row ranges on the native pool (`PGW_FLOAT_ROW_PAR=0`: one thread). Measured locally only
  (`benchmarks/results/long-context-20261203/`, fourth round).
- **The mask factory follows a streamed prompt pass** (`pgw.sdk.maskyield`; client-local pacing of the client's
  own mask production). While the stock does not cover the rest of the prompt the factory is never paused; it
  runs unheld until the stock is ahead of the pass by its lead (what the pass and the answers take before a
  segment can land, two chunks and the margin), then on the threads that make 1.25 times what they take, and the
  whole factory again when a chunk waits (`PGW_MASK_YIELD_PROMPT_FOLLOW=0`: unheld for the whole pass). On by
  default only for a factory of plain masks, where nothing the provider sees depends on it. With
  provider-assisted masks the provider sees mask production (9.4c (3)), so there it is off unless
  `PGW_MASK_YIELD_PROMPT_FOLLOW=1` asks for it; *provider-visible* then: mask requests at the prompt pass's rate
  (a rate the provider sees from the trips anyway) instead of the factory's full rate during such a pass.
  `tests/sdk/test_maskyield.py`.
- **Limits and progress with the streamed prompt pass.** With it the client library reports the model's context, not the stock, as the longest prompt
  (`mask_stock.prompt_tokens_max`, `prompt_stream`), and PGW Chat's document budget follows the context when no
  budget is configured. A prompt pass reports its progress to the caller only (`SequenceInput.progress`: row-layers
  done of total after each layer's last checked linear; the SDK's `stream.progress`, PGW Chat's `progress`
  event): nothing is added to any trip. Prefix reuse (9.4b) composes with both settings: a reused prefix takes no
  rows and no masks, and the pass over the new rows is chunked and streamed like any other when it is longer than
  `c`.

### 9.5 Failure handling
- Service unavailable: retry with backoff (wire client), then fail the request (`unavailable`). KV
  state is per session, so nothing else is affected.
- Integrity failure: fail the request, increment `pgw_gateway_integrity_failures_total`, open the
  circuit breaker for that service endpoint (configurable cool-down; admin reset), and alert.
- Noise-monitor alarm in fail-closed mode: block all masked traffic until an admin resets it.

## 10. Compute service
- Stateless: no KV cache, no sessions, no request persistence, and no payload bytes in logs or traces.
- `ModelRegistry` loads packs (linears only, `verify="full"`), keyed by fingerprint.
  `ComputeKernel` wraps `PreparedWeight` per linear on the device. `BatchScheduler` does cross-request batching.
- CUDA execution (`pgw.service.gpu_exec`): one CUDA graph per (linear, K, row bucket) replays the
  offset-byte GEMM for calls with `rows·K/8 ≤ p`, `p ∈ cuda_graph_buckets` (default 32/64/128; larger calls
  run eagerly); captured at warm-up or first use and checked against the eager result once (a failed
  capture falls back to eager, logged once). Pinned staging, non-blocking copies, and int32 results for
  K ≤ 32 on the request path. Replays share per-device static buffers and a graph memory pool, so calls
  are serialized per device by a lock (the batcher already runs one GPU batch per device). Bit-exact.
  `PGW_SERVICE_CUDA_GRAPHS=false` disables graphs.
- Fused ring GEMV (`pgw.core.triton_gemv`): CUDA calls with K ≤ 32 and at most 16 rows run as one Triton
  kernel that streams the int8 weight once and computes `Σ u32(x)·u32(sext(W8)) mod 2^32` with unsigned
  32-bit wrapping arithmetic (no digits, no floats; any reduction order gives the same bits), then masks
  to `2^K`. Only the low 32 bits of `x̂` are copied to the device. Enabled per device only if triton imports
  and a startup self-check against the digit-GEMM path passes (random and extreme operands, rows 1–16,
  K ∈ {16, 24, 32}); the first call per (linear, K, rows) is cross-checked too, and any mismatch switches the
  device back to the digit-GEMM path. `PGW_SERVICE_TRITON_GEMV=false` disables it.
- Admission control: `max_inflight_requests` (beyond it, `unavailable` with `Retry-After`) and per-tenant quotas.
- Graceful drain on SIGTERM: `/readyz` returns 503, in-flight work finishes, then exit.
- Scaling: horizontally behind an L7 LB. Any replica can serve any request because the service is stateless.

## 11. Observability
### 11.1 Metrics
The names in `pgw.observability.metrics.METRIC_NAMES` are the contract. Components emit only listed
metrics. Labels never contain prompt data. Key SLO metrics: `pgw_gateway_ttft_seconds`,
`pgw_gateway_tpot_seconds`, `pgw_service_request_seconds`, `pgw_masks_available_slots`, `pgw_gateway_integrity_failures_total`.
### 11.2 Logging rules (normative)
Never log activations, payload bytes, masks, seeds, keys, API keys, prompt or completion text.
Log ids, shapes, sizes, timings and error codes. `pgw.core.log.configure_logging(json_lines=True)` in production.
### 11.3 Outbound-noise monitor
The gateway samples outbound `x_hat` and runs top- and low-byte chi-square tests (255 dof), a
top-bit balance test, correlation with `xq`, and duplicate-row detection. Thresholds are set for a
false-alarm rate below 1e-9 per window. An alarm sets `pgw_gateway_noise_alarm`, and in fail-closed
mode blocks sends.
### 11.4 Dashboard
A self-contained HTML page at `/dashboard` (no external assets) shows throughput, latency, mask
inventory, integrity and noise status.

## 12. CLI and configuration
`pgw version | doctor [--role] [--pack] [--ring] [--maskstore --key-file] [--service-url ...] [--strict] [--json] |
inspect PACK | pack SRC OUT | factory generate|run|mask-service|outbox-serve|status|benchmark | maskstore init|status|import|pull|gc|rotate-key |
maskstore recipient-key create|show | maskstore partner-key create|show | service serve |
service token create|hash | gateway serve | gateway keys create|list|revoke | bench ring|factory|service |
config show ROLE | config render TEMPLATE OUT`. `python -m pgw.cli` is equivalent to `pgw`.
Configuration uses pydantic-settings classes with env prefixes `PGW_` (common: `PGW_LOG_LEVEL`,
`PGW_LOG_JSON`, `PGW_RING`), `PGW_SERVICE_`, `PGW_GATEWAY_`, `PGW_FACTORY_` and `PGW_MASKSTORE_`.
Nested keys use `__` (for example `PGW_SERVICE_TLS__CERT_FILE`). Secrets are `SecretStr` and can
come from files or env; they are never written to the command line. Exit codes: 0 ok, 1 `PGWError`, 3 not
implemented, 130 interrupted.

## 13. Deployment topologies
**A. On-prem gateway.** Gateway, mask store and (optionally) factory run in the customer data
center (container or VM; Docker image `pgw-gateway`). The service runs in our cloud. Traffic is mTLS
over the internet or a dedicated link. Masks come from the customer's own GPU factory or a partner
(7.7). Expect RTT of 10–30 ms, which gives 1.3–4 s per token for 8B at 128 rounds unless sessions are batched.

**B. Gateway in the customer's cloud account (standard).** We ship Helm charts and a Terraform module
(`deploy/customer-cloud/aws`: a CPU-only gateway VM, plus for 32B+ a GPU mask service VM, 7.10; premises run only a
thin client), and the customer deploys
it into their VPC in the same region as our service, over PrivateLink or PSC (RTT about 1 ms, so the
round-trip floor is about 0.13 s per token for 8B). The mask store uses an encrypted volume with
`kms` key provider and the customer's KMS key. A customer-account GPU instance can run the factory.

**C. Partner mask factory.** An independent partner (contractually non-colluding) runs factory GPUs
and delivers HPKE-wrapped segments (7.7) to customers' stores. This is the cheapest option for
customers without GPUs (T4 spot: about $0.36 per million 8B tokens at K48).

**Placement for latency (B).** A token's 112-128 round trips run one after another, so the gateway
should call a service replica in its own Availability Zone: the zonal endpoint DNS name first, the
regional name as fallback, cross-zone load balancing off and one service replica per AZ
(`deploy/marketplace/aws/README.md`). Same-AZ RTT adds an estimated 0.01-0.035 s per 7B token,
cross-AZ 0.05-0.11 s. The gateway pod runs with Guaranteed QoS (integer CPUs, requests equal to
limits) and, where the node uses `cpuManagerPolicy: static`, on exclusive cores; the factory has a
hard CPU limit (`deploy/helm/README.md`).

**Mask supply and alerts.** A new store is refilled with a ramp of small segments (one segment at a
time while below low water, sized `min(segment_slots, max(first_segment_slots, next_pow2(2·available)))`).
Encrypted mask generation (`pgw.hemask`, docs/operations/encrypted-masks.md) is link-bound: over slow links (for example the public tunnel of the
Modal demo) it cannot feed a decoding stream, so production supply runs over a private link or from a
local factory. `pgw doctor` times one mask chunk over the real path and checks certificate expiry. The
charts ship PrometheusRules (also `deploy/monitoring/pgw-alerts.yml`) for mask runway, low water,
factory stalls, burn ratio, model readiness, and paging alerts for integrity failures and the noise
alarm.

In every topology the service operator never receives seeds, masks or `u`.

Shipped artefacts live in `deploy/`: Docker images and entrypoint (`deploy/docker`), a docker-compose
demo of the whole pipeline on one machine (`deploy/compose`), Helm charts for gateway, service and
factory (`deploy/helm`), systemd units (`deploy/systemd`), a VMware appliance (`deploy/vmware`) and
marketplace listings (`deploy/marketplace`). `scripts/e2e_demo.sh` runs the pipeline by hand without
containers.

## 14. Performance targets (v1 release gates)
| item | target | measured basis |
|---|---|---|
| exactness | masked == plain logits bit-identical (all rings) | Qwen2.5-0.5B: diff 0.0 |
| service, 8B, T4, batch 1 | ≤ 0.5 s/token | 0.45 s (K48) |
| service, 8B, T4, batch 32 | ≤ 0.015 s/token amortized | 0.014 s |
| service, 8B, A100/H100 batch 32 | ≤ 2 ms/token amortized | estimate (int8 TOPS ratio) |
| gateway online crypto, 8B | ≤ 10 ms/token CPU (regen r 0.85M elems + unmask) | ChaCha20 ~13 ms per 1M elems in Python (vectorize/thread) |
| gateway plaintext work, 8B | ≤ 20 ms/token CPU at 4k context | — |
| factory, 8B, T4, K48 | ≥ 500k slots/h | 550k slots/h |
| mask storage | 6.9 MB/slot 8B K40, 1.5 MB/slot 0.5B K40 | analytic |
| wire per token 8B K40 | 4.3 MB up, 6.9 MB down; 128 round trips | analytic |
| service availability | 99.9% monthly | — |
| unit + integration test suite on 4-CPU box | < 5 min | — |

## 15. Engineering rules
- Python ≥3.12, src layout, full type hints, docstrings, `logging` (no prints in library code), and
  `PGWError` subclasses for all expected failures.
- Tests live in `tests/<subpackage>/`, run on CPU with tiny random models (`tests/conftest.py`), and
  finish in minutes. GPU tests are marked `@pytest.mark.gpu` and network tests `@pytest.mark.network`.
- Interface changes: append to `INTERFACE_NOTES.md` (who, what, why). The lead architect updates SPEC.
- `tests/e2e` runs the real CLI and real processes on localhost (pack, factory, encrypted store, service,
  gateway) with Qwen2.5-0.5B-Instruct (tiny random model offline) and checks exactness against
  QuantPlain, Freivalds, tamper detection, single use and that the service never sees plaintext.
- Cross-language vectors: `tests/vectors/core_v1.json` (generated from `pgw.core`) are checked by
  `pytest tests/vectors` and by `cargo test` in `rust/` next to the KATs of 7.3.
- No real secrets, personal data or customer data in code, tests or fixtures.

## 16. Open items / roadmap
- Fused GPU kernel (digit split, K/8 GEMMs and accumulation in one launch). A CPU int8 path via fbgemm.
- SmoothQuant-style activation smoothing so that K32A8 becomes lossless (25% less traffic, storage and compute).
- Mask compression: no gain is possible because masks are uniform. The way to reduce volume is to
  store a seed and recompute `W r` on the gateway GPU when one exists ("self-factory" mode).
- Speculative decoding and prefix caching on the gateway (fewer rounds per accepted token).
- Formal write-up of the security argument and an external audit.
- Compact-hint encrypted masks (`pks-v3`): implemented, **pending external review (lattice-estimator run and
  cryptographer sign-off)**. Library default off (the settings refuse it without the acknowledgement below);
  since the adversarial review's fixes (40-bit factory self-check, fail closed on provider integrity failures,
  p31 format, authenticated hint metadata, build lock) it is the default **preset** of the CPU-only co-located demo
  (`launch.py --he-scheme auto`) and of the customer-cloud template's CPU-only presets (`he_scheme = "auto"`),
  which pass the acknowledgement explicitly; `mlwe` remains one switch away.
  The provider modulus-switches its 7.9 reply to `q1 ~ 2^48`, packs 32 rows per element of the reply ring
  `Z[Z]/(Z^8192+1)` and key-switches it (hybrid, `log2(q1 P) = 108`) to a fresh reply secret; the customer's hint
  is 256 coefficients per output row (1.5 KB, 16x smaller) and decryption is one pointwise product and inverse NTT
  per 32 rows and group. Upload: ring-LWE `n = 4096, q = 2^56` in the unchanged `(n, 256)` layout. Customer:
  `PGW_FACTORY_HE_SCHEME=pks-v3` + `PGW_FACTORY_HE_PKS_ACK=pks-v3-unreviewed-n8192` (K32 rings only); provider:
  `PGW_SERVICE_MASKGEN_V3=true` (maskgen wire `v: 3`, advertised in `vs`; v1/v2 unchanged). Masks are the same
  `W8 r mod 2^32` and every factory check applies. Code: `pgw.hemask.pks` (reference), `pgw.hemask.pks_native`
  / `rust/pgw-pks` (kernels), `pgw.hemask.pks_backend`, `pgw.service.pks_provider`; parameters, noise and
  hint integrity: `research/plans/he-compact-hint-pks.md` section 7; review packet:
  `research/reviews/pks-v3-review-packet.md`.

## 17. Amendments v1.1 (integration review; folded from INTERFACE_NOTES.md)

All additive and backwards compatible unless noted.

**Core (5, 7.3).** `mask_activations` rejects `|xq| > qmax` (`ring_overflow`); `quantize_weight_rows`
rejects non-finite weights; `freivalds_check`/`verify` refuse `c = 0` (`config`). The mask store
already refuses to hand out check vectors of a `checks = 0` segment. These match the Rust core.

**Engine (9.2–9.4).** `Generator(model, tokenizer, *, max_batch=32, session_factory=None, batching=True)`;
`generate/stream/agenerate/astream(..., session=, own_session=False)`; with `own_session=True` the
engine closes (burns) the reservation at a safe point, also when request validation fails.
`generate_many`, `aclose`; `TokenEvent.top_logprobs`, `GenerationResult.logprobs`;
`SamplingParams.ignore_eos`, `include_stop_str_in_output`, `stop` may be a string.
`ContextOverflowError` (`bad_shape`). `PlainBackend` is exported as `QuantPlainBackend`.
`MaskedBackend(..., on_integrity_failure=fn, max_rows_per_item=8192)` checks the reservation's
fingerprint before taking rows, validates and quantizes every call of a batch before taking any mask
row, and wipes `W r` on every failure path. `LocalComputeClient`, `LocalMaskSource`, `InMemoryPack`
are in-process stand-ins for development and tests.

**Mask store (7.1–7.7).** `reserve(fp, ring, slots, *, session_id="")`, `inventory`, `status()` (the
`/admin/masks` payload), `metrics()`, `add_low_water_listener`, `export_segment`, `cleanup_partials`,
`rotate_kek` (offline, resumable). Reservation owners are recorded as `hostname|pid-namespace` and
live reservations are tracked process-wide. Rollback witness and partner signatures: 7.6, 7.7.

**Factory (7.4).** Self-check before each chunk is written: sampled rows verify
`u·(W8 r) == (u W8)·r (mod 2^K)` (`PGW_FACTORY_SELF_CHECK_ROWS`, default 8, -1 all, 0 off); a mismatch
aborts the segment (`IntegrityError`). On CUDA the `r` stream (7.3, key derived on the CPU) is expanded
by a GPU ChaCha20 kernel straight into the GEMM's digit planes (`PGW_FACTORY_GPU_PRNG`, default on after a
self-test against the CPU expander; same bytes, the self-check uses CPU-derived rows). `cpu_int8` backend
behind an exactness probe. Recipient keys
are validated (small-order X25519 points refused). `ExportSink.recover()` at every start publishes
segments stranded in staging and signs unsigned outbox segments. `Throttle.max_slots_per_hour`
accumulates no idle credit. Partner signing: 7.7.

**Service (10).** `create_app(settings, *, registry, authenticator, metrics)`, `serve()`,
`create_metrics_app(state)` serving `/metrics`, `/healthz` and `/readyz` on the internal metrics
listener (for probes when the main port requires client certificates). Settings: `devices`,
`placement`, `verify_packs`, backend `cpu_int8`, metrics listener, admission limits and tenant
quotas (`PGW_SERVICE_*`). Unknown fingerprint `fingerprint_mismatch`; ring not served `config`;
overload/drain `unavailable` + `Retry-After`; tenant quota `rate_limited`.

**Gateway (9.1, 9.5).** Extra endpoints `GET /v1/models/{name}`, `GET /admin/keys`,
`POST /admin/models/{name}/reset` (`{"breaker": bool, "noise": bool}`). Settings `allow_dev_modes`
(required for `plain`/`float`, `freivalds_rate < 1`, anonymous access), `require_service_tls` (plain
http only to loopback; with `false` a non-loopback http URL is allowed for service-mesh mTLS and
logged), `egress_allowlist`, `integrity_cooldown_s`, `audit_log_file`, quotas, limits, noise-monitor
options. `admin_token` needs at least 16 characters. Per model: `fingerprint` pin, queue limits,
service timeouts/retries/deadline, `device`, and `service_token_file` (exclusive with
`service_token`). The integrity breaker is checked before every compute round trip, so running
sessions stop too. Integrity failures and noise-monitor alarms are written to the audit log at once
(`safety.integrity_failure`, `safety.noise_alarm`; no content).

**Observability (11).** `PGWMetrics(registry=None, *, enabled, prefixes)`; `OutboundNoiseMonitor`
options (`alpha`, `always_sample_first`, `duplicate_*`, `feature_window_rows`, `metrics`, `model`,
`seed`), `add_alarm_listener`, `flush`, `NoiseReport.to_dict()`; the ring range check runs on every
call. `dashboard_html`, `mount_dashboard` (CSP, no-store, frame deny).

**Deferred.** AWS Marketplace metering hook (`PGW_GATEWAY_MARKETPLACE__*`); adopting `cpu_int8` as
the default of `pgw.core.ringmm.select_backend` (it stays the exact reference; service and factory
already select `cpu_int8` after their probes); copying `pgw/.github/workflows/ci.yml` to the
repository root (outside the `pgw/` tree).
