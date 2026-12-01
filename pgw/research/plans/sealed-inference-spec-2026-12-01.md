# Sealed inference: product and protocol spec (draft 1, 2026-12-01)

Status: design draft. Nothing in the `sealed` mode is built or measured yet. No security claim may be made for
`sealed` until the attack test in section 8 has run and its report is published.

## 1. Goal

One API, used like any hosted LLM API (OpenAI-compatible, an API key, `pip install`), with no hardware at the
customer, no trusted hardware at the provider, a stock open model, and no model training by us. Two privacy
modes, chosen per request:

| Mode | What the provider learns | Speed | Basis |
|---|---|---|---|
| `sealed` (default) | An obfuscated view of the text; never the sensitive values | Native | Keyed model (obfuscation) + standard encryption of sensitive values + zero retention |
| `proof` | Length and timing only | About 1 token/s on a 20 Mbit/s uplink; more on fast links | The shipped additive-mask protocol (cryptographic) |

`sealed` is not encryption of the whole prompt and must never be described as such (section 9).

## 2. Parties and threat model

* **Client**: the customer's SDK process (laptop or server). Holds the customer key `K`. Trusted.
* **Provider**: the GPU host and our serving stack. Honest-but-curious for `proof`; for `sealed`, assumed able to
  read everything it stores and computes on, and to spend GPU time attacking it.
* **Network**: TLS 1.3 with certificate pinning, as today.

Not defended in either mode: a compromised client machine; traffic analysis of length and timing.

## 3. One key

`K` is 32 random bytes created by the SDK at setup and stored in the OS keychain (or the customer's secret
manager on servers). Everything else is derived from it with HKDF and a label:

* `K_vocab`: the secret vocabulary permutation.
* `K_model`: the secret model transform (section 5).
* `K_value`: the format-preserving encryption key for sensitive values (section 4).
* `K_epoch`: bumped on rotation; all three above are re-derived.

The provider never receives `K` or any derived key in the default setup (see open decision D1).

## 4. Seal, step 1: value encryption (real cryptography)

1. A small detector on the client marks sensitive spans: person and organisation names, addresses, phone and
   account numbers, emails, dates of birth, amounts, identifiers, secrets in code. Rules first (regex, checksums),
   then a small local model for names and free-form entities. The customer can add patterns and a deny-list.
2. Each span is replaced by a stand-in of the same format using NIST FF1 format-preserving encryption under
   `K_value` with the span type as tweak. The mapping is consistent within a conversation so the model can refer
   back to it. Numbers that must stay comparable use a keyed order-preserving affine map (documented as weaker).
3. On the way back, the SDK decrypts stand-ins in the streamed answer, token by token.

Guarantee: the provider cannot recover a sealed value without `K_value`. Leakage: the type and format of each
value, equality of repeated values, and all surrounding text. Risk: a value the detector misses is sent as text.

## 5. Seal, step 2: the keyed model (obfuscation)

The customer's endpoint serves a transformed copy of the stock model, derived from the public weights and
`K_model`. The transform keeps the model's outputs the same up to a small, bounded noise:

* secret permutation of the vocabulary (embedding rows and output head rows), under `K_vocab`;
* secret orthogonal change of basis of the residual stream, with normalisation gains folded in;
* secret permutation of the MLP units in every layer, and secret invertible maps inside every attention head;
* small random noise added to the weights, at a level that keeps output agreement above a set threshold.

The client sends permuted token ids (or their vectors) and receives permuted token ids. The provider samples,
so decoding needs no client round trip per token.

Option `edge_blocks` (off by default): the first and last blocks are never uploaded and run in the SDK. The
provider then never sees a per-token vector. Cost: about 0.5 GB of weights on the client and one round trip per
token (at most about 38 tokens/s at 26 ms).

Known weaknesses, stated up front:
* The base model is public. Published attacks recover prompts from permuted or rotated public models at 98-100%
  (guess a token, run the public model, compare). Weight noise is the only thing standing against that here, and
  the only published stock-model design of this kind reports 5-20% token recovery by its own authors.
* The disguise is fixed per key epoch, so equal tokens look equal.
* A private fine-tune per customer would strengthen this layer. It is out of scope (no training budget).

Consequence: the keyed model is treated as a deterrent whose strength is whatever section 8 measures. The value
encryption of section 4 is the layer that must hold if this one fails.

### 5.1 Findings from the literature read (2026-12-01)

Sources: `native-private-search/10-aloepri-method.md` and `11-attacks-to-resist.md` (agent reports).

* **The transforms in this section do not stop guess-and-compare on a public model.** The vocabulary shuffle,
  the rotation and the unit permutations all cancel in the attack (compare sorted values, or the Gram matrix of
  hidden states across positions, which no rotation or permutation changes). Only noise opposes it, and noise
  alone failed in the published attack (text recovered at ROUGE 0.91-0.93 even at sigma 0.1).
* **No published design resists on an unmodified public model with independent evidence.** The closest design
  (covariant obfuscation, arXiv 2603.01499) adds padding dimensions, a non-orthogonal mixing matrix, RoPE-aware
  attention transforms and noise on the embedding and head only. Its proof covers only that noise and reports no
  epsilon; its authors did not run guess-and-compare on hidden states; our reader found a likely algebraic break
  through the noise-free MLP weights (not yet run).
* **The only measured way to defeat weight alignment is a private model:** a full fine-tune (not LoRA; about 40k
  updates on models up to 1B in the one paper that reports it) with the embedding table and head kept on the
  client. Guess-and-compare was not tested after that fine-tune, and nearest-neighbour inversion still recovered
  24-47% on the fine-tuned model.
* Per-request randomness (fresh input noise plus a fresh permutation each request) cut recovery to ROUGE 0.07 in
  the attack paper, which its authors call necessary, not sufficient. Our setting has no party that can apply a
  fresh permutation to hosted weights per request without revealing it.

### 5.2 Variants to test (replaces "one design")

| Variant | What it adds | Cost | Expectation before testing |
|---|---|---|---|
| V1 | Section 5 as written | Minutes of client CPU | Falls to guess-and-compare |
| V2 | V1 + padding dimensions, non-orthogonal mixing, RoPE-aware attention transforms, embedding and head noise | Minutes of client CPU | Raises key-recovery work; likely still falls to invariant comparisons |
| V3 | V2 + a private "divergence" fine-tune (outputs kept, hidden states pushed away from the public model) + embedding and head held by the client | GPU-hours per customer; must run where the provider cannot see it | Unknown: the only variant with a reason to resist |

Any security statement for the keyed model is limited to the variant that survives section 8.

## 6. Compute and Open

* The provider runs the keyed model on a dedicated endpoint for that customer. One keyed copy cannot share a GPU
  batch with another customer's copy.
* Zero retention: no request or response bodies in logs, no disk writes of prompts, memory cleared at session
  end. The serving stack is open source.
* The SDK maps output ids back through `K_vocab`, decrypts stand-ins with `K_value`, and returns plain text
  through the OpenAI-compatible interface, streaming.

## 7. `proof` mode

Unchanged: the shipped additive-mask protocol (`docs/sdk/concepts.md`, `docs/sdk/security.md`). Selected with
`privacy="proof"` on a request. Limits to state in the docs: about 3-4 MB of upload per token and about 57 round
trips per token at 7B, so about 1 token/s on a 20 Mbit/s uplink.

## 8. Gate: the attack test (before any claim)

Run on the 0.5B model first, then 7B. Report, per attack, the share of tokens recovered and the GPU-hours used:

1. Guess-and-compare with the public model, at each weight-noise level, with and without `edge_blocks`.
2. Key recovery by weight matching (norms, cosines, Gram structure), with noise.
3. Ciphertext-only statistical decoding of the permuted vocabulary from traffic.
4. Value encryption: detector recall and precision on public PII and code-secret benchmarks; what the context
   around stand-ins reveals.

Decision rule: if attack 1 or 2 recovers most tokens at any noise level that keeps quality, `sealed` ships as
"value encryption + zero retention" only, and the keyed model is dropped or made an option that carries no claim.

## 9. Wording

Allowed for `sealed`: "prompt obfuscation with a customer-held key", "sensitive values encrypted on your machine",
"zero retention", plus the dated measured attack cost and a link to the report, and "not a cryptographic proof".
Not allowed for `sealed`: "encrypted inference", "end-to-end encrypted", "provably private", "zero knowledge".
Allowed for `proof`: "cryptographic", "the provider learns only length and timing", with the review status of
each component stated.

## 10. Onboarding and use

1. Sign up in the console; get an API key.
2. `pip install pgw`, then `pgw login`.
3. `pgw seal init --model qwen2.5-7b-instruct`: creates `K`, prepares the keyed model, starts the endpoint.
4. Point existing code at the SDK's local OpenAI-compatible address, or use the SDK client class.
5. Per request: `privacy="sealed"` (default) or `privacy="proof"`.
6. `pgw seal rotate` re-keys (also on a schedule). `pgw seal status` shows the key epoch, the mode and the
   detector's counts. Losing `K` loses nothing stored: run `init` again.

## 11. Open decisions

* **D1, where the model is keyed.** (a) On the customer's machine: we never see `K`; about 15 GB down and 15 GB
  up once per rotation. (b) In a one-time job on our side: seamless; the customer trusts us for those minutes.
  Recommended default: (a) for the claim "we never hold the key", with (b) offered and labelled.
* **D2, serving cost.** One keyed copy per customer means dedicated endpoints (per-hour pricing, or cold starts).
* **D3, sampling.** Provider-side sampling (fast) reveals the permuted output ids; with `edge_blocks` the client
  samples.

## 12. Build plan (estimate)

| Step | Work | Estimate |
|---|---|---|
| 1 | Value encryption: detector, FF1, streaming restore, tests | 3-4 days |
| 2 | Keying tool and keyed serving on 0.5B, exactness tests | 3-4 days |
| 3 | Attack test harness and first report on 0.5B (section 8) | 3-4 days |
| 4 | API modes, `pgw seal` commands, OpenAI-compatible path | 3-4 days |
| 5 | 7B live run, dedicated endpoint, attack report at 7B | 3-5 days, needs GPU credit |
| 6 | Docs and security page with the measured numbers | 2 days |

Steps 1-3 can run in parallel: a working prototype with a first attack report in about one week; a pilot-ready
7B version in about three weeks. Certifications (SOC 2 and similar) are outside this plan.
