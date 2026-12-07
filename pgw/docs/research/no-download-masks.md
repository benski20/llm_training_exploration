# Unreviewed design: needs a cryptographer before it ships

# No-download masks: a client that does not hold the weights (2026-12-07)

Question (owner): remove, or cut by a large factor, what a client must download, even at the price of a change
to the cryptography, while we can still say "encrypted inference" and keep a comparable level of security.

Status: a design, a numpy prototype of its mask path, and since the same day an implementation as an
experiment: portable Rust kernels (`rust/pgw-ndm`), a provider route that is off unless `PGW_BROWSER_NDM=1`,
and a browser client mode behind an explicit choice (`experiments/browser-client/NDM.md`). **Nothing is on by
default, nothing is in the SDK, and nobody outside has reviewed it.** The integrity argument in section 5 is
new and informal. Section 11 lists what a cryptographer must check first. Section 12 is the study of a client that downloads
nothing before the first message, and what of it is built. Section 8a says what was built and
measured, and where the built form deviates from sections 4 to 7; the tables of sections 0 to 7 are the
original arithmetic and are kept as written.

Marks: **M** measured here (4 shared vCPUs, no GPU, numpy reference code), **R** taken from the repository's
docs or code, **A** arithmetic from R and M figures (`experiments/no-download-masks/sizes.py` prints all of it),
**E** estimate with stated inputs.

## 0. Answer

1. **The weights can go. The bytes cannot all go.** A client that does not hold `W8` must be sent `W8 r` for
   every token position: 1.22 MB at 0.5B, 5.56 MB at 7B, before any overhead (A). After 295 positions at 0.5B
   (1174 at 7B) that alone exceeds the int8 weights. "No download" means "pay per token instead of once".
2. **Recommended: a public, hash-pinned mask hint with small slot groups** (section 4). It is pks-v3's algebra
   with two changes: the seeds of all public ring elements are a hash of the model fingerprint, so the hint is
   one public file per model; a group has 64 or 32 slots instead of 256, so the hint is 4 to 8 times smaller.
   The client downloads the hints and no weights and no embedding table.
3. **Integrity is kept without the weights, by an argument that needs review** (section 5): the pinned hint
   binds the provider to the true `W8` when it makes masks; check slots catch exact tampering; the online
   Freivalds check values come from the same machinery on the transposed weights.
4. **Round trips get worse, not better**: with no weights every linear is remote again, 96 trips per token at
   0.5B. The only safe reductions are the ones the repository already has (section 6).

| | 0.5B | 7B | mark |
|---|---|---|---|
| download today (browser client) | 637 MB | 7.6 GB | R |
| download, recommended, 64 slots per group (hints, tokenizer, small tables) | 210 MB | 698 MB | A |
| download, recommended, 32 slots per group | 119 MB | 395 MB | A |
| reply key the client uploads per group (64 / 32 slots) | 7.1 / 14.2 MB | same | A, M |
| bytes per token position, up / down, masks plus online, all linears remote (64 slots) | 2.4 / 2.8 MB | 10.0 / 12.5 MB | A |
| the same today, all linears remote, weights on the client | 0.72 / 1.22 MB | 3.33 / 5.56 MB | R |
| extra per generated token, remote LM head | 1.33 MB down | 1.33 MB down | A |
| once per session: check values (up / down) | 55 / 7 MB | 117 / 31 MB | A |
| provider work per token position for masks | 10-20 ms of one GPU | 50-110 ms of one GPU | E, section 8 |
| client work per token position for masks | 7 ms native (R, pks-v3), 20-40 ms in wasm (E) | 32 ms native (R) | |
| trips per token | 96 + 1 | 112 + 1 | R |
| tokens/s at RTT 20 ms, masks made ahead, 20/100 Mbit/s line | 0.41 | 0.24 | A |
| tokens/s today with local linears (24 / 28 trips) | 1.1 (M, `SPEED.md`) | 0.65-0.78 (A, R) | |

What the prototype proves (M): for one real decoder layer of Qwen2.5-0.5B (all four linears, 12,672 output
rows, real int8 weights), a client object that holds only public hints and its own secrets obtains `W8 r mod
2^32` for 64 slots; all 811,008 values equal the directly computed product. The same code gives the check
values `B W8` for a secret basis. Tampering cases behave as section 5 says. Everything about speed on a GPU,
about 7B, about a browser, and every security statement is arithmetic or argument, not measurement.

## 1. What exists and what blocks it

* **pks-v3** (`src/pgw/hemask/pks.py`, `rust/pgw-pks`, `/pgw/v1/maskgen`; R). The client encrypts 256 slots of
  masks as ring-LWE samples mod 2^56; the provider computes `y = W8 b`, switches to `q1` (48 bits), packs 32
  rows x 256 slots into one element of `Z[Z]/(Z^8192 + 1)` and key-switches to a fresh reply secret `t'`. The
  second half `c1` of the reply ciphertext depends only on `W8`, the public upload ring elements `a` and the
  key-switching `a`-parts `k`. It is therefore fixed, and the client stores it: the **compact hint**, 1.5 KB
  per output row, 0.47 GB at 0.5B, 2.14 GB at 7B (R). The provider sends only `c0`, 36 bits per value.
* **F13** (`research/reviews/pks-v3-adversarial-review.md`). The client builds the hint from its own copy of
  `W8` with a private `ks_seed`. The hint is client-specific, cannot be served as a file, and building it needs
  the weights. The same review shows why an unchecked provider-built hint is dangerous (selective failure).
* **pks-v4** (`pks-v4-prime-upload.md`): a provider-built hint with a cheap check. Every variant lost
  correctness, security bits or soundness. Not built.
* **Weight-free checks** (`weight-free-client-checks.md`): the online check needs `u W8` for a secret `u`, and
  something trusted must tie it to the true `W8`: the weights, a long-lived secret, or a public commitment.
  That note found no free anchor. Section 5 uses the pinned hint as the anchor, which that note did not
  consider because the hint was private then.
* **Browser client** (`experiments/browser-client/`): 637 MB at 0.5B = 272 MB of embeddings + 359 MB of int8
  weights + 9 MB of tokenizer and tables; 24 trips per token with local linears.

## 2. The floor

The client needs `W8 x` for every linear and token position; the provider may only see `x + r`. So the client
needs `W8 r`: `m` values of 32 bits per linear and slot, uniform and unknown to it until someone who holds `W8`
sends them. That is 304,128 values per position at 0.5B and 1,390,592 at 7B (A, from the public shapes).

No encoding beats it: for fewer slots than `n / 4` the products `W8 r` of independent uniform `r` carry
32 bits each about `W8` (which has 8 bits per entry). An encrypted reply adds overhead on top: pks-v3's `c0` is
36 bits per value, and a reply ciphertext's second half is 48 bits per value unless it is a cached hint.

Consequences for every option below:

* per token position, a weightless client moves at least today's online bytes **plus** the mask bytes;
* a prompt is paid in full: each prompt token costs a position;
* the only one-time object that can replace per-token bytes is the hint, and it is `6 bytes x output rows x
  slots per group`.

## 3. Options

Sizes: `sizes.py` (A). "Per position" means masks plus the online trip, all four linears remote.

### 3a. Hintless provider-assisted masks

The idea: the client sends an encryption of `r`, the provider returns complete ciphertexts of `W8 r`, and the
client keeps nothing per model.

| construction | what the provider returns per output value | provider work | fit for our shapes |
|---|---|---|---|
| coefficient packing as in Cheetah (one polynomial product per block of rows, no repacking) | the product's whole `a`-part: with degree 4096 and 896 inputs, 4 outputs per ciphertext, about 7 KB per output | one polynomial product per 4 rows | no: 6.4 MB for one 896-row linear and one slot |
| slot packing (BFV SIMD as in Iron / BOLT) | about 2 x 48 bits | one rotation key switch per matrix diagonal | no: needs a prime plaintext modulus, so `W8 r` (52 bits over the integers) needs two residues; rotations cost more than our whole reply |
| LWE-to-RLWE packing as in HintlessPIR / YPIR (Chen-Dai-Kim-Song packing, used by BumbleBee too) | 36 + 48 bits | about `log N` automorphism key switches per packed ciphertext, and automorphism keys | needed only when each output is a lone LWE ciphertext. Ours are not |
| **pks packing, `c1` sent with the reply** | 36 + 48 bits = 10.5 bytes | pks-v3's work plus one more key-switch half | **best of the four** |

Why pks packing wins: masks are independent across token positions, so a ciphertext can carry `slots` positions
on one axis and packed rows on the other, and every coefficient of the reply ring is useful. No trace and no
automorphism is needed, only a fixed coefficient placement and one key switch. The integer-versus-modulus
question does not arise: `W8` is public, the product is taken mod 2^56 with the message in the top 32 bits,
which is exact because 2^32 divides 2^56.

Cost of the hintless form: the fresh `c1` is 6 bytes per output value and slot, so 1.82 MB more per position at
0.5B and 8.3 MB at 7B (A). And `c1` is a whole ring element per block of rows however few slots are used, so
the first token of a group costs the whole group's `c1`. **A hintless reply is exactly one hint per group.**
With public seeds (3b) the same bytes are a file that is fetched once and cached. So the hintless form is
dominated as soon as a visitor uses more than one group. It has one more weakness, shown by the prototype: a
client that takes `c1` from the provider with each reply accepts masks made from other weights (section 5.1).

### 3b. The public hint

What F13 blocks: `c1 = round(sum_l A~_l k_l / P)` depends on the private `ks_seed`. What a fix needs:

1. `ks_seed` and `a_seed` public and equal for everyone: nothing-up-my-sleeve hashes of the model fingerprint,
   derived locally, never accepted from the provider (the repository has this for `a_seed` already, opt-in,
   review question Q8). In ring-LWE the `a`-part of a key-switching key is public by definition; what is lost
   is defence in depth, and many users now share one `a` (Q8's multi-user precomputation question, for both
   seeds).
2. The hint becomes one file per model. A publisher (us, or anyone with the public weights) builds it; the
   client pins its SHA-256. Fresh `t`, `t'` and noise per group stay as they are.

Why it does not help small models as it stands: the hint is 1.5 KB per output row whatever the input width,
and a row of `W8` is `n` bytes. At 0.5B most rows have `n = 896`: the hint (0.47 GB) is larger than the int8
weights (0.36 GB). It only wins where rows are wide (7B: 2.14 GB against 6.5 GB).

**What changes that: fewer slots per group.** The hint is `6 d` bytes per output row for `d` slots per group.
The price is the reply key, one ring element per module component: `4096 / d` components of 110.6 KB.

| slots per group `d` | hint, decoder, 0.5B / 7B | reply key per group | reply key per position |
|---|---|---|---|
| 256 (pks-v3) | 467 MB / 2136 MB | 1.8 MB | 0.007 MB |
| 128 | 234 / 1068 MB | 3.5 MB | 0.028 MB |
| **64** | **117 / 534 MB** | 7.1 MB | 0.11 MB |
| **32** | **58 / 267 MB** | 14.2 MB | 0.44 MB |
| 16 | 29 / 134 MB | 28.3 MB | 1.77 MB |

(A; pks-v3 sends one 1.8 MB key per linear and group, 96 of them at 0.5B. Here one key serves every linear of
a group: one upload secret and one reply secret per group. That is a change for the reviewer, section 11.)

### 3c. Embeddings and LM head

* **Embedding lookup.** Fetching one row would reveal the token. It is a private lookup, and the same linear
  machinery does it: write the table's bytes (bf16, 272 MB at 0.5B, 1.09 GB at 7B) as a square int8 matrix
  (16,896 x 16,896 at 0.5B, 33,280 at 7B); the client's input is the one-hot vector of its column, masked like
  any activation; the reply is that column, which holds the wanted row. Per position: 0.19 MB up, 0.15 MB down
  at 0.5B (A). Its hint is 6.5 MB at 64 slots. Exact: a one-hot input selects, it does not round.
* **LM head.** A masked remote linear (896 -> 151,936): 1.33 MB down per generated token, hint 58 MB at 64
  slots. Or keep the int8 head local (136 MB at 0.5B, 545 MB at 7B; R) and skip both.
* **Floor.** 0 bytes of model weights and 0 bytes of embedding table. What remains is the tokenizer and small
  tables (9 MB) and the hints. With no hint at all (hintless form) the floor is 9 MB, paid for with 1.8 MB
  more per position and weaker integrity.

### 3d. Integrity without the weights

Section 5. Short form: masks are checked before use with no weights (pinned hint + check slots); the online
check keeps today's form and gets its check values from transposed products; one informal argument carries it.

### 3e. Round trips

Section 6.

### 3f. Rejected

* **Two non-colluding servers or a dealer.** A second party that holds `r` (or makes `W8 r` in plaintext, as
  the customer mask box does for an organisation) removes all of the cryptography above. For a public page
  there is no party the visitor has reason to trust not to collude with us, and whoever runs it sees every
  mask. It would be a weaker product presented as the same one. Only acceptable as an explicit second tier.
* **Trusted hardware.** A provider-side enclave could hold the masks. That replaces a lattice assumption by
  trust in a chip vendor and its attestation chain, and by the record of side-channel breaks of such
  hardware. The owner's trust model excludes it.
* **Everything under fully homomorphic encryption.** The provider would evaluate attention and SiLU on
  ciphertexts, with no round trips. Published systems of that kind need seconds to minutes per token for
  models far smaller than 0.5B, megabytes of keys, and approximate non-linear steps, so the output would no
  longer equal the pinned int8 model bit for bit. Our split (linear steps remote, non-linear steps on the
  device) exists to avoid exactly this.

## 4. The recommended design

Call it **pks-pub** in this note. Everything not listed is pks-v3's (same moduli, noise, packing, wire widths).

**Public, per model** (derived or pinned, never taken from the provider unchecked):

* `a_seed`, `ks_seed`: SHA-256 of a domain label and the model fingerprint.
* Layout: `d` slots per group (64, or 32 for large models), module rank `4096 / d`, `8192 / d` rows per reply
  ciphertext. The upload is still one ring-LWE sample over `Z[Y]/(Y^4096 + 1)` mod 2^56 per `4096 / d`
  features; only the provider's view of it and the packing change.
* The hint `c1` of every remote linear, of the embedding matrix, and of every transposed linear; their SHA-256
  digests in the page (or in the signed model manifest for the SDK).

**Per group** (client): fresh ternary `t` and `t'`, one reply key (7.1 MB at 64 slots), then for each linear the
bodies `b` of the slots in use (7 bytes per value). A group need not be full: upload and reply are per slot in
use; only the key is per group.

**Provider**: `y = W8 b`, switch, pack, key switch with the client's key, send 36 bits per value. It holds the
switched operand of each linear (32 KB per output row: 9.7 GB at 0.5B, 44 GB at 7B, as pks-v3 does today; R).

**Client**: decrypts with the pinned hint, runs the check slots (5.1), stores the masks. Online trips are
today's: masked input up, `W8 x_hat mod 2^32` down, Freivalds check on the unmasked integers, range check.

**Once per session**: the check basis (5.2), 55 MB up and 7 MB down at 0.5B (A).

### 4.1 Security assumption

| instance | problem | parameters | core-SVP, repo model (classical / quantum) |
|---|---|---|---|
| upload | decision ring-LWE over `Z[Y]/(Y^4096 + 1)`, ternary secret, CBD(21) noise (sigma 3.24), public `a` | n 4096, log q 56 | 239 / 217 (R) |
| reply key | decision ring-LWE over `Z[Z]/(Z^8192 + 1)`, ternary secret, CBD(21) noise, public `a` | n 8192, log q 108 | 251 / 228 (R) |

These are pks-v3's instances and numbers (`pks-v3-review-packet.md` section 4; primal uSVP with the
repository's `core_svp_beta`; HE-standard 128-bit limits are log q 109 and 218). The lattice estimator has
still not been run (finding F5, open). What differs from pks-v3 and must be re-stated to a reviewer:

* **Sample counts.** One `t` now covers every linear of a group: at 64 slots, 2,832 ring samples at 0.5B and
  12,992 at 7B under one secret (pks-v3's packet: at most 1,848). The primal attack uses about 3,800 LWE
  equations, less than one ring sample, so the estimate does not move; the stated assumption does.
* **Reply key.** `4096 / d` samples under one `t'` (64 at `d = 64`; pks-v3: 16). The messages are the
  components of `t`; no key encrypts itself.
* **Public `k` and `a` shared by all users** (Q8, open): standard ring-LWE with a common reference string and
  independent secrets, plus the question whether one large precomputation on the shared `a` helps against many
  users.
* **Hint binding** (5.1) is a new claim. It rests on SHA-256 and on a counting argument, not on a new hardness
  assumption, but it has not been written as a proof.

### 4.2 What the provider sees, and what leaks

Sees: the public files; per group a reply key and bodies (pseudorandom under the assumption above); per online
trip a uniform masked vector; linear ids, slot and row counts.

Leaks, as today: prompt length and answer length (in token positions), timing, the model, the network address.
New: how many mask groups a visitor makes and when (it follows the positions the provider already counts), and
one bit when a check fails. Section 5.3 argues that this bit does not depend on the visitor's data.

### 4.3 The claim

**Encrypted inference: yes.** The provider computes on ring-LWE ciphertexts (masks, check values, lookups)
and on activations hidden by one-time masks that exist outside the device only inside those ciphertexts. It
never holds a key, a mask or a plaintext. This is the claim pks-v3 already supports; privacy is computational
(lattice assumption), as it is for every SDK client with provider-made masks today.

Wording that stays true: "Your prompt and the answer are never visible to our servers. Our GPUs compute on
encrypted data and on values hidden by one-time masks, and your device checks the results." Do not write:
provably secure, zero knowledge, end-to-end encrypted, homomorphic or FHE as product terms, or that the design
was reviewed.

## 5. Integrity without the weights

Today the client derives every check from `W8`: `u W8` for the online check, `v W8` for the self-check of
provider-made masks, and the hint itself. Without `W8` three things must be established, in this order.

### 5.1 Masks: the pinned hint binds the weights, check slots catch the rest

Decryption is `v = c0 + c1 t' mod q1` with `c1` pinned. Whatever the provider does, its reply is some `c0'`,
and the client's result is the honest result plus `c0' - c0`: **an additive error that is a function of the
provider's view only** (the bodies, the reply key, public data). Two cases:

* *Other weights.* If the provider computes `y' = W' b`, the error contains `(W' - W8) b`, which is
  pseudorandom (it contains `(W' - W8) a t`). To make the result a clean `W' r` the provider would have to
  remove that term, and the only handle on `t` is the reply key, whose use adds `c1' t'` with `c1' != c1`.
  The client adds the pinned `c1 t'`, so `(c1' - c1) t'` stays: noise in every slot of the block. A row
  difference `D` with `D A = 0 mod 2^56` would avoid it. For a uniform `A` (`n x 4096`) and entries of `D`
  below 255 in size, counting says no such `D` exists while `9 n < 56 x 4096`, that is for inputs up to about
  25,000 wide (every decoder linear of 0.5B and 7B, and the 0.5B lookup). For wider inputs (the 7B lookup
  matrix, a transposed head) solutions exist and finding one is a short-integer-solution problem that needs a
  root Hermite factor near 1.0002 (R: the same remark in `weight-free-client-checks.md` 3.2): out of reach,
  but then a computational claim. `A` is structured (ring multiplication matrices), so even the counting is
  heuristic. **M** (test
  `test_tampering_is_caught_and_the_pinned_hint_binds_the_weights`): a provider that changes one weight and
  recomputes everything consistently yields noise against the pinned hint; the same reply decrypted with the
  hint that provider would have supplied gives exactly `W' r`, with every check passing. That is why the
  hint must be pinned, and why the hintless form of 3a is weaker.
* *Exact shifts.* Adding `16 delta` to one reply value moves one mask entry by exactly `delta` (F1 of the
  pks-v3 review; **M**: reproduced). The self-check that catches this today needs `v W8`. Its weight-free
  replacement: **check slots**. The client adds 14 slots whose plaintexts are secret combinations
  `sum_u alpha_u r_u mod 2^32` of the real slots. After decryption the same combinations of the real slots'
  masks must equal the check slots' masks, for every output row. An error on a real slot with 2-adic valuation
  `t` passes one check with probability `2^-(32 - t)`: with 14 slots at most `2^-42` for `t <= 29`, and errors
  that are multiples of 2^30 push the output out of the range check's window for every input, as in today's
  40-bit argument. The check uses no weights and costs 8 ms per layer and group in numpy (M). A check set may
  cover several groups, so its overhead is 14 slots in 256 (5.8 %).

Both verdicts are reached before any activation exists, and the error does not depend on the masks' values
(the provider cannot compute a function of `r` in the clear), so a failed check tells the provider nothing
about the visitor's data. Reaction: discard the group, stop, new keys; halt after repeated failures (F3).

Residual, for the reviewer: a shift placed at a rounding boundary makes the outcome depend on the group's
noise and, by less than one unit in a budget of 2^15, on the mask value (the encoding `q1 / 2^32` is not an
integer). pks-v3 has the same property today. All secrets involved are used for one group.

### 5.2 Check values `u W8` for the online check

Section 2 of `weight-free-client-checks.md` stands: `u` must be secret and `u W8` must be tied to the true
`W8`. Its option B (a secret basis `B`, `u = c B` with fresh `c`, stored `G = B W8`) keeps today's soundness
(2^-31 per check for two basis vectors) while `B` is secret. What was missing is a way to get `G` without
`W8`:

1. The client draws `B` (2 vectors per linear, entries below 2^31 - 1) and splits it into byte digits: 8
   slots per linear. It runs pks-pub on the **transposed** linears (public hints for `W8^T`, 16 slots per
   group). Each digit product is below 2^31 in size, so the 32-bit result is the exact integer.
2. Errors are again additive and independent of the digits (5.1 with the transposed hint). The client ties
   each digit row `d` and its result `g` to verified mask pairs `(r, W8 r)`: `d . (W8 r) = g . r mod 2^32`.
   An error on `g` of valuation `t` passes one pair with probability `2^-(32 - t)`; 40 pairs give 2^-40 in the
   worst case. Pairs cost nothing: they are the masks, and using them here reveals nothing.
3. `G = B W8` over the integers, then `u = c B mod p`, `u W8 = c G mod p`, `p = 2^31 - 1`, fresh `c` per
   check. The online check is today's p31 check on the unmasked integers, before use.

**M** (`test_check_values_without_weights`, and `run_layer.py --transposed` for a whole layer): `G` equals
`B W8` exactly; a shifted digit product fails the cross-check; a flipped bit in an online reply fails the
Freivalds check.

Cost (A): once per session 55 MB up (28 MB of it the 16-slot reply key) and 7 MB down at 0.5B; 117 / 31 MB at
7B. Transposed hints: 19 MB at 0.5B, 83 MB at 7B, included in the download totals. The basis lives as long as
the session; in a page it dies with the tab.

### 5.3 What is kept and what is lost

| property | today (weights on the client) | pks-pub |
|---|---|---|
| wrong online reply | caught before use, 2^-31 per check | the same check, `u = c B`: 2^-31 per check |
| wrong mask | made on the device, or caught before use (self-check of provider-made masks, 40-bit target) | caught before use (check slots, 40-bit target; other weights give noise) |
| provider serves another model | impossible to hide: checks derive from `W8` | impossible to hide **if** the hint-binding argument holds and the pinned digests are right |
| does a verdict depend on the visitor's data? | no (F4 fix) | no, by the argument of 5.1 (to be reviewed) |
| secret that outlives one segment | none | the basis `B`, for one session: someone who reads it can pass later checks of that session |
| what the pins rest on | the model manifest's hashes | the same manifest plus hint digests; a wrong pinned hint is a wrong model |

If the binding argument fails review, two fallbacks keep the rest of the design:

* **A commitment anchor.** Publish Pedersen commitments to the rows of `W8` in a prime-order group (32 bytes
  per row: 9.7 MB at 0.5B, 44.5 MB at 7B; A). They are linear, so the client checks `G` with one
  multi-scalar multiplication per linear and session (`sum_i B_i R_i = sum_j G_j H_j`), with no opening proof.
  This adds the discrete-logarithm assumption for integrity only (a later quantum computer cannot undo a
  check that already passed) and about a second of client work per basis vector at 0.5B (E).
* **Without any anchor** (hintless form, or unpinned hints) exactly this is lost: the provider can run all of
  a session on other weights of its choice without detection. Privacy against a provider that follows the
  protocol is unchanged. A provider that does not can then choose weights whose outputs make the client behave
  differently depending on the prompt, in ways the provider sees: a range-check stop, or the answer's length.
  That is a real leak, a few bits per session, and it is why the anchor is part of the recommendation.

## 6. Round trips and bytes

With no weights on the client all four linears per layer are remote: 96 trips at 0.5B, 112 at 7B, plus one
for a remote head. Mask making and the check basis are never on the token path: they are separate requests
made ahead of time.

**Safe and argued (exists in the repository, R):**

* **Masks ahead of time.** A token's trips are today's trips. At RTT 20 ms: 0.41 tokens/s on a 20/100 line,
  0.49 on a fast line at 0.5B (A). While masks are made during the answer the 20 Mbit/s uplink binds: 0.31.
* **fused2** (`research/plans/fused2-two-trips-per-layer.md`): the norm's scalar commutes with the next
  linear, which merges `o` with `gate_up` and `down` with the next `qkv`: 49 trips at 0.5B, 57 at 7B. Its
  masks are two single products per pair, the same kind as here, on a 56-bit ring (the repository's K56
  mask path needs 3-4 K32 products per mask). It is a different pinned model. Attention and SiLU each force a
  boundary; two trips per layer is the floor while the provider computes all four linears.
* **Several tokens per pass** (speculation with fixed rows and one pass per token, SPEC 9.4a): works without
  weights; prompt lookup needs no download, the draft head 5 MB. Each row costs a position's bytes.
* **Some weights back.** The attention weights are 44 MB at 0.5B (0.8 GB at 7B): 48 trips. With `down` too
  (149 MB / 2.7 GB): 24 trips, today's schedule. A page can start with hints only and switch linears to local
  as their weights arrive in the background; both paths give the same bits.

**Bytes, argued, not built:**

* **Public high bits.** Let the client choose `r` so that the top 32 bits of each body equal a value both
  sides derive from a public per-group seed. Then only the low 24 bits are sent: 3 bytes per value instead of
  7 (0.5B: 2.4 -> 1.5 MB up per position). The provider's view has the same distribution as before (`r`
  uniform if and only if the top bits are uniform). Check slots still need full bodies.
* **A narrower ring.** The client needs `W8 x mod 2^29` (R, browser README); 3 bits less per value each way.

**Speculative, not recommended:**

* *Merging the mask reply into the online reply* (the provider keeps `c0` and adds the switched online
  product; the client decrypts `W8 x` directly; 4.5 instead of 8.5 bytes down per value). The client then
  never holds `W8 r`, so the check slots of 5.1 cannot run before use. It would need a different integrity
  mechanism, for example a second encrypted copy scaled by a secret field element, which needs a prime
  plaintext modulus and doubles the traffic it saved.
* *Letting the provider apply two linears across attention or SiLU.* The client's correction does not commute
  with either. Under a scheme with ciphertext-ciphertext products it would, which is the rejected third
  option of 3f.
* *One evaluation per token position on ciphertexts of the activations, no masks.* It is the same algebra
  (a mask is the pad of a ring-LWE sample) but puts the key switch on the token path and wastes all but one
  slot of a group per trip.

## 7. Embeddings, head, and the download in full

| file (pinned, cached) | 0.5B, 64 slots | 0.5B, 32 slots | 7B, 64 slots | 7B, 32 slots |
|---|---|---|---|---|
| decoder hints | 116.8 MB | 58.4 | 534.0 | 267.0 |
| head hint (or the int8 head: 136 / 545 MB) | 58.3 | 29.2 | 58.4 | 29.2 |
| embedding lookup hint | 6.5 | 3.2 | 12.8 | 6.4 |
| transposed hints for the check basis (16 slots) | 19.1 | 19.1 | 83.4 | 83.4 |
| tokenizer, norms, scales, biases, RoPE table | 9.0 | 9.0 | 9.0 | 9.0 |
| **total** | **210 MB** | **119 MB** | **698 MB** | **395 MB** |
| today | 637 MB | | 7.6 GB | |

(A.) A mixed page at 0.5B that keeps today's schedule (attention and `down` in the page, 24 trips plus one
for the remote head): those weights 149 MB, `gate_up` hint 45-90 MB, head hint 29-58 MB, lookup and transposed
hints 7-10 MB, tables 9 MB: **about 240-320 MB instead of 637 MB**, at close to today's speed. Most of that
saving is the embedding table.

## 8. Prototype

`pgw/experiments/no-download-masks/` (README there). Python and numpy; it imports everything that does not
depend on the layout from `pgw.hemask.pks` (primes, NTT, exact rounding, modulus switch, ModDown, hint format,
samplers, seed expander) and restates only the layout-dependent functions with `d` as a parameter. At
`d = 256` they equal pks-v3's functions bit for bit (test).

Measured on one real layer (layer 0 of Qwen2.5-0.5B, 64 slots: 50 positions + 14 check slots, one group key
for the four linears; `results/layer0_d64.json`):

| | this layer and group | per token position, all 24 layers |
|---|---|---|
| values compared with `W8 r` computed directly | 811,008, none wrong | |
| upload: bodies | 3.38 MB | 1.62 MB |
| upload: reply key | 7.08 MB (once per group, all layers) | 0.14 MB |
| reply | 3.65 MB | 1.75 MB |
| hint | 4.87 MB (once per model) | 116.8 MB for the model |
| provider, numpy on the CPU | GEMM 0.50 s, switch + pack + key switch 35.4 s | 17 s |
| client, numpy on the CPU | keys 0.58 s (once per group), encrypt 0.39 s, decrypt 0.26 s, check 0.008 s | 0.33 s |
| publisher, once per model, numpy | operand 23 s, hint 37 s | 24 min for the model |
| check values for the layer (8 digit slots; here in a 64-slot layout) | exact; 0.71 MB up, 0.27 MB down | 17.0 MB up, 6.5 MB down for the model |

The bytes per position here are higher than in section 0 because the 14 check slots sit in a single 64-slot
group (50 real slots); section 0 assumes one check set per 256 slots.

**The provider time is not representative.** The numpy reference recomputes the NTT of the whole key-switch
operand for every request (35 of its 36 seconds) and uses no native kernel. What the work is, per 64-slot
group of all 24 layers at 0.5B (A): 2.3 x 10^10 multiply-adds for the GEMM on 56-bit values, 5.0 x 10^9
modular multiply-adds for the key switch, and one pass over the operand in NTT form (17 GB at 0.5B, 80 GB at
7B). It does not depend on `d`, so per position it is `256 / d` times pks-v3's key-switch share.

GPU estimate (E, not measured): pks-v3's provider needs 74 ms of CPU per slot at 0.5B and 438 ms at 7B on
three threads with the operand cached (R). If all of that were key switch, 64-slot groups cost 4 x as much
per position: 0.3 s and 1.8 s of three CPU threads. A GPU kernel at 10^10 modular multiply-adds per second
(an assumption; the repository's GPU NTT has not been timed for this) does the key switch of one group in
0.5 s at 0.5B and 2.3 s at 7B, the GEMM in well under 0.1 s and 0.4 s: **10-20 ms per position at 0.5B,
50-110 ms at 7B**, the upper ends allowing for the operand's memory traffic. A 300-position turn is then
3-6 s of one GPU at 0.5B and 15-35 s at 7B, spent ahead of the tokens.

Client estimate: pks-v3's native client needs 7.3 ms per slot at 0.5B and 32 ms at 7B with AVX-512 IFMA (R).
The per-slot work here is the same (fewer, larger blocks). In wasm without IFMA: 20-40 ms per position at
0.5B (E), not measured; `rust/pgw-pks` uses x86 intrinsics and has no portable build for these layouts.

## 8a. Built and measured (the no-weights mode, 0.5B)

Details, commands and all figures: `experiments/browser-client/NDM.md`. Marks as above; M here is 4 shared
vCPUs, CPU only, provider and client on one machine.

**Built.** `rust/pgw-ndm`: client and provider kernels for any layout of 16 to 256 slots, no x86 intrinsics,
native and `wasm32`; every stage equals this note's numpy prototype bit for bit (test). Provider: `POST
/c/ndm/<op>` on the browser channel, same session token and budgets. Export of the hint files into the
browser manifest. The page's "No model download" mode and a native harness.

**Deviations from sections 4 to 7, each a question for the reviewer (section 11):**

* **Check values (5.2).** Not a prime basis in byte digits. The client asks for `u W8 mod 2^32` with `u`
  uniform in `Z_2^32`, as an ordinary mask request on the transposed matrix (7 rows and 14 check slots), and
  the online check is the browser core's existing ring check over `Z_2^32` with 7 vectors followed by the
  range check. Reason: the page's core has that verifier and no p31 one; the product is taken mod 2^32, so
  no exactness condition on digits is needed. The transposed request uses the 64-slot layout too (its hints
  are 76 MB at 0.5B instead of the 19 MB of a 16-slot layout).
* **Cross-check (5.2, step 2), in the other direction too.** Once check values exist for a linear, every
  later mask pair must satisfy `u . (W8 r) = (u W8) . r mod 2^32` for all 7 vectors before it is released.
* **One check set per group**: 14 check slots in every 64-slot group (50 mask rows), not one set per 256 slots.
* **Embedding lookup (3c).** Built as described, with the table's bytes in a 16,128 x 16,882 matrix (9 tokens
  per column). The reply is checked with the lookup's own check values, then every unmasked value must be a
  byte, then the wanted row is selected with a mask, not a branch. Padding rows of every reply must be zero.
* **LM head.** The service's masked head on the stream, under its own derived fingerprint, which the browser
  channel accepts only while the experiment is on.

**Measured (M).**

| | 0.5B, 64 slots |
|---|---|
| tokens against the native reference, all linears, head and lookup remote, no weights in the client | 8 of 8 equal, first logits bit-identical (native harness; and the page in headless Chromium) |
| refused before use, real pack | flipped bit in a mask reply, a check-value reply, an online reply, a lookup reply, a hint file; masks, check values and an online reply made with other weights (one entry changed by one) |
| download | 265 MB: hints 181 MB (masks) + 76 MB (check values), 7 MB of tokenizer and tables. Full mode: 637 MB |
| per token, online | 0.81 MB up, 1.90 MB down, 97 + 1 trips |
| per position, masks | 2.07 MB up, 2.72 MB down |
| check values, once per session | 69 MB up, 19 MB down |
| client, native | 88 ms per position for masks, 20 ms per token online |
| provider, one group of 50 positions, operand recomputed | 945 core-s (269 s on 4 cores): operand 97 % |
| provider, the same with the operand in memory | 0.059 ms per output row (M on 4 layers): about 28 core-s for the model (A); the operand is 64 KB per output row, 31 GB for masks and 13 GB for check values |

What is measured on the CPU: **0.57 core-seconds per position with 44 GB of operands in memory, 19
core-seconds without.** The operand per output row is 64 KB here, not the 32 KB section 4 assumed (four
key-switching residues of 4 bytes in transform form).

A GPU kernel for this layout now exists (`src/pgw/service/ndm_torch.py`, PyTorch, the same replies bit for
bit; off unless `PGW_BROWSER_NDM_DEVICE=cuda`). Measured on one L40S for the whole 0.5B model (`NDM.md`,
section 6a): **0.40 s of one GPU per position with nothing held (20 s per group of 50), 0.11 s with 23 GB of
the 28.8 GB of mask operands in device memory**, and about 0.02 s with all of them (arithmetic). The estimate
of section 8 ("10-20 ms of one GPU per position at 0.5B") is therefore about right only when the operands
are held in device memory, which one 48 GB card can nearly do at 0.5B and cannot at 7B.

## 9. Proven here versus arithmetic

| statement | status |
|---|---|
| a client without `W8` gets `W8 r mod 2^32` exactly, real 0.5B layer, 64-slot groups, one key per group | **M** |
| the same functions equal pks-v3 at 256 slots | **M** |
| layouts with 16, 32, 128 slots are exact on random weights | **M** |
| check values `B W8` without `W8`, cross-check, online Freivalds check with them | **M** (one layer; one linear in the fast test) |
| exact shift caught by check slots; other weights give noise under a pinned hint; an unpinned hint is fooled | **M** (one linear, one tampered weight) |
| noise budget holds for 0.5B rows and columns at 16-256 slots | **M** (layers 0, 11, 23) |
| sizes at 7B, download totals, bytes per position, tokens/s | **A** |
| GPU times | **M** on one L40S for the whole 0.5B model, one visitor (`NDM.md` 6a); 7B and 32B are **A** from those rates |
| wasm client in a page | **M** for one prompt (`NDM.md` section 8) |
| embedding lookup as a masked linear, remote head, whole 0.5B model end to end with no weights in the client | **M** (section 8a) |
| portable Rust kernels equal the numpy prototype; wasm build; provider route; page mode | **M** (section 8a) |
| provider CPU cost per group, operand recomputed and in memory | **M** (section 8a; in memory: on 4 layers, scaled by rows) |
| 7B and 32B: sizes, bytes, provider work | **A**, not run (`NDM.md` section 9) |
| every security statement in sections 4 and 5 | argument, not reviewed |

## 10. Staged plan

**Stage 0 (now, no review needed): nothing ships.** The experiment directory and this note.

**Stage 1: a preview behind a flag, clearly labelled, after a first cryptographer's read of sections 4-5.**

* What ports to wasm: client encryption, group key generation and decryption are NTTs of length 4096 and 8192
  modulo 24- to 31-bit primes plus byte expansion: plain 64-bit integer code, wasm SIMD optional. The check
  slots and the cross-check are dot products mod 2^32. `pgw-core-rs` already has the seed expander and
  Freivalds. The layout-generic kernels do not exist natively yet: port `nd_masks.py`'s client half to Rust
  (about 400 lines), test against this reference.
* Provider: a `maskgen` variant with the layout parameter and one key per group; the operand store for 64
  slots; nothing on the token path changes.
* Page at 0.5B: download 210 MB (64 slots) instead of 637 MB, or about 240-320 MB with today's 24 trips
  (section 7). Expected tokens/s at RTT 20 ms (A): hints only, 97 trips: 0.41 on a 20/100 line with masks made
  ahead, 0.31 while they are made during the answer; with attention and `down` weights fetched in the
  background the page reaches today's 1.1. First token of a 36-row prompt, hints only: 86 MB up, 34 s on a
  20 Mbit/s uplink, under 1 s on 1 Gbit/s (A): **on home uplinks the prompt is the cost**.
* What stage 1 may claim: encrypted inference, as today. It must say that the integrity design is under review.

**Stage 2: after review of the binding argument and the parameters.** Pinned hints as the only anchor (no
weights anywhere on the client), the per-session check basis, the embedding lookup and remote head; 7B in a
page (395-698 MB instead of 7.6 GB, but 10 / 12.5 MB per position: only for fast symmetric lines).

**Must wait for review, in any stage:** public shared `k` (Q8 for both seeds), one secret per group for all
linears, the binding claim of 5.1, the check-slot and cross-check soundness on a 2^32 ring, the session-lived
basis, public high bits, any smaller parameter set. Smaller rings (upload degree 2048, reply degree 4096)
would cut the reply key 4 x and are deliberately not proposed: they give up most of pks-v3's margin.

## 11. For the cryptographer, in order

Items 1 to 7 are the design's. Items 8 to 12 come from what was built (section 8a) and replace the parts of
5.2 that speak of a prime basis and byte digits.

1. **Hint binding (5.1).** Is "the result is the honest result plus a function of the provider's view" a
   sound way to state it? Is the counting argument for `D A != 0` enough, and what is the right statement for
   the term `(c1' - c1) t'`? Does anything change because `k` is public and shared?
2. **Check slots and cross-check on `Z_2^32`.** The 2-adic bounds, the claim that verdicts are independent of
   the masks and of all later data, and the rounding-boundary residual.
3. **One `t` and one `t'` per group for all linears**; sample counts; 64 key-switch components.
4. **Common public seeds for all users** (Q8 extended to `ks_seed`).
5. **Session-lived basis `B`** and the reaction to failures (one failure ends the session).
6. **Transposed products**: noise by column norms (0.5B layers pass with margin, M; the head's columns were
   marginal in `weight-free-client-checks.md`), digits and exactness.
7. The lattice estimator run that F5 still asks for, with the new sample counts.
8. **Check values as built.** `u` uniform in `Z_2^32`, `u W8 mod 2^32` from a mask request on the transposed
   matrix, checked by 14 check slots against the pinned transposed hint; then the online ring check over
   `Z_2^32` with 7 such vectors and the range check. Is the 2-adic soundness of that online check (errors
   that are multiples of high powers of two pass the ring check and must be caught by the range check)
   acceptable, as it is argued for the full mode, when `u` now comes from the provider's computation?
9. **The cross-check `u . (W8 r) = (u W8) . r`** on every mask pair: what it adds beyond the check slots, and
   whether using the session's `u` there leaks about `u` through accept/reject (the verdict is one bit per
   group, and a failure ends the session).
10. **The lookup.** A masked one-hot row hides the token id only through the mask; the reply's check uses
    check values that live for the session; the range check (every value a byte) and the zero padding rows.
    Timing: the client's work is independent of the id by construction; the provider's is a fixed product.
11. **One layout for everything** (64 slots; check-value requests fill 21), and 14 check slots in every group.
12. **The masked-head fingerprint on the browser stream**: the head is served under a fingerprint derived from
    the model's; the page takes it from the manifest it pinned.

## 12. A client that downloads nothing before the first message (design study, 2026-12-07)

**Unreviewed design: needs a cryptographer before it ships.** Everything in this section is off by default
(the page takes it only with `?hints=demand`; the route accepts short bodies only when a request asks for
them); the file-based mode of section 8a is unchanged and uses the same manifest.

Question (owner): the mode of section 8a downloads 265 MB of public hint files (181 MB for the mask hints,
76 MB for the hints of the check values, 7 MB of small files) before the first token at 0.5B. Can the client
download nothing beyond the page (code and tokenizer, about 7 MB), with the same security argument?

Answer in three sentences. **The blocking download can go to zero and that is built** (12.6): the page is
ready after the tokenizer and the small tables, and fetches hint parts, check values and masks when a message
needs them, each verified against the pinned hashes before use. **The hint bytes themselves cannot be removed
inside this scheme** (12.1): the first message still moves them, because every position passes through every
matrix; what was a 258 MB wait before the page opens becomes part of the first message's wait. Removing them
needs either a smaller layout (32 slots: hints halve, keys double, 12.2) or a different trust model (12.5),
and both are decisions for the owner.

Marks as in the rest of the note. All tables in 12.4 are **A** (`experiments/browser-client/speed/ndm_sizes.py`,
key `downloadless_ARITHMETIC_prompt_of_20_positions`); the measured figures are in 12.6 and in
`experiments/browser-client/NDM.md` section 12.

### 12.1 The hint `c1`: what it is, and how far it shrinks

The hint of a matrix is the `c1` half of the reply ciphertexts: 48 bits (`q1`, two 24-bit primes) for every
(output row, slot), that is `6 d` bytes per output row in a layout of `d` slots. It is a deterministic public
function of the weights and the public seeds; that is what makes it pinnable (5.1) and what makes it large.

* **Derive it from a seed: no.** In the upload direction `a` is derived from a seed because it is uniform and
  independent of everything. `c1` is the image of `W8` under a public linear map (it contains `W8 a`); a
  client that could expand it from a short seed would hold a short description of that image, which
  determines the matrices that matter by the counting of 5.1. The 6 bytes per row and slot are information
  about the weights that the client's decryption needs.
* **Send only the slots a group uses: no, as built.** Decryption multiplies `c1` by `t'` in the reply ring;
  every coefficient of the product depends on all coefficients of `c1` in that block. A group that carries 23
  rows instead of 50 needs the same hint.
* **Fewer bits per value.** Dropping the low `b` bits of `c1` adds an error `e_b t'` with `|e_b| < 2^(b-1)` to
  the decryption. With the repository's noise rule (the Hoeffding bound with tail parameter 24 that `pgw-ndm`'s
  parameter check uses) the term "ModDown of `c1` times `t'`" is 2^10.08 today against a budget of 2^14.98,
  and the whole sum leaves room for about 3 bits. **A**: 45 bits instead of 48 still passes the rule; the
  room is the same at 64, 32 and 16 slots, because the term does not depend on the layout. That is 6 % of the hint (258 MB to 242 MB at 0.5B). Only with a weaker
  rule (a failure probability of 2^-60 instead of the repository's bound) could 5 to 6 bits go (12 %); that
  lowers today's margin and stays off. Not built: 6 % does not
  pay for a second hint format.
* **Bit-packing and compression: nothing.** The values are residues modulo `q1` that look uniform, and the
  files are already packed to 6 bytes per value.
* **Fewer slots.** The hint is proportional to `d`: 258 MB at 64 slots, 132 MB at 32, 66 MB at 16 (0.5B, both
  hint families). The reply key is `rank x 110,592` bytes with `rank = 4096 / d`: 7.1 MB, 14.2 MB, 28.3 MB
  per group; a group carries `d - 14` rows: 50, 18, 2. At 16 slots a group is useless; at 32 slots a prompt of
  20 positions needs two groups (rows C1 and C2 of 12.4).

### 12.2 Check slots and the size of a group

* **14 check slots.** They cost 14 of 64 slots of upload in every request and are the reason a 32-slot group
  carries 18 rows. 5.1 gives `2^-(32 - t)` per slot for an error of 2-adic valuation `t`, 2^-42 with 14
  slots for `t <= 29`, and hands multiples of 2^30 to the range check. With 11 slots the same bound holds for
  `t <= 28` (2^-44), **if** the range check is credited with every multiple of 2^29, not 2^30. For the forward
  matrices the window argument should give that (the ring `K32A12C27` caps values at 27 bits), but nobody
  has written that argument down for 2^29; for the
  transposed requests that make the check values there is no range check to credit, so they keep 14. Row B1:
  3 to 5 % of the per-token bytes. **Not switched on**: it moves a boundary of the soundness argument that
  the reviewer has not seen (section 11, item 2), for a small gain.
* **A schedule of group sizes.** The upload of a request is proportional to the rows it carries; the reply and
  the provider's operand pass are not (the reply always has `pack` output rows per ciphertext, the operand
  pass is per matrix). So the first group should carry the prompt's rows plus a few (built: `ahead`, default
  8) and later groups should be whole. A smaller first group saves upload only: row A1 against A0, 189 MB to
  147 MB up at 0.5B.
* **The 7.1 MB key.** One reply key per group, whatever the group carries. It is the reason many small groups
  are worse than one: a group per generated token would cost 7.1 MB per token for the key alone. The schedule
  above sends one key before the first token and one per 50 positions after it.

### 12.3 Bodies and check values

* **Short bodies (built).** A body is 7 bytes: a value mod 2^56 whose top 32 bits carry the message
  `pad + e + 2^24 r`. For a mask row the client does not need a particular `r`, only a uniform one that it
  knows. It therefore takes `r := -hi32(pad + e)`: the body's top 32 bits are zero and only the low 3 bytes
  go out. The provider restores the 7-byte value by zero extension and computes exactly what it computes
  today. What the provider sees: before, `(a, a t + e + 2^24 r)` with uniform `r`, which is uniform; now, the
  low 24 bits of `a t + e`. That is a strict part of the same samples of the same secret: nothing it could
  not compute from a view it is already allowed to have (take the old body, drop the top bits, with `r`
  uniform and independent the dropped bits were uniform). `r` is uniform because `pad = a t` is, under the
  same assumption as before. The check slots keep 7-byte bodies: their plaintexts are fixed combinations of
  the real slots' values, not free. Saving: 4/7 of the upload of the real slots (rows A2: 2.72 to 1.92 MB up
  per generated token at 0.5B). Exactness and the refusals are tested against the Rust kernels
  (`short_bodies_are_exact_and_checked`, `test_short_bodies_give_the_same_exact_masks_with_3_bytes_per_value`,
  `test_a_tampered_reply_to_short_bodies_is_refused`).
  For the reviewer: (a) is "the provider's view is a function of its old view" the right statement when the
  check slots of the same request still carry full bodies whose plaintexts are combinations of the now
  derived `r`? The check plaintexts are `sum alpha_u r_u` with secret uniform `alpha`, and the check bodies
  are hidden by their own pads; (b) the high bits of `pad + e` now decide `r`: any bias of `hi32(a t + e)` is
  a bias of the masks.
* **Check values (76 MB of hints, 77 MB up and 19 MB down before the first token).** They are `u W8` for 7
  secret vectors `u` per matrix, made by mask requests on the transposed matrices and verified by 14 check
  slots against the transposed hints. Alternatives:
  - *Verify them against mask pairs instead of check slots* (row B2). A verified mask pair `(r, W8 r)` gives
    the test `u . (W8 r) = (u W8) . r`; with 40 pairs a wrong check value passes with at most 2^-40 per
    2-adic level, as in 5.2. The transposed requests then carry 7 slots, not 21, and the transposed hint is
    still needed to decrypt. Upload 63 to 17 MB; but 40 pairs are 40 mask rows before the first check value is
    trusted, more than a short prompt needs, so download rises (362 to 405 MB). Not built.
  - *A 32-slot layout for the transposed requests only* (row B3): they use 21 slots, so a 32-slot layout
    halves their hints (76 to 38 MB) for a doubled key on those requests. Needs a second layout in the
    manifest and in the provider's operand store. Not built.
  - *No check values: check slots on the online products.* The online product is on masked activations, not
    on values the client is free to choose; a check slot there would have to be an extra activation row
    through the same matrix with a known answer, which is what a mask pair is. This is the cross-check the
    design already has; it does not replace `u W8` without spending one mask row per check.
  - *Fetch them later.* They are needed before the first online reply is used; they cannot move behind the
    first token. Built: they are made when the first message is sent, not when the page opens.

### 12.4 The options in numbers (A, nothing here is measured)

Prompt of 20 positions. "Blocking": bytes before the page accepts a prompt, beyond the page itself (code,
tokenizer, small tables: about 7 MB at 0.5B). "First token": everything moved between sending the prompt and
the first token, hint parts included. Three numbers in a cell are 0.5B / 7B / 32B, in MB.

| Option | Blocking | First token up | First token down | Per generated token up / down | Provider work | Integrity |
|---|---|---|---|---|---|---|
| A0 today (8a) | 258 / 939 / 2934 | 189 / 703 / 2202 | 439 / 1590 / 4970 | 2.72 / 4.61, 11.36 / 15.41, 36.37 / 47.30 | as measured in NDM.md 6 | 5.1 kept |
| A1 on demand, rows as needed (**built**) | 0 | 147 / 521 / 1615 | 362 / 1364 / 4303 | as A0 | same per group; nothing for visitors who never send a message | 5.1 kept: every hint part against its pinned SHA-256 |
| A2 = A1 + short bodies (**built**) | 0 | 118 / 408 / 1256 | as A1 | 1.92 / 4.61, 7.90 / 15.41, 25.19 / 47.30 | + one zero extension per request | 5.1 kept; 12.3 for the reviewer |
| A3 = A2 + 8 rows ahead (**built, the page's default with `?hints=demand`**) | 0 | 122 / 428 / 1323 | 379 / 1420 / 4478 | as A2 | as A2 | as A2 |
| B1 = A2 + 11 check slots forward | 0 | 113 / 389 / 1197 | 356 / 1342 / 4238 | 1.82 / 4.45, 7.45 / 14.89, 23.76 / 45.72 | slightly less | kept only if the range check is credited from 2^29 (12.2): off |
| B2 = A2 + check values against 40 mask pairs | 0 | 83 / 305 / 949 | 405 / 1464 / 4576 | as A2 | fewer transposed slots, more mask rows | 2^-40 instead of 2^-42 on check values: off |
| B3 = A2 + 32-slot layout for check values | 0 | 125 / 415 / 1263 | 327 / 1197 / 3767 | as A2 | a second operand layout | kept |
| B4 = A2 + `c1` at 45 bits | 0 | as A2 | 346 / 1305 / 4120 | as A2 | none | kept; uses the noise rule's last 3 bits |
| C1 = A2 with 32 slots everywhere | 0 | 165 / 521 / 1558 | 270 / 994 / 3142 | 3.26 / 5.74, 11.56 / 18.94, 35.58 / 58.15 | twice the groups | kept |
| C2 = B1 + B2 + B4 at 32 slots | 0 | 123 / 382 / 1134 | 291 / 1022 / 3192 | 2.80 / 5.19, 9.91 / 17.14, 30.49 / 52.61 | twice the groups | as B1 and B2: off |
| D two operators that do not collude | 0 | 16 / 69 / 223 | 58 / 254 / 831 | 0.80 / 3.78, 3.46 / 12.63, 11.18 / 38.77 | no encrypted mask work at all | **5.1 lost**, other trust model (12.5) |

Reading: inside the scheme, the first message costs 0.3 to 0.4 GB down at 0.5B and 3 to 4.5 GB at 32B whatever
is switched on, because the hints are 258 MB / 939 MB / 2.9 GB and every option keeps at least half of them.
Only D removes them.

### 12.5 Constructions with a different claim (not built)

* **Two operators that do not collude (a dealer).** A second operator holds the weights, draws `r`, computes
  `W8 r` in the clear and sends the pair to the client over a channel the first operator cannot read; the
  first operator sees only masked activations, as today. No hints, no reply keys, no check slots; the bytes of
  row D. The claim changes from "the provider learns nothing under ring-LWE" to "neither operator alone
  learns the prompt; together they learn everything". Integrity changes too: a dealer that sends a wrong
  pair cannot be caught by a pinned hash, only by check values from a party the client trusts for integrity.
  **The pinned-hash binding of 5.1 is lost.** If both operators are the same company the statement is
  organisational, not cryptographic, and must be worded that way.
* **Protected hardware as the dealer.** The dealer runs inside an attested environment at the same provider.
  The claim becomes "encrypted in transit, processed inside hardware whose vendor and attestation the client
  trusts". Bytes as row D. This is a different product from the one this repository argues for.
* **The visitor's own second device as the dealer.** A desktop or phone that holds the weights makes masks for
  the browser. Keeps today's claim completely (the dealer is the client) and removes hints and encrypted mask
  work, but it is not a client without the weights; it moves the download to another device of the same
  person.
* **Correlated randomness from short seeds (pseudorandom correlation generators).** Constructions that expand
  short seeds into pairs `(r, W r)`-like correlations exist for fixed public correlations under
  learning-parity-with-noise assumptions. Here the correlation depends on the provider's secret `W8`, the
  expansion would cost the client work proportional to the matrix sizes, and we know no construction with a
  pinned binding of the weights. A research direction, a different assumption, no numbers.
* **Truncating the ring to lower the per-position floor.** Sending 28 or 29 bits instead of 32 per masked
  value would cut the online bytes by about 10 %. It does not work: the 2-adic soundness of the check values
  and check slots needs the full 2^32 ring (an error of valuation `t` passes with 2^-(32 - t); a 2^28 ring
  leaves 2^-(28 - t)) and the range check's window is tied to 2^32. Rejected.

### 12.6 Built and measured

Built (code: `rust/pgw-ndm` `request_short`, `pgw.service.ndm_provider.expand_short_bodies`, the `short`
header of `POST /c/ndm/masks`, `web/ndm.js` `masksFor` and `part`, `web/client.js` `hintPart` and
`planDemand`; interface and commands in `experiments/browser-client/NDM.md` section 12):

* The page with `?hints=demand` is ready after the tokenizer and the small tables. It has then fetched no
  hint byte and sent nothing to the mask service.
* When the first message is sent: the hint part of each matrix by an HTTP Range request on the same hint
  files the file-based mode uses (same manifest, same pinned SHA-256 per matrix; checked by the page and
  again by the module before use; a part that does not match is not used and the session stops); the check
  values; one group with the prompt's rows plus `ahead`, short bodies.
* During generation: whole groups, asked for ahead of use and bounded by what the turn can still consume.
* Hint parts can be kept in the browser's Cache storage (`warm=1`); nothing depends on it.

Measured (**M**, 0.5B, CPU provider on 4 shared vCPUs, native harness, prompt of 15 positions, 8 tokens,
`ahead` 8; the page in headless Chromium is in NDM.md section 12):

| | file-based (8a) | on demand |
|---|---|---|
| Model-derived bytes before the client accepts a prompt | 257.7 MB | 0 |
| Small files (tokenizer excluded) | 2.1 MB | 2.1 MB |
| Up, prompt sent to first token | 184.7 MB (key 14.2, masks 89.2 for a whole group of 50, check values 69.4, lookup 1.0, compute channel 10.9) | 114.9 MB (key 14.2, masks 32.6, check values 56.2, lookup 1.0, compute channel 10.9) |
| Down, prompt sent to first token | 174.7 MB after the 257.7 MB above: 432.4 MB in all (masks 136.0, check values 18.8, lookup 1.0, compute channel 18.9) | 363.3 MB (hint parts 257.8, masks 66.9, check values 18.8, lookup 1.0, compute channel 18.9) |
| A whole group of 50 during generation, up / down per position | 1.93 / 2.72 MB (with 50 lookup rows) | 1.05 / 2.63 MB (short bodies; lookup rows not in this group) |
| Compute channel per generated token, up / down | 0.81 / 1.90 MB | 0.81 / 1.90 MB |
| Tokens equal the native reference; first logits bit-identical | yes | yes |

The page in headless Chromium (**M**, `tools/run_thin.js --provider URL --ondemand`, 10 of 10 checks): ready
0.8 s after sign-up with 7,389,499 bytes fetched (tokenizer, small tables, head scales), no hint request and
no request to the mask service; then, for the same prompt, 114.9 MB up and 363.3 MB down to the first token
(207 Range requests for 257.75 MB of hint parts), tokens and first logits equal to the native reference. The
first token came 544 s after sending, because this CPU provider recomputes its operands (NDM.md section 6);
the file-based page spends the same time before it is ready. The file-based page still passes its 9 checks.

The ten refusals (the eight of 8a in on-demand mode, plus a hint part with one wrong bit and a wrong bit in
the reply to a short-body request) all stop before anything of the reply is used.

What the measurement says plainly: the bytes to the first token are those of row A3. The gain is where they
fall (nothing before the page opens, nothing at all for a visitor who does not send a message) and 4/7 of the
mask upload; the hint bytes are moved, not removed.

### 12.7 Recommendation and what only the owner can decide

Recommended and built: A3 (on demand, short bodies, 8 rows ahead), off by default until the reviewer has
answered section 11 and the two questions of 12.3.

For the owner:

1. Is "nothing before the page accepts a prompt, about 0.36 GB during the first message at 0.5B" the goal, or
   must the first message itself be small? If the second, nothing inside this scheme reaches it at 7B or 32B
   (1.4 GB and 4.3 GB); the choice is then the trust model of 12.5.
2. The 32-slot layout (C1): 92 MB less on the first message at 0.5B, 20 to 25 % more per generated token,
   twice the keys. A layout is an export setting; it changes every hint file.
3. Whether B1, B2 and B4 go to the cryptographer together with the items of section 11. Each moves a bound.
4. Whether the wording "nothing is downloaded" may be used. It is accurate for "before you send a message"
   only; the page says so.

## References

Chen, Dai, Kim, Song: Efficient homomorphic conversion between (ring) LWE ciphertexts (ACNS 2021). Henzinger,
Hong, Corrigan-Gibbs, Meiklejohn, Vaikuntanathan: SimplePIR (USENIX Security 2023). Li, Micciancio, Schultz,
Sorrell: Hintless single-server private information retrieval (CRYPTO 2024). Menon, Wu: YPIR (USENIX
Security 2024). Huang, Lu, Hong, Ding: Cheetah (USENIX Security 2022). Hao et al.: Iron (NeurIPS 2022). Pang et
al.: BOLT (IEEE S&P 2024). Lu et al.: BumbleBee (NDSS 2025). Freivalds: Probabilistic machines can use less
running time (1977). Cited from memory for orientation; the sizes in this note are derived from our own
parameters, not taken from these papers.
