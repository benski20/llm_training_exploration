# Unreviewed design: needs a cryptographer before it ships

# No-download masks: a client that does not hold the weights (2026-12-07)

Question (owner): remove, or cut by a large factor, what a client must download, even at the price of a change
to the cryptography, while we can still say "encrypted inference" and keep a comparable level of security.

Status: a design, a numpy prototype of its mask path, and since the same day an implementation as an
experiment: portable Rust kernels (`rust/pgw-ndm`), a provider route that is off unless `PGW_BROWSER_NDM=1`,
and a browser client mode behind an explicit choice (`experiments/browser-client/NDM.md`). **Nothing is on by
default, nothing is in the SDK, and nobody outside has reviewed it.** The integrity argument in section 5 is
new and informal. Section 11 lists what a cryptographer must check first. Section 8a says what was built and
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

## References

Chen, Dai, Kim, Song: Efficient homomorphic conversion between (ring) LWE ciphertexts (ACNS 2021). Henzinger,
Hong, Corrigan-Gibbs, Meiklejohn, Vaikuntanathan: SimplePIR (USENIX Security 2023). Li, Micciancio, Schultz,
Sorrell: Hintless single-server private information retrieval (CRYPTO 2024). Menon, Wu: YPIR (USENIX
Security 2024). Huang, Lu, Hong, Ding: Cheetah (USENIX Security 2022). Hao et al.: Iron (NeurIPS 2022). Pang et
al.: BOLT (IEEE S&P 2024). Lu et al.: BumbleBee (NDSS 2025). Freivalds: Probabilistic machines can use less
running time (1977). Cited from memory for orientation; the sizes in this note are derived from our own
parameters, not taken from these papers.
