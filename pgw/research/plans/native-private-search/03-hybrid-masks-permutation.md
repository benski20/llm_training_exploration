# 03: hybrids of additive masks with provider-side nonlinearities on a permuted view

Date: 2026-12-01. Scope: BRIEF.md angle 3. Keep additive masks for the linear layers, let the provider apply the
nonlinearities on a transformed (permuted, padded, scaled) but unmasked view, bound the leakage, and remove or
overlap the per-layer client trips. No code was changed and nothing was run on a model. The numbers are arithmetic
on the repo's own measurements (`docs/sdk/wan.md`, `research/plans/fewer-round-trips.md`,
`research/plans/fused2-two-trips-per-layer.md`); the model is `tok/s = 1 / (trips x RTT + bytes / bandwidth + CPU)`.

Setting for every number: Qwen2.5-7B (L = 28, d = 3584, I = 18944, qkv output 4608, vocab 152k), RTT 26 ms,
20 Mbit/s up (2.5 MB/s). The brief gives no downlink figure; **100 Mbit/s down is my assumption**.

Marks: **[repo]** taken from this repo's docs, **[calc]** computed here from shapes, **[est]** my estimate,
**[lit]** read in a paper or its abstract, **[mem]** cited from memory, link not re-checked.

## 0. Verdict

1. **The permutation hybrid does not remove a single trip in this setting.** With public weights and one provider,
   the only party that can apply a secret permutation to a masked vector is the client, which must be online to do
   it. The client already sees the plaintext at that moment and can apply SiLU or softmax itself in microseconds,
   leak-free. Permutation hybrids pay off only when both parties are barred from the plaintext (a private model),
   which is not our case.
2. **Removing the client from a nonlinearity is a non-interactive opening, and that is BROKEN in general**
   (section 2, the residual-function lemma). If the provider can turn its own masked value `x + r` plus stored
   material into any unmasked `F(x)`, it can also compute `F(x + delta)` for every `delta` of its choice. For a
   permuted view, a sorted multiset, attention scores or a sign pattern, that recovers `x` exactly. The only escape
   is material that authenticates each possible input value, which is garbling (objection 7) with its GB-per-token
   size.
3. **So the leaky middle is empty.** With the client online a leak buys nothing. With the client offline every
   leak short of garbling collapses to full plaintext. I found no leakage level between "zero" and "everything"
   that lowers the trip count for a stock sequential model.
4. **Minimum trips per token under zero leakage, stock Qwen2.5-7B:** 56 with a thin client (57 as shipped, with
   layer-0 qkv remote), 28 if the client holds 2.4-2.7 GB of weights and does 36-42 % of the multiply-adds, 0 if it
   runs the model. Each step down in trips is paid in client compute; there is no free step.
5. **At 20 Mbit/s up, bytes bind before trips do.** The thin client must upload 831,488 ring elements per token
   (2.9 MB at the 3.5-byte floor, 4.2 MB with fused2 K40). That caps decode at **0.6-0.86 tok/s whatever the trip
   count, pipelining or draft acceptance**. 50 tok/s allows 50 KB of upload per token, about 3 residual-width
   vectors, so no design in which the client sends one masked vector per layer can reach it.
6. Nothing in this angle is worth a prototype as a path to 50 tok/s. The one useful by-product is the lemma: it is
   a quick test that kills most "let the provider see a transformed view" proposals before any engineering.

## 1. Baseline: where the 57 trips and the bytes go

Per layer, one decode row [repo for sizes at K32, calc for totals]:

| linear | input up | output down | multiply-adds | share of MACs |
|---|---|---|---|---|
| qkv | d = 14 KB | 4608 = 18 KB | 16.5 M | 7 % |
| o | d = 14 KB | d = 14 KB | 12.8 M | 6 % |
| gate_up | d = 14 KB | 2I = 152 KB | 135.8 M | 58 % |
| down | I = 76 KB | d = 14 KB | 67.9 M | 29 % |
| layer total | 118 KB | 198 KB | 233 M | |

Per token: 831,488 elements up and 1,390,592 down, plus the 152k-logit head reply (0.6 MB).

| ring | bytes per element | up per token | down per token |
|---|---|---|---|
| K28 (the smallest that holds a 12-bit activation times int8 weights; not shipped) | 3.5 | 2.9 MB | 5.5 MB |
| K32 (standard schedule, 113 trips) | 4 | 3.3 MB | 6.2 MB |
| K40 (fused2, 57 trips) | 5 | 4.2 MB | 7.6 MB |
| K56 (fused2 at reference quality) | 7 | 5.8 MB | 10.3 MB |

Where the bytes go: the `down` input is 64 % of the upload and the `gate_up` reply is 76 % of the download. Both
are forced as long as the provider runs the MLP linears: the client needs `gate` and `up` to compute
`silu(gate) * up`, and the provider needs that product to run `down`.

Why the upload cannot shrink inside the additive-mask class. The provider's next input must be `a + s` with `s`
uniform in the ring, so the message carries K bits per element and is incompressible. Two escapes were checked:

* Send only the low A = 12 bits and let the provider zero-extend. The effective mask is then `s_lo - 2^A c` with
  `c` the data-dependent carry vector, and the client needs `W c` to unmask. That is a local GEMV with the weights
  on the client (same cost class as running `down` locally), or `c` goes to the provider, which leaks a comparison
  bit per element against a known uniform threshold. That is a noisy copy of the activation vector, enough for
  candidate matching (section 3.2): BROKEN.
* Let the provider derive its own input from its state (no upload at all). Secure, but the mask is then
  data-dependent and the client must compute `W s` itself. Same GEMV.

So per linear the choice is: upload `n x K` bits, or the client does that linear's product. This is exact, not a
heuristic.

The 57 fused2 trips are: layer-0 qkv, then per layer one stop for softmax and one for SiLU. RMSNorm is already not
a stop: fused2 moves the `1/rms` scalar to the client side of the next reply, with no leak. "A scalar the client
sends once" therefore saves nothing further. Revealing the norms to the provider would add a 57-scalar fingerprint
per token and save no trip.

Today at 26 ms / 20 Mbit/s [calc]: fused2 K40 is 57 x 26 ms = 1.49 s of RTT, 1.66 s of upload, 0.6 s of download,
about 0.15 s of client CPU [repo: 0.71 ms masking per trip plus 94 ms fixed]: **0.25 tok/s**. The standard
schedule (113 trips, K32) gives 0.20 tok/s.

## 2. The residual-function lemma (the main result)

**Setting.** The provider holds `x_hat = x + r` (it computed it itself, from a linear layer on masked data). The
client is offline for this step. The provider also holds stored material `M`, made earlier, which may depend on
`r` and on client secrets but not on `x`. The step is any deterministic computation `g(x_hat, M)` whose result the
provider reads in the clear, with intended value `F(x)`.

**Lemma.** Unless `M` binds the provider to the one value `x_hat` it actually holds, the provider learns the whole
function `delta -> F(x + delta)`, not just `F(x)`. Proof: `g(x_hat + delta, M)` is a computation the provider can
run locally; by correctness it equals `F(x + delta)`. No deviation from the protocol on the wire is needed, so
this is within honest-but-curious.

**Corollaries.**

* `F` = a secret permutation of `x`: `delta = e_i` shows where coordinate `i` lands. `n` evaluations (or one, with
  `delta_i = i x B` for a large `B`) give the permutation, hence `x` in order.
* `F` = the sorted multiset (even an ideal one with no permutation to find): `delta_i = i x B` separates the
  coordinates, and the sorted output reads `x_i` off directly.
* `F` = sign pattern, comparison bits, or ReLU after a secret positive scaling: binary search on `delta_i` gives
  every `x_i`.
* `F` = attention scores `q . k_j`: shifting `q` by `e_i` returns every `k_j` coordinate; shifting `k_j` returns
  `q`. Opening scores equals opening `q` and all keys. Since `W_qkv` has full column rank (4608 x 3584), that
  equals opening the residual stream. Total break.
* Only functions with a large period survive (`x mod 2` leaks only `x mod 2`), and those are useless for a
  nonlinearity.

**What "binds" means, and what it costs.** The material must be usable only at the held value. Hardware-free
one-time programs do not exist (Goldwasser, Kalai, Rothblum 2008 [mem]), so the binding must come from labels:
the provider holds a secret-keyed tag on each value and the material is a table encrypted under tags. Since the
client does not know `x` when it makes the material, the table needs an entry per possible value:
`2^K` per element directly (one-time truth table), or bit-level labels, which is garbling with arithmetic labels.
That is objection 7 of the brief. The lemma shows that objection 7 is the *only* door, not one of several.

**What I could not close (OPEN).** The lemma does not prove that garbling must be large. A proof that
non-interactive evaluation of SiLU or softmax over additive masks needs material of size
`omega(n polylog)` would be a real lower bound; known results cover only perfect security and general functions
(Ishai et al. 2013; Hiwatashi and Nuida 2023). Functional encryption or obfuscation would sidestep the lemma in
theory; neither is practical.

## 3. The one-time permutation hybrid

### 3.1 Construction, transposed to one provider with public weights

PermLLM (Zheng et al. 2024) is the template: linear layers on additive shares, nonlinearities on a randomly
permuted plaintext seen by one party, and a secret-shared shuffle (Chase, Ghosh, Poburinnaya 2020) to get in and
out of the permuted view. In PermLLM the *user* sees the permuted plaintext, the model owner holds the permutation,
and a third helper deals the shuffle correlations [lit].

Transposed here, for the MLP of one layer:

1. The provider holds `g_hat = g + r` (gate, I values). `up` stays masked: `silu(g_i) * u_hat_i` is linear in the
   masked `u_hat` once `silu(g_i)` is public to the provider, so only `g` needs opening. This halves the leak
   against a naive design that opens both branches.
2. Permute-and-open: the provider must obtain `pi(g)` (optionally with decoys) without learning `pi`.
3. The provider computes `silu` elementwise on the permuted values and multiplies into the equally permuted
   `u_hat`.
4. Un-permute to a masked vector in the original order for `down`.

Sign and scale tricks do not apply. SiLU is neither odd nor homogeneous, so no random sign or scale commutes with
it. ReLU would allow a positive scale, but a per-vector scale leaves the normalised multiset intact and per-element
scales are objection 5.

### 3.2 Exact leakage if the provider sees the permuted vector

The provider learns the multiset of the I = 18,944 gate pre-activations, per layer and per token, at full fixed
point precision (22-41 bit integers [repo, fused2 section 3]). Equivalently: the sorted vector and every symmetric
statistic (norm, moments, histogram, sparsity).

This is **BROKEN, not merely leaky**, by the vocabulary-matching attack of Thomas et al. (ICML 2025), which was
built against exactly PermLLM, STIP and Centaur [lit]:

* Sort the observed vector. Sorting cancels the permutation.
* For position `t`, with the prefix already recovered, run each of the 152k vocabulary tokens through the public
  model up to that layer, sort, compare. Our reference model is public and bit-exact, so the true token matches
  with distance zero and no other candidate does (two tokens would have to agree on 18,944 sorted integers).
* Cost [est]: 152k partial forward passes per position. At layer 1 that is about 5,400 full-model token
  evaluations, seconds on one GPU. Prompt and generated tokens are both recovered, in order.

One revealed vector per token at one layer is enough. Sub-sampling does not help (every revealed value still has
to match). The PermLLM argument "there are `n!` permutations" bounds the wrong quantity.

### 3.3 Can padding, decoys or noise make the multiset provably uninformative?

* **Decoys at full precision: no.** The attacker tests containment of the candidate's multiset in the observed
  one. To let wrong candidates pass, the decoys must contain their values, for all 152k candidates and all
  prefixes.
* **Coarsen, then pad to a public envelope: yes in principle.** Quantise `g` to A bits before opening (a new
  pinned reference model, as fused2 was) and pad the histogram so that every bin `v` holds exactly a public count
  `H*(v)`. The provider's view is then a fixed public multiset in random order: simulatable from nothing, zero
  leakage. Costs:
  * Worst-case envelope `H*(v) = n` for every bin: `n x 2^A` elements, 77.6 M per MLP vector at A = 12 [calc].
    This is a one-time truth table in disguise.
  * A statistical envelope (expected count plus a few standard deviations) is about 3-5x `n` if activations were
    i.i.d. from a known law [est]. Real histograms depend on the prompt, so overflow is a data-dependent event,
    and its handling (abort, or reveal) is itself a leak. No proof exists that a model respects any envelope on
    all inputs. Mark: OPEN at best, and it needs a padder who knows the data, i.e. the client or a garbled
    circuit.
* **Differential privacy on the multiset: formally fine, practically vacuous.** Noisy decoy counts per bin give
  epsilon-DP for a change of *one coordinate*. Changing one prompt token changes all I coordinates of every later
  vector, so the L1 sensitivity of one histogram is 2I. Token-level epsilon = 1 for a single vector then needs
  about `2^A x 2I x ln(1/delta) / epsilon` = 4.3 x 10^9 decoys [calc], before composing over 56 vectors per token
  and all positions. That is 56x more than the perfect worst-case envelope. DP is dominated by perfect padding
  here. The shuffle-model amplification theorems (Erlingsson et al. 2019; Feldman, McMillan, Talwar 2021) do not
  help: they need each shuffled item to be an independent user's locally randomised report, and here all items
  are one user's deterministic values.
* **Additive noise on the values**: to hide which of 152k candidates produced the vector the noise must be of the
  order of the activations. That is objection 9.

### 3.4 Conversion in and out of the permuted view: what material, how big, who makes it

| variant | material | size | maker | verdict |
|---|---|---|---|---|
| client online (shuffle correlation of Chase et al.: provider holds random `a, b`, client holds `pi` and `Delta = pi(a) - b`) | two seeds | 32 bytes | client; `a, b` expand from seeds, the client computes `Delta` in O(n) | works, but costs one trip and I x K bytes each way, the same as today's SiLU stop, and adds the leak. Strictly worse than the shipped protocol |
| client offline, plaintext material (any affine or table gadget the provider evaluates on `g_hat`) | O(n) | KBs | client | **BROKEN** by the lemma: the provider recovers `pi` and `g` |
| client offline, garbled permutation network on labelled values | Waksman network, 250k conditional swaps for n = 18,944; about 1 ciphertext per bit per swap | 48 MB (12-bit values) to 164 MB (41-bit) per MLP vector; 1.3-4.6 GB per token for the MLPs alone [est] | client; must be uploaded | sound for the permutation, but larger than garbling SiLU directly, and still leaks the multiset unless padded. Dominated by objection 7 |

**Can the provider make the material under pks?** No, and the reason is structural. pks is linearly homomorphic
under the *client's* key: the provider computes on ciphertexts and the client decrypts. That fits today's masks,
because `W r` is consumed by the client. Conversion material is consumed by the *provider in the clear* while
depending on client secrets (`pi`, `r`). If the provider generates it in the clear it knows the secrets; if it
generates it under pks it holds ciphertexts it cannot use without a client decryption, which is a trip. Linear
homomorphism does give one multiplication between a provider-known masked value and an encrypted mask (the
Catalano-Fiore pattern, 2015 [mem]), but the result is a ciphertext, and SiLU and softmax are not degree 2.
Provider-side material must therefore be client-made and travel over the 20 Mbit/s uplink: 2.5 MB/s, or 9 GB per
idle hour.

### 3.5 Attention on permuted or masked scores

* Softmax is shift-invariant, so the provider could work on scores plus an unknown constant. That still reveals
  the attention distribution, and opening it without the client reveals `q` and the keys by the lemma. BROKEN.
* Permuting positions hides which token is attended, not the multiset of scores, and the provider-side value
  cache would need a fresh oblivious shuffle of all T rows for every new token.
* KV cache at the provider: the provider cannot form `q . k_j` from two masked operands without a secret product
  per term (3584 x T per layer). The cache stays at the client: 57 KB of RAM per context token (459 MB at 8k), and
  attention costs the client `2 L d T` multiply-adds per token (0.2 G at T = 1000, 1.6 G at 8000) [calc].
  It is not a trip question.

**Active attacker.** For the interactive variant an active provider gains nothing beyond 3.2 (it already has
everything). For the non-interactive variants the lemma's attack needs no activity at all. Freivalds checks are
unaffected in the shipped protocol; a design where the provider applies nonlinearities would also lose them, since
the client no longer sees the values it checks.

## 4. Minimum trips per token

A stop is forced wherever a non-polynomial function must be applied to a value only the provider holds in masked
form. For a stock sequential block the chain is `qkv -> softmax -> o -> (+, norm) -> gate_up -> SiLU -> down ->
(+, norm) -> next qkv`. fused2 already merges everything linear between two nonlinearities.

**(a) Zero leakage.**

| client holds and computes | provider computes | trips per token | client weights | client MACs per token |
|---|---|---|---|---|
| nothing (thin client, shipped fused2) | all four linears | **57** (56 with layer-0 qkv local, 4 ms) | 0 | 0 |
| qkv, o | gate_up, down | 56 (gate_up and down are separated by SiLU) | 0.8 GB | 0.8 G (13 %) |
| qkv, down | o + gate_up fused in one trip | **28** | 2.4 GB | 2.4 G (36 %) |
| qkv, o, down | gate_up only | **28** (upload falls to d per layer) | 2.7 GB | 2.7 G (42 %) |
| everything | nothing | 0 | 6.5 GB | 6.5 G |

Why 28 needs `down` and `qkv` locally: after the SiLU stop the client knows `a` but not `W_down a`; without it the
residual, and so the next query, is unknown, and softmax becomes a second stop. The repo already has the first
half of this as `local_linears = attention_down` [repo].

A lower count with a thin client would need the provider to evaluate SiLU or softmax itself. By section 2 that is
garbling-class material (0 trips, GB per token) or FHE (1 trip per token, 10^3-10^4x compute). I know of no
construction in between and no proof that there is none (OPEN).

**(b) Each leakage level.**

| leakage level | what the provider sees | trips, client online | trips, client offline |
|---|---|---|---|
| zero | uniform ring vectors | 57 / 28 / 0 as above | not possible without garbling |
| norm scalars | `rms` per row and layer | 57 (no saving; fused2 already has no norm stop) | BROKEN (lemma: opening a quadratic form) |
| permuted multiset of MLP pre-activations | section 3.2 | 57 (no saving) and BROKEN by vocabulary matching | BROKEN (lemma) |
| padded multiset on a public envelope | fixed public multiset | 57 (no saving) | needs a garbled shuffle: GB per token |
| attention scores or pattern | scores per head and position | 57 (no saving) | BROKEN (equals opening the residual) |
| carry bits (12-bit upload) | one comparison bit per element | 57, upload 2.5-4x smaller | BROKEN by candidate matching |

No row reduces trips while staying short of a full break.

## 5. Pipelining (brief; the coordinator deprioritised this)

A speculative wavefront is sound: with a local draft model, token `t+1` can start one trip behind token `t` at
every layer, so the client never waits. It leaks only what speculation already leaks (rows per trip, which must be
fixed by schedule, not by acceptance). With `S` stops per token, per-token draft acceptance `p` and launch rate
`lambda`:

`tok/s = 1 / ((1 - p) x S x RTT + 1 / lambda)`; a mismatch flushes the pipeline (`S x RTT` = 1.48 s at 57 stops)
and wastes about `lambda x S x RTT / 2` tokens of bytes.

RTT-only (infinite bandwidth, 8 launches per RTT) [calc]:

| stops S | p = 0.6 | 0.8 | 0.9 | 0.95 | 0.98 |
|---|---|---|---|---|---|
| 57 | 1.7 | 3.3 | 6.6 | 12.9 | 30.4 |
| 28 | 3.4 | 6.7 | 13.1 | 25.2 | 56.1 |
| 2 | 42 | 73 | 118 | 171 | 233 |

50 tok/s at 57 stops needs p >= 98.9 %, at 28 stops 97.7 %. No draft model reaches that; a client that could would
be running the target model.

With the real link the bytes bind first [calc; down 100 Mbit/s assumed]:

| design | up / down per token | sequential tok/s | wavefront, p = 0.8 | wavefront, p = 1 | uplink cap |
|---|---|---|---|---|---|
| standard K32, 113 trips | 3.3 / 6.2 MB | 0.20 | 0.59 | 0.75 | 0.75 |
| fused2 K40, 57 trips | 4.2 / 7.6 MB | 0.25 | 0.55 | 0.59 | 0.60 |
| fused2 K56, 57 trips | 5.8 / 10.3 MB | 0.21 | 0.40 | 0.42 | 0.43 |
| K28 floor, 56 trips | 2.9 / 5.4 MB | 0.31 | 0.74 | 0.84 | 0.86 |
| gate_up-only provider, 28 trips, K32 | 0.40 / 4.2 MB | 0.66 | 2.3 | 2.9 | 6.2 (then download and CPU bind) |

Pipelining therefore gives about 2-3x over sequential and stops at the uplink cap. It cannot change the order of
magnitude.

## 6. Design table

| # | design | trips / token | up / down per token | client CPU per token | tok/s at 26 ms, 20 Mbit/s | mark |
|---|---|---|---|---|---|---|
| A | shipped fused2 (K40) | 57 | 4.2 / 7.6 MB | ~0.15 s [repo] | 0.25; 0.55 pipelined | **SOUND** (one-time pad; pks adds ring-LWE) |
| B | A at the 3.5-byte ring floor | 56 | 2.9 / 5.5 MB | ~0.15 s | 0.31; 0.74-0.84 pipelined | SOUND; needs a K28 schedule, which fused2's residual does not fit |
| C | client-local qkv, o, down; provider gate_up only | 28 | 0.40 / 4.2 MB | 0.87 s on 1 thread measured [repo: 30.9 ms per layer]; ~0.25 s on 4 threads [est] | 0.66; 2-3 pipelined | SOUND (provider sees strictly less). Client holds 2.7 GB and does 42 % of the work: close to local inference |
| D | interactive permute-and-open (PermLLM transposed) | 57 | >= A | ~A | <= A | **BROKEN** (vocabulary matching on the sorted multiset) and no saving |
| E | D with histogram padded to a public envelope | 57 | A plus 3-5x on MLP vectors, or 4096x worst case | ~A | < A | leak-free only while the envelope holds: OPEN; no saving |
| F | non-interactive permute-open, plaintext material | 28 or fewer | small | small | n/a | **BROKEN** (lemma: provider recovers the permutation and the values) |
| G | non-interactive, garbled permutation network | 0 for the MLP | 1.3-4.6 GB of upload per token | AES, ~0.2-0.5 s [est] | < 0.002 (uplink) | sound for the shuffle, LEAKY (multiset) unless padded; dominated by objection 7 |
| H | provider-side attention on opened scores | 28 | small | small | n/a | **BROKEN** (equals plaintext residual) |
| I | 12-bit upload with carry bits to the provider | 57 | ~1.3 / 7.6 MB | ~A | ~0.4 | **BROKEN** (noisy activations, candidate matching) |
| J | DP decoys on the multiset | 57 | 4 x 10^9 decoys per vector for token-level epsilon = 1 | n/a | n/a | LEAKY with a vacuous bound; dominated by E's worst case |

## 7. Literature

* **PermLLM: Private Inference of Large Language Models within 3 Seconds under WAN.** Zheng, Chen, Han, Zheng,
  2024, arXiv. <https://arxiv.org/abs/2405.18744>. Nonlinearities on permuted plaintext at the user, linear layers
  on shares, shuffle from Chase et al. with a third helper. Measures about 3 s per token for ChatGLM-6B at 10 ms /
  1 Gbit/s, about 7 s at 20 ms / 100 Mbit/s, 20 rounds per transformer layer. States itself that permutation is
  not information-theoretically secure and argues by counting permutations [lit].
* **Secure Transformer Inference Protocol (STIP).** Yuan, Zhang, Li, 2023, arXiv; an extended version is listed
  for NDSS 2026. <https://arxiv.org/abs/2312.00025>. Three roles; fixed permutations of weights and inputs; claims
  a bounded leakage, no reduction [lit, abstract].
* **Centaur: Bridging the Impossible Trinity of Privacy, Efficiency, and Performance in Privacy-Preserving
  Transformer Inference.** Luo et al., ACL 2025. <https://aclanthology.org/2025.acl-long.1109/>. Permutation for
  the weights, MPC for the data; security argued against known inversion attacks only [lit, abstract].
* **Hidden No More: Attacking and Defending Private Third-Party LLM Inference.** Thomas, Zahran, Choi, Potti,
  Goldblum, Pal, ICML 2025 (PMLR 267). <https://proceedings.mlr.press/v267/thomas25b.html>; earlier version
  <https://arxiv.org/abs/2505.18332>. The vocabulary-matching attack: near-perfect token recovery from permuted
  hidden states; breaks PermLLM, STIP and Centaur [lit, abstract]. Section 3.2 applies it to our bit-exact
  reference, where the match is exact.
* **Cascade: Token-Sharded Private LLM Inference.** Same group, 2025. <https://arxiv.org/abs/2507.05228>. Their
  defence: sharding across several nodes; statistical, and needs non-colluding parties, so it is outside the brief.
* **Secret-Shared Shuffle.** Chase, Ghosh, Poburinnaya, Asiacrypt 2020. <https://eprint.iacr.org/2019/1340>.
  Permute-and-share from a shuffle correlation; the party holding the permutation acts online. Semi-honest [lit].
* **On the Power of Correlated Randomness in Secure Computation.** Ishai, Kushilevitz, Meldgaard, Orlandi,
  Paskin-Cherniavsky, TCC 2013. <https://link.springer.com/chapter/10.1007/978-3-642-36594-2_34>. One-time truth
  tables: perfect security, one message each, material exponential in the input length [lit, summary].
* **Exponential Correlated Randomness Is Necessary in Communication-Optimal Perfectly Secure Two-Party
  Computation.** Hiwatashi, Nuida, ITC 2023.
  <https://drops.dagstuhl.de/storage/00lipics/lipics-vol267-itc2023/LIPIcs.ITC.2023.18/LIPIcs.ITC.2023.18.pdf>.
  The matching lower bound, for perfect security and general functions only [lit, summary].
* **One-Time Programs.** Goldwasser, Kalai, Rothblum, CRYPTO 2008 [mem; link not checked]. One-time evaluation
  needs hardware tokens; software alone can always be re-run. This is the fact behind the lemma.
* **Using Linearly-Homomorphic Encryption to Evaluate Degree-2 Functions on Encrypted Data.** Catalano, Fiore,
  CCS 2015 [mem; <https://eprint.iacr.org/2014/813> not re-checked]. The `(m - b, Enc(b))` form is our masked
  value plus an encrypted mask; it gives one multiplication and a ciphertext result.
* **SIGMA: Secure GPT Inference with Function Secret Sharing.** Gupta et al., PETS 2024.
  <https://eprint.iacr.org/2023/1269>. FSS on GPUs, 27-44 s for Llama2-7B/13B depending on revision [lit,
  abstract]. Needs two online evaluators, so it saves no trip here.
* **Amplification by Shuffling.** Erlingsson et al., SODA 2019. <https://arxiv.org/abs/1811.12469>. **Hiding Among
  the Clones.** Feldman, McMillan, Talwar, FOCS 2021. <https://arxiv.org/abs/2012.12803>. Shuffling amplifies
  local DP of independent users' reports [lit, abstract]; inapplicable to one user's deterministic vector.

## 8. Ranked list

1. **Nothing in this angle merits a prototype toward 50 tok/s.** The permutation hybrid is BROKEN where it would
   help and useless where it is sound.
2. **Design C (provider runs gate_up only; 28 trips)** is the only sound trip reduction for a stock model:
   0.66 tok/s sequential, 2-3 tok/s with a wavefront [est]. It is worth an afternoon only as a measurement of
   where "thin client" stops being true; half of it exists as `local_linears`.
3. **Wavefront pipelining on the shipped protocol**: sound, 0.25 -> about 0.55 tok/s at this link [est]. Not worth
   building for a consumer line; it helps only where bandwidth is plentiful and RTT is the limit.
4. **A written-up lower bound** would be more valuable than any of the above: either extend the lemma to show
   that non-interactive SiLU over additive masks needs super-linear material under computational security, or
   find the counterexample. That is the one question here whose answer could change the search.
