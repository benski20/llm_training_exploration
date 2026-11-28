# Mask-conversion algebra: how far can the GPU get through a block on its own?

Date: 2026-11-28. Angle (from the coordinator): algebra that lets the provider continue through more of a
transformer block **without a client round trip**. The levers are switching mask types and consuming encrypted or
correlated values the client sent earlier. Nothing may be revealed. Find what is genuinely possible, and prove what
is not.

Constraints are as for every consumer study:
* no trusted hardware and no non-collusion assumption;
* zero leakage to the provider;
* exact fixed-point outputs (a new *pinned* reference is acceptable, as fused2 and the masked head were);
* integrity preserved;
* no retraining.

Sibling studies own TFHE islands, packed BGV lookup tables, prepared material (garbling, PCGs) and
structure-preserving masks. This one stays inside the algebra of additive masks, linearly homomorphic encryption
and pre-sent correlations, and says where it meets the siblings' territory.

Inputs read:
* `consumer-round-trips.md` (fused2, 2L, and its section 5 lower bound);
* `consumer-crypto-alternatives.md`;
* `security-review-2026-11.md`;
* `src/pgw/engine/fused2.py`;
* `src/pgw/hemask/` (pks-v3: `W8 B` on MLWE ciphertexts with the public hint `W8 A`).

Code: `research/mask_conversion/` (numpy, CPU only), 33 tests, `python -m pytest research/mask_conversion/tests`.
Cost tables: `python research/mask_conversion/cost_tables.py`, which builds on `benchmarks/round_trip_model.py`.

Marks:
* **[pub]**: a published result or specification;
* **[pgw]**: the repo's own measured or modelled inputs;
* **[est]**: derived here, with the rule in `cost_tables.py`;
* **[measured]**: computed by this work's code. These are exact ranks or exact equalities on toy sizes, not
  timings.

## 0. Verdict

1. **The minimum is 2 client trips per sequential (Qwen2 / Llama) layer.**
   * It is attained by the existing fused2 schedule with the folded head and local qkv0: **2L trips per token**
     (56 / 96 / 128 at 7B / 14B / 32B). That is 0.87 / 0.51 / 0.37 tok/s at 20 ms RTT (section 6).
   * Nothing in this algebra gets below 2. One trip every 2 layers is a fortiori out of reach.
   * The proof has two parts:
     * **No conversion trick can break the chain (proved).** Every route to "continue on the GPU" needs, at some
       point, a value the provider holds in the clear under a mask fixed in advance. Theorem 5.1 (the re-run lemma)
       shows such a value exists only for public-affine functions of the trip's inputs. It holds under any
       assumption and with any pre-sent material: FHE keys, garbled tables or obfuscated programs included.
     * **Evaluating the whole norm-coupled segment as one function (not excluded, but no sane construction).**
       What remains is a single function of the masked inputs, using linearly homomorphic material. Its cost is a
       matrix rank (Theorem 3.1). The best construction costs the size of the input box, about `2^(12 d)`. Ranks
       measured on toy boxes are full (`side^d`). The rigorous lower bound I can prove is weak (about 10^3 per line).
   * The gap between these bounds is open. Even the part one would *have* to build first is far out of range: a
     provider-side elementwise SiLU, with the norm coupling assumed away (it cannot be), already needs
     **9-29 GB of pre-sent material per token** at 7B-32B.
2. **Server-only products (question 1) work, but remove no trip.**
   * `Enc(xy) = (x+a)(y+b) - Enc(a)(y+b) - Enc(b)(x+a) + Enc(ab)` is correct over `Z_t` and zero-leak. It is
     exact with gadget digits and a worst-case noise bound, so decryption never fails (section 2).
   * In a Qwen / Llama block every product either has both factors on the client in the same client step
     (SiLU·up, q·k, p·v), or feeds a non-polynomial function. RoPE is public-linear.
   * The cost is high:
     * The output's LWE `A`-part is a *data-dependent* combination of the pre-sent `A`s. pks-v3's public hint
       `W A` therefore cannot be used, and the next linear becomes an `n + 1 = 4097`-column GEMM: **+378 / 675 /
       1801 H100-ms per token** at 7B / 14B / 32B, for SiLU·up -> down alone. That is about 250x today's masked
       GEMV of the same weights.
     * It needs `q >= 2^94` at K56, i.e. two words per coefficient, and 95-319 MB of pre-sent material per token
       [est].
   * A batched-RLWE variant costs like HE linears (10-100x a GEMM, `consumer-crypto-alternatives.md` row I).
     It is still trip-neutral.
3. **Mask conversion through homomorphisms (question 2) is completely characterised (Theorem 4.1).**
   * A provider-only conversion from an input mask group to an output mask group, with a mask fixed in advance,
     exists **iff the function is an affine group homomorphism with public parameters**: linear maps, characters
     (exp), discrete logs and power maps. Zero leakage is then automatic.
   * `exp(x + r) = exp(x) exp(r)` has exact finite analogues only for *algebraic* bases. New here:
     * `x -> 2^(x/F)` is a character `Z_N -> (Z_p[X]/(X^F - 2))^*`, with `p = 2^61 - 1` and `N = 61 F`.
     * It gives the exact softmax numerator and denominator as elements of `Z[2^(1/F)]`, at rank F (prototype,
       bit-exact).
     * Base `e` has no exact encoding smaller than a histogram of the whole exponent grid (Theorem 4.3).
   * **It does not help softmax**, nor division or rsqrt through log tables. In a sequential block the
     exponents (attention logits: bilinear with secret cached keys, times the secret norm scalar), the
     denominators (`sum exp`, `rms`) and the SiLU arguments (norm-coupled) are never of the required masked form
     (Lemma 4.4).
4. **Re-masking without decrypting (question 3) is impossible** for anything but public-affine functions
   (Corollary 5.2).
   * The argument is information-theoretic and uses only the fact that the provider can re-run its own
     computation on shifted inputs.
   * The only escape would be one-time programs, which need hardware (Goldwasser-Kalai-Rothblum 2008 [pub]):
     excluded.
   * Masks that depend on the data are possible, for example with garbling. They are useless for further
     pre-sent correlations (Corollary 5.3).
5. **Novel, as far as I know** (section 7):
   * the re-run lemma as a general type-A closure theorem;
   * the translation-rank characterisation of provider-only evaluation, with Hankel / Berlekamp-Massey lower
     bounds;
   * the Fourier-extension construction, whose cost is set by the *data* range, not the mask ring;
   * the exact algebraic exponential character;
   * the measured "product rank 4 / separable rank additive / norm-coupled rank multiplicative" contrast.
   * None of them changes the schedule. They close the question for this angle.

## 1. Model

**Parties and phases.**
* The client C, before any data exists, sends `aux`: arbitrary material computed from its randomness `omega`.
  This covers encryptions of masks and of functions of masks, keys, tables and correlated values.
* Online, per trip, C sends masked values `u = x + a` (`a` part of `omega`, uniform on `Z_N`).
* The provider S computes and returns.
* A **client step** is the client's work between trips; it is where the non-linear stages run (rms, softmax,
  SiLU, requantisation).

**Zero leakage.** S's whole view (`aux`, all `u`) has a distribution independent of the data, perfectly or
computationally. pgw's views are uniform ring elements plus IND-CPA ciphertexts.

**Value types held by S.**
* **Type A**: a plaintext `w = F(x) + rho(omega)`. The mask `rho` is fixed by the client's randomness alone,
  hence "pre-known", so the client can prepare correlations for it offline. The inputs `u` are type A, and so is
  every public-affine image `W u` (mask `W a`, which the pks factory provides).
* **Type B**: anything else that carries data: ciphertexts, or plaintexts whose mask depends on `u`.

**M_lin, the algebra of this study.**
* Encryption is additively homomorphic over a plaintext ring `Z_t` (a field `F_p` where ranks matter).
* S may multiply ciphertexts by plaintexts it computes.
* There are no ciphertext-ciphertext products of *derived* ciphertexts and no bootstrapping. Those are the
  FHE / TFHE / BGV siblings.
* Products of *pre-sent* ciphertexts add nothing, since `s_i s_j` could have been pre-sent (Proposition 3.5).

**Assumption W (weight-free client).**
* The client applies no model matrix. Everything downstream of a weight that it uses is a provider output, taken
  as is up to per-row scalars and bias adds, as in fused2.
* Holding weights on the client is a separate lever: `attention_down` in `research/plans/fewer-round-trips.md`;
  a variant is costed in section 6.

## 2. Server-only products (question 1)

### 2.1 Statement

**Proposition 2.1 (correctness).**
* Setting: secret-key LWE over `Z_q`, `q = 2^64` in the prototype, plaintext `Z_t` with `t = 2^k`, scale
  `Delta = q / t`, and `Enc(m) = (A, A s + e + Delta m)`.
* Let `u = x + a` and `v = y + b` (mod t) be plaintexts held by S. Let `u_i`, `v_i` be their signed base-256
  digits (`|digit| <= 128`, `l = k / 8` digits).
* Let the client pre-send `G_a = {Enc(a 256^i)}`, `G_b = {Enc(b 256^i)}` (`i < l`) and `Enc(ab)`. Then

      C = (0, Delta u v) - sum_i v_i Enc(a 256^i) - sum_i u_i Enc(b 256^i) + Enc(ab)

  is an encryption of `xy mod t`. Its noise satisfies `|e_C| <= eta (1 + 256 l)`, where `|e| <= eta` for
  centred-binomial noise.
* After a public integer matrix `W`, the noise is at most `||W||_inf eta (1 + 256 l)`, where `||W||_inf` is the
  largest row L1 norm. Decryption is exact iff that bound is below `Delta / 2`.

*Proof.*
* Identity: `(x+a)(y+b) - a(y+b) - b(x+a) + ab = xy`.
* Each pre-sent ciphertext's phase is `Delta m + e` (mod q). Multiplying by a public integer `c` gives
  `Delta c m + c e`, and `Delta (c m mod t) = Delta c m mod q` because `Delta t = q`.
* The digit expansion keeps each multiplier at `|c| <= 128`. Adding the `2l + 1` noisy terms gives the bound;
  `W` multiplies it by at most the row L1 norm. □

[measured]
* `test_lwe_beaver.py` checks exact equality with plaintext `xy` and with `W (x ⊙ y)` (k = 16-40, n = 128) and
  that the measured noise stays inside the bound.
* The same tests show that without digits (`c Enc(a)` with `|c|` up to `2^39`) decryption fails.

**Parameters at pgw's sizes** [est]:
* With K56 (fused2's ring), `eta = 21` and the worst-case 7B `W_down` (`||W||_inf = 127 * 18944`), decryption
  needs `q >= 2^94`; 32B also needs 2^94. That is two machine words, and `n = 4096` by the HomomorphicEncryption.org
  table (log q <= 109 at 128 bits [pub]).
* At `q = 2^64` the largest ring that fits is about K24 (`Params.decrypts`).

### 2.2 Safety

* **Provider's view.**
  * The view is `u`, `v` (uniform in `Z_t`, independent of `x`, `y`) and IND-CPA ciphertexts. Everything S
    computes is a function of this view.
  * The output's `A`-part `-sum v_i A_(a,i) - sum u_i A_(b,i) + A_ab` is data-dependent, but S computed it
    itself, so it adds nothing to S's knowledge.
  * Reusing one secret `s` for many ciphertexts is standard multi-sample LWE.
* **The client's view.** The noise depends on `u` and `v`, which the client may learn. Circuit privacy (hiding
  the provider's computation) is not needed: the weights are public and the client owns the data.
* **Decryption failures.** With CBD noise (bounded) and the worst-case bound above, the failure probability is
  zero. A client whose behaviour depends on decryptions therefore cannot leak key bits through failures, which is
  the IND-CPA^D / failure-attack issue (Li-Micciancio EC'21, D'Anvers et al. 2019 [pub]).
* **Integrity.**
  * Freivalds checks on decrypted outputs need the factors. The client no longer sees `y` if `y` stays on the
    provider.
  * The provider must therefore return `y` too, which undoes any byte saving, or carry SPDZ-style MACs
    `Enc(alpha a)`, `Enc(alpha b)`, `Enc(alpha ab)` (Damgård et al. 2012 [pub]). The MACs double the pre-sent
    material.

### 2.3 Where would it remove a trip? Nowhere in a Qwen / Llama block

fused2's client steps are:
* step 1: `rms(H) -> scale qkv -> RoPE -> q K^T -> softmax -> p V`;
* step 2: `rms(H1) -> SiLU(gate) * up`.

| product | factors at the client step | effect of moving it to the provider |
|---|---|---|
| `SiLU(g) * up` | the client has both in the clear (trip B returns `Z = [gate | up]`); the norm scalar `c = 1/rms(H1)` folds into `SiLU(g)` | trip B's downlink drops `up` (I elements); the trip stays, because the client still evaluates SiLU; uplink and pre-sent material grow by 15 b-parts per element; integrity needs `up` back or MACs; **net worse** |
| `q K^T` | `q` from trip A (client), `K` the client's cache | the client computes it with `d_h` MACs per key, less than decrypting; **no trip effect** |
| `p V` | `p` from the client's softmax; `V` cached | the same |
| RoPE | public rotation (position is public), commutes with the norm scalar | already free on either side; type-A preserving |

**Lemma 2.2.**
* A provider-side product saves a client step only if its output reaches the next non-linear stage without
  passing through the client. In M_lin that output is type B.
* Type-B values admit only affine maps, and products with functions of type-A values.
* Every non-linear stage in a sequential block (softmax, SiLU, rsqrt, requantisation) is non-polynomial in its
  input. So products alone can move the boundary of a client step, but never remove one.

### 2.4 GPU and byte cost (the "n extra LWE columns" question)

pks-v3 makes `W8 Enc(r)` cheap for two reasons:
* the `A`-part is public and fixed, so the provider multiplies `W8` by the b-parts only;
* the client decrypts with the precomputed public hint `W8 A`, via the compact key-switched reply.

For a product output the `A`-part is `A_out = sum_j c_j A_j`, with `c_j` the server-known masked values. The next
linear's `A`-part is `W diag(c) A`, which depends on the data. **No hint can exist**:
`test_a_part_is_data_dependent_so_no_public_hint`. The provider must compute `W A_out`, a GEMM with `n = 4096`
columns at 96-bit width: 12 int8 slices against int8 weights.

[est] SiLU·up on the provider followed by `W_down`, all layers, one token:

| model | q bits (worst case) | extra H100 ms / token | today's masked GEMV of `W_down` | pre-sent MB / token | reply GB / token (raw A-parts) |
|---|---|---|---|---|---|
| 7B | 94 | 378 | 1.52 ms | 95 | 4.9 |
| 14B | 93 | 675 | 2.71 ms | 119 | 12.1 |
| 32B | 94 | 1801 | 7.23 ms | 319 | 16.1 |

Inputs:
* H100 dense int8 is 989.5 TOPS [pub]; I assume a 50 % sustained rate.
* The raw reply could be compressed by LWE-to-RLWE packing with key switching *online*. pks-v3 does it offline,
  because its `c1` is public; here it is not, so this would cost extra per output. Not costed.

Attention products on the provider are similar:
* For 7B at T = 4096: `2 * 28 * 128 * 4096 * 4097 ≈ 1.2e11` modular MACs per layer, about 0.1 s per token [est].
* Batched RLWE (slotwise plaintext products, then a rotation-based matrix-vector product) avoids the n-column
  GEMM. It costs about HE-linear prices, 10-100x a plaintext GEMM [pgw, `consumer-crypto-alternatives.md` row I].
* Either way it is trip-neutral.

## 3. What one provider segment can compute: translation rank

**Theorem 3.1 (characterisation).**
* Setting:
  * one type-A input `u = x + a`, with `a` uniform on `Z_N^m` and data `x` in a domain `D`;
  * M pre-sent ciphertexts `Enc(s_j(a))` of client-chosen functions of the mask;
  * plaintext field `K`.
* In M_lin the decrypted outputs have the form `G_0(u) + sum_(j<=M) G_j(u) s_j(a)`, for functions `G_j` that S
  computes (client-side corrections `c(a)` are one more `s_j`).
* Lower bound: exact evaluation of `F` on `D` forces, for every pair of index sets `U`, `A'` with `u - a in D` on
  `U x A'`,

      rank_K [F(u - a)]_(u in U, a in A')  <=  M + 1.

* Conversely, any rank-`r` completion of the partial kernel `K_F[u, a] = F(u - a)` gives an evaluation with
  `M = r`.

*Proof.*
* The server's plaintexts are functions of `u` and public data. Linear homomorphism only forms
  `sum (plaintext) x (pre-sent ciphertext)`, and decryption returns the plaintext combination. So the kernel
  equals `G S^T`, with inner dimension `M + 1`.
* Conversely, a rank factorisation `F~(u - a) = sum_j g_j(u) h_j(a)` gives the construction `G_j = g_j`,
  `s_j = h_j`. □

The quantity that matters is the rank of a structured partial matrix. Over a field with N-th roots of unity, and
with the function extended to all of `Z_N`, it is the number of non-zero Fourier coefficients. Characters are
exactly the rank-1 functions (Anselone-Korevaar 1964 [pub] give the analogue over the reals: finite-dimensional
translation-invariant spaces consist of exponential polynomials).

**Lemma 3.2 (Hankel / linear-complexity lower bound).**
* Take `U = {c + s}` and `A' = {c - s'}` for `s, s' in [0, D)` along one coordinate line inside the domain. The
  submatrix is the Hankel matrix `[f(s + s')]`.
* Its rank equals the linear complexity of the sequence `f` when that is below `D` (Kronecker), which
  Berlekamp-Massey computes.
* So **M + 1 >= LC(f restricted to any line segment of length 2D in the domain)**.

**Proposition 3.3 (matching construction: tables keyed to the data range, not the mask ring).**
* Setting: a univariate `f` on an `L`-point domain `[0, L)`, masks on `Z_N`, and `F_p` with `N | p - 1`.
* Write `f(t) = sum_(k<L) c_k w^(k t)` on `[0, L)`. This is the Vandermonde system in the distinct nodes `w^t`,
  so it is solvable.
* S computes `G_k(u) = c_k w^(k u)`; the client pre-sends `Enc(w^(-k a))`. Then
  `sum_k G_k(u) s_k(a) = f(u - a)` for every mask.
* Cost: `L` secrets, against the zero-padded table's `N` (its circulant has full rank `N`).
* [measured] `test_zero_padded_table_costs_the_mask_ring_but_fourier_extension_costs_the_domain`: exact on 200
  random (mask, datum) pairs, `N = 1024`, `L = 64`.

For a rounded function the construction is within a factor 2 of Lemma 3.2's bound.

**Lemma 3.4 (requantisation costs its run length).**
* Suppose `f` is constant on `[t0, t0 + D)`, changes at `t0 + D`, and `[t0, t0 + 2D]` lies in the domain.
* Then the `(D+1)`-window Hankel of `f - f(t0)` is anti-triangular with a non-zero anti-diagonal, so the rank is
  at least `D`.
* Every exact pipeline that drops `b` bits along a line therefore pays about `2^b` for that line [measured,
  `test_requantisation_rank_at_least_the_run_length`].

**Proposition 3.5 (depth does not help in M_lin).**
* Composing stages through type-B intermediates never reduces the cost below the rank of the composite. Every
  output is still of the form in Theorem 3.1.
* Products of pre-sent ciphertexts only compress bytes (`Enc(s_i) Enc(s_j)` could be `Enc(s_i s_j)`), and they
  need ciphertext-ciphertext multiplication, which belongs to the sibling studies.

[measured] Translation rank over `F_998244353` (exact, `research/mask_conversion/rank.py`):

| function on the integer grid | domain | rank / linear complexity |
|---|---|---|
| polynomial of degree `D` | 400 points | `D + 1` |
| geometric sequence `g^t` (a character) | 400 | **1** |
| fixed-point exp `round(2^16 e^(t/256))`, softmax-style | 1024 | 512 (maximal, L/2) |
| fixed-point SiLU | 1024 | 512 |
| fixed-point rsqrt | 1024 | 512 |
| zero-padded table on `Z_1024` (circulant) | 64 data points | 1024 = N |
| Fourier extension (Proposition 3.3) | 64 data points | 64 = L |
| product `h1 * h2` (Beaver) | 16 x 16 box | **4** |
| separable `SiLU(h1) + SiLU(h2)` | 16 x 16 | 31 (ranks add) |
| `rsqrt(h1^2 + h2^2)` | 16 x 16 | **256 (full)** |
| norm-coupled gate `SiLU(w.h / rms(h))`, d = 1 / 2 / 3 / 4 | 24 / 16^2 / 8^3 / 4^4 boxes | 24 / 256 / 512 / 256 (**full: side^d**) |

The last rows are the heart of question 4. A function coupled through the RMS norm behaves like a generic function
of all its coordinates: its rank multiplies across coordinates. A product, or a sum of elementwise functions, adds.

## 4. Mask-type conversion through homomorphisms (question 2)

**Theorem 4.1 (conversion theorem).**
* Setting:
  * `G`, `H` abelian groups, with `G` the input mask group (`u = x + a`, `a` uniform, fixed before the data) and
    `H` the output mask group;
  * a server-only procedure that, with zero leakage, outputs `w = F(x) * rho` with `rho in H` a function of the
    client's randomness only.
* Then `F(x + delta) F(x)^(-1) = phi(delta)` is independent of the data and of every secret, for all
  `x, x + delta in D`. Equivalently, `F = F(0) phi` with `phi` a (partial) homomorphism.
* Conversely, every such `F` with public `F(0)` and `phi` converts with `rho = phi(a)`. That conversion is
  zero-leak because it is a function of `u` alone.

*Proof.* This is Theorem 5.1 below with the group operations written multiplicatively:
* re-running the procedure on `u + delta` yields `F(x + delta) rho`, so the server computes the ratio;
* zero leakage forces the ratio to be data-independent;
* a secret-dependent `phi` would be revealed, for example `phi(delta) = exp(delta . k)` for a secret `k`. □

So the complete list of leak-free conversions is the list of homomorphisms with public parameters:

| conversion | homomorphism | finite exact version |
|---|---|---|
| additive -> additive | linear maps (`W u`) | yes: pgw's masked linears |
| additive -> multiplicative | characters, "exp": `x -> h^x` | yes, but only in finite rings where `h` has finite order; see 4.2 for readable exactness |
| multiplicative -> additive | discrete log on `F_p^*` | yes, for small `p` by table; it computes `dlog`, not `ln` |
| multiplicative -> multiplicative | power maps `x -> x^e` (inverse `e = -1`, sqrt `e = (p+1)/4` on squares) | yes in `F_p^*`: modular inverse and modular sqrt |

### 4.2 Exp: when is the finite analogue exact?

The server needs a readable encoding: sums of encoded values must decode to the true real sums.

**Proposition 4.2 (exact algebraic character, new).**
* Setting: `R_p = Z_p[X] / (X^F - 2)` with `p = 2^e - 1` a Mersenne prime.
* Because `X^F - 2` is Eisenstein at 2, `Z[X]/(X^F - 2) = Z[2^(1/F)]` exactly. In `R_p`, `2^e = 1`, so `X` has
  order exactly `N = F e` (tested).
* Then `x -> X^x` is a homomorphism `Z_N -> R_p^*`, and `X^((x + r) mod N) = X^x X^r`.
* An element `sum_j c_j X^j` with `|c_j| < p / 2` lifts to the exact algebraic integer `sum_j c_j 2^(j/F)`.

**Protocol (prototype: `char_exp.py`, `test_char_exp.py`).**
* Pre-sent material: `Enc(X^(-r_i))` and `Enc(b_ic X^(-r_i))`, one Z_p ciphertext per coefficient.
* Provider's view: masked exponents `u_i = x_i + r_i mod N` and masked values `v'_ic = v_ic + b_ic mod p`.
* The provider computes, with no interaction (multiplication by the public monomial `X^(u_i)` is a public `F x F`
  matrix):

      Enc(sum_i 2^(x_i/F))            = sum_i X^(u_i) Enc(X^(-r_i))
      Enc(sum_i v_ic 2^(x_i/F))       = sum_i X^(u_i) (v'_ic Enc(X^(-r_i)) - Enc(b_ic X^(-r_i)))

* The client decrypts both elements of `Z[2^(1/F)]` and divides at any precision.
* [measured] The coefficient vectors equal the plaintext reference exactly. The softmax-weighted sums agree with a
  60-digit mpmath reference to below 1e-50.
* Range condition: every coefficient below `p / 2`, i.e. exponents in `[0, F (e - log2(T vmax)))`. The test shows
  the decode breaks beyond it.

**Pinned-reference cost.**
* Logits are quantised to the grid `ln 2 / F` in log space before exponentiation.
* That moves each logit by at most `ln 2 / (2F)` (0.022 at F = 16; tested).
* The reference is new, like fused2's, and needs a public lower bound on the logits so that exponents are at
  least 0.

**Theorem 4.3 (base e cannot be made cheaper than a histogram).**
* Setting: `gamma = e^(2^-f)`, exponents in an `L`-point grid, weights `c_x in [0, B)`.
* `gamma` is transcendental (Lindemann-Weierstrass [pub]), so the `B^L` sums `sum_x c_x gamma^x` are pairwise
  distinct reals.
* Any additive encoding into a ring of size `p^r` that decodes all of them exactly must be injective on that set.
  So `r log p >= L log B`.
* This is the histogram's size: one coefficient per grid point.
* For base `2^(1/F)` the relation `2^((x+F)/F) = 2 * 2^(x/F)` collapses the set. `F (L/F + log(B L))` bits
  suffice, which Proposition 4.2 meets. □
* Rounded fixed-point exp is no better: rank L/2 (section 3 table).

**Does it help softmax?** Not in a transformer.
* The obvious trick, one common mask `r` for all logits so that `sum_i exp(x_i + r) = exp(r) sum_i exp(x_i)`,
  leaks the differences `u_i - u_j = x_i - x_j`.
* With independent masks, the Proposition 4.2 protocol is the correct form. It needs **type-A exponents**.

**Lemma 4.4 (no non-linearity of a sequential block has a type-A input on the provider).**
* (i) Attention logits are `c_t (q^_t . k_i) + bias . k_i`. They are bilinear in the fresh `q^` and the cached
  `k_i`, which is secret data, and multiplied by the token's secret norm scalar `c_t = 1/rms(h)`.
  * As a function of the trip's inputs this is affine only with secret coefficients.
  * By Theorem 5.1 a type-A version would let the server read `k_i` by re-running on `u + e_j`. Executable in
    `test_rerun.py`: it recovers the whole key.
* (ii) SiLU's argument is `c(h1) gate^`, with `c` non-affine in the trip's inputs.
* (iii) The denominators `sum exp` and `rms` are not characters of the inputs, so Theorem 4.1 gives them no
  multiplicative mask either.
* So none of the conversions apply. □

**Log tables, division, rsqrt.**
* With a multiplicative mask `x m`, the power map gives `(x m)^(-1) = x^(-1) m^(-1)`. Combined with pre-sent
  `Enc(m)`, `Enc(m b)` and an additively masked numerator `y + b`, S could produce `Enc(y / x mod p)`, and the
  client would recover the exact rational `y / x` by rational reconstruction. This is a genuinely exact division
  algebra.
* It also has a zero-leak caveat: multiplicative masks reveal whether `x = 0`. That is harmless for `rms^2 + eps`
  or `sum exp`, which are positive.
* But it needs the denominator to be multiplicatively masked with a pre-known mask, and Lemma 4.4 (iii) rules
  that out.
* rsqrt is irrational, so no fixed finite ring holds it exactly (its natural home `Q(sqrt(S))` depends on the
  data).
* **Refuted for use in a block.**

## 5. Re-masking without decrypting (question 3)

**Theorem 5.1 (re-run lemma; type-A closure).**
* Setting:
  * the provider holds a type-A input `u = x + a`, and everything else in its view is independent of `x`;
  * `P` is any server-only procedure (deterministic, or with the provider's own coins fixed);
  * `w = P(view)` satisfies `w = F(x) + rho(omega)` for all `x in D`.
* Zero leakage holds iff `F(x + delta) - F(x)` is independent of the data and secrets, i.e. `F` is affine on `D`
  with a public linear part.

*Proof.*
* `view(x + delta, omega) = view(x, omega)[u <- u + delta]`.
* So `P(view[u <- u + delta]) - P(view) = F(x + delta) - F(x)`, which the provider computes for any `delta`.
* If this depends on the data, the provider learns that dependence. If it depends on a secret parameter, it learns
  the parameter (for a logit, the cached key: `test_rerun.py`).
* Over `Z_N`, data-independence for all `delta` means `F - F(0)` is additive, i.e. linear. □

The lemma uses no computational assumption. It therefore holds against FHE evaluation keys, garbled tables, PCG
seeds and even ideal obfuscation in `aux`: software can always be re-run.

**Corollary 5.2 (no re-masking).**
* There is no provider-only map `Enc(z) -> z + rho`, with `rho` pre-known, unless `z` is a public-affine function
  of the type-A inputs. In that case the provider could have computed `z + rho` directly.
* This answers question 3. The client must decrypt, which is a client step.
* The only theoretical escape is a one-time program that cannot be re-run. That requires one-time-memory hardware
  (Goldwasser-Kalai-Rothblum, CRYPTO'08 [pub]), excluded by "no trusted hardware".

**Corollary 5.3 (data-dependent masks do not help).**
* A provider can obtain `w = F(x) + rho(omega, u)` with a mask that depends on `u`. Two examples:
  * `u . (k + beta)` from a pre-sent one-time masked key: `test_rerun.py` shows its mask `a.k + u.beta` varies
    with `u`, and that differencing yields only `k + beta`;
  * a garbled circuit that reveals `F(u - a) + PRF(u)`.
* Any further correlation must then be keyed to `rho(omega, u)`, which the client cannot know when it pre-sends.
* In M_lin the provider can only form `sum_k G'_k(u) Enc(t_k(omega))`, which is Theorem 3.1's form for the
  composite. Data-dependent masks reduce to evaluating the composite in one go: Proposition 3.5 again.

This strengthens `consumer-round-trips.md` section 5. That argument assumed one-time-padded values only; Theorem
5.1 covers any pre-sent material and any assumption, and it isolates what is left: the rank of whole segments.

## 6. The best schedule (question 4)

**Theorem 6.1.**
* In M_lin, under Assumption W, with fused2's scalar-norm fold, a sequential layer done with one client step needs a
  provider segment that evaluates, from type-A inputs, a function containing a norm-coupled non-linearity:
  * either `W_qkv' n(h1 + W_down m(h1))`, where the client does attention;
  * or `W_gu' (h + W_o Attn(qkv(n(h + W_down m))))`, where the client does SiLU.
* By Lemma 4.4 and Theorem 5.1 no type-A intermediate exists, so no conversion, re-mask or Beaver step can split
  the segment.
* By Theorem 3.1 its per-token cost is the kernel rank of the whole composite.

*Proof.* The two non-linear clusters are in series through weight matrices, which the client cannot apply
(Assumption W). With one client step, the other cluster lies inside a provider segment; the rest is the cited
results. □

What we know about that rank:
* Proved: at least the linear complexity along any line, about 10^3 at 7B shapes [est], from counting
  requantisation changes along a coordinate and from Lemma 3.4.
* Best construction: the multilevel Fourier extension over the data box of the type-A inputs, about
  `2^(12 (d + I))` secrets.
* Measured: full multilevel rank on every toy box (section 3 table).
* Even the piece one would need first, an elementwise SiLU with the norm coupling removed (impossible, Lemma
  4.4), costs at least `L/2` and at most `L` pre-sent scalars per gate element. With `L = 2^12` and 8-byte b-parts
  that is **9-17 / 11-22 / 29-58 GB per token** at 7B / 14B / 32B [est].

**Conclusion.**
* **Minimum zero-leak exact trips per sequential layer: 2**, i.e. 2L per token (fused2 folded head + local qkv0).
* Below 2 needs one of:
  * FHE, TFHE or BGV on derived ciphertexts (siblings);
  * garbled segments (sibling);
  * client-held weights (outside Assumption W; costed below);
  * parallel blocks (needs a different model, excluded by "no retraining").
* "1 trip every 2 layers" needs strictly more.

No sub-2 schedule exists in the algebra, so there is no sub-2 prototype. The prototype code instead verifies each
piece: products, characters, ranks and the re-run argument (section 8).

### 6.1 Numbers

T = 1, one stream, 1 H100. Inputs:
* trips, device time and client work from `benchmarks/round_trip_model.py` [pgw]: measured client work, the H100
  K32 singles at 1.25 TB/s and the fused pair op at x1.22;
* 14B shapes from the Qwen2.5-14B config [pub];
* online bytes only, both directions, at the K56 wire for the fused rows. pks-v3 mask traffic comes on top; see
  `consumer-bandwidth.md`.

| model | schedule | trips / token | H100 ms / token | MB / token (online) | tok/s @ 5 ms | @ 20 ms | @ 50 ms |
|---|---|---|---|---|---|---|---|
| 7B | today, standard 4L + 1 | 113 | 5.6 | 9.5 | 1.70 | 0.44 | 0.18 |
| 7B | **fused2 folded (2L): the optimum of this algebra** | **56** | 6.8 | 16.6 | **3.17** | **0.87** | **0.35** |
| 7B | fused2 + provider Beaver SiLU·up (trip-neutral) | 56 | 385 | ~5000 (raw reply) | 1.44 | 0.65 | 0.31 |
| 7B | *outside the algebra:* client holds `W_down + W_qkv` (2.4 GB/token read), 10 / 60 GB/s | 29 | 4.5 | 10.2 | 2.48 / 4.85 | 1.19 / 1.56 | 0.59 / 0.66 |
| 14B | today | 193 | 11.2 | 14.9 | 1.00 | 0.26 | 0.10 |
| 14B | **fused2 folded** | **96** | 13.5 | 26.0 | **1.85** | **0.51** | **0.21** |
| 14B | fused2 + Beaver | 96 | 689 | ~12200 | 0.82 | 0.38 | 0.18 |
| 14B | *client holds `W_down + W_qkv`* (5.2 GB/token) | 49 | 8.5 | 15.1 | 1.26 / 2.74 | 0.65 / 0.91 | 0.33 / 0.39 |
| 32B | today | 257 | 25.5 | 30.3 | 0.74 | 0.19 | 0.08 |
| 32B | **fused2 folded** | **128** | 31.0 | 52.9 | **1.32** | **0.37** | **0.15** |
| 32B | fused2 + Beaver | 128 | 1832 | ~16500 | 0.39 | 0.22 | 0.12 |
| 32B | *client holds `W_down + W_qkv`* (11.4 GB/token) | 65 | 19.9 | 32.3 | 0.65 / 1.71 | 0.40 / 0.64 | 0.22 / 0.28 |

How to read the table:
* With the client-work target of `round_trip_model.py` (several cores), fused2 rises to 3.38 / 1.97 / 1.45 tok/s at
  5 ms. The 20 and 50 ms columns barely change.
* The client-held row is not this study's result. It is a variant of the existing `attention_down` placement
  (`fewer-round-trips.md`):
  * The provider runs o + gate_up as one fused2 pair per layer; the client runs down, its residual, rms and qkv
    (local) plus attention.
  * That gives L + 1 trips, with the client reading 36-39 % of each layer's weights per token, against 42 % for
    `attention_down`.
  * It beats fused2 at 20-50 ms RTT, but costs a 2.4-11.4 GB weight download and a 10-60 GB/s client memory
    stream.
  * It gives up the weight-free client, so it is a product decision, not cryptography.

## 7. What is new here

1. **The re-run lemma as a closure theorem (Theorem 5.1, Corollaries 5.2-5.3).**
   * Under zero leakage, a provider can hold a fixed-mask plaintext of `F(x)` only for public-affine `F`, whatever
     it was given.
   * This unifies the "one-time pads only" bound of `consumer-round-trips.md` section 5 with every pre-sent-material
     idea (Beaver, tables, conversions, re-masking).
   * It turns question 3 into a one-line impossibility; the only escape is hardware.
2. **The translation-rank characterisation of M_lin (Theorem 3.1).**
   * The cost of a provider-only evaluation is a rank, with the Hankel / Berlekamp-Massey lower bound and the run
     length for requantisation.
   * Polynomials cost their degree plus 1, characters cost 1, and fixed-point non-linearities cost the maximum
     (L/2).
   * Norm coupling makes the rank multiplicative across coordinates [measured].
3. **The Fourier-extension construction (Proposition 3.3).**
   * Its cost is set by the data range `L`, not the mask ring `N`: `2^12` instead of `2^56` for a K56 ring.
   * It is the optimal M_lin lookup up to a factor 2. Sibling LUT designs that index by the masked value should
     use it (or argue why not).
4. **The exact exponential character `x -> 2^(x/F)` in `Z_p[X]/(X^F - 2)` (Proposition 4.2) and the histogram bound
   for base e (Theorem 4.3).**
   * Together they show exactly when "exp turns additive masks into multiplicative ones" is exact in a finite
     setting.
   * Side use, unrelated to trips: an exact, platform-independent softmax reference (algebraic integers, then one
     correctly rounded division) for pinned outputs across client devices.
5. **Conversion theorem (Theorem 4.1).** The leak-free mask conversions are exactly the public affine
   homomorphisms.

## 8. Code and tests (`research/mask_conversion/`)

| module | what | tests |
|---|---|---|
| `lwe_beaver.py` | secret-key LWE mod 2^64, gadget digits, `server_product`, a following int8 linear, worst-case noise bound, `required_q_bits`, `hint_breaks` | 9: exact `xy` and `W (x ⊙ y)` against plaintext; noise within the bound; naive scaling fails; A-part data-dependent; K56 needs 2^94 |
| `char_exp.py` | `Ring` (`Z_p[X]/(X^F-2)`, Mersenne p), linear HE over Z_p (LWE, `Q = p 2^220`), attention numerator / denominator from masked exponents and values | 7: character identity and exact order `F e`; bit-exact `Z[2^(1/F)]` elements; 60-digit agreement; range condition; logit-grid error |
| `rank.py` | rank mod p, Berlekamp-Massey, circulant rank `N - deg gcd`, fixed-point exp / SiLU / rsqrt / requant, Fourier extension, run-length bound, multilevel Hankel rank | 15: BM on polynomials and characters; maximal LC of the fixed-point non-linearities; Kronecker; circulant formula; Fourier extension exact; fewer terms impossible; requantisation; full rank of norm-coupled functions; product / separable / coupled contrast |
| `rerun.py` | a fixed-mask logit procedure and the re-run key recovery; the real masked-key procedure | 2: key recovered from a type-A logit; the data-dependent-mask procedure leaks only `k + beta` |
| `cost_tables.py` | sections 2.4, 6 and 6.1 | (run) |

Security of the prototypes:
* The toy LWE dimensions (16-128) show the algebra and the noise, not security. Production parameters are stated
  in section 2.1.
* The security argument for every piece is: uniform masked plaintexts + IND-CPA ciphertexts, with the provider's
  outputs being functions of that view (sections 2.2 and 4.2).
* Section 5 gives the matching impossibility.

## 9. Limits and open points

* **Open: a strong lower bound on the full segment's kernel rank.**
  * Theorem 6.1's "no sane construction" rests on the measured full rank on toy boxes and on the generic
    behaviour; the proved bound is only the per-line one.
  * A super-polynomial lower bound for this specific partial matrix is a rank/rigidity-type question. I do not
    expect it to change the verdict: the upper bound is about `2^(12 d)`.
* The M_lin boundary is deliberate.
  * Ciphertext-ciphertext products on derived values (BGV/BFV depth), programmable bootstrapping, garbling and
    PCG-based correlations are the siblings' studies.
  * Theorem 5.1 applies to them too, as far as type-A values go. Theorem 3.1 does not, since they compute on
    type-B values.
* Not measured: GPU timings of the Beaver GEMM, which are [est] from the datasheet, and quality of a base-`2^(1/F)`
  pinned softmax beyond the bound `ln 2 / (2F)` per logit.
