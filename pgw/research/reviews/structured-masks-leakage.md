# Structured masks through non-linearities: what they leak, and whether any exact zero-leak trip saving exists

Date: 2026-11-28. Question (user): can pgw use masks that non-linear functions pass through (permutations, per-row
shifts, scalings, rotations, their compositions, plus additive noise where it still commutes), so that the GPU
computes several layers per client round trip; and can the leakage such masks usually cause be *eliminated*?

Inputs: `consumer-round-trips.md` (fused2, 2L trips, section 5's affine argument), `consumer-crypto-alternatives.md`
(FHE / 2PC / GC alternatives), `security-review-2026-11.md` (what the provider observes), and the 2023-2026
literature (section 6). Code, tests and raw results: `research/structured_masks/` (section 9). Everything ran on
CPU (Qwen2.5-0.5B-Instruct, float32); no GPU, no spending.

How figures are marked: **[meas]** measured here (results JSON named); **[pub]** read in the paper;
**[pub, abstract]** from the abstract or a summary only; **[proof]** proved in this document.

## 0. Verdict

1. **Zero-leak structured masks are impossible, and the leakage cannot be eliminated.** It is not a matter of
   better engineering. Proved here [proof]:
   * **Theorem 1.** Perfect hiding by a group mask forces a transitive action.
   * **Theorem 2.** No random homeomorphism of `R^n` hides perfectly. That covers every permutation, shift, scale or
     rotation, composed with any noise.
   * **Theorem 3.** If the server evaluates `sigma` exactly and the result stays masked, `sigma` must be
     equivariant. For translation masks (the only transitive mask that public linear layers carry), that forces
     `sigma` to be affine.
   * **Theorem 4.** It computes the exact affine equivariance group of SiLU, the GLU, softmax and RMSNorm, and hence
     the exact leak of each structured mask:
     * the multiset of values (permutations);
     * all score differences (softmax shifts);
     * the direction (scaling);
     * the Gram matrix (rotations).
2. **Even the best-case structured scheme is not implementable with a public model.** Theorem 5, with a numerical
   certificate for every layer of Qwen2.5-0.5B: on the path RMSNorm -> W_gate -> SiLU, the only masks the server
   can carry through the public weights are scalars `h -> c h`. Those hand the server the normalised hidden state
   `h / rms(h)` in the clear.
3. **Measured leak of the best case**, which assumes away the transport problem: fresh per-token permutation, plus
   scale on norms and up, plus per-row shift on softmax, on Qwen2.5-0.5B-Instruct (CPU), with Dolly prompts as the
   victim text:
   * **100 % of private tokens (7663 / 7663) recovered from the layer-0 view** by sorting and matching against the
     embedding table.
   * **100 % recovered by sequential vocabulary matching at every depth tested** (Thomas et al. 2025's attack,
     adapted): layer-1 residual, layer-1 attention rows, layer-12 residual, layer-12 gate multiset,
     layer-23 residual (197-396 tokens each).
   * Context-free attacks are weaker but far from zero: 43.5 % top-1 for a one-minute learned inverter at layer 1,
     and 1-13 % at depth.
   * Gaussian noise of 0.01x rms (the defence proposed in the literature) changes nothing: still 100 %.
   * At 0.1x rms the greedy attack drops to 34.5 %. But that noise, on one layer-12 stage, already costs 11.7
     points of top-1 agreement.
   * Defeating the sort-and-match attack on the embedding table needs 0.3x rms, which costs 11.6 points.
4. **No unused exact zero-leak trip saving exists in a Qwen/Llama layer** (section 4). The strongest result is
   **Theorem 6**: the server may compute *anything* from the masked input, as long as the client decodes the way
   pgw does (affine in the answer, with coefficients from the mask).
   * Under that decoding, a trip can carry exactly the **exponential-polynomial** maps: linear, polynomial, and exp
     of linear forms.
   * SiLU, softmax and rsqrt are not exponential polynomials. In pgw's own ring, the translates of the 12-bit SiLU
     have rank 4096 of 4096 (over F_2, a valid lower bound for the ring): the server would have to return the whole
     lookup table per coordinate.
   * fused2's scalar norm fold is the one non-linear piece that fits, because the client applies it after the
     trip.
   * Softmax's shift invariance, RoPE, GQA, the SiLU*up factorisation and the residual stream were each checked:
     either already used, or blocked by bilinearity in two secrets, or by Theorem 6.
   * **2L trips per pass (fused2 + folded head + local qkv0) is optimal under pgw's guarantee.**
5. **Middle ground** (section 5):
   * Structured masks give the provider the tokens.
   * Noisy embeddings with plaintext layers give formal DP only at epsilon >= 69, a level at which the model is
     already destroyed (top-1 agreement 0.4 %). At useful noise, epsilon is 10^3-10^6 and nearest-neighbour
     inversion is still 100 %.
   * All of them violate pgw's guarantee. The trip levers that keep it are parallel blocks (L + 1), speculation,
     placement, and a weight-holding client.

**Verdict: no.** pgw should not adopt structured masks or noise to save trips. The leak is total, it cannot be
removed, and the exact structure that remains is already used by fused2.

## 1. Setting and definitions

A *stage* is a function the server is asked to evaluate on private data. Notation:

* `X` is the stage's input space: `R^n`, or the ring `Z_q^n` (`q = 2^K`, pgw's activation grid).
* The client holds `x in X`. It draws a mask `g ~ mu`, a probability measure on a group `G` acting on `X`
  measurably, and sends `y = g . x`.
* **Perfect hiding**: the law of `g . x` is the same for every `x in X`. (Then the server's whole view, and
  everything it computes from `y`, is independent of `x`.)
* **Honest exact evaluation with transport** (the user's framing): the server applies the true public function
  `sigma : X -> Y` to `y`, and the result is a masked version of the true output that the server could keep
  computing on: `sigma(g . x) = rho(g) . sigma(x)` for all `x` and `mu`-almost every `g`, where `rho(g)` acts on
  `Y` and the client can undo it. We call `sigma` *(G, rho)-equivariant*.
* For an affine-acting group we write `E(sigma)` (the *equivariance group*) for the set of invertible affine
  `alpha` such that `sigma o alpha = beta o sigma` for some affine `beta` (an "affine decoder", which is what a
  client can undo cheaply).
* **pgw's decoding class** (used in section 2.4): additive masks `y = x + g`, an *arbitrary* server computation
  `F(y)` in `V^m`, and a client decoding that is affine in the server's answer with coefficients computed offline
  from the mask: `Phi(x) = A_g F(y) + b_g`. Every pgw trip, fused2 included, is of this form followed by a cheap
  client step (`consumer-round-trips.md` section 2.4).

## 2. Theorems

### 2.1 Perfect hiding forces transitivity, and is impossible on `R^n`

**Theorem 1 (hiding implies transitivity).** If `g . x` hides `x` perfectly and the orbits of `G` are Borel
(automatic for finite `X` and for continuous actions of second-countable locally compact groups), then `G` acts
transitively on `X`. More precisely, `S^-1 S x = X` for every `x`, with `S = supp mu`.

*Proof.* Let `nu` be the common law. For any `x`, `nu(G x) = P(g . x in G x) = 1`. For two points `x, x'`,
`nu(G x and G x') = 1`, so the orbits intersect, and orbits that intersect are equal. The same argument with `S x`
(on which `nu` is concentrated) gives `S x cap S x' != {}`, so `x' in S^-1 S x`. QED.

**Theorem 2 (no random homeomorphism hides on `R^n`).** Let `g` be a random homeomorphism of `R^n` (any
distribution: random invertible affine maps, permutations times scalings plus noise, rotations, compositions). Then
`g . x` does not hide `x` perfectly.

*Proof.* Suppose the law `nu` of `g . x` does not depend on `x`. Fix a unit vector `u`, a radius `R`, and put
`x_k = k u`. A homeomorphism of `R^n` is proper, so `|g(k u)| -> infinity` as `k -> infinity` for every
realisation of `g`. By dominated convergence `P(|g(x_k)| <= R) -> 0`. That probability is `nu(B_R)` for every `k`,
so `nu(B_R) = 0` for all `R`, and `nu(R^n) = 0`: a contradiction. QED.

Consequences.

* Over the reals, every structured mask is at best *statistically* hiding. This is why pgw works on a finite ring,
  where uniform translations hide perfectly.
* On a bounded set, a compact group can hide perfectly when it is transitive there. Example: the RMSNorm *output*
  lives on the sphere `sqrt(n) S^(n-1)`, and a Haar-random rotation hides a point of the sphere perfectly.
  Section 2.3 shows why this does not help: no public linear layer can follow it.
* The structured groups of the question are not transitive on `R^n` (each has non-constant invariants, section
  2.3), so by Theorem 1 none of them hides, whatever distribution is put on it.

### 2.2 Exact transport forces equivariance, and translations force affinity

**Theorem 3 (transport means equivariance; regular groups give conjugated homomorphisms; translations give
affine maps).**

(a) If `sigma` is `(G, rho)`-transported and `G` is transitive on `X`, then `sigma` is fixed by its value at one
point: `sigma(g x0) = rho(g) sigma(x0)`. Consistency requires `rho(Stab(x0)) <= Stab(sigma(x0))`.

(b) Suppose `G` acts simply transitively on `X`, and `rho(G)` simply transitively on the orbit `Y0` of
`y0 = sigma(x0)`. Identify `X = G` (by `g -> g x0`) and `Y0 = G_Y` (by `h -> h y0`). Then `sigma` becomes a group
homomorphism `psi : G -> G_Y`. In other words, `sigma` is affine *in the conjugated coordinates*.

(c) Take translations of `Z_q^n` into translations of `Z_q^m`, i.e. `sigma(x + t) = sigma(x) + rho(t)`. Then
`sigma` is affine over `Z_q`. Over `R^n` the same holds when `sigma` is Borel measurable.

*Proof.*

* (a) Apply transport to `x0`. If `s x0 = x0`, then `rho(s) sigma(x0) = sigma(x0)`.
* (b) Write `h(g)` for the `G_Y` element with `sigma(g x0) = h(g) y0`. Transport gives `h(g1 g) = rho(g1) h(g)`.
  Put `psi(g) = h(g) h(e)^-1`. Setting `g = e` gives `rho = psi`, and then `psi(g1 g) = psi(g1) psi(g)`.
* (c) Put `x = 0`: `rho(t) = sigma(t) - sigma(0)`. So `L = sigma - sigma(0)` satisfies `L(x + t) = L(x) + L(t)`.
  An additive map of `Z_q^n` is `Z`-linear, hence `Z_q`-linear. Over `R`, a measurable additive map is linear
  (Banach-Sierpinski). QED.

Read on its own, (b) is weak: *any* injective `sigma` is equivariant for *some* conjugated translation group,
`x -> phi^-1(phi(x) + t)`. What makes (b) bite is that the server must also run the **public linear layers**
between non-linear stages. The mask must therefore be transported by fixed public matrices as well, and that pins
the group down:

**Lemma 1 (what public linear maps transport).** Let `alpha(x) = A x + t` be invertible affine, and `W` a fixed
`m x n` matrix with `W alpha = alpha' W` for some affine `alpha'`.

* If `W` is injective, every `A` is transported, with `alpha'` equal to `W A W^+` on `col(W)`.
* In general the condition is `A^T row(W) = row(W)`.
* If the same `A` must be transported by every `W` in a set whose rows contain `n + 1` vectors in general
  position, then `A = c I`.

*Proof.* `W A x + W t = A' W x + t'` for all `x` gives `W A = A' W`, which is equivalent to `A^T row(W) <= row(W)`.
Each general-position row then spans an `A^T`-invariant line, so it is an eigenvector of `A^T`. `n + 1` such
vectors share one eigenvalue. QED.

### 2.3 The equivariance groups of SiLU, the GLU, softmax and RMSNorm, and what each leaks

**Theorem 4 (affine equivariance groups).** With affine encoders and affine decoders:

| `sigma` | `E(sigma)` (affine `alpha` with `sigma o alpha = beta o sigma`) | maximal invariant = exact leakage of one view |
|---|---|---|
| SiLU, elementwise on `R^m` | the permutation matrices `S_m` (with `beta = alpha`) | the **multiset** of the `m` values (the sorted vector) |
| GLU `(g, u) -> silu(g) * u` | `(g, u) -> (P g, D P u)`, `P` a permutation, `D` invertible diagonal | the multiset of pairs `(g_i, u_i up to a per-coordinate scale)`, in particular the **exact multiset of the gate values** |
| softmax of one row, on `R^n` | `s -> P s + (v.s + b) 1` (permutation plus a shift along `1`, which may depend linearly on `s`) | the sorted **pairwise differences** (the sorted row minus its max) |
| RMSNorm `x -> g * x / rms(x)`, `eps = 0` | `x -> c Q x`, `Q in O(n)`, `c != 0` (with `beta = sign(c) G Q G^-1`) | **nothing**: the group is transitive on `R^n \ {0}` |
| RMSNorm with `eps > 0` | `x -> Q x` only (`c = +-1`): `rms_eps(c x) != abs(c) rms_eps(x)` | the norm `abs(x)` |
| ReLU | `P D`, `D > 0` diagonal | the multiset of signs together with magnitudes up to positive scale |
| exp, elementwise | **all** `x -> P x + t` (`beta = diag(e^t) P`: translations become multiplicative masks) | nothing under uniform `t` on a ring; the exception (section 2.4) |
| one shared rotation of a batch, `X -> X Q^T` (what dot-product attention allows) | `O(d)` acting on the right | the **Gram matrix** `X X^T` (all pairwise inner products) |

*Proofs (sketch at the level of each step; every step is elementary).*

* **SiLU.** Write `silu(a_i . x + t_i) = sum_j B_ij silu(x_j) + c_i`. The mixed partial `d^2 / dx_j dx_k`
  (`j != k`) of the right-hand side is 0. On the left it is `silu''(a_i . x + t_i) a_ij a_ik`. `silu''` is
  analytic and not identically 0, so `a_ij a_ik = 0`: every row of `A` has one non-zero entry, and `A` is a
  scaled permutation. Per coordinate this leaves `silu(a x + t) = b silu(x) + c`.
  * As `x -> -infinity`, `silu(x) -> 0`. If `a < 0`, the left side tends to `+infinity`: impossible. So `a > 0`
    and `c = 0`.
  * As `x -> +infinity`, `silu(z) = z + o(1)`, so `a x + t = b x + o(1)`: `a = b` and `t = 0`.
  * As `x -> -infinity` once more, `a x e^(a x)` must be asymptotic to `a x e^x`, so `a = 1`.
* **GLU.** The same separation argument on the `g` block, plus linearity in `u`.
* **Softmax.** The image of `R^n` under `s -> softmax(A s + t)` is a log-affine subset of the open simplex. Since
  `A` is invertible, it is the whole open simplex. That set must equal `B(simplex) + c`, so `B` maps the simplex
  onto itself affinely, which makes it a vertex permutation `P`, with `c = 0`. Then `softmax(A s + t) =
  softmax(P s)` for all `s`, so `A s + t - P s` lies in `R 1`, i.e. `A = P + 1 v^T` and `t` is in `R 1`.
* **RMSNorm.**
  * `n(alpha(x))` is constant on open rays. For an affine `alpha`, that forces `t = 0`.
  * `beta` must map the sphere (which is the image of `n`) into the sphere, and an affine map of a sphere into
    itself is orthogonal: `beta = B` with `B in O(n)`.
  * Then `B^T A x` is parallel to `x` for every `x`, so `B^T A = lambda I`.
  * With `eps > 0`, matching `rms` forces `abs(lambda) = 1`.
* **exp.** `exp(P x + t) = diag(e^t) P exp(x)`.
* **Gram matrix.** The Gram matrix is the classical maximal invariant of `O(d)`.

QED.

**Theorem 5 (what survives a real layer: only scalars, so the server sees the normalised residual).** Consider the
path that every trip crossing a layer boundary must take:

`h -> RMSNorm (gain g2) -> W_gate -> SiLU`.

Suppose no permutation other than the identity preserves `col(W_gate diag(g2))`. Then the only invertible affine
masks on the residual `h` that this path carries exactly with affine decoders are `h -> c h`. The server therefore
learns `n(h) = h / rms(h)` up to sign, i.e. the whole normalised hidden state.

*Proof.*

1. By Theorem 4, the mask on `h` must be in `E(RMSNorm) = {c Q}`. The induced mask on the RMSNorm output is
   `sign(c) G Q G^-1`.
2. The gate output's mask must lie in `E(SiLU) = S_I`: `W_gate G Q G^-1 = P W_gate`, i.e. `W' Q = P W'` with
   `W' = W_gate G`. So `P col(W') = col(W')`, which gives `P = I` by the hypothesis.
3. `W'` has full column rank, so `W' Q = W'` gives `Q = I`. QED.

The hypothesis holds for Qwen2.5-0.5B-Instruct, with a certificate. A permutation `P` with `P col(W') = col(W')`
satisfies `P Pi P^T = Pi` for the projector `Pi`. So it preserves the row **leverage scores** `Pi_ii`, and it maps
each row of `Pi` to a permuted row. In all 24 layers (4864 rows each) every pair of rows is told apart by one of
these two invariants **[meas]**, `theory_checks.json`:

* 36 pairs have leverage scores closer than `1e-8` (the smallest gap is 4.4e-11);
* each of those 36 pairs differs in its sorted `Pi` row by at least 1.4e-3, against float64 round-off of ~1e-12.

The only such `P` is therefore the identity. The
softmax path behaves the same way: the attention scores are bilinear in `q` and the client's private keys, so they
are not even a function of the server's input.

**Proposition 1 (no computational relaxation for honest-sigma structured masks).** Each maximal invariant in the
Theorem 4 table can be computed from one view in time `O(m log m)` (sort), `O(m)` (shift or scale normalisation)
or `O(N^2 d)` (Gram).

* Whenever the server evaluates `sigma` in the clear on a point of the orbit `E(sigma) . x`, it can compute
  `inv(x)`, a deterministic function of the plaintext. No hardness assumption can hide it.
* Security would then rest on `inv(x)` carrying no information about the tokens. Section 3 measures that it
  carries nearly all of it.
* Computational hiding is possible only when the server does **not** evaluate `sigma` on a plaintext orbit point:
  FHE, garbled circuits or obfuscation (`consumer-crypto-alternatives.md`, rows D-K and GC).
* Schemes that instead hide the **weights** by a fixed permutation (STIP, Centaur) or a fixed rotation (ConjFormer)
  give the server the permuted weights. With a *public* model (pgw's setting) the server recovers the permutation
  by matching against the public weights (for example by sorting rows), so these schemes reduce to the case above
  or to plaintext.

### 2.4 Any server computation, pgw's decoding class: the exponential-polynomial frontier

Theorems 3-5 assume the server applies the honest `sigma`. The strongest statement drops that assumption: the
server may compute **anything** from the masked input, as long as the client decodes the way pgw does
(affine in the answer, with coefficients from the mask).

**Theorem 6 (translate-span bound).** Let `y = x + g` with `g` uniform on `Z_q^n` (perfect hiding), let the server
return any `F(y)` in `V^m`, and let the client output `Phi(x) = A_g F(y) + b_g`. Then

`dim T(Phi) <= m + 1`, where `T(Phi) = span{ Phi_i(. - g) : i, g }` is the span of the translates.

* **Over `R^n`** (statistical masks, `Phi` continuous): `T(Phi)` is finite-dimensional only if every `Phi_i` is
  an **exponential polynomial** `sum_k p_k(x) e^(lambda_k . x)` (Anselone & Korevaar 1964). SiLU, softmax,
  `rsqrt` (RMSNorm), GELU and any function with a pole or branch point are not: their restrictions to some line
  are not entire functions.
* **Over `Z_q`**, with values in a field containing the `q`-th roots of unity: `dim T(f) = |supp f^|`, the number
  of non-zero Fourier coefficients.

*Proof.* For every `g`, `Phi(y - g) = A_g F(y) + b_g` as functions of `y`. So every translate of every coordinate
lies in `span{F_1, ..., F_m, 1}`.

* The characterisation of finite-dimensional translation-invariant spaces of continuous functions on `R^n` is
  Anselone-Korevaar.
* On `Z_q`, the translates of `f` span the same space as the characters in `supp f^`, because the shift operators
  are diagonalised by the Fourier basis. QED.

Consequences.

1. **Every trip of pgw's form ends before the first SiLU, softmax or `rsqrt` on its critical path, whatever the
   server computes.** This generalises `consumer-round-trips.md` section 5, which assumed the server's answer was
   `F = Phi` itself.
2. **The same bound holds on the ring, measured** (`theory_checks.json`).
   * pgw decodes in `Z_(2^12)`, not in a field. Reducing `A_g F + b_g` mod 2 shows that `m + 1` is at least the
     `F_2`-rank of the translates of `f mod 2`.
   * For the 12-bit quantised SiLU that rank is **4096 of 4096** **[meas]**. The comparison functions:
     * the quantised ReLU: 2050;
     * any affine map: 2;
     * in the prime-field analogue `F_4093`: SiLU 4093 (full), `x^2` 3, `x^3` 4, `x` 2.
   * So carrying one SiLU coordinate exactly would need the server to return about `q` ring values: essentially the
     whole shifted lookup table.
   * Over the reals, the numerical rank of the translate matrix grows as the tolerance drops (SiLU 9 / 19 / 29 at
     relative tolerance 1e-4 / 1e-8 / 1e-12; sigmoid, i.e. two-key softmax, 10 / 20 / 30), while `exp` stays at 1
     and `x^2` at 3.
   * At 0.5B that is `4864 x 4096 ~ 2 x 10^7` values per token per layer, against `~10^4` today.
   * Even then the following `W_down` needs the client to combine `I` chosen columns: `d x I` work, which is the
     layer itself.
3. **The only structure the theorem allows is the exponential-polynomial one:** linear maps, RoPE (a public linear
   map once positions are public), polynomials, and `exp` of linear forms. In a Qwen/Llama layer:
   * the linear maps and the residual adds are already carried by fused2;
   * the scores feeding `exp` are bilinear in the masked `q` and the client's private `K`, so they are not a
     function of `y` at all;
   * RMSNorm's `1/rms` is not an exponential polynomial. fused2 uses it only because the *client* applies it
     after the trip (`W (h / r) = (W h) / r`): a per-row scalar deferred past a linear map to the next client step.
4. **Polynomial activations are the price list for co-designed models, not a free lunch.**
   * `Phi(x) = W2 (W1 x)^2` is carried with `m = d_out` returned values. But the decoding coefficients include
     `-2 W2 diag(W1 g) W1`, a `d_out x n` matrix per token per layer.
   * The client must either store `d_out n` numbers per token (0.8 M at 0.5B, 12.8 M at 7B, per layer; today it
     stores `~d + I`) or recompute them online, which is the layer's own matrix products.
   * Either way the client does the work a weight-holding client does (the `attention_down` placement of
     `fewer-round-trips.md`).

## 3. Empirical attacks on the best-case structured-mask scheme (Qwen2.5-0.5B-Instruct, CPU)

### 3.1 The scheme attacked, and why it is a best case

Each non-linear stage is outsourced on a fresh per-token structured mask drawn from its full equivariance group
(Theorem 4):

| stage | mask (fresh per token row) | the server computes | the server can compute for free |
|---|---|---|---|
| RMSNorm input (residual), both norms of every layer | `c * x[pi]`, `pi` uniform in `S_896`, `c = +-e^U`, `U ~ U[-3, 3]` | `x_hat / rms(x_hat)` (eps scaled by `c^2`) | `sort(s x) / rms(x)`: the multiset up to scale |
| softmax row of every head | `s[pi] + beta`, `beta ~ U[-1000, 1000]`, keys (and values) permuted | `softmax` | the sorted row minus its max |
| SiLU * up | `(g[pi], c u[pi])` | `silu(g_hat) * u_hat` | the exact multiset of gate values (+ up up to scale) |

The scheme is optimistic in three ways:

1. **It is exact.** `MaskedStages` evaluates every stage of every layer on masked views and reproduces the logits.
   This is tested on a random tiny Qwen2 and, with `PGW_SM_REAL=1`, on the real 0.5B (max |dlogit| < 1e-3).
2. **It ignores the linear-transport problem.** Theorem 5 shows that no such mask survives the public linear layers
   between the stages. Here the masks are simply assumed to reach the stage, so the numbers below are *upper bounds
   on the security* of any structured-mask design.
3. **It ignores small extra leaks:**
   * exact scale invariance with `eps > 0` needs the server to know `|c|`;
   * the RMSNorm gain must be permuted with `x`, which hands the server `g[pi]` (a public vector) and so recovers
     `pi` up to ties.

Data:

* **Attacker:** wikitext-103 train (public), 320 windows of 128 tokens = 32,415 tokens.
* **Victim:** 150 Dolly-15k prompts (a different domain: chat instructions), each behind the public template prefix
  `<|im_start|>user\n`, truncated to 64 tokens: **7,663 private tokens**.
* Each attack sees only the invariant of a freshly masked view (`results/attacks.json`, `results/attacks_vm.json`).

### 3.2 Recovery rates

**Attack 1: multiset matching against the embedding table** (the layer-0 RMSNorm input is the token's embedding
row). The canonical form `sort(s e) / rms(e)` of each masked view is matched to the 151,936 table rows:

| what | recovery |
|---|---|
| victim tokens (Dolly prompts) | **100.00 % (7663 / 7663)** **[meas]** |
| every 7th vocabulary id (21,706 ids, including unused / untrained rows) | 98.54 % [meas] |
| vocabulary rows whose invariant is unique (sample of 3000) | 98.97 % [meas]; raw rows 100 % unique |

The ~1.5 % of the vocabulary that collides is all under-trained rows (rare Thai / CJK pieces and reserved ids).
Their bf16 embeddings are permutations of a shared vector (norm 0.2965), so they share one multiset; no real text
in the sample used them.

**Attacks 2 and 3: context-free dictionaries and learned inversion** (public text only, cheap):

| view | 1-NN dictionary (32k public tokens) | per-layer vocabulary dictionary (151,936 entries, after the template) | learned MLP, top-1 / top-5 |
|---|---|---|---|
| residual, layer 1 | 37.7 % | 9.3 % | **43.5 %** / 48.9 % |
| residual, layer 4 | 9.6 % | 2.1 % | - |
| residual, layer 8 | 4.6 % | 2.0 % | 12.4 % / 22.5 % |
| residual, layer 12 | 2.6 % | - | 8.0 % / 16.8 % |
| residual, layer 16 | 2.7 % | - | 6.5 % / 16.1 % |
| residual, layer 20 / 23 | 2.3 % / 1.3 % | - | - / 4.3 % (L23) |
| gate multiset, layers 1 / 8 / 16 / 23 | 11.4 / 2.4 / 2.7 / 3.3 % | - | 5.4 % (L8) |
| attention row (top-8 shifted, 14 heads), layers 1 / 8 | 9.4 / 4.2 % | - | 12.7 % (L1) |

The learned model covers only the 5,730 tokens seen in 32k public tokens, and 66 % of the victim tokens are among
them. Layer-1 top-1 is therefore 66 % of the reachable tokens. These context-free attacks are deliberately cheap
(about 50 s of CPU training each). They are a *lower* bound, and they are not the binding attack:

**Attack 4: sequential vocabulary matching** (Thomas et al. 2025, adapted to fresh per-token masks). The first 12
victim prompts give 33 private tokens each, 396 per row; the slower rows use the first 6 prompts, 197 tokens.

* **Proposals:** the public model's own top-64 next tokens on the recovered prefix, then its top-16,384, then (at
  layer 1 only) the whole vocabulary.
* **Acceptance:** a candidate whose invariant is within `1e-3` of the view. Measured true-token distances are
  ~1e-6; the nearest wrong candidates are > 0.048.
* **Prefix errors carry forward:** the recovered token, right or wrong, becomes the prefix for the next position.
* **Cost:** 1-12 CPU-minutes per prompt on a shared 4-core box.

An earlier run that capped the proposals at top-2048 lost 26 % at layer 12. One rare token (" Touch") sat outside
the top-2048, and every later position of that prompt then failed. The wider fallback fixes that. It is a matter
of proposal coverage, not of ambiguity.

| view (fresh mask per token) | tokens | recovered | median true-match distance |
|---|---|---|---|
| residual entering layer 1 (perm + scale) | 396 | **100 %** | 2e-7 |
| attention log-probs of all 14 heads, layer 1 (perm of keys + row shift) | 396 | **100 %** | 2e-5 |
| residual entering layer 12 | 396 | **100 %** | 8e-7 |
| gate multiset, layer 12 (perm only) | 197 | **100 %** | 7e-7 |
| residual entering the last MLP, layer 23 | 197 | **100 %** | 6e-7 |
| layer-12 residual + Gaussian noise 0.01 x rms (Thomas et al.'s defence) | 197 | **100 %** | 5e-3 |
| layer-12 residual + Gaussian noise 0.1 x rms | 197 | 34.5 % | 7e-2 |

All rows are **[meas]**, `results/attacks_vm.json`. Noisy views use acceptance radius = the noise level.

* **Noise 0.1x rms.** The true-match distance (~0.07) now overlaps the nearest wrong candidates (>= 0.05). The
  first error in a prompt then cascades: the prefix is wrong from that point on. This greedy attack is therefore a
  lower bound; beam search or a second stage's view would recover more.
* **Cost of that noise.** Noise of 0.1x on a single layer-12 stage already costs 11.7 points of top-1 agreement
  with the clean model (section 5).

### 3.3 Reading

* **The fresh structured mask hides nothing that matters.**
  * On a single view of a single stage, the context-aware attack recovers essentially every token at every depth
    tested.
  * The embedding view alone gives 100 % with no model evaluation at all, just a sort and a table lookup.
  * A multi-layer-per-trip scheme shows the server *every* stage of every layer, so the server takes the best
    view: the layer-0 one.
* **Context-free attacks drop with depth; context-aware ones do not.**
  * Deep states mix the context, so a dictionary keyed on the current token fails.
  * But the prefix is recovered first and the model is public, so the attacker can always recompute the exact
    stage input of each candidate. The invariant leaves about 10^4-10^5 times more distance to the nearest wrong
    candidate than to the true one.
* **The literature agrees.** Thomas et al. report 97.6-100 % on Gemma-2-2B and Llama-3.1-8B against PermLLM, STIP
  and Centaur. Our numbers extend this to fresh per-token permutations combined with scale and shift masks.
* **The rotation case is the same.** For a mask shared across a batch, the Gram matrix (Theorem 4) is the leak:
  every pairwise inner product of the hidden states, which makes the prompt reconstructible by the same matching.
  For fresh per-token rotations, no public linear layer can follow (Theorem 5).

## 4. Is there exact zero-leak structure pgw has not used?

The question: is there any exact algebraic structure left in a Llama/Qwen layer, beyond fused2's scalar norm fold,
that lets the server skip a client trip while seeing only one-time-padded values?

**Answer: no, within pgw's model.** The model here is a weight-free client, a single provider, uniform ring
masks, and affine decoding followed by a cheap client step. Theorem 6 bounds every trip and Theorem 4 every
honest-sigma variant. The walk through the candidates below shows that each one is either already used or
impossible.

What *is* exact has the following general shape, and fused2 already exhausts it:

* **Affine maps carry translation masks** (Theorem 3c). These are the linear layers, the bias adds, the residual
  adds, and RoPE. RoPE is a public, position-dependent rotation; it could even run on the server, since positions
  are public.
* **A per-row scalar can be deferred past a linear map to the client's next step**: `W (c h) = c (W h)`.
  * This is fused2's RMSNorm fold: the client applies `1 / rms(h1)` after `W_gate_up`, and `1 / rms(h2)` after
    `W_qkv`.
  * It works because no residual add sits between the norm and the linear.
  * The server never computes the scalar. The client computes it from the returned `H`, which it needs anyway.
* **exp of a linear form carries a translation mask as a multiplicative one** (Theorem 4): `exp(s + t) = e^t
  exp(s)`. This is the only genuinely non-linear exact structure (Theorem 6: exponential polynomials).

Candidate by candidate:

| candidate | what is exact | why it does not save a trip |
|---|---|---|
| softmax shift invariance + additive masks of a special form | `softmax(s + b 1) = softmax(s)`: a mask along `1` passes exactly | The subgroup `R 1` is not transitive (Theorem 1): it hides one number (the row mean) and leaks every score difference (Theorem 4). Worse, the server cannot form `s` at all: `s = q K^T` is bilinear in the masked `q` and the client's private `K`, so it is not a function of the server's input (no `F(y)`), let alone an exponential polynomial of it |
| exp inside softmax (multiplicative transport) | per-key masks `t_j` become factors `e^(t_j)` | The scores would have to arrive in additively masked form first, and they are bilinear, as above. If the client sent masked scores, it would already have done the `q K^T` work. The normaliser `sum_j e^(t_j) e^(s_j)` mixes the per-key factors, so it cannot be unmasked without the per-key terms, i.e. without the client doing the weighted sum, which is the whole attention |
| the softmax normaliser as a deferred scalar (`a = N / Z`, `W_o a = (W_o N) / Z`) | true across `W_o` | The residual add `h + W_o a` comes next, and `R + (W_o N)/Z` is not `(R + W_o N)/Z`. Pre-scaling the residual by `Z` needs the product of two secrets (a Beaver triple, i.e. a trip). Moot anyway: the client computes `a` itself and knows `Z` |
| RMSNorm scale invariance beyond fused2's fold | `n(c h) = n(h)` for any `c` | fused2 already folds both norms of every layer. As a *mask*, the scalar is the only thing the gate path carries, and it reveals `n(h)` (Theorem 5) |
| RoPE | linear for public positions | affine, so already carried (the client applies it today; the server could) |
| GQA sharing | several query heads share one `K, V` | changes the shapes of the bilinear `q K^T`, not its bilinearity |
| SiLU * up factorisation | `m = silu(g) * u` is linear in `u` given `silu(g)` | `silu(g)` is not an exponential polynomial (Theorem 6; ring bound: translate rank 4096 of 4096), so it is a client step. Letting the server keep `u` and multiply by a client-sent `silu(g)` is a product of two secrets: a Beaver triple (a trip), or a leak of `silu(g)` |
| the residual stream | `h_(l+1) = h_l + f(h_l)` is affine in `h_l` | already carried as `R` inside each fused2 trip |
| position 0 / one-key attention | softmax over one key is 1, so attention is `v`: affine | holds only for the very first position, which is the public chat-template token `<\|im_start\|>` anyway; a pass's trip count is set by its other rows |
| public prefix (template, public system prompt) | its states are public | can be precomputed and shipped with the model pack: fewer *bytes*, no fewer trips per pass |

**The two client steps per sequential layer are forced.**

* Each layer has two operations in series that are not exponential polynomials: attention (bilinear in private
  data, then softmax) and SiLU.
* A weight-free client cannot run the linear maps between them (`W_o`, `W_gate_up`, `W_down`, `W_qkv`), so the
  server must, in separate trips.
* fused2's schedule meets this bound: `[down + next qkv] | attention | [o + gate_up] | SiLU*up`. With the folded
  head and a local `qkv0` that is **2L** trips per pass.

Every way below 2L changes the model, the client or the threat model:

* parallel blocks give `L + 1` (a model change, zero leak);
* a client that runs some linears itself gives 1 trip per layer (the `attention_down` placement: the client reads
  42 % of the weights per token);
* speculation divides the count by the accepted tokens per pass;
* non-collusion, trusted hardware or FHE/GC change the threat model.

Polynomial activations (Theorem 6, consequence 4) can be carried in a trip only by handing the client the layer's
own work.

## 5. Middle ground: leakage vs trips, quantified

pgw's guarantee is that the provider's view is independent of the data (uniform ring values), and that outputs are
exact against a pinned reference. Any option that leaks a non-constant function of the data, or that adds noise,
**violates** it. The options, at 0.5B / 7B / 32B (L = 24 / 28 / 64):

| option | trips per pass | what the provider learns | fidelity | pgw guarantee |
|---|---|---|---|---|
| today (4 linears per layer + masked head) | 4L + 1 = 97 / 113 / 257 | nothing (uniform ring values) | exact (pinned) | **holds** |
| fused2 + folded head + local qkv0 | **2L = 48 / 56 / 128** | nothing | exact (new pinned reference, ppl +0.2 %) | **holds**; optimal by Theorem 6 |
| parallel attention + MLP blocks | L + 1 = 25 / 29 / 65 | nothing | a different model (training) | **holds** |
| client runs some linears (`attention_down`) | L | nothing | exact | **holds**; the client reads 42 % of the weights per token |
| strict speculation, T tokens per pass | /T | nothing (fixed `spec_rows`) | exact | **holds** |
| fresh structured masks on every non-linear stage (section 3; *not implementable* with public weights, Theorem 5) | 1 | the maximal invariants: **100 % of tokens** (embedding view; vocabulary matching at every layer tested) | exact | **violated** |
| scale-only mask on the residual (the one structured mask that does pass the layers, Theorem 5) | 1 | `n(h)` exactly, i.e. the plaintext normalised state; hence q, k, v and everything downstream | exact | **violated** (equivalent to plaintext) |
| noisy embeddings, the provider runs the whole model in the clear | 1 | `e + N(0, sigma^2 I)` | see below | **violated** |
| fresh permutation + noise on top (Thomas et al.'s defence) | 1 | the invariant of a noisy view | see below | **violated** |

**Noisy embeddings** (`results/dp_tradeoff.json`; Qwen2.5-0.5B, wikitext-2 test, 4 x 256 tokens, clean ppl
23.67). Noise std is relative to the mean per-coordinate rms of the embedding rows (0.0151). Epsilon is token-level
DP of the Gaussian mechanism at `delta = 1e-6` (analytic, Balle-Wang). The sensitivity is the embedding set's
diameter, in [1.21, 1.56]. The epsilon column uses the lower diameter, which favours the defender.

| noise / rms | ppl | top-1 = clean | epsilon (delta 1e-6) | NN recovery, raw | NN recovery after perm + scale |
|---|---|---|---|---|---|
| 0.03 | 23.73 | 98.8 % | 3.6 x 10^6 | 100 % | 98.7 % |
| 0.1 | 23.78 | 96.4 % | 3.2 x 10^5 | 100 % | 92.1 % |
| 0.3 | 25.29 | 88.4 % | 3.7 x 10^4 | 100 % | 4.0 % |
| 1 | 77.2 | 52.2 % | 3.6 x 10^3 | 100 % | 0 % |
| 3 | 17,279 | 2.0 % | 482 | 99.9 % | 0 % |
| 10 | 22,116 | 0.4 % | 69 | 13.1 % | 0 % |

Reading.

* **Formal DP is vacuous at any useful noise.** Even where the model is destroyed (top-1 agreement 0.4 %),
  epsilon is 69. A conventional epsilon <= 8 needs noise of about 65x the embedding rms. The noise must move one
  token's embedding as far as the diameter of the whole table, and the model cannot survive that.
* **Raw noisy embeddings are inverted by nearest neighbour at 100 %** up to noise 3x the rms. Noise is averaged
  over 896 coordinates.
* **Permutation + noise does defeat the sort-and-match attack at the embedding layer** (4 % at 0.3x rms), at a cost
  of 11.6 points of top-1 agreement. That is the regime of Thomas et al.'s `sigma = 0.01` defence. But:
  * it is not a guarantee (no epsilon), and DeepInvert-style learned attacks are designed for it;
  * the context-aware vocabulary matching, the attack that matters, keeps the following rates at layer 12 against
    noisy views:

    * **100 % at noise 0.01x rms**, where Thomas et al.'s threshold matcher had dropped to ROUGE-L 0.07;
    * 34.5 % at 0.1x rms (greedy, so a lower bound), where one noisy stage already costs 11.7 points of top-1;
    * the learned context-free inverter is flat across noise (8.1 / 8.0 / 7.0 % at 0.01 / 0.1 / 0.3x).

  * the scheme cannot be built anyway (Theorem 5).
* **Noise on the residual stream at layer 12** (the provider carries it onward) costs fidelity quickly. Top-1
  agreement with the clean model / ppl:
  * 0.01x rms: 97.7 % / 23.74;
  * 0.03x: 95.2 % / 23.89;
  * 0.1x: 88.3 % / 24.63;
  * 0.3x: 73.2 % / 30.99.

  Several such stages per pass compound, and pgw's exactness (bit-identical pinned outputs plus Freivalds checks)
  is lost at the first one.

**Bottom line for the middle ground:** every leakage-for-trips option tested gives the provider either the tokens
outright (structured masks, scale masks, small noise) or a model too broken to serve (noise large enough to block
the attacks). There is no useful middle. The trip savings that keep the guarantee are the ones in the first five
rows.

## 6. Literature (2023-2026) and known attacks

Permutation and obfuscation schemes for private LLM inference, and the attacks on them:

| work | mask | what the untrusted party sees | status |
|---|---|---|---|
| **PermLLM** (Zheng, Chen, Han, Zheng, arXiv 2405.18744, 2024) | secret-shared linears with a semi-honest dealer; non-linearities (GeLU, softmax) evaluated **in plaintext on a random permutation** | permuted activations (MLP activations fully permuted; softmax / layer norm get a per-column permutation plus a row shuffle) | "practical security", no information-theoretic guarantee [pub, abstract]. Broken: 97.6-100 % token recovery (Thomas et al.) |
| **STIP** (Yuan et al., arXiv 2312.00025; NDSS 2026) | a fixed secret feature-space permutation baked into the weights (three parties) | `x P` and the permuted weights | formal bound by distance correlation [pub, abstract]. Broken (Thomas et al.). With *public* weights, the permutation can also be read directly off `P^T W P` (Proposition 1) |
| **Centaur** (Luo et al., arXiv 2412.10652; ACL 2025) | permuted parameters, plus SMPC for most of attention | hidden-dimension-permuted states at the non-linearities | broken (Thomas et al.) |
| **GELO** (Belikov & Fedotov, arXiv 2603.05035, 2026) | fresh per-batch invertible mixing `U = A H` for the q/k/v projections only; everything else runs **inside a TEE** | `A H` for a fresh `A` | notes that an orthogonal `A` leaks the Gram matrix `H^T H`, and so uses non-orthogonal mixing or "shield" vectors. Heuristic: ICA / BSS / learned unmixing attacks fail [pub, abstract + intro]. It needs trusted hardware for every non-linearity, so it is outside pgw's threat model |
| **ConjFormer / "Privacy from Symmetry"** (Yukhimchuk, Shulga, Kolar, Takac, arXiv 2606.16461, 2026) | a fine-tuned model that is exactly `O(d)`-equivariant (scalar RMSNorm, orthogonally conjugated weights), plus a fixed secret rotation of the embeddings | the whole forward pass in a rotated basis | cuts nearest-neighbour inversion top-10 from > 35 % to <= 1.3 %; "no formal cryptographic guarantee" [pub, abstract]. By Theorem 4 the server sees the Gram matrix of all rotated states; with public base weights, the rotation is a Procrustes problem. It is the one 2026 design that *does* carry a mask through every layer, by changing the model so that the mask group is `O(d)`. What that buys is leakage = Gram matrices, not zero |
| **Cascade** (arXiv 2507.05228, 2025) | token sharding across nodes | a subset of the tokens per node | needs non-colluding nodes [pub, abstract], so it is outside pgw's model |

Attacks:

* **Thomas, Zahran, Choi, Potti, Goldblum, Pal**, "An Attack to Break Permutation-Based Private Third-Party
  Inference Schemes for LLMs", arXiv 2505.18332 (ICML 2025 companion: "Hidden No More") [pub, read in HTML v1].
  * **Method.** Sequential vocabulary matching. At each position, try candidate next tokens in proposal order,
    compute each candidate's hidden state on the recovered prefix, and match it to the observed state (sorted-L1
    distance for hidden-dimension permutations). Our `vocab_matching` is this attack, adapted to fresh per-token
    masks and to the invariants of Theorem 4.
  * **Recovery.** On Gemma-2-2B and Llama-3.1-8B, layers 1-32: unpermuted 99.7-100 %, hidden-dimension
    permutation > 99 %, factorised-2D 97.6-99.9 %.
  * **Defences.** Gaussian noise `sigma = 0.01` plus permutation cut their attack to ROUGE-L 0.07 with no
    downstream loss; they call this "necessary but not sufficient". Their matcher uses an L1 threshold, so section
    3 tests learned and nearest-match attacks against noisy views.
* **Dong et al.**, "Depth Gives a False Sense of Privacy: LLM Internal States Inversion", USENIX Security 2025
  (arXiv 2507.16372) [pub, abstract]. Inverts deep-layer states, recovering prompts of up to 4112 tokens. Tested
  against quantisation, dropout, noisy embeddings and Laplace DP.
* **DeepInvert** (Huang, Hong, Wei, arXiv 2608.04477, 2026) [pub, abstract]. Semi-supervised embedding inversion
  against obfuscation and DP-noise defences (ObfusLM, SentinelLMs, TextObfuscator, DPNR): 73.5 % top-1 against
  ObfusLM, against 26.2 % for the previous best attack. Finds that "schemes that preserve enough signal for
  downstream utility also retain sufficient structure for accurate inversion".
* **Embedding and output inversion:**
  * vec2text (Morris et al., EMNLP 2023): text embeddings reveal almost all of the text;
  * Language Model Inversion (Morris et al., ICLR 2024): prompts recovered from next-token distributions;
  * KV-cache leakage ("Shadow in the Cache", arXiv 2508.09442, 2025) [pub, unverified: search summary].

Theory used:

* **Abadi, Feigenbaum & Kilian**, "On hiding information from an oracle" (JCSS 1989). One-oracle instance hiding
  exists only for functions in `NP/poly cap coNP/poly`. It is the complexity-theoretic cousin of Theorem 6, which is
  a cost statement about easy functions under affine decoding.
* **Anselone & Korevaar**, "Translation invariant subspaces of finite dimension" (Proc. AMS 15, 1964): Theorem 6
  over `R^n`.
* **Balle & Wang**, "Improving the Gaussian mechanism for differential privacy" (ICML 2018): the analytic Gaussian
  epsilon of section 5.
* **Ishai & Kushilevitz** (FOCS 2000) and Applebaum, Ishai & Kushilevitz: information-theoretic randomised
  encodings. They are the way out of Theorem 6: the server evaluates a *garbled* circuit that the client prepared,
  at an offline cost of at least the circuit size per evaluation. That is the GC row of
  `consumer-crypto-alternatives.md` (34-850 GB per token at 7B).

## 7. Recommendation

1. **Do not build structured masks of any kind** (permutation, shift, scale, rotation, or compositions, with or
   without noise) into pgw.
   * They cannot be made zero-leak: Theorems 1, 2 and 4.
   * They cannot even be carried through public weights except as a scalar, which leaks the normalised state:
     Theorem 5.
   * Where they can be evaluated, they leak the tokens: section 3.
   * Adding them would replace an information-theoretic guarantee with a heuristic that the 2025-26 literature has
     already broken.
2. **Treat 2L trips per pass as final for sequential Qwen/Llama under pgw's guarantee.** Theorem 6 extends
   `consumer-round-trips.md` section 5 from "the server's answer is the stage function" to "any server computation
   with pgw-style decoding". fused2 with the folded head and a local `qkv0` meets it. Further trip savings must come
   from the levers that keep the guarantee:
   * parallel blocks (`L + 1`; a model-team decision);
   * speculation;
   * placement (an RTT in the metro);
   * a client that holds some linears.
3. **Small exact polish (bytes and client work, not trips):**
   * RoPE can run on the provider: it is linear and positions are public. That saves a little client work.
   * The public template prefix's states can ship with the model pack.
4. **For co-designed models:** if a future model is built for private inference, the exact-structure frontier is
   *exponential polynomials* (Theorem 6). But polynomial activations move the layer's work to the client (via
   per-token `d_out x n` decoding matrices). Parallel blocks are the cheaper architectural lever, and they keep
   exactness.
5. **Document the negative result in `SPEC.md`'s threat-model notes.** Customers will ask about permutation-based
   "fast private inference" products: those leak the prompt (section 3, and Thomas et al. 2025), and pgw's
   2-trips-per-layer cost is the price of not leaking.

## 8. Confidence and limits

| claim | confidence | why |
|---|---|---|
| Theorems 1-3, Lemma 1, Theorem 6 (including its ring bound) | high | elementary proofs; Theorem 6 uses Anselone-Korevaar (over `R^n`) and Fourier / `F_2`-rank arguments (finite case); the ranks were checked numerically |
| Theorem 4 (equivariance groups) | high for SiLU, exp, ReLU and the Gram matrix; medium-high for softmax and RMSNorm | the softmax and RMSNorm proofs are sketched (log-affine image; ray / sphere argument); each step is standard |
| Theorem 5 for Qwen2.5-0.5B | high | the certificate is exact up to float64 round-off, with a margin of 10^9. For other models, rerun `theory_checks.py`: generic weights satisfy the hypothesis |
| the scope of "no exact zero-leak saving" | high *within pgw's decoding class* (affine decoding plus a cheap client step) | non-affine client decoders with large offline material (garbled circuits / randomised encodings) do escape, at the GC row's cost; that is not a structure "in the layer" |
| 100 % embedding-view recovery | high | 7663 / 7663 victim tokens; the exact matching margin is 0.89 median |
| vocabulary-matching rates | high for layers 1 and 12 (396 tokens); medium elsewhere (198 tokens, 6 prompts) | small samples, but the true-token distance (~1e-6) is far below the nearest wrong candidate (> 0.048), so the rate is set by proposal coverage, not by ambiguity |
| context-free attacks (dictionary, learned) | low as *estimates of the leak* (deliberately cheap: 32k training tokens, 1-minute MLPs) | lower bounds only; DeepInvert-style semi-supervised training would do better |
| DP numbers | medium | one model, 1020 predictions; epsilon assumes the noise is the only mechanism (no composition across layers or tokens, which only makes it worse) |

Not done:

* 7B / 32B attacks (CPU-only constraint); the literature's 8B results match the 0.5B ones;
* a vocabulary-matching run against a *Gram-matrix* (rotation) view;
* DeepInvert-style attacks on the noisy views;
* a general lower bound for **non-affine** decoders with bounded offline material (an open question; garbled
  circuits are the known upper bound).

## 9. Reproduction

All commands run from `pgw/research`. CPU only; the models and datasets come from the local HF cache.

| file | what it is |
|---|---|
| `structured_masks/qwen_ref.py` | explicit Qwen2 forward (float32): stage capture, an incremental "candidates after a cached prefix" step, pluggable non-linear stages, residual noise hook; shares tensors with the HF model |
| `structured_masks/invariants.py` | mask samplers, the best-case masked evaluation of each stage (`MaskedStages`: exact), maximal invariants (`canon_*`, `gram`) |
| `structured_masks/attacks.py` | the four attacks: `embedding_match`, `knn_dictionary` / `vocab_dictionary`, `learned_inversion`, `vocab_matching` |
| `structured_masks/run_attacks.py` | the experiment of section 3: `python -m structured_masks.run_attacks --skip-vm` and `--only-vm --out structured_masks/results/attacks_vm.json` (about 1-2 h each on 2 busy cores) |
| `structured_masks/dp_tradeoff.py` | section 5: `python -m structured_masks.dp_tradeoff` |
| `structured_masks/theory_checks.py` | the permutation certificate (Theorem 5) and the translate-span ranks (Theorem 6): `python -m structured_masks.theory_checks` |
| `structured_masks/tests/test_structured_masks.py` | `python -m pytest structured_masks/tests -q` (17 tests; `PGW_SM_REAL=1` adds the real 0.5B checks) |
| `structured_masks/results/*.json` | raw results: `attacks.json`, `attacks_vm.json`, `dp_tradeoff.json`, `theory_checks.json` |

What the tests check:

* the reference forward equals transformers' Qwen2 (a tiny random config; the real 0.5B with `PGW_SM_REAL=1`,
  max |dlogit| 4e-5 measured);
* the incremental candidate step equals the full forward for every stage and layer;
* the best-case masked scheme is **exact** (the server evaluates the true RMSNorm / softmax / SiLU*up on fresh
  masked views, every stage of every layer, and the client decodes to the same logits);
* every invariant removes its mask and separates distinct orbits;
* the attacks recover tokens on the tiny model;
* the circulant ranks match Theorem 6 (affine 2, `x^2` 3, `x^3` 4, delta full);
* the analytic Gaussian epsilon is calibrated.
