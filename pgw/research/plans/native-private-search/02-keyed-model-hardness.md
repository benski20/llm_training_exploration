# 02 — Can a keyed model reduce to a real hardness assumption?

Angle: the provider hosts a secretly transformed network and runs it natively; the client holds a small key.
Question: is there any version whose security reduces to a stated hardness assumption?

**Short answer: no construction found, and a structural reason why.** For a public base model on the stock
architecture, every exact keyed-model variant I could construct is BROKEN, and the break does not need key
recovery. The hardness assumptions that live in real linear algebra (CLWE, robust subspace recovery, code
equivalence, permuted kernel) each fail to attach, for reasons given per assumption below. What is left is
one LEAKY notion with an exact leakage function (only meaningful for a private model) and two OPEN side
questions that do not rescue the main goal.

Status of the evidence: the two propositions in section 1 are proof sketches, not full proofs. One numeric
experiment was run (section 3). Paper claims are taken from abstracts unless stated; I did not read the full
texts of the 2026 obfuscation papers. The Qwen2.5-7B attention shape used in the counts (28 query heads,
4 KV heads, head dim 128) is from memory and should be checked against the config.

---

## 1. The structural argument

A keyed model is a private-key homomorphic encryption scheme for one function, with the extra constraint
that `Eval` is a stock float forward pass. FHE shows such schemes exist in principle, so any impossibility
has to come from the restricted operation set. It does, in three steps.

### 1.1 Linear layers are free; every nonlinearity has a small equivariance group

A mask passes a layer natively only if the nonlinearity is equivariant to it. For the stock ops:

| Op | Masks it commutes with | Invariants the provider still sees |
|---|---|---|
| SiLU, elementwise | permutations only (SiLU is not homogeneous, so no scalings) | sorted multiset of pre-activations |
| SwiGLU `silu(Wg x) * (Wu x)` | permutation, plus nonzero scaling on the linear branch only | sorted gate pre-activations |
| softmax attention | per-row additive shift; per-head GL on Q/K restricted to maps commuting with RoPE; per-head GL on OV | the attention scores themselves, per head |
| RMSNorm (gain folded) | O(d) rotation and positive scale | norms and all inner products |
| ReLU (not in Qwen) | positive monomial matrices | sign pattern |

The large continuous freedoms (O(d) on the residual stream, GL(d_head) inside QK and OV) sit exactly where
no nonlinearity acts. They change the basis of a linear map and cancel in the product (`W_O W_V`,
`W_Q^T W_K`), so they hide nothing that enters a nonlinearity.

### 1.2 Proposition A: signal-carrying neurons are noise-free (proof sketch)

Let a layer compute `a = silu(u(h) + V r)` elementwise, where `h` is the plaintext state and `r` is
per-request randomness, and suppose some linear map `L` (the next layer, or the client) satisfies
`L a = F(h)` for all `r`. Translates and dilates of a non-polynomial analytic activation along distinct
directions are linearly independent as functions (ridge-function independence). The only exception for SiLU
is `silu(t) - silu(-t) = t`, which gives a linear pass-through and no nonlinearity. So every neuron that
contributes nonlinearly to the decoded signal has `V_j = 0`: its pre-activation is a deterministic function
of the plaintext prefix.

Checks against the brief's suggested loopholes:

- **Discrete randomness.** The same independence argument applied in `h` shows discrete `r` can only
  permute neurons within groups that share a weight direction. The sorted multiset is unchanged.
- **Randomness cancelled by the client after a linear last step.** It would have to ride the residual stream
  unread through every block. RMSNorm reads the whole vector norm, so any extra residual dimension changes
  the normalisation of the real part. Stock RMSNorm therefore forbids hidden residual dimensions, and with
  them decoy neurons and decoy heads (they would have nowhere to write). The exact function-preserving
  transforms of the stock architecture are the symmetry group and nothing more.
- **SwiGLU linear branch.** Noise there is multiplied by the signal-dependent gate, so the client cannot
  cancel it; only duplicated neurons with opposite noise cancel, and duplicates are visible.
- **Softmax shift.** A per-row offset is ignored, but scores modulo the row shift are still deterministic.
- **RoPE.** Only a global position shift is a symmetry; it hides nothing.
- **Piecewise-linear regions (ReLU).** First-order noise is gated by the activation pattern; cancellation for
  all patterns forces each noise weight to zero.
- **Periodic activations escape the lemma.** With `cos` features, CLWE gives a hidden direction along which
  the function is invariant under a discrete lattice of shifts, and the Jacobian attack does not find it.
  This is a real hole in objection 4 as stated. It does not help: see 1.3.

Limits of the proposition: it assumes exact correctness and a linear decoder. For approximate correctness
the noise must stay within what the model tolerates (a few percent), which is far below the distance between
candidate plaintext states, and it averages out over 18944 neurons times 28 layers. I have no proof for
arbitrary cheap nonlinear decoders; that would amount to ruling out efficient HE over this operation set.

### 1.3 Proposition B: stripping randomness needs no Jacobian, and determinism plus a public function is a dictionary attack

Objection 4 in the brief is stronger than stated. If the model ignores the randomness at some layer, the
provider does not need to find the ignored subspace. It takes that layer's activations as the ciphertext.
They are a deterministic encoding of the prefix. If the model never removes the randomness, Proposition A
applies at the first nonlinearity.

So the provider always holds values of the form `g(x_1..x_i)` where `g` is a public function (the public
model's gate pre-activations or attention scores) up to an invariant from the table in 1.1. A causal LM adds
one token per position, so the provider recovers the prompt token by token: try all 152k vocabulary entries
at position `i`, compare the invariant. Cost for Qwen2.5-7B: one batched forward of the first block over the
vocabulary per token, well under a second on the provider's own GPU. Generated tokens fall the same way.

This is the attack of Thomas et al. (sorted matching on permuted hidden states) in its general form. It works
without recovering the key and without identifying which neurons correspond to which.

---

## 2. Constructions and verdicts

Compute and wire are for Qwen2.5-7B. "Native" means about 1x the plaintext forward pass.

### C1. Full symmetry-group key on the public model — BROKEN

- Client sends rotated embeddings `Q e(x)` (3584 fp16 values, 7 kB per token) or permuted token ids.
  Provider holds all weights conjugated by the key. Rounds: one per request if sampling is server-side.
  Compute: native.
- Key space, per the symmetry group: O(3584) has 6.4M real dimensions; neuron permutations give
  log2(18944!) = 242k bits per layer, 6.8M bits total; linear-branch scalings 530k reals; OV maps
  4 x 128^2 per layer, 1.8M reals; RoPE-commuting QK maps about 14k reals. Roughly 9M real parameters.
- Key-space size is irrelevant. Attack 1 (ciphertext only, no key): Proposition B. Attack 2 (weights only):
  `Wg' = P Wg Q^T`, so match rows by norm, solve `Q` by least squares or Procrustes, refine once, then read
  off the scalings and per-head maps by linear solves. At 7B this is one 18944 x 3584 least-squares problem
  per layer: seconds to minutes on one machine. Attack 3 (ciphertext only, no weights): `Q` preserves norms
  and inner products, so embedding norms and the Gram matrix of the sequence identify tokens against the
  public table.

### C2. Decoy neurons, decoy residual dimensions, fresh per-request randomness — BROKEN

- Client sends `A e(x) + B r` in a widened residual space; provider hosts a widened model (2x residual and
  2x MLP width would be about 4x MLP cost).
- On stock RMSNorm it cannot be built exactly at all (1.2). On a modified architecture with a subspace-aware
  norm, three independent breaks:
  1. Proposition A: real neurons are noise-free, so any two positions with the same token (certain to
     occur) agree exactly on the real coordinates and differ on decoys. Collisions reveal the real set.
  2. Counting obstruction against the only relevant hardness result. Real neurons must read from a
     d-dimensional subspace; decoy neurons must write into its (D-d)-dimensional complement. Hardt-Moitra
     recover a subspace efficiently when it holds more than a dim/ambient fraction of the points. Hiding the
     real rows needs real fraction < d/D; hiding the decoy columns needs decoy fraction < (D-d)/D. The two
     fractions sum to 1, so both cannot hold. The attacker takes whichever side is at or above threshold.
  3. Proposition B on the real part once isolated.

### C3. Per-request re-keying by the provider — BROKEN (pointless)

- Client sends a re-keying map `Delta = Q_old Q_new^T` as a product of k Householder reflections
  (k = 64: about 0.5 MB); provider updates every weight matrix. Compute is feasible, roughly parameter count
  times k operations.
- The provider must hold the re-keyed weights in the clear to run natively. With a public model the new key
  is read off the weights each time. With a private model the provider knows every `Delta`, so all requests
  reduce to one unknown key. Hiding `Delta` under a linearly homomorphic scheme leaves encrypted weights,
  and the nonlinearity then needs the plaintext: this is objection 6 or 8 again.

### C4. LWE-style noise absorbed by the network — BROKEN as a native scheme

- Without modular reduction, `c = A h + e` with small `e` is noisy linear regression; there is no hardness.
  Weight noise at quantisation level (`W' = P W Q^T + E`, a few percent) breaks norm sorting, but `Q` still
  satisfies the linear relations `A'_l Q = Q A_l` for the Gram matrices of every reading matrix; with about
  200 matrices sharing one `Q` the least-squares solution is robust. I did not run this variant; I expect it
  to work and estimate minutes on a GPU at 7B.
- With real LWE (integer ciphertexts mod q), linear layers are homomorphic and GPU-friendly, but decrypting
  before the nonlinearity is "inner product with the secret, then a periodic function". A neuron that does
  this has the key as its weights. Doing it without revealing the key is programmable bootstrapping, about
  1M per token: objection 8.
- No stock activation (SiLU, SwiGLU gating, softmax, RMSNorm) has homomorphic structure for an LWE encoding.

### C5. CLWE-hidden invariance with periodic features (after Goldwasser et al.) — construction exists, USELESS here

- First layer `cos(2 pi <g_j, c>)` with rows `g_j` drawn from the CLWE distribution with secret direction
  `s`. The client adds random integer multiples of `s/gamma` to its input. Under CLWE the provider cannot
  find `s` from the weights. SOUND as a statement about the weights.
- It hides a property of the weights, not the data. The features are unchanged by the shift, so they are a
  deterministic encoding of the token (Proposition B). It also needs a non-stock activation.

### C6. Secret-basis private model as deterministic encryption — LEAKY (exact leakage), heuristic key hiding

- Only applies if the base model is private, or fine-tuned far enough that weight alignment fails. That
  departs from the goal (off-the-shelf public model).
- Exact leakage with a rotation key, even if the weights revealed nothing: `L(x) = Gram matrix of the
  embedded sequence` across all requests. That is the token-equality pattern plus every pairwise embedding
  similarity. Known-plaintext: d = 3584 known tokens give `Q` by least squares.
- Token equality alone is a substitution cipher over a 152k alphabet; frequency analysis with a language
  prior applies (Naveed et al. for the database analogue). Deterministic-encryption definitions require
  each message to have high min-entropy given the others. Token streams have a few bits of conditional
  entropy per token, so the notion is nearly empty here.
- Objection 2 (customers' copies are symmetry-related; adapters can be re-learned) is unaddressed.

### C7. Hide the match with code-equivalence, permuted-kernel or tensor-isomorphism hardness — does not attach

- Matrix code equivalence (MEDS) is hard because only the span of the code is given, with general linear
  maps on three sides, over a finite field. In a network the hidden index of a layer admits only monomial
  maps (elementwise nonlinearity), and attention heads cannot be mixed (softmax is per head), so there is
  no third general linear action. The problem is simultaneous orthogonal conjugation of fully known
  matrices, which is linear algebra.
- Permuted kernel is hard because only a few kernel constraints are known. Here the whole permuted matrix is
  given with generic real rows.
- Shuffled regression with noise is hard for permutation recovery at low SNR, but the Gram matrix is
  permutation-invariant, so the permutation can be skipped.

### C8. Indistinguishability obfuscation — not feasible

- General virtual-black-box obfuscation is impossible (Barak et al.). iO exists from well-founded
  assumptions (Jain-Lin-Sahai) but gives input privacy only through re-encryption programs with
  puncturing-style proofs, at costs far beyond FHE. No implementation is near this function class.

---

## 3. Experiment

Script: `/tmp/claude-0/-home-user-llm-training-exploration/ccb74ae1-1118-5730-a172-4d0053661708/scratchpad/keyed/attack.py`

Setup: one pre-norm block (RMSNorm, one-head causal attention, SwiGLU), random weights, vocabulary 5000,
d = 128, MLP width 676 (same 5.28 ratio as Qwen), 48-token prompt. Key: residual rotation, neuron
permutation, linear-branch scaling with signs, general linear maps on QK and OV. Hosted weights and client
embeddings rounded to fp16. No RoPE.

| Attack | Uses | Result |
|---|---|---|
| Dictionary on sorted gate pre-activations | public model + observed activations, no key | 48/48 tokens; correct candidate error 6.6e-3, runner-up 0.20 |
| Key recovery (norm match, least squares, 3 refinement passes) | public and hosted weights only | permutation 676/676; rotation max error 2.6e-5; scalings and head maps to 1e-4 relative; 0.04 s |
| Decode embeddings with recovered rotation | recovered key | 48/48 |
| Embedding-norm lookup | ciphertext only, no weights | 22/48 at fp16 |

Notes. Norm matching alone got 612/676 rows under fp16 rounding; the refinement pass was needed. The norm
lookup is weak here because norms of random 128-dimensional vectors concentrate; the Gram matrix would do
better and I did not test it. Random weights are the hard case for the attacker; trained weights have more
structure.

---

## 4. Literature

Hardness assumptions
- Bruna, Regev, Song, Tang. *Continuous LWE.* STOC 2021. https://arxiv.org/abs/2005.09595 — quantum
  reduction from worst-case lattice problems to CLWE (real-valued samples, label mod 1).
- Gupte, Vafa, Vaikuntanathan. *Continuous LWE is as Hard as LWE.* FOCS 2022. https://arxiv.org/abs/2204.02550
  — classical reduction from LWE.
- Goldwasser, Kim, Vaikuntanathan, Zamir. *Planting Undetectable Backdoors in Machine Learning Models.*
  FOCS 2022. https://arxiv.org/abs/2204.06974 — white-box undetectable backdoor in random Fourier feature
  networks under CLWE. Hides a weight property; periodic activation.
- Hardt, Moitra. *Algorithms and Hardness for Robust Subspace Recovery.* COLT 2013.
  https://arxiv.org/abs/1211.1041 — efficient above a d/n inlier fraction; small-set-expansion hard below.
  Worst-case hardness.
- Mao, Wein. *Optimal Spectral Recovery of a Planted Vector in a Subspace.* 2021.
  https://arxiv.org/abs/2105.15081 — spectral threshold n rho << sqrt(N), low-degree evidence above it.
- Zadik, Song, Wein, Bruna. *Lattice-Based Methods Surpass Sum-of-Squares in Clustering.* COLT 2022.
  https://arxiv.org/abs/2112.03898 — LLL solves a noiseless planted problem below the low-degree bound; a
  warning against trusting such bounds for exact real-valued planted structure.
- Pananjady, Wainwright, Courtade. *Linear Regression with an Unknown Permutation.* 2016.
  https://arxiv.org/abs/1608.02902 — SNR thresholds for permutation recovery.
- MEDS, LESS, permuted kernel: cited from memory, not looked up in this session.

Attacks on permutation and rotation schemes
- Thomas et al. *An Attack to Break Permutation-Based Private Third-Party Inference Schemes for LLMs.* 2025.
  https://arxiv.org/abs/2505.18332 — near-perfect prompt recovery from permuted hidden states on Gemma 2 and
  Llama 3.1; reported to break PermLLM, STIP and Centaur.
- *Hidden No More: Attacking and Defending Private Third-Party LLM Inference.* ICML 2025.
  https://icml.cc/virtual/2025/poster/45330 — same attack line; the proposed defence is multi-party.
- Yuan et al. *Secure Transformer Inference Protocol (STIP).* https://arxiv.org/abs/2312.00025 — notes that
  with public weights the permutation is solvable from the weights.
- *Vulnerabilities in Partial TEE-Shielded LLM Inference with Precomputed Noise.* 2026.
  https://arxiv.org/abs/2602.11088 — recovers secret permutations and weights.
- Li et al., ACL 2026. https://aclanthology.org/2026.acl-long.1341.pdf — aligns differently shuffled
  activations to a common permutation.

Recent defences (abstracts only)
- Yukhimchuk, Shulga, Kolar, Takáč. *Privacy from Symmetry: Orthogonally Equivariant Transformers.* 2026.
  https://arxiv.org/abs/2606.16461 — O(d)-equivariant architecture with fine-tuning; evaluated against
  nearest-neighbour inversion only; no formal definition in the abstract. Corresponds to C6.
- Belikov, Fedotov. *Good-Enough LLM Obfuscation (GELO).* 2026. https://arxiv.org/abs/2603.05035 — fresh
  per-batch mixing, applied and removed inside a TEE. Needs trusted hardware.
- Lin et al. *Towards Privacy-Preserving LLM Inference via Covariant Obfuscation (AloePri).* 2026.
  https://arxiv.org/abs/2603.01499 — joint data and weight transform, empirical resistance, no reduction
  stated in the abstract.

Model extraction and identifiability
- Carlini, Jagielski, Mironov. *Cryptanalytic Extraction of Neural Network Models.* CRYPTO 2020.
- Canales-Martínez et al. *Polynomial Time Cryptanalytic Extraction of Neural Network Models.*
  EUROCRYPT 2024. https://eprint.iacr.org/2023/1526
- Carlini et al. *Polynomial Time Cryptanalytic Extraction of Deep Neural Networks in the Hard-Label
  Setting.* https://eprint.iacr.org/2024/1580

Weaker notions and obfuscation
- Naveed, Kamara, Wright. *Inference Attacks on Property-Preserving Encrypted Databases.* CCS 2015.
  https://www.microsoft.com/en-us/research/publication/inference-attacks-property-preserving-encrypted-databases/
- Bellare, Boldyreva, O'Neill (deterministic encryption, CRYPTO 2007); Pandey, Rouselakis
  (property-preserving encryption, EUROCRYPT 2012); Barak et al. (impossibility of obfuscation, CRYPTO 2001);
  Jain, Lin, Sahai (iO from well-founded assumptions, STOC 2021): cited from memory, not looked up.

---

## 5. Ranked list

Nothing in this family is worth a prototype as a security mechanism.

| Rank | Construction | Verdict | Speed | Why |
|---|---|---|---|---|
| 1 | C6 secret-basis private model | LEAKY, heuristic | native, 50+ tok/s | Only variant with a statable leakage function; the leakage (Gram matrix, token equality) is close to fatal and it needs a private model |
| 2 | C1 symmetry key on public model | BROKEN | native | Broken three ways in under a second of provider compute |
| 3 | C2 decoys and per-request noise | BROKEN | about 4x slower | Not constructible on stock RMSNorm; counting obstruction otherwise |
| 4 | C3 provider re-keying | BROKEN | native plus re-key | Key visible in the re-keyed weights |
| 5 | C4 native LWE noise | BROKEN natively | linear layers only | Collapses to bootstrapping at each nonlinearity |
| 6 | C5 CLWE periodic features | sound but useless | n/a | Hides weights, not data |
| 7 | C8 iO | infeasible | n/a | |

Recommendation for the search: stop looking for a keyed model that is exact and native on a public base
model. The useful output of this angle is the pair of propositions, which say where any future candidate
must differ: it must keep nonlinearity inputs hidden from the provider (which means masks or ciphertexts and
therefore interaction or bootstrapping), or it must make the function itself non-public.

Open questions, neither of which rescues the goal on its own:
1. A full proof of Proposition A for approximate correctness and for cheap nonlinear decoders.
2. Average-case hardness of finding a planted subspace below the Hardt-Moitra threshold with generic real
   outliers. Relevant only for non-stock architectures, and the counting obstruction in C2 already blocks
   the natural use.
