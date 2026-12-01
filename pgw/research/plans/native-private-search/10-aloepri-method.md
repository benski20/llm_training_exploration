# AloePri (arXiv 2603.01499): method extraction and assessment

**Verdict for our search: BROKEN in my assessment (by an algebraic argument I did not run), LEAKY at the very best.**
It is a fixed secret re-keying of a public model. Its formal guarantee is numerically vacuous, its experiments use
only non-adaptive attacks, and the FFN weights carry no noise and leak the key through a subspace invariant.

## 0. What I read

- Paper: "Towards Privacy-Preserving LLM Inference via Covariant Obfuscation (Technical Report)", arXiv:2603.01499
  **v2, 30 Mar 2026**, cs.CR. The id resolves to the right paper.
- Authors: Yu Lin, Qizhi Zhang, Wenqiang Ruan, Daode Zhang, Jue Hong, Ye Wu (ByteDance); Hanning Xia, Yunlong Mao,
  Sheng Zhong (Nanjing University).
- I read the full PDF text (28 pages: sections 1 to 9, appendices A to D) via `pdftotext`. Figures were read only as
  text labels and captions (Figs 3 to 5 are plots; I have their captions and the prose describing them, not the curves).
- No code repository is linked in the paper. A later paper (DeepInvert, below) states AloePri has no open-source
  implementation.
- Labels below: **[read]** = stated in the paper; **[inferred]** = my deduction; **[mine]** = my own analysis, untested.

## 1. Threat model (sections 3.1, 3.2, 5.1)

- **Parties [read]:** two. A client with private prompts, and a cloud LLM server. There is no separate model owner:
  the *client* takes an open-source model, obfuscates it offline, and uploads the obfuscated model to the server
  (Fig. 1). So the server hosts one dedicated obfuscated model per client key.
- **Base model [read]:** public ("open-sourced model"). The attacks explicitly compare plaintext and obfuscated
  weights. Section 8 mentions a private-model variant (server sends FHE-encrypted or TEE-held weights for the client
  to obfuscate) as future work only.
- **Server [read]:** honest-but-curious. "The attacker can access the model and observe the service's inputs and
  outputs", knows the mechanism, can train inversion models, and can collect token frequencies over time.
  Active attackers are not considered.
- **What the server sees per request [read + inferred]:** the obfuscated prompt as *text* (client tokenises, maps each
  token through the secret table, detokenises, sends text; the server re-tokenises), every hidden state, attention
  score and logit of the obfuscated model, and the obfuscated output tokens. One round, no client work per token
  beyond a table lookup.
- **Key [read]:** fixed. One vocabulary permutation tau and one set of key matrices, chosen once offline. Token
  obfuscation is deterministic; the paper itself calls the ciphertext a substitution cipher (App. D.1).
- **Security goal [read]:** explicitly *not* worst-case: "adjustable security for constrained attackers in real-world
  scenarios, rather than offering ideal-world security guarantees against worst-case attackers" (5.1 Remark).

## 2. Construction (section 5, Algorithms 1 and 2)

Row-vector convention: hidden state x is a row, layers are x W.

### 2.1 "Covariant" (section 4.1)
A covariant obfuscation of f: X x Theta -> Y is a tuple (phi_X, phi_Theta, phi_Y, psi_Y, f~) with
- commutation: E[d(f~(phi_X(x), phi_Theta(theta)), phi_Y(f(x, theta)))] <= e_C (obfuscation error), and
- de-obfuscation: psi_Y o phi_Y = id.

That is: obfuscate data and weights together so that inference commutes with obfuscation up to error e_C.
Data-only obfuscation is the special case phi_Theta = id. Theorems 1 to 3 give sequential (e <= M_g e_1 + e_2, M_g
Lipschitz), parallel and residual-sum composition (e <= e_1 + e_2). These are correctness statements, not security.

### 2.2 Key matrices (Algorithm 1)
Parameters: hidden size d, expansion h (default 128), coefficient lambda (default 0.3).
- Init: U uniform in O(d); V ~ N(0, 1/d) entries, d x d; **B = U + lambda V** (invertible, *not* orthogonal).
  E = E1 E2 with E1 d x h/2, E2 h/2 x h (so E is d x h, rank h/2). F = F1 F2 with F1 h x h/2, F2 h/2 x d (h x d,
  rank h/2). Z uniform in O(d + 2h).
- KeyMatGen: C in R^{d x h} drawn from the null space that makes C F = 0. **P^ = [B C E] Z**, size d x (d + 2h).
- InvKeyMatGen: D in R^{h x d} drawn so that E D = 0. **Q^ = Z^T [B^-1 ; F ; D]**, size (d + 2h) x d.
- Then P^ Q^ = B B^-1 + C F + E D = I_d for *any* P^ and *any* Q^ from the same base.
- So the hidden width grows from d to **d' = d + 2h** (+256 by default); every hidden state is x~ = x P^.
- **[inferred]** One base (B, E, F, Z) must be shared by everything that reads or writes the residual stream, or the
  residual sum would not decode. Per-matrix freshness is only in C (writers) and D (readers), each of rank at most
  h/2 = 64. The paper says "a set of key matrices" and does not state per-layer versus shared explicitly.
- The paper's null-space wording (columns of C from null(F^T), rows of D from null(E)) is dimensionally sloppy; the
  conditions C F = 0, E D = 0 are what the identity needs **[inferred]**.

### 2.3 Vocabulary, embedding, head (5.2.2)
- tau uniform in S_n, Pi its permutation matrix. Client-side token table maps V[i] to V[tau[i]].
- Noise: W*_e = W_e + alpha_e E_embed, W*_h = W_h + alpha_h E_head, i.i.d. Gaussian entries with standard deviation
  sigma_e (resp. sigma_h) = the standard deviation of the entries of W_e (resp. W_h). Defaults **alpha_e = 1.0,
  alpha_h = 0.2** (alpha_e = 0.5 for Llama3-8B). So embedding noise is as large per entry as the embedding itself.
- **W~_e = Pi W*_e P^_embed**, **W~_h = Q^_head W*_h Pi^T**.
- **Noise is added only to the embedding and head weights, once, offline.** It is baked into the weights; nothing
  random happens per request. No other weight is noised.

### 2.4 Attention (5.2.3, Algorithm 2), per head i with key/value head eta(i)
- W~_q = Q^_q W_q R^ H^ Z^_block ; W~_k = Q^_k W_k R^ H^-1 Z^_block^T (as printed)
- W~_v = Q^_v W_v U^_vo ; W~_o = U^_vo^-1 W_o P^_o
- R^: block-diagonal 2x2 rotations with angles uniform in (0, 2 pi], one per RoPE pair (commutes with RoPE).
- H^: per-RoPE-pair scalar s_i on queries, 1/s_i on keys.
- Z^_block: permutation of whole RoPE 2x2 blocks inside windows of size at most beta = 8; window sizes sampled with
  softmax weights from RoPE frequency differences (gamma = 1e3). Blocks of different frequency do not commute with
  RoPE, so this is **approximate**; it is the stated source of e_attn.
- U^_vo: dense Gaussian N(0, 1/d_head) invertible d_head x d_head.
- Inter-head permutation: tau_kv in S_{m_kv} and tau_group in S_{m/m_kv} (GQA-aware). MLA gets "another set of
  invertible transformations", not specified.
- Result: attention *scores* equal the plaintext scores up to head order and the block-permutation error; value path
  output is exactly (attention output) P^_o.
- **[inferred]** For score invariance the same block permutation must act on q and k; the printed Z and Z^T is a
  typo or a convention I could not resolve.

### 2.5 FFN (5.2.4)
- W~_gate = Q^_gate W_gate Z^_ffn ; W~_up = Q^_up W_up H^_ffn Z^_ffn ; W~_down = Z^_ffn^-1 H^_ffn^-1 W_down P^_down
- Z^_ffn uniform permutation of the d_ffn neurons, H^_ffn random diagonal scaling (distribution not given).
- The gate branch gets permutation only (SiLU does not commute with scaling). **So the server computes the true gate
  pre-activations x W_gate, merely permuted by a fixed neuron permutation.**
- MoE router: normalise each expert's router vector, then W~_router = Q^_router W'_router Z^_router (expert shuffle).

### 2.6 RMSNorm (5.2.5)
- Replace the norm weight by the scalar kappa = E[ ||x P^|| / ||x|| ] (x assumed Gaussian), and fold the original
  diagonal weight into the adjacent linear layer before obfuscating it.
- Only approximately covariant because P^ is not an isometry (B non-orthogonal, extra columns). Fig. 4: at
  lambda = 3 accuracy collapses in bf16 because hidden norms grow and overflow.

### 2.7 Online (5.3)
Client: tokenise, map through the table, detokenise, send. Server: ordinary vLLM/SGLang serving of the obfuscated
checkpoint. Client: map output back. Nothing is done to hidden states at inference time. Optional, not used in the
experiments as far as I can tell: token-substitution DP (RANTEXT-style) before the mapping.
**[inferred]** Detokenise then re-tokenise of a permuted token string is not guaranteed to round-trip under BPE; the
paper does not discuss it.

## 3. Results

- **Models [read]:** Qwen2.5-14B-Instruct, Qwen3 14B/32B, Llama3-8B, DeepSeek-R1-Distill-Qwen 14B/32B,
  Qwen3-MoE 30B-A3B, DeepSeek-V3.1-Terminus 671B. bf16, vLLM 0.9.1, temperature 0.65.
- **Accuracy [read]:** Table 2 (Qwen2.5-14B): SST2 97.25 -> 97.13, MMLU 81.95 -> 80.61, PIQA 77.45 -> 75.23,
  IFEval 77.09 -> 79.49. Table 3: mostly within 3 points; worst cases Llama3-8B C-Eval 50.16 -> 44.55,
  Qwen3-MoE PIQA 89.55 -> 82.21, Qwen3-14B MMLU 87.64 -> 84.57. DeepSeek-V3.1: 0 to 3.5 points.
- **Speed [read], Table 7, R1-Distill-14B, tensor parallel 4, 17-token prompts, 100 output tokens:**
  concurrency 1: time per output token **6.93 ms plaintext vs 6.72 ms AloePri** (AloePri is the 6.72; the difference
  is measurement noise), time to first token 19.49 vs 20.56 ms. Concurrency 4: 7.41 vs 7.22 and 33.34 vs 36.64.
  DeepSeek-V3.1: 19.14 vs 19.63 and 21.42 vs 22.41 ms per token. h up to 512 costs under 10% per token (Fig. 5).
- **Offline cost [read], Table 6, 96-core CPU client:** 3.43 min (14B), 9.28 min (32B), 482 min (671B). The client
  must then upload the whole obfuscated model.
- **For Qwen2.5-7B [inferred]:** d 3584 -> 3840, about 7% wider; native speed essentially kept; about 15 GB upload
  per key (about 1.7 h at 20 Mbit/s); one dedicated hosted model per client.

## 4. Security analysis

### 4.1 What is proven (section 6, App. C)
- Definition: mechanism M is (alpha, eps, d)-RmDP if D_alpha(p_M(x) || p_M(x')) <= eps d(x, x').
- Metric (Def. 2): d(x, x') on token sequences = minimum number of *vocabulary transpositions* g_i in S_n taking x to
  x'. **[inferred]** It is finite only for sequences that are relabelings of each other (same equality pattern).
- Theorem 9: the offline phase is (2, eps_e + eps_h, d^2) Renyi-squared-metric DP for **the permutation tau**, with
  eps_e = alpha (lambda_1^2(W_e) + lambda_2^2(W_e)) / (4 sigma_e^2), same form for the head, lambda_1, lambda_2 the
  top two singular values. The proof treats the key matrices as post-processing (data-processing inequality):
  **the bound gives zero credit to the key matrices and holds as if the attacker saw Pi (W_e + noise) directly.**
- Theorem 4: with an optional online exponential token-perturbation mechanism of budget eps_1, AloePri is
  (2, eps, d)-RmDP on the token sequence, eps = eps_1 - eps_1^2 / (4 (n-1) eps_2) if eps_1 <= 2 (n-1) eps_2, else
  **(n-1) eps_2**, where eps_2 = pi^2 (eps_e + eps_h).
- No numerical epsilon is ever reported.
- **[mine] The bound is vacuous.** lambda_1^2 >= ||W||_F^2 / d = n s^2 (s^2 the mean square entry), and the noise
  variance is alpha^2 s^2 (the paper's notation for sigma is ambiguous but this is the applied noise). So
  eps_e >= n / (2 alpha_e^2), about 75,000 at n = 150k; eps_h >= n / (2 * 0.04), about 1.9 million;
  eps_2 >= about 2 x 10^7; and without online perturbation (the tested configuration) eps = (n-1) eps_2, about
  3 x 10^12 per unit distance. A Renyi-2 bound of that size constrains nothing.
- Consistent with that: with noise of the same per-entry size as the signal in d of several thousand dimensions, a
  noisy embedding row is at squared distance about d s^2 from its true row and about 3 d s^2 from any other, so
  nearest-neighbour decoding is near-certain once the basis is known. The noise does not hide tokens
  information-theoretically; all practical protection rests on the secrecy of the basis.

### 4.2 What is empirical (section 7, App. D.1)
Attacker has the public model and the obfuscated weights in all of these.

| Attack | What it does | Result on AloePri |
|---|---|---|
| VMA, adapted from Thomas et al. | sort-and-match on *weight products* Y = Z1 X Z2 (Table 9: W_e W_h, W_e W_q (W_e W_k)^T, W_e W_gate, W_e W_up, W_down W_h, W_e W_router), voting across layers | token recovery 13.51% (Qwen2.5-14B); Table 3: **2.57% to 25.05%** (Llama3-8B 2.57, DeepSeek 4.80, Qwen3-MoE 5.91, R1-32B 10.10, R1-14B 12.36, Qwen3-32B 19.64, Qwen3-14B 25.05); PII recovery under 3%; over 30% at alpha_e = 0.5 |
| Invariant attack (Lin et al., EMNLP 2024), Gate-IA and Attn-IA | averages of e W_gate; quadratic forms of RoPE blocks of W_e W_q | 5.95% |
| Internal state attack (Dong et al., USENIX Sec 2025) | optimise an input through the *pretrained* model to match recorded hidden states | 0% |
| Inversion model (InvBERT-style), nearest neighbour | trained inverter on obfuscated embeddings | 0% |
| Token frequency matching; substitution deciphering (Aldarrab and May 2021) | unigram frequency match; seq2seq decipherer | with same-distribution prior: top-10 3.19%, **top-100 16.51%**, BLEU-4 2.10; near zero with a generic prior |

The "5 to 20%" figure is the VMA range (Table 3) and the top-100 frequency figure; the abstract's "under 5%" is
DeepSeek-V3.1 only.

Ablation (Table 4, internal state attack): noise only: 87.14% recovery from attention scores, 40% from hidden
states. Noise + key matrices: 87.14% / 0.82%. Adding head and block permutation: 0% / 0%.

### 4.3 The Thomas et al. guess-and-compare attack
- **Not run [read].** Thomas et al. (ICML 2025, arXiv 2505.18332) is cited, but only its sort-and-match idea is
  reused, on static weight products, to recover Pi. The token-by-token attack (guess the next token, forward the
  public model, compare with the observed hidden state) is never run against AloePri's hidden states.
  The internal state attack they do run is not adaptive: it compares plaintext-basis states with obfuscated-basis
  states without first aligning them, so 0% is expected.
- **Claimed mechanism [read]:** hidden states are x P^ in a secret, dense, non-orthogonal, expanded basis, with noise
  propagated from the embeddings; attention scores are protected by head and block permutation. No proof.
- **[mine] Why this does not hold up:**
  - Several server-visible quantities are basis-free: attention scores (exact up to head order), gate
    pre-activations (exact up to a fixed neuron permutation), and output logits (up to Pi). Sorted-vector matching
    on these is exactly the Thomas et al. setting.
  - Head order is a tiny fixed secret, recoverable by matching heads on attention statistics. The paper's own
    ablation shows 87% recovery from attention scores when heads are aligned, *with the full embedding noise on*.
    Block permutation is designed to leave scores nearly unchanged, so it cannot be what stops the attack.

## 5. Limitations and my attacks

### Stated by the authors
Constrained attackers only; honest-but-curious; public model; deterministic substitution with residual frequency
leakage; bf16 overflow limits lambda; MLA and model-weight protection left to future work.

### Weak or untested [mine]
1. **Noise-free FFN weights leak the neuron permutation, then the key matrix, then Pi (static, no queries).**
   W~_gate = Q^ (W_norm W_gate) Z^_ffn with Q^ of full column rank d, so the row space of W~_gate is the row space
   of W_gate permuted by Z^_ffn. The projector onto it satisfies P~ = Z^T P_W Z with P_W known from the public
   model. Its diagonal (leverage scores of the d_ffn neurons) is a permuted copy of the public one, and its
   off-diagonal rows disambiguate ties, so Z^_ffn is recovered. Then Q^_gate = W~_gate Z^T (W_norm W_gate)^+ by
   least squares. Then **W~_e Q^_gate = Pi (W_e + noise)** because P^_embed Q^_gate = I, and nearest-neighbour row
   matching against the public W_e gives Pi (section 4.1 shows the noise is no obstacle). The same Q^ decodes every
   hidden state. Their attack suite contains no subspace or Gram invariant. Caveat: bf16 rounding perturbs the
   subspace slightly; I expect anchor-based matching to absorb it, but I did not run it.
2. **Equivariance attack using the obfuscated model as an oracle.** The server holds a working language model over
   cipher tokens with f~(tau(x)) approximately tau(f(x)), and the public f. For each cipher token c, the sorted
   next-token distribution after context [c] is a fingerprint to compare with the public model's after [v]; matched
   tokens become unsorted coordinates for the next round, bootstrapping all of Pi. Needs no weight analysis, so no
   key-matrix design can stop it; only noise large enough to destroy accuracy could.
3. Fixed key and unlimited ciphertext: decipherment with a strong language-model prior was not tried (only unigram
   matching and a 2021 seq2seq model). Any known or chosen plaintext (chat template, system prompt, a document the
   attacker gets the client to process) reveals the mapping for every token in it, permanently.
4. Equality patterns, lengths, repetition and timing are fully visible.
5. The expansion directions (C, E, F blocks) are fixed linear functions of x that the model ignores: no entropy.
6. One dedicated model copy per client key; rotating the key means re-obfuscating and re-uploading.

Against our brief: this is objection 1 (fixed re-keying of a public model, key recovered from weight invariants)
plus objection 3 (deterministic), and the DP theorem is objection 9 with a vacuous epsilon. Not a candidate.

## 6. Follow-ups (Semantic Scholar citation list plus web search, 1 Dec 2026)

Two citing papers found; **no published attack on AloePri found.**
- "DeepInvert: Semi-Supervised Embedding Inversion Against Obfuscated Language Models", Zhicong Huang, Cheng Hong,
  Tao Wei, arXiv 2608.04477 (2026). Breaks nine obfuscation defences; e.g. ObfusLM (vocabulary permutation +
  clustering + DP) at 73.5% top-1 token recovery versus 26.2% for the previous best. AloePri is **not evaluated**:
  "lack open-source implementations, making fair comparison difficult". I read the abstract and that passage only.
- "Gradient Mirage: Trainable yet Label-Unidentifiable Gradients in LLM Split Learning", Miao, Mao et al., arXiv
  2608.18767 (2026). A split-learning defence sharing two authors with AloePri; not an attack. Abstract only.

## Links
- https://arxiv.org/abs/2603.01499 (AloePri)
- https://arxiv.org/abs/2505.18332 (Thomas et al., ICML 2025)
- https://arxiv.org/abs/2608.04477 (DeepInvert)
- https://arxiv.org/abs/2608.18767 (Gradient Mirage)
