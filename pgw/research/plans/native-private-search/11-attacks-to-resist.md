# 11. Attacks a keyed/obfuscated hosted model must resist

Scope: the provider runs a secretly transformed copy of a PUBLIC open model (secret vocabulary permutation,
secret orthogonal change of basis, secret unit permutations, small weight noise) and sees transformed inputs and
all hidden states. This file records what the attack literature actually shows and what a red-team must run.

Provenance tags used throughout:
- **[READ]** I read the paper's full text (PDF extracted to text) in this session.
- **[READ-PART]** I read the abstract, threat model, attack and evaluation sections, not every appendix.
- **[SNIPPET]** known only from a search-result summary; not opened.
- **[MEMORY]** from prior knowledge, not re-checked today.
- **[INFERRED]** my own reasoning; not stated in any paper.

Limits of this pass (about 20 minutes): figures were read as extracted text, so curves (ConjFormer Fig. 3, 7, 8)
are known only by axis range and caption, not by exact values. Tables were read from flattened text.

---

## 1. Thomas et al., vocabulary-matching attack [READ]

Identification. arXiv 2505.18332v1 (23 May 2025) is titled "An Attack to Break Permutation-Based Private
Third-Party Inference Schemes for LLMs", by Rahul Thomas, Louai Zahran, Erica Choi, Akilesh Potti, Micah Goldblum,
Arka Pal (Ritual, Stanford, Columbia). The ICML 2025 version (PMLR 267, same authors) is titled "Hidden No More:
Attacking and Defending Private Third-Party LLM Inference" and adds a multi-party defence called Cascade
[SNIPPET for the ICML title and Cascade; I read the arXiv version only].

Algorithm (Algorithm 1, unpermuted case).
- Input: model M, layer-l hidden states h_1..h_N of the victim prompt, vocabulary V, proposal model P, threshold eps.
- For position i = 1..N: order V by the proposal model's next-token likelihood given the tokens decoded so far;
  for each candidate v run M up to layer l on [decoded prefix, v]; compute the L1 distance between the last row and
  h_i; accept the first v with distance < eps, otherwise the argmin over V.
- Works because causal attention makes h_i a function of tokens 1..i only, so the search is linear, O(V*N), not V^N.

What the attacker needs.
- The weights of the model that produced the states (assumption 4), any single layer's states (tested layers
  1, 6, 11, 16, 21, 26; Llama also 32), a decoder-only (causal) model, and hidden states that do not collide.
- The embedding table need not be given: with tied embeddings it is read off the (permuted) output head; with
  untied embeddings the attacker builds the vocabulary of observed input embeddings from traffic, and the last step
  (embedding to token) "constitutes a simple substitution cipher", solved by frequency and positional analysis
  (Appendix D).
- eps is tuned by ternary search on 50 prompts the attacker generates himself.

Extensions to permutations.
- Sequence permutation: match candidate against every remaining row; causal structure gives exactly one "first",
  "second", ... row.
- Hidden-dimension permutation (a fresh permutation per position): replace L1 by sorted-L1 (sort both vectors,
  then L1). Sorting is a permutation invariant.
- Factorised 2D (PermLLM): both of the above.

Results (1000 FineWeb-Edu prompts, truncated to 50 tokens, perfect-decode rate).
- Unpermuted: 100% at every layer for Gemma-2-2B-IT; Llama-3.1-8B 100% except 99.9% (layer 21) and 99.7% (layer 26).
- Factorised 2D: Gemma 99.9, 99.5, 99.5, 99.2, 99.1, 99.0 %; Llama 98.4, 97.8, 98.9, 98.8, 98.0, 97.6 % (layers
  1, 6, 11, 16, 21, 26). Sequence-only is "essentially 100%"; hidden-only is above 99% in early layers.
- Failures are partial decodes, caused by the proposal-model shortcut, not by collisions.

Cost.
- Proposal model cuts candidates per position from V/2 to about 100 (over 1000x); a shared-prefix KV cache gives
  another 15 to 30x. A 50-token prompt decodes in about 2 minutes.
- Appendix G, 100-token prompts, seconds per prompt: Llama-3.2-1B 49; Gemma-2-2B 124; Llama-3.1-8B 69;
  Gemma-2-27B 124 to 304 depending on eps. Cost follows vocabulary size and eps, not parameter count.

Why permutations fail. The security argument of STIP/Centaur/PermLLM counts permutations (d!, (Nd)!), but the
attacker never searches that space: he compares permutation-invariant summaries (sorted vectors) of candidate
states that he can compute himself. The distance-correlation "proof" is about a single vector under random linear
maps, ignores attention, is an expectation, and distance correlation does not track reconstructibility (Theorems 1, 2).

Noise and other defences tested (Gemma-2-2B-IT, ROUGE-L of the reconstruction, best layer for the attacker;
LiveBench as utility). The noise is added by the client to the INPUT EMBEDDINGS per request; it is not weight noise.

| Defence | Unpermuted | Seq perm | Hidden perm | Fact. 2D | Utility |
|---|---|---|---|---|---|
| none | 1.00 | 1.00 | 1.00 | 1.00 | 100% |
| Gaussian sigma = 0.01 | 0.93 | 0.07 | 0.07 | 0.07 | 101.4% |
| Gaussian sigma = 0.1 | 0.91 | 0.01 | 0.01 | 0.01 | 5.8% |
| random embedding prefix | 0.93 | 0.17 | 0.19 | 0.19 | 102.9% |
| 8-bit quantisation | 0.89 | 0.86 | 0.75 | 0.73 | 97.6% |
| 4-bit quantisation | 0.88 | 0.84 | 0.83 | 0.71 | 92.2% |

Reading of the table.
- Noise alone does nothing (0.91 to 0.93 unpermuted, even at sigma = 0.1 where the model is destroyed).
- Quantisation does nothing useful.
- Fresh input noise sigma = 0.01 PLUS a per-request permutation drops this particular attack to ROUGE 0.07 at no
  utility cost. The authors say this is "only necessary for security, and not sufficient" and that extensions of the
  attack may succeed. They rule out nothing formally and prove nothing.
- Not attacked by them: an unrestricted permutation over all N x d entries.
- [INFERRED] The noise result does not transfer to our design. Their permutation is fresh per request and per
  position; ours is one fixed secret transform. Once a fixed transform is recovered (section 5, attacks A1 to A4),
  the attacker is in the "Unpermuted" column, where noise gives 0.91 to 0.93.

## 2. DeepInvert, arXiv 2608.04477 [READ-PART]

Identification. arXiv 2608.04477v1 (5 Aug 2026), "DeepInvert: Semi-Supervised Embedding Inversion Against
Obfuscated Language Models", Zhicong Huang, Cheng Hong, Tao Wei (Ant Group). The id and title match the request.

What it attacks. Client-side obfuscation of prompt representations in split or fully hosted inference: nine
defences (SentinelLMs, Santext, Custext, TextObfuscator, ObfusLM, CAPE, Datamix, DPNR, DP-Forward) that combine
vocabulary permutation, clustering/mixing of embeddings, token substitution and DP noise. The setting includes
k = 0, where "only shuffled token IDs are transmitted". The model need not be confidential.

Attacker knowledge. Architecture and base model; the obfuscation mechanism but not its secrets; a shadow text
corpus (in-domain or unrelated public text); and the victim's UNLABELLED obfuscated embeddings from traffic. No
(plaintext, ciphertext) pairs.

Method. Train an inversion model (backbone = the target model; full fine-tune for BERT-size, LoRA for 8B/27B) that
maps a sequence of obfuscated states to token ids.
- Supervised part: labelled pairs produced by shadow models that re-run the obfuscation with their own random
  secrets (seven shadows for ObfusLM).
- Unsupervised part on the victim's traffic: FixMatch-style consistency between a weakly and a strongly masked
  view, soft top-k labels, EMA teacher, alternating schedule.
- For DP noise: re-normalise, then PCA-project to the top-K components to raise signal-to-noise.

Results.
- 73.5% top-1 token recovery on ObfusLM (eps = 0.1), RoBERTa, SST-2, against 26.2% for InvBert. This is the
  transductive setting (the evaluated prompts are in the unlabelled pool).
- Without the evaluated prompts in the pool: 0.344 with zero unlabelled samples, 0.402 with 50, 0.545 with 1,821.
- LLMs: ObfusLM (eps = 1) on Qwen3.5-27B, medical QA: 85.2% top-1. Llama3-8B example: 80.4% top-1.
- SentinelLMs (vocabulary permutation plus a geometric transform, no noise) is recovered at 0.998 or better; plain
  nearest-neighbour already gives above 0.91.
- Out-of-domain shadow data (Wikipedia): most defences still above 70%, ObfusLM close to 50%.
- Deeper target layer: recovery "slightly decreases" only.
- Holds out: DP-Forward and CAPE at low epsilon on sentence classification; on generation DP-Forward resists only
  by destroying utility (ROUGE-1 about 0).
- Cost: 2 to 10 GPU-hours for BERT-size; 24 to 48 hours on 4 H800 GPUs for 8B/27B.

Applicability to our design.
- Vocabulary permuted: yes, explicitly in scope; shadow models use different permutations from the target and the
  attack still works.
- Noise: yes for embedding noise (denoised by PCA); it does not study weight noise or a hidden-dimension rotation.
  [INFERRED] a fixed secret rotation is a linear map the inversion model can absorb from unlabelled traffic, but
  this is untested in the paper.
- Privately fine-tuned model: not tested as a defence. ObfusLM itself fine-tunes on obfuscated data and is broken,
  which shows fine-tuning on top of an obfuscated public model does not by itself help. The paper states it could
  not evaluate AloePri and Eguard for lack of code.

## 3. ConjFormer, arXiv 2606.16461 [READ]

Identification. arXiv 2606.16461v1 (15 Jun 2026), "Privacy from Symmetry: Orthogonally Equivariant Transformers
for LLM Inference", Alexander Yukhimchuk, Andrey Shulga, Mladen Kolar, Martin Takac (MBZUAI, USC). "ConjFormer" is
the architecture name, not the title.

Scheme. Replace every normalisation by RMSNorm with one scalar gain so the network is exactly O(d)-equivariant;
conjugate all linear weights by a secret global U and per-block secret orthogonals; the server runs the body in
the rotated basis. The client KEEPS the embedding table and LM head locally and privately, embeds, rotates, sends
vectors, receives rotated final states, applies the head locally. So this is split inference with a private head
and embedding, not a fully hosted model.

Their attacks.
- Norm matching: U preserves L2 norms; with the public embedding table "recovery accuracy approaches 100%".
  Removed only by fine-tuning the embedding table.
- Two-sided ALS-Procrustes on one block's W_Q, W_K (1,000 iterations).
- Gram alignment: the per-block secret cancels in G_b = W_K^T W_Q, so the server has B pairs
  (G_b public, U G_b U^T observed) sharing one U; solve min over O(d) of sum ||G_hat_b - U G_b U^T||^2 by Riemannian
  gradient descent (2,500 steps, lr 1e-3). Stronger than Procrustes because it pools all blocks.
- Attention-logit fingerprints: single-token attention logits per layer and head are invariant under the
  conjugation; a per-token vector in R^(B*H) to be matched like a substitution cipher.

What made Gram alignment fail.
- FULL fine-tuning (not LoRA) of the whole model including embeddings, on PubMed abstracts, AdamW, weight decay 0.1,
  learning rate 1e-3 chosen deliberately large "to ensure sufficient deviation from the pretrained weights",
  2,000 warm-up iterations then cosine decay, 4,096 tokens per update, 5 epochs; curves run to about 40k iterations
  (about 160M tokens) [iteration count read from figure axes].
- Models: GPT-2 small/medium/large and Llama 3.2 1B only. Nothing at 7B or above.
- Outcome: Procrustes "collapses rapidly"; Gram alignment "decays to near-random". Abstract: token recovery falls
  from over 35% top-10 (nearest-neighbour on the non-obfuscated fine-tuned model) to at most 1.3%. Table 3 top-100
  for Gram alignment still shows values up to about 5.5% [flattened table, cell assignment uncertain].
- How far the weights moved is NOT reported: no relative Frobenius distance, no cosine, no CKA. The only dose
  variable is iterations.
- Fingerprint matching: accuracy drops within the first 1,000 fine-tuning iterations (Fig. 8 axis); described as
  "introducing significant uncertainty", not as zero.
- Telling side result: plain nearest-neighbour inversion on the fine-tuned but NOT rotated model stays on a
  plateau (24 to 47% depending on k and model) for the whole run. Even this aggressive fine-tune leaves embeddings
  largely recognisable; the protection comes from rotation plus fine-tune plus a private embedding table together.

Was guess-and-compare tested after fine-tuning? No. Thomas et al. is not cited. The paper says direct inversion is
"inapplicable by construction" and tests only weight alignment. Its own limitations paragraph concedes that "norms,
pairwise distances, repeated-token patterns, and attention logits remain visible to the server, so key reuse or
known-plaintext observations may enable stronger attacks than those evaluated here". No learned inversion from
traffic (DeepInvert-style) and no known-plaintext attack was run.

## 4. Other applicable work (2025 to 2026)

- **AloePri**, arXiv 2603.01499v2, "Towards Privacy-Preserving LLM Inference via Covariant Obfuscation (Technical
  Report)", Lin et al., ByteDance and Nanjing University, 2026 [READ-PART]. The published design closest to ours:
  fully hosted, one round, secret token permutation, Gaussian noise on embedding and head weights, invertible "key
  matrices" on the residual stream, permutations of attention heads and blocks. Self-evaluated against seven attacks:
  - Weight-level "VMA": for known X and observed Y = Z1 X Z2, row-sort both and match rows; applied to products
    such as W_e W_h, W_e W_q (W_e W_k)^T, W_e W_gate, W_e W_up, W_down W_h, with voting across layers.
  - Invariant attacks: Gate-IA and Attn-IA (quadratic forms e Q_j^T Q_j e^T preserved per head).
  - Internal State Attack (optimise input embeddings to reproduce observed states), a trained inversion model, and
    nearest neighbour.
  - Token Frequency Matching and a seq2seq Substitution Deciphering Attack (Aldarrab and May).
  - Reported: with embedding noise alpha_e = 0.5 (in units of the weight standard deviation) VMA recovers over
    30% of tokens; they recommend alpha_e = 1.0, alpha_h = 0.2 and report under 5% to 15% recovery and 0 to 3.5%
    accuracy loss. Frequency matching: top-100 recovery "no higher than 20%"; deciphering BLEU-4 about 2.
  - Caveats: authors' own numbers, no code (DeepInvert could not test it), no independent attack found in search.
    Note that noise equal to one standard deviation of the embedding weights is not "small weight noise".
- **GELO**, arXiv 2603.05035, Belikov and Fedotov, 2026 [READ abstract; SNIPPET for the rest]. Says static
  obfuscation "break[s] under multi-run statistical attacks once the model is known" and that with public W the STIP
  permutation follows from W' = pi^T W. Its remedy is FRESH per-batch mixing by a TEE, with non-orthogonal mixing or
  "shield" vectors to hide Gram matrices. Needs trusted hardware, so out of our scope, but it names the Gram-matrix
  leak under orthogonal mixing.
- **Game of Arrows / ArrowMatch**, USENIX Security 2025 [SNIPPET]. Recovers obfuscated weights of TEE-partitioned
  LLMs by comparing row/column DIRECTIONS with the public pre-trained model; survives permutation and scaling.
- **Saini, Jiang, Liu**, arXiv 2602.11088, "Vulnerabilities in Partial TEE-Shielded LLM Inference with Precomputed
  Noise", 2026 [READ abstract; SNIPPET for results]. Reused static masks are recovered; about 6 minutes per layer on
  Llama-3 8B.
- **ACL 2026 paper on shuffling defences** (aclanthology 2026.acl-long.1341) [SNIPPET]. Aligns differently shuffled
  activations to a common permutation; about 1 USD of queries recovers weights up to permutation.
- **Dong et al.**, "Depth Gives a False Sense of Privacy: LLM Internal States Inversion", USENIX Security 2025,
  arXiv 2507.16372 [SNIPPET]. White-box optimisation and learned inversion of deep states; the optimisation attack is
  extended to black-box weights "leveraging the transferability between the source and the derived LLMs", i.e. using
  the public base against a fine-tuned derivative. Quantisation, dropout, noisy embeddings and DP did not stop it.
  This bears directly on question (b) and should be read in full before relying on fine-tuning.
- **Nikolaou et al.**, "Language Models are Injective and Hence Invertible", ICLR 2026, arXiv 2510.15511 [SNIPPET].
  Proves almost-sure injectivity of decoder-only transformers and gives SipIt, the same prefix-by-prefix exact
  recovery as Thomas et al.; no collisions in billions of tests on six models. Supplies the theory for why
  guess-and-compare has no collisions to exploit.
- **vec2vec**, Jha, Zhang, Shmatikov, Morris, "Harnessing the Universal Geometry of Embeddings", NeurIPS 2025,
  arXiv 2505.12540 [SNIPPET], and mini-vec2vec, arXiv 2510.02348 [SNIPPET]. Translate between embedding spaces
  with NO paired data (adversarial plus cycle consistency; later a plain linear map). An unknown orthogonal basis is
  the easy case of this problem.
- **Learning an unknown output head from traffic** [MEMORY, not re-checked]: Carlini et al., "Stealing Part of a
  Production Language Model" (ICML 2024) and Finlayson et al., "Logits of API-Protected LLMs Leak Proprietary
  Information" (2024) recover the output projection up to a linear map from logits. In our setting the provider sees
  final hidden states directly, so if the head is client-held he can still fit a head on (final state, next input
  token) pairs, because the client feeds every sampled token back in as the next input.

---

## Answers

### (a) Public base, no fine-tuning: does any published transformation resist guess-and-compare?

No, not with evidence I would accept.

- Permutations of any kind, on a public model: broken at 97.6 to 100% (Thomas et al.) [READ].
- Orthogonal conjugation without fine-tuning: the authors themselves get about 100% from norm matching and use
  Gram alignment as a working attack before fine-tuning; their defence is the fine-tune and the private embedding
  table, not the rotation [READ].
- Vocabulary permutation plus geometric transform (SentinelLMs): 0.998 or better [READ-PART].
- Small noise: ineffective alone; 4-bit quantisation ineffective [READ].
- Two partial exceptions, neither sufficient:
  1. Thomas et al.'s fresh input noise sigma = 0.01 combined with fresh per-request permutation: ROUGE 0.07, but
     only against their unadapted attack, and labelled by them "necessary, not sufficient". It needs per-request
     randomness that our fixed-key design does not have, and brief objection 4 (strip the ignored randomness)
     still applies.
  2. AloePri: claims under 5 to 15% recovery on unmodified public models, but (i) self-reported, no code, no
     third-party attack; (ii) the noise is one standard deviation of the embedding weights, and recovery is already
     over 30% at half that; (iii) their "VMA" is a weight-sorting adaptation, not the hidden-state or output-
     distribution comparison below; (iv) the deterministic token substitution remains, and their frequency tests use
     a small trained decipherer rather than the hosted model itself as the language model.
- [INFERRED] Three comparisons survive every exact symmetry in our design and are, as far as I can find, untested
  against AloePri or ConjFormer:
  1. Position-Gram matching. For states H (N x d), H H^T is invariant under any orthogonal basis change and any
     unit permutation. Run Thomas's greedy search on the public model, comparing the i-th row and column of the
     candidate Gram matrix with the observed one. No key recovery needed.
  2. Output-distribution matching. If the provider holds the whole transformed model including the head, the
     next-token distribution after a cipher prefix is a permuted copy of the public model's distribution after
     the plaintext prefix. Sorted probability vectors are permutation invariant, so guess-and-compare runs on
     outputs alone; and once one prefix is matched, aligning the two distributions by rank reveals the permutation
     for every token with a distinctive probability, in one forward pass. Repeating over a few prefixes and voting
     beats moderate head noise.
  3. The hosted model is its own ciphertext oracle. The provider can sample unlimited cipher text from the
     transformed model and compare its n-gram statistics with text sampled from the public model; this is a
     substitution cipher with unlimited ciphertext and an exact plaintext language model.

### (b) Cheapest modification that makes the provider's reference model useless

What the literature reports.
- The only measured point is ConjFormer: full fine-tune, lr 1e-3, about 40k updates of 4,096 tokens, on models of
  at most 1B parameters, AND embedding table and head kept off the server. Perplexity cost under 2%. Weight movement
  not quantified. LoRA not tested. Attack set limited to weight alignment and fingerprints [READ].
- Evidence that light changes are not enough: nearest-neighbour inversion on the fine-tuned non-rotated model stays
  at its plateau for the whole run [READ]; DeepInvert's shadow models with mismatched secrets and out-of-domain data
  still reach about 50 to 70% [READ-PART]; Dong et al. report transfer from a source model to its derivatives
  [SNIPPET]; ArrowMatch matches directions under obfuscation [SNIPPET].
- Client-held first layers of the PUBLIC model do not help: recovery falls only slightly with depth (DeepInvert
  ablation; Thomas et al. at layer 26; Dong et al.'s title) [READ / SNIPPET].
- Adding private adapter layers: no paper found that measures it. [INFERRED] a low-rank adapter leaves W + BA within
  low rank of the public W, so Gram alignment on the dominant spectrum should still work; expect LoRA to fail until
  shown otherwise.

Ranking by cost [INFERRED, to be tested]:
1. Private embedding table and private head, never on the server (client holds about 2 x V x d parameters; for
   Qwen2.5-7B about 0.54 GB each in fp16, or one if tied). Removes norm matching, weight-level vocabulary matching
   and output-distribution matching. Does NOT remove traffic-learned heads (attack A9) or frequency analysis (A7).
2. Plus full-rank movement of the body sufficient to break Gram alignment. Only ConjFormer's aggressive recipe is
   evidenced; whether 1% of that suffices at 7B is unknown and is the first thing to measure (dose-response of
   Gram-alignment success against relative weight change).
3. Plus private (non-public) first and last blocks on the client, so that the server never sees states that are a
   function of the public model on plaintext. This costs client compute per token and is still open to learned
   inversion from traffic.
None of these gives a reduction to a hardness assumption. All remain deterministic per key, so known-plaintext
pairs (a customer who is also the attacker, or guessable system prompts) restore the reference the fine-tune removed.

### (c) Red-team checklist

Each item: attacker knowledge, then procedure. "Public model" means the untransformed base weights.

- **A1. Row-sort weight matching (vocabulary permutation).** Knows: public model, transformed weights.
  Compute public products X (W_e W_h, W_e W_q (W_e W_k)^T, W_e W_gate, W_e W_up, W_down W_h) and the same products
  from the transformed weights Y. Sort each row; nearest-neighbour match rows; vote across layers. Sweep noise level.
- **A2. Invariant matching.** Knows: same. Match embedding rows by L2 norm; by per-head quadratic forms
  e Q_j^T Q_j e^T; by gate pre-activations; by single-token attention-logit vectors in R^(layers x heads).
- **A3. Gram alignment for the basis.** Knows: same. For every block form G_b = W_K^T W_Q (and W_V, W_O, MLP
  analogues); solve min_U sum_b ||G_hat_b - U G_b U^T||_F^2 on O(d) by Riemannian descent; initialise from matched
  eigenvectors. Then run A6 in the recovered basis. Report success against relative weight change.
- **A4. Direction matching for unit permutations (ArrowMatch-style).** Knows: same. Match MLP neurons and attention
  heads by cosine of rows/columns after A3; assignment by Hungarian algorithm.
- **A5. Position-Gram guess-and-compare.** Knows: public model, observed states at one layer; no key. Greedy prefix
  search with proposal model; score = distance between candidate and observed rows of H H^T (also sorted-L1 and row
  norms). Tune the threshold on 50 self-generated prompts. Report perfect-decode rate and ROUGE-L per layer.
- **A6. Plain vocabulary-matching after key recovery.** Knows: output of A1 to A4. Thomas Algorithm 1 with L1
  threshold; measure how much weight noise it tolerates (expect tolerance at least up to 4-bit-quantisation scale).
- **A7. Ciphertext-only frequency and substitution analysis.** Knows: cipher token streams from traffic; a public
  corpus or the public model as language model. (i) unigram/bigram rank matching; (ii) a trained seq2seq
  decipherer; (iii) EM / beam search for the permutation maximising public-model likelihood. Run with
  zero-knowledge, domain-aware and distribution-aware priors, and with 1e5 to 1e9 tokens of traffic.
- **A8. Output-distribution matching and self-sampling.** Knows: transformed model including head, public model.
  (i) for an observed cipher prefix, compare sorted next-token distributions with public-model candidates;
  (ii) rank-align the matched distributions to read off the permutation; (iii) sample cipher text from the hosted
  model and feed A7 with unlimited data.
- **A9. Head and embedding learning from traffic.** Knows: final hidden states and the next input (token id or
  embedding) of each decode step. Fit a linear head from final state to next input; cluster input embeddings into a
  vocabulary; then run A7 on the cluster ids. Applies when head and embedding are client-held.
- **A10. Semi-supervised learned inversion (DeepInvert).** Knows: architecture, mechanism, public corpus, unlabelled
  victim traffic. Train seven or more shadow instances with fresh keys, supervised inversion on them, consistency
  training on victim traffic, PCA denoising. Budget 24 to 48 hours on 4 large GPUs for 7B.
- **A11. Unpaired space translation (vec2vec-style).** Knows: public-model states on public text, victim states on
  unknown text. Fit an orthogonal or linear map by distribution matching (adversarial plus cycle loss, or
  moment/eigen matching), then A6.
- **A12. Known- and chosen-plaintext.** Knows: a handful of (plaintext, transformed state) pairs, e.g. the attacker
  is also a customer on the same key, or guesses a system prompt. Solve orthogonal Procrustes for the basis from the
  pairs (d + few vectors suffice), read off the token permutation, then A6. Also the multi-tenant variant from the
  brief: align two customers' transformed copies to each other.
- **A13. Transfer from base to private fine-tune.** Knows: public base, transformed fine-tuned weights. Repeat A3,
  A5, A10 at increasing fine-tune doses (steps, lr, LoRA rank versus full); plot attack success against relative
  Frobenius movement and against perplexity change. Include the Dong et al. source-to-derivative optimisation attack.
- **A14. Optimisation inversion (Internal State Attack).** Knows: transformed model, observed states. Gradient-
  optimise input embeddings in the transformed domain to reproduce states, then map to cipher tokens; relevant when
  the client sends noised embeddings rather than ids.
- **A15. Randomness stripping.** Knows: transformed weights. If per-request noise or decoys are used, find the
  directions the model ignores (common null space, Jacobians), project them out, average repeated requests, PCA
  denoise, then A5 or A6.

A design passes only if A5, A7, A8, A9 and A12 fail, since those need no key recovery and no weight similarity.

## Sources

- https://arxiv.org/abs/2505.18332 ; https://proceedings.mlr.press/v267/thomas25b.html
- https://arxiv.org/abs/2608.04477
- https://arxiv.org/abs/2606.16461
- https://arxiv.org/abs/2603.01499
- https://arxiv.org/abs/2603.05035
- https://arxiv.org/abs/2602.11088
- https://ziqi-zhang.github.io/files/SEC25-GameOfArrows.pdf
- https://aclanthology.org/2026.acl-long.1341.pdf
- https://arxiv.org/abs/2507.16372
- https://arxiv.org/abs/2510.15511
- https://arxiv.org/abs/2505.12540 ; https://arxiv.org/abs/2510.02348
