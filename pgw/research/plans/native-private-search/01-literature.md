# 01 - Literature sweep (2022 to 2026): single-server private LLM inference without full FHE

Scope: permutation, obfuscation and transformation schemes where one untrusted server runs the model, plus the
current speed of encrypted inference. Written under a shortened deadline, so depth is uneven. Each entry says
how far I read: **[full]** = I read the paper body, **[abs]** = abstract or landing page only,
**[2nd]** = secondhand (another paper's or a search summary's description).

## Bottom line

1. **No published scheme lets one untrusted server run the nonlinearities itself at native speed with a
   reduction-based or information-theoretic security argument.** Every scheme that does so is either broken by
   a published attack, or says in its own text that it is not cryptographic.
2. The only single-server schemes with real proofs are FHE (slow) and LPN-based delegation of **linear**
   algebra (fast, but it stops at the first nonlinearity).
3. Fastest encrypted LLM inference as of 2026-12: a vendor claim of about 1.7 to 2 tokens/s for Llama-3-8B on
   8 B200 GPUs (unpublished method, 45 GiB of key material); best published academic figure 12 to 18 s/token.
   That is 25x to 900x short of the 50 tokens/s target, on 8 GPUs per user.

## 1. Schemes where the server runs the nonlinearities in the clear on transformed data

| Scheme | Parties | Server sees | Proof status | Speed | Mark |
|---|---|---|---|---|---|
| STIP (2023; NDSS 2026) | developer + cloud + user; developer and cloud must not collude | feature-permuted weights and feature-permuted hidden states at every layer | exact correctness theorem; "privacy bound" is a distance-correlation figure, not a security definition | 12% overhead in production; 9.38% on Llama-2-70B with TEE for I/O | BROKEN |
| PermLLM (2024) | 2 parties + semi-honest dealer | permuted inputs of softmax / layer-norm in the clear; linear layers under secret sharing + HE | semi-honest proof for the shared parts only | about 3 s/token ChatGLM-6B at 10 ms, 1 Gbit/s | BROKEN |
| Centaur (ACL 2025) | 2 parties | permuted weights; permuted hidden states revealed at nonlinearities | same pattern | much faster than pure MPC | BROKEN |
| Equivariant Encryption (2025) | one node | fixed secret vocabulary / neuron permutation applied once offline | none; argues brute force over \|V\|! is infeasible | near zero overhead | BROKEN by design (objections 1 and 3) |
| ConjFormer (2026-06) | one server | conjugated body weights, rotated hidden states | none; authors say "not a cryptographic or differentially private mechanism" | native | LEAKY, and needs fine-tuning |
| AloePri / covariant obfuscation (2026-03) | one server | obfuscated weights, permuted token ids in and out | Rényi metric-DP theorem for the noise; nothing for the keyed transform | TPOT 6.72 ms vs 6.93 ms plaintext (14B) | LEAKY |
| GELO (2026-03) | TEE + untrusted GPU | U = A·H with fresh invertible A per batch, plus public W | authors say not a reduction; Gram matrix H^T H leaks if A is orthogonal | 20 to 50% on the offloaded matmul | out of scope (needs a TEE), LEAKY |
| Cascade (ICML 2025) | many non-colluding nodes | token shards in the clear | statistical only; layer 0 exposes tokens | 0.74 s vs 0.09 s BERT-base | out of scope (many parties) |
| Fission (IEEE CNS 2025) | MPC network + evaluator network | shuffled activation values in the clear | not established from the abstract | up to 8x faster than prior MPC | out of scope (many parties) |

Notes per scheme follow.

### STIP - Secure Transformer Inference Protocol
Yuan, Zhang, Li. arXiv 2023, NDSS 2026 as "STIP: Three-Party Privacy-Preserving and Lossless Inference for
Large Transformers in Production". **[full, NDSS text]**
<https://arxiv.org/abs/2312.00025>, <https://www.ndss-symposium.org/wp-content/uploads/2026-s35-paper.pdf>

- Client sends `x·π` (embedding with columns permuted). Cloud holds weights conjugated by per-layer
  permutations. Elementwise activations commute with permutations, which is why the cloud can run them.
- Proven: Theorem 1, exact functional equivalence. The privacy section gives a distance-correlation bound
  (0.14 down to 0.017 as hidden size grows) and a brute-force count over d!. The paper itself concedes that
  a known plaintext recovers π "with d times column matching".
- Hard requirement: developer and cloud do not collude, i.e. the **base model is private**. With a public model
  this is the brief's objection 1. The NDSS version adds a TEE for embedding and first/last-layer operations.
- I found no mention of the vocabulary-matching attack in the NDSS text.

### The attack that breaks STIP, PermLLM and Centaur
Thomas et al., "Hidden No More: Attacking and Defending Private Third-Party LLM Inference", ICML 2025
(arXiv title "An Attack to Break Permutation-Based Private Third-Party Inference Schemes for LLMs"). **[full]**
<https://arxiv.org/abs/2505.18332>, <https://icml.cc/virtual/2025/poster/45330>

- Method: decode left to right. For each position try vocabulary tokens, run a forward pass, keep the token
  whose hidden state matches the observed one. Causal attention makes position i depend only on the prefix, so
  cost is about V·N forward passes, cut by a proposal model to about 100 candidates per position; 50 tokens in
  about 2 minutes.
- Permutations are removed by sorting (hidden dimension) or by matching against all remaining rows (sequence
  dimension).
- Results, 1000 prompts: unpermuted 100% (Gemma-2-2B) and 99.7 to 100% (Llama-3.1-8B); hidden-dimension
  permutation above 99% in early layers; factorized 2D permutation (PermLLM) 97.6 to 99.9%.
- Assumes the attacker can run the model. For STIP and Centaur the authors argue the permuted weights the server
  already holds are enough; this case is argued, not measured.
- Defences tested on Gemma only: permutation plus Gaussian noise σ=0.01 drops ROUGE-L to about 0.07 with no
  utility loss, but the authors call this "necessary, not sufficient". Unpermuted states stay above 0.88
  ROUGE-L under every noise and quantisation setting tried.
- They also show that distance correlation does not measure reconstructibility.

Consequence for the owner's idea: any scheme whose server-side computation is a deterministic function of the
token prefix, and which the server can evaluate on candidate inputs, falls to this attack. A secret
vocabulary permutation does not stop it; it only relabels the candidates, and the attack then recovers the
text up to that relabelling (see AloePri below for what is left).

### PermLLM
Zheng, Chen, Han, Zheng. arXiv 2405.18744. **[abs + 2nd]** <https://arxiv.org/abs/2405.18744>
Two parties plus a dealer; not single-server. Included because its speed-up comes from revealing permuted
values to run nonlinearities in the clear, and that step is what the attack above breaks.

### Centaur
Luo et al., ACL 2025. **[2nd]** <https://arxiv.org/abs/2412.10652>,
<https://aclanthology.org/2025.acl-long.1109.pdf>
Permuted model weights plus secret sharing between two parties. Its own experiments note that permutation
"completely fails once the original intermediate results are exposed".

### Equivariant Encryption
Buban et al. (Nesa), arXiv 2502.01013. **[full, skimmed]** <https://arxiv.org/abs/2502.01013>
Fixed transforms applied once offline; tokens in and out are permuted. The threat analysis considers brute
force, random sampling and hill-climbing over vocabulary permutations and concludes they are expensive. No
definition, no proof. A fixed token permutation is a substitution cipher; the paper itself lists token
frequency as attacker knowledge. I found no dedicated attack paper, but objections 1 and 3 in the brief apply
directly.

### ConjFormer - "Privacy from Symmetry: Orthogonally Equivariant Transformers for LLM Inference"
Yukhimchuk, Shulga, Kolar, Takáč. arXiv 2606.16461, June 2026. **[full]** <https://arxiv.org/abs/2606.16461>

This is the closest published match to the owner's idea, and it is the most honest about it.

- Model is changed to be exactly O(d)-equivariant (scalar-gain RMSNorm, blockwise conjugation), then **the client
  fine-tunes it locally** and uploads the conjugated body. Embedding table and LM head stay on the client.
- Threat model: honest-but-curious server that knows the architecture, the **public pretrained weights**, the
  conjugated weights and all rotated hidden states.
- Why fine-tuning is needed: the authors build the weight-alignment attacks themselves (two-sided
  ALS-Procrustes, and a Gram-based attack that cancels the per-block rotation and aggregates all layers).
  These work against a conjugated copy of the public model. They decay to near random only after enough
  private fine-tuning moves the weights away from the public ones. This confirms objection 1 experimentally
  and shows the published escape is "make the model private by fine-tuning".
- Result: top-10 token recovery from over 35% to at most 1.3%; perplexity +0.4%. GPT-2 and Llama-3.2-1B only.
- Authors' own limits, quoted: "not a cryptographic or differentially private mechanism"; "orthogonal
  invariants such as norms, pairwise distances, repeated-token patterns, and attention logits remain visible
  to the server, so key reuse or known-plaintext observations may enable stronger attacks".
- Not evaluated: the vocabulary-matching attack, learned inversion, frequency analysis. They describe an
  "attention fingerprint" substitution-cipher attack and answer it only with "re-fine-tune to invalidate the
  server's table".
- Exact leakage: equality pattern of tokens, all norms and pairwise inner products of hidden states at every
  layer, all attention logits. Deterministic, so objection 3 stands.

### AloePri - "Towards Privacy-Preserving LLM Inference via Covariant Obfuscation"
Lin, Zhang, Ruan, Zhang, Hong, Wu, Xia, Mao, Zhong. arXiv 2603.01499, March 2026, technical report.
**[full, most of body and part of appendix]** <https://arxiv.org/abs/2603.01499>

The most engineered version of the owner's idea, at production scale.

- Offline, the client builds: a secret token permutation τ applied to embedding and head, Gaussian noise added
  to embedding and head weights, invertible key matrices P̂·Q̂ = I on all components, RoPE-compatible
  rotations and scalings, head and block permutations in attention, permutation and scaling in the FFN,
  RMSNorm fused with a linear layer. Online, the client only maps token ids through τ and back.
- Keys are generated once and reused. The paper states the token obfuscation is deterministic.
- Proven: composition theorems for obfuscation error, and a Rényi metric-DP budget for the embedding/head
  noise. Nothing is proven about the keyed transform. Authors' framing: "adjustable security for constrained
  attackers".
- Measured by the authors: vocabulary-matching attack recovers 13.51% of tokens on Qwen2.5-14B (over 30% when
  the embedding noise is weak); invariant attack 5.95%; token-frequency matching recovers up to 20% of the top
  100 tokens; under 5% on a 671B model. Accuracy loss 0 to 3.5%.
- Speed: time per output token 6.72 ms against 6.93 ms plaintext on a 14B model. No retraining. Offline
  obfuscation 3 to 9 minutes for 14 to 32B models.
- Their own appendix lists invariants that survive unless noise is raised (gate-weighted embedding averages,
  per-block query/key relations) and public products such as W_e·W_h that an attacker can compute.
- No independent attack on AloePri found yet. Related 2026 attacks on the same family:
  DeepInvert (Huang, Hong, Wei, arXiv 2608.04477, **[abs]**) reaches 73.5% top-1 token recovery against
  ObfusLM, where the previous best was 26.2%, and concludes that schemes keeping enough signal for utility
  leak enough for inversion <https://arxiv.org/abs/2608.04477>; and a "semantic manifold alignment" attack
  that models co-occurrence of the permuted "tokenizer language" (arXiv 2609.06749, **[2nd]**, I did not
  confirm it targets AloePri) <https://arxiv.org/abs/2609.06749>.
- Exact leakage even if every key stays secret: the full token sequence up to one fixed relabelling, i.e.
  lengths, repeats, n-gram statistics across all of a client's requests, on both input and output. Recovery
  rates of 5 to 20% are what the authors' own attacks get; that is an upper bound on nothing.

### GELO, and the TEE-partition family
Belikov, Fedotov, "Good-Enough LLM Obfuscation", arXiv 2603.05035. **[full]**
<https://arxiv.org/abs/2603.05035>

Requires a TEE, so out of scope, but two points transfer: fresh random invertible mixing per batch is what
stops multi-run statistics, and with an orthogonal mixer the server still gets H^T H exactly.

Weight obfuscation for TEE-shielded partitions has been broken repeatedly, always by comparing against
public pretrained weights **[abs or 2nd for all]**:
- "Game of Arrows" (USENIX Security 2025): ArrowMatch recovers private weights with over 98% accuracy from
  direction-preserving obfuscation. <https://www.usenix.org/conference/usenixsecurity25/presentation/wang-pengli>
- "Hiding Directions, Leaking Structure" (arXiv 2608.21615) breaks the ArrowCloak defence.
  <https://arxiv.org/abs/2608.21615>
- BiShield-TEE (NeurIPS 2026) reduces GroupCover and ArrowCloak to negligible protection.
  <https://neurips.cc/virtual/2026/poster/152920>
- Saini et al. (arXiv 2602.11088) recover secret permutations in a precomputed-noise design.
  <https://arxiv.org/abs/2602.11088>
- Zhou et al., "Understanding the Security Boundary of Obfuscation-based On-Device LLM Protection" (CCS 2026,
  arXiv 2609.10117): shows ArrowCloak, TSQP and LoRO are compositions of a small set of linear primitives with
  a shared weakness. <https://arxiv.org/abs/2609.10117>
- "Shuffling is Not Enough" (Kim, Lee, arXiv 2609.12911): output permutation plus noise in hybrid FHE inference
  leaks a linear layer exactly in d+1 queries. <https://arxiv.org/abs/2609.12911>

### Instance encoding and noise-based schemes (not cryptographic; brief objection 9)
- InstaHide broken: Carlini et al., "Is Private Learning Possible with Instance Encoding?", IEEE S&P 2021,
  which also proves instance encoding cannot meet strong privacy notions. <https://arxiv.org/abs/2011.05315>
- TextHide broken: Xie and Hong, "Reconstruction Attack on Instance Encoding for Language Understanding",
  EMNLP 2021. <https://aclanthology.org/2021.emnlp-main.154>
- Split-and-Denoise (Mai et al., ICML 2024): client embeds, adds local-DP noise, denoises the output.
  <https://icml.cc/virtual/2024/poster/33633>. Later work reports generative inversion still works on noised
  embeddings **[2nd]**.
- Stained Glass Transform (arXiv 2506.09452): learned, sequence-dependent Gaussian noise with a
  mutual-information bound. AloePri's re-implementation reports over 50% accuracy loss for it **[2nd]**.
- "Depth Gives a False Sense of Privacy" (arXiv 2507.16372): inverts internal states for prompts up to 4,112
  tokens **[2nd]**. <https://arxiv.org/abs/2507.16372>
- "The Possibility and Impossibility of Learnable Obfuscation" (MIT): generic impossibility of computational
  security for property-preserving transforms on arbitrary learning tasks **[2nd; I could not read the PDF]**.
  <https://people.csail.mit.edu/devadas/pubs/Learnable_Obfuscation.pdf>

## 2. The one single-server result with a real reduction: LPN-trapdoored linear algebra

Braverman, Newman, "Practical Secure Delegated Linear Algebra with Trapdoored Matrices", arXiv 2502.13060
(concurrent: Vaikuntanathan, Zamir, "Improving Algorithmic Efficiency using Cryptography", arXiv 2502.13065).
**[full via summary of the HTML]** <https://arxiv.org/abs/2502.13060>, <https://arxiv.org/abs/2502.13065>

- Client masks operands additively with pseudorandom matrices that it can multiply by cheaply using a
  trapdoor. One round. Security: computational zero-knowledge against the server under standard decisional
  LPN over a ring, 128-bit parameters.
- Measured over Z/2^32, one CPU core, n = 16385: matrix-vector client step 0.0475 s against 1.27 s local
  (25x less client work); server total 1.04x a plain product.
- Limits for our use: exact ring arithmetic only (fixed point, not floats); nothing about nonlinearities;
  the public-matrix case is not analysed.
- Mark: **SOUND (LPN) for linear layers only.** It does not remove the round trip per nonlinearity, so by
  itself it is a cheaper version of the brief's item 6, not an escape from it. It is the right primitive to
  hand to whoever is working on constructions: it shows a single server can do the heavy linear work under a
  standard assumption at about native cost.

## 3. Speed of encrypted LLM inference, 2025 to 2026

| System | Model | Hardware | Speed | Source status |
|---|---|---|---|---|
| Vendor preview, 2026-11-30 | Llama-3.1-8B | 8x B200 | 1.7 tokens/s, 4.8 s to first token, 128-bit claimed | vendor numbers; method unpublished |
| Sylph (Park et al., arXiv 2601.18511) | Llama-3-8B, 128 encrypted tokens | 8x RTX PRO 6000 / 4x B200 | 18 s/token / 12 s/token; prefill 20 s / 26 s | paper body |
| Cerium | Llama-3-8B | 8x H100 / 8x B200 | 295 s / 134 s prefill | as cited by Sylph |
| NEXUS | Llama-3-8B | 4x A100 | 51.84 s/token amortised | as cited by Sylph |
| ROSETTA (CCS 2026, arXiv 2609.16915) | Llama-3-8B, 512 context | 1x A100 | 5.18 min end to end (CacheMir 8.16 min) | paper body; tokens generated not stated |
| THOR | BERT-base, 128 tokens | 1 GPU | about 10 min per forward pass | secondhand |
| EncryptedLLM (ICML 2025) | GPT-2 | GPU | 200x over CPU baseline; no tokens/s seen | poster abstract |
| PermLLM | ChatGLM-6B | 2 parties, LAN-like | about 3 s/token | paper abstract |
| Cascade | Llama-2-7B | multi-node | 12.71 s per pass | paper body |

Sources: <https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/>, <https://arxiv.org/abs/2601.18511>,
<https://arxiv.org/abs/2609.16915>, <https://icml.cc/virtual/2025/poster/45395>,
<https://eprint.iacr.org/2026/105> (survey; abstract only read).

Caveats on the headline figure. The independent write-up reports "nearly 2 tokens per second", a 500-token
combined limit, one user at a time, and **about 45 GiB of key material**, which is why the public demo uses
shared keys instead of per-user keys. The author did verify that a private build depended on his own key.
Sampling runs under encryption on the server, so there is no client round trip per token. I did not find
time-to-first-token or security level in that write-up; those come from the vendor.

ASIC: WHET (arXiv 2606.11541) claims sub-millisecond CKKS bootstrapping, reported for CNNs only. I found no
LLM tokens/s figure on any FHE ASIC. GPU bootstrapping is about 22 ms per CKKS bootstrap on an RTX 5090
(Cheddar, secondhand).

Reading for the brief: objection 8 said 1e3 to 1e4x too slow. The best published number is now about
600 to 900x short of 50 tokens/s (12 to 18 s/token), and the vendor claim is about 25 to 30x short, in both
cases on 8 high-end GPUs for one user, with 8B not 70B, and with a key the client cannot realistically upload
over a 20 Mbit/s link (45 GiB is about 5 hours). FHE is the only single-server option with a standard
assumption, and it moved by roughly 100x in one year.

## 4. Judgement

**Is there a published scheme where one untrusted server runs the nonlinearities itself with a security
argument that survives the known attacks?** No.

- With a **public** base model and a fixed key: broken by weight alignment (ConjFormer's own Gram attack;
  ArrowMatch and successors) and by vocabulary matching.
- With a **privately fine-tuned** model and a fixed key (ConjFormer, STIP's non-collusion assumption): the
  alignment attacks fail empirically, but the scheme is deterministic and the authors disclaim cryptographic
  security. It also violates "no retraining".
- With keyed transforms plus weight noise (AloePri): native speed and no retraining, measured attacks get
  5 to 20%, no proof, no independent cryptanalysis yet, and the DeepInvert result on sibling schemes is a
  warning.

**What the surviving (unbroken, not proven) schemes leak:**
- AloePri: the token sequence up to a fixed secret relabelling, in and out, across all requests under one key
  (lengths, equality pattern, n-gram and co-occurrence statistics); plus whatever invariants the noise does
  not destroy.
- ConjFormer: the same equality pattern, plus exact norms, pairwise inner products and attention logits at
  every layer.
- Both are substitution-cipher-class leakage. Neither paper offers a leakage definition with a reduction.

**On the brief's objections:** the literature confirms 1 (multiple independent attack papers), 3 (both
surviving schemes concede it), and 9. For 2, the published evidence is weaker than the objection assumes:
ConjFormer shows alignment attacks collapsing after per-client fine-tuning, so "private per-client weights"
does defeat the known weight attacks; what remains is determinism and the vocabulary-matching family. I found
nothing published on objections 4, 5 and 7 beyond what the brief already states.

**Gaps that are open in the literature, not closed:**
- No impossibility theorem specific to keyed inference of a public transformer. The MIT learnable-obfuscation
  result may be the nearest; I could not read it.
- No paper combines LPN-trapdoored linear layers with any server-side nonlinearity.
- Thomas et al. state they have not attacked an unrestricted permutation of the full N x d matrix, nor
  permutation plus noise beyond one model.

## 5. Ranked list for prototyping

Estimates are for Qwen2.5-7B (28 layers, d=3584, MLP 18944) and are my own, not measured.

1. **AloePri-style keyed obfuscation, as an attack target first.** About 50 tokens/s or better (the paper
   reports plaintext parity), client sends token ids only, no rounds beyond the API call. Mark: LEAKY, no
   reduction. Worth building only to run vocabulary matching, DeepInvert-style and n-gram attacks against it
   and measure the real leakage. It does not meet the brief's security bar.
2. **LPN-trapdoored delegation for the linear layers.** SOUND under LPN for the linear part; about 1.04x server
   cost. Still about 57 round trips per token at 26 ms RTT, so roughly 0.7 tokens/s unless nonlinearities are
   handled some other way. Worth a prototype only as a building block, to see whether it cuts the wire and
   client cost of the shipped additive-mask protocol.
3. **ConjFormer-style private fine-tune plus rotation.** Native speed. LEAKY (deterministic, invariants),
   needs fine-tuning. Lower priority than 1 because it gives up "no retraining" for a property AloePri gets
   from weight noise.
4. **FHE.** SOUND. Not prototype-worthy for the 50 tokens/s goal today; track it, because the gap closed from
   about 1e4x to about 30x (vendor) or 600x (published) within a year.
5. STIP, PermLLM, Centaur, Equivariant Encryption: do not prototype. BROKEN.
