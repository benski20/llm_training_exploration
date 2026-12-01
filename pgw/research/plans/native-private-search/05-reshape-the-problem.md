# 05. Reshape the problem: crypto where it matters, native elsewhere

Angle: instead of protecting every layer, look for a split (by depth, by time, by model part, or by
security notion) where the provider's native-speed work provably sees nothing useful.

Status: written under a shortened deadline. One small experiment was run (section 1.3). Sections 3 and 5
are argued from structure and literature, not measured. Papers marked "(from memory)" were not re-opened
today; the others were checked by search result only, not read in full.

## 0. Result in one paragraph

None of the reshapes reaches the goal as stated. They all fail for the same reason, which is worth more
than the individual failures: the model is public and deterministic, so anything the provider sees that is
a per-position function of the prefix can be recomputed by the provider for any guessed token and compared.
That turns a search over all prompts into a search over one token at a time. A native middle, a plaintext
KV cache, revealed attention patterns and deterministic or order-revealing encodings of states all fall to
this one attack. What survives is either the known cryptography (interaction, one-time material
proportional to the circuit, or homomorphic encryption) or a design that bends exactly one requirement.
The bends are ranked in section 6.

## 1. Cryptographic ends, native middle

### 1.1 Construction

- Client and provider run layers 1..k and L-k..L under the shipped additive-mask protocol (or HE). For
  Qwen2.5-7B with k = 3 that is about 6 of 28 layers, so about 12 trips per token instead of 57.
- The client unmasks the layer-k state h_k and sends it in plain. The provider runs layers k+1..L-k-1
  natively and returns h_{L-k}; the ends finish under masks.
- Wire: one 3584-float vector each way per token for the middle, plus the masked ends.

### 1.2 Verdict: BROKEN (prompt and output both recovered)

Attack on the input side (guess and check):

1. The provider knows the public weights, so it can compute h_k(prefix) for any prefix.
2. Position 1 depends on token 1 only. Try all tokens, keep the one whose state matches.
3. Position t depends on tokens 1..t, and 1..t-1 are now known. Try candidates for token t, keep the match.
4. Cost: at most T x |V| partial forward passes. Ordering candidates by the model's own next-token
   prediction cuts this to a handful per position (the median rank of the true token in my run was 2).

This is exactly the SipIt algorithm, and the vocab-matching attack. It needs no training and no data.

Attack on the output side: h_{L-k} of a public model, pushed through the public last layers and
unembedding, is the next-token distribution. The provider reads every generated token directly.

Literature:

- [Language Models are Injective and Hence Invertible](https://arxiv.org/abs/2510.15511), Nikolaou,
  Mencattini, Crisostomi, Santilli, Panagakis, Rodola, ICLR 2026. Proves the map from prompt to hidden
  states is almost surely injective (for weights from a continuous distribution, preserved by gradient
  training), reports no collisions in billions of tests on six models, and gives SipIt, which recovers the
  exact prompt in at most T x |V| steps.
- [Hidden No More: Attacking and Defending Private Third-Party LLM Inference](https://proceedings.mlr.press/v267/thomas25b.html),
  Thomas, Zahran, Choi, Potti, Goldblum, Pal, ICML 2025 ([arXiv 2505.18332](https://arxiv.org/abs/2505.18332)).
  Vocab-matching attack; near-perfect prompt recovery on Gemma 2 and Llama 3.1 across layers, including
  when states are permuted along the sequence or hidden dimension and with noise. Breaks
  [PermLLM](https://arxiv.org/abs/2405.18744), STIP and [Centaur](https://arxiv.org/abs/2412.10652).
- [Depth Gives a False Sense of Privacy: LLM Internal States Inversion](https://arxiv.org/abs/2507.16372),
  Dong et al., USENIX Security 2025. Four attacks (white-box optimisation, black-box, learned
  "translation" inverter) on deep-layer states; recovers prompts up to 4,112 tokens. Tests quantisation,
  dropout, noisy embeddings and Laplace DP as defences.
- [Prompt Inversion Attack against Collaborative Inference of LLMs](https://arxiv.org/abs/2503.09022) and
  [Prompt Inference Attack on Distributed LLM Inference Frameworks](https://arxiv.org/abs/2503.09291), 2025.
  Same threat for a participant that holds only middle layers.
- [Model Inversion in Split Learning for Personalized LLMs](https://arxiv.org/abs/2501.05965), 2025.
  Two-stage learned inversion from a deep block (example at block 20).
- [What Does the Server See?](https://arxiv.org/abs/2605.23158), 2026. A simple white-box attack on split
  inference activations; ties its success to injectivity. (Abstract only.)
- [Text Embeddings Reveal (Almost) As Much As Text](https://arxiv.org/abs/2310.06816), Morris et al.,
  EMNLP 2023 (vec2text), and [Language Model Inversion](https://arxiv.org/abs/2311.13647), Morris et al.,
  ICLR 2024 (from memory): even one pooled vector, or one output distribution, inverts well. A full
  per-position state sequence is far easier.

### 1.3 Experiment: does noise open a gap between "usable" and "invertible"?

Script: `/tmp/claude-0/-home-user-llm-training-exploration/ccb74ae1-1118-5730-a172-4d0053661708/scratchpad/reshape/inv.py`
Qwen2.5-0.5B-Instruct, CPU, one 20-token prompt, Gaussian noise added to the state entering layer 12 of 24.
Noise is given as a multiple of the state's per-coordinate RMS.

| Noise (x RMS) | Model top-1 agreement with clean run | KL to clean (nats) | Token recovery by guess and check |
|---|---|---|---|
| 0 | 1.00 | 0.000 | 1.00 |
| 0.1 | 0.97 | 0.004 | 1.00 |
| 0.3 | 0.88 | 0.038 | 1.00 |
| 1 | 0.53 | 1.0 | 1.00 |
| 3 | 0.17 | 6.6 | 0.99 |
| 10 | 0.00 | 10.7 | 0.46 |

The gap runs the wrong way. The model is unusable at noise 1; the attack still works at noise 3.

Limits of this measurement, stated plainly:

- One prompt, one layer, one small model. It is a sanity check of the mechanism, not a benchmark.
- The attack compared the true token against only the 31 most likely alternatives, with the prefix known.
  Against the full 151,936-token vocabulary the noise threshold would be lower. The distance from the true
  state to the nearest wrong candidate was 0.26 to 0.57 of the state norm; a back-of-envelope estimate
  from that puts the full-vocabulary threshold near noise 1 to 2, still at or above where the model fails.
  That estimate is not measured.
- The attack used one position at a time. Later positions also carry information about earlier tokens, so
  a joint attack is stronger.

Why the direction is structural: the attacker tests a few hypotheses against a 896-dimensional (3584 at
7B) observation, which tolerates noise that grows with the square root of the dimension. The model needs
the state itself to stay accurate.

### 1.4 Is there a transformation of the mid-layer state with a hardness argument?

No, and the argument is short. Let F be the public middle stack.

- If the provider runs F with the public weights unchanged on an input z, then z must be a state F
  computes correctly on. A generic trained F has no non-trivial symmetry in its input space, so z is h_k
  up to F's own tolerance. That is the noise case above.
- If the provider runs a transformed F' on a transformed state (rotation R on the residual stream,
  permutations and scalings inside blocks), the provider holds F' and the public F. R is the solution of
  an orthogonal Procrustes problem between them: one SVD. This is objection 1 and it stands.
- If the client's first layers are secret and not function-preserving (a private front end, lightly tuned
  so F still works), z still has to land where the frozen public F expects it, which is near the public
  h_k. Guess and check against public states then works with a tolerance. I did not measure this case.

Sequence shuffling and hidden-dimension shuffling are already broken in "Hidden No More". The only
published repair, [Cascade](https://arxiv.org/abs/2507.05228) (token sharding), needs several
non-colluding nodes, which the brief rules out.

## 2. Split along time: private prompt, then trip-free decode without training

### 2.1 What is real here

The prompt side is cheap in trips. The whole prompt goes through the mask protocol as one batch: 57 trips
total, whatever the prompt length (bytes scale with length). So the first token, classification and
short extractive answers are already reachable privately inside time-to-first-token. The problem is only
the following tokens.

### 2.2 Client holds the KV cache or final states in plain: cheapest exact next token

- The KV cache is small: 28 layers x 2 x 512 floats, about 29k floats per token at 7B.
- But every new token must pass through all 28 MLP blocks, and the MLP input depends on the new token.
  There is no exact shortcut: the client would need all 7B weights and about 14 GFLOP per token, 700
  GFLOP/s at 50 tokens/s. That is running the model locally. Verdict: exact and SOUND, but it is not a
  light client.
- Handing the plaintext KV cache to the provider instead: BROKEN. Keys and values are linear images of the
  hidden states; guess and check applies.

### 2.3 A one-time "continuation capability"

Claim: there is no third kind of object. If the provider continues alone, it holds an encoding of the
state, computes the next step, and must not learn the result. That is by definition one of:

| Object | One-time material | Online speed | Known basis |
|---|---|---|---|
| Garbled circuit / one-time truth tables (a randomized encoding) | Proportional to circuit size, per token | Near native | One-way functions |
| Homomorphic encryption (compact, reusable key) | Small | 1e3 to 1e4 x slow | LWE |
| Program obfuscation or reusable garbling | Small | Far slower than HE | Built from HE-like tools |
| One-time program | Small | Native | Needs hardware tokens |

- A scheme where the provider turns Enc(x) into Enc(f(x)) with a short reusable key and no interaction is
  a homomorphic encryption scheme for f. The owner's "transformed model plus light key" idea is exactly a
  request for a special-purpose symmetric HE for one transformer. Any proposal should be judged as that.
- One-time programs: [Goldwasser, Kalai, Rothblum, CRYPTO 2008](https://www.iacr.org/archive/crypto2008/51570039/51570039.pdf)
  need one-time-memory hardware tokens. Without them a program can be re-run on other inputs.
- Randomized encodings (Applebaum, Ishai, Kushilevitz, 2004 to 2006, from memory): the encoding is cheap
  to compute per gate but its size is at least the circuit size. I know of no route below that except HE.
  This is a "no known construction" statement, not a proved lower bound. Mark: OPEN in theory, closed in
  practice.
- Instance hiding ([Abadi, Feigenbaum, Kilian, JCSS 1989](https://dblp.org/rec/journals/jcss/AbadiFK89))
  is the information-theoretic version of the single-server question. Its negative results concern
  NP-hard functions and do not directly bound this case; I cite it as the right framework, not as a proof.

Size of the one-time material at 7B, per token:

- MLP only: 28 x 18944 = 530k SiLU gates. With 8-bit masked inputs a one-time table is 256 bytes, so about
  136 MB per token.
- Attention: about 100k x context-length secret-by-secret products per token (value mixing dominates).
  At 1,000 tokens of context that is 1e8 products, which is where "tens of GB" in objection 7 comes from.
- Objection 7 stands. The attention term is the one to attack. The obvious reshape, revealing attention
  weights so value mixing becomes linear on masked data, is BROKEN: attention patterns are a deterministic
  per-position function of the prefix under a public model (section 4.1).

Verdict for 2.3: SOUND constructions exist (garbling) but miss the wire budget by three orders of
magnitude; nothing new found.

## 3. Split along the model: client mixes context, provider is a stateless lookup

Weights at 7B per layer: attention 29.4M (q and o 12.85M each, k and v 1.83M each), MLP 203.7M. The MLP
holds 87% of the weights, so "attention has almost no weights" is only roughly true: the client would
still hold 0.8B attention weights and do about 1.6 GFLOP per token.

Three independent problems:

1. Adaptivity. x_{l+1} = x_l + Attn(x_l) + MLP(x_l + Attn(x_l)). Each MLP query depends on the previous
   answer. A stock transformer needs L sequential provider queries per token: 28 at 7B. That is the
   per-layer trip the brief rules out.
2. The query is the secret. The MLP input is the residual stream, which inverts. So each query needs
   private function evaluation of 18,944 gated products, which is the original problem.
3. PIR does not fit. Private information retrieval hides an index into a table. The MLP output is a dense
   sum over all 18,944 "memories" ([Geva et al., EMNLP 2021](https://arxiv.org/abs/2012.14913)); SwiGLU
   activations are not sparse. A sparse replacement (transcoder) is retraining, and computing which
   entries fire is itself the weight-heavy step.

Trading depth for width without retraining:

- [Transformer Layers as Painters](https://arxiv.org/abs/2407.09298), Sun, Pickett, Nain, Jones, AAAI
  2025: frozen models tolerate skipping or parallelising some middle layers, with graceful but real loss;
  early and late layers do not tolerate it.
- [Leveraging the True Depth of LLMs](https://arxiv.org/abs/2502.02790), 2025: pairs of layers in
  parallel, no retraining, about 1.2x throughput for about 1.5% accuracy on Llama 2 7B.

So depth can drop by perhaps 1.2x to 2x, not from 28 to 1. Verdict: BROKEN as a route to few trips; the
adaptivity count is 28 per token and the queries leak unless each is already a private evaluation.

## 4. Alternative security notions

### 4.1 The lemma that sorts them

Guess-and-check lemma (informal). Suppose the provider's view contains, for each position t, a value
y_t = g(x_1..x_t) where g is deterministic and the provider can evaluate g on guesses. If y_t separates
candidate tokens, the prompt is recovered in at most T x |V| evaluations. With a language-model prior the
expected work is a few evaluations per token.

Consequences:

- Structure-only leakage (attention patterns, activation sign patterns, which neurons fire): LEAKY to the
  point of BROKEN. Each is such a g.
- Deterministic or order-revealing encryption of states: these notions are sound for messages the
  adversary cannot predict (Bellare, Boldyreva, O'Neill, CRYPTO 2007, from memory). A whole prompt has
  hundreds of bits of entropy, but the states arrive one position at a time and each step adds only a few
  bits given the prefix. Security drops from 2^(bits x T) to T x 2^bits. Equality or order leakage with a
  good prior is the setting of the inference attacks on encrypted databases (Naveed, Kamara, Wright, CCS
  2015, from memory). The provider cannot run g without the key, so the attack becomes statistical
  (objection 3) instead of exact. Verdict: LEAKY, not acceptable.
- Decoys and k-anonymity: the provider sees K prompts, one real. Leakage is the set. Cost is K times the
  compute. It is only a real guarantee if decoys come from the same distribution as real prompts, which
  nobody can sample; repeated queries on one topic intersect the sets. Verdict: LEAKY, heuristic.
- Unlinkability (the provider sees content but not who sent it): needs a relay, which is a second party,
  and prompt content often identifies the sender anyway.

### 4.2 What a security reviewer would accept as "on-prem-like"

Only this: the provider's view can be simulated from public sizes alone. Concretely, leakage = prompt
length, output length, timing, and which model. That is the standard semi-honest simulation definition.
Anything that reveals a per-position function of content fails by the lemma.

One further notion is honest and precise, though weaker: span-level leakage. The client declares which
spans are secret; the leakage function is "everything else, plus span positions and lengths". It is met
information-theoretically if secret spans never leave the client. A reviewer will accept the statement
as precise and will not accept it as on-prem-like, because the context around a span often gives it away.

Constructions meeting the strict notion at native speed with one provider: none found.

Active attacker: every design here is semi-honest. A provider that deviates can return wrong states. In
the mask protocol that yields wrong answers, and possibly a selective-failure channel if the client's
visible behaviour depends on the result. Not analysed further.

## 5. Adjacent designs that bend one requirement

| Design | Requirement bent | By how much | Mark |
|---|---|---|---|
| Client drafts with a small local model, provider verifies a chunk per protocol pass | Light client; speed | Client runs a 0.5B to 1.5B model; trips per accepted token fall by the accepted run length (roughly 3x to 5x, my estimate) | SOUND, same assumption as the mask protocol |
| Parallel streams per pass (answer skeleton, then expand points in parallel; Skeleton-of-Thought, Ning et al. 2023, from memory) | Single-stream speed becomes aggregate speed | B streams give B tokens per 57 trips; uplink bytes, not trips, become the limit at 20 Mbit/s | SOUND, changes output style |
| Public prefix native, private suffix under masks | Nothing, but helps only prompt time | Decode tokens all depend on the private part | SOUND, no decode gain |
| Private short answers only (classification, extraction, routing) | Output length | 57 trips per request, hidden in time-to-first-token | SOUND today |
| Layer skipping or pairing in the middle | Exactness | 1.2x to 2x fewer trips, some accuracy loss | SOUND, small gain |
| Secret spans stay on the client, template goes to the provider | Security notion | Span-level leakage instead of length-only | LEAKY, exact leakage stated |
| Two models: local small model handles private data, provider model sees sanitised requests | Security notion and light client | Leakage is whatever the local model writes | LEAKY, auditable |

Not found: anything at 50 tokens/s single-stream with one provider, a light client and length-only leakage.

## 6. Ranked list

Token rates below are rough estimates from trip counts at 26 ms RTT, not measurements.

1. Private short-answer mode. Works with the shipped protocol: about 1.5 s per request regardless of
   prompt length. No research risk. Worth packaging as a product shape before anything else.
2. Draft-and-verify in chunks, combined with parallel streams. Perhaps 2 to 5 tokens/s single-stream and
   more in aggregate, limited by uplink bytes. Already planned elsewhere in this repository; this report
   adds only that it is the best sound option in this angle.
3. Cheaper one-time material for attention. The only route to trip-free decode that is sound. It needs a
   1,000x reduction in the attention term to fit home uplink. No idea found here; worth one focused
   attempt because the MLP term alone (about 136 MB per token) is already too big for 50 tokens/s on a
   20 Mbit/s uplink, so this likely needs a better line as well.
4. Span-level leakage mode at native speed. 50+ tokens/s today. Only as an explicitly weaker tier, never
   described as cryptographic privacy of the prompt.

Not worth a prototype: native middle (section 1), plaintext KV cache at the provider, revealed attention
patterns, MLP-as-lookup with PIR, deterministic or order-revealing state encodings, decoy mixing.

## 7. On the brief's objections

- Objections 1, 3, 4, 5: I tried to find holes and found none. Small noise that the model tolerates
  (the only way to make objection 4's "ignored randomness" not exactly ignorable) is the case measured in
  1.3, and it fails.
- Objection 7: the estimate is right and the attention term dominates. I found no reshape that removes it
  without revealing a per-position function of the prefix.
- New general statement added: the guess-and-check lemma (4.1). It should be the first test applied to
  any future proposal: list everything the provider sees per position and ask whether the provider could
  recompute it for a guessed token.
