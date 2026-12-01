# 04 - Offline/online designs: all cryptography ahead of time

Scope: designs where the heavy cryptography happens before the prompt exists (client idle time, or the
provider's idle GPUs working on encrypted seeds), so that the online phase is non-interactive and close to
native speed. Target: Qwen2.5-7B, one honest-but-curious provider, client on 26 ms RTT / 20 Mbit/s up.

**Verdict in one paragraph.** No offline/online design reaches 50 tokens/s, and none comes within three
orders of magnitude. The realistic floor for one-time material with modern garbling is about 3 to 5 GB per
token *before* attention, plus roughly 0.06 to 0.4 GB per token *per context position* for attention
(hundreds of GB per token at a 2,000-token context). The brief's "tens of GB" is right only for contexts of
about 100 tokens. The provider cannot generate this material blind with any practical primitive: doing so is
exactly succinct garbling / laconic function evaluation, which exists from LWE but costs the provider more
than plain FHE. Correlated randomness alone (silent OT/VOLE/triples) does not give a single-server
non-interactive online phase; it only compresses a correlation that still needs two online evaluators.
Homomorphic secret sharing with the client as "second server" is non-interactive in the literal sense, but
the client's stream costs more than running the model locally. The reason all of these fail is the same and
is stated in section 1.

Status of numbers: gate counts and byte totals are my own arithmetic from the cited per-gate formulas. Nothing
here was implemented or measured. Paper facts marked (checked) were read from the paper's abstract page during
this search; those marked (recalled) are from memory and should be confirmed before being quoted.

---

## 1. The structural fact that decides everything

The setting is unusual for secure computation: the function (the model) is **public**, the only secret is
the client's input, and the output goes only to the client. Three consequences:

1. **FHE is already round-optimal and client-optimal for this setting.** Client sends Enc(x), provider
   returns Enc(f(x)). Its only defect is provider speed. Reusable garbled circuits, laconic function
   evaluation, succinct functional encryption and one-time programs all add machinery on top of FHE to give
   properties we do not need (the server learning the output, hiding the function). They cannot be faster
   than FHE for this job.
2. **Garbling's only advantage is cheap evaluation, paid for with one-time material that is linear in the
   circuit and must be produced by someone who knows the secret randomness.** The provider is the evaluator,
   so it cannot be the garbler. That leaves the client (work and bytes at least linear in the circuit), or
   the provider working under encryption (which is FHE or worse).
3. **The model being public means the client can always run it locally.** Any design where the client's
   per-token compute is at least one forward pass (about 7.6e9 multiply-adds), in idle time or not, is
   dominated by local inference. This kills client-side garbling and single-provider HSS immediately.

The bandwidth budget makes point 2 concrete. 20 Mbit/s is 2.5 MB/s. At 50 tokens/s that is **50 kB per
token** if material is streamed at the rate it is used. A full 24 hours of idle upload is 216 GB.

## 2. Gate inventory for one decode step (Qwen2.5-7B, KV cache, context T)

28 layers, d = 3584, MLP hidden 18944, 28 query heads of dimension 128 (4 KV heads, grouped), SwiGLU, RMSNorm.

| Component | Count per token | Kind |
|---|---|---|
| SiLU in MLP | 28 x 18944 = 530k | unary nonlinearity |
| SwiGLU gate x up product | 530k | secret x secret product |
| RMSNorm squares (57 norms x 3584) | 204k | unary (squaring) |
| RMSNorm rsqrt | 57 | unary, high precision |
| RMSNorm scale (scalar x vector) | 204k | secret x secret product, shared multiplicand |
| Truncation / rescale after each linear output | about 49.7k x 28 = 1.39M | unary (bit extraction) |
| Attention scores q.k | 28 x 28 x 128 x T = 100k x T | secret x secret product |
| Softmax | 28 x 28 x T = 784 x T exp, 784 reciprocals | unary |
| Attention-weighted sum of V | 100k x T | secret x secret product |
| Sampling (if done inside) | 152k comparisons after a 545M-MAC head | unary |

Totals: about 0.73M unary + 0.73M binary + 1.39M truncations, independent of context, plus **about 202k x T
secret products for attention** (4.0e8 at T = 2000, 8.1e8 at T = 4000). The brief's "about 1M scalar
nonlinearities" and "about 100k x context" are both right to within a factor of 2; the attention term is
2 x 100k x T because the value mix is a second set of products.

Plain cost for comparison: 6.5e9 MACs in the 28 layers plus 0.55e9 in the output head. Attention itself is
only 202k x T MACs, about 5% of the total at T = 2000.

## 3. Garbling and randomized encodings: how low the material really goes

### 3.1 Per-gate sizes with current schemes

| Scheme | What it gives | Size for our gates (lambda = 128) |
|---|---|---|
| Half-gates (Zahur-Rosulek-Evans 2015), three-halves (Rosulek-Roy 2021) | 2 lambda or 1.5 lambda bits per AND, XOR free | 16-bit compare+mux about 1 kB; 8x8 product about 1.5 to 2 kB; 16x16 product about 6 to 8 kB |
| BMR16 arithmetic labels (Ball-Malkin-Rosulek 2016); "Garbled neural networks are practical" (Ball-Carmer-Malkin-Rosulek-Schimanski 2019) | addition and public-constant multiplication free over small-prime CRT residues; sign/truncation via mixed radix | linear layers free in bytes; each sign/truncation costs on the order of thousands of ciphertexts (recalled), i.e. tens of kB |
| One-hot garbling (Heath-Kolesnikov 2021) | outer product of an n-bit value known (masked) to the evaluator with an m-bit secret for about (2(n-1) + m) lambda bits (recalled) | 8x8 product about 0.3 to 0.5 kB after mask corrections; best case for attention because one query element is reused across T keys |
| logrow lookup tables (Heath-Kolesnikov-Ng, EUROCRYPT 2024) | N-row, m-bit-output table for (n-1) lambda + n m lambda + N m bits (checked) | 8-bit in, 16-bit out: 0.11 + 2.05 + 0.51 = 2.7 kB; 8-in 8-out: 1.4 kB; 12-in 16-out: 11 kB |
| Efficient arithmetic in garbled circuits (Heath, EUROCRYPT 2024) | every gate over Z_m costs O(l lambda) bits, l = log m, symmetric-key only (checked) | 16-bit ring: constant x 256 B per gate; 24-bit: constant x 384 B |
| New ways to garble arithmetic circuits (Ball-Li-Lin-Liu, EUROCRYPT 2023) | constant rate for *large* bounded integers from DCR; O(lambda) rate over Z_p from DCR or LWE (checked) | constant rate only when values are much longer than lambda; for 16-bit values a gate is still a few group elements (0.4 kB and up) and costs public-key operations |
| Rate-1 arithmetic garbling from HSS (Meyer-Orlandi-Roy-Scholl 2024) | one or two Damgard-Jurik ciphertexts per multiplication, addition free (checked) | one ciphertext is (zeta+1) log N bits, at least 0.75 kB at a 3072-bit modulus; evaluation is a modular exponentiation per gate |
| Silent circuit relinearisation (Meyer-Orlandi-Roy-Scholl, CRYPTO 2025) | size O(s / log log s) (lambda + log B) bits from DCR + circular security (checked) | sublinear only by a log log factor: about 2x at our sizes, with public-key work per gate |
| BitGC (Liu-Wang-Yang-Yu, EUROCRYPT 2025) | 1 bit per Boolean gate from RLWE or NTRU; garbler and evaluator each do O(1) homomorphic operations per gate, no bootstrapping (checked) | smallest known, but Boolean only (public-weight linear layers are not free: about 1e12 gates per token) and both sides do HE-grade work per gate |
| Tri-state circuits (Heath-Kolesnikov-Ostrovsky, CRYPTO 2023) | garbled RAM-style machinery; helps data-dependent access, not arithmetic density | no reduction for our gate mix |

There is no scheme that garbles a 16-bit nonlinear scalar gate in much under about 0.5 to 1 kB with
symmetric-key evaluation. Four independent routes (Boolean half-gates, logrow tables, Heath's arithmetic
gates, one-hot products) land in the same place, because each needs on the order of (bit length) x lambda
bits to convert between a linearly homomorphic label and something a table can be keyed on.

### 3.2 Total per token

Optimistic per-gate figures, 8-bit activations with 24-bit accumulators:

| Part | Count | Per gate | Total |
|---|---|---|---|
| Truncation / arithmetic-to-table conversion | 1.39M | 0.4 to 1 kB | 0.6 to 1.4 GB |
| Unary nonlinearities (SiLU, squares) | 0.73M | 1.4 to 2.7 kB | 1.0 to 2.0 GB |
| Binary products (SwiGLU, norm scale) | 0.73M | 0.5 to 2 kB | 0.4 to 1.5 GB |
| **Context-independent subtotal** | | | **about 2 to 5 GB per token** |
| Attention products | 202k x T | 0.3 to 2 kB | 0.06 to 0.4 GB per context position |
| Attention at T = 2000 | 4.0e8 | | **120 to 800 GB per token** |

A hard floor for attention under any symmetric-key garbling is one lambda-bit ciphertext per product:
16 B x 4.0e8 = 6.4 GB per token at T = 2000. No known scheme achieves that for multi-bit products.

Against the budget: 3 GB per token is 20 minutes of upload per token at 20 Mbit/s, 60,000 times over the
50 kB budget. A whole day of idle upload buys about 50 to 100 tokens with no attention at all.

### 3.3 Who can generate it

- **Client.** With arithmetic labels the garbler must push the zero-labels through every public linear layer:
  one matrix-vector product per label component (4 to 16 components), so 4 to 16 forward passes of integer
  arithmetic per token, plus about 1e8 to 1e9 hash calls. This exceeds local inference. The label
  push-through can be delegated to the provider under linearly homomorphic encryption in the style of
  Gazelle/Delphi (Juvekar et al. 2018; Mishra et al. 2020), which fixes client compute but not bytes: the
  tables still have to be uploaded.
- **Provider, blind.** For the provider to derive usable material from a short client seed without learning
  the labels is by definition a succinct randomized encoding of the circuit. See section 4.
- **Provider under FHE, then client decrypts.** The decryption round costs at least as many bytes as the
  material, so nothing is saved.

### 3.4 Online speed is not native either

Evaluating arithmetic labels multiplies linear-layer work by the label length (4 to 16x), and each table gate
costs N hash evaluations with logrow (256 per 8-bit table). 2.9M gates x 256 hashes is 7e8 hashes per token
before attention: roughly a second on one GPU, not 20 ms. Reading several GB of material per token at 50
tokens/s is over 100 GB/s of storage bandwidth.

### 3.5 An invented shortcut and why it fails

**Masked-clear evaluation with one-time tables.** Provider holds x + r in the clear over Z_{2^24}, applies
public W natively (truly native speed), takes the top 8 bits locally (truncation of a masked value is free up
to a one-unit carry error), and looks up T[u] = g(u - rho) + r_out in a 256-entry table: 768 B per gate, no
online cryptography, perfect secrecy *if the provider sees only one row*.
Status: **BROKEN** as stated. T is the public function g cyclically shifted by rho, so holding the whole
table reveals rho and hence x. Encrypting rows under per-row keys requires a key that follows the value
through the linear layer, i.e. a linearly homomorphic label, and a label of x is not a label of its top
bits. Repairing it reproduces arithmetic garbling at the sizes in 3.1. This is the one-time truth table of
Ishai-Kushilevitz-Meldgaard-Orlandi-Paskin-Cherniavsky (TCC 2013), which is secure precisely because the
table is *shared between two parties*.

## 4. Theory verdict: single-server, online-non-interactive, from correlated randomness

Formalisation. Client and provider hold correlated randomness (R_C, R_S). Online the client sends one message
m(x, R_C) that does not depend on any provider message; the provider computes an encoding of f(x) that only
the client can open. Privacy against the provider means (R_S, m) reveals nothing about x. So **(R_S, m) is a
randomized encoding of f(x)** with a one-time-padded output, and the offline material is the part of the
encoding that does not depend on x. Everything follows from what is known about randomized encodings.

| Statement | Source | What it gives us |
|---|---|---|
| Decomposable randomized encodings of size O(lambda |C|) exist from one-way functions (Yao; Applebaum-Ishai-Kushilevitz) | classical | The garbled-circuit design of section 3. R_S is linear in the circuit. |
| Information-theoretic randomized encodings are known only for formulas / branching programs (NC1), with size polynomial in formula size | Ishai-Kushilevitz 2000; Applebaum-Ishai-Kushilevitz 2004 | No unconditional route for a depth-hundreds transformer. One-time truth tables give perfect security for any function but need two holders of the table. |
| Correlated randomness gives online-optimal 2PC, both parties active online | Ishai et al., TCC 2013; Beaver 1995 | Needs two online evaluators. With one evaluator holding both halves there is no secrecy. |
| Pseudorandom correlation generators and functions compress OT, VOLE, OLE and triple correlations to short seeds under LPN / ring-LPN | Boyle-Couteau-Gilboa-Ishai-Kohl-Scholl, CRYPTO 2019 and 2020; PCFs, FOCS 2020 | Removes offline *communication* for two-party protocols. Does not remove the online rounds, because Beaver/FSS-style evaluation needs the client to see masked values. A PCG for the "garbled circuit" correlation (provider expands a seed into a garbled circuit, client keeps the labels) is exactly succinct garbling. |
| Function secret sharing gives 2PC with preprocessing where masked wire values are public to both parties | Boyle-Gilboa-Ishai, TCC 2019; Boyle et al., EUROCRYPT 2021 | One message each way per nonlinear layer. This is the brief's objection 6 (about 57 trips per token). GPU systems built on it (Orca; SIGMA, PETS 2024: Llama2-13B in 44 s, GPT-2 in 1.6 s, checked) are two-party with a dealer. |
| Laconic function evaluation: digest, ciphertext and encryption time polynomial in depth and independent of circuit size, from LWE | Quach-Wee-Wichs, FOCS 2018 (checked) | **Existence proof that the provider can derive everything from a short client message.** Decryption is a lattice ABE-style homomorphic evaluation over the whole circuit, heavier than FHE evaluation. |
| Reusable garbled circuits / succinct single-key functional encryption from LWE | Goldwasser-Kalai-Popa-Vaikuntanathan-Zeldovich, STOC 2013 | Client work independent of circuit size and material reusable across tokens, but the provider runs FHE evaluation *plus* ABE over the FHE evaluation circuit per output ciphertext bit. Strictly slower than FHE. |
| Succinct randomized encodings for Turing machines from indistinguishability obfuscation | Bitansky-Garg-Lin-Pass-Telang; Canetti-Holmgren-Jain-Vaikuntanathan; Koppula-Lewko-Waters, STOC 2015 | Not practical. |
| Functional encryption with output-compressing / compact ciphertexts implies obfuscation | Ananth-Jain; Bitansky-Vaikuntanathan 2015; Lin-Pass-Seth-Telang 2016 | A cheap way for the client to release "a key that opens only the garbled circuit computed under FHE and not the seed" would be compact functional encryption. This is why "FHE offline, reveal a key online" does not work: any key that opens the provider's ciphertext of the material also opens the seed it was computed from (I checked key switching and proxy re-encryption variants; the switching key ties the two secrets together). |
| One-time programs need one-time-memory hardware tokens | Goldwasser-Kalai-Rothblum, CRYPTO 2008 | In software, the garbled circuit plus client-chosen input labels already is the one-time program; nothing extra is available. |
| Non-interactive secure computation | Ishai-Kushilevitz-Ostrovsky-Prabhakaran-Sahai, EUROCRYPT 2011 | Concerns malicious security of two-message protocols built on OT; does not change the cost picture. |

**Verdict.** A single-server protocol with a non-interactive online phase exists in three forms only:
(a) garbling, with material linear in the circuit that the client must produce; (b) FHE, with no material and
slow provider; (c) LFE / reusable garbling from LWE, with short client messages and a provider slower than
FHE. Correlated randomness from PCGs is not a fourth option. I know of no impossibility theorem ruling out a
succinct encoding whose decoding costs O(1) symmetric-key operations per gate; it is **OPEN**, but it would
be a result at least as strong as near-native FHE, and no candidate exists.

There is also no known way to split FHE so the heavy work is input-independent. Everything the provider
computes offline under FHE stays a ciphertext, and turning it into something usable online needs either a
client decryption (bytes equal to the material) or compact functional encryption.

## 5. Homomorphic and function secret sharing with the client as the "second server"

HSS (Boyle-Gilboa-Ishai, CRYPTO 2016, from DDH; Orlandi-Scholl-Yakoubov and Roy-Singh 2021 from DCR;
Boyle-Kohl-Scholl 2019 from LWE): the input is split into two shares, each server evaluates the program on
its own share with no communication, and the two outputs are additive shares of f(x).

**The client-key-stream variant, worked out.** Client keeps share s_1, sends share s_0 to the provider. The
provider computes y_0 = Eval(0, s_0, f). The client computes y_1 = Eval(1, s_1, f) and outputs y_0 + y_1.
- Does the client's stream depend on provider messages? **No.** Eval(1, .) depends only on s_1, so in the
  literal sense the client never waits on the provider within a token, and it never even has to send its
  stream: it keeps y_1. Across tokens it must wait once, because the next input is the sampled token.
- What must the client compute per token? **The entire evaluation on its share**: one HSS multiplication per
  multiplication in the model. In the group-based schemes that is a modular exponentiation plus a
  distributed-discrete-log conversion per restricted multiplication, and public weights do not come free in
  the restricted-multiplication model without extra structure. Even granting free public linear maps, the
  client performs the 1.5M nonlinear gates as branching-program steps (thousands of group operations each)
  and, more to the point, its share must pass through every linear layer: at least 7e9 big-integer
  operations per token. Local plaintext inference is 7e9 small multiply-adds.
- Can it be streamed ahead? The share evaluation is input-dependent (s_1 is a share of x), so it cannot be
  done before the prompt exists unless the share is a pure random mask chosen in advance. With a
  pre-chosen mask r as s_1 the client can evaluate ahead in idle time, but the cost is still a full HSS
  evaluation per future token.

Status: **SOUND** (DDH, DCR or LWE, honest-but-curious) and literally non-interactive, but **dominated by
local inference** by 3 to 6 orders of magnitude of client compute. HSS trades communication for computation;
it never reduces the second party's work below the size of the program.

**Function secret sharing variant.** Each party evaluates its key at the *public masked wire value*. The
client would need each masked value to evaluate its key, which is one round trip per nonlinear layer. If the
provider holds both keys it learns the masks. There is no single-server form. Status: reduces to objection 6.

**Could the provider play both servers under encryption?** Evaluating server 1's computation homomorphically
is FHE of something more expensive than f.

## 6. Where attention fits

Attention needs no weights between the Q/K/V projections and the output projection, so the client could hold
the KV cache in the clear.

- Client state: 28 layers x 2 x 512 x T values (grouped KV heads) = 57M values at T = 2000, about 115 MB.
- Client compute: 202k x T MACs per token, 4.0e8 at T = 2000, which is 5% of a forward pass. At 50 tokens/s
  that is about 40 GFLOP/s: a laptop can do it, a phone with difficulty. "Lightweight" is a stretch.
- Wire per layer: client must learn q (3584), k (512), v (512) and return the mixed output (3584), about
  8k values, 16 to 25 kB per layer in masked form.
- **Trips: one per layer, 28 per token.** Layer l+1's query depends on layer l's output, so the trips are
  strictly sequential: 28 x 26 ms = 0.73 s per token, 1.4 tokens/s. This violates the brief's main constraint
  and halves the round count of the shipped additive-mask protocol at best.
- What remains at the provider if attention is removed: the context-independent 2.9M gates of section 2,
  i.e. the 2 to 5 GB per token of section 3.2. Removing attention fixes the context scaling only.

So client-side attention converts the worst term of the garbling design (hundreds of GB) into 28 round trips.
It cannot be made trip-free, and it does not rescue the offline material problem.

Related: even with everything else solved, sampling outside the circuit needs one trip per token, capping a
single stream at 1 / 26 ms = 38 tokens/s. Reaching 50 needs in-circuit sampling (a 545M-MAC head plus 152k
comparisons, about 150 MB more material) or the provider returning a masked hidden state for the client to
finish (545M MACs per token on the client).

## 7. Hybrid levelled HE with client-aided refresh every k layers

Client decrypts and re-encrypts instead of the provider bootstrapping.

- Depth: polynomial SiLU 4 to 5 levels plus 1 for the product; rsqrt by Newton iteration 6 to 10; softmax 10
  or more; so one transformer layer consumes about 25 to 30 levels. CKKS at ring dimension 2^16 and 128-bit
  security supports about 30 levels, 2^17 about 60. So k is 1 at 2^16 and 2 at 2^17.
- Trips per token: 14 to 28, no better than the additive-mask protocol.
- Bytes per refresh: the decode-step state fits one or two ciphertexts (3584 or 18944 slots). Download at
  the lowest level is about 1 MB; upload of a fresh ciphertext with a seeded half is about 5 MB at 12 levels
  and 13 MB at 30 levels. At 2.5 MB/s that is 2 to 5 s of upload *per refresh*, so about 1 minute per token
  from bandwidth alone.
- Provider compute: the state of the art for fully non-interactive CKKS inference is Cachemir (Yu et al.,
  arXiv 2602.11470, Feb 2026): under 100 s per generated token for Llama-3-8B on GPU, with KV cache and
  optimised bootstrapping placement (checked from the abstract; hardware and context length not stated
  there, not peer reviewed). Bootstrapping is commonly the majority of CKKS inference time, so client-aided
  refresh might bring provider time to the order of 10 to 30 s per token. That is my estimate, not a measured
  figure. Plain inference is about 20 ms per token: a 500 to 5000x gap.
- Client compute: a handful of ring-dimension-2^16 encryptions and decryptions per trip, a few ms each.
- Security basis: RLWE, honest-but-curious. Note the known caveat that CKKS decryptions shown back to an
  adversary leak the key unless noise flooding is added (Li-Micciancio, EUROCRYPT 2021); here the client
  re-encrypts and never returns plaintexts, so the provider only sees fresh ciphertexts.

Status: **SOUND**, but slower than the additive-mask protocol on every axis except client compute.

## 8. Summary table

| Design | One-time bytes per token | Client compute per token | Provider compute vs plain | Trips per token | Security basis | Status |
|---|---|---|---|---|---|---|
| A. Client garbles everything (arithmetic labels + logrow/one-hot) | 2 to 5 GB + 0.06 to 0.4 GB x T | 4 to 16 forward passes + 1e9 hashes (idle time) | about 10 to 50x online, no attention; far worse with | 0 (with in-circuit sampling) | one-way functions / circular correlation-robust hash | SOUND, infeasible bytes |
| B. As A, label push-through delegated under linear HE | same upload, plus tens of MB download | about 1e9 hashes + decryptions | A online, plus one HE linear pass offline per token | 0 online | + RLWE | SOUND, infeasible bytes |
| C. Masked-clear values + one-time tables | 0.6 to 2 GB | PRG only | about 1x | 0 | none | BROKEN (table reveals the mask) |
| D. BitGC-style 1 bit per gate | about 1e12 bits = 125 GB as Boolean; no arithmetic version | O(1) HE operations per gate: far above local inference | HE-grade per gate | 0 | RLWE / NTRU + KDM | SOUND, wrong cost profile |
| E. Laconic function evaluation / reusable garbling | 0 (short ciphertext, polynomial in depth) | polynomial in depth, independent of model size | slower than FHE | 0 | LWE | SOUND, theory only |
| F. Plain FHE (Cachemir-class) | 0 | encrypt/decrypt | about 5000x (under 100 s per token) | 0 within a token | RLWE | SOUND, too slow |
| G. HSS, client as second server | 0 | a full HSS evaluation: 1e3 to 1e6 x local inference | same order as the client | 0 within a token | DDH / DCR / LWE | SOUND, dominated by local inference |
| H. FSS with client as second evaluator | small keys via PCG | about 3e7 AES | about 2 to 5x | about 57 | one-way functions (+ LPN for silent setup) | SOUND; equals objection 6 |
| I. Client-side attention + any of the above for the rest | removes the x T term only | 202k x T MACs, 115 MB state | as underlying | 28 | as underlying | SOUND, violates trip constraint |
| J. Levelled CKKS, client refresh | 1 MB down + 5 to 13 MB up per refresh | ms per refresh | est. 500 to 1500x | 14 to 28 | RLWE | SOUND, bandwidth-bound at about 1 token per minute |

Active attacker: in A, B and H a malicious provider can evaluate incorrectly (wrong output, selective failure)
but learns nothing beyond what an abort reveals, provided the client never returns anything depending on
decoded values; in F and J the standard caveat is that the client must not act as a decryption oracle.

## 9. Which could reach 50 tokens/s, and the missing breakthrough for each

None can today. Ranked by how far each is from the target:

1. **Faster FHE (F).** Missing: about 5000x in provider throughput. This is the only route with zero material,
   zero trips and a tiny client, and it is where the field is moving fastest (Cachemir claims 49 to 67x over
   2025 systems on CPU). Still a decade-scale gap unless nonlinearity count is cut by changing the model.
2. **Succinct garbling with symmetric-key evaluation (A made blind).** Missing: a randomized encoding the
   provider can expand from a short client seed with O(1) hash-grade operations per gate. No candidate, no
   impossibility proof. Equivalent in difficulty to near-native FHE or LFE, so it is not an easier target
   than 1.
3. **Garbling with client upload (A, B).** Missing: a 60,000-fold reduction in material (below 1 bit per
   50 scalar gates), or a 150 Gbit/s uplink. Sublinear garbling results so far save a log log factor.
   Attention additionally needs a product gate under one ciphertext; none is known.
4. **Client-side attention (I).** Missing: nothing cryptographic; the 28 sequential trips are inherent to the
   layer dependency. Only helps a design that already tolerates a trip per layer.
5. **HSS client stream (G).** Missing: an HSS whose per-share evaluation is cheaper than evaluating the
   program in the clear. That is impossible by definition of the task, since the client could then run the
   model on a random share for less than running it at all.

**Recommendation for prototyping: none from this angle.** The offline/online family does not contain a
candidate; it reduces cleanly to "make FHE fast" or "make garbling succinct and cheap", and both are open
research problems rather than engineering. The one reusable finding for the other angles is the gate
inventory in section 2 and the observation in section 1 that, with a public model, any design must keep
client work below one forward pass and client bytes below about 50 kB per token to be worth building.

## 10. Literature

Garbling
- Ball, Malkin, Rosulek. Garbling Gadgets for Boolean and Arithmetic Circuits. CCS 2016. https://eprint.iacr.org/2016/969 - arithmetic labels over small primes, free addition and constant multiplication.
- Ball, Carmer, Malkin, Rosulek, Schimanski. Garbled Neural Networks are Practical. 2019. https://eprint.iacr.org/2019/338 - BMR16 applied to small CNNs; sign gadget dominates cost.
- Zahur, Rosulek, Evans. Two Halves Make a Whole. EUROCRYPT 2015. https://eprint.iacr.org/2014/756 - 2 lambda bits per AND.
- Rosulek, Roy. Three Halves Make a Whole? CRYPTO 2021. https://eprint.iacr.org/2021/749 - 1.5 lambda bits per AND.
- Heath, Kolesnikov. One Hot Garbling. CCS 2021. https://eprint.iacr.org/2022/798 - one-hot outer products, small-domain functions.
- Heath, Kolesnikov, Ng. Garbled Circuit Lookup Tables with Logarithmic Number of Ciphertexts. EUROCRYPT 2024. https://eprint.iacr.org/2024/369 - (n-1) kappa + n m kappa + N m bits per table.
- Heath. Efficient Arithmetic in Garbled Circuits. EUROCRYPT 2024. https://eprint.iacr.org/2024/139 - O(l lambda) bits per arithmetic gate from hashes.
- Heath, Kolesnikov, Ostrovsky. Tri-State Circuits. CRYPTO 2023. https://eprint.iacr.org/2023/455
- Applebaum, Ishai, Kushilevitz. How to Garble Arithmetic Circuits. FOCS 2011. https://eprint.iacr.org/2012/255
- Ball, Li, Lin, Liu. New Ways to Garble Arithmetic Circuits. EUROCRYPT 2023. https://eprint.iacr.org/2023/501 - constant rate for large integers from DCR.
- Meyer, Orlandi, Roy, Scholl. Rate-1 Arithmetic Garbling from Homomorphic Secret-Sharing. 2024. https://eprint.iacr.org/2024/820 - one Damgard-Jurik ciphertext per multiplication.
- Meyer, Orlandi, Roy, Scholl. Silent Circuit Relinearisation. CRYPTO 2025. https://eprint.iacr.org/2025/245 - O(s / log log s) size from DCR.
- Liu, Wang, Yang, Yu. BitGC: Garbled Circuits with 1 Bit per Gate. EUROCRYPT 2025. https://eprint.iacr.org/2024/1988
- Li, Lin, Lu. Succinct Garbled Circuits with Low-Depth Garbling Algorithms. 2025. https://eprint.iacr.org/2025/2308 (found in search, abstract only)

Succinct encodings, laconic evaluation, one-time programs
- Quach, Wee, Wichs. Laconic Function Evaluation and Applications. FOCS 2018. https://eprint.iacr.org/2018/409
- Goldwasser, Kalai, Popa, Vaikuntanathan, Zeldovich. Reusable Garbled Circuits and Succinct Functional Encryption. STOC 2013. https://eprint.iacr.org/2012/733
- Bitansky, Garg, Lin, Pass, Telang. Succinct Randomized Encodings and their Applications. STOC 2015. https://eprint.iacr.org/2015/356
- Lin, Pass, Seth, Telang. Output-Compressing Randomized Encodings and Applications. TCC 2016. https://eprint.iacr.org/2015/720
- Goldwasser, Kalai, Rothblum. One-Time Programs. CRYPTO 2008. https://www.iacr.org/archive/crypto2008/51570039/51570039.pdf
- Ishai, Kushilevitz, Ostrovsky, Prabhakaran, Sahai. Efficient Non-Interactive Secure Computation. EUROCRYPT 2011. https://www.iacr.org/archive/eurocrypt2011/66320403/66320403.pdf

Correlated randomness, HSS, FSS
- Ishai, Kushilevitz, Meldgaard, Orlandi, Paskin-Cherniavsky. On the Power of Correlated Randomness in Secure Computation. TCC 2013. https://www.iacr.org/archive/tcc2013/77850598/77850598.pdf
- Boyle, Couteau, Gilboa, Ishai, Kohl, Scholl. Efficient Pseudorandom Correlation Generators: Silent OT Extension and More. CRYPTO 2019. https://eprint.iacr.org/2019/448
- Same authors. Efficient Pseudorandom Correlation Generators from Ring-LPN. CRYPTO 2020. https://eprint.iacr.org/2022/1035
- Same authors. Correlated Pseudorandom Functions from Variable-Density LPN. FOCS 2020. https://eprint.iacr.org/2020/1417
- Boyle, Gilboa, Ishai. Breaking the Circuit Size Barrier for Secure Computation under DDH. CRYPTO 2016. https://eprint.iacr.org/2016/585
- Boyle, Kohl, Scholl. Homomorphic Secret Sharing from Lattices without FHE. EUROCRYPT 2019. https://eprint.iacr.org/2019/129
- Orlandi, Scholl, Yakoubov. The Rise of Paillier: Homomorphic Secret Sharing and Public-Key Silent OT. EUROCRYPT 2021. https://eprint.iacr.org/2021/262
- Roy, Singh. Large Message Homomorphic Secret Sharing from DCR and Applications. CRYPTO 2021. https://eprint.iacr.org/2021/274
- Boyle, Gilboa, Ishai. Secure Computation with Preprocessing via Function Secret Sharing. TCC 2019. https://eprint.iacr.org/2019/1095
- Boyle et al. Function Secret Sharing for Mixed-Mode and Fixed-Point Secure Computation. EUROCRYPT 2021. https://eprint.iacr.org/2020/1392
- Gupta et al. SIGMA: Secure GPT Inference with Function Secret Sharing. PETS 2024. https://eprint.iacr.org/2023/1269 - two-party, GPU: GPT-2 1.6 s, Llama2-13B 44 s.

HE inference and offline/online hybrids
- Juvekar, Vaikuntanathan, Chandrakasan. GAZELLE. USENIX Security 2018. https://eprint.iacr.org/2018/073
- Mishra, Lehmkuhl, Srinivasan, Zheng, Popa. Delphi. USENIX Security 2020. https://eprint.iacr.org/2020/050 - HE-preprocessed linear layers, garbled nonlinearities, one round per nonlinear layer online.
- Yu, Zhou, Chen, Soto, Xiong, Li. Cachemir: Fully Homomorphic Encrypted Inference of Generative Large Language Model with KV Cache. arXiv 2602.11470, 2026. https://arxiv.org/abs/2602.11470 - under 100 s per token, Llama-3-8B, GPU.
- Li, Micciancio. On the Security of Homomorphic Encryption on Approximate Numbers. EUROCRYPT 2021. https://eprint.iacr.org/2020/1533

Several eprint numbers in this list are from memory (all except 2024/139, 2024/369, 2024/1988, 2024/820,
2023/501, 2025/245, 2018/409, 2023/1269, 2025/2308 and the arXiv link, which were opened). Confirm before
citing externally.
