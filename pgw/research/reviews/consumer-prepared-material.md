# Consumer private chat: non-interactive non-linear stages from prepared material (garbling, LUTs, FSS, PCGs)

Date: 2026-11-28. Question: can the GPU evaluate a non-linear stage (SiLU·up, softmax, RMSNorm) **on its own**, by
consuming one-time correlated randomness the client prepared in advance, so that a token needs fewer than pgw's
2L client round trips? The constraints are the usual ones: no trusted hardware, no non-collusion, zero content
leakage, exact outputs against a pinned integer reference, integrity, no retraining. Sibling studies own TFHE "HE
islands", structure-preserving masks, packed BGV/BFV lookup tables and mask-type conversion; this note does not
repeat them.

Inputs: `consumer-crypto-alternatives.md` (row GC, sections 4.1-4.3), `consumer-round-trips.md` (2L, L + 1, the
trips x RTT model), `consumer-bandwidth.md` (bytes per row), `mask-cost-consumer.md` (pks-v3), `parallel-conversion.md`
(training-free parallel blocks), and the 2021-2025 garbling literature (section 10).

Files:
* `research/reviews/consumer_prepared_material_numbers.py`: the cost model, standard library only (run from `pgw/`;
  `--section accounting|per_value|hybrids|bitgc`). Every number below comes from it unless marked otherwise.
* `research/prepared_material/gc_lut.py` + `test_gc_lut.py`: a numpy prototype of a garbled 12-bit SiLU table, the
  attack on a plaintext masked table, and arithmetic labels with a MAC check (10 tests;
  `python -m pytest research/prepared_material -q`).

Marks: **[pub]** read in the paper, its abstract or the authors' slides here; **[pub, unverified]** from a secondary
source or from memory; **[est]** derived here (rule in the script); **[measured]** run on this box (4 vCPU, CPU only);
**[pgw]** from this repo's reviews. No GPU, no paid compute, no credentials were used.

## 0. Verdict

1. **A single evaluator cannot use a plaintext table, an FSS key or any two-party correlation without a second
   online party (Lemma 1, section 1.3).** If the GPU can feed a value it computed itself into the material, it can
   feed every value, and so it learns the whole shifted function `u -> f(u - r) + s`. For any non-affine `f` that
   reveals `r`, and with it the activation. The prototype recovers the shift of a 12-bit SiLU table exactly in 20 of
   20 trials [measured]. So non-interactive non-linear evaluation **needs garbling**: the linear layers must run on
   *authenticated encodings* (arithmetic labels `A + x·Δ`), not on pgw's one-time-padded values. FSS keys (SIGMA,
   Orca) are the smallest material of all (~1.2 KB per SiLU·up value, server share), but they need the client to
   evaluate its own key on the same masked input. That is a round trip, so they save nothing over pgw.
2. **Material per token for the non-linear values, central estimates [est]:**

   | stage, ctx 1k | 7B | 14B | 32B |
   |---|---|---|---|
   | SiLU·up, three-halves with Boolean LUT circuits (classic GC) | 58 GB | 73 GB | 194 GB |
   | SiLU·up, logrow LUT + arithmetic labels (best *published* hash-based formulas) | **6.1 GB** | 7.6 GB | 20 GB |
   | SiLU·up, Toss LUT (constant estimated) | 3.4 GB | 4.2 GB | 11 GB |
   | RMSNorm (both norms), best | 0.7 GB | 1.7 GB | 2.2 GB |
   | softmax, best, ctx 1k / 4k | 5.0 / 20 GB | 12 / 49 GB | 16 / 65 GB |
   | attention products q·Kᵀ and P·V (if attention moved to the GPU), best | 158 GB | 387 GB | 515 GB |

   The best hash-based design costs **~6-12 KB per SiLU·up value** [est]. The table itself is only ~3.5-8.6 KB of
   that. The rest is the arithmetic→Boolean decomposition of the GEMM accumulator, the product and the conversion
   back. The repo's earlier "34-850 GB per token" figure for GC (`fewer-round-trips.md`) is now 5-10x too high, but
   the order of magnitude stands.
3. **Can the material be made silently? In principle yes; concretely no.**
   * Hash-based ("MiniCrypt") garbling needs ≥ 1.5κ bits per AND gate (Januzelli-Rosulek-Roy, Crypto'25 [pub]).
     That rules out PRG-style expansion from a short seed with symmetric primitives, within their model.
   * Public-key garbling does exist, and it does exactly what the question asks: "send an HE-encrypted seed, expand
     it homomorphically, send 1 bit per gate". Examples: BitGC (Eurocrypt'25, circular-secure RLWE, 6 bits per AND
     concretely); sublinear-size GC from DCR (Meyer-Orlandi-Roy-Scholl, Crypto'25); Ishai-Li-Lin. All [pub].
   * At BitGC's reported 4-10 ms per gate on a CPU (both garbler and evaluator), SiLU·up at 7B is 2.4·10⁹ gates per
     token: **2,700-6,600 core-hours per token**, or 12-24 min per token on the FPGA estimate in the authors' slides
     [est from pub].
   * The client is the garbler, so it would carry that per-gate homomorphic work too.
4. **Best hybrid ("MLP island", section 3).** The GPU evaluates norm2 + SiLU·up + the residual on labels; the client
   keeps attention and norm1. This gives **L trips per token instead of 2L**, for a sequential (Qwen) model, exact
   against a new integer reference. Numbers at 7B / 32B, on 1 Gbit/s at 20 ms RTT [est]:
   * **1.44 / 0.60 tok/s** if the material arrived beforehand, vs 0.77 / 0.32 for fused2;
   * **0.05 / 0.016 tok/s** if the material is sent while the user waits;
   * material 2.3-7.0 GB per token at 7B and 7.7-23 GB at 32B (Toss, optimistic to pessimistic), 6.5 / 21 GB with
     logrow;
   * client garbling ~5 / 15 core-seconds per token; GPU hashing ~50-150 ms per token;
   * **one hour of chat needs 12-17 TB of material: 27-37 hours of 1 Gbit/s upload, or 270-370 hours at
     100 Mbit/s**.
   * To break even with fused2 when sent online (1 Gbit/s, 20 ms), the material would have to be ≤ 75 MB per token
     at 7B (≤ 142 B per SiLU·up value): **~50x below the best estimate**.
   * The ceiling is L trips even with free material. Approaching 1 trip per token needs attention on the GPU, and its
     10⁸-10⁹ secret products per token cost 0.16-2 TB per token.
5. **Integrity comes almost free** (section 4). An arithmetic label is an information-theoretic MAC, and a garbled
   output label is unforgeable (authenticity). A server that uses another matrix, adds labels or edits table rows is
   caught when the client decodes, with no data-dependent abort.
6. **Recommendation: do not build it.** Prepared material is the wrong axis for consumer chat: it trades round trips
   for client *uplink* at ~200-600x pgw's bytes per token (3.7 GB vs 6.5-16.6 MB at 7B). Keep the prototype as evidence. Track two research advances
   (section 5):
   * hash-based garbled lookups at ≤ ~1 label (16 B) per *arithmetic* input with no bit decomposition;
   * public-key silent garbling at ≤ 10 ns per gate on a GPU, with a garbler that works sublinearly.

   Neither is in sight before ~2030. The second needs a 10⁵-10⁶x speed-up.

## 1. Exact accounting (item 1)

### 1.1 What is counted

One decode row, Qwen2.5 shapes (7B: L = 28, d = 3584, I = 18944, 28 q-heads and 4 kv-heads of 128; 14B: 48, 5120,
13824, 40 / 8; 32B: 64, 5120, 27648, 40 / 8). Per token:

| non-linear stage (what the client does today) | count per token | 7B | 14B | 32B |
|---|---|---|---|---|
| SiLU·up outputs | L·I | 530k | 664k | 1.77M |
| RMSNorm: squares + scalings of the residual (2 norms per layer) / rsqrt evaluations | 4L·d / 2L | 401k / 56 | 983k / 96 | 1.31M / 128 |
| softmax exponentials, ctx 1k / 4k | L·n_q·ctx | 0.80M / 3.2M | 2.0M / 7.9M | 2.6M / 10.5M |
| attention secret×secret products (q·Kᵀ and P·V), ctx 1k / 4k | 2L·n_q·128·ctx | 206M / 822M | 503M / 2.0G | 671M / 2.7G |

For prepared material to replace the client, every stage needs an **integer reference**. pgw's current client step
is float64: per-row absmax requantisation and float SiLU. A garbled stage pins instead:
* static (public) requantisation shifts;
* a 12-bit two's-complement table for SiLU and exp (8 fractional bits in the prototype);
* integer squares for the RMS;
* a 16→12-bit rsqrt table.

This is "exact" in pgw's sense: the GPU's result equals the pinned reference bit for bit. But it is a **new
reference whose quality is not measured**. Static activation scales are known to hurt at 7B+ because of Qwen's
massive activation channels; that is the same issue the fused2 migration multipliers fixed. Bit widths: the gate/up
accumulators are 27 bits (K32A12C27), the residual on a linear's grid 41 bits (measured, `consumer-round-trips.md`
2.3), and a q·k score ~31 bits.

Gadgets (κ = 128):

| gadget | what it does | where the cost comes from |
|---|---|---|
| DECOMP(B) | arithmetic label of a B-bit integer → B Boolean labels | O(Bκ) class (Li-Liu EC'23, Heath EC'24 [pub]); constant c_D = 1 / 2 / 4 assumed [est] |
| LUT(n, m) | garbled table n → m bits | per technique, below |
| MULT(ℓ) | product of two secret ℓ-bit values | Boolean schoolbook 2ℓ² - ℓ ANDs [est]; arithmetic garbling O(ℓκ) (Heath EC'24 [pub]), constant 2 / 4 / 8 [est] |
| B2A(m) | m Boolean labels → one arithmetic label | one projection ciphertext per bit, mκ [est] |

GEMMs by public int8 weights are free on arithmetic labels: `W(A + xΔ) = WA + (Wx)Δ` (BMR'16 free affine; prototype
`ArithLabels`). The client's correction `WA` is the exact analogue of pgw's mask correction `Wr`, so pgw's mask
factory (pks-v3 or device-made) already computes it. That is the one piece of today's machinery that carries over.

### 1.2 Bytes per SiLU·up value, per technique (`--section per_value`, central)

The stage per value is: decompose gate and up (2 × DECOMP(27)), truncate to 12 bits (free on bits), SiLU LUT, the
product with up, and conversion back to an arithmetic label for the down GEMM. Down accumulates in 64-bit label
lanes, so no second truncation is needed.

| technique | 2×DECOMP(27) | LUT(12,12) | MULT(12) | B2A(24) | **total per value** | assumption |
|---|---|---|---|---|---|---|
| half-gates (ZRE'15: 2κ per AND), LUT as a Boolean circuit (~m·2ⁿ/n ANDs) | 1.7 KB | 131 KB | 8.8 KB | 0.4 KB | **142 KB** | hash |
| three-halves (Rosulek-Roy'21: 1.5κ + 5 per AND) | 1.7 KB | 101 KB | 6.8 KB | 0.4 KB | **110 KB** | hash |
| three-halves + classical garbled table, arithmetic-label output ((2ⁿ - 1)κ) | 1.7 KB | 64 KB | 6.8 KB | - | **74 KB** | hash |
| **logrow** (Heath-Kolesnikov-Ng EC'24: (n-1)κ + nmκ + 2ⁿm bits [pub]) + arithmetic mult | 1.7 KB | 8.6 KB | 0.8 KB | 0.4 KB | **11.5 KB** | hash |
| **Toss** (Ng-Kolesnikov 2025: O(√N·m·√κ) "small constant" [pub]; constant 3 assumed [est]) + arithmetic mult | 1.7 KB | 3.5 KB | 0.8 KB | 0.4 KB | **6.3 KB** | hash |
| HSS garbled LUT (Liu-Liu-Peng 2025: O(n·λ_DCR + mλ) [pub], λ_DCR ≈ 6144 assumed) | 1.7 KB | 9.4 KB | 0.8 KB | 0.4 KB | **12.3 KB** | DCR |
| BitGC (6 bits per AND, everything Boolean) | 0.2 KB | 3.1 KB | 0.2 KB | 0.02 KB | **3.5 KB** (but ms per gate, section 2) | circular RLWE |
| one-time truth table, plaintext `f(u - r) + s` | | 6 KB | | | **insecure** with one evaluator (1.3) | - |
| FSS keys, server's share (2 DCF(27) + DPF(12) + mult) | | | | | **~1.2 KB**, two evaluators | PRG |
| illustration: one κ-bit label per value | | | | | 16 B | - |

Reading:
* Since 2024 the LUT is no longer the dominant term: logrow / Toss cut it 10-30x.
* What remains is the price of moving between arithmetic and Boolean encodings: ~1.7 KB to decompose two 27-bit
  accumulators. Wider fused2 accumulators (41-49 bits) would cost 1.5-1.8x more.
* The Toss constant and the decomposition constant are the main uncertainties: a factor ~2 either way.
* One-hot garbling (Heath-Kolesnikov CCS'21) is the root of these LUT techniques. It is not listed separately
  because HKN'24 compares against it and improves on it.
* Garbled RAM (EpiGRAM and successors) is for large or dynamic memories. A fixed 4096-entry public table is cheaper
  as a LUT.

### 1.3 Why a single evaluator holding a plaintext masked table leaks (Lemma 1)

**Setting.** The GPU holds a masked input `u = x + r` that it computed itself (a GEMM output on masked values), plus
prepared material `M` (a table, an FSS key, any correlation). It derives an output from `(u, M)` alone and uses that
output as a plaintext masked value `f(x) + s` in the next linear layer.

**Lemma 1.** Every such scheme reveals the function `g(v) = f(v - r) + s` at every `v` of the GPU's choice: just run
the evaluation on `v` instead of `u`. Finite differences `g(v + 1) - g(v) = f(v + 1 - r) - f(v - r)` cancel `s` and
give `f`'s difference sequence shifted by `r`. So `r` is determined up to the shift symmetries of `f`'s differences.
For an affine `f` the differences are constant and `r` stays hidden; this is exactly why pgw's linear layers are safe.
For SiLU (or exp, rsqrt) the shift is unique, so `x = u - r` is exposed.

* **Prototype** [measured]: `recover_shift` returns exactly `[r]` for the 12-bit SiLU table in 20 of 20 random
  `(r, s)`; for an affine table it returns all 4096 candidates (`test_plaintext_masked_table_exposes_shift`,
  `test_affine_table_does_not_expose_shift`).
* **Consequences:**
  1. A one-time truth table (Ishai et al. TCC'13), an FSS key pair (BGI) or a Beaver/OLE correlation is secure only
     while it is *split* between two parties who each evaluate their part on the public masked input. With a single
     evaluator, the second party is the client, and its evaluation needs `u`: a round trip.
     * PCG-made correlations (silent OT, VOLE, ring-LPN OLE) are of this kind, so they cannot help either (2.2).
  2. To escape the lemma, the GPU's input to a non-linear stage must be something it **cannot produce for other
     values**: an authenticated encoding such as a garbled label. Labels come from the linear layers only if those
     run on labels too (arithmetic labels; free for public weights).
  3. This is consistent with `consumer-round-trips.md` section 5: a plaintext one-time-padded value can carry only
     affine maps. Lemma 1 says that adding precomputed material does not change that unless the encoding changes.

### 1.4 Material per token (`--section accounting`, GB per token, central)

| model @ ctx | stage | three-halves, Boolean LUT | TH + classical table | logrow + arith | Toss + arith [est C] | HSS-LUT (DCR) | BitGC |
|---|---|---|---|---|---|---|---|
| 7B @ 1k | SiLU·up | 58.2 | 39.5 | **6.1** | **3.4** | 6.5 | 1.8 |
| | RMSNorm (2/layer) | 3.2 | 3.1 | 0.69 | 0.69 | 0.69 | 0.12 |
| | softmax | 88.9 | 60.3 | 9.2 | 5.0 | 9.7 | 3.4 |
| | attention products | 1397 | 1397 | 158 | 158 | 158 | 43 |
| 7B @ 4k | softmax / attention products | 353 / 5587 | 239 / 5587 | 36 / 631 | 20 / 631 | 39 / 631 | 13 / 170 |
| 14B @ 1k | SiLU·up / norm / softmax / attn | 73 / 7.7 / 218 / 3421 | 49 / 7.6 / 148 / 3421 | **7.6** / 1.7 / 22 / 387 | **4.2** / 1.7 / 12 / 387 | 8.2 / 1.7 / 24 / 387 | 2.3 / 0.3 / 8.2 / 104 |
| 14B @ 4k | softmax / attn | 864 / 13683 | 585 / 13683 | 89 / 1546 | 49 / 1546 | 95 / 1546 | 33 / 417 |
| 32B @ 1k | SiLU·up / norm / softmax / attn | 194 / 10 / 290 / 4561 | 132 / 10 / 197 / 4561 | **20** / 2.3 / 30 / 515 | **11** / 2.2 / 16 / 515 | 22 / 2.2 / 32 / 515 | 6.1 / 0.4 / 11 / 139 |
| 32B @ 4k | softmax / attn | 1152 / 18244 | 779 / 18244 | 119 / 2062 | 65 / 2062 | 127 / 2062 | 44 / 556 |

* Half-gates is 1.29x the three-halves column throughout.
* Optimistic / pessimistic constants span about x0.6 / x1.9 around the central value (`accounting` prints all
  three).
* FSS keys (two evaluators, not usable here) would be ~0.6 GB per token for SiLU·up at 7B [est]. SIGMA's measured
  255 GB of keys per 128-token Llama2-7B pass, ≈ 2 GB per token [pub], also covers secret-weight matmuls that pgw
  does not need.

## 2. Who makes the material, and can it be compressed? (item 2)

### 2.1 Who

* The garbler knows every label, so it must be someone the user trusts with the plaintext.
* The provider cannot garble for itself, and a third-party dealer is a non-collusion assumption (excluded).
* **So the client garbles, and the material crosses the client's *uplink*.** That is the slow direction on cable
  (10-50 Mbit/s) and at best symmetric on fibre.
* pgw's masks avoid this because pks-v3 lets the *provider* compute the mask correction `W8 r` under RLWE from a
  short client upload (`mask-cost-consumer.md`). That works because the correction is **linear in the client's
  secret**. Garbled tables are not: they contain hashes of labels, `H(A + vΔ) ⊕ payload`. Expanding them on the
  provider means evaluating the hash under HE, which is precisely what BitGC does (2.3).

### 2.2 PCGs and silent preprocessing

* What exists:
  * PCGs make **two-party additive correlations** from short seeds: silent OT and OT extension (Boyle-Couteau-
    Gilboa-Ishai-Kohl-Scholl CCS'19), VOLE (Crypto'19), OLE and Beaver triples from ring-LPN (Crypto'20) and
    quasi-abelian decoding (Crypto'23), and PCFs (FOCS'20) [pub, unverified: from memory].
  * FSS keys are themselves a compressed one-time truth table: a DPF key for a 2^12-entry LUT is ~1.6 kbit instead of
    49 kbit [est from BGI formula].
* **Every one of these is consumed by two parties**, each evaluating its share on the public masked input, so Lemma 1
  applies. Giving both seeds to the GPU leaks; keeping one at the client costs a round trip per non-linear stage,
  which is where pgw already is.
* So PCGs can shrink *pgw's mask upload* (`consumer-crypto-alternatives.md` 4.2), but they **cannot** produce
  single-evaluator non-linear material.

### 2.3 Silent garbling: what is known

* **Impossible in MiniCrypt (hash / PRF / random-oracle garbling), in the known lower-bound models.**
  * Linear garbling needs 2κ per AND (ZRE'15). Slicing-and-dicing schemes need 1.5κ (Rosulek-Roy'21; extended by
    Januzelli-Rosulek-Roy Crypto'25 via Shannon-type inequalities, "1.5κ is unavoidable in MiniCrypt" [pub,
    slides]).
  * A seed-to-material expansion would garble a circuit with o(κ) bits per gate, contradicting these bounds within
    their models. This is not a proof against every conceivable hash-based LUT gadget, but nothing below ~κ bits per
    garbled LUT input bit is known.
* **Possible with public-key assumptions, and it is literally "short seed, expand under HE":**
  * **BitGC** (Liu-Wang-Yang-Yu, Eurocrypt'25, circular-secure RLWE or NTRU [pub]):
    * The garbler sends an HE encryption of a PRG seed once. Both parties expand it homomorphically (depth-5 BGV
      PRG), and the garbler then sends `d = r ⊕ π` per gate: 1 bit per gate asymptotically, 6 bits per AND and 2 per
      XOR in the concrete variant.
    * Reported (Wang, Simons 2025 slides) [pub]: offline expansion 1-7 ms per gate + garbling 3 ms per gate on one
      CPU thread; estimated 0.1-0.4 + 0.2 µs per gate on an FPGA.
  * **Sublinear-size GC from DCR** (Meyer-Orlandi-Roy-Scholl, "Silent Circuit Relinearisation", Crypto'25 [pub]):
    O(s / log log s) bits for layered Boolean circuits, O(s / log log s)·(λ + log B) for B-bounded arithmetic. No
    concrete efficiency is claimed.
  * Ishai-Li-Lin (Crypto'25; succinct HSS) and "succinct homomorphic MACs" (FOCS'25) are parallel results [pub,
    titles only].
  * Older routes: laconic function evaluation (LWE) and iO-based succinct garbling. Concretely they are far out of
    reach [pub, unverified].
* **What it costs for SiLU·up** (`--section bitgc`; LUT as a ~4096-AND circuit, decomposition and product included):

  | | 7B | 14B | 32B |
  |---|---|---|---|
  | AND gates per token | 2.4·10⁹ | 3.0·10⁹ | 8.0·10⁹ |
  | material at 6 bits per AND | 1.8 GB | 2.2 GB | 6.0 GB |
  | CPU core-hours per token (4-10 ms per gate) | 2,700-6,600 | 3,300-8,300 | 8,900-22,000 |
  | FPGA seconds per token (slide estimate) | 720-1,430 | 900-1,800 | 2,400-4,800 |

  * Even silent garbling's material is GBs per token, because there are billions of gates. Under 1 bit per gate, the
    gate count itself is the floor.
  * The compute is 10⁵-10⁶x past interactive, **on the client as well**, because the garbler does per-gate
    homomorphic work too.
  * A garbler-light variant (garbler cost sublinear in the circuit) is known only from LFE/iO-type tools.

### 2.4 Precise status

| claim | status |
|---|---|
| Non-linear material usable by one evaluator on a plaintext masked input (tables, FSS keys, OLE/OT/VOLE correlations) | **impossible**: Lemma 1, information-theoretic |
| Garbled material generated by the evaluator from a short seed, using symmetric primitives only | **impossible** in the linear / slicing lower-bound models (≥ 1.5κ per AND); open for exotic gadgets, no candidate |
| Garbled material from a short seed under RLWE / DCR (silent garbling) | **known** (BitGC, MORS'25, ILL'25); ~ms per gate, both sides |
| A PCG for "garbled LUT" correlations with o(κ) per LUT and µs-scale cost | **open** |
| A garbled LUT taking an *arithmetic* label input (no bit decomposition) at O(κ) per value, hash-based | **open** (logrow / Toss take Boolean inputs; HSS-LUT pays n·λ_DCR) |
| A garbler whose work is sublinear in the circuit, concretely efficient | **open** (only LFE/iO-class constructions) |

## 3. Hybrid designs (item 3)

### 3.1 Which stage to garble

* With the client doing attention (it holds the plaintext KV), a sequential layer has two client stops, after
  attention and after SiLU·up (`consumer-round-trips.md` 5). A trip disappears only if the GPU does **everything
  between the attention output of layer l and the q/k/v of layer l + 1**:
  * o → residual → **norm2** → gate_up → **SiLU·up** → down → residual → qkv (unscaled, as in fused2).
  * norm1's `1/rms(h2)` can stay on the client: it receives `h2` and the unscaled qkv and scales them itself, as in
    fused2.
* So the cheapest useful island is **norm2 + SiLU·up + the residual**. Garbling RMSNorm alone, or softmax alone,
  removes no trip.
* Garbling softmax only pays off together with the q·Kᵀ / P·V products: 158-2062 GB per token [est]. Attention
  stays on the client.
* **So prepared material can at best take a sequential model from 2L to L trips.** Parallel blocks (L + 1) do the
  same for free, but they need a parallel-block model: training-free conversion of Qwen costs +3.6-8.4 % perplexity
  for a quarter of the layers and destroys the model at 100 % (`parallel-conversion.md` [pgw]).
* **On a parallel-block model, garbling gains nothing.**

### 3.2 The "MLP island" protocol (one trip per layer)

Per layer l, the client:
1. sends the attention output `a_l` as arithmetic labels (16 B per value);
2. receives the labels of the unscaled `qkv'_{l+1}` and of `h2_l`;
3. decodes them with its offsets (MAC check);
4. computes `1/rms(h2)`, RoPE and attention in the clear.

The GPU keeps the residual as labels and runs:
* `H1 = h + W_o a` (free);
* the garbled norm2: d × (DECOMP(41) + square + B2A), one rsqrt LUT, d × (scale + B2A);
* `gate_up` (free);
* the garbled SiLU·up: I × (2 DECOMP(27) + LUT + MULT + B2A);
* `h2 = H1 + down(m)` (free; the grids are aligned with public integer multipliers as in fused2);
* `qkv'` (free).

The LM head folds into the last trip as in fused2. Material for layer l must be uploaded before the token. Wire
material and offsets come from a client PRF seed, so the client stores only seeds.

### 3.3 Numbers (`--section hybrids`; [est] throughout)

Model: pass = trips × (RTT + 0.65 ms client work per trip, measured for the fused pair [pgw]) + device + bytes / link.
Bytes are serialised on a symmetric link (conservative for every design); masks and material are counted separately.
Device time is the memory-bound weight read: 1.25 TB/s measured x1.22 for pairs [pgw], x1.3 for label lanes [est].
Island GPU hashing assumes 5·10¹⁰ hash blocks/s per H100; client garbling assumes 5·10⁸ per core.

| | 7B | 14B | 32B |
|---|---|---|---|
| trips per token: fused2 / parallel / island | 56 / 29 / 28 | 96 / 49 / 48 | 128 / 65 / 64 |
| island material per token, Toss (opt / central / pess) | 2.3 / 3.7 / 7.0 GB | 3.1 / 5.0 / 9.6 GB | 7.7 / 12.3 / 23.4 GB |
| island material per token, logrow (published formula) | 5.6 / 6.5 / 8.1 GB | 7.3 / 8.5 / 10.8 GB | 18.8 / 21.5 / 26.8 GB |
| online bytes per token, up / down: fused2 (K56) | 5.8 / 10.8 MB | 9.8 / 16.2 MB | 19.3 / 33.6 MB |
| online bytes per token, up / down: island (16 B labels) | 1.6 / 6.1 MB | 3.9 / 11.9 MB | 5.2 / 15.0 MB |
| island GPU hashing per token | ~46 ms | ~58 ms | ~155 ms |
| island client garbling per token | ~4.6 core-s | ~5.8 core-s | ~15.5 core-s |

tok/s, one stream (fused2 | parallel* | island with material prefetched | island with material online):

| link / RTT | 7B | 14B | 32B |
|---|---|---|---|
| 100 Mbit/s, 5 ms | 0.61 / 0.72 / **1.20** / 0.005 | 0.38 / 0.48 / **0.62** / 0.004 | 0.20 / 0.23 / **0.46** / 0.002 |
| 100 Mbit/s, 20 ms | 0.40 / 0.55 / **0.80** / 0.005 | 0.25 / 0.35 / **0.43** / 0.004 | 0.15 / 0.19 / **0.32** / 0.002 |
| 100 Mbit/s, 50 ms | 0.24 / 0.37 / **0.48** / 0.005 | 0.14 / 0.23 / **0.27** / 0.004 | 0.09 / 0.14 / **0.20** / 0.002 |
| 1 Gbit/s, 5 ms | 2.19 / 3.41 / **3.63** / 0.053 | 1.31 / 2.12 / **2.11** / 0.039 | 0.85 / 1.27 / **1.39** / 0.016 |
| 1 Gbit/s, 20 ms | 0.77 / 1.37 / **1.44** / 0.052 | 0.45 / 0.83 / **0.84** / 0.038 | 0.32 / 0.57 / **0.60** / 0.016 |
| 1 Gbit/s, 50 ms | 0.34 / 0.63 / **0.65** / 0.050 | 0.20 / 0.37 / **0.38** / 0.036 | 0.14 / 0.27 / **0.28** / 0.015 |

\*parallel = a parallel-block checkpoint (none for Qwen; `parallel-conversion.md`). The island matches it in tok/s
and keeps the sequential model, but only with the material already on the server.

**Offline budget.** "Prefetched" means the material went up while the user was idle.

| | 7B | 14B | 32B |
|---|---|---|---|
| material per hour of chat at the prefetched rate (Toss, optimistic, 20 ms / 1 Gbit/s) | **12 TB** | 9.5 TB | 17 TB |
| hours of 1 Gbit/s upload per hour of chat | 27 | 21 | 37 |
| hours of 100 Mbit/s upload per hour of chat | 270 | 210 | 370 |
| break-even material per token vs fused2 (sent online, 1 Gbit/s, 20 ms) | 75 MB | 126 MB | 177 MB |
| ... per SiLU·up value | 142 B | 190 B | 100 B |

* Even a symmetric gigabit uplink running 24/7 supplies less than one hour of chat per day.
* The provider would also store TBs of single-use material per user.
* pgw's own offline stream (pks-v3 masks, ~14-43 MB per K32 slot [pgw]) is 100-300x smaller.

**Best design's numbers (7B, 1 Gbit/s symmetric, 20 ms)** [est]:

| quantity | value |
|---|---|
| round trips per token | 28 (vs 56 for fused2) |
| material per token | 2.3-7.0 GB (Toss), 6.5 GB (logrow) |
| online bytes per token | 7.7 MB |
| client upload rate to sustain the speed | 1.44 tok/s × 3.7 GB ≈ **43 Gbit/s** (or 27 h of prefetch per chat hour) |
| GPU time per token | ~10 ms of weight reads + ~46 ms of hashing |
| client per token | ~4.6 core-s of garbling (offline) + 28 trips of attention work |
| speed with material prefetched / online | 1.44 / 0.05 tok/s (fused2 0.77) |

## 4. Integrity (item 4)

* **Linear parts.** An arithmetic label `L = A + xΔ` (two Z_2^64 lanes, Δ odd, A uniform and secret) is a one-time
  MAC.
  * The client decodes `y` from `L_out - WA` on lane 0 and checks it on lane 1.
  * A server that applies a different matrix leaves `(W' - W)A` in the result. A server that adds another label adds
    `A_j`. Either way the result is uniform junk, not a multiple of Δ: caught except with probability ~2⁻⁶⁴ per
    value (more lanes: 2⁻⁶⁴ᵏ).
  * Prototype: `test_arith_labels_catch_wrong_matrix_and_label_arithmetic` [measured].
  * This replaces pgw's Freivalds check for the label path. The client does need `WA` per output, which is a mask
    correction like `Wr`.
* **Garbled parts.**
  * Garbling schemes with *authenticity* (Bellare-Hoang-Rogaway'12) stop the evaluator from producing a valid
    output label of any value other than the true one, except with probability ~2⁻κ.
  * The client checks that every returned label decodes: each output bit label is one of its two valid labels, and
    each arithmetic label passes the MAC.
  * Prototype: a forged label and a swapped row both raise `IntegrityError` [measured].
* **No selective-failure leak.** Which garbled row a server uses depends only on the colour bits, i.e. the masked
  value the server already sees. So "did tampering get caught" does not depend on the plaintext. The client is an
  honest garbler, so the classic malicious-garbler selective-failure attack does not arise.
* **What is not covered:** the client's own attention step (it is local), and the integer reference's *quality*.
  Integrity proves the GPU computed the reference, not that the reference is a good model.

## 5. Verdict, and what would make it work (item 5)

* **Verdict.** Prepared material cannot remove the client from attention, so its ceiling is L trips per token. The
  best known way to get there costs 2-7 GB (7B) to 8-23 GB (32B) of client-uploaded, single-use material per token.
  That is a 2x round-trip saving bought with ~200-600x more bytes than pgw moves per token.
  * It beats fused2 in tok/s only if the material was uploaded beforehand, at 27-370 hours of upload per hour of
    chat.
  * It does not beat parallel blocks, where such a model exists.
* **What would change it, in order of plausibility:**
  1. **A hash-based garbled LUT that takes an arithmetic label directly** (no DECOMP) at ≤ ~1-2 κ-bit ciphertexts per
     value, plus a matching cheap product.
     * The norm's squares and scalings need the same kind of gadget.
     * At ~100 B per value (SiLU·up and norm), 7B material is ≈ 60-75 MB per token: only the break-even with fused2
       when sent online (~0.85 tok/s at 1 Gbit/s, 20 ms).
     * At ~20 B per value (about one label), it is ~15 MB per token: ~1.2 tok/s online, close to the prefetched
       1.44.
     * Today's best is ~6-12 KB per value: 60-120x from break-even, 300-600x from "about one label".
     * No lower bound rules it out for arithmetic-input LUTs, but no candidate exists. One-hot / logrow / Toss all
       index on Boolean colour bits.
     * Distance: a research result, plausibly 3-6 years if anyone targets it.
  2. **Concretely efficient silent garbling** (BitGC or DCR-sublinear) at ≤ ~10 ns per gate on a GPU for the
     evaluator **and** a garbler whose cost is sublinear in the gates.
     * Material would be ~1.8 GB per token at 7B even at 6 bits per AND, so this also needs (1)'s gate-count cut.
     * Today 4-10 ms per gate on a CPU: a 10⁵-10⁶x gap.
     * The authors' own framing is "BitGC 2025: 0.01 s/gate; BitGC 2035: ??".
     * Distance: ≥ 2030.
  3. Without either, prepared material is dominated by the alternatives:
     * pgw fused2 (2L trips, ~16-53 MB per token, exact, built);
     * parallel-block models (L + 1 trips, no material, needs a model);
     * on-device inference (`consumer-crypto-alternatives.md`).
* **Fidelity caveat.** A garbled stage forces a fully integer reference: static scales, a 12-bit SiLU table, an
  integer RMS. Its quality at 7B+ is unmeasured. It would need the same measurement fused2 got (perplexity and
  top-1 agreement, `benchmarks/fused2_quality.py`) before any build.

## 6. Prototype (what was built and measured)

`research/prepared_material/gc_lut.py`, `test_gc_lut.py` (10 tests, 1.7 s) [measured, this box]:

| item | result |
|---|---|
| plaintext masked SiLU table, shift recovery | exact `r` in 20 / 20 trials; affine table: all 4096 shifts consistent |
| garbled 12-bit SiLU, masked-plaintext output | correct on 16 random inputs; 32 KB material (8 B rows; 6 KB if packed to 12 bits) |
| garbled 12-bit SiLU, Boolean-label output | 786 KB material (the classical 2ⁿ·m·κ) |
| garble / evaluate time (Python, blake2b + shake) | 170-240 ms / 0.07 ms per value |
| forged output label, swapped row | `IntegrityError` |
| arithmetic labels, int8 GEMM, MAC | exact; wrong matrix and label addition caught |

* Not built: the DECOMP gadget (arithmetic → Boolean), and logrow / Toss compression.
* The prototype's inputs are encoded by the client (`encode_input`). In the real design they would come from DECOMP
  on the GPU's label output, and that is where a third of the per-value material goes.

## 7. Assumptions to check before trusting the numbers

| number | value | confidence |
|---|---|---|
| logrow LUT size | (n-1)κ + nmκ + 2ⁿm bits = 8.6 KB at n = m = 12 | **high** [pub, abstract formula] |
| Toss LUT size | ~3.5 KB at n = m = 12 | **low**: constant not published in the abstract; the scheme targets N ≫ 2^12 |
| HSS-LUT (DCR) | ~9.4 KB | **low-medium**: λ_DCR assumed 6144 bits; compute not modelled |
| decomposition (arith → Boolean) | 2·B·κ (B = 27: 0.86 KB) | **low-medium**: asymptotic class from the literature; constant assumed |
| arithmetic MULT | 4·ℓ·κ (ℓ = 12: 768 B) | **low-medium** (Heath EC'24 O(ℓκ), constant assumed) |
| three-halves / half-gates per AND | 1.5κ + 5 / 2κ | **high** [pub] |
| MiniCrypt bound 1.5κ | per AND, in their model | **high** [pub, slides] |
| BitGC concrete | 6 bits per AND; 4-10 ms per gate CPU; 0.3-0.6 µs FPGA (estimate) | **medium** [pub, slides; "with some caveat"] |
| island material per token | 7B 2.3-8.1 GB; 32B 7.7-27 GB | **medium**: dominated by gadget constants; ±2x |
| tok/s | as section 3.3 | **medium**: same model as `consumer-round-trips.md`; bytes serialised |
| integer-reference quality | unmeasured | - |

## 8. Relation to the sibling studies

* **TFHE islands** evaluate the same SiLU table under programmable bootstrapping. The material there is an
  evaluation key (one-time, reusable) instead of per-token tables, and the cost moves to GPU compute (11-37 H100-s
  per token for the gates alone, `consumer-crypto-alternatives.md` 2.6).
* BitGC shows the two lines converging: silent garbling *is* HE-based expansion, at a similar speed to TFHE
  evaluation per the authors.
* **Packed BGV/BFV lookups** and **mask-type conversion**: the arithmetic-label ↔ Boolean-label conversion here
  (DECOMP, B2A) is the garbling analogue of mask conversion, and it is the dominant non-table cost.

## 9. Reproduction

```
cd pgw
python research/reviews/consumer_prepared_material_numbers.py --section per_value
python research/reviews/consumer_prepared_material_numbers.py --section accounting
python research/reviews/consumer_prepared_material_numbers.py --section bitgc
python research/reviews/consumer_prepared_material_numbers.py --section hybrids
python -m pytest research/prepared_material -q -p no:cacheprovider
```

## 10. Citations

Read here [pub] (abstract, ePrint page or authors' slides):
* Heath, Kolesnikov, Ng. *Garbled Circuit Lookup Tables with Logarithmic Number of Ciphertexts.* Eurocrypt 2024,
  https://eprint.iacr.org/2024/369 ((n-1)κ + nmκ + Nm bits).
* Ng, Kolesnikov. *Toss: Garbled PIR from Table-Only Stacking.* ePrint 2025/1685, https://eprint.iacr.org/2025/1685
  (O(√N·m·√κ); >31x below logrow at 2^20 rows of 8 bits).
* Liu, Liu, Peng. *Garbled Lookup Tables from Homomorphic Secret Sharing.* ePrint 2025/254,
  https://eprint.iacr.org/2025/254 (O(nλ_DCR + mλ)).
* Heath. *Efficient Arithmetic in Garbled Circuits.* Eurocrypt 2024, https://eprint.iacr.org/2024/139 (O(ℓλ) per
  gate over Z_m, from circular correlation robust hashes).
* Liu, Wang, Yang, Yu. *Garbled Circuits with 1 Bit per Gate (BitGC).* Eurocrypt 2025,
  https://eprint.iacr.org/2024/1988; X. Wang, *BitGC* talk, Simons Institute 2025,
  https://simons.berkeley.edu/sites/default/files/2025-10/CRY25-3%20Xiao%20Wang%20slides.pdf (concrete 6 / 2 bits
  per AND / XOR, 1-7 + 3 ms per gate CPU, FPGA estimate, the MiniCrypt 1.5κ statement citing Januzelli-Rosulek-Roy
  Crypto'25).
* Meyer, Orlandi, Roy, Scholl. *Silent Circuit Relinearisation: Sublinear-Size (Boolean and Arithmetic) Garbled
  Circuits from DCR.* Crypto 2025, https://eprint.iacr.org/2025/245.
* Li, Liu. *How to Garble Mixed Circuits that Combine Boolean and Arithmetic Computations.* Eurocrypt 2023,
  https://eprint.iacr.org/2023/1584 (mixed circuits with bit decomposition; multiplication O(λ·b^1.5) in the ROM
  variant).
* Heath, Kolesnikov. *One Hot Garbling.* CCS 2021, https://eprint.iacr.org/2022/798.
* Rosulek, Roy. *Three Halves Make a Whole? Beating the Half-Gates Lower Bound for Garbled Circuits.* Crypto 2021
  (1.5κ + 5 bits per AND, via follow-ups' summaries).
* Zahur, Rosulek, Evans. *Two Halves Make a Whole.* Eurocrypt 2015, https://eprint.iacr.org/2014/756.
* Gupta et al. *SIGMA.* PoPETs 2024 (255 GB of keys per 128-token Llama2-7B pass; as cited in
  `consumer-crypto-alternatives.md`).

From memory, not re-checked here [pub, unverified]:
* Ball, Malkin, Rosulek, *Garbling Gadgets for Boolean and Arithmetic Circuits*, CCS 2016;
* Ball, Carmer, Malkin, Rosulek, Schimanski, *Garbled Neural Networks are Practical*, 2019;
* Ball, Li, Lin, Liu, *New Ways to Garble Arithmetic Circuits*, Eurocrypt 2023;
* Bellare, Hoang, Rogaway, *Foundations of Garbled Circuits*, CCS 2012;
* Ishai, Kushilevitz, Meldgaard, Orlandi, Paskin-Cherniavsky, *On the Power of Correlated Randomness* (one-time truth
  tables), TCC 2013;
* Boyle, Gilboa, Ishai, FSS (Eurocrypt'15, CCS'16), and Boyle et al., *FSS for Mixed-Mode and Fixed-Point Secure
  Computation*, Eurocrypt 2021 (DCF key sizes);
* Boyle, Couteau, Gilboa, Ishai, Kohl, Scholl, silent OT / VOLE (CCS'19, Crypto'19), PCGs from ring-LPN (Crypto'20),
  PCFs (FOCS'20);
* Bombar et al., quasi-abelian decoding PCGs (Crypto'23);
* Quach, Wee, Wichs, *Laconic Function Evaluation*, FOCS 2018;
* Heath, Kolesnikov, Ostrovsky, EpiGRAM (Eurocrypt'22) and tri-state circuits (Crypto'23);
* Haque, Heath, Kolesnikov, Lu, Ostrovsky, Shah, *Garbled Circuits with Sublinear Evaluator*, Eurocrypt 2022;
* Ishai, Li, Lin (Crypto'25, succinct HSS) and the FOCS'25 succinct homomorphic MACs (titles from the BitGC slides).
