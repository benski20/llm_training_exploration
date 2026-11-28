# HE islands: can the provider evaluate whole blocks on encrypted data between client trips?

Date: 2026-11-28. Question: can pgw's provider run a layer, an MLP or an attention block on **encrypted** data
between two client interactions, so that a decoded token needs well under the fused2 schedule's 2L round trips,
at a cost that could reach consumer speeds? The privacy, exactness, integrity and no-retraining constraints of
`consumer-crypto-alternatives.md` all still apply. That review already costs full FHE (CKKS, ~12 s/token at 8B),
2PC, FSS and garbled circuits, and this note does not repeat that work. What is new here is the hybrid:
* masked mode for the cheap linear trips;
* LWE/RLWE ciphertexts inside an "island";
* exact lookup-table bootstrapping for the non-linear stages;
* one client decryption to leave the island.

Artifacts:
* `research/reviews/consumer_he_islands_numbers.py`: the cost model. It is standard-library Python; run it from
  `pgw/`. Every published anchor is a constant `A_*` and every measurement here is a constant `M_*`.
* `research/he-islands/he_islands_poc.py`, plus `test_he_islands_poc.py`: a numpy proof of concept. It runs
  masked -> LWE -> int8 linear -> decrypt, exactly, at pgw's K32 ring, and it also demonstrates the
  predetermined-a leak of section 4. Run it with `pytest research/he-islands`; the 4 tests pass in about 12 s.
* A CPU measurement of Concrete-python 2.11 table lookups at 4 / 6 / 8 / 10 bits (section 3.4). It was run in a
  temporary venv in the scratchpad, kept to 0.7 GB with torch stubbed out, and is not committed.

No GPU, Kaggle slot or paid compute was used.

Tags:
* **[pub]**: read in the source here;
* **[pub, datasheet]**: a vendor datasheet figure, from memory;
* **[measured]**: measured on this box;
* **[est]**: derived here by the rule in the script;
* **[pgw]**: from this repo's reviews.

## 0. Verdict

1. **No.** Islands cut trips at most from 2L to L for a Qwen/Llama layer, and every exact way to run the non-linear
   stage under HE today costs far more time than the trips it saves.
   * **Exact, 12-bit (pgw's activation width).** The best schedule (S1, section 5) is 4 sequential lookup rounds
     per layer.
     * A round over 19-38k values takes 55-89 ms on one RTX PRO 6000 or B200 [pub]. More GPUs do not help,
       because one ciphertext holds a whole stage.
     * Each layer therefore adds ~220-300 ms of HE latency to save one ~20 ms trip.
     * Result: **7B 0.14 tok/s, 14B 0.09, 32B 0.05 at 20 ms RTT**, against fused2's 0.87 / 0.50 / 0.37 [est].
       That is 6-8x *slower* than today.
     * The cost is 7-19 GPU-seconds per token (7B-32B), about **$4-19 per 1000 tokens**.
     * The island beats fused2 only when the RTT exceeds ~220-300 ms.
   * **Lower precision.** S1 with 4-bit LUTs is a new quantisation of unmeasured quality, and 4-bit MLP
     activations are known to hurt 7B models badly. It reaches 0.65 tok/s at 7B with 8 GPUs (20 ms), still below
     fused2.
   * **CKKS, approximate, not exact (S4).** 7.4-bit activations [pub]. With an optimistic linear layer it reaches
     0.95 tok/s at 7B (20 ms), +9 % over fused2, at T = 1 only. With speculation (T = 3) it loses: 2.0 against
     2.6. With the published CKKS matrix-product cost it reaches 0.18 tok/s.
2. **Why it is at most 2L -> L.** Attention needs the KV cache.
   * **Client-held KV:** each layer needs a client step, so at least L trips per token.
   * **Server-held encrypted KV:** `qK^T` and `AV` become ciphertext x ciphertext products, 206M (7B) to 2.7G
     (32B, 4k) per token. Under exact LUTs that is **600-7500 GPU-seconds per token** and 45 sequential rounds
     per layer: 2-6 minutes per token even on 8 GPUs (S3).
   * **Mid-layer:** the norm (`rsqrt` of a 41-bit residual) costs 9 more rounds than keeping it out of the
     island. S1 keeps it out by letting the client compute the o-projection itself (a public 360 MB / 1.7 GB of
     int8 at 7B / 32B).
   * **The best possible island, even with free HE, is exactly the trip count of parallel blocks (L against
     L + 1).** Training-free parallel conversion fails on quality (`parallel-conversion.md`), so islands are the
     only exact route to L trips. Even at zero HE cost they would give only ~2x over fused2.
3. **The answers to the specific questions:**
   * **(1) Masked -> LWE is free online: verified.** `Enc(x) = (-A, Δ x_hat - b)`, exact, with a ~2-5 bit noise
     margin at Qwen widths (PoC, section 1).
     * **But decrypting `W Enc(x)` needs `W (A s)`, which is exactly the mask correction `W r` that pgw's mask
       factory makes.** With a public `A`, "LWE-linear" *is* pks-v3.
     * The online part is free (the b-part, 8 byte-plane columns). The a-part `W A` is pks-v3's hint.
   * **(2) LWE-linear is nearly free at batch 1 only while `a` is public (precomputed).**
     * After a bootstrap `a` depends on the data. The GEMM then has 2049 x 8 = **16,392 columns** at K32
       (n = 2048, q = 2^64 is forced by the noise budget) and 49k at K56.
     * The H100 ridge point is 295 columns, so this is compute-bound at 55-170x past the ridge.
     * Cost per token for every linear: 7B 0.18 s on an H100, 2.7 s on a T4; 32B 0.86 s on an H100 (it does
       not fit a T4).
     * For S1's data-dependent set (down + qkv): 65 ms at 7B, 315 ms at 32B on an H100.
   * **(3) Exact LUTs at 12 bits exist and are fast in *throughput*, slow in *latency*.**
     * Discrete-CKKS functional bootstrapping [pub, 2026] does 65,536 12-bit LUTs in 88.7 ms (0.74M LUT/s per
       GPU), but takes ≥ 36 ms even for one value.
     * TFHE-rs has no 10-12-bit PBS. At 4 bits it does 47.9k PBS/s per H100 [pub].
     * Measured here on 4 vCPUs with Concrete: 69 / 22.5 / 4.4 PBS/s at 4 / 6 / 8 bits [measured].
   * **(4) Leaving an island without a client round trip is impossible.** The proof is in section 4: a
     predetermined a-part would be a decryption oracle for differences, which the PoC demonstrates. Key shares,
     re-randomisation and encrypted LUTs all leave a ciphertext. Only iO-class constructions escape.
   * **(6) Integrity survives.** The reply carries the encrypted island transcript; the client decrypts it,
     Freivalds-checks every linear step and recomputes every LUT. That costs bytes, not trips. Two conditions
     come with it: rotate keys on any abort (reaction attacks), and use deterministic rounding only.
4. **Is anything within 10x of consumer usefulness?** The bar is 3 tok/s at 7B or 1 tok/s at 32B, at 20 ms RTT.
   * **Today's fused2 already is (3.4x / 2.7x off). No HE-island configuration is:**
     * exact islands are 22x / 20x off;
     * 4-bit islands are 4.6x / 3.8x off, and lossy.
   * **What would change the answer:**
     * **a 12-bit exact LUT round over ~40-110k values in ≤ 4-6 ms.** That is a **14-23x** lower latency than a
       2026 RTX PRO 6000 / B200, at ≥ 10-30M LUT/s per stream. Published FHE-ASIC simulations, with full-slot
       CKKS bootstrapping in ~0.9-1.4 ms, are in that range.
     * **together with speculation T ≥ 2-3.** At T = 1, L x 20 ms alone exceeds the budget: 7B needs 11.9 ms per
       trip for 3 tok/s.
   * Even then the ceiling is L trips, i.e. the parallel-block numbers: 7B 5.2 tok/s and 32B 2.2 tok/s at T = 3,
     20 ms.
   * Going below L needs attention under HE: ~10^3 GPU-s/token today, 4-5 orders of magnitude off.
5. **Recommendation.**
   * Do not build HE islands.
   * Add "exact 12-bit LUT latency ≤ 5 ms at 64k values" to the FHE tracking gate of
     `consumer-crypto-alternatives.md` section 9. It is the one number that would reopen this: the S1 schedule
     plus local o-projection is ready to cost the moment it moves.
   * Two by-products are worth keeping:
     * the masked -> LWE identity (section 1), a clean way to state pks-v3;
     * the "local o-projection" idea (section 5.1), which removes the norm from any future island.

## 1. Masked -> LWE conversion (item 1): verified, and what it really buys

**Setup.** pgw's ring is `Z_(2^32)` (K32; fused2's residual trips use K56). Take plain LWE with modulus
`q = 2^64`, scale `Δ = q / 2^32 = 2^32`, a ternary secret `s` of dimension n and Gaussian noise σ.
* **Offline**, the client sends `Enc(r) = (A, b = A s + e + Δ r)`. `A` is expanded from a seed, so only `b`
  travels: 8 B per value.
* **Online**, the provider has pgw's masked row `x_hat = x + r mod 2^32` and forms `c = (-A, Δ x_hat - b)`.

**Claim.** `c` is an LWE encryption of `x` with noise `-e`.

**Proof.** `Δ x_hat ≡ Δ (x + r) (mod q)`, because `Δ · 2^32 = q`. Then
`(Δ x_hat - b) - <-A, s> = Δ x + Δ r - A s - e - Δ r + A s = Δ x - e (mod q)`.

So the provider's view after conversion is its old view, `(x_hat, Enc(r))`, and nothing more: no new
information, and no interaction.
* Checked coordinate by coordinate in `test_conversion_identity_per_coordinate` [measured].
* End to end, `decrypt(W c) == W x mod 2^32` is checked bit for bit for int8 W and 12-bit x
  (`test_masked_to_lwe_linear_decrypt_is_exact`) [measured].

**Noise.** `W c` carries noise `-W e`. Decryption needs `|W e|_inf < Δ / 2 = 2^31`.
* At the widest Qwen inputs, with worst-case int8 rows (‖w‖₂ = 127 sqrt(d)) and σ = 2^12:
  * 7B (`down`, d = 18944): one draw 2^26.7; 9-sigma bound 2^28.5.
  * 32B (`down`, d = 27648): 2^26.9 and 2^28.8 [measured, `test_noise_fits_k32_at_qwen_widths`].
* The margin is 2.2-2.5 bits at worst case, and ~5 bits for real weights, whose rows are not all ±127.
* Security: at n = 2048, log2(q/σ) = 52, inside the HE-standard 128-bit row (n = 2048: log q ≤ 54 at σ = 3.2)
  [pub, from memory; same table as pks-v3].
* K56 (the fused residual) needs log(q/σ) ≥ 74, hence n = 4096 and q ≈ 2^96 (section 2).

**The catch: decryption needs `W (A s)`.**
* `W c = (-W A, W(Δ x_hat - b))`. To decrypt, the client needs `<W A, s> = W (A s)`.
* `A s` is a mask the client knows in advance, so **`W (A s)` is exactly pgw's mask correction `W r`**, with
  `r := A s / Δ` in effect.
* It must come from somewhere:
  * the client computes it, which means it holds W, i.e. local linears;
  * or a provider-side precomputation of the public `W A` (the **pks-v3 hint**), key-switched to something the
    client can decrypt with a compact hint. That is exactly what pks-v3 does, with MLWE in place of LWE to make
    the hint compact.
* So "LWE-linear on fresh ciphertexts" is not a new primitive. It is pks-v3 used online.
* With one public `A` (one seed) and an independent secret per slot group, one hint serves all groups. The PoC
  checks this exactly (`shared_public_a_exact`), and it is pks-v3's opt-in common seed (review item Q8 there).

**What conversion does buy an island:** a free entry. Fresh inputs to the island's first linear cost only the
b-part online, and the island needs no mask factory at all: the client decrypts the island's outputs instead of
removing `W r`.

## 2. LWE-linear cost at batch 1 (item 2)

### 2.1 Planes, modulus, dimension

* **Dimension is forced by the noise budget, not chosen.** A linear on LWE needs log2(q/σ) ≥ message bits +
  log2 ‖w‖ + tail. That is 32 + 14.4 + 3.2 + 1 ≈ 50.6 at K32 and ≈ 74.6 at K56 (worst-case int8 rows of the widest
  input). The 128-bit table then gives **n = 2048 (K32)** and **n = 4096 (K56)** (`lwe_dimension_needed`) [est].
* **PBS-friendly dimensions cannot run a linear.** TFHE keyswitches to n ≈ 800-1000 before blind rotation
  (Concrete chose n = 822 / 899 / 1031 at 4 / 6 / 8 bits here [measured]). At those dimensions 128-bit security
  allows only log(q/σ) ≈ 20-25, which cannot hold a 31-bit linear output. So the linears must run at the large
  dimension: **columns = (n + 1) x planes**, not ~900.
* **Planes.** An int8 x u64 GEMM is 8 exact int8 x uint8 plane products, accumulated with shifts. Each fits in an
  int32 accumulator at d ≤ 2^17. The PoC's `linear_planes` checks this against a direct mod-2^64 product
  [measured]. K56 at q ≈ 2^96 needs 12 planes.

### 2.2 Time per token (`linear_cost`)

Dense INT8 peak and HBM bandwidth [pub, datasheet]:

| GPU | dense INT8 | HBM | ridge |
|---|---|---|---|
| H100 SXM | 1979 TOPS | 3.35 TB/s | 295 columns |
| T4 | 130 TOPS | 320 GB/s | 203 columns |
| B200 | 4.5 POPS | 8 TB/s | 281 columns |

Assumed GEMM efficiency: 60 %.

| per token, every linear of the model | 7B | 14B | 32B |
|---|---|---|---|
| plaintext int8, memory-bound (H100 / T4) | 2.0 / 20 ms | 3.9 / 41 ms | 9.3 ms / does not fit a T4 |
| **public a** (fresh input, hint precomputed): b-part only, 8 columns (H100) | **2.0 ms (free)** | 3.9 ms | 9.3 ms |
| **data-dependent a**, K32, 16,392 columns (H100 / T4 / B200) | 180 ms / 2.7 s / 79 ms | 365 ms / 5.6 s / 160 ms | 862 ms / - / 379 ms |
| data-dependent a, K56, 49,164 columns (H100) | 540 ms | 1.09 s | 2.58 s |
| S1's data-dependent set (down + qkv), K32 (H100) | 65 ms | 142 ms | 315 ms |
| same set as a CKKS slot-packed matrix product (Park et al.'s 419 ms per Llama-8B layer, scaled per weight) | 4.5 s | 9.9 s | 21.9 s |

* **"The extra columns fill idle compute" is true only up to ~200-300 columns.** pks maskgen uses the same idle
  compute, but there the a-part is precomputed: the hint is the 4096-column part, amortised over 256-slot groups
  and users.
* A bootstrapped ciphertext has a data-dependent a. At 16k columns the linear is **55x past the ridge: 90x
  plaintext time at 7B on an H100**.
* It is still small next to the LUT rounds (section 3). It is not the binding cost.
* The CKKS-native alternative is ~70x worse.

### 2.3 Can the a-part be precomputed?

* **Public a (a fresh client encryption): yes.**
  * The hint `W A` depends only on (weights, seed).
  * Stored naively for plain LWE at n = 2048 it is large: 23 / 35 / 76 GB at 7B / 14B / 32B.
  * pks-v3's MLWE packing plus key switch makes it compact: 2.1 / 3.3 / 7.2 GB.
* **After a bootstrap: no.**
  * The PBS output's a-part is a function of the blind rotation, which is driven by the input's data-dependent
    b. No one knows it in advance.
  * Making it predetermined would be a decryption oracle (section 4.1).
  * So every linear after a non-linear stage pays the 16k-column GEMM.

## 3. Exact non-linear stages by lookup table (item 3)

### 3.1 What has to be evaluated, per token

Per decoded token, one row (`nonlinear_counts`):

| non-linear elements per token | 7B | 14B | 32B |
|---|---|---|---|
| MLP: SiLU I, GLU product I, gate/up requantisation 2I | 2.12M | 2.65M | 7.08M |
| both RMSNorms: squares 2d, rsqrt 2, scaling 2d | 0.40M | 0.98M | 1.31M |
| softmax at ctx 1k / 4k: exp, max, normalise (H·T each) | 2.4M / 9.6M | 5.9M / 23.6M | 7.9M / 31.5M |
| attention products `qK^T` + `AV` with the KV on the provider, ctx 1k / 4k (ct x ct) | 206M / 822M | 503M / 2.0G | 671M / 2.7G |

Some of these entries are only possible on the client:
* pgw's 12-bit reference uses **dynamic per-token scales**: max-abs over a row, and `s/rms` folded in float64.
* An LUT pipeline needs static scales and integer LUT definitions: a **new pinned reference** of SiLU, the GLU
  product, rsqrt and exp, whose quality must be measured, like fused2's.
* "Exact" below means deterministic and reproducible against that new integer reference, not bit-identical to
  today's.

### 3.2 How many sequential LUT rounds each operation needs

| operation | rounds | notes |
|---|---|---|
| requantise a wide linear output (31-bit K32) to 12 bits | 2 | deterministic digit extraction |
| requantise the 41-bit residual grid | 3 | deterministic digit extraction |
| univariate 12-bit LUT (SiLU, exp, rsqrt, square) | 1 | |
| ct x ct product of two 12-bit values | 1 round of 2 LUTs | quarter squares `((a+b)² - (a-b)²)/4`, each LUT outputting the rounded high part directly |
| max of T values | log2 T | comparison LUT plus selection |

* Approximate rounding by modulus switching (Concrete's `round_bit_pattern`, TFHE's natural mod switch) would save
  the requant rounds. It is **non-deterministic (±1 near boundaries)**, so it would break both reproducibility and
  the integrity checks of section 6. It is not used.
* No levels remain after a discrete-CKKS functional bootstrap [pub], so products go through LUTs, not CKKS
  multiplications.

### 3.3 Published GPU throughput and latency

**Discrete-CKKS functional bootstrapping.** Agulló-Domingo, Pascoe, Vera-López, Alexandru, Al Badawi, Abellán,
Polyakov, 2026, Table 7 [pub]:
* exact LUT `Z_p -> Z_p`;
* decryption failure ≤ 2^-40 per value, 128-bit;
* one ciphertext per measurement, no batching across ciphertexts;
* best of the two secret configurations.

| bits | ring N | RTX PRO 6000 latency for 1 / 1024 / N values (ms) | values/s per GPU at full packing | B200 for 1 / N values (ms) |
|---|---|---|---|---|
| 4 | 2^15 | 3.08 / 5.06 / 8.46 | 3.9M | 3.54 / 9.07 |
| 6 | 2^15 | 4.24 / 9.38 / 23.0 | 1.4M | 4.76 / 23.0 |
| 8 | 2^16 | 13.1 / 19.8 / 34.3 | 1.9M | 14.3 / 35.3 |
| 10 | 2^16 | 20.4 / 28.6 / 51.7 | 1.27M | 22.2 / 53.4 |
| **12** | 2^16 | **36.1 / 46.7 / 88.7** | **0.74M** | 40.3 / 95.5 |

**TFHE-rs (CGGI programmable bootstrapping)** [pub]:
* single-value latency on H100: 0.874 / 0.971 / 9.9 ms at 2 / 4 / 6 bits;
* on B200: 0.92 / 1.01 / 5.01 ms;
* **no parameter set for a single 10- or 12-bit PBS**;
* throughput: **47,900 PBS/s per H100** (v1.7, degree-2048 polynomials, i.e. the ≤ 4-bit class; Zama, 2026-07);
  189k 4-bit PBS/s per 8x H100 (2025).

**Reading:**
* For thousands of values per stage, discrete CKKS is **20-80x** TFHE's throughput, and it covers 12 bits at all.
* TFHE wins only on latency for a handful of values.
* The latency floor of an exact 12-bit round is ~36-40 ms even for one value. A full ciphertext of 64k values
  costs 2.4x that.
* This floor, not the throughput, is what kills islands (section 5).

### 3.4 CPU measurement here (Concrete-python 2.11, 4 shared vCPUs) [measured]

One univariate LUT per element (a fixed-point SiLU table mixed with a pseudo-random bit, so nothing simplifies).
Concrete picks the parameters. Every output was decrypted and matched the table.

| bits | Concrete's PBS parameters | PBS/s (4 vCPU) | bootstrapping key | keyswitch key | key generation | ciphertext per value |
|---|---|---|---|---|---|---|
| 4 | N = 1024, k = 2, n = 822 | **68.9** | 121 MB | 40 MB | 1.1 s | 16 KB |
| 6 | N = 4096, k = 1, n = 899 | **22.5** | 118 MB | 118 MB | 3.4 s | 33 KB |
| 8 | N = 16384, k = 1, n = 1031 | **4.44** | 541 MB | 676 MB | 31 s | 131 KB |
| 10 | N = 2^16 (Concrete's choice) | did not finish. Run 1 (8 values) hit its 40-min timeout. Run 2 (4 values) was killed (SIGKILL, exit 137) while compiling or generating keys, at ~4.9 GB of RAM. | - | - | - | - |

* Each 2 bits of precision costs ~3-5x on the CPU, in line with TFHE's N ∝ 2^p.
* At 4 bits the measured rate is 69 / 4 = 17 PBS/s per vCPU. Zama's 2021 CPU figure for 4-bit messages is
  74 PBS/s on an AWS hpc7a instance [pub]. That was an older implementation, on a much larger machine.
* **For scale:** S1 at 7B needs 3.7M 12-bit LUTs per token. A CPU client could not run even the MLP stages of a
  single token at 4 bits in under 15 hours (3.7M / 69 per second).

## 4. Getting back to masked mode without a round trip (item 4)

Leaving an island means turning `Enc(y)` back into something the provider can carry through linears, with a mask
the client can remove, or into the client's hands. Each candidate trick, proved or refuted:

**4.1 Key-switch to a predetermined a-part: refuted.**
* Suppose some procedure `Conv`, run by the provider with only public material (evaluation keys, KSKs), maps any
  valid ciphertext of `m` to `(a*, b*)`, where `a*` is fixed in advance and `b* = <a*, s*> + Δ m + e*` with small
  `e*`. That is what "back to a masked value the client can predict" means: the client precomputes the pad
  `<a*, s*>`.
* The provider can run `Conv` on its real ciphertext `c` and on a trivial encryption of 0 (or of any known
  value), getting `b*(c) - b*(0) = Δ m + (e*(c) - e*(0))`. So it learns `m`. This contradicts IND-CPA.
* If the `e*` were large enough to hide this, the client could not decode `m` either, since it has no
  information beyond `b*` and the pad.
* Running `Conv` twice cannot be prevented: a classical algorithm with stored keys can be re-run on any input.
* The same argument covers per-output fresh target keys (one `Conv` per key is still re-runnable) and two
  ciphertexts sharing one a-part. The PoC shows the provider recovering `m1 - m2` exactly
  (`test_predetermined_a_would_leak`).

**4.2 Threshold / key shares: no gain.**
* Give the provider a share `s_P`, with `s = s_P + s_C`. Its partial decryption `b - <a, s_P>` equals
  `<a, s_C> + Δ m + e`, which is an LWE ciphertext under `s_C` with the *same data-dependent* `a`.
* This only relabels the ciphertext. The pad `<a, s_C>` is unknown to the client until it learns `a`: n x 8 B per
  value, or a packed key-switched reply, sent from the provider. That transfer is the round trip.
* With two parties and no non-collusion assumption, a threshold scheme gives the provider nothing it could not do
  with `s_C`-ciphertexts.

**4.3 Re-randomisation / fresh-looking output: no gain.** A re-randomised ciphertext still has a random a-part
the client does not know. Section 4.1's argument applies to any a-part that *is* known in advance.

**4.4 One-time output keys revealed to the provider: refuted.**
* PBS can output under any key `s_out` for which a bootstrapping key exists. That key encrypts the bits of `s_in`
  under `s_out`.
* Revealing `s_out`, so the provider could read "masked" outputs, reveals `s_in`, and with it every input.

**4.5 Encrypted LUTs carrying the client's pad (`f(x) + ρ`): no gain.** The output is still a ciphertext. Reading
`f(x) + ρ` in the clear needs a decryption key (4.4).

**4.6 What can escape, in theory.** An obfuscated "decrypt only the honest island's output, masked" program,
built from indistinguishability obfuscation plus a SNARK binding the output to the client's signed input. This
breaks the re-run argument because the program refuses modified inputs. It is not remotely practical.

**Conclusion.**
* An island's exit costs one client message after the provider's computation, i.e. a round trip.
* Islands can only **merge** trips: replace 2 trips per layer by 1 whose reply is the island's ciphertext
  output.
* The reply must be packed:
  * unpacked LWE at n = 2048 is 16 KB per value, 3.8 GB per token at 7B;
  * LWE -> RLWE packing key switch plus modulus switch comes to ~10-16 B per value [est].

## 5. Schedules (item 5)

### 5.1 The candidates, cheapest first

* **S1: SiLU island with a local o-projection.**
  * Today's fused2 trip A (`o + gate_up`, then the client's `rms(h1)`, SiLU·up) exists because the client must
    compute `rms(h1)` and SiLU.
  * New step: **the client computes `h1 = h + W_o a` itself.** It holds `h` and `a` in the clear after
    attention. `W_o` is public int8, d² per layer: 360 MB at 7B, 1.26 GB at 14B, 1.68 GB at 32B, and 0.4-3.4
    GMAC per token, trivial on a laptop. So the client knows `n2 = norm(h1)` exactly before it sends anything.
  * One trip per layer: client sends masked `n2`, `h1` -> provider: `gate_up` (fresh input: public a, free) ->
    **HE: 4 rounds** (2 requant rounds on 2I, SiLU on I, the product as quarter squares on 2I; 7I LUTs) ->
    `down` + residual -> next `qkv` (data-dependent: the 16k-column GEMM) -> packed ciphertext reply
    (h2, raw qkv) -> client decrypts, `rms(h2)` scalar (fused2's fold), RoPE, attention, local o-proj.
  * **L trips.** The head folds into the last trip and layer 0's qkv stays local, as in fused2.
* **S2: MLP + norm island** (no local o-proj). S1 plus norm2 under HE: requant of the 41-bit residual (3 rounds),
  squares, rsqrt of the wide sum (3 + 1 rounds on one value), scaling product. 13 rounds per layer, L trips.
  Strictly worse than S1.
* **S3: whole model under HE** (encrypted KV on the provider): S2 + norm1 + attention (q requant, `qK^T` quarter
  squares, score requant, a log2 T max tree, exp, sum requant, reciprocal, normalise, `AV`, out requant). 45-47
  rounds per layer, **1 trip per token**.
* **S4 (NOT EXACT; labelled variant).** S1 with continuous-CKKS SiLU (7.4 bits, 7.36 ms for 32,768 slots on an RTX
  PRO 6000 [pub]) and CKKS products. The linears are costed two ways:
  * Park et al.'s CKKS matrix products [pub-anchored];
  * optimistically, as the LWE GEMM of section 2 [est].

### 5.2 Results

* `schedules` in the script; one stream, T = 1 unless noted.
* Per-trip overhead beyond the RTT as in fused2's measured model [pgw].
* LUT rounds on RTX PRO 6000 latencies; the linears on an H100.
* **"8 GPUs" changes nothing for S1 at 12 bits: one ciphertext (65,536 values) holds a whole stage, and a
  ciphertext cannot be split.**

**7B (28 layers):**

| schedule | trips | HE ms per layer | tok/s @ 5 / 20 / 50 ms | GPU-s / token |
|---|---|---|---|---|
| fused2 (today) | 56 | 0 | **3.22 / 0.87 / 0.35** | ~0 |
| parallel blocks (needs another model; training-free conversion fails) | 29 | 0 | 6.21 / 1.68 / 0.68 | ~0 |
| S1 with *free* HE (ceiling) | 28 | 0 | 6.44 / 1.74 / 0.71 | - |
| **S1, 12-bit exact** | 28 | 241 | **0.145 / 0.136 / 0.122** | 6.8 |
| S2, 12-bit exact | 28 | 635 | 0.056 / 0.054 / 0.052 | 17.8 |
| S3, 12-bit, ctx 1k, 8 GPUs | 1 | 127 s per token | 0.008 | 613 (2300 at 4k) |
| S1, 4-bit (lossy, unmeasured quality), 8 GPUs | 28 | 35 | 0.89 / 0.65 / 0.42 | 1.7 |
| S1, 4-bit on TFHE-rs, 64 H100s | 28 | 43 | - | 78 |
| **S4 CKKS approx**, optimistic linears | 28 | 17 | 1.58 / **0.95** / 0.53 | - |
| S4 CKKS approx, Park-anchored linears | 28 | 177 | 0.20 / 0.18 / 0.16 | - |

**Bigger models, 20 ms RTT:**

| schedule | 14B (48 layers) | 32B (64 layers) |
|---|---|---|
| fused2 | 0.50 | **0.37** |
| parallel blocks | 0.98 | 0.73 |
| S1 with free HE | 1.00 | 0.74 |
| **S1, 12-bit exact** | **0.087** (10.5 GPU-s/token) | **0.049** (19 GPU-s/token) |
| S1, 4-bit, 8 GPUs | 0.39 | 0.26 |
| S3, 12-bit, ctx 1k, 8 GPUs | 0.004 (1466 GPU-s/token) | 0.003 (1960; 7500 at 4k) |
| S4, optimistic | 0.67 | 0.38 |

**With speculation, T = 3 (R = 4 rows), 8 GPUs, 20 ms RTT:**

| | 7B | 32B |
|---|---|---|
| fused2 | 2.61 | 1.11 |
| S1 ceiling (free HE) | 5.21 | 2.22 |
| S1 12-bit exact (3 rows, so 3x the LUTs; stages grow past one ciphertext) | 0.29 (17 GPU-s/token) | 0.12 (63) |
| S4 optimistic | 2.05 | 0.67 |

**Crossover.** S1 beats fused2 only when RTT + overhead exceeds its per-layer HE time: **RTT > ~240 ms (7B), ~300
ms (32B) at 12 bits**, and ~35 ms at 4 bits on 8 GPUs (lossy). Islands only make sense over satellite-class links.

**Cost.** S1 at 12 bits takes 6.8 / 10.5 / 19 GPU-s per token, about **$4-19 per 1000 tokens** at $2-3.5 per
GPU-hour. That is 5-25x cheaper than full CKKS FHE ($25-430, `consumer-crypto-alternatives.md`), and 10^3-10^4x
pgw.

**Bytes per token, S1** (`bytes_s1`; packed RLWE replies) [est]:

| | 7B | 14B | 32B |
|---|---|---|---|
| up, online (masked n2 at 4 B, h1 at 7 B) | 1.1 MB | 2.7 MB | 3.6 MB |
| up, offline (Enc(r) b-parts) | 2.0 MB | 4.9 MB | 6.6 MB |
| down (packed h2 + qkv) | 3.0 MB | 7.7 MB | 10.2 MB |
| down, integrity transcript (section 6) | +14 MB | +18 MB | +47 MB |
| evaluation keys, once (discrete-CKKS bootstrapping and rotation keys at N = 2^16) | 2-6 GB | 2-6 GB | 2-6 GB |

* There is **no mask factory and no W·r download**: the client decrypts instead.
* With the transcript, bytes are comparable to fused2 with pks-v3 masks (7B ~6.5-23 MB per row [pgw]).
* Bytes are not what decides this.

### 5.3 Why the stage order does not rescue it

**Cheapest first:**
1. The SiLU·up block is the cheapest island (4 rounds) and the only one that removes a trip per layer without
   touching attention.
2. The norm costs 9 rounds and is removable for free by the local o-projection, so it never belongs in an island.
3. Softmax/attention costs 20-45 rounds and ~10^8-10^9 LUTs per token.

**There is no cheaper exact stage than SiLU** that saves a trip. Every non-linear stage of a layer sits on the
same critical path, so the per-layer HE latency is at least `4 x t_round(12 bit)` ≈ 4 x 36-89 ms.

## 6. Integrity (item 6)

The island's internal values never reach the client in fused2 form, so today's per-trip Freivalds checks need
adapting.

* **Checkable as is:**
  * the linears whose inputs the client knows (`gate_up` on `n2`; the residual added to `h1`);
  * the decrypted island outputs (h2, raw qkv);
  * Freivalds over `F_(2^61 - 1)` with the client's secret `u W` vectors, exactly as fused2.
* **The island interior: carry the transcript.** The provider includes in the same reply packed ciphertexts of
  every LUT input and output: gate/up after requant, SiLU(gate), the product m (7I values, ~14-47 MB per token).
  The client decrypts them and checks:
  1. `gate_up` output vs `n2` (Freivalds);
  2. each LUT, recomputed locally (I-sized table lookups: microseconds);
  3. `down` vs the decrypted `m`, and `qkv` vs `h2` (Freivalds).
  * Any deviation in any value is caught with error ≤ 2^-60 per check.
  * **This costs bytes, not trips.** It adds no round trip because the client verifies the reply it already
    holds before using it.
* **Conditions:**
  1. **Deterministic LUT pipelines only.** Approximate rounding (±1 random) would make honest runs fail the
     checks. Section 3.2 costs deterministic digit extraction.
  2. **Reaction attacks.**
     * A malicious provider can perturb ciphertext noise so that decryption flips iff the secret noise crosses a
       threshold. The client's abort then leaks ~1 bit about the key, the IND-CPA^D family, which also applies
       to exact schemes.
     * The client must **treat any check failure as malicious and rotate every HE key**. That caps the leak at
       one bit per key.
     * Honest failures exist at discrete CKKS's 2^-40 per value: 3.7M LUTs per token at 7B means ~1 false
       abort per 3×10^5 tokens. That is acceptable with re-key-and-retry, but the parameters should move to
       ≤ 2^-60.
  3. The bootstrap itself is not checked. Only its input/output pairs are, which is sufficient, because the
     client's verdict depends only on decrypted values.
* **Conclusion:** integrity can be preserved at pgw's strength. It does not change the verdict.

## 7. Verdict and what would change it (item 7)

**The 10x criterion: is anything within 10x of the bar?** The bar is ≥ 3 tok/s at 7B or ≥ 1 tok/s at 32B, at 20
ms.

| configuration | 7B tok/s | 32B tok/s | within 10x? |
|---|---|---|---|
| fused2 today (no HE) | 0.87 | 0.37 | yes (3.4x / 2.7x off) |
| best exact island (S1, 12-bit) | 0.136 | 0.049 | **no** (22x / 20x off) |
| best island at any precision (S1, 4-bit, lossy) | 0.65 | 0.26 | 4.6x / 3.8x off, but below fused2 and of unmeasured quality |
| S4 CKKS approx, optimistic linears | 0.95 | 0.38 | 3.2x / 2.6x off; ≈ fused2, not exact |
| any schedule with free HE (L trips) | 1.74 | 0.74 | the ceiling |

**Hardware that would make it work** (`hardware_needed`; S1 at 12 bits):

| goal | T | per-trip budget | needed latency per LUT round | today's best (8 GPUs) | improvement needed |
|---|---|---|---|---|---|
| 7B, 3 tok/s | 1 | 11.9 ms | - | 60 ms | impossible: the budget is under the 20 ms RTT |
| 7B, 3 tok/s | 2 | 23.8 ms | 0.8 ms | 82 ms | 100x |
| 7B, 3 tok/s | 3 | 35.7 ms | **3.8 ms** | 87 ms | **23x** |
| 32B, 1 tok/s | 1 | 15.6 ms | - | 74 ms | impossible: the budget is under the 20 ms RTT |
| 32B, 1 tok/s | 2 | 31.2 ms | 2.5 ms | 87 ms | 34x |
| 32B, 1 tok/s | 3 | 46.9 ms | **6.4 ms** | 89 ms | **14x** |

(For 32B at T = 3 a round covers ~250k values, i.e. ~40M LUT/s.)

* **The single number that would reopen this is an exact 12-bit LUT round over 40-250k values in ≤ 4-6 ms.**
  That is 14-23x faster than a 2026 RTX PRO 6000 / B200 running discrete-CKKS functional bootstrapping, at
  ≥ 10-40M LUT/s.
* Published FHE-ASIC designs simulate full-slot CKKS bootstrapping at N = 2^16 in 0.9-1.4 ms (FAST, WHET
  [pub, unverified: quoted in the GPU paper]), against ~5-7.5 ms on GPUs. A 12-bit functional bootstrap at
  roughly 5x that is plausibly ~5-15 ms: borderline.
* **It also needs speculation (T ≥ 2-3).** At T = 1, L x RTT alone exceeds the budget.
* **And the prize is capped:** L trips, i.e. ≤ 2x fused2.
* Going below L needs attention under HE: 600-7500 GPU-s per token at 1-4k context today, with a 45-round
  critical path per layer. That is ~10^4-10^5x off and dominated even by approximate full CKKS FHE.

**What would change the answer, ranked:**
1. **A ≥ 15-25x drop in exact 12-bit LUT latency** at tens of thousands of values: FHE ASICs or a new algorithm.
   This makes S1 a real 1.5-2x over fused2 at 20 ms with T ≥ 2-3.
2. **A model that tolerates 4-6-bit MLP activations** (quality measured). This cuts the round latency ~3-10x
   today. Retraining is excluded by the brief.
3. **Higher RTT** (satellite, ≥ 250 ms). S1 at 12 bits already beats fused2 there.
4. Below L trips: only a qualitatively different attention, e.g. linear attention with a small encrypted state.
   That is retraining.

## 8. Confidence

| number | value | confidence |
|---|---|---|
| masked -> LWE identity, exactness, noise margin | exact; 2.2-2.5 bit worst-case margin at σ = 2^12 | **high** (proof + PoC) |
| LWE dimension for linears | n = 2048 (K32), 4096 (K56) | medium-high (HE-standard table from memory; the n ≈ 900 infeasibility is robust) |
| data-dependent GEMM time | 7B 0.18 s/token for all linears on an H100 | medium (60 % efficiency assumed) |
| discrete-CKKS 12-bit LUT latency / throughput | 36-89 ms; 0.74M/s per GPU | **high** [pub, read in the paper's Table 7] |
| TFHE-rs rates | 47.9k PBS/s per H100; 1-10 ms single-value latency | medium-high [pub, vendor] |
| CPU Concrete rates | 69 / 22.5 / 4.4 PBS/s at 4 / 6 / 8 bits | high for this box [measured] |
| rounds per layer (S1 4, S2 13, S3 45-47) | | medium: my decomposition; a cleverer LUT design could merge requant with SiLU (3 rounds), which does not change the verdict (≥ 3 x 36 ms) |
| S1 tok/s | 7B 0.14, 32B 0.05 @ 20 ms | medium; insensitive to everything except the LUT latency floor |
| quality of an integer-LUT reference | unmeasured | must be measured before any build |
| key and reply sizes | 2-6 GB keys, ~10-16 B per packed value | low-medium [est] |

## 9. What would be needed to build S1 (not recommended now)

* A pinned integer reference for SiLU·up with static scales, and its quality measured.
* Discrete-CKKS functional bootstrapping on the provider (FIDESlib / OpenFHE GPU) with packed I/O.
* A ring switch from the bootstrap output to n = 2048 LWE (or a coefficient-encoded matrix product), costed and
  prototyped.
* The transcript checks of section 6.
* The local o-projection, which is useful on its own for any client that can hold `W_o`.

## 10. Reproduce

    cd pgw
    python research/reviews/consumer_he_islands_numbers.py            # all tables above
    python research/he-islands/he_islands_poc.py                      # PoC + noise at Qwen widths
    pytest -q research/he-islands                                     # 4 tests

The CPU LUT measurement needs Concrete-python 2.11. Python 3.13 has no wheel, so it needs 3.11:
`pip install --no-deps concrete-python` plus numpy<2, scipy, networkx, jsonpickle, z3-solver==4.13.0. torch is
only imported for the convolution extension, and a stub suffices. It runs one TLU per element at 4 / 6 / 8 bits.

## 11. Citations

Read here [pub]:
* Agulló-Domingo, Pascoe, Vera-López, Alexandru, Al Badawi, Abellán, Polyakov. *High Throughput Meets Low
  Latency: CKKS Functional Bootstrapping on GPUs.* arXiv 2611.31335, ePrint 2026/2989. Tables 1, 2 and 7; the
  TFHE-rs comparison (H100 and B200 latencies), FAST and WHET quoted there.
* Alexandru, Kim, Polyakov. *General Functional Bootstrapping using CKKS.* CRYPTO 2025, ePrint 2024/1623
  (abstract: 8-bit LUT amortised 0.72 ms on CPU).
* *Evaluating Larger Lookup Tables using CKKS*, ePrint 2025/1301 (abstract: 16-bit LUT, 47.5x amortised over
  AKP).
* Zama. *Bootstrapping TFHE ciphertexts in less than one millisecond*, 2025-09-17 (945 µs 4-bit on H100; 189k
  4-bit PBS/s on 8x H100; 74 PBS/s on CPU in 2021).
* Zama. *Reaching 1,000 confidential ERC-7984 transfers per second on GPU*, 2026-07-27 (TFHE-rs v1.7: 47,900
  PBS/s per H100, degree-2048 polynomials).
* TFHE-rs GPU benchmark docs (docs.zama.org): H100, multi-bit PBS grouping factor 4. The figures are in charts;
  the numbers used here are as quoted in the GPU paper above.
* Park et al., arXiv 2601.18511v2, Table VI (CKKS projections 419 ms per Llama-3-8B layer on 1 GPU), via
  `consumer-crypto-alternatives.md`.

From memory, not re-checked: the HE-standard security table (2018); the H100 / T4 / B200 datasheet INT8 and HBM
figures; Cheon et al. and Li-Micciancio on IND-CPA^D (reaction attacks), including on exact schemes.

Internal: `consumer-crypto-alternatives.md`, `consumer-round-trips.md`, `mask-cost-consumer.md`,
`parallel-conversion.md`, `src/pgw/hemask/pks.py` (pks-v3), `src/pgw/engine/fused2.py`.
