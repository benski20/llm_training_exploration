# Exact non-linear functions in SIMD-packed HE (BGV/BFV interpolation, CKKS functional bootstrapping) for pgw

Date: 2026-11-28. Question: pgw activations are 12-bit integers, so every non-linear stage (SiLU, exp, reciprocal,
rsqrt, requantisation) is *exactly* a polynomial over a finite ring, and packed schemes evaluate one polynomial on
tens of thousands of slots at once. Can the GPU evaluate pgw's non-linear stages exactly, with packed lookup tables
(LUTs) on encrypted data, fast enough to remove client round trips, and get 7B to ≥ 3 tok/s at consumer RTTs?
Constraints as in the brief: no trusted hardware, no non-collusion, zero leakage, exact outputs, integrity, no
retraining.

Scope: packed (SIMD/RLWE) LUTs only. TFHE programmable bootstrapping inside an "HE islands" design, structured
masks, prepared material and mask-conversion algebra belong to sibling agents. They are referenced, not redone.

Files:
* cost model and every derived number: `research/reviews/consumer_packed_luts_numbers.py` (standard library; run
  from `pgw/`);
* benchmarks and raw results: `research/packed_luts/` (OpenFHE 1.6.1 Python wheel, CPU).

How figures are marked:
* **[measured]**: measured here on this box (one thread of a shared 4-vCPU Xeon @ 2.1 GHz, load average 12-13
  from other agents during the runs, so CPU times are pessimistic by up to ~2x);
* **[pub]**: from a paper's abstract, text or table, read here;
* **[pub, unverified]**: seen only in a search summary or a secondary source;
* **[est]**: derived here by a rule stated in the script.

## 0. Verdict

1. **Exact packed LUTs work, and they are cheap per element.** [measured]
   * An exact SiLU table on 12-bit inputs was evaluated on all 32768 slots of a 128-bit-secure BGV ciphertext
     (t = 65537, N = 2^15): Paterson-Stockmeyer interpolation, degree 4095, 131 ciphertext products, depth 14.
     **All slots were exact.** It took 241 s on one CPU thread (7.3 ms per slot). 85 % of that is an OpenFHE
     artefact: there is no ring-scalar multiply for BGV, so it does a plaintext NTT per scalar. With an
     elementwise scalar it would take ~32 s.
   * CKKS functional bootstrapping (FBT; Alexandru-Kim-Polyakov, CRYPTO'25, in OpenFHE) evaluated exact 4-, 8- and
     12-bit SiLU tables on every value of full ciphertexts, all exact: **0.36 / 1.2 / 5.4 ms per value** on one CPU
     thread. The published 8-bit figure is 0.72 ms [pub].
   * The FBT also *refreshes* the ciphertext, so a pipeline of LUTs needs no other bootstrapping.
   * Scaled to a GPU by the ratio of FBT to plain bootstrap measured here (0.91x, 3.05x and 13.8x) times published
     GPU bootstrap times (7.5-31 ms at N = 2^16) [est]:
     * **4-bit: 7-28 ms per 65536 values (0.10-0.43 µs per value);**
     * 8-bit: 23-95 ms (0.35-1.45 µs per value);
     * 12-bit: 0.2-0.86 s per 131072 values (1.6-6.6 µs per value).
   * Per element that is **50-200x cheaper than TFHE PBS** on an H100 (21 µs per PBS [pub, unverified]). The one
     published GPU packed-LUT figure is 29 µs per slot for 8-bit (Chung et al. 2024) [pub].
2. **Decode at batch 1 is set by latency, not per-element cost.** [est]
   * One user's decode token fills about one ciphertext per stage: 2I ≤ 55k values, H x ctx ≤ 160k values.
     Different users cannot share a ciphertext because their keys differ.
   * So a token costs (sequential LUT stages) x (latency of one FBT), and the slots are mostly empty.
   * An exact integer layer under HE has about **11 wide requantisations** (≥ 24-32-bit integers rounded to
     12 bits, ≈ 5 chained 4-bit FBTs each) **plus 5 twelve-bit tables** on its critical path. Each norm needs a
     sum of squares, an rsqrt of a wide integer, and a rescale.
3. **No HE schedule comes close to 3 tok/s at 7B.** Best ("opt") case at 7B, 1k context [est]: fastest
   published bootstrap, 4-bit digit chains, and 12-bit tables as two 6-bit digits.

   | 7B, 1k context | trips per token | HE latency | GPU-s per token | tok/s at 5 / 20 / 50 ms |
   |---|---|---|---|---|
   | S0 pgw fused2 (today; the client does every non-linear stage) | 56 | 0 | 0 | 3.2 / 0.87 / 0.35 |
   | S1 MLP island on the GPU (norm2, SiLU, product), attention on the client | 28 | 5.2 s (mid 31 s) | 5.2 (31) | 0.19 / 0.17 / 0.15 |
   | S2 attention island (KV encrypted on the GPU) | 28 | 11.9 s (mid 67 s) | 12 (67) | 0.08 |
   | S3 full packed HE, 1 trip per token | 1 | 17 s (mid 98 s, pess 191 s) | 17 (98) | **0.06** (mid 0.01) |

   * **An HE island loses to the round trip it removes.** S1's chain is ~184 ms per layer in the best case and
     ~1.1 s in the mid case, against one 20 ms RTT. It breaks even only if every FBT gets ≥ 9x (best case) to
     ≥ 56x (mid case) faster.
   * Full HE (S3) is 54x (1k context) to 85x (4k context) too slow at 7B even in the best case: **1.7-1.9
     orders of magnitude**. With the mid case it is ~2.5-2.7 orders. At 32B the best case is 2.1-2.4 orders.
   * Exact LUTs make full HE ~1.6x slower than the approximate CKKS state of the art (Park et al.: 10.8 s/token
     scaled to 7B [pub-derived]), because exact requantisation of wide integers costs digit chains.
4. **The configuration closest to ≥ 3 tok/s at 7B is pgw itself, not an HE variant.**
   * fused2 gives 3.2 tok/s at 5 ms RTT.
   * At 20 ms: parallel blocks give 1.7 tok/s, and parallel blocks plus speculation (T ≈ 3) up to ~5 tok/s
     [pgw model].
   * The best packed-HE schedule (S1) gives 0.17 tok/s at 20 ms RTT: **~17x below the 3 tok/s target and 5x
     below today's fused2**.
5. **Masks to ciphertexts: one way only.**
   * **In: yes, with no round trip.**
     * The client pre-sends Enc(r), an RLWE encryption of the one-time mask. The GPU computes
       Enc(x) = x̂ − Enc(r).
     * The RLWE "schemelet" that feeds the FBT has power-of-two plaintext and ciphertext moduli, the same ring
       Z_(2^K) as pgw's masks.
     * Cost: **6-9 B per value** (seeded, Q ≈ 2^47-2^71), offline. That is comparable to pks-v3's mask stream.
   * **Out: no.** Getting from Enc(z) to the masked value z + r' without the client is a one-time program for
     decryption. That is impossible in the plain model (section 5.2), so every island must end with a trip in
     which the client decrypts.
   * **Linear layers on ciphertexts are not the bottleneck.**
     * With coefficient encoding at a small modulus (1-2 limbs, weights pre-NTT'd), they cost ~30-100 ms per token
       at 7B on an H100 [est].
     * Published CKKS slot-encoded projections cost ~13 s per token at the same scale [pub-derived].
     * This agrees with the sibling's "LWE-linear is nearly free at batch 1": in both cases the linear part is
       cheap and the non-linear chain is the cost.
6. **What would close the gap.**
   * A ≥ 50-500x faster N = 2^16 bootstrap/FBT: ≤ 0.03-0.14 ms, against 7.5 ms on the best GPU today. Published FHE
     ASIC designs are in the low-ms range [pub, unverified], so not even those close it.
   * Or a different model whose layers need ≤ 2-3 sequential LUTs: no wide integers and no norms. That violates "no
     retraining".
   * Also missing:
     * **integrity**: HE evaluation cannot be checked by the client, which breaks a hard constraint;
     * **a measured HE-pinned integer reference**: static or HE-computable scales instead of pgw's per-row absmax
       and float64 norm.
7. **Recommendation:**
   * do not build packed-LUT islands for decode;
   * keep this note as the reference cost model;
   * re-test only if a published GPU FBT is under 1 ms at N = 2^16;
   * the one regime where packed LUTs are efficient is throughput with full slots (prefill, or an "async" mode):
     ~2-17 GPU-s per 7B token, mainly useful as the lower bound of section 4.

## 1. What was measured (`research/packed_luts/`)

All runs are CPU, one thread, OpenFHE 1.6.1 Python wheel (scratch venv, ~100 MB, removed after use). Every output
slot or value was checked against the plaintext table: **all were exact.**

| benchmark | parameters | time | per value | notes |
|---|---|---|---|---|
| BGV interpolation LUT, 8-bit SiLU (`bfv_ps_lut.py --bits 8`) | t = 65537, N = 2^15, log q = 431, depth 10, 128-bit secure | 13.5 s | 411 µs | 33 ct x ct (76 ms each) + 240 ct x scalar (28 ms) |
| BGV interpolation LUT, **12-bit SiLU** (`--bits 12`) | t = 65537, N = 2^15, log q = 583, depth 14, 128-bit secure | **241 s** | 7.3 ms | 131 ct x ct (100 ms), 4032 ct x scalar (38 ms), 4094 adds (5 ms), 54 s encoding; ~32 s with an elementwise scalar |
| BGV op costs (`op_microbench.py`) | N = 2^15, depth 10 | add 1.5 ms, ct x pt 27 ms, ct x ct + relin 104 ms, rotation 73 ms | - | 4 threads were 5x *slower* (oversubscribed box), so 1 thread is used throughout |
| **CKKS FBT 4-bit** (`fbt_ckks_lut.py --pin 16`) | N = 2^12 (chain of the secure N = 2^16 set), depth 20 | 1.47 s / 4096 values | 0.36 ms | 0.91x a plain bootstrap |
| **CKKS FBT 8-bit** | N = 2^12 and 2^13, depth 24, Q = Bigq = 2^47 | 4.93 s / 4096; 9.98 s / 8192 | 1.20-1.22 ms | 3.05x a plain bootstrap; per value flat in N; AKP's published figure is 0.72 ms |
| **CKKS FBT 12-bit** | N = 2^12 (chain of the secure N = 2^17 set), depth 28, Q = Bigq = 2^53, scale 2048 | 22.3 s / 4096 | 5.4 ms | 13.8x a plain bootstrap |
| plain CKKS bootstrap (`ckks_boot.py`) | N = 2^12, 2048 complex slots, 12.5-bit precision | 1.62 s | - | the anchor that carries FBT times to published GPU bootstrap times |
| secure ring check (`--secure --params-only`) | HEStd_128_classic, dnum 3, level budget 3/3 | - | - | 4- and 8-bit FBTs: N = 2^16; **12-bit: N = 2^17** |

Notes:
* **Why the FBT runs use small rings.** The FBT runs use HEStd_NotSet rings with the same modulus chain (same
  depth, same moduli) as the secure configuration.
  * A secure N = 2^16 FBT was attempted. Its key generation was killed for lack of memory: the box had 9 GB
    free, shared with other agents.
  * The cost per ciphertext grows as N log N, so the per-value time carries over (8-bit measured flat: 1.207 vs
    1.222 ms from 2^12 to 2^13).
  * The latency of one secure ciphertext on this CPU is ~24 s (4-bit), ~79 s (8-bit) and ~710 s (12-bit at
    2^17) [est].
* **The memory finding is itself relevant.** Per-user bootstrapping/FBT keys at N = 2^16-2^17 are several GB.
  Cerium reports 10-50 GB as typical for ML workloads [pub]. That caps users per GPU independently of compute.
* **The BGV interpolation route has no refresh.** It consumes 10-14 levels of a fresh ciphertext. A fresh input has
  to come from the key holder at ~54-73 B per value (seeded), or from BGV bootstrapping. For p = 65537 that is
  14 min (Ma et al., Eurocrypt'24 [pub]) or 33 s per 32768 slots single-threaded (ePrint 2026/1847
  [pub, unverified]).
* That makes the FBT the practical primitive. The BGV interpolation result proves exactness and the 2√p
  product count; it is not the throughput path.

## 2. Packed functional / programmable bootstrapping, 2023-2026

| work | scheme / method | published numbers | relevance |
|---|---|---|---|
| Liu-Wang, *Amortized functional bootstrapping in less than 7 ms* (ASIACRYPT'23, ePrint 2023/910) | batch-bootstraps N LWE ciphertexts through BFV; Õ(1) polynomial products each | 6.7 ms per LWE ciphertext amortised for 9-bit arbitrary functions; < 5 ms per binary gate [pub: abstract] | LWE in and out, bridges to TFHE islands; 20x slower per value than the CKKS FBT |
| Lee-Min-Song, *Functional bootstrapping for packed ciphertexts via homomorphic LUT evaluation* (ePrint 2024/181) | FV/BFV, LUT from FV operations only | 46.5 s (9-bit) / 171.4 s (13-bit) per bootstrapping of a full ciphertext [pub, unverified: search snippet] | first packed BFV FBT; superseded |
| Chung-Kim-Kim-Lee, *Amortized large LUT evaluation with multivariate polynomials* (DESILO, ePrint 2024/274) | multivariate polynomials; BGV/BFV/CKKS | **0.029 ms per slot, 8-in/8-out LUT, one GPU**; AES-128 transciphering 280 ms amortised [pub: abstract] | the only GPU packed-LUT number found |
| Bae-Cheon-Kim-Stehlé, *Bootstrapping bits with CKKS* (Eurocrypt'24, ePrint 2024/767); Bae-Kim-Stehlé-Suvanto, *Bootstrapping small integers with CKKS* (ASIACRYPT'24, ePrint 2024/1637) | "discrete CKKS": binary / small-integer bootstrapping in CKKS | ~17 µs per binary gate amortised on one CPU thread [pub, unverified: slides]; 2.4x better in the follow-up [pub, unverified] | the HEaaN discrete-CKKS line; bits and small integers, not 12-bit tables |
| Choe-Kim-Stehlé-Suvanto (ePrint 2025/1786) | high-precision discrete CKKS bootstrapping | ~80-bit precision, non-iterative [pub, unverified] | a route to exact wide integers; no LUT numbers |
| Kim-Seo-Song, *BFV bootstrapping via CKKS* (ePrint 2024/109); Kim, GBFV (2025/888) | BFV/GBFV bootstrapping with CKKS as a subroutine; cost independent of the plaintext modulus | table not read | bootstraps for the BGV interpolation route |
| Ma-Huang-Wang-Wang, *BGV bootstrapping for large p via null polynomials* (Eurocrypt'24, ePrint 2024/115) | BGV digit removal | p = 65537: > 12 h -> < 14 min [pub: abstract] | BGV with t = 65537 bootstraps slowly; 2026/1847: 33 s per 32768 slots single-threaded in HElib [pub, unverified] |
| **Alexandru-Kim-Polyakov, *General functional bootstrapping using CKKS*** (CRYPTO'25, ePrint 2024/1623; OpenFHE `EvalFBT`) | RLWE (power-of-two moduli) -> CKKS -> CoeffsToSlots -> exp(2πi x/P) -> trigonometric Hermite series -> SlotsToCoeffs -> RLWE; exact integer LUT; supports multi-value bootstrapping and digit-chained sign | **0.72 ms per value amortised for 8-bit LUTs** (CPU; 3 orders of magnitude faster than DM/CGGI, 6.8x faster than the BFV method) [pub: abstract]; LUTs up to 14 bits with 64-bit scaling [pub: OpenFHE docs] | **measured here** (section 1) |
| Dumezy-Alexandru-Polyakov et al., *Evaluating larger LUTs using CKKS* (ePrint 2025/1301) | two FBT algorithms up to 20-bit LUTs | 16-bit LUT: 47.5x amortised and 95.1x latency speed-up over AKP, single thread [pub: abstract] | the digit-decomposition path for wide inputs (section 3.3) |
| Li (ePrint 2026/1264) | LUT evaluation step for large P | P = 2^20: 196.9x (step function), 99.6x (ReLU) faster LUT step [pub, unverified] | wide-input step functions |
| Fourier-extension FBT (Eurocrypt'26, ePrint 2026/367; OpenFHE `EvalFEFuncBootstrap`) | smooth real functions during bootstrapping; approximate | 0.48 ms per slot in the artifact run [pub, unverified] | approximate, so not exact; this is the CKKS-approximate family |
| Ouyang et al., *CKKS bootstrapping in less than 10 ms* (ePrint 2026/2119) | GPU bootstrapping | 8.2 ms per ciphertext on an RTX PRO 6000; 4.6 ms amortised over 64 [pub: abstract] | GPU anchor |
| Cheddar (arXiv 2407.13055v2) | GPU CKKS library | bootstrap at N = 2^16, 2^15 slots: **31.2 ms H100**, 40 ms A100-80G, 22.1 ms RTX 5090; HMult 222-533 µs, HAdd 11-48 µs (RTX 4090, 24-48 limbs); vs 100x (V100) 328 ms, TensorFHE 250 ms, HEaaN-GPU 171 ms, WarpDrive 121 ms; Phantom HMult 380-958 µs [pub: Tables 5, 7] | GPU anchors |
| Cerium (SOSP'26) | multi-GPU CKKS | bootstrap 7.5 ms [pub, via `consumer-crypto-alternatives.md`] | fastest GPU anchor |
| FIDESlib (arXiv 2507.04775) | open-source GPU CKKS with bootstrapping | up to 74x over AVX OpenFHE for bootstrapping [pub, unverified] | consistent with the ~800-3500x one-thread CPU-to-GPU bootstrap ratio implied here (~26 s per N = 2^16 bootstrap on one thread [est from the measured 2^12 run] vs 7.5-31 ms) |

There are no published GPU numbers for the AKP FBT itself. Section 0's GPU figures carry the measured
FBT-to-bootstrap ratio onto GPU bootstrap times [est]. GPU kernels for the Hermite series may port better or worse
than bootstrapping, so the band is about x/÷2.

## 3. Cost of exact LUTs

### 3.1 Interpolation in BGV/BFV

* **Degree.** A function f on a b-bit domain D, embedded in Z_t (t prime > 2^b), is exactly the interpolation
  polynomial on D, of degree |D| − 1 = 2^b − 1.
  * This uses interpolation on D only. Interpolating on all of Z_t would need degree t − 1.
  * So t can be any NTT-friendly prime, for example 65537 with N = 2^15 for full packing: a 12-bit table costs
    the same in t = 65537 as in t ≈ 2^13.
* **Product count.** With k = 2^ceil(b/2) baby steps, Paterson-Stockmeyer needs:
  * ≈ 2·2^(b/2) ciphertext products: 33 for 8-bit, 131 for 12-bit (measured);
  * 2^b scalar products and adds;
  * depth ≈ b + 1: 10 for 8-bit, 14 for 12-bit (measured).
* **On a GPU** the scalars are elementwise, so a 12-bit table costs ~80-130 ms per 32768 slots (2.5-4.1 µs per slot)
  [est from Cheddar/Phantom per-op times]. That matches the FBT.
* **The catch is depth.** 14 levels per table means a fresh ciphertext per table, or a BGV bootstrap. Neither is
  cheap (section 1).

### 3.2 CKKS functional bootstrapping (AKP)

* **The algorithm.** Input integers sit in the coefficients of an RLWE ciphertext mod 2^K. Mod-raise and
  CoeffsToSlots put x/P into slots. exp(2πi x/P) removes the overflow. A trigonometric Hermite series with P
  coefficients is evaluated over its powers (≈ 2√P non-scalar products). SlotsToCoeffs and a modulus switch
  return an exact RLWE ciphertext mod 2^K'.
* **Measured cost in plain bootstraps:** 0.9x (4-bit), 3x (8-bit), 14x (12-bit; also 2x the ring for 128-bit
  security).
* **It is exact and refreshing.** The output decrypts exactly with failure probability < 2^-128 with
  SPARSE_ENCAPSULATED keys [pub: OpenFHE docs].
* **Two cheaper variants:**
  * multi-value bootstrapping shares everything up to the exp powers among several tables of the same input;
  * the "NoDecoding" variant leaves the result in CKKS slots for levelled work (products, rotation sums) before a
    single SlotsToCoeffs.

### 3.3 Digit decomposition, multi-input LUTs, softmax

* **Unary 12-bit tables (SiLU, exp).** Splitting into 2 x 6-bit or 3 x 4-bit digits does not make a non-separable
  f into digit tables.
  * One way is a tree: for each of the 64 values of the high digit, a table of the low digit (64 multi-value
    series on one 6-bit FBT front end), then a selection by a one-hot of the high digit (a second 6-bit FBT and
    64 products).
  * That is ≈ 2 x 6-bit FBTs + ~130 products: roughly 3.2 bootstraps against ~29 for the direct 12-bit table at
    N = 2^17.
  * It is this note's "opt" assumption [est, unmeasured]. 2025/1301 reports 47.5x at 16 bits for its large-LUT
    algorithms [pub], so a gain of this order is plausible.
* **Requantisation of wide integers is the real cost.**
  * pgw's linear outputs are 41-49-bit integers (fused2, K56).
  * Under HE every one must be rounded to 12 bits before the next product, a table, or a norm.
  * Rounding is digit-separable: remove the low digit by a mod-2^d table, subtract, divide exactly, and repeat.
    For a 32-bit grid that is ⌈20/4⌉ = 5 chained 4-bit FBTs (AKP's multi-precision sign is this chain [pub]).
  * fused2's 41-49-bit residual grid would need 8-10. A 32-bit grid is an assumption whose quality is unmeasured.
* **Two-input functions.** silu(g)·u, softmax normalisation and RoPE need no LUT. A product of two ciphertexts is
  one HMult in slots (exact for integers in discrete CKKS / BGV), followed by a requantisation. RoPE is a public
  linear map at a known position.
* **Softmax structure:**
  * the scores q·k are wide: 12 + 12 + 7 bits, so they need a requantisation;
  * exp is a 12-bit table;
  * the sum over the context is free (rotations or RLWE additions);
  * the reciprocal is a wide-input table: requantise and then a 12-bit table, one value per head;
  * the probabilities need another requantisation.
  * pgw's float softmax subtracts the row maximum. Under HE that is a tree of log2(ctx) = 10-12 comparisons, each
    a ~4-FBT sign chain. The model drops it: an HE-pinned reference with a fixed offset, unmeasured.
* **Norms.** RMSNorm needs a wide sum of squares (requantise first), a wide rsqrt table, and a per-token rescale
  and requantisation of the next linear's output. That is 3 wide + 1 table per norm, 2 norms per layer.
* **Per layer on the critical path:** 11 wide requantisations and 5 twelve-bit tables
  (`CHAIN_FULL` in the script).
* **pgw's per-row absmax quantisation is not reproducible.** It uses an adaptive bit count, and the max over
  18944 values is 15 comparison levels. The HE pipeline needs static or HE-computable scales. That is a **new
  pinned reference** (no retraining), and its quality is unmeasured.

## 4. Elements per token and GPU-seconds (`elements`, `amortised`)

Values that pass a non-linear stage per decoded token. "Wide" means a requantisation.

| model, context | wide requantisations | 12-bit tables | if every slot were full (prefill / many tokens): GPU-s per token | the same work as TFHE PBS (H100) |
|---|---|---|---|---|
| 7B, 1k | 3.6 M | 1.3 M | 2.3-17 | ~410 s |
| 7B, 4k | 8.5 M | 3.7 M | 5.6-43 | ~960 s |
| 14B, 1k / 4k | 7.0 / 18.8 M | 2.6 / 8.5 M | 4.5-32 / 13-96 | ~790 / 2100 s |
| 32B, 1k | 12.0 M | 4.4 M | 7.6-55 | ~1300 s |
| 32B, 4k | 27.7 M | 12.3 M | 18-140 | ~3200 s |

* These are the amortised lower bounds [est], reached only in prefill or batch work. For comparison, SiLU alone is
  0.53 M values per token at 7B.
* At decode each stage is one mostly empty ciphertext, so the per-token cost is the latency chain of section 6:
  17-98 GPU-s at 7B and 1k context, 42-240 at 32B.
* Users per GPU at 0.1 tok/s: ~0.1-0.6 at 7B.

## 5. Moving between masks and ciphertexts

### 5.1 Into HE: no trip, ~6-9 B per value offline

pgw's provider holds x̂ = x + r mod 2^K. The client has pre-sent c_r = (a, b = a·s + e + Δ·r mod Q), with
Δ = Q/2^K: an RLWE encryption of the one-time mask in AKP's power-of-two RLWE schemelet. The provider computes
(−a, Δ·x̂ − b), which decrypts to Δ·x − e mod Q: **Enc(x), exact**. It needs no client step and is ready for
`ConvertRLWEToCKKS` -> FBT.

* **Privacy:**
  * x̂ is uniform, as today;
  * c_r is an RLWE sample under the client's key;
  * r is used once.
* **Bytes:** a seeded c_r costs log2 Q bits per value. At Q ≈ 2^47-2^71 that is **6-9 B per value**, made offline,
  in the same class as pks-v3's 7 B per input value.
* **The BGV interpolation route** needs top-level ciphertexts instead: 54-73 B per value seeded.

### 5.2 Out of HE: impossible without a trip

* **The requirement.** To continue in pgw's masked domain, the provider needs z + r' in the clear, with r' known
  only to the client, from Enc(z).
* **A reusable gadget is a decryption key.** Apply it to Enc(z), then to a fresh Enc(0) made with the public key:
  the provider gets z + r' and r', hence z.
* **A single-use gadget is a one-time program for decryption.** In the plain model those need one-time-memory
  hardware (Goldwasser-Kalai-Rothblum, CRYPTO'08), which the brief excludes.
* **So every HE island ends with the client decrypting.** That is one trip, the same trip the masked design makes.
  An island saves trips only by spanning several client stages, which means running the linears in between on
  ciphertexts.

### 5.3 Linear layers on ciphertexts

* **Coefficient-encoded RLWE at the FBT's small modulus** (1-2 limbs): this is Cheetah-style. W is pre-NTT'd, and
  one product handles N weights.
  * About 2 modular multiplies per weight, plus trace-based repacking, ~log2(n_w) key switches per output
    ciphertext at 1-2 limbs.
  * At 7B: ~6.5 G weights x 8-16 B read per token, plus packing ≈ **30-100 ms per token** on an H100 [est]. 32B:
    90-220 ms.
* **CKKS slot-encoded (BSGS diagonals), the published approach:** Park et al. measure 419 ms per layer for the
  projections on one B200 at 8B [pub]. That is ~13 s per token at 7B, ~55 s at 32B [pub-derived].
* **Comparison with the sibling's "LWE-linear is nearly free at batch 1":**
  * LWE ciphertexts of dimension n ≈ 700-1000 make a linear an int8 GEMM with n + 1 columns: ~10-30 ms at 7B
    [est].
  * Packed RLWE coefficient linears are in the same range.
  * Both are small next to the non-linear chain (≥ 5 s per token). **Linears are not the obstacle in either
    design.** The obstacle is the sequential non-linear latency, and in the TFHE design also the PBS count.
* **Attention products** (q K^T and P V, both encrypted): 2 x H x ctx x head_dim slot products plus rotation sums.
  At 7B and 1k context that is 3.2-17.6 s per token (opt to mid) [est], growing linearly with the context. They
  parallelise across GPUs; the latency figures here assume one GPU.

## 6. Schedules (`schedules`, `required_for_target`)

Per token at T = 1 with fused2 trips; device and client work 0.5 ms per trip. HE latency is on one GPU, and
GPU-s counts the ciphertexts per stage.
* **opt:** 7.5 ms bootstrap, 4-bit digit chains, 6-bit-digit 12-bit tables;
* **mid:** the geometric-mean bootstrap (15 ms), the measured direct 12-bit table;
* **pess:** the 31 ms Cheddar-H100 bootstrap.

| model / ctx | schedule | trips | HE s (opt / mid) | GPU-s (opt / mid) | tok/s at 5 / 20 / 50 ms (opt) |
|---|---|---|---|---|---|
| 7B / 1k | S0 pgw fused2 | 56 | 0 | 0 | 3.25 / 0.87 / 0.35 |
| | S1 MLP island | 28 | 5.2 / 31 | 5.2 / 31 | 0.19 / 0.17 / 0.15 |
| | S2 attention island | 28 | 11.9 / 67 | 11.9 / 67 | 0.08 / 0.08 / 0.08 |
| | S3 full HE | 1 | 17 / 98 | 17 / 98 | 0.06 |
| 7B / 4k | S3 full HE | 1 | 27 / 151 | 40 / 231 | 0.04 |
| 14B / 1k | S0 / S1 / S3 | 96 / 48 / 1 | 0 / 8.9 / 32 | - | 1.89 / 0.51 / 0.21; S1 0.10; S3 0.03 |
| 32B / 1k | S0 / S1 / S3 | 128 / 64 / 1 | 0 / 11.8 / 42 (mid S3 242) | - | 1.42 / 0.38 / 0.16; S1 0.08; S3 0.02 |
| 32B / 4k | S3 full HE | 1 | 73 / 414 | 136 / 782 | 0.014 |

pgw references from the same trip model: parallel blocks (L + 1) give 7B 6.3 / 1.7 / 0.7 tok/s; fused2 with
speculation at T = 3 (upper) gives 9.7 / 2.6 / 1.1; parallel blocks with T = 3 give 18.8 / 5.1 / 2.1.

Bytes per token:
* **S3:** ~22-32 kB up (seeded RLWE of the embedding) and ~29 kB down (the last hidden state, LM head on the
  device) at 7B; 31-46 / 41 kB at 32B.
* **The encrypted KV on the GPU:** 0.46 MB per cached token at 7B and 2.1 MB at 32B, i.e. 1.9 / 8.6 GB per user at
  4k context.
* **One-time keys:** several GB.
* **Islands (S1, S2):** per entry, 6-9 B per value offline (Enc(r)); per exit, 8-16 B per value (a ciphertext to the
  client). For S1 at 7B that is ~(2I + d) x 9 B + (qkv + d) x 16 B ≈ 0.5 MB per layer per token, about 14 MB per
  token: in pgw's range (6.5-23 MB).
* **Bandwidth is not what kills HE islands. Latency is.**

**Gap and what closes it** (3 tok/s at 20 ms RTT):

| | 7B | 14B | 32B |
|---|---|---|---|
| S3 uniform speedup needed over "opt", 1k / 4k | 54x / 85x (1.7 / 1.9 orders) | 101x / 175x (2.0 / 2.2) | 135x / 234x (2.1 / 2.4) |
| equivalent N = 2^16 bootstrap / FBT time | 0.14 / 0.09 ms | 0.07 / 0.04 ms | 0.06 / 0.03 ms |
| S1 break-even (chain per layer vs one RTT) | 184 ms vs 20 ms: 9x (opt), ~56x (mid) | same | same |

* Against the mid case, add a factor ~6 (0.8 orders): **~2.5-3 orders at 7B**.
* **No single advance closes this.** It would take all three of:
  * **hardware:** a ≥ 50x faster bootstrap at N = 2^16. ASIC proposals (CraterLake-class, Cinnamon) are low-ms
    [pub, unverified], and Cerium already matches CraterLake on GPUs;
  * **algorithm:** wide requantisation in ≤ 1-2 FBT latencies instead of 5. That needs a high-precision exact
    discrete bootstrap (the 2025/1786 line) that rounds in one pass;
  * **model:** a reference whose layer has ≤ 3-4 sequential tables and no wide norms. That needs retraining.
* The prior survey reached the same order of magnitude for approximate CKKS FHE (`consumer-crypto-alternatives.md`
  section 2.3: 10-30x past the best GPU for 20 tok/s at 32B). Exactness adds roughly a further 2-10x.

## 7. Security, fidelity, integrity

* **Privacy:**
  * RLWE IND-CPA for every ciphertext.
  * The exact FBT decrypts exactly, so the CKKS IND-CPA^D concern of approximate CKKS does not apply, as long as
    decryption failure is negligible: < 2^-128 with SPARSE_ENCAPSULATED [pub: OpenFHE docs]. In island designs the
    client's behaviour then depends only on exact plaintexts.
  * SPARSE_ENCAPSULATED uses a Hamming-weight-32 bootstrapping key under a dense main key (BTH22). The sparse-key
    analysis should go to the external review if this is pursued.
  * UNIFORM_TERNARY costs 5 more levels.
* **Leakage:** none beyond pgw's: lengths and timing, unless padded. The mask-to-RLWE conversion leaks nothing:
  x̂ is uniform, and c_r is RLWE.
* **Fidelity:**
  * The LUTs are bit-exact (measured).
  * The pipeline needs an **HE-pinned integer reference**: static or HE-computable activation scales; a coarser
    residual grid (≤ 32 bits) to bound the digit chains; no max subtraction in softmax.
  * That is a new reference like fused2's, without retraining, and its quality is **unmeasured**. It is the first
    thing to check if this line is ever revived.
* **Integrity: lost.**
  * The GPU's HE evaluation cannot be checked by the client. A malicious provider can evaluate any function.
  * pgw's Freivalds checks still cover the masked linears of S1 and S2, but not the islands.
  * This violates a hard constraint of the brief. Verifiable FHE (SNARKs over RLWE arithmetic) adds orders of
    magnitude.

## 8. Reproduce

* **Environment.** Python 3.12 venv in the scratchpad, `pip install --no-cache-dir openfhe numpy` (wheel
  openfhe-1.6.1.0.24.4, ~100 MB installed; no CUDA). Run with `OMP_NUM_THREADS=1`.
* **Commands:**
  * `python research/packed_luts/bfv_ps_lut.py --bits {8,12} --scheme bgv --json ...`
  * `python research/packed_luts/fbt_ckks_lut.py --pin {16,256,4096} --pout ... --q {47,53} --bigq {47,53} --scale 0 --logn 12 --slots 4096 --json ...`
  * `--secure --params-only` prints the 128-bit-secure ring.
  * `python research/packed_luts/ckks_boot.py --logn 12`
  * `python research/packed_luts/op_microbench.py --scheme bgv --logn 15 --depth 10`
  * `python research/reviews/consumer_packed_luts_numbers.py`. It cross-checks against `results/*.json`;
    `results/numbers_out.json` is its output.
* **Confidence:**

  | item | confidence | why |
  |---|---|---|
  | exactness of the measured tables | high | every slot checked |
  | CPU per-value times | medium | loaded box, ±2x |
  | GPU FBT times | low-medium, x/÷2-3 | no GPU FBT is published; carried by the bootstrap ratio |
  | stage counts per layer | medium | design-level; a real implementation could fuse ±30 % |
  | attention products | medium-low | |
  | HE linear costs | low-medium | packing costs are not measured |

## 9. Citations

Read here [pub]:
* Alexandru, Kim, Polyakov. *General Functional Bootstrapping using CKKS.* CRYPTO 2025, ePrint 2024/1623
  (abstract). OpenFHE documentation `src/pke/examples/CKKS_FUNCTIONAL_BOOTSTRAPING.md` and
  `functional-bootstrapping-ckks.cpp` (v1.6.1; ported in `fbt_ckks_lut.py`).
* Dumezy, Alexandru, Polyakov, Clet, Chakraborty, Boudguiga. *Evaluating Larger Lookup Tables using CKKS.*
  ePrint 2025/1301 (abstract).
* Liu, Wang. *Amortized Functional Bootstrapping in less than 7 ms, with Õ(1) polynomial multiplications.*
  ASIACRYPT 2023, ePrint 2023/910 (abstract).
* Chung, Kim, Kim, Lee. *Amortized Large Look-up Table Evaluation with Multivariate Polynomials for HE.*
  ePrint 2024/274 (abstract).
* Ma, Huang, Wang, Wang. *Accelerating BGV Bootstrapping for Large p Using Null Polynomials over Z_{p^e}.*
  Eurocrypt 2024, ePrint 2024/115 (abstract).
* Ouyang et al. *CKKS Bootstrapping in less than 10 ms.* ePrint 2026/2119 (abstract).
* Cheddar: *A Swift FHE Library for CUDA GPUs*, arXiv 2407.13055v2, Tables 5 and 7.
* Park et al., arXiv 2601.18511 and Cerium (SOSP'26), as read in `consumer-crypto-alternatives.md`.

Seen only in search summaries [pub, unverified]:
* Lee, Min, Song, ePrint 2024/181;
* Bae, Cheon, Kim, Stehlé, ePrint 2024/767 (and the Eurocrypt'24 slides);
* Bae, Kim, Stehlé, Suvanto, ePrint 2024/1637;
* Choe, Kim, Stehlé, Suvanto, ePrint 2025/1786;
* Kim, Seo, Song, ePrint 2024/109;
* Kim, ePrint 2025/888;
* Li, ePrint 2026/1264;
* ePrint 2026/1847 (BGV thin bootstrapping);
* Fourier-extension FBT, ePrint 2026/367;
* FIDESlib, arXiv 2507.04775;
* Zama TFHE-rs H100 PBS rate (via `consumer-crypto-alternatives.md`).

From memory, not re-checked:
* Goldwasser, Kalai, Rothblum, *One-Time Programs*, CRYPTO 2008;
* Huang et al., *Cheetah*, USENIX Security 2022;
* Bossuat, Troncoso-Pastoriza, Hubaux, BTH22 (sparse-secret encapsulation, ePrint 2022/024).

Internal:
* `consumer-crypto-alternatives.md`
* `consumer-round-trips.md`
* `mask-cost-consumer.md`
* `src/pgw/hemask/lwe.py` (the pks-v3 MLWE coefficient layout over 2^64, the same power-of-two-modulus family as
  the FBT's RLWE input)
* `src/pgw/engine/fused2.py` (the per-row absmax and float64 norm that an HE pipeline cannot reproduce exactly)
