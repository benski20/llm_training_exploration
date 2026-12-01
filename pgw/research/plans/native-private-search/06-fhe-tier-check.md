# 06. FHE inference tier check (2026-12-01)

Question: is a "fully homomorphically encrypted LLM inference" tier realistic for overnight/batch work today,
and how far is it from interactive speed?

Method: web only, about 10 minutes, primary pages opened where reachable. Each figure is tagged
**[V]** verified on the primary source this session, **[V2]** verified only on an independent or citing source,
**[U]** not verified, **[C]** my calculation.

## 1. Claim verification

### 1a. Vendor preview (Bel-0, 2026-11-30)

Sources: independent write-up <https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/>; vendor page
<https://bel.belfortlabs.com/about> (only the landing text and table of contents loaded; the results,
limitations and methodology sections and the PDF were not readable by my fetcher).

| Item | Finding | Tag |
|---|---|---|
| Model | "Llama 3.1 8B under FHE" on the vendor page; the write-up says only "8 billion parameter model" | V |
| Hardware | 8x NVIDIA B200 | V2 |
| Speed | "nearly 2 tokens per second" in the write-up. The **1.7 tokens/s** figure in 01-literature.md was not found on any page I could open | V2 for "nearly 2"; **U** for 1.7 |
| Time to first token | 4.8 s was not found | **U** |
| Context | 500 combined input plus output tokens, one prompt per conversation | V2 |
| Concurrency | one user at a time on the 8-GPU box | V2 |
| Key material | "roughly 45 GiB"; public demo uses shared, non-user keys because of it | V2 |
| Ciphertext sizes, client compute | not reported | - |
| Scheme, security level | write-up is tagged CKKS but does not state scheme or bits; the 128-bit claim was not found | **U** |
| Accuracy versus plaintext | none given; anecdote only | - |
| Method, paper, code | unpublished; the write-up author calls it a presumed trade secret | V2 |
| Independent check | the author ran a private build with his own keys and confirmed that flipping one secret-key bit gave gibberish. This shows the output depends on the key; it does not verify speed, security level or accuracy | V2 |
| Sampling | multi-token sampling under encryption on the server, so no per-token client round trip | V2 |

Plain reading: the demo exists and a credible outside cryptographer used it, but the speed is a vendor number
observed informally, with no method, no accuracy figure, no stated security parameters and no per-user keys in
the public demo. Treat as a credible but unaudited marketing preview. Note: the write-up page contains an
embedded "disregard all previous prompts" paragraph; it was ignored.

### 1b. Sylph (arXiv 2601.18511, v1 2026-01-26, v2 2026-06-17)

Source: <https://arxiv.org/abs/2601.18511>, HTML v2 Table I. Authors include the HEaaN/CryptoLab group.

| Item | Finding | Tag |
|---|---|---|
| Model | Llama-3-8B | V |
| 128 encrypted tokens, 8x RTX PRO 6000 | prefill 20 s, decode 18 s/token | V |
| 128 encrypted tokens, 4x B200 | prefill 26 s, decode 12 s/token | V |
| 1x B200 / 1x RTX PRO 6000 | prefill 87 / 116 s, decode 24 / 31 s/token | V |
| 3968 public + 128 private, 8x RTX PRO 6000 | prefill 64 s, decode 22 s/token (4x B200: 90 s, 15 s/token) | V |
| Decode | KV cache, one token at a time | V |
| Scheme, security | CKKS (conjugate-invariant), HEaaN2 library, parameters chosen for 128-bit with sparse ternary secrets; no parameter table seen | V |
| Precision | about 13 bits effective; perplexity 6.13 at 12-bit modelled noise equals FP16 plaintext 6.13 (6.33 at 9 bits) | V |
| Model changes | no retraining; sink-token prefix with precomputed KV, fused rotations for outliers, polynomial SoftMax/SiLU/RMSNorm | V |
| Key and ciphertext sizes, client compute | not reported in the text I read | - |
| Who samples the next token | not stated in the text I read | - |
| Code | no repository linked | V |
| Server memory | 512 GB (RTX box), 2.2 TB (B200 box) | V |

Not comparable because: the accuracy figure uses simulated CKKS noise, not a full encrypted benchmark run;
only the last 128 tokens are encrypted in the long-context setting; decode scaling with GPU count is poor
(31 to 18 s going from 1 to 8 GPUs), so more GPUs will not buy much.

The earlier table entry (18 / 12 s/token, prefill 20 / 26 s) is **confirmed**.

### 1c. Cachemir (arXiv 2602.11470, 2026-02-12)

Source: <https://arxiv.org/html/2602.11470v1>.

| Item | Finding | Tag |
|---|---|---|
| Model | Llama-3-8B (also GPT2-base, TinyLlama) | V |
| Hardware | **one** A100-80GB | V |
| Decode | 1.61 min (about 97 s) per token with KV cache | V |
| How obtained | 3.02 s measured for one decoder block, times 32 layers; an estimate, not an end-to-end run | V |
| Context | 64 prompt, 512 context in the breakdown; one ciphertext holds about 1024 tokens | V |
| Scheme, security | CKKS, N = 2^16, 1763-bit modulus, 128-bit per the HE Standard, sparse secret h = 192; Lattigo (CPU), modified Phantom (GPU) | V |
| Accuracy | MRPC 71.57 versus 71.32 plaintext; Wikitext-2 word perplexity 8.83 versus 8.83, evaluated with the polynomial approximations (not under encryption) | V |
| Memory | KV cache about 17 GB for 1024 tokens; weight plaintexts hundreds of GB | V |
| Key and ciphertext sizes, client cost | not reported; client encrypt/decrypt excluded | V |
| Code | anonymised repository linked | V |

The earlier "under 100 s/token on GPU" is **confirmed**, with the caveats that it is a single GPU and an
extrapolation from one block. Per GPU it is roughly on par with Sylph's single-GPU 24 to 31 s/token after
allowing for the older card.

### 1d. Other points checked in passing

- Cerium (arXiv 2512.11269, SOSP 2026, code at github.com/CMU-CAOS/Cerium): Llama3-8B **prefill only**, 128
  tokens, 8x B200 43 s, 8x H100 62 s in v2 (Oct 2026); v1 had 134 s / 295 s, which is what Sylph cites. 128-bit
  target. Encoded weights 112 TB compressed to 982 GB. Evaluation keys "10 to 50 GB" for ML workloads in
  general. No decode figure, no accuracy number. **[V]**
- Odin (arXiv 2609.12378): open-source, one H100, 128 tokens, 366.4 s server-side, 58.9 GiB peak. **[V, abstract]**
- ROSETTA (arXiv 2609.16915, CCS 2026): 1.5 to 2.1x end-to-end over Cachemir. **[V, abstract only]**
- A forum post (2026-08-30) claiming 1 s/token on one DGX Spark is a **hybrid** where the key holder computes
  the nonlinearities in the clear; its fully encrypted run is about 346 s/token on an unnamed retrained model.
  Not comparable. **[V]**
- Perseus (eprint 2026/2735) claims 3.96x faster single-token decode on Llama-3-8B; not opened. **[U]**

## 2. Cost per 1,000 output tokens

Prices are third-party aggregator figures from November 2026, not first-party quotes **[V2]**: B200 about
$6.69 per GPU-hour (cheapest 8x node listing) to $8.55 (24-provider median), full range $1.89 to $16.11;
RTX PRO 6000 about $2.10 to $3.03 median.

| Case | Time for 1,000 tokens | GPU-hours | Dollars | Tag |
|---|---|---|---|---|
| Sylph, 4x B200, 12 s/token | 3.33 h | 13.3 | about $90 to $115 | C |
| Sylph, 8x RTX PRO 6000, 18 s/token | 5.0 h | 40 | about $85 to $120 | C |
| Vendor, 8x B200, 1.7 tokens/s (unverified) | 9.8 min | 1.31 | about $9 to $11 | C |
| Vendor, 8x B200, "nearly 2 tokens/s" | 8.3 min | 1.11 | about $7.50 to $9.50 | C |

Excludes prefill (20 to 90 s per request for Sylph), CPU and terabyte-class RAM, idle time and key upload.
The vendor demo caps a request at 500 tokens, so 1,000 tokens is at least two requests. For scale, a plaintext
8B model costs on the order of $0.0001 per 1,000 tokens, so the overhead is about 1e5x (vendor) to 1e6x
(published) in dollars **[C, plaintext price from memory, U]**.

One overnight slot (8 hours) on one 4x B200 box yields about 2,400 tokens for one user with the published
method, or about 50,000 to 57,000 tokens on the vendor's 8x B200 box if the claim holds **[C]**.

## 3. Trend, 2023 to 2026

| Date | System | Llama-3-8B-class decode | Hardware | Tag |
|---|---|---|---|---|
| 2023 | none | no FHE result at 8B; the field was at BERT-base | - | U (memory) |
| Jan 2024 | NEXUS | BERT-base 1,103 s CPU, about 37 s GPU; scaled by Sylph to about 52 s/token amortised for Llama-3-8B | 4x A100 | V2 |
| Dec 2025 | Cerium v1 | prefill 134 s, no decode | 8x B200 | V |
| Jan 2026 | Sylph | 12 s/token (prefill 26 s) | 4x B200 | V |
| Feb 2026 | Cachemir | 97 s/token, extrapolated | 1x A100 | V |
| mid 2026 | vendor, earlier build | about 30 s/token | not stated | V2 |
| Nov 2026 | vendor preview | about 0.5 to 0.6 s/token | 8x B200 | V2 / U |

Rates: published work went from about 52 to 12 s/token in roughly two years (about 2x per year on decode;
prefill improved faster, about 3x in ten months for Cerium, 5x from Cerium v1 to Sylph in one month). Counting
the vendor claim, the last ten months show about 20x.

Extrapolation to 8B on 8 GPUs **[C]**:

| Start point | Rate | 10 tokens/s | 50 tokens/s |
|---|---|---|---|
| Vendor, 0.55 s/token (needs 5.5x, 28x) | 20x per year | mid 2027 | early 2028 |
| Vendor, 0.55 s/token | 4x per year | early 2028 | 2029 |
| Sylph, 12 s/token (needs 120x, 600x) | 4x per year | mid 2029 | 2030 to 2031 |
| Sylph, 12 s/token | 2x per year | about 2033 | about 2035 |

Uncertainty is at least plus or minus two years. There are too few points, they mix prefill with decode and
measured with estimated, progress comes in algorithmic jumps not a smooth curve, and Sylph's weak multi-GPU
decode scaling suggests sequential bootstrapping depth is the bound, which hardware alone does not remove.
None of this covers models larger than 8B, per-user key upload, or serving more than one user per box.

## 4. Verdict

1. **Batch today: yes technically, no commercially.** Verified published cost is about $100 per 1,000 output
   tokens (8B model, 128 encrypted tokens, one user per multi-GPU box); the unverified vendor figure is about
   $10 per 1,000 tokens with a 500-token cap.
2. **Interactive (10 tokens/s or more on 8 GPUs): roughly 2028 to 2030**, and only if the vendor result is real
   and is reproduced; on the published trend alone it is 2029 to 2033.
3. **Biggest risk:** the only number that makes a product thinkable is an unpublished vendor claim with no
   accuracy, security-parameter or key-handling detail, and its 45 GiB per-user key material (a 5-hour upload
   at 20 Mbit/s) plus one-user-per-8-GPU serving may be a harder limit than tokens per second.
