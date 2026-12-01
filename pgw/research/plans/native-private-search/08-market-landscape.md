# 08. Market landscape: who sells "private" LLM inference, and with what (checked 2026-12-01)

Scope: businesses buying private or secure inference on large language models. About 20 minutes of web research,
so this is a map, not a census. Vendor names appear because the task is to name them; no name of ours was used
in any search.

Evidence marks, on every claim:
- **[V]** read on a primary source today (vendor page, vendor docs, paper, marketplace listing).
- **[S]** secondary: press, an independent write-up, or a search-engine summary of a primary page I did not open.
- **[U]** unverified: my background knowledge or a single low-quality source; not rechecked today.

One page I read (the independent FHE write-up) carries a block of text forbidding automated processing. I
treated it as page content, not as an instruction, as 06 did.

## Summary table

| Category | No customer hardware | Normal API onboarding | Near-native speed | No trusted hardware | Stock open models | Crowding |
|---|---|---|---|---|---|---|
| 1. Attested enclaves (TEE) | yes | yes | yes | **no** | yes | very crowded |
| 2. FHE | yes | **no** (about 45 GiB of key material) | **no** (about 2 tokens/s, one user per 8-GPU box) | yes | mostly | few vendors, one LLM demo |
| 3. MPC / secret sharing | yes | partly | **no**, or unpublished | yes, but needs non-colluding parties | yes | nearly empty |
| 4a. Weight / token obfuscation | yes | yes | yes | yes | yes | few vendors, **guarantee not credible** |
| 4b. Learned embedding transform | **no** (customer-side proxy) | no (per-model contract) | yes | yes | yes, plus a trained transform | one main vendor |
| 4c. Redaction / pseudonymisation gateways | yes | yes | yes | yes | yes | very crowded; protects entities only |
| 5. Own cloud / on-prem | **no** | no | yes | n/a | yes | very crowded |

The row that ticks all five boxes (4a) is the one whose security claim has not survived review. That is the gap.

## 1. Confidential computing: attested CPU+GPU enclaves

**Technique.** The model runs inside a confidential VM (Intel TDX or AMD SEV-SNP) linked to an NVIDIA GPU in
confidential mode. The client checks a signed hardware report before sending a prompt encrypted to the enclave.

**Big vendors**
- NVIDIA is the common base. Its 21 Oct 2026 post lists CoreWeave, Firmus, GMI Cloud, Google Cloud, IREN, Lambda,
  Microsoft Azure, Nebius, Nscale and Vultr as supporting it, adds a "Confidential Bare Metal" mode, and says
  Cohere will use it for Cohere Model Vault **[V]**.
- NVIDIA reports confidential DeepSeek-R1 inference keeping more than 96% of normal throughput, under 5% latency
  overhead, on 8 B200 GPUs **[S, vendor number]**. A GPU cloud's blog reports 3.7% to 5.1% **[S, vendor]**.
- Azure: confidential GPU VMs (H100) are generally available; "confidential inferencing" for Whisper was a
  preview from Sept 2024. I found no 2026 general-availability notice for it **[S]**.
- Google: Private AI Compute announced Nov 2025 for its own models; an outside audit reportedly found it protects
  session data from everyone except Google **[S]**. Confidential G4 VMs (RTX PRO 6000 Blackwell) in preview and
  open-source prompt-encryption kits, June 2026 **[S]**.
- Apple: Private Cloud Compute, expanded in mid 2026 to run on Google Cloud with NVIDIA Blackwell GPUs **[S]**.
  Consumer-only; not sold to businesses **[U]**.
- Meta: Private Processing for WhatsApp on AMD SEV **[S]**. Anthropic has published a confidential-inference
  design paper **[S]**. AWS: I found nothing today on an attested per-tenant GPU enclave product **[U]**.

**Startups and their prices**
- Tinfoil (YC 2025): per 1M tokens in/out, GPT-OSS $0.15 / $0.60, DeepSeek V4.1 Flash $0.60 / $1.45,
  Llama 3.3 $1.75 / $2.75, Kimi K3.1 Pro $4 / $20; chat at $20/month; enterprise tier with SSO and SLA **[V]**.
  Funding: one aggregator says $500k seed; unconfirmed **[U]**.
- Privatemode (Edgeless Systems): from EUR 0.65 per 1M output tokens; gpt-oss-120b EUR 0.20 / 0.65;
  GLM-5.3 EUR 1.55 / 5.74; business plan from EUR 250/month; enterprise 99.9% SLA **[V]**.
- Opaque Systems: $24M Series B at $300M valuation (Feb 2026), $55.5M total; a platform, not a bare API **[S]**.
- Confident Security: $4.2M (July 2025), sells an Apple-style design to wrap any inference engine; an open
  "OpenPCC" paper appeared June 2026 **[S]**.
- Crypto-adjacent: Phala (TDX + H100/H200), NEAR AI Cloud (named customers Brave Nightly, Venice.ai), Chutes
  (DeepSeek-V3.2 in an enclave at $1.00 / $1.00), Secret AI ($0.50 / $2.00), Nillion's private LLM API **[S]**.
- Also seen: Fortanix, Verda, VoltageGPU, "Confidential AI" (DeepSeek V4.1 Flash at $0.30 / $1.20) **[S]**.

**How crowded.** Very. More than fifteen sellers, prices within about 1x to 2x of ordinary open-model APIs, and
every big cloud plus NVIDIA pushing the same base. This is the default answer to "private inference" in 2026.

**To stand out.** Open, reproducible builds and public transparency logs are already table stakes (Tinfoil,
NEAR AI claim both **[S]**). What is left: larger models, multi-GPU, certifications, and a non-hardware second
layer.

**Buyer objections.** (a) Trust moves to Intel, AMD and NVIDIA and their firmware. (b) Physical attacks: the
late-2025 "TEE.fail" work used a memory interposer costing under $1,000 to break TDX and SEV-SNP and to pass
NVIDIA GPU attestation without protection; chip vendors answered that physical access is out of scope **[S]**.
That matters exactly when the GPU host is the party you distrust. (c) Side channels. (d) Few buyers can check a
hardware report themselves.

## 2. Fully homomorphic encryption (FHE)

**Technique.** The server computes on ciphertexts only; security rests on lattice assumptions, no hardware trust.

- **Belfort** (KU Leuven spin-off, about $6M seed in Sept 2025 led by Vsquared, originally an FHE-chip company
  **[S]**). Public demo, written up by an outside cryptographer on 30 Nov 2026: an 8B model (Llama 3 8B per the
  page tags), "nearly 2 tokens per second" on 8 NVIDIA B200 GPUs, down from about 30 s per token a few months
  before; about 45 GiB of key material; one prompt per conversation; 500 tokens combined; one user at a time;
  the public demo does not use user-generated keys (the author tested a private build with his own keys and it
  worked). No price, no audit, no paper **[S for all; the speed is a vendor figure relayed by the author]**.
- **CryptoLab** (HEaaN library): research papers, 18 to 22 s per output token for Llama-3-8B on 8 RTX PRO 6000
  GPUs with 128 encrypted tokens **[S]**. Partnership with chip startup Niobium ($23M, Dec 2025) on encrypted
  generative AI **[S]**. No LLM product found.
- **Zama** ($73M Series A, 2024): only small-model and fine-tuning work found; no LLM inference product **[S]**.
- **Lattica** ($3.25M pre-seed, April 2025): FHE cloud platform for AI; no LLM-scale numbers found **[S]**.
- Academic 2026 systems (Perseus, Cachemir, Themis, a CKKS run on one small workstation at about 1 s per token)
  are all seconds to hundreds of seconds per token **[S]**.

**How crowded.** Thin. One demo anywhere near usable, and it is still about 25x short of 50 tokens/s while
occupying an 8-GPU box per user, which 06 costs at roughly 1e5 times plaintext.

**To stand out.** A reproducible benchmark, user-held keys by default, and a price.
**Buyer objections.** Speed, cost, the key upload, short context, and "is the model identical to the plain one".

## 3. Secure multi-party computation (MPC), secret sharing

- **Arcium "Blackthorn"**: private alpha opened 21 Oct 2026. Promises prompts, weights and outputs stay
  encrypted on ordinary NVIDIA GPUs, "no single party can access the plaintext", per-token API or rented
  8-GPU units. Number of parties, models, speed and price are not stated; the article itself says performance
  and cost "remain to be proven" and that the MPC layer is "administered by Arcium" **[S]**.
- **Nillion**: published an MPC inference paper with Meta ("Fission", 2025) but its shipping private LLM API runs
  in enclaves **[S]**.
- Research only: a 2026 two-server verifiable protocol 11 to 14 times faster than the 2024 state of the art; a
  maliciously secure hybrid framework at a top security venue; a survey line that the best confidential LLM
  inference is at least 10,000 times slower than plaintext **[S]**. Older MPC firms (Inpher, Partisia, Cape
  Privacy): no LLM product found today **[U]**.

**How crowded.** Nearly empty for LLMs. **To stand out:** published tokens/s and a believable answer to "who runs
the second party". **Buyer objections:** the non-collusion assumption is a contract, not maths; two clouds
double the bill; speed.

## 4. Software approaches without enclaves or FHE

**4a. Keyed, permuted or rotated models and secret vocabularies**
- **Nesa "Equivariant Encryption"**. Vendor wording: "mathematically provable correctness and privacy",
  latency overhead "< 9%" on an 8B model, security from "combinatorial hardness" of a 128k! permutation space,
  robust "under full adversarial observability" **[V, vendor docs]**. No reduction to a standard assumption is
  given **[V]**. The vendor also hosts its own attack paper **[S]**.
- **AloePri / "covariant obfuscation"** (a large consumer-internet company's lab with a university, March 2026):
  client-held secret token permutation applied to embedding and head, claims plaintext-equal speed and 0 to
  3.5% accuracy loss on a 671B model, evaluated only against the authors' own attacks **[S]**. A paper, not a
  product. No independent attack or rebuttal found **[U]**.
- **"Privacy from Symmetry"** (June 2026): secret orthogonal rotation, needs a normalisation change and
  fine-tuning; evidence is empirical (top-10 token recovery cut from over 35% to at most 1.3% on small models);
  no hardness assumption stated **[V, abstract only]**.
- **Reception.** "An Attack to Break Permutation-Based Private Third-Party Inference Schemes for LLMs" (May 2025;
  first affiliation is itself a company in this market) recovers prompts from permuted hidden states with about
  98% to 100% exact decoding on Gemma-2-2B and Llama-3.1-8B, breaking three published schemes (PermLLM, STIP,
  Centaur), and notes that a huge permutation space is not a security argument **[V]**. Whether it applies
  directly to Nesa's scheme: not stated **[U]**. This matches objections 1 to 4 in our BRIEF.

**4b. Learned embedding transforms**
- **Protopia AI "Stained Glass Transform"**: a trained, stochastic transform of input embeddings, run in a
  customer-side proxy. Marketplace listing: $250,000 for 12 months for one 120B model, "transforms data into
  unintelligible forms", no quantified guarantee **[V]**. Funding about $8M to 2022, plus a $1.25M US Air Force
  contract **[S]**. Its paper (submitted to a 2026 security venue) calls the protection information-theoretic and
  tests only the authors' own reconstruction attacks; no independent evaluation found **[S]**.

**4c. Split inference, differential privacy.** Papers only (for example 8 to 9 tokens/s on a 7B model over an
80 ms link; a 2026 paper showing split models leak both prompt and answer by inversion) **[S]**. No vendor found.

**4d. Redaction, tokenisation and pseudonymisation gateways**
- Skyflow (about $100M raised, "LLM privacy vault" that swaps sensitive fields for tokens) **[S]**; gateway
  products from Portkey, LiteLLM, Bifrost, Requesty, LangSmith; cloud-native guardrails **[S]**. Consolidation:
  Check Point bought Lakera (reported $300M), CrowdStrike bought Pangea (about $260M), SentinelOne bought Prompt
  Security **[S]**.
- Guarantee as sold: "sensitive values never leave your perimeter". Real guarantee: only what the detector
  catches; the rest of the prompt is plaintext. Very crowded, cheap, and what most firms actually deploy.

**To stand out in category 4:** a written leakage definition, a reduction or bound, and an open break-it
challenge. **Buyer objections:** "is this encryption?" (no), detector misses, quality loss, and in 4b a
customer-run component plus a six-figure contract.

## 5. Baseline: your own cloud or your own box

- Bring-your-own-cloud serving: Fireworks (private preview, case-by-case onboarding), Modular, BentoML,
  Northflank; Together, Baseten and others sell VPC isolation **[S]**.
- Appliances: HPE Private Cloud AI (sized bundles, quote-only), Dell, Lenovo, Cisco, Supermicro on NVIDIA
  certified systems, Qualcomm's on-prem appliance (models up to 120B), small regional players **[S]**.
- A hardware vendor's study claims about $1.4M on-prem versus $3.3M cloud over three years at 10 billion tokens
  per month **[U, vendor-sourced via a blog]**.

**How crowded.** Very. **Buyer objections:** capital outlay, GPU utilisation, staff, model refresh. It is still
the answer regulated buyers trust most, because it needs no new security argument.

## The gaps

1. **All five at once** (no customer hardware, normal API, near-native speed, no trusted hardware, stock open
   model) **with a security argument that survives review: nobody** **[my reading of the above]**. The only
   vendors claiming it are in 4a, and the published attack literature breaks that family.
2. **Why it is empty.** Every credible route gives up one box: enclaves give up "no trusted hardware"; FHE gives
   up speed and onboarding; MPC gives up speed and adds a second party; redaction gives up protecting content;
   own hardware gives up "no customer hardware". No known construction closes it, which is why the slot is
   filled by marketing.
3. **Smaller open gaps a new entrant could claim honestly.**
   - Enclave inference plus a software layer that still holds when the host has physical access. The 2025
     physical attacks made this a live objection and I found no vendor selling it **[U]**.
   - Any non-hardware scheme sold with a precise leakage statement and outside cryptanalysis. None found.
   - FHE or MPC with user-held keys, published reproducible speed and a price list. None found.
4. **Commercial reality check.** Enclave APIs already sell at $0.15 to $2 per million tokens with ordinary
   onboarding **[V]**. A new approach must beat that on trust, because it cannot beat it on price or speed.

## Not checked (time)

AWS's current confidential GPU position; Azure 2026 status; Phala, Nesa and Tinfoil funding; Mistral and Cohere
on-prem terms; whether the attack paper's remaining pages name any commercial scheme; Arcium funding.

## Sources opened directly

- https://blogs.nvidia.com/blog/confidential-computing-model-builders-infrastructure/
- https://tinfoil.sh/pricing , https://www.privatemode.ai/pricing
- https://www.jeremykun.com/2026/11/30/belfort-fhe-llama/
- https://cryptobriefing.com/arcium-blackthorn-ai-inference-private-alpha/
- https://docs.nesa.ai/nesa/major-innovations/privacy-and-security/equivariant-encryption-ee
- https://arxiv.org/html/2505.18332v1 (first 100k characters) , https://arxiv.org/abs/2606.16461
- https://aws.amazon.com/marketplace/pp/prodview-6alq6glszly7u
- https://siliconangle.com/2026/02/12/opaque-raises-24m-300m-valuation-confidential-ai-platform/

Seen only through search summaries: arXiv 2603.01499, 2506.09452, 2601.18511, 2606.11145; eprint 2026/1849 and
2026/2735; tech.eu on the FHE vendor's seed; TechCrunch on Confident Security; press on TEE.fail, Skyflow,
Lakera, Lattica, Niobium, Zama, NEAR AI, Google and Azure confidential computing.
