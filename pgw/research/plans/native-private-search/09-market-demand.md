# 09 - Market demand: what buyers require before sending sensitive data to a hosted LLM, and whether a software-only "strong but unproven" privacy tier would sell

Research date: 2026-12-01. Web search, about 20 minutes. No project, company or person name of ours was used in any query.

Evidence labels used on every claim:

- **[P]** verified this session on the primary source (page or PDF opened and read).
- **[S]** secondary: press coverage, law-firm summary, vendor-commissioned survey report, or a search-result snippet of a primary source that I did not open.
- **[U]** unverified: recalled from background knowledge or inferred; not checked this session.

Pages that refused the fetch (HHS, the Fortanix coverage, EUR-Lex) are marked [S] even where the underlying document is primary.

## Bottom line

1. Privacy and data security is the most consistently cited brake on enterprise LLM use (roughly 50-73% of respondents depending on the question), but the 2024-2026 evidence shows buyers resolving it mostly with **contract plus deployment location** (zero retention, no training, own cloud tenancy, on-premises), not with cryptography.
2. Security reviewers work from a checklist of **certifications and contractual terms**. No framework found requires a cryptographic proof. The one regulation that names "data in use" (EU DORA technical standards) explicitly allows a fallback of "equivalent measures", which is the opening for a non-hardware product.
3. Regulators already recognise **non-proof, risk-reducing techniques** (pseudonymisation under GDPR, tokenisation under PCI DSS, expert-determined de-identification under HIPAA). In all three the technique reduces obligations or risk but never earns the label "anonymous" or "encrypted", and two of them set a bar ("not computationally feasible", "very small risk") that a measured attack cost could be argued against.
4. A software-only tier **would plausibly sell as a risk-reduction layer on top of the standard checklist**, not as a replacement for it, and not to the buyers who are forced to on-premises or attested hardware. The largest risk is wording: published attacks have broken permutation-style obfuscation of LLM hidden states, and regulators have acted against "encryption" and "anonymous" overclaims.
5. No source found gives a measured willingness-to-pay premium for privacy. This is a gap, not a negative finding.

## 1. Why regulated enterprises avoid or restrict hosted LLM APIs

- 27% of organisations had banned generative AI at least temporarily; 63% limited what data can be entered; 61% limited which tools; 48% of respondents admitted entering non-public company information. Cisco 2024 Data Privacy Benchmark, 2,600 privacy and security professionals, 12 geographies, released 25 Jan 2024. **[P]**
- Same study: 98% said external privacy certifications are an important factor in buying decisions; 91% believe data would be inherently safer stored in their own country or region. **[P]**
- Top concerns in that study: threat to legal and intellectual property rights (69%), disclosure to the public or competitors (68%). **[P]**
- Deloitte State of AI in the Enterprise 2026: data privacy and security is the top AI risk concern at 73%, ahead of legal/IP/regulatory compliance at 50%. **[S]** (search summary, report not opened)
- Vendor-commissioned survey of 300 AI leaders in regulated industries (2026 fieldwork): 59% delayed an AI project in the past year over data security or privacy; 41% blocked a deployment outright; hybrid environments expected to be the main inference location over the next 24 months. **[S]** (commissioned by a security vendor; page refused fetch)
- Vendor survey of 750 IT/security/AI leaders (2026): 86.9% delayed AI deployments because data security and governance were not ready. **[S]** (vendor survey, incentive to overstate)
- Another 2026 survey (300 IT/data executives): security and privacy concerns cited by 50%, tied with fragmented systems, behind data quality (59%). **[S]** So privacy is not always the single top barrier.
- Legal sector: ABA Formal Opinion 512 (July 2024) centres on client confidentiality and says informed client consent is generally needed before client information goes into self-learning generative AI tools; boilerplate engagement-letter consent is not adequate. **[S]** A 2025 legal technology survey of about 600 firms had over 80% naming confidentiality/misuse and accuracy as the biggest concerns (combined category). **[S]**
- Government: the US FedRAMP programme published criteria on 18 Aug 2025 to fast-track authorisation of conversational AI cloud services, i.e. federal buyers gate on authorisation status, not on a privacy technology. **[S]**
- What they use instead: the pattern described across sources is hybrid, with commercial APIs for low-sensitivity work and self-hosted or private-tenancy models for regulated data; zero-data-retention addenda and no-training commitments are standard vendor offerings. **[S]** I found **no credible survey giving the percentage split** between on-premises, own-cloud-account and zero-retention API. **[U]** on any specific share.
- Defence / US DoD impact levels: nothing retrieved. **[U]**

## 2. What security reviewers accept as sufficient

**Checklist items.** Public AI vendor questionnaires add model-layer questions to the standard security questionnaires: training on customer data, prompt retention, sub-processor disclosure, autonomous-action limits. A cloud-security industry body recommends assessing data handling in both training and inference and writing LLM-specific clauses into contracts. **[S]** (mostly vendor templates). The recurring accepted set is SOC 2 Type II, ISO 27001, HIPAA business associate agreement, FedRAMP for US government, zero data retention, no training on customer data, customer-managed keys, regional data residency. **[S]/[U]** (composite; no single authoritative list found). Cisco's 98% figure on external certifications supports the weight of certificates. **[P]**

**The US consumer-protection regulator treats privacy statements as enforceable promises.** FTC blog, 9 Jan 2024, addressed to "model-as-a-service" companies: commitments bind regardless of where made, including marketing material. **[S]** (law-firm summaries; FTC page not opened)

**"Encryption in use" in regulation.**

- EU DORA regulatory technical standards (Commission Delegated Regulation 2024/1774), Article 6(2): the encryption policy must cover "the encryption of data at rest and in transit" and "the encryption of data in use, where necessary"; where encryption of data in use is not possible, financial entities "shall process data in use in a separated and protected environment" or "take equivalent measures to ensure the confidentiality, integrity, authenticity, and availability of data". **[S]** (quoted from a legal-text mirror; EUR-Lex returned an empty page, so not confirmed on the Official Journal)
- An industry consortium/analyst survey (600+ IT leaders, 15 industries, released 3 Dec 2025): 77% say DORA's data-in-use requirement makes them more likely to consider confidential computing; 75% adopting (57% piloting, 18% production); production rates of 37% financial services, 29% healthcare, 21% government. Barriers: attestation validation 84%, "niche technology" perception 77%, skills gap 75%. **[P]** (press release read; commissioned by a body that promotes the technology)
- Analyst prediction (Oct 2025): by 2029 more than 75% of operations processed in untrusted infrastructure will be secured in use by confidential computing. **[S]**

Reading: the only regulation found that names data in use is technology-neutral and has an explicit "equivalent measures" fallback. Market interpretation, however, maps it to trusted hardware. **[U]** (my inference)

**Do regulators recognise techniques other than trusted hardware and homomorphic encryption?**

- UK ICO privacy-enhancing technologies guidance (June 2023) names differential privacy, synthetic data, homomorphic encryption, zero-knowledge proofs, trusted execution environments, secure multiparty computation, private set intersection and federated learning. It says "You should not regard PETs as a silver bullet" and warns some "may not be sufficiently mature". Secret sharing is not named on the compliance page (it sits inside multiparty computation); obfuscation is not named at all. **[P]**
- So: multiparty computation is recognised; **model or data obfuscation has no regulatory category** other than, by analogy, pseudonymisation. **[U]** (inference)

**Pseudonymisation and tokenisation in the three regimes.**

- GDPR: EDPB Guidelines 01/2025 on pseudonymisation were published as a **consultation draft** (consultation 17 Jan to 14 Mar 2025). **[P]** The EDPB summary states pseudonymised data "is still personal data", also "when another party keeps the additional information", and that pseudonymisation reduces security risk, helps meet data protection by design and by default, may help ensure security, and can make legitimate interest easier to rely on. Reconnection needs "a lookup table or a secret key". **[P]** Whether a final version has been adopted: **[U]**.
- EU Court of Justice, EDPS v SRB (C-413/23 P, 4 Sep 2025): commentators agree the court rejected the view that pseudonymised data is personal data "in all cases and for every person"; identifiability can depend on the recipient's means. Summaries conflict on details. **[S]** This helps a product whose provider-side view is obfuscated and whose key stays with the customer, but it is not a safe harbour.
- PCI DSS: Tokenization Guidelines information supplement (Aug 2011). To be out of scope, "Recovery of the PAN value associated with a token must not be computationally feasible through knowledge of only the token, multiple tokens, or other token-to-PAN combinations" and "PAN cannot be retrieved even if the token and the systems it resides on are compromised". **[P]** The supplement is advisory and does not replace the standard. **[S]**
- HIPAA: two de-identification routes, Safe Harbor (remove listed identifiers) and Expert Determination (a qualified expert determines the risk of re-identification is "very small" and documents the method); HHS guidance sets no numeric threshold. **[U]** for the exact wording (HHS pages refused fetch; recalled from the rule), **[S]** for the two-route structure.

Pattern across all three: a computational-infeasibility or small-risk standard, documented method, key or mapping held separately, and the output keeps a lesser label (pseudonymised, tokenised, de-identified), never "encrypted" or "anonymous".

## 3. Speed and price sensitivity

- Interactive expectations are rules of thumb, not survey results: time to first token about 1 second or less; output of about 20 tokens per second already outpaces reading; smooth token cadence matters as much as average speed. **[S]** (practitioner guides; no enterprise survey found)
- The incumbent benchmark any privacy tier is measured against: confidential GPU inference overhead is small. Academic benchmarks report under 5-9% average throughput overhead on current confidential GPUs, near zero for large models, time-to-first-token up about 19% for a small model; another reports 4-8%; one outlier setup reports 11-38%. **[S]** (paper abstracts via search)
- Zero-knowledge-proof approaches to LLM inference remain "thousands of times slower" than plain inference per a 2026 paper. **[S]**
- **Willingness to pay a premium for privacy: no figure found.** One analyst note argues the "trust premium" matters less than the conversion effect (deals that would otherwise not close), but gives no percentage. **[S]** Cloud price premium for confidential instances: not retrieved. **[U]**

Implication: a software-only tier cannot justify a large slowdown or markup, because hardware-based confidentiality costs single-digit percent. Its selling points must be something hardware lacks: no dependence on specific chips or cloud regions, no attestation plumbing (the 84% barrier above), protection against the hardware vendor or side channels, availability on any model host.

## 4. Market size estimates (all publisher headline figures, definitions differ widely)

| Segment | Estimate | Source type | Label |
|---|---|---|---|
| Confidential computing, 2025 | USD 5.6bn, to 16.1bn by 2032 (16% CAGR) | market-research publisher | [S] |
| Confidential computing, 2025 | USD 10.5bn, to 120.9bn by 2034 (31%) | market-research publisher | [S] |
| Confidential computing, 2025 | USD 24.2bn, to 463.9bn by 2034 (35%) | market-research publisher | [S] |
| Confidential computing, 2032 | USD 162bn, 13x growth 2025-2032 | technology analyst firm | [S] |
| Privacy-enhancing technologies, 2025 | USD 4.0bn to 6.4bn; 14.3bn by 2030 (27%); 31bn by 2034 | several publishers | [S] |
| Privacy-preserving AI | growth of USD 7.9bn over 2024-2029 (28% CAGR) | market-research publisher | [S] |

The fourfold spread in 2025 confidential-computing estimates shows these are not reliable for sizing. No standalone "private inference" or "confidential AI" figure with a stated method was found. **[U]** for any number narrower than "low single-digit billions today for privacy technology software".

## 5. Cautionary examples

- **Video-conferencing vendor, 2020.** FTC alleged the company claimed "end-to-end, 256-bit encryption" while holding the keys itself. Consent order barred security misrepresentations and required a security programme for 20 years; no fine, which drew dissent. The company's own explanation was a "discrepancy between the commonly accepted definition of end-to-end encryption and how we were using it". **[S]** (multiple press reports; Federal Register notice seen in snippet only)
- **Hashing sold as anonymity.** FTC technology blog, 24 Jul 2024: "Companies should not act or claim as if hashing personal information renders it anonymized." Names four enforcement cases (2015, 2022, 2023, Jan 2024). **[P]**
- **"Zero knowledge" password managers, 2026.** University researchers published a paper titled "Zero Knowledge (About) Encryption" reporting 12, 7 and 6 attacks on three major cloud password managers under a malicious-server model, and noting the term has no strict technical meaning. Vendors patched; one vendor objected that the attacks need full server compromise, which is exactly the threat the term implies protection against. **[S]**
- **Permutation-based private LLM inference, 2025.** A peer-reviewed paper (ICML 2025) showed near-perfect prompt reconstruction from permuted hidden states, breaking three published schemes, and reported the attack survives added noise. **[S]** (abstract via search). A separate scheme marketed as "equivariant encryption" with near-zero overhead exists; I found no published break of it specifically. **[U]**
- **Zero-knowledge machine learning.** A vendor's own paper concedes it gives no input privacy to users, since inputs reach the operator in plaintext. **[S]**

Lesson: the failures were all a named cryptographic term ("end-to-end", "zero knowledge", "anonymous", "encryption") attached to something with a weaker threat model. Consequences ranged from 20-year consent orders to public academic takedowns.

## Conclusion

### Wording a careful security reviewer would accept

Acceptable (descriptive, bounded, falsifiable):

- Category name: "prompt obfuscation" or "keyed transformation of prompts and model internals", positioned as a **pseudonymisation-class technical measure** / "defence in depth for data in use". **[U]** (my recommendation, grounded in sections 2 and 5)
- Claim form: "The service operator never receives plaintext prompts. Recovering plaintext without the customer-held key requires, under the best attack we and named external reviewers know of as of [date], at least [measured cost]. This is an empirical estimate, not a cryptographic proof, and may fall as attacks improve."
- Supporting artefacts reviewers will ask for: a written threat model stating what is and is not protected (output leakage, traffic patterns, repeated queries); the key never leaving the customer; an independent red-team report with attack code; a standing bounty; a commitment to re-test and publish when new attacks appear; and the ordinary checklist underneath (SOC 2, ISO 27001, zero retention, no training, data processing agreement).
- For GDPR: "pseudonymised with the additional information held only by the customer" - never "anonymised" and never "not personal data".

To avoid: "encrypted inference", "encryption in use", "end-to-end encrypted", "zero knowledge", "provably private", "anonymous", "military grade", "the provider cannot see your data" as an absolute, and any equivalence claim to homomorphic encryption or trusted hardware. Borrowing the PCI phrase "not computationally feasible" is only defensible if the measured attack cost and its assumptions are published alongside it.

### Buyer segments

Plausible buyers:

- **Mid-market regulated firms** (law firms, clinics and health-tech, regional financial firms, accountancies) that cannot run their own GPUs and today rely on zero-retention contracts alone; the tier is an extra documented safeguard for a risk assessment or client-consent conversation. **[U]**
- **EU-facing controllers** who can use it as a supplementary technical measure for risk assessments and transfers, helped by the recipient-relative reading of pseudonymised data. **[U]**
- **Software vendors embedding third-party LLMs**, who need an answer for their own customers' security questionnaires without changing model host. **[U]**
- **Teams wanting frontier closed models or hosts where confidential hardware is not offered**, where the real alternative is plaintext plus contract. **[U]**
- **Financial entities under DORA** only as an "equivalent measure" argument, which needs legal sign-off and is weaker than the hardware route most of the market is taking. **[U]**

Unlikely buyers: defence and classified government (authorisation-driven, air-gapped), large banks and hospitals already standardising on attested confidential computing or own-tenancy deployment, and any buyer whose policy requires a certified or proven mechanism.

### Main gaps in this research

No measured willingness-to-pay figure; no reliable split of on-premises versus own-cloud versus zero-retention API; DORA text, HIPAA wording and the final status of the EDPB guidelines not confirmed on the official pages; no public tender language retrieved; defence requirements not researched.

## Sources

Primary, opened:

- Cisco 2024 Data Privacy Benchmark press release: https://newsroom.cisco.com/c/r/newsroom/en/us/a/y2024/m01/organizations-ban-use-of-generative-ai-over-data-privacy-security-cisco-study.html
- FTC, "No, hashing still doesn't make your data anonymous" (Jul 2024): https://www.ftc.gov/policy/advocacy-research/tech-at-ftc/2024/07/no-hashing-still-doesnt-make-your-data-anonymous
- PCI SSC Tokenization Guidelines (Aug 2011): https://listings.pcisecuritystandards.org/documents/Tokenization_Guidelines_Info_Supplement.pdf
- EDPB Guidelines 01/2025 consultation page and summary: https://www.edpb.europa.eu/our-work-tools/documents/public-consultations/2025/guidelines-012025-pseudonymisation_en and https://www.edpb.europa.eu/system/files/2025-02/edpb_summary_202501_pseudonymisation_en.pdf
- ICO PETs guidance: https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-sharing/privacy-enhancing-technologies/how-can-pets-help-with-data-protection-compliance
- Confidential Computing Consortium / IDC study release (Dec 2025): https://www.linuxfoundation.org/press/new-study-finds-confidential-computing-emerging-as-a-strategic-imperative-for-secure-ai-and-data-collaboration

Secondary or not opened:

- DORA RTS Article 6 mirror: https://www.springlex.eu/en/packages/dora/rts-rmf-regulation/article-6/ (official: https://eur-lex.europa.eu/eli/reg_del/2024/1774/oj)
- HHS de-identification guidance: https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html
- Fortanix survey coverage: https://www.hpcwire.com/bigdatawire/this-just-in/fortanix-survey-finds-41-of-enterprises-blocked-an-ai-deployment-over-security/
- Deloitte State of AI 2026 coverage: https://www.hpcwire.com/bigdatawire/2026/03/03/deloittes-state-of-ai-2026-why-enterprise-execution-is-falling-behind-adoption/
- AvePoint State of AI 2026: https://www.avepoint.com/shifthappens/reports/artificial-intelligence-report-2026
- K2view survey: https://www.k2view.com/genai-adoption-survey-2026
- FTC model-as-a-service blog (Jan 2024): https://www.ftc.gov/policy/advocacy-research/tech-at-ftc/2024/01/ai-companies-uphold-your-privacy-confidentiality-commitments
- Zoom / FTC: https://www.federalregister.gov/documents/2020/11/13/2020-25130/zoom-video-communications-inc-analysis-to-aid-public-comment and https://techcrunch.com/2020/11/09/zoom-ftc-deceptive-security-claims/
- Password manager study: https://eprint.iacr.org/2026/058 and https://www.infosecurity-magazine.com/news/vulnerabilities-password-managers
- "Hidden No More" (ICML 2025): https://proceedings.mlr.press/v267/thomas25b.html ; related attack: https://arxiv.org/html/2505.18332v1
- Equivariant encryption paper: https://arxiv.org/html/2502.01013v1
- Confidential GPU benchmarks: https://arxiv.org/abs/2409.03992 , https://arxiv.org/pdf/2509.18886 , https://arxiv.org/pdf/2606.31408
- Zero-knowledge ML limits: https://arxiv.org/html/2410.13752 , https://arxiv.org/html/2602.17223v1
- EDPS v SRB commentary: https://www.skadden.com/insights/publications/2025/11/in-a-landmark-decision-eu-court-clarifies , https://www.insideprivacy.com/eu-data-protection/eu-court-of-justice-clarifies-the-concept-of-personal-data-in-the-context-of-a-transfer-of-pseudonymized-data-to-third-parties/
- ABA Formal Opinion 512 commentary: https://www.americanbar.org/groups/business_law/resources/business-law-today/2024-october/aba-ethics-opinion-generative-ai-offers-useful-framework/
- FedRAMP AI prioritisation: https://www.fedramp.gov/ai/
- Gartner 2026 strategic trends release: https://www.gartner.com/en/newsroom/press-releases/2025-10-20-gartner-identifies-the-top-strategic-technology-trends-for-2026
- CSA on LLM vendor assessments: https://cloudsecurityalliance.org/articles/revamping-third-party-vendor-assessments-for-the-age-of-large-language-models
- Latency rules of thumb: https://www.ibm.com/think/topics/time-to-first-token
- Market size: https://www.abiresearch.com/news-resources/chart-data/confidential-computing-market-size , https://fortunebusinessinsights.com/confidential-computing-market-107794 , https://www.technavio.com/report/privacy-preserving-ai-market-industry-analysis , https://fortunebusinessinsights.com/privacy-enhancing-technologies-market-111241
- Trust premium note: https://creativestrategies.com/?p=10564
