# Search brief: native-speed private LLM inference on one untrusted GPU provider

## Goal (all at once)
- An off-the-shelf large open LLM (7B to 70B), no retraining preferred (light fine-tuning is a fallback, say so).
- One GPU provider, untrusted (honest-but-curious at least; say what an active attacker gets).
- No trusted hardware, no second non-colluding party.
- Client is lightweight: a normal API-like SDK, a small key, little compute, home internet (26 ms RTT, 20 Mbit/s up).
- Speed: about 50 tokens/s decode or better. No client round trip per layer; ideally none per token.
- Security: cryptographic, or "cryptography-aligned": a precise leakage definition plus a reduction to a stated
  hardness assumption, or an information-theoretic bound. Heuristic obfuscation alone does not count.

## The idea the owner wants explored
Take a public model, transform it with a secret (permute / rotate / re-key the internals, secret vocabulary),
host the transformed model at the provider, client holds a light key or mask that encodes inputs and decodes
outputs. Find any tweak or adjacent construction that makes this cryptographically sound.

## What has been examined and the objection found (attack these objections too; they may have holes)
1. Fixed secret permutation/rotation of a PUBLIC model: key recovered by matching weights to the public model
   (row norms, cosines, Gram eigen-structure; shared residual rotation gives R from W^T W conjugation).
2. Same with a private base model: all customers' copies are symmetry-related (sign up as a customer, align);
   or re-learn a light input/output adapter on public text with the body frozen.
3. Fixed transform is deterministic: equal plaintext gives equal ciphertext, so frequency/statistics decode
   (substitution cipher with a language-model prior).
4. Fresh randomness per request must be ignored by the model; the provider finds ignored directions from the
   weights/Jacobians (common invariant subspace) and strips it. Decoy neurons: found the same way.
5. Scaling masks that let the server apply ReLU: rescaled next-layer weights reveal the scalings.
6. Additive masks (our shipped protocol): secure, but one client round trip per nonlinearity (about 57 per
   token at 7B) and several MB of wire per token.
7. Offline/online garbling (arithmetic labels, garbled lookup tables): online is trip-free and fast, but
   one-time material estimated at tens of GB per token (attention needs ~100k x context secret products).
8. FHE / TFHE lookups: about 1M scalar nonlinearities per token at 7B; 1e3 to 1e4 x too slow on GPUs today.
9. DP noise on embeddings + client denoiser; pseudonymisation of entities: not cryptographic.

## Deliverable for every agent
Write `research/plans/native-private-search/<your-file>.md` with:
- Each construction you found or invented: what the client sends, what the provider holds and computes,
  rounds, bytes, compute estimate for Qwen2.5-7B (28 layers, d=3584, MLP 18944, SwiGLU, RMSNorm, RoPE).
- Its security claim stated precisely, and your own best attack on it. Mark each: SOUND (with assumption),
  LEAKY (state exact leakage), BROKEN (give the attack), or OPEN (say what is unproven).
- Literature with links (title, authors, year, venue) and what each paper actually proves or measures.
- A final ranked list: which constructions are worth a prototype, with what tokens/s you estimate and why.
Be honest. Do not confirm or deny the objections above by default; a real construction or a real proof of
impossibility are both valuable. Do not put any project, company or person name in web searches.
Do not edit code. Do not commit. Report back a summary of at most 400 words.
