"""Run the four attacks on Qwen2.5-0.5B-Instruct (CPU) and write results/attacks.json.

    cd pgw/research && python -m structured_masks.run_attacks [--quick]

Attacker data: wikitext-103 train (public). Victim data: Dolly-15k prompts wrapped in the public chat-template
prefix ``<|im_start|>user\\n`` (a different domain: chat prompts, not encyclopedia text). Test views are fresh
structured masks of the victim's true stage inputs (``attacks.view_canon``); the attacker only ever sees the
invariant of the view.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from . import attacks as A
from . import data as D
from . import qwen_ref as q

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "<|im_start|>user\n"


def victim_seqs(tok, n: int, T: int):
    pre = tok(TEMPLATE, add_special_tokens=False)["input_ids"]
    out = []
    for t in D.dolly_prompts(n * 2, seed=1):
        ids = tok(t, add_special_tokens=False)["input_ids"][: T - len(pre)]
        if len(ids) >= 16:
            out.append(pre + ids)
        if len(out) >= n:
            break
    return out, len(pre)


def masked_test_feats(w, seqs, n_pub, targets, seed, noise=0.0, gate_q=512, logp_k=8):
    """Victim views: true stage inputs -> fresh structured mask (+ optional client noise) -> invariant."""
    from . import invariants as inv

    gen = torch.Generator().manual_seed(seed)
    want = {}
    for st, l in targets:
        want.setdefault(l, set()).add(st)
    upto = max(l for _, l in targets) + 1
    feats = {t: [] for t in targets}
    labels = []
    for s in seqs:
        ids = torch.tensor(s)
        cap = {"want": want}
        with torch.no_grad():
            q.forward(w, ids, capture=cap, upto=upto)
        for st, l in targets:
            x = cap[(st, l)]
            if st == "logp":  # mask every (head, position) row, keep the top-k slice of the invariant
                H, T, _ = x.shape
                rows = []
                for t in range(T):
                    xt = x[:, t, : t + 1]
                    if noise > 0:
                        xt = xt + noise * xt.std().clamp_min(1e-6) * torch.randn(xt.shape, generator=gen)
                    sh, _, _ = inv.mask_scores(xt, gen)
                    c = inv.canon_perm_shift(sh)[:, :logp_k]
                    if c.shape[-1] < logp_k:
                        c = torch.cat([c, torch.full((H, logp_k - c.shape[-1]), -30.0)], -1)
                    rows.append(c.reshape(-1))
                c = torch.stack(rows)
            else:
                c = A.view_canon(st, x, gen, noise)
                if st == "gate":
                    c = inv.quantiles(c, gate_q)
            feats[(st, l)].append(c[n_pub:])
        labels.append(ids[n_pub:])
    return {t: torch.cat(v) for t, v in feats.items()}, torch.cat(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--train-chunks", type=int, default=400)
    ap.add_argument("--victims", type=int, default=150)
    ap.add_argument("--vm-victims", type=int, default=12)
    ap.add_argument("--vm-len", type=int, default=40)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-vm", action="store_true")
    ap.add_argument("--only-vm", action="store_true")
    ap.add_argument("--vm-runs", default="", help="comma-separated subset of vocabulary-matching keys to run")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "attacks.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.quick:
        a.train_chunks, a.victims, a.vm_victims, a.vm_len = 40, 20, 2, 16
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res["setup"] = dict(model="Qwen2.5-0.5B-Instruct (float32, CPU)", attacker_text="wikitext-103 train",
                        victim_text="Dolly-15k prompts after the public chat-template prefix",
                        mask="fresh per-token permutation; + sign/log-uniform scale e^U[-3,3] (RMSNorm input, up); "
                             "+ per-row shift U[-1000,1000] (softmax rows)")
    w, hf = q.load_qwen_shared()
    tok = D.tokenizer()
    vseqs, n_pub = victim_seqs(tok, a.victims, 64)
    t0 = time.time()

    def save():
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)

    if not a.only_vm:
        # ---- 1. embedding table -----------------------------------------------------------------------------
        vids = torch.cat([torch.tensor(s[n_pub:]) for s in vseqs])
        res["embedding_match"] = A.embedding_match(w, vids)
        res["embedding_match_full_vocab"] = A.embedding_match(w, torch.arange(w.cfg.vocab)[::7])
        res["embedding_uniqueness"] = A.embedding_uniqueness(w, 3000)
        print("embedding:", res["embedding_match"], res["embedding_uniqueness"], flush=True)
        save()

        # ---- 2/3. dictionary + learned ---------------------------------------------------------------------
        res_layers = [1, 4, 8, 12, 16, 20, 23] if not a.quick else [1, 12]
        gate_layers = [1, 8, 16, 23] if not a.quick else [8]
        targets = [("res_attn", l) for l in res_layers] + [("gate", l) for l in gate_layers]
        targets += [("logp", l) for l in ([1, 8] if not a.quick else [1])]
        wseqs = D.chunks(tok, D.wikitext_train(3_000_000), 128, a.train_chunks)
        print(f"collecting {len(wseqs)} public chunks...", flush=True)
        trX, trY = A.collect(w, wseqs, targets, gate_quantiles=512, logp_keys=8)
        teX, teY = masked_test_feats(w, vseqs, n_pub, targets, seed=11)
        res["dictionary"], res["learned"] = {}, {}
        for t in targets:
            key = f"{t[0]}@L{t[1]}"
            res["dictionary"][key] = A.knn_dictionary(trX[t], trY, teX[t], teY)
            print("knn", key, res["dictionary"][key], flush=True)
            save()
        res["vocab_dictionary"] = {}
        pre = tok(TEMPLATE, add_special_tokens=False)["input_ids"]
        for t in [("res_attn", 1), ("res_attn", 4), ("res_attn", 8)] if not a.quick else [("res_attn", 1)]:
            if t not in teX:
                continue
            key = f"{t[0]}@L{t[1]}"
            res["vocab_dictionary"][key] = A.vocab_dictionary(w, pre, t[0], t[1], teX[t], teY)
            print("vocab dict", key, res["vocab_dictionary"][key], flush=True)
            save()
        learn_t = [("res_attn", l) for l in ([1, 8, 12, 16, 23] if not a.quick else [12])] + [("gate", 8), ("logp", 1)]
        for t in learn_t:
            key = f"{t[0]}@L{t[1]}"
            print("learned", key, flush=True)
            res["learned"][key] = A.learned_inversion(trX[t], trY, teX[t], teY, hidden=768,
                                                      epochs=6 if not a.quick else 2)
            print("  ->", res["learned"][key], flush=True)
            save()
        # noise robustness (client adds Gaussian noise, rms-relative, before masking), one mid layer; the attacker
        # trains on public text with the same noise (it knows the defence's parameters)
        res["learned_noise"] = {}
        noises = [0.01, 0.1, 0.3] if not a.quick else [0.1]
        mid = 12
        ntr = [("res_attn", mid, nz) for nz in noises]
        nX, nY = A.collect(w, wseqs, ntr, log_every=0)
        for nz in noises:
            t = ("res_attn", mid, nz)
            tX, tY = masked_test_feats(w, vseqs, n_pub, [("res_attn", mid)], seed=13, noise=nz)
            r = A.learned_inversion(nX[t], nY, tX[("res_attn", mid)], tY, hidden=768, epochs=6 if not a.quick else 2,
                                    log=False)
            r["knn_top1"] = A.knn_dictionary(nX[t], nY, tX[("res_attn", mid)], tY)["top1"]
            res["learned_noise"][f"res_attn@L{mid} noise={nz}"] = r
            print("noise", nz, r, flush=True)
            save()
        del trX, teX

    if not a.skip_vm:
        # ---- 4. vocabulary matching --------------------------------------------------------------------------
        prop = A.Proposer(model=hf)
        vm = res.setdefault("vocab_matching", {})
        sub = [s[: a.vm_len] for s in vseqs[: a.vm_victims]]
        runs = [("res_attn", 1, 0.0), ("logp", 1, 0.0), ("res_attn", 12, 0.0), ("gate", 12, 0.0),
                ("res_mlp", 23, 0.0), ("res_attn", 12, 0.01), ("res_attn", 12, 0.1)]
        if a.quick:
            runs = runs[:2]
        if a.vm_runs:
            runs = [r for r in runs if f"{r[0]}@L{r[1]} noise={r[2]}" in a.vm_runs.split(",")]
        for st, l, nz in runs:
            key = f"{st}@L{l} noise={nz}"
            if key in vm:
                continue
            r = A.vocab_matching(w, sub, st, l, k=64, k2=16384, noise=nz,
                                 full_fallback=(l <= 1 and nz == 0),
                                 proposer=prop, n_public=n_pub, tau=max(1e-3, nz))
            vm[key] = r
            print(key, r, flush=True)
            save()
    res["wall_seconds"] = round(time.time() - t0)
    save()


if __name__ == "__main__":
    main()
