"""Middle ground: Gaussian noise instead of (or on top of) structured masks. Writes results/dp_tradeoff.json.

    cd pgw/research && python -m structured_masks.dp_tradeoff

1. *Noisy embeddings, no masks, the server runs the whole model* (1 trip per pass, 0 client compute): fidelity
   (perplexity, top-1 agreement with the clean model on wikitext-2 test) vs the noise scale, the formal token-level
   DP epsilon of the Gaussian mechanism on the embedding (analytic Gaussian mechanism, delta = 1e-6), and the
   empirical recovery rate of nearest-neighbour inversion against the public table (raw, and after a permutation
   + scale mask).
2. *Noise at one mid-layer RMSNorm input on top of the structured mask* (Thomas et al. 2025's sigma = 0.01
   defence, rms-relative): fidelity cost; the attack side is in results/attacks.json (``learned_noise`` and the
   noisy ``vocab_matching`` runs).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from . import attacks as A
from . import invariants as inv
from . import qwen_ref as q

HERE = os.path.dirname(os.path.abspath(__file__))


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def agm_delta(eps: float, sens: float, sigma: float) -> float:
    """Exact delta of the Gaussian mechanism at epsilon (Balle & Wang 2018, Theorem 8)."""
    a = sens / (2 * sigma)
    b = eps * sigma / sens
    t = 0.5 * math.erfc((a + b) / math.sqrt(2))  # Phi(-a - b), computed without cancellation
    return _phi(a - b) - (math.exp(eps + math.log(t)) if t > 0 else 0.0)


def agm_epsilon(sens: float, sigma: float, delta: float = 1e-6) -> float:
    """Smallest epsilon with agm_delta <= delta (bisection)."""
    lo, hi = 0.0, 1.0
    while agm_delta(hi, sens, sigma) > delta:
        hi *= 2
        if hi > 1e7:
            return float("inf")
    for _ in range(100):
        mid = (lo + hi) / 2
        if agm_delta(mid, sens, sigma) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def wikitext2_windows(tok, n: int, T: int):
    import pandas as pd

    from .data import _one

    df = pd.read_parquet(_one(
        "datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/test-00000-of-00001.parquet"))
    ids = tok("\n\n".join(df["text"]), add_special_tokens=False)["input_ids"]
    return [ids[i * T: (i + 1) * T] for i in range(n)]


def forward_noisy_emb(w, ids, sigma_abs, gen):
    """Forward with Gaussian noise of std sigma_abs added to every input embedding."""
    emb = w.emb
    noisy = emb[ids] + sigma_abs * torch.randn(len(ids), emb.shape[1], generator=gen)
    # run the model on the noisy embedding rows: temporarily substitute a tiny table
    w2 = q.Weights(w.cfg, noisy, w.layers, w.norm, w.head)
    return q.forward(w2, torch.arange(len(ids)))


def fidelity(logits_list, clean_list, windows):
    nll, n, agree = 0.0, 0, 0
    for lo, cl, ids in zip(logits_list, clean_list, windows):
        t = torch.tensor(ids[1:])
        lp = torch.log_softmax(lo[:-1], -1)
        nll += float(-lp.gather(1, t[:, None]).sum())
        n += len(t)
        agree += int((lo[:-1].argmax(-1) == cl[:-1].argmax(-1)).sum())
    return dict(ppl=math.exp(nll / n), top1_agree_clean=agree / n, n=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "dp_tradeoff.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from .data import tokenizer

    w, _ = q.load_qwen_shared()
    tok = tokenizer()
    wins = wikitext2_windows(tok, a.windows, a.T)
    res = {}
    E = w.emb
    norms = E.norm(dim=1)
    rms_mean = float((E.pow(2).mean(1).sqrt()).mean())
    # sensitivity for token-level DP: the diameter of the embedding set. Upper bound 2 max ||e||; lower estimate:
    # the farthest row from each of the 64 largest-norm rows.
    top = norms.topk(64).indices
    d_lo = float(max(torch.cdist(E[top], E).max(1).values))
    d_up = 2 * float(norms.max())
    res["embedding"] = dict(mean_row_rms=rms_mean, max_norm=float(norms.max()), median_norm=float(norms.median()),
                            diameter_lower=d_lo, diameter_upper=d_up)
    with torch.no_grad():
        clean = [q.forward(w, torch.tensor(x)) for x in wins]
    res["clean"] = fidelity(clean, clean, wins)
    print("clean", res["clean"], res["embedding"], flush=True)
    gen = torch.Generator().manual_seed(0)
    vids = torch.tensor([t for x in wins for t in x])[:2048]
    table = torch.cat([inv.canon_perm_scale(E[c: c + 8192]) for c in range(0, E.shape[0], 8192)])  # bounded memory
    rows = []
    for rel in [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
        s_abs = rel * rms_mean
        with torch.no_grad():
            lo = [forward_noisy_emb(w, x, s_abs, gen) for x in wins]
        f = fidelity(lo, clean, wins)
        noisy = E[vids] + s_abs * torch.randn(len(vids), E.shape[1], generator=gen)
        _, i_raw = A.nn_search(E, noisy, 1)
        xh, _, _ = inv.mask_res(noisy, gen)
        _, i_ps = A.nn_search(table, inv.canon_perm_scale(xh), 1)
        r = dict(sigma_rel=rel, sigma_abs=s_abs, **f,
                 eps_diam_lower=agm_epsilon(d_lo, s_abs), eps_diam_upper=agm_epsilon(d_up, s_abs),
                 nn_recovery_raw=float((i_raw[:, 0] == vids).float().mean()),
                 nn_recovery_perm_scale=float((i_ps[:, 0] == vids).float().mean()))
        rows.append(r)
        print(r, flush=True)
    res["noisy_embeddings"] = rows

    # noise on the residual entering layer 12 (all positions), on top of the structured mask
    rows = []
    for rel in [0.01, 0.03, 0.1, 0.3]:
        g2 = torch.Generator().manual_seed(1)

        def pre(i, h, rel=rel, g2=g2):
            if i == 12:  # the residual itself becomes noisy: the server carries it onward
                h = h + rel * h.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn(h.shape, generator=g2)
            return h

        with torch.no_grad():
            lo = [q.forward(w, torch.tensor(x), pre_layer=pre) for x in wins]
        r = dict(sigma_rel=rel, **fidelity(lo, clean, wins))
        rows.append(r)
        print("L12", r, flush=True)
    res["noise_at_L12_rmsnorm_input"] = rows
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
