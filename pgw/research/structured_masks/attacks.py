"""Reconstruction attacks from the server's view under the best-case structured mask (fresh per-token permutation,
plus per-row shift for softmax and scale for RMSNorm / up). Every attack first maps the view to its maximal
invariant (``invariants.canon_*``): the server can always do that, and it removes the mask completely.

1. ``embedding_match``: layer-0 RMSNorm input = the token's embedding row. Match its invariant against the
   invariants of all 151,936 rows.
2. ``knn_dictionary``: a per-(stage, layer) dictionary of invariants -> token, built on public text; 1-NN.
3. ``learned_inversion``: a small MLP from the invariant (or its quantiles) to the token id, trained on public text.
4. ``vocab_matching``: Thomas et al. (2025)'s sequential attack adapted to fresh per-token masks: for position t,
   given the prefix recovered so far, propose candidates (the public model's own top-k next tokens, then the whole
   vocabulary), compute each candidate's stage input exactly and pick the one whose invariant matches the view.
"""
from __future__ import annotations

import math
import time

import torch

from . import invariants as inv
from . import qwen_ref as q


def view_canon(stage: str, x: torch.Tensor, gen: torch.Generator, noise: float = 0.0, up: torch.Tensor | None = None):
    """Apply a fresh structured mask to clean stage inputs ``x`` [N, ...] and return the server's invariant.
    ``noise``: optional Gaussian noise (relative to each row's rms) added by the client *before* masking."""
    if noise > 0:
        x = x + noise * x.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn(x.shape, generator=gen)
    if stage in ("res_attn", "res_mlp", "emb"):
        xh, _, _ = inv.mask_res(x, gen)
        return inv.canon_perm_scale(xh)
    if stage == "gate":
        if up is not None:
            gh, uh, _, _ = inv.mask_gate_up(x, up, gen)
            return inv.canon_gate_up(gh, uh)
        pi = inv.rand_perm(x.shape[-1], x.shape[0], gen)
        return inv.canon_perm(torch.gather(x, -1, pi))
    if stage == "logp":  # x [N, H, S]: each head row masked separately
        N, H, S = x.shape
        sh, _, _ = inv.mask_scores(x.reshape(N * H, S), gen)
        return inv.canon_perm_shift(sh).reshape(N, H * S)
    raise ValueError(stage)


def canon_clean(stage: str, x: torch.Tensor, up: torch.Tensor | None = None) -> torch.Tensor:
    if stage in ("res_attn", "res_mlp", "emb"):
        return inv.canon_perm_scale(x)
    if stage == "gate":
        return inv.canon_gate_up(x, up) if up is not None else inv.canon_perm(x)
    if stage == "logp":
        N, H, S = x.shape
        return inv.canon_perm_shift(x.reshape(N * H, S)).reshape(N, H * S)
    raise ValueError(stage)


# ---------------------------------------------------------------------------------------------------------------
# 1. embedding table
# ---------------------------------------------------------------------------------------------------------------


def nn_search(table: torch.Tensor, queries: torch.Tensor, k: int = 1, chunk: int = 8192, qblock: int = 2048):
    """Exact L2 nearest neighbours (rows), memory-bounded. Returns (dist [Q, k], idx [Q, k])."""
    if queries.shape[0] > qblock:
        parts = [nn_search(table, queries[s: s + qblock], k, chunk, qblock) for s in range(0, queries.shape[0], qblock)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    table, queries = table.float(), queries.float()
    tn = table.pow(2).sum(-1)
    qn = queries.pow(2).sum(-1)
    best_d = torch.full((queries.shape[0], k), float("inf"))
    best_i = torch.zeros((queries.shape[0], k), dtype=torch.long)
    for s in range(0, table.shape[0], chunk):
        t = table[s: s + chunk]
        d = qn[:, None] + tn[None, s: s + chunk] - 2 * queries @ t.T
        cd = torch.cat([best_d, d], 1)
        ci = torch.cat([best_i, torch.arange(s, s + t.shape[0]).expand(queries.shape[0], -1)], 1)
        o = cd.topk(k, -1, largest=False)
        best_d, best_i = o.values, torch.gather(ci, 1, o.indices)
    return best_d.clamp_min(0).sqrt(), best_i


def embedding_match(w: q.Weights, ids: torch.Tensor, seed: int = 0, noise: float = 0.0) -> dict:
    """Recover tokens from the masked layer-0 RMSNorm input (the embedding row). Counts a hit when the predicted row
    has the same invariant as the true row (identical embedding rows are indistinguishable by anyone)."""
    gen = torch.Generator().manual_seed(seed)
    table = inv.canon_perm_scale(w.emb)
    views = view_canon("emb", w.emb[ids], gen, noise)
    # the sign fix (sign of the largest |entry|) is fragile when the two largest magnitudes nearly tie: also try
    # the other sign (canon of -x without the fix is -reverse(canon)) and keep the closer match
    d, i = nn_search(table, views, 1)
    d2, i2 = nn_search(table, -views.flip(-1), 1)
    use2 = d2[:, 0] < d[:, 0]
    i = torch.where(use2[:, None], i2, i)
    d = torch.where(use2[:, None], d2, d)
    pred = i[:, 0]
    same = (table[pred] - table[ids]).abs().max(-1).values < 1e-6
    return dict(n=int(ids.numel()), exact_id=float((pred == ids).float().mean()),
                recovered=float(same.float().mean()), median_nn_dist=float(d[:, 0].median()))


def embedding_uniqueness(w: q.Weights, sample: int = 4000, seed: int = 0) -> dict:
    """For a random sample of vocabulary rows: distance from each row's invariant to the nearest *other* row's
    invariant (0 means two tokens are indistinguishable even before masking)."""
    g = torch.Generator().manual_seed(seed)
    table = inv.canon_perm_scale(w.emb)
    ids = torch.randperm(table.shape[0], generator=g)[:sample]
    d, i = nn_search(table, table[ids], 2)
    other = torch.where(i[:, 0] == ids, d[:, 1], d[:, 0])
    raw_d, raw_i = nn_search(w.emb, w.emb[ids], 2)
    raw_other = torch.where(raw_i[:, 0] == ids, raw_d[:, 1], raw_d[:, 0])
    return dict(sample=sample, frac_unique_invariant=float((other > 1e-4).float().mean()),
                median_gap_invariant=float(other.median()),
                frac_unique_raw=float((raw_other > 1e-6).float().mean()))


# ---------------------------------------------------------------------------------------------------------------
# data collection
# ---------------------------------------------------------------------------------------------------------------


def collect(w: q.Weights, seqs: list[list[int]], targets: list[tuple[str, int]], log_every: int = 50,
            gate_quantiles: int | None = None, logp_keys: int | None = None):
    """Run the clean forward on each sequence and return {(stage, layer): canonical invariants [N, f]} and the
    token labels [N]. A target may be (stage, layer, noise). Canonical forms are of the *clean* inputs
    (equal to the masked view's invariant; tests check
    it). ``gate_quantiles`` keeps k order statistics of sorted gate rows; ``logp`` keeps positions >= logp_keys
    and the top ``logp_keys`` entries per head."""
    want = {}
    for t in targets:
        st, l = t[0], t[1]
        want.setdefault(l, set()).add(st)
    upto = max(t[1] for t in targets) + 1
    feats = {t: [] for t in targets}
    labels, t0 = [], time.time()
    gen = torch.Generator().manual_seed(1234)
    for n, s in enumerate(seqs):
        ids = torch.tensor(s)
        cap = {"want": want}
        with torch.no_grad():
            q.forward(w, ids, capture=cap, upto=upto)
        for t in targets:
            st, l = t[0], t[1]
            x = cap[(st, l)]
            if len(t) > 2 and t[2] > 0:  # (stage, layer, noise): the client's Gaussian noise, rms-relative
                x = x + t[2] * x.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn(x.shape, generator=gen)
            if st == "gate":
                c = inv.canon_perm(x)
                if gate_quantiles:
                    c = inv.quantiles(c, gate_quantiles)
            elif st == "logp":
                c = logp_topk_features(x, logp_keys or 8)
            else:
                c = canon_clean(st, x)
            feats[t].append(c.half())
        labels.append(ids)
        if log_every and (n + 1) % log_every == 0:
            print(f"  collected {n + 1}/{len(seqs)} seqs, {time.time() - t0:.0f}s", flush=True)
    return {t: torch.cat(v) for t, v in feats.items()}, torch.cat(labels)  # float16: call .float() per target


def logp_topk_features(logp: torch.Tensor, k: int) -> torch.Tensor:
    """logp [H, T, T] (causal, -inf above the diagonal) -> per position the top-k shift-invariant sorted values per
    head [T, H*k], padded with -30 where fewer than k keys exist. A fixed-size slice of the maximal invariant."""
    H, T, _ = logp.shape
    srt = logp.sort(-1, descending=True).values[..., :k]  # [H, T, k]
    srt = srt - srt[..., :1]
    srt = torch.where(torch.isfinite(srt), srt, torch.full_like(srt, -30.0))
    if srt.shape[-1] < k:
        srt = torch.cat([srt, torch.full((H, T, k - srt.shape[-1]), -30.0)], -1)
    return srt.permute(1, 0, 2).reshape(T, H * k)


# ---------------------------------------------------------------------------------------------------------------
# 2. 1-NN dictionary
# ---------------------------------------------------------------------------------------------------------------


def knn_dictionary(train_x, train_y, test_x, test_y, standardize: bool = True) -> dict:
    train_x, test_x = train_x.float(), test_x.float()
    if standardize:
        mu, sd = train_x.mean(0), train_x.std(0).clamp_min(1e-6)
        train_x, test_x = (train_x - mu) / sd, (test_x - mu) / sd
    _, i = nn_search(train_x, test_x, 1)
    pred = train_y[i[:, 0]]
    return dict(n_train=int(train_y.numel()), n_test=int(test_y.numel()), top1=float((pred == test_y).float().mean()))


def vocab_dictionary(w: q.Weights, prefix: list[int], stage: str, layer: int, test_x: torch.Tensor,
                     test_y: torch.Tensor, chunk: int = 2048) -> dict:
    """Context-free per-layer vocabulary dictionary: the invariant of the (stage, layer) input of *every* vocabulary
    token placed right after the public ``prefix``; each victim view is matched to its nearest entry."""
    cache = q.prefix_cache(w, torch.tensor(prefix), layer + 1)
    rows = []
    with torch.no_grad():
        for c0 in range(0, w.cfg.vocab, chunk):
            cc = torch.arange(c0, min(w.cfg.vocab, c0 + chunk))
            rows.append(canon_clean(stage, q.candidates_stage(w, cache, cc, len(prefix), stage, layer)).half())
    table = torch.cat(rows)
    _, i = nn_search(table, test_x.float(), 1)
    return dict(entries=int(table.shape[0]), n_test=int(test_y.numel()),
                top1=float((i[:, 0] == test_y).float().mean()))


# ---------------------------------------------------------------------------------------------------------------
# 3. learned inversion
# ---------------------------------------------------------------------------------------------------------------


def learned_inversion(train_x, train_y, test_x, test_y, hidden: int = 1024, epochs: int = 8, lr: float = 1e-3,
                      batch: int = 256, seed: int = 0, noise_aug: float = 0.0, log: bool = True) -> dict:
    """MLP (standardised invariant -> hidden -> hidden -> classes); classes = tokens seen in training. Test tokens
    outside the class set count as misses. Returns top-1 / top-5 on the test set."""
    torch.manual_seed(seed)
    train_x, test_x = train_x.float(), test_x.float()
    classes, yi = torch.unique(train_y, return_inverse=True)
    lut = {int(c): j for j, c in enumerate(classes)}
    ty = torch.tensor([lut.get(int(t), -1) for t in test_y])
    mu, sd = train_x.mean(0), train_x.std(0).clamp_min(1e-6)
    X, Xt = (train_x - mu) / sd, (test_x - mu) / sd
    f = X.shape[1]
    model = torch.nn.Sequential(torch.nn.Linear(f, hidden), torch.nn.GELU(), torch.nn.LayerNorm(hidden),
                                torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.LayerNorm(hidden),
                                torch.nn.Linear(hidden, len(classes)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(X) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        tot = 0.0
        for s in range(0, len(X), batch):
            b = perm[s: s + batch]
            xb = X[b]
            if noise_aug:
                xb = xb + noise_aug * torch.randn_like(xb)
            loss = torch.nn.functional.cross_entropy(model(xb), yi[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
        if log:
            print(f"    epoch {ep + 1}/{epochs} loss {tot / len(X):.3f} ({time.time() - t0:.0f}s)", flush=True)
    with torch.no_grad():
        lo = torch.cat([model(Xt[s: s + 4096]) for s in range(0, len(Xt), 4096)])
    top5 = lo.topk(5, -1).indices
    hit1 = (top5[:, 0] == ty) & (ty >= 0)
    hit5 = (top5 == ty[:, None]).any(-1) & (ty >= 0)
    return dict(n_train=int(len(X)), n_classes=int(len(classes)), n_test=int(len(Xt)),
                test_in_classes=float((ty >= 0).float().mean()), top1=float(hit1.float().mean()),
                top5=float(hit5.float().mean()), train_seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------------------------------------------------------
# 4. sequential vocabulary matching
# ---------------------------------------------------------------------------------------------------------------


class Proposer:
    """Next-token proposals from the public model itself (HF, KV-cached). Stateless API: ``topk(prefix, k)``."""

    def __init__(self, path: str | None = None, model=None):
        from transformers import AutoModelForCausalLM

        self.m = model if model is not None else AutoModelForCausalLM.from_pretrained(
            path or q.qwen05_path(), dtype=torch.float32).eval()
        self._ids, self._past, self._logits = None, None, None

    @torch.no_grad()
    def topk(self, prefix: list[int], k: int) -> torch.Tensor:
        if not prefix:
            return torch.arange(k)  # no context: fall back to the vocabulary order (the full search covers the rest)
        if self._ids is not None and list(prefix) == self._ids:
            return self._logits.topk(k).indices
        if self._ids is not None and prefix[:-1] == self._ids:
            out = self.m(torch.tensor([prefix[-1:]]), past_key_values=self._past, use_cache=True)
        else:
            out = self.m(torch.tensor([prefix]), use_cache=True)
        self._ids, self._past, self._logits = list(prefix), out.past_key_values, out.logits[0, -1]
        return self._logits.topk(k).indices


def vocab_matching(w: q.Weights, seqs: list[list[int]], stage: str, layer: int, k: int = 64, seed: int = 0,
                   noise: float = 0.0, full_fallback: bool = True, chunk: int = 4096, tau: float = 0.05,
                   k2: int = 0,
                   proposer: Proposer | None = None, max_positions: int | None = None, log: bool = True,
                   n_public: int = 0) -> dict:
    """Recover each sequence token by token from fresh-masked views of (stage, layer).

    At position t the attacker holds the recovered prefix, computes the stage input for the top-k proposals, and
    accepts the best invariant match if its distance (rms-normalised L2 for residuals, L2/sqrt(dim) otherwise) is
    below ``tau``; otherwise it tries the top ``k2`` proposals (if ``k2``), then the whole vocabulary in chunks
    (``full_fallback``), and takes the best match seen.
    Recovered tokens (right or wrong) become the prefix for the next position. The first ``n_public`` tokens of
    each sequence are public (the chat template's ``<|im_start|>user\n``) and given to the attacker, unscored."""
    gen = torch.Generator().manual_seed(seed)
    proposer = proposer or Proposer()
    V = w.cfg.vocab
    hits = tot = fallbacks = 0
    misses = []
    dists = []
    t0 = time.time()
    for si, s in enumerate(seqs):
        s = s[:max_positions] if max_positions else s
        ids = torch.tensor(s)
        cap = {"want": {layer: {stage} | ({"up"} if stage == "gate" else set())}}
        with torch.no_grad():
            q.forward(w, ids, capture=cap, upto=layer + 1)
        x = cap[(stage, layer)]
        if stage == "logp":
            x = x.transpose(0, 1)  # [T, H, T]
        rec: list[int] = list(s[:n_public])
        for t in range(n_public, len(s)):
            if stage == "logp":
                xt = x[t: t + 1, :, : t + 1]
            else:
                xt = x[t: t + 1]
            view = view_canon(stage, xt, gen, noise)
            cache = q.prefix_cache(w, torch.tensor(rec, dtype=torch.long), layer + 1)

            def score(cands):
                with torch.no_grad():
                    cs = q.candidates_stage(w, cache, cands, t, stage, layer)
                    cc = canon_clean(stage, cs)
                return (cc - view).pow(2).mean(-1).sqrt()

            cands = proposer.topk(rec, k)
            d = score(cands)
            j = int(d.argmin())
            best_tok, best_d = int(cands[j]), float(d[j])
            if best_d > tau and k2 > k:
                c2 = proposer.topk(rec, k2)[k:]
                for c0 in range(0, len(c2), chunk):
                    cc = c2[c0: c0 + chunk]
                    dd = score(cc)
                    jj = int(dd.argmin())
                    if float(dd[jj]) < best_d:
                        best_tok, best_d = int(cc[jj]), float(dd[jj])
            if best_d > tau and full_fallback:
                fallbacks += 1
                for c0 in range(0, V, chunk):
                    cc = torch.arange(c0, min(V, c0 + chunk))
                    dd = score(cc)
                    jj = int(dd.argmin())
                    if float(dd[jj]) < best_d:
                        best_tok, best_d = int(cc[jj]), float(dd[jj])
            rec.append(best_tok)
            dists.append(best_d)
            hits += int(best_tok == s[t])
            if best_tok != s[t] and len(misses) < 40:
                misses.append([si, t, int(s[t]), best_tok, round(best_d, 6)])
            tot += 1
        if log:
            print(f"  [{stage} L{layer} noise={noise}] seq {si + 1}/{len(seqs)}: running acc {hits / tot:.4f}, "
                  f"fallbacks {fallbacks}, {time.time() - t0:.0f}s", flush=True)
    dd = torch.tensor(dists)
    return dict(stage=stage, layer=layer, noise=noise, k=k, n=tot, top1=hits / tot, full_vocab_searches=fallbacks,
                misses_seq_pos_true_pred_dist=misses,
                median_match_dist=float(dd.median()), seconds=round(time.time() - t0, 1))
