"""Tests for the structured-mask study (run from pgw/research: ``python -m pytest structured_masks/tests -q``).

Fast tests use a tiny random Qwen2-shaped model. ``PGW_SM_REAL=1`` adds checks against the cached 0.5B checkpoint.
"""
from __future__ import annotations

import os

import pytest
import torch

from structured_masks import attacks as A
from structured_masks import invariants as inv
from structured_masks import qwen_ref as q

TINY = q.Cfg(d=32, inter=64, n_layers=3, n_heads=4, n_kv=2, vocab=300)


@pytest.fixture(scope="module")
def tiny():
    return q.random_weights(TINY, seed=1)


def _hf_tiny(w: q.Weights):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    c = w.cfg
    hc = Qwen2Config(vocab_size=c.vocab, hidden_size=c.d, intermediate_size=c.inter, num_hidden_layers=c.n_layers,
                     num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv, rms_norm_eps=c.eps,
                     rope_theta=c.theta, tie_word_embeddings=True, max_position_embeddings=256)
    m = Qwen2ForCausalLM(hc).eval()
    sd = {"model.embed_tokens.weight": w.emb, "model.norm.weight": w.norm, "lm_head.weight": w.emb}
    names = dict(g1="input_layernorm.weight", g2="post_attention_layernorm.weight", wq="self_attn.q_proj.weight",
                 bq="self_attn.q_proj.bias", wk="self_attn.k_proj.weight", bk="self_attn.k_proj.bias",
                 wv="self_attn.v_proj.weight", bv="self_attn.v_proj.bias", wo="self_attn.o_proj.weight",
                 wg="mlp.gate_proj.weight", wu="mlp.up_proj.weight", wd="mlp.down_proj.weight")
    for i, p in enumerate(w.layers):
        for k, n in names.items():
            sd[f"model.layers.{i}.{n}"] = p[k]
    m.load_state_dict(sd, strict=False)
    return m


def test_forward_matches_transformers(tiny):
    m = _hf_tiny(tiny)
    ids = torch.randint(0, TINY.vocab, (20,), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = m(ids[None]).logits[0]
        out = q.forward(tiny, ids)
    assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4)


def test_candidates_stage_matches_full_forward(tiny):
    ids = torch.randint(0, TINY.vocab, (12,), generator=torch.Generator().manual_seed(2))
    for stage in ("res_attn", "res_mlp", "gate", "up", "logp"):
        for layer in range(TINY.n_layers):
            cap = {"want": {layer: {stage}}}
            q.forward(tiny, ids, capture=cap, upto=layer + 1)
            full = cap[(stage, layer)]
            cache = q.prefix_cache(tiny, ids[:9], layer + 1)
            got = q.candidates_stage(tiny, cache, ids[9:10], 9, stage, layer)[0]
            want = full[:, 9, :10] if stage == "logp" else full[9]
            assert torch.allclose(got, want, atol=1e-4), (stage, layer)


def test_masked_stages_are_exact(tiny):
    """The best-case structured-mask scheme computes the model exactly (server evaluates the true non-linearity on
    the view; the client decodes)."""
    ids = torch.randint(0, TINY.vocab, (16,), generator=torch.Generator().manual_seed(3))
    stages = {(s, l) for s in ("rmsnorm1", "rmsnorm2", "softmax", "silu_mul") for l in range(TINY.n_layers)}
    ms = inv.MaskedStages(stages, TINY.eps, seed=5)
    clean = q.forward(tiny, ids)
    masked = q.forward(tiny, ids, stage_fn=ms)
    assert torch.allclose(clean, masked, atol=1e-4, rtol=1e-4)
    assert len(ms.views) == len(stages)
    # the view really is masked: no row equals the clean input
    cap = {"want": {1: {"res_attn"}}}
    q.forward(tiny, ids, capture=cap, upto=2)
    assert not torch.allclose(ms.views[("rmsnorm1", 1)], cap[("res_attn", 1)])


def test_invariants_remove_the_mask():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 40, generator=g)
    xh, _, _ = inv.mask_res(x, g)
    assert torch.allclose(inv.canon_perm_scale(xh), inv.canon_perm_scale(x), atol=1e-5)
    s = torch.randn(50, 17, generator=g) * 4
    sh, _, _ = inv.mask_scores(s, g, b=50.0)
    assert torch.allclose(inv.canon_perm_shift(sh), inv.canon_perm_shift(s), atol=1e-3)
    u = torch.randn(50, 40, generator=g)
    gh, uh, _, _ = inv.mask_gate_up(x, u, g)
    assert torch.allclose(inv.canon_gate_up(gh, uh), inv.canon_gate_up(x, u), atol=1e-5)
    # rotations: the Gram matrix of a batch is invariant
    Q, _ = torch.linalg.qr(torch.randn(40, 40, generator=g))
    assert torch.allclose(inv.gram(x @ Q.T), inv.gram(x), atol=1e-4)


def test_invariants_separate_distinct_orbits():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200, 30, generator=g)
    c = inv.canon_perm_scale(x)
    d = torch.cdist(c, c) + torch.eye(200) * 1e9
    assert float(d.min()) > 1e-3


def test_masked_rmsnorm_decodes_exactly():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(10, 64, generator=g) * 3
    y, _ = inv.masked_rmsnorm(x, 1e-6, g)
    assert torch.allclose(y, q.rmsnorm(x, None, 1e-6), atol=1e-5)


def test_nn_search_matches_bruteforce():
    g = torch.Generator().manual_seed(2)
    t, qq = torch.randn(1000, 16, generator=g), torch.randn(37, 16, generator=g)
    d, i = A.nn_search(t, qq, 3, chunk=128)
    bd = torch.cdist(qq, t).topk(3, -1, largest=False)
    assert torch.equal(i, bd.indices)
    assert torch.allclose(d, bd.values, atol=1e-4)


def test_embedding_match_tiny(tiny):
    ids = torch.arange(TINY.vocab)
    r = A.embedding_match(tiny, ids)
    assert r["recovered"] == 1.0


def test_dictionary_and_learned_attacks_on_toy():
    g = torch.Generator().manual_seed(3)
    centers = torch.randn(20, 24, generator=g) * 3
    ytr = torch.randint(0, 20, (2000,), generator=g)
    yte = torch.randint(0, 20, (300,), generator=g)
    xtr = centers[ytr] + 0.3 * torch.randn(2000, 24, generator=g)
    xte = centers[yte] + 0.3 * torch.randn(300, 24, generator=g)
    assert A.knn_dictionary(xtr, ytr, xte, yte)["top1"] > 0.95
    r = A.learned_inversion(xtr, ytr, xte, yte, hidden=64, epochs=10, lr=3e-3, log=False)
    assert r["top1"] > 0.95


class _ToyProposer:
    def __init__(self, V):
        self.V = V

    def topk(self, prefix, k):
        return torch.randperm(self.V, generator=torch.Generator().manual_seed(len(prefix)))[:k]


@pytest.mark.parametrize("stage,layer", [("res_attn", 1), ("res_mlp", 0), ("gate", 2), ("logp", 1)])
def test_vocab_matching_recovers_tiny(tiny, stage, layer):
    seqs = [torch.randint(0, TINY.vocab, (10,), generator=torch.Generator().manual_seed(9)).tolist()]
    r = A.vocab_matching(tiny, seqs, stage, layer, k=8, proposer=_ToyProposer(TINY.vocab), chunk=100, log=False,
                         tau=1e-3, n_public=1)  # logp at position 0 is softmax over one key: carries nothing
    assert r["top1"] == 1.0


@pytest.mark.skipif(os.environ.get("PGW_SM_REAL") != "1" or q.qwen05_path() is None,
                    reason="set PGW_SM_REAL=1 with Qwen2.5-0.5B-Instruct cached")
def test_real_qwen_forward_and_masked_exactness():
    from transformers import AutoModelForCausalLM

    w = q.load_qwen()
    m = AutoModelForCausalLM.from_pretrained(q.qwen05_path(), dtype=torch.float32).eval()
    ids = torch.tensor([9707, 11, 1879, 374, 264, 1273, 315, 279, 2885, 13])
    with torch.no_grad():
        ref = m(ids[None]).logits[0]
    out = q.forward(w, ids)
    assert (ref - out).abs().max() < 1e-3
    ms = inv.MaskedStages({("rmsnorm1", 3), ("silu_mul", 3), ("softmax", 3), ("rmsnorm2", 7)}, w.cfg.eps, seed=1)
    assert (q.forward(w, ids, stage_fn=ms) - out).abs().max() < 1e-3


def test_vocab_dictionary_tiny(tiny):
    gen = torch.Generator().manual_seed(4)
    pre = [1, 2]
    ids = torch.arange(TINY.vocab)
    cache = q.prefix_cache(tiny, torch.tensor(pre), 2)
    x = q.candidates_stage(tiny, cache, ids, len(pre), "res_attn", 1)
    views = A.view_canon("res_attn", x, gen)
    r = A.vocab_dictionary(tiny, pre, "res_attn", 1, views, ids, chunk=64)
    assert r["top1"] > 0.99  # float16 table


def test_translate_span_ranks():
    from structured_masks import theory_checks as tc

    # circulant ranks over F_p: affine -> 2, square -> 3, cube -> 4 (Theorem 6's exponential-polynomial case)
    p = 31
    z = list(range(p))
    assert tc._polygcd_rank(z, p, p) == 2
    assert tc._polygcd_rank([(v * v) % p for v in z], p, p) == 3
    assert tc._polygcd_rank([(v ** 3) % p for v in z], p, p) == 4
    assert tc._polygcd_rank([1] + [0] * (p - 1), p, p) == p  # a delta: all translates independent
    # over R: exp has a 1-dimensional translate span, x^2 a 3-dimensional one, SiLU keeps growing
    assert tc.real_rank(torch.exp, n=100, lo=-3, hi=3)["tol1e-08"] == 1
    assert tc.real_rank(lambda t: t * t, n=100)["tol1e-08"] == 3
    r = tc.real_rank(torch.nn.functional.silu, n=200)
    assert r["tol1e-12"] > r["tol0.0001"] > 3


def test_agm_epsilon_monotone():
    from structured_masks import dp_tradeoff as dp

    e1, e2 = dp.agm_epsilon(1.0, 1.0), dp.agm_epsilon(1.0, 4.0)
    assert e1 > e2 > 0
    assert abs(dp.agm_delta(e1, 1.0, 1.0) - 1e-6) < 1e-7
