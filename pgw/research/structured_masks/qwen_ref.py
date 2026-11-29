"""A minimal, explicit Qwen2 / Llama forward pass (float32, CPU) for the structured-mask study.

Why not just Hugging Face: the attacks need (1) the exact input of every non-linear stage (the server's view under
a structured mask), (2) a cheap "append one candidate token to a cached prefix and run only the first l layers"
step for the vocabulary-matching attack, and (3) the ability to evaluate a stage *on its masked view* and decode
it, to show the best-case scheme is exact. All three are a few lines here. `tests/` checks this forward against
transformers' own Qwen2 on the real 0.5B checkpoint (when cached) and on a tiny random config.

Stages (per layer l), in the order the data flows:
  * ``res_attn``: the residual entering ``input_layernorm`` (RMSNorm input),
  * ``logp``: per head, the attention log-probabilities of the current query over keys 0..t
    (= the pre-softmax scores up to the per-row shift softmax ignores),
  * ``res_mlp``: the residual entering ``post_attention_layernorm``,
  * ``gate`` / ``up``: the MLP pre-activations (SiLU(gate) * up).
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, field

import torch

STAGES = ("res_attn", "logp", "res_mlp", "gate", "up")


@dataclass
class Cfg:
    d: int
    inter: int
    n_layers: int
    n_heads: int
    n_kv: int
    vocab: int
    eps: float = 1e-6
    theta: float = 1e6
    qkv_bias: bool = True

    @property
    def hd(self) -> int:
        return self.d // self.n_heads


@dataclass
class Weights:
    cfg: Cfg
    emb: torch.Tensor  # [V, d]
    layers: list = field(default_factory=list)  # dicts
    norm: torch.Tensor | None = None
    head: torch.Tensor | None = None  # [V, d] (tied: emb)


def qwen05_path() -> str | None:
    hub = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots")
    c = sorted(glob.glob(os.path.join(hub, "*", "model.safetensors")))
    return os.path.dirname(c[0]) if c else None


def load_qwen(path: str | None = None) -> Weights:
    from safetensors.torch import load_file

    path = path or qwen05_path()
    if path is None:
        raise FileNotFoundError("Qwen2.5-0.5B-Instruct is not in the local HF cache")
    conf = json.load(open(os.path.join(path, "config.json")))
    cfg = Cfg(conf["hidden_size"], conf["intermediate_size"], conf["num_hidden_layers"],
              conf["num_attention_heads"], conf["num_key_value_heads"], conf["vocab_size"],
              conf["rms_norm_eps"], conf["rope_theta"], True)
    sd = {k: v.float() for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
    p = "model."
    w = Weights(cfg, sd[p + "embed_tokens.weight"])
    for i in range(cfg.n_layers):
        q = f"{p}layers.{i}."
        w.layers.append(dict(
            g1=sd[q + "input_layernorm.weight"], g2=sd[q + "post_attention_layernorm.weight"],
            wq=sd[q + "self_attn.q_proj.weight"], bq=sd[q + "self_attn.q_proj.bias"],
            wk=sd[q + "self_attn.k_proj.weight"], bk=sd[q + "self_attn.k_proj.bias"],
            wv=sd[q + "self_attn.v_proj.weight"], bv=sd[q + "self_attn.v_proj.bias"],
            wo=sd[q + "self_attn.o_proj.weight"],
            wg=sd[q + "mlp.gate_proj.weight"], wu=sd[q + "mlp.up_proj.weight"], wd=sd[q + "mlp.down_proj.weight"]))
    w.norm = sd[p + "norm.weight"]
    w.head = sd.get("lm_head.weight", w.emb)
    return w


def weights_from_hf(m) -> Weights:
    """Share the tensors of a loaded transformers Qwen2ForCausalLM (no copy): one model in memory for both the
    reference forward and the attacker's next-token proposer."""
    c = m.config
    cfg = Cfg(c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads,
              c.num_key_value_heads, c.vocab_size, c.rms_norm_eps, getattr(c, "rope_theta", None) or
              c.rope_parameters["rope_theta"], True)
    mm = m.model
    w = Weights(cfg, mm.embed_tokens.weight.data)
    for L in mm.layers:
        a, f = L.self_attn, L.mlp
        w.layers.append(dict(
            g1=L.input_layernorm.weight.data, g2=L.post_attention_layernorm.weight.data,
            wq=a.q_proj.weight.data, bq=a.q_proj.bias.data, wk=a.k_proj.weight.data, bk=a.k_proj.bias.data,
            wv=a.v_proj.weight.data, bv=a.v_proj.bias.data, wo=a.o_proj.weight.data,
            wg=f.gate_proj.weight.data, wu=f.up_proj.weight.data, wd=f.down_proj.weight.data))
    w.norm = mm.norm.weight.data
    w.head = m.lm_head.weight.data
    return w


def load_qwen_shared(path: str | None = None):
    """(Weights, HF model) sharing storage."""
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(path or qwen05_path(), dtype=torch.float32).eval()
    return weights_from_hf(m), m


def random_weights(cfg: Cfg, seed: int = 0) -> Weights:
    g = torch.Generator().manual_seed(seed)

    def r(*s, scale=0.08):
        return torch.randn(*s, generator=g) * scale

    d, I, hd = cfg.d, cfg.inter, cfg.hd
    w = Weights(cfg, r(cfg.vocab, d, scale=1.0))
    for _ in range(cfg.n_layers):
        w.layers.append(dict(
            g1=1 + r(d, scale=0.3), g2=1 + r(d, scale=0.3),
            wq=r(cfg.n_heads * hd, d), bq=r(cfg.n_heads * hd), wk=r(cfg.n_kv * hd, d), bk=r(cfg.n_kv * hd),
            wv=r(cfg.n_kv * hd, d), bv=r(cfg.n_kv * hd), wo=r(d, cfg.n_heads * hd),
            wg=r(I, d), wu=r(I, d), wd=r(d, I)))
    w.norm = 1 + r(d, scale=0.3)
    w.head = w.emb
    return w


def rmsnorm(x: torch.Tensor, g: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if g is None else y * g


def rope_cs(cfg: Cfg, pos: torch.Tensor):
    inv = 1.0 / (cfg.theta ** (torch.arange(0, cfg.hd, 2, dtype=torch.float64) / cfg.hd))
    f = pos.double()[:, None] * inv[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos().float(), emb.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x [..., T, hd]; cos/sin [T, hd]
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos + rot * sin


# ---------------------------------------------------------------------------------------------------------------
# Stage hooks: a "stage function" may replace how a non-linear stage is computed (e.g. on a masked view). The
# default evaluates the true function. Signature: fn(stage, layer, x) -> y for 'rmsnorm1'/'rmsnorm2' (x -> x/rms),
# 'softmax' (scores [H, T, S] -> probs), 'silu_mul' ((gate, up) -> silu(gate) * up).
# ---------------------------------------------------------------------------------------------------------------

def default_stage(stage, layer, x, eps=1e-6):
    if stage in ("rmsnorm1", "rmsnorm2"):
        return rmsnorm(x, None, eps)
    if stage == "softmax":
        return torch.softmax(x, -1)
    if stage == "silu_mul":
        g, u = x
        return torch.nn.functional.silu(g) * u
    raise ValueError(stage)


def forward(w: Weights, ids: torch.Tensor, capture: dict | None = None, upto: int | None = None,
            stage_fn=None, logits: bool = True, pre_layer=None):
    """Full-sequence causal forward of one sequence ``ids`` [T].

    ``capture``: dict layer -> set of stage names; filled in place as capture[(stage, layer)] = tensor.
    ``upto``: run only layers < upto (no logits). ``stage_fn`` replaces the non-linear stages (see above).
    ``pre_layer(i, h) -> h`` may modify the residual entering layer i (noise injection).
    Returns logits [T, V] (or the residual after ``upto`` layers).
    """
    cfg = w.cfg
    T = ids.shape[0]
    sf = stage_fn or (lambda s, l, x: default_stage(s, l, x, cfg.eps))
    h = w.emb[ids]
    cos, sin = rope_cs(cfg, torch.arange(T))
    mask = torch.full((T, T), float("-inf")).triu(1)
    want = capture.get("want", {}) if capture is not None else {}
    L = cfg.n_layers if upto is None else upto
    for i in range(L):
        p = w.layers[i]
        ws = want.get(i, ())
        if pre_layer is not None:
            h = pre_layer(i, h)
        if "res_attn" in ws:
            capture[("res_attn", i)] = h.clone()
        x = sf("rmsnorm1", i, h) * p["g1"]
        q = (x @ p["wq"].T + p["bq"]).view(T, cfg.n_heads, cfg.hd).transpose(0, 1)
        k = (x @ p["wk"].T + p["bk"]).view(T, cfg.n_kv, cfg.hd).transpose(0, 1)
        v = (x @ p["wv"].T + p["bv"]).view(T, cfg.n_kv, cfg.hd).transpose(0, 1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = cfg.n_heads // cfg.n_kv
        k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        s = q @ k.transpose(1, 2) / math.sqrt(cfg.hd) + mask
        pr = sf("softmax", i, s)
        if "logp" in ws:
            capture[("logp", i)] = torch.log_softmax(s, -1)
        a = (pr @ v).transpose(0, 1).reshape(T, cfg.d)
        h = h + a @ p["wo"].T
        if "res_mlp" in ws:
            capture[("res_mlp", i)] = h.clone()
        x = sf("rmsnorm2", i, h) * p["g2"]
        gate, up = x @ p["wg"].T, x @ p["wu"].T
        if "gate" in ws:
            capture[("gate", i)] = gate.clone()
        if "up" in ws:
            capture[("up", i)] = up.clone()
        h = h + sf("silu_mul", i, (gate, up)) @ p["wd"].T
    if upto is not None or not logits:
        return h
    return rmsnorm(h, w.norm, cfg.eps) @ w.head.T


# ---------------------------------------------------------------------------------------------------------------
# Incremental step for the vocabulary-matching attack: a KV cache of a prefix, then B candidate next tokens at
# once, run through layers < upto; returns the requested stage input for each candidate.
# ---------------------------------------------------------------------------------------------------------------

def prefix_cache(w: Weights, ids: torch.Tensor, upto: int):
    """K, V (after RoPE) per layer for the prefix ``ids`` [T]: list of (k [n_kv, T, hd], v [n_kv, T, hd])."""
    cfg = w.cfg
    T = ids.shape[0]
    cache = []
    if T == 0:
        return [(torch.zeros(cfg.n_kv, 0, cfg.hd), torch.zeros(cfg.n_kv, 0, cfg.hd)) for _ in range(upto)]
    h = w.emb[ids]
    cos, sin = rope_cs(cfg, torch.arange(T))
    mask = torch.full((T, T), float("-inf")).triu(1)
    for i in range(upto):
        p = w.layers[i]
        x = rmsnorm(h, p["g1"], cfg.eps)
        q = (x @ p["wq"].T + p["bq"]).view(T, cfg.n_heads, cfg.hd).transpose(0, 1)
        k = (x @ p["wk"].T + p["bk"]).view(T, cfg.n_kv, cfg.hd).transpose(0, 1)
        v = (x @ p["wv"].T + p["bv"]).view(T, cfg.n_kv, cfg.hd).transpose(0, 1)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        cache.append((k, v))
        rep = cfg.n_heads // cfg.n_kv
        kk, vv = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        pr = torch.softmax(q @ kk.transpose(1, 2) / math.sqrt(cfg.hd) + mask, -1)
        a = (pr @ vv).transpose(0, 1).reshape(T, cfg.d)
        h = h + a @ p["wo"].T
        x = rmsnorm(h, p["g2"], cfg.eps)
        h = h + (torch.nn.functional.silu(x @ p["wg"].T) * (x @ p["wu"].T)) @ p["wd"].T
    return cache


def candidates_stage(w: Weights, cache, cand: torch.Tensor, pos: int, stage: str, layer: int) -> torch.Tensor:
    """Stage input at ``layer`` for each candidate token in ``cand`` [B] placed at position ``pos`` after the
    cached prefix. Returns [B, dim] (``logp``: [B, n_heads, pos + 1])."""
    cfg = w.cfg
    B = cand.shape[0]
    h = w.emb[cand]  # [B, d]
    cos, sin = rope_cs(cfg, torch.tensor([pos]))
    rep = cfg.n_heads // cfg.n_kv
    for i in range(layer + 1):
        p = w.layers[i]
        if stage == "res_attn" and i == layer:
            return h
        x = rmsnorm(h, p["g1"], cfg.eps)
        q = apply_rope((x @ p["wq"].T + p["bq"]).view(B, cfg.n_heads, 1, cfg.hd), cos, sin)
        k = apply_rope((x @ p["wk"].T + p["bk"]).view(B, cfg.n_kv, 1, cfg.hd), cos, sin)
        v = (x @ p["wv"].T + p["bv"]).view(B, cfg.n_kv, 1, cfg.hd)
        kc, vc = cache[i]  # [n_kv, T, hd]; GQA without materialising the per-candidate cache
        qg = q.view(B, cfg.n_kv, rep, cfg.hd)
        s_c = torch.einsum("bgrd,gtd->bgrt", qg, kc)
        s_o = torch.einsum("bgrd,bgd->bgr", qg, k.view(B, cfg.n_kv, cfg.hd))[..., None]
        s = torch.cat([s_c, s_o], -1).reshape(B, cfg.n_heads, -1) / math.sqrt(cfg.hd)  # [B, H, pos+1]
        if stage == "logp" and i == layer:
            return torch.log_softmax(s, -1)
        pr = torch.softmax(s, -1).view(B, cfg.n_kv, rep, -1)
        a = torch.einsum("bgrt,gtd->bgrd", pr[..., :-1], vc) + pr[..., -1:] * v.view(B, cfg.n_kv, 1, cfg.hd)
        a = a.reshape(B, cfg.d)
        h = h + a @ p["wo"].T
        if stage == "res_mlp" and i == layer:
            return h
        x = rmsnorm(h, p["g2"], cfg.eps)
        gate, up = x @ p["wg"].T, x @ p["wu"].T
        if stage == "gate" and i == layer:
            return gate
        if stage == "up" and i == layer:
            return up
        h = h + (torch.nn.functional.silu(gate) * up) @ p["wd"].T
    raise ValueError((stage, layer))
