#!/usr/bin/env python3
"""Cheap healing recipes for converting a sequential chat model to parallel attention+MLP blocks (full or partial).

Research script for ``research/reviews/parallel-conversion.md`` (training recipes). It reuses the shared harness
``benchmarks/depth_prune_heal.py`` (data, teacher answers, perplexity, chat agreement, multiple choice, the
``make_parallel`` conversion) so the numbers compare with the other depth/parallel studies. One process per GPU; the
Kaggle builder (``benchmarks/kaggle/build_parallel.py``) runs one *lane* (model + variants) per GPU. ``--smoke`` runs a
tiny random model on the CPU.

A parallel block computes ``x + attn(n1 x) + mlp(n2 x)`` (one sequential non-linear stop) instead of
``h = x + attn(n1 x); h + mlp(n2 h)`` (two). Converting ``n`` of ``L`` layers gives ``2L - n`` stops, ``2L - n + 1``
trips per pass (the harness's convention: stops + 1, fused schedules, client non-linearities).

Variant names (``-`` separated tokens, any order):

* ``c<pct>``: convert that percentage of the layers, least sensitive first (``c0`` = the original, ``c100`` = all);
  sensitivity of layer ``l`` = mean over tokens of ``||n2(h) - n2(h + attn)|| / ||n2(h + attn)||`` (the MLP-input
  change when the MLP reads the layer input instead of the post-attention residual), measured on the teacher;
  ``rout``: rank by the MLP-*output* change relative to the residual instead;
* ``full``: every weight trainable except the embeddings (the earlier recipe), student fp32;
* ``lora<r>``: rank-``r`` adapters on q/k/v/o/gate/up/down plus trainable RMSNorm gains, frozen fp16 base;
* ``qlora<r>``: the same on a frozen base fake-quantized to NF4 (blocks of 64, absmax; QLoRA's 4-bit format,
  simulated: the memory saving is not realized here, the quality effect of training against a 4-bit base is),
  merged afterwards into the *original* weights;
* ``hs<w>``: add ``w`` x the hidden-state matching loss (relative squared error of every layer's output residual);
* ``prog<k>``: progressive conversion in ``k`` stages (the least sensitive layers first), budget split evenly;
* ``m<min>``: healing budget in minutes (time-based warmup + cosine schedule); ``lr<x>``: peak learning rate.

After healing the adapters are merged into plain weights (``W + s B A``); every healed model is evaluated merged in
fp16 (perplexity, chat agreement/KL vs the original, MMLU / ARC / HellaSwag subsets) and again after an int8 pack
simulation (``int8_sim``: every decoder linear and the LM head per-row int8 as ``pgw.core.ring.quantize_weight_rows``
does, with the preceding RMSNorm gain folded into the columns first as the fused schedules do, and 12-bit per-token
activations at every linear input).

Outputs (``--out``): ``result_<variant>.json`` per variant, ``sensitivity.json``, ``log.txt``.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_prune_heal as dph  # noqa: E402  (the shared harness)

T0 = time.time()
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def log(msg: str) -> None:
    dph.log(msg)


# ---- chat template (Qwen3: answer without the thinking block, as a chat app would) ------------------------------
_orig_chat_ids = dph.chat_ids


def chat_ids(tok, prompt: str, answer: list[int] | None = None) -> tuple[list[int], int]:
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    p = tok(s, add_special_tokens=False)["input_ids"]
    return p + (answer or []), len(p)


dph.chat_ids = chat_ids


# ---- LoRA ---------------------------------------------------------------------------------------------------
def nf4_fake(w: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Dequantized NF4 (QLoRA's 4-bit NormalFloat, absmax per block of ``block`` input elements)."""
    m, n = w.shape
    wf = w.float().reshape(m, -1, block) if n % block == 0 else w.float().reshape(m, 1, n)
    amax = wf.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    lv = NF4.to(w.device)
    out = torch.empty_like(wf)
    for s in range(0, wf.shape[0], 256):  # chunked nearest-level search keeps memory small
        x = wf[s:s + 256] / amax[s:s + 256]
        idx = (x.unsqueeze(-1) - lv).abs().argmin(-1)
        out[s:s + 256] = lv[idx] * amax[s:s + 256]
    return out.reshape(m, n).to(w.dtype)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_autocast_enabled():
            return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale
        return self.base(x) + (F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale).to(x.dtype)

    @torch.no_grad()
    def merged_weight(self, w0: torch.Tensor | None = None) -> torch.Tensor:
        w = (self.base.weight if w0 is None else w0).float()
        return (w + self.scale * (self.B @ self.A)).to(self.base.weight.dtype)


def add_lora(model, r: int, alpha: float, nf4: bool) -> list[LoRALinear]:
    mods = []
    for layer in dph._layers(model):
        for parent in (layer.self_attn, layer.mlp):
            for name in PROJ:
                lin = getattr(parent, name, None)
                if isinstance(lin, nn.Linear):
                    if nf4:
                        lin.weight.data = nf4_fake(lin.weight.data)
                    w = LoRALinear(lin, r, alpha)
                    setattr(parent, name, w)
                    mods.append(w)
    return mods


@torch.no_grad()
def merge_lora(model, teacher=None) -> None:
    """Replace every LoRALinear by a plain Linear with the merged weight (``teacher``: merge into its weights)."""
    tl = dph._layers(teacher) if teacher is not None else None
    for li, layer in enumerate(dph._layers(model)):
        for pname in ("self_attn", "mlp"):
            parent = getattr(layer, pname)
            for name in PROJ:
                m = getattr(parent, name, None)
                if isinstance(m, LoRALinear):
                    w0 = getattr(getattr(tl[li], pname), name).weight if tl is not None else None
                    m.base.weight.data = m.merged_weight(w0)
                    setattr(parent, name, m.base)


# ---- int8 pack simulation -------------------------------------------------------------------------------------
def _q8_rows(w: torch.Tensor, gain: torch.Tensor | None) -> torch.Tensor:
    wf = w.double() * (gain.double()[None, :] if gain is not None else 1.0)
    amax = wf.abs().amax(1, keepdim=True)
    sw = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.round(wf / sw).clamp(-127, 127) * sw
    if gain is not None:
        q = q / gain.double()[None, :]
    return q.to(w.dtype)


def _act_hook(bits: int):
    qmax = 2 ** (bits - 1) - 1

    def pre(mod, args):
        x = args[0]
        xf = x.float()
        sx = xf.abs().amax(-1, keepdim=True).clamp_min(1e-30) / qmax
        return (torch.round(xf / sx).clamp(-qmax, qmax) * sx).to(x.dtype),
    return pre


@torch.no_grad()
def int8_sim(model, act_bits: int = 12) -> list:
    """In place: per-row int8 weights (norm gain folded) + per-token activations at every linear (merged model)."""
    hooks = []
    for layer in dph._layers(model):
        g1 = layer.input_layernorm.weight
        pn = layer.post_attention_layernorm
        g2 = (pn.norm if isinstance(pn, dph._ParallelNorm) else pn).weight
        for name in ("q_proj", "k_proj", "v_proj"):
            lin = getattr(layer.self_attn, name)
            lin.weight.data = _q8_rows(lin.weight.data, g1.data.float())
        for name in ("gate_proj", "up_proj"):
            lin = getattr(layer.mlp, name)
            lin.weight.data = _q8_rows(lin.weight.data, g2.data.float())
        for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
            lin.weight.data = _q8_rows(lin.weight.data, None)
        for parent, names in ((layer.self_attn, PROJ[:4]), (layer.mlp, PROJ[4:])):
            for name in names:
                hooks.append(getattr(parent, name).register_forward_pre_hook(_act_hook(act_bits)))
    head = model.get_output_embeddings()
    gfin = model.model.norm.weight.data.float()
    newh = nn.Linear(head.in_features, head.out_features, bias=False, device=head.weight.device,
                     dtype=head.weight.dtype)
    newh.weight.data = _q8_rows(head.weight.data, gfin)  # untied copy: the embedding lookup stays plain
    model.lm_head = newh
    hooks.append(newh.register_forward_pre_hook(_act_hook(act_bits)))
    return hooks


# ---- sensitivity ranking --------------------------------------------------------------------------------------
@torch.no_grad()
def sensitivity(teacher, batches: list[torch.Tensor]) -> dict:
    """Per layer: MLP-input change and MLP-output change (relative to the residual) of the parallel conversion."""
    layers = dph._layers(teacher)
    L = len(layers)
    acc_in = [0.0] * L
    acc_out = [0.0] * L
    store: dict[int, dict] = {}
    hooks = []
    for i, layer in enumerate(layers):
        def pre(mod, args, kwargs, i=i):
            store.setdefault(i, {})["x"] = (args[0] if args else kwargs["hidden_states"]).float()

        def post_attn_pre(mod, args, i=i):
            store[i]["h"] = args[0].float()

        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(layer.post_attention_layernorm.register_forward_pre_hook(post_attn_pre))
    dev = next(teacher.parameters()).device
    for x in batches:
        store.clear()
        teacher(input_ids=x.to(dev))
        for i, layer in enumerate(layers):
            xs, hs = store[i]["x"], store[i]["h"]
            norm = layer.post_attention_layernorm
            n_x, n_h = norm(xs.to(norm.weight.dtype)).float(), norm(hs.to(norm.weight.dtype)).float()
            acc_in[i] += float(((n_x - n_h).norm(dim=-1) / n_h.norm(dim=-1).clamp_min(1e-6)).mean())
            m_x = layer.mlp(n_x.to(norm.weight.dtype)).float()
            m_h = layer.mlp(n_h.to(norm.weight.dtype)).float()
            acc_out[i] += float(((m_x - m_h).norm(dim=-1) / (hs + m_h).norm(dim=-1).clamp_min(1e-6)).mean())
    for h in hooks:
        h.remove()
    n = len(batches)
    s_in = [v / n for v in acc_in]
    s_out = [v / n for v in acc_out]
    return {"mlp_input_change": s_in, "mlp_output_change_rel_residual": s_out,
            "order_in": sorted(range(L), key=lambda i: s_in[i]),
            "order_out": sorted(range(L), key=lambda i: s_out[i])}


# ---- variants -------------------------------------------------------------------------------------------------
def parse_variant(v: str) -> dict:
    spec = {"name": v, "conv": 100, "mode": "lora", "r": 64, "hs": 0.0, "prog": 1, "min": 20.0, "lr": None,
            "rank": "in"}
    for t in re.sub(r"(lr[\d.]+e)-(\d)", r"\1M\2", v).split("-"):  # "lr1e-3": the exponent's minus is not a separator
        t = t.replace("eM", "e-")
        if m := re.fullmatch(r"c(\d+)", t):
            spec["conv"] = int(m[1])
        elif t == "full":
            spec["mode"] = "full"
        elif m := re.fullmatch(r"(q?lora)(\d+)", t):
            spec["mode"], spec["r"] = m[1], int(m[2])
        elif m := re.fullmatch(r"hs([\d.]+)", t):
            spec["hs"] = float(m[1])
        elif m := re.fullmatch(r"prog(\d+)", t):
            spec["prog"] = int(m[1])
        elif m := re.fullmatch(r"m([\d.]+)", t):
            spec["min"] = float(m[1])
        elif m := re.fullmatch(r"lr([\d.e-]+)", t):
            spec["lr"] = float(m[1])
        elif t == "rout":
            spec["rank"] = "out"
        else:
            raise SystemExit(f"unknown variant token {t!r} in {v!r}")
    if spec["lr"] is None:
        spec["lr"] = 5e-5 if spec["mode"] == "full" else 3e-4
    return spec


def convert_set(sens: dict, L: int, spec: dict) -> list[int]:
    order = sens["order_out" if spec["rank"] == "out" else "order_in"]
    return sorted(order[: round(L * spec["conv"] / 100)])


# ---- healing --------------------------------------------------------------------------------------------------
def heal(student, teacher, train: torch.Tensor, spec: dict, args, stages: list[list[int]] | None) -> dict:
    """Distillation (KL(teacher||student), every position, full vocabulary) [+ hidden-state matching], time-based
    warmup + cosine schedule over ``spec['min']`` minutes; ``stages``: layer sets converted at equal time fractions."""
    dev = next(student.parameters()).device
    tdev = next(teacher.parameters()).device
    student.train()
    if dev.type == "cuda":
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(student, "enable_input_require_grads") and spec["mode"] != "full":
            student.enable_input_require_grads()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=spec["lr"], betas=(0.9, 0.95), weight_decay=0.0)
    budget = spec["min"] * 60
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    mb, acc = args.micro_batch, args.accum
    perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(1))
    pos, step, hist, hs_hist = 0, 0, [], []
    conv_done: set[int] = set()
    t0 = time.time()
    use_hs = spec["hs"] > 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0 or (args.max_steps and step >= args.max_steps):
            break
        if stages is not None:
            k = min(len(stages) - 1, int(frac * len(stages)))
            new = [i for i in stages[k] if i not in conv_done]
            if new:
                dph.make_parallel(student, new)
                conv_done.update(new)
                log(f"  stage {k + 1}/{len(stages)} at {frac * 100:.0f}% of the budget: +{len(new)} layers -> "
                    f"{len(conv_done)} parallel")
        wf = min(1.0, frac / 0.05)
        lr_f = wf * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = spec["lr"] * max(lr_f, 0.02)
        opt.zero_grad(set_to_none=True)
        tot = tot_hs = 0.0
        for _ in range(acc):
            if pos + mb > len(perm):
                pos = 0
            x = train[perm[pos:pos + mb]].to(dev)
            pos += mb
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                ot = teacher(input_ids=x.to(tdev), output_hidden_states=use_hs)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                os_ = student(input_ids=x, output_hidden_states=use_hs)
            ls, lt = os_.logits, ot.logits.to(dev)
            V = ls.shape[-1]
            ls2, lt2 = ls.reshape(-1, V), lt.reshape(-1, V)
            n = ls2.shape[0]
            loss = 0.0
            for c in range(0, n, 1024):
                s_ = F.log_softmax(ls2[c:c + 1024].float(), -1)
                t_ = F.log_softmax(lt2[c:c + 1024].float(), -1)
                loss = loss + F.kl_div(s_, t_, log_target=True, reduction="sum") / n
            kl = float(loss)
            if use_hs:  # every layer's output residual (hidden_states[1:L]); the last entry is post-norm in HF
                hl = 0.0
                hs_s, hs_t = os_.hidden_states[1:-1], ot.hidden_states[1:-1]
                for a, b in zip(hs_s, hs_t):
                    b = b.to(dev).float()
                    hl = hl + ((a.float() - b).pow(2).sum(-1) / b.pow(2).sum(-1).clamp_min(1e-6)).mean()
                hl = hl / max(1, len(hs_s))
                loss = loss + spec["hs"] * hl
                tot_hs += float(hl) / acc
            scaler.scale(loss / acc).backward()
            tot += kl / acc
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        hist.append(tot)
        hs_hist.append(tot_hs)
        if step % 50 == 1:
            tps = step * acc * mb * train.shape[1] / (time.time() - t0)
            log(f"  heal {spec['name']} step {step} ({frac * 100:.0f}%) kl {tot:.4f} hs {tot_hs:.4f} "
                f"lr {opt.param_groups[0]['lr']:.2e} {tps:.0f} tok/s")
    if dev.type == "cuda":
        student.gradient_checkpointing_disable()
    student.eval()
    w = max(1, min(50, len(hist) // 5))
    return {"steps": step, "tokens": step * acc * mb * train.shape[1], "kl_first": hist[0] if hist else None,
            "kl_last": sum(hist[-w:]) / w if hist else None, "hs_last": sum(hs_hist[-w:]) / w if hist else None,
            "minutes": (time.time() - t0) / 60, "trainable_M": sum(p.numel() for p in params) / 1e6,
            "kl_curve": hist[:: max(1, len(hist) // 40)]}


# ---- lanes ----------------------------------------------------------------------------------------------------
def load(args, dtype, dev):
    from transformers import AutoModelForCausalLM

    if args.smoke:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(vocab_size=args.smoke_vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                          max_position_embeddings=2048)
        torch.manual_seed(0)
        return Qwen2ForCausalLM(cfg).to(dtype).to(dev)
    try:
        m = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                                 attn_implementation="sdpa")
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype,
                                                 attn_implementation="sdpa")
    return m.to(dev)


def prepare(args, tok, dev) -> dict:
    """Training mix, evaluation sets, sensitivity (cached per model in ``--cache``; one lane prepares, others wait)."""
    import random

    sep = tok.eos_token_id
    if args.smoke:
        rnd = random.Random(0)
        words = "the a model layer token round trip client provider mask attention gate norm".split()
        docs = [" ".join(rnd.choice(words) for _ in range(1500)) for _ in range(args.n_fineweb + args.n_ppl_docs)]
        chat_train_p = [f"Tell me about item {i}." for i in range(args.n_chat_train)]
        chat_eval_p = [f"Explain topic {i} briefly." for i in range(args.n_chat_eval)]
    else:
        docs = dph.fineweb_docs(args.n_fineweb + args.n_ppl_docs)
        chat_train_p = dph.ultrachat_prompts("train_sft", args.n_chat_train, seed=1)
        chat_eval_p = dph.ultrachat_prompts("test_sft", args.n_chat_eval, seed=2)
    ppl_docs, train_docs = docs[: args.n_ppl_docs], docs[args.n_ppl_docs:]
    ppl_data = torch.stack([torch.tensor(t[: args.seq_len]) for t in
                            (tok(d, add_special_tokens=False)["input_ids"] for d in ppl_docs) if len(t) >= args.seq_len])
    teacher = load(args, torch.float16 if dev.startswith("cuda") else torch.float32, dev).eval()
    log(f"teacher answers for {len(chat_train_p)} train + {len(chat_eval_p)} eval prompts")
    ans_eval = dph.teacher_answers(teacher, tok, chat_eval_p, args.answer_tokens, args.gen_batch)
    ans_train = dph.teacher_answers(teacher, tok, chat_train_p, args.answer_tokens, args.gen_batch)
    chat_eval = [chat_ids(tok, p, a) for p, a in zip(chat_eval_p, ans_eval)]
    chat_train = [chat_ids(tok, p, a)[0] for p, a in zip(chat_train_p, ans_train)]
    web = [tok(d, add_special_tokens=False)["input_ids"] for d in train_docs]
    n_chat_tok = sum(len(c) for c in chat_train)
    random.Random(3).shuffle(web)
    web_keep, acc_ = [], 0
    for w in web:
        web_keep.append(w)
        acc_ += len(w)
        if acc_ > 2 * n_chat_tok:
            break
    train = torch.cat([dph.pack(chat_train, args.seq_len, sep), dph.pack(web_keep, args.seq_len, sep)])
    log(f"train: {len(train)} x {args.seq_len} tokens ({n_chat_tok / 1e6:.2f}M chat, {acc_ / 1e6:.2f}M FineWeb-Edu)")
    mc = {}
    if not args.smoke and args.n_mc > 0:
        try:
            mc = dph.mc_sets(args.n_mc)
        except Exception as exc:
            log(f"multiple-choice sets failed to load: {type(exc).__name__}: {exc}")
    calib = [ppl_data[i:i + 2] for i in range(0, min(16, len(ppl_data)), 2)]
    sens = sensitivity(teacher, calib)
    log("sensitivity (MLP-input change) per layer: " + " ".join(f"{v:.3f}" for v in sens["mlp_input_change"]))
    log("order (least sensitive first): " + str(sens["order_in"]) + " | by output change: " + str(sens["order_out"]))
    return {"ev": {"ppl": ppl_data, "bs": 4, "chat": chat_eval, "mc": mc, "sample_prompts": chat_eval_p[:3],
                   "sample_tokens": 96},
            "train": train, "sens": sens}  # the teacher loaded here is freed on return


def get_shared(args, tok, dev) -> dict:
    os.makedirs(args.cache, exist_ok=True)
    key = re.sub(r"[^A-Za-z0-9]+", "_", args.model if not args.smoke else "smoke")
    path = os.path.join(args.cache, f"shared_{key}.pt")
    with open(path + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if not os.path.exists(path):
            shared = prepare(args, tok, dev)
            torch.save(shared, path)
        else:
            log(f"using prepared data {path}")
        fcntl.flock(lf, fcntl.LOCK_UN)
    return torch.load(path, weights_only=False)


def quick_eval(model, teacher, ev) -> dict:
    model.eval()
    return {"ppl_fineweb": dph.ppl(model, ev["ppl"], ev["bs"]), "chat": dph.chat_agreement(model, teacher, ev["chat"])}


def fmt(r: dict) -> str:
    s = f"ppl {r['ppl_fineweb']:.3f} top1 {r['chat']['top1_agree']:.4f} kl {r['chat']['kl']:.4f}"
    return s + "".join(f" {k} {r[k]:.3f}" for k in ("mmlu", "arc_easy", "arc_challenge", "hellaswag") if k in r)


def run_variant(spec: dict, args, tok, teacher, shared, dev) -> dict:
    L = teacher.config.num_hidden_layers
    sens, ev = shared["sens"], shared["ev"]
    conv = convert_set(sens, L, spec)
    stops = 2 * L - len(conv)
    rec = {"variant": spec["name"], "spec": spec, "model": args.model, "revision": args.revision, "layers": L,
           "converted": conv, "n_converted": len(conv), "stops": stops, "trips_fused": stops + 1}
    log(f"variant {spec['name']} ({args.model}): {len(conv)}/{L} layers parallel {conv} -> {stops + 1} trips")
    te = time.time()
    if spec["conv"] == 0:
        st = load(args, torch.float16 if dev.startswith("cuda") else torch.float32, dev)
        rec["after"] = dph.evaluate(st, teacher, tok, ev, spec["name"])
        int8_sim(st)
        rec["after_int8"] = quick_eval(st, teacher, ev)
        log(f"  {spec['name']} int8: {fmt(rec['after_int8'])}")
        rec["eval_minutes"] = (time.time() - te) / 60
        return rec
    full = spec["mode"] == "full"
    st = load(args, torch.float32 if (full or not dev.startswith("cuda")) else torch.float16, dev)
    for p in st.parameters():
        p.requires_grad_(False)
    if full:
        for n_, p in st.named_parameters():
            if "embed_tokens" not in n_ and "lm_head" not in n_:
                p.requires_grad_(True)
    else:
        add_lora(st, spec["r"], alpha=spec["r"], nf4=spec["mode"] == "qlora")
        for n_, p in st.named_parameters():
            if "norm" in n_ and p.ndim == 1:  # RMSNorm gains (and Qwen3's q/k norms) trainable, kept in fp32
                p.data = p.data.float()
                p.requires_grad_(True)
    stages = None
    if spec["prog"] > 1:
        order = [i for i in sens["order_out" if spec["rank"] == "out" else "order_in"] if i in conv]
        k = spec["prog"]
        stages = [order[: math.ceil(len(order) * (j + 1) / k)] for j in range(k)]
    else:
        dph.make_parallel(st, conv)
        rec["before"] = quick_eval(st, teacher, ev)
        log(f"  {spec['name']} no heal: {fmt(rec['before'])}")
    rec["heal"] = heal(st, teacher, shared["train"], spec, args, stages)
    log(f"  healed in {rec['heal']['minutes']:.1f} min, {rec['heal']['tokens'] / 1e6:.2f}M tokens, kl "
        f"{rec['heal']['kl_first']:.3f} -> {rec['heal']['kl_last']:.3f}")
    te = time.time()
    if spec["mode"] == "qlora":
        rec["as_trained_nf4"] = quick_eval(st, teacher, ev)
        log(f"  {spec['name']} as trained (NF4 base + adapter): {fmt(rec['as_trained_nf4'])}")
        merge_lora(st, teacher)  # into the original weights
    elif not full:
        merge_lora(st)
    if full:
        st = st.half() if dev.startswith("cuda") else st
    else:
        for p in st.parameters():
            p.data = p.data.to(next(teacher.parameters()).dtype)
    rec["after"] = dph.evaluate(st, teacher, tok, ev, spec["name"] + " (healed, merged)")
    int8_sim(st)
    rec["after_int8"] = quick_eval(st, teacher, ev)
    log(f"  {spec['name']} merged + int8: {fmt(rec['after_int8'])}")
    rec["eval_minutes"] = (time.time() - te) / 60
    del st
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--variants", default="c0;c100-lora64-m20")
    ap.add_argument("--out", default="out_parallel")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-fineweb", type=int, default=12000)
    ap.add_argument("--n-chat-train", type=int, default=2500)
    ap.add_argument("--n-chat-eval", type=int, default=150)
    ap.add_argument("--n-ppl-docs", type=int, default=200)
    ap.add_argument("--n-mc", type=int, default=400)
    ap.add_argument("--answer-tokens", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--deadline-min", type=float, default=0, help="skip variants that would end after this")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-vocab", type=int, default=151936)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.cache = args.cache or args.out
    dph.LOG = open(os.path.join(args.out, "log.txt"), "a")
    from transformers import AutoTokenizer

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct" if args.smoke else args.model,
                                        revision=None if args.smoke else args.revision)
    log(f"lane {args.model} on {dev} (gpu {os.environ.get('CUDA_VISIBLE_DEVICES', '-')}): {args.variants}")
    shared = get_shared(args, tok, dev)
    with open(os.path.join(args.out, f"sensitivity_{re.sub(r'[^A-Za-z0-9]+', '_', args.model)}.json"), "w") as f:
        json.dump(shared["sens"], f, indent=1)
    teacher = load(args, torch.float16 if dev.startswith("cuda") else torch.float32, dev).eval()
    vlist = [v for v in args.variants.split(";") if v]
    specs = {v: parse_variant(v) for v in vlist}  # every name parsed before any GPU time is spent
    for v in vlist:
        spec = specs[v]
        if args.deadline_min and (time.time() - T0) / 60 + spec["min"] * (spec["conv"] > 0) + 8 > args.deadline_min:
            log(f"skip {v}: would pass the lane deadline")
            continue
        try:
            rec = run_variant(spec, args, tok, teacher, shared, dev)
        except Exception as exc:  # one failing variant must not cost the lane
            import traceback

            log(f"variant {v} failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            continue
        key = re.sub(r"[^A-Za-z0-9]+", "_", args.model.split("/")[-1])
        with open(os.path.join(args.out, f"result_{key}_{v}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
    log("lane done")


if __name__ == "__main__":
    main()
