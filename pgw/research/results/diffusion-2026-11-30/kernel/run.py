"""Dream-7B (diffusion) vs Qwen2.5-7B-Instruct (AR) on a fixed GSM8K subset: accuracy, passes, rows, wall time.
Plaintext models, fp16 on 2xT4 via device_map="auto". Writes /kaggle/working/results.json incrementally."""
import subprocess, sys, os, json, time, re, gc, shutil

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.46.2", "accelerate>=0.34"], check=True)

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from datasets import load_dataset

T0 = time.time()
N_Q = 20
RUN_QWEN = True  # @@RUN_QWEN@@
STEPS = [32, 64]  # @@STEPS@@
GEN_LEN = 256
QWEN_MAX = 256
OUT = "/kaggle/working/results.json"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

res = {"meta": {"n_q_requested": N_Q, "gen_len": GEN_LEN, "steps": STEPS, "qwen_max_new": QWEN_MAX,
                "dtype": "float16", "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
       "qwen": [], "dream": []}


def save():
    res["meta"]["elapsed_s"] = time.time() - T0
    json.dump(res, open(OUT, "w"), indent=1)


def norm_num(s):
    s = s.replace(",", "").replace("$", "").strip()
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    v = float(m[-1])
    return v


def extract(text):
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if b:
        v = norm_num(b[-1])
        if v is not None:
            return v
    return norm_num(text)


ds = load_dataset("openai/gsm8k", "main", split="test").select(range(N_Q))
qs = [(r["question"], float(r["answer"].split("####")[-1].replace(",", "").strip())) for r in ds]


def correct(text, gold):
    v = extract(text)
    return v is not None and abs(v - gold) < 1e-4


# ---------------- Qwen2.5-7B-Instruct AR greedy ----------------
QW = "Qwen/Qwen2.5-7B-Instruct"
if RUN_QWEN:
    tok = AutoTokenizer.from_pretrained(QW)
    model = AutoModelForCausalLM.from_pretrained(QW, torch_dtype=torch.float16, device_map="auto")
    model.eval()
    for i, (q, gold) in enumerate(qs):
        msgs = [{"role": "user", "content": q + SUFFIX}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to("cuda:0")
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=QWEN_MAX, do_sample=False, temperature=None, top_p=None, top_k=None)
        torch.cuda.synchronize(); dt = time.time() - t
        gen = out[0, ids.shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        rec = {"i": i, "prompt_len": ids.shape[1], "gen_tokens": int(gen.shape[0]), "wall_s": dt,
               "correct": correct(text, gold), "gold": gold, "pred": extract(text), "hit_cap": int(gen.shape[0]) >= QWEN_MAX}
        if i < 3:
            rec["text"] = text
        res["qwen"].append(rec)
        print("qwen", i, rec["correct"], rec["gen_tokens"], f"{dt:.1f}s", flush=True)
        save()
    del model; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct"), ignore_errors=True)
    res["meta"]["qwen_done_s"] = time.time() - T0; save()

# ---------------- Dream-v0-Instruct-7B diffusion ----------------
DR = "Dream-org/Dream-v0-Instruct-7B"
tok = AutoTokenizer.from_pretrained(DR, trust_remote_code=True)
model = AutoModel.from_pretrained(DR, torch_dtype=torch.float16, trust_remote_code=True, device_map="auto")
model.eval()
eos_ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
dream_t0 = time.time()
prompts = []
for q, gold in qs:
    enc = tok.apply_chat_template([{"role": "user", "content": q + SUFFIX}], return_tensors="pt", return_dict=True,
                                  add_generation_prompt=True)
    prompts.append((enc.input_ids.to("cuda:0"), enc.attention_mask.to("cuda:0"), gold))
for steps in STEPS:
    for i, (ids, am, gold) in enumerate(prompts):
        nfe = [0]

        def hook(step, x, logits):
            if step is not None:
                nfe[0] += 1
            return x
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            out = model.diffusion_generate(ids, attention_mask=am, max_new_tokens=GEN_LEN, output_history=False,
                                           return_dict_in_generate=True, steps=steps, temperature=0.0,
                                           alg="entropy", alg_temp=0.0, generation_tokens_hook_func=hook)
        torch.cuda.synchronize(); dt = time.time() - t
        gen = out.sequences[0, ids.shape[1]:].tolist()
        n_content = next((k for k, tkn in enumerate(gen) if tkn in eos_ids), len(gen))
        text = tok.decode(gen[:n_content], skip_special_tokens=True)
        rec = {"i": i, "steps": steps, "nfe": nfe[0], "prompt_len": ids.shape[1], "seq_len": int(out.sequences.shape[1]),
               "content_tokens": n_content, "wall_s": dt, "correct": correct(text, gold), "gold": gold,
               "pred": extract(text)}
        if i < 3:
            rec["text"] = text
        res["dream"].append(rec)
        print("dream", i, steps, rec["correct"], n_content, f"{dt:.1f}s", flush=True)
    res["meta"].setdefault("dream_settings_done", []).append(steps)
    save()
res["meta"]["done"] = True
save()
print("total", time.time() - T0)
