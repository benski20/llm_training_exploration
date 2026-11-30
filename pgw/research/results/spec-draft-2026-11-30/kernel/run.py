"""Training-free speculative decoding for Qwen2.5-7B-Instruct on 2xT4 (fp16): target forward passes per answer.
Greedy, MAX_NEW new tokens. Settings: plain greedy (reference), HF assisted generation with a 0.5B / 1.5B draft
(constant k, and HF's heuristic schedule), prompt-lookup decoding. Counts target and draft forward calls with hooks.
Writes /kaggle/working/results.json after every setting."""
import subprocess, sys, os, json, time, re, gc

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.46.2", "accelerate>=0.34"], check=True)

import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

T0 = time.time()
BUDGET_S = 60 * 60          # stop starting new settings after this
MAX_NEW = 384
N_GSM = 20
OUT = "/kaggle/working/results.json"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
TARGET = "Qwen/Qwen2.5-7B-Instruct"

PARA = ("The Industrial Revolution, which began in Britain in the late eighteenth century, transformed economies that "
        "had been based on agriculture and handicrafts into economies based on large-scale industry, mechanized "
        "manufacturing, and the factory system. New machines, new power sources, and new ways of organizing work made "
        "existing industries more productive and efficient. Textile production was among the first to change: the "
        "spinning jenny, the water frame and the power loom multiplied the output of a single worker many times over. "
        "Steam engines, improved by James Watt in the 1770s, freed factories from the need to sit beside rivers and "
        "powered the railways that, from the 1830s, cut travel times and shipping costs dramatically. Cities grew "
        "quickly as workers moved from the countryside, often into crowded and unsanitary housing, and child labour "
        "was common until reform laws in the mid nineteenth century restricted it.")
CODE = '''def parse_config(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, value = line.split("=", 1)
            cfg[key.strip()] = value.strip()
    return cfg'''
EMAIL = ("Hi team, quick update: the Q3 launch of the billing dashboard is moving from September 12 to September 26 "
         "because the payments API migration needs two more weeks of testing. Marketing should hold the announcement "
         "email, and support should keep the old FAQ live until the 26th. Let me know by Friday if this breaks any of "
         "your plans. Thanks, Dana")
CHAT = [
    "Explain how a hash table works and why lookups are O(1) on average.",
    "Explain the difference between TCP and UDP to a junior developer.",
    "What causes the seasons on Earth? Give a clear explanation.",
    "Explain what a p-value is, and one common way people misinterpret it.",
    "Write a polite email to my landlord asking to fix a leaking kitchen faucet that has been dripping for a week.",
    "Write a short professional email declining a job offer while keeping the door open for the future.",
    "Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation, with a docstring and two examples.",
    "Write a SQL query that returns the top 5 customers by total order amount from tables customers(id, name) and orders(id, customer_id, amount).",
    "Write a bash script that finds all .log files older than 7 days in /var/log/myapp and deletes them, printing each file name.",
    "Give me five tips for improving sleep quality, with one sentence of explanation each.",
    "Compare electric cars and hybrid cars in terms of cost, range and environmental impact.",
    "Write a haiku about autumn and then explain the imagery you used.",
    "Summarize the following paragraph in three bullet points:\n\n" + PARA,
    "Summarize the following paragraph in two sentences, then list the inventions it mentions:\n\n" + PARA,
    "Summarize this email in one sentence and list the action items for each team:\n\n" + EMAIL,
    "Rewrite this email to be more formal, keeping all dates and details:\n\n" + EMAIL,
    "Add type hints and a docstring to this Python function, and return the full updated function:\n\n" + CODE,
    "Refactor this function so it also ignores inline comments after a '#' and raises a ValueError on lines without '='. Show the full code:\n\n" + CODE,
    "Explain what this code does, line by line:\n\n" + CODE,
    "Translate this paragraph into simple English for a 10-year-old:\n\n" + PARA,
]

res = {"meta": {"target": TARGET, "max_new": MAX_NEW, "transformers": transformers.__version__, "dtype": "float16",
                "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
       "settings": {}, "skipped": []}


def save():
    res["meta"]["elapsed_s"] = time.time() - T0
    json.dump(res, open(OUT, "w"), indent=1)


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


def extract(text):
    b = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    s = b[-1] if b else text
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", "").replace("$", ""))
    return float(m[-1]) if m else None


ds = load_dataset("openai/gsm8k", "main", split="test").select(range(N_GSM))
WORK = {"gsm8k": [(r["question"] + SUFFIX, float(r["answer"].split("####")[-1].replace(",", "").strip())) for r in ds],
        "chat": [(p, None) for p in CHAT]}

tok = AutoTokenizer.from_pretrained(TARGET)
ngpu = torch.cuda.device_count()
target = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.float16, device_map="auto",
                                              max_memory={0: "11GiB", 1: "14GiB"} if ngpu > 1 else None).eval()
res["meta"]["hf_device_map_devices"] = sorted({str(v) for v in target.hf_device_map.values()})
CNT = {"target": 0, "draft": 0}
target.register_forward_pre_hook(lambda m, a: CNT.__setitem__("target", CNT["target"] + 1))
eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
log("target loaded", res["meta"]["hf_device_map_devices"])

DRAFTS = {}


def get_draft(name):
    if name not in DRAFTS:
        for k in list(DRAFTS):
            del DRAFTS[k]
        gc.collect(); torch.cuda.empty_cache()
        d = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to("cuda:0").eval()
        # Qwen2.5 0.5B/1.5B pad the embedding to 151936 rows, 7B to 152064; same tokenizer. HF only uses
        # config.vocab_size to decide whether tokenizers differ, so align it (greedy verify = argmax of target logits).
        d.config.vocab_size = target.config.vocab_size
        d.register_forward_pre_hook(lambda m, a: CNT.__setitem__("draft", CNT["draft"] + 1))
        DRAFTS[name] = d
    return DRAFTS[name]


REF = {}


def run_setting(sname, kind, k=None, draft_name=None, schedule="constant", conf=0.0):
    rows = {}
    for wl, items in WORK.items():
        out = []
        for i, (prompt, gold) in enumerate(items):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                          return_tensors="pt").to("cuda:0")
            kw = dict(max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                      eos_token_id=eos, pad_token_id=tok.eos_token_id, attention_mask=torch.ones_like(ids))
            if kind == "assist":
                d = get_draft(draft_name)
                d.generation_config.num_assistant_tokens = k
                d.generation_config.num_assistant_tokens_schedule = schedule
                if hasattr(d.generation_config, "assistant_confidence_threshold"):
                    d.generation_config.assistant_confidence_threshold = conf
                kw["assistant_model"] = d
            elif kind == "pld":
                kw["prompt_lookup_num_tokens"] = k
            CNT["target"] = CNT["draft"] = 0
            torch.cuda.synchronize(); t = time.time()
            with torch.no_grad():
                g = target.generate(ids, **kw)
            torch.cuda.synchronize(); dt = time.time() - t
            gen = g[0, ids.shape[1]:].tolist()
            n = len(gen)
            hit_cap = n >= MAX_NEW and not any(x in eos for x in gen)
            rec = {"i": i, "prompt_tokens": ids.shape[1], "new_tokens": n, "target_passes": CNT["target"],
                   "draft_passes": CNT["draft"], "wall_s": round(dt, 2), "hit_cap": hit_cap}
            if gold is not None:
                rec["correct"] = (lambda v: v is not None and abs(v - gold) < 1e-4)(
                    extract(tok.decode(gen, skip_special_tokens=True)))
            key = (wl, i)
            if sname == "greedy":
                REF[key] = gen
                rec["text"] = tok.decode(gen, skip_special_tokens=True)
                rec["identical"] = True
            else:
                ref = REF.get(key)
                rec["identical"] = ref == gen
                if ref is not None and ref != gen:
                    rec["first_diff"] = next((j for j, (a, b) in enumerate(zip(ref, gen)) if a != b), min(len(ref), len(gen)))
                    rec["len_ref"] = len(ref)
            out.append(rec)
            log(sname, wl, i, f"tok={n} passes={CNT['target']} tpp={n / max(1, CNT['target']):.2f} "
                f"draft={CNT['draft']} {dt:.1f}s ident={rec['identical']}")
        rows[wl] = out
    nt = lambda r: sum(x["new_tokens"] for x in r)
    np_ = lambda r: sum(x["target_passes"] for x in r)
    summ = {wl: {"n": len(r), "tokens_per_answer": nt(r) / len(r), "passes_per_answer": np_(r) / len(r),
                 "tokens_per_pass": nt(r) / max(1, np_(r)),
                 "draft_passes_per_answer": sum(x["draft_passes"] for x in r) / len(r),
                 "identical": sum(x["identical"] for x in r), "hit_cap": sum(x["hit_cap"] for x in r),
                 "wall_s_per_answer": sum(x["wall_s"] for x in r) / len(r),
                 **({"correct": sum(x.get("correct", False) for x in r)} if wl == "gsm8k" else {})}
            for wl, r in rows.items()}
    res["settings"][sname] = {"kind": kind, "k": k, "draft": draft_name, "schedule": schedule, "conf": conf,
                              "summary": summ, "rows": rows}
    save()
    log("DONE", sname, json.dumps(summ))


D05, D15 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
PLAN = [
    ("greedy", "plain", {}),
    ("draft05_k5", "assist", dict(k=5, draft_name=D05)),
    ("draft05_k3", "assist", dict(k=3, draft_name=D05)),
    ("draft05_k8", "assist", dict(k=8, draft_name=D05)),
    ("draft05_heuristic", "assist", dict(k=5, draft_name=D05, schedule="heuristic", conf=0.4)),
]
for sname, kind, kw in PLAN:
    if time.time() - T0 > BUDGET_S:
        res["skipped"].append(sname); save(); log("SKIP (budget)", sname); continue
    try:
        run_setting(sname, kind, **kw)
    except Exception as e:
        import traceback; traceback.print_exc()
        res["settings"][sname] = {"error": repr(e)}; save()
log("ALL DONE")
