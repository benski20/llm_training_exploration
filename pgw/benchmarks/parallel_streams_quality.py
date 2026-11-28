"""Quality of parallel answer streams by prompting only (consumer-parallel-streams review, item 1).

Compares, on small Qwen2.5 instruct models on CPU (plain HF transformers, no pgw), a normal sequential answer with:

* **Skeleton-of-Thought (SoT, Ning et al. 2023)** in the KV-sharing form pgw runs: the model writes a short numbered
  outline; each point is then expanded in its own branch, every branch being the outline conversation plus one more
  user turn ("Now write point i ...") so all branches share the outline's KV prefix and differ only in a short
  suffix. The answer is the points in order.
* **Self-consistency (Wang et al. 2022)** for reasoning: K sampled answers decoded together, majority vote.

Metrics (judge-free):

* lists / how-tos / multi-part questions: coverage of hand-written reference points (each point a set of keyword
  regexes; a point counts when any regex matches the answer, case-insensitive), answer tokens, redundancy (share of
  repeated word 4-grams);
* reasoning: exact match of the last number in the answer;
* code (MBPP test split): the assembled code passes the task's three asserts (subprocess, 10 s timeout).

Also records, per item, the token counts the speed model needs: the sequential answer's tokens, the outline's
tokens, the branch suffix tokens and each branch's tokens (``consumer_parallel_streams_numbers.py --lengths``).

    HF_HUB_OFFLINE=1 python benchmarks/parallel_streams_quality.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --dtype bfloat16 --out benchmarks/results/parallel_streams/quality_qwen25_15b.jsonl
    python benchmarks/parallel_streams_quality.py --report benchmarks/results/parallel_streams/quality_*.jsonl

Resumable: items already in ``--out`` are skipped.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SKELETON = ("You're an organizer responsible for only giving the skeleton (not the full content) for answering the "
            "question. Provide the skeleton in a list of points (numbered 1., 2., 3., etc.) to answer the question. "
            "Instead of writing a full sentence, each skeleton point should be very short with only 3~5 words. "
            "Generally, the skeleton should have 3~8 points.\n\nQuestion: {q}")
EXPAND = ("Now write one point of the answer in full, in 2-4 sentences. Write only that point, not the other points. "
          "The point is: {i}. {p}")
#: the "short" variant (what ``pgw.engine.skeleton`` runs by default): the instructions sit in a system message that
#: every request shares (the client's KV prefix cache keeps it), and a branch's suffix is only "Expand point i: p."
SYSTEM_SHORT = ("When the user asks a question, first reply with only the skeleton of the answer: a numbered list (1., "
                "2., 3., ...) of 3 to 8 very short points of 3-5 words each, without the full content. When the user "
                "then says 'Expand point N', write only point N in full, in 2-4 sentences, without the other points.")
EXPAND_SHORT = "Expand point {i}: {p}"
NUM_HINT = " Give the final answer as a single number on the last line."
CODE_HINT = " Write a Python function. Your code should pass this test:\n{test}"

# ---- the task set ------------------------------------------------------------------------------------------------
# Reference points: [label, [regex, ...]]; a point is covered when any regex matches (case-insensitive).
TASKS: list[dict[str, Any]] = [
    # lists
    {"id": "list-energy", "cat": "list", "q": "What are the most effective ways to reduce energy use at home?",
     "ref": [["insulation", [r"insulat", r"draft", r"seal"]], ["thermostat", [r"thermostat", r"heating", r"temperature"]],
             ["lighting", [r"\bled\b", r"light ?bulb", r"lighting"]], ["appliances", [r"appliance", r"energy star", r"efficient"]],
             ["unplug/standby", [r"unplug", r"standby", r"phantom", r"power strip"]], ["windows", [r"window"]],
             ["water heating", [r"water heater", r"hot water", r"shower"]], ["solar", [r"solar", r"renewable"]]]},
    {"id": "list-sleep", "cat": "list", "q": "Give tips for getting better sleep.",
     "ref": [["schedule", [r"schedule", r"same time", r"routine", r"consistent"]], ["screens", [r"screen", r"phone", r"blue light", r"electronic"]],
             ["caffeine", [r"caffeine", r"coffee"]], ["alcohol", [r"alcohol"]], ["environment", [r"dark", r"quiet", r"cool", r"bedroom", r"environment"]],
             ["exercise", [r"exercis", r"physical activity"]], ["relax", [r"relax", r"meditat", r"breath"]], ["naps", [r"nap"]],
             ["meals", [r"heavy meal", r"eat", r"food"]]]},
    {"id": "list-interview", "cat": "list", "q": "How should I prepare for a job interview?",
     "ref": [["research company", [r"research", r"company"]], ["practice questions", [r"practi[cs]e", r"common question", r"mock"]],
             ["dress", [r"dress", r"attire", r"outfit", r"cloth"]], ["questions to ask", [r"ask (them|the interviewer|questions)", r"questions to ask", r"your own questions"]],
             ["resume", [r"r[eé]sum[eé]", r"\bcv\b"]], ["arrive on time", [r"on time", r"early", r"punctual"]],
             ["examples/STAR", [r"star method", r"example", r"achievement"]], ["job description", [r"job description", r"role", r"requirements"]],
             ["follow up", [r"follow[- ]up", r"thank[- ]you"]]]},
    {"id": "list-learnlang", "cat": "list", "q": "What are good strategies for learning a new language?",
     "ref": [["daily practice", [r"daily", r"consisten", r"every day", r"regular"]], ["speaking", [r"speak", r"conversation"]],
             ["native/exchange", [r"native", r"exchange", r"tutor"]], ["apps", [r"\bapps?\b", r"duolingo", r"software"]],
             ["media", [r"movie", r"music", r"podcast", r"tv", r"show", r"film"]], ["vocabulary", [r"vocabular", r"flashcard", r"words"]],
             ["grammar", [r"grammar"]], ["immersion/travel", [r"immers", r"travel"]], ["reading", [r"read"]], ["mistakes", [r"mistake"]]]},
    {"id": "list-security", "cat": "list", "q": "What should I do to keep my online accounts secure?",
     "ref": [["strong passwords", [r"strong password", r"complex", r"long password"]], ["unique", [r"unique", r"reuse", r"different password"]],
             ["password manager", [r"password manager"]], ["2FA", [r"two[- ]factor", r"2fa", r"multi[- ]factor", r"mfa"]],
             ["phishing", [r"phishing", r"suspicious (link|email)"]], ["updates", [r"updat", r"patch"]],
             ["public wifi", [r"wi-?fi", r"public network", r"vpn"]], ["monitor", [r"monitor", r"activity", r"alert"]],
             ["backup codes/recovery", [r"recovery", r"backup"]]]},
    {"id": "list-stress", "cat": "list", "q": "List healthy ways to cope with stress.",
     "ref": [["exercise", [r"exercis", r"physical", r"walk"]], ["sleep", [r"sleep"]], ["mindfulness", [r"meditat", r"mindful", r"breath"]],
             ["social", [r"friend", r"family", r"social", r"talk to"]], ["diet", [r"diet", r"eat", r"nutrition"]],
             ["time management", [r"time management", r"prioriti", r"organi[sz]"]], ["hobbies", [r"hobb", r"enjoy"]],
             ["professional help", [r"therap", r"professional", r"counsel"]], ["limit substances", [r"alcohol", r"caffeine", r"substance"]]]},
    {"id": "list-garden", "cat": "list", "q": "What are the key things a beginner needs to know to start a vegetable garden?",
     "ref": [["sunlight", [r"sun"]], ["soil", [r"soil", r"compost"]], ["watering", [r"water"]], ["choose plants", [r"choos", r"select", r"easy"]],
             ["location/space", [r"location", r"space", r"spot", r"site"]], ["pests", [r"pest", r"insect", r"bug"]],
             ["season/timing", [r"season", r"timing", r"frost", r"climate"]], ["start small", [r"start small", r"small"]],
             ["weeding/mulch", [r"weed", r"mulch"]], ["fertilizer", [r"fertili[sz]"]]]},
    {"id": "list-remote", "cat": "list", "q": "What are the advantages and disadvantages of working from home?",
     "ref": [["no commute", [r"commut"]], ["flexibility", [r"flexib"]], ["cost savings", [r"sav(e|ing)", r"cost", r"money"]],
             ["isolation", [r"isolat", r"lonel"]], ["distractions", [r"distract"]], ["work-life boundary", [r"work-life", r"boundar", r"balance"]],
             ["communication", [r"communicat", r"collaborat"]], ["productivity", [r"productiv"]], ["environment/space", [r"office space", r"workspace", r"set ?up"]]]},
    # how-tos
    {"id": "how-tire", "cat": "howto", "q": "How do I change a flat tire on a car?",
     "ref": [["safe location", [r"safe", r"flat surface", r"level", r"hazard"]], ["parking brake", [r"parking brake", r"handbrake", r"emergency brake"]],
             ["tools/spare", [r"spare", r"jack", r"lug wrench", r"tire iron"]], ["loosen lug nuts", [r"loosen"]], ["jack up", [r"jack (up|the car)", r"raise", r"lift"]],
             ["remove tire", [r"remove", r"take off"]], ["mount spare", [r"mount", r"put on", r"place the spare", r"install"]],
             ["tighten star", [r"tighten", r"star pattern", r"criss"]], ["lower", [r"lower"]], ["check pressure", [r"pressure", r"inflat"]]]},
    {"id": "how-budget", "cat": "howto", "q": "How do I create a monthly personal budget?",
     "ref": [["income", [r"income", r"earn"]], ["track expenses", [r"track", r"expense", r"spending"]], ["categories", [r"categor"]],
             ["fixed vs variable", [r"fixed", r"variable"]], ["savings goal", [r"sav(e|ing)", r"goal"]], ["emergency fund", [r"emergency"]],
             ["debt", [r"debt", r"loan"]], ["tool/app", [r"app", r"spreadsheet", r"tool"]], ["review/adjust", [r"review", r"adjust", r"revisit"]],
             ["50/30/20", [r"50/30/20", r"50-30-20"]]]},
    {"id": "how-bread", "cat": "howto", "q": "How do I bake a basic loaf of bread at home?",
     "ref": [["ingredients", [r"flour", r"yeast", r"salt"]], ["activate yeast", [r"warm water", r"activate", r"proof"]], ["mix", [r"mix", r"combine"]],
             ["knead", [r"knead"]], ["first rise", [r"rise", r"double"]], ["shape", [r"shape"]], ["second rise", [r"second", r"again"]],
             ["preheat/bake", [r"preheat", r"bake", r"oven"]], ["temperature/time", [r"\d+ ?°", r"degrees", r"minutes"]], ["cool", [r"cool"]]]},
    {"id": "how-git", "cat": "howto", "q": "How do I start using Git for a new software project?",
     "ref": [["install", [r"install"]], ["config name/email", [r"config", r"user\.name", r"email"]], ["git init", [r"git init", r"initiali[sz]"]],
             ["add", [r"git add", r"stag"]], ["commit", [r"commit"]], ["remote", [r"remote", r"github", r"gitlab"]], ["push", [r"push"]],
             ["branch", [r"branch"]], ["gitignore", [r"gitignore", r"ignore"]], ["pull/clone", [r"pull", r"clone"]]]},
    {"id": "how-speech", "cat": "howto", "q": "How do I prepare and deliver a good speech?",
     "ref": [["audience", [r"audience"]], ["purpose/topic", [r"purpose", r"topic", r"message", r"goal"]], ["structure/outline", [r"structure", r"outline", r"introduction", r"conclusion"]],
             ["practice", [r"practi[cs]e", r"rehears"]], ["body language", [r"body language", r"eye contact", r"gesture", r"posture"]],
             ["voice/pace", [r"voice", r"pace", r"tone", r"slow"]], ["visuals", [r"visual", r"slide"]], ["nerves", [r"nerv", r"anxi", r"breath"]],
             ["stories/examples", [r"stor(y|ies)", r"example", r"anecdote"]], ["timing", [r"time limit", r"timing"]]]},
    {"id": "how-cv", "cat": "howto", "q": "How do I write a strong resume?",
     "ref": [["contact info", [r"contact"]], ["summary", [r"summary", r"objective", r"profile"]], ["experience", [r"experience", r"work history"]],
             ["achievements/quantify", [r"achievement", r"quantif", r"result", r"number", r"metric"]], ["skills", [r"skill"]],
             ["education", [r"education", r"degree"]], ["tailor", [r"tailor", r"customi[sz]", r"job description"]],
             ["keywords/ATS", [r"keyword", r"\bats\b", r"applicant tracking"]], ["concise/format", [r"concise", r"format", r"one page", r"length"]],
             ["proofread", [r"proofread", r"typo", r"error"]]]},
    # multi-part
    {"id": "multi-pyjava", "cat": "multi", "q": "Compare Python and Java in terms of typing, performance, syntax, and typical use cases.",
     "ref": [["python dynamic", [r"dynamic(ally)?[- ]typed", r"dynamic typing"]], ["java static", [r"static(ally)?[- ]typed", r"static typing"]],
             ["java faster/JIT", [r"jvm", r"jit", r"compiled", r"faster"]], ["python interpreted", [r"interpret"]],
             ["syntax verbose", [r"verbose", r"boilerplate"]], ["python readable/indentation", [r"indent", r"readab", r"concise"]],
             ["python use cases", [r"data science", r"machine learning", r"scripting", r"\bai\b"]], ["java use cases", [r"enterprise", r"android", r"backend", r"large-scale"]]]},
    {"id": "multi-photo", "cat": "multi", "q": "Explain photosynthesis: where it happens, what goes in, what comes out, and why it matters.",
     "ref": [["chloroplast", [r"chloroplast"]], ["chlorophyll", [r"chlorophyll"]], ["light", [r"light", r"sun"]], ["CO2", [r"carbon dioxide", r"co2", r"co₂"]],
             ["water", [r"water", r"h2o"]], ["glucose", [r"glucose", r"sugar"]], ["oxygen", [r"oxygen"]], ["food chain/energy", [r"food", r"energy", r"food chain"]],
             ["atmosphere/climate", [r"atmospher", r"climate", r"carbon"]]]},
    {"id": "multi-ww1", "cat": "multi", "q": "What were the main causes, key events, and consequences of World War I?",
     "ref": [["alliances", [r"alliance"]], ["militarism", [r"militar"]], ["nationalism", [r"nationalis"]], ["imperialism", [r"imperialis"]],
             ["Franz Ferdinand", [r"franz ferdinand", r"archduke", r"assassinat"]], ["trench/Somme/Verdun", [r"trench", r"somme", r"verdun", r"marne"]],
             ["US entry", [r"united states", r"america"]], ["Versailles", [r"versailles"]], ["League of Nations", [r"league of nations"]],
             ["empires fall", [r"collapse", r"ottoman", r"austro-hungarian", r"russian revolution", r"empire"]]]},
    {"id": "multi-ev", "cat": "multi", "q": "For electric cars, describe how they work, their environmental impact, their costs, and their main limitations.",
     "ref": [["battery", [r"batter"]], ["electric motor", [r"motor"]], ["charging", [r"charg"]], ["zero tailpipe", [r"tailpipe", r"emission"]],
             ["electricity source", [r"electricity (source|grid|generation)", r"renewable", r"grid", r"coal"]], ["battery production/mining", [r"mining", r"lithium", r"production"]],
             ["upfront cost", [r"upfront", r"purchase price", r"expensive", r"initial cost"]], ["lower running cost", [r"maintenance", r"fuel cost", r"running cost", r"cheaper"]],
             ["range", [r"range"]], ["charging infrastructure", [r"infrastructure", r"charging station"]]]},
    {"id": "multi-db", "cat": "multi", "q": "What is the difference between SQL and NoSQL databases, when should each be used, and give examples of each.",
     "ref": [["relational/tables", [r"relational", r"table"]], ["schema", [r"schema"]], ["ACID/transactions", [r"acid", r"transaction", r"consisten"]],
             ["scaling", [r"scal"]], ["flexible/unstructured", [r"flexib", r"unstructured", r"semi-structured"]], ["types (doc/kv/graph)", [r"document", r"key-value", r"graph", r"column"]],
             ["sql examples", [r"mysql", r"postgres", r"oracle", r"sql server", r"sqlite"]], ["nosql examples", [r"mongodb", r"cassandra", r"redis", r"dynamodb", r"couchdb"]],
             ["query language", [r"query", r"join"]]]},
    {"id": "multi-climate", "cat": "multi", "q": "What causes climate change, what are its effects, and what can individuals and governments do about it?",
     "ref": [["greenhouse gases", [r"greenhouse"]], ["fossil fuels", [r"fossil", r"coal", r"oil", r"gas"]], ["deforestation", [r"deforest", r"forest"]],
             ["temperature rise", [r"temperature", r"warming"]], ["sea level", [r"sea level", r"sea-level", r"ice"]], ["extreme weather", [r"extreme", r"drought", r"flood", r"storm", r"heat"]],
             ["individual actions", [r"individual", r"reduce", r"public transport", r"recycl"]], ["renewables", [r"renewable", r"solar", r"wind"]],
             ["policy/carbon price", [r"polic", r"carbon (tax|pric)", r"regulat", r"paris"]]]},
    # reasoning (number answers)
    {"id": "math-1", "cat": "reasoning", "q": "A store sells pencils at 3 for $1. Tom buys 27 pencils and pays with a $20 bill. How many dollars of change does he get?", "ans": 11},
    {"id": "math-2", "cat": "reasoning", "q": "A train leaves at 9:15 and arrives at 13:45. It travels at 80 km per hour. How many kilometres long is the trip?", "ans": 360},
    {"id": "math-3", "cat": "reasoning", "q": "Anna has twice as many apples as Ben. Ben has 5 more apples than Carl. Carl has 7 apples. How many apples do they have in total?", "ans": 43},
    {"id": "math-4", "cat": "reasoning", "q": "A rectangle is 3 times as long as it is wide. Its perimeter is 48 cm. What is its area in square centimetres?", "ans": 108},
    {"id": "math-5", "cat": "reasoning", "q": "A shirt costs $40. It is discounted by 25%, and then a 10% tax is added to the discounted price. What is the final price in dollars?", "ans": 33},
    {"id": "math-6", "cat": "reasoning", "q": "A farmer has chickens and cows. There are 20 animals and 56 legs in total. How many cows are there?", "ans": 8},
    {"id": "math-7", "cat": "reasoning", "q": "Sara reads 12 pages on Monday and each day she reads 3 more pages than the day before. How many pages has she read in total after Friday (5 days)?", "ans": 90},
    {"id": "math-8", "cat": "reasoning", "q": "A tank holds 500 litres. It is filled at 30 litres per minute while it leaks 5 litres per minute. Starting empty, how many minutes until it is full?", "ans": 20},
    {"id": "math-9", "cat": "reasoning", "q": "The average of four numbers is 15. Three of them are 10, 12 and 20. What is the fourth number?", "ans": 18},
    {"id": "math-10", "cat": "reasoning", "q": "A worker earns $18 per hour for the first 40 hours of a week and 1.5 times that rate for each extra hour. How many dollars does she earn in a 46-hour week?", "ans": 882},
    {"id": "math-11", "cat": "reasoning", "q": "If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need to make 100 widgets?", "ans": 5},
    {"id": "math-12", "cat": "reasoning", "q": "A book has 240 pages. Lisa read one third of it on Saturday and one quarter of the remaining pages on Sunday. How many pages are left to read?", "ans": 120},
]
CODE_IDS = (11, 12, 14, 16, 17, 18, 20, 23, 27, 29)


def load_code_tasks() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    hub = os.path.expanduser("~/.cache/huggingface/hub/datasets--google-research-datasets--mbpp/snapshots")
    found = glob.glob(f"{hub}/*/full/test-*.parquet")
    if found:
        f = found[0]
    else:  # not cached (a fresh GPU box): fetch the one parquet file
        from huggingface_hub import hf_hub_download

        f = hf_hub_download("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", repo_type="dataset")
    rows = {r["task_id"]: r for r in pq.read_table(f).to_pylist()}
    return [{"id": f"mbpp-{t}", "cat": "code", "q": rows[t]["text"], "tests": rows[t]["test_list"],
             "setup": rows[t]["test_setup_code"]} for t in CODE_IDS if t in rows]


# ---- metrics -----------------------------------------------------------------------------------------------------
def coverage(text: str, ref: list[list[Any]]) -> float:
    t = text.lower()
    return sum(1 for _, pats in ref if any(re.search(p, t) for p in pats)) / len(ref)


def redundancy(text: str) -> float:
    w = re.findall(r"[a-z0-9']+", text.lower())
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    if not grams:
        return 0.0
    c = collections.Counter(grams)
    return sum(v - 1 for v in c.values()) / len(grams)


def last_number(text: str) -> float | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    for n in reversed(nums):
        try:
            return float(n.replace(",", "").rstrip("."))
        except ValueError:
            continue
    return None


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return "\n\n".join(blocks)
    return "\n".join(ln for ln in text.splitlines() if ln.startswith(("def ", "    ", "import ", "from ", "\t", "class ")))


def run_tests(code: str, tests: list[str], setup: str) -> bool:
    src = "\n".join([setup or "", code, *tests]) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=10)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def parse_points(outline: str, k_max: int) -> list[str]:
    pts = []
    for ln in outline.splitlines():
        m = re.match(r"^\s*(?:\*\*)?(\d+)[.)]\s*(.+?)\s*$", ln)
        if m:
            p = m.group(2).strip().strip("*").strip()
            if p:
                pts.append(p[:80])
    return pts[:k_max]


# ---- generation --------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, model: str, dtype: str, threads: int, rep: float, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        self.m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype)).eval().to(device)
        self.device = device
        self.chat_kw = {"enable_thinking": False} if "qwen3" in model.lower() else {}
        self.rep = rep
        self.steps = 0

    def chat(self, msgs: list[dict[str, str]]) -> str:
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.chat_kw)

    def ntok(self, s: str) -> int:
        return len(self.tok(s, add_special_tokens=False).input_ids)

    def gen(self, prompts: list[str], max_new: int, sample: bool = False, seed: int = 0) -> list[tuple[str, int]]:
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        kw: dict[str, Any] = {"max_new_tokens": max_new, "repetition_penalty": self.rep,
                              "pad_token_id": self.tok.pad_token_id}
        if sample:
            torch.manual_seed(seed)
            kw.update(do_sample=True, temperature=0.7, top_p=0.9, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.m.generate(**enc, **kw)
        new = out[:, enc.input_ids.shape[1]:]
        self.steps += int(new.shape[1])
        res = []
        eos = {self.tok.eos_token_id, self.tok.pad_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        for row in new.tolist():
            n = 0
            for t in row:
                if t in eos:
                    n += 1  # the stop token is a decode pass too
                    break
                n += 1
            res.append((self.tok.decode(row[:n], skip_special_tokens=True).strip(), n))
        return res


def sot(r: Runner, q: str, k_max: int, outline_max: int, branch_max: int, variant: str = "long") -> dict[str, Any]:
    if variant == "short":
        msgs = [{"role": "system", "content": SYSTEM_SHORT}, {"role": "user", "content": q}]
    else:
        msgs = [{"role": "user", "content": SKELETON.format(q=q)}]
    expand = EXPAND_SHORT if variant == "short" else EXPAND
    (outline, o_tok), = r.gen([r.chat(msgs)], outline_max)
    pts = parse_points(outline, k_max)
    out: dict[str, Any] = {"outline": outline, "outline_tokens": o_tok, "points": pts}
    if len(pts) < 2:
        out.update(fallback=True, branches=[], branch_tokens=[], suffix_tokens=[], text=outline)
        return out
    conv = msgs + [{"role": "assistant", "content": outline}]
    prompts = [r.chat(conv + [{"role": "user", "content": expand.format(i=i + 1, p=p)}]) for i, p in enumerate(pts)]
    base = r.chat(conv)  # shared prefix ends where the next user turn starts
    shared = os.path.commonprefix(prompts)
    res = r.gen(prompts, branch_max)
    out.update(fallback=False, branches=[t for t, _ in res], branch_tokens=[n for _, n in res],
               shared_prefix_tokens=r.ntok(shared), outline_prompt_tokens=r.ntok(base),
               suffix_tokens=[r.ntok(p) - r.ntok(shared) for p in prompts],
               text="\n".join(f"{i + 1}. **{p}** {t}" for i, (p, (t, _)) in enumerate(zip(pts, res, strict=True))))
    return out


def run_item(r: Runner, t: dict[str, Any], a: argparse.Namespace) -> dict[str, Any]:
    q = t["q"] + (NUM_HINT if t["cat"] == "reasoning" else "")
    if t["cat"] == "code":
        q = t["q"] + CODE_HINT.format(test=t["tests"][0])
    t0 = time.time()
    p_seq = r.chat([{"role": "user", "content": q}])
    (seq, seq_tok), = r.gen([p_seq], a.seq_max)
    s = sot(r, q, a.k_max, a.outline_max, a.branch_max, a.variant)
    rec: dict[str, Any] = {"id": t["id"], "cat": t["cat"], "variant": a.variant, "prompt_tokens": r.ntok(p_seq), "seq_tokens": seq_tok,
                           "seq": seq, "sot": s}
    if t["cat"] in ("list", "howto", "multi"):
        rec["cov_seq"] = coverage(seq, t["ref"])
        rec["cov_sot"] = coverage(s["text"], t["ref"])
        rec["red_seq"] = redundancy(seq)
        rec["red_sot"] = redundancy(s["text"])
        rec["sot_tokens"] = int(s["outline_tokens"] + sum(s["branch_tokens"]))
    elif t["cat"] == "reasoning":
        rec["ok_seq"] = last_number(seq) == t["ans"]
        rec["ok_sot"] = last_number(s["text"]) == t["ans"]
        samples = r.gen([p_seq] * a.sc_k, a.seq_max, sample=True, seed=1)
        votes = [last_number(x) for x, _ in samples]
        top = collections.Counter(v for v in votes if v is not None).most_common(1)
        rec["sc_votes"] = votes
        rec["sc_tokens"] = [n for _, n in samples]
        rec["ok_sc"] = bool(top) and top[0][0] == t["ans"]
        rec["ok_sample1"] = votes[0] == t["ans"]
    else:
        rec["ok_seq"] = run_tests(extract_code(seq), t["tests"], t["setup"])
        rec["ok_sot"] = run_tests(extract_code(s["text"]) or s["text"], t["tests"], t["setup"])
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def report(paths: list[str]) -> None:
    for path in paths:
        recs = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
        print(f"\n## {path} ({len(recs)} items)")
        print("| category | n | metric | sequential | SoT (outline + parallel points) | self-consistency K |")
        print("|---|---|---|---|---|---|")
        for cat in ("list", "howto", "multi", "reasoning", "code"):
            rs = [x for x in recs if x["cat"] == cat]
            if not rs:
                continue
            n = len(rs)
            if cat in ("list", "howto", "multi"):
                cs = sum(x["cov_seq"] for x in rs) / n
                co = sum(x["cov_sot"] for x in rs) / n
                wins = sum(1 for x in rs if x["cov_sot"] > x["cov_seq"])
                ties = sum(1 for x in rs if x["cov_sot"] == x["cov_seq"])
                print(f"| {cat} | {n} | coverage | {cs:.2f} | {co:.2f} (SoT better {wins}, tie {ties}, worse "
                      f"{n - wins - ties}) | - |")
                print(f"| {cat} | {n} | redundancy (4-gram) | {sum(x['red_seq'] for x in rs) / n:.3f} | "
                      f"{sum(x['red_sot'] for x in rs) / n:.3f} | - |")
            else:
                sc = (f"{sum(1 for x in rs if x.get('ok_sc')) }/{n} (one sample {sum(1 for x in rs if x.get('ok_sample1'))}/{n})"
                      if cat == "reasoning" else "-")
                print(f"| {cat} | {n} | {'exact match' if cat == 'reasoning' else 'tests pass'} | "
                      f"{sum(1 for x in rs if x['ok_seq'])}/{n} | {sum(1 for x in rs if x['ok_sot'])}/{n} | {sc} |")
        lens = [x for x in recs if not x["sot"].get("fallback")]
        if lens:
            def mean(v: list[float]) -> float:
                return sum(v) / max(len(v), 1)
            print(f"\nlengths (items with >= 2 points, n={len(lens)}): sequential answer {mean([x['seq_tokens'] for x in lens]):.0f} "
                  f"tokens; outline {mean([x['sot']['outline_tokens'] for x in lens]):.0f}; points "
                  f"{mean([len(x['sot']['points']) for x in lens]):.1f}; branch {mean([mean(x['sot']['branch_tokens']) for x in lens]):.0f} "
                  f"(longest {mean([max(x['sot']['branch_tokens']) for x in lens]):.0f}); suffix "
                  f"{mean([max(x['sot']['suffix_tokens']) for x in lens]):.0f}; passes seq "
                  f"{mean([x['seq_tokens'] for x in lens]):.0f} vs SoT "
                  f"{mean([x['sot']['outline_tokens'] + 1 + max(x['sot']['branch_tokens']) for x in lens]):.0f}")


JUDGE = ("Below is a question and two answers. Judge which answer is more helpful, complete and accurate for the "
         "user. Ignore formatting and length unless it hurts the answer.\n\nQuestion: {q}\n\n[Answer A]\n{a}\n\n"
         "[Answer B]\n{b}\n\nWhich answer is better? Reply with a single letter, A or B.")


def judge(paths: list[str], model: str, dtype: str, device: str, out: str) -> None:
    """Pairwise preference of a larger local model, both orders (a win needs both): SoT vs sequential."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    kw: dict[str, Any] = {"device_map": "auto"} if device == "auto" else {}
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype), **kw).eval()
    if device != "auto":
        m = m.to(device)
    ia, ib = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    qs = {t["id"]: t["q"] for t in TASKS}
    res = []
    for path in paths:
        for ln in Path(path).read_text().splitlines():
            r = json.loads(ln)
            if r["cat"] not in ("list", "howto", "multi"):
                continue
            prefs = []
            for a, b, sot_is in ((r["seq"], r["sot"]["text"], "B"), (r["sot"]["text"], r["seq"], "A")):
                p = tok.apply_chat_template([{"role": "user", "content": JUDGE.format(q=qs[r["id"]], a=a, b=b)}],
                                            tokenize=False, add_generation_prompt=True)
                enc = tok(p, return_tensors="pt", add_special_tokens=False).to(m.device)
                with torch.no_grad():
                    lg = m(**enc).logits[0, -1].float()
                pick = "A" if lg[ia] > lg[ib] else "B"
                prefs.append(pick == sot_is)
            res.append({"src": path, "model": r.get("model"), "id": r["id"], "cat": r["cat"], "sot_wins": prefs,
                        "verdict": "sot" if all(prefs) else ("seq" if not any(prefs) else "tie")})
            print(res[-1], flush=True)
    Path(out).write_text("\n".join(json.dumps(x) for x in res) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="benchmarks/results/parallel_streams/quality.jsonl")
    ap.add_argument("--cats", default="list,howto,multi,reasoning,code")
    ap.add_argument("--seq-max", type=int, default=320)
    ap.add_argument("--outline-max", type=int, default=80)
    ap.add_argument("--branch-max", type=int, default=110)
    ap.add_argument("--k-max", type=int, default=8)
    ap.add_argument("--sc-k", type=int, default=4)
    ap.add_argument("--rep", type=float, default=1.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variant", choices=["long", "short"], default="long",
                    help="long: SoT's own prompts (instructions in the user turn and in each branch's suffix); short: "
                         "instructions in a shared system message, suffix 'Expand point i: p'")
    ap.add_argument("--judge", nargs="*", help="judge these jsonl files with --model (pairwise, both orders)")
    ap.add_argument("--judge-out", default="judge.jsonl")
    a = ap.parse_args()
    if a.report is not None:
        report(a.report)
        return
    if a.judge:
        judge(a.judge, a.model, a.dtype, a.device, a.judge_out)
        return
    cats = set(a.cats.split(","))
    tasks = [t for t in TASKS if t["cat"] in cats] + (load_code_tasks() if "code" in cats else [])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(ln)["id"] for ln in out.read_text().splitlines() if ln.strip()} if out.exists() else set()
    todo = [t for t in tasks if t["id"] not in done][: a.limit or None]
    if not todo:
        return
    r = Runner(a.model, a.dtype, a.threads, a.rep, a.device)
    for t in todo:
        rec = run_item(r, t, a)
        rec["model"] = a.model
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(t["id"], {k: v for k, v in rec.items() if k.startswith(("cov", "ok", "seq_tokens", "wall"))}, flush=True)


if __name__ == "__main__":
    main()
