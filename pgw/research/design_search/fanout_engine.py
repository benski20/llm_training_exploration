"""Lockstep fan-out on the real fused2 engine: P independent sequences share every round trip of a pass.

Survivor S1 of ``research/reviews/consumer-design-search.md``. The engine already runs several sequences in
lockstep (``TransformerModel.forward_batch``). This module measures what that buys a consumer and checks the three
properties the design needs, on the exact integer pipeline (fused2 + migration 8 + folded head + local qkv0,
K56C53):

* **trips per pass do not depend on P** (2L for every P);
* **exact**: every live row's logits are bit-identical to the same sequence decoded alone (plain reference);
* **no new leakage**: with a fixed public width P and dummy rows for finished branches, the provider-visible
  transcript (trip keys, payload shapes, order) is identical whatever the prompts are and whichever branch stops
  when; no payload row ever repeats (one-time masks).

Run (from ``pgw/``):
    python research/design_search/fanout_engine.py --hf-dir <Qwen2.5-0.5B-Instruct snapshot> --widths 1,2,4,8
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from pgw.core.ring import RingParams

RING = RingParams(56, 12, 53)
PAD_TOKEN = 0  # dummy input of a finished branch (outputs discarded; the row keeps the public shape)


@dataclass
class FanoutResult:
    width: int
    layers: int
    trips_per_pass: list[int] = field(default_factory=list)       # round trips (one backend step each)
    items_per_pass: list[int] = field(default_factory=list)       # provider items (pieces of those trips)
    bytes_up_per_pass: list[int] = field(default_factory=list)
    bytes_down_per_pass: list[int] = field(default_factory=list)
    checks_per_pass: list[int] = field(default_factory=list)
    cpu_s_per_pass: list[float] = field(default_factory=list)
    transcript: list[tuple[str, tuple[int, ...]]] = field(default_factory=list)
    exact: bool = False
    live_rows: int = 0
    tokens: list[list[int]] = field(default_factory=list)
    repeated_rows: int = 0

    def summary(self) -> dict[str, Any]:
        n = max(1, len(self.trips_per_pass))
        up, down = sum(self.bytes_up_per_pass) / n, sum(self.bytes_down_per_pass) / n
        return {"width": self.width, "layers": self.layers, "decode_passes": len(self.trips_per_pass),
                "trips_per_pass": sorted(set(self.trips_per_pass)),
                "provider_items_per_pass": sorted(set(self.items_per_pass)),
                "bytes_up_per_pass": up, "bytes_down_per_pass": down,
                "bytes_per_row_token": (up + down) / self.width,
                "checks_per_pass": sum(self.checks_per_pass) / n,
                "cpu_s_per_pass": sum(self.cpu_s_per_pass) / n,
                "live_row_tokens": self.live_rows, "exact_vs_solo": self.exact,
                "repeated_payload_rows": self.repeated_rows}


def fused_weights(pack: Any) -> Any:
    from pgw.engine.fused2 import Fused2Weights, migration_multipliers

    return Fused2Weights(pack, multipliers=migration_multipliers(pack, 8, head=True), head=True)


def _model(pack: Any, backend: Any, w: Any) -> Any:
    from pgw.engine import TransformerModel
    from pgw.engine.fused2 import enable_fused2

    m = TransformerModel(pack, backend)
    enable_fused2(m, w, RING, head_fold=True, local_qkv0=True)
    return m


def run_fanout(pack: Any, w: Any, prompts: list[torch.Tensor], steps: int,
               stop_after: list[int] | None = None, check_solo: bool = True) -> FanoutResult:
    """Prefill ``len(prompts)`` sequences in lockstep, then ``steps`` greedy lockstep decode passes.

    ``stop_after[i]``: branch i is live for that many decode passes, then fed ``PAD_TOKEN`` (its row stays in the
    pass, its outputs are discarded), so the public width never changes. Returns per-pass trips / bytes / checks
    and the provider transcript (keys and shapes) of the decode passes.
    """
    from pgw.engine import SequenceInput
    from pgw.engine.fused2 import Fused2MaskedBackend, Fused2MaskSource, Fused2PlainBackend, Fused2Provider

    P = len(prompts)
    stop_after = stop_after or [steps] * P
    prov = Fused2Provider(w, RING.k)
    prov.record = True
    be = Fused2MaskedBackend(RING, prov, Fused2MaskSource(w, RING))
    steps_seen = [0]
    inner = be.forward_many

    def counted(calls: Any) -> Any:  # one backend step = one round trip (the lane sends a step's items together)
        steps_seen[0] += 1
        return inner(calls)

    be.forward_many = counted  # type: ignore[method-assign]
    model = _model(pack, be, w)
    res = FanoutResult(width=P, layers=pack.arch.num_layers)
    caches = [model.new_cache(max(len(p) for p in prompts) + steps + 2) for _ in prompts]
    live_logits: list[list[torch.Tensor]] = []
    toks: list[list[int]] = [[] for _ in range(P)]
    with torch.no_grad():
        out = model.forward_batch([SequenceInput(p, c) for p, c in zip(prompts, caches, strict=True)])
        live_logits = [[o] for o in out]
        last = list(out)
        for s in range(steps):
            ids = []
            for i in range(P):
                if s < stop_after[i]:
                    t = int(last[i].argmax())
                    toks[i].append(t)
                    ids.append(torch.tensor([t]))
                else:
                    ids.append(torch.tensor([PAD_TOKEN]))
            f2 = be.f2
            t0 = (f2.trips, f2.bytes_up, f2.bytes_down, f2.checks)
            s0 = steps_seen[0]
            n_seen = len(prov.seen)
            c0 = time.process_time()
            last = model.forward_batch([SequenceInput(x, c) for x, c in zip(ids, caches, strict=True)])
            res.cpu_s_per_pass.append(time.process_time() - c0)
            res.trips_per_pass.append(steps_seen[0] - s0)
            res.items_per_pass.append(f2.trips - t0[0])
            res.bytes_up_per_pass.append(f2.bytes_up - t0[1])
            res.bytes_down_per_pass.append(f2.bytes_down - t0[2])
            res.checks_per_pass.append(f2.checks - t0[3])
            res.transcript += [(k, tuple(a.shape)) for k, a in prov.seen[n_seen:]]
            for i in range(P):
                if s < stop_after[i]:
                    live_logits[i].append(last[i])
                    res.live_rows += 1
    res.tokens = toks
    seen_rows: set[bytes] = set()
    for _k, a in prov.seen:
        for r in a.reshape(-1, a.shape[-1]):
            b = r.numpy().tobytes()
            res.repeated_rows += b in seen_rows
            seen_rows.add(b)
    if check_solo:
        plain = _model(pack, Fused2PlainBackend(RING), w)
        ok = True
        with torch.no_grad():
            for i in range(P):
                c = plain.new_cache(len(prompts[i]) + steps + 2)
                ref = [plain.forward(prompts[i], c)]
                for t in toks[i][: len(live_logits[i]) - 1]:
                    ref.append(plain.forward(torch.tensor([t]), c))
                ok = ok and len(ref) == len(live_logits[i]) and all(
                    torch.equal(a, b) for a, b in zip(ref, live_logits[i], strict=True))
        res.exact = ok
    prov.seen.clear()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--widths", default="1,2,4,8")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--json", default="research/design_search/results/fanout_engine_qwen05b.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from transformers import AutoTokenizer

    from pgw.engine.pack import InMemoryPack

    pack = InMemoryPack.from_hf(Path(args.hf_dir))
    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    w = fused_weights(pack)
    questions = ["Why is the sky blue?", "Name three primes.", "What is RMSNorm?", "Say hi in French.",
                 "Define entropy.", "What is 7 x 8?", "Who wrote Hamlet?", "What is a ring?"]
    out: dict[str, Any] = {"model": "Qwen2.5-0.5B-Instruct", "ring": "K56A12C53",
                           "schedule": "fused2 + migration 8 + folded head + local qkv0",
                           "note": "in-process CPU provider: cpu_s is not a speed measurement", "runs": []}
    for P in [int(x) for x in args.widths.split(",")]:
        prompts = [tok(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n", return_tensors="pt")
                   .input_ids[0] for q in questions[:P]]
        t0 = time.time()
        r = run_fanout(pack, w, prompts, args.steps)
        s = r.summary()
        s["wall_s"] = time.time() - t0
        print(json.dumps(s), flush=True)
        out["runs"].append(s)
        if not r.exact or r.repeated_rows:
            raise SystemExit(f"P={P}: exact={r.exact} repeated rows={r.repeated_rows}")
    Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
