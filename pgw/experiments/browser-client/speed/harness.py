#!/usr/bin/env python3
"""Reduced-trip schedules for a far-away client, driven against the REAL compute service over its WebSocket
channel (`/pgw/v1/stream`: the only channel a browser can use), through an emulated WAN link.

What it runs (all existing, reviewed engine pieces; nothing here changes the protocol or the provider):

* ``local``: which linears the client computes itself, exactly, from the public int8 weights
  (``MaskedBackend(local_linears=...)``, SPEC 9.4a): ``off`` (96 trips per pass at 0.5B), ``attention`` (qkv and
  o local: 48 trips), ``attention_down`` (qkv, o and down local: 24 trips; the provider computes gate_up).
* ``rows`` R: fixed-row strict speculation (``Generator(spec_rows=R, spec_strict=True)``): every decode pass
  carries exactly R rows and there is one pass per generated token (dummy passes after the answer), so the
  provider's view depends on the prompt length and the generated length only, as without speculation.
  Drafts: ``lookup`` (prompt lookup: nothing to download), ``head`` (the shipped 5.3 MB draft head + lookup),
  ``engine`` (``LayeredDrafter``: head + lookup, a dynamic tree).

Masks: the ``plain`` scheme the browser prototype uses (``r`` from a fresh 32-byte seed, ``W8 r`` from the
public weights), every row used ONCE (a monotonic cursor; running out raises), 7 secret Freivalds vectors per
linear (K32A12C27: at least 20 bits), every reply checked before use by ``MaskedBackend``.

Exactness: every configuration's tokens must equal the native engine's (``PlainBackend``, the bit-exact
plaintext reference) on the same prompt; the run fails otherwise.

Link: ``benchmarks/shaped_link.py`` (a TCP relay: one-way delay = RTT / 2, a rate limit per direction) between
this client and the service. The provider is a CPU on this box, so its compute time per trip is far above a
GPU's; ``provider_ms_per_trip`` is reported so the network part can be read off.

    cd pgw && export PYTHONPATH=$PWD/src PACK=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct
    PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT=18556 \
      PGW_SERVICE_DEVICE=cpu PGW_SERVICE_PACKS="[\"$PACK\"]" PGW_SERVICE_RINGS='["K32A12C27"]' \
      python -m pgw.cli service serve &
    python experiments/browser-client/speed/harness.py --pack $PACK --port 18556 --rtt-ms 20 \
      --configs off/1,attention/1,attention_down/1,attention_down/3/engine --tokens 24
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmarks")]

import numpy as np  # noqa: E402
import torch  # noqa: E402


class FreshMasks:
    """Single-use masks of the ``plain`` scheme for the remote linears: ``rows`` rows per linear, made up front
    from a fresh seed, handed out once by a cursor that only moves forward. Asking for more raises."""

    def __init__(self, pack: Any, ring: Any, lids: list[Any], rows: int, vectors: int = 7):
        from pgw.core.prng import SeedExpander

        self.ring, self.rows = ring, rows
        self.r: dict[str, torch.Tensor] = {}
        self.wr: dict[str, torch.Tensor] = {}
        self.uw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.pos: dict[str, int] = {}
        exp = SeedExpander(os.urandom(32))
        mask = (1 << ring.k) - 1
        for lid in lids:
            w = pack.load_linear(lid).w8
            wf = w.to(torch.float64)
            m, n = int(w.shape[0]), int(w.shape[1])
            r = exp.ring_uniform_rows(n, ring.k, 0, rows, "r", lid.key)
            # W8 r mod 2^K, exact: 16-bit digits of r, float64 GEMMs (127 * 2^16 * n < 2^53)
            acc = torch.zeros((rows, m), dtype=torch.int64)
            for d in range((ring.k + 15) // 16):
                dig = ((r >> (16 * d)) & 0xFFFF).to(torch.float64)
                acc = (acc + ((dig @ wf.t()).to(torch.int64) << (16 * d))) & mask
            self.r[lid.key], self.wr[lid.key] = r, acc
            u = exp.ring_uniform((vectors, m), ring.k, "u", lid.key)
            uw = torch.zeros((vectors, n), dtype=torch.int64)
            for d in range((ring.k + 15) // 16):
                dig = ((u >> (16 * d)) & 0xFFFF).to(torch.float64)
                uw = (uw + ((dig @ wf).to(torch.int64) << (16 * d))) & mask
            self.uw[lid.key] = (u, uw)
            self.pos[lid.key] = 0

    @staticmethod
    def _k(lid: Any) -> str:
        return lid if isinstance(lid, str) else lid.key

    def remaining(self, lid: Any) -> int:
        return self.rows - self.pos[self._k(lid)]

    def rows_until_boundary(self, lid: Any) -> int:
        return max(1, self.remaining(lid))

    def take(self, lid: Any, rows: int) -> Any:
        k = self._k(lid)
        p = self.pos[k]
        if p + rows > self.rows:
            raise RuntimeError(f"masks exhausted for {k}: a mask row is never used twice")
        self.pos[k] = p + rows
        r, wr = self.r[k][p:p + rows].clone(), self.wr[k][p:p + rows].clone()
        self.r[k][p:p + rows] = 0  # the rows are gone
        self.wr[k][p:p + rows] = 0
        return r, wr

    def checks(self, lid: Any) -> Any:
        u, uw = self.uw[self._k(lid)]
        return u.clone(), uw.clone()

    def used(self) -> int:
        return max(self.pos.values()) if self.pos else 0

    def close(self) -> None:
        pass


async def _run(gen: Any, ids: list[int], params: Any, session: Any, snap: Any = None) -> dict[str, Any]:
    stamps: list[float] = []
    first: Any = None
    toks: list[int] = []
    t0 = time.perf_counter()
    async for ev in gen.astream(ids, params, session=session, conversation="speed"):
        stamps.append(time.perf_counter())
        toks.append(ev.token_id)
        if first is None and snap is not None:
            first = snap()  # the prompt pass is over: decode starts here
    t1 = time.perf_counter()
    await gen.wait_drained()
    return {"tokens": toks, "stamps": stamps, "ttft_s": stamps[0] - t0, "drain_s": time.perf_counter() - t1,
            "first": first}


def _drafter(kind: str, model: Any, ring: Any, head_path: str, lookup: int) -> dict[str, Any]:
    if kind == "lookup":
        return {"lookup": lookup}
    from pgw.engine.generate import FeatureHeadDrafter

    emb = model.embed_tokens
    emb = emb if emb.dtype == torch.float32 else emb.to(torch.float32)
    tv = int(model.arch.vocab_size)
    if kind == "head":
        return {"drafter": FeatureHeadDrafter.from_file(head_path, emb, target_vocab=tv, kernel="auto", ring=ring,
                                                        lookup=lookup, lookup_min_n=3)}
    if kind == "engine":
        from pgw.engine.spec_engine import LayeredDrafter

        head = FeatureHeadDrafter.from_file(head_path, emb, target_vocab=tv, kernel="auto", ring=ring, lookup=0)
        return {"drafter": LayeredDrafter(head, None, lookup=8, lookup_min_n=1, target_vocab=tv), "spec_tree": None}
    raise SystemExit(f"unknown drafter {kind!r} (lookup, head, engine)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--port", type=int, default=18556, help="the compute service on 127.0.0.1")
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--configs", default="off/1,attention/1,attention_down/1,attention_down/3/engine",
                    help="comma list of local/rows[/drafter]: local in off|attention|attention_down, rows = R")
    ap.add_argument("--kind", default="chat", help="prompt set of benchmarks/spec_engine_prompts.py: chat, "
                    "extraction, code")
    ap.add_argument("--prompt-index", type=int, default=0)
    ap.add_argument("--prompt", default=None, help="a user message instead of --kind/--prompt-index")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--rtt-ms", type=float, default=20.0)
    ap.add_argument("--up-mbps", type=float, default=0.0, help="0 = unlimited")
    ap.add_argument("--down-mbps", type=float, default=0.0)
    ap.add_argument("--lookup", type=int, default=4)
    ap.add_argument("--head", default=str(ROOT / "src/pgw/sdk/draft_heads/qwen2.5-0.5b-instruct-d256-v16384-r2.pgwhead"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    from shaped_link import ShapedLink
    from spec_engine_prompts import PROMPTS

    from pgw.core.ring import RingParams
    from pgw.engine import ChatTokenizer, Generator, MaskedBackend, PlainBackend, SamplingParams, TransformerModel
    from pgw.modelpack import ModelPack
    from pgw.wire.client import ClientConfig, ComputeClient

    torch.set_num_threads(a.threads)
    ring = RingParams.from_name(a.ring)
    pack = ModelPack.open(a.pack, verify="fingerprint")
    tok = ChatTokenizer.from_pack(pack)
    msgs = [{"role": "user", "content": a.prompt}] if a.prompt else PROMPTS[a.kind][a.prompt_index]
    ids = [int(i) for i in tok.apply_chat_template(msgs, add_generation_prompt=True)]
    params = SamplingParams(max_tokens=a.tokens, temperature=0.0, top_p=1.0, seed=1, ignore_eos=True)

    # the native engine: the plaintext reference every configuration must reproduce
    ref_model = TransformerModel(pack, PlainBackend(pack, ring))
    ref_model.set_float_ops("native")
    gen = Generator(ref_model, tok, max_batch=1)
    ref = asyncio.run(_run(gen, ids, params, None))["tokens"]
    asyncio.run(gen.aclose())
    print(json.dumps({"reference": "native engine (PlainBackend)", "prompt_rows": len(ids), "tokens": len(ref),
                      "text": tok.decode(ref)}), flush=True)

    report: dict[str, Any] = {"pack": a.pack, "rtt_ms": a.rtt_ms, "up_mbps": a.up_mbps, "down_mbps": a.down_mbps,
                              "prompt_rows": len(ids), "tokens": a.tokens, "kind": a.kind, "rows": []}
    ok = True
    for cfg in a.configs.split(","):
        parts = cfg.split("/")
        local, rows = parts[0], int(parts[1]) if len(parts) > 1 else 1
        draft = parts[2] if len(parts) > 2 else "lookup"
        with ShapedLink(("127.0.0.1", a.port), delay_ms=a.rtt_ms / 2, up_mbps=a.up_mbps,
                        down_mbps=a.down_mbps) as port:
            client = ComputeClient(ClientConfig(base_url=f"http://127.0.0.1:{port}", http2=False, stream=True,
                                                request_timeout_s=600.0))
            backend = MaskedBackend(pack, None, client, ring, pack.fingerprint, min_soundness_bits=20,
                                    local_linears=local)
            model = TransformerModel(pack, backend)
            model.set_float_ops("native")
            lids = [lid for layer in model._lids for lid in layer if not backend.local_linear(lid)]
            need = len(ids) + rows * a.tokens + 4
            t0 = time.perf_counter()
            masks = FreshMasks(pack, ring, lids, need)
            mask_s = time.perf_counter() - t0
            kw: dict[str, Any] = {}
            if rows > 1:
                kw = {"spec_rows": rows, "spec_strict": True, **_drafter(draft, model, ring, a.head, a.lookup)}
            gen = Generator(model, tok, max_batch=1, **kw)
            st0 = (backend.stats.round_trips, backend.stats.bytes_up, backend.stats.bytes_down)
            st = backend.stats
            out = asyncio.run(_run(gen, ids, params, masks,
                                   lambda: (st.round_trips, st.bytes_up, st.bytes_down, st.remote_seconds)))
            asyncio.run(gen.aclose())
            asyncio.run(client.aclose())
        same = out["tokens"] == ref
        ok &= same
        n = len(out["tokens"])
        decode_s = out["stamps"][-1] - out["stamps"][0]
        # strict speculation: one pass per generated token (the prompt pass yields the first); without it too
        passes = n  # prompt pass + n - 1 decode passes (dummy passes included)
        trips_pass = len(lids)
        trips_total = st.round_trips - st0[0]
        spec = gen.spec_stats
        f = out["first"]
        real = int(spec.get("spec_passes", 0)) if rows > 1 else n - 1
        row = {"config": cfg, "local": local, "rows_per_pass": rows, "draft": draft if rows > 1 else None,
               "tokens_equal_native": same, "tokens": n,
               "trips_per_pass": trips_pass, "round_trips_total": int(trips_total),
               "decode_passes_with_text": real, "tokens_per_pass": round((n - 1) / max(1, real), 3),
               "answer_tok_per_s": round((n - 1) / max(1e-9, decode_s), 3),
               "ms_per_pass": round(1e3 * decode_s / max(1, real), 1),
               "ttft_s": round(out["ttft_s"], 2), "drain_s": round(out["drain_s"], 2),
               "prompt_MB_up": round((f[1] - st0[1]) / 1e6, 2), "prompt_MB_down": round((f[2] - st0[2]) / 1e6, 2),
               "decode_MB_up_per_pass": round((st.bytes_up - f[1]) / 1e6 / (n - 1), 3),
               "decode_MB_down_per_pass": round((st.bytes_down - f[2]) / 1e6 / (n - 1), 3),
               "wait_ms_per_trip": round(1e3 * (st.remote_seconds - f[3]) / max(1, st.round_trips - f[0]), 2),
               "mask_rows_used": masks.used(), "mask_rows_made": need, "mask_make_s": round(mask_s, 1),
               "freivalds_checked_rows": int(st.freivalds_checked), "freivalds_skipped": int(st.freivalds_skipped)}
        report["rows"].append(row)
        print(json.dumps(row), flush=True)
        del masks, model, backend
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    if not ok:
        print("FAIL: a configuration's tokens differ from the native engine's", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
