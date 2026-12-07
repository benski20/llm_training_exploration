#!/usr/bin/env python3
"""Drive the browser core (`pgw-web-core`, built NATIVELY as a shared library from the same Rust source that
becomes the wasm module) through its C ABI, against the real compute service over WebSocket: what `web/client.js`
does, in Python, so the reduced-trip core can be proven without a browser.

It moves bytes only (as the page's JavaScript does): public files in, `x_hat` out, `y_hat` back. Everything else
(quantization, masks, both checks, unmasking, local linears, the int8 head) runs inside the core.

Checks, each fatal:

* tokens equal the native reference (`tools/reference.py`: the gateway engine on `PlainBackend`, pinned float
  path, int8 head) and the first step's logits are bit-identical (SHA-256);
* trips per pass are what the local mask says (96 / 48 / 24 at 0.5B);
* `--tamper`: one flipped bit in a reply must be refused before use.

`--rows R` (R > 1): R rows per decode pass, drafts by prompt lookup (the longest earlier match of the last
tokens; nothing to download), accepted only when they equal the model's own token; missing drafts are filler
rows. Strict mode (as the engine's `spec_strict`): always R rows, one pass per generated token (dummy passes
after the answer), so the provider's view depends on the prompt length and the generated length only.

    python tools/reference.py --pack $PACK --assets /dev/shm/speed/assets --tokens 24 --out /dev/shm/speed/ref.json
    python speed/core_driver.py --lib /dev/shm/speed/target/release/libpgw_web_core.so \
        --assets /dev/shm/speed/assets --ref /dev/shm/speed/ref.json --port 18556 --local 11 --tokens 24
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


class Core:
    """The C ABI of the core (the wasm exports, native)."""

    def __init__(self, lib: str):
        ex = self.ex = C.CDLL(lib)
        ex.pgw_alloc.restype = C.c_void_p
        ex.pgw_alloc.argtypes = [C.c_size_t]
        ex.pgw_free.argtypes = [C.c_void_p, C.c_size_t]
        ex.pgw_init.argtypes = [C.c_uint32] * 8 + [C.c_double] + [C.c_uint32] * 4 + [C.c_void_p]
        ex.pgw_set_small.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
        ex.pgw_set_embed.argtypes = [C.c_void_p, C.c_size_t]
        ex.pgw_set_weights.argtypes = [C.c_void_p, C.c_size_t]
        ex.pgw_add_linear.argtypes = [C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint32, C.c_int32, C.c_double]
        ex.pgw_pass_begin.argtypes = [C.c_void_p, C.c_size_t]
        ex.pgw_out_ptr.restype = C.c_void_p
        ex.pgw_out_len.restype = C.c_size_t
        ex.pgw_trip_finish.argtypes = [C.c_char_p, C.c_size_t]
        ex.pgw_logits_ptr.restype = C.c_void_p

    def put(self, data: bytes) -> tuple[int, int]:
        p = self.ex.pgw_alloc(len(data))
        C.memmove(p, data, len(data))
        return p, len(data)

    def put_file(self, path: Path) -> tuple[int, int]:
        n = path.stat().st_size
        p = self.ex.pgw_alloc(n)
        with open(path, "rb") as f:
            f.readinto((C.c_char * n).from_address(p))
        return p, n


def lookup_draft(ctx: list[int], k: int, max_n: int = 8, min_n: int = 2) -> list[int]:
    """Prompt lookup: the tokens that followed the latest earlier occurrence of the longest suffix of ``ctx``
    (``min_n`` to ``max_n`` tokens). Fixed work per call would scan every length; this demo stops at the first."""
    for n in range(min(max_n, len(ctx) - 1), min_n - 1, -1):
        suf = ctx[-n:]
        for s in range(len(ctx) - n - 1, -1, -1):
            if ctx[s:s + n] == suf:
                return ctx[s + n:s + n + k]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", required=True, help="libpgw_web_core.so (cargo build --release of the patched core)")
    ap.add_argument("--assets", required=True, help="the public files written by tools/reference.py --assets")
    ap.add_argument("--ref", default=None, help="ref.json of tools/reference.py (same prompt): tokens must be equal")
    ap.add_argument("--port", type=int, default=18556)
    ap.add_argument("--local", type=int, default=0, help="bit mask of local kinds: 1 qkv, 2 o, 4 gate_up, 8 down "
                    "(3 = attention, 11 = attention + down)")
    ap.add_argument("--rows", type=int, default=1, help="rows per decode pass (strict speculation, prompt lookup)")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--rtt-ms", type=float, default=0.0)
    ap.add_argument("--up-mbps", type=float, default=0.0)
    ap.add_argument("--down-mbps", type=float, default=0.0)
    ap.add_argument("--tamper", action="store_true", help="flip one bit of a reply: the core must refuse it")
    a = ap.parse_args(argv)

    d = Path(a.assets)
    meta = json.loads((d / "meta.json").read_text())
    ref = json.loads(Path(a.ref).read_text()) if a.ref else json.loads((d / "ref.json").read_text())
    ar = meta["arch"]
    ring = re.fullmatch(r"K(\d+)A(\d+)(?:C(\d+))?", meta["ring"])
    assert ring and ring.group(1) == "32"
    core = Core(a.lib)
    ex = core.ex
    has_local = hasattr(ex, "pgw_set_local")
    if (a.local or a.rows > 1) and not has_local:
        raise SystemExit("this core has no pgw_set_local / pgw_head_row / pgw_pass_keep: apply speed/core-speed.patch")
    ids = [int(i) for i in ref["prompt_ids"]]
    max_pos = min(int(meta["max_pos"]), len(ids) + a.tokens * a.rows + 8)
    seed, _ = core.put(os.urandom(32))  # the client's whole secret; the core wipes it
    ex.pgw_init(ar["layers"], ar["hidden"], ar["inter"], ar["heads"], ar["kv_heads"], ar["head_dim"], ar["vocab"],
                max_pos, ar["eps"], int(ring.group(2)), int(ring.group(3) or 0), 7, 16, seed)
    ex.pgw_free(seed, 32)
    if has_local and ex.pgw_set_local(a.local) != 0:
        raise SystemExit("pgw_set_local refused")
    L, ix = ar["layers"], meta["index"]
    offs = [ix["final_norm"][0]] + [ix[f"in_norm.{i}"][0] for i in range(L)] + \
        [ix[f"post_norm.{i}"][0] for i in range(L)] + [ix["rope_cos"][0], ix["rope_sin"][0]]
    sp, sn = core.put_file(d / "small.f32")
    op, on = core.put(np.asarray(offs, dtype="<u4").tobytes())
    ex.pgw_set_small(sp, sn // 4, op, len(offs))
    ex.pgw_free(op, on)
    ep, en = core.put_file(d / meta["embed"])
    ex.pgw_set_embed(ep, en // 2)
    wpath = (d / "linears.safetensors").resolve()
    wp, wn = core.put_file(wpath)
    with open(wpath, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
    ex.pgw_set_weights(wp, wn)
    for lin in meta["linears"]:
        e = hdr[f"linears.{lin['id']}.weight"]
        assert e["dtype"] == "I8" and e["shape"] == [lin["m"], lin["n"]]
        ex.pgw_add_linear(lin["m"], lin["n"], 8 + hl + e["data_offsets"][0], ix[f"scale.{lin['id']}"][0],
                          ix[f"bias.{lin['id']}"][0] if lin["bias"] else -1, lin["wnorm"])
    ex.pgw_derive_head()
    nl = len(meta["linears"])
    t0 = time.perf_counter()
    for li in range(nl):
        ex.pgw_make_checks(li)
    check_s = time.perf_counter() - t0
    need = len(ids) + (a.tokens - 1) * a.rows
    t0 = time.perf_counter()
    for li in range(nl):
        ex.pgw_make_masks(li, need)
    mask_ms_per_slot = 1e3 * (time.perf_counter() - t0) / need

    sys.path.insert(0, str(ROOT / "benchmarks"))
    from shaped_link import ShapedLink

    link = ShapedLink(("127.0.0.1", a.port), delay_ms=a.rtt_ms / 2, up_mbps=a.up_mbps, down_mbps=a.down_mbps)
    port = link.__enter__()
    ws = connect(f"ws://127.0.0.1:{port}/pgw/v1/stream", max_size=None, compression=None)
    st = {"trips": 0, "up": 0, "down": 0, "net_s": 0.0, "core_s": 0.0, "provider_ms": 0.0, "seq": 0}
    tampered = [False]

    def run_pass(rows_ids: list[int]) -> int:
        """All trips of one pass; returns the number of round trips."""
        arr = (C.c_uint32 * len(rows_ids))(*rows_ids)
        rc = ex.pgw_pass_begin(arr, len(rows_ids))
        if rc != 0:
            raise RuntimeError(f"pass_begin: {rc}")
        trips = 0
        while True:
            t = time.perf_counter()
            li = ex.pgw_trip_prepare()
            if li < 0:
                raise RuntimeError(f"trip_prepare: {li}")
            if li >= nl:
                st["core_s"] += time.perf_counter() - t
                return trips
            xhat = C.string_at(ex.pgw_out_ptr(), ex.pgw_out_len())
            st["seq"] += 1
            req = msgpack.packb({"v": 1, "type": "compute", "id": f"d{st['seq']}", "fp": meta["fingerprint"],
                                 "ring": meta["ring"], "items": [{"linear": meta["linears"][li]["id"],
                                                                  "rows": len(rows_ids), "x_hat": xhat}]})
            st["core_s"] += time.perf_counter() - t
            t = time.perf_counter()
            ws.send(req)
            raw = ws.recv()
            st["net_s"] += time.perf_counter() - t
            t = time.perf_counter()
            msg = msgpack.unpackb(raw, raw=False)
            if msg["type"] != "compute_result" or msg["id"] != f"d{st['seq']}":
                raise RuntimeError(f"provider error: {msg.get('code')} {msg.get('message')}")
            y = msg["items"][0]["y_hat"]
            st["provider_ms"] += float(msg.get("timing", {}).get("compute_ms", 0.0))
            if a.tamper and not tampered[0]:
                y = bytes([y[0]]) + bytes([y[1]]) + y[2:5] + bytes([y[5] ^ 1]) + y[6:]
                tampered[0] = True
            rc = ex.pgw_trip_finish(y, len(y))
            if rc != 0:
                raise RuntimeError(f"integrity_check_failed (code {rc}): the reply was not used")
            st["core_s"] += time.perf_counter() - t
            trips += 1
            st["trips"] += 1
            st["up"] += len(req)
            st["down"] += len(raw)

    V = ar["vocab"]
    out: list[int] = []
    stamps: list[float] = []
    passes = real_passes = 0
    filler = 0
    first_sha = None
    trips_per_pass = set()
    t_start = time.perf_counter()
    try:
        # prompt pass
        run_pass(ids)
        tok = ex.pgw_head()
        if tok < 0:
            raise RuntimeError(f"head: {tok}")
        first_sha = hashlib.sha256(C.string_at(ex.pgw_logits_ptr(), 4 * V)).hexdigest()
        out.append(tok)
        stamps.append(time.perf_counter())
        st0 = dict(st)
        head_s = 0.0
        while passes < a.tokens - 1:  # strict: one decode pass per generated token, whatever was accepted
            passes += 1
            if len(out) >= a.tokens:  # the answer is complete: a dummy pass (filler rows only)
                trips_per_pass.add(run_pass([filler] * a.rows))
                for r in range(a.rows):  # the same work as a pass with text
                    ex.pgw_head_row(r)
                ex.pgw_pass_keep(0)  # nothing of a dummy pass stays in the KV cache
                continue
            real_passes += 1
            drafts = lookup_draft(ids + out, a.rows - 1) if a.rows > 1 else []
            drafts = [t for t in drafts if 0 <= t < V][: a.rows - 1]
            row_ids = [out[-1]] + drafts + [filler] * (a.rows - 1 - len(drafts))
            trips_per_pass.add(run_pass(row_ids))
            t = time.perf_counter()
            if a.rows == 1:
                tok = ex.pgw_head()
                if tok < 0:
                    raise RuntimeError(f"head: {tok}")
                out.append(tok)
                stamps.append(time.perf_counter())
            else:
                kept = 0
                for r in range(a.rows):  # every row's head, always: the work does not depend on the drafts
                    tk = ex.pgw_head_row(r)
                    if tk < 0:
                        raise RuntimeError(f"head_row: {tk}")
                    if r == kept and len(out) < a.tokens:  # row r's input was the model's own token
                        out.append(tk)
                        stamps.append(time.perf_counter())
                        if r < len(drafts) and drafts[r] == tk:
                            kept += 1  # the draft in row r + 1 is confirmed: its row stays
                if ex.pgw_pass_keep(kept + 1) != 0:
                    raise RuntimeError("pass_keep")
            head_s += time.perf_counter() - t
    except RuntimeError as exc:
        print(json.dumps({"ok": False, "error": str(exc), "tamper": a.tamper}))
        ws.close()
        link.__exit__(None, None, None)
        return 0 if a.tamper and "integrity_check_failed" in str(exc) else 1
    t_end = time.perf_counter()
    ws.close()
    link.__exit__(None, None, None)
    if a.tamper:
        print(json.dumps({"ok": False, "error": "a tampered reply was accepted"}))
        return 1

    n = len(out)
    want = [int(t) for t in ref["tokens"]][:n]
    equal = out == want and n == min(a.tokens, len(ref["tokens"]))
    logits_ok = first_sha == ref["logits_sha256"][0]
    remote = sum(1 for li in range(nl) if not (a.local >> (li % 4)) & 1)
    dt = stamps[-1] - stamps[0]
    dtrips = st["trips"] - st0["trips"]
    res = {"ok": bool(equal and logits_ok and trips_per_pass <= {remote}),
           "local_mask": a.local, "rows_per_pass": a.rows, "tokens": n, "tokens_equal_native": equal,
           "first_logits_bit_identical": logits_ok, "trips_per_pass": sorted(trips_per_pass),
           "expected_trips_per_pass": remote, "decode_passes": passes, "passes_with_text": real_passes,
           "tokens_per_pass": round((n - 1) / max(1, real_passes), 3),
           "answer_tok_per_s": round((n - 1) / dt, 3) if dt > 0 else None,
           "ms_per_pass_with_text": round(1e3 * dt / max(1, real_passes), 1),
           "wait_ms_per_trip": round(1e3 * (st["net_s"] - st0["net_s"]) / max(1, dtrips), 2),
           "provider_ms_per_trip": round((st["provider_ms"] - st0["provider_ms"]) / max(1, dtrips), 2),
           "core_ms_per_pass_trips": round(1e3 * (st["core_s"] - st0["core_s"]) / max(1, passes), 1),
           "head_ms_per_pass": round(1e3 * head_s / max(1, real_passes), 1),
           "up_MB_per_pass": round((st["up"] - st0["up"]) / 1e6 / max(1, passes), 3),
           "down_MB_per_pass": round((st["down"] - st0["down"]) / 1e6 / max(1, passes), 3),
           "prompt_rows": len(ids), "prompt_MB_up": round(st0["up"] / 1e6, 2), "ttft_s": round(stamps[0] - t_start, 2),
           "mask_ms_per_slot": round(mask_ms_per_slot, 1), "check_values_s": round(check_s, 2),
           "total_s": round(t_end - t_start, 2), "rtt_ms": a.rtt_ms}
    if has_local:
        res["local_linear_rows"] = int(ex.pgw_local_rows())
    print(json.dumps(res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    threading.stack_size(64 << 20)
    raise SystemExit(main())
