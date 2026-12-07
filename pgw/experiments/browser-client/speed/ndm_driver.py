#!/usr/bin/env python3
"""A client that holds NO WEIGHTS, natively: the browser core (`pgw-web-core` with `ndm_core.rs` and the
`pgw_ndm_*` source, built as a shared library from the Rust that becomes the wasm module) against a real
provider with `PGW_BROWSER_NDM=1`. UNREVIEWED DESIGN, experiment (NDM.md).

What this process holds: the small public tensors (norms, row scales, biases, RoPE), the public hints, and its
own secrets. It never reads an int8 weight matrix, the embedding table or the head for computing (it reads the
pack only for those small tensors and the largest row norms, which a page takes from the manifest).

Every decoder linear, the LM head and the embedding lookup are the provider's:

* check values `u, u W8` of every linear: one mask request on the transposed matrix (`t/<id>`), once;
* masks `r, W8 r`: groups of 50 rows per linear, made ahead of the pass that uses them;
* the embedding rows of the secret token ids: masked one-hot products (`/c/ndm/apply`);
* the linears and the head: the stream, as today.

Checks, each fatal: tokens equal the native reference (`tools/reference.py`), the first step's logits are
bit-identical (SHA-256). `--tamper WHAT`: the run must stop with a refusal before the tampered data is used:

    mask            one bit of a mask reply
    checks          one bit of a check-value reply
    online          one bit of a linear's online reply
    apply           one bit of an embedding lookup's reply
    hint            one bit of a hint file (the pin refuses it)
    weights         mask products computed with other weights (one int8 entry changed by one; computed here
                    with the provider's kernels, `--ndm-lib`)
    weights-checks  check values computed with other weights (same)
    weights-online  an online reply computed with other weights (one entry changed by one)
    part            (with --ondemand) one bit of a hint part fetched by a Range request (the pin refuses it)
    short           (with --ondemand) a provider that does not read the missing high bits of a short body as
                    zero (computed here with the provider's kernels, `--ndm-lib`)

`--ondemand` (research note section 12, NDM.md section 12): nothing of the model is fetched before the prompt;
each matrix's hint part comes by an HTTP Range request from the provider's `/c/assets/`, checked against its
pin; mask rows go out with short bodies (3 bytes per value); the first group carries the prompt's rows plus
`--ahead`, later groups are whole. The result then has `first_token` (bytes up and down until the first token,
by kind) and, with `--full-group`, one whole group's bytes after the run.

    PYTHONPATH=pgw/src python tools/reference.py --pack $PACK --tokens 8 --out /dev/shm/ndm/ref.json
    PYTHONPATH=pgw/src python speed/ndm_driver.py --lib .../libpgw_web_core.so --pack $PACK \
        --hints /dev/shm/ndm/assets --ref /dev/shm/ndm/ref.json --url http://127.0.0.1:18642 --tokens 8
"""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import msgpack
import numpy as np
from websockets.sync.client import connect

TAMPERS = ("mask", "checks", "online", "apply", "hint", "weights", "weights-checks", "weights-online", "part",
           "short")


class Refused(RuntimeError):
    """A check failed and the data was not used."""


def proc_cpu(pid: int) -> float:
    """CPU seconds (user + system) of process ``pid`` so far."""
    f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def proc_rss_mb(pid: int) -> tuple[float, float]:
    """``(resident now, resident peak)`` of process ``pid`` in MB."""
    now = peak = 0.0
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            now = int(line.split()[1]) / 1024
        elif line.startswith("VmHWM:"):
            peak = int(line.split()[1]) / 1024
    return now, peak


class Lib:
    """The C ABI of the core and of the source (one shared library, as one wasm module)."""

    def __init__(self, path: str):
        ex = self.ex = C.CDLL(path)
        z, p, u = C.c_size_t, C.c_void_p, C.c_uint32
        ex.pgw_alloc.restype = p
        ex.pgw_alloc.argtypes = [z]
        ex.pgw_free.argtypes = [p, z]
        ex.pgw_init.argtypes = [u] * 8 + [C.c_double] + [u] * 4 + [p]
        ex.pgw_set_small.argtypes = [p, z, p, z]
        ex.pgw_add_linear.argtypes = [u, u, u, u, C.c_int32, C.c_double]
        ex.pgw_pass_begin_rows.argtypes = [p, z, p, z]
        ex.pgw_out_ptr.restype = p
        ex.pgw_out_len.restype = z
        ex.pgw_trip_finish.argtypes = [C.c_char_p, z]
        ex.pgw_logits_ptr.restype = p
        ex.pgw_import_checks.argtypes = [u, p, p]
        ex.pgw_import_masks.argtypes = [u, u, p, p]
        ex.pgw_import_masks.restype = u
        ex.pgw_masks_left_of.restype = u
        ex.pgw_head_remote.argtypes = [u, C.c_double]
        ex.pgw_head_finish.argtypes = [C.c_char_p, z]
        ex.pgw_ndm_init.argtypes = [C.c_char_p, z, u, u]
        ex.pgw_ndm_matrix.argtypes = [C.c_char_p, z, u, u, C.c_char_p, z, C.c_char_p]
        ex.pgw_ndm_group_begin.argtypes = [C.c_char_p]
        ex.pgw_ndm_finish.argtypes = [u, C.c_char_p, z]
        ex.pgw_ndm_take.argtypes = [u, p, p]
        ex.pgw_ndm_out_ptr.restype = p
        ex.pgw_ndm_out_len.restype = z
        ex.pgw_ndm_request_short.argtypes = [u, u]
        ex.pgw_ndm_lookup_prepare.argtypes = [p, z]
        ex.pgw_ndm_lookup_finish.argtypes = [C.c_char_p, z, p, z]

    def put(self, data: bytes) -> tuple[int, int]:
        p = self.ex.pgw_alloc(len(data))
        C.memmove(p, data, len(data))
        return p, len(data)

    def ndm_out(self) -> bytes:
        return C.string_at(self.ex.pgw_ndm_out_ptr(), self.ex.pgw_ndm_out_len())


def public_small(pack_dir: str, ring_name: str, max_pos: int) -> dict[str, Any]:
    """The small public tensors a page downloads (`export_assets.py`: the blob `small`, the head's row scales)
    and the public numbers of the manifest."""
    import torch

    from pgw.core.ring import RingParams
    from pgw.engine import PlainBackend
    from pgw.engine.masked_head import MaskedHeadPack
    from pgw.engine.model import TransformerModel
    from pgw.modelpack.loader import ModelPack, row_norm_sq_max

    torch.set_num_threads(1)
    base = ModelPack.open(pack_dir, verify="fingerprint")
    ring = RingParams.from_name(ring_name)
    pack = MaskedHeadPack(base)
    model = TransformerModel(pack, PlainBackend(pack, ring))
    arch = base.arch
    L = int(arch.num_layers)
    blob: list[np.ndarray] = []
    index: dict[str, int] = {}

    def put(name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype="<f4").reshape(-1)
        index[name] = sum(int(x.size) for x in blob)
        blob.append(arr)

    put("final_norm", base.load_plain("final_norm", dtype=torch.float32).numpy())
    for i in range(L):
        put(f"in_norm.{i}", base.load_plain(f"layers.{i}.input_norm", dtype=torch.float32).numpy())
        put(f"post_norm.{i}", base.load_plain(f"layers.{i}.post_attn_norm", dtype=torch.float32).numpy())
    linears = []
    for spec in base.linear_specs():
        lw = base.load_linear(spec.id, check_hash=True)
        key = spec.id.key
        put(f"scale.{key}", lw.scale.numpy())
        if lw.bias is not None:
            put(f"bias.{key}", lw.bias.numpy())
        linears.append({"id": key, "m": int(spec.out_features), "n": int(spec.in_features),
                        "bias": lw.bias is not None, "wnorm": math.sqrt(float(row_norm_sq_max(lw.w8.contiguous())))})
        del lw
    cos, sin = model.rope.cos_sin(0, max_pos)
    put("rope_cos", cos.numpy())
    put("rope_sin", sin.numpy())
    hw = pack.load_linear(pack.head_id)
    put("head_scale", hw.scale.numpy())
    del hw
    return {"fingerprint": str(base.fingerprint), "ring": ring_name, "index": index, "linears": linears,
            "small": np.concatenate(blob).tobytes(),
            "arch": {"layers": L, "hidden": int(arch.hidden_size), "inter": int(arch.intermediate_size),
                     "heads": int(arch.num_heads), "kv_heads": int(arch.num_kv_heads), "head_dim": int(arch.head_dim),
                     "vocab": int(arch.vocab_size), "eps": float(arch.rms_norm_eps)}}


class OtherWeights:
    """The provider's matrices with one int8 entry of every matrix changed by one: 'a provider that computes
    with other weights'. Used only by ``--tamper weights*``; needs the pack and the provider's kernels."""

    def __init__(self, mats: Any):
        self.mats, self.fingerprint = mats, mats.fingerprint

    def shape(self, mid: str) -> tuple[int, int]:
        return self.mats.shape(mid)  # type: ignore[no-any-return]

    def get(self, mid: str) -> np.ndarray:
        w = self.mats.get(mid).copy()
        w[w.shape[0] // 2, w.shape[1] // 3] ^= 1
        return w  # type: ignore[no-any-return]


def expand_short(short: bytes, n_pad: int, real: int, slots: int) -> bytes:
    """Whole 7-byte bodies from the short wire form (the provider's `expand_short_bodies`)."""
    out = np.zeros((n_pad, slots, 7), dtype=np.uint8)
    raw = np.frombuffer(short, dtype=np.uint8)
    cut = n_pad * real * 3
    out[:, :real, :3] = raw[:cut].reshape(n_pad, real, 3)
    out[:, real:, :] = raw[cut:].reshape(n_pad, slots - real, 7)
    return out.tobytes()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib", required=True, help="libpgw_web_core.so (cargo build --release in core/)")
    ap.add_argument("--pack", required=True, help="the model pack: small public tensors only are read from it")
    ap.add_argument("--hints", required=True, help="directory of tools/export_ndm.py (ndm.json and the hint files)")
    ap.add_argument("--ref", required=True, help="ref.json of tools/reference.py: tokens must be equal")
    ap.add_argument("--url", default="http://127.0.0.1:18642", help="the provider's web listener")
    ap.add_argument("--ring", default="K32A12C27")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--group", type=int, default=0, help="mask rows per group (default: the manifest's group_rows)")
    ap.add_argument("--provider-pid", type=int, default=0, help="for the provider's CPU seconds and memory")
    ap.add_argument("--tamper", choices=TAMPERS, default=None)
    ap.add_argument("--ndm-lib", default=os.environ.get("PGW_NDM_LIB", ""), help="libpgw_ndm.so, for --tamper weights*")
    ap.add_argument("--out", default=None, help="write the result JSON here too")
    ap.add_argument("--ondemand", action="store_true", help="hint parts by Range requests when first needed, short "
                    "bodies, the first group carries the prompt's rows plus --ahead")
    ap.add_argument("--ahead", type=int, default=8, help="--ondemand: rows beyond the prompt in the first group")
    ap.add_argument("--full-group", action="store_true", help="--ondemand: after the run, one whole group for every "
                    "matrix, to measure a group's bytes (its rows are not used)")
    a = ap.parse_args(argv)
    if a.tamper in ("part", "short") and not a.ondemand:
        raise SystemExit("--tamper part / short need --ondemand")

    side = json.loads((Path(a.hints) / "ndm.json").read_text())
    ndm, hints, head = side["ndm"], side["hints"], side["head"]
    ref = json.loads(Path(a.ref).read_text())
    turn = ref["cases"][0]["turns"][0]
    ids = [int(i) for i in turn["feed_ids"]]
    want = [int(t) for t in turn["tokens"]][: a.tokens]
    ntok = len(want)
    G = a.group or int(ndm["group_rows"])
    d, cs, K = int(ndm["slots"]), int(ndm["check_slots"]), int(ndm["checks"])
    max_pos = len(ids) + ntok + 8
    pub = public_small(a.pack, a.ring, max_pos)
    if pub["fingerprint"] != side["fingerprint"] or ref["fingerprint"] != side["fingerprint"]:
        raise SystemExit("pack, hints and reference are of different models")
    ar, ix, lins = pub["arch"], pub["index"], pub["linears"]
    L, V, H = ar["layers"], ar["vocab"], ar["hidden"]
    nl = len(lins)
    ring = re.fullmatch(r"K(\d+)A(\d+)(?:C(\d+))?", a.ring)
    assert ring and ring.group(1) == "32"

    lib = Lib(a.lib)
    ex = lib.ex
    st: dict[str, float] = {k: 0.0 for k in (
        "down_hints", "hint_parts", "up_key", "up_masks", "down_masks", "up_checks", "down_checks", "up_apply", "down_apply", "up_stream",
        "down_stream", "trips", "mask_requests", "check_requests", "apply_requests", "key_requests",
        "client_mask_s", "client_check_s", "client_lookup_s", "client_core_s", "wait_masks_s", "wait_checks_s",
        "wait_apply_s", "wait_stream_s", "prov_operand_ms", "prov_gemm_ms", "prov_keyswitch_ms", "prov_mask_total_ms",
        "prov_apply_ms", "prov_stream_ms")}

    # ---- the core, with no weights ------------------------------------------------------------------------
    seed, _ = lib.put(os.urandom(32))
    ex.pgw_init(L, H, ar["inter"], ar["heads"], ar["kv_heads"], ar["head_dim"], V, max_pos, ar["eps"],
                int(ring.group(2)), int(ring.group(3) or 0), K, 16, seed)
    ex.pgw_free(seed, 32)
    ex.pgw_set_mask_capacity(2 * G)
    offs = [ix["final_norm"]] + [ix[f"in_norm.{i}"] for i in range(L)] + [ix[f"post_norm.{i}"] for i in range(L)] + \
        [ix["rope_cos"], ix["rope_sin"]]
    sp, sn = lib.put(pub["small"])
    op, on = lib.put(np.asarray(offs, dtype="<u4").tobytes())
    ex.pgw_set_small(sp, sn // 4, op, len(offs))
    ex.pgw_free(op, on)
    for lin in lins:
        ex.pgw_add_linear(lin["m"], lin["n"], 0, ix[f"scale.{lin['id']}"],
                          ix[f"bias.{lin['id']}"] if lin["bias"] else -1, lin["wnorm"])
    for li in range(nl):  # masks and check values of every linear come from the remote weight source
        if ex.pgw_set_lin_source(li, 1) != 0:
            raise SystemExit("pgw_set_lin_source refused")
    if ex.pgw_head_remote(ix["head_scale"], float(head["wnorm"])) != 0:
        raise SystemExit("pgw_head_remote refused")

    # ---- the source: pinned hints -------------------------------------------------------------------------
    hint_files: dict[str, bytes] = {}

    def part_of(mid: str) -> tuple[bytes, bytes]:
        """On demand: the matrix's part of its hint file by Range requests on the pieces the provider serves,
        checked against the manifest's SHA-256 for this matrix (the module checks the same pin again)."""
        e = ndm["matrices"][mid]
        out, off = bytearray(), 0
        for p in hints[e["hint"]]["pieces"]:
            lo, hi = max(e["off"], off), min(e["off"] + e["bytes"], off + int(p["bytes"]))
            if lo < hi:
                rr = http.get("/c/assets/" + p["file"], headers={"Range": f"bytes={lo - off}-{hi - off - 1}"})
                if rr.status_code != 206 or len(rr.content) != hi - lo:
                    raise SystemExit(f"range request on {p['file']}: {rr.status_code}, {len(rr.content)} bytes")
                st["down_hints"] += len(rr.content)
                out += rr.content
            off += int(p["bytes"])
        st["hint_parts"] += 1
        part = bytes(out)
        if a.tamper == "part" and not tampered[0]:
            part = part[:100] + bytes([part[100] ^ 4]) + part[101:]
            tampered[0] = True
        if hashlib.sha256(part).hexdigest() != e["sha256"]:
            raise Refused("hint_part_refused: the part is not the pinned hint of this matrix; it was not used")
        return part, bytes.fromhex(e["sha256"])

    def hint_of(mid: str) -> tuple[bytes, bytes]:
        if a.ondemand:
            return part_of(mid)
        e = ndm["matrices"][mid]
        name = e["hint"]
        if name not in hint_files:
            parts = []
            for p in hints[name]["pieces"]:
                b = (Path(a.hints) / p["file"]).read_bytes()
                if hashlib.sha256(b).hexdigest() != p["sha256"]:
                    raise SystemExit(f"hint piece {p['file']} does not match the manifest")
                parts.append(b)
            hint_files[name] = b"".join(parts)
        return hint_files[name][e["off"]:e["off"] + e["bytes"]], bytes.fromhex(e["sha256"])

    http = httpx.Client(base_url=a.url, timeout=3600.0)
    result: dict[str, Any] = {"ok": False, "tamper": a.tamper}
    t_ready = time.perf_counter()  # the core is configured: a page would accept a prompt now (--ondemand)
    fp = side["fingerprint"].encode()
    if ex.pgw_ndm_init(fp, len(fp), d, cs) != 0:
        raise SystemExit("pgw_ndm_init refused")
    # which linears this run needs: all, or (a tamper run that stops at the first reply) the first only
    first_only = a.tamper is not None
    need = [0] if first_only else list(range(nl + 1))
    # the core begins a pass only with a mask row of every linear: the runs that tamper with an online reply
    # need them all (and check values of the first linear only: its reply is the tampered one)
    need_masks = list(range(nl)) if a.tamper in ("online", "weights-online") else need
    mids = {li: (lins[li]["id"] if li < nl else head["linear"]) for li in need_masks}
    handles: dict[str, int] = {}
    tampered = [False]

    def register(mid: str) -> int:
        e = ndm["matrices"][mid]
        h, pin = hint_of(mid)
        if a.tamper == "hint" and not tampered[0]:
            h = h[:100] + bytes([h[100] ^ 4]) + h[101:]
            tampered[0] = True
        mb = mid.encode()
        rc = int(ex.pgw_ndm_matrix(mb, len(mb), e["m"], e["n"], h, len(h), pin))
        if rc == -8:
            raise Refused("hint_refused: the file is not the pinned hint (code -8); it was not kept")
        if rc < 0:
            raise SystemExit(f"pgw_ndm_matrix({mid}): {rc}")
        handles[mid] = rc
        return rc

    other: Any = None

    def other_provider() -> Any:
        nonlocal other
        if other is None:
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
            from pgw.service.ndm_provider import NdmProvider, PackMatrices, load_lib

            if not a.ndm_lib:
                raise SystemExit("--tamper weights* needs --ndm-lib (libpgw_ndm.so)")
            other = NdmProvider(load_lib(a.ndm_lib), OtherWeights(PackMatrices(a.pack)), d=d, cache_bytes=0)  # type: ignore[arg-type]
        return other

    try:
        for li in need_masks:
            f = register(mids[li])
            if li in need:
                assert ex.pgw_ndm_pair(f, register("t/" + mids[li])) == 0
        hf, ht = register("embed"), register("t/embed")
        assert ex.pgw_ndm_pair(hf, ht) == 0
        assert ex.pgw_ndm_lookup_init(hf, V, H, int(ndm["embed"]["tokens_per_column"])) == 0
        hint_files.clear()

        cfg = http.get("/c/config").json()
        if cfg.get("ndm") is not True:
            raise SystemExit("this provider does not offer /c/ndm (PGW_BROWSER_NDM=1)")
        r = http.post("/c/signup", json={"email": "harness@example.org"})
        r.raise_for_status()
        token = r.json()["token"]
        auth = {"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream"}

        def post(op: str, headr: dict[str, Any], payload: bytes, kind: str) -> tuple[dict[str, Any], bytes]:
            hb = json.dumps(headr, separators=(",", ":")).encode()
            body = struct.pack("<I", len(hb)) + hb + payload
            t0 = time.perf_counter()
            for _ in range(200):
                rr = http.post("/c/ndm/" + op, content=body, headers=auth)
                if rr.status_code != 429:
                    break
                time.sleep(min(30.0, float(rr.headers.get("retry-after", "1")) + 0.05))
            st["wait_" + ("masks" if kind == "key" else kind) + "_s"] += time.perf_counter() - t0
            if rr.status_code != 200:
                raise SystemExit(f"/c/ndm/{op}: {rr.status_code} {rr.text[:200]}")
            st["up_" + kind] += len(body)
            if op in ("key", "drop"):
                return rr.json(), b""
            raw = rr.content
            st["down_" + kind] += len(raw)
            (n,) = struct.unpack_from("<I", raw)
            return json.loads(raw[4:4 + n]), raw[4 + n:]

        def group(kind: str, jobs: list[tuple[str, int]]) -> dict[str, tuple[np.ndarray, np.ndarray] | int]:
            """One slot group: ``(matrix id, rows)`` jobs under one fresh key. Verified rows per matrix (or, for
            the lookup's matrices, the rows kept inside the source)."""
            ck = "client_check_s" if kind == "checks" else "client_mask_s"
            t0 = time.process_time()
            if (rc := ex.pgw_ndm_group_begin(os.urandom(32))) != 0:
                raise SystemExit(f"group_begin: {rc}")
            key = lib.ndm_out()
            st[ck] += time.process_time() - t0
            kid = post("key", {"fp": side["fingerprint"], "slots": d}, key, "key")[0]["key"]
            st["key_requests"] += 1
            out: dict[str, tuple[np.ndarray, np.ndarray] | int] = {}
            for mid, rows in jobs:
                h, e = handles[mid], ndm["matrices"][mid]
                t0 = time.process_time()
                if (rc := (ex.pgw_ndm_request_short if a.ondemand else ex.pgw_ndm_request)(h, rows)) != 0:
                    raise SystemExit(f"request({mid}): {rc}")
                bodies = lib.ndm_out()
                st[ck] += time.process_time() - t0
                slots = rows + cs
                mhead = {"fp": side["fingerprint"], "key": kid, "matrix": mid, "slots": slots}
                if a.ondemand:  # short bodies: 3 bytes per value for the mask rows, 7 for the check slots
                    mhead["short"] = rows
                    whole = expand_short(bodies, len(bodies) // (rows * 3 + cs * 7), rows, slots)
                else:
                    whole = bodies
                if a.tamper == "short" and not tampered[0] and kind == "masks":
                    # a provider that puts a value into high bits the client did not send (true weights)
                    from pgw.service.ndm_provider import NdmProvider, PackMatrices, load_lib

                    if not a.ndm_lib:
                        raise SystemExit("--tamper short needs --ndm-lib (libpgw_ndm.so)")
                    prov = NdmProvider(load_lib(a.ndm_lib), PackMatrices(a.pack), d=d, cache_bytes=0)
                    raw = bytearray(whole)
                    raw[5 * slots * 7 + 4] ^= 1  # feature 5, slot 0, bit 32 of the body
                    reply, _ = prov.masks(mid, prov.unpack_key(key), bytes(raw), slots)
                    tampered[0] = True
                    rc = int(ex.pgw_ndm_finish(h, reply, len(reply)))
                    if rc != 0:
                        raise Refused(f"mask_reply_refused (code {rc}) for {mid}: nothing of it was released")
                    raise SystemExit("a reply made from changed short bodies was accepted")
                if a.tamper in ("weights", "weights-checks") and not tampered[0] and \
                        (kind == "checks") == (a.tamper == "weights-checks"):
                    # a provider computing with other weights: the same kernels on a matrix with one entry changed
                    prov = other_provider()
                    beta = prov.unpack_key(key)
                    reply, _ = prov.masks(mid, beta, whole, slots)
                    tampered[0] = True
                else:
                    hd, reply = post("masks", mhead, bodies, kind)
                    ms = hd.get("ms", {})
                    st["prov_operand_ms"] += ms.get("operand", 0.0)
                    st["prov_gemm_ms"] += ms.get("gemm", 0.0)
                    st["prov_keyswitch_ms"] += ms.get("keyswitch", 0.0)
                    st["prov_mask_total_ms"] += ms.get("total", 0.0)
                st["check_requests" if kind == "checks" else "mask_requests"] += 1
                if a.tamper in ("mask", "checks") and not tampered[0] and (kind == "checks") == (a.tamper == "checks"):
                    reply = reply[:1000] + bytes([reply[1000] ^ 16]) + reply[1001:]
                    tampered[0] = True
                t0 = time.process_time()
                rc = int(ex.pgw_ndm_finish(h, reply, len(reply)))
                if rc != 0:
                    raise Refused(f"mask_reply_refused (code {rc}) for {mid}: nothing of it was released")
                if mid in ("embed", "t/embed"):
                    out[mid] = int(ex.pgw_ndm_lookup_keep(h))
                else:
                    rr_ = np.empty(rows * e["n"], dtype=np.uint32)
                    wr_ = np.empty(rows * e["m"], dtype=np.uint32)
                    if (rc := ex.pgw_ndm_take(h, rr_.ctypes.data, wr_.ctypes.data)) != rows:
                        raise SystemExit(f"take({mid}): {rc}")
                    out[mid] = (rr_, wr_)
                st[ck] += time.process_time() - t0
            ex.pgw_ndm_group_end()
            post("drop", {"key": kid}, b"", "key")
            return out

        cpu0 = proc_cpu(a.provider_pid) if a.provider_pid else 0.0
        t_all = time.perf_counter()

        # ---- check values, once: a mask request on every transposed matrix -------------------------------------
        t0 = time.perf_counter()
        got = group("checks", [("t/" + mids[li], K) for li in need] + [("t/embed", K)])
        for li in need:
            u, uw = got["t/" + mids[li]]  # type: ignore[misc]
            if (rc := ex.pgw_import_checks(li, u.ctypes.data, uw.ctypes.data)) != 0:
                raise SystemExit(f"import_checks({li}): {rc}")
            u[:] = 0
            uw[:] = 0
        checks_s = time.perf_counter() - t0
        cpu_checks = (proc_cpu(a.provider_pid) - cpu0) if a.provider_pid else None

        # ---- masks: groups of G rows for every linear, the head and the lookup -----------------------------
        groups: list[dict[str, float]] = []

        def fill(rows: int, head_rows: int = -1, embed_rows: int = -1, keep: bool = True) -> None:
            head_rows = rows if head_rows < 0 else head_rows
            embed_rows = rows if embed_rows < 0 else embed_rows
            c0 = proc_cpu(a.provider_pid) if a.provider_pid else 0.0
            before = {k: st[k] for k in ("prov_operand_ms", "prov_gemm_ms", "prov_keyswitch_ms", "prov_mask_total_ms",
                                         "up_masks", "down_masks", "up_key")}
            t0 = time.perf_counter()
            jobs = [(mids[li], rows if li < nl else head_rows) for li in need_masks if (rows if li < nl else head_rows) > 0]
            if embed_rows > 0 and keep:
                jobs.append(("embed", embed_rows))
            got = group("masks", jobs)
            for li in need_masks:
                if mids[li] not in got:
                    continue
                r_, wr_ = got[mids[li]]  # type: ignore[misc]
                n_ = rows if li < nl else head_rows
                if keep and ex.pgw_import_masks(li, n_, r_.ctypes.data, wr_.ctypes.data) != n_:
                    raise SystemExit(f"import_masks({li}) refused")
                r_[:] = 0
                wr_[:] = 0
            g = {"rows": rows, "head_rows": head_rows, "embed_rows": embed_rows if keep else 0,
                 "wall_s": round(time.perf_counter() - t0, 2)}
            g.update({k[5:-3] + "_s": round((st[k] - v) / 1e3, 2) for k, v in before.items() if k.startswith("prov_")})
            g["up_MB"] = round((st["up_masks"] + st["up_key"] - before["up_masks"] - before["up_key"]) / 1e6, 2)
            g["down_MB"] = round((st["down_masks"] - before["down_masks"]) / 1e6, 2)
            if a.provider_pid:
                g["provider_cpu_s"] = round(proc_cpu(a.provider_pid) - c0, 1)
                g["provider_rss_MB"], g["provider_peak_rss_MB"] = (round(x) for x in proc_rss_mb(a.provider_pid))
            groups.append(g)

        todo = {"rows": len(ids) + ntok - 1, "head": ntok}  # what the run may still use (the page: the turn)

        def ensure(rows: int) -> None:
            if not a.ondemand:
                while min([int(ex.pgw_masks_left_of(li)) for li in need_masks] + [int(ex.pgw_ndm_lookup_left())]) < rows:
                    fill(G)
                return
            # the page's plan (client.js, planDemand): a pass that lacks rows gets its rows plus --ahead; later
            # groups are whole, bounded by what the run may still use
            dec_ids = [li for li in need_masks if li < nl]
            left = min([int(ex.pgw_masks_left_of(li)) for li in dec_ids] or [0])
            head_left = int(ex.pgw_masks_left_of(nl)) if nl in need_masks else G
            first = not groups
            if left >= rows and head_left >= 1 and int(ex.pgw_ndm_lookup_left()) >= rows:
                return
            if first:
                dec_t = min(G, max(rows, min(todo["rows"], rows + a.ahead)))
                head_t = min(G, max(1, min(todo["head"], 1 + a.ahead)))
            else:
                dec_t, head_t = min(G, max(rows, todo["rows"])), min(G, max(1, todo["head"]))
            fill(max(0, dec_t - left), max(0, head_t - head_left) if nl in need_masks else 0,
                 max(0, dec_t - int(ex.pgw_ndm_lookup_left())))

        # ---- the stream -------------------------------------------------------------------------------------
        ws_url = a.url.replace("http", "ws", 1) + cfg.get("stream", "/c/stream")
        ws: Any = None
        seq = [0]

        def open_stream() -> Any:
            w = connect(ws_url, max_size=None, compression=None, origin=a.url)  # type: ignore[arg-type]
            w.send(json.dumps({"token": token}))
            hello = json.loads(w.recv())
            if hello.get("ok") is not True:
                raise SystemExit(f"stream refused: {hello}")
            return w

        open_stream().close()  # fail now, not after minutes of masks, if the stream is not available

        def stream(fp_: str, linear: str, rows: int, xhat: bytes) -> bytes:
            nonlocal ws
            if ws is None:
                ws = open_stream()
            seq[0] += 1
            req = msgpack.packb({"v": 1, "type": "compute", "id": f"n{seq[0]}", "fp": fp_, "ring": a.ring,
                                 "items": [{"linear": linear, "rows": rows, "x_hat": xhat}]})
            t0 = time.perf_counter()
            ws.send(req)
            raw = ws.recv()
            st["wait_stream_s"] += time.perf_counter() - t0
            if isinstance(raw, str):
                raise SystemExit(f"stream: {raw}")
            msg = msgpack.unpackb(raw, raw=False)
            if msg["type"] != "compute_result":
                raise SystemExit(f"provider error: {msg.get('code')} {msg.get('message')}")
            st["trips"] += 1
            st["up_stream"] += len(req)
            st["down_stream"] += len(raw)
            st["prov_stream_ms"] += float(msg.get("timing", {}).get("compute_ms", 0.0))
            return bytes(msg["items"][0]["y_hat"])

        def run_pass(row_ids: list[int]) -> int:
            n = len(row_ids)
            ensure(n)
            todo["rows"] -= n
            todo["head"] -= 1
            t0 = time.process_time()
            arr = (C.c_uint32 * n)(*row_ids)
            if (rc := ex.pgw_ndm_lookup_prepare(arr, n)) != 0:
                raise SystemExit(f"lookup_prepare: {rc}")
            x = lib.ndm_out()
            st["client_lookup_s"] += time.process_time() - t0
            hd, y = post("apply", {"fp": side["fingerprint"], "matrix": "embed", "rows": n}, x, "apply")
            st["apply_requests"] += 1
            st["prov_apply_ms"] += hd.get("ms", {}).get("apply", 0.0)
            if a.tamper == "apply" and not tampered[0]:
                y = y[:40] + bytes([y[40] ^ 1]) + y[41:]
                tampered[0] = True
            t0 = time.process_time()
            emb = np.empty(n * H, dtype=np.uint16)
            rc = int(ex.pgw_ndm_lookup_finish(y, len(y), emb.ctypes.data, emb.size))
            st["client_lookup_s"] += time.process_time() - t0
            if rc != 0:
                raise Refused(f"lookup_reply_refused (code {rc}): no embedding row was released")
            t0 = time.process_time()
            if (rc := ex.pgw_pass_begin_rows(arr, n, emb.ctypes.data, emb.size)) != 0:
                raise SystemExit(f"pass_begin_rows: {rc}")
            emb[:] = 0
            while True:
                li = int(ex.pgw_trip_prepare())
                if li < 0:
                    raise SystemExit(f"trip_prepare: {li}")
                if li >= nl:
                    break
                xhat = C.string_at(ex.pgw_out_ptr(), ex.pgw_out_len())
                st["client_core_s"] += time.process_time() - t0
                y = stream(side["fingerprint"], lins[li]["id"], n, xhat)
                if a.tamper == "online" and not tampered[0]:
                    y = y[:5] + bytes([y[5] ^ 1]) + y[6:]
                    tampered[0] = True
                if a.tamper == "weights-online" and not tampered[0]:
                    # what a provider whose W8[3, 5] is larger by one returns: row 3 gets one more x_hat[5]
                    yy = np.frombuffer(y, dtype="<u4").reshape(n, lins[li]["m"]).copy()
                    xx = np.frombuffer(xhat, dtype="<u4").reshape(n, lins[li]["n"])
                    yy[:, 3] += xx[:, 5]
                    y = yy.tobytes()
                    tampered[0] = True
                t0 = time.process_time()
                if (rc := int(ex.pgw_trip_finish(y, len(y)))) != 0:
                    raise Refused(f"online_reply_refused (code {rc}): the reply was not used")
            if (li := int(ex.pgw_head_prepare())) != nl:
                raise SystemExit(f"head_prepare: {li}")
            xhat = C.string_at(ex.pgw_out_ptr(), ex.pgw_out_len())
            st["client_core_s"] += time.process_time() - t0
            y = stream(head["fingerprint"], head["linear"], 1, xhat)
            t0 = time.process_time()
            tok = int(ex.pgw_head_finish(y, len(y)))
            st["client_core_s"] += time.process_time() - t0
            if tok < 0:
                raise Refused(f"head_reply_refused (code {tok})")
            return tok

        out: list[int] = []
        ensure(len(ids))
        todo["rows"] += 0
        ttfm_s = time.perf_counter() - t_all
        snap0 = dict(st)
        t_gen = time.perf_counter()
        cpu_gen0 = proc_cpu(a.provider_pid) if a.provider_pid else 0.0
        gcount0 = len(groups)
        out.append(run_pass(ids))
        first_sha = hashlib.sha256(C.string_at(ex.pgw_logits_ptr(), 4 * V)).hexdigest()
        t_first = time.perf_counter()
        snap1 = dict(st)
        g_wall_decode = 0.0
        while len(out) < ntok:
            gb = len(groups)
            out.append(run_pass([out[-1]]))
            g_wall_decode += sum(g["wall_s"] for g in groups[gb:])
        t_end = time.perf_counter()
        if a.tamper:
            raise SystemExit("a tampered reply was accepted")
        full: dict[str, Any] | None = None
        if a.ondemand and a.full_group:
            fill(G, G, G, keep=False)
            full = groups.pop()

        equal = out == want
        logits_ok = first_sha == turn["logits_sha256"][0]
        dec = max(1, ntok - 1)
        positions = len(ids) + ntok - 1

        def delta(k: str, s0: dict[str, float] = snap1) -> float:
            return st[k] - s0[k]

        mask_rows = sum(g["rows"] for g in groups)
        mats_all = ndm["matrices"]
        result.update({
            "ok": bool(equal and logits_ok), "mode": "thin: no weights, no head, no embedding table in the client",
            "tokens": ntok, "tokens_equal_native": equal, "first_logits_bit_identical": logits_ok,
            "prompt_rows": len(ids), "positions": positions, "linears_remote": nl, "head_remote": True,
            "group_rows": G, "slots": d, "check_slots": cs, "checks": K,
            "download_MB": {"hints_masks": round(sum(int(hints[n]["bytes"]) for n in hints if not n.startswith("t_")) / 1e6, 1),
                            "hints_check_values": round(sum(int(hints[n]["bytes"]) for n in hints if n.startswith("t_")) / 1e6, 1),
                            "small_tensors": round(len(pub["small"]) / 1e6, 2)},
            "trips_per_token": {"stream": round(delta("trips") / dec, 2), "embedding_lookup": round(delta("apply_requests") / dec, 2),
                                "masks_amortised": round((len(need_masks) + 3) / G, 2)},
            "check_values": {"wall_s": round(checks_s, 1), "provider_cpu_s": cpu_checks and round(cpu_checks, 1),
                             "up_MB": round(st["up_checks"] / 1e6, 2), "down_MB": round(st["down_checks"] / 1e6, 2),
                             "client_cpu_s": round(st["client_check_s"], 2), "requests": int(st["check_requests"])},
            "mask_groups": groups,
            "masks_per_position": {
                "up_MB": round((st["up_masks"] + st["up_key"]) / 1e6 / max(1, mask_rows), 3),
                "down_MB": round(st["down_masks"] / 1e6 / max(1, mask_rows), 3),
                "client_cpu_s": round(st["client_mask_s"] / max(1, mask_rows), 3),
                "provider_operand_s": round(st["prov_operand_ms"] / 1e3 / max(1, mask_rows), 3),
                "provider_gemm_s": round(st["prov_gemm_ms"] / 1e3 / max(1, mask_rows), 4),
                "provider_keyswitch_s": round(st["prov_keyswitch_ms"] / 1e3 / max(1, mask_rows), 4)},
            "online_per_token": {
                "up_MB": round((delta("up_stream") + delta("up_apply")) / 1e6 / dec, 3),
                "down_MB": round((delta("down_stream") + delta("down_apply")) / 1e6 / dec, 3),
                "client_cpu_ms": round(1e3 * (delta("client_core_s") + delta("client_lookup_s")) / dec, 1),
                "client_lookup_cpu_ms": round(1e3 * delta("client_lookup_s") / dec, 1),
                "provider_stream_ms": round(delta("prov_stream_ms") / dec, 1),
                "provider_lookup_ms": round(delta("prov_apply_ms") / dec, 1),
                "wall_ms_without_mask_waits": round(1e3 * (t_end - t_first - g_wall_decode) / dec, 1)},
            "prompt_pass": {"wall_s": round(t_first - t_gen, 2), "up_MB": round((delta("up_stream", snap0) - delta("up_stream") + delta("up_apply", snap0) - delta("up_apply")) / 1e6, 2)},
            "time_to_first_masks_s": round(ttfm_s, 1), "total_s": round(t_end - t_all, 1),
            # everything this client moved until the first token existed (snap1), by kind
            "first_token": {
                "wall_s_since_ready": round(t_first - t_ready, 1),
                "up_MB": round(sum(v for k, v in snap1.items() if k.startswith("up_")) / 1e6, 2),
                "down_MB": round(sum(v for k, v in snap1.items() if k.startswith("down_")) / 1e6, 2),
                "up_by_kind_MB": {k[3:]: round(v / 1e6, 2) for k, v in snap1.items() if k.startswith("up_")},
                "down_by_kind_MB": {k[5:]: round(v / 1e6, 2) for k, v in snap1.items() if k.startswith("down_")},
                "hint_parts": int(snap1["hint_parts"]), "mask_groups": gcount0},
            "ondemand": bool(a.ondemand), "short_bodies": bool(a.ondemand), "ahead": a.ahead if a.ondemand else None,
            "whole_group_after_the_run": full,
            "matrices": len(mats_all),
        })
        if a.provider_pid:
            result["provider_cpu_s_total"] = round(proc_cpu(a.provider_pid) - cpu0, 1)
            result["provider_cpu_s_generation_incl_masks_made_then"] = round(proc_cpu(a.provider_pid) - cpu_gen0, 1)
            result["provider_rss_MB"], result["provider_peak_rss_MB"] = (round(x) for x in proc_rss_mb(a.provider_pid))
            result["mask_groups_before_generation"] = gcount0
    except Refused as exc:
        result.update({"ok": False, "refused": str(exc), "expected": a.tamper is not None})
        print(json.dumps(result))
        return 0 if a.tamper else 1
    finally:
        ex.pgw_ndm_close()
        http.close()
    print(json.dumps(result, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
