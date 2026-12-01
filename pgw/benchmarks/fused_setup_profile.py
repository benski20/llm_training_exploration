"""First-use setup of the fused schedule's pks-v3 hint, phase by phase, at 7B shapes on this machine.

A model variant such as ``qwen2.5-7b-instruct-fast`` (and ``schedule="fused"``) makes its masks with ``pks-v3``.
Before the first mask the client's factory needs a hint store over the fused linears; with ``hint="auto"`` the
provider computes ``H = W8 A mod 2^56`` and the client checks it and finishes it
(:func:`pgw.provision.client.ensure_provider_hint`). On RunPod (2026-12-01, run 3) a 16-vCPU client next to an L40S
was still in this setup 28 minutes after it asked for the hint. This script times, on synthetic layers of the 7B's
shapes, every step the client takes and every step the provider takes on its host CPU, and scales them to the
whole model. The provider's GPU GEMM cannot be measured here (no GPU): the model takes it from ``--gpu-rows-per-s``.

    python benchmarks/fused_setup_profile.py --compare --out benchmarks/results/fused_setup/profile.json

Client, per linear ``(m, n)``: ``check_init`` (the challenge's ``A X`` from the public seed), ``check_weights``
(``U^T W8``, the row norm); per row of ``H`` (7 bytes x 4096): ``decode`` (56-bit entries to uint64), ``check_h``
(``U^T (H X)``), ``keyswitch`` (``keyswitch(switch_hint(H), k)``: the stored hint rows), ``digest``.

Provider host, per linear: ``a_rows`` (``A`` from the seed, ``n x 4096`` uint64); per 2,048-row block, before the
change: ``a_transpose`` (``A``'s bytes laid out for the device and uploaded, again for every block),
``weight_copy`` (the whole linear's weight from the device to the host, again for every block), ``planes_u64`` and
``encode`` (device planes to uint64, mask, 7-byte wire form); after: ``planes_h56`` only (``A``'s bytes and the
weight are kept per linear).

``--compare`` runs the client's pipeline for one linear against an ``H`` held in memory (no provider time), the
old way (256-row requests, every stage after the other) and the new way (2,048-row requests decoded on the fetch
threads, the check next to the key switch), and checks that both stores are byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

#: Output rows of the 7B's fused linears: per layer qkv 4,608 + o 3,584 + gate_up 37,888 + down 3,584, 28 layers,
#: plus the folded LM head (152,064). The variant converts 7 layers to one trip; its tables have the same rows.
ROWS_7B = 28 * (4608 + 3584 + 37888 + 3584) + 152064
LINEARS_7B = 99
#: ``(rows, in_features, linears)`` groups of the 7B's fused linears (the per-linear costs grow with ``n``).
GROUPS_7B = ((28 * (4608 + 37888) + 152064, 3584, 57), (28 * 3584, 3584, 28), (28 * 3584, 18944, 28))
BLOCK = 2048


def _t(fn: Any, reps: int = 1) -> tuple[float, Any]:
    best, out = float("inf"), None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def client_profile(rows: int, chunk_rows: int, n_list: list[int], threads: int, reps: int) -> dict[str, Any]:
    from pgw.core.prng import new_seed
    from pgw.hemask import pks
    from pgw.hemask.hint_gemm import HintGemm, hint_rows
    from pgw.hemask.pks_backend import row_norm
    from pgw.provision.hintcheck import LinearHCheck, decode_h56, encode_h56

    rng = np.random.default_rng(7)
    a_seed, ks_seed = new_seed(), new_seed()
    k_hat = pks.ks_a(ks_seed)[None].astype(np.uint32)
    out: dict[str, Any] = {}
    for n in n_list:
        w = rng.integers(-127, 128, size=(rows, n), dtype=np.int8)
        key = f"0.synthetic{n}"
        rec: dict[str, float] = {}
        gemm = HintGemm(a_seed, n, key, n_threads=threads)
        rec["local_gemm_s_per_row"], h = _t(lambda gemm=gemm, w=w: gemm(w[:chunk_rows]))
        rec["local_gemm_s_per_row"] /= chunk_rows  # what hint="local" pays instead of the provider's H
        gemm.close()
        raw = encode_h56(h)
        rec["check_init_s"], ck = _t(lambda n=n, key=key: LinearHCheck(a_seed, key, rows, n))
        rec["check_weights_s_per_row"] = _t(lambda ck=ck, w=w: (ck.add_weights(0, w), row_norm(w)))[0] / rows
        rec["decode_s_per_row"] = _t(lambda raw=raw: decode_h56(raw, chunk_rows), reps)[0] / chunk_rows
        ck2 = LinearHCheck(a_seed, key, chunk_rows * (reps + 1), n)
        tt = []
        for i in range(reps):
            t0 = time.perf_counter()
            ck2.add_h(i * chunk_rows, h)
            tt.append(time.perf_counter() - t0)
        rec["check_h_s_per_row"] = min(tt) / chunk_rows
        rec["keyswitch_s_per_row"], hint = _t(lambda h=h: hint_rows(h, k_hat, n_threads=threads), reps)
        rec["keyswitch_s_per_row"] /= chunk_rows
        rec["digest_s_per_row"] = _t(lambda hint=hint: hashlib.sha256(hint.tobytes()).digest(), reps)[0] / chunk_rows
        rec["h_bytes_per_row"] = len(raw) / chunk_rows
        rec["hint_bytes_per_row"] = hint.nbytes / chunk_rows
        out[str(n)] = {k: round(v, 9) for k, v in rec.items()}
    return out


def provider_host_profile(n_list: list[int], reps: int) -> dict[str, Any]:
    """Seconds of the provider's host CPU per linear and per 2,048-row block, before and after."""
    from pgw.hemask import pks
    from pgw.hemask.fastmm import planes_to_u64
    from pgw.provision.hintcheck import encode_h56
    from pgw.service.provision import a_rows, planes_h56

    seed = b"\x05" * 32
    m56 = np.uint64((1 << 56) - 1)
    out: dict[str, Any] = {}
    for n in n_list:
        rec: dict[str, float] = {}
        rec["a_rows_before_s"], a = _t(lambda n=n: pks.a_mlwe_rows(pks.public_ring_rows(seed, n, "x")), reps)
        rec["a_rows_after_s"], a2 = _t(lambda n=n: a_rows(seed, n, "x"), reps)
        assert np.array_equal(a, a2)
        cols = a.shape[1]
        rec["a_transpose_s_per_block"] = _t(lambda a=a, cols=cols, n=n: np.ascontiguousarray(
            np.asarray(a, dtype="<u8").T).view(np.uint8).reshape(cols, n, 8), reps)[0]
        planes = np.random.default_rng(1).integers(-128, 128, size=(BLOCK, 8, cols), dtype=np.int8)
        rec["planes_u64_s_per_block"], h = _t(lambda planes=planes: planes_to_u64(planes) & m56, reps)
        rec["encode_s_per_block"], old = _t(lambda h=h: encode_h56(h), reps)
        rec["planes_h56_s_per_block"], new = _t(lambda planes=planes: planes_h56(planes), reps)
        assert old == new
        # the whole weight of the linear, host copy (stands in for the device-to-host copy of a fused lane entry)
        w = np.zeros((37888 if n == 3584 else 3584, n), dtype=np.int8)
        rec["weight_copy_s_per_block"] = _t(lambda w=w: np.ascontiguousarray(w.copy()), reps)[0]
        rec["before_s_per_block"] = (rec["a_transpose_s_per_block"] + rec["planes_u64_s_per_block"]
                                     + rec["encode_s_per_block"] + rec["weight_copy_s_per_block"])
        rec["after_s_per_block"] = rec["planes_h56_s_per_block"]
        out[str(n)] = {k: round(v, 5) for k, v in rec.items()}
    return out


def model_7b(client: dict[str, Any], host: dict[str, Any], *, link_gbit: float, gpu_rows_per_s: float, cores: int,
             here: int, after: bool) -> dict[str, float]:
    """Seconds of the whole 7B hint setup from the measured per-row / per-block figures (taken with ``here``
    threads), for a client with ``cores`` cores (its per-row work is threaded over rows and scales with them).

    Before: per chunk the provider's block, the transfer and the client's stages follow each other except for two
    requests fetched ahead; the model adds the provider's and the client's time (an upper bound of that overlap) --
    and the provider's host work per block is the old one. After: the provider and the wire run next to the
    client's work, so the total is the larger of the two sides, and the check runs next to the key switch."""
    scale = here / max(1, cores)
    per = dict.fromkeys(("provider_a_rows", "provider_host_blocks", "provider_gpu_gemm", "wire", "check_init",
                         "check_weights", "decode", "check_h", "keyswitch", "digest"), 0.0)
    for rows, n, count in GROUPS_7B:
        c, h = client[str(n)], host[str(n)]
        per["provider_a_rows"] += count * h["a_rows_after_s" if after else "a_rows_before_s"]
        per["provider_host_blocks"] += rows / BLOCK * h["after_s_per_block" if after else "before_s_per_block"]
        per["provider_gpu_gemm"] += rows / gpu_rows_per_s
        per["wire"] += rows * c["h_bytes_per_row"] * 8 / (link_gbit * 1e9)
        per["check_init"] += count * c["check_init_s"] * scale
        per["check_weights"] += rows * c["check_weights_s_per_row"] * scale
        for k in ("decode", "check_h", "keyswitch"):
            per[k] += rows * c[f"{k}_s_per_row"] * scale
        per["digest"] += rows * c["digest_s_per_row"]  # one thread either way
    provider = sum(per[k] for k in ("provider_a_rows", "provider_host_blocks", "provider_gpu_gemm", "wire"))
    side = per["check_init"] + per["check_weights"]  # after: prepared next to the previous linear's blocks
    main = per["decode"] + per["check_h"] + per["keyswitch"] + per["digest"]
    if after:
        mine = max(per["decode"] + per["keyswitch"] + per["digest"], per["check_h"] + side)
        per["total_s"] = max(provider, mine)
    else:
        per["total_s"] = provider + side + main
    per["provider_side_s"] = provider
    return {k: round(v, 1) for k, v in per.items()}


def compare(m: int, n: int, threads: int, tmp: Path) -> dict[str, Any]:
    """The client's pipeline for one linear against an ``H`` held in memory, old way and new: seconds, identity."""
    from pgw.hemask.hint_gemm import HintGemm
    from pgw.provision import client as pc
    from pgw.provision.hintcheck import encode_h56

    rng = np.random.default_rng(11)
    w = rng.integers(-127, 128, size=(m, n), dtype=np.int8)
    key, fp = "0.synthetic", "ab" * 32
    seeds = (b"\x01" * 32, b"\x02" * 32)
    gemm = HintGemm(seeds[0], n, key, n_threads=threads)
    wire = b"".join(encode_h56(gemm(w[r:r + 1024])) for r in range(0, m, 1024))
    gemm.close()
    per_row = 4096 * 7

    class Session:
        def request(self, method: str, path: str, json: Any = None) -> Any:
            job = {"job": "j", "scheme": "pks-v3", "form": "h56", "rows_per_chunk": 256, "max_rows": BLOCK,
                   "linears": [{"key": key, "m": m, "n": n}]}
            return type("Resp", (), {"json": lambda self: job})()

        def get_bytes(self, path: str, **q: Any) -> bytes:
            r0 = int(q["row0"]) if "rows" in q else 256 * int(q["chunk"])
            rows = int(q["rows"]) if "rows" in q else min(256, m - r0)
            return wire[r0 * per_row:(r0 + rows) * per_row]

    out: dict[str, Any] = {"m": m, "n": n, "threads": threads}
    stores = {}
    for mode in ("before", "after"):
        os.environ[pc.ENV_HINT_PIPELINE] = "0" if mode == "before" else "1"
        try:
            t0 = time.perf_counter()
            pc.ensure_provider_hint(tmp / mode, fp, {key: (m, n)}, {key: w}, Session(), mac_key=b"k" * 32,
                                    _seeds=seeds)
            out[f"{mode}_s"] = round(time.perf_counter() - t0, 2)
        finally:
            os.environ.pop(pc.ENV_HINT_PIPELINE, None)
        d = next((tmp / mode).glob("*-n8192"))
        stores[mode] = hashlib.sha256((d / f"{key}.npy").read_bytes()).hexdigest()
    out["identical"] = stores["before"] == stores["after"]
    out["before_us_per_row"] = round(1e6 * out["before_s"] / m, 1)
    out["after_us_per_row"] = round(1e6 * out["after_s"] / m, 1)
    return out


def local_build(tmp: Path) -> dict[str, Any]:
    """``hint="local"`` end to end (GEMM, key switch, file, digest) on one linear of each of the 7B's widths, and
    the whole model's fused linears at those per-row times (what ``hint="auto"`` falls back to when it is faster)."""
    from pgw.hemask.pks_backend import PKSHintStore
    from pgw.provision import client as pc

    rng = np.random.default_rng(3)
    out: dict[str, Any] = {}
    per: dict[int, float] = {}
    for m, n in ((8192, 3584), (3584, 18944)):
        w = rng.integers(-127, 128, size=(m, n), dtype=np.int8)
        t0 = time.perf_counter()
        st = PKSHintStore.write(tmp / f"local{n}", "ab" * 32, b"\x01" * 32, b"\x02" * 32,
                                iter([pc._local_linear("0.x", w, b"\x01" * 32)]))
        per[n] = (time.perf_counter() - t0) / m
        st.close()
        out[f"us_per_row_n{n}"] = round(1e6 * per[n], 1)
    out["model_7b_s"] = round(sum(rows * per[n] for rows, n, _ in GROUPS_7B), 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, default=2048, help="rows of each synthetic linear")
    ap.add_argument("--chunk-rows", type=int, default=256)
    ap.add_argument("--n", default="3584,18944", help="in_features to measure (the 7B's two widths)")
    ap.add_argument("--threads", type=int, default=0, help="0: every available CPU")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gpu-rows-per-s", type=float, default=20000.0,
                    help="ASSUMED rows of H per second of the provider's GPU GEMM (not measured)")
    ap.add_argument("--compare", action="store_true", help="also run the client's pipeline for one linear, old/new")
    ap.add_argument("--compare-rows", type=int, default=8192)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from pgw.core.cpus import available_cpus

    threads = a.threads or max(1, available_cpus() or 1)
    ns = [int(x) for x in a.n.split(",")]
    res: dict[str, Any] = {"machine": {"cpus": available_cpus(), "load_1m": round(os.getloadavg()[0], 2)},
                           "threads": threads, "client": client_profile(a.rows, a.chunk_rows, ns, threads, a.reps),
                           "provider_host": provider_host_profile(ns, a.reps)}
    res["model_7b"] = {"rows": ROWS_7B, "linears": LINEARS_7B, "h_gb": round(ROWS_7B * 4096 * 7 / 1e9, 1),
                       "gpu_rows_per_s_assumed": a.gpu_rows_per_s}
    for name, (gbit, cores) in {"16cpu_3gbit": (3.0, 16), "4cpu_1gbit": (1.0, 4)}.items():
        for after in (False, True):
            res["model_7b"][("after_" if after else "before_") + name] = model_7b(
                res["client"], res["provider_host"], link_gbit=gbit, gpu_rows_per_s=a.gpu_rows_per_s, cores=cores,
                here=threads, after=after)
    if a.compare:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            res["compare"] = compare(a.compare_rows, 3584, threads, Path(td))
            res["local_build"] = local_build(Path(td))
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
