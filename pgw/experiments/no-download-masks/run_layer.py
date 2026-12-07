"""One real decoder layer of a pack through the no-download mask path, measured; extrapolated to a token.

    cd pgw && PYTHONPATH=src:experiments/no-download-masks python experiments/no-download-masks/run_layer.py \
        --pack /root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct --layer 0 --slots 64 --real 50 \
        --out experiments/no-download-masks/results/layer0_d64.json

What it does: a publisher builds the public hint of the layer's four linears from the int8 weights; a client
that holds only the hint, the shapes and its own secrets asks the provider for the masks of ``--real`` token
positions plus 14 check slots; every decrypted value is compared with ``W8 r mod 2^32`` computed directly.
With ``--transposed`` it also gets the check values ``B W8`` of a secret two-vector basis the same way.

The timings are of this numpy reference on the CPU (slow: no native kernels at these layouts). Bytes are exact
counts of what would cross the wire. UNREVIEWED DESIGN, experiment only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nd_masks as nd
import numpy as np
from roles import Client, Provider

KINDS = ("qkv", "o", "gate_up", "down")
CHECKS = 14


def direct(w8: np.ndarray, r: np.ndarray) -> np.ndarray:
    return (w8.astype(np.int64) @ r.T.astype(np.int64)).T & 0xFFFFFFFF


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--slots", type=int, default=64, help="slots per group (16, 32, 64, 128, 256)")
    ap.add_argument("--real", type=int, default=50, help="token positions in the group (the rest: check slots)")
    ap.add_argument("--transposed", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from safetensors import safe_open

    pack = Path(args.pack)
    manifest = json.loads((pack / "manifest.json").read_text())
    layers = manifest["arch"]["num_layers"]
    lay = nd.Layout(args.slots)
    if args.real + CHECKS > lay.d:
        raise SystemExit("--real plus 14 check slots must fit in one group")
    with safe_open(str(pack / "linears-00000-of-00001.safetensors"), "np") as f:
        weights = {f"{args.layer}.{k}": np.ascontiguousarray(f.get_tensor(f"linears.{args.layer}.{k}.weight"))
                   for k in KINDS}
    rows = sum(w.shape[0] for w in weights.values())
    ins = sum(w.shape[1] for w in weights.values())
    for lid, w in weights.items():
        norm = float(np.sqrt((w.astype(np.float64) ** 2).sum(axis=1)).max())
        if not lay.noise_ok(norm):
            raise SystemExit(f"{lid}: row norm {norm:.0f} is outside the noise budget")

    provider = Provider(weights, manifest["fingerprint"], lay)
    hints = provider.publish_hints()
    pins = {lid: nd.hint_digest(h) for lid, h in hints.items()}
    del weights  # from here on only the provider object holds W8; `ref` below re-reads it for the comparison

    client = Client({lid: w.shape for lid, w in provider.w8.items()}, hints, pins, manifest["fingerprint"], lay)
    key = client.new_group()
    values = wrong = 0
    t_check = 0.0
    kept: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lid, (_m, n) in client.shapes.items():
        r, alpha = nd.add_check_slots(nd.uniform_u32((args.real, n)), CHECKS)
        masks = client.finish(lid, provider.maskgen(lid, client.request(lid, r, key), key.beta_hat), key)
        t0 = time.perf_counter()
        real = nd.require_linearity(masks, alpha)
        t_check += time.perf_counter() - t0
        ref = direct(provider.w8[lid], r)  # the comparison, not part of the protocol
        values += masks.size
        wrong += int(np.count_nonzero(masks != ref))
        kept[lid] = (r[:CHECKS], real[:CHECKS])
    client.seconds["masks: linearity check"] = t_check

    out: dict[str, object] = {
        "pack": manifest.get("model", pack.name), "fingerprint": manifest["fingerprint"], "layer": args.layer,
        "slots_per_group": lay.d, "rank": lay.rank, "rows_per_reply_block": lay.pack,
        "real_slots": args.real, "check_slots": CHECKS,
        "layer_out_rows": rows, "layer_in_features": ins,
        "values_compared": values, "values_wrong": wrong,
        "bit_exact": wrong == 0,
    }
    slots = args.real + CHECKS
    up = sum(lay.upload_bytes(n, slots) for _m, n in client.shapes.values())
    down = sum(lay.reply_bytes(m, slots) for m, _n in client.shapes.values())
    hint = sum(h.nbytes for h in hints.values())
    out["bytes_layer_group"] = {"upload_bodies": up, "reply": down, "reply_key_once_per_group_all_layers":
                                lay.reply_key_bytes, "hint_once_per_model_this_layer": hint}
    per_tok = {
        "upload_bodies_MB": up * layers / args.real / 1e6,
        "reply_MB": down * layers / args.real / 1e6,
        "reply_key_MB": lay.reply_key_bytes / args.real / 1e6,
    }
    out["extrapolated_per_token_position_all_layers"] = per_tok
    out["hint_all_layers_MB"] = hint * layers / 1e6
    prov = {k: round(v, 3) for k, v in provider.seconds.items()}
    cli = {k: round(v, 3) for k, v in client.seconds.items()}
    out["provider_seconds_this_layer_numpy_cpu"] = prov
    out["client_seconds_this_layer_numpy_cpu"] = cli
    p_group = sum(v for k, v in provider.seconds.items() if k.startswith("maskgen"))
    c_group = sum(v for k, v in client.seconds.items() if k.startswith("masks"))
    out["extrapolated_seconds_per_token_position_numpy_cpu"] = {
        "provider": round(p_group * layers / args.real, 3),
        "client": round((c_group * layers + client.seconds["group: keys and reply key"]) / args.real, 3),
    }
    # work counts for the GPU estimate (README): modular multiply-adds of the key switch, MACs of the GEMM
    out["work_per_group_all_layers"] = {
        "gemm_macs_56bit": int(sum(m * n for m, n in client.shapes.values())) * slots * layers,
        "key_switch_modmuls": rows * layers // lay.pack * lay.rank * nd.NR * 4,
        "key_switch_operand_bytes_ntt_form": rows * layers * nd.NU * 14,
    }

    if args.transposed:
        tw = {lid + "^T": np.ascontiguousarray(w.T) for lid, w in provider.w8.items()}
        for lid, w in tw.items():
            norm = float(np.sqrt((w.astype(np.float64) ** 2).sum(axis=1)).max())
            if not lay.noise_ok(norm):
                raise SystemExit(f"{lid}: column norm {norm:.0f} is outside the noise budget")
        tprov = Provider(tw, manifest["fingerprint"], lay)
        thints = tprov.publish_hints()
        tclient = Client({lid: w.shape for lid, w in tw.items()}, thints,
                         {lid: nd.hint_digest(h) for lid, h in thints.items()}, manifest["fingerprint"], lay)
        tkey = tclient.new_group()
        ok = True
        for lid in provider.w8:
            m, n = client.shapes[lid]
            basis, digits = nd.basis_digits(2, m)
            g = tclient.finish(lid + "^T", tprov.maskgen(lid + "^T", tclient.request(lid + "^T", digits, tkey),
                                                         tkey.beta_hat), tkey)
            r, masks = kept[lid]
            ok &= nd.cross_check_digits(digits, g, r, masks)
            ok &= bool(np.array_equal(nd.assemble_basis_products(g),
                                      basis.astype(np.int64) @ provider.w8[lid].astype(np.int64)))
        dslots = 2 * nd.LIMBS
        out["transposed_check_values"] = {
            "basis_vectors": 2, "digit_slots": dslots, "cross_check_and_exact": ok,
            "upload_MB_all_layers": sum(lay.upload_bytes(m, dslots) for m, _n in client.shapes.values()) * layers / 1e6,
            "reply_MB_all_layers": sum(lay.reply_bytes(n, dslots) for _m, n in client.shapes.values()) * layers / 1e6,
            "hint_MB_all_layers": sum(h.nbytes for h in thints.values()) * layers / 1e6,
            "provider_seconds_this_layer_numpy_cpu": {k: round(v, 3) for k, v in tprov.seconds.items()},
            "client_seconds_this_layer_numpy_cpu": {k: round(v, 3) for k, v in tclient.seconds.items()},
        }

    text = json.dumps(out, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    if wrong:
        raise SystemExit("MISMATCH")


if __name__ == "__main__":
    main()
