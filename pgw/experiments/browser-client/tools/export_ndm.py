"""Export the PUBLIC hint files of the no-download-masks experiment (NDM.md). UNREVIEWED DESIGN.

A hint is a deterministic function of the public weights and the public seeds (derived from the pack
fingerprint): anyone with the pack can run this tool and compare the hashes. Nothing here is secret. A page
that holds no weights pins every hint by SHA-256 (the manifest lists the pieces and, per matrix, the hash of
its part) and uses it to decrypt and check the provider's mask replies.

Writes into the assets directory (next to the files of ``export_assets.py``)::

    <fp8>-hint-<name>-<nnn>-<sha12>.bin     name: attn, gate_up, down, head, embed (the matrices W) and
                                            t_attn, t_gate_up, t_down, t_head, t_embed (their transposes, for
                                            the check values)
    ndm.json                                {"fingerprint", "head", "hints", "ndm"}: what is added to a manifest

and, with ``--manifest``, adds the keys ``hints`` and ``ndm`` to that manifest (nothing else in it changes).

Cost: the hint of a matrix needs the same public key-switch operand the provider computes for a mask request,
``out_rows * in_features * 4096`` multiply-adds; all ten files of the 0.5B model take about ten minutes on four
cores.

    cd pgw/rust/pgw-ndm && cargo build --release
    PYTHONPATH=pgw/src PGW_NDM_LIB=.../libpgw_ndm.so python tools/export_ndm.py --pack PACK --out ASSETS \
        [--manifest ASSETS/manifest.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from pgw.hemask import pks
from pgw.service.ndm_provider import CHECK_SLOTS, FORMAT, NU, SLOTS, NdmProvider, PackMatrices, load_lib

SEED_DOMAIN = "pgw/experiments/no-download-masks/v0"
CHECKS = 7
NAMES = ("attn", "gate_up", "down", "head", "embed")


def hint_name(mid: str, head_id: str) -> str:
    """The hint file a matrix belongs to."""
    t, base = ("t_", mid[2:]) if mid.startswith("t/") else ("", mid)
    if base == "embed":
        return t + "embed"
    if base == head_id:
        return t + "head"
    kind = base.split(".", 1)[1]
    return t + ("attn" if kind in ("qkv", "o") else kind)


def noise_margin_bits(w: np.ndarray, slots: int) -> float:
    """Bits between the bound of the reply's decryption error for this matrix (pks-v3's ``noise_terms`` with
    this layout's key-switch rank, at the largest row norm) and the budget. A mask request on a matrix with
    less than one bit is not exact with the stated probability; the export refuses it."""
    worst = 0
    for r0 in range(0, w.shape[0], 4096):
        c = w[r0:r0 + 4096].astype(np.int32)
        worst = max(worst, int((c * c).sum(axis=1).max()))
    par = pks.PKSParams()
    terms = par.noise_terms(math.sqrt(worst))
    terms["key switch sum A~ e / P"] *= ((NU // slots) / pks.RANK) ** 0.5
    return math.log2(par.budget(0.0) / float(sum(terms.values())))


class Pieces:
    """Cuts a byte stream into pieces named by their SHA-256 (as ``export_assets.PieceWriter``)."""

    def __init__(self, out: Path, tag: str, group: str, piece_bytes: int):
        self.out, self.tag, self.group, self.piece_bytes = out, tag, group, piece_bytes
        self.buf = bytearray()
        self.pieces: list[dict[str, object]] = []
        self.total = 0

    def write(self, data: bytes) -> None:
        self.buf += data
        self.total += len(data)
        while len(self.buf) >= self.piece_bytes:
            self._flush(self.piece_bytes)

    def _flush(self, n: int) -> None:
        chunk = bytes(self.buf[:n])
        del self.buf[:n]
        digest = hashlib.sha256(chunk).hexdigest()
        name = f"{self.tag}-hint-{self.group}-{len(self.pieces):03d}-{digest[:12]}.bin"
        (self.out / name).write_bytes(chunk)
        self.pieces.append({"file": name, "bytes": len(chunk), "sha256": digest})

    def close(self) -> dict[str, object]:
        if self.buf:
            self._flush(len(self.buf))
        return {"bytes": self.total, "pieces": self.pieces}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True, help="the assets directory")
    ap.add_argument("--manifest", default=None, help="a manifest of export_assets.py to add 'hints' and 'ndm' to")
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--piece-mb", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated hint names (default: all ten); for tests")
    ap.add_argument("--reuse", action="store_true", help="with --manifest: do not compute; add the keys of an "
                    "earlier run (ndm.json and its hint files in --out, each piece checked against its hash)")
    a = ap.parse_args()

    if a.reuse:
        if not a.manifest:
            raise SystemExit("--reuse needs --manifest")
        old = json.loads((Path(a.out) / "ndm.json").read_text())
        man = json.loads(Path(a.manifest).read_text())
        if man.get("fingerprint") != old["fingerprint"]:
            raise SystemExit("--manifest is of another model")
        for h in old["hints"].values():
            for piece in h["pieces"]:
                if hashlib.sha256((Path(a.out) / piece["file"]).read_bytes()).hexdigest() != piece["sha256"]:
                    raise SystemExit(f"{piece['file']} does not match ndm.json")
        man["hints"], man["ndm"] = old["hints"], old["ndm"]
        Path(a.manifest).write_bytes(json.dumps(man, separators=(",", ":")).encode())
        print(json.dumps({"manifest": a.manifest, "hint_MB": {n: round(v["bytes"] / 1e6, 2) for n, v in old["hints"].items()}}))
        return

    lib = load_lib()
    mats = PackMatrices(a.pack)
    prov = NdmProvider(lib, mats, d=a.slots, threads=a.threads, cache_bytes=0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = mats.fingerprint[:8]
    names = [n for n in (*NAMES, *("t_" + n for n in NAMES))]
    only = [s for s in a.only.split(",") if s]
    if any(s not in names for s in only):
        raise SystemExit(f"--only: names are {', '.join(names)}")
    todo = only or names
    for n in todo:
        for old in out.glob(f"{tag}-hint-{n}-*.bin"):
            old.unlink()

    side = out / "ndm.json"
    prev = json.loads(side.read_text()) if side.exists() and only else {}
    hints: dict[str, object] = dict(prev.get("hints", {})) if prev.get("fingerprint") == mats.fingerprint else {}
    matrices: dict[str, dict[str, object]] = dict(prev.get("ndm", {}).get("matrices", {})) if hints else {}
    writers = {n: Pieces(out, tag, n, a.piece_mb << 20) for n in todo}
    seconds: dict[str, float] = {}
    margin: dict[str, float] = {}
    for mid in mats.ids():
        name = hint_name(mid, mats.head_id)
        if name not in writers:
            continue
        m, n, m_pad, n_pad = prov.pads(mid)
        bits = noise_margin_bits(mats.get(mid), a.slots)
        if bits < 1.0:
            raise SystemExit(f"{mid}: the rows are too large for an exact mask request ({bits:.2f} bits of margin)")
        margin[name] = min(margin.get(name, 99.0), bits)
        t0 = time.perf_counter()
        h = prov.hint(mid)
        seconds[name] = seconds.get(name, 0.0) + time.perf_counter() - t0
        assert len(h) == m_pad * 6 * a.slots
        matrices[mid] = {"hint": name, "off": writers[name].total, "bytes": len(h),
                         "sha256": hashlib.sha256(h).hexdigest(), "m": m, "n": n, "m_pad": m_pad, "n_pad": n_pad}
        writers[name].write(h)
    for n, w in writers.items():
        hints[n] = w.close()

    head_w = mats.pack.load_linear(mats.pack.head_id)
    from pgw.modelpack.loader import row_norm_sq_max

    head = {"linear": mats.head_id, "fingerprint": str(mats.pack.fingerprint),
            "wnorm": math.sqrt(float(row_norm_sq_max(head_w.w8.contiguous())))}
    ndm = {"format": FORMAT, "slots": a.slots, "check_slots": CHECK_SLOTS, "checks": CHECKS,
           "group_rows": a.slots - CHECK_SLOTS, "seed_domain": SEED_DOMAIN,
           "embed": {"tokens_per_column": mats.per_col, "m": mats.shapes["embed"][0], "n": mats.shapes["embed"][1]},
           "matrices": matrices}
    side.write_text(json.dumps({"fingerprint": mats.fingerprint, "head": head, "hints": hints, "ndm": ndm},
                               separators=(",", ":")))
    if a.manifest:
        mp = Path(a.manifest)
        man = json.loads(mp.read_text())
        if man.get("fingerprint") != mats.fingerprint:
            raise SystemExit("--manifest is of another model")
        man["hints"], man["ndm"] = hints, ndm
        mp.write_bytes(json.dumps(man, separators=(",", ":")).encode())
    fwd = sum(int(hints[n]["bytes"]) for n in NAMES if n in hints)  # type: ignore[call-overload]
    tr = sum(int(hints["t_" + n]["bytes"]) for n in NAMES if "t_" + n in hints)  # type: ignore[call-overload]
    print(json.dumps({
        "out": str(out), "fingerprint": mats.fingerprint, "slots": a.slots, "threads": prov.threads,
        "cpus": os.cpu_count(),
        "hint_MB": {n: round(int(v["bytes"]) / 1e6, 2) for n, v in hints.items()},  # type: ignore[index]
        "mask_hints_MB": round(fwd / 1e6, 1), "check_value_hints_MB": round(tr / 1e6, 1),
        "thin_hint_download_MB": round((fwd + tr) / 1e6, 1),
        "seconds": {n: round(s, 1) for n, s in seconds.items()}, "matrices": len(matrices),
        "noise_margin_bits_min": {n: round(b, 2) for n, b in margin.items()},
    }, indent=1))


if __name__ == "__main__":
    main()
