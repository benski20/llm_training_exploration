"""The page's final RMSNorm against torch on THIS machine, bit for bit.

The native reference leaves the final norm before the LM head to torch (`pgw.engine.model.rms_norm`), whose
float32 sum order is torch's, not ours. The core emulates it (`core/src/float.rs`, `torch_rms_norm_row`) with a
number of lanes (`?torchvec=` of the page, default 8). This writes random rows of several lengths (the hidden
sizes of 0.5B and 7B, small ones, with and without a remainder of the lane count), torch's result for each,
and runs the core's test on them. Run it on the machine that makes a reference before trusting a logits hash,
and after a torch upgrade.

    PYTHONPATH=pgw/src python tools/check_final_norm.py [--lanes 8] [--work /dev/shm/bc]
    exit code 0 only if every row has torch's bits.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import torch

from pgw.engine.model import rms_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, default=8)
    ap.add_argument("--work", default="/dev/shm/bc")
    ap.add_argument("--rows", type=int, default=40, help="rows per length")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    path = work / "final-norm-rows.bin"
    rng = np.random.default_rng(3)
    with path.open("wb") as out:
        for n in (8, 20, 100, 256, 328, 896, 1004, 1536, 2048, 3584, 4096, 8192):
            for t in range(a.rows):
                h = np.zeros((3, n), dtype=np.float32)  # the last row of a pass, as the engine takes it
                h[-1] = rng.normal(0, 3, n).astype(np.float32)
                if t % 4 == 0:  # one very large component, as real residual streams have
                    h[-1, int(rng.integers(n))] *= 300
                w = rng.uniform(0.5, 1.5, n).astype(np.float32)
                y = rms_norm(torch.from_numpy(h)[-1:], torch.from_numpy(w), 1e-6).to(torch.float32).numpy()[0]
                out.write(np.array([n], dtype="<u4").tobytes() + h[-1].tobytes() + w.tobytes() + y.tobytes())
    core = Path(__file__).resolve().parent.parent / "core"
    env = dict(os.environ, PGW_NORM_VECTORS=str(path), PGW_NORM_LANES=str(a.lanes),
               CARGO_TARGET_DIR=os.environ.get("CARGO_TARGET_DIR", str(work / "target")))
    print(f"torch {torch.__version__}, {torch.backends.cpu.get_cpu_capability()}, {a.lanes} lanes")
    rc = subprocess.run(["cargo", "test", "--release", "final_norm_equals_torch", "--", "--nocapture"], cwd=core, env=env).returncode
    path.unlink()
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
