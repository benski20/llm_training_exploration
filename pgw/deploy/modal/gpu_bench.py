"""One-off GPU benchmarks on Modal (``pgw-gpu-bench``): run a benchmark command in a GPU container.

Used instead of Kaggle when its GPU queue is blocked. Runs ``benchmarks/*.py`` from this checkout in an
image with the native modules built, on a chosen GPU and CPU count, and returns stdout plus any JSON the
command wrote. Nothing is deployed: ``modal run`` starts the app, runs, and stops it (pay per second).

    modal run deploy/modal/gpu_bench.py --gpu T4 --cpus 16 \\
        --cmd "python benchmarks/he_factory_overlap_bench.py --preset qwen2.5-0.5b ... --json /tmp/out.json"

Every call has a hard timeout (``--timeout-min``, default 40) so a hung run cannot burn credit.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
PGW = HERE.parents[1] if modal.is_local() else Path("/opt/pgw-src")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("torch==2.15.0")
    .add_local_dir(PGW / "src", "/opt/pgw-src/src", copy=True, ignore=["**/__pycache__", "**/*.so"])
    .add_local_file(PGW / "pyproject.toml", "/opt/pgw-src/pyproject.toml", copy=True)
    .add_local_file(PGW / "README.md", "/opt/pgw-src/README.md", copy=True)
    .add_local_file(PGW / "deploy/hf-space/constraints.txt", "/opt/pgw-src/constraints.txt", copy=True)
    .run_commands("pip install --no-cache-dir -c /opt/pgw-src/constraints.txt "
                  "'/opt/pgw-src[service,pack,gateway,factory]'")
    .pip_install("pytest")
    .apt_install("curl", "build-essential")
    .add_local_dir(PGW / "rust", "/opt/pgw-src/rust", copy=True, ignore=["target/**", "**/target/**"])
    .run_commands(
        "curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
        "cd /opt/pgw-src && . $HOME/.cargo/env && python rust/tools/build_fast.py --site && "
        "python rust/tools/build_ntt.py --site && rm -rf rust/target $HOME/.cargo/registry",
    )
    .add_local_dir(PGW / "benchmarks", "/opt/pgw-src/benchmarks", ignore=["**/__pycache__", "results/**", "kaggle/**"])
    .add_local_dir(PGW / "tests", "/opt/pgw-src/tests", ignore=["**/__pycache__", "vectors/**", "**/*.bin"])
)
# PGW_MODAL_APP_SUFFIX (e.g. "-pw") keeps concurrent operators' ephemeral apps apart
app = modal.App("pgw-gpu-bench" + os.environ.get("PGW_MODAL_APP_SUFFIX", ""), image=image)


def _run(cmd: str, timeout_min: float) -> dict:
    t = time.time()
    env = {**os.environ, "PYTHONPATH": "/opt/pgw-src/src:/opt/pgw-src", "PGW_OFFLINE": "1"}
    try:
        p = subprocess.run(["bash", "-lc", cmd], cwd="/opt/pgw-src", env=env,  # noqa: S603, S607
                           capture_output=True, text=True, timeout=timeout_min * 60)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        so = exc.stdout
        rc, out, err = -9, so.decode() if isinstance(so, bytes) else (so or ""), "TIMEOUT"
    files = {}
    for tok in shlex.split(cmd):
        if tok.endswith(".json") and Path(tok).is_file():
            files[tok] = json.loads(Path(tok).read_text())
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],  # noqa: S607
                             capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:  # CPU-only targets
        gpu = "none"
    return {"cmd": cmd, "rc": rc, "wall_s": round(time.time() - t, 1), "cpus": os.cpu_count(), "gpu": gpu,
            "stdout_tail": out[-6000:], "stderr_tail": err[-3000:], "json": files}


_KW = dict(memory=32768, timeout=45 * 60, region=os.environ.get("PGW_MODAL_REGION", "us-east") or None)


@app.function(gpu="T4", cpu=4.0, **_KW)
def t4_c4(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


@app.function(gpu="T4", cpu=16.0, **_KW)
def t4_c16(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


# CPU only (gateway-side profiling, e.g. benchmarks/decode_cpu_bench.py with its stub service): no GPU charge.
_KW_CPU = {**_KW, "memory": 8192}


@app.function(cpu=8.0, **_KW_CPU)
def c8(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


@app.function(cpu=16.0, **_KW_CPU)
def c16(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


@app.function(gpu="H100", cpu=16.0, **_KW)
def h100_c16(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


# A short single-GPU check (e.g. provider_scale_bench.py --presets 7b --tp 1): 4 cores, 16 GiB and a 12-minute
# hard container timeout, so a hung run cannot cost more than about $0.90.
@app.function(gpu="H100", cpu=4.0, **{**_KW, "memory": 16384, "timeout": 12 * 60})
def h100_c4(cmd: str, timeout_min: float = 10) -> dict:
    return _run(cmd, timeout_min)


# Provider scaling (benchmarks/provider_scale_bench.py): 1-row trip service time at 7B/32B/72B shapes on 1, 2
# and 4 GPUs (output-row tensor parallel, graph replay vs the persistent worker). 4 x H100: about $16/h of GPU
# plus CPU and memory; a full run is ~10-15 min including the image build (see deploy/modal/README.md).
@app.function(gpu="H100:4", cpu=32.0, **{**_KW, "memory": 65536})
def h100x4_c32(cmd: str, timeout_min: float = 40) -> dict:
    return _run(cmd, timeout_min)


@app.local_entrypoint()
def main(cmd: str, target: str = "t4_c16", timeout_min: float = 40, out: str = "") -> None:
    fn = {"t4_c4": t4_c4, "t4_c16": t4_c16, "h100_c16": h100_c16, "h100_c4": h100_c4, "h100x4_c32": h100x4_c32,
          "c8": c8,
          "c16": c16}[target]
    res = fn.remote(cmd, timeout_min)
    text = json.dumps(res, indent=1)
    if out:
        Path(out).write_text(text)
    print(text[-8000:])
