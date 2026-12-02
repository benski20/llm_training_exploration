#!/usr/bin/env python3
"""RunPod measurement sessions driven only through RunPod's API and its HTTPS pod proxy (deploy/runpod/RUNBOOK.md).

A session is one GPU pod and, where the measurement needs the network, one CPU client pod in the same data center.
Both start from public base images (no registry of our own) with ``pod_job.py`` as their boot; this script uploads
the code bundle (``pgw/`` as tracked by git, SHA-256 pinned in the pods' environment), the pods set themselves up
(``job_setup.sh``) and run their steps (``jobs.py pod``), and this script polls their status and fetches the results
through ``https://<pod id>-8888.proxy.runpod.net`` (token-gated). Nothing here needs SSH or a raw TCP connection
from the session to a pod.

Session side::

    export RUNPOD_API_KEY=...     # or a placeholder when a proxy injects the real key; never printed
    python deploy/runpod/jobs.py check-key                 # read-only: balance, spend, pods, prices
    python deploy/runpod/jobs.py plan                      # the sessions, their minutes and $ (no API call)
    python deploy/runpod/jobs.py launch perf --dc US-KS-2 --max-usd 9 --dry-run
    python deploy/runpod/jobs.py launch perf --dc US-KS-2 --max-usd 9
    python deploy/runpod/jobs.py status [perf]            # pods, cost so far, each pod's step
    python deploy/runpod/jobs.py log perf gpu              # the pod's log tail
    python deploy/runpod/jobs.py fetch perf                # results -> benchmarks/results/runpod/<date>-perf/
    python deploy/runpod/jobs.py wait colo7b --terminate   # poll until the jobs are over, fetch, terminate, check
    python deploy/runpod/jobs.py stop perf --terminate     # or: stop --all --terminate
    python deploy/runpod/jobs.py teardown-check            # exit 1 if any pod still runs

Cost guards (on top of RunPod's own spend limit): ``--max-usd`` per session (estimate for the TTL + watchdog grace,
refused above), ``--budget-usd`` over every session recorded in the state file (default 60), Secure Cloud only, a
TTL that the pods enforce themselves (``pod_job.py``), and a detached watchdog here (``launch.py --watchdog``).

Pod side (inside a job pod, started by ``pod_job.py``): ``python deploy/runpod/jobs.py pod`` runs the steps of
``PGW_JOB_PLAN`` for ``PGW_JOB_ROLE`` and writes everything under ``PGW_JOB_RESULTS``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PGW = HERE.parents[1]
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  (stdlib only at import time)
import pod_boot  # noqa: E402
from runpod_api import RunPodAPI, RunPodError  # noqa: E402

STATE_FILE = launch.STATE_DIR / "jobs.json"
#: Public base images, pinned by digest: the provider Dockerfiles' bases (CUDA 13.2 / Python 3.12).
GPU_IMAGE = ("nvidia/cuda:13.2.1-base-ubuntu24.04@sha256:"
             "7be56e69d8ae7c3648b8fca009fa35980ecd9c6eefaafbff3ee8c224e0043eb5")
CPU_IMAGE = "python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df"
#: The pod's start command: Python from the base image (installed on the CUDA base), then pod_job.py from the env.
BOOT_CMD = ("command -v python3 >/dev/null || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install "
            "-y -qq --no-install-recommends python3 ca-certificates >/dev/null); exec python3 -c \"import base64,os,"
            "zlib;exec(compile(zlib.decompress(base64.b64decode(os.environ[\\\"PGW_JOB_BOOT\\\"])),\\\"pod_job\\\","
            "\\\"exec\\\"))\"")
CONTROL_PORT = 8888
#: The GPU pod's port of the ``netprobe`` step (net_probe.py: plain TCP, nonce-gated, random bytes only).
NETPROBE_PORT = 8445
#: torch 2.15.0+cu132 needs a CUDA 13 driver on the host.
CUDA_VERSIONS = ["13.0", "13.1", "13.2"]
H100 = "NVIDIA H100 80GB HBM3"
H200 = "NVIDIA H200"
MODELS_SHORT = {"7b": "qwen2.5-7b", "32b": "qwen2.5-32b", "72b": "qwen2.5-72b"}

#: The sessions of the runbook, in priority order. ``minutes``: the planned wall time of the steps; the TTL adds
#: ``SETUP_MIN`` (pod start + job_setup.sh) and a margin. ``client_vcpus`` 0: no client pod.
#: The client CPU switches of the 2026-11-26 rounds (several-answer trips, sampling: on in the SDK's NATIVE_ENV by
#: setdefault, so an explicit 0 wins): the ``native_off`` rerun of ``conc_16`` measures what they bought.
CLIENT_ROUNDS_OFF = {"PGW_SYNC_MULTI": "0", "PGW_TRIP_NATIVE_MULTI": "0", "PGW_DECODE_NATIVE_MULTI": "0",
                     "PGW_TRIP_LEASE_AHEAD": "0", "PGW_SAMPLE_THREADS": "0", "PGW_NATIVE_MULTINOMIAL": "0"}
#: The client mask cost switches of round 3 (each restores the previous path): ``factory_e2e`` runs on and off.
MASK_ROUND3_OFF = {"PGW_FAST_CHACHA512": "0", "PGW_FACTORY_R_REUSE": "0", "PGW_PKS_WIRE_FUSED": "0",
                   "PGW_PKS_OUT_REUSE": "0"}
#: ``factory_e2e``: one-core client mask CPU per slot at real shapes (benchmarks/pks_factory_e2e.py) on the client pod
#: while the GPU pod packs and loads its model (the client is idle then): (model, slots, switches).
FACTORY_E2E_RUNS = [(m, 1024, "on") for m in ("7b", "32b", "72b")] + [(m, 1024, "off") for m in ("7b", "32b", "72b")] \
    + [(m, 256, "on") for m in ("32b", "72b")]  # 256: one group per request (the 8 GB default stock at 32B / 72B)

SESSIONS: dict[str, dict[str, Any]] = {
    "perf": {
        "what": "provider_perf_session on one H100 (memory, device time, GEMV table, local lane, maskgen incl. pks-v3 "
                "device path + fused kernels + wire forms + per-stage times for memplan) and lane_nic over the real "
                "NIC to a same-DC CPU pod",
        "gpu": H100, "gpu_count": 1, "client_vcpus": 16, "volume_gb": 20, "client_disk_gb": 30, "minutes": 110,
        "steps": [{"kind": "perf", "phases": "env,memory,device_time,gemv_table,lane_local,maskgen,pks_stages",
                   "models": "qwen2.5-7b,qwen2.5-32b,qwen2.5-72b", "budget_min": 88},
                  {"kind": "lane_nic", "presets": "7b,72b", "nic_minutes": 8}]},
    "sdk7b": {
        "what": "the client library end to end at 7B from a same-DC CPU pod: setup, TTFT, tok/s, trips/token, client "
                "CPU with speculation off / lookup / draft_head (the shipped head), N = 1 / 4 / 16 concurrent "
                "streams, the prefix cache off / on, N = 16 with the client CPU rounds off; client mask CPU per slot "
                "at 7B / 32B / 72B shapes while the provider packs",
        "gpu": H100, "gpu_count": 1, "client_vcpus": 32, "volume_gb": 40, "client_disk_gb": 70, "minutes": 105,
        "steps": [{"kind": "factory_e2e"},
                  {"kind": "sdk", "model": "qwen2.5-7b-instruct", "spec": "off,lookup,draft_head", "conc": "1,4,16",
                   "tokens": 128, "mask_store_gb": 24, "stages": "setup,spec,conc,prefix",
                   "reruns": [{"name": "native_off", "stages": "conc", "conc": "16", "env": CLIENT_ROUNDS_OFF}]}]},
    "sdk32b": {
        "what": "32B on one H100: provider memory / device time / maskgen at 32B, then the client library end to end "
                "at 32B (measurement-only preview of the pinned model; spec off / lookup, N = 1 / 4)",
        "gpu": H100, "gpu_count": 1, "client_vcpus": 32, "volume_gb": 80, "client_disk_gb": 140, "minutes": 140,
        "steps": [{"kind": "perf", "phases": "env,memory,device_time,maskgen", "models": "qwen2.5-32b",
                   "budget_min": 35},
                  {"kind": "factory_e2e"},
                  {"kind": "sdk", "model": "qwen2.5-32b-instruct", "spec": "off,lookup", "conc": "1,4",
                   "tokens": 64, "mask_store_gb": 60}]},
    "72b": {
        "what": "72B on two H100s: memory at TP 1 and per-trip device time at TP 1 and 2, maskgen at 72B "
                "(H200 alternative: --gpu 'NVIDIA H200' --gpu-count 1, TP 1 only)",
        "gpu": H100, "gpu_count": 2, "client_vcpus": 0, "volume_gb": 20, "client_disk_gb": 0, "minutes": 70,
        "steps": [{"kind": "perf", "phases": "env,memory,device_time,maskgen", "models": "qwen2.5-72b",
                   "budget_min": 60}]},
}
#: ``l40s``: the production deployment check on a 48 GB card (7B fits; from a client outside the data center an
#: H100 is no faster, the RTT dominates): the provider with the developer console on; client pods, one at a time, in
#: the provider's data center and in a nearby region (``--clients``) run the endpoint probe (health, models, console
#: page, line check) and the client library at 7B over the public address, TLS pinned to the provider CA.
SESSIONS["l40s"] = {
    "what": "production check on one L40S: provider + console; client pods (same DC, then a nearby region) run "
            "the endpoint probe (health, models, console page, line check) and the client library at 7B "
            "(setup, TTFT, tok/s, N = 1 / 4, speculation off)",
    "gpu": "NVIDIA L40S", "gpu_count": 1, "client_vcpus": 8, "volume_gb": 40, "client_disk_gb": 40, "minutes": 60,
    "clients": [{"name": "same-dc", "dc": None, "tokens": 128}, {"name": "near", "dc": "US-GA-2", "tokens": 64}],
    # the default 7B (the variant qwen2.5-7b-instruct-fast: 50 instead of 57 trips per pass, slightly different
    # answers): the provider serves it from the 7B pack plus its tables (pod_boot.VARIANTS) and the exact
    # qwen2.5-7b-instruct alongside (the bench key may use both)
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct-fast", "spec": "off", "conc": "1,4", "tokens": 128,
               "mask_store_gb": 6, "stages": "setup,conc", "client_budget_min": 45,
               "service_env": {"PGW_PLATFORM_ENABLED": "1"}}]}
#: ``wan`` (docs/sdk/wan.md): one GPU provider, client pods in other data centres at increasing distance, measured one
#: client at a time (turns handed out by the GPU pod, nearest first, so the low-RTT end is measured even if the TTL
#: runs short and no client's maskgen or trips disturb another's). ``clients``: name, data centre (``None`` = the GPU
#: pod's own), per-client token count (fewer far away: a 7B token costs ~113 RTTs). Override with ``--clients``.
WAN_CLIENTS = [{"name": "same-dc", "dc": None, "tokens": 64}, {"name": "near", "dc": "US-TX-3", "tokens": 48},
               {"name": "mid", "dc": "US-GA-2", "tokens": 32}, {"name": "far", "dc": "EU-RO-1", "tokens": 16}]
SESSIONS["wan"] = {
    "what": "WAN: GPU provider in one DC (default US-KS-2), CPU clients in the same DC and in DCs at increasing "
            "distance, one at a time: TCP/TLS RTT, lane trip p50 over the real path (stub + GPU listener, 7B / 32B "
            "widths, 1 connection), then the client library at 0.5B and 7B (spec off / draft_head): setup, TTFT, "
            "tok/s, trips per token, ms per trip vs RTT",
    "gpu": H100, "gpu_count": 1, "client_vcpus": 16, "volume_gb": 40, "client_disk_gb": 50, "minutes": 150,
    "clients": WAN_CLIENTS,
    "steps": [{"kind": "lane_nic", "presets": "7b,32b", "nic_minutes": 10, "conc": "1", "budget_s": 120},
              {"kind": "sdk", "model": "qwen2.5-0.5b-instruct", "spec": "off", "conc": "1", "tokens": 64,
               "mask_store_gb": 8, "stages": "setup,spec", "runs": 2, "mask_scheme": "plain"},
              {"kind": "sdk", "model": "qwen2.5-7b-instruct", "spec": "off,draft_head", "conc": "1", "tokens": 64,
               "mask_store_gb": 16, "stages": "setup,spec", "runs": 2, "mask_scheme": "plain"}]}
#: ``combined``: tonight's one live test of everything together: the provider (A40) with the developer platform and
#: a sign-in token, a laptop-class client (4 vCPU / 8 GB) in a nearby region: endpoint probe + RTT, the client
#: library at the default 7B (setup with the shipped spectral-norm tables and laptop-light masks, then speculation
#: off / draft / tree, then concurrency 1 and 4), then PGW Chat in a headless browser on the same key and cache.
SESSIONS["combined"] = {
    "what": "combined live test: provider + platform token; laptop-class client: endpoints, SDK setup, speculation "
            "off/draft/tree, concurrency 1/4, PGW Chat in a headless browser",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 4, "volume_gb": 40, "client_disk_gb": 40, "minutes": 75,
    "clients": [{"name": "near", "dc": "EU-NL-1", "tokens": 64}],
    # spec_rows 6: 5 drafted tokens per pass (measured on Kaggle: 4.8 tokens/pass on GSM8K, 3.4 on chat at 7B)
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct-fast", "spec": "off,draft,tree", "spec_rows": 6,
               "conc": "1,4",
               "tokens": 64, "mask_store_gb": 6, "stages": "setup,spec,conc", "client_budget_min": 55,
               "chat_check": True, "operator_orgs": ["pilot"],
               "service_env": {"PGW_PLATFORM_ENABLED": "1"}}]}
#: ``maskbox``: onboarding for real with a customer mask box (2026-11-30): a laptop-class client signs up through a
#: link in a browser, makes two keys (its own and the box's), pairs with a CPU-only mask box (encrypted pks-v3 masks,
#: the provider's GPU on ciphertexts), then measures SDK setup, decode speed (speculation off vs the box default) and
#: PGW Chat. The laptop makes no masks.
SESSIONS["maskbox"] = {
    "what": "onboarding for real: sign-up link, customer CPU mask box, laptop-class client, decode speed, PGW Chat",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 4, "volume_gb": 40, "client_disk_gb": 40, "minutes": 105,
    "clients": [{"name": "laptop", "dc": "EU-NL-1", "tokens": 64},
                {"name": "box", "dc": "EU-RO-1", "vcpus": 16, "disk_gb": 60, "tcp_ports": [8470]}],
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct-fast", "spec": "off,draft", "spec_rows": 4,
               "conc": "1", "tokens": 64, "mask_store_gb": 5, "stages": "setup,spec,conc", "client_budget_min": 85,
               "chat_check": True, "signup": True, "box_client": "box", "box_stock_slots": 128,
               "box_segment_slots": 256, "service_env": {"PGW_PLATFORM_ENABLED": "1"},
               # the same laptop with no box, on the standard model (masks about 30x cheaper than the fast
               # model's): does a 4-core laptop make its own masks fast enough? A small stock first, so decode
               # runs on what the laptop makes while it decodes.
               "reruns": [{"name": "laptop-only-standard", "model": "qwen2.5-7b-instruct", "no_box": True,
                           "stages": "setup,spec,conc", "conc": "1",
                           "args": ["--max-fill-slots", "128", "--runs", "2", "--mask-store-gb", "4"]}]}]}
#: ``laptop``: the 4-core laptop alone on the standard 7B (no mask box: it makes its own pks-v3 masks, about 30x
#: cheaper per slot than the fast model's), speculation on (draft), then PGW Chat in a headless browser.
SESSIONS["laptop"] = {
    "what": "laptop alone on the standard 7B: own masks, speculation draft, PGW Chat",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 4, "volume_gb": 40, "client_disk_gb": 40, "minutes": 60,
    "clients": [{"name": "laptop", "dc": "EU-NL-1", "tokens": 64}],
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct", "spec": "draft", "spec_rows": 4, "conc": "1",
               "tokens": 64, "runs": 2, "mask_store_gb": 8, "stages": "setup,spec", "client_budget_min": 50,
               # a small stock first: decode then runs on the masks the laptop makes while it decodes
               "bench_args": ["--max-fill-slots", "300", "--fill-timeout", "900"], "chat_check": True}]}
#: ``live``: a provider for clients to use (no measurement): the default 7B with the developer platform on, one
#: sign-in token per ``operator_orgs`` entry in the fetched ``operator.json``, serving until the TTL (``--ttl-min``).
SESSIONS["live"] = {
    "what": "a live provider with the developer platform for client onboarding (fetch operator.json for the link "
            "and sign-in tokens); serves until the TTL",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 0, "volume_gb": 40, "minutes": 120,
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct-fast", "operator_orgs": ["pilot"], "hold": True,
               "service_env": {"PGW_PLATFORM_ENABLED": "1"}}]}
#: ``sigmas``: the precomputed spectral-norm tables the client library ships (pgw.modelpack.sigmas) for the default
#: 7B and its fast variant: pack, rebuild the variant, derive the gateway's fused weights with the SVDs on the GPU.
SESSIONS["sigmas"] = {
    "what": "spectral-norm tables of qwen2.5-7b-instruct and its fast variant (GPU pod only, no client)",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 0, "volume_gb": 40, "minutes": 45,
    "steps": [{"kind": "sigmas", "model": "qwen2.5-7b-instruct-fast"}]}
#: ``colo7b`` (2026-12-01): the decode rate of the cryptographic mode at 7B with the customer's process in the
#: provider's data centre. One GPU (A40; ``--gpu "NVIDIA L40S"``), one 16-vCPU client pod in the SAME data centre,
#: the standard schedule (113 round trips per token) with plain local masks and a prefilled stock. The client
#: reaches the provider at the GPU pod's public IP and RunPod's mapped TCP ports (service 8443, lane 8444: TLS,
#: pinned to the provider CA), never through the HTTPS proxy, which carries only this tool's control and peer
#: channel; the client measures that path's round-trip time first (TLS keep-alive and raw TCP connect; with
#: ``--global-network`` also RunPod's private pod-to-pod address, for comparison). Then: speculation off, the
#: shipped draft head, and the draft model at 2 / 3 / 4 rows per pass, 3 measured runs each on two prompts, with a
#: token's wall time split into provider device, provider queue, lane and client, the mask stock before and after
#: and the tokens per pass. Reruns on the same cache and stock isolate two client-side suspects: the mask factory
#: competing for the cores (2 factory threads instead of 15) and the reply wait (a longer spin). Wall time under
#: 60 minutes (``--ttl-min 60``); ``jobs.py wait colo7b --terminate`` fetches the results and removes the pods.
COLO_SPEC = "off,draft_head,draft:2,draft:3,draft:4"
SESSIONS["colo7b"] = {
    "what": "decode tokens/s at 7B, client in the provider's data centre over the direct path: RTT, speculation off "
            "/ draft_head / draft at 2-4 rows, per-token time split, mask stock, tokens per pass",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 16, "volume_gb": 40, "client_disk_gb": 60, "minutes": 35,
    "steps": [{"kind": "sdk", "model": "qwen2.5-7b-instruct", "spec": COLO_SPEC, "conc": "1", "tokens": 64,
               "runs": 3, "mask_store_gb": 20, "stages": "setup,spec", "mask_scheme": "plain",
               "bench_args": ["--max-fill-slots", "2400", "--fill-timeout", "420"],
               "reruns": [{"name": "factory2", "stages": "spec", "spec": "off,draft:3", "conc": "1",
                           "args": ["--mask-threads", "2"]},
                          {"name": "spin2ms", "stages": "spec", "spec": "off", "conc": "1",
                           "env": {"PGW_LANE_SPIN_AUTO_US": "2000"}}]}]}
#: ``colo7bfast`` (the second run of 2026-12-01): what the first run could not tell, then the fused schedule.
#: ``netprobe``: the pod-to-pod path alone (bulk Gbit/s each way, request / reply exchanges of 7B trip sizes on
#: plain TCP). Then the standard 7B again on one prompt with the provider polling its lane socket for the next
#: request (``PGW_SERVICE_LANE_READ_SPIN_US``: no scheduler wake-up per trip on the provider), and the variant
#: qwen2.5-7b-instruct-fast (57 round trips per token; its masks are the encrypted pks-v3 ones, about 1 s of one
#: core per slot, so a small stock and short answers; ``draft_head`` does not apply to it).
COLO_SERVICE_ENV = {"PGW_SERVICE_LANE_READ_SPIN_US": "500"}
SESSIONS["colo7bfast"] = {
    "what": "same-DC 7B, second pass: the path alone (netprobe), the standard schedule with the provider's read "
            "spin, then the fused variant (57 trips per token, pks-v3 masks)",
    "gpu": "NVIDIA A40", "gpu_count": 1, "client_vcpus": 16, "volume_gb": 40, "client_disk_gb": 60, "minutes": 35,
    "steps": [{"kind": "netprobe"},
              {"kind": "sdk", "model": "qwen2.5-7b-instruct", "spec": "off,draft:2,draft:3", "conc": "1",
               "tokens": 64, "runs": 3, "mask_store_gb": 8, "stages": "setup,spec", "mask_scheme": "plain",
               "service_env": COLO_SERVICE_ENV,
               "bench_args": ["--max-fill-slots", "1000", "--fill-timeout", "300", "--prompts", "chat"]},
              {"kind": "sdk", "model": "qwen2.5-7b-instruct-fast", "spec": "off,draft:2", "conc": "1",
               "tokens": 32, "runs": 3, "mask_store_gb": 8, "stages": "setup,spec",
               "service_env": COLO_SERVICE_ENV,
               "bench_args": ["--max-fill-slots", "420", "--fill-timeout", "600", "--prompts", "chat"],
               # the provider of a variant serves its base model on the same key: the standard schedule on the same
               # pods afterwards, if the TTL leaves 10 minutes (the only standard numbers of a run with --steps 2)
               "reruns": [{"name": "standard", "model": "qwen2.5-7b-instruct", "stages": "setup,spec",
                           "spec": "off", "conc": "1",
                           "args": ["--mask-scheme", "plain", "--tokens", "64", "--max-fill-slots", "600"]}]}]}
SETUP_MIN = 15
MARGIN_MIN = 10


def session_clients(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """The client pods of a session: ``cfg["clients"]`` (multi-DC sessions) or one unnamed client."""
    if not cfg.get("client_vcpus"):
        return []
    return list(cfg.get("clients") or [{"name": "", "dc": None}])


def parse_clients(spec: str) -> list[dict[str, Any]]:
    """``--clients same-dc=,near=US-TX-3:48,far=EU-RO-1:16``: name=DC[:tokens] (empty DC = the GPU pod's)."""
    out = []
    for item in [x for x in spec.split(",") if x]:
        name, _, rest = item.partition("=")
        dc, _, tok = rest.partition(":")
        if not name or not name.replace("-", "").isalnum() or len(name) > 24:
            raise SystemExit(f"--clients: bad name {name!r}")
        out.append({"name": name, "dc": dc or None, "tokens": int(tok) if tok else 32})
    if not out:
        raise SystemExit("--clients: no client")
    return out


# ============================================================================================ session side
def load_state() -> dict[str, Any]:
    try:
        return dict(json.loads(STATE_FILE.read_text()))
    except (OSError, ValueError):
        return {"sessions": {}}


def save_state(st: dict[str, Any]) -> None:
    launch.STATE_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = STATE_FILE.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE_FILE)


def boot_payload() -> str:
    return base64.b64encode(zlib.compress((HERE / "pod_job.py").read_bytes(), 9)).decode()


def build_bundle(out: Path, extras: list[Path]) -> tuple[Path, str]:
    """``pgw/`` as git sees it (tracked and new files, working-tree content; ignored files such as built ``.so``,
    ``target/`` and caches left out), plus ``extras/<name>`` files: (path, sha256)."""
    files = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
                           cwd=PGW, check=True, capture_output=True).stdout
    names = sorted(n for n in files.decode().split("\0") if n)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for n in names:
            p = PGW / n
            if p.is_file() and not p.is_symlink():
                tf.add(p, arcname=n, recursive=False)
        for e in extras:
            tf.add(e, arcname=f"extras/{e.name}", recursive=False)
    data = buf.getvalue()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return out, hashlib.sha256(data).hexdigest()


def session_minutes(name: str, cfg: dict[str, Any]) -> float:
    return float(cfg["minutes"]) + SETUP_MIN + MARGIN_MIN


def session_estimate(cfg: dict[str, Any], ttl_min: float, gpu_price_h: float,
                     cpu_pod_price_h: float | None = None) -> dict[str, float]:
    """USD at the full TTL + watchdog grace: the GPU pod and every client pod (``cpu_pod_price_h`` per client pod;
    default the table's per-vCPU price)."""
    gpu = launch.estimate(gpu_price_h, "", ttl_min, volume_gb=cfg["volume_gb"], network_volume=False)
    cpu_usd = 0.0
    if cfg["client_vcpus"]:
        per_pod = cpu_pod_price_h if cpu_pod_price_h is not None else launch.CPU_VCPU_PRICE_H * cfg["client_vcpus"]
        cpu = launch.estimate(per_pod, "", ttl_min,
                              volume_gb=cfg["client_disk_gb"], network_volume=False)
        cpu_usd = cpu.total_usd * len(session_clients(cfg))
    return {"gpu_usd": round(gpu.total_usd, 2), "cpu_usd": round(cpu_usd, 2),
            "total_usd": round(gpu.total_usd + cpu_usd, 2), "hours": round(gpu.hours, 2)}


def table_price(gpu: str, count: int) -> float:
    p = {**{k: v[0] for k, v in launch.GPU_PRICE_H.items()}, H200: 3.99}.get(gpu)
    if p is None:
        raise SystemExit(f"no table price for {gpu!r}: pass --price-per-hour")
    return p * count


def cmd_plan(args: argparse.Namespace) -> int:
    total = 0.0
    print("| # | session | GPU | client | wall (min) | TTL (min) | est. $ (table, Secure) | feeds |")
    print("|---|---|---|---|---|---|---|---|")
    for i, (name, cfg) in enumerate(SESSIONS.items(), 1):
        ttl = session_minutes(name, cfg)
        est = session_estimate(cfg, ttl, table_price(cfg["gpu"], cfg["gpu_count"]))
        total += est["total_usd"]
        n = len(session_clients(cfg))
        client = ((f"{n} x " if n > 1 else "") + f"{cfg['client_vcpus']} vCPU") if cfg["client_vcpus"] else "-"
        print(f"| {i} | {name} | {cfg['gpu_count']} x {cfg['gpu']} | {client} | {cfg['minutes']} | {ttl:.0f} | "
              f"{est['total_usd']:.2f} | {cfg['what'][:60]}... |")
    print(f"\ntotal (all sessions at their full TTL): ${total:.2f}; default --budget-usd 60")
    return 0


def gpu_spec(name: str, cfg: dict[str, Any], *, dc: str, stop_at: float, env: dict[str, str]) -> dict[str, Any]:
    return {**({"globalNetworking": True} if cfg.get("global_network") else {}),
            "name": f"pgw-job-{name}-gpu", "imageName": GPU_IMAGE, "computeType": "GPU", "gpuTypeIds": [cfg["gpu"]],
            "gpuCount": cfg["gpu_count"], "cloudType": "SECURE", "dataCenterIds": [dc],
            "containerDiskInGb": 60, "volumeInGb": cfg["volume_gb"], "volumeMountPath": "/workspace",
            "ports": [f"{CONTROL_PORT}/http", f"{pod_boot.SERVICE_PORT}/tcp", f"{pod_boot.LANE_PORT}/tcp",
                      *([f"{NETPROBE_PORT}/tcp"] if any(s["kind"] == "netprobe" for s in cfg["steps"]) else []),
                      # the platform's listener for browsers (no client-certificate request; pod_boot.WEB_PORT)
                      *([f"{pod_boot.WEB_PORT}/tcp"] if any(
                          (s.get("service_env") or {}).get("PGW_PLATFORM_ENABLED") for s in cfg["steps"]) else [])],
            "supportPublicIp": True, "dockerStartCmd": ["bash", "-c", BOOT_CMD], "interruptible": False,
            "allowedCudaVersions": CUDA_VERSIONS, "env": {**env, "PGW_JOB_STOP_AT": str(int(stop_at))}}


def cpu_spec(name: str, cfg: dict[str, Any], *, dc: str, stop_at: float, env: dict[str, str],
             flavor: str, client: str = "") -> dict[str, Any]:
    cl = next((c for c in cfg.get("clients") or [] if c["name"] == client), {})  # per-client size, disk, ports
    return {**({"globalNetworking": True} if cfg.get("global_network") else {}),
            "name": f"pgw-job-{name}-cpu" + (f"-{client}" if client else ""), "imageName": CPU_IMAGE,
            "computeType": "CPU", "cpuFlavorIds": [flavor],
            "vcpuCount": int(cl.get("vcpus") or cfg["client_vcpus"]), "dataCenterIds": [dc],
            "containerDiskInGb": int(cl.get("disk_gb") or cfg["client_disk_gb"]),
            "ports": [f"{CONTROL_PORT}/http", *[f"{p}/tcp" for p in cl.get("tcp_ports", [])]], "supportPublicIp": True,
            "dockerStartCmd": ["bash", "-c", BOOT_CMD], "env": {**env, "PGW_JOB_STOP_AT": str(int(stop_at))}}


def create_pod(api: Any, spec: dict[str, Any], *, terminate_after: float) -> tuple[dict[str, Any], bool]:
    """``api.create_pod``; a pod asked onto RunPod's global network (``--global-network``: only some data centres
    have it) and refused is created without it (nothing exists after a refusal): ``(pod, on the global network)``."""
    if not spec.get("globalNetworking"):
        return api.create_pod(spec, terminate_after=terminate_after), False
    try:
        return api.create_pod(spec, terminate_after=terminate_after), True
    except RunPodError as exc:
        print(f"  {spec['name']}: refused with global networking ({str(exc)[:200]}); creating it without",
              file=sys.stderr)
        plain = {k: v for k, v in spec.items() if k != "globalNetworking"}
        return api.create_pod(plain, terminate_after=terminate_after), False


def client_env(cfg: dict[str, Any], cl: dict[str, Any]) -> dict[str, str]:
    """A multi-DC client pod's identity: its name, every client's name in turn order, its token count."""
    if not cfg.get("clients"):
        return {}
    return {"PGW_JOB_CLIENT_NAME": cl["name"], "PGW_JOB_CLIENTS": json.dumps([c["name"] for c in cfg["clients"]]),
            "PGW_JOB_CLIENT_TOKENS": str(int(cl.get("tokens") or 32))}


def gpu_clients_env(cfg: dict[str, Any]) -> dict[str, str]:
    """The GPU pod of a multi-DC session needs every client's name in turn order too: without it, it never hands
    out a turn (run_turns) and each client waits for one until its TTL."""
    if not cfg.get("clients"):
        return {}
    return {"PGW_JOB_CLIENTS": json.dumps([c["name"] for c in cfg["clients"]])}


def redacted(spec: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(spec))
    for k, v in list(out.get("env", {}).items()):
        if k == "PGW_JOB_BOOT":
            out["env"][k] = f"<pod_job.py, zlib+base64, {len(v)} chars>"
        elif k == "PGW_JOB_PAIR_TOKEN":
            out["env"][k] = "<hidden>"
    return out


def proxy_url(pod_id: str, path: str) -> str:
    """RunPod's HTTPS proxy URL of a pod's control port (``PGW_JOB_PROXY_URL_FMT`` overrides it in local tests)."""
    fmt = os.environ.get("PGW_JOB_PROXY_URL_FMT") or "https://{pod}-{port}.proxy.runpod.net"
    return fmt.format(pod=pod_id, port=CONTROL_PORT) + path


def control(pod_id: str, token: str, path: str, *, method: str = "GET", body: bytes | None = None,
            timeout: float = 90.0) -> tuple[int, bytes]:
    """A call to a pod's control port through RunPod's HTTPS proxy (the session's HTTPS proxy is honoured)."""
    req = urllib.request.Request(proxy_url(pod_id, path), data=body, method=method,  # noqa: S310 - https
                                 headers={"X-PGW-Job-Token": token, "User-Agent": "pgw-jobs"})
    if body is not None:
        req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
            return int(r.status), r.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b""
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc).encode()


#: The GPUs ``check-key`` prices: the runbook's H100 / H200 and the cheaper 48 GB cards ``--gpu`` can pick.
PRICED_GPUS = (H100, H200, "NVIDIA H100 PCIe", "NVIDIA H100 NVL", "NVIDIA L40S", "NVIDIA A40", "NVIDIA RTX A6000",
               "NVIDIA GeForce RTX 4090")


def cmd_check_key(args: argparse.Namespace, api: RunPodAPI) -> int:
    """Read-only: the key works, the balance and spend rate, the pods, the GPU prices this runbook uses."""
    mode = getattr(api, "mode", None)
    if mode:
        print(f"API: {mode}" + (" (key only as ?api_key= on the GraphQL URL)" if mode == "graphql" else ""))
    try:
        acct = api.account()
        print(f"account: balance ${acct.get('clientBalance')}, spending ${acct.get('currentSpendPerHr')}/h now, "
              f"spend limit {acct.get('spendLimit')}")
    except RunPodError as exc:
        print(f"account: not available ({exc})")
    pods = api.list_pods()
    print(f"pods: {len(pods)}")
    for p in pods:
        print(f"  {p.get('id')} {p.get('name')} {p.get('desiredStatus')} {p.get('costPerHr')} $/h")
    try:
        prices = api.gpu_prices()
        for g in PRICED_GPUS:
            r = prices.get(g) or {}
            print(f"price {g} ({r.get('displayName', '?')}, {r.get('memoryInGb', '?')} GB): secure "
                  f"{r.get('securePrice')} / community {r.get('communityPrice')} $/h")
    except RunPodError as exc:
        print(f"prices: not available ({exc})")
    return 0


def cmd_datacenters(args: argparse.Namespace, api: RunPodAPI) -> int:
    """Read-only: RunPod's data-centre catalog (id, name, region, whether H100 / CPU pods are listed available), to
    pick the ``wan`` session's GPU and client data centres (RUNBOOK.md section 6)."""
    try:
        if getattr(api, "mode", "rest") == "graphql":
            rows = api.datacenters(args.regions, cpu_instances=tuple(args.cpu_instance or ()))
        else:
            rows = api.datacenters(args.regions)
    except RunPodError as exc:
        print(f"catalog not available ({exc}); the key needs the catalog:read scope")
        return 1
    secure: dict[str, Any] = {}
    if args.secure_gpu:
        for r in rows:
            try:
                secure[str(r.get("id"))] = api.gpu_stock(args.secure_gpu, 1, str(r.get("id"))).get("stockStatus")
            except RunPodError as exc:
                secure[str(r.get("id"))] = f"? ({str(exc)[:40]})"
    print("| id | name | region | GPU types available | CPU available |" + (" Secure stock |" if secure else ""))
    print("|---|---|---|---|---|" + ("---|" if secure else ""))
    for r in sorted(rows, key=lambda r: str(r.get("id"))):
        gpus = r.get("gpuAvailability") or []
        cpus = r.get("cpuAvailability") or []
        gnames = sorted({str(g.get("gpuTypeId") or g.get("displayName") or g.get("id"))
                         for g in gpus if isinstance(g, dict) and (g.get("available", True) or g.get("stockStatus"))})
        cpu_txt = ", ".join(f"{c['instanceId']} ({c.get('stockStatus')})" for c in cpus
                            if isinstance(c, dict) and c.get("instanceId")) or ("yes" if cpus else "-")
        print(f"| {r.get('id')} | {r.get('name', '')} | {r.get('region', '')} | "
              f"{', '.join(gnames[:6]) + (' ...' if len(gnames) > 6 else '') or '-'} | {cpu_txt} |"
              + (f" {secure.get(str(r.get('id'))) or '-'} |" if secure else ""))
    return 0


def check_sdk_steps(steps: list[dict[str, Any]]) -> list[str]:
    """Refuse, before any pod exists, an sdk step the client library would refuse only after the provider's download
    and pack: a model without a baked pin, an unpinned provider model, or a ``draft_head`` mode without a head. A
    pinned model outside ``SUPPORTED_MODELS`` runs as the measurement-only preview (``--preview``). Returns notes."""
    sdk = [s for s in steps if s["kind"] == "sdk"]
    if not sdk:
        return []
    sys.path.insert(0, str(PGW / "src"))
    from pgw.sdk.draft_heads import PINNED_DRAFT_HEADS
    from pgw.sdk.options import SUPPORTED_MODELS
    from pgw.sdk.provisioning import PINNED_MODELS

    notes = []
    for s in sdk:
        m = s["model"]
        pin = PINNED_MODELS.get(m)
        if pin is None or not pin.fingerprint:
            raise SystemExit(f"sdk step {m}: no baked pin in PINNED_MODELS; the client would refuse it")
        if pin.variant_of:  # a model variant: the provider packs its base and serves the variant's tables
            if pod_boot.VARIANTS.get(m) != pin.variant_of:
                raise SystemExit(f"sdk step {m}: the provider (pod_boot.VARIANTS) does not serve this variant")
            notes.append(f"sdk {m}: a variant of {pin.variant_of} (pin {pin.fingerprint[:12]}...); its tables go to "
                         "the GPU pod as a pinned large file")
            m = pin.variant_of
            pin = PINNED_MODELS[m]
        if m not in pod_boot.MODELS or pod_boot.MODELS[m][1] != pin.revision:
            raise SystemExit(f"sdk step {m}: the provider (pod_boot.MODELS) does not pack the pinned commit "
                             f"{pin.revision[:12]}")
        if m not in SUPPORTED_MODELS:
            notes.append(f"sdk {m}: pinned, not supported: measurement-only preview (PGW_SDK_PREVIEW_MODELS), "
                         f"verified against the baked pin {pin.fingerprint[:12]}...")
        if "draft_head" in s.get("spec", "") and not s.get("draft_head"):
            if m not in PINNED_DRAFT_HEADS:
                raise SystemExit(f"sdk step {m}: draft_head has no shipped head; pass --extra <head file>")
            notes.append(f"sdk {m}: draft_head uses the shipped pinned head {PINNED_DRAFT_HEADS[m].file}")
    return notes


#: Where the launcher finds a variant's compact tables (``<name>.f16.safetensors``, from
#: ``python -m pgw.modelpack.variant compact``); ``PGW_VARIANT_TABLES_DIR`` overrides it.
VARIANT_TABLES_DIR = Path.home() / "pgw-variants"


def variant_large_files(steps: list[dict[str, Any]]) -> dict[str, Path]:
    """The compact tables of every model variant the session's sdk steps serve (``{file name: local path}``), for the
    GPU pod (pod_job ``PUT /large/<name>``, SHA-256 pinned in its environment). Refuses a missing file at launch."""
    d = Path(os.environ.get("PGW_VARIANT_TABLES_DIR") or VARIANT_TABLES_DIR)
    out: dict[str, Path] = {}
    for s in steps:
        if s["kind"] in ("sdk", "sigmas") and s["model"] in pod_boot.VARIANTS:
            name = f"{s['model']}.f16.safetensors"
            if not (d / name).is_file():
                raise SystemExit(f"sdk step {s['model']}: no variant tables {d / name} (set PGW_VARIANT_TABLES_DIR; "
                                 "python -m pgw.modelpack.variant compact <variant dir> <file>)")
            out[name] = d / name
    return out


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


#: Part size of a large-file upload: under the request-body limit of RunPod's HTTPS proxy (pod_job MAX_LARGE_PART).
LARGE_PART = 48 << 20


def upload_large(pod_id: str, token: str, name: str, path: Path, *, part: int = LARGE_PART,
                 put: Callable[..., tuple[int, bytes]] | None = None) -> tuple[int, bytes]:
    """``PUT /large/<name>?off=..`` in parts (each retried up to 4 times), the last with ``final=1``."""
    put = put or control
    size = path.stat().st_size
    off = 0
    code, body = 0, b""
    with path.open("rb") as f:
        while True:
            f.seek(off)
            blob = f.read(part)
            final = off + len(blob) >= size
            q = f"off={off}" + ("&final=1" if final else "")
            for _ in range(5):
                code, body = put(pod_id, token, f"/large/{name}?{q}", method="PUT", body=blob, timeout=300)
                if code == 200:
                    break
                time.sleep(5)
            if code != 200:
                return code, body
            off += len(blob)
            if final:
                return code, body


def cmd_launch(args: argparse.Namespace, api: RunPodAPI | None) -> int:
    cfg = json.loads(json.dumps(SESSIONS[args.session]))
    if args.gpu:
        cfg["gpu"] = args.gpu
    if args.gpu_count:
        cfg["gpu_count"] = args.gpu_count
    if args.no_client:
        cfg["client_vcpus"] = 0
    if args.client_vcpus:
        cfg["client_vcpus"] = args.client_vcpus
    if getattr(args, "global_network", False):
        cfg["global_network"] = True
    if getattr(args, "steps", None):  # a part of the session: its steps by index, in the session's order
        try:
            keep = sorted({int(x) for x in args.steps.split(",") if x})
            cfg["steps"] = [cfg["steps"][i] for i in keep]
        except (ValueError, IndexError):
            raise SystemExit(f"--steps {args.steps}: indices 0..{len(cfg['steps']) - 1}, comma separated") from None
    if getattr(args, "clients", None):
        if not cfg.get("clients"):
            raise SystemExit("--clients: only for a multi-DC session (wan)")
        cfg["clients"] = parse_clients(args.clients)
    if any(s["kind"] in ("lane_nic", "factory_e2e", "netprobe") or (s["kind"] == "sdk" and not s.get("local_client"))
           for s in cfg["steps"]) and not cfg["client_vcpus"]:
        raise SystemExit("this session needs its client pod (lane_nic / sdk / factory_e2e steps)")
    extras = [Path(e).resolve() for e in args.extra]
    for e in extras:
        if not e.is_file():
            raise SystemExit(f"--extra {e}: no such file")
    for s in cfg["steps"]:  # --extra overrides the shipped draft head
        if s["kind"] == "sdk" and extras and "draft_head" in s.get("spec", ""):
            s["draft_head"] = f"extras/{extras[0].name}"
    for line in check_sdk_steps(cfg["steps"]):
        print(f"  {line}")
    large = variant_large_files(cfg["steps"])
    large_sha = {n: _file_sha256(p) for n, p in large.items()}
    for n, p in large.items():
        print(f"  large file {n} ({p.stat().st_size / 1e6:.0f} MB, sha256 {large_sha[n][:16]}...) for the GPU pod")
    ttl = args.ttl_min or session_minutes(args.session, cfg)
    if api is not None and args.price_per_hour is None:
        price_h, src = launch.gpu_price(cfg["gpu"], community=False, gpu_count=cfg["gpu_count"], api=api)
    elif args.price_per_hour is not None:
        price_h, src = args.price_per_hour * cfg["gpu_count"], "--price-per-hour"
    else:
        price_h, src = table_price(cfg["gpu"], cfg["gpu_count"]), "table"
    if api is not None and args.min_balance_usd is not None:  # the real account balance, not the estimates
        bal = float(api.account().get("clientBalance") or 0.0)
        print(f"  account balance ${bal:.2f}; --min-balance-usd {args.min_balance_usd:.2f}")
        floor_ok = lambda est: bal - est >= args.min_balance_usd  # noqa: E731
    else:
        floor_ok = None
    if not args.dry_run and src not in ("RunPod API", "--price-per-hour"):
        raise SystemExit(f"refused: no live Secure price for {cfg['gpu']!r} (the table can be stale); pass "
                         "--price-per-hour so the cost guards hold")
    cpu_h: float | None = None
    if cfg["client_vcpus"] and api is not None and hasattr(api, "cpu_specifics"):
        try:  # the live Secure price of one client pod, in the GPU pod's data centre
            row = api.cpu_specifics(args.cpu_flavor, cfg["client_vcpus"], args.dc)
            if isinstance(row.get("securePrice"), int | float) and row["securePrice"] > 0:
                cpu_h = float(row["securePrice"])
        except RunPodError as exc:
            print(f"  note: no live CPU pod price ({exc}); using the table", file=sys.stderr)
    est = session_estimate(cfg, ttl, price_h, cpu_h)
    st = load_state()
    spent_cap = sum(s.get("est_usd", 0.0) for s in st["sessions"].values())
    client = (f"{cfg['client_vcpus']} vCPU {args.cpu_flavor} "
              + (f"({cpu_h:.2f} $/h, RunPod API)" if cpu_h else "(table)")) if cfg["client_vcpus"] else "none"
    print(f"session {args.session}: {cfg['gpu_count']} x {cfg['gpu']} ({price_h:.2f} $/h, {src}), client "
          f"{client}, TTL {ttl:.0f} min, Secure Cloud, {args.dc}")
    print(f"  estimate ${est['total_usd']:.2f} (GPU {est['gpu_usd']:.2f} + client {est['cpu_usd']:.2f}); --max-usd "
          f"{args.max_usd:.2f}; sessions so far ${spent_cap:.2f} of --budget-usd {args.budget_usd:.2f}")
    if est["total_usd"] > args.max_usd:
        raise SystemExit(f"refused: estimate ${est['total_usd']:.2f} exceeds --max-usd {args.max_usd:.2f}")
    if floor_ok is not None and not floor_ok(est["total_usd"]):
        raise SystemExit(f"refused: the balance minus the estimate ${est['total_usd']:.2f} would fall below "
                         f"--min-balance-usd {args.min_balance_usd:.2f}")
    if spent_cap + est["total_usd"] > args.budget_usd:
        raise SystemExit(f"refused: ${spent_cap:.2f} already committed + ${est['total_usd']:.2f} exceeds "
                         f"--budget-usd {args.budget_usd:.2f}")
    if api is not None and hasattr(api, "gpu_stock") and not args.skip_stock_check:
        stock_check(api, cfg, args)
    if args.session in st["sessions"] and st["sessions"][args.session].get("active") and not args.dry_run:
        raise SystemExit(f"session {args.session} is recorded as active: stop it first (jobs.py stop {args.session})")
    if args.session in st["sessions"] and not args.dry_run:  # a rerun: the earlier run keeps counting in the budget
        old = st["sessions"].pop(args.session)
        st["sessions"][f"{args.session}@{int(old.get('launched_at', 0))}"] = old
    bundle, sha = build_bundle(launch.STATE_DIR / f"bundle-{args.session}.tar.gz", extras)
    job_token, pair_token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    steps = cfg["steps"]
    stop_at = time.time() + ttl * 60.0
    common = {"PGW_JOB_BOOT": boot_payload(), "PGW_JOB_TOKEN_SHA256": hashlib.sha256(job_token.encode()).hexdigest(),
              "PGW_JOB_BUNDLE_SHA256": sha, "PGW_JOB_PLAN": json.dumps(steps), "PGW_JOB_SESSION": args.session}
    g = gpu_spec(args.session, cfg, dc=args.dc, stop_at=stop_at,
                 env={**common, **gpu_clients_env(cfg), "PGW_JOB_ROLE": "gpu",
                      "PGW_JOB_PAIR_TOKEN_SHA256": hashlib.sha256(pair_token.encode()).hexdigest(),
                      **({"PGW_JOB_LARGE_FILES": json.dumps(large_sha, sort_keys=True)} if large_sha else {})})
    print(f"  bundle {bundle} ({bundle.stat().st_size / 1e6:.1f} MB, sha256 {sha[:16]}...)")
    kill_at = launch.runpod_terminate_at(stop_at)  # RunPod terminates it itself then (GraphQL terminateAfter)
    if args.dry_run:
        print(json.dumps({"create_gpu_pod": redacted(g)}, indent=1))
        specs = [g]
        for cl in session_clients(cfg):
            c = cpu_spec(args.session, cfg, dc=cl.get("dc") or args.dc, stop_at=stop_at, flavor=args.cpu_flavor,
                         client=cl["name"], env={**common, **client_env(cfg, cl), "PGW_JOB_ROLE": "cpu",
                                                 "PGW_JOB_PAIR_TOKEN": pair_token, "PGW_JOB_PEER_POD": "<gpu pod id>"})
            print(json.dumps({"create_cpu_pod": redacted(c)}, indent=1))
            specs.append(c)
        if api is not None and getattr(api, "mode", "") == "graphql":
            print(f"  GraphQL: terminateAfter {time.strftime('%H:%M:%S', time.localtime(kill_at))} (RunPod's own "
                  "terminate, after the pod's TTL stop and the watchdog)")
            for sp in specs:
                try:
                    errs = api.check_create(sp, terminate_after=kill_at)
                except RunPodError as exc:
                    errs = [str(exc)]
                print(f"  GraphQL schema check of {sp['name']}: " + ("OK" if not errs else "; ".join(errs)[:400]))
        print("dry run: nothing created, nothing spent")
        return 0
    assert api is not None
    rec: dict[str, Any] = {"active": True, "dc": args.dc, "est_usd": est["total_usd"], "max_usd": args.max_usd,
                           "price_h": price_h, "launched_at": time.time(), "stop_at": stop_at, "ttl_min": ttl,
                           "job_token": job_token, "bundle": str(bundle), "pods": {},
                           "large": {n: str(p) for n, p in large.items()}}
    st["sessions"][args.session] = rec
    save_state(st)
    gp, gnet = create_pod(api, g, terminate_after=kill_at)
    gid = str(gp["id"])
    rec["global_network"] = {"gpu": gnet}
    rec["pods"]["gpu"] = {"id": gid, "watchdog_pid": launch.spawn_watchdog(gid, stop_at, terminate=True)}
    save_state(st)
    print(f"  GPU pod {gid} created (watchdog terminates it at TTL + {launch.WATCHDOG_GRACE_MIN:.0f} min)")
    clients = session_clients(cfg)
    multi = bool(cfg.get("clients"))
    for cl in clients:
        role = f"cpu-{cl['name']}" if multi else "cpu"
        dc = cl.get("dc") or args.dc
        c = cpu_spec(args.session, cfg, dc=dc, stop_at=stop_at, flavor=args.cpu_flavor, client=cl["name"],
                     env={**common, **client_env(cfg, cl), "PGW_JOB_ROLE": "cpu", "PGW_JOB_PAIR_TOKEN": pair_token,
                          "PGW_JOB_PEER_POD": gid,
                          # the GPU pod's private name on RunPod's global network: measured (RTT), not used
                          **({"PGW_JOB_PEER_INTERNAL": f"{gid}.runpod.internal"} if gnet else {})})
        if not gnet:  # the GPU pod is not on the global network: nothing for a client to reach there
            c.pop("globalNetworking", None)
        try:
            cp, cnet = create_pod(api, c, terminate_after=kill_at)
            rec["global_network"][role] = cnet
        except RunPodError as exc:
            if multi:  # a remote DC without CPU capacity: measure the others (recorded)
                print(f"client pod {cl['name']} in {dc} refused ({exc}); continuing without it", file=sys.stderr)
                rec.setdefault("refused_clients", []).append(cl["name"])
                save_state(st)
                continue
            print(f"client pod refused ({exc}); stopping the GPU pod", file=sys.stderr)
            api.terminate_pod(gid)
            rec["active"] = False
            save_state(st)
            return 1
        cid = str(cp["id"])
        rec["pods"][role] = {"id": cid, "dc": dc,
                             "watchdog_pid": launch.spawn_watchdog(cid, stop_at, terminate=True)}
        save_state(st)
        print(f"  client pod {cid} created ({role}, {dc})")
    if multi and len(rec["pods"]) == 1:
        print("no client pod could be created; stopping the GPU pod", file=sys.stderr)
        api.terminate_pod(gid)
        rec["active"] = False
        save_state(st)
        return 1
    return upload(args.session, st, timeout_min=args.start_timeout_min)


def stock_check(api: Any, cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Read-only, before anything exists: the GPU (Secure Cloud) and the client pods' CPU instance are on offer in
    their data centres. A real launch is refused when either is not (a GPU pod would bill while its client is
    refused); a dry run only reports it. ``--skip-stock-check`` skips this."""
    problems = []
    try:
        g = api.gpu_stock(cfg["gpu"], cfg["gpu_count"], args.dc)
        print(f"  stock: {cfg['gpu_count']} x {cfg['gpu']} Secure in {args.dc}: {g.get('stockStatus') or 'none'}")
        if not g.get("stockStatus"):
            problems.append(f"no Secure {cfg['gpu']} in {args.dc}")
        for cl in session_clients(cfg):
            dc = cl.get("dc") or args.dc
            c = api.cpu_specifics(args.cpu_flavor, cfg["client_vcpus"], dc)
            print(f"  stock: client {cl['name'] or 'cpu'} {c['instanceId']} in {dc}: "
                  f"{c.get('stockStatus') or 'none'}")
            if not c.get("stockStatus") and not cfg.get("clients"):
                problems.append(f"no {c['instanceId']} in {dc} (try --cpu-flavor cpu3c or --client-vcpus 16)")
    except RunPodError as exc:
        print(f"  stock: not available ({exc})", file=sys.stderr)
        return
    if problems and not args.dry_run:
        raise SystemExit("refused before any pod: " + "; ".join(problems) + " (--skip-stock-check to try anyway)")
    for p in problems:
        print(f"  WARNING: {p}")


def upload(session: str, st: dict[str, Any], *, timeout_min: float) -> int:
    rec = st["sessions"][session]
    data = Path(rec["bundle"]).read_bytes()
    for role, p in rec["pods"].items():
        t0 = time.time()
        while True:
            code, body = control(p["id"], rec["job_token"], "/status", timeout=30)
            if code == 200:
                state = json.loads(body).get("state")
                if state != "waiting-bundle":
                    print(f"  {role} pod {p['id']}: already {state}")
                    break
                if role == "gpu":  # the pinned large inputs first (the pod refuses the bundle without them)
                    for name, path in (rec.get("large") or {}).items():
                        code, body = upload_large(p["id"], rec["job_token"], name, Path(path))
                        print(f"  {role} pod {p['id']}: {name} -> HTTP {code} "
                              f"{body[:200].decode(errors='replace')}")
                code, body = control(p["id"], rec["job_token"], "/bundle", method="PUT", body=data, timeout=300)
                print(f"  {role} pod {p['id']}: bundle -> HTTP {code} {body[:200].decode(errors='replace')}")
                if code == 200:
                    break
                # a dropped upload (proxy 524 / reset): the pod times the body out and waits for the bundle again;
                # the next round sees its state ("waiting-bundle" -> resend, anything else -> it got it)
            if time.time() - t0 > timeout_min * 60:
                print(f"  {role} pod {p['id']}: control port not reachable after {timeout_min:.0f} min (last: {code} "
                      f"{body[:120]!r}); retry with: jobs.py upload {session}, or stop it", file=sys.stderr)
                return 1
            time.sleep(15)
    print(f"next: python deploy/runpod/jobs.py status {session}   (every few minutes)")
    return 0


def cmd_status(args: argparse.Namespace, api: RunPodAPI | None) -> int:
    st = load_state()
    names = [args.session] if args.session else list(st["sessions"])
    for name in names:
        rec = st["sessions"].get(name)
        if not rec:
            print(f"{name}: not recorded")
            continue
        left = (rec["stop_at"] - time.time()) / 60
        print(f"{name}: {'active' if rec.get('active') else 'stopped'}, est ${rec['est_usd']:.2f}, TTL "
              f"{f'in {left:.0f} min' if left > 0 else 'reached'}")
        for role, p in rec["pods"].items():
            live: dict[str, Any] = {}
            if api is not None:
                try:
                    live = api.get_pod(p["id"])
                except RunPodError as exc:
                    live = {"desiredStatus": f"API: {exc}"}
            up_h = (time.time() - rec["launched_at"]) / 3600
            cost = float(live.get("costPerHr") or 0.0)
            line = f"  {role} {p['id']}: {live.get('desiredStatus', '?')} {cost} $/h (~${cost * up_h:.2f} so far)"
            if rec.get("active"):
                code, body = control(p["id"], rec["job_token"], "/status", timeout=30)
                if code == 200:
                    s = json.loads(body)
                    line += f"  job {s.get('state')} rc={s.get('rc')} {json.dumps(s.get('progress', {}))[:200]}"
                else:
                    line += f"  control port: {code or 'unreachable'}"
            print(line)
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    rec = load_state()["sessions"][args.session]
    code, body = control(rec["pods"][args.role]["id"], rec["job_token"], "/log")
    sys.stdout.write(body.decode(errors="replace")[-args.chars:] if code == 200 else f"HTTP {code}\n")
    return 0 if code == 200 else 1


def cmd_fetch(args: argparse.Namespace) -> int:
    rec = load_state()["sessions"][args.session]
    out = Path(args.out or PGW / "benchmarks" / "results" / "runpod" /
               f"{time.strftime('%Y%m%d', time.gmtime(rec['launched_at']))}-{args.session}")
    rc = 0
    for role, p in rec["pods"].items():
        code, body = control(p["id"], rec["job_token"], "/results.tar.gz", timeout=300)
        if code != 200:
            print(f"{role}: HTTP {code} {body[:200]!r}", file=sys.stderr)
            rc = 1
            continue
        dst = out / role
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tf:
            tf.extractall(dst, filter="data")
        print(f"{role}: {len(body) / 1e6:.2f} MB -> {dst}")
    return rc


def cmd_stop(args: argparse.Namespace, api: RunPodAPI) -> int:
    st = load_state()
    names = list(st["sessions"]) if args.all else [args.session]
    rc = 0
    for name in names:
        rec = st["sessions"].get(name)
        if not rec:
            continue
        for role, p in rec["pods"].items():
            try:
                (api.terminate_pod if args.terminate else api.stop_pod)(p["id"])
                print(f"{name} {role} {p['id']}: {'terminated' if args.terminate else 'stopped'}")
            except RunPodError as exc:
                if exc.status == 404:
                    print(f"{name} {role} {p['id']}: gone")
                else:
                    print(f"{name} {role} {p['id']}: {exc}", file=sys.stderr)
                    rc = 1
                    continue
            launch.kill_watchdog(p.get("watchdog_pid"))
        rec["active"] = False
        rec["stopped_at"] = time.time()
    save_state(st)
    return rc


def cmd_wait(args: argparse.Namespace, api: RunPodAPI) -> int:
    """Poll the session's pods until every job is over (done / failed) or ``--timeout-min`` (default: 4 minutes
    before the session's TTL, while the pods still serve their results); then fetch the results and, with
    ``--terminate``, terminate the pods and check that the account has none left. One command after ``launch`` for
    a run that must leave nothing running."""
    rec = load_state()["sessions"].get(args.session)
    if not rec:
        raise SystemExit(f"{args.session}: not recorded")
    deadline = rec["stop_at"] - 240.0
    if args.timeout_min:
        deadline = min(deadline, time.time() + args.timeout_min * 60)
    last = ""
    while True:
        states = {}
        for role, p in rec["pods"].items():
            code, body = control(p["id"], rec["job_token"], "/status", timeout=30)
            try:
                s = json.loads(body) if code == 200 else {}
            except ValueError:
                s = {}
            states[role] = str(s.get("state") or f"http-{code}")
            step = (s.get("progress") or {}).get("step")
            if step:
                states[role] += f" ({step})"
        line = ", ".join(f"{r}: {v}" for r, v in states.items())
        if line != last:
            print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
            last = line
        over = all(v.startswith(("done", "failed", "bad-bundle")) for v in states.values())
        if over or time.time() > deadline:
            print("jobs over" if over else "deadline reached", flush=True)
            break
        time.sleep(args.poll_s)
        now = load_state()["sessions"].get(args.session) or {}
        if now.get("launched_at") != rec["launched_at"] or not now.get("active"):
            # stopped or launched again from another shell meanwhile: the name now means other pods (or none);
            # fetching and terminating by name would hit those
            print(f"{args.session} was stopped or relaunched elsewhere; this wait ends without touching any pod",
                  flush=True)
            return 1
    rc = cmd_fetch(argparse.Namespace(session=args.session, out=args.out))
    if args.terminate:
        rc |= cmd_stop(argparse.Namespace(session=args.session, all=False, terminate=True), api)
        time.sleep(5)
        rc |= cmd_teardown_check(api)
    return rc


def cmd_teardown_check(api: RunPodAPI) -> int:
    pods = api.list_pods()
    live = [p for p in pods if str(p.get("desiredStatus")) not in ("EXITED", "TERMINATED")]
    for p in pods:
        print(f"  {p.get('id')} {p.get('name')} {p.get('desiredStatus')} {p.get('costPerHr')} $/h")
    if live:
        print(f"NOT CLEAN: {len(live)} pod(s) still running: stop them (jobs.py stop --all --terminate)")
        return 1
    stopped = [p for p in pods if str(p.get("desiredStatus")) == "EXITED"]
    print(f"clean: no running pods ({len(stopped)} stopped pod(s) keep a volume and bill storage: terminate them)"
          if stopped else "clean: no pods")
    return 0


# ================================================================================================ pod side
def _progress(res: Path, **kw: Any) -> None:
    p = res / "progress.json"
    tmp = res / ".progress.tmp"
    tmp.write_text(json.dumps({**kw, "t": time.time()}))
    os.replace(tmp, p)


def _run(cmd: list[str], log: Path, env: dict[str, str] | None = None, timeout: float | None = None,
         stdout: Path | None = None, cpus: set[int] | None = None) -> int:
    print(f"$ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    pin = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
    with log.open("ab") as f, (stdout.open("ab") if stdout is not None else f) as so:  # type: ignore[attr-defined]
        try:
            return subprocess.run(cmd, cwd=PGW, env=env, stdout=so, stderr=f,  # noqa: S603
                                  timeout=timeout, preexec_fn=pin).returncode
        except subprocess.TimeoutExpired:
            return -9


def _peer_url(name: str) -> str:
    return proxy_url(os.environ["PGW_JOB_PEER_POD"], f"/peer/{name}")


def _peer_headers() -> dict[str, str]:
    # A User-Agent of our own: RunPod's proxy (Cloudflare) refuses urllib's default one with 403 "error code: 1010"
    return {"X-PGW-Pair-Token": os.environ["PGW_JOB_PAIR_TOKEN"], "User-Agent": "pgw-jobs"}


def peer_put_local(name: str, data: bytes) -> None:
    """GPU side: publish a file to the client pod (served by this pod's pod_job.py under /peer/)."""
    d = Path(os.environ.get("PGW_JOB_ROOT", "/workspace/job")) / "peer"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = d / f".{name}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, d / name)


def peer_get(name: str, timeout_s: float) -> bytes | None:
    """CPU side: wait for the GPU pod's file ``name`` (pair token)."""
    t0 = time.time()
    said: set[int] = set()
    said_net: set[str] = set()
    while time.time() - t0 < timeout_s:
        req = urllib.request.Request(_peer_url(name), headers=_peer_headers())  # noqa: S310 - https RunPod proxy
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - https RunPod proxy
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 404 and exc.code not in said:  # 404 = not published yet; anything else is worth a line
                said.add(exc.code)
                print(f"peer {name}: HTTP {exc.code} {exc.read()[:80]!r} (retrying)", flush=True)
            time.sleep(10)
        except (urllib.error.URLError, OSError) as exc:  # TLS, DNS, resets: once per kind, so a stall is visible
            why = f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"[:160]
            if why not in said_net:
                said_net.add(why)
                print(f"peer {name}: {why} (retrying)", flush=True)
            time.sleep(10)
    return None


def peer_put_remote(name: str, data: bytes) -> bool:
    """CPU side: tell the GPU pod something (a done marker)."""
    req = urllib.request.Request(_peer_url(name), data=data, method="PUT", headers=_peer_headers())  # noqa: S310
    for _ in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                return 200 <= r.status < 300
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    return False


def peer_wait_local(name: str, timeout_s: float) -> bool:
    p = Path(os.environ.get("PGW_JOB_ROOT", "/workspace/job")) / "peer" / name
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.exists():
            return True
        time.sleep(5)
    return False


def minutes_left() -> float:
    return (float(os.environ.get("PGW_JOB_STOP_AT", time.time() + 86400)) - time.time()) / 60


def client_name() -> str:
    """This client pod's name in a multi-DC session (wan), else ``""``."""
    return os.environ.get("PGW_JOB_CLIENT_NAME", "")


def client_names() -> list[str]:
    try:
        return [str(x) for x in json.loads(os.environ.get("PGW_JOB_CLIENTS") or "[]")]
    except ValueError:
        return []


def run_turns(tag: str, names: list[str], *, budget_s: float, start_s: float = 900.0) -> dict[str, str]:
    """GPU side of a multi-DC session: hand the turn for ``tag`` to each client in order (``turn-<tag>`` holds the
    name) and wait for its ``<tag>.<name>.started`` (``start_s``: a pod that never shows up is skipped) and
    ``<tag>.<name>.done`` (``budget_s``). One client measures at a time: no other client's trips or maskgen share
    the GPU or the provider's NIC meanwhile."""
    out: dict[str, str] = {}
    for name in names:
        if minutes_left() < 3:
            out[name] = "ttl"
            continue
        peer_put_local(f"turn-{tag}", name.encode())
        if not peer_wait_local(f"{tag}.{name}.started", timeout_s=min(start_s, max(30.0, (minutes_left() - 2) * 60))):
            out[name] = "absent"
            print(f"{tag}: client {name} did not take its turn; next", flush=True)
            continue
        ok = peer_wait_local(f"{tag}.{name}.done", timeout_s=min(budget_s, max(30.0, (minutes_left() - 2) * 60)))
        out[name] = "done" if ok else "timeout"
        print(f"{tag}: client {name} {out[name]}", flush=True)
    peer_put_local(f"turn-{tag}", b"-")  # nobody's turn any more
    return out


def wait_turn(tag: str, timeout_s: float) -> bool:
    """CPU side: wait until ``turn-<tag>`` names this client, then say so (``<tag>.<name>.started``)."""
    me = client_name().encode()
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        raw = peer_get(f"turn-{tag}", timeout_s=max(10.0, timeout_s - (time.time() - t0)))
        if raw is None:
            return False
        if raw.strip() == me:
            peer_put_remote(f"{tag}.{client_name()}.started", b"1")
            return True
        if raw.strip() == b"-":
            return False
        time.sleep(10)
    return False


def turn_done(tag: str, rc: int) -> None:
    if client_name():
        peer_put_remote(f"{tag}.{client_name()}.done", str(rc).encode())


def _tcp_rtt_ms(host: str, port: int, n: int = 10) -> float:
    import socket as _s
    import statistics as _st

    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            with _s.create_connection((host, port), timeout=5):
                xs.append((time.perf_counter() - t0) * 1e3)
        except OSError:
            pass
    return _st.median(xs) if xs else 100.0


def _smoke() -> list[str]:
    return ["--cpu"] if os.environ.get("PGW_JOB_CPU_SMOKE") == "1" else []


def nic_ports() -> tuple[int, int]:
    """(lane port, stub port) the GPU pod's lane bench listens on: RunPod maps 8444 and 8443 (the provider's ports;
    no provider runs during lane_nic)."""
    return (int(os.environ.get("PGW_JOB_NIC_PORT") or pod_boot.LANE_PORT),
            int(os.environ.get("PGW_JOB_NIC_STUB_PORT") or pod_boot.SERVICE_PORT))


def gpu_perf(step: dict[str, Any], res: Path, py: str) -> int:
    return _run([py, "deploy/runpod/provider_perf_session.py", "--out", str(res / "perf"), "--phases", step["phases"],
                 "--models", step["models"], "--budget-min", str(step.get("budget_min", 90)), *_smoke()],
                res / "perf.log")


def gpu_sigmas(step: dict[str, Any], res: Path, py: str) -> int:
    """The precomputed spectral-norm tables of ``step["model"]`` (and its base) into ``res/sigmas``."""
    return _run([py, "deploy/runpod/sigma_tables.py", "--model", step["model"], "--out", str(res / "sigmas")],
                res / "sigmas.log", timeout=max(60.0, (minutes_left() - 3) * 60))


def gpu_lane_nic(step: dict[str, Any], res: Path, py: str) -> int:
    out = res / "perf"
    out.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def publish() -> None:  # the bench's info file (CA, throwaway tickets) + RunPod's public ports, to the client
        done: set[str] = set()
        while not stop.wait(3):
            for pre in step["presets"].split(","):
                f = out / f"lane_nic_{pre}.json"
                if pre not in done and f.exists():
                    info = json.loads(f.read_text())
                    info["public_port"] = int(os.environ.get(f"RUNPOD_TCP_PORT_{nic_ports()[0]}") or 0)
                    info["public_stub_port"] = int(os.environ.get(f"RUNPOD_TCP_PORT_{nic_ports()[1]}") or 0)
                    peer_put_local(f"lane_nic_{pre}.json", json.dumps(info).encode())
                    done.add(pre)

    th = threading.Thread(target=publish, daemon=True)
    th.start()
    names = client_names()
    if names:  # multi-DC: the clients drive the listeners one at a time, per preset
        def turns() -> None:
            for pre in step["presets"].split(","):
                while not stop.is_set() and not (out / f"lane_nic_{pre}.json").exists():
                    time.sleep(3)
                if stop.is_set():
                    return
                time.sleep(5)  # the publisher's next pass
                res_ = run_turns(f"lane_nic_{pre}", names, budget_s=3 * float(step.get("budget_s", 120)) + 60)
                (res / f"lane_nic_{pre}_turns.json").write_text(json.dumps(res_))

        threading.Thread(target=turns, daemon=True).start()
    rc = _run([py, "deploy/runpod/provider_perf_session.py", "--out", str(out), "--phases", "lane_nic",
               "--host", os.environ.get("RUNPOD_PUBLIC_IP", ""), "--nic-minutes", str(step["nic_minutes"]),
               "--nic-port", str(nic_ports()[0]), "--nic-stub-port", str(nic_ports()[1]),
               "--nic-presets", step["presets"], *_smoke()],
              res / "lane_nic.log")
    stop.set()
    for f in out.glob("lane_nic_*.json"):  # the results keep the bench's table, not its (expired) tickets
        try:
            info = json.loads(f.read_text())
        except ValueError:
            continue
        if isinstance(info, dict) and ("tickets" in info or "stub_tickets" in info):
            info.pop("tickets", None)
            info.pop("stub_tickets", None)
            f.write_text(json.dumps(info, indent=1))
    return rc


def cpu_lane_nic(step: dict[str, Any], res: Path, py: str) -> int:
    rc = 0
    for pre in step["presets"].split(","):
        raw = peer_get(f"lane_nic_{pre}.json", timeout_s=max(60.0, (minutes_left() - 5) * 60))
        if raw is None:
            print(f"lane_nic {pre}: no info from the GPU pod", flush=True)
            return 1
        info = res / f"lane_nic_{pre}_info.json"
        info.write_text(raw.decode())
        meta = json.loads(raw)
        iters, timeout = 400, step["nic_minutes"] * 60
        if client_name():
            tag = f"lane_nic_{pre}"
            if not wait_turn(tag, timeout_s=max(60.0, (minutes_left() - 5) * 60)):
                print(f"lane_nic {pre}: no turn for {client_name()}", flush=True)
                info.unlink()
                continue
            # a stub + GPU pair of 1-connection runs (4 linears x iters each) within the turn's budget
            rtt = _tcp_rtt_ms(meta["host"], int(meta.get("public_stub_port") or meta["stub_port"]))
            budget = float(step.get("budget_s", 120))
            iters = int(max(30, min(400, budget * 1e3 / (8 * 4 * max(0.2, rtt)))))
            timeout = 3 * budget
        r1 = _run([py, "benchmarks/lane_nic_bench.py", "client", "--info", str(info),
                   "--port", str(meta.get("public_port") or meta["port"]),
                   "--stub-port", str(meta.get("public_stub_port") or meta["stub_port"]),
                   "--conc", step.get("conc", "1,4,16,64"), "--iters", str(iters),
                   "--json", str(res / f"lane_nic_{pre}_client.json")],
                  res / "lane_nic_client.log", timeout=timeout)
        rc |= r1
        info.unlink()  # the throwaway tickets
        if client_name():
            turn_done(f"lane_nic_{pre}", r1)
    return rc


def step_tag(step: dict[str, Any]) -> str:
    """``-<tag>`` of a step's file names (two sdk steps of one model in a session), else ``""``."""
    return f"-{step['tag']}" if step.get("tag") else ""


def gpu_netprobe(step: dict[str, Any], res: Path, py: str) -> int:
    """``net_probe.py serve`` on :data:`NETPROBE_PORT` until the client pod has measured the path (or ``wait_s``):
    the pod's public address and RunPod's mapped port go to the client with a fresh nonce over the peer channel."""
    host = os.environ.get("RUNPOD_PUBLIC_IP", "").strip()
    port = os.environ.get(f"RUNPOD_TCP_PORT_{NETPROBE_PORT}", "").strip()
    if not host or not port.isdigit():
        print(f"netprobe: no public address (RUNPOD_PUBLIC_IP / RUNPOD_TCP_PORT_{NETPROBE_PORT} unset)", flush=True)
        peer_put_local("netprobe.json", b"{}")
        return 1
    nonce = secrets.token_hex(16)
    nf = Path(os.environ.get("PGW_JOB_ROOT", "/workspace/job")) / "netprobe.nonce"
    fd = os.open(nf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(nonce)
    wait_s = float(step.get("wait_s", 300))
    srv = subprocess.Popen([py, "deploy/runpod/net_probe.py", "serve", "--port", str(NETPROBE_PORT),  # noqa: S603
                            "--seconds", str(wait_s + 30), "--nonce-file", str(nf)], cwd=PGW)
    try:
        peer_put_local("netprobe.json", json.dumps({"host": host, "port": int(port), "nonce": nonce}).encode())
        ok = peer_wait_local("netprobe.done", timeout_s=min(wait_s, max(30.0, (minutes_left() - 3) * 60)))
        print(f"netprobe: client {'done' if ok else 'did not finish'}", flush=True)
        return 0 if ok else 1
    finally:
        srv.terminate()
        nf.unlink(missing_ok=True)


def cpu_netprobe(step: dict[str, Any], res: Path, py: str) -> int:
    raw = peer_get("netprobe.json", timeout_s=max(60.0, (minutes_left() - 10) * 60))
    info = json.loads(raw) if raw else {}
    if not info.get("host"):
        print("netprobe: no address from the GPU pod", flush=True)
        return 1
    nf = res.parent / "netprobe.nonce"
    fd = os.open(nf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(info["nonce"])
    try:
        rc = _run([py, "deploy/runpod/net_probe.py", "client", "--host", info["host"], "--port", str(info["port"]),
                   "--nonce-file", str(nf), "--bulk-mb", str(step.get("bulk_mb", 300)),
                   "--json", str(res / "netprobe.json")], res / "netprobe.log", stdout=res / "netprobe.out",
                  timeout=float(step.get("wait_s", 300)) - 30)
    finally:
        nf.unlink(missing_ok=True)
        peer_put_remote("netprobe.done", b"1")
    return rc


def maskgen_progress_sampler(stem: Path, stop: threading.Event, *, interval_s: float = 2.0,
                             url: str | None = None) -> None:
    """The provider's maskgen progress (metrics port ``/readyz``, ``maskgen_progress``: operator totals, no tenant
    names) every ``interval_s`` while it serves: ``<stem>.jsonl`` (samples that changed) and ``<stem>.json`` (the
    worst seen: oldest running item, slowest item, bound, any stall), to check the maskgen watchdog's 30 s bound
    (``PGW_SERVICE_MASKGEN_STALL_S``, 4x the slowest recent item) against real item times."""
    url = url or f"http://127.0.0.1:{pod_boot.METRICS_PORT}/readyz"
    worst: dict[str, Any] = {"samples": 0, "stalled_samples": 0, "oldest_running_s": 0.0, "oldest_waiting_s": 0.0,
                             "slowest_item_s": 0.0, "bound_s": None, "max_running": 0, "max_waiting": 0,
                             "done": 0, "failed": 0}
    last = None
    while not stop.wait(interval_s):
        try:
            with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 - loopback, plain metrics port
                body = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if isinstance(exc, urllib.error.HTTPError):  # 503 while loading: the body still has the details
                try:
                    body = json.loads(exc.read())
                except ValueError:
                    continue
            else:
                continue
        details = body.get("details", body) if isinstance(body, dict) else {}
        prog = details.get("maskgen_progress") if isinstance(details, dict) else None
        if not isinstance(prog, dict):
            continue
        worst["samples"] += 1
        worst["stalled_samples"] += int(bool(prog.get("stalled")))
        for k in ("oldest_running_s", "oldest_waiting_s", "slowest_item_s"):
            if isinstance(prog.get(k), int | float):
                worst[k] = max(worst[k], float(prog[k]))
        worst["max_running"] = max(worst["max_running"], int(prog.get("running") or 0))
        worst["max_waiting"] = max(worst["max_waiting"], int(prog.get("waiting") or 0))
        worst["bound_s"] = prog.get("bound_s")
        worst["done"], worst["failed"] = int(prog.get("done") or 0), int(prog.get("failed") or 0)
        key = json.dumps(prog, sort_keys=True)
        if key != last:
            with stem.with_name(stem.name + ".jsonl").open("a") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "maskgen": details.get("maskgen"), **prog}) + "\n")
            last = key
        stem.with_name(stem.name + ".json").write_text(json.dumps(worst, indent=1))


def operator_tokens(orgs: list[str], data: Path, res: Path, py: str, boot: dict[str, Any]) -> None:
    """``pgw service admin-token create --org ORG --create-org`` per org, as the service user (the accounts database
    is its file), into ``res/operator.json`` (0600; fetched with the results, never printed): the platform URL, the
    CA fingerprint and each org's sign-in token for the developer platform."""
    import tempfile

    # the address for browsers: the web listener (no client-certificate request), never the API port
    out: dict[str, Any] = {"platform_url": (boot.get("web_url") or boot["service_url"]).rstrip("/") + "/platform/",
                           "ca_sha256": boot["ca_sha256"], "tokens": {}}
    tmp = Path(tempfile.mkdtemp(prefix="pgw-operator-"))
    uid = pod_boot.SERVICE_UID if os.geteuid() == 0 else None
    if uid is not None:
        os.chown(tmp, uid, pod_boot.SERVICE_GID)
    try:
        for org in orgs:
            f = tmp / f"{org}.token"
            r = subprocess.run([py, "-m", "pgw.cli", "service", "admin-token", "create", "--name", "console", "--org",  # noqa: S603
                                org, "--create-org", "--org-name", org, "--out", str(f), "--accounts-db",
                                str(data / "state" / "accounts.db")], preexec_fn=pod_boot._demote(uid),
                               capture_output=True, timeout=120, cwd=PGW, check=False)
            if r.returncode != 0 or not f.is_file():
                print(f"operator token for {org}: failed ({r.stderr.decode(errors='replace')[-200:]})", flush=True)
                continue
            out["tokens"][org] = f.read_text().strip()
            print(f"operator token for {org}: created (in operator.json)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    p = res / "operator.json"
    p.write_text(json.dumps(out, indent=1))
    p.chmod(0o600)
    print(f"platform: {out['platform_url']} (CA sha256 {str(out['ca_sha256'])[:16]}...)", flush=True)


def signup_link(data: Path, py: str, boot: dict[str, Any]) -> str | None:
    """``pgw service signup-link create`` as the service user: the one link an operator sends a new customer (never
    printed; it reaches the client pod only through the pair-token peer channel)."""
    uid = pod_boot.SERVICE_UID if os.geteuid() == 0 else None
    r = subprocess.run([py, "-m", "pgw.cli", "service", "signup-link", "create", "--max-uses", "1",  # noqa: S603
                        "--expires-in", "12h", "--web-url", (boot.get("web_url") or boot["service_url"]).rstrip("/"),
                        "--accounts-db", str(data / "state" / "accounts.db")], preexec_fn=pod_boot._demote(uid),
                       capture_output=True, text=True, timeout=120, cwd=PGW, check=False)
    link = r.stdout.strip()
    if r.returncode != 0 or "/signup#" not in link:
        print(f"sign-up link: failed ({r.stderr[-200:]})", flush=True)
        return None
    print("sign-up link: created (sent to the client pod)", flush=True)
    return link


def gpu_sdk(step: dict[str, Any], res: Path, py: str) -> int:
    """The provider (pod_boot) serving one model; a test org + SDK key created here over loopback (attested, pinned);
    the client pod gets URL, CA fingerprint, key and pack fingerprint through the pair-token peer channel."""
    model = step["model"]
    tag = step_tag(step)
    admin = "pgwa-" + secrets.token_urlsafe(32)
    data = Path("/workspace/pgw")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_JOB_")}
    if step.get("loopback"):  # a client on this pod over loopback (no NIC): the provider's own ports on 127.0.0.1
        env.update(PGW_RUNPOD_PUBLIC_HOST="127.0.0.1",
                   **{f"RUNPOD_TCP_PORT_{p}": str(p) for p in (pod_boot.SERVICE_PORT, pod_boot.LANE_PORT,
                                                               pod_boot.WEB_PORT)})
    env.update(PGW_RUNPOD_MODELS=model, PGW_RUNPOD_DATA=str(data), PGW_RUNPOD_KEY_ENV="test",
               PGW_RUNPOD_ADMIN_TOKEN_SHA256=hashlib.sha256(admin.encode()).hexdigest(),
               PGW_RUNPOD_STOP_AT=os.environ.get("PGW_JOB_STOP_AT", ""),
               PGW_RUNPOD_SERVICE_ENV=json.dumps(step.get("service_env", {})),
               PGW_RUNPOD_PACKER=step.get("packer", "shardwise"))  # "whole": pgw pack (whole checkpoint on disk)
    logf = (res / f"provider-{model}{tag}.log").open("ab")
    prov = subprocess.Popen([py, "deploy/runpod/pod_boot.py"], cwd=PGW, env=env, stdout=logf,  # noqa: S603
                            stderr=subprocess.STDOUT)
    stop = threading.Event()
    sampler = threading.Thread(target=maskgen_progress_sampler, args=(res / f"maskgen_progress-{model}{tag}", stop),
                               daemon=True)
    sampler.start()
    try:
        url = "https://127.0.0.1:8443"
        deadline = time.time() + max(300.0, (minutes_left() - 20) * 60)
        while True:  # in short rounds, so a provider that exits (boot error) ends the step at once
            if prov.poll() is not None:
                print(f"sdk {model}: the provider exited with {prov.returncode} before it was ready "
                      f"(provider-{model}.log)", flush=True)
                return 1
            try:
                launch.wait_for_ready(url, timeout_s=60.0)
                break
            except SystemExit:
                if time.time() > deadline:
                    raise
        base = pod_boot.VARIANTS.get(model)
        key_models = [model] if base is None else [model, base]  # a variant: the exact base model on the same key
        key, _ca_pem, rec = launch.bootstrap_sdk_key(url, admin, org="pgw-bench", key_name=f"bench-{model}",
                                                    models=key_models)
        boot = json.loads((data / "state" / "boot.json").read_text())
        from pgw.modelpack.loader import ModelPack

        if base is None:
            fp = ModelPack.open(data / "packs" / model).fingerprint
        else:  # the variant's fingerprint (verified by the boot; bound to the base pack it is served from)
            from pgw.modelpack.variant import read_variant_manifest

            fp = read_variant_manifest(boot["variants"][model]).fingerprint
        (res / f"provider-{model}{tag}.json").write_text(json.dumps({"boot": boot, "fingerprint": fp,
                                                                "key_id": rec.get("key_id")}, indent=1))
        if not step.get("local_client"):
            peer_put_local(f"sdk-{model}.json", json.dumps({"url": boot["service_url"], "ca_sha256": boot["ca_sha256"],
                                                            "key": key, "fingerprint": fp}).encode())
        if step.get("external_key"):  # a second key for a client outside the data center (fetched with the results)
            ext, _, _ = launch.bootstrap_sdk_key(url, admin, org="pgw-bench", key_name=f"external-{model}",
                                                 models=key_models)
            p = res / "external-sdk.json"
            p.write_text(json.dumps({"url": boot["service_url"], "ca_sha256": boot["ca_sha256"], "key": ext,
                                     "fingerprint": fp}))
            p.chmod(0o600)
        if step.get("operator_orgs"):  # a live provider: each client org's sign-in token for /platform
            operator_tokens(step["operator_orgs"], data, res, py, boot)
        if step.get("signup"):  # onboarding for real: the client signs up through a link and makes its own key
            link = signup_link(data, py, boot)
            if link:
                peer_put_local(f"signup-{model}.json", json.dumps({"link": link}).encode())
        names = client_names()
        if step.get("local_client"):  # the client on this pod (no CPU pod): through the public address
            info = {"url": boot["service_url"], "ca_sha256": boot["ca_sha256"], "key": key, "fingerprint": fp}
            rc = sdk_client_bench(step, res, py, info, local=True)
            print(f"sdk {model}: local client rc={rc}", flush=True)
            if step.get("hold"):
                print(f"sdk {model}: holding the provider for outside clients ({minutes_left():.0f} min left)",
                      flush=True)
                while minutes_left() > 2 and prov.poll() is None:
                    time.sleep(15)
            return rc
        names = [n for n in names if n != step.get("box_client")]  # the mask box is a service, not a measured client
        if names:  # multi-DC: one client at a time, nearest first
            turns = run_turns(f"sdk-{model}", names, budget_s=float(step.get("client_budget_min", 40)) * 60)
            (res / f"sdk-{model}-turns.json").write_text(json.dumps(turns))
            return 0 if turns and all(v == "done" for v in turns.values()) else 1
        ok = peer_wait_local(f"sdk-{model}.done", timeout_s=max(60.0, (minutes_left() - 3) * 60))
        print(f"sdk {model}: client {'done' if ok else 'did not finish before the TTL'}", flush=True)
        if step.get("hold"):  # keep serving for an outside client until the TTL (or until the pod is stopped)
            print(f"sdk {model}: holding the provider for outside clients ({minutes_left():.0f} min left)", flush=True)
            while minutes_left() > 2 and prov.poll() is None:
                time.sleep(15)
        return 0 if ok else 1
    finally:
        stop.set()
        sampler.join(timeout=10)
        prov.terminate()
        try:
            prov.wait(timeout=60)
        except subprocess.TimeoutExpired:
            prov.kill()
        for name in ("service.log",):
            p = data / "logs" / name
            if p.exists():
                (res / f"{model}{tag}-{name}").write_bytes(p.read_bytes()[-20_000_000:])


MASKBOX_PORT = 8470


def box_role(step: dict[str, Any], res: Path, py: str) -> int:
    """The customer's mask box (a CPU pod, no GPU): wait for an SDK key of the customer's organisation (made by the
    laptop through the platform), serve masks (``pgw maskbox serve``, encrypted pks-v3 with the provider's GPUs on
    ciphertexts), hand the laptop a pairing string through the peer channel, run until the laptop is done."""
    model = step["model"]
    raw = peer_get(f"maskbox-key-{model}", timeout_s=max(60.0, (minutes_left() - 10) * 60))
    if raw is None:
        print("maskbox: no key from the laptop", flush=True)
        return 1
    state = Path("/workspace/maskbox")
    state.mkdir(parents=True, exist_ok=True)
    kf = state / "sdk.key"
    fd = os.open(kf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(raw.strip())
    host = os.environ.get("RUNPOD_PUBLIC_IP", "").strip()
    port = os.environ.get(f"RUNPOD_TCP_PORT_{MASKBOX_PORT}", "").strip()
    if not host or not port:
        print(f"maskbox: no public address (RUNPOD_PUBLIC_IP / RUNPOD_TCP_PORT_{MASKBOX_PORT} unset)", flush=True)
        return 1
    addr = f"{host}:{port}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_JOB_")}
    stock = str(int(step.get("box_stock_slots", 256)))
    cmd = [py, "-m", "pgw.cli", "maskbox", "serve", "--api-key-file", str(kf), "--listen", f"0.0.0.0:{MASKBOX_PORT}",
           "--advertise", addr, "--stock-slots", stock, "--segment-slots", str(int(step.get("box_segment_slots", 256))),
           "--state", str(state)]
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    logf = (res / f"maskbox-{model}.log").open("ab")
    box = subprocess.Popen(cmd, cwd=PGW, env=env, stdout=logf, stderr=subprocess.STDOUT)  # noqa: S603
    t0 = time.time()
    code = None
    try:
        while time.time() - t0 < 900 and box.poll() is None:  # the first start enrolls and makes its certificate
            r = subprocess.run([py, "-m", "pgw.cli", "maskbox", "pairing-code", "--state", str(state),  # noqa: S603
                                "--address", addr, "--expires-in", "12h", "--note", "live laptop"],
                               capture_output=True, text=True, timeout=120, cwd=PGW, env=env, check=False)
            out = r.stdout.strip().splitlines()
            code = next((x.strip() for x in out if x.strip().startswith("pgwmb1:")), None)
            if code:
                break
            time.sleep(10)
        if not code:
            print(f"maskbox: no pairing code (serve rc={box.poll()})", flush=True)
            return 1
        peer_put_remote(f"maskbox-pairing-{model}", code.encode())
        print(f"maskbox: serving at {addr}; pairing code sent to the laptop ({time.time() - t0:.0f} s)", flush=True)
        done = None
        while minutes_left() > 3 and box.poll() is None:  # until the laptop's turn is over
            names = [n for n in client_names() if n != client_name()]
            done = next((n for n in names if peer_get(f"sdk-{model}.{n}.done", timeout_s=1.0) is not None), None)
            if done:
                break
            st = subprocess.run([py, "-m", "pgw.cli", "maskbox", "status", "--state", str(state)],  # noqa: S603
                                capture_output=True, text=True, timeout=60, cwd=PGW, env=env, check=False)
            with (res / f"maskbox-status-{model}.log").open("a") as f:
                f.write(time.strftime("%H:%M:%S ") + st.stdout[-4000:] + "\n")
            time.sleep(60)
        print(f"maskbox: laptop {'done' if done else 'not done'}; serve rc={box.poll()}", flush=True)
        return 0 if done else 1
    finally:
        box.terminate()
        try:
            box.wait(timeout=60)
        except subprocess.TimeoutExpired:
            box.kill()


def cpu_sdk(step: dict[str, Any], res: Path, py: str) -> int:
    model = step["model"]
    if step.get("local_client"):  # this step's client runs on the GPU pod
        return 0
    if step.get("box_client") and client_name() == step["box_client"]:
        return box_role(step, res, py)
    raw = peer_get(f"sdk-{model}.json", timeout_s=max(60.0, (minutes_left() - 10) * 60))
    if raw is None:
        print(f"sdk {model}: the provider never published its key", flush=True)
        return 1
    info = json.loads(raw)
    return sdk_client_bench(step, res, py, info)


def sdk_client_bench(step: dict[str, Any], res: Path, py: str, info: dict[str, Any], *, local: bool = False) -> int:
    """The client library against ``info`` (url, ca_sha256, key, fingerprint): from the CPU pod, or with ``local``
    from the GPU pod itself (``local_client`` steps: same machine, through the pod's public address)."""
    model = step["model"]
    tag = step_tag(step)
    if not local and client_name() and not wait_turn(f"sdk-{model}", timeout_s=max(60.0, (minutes_left() - 5) * 60)):
        print(f"sdk {model}: no turn for {client_name()}", flush=True)
        return 1
    env = dict(os.environ, PGW_API_KEY=info["key"])
    for k in [k for k in env if k.startswith("PGW_JOB_")]:
        env.pop(k)
    if step.get("signup") and not local:  # the customer's own key, made through the sign-up link in a browser
        raw = peer_get(f"signup-{model}.json", timeout_s=300.0)
        kf = Path("/workspace/pgw-client/signup.key")
        if raw is not None:
            lf = Path("/workspace/pgw-client/signup.link")  # a file, not argv: _run prints its commands
            lf.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(json.loads(raw)["link"])
            src = _run([py, "deploy/runpod/signup_check.py", "--link-file", str(lf), "--org-name", "Pilot Co",
                        "--out", str(res / f"signup-{model}"), "--key-out", str(kf),
                        *(["--box-key-out", f"{kf}.maskbox"] if step.get("box_client") else [])],
                       res / f"signup-{model}.log", env=env, timeout=1500)
            print(f"signup check {model}: rc {src}", flush=True)
        if kf.is_file():
            env["PGW_API_KEY"] = kf.read_text().strip()
            print(f"sdk {model}: using the key made through the sign-up link", flush=True)
        else:
            print(f"sdk {model}: WARNING no sign-up key; using the provider's test key", flush=True)
        bk = Path("/workspace/pgw-client/signup.key.maskbox")
        if step.get("box_client") and bk.is_file():  # the organisation's second key, for its mask box
            peer_put_remote(f"maskbox-key-{model}", bk.read_bytes())
            pairing = peer_get(f"maskbox-pairing-{model}", timeout_s=1800.0)
            if pairing:
                env["PGW_MASK_BOX"] = pairing.decode().strip()
                print(f"sdk {model}: paired with the customer's mask box", flush=True)
            else:
                print(f"sdk {model}: WARNING the mask box sent no pairing code; local masks", flush=True)
    _run([py, "deploy/runpod/rtt_probe.py", info["url"], "--ca-sha256", info["ca_sha256"], "-n", "200"],
         res / f"rtt-{model}{tag}.log", env=env, timeout=300)
    # the raw TCP round trip (connect) of the address the client uses, and of the GPU pod's private address on
    # RunPod's global network when both pods are on it (measured for comparison; the client does not use it)
    from urllib.parse import urlsplit

    u = urlsplit(info["url"])
    internal = os.environ.get("PGW_JOB_PEER_INTERNAL", "")
    _run([py, "deploy/runpod/rtt_probe.py", "--tcp", f"public={u.hostname}:{u.port}",
          *(["--tcp", f"internal={internal}:{pod_boot.SERVICE_PORT}"] if internal else []), "-n", "200"],
         res / f"rtt-tcp-{model}{tag}.log", env=env, timeout=300)
    (res / f"client-box{tag}.json").write_text(json.dumps(client_box(), indent=1))
    _run([py, "deploy/runpod/endpoint_probe.py", info["url"], "--ca-sha256", info["ca_sha256"],
          "--out", str(res / f"endpoints-{model}{tag}.json")], res / f"endpoints-{model}{tag}.log", env=env,
         timeout=300)
    from pgw.sdk.options import SUPPORTED_MODELS
    from pgw.sdk.provisioning import PINNED_MODELS

    pin = PINNED_MODELS[model].fingerprint  # checked at launch: every sdk model has a baked pin
    if info.get("fingerprint") != pin:  # the client refuses this provider (FingerprintMismatchError): a finding
        print(f"sdk {model}: WARNING the provider's pack {str(info.get('fingerprint'))[:16]}... is not the baked pin "
              f"{str(pin)[:16]}...; the client library will refuse it", flush=True)
    tokens = int(os.environ.get("PGW_JOB_CLIENT_TOKENS") or step.get("tokens", 128)) if client_name() \
        else step.get("tokens", 128)
    base = [py, "deploy/runpod/sdk_remote_bench.py", "--model", model, "--tokens", str(tokens),
            *(["--runs", str(step["runs"])] if step.get("runs") else []),
            *(["--spec-rows", str(step["spec_rows"])] if step.get("spec_rows") else []),
            *(["--mask-scheme", step["mask_scheme"]] if step.get("mask_scheme") else []),
            "--mask-store-gb", str(step.get("mask_store_gb", 24)), "--cache", "/workspace/pgw-client",
            *[str(a) for a in step.get("bench_args", [])]]
    if step.get("draft_head"):  # an override (--extra); else the head the library ships pinned for the model
        base += ["--draft-head", step["draft_head"]]
    if model not in SUPPORTED_MODELS:  # pinned, not supported yet: the measurement-only preview (still pin-checked)
        base += ["--preview"]
    cmd = [*base, "--spec", step["spec"], "--conc", step["conc"], "--stages", step.get("stages", "setup,spec,conc"),
           "--out", str(res / f"sdk-{model}{tag}")]
    rc = _run(cmd, res / f"sdk-{model}{tag}.log", env=env, timeout=max(60.0, (minutes_left() - 3) * 60))
    for rr in step.get("reruns", []):  # the same cache and stock, another process with other process-wide switches
        if minutes_left() < 10:
            print(f"sdk {model} {rr['name']}: skipped ({minutes_left():.0f} min left)", flush=True)
            break
        rbase = [rr["model"] if a == model and rr.get("model") else a for a in base]  # another model: own cache
        cmd = [*rbase, "--spec", rr.get("spec", "off"), "--conc", rr.get("conc", step["conc"]), "--stages",
               rr["stages"], *[str(a) for a in rr.get("args", [])],
               "--out", str(res / f"sdk-{model}{tag}-{rr['name']}")]
        renv = {**env, **rr.get("env", {})}
        if rr.get("no_box"):  # the laptop alone: it makes its own masks
            renv.pop("PGW_MASK_BOX", None)
        rc |= _run(cmd, res / f"sdk-{model}{tag}-{rr['name']}.log", env=renv,
                   timeout=max(60.0, (minutes_left() - 3) * 60))
    if step.get("chat_check") and minutes_left() > 8:  # PGW Chat in a headless browser against the same provider
        crc = _run([py, "deploy/runpod/chat_check.py", "--model", model, "--out", str(res / f"chat-{model}"),
                    "--ready-timeout", str(int(max(120.0, (minutes_left() - 6) * 60)))],
                   res / f"chat-{model}.log",  # the bench's cache and state: the setup is not redone
                   env={**env, "PGW_CACHE_DIR": "/workspace/pgw-client/c", "PGW_STATE_DIR": "/workspace/pgw-client/s"},
                   timeout=max(60.0, (minutes_left() - 3) * 60))
        print(f"chat check {model}: rc {crc}", flush=True)
        rc |= crc
    if local:
        return rc
    if client_name():
        turn_done(f"sdk-{model}", rc)
    else:
        peer_put_remote(f"sdk-{model}.done", str(rc).encode())
    return rc


def client_box() -> dict[str, Any]:
    """The client machine as the mask factory and the trips see it: CPU model, usable CPUs, AMX / AVX-512."""
    flags: set[str] = set()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    except OSError:
        pass
    out: dict[str, Any] = {"cpu_model": _cpu_model(), "os_cpu_count": os.cpu_count(),
                           "affinity_cpus": len(os.sched_getaffinity(0)),
                           "flags": sorted(f for f in flags if f.startswith(("amx", "avx512")) or f == "avx2")}
    try:
        from pgw.core.cpus import available_cpus

        out["available_cpus"] = available_cpus()
    except Exception as exc:  # recorded
        out["available_cpus"] = f"{type(exc).__name__}"
    for name in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max"):
        try:
            out[name.rsplit("/", 1)[1]] = Path(name).read_text().strip()
        except OSError:
            pass
    return out


def cpu_factory_e2e(step: dict[str, Any], res: Path, py: str) -> int:
    """Client mask CPU per slot on one core of this (server) CPU at 7B / 32B / 72B decoder-layer shapes
    (``benchmarks/pks_factory_e2e.py``), round-3 switches on and off, 1024- and 256-slot segments; runs while the GPU
    pod is still packing and loading, so it costs no GPU time. ``<res>/factory_e2e.jsonl``, one JSON line per run."""
    out = res / "factory_e2e.jsonl"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_JOB_")}
    env["PYTHONPATH"] = f"{PGW / 'src'}:{PGW}"
    core = {max(os.sched_getaffinity(0))}
    rc = 0
    for model, slots, sw in step.get("runs") or FACTORY_E2E_RUNS:
        if minutes_left() < 15:
            break
        with out.open("a") as f:
            f.write(json.dumps({"run": {"model": model, "slots": slots, "switches": sw, "core": sorted(core),
                                        "cpu_model": _cpu_model()}}) + "\n")
        rc |= _run([py, "benchmarks/pks_factory_e2e.py", "--model", model, "--slots", str(slots), "--segments", "3",
                    "--prefault-gb", "2", "--tmpdir", str(res.parent)], res / "factory_e2e.log",
                   env={**env, **(MASK_ROUND3_OFF if sw == "off" else {})}, timeout=900, stdout=out, cpus=core)
    return rc


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


POD_STEPS = {("gpu", "perf"): gpu_perf, ("gpu", "lane_nic"): gpu_lane_nic, ("cpu", "lane_nic"): cpu_lane_nic,
             ("gpu", "sdk"): gpu_sdk, ("gpu", "sigmas"): gpu_sigmas,
             ("gpu", "netprobe"): gpu_netprobe, ("cpu", "netprobe"): cpu_netprobe,
             ("cpu", "sdk"): cpu_sdk, ("cpu", "factory_e2e"): cpu_factory_e2e}


def cmd_pod(args: argparse.Namespace) -> int:
    role = os.environ.get("PGW_JOB_ROLE", "cpu")
    res = Path(os.environ.get("PGW_JOB_RESULTS", "/workspace/job/results"))
    res.mkdir(parents=True, exist_ok=True)
    steps = json.loads(os.environ.get("PGW_JOB_PLAN", "[]"))
    py = sys.executable
    rcs: dict[str, int] = {}
    for i, step in enumerate(steps):
        fn = POD_STEPS.get((role, step["kind"]))
        name = f"{i}-{step['kind']}"
        if fn is None:
            continue
        if minutes_left() < 3:
            rcs[name] = -1
            break
        _progress(res, step=name, of=len(steps), rcs=rcs)
        t0 = time.time()
        try:
            rcs[name] = fn(step, res, py)
        except Exception as exc:  # recorded; the next step still runs
            print(f"step {name} failed: {type(exc).__name__}: {exc}", flush=True)
            rcs[name] = -2
        print(f"step {name}: rc {rcs[name]} in {(time.time() - t0) / 60:.1f} min", flush=True)
    _progress(res, step="done", of=len(steps), rcs=rcs)
    return 0 if all(v == 0 for v in rcs.values()) else 1


# ==================================================================================================== main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-key", help="read-only: balance, spend, pods, prices")
    sub.add_parser("plan", help="the sessions, minutes and $ (table prices; no API call)")
    p = sub.add_parser("launch", help="create a session's pods, upload the bundle")
    p.add_argument("session", choices=list(SESSIONS))
    p.add_argument("--dc", required=True, help="RunPod data center id (GPU and CPU pods both there)")
    p.add_argument("--max-usd", type=float, required=True, help="hard cap of this session (estimate at its TTL)")
    p.add_argument("--budget-usd", type=float, default=60.0, help="cap over every recorded session")
    p.add_argument("--ttl-min", type=float, default=None, help="default: the session's minutes + setup + margin")
    p.add_argument("--gpu", default=None, help=f"RunPod GPU type id (default the session's, {H100!r}); 48 GB: "
                   "'NVIDIA L40S', 'NVIDIA A40', 'NVIDIA RTX A6000' (priced live: gpuTypes securePrice)")
    p.add_argument("--gpu-count", type=int, default=None)
    p.add_argument("--price-per-hour", type=float, default=None, help="USD per GPU-hour if the API has no price")
    p.add_argument("--cpu-flavor", default=launch.DEFAULT_CPU_FLAVOR)
    p.add_argument("--no-client", action="store_true")
    p.add_argument("--client-vcpus", type=int, default=None, help="client pod vCPUs (default: the session's)")
    p.add_argument("--skip-stock-check", action="store_true",
                   help="launch although RunPod lists no Secure GPU / CPU stock in the data centre")
    p.add_argument("--clients", default=None,
                   help="multi-DC sessions (wan): name=DC[:tokens],... nearest first (empty DC = the GPU pod's)")
    p.add_argument("--steps", default=None,
                   help="run only these steps of the session (indices from 0, comma separated), e.g. --steps 2")
    p.add_argument("--global-network", action="store_true",
                   help="ask RunPod for its global (private pod-to-pod) networking on every pod, where the data "
                        "centre has it (else the pod is created without); the client measures that path's RTT too")
    p.add_argument("--extra", action="append", default=[], help="file shipped as extras/<name> (the draft head)")
    p.add_argument("--start-timeout-min", type=float, default=20.0)
    p.add_argument("--min-balance-usd", type=float, default=None,
                   help="refuse when the live account balance minus this session's estimate would fall below it")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("upload", help="retry the bundle upload of a launched session")
    p.add_argument("session")
    p.add_argument("--start-timeout-min", type=float, default=20.0)
    p = sub.add_parser("status")
    p.add_argument("session", nargs="?")
    p = sub.add_parser("log")
    p.add_argument("session")
    p.add_argument("role", help="gpu, cpu, or cpu-<client> (multi-DC sessions)")
    p.add_argument("--chars", type=int, default=6000)
    p = sub.add_parser("fetch")
    p.add_argument("session")
    p.add_argument("--out", default=None)
    p = sub.add_parser("stop")
    p.add_argument("session", nargs="?")
    p.add_argument("--all", action="store_true")
    p.add_argument("--terminate", action="store_true")
    p = sub.add_parser("datacenters", help="read-only: RunPod's data-centre catalog (pick wan locations)")
    p.add_argument("--regions", default=None, help="e.g. NORTH_AMERICA,EUROPE")
    p.add_argument("--cpu-instance", action="append", default=None,
                   help="GraphQL mode: CPU instances whose stock to list per DC (e.g. cpu5c-16-32; repeatable)")
    p.add_argument("--secure-gpu", default=None, help="also list this GPU's Secure Cloud stock per DC")
    p = sub.add_parser("wait", help="poll until the session's jobs are over, fetch the results; --terminate: then "
                       "terminate its pods and check that none is left")
    p.add_argument("session")
    p.add_argument("--terminate", action="store_true")
    p.add_argument("--timeout-min", type=float, default=None, help="default: until the session's TTL")
    p.add_argument("--poll-s", type=float, default=60.0)
    p.add_argument("--out", default=None)
    sub.add_parser("teardown-check", help="exit 1 while any pod runs")
    sub.add_parser("pod", help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None, *, api_factory: Any = RunPodAPI) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "pod":
        return cmd_pod(args)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "log":
        return cmd_log(args)
    if args.cmd == "fetch":
        return cmd_fetch(args)
    if args.cmd == "upload":
        return upload(args.session, load_state(), timeout_min=args.start_timeout_min)
    if args.cmd == "launch" and args.dry_run:
        dry_api = None
        if os.environ.get("RUNPOD_API_KEY"):  # live prices, stock and the schema check only: read-only
            try:
                dry_api = api_factory()
                dry_api.read_only = True
            except RunPodError as exc:
                print(f"note: no API for the dry run ({exc}); table prices", file=sys.stderr)
        return cmd_launch(args, dry_api)
    api = api_factory()
    if args.cmd == "check-key":
        return cmd_check_key(args, api)
    if args.cmd == "datacenters":
        return cmd_datacenters(args, api)
    if args.cmd == "launch":
        return cmd_launch(args, api)
    if args.cmd == "status":
        return cmd_status(args, api)
    if args.cmd == "wait":
        return cmd_wait(args, api)
    if args.cmd == "stop":
        if not (args.all or args.session):
            raise SystemExit("stop: name a session or --all")
        return cmd_stop(args, api)
    return cmd_teardown_check(api)


if __name__ == "__main__":
    sys.exit(main())
