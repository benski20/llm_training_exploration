#!/usr/bin/env python3
"""On an EC2 instance of a measurement session (deploy/aws/awsrun.py): run numbered job scripts fetched from S3.

The instance holds no AWS credentials. Its user data gives it one presigned GET URL, of its manifest: a JSON object
of presigned GET and PUT URLs for a fixed set of object names (``job-001.sh`` ..., ``job-001.log``, ``.status``,
``.result``, shared ``bundle-NN`` / ``blob-NN`` / ``peer-NN`` objects, ``heartbeat``). The agent polls for the next
job script, runs it with bash, uploads its log while it runs and its status and result directory when it ends, then
polls for the next one. So new code and new measurements reach a running instance without a relaunch and without
any inbound connection.

    instance_agent.py run                 # the loop (started by the user data)
    instance_agent.py get NAME PATH       # from a job script: download a manifest object
    instance_agent.py put NAME PATH       # upload one
    instance_agent.py wait NAME PATH SEC  # poll until the object exists (a peer file), exit 1 on timeout

Stdlib only. The URLs are secrets: never printed (errors name the object, not the URL).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ETC = Path(os.environ.get("PGW_AGENT_ETC", "/etc/pgw-agent"))
JOBS = Path(os.environ.get("PGW_AGENT_JOBS", "/opt/pgw-jobs"))
LOG_TAIL = 4 << 20


def manifest() -> dict:
    p = ETC / "manifest.json"
    if not p.is_file():
        url = (ETC / "manifest.url").read_text().strip()
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - presigned https URL from the user data
            data = r.read()
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    return json.loads(p.read_text())


def get(name: str, path: Path, m: dict | None = None) -> int:
    """HTTP status (200: written to ``path``; 404 / 403: not there yet)."""
    url = (m or manifest())["get"][name]
    tmp = path.with_name(path.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=600) as r, tmp.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(r, f, 1 << 20)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        return e.code
    except (urllib.error.URLError, OSError):
        tmp.unlink(missing_ok=True)
        return 0
    os.replace(tmp, path)
    return 200


def put(name: str, path: Path | bytes, m: dict | None = None) -> int:
    url = (m or manifest())["put"][name]
    try:
        if isinstance(path, bytes):
            req = urllib.request.Request(url, data=path, method="PUT")  # noqa: S310
            with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310
                return r.status
        size = path.stat().st_size
        with path.open("rb") as f:
            req = urllib.request.Request(url, data=f, method="PUT", headers={"Content-Length": str(size)})  # noqa: S310
            with urllib.request.urlopen(req, timeout=3600) as r:  # noqa: S310
                return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def console(msg: str) -> None:
    line = f"pgw-agent {time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open("/dev/console", "w") as f:
            f.write(line + "\n")
    except OSError:
        pass


def heartbeat(m: dict, state: dict) -> None:
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = -1.0
    body = {"t": time.time(), "load1": round(load, 2), "uptime_s": round(time.time() - state["t0"]), **state}
    try:
        st = os.statvfs("/")
        body["disk_free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 1)
    except OSError:
        pass
    put("heartbeat", json.dumps(body).encode(), m)


def run_job(m: dict, n: int, script: Path, state: dict) -> None:
    res = JOBS / f"job-{n:03d}-result"
    res.mkdir(parents=True, exist_ok=True)
    log = JOBS / f"job-{n:03d}.log"
    env = dict(os.environ, PGW_JOB_N=str(n), PGW_JOB_RESULT_DIR=str(res), PGW_AGENT=str(Path(__file__).resolve()),
               HOME=os.environ.get("HOME") or "/root")
    t0 = time.time()
    with log.open("ab") as lf:
        proc = subprocess.Popen(["/bin/bash", str(script)], stdout=lf, stderr=subprocess.STDOUT,  # noqa: S603
                                stdin=subprocess.DEVNULL, env=env, cwd=str(JOBS), start_new_session=True)
    stop = threading.Event()

    def ship() -> None:
        while not stop.wait(20.0):
            data = log.read_bytes()[-LOG_TAIL:]
            put(f"job-{n:03d}.log", data, m)
            heartbeat(m, {**state, "job": n, "job_running_s": round(time.time() - t0)})

    th = threading.Thread(target=ship, daemon=True)
    th.start()
    rc = proc.wait()
    stop.set()
    th.join(timeout=60)
    put(f"job-{n:03d}.log", log.read_bytes()[-(64 << 20):], m)
    if any(res.iterdir()):
        tgz = JOBS / f"job-{n:03d}-result.tgz"
        with tarfile.open(tgz, "w:gz", compresslevel=6) as tf:
            tf.add(res, arcname=f"job-{n:03d}")
        code = put(f"job-{n:03d}.result", tgz, m)
        console(f"job {n}: result upload HTTP {code} ({tgz.stat().st_size} bytes)")
    put(f"job-{n:03d}.status", json.dumps({"rc": rc, "seconds": round(time.time() - t0, 1),
                                           "ended": time.time()}).encode(), m)
    console(f"job {n}: rc {rc} in {time.time() - t0:.0f} s")


def run() -> int:
    JOBS.mkdir(parents=True, exist_ok=True)
    m = None
    for _ in range(60):
        try:
            m = manifest()
            break
        except (urllib.error.URLError, OSError, ValueError) as e:
            console(f"manifest not fetched yet ({type(e).__name__})")
            time.sleep(5)
    if m is None:
        console("no manifest: giving up")
        return 1
    state = {"t0": time.time(), "role": m.get("role"), "stop_at": m.get("stop_at")}
    console(f"role {m.get('role')}: manifest ok, {m['jobs']} job slots")
    done_file = JOBS / "done.txt"
    start = int(done_file.read_text()) + 1 if done_file.is_file() else 1
    for n in range(start, int(m["jobs"]) + 1):
        script = JOBS / f"job-{n:03d}.sh"
        last = 0.0
        while get(f"job-{n:03d}.sh", script, m) != 200:
            if time.time() - last > 45:
                heartbeat(m, {**state, "waiting_for": n})
                last = time.time()
            time.sleep(4)
        console(f"job {n}: start")
        run_job(m, n, script, state)
        done_file.write_text(str(n))
    console("all job slots used")
    while True:
        heartbeat(m, {**state, "waiting_for": None})
        time.sleep(60)


def main(argv: list[str]) -> int:
    if argv[:1] == ["run"]:
        return run()
    if argv[:1] == ["get"] and len(argv) == 3:
        code = get(argv[1], Path(argv[2]))
        if code != 200:
            print(f"get {argv[1]}: HTTP {code}", file=sys.stderr)
        return 0 if code == 200 else 1
    if argv[:1] == ["put"] and len(argv) == 3:
        code = put(argv[1], Path(argv[2]))
        if code != 200:
            print(f"put {argv[1]}: HTTP {code}", file=sys.stderr)
        return 0 if code == 200 else 1
    if argv[:1] == ["wait"] and len(argv) == 4:
        end = time.time() + float(argv[3])
        while time.time() < end:
            if get(argv[1], Path(argv[2])) == 200:
                return 0
            time.sleep(5)
        print(f"wait {argv[1]}: not there after {argv[3]} s", file=sys.stderr)
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
