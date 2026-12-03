#!/opt/pgw/bin/python
"""Instance-side steps of an AWS measurement session (run from job scripts in deploy/aws/jobs/).

    aws_job.py provider --model qwen2.5-7b-instruct --peer peer-01 [--service-env JSON] [--netprobe-port 8445]

``provider``: start the provider exactly as the RunPod provider pod does (``deploy/runpod/pod_boot.py``: pack derived
from the pinned public checkpoint, the service CA, TLS on 8443, the native trip lane over TLS 1.3 on 8444, accounts
on) but published at this instance's PRIVATE address; wait until it is ready; create a test organisation and SDK key
over loopback (attested, then pinned to the CA, ``launch.bootstrap_sdk_key``); upload the client's connection file
(URL, CA SHA-256, key, pack fingerprint, the net probe's address and nonce) to the peer object through the instance
agent's presigned PUT URL. With ``--signup-peer`` (the test kit; the platform must be on:
``PGW_PLATFORM_ENABLED=1`` in ``--service-env``) it also creates one sign-up link and puts it in that peer object.
The provider and the net probe keep running detached after this command returns. The
key is never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PGW = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "runpod"), str(HERE)]
DATA = Path("/workspace/pgw")
RUN = Path("/workspace/run")


_BOOT_WITH_PINS = """
import sys
sys.path.insert(0, "deploy/runpod")
import pod_boot
from pgw.sdk.provisioning import PINNED_MODELS
for name, pin in PINNED_MODELS.items():
    if name not in pod_boot.MODELS and name not in pod_boot.VARIANTS and not getattr(pin, "variant_of", None):
        pod_boot.MODELS[name] = (pin.hf_repo, pin.revision)
sys.exit(pod_boot.main([]))
"""


def private_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent: the kernel picks the outbound interface
        return str(s.getsockname()[0])
    finally:
        s.close()


def stop_old() -> None:
    for name in ("provider.pid", "netprobe.pid"):
        p = RUN / name
        if p.is_file():
            try:
                os.killpg(int(p.read_text()), 15)
            except (ProcessLookupError, ValueError, PermissionError):
                pass
            p.unlink()
    subprocess.run(["pkill", "-f", "pgw.cli service serve"], check=False)  # noqa: S607
    time.sleep(3)


def root_machine_step() -> bool:
    """The root part of the provider's latency profile, before the service starts: the product's own helper
    (``pgw sdk hold-idle --install``, a systemd unit) holds the CPU idle states and sets the network card's
    interrupt coalescing and socket busy polling for the whole instance. The service itself runs as uid 10001
    with no capability (``pod_boot._demote``) and can set none of them; giving it CAP_NET_ADMIN would hand a
    network-facing process the right to reconfigure the host's network, so the root step stays outside it. The
    previous values are in ``/run/pgw/net-tune.json``; ``pgw sdk hold-idle --uninstall`` puts them back."""
    if os.geteuid() != 0:
        print("provider: not root, so the root helper is not installed; the service logs the one command to run",
              flush=True)
        return False
    try:
        r = subprocess.run([sys.executable, "-m", "pgw.cli", "sdk", "hold-idle", "--install"], cwd=PGW,
                           capture_output=True, text=True, timeout=240, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"provider: root helper not installed ({exc}); the service logs the one command to run", flush=True)
        return False
    tail = " ".join((r.stdout + r.stderr).split())[-300:]
    print(f"provider: root helper pgw-idle-hold {'installed' if r.returncode == 0 else 'NOT installed'} ({tail})",
          flush=True)
    return r.returncode == 0


def cmd_provider(args: argparse.Namespace) -> int:
    import launch
    import pod_boot

    RUN.mkdir(parents=True, exist_ok=True)
    stop_old()
    root_machine_step()
    ip = private_ip()
    admin = "pgwa-" + secrets.token_urlsafe(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PGW_JOB_", "PGW_AGENT"))}
    env.update(PGW_RUNPOD_MODELS=args.model, PGW_RUNPOD_DATA=str(DATA), PGW_RUNPOD_KEY_ENV="test",
               PGW_RUNPOD_ADMIN_TOKEN_SHA256=hashlib.sha256(admin.encode()).hexdigest(),
               PGW_RUNPOD_SERVICE_ENV=args.service_env or "{}", PGW_RUNPOD_PACKER="shardwise",
               PGW_RUNPOD_PUBLIC_HOST=args.public_host or ip, PGW_RUNPOD_EXTRA_HOSTS=ip if args.public_host else "",
               RUNPOD_TCP_PORT_8443="8443", RUNPOD_TCP_PORT_8444="8444",
               RUNPOD_TCP_PORT_8442="8442",
               PGW_RUNPOD_VARIANT_TABLES="/opt/pgw-blobs", PATH="/opt/pgw/bin:" + os.environ.get("PATH", ""))
    env.pop("PGW_RUNPOD_STOP_AT", None)  # the instance's own shutdown watchdog is the TTL
    logf = (RUN / f"provider-{args.model}-{int(time.time())}.log").open("ab")
    cmd = [sys.executable, "deploy/runpod/pod_boot.py"]
    if args.model not in pod_boot.MODELS and args.model not in pod_boot.VARIANTS:
        # a model the client library pins but the provider's table does not list yet (measurement only, e.g.
        # qwen2.5-14b-instruct): the same boot with that pin's public checkpoint and revision added to the table
        cmd = [sys.executable, "-c", _BOOT_WITH_PINS]
    prov = subprocess.Popen(cmd, cwd=PGW, env=env, stdout=logf,  # noqa: S603
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (RUN / "provider.pid").write_text(str(prov.pid))
    print(f"provider: started for {args.model} at https://{ip}:8443 (log {logf.name})", flush=True)
    url = "https://127.0.0.1:8443"
    deadline = time.time() + args.ready_timeout
    while True:
        if prov.poll() is not None:
            print(f"provider exited with {prov.returncode} before it was ready", flush=True)
            return 1
        try:
            launch.wait_for_ready(url, timeout_s=60.0)
            break
        except SystemExit:
            if time.time() > deadline:
                print("provider not ready in time", flush=True)
                return 1
    base = pod_boot.VARIANTS.get(args.model)
    key_models = [args.model] if base is None else [args.model, base]
    key, _ca, rec = launch.bootstrap_sdk_key(url, admin, org="pgw-bench", key_name=f"bench-{args.model}",
                                             models=key_models)
    boot = json.loads((DATA / "state" / "boot.json").read_text())
    from pgw.modelpack.loader import ModelPack

    if base is None:
        fp = ModelPack.open(DATA / "packs" / args.model).fingerprint
    else:
        from pgw.modelpack.variant import read_variant_manifest

        fp = read_variant_manifest(boot["variants"][args.model]).fingerprint
    nonce = secrets.token_hex(16)
    nf = RUN / "netprobe.nonce"
    nf.write_text(nonce)
    nf.chmod(0o600)
    np = subprocess.Popen([sys.executable, str(HERE / "net_probe.py"), "serve", "--port", str(args.netprobe_port),  # noqa: S603
                           "--nonce-file", str(nf), "--seconds", "86400"], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, start_new_session=True)
    (RUN / "netprobe.pid").write_text(str(np.pid))
    info = {"url": boot["service_url"], "ca_sha256": boot["ca_sha256"], "key": key, "fingerprint": fp,
            "model": args.model, "host": ip, "netprobe_port": args.netprobe_port, "netprobe_nonce": nonce,
            "key_id": rec.get("key_id")}
    pf = RUN / "peer.json"
    fd = os.open(pf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(info, f)
    rc = subprocess.run([sys.executable, os.environ["PGW_AGENT"], "put", args.peer, str(pf)], check=False).returncode  # noqa: S603
    if args.signup_peer:  # the test kit: one sign-up link, as an operator sends a new customer (never printed)
        uid = pod_boot.SERVICE_UID if os.geteuid() == 0 else None
        # The link names the web listener (8442: no client-certificate request, so no browser prompt), never the
        # API port. --signup-url: the address in the link, for a browser that reaches the platform another way than
        # the clients do (https://<public ip>:8442); the keys made there still carry the service's own address
        link_url = (args.signup_url or boot.get("web_url") or boot["service_url"]).rstrip("/")
        r = subprocess.run([sys.executable, "-m", "pgw.cli", "service", "signup-link", "create",  # noqa: S603
                            "--max-uses", str(args.signup_uses), "--expires-in", "12h", "--web-url", link_url,
                            "--accounts-db", str(DATA / "state" / "accounts.db")], preexec_fn=pod_boot._demote(uid),
                           capture_output=True, text=True, timeout=120, cwd=PGW, check=False)
        link = r.stdout.strip()
        if r.returncode != 0 or "/signup#" not in link:
            print(f"sign-up link: failed ({r.stderr[-300:]})", flush=True)
            rc = rc or 1
        else:
            sf = RUN / "signup.json"
            fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"link": link, "fingerprint": fp, "model": args.model}, f)
            rc = rc or subprocess.run([sys.executable, os.environ["PGW_AGENT"], "put", args.signup_peer, str(sf)],  # noqa: S603
                                      check=False).returncode
            print(f"sign-up link: created -> {args.signup_peer}", flush=True)
    res = Path(os.environ.get("PGW_JOB_RESULT_DIR", "."))
    (res / f"provider-{args.model}.json").write_text(json.dumps({"boot": boot, "fingerprint": fp,
                                                                 "service_env": json.loads(args.service_env or "{}")},
                                                                indent=1))
    print(f"provider ready: {boot['service_url']}, pack {fp[:16]}..., connection file -> {args.peer} (rc {rc})",
          flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("provider")
    p.add_argument("--model", default="qwen2.5-7b-instruct")
    p.add_argument("--peer", required=True)
    p.add_argument("--service-env", default="")
    p.add_argument("--public-host", default="", help="the address keys carry (default: the private address)")
    p.add_argument("--netprobe-port", type=int, default=8445)
    p.add_argument("--signup-peer", default="", help="also create one sign-up link and put it in this peer object")
    p.add_argument("--signup-url", default="", help="the address written into that link (default: the service's "
                   "web listener, port 8442)")
    p.add_argument("--signup-uses", type=int, default=1, help="how many sign-ups that link allows")
    p.add_argument("--ready-timeout", type=float, default=3600.0)
    p.set_defaults(fn=cmd_provider)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
