#!/usr/bin/env python3
"""EC2 measurement sessions driven only through the EC2 API and S3 (deploy/aws/README.md).

For a session that cannot open a connection to an instance (no SSH, no instance IPs): instances get their work as
numbered job scripts in an S3 bucket and send logs and results back there, all through presigned URLs. No AWS
credential ever reaches an instance.

    export PGW_AWS_ENV_FILE=/path/to/env.sh    # a shell file exporting AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY /
                                               # AWS_DEFAULT_REGION (sourced in a subprocess; values never printed);
                                               # without it boto3's own credential chain is used
    python deploy/aws/awsrun.py init                      # bucket pgw-test-<random>, security group (members only)
    python deploy/aws/awsrun.py bundle [--extra FILE]     # pgw/ as git sees it -> bundle-NN (prints NN)
    python deploy/aws/awsrun.py blob FILE                 # any large file -> blob-NN
    python deploy/aws/awsrun.py launch c1 --type c7i.8xlarge --az us-east-2a --ttl-min 120 --max-usd 3
    python deploy/aws/awsrun.py job c1 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=cpu
    python deploy/aws/awsrun.py status                    # tagged instances, $ so far, each role's heartbeat and jobs
    python deploy/aws/awsrun.py log c1 [N]                # a job's log (default: the newest)
    python deploy/aws/awsrun.py fetch c1 N DEST           # a job's result directory
    python deploy/aws/awsrun.py console c1                # EC2 console output (boot problems)
    python deploy/aws/awsrun.py terminate c1 | terminate-all
    python deploy/aws/awsrun.py cleanup                   # empty and delete the bucket, delete the security group

The test kit (TEST-IN-THE-MORNING.md): a provider with the platform and a same-zone client set up as a customer's,
PGW Chat and the OpenAI-compatible endpoint behind one TLS port with an access token:

    python deploy/aws/awsrun.py demo-up [--allow-cidr a.b.c.d/32]   # launch, wait, print how to reach it
    python deploy/aws/awsrun.py demo-open --allow-cidr a.b.c.d/32   # open the client's TLS port to one address
    python deploy/aws/awsrun.py demo-status                         # up?, minutes left, cost, a 20-token speed test
    python deploy/aws/awsrun.py demo-down                           # terminate and delete everything, verify

Safety: every instance is tagged ``Project=pgw-test`` and ``Owner=$PGW_AWS_OWNER`` (default ``client-eng``; each
owner has its own state file, bucket, security group and limits), launched with
``InstanceInitiatedShutdownBehavior=terminate`` and a ``shutdown -h +TTL`` in its user data (TTL at most 150 min),
so it terminates itself whatever happens here. ``status`` / ``terminate`` / ``terminate-all`` / ``cleanup`` only
ever touch instances that carry both tags. ``launch`` refuses when the estimate (price x TTL) would take the night's
total over ``--budget-usd`` or when more than one GPU or two client instances
would be up. Presigned URLs and credentials are never printed or written outside the state file (0600).
"""

from __future__ import annotations

import argparse
import base64
import gzip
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
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PGW = HERE.parents[1]
#: Who these resources belong to: every instance, volume, security group and placement group carries
#: ``Project=pgw-test`` and ``Owner=<PGW_AWS_OWNER>``, and status / terminate / cleanup only ever act on resources
#: with BOTH tags (and on the bucket named in this owner's state file), so two people sharing an account cannot
#: touch each other's. Each owner has its own state file, bucket, security group and limits.
OWNER = os.environ.get("PGW_AWS_OWNER") or "client-eng"
STATE_FILE = Path(os.environ.get("PGW_AWS_STATE") or Path.home() / ".pgw" / "aws" / (
    "state.json" if OWNER == "client-eng" else f"state-{OWNER}.json"))
TAG = {"Key": "Project", "Value": "pgw-test"}
OWNER_TAG = {"Key": "Owner", "Value": OWNER}
TAGS = [TAG, OWNER_TAG]
#: On-demand Linux prices in us-east-2, $/h (2026-12-01; README.md names the sources).
PRICES = {"p5.4xlarge": 6.88,
          "g7e.4xlarge": 3.9982, "g7e.2xlarge": 3.3631, "g6e.4xlarge": 3.0042, "g6e.2xlarge": 2.2421,
          "g6e.xlarge": 1.861, "g5.2xlarge": 1.212, "g6.2xlarge": 0.9776, "c7i.8xlarge": 1.428, "c7i.4xlarge": 0.714,
          "c7i.2xlarge": 0.357, "c8i.8xlarge": 1.4994, "c8i.4xlarge": 0.7497, "c8a.8xlarge": 1.7243,
          "c8in.8xlarge": 2.1773, "c6in.8xlarge": 1.8144, "m7i.8xlarge": 1.6128, "m8i.8xlarge": 1.6934,
          "r7i.8xlarge": 2.1168}
AMI_PARAMS = {
    "gpu": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id",
    "gpu22": "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id",
    "cpu": "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id",
    # Amazon Linux 2023, as the customer template uses (a fresh-server test of deploy/aws/customer/bootstrap.sh)
    "al2023": "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64",
}
MAX_TTL_MIN = 150
JOB_SLOTS = 200
SHARED = [*(f"bundle-{i:02d}" for i in range(1, 41)), *(f"blob-{i:02d}" for i in range(1, 9)),
          *(f"peer-{i:02d}" for i in range(1, 100))]
URL_TTL_S = 7 * 24 * 3600  # the longest a signed link may live; an instance kept alive past it loses its job channel


def load_state() -> dict[str, Any]:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text())
    return {"launches": [], "roles": {}, "bundles": 0, "blobs": 0}


def save_state(st: dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(STATE_FILE.with_suffix(".tmp"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(STATE_FILE.with_suffix(".tmp"), STATE_FILE)


def session() -> Any:
    import boto3

    envf = os.environ.get("PGW_AWS_ENV_FILE")
    if not envf:
        return boto3.Session()
    out = subprocess.run(["/bin/bash", "-c", '. "$1" >/dev/null 2>&1; env -0', "x", envf],  # noqa: S603
                         capture_output=True, check=True).stdout
    kv = dict(x.split("=", 1) for x in out.decode().split("\0") if "=" in x)
    return boto3.Session(aws_access_key_id=kv["AWS_ACCESS_KEY_ID"], aws_secret_access_key=kv["AWS_SECRET_ACCESS_KEY"],
                         aws_session_token=kv.get("AWS_SESSION_TOKEN"),
                         region_name=kv.get("AWS_DEFAULT_REGION") or "us-east-2")


def clients() -> tuple[Any, Any, Any]:
    from botocore.config import Config

    s = session()
    region = s.region_name or "us-east-2"
    s3 = s.client("s3", region_name=region, endpoint_url=f"https://s3.{region}.amazonaws.com",
                  config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}))
    return s.client("ec2", region_name=region), s3, s.client("ssm", region_name=region)


def tagged_instances(ec2: Any, *, live_only: bool = True) -> list[dict[str, Any]]:
    out = []
    flt = [{"Name": f"tag:{TAG['Key']}", "Values": [TAG["Value"]]},
           {"Name": f"tag:{OWNER_TAG['Key']}", "Values": [OWNER_TAG["Value"]]}]
    for page in ec2.get_paginator("describe_instances").paginate(Filters=flt):
        for r in page["Reservations"]:
            for i in r["Instances"]:
                if not live_only or i["State"]["Name"] not in ("terminated",):
                    out.append(i)
    return out


def tag_of(i: dict[str, Any], key: str) -> str:
    return next((t["Value"] for t in i.get("Tags", []) if t["Key"] == key), "")


def spent(st: dict[str, Any], now: float | None = None) -> float:
    now = now or time.time()
    return sum(L["price"] * (min(L.get("ended") or now, L["stop_at"]) - L["t"]) / 3600 for L in st["launches"])


# ------------------------------------------------------------------------------------------------- commands
def cmd_init(args: argparse.Namespace) -> int:
    ec2, s3, _ = clients()
    st = load_state()
    region = ec2.meta.region_name
    if not st.get("bucket"):
        name = "pgw-test-" + secrets.token_hex(8)
        s3.create_bucket(Bucket=name, **({} if region == "us-east-1" else
                                         {"CreateBucketConfiguration": {"LocationConstraint": region}}))
        st["bucket"] = name
        save_state(st)
        try:
            s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration={
                "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True})
            print("bucket: created, public access blocked explicitly")
        except Exception as e:
            print(f"bucket: created (PutPublicAccessBlock not permitted: {type(e).__name__}; S3's default for new "
                  "buckets blocks public access and disables ACLs)")
    if not st.get("sg"):
        vpc = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"][0]["VpcId"]
        sg = ec2.create_security_group(GroupName="pgw-test-" + secrets.token_hex(4), VpcId=vpc,
                                       Description="pgw measurement: traffic between members only",
                                       TagSpecifications=[{"ResourceType": "security-group", "Tags": TAGS}])["GroupId"]
        ec2.authorize_security_group_ingress(GroupId=sg, IpPermissions=[
            {"IpProtocol": "-1", "UserIdGroupPairs": [{"GroupId": sg}]}])
        st["sg"], st["vpc"] = sg, vpc
        save_state(st)
        print("security group: created (ingress from its own members only)")
    if args.placement_group and not st.get("pg"):
        name = "pgw-test-" + secrets.token_hex(4)
        try:
            ec2.create_placement_group(GroupName=name, Strategy="cluster",
                                       TagSpecifications=[{"ResourceType": "placement-group", "Tags": TAGS}])
        except Exception as e:
            print(f"placement group: tagged create refused ({type(e).__name__}); creating it untagged")
            ec2.create_placement_group(GroupName=name, Strategy="cluster")
        st["pg"] = name
        save_state(st)
        print("placement group: created (cluster)")
    print(f"ready: bucket pgw-test-..., security group {st['sg'][:6]}..., region {region}")
    return 0


def build_bundle(extras: list[Path]) -> bytes:
    """``pgw/`` as git sees it (tracked and new files, working-tree content), plus ``extras/<name>``."""
    files = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
                           cwd=PGW, check=True, capture_output=True).stdout
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for n in sorted(n for n in files.decode().split("\0") if n):
            p = PGW / n
            if p.is_file() and not p.is_symlink():
                tf.add(p, arcname=n, recursive=False)
        for e in extras:
            tf.add(e, arcname=f"extras/{e.name}", recursive=False)
    return buf.getvalue()


def cmd_bundle(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    if args.file:
        data = Path(args.file).read_bytes()
    else:
        data = build_bundle([Path(e) for e in args.extra])
    # same object name, new content: queued update jobs that name it pick up the newer code
    if getattr(args, "replace", False):
        name = args.replace
    else:
        st["bundles"] += 1
        name = f"bundle-{st['bundles']:02d}"
    s3.put_object(Bucket=st["bucket"], Key=f"shared/{name}", Body=data)
    save_state(st)
    print(f"{name}: {len(data) / 1e6:.1f} MB, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


def cmd_blob(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    st["blobs"] += 1
    name = f"blob-{st['blobs']:02d}"
    s3.upload_file(args.file, st["bucket"], f"shared/{name}")
    st.setdefault("blob_names", {})[name] = Path(args.file).name
    save_state(st)
    print(f"{name}: {Path(args.file).name}, {Path(args.file).stat().st_size / 1e6:.1f} MB")
    return 0


def make_manifest(s3: Any, bucket: str, role: str, stop_at: float) -> dict[str, Any]:
    def url(op: str, key: str) -> str:
        return s3.generate_presigned_url(op, Params={"Bucket": bucket, "Key": key}, ExpiresIn=URL_TTL_S)

    get = {n: url("get_object", f"shared/{n}") for n in SHARED}
    put = {n: url("put_object", f"shared/{n}") for n in SHARED if n.startswith("peer-")}
    for i in range(1, JOB_SLOTS + 1):
        get[f"job-{i:03d}.sh"] = url("get_object", f"{role}/job-{i:03d}.sh")
        for suffix in ("log", "status", "result"):
            put[f"job-{i:03d}.{suffix}"] = url("put_object", f"{role}/job-{i:03d}.{suffix}")
    put["heartbeat"] = url("put_object", f"{role}/heartbeat")
    return {"role": role, "jobs": JOB_SLOTS, "stop_at": stop_at, "get": get, "put": put}


def user_data(manifest_url: str, ttl_min: int, ssh_pubkey: str = "") -> bytes:
    agent = base64.b64encode(gzip.compress((HERE / "instance_agent.py").read_bytes(), 9)).decode()
    ssh = ""
    if ssh_pubkey:  # the owner's own public key (demo-up): log in as ubuntu; port 22 is opened for one address only
        if "\n" in ssh_pubkey.strip() or "'" in ssh_pubkey or not ssh_pubkey.startswith(("ssh-", "ecdsa-", "sk-")):
            raise SystemExit("--ssh-pubkey: expected one OpenSSH public key line")
        ssh = ("install -d -m 700 -o ubuntu -g ubuntu /home/ubuntu/.ssh\n"
               f"echo '{ssh_pubkey.strip()}' >> /home/ubuntu/.ssh/authorized_keys\n"
               "chown ubuntu:ubuntu /home/ubuntu/.ssh/authorized_keys; chmod 600 /home/ubuntu/.ssh/authorized_keys\n")
    script = f"""#!/bin/bash
shutdown -h +{ttl_min}
echo "pgw-agent: watchdog armed, shutdown in {ttl_min} min" > /dev/console
umask 077
mkdir -p /etc/pgw-agent /opt/pgw-agent /opt/pgw-jobs
cat > /etc/pgw-agent/manifest.url <<'PGWEOF'
{manifest_url}
PGWEOF
base64 -d <<'PGWEOF' | gunzip > /opt/pgw-agent/instance_agent.py
{agent}
PGWEOF
umask 022
{ssh}export HOME=/root
nohup python3 /opt/pgw-agent/instance_agent.py run >> /var/log/pgw-agent.log 2>&1 &
"""
    data = gzip.compress(script.encode(), 9)
    if len(data) > 16000:
        raise SystemExit("user data too large")
    return data


def cmd_launch(args: argparse.Namespace) -> int:
    ec2, s3, ssm = clients()
    st = load_state()
    if not st.get("bucket") or not st.get("sg"):
        raise SystemExit("run init first")
    if args.role in st["roles"]:
        raise SystemExit(f"role {args.role} was used already: pick a new name (its job numbers start at 1)")
    if args.type not in PRICES:
        raise SystemExit(f"no price for {args.type}")
    if not 5 <= args.ttl_min <= MAX_TTL_MIN:
        raise SystemExit(f"--ttl-min must be 5..{MAX_TTL_MIN}")
    is_gpu = args.type.startswith("g")
    live = tagged_instances(ec2)
    n_gpu = sum(1 for i in live if i["InstanceType"].startswith("g"))
    n_cpu = len(live) - n_gpu
    max_gpu = int(os.environ.get("PGW_AWS_MAX_GPU") or 1)  # more than one only when the quota and the plan allow
    if (is_gpu and n_gpu >= max_gpu) or (not is_gpu and n_cpu >= 2):
        raise SystemExit(f"refused: {n_gpu} GPU and {n_cpu} client instances are up (limit {max_gpu} and 2)")
    est = PRICES[args.type] * args.ttl_min / 60
    total = spent(st)
    if est > args.max_usd or total + est > args.budget_usd:
        raise SystemExit(f"refused: estimate ${est:.2f} (limit {args.max_usd}), night total would be "
                         f"${total + est:.2f} (budget {args.budget_usd})")
    ami = ssm.get_parameter(Name=AMI_PARAMS[args.ami or ("gpu" if is_gpu else "cpu")])["Parameter"]["Value"]
    image = ec2.describe_images(ImageIds=[ami])["Images"][0]
    subnets = {x["AvailabilityZone"]: x for x in ec2.describe_subnets(
        Filters=[{"Name": "default-for-az", "Values": ["true"]}])["Subnets"]}
    zones = args.az.split(",")
    subnet = subnets[zones[0]]
    stop_at = time.time() + args.ttl_min * 60
    man = make_manifest(s3, st["bucket"], args.role, stop_at)
    s3.put_object(Bucket=st["bucket"], Key=f"{args.role}/manifest.json", Body=json.dumps(man).encode())
    murl = s3.generate_presigned_url("get_object", Params={"Bucket": st["bucket"], "Key": f"{args.role}/manifest.json"},
                                     ExpiresIn=URL_TTL_S)
    tags = [*TAGS, {"Key": "Name", "Value": f"pgw-test-{args.role}"}, {"Key": "PgwRole", "Value": args.role}]
    spec: dict[str, Any] = dict(
        ImageId=ami, InstanceType=args.type, MinCount=1, MaxCount=1,
        UserData=user_data(murl, args.ttl_min, getattr(args, "ssh_pubkey", "") or ""),
        InstanceInitiatedShutdownBehavior="terminate",
        NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet["SubnetId"],
                            "Groups": [st["sg"], *(getattr(args, "extra_groups", None) or [])],
                            "AssociatePublicIpAddress": True}],  # outbound only: the group admits members only
        BlockDeviceMappings=[{"DeviceName": image["RootDeviceName"], "Ebs": {
            "VolumeSize": args.disk_gb, "VolumeType": "gp3", "Iops": 6000, "Throughput": args.disk_mbps,
            "DeleteOnTermination": True}}],
        MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
        TagSpecifications=[{"ResourceType": "instance", "Tags": tags}, {"ResourceType": "volume", "Tags": TAGS}])
    if args.placement:
        if not st.get("pg"):
            raise SystemExit("no placement group: init --placement-group first")
        spec["Placement"] = {"GroupName": st["pg"]}
    if args.dry_run:
        print(f"dry run: {args.type} in {args.az} ({subnet['AvailabilityZoneId']}), AMI {image['Name']}, "
              f"{args.disk_gb} GB gp3, TTL {args.ttl_min} min, estimate ${est:.2f}, night total so far ${total:.2f}")
        return 0
    inst = None
    for az in zones:  # the first zone with capacity
        spec["NetworkInterfaces"][0]["SubnetId"] = subnets[az]["SubnetId"]
        try:
            inst = ec2.run_instances(**spec)["Instances"][0]
        except Exception as e:
            if "InsufficientInstanceCapacity" not in str(e):
                raise
            print(f"{az}: no {args.type} capacity right now")
            continue
        args.az, subnet = az, subnets[az]
        break
    if inst is None:
        print("nothing launched")
        return 3
    st["roles"][args.role] = {"instance": inst["InstanceId"], "type": args.type, "az": args.az, "jobs": 0,
                              "private_ip": inst.get("PrivateIpAddress"), "ami": image["Name"],
                              "placement_group": bool(args.placement)}
    st["launches"].append({"role": args.role, "instance": inst["InstanceId"], "type": args.type,
                           "price": PRICES[args.type], "t": time.time(), "stop_at": stop_at + 120, "ended": None})
    save_state(st)
    print(f"launched {args.role}: {args.type} in {args.az} ({subnet['AvailabilityZoneId']}), AMI {image['Name']}, "
          f"private {inst.get('PrivateIpAddress')}, self-terminates in {args.ttl_min} min; estimate ${est:.2f}, "
          f"night total at most ${total + est:.2f}")
    return 0


def cmd_job(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    role = st["roles"][args.role]
    # single quotes: the value reaches the job as given ($ and backquotes are not expanded when it is exported)
    head = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in (x.split("=", 1) for x in args.var))
    body = Path(args.script).read_text()
    if body.startswith("#!"):
        first, _, rest = body.partition("\n")
        body = first + "\n" + head + rest
    else:
        body = head + body
    role["jobs"] += 1
    n = role["jobs"]
    s3.put_object(Bucket=st["bucket"], Key=f"{args.role}/job-{n:03d}.sh", Body=body.encode())
    role.setdefault("job_names", {})[str(n)] = Path(args.script).name + (" " + " ".join(args.var) if args.var else "")
    save_state(st)
    print(f"{args.role} job {n}: {Path(args.script).name}")
    return 0


def _obj(s3: Any, bucket: str, key: str) -> bytes | None:
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except s3.exceptions.NoSuchKey:
        return None


def cmd_status(args: argparse.Namespace) -> int:
    ec2, s3, _ = clients()
    st = load_state()
    live = tagged_instances(ec2, live_only=False)
    by_id = {i["InstanceId"]: i for i in live}
    now = time.time()
    for L in st["launches"]:  # close the books on instances that are gone
        i = by_id.get(L["instance"])
        if L.get("ended") is None and (i is None or i["State"]["Name"] in ("terminated", "shutting-down")):
            L["ended"] = now
    save_state(st)
    n_live = 0
    for i in live:
        state = i["State"]["Name"]
        n_live += state != "terminated"
        role = tag_of(i, "PgwRole")
        L = next((x for x in st["launches"] if x["instance"] == i["InstanceId"]), None)
        left = f", self-terminates in {(L['stop_at'] - 120 - now) / 60:.0f} min" if L and state == "running" else ""
        print(f"{role:8s} {i['InstanceType']:12s} {state:13s} {i['Placement']['AvailabilityZone']} "
              f"private {i.get('PrivateIpAddress', '-')}{left}")
    print(f"tagged instances not terminated: {n_live}; spent so far about ${spent(st):.2f} "
          f"(instances only; EBS and S3 add cents)")
    if st.get("bucket"):
        for role, r in st["roles"].items():
            hb = _obj(s3, st["bucket"], f"{role}/heartbeat")
            if hb:
                h = json.loads(hb)
                print(f"  {role}: heartbeat {now - h['t']:.0f} s ago, load {h.get('load1')}, disk free "
                      f"{h.get('disk_free_gb')} GB, " + (f"running job {h['job']} for {h.get('job_running_s')} s"
                                                         if h.get("job") else f"waiting for job {h.get('waiting_for')}"))  # noqa: E501
            else:
                print(f"  {role}: no heartbeat yet")
            for n in range(max(1, r["jobs"] - args.last + 1), r["jobs"] + 1):
                s = _obj(s3, st["bucket"], f"{role}/job-{n:03d}.status")
                print(f"    job {n} ({r.get('job_names', {}).get(str(n), '?')}): "
                      + (json.dumps(json.loads(s)) if s else "not finished"))
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    n = args.n or st["roles"][args.role]["jobs"]
    data = _obj(s3, st["bucket"], f"{args.role}/job-{n:03d}.log")
    if data is None:
        print(f"{args.role} job {n}: no log yet")
        return 1
    text = data.decode(errors="replace")
    if args.out:
        Path(args.out).write_text(text)
        print(f"{len(text)} chars -> {args.out}")
    else:
        print("\n".join(text.splitlines()[-args.tail:]))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    """Poll until job N of the role (default: its newest) has ended, then print its status and log tail."""
    _, s3, _ = clients()
    st = load_state()
    n = args.n or st["roles"][args.role]["jobs"]
    end = time.time() + args.timeout
    while time.time() < end:
        s = _obj(s3, st["bucket"], f"{args.role}/job-{n:03d}.status")
        if s:
            print(f"{args.role} job {n}: {json.dumps(json.loads(s))}")
            break
        time.sleep(8)
    else:
        print(f"{args.role} job {n}: still running after {args.timeout:.0f} s")
    data = _obj(s3, st["bucket"], f"{args.role}/job-{n:03d}.log")
    print("\n".join((data or b"").decode(errors="replace").splitlines()[-args.tail:]))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    data = _obj(s3, st["bucket"], f"{args.role}/job-{args.n:03d}.result")
    if data is None:
        print(f"{args.role} job {args.n}: no result")
        return 1
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(dest, filter="data")
    log = _obj(s3, st["bucket"], f"{args.role}/job-{args.n:03d}.log")
    if log:
        (dest / f"job-{args.n:03d}" / "job.log").write_bytes(log)
    print(f"{args.role} job {args.n}: {len(data) / 1e6:.1f} MB -> {dest}/job-{args.n:03d}")
    return 0


def cmd_console(args: argparse.Namespace) -> int:
    ec2, _, _ = clients()
    st = load_state()
    out = ec2.get_console_output(InstanceId=st["roles"][args.role]["instance"], Latest=True).get("Output", "")
    lines = [x for x in out.splitlines() if not args.grep or args.grep in x]
    print("\n".join(lines[-args.tail:]))
    return 0


def _terminate(ec2: Any, st: dict[str, Any], only_role: str | None) -> int:
    ids = [i["InstanceId"] for i in tagged_instances(ec2)
           if i["State"]["Name"] != "shutting-down" and (only_role is None or tag_of(i, "PgwRole") == only_role)]
    if ids:
        ec2.terminate_instances(InstanceIds=ids)  # ids come from the tag filter only
    for L in st["launches"]:
        if L["instance"] in ids and L.get("ended") is None:
            L["ended"] = time.time()
    save_state(st)
    print(f"terminated {len(ids)} tagged instance(s)")
    return 0


def cmd_terminate(args: argparse.Namespace) -> int:
    ec2, _, _ = clients()
    return _terminate(ec2, load_state(), args.role)


def cmd_terminate_all(args: argparse.Namespace) -> int:
    ec2, _, _ = clients()
    _terminate(ec2, load_state(), None)
    left: list[dict[str, Any]] = []
    for n in range(int(getattr(args, "wait_min", 7) * 6)):  # a GPU instance can take ten minutes to shut down
        left = [i for i in tagged_instances(ec2)]
        if not left:
            print("verified: zero tagged instances remain")
            return 0
        if n % 6 == 5:
            print(f"  waiting for {len(left)} instance(s) to finish shutting down (not billed any more) ...",
                  flush=True)
        time.sleep(10)
    print(f"WARNING: {len(left)} tagged instance(s) not terminated yet: "
          + ", ".join(i["State"]["Name"] for i in left))
    return 1


def cmd_cleanup(args: argparse.Namespace) -> int:
    ec2, s3, _ = clients()
    st = load_state()
    if tagged_instances(ec2):
        raise SystemExit("refused: tagged instances still exist (terminate-all first)")
    if st.get("bucket"):
        n = 0
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=st["bucket"]):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            for k in keys:  # one by one: DeleteObject is permitted, the batch call may not be
                s3.delete_object(Bucket=st["bucket"], Key=k["Key"])
            n += len(keys)
        s3.delete_bucket(Bucket=st["bucket"])
        print(f"bucket deleted ({n} objects)")
        st["bucket"] = None
    if st.get("pg"):
        for attempt in range(12):
            try:
                ec2.delete_placement_group(GroupName=st["pg"])  # the name recorded at creation (pgw-test-...)
                print("placement group deleted")
                st["pg"] = None
                break
            except Exception as e:
                if attempt == 11:
                    print(f"placement group not deleted: {type(e).__name__}")
                time.sleep(10)
    for key in ("sg_client", "sg"):
        if not st.get(key):
            continue
        for attempt in range(12):
            try:
                ec2.delete_security_group(GroupId=st[key])
                print("security group deleted")
                st[key] = None
                break
            except Exception as e:
                if attempt == 11:
                    print(f"security group not deleted: {type(e).__name__}")
                time.sleep(10)
    save_state(st)
    print(f"spent tonight about ${spent(st):.2f} (instances)")
    return 0


def cmd_retag(args: argparse.Namespace) -> int:
    """Add the Owner tag to this state file's own resources (those created before the tag existed)."""
    ec2, _, _ = clients()
    st = load_state()
    ids = [L["instance"] for L in st["launches"] if L.get("ended") is None]
    live = []
    if ids:
        for r in ec2.describe_instances(InstanceIds=ids)["Reservations"]:
            live += [i["InstanceId"] for i in r["Instances"] if i["State"]["Name"] in ("pending", "running")]
    res = [*live, *([st["sg"]] if st.get("sg") else [])]
    if live:
        vols = ec2.describe_volumes(Filters=[{"Name": "attachment.instance-id", "Values": live}])["Volumes"]
        res += [v["VolumeId"] for v in vols]
    if st.get("pg"):
        res += [g["GroupId"] for g in ec2.describe_placement_groups(GroupNames=[st["pg"]])["PlacementGroups"]]
    if res:
        ec2.create_tags(Resources=res, Tags=TAGS)
    print(f"tagged {len(res)} resource(s) of this state file with Owner={OWNER}")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    """Replace a queued job script that the instance has not fetched yet with a no-op."""
    _, s3, _ = clients()
    st = load_state()
    s3.put_object(Bucket=st["bucket"], Key=f"{args.role}/job-{args.n:03d}.sh", Body=b"#!/bin/bash\necho cancelled\n")
    st["roles"][args.role].setdefault("job_names", {})[str(args.n)] = "cancelled"
    save_state(st)
    print(f"{args.role} job {args.n}: replaced by a no-op (no effect if it had started)")
    return 0


def cmd_extend(args: argparse.Namespace) -> int:
    """Queue a job that re-arms the instance's shutdown watchdog to ``minutes`` from when the job runs (at most
    150; the job waits its turn in the role's queue) and book the extra time."""
    if not 5 <= args.minutes <= MAX_TTL_MIN:
        raise SystemExit(f"minutes must be 5..{MAX_TTL_MIN}")
    st = load_state()
    L = next(x for x in reversed(st["launches"]) if x["role"] == args.role)
    new_stop = time.time() + args.minutes * 60 + 120
    extra = PRICES[L["type"]] * max(0.0, new_stop - L["stop_at"]) / 3600
    if spent(st) + extra > args.budget_usd:
        raise SystemExit(f"refused: the extension (${extra:.2f}) would pass the budget")
    tmp = STATE_FILE.parent / "extend.sh"
    tmp.write_text(f"#!/bin/bash\nshutdown -c; shutdown -h +{args.minutes}\n"
                   f"echo 'watchdog re-armed: {args.minutes} min'\n")
    cmd_job(argparse.Namespace(role=args.role, script=str(tmp), var=[]))
    st = load_state()
    L = next(x for x in reversed(st["launches"]) if x["role"] == args.role)
    L["stop_at"] = max(L["stop_at"], new_stop)  # an upper bound: the job may run a little later
    save_state(st)
    print(f"{args.role}: watchdog extension queued (+${extra:.2f} at most)")
    return 0


def cmd_peer_rm(args: argparse.Namespace) -> int:
    _, s3, _ = clients()
    st = load_state()
    s3.delete_object(Bucket=st["bucket"], Key=f"shared/{args.name}")
    return 0


def _launch_ns(**kw: Any) -> argparse.Namespace:
    base = dict(ttl_min=MAX_TTL_MIN, max_usd=8.0, budget_usd=60.0, disk_gb=150, disk_mbps=750, ami=None,
                placement=False, dry_run=False, ssh_pubkey="", extra_groups=[])
    return argparse.Namespace(**{**base, **kw})


def _job_ns(role: str, script: str, **var: str) -> argparse.Namespace:
    return argparse.Namespace(role=role, script=str(HERE / "jobs" / script), var=[f"{k}={v}" for k, v in var.items()])


# ------------------------------------------------------------------------------------------- the test kit
#: The provider settings of the kit: the platform (sign-up link, console) and the best lane settings measured on
#: 2026-12-01 (benchmarks/results/aws). The client gets no tuning variable: `pgw setup` chooses its profile.
KIT_SERVICE_ENV = {"PGW_PLATFORM_ENABLED": "1", "PGW_SERVICE_LANE_PREFETCH": "1", "PGW_SERVICE_LANE_ZERO_COPY": "1",
                   "PGW_SERVICE_LANE_READ_SPIN_US": "1000"}
KIT_PORT = 443
KIT_MAX_TTL_MIN = 150


def check_cidr(text: str) -> str:
    """``--allow-cidr``: one IPv4 address (``a.b.c.d`` or ``a.b.c.d/32``) or a small range (prefix 24 to 32),
    normalised to CIDR form. Anything wider, private or malformed is refused."""
    import ipaddress

    raw = text.strip()
    try:
        net = ipaddress.ip_network(raw if "/" in raw else raw + "/32", strict=False)
    except ValueError:
        raise SystemExit(f"--allow-cidr: {text!r} is not an address like 203.0.113.7/32") from None
    if net.version != 4 or net.prefixlen < 24:
        raise SystemExit("--allow-cidr: give your own IPv4 address as a.b.c.d/32 (at most a /24; never 0.0.0.0/0)")
    if net.is_private or net.is_loopback or net.is_link_local or net.is_multicast or net.is_unspecified:
        raise SystemExit("--allow-cidr: that is not a public address; use the one https://checkip.amazonaws.com shows")
    return str(net)


def kit_cost_per_hour(types: list[str]) -> float:
    return round(sum(PRICES[t] for t in types), 2)


def kit_minutes_left(launches: list[dict[str, Any]], roles: list[str], now: float) -> dict[str, float]:
    """Minutes until each of ``roles`` terminates itself (its watchdog; 0 when past or ended)."""
    out = {}
    for L in launches:
        if L["role"] in roles:
            out[L["role"]] = 0.0 if L.get("ended") else max(0.0, round((L["stop_at"] - 120 - now) / 60, 1))
    return out


def access_file() -> Path:
    """Where the kit writes how to reach it (the token included): next to the state file, never in the repository."""
    return Path(os.environ.get("PGW_AWS_DEMO_FILE") or STATE_FILE.with_name(f"demo-{OWNER}.txt"))


def access_text(demo: dict[str, Any], *, show_token: bool = True) -> str:
    """What the operator needs to use a ready kit. ``show_token=False`` leaves the token out (logs)."""
    acc = demo.get("access") or {}
    ip, port, model = acc.get("public_ip", "?"), demo.get("port", KIT_PORT), demo.get("model", "")
    base = f"https://{ip}" + ("" if port == 443 else f":{port}")
    tok = acc.get("token", "") if show_token else "<token: see the file below>"
    fp = acc.get("cert_sha256", "")
    fp_colon = ":".join(fp[i:i + 2] for i in range(0, len(fp), 2)).upper()
    opened = demo.get("allow") or []
    lines = [
        "PGW test kit",
        f"  opened to: {', '.join(opened) if opened else 'nobody yet: python deploy/aws/awsrun.py demo-open --allow-cidr <your address>/32'}",  # noqa: E501
        "",
        "PGW Chat (your browser warns about the self-signed certificate once: compare its SHA-256 fingerprint,",
        "then continue):",
        f"  {base}/#token={tok}",
        f"  certificate SHA-256: {fp_colon}",
        "",
        "OpenAI-compatible endpoint:",
        f"  curl -k {base}/v1/chat/completions -H 'Authorization: Bearer {tok}' -H 'Content-Type: application/json' \\",
        f"    -d '{{\"model\": \"{model}\", \"max_tokens\": 32, "
        "\"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}]}'",
        "",
        "  # Python (pip install openai httpx)",
        "  import httpx; from openai import OpenAI",
        f"  client = OpenAI(base_url=\"{base}/v1\", api_key=\"{tok}\", http_client=httpx.Client(verify=False))",
        f"  r = client.chat.completions.create(model=\"{model}\",",
        "                                     messages=[{\"role\": \"user\", \"content\": \"Hello\"}])",
        "  print(r.choices[0].message.content)",
        "",
        "  python deploy/aws/awsrun.py demo-status    # is it up, minutes left, cost, a 20-token speed test",
        "  python deploy/aws/awsrun.py demo-down      # terminate everything",
    ]
    return "\n".join(lines) + "\n"


def write_access_file(demo: dict[str, Any]) -> Path:
    p = access_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(access_text(demo))
    os.chmod(p, 0o600)
    return p


def _client_sg(ec2: Any, st: dict[str, Any]) -> str:
    """The client instance's own security group (no rule until ``--allow-cidr`` / ``demo-open`` adds one), so a
    rule for the operator's address never opens anything on the provider instance."""
    if not st.get("sg_client"):
        sg = ec2.create_security_group(GroupName="pgw-test-door-" + secrets.token_hex(4), VpcId=st["vpc"],
                                       Description="pgw test kit: TLS port of the client, for listed addresses only",
                                       TagSpecifications=[{"ResourceType": "security-group", "Tags": TAGS}])["GroupId"]
        st["sg_client"] = sg
        save_state(st)
    return str(st["sg_client"])


def _open_door(ec2: Any, st: dict[str, Any], cidr: str, ports: list[int]) -> None:
    for port in ports:
        try:
            ec2.authorize_security_group_ingress(GroupId=st["sg_client"], IpPermissions=[
                {"IpProtocol": "tcp", "FromPort": port, "ToPort": port,
                 "IpRanges": [{"CidrIp": cidr, "Description": "pgw test kit operator"}]}])
        except Exception as e:
            if "Duplicate" not in str(e):
                raise
    demo = st.setdefault("demo", {})
    if cidr not in demo.setdefault("allow", []):
        demo["allow"].append(cidr)
    save_state(st)


def _job_status(s3: Any, st: dict[str, Any], role: str, n: int) -> dict[str, Any] | None:
    s = _obj(s3, st["bucket"], f"{role}/job-{n:03d}.status")
    return json.loads(s) if s else None


def _fetch_access(s3: Any, st: dict[str, Any]) -> dict[str, Any] | None:
    demo = st.get("demo") or {}
    raw = _obj(s3, st["bucket"], f"shared/{demo.get('peer_access')}") if demo.get("peer_access") else None
    if raw is None:
        return None
    demo["access"] = json.loads(raw)
    save_state(st)
    return dict(demo["access"])


def _print_onboarding(dest: Path) -> None:
    """The onboarding steps of the client's demo job (results fetched to ``dest``): pass / fail and seconds."""
    for res in sorted(dest.glob("job-*/onboarding/results.json")):
        data = json.loads(res.read_text())
        tm = data.get("timings") or {}
        print("onboarding flow on the client instance (sign-up link -> key -> pgw setup -> first answer -> status):")
        for name, c in (data.get("checks") or {}).items():
            step = name.split("_", 1)[0] + "_"  # timings are keyed by the step number ("4_pgw_setup_s")
            t = tm.get(f"{name}_s", next((v for k, v in tm.items() if step[0].isdigit() and k.startswith(step)), None))
            print(f"  {'PASS' if c.get('ok') else 'FAIL'} {name}"
                  + (f" ({t:.1f} s)" if isinstance(t, (int, float)) else "")
                  + (f": {c.get('detail')}" if c.get("detail") else ""))
        for title, key in (("pgw setup printed:", "setup_lines"), ("pgw status printed:", "status_lines")):
            if data.get(key):
                print(f"  {title}")
                for ln in data[key]:
                    print(f"    | {ln}")
    for sp in sorted(dest.glob("job-*/speed.json")):
        d = json.loads(sp.read_text())
        for kind, label in (("api", "OpenAI endpoint"), ("chat", "PGW Chat")):
            rates = [r.get("streaming_tokens_per_s") for r in d.get(kind) or [] if r.get("ok")]
            if rates:
                print(f"speed, 64-token answers through the {label}: {', '.join(str(r) for r in rates)} tokens/s")


def cmd_demo_up(args: argparse.Namespace) -> int:
    """The test kit (TEST-IN-THE-MORNING.md): a provider with the platform and a same-zone client set up as a
    customer's (sign-up link, key, ``pgw setup``), serving PGW Chat and the OpenAI-compatible endpoint behind one
    TLS port with an access token. Everything terminates itself after --ttl-min."""
    t0 = time.time()
    cidr = check_cidr(args.allow_cidr) if args.allow_cidr else None
    if not 20 <= args.ttl_min <= KIT_MAX_TTL_MIN:
        raise SystemExit(f"--ttl-min must be 20..{KIT_MAX_TTL_MIN}")
    pub = Path(args.ssh_pubkey).expanduser().read_text().strip() if args.ssh_pubkey else ""
    if pub and not cidr:
        raise SystemExit("--ssh-pubkey needs --allow-cidr (port 22 is opened for that address only)")
    ec2, _, _ = clients()
    if any(tag_of(i, "PgwRole").startswith("demo-") for i in tagged_instances(ec2)):
        raise SystemExit("a test kit of this owner is already up: demo-status, or demo-down first")
    cmd_init(argparse.Namespace(placement_group=False))
    shutil.rmtree(STATE_FILE.with_name(f"demo-{OWNER}-results"), ignore_errors=True)  # an earlier kit's results
    st = load_state()
    door = _client_sg(ec2, st)
    st["demo"] = {"port": args.port, "model": args.model, "t0": t0, "allow": []}
    save_state(st)
    if cidr:
        _open_door(ec2, st, cidr, [args.port, *([22] if pub else [])])
    cmd_bundle(argparse.Namespace(file=None, extra=[]))
    st = load_state()
    bundle = f"bundle-{st['bundles']:02d}"
    tag = secrets.token_hex(2)
    g, c = f"demo-g{tag}", f"demo-c{tag}"
    zones = args.az or ",".join(sorted(z["ZoneName"] for z in ec2.describe_availability_zones(
        Filters=[{"Name": "state", "Values": ["available"]}])["AvailabilityZones"]))
    rc, give_up = 3, time.time() + args.capacity_wait_min * 60
    while rc != 0:
        for gtype in args.gpu_type.split(","):
            rc = cmd_launch(_launch_ns(role=g, type=gtype, az=zones, ttl_min=args.ttl_min, disk_gb=220,
                                       budget_usd=args.budget_usd))
            if rc == 0:
                break
        if rc != 0 and time.time() > give_up:
            raise SystemExit("no GPU capacity in the zones tried: try again later, or name another region's zones "
                             "(nothing is running)")
        if rc != 0:
            print(f"  no GPU capacity yet; trying again for {(give_up - time.time()) / 60:.0f} more min", flush=True)
            time.sleep(30)
    az = load_state()["roles"][g]["az"]
    try:
        rc = 1
        ctypes = args.client_type.split(",")
        for _attempt in range(20):  # the GPU is the scarce part: keep it while a client type is found
            for ctype in ctypes:
                rc = cmd_launch(_launch_ns(role=c, type=ctype, az=az, ttl_min=args.ttl_min, ssh_pubkey=pub,
                                           extra_groups=[door], budget_usd=args.budget_usd))
                if rc == 0:
                    args.client_type = ctype
                    break
            if rc == 0:
                break
            time.sleep(30)
    except BaseException:
        _terminate(ec2, load_state(), g)
        print("the client could not be launched; the GPU instance was terminated")
        raise
    if rc != 0:
        _terminate(ec2, load_state(), g)
        raise SystemExit("the client could not be launched; the GPU instance was terminated")
    k = load_state()["bundles"] % 10
    peer, signup, access = f"peer-{31 + k:02d}", f"peer-{21 + k:02d}", f"peer-{11 + k:02d}"
    for name in (peer, signup, access):
        cmd_peer_rm(argparse.Namespace(name=name))
    plan = [(_job_ns(g, "setup.sh", BUNDLE=bundle, ROLE="gpu"), "provider: software installed"),
            (_job_ns(g, "tune.sh", WHAT="cstate"), "provider: CPU idle states held"),
            (_job_ns(g, "provider.sh", MODEL=args.model, PEER=peer, SIGNUP=signup,
                     SERVICE_ENV=json.dumps(KIT_SERVICE_ENV)), "provider: model packed, service and platform up"),
            (_job_ns(c, "setup.sh", BUNDLE=bundle, ROLE="cpu"), "client: package installed"),
            (_job_ns(c, "demo.sh", SIGNUP=signup, ACCESS=access, MODEL=args.model, PORT=str(args.port)),
             "client: onboarding flow passed, PGW Chat and the OpenAI endpoint serving")]
    for ns, _ in plan:
        cmd_job(ns)
    st = load_state()
    jobs, seen = [], {}  # both roles are new: their job numbers start at 1
    for ns, label in plan:
        seen[ns.role] = seen.get(ns.role, 0) + 1
        jobs.append([ns.role, seen[ns.role], label])
    st["demo"].update(g=g, c=c, peer_access=access, gpu_type=st["roles"][g]["type"], client_type=args.client_type,
                      jobs=jobs)
    save_state(st)
    cost = kit_cost_per_hour([st["roles"][g]["type"], args.client_type])
    print(f"\ntest kit starting in {az}: about 12 to 15 minutes until it answers (software, model, sign-up, masks).\n"
          f"It costs about ${cost:.2f} an hour and terminates itself {args.ttl_min} minutes from now whatever happens.")
    if args.no_wait:
        print("  python deploy/aws/awsrun.py demo-status    # progress; prints how to reach it once it is ready\n"
              "  python deploy/aws/awsrun.py demo-down      # terminate everything")
        return 0
    return _demo_wait(args, t0)


def _demo_wait(args: argparse.Namespace, t0: float) -> int:
    _, s3, _ = clients()
    st = load_state()
    demo = st["demo"]
    queues: dict[str, list[list[Any]]] = {}
    for j in demo["jobs"]:
        queues.setdefault(j[0], []).append(j)
    deadline = time.time() + args.timeout_min * 60
    while any(queues.values()) and time.time() < deadline:
        progressed = False
        for role, q in queues.items():  # the two instances work in parallel: each one's next job
            if not q:
                continue
            _, n, label = q[0]
            s = _job_status(s3, st, role, n)
            if s is None:
                continue
            if s["rc"] != 0:
                print(f"  FAILED: {label} (rc {s['rc']}). Look at:  python deploy/aws/awsrun.py log {role} {n} "
                      "--tail 60\n  The instances stay up until their watchdogs fire; stop paying now with:  "
                      "python deploy/aws/awsrun.py demo-down")
                if role == demo["c"]:
                    _demo_results(s3, st, role, n)
                return 1
            print(f"  [{(time.time() - t0) / 60:4.1f} min] {label}", flush=True)
            q.pop(0)
            progressed = True
        if not progressed:
            time.sleep(10)
    if any(queues.values()):
        waiting = next(q[0][2] for q in queues.values() if q)
        print(f"not ready after {args.timeout_min} min; still waiting for: {waiting} (demo-wait continues)")
        return 1
    return _demo_ready(args, t0)


def _demo_results(s3: Any, st: dict[str, Any], role: str, n: int) -> Path | None:
    dest = STATE_FILE.with_name(f"demo-{OWNER}-results")
    try:
        cmd_fetch(argparse.Namespace(role=role, n=n, dest=str(dest)))
    except Exception as e:
        print(f"results not fetched ({type(e).__name__})")
        return None
    _print_onboarding(dest)
    return dest


def _demo_ready(args: argparse.Namespace, t0: float) -> int:
    ec2, s3, _ = clients()
    st = load_state()
    demo = st["demo"]
    acc = _fetch_access(s3, st)
    if not acc:
        print("the client finished but published no access file: python deploy/aws/awsrun.py log " + demo["c"])
        return 1
    inst = ec2.describe_instances(InstanceIds=[st["roles"][demo["c"]]["instance"]])["Reservations"][0]["Instances"][0]
    acc["public_ip"] = inst.get("PublicIpAddress") or acc.get("public_ip")
    demo["access"], demo["ready_s"] = acc, round(time.time() - t0)
    save_state(st)
    _demo_results(s3, st, demo["c"], demo["jobs"][-1][1])
    path = write_access_file(demo)
    print(f"\nREADY after {demo['ready_s'] / 60:.1f} minutes.\n")
    print(access_text(demo, show_token=not args.hide_token))
    print(f"(this text, with the token, is in {path}, readable by you only)")
    return 0


def cmd_demo_wait(args: argparse.Namespace) -> int:
    demo = load_state().get("demo") or {}
    if not demo.get("jobs"):
        raise SystemExit("no test kit: run demo-up")
    return _demo_wait(args, float(demo["t0"]))


def cmd_demo_open(args: argparse.Namespace) -> int:
    cidr = check_cidr(args.allow_cidr)
    ec2, _, _ = clients()
    st = load_state()
    if not st.get("sg_client") or not st.get("demo"):
        raise SystemExit("no test kit: run demo-up")
    _open_door(ec2, st, cidr, [st["demo"].get("port", KIT_PORT)])
    print(f"opened: TCP {st['demo'].get('port', KIT_PORT)} of the client instance for {cidr} (and nothing else)")
    if st["demo"].get("access"):
        print(f"how to reach it: {write_access_file(st['demo'])}")
    return 0


def cmd_demo_status(args: argparse.Namespace) -> int:
    ec2, s3, _ = clients()
    st = load_state()
    demo = st.get("demo") or {}
    if not demo.get("c"):
        raise SystemExit("no test kit: run demo-up")
    now = time.time()
    live = {tag_of(i, "PgwRole"): i for i in tagged_instances(ec2)}
    roles = [demo["g"], demo["c"]]
    left = kit_minutes_left(st["launches"], roles, now)
    types = []
    for role, what in ((demo["g"], "provider"), (demo["c"], "client")):
        i = live.get(role)
        state = i["State"]["Name"] if i else "gone"
        if i and state in ("pending", "running"):
            types.append(i["InstanceType"])
        print(f"{what:9s} {st['roles'][role]['type']:12s} {state:10s} "
              + (f"terminates itself in {left.get(role, 0):.0f} min" if state == "running" else ""))
    print(f"cost while up: about ${kit_cost_per_hour(types):.2f} an hour; spent so far about ${spent(st):.2f}")
    for role, n, label in demo.get("jobs", []):
        s = _job_status(s3, st, role, n)
        print(f"  {'done  ' if s and s['rc'] == 0 else 'FAILED' if s else '...   '} {label}"
              + (f" (rc {s['rc']}: awsrun.py log {role} {n})" if s and s["rc"] else ""))
    c = live.get(demo["c"])
    if not c or c["State"]["Name"] != "running":
        print("the client instance is not running: nothing to reach (demo-down cleans up)")
        return 1
    acc = demo.get("access") or _fetch_access(s3, st)
    if not acc:
        print("not ready yet (the client has not published its access file)")
        return 1
    if c.get("PublicIpAddress") and acc.get("public_ip") != c["PublicIpAddress"]:
        acc["public_ip"] = c["PublicIpAddress"]
        save_state(st)
    path = write_access_file(demo)
    port = demo.get("port", KIT_PORT)
    base = f"https://{acc['public_ip']}" + ("" if port == 443 else f":{port}")
    print(f"PGW Chat:        {base}/#token=<token>      OpenAI endpoint: {base}/v1      (token and examples: {path})")
    print(f"opened to: {', '.join(demo.get('allow') or []) or 'nobody (demo-open --allow-cidr <your address>/32)'}")
    sys.path.insert(0, str(HERE))
    import demo_check

    h = demo_check.health(base, acc.get("cert_sha256"), timeout=6.0)
    if h.get("ok"):
        print(f"from here: the TLS port answers with the kit's certificate; OpenAI endpoint "
              f"{'up' if h.get('api') else 'DOWN'}, PGW Chat {'up' if h.get('chat') else 'DOWN'}")
        try:
            r = demo_check.api_speed(base, acc["token"], acc.get("cert_sha256"), demo["model"], 20)
        except Exception as e:
            r = {"ok": False, "error": type(e).__name__}
        print("speed test from here, 20 tokens through the OpenAI endpoint: "
              + (f"{r['streaming_tokens_per_s']} tokens/s while streaming, first token after {r['first_token_s']} s"
                 if r.get("ok") else f"failed ({r.get('error') or r.get('status')})"))
        return 0 if r.get("ok") and h.get("api") and h.get("chat") else 1
    print(f"from here the port does not answer as the kit ({h.get('error')}): it is not opened to this machine's "
          "address, or something between answers in its place. Checking on the instance instead ...")
    cmd_job(_job_ns(demo["c"], "demo_status.sh", MODEL=demo["model"], PORT=str(port)))
    st = load_state()
    n = st["roles"][demo["c"]]["jobs"]
    end = time.time() + 180
    s = None
    while time.time() < end and s is None:
        time.sleep(5)
        s = _job_status(s3, st, demo["c"], n)
    log = (_obj(s3, st["bucket"], f"{demo['c']}/job-{n:03d}.log") or b"").decode(errors="replace")
    print("\n".join("  " + ln for ln in log.splitlines()[-12:]))
    if s is None:
        print("  (the check did not finish in 3 minutes)")
    return 0 if s and s["rc"] == 0 else 1


def cmd_demo_down(args: argparse.Namespace) -> int:
    rc = cmd_terminate_all(args)
    if rc:
        return rc
    cmd_cleanup(args)
    ec2, _, _ = clients()
    st = load_state()
    flt = [{"Name": f"tag:{t['Key']}", "Values": [t["Value"]]} for t in TAGS]
    left_i, left_sg, left_vol = [], [], []
    for _ in range(12):  # volumes of terminated instances disappear a few seconds later
        left_i = tagged_instances(ec2)
        left_sg = [g["GroupId"] for g in ec2.describe_security_groups(Filters=flt)["SecurityGroups"]]
        left_vol = [v["VolumeId"] for v in ec2.describe_volumes(Filters=flt)["Volumes"]]
        if not (left_i or left_sg or left_vol):
            break
        time.sleep(10)
    st.pop("demo", None)  # the access token goes with the kit
    save_state(st)
    access_file().unlink(missing_ok=True)
    print(f"verified: {len(left_i)} instance(s), {len(left_sg)} security group(s), {len(left_vol)} volume(s) with "
          f"Owner={OWNER} remain; bucket {'deleted' if not st.get('bucket') else 'NOT deleted'}")
    return 0 if not (left_i or left_sg or left_vol or st.get("bucket")) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--placement-group", action="store_true", help="also create a cluster placement group")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("bundle")
    p.add_argument("--extra", action="append", default=[])
    p.add_argument("--file", default=None, help="upload this ready-made bundle instead of building one")
    p.add_argument("--replace", default=None, help="overwrite this bundle-NN instead of making a new one")
    p.set_defaults(fn=cmd_bundle)
    p = sub.add_parser("blob")
    p.add_argument("file")
    p.set_defaults(fn=cmd_blob)
    p = sub.add_parser("launch")
    p.add_argument("role")
    p.add_argument("--type", required=True)
    p.add_argument("--az", required=True)
    p.add_argument("--ttl-min", type=int, default=120)
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--budget-usd", type=float, default=55.0)
    p.add_argument("--disk-gb", type=int, default=150)
    p.add_argument("--disk-mbps", type=int, default=750)
    p.add_argument("--ami", choices=sorted(AMI_PARAMS), default=None)
    p.add_argument("--placement", action="store_true", help="launch into the session's cluster placement group")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_launch)
    p = sub.add_parser("job")
    p.add_argument("role")
    p.add_argument("script")
    p.add_argument("--var", action="append", default=[], help="K=V exported at the top of the script")
    p.set_defaults(fn=cmd_job)
    p = sub.add_parser("status")
    p.add_argument("--last", type=int, default=3)
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("log")
    p.add_argument("role")
    p.add_argument("n", type=int, nargs="?")
    p.add_argument("--tail", type=int, default=40)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_log)
    p = sub.add_parser("wait")
    p.add_argument("role")
    p.add_argument("n", type=int, nargs="?")
    p.add_argument("--timeout", type=float, default=100.0)
    p.add_argument("--tail", type=int, default=25)
    p.set_defaults(fn=cmd_wait)
    p = sub.add_parser("fetch")
    p.add_argument("role")
    p.add_argument("n", type=int)
    p.add_argument("dest")
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("console")
    p.add_argument("role")
    p.add_argument("--tail", type=int, default=40)
    p.add_argument("--grep", default="pgw-agent")
    p.set_defaults(fn=cmd_console)
    p = sub.add_parser("terminate")
    p.add_argument("role")
    p.set_defaults(fn=cmd_terminate)
    sub.add_parser("terminate-all").set_defaults(fn=cmd_terminate_all)
    p = sub.add_parser("demo-up", help="the test kit: provider + same-zone client with PGW Chat and an "
                       "OpenAI-compatible endpoint behind one TLS port (TEST-IN-THE-MORNING.md)")
    p.add_argument("--allow-cidr", default="", help="your own address, a.b.c.d/32: the only source that may reach "
                   "the client's TLS port (default: nobody; add it later with demo-open)")
    p.add_argument("--ssh-pubkey", default="", help="optional: your OpenSSH public key file; opens port 22 of the "
                   "client for --allow-cidr (user ubuntu)")
    p.add_argument("--az", default="", help="zones to try for the GPU, in order (default: every zone of the region)")
    p.add_argument("--gpu-type", default="g6e.xlarge", help="GPU instance types to try, in order (comma list)")
    p.add_argument("--client-type", default="c8i.8xlarge")
    p.add_argument("--model", default="qwen2.5-7b-instruct")
    p.add_argument("--ttl-min", type=int, default=120, help="both instances terminate themselves after this")
    p.add_argument("--port", type=int, default=KIT_PORT, help="the client's TLS port")
    p.add_argument("--budget-usd", type=float, default=30.0, help="refuse when this owner's total would pass it")
    p.add_argument("--capacity-wait-min", type=float, default=15.0,
                   help="keep trying this long when no zone has a GPU instance free")
    p.add_argument("--no-wait", action="store_true", help="return after launching (demo-wait / demo-status follow)")
    p.add_argument("--timeout-min", type=float, default=75.0)
    p.add_argument("--hide-token", action="store_true", help="do not print the access token (it is in the file)")
    p.set_defaults(fn=cmd_demo_up)
    p = sub.add_parser("demo-wait", help="wait for a kit started with --no-wait; prints how to reach it")
    p.add_argument("--timeout-min", type=float, default=75.0)
    p.add_argument("--hide-token", action="store_true")
    p.set_defaults(fn=cmd_demo_wait)
    p = sub.add_parser("demo-open", help="open the client's TLS port to one more address")
    p.add_argument("--allow-cidr", required=True)
    p.set_defaults(fn=cmd_demo_open)
    sub.add_parser("demo-status").set_defaults(fn=cmd_demo_status)
    p = sub.add_parser("demo-down", help="terminate the kit's instances, delete its bucket and groups, verify")
    p.add_argument("--wait-min", type=float, default=20.0, help="how long to wait for the instances to be gone")
    p.set_defaults(fn=cmd_demo_down)
    sub.add_parser("cleanup").set_defaults(fn=cmd_cleanup)
    sub.add_parser("retag").set_defaults(fn=cmd_retag)
    p = sub.add_parser("extend")
    p.add_argument("role")
    p.add_argument("minutes", type=int)
    p.add_argument("--budget-usd", type=float, default=55.0)
    p.set_defaults(fn=cmd_extend)
    p = sub.add_parser("cancel")
    p.add_argument("role")
    p.add_argument("n", type=int)
    p.set_defaults(fn=cmd_cancel)
    p = sub.add_parser("peer-rm")
    p.add_argument("name")
    p.set_defaults(fn=cmd_peer_rm)
    return ap


#: Commands that only read (or wait): they do not take the state lock.
READ_ONLY = ("cmd_status", "cmd_log", "cmd_wait", "cmd_fetch", "cmd_console", "cmd_demo_wait", "cmd_demo_status")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.fn.__name__ in READ_ONLY:
        return int(args.fn(args))
    # one writer of the state file at a time (a capacity retry loop beside a session queueing jobs lost updates)
    import fcntl

    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
