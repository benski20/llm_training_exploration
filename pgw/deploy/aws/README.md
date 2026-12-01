# AWS measurement sessions (EC2 + S3, no inbound connection)

`awsrun.py` runs a provider on a GPU instance and the client library on a CPU instance in the **same availability
zone and subnet**, from a session that can reach only the AWS API: no SSH, no instance address. Results of the first
use: [benchmarks/results/aws/20261201-useast2-7b](../../benchmarks/results/aws/20261201-useast2-7b/README.md).

## How it works

* `init` creates a bucket `pgw-test-<random>` and a security group whose only ingress rule is "from members of this
  group" (nothing from the internet).
* `launch ROLE` starts one instance with a user-data script that (1) arms `shutdown -h +TTL` (the instance is
  launched with `InstanceInitiatedShutdownBehavior=terminate`, so this terminates it; TTL at most 150 min), (2)
  stores one presigned URL, of the role's manifest, and (3) starts `instance_agent.py`. The manifest holds presigned
  GET / PUT URLs (12 h) for the role's numbered jobs, logs and results and for shared bundle / blob / peer objects.
  **No AWS credential reaches an instance.**
* `job ROLE script.sh --var K=V` uploads the next numbered job script. The agent runs it, uploads its log every
  20 s, then its status and result directory. New code (`bundle`, then `jobs/update.sh`) and new measurements reach
  running instances without a relaunch.
* The provider instance hands the client its connection file (private URL, CA SHA-256, a **test** SDK key, pack
  fingerprint) through a `peer-NN` object in the private bucket; `cleanup` deletes the bucket.
* The provider is started by `aws_job.py provider`, which runs `deploy/runpod/pod_boot.py` unchanged (pack from the
  pinned public checkpoint, service CA, TLS on 8443, the trip lane over TLS 1.3 on 8444) but published at the
  instance's private address. The client verifies the pinned CA as any customer does.

Two people can share one account: set `PGW_AWS_OWNER` (default `client-eng`). Every resource is tagged
`Project=pgw-test` and `Owner=<owner>`; each owner has its own state file (`~/.pgw/aws/state[-<owner>].json`), bucket,
security group and limits, and `status`, `terminate`, `terminate-all` and `cleanup` act only on resources carrying
both tags (and on the bucket in that owner's state file).

Limits enforced by `launch`: at most one GPU and two client instances up, the estimate (price x TTL) within
`--max-usd`, the night's total within `--budget-usd` (default 55).

IAM actions used: `ec2:Describe*`, `RunInstances`, `TerminateInstances`, `CreateTags`, `CreateSecurityGroup`,
`DeleteSecurityGroup`, `AuthorizeSecurityGroupIngress`, `GetConsoleOutput`, `ssm:GetParameter` (AMI ids) and S3
create / list / put / get / delete on `pgw-test-*`; the test kit adds `ec2:DescribeAvailabilityZones` and
`DescribeVolumes` (both `Describe*`).

## The test kit: try it as a customer would

`demo-up` / `demo-status` / `demo-open` / `demo-down` bring up a provider with the platform and a same-zone client
set up through the real onboarding flow, serving PGW Chat and the OpenAI-compatible endpoint behind one TLS port
with an access token, and take it all down again: [TEST-IN-THE-MORNING.md](TEST-IN-THE-MORNING.md).

## Repeat the 7B run

```bash
cd pgw
export PGW_AWS_ENV_FILE=/path/to/env.sh        # exports AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
A="python3 deploy/aws/awsrun.py"
$A init
$A bundle                                      # -> bundle-01 (pgw/ as git sees it; commit or add new files first)
$A launch c1 --type c7i.8xlarge --az us-east-2b --ttl-min 150 --max-usd 4
$A launch g1 --type g6e.2xlarge --az us-east-2b,us-east-2a,us-east-2c --ttl-min 150 --max-usd 6 --disk-gb 220
#   (no capacity: g6e.xlarge is the same L40S with 4 vCPUs; the client must be in the zone the GPU instance got)
$A job g1 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=gpu
$A job g1 deploy/aws/jobs/tune.sh --var WHAT=cstate
$A job g1 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-7b-instruct --var PEER=peer-02
$A job c1 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=cpu
$A job c1 deploy/aws/jobs/tune.sh --var WHAT=cstate
$A job c1 deploy/aws/jobs/bench.sh --var PEER=peer-02 --var MODEL=qwen2.5-7b-instruct --var NAME=main \
    --var SPEC=off,draft:2,draft:3,engine:2,engine:3,engine:4,enginedraft:2,enginedraft:3,enginedraft:4,enginedraft:6 \
    --var STAGES=setup,spec --var PROBE=1
$A wait c1 --timeout 100                       # repeat; or: $A status / $A log c1
$A fetch c1 <N> benchmarks/results/aws/<date>/c1
$A terminate-all && $A cleanup                 # verifies that zero tagged instances remain
```

`jobs/tune.sh --var WHAT=cstate` matters: with the default CPU idle states a 64-byte round trip between two idle
instances in one zone takes 0.4-0.5 ms; with `/dev/cpu_dma_latency` held at 0 on both it takes 0.10 ms.

## Files

| file | where it runs | what |
|---|---|---|
| `awsrun.py` | the session | init, bundle, blob, launch, job, status, wait, log, fetch, console, terminate, terminate-all, cleanup, demo-up, demo-wait, demo-open, demo-status, demo-down |
| `instance_agent.py` | instances (from user data) | the job loop; `get` / `put` / `wait` for job scripts; stdlib only |
| `aws_job.py` | GPU instance | start the provider, create the test key, publish the connection file |
| `sdk_bench.py` | client instance | `deploy/runpod/sdk_remote_bench.py` plus the `engine` / `enginedraft` speculation modes |
| `net_probe.py`, `link_summary.py` | both | the path alone: round trip, trip-sized exchanges, bulk TCP |
| `summarize.py` | anywhere | one line per stage of a `results.json` |
| `demo_proxy.py` | client instance (test kit) | the TLS front door with an access token in front of PGW Chat and `pgw sdk serve` |
| `demo_check.py` | client instance, operator | health and speed checks through the front door (certificate pinned) |
| `jobs/*.sh` | instances | setup, update (new bundle), tune, provider, bench, link tests, the test kit (`demo*.sh`) |
