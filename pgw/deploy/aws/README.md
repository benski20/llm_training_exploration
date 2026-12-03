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
  pinned public checkpoint, service CA, TLS on 8443, the trip lane over TLS 1.3 on 8444, and with the platform on
  (`PGW_PLATFORM_ENABLED=1` in SERVICE_ENV) the web listener for browsers on 8442: open that port to the people
  who test the platform and pass `SIGNUP_URL=https://<public ip>:8442`) but published at the
  instance's private address. The client verifies the pinned CA as any customer does.
* The service runs as uid 10001 with no capability and cannot change the machine's network settings or hold the
  CPU idle states. `aws_job.py provider` therefore installs the product's root helper first
  (`pgw sdk hold-idle --install`, a systemd unit: idle states held, interrupt coalescing off, busy polling 50 us;
  previous values in `/run/pgw/net-tune.json`, `pgw sdk hold-idle --uninstall` puts them back). `provider.sh`
  writes what is in effect to `latency-profile.txt` in the job's result directory, and `/readyz` shows it under
  `latency_profile`. `jobs/tune.sh` is only for experiments with single settings: do not mix it with the helper
  (what it sets by hand has no record and is not put back by the helper).

Two people can share one account: set `PGW_AWS_OWNER` (default `client-eng`). Every resource is tagged
`Project=pgw-test` and `Owner=<owner>`; each owner has its own state file (`~/.pgw/aws/state[-<owner>].json`), bucket,
security group and limits, and `status`, `terminate`, `terminate-all` and `cleanup` act only on resources carrying
both tags (and on the bucket in that owner's state file).

Limits enforced by `launch`: at most one GPU (`PGW_AWS_MAX_GPU` raises it) and two client instances up, the estimate (price x TTL) within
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
$A launch g1 --type g6e.2xlarge --az us-east-2b,us-east-2a,us-east-2c --ttl-min 150 --max-usd 6 --disk-gb 220
#   (no capacity: g6e.xlarge is the same L40S with 4 vCPUs; the client must be in the zone the GPU instance got)
$A launch c1 --type c8i.8xlarge --az us-east-2b --ttl-min 150 --max-usd 4
$A job g1 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=gpu
$A job g1 deploy/aws/jobs/tune.sh --var WHAT=cstate
$A job g1 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-7b-instruct --var PEER=peer-02 \
    --var 'SERVICE_ENV={"PGW_SERVICE_LANE_READ_SPIN_US": "1000", "PGW_SERVICE_LANE_PREFETCH": "1", "PGW_SERVICE_LANE_ZERO_COPY": "1"}'
$A job c1 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=cpu
$A job c1 deploy/aws/jobs/tune.sh --var WHAT=cstate
$A job c1 deploy/aws/jobs/bench.sh --var PEER=peer-02 --var MODEL=qwen2.5-7b-instruct --var NAME=main \
    --var SPEC=off,engine:2,engine:3,engine:4 --var STAGES=setup,spec --var PROBE=1 \
    --var PGW_LANE_SPIN_AUTO_US=4000 --var PGW_MASK_THREADS=12 --var PGW_PROFILE=off
$A wait c1 --timeout 100                       # repeat; or: $A status / $A log c1
$A fetch c1 <N> benchmarks/results/aws/<date>/c1
$A terminate-all && $A cleanup                 # verifies that zero tagged instances remain
```

`jobs/tune.sh --var WHAT=cstate` matters: with the default CPU idle states a 64-byte round trip between two idle
instances in one zone takes 0.4-0.5 ms; with `/dev/cpu_dma_latency` held at 0 on both it takes 0.10 ms.

## A row split: one model on several GPU instances

Each GPU instance runs one provider that holds one slice of the output rows of every weight
([docs/sdk/row-split.md](../../docs/sdk/row-split.md)); the client sends every round trip to all of them. The
client needs the rebuilt native extension (`jobs/setup.sh` or `jobs/update.sh` builds it); the providers need
no native change.

`launch` refuses a second GPU instance (limit: one GPU and two client instances up). Running two or more
providers needs that limit raised in `awsrun.py` by whoever owns the tool; it is unchanged here.

```bash
# n = 2: the same commands as the 7B run for init / bundle / the client launch, then per GPU instance
$A launch g1 --type g6e.xlarge --az us-east-2b --ttl-min 150 --max-usd 6 --disk-gb 220
$A launch g2 --type g6e.xlarge --az us-east-2b --ttl-min 150 --max-usd 6 --disk-gb 220      # the same zone
for g in g1 g2; do
  $A job $g deploy/aws/jobs/setup.sh --var BUNDLE=bundle-01 --var ROLE=gpu
  $A job $g deploy/aws/jobs/tune.sh --var WHAT=cstate
done
E='"PGW_SERVICE_LANE_READ_SPIN_US": "1000", "PGW_SERVICE_LANE_PREFETCH": "1", "PGW_SERVICE_LANE_ZERO_COPY": "1"'
$A job g1 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-32b-instruct --var PEER=peer-11 \
    --var "SERVICE_ENV={\"PGW_SERVICE_ROW_SHARD\": \"0/2\", $E}"
$A job g2 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-32b-instruct --var PEER=peer-12 \
    --var "SERVICE_ENV={\"PGW_SERVICE_ROW_SHARD\": \"1/2\", $E}"
$A job c1 deploy/aws/jobs/bench_rowsplit.sh --var PEERS=peer-11,peer-12 --var MODEL=qwen2.5-32b-instruct \
    --var NAME=row2 --var SPEC=off --var STAGES=setup,spec --var PROBE=1 \
    --var PGW_LANE_SPIN_AUTO_US=4000 --var PGW_MASK_THREADS=12 --var PGW_PROFILE=off
```

For `n` providers use `PGW_SERVICE_ROW_SHARD=i/n` with `i` from 0 to `n - 1`, one new `PEER` each, and list all
of them in `PEERS` (any order). `bench_rowsplit.sh` reads one test key from each peer file into `PGW_API_KEY`
and `PGW_ROW_PROVIDER_KEYS` of the bench process; it prints no key. Every provider downloads and packs the
whole model (the slice is taken when the weights are loaded), so each GPU instance needs the same disk as a
single provider. Add `--var PGW_ROW_SPLIT_THREADS=1` to the client job to give each further connection its own
thread (the client has the cores for it); compare both.

To compare with one provider in the same session, start a third provider job without `PGW_SERVICE_ROW_SHARD`
on a new `PEER` after the split's run (`AFTER=` / `DONE=`) and run `bench.sh` against it.

## More commands

| command | what |
|---|---|
| `wait ROLE [N] --timeout S` | poll until job N (default: the newest) has ended, then print its status and log tail |
| `cancel ROLE N` | replace a queued job the instance has not fetched yet with a no-op (jobs cannot be reordered) |
| `extend ROLE MINUTES` | queue a job that re-arms the instance's shutdown watchdog (at most 150 min from when it runs) and book the cost |
| `bundle --replace bundle-NN` | new code under an existing bundle name, so queued `update.sh` jobs pick it up |
| `init --placement-group`, `launch --placement` | an optional cluster placement group (`pgw-test-<hex>`, deleted by `cleanup`); not used for the results |
| `retag` | add the Owner tag to this state file's resources |
| `demo-up`, `demo-status`, `demo-down` | a provider and a same-zone client with PGW Chat and the OpenAI-compatible example endpoint for a person to try over SSH port forwarding (below) |

Things learned the hard way:

* **`--var` values reach the job single-quoted**: `$` and `$(...)` in a `CMD` for `jobs/sh.sh` are expanded when the
  command runs on the instance, not when the variable is exported.
* **Both instances need `jobs/tune.sh --var 'WHAT=cstate coalesce busypoll'`** (or the client's automatic profile
  and the provider's own step): interrupt coalescing off or busy polling takes 75 us off every multi-segment
  exchange (32B: 12 ms per token). `WHAT=enadefaults` puts the ENA defaults back without touching the idle-state
  holder.
* **Never terminate a working GPU instance to try for another type**: capacity may not come back (90 minutes
  without any GPU type on 2026-12-01). Launch the second beside it (`PGW_AWS_MAX_GPU=2`), and keep RunInstances
  polling to one call per 30 seconds for the whole account (the API throttles: `RequestLimitExceeded`).
* A client whose mask store and model files do not fit its memory together loses half its speed; give `bench.sh` a
  `STORE_GB` that fits (32B on 64 GB: 12) and delete old sessions before a provider restart (each restart makes a new
  key and a new store).
* Commands that change the state file take a lock (`~/.pgw/aws/state-<owner>.lock`), so a capacity retry loop can run
  beside a session that queues jobs.

* **Peer objects are plain names in one bucket: never reuse a `peer-NN`.** A marker written with `jobs/mark.sh` or
  `DONE=` under a name that a later `provider.sh` publishes its connection file to makes the client job start at
  once with the marker as its "connection file" (it fails with a JSON error and the queue runs on).
* An instance has 200 pre-signed job slots; when they are used up it can take no more jobs (launch a new one).
* Jobs run strictly in order per instance. To sequence across instances use `AFTER=` (provider.sh), `DONE=`
  (bench.sh), `jobs/mark.sh` and `jobs/waitfor.sh`.
* `jobs/update.sh` rebuilds the native extensions incrementally (seconds to two minutes); restart the provider
  after it (`provider.sh` with a new `PEER`).
* A client whose cache (`/workspace/pgw-client`: model files plus mask store) outgrows its memory slows down by a
  third; wipe it between models (`jobs/sh.sh --var 'CMD=rm -rf /workspace/pgw-client'`).
* `jobs/tune.sh WHAT=cstate` needs root (it holds `/dev/cpu_dma_latency` at 0); the agent runs jobs as root.

## The owner's test pair

```bash
A="python3 deploy/aws/awsrun.py"
$A demo-up --ssh-pubkey ~/.ssh/id_ed25519.pub --allow-cidr <your public address>/32
$A demo-status     # when ready: ssh -L 8765:127.0.0.1:8765 -L 8000:127.0.0.1:8000 ubuntu@<address>; cat ~/pgw-demo.txt
$A demo-down       # terminate both instances, delete the bucket and the security group
```

`demo-up` adds one ingress rule (TCP 22 from the given address only) and puts the given public key in the client's
`authorized_keys`; the chat link and the endpoint's bearer token exist only in `/home/ubuntu/pgw-demo.txt` on the
client. Both instances terminate themselves after `--ttl-min` (at most 150). Not run end to end on 2026-12-01 (the
sandbox cannot SSH); `jobs/demo.sh` was run on a client and its endpoint answered.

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
| `summarize.py`, `pyspy_top.py`, `wait_decoding.py` | anywhere / client | result lines and markdown rows; py-spy raw file summary; "is this client decoding" for the profile job |
| `jobs/setup.sh`, `update.sh`, `tune.sh`, `provider.sh`, `bench.sh` | instances | install, new bundle, low-latency settings, provider, client measurement |
| `jobs/linkserve.sh`, `linkclient.sh`, `linkquick.sh`, `lanebench_serve.sh`, `lanebench_client.sh` | instances | link tests and the lane path test without the model |
| `jobs/profile.sh`, `cpubench.sh`, `demo.sh`, `sh.sh`, `mark.sh`, `waitfor.sh` | instances | py-spy sample of a live client, client CPU bench, the demo services, one command, markers |
| `jobs/gpubench.sh`, `kernelbench.sh`, `pybench.sh` | instances | the GPU alone at a model's shapes (`provider_trip_anatomy.py --preset 7b\|32b`), the mask kernel bench, any client-only benchmark script |
| `jobs/maskrate.sh`, `maskprofile.sh`, `factorylog.sh`, `mask_rate.py` | client instance | idle mask supply (slots/s, MB per slot), py-spy of the factory process, what the factory logged (starts, scaling, segments) |
| `jobs/hemasks.sh`, `he_masks_bench.py` | client instance | plain masks against provider-assisted masks (`pks-v3`): a long prompt with an empty stock, idle supply, CPU and bytes per slot, answers compared bit for bit (not run yet; numbers measured without a GPU are in `benchmarks/results/he-masks-20261203`) |
| `jobs/nettoggle.sh`, `xchg_probe.py` | both instances | one kernel / NIC / socket setting per time slot on both ends on a shared clock, around a plain-TCP exchange probe and optionally the lane path test |
| `jobs/profilecheck.sh` | client instance | what `pgw sdk setup --verbose` says and whether the automatic profile's NIC settings really change (and come back) |
