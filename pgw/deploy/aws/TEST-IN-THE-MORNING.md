# Test it in the morning: one command up, one command down

**You need:** this repository, Python with `boto3`, the two AWS values in your shell, and your own public IP address.

```bash
cd pgw
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...  AWS_DEFAULT_REGION=us-east-2
export PGW_AWS_OWNER=owner                    # any short name; it tags everything the kit creates
MYIP=$(curl -s https://checkip.amazonaws.com)

python deploy/aws/awsrun.py demo-up --allow-cidr $MYIP/32        # UP
python deploy/aws/awsrun.py demo-down                            # DOWN (prints "verified: 0 ... remain")
```

**What you see.** `demo-up` starts a GPU server (the provider: Qwen2.5-7B, cryptographic mode, with the platform)
and, in the same zone, a 32-CPU server set up exactly as a customer's: it signs up with a real sign-up link in a
browser, creates an API key, runs `pgw setup`, asks a first question and runs `pgw status`. Progress lines appear
as each stage finishes; after **about 12 minutes** (25 at worst; longer if AWS has no free GPU server at that moment) it prints each onboarding step with PASS or FAIL
and then `READY` with:

- **PGW Chat:** a link `https://<address>/#token=...`. Open it in your browser. The browser warns once about the
  certificate (the kit makes its own): compare the SHA-256 fingerprint with the one printed, then continue.
- **The API**, OpenAI-compatible, at `https://<address>/v1`, with a ready `curl` line and this Python:

  ```python
  import httpx; from openai import OpenAI
  client = OpenAI(base_url="https://<address>/v1", api_key="<token>", http_client=httpx.Client(verify=False))
  print(client.chat.completions.create(model="qwen2.5-7b-instruct",
        messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
  ```

The same text, with your token, is saved in `~/.pgw/aws/demo-<owner>.txt` (readable by you only).
`python deploy/aws/awsrun.py demo-status` shows at any time whether it is up, the minutes left and a speed test.

**Speed to expect:** about 19 to 21 tokens per second on a chat answer (7B, speculation off), after a first token
within about a second. Tonight this kit gave 19 to 21 through the API and 19 to 20 in PGW Chat on 64-token answers.

**Cost:** about $3.36 an hour while it is up ($1.86 GPU server + $1.50 client server). Both servers switch
themselves off after 120 minutes even if you forget `demo-down`: at most about $7.

---

## Details

### What the kit is

| | instance | what runs |
|---|---|---|
| provider | `g6e.xlarge` (one L40S GPU) | the service with the platform and console (`PGW_PLATFORM_ENABLED=1`), tonight's best settings set explicitly: `PGW_SERVICE_LANE_PREFETCH=1`, `PGW_SERVICE_LANE_ZERO_COPY=1`, `PGW_SERVICE_LANE_READ_SPIN_US=1000`, CPU idle states held |
| client | `c8i.8xlarge` (32 vCPUs), same zone and subnet | the package from this checkout; the onboarding flow (`deploy/runpod/onboarding_check.py`); then `pgw sdk serve` (127.0.0.1:8000), PGW Chat (127.0.0.1:8765) and the TLS front door (`demo_proxy.py`, port 443) as systemd services |

No tuning variable is set on the client: it runs with what `pgw setup` chose from its connection test (the
same-zone profile), as root, so the CPU idle states are held too. Speculation is off (the default).

### Who can reach it

- Both instances are in a security group that admits only its own members. The client has a second group that is
  empty until you pass `--allow-cidr`; the rule it then gets is "TCP 443 from that address", on the client only.
  Nothing on the provider is ever opened.
- Without `--allow-cidr` nothing is opened; add your address later with
  `python deploy/aws/awsrun.py demo-open --allow-cidr <a.b.c.d>/32`. Only single addresses and ranges up to a /24
  are accepted, never `0.0.0.0/0`.
- The port speaks TLS with a certificate made on the instance (valid 7 days). Its SHA-256 fingerprint is printed
  and saved; `demo-status` refuses to talk to a server that shows another one. `curl -k` and `verify=False` in the
  examples skip that check: fine for a test from the one allowed address, not for anything else.
- Every API call needs the access token (`Authorization: Bearer ...`), made on the instance at launch (256 random
  bits). It travels to you through the kit's private S3 bucket, is shown once by `demo-up` (not with
  `--hide-token`) and is stored only in `~/.pgw/aws/state-<owner>.json` and `demo-<owner>.txt`, both mode 0600.
  PGW Chat's page takes it from the link's `#token=` part, which browsers never send to a server.
- No AWS credential reaches an instance. `demo-down` deletes the token with everything else.

### Commands

| command | what |
|---|---|
| `demo-up [--allow-cidr A/32] [--ttl-min 120] [--no-wait] [--hide-token] [--capacity-wait-min 15]` | launch, wait until ready, print how to reach it. `--no-wait` returns after launching; `demo-wait` picks the wait up again |
| `demo-open --allow-cidr A/32` | open the client's TLS port to one more address |
| `demo-status` | both instances, minutes left on each watchdog, cost per hour and spent, each stage, whether the two services answer, and a 20-token speed test through the OpenAI endpoint (from your machine when the port is open to it, else run on the instance) |
| `demo-down` | terminate the instances, delete the bucket and both security groups, forget the token; ends with a count of what remains under your owner tag (must be all zero) |

Everything the kit creates is tagged `Project=pgw-test` and `Owner=$PGW_AWS_OWNER`, and the commands touch only
resources with both tags, so two people can use one account. Instead of the three `AWS_*` variables you can set
`PGW_AWS_ENV_FILE` to a shell file that exports them.

### If something goes wrong

- *"no GPU capacity"*: the region has no free `g6e.xlarge` right now. `demo-up` keeps trying for 15 minutes
  (`--capacity-wait-min`); nothing is running or billed while it does.
- *`AuthFailure` from AWS at the very start*: seen once tonight, gone on the next try with the same values: run
  the command again.
- *A stage prints FAILED*: the line names the log to read (`awsrun.py log <role> <n>`). The instances stay up for
  inspection until their watchdogs fire; `demo-down` stops the cost at once.
- *The browser cannot connect*: your address changed, or you launched without `--allow-cidr`: run `demo-open`.
- The onboarding results (each step, `pgw setup`'s and `pgw status`'s lines, speeds, the profile the client
  chose) are fetched to `~/.pgw/aws/demo-<owner>-results/`.

### Measured on 2026-12-01

Two full runs with owner `kit-eng` in us-east-2b, both taken down again with `demo-down` (0 instances, 0 security
groups, 0 volumes, bucket deleted). Speeds are tokens per second while the answer streams (after the first
token), 64-token answers, speculation off.

| | run 1 (09:16 UTC) | run 2 (10:04 UTC, one command, nothing touched) |
|---|---|---|
| `demo-up` to `READY` | not clean: 4.2 min waiting for a free GPU server, then a bug in the kit (fixed, below) | **11.9 min** |
| provider ready (software, model packed, platform up) | 7.9 min after launch | 8.2 min |
| onboarding flow | all steps PASS | all steps PASS |
| OpenAI endpoint | 18.7 / 17.0 / 18.6 | 19.7 / 21.4 / 19.1 |
| PGW Chat (its API, what the page calls) | 17.5 / 18.0 / 19.4 | 18.9 / 20.4 / 20.1 |
| PGW Chat in a headless browser (the page's own figure) | 17 | 19 |
| first token | 0.9 to 1.1 s | 0.9 to 1.0 s |
| `pgw setup` said | "Expect about 10.6 tokens per second" | "Expect about 18.2 tokens per second" (after the fix below) |

The onboarding flow, step by step (run 2; run 1 within a few seconds of it):

| step | result | time |
|---|---|---|
| sign up in a headless browser with the sign-up link | PASS | 0.2 s (after a 27 s browser install) |
| create an API key | PASS | 0.1 s (0.4 s from the link to the key) |
| quickstart shows the model, the region and the three commands | PASS | 0.1 s |
| `pgw setup --model qwen2.5-7b-instruct` | PASS, 6 of 6 steps | 84 s (11 GB of model data, first masks 25 s) |
| the same command again | PASS | 10 s |
| first chat call through the library | PASS, every result verified | 17 s for the process, 8.7 s for the call |
| `pgw status` | PASS | 1.3 s |
| no secret in any URL or output | PASS | |

`pgw setup` printed (run 2):

```text
Machine: 32 CPUs, 62 GB memory.
Connection: 0.12 ms to the service, same data centre. The fastest settings are on.
Model: qwen2.5-7b-instruct downloaded and verified.
Masks: ready, enough for about 1 answer; more are made in the background.
Ready. Expect about 18.2 tokens per second.
```

`pgw status` printed:

```text
Speed: about 18.2 tokens per second expected (no answer yet).
Masks: enough for about 1 answer.
Everything is healthy.
```

**The automatic profile chose the settings the benchmarks found best**, with nothing set by hand: same-zone
profile, reply polling up to 4000 us, 12 mask factory threads pinned to CPUs 0-11,16-27, decoding on CPUs
12-15,28-31, CPU idle states held (`pgw status --verbose` and the process affinities, in `profile.txt` of the
results). No change to the profile was needed.

Found and fixed on the way:

- `pgw setup` measured the round trip before the CPUs were kept awake (0.33 to 0.38 ms) and so expected 10.6
  tokens/s on a machine that then did 18. It now measures again with the CPUs awake (0.12 ms) and takes the speed
  from the split measured on AWS (`pgw.sdk.sizing.same_zone_tok_s`): 18.2.
- PGW Chat prints its link on stderr; the kit's front door looked in stdout (run 1's failure).
- A GPU instance can take ten minutes to finish shutting down; `demo-down` now waits up to 20 minutes before it
  deletes the security groups and verifies.

Not tested: the path from a laptop on the internet. This build machine's outbound traffic is intercepted, so the
public path was checked from the provider instance through its public address instead: before `demo-open` the
port timed out; after `demo-open --allow-cidr <that address>/32` it answered with the pinned certificate, served
PGW Chat's page and refused both APIs without the token (401). A real browser on a real laptop has not opened
the page; the headless browser on the client instance has, through the same TLS port.
