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
as each stage finishes; after **about MEASURED_READY minutes** it prints each onboarding step with PASS or FAIL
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
within about a second. MEASURED_SPEED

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
- *A stage prints FAILED*: the line names the log to read (`awsrun.py log <role> <n>`). The instances stay up for
  inspection until their watchdogs fire; `demo-down` stops the cost at once.
- *The browser cannot connect*: your address changed, or you launched without `--allow-cidr`: run `demo-open`.
- The onboarding results (each step, `pgw setup`'s and `pgw status`'s lines, speeds, the profile the client
  chose) are fetched to `~/.pgw/aws/demo-<owner>-results/`.

### Measured on 2026-12-01

MEASURED_DETAILS
