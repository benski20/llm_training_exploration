# PGW on AWS: launch the gateway in your VPC

One stack gives you an OpenAI-compatible endpoint inside your own network. Your prompts and answers stay on
your instance; our GPUs only ever see masked data.

> This template has not been launched for real yet. It passes `cfn-lint` and the offline tests in
> `tests/deploy/test_aws_customer_template.py`; treat a first launch as a test.

1. **Store your API key.** In AWS Secrets Manager, create a secret whose value is the key (`pgw_live_...`), for
   example named `pgw/api-key`.
2. **Launch the stack** in the region of your key. Choose your VPC, a subnet in the availability zone we name for
   that region, a size, and the name of the secret:

   `https://console.aws.amazon.com/cloudformation/home?region=REGION#/stacks/quickcreate?templateURL=TEMPLATE_URL&stackName=pgw-gateway&param_ApiKeySecretName=pgw/api-key`

3. **Use it.** When the stack is complete (about 20 to 40 minutes), its *Outputs* tab shows the endpoint and the
   expected speed. Point any OpenAI client at it:

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="http://10.0.1.23:8000/v1", api_key="unused")
   print(client.chat.completions.create(model="qwen2.5-7b-instruct", messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
   ```

That is all. Everything below is reference.

## Reference

### The launch link

`TEMPLATE_URL` is the HTTPS address of `pgw-customer.yaml` in an S3 bucket (CloudFormation only reads templates
from S3): `https://BUCKET.s3.REGION.amazonaws.com/pgw-customer.yaml`. `REGION` is the region of your key. Any
parameter can be pre-filled with `&param_NAME=VALUE`. From the command line:

```bash
aws cloudformation deploy --stack-name pgw-gateway --template-file pgw-customer.yaml --capabilities CAPABILITY_IAM \
  --parameter-overrides VpcId=vpc-... SubnetId=subnet-... Size=Medium ApiKeySecretName=pgw/api-key
```

The stack creates an IAM role, so the console asks you to acknowledge that (`CAPABILITY_IAM`).

### What it creates

- One gateway instance (Amazon Linux 2023, an Intel type with AMX) with an encrypted disk and IMDSv2 only.
- A security group: the gateway's port from private addresses only; outbound to the PGW service and HTTPS.
- An IAM role that may read that one secret and nothing else of yours (plus AWS Systems Manager access, so you can
  open a shell on the instance without SSH keys or an inbound port).
- On the instance: the `pgw-sdk` package in `/opt/pgw`, `pgw setup` (machine and connection check, the model's
  public data, the first masks), the root helper that keeps the CPUs awake between messages, turns the
  network card's interrupt coalescing off and sets socket busy polling (`pgw sdk hold-idle --install`), and the gateway as a systemd service (`pgw-gateway`, user `pgw`). The service
  reads the API key from your secret at each start and keeps it in memory (`/run`) only.
- The stack finishes when the gateway answers on its port, and fails with the reason if it does not.

### Parameters

The four you choose:

| parameter | meaning |
|---|---|
| `VpcId` | the VPC your applications run in |
| `SubnetId` | a subnet of it in the availability zone we name for your region, with a route to the internet |
| `Size` | `Small` (c7i.4xlarge, 16 vCPUs: trying it out), `Medium` (c7i.8xlarge, 32 vCPUs: the measured configuration, default), `Large` (c7i.12xlarge, 48 vCPUs: several answers at once) |
| `ApiKeySecretName` | the name of the secret that holds the API key; the key itself never appears in the template, the stack's parameters or the instance's start-up script |

Advanced (defaults are right for most installations):

| parameter | default | meaning |
|---|---|---|
| `Model` | `qwen2.5-7b-instruct` | the model the gateway serves |
| `AllowedCidr` | empty | who may call the gateway's port. Empty: private addresses only (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16). Set your VPC's CIDR to admit nothing but your VPC |
| `GatewayPort` | 8000 | the OpenAI-compatible port |
| `ApiKeyStore` | `SecretsManager` | `SsmParameter`: `ApiKeySecretName` names an SSM Parameter Store SecureString instead |
| `ProviderCidr` | 0.0.0.0/0 | the address range of the PGW service; set it to narrow the outbound rule |
| `ProviderPortFrom`, `ProviderPortTo` | 8443, 8444 | the service's ports (the address in your key's Quickstart page shows the first) |
| `MaskWorkers` | 0 | 1 adds a mask box (below) |
| `MaskWorkerInstanceType` | c7i.8xlarge | its instance type |
| `DiskGiB` | 200 | disk per instance (model data about 13 GB at 7B; mask stock up to about 100 GB) |
| `PackageSpec` | `pgw-sdk` | the pip requirement installed; pin a version for repeatable launches |
| `ImageId` | Amazon Linux 2023 | the machine image |

Outputs: `Endpoint` (the base URL), `Result` (what `pgw setup` reported: the expected speed and anything to fix),
`Model`.

### The right zone

Speed depends on the gateway being in the same availability zone as our GPUs: every token is about a hundred
round trips. Zone *names* (`us-east-1a`) are shuffled per account; zone *IDs* (`use1-az4`) are not, so we name the
zone by ID. Find a subnet's zone ID in the VPC console (the *Availability Zone ID* column) or with
`aws ec2 describe-subnets --query 'Subnets[].[SubnetId,AvailabilityZoneId]'`. If the instance ends up elsewhere,
the stack still completes and the `Result` output carries one warning with the fix.

### What it costs to run

To verify against the current AWS price list for your region; on-demand, us-east-1, at the time of writing:

| size | instance | about per hour | about per month |
|---|---|---|---|
| Small | c7i.4xlarge | $0.71 | $520 |
| Medium | c7i.8xlarge | $1.43 | $1,040 |
| Large | c7i.12xlarge | $2.14 | $1,560 |

Plus the disk (200 GiB gp3: about $16 a month), the secret (about $0.40 a month) and data transfer, which can be
the largest item: read the next section before production traffic. The instance runs all the time; the masks are
made on its CPUs whether or not requests arrive, up to a full stock, then it idles.

### Networking between your account and ours, and what the bytes cost

Our protocol moves about 10 MB per token between the gateway and our GPUs (masked data, both directions
together). At 100 tokens per GB, per-gigabyte charges matter more than anything else here. All figures below are
AWS list prices as we understand them and are things to verify for your region and account before you rely on
them:

| path | how | per-GB charge to verify | at 10 MB per token |
|---|---|---|---|
| public addresses, same region (the default of this template) | the gateway has a public address or an internet gateway route and reaches our public endpoint | in-region traffic over public or Elastic IP addresses is commonly billed at $0.01 per GB in each direction | about $100 per million tokens |
| through a NAT gateway | a private subnet whose default route is a NAT gateway | the NAT gateway's data-processing charge (about $0.045 per GB) on top of the above | about $450 per million tokens more: avoid this path |
| VPC peering, or a subnet we share with your account | a peering connection between your VPC and ours, or a subnet of our VPC shared through AWS Resource Access Manager; traffic stays on private addresses | AWS documents traffic that stays within one availability zone as free of data-transfer charges, including over a peering connection; across zones it is $0.01 per GB in each direction | nothing in the same zone, if that holds for your account |
| PrivateLink | an interface endpoint in your VPC to an endpoint service of ours | an hourly charge per endpoint and zone plus about $0.01 per GB processed | about $100 per million tokens plus the hourly charge |

What follows from this, to be confirmed with a real bill:

- Do not put the gateway behind a NAT gateway. If the subnet must be private, ask us for peering or a shared
  subnet.
- For production volume, VPC peering or a shared subnet in the same zone is the path to ask for: it is the only
  one above without a per-gigabyte charge, and it is also the shortest network path. Peering needs
  non-overlapping address ranges and a route on each side; a shared subnet puts your gateway into our VPC's
  address space, so your applications then reach it over your own peering or transit.
- PrivateLink is the simplest to operate across accounts (no routes, no address planning) but carries the
  per-gigabyte charge, and it adds a network hop whose latency we have not measured.
- With peering or a shared subnet, set `ProviderCidr` to our private range.

None of these paths has been set up with this template yet.

### What is automatic on the instance

`pgw setup` measures the connection and, when it is a same-data-centre link, the gateway applies the matching
machine settings by itself at every start: the mask factory keeps to its own CPU cores so that decoding has free
ones, the connection polls for replies instead of sleeping, and the CPUs are kept out of their deep idle states.
The root helper also turns the network card's interrupt coalescing off and sets socket busy polling to 50 us
(measured together at Qwen2.5-32B only; they cost kernel CPU time while a socket waits and more interrupts under
bulk traffic; `sudo /opt/pgw/bin/pgw sdk hold-idle --uninstall` removes the helper and puts the previous values
back when no client still holds them, `sudo /opt/pgw/bin/pgw sdk net-restore` puts them back at once;
`pgw status --verbose` says whether they are in effect and which processes hold them).
`pgw status` on the instance shows the speed, the masks ready and anything to fix; `pgw status --verbose` shows
every detail. See `docs/sdk/onboarding.md`.

### The mask box (`MaskWorkers=1`)

For many answers at once, a second instance can make masks for the gateway: an auto-scaling group of one
instance (it is replaced if it fails) running `pgw maskbox serve --source plain`, which makes masks from the
model's public weights on its own CPUs and needs no API key. It publishes a pairing string as an SSM SecureString
parameter (`/pgw/STACK/mask-box-pairing`) that only the gateway's role may read; the gateway reads it at start and
falls back to its own mask factory when the box cannot deliver. The gateway pairs with one box, so the group is
limited to one instance; size it with `MaskWorkerInstanceType`. Open points: a replaced box gets a new identity,
so the gateway service must be restarted to pair again (`systemctl restart pgw-gateway`), and the box's speed on
CPUs has not been measured.

### Operating it

- Shell: AWS Systems Manager, *Session Manager*, then `sudo -u pgw env PGW_STATE_DIR=/var/lib/pgw/state
  PGW_CACHE_DIR=/var/lib/pgw/cache /opt/pgw/bin/pgw status`.
- Logs: `/var/log/pgw-bootstrap.log` (start-up), `journalctl -u pgw-gateway` (the service).
- Rotating the API key: update the secret, then `systemctl restart pgw-gateway`.
- The port is plain HTTP inside your network. For TLS put an internal load balancer in front; for a bearer token
  add `--token-file` to the service's command.
- A cluster placement group is not used and not needed for the measured speed.
