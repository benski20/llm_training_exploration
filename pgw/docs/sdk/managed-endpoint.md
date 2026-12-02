# A managed private endpoint in your own AWS account

You do not need to own a server, or to know how to set one up. One click creates, inside **your** AWS account
and network, an endpoint that speaks the OpenAI API. Your applications point their existing OpenAI client at
it. The server behind it is chosen, placed, kept healthy and updated for you.

The server is the one machine that sees your prompts and answers in plain text. That is why it runs in your
account, under your control, and not in ours: we never host it, and we have no login, no role and no access to
its data.

> **Status, 2026-12-01: not launched yet.** The template passes its offline checks and has never been launched
> in a real account. The steps on the server that it copies (the machine settings, `pgw setup`, `pgw sdk serve`
> as a service) run in our live test kit. Treat a first launch as a test. The technical reference, with what
> is and is not tested, is [deploy/aws/customer](../../deploy/aws/customer/README.md).

## Three steps

1. In your PGW console, open *Quickstart*, choose **I need a server** and press **Launch in AWS** (the button
   is there once we have turned it on for your region). It opens AWS CloudFormation in your account, in the right
   region, with everything filled in except one field.
2. Paste your **API key** into that field, tick the box that lets the stack create its own roles, and press
   *Create stack*.
3. When the stack is complete, run one line in a shell that is signed in to your AWS account, on a machine
   inside your network. It sets the two values every OpenAI client reads, the endpoint's address and its access
   token, and your existing code then runs unchanged:

   ```bash
   eval "$(aws cloudformation describe-stacks --stack-name pgw-ep-endpoint \
     --query "Stacks[0].Outputs[?OutputKey=='Connect'].OutputValue" --output text)"
   ```

   ```python
   from openai import OpenAI
   client = OpenAI()          # reads OPENAI_BASE_URL and OPENAI_API_KEY
   print(client.chat.completions.create(model="qwen2.5-7b-instruct",
         messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
   ```

   The same line is in the stack's **Outputs** as `Connect`, next to `EndpointUrl` and `TryIt`, a ready `curl`
   request.

## Reaching your endpoint

By default the endpoint is **private**: it has an address inside your network and nothing on the internet can
connect to it. Your applications reach it from the same network (VPC), or from another one that has a route
to it: VPC peering, a transit gateway, your VPN or Direct Connect. If you did not name a network, the stack
made a small one of its own, which is right for a trial; for applications in your existing network, give the
stack that network's `VpcId` and a subnet (the reference says how).

Two ways to say who may call, both in the form:

- `AllowedCidr`: up to eight address ranges, separated by commas. Empty means every private address that can
  route to the endpoint.
- `ClientSecurityGroup` (an output): a security group without rules. Attach it to an application in the
  endpoint's network and that application may call, whatever its address.

**From outside your network** the endpoint is only ever offered encrypted. Set `InternetFacing=yes` together
with a certificate from AWS Certificate Manager (`CertificateArn`), the name on it (`DomainName`, for example
`llm.example.com`) and the public addresses that may call (`AllowedCidr`). The endpoint then speaks TLS 1.2
or newer on port 443 and admits those addresses only. Give `HostedZoneId` and the stack also creates the DNS
record. The form refuses a public address without a certificate or without that list.

With a certificate the private endpoint speaks TLS too; without one, requests inside your network are plain
HTTP. The output `Encryption` says which applies to your stack.

The form has one switch that you should leave alone: `AllowUnencryptedTest`. It lets a public address start
without a certificate, for a first functional test with made-up prompts. Requests, answers and the access
token then cross the internet unencrypted.

## The access token

Every request must carry an access token, so that reaching the endpoint is not enough to use it. The stack
makes the token (43 random characters) and keeps it in your AWS Secrets Manager. We never see it, and it is
not in any link, output, tag or log.

You do not have to copy it by hand:

- **One line** (`Connect`, above) reads it with your own AWS sign-in and sets it for your shell.
- **One click:** the output `AccessTokenConsole` is a link to the token's page in your AWS console; press
  *Retrieve secret value*.
- **From the client library:** `pgw endpoint env --stack pgw-ep-endpoint` prints the same line as `Connect`,
  and in Python `from pgw.sdk.endpoint import from_stack` gives a ready OpenAI client:
  `client = from_stack("pgw-ep-endpoint")`. Both need `boto3`.
- **For applications:** the output `AccessTokenSecret` names the secret, so that a service reads it at start
  the way it reads its other secrets.

Who may read the token is decided by your own AWS permissions on that one secret.

- **Your own token.** If your secrets are issued elsewhere, put the token into a secret of your own and give
  the form its ARN (`AccessTokenSecretArn`). The stack then makes none.
- **No token.** `RequireToken=no` turns the token off for a private endpoint. Then the network rules alone
  decide who may call: you cannot tell callers apart, or shut one out without changing those rules.
- **Signing requests with AWS credentials** instead of a token is not offered: OpenAI clients cannot do it.
  Reading the token through AWS permissions gives the same control with no change to your applications.

## What the click creates

All of it in your account, all of it visible in the stack's *Resources* tab:

| what | why |
|---|---|
| your API key as a secret in AWS Secrets Manager | the server reads it from there; it is never in a start-up script, a tag, a log or an output |
| an access token, also a secret | every request to the endpoint must carry it |
| one server (32 CPUs; the type is chosen from the model, with four fallback types if AWS has none free) | it runs `pgw sdk serve`, the OpenAI-compatible service of the client library |
| a group that keeps that one server running | a server that stops answering is replaced automatically |
| an internal load balancer | one address that stays the same when the server is replaced; it is the `EndpointUrl` |
| firewall rules (security groups) | only your private network can call the endpoint; nothing on the internet can, unless you name the addresses and give a certificate; no SSH |
| a role for the server | it may read those two secrets and write its own logs and metrics; nothing else |
| a log group in your CloudWatch Logs | the server's start-up log and service log |
| a small network (VPC), only if you named none | so that a trial needs no preparation |

The server is placed in the same data centre zone as our GPUs, because every generated token needs about a
hundred small exchanges with them. You do not need to know which zone that is: the link carries it.

## What it costs to run

You pay AWS, not us, for what the stack runs: your cloud's price for the chosen server, its disk (150 GiB),
the load balancer, the two secrets, the logs and the network traffic. The server is the main item. On-demand
Linux prices in us-east-2 on 2026-12-01, as recorded by our test tooling (`deploy/aws/awsrun.py`); check the
current AWS price list for your region:

| server type | per hour |
|---|---|
| c8i.8xlarge (first choice) | $1.50 |
| c7i.8xlarge | $1.43 |
| m8i.8xlarge | $1.69 |
| m7i.8xlarge | $1.61 |
| r7i.8xlarge (last choice) | $2.12 |

The server runs all the time. Network traffic between the server and our service can be a real item at
volume, because the protocol moves several megabytes per token: the reference lists the AWS price pages to
check and the paths we still have to measure. During an update two servers run for a while.

## What we can and cannot see

| | |
|---|---|
| your prompts and answers | **We cannot see them.** They exist in plain text only on the server in your account. Our GPUs receive masked data that is random to them, and the server checks every result |
| your API key | It is in your Secrets Manager. We know the key, because we issued it; we do not see where or how you store it |
| the server | **We have no access.** The stack creates no role, user or key for us. Nobody can log in over SSH. A shell through AWS Session Manager exists only if you turn it on, and then only for your own administrators |
| logs and metrics | They go to your CloudWatch, not to us. The service does not log the content of requests |
| what we do see | the masked traffic your server sends to our service, when and how much, from which address, and which model your key uses |

**The software is the remaining trust.** Whoever can change the software on the server could, in principle,
read what it handles. This is how that is contained, and what is still open:

- You can read most of what runs: the release is Python code, readable as installed (three native parts are
  compiled). It is under a proprietary licence today, not published as open source.
- The server installs one named release and, when the link carries its hash, only the file with exactly that
  SHA-256.
- Updates wait for you by default (`UpdatePolicy=approve`): nothing on the server changes until you change the
  version yourself.
- **Not there yet:** the client's source is not published, releases are not signed, and builds are not
  reproducible, so today you cannot verify independently what a release was built from. Until then, the hash
  you approve pins the exact file, and nothing more.

**A later option, not in this version: a vendor lifecycle role.** Some customers will want us to operate the
server for them. That would be a role in your account that we may assume, created only if you ask for it, and
limited to three things on this one group of servers: start a server, replace a server, change the server
size. It would have no access to the secrets, the logs, the network settings or a shell, and you could delete
it at any time; every use would be in your CloudTrail. Its caveat is the one above: a party that can replace
the server decides which software version starts. What would have to be true before we offer it: the client's source is open, releases
are signed and reproducibly built, the role may only start such releases, and with `approve` only versions you
have approved.

## Keeping it healthy

Nothing to do. The load balancer asks the server every 30 seconds whether it is alive. A crashed service is
restarted on the server within seconds. A server that stays silent for a few minutes is replaced by a new one
at the same address. With one server, the endpoint is unavailable while its replacement starts (a new server
downloads the model and makes its first masks; expect tens of minutes, not yet measured for this template).

## Updating

- **You approve (default).** We tell you when a release is out, with its version and hash. You open the stack,
  choose *Update*, and change `PackageVersion` (and the hash). CloudFormation starts a new server, waits until
  it answers, then retires the old one; the endpoint stays up. Answers that are being streamed by the old
  server get five minutes to finish. The first answers from the new server are slower while it builds its
  stock of masks.
- **Automatic.** Set `UpdatePolicy=automatic` and the server is also replaced once a week by a fresh one with
  the newest operating system image and the same pinned release. It does not move you to a new PGW release on
  its own: that waits for signed releases.

## Removing it

Delete the stack in CloudFormation. That removes the server, its disk, the load balancer, the roles, the log
group, the secrets and the network the stack created. Nothing of yours outside the stack is touched. Revoke
the API key in the PGW console if you no longer need it.

## If you would rather not use CloudFormation

- **Your own server.** The one line in [Onboarding](onboarding.md) sets up any Linux server in the right
  region; `pgw sdk serve` then gives it the same endpoint.
- **Kubernetes.** A first container image definition exists (`deploy/aws/customer/endpoint.Dockerfile`); it has
  not been built or run, and there is no Helm chart yet.
- **Terraform.** Not available yet.
