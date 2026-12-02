# A managed endpoint in your own AWS account

You do not need to own a server, or to know how to set one up. One click creates, inside **your** AWS account
and network, an endpoint that speaks the OpenAI API. Your applications point their existing OpenAI client at
it. The server behind it is chosen, placed, kept healthy and updated for you.

The server is the one machine that sees your prompts and answers in plain text. That is why it runs in your
account, under your control, and not in ours: we never host it, and we have no login, no role and no access to
its data.

> **Status.** The private endpoint was launched in a real account twice on 2026-12-01 and answered. The
> **public option** (below) was added on 2026-12-02 and is **not launched yet**: it passes its offline checks,
> and what only AWS can confirm is listed in the technical reference,
> [deploy/aws/customer](../../deploy/aws/customer/README.md). Treat its first launch as a test.

## Three steps

1. In your PGW console, open *Quickstart*, choose **I need a server** and press **Launch in AWS** (the button
   is there once we have turned it on for your region). It opens AWS CloudFormation in your account, in the right
   region, with everything filled in except one field.
2. Paste your **API key** into that field, tick the box that lets the stack create its own roles, and press
   *Create stack*.
3. When the stack is complete, run one line in a shell that is signed in to your AWS account: on a machine
   inside your network, or, if you chose public access, anywhere. It sets the two values every OpenAI client
   reads, the endpoint's address and its access token, and your existing code then runs unchanged:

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

One choice in the form, `Access`:

- **private** (the default): the endpoint is reachable only inside your network.
- **public**: the endpoint is reachable from the internet over HTTPS, at an address AWS gives it, protected by
  the access token. You need no domain and no certificate. Choose private to keep it inside your network.

### Public: an https address that works from anywhere

With `Access=public` the stack adds Amazon CloudFront, in your account, in front of the endpoint. The output
`EndpointUrl` is then an https address under `cloudfront.net` with a name AWS assigns, and `Connect` works from a laptop
at home the same way it works inside your network. The chat page is at `ChatUrl`.

- **Everything is still in your account.** The address and its certificate are AWS's, assigned to a resource
  you own. We are not in the path of your requests, we hold no certificate key and we own no name. We
  deliberately do not offer an address under a domain of ours: whoever controls a name can point it somewhere
  else and impersonate your endpoint, and that must not be us.
- **The server stays private.** It still has no public address. The load balancer in front of it stays internal
  and admits CloudFront (and the client group) only, so there is no way in from the internet that goes around
  CloudFront.
- **Where encryption ends.** Your request is encrypted (HTTPS only, TLS 1.2 or newer) from your application to
  CloudFront, an AWS service running in your account. From there it travels to your server inside your VPC as
  plain HTTP, over AWS's network and never over the internet. That last hop is not encrypted: CloudFront can
  only encrypt it towards a certificate for a name, which is the thing this option spares you. Our GPUs still
  receive only masked data; nothing about what we can see changes.
- **Banks and similar:** prefer private. If you need access from outside, use your own name and certificate
  (next section) when your rules require that you hold the certificate, that TLS reaches your own load
  balancer, that only named addresses may connect at the network level, or that no content-delivery service
  sits in the path. Public is for teams who want a URL and a key, like any hosted API.
- **Limits.** A request ends if the server sends nothing for 120 seconds. A streamed answer sends every token
  as it is made, so only the wait for the first token counts, and an answer may last as long as it needs. An
  answer that is not streamed sends nothing until it is complete: from outside, ask for streaming for anything
  that could take longer than two minutes. A request may be up to 8 MiB.
- **Cost.** Nothing while idle: CloudFront has no fixed fee, and each month the first terabyte and the first
  ten million requests are free. After that you pay AWS's CloudFront prices.
- **Fewer callers.** Give `AllowedCidr` the public addresses of your offices and applications and CloudFront
  refuses everyone else before the request reaches your server.

### Public is held to the standard of any hosted API

What that means, line by line, and where it is not met yet. "The service" is `pgw sdk serve` on your server.

| | how it is met | status |
|---|---|---|
| HTTPS only, modern TLS | plain HTTP is refused, not redirected. TLS 1.2 or 1.3 only: AWS's own certificate setting would still accept 1.0 and 1.1, so a rule at CloudFront refuses them. Answers carry a one-year HSTS header | built; the TLS rule is to be confirmed at the first launch |
| no way around the front door | the server has no public address; the load balancer is internal and admits CloudFront and the client group only. Applications inside your VPC that you put in the client group can still call the load balancer directly, with the token | built |
| authentication | every request needs the access token, the chat's own calls included (it signs in with the same token). 43 random characters (256 bits), made in your Secrets Manager. It is never in an address, a log, a tag or an output, and it is compared in constant time | met |
| abuse protection | AWS Shield Standard, which CloudFront includes at no charge, absorbs network floods. Request bodies are limited to 8 MiB; a silent connection ends after 120 seconds. **The service does not yet limit the rate of requests or of wrong tokens.** A wrong token costs an attacker one guess in 2^256, but a flood of requests can still occupy your server. Until the service has its own limit, attach an AWS WAF rate rule (`WebAclArn`; AWS charges about 6 USD a month plus 0.60 USD per million requests) | partly met |
| key management | the token exists only in your Secrets Manager. To revoke it, change the secret and replace the server (output `Servers`); the new server starts with the new token. **There is no overlap during which the old and the new token both work**, so a rotation interrupts callers that still hold the old one | partly met |
| logging | never bodies, never the token. With `AccessLogs=yes`, CloudFront writes one line per request (time, caller address, path, status, bytes) to an S3 bucket in your account (`AccessLogBucket`), kept for `LogRetentionDays`. **Off by default, and there is no ready alarm for repeated wrong tokens yet**; the service itself writes no access log | partly met |
| browser safety | no CORS header is sent, so a web page from another site cannot read answers. CloudFront adds HSTS and a no-sniffing header; the chat page checks the origin of every change and sets its own headers | met at the front door |
| least privilege, no access for us | unchanged: the stack creates no role, user or key for us, and CloudFront is yours | met |
| an allow-list of addresses | `AllowedCidr`, enforced at CloudFront | built |

### How this compares with a hosted AI API

| | a hosted AI API | your endpoint with `Access=public` |
|---|---|---|
| address | the vendor's name and certificate | AWS's name and certificate, on a resource in your account |
| encryption in transit | HTTPS to the vendor | HTTPS to CloudFront in your account, then plain HTTP inside your VPC |
| authentication | an API key the vendor issues and stores | a token that only you hold, in your Secrets Manager |
| who can read your prompts | the vendor: its servers process them in plain text | **only your own server.** The GPU provider (us) receives masked data that is random to it |
| rate limits and abuse controls | the vendor's, built in | AWS's flood protection built in; rate limits are yours to add (AWS WAF) until the service has its own |
| logs | the vendor's, under its retention policy | yours, in your account, off unless you turn them on |
| who operates it | the vendor | you own it; the stack keeps it running, and you approve updates, rotate the token and pay AWS |

### Private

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

### Your own name and certificate

From outside your network the endpoint is only ever offered encrypted. Besides `Access=public` there is the
way for organisations with their own domain: set `InternetFacing=yes` together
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
| only with `Access=public`: a CloudFront distribution, its private connection to the load balancer, and a small rule that runs at CloudFront | the https address that works from anywhere; the rule refuses old TLS versions and callers outside `AllowedCidr` |
| firewall rules (security groups) | only your private network can call the endpoint; nothing on the internet can, unless you choose public access or name the addresses and give a certificate; no SSH |
| a role for the server | it may read those two secrets and write its own logs and metrics; nothing else |
| a log group in your CloudWatch Logs | the server's start-up log and service log |
| a small network (VPC), only if you named none | so that a trial needs no preparation |

The server is placed in the same data centre zone as our GPUs, because every generated token needs about a
hundred small exchanges with them. You do not need to know which zone that is: the link carries it.

## What it costs to run

You pay AWS, not us, for what the stack runs: your cloud's price for the chosen server, its disk (150 GiB),
the load balancer, the two secrets, the logs and the network traffic. Public access adds nothing while idle.
The server is the main item. On-demand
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
group, the secrets, the network the stack created and, with public access, the CloudFront distribution (allow
a quarter of an hour for that). A bucket of access logs, if you turned them on, stays until you delete it. Nothing of yours outside the stack is touched. Revoke
the API key in the PGW console if you no longer need it.

## If you would rather not use CloudFormation

- **Your own server.** The one line in [Onboarding](onboarding.md) sets up any Linux server in the right
  region; `pgw sdk serve` then gives it the same endpoint.
- **Kubernetes.** A first container image definition exists (`deploy/aws/customer/endpoint.Dockerfile`); it has
  not been built or run, and there is no Helm chart yet.
- **Terraform.** Not available yet.
