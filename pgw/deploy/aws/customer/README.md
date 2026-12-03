# PGW on AWS: a managed endpoint in your own account

One stack gives you an OpenAI-compatible endpoint inside your own AWS account. The stack chooses the server, puts
it in the right zone, replaces it when it fails and updates it. Your prompts and answers stay on that server. Our
GPUs only see data encrypted with one-time masks, and we get no role, login or data access in your account.

> **Status.** The private path has been launched for real three times. The public path (CloudFront) has been
> launched once. A launch in an AWS account other than the one our service runs in has not been tested yet: treat
> the first one as a test. The table under Reference has the detail. The customer page is
> [docs/sdk/managed-endpoint.md](../../../docs/sdk/managed-endpoint.md).

1. **Open the link** from your PGW platform (it fills in everything that is not secret):

   `https://console.aws.amazon.com/cloudformation/home?region=REGION#/stacks/quickcreate?templateURL=TEMPLATE_URL&stackName=pgw-ep-endpoint&param_ServiceZoneId=ZONE_ID`

2. **Paste your API key** into the `ApiKey` field (`AccessToken` below it is optional), tick the box that allows the stack to create its own roles,
   and press *Create stack*. Wait for the status `CREATE_COMPLETE` (6 minutes in our launches). If the stack
   fails, its *Events* tab names the reason: delete the stack and launch again.
3. **Use it.** Run the line called `Connect` in the stack's *Outputs* tab, in a shell inside your network (with
   `Access=public`: in any shell). Your existing OpenAI code then uses the endpoint unchanged. `TryIt` is a ready
   `curl` line.

That is all. Everything below is reference.

## Reference

### Status: what is tested and what is not

Template version 2, as recorded in `STATUS.md` (2026-12-02 section) and the launches made since.

| part | status |
|---|---|
| private endpoint (the default) | **launched three times** in a real AWS account. The first attempt failed on a security-group rule description (fixed, with a test); the next launches reached `CREATE_COMPLETE` in 6 minutes |
| `bootstrap.sh` on a fresh server | **passes**: `runinstances_test.sh` installs the release wheel on a server with nothing on it and checks the result (see the test plan) |
| public endpoint (`Access=public`, CloudFront) | **launched once.** The items under "What only a launch can confirm" stay listed until each is recorded as confirmed |
| a launch in another AWS account than the service's (cross-account) | **untested** |
| your own name and certificate (`InternetFacing=yes`, `CertificateArn`, `DomainName`, `HostedZoneId`) | not launched; the form's rules and the outputs are checked offline by the tests |
| token rotation, replacement of a failed server, rolling update, scheduled refresh | not rehearsed on a launched stack |
| `AccessToken`, `ListOnPlatform`, `PlatformUrl`, `ConversationReuse` (added 2026-12-03) | **not launched.** Checked offline by the tests and `cfn-lint`. The servers' settings now name the endpoint's public address; with `Access=public` that is the CloudFront name, so the servers start only once the distribution exists, which should lengthen a public launch by about the servers' setup time (an estimate, not measured) |
| `pgw endpoint env`, `pgw.sdk.endpoint.from_stack` | tested with `boto3` replaced by a stub; no run against AWS is recorded |
| the `pgw-sdk` package on the public Python package index | **not there** (checked 2026-12-01). A launch needs `PackageUrl` and `PackageSha256`. No release is signed |
| PrivateLink (`ProviderServiceName`) | design only: our side does not exist |
| `endpoint.Dockerfile` | not built, not run, not linted |
| Terraform module | not written. `deploy/customer-cloud/aws` is an older Terraform template for a different topology |

### The launch link

`TEMPLATE_URL` is the HTTPS address of `pgw-customer.yaml` in an S3 bucket (CloudFormation reads templates only
from S3): `https://BUCKET.s3.REGION.amazonaws.com/pgw-customer.yaml`. `REGION` is the region of the key. Give the
stack a name that starts with `pgw-ep-`. These parameters are not secret and can be pre-filled with
`&param_NAME=VALUE`:

| parameter | pre-fill with |
|---|---|
| `ServiceZoneId` | the availability zone ID of the service's GPUs, for example `use2-az2` (always) |
| `Model` | the model chosen in the console (`default` when it is the key's own model) |
| `ProviderCidr` | the service's public address as `a.b.c.d/32` |
| `ProviderPortFrom`, `ProviderPortTo` | only when the service does not use 8443 and 8444 |
| `Access` | `public` for a customer who wants an https address that works from anywhere; leave it out for the private default. The customer still sees and can change it in the form |
| `CloudFrontPrefixListId` | with `Access=public` in a region the template has no value for (see "Public access" below) |
| `PackageVersion`, `PackageUrl`, `PackageSha256` | the current client release, the address of its wheel and the wheel's SHA-256 |

**Never pre-fill `ApiKey`.** A link is stored in browser histories and proxies. The key is typed into the form.

From the command line (the key from a file that only you can read, so that it is not in your shell history):

```bash
aws cloudformation create-stack --stack-name pgw-ep-endpoint --template-url TEMPLATE_URL \
  --capabilities CAPABILITY_IAM --parameters file://parameters.json
# parameters.json (mode 0600): [{"ParameterKey": "ApiKey", "ParameterValue": "..."},
#                               {"ParameterKey": "ServiceZoneId", "ParameterValue": "use2-az2"}]
```

### What it creates

- **The API key as a secret** in AWS Secrets Manager (`ApiKey` is a `NoEcho` parameter: CloudFormation shows it
  as `****`). The servers read it through their role at each service start and keep it in memory (`/run`) only.
  It is not in the start-up script, a tag, a log or an output. Anyone in your account who may read that secret
  can read the key; that is your account's own access control.
- **An access token** (`RequireToken=yes`, the default): a random secret the stack makes. Every request must
  carry it; an OpenAI client sends it as its `api_key`. Your applications read it from Secrets Manager
  ("The access token" below). With `AccessTokenSecretArn` the stack makes none and uses a secret of yours.
- **An Auto Scaling group** of `Servers` servers (default 1, at most `MaxServers`, default 2) in the service's
  zone, with a list of five instance types in order of preference, so that one type being out of capacity in
  the zone does not stop the launch.
- **An internal Network Load Balancer** with one stable private DNS name. It checks `GET /healthz` on each
  server; a server that stops answering is replaced.
- **Security groups**: the load balancer takes the endpoint's port from private addresses only (or the ranges
  in `AllowedCidr`) and from members of the client group (`ClientSecurityGroup`, a group without rules that you
  attach to an application); the servers take connections from the load balancer only. No SSH. No rule admits
  the whole internet ("Reaching the endpoint" below).
- **A role for the servers** that may read those two secrets, write to the stack's own log group and put
  metrics into the stack's own namespace. Nothing else, unless you set `EnableSessionManager=yes`.
- **A log group** `/pgw/STACK` in your CloudWatch Logs.
- **A small VPC with one subnet**, only when you give no `VpcId`; or **one subnet** in your VPC, only when you
  give `NewSubnetCidr`.
- With `UpdatePolicy=automatic`: a schedule (EventBridge Scheduler) and a role that may do one thing, start a
  refresh of this one group.
- Nothing for PGW: no role, no user, no key, no network path into your account.

### Reaching the endpoint

Three ways, each one choice in the form. The private way has been launched three times and the public way once.
Your own name and certificate has not been launched: its first launch has to confirm it.

| | set | who can connect | encryption |
|---|---|---|---|
| **public** | `Access=public` | anyone on the internet who has the access token, at `https://dXXXX.cloudfront.net`; with `AllowedCidr`, only those public addresses. No domain, no certificate. See "Public access" below | HTTPS only, TLS 1.2 or newer, to Amazon CloudFront in your account; plain HTTP from there to the server inside your VPC |
| **private** (default) | nothing | private addresses (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16) that have a route to the load balancer: the same VPC, a peered VPC, a transit gateway, your VPN or Direct Connect. Narrow it with `AllowedCidr` (up to eight ranges), or attach `ClientSecurityGroup` to the applications that may call | plain HTTP inside your network; TLS with `CertificateArn` |
| **your own name and certificate** | `InternetFacing=yes`, `AllowedCidr`, `CertificateArn` (and `DomainName`) | only the public address ranges in `AllowedCidr` (up to eight, none wider than /8) | always TLS 1.2 or newer, port 443 |

- The form refuses `InternetFacing=yes` without `AllowedCidr`, without `CertificateArn`, or with
  `RequireToken=no`. A public address needs a public subnet (one whose route table has an internet gateway).
- **The certificate** is one from AWS Certificate Manager in the stack's region, for a name of yours
  (`DomainName`, for example `llm.example.com`). The stack only refers to it. The listener is a Network Load
  Balancer TLS listener with the policy `ELBSecurityPolicy-TLS13-1-2-2021-06` (TLS 1.2 and 1.3); the load
  balancer ends TLS and passes TCP to the servers, which it checks with `GET /healthz` over HTTP on the same
  port. Between the load balancer and the servers the traffic is plain, inside the stack's two security groups.
- **The name.** With `DomainName` every output uses that name. Point it at the load balancer yourself (a CNAME
  record to the load balancer's DNS name, shown in the EC2 console under *Load Balancers*), or give `HostedZoneId` and the
  stack creates an alias record in that Route 53 zone (public, or private for the private path).
- **`AllowUnencryptedTest=yes`** is the one exception to "never plain HTTP on a public address": it lets
  `InternetFacing=yes` start without a certificate, still limited to `AllowedCidr`. It exists for a functional
  test of a new stack with made-up prompts: requests, answers and the access token cross the internet
  unencrypted, and a caller whose public address changes is no longer admitted (the request then hangs until it
  times out). The output `Encryption` says which of the three cases a stack is in. Do not use it otherwise.
- Changing `InternetFacing` replaces the load balancer: `EndpointUrl` changes unless you use `DomainName`.

### Public access (`Access=public`): Amazon CloudFront in your account

**Launched once.** The design below is from the AWS documentation (links below) and offline checks. The list
"What only a launch can confirm" at the end of this section stays until each item is recorded as confirmed.

What it is: a CloudFront distribution in your account whose origin is the stack's load balancer, reached through
a CloudFront *VPC origin*. The load balancer stays internal and the servers get no public address. The address is
the distribution's own `dXXXX.cloudfront.net` name with AWS's certificate. We are not in the path, hold no
certificate key and own no name: an address under a domain of ours would let whoever controls that domain point
it elsewhere and impersonate your endpoint, so the template never uses one.

Why CloudFront, and what was ruled out (AWS documentation read on 2026-12-02):

| | streams an answer as it is produced | time limits | request body | origin stays private | idle cost | verdict |
|---|---|---|---|---|---|---|
| **CloudFront with a VPC origin** | yes: a chunked answer is passed on "as the object is received" | 120 s for the first byte and between two pieces (default 30 s; more by quota request); no limit on the whole answer unless one is set | 64 GB | yes: internal load balancer or instance in a private subnet; Network Load Balancers are supported, but not with a TLS listener | none: no fixed fee, VPC origins free | **chosen** |
| API Gateway HTTP API with a VPC link | no (answers are buffered) | 30 s, fixed | 10 MB | yes | none | ruled out: 30 s |
| API Gateway REST API with a VPC link, response streaming | yes | 15 minutes per answer, 5 minutes idle | 10 MB | yes | none | second choice: the 15-minute cap, a price per request, and its traffic reaches the load balancer through an AWS-managed private connection that our security-group rules do not cover yet |
| Lambda function URL | yes, but only from code in a Lambda function | 15 minutes (from memory, to verify) | 6 MB (from memory, to verify) | n/a | none | ruled out: it would put a program of ours in the path of every prompt, with a hard time limit |
| a public address on the load balancer with TLS | yes | none | none | no | none | needs a certificate, which needs a domain: that is `InternetFacing=yes` |

Sources: [VPC origins](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/private-content-vpc-origins.html),
[origin settings and timeouts](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/DownloadDistValuesOrigin.html),
[CloudFront quotas](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/cloudfront-limits.html),
[request and response behaviour](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/RequestAndResponseBehaviorCustomOrigin.html),
[the security policy of the default certificate](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/DownloadDistValuesGeneral.html),
[CloudFront prices](https://aws.amazon.com/cloudfront/pricing/pay-as-you-go/),
[HTTP API quotas](https://docs.aws.amazon.com/apigateway/latest/developerguide/http-api-quotas.html),
[REST API quotas](https://docs.aws.amazon.com/apigateway/latest/developerguide/api-gateway-execution-service-limits-table.html),
[REST API response streaming](https://docs.aws.amazon.com/apigateway/latest/developerguide/response-transfer-mode.html).

What the stack creates for it (resource names in the template):

- `VpcOrigin`: CloudFront's private way to the load balancer, over HTTP on `EndpointPort`.
- The load balancer's security group then admits two sources only: CloudFront's origin-facing servers (the AWS
  prefix list `com.amazonaws.global.cloudfront.origin-facing`, which counts as 55 of a group's 60 rules) and the
  client group. The servers still admit the load balancer only. There is no way to the endpoint from the
  internet that does not pass CloudFront.
- `Distribution`: HTTPS only (plain HTTP is refused with 403, not redirected), the AWS managed policy
  *CachingDisabled* (nothing is cached; error answers are not remembered either), no compression, every method,
  and every header, cookie and query string of the caller passed on, the Authorization header and the Host
  the caller used among them. The server is told what stands in front of it (`PGW_FRONT_DOOR`, which becomes
  `PGW_SERVE_FRONT_DOOR` for the service: `cloudfront` here, `tls` with `CertificateArn`, else `direct`).
- `OriginSecret`: a secret the stack makes. CloudFront adds it to every request it passes on (the origin custom
  header `X-PGW-Origin-Verify`; a header of that name sent by a caller is replaced), and the servers read it
  through their role. To rotate it: put a new value into the secret (`aws secretsmanager put-secret-value`),
  wait two minutes (the servers read it every minute and accept the old value for 60 minutes more), then update
  the stack with `OriginSecretSerial` raised by one, which makes CloudFront send the new value. Anyone who may
  read the distribution's configuration in your account can read the value.
- `Gate`, a CloudFront Function that runs before a request is passed on. It refuses TLS 1.0 and 1.1 (with the
  `cloudfront.net` certificate AWS fixes the distribution's own minimum at TLS 1.0, so the function is what
  enforces 1.2) and, with `AllowedCidr`, every caller whose address is not on the list (IPv6 is then turned
  off, because the list is IPv4). It sees headers, never a body.
- `AnswerHeaders`: `Strict-Transport-Security` (one year) and `X-Content-Type-Options` on every answer. No CORS
  header is added.
- Logs: CloudFront keeps no access log unless `AccessLogs=yes`. Then its standard log (time, caller address,
  path, status, bytes, user agent; never a body, a cookie or the Authorization header) goes to an S3 bucket the
  stack creates (`AccessLogBucket`), kept for `LogRetentionDays`; the bucket stays when the stack is deleted.
- `WebAclArn`: optionally attach an AWS WAF web ACL of your own, for example a rate limit per caller address.
  A web ACL for CloudFront lives in us-east-1, so a stack in another region cannot create it; you create it
  once and give its ARN. AWS charges 5 USD a month per web ACL, 1 USD per rule and 0.60 USD per million
  requests ([AWS WAF prices](https://aws.amazon.com/waf/pricing/), until 2027-01-31).

Limits to know:

- **120 seconds** without a byte from the server ends a request (504). A streamed answer sends a piece per
  token, so only the wait for the first token counts. An answer that is *not* streamed sends nothing until it
  is complete: through the public address, ask for `stream=True` for anything that can take longer than two
  minutes, or have the quota raised (CloudFront, "Response timeout per origin").
- The server accepts request bodies up to 8 MiB (`MAX_BODY` in `src/pgw/sdk/serve.py`); CloudFront's own limit
  is 64 GB, and a request's headers and URL may total 32,768 bytes.
- The VPC needs an internet gateway (CloudFront requires one as a sign that the VPC may take internet traffic;
  it is not used to route). The VPC the stack creates has one. A few zones are excluded (use1-az3, usw1-az2,
  apne1-az3, cac1-az3).
- The prefix list's ID differs by region and CloudFormation cannot look it up. The template knows us-east-1,
  us-east-2, us-west-2, eu-central-1, ap-southeast-1 and ap-northeast-1; elsewhere give
  `CloudFrontPrefixListId` (`aws ec2 describe-managed-prefix-lists --filters
  Name=prefix-list-name,Values=com.amazonaws.global.cloudfront.origin-facing --query
  "PrefixLists[0].PrefixListId" --output text`). A wrong ID fails the stack in its first minutes.
- Cost at idle: nothing. CloudFront has no fixed fee, VPC origins and the traffic from the origin are free, and
  each month the first 1 TB to the internet, 10 million requests and 2 million function runs are free. Beyond
  that you pay CloudFront's request and transfer prices.
- Flood protection: AWS Shield Standard covers CloudFront at no charge (from memory, to verify against AWS's
  Shield page). The service limits wrong tokens, request rate and requests in progress itself and rotates the
  token with an overlap (`pgw.sdk.serve_guard`; the customer page lists the numbers). Behind CloudFront it
  takes the caller's address from the entry CloudFront adds to `X-Forwarded-For`, and the scheme from
  `CloudFront-Forwarded-Proto`, on requests that carry the origin secret. On every other path the network load
  balancer passes the caller's own address through on the connection (`preserve_client_ip.enabled` on the
  target group, whose targets are instances) and no header is believed. An application in the client group
  that calls the load balancer directly on a public stack does not have the origin secret: whatever forwarded
  headers it sends, it is counted under its own address and treated as a plain-HTTP caller.
- Switching a stack between private and public changes `EndpointUrl`.

What only a launch can confirm (nothing here could be created from the build machine):

1. `AWS::CloudFront::VpcOrigin` on this load balancer: a Network Load Balancer with a TCP listener on port
   8000 and one security group, in the stack's own subnet (which has a route to the internet gateway; the
   documentation speaks of private subnets). It becomes *Deployed* within about 15 minutes.
2. The security-group rule with the prefix list: the ID for the region is right (us-east-2 `pl-b6a144df`,
   us-east-1 `pl-3b927c52` and us-west-2 `pl-82a045eb` are from memory, to verify; the other three were found
   in AWS and user posts), and CloudFront's traffic through the VPC origin matches it (the documentation says
   so). If requests end in 504, this rule is the first suspect: compare with the group named
   `CloudFront-VPCOrigins-Service-SG` that CloudFront creates.
3. A streamed answer arrives token by token (`curl -N` on `TryIt` with `"stream": true`), and one that lasts
   several minutes is not cut.
4. The Authorization header reaches the server on GET as well (`GET /v1/models` answers 200 with the token,
   401 without).
5. `Gate` sees the `CloudFront-Viewer-TLS` header: `curl --tls-max 1.1` must get 403. If it does not, the
   header is not visible to a viewer-request function and TLS 1.0 and 1.1 are still accepted (the function
   passes a request without the header on).
6. `http://` is refused with 403; answers carry `Strict-Transport-Security`; `x-cache` never says *Hit*.
7. With `AllowedCidr`: a call from another address gets 403.
8. With `AccessLogs=yes`: the bucket is created and CloudFront may write to it (it adds its own grant to the
   bucket's ACL), and no line contains a token.
9. The chat page at `ChatUrl`: sign-in, the cookie, an upload.
10. Deleting the stack removes the distribution and the VPC origin (this can take 15 minutes or more).
11. The launch policy's CloudFront, WAF and S3 actions are enough (they are from the action list, not from a
    run), and the service-linked role `AWSServiceRoleForCloudFrontVPCOrigin` is created on first use.

For the next test, pre-fill `&param_Access=public` (in the platform: `PGW_PLATFORM_LAUNCH_PARAMS` with
`Access=public`), keep the VPC the stack creates, and leave `AllowedCidr`, `WebAclArn` and `AccessLogs` at
their defaults.

### The access token

The token is a 43-character random string that the stack makes in your Secrets Manager. We never see it: it is
not in a parameter, an output, a tag, a log or the servers' start-up script, and the stack gives us no access to
your account. Four ways to hand it to an application, shortest first:

1. **`Connect`** (an output): one shell line, `export OPENAI_BASE_URL=... OPENAI_API_KEY="$(aws secretsmanager
   get-secret-value ...)"`. Run it once; OpenAI clients started from that shell need no change. The line holds
   no secret: your own AWS command line reads the token when the line runs. Without opening the console:

   ```bash
   eval "$(aws cloudformation describe-stacks --stack-name pgw-ep-endpoint \
     --query "Stacks[0].Outputs[?OutputKey=='Connect'].OutputValue" --output text)"
   ```

2. **`pgw endpoint env --stack pgw-ep-endpoint`** (the client library, with `boto3` installed) prints the same
   `export` line from the stack's name; in Python, `from pgw.sdk.endpoint import from_stack` and
   `client = from_stack("pgw-ep-endpoint")` give an `openai.OpenAI` client. `boto3` and `openai` are not
   dependencies of the library; the command says so when one is missing.
3. **`AccessTokenConsole`** (an output): a link to the secret's page in your AWS console; press *Retrieve secret
   value*. The link names the secret and holds no secret.
4. **`AccessTokenSecret`** (an output): the secret's ARN, for applications that read it themselves at start (an
   ECS task definition's `secrets`, the Secrets Store CSI driver on EKS, a Lambda extension).

Whoever reads the token needs `secretsmanager:GetSecretValue` on that one secret; that is your account's own
access control. `TryIt` and `TryItPython` are complete first requests that fetch it the same way.

- **A token you enter** (`AccessToken`, a hidden field of the form): the stack stores it in the same secret
  instead of making one, so the four ways above work unchanged. The PGW platform's quickstart makes such a token
  inside your browser and shows it for this field; the browser keeps it, and the platform's Chat page then opens
  your chat signed in. The token is never sent to the PGW service, and it is never part of the launch link (AWS
  ignores hidden fields in a link). It does pass through that browser and your clipboard. For a token that
  never does, use the next option.
- **Your own secret** (`AccessTokenSecretArn`; the stricter choice): the ARN of a secret in this account and region whose value is
  the token as plain text (not JSON). The stack then makes none; the servers' role may read yours. A secret
  encrypted with your own KMS key also needs `kms:Decrypt` for the servers' role, which this template does not
  add. To rotate either kind: change the secret's value. Each server reads it again once a minute
  (`pgw-token-refresh.timer`) and the service accepts the new token from then on and the old one for 15 more
  minutes; no server is replaced. Replacing the servers (output `Servers`) ends the old token at once.
- **No token** (`RequireToken=no`, private path only): anyone the network admits may call, and you cannot tell
  callers apart or shut one out without changing network rules. Clients still send some `api_key`; the outputs
  use `not-needed`.
- **Not offered: IAM-signed requests.** The endpoint would have to verify AWS signatures, or sit behind an API
  Gateway, and every caller would have to sign requests, which OpenAI clients cannot do. The token read through
  IAM (the four ways above) gives the same control over who may call with no change to the callers.

### The server and its disk

One table in the template (`Mappings: Models`) sets the server and the disk from the model:

| model | servers tried, in this order | disk | where the numbers come from |
|---|---|---|---|
| `default`, `qwen2.5-7b-instruct` | c8i.8xlarge, c7i.8xlarge, m8i.8xlarge, m7i.8xlarge, r7i.8xlarge (all 32 vCPUs with AMX; 64 GB, m 128 GB, r 256 GB) | 270 GiB gp3, 750 MB/s, 6000 IOPS | server and disk speed measured 2026-12-01 on c8i.8xlarge with a 150 GiB disk: 19 to 21 tokens/s (`../TEST-IN-THE-MORNING.md`); the disk size is computed, not launched |
| `qwen2.5-14b-instruct` (preview) | the same | 370 GiB, the same speed | an estimate between the other two; not measured |
| `qwen2.5-32b-instruct` (preview) | the same | 390 GiB, the same speed | server and disk speed measured 2026-12-01 on c8i.8xlarge with a 150 GiB disk (`research/plans/overnight-2026-12-01/RULES-32B.md`: 5.17 tokens/s); the disk size is computed, not launched |

The 14B and 32B are previews (`docs/sdk/models.md`, "Planned"): the server sets `PGW_SDK_PREVIEW_MODELS` for
them. Single instance types ran out of capacity in a zone on 2026-12-01, which is why there is a list.

What fills the disk:

| | 7B | 14B | 32B | source |
|---|---|---|---|---|
| system and the Python environment | about 10 GB (1.3 GB of it the environment) | the same | the same | `docs/sdk/quickstart.md` |
| the model's public data | 11 GB download, 13 GB cache | not measured (between the two) | 33 GB measured, 45 GB in the sizing table | `docs/sdk/models.md`, `docs/sdk/scaling.md` (column "cache GB"), `src/pgw/sdk/sizing.py` |
| the mask stock | 32,768 slots x 6.17 MB = 202 GB | 32,768 x 9.26 MB = 303 GB | 16,648 x 19.22 MB = 320 GB (the cap) | `sizing.on_disk_target`: one request of the model's whole context (one slot per token), at most 320 GB |
| disk | 270 GiB | 370 GiB | 390 GiB | (stock / 0.9 + 60 GB), in GiB, rounded up to 10: the stock may fill 90 % of the free disk |

**Why the stock is this large.** One slot protects one token, and the slots of a prompt must be in stock together
before the request starts. Before this change `pgw setup` sized the stock for two minutes of demand (2,475
slots at 16.5 tokens/s; 2,603 with one segment above the target), within the memory beside the model's files:
a document of a few thousand tokens could not be sent at all. The server now runs with
`PGW_MASK_STORE_ON_DISK=1` and `PGW_MASK_ADMISSION=overcommit` (stage 2 writes both into
`/etc/pgw/endpoint.env`, which `pgw setup` and the service read): the stock is kept on disk, sized as above,
filled whenever the server is idle, and a request starts as soon as its prompt's slots are in stock
(`docs/sdk/scaling.md`, "A stock on disk for long prompts").

**`MaskStoreGB`** overrides the size: `auto` (the table above) or 16, 32, 64, 128, 204, 256, 304, 320, 448, 640
GB, with the disk by the same rule (100, 100, 130, 190, 270, 330, 380, 390, 520, 720 GiB). 640 GB hold the 32B's
whole context (630 GB). The value reaches the server as `PGW_MASK_STORE_GB`.

**Disk cost.** At gp3 list prices as we remember them on 2026-12-03 (storage 8 cents per GiB-month; the 3,000
IOPS and 625 MB/s above the free allowance about $40 a month, unchanged), a 150 GiB disk was about $52 a month
per server; 270 GiB are about $62, 370 GiB about $70, 390 GiB about $71, 720 GiB about $98. Check the current
AWS price list for your region.

**Disk speed.** The 750 MB/s matter as much as the size: the mask factory writes every slot once and, by
default, zero-fills it after use, and a stock larger than memory is read back from the disk when used, so the
volume carries up to three times the mask rate (`docs/sdk/scaling.md`, "Mask stock"). A 30,000-token prompt at
7B reads 185 GB of masks: at least four minutes at 750 MB/s. Not measured; raising the volume's throughput (gp3
goes to 1,000 MB/s) or turning the zero-fill off (`PGW_MASKSTORE_SHRED_ZERO_FILL=false`) are the two levers,
and neither is set by the template.

### Placement

Speed depends on the server being in the same availability zone as our GPUs: at 7B every token is 113 round
trips (257 at 32B). Zone *names* (`us-east-2b`) are shuffled per account; zone *IDs* (`use2-az2`) are not, so the
link carries the zone ID and the stack does the rest:

- no `VpcId`: the stack creates a VPC (`NewVpcCidr`, default 10.77.0.0/24) with one subnet in that zone. Good
  for a trial; your applications need a route into it (peering or a transit gateway) to use the endpoint.
- `VpcId` and `SubnetId`: your subnet. It must be in that zone: find it with
  `aws ec2 describe-subnets --filters Name=vpc-id,Values=vpc-... --query 'Subnets[].[SubnetId,AvailabilityZoneId]'`.
  The stack cannot check this; the server logs a warning when its zone differs, and `pgw setup` reports the
  speed it expects.
- `VpcId` and `NewSubnetCidr`: the stack creates a subnet in that zone from a free range of your VPC. It uses
  your VPC's main route table.

Everything is in one zone, because the service is: if that zone fails, the endpoint is down. No placement
group is used or needed.

### Outbound connections

The servers open connections; nothing connects to them except the load balancer.

| destination | port | why |
|---|---|---|
| the PGW service (`ProviderCidr`) | TCP 8443 to 8444 | the masked computation and the model's public data, which the service streams and the server verifies against the fingerprint pinned in the client |
| `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org` | 443 | the client release and its dependencies (the CPU build of PyTorch), at server start only |
| `PackageUrl`'s host, when set | 443 | the release's wheel |
| Amazon Linux package repositories (`cdn.amazonlinux.com` and the region's S3) | 443 | Python 3.12, `ethtool`, the CloudWatch agent |
| this region's Secrets Manager, CloudWatch Logs, CloudWatch and CloudFormation endpoints | 443 | the key, logs, metrics, the "ready" signal |
| `huggingface.co` | 443 | only if you turn on draft-model speculation; not used by default |

The security group allows 8443 to 8444 to `ProviderCidr` and 443 to anywhere, because security groups cannot
filter by host name. To restrict 443 to the hosts above, route the subnet through your own egress firewall or
proxy, or use VPC interface endpoints for the AWS services.

**Public address.** With the service reached at its public address (the only path that exists today), a
server needs a way out. `PublicIp=auto` gives the servers no public address in your own subnet (its routes
decide: your firewall, a transit gateway, a NAT gateway) and one, for outbound connections only, in the VPC the
stack creates. Avoid a NAT gateway on the path to the PGW service: it bills each gigabyte it processes and adds
a hop to every round trip (see "Private connectivity").

### Self-healing: why a Network Load Balancer

The simplest robust option that also gives one stable address:

- The address is needed anyway: a replaced server has a new private IP. An internal load balancer's DNS name is
  the one thing that stays.
- A Network Load Balancer passes TCP through, so streamed answers are not buffered and there is no HTTP idle
  timeout to tune; it can still check health over HTTP. An Application Load Balancer would add request parsing
  and a 60-second idle timeout by default for no gain here.
- The Auto Scaling group uses the load balancer's check (`HealthCheckType: ELB`): `GET /healthz` every 30 s,
  10 s timeout, five failures (2.5 minutes) before a server counts as failed. The check is deliberately slow to
  fail: the server answers it from the same process that generates, and how quickly it answers under full load
  has not been measured.
- `/healthz` says that the service process is up and its model was prepared. It does not prove that the PGW
  service is reachable: a provider outage must not make the group replace healthy servers in a loop. A crashed
  process is restarted by systemd in 15 s, before the load balancer notices.
- A new server takes many minutes (packages, 11 to 33 GB of model data, the first masks). The group ignores
  the health check for `Grace` seconds (30, 45 and 60 minutes for 7B, 14B and 32B: estimates). Too short and
  servers are replaced before they are ready; this is the first thing to watch in a real launch.

With one server, a failure means no endpoint until the replacement is ready.

### Updates

How the software gets onto a server, today and here:

- **The test kit** (`../jobs/setup.sh`) copies a source bundle of the checkout from a private bucket (its
  SHA-256 is printed when it is uploaded but not checked on the server), installs every dependency with
  `pip --require-hashes` from a lock file, and builds the native extensions with a Rust toolchain whose
  installer is checked by SHA-256. That is a developer path, not a release.
- **This template** installs the `pgw-sdk` wheel of `PackageVersion` (the client distribution: it contains no
  code of the PGW service or platform; `build_wheel.sh` builds it with `PGW_DIST=client` and refuses a wheel
  that does), from the package index or from `PackageUrl`, and installs it only when its SHA-256 equals `PackageSha256`. Without `PackageSigner` its
  dependencies come from the package index and are not hash-checked.
- **With `PackageSigner`** (the fingerprint of the release's OpenPGP key) the server also fetches `SHA256SUMS`,
  `SHA256SUMS.asc`, `pgw-release-key.asc` and the hash-locked dependency list
  (`pgw-sdk-<version>-py312-linux-x86_64.txt`) from the wheel's directory, at the hook marked in `bootstrap.sh`
  (`RELEASE SIGNATURE HOOK`). It installs only when the checksum list is signed by a key with that fingerprint
  and names the wheel and the dependency list with the hashes of the files it fetched; `pip --require-hashes`
  then installs nothing that the list does not name by hash. `PackageUrl` must then be a plain address (a signed
  link with a query part names one file, not a directory). `scripts/release.py` writes these files
  (`RELEASING.md`). **Status on 2026-12-02:** tested with every system command but `gpg`, `awk` and
  `sha256sum` replaced by a stub (a real signature of a throw-away key is accepted, another key and a changed
  wheel are refused); not run on a server, and no release has been signed with a real release key yet.
- **Not yet:** a Sigstore signature is not checked on the server (the image has no `cosign`); the wheels are not
  reproducible builds, so you cannot rebuild one from source and compare.

`UpdatePolicy`:

- `approve` (default): servers change only when you change the stack. To take a new release you set
  `PackageVersion` (and `PackageUrl`, `PackageSha256`); CloudFormation then replaces the servers one at a time.
- `automatic`: in addition, on `UpdateSchedule` (default Sundays 03:00 UTC) every server is replaced by a fresh
  one: the newest Amazon Linux image, the pinned release installed again. It does **not** move you to a newer
  PGW release by itself: without signed releases there is nothing a server could safely follow. When signed
  releases exist, `automatic` will mean "follow the signed release channel".

What a replacement does to requests:

- `MaxServers` above `Servers` (the default, 2 and 1): the new server starts first, the stack waits until it
  answers, then the old one is taken out. The endpoint stays up. The old server gets `DrainSeconds` (300) to
  finish the answers it is streaming; an answer still running after that is cut, and the client sees a closed
  connection. The new server starts with an empty mask stock and no cached conversations, so the first
  answers after a switch are slower.
- `MaxServers=1`: the old server is stopped first. The endpoint is down until the new one is ready, and
  answers in flight get `DrainSeconds`, then are cut.
- Rotating the API key: update the stack with the new `ApiKey`, then replace the servers
  (`aws autoscaling start-instance-refresh --auto-scaling-group-name <output Servers>`).

To verify at the first launch: that a scheduled refresh with "start before stop" works when `Servers` equals
`MaxServers`, and the name of the scheduler's target (`aws-sdk:autoscaling:startInstanceRefresh`).

### Least privilege

- The servers' role: `secretsmanager:GetSecretValue` on the stack's two secrets; `logs:CreateLogStream`,
  `logs:PutLogEvents`, `logs:DescribeLogStreams` on the stack's log group; `cloudwatch:PutMetricData` in the
  namespace `PGW/STACK`. The "ready" signal to CloudFormation needs no permission.
- No inbound SSH, no key pair. Session Manager is off: with `EnableSessionManager=yes` the role also gets AWS's
  `AmazonSSMManagedInstanceCore` policy, and *your* administrators can open a shell. We cannot.
- Instance metadata: IMDSv2 only, hop limit 1. Disks are encrypted.
- **We get no role in your account.** A later, optional "vendor lifecycle role" is described in
  [docs/sdk/managed-endpoint.md](../../../docs/sdk/managed-endpoint.md#what-we-can-and-cannot-see); it is not in
  this template.

### Private connectivity to the PGW service (design; not built)

Today the servers reach the service at its public address. Both sides are AWS addresses in one zone; the
traffic is TLS and the data in it is masked.

The PrivateLink path, as designed:

- Our side: an *endpoint service* on a Network Load Balancer in front of the provider's ports 8443 and 8444, in
  the provider's zone, with your account allowed as a principal. Not built.
- Your side: an *interface endpoint* in the servers' subnet. This template creates it when `ProviderServiceName`
  is given (with a security group that admits only the servers), and nothing else: the client has no setting
  yet for "reach the service at this other name". With a private DNS name on our endpoint service
  (`ProviderPrivateDns=true`) the service's usual name would resolve to the endpoint inside your VPC and the
  client would need no change. Not built, not tested.

What must be measured before PrivateLink is recommended:

- **Latency.** PrivateLink adds a load balancer hop to every round trip. Measured without it, same zone: about
  0.10 to 0.12 ms per round trip, and about 52 ms per token at 7B (19 tokens/s) over 113 round trips. By
  arithmetic, not measurement: every extra 0.1 ms per round trip is 11 ms per token at 7B (19 tokens/s become
  about 16) and 26 ms per token at 32B. The real figure of the hop is unknown.
- **Cost of the bytes.** The protocol moves about 10 MB per token at 7B, so charges per gigabyte dominate. We
  give no figures here; all of these are to verify on AWS's public price pages and on a real bill:
  - public addresses in one zone and region: the "Data Transfer" section of
    <https://aws.amazon.com/ec2/pricing/on-demand/> (traffic between public or Elastic IP addresses in a region
    is priced per gigabyte in each direction, also inside one zone), and the public IPv4 address charge on
    <https://aws.amazon.com/vpc/pricing/>;
  - PrivateLink: an hourly charge per endpoint and zone and a charge per gigabyte processed,
    <https://aws.amazon.com/privatelink/pricing/>; on our side the Network Load Balancer's hourly and capacity
    charges, <https://aws.amazon.com/elasticloadbalancing/pricing/>;
  - a NAT gateway on the path: its charge per gigabyte processed, <https://aws.amazon.com/vpc/pricing/>;
  - private addresses in one zone (VPC peering, or a subnet of our VPC shared with your account): the same
    "Data Transfer" section describes same-zone traffic over private addresses; whether that holds across a
    peering connection in the same zone ID is to verify. This path has no load balancer hop, which makes it
    the one to measure first; it needs non-overlapping address ranges and a route on each side.
- To measure live, for each path: round trip time, tokens per second at 7B and 32B, and one day's bill.

The load balancer in front of *your* endpoint (this template's) is not on that path: it carries only your
applications' requests and answers, a few kilobytes per answer.

### Parameters

| parameter | default | meaning |
|---|---|---|
| `ApiKey` | none, required | your PGW API key; `NoEcho`; stored in Secrets Manager |
| `ServiceZoneId` | none; the link fills it | zone ID of the PGW service (`use2-az2` style) |
| `Model` | `default` | `default` (the key's model, sized as 7B), `qwen2.5-7b-instruct`, `qwen2.5-14b-instruct`, `qwen2.5-32b-instruct` |
| `ProviderCidr` | 0.0.0.0/0 | the service's address range; narrows the outbound rule |
| `ProviderPortFrom`, `ProviderPortTo` | 8443, 8444 | the service's ports |
| `PackageVersion` | 0.1.0 | the client release; changing it is how you approve an update |
| `PackageUrl` | empty | https address of the release's wheel; empty: the package index |
| `PackageSha256` | empty | the wheel's SHA-256; required with `PackageUrl` |
| `PackageSigner` | empty | fingerprint of the release key (40 hex digits, upper case): the release must be signed by it and the dependencies are installed hash-locked; needs `PackageUrl` |
| `ProviderServiceName`, `ProviderPrivateDns` | empty, false | design only (PrivateLink) |
| `VpcId` | empty | your VPC; empty: the stack creates one |
| `SubnetId` | empty | your subnet in the service's zone |
| `NewSubnetCidr` | empty | a free range of your VPC for a subnet the stack creates in that zone |
| `NewVpcCidr` | 10.77.0.0/24 | the range of the VPC the stack creates |
| `AllowedCidr` | empty | who may call the endpoint: up to eight address ranges, separated by commas, none wider than /8; empty: private addresses only |
| `CertificateArn` | empty | an ACM certificate: TLS 1.2 or newer on port 443 at the load balancer; required with `InternetFacing=yes` |
| `DomainName` | empty | the name on the certificate that your applications use; the outputs then use it |
| `HostedZoneId` | empty | a Route 53 zone that contains `DomainName`: the stack creates the record |
| `Access` | private | `public`: an https address at Amazon CloudFront in your account that works from anywhere, protected by the access token |
| `WebAclArn` | empty | with `Access=public`: an AWS WAF web ACL of your own (scope CloudFront) to attach |
| `AccessLogs` | no | with `Access=public`, `yes`: CloudFront's access log (no bodies, no tokens) in an S3 bucket of the stack |
| `CloudFrontPrefixListId` | empty | with `Access=public` in a region the template has no value for |
| `OriginSecretSerial` | 1 | with `Access=public`: raise it by one after you put a new value into the origin secret, so that CloudFront sends the new value |
| `InternetFacing` | no | `yes`: a public address that admits exactly `AllowedCidr`, with TLS; needs `AllowedCidr`, `CertificateArn` and `RequireToken=yes` |
| `AllowUnencryptedTest` | no | `yes`: lets `InternetFacing=yes` start without a certificate, for a functional test with made-up prompts only |
| `PublicIp` | auto | `auto`, `no`, `yes`: a public address for outbound connections |
| `Servers` | 1 | servers running |
| `MaxServers` | 2 | most servers at once; above `Servers` for updates without an interruption |
| `UpdatePolicy` | approve | `approve` or `automatic` |
| `UpdateSchedule` | Sundays 03:00 UTC | when `automatic` replaces the servers |
| `DrainSeconds` | 300 | time a server being replaced has to finish its answers |
| `RequireToken` | yes | every request must carry the access token; `no`: network rules alone decide who may call |
| `AccessTokenSecretArn` | empty | a secret of your own that holds the token; empty: the stack makes one |
| `AccessToken` | empty | hidden: a token you enter (43 to 128 letters, digits, `-`, `_`), stored in the stack's secret; empty: the stack makes one. Not together with `AccessTokenSecretArn` |
| `ListOnPlatform` | yes | each server tells the PGW service the address of its chat, the stack's name, the model and whether it is ready (at start and every minute), so that the platform's Chat page lists the endpoint; `no`: nothing is told |
| `PlatformUrl` | empty | the PGW platform's address (the launch link fills it in): the chat page shows the platform's navigation as links to it; nothing is loaded from there |
| `ConversationReuse` | on | a follow-up question runs only its new tokens. The PGW service can then tell that a request began with the same tokens as an earlier one of this endpoint and how many of its tokens were new; nothing about what they are. `off`: every request runs whole |
| `EnableSessionManager` | no | `yes`: your administrators can open a shell |
| `MaskStoreGB` | auto | disk for the encryption masks, which sets the longest prompt; `auto`: one request of the model's whole context, at most 320 GB. The servers' disk follows it ([the server and its disk](#the-server-and-its-disk)) |
| `EndpointPort` | 8000 | the servers' port (and the load balancer's, without a certificate) |
| `LogRetentionDays` | 30 | how long logs are kept |
| `ImageId` | newest Amazon Linux 2023 at each server start | the machine image |

Outputs: `EndpointUrl` (the `base_url`; with `Access=public` the https address at CloudFront), `ChatUrl` (the
chat page, the same address with `/chat`), `Access` (who can reach the endpoint), `OriginSecret` (with `Access=public`, the ARN of the secret CloudFront adds to each request), `AccessLogBucket` (the bucket
of `AccessLogs=yes`, or `none`), `Connect` (one shell line that sets `OPENAI_BASE_URL` and
`OPENAI_API_KEY`), `TryIt` and `TryItPython` (a first request with `curl` and in Python), `AccessTokenSecret`
(the secret's ARN, or `none`), `AccessTokenConsole` (a link to the secret's page in your console),
`ClientSecurityGroup` (attach it to an application that may call), `Encryption` (TLS, or none and where),
`Logs` (the log group: stream `<instance>/bootstrap` is the start-up, `<instance>/endpoint` the service),
`Servers` (the Auto Scaling group), `Model`. No output contains a secret: the lines that need the token read
it from Secrets Manager when they run.

Without a certificate the endpoint is plain HTTP inside your network; the access token then travels in clear
inside your VPC. Set `CertificateArn` to have TLS.

### Files

| file | what |
|---|---|
| `pgw-customer.yaml` | the template |
| `bootstrap.sh` | stage 1 of the server's start-up: it fetches the release, checks it and installs it, then runs stage 2, which is inside the release (`python -m pgw.sdk.endpoint_bootstrap`, the file `src/pgw/sdk/endpoint_bootstrap.sh`) and does everything else. The template carries a verbatim copy of stage 1 only (about 8 KB of the 16 KB EC2 allows); after editing it run `python deploy/aws/customer/embed_bootstrap.py` |
| `runinstances_test.sh` | a test-kit job that runs `bootstrap.sh`, and through it stage 2, on a server started with plain `RunInstances` and checks the result |
| `launch-policy.json` | the extra permissions a user needs to launch the stack |
| `endpoint.Dockerfile` | the same service as a container, for Kubernetes. Not built or run |

### Test plan with the limited test user

The test user can run, terminate, describe and tag instances, manage security groups and use `pgw-test-*`
buckets. It cannot create stacks, Auto Scaling groups, load balancers, roles or secrets. So the test has two
parts.

**Part 1, possible now: the instance part, with plain `RunInstances`.** The test kit starts servers with
`RunInstances` and runs job scripts on them; `runinstances_test.sh` runs the same `bootstrap.sh` the template
carries, which runs the same stage 2 from the installed package. The key reaches the server through the kit's own channel (the onboarding flow's key file on the
server, or a peer object in the private bucket), never through user data or a `--var`.

```bash
cd pgw                                         # commit first: the kit bundles the checkout as git sees it
A="python3 deploy/aws/awsrun.py"
$A demo-up --allow-cidr $(curl -s https://checkip.amazonaws.com)/32      # provider + client, key on the client
$A status                                      # the client's role name: demo-cXXXX
$A job demo-cXXXX deploy/aws/jobs/sh.sh --var 'CMD=systemctl stop pgw-serve pgw-chat pgw-door'
$A job demo-cXXXX deploy/aws/customer/runinstances_test.sh \
    --var KEY_FILE=/var/lib/pgw-demo/key --var MODEL=qwen2.5-7b-instruct
$A wait demo-cXXXX --timeout 40                # then: $A log demo-cXXXX <job number>
$A demo-down
```

Without the kit's platform (a provider started with `jobs/provider.sh --var PEER=peer-NN`, a client started
with `$A launch c1 ...` and `jobs/setup.sh`): `--var PEER=peer-NN` instead of `KEY_FILE`.

The job prints PASS or FAIL for: the script ends with READY; the service is active, enabled and runs as user
`pgw`; the root helper runs; `/healthz` answers; a request without the token gets 401; a chat answer comes back
with the token; the key and the token are in no log, unit, settings file or process list; the key in memory is
readable by `pgw` only; the service comes back after `kill -9`. It also shows what `pgw setup` said (the
expected speed).

What part 1 does not cover: Amazon Linux 2023 (the kit's servers are Ubuntu 24.04), installing the wheel from
the index or a URL (the kit installs from its source bundle: `PGW_PREINSTALLED=1`), reading the key from
Secrets Manager, the CloudWatch agent, the signal to CloudFormation, and everything outside the server.

**Part 2, needs more permissions: a real stack.** The owner attaches `launch-policy.json` to the test user
(replace `REGION` and `ACCOUNT_ID`; stack names must start with `pgw-ep-`). It allows, by name prefix where
the service supports it:

```json
{"Version": "2012-10-17", "Statement": [
  {"Sid": "StacksNamedPgwEp", "Effect": "Allow",
   "Action": ["cloudformation:CreateStack", "cloudformation:UpdateStack", "cloudformation:DeleteStack", "cloudformation:Describe*", "cloudformation:GetTemplate", "cloudformation:*ChangeSet", "cloudformation:SignalResource"],
   "Resource": "arn:aws:cloudformation:REGION:ACCOUNT_ID:stack/pgw-ep-*/*"},
  {"Sid": "RolesOfThoseStacks", "Effect": "Allow",
   "Action": ["iam:CreateRole", "iam:DeleteRole", "iam:GetRole", "iam:TagRole", "iam:PutRolePolicy", "iam:DeleteRolePolicy", "iam:GetRolePolicy", "iam:CreateInstanceProfile", "iam:DeleteInstanceProfile", "iam:GetInstanceProfile", "iam:AddRoleToInstanceProfile", "iam:RemoveRoleFromInstanceProfile"],
   "Resource": ["arn:aws:iam::ACCOUNT_ID:role/pgw-ep-*", "arn:aws:iam::ACCOUNT_ID:instance-profile/pgw-ep-*"]},
  {"Sid": "PassThoseRolesToServersAndTheScheduler", "Effect": "Allow", "Action": "iam:PassRole",
   "Resource": "arn:aws:iam::ACCOUNT_ID:role/pgw-ep-*",
   "Condition": {"StringEquals": {"iam:PassedToService": ["ec2.amazonaws.com", "scheduler.amazonaws.com"]}}},
  {"Sid": "SecretsOfThoseStacks", "Effect": "Allow",
   "Action": ["secretsmanager:CreateSecret", "secretsmanager:DeleteSecret", "secretsmanager:DescribeSecret", "secretsmanager:PutSecretValue", "secretsmanager:UpdateSecret", "secretsmanager:TagResource", "secretsmanager:GetSecretValue"],
   "Resource": "arn:aws:secretsmanager:REGION:ACCOUNT_ID:secret:pgw-ep-*"}
]}
```

That is an excerpt; **the complete policy is `launch-policy.json`** (also: the Session Manager policy
attachment limited to that one AWS policy, the two service-linked roles, the log group `/pgw/pgw-ep-*`, Auto
Scaling groups named `pgw-ep-*`, load balancers, target groups and listeners named `pgw-ep-*`, schedules named
`pgw-ep-*`, launch templates and the small network limited to one region, reading the template from
`pgw-test-*` buckets, the name of the newest machine image, looking up a certificate, and, for `HostedZoneId`,
changing records in that one hosted zone: replace `HOSTED_ZONE_ID`, or drop the statement). EC2 has no name prefix to scope launch
templates, VPCs and subnets by, so that statement is limited by region only. The policy has not been
exercised: expect to add an action or two from the first "not authorized" message.

Then, with a wheel of the client in a `pgw-test-*` bucket (the release is not on the package index) and a
presigned HTTPS link to it:

1. Upload `pgw-customer.yaml` to a `pgw-test-*` bucket and create the stack `pgw-ep-test1` as above with
   `ApiKey`, `ServiceZoneId` (the provider's zone ID), `PackageUrl`, `PackageSha256`, and `ProviderCidr`.
2. Watch `/pgw/pgw-ep-test1` in CloudWatch Logs (`<instance>/bootstrap`). The stack is complete when the server
   signals that the endpoint answers; note the minutes (the health-check grace period must be longer).
3. From an instance in the VPC: the `TryIt` output; a request without the token must get 401. Then the
   `Connect` output followed by an unchanged OpenAI script, `TryItPython`, `pgw endpoint env --stack
   pgw-ep-test1`, and the `AccessTokenConsole` link (it must open the secret's page: the address format is
   written from the console's documentation and has not been opened). Attach `ClientSecurityGroup` to an
   instance outside `AllowedCidr`: it must get through.
   - *From outside the VPC without a certificate* (a functional test, made-up prompts only): create the stack
     with `InternetFacing=yes`, `AllowedCidr=<your public address>/32` and `AllowUnencryptedTest=yes`. Without
     the third the form must refuse. `Encryption` must say `NONE`. A request from another address must hang.
   - *From outside with a certificate*: `InternetFacing=yes`, `AllowedCidr` with two ranges, `CertificateArn`,
     `DomainName`, `HostedZoneId`. `EndpointUrl` must be `https://<DomainName>/v1`; `openssl s_client -tls1_1`
     must be refused and `-tls1_2` accepted; both ranges must get through and a third address must not. This
     also confirms that CloudFormation accepts the conditions that split `AllowedCidr` (cfn-lint does).
4. Check the secret hygiene: `aws ec2 describe-launch-template-versions` (decode the user data), the stack's
   parameters, outputs and events, the instance's tags and the log group must not contain the key or the token.
5. Self-healing: terminate the server; the group must start another, and the endpoint must answer again at the
   same address. Note the minutes without an endpoint.
6. Update without interruption: change `PackageVersion` (or `DrainSeconds`, which also makes a new launch
   template version) while a client sends requests in a loop; count failed requests.
7. `UpdatePolicy=automatic` with `UpdateSchedule=rate(1 hour)`: the refresh must start and finish.
8. Capacity fallback cannot be forced; `aws autoscaling describe-scaling-activities` shows which type was used.
9. Delete the stack; verify that no instance, load balancer, secret or log group named `pgw-ep-test1` remains
   (Secrets Manager may keep a deleted secret for a recovery window; to verify).

### The container path (Kubernetes)

There was no container image or Helm chart for `pgw sdk serve` in the repository: the charts under
`deploy/helm` are for other components (`pgw-gateway`, `pgw-factory`, `pgw-service`). `endpoint.Dockerfile` is
a first image for it, **not built or run**: the wheel checked by SHA-256, a non-root user, the API key as a
mounted file, `pgw setup` then `pgw sdk serve`. Follow-up, not done: a Helm chart (a StatefulSet with a volume
for `/var/lib/pgw`, a Secret volume for the key, a Service, a node selector for the service's zone and for
AMX-capable nodes, CPU and memory requests of a whole 32-vCPU node), the root helper as a DaemonSet on those
nodes, and a measurement of the speed in a pod.

### What is automatic on a server

`pgw setup` measures the connection and, on a same-zone link, the service applies the matching machine
settings by itself at every start. The root helper (`pgw sdk hold-idle --install`) keeps the CPUs out of their
deep idle states, turns the network card's interrupt coalescing off and sets socket busy polling. See
`docs/sdk/onboarding.md`.
