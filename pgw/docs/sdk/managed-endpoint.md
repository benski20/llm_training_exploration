# A managed endpoint in your own AWS account

One click creates, inside **your** AWS account, an endpoint that speaks the OpenAI API. Your applications point
their existing OpenAI client at it. You do not need to own or set up a server.

The server behind the endpoint is the one machine that sees your prompts and answers in plain text. It encrypts
what it sends on to our GPUs with one-time masks and keeps the keys
([Concepts](concepts.md#the-words-on-these-pages)). It runs in your account: we have no login, no role and no
access to its data.

> **Status.** The private endpoint has been launched in a real AWS account three times. The public option
> (CloudFront) has been launched once. A launch in an AWS account other than the one our service runs in has
> **not been tested yet**. Not rehearsed on a launched stack: rotating the access token, replacing a failed
> server, a rolling update. The technical reference is
> [deploy/aws/customer](../../deploy/aws/customer/README.md). The protocol and its implementation have not had
> an independent security review yet ([Security model](security.md)).

## Three steps

```mermaid
flowchart LR
    K["1. Create API key<br/>PGW platform, shown once"] --> L["2. Launch in AWS<br/>paste the key, tick the box,<br/>Create stack"]
    L -- "wait for CREATE_COMPLETE" --> O["3. Outputs tab<br/>Connect, EndpointUrl, ChatUrl"]
```

1. **Create an API key.** In the PGW platform, open *Quickstart*, choose **I need a server** and press *Create
   API key*. Copy the key: it is shown once.
2. **Launch.** Press **Launch in AWS** (the button is there once we have turned it on for your region). AWS
   CloudFormation opens in your account, in the right region, with everything filled in except your API key.
   Paste the key into the `ApiKey` field. The `AccessToken` field below it is optional: the quickstart can make
   an access token in your browser for it, and the platform's Chat page then opens your chat signed in
   ([the access token](#the-access-token)). Tick the box that lets the stack create its own roles, and press *Create stack*.
   Wait until the stack's status is `CREATE_COMPLETE`: 6 minutes in our launches. If it fails, the stack's
   *Events* tab names the reason; delete the stack and launch again.
3. **Use it.** Run one line in a shell that is signed in to your AWS account: on a machine inside your network,
   or, with public access, anywhere. It sets the endpoint's address and its access token for your OpenAI client:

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

   The same line is in the stack's **Outputs** as `Connect`, next to `EndpointUrl`, `ChatUrl` (the chat page)
   and `TryIt`, a ready `curl` request.

## Reaching your endpoint

One choice in the form, `Access`. Every request must carry the [access token](#the-access-token) in each case.

| `Access` | who can reach it | encryption in transit |
|---|---|---|
| **private** (the default) | only your network: the same VPC, or one with a route to it | TLS if you give a certificate. Without one, requests inside your network are plain HTTP |
| **public** | the internet, at an https address AWS assigns (Amazon CloudFront in your account). No domain, no certificate | HTTPS to CloudFront. From CloudFront to your server: plain HTTP inside your VPC |
| **your own name** (`InternetFacing=yes`) | the public addresses you list in `AllowedCidr` | TLS 1.2 or newer on port 443, with your certificate |

The choice changes who can reach your server. It does not change what we see: the data your server sends on to
our GPUs is encrypted with one-time masks in every case.

### Public: an https address that works from anywhere

```mermaid
flowchart LR
    A["Your application<br/>anywhere"] -- "1. HTTPS, TLS 1.2+<br/>access token" --> C["CloudFront<br/>your AWS account"]
    C -. "2. plain HTTP<br/>inside your VPC" .-> S["Your server<br/>keeps the keys"]
    S -- "3. encrypted with<br/>one-time masks" --> G["Our GPUs"]
```

With `Access=public` the stack adds Amazon CloudFront, in your account, in front of the endpoint. `EndpointUrl` is
then an https address under `cloudfront.net` with a name AWS assigns, and `Connect` works from anywhere.

- **Everything is still in your account.** The address and its certificate are AWS's, assigned to a resource
  you own. We are not in the path of your requests, we hold no certificate key and we own no name. We do not
  offer an address under a domain of ours: whoever controls a name can point it elsewhere and impersonate your
  endpoint.
- **The server stays private.** It still has no public address. The load balancer in front of it stays internal
  and admits CloudFront (and the client group) only, so there is no way in from the internet that goes around
  CloudFront.
- **Where transport encryption ends.** Your request is encrypted (HTTPS only, TLS 1.2 or newer) from your
  application to CloudFront. From there it travels to your server inside your VPC as plain HTTP, over AWS's
  network and never over the internet. That last hop is not encrypted: CloudFront can only encrypt it towards a
  certificate for a name, which is what this option spares you. The access token is a credential, not a key of
  the product's encryption.
- **Banks and similar:** prefer private. If you need access from outside, use your own name and certificate
  (next section) when your rules require that you hold the certificate, that TLS reaches your own load
  balancer, that only named addresses may connect at the network level, or that no content-delivery service
  sits in the path. Public is for teams who want a URL and a key, like any hosted API.
- **Limits.** A request ends if the server sends nothing for 120 seconds. A streamed answer sends every token
  as it is made, so only the wait for the first token counts, and an answer may last as long as it needs. An
  answer that is not streamed sends nothing until it is complete: from outside, ask for streaming for anything
  that could take longer than two minutes. A request may be up to 8 MiB. The service's own limits on request
  rate and wrong tokens are in the table below.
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
| authentication | every request needs the access token, the chat's own calls included (it signs in with the same token). 43 random characters (256 bits), made in your Secrets Manager. It is never in an address, a log, a tag or an output, and it is compared in constant time. Without a token only the health check answers, with `{"status": "ok"}` and nothing else, and the chat's sign-in page loads | met |
| abuse protection | AWS Shield Standard, which CloudFront includes at no charge, absorbs network floods. The service limits the rest itself. Wrong tokens: after 10 from one address that address is locked out, for 1 second at first and twice as long after each further one, up to 15 minutes; above 120 wrong tokens a minute from all addresses, only addresses that have used the right token in the last day are still listened to. Requests: 600 a minute and 32 in progress per token, 1200 a minute and 64 in progress overall, 256 open connections. Size and time: headers up to 32 KiB within 10 seconds, a body up to 8 MiB within 120 seconds, a silent connection ends after 120 seconds. A refused request gets `429` or `503` with `Retry-After`. The chat's sign-in is counted by the same lockout, and its answers and uploads by the same request limits, per browser session. The caller's address is the one CloudFront reports, on requests that carry the origin secret CloudFront adds (`OriginSecret`). An application in the client group that calls the load balancer directly does not have that secret: it is counted under its own address, whatever headers it sends. An AWS WAF rule (`WebAclArn`) remains an option if you want to stop a flood before it reaches your server | met; the limits are tested without a network, not yet under a real flood |
| key management | the token exists only in your Secrets Manager. Change the secret and the server accepts the new token within about two minutes, without a restart; the old token keeps working for 15 more minutes so that callers can switch, then it is refused ([how](#rotating-the-access-token)). A secret that is emptied by mistake changes nothing: the last good token stays in force | met; not yet rehearsed on a launched stack |
| logging | never bodies, never the token. The service writes one line per request (time, method, path, status, bytes, duration, caller address, an 8-digit fingerprint of the token) and a separate line for every failed authentication, to the log group in your CloudWatch, kept for `LogRetentionDays` ([the lines and an alarm on wrong tokens](#the-access-log-and-an-alarm-on-wrong-tokens)). On the server itself the log cannot fill the disk: every five minutes a log file over 50 MB is compressed and started afresh, and the five newest compressed files are kept (about 300 MB of lines); older lines exist only in CloudWatch. With `AccessLogs=yes`, CloudFront also writes its own line per request to an S3 bucket in your account. **The alarm on repeated wrong tokens is not created by the stack**: the two commands are below | met, except the ready-made alarm |
| browser safety | no CORS header is sent, so a web page from another site cannot read answers. The service marks its API answers as not to be stored and not to be sniffed; CloudFront adds HSTS; the chat page checks the origin of every change and sets its own headers | met |
| least privilege, no access for us | unchanged: the stack creates no role, user or key for us, and CloudFront is yours | met |
| an allow-list of addresses | `AllowedCidr`, enforced at CloudFront | built |

### Public access: what an outsider can and cannot do

The public path was read once more as an attacker would read it, from the address on the internet to the process
on your server. "Outsider" is anyone who has the address and not the access token. Every row is covered by a
test that runs without a network; none has been tried against a launched stack yet.

| an outsider tries to | what happens |
|---|---|
| read something without the token | Three things answer. `/healthz` says `{"status": "ok"}` and nothing else. `/chat/` gives the sign-in page and its script and style files, the same for everyone. `/chat/api/session` says "not signed in". Everything else is `401` or `404` with one fixed text each: no version, no model name, nothing of the request repeated |
| guess the token | The token has 256 random bits. One address gets 10 free wrong tokens, then a lockout that doubles from 1 second to 15 minutes: at best about 1,500 guesses a day. All addresses together get 120 wrong tokens a minute, 172,800 a day, before only known callers are still listened to. A year of that finds the token with a chance below 1 in 10^69. The chat's sign-in and the API share the count |
| lock your users out by guessing | An address is locked out only by its own wrong tokens. A flood of wrong tokens from many addresses keeps callers from *new* addresses out while it lasts (`429`); callers that used the right token in the last day are not affected. `AllowedCidr` or a WAF rate rule stops the flood at CloudFront |
| pose as another address, or as an https caller | The caller's address and the scheme are taken from CloudFront's headers only on requests that carry the origin secret CloudFront adds; CloudFront replaces those headers when a caller sends them. A request that reaches the load balancer another way (an application in the client group) is counted under its connection's address |
| go around CloudFront | The load balancer has no public address. Its security group admits CloudFront's origin-facing servers and the client group, the servers admit the load balancer only |
| hold connections open with slow requests | Headers must arrive within 10 seconds, a body within 120, and a body is read only after the token (API) or the session (chat) was checked. At most 256 connections are open; one more gets `503` |
| send something huge | Headers over 32 KiB: `431`. An API body over 8 MiB, a chat request over 1 MiB, an uploaded file over 20 MB: `413`, decided from the announced length before anything is read. A body without a length (chunked) is refused. Without the token or a session no body is read at all |
| make the server and CloudFront disagree where a request ends | A request must state its length once, in digits, or it gets `400`. Whenever the server answers without having read a body, it closes the connection, so a left-over body is never taken for the next caller's request |
| attack the document reader (needs a signed-in user to upload the file) | PDF and Word files are parsed in a child process with 30 seconds of CPU, 2 GB of memory and 60 seconds in all. Before it parses a byte the child gives up the ability to open any file or socket, so it cannot read the key or the token and has no network; its environment holds no setting of the service. The serving process does not let other processes of its user read its memory. At most 400 pages are read, a Word file's XML may not declare entities, and at most two files are read at once |
| make a signed-in user's browser act for them (CSRF) | The session cookie is HttpOnly, `SameSite=Strict`, Secure and limited to `/chat`. Every changing call must come from the page's own origin over https and carry the session's CSRF token; other origins are refused, there is no CORS. The API takes the token from a header that a browser never adds by itself |
| put the chat in a frame (clickjacking) | Every answer of the chat forbids framing (`frame-ancestors 'none'` and `X-Frame-Options: DENY`); CloudFront adds the same to the API's answers |
| poison a cache, or read another caller's cached answer | CloudFront caches nothing, error answers included, and the API's answers say `no-store`. Only the chat's static files may be cached, by the browser; they are the same for everyone |
| use a false Host header | CloudFront serves the distribution's own name only. The server compares the Host header with the page's origin and uses it for nothing else: redirects are relative, no address is built from it |
| use an old TLS version | TLS 1.0 and 1.1 are refused at CloudFront, and again by the service when CloudFront reports one |
| fill the server's disk with log lines | Each request is one line of metadata; the log is rotated every five minutes at 50 MB and five files are kept |

What AWS sees, since the path runs through its services: CloudFront ends TLS, so requests and answers pass
through CloudFront in clear, and travel from there to your load balancer as plain HTTP inside AWS's network. The
access token, the origin secret and the API key are in AWS Secrets Manager in your account; the origin secret
is also readable by whoever in your account may read the distribution's settings. The metadata log is in your
CloudWatch. PGW is in none of these places.

Not done yet:

- Nothing in this table has run against a launched stack. In particular, that CloudFront replaces the origin
  secret header and takes up a rotated secret is taken from AWS's documentation.
- The document reader runs as the service's own user, not as a separate one, and without a system-call filter.
  It can open nothing, but a reader that was taken over could still stop the service (which restarts).
- Requests without a token are not rate limited per address by the service; they are refused cheaply, and a WAF
  rule is the tool if someone sends millions.
- The hop from CloudFront to your load balancer is plain HTTP inside AWS's network (the price of needing no
  certificate; your own name and certificate, below, avoids CloudFront altogether).

### How this compares with a hosted AI API

| | a hosted AI API | your endpoint with `Access=public` |
|---|---|---|
| address | the vendor's name and certificate | AWS's name and certificate, on a resource in your account |
| encryption in transit | HTTPS to the vendor | HTTPS to CloudFront in your account, then plain HTTP inside your VPC |
| authentication | an API key the vendor issues and stores | a token that only you hold, in your Secrets Manager |
| who can read your prompts | the vendor: its servers process them in plain text | **only your own server.** The GPU provider (us) receives encrypted data that is random to it, and does not hold the keys |
| rate limits and abuse controls | the vendor's, built in | AWS's flood protection, and the service's own limits on wrong tokens, request rate and requests in progress; the numbers are yours to change |
| logs | the vendor's, under its retention policy | yours, in your account: one line of metadata per request, never content |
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

Every request must carry an access token, so that reaching the endpoint is not enough to use it. The token (43
random characters, 256 bits) is kept in your AWS Secrets Manager. Our servers never receive it, and it is not in
any link, output, tag or log. Where it comes from is your choice:

| | who makes it | who else handles it |
|---|---|---|
| the stack (the `AccessToken` field left empty) | AWS, in your account | nobody. The chat asks for it once per browser |
| the PGW platform's quickstart | the platform page's code, inside your browser | that browser (its storage for the platform's site) and your clipboard. Never our servers. The platform's Chat page then opens your chat signed in ([how](chat.md#on-your-endpoint)) |
| your own secret (`AccessTokenSecretArn`), the strictest | you | nobody of ours, and no page of ours |

AWS does not take hidden fields from a link, so the token made in the browser is pasted into the form, like the
API key; it is never in the launch link. The form's field is a hidden one: AWS does not show the value in
the console or in the stack's description.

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

### Rotating the access token

1. Open the secret (output `AccessTokenConsole`), choose *Retrieve secret value*, then *Edit*, and save a new
   token as plain text: at least 32 characters, no spaces
   (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"` makes one).
2. Wait two minutes. Each server reads the secret again once a minute and accepts the new token from then on.
3. Move your applications to the new token within 15 minutes. After that the old token is refused.

The longest delay between saving the secret and the server accepting the new token is about two minutes; no
server is replaced and no request is interrupted. People who signed in to the chat with the old token sign in again once, when the
old token ends. To shut a leaked token out at once instead of after 15 minutes, replace the server after
step 1 (output `Servers`): a new server starts with the new token only. If the secret is saved empty or with
spaces in it, the servers keep the last good token and write an error to their log.

### The access log and an alarm on wrong tokens

The service's log is in the stack's log group (output `Logs`), in the stream `<instance>/endpoint`. Each
request is one JSON line with `"event":"access"`; each failed authentication is a line with
`"event":"auth_failure"`, the caller's address and a `reason` (`missing`, `wrong`, `locked_out`,
`too_many_failures`). [Configuration](configuration.md#the-openai-compatible-port-pgw-sdk-serve) shows both
lines and every limit. To be told about repeated wrong tokens, count those lines and alarm on the count
(the log group is `/pgw/<stack name>`; the SNS topic is yours):

```bash
aws logs put-metric-filter --log-group-name /pgw/pgw-ep-endpoint --filter-name pgw-auth-failures \
  --filter-pattern '{ $.event = "auth_failure" && $.reason != "missing" }' \
  --metric-transformations metricName=AuthFailures,metricNamespace=PGW/pgw-ep-endpoint,metricValue=1,defaultValue=0
aws cloudwatch put-metric-alarm --alarm-name pgw-ep-endpoint-wrong-tokens --namespace PGW/pgw-ep-endpoint \
  --metric-name AuthFailures --statistic Sum --period 300 --evaluation-periods 1 --threshold 20 \
  --comparison-operator GreaterThanOrEqualToThreshold --treat-missing-data notBreaching \
  --alarm-actions arn:aws:sns:us-east-2:111122223333:your-topic
```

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

You pay AWS, not us, for what the stack runs: your cloud's price for the chosen server, its disk (270 GiB
at 7B, 370 GiB at 14B, 390 GiB at 32B; see [long prompts](#long-prompts-and-documents)),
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

## Long prompts and documents

Every token of a prompt is protected by a one-time encryption mask that your server makes ahead of use and keeps
on its disk. The stock of masks therefore sets the longest prompt one request can carry, and the server's disk
is sized for it (`MaskStoreGB`, default `auto`):

| model | mask stock (`auto`) | longest prompt | disk per server |
|---|---|---|---|
| Qwen2.5 7B (default) | 202 GB | the model's whole context, 32,768 tokens | 270 GiB |
| Qwen2.5 14B (preview) | 303 GB | the whole context, 32,768 tokens | 370 GiB |
| Qwen2.5 32B (preview) | 320 GB (the cap) | about 16,600 tokens; `MaskStoreGB=640` (720 GiB of disk) gives the whole context | 390 GiB |

The disk is the stock divided by 0.9, plus 60 GB for the system and the model's public data. A smaller
`MaskStoreGB` (16 to 256) costs less disk and takes shorter prompts: 64 GB hold about 10,300 tokens at 7B.

* **A new server answers before the stock is full.** A request starts as soon as the masks of its prompt are in
  stock, and its answer takes masks as they are made. Short prompts work within minutes of a start; the stock
  then fills while the server is idle (32,768 masks: 9 to 16 minutes at the 62 and 35 masks a second measured
  on a 32-vCPU client at 7B, one run; not yet measured on this template). The chat shows how long a document it can take at each moment, and
  `pgw sdk status` on the server shows the stock.
* **A prompt that cannot fit is refused at once**, in words that say how long a prompt the server takes; it
  is never cut silently and never fails halfway for this reason.
* **Reading a very long prompt takes disk time**: 30,000 tokens at 7B are 185 GB of masks, four minutes at the
  volume's 750 MB/s before any computing. Not yet measured.
* Masks stay one-time: each is used for one token and then destroyed, whatever the size of the stock.

These sizes are computed from the models' shapes. **No server has been launched with them yet.**

**Follow-up questions.** The endpoint reuses the earlier turns of a conversation: a follow-up on a long document
runs only its new tokens and takes masks only for them (bit-identical answers). The earlier turns stay in the
server's memory for ten minutes after their last use, within a budget sized from the server's memory and the
model. The stack's parameter `ConversationReuse` (`on` by default) turns it off: with `on`, our service can tell that a
request began with the same tokens as an earlier one of your endpoint and how many of its tokens were new. What we learn with it on is in the table below; the details are in
[PGW Chat: documents](chat.md#documents).

## What we can and cannot see

| | |
|---|---|
| your prompts and answers | **We cannot see them.** They exist in plain text only on the server in your account. Our GPUs receive encrypted (masked) data that is random to them, and the server checks every result with a cryptographic integrity check |
| your API key | It is in your Secrets Manager. We know the key, because we issued it; we do not see where or how you store it |
| the server | **We have no access.** The stack creates no role, user or key for us. Nobody can log in over SSH. A shell through AWS Session Manager exists only if you turn it on, and then only for your own administrators |
| logs and metrics | They go to your CloudWatch, not to us. The service does not log the content of requests |
| what we do see | the encrypted traffic your server sends to our service, when and how much, from which address, and which model your key uses |
| where your chat is (`ListOnPlatform`, on by default) | each server tells our service the address of its chat, the stack's name, the model and whether it is ready, at start and every minute, so that the platform's Chat page lists your endpoint. Nothing else: no token, nothing of a conversation. `ListOnPlatform=no`: we are told nothing |
| with conversation reuse (`ConversationReuse`, on by default) | also that a request began with the same tokens as an earlier request of your server in the last ten minutes (the usual case: the next turn of a conversation; also a regenerated or edited turn, or a new conversation that starts with the same instructions and document), and how many of its tokens were new; from timing, roughly how long the whole conversation is. Nothing about what the tokens are. With reuse off we see every turn's full length instead |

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

**Not offered: a role for us.** We cannot operate, repair or inspect the server for you. A narrow vendor lifecycle role that lets
us start and replace servers is a possible later option, only at your request, and only once releases are signed
and reproducibly built.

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
