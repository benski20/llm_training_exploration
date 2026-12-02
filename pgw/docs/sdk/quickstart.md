# Quickstart: the PGW client library

PGW is encrypted LLM inference: your application uses an open-weight LLM on our GPUs, and your prompts and answers
are encrypted on your own server before they reach those GPUs. Our GPUs compute on encrypted data and never hold
the keys; your server checks every result with a cryptographic integrity check before it uses it
([Concepts](concepts.md) has the mechanism, [Security model](security.md) the assumptions and the review status:
no independent security review yet). You install one Python package and change one import. Your code keeps the
OpenAI client interface it already uses.

## The two steps

**1. Run this on your server** (a Linux server in the same cloud region as our service; the *Quickstart* page of
the developer platform names the region):

```bash
pip install pgw-sdk && pgw setup
```

(Copy the line from the Quickstart page: while `pgw-sdk` is not on the public package index, 2026-12-01, the
page names the address of the release file in place of `pgw-sdk`.) `pgw setup` asks `Paste your API key:` (hidden input; *Create API key* on the Quickstart page shows the key once),
checks the machine, measures the link, downloads and verifies the model, sizes and starts the mask supply, and
ends with `Ready.` and the speed to expect. It stores the key for your user, so nothing has to be exported
([Onboarding](onboarding.md#what-pgw-setup-does)).

**2. Use it:**

```python
from pgw import OpenAI

client = OpenAI()
reply = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(reply.choices[0].message.content)
```

Or keep your OpenAI code: run `pgw sdk serve` and set `base_url="http://127.0.0.1:8000/v1"` in your OpenAI
client. No server yet? See [Managed private endpoint](managed-endpoint.md).

That is all. The rest of this page is the same path in detail, about ten minutes from nothing to a streamed
answer; most of that time is the one-time model preparation on first use.

## 1. Requirements

| | |
|---|---|
| Python | 3.11, 3.12 or 3.13 (CPython) |
| Operating system | Linux x86_64 with glibc 2.34 or newer (Amazon Linux 2023, Ubuntu 22.04+, Debian 12, RHEL 9). Linux aarch64, older Linux (glibc 2.28) and macOS on Apple silicon are planned, not yet released: [platforms](installing.md#platforms) |
| Hardware | CPU only. No GPU, no CUDA. See [Supported models](models.md) for the CPU, memory and disk to plan per model |
| Network | outbound HTTPS to the provider address encoded in your key. Run in the **same data center** as our GPU service (see [Concepts](concepts.md#why-your-application-should-run-near-our-gpu)) |
| Key | an SDK key that starts with `pgw_`: create it in the developer platform (the platform address we send you, `https://<provider host>:8442/platform` unless we say otherwise; sign in with the access token we send you), or we issue one to you |

Alpine Linux (musl) and Windows are not supported in this release. For an install where every file is named and checked in advance, see [Installing and verifying a release](installing.md).

## 2. Install

### A smaller install

`pip install pgw-sdk` is enough everywhere. For a smaller install, use a virtual environment and, on Linux, the
CPU build of PyTorch: the default PyTorch package on
PyPI for Linux x86_64 also pulls several gigabytes of CUDA libraries that PGW never uses (it works all the same;
`pgw setup --verbose` says so in one line). Release 0.1 is
measured with PyTorch 2.15.0 (`torch==2.15.0` from the same index pins it); other versions from 2.4 on work and
give the same results.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip
pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu
```

With
the `uv` installer: `uv pip install pgw-sdk --torch-backend=cpu`.

The distribution is called `pgw-sdk`; the Python import name is `pgw`. (The name `pgw` on PyPI belongs to
an unrelated project. Do not install it.)

What you get: a wheel of 23 MB with prebuilt native extensions for your platform, plus its
50 dependencies. Nothing more is needed for `pgw setup` and `pgw sdk serve`: no extra. Measured on Linux x86_64 with the CPU build of PyTorch (Python 3.11 and 3.13), the whole
environment takes about 1.3 GB on disk, of which PyTorch is about 0.8 GB and Hugging Face `transformers`
about 0.13 GB. Model data is downloaded later, on first use, into a cache directory
([Configuration](configuration.md#cache-directory)).

Check the installation:

```bash
pgw version
pgw doctor
```

`pgw doctor` must end with no `FAIL` line. The `native` line must say
`pgw_fast, pgw_ntt, pgw_pks loaded`. If it says `pure-Python fallback`, PGW still works and gives the same
results, but much more slowly; see [Troubleshooting](troubleshooting.md#native-extensions-not-loaded).
Lines about the `gateway`, `service` and `factory` extras are warnings for server deployments and do not
concern the client library.

## 3. Your key

Keep the key out of your code and out of version control. `pgw setup` asks for it once and stores it for your
user (`~/.local/state/pgw/api-key`, readable by you only; `pgw logout` removes it). With a secret manager, give
your process the environment variable instead; it takes precedence over the stored key:

```bash
export PGW_API_KEY='pgw_...'
```

You can also pass it explicitly: `OpenAI(api_key=...)`. The key tells the library where our service is
and which certificate to trust (it is pinned), so there is no `base_url` to set.

## 4. First call

```python
from pgw import OpenAI

client = OpenAI()  # the key: PGW_API_KEY, else the one pgw setup stored
resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
    max_tokens=64,
)
print(resp.choices[0].message.content)
```

The first call on a machine does three things before it answers:

1. **Enrollment.** A client key pair is generated on your machine; our service issues a certificate for it.
2. **Model preparation.** The library downloads the public model data it needs and checks every file against
   the model fingerprint, which the library itself pins for every supported model (a service serving anything
   else is refused): the tokenizer and the small plaintext parts of the model for your process, and the public
   int8 weights for the background mask generation (about 6.5 GB at 7B; your request handling never loads them).
3. **Masks.** For `qwen2.5-7b-instruct` (the standard schedule) there is no setup: a background process on your
   machine makes the masks itself from the public weights (`mask_scheme="auto"` is `plain` there), on idle cores
   at the lowest priority; the first 32 mask slots are ready after seconds to a minute at 7B.

All three are cached. Measured on 2026-12-01 for `qwen2.5-7b-instruct` on a 16-vCPU server in our data center: 904
mask slots in stock 2.3 minutes after a cold start, the download included; plan for about 26 GB of disk (the
model's files and an 8 GB mask stock by default) and 16 cores. Later starts take seconds. **Before real traffic,
run `pgw setup`** (`pgw setup --model qwen2.5-7b-instruct` names the model; or `pgw sdk prepare --model
qwen2.5-7b-instruct`) once on the
machine, or on a bigger one and copy the result
([Configuration](configuration.md#preparing-a-model-ahead-of-time)): it does all three ahead of time and makes a
ready stock for one typical request, so your first requests do not wait. While a setup runs, `pgw sdk status`
shows `first-time setup in progress` with the share done and an estimate of the time left. Mask generation keeps
running in background processes while your process is up. The
[Configuration reference](configuration.md#cache-directory) has the disk figures.

### Opt-in: the faster variant `qwen2.5-7b-instruct-fast`

`qwen2.5-7b-instruct-fast` is a variant of the 7B that needs about half the round trips per token (49 instead of
113) and gives slightly different answers ([Supported models](models.md#model-variants-faster-slightly-different-answers)).
It is not the default, because its first use is long:

* it downloads 1.9 GB of tables on top of the 7B's files and derives its public fused tables once (8.6 GB on disk,
  about 4 minutes on 4 cores);
* its masks are made with `pks-v3`, which needs a one-time mask setup before the first mask. With `hint="auto"`
  your machine takes the expensive part of it from our service (verified before use) or computes it itself,
  whichever it measures to be faster on the first two layers;
* measured on 2026-12-01 on a 16-vCPU server in our data center, before those changes: **not ready after 33
  minutes**. With them, the parts we have measured add up to about 8 minutes (download 2, tables 3, one-time mask
  setup 3 on 4 AMX cores, the last one on synthetic layers of the 7B's shapes) plus the first encrypted masks,
  which we have not measured. The whole has not been timed against a live service yet.

To use it, name it: `pgw setup --model qwen2.5-7b-instruct-fast` (or `pgw sdk prepare --model
qwen2.5-7b-instruct-fast`) before real traffic, then `model="qwen2.5-7b-instruct-fast"` in your calls. Requests
for `qwen2.5-7b-instruct` are answered in the meantime: the two are separate models with separate masks, and a
request for the variant is never answered by the original (their answers differ). `pgw status` shows the
variant's setup with the share done and the time left.

**Placement.** Run the process that imports `pgw` in the same data center as our GPU service: every
generated token needs about a hundred round trips to it ([Concepts](concepts.md#why-your-application-should-run-near-our-gpu)).
For the pilot, that is a CPU machine in the data center we name with your key. `pgw sdk netcheck` measures the
line to our service from the machine (it reads the address from `PGW_API_KEY`; nothing but probe traffic is sent):
an idle round trip well below 1 ms means you are in the right place.

## 5. Streaming

```python
stream = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Write a haiku about privacy."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## 6. Async

```python
import asyncio
from pgw import AsyncOpenAI

async def main() -> None:
    client = AsyncOpenAI()
    resp = await client.chat.completions.create(
        model="qwen2.5-7b-instruct", messages=[{"role": "user", "content": "Hi"}]
    )
    print(resp.choices[0].message.content)

asyncio.run(main())
```

Concurrent requests from one process share the in-process gateway, which batches them: create one client
per process and reuse it, rather than one per request.

## 7. Next steps

* [Onboarding](onboarding.md): `pgw setup` and `pgw status`, the same-region requirement, the automatic mask rule.
* [Concepts](concepts.md): what is encrypted and how, what stays private, what runs where, and why placement matters.
* [Configuration reference](configuration.md): client options, request parameters, environment variables.
* [Examples](../../examples/README.md): chat, streaming, async, and a FastAPI service.
* [Troubleshooting](troubleshooting.md) and the [security model](security.md).
