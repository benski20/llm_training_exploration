# Quickstart: the PGW client library

PGW is encrypted LLM inference. Your server encrypts your prompts before they reach our GPUs. Our GPUs compute on
encrypted data and never hold the keys. Your server checks every result with a cryptographic integrity check, then
decrypts it.

```mermaid
flowchart LR
    A["Your application"] -- prompt --> S["Your server<br/>encrypts, checks, decrypts<br/>keeps the keys"]
    S -- "encrypted data" --> G["Our GPUs<br/>compute on encrypted data"]
    G -- "encrypted result" --> S
    S -- answer --> A
```

The protocol and its implementation have not had an independent security review yet: see the
[security model](security.md). [Concepts](concepts.md) explains the mechanism.

## The two steps

You need a Linux server in the same cloud region as our service. The *Quickstart* page of the developer platform
names the region. No server yet? Use a [managed endpoint](managed-endpoint.md) instead.

**1. Run this on your server:**

```bash
pip install pgw-sdk && pgw setup
```

Copy the line from the Quickstart page. `pgw-sdk` is not on the public package index (2026-12-01), so the page
puts the address of the release file in place of `pgw-sdk`.

- It asks `Paste your API key:` (hidden input). *Create API key* on the Quickstart page shows a key once.
- It checks the machine, measures the link, downloads and verifies the model, and sizes and starts the mask supply.
- It ends with `Ready.` and the speed to expect. If it stops earlier, it says what to fix in one sentence.

The key is stored for your user, so nothing has to be exported ([Onboarding](onboarding.md#what-pgw-setup-does)).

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

To keep your OpenAI code unchanged, run `pgw sdk serve` and set `base_url="http://127.0.0.1:8000/v1"` in your
OpenAI client.

That is all. Everything below is reference.

## Requirements

| | |
|---|---|
| Python | 3.11, 3.12 or 3.13 (CPython) |
| Operating system | Linux x86_64 with glibc 2.34 or newer (Amazon Linux 2023, Ubuntu 22.04+, Debian 12, RHEL 9). Linux aarch64, older Linux (glibc 2.28) and macOS on Apple silicon are planned, not yet released: [platforms](installing.md#platforms). Alpine Linux (musl) and Windows are not supported |
| Hardware | CPU only. No GPU, no CUDA. [Supported models](models.md) has the CPU, memory and disk per model |
| Network | Outbound HTTPS to the provider address encoded in your key |
| Placement | The **same data center** as our GPU service: every generated token needs about a hundred round trips to it ([Concepts](concepts.md#why-your-application-should-run-near-our-gpu)). `pgw sdk netcheck` measures the line; an idle round trip well below 1 ms means you are in the right place |
| Key | An SDK key that starts with `pgw_`. Create it in the developer platform (`https://<provider host>:8442/platform` unless we say otherwise; sign in with the access token we send you) |

For an install where every file is named and checked in advance, see
[Installing and verifying a release](installing.md).

## A smaller install

`pip install pgw-sdk` is enough everywhere. On Linux x86_64 it also pulls several gigabytes of CUDA libraries that
PGW never uses. For a smaller install, use a virtual environment and the CPU build of PyTorch:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip
pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu
```

With the `uv` installer: `uv pip install pgw-sdk --torch-backend=cpu`.

- The distribution is called `pgw-sdk`; the import name is `pgw`. The name `pgw` on PyPI belongs to an unrelated
  project. Do not install it.
- Size: a wheel of 23 MB with prebuilt native extensions, plus its 50 dependencies. The whole environment takes
  about 1.3 GB on disk (measured on Linux x86_64 with the CPU build of PyTorch, Python 3.11 and 3.13). Model data
  is downloaded later, into a cache directory ([Configuration](configuration.md#cache-directory)).
- Release 0.1 is measured with PyTorch 2.15.0 (`torch==2.15.0` pins it). Versions from 2.4 on work and give the
  same results.

Check the installation:

```bash
pgw version
pgw doctor
```

`pgw doctor` must end with no `FAIL` line. The `native` line must say `pgw_fast, pgw_ntt, pgw_pks loaded`. If it
says `pure-Python fallback`, PGW gives the same results much more slowly: see
[Troubleshooting](troubleshooting.md#native-extensions-not-loaded). Lines about the `gateway`, `service` and
`factory` extras do not concern the client library.

## Your key

`pgw setup` stores the key in `~/.local/state/pgw/api-key`, readable by you only. `pgw logout` removes it.

With a secret manager, give your process the environment variable instead. It takes precedence over the stored
key:

```bash
export PGW_API_KEY='pgw_...'
```

You can also pass it explicitly: `OpenAI(api_key=...)`. Keep the key out of your code and out of version control.
The key tells the library where our service is and which certificate to trust (it is pinned), so there is no
`base_url` to set.

## First call

The first use of a model on a machine does three things. `pgw setup` does them ahead of time; without it, the
first request waits for them.

1. **Enrollment.** A client key pair is generated on your machine; our service issues a certificate for it.
2. **Model preparation.** The library downloads the public model data and checks every file against the model
   fingerprint, which the library itself pins (a service serving anything else is refused): the tokenizer and
   the small plaintext parts of the model, and the public int8 weights for the background mask generation (about
   6.5 GB at 7B).
3. **Masks.** For `qwen2.5-7b-instruct` there is no setup: a background process on your machine makes the masks
   itself from the public weights (`mask_scheme="auto"` is `plain` there), on idle cores at the lowest priority.
   The first 32 mask slots are ready after seconds to a minute at 7B.

All three are cached. Later starts take seconds.

Measured on 2026-12-01 for `qwen2.5-7b-instruct` on a 16-vCPU server in our data center: 904 mask slots in stock
2.3 minutes after a cold start, the download included; plan for about 26 GB of disk (the model's files and an 8 GB
mask stock by default) and 16 cores.

**Before real traffic, run `pgw setup`** once on the machine (`pgw setup --model qwen2.5-7b-instruct` names the
model; or `pgw sdk prepare --model qwen2.5-7b-instruct`), or run it on a bigger
machine and copy the result ([Configuration](configuration.md#preparing-a-model-ahead-of-time)). While a setup
runs, `pgw sdk status` shows `first-time setup in progress` with the share done and the time left. Mask generation
keeps running in background processes while your process is up.

### Opt-in: the faster variant `qwen2.5-7b-instruct-fast`

`qwen2.5-7b-instruct-fast` needs about half the round trips per token (49 instead of 113) and gives slightly
different answers ([Supported models](models.md#model-variants-faster-slightly-different-answers)). It is not the
default, because its first use is long:

* It downloads 1.9 GB of tables on top of the 7B's files and derives its public fused tables once (8.6 GB on disk,
  about 4 minutes on 4 cores).
* Its masks are made with `pks-v3`, which needs a one-time mask setup before the first mask. With `hint="auto"`
  your machine takes the expensive part of it from our service (verified before use) or computes it itself,
  whichever it measures to be faster on the first two layers.
* Measured on 2026-12-01 on a 16-vCPU server in our data center, before those changes: **not ready after 33
  minutes**. With them, the parts we have measured add up to about 8 minutes (download 2, tables 3, one-time mask
  setup 3 on 4 AMX cores, the last one on synthetic layers of the 7B's shapes) plus the first encrypted masks,
  which we have not measured. The whole has not been timed against a live service yet.

To use it: `pgw setup --model qwen2.5-7b-instruct-fast` before real traffic, then
`model="qwen2.5-7b-instruct-fast"` in your calls. The two are separate models with separate masks. A request for
the variant is never answered by the original. `pgw status` shows the variant's setup with the share done and the
time left.

## Streaming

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

## Async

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

Create one client per process and reuse it. Concurrent requests from one process share the in-process gateway,
which batches them.

## Long context and conversations

Context goes in `messages`, as with any OpenAI-compatible API: a system message, the earlier turns, a document
inside a message. The same holds for the `/v1/chat/completions` of a
[managed endpoint](managed-endpoint.md). The chat template is applied to the whole list once per request; nothing
is kept between requests unless prefix reuse is on, so every turn sends the whole conversation again.

```python
doc = open("report.txt").read()
messages = [
    {"role": "system", "content": "Answer from the document only."},
    {"role": "user", "content": doc + "\n\nWhat is the delivery date?"},
]
first = client.chat.completions.create(model="qwen2.5-7b-instruct", messages=messages)
messages += [
    {"role": "assistant", "content": first.choices[0].message.content},
    {"role": "user", "content": "And who signed it?"},
]
second = client.chat.completions.create(model="qwen2.5-7b-instruct", messages=messages)
print(second.usage.prompt_tokens, second.usage.prompt_tokens_details.cached_tokens)
```

**What it costs.** Every prompt token takes one encryption mask (about 6.2 MB of stock at 7B) and one row of the
prompt pass. For long prompts create the client with `mask_admission="overcommit"`: a prompt then starts when the
masks of its first 256 tokens exist and takes the rest as the background process makes them, and it may be longer
than the mask stock holds. Measured for `qwen2.5-7b-instruct`, one run each, on a 32-vCPU client (c7i.8xlarge)
beside an L40S provider, mask stock started empty, 2026-12-03
(`benchmarks/results/long-context-20261203/README.md`):

| prompt tokens | first token after | answer tokens/s after the prompt |
|---|---|---|
| 3,999 | 124.5 s | 11.7 |
| 7,993 | 241.7 s | 8.8 |
| 15,833 | 652.0 s | 6.6 |

While a streaming request waits, `stream.progress` says where it is (`phase`, `prompt_rows`, `prompt_rows_done`).

**Follow-ups.** With prefix reuse, a request that starts with the exact tokens of an earlier request of the same
`user` (the next turn of a conversation, a regenerated answer, a shared system prompt) runs only its new tokens;
`usage.prompt_tokens_details.cached_tokens` says how many prompt tokens were reused, and answers are bit-identical
with reuse on or off. The earlier turns' state is kept in your process's memory only (115 KB per token at 7B, up
to `prefix_cache_mb`, wiped after `prefix_cache_ttl_s`). Reuse is off by default in the library; opt in per client
with `OpenAI(prefix_cache=True)`. A managed endpoint that serves PGW Chat has it on for its chat and its API alike
(one cache; `--prefix-cache off` turns it off). **What our service learns with reuse on:** that a request began
with the same tokens as an earlier request of your process (a continued conversation, or a new one with the same
beginning) and how many of its tokens were new; it can estimate the conversation's length from timing. Nothing
about the content. Without reuse it sees one full-length prompt pass per request instead. Details:
[Configuration](configuration.md).

**Limits and their errors.** Prompt and answer together must fit the model's context window (32,768 tokens for
`qwen2.5-7b-instruct`). A request is checked before anything of it is sent, and is never cut silently:

| request | result |
|---|---|
| messages as long as the window or longer | 400 `context_length_exceeded`: the message names the window and the size of your messages |
| messages + `max_tokens` beyond the window | 400 `context_length_exceeded`: names both sizes and the largest `max_tokens` that fits |
| messages + `max_completion_tokens` beyond the window | accepted; `max_completion_tokens` is an upper bound, and the answer ends at the window with `finish_reason = "length"` |
| more masks needed at once than the stock can ever hold (without `mask_admission="overcommit"`: prompt + `max_tokens`) | 400 `payload_too_large`: says what to change |
| masks not made yet | the request waits (`mask_wait_s`), then 503 `mask_exhausted` with the expected time |

The library raises these as `pgw.BadRequestError` (`.code`, `.status_code`, `.details`); an endpoint returns
them as `{"error": {"message", "type", "code"}}` with the HTTP status, for streaming requests too when the
request is refused before its first token.

## Next steps

* [Onboarding](onboarding.md): `pgw setup` and `pgw status`, the same-region requirement, the automatic mask rule.
* [Concepts](concepts.md): what is encrypted and how, what runs where, and why placement matters.
* [Configuration reference](configuration.md): client options, request parameters, environment variables.
* [Examples](../../examples/README.md): chat, streaming, async, and a FastAPI service.
* [Troubleshooting](troubleshooting.md) and the [security model](security.md).
