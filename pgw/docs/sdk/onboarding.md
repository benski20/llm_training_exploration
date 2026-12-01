# Onboarding: from sign-up to the first answer

The shortest path. You need a Linux server **in the same cloud region as our GPUs**, Python 3.11 to 3.13 and
outbound HTTPS. No GPU on your side.

## The path

1. **Sign up.** Open the sign-up link we send you, name your organisation, and save the access token the page
   shows once.
2. **Choose a model, check the region, create a key.** On the *Quickstart* page of the platform, pick the model.
   The page shows the region your key belongs to. *Create an API key* shows the key once.
3. **Run three commands** on your server:

```bash
pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu
export PGW_API_KEY='pgw_live_...'
pgw setup --model qwen2.5-7b-instruct
```

4. **Paste the code** that `pgw setup` prints into your application. It is the OpenAI client with one import
   changed:

```python
from pgw import OpenAI

client = OpenAI()  # reads PGW_API_KEY
resp = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Say hello in one short sentence."}],
    max_tokens=64,
)
print(resp.choices[0].message.content)
```

There is nothing else to configure. `pgw status` shows the mask supply at any time.

`qwen2.5-7b-instruct` is the model to start with: on a server in our region it works out of the box (the standard
schedule, masks made on your machine). Measured on 2026-12-01 on a 16-vCPU server in our data center: 904 mask
slots in stock 2.3 minutes after a cold start, the download included. Without `--model`, `pgw setup` takes the
only model your key serves, and never a faster variant next to its base model.

### Opt-in: `qwen2.5-7b-instruct-fast`

The variant `qwen2.5-7b-instruct-fast` needs about half the round trips per token and gives slightly different
answers ([Supported models](models.md#model-variants-faster-slightly-different-answers)). It is an opt-in because
its first use is long: on 2026-12-01 a 16-vCPU server in our data center was **not ready after 33 minutes**. With
the changes made since, the parts we have measured add up to about 8 minutes (download 2, tables 3, one-time mask
setup 3 on 4 AMX cores) plus the first encrypted masks, which we have not measured; the whole has not been timed
against a live service yet ([details](models.md#first-use-setup-of-a-variant)). To use it, run
`pgw setup --model qwen2.5-7b-instruct-fast` and call `model="qwen2.5-7b-instruct-fast"`. `pgw setup` prints the
first-use time of the model it sets up before the long steps start; requests for `qwen2.5-7b-instruct` are answered
while the variant sets up.

## Same region: required

Every generated token is a chain of about a hundred round trips to our GPUs (113 at 7B, 257 at 32B), so the
round-trip time decides the speed. Modelled decode speed of one answer at 7B without speculation, mask stock
filled (from [WAN](wan.md#location-who-can-get-20-toks); estimates of the network model, not measurements):

| where your server runs | round trip | tokens/s at 7B |
|---|---|---|
| same data centre as our GPUs (25 Gbit/s) | 0.2 ms | 20.7 |
| same city, 10 Gbit/s fibre | 1.5 ms | 5.0 |
| same city, 1 Gbit/s fibre | 2 ms | 3.1 |
| another region, about 1000 km away | 18 ms | 0.5 |

Your users can be anywhere. Only the process that imports `pgw` must be next to the GPUs. `pgw setup` measures
your link and prints the speed to expect on it. That figure also counts your server's own work per token (about
11 ms at 7B), so in the same data centre it prints about 17 tokens/s where the table says 20.7.

## What `pgw setup` does

It prints one line per step, is safe to run again (each step picks up what exists), and never prints the key.
The key comes from `PGW_API_KEY`, from `--api-key-file`, or from a hidden prompt. After the link test it prints one
line with the first-use setup time of the chosen model, from our measurements (`pgw.sdk.firstuse`).

| step | what | time at 7B |
|---|---|---|
| 1 | checks the machine: CPUs and their fastest int8 instructions (AMX, AVX-512 VNNI, AVX-VNNI, AVX2), memory, free disk | instant |
| 2 | measures the link to the service your key names: round-trip time from 10 TCP handshakes, throughput from a probe of at most 2 s and 144 MB of zeros. If the service's probe is off, it measures the round-trip time only and says so | 2-4 s |
| 3 | downloads the model's public data and verifies it against the fingerprint the library pins | minutes (about 11 GB; 13 GB for `qwen2.5-7b-instruct-fast`) |
| 4 | chooses the mask method and sizes it (the rule below) and saves the plan | instant |
| 5 | starts the mask factory and fills a first stock: the masks of one typical request | under a minute (`qwen2.5-7b-instruct-fast`: its one-time setup first, see above) |
| 6 | prints the sustained tokens/s to expect on this machine and link, and the code to copy | instant |

Output on a 4-vCPU test machine against a local test service with a tiny test model (the numbers of a real
model are in the table above):

```text
[1/6] machine: 4 CPU(s), AMX, 15.7 GiB memory, 6.1 GiB free disk at /home/app/.cache/pgw
[2/6] link to 127.0.0.1:41167: round trip 0.03 ms, download 5762 Mbit/s, upload 9302 Mbit/s
      qwen2.5-0.5b-instruct: first use: not measured for this model (a download of its public data, then masks made on this machine; smaller models are faster than the 7B's 2 to 3 minutes)
[3/6] model qwen2.5-0.5b-instruct: public data verified (fingerprint 33f68b8184cb, 0.3 MB on disk, 2 layers, 0.1 MB of int8 weights)
[4/6] masks: plain (made on this machine), 1 worker(s) x 3 thread(s), stock target 16384 slots; local masks cover the demand (1830788 of 772 slots/s needed)
[5/6] initial stock: 992 mask slots ready (2 s)
[6/6] expected: about 617 tokens/s sustained per answer, limited by the link (modelled, not measured: link 617 tokens/s; masks 1830788 slots/s for 772 needed)
```

The link test sends zeros only. Nothing in the setup sends masks, keys or plaintext to our service.

Options: `--streams N` sizes the mask supply for N answers at once (default 1). `--provider-masks` allows the
provider-assisted method (below). `--stock-slots 0` skips step 5. `--json` prints the result for scripts.

## The mask rule

Every token position needs one mask slot, made on your CPUs ahead of time. The setup takes the model's size from
the downloaded model itself (its layers and matrix sizes), so a 32B model gets 32B numbers. The rule
(`pgw.sdk.sizing.plan_masks`, tested in `tests/sdk/test_sizing.py`):

1. **Demand** in slots/s: answers at once x mask rows per pass (1; `spec_rows` with speculation) x passes/s the
   link allows x 1.25. The 1.25 covers prompts.
2. **CPU budget**: every CPU but one for the mask factory, but two from 8 CPUs. It runs at the lowest priority.
3. **Local supply** (`plain` masks): threads x the rate per thread, scaled by the model's int8 weights. Measured
   at 7B (7.1 GB of weights) on 4 threads:

| CPU | slots/s per thread at 7B | at 32B (32.0 GB, scaled: estimate) |
|---|---|---|
| AMX | 7.8 | 1.7 |
| AVX-512 VNNI | 6.0 | 1.3 |
| AVX-VNNI | 4.6 | 1.0 |
| AVX2 | 4.0 | 0.9 |
| none of these | 0.9 | 0.2 |

4. **Provider-assisted supply** (`pks-v3`: our GPUs compute on encrypted mask seeds; your machine does less
   work but moves more bytes). It is the smaller of two bounds. CPU: 35 ms of one core per slot at 7B, 112 ms at
   32B (measured). Link: 12.9 MB per slot at 7B (6.6 up, 6.3 down; measured), about 40 MB at 32B (scaled:
   estimate), on at most half of the measured throughput.
5. **Choice**: `plain` when it covers the demand. Otherwise `pks-v3`, but only when you allowed it
   (`--provider-masks` or `PGW_MASK_ASSIST=auto`), the throughput was measured, and it gives at least 1.5 times
   the local supply. Otherwise `plain`, with a warning that names the fix. When the setup chooses `pks-v3` it
   prints the one line to add to your environment (`PGW_MASK_SCHEME=pks-v3`).
6. **Workers**: `plain` runs one worker per 16 threads. `pks-v3` runs one single-threaded worker per budgeted CPU.
7. **Stock**: the target is the larger of four typical requests per answer at once (a typical request is 256
   prompt + 256 answer tokens) and two minutes of demand. It is capped at 16384 slots and at half of the free
   disk (6.2 MB per slot at 7B, 19.2 MB at 32B).

Examples in the same data centre (0.2 ms, 25 Gbit/s), one answer at a time, no speculation; estimates of the
rule:

| machine | model | link allows | masks needed | local supply | result |
|---|---|---|---|---|---|
| 4 vCPUs, AMX | 7B | 16.9 tokens/s | 21.2 slots/s | 23.4 slots/s | `plain`, 1 worker x 3 threads, 16.9 tokens/s |
| 4 vCPUs, AVX2 | 7B | 16.9 tokens/s | 21.2 slots/s | 12.0 slots/s | `plain` with a warning: 9.6 tokens/s. With `--provider-masks`: `pks-v3`, 3 workers, 85.7 slots/s |
| 16 vCPUs, AMX | 32B | 6.3 tokens/s | 7.9 slots/s | 24.1 slots/s | `plain`, 1 worker x 14 threads, 6.3 tokens/s |

With speculation the demand grows with `spec_rows`. At 7B with `speculation="draft"` and `spec_rows=4` the rule
needs about 50 slots/s. The 6 factory threads of an 8-vCPU AMX machine make 46.8: plan 10 vCPUs or more.

`pks-v3` is opt-in because it is pending external review ([security](security.md)). With it our service still
never receives a mask: it computes on ciphertexts and your machine checks every result.

## Kept healthy while it runs

The client watches its own mask supply every 5 seconds: the stock, the production rate and the demand over the
last minute. `client.status()["models"][model]["mask_supply"]` and `pgw status` show the same numbers:

```text
masks: 1460 of 2541 slots in stock; method plain, 1 worker(s) x 3 thread(s); making 22.8 slots/s, demand 19.5 slots/s (last minute)
plan (pgw setup): plain, 1 x 3, target 2541 slots; about 16.9 tokens/s expected, supply 23.4 of 21.2 slots/s needed
```

When requests wait for masks, or demand exceeds production while the stock is under a quarter of its target,
for 20 seconds:

1. the client gives the mask factory every CPU of the machine and writes one log line
   (`mask demand (15.0 slots/s) exceeds supply (9.0 slots/s): mask factory scaled, 1 x 3 -> 1 x 4 ...`);
2. if that is not enough and you set `PGW_MASK_ASSIST=auto`, and `pgw setup` measured a link fast enough, it
   switches the factory to `pks-v3`;
3. if the machine has nothing more to give, it logs one warning, and `pgw status` shows it with the fix:

```text
WARNING: mask demand (15.0 slots/s) exceeds supply (9.0 slots/s): answers slow down to the masks' rate. Fix: run on a machine with about 8 CPUs; or run extra mask workers beside the application: pgw maskbox serve --api-key-file KEYFILE (docs/sdk/mask-box.md); or allow provider-assisted masks on a fast link: PGW_MASK_ASSIST=auto
```

Every integrity check stays as it is: scaling only changes how many processes and threads make masks.
`PGW_MASK_AUTOSCALE=0` turns the scaler off. `mask_workers`, `mask_threads` and `mask_target_slots`
([configuration](configuration.md#mask-generation-on-your-machine)) override the saved plan.

## More throughput: mask workers in a container

For many answers at once, run the mask workers as their own container beside the application, on the same host
or another one in your network: the [mask box](mask-box.md#beside-the-application-on-a-server). The application
then makes no masks and pulls them from the box.

## Checking a deployment end to end

`deploy/runpod/onboarding_check.py` runs this whole page against a real deployment and records pass or fail per
step: sign-up in a headless browser, the key, the quickstart's three commands, `pgw setup`, a chat call through
the SDK, and `pgw status`. The link and the key come from files and are never printed.
`tests/sdk/test_onboarding_e2e.py` runs the same script against a local test service.
