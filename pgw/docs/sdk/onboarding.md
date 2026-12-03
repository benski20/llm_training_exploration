# Onboarding: from sign-up to the first answer

PGW is encrypted inference: the server you set up here encrypts what it sends to our GPUs with one-time masks,
keeps the keys, and checks every result with a cryptographic integrity check
([Concepts](concepts.md), [Security model](security.md)).

You need a Linux server in the same cloud region as our GPUs, Python 3.11 to 3.13 and outbound HTTPS. No GPU on
your side.

Sign up with the link we send you and open the *Quickstart* page. It has two steps.

1. **Run this on your server**, in the region the page names:

   ```bash
   pip install pgw-sdk && pgw setup
   ```

   `pgw setup` asks `Paste your API key:` (the input is hidden). *Create API key* on the same page shows the key
   once. It then does everything else by itself.

2. **Use it.** Paste the three lines it prints into your application:

   ```python
   from pgw import OpenAI
   reply = OpenAI().chat.completions.create(model="qwen2.5-7b-instruct", messages=[{"role": "user", "content": "Say hello."}])
   print(reply.choices[0].message.content)
   ```

   Or keep your OpenAI code as it is: run `pgw sdk serve` and set `base_url="http://127.0.0.1:8000/v1"` in your
   OpenAI client (the command prints the address it listens on).

**No server yet?** Use the page's second tab, *I need a server* (below).

`pgw setup` checks the key with our service, checks the machine and the connection, downloads the model, makes
the first masks and tells you the speed to expect:

```text
Paste your API key:
Key accepted and saved for this user (/home/app/.local/state/pgw/api-key, readable by you only; 'pgw logout' removes it).
Machine: 32 CPUs, 64 GB memory.
Connection: 0.11 ms to the service, same data centre. The fastest settings are on.
Model: qwen2.5-7b-instruct downloaded and verified.
Masks: ready, enough for about 1 answer; more are made in the background.
Ready. Expect about 19 tokens per second.
```

If something is off it says so in one sentence with the fix. `pgw status` shows three lines at any time
(the numbers in both examples illustrate a 32-CPU server next to our GPUs at 7B):

```text
Speed: 13.9 tokens per second (last answer, 30 s ago).
Masks: enough for about 5 answers.
Everything is healthy.
```

**No server, or production on AWS?** Use the *I need a server* tab of the Quickstart page. One stack creates, in
your own AWS account, a server behind an OpenAI-compatible endpoint and keeps it healthy
([Managed endpoint](managed-endpoint.md) has the steps and the status of what has been launched).

- Where we have turned it on for your region: *Launch in AWS* opens the AWS form with everything filled in except
  your API key.
- Otherwise: the tab names the server to start, and the template is a download under *Details*.

**You choose** the region (the one your key belongs to) and, if you want one other than the default, the model
(`pgw setup --model NAME`). **Everything else is automatic**: how the masks are made and how many, the machine
settings for a fast connection, and scaling when demand grows.

---

Everything below is detail: read it when you want to know why, or when `pgw setup` asks you to fix something.

## What is automatic

| what | how it is decided | to change it |
|---|---|---|
| the mask method, workers, threads and stock | from the model's size, the machine and the measured connection ([the mask rule](#the-mask-rule)) | `mask_workers`, `mask_threads`, `mask_target_slots` |
| growing the mask supply under load | when answers wait for masks for 20 s ([below](#kept-healthy-while-it-runs)) | `PGW_MASK_AUTOSCALE=0` |
| when the mask factory works | where the CPU idle states are held (the same-zone profile): between requests at full rate, during a request only as much as the stock needs; elsewhere: whenever the stock is below its mark ([below](#the-mask-factory-yields-to-a-running-answer)) | `PGW_MASK_YIELD=1` or `0` |
| the machine settings of a same-data-centre connection | from the connection test ([below](#the-same-zone-server-profile)) | `PGW_PROFILE=off` |
| the provider's matching settings | set by our service at start, or by the root helper on its host when the service does not run as root ([Configuration](configuration.md#the-providers-side)) | nothing to do |

What still needs you: choosing the model, the region and the size; running the machine in our availability zone
(`pgw setup` tells you when it is not); and, when the process does not run as root, one command for the settings
only root may change: the CPUs kept awake, the network card's interrupt coalescing and socket busy polling
(`sudo pgw sdk hold-idle --install`, which `pgw setup` names when it matters; the launch template runs it for
you).

## The same-zone server profile

Measured with the client and our GPUs in one AWS availability zone (a 16-core, 32-vCPU client at 7B: 13.9
tokens/s), speed depends on a handful of machine settings. `pgw setup` chooses them from its connection test, and
the client applies them at every start with nothing for you to set:

| setting | value | why |
|---|---|---|
| mask factory threads | one per physical core, after 4 cores are kept free for decoding (3 from 8 cores, 2 from 4): 12 threads on 16 cores | with the factory on every CPU a token took 65 % longer |
| where they run | the factory's process is pinned to its own cores; under `pgw sdk serve` the serving process keeps to the others | the decode thread gets a core whose second hyperthread is idle |
| reply polling | `PGW_LANE_SPIN_AUTO_US=4000` (400 otherwise) | the client polls for each reply instead of sleeping; costs one busy core while an answer is generated |
| CPU idle states | held at 0 through `/dev/cpu_dma_latency` while the client runs | the round trip fell from about 0.45 ms to 0.10 ms |
| network card interrupt coalescing | off on the card that routes to our service (`ethtool -C <card> adaptive-rx off rx-usecs 0 tx-usecs 0`; AWS ENA cards default to adaptive, 20 and 64 us) | the card tells the CPU about a reply at once instead of waiting to batch packets (measurement below) |
| socket busy polling | `net.core.busy_read` and `net.core.busy_poll` set to 50 us (default 0) | a waiting socket polls the card for 50 us before it sleeps (measurement below) |

The profile applies when the round trip is at most 0.5 ms, the measured throughput (when our service offers the
test) is at least 1000 Mbit/s each way, and the machine has at least 8 CPUs. On a laptop or a slower connection
nothing changes: polling and awake CPUs would only cost power there. The thresholds and the split are pure
functions (`pgw.sdk.profile.choose_profile`, `thread_split`; `tests/sdk/test_profile.py`).

The last two rows were measured together, on both machines, at Qwen2.5-32B only (a c8i.8xlarge client and the
GPU instance in one AWS zone, ENA cards, on top of the idle-state hold): the connection's share of a token fell
from 63.8 to 51.5 ms, 6.61 to 7.04 tokens/s. A live check afterwards found that either one alone gives the whole
gain, so the client and our service are content with whichever of the two they are permitted to set; and that on
the card `adaptive-rx off` is the option that matters (with `adaptive-rx on` the static `rx-usecs` / `tx-usecs`
values do nothing, so they are left alone when a driver refuses `adaptive-rx off`). The best busy-poll value is
not measured, and neither setting has been measured at 7B. What they cost:

* Busy polling spends CPU time in the kernel while a socket waits for data, at most the configured microseconds
  (50) per wait. It is a machine-wide setting: other programs' blocking reads on this machine poll too.
* With interrupt coalescing off the card interrupts once per packet instead of once per batch, so the interrupt
  rate and the CPU time spent on it rise under bulk traffic (large downloads or uploads through that card).

Both are therefore set on the same-zone profile only, never on a laptop or a slower connection. The card is the
one the kernel routes to the service's address through; for a bond, a VLAN or a bridge it is each card underneath.
A card or driver that offers no such setting, or refuses one option, is skipped and the others are still set;
without the `ethtool` program the card is left alone and `pgw setup --verbose` says so. No request ever fails
because of these settings.

Holding the idle states needs root; the two network settings need root or the `CAP_NET_ADMIN` capability. A
client that has the rights sets them itself at start. One that has not reports it once, with the fix:
`sudo pgw sdk hold-idle --install` installs one small root service that does all three for every process of the
machine (it names the card with `--device` when the service is not reached through the default route; `pgw setup
--verbose` prints the exact command). In a container, run it privileged or run the helper on the host. Machines
that expose no deep idle state need nothing for that part.

### Who owns the network settings, and the way back

The two network settings are machine-wide, so the machine is never left changed without an owner and a way
back:

* The values found before the first change are recorded in `/run/pgw/net-tune.json`, together with the pgw
  processes that want the settings kept (the *holders*: each client that set them or found them set by pgw, the
  helper, a provider that runs as root).
* A process takes itself off that list when it ends, at a clean exit and on SIGTERM, and **the last holder puts
  the recorded values back**, exactly (on an AWS ENA card: `adaptive-rx on`, `rx-usecs 20`, `tx-usecs 64`,
  `net.core.busy_read 0`, `net.core.busy_poll 0`). While another client or the helper still runs, nothing is
  touched: clients that start and stop next to each other or next to the helper never flap the card, and a
  client never undoes what the helper holds. A holder whose process has ended is ignored.
* Values that were already as wanted before pgw ran (set by you or by the machine image) are not recorded and
  are never changed back. A value somebody changed after pgw set it is left as found. Nothing is changed when
  the record cannot be written.
* A process that is killed (SIGKILL) cannot clean up. Its record stays; the next pgw process that starts adopts
  it and restores at its own exit, and `sudo pgw sdk net-restore` puts the recorded values back at once,
  whoever holds them. `sudo pgw sdk hold-idle --uninstall` removes the helper and restores when no client still
  holds them (it says who does). A reboot returns to the defaults.
* A client with the rights that starts with `PGW_PROFILE=off` restores too, unless a process still holds them.

Why restore at exit rather than leave them set: the settings cost interrupts and kernel CPU time for every
program of the machine, and a customer's machine is not ours to leave changed. The price is two `ethtool`
calls per client start and stop when one short-lived root client runs after another with no helper; a machine
that runs many of those should install the helper, which keeps them set between clients.

`pgw status --verbose` and `pgw setup --verbose` say whether the settings are in effect now and who holds them:

```text
network settings: applied (interrupt coalescing off, busy polling) by pgw, held by helper (pid 812), client (pid 4410); previous values in /run/pgw/net-tune.json, put back when the last of them stops, or now with 'sudo pgw sdk net-restore'
```

or `applied (...), not by pgw (no record ...)` when you or the image set them, or `not applied on this machine`.

Every setting stays yours to override: `PGW_PROFILE=off` (never apply) or `same-zone` (always), `PGW_MASK_THREADS`,
`PGW_LANE_SPIN_AUTO_US`, `PGW_IDLE_HOLD=0`, `PGW_NIC_COALESCE=0` (leave the network card alone),
`PGW_BUSY_POLL=0` (leave busy polling alone), `PGW_BUSY_POLL_US` (its microseconds), `PGW_PIN=0` (no pinning) or `PGW_PIN=1` (also keep your own process
on the decode cores). `pgw status --verbose` shows what was applied. None of this changes what is sent or
computed.

`pgw sdk serve --model MODEL` runs the client behind an OpenAI-compatible HTTP port (`/v1/chat/completions`,
streaming included) for applications that are not Python or run on other machines; it listens on localhost unless
you pass `--host`, and the launch template runs it as a service.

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
11 ms at 7B), so on a link of a few milliseconds it prints less than the table.

In the same data centre, where the same-zone profile applies, the figure comes from what was measured on AWS
instead of the network model (per 7B token: our GPU 8.5 ms, the network and the connection 22 to 26 ms over 113
round trips, your server 18 ms), and `pgw setup` measures the round trip a second time with the CPUs kept awake,
as the client keeps them while it runs: a 32-CPU server in our zone prints about 18 to 20 tokens/s and measured
17 to 19 through `pgw sdk serve` and PGW Chat on 2026-12-01. (Before this second measurement the same machine
printed 10.6.) When the CPUs cannot be kept awake (not root and no `pgw sdk hold-idle` helper) the first round
trip stands and the figure is lower, as the answers then are.

## What `pgw setup` does

It is safe to run again (each step picks up what exists) and never prints the key. By default it prints the few
lines shown at the top and short progress lines; `pgw setup --verbose` prints one line per step, four checks and
the library's log lines.

**The key.** `pgw setup` takes it from `PGW_API_KEY`, else from `--api-key-file`, else from the key an earlier
run stored, else it asks for it (hidden input; without a terminal it stops with one line that names
`PGW_API_KEY`). A key typed at the prompt is checked with our service first and then stored for your user in
`~/.local/state/pgw/api-key` (the state directory: `PGW_STATE_DIR`), mode 0600 in a 0700 directory, so that
`OpenAI()`, `pgw sdk serve` and the other commands find it without an `export`. `pgw logout` removes it. With a
secret manager, give your process `PGW_API_KEY` instead: it takes precedence, and a key that comes from the
environment or a file is never written to disk by `pgw setup` ([Security](security.md#where-the-api-key-is-kept)).

**The model.** Without `--model`, `pgw setup` sets up the default model of your key, the one the Quickstart page
shows: `qwen2.5-7b-instruct` when our service serves it to you, else the first served model that is not a
variant. `pgw setup --model NAME` sets up another.

**The install.** Copy the line as the Quickstart page shows it. `pgw-sdk` was not on the public Python package
index when this was written (2026-12-01): until it is, the page's line names the address of the release file
instead (`pip install https://releases.example.com/pgw_sdk-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl && pgw setup`, still one line; *Details* shows the file's
SHA-256), and plain `pip install pgw-sdk` finds nothing. Either way the install works everywhere. On Linux x86_64 it brings PyTorch's default build,
which includes several GB of CUDA libraries that PGW never uses; the smaller install (about 1.3 GB in all) is
`pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu`
([Quickstart](quickstart.md#a-smaller-install)). Where `pip` refuses to install into the system Python, create a
virtual environment first (`python3 -m venv .venv && . .venv/bin/activate`).

| step | what | time at 7B |
|---|---|---|
| 1 | checks the machine: CPUs and their fastest int8 instructions (AMX, AVX-512 VNNI, AVX-VNNI, AVX2), memory, free disk | instant |
| 2 | measures the link to the service your key names: round-trip time from 10 TCP handshakes, throughput from a probe of at most 2 s and 144 MB of zeros. If the service's probe is off, it measures the round-trip time only and says so | 2-4 s |
| 3 | downloads the model's public data and verifies it against the fingerprint the library pins | minutes (about 11 GB; 13 GB for `qwen2.5-7b-instruct-fast`) |
| 4 | chooses the mask method and sizes it (the rule below) and saves the plan | instant |
| 5 | starts the mask factory and fills a first stock: the masks of one typical request | under a minute (`qwen2.5-7b-instruct-fast`: its one-time setup first, see above) |
| 6 | prints the sustained tokens/s to expect on this machine and link, and the code to copy | instant |

`pgw setup --verbose` on a 4-vCPU test machine against a local test service with a tiny test model (the numbers
of a real model are in the table above):

```text
[1/6] machine: 4 CPU(s), AMX, 15.7 GiB memory, 6.1 GiB free disk at /home/app/.cache/pgw
[2/6] link to 127.0.0.1:41167: round trip 0.03 ms, download 5762 Mbit/s, upload 9302 Mbit/s
      placement: round trip 0.03 ms: same data centre as the service
[3/6] model qwen2.5-0.5b-instruct: public data verified (fingerprint 33f68b8184cb, 0.3 MB on disk, 2 layers, 0.1 MB of int8 weights)
[4/6] masks: plain (made on this machine), 1 worker(s) x 3 thread(s), stock target 16384 slots (84.1 MB; the largest stock, 16384 slots); local masks cover the demand (1830788 of 772 slots/s needed)
      cpu: AMX, 4 CPU(s): local masks 1830788 slots/s; needed 772 now, 2991 with speculation: ok
      idle states: CPU idle states: can be held at 0 (/dev/cpu_dma_latency is writable)
      interrupt coalescing: not changed (set on the same-zone server profile only)
      busy polling: not changed (set on the same-zone server profile only)
      profile: standard (4 CPU(s) is fewer than the 8 the same-zone settings need; the same-zone settings would only cost CPU here)
[5/6] initial stock: 992 mask slots ready (2 s)
[6/6] expected: about 617 tokens/s sustained per answer, limited by the link (modelled, not measured: link 617 tokens/s; masks 1830788 slots/s for 772 needed)
```

The six checks, each one line with the exact fix when something is off:

| check | what it says |
|---|---|
| `placement` | the measured round trip, and plainly when the machine is not in our availability zone (above 1 ms). On AWS it adds the machine's zone ID; compare zone IDs such as `use1-az4`, not zone names, which differ per account |
| `cpu` | the int8 instructions, the cores, what the masks need now and with speculation (about 50 slots/s at 7B), and the machine to use when it is short: one with AMX (AWS c7i or newer) and the CPU count it names |
| `idle states` | whether the CPUs can be kept out of their deep idle states, and the command when not |
| `interrupt coalescing` | on a same-zone link: whether the network card that routes to the service has it off or the client can turn it off, else its current values and the command |
| `busy polling` | on a same-zone link: whether sockets busy-poll or the client can set it, else the current values and the command |
| `network settings` | on a same-zone link: whether the two are in effect now, which pgw processes hold them, and the command that puts the previous values back ([above](#who-owns-the-network-settings-and-the-way-back)) |
| `profile` | the performance profile chosen for this connection and what it sets |

On a same-zone link the two network lines read, with the rights (root or `CAP_NET_ADMIN`):

```text
      interrupt coalescing: can be turned off on ens5 (the client does it at start)
      busy polling: can be set to 50 us (the client does it at start)
```

and without them (once the helper runs they read `off on ens5` and `sockets poll up to 50 us before they sleep`):

```text
      interrupt coalescing: on, each message waits for the card's timer (ens5: adaptive-rx on, rx-usecs 20, tx-usecs 64; changing it needs root or CAP_NET_ADMIN). Fix: run 'sudo pgw sdk hold-idle --install' once
      busy polling: off (net.core.busy_read 0, busy_poll 0; changing it needs root or CAP_NET_ADMIN). Fix: run 'sudo pgw sdk hold-idle --install' once
```

On a same-zone link with the measured 32-vCPU client the profile line reads:

```text
      profile: same-zone server (round trip 0.12 ms, 32 CPUs): mask factory 12 thread(s) on CPUs 0-11,16-27, decoding on CPUs 12-15,28-31; reply polling up to 4000 us; applied by the client at start (PGW_PROFILE=off turns it off)
```

The link test sends zeros only. Nothing in the setup sends masks, keys or plaintext to our service.

Options: `--verbose` shows the lines above. `--streams N` sizes the mask supply for N answers at once (default 1). `--provider-masks` allows the
provider-assisted method (below). `--stock-slots 0` skips step 5. `--json` prints the result for scripts.

## The mask rule

Every token position needs one mask slot, made on your CPUs ahead of time. The setup takes the model's size from
the downloaded model itself (its layers and matrix sizes), so a 32B model gets 32B numbers. The rule
(`pgw.sdk.sizing.plan_masks`, tested in `tests/sdk/test_sizing.py`):

1. **Demand** in slots/s: answers at once x mask rows per pass (1; `spec_rows` with speculation) x passes/s the
   link allows x 1.25. The 1.25 covers prompts.
2. **CPU budget**: every CPU but one for the mask factory, but two from 8 CPUs. It runs at the lowest priority.
   Under the [same-zone server profile](#the-same-zone-server-profile): one thread per physical core that is not
   kept for decoding.
3. **Local supply** (`plain` masks): one process with a thread per budgeted core. One thread makes the rate of
   the table; t threads make 1 / (0.23 + 0.77 / t) times that (threads share a serial part: 3.4 times at 12
   threads). The table's 7B value was measured on a 4-core AMX machine (one process, one thread); the others
   are scaled from it (estimates). On a 32-vCPU AMX client at 7B, one process with 12 threads made 62 slots/s
   while a request waited and 35 slots/s refilling afterwards (measured, one run; the rule expects 84).
   `PGW_MASK_PER_CORE=1` runs a single-thread process per core instead ([Configuration](configuration.md));
   it is off by default because it slowed the requests themselves there.

| CPU | slots/s of one thread at 7B | at 32B (32.0 GB, scaled: estimate) |
|---|---|---|
| AMX | 24.7 | 6.4 |
| AVX-512 VNNI | 19.0 | 4.9 |
| AVX-VNNI | 10.8 | 2.8 |
| AVX2 | 9.5 | 2.4 |
| none of these | 2.8 | 0.7 |

   Where `pgw setup` could measure the write rate of the disk under the mask stock, the factory makes masks no
   faster than 90 % of it (`PGW_MASK_STORE_MBPS` sets it by hand; `0`: no limit).

4. **Provider-assisted supply** (`pks-v3`: our GPUs compute on encrypted mask seeds; your machine does less
   work but moves more bytes). It is the smaller of two bounds. CPU: 35 ms of one core per slot at 7B, 112 ms at
   32B (measured). Link: 12.9 MB per slot at 7B (6.6 up, 6.3 down; measured), about 40 MB at 32B (scaled:
   estimate), on at most half of the measured throughput.
5. **Choice**: `plain` when it covers the demand. Otherwise `pks-v3`, but only when you allowed it
   (`--provider-masks` or `PGW_MASK_ASSIST=auto`), the throughput was measured, and it gives at least 1.5 times
   the local supply. Otherwise `plain`, with a warning that names the fix. When the setup chooses `pks-v3` it
   prints the one line to add to your environment (`PGW_MASK_SCHEME=pks-v3`).
6. **Workers**: `plain` runs one worker per 16 threads (with `PGW_MASK_PER_CORE=1`, a single-thread worker per
   core that memory and the disk carry). `pks-v3` runs one single-threaded worker per budgeted CPU.
7. **Stock**: the target is the larger of four typical requests per answer at once (a typical request is 256
   prompt + 256 answer tokens) and two minutes of demand. It is capped at 16384 slots and at half of the free
   disk (6.2 MB per slot at 7B, 19.2 MB at 32B).
8. **The stock must fit the memory.** Masks are written once and read once, so the operating system keeps the
   stock in its file cache when it can and pushes other files out when it cannot. The model's files, 4 GB for
   the client and the stock together stay under 85 % of the machine's memory; the target is lowered to that,
   but never under one typical request. Measured on AWS (2026-12-01, a 61 GB client with 33 GB of 32B model
   files): four typical requests are 2112 slots, 40 GB; with that stock the model's files were pushed out of
   the cache, IO pressure rose to 15-29 % and the chat fell from 6.75 to 4.66 tokens/s. The rule now gives that
   machine 829 slots (15.9 GB). How much of a stock is really held in memory is not measured; all of it is
   counted. `pgw setup --verbose` (step 4) and `pgw status --verbose` (the `plan` line) show the size and what
   set it, for example `stock target 829 slots (15.93 GB; limited by memory: 61 GB RAM, 33 GB model)`.

The client applies the same memory and disk limit at every start, whatever chose the target (the saved setup or
the `mask_store_gb` budget), and logs the size and the reason once (`mask stock target: ...`). A budget you ask
for later (`PGW_MASK_STORE_GB`, or a `mask_store_gb` other than the default) wins over a larger size a setup
saved; a larger one does not grow it (run `pgw setup` again for that). `mask_target_slots` is yours alone: it is
used as given. A stock already on disk that is larger than a new, smaller target is not deleted: it is used up
and not refilled above the target.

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
last minute. `client.status()["models"][model]["mask_supply"]` and `pgw status --verbose` show the same numbers:

```text
masks: 1460 of 2541 slots in stock; method plain, 1 worker(s) x 3 thread(s); making 22.8 slots/s, demand 19.5 slots/s (last minute)
plan (pgw setup): plain, 1 x 3, target 2541 slots; about 16.9 tokens/s expected, supply 23.4 of 21.2 slots/s needed
```

When requests wait for masks, or demand exceeds production while the stock is under a quarter of its target,
for 20 seconds:

1. the client gives the mask factory every physical core of the machine (under the same-zone server profile:
   every one of the factory's own cores, never the decode cores; it keeps the number of processes and never
   adds a second thread on a core that already runs one) and writes one log line
   (`mask demand (15.0 slots/s) exceeds supply (9.0 slots/s): mask factory scaled, 1 x 3 -> 1 x 4 ...`);
2. if that is not enough and you set `PGW_MASK_ASSIST=auto`, and `pgw setup` measured a link fast enough, it
   switches the factory to `pks-v3`;
3. if the machine has nothing more to give, it logs one warning, and `pgw status --verbose` shows it with the
   fix (`pgw status` says in one line that answers wait for masks):

```text
WARNING: mask demand (15.0 slots/s) exceeds supply (9.0 slots/s): answers slow down to the masks' rate. Fix: run on a machine with about 8 CPUs; or run extra mask workers beside the application: pgw maskbox serve --api-key-file KEYFILE (docs/sdk/mask-box.md); or allow provider-assisted masks on a fast link: PGW_MASK_ASSIST=auto
```

A scaling step restarts the mask factory, which costs its start (the check of the model files, the int8 LM
head: about 1 s at 7B and 2 s at 32B on 4 cores) and would lose the segment it is making. So the scaler
restarts it only for a plan that gives it more threads than it has (never for the plan it already runs), waits
for the segment in progress to be committed first (at most 3 minutes), and takes at most 3 steps in the life of
the client.

Every integrity check stays as it is: scaling only changes how many processes and threads make masks.
`PGW_MASK_AUTOSCALE=0` turns the scaler off. `mask_workers`, `mask_threads` and `mask_target_slots`
([configuration](configuration.md#mask-generation-on-your-machine)) override the saved plan.

## The mask factory yields to a running answer

Making masks and decoding an answer use the same memory, so a mask factory that produces while an answer is
decoding can slow the answer. One answer uses one mask slot per token, and the factory makes several times that,
so it does not have to work at the same time as the answer.

**It is automatic, and on only where it helps.** Measured on 2026-12-01 with a c7i.8xlarge client (32 CPUs)
beside an L40S in our zone, speculation off, the factory producing throughout, answers identical in every run:

| model, machine settings | factory not yielding | factory yielding |
|---|---|---|
| Qwen2.5-14B, CPU idle states held (same-zone profile) | 14.08 tokens/s | 14.62 tokens/s |
| Qwen2.5-32B, CPU idle states held | 7.66 tokens/s | 7.67 tokens/s |
| Qwen2.5-14B, CPU idle states not held | 13.37 tokens/s | 10.44 tokens/s |

Where nothing holds the CPU idle states, a paused factory leaves the machine quiet, its cores go to sleep, and
every reply from the provider has to wake one: the answer gets slower, not faster. So the factory yields only
while the idle states are held for the client process: by the [same-zone server
profile](#the-same-zone-server-profile), by the `sudo pgw sdk hold-idle --install` helper, or on a machine that
has no deep idle states. The client looks again every 5 seconds, so a hold that appears or goes away is
followed. `PGW_MASK_YIELD=1` forces it on, `PGW_MASK_YIELD=0` turns it off.

While a request is decoding, the client looks at the stock twice a second and tells the factory one of three
things:

| the stock | the factory |
|---|---|
| covers what the running answers take in the next seconds, and the next request | pauses (inside the segment it is making, within about 20 ms), until the request ends |
| covers the running answers but not the next request too (a long answer, several answers at once, speculation, a small stock) | keeps producing on fewer threads, at a rate just above what the answers take |
| is below what the running answers take before a new segment can be ready, or a request waits for masks, or the answers take about as much as the factory can make | runs at full rate, as if the feature were off |

When the last request ends the factory is back at full rate at once and fills the stock in the gap. "The next
request" is the largest request of the last ten minutes (its prompt plus `max_tokens`);
`PGW_MASK_YIELD_RESERVE_SLOTS` sets it by hand. A client that stops for any reason stops being obeyed after 3
seconds, so the factory can never be left paused.

The masks, their order in a segment, the checks of every mask and the one-time use of every slot are the same:
a paused segment is the same segment, finished later. Only when the work happens changes.

`pgw status --verbose` and `status()["models"][model]["mask_yield"]` show what it did:

```text
request-aware production: on (automatic: CPU idle states: held at 0 while this process runs; now: idle); the factory was paused 41.2 s and slowed 3.0 s for requests and made 12 slots while they ran; lowest stock during a request 388 slots
```

or, where it stays off:

```text
request-aware production: off: CPU idle states are not held on this machine (the mask factory also produces while a request decodes: pausing it would let the cores sleep between replies. 'sudo pgw sdk hold-idle --install' holds them; PGW_MASK_YIELD=1 forces it on)
```

A larger stock (`mask_store_gb`, `mask_target_slots`) lets the factory pause
through more of every answer: with a stock of at least twice a request's prompt plus `max_tokens` it pauses for
the whole of a typical answer.

## More throughput: mask workers in a container

For many answers at once, run the mask workers as their own container beside the application, on the same host
or another one in your network: the [mask box](mask-box.md#beside-the-application-on-a-server). The application
then makes no masks and pulls them from the box.

## Checking a deployment end to end

`deploy/runpod/onboarding_check.py` runs this whole page against a real deployment and records pass or fail per
step: sign-up in a headless browser, the key, the quickstart's three commands, `pgw setup`, a chat call through
the SDK, and `pgw status`. The link and the key come from files and are never printed.
`tests/sdk/test_onboarding_e2e.py` runs the same script against a local test service.
