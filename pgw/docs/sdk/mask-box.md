# Customer mask box

A **mask box** is one machine your organisation owns, on premises or in your own cloud account, that makes the
one-time masks for all your laptops. **It needs CPUs, not a GPU.** The laptops then make no masks at all: no
background mask factory and no CPU spent on it. Everything else stays where it was. The client library runs on the
laptop, prompts and answers exist in plaintext only there, and the laptop still checks every result from our GPUs.

## Why

Every token position (prompt tokens included) needs one mask slot. Without a box, each laptop makes its own masks
in a low-priority background process: on the standard schedule by default entirely on the laptop (`plain`: about 30
slots/s at 7B on 4 vCPUs with AMX, 3.6 with AVX2 only), on the fused schedule (`qwen2.5-7b-instruct-fast`, an
opt-in variant) with the heavy products done by our GPUs on encrypted data (pks-v3), whose laptop share still costs
3-4x the 35-46 ms of CPU per slot of the standard schedule, plus about 13 MB of network per K32 product. A 4-vCPU laptop cannot keep up with a busy user.
Masks do not depend on prompts, so one machine can make them ahead of time for everyone, and its CPUs are shared
by all laptops (most of which are idle most of the time).

## Mask sources

| `--source` | how | the box needs | what our service sees |
|---|---|---|---|
| `encrypted` (default) | exactly the laptops' own factory: pks-v3, the heavy products on our GPUs on ciphertexts (`/pgw/v1/maskgen`), with the one-time hint built on the box (`--hint auto`; on the fused schedule only when the box's CPU has an exact int8 GEMM, AMX or AVX-512 VNNI, else taken from our verified `H`; [first start](#first-start)) | CPUs (sizing below), your organisation's SDK key, disk for the public pack and the hint | ciphertexts only, as for laptops today |
| `plain` (opt-in) | `W8 r mod 2^K` in plaintext from the public int8 weights on the box's own GPU (`--device cuda`; the GPU mask service's arithmetic, bit-exact start-up check first). `--device cpu --allow-cpu` runs it on CPUs for small models | a GPU (L4 / A10G class), the public pack (`--pack` / `--model` / `--variant`) | nothing at all |

## Set it up

Administrator, once, on the box (sizing [below](#sizing)):

```bash
PGW_API_KEY=pgw_live_... pgw maskbox serve --state /var/lib/pgw/maskbox --listen 0.0.0.0:8470
pgw maskbox pairing-code --state /var/lib/pgw/maskbox --max-uses 50 --expires-in 7d
```

The box enrolls with our service as one more installation of your SDK key (its own client certificate, renewed
automatically) and provisions each model when the first laptop asks for it: the same verified, pinned artifacts
as a laptop. `pgw maskbox pairing-code` prints one line, for example
`pgwmb1:maskbox.corp.example.com:8470:3f9c...:Jx2...`. Send it to your users. With a GPU:
`pgw maskbox serve --source plain --model qwen2.5-7b-instruct --device cuda` (no SDK key needed; `--pack DIR`
serves a pack you already have, `--variant DIR` adds a model variant directory).

User, once per laptop:

```bash
pgw sdk join-mask-box 'pgwmb1:maskbox.corp.example.com:8470:3f9c...:Jx2...'
```

After that, `pgw chat` and every `OpenAI()` client of that user take their masks from the box. You can also set
the string as `PGW_MASK_BOX` or pass `mask_box=` to the client. On its first start the client pairs with the box:
it checks the box's certificate against the pin in the string, sends the pairing secret once and gets its own
token. It then pulls masks in the background.

## Beside the application, on a server

The same box serves a server-side application that needs more masks than its own CPUs make (many answers at once,
speculation with several rows): run the mask workers as their own container on the same host or on another host of
your network, and point the application at it. One command starts it (the factory image; your SDK key as a Docker
secret in `./sdk-key`, mode 0600):

```bash
docker compose -f deploy/maskbox/docker-compose.yml up -d maskbox
```

Then, once:

```bash
docker compose -f deploy/maskbox/docker-compose.yml exec maskbox pgw maskbox pairing-code --max-uses 50
pgw sdk join-mask-box 'pgwmb1:maskbox.corp.example.internal:8470:3f9c...:Jx2...'
```

Before `up`, set the name and port the application reaches the box at (the `--advertise` value in the compose file). The application
then runs no mask factory and `pgw status` shows the box's link and lane instead of a local factory. With
`PGW_MASK_BOX_FALLBACK=local` the application's own factory starts when the box cannot deliver. Size the box with
the table [below](#sizing); the standard schedule costs 35 ms of one core per slot at 7B. There is no Helm chart
for the mask box yet (planned): on Kubernetes run the same image and command as a Deployment with one replica, a
volume for `/var/lib/pgw/masks` and the key as a Secret mounted at `/run/secrets/sdk-key`.

## How it works

1. **Pairing.** The laptop connects to the box and accepts only the certificate whose SHA-256 starts with the
   pin in the string (128 bits; there is no CA and no host-name check). It sends the pairing secret, its mask
   store's id and the store's HPKE recipient public key. The box stores only hashes of secrets. It registers the
   laptop and returns a per-laptop bearer token and the box's Ed25519 signing public key. The laptop keeps both in
   `<state>/sessions/<key>/maskbox.json` (mode 0600) and trusts that key, and only that key, for its store's
   imports.
2. **Lanes.** When a model becomes ready, the laptop tells the box exactly what its gateway reserves masks
   under: the model, the fingerprint (the masked-head pack's, or the fused lane's), the ring, the check format
   (`p31`, `ring` or `p61`), and the schedule and variant. The box builds one generator per lane: with `encrypted`,
   the laptop's own factory plan (pks-v3; on the fused schedule K56 pair masks from ordinary K32 maskgen items, the
   top-digit plan), every product self-checked against private vectors before it is written; with `plain`, the
   GPU mask service's start-up check first (sampled `W r` rows and `u W` bit for bit against an independent CPU
   reference). Laptops that need the same lane share it. A lane is built in the background: a model being
   provisioned for one laptop never stalls the masks of the others.
3. **Production.** Segments are made by `--workers` processes (default with `encrypted`: one per available CPU,
   one thread each; `--threads` sets the threads per worker; `--workers 0` makes them in the box process, the
   default with `plain`). The box process decides what is made and hands each idle worker one job: so many slots
   of one lane for one laptop. The worker builds the lane's generator from the box's files on its first job and
   writes the segment into that laptop's outbox through its own staging store. Each segment's seed is a fresh
   32-byte random value drawn by the worker that writes it, and its id a fresh UUID, so no two workers and no two
   laptops ever get the same masks. Each segment's key is sealed (HPKE) to one laptop's store, the box signs the
   segment, and the segment is bound to that store's id. No other laptop can import it. Each laptop has its own
   outbox with at most `--stock-slots` undelivered slots per model and token. The box always fills the laptop whose
   stock is lowest first (its outbox, the segments being made for it, and the store stock the laptop reports when
   it polls). A laptop with little stock gets small segments first (64 slots, doubling with its stock up to
   `--segment-slots`), so its first masks arrive after one small segment. A worker that dies is restarted; its
   unfinished segment is never published.
4. **Pulling.** A background thread in the client lists its outbox, downloads each segment and its signature, and
   checks the signature against the box's key. It then **audits** the segment (below), imports it into the local
   encrypted store with the store's own checks (signature, destination store, every chunk's AEAD, Freivalds
   soundness, mask reuse), and only then deletes it on the box. It pulls while the store holds fewer slots than
   its target (the `mask_store_gb` budget, as with the local factory).

## What the laptop checks: the audit

The box draws each segment's seed, so it knows that segment's check vectors `u`. The laptop's online checks of
our GPU's results catch a mask that is wrong by accident. A malicious box, however, could choose an error `e` in
`W r` with `u . e = 0`, which those checks cannot see. A wrong `u W` would also make the laptop blame our service
for the box's fault. So every segment is audited before import, with randomness that exists only on the laptop:

* `u W` is recomputed from the segment's seed and the laptop's own copy of the public int8 weights, and compared
  bit for bit.
* `W r` gets a Freivalds check with a fresh secret vector `v` per linear and segment. For every audited slot `s`,
  `(W r_s) . v = r_s . (v W) (mod 2^K)`, with `r_s` re-expanded from the seed. A wrong row passes with probability
  at most `2^-(K - val2(e))`. An error that is a multiple of a large power of two is caught by the output range
  check instead.

`mask_box_audit="full"` (the default) audits every slot. Measured on a 4-vCPU machine at 7B shapes with 1024-slot
segments, it costs about 15 ms of one core per slot (67 slots/s on one thread, 124 on four), against 35-46 ms per
slot for the laptop's own factory. `"sample"` audits two random chunks per linear (chosen after the segment
arrived) and still recomputes `u W`: about 5 ms per slot (208 slots/s on one thread). A segment that fails the
audit, or its signature check, **quarantines** the box: nothing more is taken from it until the user joins again,
and `pgw sdk status` shows why. The audit needs the int8 weights on the laptop (`factory_weights="pack"`, the
default).

## Trust: what the box sees and what it could do

| | |
|---|---|
| the box sees | the public weights, the seeds and masks it makes (random, independent of any data), with `encrypted` also the pks-v3 secret keys of its requests; each laptop's store id, recipient public key, host name and stock level |
| the box never sees | prompts, answers, activations, the laptop's KV cache, the laptops' traffic with our GPUs (TLS between each laptop and us) |
| our service sees, with `encrypted` | ciphertexts of `r` and of the products, as for laptops today; the box's enrollment as one more installation of your SDK key, and its request volume |
| to unmask anything | one needs a laptop's masks **and** that laptop's masked activations. Only the box has the first and only our GPU service has the second. The box, or its cloud host, learns nothing unless it **colludes with the GPU provider**. That is the trust assumption of this topology |
| a box handing out wrong masks | caught by the audit before import (above); the box is quarantined |
| a box giving the same masks to two laptops, or keeping a copy | leaks nothing on its own (see collusion above). Segments are sealed and bound to one store, and each store refuses a segment id or seed it already holds |
| a box that stops | the client says so (`pgw sdk status`, `client.status()["mask_box"]`). A request that finds the stock empty fails at once with `APIConnectionError` naming the box. The library never silently makes masks locally; `mask_box_fallback="local"` starts the local factory instead |

Secrets: the pairing secret (192 bits) and each laptop token (192 bits) are stored on the box as SHA-256 only and
compared in constant time. A code has a use limit (`--max-uses`) and an expiry (`--expires-in`), and can be
revoked (`pgw maskbox pairing-code --revoke ID`). `pgw maskbox laptops --revoke ID` stops a laptop's token at
once and deletes its outbox. On the laptop, the token sits in a 0600 file; status output never contains it or the
pairing secret. With `encrypted`, the box also holds your SDK key (give it through `--api-key-file`, mode 0600) and
its enrollment files under `--state` (mode 0700).

## Sizing

**`encrypted` (default): CPU cores, one worker process per core.** The box makes segments in `--workers`
processes (default: one per available CPU, one thread each). The CPU work per mask slot is the laptops' factory
share; the box's rate is about the number of cores divided by it (worker processes do not share a GIL; one process
with more torch threads does not get faster: measured slower with 4 threads than with 1 at 7B fused shapes).

| model, schedule | CPU per slot, one core | slots/s per core | cores for one user decoding (~40 slots/s; estimate) | source of the CPU per slot |
|---|---|---|---|---|
| 7B standard | 35 ms | ~28 | ~1.4 | measured ([Scaling](scaling.md#mask-cost-per-slot-by-component), this repository's 4-vCPU box) |
| 7B fused (`qwen2.5-7b-instruct-fast`, the opt-in variant) | 1.0-1.2 s | 0.8-1.0 | ~40-50 | measured: `benchmarks/fused2_he_split_bench.py` 1.22 s per slot on one thread (provider excluded), and the live 16-vCPU box 0.8-1.2 slots/s with its one production thread (2026-11-30) |
| 32B standard | 112 ms | ~9 | ~4.5 | measured ([Scaling](scaling.md#mask-cost-per-slot-by-component)) |
| 72B standard | 166 ms | ~6 | ~6.6 | measured ([Scaling](scaling.md#mask-cost-per-slot-by-component)) |

The box rates follow from these by core count and are **estimates**: a 16-vCPU box makes about 13-16 slots/s at
7B fused (the live run made 1.0 slot/s with one process) and about 400 slots/s at 7B standard; a 32-core box
26-32 slots/s fused. "One user decoding" is the demand while a user's answer streams at about 30 tokens/s with the
default speculation (4 masks per pass of about 3 tokens; prompt tokens cost one mask each). On the fused schedule a
CPU box therefore covers *average* demand, not users decoding at the same moment: at about 900 masks per chat turn
(a 500-token prompt after prefix reuse, a 300-token answer), 16 vCPUs make masks for about 50-65 turns an hour
(estimate). Laptops keep a stock and pull ahead of time, so bursts are served from stock; for many busy users of
the fused 7B, use the standard schedule, a bigger box, or `plain` on a GPU (below). Our GPU work per slot is the
same as for laptops.

Each worker process holds its own generator: 580-650 MB of private memory at 0.5B (measured below; the pack and
hint are memory-mapped and shared); at 7B budget about 1.5-2 GB of private memory per worker on top of the page cache
for the pack (7.6 GB), the fused tables (8.6 GB) and the hint (2.4 GB), which all workers share (estimate).
`--workers N` caps the processes (e.g. fewer than the cores on a box short of memory) and `--threads` sets each
one's threads.

**Measured here (0.5B, encrypted standard schedule, CPU test provider; `benchmarks/maskbox_bench.py --source
encrypted --schedule standard`; 2026-11-30; `benchmarks/results/maskbox-workers-20261130/`).** The CPU test provider
(pks-v3 maskgen on the CPU) runs on the same 4 vCPUs and needs 0.4-1.6 CPU-s per slot against the box's 30-56 ms,
so these rates are the provider's, not the box's: they show that the workers run in parallel, not what a box
does with our GPUs. This machine is shared with other jobs and noisy (two runs below); 128-slot segments, one
laptop, its outbox drained as a laptop would:

| `--workers` | slots/s, run A (90 s) | slots/s, run B (240 s) | box CPU per slot | provider CPU per slot |
|---|---|---|---|---|
| 0 (in the box process, as before) | 1.42 | - | 48 ms | 1.31 s |
| 1 | 1.42 | 1.07 | 42-48 ms | 1.28-1.61 s |
| 2 | 2.83 | 2.13 | 36-42 ms | 0.72-0.90 s |
| 4 | 2.84 | 4.80 | 30-56 ms | 0.44-0.77 s |

Run A counts whole segments in a 90 s window (one segment is 1.4 slots/s of it). Each worker's private memory was
580-650 MB (1.5 GB in one run); building its generator from the box's files took 0.8-1.4 s. The fused schedule
could not be measured here: the CPU test provider's per-item `W8 A` of the fused 0.5B head needs more memory than
this 15 GB machine has.

**`plain` (opt-in): one GPU.** The GPU mask service's measured rates apply
([deploy/customer-cloud](../../deploy/customer-cloud/README.md#sizing): T4, 1024-slot segments, K32): **7B
164-174 slots/s**, 32B 55-58, 72B 30-40; an L4 or A10G gives about 1.5-1.9x that. A CPU (`--allow-cpu`) suits
the small models only; `deploy/maskbox/README.md` has the CPU rates measured with this repository's benchmarks.

**Disk.** Each laptop's outbox holds up to `--stock-slots` slots per model per token, times the laptop's masks per
token (4 with the default speculation): at the default 1024, 4096 slots, about 25 GB per laptop at 7B standard
(6.2 MB per slot) and 44 GB on the fused schedule (10.85 MB). Size the volume as `laptops x models x stock_slots x
masks per token x slot size`, lower `--stock-slots` for many laptops (each laptop also keeps its own stock).

## First start

Before its first mask for a model the box provisions it (the verified pack: 2.2 GB at 7B), derives the fused
tables (fused schedule, cached on disk), builds the one-time pks-v3 hint, runs the lane's start-up check, and then
each worker builds its generator from those files and makes its first, small segment. Later starts find all of it
on disk.

**What the live run spent its 22 minutes on** (2026-11-30, 16-vCPU box, `qwen2.5-7b-instruct-fast`,
`benchmarks/results/runpod/20261130-maskbox/cpu-box/results/maskbox-qwen2.5-7b-instruct-fast.log`; measured):
provisioning 136 s, fused tables 77 s, the pks-v3 hint 921 s, the lane's start-up check 26 s, then the first
128-slot segment 152 s on the box's one production thread. The `building pks-v3 hint: ...` lines were the client
side of the provider-`H` path, not a local build: the run ends with `pks-v3 hint ... from the provider's verified
H: 99 linears, 45.16 GB of H, check 108.7 s, 920.9 s in total`, and the provider computed `H` on its GPU
(`provision: hint job ... cuda:0`). The box's own work in it (decoding and checking `H`, 108.7 s, then the switch
and key switch) was a small part; most of the 921 s was streaming 45 GB of `H` (about 50 MB/s on average, with two
7 MB chunks in flight and nothing fetched while the box set up each of the 99 linears' checks).

**What changed.**

* `--hint auto` builds the fused hint on the box when its CPU has an exact int8 GEMM (AMX or AVX-512 VNNI), and
  takes our verified `H` only on CPUs without one. On such CPUs the local `W8 A` GEMM costs about what checking our
  `H` costs, and it streams nothing. Measured at 7B shapes on this repository's 4-vCPU AMX machine
  (`benchmarks/provision_hint_bench.py --model 7b`, extrapolated from 1024 rows of each linear kind): a local build
  is **271 s wall, 665 CPU-s** (GEMM 447, switch and key switch 175); the provider path's box side alone is
  **234 s wall, 786 CPU-s** (the check of `H` 610), plus the 44 GB stream. On a 16-vCPU box with AMX or VNNI that is
  about 1-4 minutes instead of 15 (estimate; the GEMM scales with cores). `--hint provider` keeps the old behaviour.
* Lanes build in the background (a first start for one model no longer stops the masks of others).
* Every worker makes segments, and a laptop with no stock starts with a 64-slot segment on the fused schedule
  (64 slots x 4 digit planes fill one 256-row pks-v3 group), about a minute per worker at 7B instead of the
  152 s of the live run's 128-slot first segment.

**What to expect at 7B fused on a 16-vCPU box** (estimate from the measured parts above): provisioning ~2 min
(download), fused tables ~1.3 min, hint ~1-4 min, lane check ~0.5 min, worker builds ~1-2 min (each worker opens
the pack, tables and hint and runs its own start-up check on one thread), first segment ~1 min: **about 7-11
minutes** to the first mask instead of 22, and about 2-3 minutes on later starts. Each worker's generator build
was 0.8-1.4 s at 0.5B (measured below).

**Measured here at 0.5B** (encrypted standard schedule, whose hint was always built on the box; CPU test provider
on the same 4 vCPUs; `benchmarks/maskbox_bench.py --source encrypted --schedule standard`; 2026-11-30): the box as
before (`--workers 0`, no ramp) had its lane ready after 35.1-35.6 s and its first 128-slot segment after
104-111 s; with 4 workers the lane was ready after 37.1 s (83 s in a noisier run) and the first segment arrived
after 148 s (210 s), with three more right behind it (8 segments by 270 s against 2 by 190 s). Here the four
first segments share one CPU provider that is already the bottleneck, so each takes longer: the first mask came
later than before on this machine. With our GPUs, which are not the bottleneck at these rates, a worker's first
segment should take what one segment takes (expected, not measured here). The provider-`H` path itself could not
be timed here at 0.5B (the CPU test provider runs out of memory serving the fused head).

## Speed: speculation is on, and masks are made ahead of time

**Speculation by default.** With a mask box the laptop's mask cost is gone, so the client turns on strict
speculative decoding when you have not chosen `speculation` yourself: `speculation="draft"` (the local
Qwen2.5-0.5B draft model, llama.cpp when installed, else the pgw draft pack with a line in the log) with
`spec_rows=4`. Measured offline at 7B: about 2.8-3.5 tokens per pass. Each pass uses 4 masks, all from the box.
Answers stay bit-identical to speculation off (the verifier keeps only tokens the target model itself samples;
`tests/sdk/test_maskbox_e2e.py` checks it). An explicit `speculation=` (or `PGW_SPECULATION`) always wins;
`qwen2.5-0.5b-instruct` (the draft model itself) runs without it; a missing draft model turns it off with a log
line instead of failing the model. Without a mask box the default stays `"off"`.

**Ahead of time.** The client pulls in the background whenever its local stock is below its target (the
`mask_store_gb` budget), not only when a request waits, and it reports its stock, its target and its masks per
token (4 with the default speculation) on every poll. The box keeps producing while any laptop's outbox has room:
`--stock-slots` per token, times the laptop's masks per token. It always fills the laptop with the lowest stock
(outbox plus reported stock) first. A laptop that is asleep or offline gets its full outbox, so it starts with
`target + outbox` masks when it comes back. Both sides fill during idle time. Stock levels are visible in
`client.status()["models"][m]["mask_box"]` (`local_slots`, `target_slots`, `box_outbox_slots`,
`box_slots_per_s`), `pgw sdk status`, `pgw maskbox status` (per laptop: outbox and its cap, reported stock and
target, slots made; the box's slots/s while busy) and the laptop's `GET /pgw/v1/maskbox/status`.

**One pipeline for many laptops.** A box has one scheduler that serves every paired laptop, lowest stock first,
and hands the segments to its worker processes. Measured (one process) on this repository's 4-vCPU machine (`benchmarks/maskbox_bench.py`, plain source on the CPU,
synthetic layers of the public shapes, full model extrapolated by layer count, segments sealed, signed and written
to each laptop's outbox; 2026-11-30):

| paired laptops | 0.5B: box slots/s | 7B: box slots/s | slots per laptop (min-max) |
|---|---|---|---|
| 1 | 109 | 17.5 | all |
| 4 | 109 | 16.6 | even within one segment |
| 16 | 107 | 16.2 | even within one segment |

The rate does not depend on the number of laptops; only the box's compute does (a GPU with `plain`, or cores with
`encrypted`, sizing above). Run-to-run noise on this box is about 10-40 %.

## Bandwidth

What a laptop moves per mask slot:

| per slot | 0.5B standard | 0.5B fused | 7B standard | 7B fused |
|---|---|---|---|---|
| laptop <- box: sealed segment (with box) | **1.83 MB** | **3.20 MB** | **6.20 MB** | **10.85 MB** |
| laptop <-> provider: pks-v3 (without box: up + down) | ~3.3 MB + reply keys | ~3-4x standard | ~13.5 MB (6.6 + 6.9) | ~40-55 MB |

The sealed sizes are measured (`benchmarks/maskbox_bench.py`: the decoder layers' segment and signature files per
slot, extrapolated by layer count, plus the LM head from its shape: 4 bytes per output at K32, 7 bytes at K56).
The pks-v3 figures are estimates from the wire format (7 bytes up per input value plus the reply keys, 4.5 bytes
down per output value; `research/reviews/mask-cost-consumer.md`); the fused schedule's masks take 3-4 K32 maskgen
products each (the top-digit plan). On the tiny test model the end-to-end test measured 129 KB of pks-v3 traffic
per slot against 4 KB sealed. There, the reply keys of small segments dominate.

So the box roughly halves a laptop's mask traffic on the standard schedule and cuts it about 4-5x on the fused one. Still,
6-11 MB per slot is real traffic: **keep the box on the laptops' network** (office LAN, or the same VPN region),
and let remote laptops prefill while they are idle (the client does this by itself; a laptop that pulls over a
slow link should keep a larger `mask_store_gb`).

## Placement: the biggest speed factor

The mask box removes the mask work from the laptop. How fast tokens come is set by the round trips between the
laptop and our GPUs. Our signed region routing (`routing="signed"`, [placement](../operations/placement.md),
[WAN](wan.md#region-routing)) runs each model on the nearest healthy GPU endpoint. Estimates from the cost model
(49 trips per token on the fused 7B, about 2 ms of overhead per trip, 3.4 tokens per pass with the default
speculation), not measurements:

| laptop to GPU | tokens/s, speculation off | tokens/s, speculation on (default with a box) |
|---|---|---|
| same data center (< 1 ms) | ~6-7 | ~15-20 |
| same region (2-5 ms) | ~3-5 | ~8-15 |
| 26 ms away | ~0.7 | ~2-2.5 |

## Operations

* `pgw maskbox status --state DIR`: the worker processes (alive, busy, restarts), lanes (ready, building, failed
  with the reason, slots/s) and every laptop's outbox and reported stock.
* `pgw sdk status` on a laptop: the box's address, whether it is reachable, imported segments, audit totals, and
  each model's lane on the box.
* `pgw sdk join-mask-box --leave` forgets the box. Clients then use the local mask factory again.
* Deployment files (systemd unit, container, on-premises and own-cloud notes): `deploy/maskbox/`.
