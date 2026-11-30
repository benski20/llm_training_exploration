# Customer mask box

A **mask box** is one machine your organisation owns, on premises or in your own cloud account, that makes the
one-time masks for all your laptops. **It needs CPUs, not a GPU.** The laptops then make no masks at all: no
background mask factory and no CPU spent on it. Everything else stays where it was. The client library runs on the
laptop, prompts and answers exist in plaintext only there, and the laptop still checks every result from our GPUs.

## Why

Every token position (prompt tokens included) needs one mask slot. Without a box, each laptop makes its own masks
in a low-priority background process, with the heavy products done by our GPUs on encrypted data (pks-v3). The
laptop's share still costs about 35-46 ms of CPU per slot at 7B on the standard schedule, and 3-4x that on the
fused schedule (`qwen2.5-7b-instruct-fast`, the default 7B). A 4-vCPU laptop cannot keep up with a busy user.
Masks do not depend on prompts, so one machine can make them ahead of time for everyone, and its CPUs are shared
by all laptops (most of which are idle most of the time).

## Mask sources

| `--source` | how | the box needs | what our service sees |
|---|---|---|---|
| `encrypted` (default) | exactly the laptops' own factory: pks-v3, the heavy products on our GPUs on ciphertexts (`/pgw/v1/maskgen`), with the one-time hint built on the box or, on the fused schedule, taken from our verified `H` (`--hint auto`) | CPUs (sizing below), your organisation's SDK key, disk for the public pack and the hint | ciphertexts only, as for laptops today |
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
   reference). Laptops that need the same lane share its generator.
3. **Production.** Each segment's key is sealed (HPKE) to one laptop's store, the box signs the segment, and the
   segment is bound to that store's id. No other laptop can import it. Each laptop has its own outbox with at most
   `--stock-slots` undelivered slots per model and token. The box always fills the laptop whose stock is lowest first (its
   outbox plus the store stock the laptop reports when it polls).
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

**`encrypted` (default): CPU cores.** The box's CPU work per mask slot is the laptops' factory share
([Scaling](scaling.md#mask-cost-per-slot-by-component), standard schedule, one core): about **35 ms at 7B, 112 ms
at 32B, 166 ms at 72B**; the fused schedule (`qwen2.5-7b-instruct-fast`, the default 7B) costs about 3-4x the
standard 7B figure per slot. Cores = slots per second x ms per slot / 1000:

| model, schedule | ms per slot | cores per 10 slots/s | one user decoding (33-40 slots/s) | one user with long prompts (~90 slots/s) |
|---|---|---|---|---|
| 7B standard | 35 | 0.35 | 1.2-1.4 | 3.2 |
| 7B fused (`-fast`) | 105-140 | 1.1-1.4 | 3.5-5.6 | 9.5-12.6 |
| 32B standard | 112 | 1.1 | 3.7-4.5 | 10 |
| 72B standard | 166 | 1.7 | 5.5-6.6 | 15 |

Laptops are idle most of the time and each keeps a stock, so size for the sum of the users' *average* mask demand
plus headroom for the first fill, not for every user decoding at once: for example, 32 cores at 7B fused make
about 230-300 slots/s, the decode demand of 6-9 users typing at the same moment. Each lane's first segment also
needs the one-time pks-v3 setup on the box (at 7B about 10-16 CPU-minutes with AMX or AVX-512 VNNI on the standard
schedule; on the fused schedule `--hint auto` takes our verified `H` instead). Our GPU work per slot is the same
as for laptops.

**`plain` (opt-in): one GPU.** The GPU mask service's measured rates apply
([deploy/customer-cloud](../../deploy/customer-cloud/README.md#sizing): T4, 1024-slot segments, K32): **7B
164-174 slots/s**, 32B 55-58, 72B 30-40; an L4 or A10G gives about 1.5-1.9x that. A CPU (`--allow-cpu`) suits
the small models only; `deploy/maskbox/README.md` has the CPU rates measured with this repository's benchmarks.

**Disk.** Each laptop's outbox holds up to `--stock-slots` slots per model per token, times the laptop's masks per
token (4 with the default speculation): at the default 1024, 4096 slots, about 25 GB per laptop at 7B standard
(6.2 MB per slot) and 44 GB on the fused schedule (10.85 MB). Size the volume as `laptops x models x stock_slots x
masks per token x slot size`, lower `--stock-slots` for many laptops (each laptop also keeps its own stock).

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

**One pipeline for many laptops.** A box has one production loop that serves every paired laptop, lowest stock
first. Measured on this repository's 4-vCPU machine (`benchmarks/maskbox_bench.py`, plain source on the CPU,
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

* `pgw maskbox status --state DIR`: lanes (ready, failed with the reason, slots/s) and every laptop's outbox and
  reported stock.
* `pgw sdk status` on a laptop: the box's address, whether it is reachable, imported segments, audit totals, and
  each model's lane on the box.
* `pgw sdk join-mask-box --leave` forgets the box. Clients then use the local mask factory again.
* Deployment files (systemd unit, container, on-premises and own-cloud notes): `deploy/maskbox/`.
