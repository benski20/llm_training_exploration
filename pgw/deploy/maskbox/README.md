# Customer mask box: deployment

One machine your organisation owns makes the one-time masks of every laptop
([docs/sdk/mask-box.md](../../docs/sdk/mask-box.md): design, audit, trust). The laptops keep the plaintext gateway
(the client library) and make no masks.

```
laptops (pgw chat / OpenAI(), mask_box=...)  --TLS 8470, pinned-->  mask box  --HTTPS-->  provider API + maskgen
        \__________________________ TLS (masked activations, trip lane) __________________________/  (GPU provider)
```

The box never sees prompts, answers or activations. The default source (`encrypted`) talks to the provider only
with ciphertexts; `--source plain` (GPU box) talks to nobody but the laptops.

## Files

| file | what |
|---|---|
| `pgw-maskbox.service` | hardened systemd unit (`/var/lib/pgw/maskbox` state, the SDK key as a systemd credential) |
| `maskbox.env.example` | `/etc/pgw/maskbox.env`: `PGW_MASKBOX_ARGS` for the CPU default and for a GPU box |
| `docker-compose.yml` | the box in the factory image (`maskbox`: CPU, encrypted; `maskbox-gpu`: profile `gpu`, plain) |

## On premises (VM or bare metal)

```bash
sudo useradd --system --home /var/lib/pgw --shell /usr/sbin/nologin pgw
sudo install -d -m 0700 /etc/pgw/secrets && sudo sh -c 'printf %s "$PGW_API_KEY" > /etc/pgw/secrets/sdk-key'
sudo chmod 600 /etc/pgw/secrets/sdk-key
sudo cp deploy/maskbox/pgw-maskbox.service /etc/systemd/system/
sudo cp deploy/maskbox/maskbox.env.example /etc/pgw/maskbox.env   # set --advertise to the name laptops use
sudo systemctl daemon-reload && sudo systemctl enable --now pgw-maskbox
sudo -u pgw /opt/pgw/bin/pgw maskbox pairing-code --state /var/lib/pgw/maskbox --max-uses 200 --expires-in 14d
```

Send the printed `pgwmb1:...` line to your users (`pgw sdk join-mask-box <line>`). Firewall: inbound TCP 8470 from
the laptops' networks only (VPN included). Outbound (encrypted source): HTTPS to the provider endpoint of your SDK
key, its trip-lane port is not needed (the box makes masks, it does not run models).

## In your own cloud account

Same unit or container on a compute-optimised VM in a private subnet; laptops reach it over your VPN or a private
load balancer that passes TLS through (do **not** terminate TLS in front of the box: laptops pin its own
certificate). Put the state directory on an encrypted volume (it holds the box's keys and the outboxes, which are
sealed to each laptop but are still mask material). The `plain` source on a GPU VM (L4 / A10G class) needs no
outbound route at all after the pack is on disk.

## Sizing

Encrypted (default): CPU cores for the client-side share of the work today's laptops do. The box runs one worker
process per available CPU (`--workers`, one thread each, `--threads`); its rate is about cores / (CPU per slot).

| 7B | CPU per slot, one core | slots/s per core | 16-vCPU box | cores for one user decoding (~40 slots/s) |
|---|---|---|---|---|
| standard (`qwen2.5-7b-instruct`) | 35 ms (measured) | ~28 | ~400 slots/s (estimate) | ~1.4 (estimate) |
| fused (`qwen2.5-7b-instruct-fast`, default) | 1.0-1.2 s (measured: 1.22 s in `benchmarks/fused2_he_split_bench.py`, one thread; 0.8-1.2 slots/s on the live 16-vCPU box's one process) | 0.8-1.0 | 13-16 slots/s (estimate; the live box made 1.0 with one process) | ~40-50 (estimate) |

32B / 72B standard: 112 / 166 ms per slot (measured, [scaling](../../docs/sdk/scaling.md#mask-cost-per-slot-by-component)).
"One user decoding" is a streaming answer at ~30 tokens/s with the default speculation (4 masks per pass of ~3
tokens); prompt tokens cost one mask each. Size for the users' *average* demand: laptops keep a stock and pull
ahead of time. On the fused 7B a CPU box covers about 50-65 chat turns an hour per 16 vCPUs (~900 masks a turn;
estimate); for many busy users choose the standard schedule, more cores, or `plain` on a GPU.

Memory: each worker holds its own generator (measured at 0.5B: ~640 MB private per worker; the pack, tables and
hint are memory-mapped and shared). At 7B budget ~1.5-2 GB private per worker plus page cache for the pack
(7.6 GB), the fused tables (8.6 GB) and the hint (2.4 GB) (estimate); lower `--workers` on a box short of memory.

First start (7B fused, 16 vCPUs): the live run of 2026-11-30 took 22 min to its first mask, 15 of them streaming
45 GB of the provider's `H` for the pks-v3 hint. The box now builds that hint itself on CPUs with an exact int8
GEMM (AMX / AVX-512 VNNI; `--hint auto`), makes segments in all its worker processes and starts each laptop with
a 64-slot segment: expect about 7-11 min to the first mask on the first start (download ~2 min, fused tables
~1.3 min, hint ~1-4 min, lane and worker builds ~2 min, first segment ~1 min; estimate) and 2-3 min on later
starts (everything cached). Details: [first start](../../docs/sdk/mask-box.md#first-start).

Plain (GPU): the GPU mask service's measured T4 rates (7B 164-174 slots/s, 32B 55-58, 72B 30-40; L4 / A10G about
1.5-1.9x), [customer-cloud sizing](../customer-cloud/README.md#sizing).

Measured on this repository's 4-vCPU integration machine (`benchmarks/mask_service_bench.py --device cpu`,
synthetic layers of the public shapes, K32, 1024-slot segments at 0.5B and 256 at 7B, extrapolated by layer count;
2026-11-30), the plain path on CPUs (`--source plain --device cpu --allow-cpu`):

| model | generation only | into the sealed outbox format (encrypted store) |
|---|---|---|
| 0.5B (decoder linears) | 219-240 slots/s | 105-148 slots/s |
| 7B | 26-27 slots/s | 21-22 slots/s |

So a CPU-only `plain` box is reasonable for the small models; at 7B and up use the encrypted default (no GPU) or a
GPU with `plain`.

Disk: `--stock-slots` per laptop, model and token, times the laptop's masks per token (4 with its default
speculation). The default 1024 holds 4096 slots per laptop: about 25 GB at 7B standard (6.2 MB per slot), 44 GB
fused (10.85 MB). Size the volume as `laptops x models x stock_slots x masks per token x slot size`; with many
laptops lower it (each laptop also keeps its own stock).

One pipeline serves all laptops (lowest stock first); `benchmarks/maskbox_bench.py` measures it for 1 / 4 / 16
paired laptops (on this machine: 0.5B 109 / 109 / 107 slots/s, 7B 17.5 / 16.6 / 16.2 slots/s, plain source on the
CPU) and the sealed bytes per slot (0.5B 1.83 / 3.20 MB, 7B 6.20 / 10.85 MB, standard / fused).

## Operations

* `pgw maskbox status --state /var/lib/pgw/maskbox`: lanes, rates, errors, every laptop's outbox and stock.
* `pgw maskbox laptops --state ...` and `--revoke ID`; `pgw maskbox pairing-code --list` / `--revoke ID`.
* Back up `tls/`, `signing.key` and `registry.json` under the state directory: a new certificate or signing key
  means every laptop must join again. Never copy the outboxes to another box.
* GPU box start-up: the first lane of each model runs the bit-exact start-up check (`mask service start-up check
  passed` in the log) before any segment.
