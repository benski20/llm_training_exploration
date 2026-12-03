# Provider-assisted masks (pks-v3) against plain masks: cost per slot, 2026-12-03

Question: does letting the provider compute the masks on encrypted inputs (`mask_scheme="pks-v3"`) make long
prompts cheap? Measured on a 4-vCPU Xeon (AMX, AVX-512 IFMA), 15 GB, **no GPU**, shared with other jobs while
measuring. Nothing here was run on AWS. The scheme and its implementation have had no independent security review.

Every number is marked **M** (measured here), **R** (taken from the repository's docs or code) or **P** (projected).

## How it was measured

- `benchmarks/he_masks_scale_bench.py`: one synthetic decoder layer of the model's real shapes, times the layer
  count. Plain: the real `MaskGenerator` into a `MaskStore`. pks-v3: the real client backend against the real
  provider code in the same process, on CPU kernels; bytes are the wire messages; every returned row passes the
  client's private check (14 vectors). Identity: the same seed through both generators, every mask value compared.
- `deploy/aws/he_masks_bench.py --local-pack`: the SDK end to end at 0.5B against a local CPU provider over TLS.

## Per slot (M)

| model shape | plain client CPU | pks-v3 client CPU | pks-v3 up + down | provider CPU, hint cached / recomputed | client hint (once) | masks identical |
|---|---|---|---|---|---|---|
| 0.5B (24 layers) | 4.7 ms | 7.3 ms | 1.93 + 1.37 MB | 74 / 155 ms | 0.47 GB, 79 CPU-s | yes, 3,251,584 values |
| 7B (28 layers) | 36.8 ms | 32.3 ms | 6.60 + 6.26 MB | 438 / 1,061 ms | 2.14 GB, 565 CPU-s | yes, 12,743,680 values |
| 32B (64 layers) | 160.1 ms | 109.6 ms | 21.04 + 20.94 MB | 1,680 / 4,296 ms | 7.15 GB, 2,634 CPU-s | yes, 18,655,232 values |

Plain CPU is with one thread (three threads: 5.6 / 41.7 / 179.6 ms). The provider column is CPU kernels with three
threads; a GPU provider was not available, so its cost per slot is not measured. Decoder layers only (the masked
head adds vocabulary x 1.5 KB of hint). Plain masks use no network.

Plain masks from N single-thread processes at once, 7B shapes, store in memory (M): 1: 26.9, 2: 52.0, 3: 81.6,
4: 92.8 slots/s in total (`plain_workers_7b_cpu.json`).

## SDK end to end at 0.5B (M)

`sdk_e2e_05b.json`: the SDK against a local CPU provider (masked head off, 256-slot segments), 299 prompt tokens
+ 16 answer tokens with an empty stock, then a 12-token answer.

- Answers: the tokens and their log-probabilities are identical between plain and pks-v3 (16 + 12 tokens).
- Plain: first token after 11.7 s, 14.9 s in all. pks-v3: first token after 177.7 s, 183.8 s in all. The provider
  here computes on 3 CPU threads, so this shows only that the path works end to end, not what a GPU provider does.
- With the masked head on, the CPU provider grew past 8 GB on its first pks-v3 items and the box's memory limit
  killed it (twice); the client then reported "the provider has not answered for 120s". A switched hint is
  rows x 32 KB on the provider (R, `service/pks_provider.py`), which for a 151,936-row head is 5 GB plus the same
  again while it is built; that is the likely cause, not confirmed.

## What the numbers say

1. At 7B on a CPU with AMX, pks-v3 saves the client about 12% of the CPU per slot (32.3 against 36.8 ms). At 0.5B
   it costs more than plain; at 32B it saves about a third.
2. It adds 12.9 MB of traffic per slot at 7B and the provider's GPU time, which plain masks do not need.
3. Both schemes write the same 6.2 MB per slot (R) into the same store.
4. Plain masks scale with processes here (3.45x on 4 vCPUs), so a single plain worker's rate is not the machine's
   limit.

## Projection for a 32-vCPU client and one L40S at 7B (P)

- Plain, one worker: 21 to 28 slots/s while decoding, up to 42 idle (R, `benchmarks/results/aws`). Plain, 8
  single-thread workers: 8 x 26.9 x 0.86 (the 4-worker efficiency above) = about 185 slots/s, if the store takes
  185 x 6.2 = 1.15 GB/s. Not verified on that machine.
- pks-v3 client CPU: 16 cores / 0.0323 s = about 495 slots/s at most.
- pks-v3 link: 10 Gbit/s = 1,250 MB/s per direction / 6.6 MB = about 189 slots/s, shared with the request's own
  traffic.
- pks-v3 as built: every factory worker's requests go over HTTP to the provider's one event loop (the bulk channel
  carries only the mlwe formats), which the docs put at 150 to 350 MB/s (R, `docs/operations/encrypted-masks.md`,
  measured there at 4 shared vCPUs): 150 / 12.9 = 12 to 350 / 6.6 = 53 slots/s. This is the expected bottleneck.
- pks-v3 GPU: the repository's estimate model (`provider_model_estimates.json`) with L40S rates assumed here gives
  118 (256-slot items) to 328 (1024-slot items) slots/s on an idle GPU; the model is calibrated on a T4 only. The
  GPU is shared with decoding while a request runs, and pks-v3 items do not yield to decoding.
- 4,256 slots (4,000 prompt + 256 answer): plain, one worker, 100 to 200 s; plain, 8 workers, about 23 s;
  pks-v3 as built, 80 to 350 s; pks-v3 with a parallel transport, 22 s at the link's limit.

The AWS job `deploy/aws/jobs/hemasks.sh` measures these; it has not been run.
