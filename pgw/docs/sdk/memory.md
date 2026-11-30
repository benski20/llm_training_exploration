# Client memory: shared memory-mapped tables and the opt-in int8 KV cache

The client is the in-process gateway plus its background mask factory (one process plus `mask_workers` workers).
It holds three large things:

- **Model data.** The pack's tensors, and the public fused tables the fused schedule and model variants derive from
  them (int8 folds of every linear plus the folded LM head: about 7.1 GB at Qwen2.5-7B).
- **Temporaries of that derivation.** Float64 copies of whole matrices.
- **KV cache.** One per conversation.

This page covers what changed on 2026-11-30 to fit a 4 vCPU / 8 GB laptop. Ideas taken from llama.cpp:

- memory-map read-only weights and share them across processes;
- stream the derivation;
- optionally quantize the KV cache.

## What was wrong (measured)

The pack itself was already memory-mapped (`safetensors.safe_open`: file-backed pages, shared by every process that
maps the file). The waste was in what each process built from it:

- **Every process derived the fused tables itself.** The gateway did, and so did each factory process. Each kept
  all of them as private memory.
- **Whole-matrix float64 copies.** The derivation widened each matrix to float64 whole, then made 2-3 more
  float64 temporaries while quantizing. The LM head was the largest: it was first copied to float32, then folded
  in float64.
- **The pks-v3 hint build** took each weight's row norm through a float64 copy of the whole matrix and its square.

One derivation of the model variant's tables, Qwen2.5-0.5B variant (4 converted layers, head folded), in its own
process (`benchmarks/tables_digest.py`). The tables digest is bit-identical in every row:

| derivation | peak RSS | private (anon) peak | time |
|---|---|---|---|
| before (whole-matrix float64) | 4,603 MB | ~4.3 GB | 35 s |
| row blocks, in memory (`shared_tables=False`) | 1,886 MB | | 21 s |
| row blocks, written to the shared cache (first process) | 1,572 MB | 764 MB | 32 s |
| mapped from the shared cache (every later process) | 886 MB | 307 MB | 0.9 s |

With spectral norms (the gateway's derivation when no packaged table exists): 4,837 MB before and 1,672 MB after,
again bit-identical. The base model's fused2 tables (no variant): 4,193 MB before and 984 MB after.

The client's roles as separate processes, the factory starting once the gateway is ready, as the SDK does
(`benchmarks/client_tables_share_bench.py`, same 0.5B variant, one factory worker):

| | gateway peak (private) | factory peak (private) | sum of peaks (private) | steady (private / PSS, both) |
|---|---|---|---|---|
| before: each derives its own | 4,619 MB (4,587) | 5,195 MB (4,589) | 9,177 MB | 1,288 / 1,849 MB |
| after: shared cache, first start | 1,460 MB (719) | 870 MB (177) | 896 MB | 434 / 1,681 MB |
| after: two workers, cache already there | 346 MB (193) | 871 MB (177) each | 546 MB | 546 / 1,212 MB |

PSS counts the shared, file-backed table pages once, split between the processes that map them. Each further
worker adds about 180 MB of private memory instead of a full copy of the tables.

**At 7B** (an estimate scaled by tensor sizes, not measured):

- **Before.** One derivation peaked near 20 GB: 7.1 GB of tables, a 2.2 GB float32 head and about 13 GB of float64
  head temporaries. The gateway and every factory process each did this. That explains the 16 GB client that ran
  out of memory during setup.
- **After.**
  - The first process derives with float64 blocks of about 128 MB each, plus the largest single int8 result (the
    0.5 GB head). That is about 1-1.5 GB of private memory.
  - Every process maps the same 7.1 GB file. Those are clean page-cache pages, shared, that the kernel can drop
    under pressure. They are not 7.1 GB of private memory per process.

## Shared tables (`shared_tables`, default on)

The first process derives the tables into `<cache>/models/<fp16>/fused-tables/`
(`pgw.modelpack.table_cache`). Each finished linear goes to `tables.bin` as soon as it is made. The other
processes wait on a file lock, then map the file. The gateway sets `GatewayModelConfig.fused2_tables_cache_dir`
and the factory sets `PGW_FACTORY_FUSED2_TABLES_CACHE_DIR`, both to the same directory.

- **Exactness.** The mapped tensors are the derivation's bytes, so everything is bit-identical: lane fingerprint,
  masks and answers (`tests/modelpack/test_table_cache.py`).
- **Checks.** `tables.json` is written last, atomically. It records:
  - the derivation key: pack and variant fingerprints, migration bits, head, and the SHA-256 of the derivation
    code;
  - the SHA-256 of `tables.bin`.

  Every load checks the SHA-256, and a mismatch is derived again. The lane fingerprint still binds every `w8` and
  `hmul`, and the provider's ticket is still checked against it.
- **Disk.** The file costs disk, about the size of the int8 linears (7.1 GB at 7B). With `shared_tables=False`
  each process derives in memory as before, with the row-blocked derivation.

**Not changed (mask paths):**

- With `mask_scheme="plain"` on the fused schedule (not the default there: `mask_scheme="auto"` keeps `pks-v3` on
  the fused schedule for this reason; plain is the default on the standard schedule, whose generator streams one
  weight at a time from the memory-mapped pack), the fused factory's local CPU products
  (`pgw.factory.fused2_gen`, `PreparedWeight(cache_float=True)`) keep a transposed float32 copy of every matrix.
  That is 4x the tables, about 28 GB at 7B.
- The `pks-v3` factory (the fused schedule's default) gets its products from the encrypted backend and makes no
  such copy.

## Float head not loaded with the folded head

With the fused schedule and the head folded into the last trip, the provider returns every logit, so the gateway
never reads its float LM head. It no longer loads it. That saves 2.18 GB of float32 while loading and 1.09 GB of
bfloat16 held, for 7B's untied head. A tied head is the embedding table and stays.

## Smaller KV caches (`kv_cache="bf16"` or `"int8"`, opt-in)

**Both options change answers slightly: they are not bit-identical to the default reference.** Keep the default
`"exact"` wherever answers must match the pinned reference bit for bit.

- **`kv_cache="bf16"`.** The pinned `native-bf16kv` float formulation: bfloat16 KV storage, 2x less memory. The
  native decode drivers keep running, so per-token speed is unchanged.
- **`kv_cache="int8"`.** Described below: 3.56x less memory, but it leaves the native decode drivers.

### int8

- **Layout.** Keys (after RoPE) and values are stored as int8 in blocks of 32 values, each block with one float32
  scale (`max|x| / 127`, llama.cpp's q8_0 rule). That is 3.56x less memory than the float32 cache.
- **At 7B.** 28 layers x 4 KV heads x 128 dims: 112 KiB per token in float32 and 31.5 KiB in int8. A 4k-token
  conversation needs 448 MiB in float32, 224 MiB in bfloat16 and 126 MiB in int8.
- **Integrity.** Only the client's own plaintext attention reads the dequantized values. Masks, ring arithmetic and
  the range, Freivalds and Z checks of every provider result never read the cache and are unchanged. Tampering is
  still caught (`tests/engine/test_kv_quant.py`).
- **What it turns off.** Attention runs through the Python and torch paths (`append` returns dequantized float32):
  - the native decode drivers (`decode_native`, the fused2 driver), which write float KV storage;
  - token-tree speculation, which is refused.

  So it trades the native loop's per-token speed for memory. A native int8 attention kernel would remove that cost.

### Quality

Measured on Qwen2.5-0.5B-Instruct with `benchmarks/kv_quant_quality.py`, 2026-11-30.

- **Setup.** The plaintext engine with native float ops and dequantized weights, one token per pass. Prompts: 10
  chat prompts and the first 20 GSM8K test questions (`\boxed{}` answers).
- **Agreement.** Teacher-forced on the exact cache's greedy tokens, the top-1 is compared over the first 64
  generated tokens. Answers that end earlier contribute fewer positions.
- **GSM8K.** Greedy, free running, capped at 320 tokens.

| cache | KV bytes per token (0.5B) | top-1 agreement vs exact | mean / max KL | max abs logit diff | GSM8K-20 correct |
|---|---|---|---|---|---|
| exact (float32) | 6,144 | reference | | | 5 / 20 |
| bf16 (`native-bf16kv`) | 3,072 (2x less) | 0.999 (1,783 / 1,785) | 0.00007 / 0.0018 | 0.38 | 5 / 20 (18 of 20 answers token-identical) |
| int8 (q8_0 blocks of 32) | 1,728 (3.56x less) | 0.965 (1,723 / 1,785) | 0.014 / 0.59 | 6.8 | 6 / 20 (none token-identical) |

The GSM8K scores are low because of the 320-token cap and the 0.5B model. What matters here is the difference.
int8 is within the noise of single questions: one question flipped each way. bf16 changed the text of only 2 of
the 20 answers and none of the results.

**Speed caveat.** Measured on a shared, heavily loaded 4-vCPU sandbox, so take it as a rough indication only. The
free-running GSM8K phase (20 answers, up to 320 tokens, batched) took:

- 461 s with the bf16 cache on the native float path;
- 1,810 s with the int8 cache, whose attention runs through the Python path and dequantizes the whole prefix of
  every layer on every pass.

Until a native int8 attention kernel exists, `"int8"` trades per-token speed for memory. `"bf16"` keeps the native
float path and decode drivers. It is also about 200x closer to the reference by KL, so it is the candidate for a
lighter default.
