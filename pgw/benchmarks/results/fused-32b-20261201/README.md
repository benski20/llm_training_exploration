# The fused schedule in the GPU's zone: what it costs, what was misread, what changed (2026-12-01)

Question: can the fused schedule (half the round trips per token: 57 instead of 113 at 7B, 129 instead of 257 at
32B) be the lever toward 15-20 tokens/s at 32B with the client in the GPU's zone?

Answer: **no, not on a link with a round trip of about 0.1 ms.** A fused trip carries the same elements as the two
standard trips it replaces, at 7 bytes each instead of 4, so the bytes on the lane, the GPU's work and most of
the client's work do not halve; only the round trips do, and they are the smaller part. Expected from the measured
parts: 17-21 tokens/s at 7B (standard: 20.0) and 4.6-5.3 at 32B (standard: 5.17). The fused schedule stays what it
was built for: links with a round trip of milliseconds.

Nothing here was run on a GPU or on AWS. The model below combines last night's AWS measurements of the standard
schedule (`../aws/20261201-useast2-7b/README.md`) with measurements on this repository's 4-vCPU build machine
(Xeon 2.3 GHz, AMX), which was shared with other jobs (load 1-4): treat every local number as noisy.

## 1. What a fused trip is

Standard schedule, per layer: four trips (`qkv`, `o`, `gate_up`, `down`), each one int8 product on masked ring
elements of `Z/2^32`, the client doing attention, the two residual adds, the two RMSNorms and SiLU between them.

Fused (`pgw.engine.fused2`), per layer two trips, each a chain of two products with the residual add between them
done by the provider in the ring:

* trip A `(x, R) -> (H, Z)`: `H = R + hmul * (Wo x)`, `Z = Wgu' H`;
* trip B `(x, R) -> (H, Z)`: `H = R + hmul * (Wdown x)`, `Z = Wqkv'(next layer) H`.

`R` is the residual stream on the fixed-point grid of the first product, `W'` has the RMSNorm gain folded in, and
the client applies the per-row scalar `1/rms` after the trip from the `H` it gets back. Because `H` is the whole
residual (about 40 bits at 7B) and `Z` is a product of it (about 49 bits, a-priori bound `2^53`), the ring is
`K56A12C53`: **7 bytes per element**, checks over `F_(2^61-1)`.

Masks: the client sends `x + r_x` and `R + v - hmul * (W1 r_x)` and removes `v` and `W2' v`. A slot therefore
holds, per fused linear, one single-stage product `W r mod 2^56`: the same elements as a standard slot. The
products need the int8 weights; `r` and `v` come from stream keys.

Elements per layer and row (d = hidden, I = intermediate, q = qkv outputs), the same on both schedules:

| | up | down |
|---|---|---|
| standard | `d + d + d + I` | `q + d + 2I + d` |
| fused | `(d + d) + (I + d)` | `(d + 2I) + (d + q)` |

| | 7B | 32B |
|---|---|---|
| elements per token (up + down) | 2.22 M | 7.4 M |
| standard, 4 bytes | 8.9 MB | 29.8 MB |
| fused, 7 bytes | 15.6 MB | 52 MB |

No vector can be sent narrower without changing the reference or the security: masked values are uniform in the
ring, so they do not compress; masking `x` (12 bits) in a smaller ring leaves a carry correction `2^k W1 c` that
only a weight product can supply; a reply truncated to the bits `Z` really uses would need a bound known before the
trip, and the only data-independent one is the cap (53 bits).

## 2. What was misread last night

| finding in `../aws/20261201-useast2-7b/README.md` | what it is |
|---|---|
| "`trip_engine` / `trip_native` / `decode_native` false, channel counters zero: not on the native path" | **A reporting gap.** The fused path has its own backend, lane channel and native driver (`pgw_fast.Fused2Driver`); `status()["native"]` and the benchmark's channel counters read the standard backend's. Run here end to end (0.5B variant, real provider on a loopback TLS lane, `benchmarks/sdk_variant_profile.py`): `native_decode` true, 93 of 98 passes in the native driver, on the native trip channel. Fixed: section 5 |
| "about 60 MB per slot, a 20 GB store holds 336 slots" | **The slot is 10.8 MB** (1.54 M output elements x 7 bytes; the standard slot is the same elements x 4 = 6.2 MB). Written here into an encrypted store at 7B shapes: 86 MB for 256 slots of one layer = 0.336 MB per slot and layer. A 20 GB store targets 1,851 slots. The stock stopped at 336 because a segment took longer than the benchmark's 180 s plateau test, not because the store was full |
| "supply about one slot per 2-3 s, first use 14 minutes" | Real: the encrypted `pks-v3` path (3-4 provider products per mask) and its one-time setup |

## 3. Per token, from the measured parts

Lane, from the standard schedule's AWS numbers: a trip costs a round trip of 0.08-0.11 ms plus 0.03-0.05 ms of
fixed lane work, plus its bytes. The path test (`lane_token_bench.py`) gave +58 us of bytes and +50 us of lane for
a second 84 KB row, i.e. about 1.3 us per KB at the margin.

GPU: the fused pair op costs 1.25x the two K32 trips it replaces with the `planes` kernel and 1.6-2.0x with the
`sum` kernel (H100, `../fused2/pair_op_planes_h100_2026-11-23.json`); not measured on an L40S.

Client: native drivers on this machine, two synthetic layers of the real widths, one row
(`fused2_driver_cpu_bench.py --head-fold` against `decode_cpu_bench.py --lane-proc --native-env --prime
--masked-head --float-ops native --local off`):

| client work per layer (us) | standard (4 trips) | fused (2 trips) | ratio |
|---|---|---|---|
| 7B widths | 1,424 (356 per trip) | 1,063 (613 + 450) | 0.75 |
| 32B widths | 1,886 (471 per trip) | 1,318 (823 + 495) | 0.70 |

(The fused benchmark holds its masks in memory; the standard one leases them from an encrypted store. The fused
path's mask take from the store runs in Python next to the driver and is not in these numbers: **not measured**.)

| per token (ms) | 7B standard (measured) | 7B fused (model) | 32B standard (measured) | 32B fused (model) |
|---|---|---|---|---|
| trips | 113 | 57 | 257 | 129 |
| GPU | 8.7 | 10.9-17.4 | 40.6 | 51-81 |
| lane: round trips and fixed work | 14.7 | 7.4 | 33.4 | 16.8 |
| lane: bytes | 8.7 | 15.2 | 37.0 | 64.8 |
| client | 18.5 | 13.9 | 79.1 | 55.4 |
| **total** | **49.9** | **47-54** (to 57 with the bytes at 1.3 us per KB) | **193.6** | **188-218** |
| tokens/s | 20.0 | 17-21 | 5.17 | 4.6-5.3 |

Halving the trips saves 7 ms at 7B and 17 ms at 32B; the wider elements cost 7-9 ms and 28 ms of lane bytes and
2-9 and 10-40 ms of GPU. The fused schedule breaks even at a round trip of about 0.1-0.3 ms and wins above it.

Last night's 73.6 ms per token (the 7B variant, 50 trips) is 14-26 ms above this model. Not explained here;
candidates are the Python mask take from the store (10.8 MB per token decrypted and unpacked next to the driver)
and the provider's pair-op kernel. The status now carries the counters to tell (section 5).

Other fusions considered: the composite form (`Wgu' Wo` as its own int8 matrix, inputs quantized separately) keeps
4-byte elements but reads 1.8x the weight bytes on the GPU and is a different reference; fusing only trip B
(3 trips per layer) moves 1.29x the bytes for a quarter fewer trips: a wash, and also a different reference.

## 4. Plain local masks on the fused schedule

`mask_scheme="plain"` already worked on the fused schedule, but the documentation's "about 1 s of CPU per slot and
28 GB at 7B" was the generator's own choice of kernel: `Fused2MaskGenerator` made `W r mod 2^56` with float64
digit GEMMs and kept a float64 copy of every fused linear (8x the int8 weights: 52 GB at 7B, 6.4 GB observed at
0.5B), and its `p61` check words with three float64 limb products per linear and segment.

Changed (`src/pgw/factory/fused2_gen.py`):

* products on a CPU whose `torch._int_mm` is exact and fast (AMX; `pgw.core.ringmm.cpu_int8_fast`): the factory's
  own int8 digit-plane kernel (`pgw.factory.kernels.RingKernel`, `cpu_int8`): 7 int8 GEMMs on the int8 matrix
  itself where the standard schedule runs 4. No float copy of any weight: the generator's memory is the tables',
  which the memory-mapped table cache shares with the client process. Elsewhere the float64 path as before;
* check words `(u * hmul) W mod (2^61-1)`: 8 balanced digit planes of `u * hmul`, one int8 GEMM per 65,536 rows,
  recombined by 61-bit rotations.

The same integers as before (`tests/factory/test_fused2_factory.py`: products against the numpy uint64 reference
and the float64 path on extreme rows of every linear; whole segments from the same seed equal bit for bit, rows,
products and check words; check words against Python integers; an int8 kernel that is not exact is refused).
Privacy and integrity are untouched: the same uniform rows, the same products, the same checks; nothing goes to the
provider.

Measured here, 7B shapes:

| | float64 (before) | int8 (now) |
|---|---|---|
| kernel alone, 4 threads, quiet: `gate_up` 37,888 x 3,584 at 64 / 256 rows | not rerun quiet | 103 / 143 GMAC/s (K32 on the same kernel: 211 / 225) |
| kernel alone: `down` 3,584 x 18,944 at 64 / 256 rows | | 136 / 175 GMAC/s (K32: 240 / 262) |
| whole generator into an encrypted store, 256 slots of one layer, machine under load (load 4) | 6.9 GMAC/s | 10.4 and 15.8 GMAC/s (two runs) |
| the same without the store, load about 2 | 34 GMAC/s (5.0 slots/s for 28 layers) | 67 GMAC/s (9.6 slots/s) |
| check words of `gate_up`, one vector | 0.37 s | 0.013 s |
| check words per layer and segment | 0.6-1.7 s (17-48 s per 7B segment) | 0.10 s |
| memory beyond the int8 tables | 8x the int8 weights | none |

A 7B slot is 6.5 GMAC, so the kernel's 100-175 GMAC/s is 15-27 slots/s on 4 vCPUs against about 30 on the standard
schedule (the expected 7/4). **The whole generator was not measured on a quiet machine**: the loaded runs above
show the direction (1.5-2x the float64 path), not the rate. No `pks-v3` setup is needed with plain masks, which
removes the provider-assisted part of the 14-minute first use (the fused tables, about 4 minutes at 7B, remain).

Not done: `mask_scheme="auto"` still resolves to `pks-v3` on the fused schedule (`pgw.sdk.options
.resolve_mask_scheme`); pass `mask_scheme="plain"` on an AMX client. Laptops without AMX keep the float64 path.

## 5. Status

`client.status()["models"][m]`:

* `native` on the fused schedule now describes the fused path: `{"schedule": "fused", "trip_native": true,
  "decode_native": true, "prime_check": true, "trip_engine": false}` (the trip engine is the standard backend's);
* `fused2` gains the lane channel's counters (`channel_trips`, `channel_trip_us`, `channel_wait_us`,
  `channel_compute_us`, `channel_queue_us`, ...) and the native driver's split (`native_local_us`,
  `native_lane_us`, `native_compute_us`), next to `native_passes` / `native_trips`.

`deploy/aws/sdk_bench.py` reads the standard client's `channel_stats()` and still shows zeros for a fused model:
it has to read `status()["fused2"]` (not changed here: `deploy/` is another engineer's today).

## 7. After the fused work: the lane's bytes at 32B on the standard schedule

A 32B token moves 29.8 MB over 257 trips; of the 70.4 ms of lane per token about 26 ms are round trips and about
44 ms the bytes. The path test now takes `--model 32b` (`benchmarks/lane_token_bench.py`: 257 trips, mean 42.9 KB
up and 74.8 KB down, a 221 KB `gate_up` reply).

On loopback here at 32B sizes (one run at load 2, stub 150 us): the same bytes as a plain TCP exchange cost 31 us
per trip and the lane 64 us more (16.5 ms per token); a later run at load 4 gave 28 and 50 us.

### 7.1 The lane's TLS records on AWS-LC instead of `ring`

`pgw_lane::tls::crypto_provider` (both ends): rustls with AWS-LC's record protection, the same three TLS 1.3 suites
and the same key-exchange groups in the same order (no post-quantum hybrid), certificate checks unchanged;
`PGW_LANE_TLS_CRYPTO=ring` keeps `ring`, and a peer on either interoperates with a peer on the other
(`tests/service/test_lane_tls.py::test_tls_crypto_providers_interoperate`, all four pairings, with a required
client certificate, a wrong CA refused, a 221 KB reply). `pgw_fast.lane_tls_crypto()` names the provider in use.

Measured (`cargo test -p pgw-lane --release record_aead -- --ignored --nocapture`, one core, 16 KB records,
AES-256-GCM seal): **`ring` 9.9 GB/s, AWS-LC 14.6 GB/s.** A 32B trip's 118 KB are sealed once and opened once:
23.8 -> 16.2 us per trip, **about 2 ms per 32B token** on this machine and 0.6 ms at 7B. This is less than the
6-10 ms first estimated: `ring` already runs VAES on AVX2, and most of the 50-64 us the lane adds to a plain
exchange is not the cipher but rustls's two copies of every record on the reading side and the lane's own work. On
a provider without AVX-512 (the g6e's EPYC) both libraries run the AVX2 code, so the gain there is smaller still.
The path test before and after could not be measured here: the machine was at load 6-7 (twelve runs scattered
between 100 and 415 us of "lane beyond plain"). **Not measured on AWS.**

### 7.2 Stripes with a thread per further connection (opt-in on each end, off by default)

A striped session (`lane_stripes`, `rust/pgw-lane/src/stripe.rs`) cut a body over several TLS connections but one
thread sealed every part, then wrote them, then read and opened them in turn: several flows, one core's cipher and
copies. Now each further connection can belong to its own thread (`pgw_lane::stripe::PartWorker`), which seals and
writes its part of a request, or reads and opens its part of a reply straight into the message's place, while the
session's thread does the first connection's.

* Client: `PGW_LANE_STRIPE_THREADS=1` with `PGW_LANE_STRIPES=N`; `PGW_LANE_STRIPE_SPIN_US` (default 1000).
  Provider: `PGW_SERVICE_LANE_STRIPE_THREADS=1` with `PGW_SERVICE_LANE_STRIPES=N` (`LaneService(stripe_threads=)`).
* Nothing changes on the wire: the same part headers and bytes on the same connections, each under its own TLS
  session. Either end may run it against a peer that does not (tested: all four pairings, and hand-written
  one-thread TLS peers against a threaded service).
* The failure rules are the session's: a part that does not answer the frame (request id, total length, index,
  count), a closed connection, a stall or a timeout fails the trip and closes every connection. The client's
  workers expect the reply's parts from the moment the request leaves (the reply's part count is the public function
  of its length the service uses); the first connection's part header must name that count; a refusal withdraws
  their waits, and a part that arrived anyway is an error.
* **Busy cores.** While a token is in flight every worker polls instead of sleeping: `N - 1` further cores on the
  client (for `PGW_LANE_STRIPE_SPIN_US` after its last part) and `N - 1` per session on the provider (for the
  listener's read spin, `PGW_SERVICE_LANE_READ_SPIN_US`). An idle session keeps none. On a 4-vCPU provider
  (g6e.xlarge: the lane's reading thread, the device thread and the service's own threads already use its cores)
  use **2 stripes** (`PGW_LANE_STRIPES=2`, `PGW_SERVICE_LANE_STRIPES=2`: one further core on each end), or
  threads on the client only.

Tests: `rust/pgw-lane/src/stripe.rs` (the worker: a send then a receive with short reads, parked and polling; a
part of another request, index, count or total; a stall; a withdrawn wait before and after bytes arrived);
`tests/service/test_lane_stripes.py` runs whole in four modes (one thread, client threads, service threads, both:
64 tests): byte-identical calls of 20 bytes to 1.9 MB over 2 to 8 connections, multi calls, zero-copy replies, the
wire format by hand, a dropped connection of each kind, negotiation and fallback.

Measured here (loopback, 32B sizes, stub 150 us, 4 vCPUs shared with other jobs at load 2-5: client, provider and
every worker on the same four cores), lane beyond a plain exchange per trip:

| | polling everywhere (read spin 1000 us) | no polling anywhere |
|---|---|---|
| one connection | 48, 113 us | 18 us (and a negative reading) |
| 2 stripes, one thread | 106, 77 | 54 |
| 2 stripes, a thread each | 709, 755 | 92, 18 |
| 4 stripes, one thread | 140, 82 | 55 |
| 4 stripes, a thread each | 1,932, 1,958 | 77, 130 |

**On this machine it is slower, and the test cannot show a gain**: with polling, nine threads want four crowded
cores and wait for time slices; without polling every part pays a thread wake-up, which costs more than the 50 us
of cipher and copies there are to share on loopback, where the link itself is free. Whether it pays is a question
for a path that is limited per connection with cores to spare on both ends. **Not measured on AWS.**

## 6. Files

* `src/pgw/factory/fused2_gen.py`, `src/pgw/gateway/runtime.py` (`_fused2_status`), `src/pgw/sdk/engine.py`
  (`status`), `src/pgw/sdk/options.py` and `docs/sdk/configuration.md` (wording).
* Tests: `tests/factory/test_fused2_factory.py` (4 new), `tests/sdk/test_fused_schedule.py`,
  `tests/sdk/test_model_variant.py`.
