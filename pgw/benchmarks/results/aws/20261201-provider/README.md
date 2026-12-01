# Provider time per round trip on an L40S (AWS us-east-2b, 2026-12-01)

Qwen2.5-7B-Instruct, cryptographic mode, standard schedule (113 round trips per token), provider on a g6e.xlarge
(one L40S, 4 vCPUs), client library on a c8i.4xlarge (16 vCPUs) in the same availability zone, no placement group,
TLS lane, `PGW_SERVICE_LANE_READ_SPIN_US=1000`, client `PGW_LANE_SPIN_AUTO_US=4000`, plain masks, speculation off
unless a row count is given. Tooling: `deploy/aws/` (owner `provider-eng`). torch 2.15.0+cu132, Triton 3.9.
Every answer in every run was bit-identical to the reference (`identical True` in each `client/*.json`).

"Device time" below is the provider's `compute_us`: device lock, body copy into the pinned buffer, graph launch,
wait, reply copy. It does not include reading the request or writing the reply.

## Result

| | device ms per token (us per trip) | tokens/s (chat / edit) |
|---|---|---|
| before | 13.5 (119) | 15.4 / 14.7 |
| weight prefetch between trips (`PGW_SERVICE_LANE_PREFETCH=1`) | 8.7 (77) | 17.2 / 16.2 |
| + L40S launch configurations (built in) | 8.5 (75) | 16.6 / 15.8 |

The goal of 60 us per trip was not reached, and with this schedule on this GPU it cannot be by removing overhead:
see "What bounds a trip".

Device ms per pass by rows per trip (speculation modes of `deploy/aws/sdk_bench.py`; `draft:2`, `draft:3`,
`engine:4`, `engine:6`):

| rows | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| no prefetch, tensor-core kernel for 2+ rows (the state before tonight; rows 2-6: 2 runs, edit prompt) | 13.5 | 17.0 | 18.5 | 19.8 | 23.0 |
| prefetch | 8.7 | 12.9 | 14.3 | 15.9 | 18.8 |
| prefetch + L40S configurations (rows 3 and 4 measured with two presets that were later removed, see "An extra row"; expect about +0.3 and +0.15) | 8.5 | 11.6 | 13.1 | 15.4 | 19.0 |
| prefetch + L40S configurations + `PGW_SERVICE_LANE_ZERO_COPY=1` | 8.6 | 11.0 | not run | not run | 17.3 |

Per trip that is 75 us at one row and 97 / 116 / 137 / 153 us at 2 / 3 / 4 / 6 rows in the best configuration
measured: not flat. What an extra row costs now is mostly moving its bytes (below).

## What bounds a trip

A one-row trip is a GEMV over an int8 weight. Device time of the kernel alone (`gpu/sweep_rows1.json`,
`gpu/scale_graph_before.json`): qkv 9.7 us, o 8.8, down 24.7 when the weight is in the GPU's cache, but gate_up
(136 MB) 190 us and the head (545 MB) 750 us: 0.70-0.74 TB/s, the memory's rate. The L40S has a large cache (a 68 MB
weight streams at 3.6 TB/s from it), and benchmarks that repeat one weight measure the cached rate. In a real
decode pass 233 MB of weights go by per layer, so every weight is cold when its trip comes: in decode order the
same graphs take qkv 48, o 38, gate_up 230, down 131 us (447 us per layer; 28 layers and the head give the 13.5 ms).
The whole model is 7.07 GB per token: 9.5-10 ms at the memory's rate whatever the launch overhead.

Per-trip overhead on top of the kernel (`gpu/anatomy.json`, wall time of graphs that differ in one node): launch
and wait of an empty graph 10 us, the upload copy 3 us, the reply copy 9-16 us (one row), the zero fill 1 us.

Not faster, measured:

* the persistent worker (`PGW_SERVICE_EXEC=persistent`): exact, 487 us per trip (`gpu/scale_kernel_persistent.json`);
* spinning through the whole device wait (`PGW_SERVICE_LANE_SPIN_US=3000`): 8.7 / 8.8 ms, no change;
* other one-row tiles for gate_up and the head: 190 -> 184 us and 749 -> 736 us at best.

## Change 1: prefetch the next trip's weight while the GPU waits

Between two trips of a session the GPU idles for the client's work and the network (about 200 us here). After a
reply is written, the provider launches a second CUDA graph, on its own stream, that reads the first 80 MB of the
weight the *next* trip will use (the fused GEMV on a zero input into a scratch buffer). The next linear is learned
from the order in which the model's linears are called (public header fields). The trip graphs, their buffers and
their stream are untouched; the prefetch reads public weights only. It is skipped while the device lock is held.
`rust/pgw-lane/src/prefetch.rs`, `pgw.service.lane.capture_prefetch`; off by default.

Experiment on the GPU alone, three distinct layers in decode order, 300 us between trips
(`gpu/prefetch_experiment.json`; wall us per trip, mean):

| prefetch | qkv | o | gate_up | down | head | layer |
|---|---|---|---|---|---|---|
| off | 56 | 50 | 237 | 141 | 846 | 484 |
| whole weight | 37 | 35 | 238 | 69 | 1284 | 380 |
| first 64 MB | 37 | 35 | 179 | 68 | 775 | 319 |
| first 80 MB (the default) | 37 | 36 | 174 | 69 | 769 | 315 |
| first 96 MB | 38 | 35 | 177 | 70 | 756 | 319 |

With 150 us between trips the numbers are the same within 4 us. gate_up gains only 63 us: the cache keeps about
50 MB of what was read last, so most of its 136 MB still comes from memory. This is why 60 us per trip is out
of reach here: gate_up alone is 174 of the 240 us a layer may take.

Live, back to back on one pair of instances with the same code (`client/ab_*.json`, chat / edit):

| | ms per token | device | lane | client |
|---|---|---|---|---|
| prefetch off | 68.3 / 70.4 | 13.5 / 13.5 | 25.1 / 24.7 | 28.2 / 31.9 |
| prefetch on, helper thread | 59.1 / 63.1 | 9.0 / 8.9 | 23.7 / 24.3 | 26.4 / 29.8 |
| prefetch on, connection thread (the default now) | 62.7 / 66.4 | 8.8 / 8.6 | 26.0 / 26.8 | 28.2 / 30.4 |

The lane and client shares move by 1-2 ms between provider restarts with nothing changed (five runs with
prefetch on: lane 23.7 to 26.8), so the last two rows do not rank the two ways of launching. What does rank them
is measured inside the listener (`gpu/lane_timing.txt`, means over 57,756 trips, us):

| | read body | admission + executor | write reply | after reply | request to prefetch launch | trips that started while a prefetch ran |
|---|---|---|---|---|---|---|
| prefetch off | 11.1 | 124.2 | 33.1 | 0.3 | | |
| on, helper thread | 12.1 | 83.4 | 34.1 | 6.4 | 26.9 | 1.9 % |
| on, connection thread | 11.8 | 81.4 | 33.4 | 5.2 | 4.8 | 0.14 % |

The provider's own part of a round trip outside the device is 45-50 us with or without prefetch (reading the body
11-12, writing the reply 33-34, 4 around the executor); the launch happens after the reply and costs 5 us of a
thread that has nothing else to do. First version (launch before the reply was written,
`client/prefetch_before_reply.json`): lane 26.5 / 24.9, removed.

## Change 2: launch configurations for the L40S

`pgw.core.triton_gemv`: one-row table rules (qkv 9.6 -> 7.4 us, o 8.8 -> 6.7, down 24.7 -> 18.7 with the weight in
cache) and few-row presets (`DEVICE_TUNED`). For 2 or more rows the service used the tensor-core kernel, which
takes the same time from 2 to 16 rows: 303 us of device time per 7B layer against 233 for one row. For 2-4 rows
the stream kernel (each weight byte loaded once for all rows) is faster with the weight in cache: 236 / 259 / 281
us per layer; from 6 rows it is not, and the tensor-core kernel stays (`gpu/sweep_rows2346.json`,
`gpu/l40s_table.json`). Kept as presets: all of those except down at 3 and 4 rows (see "An extra row"). Each
configuration passes the exactness check on the device before it is used, and the lane's start-up self-check
compares every captured graph with the digit-GEMM path as before.

Also fixed: `graph_time_ms` timed nothing on torch 2.15 (a graph replays on the current stream; the events were on
the capture stream), so `PGW_SERVICE_TRITON_GEMV_TUNE_ROWS=1` chose from noise (0.3-0.5 us "per launch").

## Change 3: TLS replies straight from the pinned buffer (`PGW_SERVICE_LANE_ZERO_COPY=1`, was UDS only)

The reply is encrypted from the graph's pinned output buffer into the connection's TLS records while the device
lock is held, and written to the socket after it: one copy of the reply less. One row: no change (8.6 ms). Two
rows 11.6 -> 11.0, six rows 19.0 -> 17.3 ms per pass. Off by default (the device lock is held for the encryption).

## An extra row

GPU alone, decode order, 300 us between trips, wall us per layer (`gpu/rows_before.json`; `gpu/rows_after2.json` for rows 2-4 and `gpu/rows_after_first_presets.json` for rows 1 and 6, which the removed presets do not touch):

| rows | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| tensor-core kernel for 2+ rows, no prefetch (before) | 488 | 592 | 640 | 675 | 749 |
| tensor-core kernel for 2+ rows, prefetch | 298 | 454 | 495 | 533 | 613 |
| L40S configurations, no prefetch | 484 | 551 | 618 | 668 | 752 |
| L40S configurations, prefetch | 302 | 401 | 455 | 524 | 611 |

Per trip (a layer is four trips): 122 / 148 / 160 / 169 / 187 us before, 75 / 100 / 114 / 131 / 153 us now with prefetch. The one-row "before" row already has tonight's one-row tiles (`gpu/prefetch_experiment.json` has the old ones: 484 and 315).
The first version of the presets also changed down at 3 and 4 rows; those two tiles were faster only with the weight in cache (801 and 841 us per layer without prefetch, `gpu/rows_after_first_presets.json`) and were removed.

Per extra row and pass 3.3 MB go up and 5.9 MB come down. Measured per row and layer (`gpu/anatomy.json`): the
reply copy from the device 17 us, the upload copy 11 us; the host copies (body into the pinned buffer, reply out
of it) are the rest of about 1.5 ms per row and pass. Not done: reading the request straight into the pinned
upload buffer (the device lock would be held while a request arrives; it also belongs to the lane transport, which
another change is rewriting).

## Reply write: 33 us per trip

Mean reply 54.6 KB: TLS 1.3 records of at most 16 KB (the protocol's limit) encrypted by rustls/ring, then one
`writev`. Not attempted: kernel TLS (rustls has no kTLS path; it needs the session keys exported and a different
write path) and a different cipher suite (a policy decision).

## The lane share is wire time

iperf3 between the two instances: one flow 4.96 Gbit/s, four flows 14.9 Gbit/s (`deploy/aws` bench probe). A
token is 9.5 MB of requests and replies, 15 ms at 5 Gbit/s, and the lane share grows by about 10 ms per extra
row (24 / 34 / 41 / 55 / 78 ms at 1 / 2 / 3 / 4 / 6 rows). Outside a placement group AWS caps one flow at
5 Gbit/s; several connections per message would lift it. Not part of this work.

## Not tested

* The fused variant (`qwen2.5-7b-instruct-fast`) was not run here. Prefetch graphs for fused pair items are
  registered by the same code (`capture_fused2_graphs`), but that path has not run on a GPU.
* Several sessions on one GPU with prefetch on (the skip-when-busy rule and the cost of wrong guesses).
* Other GPUs. A GPU without a cache of tens of MB gains nothing from prefetch.
* The time counters do not cover replies sent with `PGW_SERVICE_LANE_ZERO_COPY=1`.

## Tests run on the L40S

`tests/service/test_lane_graph.py` (with the new prefetch test), `test_lane_tls.py` (with the new zero-copy test),
`test_lane_shm.py`, `test_lane_server.py`, `test_lane_multi.py`: 45 passed. `tests/core/test_triton_gemv.py`,
`tests/core/test_triton_gemv_multirow.py`, `tests/service/test_lane_graph.py`: 184 passed, 84 skipped
(interpreter-only tests). `cargo test -p pgw-lane`: 50 passed (CPU).

## Files

| file | what |
|---|---|
| `client/base.json` | before |
| `client/prefetch.json` | prefetch, rows 1-6 |
| `client/prefetch_table.json` | prefetch + L40S configurations, rows 1-6 |
| `client/prefetch_table_zerocopy.json` | + zero-copy TLS replies, rows 1, 2, 6 |
| `client/prefetch_table_spin3000.json` | + device spin 3000 us |
| `client/ab_prefetch_*.json` | off / helper thread / connection thread, back to back |
| `client/base_rows.json` | no prefetch, presets off, rows 2-6 (2 runs, edit prompt) |
| `gpu/anatomy.json`, `gpu/sweep_*.json`, `gpu/prefetch_experiment.json`, `gpu/rows_*.json`, `gpu/scale_*.json` | `benchmarks/provider_trip_anatomy.py`, `benchmarks/provider_scale_bench.py` |
| `gpu/lane_timing.txt` | the listener's time split |

## Cost

Three instances, all terminated: g6e.xlarge 66 min + 47 min ($1.861/h), c8i.4xlarge 115 min ($0.7497/h): about $4.8 of instance time by the tool's count (EBS and S3 add cents). Cap for this work: $35.
