# Striping the trip lane over several connections, 2026-12-01

What was built: an opt-in mode of the TCP+TLS trip lane in which one lane session runs over N TLS connections and
a message body at or above a threshold is cut into contiguous parts sent over them at the same time
(`rust/pgw-lane/src/stripe.rs` has the format). Why: outside a placement group AWS limits one TCP connection to
about 5 Gbit/s (measured by the lead: one connection 4.96 Gbit/s, four 12.4-14.9), and a 7B token is 9.5 MB over
113 round trips, more with speculation rows.

**Nothing here ran on AWS, on a GPU or with 7B weights.** Machine: 4 shared vCPUs, 15 GB, other agents' jobs
running (load 1.5-3 during the runs). The message sizes are Qwen2.5-7B's (`benchmarks/lane_token_bench.py`: mean
29.6 KB up and 54.6 KB down per row), the device is a 100 us stand-in, the lane is the real code on both ends
(`pgw_fast.TripChannel`, `pgw_fast.LaneService`: TLS 1.3, ticket, framing). Medians of interleaved rounds; the
range column is the spread of the rounds, and differences below about 5 % are inside it.

## How to turn it on

| where | setting |
|---|---|
| provider | `PGW_SERVICE_LANE_STRIPES=4` (`ServiceSettings.lane_stripes`; `on` = 4, 2 to 8; TCP lane only) |
| client | `PGW_LANE_STRIPES=4` (`lane_stripes=4` on the client; `on` = 4, 2 to 8) |
| client, optional | `PGW_LANE_STRIPE_THRESHOLD=<bytes>` (default 24576) |
| both | rebuild `pgw_fast`: `python rust/tools/build_fast.py` |

Off by default on both ends. A provider without it (or an older build) issues tickets without `"stripes"` and the
client keeps one connection; a client that does not ask is served as before. Did it take: `TripChannel.stripes`
is 4, `lane_stats.striped_channels` >= 1, and `TripChannel.stats()` counts `striped_up` / `striped_down`. The
real path without the model: `lane_token_bench.py --serve-remote` on the provider, `--remote ... --lane-stripes 4`
on the client.

## Files

* `matrix.jsonl`: loopback and the packet-level link at 5 Gbit/s per connection, 14 Gbit/s together; 5 rounds.
* `matrix_scaled.jsonl`: the packet-level link at 2 Gbit/s per connection, 5.6 together (the same ratio); 5 rounds.
* `threshold.jsonl`: thresholds 8 to 64 KB with four connections on the first link; 5 rounds.
* `matrix_shaped.jsonl`: `shaped_link.py --precise` (a TCP relay) at 5 Gbit/s per connection; 3 rounds.
* `run_matrix.py` made them; `table.py` prints the tables; `wake_bench.rs` is the thread hand-off measurement.

Links: 0.05 ms each way. "Packet-level link" is `wan_emu.py` (two network namespaces, real TCP end to end, MTU
9001 as inside an AWS VPC) with the per-connection limit added to `rust/tools/wanemu` for this work
(`flow_mbit`). `bytes` = trip minus the device stand-in and the link's header-only round trip: the time the
trip's bytes take on the wire and through TLS on both ends.

## 1. Loopback: what striping costs when the path has no limit

Per trip, microseconds (`bytes` in brackets):

| rows | 1 connection | 2 | 4 |
|---|---|---|---|
| 1 | 177 (53) | 182 (58) | 178 (54) |
| 2 | 233 (109) | 235 (111) | 228 (104) |
| 3 | 278 (155) | 291 (167) | 304 (180) |
| 4 | 376 (252) | 333 (208) | 372 (247) |

Nothing measurable either way: the differences (-11 % to +9 %) are the spread of the rounds (e.g. 334-438 for
one connection at 4 rows). Cutting a body, the 32-byte part headers and reading four sockets from one thread do
not show up next to the bytes themselves.

## 2. A path that limits each connection

Packet-level link, **5 Gbit/s per connection, 14 Gbit/s together** (the AWS figures):

| rows | 1 connection | 2 | 4 | bytes: 1 / 2 / 4 |
|---|---|---|---|---|
| 1 | 437 | 416 (-5 %) | 449 (+3 %) | 195 / 174 / 207 |
| 2 | 631 | 555 (-12 %) | 589 (-7 %) | 382 / 306 / 339 |
| 3 | 833 | 724 (-13 %) | 702 (-16 %) | 592 / 482 / 461 |
| 4 | 989 | 1017 (+3 %) | 835 (-16 %) | 752 / 780 / 598 |

The same link in the threshold run a few minutes later: 1 row 456 -> 411 (-10 %), 2 rows 639 -> 514 (-20 %) with
four connections. So on this model of the AWS path: little at one row (0 to -45 us per trip), 12 to 20 % of the
trip at 2 to 4 rows, noisy. **These understate a real path**: the emulator forwards every packet through one
thread per direction and the box runs TLS for both ends, so about 6 Gbit/s is all it carries whatever the limit
says (4 rows, four connections: 336 KB in 598 us is 4.5 Gbit/s). One connection at 5 Gbit/s is already close to
that ceiling.

To see the effect inside what the box can carry, the same ratio lower: **2 Gbit/s per connection, 5.6 together**:

| rows | 1 connection | 2 | 4 | bytes: 1 / 2 / 4 |
|---|---|---|---|---|
| 1 | 668 | 546 (-18 %) | 509 (-24 %) | 414 / 292 / 255 |
| 2 | 1059 | 768 (-27 %) | 686 (-35 %) | 802 / 511 / 429 |
| 3 | 1444 | 1020 (-29 %) | 855 (-41 %) | 1185 / 761 / 595 |
| 4 | 1796 | 1264 (-30 %) | 1025 (-43 %) | 1540 / 1007 / 769 |

Here the bytes follow the arithmetic: four connections halve them at 2 to 4 rows (every body is cut), and take
38 % off at one row, where only the 76 KB request and the 152 KB and 608 KB replies reach the threshold.

`shaped_link.py --precise`, 5 Gbit/s per connection (what the task asked for):

| rows | 1 connection | 2 | 4 |
|---|---|---|---|
| 1 | 550 | 582 (+6 %) | 742 (+35 %) |
| 2 | 702 | 673 (-4 %) | 853 (+22 %) |
| 3 | 877 | 815 (-7 %) | 1133 (+29 %) |
| 4 | 998 | 916 (-8 %) | 1476 (+48 %) |

This relay is not a usable model at four connections: it is Python, two threads per connection that busy-wait
under one interpreter lock, so eight of them serve four connections more slowly than two serve one (a plain TCP
exchange cut over four connections through it went from 545 to 1000 us in the same way, and the packet-level
link, which has no such threads, shows the opposite sign). Its two-connection column agrees with the other link.

What this means for the 7B token, as arithmetic and not as a measurement: one row is 84 KB per trip, 135 us at
5 Gbit/s; with the default threshold and four connections (every part and every uncut body at 5 Gbit/s) about
60 us. At most 75 us per
trip, 8.5 ms per token, if the AWS limit acts on bursts of this size as a strict 5 Gbit/s; less if it lets short
bursts through. Each further speculation row is another 9.5 MB: 15 ms at 5 Gbit/s, 6 ms at 12.4.

## 3. The threshold

Four connections, packet-level link at 5 Gbit/s per connection; trip in microseconds:

| threshold | 1 row (456 with one connection) | 2 rows (639) | bodies cut at 1 row / 2 rows |
|---|---|---|---|
| 8192 | 408 | 525 | all / all |
| 12288 | 412 | 482 | all / all |
| 16384 | 412 | 512 | 76, 152, 608 KB and the 18 KB reply / all |
| 24576 (default) | 411 | 514 | 76, 152, 608 KB / all |
| 32768 | 405 | 547 | 76, 152, 608 KB / the 37 KB reply and larger only |
| 65536 | 416 | 543 | 76, 152, 608 KB / the 152 KB and larger only |

At one row the threshold does not matter between 8 and 64 KB: cutting the 14 KB bodies neither helps nor hurts
here. At two rows it must be below 28.7 KB, the smallest two-row body; from 12 to 24 KB the results are within the
spread. The default is 24576: every body of two or more rows is cut, one-row bodies of 14-18 KB stay whole (at
5 Gbit/s a 14 KB body is 23 us on the wire, so two parts could save 11 us at best, the order of one extra
write and read). A body of `len` bytes goes over `clamp(2 * len / threshold, 1, N)` connections.

## 4. One thread with non-blocking sockets, or a thread per connection

Built: one thread per session on each end writes and reads all its connections with non-blocking calls (`poll`
when none is ready; the client inside its existing spin). Measured cost against one connection: none (section 1).

A thread per connection could add only what it runs in parallel, the TLS work of its part, and costs a hand-off
per part:

| | measured here |
|---|---|
| hand a part to a parked thread and get its answer (`wake_bench.rs`) | 12.6 us median, 17 us p90 (the live hosts: 50-150 us per wake-up, lane-20261201) |
| the same with a thread that spins (one busy core per connection) | 0.35 us |
| seal or open a part on one thread (AES-256-GCM; `cargo test --release -p pgw-lane seal_cost -- --ignored --nocapture`) | 14 KB 1.4 us, 19 KB 2.0 us, 38 KB 4.3 us, 76 KB 13 us, 152 KB 36 us |

At one row the parts are 19 to 38 KB (the 608 KB head reply: 152 KB, once per token): 2 to 4 us of TLS work
against at least 12.6 us to wake the thread that would do it. A parked thread per connection loses at every 7B
size at one row, and on hosts where a wake-up costs 50-150 us at every size up to four rows. Spinning workers
would save up to three parts' TLS work per body (a four-row 606 KB reply: about 100 us on each end) for three
more busy cores per session on each end. Not built.

## Not done, not tested

* Nothing on AWS, on a GPU or at 7B weights. Whether the AWS limit holds back 30-150 KB bursts the way these
  models do is the open question; `--remote ... --lane-stripes 4` answers it in a minute.
* At 14 Gbit/s this box cannot show the full effect (section 2).
* A path that delays or loses packets of one connection only was not emulated; the failure tests cut a
  connection (the primary or a further one) between two trips.
* Spinning per-connection workers (section 4); striping on the Unix-socket or shared-memory lane (never
  offered there); the Python fallback channel.
