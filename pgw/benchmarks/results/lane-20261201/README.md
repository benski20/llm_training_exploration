# Per-trip speed of the network lane and the client's decode loop, 2026-12-01

Machine: 4 shared vCPUs (AVX-512), 15 GB, other jobs running. Numbers are medians of interleaved runs; `before` is
the installed `pgw_fast` of 2026-11-30, `after` this tree's build. Nothing here ran on a GPU or at 7B weights: the
message sizes and vector widths are Qwen2.5-7B's, the device is a stand-in.

Files: `token_bench.jsonl` (every run of `benchmarks/lane_token_bench.py`, one JSON line each, with the load
average), `client_between_trips_7b_shapes.json` (`benchmarks/decode_cpu_bench.py`), `sdk_05b_end_to_end.json`
(`benchmarks/sdk_trip_profile.py`).

## 1. One token's 113 round trips at 7B sizes (`lane_token_bench.py`)

Real client channel (`TripChannel.connect_service_tls`), real provider listener (`LaneService`: TLS 1.3, ticket,
admission, framing, reply path), a 100 us busy-wait in place of the GPU, 162 us of busy work between trips in place
of the client. Mean message 29.6 KB up, 54.6 KB down. Links: loopback; `shaped` = `shaped_link.py --precise` (a TCP
relay, 0.09 ms one way, 2 Gbit/s each way); `wan` = `wan_emu.py` (packets between two network namespaces, the same
delay and rate, real TCP end to end). `plain` is the same bytes as a plain TCP exchange, `ping` a header-only
exchange.

Per trip, microseconds:

| | live run (RunPod) | loopback | shaped | wan | wan, 10 Gbit/s |
|---|---|---|---|---|---|
| device (`compute_us`) | 109 | 100 | 100 | 100 | 100 |
| network round trip | 177 | 21 | 333 | 265 | 253 |
| the trip's bytes on the wire | 295 | 16 | 366 | 352 | 108 |
| lane beyond a plain exchange | 300 | 36 | 36 | 30 | 42 |
| client between trips | 162 | 162 (set) | 162 (set) | 162 (set) | 162 (set) |
| trip | 1047 | 336 | 997 | 909 | 665 |

The emulators add their own time to the round trip (relay 150 us, packet emulator 80 us). The bytes match the live
figure. The lane does not: with the same code on both ends it adds 30-40 us to a plain exchange here, on every
link, against 300 us in the live table. TLS, framing and the reply path are therefore not where the live 0.3 ms
went. What this machine cannot show is the cost of waking a blocked thread (near zero here: see below) and the
path's own behaviour; the two-machine mode of the bench (`--serve-remote` / `--remote`) measures both on the real
pods without the model. (AWS, reported by the lead after this was measured: 70 us per trip for TLS, frames and
wake-ups together, which fits 35 us of lane plus wake-ups.)

## 2. Lane changes, before and after

| | before | after |
|---|---|---|
| provider `recv` calls per request (strace, loopback) | 5.24 | 1.00 |
| provider `writev` per reply / client `writev` per request / client `recv` per reply | 1.0 / 1.0 / 1.02 | same |
| trip, loopback (tls / plain) | 172.9 / 135.9 | 174.2 / 137.8 |
| trip, shaped | 825.0 / 797.0 | 835.0 / 799.2 |
| trip, wan | 745.3 / 718.0 | 747.0 / 717.5 |
| lane beyond plain, loopback / shaped / wan | 37 / 28 / 27 | 36 / 36 / 30 |

No measurable change in time on this machine (the differences are inside the run-to-run scatter of 10 us). What
changed is how the two ends wait (`wan`, share of trips):

| client `PGW_LANE_SPIN_AUTO_US` / provider `PGW_SERVICE_LANE_READ_SPIN_US` | header wait blocked | body read blocked | trip, wan | trip, loopback |
|---|---|---|---|---|
| 400 / 0 (defaults) | 99 % | 30 % | 747 | 174 |
| 4000 / 0 | 2 % | 0.6 % | 736 | 174 |
| 4000 / 1000 | 10 % | 0.6 % | 808 | 153 |

On loopback the provider's read spin saves 21 us per trip (its wake-up). Over the emulated path it costs time
here, because client, emulator and provider then spin on 4 shared CPUs. A blocked wait costs this machine almost
nothing, so the gain of the spins on hosts where a wake-up takes 50-150 us is not shown by these numbers.

Not available or not needed: kTLS (no `tls` ULP in this kernel), `TCP_QUICKACK` (no delayed-ACK stall: the plain
exchange is within 5 % of the link's arithmetic), larger TLS records (rustls fixes 16 KB), congestion control
(cubic 747 against BBR 754 us).

## 3. Bytes

* One `writev` per request and per reply already (the 609 KB head reply included). The reply cannot start before
  the request is complete: it is the product of the whole request.
* Receive windows: on a 10 Gbit/s emulated path, windows that do not grow cost 84 us per trip (503 -> 588 us; the
  152 KB reply 578 -> 858 us, the 608 KB one 1.09 -> 2.26 ms); explicit 4 MB socket buffers on the plain exchange
  bring it back (530 -> 468 us). With the kernel's autotuning on (the default) there is nothing to gain. The lane
  has no buffer option; `--sockbuf` measures whether a real path needs one.
* Several connections per message (plain exchange only, `--stripes`):

| link model | 1 connection | 2 connections |
|---|---|---|
| per connection 1.45 up / 3.0 down Gbit/s, together 2.6 / 3.9 | 761 us | 630 us (-17 %) |
| one shared limit, 2 / 2 Gbit/s | 805 us | 776 us (-4 %) |

The gain exists only where the path limits each connection on its own. Not implemented in the lane (it needs new
frames on both ends). Measure the real path first: `--remote ... --stripes 2`.

## 4. Draft model while the round trips are in flight (`engine_draft_ahead`)

End to end, `qwen2.5-0.5b-instruct`, `speculation="engine"`, `spec_rows=3`, provider on the same 4 vCPUs, the 0.5B
pack as its own draft model on torch (so nearly every guess holds; a real draft model guesses less often):

| | draft model between rounds | `engine_draft_ahead` | head and lookup only |
|---|---|---|---|
| draft work between two rounds | 165 ms | 6.4 ms | 2.1 ms |
| round to round (p90) | 462 ms | 393 ms | 326 ms |
| tokens/s | 5.70 | 6.42 | 4.27 |
| rounds the answers took (3 answers of 40 tokens) | 60 | 64 | 120 |

Why it is not simply "the same drafts, earlier": the next chain needs the round's outcome. Drafting again when the
guess was wrong would make the gap between rounds depend on the text, visible to the provider, so a missed guess
gets no draft-model chain (the head and the lookup fill the round). For that reason it is offered for the engine
only, not for `"draft"` / `"tree"`. Tokens stay bit-identical (tests). Not measured at 7B.

## 5. Client between trips

At 7B widths, native decode driver, one row, realistic weight norms (`client_between_trips_7b_shapes.json`):

| microseconds per trip | prepare | finish | float ops | sum |
|---|---|---|---|---|
| qkv | 33 | 14 | 25 | 73 |
| o | 28 | 12 | 2 | 42 |
| gate_up | 26 | 54 | 42 | 122 |
| down | 91 | 12 | 2 | 105 |
| mean | | | | 87 |

All on one thread. Outside the trips a token costs about 2.5 ms more here (head trip, sampling, Python): 22 us per
trip at 113 trips.

| condition | client work per trip | wait per trip | token (9 trips) |
|---|---|---|---|
| quiet | 85-87 us | 485 us | 7.0 ms |
| a factory stand-in on 3 of 4 CPUs | 96 us | 474 us | 7.1 ms |
| the stand-in on all 4 CPUs | 130 us | 742 us | 11.6 ms |
| `PGW_TRIP_SPLIT=2` / `3` | 101 / 102 us | 484 / 492 us | |
| leases prepared ahead on this path (tried, not kept) | 86 us | 683 us | 8.7 against 8.7-8.9 ms |

So: a decode thread that shares its cores with the mask factory loses half again of its own time and, worse, its
spin; `PGW_TRIP_SPLIT` does not pay on this machine; keep the factory off a few cores.

The native driver and speculation (`sdk_05b_end_to_end.json`, 0.5B, 3 rows): `speculation="draft_head"` left the
driver because it reads the last hidden state. It now stays on it: client work 213 -> 141 us per trip, round
298 -> 272 ms, client CPU 70 -> 53 ms per token, the same tokens per round (1.258). At 7B shapes with one row the
driver is worth 45 us per trip. Rounds with a token tree (`"engine"`, `"tree"`) still leave it; tree attention in
the driver was not attempted.

## What to set on a live run

| where | setting | why |
|---|---|---|
| both pods | rebuild `pgw_fast` from this tree (`python rust/tools/build_fast.py`) | the lane changes are native |
| client | `PGW_LANE_SPIN_AUTO_US=4000` | at 400 the client never spins for a reply that takes longer than 400 us |
| provider | `PGW_SERVICE_LANE_READ_SPIN_US=1000` | no wake-up for the next request or inside its body |
| client | `PGW_MASK_THREADS` at most the physical cores minus 4 (12 on a 16-core, 32-vCPU machine) | the decode thread needs a whole core |
| client | leave `PGW_TRIP_SPLIT` unset | slower here |
| speculation, if used | `speculation="engine"`, `spec_rows=2`, `engine_draft_model=True`, `engine_draft_ahead=True`; or `"draft_head"` | chains run on the driver; the draft model costs no time between rounds |

## Not done, not tested

* Nothing was run on the live pods, at 7B weights or on a GPU. The spin settings are untested where they matter.
* Striping in the lane, tree attention in the native driver, a socket-buffer option for the lane.
* `engine_draft_ahead` at 7B with the llama.cpp draft (no GGUF on this machine; its tests ran with torch draft
  models and a stand-in source).
