# The lane's bytes at Qwen2.5-32B sizes: where the time goes and what was changed, 2026-12-01

Machine: 4 shared vCPUs (Xeon 2.3 GHz, AVX-512, VAES), 15 GB, kernel 6.18 **without `CONFIG_TLS`**, other agents'
jobs running (load 1-2.5 during the lane runs, 6 during the row-split runs). **Nothing here ran on AWS, on a GPU or
between two machines.** The lane is the real code on both ends (`pgw_fast.TripChannel`, `pgw_fast.LaneService`:
TLS 1.3, ticket, frames) between two processes over loopback; the device is a 150 us stand-in; message sizes are
32B's (257 trips, mean 42.9 KB up and 74.8 KB down, `gate_up` reply 221 KB, `down` request 110 KB) or 7B's.

Target of this work: 60 us per trip less lane time at 32B (15 ms per token). **Reached: about 4 us per trip at one
row on loopback (1 ms per token), 21 us at two rows.** The rest of this file says why the remainder is not in the
lane's CPU work and what to measure on the live pair.

Files: `base.jsonl` (the token bench before any change), `sweep.jsonl` (`--sweep` on loopback), `ab.py` (the
interleaved before/after runner used for every table below).

## 1. Where the lane's time goes

Loopback, 32B sizes, one row, before any change (`lane_token_bench.py --model 32b --stub-us 150 --read-spin-us 1000
--spin-auto-us 4000`, 5 runs): round trip 8.7 us, bytes 27.5 us, lane beyond a plain exchange 35.7 us.

Per kind, TLS minus the plain exchange of the same bytes (us): `qkv` 13.6, `o` 11.4 (40 KB both ways), `down` 33
(130 KB), `gate_up` 53 (241 KB). So the lane's cost over plain TCP is per byte (about 0.22 us per KB here) with
next to nothing fixed: frames, ticket and sequence handling, the timeouts and the spin do not show.

The record path alone, in memory, one core (`PGW_BENCH_TLS_DIR=<ca.pem, server.pem, server.key> cargo test -p
pgw-lane --release record_path -- --ignored --nocapture`):

| message | rustls: seal + write | rustls: read + open | AEAD with one copy (seal) | AEAD into the destination (open) |
|---|---|---|---|---|
| 20 KB | 2.5 us | 3.2 us | 1.9 us | 3.0 us |
| 110 KB (`down` request) | 12.6 | 16.5 | 9.7 | 7.3 |
| 221 KB (`gate_up` reply) | 25.0 | 30.9 | 20.2 | 16.0 |

AES-256-GCM itself runs at 14.6 GB/s here (AWS-LC). What rustls adds, read from its source (0.23.46):

* send: each 16 KB record is copied into a new allocation and sealed there; the records leave in one `writev`
  (up to 64 per call). One copy and one allocation per record.
* receive: `read_tls` takes at most 4 KB per call into a buffer it zero-fills and regrows from 4 KB for every
  record; the record is opened in place, copied into a new allocation, and copied again into the caller's buffer.
  Three copies and an allocation per record. The lane already hands rustls whole `recv` batches from memory, so
  the socket is not read in 4 KB steps; the copies inside rustls cannot be avoided through its public API.
* rustls's unbuffered API saves one copy on receive and adds one on send (it seals into an allocation and then
  copies into the caller's buffer): no gain, not built.

A record layer of our own on secrets taken out of rustls after the handshake (`dangerous_extract_secrets` /
`dangerous_into_kernel_connection`, the same step kernel TLS needs) would seal from the caller's buffer into the
wire buffer and open from the receive buffer into the destination: 56 -> 36 us for a 221 KB message, about
**10 us per trip at 32B on loopback** (2.6 ms per token), less on a real link where the receiver's work overlaps
the wire. **Not built**: it is new record-protection code (nonces, key updates after 2^24 records, alerts) and
that is a security decision.

## 2. What changed: long messages leave while they are sealed (commit d9684cb)

A message of more than 64 KB was sealed whole and then written. Now the first 32 KB are written as soon as their
records are sealed, then 64 KB, 128 KB, and so on (a 221 KB reply: 3 writes). The peer receives and opens the
first records while the rest is sealed. Same records, same bytes, same order (chunks are whole 16 KB records);
the provider's zero-copy reply path writes without blocking under the device lock and leaves what the socket does
not take for after the executor returns, as before. Switch: `PGW_LANE_TLS_STREAM=0` on the sending end (read when
a connection is made); the value is the first chunk in bytes.

`ab.py MODEL 7 --rows R --zero-copy off:PGW_LANE_TLS_STREAM=0 on:`, 7 interleaved rounds of 6 tokens, medians,
microseconds per trip (TLS lane, stub 150 us, provider zero-copy path as live):

| sizes, rows | before | after | `gate_up` | `down` | head trip |
|---|---|---|---|---|---|
| 32B, 1 | 215.8 | 211.7 | 255.5 -> 246.2 | 216.9 -> 213.7 | 666 -> 437 |
| 32B, 2 | 275.8 | 255.2 | 356.2 -> 328.2 | 279.5 -> 252.3 | 952 -> 848 |
| 7B, 1 | 207.6 | 197.2 | 231.6 -> 220.6 | 204.2 -> 196.6 | 656 -> 423 |
| 7B, 2 | 244.8 | 231.0 | 297.3 -> 276.4 | 241.2 -> 226.2 | 1239 -> 854 |

First chunk 16 / 32 / 64 KB at 32B: one row 218.6 / 215.3 / 214.4 against 217.8 off; two rows 272.3 / 261.4 /
264.2 against 287.0; four rows 400.2 / 403.9 / 417.5 against 428.0. 32 KB is the default.

Over the packet emulator (`--link wan`, 5 Gbit/s, MTU 9001) the runs scatter by 5-10 % and one kind at a time
shows 500 us stalls with and without the change (the emulator's two threads, both spinning ends and the TLS work
share 4 CPUs): no conclusion from it except the head trip (1930 -> 1600-1700 us).

## 3. The "bytes" part is the wire, not CPU (from the live results already in the tree)

`aws/20261201-useast2-7b/c1/job-017` and `c5/job-015` give the plain exchange per kind on the live pair. Minus the
64-byte round trip and the stub, 7B sizes:

| kind (KB up + down) | c7i client | c8i client |
|---|---|---|
| `o` (14 + 14) | 33 us | 49 us |
| `qkv` (14 + 18) | 37 | 63 |
| `down` (76 + 14) | 94 | 104 |
| `gate_up` (14 + 151) | 116 | 179 |
| head (14 + 608) | 263 | 323 |

That is roughly 30-45 us for any multi-packet exchange plus 0.4-1.0 us per KB (8-20 Gbit/s). On loopback the same
exchange costs 5-7 us fixed plus 0.13 us per KB (`sweep.jsonl`: the kernel's copies and nothing else). So of the
live 74 us of bytes per 32B trip about 15 us is CPU (copies, syscalls, checksums) and the rest is the path: the
rate matches the client instances' bandwidth (c7i.8xlarge 12.5 Gbit/s, c8i.8xlarge 15 Gbit/s; 118 KB at 15 Gbit/s
is 63 us), and striping over four connections gave nothing, which fits a limit on the instance, not on the
connection. Kernel TLS, `MSG_ZEROCOPY` or fewer copies cannot change that part.

What could: (a) instances with more bandwidth on both ends (c7in / c6in.8xlarge and g7e.2xlarge are 50 Gbit/s);
(b) the fixed 30-45 us, if it is a wait and not the path. One candidate for a wait is TCP autocorking
(`net.ipv4.tcp_autocorking`, on by default, not affected by `TCP_NODELAY`): the last, partial segment of a
message longer than one TSO burst is held until the transmit completion of an earlier segment arrives, which on
ENA is an interrupt moderated by `tx-usecs`. Loopback cannot show it (transmit completes at once).
**Unverified.**

## 4. Commands for the live pair

Both ends rebuilt from this tree (`python rust/tools/build_fast.py`; the provider too, `pgw-lane` changed).

```
# the path by message size, plain TCP, before and after each setting (fixed_us and us_per_kb per direction)
$A job g1 deploy/aws/jobs/lanebench_serve.sh --var PEER_SPIN=lb-spin --var PEER_NOSPIN=lb-nospin \
    --var MODEL=32b --var ZERO_COPY=1 --var STUB_US=150
$A job c1 deploy/aws/jobs/lanebench_client.sh --var PEER=lb-spin --var HOST=<provider> --var NAME=sweep-before \
    --var ARGS="--sweep --spin-auto-us 4000"
$A job g1 deploy/aws/jobs/tune.sh --var WHAT=autocork ; $A job c1 deploy/aws/jobs/tune.sh --var WHAT=autocork
$A job c1 deploy/aws/jobs/lanebench_client.sh ... --var NAME=sweep-autocork --var ARGS="--sweep --spin-auto-us 4000"

# streamed sends, one token's trips at 32B sizes: after (default) and before
$A job c1 deploy/aws/jobs/lanebench_client.sh --var PEER=lb-spin --var HOST=<provider> --var NAME=stream-on \
    --var ARGS="--gap-us 162 --spin-auto-us 4000"
$A job g1 deploy/aws/jobs/lanebench_serve.sh ... --var TLS_STREAM=0     # restart the stand-in provider
$A job c1 deploy/aws/jobs/lanebench_client.sh ... --var NAME=stream-off --var PGW_LANE_TLS_STREAM=0 \
    --var ARGS="--gap-us 162 --spin-auto-us 4000"
```

With the model: `PGW_LANE_TLS_STREAM=0` in the provider's `SERVICE_ENV` and as a client job variable is "before".

## 5. The other leads

| lead | finding |
|---|---|
| kernel TLS | not measurable here (no `CONFIG_TLS`; `/proc/sys/net/ipv4/tcp_available_ulp` lists only `mptcp`). It moves the AEAD into the kernel and saves the receive copies of section 1 at most; the kernel's AES-GCM is not faster than AWS-LC's. Not built |
| `MSG_ZEROCOPY` | would save the sender's kernel copy (part of the 0.13 us per KB of section 3) at the price of a completion notification per send; loopback copies anyway, so not measurable here. Not built |
| vectored writes, buffer sizes | one `writev` per message before, 3-4 by design now; one `recv` per 256 KB; socket buffers autotune (settled by the earlier lane work) |
| frames, ticket, sequence | no fixed cost visible (section 1) |
| thread hand-offs | none on either end: the provider's connection thread calls the device itself and spins for it (graph replay and the persistent worker); the client's decode thread calls the lane itself. The provider's lane path is native, no GIL |
| receive of trip N+1 during the device work of trip N | nothing to overlap: every byte of request N+1 depends on reply N |
| fewer reply bytes | values are capped at 2^27 (K32A12C27), so the low 29 bits of each masked element decode them exactly, and sending fewer bits tells the provider nothing. With the ring-format check (the default for masks the customer makes itself) the reply is checked mod 2^32 and a vector's soundness is K - 29 bits: a 29-bit reply leaves none. With the p31 check (it verifies the unmasked output) 29 bits would be exact and as sound, but save 9 % of the reply (7 KB per 32B trip, about 5 us of wire) against a 29-bit pack on the GPU and an unpack on the client. Dropped |
| row split, client CPU per trip (`lane_rowsplit_bench.py --providers 1,2,4 --spin-us 0 --spin-auto-us 0 --read-spin-us 0`, two interleaved runs each, load 6) | before 38-40 / 67-72 / 129-174 us at 1 / 2 / 4 providers; with streamed sends 44-53 / 59-81 / 128-148: no change that this box can show. One sealing per provider cannot be shared (each TLS session has its own keys); the requests already leave in one write per provider |

## Not done, not tested

* Nothing between two machines; the gain of streamed sends on a real link is expected to be larger than on
  loopback (the sender's sealing overlaps the wire) but is not measured.
* The record layer of section 1, kernel TLS, `MSG_ZEROCOPY`, `MSG_EOR` on the lane's writes (the per-socket way
  to switch autocorking off without root, if the experiment of section 4 shows a gain).
