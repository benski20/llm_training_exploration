# Latency, peering and GPU sites: cutting the RTT a consumer client sees

Status: plan (2026-11). Numbers are **modelled** with `benchmarks/wan_model.py` unless marked **measured**. Out of
scope by decision: TEEs, relay VMs or third parties that see plaintext, GPUs inside ISP networks, client-held
weights, speculation as a latency fix.

## 1. Why RTT is the product

Decode is `trips x (RTT + o) + device + serialisation`. 7B fused2 is 57 trips per token and moves ~16 MB
(K56, ~7 bytes per element: 5.8 MB up, 10.3 MB down). So each millisecond of RTT costs 57 ms per token, and the
access link's bandwidth caps the rest: 1 Gbit/s alone costs ~130 ms per token (7B caps near ~6 tok/s even at
0.5 ms); 10 Gbit/s at 0.5 ms gives ~18 tok/s.

## 2. Where consumer RTT comes from

| component | typical RTT share | lever |
|---|---|---|
| Access technology: FTTH (GPON/XGS-PON) | 1-3 ms | none (fibre is already good); XGS-PON helps bandwidth |
| Access: DOCSIS 3.x request-grant upstream scheduling | 5-15 ms idle; Comcast reports 13-17 ms baseline idle for its DOCSIS link [1] | Low-Latency DOCSIS (LLD/L4S) removes *queueing*, not the request-grant floor |
| Access: 5G / FWA | 10-30 ms, high jitter | little |
| Home Wi-Fi | 1-4 ms idle, 10-100 ms when busy/contended | cable; Wi-Fi 6/7 with low-latency modes |
| Queueing (bufferbloat) in modem/CMTS/router | 0 idle, +20 to +500 ms under load | SQM (cake/fq_codel), L4S, our pacing (section 7) |
| Routing detours (ISP hands traffic to a transit in another city) | +2 to +30 ms | peering in the user's metro (section 3) |
| Distance | ~1 ms RTT per 100 km of fibre path (light in glass ~200 km/ms one way), path 1.5-2x the great-circle | GPU sites per metro (section 5) |

The access floor (fibre ~1-2 ms, cable ~13 ms) is outside our control; everything below it in the table is ours to
fix, and it is where most of the excess sits today.

## 3. IXP peering with the big eyeball ISPs

Goal: traffic from the user's ISP enters our network **in the same metro**, over a direct or IXP path. Transit
via another city is avoided.

* **Process.** Get an ASN and a /24 + /48 (RIR). Publish a PeeringDB record (org, network, facility, IX ports,
  an open peering policy). Then ask each eyeball ISP for a session on the route servers, or a bilateral one. Big
  eyeballs (Comcast, Charter, AT&T, Deutsche Telekom, Orange, BT) often peer selectively. Some only peer at
  private interconnects (PNIs) once the traffic justifies it. Route-server peering gets most of the mid-size
  ISPs on day one.
* **Which IXPs (first wave).** EU: DE-CIX Frankfurt, AMS-IX Amsterdam, LINX London, France-IX Paris. US: Equinix
  IX Ashburn / Chicago / San Jose / Dallas, NYIIX/DE-CIX New York, Any2/LA-IX Los Angeles, SIX Seattle. APAC:
  JPNAP/JPIX Tokyo, Equinix Singapore, IX Australia Sydney.
* **Cost (rough).** AMS-IX currently lists 3,240 EUR/month for a 100GE port and 650 EUR for 10GE (12-month
  term) [2]. Other large IXPs are of the same order (an estimate: we did not check their rate cards). Add a
  colocation rack (1-3 kEUR/month), cross-connects (~200-400 EUR/month each), and a router pair. A PNI to one
  eyeball ISP is a cross-connect plus their port fees.
* **What it buys (estimate).** It removes routing detours of 2-30 ms for users whose ISP would otherwise hand off
  in another city. At 1G fibre that turns e.g. 5 ms into 2 ms, ~2.3 -> ~3.9 tok/s (table, section 6).

## 4. Steering each user to the nearest GPU metro

* **Anycast** of the service's frontend prefix from every site. BGP picks the "closest" by AS path, which is often
  not the lowest-RTT site, and a route flap moves an established session. So use anycast only for the first
  contact, then pin the lane to a unicast site address.
* **Geo-DNS / latency-measured steering (recommended).** The client measures TCP-connect RTT to every site's
  unicast address (the line check in `pgw sdk netcheck` already does the measurement; `pgw.sdk.regions` holds
  the site list) and picks the lowest. Measured RTT is more accurate than any GeoIP database, and the client
  needs no new trust: every site serves the same masked protocol under the same key and pins.
* No relay or third party sees anything new. The lane stays end-to-end TLS from the client to the GPU site.

## 5. Which metros first

Pick the metros where the most fibre users are within ~300 km of fibre path (+3 ms) and where the big IXPs are:

1. **Frankfurt** (DE-CIX; DE, AT, CH, Benelux edge), 2. **Amsterdam** (AMS-IX; NL, BE, the UK spill-over),
3. **London** (LINX), 4. **Ashburn / N. Virginia** (US East, the largest US interconnect), 5. **Chicago**,
6. **San Jose / Bay Area**, 7. **Dallas**, 8. **Paris**, 9. **Tokyo**, 10. **Seoul** (high FTTH and 10G share).

Fibre share and 10G plans matter more than population. 10G retail plans (Korea, Japan, parts of FR/CH/US) are
where 7B can get past ~10 tok/s. On 1G, RTT gains are capped by the ~130 ms of serialisation per token.

## 6. Modelled tok/s per scenario (7B and 32B, fused2, K56 ~7 B/element, 1 row, o = 0.15 ms, prefilled stock)

`wan_model.pass_ms(model, rtt, down, up, fused=True, bpe=7)`. All rows are **modelled**, not measured.

| scenario | RTT ms | down / up Mbit | 7B tok/s | 32B tok/s |
|---|---|---|---|---|
| co-located 25G | 0.2 | 25000 / 25000 | 31.7 | 10.96 |
| fibre 10G wired, same metro, best | 0.5 | 10000 / 10000 | 17.7 | 6.45 |
| fibre 10G wired, same metro, typical | 1.5 | 10000 / 10000 | 8.8 | 3.52 |
| fibre 1G wired, 0.5 ms (best case) | 0.5 | 1000 / 1000 | 5.8 | 1.88 |
| fibre 1G wired, same metro | 2 | 1000 / 1000 | 3.9 | 1.38 |
| fibre 1G, wrong metro ~300 km / detour | 5 | 1000 / 1000 | 2.3 | 0.90 |
| fibre 1G over Wi-Fi 6 | 4 | 1000 / 600 | 2.5 | 0.92 |
| fibre 1G, region ~1000 km | 18 | 1000 / 1000 | 0.9 | 0.36 |
| fibre 1G, bufferbloat (+20 ms loaded) | 22 | 1000 / 1000 | 0.7 | 0.30 |
| cable 1G/50 classic | 12 | 1000 / 50 | 0.6 | 0.20 |
| cable 1G/50 with LLD (no queueing, floor ~13 ms) | 13 | 1000 / 50 | 0.6 | 0.20 |
| cable 2G/200 (DOCSIS 3.1 mid-split) | 12 | 2000 / 200 | 1.0 | 0.40 |
| 5G FWA 300/50 | 25 | 300 / 50 | 0.4 | 0.14 |

Reading: on cable the upload (50 Mbit: 0.9 s per token of upload alone) and the request-grant floor dominate.
LLD does not fix either for us; it only stops the *loaded* RTT from growing. Peering and metro sites matter most
for fibre users (the 2 -> 5 ms row is a 1.7x difference). 10G access is the only route to double-digit 7B tok/s.

## 7. Low-Latency DOCSIS and L4S status, and what the client does

* Comcast began LLD field trials in 2023 (with Apple, NVIDIA, Valve) [3]. It launched L4S on DOCSIS in Atlanta,
  Chicago, Colorado Springs, Philadelphia, Rockville and San Francisco in early 2025, with more markets announced
  [4]. The IETF deployment draft (Livingood, 2026) describes it as the first large-scale dual-queue deployment
  [1]. We found no current footprint figures.
* L4S needs a sender that marks ECT(1) and reacts to fine-grained ECN (TCP Prague, or QUIC stacks with L4S
  congestion control; Apple platforms enable L4S). Linux masks the ECN bits of `IP_TOS` on TCP sockets, so a
  client cannot request ECT(1) per socket. It follows from the congestion control. `PGW_LANE_CC=auto` picks
  `prague` when the kernel has it, else `bbr`.
* **Measured** (this repo, `benchmarks/pacing_bench.py`: two network namespaces, a kernel tbf shaper with a 300 ms
  FIFO at 20 Mbit up / 100 Mbit down, 10 ms base RTT through a user-space TUN delay line, 7B-fused2-sized trips
  of 102 KB up / 190 KB down, 6 s per variant). The UDP probe RTT stands for every other packet of the household:

| variant | trip ms mean / p95 | idle RTT | loaded RTT p50 / p95 | bytes |
|---|---|---|---|---|
| CUBIC, no pacing | 61.7 / 62.5 | 10.6 | 14.7 / 22.3 | identical |
| CUBIC + kernel pacing 0.95 x up + rx window clamp | 68.1 / 69.3 | 10.9 | 10.6 / 14.4 | identical |
| CUBIC + user-space pacer 0.95 x up | 67.7 / 68.3 | 10.8 | 10.6 / 14.9 | identical |
| BBR | 61.8 / 62.1 | 10.8 | 11.5 / 13.6 | identical |

  With a shallow 32 KB uplink buffer instead (a policer-like drop-tail): CUBIC 62.0 ms per trip with 8
  retransmits in total, pacing 68.2 ms and 0 retransmits. Loaded RTT showed the same pattern.

  Conclusion: one lane with strictly alternating trips does not build much standing queue, so pacing does not
  speed up our own trips. At 0.95x it costs ~10% of trip time, more than the nominal 5% (header overhead and the
  per-slice schedule), and it removes the extra 4-8 ms our bursts add to everyone else's RTT. BBR got most of that
  RTT benefit at no trip cost. So pacing stays **opt-in**. Nothing changes by default. The line check suggests
  `PGW_LANE_CC=bbr` or pacing only when it measures bufferbloat. The real fix for loaded RTT is SQM/L4S at the
  bottleneck, and the line check says so.

## 8. Plan

1. Ship `pgw sdk netcheck` (done, client side). Add the provider `/v1/netprobe` route (not done) so throughput is
   measured against the real endpoint.
2. ASN, PeeringDB, first two sites (Frankfurt, Ashburn): an IX port each, route-server sessions, and bilateral
   requests to the top 5 eyeball ISPs per country.
3. Client-side site selection by measured connect RTT. Anycast only for discovery.
4. Measure, don't model: collect RTT per ISP at our own sites (server-side TCP RTT from `ss`, no client
   telemetry), and order the next metros by the users' measured excess RTT.
5. Re-run `pacing_bench.py` with several concurrent lanes and with competing household traffic. Make pacing or
   BBR automatic only where that measures faster.

## Sources

1. [IETF draft-livingood-low-latency-deployment-16 (2026)](https://www.ietf.org/ietf-ftp/internet-drafts/draft-livingood-low-latency-deployment-16.html)
2. [AMS-IX pricing](https://www.ams-ix.net/ams/pricing)
3. [Comcast: industry's first Low Latency DOCSIS field trials](https://corporate.comcast.com/stories/comcast-kicks-off-industrys-first-low-latency-docsis-field-trials)
4. [RCR Wireless: Comcast L4S (Jan 2025)](https://rcrwireless.com/20250129/uncategorized/comcast-l4s)
