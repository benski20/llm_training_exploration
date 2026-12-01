# Row split: what driving n provider connections costs the client (2026-12-01, no GPU)

`benchmarks/lane_rowsplit_bench.py`: the real lane code on both ends over loopback TLS at Qwen2.5-32B message
sizes (257 trips per token, mean 42.9 KB up and 74.8 KB down per trip for the whole reply), a stub in place of
each GPU (156 us per trip for one provider, 156 / n for each of n). One client thread drives all connections
(the default mode).

The box: 4 vCPUs shared with other jobs, load average 3 to 6 during every run. With `n` providers at least
`n + 1` processes are busy in a trip, so **wall times here are not a measurement of the row split**; only the
client's own CPU time per trip is.

## Client CPU per trip (`client_cpu.jsonl`)

`--providers 1,2,4 --repeat 5 --tokens 4 --spin-us 0 --spin-auto-us 0 --read-spin-us 0`: with the reply spin
off the client thread's CPU time is its work alone (encrypt and write the request once per provider, read and
decrypt the replies, the Python call).

| providers | client CPU per trip | per further provider | per token (257 trips) |
|---|---|---|---|
| 1 | 42.9 us | | 11.0 ms |
| 2 | 77.3 us | +34 us | 19.9 ms |
| 4 | 122.3 us | +26 us | 31.4 ms |

On loopback the sender's CPU time includes the kernel's delivery to the receiving socket, which a real network
card does not charge to the sender, so the figure per further provider is an upper bound for a real link. The
part of it spent before the last request has left (one more encryption and write of the request) delays that
provider's start; the reading of the replies overlaps the wait for the GPUs.

## Wall time (`wall_loaded.jsonl`), for the record only

`--providers 1,2 --repeat 9 --tokens 3` with the default spins, load average about 5. Medians: 362.8 us per
trip with one provider, 549.2 us with two (scatter from 144 to 1631 us between runs). The fastest runs: 246.7
us per trip with one provider (device 162.0, everything else 84.7) and 143.8 us with two (device 78.3,
everything else 65.5). An earlier run at load 3 (3 repeats, not kept) gave 234.6 us and 168.7 us. These say
that two connections can be driven without a longer trip when the processes get their cores; they do not say
by how much. With four providers this box has fewer cores than busy processes.

Not measured: the mode with a thread per further connection (`PGW_ROW_SPLIT_THREADS=1`) needs idle cores, which
this box did not have; and nothing here ran on a GPU or over a real network.
