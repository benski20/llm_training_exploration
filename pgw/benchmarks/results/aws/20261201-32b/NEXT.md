# Prepared, not run: the next two tests on the third pair

Both wait for the owner's one-click test (they would disturb the provider it uses, or take the 32 Standard vCPUs its
server needs). `A="python3 deploy/aws/awsrun.py"` with `PGW_AWS_OWNER=eng32`; the provider instance is `g4` (L40S,
us-east-2b), bundle name `bundle-16` (the only name these instances know: publish code with
`$A bundle --replace bundle-16`). Peer names from `peer-21` on are free; delete one with `$A peer-rm` before reuse.

## 1. Does a long-running client recover when the provider restarts under it?

The owner's kit fell from 23 to about 7 tokens/s when only its provider was updated while `pgw sdk serve` kept
running. Old client against new provider is not the cause (a 06c08ff client gave 23.97 tokens/s on the native lane
against an e40fc1f provider). `jobs/serve_restart.sh` starts `pgw sdk serve` once, measures 7B through its
OpenAI-compatible port, lets the provider job restart the service (same pack, same state, same keys), and
measures the same process again, at once and 60 s later, with `pgw sdk status` and the client's log lines.

```bash
$A launch c13 --type c8i.8xlarge --az us-east-2b --ttl-min 120 --max-usd 4 --budget-usd 60   # else c7i.8xlarge
$A job c13 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-16 --var ROLE=cpu
$A job c13 deploy/aws/jobs/serve_restart.sh --var PEER=peer-14 --var MODEL=qwen2.5-7b-instruct \
    --var MARK=peer-21 --var PEER2=peer-22 --var PGW_PROFILE=same-zone
$A job g4 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-7b-instruct --var PEER=peer-22 --var AFTER=peer-21 \
    --var 'SERVICE_ENV={"PGW_PLATFORM_ENABLED": "1", "PGW_SERVICE_LANE_PREFETCH": "1", "PGW_SERVICE_LANE_ZERO_COPY": "1", "PGW_SERVICE_LANE_READ_SPIN_US": "1000"}'
$A wait c13 --timeout 600        # "before", "during-restart", "after-restart", "after-restart-plus-60s" lines
```

Read: tokens/s before and after; whether "after-restart" answers at all; in the status dump, lane transport and
native flags before and after; in the client log, lines about the lane, reconnects and fallbacks. If the client
stays slow until restarted, that is a product defect. `peer-14` is the provider's current connection file (7B,
platform on). The restart changes the provider's process, not its address, keys or pack.

## 2. A network-optimised client beside the ordinary one

Question: is the lane's "bytes" part wire time at the client's bandwidth (c7i.8xlarge 12.5 Gbit, c8i.8xlarge 15 Gbit;
the client's ENA counters showed inbound allowance events during a decode, the provider's none)?

```bash
$A launch c14 --type c7in.8xlarge --az us-east-2b --ttl-min 120 --max-usd 5 --budget-usd 60   # else c6in.8xlarge
$A job c14 deploy/aws/jobs/setup.sh --var BUNDLE=bundle-16 --var ROLE=cpu
# the provider back on 32B (its pack is on g4's disk: about 4 minutes), then 14B the same way
$A job g4 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-32b-instruct --var PEER=peer-23 \
    --var 'SERVICE_ENV={"PGW_SERVICE_LANE_READ_SPIN_US": "1000", "PGW_SERVICE_LANE_PREFETCH": "1", "PGW_SERVICE_LANE_ZERO_COPY": "1"}'
for c in c13 c14; do      # one client at a time: the second waits for the first's DONE marker
  $A job $c deploy/aws/jobs/bench.sh --var PEER=peer-23 --var MODEL=qwen2.5-32b-instruct --var NAME=32b-$c \
      --var SPEC=off --var STAGES=setup,spec --var PROMPTS=chat --var TOKENS=64 --var RUNS=3 --var STORE_GB=12 \
      --var 'EXTRA=--preview --max-fill-slots 400' --var PGW_PROFILE=same-zone --var PROBE=1 --var TIMEOUT=2400
done
```

Run the two clients one after the other (not at once: one GPU), then the same with `qwen2.5-14b-instruct`
(`STORE_GB=12`, `CACHE=/workspace/pgw-client14`). Compare lane ms per token, `lane_blocked_frac`, the link lines of
`PROBE=1` (one-flow and four-flow Gbit/s, 64-byte round trip) and `ethtool -S <dev> | grep allowance` before and
after each stage on both clients. Same provider, same head, same zone: only the client's NIC (and CPU: say which)
differs. Price of a c7in.8xlarge: $1.8144/h (from memory of the public list, not looked up today).

Quota: the two clients need 64 Standard vCPUs, so the owner's kit and stack must be gone first.
