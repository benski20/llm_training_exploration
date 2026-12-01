#!/bin/bash
# Quick exchange times (no bulk throughput) against the net_probe server of PEER. Vars: PEER, NAME.
set -uo pipefail
cd /opt/link 2>/dev/null || cd /opt/pgw-src/current
pf="/opt/link-peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 600 || exit 1
host="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["host"])' "$pf")"
port="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["netprobe_port"])' "$pf")"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["netprobe_nonce"])' "$pf" > "/opt/link-nonce-$PEER.hex"
out="$PGW_JOB_RESULT_DIR/link-$NAME"; mkdir -p "$out"
ping -c 200 -i 0.02 -q "$host" > "$out/ping.txt" 2>&1; tail -1 "$out/ping.txt"
for i in 1 2; do
  python3 deploy/aws/net_probe.py client --host "$host" --port "$port" --nonce-file "/opt/link-nonce-$PEER.hex" --bulk-mb 64 --count 4000 --json "$out/netprobe-$i.json" >/dev/null || echo "netprobe $i failed"
done
python3 deploy/aws/link_summary.py "$out"
