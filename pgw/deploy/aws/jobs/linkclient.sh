#!/bin/bash
# Link test, measuring side: ping, net_probe.py (round trip, trip-sized exchanges, bulk TCP on 1 and 4 connections),
# iperf3 when available. Vars: BUNDLE, PEER, NAME.
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/link && cd /opt/link
python3 "$PGW_AGENT" get "$BUNDLE" b.tgz && tar xzf b.tgz deploy/aws/net_probe.py deploy/aws/link_summary.py && rm b.tgz
python3 "$PGW_AGENT" wait "$PEER" "peer-$PEER.json" 1800 || exit 1
host="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["host"])' "peer-$PEER.json")"
port="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["netprobe_port"])' "peer-$PEER.json")"
python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["netprobe_nonce"])' "peer-$PEER.json" > "nonce-$PEER.hex"
out="$PGW_JOB_RESULT_DIR/link-$NAME"; mkdir -p "$out"
ping -c 100 -i 0.05 -q "$host" > "$out/ping.txt" 2>&1; tail -2 "$out/ping.txt"
for i in 1 2 3; do
  python3 deploy/aws/net_probe.py client --host "$host" --port "$port" --nonce-file "nonce-$PEER.hex" --bulk-mb 2000 --count 2000 --json "$out/netprobe-$i.json" >/dev/null || echo "netprobe $i failed"
done
timeout 300 cloud-init status --wait >/dev/null 2>&1 || true
command -v iperf3 >/dev/null || (apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends iperf3 >/dev/null)
if command -v iperf3 >/dev/null; then
  for p in 1 4 8; do
    iperf3 -c "$host" -P "$p" -t 8 -J > "$out/iperf3-up-P$p.json" 2>/dev/null
    iperf3 -c "$host" -P "$p" -t 8 -R -J > "$out/iperf3-down-P$p.json" 2>/dev/null
  done
fi
python3 deploy/aws/link_summary.py "$out"
{ lscpu | grep -E "Model name|^CPU\(s\)"; uname -r; } > "$out/box.txt"
echo "link test done"
