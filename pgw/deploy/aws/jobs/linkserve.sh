#!/bin/bash
# Link test, serving side (needs only python3): net_probe.py and iperf3 servers, address and nonce to PEER.
# Vars: BUNDLE, PEER.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
mkdir -p /opt/link && cd /opt/link
python3 "$PGW_AGENT" get "$BUNDLE" b.tgz && tar xzf b.tgz deploy/aws/net_probe.py && rm b.tgz
python3 -c 'import secrets; print(secrets.token_hex(16))' > nonce.hex
ip="$(hostname -I | awk '{print $1}')"
setsid nohup python3 deploy/aws/net_probe.py serve --port 8445 --nonce-file nonce.hex --seconds 86400 >/dev/null 2>&1 &
python3 -c 'import json,sys; print(json.dumps({"host": sys.argv[1], "netprobe_port": 8445, "netprobe_nonce": open("nonce.hex").read().strip()}))' "$ip" > peer.json
python3 "$PGW_AGENT" put "$PEER" peer.json
timeout 300 cloud-init status --wait >/dev/null 2>&1 || true
(apt-get -o DPkg::Lock::Timeout=300 update -qq && apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends iperf3 >/dev/null && iperf3 -s -D) || echo "no iperf3"
echo "link server up at $ip"
