#!/bin/bash
# The test kit's client instance: are the three services up, and a 20-token speed test through the TLS front door
# (awsrun.py demo-status runs this when the port is not open to the operator's machine). Vars: MODEL, PORT.
set -uo pipefail
cd /opt/pgw-src/current
D=/var/lib/pgw-demo
for u in pgw-serve pgw-chat pgw-door; do echo "$u: $(systemctl is-active "$u")"; done
fp="$(/opt/pgw/bin/python deploy/aws/demo_proxy.py cert --cert-dir "$D/tls" | sed -n 's/^certificate sha256 //p')"
/opt/pgw/bin/python deploy/aws/demo_check.py --base "https://127.0.0.1:${PORT:-443}" --token-file "$D/token" \
    --cert-sha256 "$fp" --model "$MODEL" --tokens 20
