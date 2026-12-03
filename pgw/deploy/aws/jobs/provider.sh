#!/bin/bash
# Start (or restart) the provider on the GPU instance and publish the client's connection file.
# Vars: MODEL, PEER, PUBLIC_HOST (optional: the address keys carry, e.g. the public address for clients in other accounts; the private one stays valid), SERVICE_ENV (JSON object, optional), SIGNUP (optional: a peer object that gets a sign-up link; SIGNUP_URL: the address in that link when a browser reaches the platform at another address than clients do, e.g. https://<public ip>:8442 (the web listener: the port browsers use, never 8443); SIGNUP_USES: sign-ups it allows, default 1), AFTER (optional: wait for this peer object first, e.g. the
# marker a client job writes with DONE=, so a restart does not cut a running measurement).
set -uo pipefail
if [ -n "${AFTER:-}" ]; then python3 "$PGW_AGENT" wait "$AFTER" /tmp/after-marker 7200 || exit 1; fi
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
/opt/pgw/bin/python deploy/aws/aws_job.py provider --model "$MODEL" --peer "$PEER" --service-env "${SERVICE_ENV:-}" --public-host "${PUBLIC_HOST:-}" --netprobe-port "${NETPROBE_PORT:-8445}" --signup-peer "${SIGNUP:-}" --signup-url "${SIGNUP_URL:-}" --signup-uses "${SIGNUP_USES:-1}"
rc=$?
for f in /workspace/run/provider-*.log; do tail -c 2000000 "$f" > "$PGW_JOB_RESULT_DIR/$(basename "$f")"; done
# the machine settings of the latency profile: the service is uid 10001 and cannot set them, so aws_job.py installs
# the product's root helper (pgw sdk hold-idle --install) before it starts the service
{
  echo "== root helper: $(systemctl is-active pgw-idle-hold 2>&1)"; journalctl -u pgw-idle-hold --no-pager -n 6 -o cat 2>/dev/null | cut -c1-240
  dev="$(ip -o route show default | sed -E 's/.* dev ([^ ]+).*/\1/' | head -1)"
  echo "== $dev"; ethtool -c "$dev" 2>/dev/null | grep -E "Adaptive|^rx-usecs|^tx-usecs"; sysctl net.core.busy_read net.core.busy_poll
  echo "== record"; cat /run/pgw/net-tune.json 2>/dev/null
  echo "== what the service logged"; grep -h "latency profile" /workspace/run/provider-*.log 2>/dev/null | tail -8 | cut -c1-400
} 2>&1 | tee "$PGW_JOB_RESULT_DIR/latency-profile.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv | tee "$PGW_JOB_RESULT_DIR/gpu.csv"
df -h / | tail -1
exit $rc
