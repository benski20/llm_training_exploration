#!/bin/bash
# The automatic same-zone profile on a real network card: what `pgw sdk setup --verbose` says, whether interrupt
# coalescing and busy polling really change while a client runs with no manual tune step, and whether they come
# back when it stops. Vars: PEER, MODEL, CACHE (/workspace/pgw-client), EXTRA_ENV_PREVIEW (1: PGW_SDK_PREVIEW_MODELS).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current PATH="/opt/pgw/bin:$PATH"
py=/opt/pgw/bin/python
out="$PGW_JOB_RESULT_DIR/profilecheck"; mkdir -p "$out"
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
export PGW_API_KEY="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$pf")"
[ "${EXTRA_ENV_PREVIEW:-1}" = 1 ] && export PGW_SDK_PREVIEW_MODELS="$MODEL"
dev="$(ip -o route get 10.255.255.255 | sed -E 's/.* dev ([^ ]+).*/\1/')"
state() {
  echo "== $1 ($(date -u +%H:%M:%S)) device $dev"
  ethtool -c "$dev" | grep -E "Adaptive|^rx-usecs:|^tx-usecs:"
  sysctl net.core.busy_read net.core.busy_poll
  pgrep -af "hold-idle|pgw-dma-holder" | cut -c1-120 || true
}
state "before setup" | tee "$out/state.txt"
c="${CACHE:-/workspace/pgw-client}"
pgw sdk setup --model "$MODEL" --cache-dir "$c/c" --state-dir "$c/s" --verbose > "$out/setup.txt" 2>&1
echo "pgw sdk setup rc $?"
grep -i -n -E "coalesc|busy poll|profile|idle|same-zone|round trip|WARNING" "$out/setup.txt" | cut -c1-400
state "after setup" | tee -a "$out/state.txt"
# a client with the automatic profile (no PGW_PROFILE, no manual tune): the settings while it runs and after it stops
$py deploy/aws/mask_rate.py --model "$MODEL" --cache "$c" --seconds 40 --mask-store-gb 16 --preview > "$out/client.log" 2>&1 &
cpid=$!
sleep 30
state "while a client runs" | tee -a "$out/state.txt"
wait "$cpid"; echo "client rc $?"
grep -i -E "coalesc|busy poll|profile" "$out/client.log" | head -5 | cut -c1-300
sleep 3
state "after the client stopped" | tee -a "$out/state.txt"
exit 0
