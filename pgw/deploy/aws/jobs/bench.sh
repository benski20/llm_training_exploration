#!/bin/bash
# The client library against the provider named by PEER. Vars: PEER, MODEL, NAME, SPEC, STAGES (default spec),
# TOKENS (64), RUNS (3), PROMPTS (chat,edit), STORE_GB (20), SCHEME (plain), EXTRA (more sdk_bench.py arguments),
# TIMEOUT (seconds: the run is interrupted after that; what it measured so far is kept),
# PROBE (1: rtt and net probes first), DONE (optional: a peer object written at the end, for a provider job's AFTER=); any PGW_* / OMP_* variable given with --var reaches the client process.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
j() { $py -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$pf" "$1"; }
export PGW_API_KEY="$(j key)"
out="$PGW_JOB_RESULT_DIR"
scheme="--mask-scheme ${SCHEME:-plain}"; [ "${SCHEME:-plain}" = default ] && scheme=""   # default: the library's own choice
if [ "${PROBE:-0}" = 1 ]; then
  $py deploy/runpod/rtt_probe.py "$(j url)" --ca-sha256 "$(j ca_sha256)" -n 300 > "$out/rtt.log" 2>&1; tail -5 "$out/rtt.log"
  j netprobe_nonce > /workspace/nonce.hex; chmod 600 /workspace/nonce.hex
  mkdir -p "$out/link"
  ping -c 100 -i 0.05 -q "$(j host)" > "$out/link/ping.txt" 2>&1; tail -2 "$out/link/ping.txt"
  for i in 1 2; do
    $py deploy/aws/net_probe.py client --host "$(j host)" --port "$(j netprobe_port)" --nonce-file /workspace/nonce.hex --bulk-mb 2000 --count 2000 --json "$out/link/netprobe-$i.json" >/dev/null
  done
  if command -v iperf3 >/dev/null; then for p in 1 4; do
    iperf3 -c "$(j host)" -P "$p" -t 8 -J > "$out/link/iperf3-up-P$p.json" 2>/dev/null
    iperf3 -c "$(j host)" -P "$p" -t 8 -R -J > "$out/link/iperf3-down-P$p.json" 2>/dev/null
  done; fi
  $py deploy/aws/link_summary.py "$out/link"
fi
${TIMEOUT:+timeout -s INT $TIMEOUT} $py deploy/aws/sdk_bench.py --model "$MODEL" --tokens "${TOKENS:-64}" --runs "${RUNS:-3}" --spec "$SPEC" --conc 1 \
    --stages "${STAGES:-spec}" --prompts "${PROMPTS:-chat,edit}" $scheme --mask-store-gb "${STORE_GB:-20}" \
    --cache "${CACHE:-/workspace/pgw-client}" --out "$out/sdk-$NAME" ${EXTRA:-}
rc=$?
[ -n "${TIMEOUT:-}" ] && { echo "bench rc $rc (124: stopped at the ${TIMEOUT} s limit)"; tail -3 "$out/sdk-$NAME/status.jsonl" 2>/dev/null | cut -c1-3000; nvidia-smi >/dev/null 2>&1; }
$py deploy/aws/summarize.py "$out/sdk-$NAME/results.json"
if [ -n "${DONE:-}" ]; then echo "$rc" > /tmp/done-marker; python3 "$PGW_AGENT" put "$DONE" /tmp/done-marker; fi
exit $rc
