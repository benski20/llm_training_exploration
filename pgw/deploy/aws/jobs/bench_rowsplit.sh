#!/bin/bash
# The client library against the providers of a row split (docs/sdk/row-split.md): one provider job per GPU
# instance, each started with SERVICE_ENV {"PGW_SERVICE_ROW_SHARD": "i/n", ...} and its own PEER object.
# Vars: PEERS (comma list of the providers' peer objects, any order), MODEL, NAME, SPEC, STAGES (default spec),
# TOKENS (64), RUNS (3), PROMPTS (chat,edit), STORE_GB (20), EXTRA (more sdk_bench.py arguments), TIMEOUT (seconds),
# PROBE (1: ping every provider first), DONE (optional: a peer object written at the end); any PGW_* / OMP_*
# variable given with --var reaches the client process (e.g. PGW_ROW_SPLIT_THREADS=1).
# The keys are read from the peer files into the environment of the bench process only; they are never printed.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
out="$PGW_JOB_RESULT_DIR"
j() { $py -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }
first=""; rest=""; n=0
IFS=',' read -ra peers <<< "${PEERS:?PEERS=peer-a,peer-b}"
for p in "${peers[@]}"; do
  pf="/workspace/peer-$p.json"
  python3 "$PGW_AGENT" wait "$p" "$pf" 5400 || exit 1
  chmod 600 "$pf"
  if [ -z "$first" ]; then first="$pf"; else rest="${rest:+$rest,}$(j "$pf" key)"; fi
  n=$((n + 1))
  if [ "${PROBE:-0}" = 1 ]; then
    mkdir -p "$out/link"
    ping -c 100 -i 0.05 -q "$(j "$pf" host)" > "$out/link/ping-$p.txt" 2>&1; tail -2 "$out/link/ping-$p.txt"
  fi
done
[ "$n" -ge 2 ] || { echo "a row split needs at least two providers (PEERS=peer-a,peer-b)"; exit 1; }
export PGW_API_KEY="$(j "$first" key)"
export PGW_ROW_PROVIDER_KEYS="$rest"
echo "row split over $n providers"
${TIMEOUT:+timeout -s INT $TIMEOUT} $py deploy/aws/sdk_bench.py --model "$MODEL" --tokens "${TOKENS:-64}" --runs "${RUNS:-3}" --spec "$SPEC" --conc 1 \
    --stages "${STAGES:-spec}" --prompts "${PROMPTS:-chat,edit}" --mask-scheme plain --mask-store-gb "${STORE_GB:-20}" \
    --cache "${CACHE:-/workspace/pgw-client}" --out "$out/sdk-$NAME" ${EXTRA:-}
rc=$?
[ -n "${TIMEOUT:-}" ] && { echo "bench rc $rc (124: stopped at the ${TIMEOUT} s limit)"; tail -3 "$out/sdk-$NAME/status.jsonl" 2>/dev/null | cut -c1-3000; }
$py deploy/aws/summarize.py "$out/sdk-$NAME/results.json"
if [ -n "${DONE:-}" ]; then echo "$rc" > /tmp/done-marker; python3 "$PGW_AGENT" put "$DONE" /tmp/done-marker; fi
exit $rc
