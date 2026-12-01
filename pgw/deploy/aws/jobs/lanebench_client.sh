#!/bin/bash
# The lane path test without a model, client side. Vars: PEER (a lane-bench bundle), HOST (provider private
# address), NAME, ARGS (lane_token_bench.py arguments, e.g. "--gap-us 162 --spin-auto-us 4000").
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
f="/workspace/lane-bench-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$f" 600 || exit 1
chmod 600 "$f"
out="$PGW_JOB_RESULT_DIR/lanebench-$NAME"; mkdir -p "$out"
$py benchmarks/lane_token_bench.py --remote "$f" --host "$HOST" ${ARGS:-} --label "$NAME" --out "$out/summary.jsonl" 2>&1 | tee "$out/out.txt" | tail -40
