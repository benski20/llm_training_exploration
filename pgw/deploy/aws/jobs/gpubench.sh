#!/bin/bash
# The GPU alone at one model's linear shapes (benchmarks/provider_trip_anatomy.py; random int8 weights), next to an
# idle provider or without one. Vars: NAME, PRESET (7b | 32b), ARGS (e.g. "--sweep --quick --rows 1" or
# "--prefetch --rows 1 --layers 3 --caps-mb 0,80,160,320"), TIMEOUT (seconds, default 1500), MARK (optional: a peer
# object written at the end, for a client's waitfor.sh).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
out="$PGW_JOB_RESULT_DIR/gpubench-$NAME"; mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu --format=csv | tee "$out/gpu-before.csv"
# shellcheck disable=SC2086
timeout "${TIMEOUT:-1500}" /opt/pgw/bin/python benchmarks/provider_trip_anatomy.py --preset "${PRESET:-7b}" ${ARGS:-} \
    --emit-table "$out/table.json" --json "$out/anatomy.json" 2>&1 | tee "$out/out.txt" | tail -80
rc=${PIPESTATUS[0]}
if [ -n "${MARK:-}" ]; then echo "$rc" > /tmp/gpubench-mark; python3 "$PGW_AGENT" put "$MARK" /tmp/gpubench-mark; fi
exit "$rc"
