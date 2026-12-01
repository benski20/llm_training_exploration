#!/bin/bash
# One client-only benchmark script of the bundle with no client or factory running, output kept verbatim.
# Vars: SCRIPT (e.g. benchmarks/factory_segment_bench.py), ARGS, NAME, TIMEOUT (900), plus any PGW_*.
# "{out}" in ARGS is replaced by the job's result directory.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
pkill -f pgw.sdk._factory_child || true
/opt/pgw/bin/pip install -q pytest >/dev/null 2>&1 || true   # benchmarks/decode_cpu_bench.py imports tests.conftest
out="$PGW_JOB_RESULT_DIR/$(basename "$SCRIPT" .py)-${NAME:-x}"; mkdir -p "$out"
args="${ARGS:-}"; args="${args//\{out\}/$out}"
env | grep -E "^PGW_(FACTORY|RINGMM)" | tee "$out/env.txt"
# shellcheck disable=SC2086
timeout "${TIMEOUT:-900}" /opt/pgw/bin/python "$SCRIPT" $args 2>&1 | tee "$out/out.txt"
rc=${PIPESTATUS[0]}
df -h / /dev/shm | tail -2
exit "$rc"
