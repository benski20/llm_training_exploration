#!/bin/bash
# The plain mask factory's product kernel at model shapes on this machine (benchmarks/factory_kernel_bench.py),
# with no client or factory running. Vars: NAME, ARGS (default: --threads 12,24 --slots 128,256
# --backends auto,cpu_int8,cpu_native,cpu_f64).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
pkill -f pgw.sdk._factory_child || true
out="$PGW_JOB_RESULT_DIR/kernelbench-${NAME:-x}"; mkdir -p "$out"
{ lscpu | grep -E "Model name|^CPU\(s\)"; grep -o -w -E 'avx512f|amx_tile|amx_int8|avx512_vnni|avx_vnni' /proc/cpuinfo | sort -u | tr '\n' ' '; echo; } | tee "$out/cpu.txt"
# shellcheck disable=SC2086
/opt/pgw/bin/python benchmarks/factory_kernel_bench.py ${ARGS:---threads 12,24 --slots 128,256 --backends auto,cpu_int8,cpu_native,cpu_f64} \
    --json "$out/kernel_bench.json" 2>&1 | tee "$out/out.txt"
exit "${PIPESTATUS[0]}"
