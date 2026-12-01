#!/bin/bash
# The client's own decode CPU on this machine, without a provider or a mask factory beside it
# (benchmarks/decode_cpu_bench.py --lane-proc: a stub service on the native lane), at 1, 2 and 3 rows with the
# per-stage breakdown. Vars: ROWS ("1 2 3"), PRESET / LAYERS (7b / 28), ARGS (more arguments).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
/opt/pgw/bin/pip install -q pytest >/dev/null 2>&1
for r in ${ROWS:-1 2 3}; do
  o="$PGW_JOB_RESULT_DIR/decode_cpu_bench-rows$r"
  timeout 420 /opt/pgw/bin/python benchmarks/decode_cpu_bench.py --preset "${PRESET:-7b}" --layers "${LAYERS:-28}" --tokens 32 --repeat 3 --lane-proc \
      --masked-head --prime --native-env --rows "$r" --breakdown --workdir /dev/shm/pgw-dec --json "$o.json" ${ARGS:-} > "$o.txt" 2>&1
  echo "rows $r rc $?"; tail -45 "$o.txt"
  rm -rf /dev/shm/pgw-dec
done
