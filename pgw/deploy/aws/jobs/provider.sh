#!/bin/bash
# Start (or restart) the provider on the GPU instance and publish the client's connection file.
# Vars: MODEL, PEER, SERVICE_ENV (JSON object, optional).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
/opt/pgw/bin/python deploy/aws/aws_job.py provider --model "$MODEL" --peer "$PEER" --service-env "${SERVICE_ENV:-}"
rc=$?
for f in /workspace/run/provider-*.log; do tail -c 2000000 "$f" > "$PGW_JOB_RESULT_DIR/$(basename "$f")"; done
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv | tee "$PGW_JOB_RESULT_DIR/gpu.csv"
df -h / | tail -1
exit $rc
