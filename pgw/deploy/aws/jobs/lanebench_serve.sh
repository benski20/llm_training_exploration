#!/bin/bash
# The lane path test without a model (benchmarks/lane_token_bench.py --serve-remote), provider side: two listeners,
# one with the read spin and one without; their bundle files go to PEER_SPIN and PEER_NOSPIN.
# Vars: PEER_SPIN, PEER_NOSPIN, READ_SPIN_US (1000), STUB_US (120), MODEL (7b | 32b: whose message sizes),
# ZERO_COPY (1: replies sealed from the device's buffer, as the live provider), TLS_STREAM (the provider's
# PGW_LANE_TLS_STREAM: unset = default, 0 = off; the client's own is set in its job's environment).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pkill -f "lane_token_bench.py --serve-remote" || true
[ -n "${TLS_STREAM:-}" ] && export PGW_LANE_TLS_STREAM="$TLS_STREAM"
extra="--model ${MODEL:-7b}"; [ "${ZERO_COPY:-0}" = 1 ] && extra="$extra --zero-copy"
mkdir -p /workspace/run && rm -f /workspace/run/lane-bench-*.json
setsid nohup $py benchmarks/lane_token_bench.py --serve-remote --bind 0.0.0.0 --port 9443 --plain-port 9444 \
    --bundle /workspace/run/lane-bench-spin.json --stub-us "${STUB_US:-120}" --read-spin-us "${READ_SPIN_US:-1000}" $extra \
    > /workspace/run/lane-bench-spin.log 2>&1 &
setsid nohup $py benchmarks/lane_token_bench.py --serve-remote --bind 0.0.0.0 --port 9453 --plain-port 9454 \
    --bundle /workspace/run/lane-bench-nospin.json --stub-us "${STUB_US:-120}" --read-spin-us 0 $extra \
    > /workspace/run/lane-bench-nospin.log 2>&1 &
for i in $(seq 60); do [ -s /workspace/run/lane-bench-spin.json ] && [ -s /workspace/run/lane-bench-nospin.json ] && break; sleep 1; done
sleep 1
python3 "$PGW_AGENT" put "$PEER_SPIN" /workspace/run/lane-bench-spin.json
python3 "$PGW_AGENT" put "$PEER_NOSPIN" /workspace/run/lane-bench-nospin.json
tail -3 /workspace/run/lane-bench-spin.log | cut -c1-200
