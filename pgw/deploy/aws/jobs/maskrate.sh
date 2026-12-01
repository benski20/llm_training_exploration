#!/bin/bash
# Mask supply of this client while it does not decode (deploy/aws/mask_rate.py). Vars: PEER, MODEL, NAME,
# SECONDS_ (150), STORE_GB (16), THREADS (0: the library's default), EXTRA (e.g. --preview), plus any PGW_*.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 600 || exit 1
export PGW_API_KEY="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$pf")"
out="$PGW_JOB_RESULT_DIR/maskrate-$NAME"; mkdir -p "$out"
top -b -n 1 -d 1 | head -4 > "$out/top-before.txt"
# shellcheck disable=SC2086
$py deploy/aws/mask_rate.py --model "$MODEL" --cache "${CACHE:-/workspace/pgw-client}" --seconds "${SECONDS_:-150}" \
    --mask-store-gb "${STORE_GB:-16}" --mask-threads "${THREADS:-0}" ${EXTRA:-} --json "$out/mask_rate.json" 2>&1 | tail -30
rc=${PIPESTATUS[0]}
free -g | head -2; du -sh "${CACHE:-/workspace/pgw-client}"/c/* 2>/dev/null
exit "$rc"
