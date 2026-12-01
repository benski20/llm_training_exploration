#!/bin/bash
# Where the local mask factory's time goes while the client does not decode: deploy/aws/mask_rate.py in the
# background and a py-spy --native sample of its factory child process(es), with per-thread CPU from top.
# Vars: PEER, MODEL, NAME, SECONDS_ (100), DURATION (25), STORE_GB (16), EXTRA (e.g. --preview), plus any PGW_*.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
/opt/pgw/bin/pip install -q py-spy >/dev/null 2>&1 || echo "py-spy not installed"
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 600 || exit 1
export PGW_API_KEY="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$pf")"
out="$PGW_JOB_RESULT_DIR/maskprofile-$NAME"; mkdir -p "$out"
# shellcheck disable=SC2086
$py deploy/aws/mask_rate.py --model "$MODEL" --cache "${CACHE:-/workspace/pgw-client}" --seconds "${SECONDS_:-100}" \
    --mask-store-gb "${STORE_GB:-16}" ${EXTRA:-} --json "$out/mask_rate.json" > "$out/mask_rate.log" 2>&1 &
mpid=$!
sleep 40   # warm-up and the first small segments
kids="$(pgrep -P "$mpid" | tr '\n' ' ')"
echo "client $mpid, children: $kids"
ps -o pid,nlwp,pcpu,rss,args -p "$mpid" $kids | cut -c1-200 | tee "$out/ps.txt"
i=0
for k in $kids; do
  i=$((i + 1))
  top -H -b -n 2 -d 5 -p "$k" | tail -45 > "$out/top-threads-$i.txt" &
  /opt/pgw/bin/py-spy record --native --threads --rate 200 --duration "${DURATION:-25}" --format raw -o "$out/pyspy-$i.raw" --pid "$k" > "$out/pyspy-$i.log" 2>&1 &
done
cat /proc/diskstats > "$out/diskstats-a.txt"
wait "$mpid"; wait
cat /proc/diskstats > "$out/diskstats-b.txt"
tail -3 "$out/mask_rate.log" | cut -c1-600
for f in "$out"/pyspy-*.raw; do
  [ -s "$f" ] || continue
  $py deploy/aws/pyspy_top.py "$f" | tee "${f%.raw}-top.txt" | head -60
  gzip -f "$f"
done
head -25 "$out"/top-threads-1.txt 2>/dev/null
exit 0
