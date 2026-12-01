#!/bin/bash
# Where the client's time between trips goes: (1) benchmarks/decode_cpu_bench.py --lane-proc on this machine alone,
# (2) a py-spy --native sample of the live client while it decodes against the provider of PEER, with disk and CPU
# counters around it. Vars: PEER, MODEL, NAME, CACHE (default /workspace/pgw-client), TOKENS (800), DURATION (30 s), CPU_BENCH (1), plus any PGW_*.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
out="$PGW_JOB_RESULT_DIR/profile-$NAME"; mkdir -p "$out"
/opt/pgw/bin/pip install -q py-spy pytest >/dev/null 2>&1 || echo "py-spy not installed"
if [ "${CPU_BENCH:-1}" = 1 ]; then
  timeout 400 $py benchmarks/decode_cpu_bench.py --preset 7b --layers 28 --tokens 32 --repeat 3 --lane-proc --masked-head \
      --prime --breakdown --workdir /dev/shm/pgw-dec --json "$out/decode_cpu_bench.json" > "$out/decode_cpu_bench.txt" 2>&1
  echo "decode_cpu_bench rc $?"; tail -25 "$out/decode_cpu_bench.txt"
  rm -rf /dev/shm/pgw-dec
fi
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 600 || exit 1
export PGW_API_KEY="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$pf")"
$py deploy/aws/sdk_bench.py --model "$MODEL" --tokens "${TOKENS:-800}" --runs 1 --spec off --conc 1 --stages spec \
    --prompts chat --mask-scheme plain --mask-store-gb "${STORE_GB:-20}" --cache "${CACHE:-/workspace/pgw-client}" \
    --out "$out/sdk" > "$out/bench.log" 2>&1 &
bpid=$!
for i in $(seq 120); do grep -q "stage spec off" "$out/bench.log" 2>/dev/null && break; sleep 1; done
# wait until the decode thread (pgw-engine-plain_0) has been busy for 6 s in a row: then the measured stream runs
busy=0
for i in $(seq 600); do
  tid="$(grep -l "pgw-engine-plai" /proc/$bpid/task/*/comm 2>/dev/null | head -1 | cut -d/ -f5)"
  if [ -n "$tid" ]; then
    a=$(awk '{print $14+$15}' /proc/$bpid/task/$tid/stat 2>/dev/null || echo 0); sleep 1
    b=$(awk '{print $14+$15}' /proc/$bpid/task/$tid/stat 2>/dev/null || echo 0)
    if [ $((b - a)) -ge 50 ]; then busy=$((busy + 1)); else busy=0; fi
    [ "$busy" -ge 6 ] && break
  else sleep 1; fi
done
echo "decode thread busy after $i s"
cat /proc/diskstats > "$out/diskstats-a.txt"; cat /proc/pressure/io > "$out/pressure-io-a.txt" 2>/dev/null; grep -E "^(Cached|Dirty|Writeback|MemFree|MemAvailable)" /proc/meminfo > "$out/meminfo-a.txt"
top -H -b -n 2 -d 5 -p "$bpid" | tail -40 > "$out/top-threads.txt" &
/opt/pgw/bin/py-spy record --native --threads --rate 500 --duration "${DURATION:-30}" --format raw -o "$out/pyspy.raw" --pid "$bpid" > "$out/pyspy.log" 2>&1
echo "py-spy rc $?"
cat /proc/diskstats > "$out/diskstats-b.txt"; cat /proc/pressure/io > "$out/pressure-io-b.txt" 2>/dev/null; grep -E "^(Cached|Dirty|Writeback|MemFree|MemAvailable)" /proc/meminfo > "$out/meminfo-b.txt"
wait "$bpid"
$py deploy/aws/summarize.py "$out/sdk/results.json"
$py deploy/aws/pyspy_top.py "$out/pyspy.raw" | tee "$out/pyspy-top.txt" | head -90
$py - "$out" <<'PY'
import sys
d = sys.argv[1]
def rd(f):
    o = {}
    for line in open(f):
        p = line.split()
        if p[2].startswith(("nvme", "xvd", "sd")) and not p[2][-1:].isdigit() or p[2].endswith("n1"):
            o[p[2]] = (int(p[5]), int(p[9]), int(p[12]))  # sectors read, sectors written, ms doing I/O
    return o
a, b = rd(d + "/diskstats-a.txt"), rd(d + "/diskstats-b.txt")
for k in b:
    if k in a:
        print(f"disk {k} over the ~21 s sample: read {(b[k][0]-a[k][0])*512/1e6:.0f} MB, written {(b[k][1]-a[k][1])*512/1e6:.0f} MB, busy {(b[k][2]-a[k][2])} ms")
PY
cat "$out/pressure-io-b.txt" 2>/dev/null; cat "$out/meminfo-b.txt"; cat "$out/top-threads.txt" | head -30
gzip -f "$out/pyspy.raw"
