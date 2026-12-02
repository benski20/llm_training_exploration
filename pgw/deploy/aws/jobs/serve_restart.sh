#!/bin/bash
# Does a LONG-RUNNING client (`pgw sdk serve`) come back to full speed by itself when the provider service is
# restarted under it? The client is started once, measured through its OpenAI-compatible endpoint, the provider
# job on the GPU instance restarts the service (same pack, same state: jobs/provider.sh with AFTER=<MARK> and a new
# PEER), and the SAME client process is measured again, without a restart.
# It prints, before and after: tokens/s through the endpoint ("<label>: median ... tokens/s"), the path the client
# is on ("path <label>: lane=open|down trip_engine=.. trip_native=.. decode_native=.. | N round trips on the lane,
# M on the slower channel | outages, recoveries | fallback reasons"; deploy/aws/serve_restart_report.py), the
# client's log lines about the lane, and one line "RESULT serve-restart: ... PASS|FAIL" (PASS: 60 s after the
# restart the same process answers at 0.8 of its earlier speed or better, every round trip on the lane, the native
# flags unchanged).
# One command (client role c1 and GPU role g1 set up with a bundle that has this script, the provider running and
# its connection file published as <peer>; A="python deploy/aws/awsrun.py"):
#   $A job c1 deploy/aws/jobs/serve_restart.sh --var MODEL=qwen2.5-7b-instruct --var PEER=<peer> --var MARK=sr-mark \
#     --var PEER2=sr-peer && $A job g1 deploy/aws/jobs/provider.sh --var MODEL=qwen2.5-7b-instruct --var PEER=sr-peer \
#     --var AFTER=sr-mark && sleep 900 && $A log c1 | grep -E "^(path|RESULT)|median|FAILED"
# Vars: PEER (the provider's connection file), MODEL, MARK (written when the first measurement is done: the
# provider job waits for it), PEER2 (the restarted provider's connection file: only waited for, its key is not
# used: the running client keeps its own), TOKENS (64), RUNS (3), SETTLE (15: seconds between the provider being
# back and the next measurement; the client re-establishes its lane by itself meanwhile), CACHE
# (/workspace/pgw-serve), plus any PGW_*.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current PATH="/opt/pgw/bin:$PATH"
py=/opt/pgw/bin/python
out="$PGW_JOB_RESULT_DIR/serve-restart"; mkdir -p "$out"
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
umask 077
$py -c 'import json,sys; open(sys.argv[2],"w").write(json.load(open(sys.argv[1]))["key"])' "$pf" /run/pgw-serve-key
umask 022
c="${CACHE:-/workspace/pgw-serve}"
pgw sdk setup --model "$MODEL" --api-key-file /run/pgw-serve-key --cache-dir "$c/c" --state-dir "$c/s" > "$out/setup.log" 2>&1
echo "setup rc $?"; grep -E "^(Ready|Connection|Machine|Warning)" "$out/setup.log" | cut -c1-200
setsid nohup pgw sdk serve --model "$MODEL" --port 8011 --api-key-file /run/pgw-serve-key --cache-dir "$c/c" --state-dir "$c/s" \
    > "$out/serve.log" 2>&1 &
spid=$!
for i in $(seq 120); do curl -fsS -m 3 -o /dev/null http://127.0.0.1:8011/healthz && break; sleep 2; done
measure() {  # label
  $py - "$1" "$MODEL" "${TOKENS:-64}" "${RUNS:-3}" <<'PY' | tee -a "$out/measure.txt"
import json, sys, time, urllib.request
label, model, tokens, runs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rates = []
for i in range(runs + 1):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Explain how a refrigerator works."}],
                       "max_tokens": tokens, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:8011/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); stamps = []
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                if line.startswith(b"data: ") and b'"content"' in line:
                    stamps.append(time.perf_counter())
    except Exception as exc:
        print(f"{label} run {i}: FAILED after {time.perf_counter() - t0:.1f} s: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
        continue
    if len(stamps) > 2:
        rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        print(f"{label} run {i}: {len(stamps)} chunks, first after {stamps[0] - t0:.2f} s, {rate:.2f} tokens/s while streaming", flush=True)
        if i:
            rates.append(rate)
if rates:
    print(f"{label}: median {sorted(rates)[len(rates) // 2]:.2f} tokens/s", flush=True)
PY
}
# the path the client is on, from its own status file: lane state, native flags, round trips on the lane and on the
# slower channel since the previous call, outages / recoveries, fallback reasons
path() {  # label
  sleep 3  # the client writes its status at the end of an answer (at most every 2 s)
  pgw sdk status --no-masks --json --cache-dir "$c/c" --state-dir "$c/s" 2>/dev/null \
    | $py deploy/aws/serve_restart_report.py path "$1" "$MODEL" "$out" | tee -a "$out/paths.txt"
}
path start
measure before
path before
python3 "$PGW_AGENT" put "$MARK" /dev/null 2>/dev/null || { echo done > /tmp/sr-mark; python3 "$PGW_AGENT" put "$MARK" /tmp/sr-mark; }
echo "marker written $(date -u +%H:%M:%S): the provider restarts now"
measure during-restart
path during-restart
python3 "$PGW_AGENT" wait "$PEER2" /tmp/peer2.json 3600 || echo "the restarted provider did not publish"
rm -f /tmp/peer2.json
echo "provider back $(date -u +%H:%M:%S)"
sleep "${SETTLE:-15}"
measure after-restart
path after-restart
sleep 60
measure after-restart-plus-60s
path after-restart-plus-60s
echo "== client log lines about the lane and the connection"
grep -i -E "lane|reconnect|fallback|enroll|connection|retry|ERROR|WARNING" "$out/serve.log" | tail -40 | cut -c1-330
$py deploy/aws/serve_restart_report.py verdict "$out" | tee -a "$out/paths.txt"
kill "$spid" 2>/dev/null; pkill -f "pgw sdk serve" 2>/dev/null
exit 0
