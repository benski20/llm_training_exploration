#!/bin/bash
# Long context and conversations through the client API (deploy/aws/api_context_bench.py), on this client against
# the provider named by PEER: one conversation whose first message carries a document of PROMPT_TOKENS tokens with
# planted facts, then TURNS follow-ups that each ask for one planted fact and repeat the whole conversation, once
# with prefix reuse off and once on (fresh clients, the same cache). Per turn: seconds to the first token, seconds
# of the prompt pass, prompt tokens run against reused, decode tokens/s, whether the answer holds the planted
# number, digests of the answer. The job fails when the two runs' answers differ, a turn fails, or a request that
# does not fit the context window is not refused with a 400.
# Vars: PEER, MODEL, NAME; PROMPT_TOKENS (4000), TURNS (3), TOKENS (128: answer tokens per turn at most),
# TARGET_SLOTS (5120: the mask stock; with the streamed prompt pass it need not hold the document), REQ_TIMEOUT
# (3600 s per request), TIMEOUT (seconds for the whole job), EXTRA (more api_context_bench.py arguments, e.g.
# --opt mask_segment_slots=256 or --preview); any PGW_* variable given with --var reaches the client process
# (--var PGW_PROMPT_BLOCK_THREADS=0 for the prompt blocks one after the other, as an A/B).
# Disk: one model cache with its stock (7B: about 45 GB at 5,120 slots). Memory: as hemasks.sh, plus the reused
# conversation's KV state (115 KB per token at 7B: 0.5 GB at 4,000 tokens).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
j() { $py -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$pf" "$1"; }
export PGW_API_KEY="$(j key)"
out="$PGW_JOB_RESULT_DIR/apicontext-$NAME"; mkdir -p "$out"
df -h "${CACHE:-/workspace}" | tail -1 > "$out/disk-before.txt"
# shellcheck disable=SC2086
${TIMEOUT:+timeout -s INT $TIMEOUT} $py deploy/aws/api_context_bench.py --model "$MODEL" \
    --prompt-tokens "${PROMPT_TOKENS:-4000}" --turns "${TURNS:-3}" --answer-tokens "${TOKENS:-128}" \
    --target-slots "${TARGET_SLOTS:-5120}" --timeout "${REQ_TIMEOUT:-3600}" \
    --cache "${CACHE:-/workspace/pgw-apicontext}" --out "$out" ${EXTRA:-}
rc=$?
[ -n "${TIMEOUT:-}" ] && echo "bench rc $rc (124: stopped at the ${TIMEOUT} s limit)"
$py - "$out/results.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as exc:
    print(f"no results: {type(exc).__name__}"); sys.exit(0)
print(f"model {r.get('model')}, {r.get('host_cpus')} CPUs, context {r.get('context_tokens')} tokens, document "
      f"{r.get('document_sized')}")
for name, d in (r.get("runs") or {}).items():
    for i, t in enumerate(d.get("turns") or []):
        print(f"{name:10s} turn {i}: first token {t.get('ttft_s')} s, prompt pass {t.get('prompt_pass_s')} s, "
              f"prompt {t.get('prompt_tokens')} tokens = {t.get('rows_run')} run + {t.get('rows_reused')} reused, "
              f"decode {t.get('decode_tokens_per_s')} tok/s, {t.get('completion_tokens')} answer tokens "
              f"({t.get('finish_reason')}), fact {'found' if t.get('fact_in_answer') else 'NOT found'}")
    print(f"{'':10s} prefix cache {d.get('prefix_cache')}; integrity failures {d.get('integrity_failures')}")
print("identity:", json.dumps(r.get("identity")))
for o in r.get("over_limit") or []:
    print(f"over limit, {o.get('case')}: {o.get('seconds')} s, {json.dumps(o.get('error'))}")
print("errors:", r.get("errors"))
EOF
free -g | head -2; df -h "${CACHE:-/workspace}" | tail -1
if [ -n "${DONE:-}" ]; then echo "$rc" > /tmp/done-marker; python3 "$PGW_AGENT" put "$DONE" /tmp/done-marker; fi
exit $rc
