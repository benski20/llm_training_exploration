#!/bin/bash
# On the client instance: PGW Chat (127.0.0.1:8765) and the OpenAI-compatible example endpoint (127.0.0.1:8000,
# examples/fastapi_app.py) against the provider of PEER, for a person who logs in with SSH port forwarding.
# The chat link (it carries the per-launch token) and the endpoint's bearer token are written to
# /home/ubuntu/pgw-demo.txt (0600) on this instance only, never to the job log. Vars: PEER, MODEL, SPECULATION.
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
/opt/pgw/bin/pip install -q fastapi uvicorn >/dev/null 2>&1 || echo "fastapi / uvicorn not installed: no HTTP endpoint"
export PGW_API_KEY="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["key"])' "$pf")"
export PGW_LANE_SPIN_AUTO_US=4000 PGW_MASK_THREADS=12 PGW_EXAMPLE_MODEL="$MODEL"
export PGW_CACHE_DIR=/workspace/pgw-client/c PGW_STATE_DIR=/workspace/pgw-client/s
export APP_TOKEN="$($py -c 'import secrets; print(secrets.token_urlsafe(24))')"
pkill -f "pgw.cli chat" ; pkill -f "uvicorn examples.fastapi_app" ; sleep 1
mkdir -p /workspace/demo && chmod 700 /workspace/demo
setsid nohup $py -m pgw.cli chat --model "$MODEL" --port 8765 --no-browser --schedule standard \
    --speculation "${SPECULATION:-off}" > /workspace/demo/chat.log 2>&1 &
setsid nohup $py -m uvicorn examples.fastapi_app:app --host 127.0.0.1 --port 8000 --workers 1 > /workspace/demo/api.log 2>&1 &
link=""
for i in $(seq 180); do
  link="$(grep -o -m1 'http://127.0.0.1:8765[^ ]*' /workspace/demo/chat.log 2>/dev/null || true)"
  [ -n "$link" ] && break; sleep 2
done
umask 077
{
  echo "PGW Chat (open in your browser while the ssh tunnel is up; first answer after setup, a few minutes):"
  echo "  ${link:-not printed yet: see /workspace/demo/chat.log (root)}"
  echo
  echo "OpenAI-compatible endpoint (same machine, model $MODEL):"
  echo "  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Authorization: Bearer $APP_TOKEN' -H 'Content-Type: application/json' \\"
  echo "    -d '{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in five words.\"}], \"max_tokens\": 32}'"
} > /home/ubuntu/pgw-demo.txt
chown ubuntu:ubuntu /home/ubuntu/pgw-demo.txt
# readiness of the endpoint (no secret printed): one short completion through it
ok=1
for i in $(seq 90); do
  code="$(curl -s -o /dev/null -w '%{http_code}' -m 600 http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $APP_TOKEN" \
      -H 'Content-Type: application/json' -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hi.\"}], \"max_tokens\": 8}")"
  [ "$code" = 200 ] && { ok=0; break; }; sleep 10
done
echo "chat link written: $([ -n "$link" ] && echo yes || echo no); endpoint check: HTTP ${code:-none}"
exit $ok
