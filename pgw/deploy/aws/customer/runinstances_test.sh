#!/bin/bash
# Test-kit job (deploy/aws/awsrun.py job ROLE deploy/aws/customer/runinstances_test.sh --var ...): proves the
# instance part of the managed endpoint on a server started with plain RunInstances, with the limited test
# permissions (no CloudFormation, Auto Scaling, load balancer, IAM role or secret). It runs bootstrap.sh, the same
# script the template's user data carries (stage 1), which hands over to the bootstrap inside the installed
# package (stage 2: python -m pgw.sdk.endpoint_bootstrap), and then checks what a customer's server must show.
#
# The API key reaches the server through the kit's own channel, never through user data or a --var:
#   KEY_FILE=/var/lib/pgw-demo/key   a key the kit's onboarding flow put on this server (demo-up), or
#   PEER=peer-NN                     a peer object in the private bucket whose JSON has a "key" (jobs/provider.sh)
# Other vars: MODEL (default), PORT (8001), HOME_DIR (/var/lib/pgw-endpoint), TOKENS (16).
# A FRESH server (nothing installed: no jobs/setup.sh): give PACKAGE_URL (an https link to the release wheel, e.g.
# a presigned link to an object of the private bucket) and PACKAGE_SHA256, and BUNDLE (bundle-NN: only
# deploy/aws/customer/ is taken from it). bootstrap.sh then installs Python, the wheel and its dependencies itself,
# exactly as the template's user data does.
# Not covered here (they need a real stack): the pip / wheel install, the Secrets Manager read, the CloudWatch
# agent, cfn-signal, Amazon Linux 2023 (the kit's servers run Ubuntu 24.04 with /opt/pgw from the code bundle).
set -uo pipefail
PRE=1
if [ -n "${PACKAGE_URL:-}" ]; then
  PRE=0
  rm -rf /opt/pgw-kit && mkdir -p /opt/pgw-kit && cd /opt/pgw-kit
  python3 "$PGW_AGENT" get "${BUNDLE:?BUNDLE=bundle-NN with PACKAGE_URL}" kit.tgz && tar xzf kit.tgz deploy/aws/customer && rm kit.tgz
else
  cd /opt/pgw-src/current
fi
umask 077
K=/run/pgw-test-key; T=/run/pgw-test-token
PORT="${PORT:-8001}"; out="${PGW_JOB_RESULT_DIR:-/tmp}"
if [ -n "${KEY_FILE:-}" ]; then
  install -m 0600 "$KEY_FILE" "$K" || { echo "no key at KEY_FILE"; exit 1; }
else
  python3 "$PGW_AGENT" wait "${PEER:?KEY_FILE or PEER}" /run/pgw-test-peer.json 5400 || exit 1
  python3 -c 'import json,sys; open(sys.argv[2],"w").write(json.load(open(sys.argv[1]))["key"])' /run/pgw-test-peer.json "$K"
  rm -f /run/pgw-test-peer.json
fi
python3 -c 'import secrets,sys; open(sys.argv[1],"w").write(secrets.token_urlsafe(32))' "$T"

t0=$(date +%s)
if [ "$PRE" = 1 ]; then   # the kit's server: /opt/pgw is there from the code bundle
  PGW_KEY_SOURCE="file:$K" PGW_TOKEN_SOURCE="file:$T" PGW_PREINSTALLED=1 PGW_MODEL="${MODEL:-default}" PGW_PORT="$PORT" \
    PGW_HOME="${HOME_DIR:-/var/lib/pgw-endpoint}" bash deploy/aws/customer/bootstrap.sh
else                      # a fresh server: bootstrap.sh installs Python and the release wheel itself
  PGW_KEY_SOURCE="file:$K" PGW_TOKEN_SOURCE="file:$T" PGW_PREINSTALLED=0 PGW_PACKAGE_URL="$PACKAGE_URL" \
    PGW_PACKAGE_SHA256="${PACKAGE_SHA256:-}" PGW_MODEL="${MODEL:-default}" PGW_PORT="$PORT" \
    PGW_HOME="${HOME_DIR:-/var/lib/pgw-endpoint}" bash deploy/aws/customer/bootstrap.sh
fi
boot=$?
echo "bootstrap.sh: rc $boot after $(( $(date +%s) - t0 )) s"

fails=0
check() { if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; fails=$((fails + 1)); fi; }
base="http://127.0.0.1:$PORT"
check "bootstrap.sh ended with READY" "[ $boot = 0 ]"
check "the service is active and enabled" "systemctl is-active -q pgw-endpoint && systemctl is-enabled -q pgw-endpoint"
check "the service runs as user pgw, not root" "[ \"\$(ps -o user= -p \"\$(systemctl show -p MainPID --value pgw-endpoint)\")\" = pgw ]"
check "the root helper is running" "systemctl is-active -q pgw-idle-hold"
check "GET /healthz answers without a token" "curl -fsS -m 10 -o /dev/null $base/healthz"
check "a request without the token is refused" "[ \"\$(curl -s -m 20 -o /dev/null -w '%{http_code}' $base/v1/models)\" = 401 ]"
body='{"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": '"${TOKENS:-16}"'}'
[ "${MODEL:-default}" = default ] || body="${body%\}}, \"model\": \"$MODEL\"}"
check "a chat answer comes back with the token" "curl -fsS -m 300 -H \"Authorization: Bearer \$(cat $T)\" -H 'Content-Type: application/json' -d '$body' $base/v1/chat/completions -o $out/answer.json && grep -q '\"choices\"' $out/answer.json"
check "the key is in no log, unit, settings file or process list" "! grep -rqF -f $K /var/log/pgw /etc/pgw /etc/systemd/system/pgw-endpoint.service && ! ps axww -o args= | grep -qF -f $K"
check "the token is in no log, unit or settings file" "! grep -rqF -f $T /var/log/pgw /etc/pgw /etc/systemd/system/pgw-endpoint.service"
check "the key in memory is readable by pgw only" "[ \"\$(stat -c '%U %a' /run/pgw-endpoint/api-key)\" = 'pgw 600' ]"
systemctl kill -s KILL pgw-endpoint; sleep 20
check "the service comes back after it is killed (systemd)" "( for i in \$(seq 60); do curl -fsS -m 5 -o /dev/null $base/healthz && exit 0; sleep 10; done; exit 1 )"
grep -E '^(Ready\.|Warning:|Connection:|Machine:)' /var/log/pgw/setup.log | cut -c1-300
cp /var/log/pgw/bootstrap.log /var/log/pgw/setup.log "$out/" 2>/dev/null
echo "runinstances_test: $fails check(s) failed"
[ "$fails" = 0 ]
