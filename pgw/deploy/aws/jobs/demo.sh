#!/bin/bash
# The test kit's client instance (awsrun.py demo-up; TEST-IN-THE-MORNING.md), set up as a customer's server:
#   1. the onboarding flow against the live platform (deploy/runpod/onboarding_check.py): sign-up with the link in
#      a headless browser, an API key, `pgw setup`, a first chat call, `pgw status`;
#   2. `pgw sdk serve` (127.0.0.1:8000) and PGW Chat (127.0.0.1:8765) as systemd services with that key;
#   3. the TLS front door with an access token made here (deploy/aws/demo_proxy.py, port PORT);
#   4. a speed check through the front door, and what the automatic machine profile chose.
# No tuning variable is set: the client runs with what `pgw setup` chose. The root-only machine settings (CPU idle
# states, network card interrupt coalescing, socket busy polling) come from the product's own helper, installed the
# way the customer launch template installs it (`pgw sdk hold-idle --install`), never from jobs/tune.sh.
# The key, the link and the token stay in /var/lib/pgw-demo (0700); the token and the certificate's fingerprint go
# to the operator through the ACCESS peer object in the private bucket, never to this log.
# Vars: SIGNUP (peer object with the sign-up link), ACCESS (peer object to write), MODEL, PORT; REUSE_KEY=1 runs it
# again on the same instance without a new sign-up (the link works once).
set -uo pipefail
cd /opt/pgw-src/current
export PATH="/opt/pgw/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
py=/opt/pgw/bin/python
D=/var/lib/pgw-demo
W=/var/lib/pgw
out="$PGW_JOB_RESULT_DIR"
PORT="${PORT:-443}"
umask 077
mkdir -p "$D" "$W"
t_start=$(date +%s)

# the root helper first, as in the customer launch template: `pgw setup` then finds the machine as a customer's is
command -v ethtool >/dev/null || apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends ethtool >/dev/null
pgw sdk hold-idle --install || echo "pgw sdk hold-idle --install failed: the services set what they can themselves"

if [ "${REUSE_KEY:-0}" = 1 ] && [ -s "$D/key" ]; then
  echo "REUSE_KEY=1: the onboarding flow ran before on this instance; restarting the services with its key"; onb=0
else
  python3 "$PGW_AGENT" wait "$SIGNUP" "$D/signup.json" 5400 || { echo "no sign-up link from the provider"; exit 1; }
  $py -c 'import json,sys; open(sys.argv[2],"w").write(json.load(open(sys.argv[1]))["link"])' "$D/signup.json" "$D/signup.link"
  echo "sign-up link received after $(( $(date +%s) - t_start )) s (provider ready)"

  # 1. the onboarding flow, as a customer: browser sign-up, key, pgw setup, first answer, pgw status
  $py deploy/runpod/onboarding_check.py --link-file "$D/signup.link" --model "$MODEL" --org-name "Morning Test Co" \
      --out "$out/onboarding" --key-out "$D/key" --work "$W" --max-tokens 32
  onb=$?
  rm -f "$out"/onboarding/*.png "$D/signup.link" "$D/signup.json"
  echo "onboarding flow: rc $onb"
  [ -s "$D/key" ] || { echo "no API key: stopping"; exit 1; }
fi

# 2. the services, with the customer's key and nothing else set
T="$(curl -s -m 5 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 300')"
PUB="$(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/public-ipv4)"
PRIV="$(curl -s -m 5 -H "X-aws-ec2-metadata-token: $T" http://169.254.169.254/latest/meta-data/local-ipv4)"
[ -s "$D/token" ] || $py -c 'import secrets,sys; open(sys.argv[1],"w").write(secrets.token_urlsafe(32))' "$D/token"
printf 'PGW_API_KEY=%s\nPGW_CACHE_DIR=%s\nPGW_STATE_DIR=%s\nHOME=/root\nPYTHONUNBUFFERED=1\n' "$(cat "$D/key")" "$W/cache" "$W/state" > "$D/env"
for u in pgw-serve pgw-chat pgw-door; do systemctl stop "$u" 2>/dev/null; systemctl reset-failed "$u" 2>/dev/null; done
: > "$D/pgw-chat.log"
unit() { name="$1"; shift; systemd-run -q --unit "$name" -p Restart=on-failure -p RestartSec=5 -p EnvironmentFile="$D/env" \
    -p WorkingDirectory=/opt/pgw-src/current -p StandardOutput="append:$D/$name.log" -p StandardError="append:$D/$name.log" "$@"; }
unit pgw-serve /opt/pgw/bin/pgw sdk serve --model "$MODEL" --port 8000 --api-key-file "$D/key" --token-file "$D/token"
# PGW Chat prints its link (with its own per-launch token) on stdout: the front door reads it from this log
unit pgw-chat /opt/pgw/bin/pgw chat --model "$MODEL" --port 8765 --no-browser --schedule standard
fp="$($py deploy/aws/demo_proxy.py cert --cert-dir "$D/tls" --san "$PUB" --san "$PRIV" | sed -n 's/^certificate sha256 //p')"
unit pgw-door $py deploy/aws/demo_proxy.py serve --port "$PORT" --token-file "$D/token" --cert-dir "$D/tls" \
    --san "$PUB" --san "$PRIV" --chat-link-file "$D/pgw-chat.log"
base="https://127.0.0.1:$PORT"

# 3. ready when a short answer comes through the front door from both services
ok=1; last=""
for i in $(seq 60); do
  now="$($py deploy/aws/demo_check.py --base "$base" --token-file "$D/token" --cert-sha256 "$fp" --model "$MODEL" --tokens 8 --chat --timeout 120 2>&1)"
  if [ $? = 0 ]; then ok=0; break; fi
  now="$(echo "$now" | sed -E 's/"(seconds|first_token_s|tokens_per_s|streaming_tokens_per_s)": [0-9.a-z]+,? ?//g' | cut -c1-400)"
  [ "$now" != "$last" ] && { echo "not answering yet ($(( $(date +%s) - t_start )) s):"; echo "$now" | sed 's/^/    /'; last="$now"; }
  sleep 10
done
echo "services answering through the TLS port: $([ $ok = 0 ] && echo yes || echo NO) after $(( $(date +%s) - t_start )) s"
for u in pgw-serve pgw-chat pgw-door; do echo "  $u: $(systemctl is-active "$u")"; done

# 4. speed (64 tokens, three answers each way, then one in a headless browser) and the automatic profile
$py deploy/aws/demo_check.py --base "$base" --token-file "$D/token" --cert-sha256 "$fp" --model "$MODEL" --tokens 64 \
    --runs 3 --chat --browser --json "$out/speed.json"
spd=$?
{
  echo "== pgw status --verbose"; pgw status --verbose --cache-dir "$W/cache" --state-dir "$W/state" 2>&1
  echo "== saved by pgw setup (profile, plan)"
  $py - "$W/state" <<'EOF'
import json, sys
from pathlib import Path
from pgw.sdk.setup import saved_setup
for name, rec in (saved_setup(Path(sys.argv[1])).get("models") or {}).items():
    print(name, json.dumps({k: rec.get(k) for k in ("profile", "plan", "link", "expected_tokens_per_s") if k in rec}))
EOF
  echo "== processes (threads, CPUs allowed)"
  for pid in $(pgrep -f "pgw sdk serve|pgw chat|_factory_child|pgw.factory" | head -12); do
    echo "$(ps -o pid=,nlwp=,args= -p "$pid" | cut -c1-110) | $(taskset -pc "$pid" 2>/dev/null | sed 's/.*: //')"
  done
  echo "== what the services logged about the profile"
  grep -h -i "profile\|idle\|pinned\|spin" "$D/pgw-serve.log" "$D/pgw-chat.log" 2>/dev/null | cut -c1-240 | head -30
  echo "== machine"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core"; cat /sys/devices/system/cpu/cpu0/cpuidle/state*/name 2>/dev/null | tr '\n' ' '; echo
  echo "cpu_dma_latency holders: $(pgrep -f 'hold-idle|pgw-dma-holder' | wc -l) helper process(es); the services hold it themselves when root"
  echo "== network settings (set by the pgw-idle-hold helper; previous values in /run/pgw/net-tune.json)"
  systemctl is-active pgw-idle-hold; journalctl -u pgw-idle-hold --no-pager -n 6 -o cat 2>/dev/null | cut -c1-240
  dev="$(ip -o route show default | sed -E 's/.* dev ([^ ]+).*/\1/' | head -1)"
  ethtool -c "$dev" 2>/dev/null | grep -E "Adaptive|^rx-usecs|^tx-usecs"; sysctl net.core.busy_read net.core.busy_poll
  cat /run/pgw/net-tune.json 2>/dev/null
} > "$out/profile.txt" 2>&1
sed -n '1,60p' "$out/profile.txt"

# the operator's access file: through the private bucket only
$py - "$D/token" "$fp" "$PORT" "$PUB" "$PRIV" "$MODEL" > "$D/access.json" <<'EOF'
import json, sys
print(json.dumps({"token": open(sys.argv[1]).read().strip(), "cert_sha256": sys.argv[2], "port": int(sys.argv[3]),
                  "public_ip": sys.argv[4], "private_ip": sys.argv[5], "model": sys.argv[6]}))
EOF
python3 "$PGW_AGENT" put "$ACCESS" "$D/access.json"; put=$?
rm -f "$D/access.json"
echo "onboarding rc $onb, services rc $ok, speed rc $spd, access file rc $put; total $(( $(date +%s) - t_start )) s"
[ $onb = 0 ] && [ $ok = 0 ] && [ $put = 0 ]
