#!/bin/bash
# PGW managed endpoint: the instance bootstrap, stage 2 of 2. It ships INSIDE the client release (pgw-sdk) and is
# run by `python -m pgw.sdk.endpoint_bootstrap` after stage 1 (deploy/aws/customer/bootstrap.sh: EC2 user data, or
# a plain launch) fetched the release, checked its sha256 / signature and installed it into /opt/pgw. So this file
# is covered by the release's verification, and it can grow without touching the 16 KB limit of user data.
# It never receives the API key: PGW_KEY_SOURCE says where the instance reads it at each service start.
# Settings come from /etc/pgw/endpoint.conf (the template writes it) or the environment (a plain launch).
# Amazon Linux 2023 (the template) and Ubuntu 24.04 (the test kit). Idempotent: safe to run again.
#
#   PGW_KEY_SOURCE      secretsmanager:<secret ARN or name> | ssm:<SecureString name> | file:<path>   (required)
#   PGW_TOKEN_SOURCE    the same forms: a bearer token every request must carry (empty: none)
#   PGW_MODEL           model name, or "default" (the model the key serves)
#   PGW_PREVIEW_MODELS  comma list for PGW_SDK_PREVIEW_MODELS (models not yet supported, measurements only)
#   PGW_MASK_STORE_GB   disk budget of the mask stock in GB, or "auto" (the default): one request of the model's
#                       whole context, at most 320 GB (pgw.sdk.sizing.on_disk_target). The stock is kept on disk
#                       (PGW_MASK_STORE_ON_DISK=1) and a request starts with the masks in stock and takes the rest
#                       as they are made (PGW_MASK_ADMISSION=overcommit): docs/sdk/scaling.md, "Mask stock"
#   PGW_PORT            the OpenAI-compatible port (8000)
#   PGW_FRONT_DOOR      what stands in front of the service, a fact the stack states: direct (a load balancer that
#                       passes TCP through), tls (the load balancer's own certificate ends TLS), cloudfront. The
#                       service derives from it which forwarded headers it believes (its --front-door option)
#   PGW_ORIGIN_SECRET_SOURCE   with cloudfront: where the instance reads the secret CloudFront adds to every
#                       request it passes on (the same forms as PGW_KEY_SOURCE); read again every minute
#   PGW_SERVICE_ZONE_ID the zone ID of the PGW service (use2-az2 style); a mismatch is logged, not fatal
#   PGW_HOME            data directory (/var/lib/pgw)       PGW_REGION  AWS region (from the instance metadata)
#   PGW_LOG_GROUP / PGW_METRIC_NAMESPACE   CloudWatch log group and metric namespace (empty: local logs only)
#   PGW_CFN_STACK / PGW_CFN_RESOURCE       signal this stack resource when the endpoint answers (or fails)
#   PGW_PUBLIC_URL      the address people reach the endpoint under (https://host[:port]); with it the service tells
#                       the PGW service where its chat is, its name (the stack's) and whether it is ready, so that
#                       the platform's Chat page lists it. PGW_LIST_ON_PLATFORM=no: nothing is told
#   PGW_PLATFORM_URL    the PGW platform's address: the chat shows the platform's navigation as links to it
#   PGW_CONVERSATION_REUSE   on (default) | off: reuse of a conversation's earlier turns (pgw sdk serve
#                       --prefix-cache; with it the PGW service can tell that a request continued an earlier one)
#   PGW_CHAT_PREVIEW    1: the chat is a public preview (the service's --chat-preview): each browser session has its
#                       own conversations, in memory only; the page says that the client runs on this server; fair
#                       use limits apply. Empty or 0 (default): off. Its limits (PGW_CHAT_PREVIEW_MAX_TOKENS,
#                       _PROMPT_TOKENS, _RATE_PER_MIN, ...: docs/sdk/configuration.md) are passed on when set
set -Euo pipefail
# whatever the caller's umask: the settings below must be readable by the service user; every file that holds a
# secret is created with its own mode by pgw-fetch-key
umask 022
[ -r /etc/pgw/endpoint.conf ] && . /etc/pgw/endpoint.conf
: "${PGW_KEY_SOURCE:?PGW_KEY_SOURCE is required}" "${PGW_MODEL:=default}" "${PGW_PORT:=8000}" "${PGW_HOME:=/var/lib/pgw}"
: "${PGW_TOKEN_SOURCE:=}" "${PGW_PREVIEW_MODELS:=}" "${PGW_SERVICE_ZONE_ID:=}" "${PGW_LOG_GROUP:=}"
: "${PGW_FRONT_DOOR:=direct}" "${PGW_ORIGIN_SECRET_SOURCE:=}" "${PGW_MASK_STORE_GB:=auto}"
case "$PGW_MASK_STORE_GB" in
  auto) STORE_GB="" ;;
  *[!0-9.]*|"") echo "WARNING: PGW_MASK_STORE_GB='$PGW_MASK_STORE_GB' is not a number; using auto"; STORE_GB="" ;;
  *) STORE_GB="$PGW_MASK_STORE_GB" ;;
esac
: "${PGW_METRIC_NAMESPACE:=}" "${PGW_CFN_STACK:=}" "${PGW_CFN_RESOURCE:=}" "${PGW_REGION:=}"
: "${PGW_PUBLIC_URL:=}" "${PGW_LIST_ON_PLATFORM:=yes}" "${PGW_PLATFORM_URL:=}" "${PGW_CONVERSATION_REUSE:=on}"
# these four go into a file that systemd reads as an environment: only plain addresses and words get there
case "$PGW_PUBLIC_URL" in *[!A-Za-z0-9.:/_~-]*) echo "WARNING: PGW_PUBLIC_URL is not a plain address; ignored"; PGW_PUBLIC_URL="" ;; esac
case "$PGW_PLATFORM_URL" in *[!A-Za-z0-9.:/_~-]*) echo "WARNING: PGW_PLATFORM_URL is not a plain address; ignored"; PGW_PLATFORM_URL="" ;; esac
case "$PGW_CONVERSATION_REUSE" in on) REUSE=auto ;; off) REUSE=off ;; *) echo "WARNING: PGW_CONVERSATION_REUSE is on or off; using on"; REUSE=auto ;; esac
REGISTER=1; [ "$PGW_LIST_ON_PLATFORM" = no ] && REGISTER=0
# PUBLIC PREVIEW: on only when asked for by 1 / true / yes / on; its limits go on as they are when they are numbers
: "${PGW_CHAT_PREVIEW:=}"
case "$(printf '%s' "$PGW_CHAT_PREVIEW" | tr 'A-Z' 'a-z')" in 1|true|yes|on) CHAT_PREVIEW=1 ;; ""|0|false|no|off) CHAT_PREVIEW="" ;; *) echo "WARNING: PGW_CHAT_PREVIEW is 1 or 0; the public preview stays off"; CHAT_PREVIEW="" ;; esac
PREVIEW_ENV=""
if [ -n "$CHAT_PREVIEW" ]; then
  for v in $(compgen -v PGW_CHAT_PREVIEW_ || true); do
    case "${!v}" in ""|*[!0-9.]*) echo "WARNING: $v is not a number; ignored" ;; *) PREVIEW_ENV="$PREVIEW_ENV$v=${!v}"$'\n' ;; esac
  done
fi
ENDPOINT_NAME=$(printf '%s' "${PGW_CFN_STACK:-$(hostname -s)}" | tr -c 'A-Za-z0-9._-' '-' | cut -c1-64)
install -d -m 0755 /etc/pgw /var/log/pgw
[ -n "${PGW_BOOTSTRAP_LOGGED:-}" ] || exec > >(tee -a /var/log/pgw/bootstrap.log) 2>&1  # stage 1 opened the log
echo "== PGW endpoint bootstrap, stage 2 (the server) $(date -u +%FT%TZ)"
[ -x /opt/pgw/bin/pgw ] || { echo "FAILED: /opt/pgw is not installed (stage 1 does that: deploy/aws/customer/bootstrap.sh)"; exit 1; }

imds() {
  local t; t=$(curl -fsS -m 3 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60') || return 1
  curl -fsS -m 3 -H "X-aws-ec2-metadata-token: $t" "http://169.254.169.254/latest/meta-data/$1"
}
[ -n "$PGW_REGION" ] || PGW_REGION=$(imds placement/region || true)
signal() {  # $1: exit code for CloudFormation, $2: reason
  [ -n "$PGW_CFN_STACK" ] && [ -x /opt/aws/bin/cfn-signal ] || return 0
  /opt/aws/bin/cfn-signal -e "$1" -r "$2" --stack "$PGW_CFN_STACK" --resource "$PGW_CFN_RESOURCE" --region "$PGW_REGION" || true
}
fail() { echo "FAILED: $1"; signal 1 "$1"; exit 1; }
trap 'fail "PGW bootstrap failed at line $LINENO; see /var/log/pgw/bootstrap.log (CloudWatch stream <instance>/bootstrap)"' ERR

case "$PGW_FRONT_DOOR" in
  direct|tls) [ -z "$PGW_ORIGIN_SECRET_SOURCE" ] || fail "PGW_ORIGIN_SECRET_SOURCE is for PGW_FRONT_DOOR=cloudfront" ;;
  cloudfront) [ -n "$PGW_ORIGIN_SECRET_SOURCE" ] || fail "PGW_FRONT_DOOR=cloudfront needs PGW_ORIGIN_SECRET_SOURCE: without the origin secret anything in the network could pose as CloudFront" ;;
  *) fail "PGW_FRONT_DOOR is direct, tls or cloudfront" ;;
esac

# ---- packages (Python came with stage 1)
if command -v dnf >/dev/null; then
  dnf install -y -q ethtool logrotate ${PGW_LOG_GROUP:+amazon-cloudwatch-agent} ${PGW_CFN_STACK:+aws-cfn-bootstrap}
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o DPkg::Lock::Timeout=600 update -qq
  apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends ethtool logrotate curl >/dev/null
fi

# ---- logs and metrics to the customer's own CloudWatch, started first so that a failed start can be read there
AGENT=/opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl
if [ -n "$PGW_LOG_GROUP" ] && [ -x "$AGENT" ]; then
  cat > /etc/pgw/cloudwatch.json <<JSON
{"logs": {"logs_collected": {"files": {"collect_list": [
  {"file_path": "/var/log/pgw/bootstrap.log", "log_group_name": "$PGW_LOG_GROUP", "log_stream_name": "{instance_id}/bootstrap"},
  {"file_path": "/var/log/pgw/endpoint.log", "log_group_name": "$PGW_LOG_GROUP", "log_stream_name": "{instance_id}/endpoint"}]}}},
 "metrics": {"namespace": "${PGW_METRIC_NAMESPACE:-PGW}", "append_dimensions": {"InstanceId": "\${aws:InstanceId}"},
  "metrics_collected": {"mem": {"measurement": ["mem_used_percent"]}, "disk": {"measurement": ["used_percent"], "resources": ["/"]}}}}
JSON
  "$AGENT" -a fetch-config -m ec2 -s -c file:/etc/pgw/cloudwatch.json >/dev/null || echo "WARNING: the CloudWatch agent did not start; logs stay on the instance"
fi

# ---- the right zone (speed depends on it; `pgw setup` measures the link itself and says what it found)
ZONE=$(imds placement/availability-zone-id || true)
if [ -n "$PGW_SERVICE_ZONE_ID" ] && [ -n "$ZONE" ] && [ "$ZONE" != "$PGW_SERVICE_ZONE_ID" ]; then
  echo "WARNING: this server is in zone $ZONE, the PGW service is in $PGW_SERVICE_ZONE_ID: expect a much lower speed"
fi

# ---- the service user and its data directory
id pgw >/dev/null 2>&1 || useradd --system --home-dir "$PGW_HOME" --shell /sbin/nologin pgw
install -d -m 0750 -o pgw -g pgw "$PGW_HOME" "$PGW_HOME/cache" "$PGW_HOME/state"
/opt/pgw/bin/pgw --version || true

# ---- the key: read at each service start into memory (/run), never written to disk, a log or this script
cat > /etc/pgw/endpoint.env <<ENV
PGW_CACHE_DIR=$PGW_HOME/cache
PGW_STATE_DIR=$PGW_HOME/state
HOME=$PGW_HOME
PYTHONUNBUFFERED=1
PGW_SERVE_FRONT_DOOR=$PGW_FRONT_DOOR
PGW_MASK_STORE_ON_DISK=1
PGW_MASK_ADMISSION=overcommit
${STORE_GB:+PGW_MASK_STORE_GB=$STORE_GB}
${PGW_PREVIEW_MODELS:+PGW_SDK_PREVIEW_MODELS=$PGW_PREVIEW_MODELS}
PGW_SERVE_PREFIX_CACHE=$REUSE
PGW_SERVE_REGISTER=$REGISTER
PGW_SERVE_NAME=$ENDPOINT_NAME
${PGW_PUBLIC_URL:+PGW_SERVE_PUBLIC_URL=$PGW_PUBLIC_URL}
${PGW_PLATFORM_URL:+PGW_SERVE_PLATFORM_URL=$PGW_PLATFORM_URL}
${CHAT_PREVIEW:+PGW_CHAT_PREVIEW=1}
$PREVIEW_ENV
ENV
# MASK STOCK: sized to one request of the model's whole context and kept on disk (memory does not limit it), and a
# request starts as soon as its prompt's masks are in stock. `pgw setup` below and the service both read this
# file, so the plan setup prints is the one the service uses.
# FRONT DOOR: the fact goes to the service as it is; which forwarded headers that makes believable (the caller's
# address, the scheme, the host) is decided in the service alone (pgw.sdk.serve_guard.FrontDoor)
cat > /usr/local/sbin/pgw-fetch-key <<'SCRIPT'
#!/bin/bash
# usage: pgw-fetch-key SOURCE NAME REGION  ->  /run/pgw-endpoint/NAME (owner pgw, mode 0600)
set -euo pipefail
umask 077
install -d -m 0700 -o pgw -g pgw /run/pgw-endpoint
out="/run/pgw-endpoint/$2"
case "$1" in
  secretsmanager:*) aws secretsmanager get-secret-value --region "$3" --secret-id "${1#secretsmanager:}" --query SecretString --output text > "$out.new" ;;
  ssm:*) aws ssm get-parameter --region "$3" --with-decryption --name "${1#ssm:}" --query Parameter.Value --output text > "$out.new" ;;
  file:*) cat "${1#file:}" > "$out.new" ;;
  *) echo "pgw-fetch-key: unknown source" >&2; exit 2 ;;
esac
test -s "$out.new"
chown pgw:pgw "$out.new"
mv -f "$out.new" "$out"
SCRIPT
chmod 0755 /usr/local/sbin/pgw-fetch-key
/usr/local/sbin/pgw-fetch-key "$PGW_KEY_SOURCE" api-key "$PGW_REGION" || fail "could not read the API key from its store (the instance role, the secret's name)"

# ---- the machine: the root helper first (CPUs kept awake, interrupt coalescing off, busy polling), then setup
/opt/pgw/bin/pgw sdk hold-idle --install || echo "WARNING: pgw sdk hold-idle --install failed; the service sets what it can itself"
MODEL_ARG=""; [ "$PGW_MODEL" = default ] || MODEL_ARG="--model $PGW_MODEL"
runuser -u pgw -- env $(grep -v '^$' /etc/pgw/endpoint.env | xargs) \
  /opt/pgw/bin/pgw setup $MODEL_ARG --api-key-file /run/pgw-endpoint/api-key | tee /var/log/pgw/setup.log

# ---- the service
TOKEN_PRE=""; TOKEN_ARG=""; ORIGIN_PRE=""; ORIGIN_ARG=""
if [ -n "$PGW_TOKEN_SOURCE" ]; then
  TOKEN_PRE="ExecStartPre=+/usr/local/sbin/pgw-fetch-key $PGW_TOKEN_SOURCE token $PGW_REGION"
  TOKEN_ARG="--token-file /run/pgw-endpoint/token"
fi
if [ -n "$PGW_ORIGIN_SECRET_SOURCE" ]; then  # ORIGIN SECRET: what CloudFront adds to each request; in memory only
  ORIGIN_PRE="ExecStartPre=+/usr/local/sbin/pgw-fetch-key $PGW_ORIGIN_SECRET_SOURCE origin-secret $PGW_REGION"
  ORIGIN_ARG="--origin-secret-file /run/pgw-endpoint/origin-secret"
fi
if [ -n "$TOKEN_PRE$ORIGIN_PRE" ]; then
  # ROTATION: both are fetched again every minute; the service takes up a changed file and accepts the previous
  # value for a while (the token 15 minutes, the origin secret 60)
  U=/etc/systemd/system/pgw-token-refresh
  printf '[Service]\nType=oneshot\n%s\n%s\n' "${TOKEN_PRE/Pre=+/=}" "${ORIGIN_PRE/Pre=+/=}" > $U.service
  printf '[Timer]\nOnBootSec=60\nOnUnitActiveSec=60\n[Install]\nWantedBy=timers.target\n' > $U.timer
fi
touch /var/log/pgw/endpoint.log; chown pgw:pgw /var/log/pgw/endpoint.log; chmod 0640 /var/log/pgw/endpoint.log
# ---- LOG ROTATION: the service appends one line per request to endpoint.log, refused ones included, so a busy or
# a flooded endpoint must not be able to fill the disk. Every 5 minutes a log of /var/log/pgw that has passed
# 50 MB is copied aside, compressed, and emptied in place (the service and the CloudWatch agent keep the file
# they have open). RETENTION ON THE SERVER: the current file plus the 5 newest compressed ones per log, at most
# about 300 MB of text; older lines exist only in CloudWatch (PGW_LOG_GROUP, kept for LogRetentionDays).
cat > /etc/pgw/logrotate.conf <<'ROTATE'
/var/log/pgw/*.log {
  size 50M
  rotate 5
  compress
  copytruncate
  missingok
  notifempty
}
ROTATE
chmod 0644 /etc/pgw/logrotate.conf
U=/etc/systemd/system/pgw-logrotate
printf '[Unit]\nDescription=PGW endpoint log rotation\n[Service]\nType=oneshot\nExecStart=%s --state /var/log/pgw/logrotate.state /etc/pgw/logrotate.conf\n' \
  "$(command -v logrotate || echo /usr/sbin/logrotate)" > $U.service
printf '[Timer]\nOnBootSec=300\nOnUnitActiveSec=300\n[Install]\nWantedBy=timers.target\n' > $U.timer
cat > /etc/systemd/system/pgw-endpoint.service <<UNIT
[Unit]
Description=PGW endpoint (OpenAI-compatible port)
After=network-online.target pgw-idle-hold.service
Wants=network-online.target
[Service]
Type=exec
User=pgw
Group=pgw
RuntimeDirectory=pgw-endpoint
RuntimeDirectoryMode=0700
RuntimeDirectoryPreserve=yes
EnvironmentFile=/etc/pgw/endpoint.env
ExecStartPre=+/usr/local/sbin/pgw-fetch-key $PGW_KEY_SOURCE api-key $PGW_REGION
$TOKEN_PRE
$ORIGIN_PRE
ExecStart=/opt/pgw/bin/pgw sdk serve --host 0.0.0.0 --port $PGW_PORT $MODEL_ARG --api-key-file /run/pgw-endpoint/api-key $TOKEN_ARG $ORIGIN_ARG
StandardOutput=append:/var/log/pgw/endpoint.log
StandardError=append:/var/log/pgw/endpoint.log
TimeoutStartSec=infinity
Restart=always
RestartSec=15
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
RestrictSUIDSGID=yes
LockPersonality=yes
LimitCORE=0
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable pgw-endpoint.service
systemctl restart pgw-endpoint.service
[ -z "$TOKEN_PRE$ORIGIN_PRE" ] || systemctl enable --now pgw-token-refresh.timer
systemctl enable --now pgw-logrotate.timer

for _ in $(seq 1 360); do
  if curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$PGW_PORT/healthz"; then
    echo "READY: the endpoint answers on port $PGW_PORT. $(grep -E '^(Ready\.|Warning:)' /var/log/pgw/setup.log | tr '\n' ' ' | cut -c1-600 || true)"
    signal 0 "ready"
    exit 0
  fi
  sleep 10
done
fail "the PGW endpoint did not answer on its port within an hour; see /var/log/pgw/endpoint.log (CloudWatch stream <instance>/endpoint)"
