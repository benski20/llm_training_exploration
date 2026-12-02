#!/bin/bash
# PGW managed endpoint: the instance bootstrap. ONE script for both ways of starting a server:
#   - the CloudFormation template (pgw-customer.yaml) puts it in the launch template's user data, after a few
#     lines that write /etc/pgw/endpoint.conf (test_aws_customer_template.py keeps the two copies identical);
#   - a plain launch (RunInstances, the test kit's job runner) runs it with the same names in the environment.
# It never receives the API key: PGW_KEY_SOURCE says where the instance reads it at each service start.
# Amazon Linux 2023 (the template) and Ubuntu 24.04 (the test kit). Idempotent: safe to run again.
#
#   PGW_KEY_SOURCE      secretsmanager:<secret ARN or name> | ssm:<SecureString name> | file:<path>   (required)
#   PGW_TOKEN_SOURCE    the same forms: a bearer token every request must carry (empty: none)
#   PGW_MODEL           model name, or "default" (the model the key serves)
#   PGW_PREVIEW_MODELS  comma list for PGW_SDK_PREVIEW_MODELS (models not yet supported, measurements only)
#   PGW_PORT            the OpenAI-compatible port (8000)
#   PGW_TLS_FRONT_DOOR  yes: TLS ends in front of the service (CloudFront, or the load balancer's certificate)
#   PGW_PROXY_HOPS      1 behind CloudFront (it adds the caller to X-Forwarded-For), else 0
#   PGW_PACKAGE_VERSION / PGW_PACKAGE_URL / PGW_PACKAGE_SHA256   the release: pgw-sdk==VERSION from the package
#                       index, or the wheel at an https URL; the wheel's sha256 is checked when given and is
#                       required with a URL. PGW_PREINSTALLED=1: /opt/pgw exists already (the test kit).
#   PGW_PACKAGE_SIGNER  fingerprint of the release's OpenPGP key: the release must be signed by it (see below)
#   PGW_SERVICE_ZONE_ID the zone ID of the PGW service (use2-az2 style); a mismatch is logged, not fatal
#   PGW_HOME            data directory (/var/lib/pgw)       PGW_REGION  AWS region (from the instance metadata)
#   PGW_LOG_GROUP / PGW_METRIC_NAMESPACE   CloudWatch log group and metric namespace (empty: local logs only)
#   PGW_CFN_STACK / PGW_CFN_RESOURCE       signal this stack resource when the endpoint answers (or fails)
set -Euo pipefail
# whatever the caller's umask: /opt/pgw and the settings below must be readable by the service user (a caller with
# umask 077 left the venv root-only and `pgw setup` as user pgw failed with "Permission denied"); every file that
# holds a secret is created with its own mode by pgw-fetch-key
umask 022
[ -r /etc/pgw/endpoint.conf ] && . /etc/pgw/endpoint.conf
: "${PGW_KEY_SOURCE:?PGW_KEY_SOURCE is required}" "${PGW_MODEL:=default}" "${PGW_PORT:=8000}" "${PGW_HOME:=/var/lib/pgw}"
: "${PGW_TOKEN_SOURCE:=}" "${PGW_PREVIEW_MODELS:=}" "${PGW_PACKAGE_VERSION:=0.1.0}" "${PGW_PACKAGE_URL:=}"
: "${PGW_PACKAGE_SHA256:=}" "${PGW_PREINSTALLED:=0}" "${PGW_SERVICE_ZONE_ID:=}" "${PGW_LOG_GROUP:=}"
: "${PGW_PACKAGE_SIGNER:=}" "${PGW_TLS_FRONT_DOOR:=no}"
: "${PGW_METRIC_NAMESPACE:=}" "${PGW_CFN_STACK:=}" "${PGW_CFN_RESOURCE:=}" "${PGW_REGION:=}"
install -d -m 0755 /etc/pgw /var/log/pgw
exec > >(tee -a /var/log/pgw/bootstrap.log) 2>&1
echo "== PGW endpoint bootstrap $(date -u +%FT%TZ)"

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

# ---- packages
if command -v dnf >/dev/null; then
  dnf install -y -q python3.12 python3.12-pip ethtool ${PGW_LOG_GROUP:+amazon-cloudwatch-agent} ${PGW_CFN_STACK:+aws-cfn-bootstrap}
else
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o DPkg::Lock::Timeout=600 update -qq
  apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends python3.12 python3.12-venv ethtool curl >/dev/null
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

# ---- the release: pinned by version, the wheel checked by sha256 when one is given
id pgw >/dev/null 2>&1 || useradd --system --home-dir "$PGW_HOME" --shell /sbin/nologin pgw
install -d -m 0750 -o pgw -g pgw "$PGW_HOME" "$PGW_HOME/cache" "$PGW_HOME/state"
if [ "$PGW_PREINSTALLED" != 1 ]; then
  python3.12 -m venv /opt/pgw
  W=/opt/pgw-release; rm -rf "$W"; install -d -m 0755 "$W"
  if [ -n "$PGW_PACKAGE_URL" ]; then
    [ -n "$PGW_PACKAGE_SHA256" ] || fail "PackageUrl needs PackageSha256: a release fetched from a URL is installed only when its hash matches"
    case "$PGW_PACKAGE_URL" in https://*) ;; *) fail "PackageUrl must be an https URL" ;; esac
    NAME=${PGW_PACKAGE_URL%%\?*}  # the file's name, without a signed link's query part
    curl -fsS --proto '=https' --tlsv1.2 -m 600 -o "$W/${NAME##*/}" "$PGW_PACKAGE_URL"
  else
    /opt/pgw/bin/pip download -q --no-deps --only-binary :all: -d "$W" "pgw-sdk==$PGW_PACKAGE_VERSION"
  fi
  WHEEL=$(ls "$W"/*.whl | head -n 1)
  if [ -n "$PGW_PACKAGE_SHA256" ]; then
    echo "$PGW_PACKAGE_SHA256  $WHEEL" | sha256sum -c - || fail "the PGW release does not match PackageSha256: nothing was installed"
  else
    echo "WARNING: no PackageSha256: the release is pinned by version only ($(sha256sum "$WHEEL" | cut -c1-64))"
  fi
  # RELEASE SIGNATURE HOOK, with PackageSigner: SHA256SUMS, its signature, the key file and the hash-locked list of
  # the dependencies are fetched from the wheel's directory. The key counts only if it has that fingerprint; the
  # wheel and the list must be the files SHA256SUMS names; pip then installs nothing whose hash is not listed.
  LOCK=""
  if [ -n "$PGW_PACKAGE_SIGNER" ]; then
    [[ "$PGW_PACKAGE_SIGNER" =~ ^[0-9A-F]{40}$ ]] || fail "PackageSigner is a key fingerprint: 40 hex digits, upper case"
    case "$PGW_PACKAGE_URL" in ""|*\?*) fail "PackageSigner needs a PackageUrl without a query part: the signed files are fetched from the wheel's directory" ;; esac
    V=${WHEEL##*/pgw_sdk-}; LOCK="pgw-sdk-${V%%-*}-py312-linux-$(uname -m).txt"
    for f in SHA256SUMS SHA256SUMS.asc pgw-release-key.asc "$LOCK"; do
      curl -fsS --proto '=https' --tlsv1.2 -m 120 -o "$W/$f" "${PGW_PACKAGE_URL%/*}/$f"
    done
    G=$(mktemp -d)
    gpg --homedir "$G" --batch -q --import "$W/pgw-release-key.asc"
    gpg --homedir "$G" --batch --status-fd 1 --verify "$W/SHA256SUMS.asc" "$W/SHA256SUMS" 2>/dev/null \
      | awk -v s="$PGW_PACKAGE_SIGNER" '$2 == "VALIDSIG" && ($3 == s || $NF == s) { ok = 1 } END { exit !ok }' \
      || fail "the PGW release is not signed by PackageSigner: nothing was installed"
    rm -rf "$G"
    awk -v a="${WHEEL##*/}" -v b="$LOCK" '$2 == a || $2 == b' "$W/SHA256SUMS" > "$W/sums"
    { [ "$(wc -l < "$W/sums")" = 2 ] && (cd "$W" && sha256sum -c --quiet sums); } \
      || fail "the PGW release does not match its signed SHA256SUMS: nothing was installed"
    echo "release signature: valid, signed by $PGW_PACKAGE_SIGNER; the dependencies are hash-locked"
  fi
  # the base install is all that `pgw setup` and `pgw sdk serve` need; PyTorch is the CPU build
  if [ -n "$LOCK" ]; then /opt/pgw/bin/pip install -q --require-hashes --find-links "$W" -r "$W/$LOCK"
  else /opt/pgw/bin/pip install -q "$WHEEL" --extra-index-url https://download.pytorch.org/whl/cpu; fi
fi
/opt/pgw/bin/pgw --version || true

# ---- the key: read at each service start into memory (/run), never written to disk, a log or this script
cat > /etc/pgw/endpoint.env <<ENV
PGW_CACHE_DIR=$PGW_HOME/cache
PGW_STATE_DIR=$PGW_HOME/state
HOME=$PGW_HOME
PYTHONUNBUFFERED=1
PGW_SERVE_FORWARDED_HOPS=${PGW_PROXY_HOPS:-0}
${PGW_PREVIEW_MODELS:+PGW_SDK_PREVIEW_MODELS=$PGW_PREVIEW_MODELS}
ENV
# FRONT DOOR: the one place that tells the service TLS ends in front of it (Secure cookie, forwarded scheme and host)
if [ "$PGW_TLS_FRONT_DOOR" = yes ]; then echo "PGW_SERVE_TRUSTED_PROXY=1" >> /etc/pgw/endpoint.env; fi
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
TOKEN_PRE=""; TOKEN_ARG=""
if [ -n "$PGW_TOKEN_SOURCE" ]; then
  TOKEN_PRE="ExecStartPre=+/usr/local/sbin/pgw-fetch-key $PGW_TOKEN_SOURCE token $PGW_REGION"
  TOKEN_ARG="--token-file /run/pgw-endpoint/token"
  # ROTATION: fetched again every minute; the service takes up a changed file
  U=/etc/systemd/system/pgw-token-refresh
  printf '[Service]\nType=oneshot\n%s\n' "${TOKEN_PRE/Pre=+/=}" > $U.service
  printf '[Timer]\nOnBootSec=60\nOnUnitActiveSec=60\n[Install]\nWantedBy=timers.target\n' > $U.timer
fi
touch /var/log/pgw/endpoint.log; chown pgw:pgw /var/log/pgw/endpoint.log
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
ExecStart=/opt/pgw/bin/pgw sdk serve --host 0.0.0.0 --port $PGW_PORT $MODEL_ARG --api-key-file /run/pgw-endpoint/api-key $TOKEN_ARG
StandardOutput=append:/var/log/pgw/endpoint.log
StandardError=append:/var/log/pgw/endpoint.log
TimeoutStartSec=infinity
Restart=always
RestartSec=15
NoNewPrivileges=yes
ProtectSystem=full
PrivateTmp=yes
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable pgw-endpoint.service
systemctl restart pgw-endpoint.service
[ -z "$TOKEN_PRE" ] || systemctl enable --now pgw-token-refresh.timer

for _ in $(seq 1 360); do
  if curl -fsS -m 5 -o /dev/null "http://127.0.0.1:$PGW_PORT/healthz"; then
    echo "READY: the endpoint answers on port $PGW_PORT. $(grep -E '^(Ready\.|Warning:)' /var/log/pgw/setup.log | tr '\n' ' ' | cut -c1-600 || true)"
    signal 0 "ready"
    exit 0
  fi
  sleep 10
done
fail "the PGW endpoint did not answer on its port within an hour; see /var/log/pgw/endpoint.log (CloudWatch stream <instance>/endpoint)"
