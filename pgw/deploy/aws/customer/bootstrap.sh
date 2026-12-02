#!/bin/bash
# PGW managed endpoint: what a new server runs first. Stage 1 of 2, and the only part that travels in EC2 user
# data (16 KB at most), so it is kept small and does ONE thing: fetch the pinned PGW release, check it, install it
# into /opt/pgw, and hand over to the bootstrap INSIDE that release:
#     /opt/pgw/bin/python -m pgw.sdk.endpoint_bootstrap        (src/pgw/sdk/endpoint_bootstrap.sh)
# Stage 2 does everything else (the key, `pgw setup`, the service, logs) and is covered by the checks made here:
# it is a file of the wheel whose sha256, and with PackageSigner whose signed checksum list, was verified.
#   - the CloudFormation template (pgw-customer.yaml) carries this file verbatim, after a few lines that write
#     /etc/pgw/endpoint.conf (test_aws_customer_template.py keeps the two copies identical);
#   - a plain launch (RunInstances, the test kit's job runner) runs it with the same names in the environment.
# Amazon Linux 2023 (the template) and Ubuntu 24.04 (the test kit). Idempotent: safe to run again.
#
# Read here (every other setting is stage 2's and is listed there):
#   PGW_PACKAGE_VERSION / PGW_PACKAGE_URL / PGW_PACKAGE_SHA256   the release: pgw-sdk==VERSION from the package
#                       index, or the wheel at an https URL; the wheel's sha256 is checked when given and is
#                       required with a URL. PGW_PREINSTALLED=1: /opt/pgw exists already (the test kit).
#   PGW_PACKAGE_SIGNER  fingerprint of the release's OpenPGP key: the release must be signed by it (see below)
#   PGW_CFN_STACK / PGW_CFN_RESOURCE / PGW_REGION   signal this stack resource when this stage fails
set -Euo pipefail
# whatever the caller's umask: /opt/pgw must be readable by the service user (a caller with umask 077 left the
# venv root-only and `pgw setup` as user pgw failed with "Permission denied")
umask 022
[ -r /etc/pgw/endpoint.conf ] && . /etc/pgw/endpoint.conf
: "${PGW_PACKAGE_VERSION:=0.1.0}" "${PGW_PACKAGE_URL:=}" "${PGW_PACKAGE_SHA256:=}" "${PGW_PACKAGE_SIGNER:=}"
: "${PGW_PREINSTALLED:=0}" "${PGW_CFN_STACK:=}" "${PGW_CFN_RESOURCE:=}" "${PGW_REGION:=}"
install -d -m 0755 /etc/pgw /var/log/pgw
exec > >(tee -a /var/log/pgw/bootstrap.log) 2>&1
export PGW_BOOTSTRAP_LOGGED=1  # stage 2 writes through this stage's log
echo "== PGW endpoint bootstrap, stage 1 (the release) $(date -u +%FT%TZ)"

imds() {
  local t; t=$(curl -fsS -m 3 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60') || return 1
  curl -fsS -m 3 -H "X-aws-ec2-metadata-token: $t" "http://169.254.169.254/latest/meta-data/$1"
}
signal() {  # $1: exit code for CloudFormation, $2: reason
  [ -n "$PGW_CFN_STACK" ] && [ -x /opt/aws/bin/cfn-signal ] || return 0
  [ -n "$PGW_REGION" ] || PGW_REGION=$(imds placement/region || true)
  /opt/aws/bin/cfn-signal -e "$1" -r "$2" --stack "$PGW_CFN_STACK" --resource "$PGW_CFN_RESOURCE" --region "$PGW_REGION" || true
}
fail() { echo "FAILED: $1"; signal 1 "$1"; exit 1; }
trap 'fail "PGW bootstrap failed at line $LINENO of stage 1; see /var/log/pgw/bootstrap.log on the server"' ERR

if [ "$PGW_PREINSTALLED" != 1 ]; then
  if command -v dnf >/dev/null; then
    dnf install -y -q python3.12 python3.12-pip ${PGW_CFN_STACK:+aws-cfn-bootstrap}
  else
    export DEBIAN_FRONTEND=noninteractive
    apt-get -o DPkg::Lock::Timeout=600 update -qq
    apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends python3.12 python3.12-venv curl >/dev/null
  fi
  # ---- the release: pinned by version, the wheel checked by sha256 when one is given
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

# ---- stage 2: the bootstrap that came inside the release just checked
/opt/pgw/bin/python -c 'import importlib.util as u, sys; sys.exit(u.find_spec("pgw.sdk.endpoint_bootstrap") is None)' \
  || fail "this PGW release has no endpoint bootstrap (pgw.sdk.endpoint_bootstrap): PackageVersion is older than this template"
trap - ERR
exec /opt/pgw/bin/python -m pgw.sdk.endpoint_bootstrap
