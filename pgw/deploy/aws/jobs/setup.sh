#!/bin/bash
# Install the code bundle and its environment on an instance. Vars: BUNDLE (bundle-NN), ROLE (gpu | cpu).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
timeout 300 cloud-init status --wait >/dev/null 2>&1 || true
systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer >/dev/null 2>&1 || true
systemctl kill --kill-who=all apt-daily.service apt-daily-upgrade.service >/dev/null 2>&1 || true
for i in $(seq 60); do fuser /var/lib/dpkg/lock-frontend /var/lib/apt/lists/lock >/dev/null 2>&1 || break; sleep 5; done
mkdir -p /opt/pgw-src /opt/pgw-blobs /workspace
python3 "$PGW_AGENT" get "$BUNDLE" "/opt/pgw-src/$BUNDLE.tgz"
rm -rf "/opt/pgw-src/$BUNDLE" && mkdir "/opt/pgw-src/$BUNDLE"
tar xzf "/opt/pgw-src/$BUNDLE.tgz" -C "/opt/pgw-src/$BUNDLE" && rm "/opt/pgw-src/$BUNDLE.tgz"
ln -sfn "/opt/pgw-src/$BUNDLE" /opt/pgw-src/current
cd /opt/pgw-src/current
{ lscpu | grep -E "Model name|^CPU\(s\)"; echo "flags: $(grep -o -w -E 'avx512f|amx_tile|amx_int8|avx512_vnni' /proc/cpuinfo | sort -u | tr '\n' ' ')"; free -g | head -2; df -h / | tail -1; uname -r; } | tee "$PGW_JOB_RESULT_DIR/box.txt"
if [ "$ROLE" = gpu ]; then nvidia-smi | tee "$PGW_JOB_RESULT_DIR/nvidia-smi.txt"; fi
apt-get -o DPkg::Lock::Timeout=600 update -qq
apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends iperf3 ethtool >/dev/null || echo "iperf3 not installed"
(iperf3 -s -D >/dev/null 2>&1 || true)
bash deploy/runpod/job_setup.sh "$ROLE"
echo "setup complete"
