#!/bin/bash
# Low-latency network settings on this instance. Var: WHAT, a space list of
#   coalesce  ENA interrupt moderation off (adaptive-rx off, rx-usecs 0, tx-usecs 0)
#   cstate    hold /dev/cpu_dma_latency at 0 (no deep CPU idle states; a detached holder process)
#   busypoll  socket busy polling (net.core.busy_read = busy_poll = 50 us)
#   autocork  TCP autocorking off (net.ipv4.tcp_autocorking = 0): the last, partial segment of a message is sent
#             at once instead of when an earlier segment's transmit completion arrives (an experiment: measure
#             with benchmarks/lane_token_bench.py --sweep before and after)
#   off       back to the defaults (adaptive-rx on, no holder, busy polling 0)
#   enadefaults  the ENA driver's and the image's network defaults only (adaptive-rx on, rx-usecs 20, tx-usecs 64,
#             busy polling 0, tcp_limit_output_bytes 4194304); the idle-state holder is left alone
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
command -v ethtool >/dev/null || apt-get -o DPkg::Lock::Timeout=300 install -y -qq --no-install-recommends ethtool >/dev/null
dev="$(ip -o route get 10.255.255.255 | sed -E 's/.* dev ([^ ]+).*/\1/')"
echo "device $dev; before:"; ethtool -c "$dev" | grep -E "Adaptive|^rx-usecs|^tx-usecs"
cat /sys/devices/system/cpu/cpu0/cpuidle/state*/name 2>/dev/null | tr '\n' ' '; echo
for w in $WHAT; do
  case "$w" in
    coalesce) ethtool -C "$dev" adaptive-rx off rx-usecs 0 tx-usecs 0 || ethtool -C "$dev" adaptive-rx off rx-usecs 0 ;;
    cstate) pkill -f pgw-dma-holder || true
            setsid nohup python3 -c 'import os,time,struct; f=os.open("/dev/cpu_dma_latency",os.O_WRONLY); os.write(f,struct.pack("i",0)); time.sleep(10**7)  # pgw-dma-holder' >/dev/null 2>&1 & ;;
    busypoll) sysctl -q -w net.core.busy_read=50 net.core.busy_poll=50 ;;
    enadefaults) ethtool -C "$dev" adaptive-rx on rx-usecs 20 tx-usecs 64 || ethtool -C "$dev" adaptive-rx on
                 sysctl -q -w net.core.busy_read=0 net.core.busy_poll=0 net.ipv4.tcp_limit_output_bytes=4194304 ;;
    autocork) sysctl -q -w net.ipv4.tcp_autocorking=0 ;;
    off) ethtool -C "$dev" adaptive-rx on; pkill -f pgw-dma-holder; sysctl -q -w net.core.busy_read=0 net.core.busy_poll=0
         sysctl -q -w net.ipv4.tcp_autocorking=1 ;;
  esac
done
sleep 1
echo "after:"; ethtool -c "$dev" | grep -E "Adaptive|^rx-usecs|^tx-usecs"; sysctl net.core.busy_read net.core.busy_poll net.ipv4.tcp_autocorking
pgrep -f pgw-dma-holder >/dev/null && echo "cpu_dma_latency held at 0" || echo "no cpu_dma_latency holder"
