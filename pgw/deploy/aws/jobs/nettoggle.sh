#!/bin/bash
# Kernel / NIC / socket settings toggled one slot at a time on BOTH instances around a plain-TCP exchange
# (deploy/aws/xchg_probe.py), on a shared clock: the same job runs on the provider instance (SIDE=server) and on the
# client (SIDE=client); the client publishes the start time, each side applies slot i's setting at T0 + i * SLOT,
# the client measures inside the slot, and each side undoes the setting when the slot ends.
# Vars: SIDE (server | client), PEER (the server's address and nonce), TPEER (the start time), NAME,
#   SLOTS: a space list of slots; a slot is one name or several joined with "+":
#     base ssai fq pfifo initcwnd gro tso coal busy busyN bbr dctcp autocork rfs notsq (system, both sides; busyN:
#     net.core.busy_read = busy_poll = N us, busy = 50)
#     s_quickack s_busypoll s_sockbuf s_nospin s_srvnospin                             (socket, the probe's options)
#   SLOT (seconds, 20), TESTS: a space list of label/sizes/stub us/gap us/count measured in every slot (default: the
#   size curve back to back, and a trip-like 20480:25600 exchange with a 158 us stub and a 308 us gap);
#   LANE_PEER (client, optional: a lane-bench bundle from lanebench_serve.sh; the lane path test then runs in every
#   slot with LANE_ARGS; give SLOT about 90).
set -uo pipefail
cd /opt/pgw-src/current
out="$PGW_JOB_RESULT_DIR/nettoggle-${NAME:-x}"; mkdir -p "$out"
dev="$(ip -o route get 10.255.255.255 | sed -E 's/.* dev ([^ ]+).*/\1/')"
route="$(ip route show dev "$dev" scope link | head -1 | sed -E 's/ initcwnd [0-9]+| initrwnd [0-9]+//g')"
SLOT="${SLOT:-20}"
rxu="$(ethtool -c "$dev" | awk '/^rx-usecs:/{print $2}')"; txu="$(ethtool -c "$dev" | awk '/^tx-usecs:/{print $2}')"
tlob="$(sysctl -n net.ipv4.tcp_limit_output_bytes)"
read -r -a slots <<< "${SLOTS:-base}"

state() {
  echo "== $1"; ip link show "$dev" | head -1; tc qdisc show dev "$dev" | head -6
  ethtool -c "$dev" | grep -E "Adaptive|^rx-usecs|^tx-usecs"; ethtool -k "$dev" | grep -E "^(tcp-segmentation-offload|generic-segmentation-offload|generic-receive-offload|large-receive-offload):"
  sysctl net.ipv4.tcp_slow_start_after_idle net.ipv4.tcp_congestion_control net.core.busy_read net.core.busy_poll net.ipv4.tcp_autocorking net.core.default_qdisc net.ipv4.tcp_limit_output_bytes net.core.rps_sock_flow_entries 2>&1
  ip route show dev "$dev"; ethtool -l "$dev" 2>/dev/null | tail -5
}

apply() {  # $1 = name, $2 = on | off
  case "$1:$2" in
    base:*|s_*) ;;
    ssai:on) sysctl -q -w net.ipv4.tcp_slow_start_after_idle=0 ;;
    ssai:off) sysctl -q -w net.ipv4.tcp_slow_start_after_idle=1 ;;
    fq:on) tc qdisc replace dev "$dev" root fq ;;
    pfifo:on) tc qdisc replace dev "$dev" root pfifo_fast ;;
    fq:off|pfifo:off) tc qdisc replace dev "$dev" root mq ;;
    initcwnd:on) ip route change $route initcwnd 100 initrwnd 100 ;;
    initcwnd:off) ip route change $route ;;
    gro:on) ethtool -K "$dev" gro off ;;
    gro:off) ethtool -K "$dev" gro on ;;
    tso:on) ethtool -K "$dev" tso off gso off ;;
    tso:off) ethtool -K "$dev" tso on gso on ;;
    coal:on) ethtool -C "$dev" adaptive-rx off rx-usecs 0 tx-usecs 0 || ethtool -C "$dev" adaptive-rx off rx-usecs 0 ;;
    coal:off) ethtool -C "$dev" adaptive-rx on rx-usecs "$rxu" tx-usecs "$txu" || ethtool -C "$dev" adaptive-rx on rx-usecs "$rxu" ;;
    busy*:on) v="${1#busy}"; sysctl -q -w net.core.busy_read="${v:-50}" net.core.busy_poll="${v:-50}" ;;
    busy*:off) sysctl -q -w net.core.busy_read=0 net.core.busy_poll=0 ;;
    bbr:on) modprobe tcp_bbr; sysctl -q -w net.ipv4.tcp_congestion_control=bbr ;;
    dctcp:on) modprobe tcp_dctcp; sysctl -q -w net.ipv4.tcp_congestion_control=dctcp ;;
    bbr:off|dctcp:off) sysctl -q -w net.ipv4.tcp_congestion_control=cubic ;;
    autocork:on) sysctl -q -w net.ipv4.tcp_autocorking=0 ;;
    autocork:off) sysctl -q -w net.ipv4.tcp_autocorking=1 ;;
    notsq:on) sysctl -q -w net.ipv4.tcp_limit_output_bytes=16777216 ;;
    notsq:off) sysctl -q -w net.ipv4.tcp_limit_output_bytes="$tlob" ;;
    rfs:on) sysctl -q -w net.core.rps_sock_flow_entries=32768
            for q in /sys/class/net/"$dev"/queues/rx-*; do echo 4096 > "$q/rps_flow_cnt"; echo ffffffff > "$q/rps_cpus"; done ;;
    rfs:off) for q in /sys/class/net/"$dev"/queues/rx-*; do echo 0 > "$q/rps_flow_cnt"; echo 0 > "$q/rps_cpus"; done
             sysctl -q -w net.core.rps_sock_flow_entries=0 ;;
    *) echo "unknown slot part $1" ;;
  esac
}

sockargs() {
  local a=""
  for p in ${1//+/ }; do case "$p" in
    s_quickack) a="$a --quickack" ;; s_busypoll) a="$a --busy-poll 50" ;; s_sockbuf) a="$a --sockbuf 4194304" ;;
    s_nospin) a="$a --no-spin" ;; s_srvnospin) a="$a --no-server-spin" ;;
  esac; done
  echo "$a"
}

until_t() { local d; d="$(python3 -c "import time,sys; print(max(0.0, float(sys.argv[1]) - time.time()))" "$1")"; sleep "$d"; }

state before | tee "$out/state-before.txt" | head -40
if [ "$SIDE" = server ]; then
  python3 -c 'import secrets; print(secrets.token_hex(16))' > /workspace/xchg-nonce.hex; chmod 600 /workspace/xchg-nonce.hex
  pkill -f "xchg_probe.py serve" || true
  setsid nohup python3 deploy/aws/xchg_probe.py serve --port 8446 --nonce-file /workspace/xchg-nonce.hex --seconds 7200 >/dev/null 2>&1 &
  python3 -c 'import json,sys; print(json.dumps({"host": sys.argv[1], "port": 8446, "nonce": open("/workspace/xchg-nonce.hex").read().strip()}))' "$(hostname -I | awk '{print $1}')" > /workspace/xchg-peer.json
  python3 "$PGW_AGENT" put "$PEER" /workspace/xchg-peer.json
  python3 "$PGW_AGENT" wait "$TPEER" /workspace/xchg-t0 3600 || exit 1
else
  python3 "$PGW_AGENT" wait "$PEER" /workspace/xchg-peer.json 3600 || exit 1
  chmod 600 /workspace/xchg-peer.json
  host="$(python3 -c 'import json; print(json.load(open("/workspace/xchg-peer.json"))["host"])')"
  python3 -c 'import json; print(json.load(open("/workspace/xchg-peer.json"))["nonce"])' > /workspace/xchg-nonce.hex; chmod 600 /workspace/xchg-nonce.hex
  if [ -n "${LANE_PEER:-}" ]; then python3 "$PGW_AGENT" wait "$LANE_PEER" /workspace/lane-toggle.json 600 || exit 1; chmod 600 /workspace/lane-toggle.json; fi
  ping -c 3 -M do -s 8973 -q "$host" 2>&1 | tail -3 | tee "$out/pmtu.txt"
  python3 -c 'import time; print(time.time() + 45)' > /workspace/xchg-t0
  python3 "$PGW_AGENT" put "$TPEER" /workspace/xchg-t0
fi
T0="$(cat /workspace/xchg-t0)"
i=0
for slot in "${slots[@]}"; do
  until_t "$(python3 -c "print($T0 + $i * $SLOT)")"
  for p in ${slot//+/ }; do apply "$p" on; done
  if [ "$SIDE" = client ]; then
    sleep 3
    x="--host $host --port 8446 --nonce-file /workspace/xchg-nonce.hex --out $out/exchanges.jsonl $(sockargs "$slot")"
    # shellcheck disable=SC2086
    for t in ${TESTS:-curve/64,1000,1400,3000,9000,18000,36000,72000/0/0/600 trip/20480:25600/158/308/1500}; do
      IFS=/ read -r tl ts tstub tgap tn <<< "$t"
      python3 deploy/aws/xchg_probe.py client $x --label "$slot/$tl" --sizes "$ts" --count "$tn" --stub-us "$tstub" --gap-us "$tgap"
    done
    if [ -n "${LANE_PEER:-}" ]; then  # the lane path test (benchmarks/lane_token_bench.py) inside the slot
      # shellcheck disable=SC2086
      PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current /opt/pgw/bin/python benchmarks/lane_token_bench.py \
          --remote /workspace/lane-toggle.json --host "$host" ${LANE_ARGS:-} --label "$slot" --out "$out/lane.jsonl" > "$out/lane-$i.txt" 2>&1
      echo "lane $slot: $(tr -d '\n' < "$out/lane-$i.txt" | sed 's/  */ /g' | grep -o '"split_us".*"tokens_per_s": [0-9.]*' | cut -c1-260)"
    fi
  fi
  until_t "$(python3 -c "print($T0 + ($i + 1) * $SLOT - 6)")"   # the measurement is over: CPU of this machine at rest
  python3 -c 'import sys, time
def rd():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:8]]
    return sum(v), v[3] + v[4]
a = rd(); time.sleep(3); b = rd()
print(f"idle check {sys.argv[1]}: {100 * (1 - (b[1] - a[1]) / max(1, b[0] - a[0])):.2f} % of all CPUs busy at rest")' "$slot" | tee -a "$out/idle.txt"
  until_t "$(python3 -c "print($T0 + ($i + 1) * $SLOT - 2)")"
  for p in ${slot//+/ }; do apply "$p" off; done
  i=$((i + 1))
done
state after > "$out/state-after.txt"
diff <(tail -n +2 "$out/state-before.txt") <(tail -n +2 "$out/state-after.txt") && echo "settings restored"
[ "$SIDE" = client ] && cat "$out/exchanges.jsonl" | wc -l
exit 0
