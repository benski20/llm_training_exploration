#!/bin/bash
# Plain masks against provider-assisted masks (pks-v3) on this client against the provider named by PEER
# (deploy/aws/he_masks_bench.py): for each configuration, with an empty stock, one long prompt (PROMPT_TOKENS prompt
# + TOKENS answer tokens: seconds to the first token, tokens/s over the whole request), then the idle supply in
# slots/s with the client's CPU and network bytes per slot, then a short warm answer; at the end the answers of all
# configurations are compared bit for bit (the job fails when they differ).
# Each long request's time to the first token is split into start, wait for masks, prompt pass and decode
# (phases); after the cold request the long request runs again with its masks in stock (the prompt pass alone), a
# short answer runs while the factory refills (tokens/s beside a filling factory) and the refill is timed (idle
# slots/s over a long window); EXTRA=--no-warm skips those three.
# Vars: PEER, MODEL, NAME; SCHEMES (plain,pks-v3: a comma list of scheme[:workers[:threads]], e.g.
# plain,pks-v3,plain:8:2,pks-v3:16; plain alone is the library's default, one mask process with a thread per mask core;
# plain:percore a single-thread mask process per mask core (the mask_per_core option); plain:1:1 one single-thread
# mask process, the base line), PROMPT_TOKENS (4000), TOKENS (256), SECONDS_ (150: the idle supply window),
# TARGET_SLOTS (0: the long request rounded up to whole 1024-slot segments, 5,120 slots = 31.7 GB of masks at 7B;
# set explicitly because a stock sized by a GB budget is capped by the machine's memory and a request larger than
# the stock is refused), REQ_TIMEOUT (3600 s per request, the wait for masks included), TIMEOUT (seconds for the
# whole job: interrupted after that, what it measured is kept), EXTRA (more he_masks_bench.py arguments, e.g. --preview), DONE (optional: a peer object written at the
# end, for a provider job's AFTER=); any PGW_* / OMP_* variable given with --var reaches the client process.
# Long prompts (SPEC 9.4d; each result's cold.prompt_pass has the client's prompt-pass timings and the channel its
# trips took; cold.digest and identity.digests hold SHA-256 digests of the prompt and of the answer's tokens and
# log-probabilities, for comparing separate jobs). On by default: prompt trips in blocks the trip lane takes
# (--var PGW_PROMPT_LANE=0 turns it off) and, with EXTRA="--opt mask_admission=overcommit", a prompt pass that
# starts when the masks of its first 256 rows exist (--var PGW_PROMPT_STREAM=0 turns it off; =always chunks the
# prompt pass even when its masks are in stock). With the streamed prompt pass the stock need not hold the
# request: set TARGET_SLOTS (e.g. 5120) for PROMPT_TOKENS above it. --var PGW_MASK_READ_THREADS=0 and --var
# PGW_PROMPT_CHECK_SPLIT=0 turn the side-by-side mask reads and the split check of prompt blocks off (A/B).
# --var PGW_PROMPT_BLOCK_THREADS=0 works on the blocks of a prompt trip one after the other, as before (A/B; with
# it on, prompt_pass.profile's prepare_ms and finish_ms are sums over the block threads: compare pass_ms).
# The client's float work of a prompt pass and the factory's pacing beside it (all on by default; for an A/B:
# --var PGW_ATTN_ROWBLOCK=0 --var PGW_ATTN_PROMPT_THREADS=8 --var PGW_FLOAT_ROW_PAR=0
# --var PGW_MASK_YIELD_PROMPT_FOLLOW=0). Each long request records io (storage reads of the client process,
# seconds and bytes of its mask reads, lowest MemAvailable) and prompt_pass.prompt_stream_wait_s.
# The provider must serve maskgen wire v3 (PGW_SERVICE_MASKGEN_V3=true: the provider job's default here).
# Disk: every configuration provisions the model into its own cache (7B: about 45 GB with its stock; removed after
# the configuration unless EXTRA has --keep-stores). Memory: the stock lives in the page cache beside the model's
# files; on a 64 GB client a 7B stock of 5,120 slots fits, a 32B one does not (lower PROMPT_TOKENS there).
set -uo pipefail
cd /opt/pgw-src/current
export PYTHONPATH=/opt/pgw-src/current/src:/opt/pgw-src/current
py=/opt/pgw/bin/python
pf="/workspace/peer-$PEER.json"
python3 "$PGW_AGENT" wait "$PEER" "$pf" 5400 || exit 1
chmod 600 "$pf"
j() { $py -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$pf" "$1"; }
export PGW_API_KEY="$(j key)"
out="$PGW_JOB_RESULT_DIR/hemasks-$NAME"; mkdir -p "$out"
top -b -n 1 -d 1 | head -4 > "$out/top-before.txt"
df -h "${CACHE:-/workspace}" | tail -1 > "$out/disk-before.txt"
# the link, as both schemes see it (pks-v3 moves about 13 MB per mask slot at 7B over it)
if command -v iperf3 >/dev/null; then for p in 1 8; do
  iperf3 -c "$(j host)" -P "$p" -t 6 -J > "$out/iperf3-up-P$p.json" 2>/dev/null
  iperf3 -c "$(j host)" -P "$p" -t 6 -R -J > "$out/iperf3-down-P$p.json" 2>/dev/null
done; fi
# shellcheck disable=SC2086
${TIMEOUT:+timeout -s INT $TIMEOUT} $py deploy/aws/he_masks_bench.py --model "$MODEL" --schemes "${SCHEMES:-plain,pks-v3}" \
    --prompt-tokens "${PROMPT_TOKENS:-4000}" --answer-tokens "${TOKENS:-256}" --rate-seconds "${SECONDS_:-150}" \
    --target-slots "${TARGET_SLOTS:-0}" --timeout "${REQ_TIMEOUT:-3600}" \
    --cache "${CACHE:-/workspace/pgw-hemasks}" --out "$out" ${EXTRA:-}
rc=$?
[ -n "${TIMEOUT:-}" ] && echo "bench rc $rc (124: stopped at the ${TIMEOUT} s limit)"
$py - "$out/results.json" <<'EOF'
import json, sys
try:
    r = json.load(open(sys.argv[1]))
except Exception as exc:
    print(f"no results: {type(exc).__name__}"); sys.exit(0)
print(f"model {r.get('model')}, {r.get('host_cpus')} CPUs")
for name, d in (r.get("schemes") or {}).items():
    c, q, p = d.get("cold") or {}, d.get("rate") or {}, d.get("prepare") or {}
    print(f"{name:14s} prepare {p.get('seconds')} s | cold: first token {c.get('ttft_s')} s, whole request "
          f"{c.get('seconds')} s, {c.get('tokens_per_s_whole_request')} tok/s, decode {c.get('decode_tokens_per_s')} "
          f"tok/s, {c.get('slots_used')} slots | idle supply {q.get('slots_per_s')} slots/s, CPU "
          f"{q.get('cpu_s_per_slot')} s/slot, net up/down {q.get('net_up_mb_per_slot')}/"
          f"{q.get('net_down_mb_per_slot')} MB/slot | errors {d.get('errors')}")
    ms = ((c.get("supply") or {}).get("mask_supply") or {})
    print(f"{'':14s} factory {ms.get('workers')} x {ms.get('threads')} ({ms.get('layout_reason')}; expected fill "
          f"{ms.get('fill_slots_per_s')} slots/s, limit {ms.get('max_slots_per_s')}, decode threads "
          f"{ms.get('decode_threads')}; last scale {ms.get('last_scale')})")
    for part in ("cold", "long_warm", "busy", "short"):
        x = d.get(part) or {}
        ph = x.get("phases") or {}
        if ph:
            print(f"{'':14s} {part}: start {ph.get('start_s')} s, wait for masks {ph.get('mask_wait_s')} s (fill "
                  f"{ph.get('fill_slots_per_s')} slots/s, first masks after {ph.get('first_masks_after_s')} s), "
                  f"prompt pass {ph.get('prefill_s')} s, decode {ph.get('decode_s')} s at "
                  f"{x.get('decode_tokens_per_s')} tok/s (by quarter {ph.get('decode_tokens_per_s_by_quarter')}); "
                  f"factory layouts {ph.get('factory_layouts')}; factory modes {ph.get('factory_mode_seconds')}")
    f = d.get("refill") or {}
    if f:
        print(f"{'':14s} refill: {f.get('stock_start')} -> {f.get('stock_end')} slots at {f.get('slots_per_s')} "
              f"slots/s, CPU {f.get('cpu_s_per_slot')} s/slot")
print("identity:", json.dumps(r.get("identity")))
print("errors:", r.get("errors"))
EOF
free -g | head -2; df -h "${CACHE:-/workspace}" | tail -1
if [ -n "${DONE:-}" ]; then echo "$rc" > /tmp/done-marker; python3 "$PGW_AGENT" put "$DONE" /tmp/done-marker; fi
exit $rc
