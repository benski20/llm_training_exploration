#!/usr/bin/env bash
# Exactness of the page on model STRUCTURES that Qwen2.5-0.5B does not have, without a large pack.
#
# For each structure: a small random pack (tools/synth_pack.py), a CPU provider on loopback serving it, the
# public files (tools/export_assets.py), the native reference (tools/reference.py) and the page in headless
# Chromium (tools/run.js, scenarios main and stream): prompt ids, tokens and first logits must equal the
# native reference in memory mode, with ?local=0, and in streaming mode.
#
# Why: the first run of the real 7B gave wrong tokens although 0.5B was exact. 7B has an LM head of its own
# (tie_word_embeddings false) and the page derived the head from the embeddings. Nothing at 0.5B can show
# that. Run this after any change to the core, the page or the exporter.
#
#   tools/run_structure.sh [--tokenizer DIR] [--work DIR] [--port N] [--only name,name] [--web DIR]
#   exit code 0 only if every structure passed. Needs about 1 GB in --work (default /dev/shm/bc/structure).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
pgw="$(cd "$here/../.." && pwd)"
tok=/root/.pgw-client-demo/packs/qwen2.5-0.5b-instruct/tokenizer
work=/dev/shm/bc/structure
port=18631
only=""
web=""
while [ $# -gt 0 ]; do
  case "$1" in
    --tokenizer) tok="$2"; shift 2 ;;
    --work) work="$2"; shift 2 ;;
    --port) port="$2"; shift 2 ;;
    --only) only="$2"; shift 2 ;;
    --web) web="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
export PYTHONPATH="$pgw/src"

# name | synth_pack.py options. Qwen2.5-0.5B is tied, head_dim 64, 14 heads on 2 key/value heads.
structures=(
  "untied-hd128|--untied --hidden 256 --heads 2 --kv-heads 1 --inter 1352 --layers 3"
  "untied-gqa7-hd128|--untied --hidden 896 --heads 7 --kv-heads 1 --inter 4736 --layers 2"
  "tied-hd128-gqa3|--hidden 384 --heads 3 --kv-heads 1 --inter 2032 --layers 2"
  "untied-odd-sizes|--untied --hidden 328 --heads 4 --kv-heads 2 --inter 1004 --layers 4"
)

failed=""
spid=""
cleanup() { if [ -n "$spid" ]; then kill "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; fi; }
trap cleanup EXIT
mkdir -p "$work"
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then echo "port $port is in use: choose another with --port" >&2; exit 2; fi
for entry in "${structures[@]}"; do
  name="${entry%%|*}"
  opts="${entry#*|}"
  if [ -n "$only" ] && [[ ",$only," != *",$name,"* ]]; then continue; fi
  d="$work/$name"
  rm -rf "$d"
  mkdir -p "$d"
  echo "=== $name: $opts"
  # shellcheck disable=SC2086
  python "$here/tools/synth_pack.py" --out "$d/pack" --name "synthetic-$name" --tokenizer-from "$tok" $opts 2>/dev/null | tail -1
  PGW_SERVICE_ALLOW_UNAUTHENTICATED=true PGW_SERVICE_HOST=127.0.0.1 PGW_SERVICE_PORT="$port" PGW_SERVICE_DEVICE=cpu \
    PGW_SERVICE_PACKS="[\"$d/pack\"]" PGW_SERVICE_RINGS='["K32A12C27"]' python -m pgw.cli service serve >"$d/service.log" 2>&1 &
  spid=$!
  python "$here/tools/export_assets.py" --pack "$d/pack" --out "$d/assets" --max-pos 256 >"$d/export.json"
  python "$here/tools/reference.py" --pack "$d/pack" --tokens 6 --max-pos 256 --out "$d/ref.json" \
    --case "What is the capital of France? Answer in one word." --case "Write two sentences about the sea." \
    --case "Name one large city in Italy.|||What country is it in? One word." >"$d/reference.log"
  for _ in $(seq 1 120); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then break; fi
    if ! kill -0 "$spid" 2>/dev/null; then echo "the provider stopped: see $d/service.log" >&2; exit 1; fi
    sleep 0.5
  done
  if node "$here/tools/run.js" --assets "$d/assets" --ref "$d/ref.json" --shots "$d/shots" --only main,stream \
       --upstream "ws://127.0.0.1:$port/pgw/v1/stream" ${web:+--web "$web"} >"$d/run.log" 2>&1 \
     && node "$here/tools/run_rows.js" --assets "$d/assets" --ref "$d/ref.json" --rows 3 \
       --upstream "ws://127.0.0.1:$port/pgw/v1/stream" ${web:+--web "$web"} >"$d/rows.json" 2>&1; then
    echo "PASS  $name  ($(grep -c '^PASS' "$d/run.log") checks; 3 rows per pass: same tokens, fixed schedule)"
  else
    echo "FAIL  $name"
    grep "^FAIL" "$d/run.log" || { tail -5 "$d/run.log"; [ -f "$d/rows.json" ] && tail -5 "$d/rows.json"; }
    failed="$failed $name"
  fi
  cleanup
  spid=""
  if [ -z "${KEEP:-}" ]; then rm -rf "$d/pack" "$d/assets" "$d/shots"; fi
done
if [ -n "$failed" ]; then echo "FAILED:$failed"; exit 1; fi
echo "every structure equals the native reference"
