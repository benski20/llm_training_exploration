#!/bin/bash
# CPU-only baseline: the same open models run by llama.cpp on this machine alone, with no provider and no
# protocol, so the client server's own speed can be compared with the encrypted path.
# Vars: MODELS ("7B 14B 32B"), QUANTS ("Q8_0 Q4_K_M"), THREADS ("16,32"), LONG (prompt length of the long-prompt run, 4096).
set -uo pipefail
export DEBIAN_FRONTEND=noninteractive
timeout 300 cloud-init status --wait >/dev/null 2>&1 || true
for i in $(seq 60); do fuser /var/lib/dpkg/lock-frontend /var/lib/apt/lists/lock >/dev/null 2>&1 || break; sleep 5; done
apt-get -o DPkg::Lock::Timeout=600 update -qq
apt-get -o DPkg::Lock::Timeout=600 install -y -qq --no-install-recommends build-essential cmake git curl ca-certificates >/dev/null
R="$PGW_JOB_RESULT_DIR"; W=/opt/cpubase; mkdir -p "$W"; cd "$W"
{ lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core"; free -g | head -2; } | tee "$R/machine.txt"
if [ ! -x "$W/llama.cpp/build/bin/llama-bench" ]; then
  git clone -q --depth 1 https://github.com/ggml-org/llama.cpp && (cd llama.cpp && git rev-parse HEAD | tee "$R/llama_cpp_commit.txt" \
    && cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null \
    && cmake --build build -j 32 --target llama-bench 2>&1 | tail -2)
fi
B="$W/llama.cpp/build/bin/llama-bench"; [ -x "$B" ] || { echo "llama-bench did not build"; exit 2; }
T="${THREADS:-16,32}"
for m in ${MODELS:-7B 14B 32B}; do for q in ${QUANTS:-Q8_0 Q4_K_M}; do
  f="Qwen2.5-$m-Instruct-$q.gguf"; t0=$(date +%s)
  curl -sSL --retry 5 -C - -o "$f" "https://huggingface.co/bartowski/Qwen2.5-$m-Instruct-GGUF/resolve/main/$f" || { echo "$f download failed"; continue; }
  echo "$f downloaded in $(( $(date +%s) - t0 )) s, $(du -h "$f" | cut -f1)"
  "$B" -m "$f" -t "$T" -p 512 -n 128 -r 2 -o json > "$R/bench-$m-$q.json" 2> "$R/bench-$m-$q.err"
  echo "$f rc $?"; grep -o '"n_threads": [0-9]*\|"n_prompt": [0-9]*\|"n_gen": [0-9]*\|"avg_ts": [0-9.]*' "$R/bench-$m-$q.json" | paste - - - - 
  if [ "$m" = 7B ] && [ "$q" = Q8_0 ]; then
    "$B" -m "$f" -t "$T" -p "${LONG:-4096}" -n 0 -r 1 -o json > "$R/bench-$m-$q-long.json" 2> "$R/bench-$m-$q-long.err"
    echo "long prompt rc $?"; grep -o '"n_threads": [0-9]*\|"n_prompt": [0-9]*\|"avg_ts": [0-9.]*' "$R/bench-$m-$q-long.json" | paste - - -
  fi
  rm -f "$f"
done; done
echo "baseline complete"
