#!/usr/bin/env bash
# Headless Chromium on a PATCHED COPY of the browser client (core-speed.patch + web-speed.patch applied):
# tokens and first logits must equal the native reference with local linears on.
#   speed/run_browser.sh <patched browser-client dir> <assets dir> <ref.json> <ws port> <local mask> [tokens]
set -euo pipefail
BC=$1 ASSETS=$2 REF=$3 PORT=$4 MASK=$5 TOKENS=${6:-24}
TARGET=${CARGO_TARGET_DIR:-/dev/shm/speed/target}
(cd "$BC/core" && CARGO_TARGET_DIR=$TARGET RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown >/dev/null 2>&1)
cd "$BC"
node tools/run.js --assets "$ASSETS" --ref "$REF" --tokens "$TOKENS" --prompt "Write two sentences about the sea." \
  --ws "ws://127.0.0.1:$PORT/pgw/v1/stream" --wasm "$TARGET/wasm32-unknown-unknown/release/pgw_web_core.wasm" \
  --local "$MASK" 2>/dev/null
