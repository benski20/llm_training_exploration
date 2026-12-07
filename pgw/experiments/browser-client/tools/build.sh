#!/usr/bin/env bash
# Build pgw_web_core.wasm into web/ and rewrite web/BUILD.md with the hashes.
#   tools/build.sh            (needs: rustup target add wasm32-unknown-unknown)
#   tools/build.sh --dev-shim OUT.wasm
#       DEVELOPMENT ONLY: a build with core/src/dev_shim.rs (the calls the no-download-masks core will export),
#       written to OUT.wasm and never to web/. For tools/run_thin.js until that core is merged.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
target="${CARGO_TARGET_DIR:-/dev/shm/bc/target}"
cd "$here/core"
if [ "${1:-}" = "--dev-shim" ]; then
  CARGO_TARGET_DIR="$target/dev-shim" RUSTFLAGS="-C target-feature=+simd128" \
    cargo build --release --locked --target wasm32-unknown-unknown --features dev-shim
  cp "$target/dev-shim/wasm32-unknown-unknown/release/pgw_web_core.wasm" "$2"
  echo "dev-shim wasm (not for deployment): $2"
  exit 0
fi
CARGO_TARGET_DIR="$target" RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --locked --target wasm32-unknown-unknown
cp "$target/wasm32-unknown-unknown/release/pgw_web_core.wasm" "$here/web/pgw_web_core.wasm"
chmod 644 "$here/web/pgw_web_core.wasm"
cd "$here/web"
files="app.js client.js favicon.svg index.html localworker.js maskworker.js pgw_web_core.wasm store.js style.css tokenizer.js worker.js"
# the remote weight source of the "no model download" mode (NDM.md): hashed by the page only where /c/config has "ndm": true
files_ndm="app.js client.js favicon.svg index.html localworker.js maskworker.js ndm.js pgw_web_core.wasm store.js style.css tokenizer.js worker.js"
ndm_row=""
if [ -f ndm.js ]; then ndm_row="| page bundle on a server that offers \"No model download\" (the same list with \`ndm.js\`) | \`$(sha256sum $files_ndm | sha256sum | cut -d' ' -f1)\` |"; fi
wasm_sha="$(sha256sum pgw_web_core.wasm | cut -d' ' -f1)"
bundle_sha="$(sha256sum $files | sha256sum | cut -d' ' -f1)"
cat > BUILD.md <<EOF
# Build of the page's WebAssembly core

\`pgw_web_core.wasm\` is committed so that deployment needs no Rust toolchain. To rebuild it (and this file):

\`\`\`bash
rustup target add wasm32-unknown-unknown      # once
cd pgw/experiments/browser-client && tools/build.sh
\`\`\`

which runs, in \`core/\`:

\`\`\`bash
CARGO_TARGET_DIR=/dev/shm/bc/target RUSTFLAGS="-C target-feature=+simd128" \\
  cargo build --release --locked --target wasm32-unknown-unknown
cp /dev/shm/bc/target/wasm32-unknown-unknown/release/pgw_web_core.wasm ../web/
\`\`\`

Built with \`$(rustc --version)\`. No wasm-bindgen, no post-processing. The output depends on the compiler
version: compare hashes only between builds made with the same toolchain.

| what | SHA-256 |
|---|---|
| \`pgw_web_core.wasm\` ($(stat -c %s pgw_web_core.wasm) bytes) | \`$wasm_sha\` |
| page bundle (the value the page shows under "About this preview") | \`$bundle_sha\` |
$ndm_row

The bundle value is the SHA-256 of the \`sha256sum\` lines of the page's files in name order:

\`\`\`bash
cd web && sha256sum $files | sha256sum
\`\`\`

It changes whenever any of those files changes; publish the value of the deployed version.
EOF
echo "wasm   $wasm_sha"
echo "bundle $bundle_sha"
