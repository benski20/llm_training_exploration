# Build of the page's WebAssembly core

`pgw_web_core.wasm` is committed so that deployment needs no Rust toolchain. To rebuild it (and this file):

```bash
rustup target add wasm32-unknown-unknown      # once
cd pgw/experiments/browser-client && tools/build.sh
```

which runs, in `core/`:

```bash
CARGO_TARGET_DIR=/dev/shm/bc/target RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --locked --target wasm32-unknown-unknown
cp /dev/shm/bc/target/wasm32-unknown-unknown/release/pgw_web_core.wasm ../web/
```

Built with `rustc 1.97.0 (2d8144b78 2026-07-07)`. No wasm-bindgen, no post-processing. The output depends on the compiler
version: compare hashes only between builds made with the same toolchain.

| what | SHA-256 |
|---|---|
| `pgw_web_core.wasm` (225328 bytes) | `c04931d5d7750f7d7c7aa5b4375b5085b36ad46588516e572f07804f14fd1771` |
| page bundle (the value the page shows under "About this preview") | `87207b8625abc58edb38fa404a1e5039aabd673cfc8f71118bc8cce2bf52172b` |
| page bundle on a server that offers "No model download" (the same list with `ndm.js`) | `62f42e6d5557948d56c5fdd2345856726edf3dbb779e3c87c311231cb99f837b` |

The bundle value is the SHA-256 of the `sha256sum` lines of the page's files in name order:

```bash
cd web && sha256sum app.js client.js favicon.svg index.html localworker.js maskworker.js pgw_web_core.wasm store.js style.css tokenizer.js worker.js | sha256sum
```

It changes whenever any of those files changes; publish the value of the deployed version.
