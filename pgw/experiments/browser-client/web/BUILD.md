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
| `pgw_web_core.wasm` (153041 bytes) | `221eec7baf50e24407f764bd5a9f0d3d2ff915064c6b32d231bcf12c7593abdc` |
| page bundle (the value the page shows under "About this preview") | `9cb7d29a710ff14f1626912d1f6c52a921213a2eaf8ac582a9b517b1979d7397` |


The bundle value is the SHA-256 of the `sha256sum` lines of the page's files in name order:

```bash
cd web && sha256sum app.js client.js favicon.svg index.html localworker.js maskworker.js pgw_web_core.wasm store.js style.css tokenizer.js worker.js | sha256sum
```

It changes whenever any of those files changes; publish the value of the deployed version.
