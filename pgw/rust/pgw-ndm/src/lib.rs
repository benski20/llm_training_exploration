//! # pgw-ndm: no-download masks. UNREVIEWED DESIGN, experiment only.
//!
//! A client that never holds the int8 weights `W8` gets `W8 r mod 2^32` for its secret one-time masks `r`
//! from the provider, which sees ring-LWE ciphertexts only, and checks the result without the weights.
//! Design, sizes, argument and open questions: `pgw/docs/research/no-download-masks.md`. The algebra is
//! pks-v3's (`pgw.hemask.pks`) with public hash-derived seeds, a public pinned hint and `d` slots per group.
//!
//! * [`arith`]: primes, Montgomery arithmetic, NTTs. Portable: no intrinsics, builds for wasm32.
//! * [`scheme`]: layout, public seeds and the client (group keys, encryption, decryption, check slots).
//! * [`provider`]: the provider's and the publisher's kernels (they hold the public weights).
//! * [`ffi`]: a C ABI over [`provider`] and the public derivations, for the Python provider and export
//!   tool (native builds only).
//! * [`client_abi`]: the client as a C ABI with one global state (`pgw_ndm_*`), exported by this library and,
//!   through it, by the browser core's wasm module (`experiments/browser-client/core`).
//!
//! Bit-identical to the numpy prototype `experiments/no-download-masks/nd_masks.py`
//! (`tests/native/test_ndm_native.py` compares every stage).

pub mod arith;
pub mod client_abi;
pub mod provider;
pub mod scheme;
#[cfg(not(target_arch = "wasm32"))]
pub mod ffi;

pub use scheme::{Group, Layout, NdmError, Pending, Public};
