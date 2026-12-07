//! C ABI for the Python provider (`pgw.service.browser_ndm`) and the export tool: public derivations and
//! the kernels of [`crate::provider`]. Every function returns 0, or -1 for arguments that cannot be right
//! (nothing is written then). Lengths are in elements of the pointed-to type.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use crate::provider;
use crate::scheme::{public_seeds, ring_rows, ks_a, Layout, BODY_BYTES, NR, NU, REPLY_BITS};
use std::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};

unsafe fn text<'a>(p: *const u8, len: usize) -> Option<&'a str> {
    std::str::from_utf8(sl(p, len)).ok()
}

/// The public key-switching `a`-parts of a model, Montgomery form: `out` has `4 * rank * 8192` values.
#[no_mangle]
pub unsafe extern "C" fn ndm_ks_a(fp: *const u8, fp_len: usize, d: u32, out: *mut u32) -> i32 {
    let (Some(lay), Some(fp)) = (Layout::new(d as usize), text(fp, fp_len)) else { return -1 };
    let mut k = ks_a(&public_seeds(fp).1, lay);
    provider::to_mont(&mut k, lay);
    slm(out, k.len()).copy_from_slice(&k);
    0
}

/// `count` public upload ring elements of matrix `linear`: `out` has `count * 4096` values.
#[no_mangle]
pub unsafe extern "C" fn ndm_ring_rows(fp: *const u8, fp_len: usize, linear: *const u8, linear_len: usize, count: usize,
                                       out: *mut u64) -> i32 {
    let (Some(fp), Some(linear)) = (text(fp, fp_len), text(linear, linear_len)) else { return -1 };
    let out = slm(out, count * NU);
    // in pieces: one ring element is 32 KB of stream
    for (i, o) in out.chunks_mut(256 * NU).enumerate() {
        o.copy_from_slice(&ring_rows(&public_seeds(fp).0, linear, i * 256, o.len() / NU));
    }
    0
}

/// A reply key from the wire (`rank * 110592` bytes) to `4 * rank * 8192` values. -1: malformed.
#[no_mangle]
pub unsafe extern "C" fn ndm_unpack_key(wire: *const u8, len: usize, d: u32, out: *mut u32) -> i32 {
    let Some(lay) = Layout::new(d as usize) else { return -1 };
    match provider::unpack_key(sl(wire, len), lay) {
        Some(k) => {
            slm(out, k.len()).copy_from_slice(&k);
            0
        }
        None => -1,
    }
}

/// Upload bodies from the wire: `count` values of 7 bytes.
#[no_mangle]
pub unsafe extern "C" fn ndm_unpack_bodies(wire: *const u8, count: usize, out: *mut u64) -> i32 {
    for (o, c) in slm(out, count).iter_mut().zip(sl(wire, count * BODY_BYTES).chunks_exact(BODY_BYTES)) {
        let mut b = [0u8; 8];
        b[..BODY_BYTES].copy_from_slice(c);
        *o = u64::from_le_bytes(b);
    }
    0
}

/// Reply values to the wire: `count` values of 36 bits into `ceil(count * 36 / 8)` bytes.
#[no_mangle]
pub unsafe extern "C" fn ndm_pack_reply(vals: *const u64, count: usize, out: *mut u8) -> i32 {
    let out = slm(out, (count * REPLY_BITS).div_ceil(8));
    out.iter_mut().for_each(|b| *b = 0);
    for (i, &v) in sl(vals, count).iter().enumerate() {
        let bit = i * REPLY_BITS;
        let x = (v as u128 & ((1 << REPLY_BITS) - 1)) << (bit % 8);
        for (k, o) in out[bit / 8..].iter_mut().take(6).enumerate() {
            *o |= (x >> (8 * k)) as u8;
        }
    }
    0
}

/// `y = W b mod 2^56` (`w`: `m x n` int8; `b`: `n x slots`; `y`: `m x slots`).
#[no_mangle]
pub unsafe extern "C" fn ndm_gemm(w: *const i8, m: usize, n: usize, b: *const u64, slots: usize, y: *mut u64,
                                  threads: usize) -> i32 {
    provider::gemm(sl(w, m * n), m, n, sl(b, n * slots), slots, slm(y, m * slots), threads);
    0
}

/// The key-switch operand of `rows` rows (a multiple of the pack; `w`: `rows x n_pad` int8, zero-padded;
/// `a_ring`: `n_pad / rank` ring elements): `out` has `rows / pack * 4 * rank * 8192` values.
#[no_mangle]
pub unsafe extern "C" fn ndm_operand(w: *const i8, rows: usize, n_pad: usize, a_ring: *const u64, d: u32, out: *mut u32,
                                     threads: usize) -> i32 {
    let Some(lay) = Layout::new(d as usize) else { return -1 };
    if rows % lay.pack() != 0 || n_pad % lay.rank() != 0 {
        return -1;
    }
    provider::operand_ntt(sl(w, rows * n_pad), n_pad, sl(a_ring, n_pad / lay.rank() * NU), lay,
                          slm(out, rows / lay.pack() * 4 * lay.rank() * NR), threads);
    0
}

/// Publisher: the hint of `blocks` blocks (`out`: `blocks * 2 * 8192 * 3` bytes).
#[no_mangle]
pub unsafe extern "C" fn ndm_hint(op: *const u32, blocks: usize, k_mont: *const u32, d: u32, out: *mut u8, threads: usize) -> i32 {
    let Some(lay) = Layout::new(d as usize) else { return -1 };
    let per = 4 * lay.rank() * NR;
    provider::hint(sl(op, blocks * per), sl(k_mont, per), lay, slm(out, blocks * 2 * NR * 3), threads);
    0
}

/// Provider: the 36-bit reply values of `rows` rows (`y`, `out`: `rows x slots`).
#[no_mangle]
pub unsafe extern "C" fn ndm_reply(y: *const u64, rows: usize, slots: usize, op: *const u32, beta_mont: *const u32, d: u32,
                                   out: *mut u64, threads: usize) -> i32 {
    let Some(lay) = Layout::new(d as usize) else { return -1 };
    if rows % lay.pack() != 0 || slots == 0 || slots > lay.d {
        return -1;
    }
    let per = 4 * lay.rank() * NR;
    provider::reply(sl(y, rows * slots), slots, sl(op, rows / lay.pack() * per), sl(beta_mont, per), lay,
                    slm(out, rows * slots), threads);
    0
}

/// `M x_hat mod 2^32` (`w`: `m x n` int8; `x`: `rows x n`; `y`: `rows x m`).
#[no_mangle]
pub unsafe extern "C" fn ndm_apply32(w: *const i8, m: usize, n: usize, x: *const u32, rows: usize, y: *mut u32,
                                     threads: usize) -> i32 {
    provider::apply32(sl(w, m * n), m, n, sl(x, rows * n), rows, slm(y, rows * m), threads);
    0
}
