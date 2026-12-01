//! AVX-512 quantize / mask / pack of one row for the common trip shape (`K = 32`, a capped ring with
//! `A <= 16`, the integer sum of squares, a window of one or two widths, no `x_hat` output).
//!
//! The same operations per element as [`super::prepare_row`], on narrower intermediates:
//!
//! * the candidates of each width are kept as `i16` (`|q| <= 2^(A-1) - 1 < 2^15`) instead of `i64`:
//!   a quarter of a megabyte less scratch per 27648-wide row, written once and read once;
//! * each candidate is the reference's `clip(x / s)` with the true float64 division, rounded with the
//!   same magic constant, and its square is added to the same exact integer sum (wrapping 64-bit adds:
//!   the order does not matter);
//! * the width is still selected with a mask over both candidates (no secret-dependent address), then
//!   `x_hat = q + r mod 2^32` is written straight into the payload as little-endian words and the
//!   selected `q` (the centered `x_hat - r`) is kept for the prime input half.
//!
//! Every loop runs over `n` whatever the values; the bits are those of the generic kernel (`cargo test
//! trip::tests::quant512` and `tests/native/test_trip_quant512.py` compare them).

use crate::prepare::{biased_to_i64, quant_biased, MAGIC_BITS, ROUND_MAGIC};
use std::arch::x86_64::*;

/// Quantize `x` at `WIDTHS` (1 or 2) scales into `q[w]` (`i16`) and return each width's exact
/// integer sum of squares.
///
/// # Safety
/// The CPU must support AVX-512 F/DQ/VL/BW; `q0.len() == q1.len() == x.len()`; `qm[w] < 2^15`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub(super) unsafe fn quant_widths<const WIDTHS: usize>(
    x: &[f32],
    s: [f64; 2],
    qm: [f64; 2],
    q0: &mut [i16],
    q1: &mut [i16],
) -> [i64; 2] {
    let n = x.len();
    debug_assert!(q0.len() == n && (WIDTHS < 2 || q1.len() == n));
    let n8 = n / 8 * 8;
    let magic = _mm512_set1_pd(ROUND_MAGIC);
    let mbits = _mm512_set1_epi64(MAGIC_BITS);
    let (s0, s1) = (_mm512_set1_pd(s[0]), _mm512_set1_pd(s[1]));
    let (lo0, hi0) = (_mm512_set1_pd(-qm[0]), _mm512_set1_pd(qm[0]));
    let (lo1, hi1) = (_mm512_set1_pd(-qm[1]), _mm512_set1_pd(qm[1]));
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut i = 0;
    while i < n8 {
        // SAFETY: i + 8 <= n for x, q0 and q1.
        let xd = _mm512_cvtps_pd(_mm256_loadu_ps(x.as_ptr().add(i)));
        let c = _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(xd, s0), lo0), hi0);
        let q = _mm512_sub_epi64(_mm512_castpd_si512(_mm512_add_pd(c, magic)), mbits);
        _mm_storeu_si128(q0.as_mut_ptr().add(i).cast::<__m128i>(), _mm512_cvtepi64_epi16(q));
        a0 = _mm512_add_epi64(a0, _mm512_mul_epi32(q, q));
        if WIDTHS == 2 {
            let c = _mm512_min_pd(_mm512_max_pd(_mm512_div_pd(xd, s1), lo1), hi1);
            let q = _mm512_sub_epi64(_mm512_castpd_si512(_mm512_add_pd(c, magic)), mbits);
            _mm_storeu_si128(q1.as_mut_ptr().add(i).cast::<__m128i>(), _mm512_cvtepi64_epi16(q));
            a1 = _mm512_add_epi64(a1, _mm512_mul_epi32(q, q));
        }
        i += 8;
    }
    let mut l0 = [0i64; 8];
    let mut l1 = [0i64; 8];
    _mm512_storeu_si512(l0.as_mut_ptr().cast(), a0);
    _mm512_storeu_si512(l1.as_mut_ptr().cast(), a1);
    let mut sums = [l0.iter().fold(0i64, |a, b| a.wrapping_add(*b)), l1.iter().fold(0i64, |a, b| a.wrapping_add(*b))];
    for j in n8..n {
        let v = biased_to_i64(quant_biased(x[j], s[0], qm[0]));
        q0[j] = v as i16;
        let qi = i64::from(v as i32);
        sums[0] = sums[0].wrapping_add(qi.wrapping_mul(qi));
        if WIDTHS == 2 {
            let v = biased_to_i64(quant_biased(x[j], s[1], qm[1]));
            q1[j] = v as i16;
            let qi = i64::from(v as i32);
            sums[1] = sums[1].wrapping_add(qi.wrapping_mul(qi));
        }
    }
    sums
}

/// Select `q = (q0 & !m1) | (q1 & m1)` (`m1`: all ones iff the second width was chosen), write
/// `x_hat = q + r mod 2^32` as little-endian words into `payload` and `q` (as `i32` bits) into `xq`.
///
/// # Safety
/// The CPU must support AVX-512 F/DQ/VL/BW; `q0`, `q1`, `r`, `xq` have `n` elements and `payload`
/// `4 n` bytes.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx512bw")]
pub(super) unsafe fn mask_pack(q0: &[i16], q1: &[i16], m1: i16, r: &[i64], payload: &mut [u8], xq: &mut [u32]) {
    let n = r.len();
    debug_assert!(q0.len() == n && q1.len() == n && xq.len() == n && payload.len() == 4 * n);
    let n16 = n / 16 * 16;
    let mv = _mm256_set1_epi16(m1);
    let mut i = 0;
    while i < n16 {
        // SAFETY: i + 16 <= n for every slice (4 (i + 16) <= payload.len()).
        let a = _mm256_loadu_si256(q0.as_ptr().add(i).cast());
        let b = _mm256_loadu_si256(q1.as_ptr().add(i).cast());
        let sel = _mm256_or_si256(_mm256_andnot_si256(mv, a), _mm256_and_si256(mv, b));
        let q = _mm512_cvtepi16_epi32(sel);
        let rlo = _mm512_cvtepi64_epi32(_mm512_loadu_si512(r.as_ptr().add(i).cast()));
        let rhi = _mm512_cvtepi64_epi32(_mm512_loadu_si512(r.as_ptr().add(i + 8).cast()));
        let rr = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(rlo), rhi);
        _mm512_storeu_si512(payload.as_mut_ptr().add(4 * i).cast(), _mm512_add_epi32(q, rr));
        _mm512_storeu_si512(xq.as_mut_ptr().add(i).cast(), q);
        i += 16;
    }
    for j in n16..n {
        let qv = i32::from((q0[j] & !m1) | (q1[j] & m1));
        let v = (qv as u32).wrapping_add(r[j] as u32);
        payload[4 * j..4 * j + 4].copy_from_slice(&v.to_le_bytes());
        xq[j] = qv as u32;
    }
}
