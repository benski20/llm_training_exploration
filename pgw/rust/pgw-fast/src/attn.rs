//! Row-deterministic attention over the KV cache (`float_ops = "native"`, opt-in; see [`crate::layer`]).
//!
//! Each output row depends only on that row's query and the cache prefix it sees: the same bits
//! whatever the thread count, the instruction set (baseline, AVX2, AVX-512) or the number of rows in
//! the pass (so a speculative verify row equals plain decoding by construction). Per query head `h`
//! (KV head `h / groups`) and row at position `p`, positions `j = 0..=p` are split into **blocks**
//! `[b B, (b + 1) B)` of a fixed size `B` that depends on nothing but the formulation:
//!
//! * `s_j = dot(q, k_j) * scale`: the dot in float32 (16 lane sums over `d mod 16`, then a fixed tree),
//!   widened to float64 and scaled;
//! * `m = max_j s_j` (exact: the order does not matter), `e_j = exp(s_j - m)` in float64
//!   ([`crate::layer::exp_f64`]) rounded to float32;
//! * per block: `den_b = sum_{j in b} e_j` in float64 and `acc_bd = sum_{j in b} e_j * v_jd` in float32,
//!   each from 0 in `j` order;
//! * merge in block order: `den = (((den_0 + den_1) + den_2) + ...)` (float64), `acc_d = (((acc_0d +
//!   acc_1d) + ...)` (float32), `o_d = (acc_d / den) as f32` (the quotient in float64).
//!
//! Two pinned formulations (the gateway and its plaintext reference must select the same one):
//!
//! * **v1** (`block = 0`, the original): one block of any length (`B = infinity`), i.e. plain `j`-order
//!   sums over the whole prefix. Parallel over rows and KV heads (each head's math is unchanged).
//! * **v2 "blocked"** (`block = B > 0`, `B = 256` in `pgw`): parallel over rows, KV heads and blocks.
//!   A row whose prefix fits in one block (`p < B`) has exactly the v1 bits.
//!
//! The KV cache may be stored as float32 or as bfloat16 (`*_bf16` functions; `uint16` bit patterns,
//! rounded to nearest-even from float32 like torch's `.to(torch.bfloat16)`): a bf16 element is widened to
//! float32 exactly, then the same math runs (a separate pinned reference: the cache rounding changes K/V).
//!
//! [`float_rope_attend`] also applies RoPE (torch's `apply_rope` bits: `x * cos + cat(x2, x1) *
//! cat(-sin1, sin2)`, two float32 products and a sum) to q and k of a `qkv` result and writes k and v
//! into the cache at the pass's positions before attending: one call per layer between the `qkv` and
//! `o` linears.

use crate::layer::{exp_f64, verr};
use crate::prepare::pool::Pool;
use numpy::{PyArray2, PyArray3, PyArray4, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// Register this module's functions in `pgw_fast`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(float_rope_attend, m)?)?;
    m.add_function(wrap_pyfunction!(float_rope_attend_bf16, m)?)?;
    m.add_function(wrap_pyfunction!(float_attend, m)?)?;
    m.add_function(wrap_pyfunction!(attn_isa_level, m)?)?;
    m.add_function(wrap_pyfunction!(attn_set_isa_cap, m)?)?;
    m.add_function(wrap_pyfunction!(attn_set_split, m)?)?;
    m.add_function(wrap_pyfunction!(attn_set_rowblock, m)?)?;
    m.add_function(wrap_pyfunction!(attn_prompt_threads, m)?)?;
    m.add_function(wrap_pyfunction!(bf16_round, m)?)?;
    Ok(())
}

/// Block size of the v2 ("blocked") formulation used by `pgw` (positions per block).
pub const ATTN_BLOCK: usize = 256;

/// A KV cache element: float32, or bfloat16 as its `u16` bit pattern.
pub trait Kv: Copy + Send + Sync + 'static {
    /// The element is bfloat16 (`u16` bits).
    const BF16: bool;
    fn f(self) -> f32;
    fn from_f32(x: f32) -> Self;
}

impl Kv for f32 {
    const BF16: bool = false;
    #[inline(always)]
    fn f(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(x: f32) -> f32 {
        x
    }
}

impl Kv for u16 {
    const BF16: bool = true;
    #[inline(always)]
    fn f(self) -> f32 {
        f32::from_bits((self as u32) << 16)
    }
    #[inline(always)]
    fn from_f32(x: f32) -> u16 {
        bf16_rne(x)
    }
}

/// float32 -> bfloat16 bits, round to nearest even (torch's `round_to_nearest_even`; NaN -> 0x7FC0).
#[inline(always)]
pub fn bf16_rne(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

// ---- instruction-set dispatch (same IEEE operations, same order: only the vector width changes) ----

/// Highest instruction-set level allowed (tests lower it): 2 = AVX-512, 1 = AVX2, 0 = baseline.
static ISA_CAP: AtomicU8 = AtomicU8::new(2);

fn isa_detected() -> u8 {
    static L: OnceLock<u8> = OnceLock::new();
    *L.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512dq") && std::is_x86_feature_detected!("avx512vl")
                && std::is_x86_feature_detected!("avx2")
            {
                return 2;
            }
            if std::is_x86_feature_detected!("avx2") {
                return 1;
            }
        }
        0
    })
}

#[inline]
fn isa_level() -> u8 {
    isa_detected().min(ISA_CAP.load(Ordering::Relaxed))
}

/// `dot(a, b)` in float32: 16 lane sums (`d mod 16`, in order), then a fixed pairwise tree.
#[inline(always)]
fn dot32(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0f32; 16];
    let n = a.len().min(b.len());
    let n16 = n / 16 * 16;
    let (a16, b16) = (&a[..n16], &b[..n16]);
    for (ca, cb) in a16.chunks_exact(16).zip(b16.chunks_exact(16)) {
        for j in 0..16 {
            l[j] += ca[j] * cb[j];
        }
    }
    for (j, idx) in (n16..n).enumerate() {
        l[j] += a[idx] * b[idx];
    }
    let mut w = 16;
    while w > 1 {
        w /= 2;
        for j in 0..w {
            l[j] += l[j + w];
        }
    }
    l[0]
}

/// Shapes of one attention problem.
#[derive(Clone, Copy)]
pub struct Dims {
    pub nh: usize,
    pub kvh: usize,
    pub hd: usize,
    pub scale: f64,
}

/// The original single-row v1 kernel, kept as the reference the blocked engine is tested against.
///
/// Per query head: `s_j = (dot32(q, k_j) as f64) * scale`; `m = max_j s_j`; `e_j = exp(s_j - m)` in
/// float64, rounded to float32; `den = sum_j e_j` in float64 (`j` order); `acc_d = sum_j e_j * v_jd` in
/// float32 (`j` order); `o_d = (acc_d / den) as f32` in float64.
pub fn attend_row_ref(q: &[f32], k: &[f32], v: &[f32], len: usize, dm: Dims, out: &mut [f32]) {
    let Dims { nh, kvh, hd, scale } = dm;
    let groups = nh / kvh;
    let stride = kvh * hd;
    let mut s = vec![0f64; len];
    for g in 0..kvh {
        for h in 0..groups {
            let hq = g * groups + h;
            let qh = &q[hq * hd..(hq + 1) * hd];
            for j in 0..len {
                s[j] = dot32(qh, &k[j * stride + g * hd..j * stride + (g + 1) * hd]) as f64 * scale;
            }
            let mut m = f64::NEG_INFINITY;
            for &x in s.iter() {
                m = if x > m { x } else { m };
            }
            let e: Vec<f32> = s.iter().map(|&x| exp_f64(x - m) as f32).collect();
            let mut d = 0f64;
            for &x in e.iter() {
                d += x as f64;
            }
            let mut acc = vec![0f32; hd];
            for j in 0..len {
                let vj = &v[j * stride + g * hd..j * stride + (g + 1) * hd];
                for (a, &vd) in acc.iter_mut().zip(vj) {
                    *a += e[j] * vd;
                }
            }
            for dd in 0..hd {
                out[hq * hd + dd] = (acc[dd] as f64 / d) as f32;
            }
        }
    }
}

/// A raw pointer shared by the units of one call; each unit writes a disjoint range.
#[derive(Clone, Copy)]
struct P<T>(*mut T);
// SAFETY: units write disjoint ranges, and the submitting call outlives every unit (Pool::run).
unsafe impl<T> Send for P<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for P<T> {}

impl<T> P<T> {
    /// `self + n` (a method, so closures capture the whole `P`).
    ///
    /// # Safety
    /// `n` within the allocation.
    #[inline(always)]
    unsafe fn at(self, n: usize) -> P<T> {
        // SAFETY: the caller's.
        P(unsafe { self.0.add(n) })
    }
}

thread_local! {
    /// Per-thread scratch: a K or V row widened to float32, and `e` of one unit.
    static UNIT: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    /// Per-calling-thread scratch of a call: scores, block maxima, row maxima, block dens, block accs.
    static CALL: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Phase A of a unit (row, KV head `g`, block `[j0, j1)`): `s` of the group's heads and their block
/// maxima. `s_t`: the row's scores `(nh, lmax)`; `bm_t`: the row's block maxima `(nh, nbmax)`.
#[inline(always)]
fn scores_body<T: Kv>(q_t: &[f32], k: &[T], j0: usize, j1: usize, g: usize, dm: Dims, s_t: P<f64>, lmax: usize,
                      bm_t: P<f64>, b: usize, nbmax: usize) {
    let Dims { nh, kvh, hd, scale } = dm;
    let groups = nh / kvh;
    let stride = kvh * hd;
    UNIT.with(|u| {
        let mut u = u.borrow_mut();
        let kr = &mut u.0;
        kr.resize(hd, 0.0);
        for j in j0..j1 {
            for (dst, &x) in kr.iter_mut().zip(&k[j * stride + g * hd..j * stride + (g + 1) * hd]) {
                *dst = x.f();
            }
            for h in 0..groups {
                let hq = g * groups + h;
                let sv = dot32(&q_t[hq * hd..(hq + 1) * hd], kr) as f64 * scale;
                // SAFETY: (hq, j) of this row is written by this unit only; in bounds (j < lmax).
                unsafe { *s_t.0.add(hq * lmax + j) = sv };
            }
        }
    });
    for h in 0..groups {
        let hq = g * groups + h;
        // SAFETY: the range was written above by this unit.
        let sl = unsafe { std::slice::from_raw_parts(s_t.0.add(hq * lmax + j0), j1 - j0) };
        let mut m = f64::NEG_INFINITY;
        for &x in sl {
            m = if x > m { x } else { m };
        }
        // SAFETY: (hq, b) is this unit's.
        unsafe { *bm_t.0.add(hq * nbmax + b) = m };
    }
}
/// Phase B of a unit: `e_j`, the block's `den_b` (float64) and `acc_b` (float32) of the group's heads.
/// `m_t`: the row's maxima `(nh,)`; `den_t (nh, nbmax)`, `acc_t (nh, nbmax, hd)`: the row's partials.
#[inline(always)]
fn values_body<T: Kv>(v: &[T], s_t: &[f64], m_t: &[f64], j0: usize, j1: usize, g: usize, dm: Dims, lmax: usize,
                      den_t: P<f64>, acc_t: P<f32>, b: usize, nbmax: usize) {
    let Dims { nh, kvh, hd, .. } = dm;
    let groups = nh / kvh;
    let stride = kvh * hd;
    let n = j1 - j0;
    UNIT.with(|u| {
        let mut u = u.borrow_mut();
        let (vr, e) = &mut *u;
        vr.resize(hd, 0.0);
        e.resize(groups * n, 0.0);
        for h in 0..groups {
            let hq = g * groups + h;
            let mh = m_t[hq];
            for (ej, &sj) in e[h * n..(h + 1) * n].iter_mut().zip(&s_t[hq * lmax + j0..hq * lmax + j1]) {
                *ej = exp_f64(sj - mh) as f32;
            }
        }
        // the group's dens interleaved over heads (independent chains), each in j order
        let mut den = [0f64; 16];
        let mut h0 = 0;
        while h0 < groups {
            let hn = (groups - h0).min(16);
            den[..hn].iter_mut().for_each(|x| *x = 0.0);
            for jj in 0..n {
                for h in 0..hn {
                    den[h] += e[(h0 + h) * n + jj] as f64;
                }
            }
            for h in 0..hn {
                // SAFETY: (hq, b) is this unit's.
                unsafe { *den_t.0.add((g * groups + h0 + h) * nbmax + b) = den[h] };
            }
            h0 += hn;
        }
        for h in 0..groups {
            let hq = g * groups + h;
            // SAFETY: (hq, b, :) is this unit's.
            let a = unsafe { std::slice::from_raw_parts_mut(acc_t.0.add((hq * nbmax + b) * hd), hd) };
            a.iter_mut().for_each(|x| *x = 0.0);
        }
        for jj in 0..n {
            let j = j0 + jj;
            for (dst, &x) in vr.iter_mut().zip(&v[j * stride + g * hd..j * stride + (g + 1) * hd]) {
                *dst = x.f();
            }
            for h in 0..groups {
                let hq = g * groups + h;
                let ej = e[h * n + jj];
                // SAFETY: as above.
                let a = unsafe { std::slice::from_raw_parts_mut(acc_t.0.add((hq * nbmax + b) * hd), hd) };
                for (ad, &vd) in a.iter_mut().zip(vr.iter()) {
                    *ad += ej * vd;
                }
            }
        }
    });
}
/// Phase A of a unit at the best allowed instruction set (see [`scores_body`]).
#[allow(clippy::too_many_arguments)]
fn scores_unit<T: Kv>(q_t: &[f32], k: &[T], j0: usize, j1: usize, g: usize, dm: Dims, s_t: P<f64>, lmax: usize,
                      bm_t: P<f64>, b: usize, nbmax: usize) {
    #[cfg(target_arch = "x86_64")]
    if dm.hd % 16 == 0 {
        match isa_level() {
            // SAFETY: the CPU has the features (isa_detected); the unit's ranges are in bounds.
            2 => return unsafe { simd::scores_512::<T>(q_t, k, j0, j1, g, dm, s_t, lmax, bm_t, b, nbmax) },
            // SAFETY: as above.
            1 => return unsafe { simd::scores_256::<T>(q_t, k, j0, j1, g, dm, s_t, lmax, bm_t, b, nbmax) },
            _ => {}
        }
    }
    scores_body::<T>(q_t, k, j0, j1, g, dm, s_t, lmax, bm_t, b, nbmax)
}

/// Phase B of a unit at the best allowed instruction set (see [`values_body`]).
#[allow(clippy::too_many_arguments)]
fn values_unit<T: Kv>(v: &[T], s_t: &[f64], m_t: &[f64], j0: usize, j1: usize, g: usize, dm: Dims, lmax: usize,
                      den_t: P<f64>, acc_t: P<f32>, b: usize, nbmax: usize) {
    #[cfg(target_arch = "x86_64")]
    if dm.hd % 16 == 0 {
        match isa_level() {
            // SAFETY: as in scores_unit.
            2 => return unsafe { simd::values_512::<T>(v, s_t, m_t, j0, j1, g, dm, lmax, den_t, acc_t, b, nbmax) },
            // SAFETY: as above.
            1 => return unsafe { simd::values_256::<T>(v, s_t, m_t, j0, j1, g, dm, lmax, den_t, acc_t, b, nbmax) },
            _ => {}
        }
    }
    values_body::<T>(v, s_t, m_t, j0, j1, g, dm, lmax, den_t, acc_t, b, nbmax)
}

/// AVX-512 and AVX2 kernels of the two phases: the scalar bodies' IEEE operations in the same order,
/// lane for lane (a 16-lane dot accumulator is one zmm or two ymm registers; the tree is the same
/// pairwise reduction; `exp` is [`exp_f64`] on 8 or 4 float64 lanes; mul and add stay separate, no FMA).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments, unsafe_op_in_unsafe_fn)]
mod simd {
    use super::{exp_f64, Dims, Kv, P};
    use crate::layer::{LN2_HI, LN2_LO, LOG2E};
    use std::arch::x86_64::*;

    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52, as in exp_f64
    /// The Horner coefficients of exp_f64, highest first (the same constant expressions).
    const C: [f64; 13] = [1.0 / 479_001_600.0, 1.0 / 39_916_800.0, 1.0 / 3_628_800.0, 1.0 / 362_880.0,
                          1.0 / 40_320.0, 1.0 / 5_040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5,
                          1.0, 1.0];
    /// Positions per tile of phase A (K rows of a tile stay in L1 across the group's heads).
    const TILE: usize = 32;

    // ---------------- AVX-512 ----------------

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    unsafe fn ld16<T: Kv>(p: *const T) -> __m512 {
        if T::BF16 {
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(p as *const __m256i))))
        } else {
            _mm512_loadu_ps(p as *const f32)
        }
    }

    /// The fixed tree of 16 lanes after its first level (`v8[j] = l[j] + l[j + 8]`): w = 4, 2, 1.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn tree8(v8: __m256) -> f32 {
        let v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps::<1>(v8));
        let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        let v1 = _mm_add_ss(v2, _mm_shuffle_ps::<1>(v2, v2));
        _mm_cvtss_f32(v1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    unsafe fn exp8(x: __m512d) -> __m512d {
        let lo = _mm512_set1_pd(-745.0);
        let hi = _mm512_set1_pd(709.0);
        let xc = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, lo), x, lo);
        let xc = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_GT_OQ>(xc, hi), xc, hi);
        let mg = _mm512_set1_pd(MAGIC);
        let t = _mm512_add_pd(_mm512_mul_pd(xc, _mm512_set1_pd(LOG2E)), mg);
        let k = _mm512_sub_pd(t, mg);
        let r = _mm512_sub_pd(_mm512_sub_pd(xc, _mm512_mul_pd(k, _mm512_set1_pd(LN2_HI))),
                              _mm512_mul_pd(k, _mm512_set1_pd(LN2_LO)));
        let mut p = _mm512_set1_pd(C[0]);
        for &c in &C[1..] {
            p = _mm512_add_pd(_mm512_mul_pd(p, r), _mm512_set1_pd(c));
        }
        let k1 = _mm512_sub_pd(_mm512_add_pd(_mm512_mul_pd(k, _mm512_set1_pd(0.5)), mg), mg);
        let k2 = _mm512_sub_pd(k, k1);
        let bias = _mm512_set1_pd(MAGIC + 1023.0);
        let f1 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_castpd_si512(_mm512_add_pd(k1, bias))));
        let f2 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_castpd_si512(_mm512_add_pd(k2, bias))));
        _mm512_mul_pd(_mm512_mul_pd(p, f1), f2)
    }

    /// The fixed 16-lane tree of sixteen accumulators at once: `out[i] = tree(acc[i]) as f64 * scale`.
    /// Level by level (w = 8, 4, 2, 1) every add is `l[x] + l[x + w]` of one score, as in [`tree8`] after
    /// its first level; the lanes are only moved between registers (exact), and the final permute puts the
    /// scores back in position order.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    unsafe fn tree16x16(acc: &[__m512; 16], scale: f64, out: *mut f64) {
        // w = 8: [v8 of score 2i | v8 of score 2i + 1]
        let mut r1 = [_mm512_setzero_ps(); 8];
        for (i, r) in r1.iter_mut().enumerate() {
            let (a, b) = (acc[2 * i], acc[2 * i + 1]);
            *r = _mm512_add_ps(_mm512_shuffle_f32x4::<0b01_00_01_00>(a, b), _mm512_shuffle_f32x4::<0b11_10_11_10>(a, b));
        }
        // w = 4: 128-bit blocks = v4 of scores 4i .. 4i + 3
        let mut r2 = [_mm512_setzero_ps(); 4];
        for (i, r) in r2.iter_mut().enumerate() {
            let (a, b) = (r1[2 * i], r1[2 * i + 1]);
            *r = _mm512_add_ps(_mm512_shuffle_f32x4::<0b10_00_10_00>(a, b), _mm512_shuffle_f32x4::<0b11_01_11_01>(a, b));
        }
        // w = 2: lane block L = [v2 of score L (2) | v2 of score 4 + L (2)] (resp. 8 + L, 12 + L)
        let r3a = _mm512_add_ps(_mm512_shuffle_ps::<0x44>(r2[0], r2[1]), _mm512_shuffle_ps::<0xEE>(r2[0], r2[1]));
        let r3b = _mm512_add_ps(_mm512_shuffle_ps::<0x44>(r2[2], r2[3]), _mm512_shuffle_ps::<0xEE>(r2[2], r2[3]));
        // w = 1: position 4 L + e holds score L + 4 e
        let r4 = _mm512_add_ps(_mm512_shuffle_ps::<0x88>(r3a, r3b), _mm512_shuffle_ps::<0xDD>(r3a, r3b));
        let idx = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        let r = _mm512_permutexvar_ps(idx, r4);
        let sc = _mm512_set1_pd(scale);
        _mm512_storeu_pd(out, _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(r)), sc));
        _mm512_storeu_pd(out.add(8), _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(r)), sc));
    }

    /// Scores of one query head (`qh`, `16 nc` floats) over positions `[tj, te)` of one KV head (`kp`: that
    /// head's key of position 0, `stride` elements between positions) into `srow[tj..te]`: the dot in float32
    /// (16 lane sums, the fixed tree), widened and scaled. Each score is computed alone, by the same operations
    /// whether it falls in a batch of sixteen, of four or of one, so any split of a range gives the same bits.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn scores_head_512<T: Kv>(qh: *const f32, kp: *const T, stride: usize, nc: usize, tj: usize,
                                                te: usize, srow: *mut f64, scale: f64) {
        // sixteen positions at a time: independent accumulator chains, and the sixteen fixed trees
        // reduced together by lane permutes (each add pairs exactly the lanes the one-score tree
        // pairs, first operand first), so every score has the bits of the one-at-a-time code
        let mut j = tj;
        while j + 16 <= te {
            let kr = kp.add(j * stride);
            let mut acc = [_mm512_setzero_ps(); 16];
            for c in 0..nc {
                let qv = _mm512_loadu_ps(qh.add(16 * c));
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(qv, ld16(kr.add(i * stride + 16 * c))));
                }
            }
            tree16x16(&acc, scale, srow.add(j));
            j += 16;
        }
        // then four at a time (independent chains; each score's operations unchanged)
        while j + 4 <= te {
            let kr = kp.add(j * stride);
            let mut acc = [_mm512_setzero_ps(); 4];
            for c in 0..nc {
                let qv = _mm512_loadu_ps(qh.add(16 * c));
                for (i, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_add_ps(*a, _mm512_mul_ps(qv, ld16(kr.add(i * stride + 16 * c))));
                }
            }
            for (i, a) in acc.iter().enumerate() {
                let v8 = _mm256_add_ps(_mm512_castps512_ps256(*a), _mm512_extractf32x8_ps::<1>(*a));
                *srow.add(j + i) = tree8(v8) as f64 * scale;
            }
            j += 4;
        }
        for j in j..te {
            let kr = kp.add(j * stride);
            let mut acc = _mm512_setzero_ps();
            for c in 0..nc {
                acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_loadu_ps(qh.add(16 * c)), ld16(kr.add(16 * c))));
            }
            let v8 = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps::<1>(acc));
            *srow.add(j) = tree8(v8) as f64 * scale;
        }
    }

    /// One tile of the value pass for one row and all `groups` heads of a KV head: `tn` positions whose values
    /// start at `vt` (that KV head's value of the tile's first position), the heads' `e` at `eh + h * es`
    /// (the tile's first position first), their accumulators at `acc0 + h * astride` (`16 nc` floats each) and
    /// their dens in `dens[h]`. `init`: the first tile of the row (accumulators and dens start from 0); else
    /// they continue from memory (float32 / float64 stores and loads are exact), so every head adds `e_j v_j`
    /// in `j` order from position 0 whatever the tiling: the bits of [`pv_group_512`] over the whole range.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn pv_row_tile_512<T: Kv>(eh: *const f32, es: usize, tn: usize, vt: *const T, stride: usize,
                                                groups: usize, nc: usize, acc0: *mut f32, astride: usize,
                                                dens: &mut [f64], init: bool) {
        let hmax = if nc >= 8 { 2 } else { 4 };
        let mut h0 = 0;
        while h0 < groups {
            let hn = (groups - h0).min(hmax);
            let mut den = [0f64; 4];
            den[..hn].copy_from_slice(&dens[h0..h0 + hn]);
            let mut outs = [std::ptr::null_mut::<f32>(); 4];
            for (i, o) in outs.iter_mut().enumerate().take(hn) {
                *o = acc0.add((h0 + i) * astride);
            }
            let e0 = eh.add(h0 * es);
            let mut c = 0;
            while c < nc {
                let first = c == 0;
                let vo = vt.add(16 * c);
                macro_rules! pv {
                    ($n:literal) => {
                        match hn {
                            4 => pv_heads_512::<T, $n, 4>(e0, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                            3 => pv_heads_512::<T, $n, 3>(e0, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                            2 => pv_heads_512::<T, $n, 2>(e0, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                            _ => pv_heads_512::<T, $n, 1>(e0, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                        }
                    };
                }
                let step = match nc - c {
                    r if r >= 8 => { pv!(8); 8 }
                    r if r >= 4 => { pv!(4); 4 }
                    r if r >= 2 => { pv!(2); 2 }
                    _ => { pv!(1); 1 }
                };
                c += step;
            }
            dens[h0..h0 + hn].copy_from_slice(&den[..hn]);
            h0 += hn;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) unsafe fn scores_512<T: Kv>(q_t: &[f32], k: &[T], j0: usize, j1: usize, g: usize, dm: Dims,
                                           s_t: P<f64>, lmax: usize, bm_t: P<f64>, b: usize, nbmax: usize) {
        let Dims { nh, kvh, hd, scale } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        let nc = hd / 16;
        assert!(j1 * stride <= k.len() && (g + 1) * hd <= stride && q_t.len() >= nh * hd);
        let (qp, kp) = (q_t.as_ptr(), k.as_ptr().add(g * hd));
        let mut tj = j0;
        while tj < j1 {
            let te = (tj + TILE).min(j1);
            for h in 0..groups {
                let hq = g * groups + h;
                scores_head_512::<T>(qp.add(hq * hd), kp, stride, nc, tj, te, s_t.0.add(hq * lmax), scale);
            }
            tj = te;
        }
        for h in 0..groups {
            let hq = g * groups + h;
            let srow = s_t.0.add(hq * lmax);
            *bm_t.0.add(hq * nbmax + b) = max_512(srow.add(j0), j1 - j0);
        }
    }

    /// `max` of `n` scores with the scalar rule `m = if x > m { x } else { m }` from `-inf`, on 8 lanes and
    /// then over the lanes with the same rule: the same maximum (NaN never taken; when +0 and -0 tie for it
    /// either may be kept, and `exp(s - m)` is the same for both, so the attention bits do not change).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) unsafe fn max_512(p: *const f64, n: usize) -> f64 {
        let mut mv = _mm512_set1_pd(f64::NEG_INFINITY);
        let n8 = n / 8 * 8;
        let mut j = 0;
        while j < n8 {
            let x = _mm512_loadu_pd(p.add(j));
            mv = _mm512_mask_blend_pd(_mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, mv), mv, x);
            j += 8;
        }
        let mut lanes = [0f64; 8];
        _mm512_storeu_pd(lanes.as_mut_ptr(), mv);
        let mut m = f64::NEG_INFINITY;
        for x in lanes.into_iter().chain((n8..n).map(|j| *p.add(j))) {
            m = if x > m { x } else { m };
        }
        m
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) unsafe fn values_512<T: Kv>(v: &[T], s_t: &[f64], m_t: &[f64], j0: usize, j1: usize, g: usize,
                                           dm: Dims, lmax: usize, den_t: P<f64>, acc_t: P<f32>, b: usize,
                                           nbmax: usize) {
        let Dims { nh, kvh, hd, .. } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        let n = j1 - j0;
        assert!(j1 * stride <= v.len() && (g + 1) * hd <= stride && s_t.len() >= nh * lmax && j1 <= lmax);
        super::UNIT.with(|u| {
            let mut u = u.borrow_mut();
            let e = &mut u.1;
            e.resize(groups * n, 0.0);
            let ep = e.as_mut_ptr();
            for h in 0..groups {
                let hq = g * groups + h;
                exp_row_512(s_t.as_ptr().add(hq * lmax + j0), ep.add(h * n), n, m_t[hq]);
            }
            pv_group_512::<T>(ep, n, v, j0, j1, g, dm, 0, hd / 16, den_t, acc_t, b, nbmax);
        });
    }

    /// `e_j = exp(s_j - m) as f32` for `n` scores: [`exp8`] on 8 lanes, then [`exp_f64`] for the rest (the same
    /// bits per element whichever does it).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) unsafe fn exp_row_512(sp: *const f64, eh: *mut f32, n: usize, m: f64) {
        let mv = _mm512_set1_pd(m);
        let n8 = n / 8 * 8;
        let mut jj = 0;
        while jj < n8 {
            let x = _mm512_sub_pd(_mm512_loadu_pd(sp.add(jj)), mv);
            _mm256_storeu_ps(eh.add(jj), _mm512_cvtpd_ps(exp8(x)));
            jj += 8;
        }
        for jj in n8..n {
            *eh.add(jj) = exp_f64(*sp.add(jj) - m) as f32;
        }
    }

    /// The value pass of KV head `g` over positions `[j0, j1)` for the 16-float column chunks `[c0, c1)` of
    /// every head of the group: `acc_d = sum_j e_j v_jd` (float32, `j` order from 0) into `acc_t`, and, when the
    /// range holds column 0, `den = sum_j e_j` (float64, `j` order) into `den_t`. `ep`: the group's `e` rows
    /// (head `h` at `ep + h * es`, position `j0` first). Every `(head, d)` is its own chain of operations, so a
    /// column range computes exactly the bits the whole-row pass computes for those columns.
    ///
    /// Several heads of the group per pass over V (each V row loaded once for all of them): every head's
    /// accumulators and den see exactly the operations of a one-head pass, in the same order. The positions
    /// go in tiles of PV_TILE rows (the tile stays in cache for all head batches); the accumulators and dens
    /// are carried from tile to tile in memory (f32 / f64 stores and loads are exact), so each head still adds
    /// e_j v_j in j order from 0.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    pub(super) unsafe fn pv_group_512<T: Kv>(ep: *const f32, es: usize, v: &[T], j0: usize, j1: usize, g: usize,
                                             dm: Dims, c0: usize, c1: usize, den_t: P<f64>, acc_t: P<f32>, b: usize,
                                             nbmax: usize) {
        let Dims { nh, kvh, hd, .. } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        let n = j1 - j0;
        assert!(j1 * stride <= v.len() && (g + 1) * hd <= stride && c0 < c1 && c1 * 16 <= hd && es >= n);
        let vp = v.as_ptr().add(j0 * stride + g * hd);
        let hmax = if c1 - c0 >= 8 { 2 } else { 4 };
        let mut dens = [0f64; 64];
        assert!(groups <= dens.len());
        let mut t0 = 0;
        while t0 < n {
            let tn = (n - t0).min(super::PV_TILE);
            let init = t0 == 0;
            let mut h0 = 0;
            while h0 < groups {
                let hn = (groups - h0).min(hmax);
                let mut den = [0f64; 4];
                den[..hn].copy_from_slice(&dens[h0..h0 + hn]);
                let mut outs = [std::ptr::null_mut::<f32>(); 4];
                for (i, o) in outs.iter_mut().enumerate().take(hn) {
                    *o = acc_t.0.add(((g * groups + h0 + i) * nbmax + b) * hd);
                }
                let eh = ep.add(h0 * es + t0);
                let vt = vp.add(t0 * stride);
                let mut c = c0;
                while c < c1 {
                    let first = c == 0;
                    let vo = vt.add(16 * c);
                    macro_rules! pv {
                        ($n:literal) => {
                            match hn {
                                4 => pv_heads_512::<T, $n, 4>(eh, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                                3 => pv_heads_512::<T, $n, 3>(eh, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                                2 => pv_heads_512::<T, $n, 2>(eh, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                                _ => pv_heads_512::<T, $n, 1>(eh, es, tn, vo, stride, &outs, 16 * c, &mut den, first, init),
                            }
                        };
                    }
                    let step = match c1 - c {
                        r if r >= 8 => { pv!(8); 8 }
                        r if r >= 4 => { pv!(4); 4 }
                        r if r >= 2 => { pv!(2); 2 }
                        _ => { pv!(1); 1 }
                    };
                    c += step;
                }
                dens[h0..h0 + hn].copy_from_slice(&den[..hn]);
                h0 += hn;
            }
            t0 += tn;
        }
        if c0 == 0 {
            for (h, d) in dens.iter().enumerate().take(groups) {
                *den_t.0.add((g * groups + h) * nbmax + b) = *d;
            }
        }
    }

    /// `acc[0..N] += sum_j e_j * v_j[chunks]` over `tn` positions (`j` order; with `want`, also `den += sum_j e_j`
    /// in float64) for `H` heads at once (their `e` rows at stride `es`; outputs `outs[h] + off`): one load of
    /// each V row for all of them. `init`: the accumulators start from 0 (else from `outs`, the previous
    /// tile's sums), and so does `den` (else its value). Per head the operations of a one-head pass, in order.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pv_heads_512<T: Kv, const N: usize, const H: usize>(e: *const f32, es: usize, tn: usize, vp: *const T,
                                                                   stride: usize, outs: &[*mut f32; 4], off: usize,
                                                                   den: &mut [f64; 4], want: bool, init: bool) {
        let mut acc = [[_mm512_setzero_ps(); N]; H];
        let mut d = [0f64; H];
        if !init {
            for h in 0..H {
                for i in 0..N {
                    acc[h][i] = _mm512_loadu_ps(outs[h].add(off + 16 * i));
                }
                d[h] = den[h];
            }
        }
        for jj in 0..tn {
            let vr = vp.add(jj * stride);
            let mut vv = [_mm512_setzero_ps(); N];
            for (i, x) in vv.iter_mut().enumerate() {
                *x = ld16(vr.add(16 * i));
            }
            for h in 0..H {
                let ej = *e.add(h * es + jj);
                if want {
                    d[h] += ej as f64;
                }
                let ev = _mm512_set1_ps(ej);
                for i in 0..N {
                    acc[h][i] = _mm512_add_ps(acc[h][i], _mm512_mul_ps(ev, vv[i]));
                }
            }
        }
        for h in 0..H {
            for i in 0..N {
                _mm512_storeu_ps(outs[h].add(off + 16 * i), acc[h][i]);
            }
            if want {
                den[h] = d[h];
            }
        }
    }

    // ---------------- AVX2 ----------------

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn ld8<T: Kv>(p: *const T) -> __m256 {
        if T::BF16 {
            _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i))))
        } else {
            _mm256_loadu_ps(p as *const f32)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn exp4(x: __m256d) -> __m256d {
        let lo = _mm256_set1_pd(-745.0);
        let hi = _mm256_set1_pd(709.0);
        let xc = _mm256_blendv_pd(x, lo, _mm256_cmp_pd::<_CMP_LT_OQ>(x, lo));
        let xc = _mm256_blendv_pd(xc, hi, _mm256_cmp_pd::<_CMP_GT_OQ>(xc, hi));
        let mg = _mm256_set1_pd(MAGIC);
        let t = _mm256_add_pd(_mm256_mul_pd(xc, _mm256_set1_pd(LOG2E)), mg);
        let k = _mm256_sub_pd(t, mg);
        let r = _mm256_sub_pd(_mm256_sub_pd(xc, _mm256_mul_pd(k, _mm256_set1_pd(LN2_HI))),
                              _mm256_mul_pd(k, _mm256_set1_pd(LN2_LO)));
        let mut p = _mm256_set1_pd(C[0]);
        for &c in &C[1..] {
            p = _mm256_add_pd(_mm256_mul_pd(p, r), _mm256_set1_pd(c));
        }
        let k1 = _mm256_sub_pd(_mm256_add_pd(_mm256_mul_pd(k, _mm256_set1_pd(0.5)), mg), mg);
        let k2 = _mm256_sub_pd(k, k1);
        let bias = _mm256_set1_pd(MAGIC + 1023.0);
        let f1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_castpd_si256(_mm256_add_pd(k1, bias))));
        let f2 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_castpd_si256(_mm256_add_pd(k2, bias))));
        _mm256_mul_pd(_mm256_mul_pd(p, f1), f2)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scores_256<T: Kv>(q_t: &[f32], k: &[T], j0: usize, j1: usize, g: usize, dm: Dims,
                                           s_t: P<f64>, lmax: usize, bm_t: P<f64>, b: usize, nbmax: usize) {
        let Dims { nh, kvh, hd, scale } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        let nc = hd / 16;
        assert!(j1 * stride <= k.len() && (g + 1) * hd <= stride && q_t.len() >= nh * hd);
        let (qp, kp) = (q_t.as_ptr(), k.as_ptr());
        let mut tj = j0;
        while tj < j1 {
            let te = (tj + TILE).min(j1);
            for h in 0..groups {
                let hq = g * groups + h;
                let qh = qp.add(hq * hd);
                let srow = s_t.0.add(hq * lmax);
                // four positions at a time (independent chains; each score's operations unchanged)
                let mut j = tj;
                while j + 4 <= te {
                    let kr = kp.add(j * stride + g * hd);
                    let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                    for c in 0..nc {
                        let (q0, q1) = (_mm256_loadu_ps(qh.add(16 * c)), _mm256_loadu_ps(qh.add(16 * c + 8)));
                        for (i, a) in acc.iter_mut().enumerate() {
                            let ki = kr.add(i * stride + 16 * c);
                            a[0] = _mm256_add_ps(a[0], _mm256_mul_ps(q0, ld8(ki)));
                            a[1] = _mm256_add_ps(a[1], _mm256_mul_ps(q1, ld8(ki.add(8))));
                        }
                    }
                    for (i, a) in acc.iter().enumerate() {
                        *srow.add(j + i) = tree8(_mm256_add_ps(a[0], a[1])) as f64 * scale;
                    }
                    j += 4;
                }
                for j in j..te {
                    let kr = kp.add(j * stride + g * hd);
                    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                    for c in 0..nc {
                        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(qh.add(16 * c)), ld8(kr.add(16 * c))));
                        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(qh.add(16 * c + 8)),
                                                             ld8(kr.add(16 * c + 8))));
                    }
                    *srow.add(j) = tree8(_mm256_add_ps(a0, a1)) as f64 * scale;
                }
            }
            tj = te;
        }
        for h in 0..groups {
            let hq = g * groups + h;
            let srow = s_t.0.add(hq * lmax);
            let mut m = f64::NEG_INFINITY;
            for j in j0..j1 {
                let x = *srow.add(j);
                m = if x > m { x } else { m };
            }
            *bm_t.0.add(hq * nbmax + b) = m;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn pv_256<T: Kv, const N: usize>(e: *const f32, n: usize, vp: *const T, stride: usize, out: *mut f32,
                                           den: Option<&mut f64>) {
        let mut acc = [_mm256_setzero_ps(); N];
        let mut d = 0f64;
        let want = den.is_some();
        for jj in 0..n {
            let ej = *e.add(jj);
            if want {
                d += ej as f64;
            }
            let ev = _mm256_set1_ps(ej);
            let vr = vp.add(jj * stride);
            for (i, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_ps(*a, _mm256_mul_ps(ev, ld8(vr.add(8 * i))));
            }
        }
        for (i, a) in acc.iter().enumerate() {
            _mm256_storeu_ps(out.add(8 * i), *a);
        }
        if let Some(x) = den {
            *x = d;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn values_256<T: Kv>(v: &[T], s_t: &[f64], m_t: &[f64], j0: usize, j1: usize, g: usize,
                                           dm: Dims, lmax: usize, den_t: P<f64>, acc_t: P<f32>, b: usize,
                                           nbmax: usize) {
        let Dims { nh, kvh, hd, .. } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        let n = j1 - j0;
        assert!(j1 * stride <= v.len() && (g + 1) * hd <= stride && s_t.len() >= nh * lmax && j1 <= lmax);
        super::UNIT.with(|u| {
            let mut u = u.borrow_mut();
            let e = &mut u.1;
            e.resize(n, 0.0);
            let ep = e.as_mut_ptr();
            for h in 0..groups {
                let hq = g * groups + h;
                let sp = s_t.as_ptr().add(hq * lmax + j0);
                let mv = _mm256_set1_pd(m_t[hq]);
                let n4 = n / 4 * 4;
                let mut jj = 0;
                while jj < n4 {
                    let x = _mm256_sub_pd(_mm256_loadu_pd(sp.add(jj)), mv);
                    _mm_storeu_ps(ep.add(jj), _mm256_cvtpd_ps(exp4(x)));
                    jj += 4;
                }
                for jj in n4..n {
                    *ep.add(jj) = exp_f64(*sp.add(jj) - m_t[hq]) as f32;
                }
                let vp = v.as_ptr().add(j0 * stride + g * hd);
                let out = acc_t.0.add((hq * nbmax + b) * hd);
                let mut den = 0f64;
                let nc = hd / 8;
                let mut c = 0;
                while c < nc {
                    let first = if c == 0 { Some(&mut den) } else { None };
                    let (vo, oo) = (vp.add(8 * c), out.add(8 * c));
                    let step = match nc - c {
                        r if r >= 8 => { pv_256::<T, 8>(ep, n, vo, stride, oo, first); 8 }
                        r if r >= 4 => { pv_256::<T, 4>(ep, n, vo, stride, oo, first); 4 }
                        r if r >= 2 => { pv_256::<T, 2>(ep, n, vo, stride, oo, first); 2 }
                        _ => { pv_256::<T, 1>(ep, n, vo, stride, oo, first); 1 }
                    };
                    c += step;
                }
                *den_t.0.add(hq * nbmax + b) = den;
            }
        });
    }
}

/// The persistent pool for `threads` threads (the caller plus `threads - 1` workers), started on first use.
fn pool_for(threads: usize) -> Option<&'static Pool> {
    if threads <= 1 {
        return None;
    }
    static POOLS: OnceLock<Mutex<Vec<(usize, &'static Pool)>>> = OnceLock::new();
    let mut ps = POOLS.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, p)) = ps.iter().find(|(n, _)| *n == threads) {
        return Some(p);
    }
    let p: &'static Pool = Box::leak(Box::new(Pool::new(threads - 1)));
    ps.push((threads, p));
    Some(p)
}

fn run_units(pool: Option<&Pool>, n: usize, f: &(dyn Fn(usize) + Sync)) {
    match pool {
        Some(p) if n > 1 => {
            assert!(p.run(n, f), "attention unit panicked");
        }
        _ => (0..n).for_each(f),
    }
}

/// Rows `t` of `q (rows, nh * hd)` at positions `start + t` attend to `k`, `v` positions `[0, start + t]`
/// (`(len, kvh, hd)`, row stride `kvh * hd`), into `out (rows, nh * hd)`. `block`: 0 = v1, else the v2
/// block size. Units (row, KV head, block) run on `threads` threads (0 or 1: the calling thread); every
/// row's bits are the same for any `threads` and any `rows`.
///
/// Long passes (prompt rows) run in **row tiles** of consecutive rows whose per-call scratch (scores
/// `(rows, nh, lmax)` in float64 and the block partials) fits in [`ATTN_SCRATCH_BYTES`]: each row's
/// arithmetic is unchanged (it never depends on the other rows of the pass), so the bits are those of one
/// call over all rows, while the scratch stays bounded instead of growing as `rows x (start + rows)`.
#[allow(clippy::too_many_arguments)]
pub fn attend_rows<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                          threads: usize, block: usize) {
    attend_rows_budget(q, k, v, rows, start, dm, out, threads, block, ATTN_SCRATCH_BYTES);
}

/// [`attend_rows`] with an explicit scratch budget (tests use a tiny one to force many tiles).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_rows_budget<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims,
                                        out: &mut [f32], threads: usize, block: usize, budget: usize) {
    if rows == 0 {
        return;
    }
    if rowblock_eligible(rows, start, dm, block) {
        attend_rowblock(q, k, v, rows, start, dm, out, threads);
        return;
    }
    if fused_eligible(rows, dm, threads, start) {
        attend_fused(q, k, v, rows, start, dm, out, threads, block);
        return;
    }
    if split_eligible(rows, start, dm, threads, block) {
        attend_split(q, k, v, rows, start, dm, out, threads);
        return;
    }
    let tile = attn_tile_rows(rows, start, dm, block, budget);
    let (w, stride) = (dm.nh * dm.hd, dm.kvh * dm.hd);
    let mut r0 = 0;
    while r0 < rows {
        let r1 = (r0 + tile).min(rows);
        let len = (start + r1) * stride;
        attend_tile(&q[r0 * w..r1 * w], &k[..len], &v[..len], r1 - r0, start + r0, dm, &mut out[r0 * w..r1 * w],
                    threads, block);
        r0 = r1;
    }
    trim_scratch();
}

/// Positions per tile of the AVX-512 value pass (a tile of V rows is reused from cache by every head batch).
pub(crate) const PV_TILE: usize = 256;

/// Passes with at least this many (row, KV head) units per thread run fused (see [`attend_fused`]).
const FUSED_UNITS_PER_THREAD: usize = 2;

/// Whether a pass runs as fused (row, KV head) units: prompt-sized passes (enough units for the threads).
/// Decode-sized passes keep the (row, KV head, block) units, whose blocks parallelise one long row.
pub(crate) fn fused_eligible(rows: usize, dm: Dims, threads: usize, start: usize) -> bool {
    let t = auto_threads(rows, start, threads).max(1);
    rows >= 2 && rows * dm.kvh >= FUSED_UNITS_PER_THREAD * t
}

thread_local! {
    /// Per-thread scratch of a fused unit: scores `(nh, len)`, block maxima, row maxima, block dens and accs.
    static FUSED: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
}

/// Prompt passes: one unit per (row, KV head) does that row's phase A over every block, the row maxima of
/// the group's heads, phase B over every block and the block-order merge, in the calling thread's scratch
/// (`nh x len` scores, a few hundred KB, in cache) instead of `(rows, nh, lmax)` scores written for all rows
/// and read back. Every operation of a row is that of [`attend_tile`] (the same [`scores_unit`],
/// [`values_unit`], maximum rule and merge, in the same order, with the row's own `len` and block count as
/// strides), so the bits are identical; units are independent, so any thread count gives the same bits.
#[allow(clippy::too_many_arguments)]
fn attend_fused<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                       threads: usize, block: usize) {
    let Dims { nh, kvh, hd, .. } = dm;
    let groups = nh / kvh;
    let w = nh * hd;
    let pool = pool_for(auto_threads(rows, start, threads));
    let op = P(out.as_mut_ptr());
    let unit = |i: usize| {
        let (t, g) = (i / kvh, i % kvh);
        let len = start + t + 1;
        let bs = if block == 0 { len } else { block };
        let nbt = len.div_ceil(bs);
        FUSED.with(|f| {
            let mut f = f.borrow_mut();
            let (s, bm, mx, pden, pacc) = &mut *f;
            if s.len() < nh * len {
                s.resize(nh * len, 0.0);
            }
            if bm.len() < nh * nbt {
                bm.resize(nh * nbt, 0.0);
                pden.resize(nh * nbt, 0.0);
            }
            if pacc.len() < nh * nbt * hd {
                pacc.resize(nh * nbt * hd, 0.0);
            }
            mx.resize(nh, 0.0);
            let (sp, bmp) = (P(s.as_mut_ptr()), P(bm.as_mut_ptr()));
            let qt = &q[t * w..(t + 1) * w];
            for b in 0..nbt {
                let j0 = b * bs;
                scores_unit::<T>(qt, k, j0, (j0 + bs).min(len), g, dm, sp, len, bmp, b, nbt);
            }
            for h in 0..groups {
                let hq = g * groups + h;
                let mut m = f64::NEG_INFINITY;
                for &x in &bm[hq * nbt..hq * nbt + nbt] {
                    m = if x > m { x } else { m };
                }
                mx[hq] = m;
            }
            let (dp, ap) = (P(pden.as_mut_ptr()), P(pacc.as_mut_ptr()));
            for b in 0..nbt {
                let j0 = b * bs;
                values_unit::<T>(v, &s[..nh * len], &mx[..nh], j0, (j0 + bs).min(len), g, dm, len, dp, ap, b, nbt);
            }
            for h in 0..groups {
                let hq = g * groups + h;
                let base = hq * nbt;
                let mut den = pden[base];
                for b in 1..nbt {
                    den += pden[base + b];
                }
                // SAFETY: (t, hq) of `out` is written by this unit only (in bounds: t < rows, hq < nh).
                let o = unsafe { std::slice::from_raw_parts_mut(op.at(t * w + hq * hd).0, hd) };
                o.copy_from_slice(&pacc[base * hd..(base + 1) * hd]);
                for b in 1..nbt {
                    for (od, &a) in o.iter_mut().zip(&pacc[(base + b) * hd..(base + b + 1) * hd]) {
                        *od += a;
                    }
                }
                for od in o.iter_mut() {
                    *od = (*od as f64 / den) as f32;
                }
            }
        });
    };
    run_units(pool, rows * kvh, &unit);
}

/// Rows per unit of [`attend_rowblock`]: the rows that share one pass over a KV head's keys and values.
const RB_ROWS: usize = 8;

/// Positions per key tile of [`attend_rowblock`] (8 KiB of float32 keys of one KV head at 7B: in L1 for
/// every row and head of the unit).
const RB_KTILE: usize = 16;

/// Positions per value tile of [`attend_rowblock`] (as [`PV_TILE`]: 128 KiB of one KV head at 7B).
const RB_VTILE: usize = 256;

/// Context length from which a prompt-sized pass runs as [`attend_rowblock`] (below it a KV head's keys and
/// values stay in cache from row to row anyway).
const RB_MIN_LEN: usize = 512;

/// [`attend_rowblock`] switch (tests, benches, `PGW_ATTN_ROWBLOCK`): 0 = automatic, 1 = whenever the kernels
/// allow, 2 = never.
static ROWBLOCK_MODE: AtomicU8 = AtomicU8::new(0);

fn rowblock_mode() -> u8 {
    static ENV: OnceLock<u8> = OnceLock::new();
    let m = ROWBLOCK_MODE.load(Ordering::Relaxed);
    if m != 0 {
        return m;
    }
    // PGW_ATTN_ROWBLOCK=0: never (the units of attend_fused, as before); read once
    *ENV.get_or_init(|| match std::env::var("PGW_ATTN_ROWBLOCK").ok().as_deref().map(str::trim) {
        Some("0") | Some("off") | Some("false") => 2,
        _ => 0,
    })
}

/// Whether a v1 (`block = 0`) pass runs as [`attend_rowblock`]: a prompt-sized pass (at least two row blocks)
/// over a context that does not stay in cache from one row to the next. AVX-512 kernels only.
pub(crate) fn rowblock_eligible(rows: usize, start: usize, dm: Dims, block: usize) -> bool {
    let mode = rowblock_mode();
    if block != 0 || mode == 2 || rows == 0 || dm.hd % 16 != 0 || dm.kvh == 0 || dm.nh % dm.kvh != 0
        || dm.nh / dm.kvh > 64 || !cfg!(target_arch = "x86_64") || isa_level() < 2
    {
        return false;
    }
    mode == 1 || (rows >= 2 * RB_ROWS && start + rows >= RB_MIN_LEN)
}

/// Threads of a prompt-sized pass (`threads = 0`: automatic). [`auto_threads`] stops at 8 (what a decode
/// row and a short prompt can use); a pass with at least 32 thresholds of work ([`attn_min_work`]; 7B: 256
/// rows over 37 positions, so every long prompt) may use half the CPUs up to 16: on a client with two
/// hardware threads per core that is one thread per core. `PGW_ATTN_PROMPT_THREADS` (read at each call)
/// sets the count for these passes; `PGW_ATTN_THREADS` (the caller's `threads`) still wins. Bits do not
/// depend on it.
pub(crate) fn prompt_threads(rows: usize, start: usize, dm: Dims, threads: usize) -> usize {
    if threads > 0 {
        return threads;
    }
    if let Some(n) = std::env::var("PGW_ATTN_PROMPT_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        if n > 0 {
            return n.min(64);
        }
    }
    let t = auto_threads(rows, start, 0);
    let min = attn_min_work();
    let work = rows.saturating_mul(start + rows).saturating_mul(dm.nh * dm.hd);
    if t > 1 && min > 0 && work >= 32 * min {
        let mut wide = (cpus() / 2).min(16);
        // PGW_POOL_CPUS pins the workers of every pool to its list: more threads than it has CPUs would share them
        if let Ok(v) = std::env::var("PGW_POOL_CPUS") {
            let pinned = crate::prepare::pool::parse_cpu_list(&v).len();
            if pinned > 0 {
                wide = wide.min(pinned + 1);
            }
        }
        return t.max(wide);
    }
    t
}

thread_local! {
    /// Per-thread scratch of an [`attend_rowblock`] unit: scores and `e` `(rows of the unit, group heads, len)`
    /// and the dens.
    static ROWBLK: RefCell<(Vec<f64>, Vec<f32>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// The v1 formulation of a prompt-sized pass with one pass over the keys and one over the values per **block
/// of rows** instead of per row. [`attend_fused`] streams a KV head's whole prefix of keys and values from
/// memory once per row (7B at 8,000 positions: 4 MB of each per row and KV head, beyond the core's cache), and
/// that stream, not the arithmetic, is what bounds it. Here a unit is ([`RB_ROWS`] consecutive rows, KV head):
///
/// 1. **scores**: the keys in tiles of [`RB_KTILE`] positions; for each tile every row of the unit and every
///    head of the group computes its scores of that tile ([`simd::scores_head_512`]: each score alone, the same
///    operations as in any other grouping);
/// 2. per (row, head): the maximum over the row's scores (the rule of [`attend_tile`] with one block) and
///    `e_j = exp(s_j - m) as f32`, one element at a time;
/// 3. **values**: the values in tiles of [`RB_VTILE`] positions; for each tile every row adds its `e_j v_j` of
///    that tile to its accumulators (in the output row) and its dens, which continue from the previous tile:
///    each `(row, head, d)` chain still adds in `j` order from position 0, and each den likewise;
/// 4. `o_d = (acc_d / den) as f32` in float64.
///
/// A row's operations and their order per result are those of [`attend_tile`] / [`attend_fused`] with one
/// block; rows only share the tiles they read. So the bits are identical for any thread count and any number
/// of rows in the pass (tests compare with [`attend_row_ref`]).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn attend_rowblock<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                          threads: usize) {
    let Dims { nh, kvh, hd, scale } = dm;
    let groups = nh / kvh;
    let (w, stride, nc) = (nh * hd, kvh * hd, hd / 16);
    assert!(q.len() >= rows * w && out.len() >= rows * w && k.len() >= (start + rows) * stride
            && v.len() >= (start + rows) * stride && groups <= 64 && hd % 16 == 0 && isa_detected() >= 2);
    let pool = pool_for(prompt_threads(rows, start, dm, threads));
    let op = P(out.as_mut_ptr());
    let unit = |i: usize| {
        let (rb, g) = (i / kvh, i % kvh);
        let (t0, t1) = (rb * RB_ROWS, ((rb + 1) * RB_ROWS).min(rows));
        let nr = t1 - t0;
        let lmax = start + t1; // the length of the unit's last row
        ROWBLK.with(|c| {
            let mut c = c.borrow_mut();
            let (s, e, dens) = &mut *c;
            let need = nr * groups * lmax;
            if s.len() < need || s.capacity() > 2 * need + (1 << 17) {
                // a long pass must not keep its scratch for good on every pool thread
                *s = vec![0f64; need];
                *e = vec![0f32; need];
            }
            dens.clear();
            dens.resize(nr * groups, 0.0);
            let (sp, ep) = (s.as_mut_ptr(), e.as_mut_ptr());
            // SAFETY: the CPU has AVX-512 (asserted above); every index is in bounds of q, k, v (asserted) and of
            // the (nr, groups, lmax) scratch (a row's positions end at its length <= lmax); the unit writes
            // rows [t0, t1) x the heads of group g of `out`, no other unit's.
            unsafe {
                let kp = k.as_ptr().add(g * hd);
                let mut tj = 0;
                while tj < lmax {
                    let te = (tj + RB_KTILE).min(lmax);
                    for r in 0..nr {
                        let len = start + t0 + r + 1;
                        if tj >= len {
                            continue;
                        }
                        let qr = q.as_ptr().add((t0 + r) * w + g * groups * hd);
                        for h in 0..groups {
                            simd::scores_head_512::<T>(qr.add(h * hd), kp, stride, nc, tj, te.min(len),
                                                       sp.add((r * groups + h) * lmax), scale);
                        }
                    }
                    tj = te;
                }
                for r in 0..nr {
                    let len = start + t0 + r + 1;
                    for h in 0..groups {
                        let srow = sp.add((r * groups + h) * lmax);
                        let x = simd::max_512(srow, len);
                        let m = if x > f64::NEG_INFINITY { x } else { f64::NEG_INFINITY };
                        simd::exp_row_512(srow, ep.add((r * groups + h) * lmax), len, m);
                    }
                }
                let vp = v.as_ptr().add(g * hd);
                let mut tv = 0;
                while tv < lmax {
                    let te = (tv + RB_VTILE).min(lmax);
                    for r in 0..nr {
                        let len = start + t0 + r + 1;
                        if tv >= len {
                            continue;
                        }
                        simd::pv_row_tile_512::<T>(ep.add(r * groups * lmax + tv), lmax, te.min(len) - tv,
                                                   vp.add(tv * stride), stride, groups, nc,
                                                   op.at((t0 + r) * w + g * groups * hd).0, hd,
                                                   &mut dens[r * groups..(r + 1) * groups], tv == 0);
                    }
                    tv = te;
                }
                for r in 0..nr {
                    for h in 0..groups {
                        let den = dens[r * groups + h];
                        let o = std::slice::from_raw_parts_mut(op.at((t0 + r) * w + (g * groups + h) * hd).0, hd);
                        for od in o.iter_mut() {
                            *od = (*od as f64 / den) as f32;
                        }
                    }
                }
            }
        });
    };
    run_units(pool, rows.div_ceil(RB_ROWS) * kvh, &unit);
}

/// Other architectures have no row-block kernels ([`rowblock_eligible`] is false there).
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn attend_rowblock<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                          threads: usize) {
    attend_fused(q, k, v, rows, start, dm, out, threads, 0);
}

/// Positions per unit of the score and exp phases of [`attend_split`] (a multiple of 16; 256 KiB of float32
/// keys at 7B, read once, in order, by one thread).
const SPLIT_CHUNK: usize = 128;

/// Context length from which [`attend_split`] is worth its three hand-offs.
const SPLIT_MIN_LEN: usize = 1024;

/// Rows per pass up to which [`attend_split`] is used (decode-sized passes; a row at a time).
const SPLIT_MAX_ROWS: usize = 8;

/// [`attend_split`] switch (tests and benches): 0 = automatic, 1 = whenever the kernels allow, 2 = never.
static SPLIT_MODE: AtomicU8 = AtomicU8::new(0);

/// Whether a v1 (`block = 0`) decode-sized pass runs as [`attend_split`]: the context is long and the pass has
/// fewer (row, KV head) units than twice the threads, so whole-prefix units would leave threads idle (7B has 4
/// KV heads: one row is 4 units whatever the context). AVX-512 kernels only (other CPUs keep the units).
pub(crate) fn split_eligible(rows: usize, start: usize, dm: Dims, threads: usize, block: usize) -> bool {
    let mode = SPLIT_MODE.load(Ordering::Relaxed);
    if block != 0 || mode == 2 || rows == 0 || dm.hd % 16 != 0 || dm.nh % dm.kvh != 0 || !cfg!(target_arch = "x86_64")
        || isa_level() < 2
    {
        return false;
    }
    if mode == 1 {
        return true;
    }
    threads > 1 && rows <= SPLIT_MAX_ROWS && start + rows >= SPLIT_MIN_LEN && rows * dm.kvh < threads.saturating_mul(2)
}

thread_local! {
    /// Per-calling-thread `e` of [`attend_split`]: `(nh, len)` float32.
    static SPLIT_E: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// The v1 formulation of a decode-sized pass over a long context, in units smaller than a KV head's whole
/// prefix, so that more threads than KV heads share one row. Row by row, three phases:
///
/// 1. **scores**: units are chunks of [`SPLIT_CHUNK`] positions (all KV heads): `s_j` of every head and the
///    chunk's maxima. Each score is computed alone, so any chunking gives its bits; the row maximum is the
///    maximum of the chunk maxima by the same rule (exact; see `max_512` for signed zeros).
/// 2. **exp**: the same chunks: `e_j = exp(s_j - m) as f32`, one element at a time.
/// 3. **values**: units are (KV head, a range of 16-float columns): `acc_d = sum_j e_j v_jd` over the whole
///    prefix in `j` order from 0, each `(head, d)` its own chain, exactly the v1 sum; the unit holding
///    column 0 also sums `den` in `j` order. Then `o_d = (acc_d / den) as f32` as in [`attend_tile`].
///
/// Every float operation of [`attend_tile`] with one block happens here once, on the same operands in the same
/// order per result, so the bits are identical for any thread count (tests compare with [`attend_row_ref`]).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn attend_split<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                       threads: usize) {
    let Dims { nh, kvh, hd, .. } = dm;
    let groups = nh / kvh;
    let w = nh * hd;
    let nc = hd / 16;
    let pool = pool_for(threads);
    // column chunks per value unit: about two units per thread over all KV heads
    let col_units = nc.min((2 * threads.max(1)).div_ceil(kvh)).max(1);
    let cols = nc.div_ceil(col_units);
    let col_units = nc.div_ceil(cols);
    CALL.with(|c| {
        SPLIT_E.with(|e| {
            let mut c = c.borrow_mut();
            let mut e = e.borrow_mut();
            let (s, bm, mx, pden, _) = &mut *c;
            for t in 0..rows {
                let len = start + t + 1;
                let nch = len.div_ceil(SPLIT_CHUNK);
                s.resize(nh * len, 0.0);
                bm.resize(nh * nch, 0.0);
                mx.resize(nh, 0.0);
                pden.resize(nh, 0.0);
                e.resize(nh * len, 0.0);
                let qt = &q[t * w..(t + 1) * w];
                let (sp, bmp) = (P(s.as_mut_ptr()), P(bm.as_mut_ptr()));
                let unit = |b: usize| {
                    let j0 = b * SPLIT_CHUNK;
                    let j1 = (j0 + SPLIT_CHUNK).min(len);
                    for g in 0..kvh {
                        scores_unit::<T>(qt, k, j0, j1, g, dm, sp, len, bmp, b, nch);
                    }
                };
                run_units(pool, nch, &unit);
                for hq in 0..nh {
                    let mut m = f64::NEG_INFINITY;
                    for &x in &bm[hq * nch..(hq + 1) * nch] {
                        m = if x > m { x } else { m };
                    }
                    mx[hq] = m;
                }
                let (sr, mr): (&[f64], &[f64]) = (s, mx);
                let ep = P(e.as_mut_ptr());
                let unit = |b: usize| {
                    let j0 = b * SPLIT_CHUNK;
                    let n = (j0 + SPLIT_CHUNK).min(len) - j0;
                    for hq in 0..nh {
                        // SAFETY: AVX-512 is present (split_eligible); (hq, j0..j0 + n) of `e` is this unit's,
                        // in bounds of the (nh, len) buffers.
                        unsafe { simd::exp_row_512(sr.as_ptr().add(hq * len + j0), ep.at(hq * len + j0).0, n, mr[hq]) };
                    }
                };
                run_units(pool, nch, &unit);
                let er: &[f32] = &e;
                let o = &mut out[t * w..(t + 1) * w];
                let (dp, ap) = (P(pden.as_mut_ptr()), P(o.as_mut_ptr()));
                let unit = |i: usize| {
                    let (g, cu) = (i / col_units, i % col_units);
                    let (c0, c1) = (cu * cols, ((cu + 1) * cols).min(nc));
                    // SAFETY: AVX-512 is present; the unit writes columns [16 c0, 16 c1) of the group's heads
                    // in `out` (and their dens when c0 = 0), no other unit's; `e` rows are (nh, len).
                    unsafe {
                        simd::pv_group_512::<T>(er.as_ptr().add(g * groups * len), len, v, 0, len, g, dm, c0, c1, dp,
                                                ap, 0, 1)
                    };
                };
                run_units(pool, kvh * col_units, &unit);
                for hq in 0..nh {
                    let den = pden[hq];
                    for od in o[hq * hd..(hq + 1) * hd].iter_mut() {
                        *od = (*od as f64 / den) as f32;
                    }
                }
            }
        });
    });
    trim_scratch();
    SPLIT_E.with(|e| {
        let mut e = e.borrow_mut();
        if e.capacity() * 4 > ATTN_SCRATCH_BYTES {
            *e = Vec::new();
        }
    });
}

/// Other architectures have no split kernels ([`split_eligible`] is false there).
#[cfg(not(target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
fn attend_split<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                       threads: usize) {
    attend_tile(q, k, v, rows, start, dm, out, threads, 0);
}

/// Scratch budget of one attention call (bytes): row tiles are sized to stay within it.
pub const ATTN_SCRATCH_BYTES: usize = 48 << 20;

/// Rows per tile of [`attend_rows`] (all rows when they fit in the scratch budget).
pub(crate) fn attn_tile_rows(rows: usize, start: usize, dm: Dims, block: usize, budget: usize) -> usize {
    let lmax = start + rows;
    let bs = if block == 0 { lmax } else { block };
    let nbmax = lmax.div_ceil(bs.max(1));
    // scores (f64) + block maxima, dens (f64) + accs (f32) per row
    let per_row = dm.nh * (lmax * 8 + nbmax * (16 + dm.hd * 4) + 8);
    (budget / per_row.max(1)).clamp(1, rows)
}

/// Release per-thread scratch above the budget (a long pass must not keep its buffers for good).
fn trim_scratch() {
    CALL.with(|c| {
        let mut c = c.borrow_mut();
        let bytes = (c.0.capacity() + c.1.capacity() + c.2.capacity() + c.3.capacity()) * 8 + c.4.capacity() * 4;
        if bytes > 2 * ATTN_SCRATCH_BYTES {
            *c = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
    });
}

/// One row tile of [`attend_rows`] (the original single-call body).
#[allow(clippy::too_many_arguments)]
fn attend_tile<T: Kv>(q: &[f32], k: &[T], v: &[T], rows: usize, start: usize, dm: Dims, out: &mut [f32],
                      threads: usize, block: usize) {
    if rows == 0 {
        return;
    }
    let Dims { nh, kvh, hd, .. } = dm;
    let groups = nh / kvh;
    let w = nh * hd;
    let lmax = start + rows;
    let bs = if block == 0 { lmax } else { block };
    let nb = |t: usize| (start + t + 1).div_ceil(bs);
    let nbmax = nb(rows - 1);
    let pool = pool_for(threads);
    CALL.with(|c| {
        let mut c = c.borrow_mut();
        let (s, bm, mx, pden, pacc) = &mut *c;
        s.resize(rows * nh * lmax, 0.0);
        bm.resize(rows * nh * nbmax, 0.0);
        mx.resize(rows * nh, 0.0);
        pden.resize(rows * nh * nbmax, 0.0);
        pacc.resize(rows * nh * nbmax * hd, 0.0);
        let (sp, bmp) = (P(s.as_mut_ptr()), P(bm.as_mut_ptr()));
        let units = rows * kvh * nbmax;
        let unit = |i: usize| {
            let (t, g, b) = (i / (kvh * nbmax), (i / nbmax) % kvh, i % nbmax);
            let len = start + t + 1;
            let j0 = b * bs;
            if j0 >= len {
                return;
            }
            let j1 = (j0 + bs).min(len);
            // SAFETY: row t's regions (in bounds: t < rows).
            let (s_t, bm_t) = unsafe { (sp.at(t * nh * lmax), bmp.at(t * nh * nbmax)) };
            scores_unit::<T>(&q[t * w..(t + 1) * w], k, j0, j1, g, dm, s_t, lmax, bm_t, b, nbmax);
        };
        run_units(pool, units, &unit);
        for t in 0..rows {
            for hq in 0..nh {
                let mut m = f64::NEG_INFINITY;
                for &x in &bm[(t * nh + hq) * nbmax..(t * nh + hq) * nbmax + nb(t)] {
                    m = if x > m { x } else { m };
                }
                mx[t * nh + hq] = m;
            }
        }
        let (sr, mr): (&[f64], &[f64]) = (s, mx);
        let (dp, ap) = (P(pden.as_mut_ptr()), P(pacc.as_mut_ptr()));
        let unit = |i: usize| {
            let (t, g, b) = (i / (kvh * nbmax), (i / nbmax) % kvh, i % nbmax);
            let len = start + t + 1;
            let j0 = b * bs;
            if j0 >= len {
                return;
            }
            let j1 = (j0 + bs).min(len);
            // SAFETY: row t's regions.
            let (den_t, acc_t) = unsafe { (dp.at(t * nh * nbmax), ap.at(t * nh * nbmax * hd)) };
            values_unit::<T>(v, &sr[t * nh * lmax..(t + 1) * nh * lmax], &mr[t * nh..(t + 1) * nh], j0, j1, g, dm,
                             lmax, den_t, acc_t, b, nbmax);
        };
        run_units(pool, units, &unit);
        // merge in block order
        for t in 0..rows {
            let nbt = nb(t);
            for hq in 0..nh {
                let base = (t * nh + hq) * nbmax;
                let mut den = pden[base];
                for b in 1..nbt {
                    den += pden[base + b];
                }
                let o = &mut out[t * w + hq * hd..t * w + (hq + 1) * hd];
                o.copy_from_slice(&pacc[base * hd..(base + 1) * hd]);
                for b in 1..nbt {
                    for (od, &a) in o.iter_mut().zip(&pacc[(base + b) * hd..(base + b + 1) * hd]) {
                        *od += a;
                    }
                }
                for od in o.iter_mut() {
                    *od = (*od as f64 / den) as f32;
                }
            }
        }
        let _ = groups;
    });
}

/// Context length (positions) from which a decode-sized pass uses the pool (`threads = 0`).
pub const AUTO_THREADS_MIN_CONTEXT: usize = 4096;

/// Threads for a pass: one for decode-sized work over a short context, more for long prompts and long
/// contexts (bits do not depend on it).
pub(crate) fn auto_threads(rows: usize, start: usize, threads: usize) -> usize {
    if threads > 0 {
        return threads;
    }
    let work = rows * (start + rows);
    // decode-sized passes stay on one thread unless the context is long (a 1-row pass over thousands of
    // positions: the units are (KV head, block) pairs, enough work to pay the hand-off)
    if (rows < 4 && start + rows < AUTO_THREADS_MIN_CONTEXT) || work < 1 << 14 {
        1
    } else {
        cpus().min(8)
    }
}

/// The CPUs this process may use, asked once: `std::thread::available_parallelism` reads the scheduler
/// affinity and the cgroup's CPU quota files at every call (tens of microseconds), and the decode driver
/// asks at every layer of every token.
fn cpus() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

/// Query-head elements a decode-sized pass must attend over before it uses the pool below
/// [`AUTO_THREADS_MIN_CONTEXT`] (`PGW_ATTN_MIN_WORK`, read at each call; default 2^20; 0 = never): the
/// cost of a pass is proportional to `rows x context x heads x head size`, so a wide model pays the
/// hand-off at a much shorter context than a narrow one (one thread, per layer: Qwen2.5-32B about 0.85 us
/// per position, 216 us at 256 positions and 1.2 ms at 1024; 7B about 0.5 us per position).
fn attn_min_work() -> usize {
    std::env::var("PGW_ATTN_MIN_WORK").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(1 << 20)
}

/// [`auto_threads`] for the decode drivers, which know the model's dimensions and the formulation. Bits do
/// not depend on it.
///
/// * Below the context rule a pass also uses the pool when its work (`rows x (start + rows) x nh x hd`)
///   reaches [`attn_min_work`], with two threads at the threshold and one more for every half threshold of
///   work, at most 8, the pass's units and half the CPUs (the decode thread's helpers and a co-located mask
///   factory need the others: 4 shared vCPUs, 32B, 300 positions, per layer: one thread 426 us, two 250,
///   three 324). From 8 thresholds of work on (7B: 2,340 positions) attention is most of a token's client
///   time and every CPU may be used, as the context rule does.
/// * A pass of at least 32 thresholds of work (7B: 9,400 positions) whose units allow it uses half the CPUs
///   up to 16 instead of 8.
///
/// Units: (row, KV head) in the v1 formulation, unless [`attend_split`] takes the pass (then as many as the
/// threads); (row, KV head, block) in v2.
pub(crate) fn auto_threads_work(rows: usize, start: usize, dm: Dims, threads: usize, block: usize) -> usize {
    if threads > 0 {
        return threads;
    }
    let t = auto_threads(rows, start, 0);
    let min = attn_min_work();
    let work = rows * (start + rows) * dm.nh * dm.hd;
    let units = if block > 0 {
        rows * dm.kvh * (start + rows).div_ceil(block)
    } else if split_eligible(rows, start, dm, usize::MAX, 0) {
        usize::MAX
    } else {
        rows * dm.kvh
    };
    if t > 1 {
        if min > 0 && work >= 32 * min && units > t {
            return t.max((cpus() / 2).min(16)).min(units);
        }
        return t;
    }
    let cap_cpus = if min > 0 && work >= 8 * min { cpus() } else { cpus() / 2 };
    let cap = cap_cpus.min(8).min(units);
    if min == 0 || work < min || cap < 2 {
        return 1;
    }
    (work / (min / 2).max(1)).clamp(2, cap)
}

/// RoPE on one head vector into `out`: `x * cos + cat(x2, x1) * cat(-sin1, sin2)` (float32).
#[inline]
fn rope_head(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let h = x.len() / 2;
    for d in 0..h {
        out[d] = x[d] * cos[d] + x[d + h] * -sin[d];
    }
    for d in h..2 * h {
        out[d] = x[d] * cos[d] + x[d - h] * sin[d];
    }
}

/// The body of [`float_rope_attend`] for a cache of `T` (see there).
#[allow(clippy::too_many_arguments)]
pub fn rope_attend<T: Kv>(ys: &[f32], cs: &[f32], ss: &[f32], kl: &mut [T], vl: &mut [T], rows: usize, start: usize,
                          dm: Dims, os: &mut [f32], threads: usize, block: usize) {
    let Dims { nh, kvh, hd, .. } = dm;
    let ycols = (nh + 2 * kvh) * hd;
    let stride = kvh * hd;
    let mut q = vec![0f32; rows * nh * hd];
    let mut kt = vec![0f32; hd];
    for t in 0..rows {
        let yt = &ys[t * ycols..(t + 1) * ycols];
        let (c, s) = (&cs[t * hd..(t + 1) * hd], &ss[t * hd..(t + 1) * hd]);
        for h in 0..nh {
            rope_head(&yt[h * hd..(h + 1) * hd], c, s, &mut q[(t * nh + h) * hd..(t * nh + h + 1) * hd]);
        }
        let p = start + t;
        for g in 0..kvh {
            rope_head(&yt[(nh + g) * hd..(nh + g + 1) * hd], c, s, &mut kt);
            for (dst, &x) in kl[p * stride + g * hd..p * stride + (g + 1) * hd].iter_mut().zip(&kt) {
                *dst = T::from_f32(x);
            }
            let vs = &yt[(nh + kvh + g) * hd..(nh + kvh + g + 1) * hd];
            for (dst, &x) in vl[p * stride + g * hd..p * stride + (g + 1) * hd].iter_mut().zip(vs) {
                *dst = T::from_f32(x);
            }
        }
    }
    let len = start + rows;
    attend_rows(&q, &kl[..len * stride], &vl[..len * stride], rows, start, dm, os, threads, block);
}

#[allow(clippy::too_many_arguments)]
fn rope_attend_py<'py, T: Kv + numpy::Element>(
    py: Python<'py>, name: &str, y: &Bound<'py, PyArray2<f32>>, cos: &Bound<'py, PyArray2<f32>>,
    sin: &Bound<'py, PyArray2<f32>>, kc: &Bound<'py, PyArray4<T>>, vc: &Bound<'py, PyArray4<T>>, layer: usize,
    start: usize, nh: usize, scale: f64, out: &Bound<'py, PyArray2<f32>>, threads: usize, block: usize,
) -> PyResult<()> {
    let ks = kc.shape().to_vec();
    let (layers, cap, kvh, hd) = (ks[0], ks[1], ks[2], ks[3]);
    let rows = y.shape()[0];
    let ycols = y.shape()[1];
    if vc.shape() != ks.as_slice() || layer >= layers || kvh == 0 || nh % kvh != 0 || hd % 2 != 0
        || ycols != (nh + 2 * kvh) * hd || cos.shape() != [rows, hd] || sin.shape() != [rows, hd]
        || out.shape() != [rows, nh * hd] || start + rows > cap
    {
        return Err(verr(format!("{name}: shapes")));
    }
    for (a, n) in [(y.is_c_contiguous(), "y"), (cos.is_c_contiguous(), "cos"), (sin.is_c_contiguous(), "sin"),
                   (kc.is_c_contiguous(), "kc"), (vc.is_c_contiguous(), "vc"), (out.is_c_contiguous(), "out")] {
        if !a {
            return Err(verr(format!("{name}: {n} must be C-contiguous")));
        }
    }
    let yr = y.try_readonly().map_err(|e| verr(format!("y: {e}")))?;
    let cr = cos.try_readonly().map_err(|e| verr(format!("cos: {e}")))?;
    let sr = sin.try_readonly().map_err(|e| verr(format!("sin: {e}")))?;
    let mut kw = kc.try_readwrite().map_err(|e| verr(format!("kc: {e}")))?;
    let mut vw = vc.try_readwrite().map_err(|e| verr(format!("vc: {e}")))?;
    let mut ow = out.try_readwrite().map_err(|e| verr(format!("out: {e}")))?;
    let (ys, cs, ss) = (yr.as_slice()?, cr.as_slice()?, sr.as_slice()?);
    let (kall, vall, os) = (kw.as_slice_mut()?, vw.as_slice_mut()?, ow.as_slice_mut()?);
    let dm = Dims { nh, kvh, hd, scale };
    let threads = auto_threads(rows, start, threads);
    py.allow_threads(|| {
        let lsz = cap * kvh * hd;
        let kl = &mut kall[layer * lsz..(layer + 1) * lsz];
        let vl = &mut vall[layer * lsz..(layer + 1) * lsz];
        rope_attend(ys, cs, ss, kl, vl, rows, start, dm, os, threads, block);
    });
    Ok(())
}

/// One layer's attention block of a pass: RoPE on q and k of `y (rows, (nh + 2 kvh) hd)` (columns
/// `[q | k | v]`), k and v written into `kc`, `vc` (`(layers, cap, kvh, hd)` float32) at
/// `[layer, start + t]`, then row-deterministic causal attention into `out (rows, nh * hd)`.
/// `threads`: 0 = automatic; `block`: 0 = the v1 formulation, `B > 0` = v2 with blocks of `B` positions.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (y, cos, sin, kc, vc, layer, start, nh, scale, out, threads = 0, block = 0))]
fn float_rope_attend<'py>(
    py: Python<'py>, y: &Bound<'py, PyArray2<f32>>, cos: &Bound<'py, PyArray2<f32>>, sin: &Bound<'py, PyArray2<f32>>,
    kc: &Bound<'py, PyArray4<f32>>, vc: &Bound<'py, PyArray4<f32>>, layer: usize, start: usize, nh: usize,
    scale: f64, out: &Bound<'py, PyArray2<f32>>, threads: usize, block: usize,
) -> PyResult<()> {
    rope_attend_py(py, "float_rope_attend", y, cos, sin, kc, vc, layer, start, nh, scale, out, threads, block)
}

/// [`float_rope_attend`] with a bfloat16 cache: `kc`, `vc` are `uint16` bit patterns; the new k and v are
/// rounded to nearest-even (torch's `.to(torch.bfloat16)` bits) when written.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (y, cos, sin, kc, vc, layer, start, nh, scale, out, threads = 0, block = 0))]
fn float_rope_attend_bf16<'py>(
    py: Python<'py>, y: &Bound<'py, PyArray2<f32>>, cos: &Bound<'py, PyArray2<f32>>, sin: &Bound<'py, PyArray2<f32>>,
    kc: &Bound<'py, PyArray4<u16>>, vc: &Bound<'py, PyArray4<u16>>, layer: usize, start: usize, nh: usize,
    scale: f64, out: &Bound<'py, PyArray2<f32>>, threads: usize, block: usize,
) -> PyResult<()> {
    rope_attend_py(py, "float_rope_attend_bf16", y, cos, sin, kc, vc, layer, start, nh, scale, out, threads, block)
}

/// Row-deterministic causal attention of `q (rows, nh, hd)` over `k`, `v` `(len, kvh, hd)`; row `t` sees
/// positions `[0, start + t]`; `out (rows, nh * hd)`. `threads`, `block`: as [`float_rope_attend`].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (q, k, v, start, scale, out, threads = 0, block = 0))]
fn float_attend<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyArray3<f32>>,
    k: &Bound<'py, PyArray3<f32>>,
    v: &Bound<'py, PyArray3<f32>>,
    start: usize,
    scale: f64,
    out: &Bound<'py, PyArray2<f32>>,
    threads: usize,
    block: usize,
) -> PyResult<()> {
    let (rows, nh, hd) = (q.shape()[0], q.shape()[1], q.shape()[2]);
    let (len, kvh) = (k.shape()[0], k.shape()[1]);
    if v.shape() != k.shape() || k.shape()[2] != hd || kvh == 0 || nh % kvh != 0 || start + rows > len
        || out.shape() != [rows, nh * hd]
    {
        return Err(verr("float_attend: shapes"));
    }
    if !(q.is_c_contiguous() && k.is_c_contiguous() && v.is_c_contiguous() && out.is_c_contiguous()) {
        return Err(verr("float_attend: arrays must be C-contiguous float32"));
    }
    let qr = q.try_readonly().map_err(|e| verr(format!("q: {e}")))?;
    let kr = k.try_readonly().map_err(|e| verr(format!("k: {e}")))?;
    let vr = v.try_readonly().map_err(|e| verr(format!("v: {e}")))?;
    let mut ow = out.try_readwrite().map_err(|e| verr(format!("out: {e}")))?;
    let (qs, ks, vs) = (qr.as_slice()?, kr.as_slice()?, vr.as_slice()?);
    let os = ow.as_slice_mut()?;
    let dm = Dims { nh, kvh, hd, scale };
    let threads = auto_threads(rows, start, threads);
    let st = kvh * hd;
    py.allow_threads(|| attend_rows(qs, &ks[..(start + rows) * st], &vs[..(start + rows) * st], rows, start, dm, os,
                                    threads, block));
    Ok(())
}

/// Instruction-set level the attention kernels run at: 2 = AVX-512, 1 = AVX2, 0 = baseline.
#[pyfunction]
fn attn_isa_level() -> u8 {
    isa_level()
}

/// Cap the attention kernels' instruction-set level (tests: the bits do not depend on it).
#[pyfunction]
fn attn_set_isa_cap(level: u8) {
    ISA_CAP.store(level.min(2), Ordering::Relaxed);
}

/// The split engine of long-context decode passes ([`attend_split`]): 0 = automatic, 1 = whenever the kernels
/// allow, 2 = never (tests and benches: the bits do not depend on it).
#[pyfunction]
fn attn_set_split(mode: u8) {
    SPLIT_MODE.store(mode.min(2), Ordering::Relaxed);
}

/// The row-block engine of prompt-sized passes ([`attend_rowblock`]): 0 = automatic, 1 = whenever the kernels
/// allow, 2 = never (tests and benches: the bits do not depend on it).
#[pyfunction]
fn attn_set_rowblock(mode: u8) {
    ROWBLOCK_MODE.store(mode.min(2), Ordering::Relaxed);
}

/// The threads a prompt-sized pass of `rows` rows from position `start` uses when none are given (status
/// and benches; see [`prompt_threads`]).
#[pyfunction]
fn attn_prompt_threads(rows: usize, start: usize, nh: usize, kvh: usize, hd: usize) -> usize {
    prompt_threads(rows, start, Dims { nh, kvh, hd, scale: 1.0 }, 0)
}

/// float32 -> bfloat16 bit patterns (round to nearest even), as the bf16 cache stores them.
#[pyfunction]
fn bf16_round<'py>(x: &Bound<'py, numpy::PyArray1<f32>>, out: &Bound<'py, numpy::PyArray1<u16>>) -> PyResult<()> {
    let xr = x.try_readonly().map_err(|e| verr(format!("x: {e}")))?;
    let mut ow = out.try_readwrite().map_err(|e| verr(format!("out: {e}")))?;
    let (xs, os) = (xr.as_slice()?, ow.as_slice_mut()?);
    if xs.len() != os.len() {
        return Err(verr("bf16_round: shapes"));
    }
    for (o, &v) in os.iter_mut().zip(xs) {
        *o = bf16_rne(v);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    }

    /// The blocked reference written out directly (one row): the formulation in the module docs.
    fn blocked_row_ref(q: &[f32], k: &[f32], v: &[f32], len: usize, dm: Dims, bs: usize, out: &mut [f32]) {
        let Dims { nh, kvh, hd, scale } = dm;
        let groups = nh / kvh;
        let stride = kvh * hd;
        for hq in 0..nh {
            let g = hq / groups;
            let s: Vec<f64> = (0..len)
                .map(|j| dot32(&q[hq * hd..(hq + 1) * hd], &k[j * stride + g * hd..j * stride + (g + 1) * hd]) as f64
                    * scale)
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f32> = s.iter().map(|&x| exp_f64(x - m) as f32).collect();
            let (mut den, mut acc) = (0f64, vec![0f32; hd]);
            for (b, j0) in (0..len).step_by(bs).enumerate() {
                let j1 = (j0 + bs).min(len);
                let mut db = 0f64;
                let mut ab = vec![0f32; hd];
                for j in j0..j1 {
                    db += e[j] as f64;
                    for d in 0..hd {
                        ab[d] += e[j] * v[j * stride + g * hd + d];
                    }
                }
                if b == 0 {
                    den = db;
                    acc = ab;
                } else {
                    den += db;
                    for d in 0..hd {
                        acc[d] += ab[d];
                    }
                }
            }
            for d in 0..hd {
                out[hq * hd + d] = (acc[d] as f64 / den) as f32;
            }
        }
    }

    #[test]
    fn long_rows_match_the_original_kernel() {
        // rows longer than several value tiles (PV_TILE): the prompt pass (fused units) and single decode rows
        // both equal the original one-row kernel, every ISA
        for (nh, kvh, hd) in [(14usize, 2usize, 64usize), (8, 2, 128)] {
            let dm = Dims { nh, kvh, hd, scale: 0.125 };
            let (len, w, st) = (3 * super::PV_TILE + 41, nh * hd, kvh * hd);
            let q = data(len * w, 31);
            let k = data(len * st, 32);
            let v = data(len * st, 33);
            for cap in [2u8, 1, 0] {
                ISA_CAP.store(cap, Ordering::Relaxed);
                let mut all = vec![0f32; len * w];
                attend_rows(&q, &k, &v, len, 0, dm, &mut all, 3, 0);
                for t in [0usize, super::PV_TILE - 1, super::PV_TILE, 2 * super::PV_TILE + 1, len - 1] {
                    let mut want = vec![0f32; w];
                    attend_row_ref(&q[t * w..(t + 1) * w], &k, &v, t + 1, dm, &mut want);
                    let mut o = vec![0f32; w];
                    attend_rows(&q[t * w..(t + 1) * w], &k[..(t + 1) * st], &v[..(t + 1) * st], 1, t, dm, &mut o, 2, 0);
                    assert_eq!(&all[t * w..(t + 1) * w], &want[..], "dims {nh}/{hd} cap {cap} row {t} (pass)");
                    assert_eq!(o, want, "dims {nh}/{hd} cap {cap} row {t} (decode)");
                }
            }
            ISA_CAP.store(2, Ordering::Relaxed);
        }
    }

    #[test]
    fn fused_units_and_pv_tiles_give_the_bits_of_the_two_phase_call() {
        // prompt passes as fused (row, KV head) units equal the two-phase (row, KV head, block) call, for rows
        // longer than a value tile (several PV_TILE tiles carried), v1 and v2, every ISA and thread count
        for (nh, kvh, hd) in [(4usize, 2usize, 16usize), (8, 2, 128), (6, 3, 32)] {
            let dm = Dims { nh, kvh, hd, scale: 0.2 };
            let (len, w, st) = (2 * super::PV_TILE + 77, nh * hd, kvh * hd);
            let q = data(len * w, 21);
            let k = data(len * st, 22);
            let v = data(len * st, 23);
            for cap in [2u8, 1, 0] {
                ISA_CAP.store(cap, Ordering::Relaxed);
                for block in [0usize, 16, 256] {
                    for (rows, start) in [(len, 0usize), (5, len - 5), (40, 300)] {
                        let qs = &q[start * w..(start + rows) * w];
                        let (ks, vs) = (&k[..(start + rows) * st], &v[..(start + rows) * st]);
                        let mut want = vec![0f32; rows * w];
                        attend_tile(qs, ks, vs, rows, start, dm, &mut want, 1, block);
                        for threads in [1usize, 3] {
                            let mut a = vec![0f32; rows * w];
                            attend_fused(qs, ks, vs, rows, start, dm, &mut a, threads, block);
                            assert_eq!(a, want, "dims {nh}/{kvh}/{hd} cap {cap} block {block} rows {rows} t {threads}");
                        }
                    }
                }
            }
            ISA_CAP.store(2, Ordering::Relaxed);
        }
    }

    #[test]
    fn row_tiles_give_the_bits_of_one_call() {
        // a long prompt pass in many row tiles (tiny scratch budget) equals one untiled call, v1 and v2
        let dm = Dims { nh: 4, kvh: 2, hd: 16, scale: 0.25 };
        let (len, w, st) = (203usize, 4 * 16, 2 * 16);
        let q = data(len * w, 11);
        let k = data(len * st, 12);
        let v = data(len * st, 13);
        for block in [0usize, 32] {
            for (rows, start) in [(len, 0usize), (150, 53)] {
                let qs = &q[start * w..(start + rows) * w];
                let mut want = vec![0f32; rows * w];
                attend_tile(qs, &k, &v, rows, start, dm, &mut want, 1, block);
                for budget in [1usize, 5000, 40_000] {
                    assert!(attn_tile_rows(rows, start, dm, block, budget) < rows);
                    for threads in [1usize, 3] {
                        let mut a = vec![0f32; rows * w];
                        attend_rows_budget(qs, &k, &v, rows, start, dm, &mut a, threads, block, budget);
                        assert_eq!(a, want, "block {block} rows {rows} budget {budget} threads {threads}");
                    }
                }
            }
        }
    }

    #[test]
    fn v1_matches_original_kernel_any_threads_rows_isa() {
        let dm = Dims { nh: 14, kvh: 2, hd: 64, scale: 0.125 };
        let (len, w, st) = (37usize, 14 * 64, 2 * 64);
        let q = data(len * w, 1);
        let k = data(len * st, 2);
        let v = data(len * st, 3);
        let mut want = vec![0f32; len * w];
        for t in 0..len {
            attend_row_ref(&q[t * w..(t + 1) * w], &k, &v, t + 1, dm, &mut want[t * w..(t + 1) * w]);
        }
        for cap in [2u8, 1, 0] {
            ISA_CAP.store(cap, Ordering::Relaxed);
            for threads in [1usize, 2, 3, 5] {
                let mut a = vec![0f32; len * w];
                attend_rows(&q, &k, &v, len, 0, dm, &mut a, threads, 0);
                assert_eq!(a, want, "threads {threads} isa {cap}");
            }
        }
        ISA_CAP.store(2, Ordering::Relaxed);
        for t in [0usize, 9, 36] {
            let mut o = vec![0f32; w];
            attend_rows(&q[t * w..(t + 1) * w], &k[..(t + 1) * st], &v[..(t + 1) * st], 1, t, dm, &mut o, 1, 0);
            assert_eq!(&o[..], &want[t * w..(t + 1) * w], "row {t}");
        }
    }

    #[test]
    fn v2_blocked_any_threads_rows_isa_and_matches_reference() {
        let dm = Dims { nh: 16, kvh: 2, hd: 128, scale: 0.088 };
        let (len, w, st) = (300usize, 16 * 128, 2 * 128);
        let q = data(len * w, 4);
        let k = data(len * st, 5);
        let v = data(len * st, 6);
        let bs = 32;
        // the last 40 rows as one pass (a long verify), positions 260..300
        let (rows, start) = (40usize, 260usize);
        let qs = &q[start * w..];
        let mut want = vec![0f32; rows * w];
        for t in 0..rows {
            blocked_row_ref(&qs[t * w..(t + 1) * w], &k, &v, start + t + 1, dm, bs, &mut want[t * w..(t + 1) * w]);
        }
        for cap in [2u8, 1, 0] {
            ISA_CAP.store(cap, Ordering::Relaxed);
            for threads in [1usize, 2, 4, 7] {
                let mut a = vec![0f32; rows * w];
                attend_rows(qs, &k, &v, rows, start, dm, &mut a, threads, bs);
                assert_eq!(a, want, "threads {threads} isa {cap}");
            }
        }
        ISA_CAP.store(2, Ordering::Relaxed);
        for t in [0usize, 3, 39] {
            let p = start + t;
            let mut o = vec![0f32; w];
            attend_rows(&qs[t * w..(t + 1) * w], &k[..(p + 1) * st], &v[..(p + 1) * st], 1, p, dm, &mut o, 3, bs);
            assert_eq!(&o[..], &want[t * w..(t + 1) * w], "row {t}");
        }
        // a prefix within one block is v1 bit for bit
        let mut a = vec![0f32; w];
        let mut b = vec![0f32; w];
        attend_rows(&q[20 * w..21 * w], &k[..21 * st], &v[..21 * st], 1, 20, dm, &mut a, 2, bs);
        attend_row_ref(&q[20 * w..21 * w], &k, &v, 21, dm, &mut b);
        assert_eq!(a, b);
        // close to a naive float64 softmax
        let want_rows = want;
        for t in [0usize, 39] {
            let p = start + t;
            for h in [0usize, 9] {
                let g = h / 8;
                let sc: Vec<f64> = (0..=p)
                    .map(|j| (0..128).map(|d| qs[t * w + h * 128 + d] as f64 * k[j * st + g * 128 + d] as f64)
                        .sum::<f64>() * 0.088)
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let den: f64 = e.iter().sum();
                for d in 0..128 {
                    let want: f64 = (0..=p).map(|j| e[j] * v[j * st + g * 128 + d] as f64).sum::<f64>() / den;
                    let got = want_rows[t * w + h * 128 + d] as f64;
                    assert!((got - want).abs() <= 1e-5 * want.abs().max(1e-1), "t={t} h={h} d={d} {got} {want}");
                }
            }
        }
    }

    #[test]
    fn bf16_cache_equals_widened_f32_cache() {
        let dm = Dims { nh: 8, kvh: 2, hd: 64, scale: 0.125 };
        let (len, w, st) = (90usize, 8 * 64, 2 * 64);
        let q = data(len * w, 7);
        let k: Vec<u16> = data(len * st, 8).into_iter().map(bf16_rne).collect();
        let v: Vec<u16> = data(len * st, 9).into_iter().map(bf16_rne).collect();
        let kf: Vec<f32> = k.iter().map(|&x| x.f()).collect();
        let vf: Vec<f32> = v.iter().map(|&x| x.f()).collect();
        let mut b = vec![0f32; len * w];
        ISA_CAP.store(0, Ordering::Relaxed);
        attend_rows(&q, &kf, &vf, len, 0, dm, &mut b, 1, 16); // scalar float32 reference
        for cap in [2u8, 1, 0] {
            ISA_CAP.store(cap, Ordering::Relaxed);
            for threads in [1usize, 3] {
                let mut a = vec![0f32; len * w];
                attend_rows(&q, &k, &v, len, 0, dm, &mut a, threads, 16);
                assert_eq!(a, b, "isa {cap} threads {threads}");
            }
        }
        ISA_CAP.store(2, Ordering::Relaxed);
        assert_eq!(bf16_rne(1.0), 0x3f80);
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80); // tie to even
        assert_eq!(bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8001)), 0x3f81);
    }

    #[test]
    fn rope_matches_reference_form() {
        let x = data(64, 9);
        let c = data(64, 10);
        let s = data(64, 11);
        let mut o = vec![0f32; 64];
        rope_head(&x, &c, &s, &mut o);
        for d in 0..64 {
            let rot = if d < 32 { -x[d + 32] } else { x[d - 32] };
            assert_eq!(o[d], x[d] * c[d] + rot * s[d]);
        }
    }

    /// The split engine (long-context decode passes): the original kernel's bits for any thread count, row
    /// count and context length (chunk and column-range borders included), float32 and bfloat16 caches.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn split_matches_original_kernel() {
        if isa_detected() < 2 {
            return;
        }
        for (nh, kvh, hd) in [(28usize, 4usize, 128usize), (40, 8, 128), (14, 2, 64), (6, 2, 32), (4, 4, 16), (3, 1, 48)] {
            let dm = Dims { nh, kvh, hd, scale: 1.0 / (hd as f64).sqrt() };
            let st = kvh * hd;
            for (len, rows) in [(1usize, 1usize), (17, 1), (128, 2), (129, 1), (300, 3), (777, 1), (1500, 2)] {
                let q = data(rows * nh * hd, 21 + len as u64);
                let k = data(len * st, 22);
                let v = data(len * st, 23);
                let start = len - rows;
                let mut want = vec![0f32; rows * nh * hd];
                for t in 0..rows {
                    attend_row_ref(&q[t * nh * hd..(t + 1) * nh * hd], &k, &v, start + t + 1, dm,
                                   &mut want[t * nh * hd..(t + 1) * nh * hd]);
                }
                let kb: Vec<u16> = k.iter().map(|&x| bf16_rne(x)).collect();
                let vb: Vec<u16> = v.iter().map(|&x| bf16_rne(x)).collect();
                let mut wantb = vec![0f32; rows * nh * hd];
                attend_tile(&q, &kb, &vb, rows, start, dm, &mut wantb, 1, 0);
                for threads in [1usize, 2, 3, 5, 8, 16] {
                    let mut a = vec![0f32; rows * nh * hd];
                    attend_split(&q, &k, &v, rows, start, dm, &mut a, threads);
                    assert_eq!(a, want, "dims {nh}/{kvh}/{hd} len {len} rows {rows} threads {threads}");
                    let mut a = vec![0f32; rows * nh * hd];
                    attend_split(&q, &kb, &vb, rows, start, dm, &mut a, threads);
                    assert_eq!(a, wantb, "bf16 dims {nh}/{kvh}/{hd} len {len} rows {rows} threads {threads}");
                }
            }
        }
    }

    #[test]
    fn rowblock_matches_original_kernel() {
        if isa_detected() < 2 {
            return;
        }
        for (nh, kvh, hd) in [(28usize, 4usize, 128usize), (40, 8, 128), (14, 2, 64), (6, 2, 32), (4, 4, 16), (3, 1, 48)] {
            let dm = Dims { nh, kvh, hd, scale: 1.0 / (hd as f64).sqrt() };
            let st = kvh * hd;
            // rows that do and do not fill the last unit, lengths around the key and value tiles, a pass from 0
            for (len, rows) in [(1usize, 1usize), (9, 9), (40, 17), (257, 8), (300, 33), (530, 16), (777, 5)] {
                let q = data(rows * nh * hd, 31 + len as u64);
                let k = data(len * st, 32);
                let v = data(len * st, 33);
                let start = len - rows;
                let mut want = vec![0f32; rows * nh * hd];
                for t in 0..rows {
                    attend_row_ref(&q[t * nh * hd..(t + 1) * nh * hd], &k, &v, start + t + 1, dm,
                                   &mut want[t * nh * hd..(t + 1) * nh * hd]);
                }
                let kb: Vec<u16> = k.iter().map(|&x| bf16_rne(x)).collect();
                let vb: Vec<u16> = v.iter().map(|&x| bf16_rne(x)).collect();
                let mut wantb = vec![0f32; rows * nh * hd];
                attend_tile(&q, &kb, &vb, rows, start, dm, &mut wantb, 1, 0);
                for threads in [1usize, 2, 3, 5, 16] {
                    let mut a = vec![0f32; rows * nh * hd];
                    attend_rowblock(&q, &k, &v, rows, start, dm, &mut a, threads);
                    assert_eq!(a, want, "dims {nh}/{kvh}/{hd} len {len} rows {rows} threads {threads}");
                    let mut a = vec![0f32; rows * nh * hd];
                    attend_rowblock(&q, &kb, &vb, rows, start, dm, &mut a, threads);
                    assert_eq!(a, wantb, "bf16 dims {nh}/{kvh}/{hd} len {len} rows {rows} threads {threads}");
                }
            }
        }
        // the public entry takes prompt-sized passes there and gives the same bits as the fused units
        let dm = Dims { nh: 14, kvh: 2, hd: 64, scale: 0.125 };
        let (len, rows) = (700usize, 40usize);
        assert!(rowblock_eligible(rows, len - rows, dm, 0) && !rowblock_eligible(rows, len - rows, dm, 256));
        assert!(!rowblock_eligible(RB_ROWS, len - RB_ROWS, dm, 0) && !rowblock_eligible(rows, 0, dm, 0));
        let (q, k, v) = (data(rows * 14 * 64, 41), data(len * 128, 42), data(len * 128, 43));
        let (mut a, mut b) = (vec![0f32; rows * 14 * 64], vec![0f32; rows * 14 * 64]);
        attend_rows(&q, &k, &v, rows, len - rows, dm, &mut a, 3, 0);
        attend_fused(&q, &k, &v, rows, len - rows, dm, &mut b, 3, 0);
        assert_eq!(a, b);
    }

    #[test]
    fn prompt_threads_rules() {
        let dm = Dims { nh: 28, kvh: 4, hd: 128, scale: 1.0 };
        assert_eq!(prompt_threads(256, 4000, dm, 5), 5); // an explicit count wins
        let t = prompt_threads(256, 4000, dm, 0);
        assert_eq!(t, cpus().min(8).max((cpus() / 2).min(16)));
        assert_eq!(prompt_threads(2, 10, dm, 0), auto_threads(2, 10, 0)); // little work: as before
    }

    #[test]
    fn auto_threads_work_rules() {
        let dm = Dims { nh: 28, kvh: 4, hd: 128, scale: 0.088 };
        let c = cpus();
        assert_eq!(auto_threads_work(1, 100, dm, 3, 0), 3); // an explicit count wins
        assert_eq!(auto_threads_work(1, 10, dm, 0, 0), 1); // little work: the calling thread
        let t = auto_threads_work(1, 3999, dm, 0, 0);
        assert!(t >= 1 && t <= c.clamp(1, 8), "{t}");
        let t = auto_threads_work(1, 15999, dm, 0, 0);
        assert!(t >= 1 && t <= c.clamp(1, 16), "{t}");
    }

    /// `cargo test --release -p pgw-fast --lib attn_phases -- --ignored --nocapture`: where one decode row's
    /// attention time goes at 7B head shapes (scores, exp + values), one thread.
    #[test]
    #[ignore]
    fn attn_phases_7b() {
        let dm = Dims { nh: 28, kvh: 4, hd: 128, scale: 0.088 };
        let st = 4 * 128;
        for (cap, len) in [(2u8, 512usize), (2, 4000), (2, 16000), (1, 512), (1, 4000)] {
            ISA_CAP.store(cap, Ordering::Relaxed);
            let q = data(28 * 128, 1);
            let k = data(len * st, 2);
            let v = data(len * st, 3);
            let mut s = vec![0f64; 28 * len];
            let mut bm = vec![0f64; 28];
            let mut den = vec![0f64; 28];
            let mut acc = vec![0f32; 28 * 128];
            let (mut ta, mut tb) = (f64::MAX, f64::MAX);
            for _ in 0..10 {
                let t0 = std::time::Instant::now();
                for g in 0..4 {
                    scores_unit::<f32>(&q, &k, 0, len, g, dm, P(s.as_mut_ptr()), len, P(bm.as_mut_ptr()), 0, 1);
                }
                ta = ta.min(t0.elapsed().as_secs_f64());
                let t0 = std::time::Instant::now();
                for g in 0..4 {
                    values_unit::<f32>(&v, &s, &bm, 0, len, g, dm, len, P(den.as_mut_ptr()), P(acc.as_mut_ptr()), 0, 1);
                }
                tb = tb.min(t0.elapsed().as_secs_f64());
            }
            println!("isa {cap} len {len}: scores {:.0} us ({:.2} ns per head-position), exp+values {:.0} us ({:.2} ns)",
                     ta * 1e6, ta * 1e9 / (28 * len) as f64, tb * 1e6, tb * 1e9 / (28 * len) as f64);
        }
        ISA_CAP.store(2, Ordering::Relaxed);
    }

    /// `cargo test --release -p pgw-fast --lib attn_time -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn attn_time_72b() {
        let dm = Dims { nh: 64, kvh: 8, hd: 128, scale: 0.088 };
        let len: usize = std::env::var("ATTN_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
        let st = 8 * 128;
        let q = data(64 * 128, 1);
        let k = data(len * st, 2);
        let v = data(len * st, 3);
        let mut o = vec![0f32; 64 * 128];
        fn cpu() -> f64 {
            let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
            // SAFETY: a valid out pointer.
            unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
            ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
        }
        for cap in [2u8, 1, 0] {
            ISA_CAP.store(cap, Ordering::Relaxed);
            for threads in [1usize, 4] {
                for block in [0usize, 256] {
                    attend_rows(&q, &k, &v, 1, len - 1, dm, &mut o, threads, block);
                    let (mut best, mut c) = (f64::MAX, f64::MAX);
                    for _ in 0..20 {
                        let (t0, c0) = (std::time::Instant::now(), cpu());
                        attend_rows(&q, &k, &v, 1, len - 1, dm, &mut o, threads, block);
                        best = best.min(t0.elapsed().as_secs_f64());
                        c = c.min(cpu() - c0);
                    }
                    println!("isa {cap} threads {threads} block {block}: wall min {:.0} us, caller cpu min {:.0} us",
                             best * 1e6, c * 1e6);
                }
            }
        }
        ISA_CAP.store(2, Ordering::Relaxed);
        let mut c = f64::MAX;
        for _ in 0..5 {
            let c0 = cpu();
            attend_row_ref(&q, &k, &v, len, dm, &mut o);
            c = c.min(cpu() - c0);
        }
        println!("original single-thread kernel (attend_row_ref): cpu min {:.0} us", c * 1e6);
    }
}
