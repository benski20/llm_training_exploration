//! Plain one-time masks on CPUs without fast exact int8 GEMMs: `W8 r mod 2^K` for `K <= 32`, exactly.
//!
//! `r` is `(B, n)` (ring elements, read modulo `2^32`), `W8` the public `(m, n)` int8 weight (row-major), the
//! result `(B, m)` canonical in `[0, 2^K)`. Everything is computed modulo `2^32` in wrapping 32-bit lanes, which
//! is exact for any `K <= 32` (`2^K` divides `2^32`) whatever the inner dimension.
//!
//! Each `r` is split into two signed 16-bit limbs, `r = lo + 2^16 hi (mod 2^32)` with `lo = r mod 2^16` read as
//! an int16 (`[-2^15, 2^15)`) and `hi = ((r - lo) / 2^16) mod 2^16` read as an int16 (only `hi mod 2^16`
//! matters: it is multiplied by `2^16`). Then `W8 r = W8 lo + 2^16 W8 hi (mod 2^32)`, and both products are
//! int16 x int16 dot products of adjacent pairs summed into int32 lanes: `vpmaddwd` + `vpaddd` (AVX2) or the fused
//! `vpdpwssd` (AVX-VNNI on 256-bit vectors, AVX-512 VNNI on 512-bit vectors; CPUs with AMX use byte planes and
//! tile products instead: [`amx`], about 3.5x faster per core). Neither saturates: each pair
//! sum is below `2 * 2^15 * 2^7 = 2^23` in magnitude and the int32 accumulation wraps, i.e. it is arithmetic
//! modulo `2^32` (two's complement). So the result is the same integers as the portable loop
//! ([`ringmm_wrap32_scalar`]: `sum_k r_k w_k mod 2^32` in `u32` wrapping arithmetic) in any order, on any ISA
//! (tested, and checked again from Python at start-up: `pgw.factory.kernels.native_ringmm_ok`).
//!
//! Layout: vector lanes run over `L` rows of `r` (8 for 256-bit vectors, 16 for 512-bit ones); `r` is packed per
//! call as `[row block][k pair][limb][L]` u32 words (two int16 per word), the weight is read row-major and
//! converted per `(J rows, k block)` into broadcastable int16 pairs (no packed copy of the weight). Tiles of
//! `J` weight rows x `L` rows of `r` keep `2 J` accumulators in registers over a k block; partial results are
//! combined (`lo + (hi << 16)`) into a per-thread accumulator block of `JC` weight rows. Threads split the
//! weight rows. The packed `r` and the accumulator blocks (secret: they hold `r` and partial `W8 r`) are zeroed
//! before they are freed.

use zeroize::Zeroize;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod amx;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub mod checks;

/// `out[c][k] = sum_j x[c][j] w[j][k]` as exact integers (`x` `(c, m)` uint32, `w` `(m, n)` int8, `out` `(c, n)`):
/// the factory's check vectors against the weight in one pass on AMX tiles ([`checks`]). `Ok(false)`, with nothing
/// written, where that path is not available (no AMX, or not Linux).
pub fn vecmat_exact32(x: &[u32], c: usize, w: &[i8], m: usize, n: usize, out: &mut [i64], threads: usize)
                      -> Result<bool, RingMmError> {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        checks::vecmat_exact32(x, c, w, m, n, out, threads)
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (x, c, w, m, n, out, threads);
        Ok(false)
    }
}

/// True where [`vecmat_exact32`] computes (AMX-INT8 granted to this process).
pub fn vecmat_exact32_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        checks::exact_available()
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Instruction sets of this kernel (each includes the ones below it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RmIsa {
    Scalar,
    Avx2,
    AvxVnni,
    Avx512Vnni,
    /// AMX-INT8 tiles (with AVX-512): see [`amx`]. Linux only (the kernel grants the tile state per process).
    Amx,
}

impl RmIsa {
    /// The best level this CPU has.
    pub fn detect() -> RmIsa {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            #[cfg(target_os = "linux")]
            if amx::available() {
                return RmIsa::Amx;
            }
            if avx2
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                return RmIsa::Avx512Vnni;
            }
            if avx2 && std::arch::is_x86_feature_detected!("avxvnni") {
                return RmIsa::AvxVnni;
            }
            if avx2 {
                return RmIsa::Avx2;
            }
        }
        RmIsa::Scalar
    }

    /// `auto` (the CPU's best, capped by `PGW_RINGMM_ISA`), `amx`, `avx512vnni`, `avxvnni`, `avx2`, `scalar`; capped at what
    /// the CPU has. `None` for an unknown name.
    pub fn parse(name: &str) -> Option<RmIsa> {
        let best = RmIsa::detect();
        let want = match name {
            "auto" | "" => match std::env::var("PGW_RINGMM_ISA").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
                "" | "auto" => best,
                other => return RmIsa::parse(other),
            },
            "amx" => RmIsa::Amx,
            "avx512vnni" | "avx512" => RmIsa::Avx512Vnni,
            "avxvnni" | "avx2vnni" | "avx2_vnni" => RmIsa::AvxVnni,
            "avx2" => RmIsa::Avx2,
            "scalar" => RmIsa::Scalar,
            _ => return None,
        };
        Some(want.min(best))
    }

    pub fn name(self) -> &'static str {
        match self {
            RmIsa::Scalar => "scalar",
            RmIsa::Avx2 => "avx2",
            RmIsa::AvxVnni => "avxvnni",
            RmIsa::Avx512Vnni => "avx512vnni",
            RmIsa::Amx => "amx",
        }
    }
}

/// Errors (shape mismatches, `K` out of range).
#[derive(Debug)]
pub struct RingMmError(pub String);

fn check(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, out: &[i64], k: u32) -> Result<(), RingMmError> {
    if r.len() != b * n || w.len() != m * n || out.len() != b * m {
        return Err(RingMmError(format!(
            "ringmm shapes: r {} != {b} x {n}, w {} != {m} x {n} or out {} != {b} x {m}",
            r.len(), w.len(), out.len()
        )));
    }
    if !(1..=32).contains(&k) {
        return Err(RingMmError(format!("ringmm_wrap32 needs 1 <= K <= 32, got {k}")));
    }
    Ok(())
}

/// `out[t][j] = sum_i r[t][i] * w[j][i] mod 2^K` (`r` `(b, n)` int64 read mod 2^32, `w` `(m, n)` int8, `out`
/// `(b, m)`), on the best ISA ([`RmIsa::parse`]`("auto")`) with `threads` threads.
#[allow(clippy::too_many_arguments)]
pub fn ringmm_wrap32(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64], threads: usize)
                     -> Result<(), RingMmError> {
    ringmm_wrap32_isa(RmIsa::parse("auto").unwrap_or(RmIsa::Scalar), r, b, n, w, m, k, out, threads)
}

/// [`ringmm_wrap32`] that also multiplies check vectors with the weight in the same pass over it (AMX path only:
/// `Ok(false)` and nothing computed on other CPUs, where the caller uses the separate check kernels). `limbs` is
/// `(cl, m)` int32, `sums` `(cl, n)` int64 with `sums[l][i] = sum_j limbs[l][j] w[j][i]`: right modulo `2^32` for
/// any row, the exact integer for rows with `|limb| <= 2^16` (see `amx::Checks`).
#[allow(clippy::too_many_arguments)]
pub fn ringmm_wrap32_checks(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64],
                            limbs: &[i32], cl: usize, sums: &mut [i64], threads: usize)
                            -> Result<bool, RingMmError> {
    check(r, b, n, w, m, out, k)?;
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if RmIsa::parse("auto") == Some(RmIsa::Amx) && b > 0 && m > 0 && n > 0 {
        amx::run_checks(r, b, n, w, m, k, out, threads, amx::Checks { limbs, cl, sums })?;
        return Ok(true);
    }
    let _ = (limbs, cl, sums, threads);
    Ok(false)
}

/// The portable reference: a plain loop in wrapping `u32` arithmetic (an independent algorithm: no limbs).
#[allow(clippy::too_many_arguments)]
pub fn ringmm_wrap32_scalar(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64])
                            -> Result<(), RingMmError> {
    check(r, b, n, w, m, out, k)?;
    let mask = mask_of(k);
    let mut rr: Vec<u32> = vec![0; n];
    for t in 0..b {
        for (x, &v) in rr.iter_mut().zip(&r[t * n..(t + 1) * n]) {
            *x = v as u32;
        }
        for j in 0..m {
            let wr = &w[j * n..(j + 1) * n];
            let mut s = 0u32;
            for (x, &wv) in rr.iter().zip(wr) {
                s = s.wrapping_add(x.wrapping_mul(wv as i32 as u32));
            }
            out[t * m + j] = i64::from(s & mask);
        }
    }
    rr.zeroize();
    Ok(())
}

fn mask_of(k: u32) -> u32 {
    if k >= 32 { u32::MAX } else { (1u32 << k) - 1 }
}

/// [`ringmm_wrap32`] on the ISA given (capped at the CPU's: benchmarks and tests).
#[allow(clippy::too_many_arguments)]
pub fn ringmm_wrap32_isa(isa: RmIsa, r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64],
                         threads: usize) -> Result<(), RingMmError> {
    check(r, b, n, w, m, out, k)?;
    let isa = isa.min(RmIsa::detect());
    if b == 0 || m == 0 {
        return Ok(());
    }
    if n == 0 {
        out.fill(0);
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    {
        match isa {
            #[cfg(target_os = "linux")]
            RmIsa::Amx => return amx::run(r, b, n, w, m, k, out, threads),
            #[cfg(not(target_os = "linux"))]
            RmIsa::Amx => return run::<16>(RmIsa::Avx512Vnni, r, b, n, w, m, k, out, threads),
            RmIsa::Avx512Vnni => return run::<16>(isa, r, b, n, w, m, k, out, threads),
            RmIsa::AvxVnni | RmIsa::Avx2 => return run::<8>(isa, r, b, n, w, m, k, out, threads),
            RmIsa::Scalar => {}
        }
    }
    let _ = (isa, threads);
    ringmm_wrap32_scalar(r, b, n, w, m, k, out)
}

/// k pairs per block: the packed `r` of one block (`B * KCP * 2 * 4` bytes) stays in L2 while every weight row
/// block of a thread's range passes over it.
const KCP: usize = 256;
/// Weight rows per accumulator block (`JC * B * 4` bytes of combined accumulators).
const JC: usize = 192;

/// The packed limbs of `r`: `[row block][pair][limb][L]` u32, two int16 per word (even k in the low half).
fn pack_r<const L: usize>(r: &[i64], b: usize, n: usize, threads: usize) -> Vec<u32> {
    let kp = n.div_ceil(2);
    let nbb = b.div_ceil(L);
    let mut out = vec![0u32; nbb * kp * 2 * L];
    let fill = |bb: usize, blk: &mut [u32]| {
        for l in 0..L {
            let t = bb * L + l;
            if t >= b {
                break; // padded rows stay zero
            }
            let row = &r[t * n..(t + 1) * n];
            for p in 0..kp {
                let (lo0, hi0) = limbs(row[2 * p] as u32);
                let (lo1, hi1) = if 2 * p + 1 < n { limbs(row[2 * p + 1] as u32) } else { (0, 0) };
                blk[p * 2 * L + l] = u32::from(lo0) | (u32::from(lo1) << 16);
                blk[p * 2 * L + L + l] = u32::from(hi0) | (u32::from(hi1) << 16);
            }
        }
    };
    let per_block = kp * 2 * L;
    let threads = threads.max(1).min(nbb).min(8);
    if threads <= 1 || b * n < (1 << 16) {
        for (bb, blk) in out.chunks_mut(per_block).enumerate() {
            fill(bb, blk);
        }
    } else {
        let per = nbb.div_ceil(threads);
        std::thread::scope(|s| {
            let fill = &fill;
            for (ci, chunk) in out.chunks_mut(per * per_block).enumerate() {
                s.spawn(move || {
                    for (i, blk) in chunk.chunks_mut(per_block).enumerate() {
                        fill(ci * per + i, blk);
                    }
                });
            }
        });
    }
    out
}

/// `(lo, hi)` int16 bit patterns with `lo + 2^16 hi == v (mod 2^32)`, `lo` the signed low half.
#[inline(always)]
fn limbs(v: u32) -> (u16, u16) {
    (v as u16, (v.wrapping_add(0x8000) >> 16) as u16)
}

/// The int16 pairs `(w[j][2p], w[j][2p + 1])` of rows `j0..j0+jn`, pairs `p0..p1`, as broadcastable u32 words
/// (`dst[jj * KCP + p - p0]`).
#[inline(always)]
fn convert_w(w: &[i8], n: usize, j0: usize, jn: usize, p0: usize, p1: usize, dst: &mut [u32]) {
    for jj in 0..jn {
        let row = &w[(j0 + jj) * n..(j0 + jj + 1) * n];
        let d = &mut dst[jj * KCP..jj * KCP + (p1 - p0)];
        // little-endian (x86-64 only calls this): word p holds the int16 w[2p] in its low half, w[2p + 1] in its high
        // half, i.e. the words are the sign-extended int16 sequence of the row segment (a vectorized widening copy)
        // SAFETY: a u32 slice reinterpreted as twice as many i16 (alignment 4 >= 2, same bytes).
        let d16 = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr() as *mut i16, 2 * d.len()) };
        let src = &row[2 * p0..(2 * p1).min(n)];
        for (o, &x) in d16.iter_mut().zip(src) {
            *o = i16::from(x);
        }
        if src.len() < d16.len() {
            d16[src.len()] = 0; // odd n: the last pair's high half is zero
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn run<const L: usize>(isa: RmIsa, r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64],
                       threads: usize) -> Result<(), RingMmError> {
    let mut rp = pack_r::<L>(r, b, n, threads);
    let kp = n.div_ceil(2);
    let nbb = b.div_ceil(L);
    let mask = mask_of(k);
    let threads = threads.max(1).min(m.div_ceil(8));
    let per = m.div_ceil(threads).div_ceil(8) * 8;
    struct Ptr(*mut i64, usize);
    // SAFETY: each thread writes the columns `[j0, j1)` of every output row only (disjoint ranges).
    unsafe impl Send for Ptr {}
    unsafe impl Sync for Ptr {}
    impl Ptr {
        /// The output element `i` (bounds checked); written through the raw pointer, never as a shared `&mut`.
        fn at(&self, i: usize) -> *mut i64 {
            assert!(i < self.1);
            // SAFETY: i < len: inside the output buffer.
            unsafe { self.0.add(i) }
        }
    }
    let op = Ptr(out.as_mut_ptr(), out.len());
    let rps: &[u32] = &rp;
    let body = |j0: usize, j1: usize| {
        let mut acc: Vec<u32> = vec![0; nbb * JC * L];
        let mut wb: Vec<u32> = vec![0; 16 * KCP];
        let mut jc0 = j0;
        while jc0 < j1 {
            let jc1 = (jc0 + JC).min(j1);
            let jcn = jc1 - jc0;
            acc[..nbb * jcn * L].fill(0);
            let mut p0 = 0;
            while p0 < kp {
                let p1 = (p0 + KCP).min(kp);
                // SAFETY: the tile functions are called only on an ISA the CPU has (`isa` is capped by `detect`).
                unsafe {
                    match isa {
                        RmIsa::Avx512Vnni | RmIsa::Amx => x86::block_512(rps, kp, nbb, w, n, jc0, jcn, p0, p1, &mut wb, &mut acc),
                        RmIsa::AvxVnni => x86::block_vnni(rps, kp, nbb, w, n, jc0, jcn, p0, p1, &mut wb, &mut acc),
                        _ => x86::block_avx2(rps, kp, nbb, w, n, jc0, jcn, p0, p1, &mut wb, &mut acc),
                    }
                }
                p0 = p1;
            }
            for bb in 0..nbb {
                for l in 0..L {
                    let t = bb * L + l;
                    if t >= b {
                        break;
                    }
                    for jj in 0..jcn {
                        // SAFETY: see `Ptr`; this thread writes columns [jc0, jc1) of every row only.
                        unsafe { op.at(t * m + jc0 + jj).write(i64::from(acc[(bb * jcn + jj) * L + l] & mask)) };
                    }
                }
            }
            jc0 = jc1;
        }
        acc.zeroize();
    };
    if threads <= 1 {
        body(0, m);
    } else {
        std::thread::scope(|s| {
            let body = &body;
            for j0 in (0..m).step_by(per) {
                let j1 = (j0 + per).min(m);
                s.spawn(move || body(j0, j1));
            }
        });
    }
    rp.zeroize();
    Ok(())
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{convert_w, KCP};
    use std::arch::x86_64::*;

    /// One `(weight row block, k block)` step for every row block of `r`: tiles of `J` weight rows, the
    /// accumulators `acc[(bb * jcn + jj) * L + l]` (combined limbs) updated in wrapping 32-bit arithmetic.
    macro_rules! block_fn {
        ($name:ident, $tile:ident, $feat:literal, $vec:ty, $l:expr, $j:expr, $zero:expr, $load:ident, $store:ident,
         $bcast:ident, $dot:expr, $add:ident, $shl:ident) => {
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn $tile<const J: usize>(rp: *const u32, np: usize, wb: *const u32, acc: *mut u32) {
                let mut lo: [$vec; J] = [$zero; J];
                let mut hi: [$vec; J] = [$zero; J];
                for p in 0..np {
                    // SAFETY (callers): `rp` points at the block's pairs (np * 2 * L words), `wb` at J rows of KCP
                    // words, `acc` at J * L words.
                    let rl = $load(rp.add(p * 2 * $l) as *const _);
                    let rh = $load(rp.add(p * 2 * $l + $l) as *const _);
                    for jj in 0..J {
                        let wv = $bcast(*wb.add(jj * KCP + p) as i32);
                        lo[jj] = $dot(lo[jj], rl, wv);
                        hi[jj] = $dot(hi[jj], rh, wv);
                    }
                }
                for jj in 0..J {
                    let a = acc.add(jj * $l) as *mut _;
                    let v = $add($load(a as *const _), $add(lo[jj], $shl::<16>(hi[jj])));
                    $store(a, v);
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn $name(rp: &[u32], kp: usize, nbb: usize, w: &[i8], n: usize, jc0: usize, jcn: usize,
                                       p0: usize, p1: usize, wb: &mut [u32], acc: &mut [u32]) {
                const L: usize = $l;
                assert!(rp.len() >= nbb * kp * 2 * L && acc.len() >= nbb * jcn * L && wb.len() >= $j * KCP);
                assert!(p0 < p1 && p1 <= kp && (jc0 + jcn) * n <= w.len());
                let np = p1 - p0;
                let mut jg = 0;
                while jg < jcn {
                    let jn = ($j).min(jcn - jg);
                    convert_w(w, n, jc0 + jg, jn, p0, p1, wb);
                    for bb in 0..nbb {
                        let r0 = rp.as_ptr().add((bb * kp + p0) * 2 * L);
                        let a0 = acc.as_mut_ptr().add((bb * jcn + jg) * L);
                        let wp = wb.as_ptr();
                        match jn {
                            1 => $tile::<1>(r0, np, wp, a0),
                            2 => $tile::<2>(r0, np, wp, a0),
                            3 => $tile::<3>(r0, np, wp, a0),
                            4 => $tile::<4>(r0, np, wp, a0),
                            5 => $tile::<5>(r0, np, wp, a0),
                            6 => $tile::<6>(r0, np, wp, a0),
                            7 => $tile::<7>(r0, np, wp, a0),
                            8 => $tile::<8>(r0, np, wp, a0),
                            9 => $tile::<9>(r0, np, wp, a0),
                            10 => $tile::<10>(r0, np, wp, a0),
                            11 => $tile::<11>(r0, np, wp, a0),
                            12 => $tile::<12>(r0, np, wp, a0),
                            _ => unreachable!(),
                        }
                    }
                    jg += jn;
                }
            }
        };
    }

    #[inline(always)]
    unsafe fn dot_avx2(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(acc, _mm256_madd_epi16(a, b))
    }

    #[inline(always)]
    unsafe fn dot_vnni(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_dpwssd_avx_epi32(acc, a, b)
    }

    #[inline(always)]
    unsafe fn dot_512(acc: __m512i, a: __m512i, b: __m512i) -> __m512i {
        _mm512_dpwssd_epi32(acc, a, b)
    }

    block_fn!(block_avx2, tile_avx2, "avx2", __m256i, 8, 6, _mm256_setzero_si256(), _mm256_loadu_si256,
              _mm256_storeu_si256, _mm256_set1_epi32, dot_avx2, _mm256_add_epi32, _mm256_slli_epi32);
    block_fn!(block_vnni, tile_vnni, "avx2,avxvnni", __m256i, 8, 6, _mm256_setzero_si256(), _mm256_loadu_si256,
              _mm256_storeu_si256, _mm256_set1_epi32, dot_vnni, _mm256_add_epi32, _mm256_slli_epi32);
    block_fn!(block_512, tile_512, "avx512f,avx512bw,avx512vnni", __m512i, 16, 12, _mm512_setzero_si512(),
              _mm512_loadu_si512, _mm512_storeu_si512, _mm512_set1_epi32, dot_512, _mm512_add_epi32,
              _mm512_slli_epi32);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 11
    }

    fn isas() -> Vec<RmIsa> {
        [RmIsa::Scalar, RmIsa::Avx2, RmIsa::AvxVnni, RmIsa::Avx512Vnni, RmIsa::Amx].into_iter()
            .filter(|&i| i <= RmIsa::detect()).collect()
    }

    fn case(b: usize, n: usize, m: usize, k: u32, extreme: Option<(i64, i8)>, seed: u64) {
        let mut s = seed;
        let r: Vec<i64> = (0..b * n).map(|_| match extreme {
            Some((rv, _)) => rv,
            None => ((lcg(&mut s) as i64) & ((1i64 << 40) - 1)) - (1i64 << 39),
        }).collect();
        let w: Vec<i8> = (0..m * n).map(|_| match extreme {
            Some((_, wv)) => wv,
            None => lcg(&mut s) as u8 as i8,
        }).collect();
        // an independent reference: u128 integer sums, reduced at the end
        let mut want = vec![0i64; b * m];
        for t in 0..b {
            for j in 0..m {
                let mut acc: i128 = 0;
                for i in 0..n {
                    acc += i128::from(r[t * n + i]) * i128::from(w[j * n + i]);
                }
                want[t * m + j] = acc.rem_euclid(1i128 << k) as i64;
            }
        }
        for isa in isas() {
            for threads in [1, 3] {
                let mut out = vec![-1i64; b * m];
                ringmm_wrap32_isa(isa, &r, b, n, &w, m, k, &mut out, threads).unwrap();
                assert_eq!(out, want, "isa {isa:?} b {b} n {n} m {m} k {k} extreme {extreme:?} threads {threads}");
            }
        }
    }

    #[test]
    fn random_and_odd_shapes() {
        for (i, &(b, n, m)) in [(1, 1, 1), (3, 5, 7), (8, 16, 8), (17, 33, 13), (40, 301, 29), (9, 257, 200),
                                 (16, 1024, 37), (33, 700, 390)].iter().enumerate() {
            for k in [8u32, 24, 27, 32] {
                case(b, n, m, k, None, 77 + i as u64);
            }
        }
    }

    /// The AMX path with block sizes that split every dimension unevenly (several passes over the rows of `r`,
    /// accumulator blocks, inner blocks with a partial last step, L1 groups), against the portable loop.
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn amx_blockings() {
        if RmIsa::detect() < RmIsa::Amx {
            return;
        }
        let mut s = 5u64;
        for &(b, n, m) in &[(1usize, 1usize, 1usize), (16, 64, 32), (17, 65, 33), (50, 200, 70), (33, 449, 97),
                            (130, 127, 31)] {
            let r: Vec<i64> = (0..b * n).map(|i| match i % 7 {
                0 => 0xFFFF_FFFF,
                1 => 0x8080_8080,
                _ => (lcg(&mut s) as i64) & 0xFFFF_FFFF,
            }).collect();
            let w: Vec<i8> = (0..m * n).map(|i| match i % 5 {
                0 => -128,
                1 => 127,
                _ => lcg(&mut s) as u8 as i8,
            }).collect();
            for k in [32u32, 27] {
                let mut want = vec![0i64; b * m];
                ringmm_wrap32_scalar(&r, b, n, &w, m, k, &mut want).unwrap();
                for &(ks, sg, jc, sc) in &[(1usize, 1usize, 32usize, 16usize), (3, 2, 64, 48), (8, 1, 1024, 512),
                                           (2, 5, 32, 1000), (100, 3, 96, 32)] {
                    for threads in [1, 2, 5] {
                        let mut out = vec![-1i64; b * m];
                        // check vectors in the same pass: a ring vector (mod 2^32) and a 16-bit limb (exact)
                        let limbs: Vec<i32> = (0..2 * m).map(|i| if i < m { lcg(&mut s) as u32 as i32 }
                                                              else { (lcg(&mut s) & 0xFFFF) as i32 }).collect();
                        let mut sums = vec![-1i64; 2 * n];
                        let checks = amx::Checks { limbs: &limbs, cl: 2, sums: &mut sums };
                        amx::run_with(amx::Blocking { ks, sg, jc, sc }, &r, b, n, &w, m, k, &mut out, threads,
                                      Some(checks)).unwrap();
                        assert_eq!(out, want, "b {b} n {n} m {m} k {k} blocking {ks} {sg} {jc} {sc} threads {threads}");
                        for i in 0..n {
                            let (mut s0, mut s1) = (0i64, 0i64);
                            for j in 0..m {
                                s0 += i64::from(limbs[j] as u32) * i64::from(w[j * n + i]);
                                s1 += i64::from(limbs[m + j]) * i64::from(w[j * n + i]);
                            }
                            assert_eq!(sums[i] as u32, s0 as u32, "ring vector b {b} n {n} m {m} i {i}");
                            assert_eq!(sums[n + i], s1, "limb b {b} n {n} m {m} i {i}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_operands() {
        for &rv in &[0xFFFF_FFFFi64, 0x8000_0000, 0x7FFF_FFFF, 0x8000, 0x7FFF, 0xFFFF, -1, (1i64 << 40) - 1] {
            for &wv in &[-128i8, 127, -127, 1, -1] {
                case(19, 515, 21, 32, Some((rv, wv)), 1);
                case(5, 4099, 9, 31, Some((rv, wv)), 1);
            }
        }
    }
}
