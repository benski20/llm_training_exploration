//! Check vectors against the weight on AMX-INT8 tiles: `x W8` as exact integers, for a few vectors `x`.
//!
//! The factory needs `u W8` (the segment's Freivalds vectors) and `v W8` (its private self-check vectors) per
//! linear: a handful of vectors of length `m` (the weight's rows) against the whole `m x n` weight. Every vector is
//! read as its four unsigned bytes (`x = sum_d 256^d b_d`, as the product kernel reads `r`), so up to four vectors
//! are 16 byte rows: one 16 x 64 tile `A` holds, per byte row, 64 consecutive weight rows `j`. The weight is the
//! other operand, transposed on the fly: tile `B` holds, for 64 weight rows and 16 columns, line `q` = the bytes
//! `w[j0 + 4 q + (0..4)][k0 + t]` as dword `t`. One `tdpbusd` (unsigned x signed bytes into int32) then adds
//! `sum_j b[i][j] w[j][k0 + t]` over those 64 rows for 16 byte rows and 16 columns: 1024 weight bytes per
//! instruction, where the vector loop it replaces needs 64 widening loads and 64 `vpmulld` per vector.
//!
//! Building `B` from the row-major weight is four 64-byte loads (rows `4 q .. 4 q + 4`), two levels of byte / word
//! interleaves and a 4 x 4 transpose of the 128-bit lanes per line `q`: four tiles (64 columns) at a time.
//! A thread takes the columns in stripes (at most [`STRIPE_BYTES`] of sums: one stripe for most weights) and, per stripe, walks its weight rows 64 at a time (one
//! step), the stripe's columns 64 at a time: every weight byte is read once, the 64 rows of a step are sequential
//! streams whose pages stay in the first-level TLB, and the stripe's sums stay in L2. The int32 sums are the
//! product tiles themselves, loaded from and stored back to a per-thread accumulator, and are added to int64 totals
//! every [`MAX_STEPS`] steps (`255 * 128 * 64 * 512 < 2^31`: no wrap), so every result is the exact integer.
//!
//! Threads split the weight rows and add their totals. Everything derived from the vectors (byte tiles, partial sums) is zeroed
//! before it is freed; the tile registers are released.

use super::amx::available;
use std::arch::asm;
use std::arch::x86_64::*;
use zeroize::Zeroize;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

const ZERO_LINE: Line = Line([0; 64]);

/// Steps (64 weight rows each) between two flushes of the int32 sums: `255 * 128 * 64 * 512 = 2^30.99`.
const MAX_STEPS: usize = 512;
/// Bytes of int32 sums per column stripe of a thread's pass: they stay in L2 while the thread's weight rows pass
/// (`PGW_VECMAT_STRIPE_KB` overrides it; any value gives the same result).
const STRIPE_BYTES: usize = 512 << 10;

/// Columns per stripe (a multiple of 64) for `cl` byte rows and `n` columns: the fewest equal stripes whose sums
/// are at most the stripe bytes each.
fn stripe_cols(cl: usize, n: usize) -> usize {
    let bytes = std::env::var("PGW_VECMAT_STRIPE_KB").ok().and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(STRIPE_BYTES, |kb| kb.max(1) << 10);
    let stripes = (4 * cl * n).div_ceil(bytes).max(1);
    n.div_ceil(stripes).div_ceil(64).max(1) * 64
}
/// Byte rows per tile (four vectors).
const TILE_ROWS: usize = 16;

/// The tile configuration: palette 1; tiles 0-3 (sums) and 4 (the byte rows) have `cl` rows of 64 bytes, so only
/// the byte rows in use are loaded, multiplied and stored; tiles 5-7 (the weight) 16 rows.
#[repr(C, align(64))]
struct TileCfg([u8; 64]);

fn tile_cfg(cl: usize) -> TileCfg {
    assert!((1..=TILE_ROWS).contains(&cl));
    let mut c = TileCfg([0; 64]);
    c.0[0] = 1;
    for t in 0..8 {
        c.0[16 + 2 * t] = 64;
        c.0[48 + t] = if t < 5 { cl as u8 } else { 16 };
    }
    c
}

/// True where [`exact_rows`] can run (AMX-INT8 with AVX-512, granted to this process).
pub fn exact_available() -> bool {
    available()
}

/// The `B` tiles of one step and column chunk: `dst[tile][q]` = dwords `t` = bytes `w[j + 4 q + (0..4)][k + 16
/// tile + t]`, rows at or beyond `j1` and columns at or beyond `cw` zero.
///
/// # Safety
/// AVX-512 F and BW; rows `j .. min(j + 64, j1)` and bytes `k ..+ cw` of each are inside `w` (`cw <= 64`).
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_b(w: &[i8], n: usize, j: usize, j1: usize, k: usize, cw: usize, dst: &mut [Line; 64]) {
    let mask: u64 = if cw >= 64 { u64::MAX } else { (1u64 << cw) - 1 };
    let zero = _mm512_setzero_si512();
    let base = w.as_ptr();
    let d = dst.as_mut_ptr() as *mut __m512i;
    for q in 0..16 {
        let row = |b: usize| -> __m512i {
            let jr = j + 4 * q + b;
            if jr < j1 {
                // SAFETY: the masked load reads only bytes `k ..+ cw` of row `jr`, inside `w`.
                let p = base.add(jr * n + k);
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(192));
                _mm512_maskz_loadu_epi8(mask, p)
            } else {
                zero
            }
        };
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let (ab_lo, ab_hi) = (_mm512_unpacklo_epi8(r0, r1), _mm512_unpackhi_epi8(r0, r1));
        let (cd_lo, cd_hi) = (_mm512_unpacklo_epi8(r2, r3), _mm512_unpackhi_epi8(r2, r3));
        // lane `L` of `z_i`: columns `16 L + 4 i ..+ 4`, four bytes (the four rows) each
        let z0 = _mm512_unpacklo_epi16(ab_lo, cd_lo);
        let z1 = _mm512_unpackhi_epi16(ab_lo, cd_lo);
        let z2 = _mm512_unpacklo_epi16(ab_hi, cd_hi);
        let z3 = _mm512_unpackhi_epi16(ab_hi, cd_hi);
        let t0 = _mm512_shuffle_i32x4::<0x44>(z0, z1);
        let t1 = _mm512_shuffle_i32x4::<0xEE>(z0, z1);
        let t2 = _mm512_shuffle_i32x4::<0x44>(z2, z3);
        let t3 = _mm512_shuffle_i32x4::<0xEE>(z2, z3);
        // SAFETY: line `q` of tile `0..4` is inside `dst` (64 aligned lines).
        _mm512_store_si512(d.add(q), _mm512_shuffle_i32x4::<0x88>(t0, t2));
        _mm512_store_si512(d.add(16 + q), _mm512_shuffle_i32x4::<0xDD>(t0, t2));
        _mm512_store_si512(d.add(32 + q), _mm512_shuffle_i32x4::<0x88>(t1, t3));
        _mm512_store_si512(d.add(48 + q), _mm512_shuffle_i32x4::<0xDD>(t1, t3));
    }
}

/// One thread's pass over the weight rows `j0..j1`: `tot[l][k] += sum_j rows[l][j] w[j][k]` (exact) for the
/// `cl <= 16` unsigned byte rows `rows` (`cl x m`).
///
/// The int32 sums live in `acc` (`cl` rows, each `ceil(n / 64)` lines of 16 columns plus padding) and are the
/// product tiles themselves: a column chunk's four tiles are loaded from it, take the step's products and are
/// stored back, so nothing but tile instructions touches them until they are added to `tot` (per column stripe,
/// every [`MAX_STEPS`] steps: before they could wrap).
///
/// # Safety
/// AMX available and granted, AVX-512 F and BW; `j0 <= j1 <= m`, `w` is `m * n`, `rows` `cl * m`, `tot` `cl * n`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pass(w: &[i8], m: usize, n: usize, j0: usize, j1: usize, rows: &[u8], cl: usize, tot: &mut [i64]) {
    assert!(j0 <= j1 && j1 <= m && w.len() == m * n && rows.len() == cl * m && tot.len() == cl * n);
    assert!((1..=TILE_ROWS).contains(&cl));
    // lines per accumulator row: the columns rounded up to whole chunks, and a row length that is not a multiple
    // of a page (the 16 rows of a tile would otherwise share one L1 set)
    let mut sl = n.div_ceil(64) * 4 + 1;
    if sl.is_multiple_of(64) {
        sl += 1;
    }
    let mut acc = vec![ZERO_LINE; cl * sl];
    let mut at = [ZERO_LINE; TILE_ROWS];
    let mut bt = [ZERO_LINE; 64];
    let flush = |acc: &mut [Line], tot: &mut [i64], k0: usize, k1: usize| {
        for l in 0..cl {
            // SAFETY: row `l` of `acc` is `sl` aligned lines = `16 sl >= n` int32.
            let a = std::slice::from_raw_parts_mut(acc.as_mut_ptr().add(l * sl) as *mut i32, n);
            for (t, v) in tot[l * n + k0..l * n + k1].iter_mut().zip(a[k0..k1].iter_mut()) {
                *t += i64::from(*v);
                *v = 0;
            }
        }
    };
    let cfg = tile_cfg(cl);
    // SAFETY: a valid palette-1 configuration.
    asm!("ldtilecfg [{c}]", c = in(reg) cfg.0.as_ptr(), options(nostack, readonly));
    let stripe = stripe_cols(cl, n);
    let mut kb = 0;
    while kb < n {
        let ke = (kb + stripe).min(n);
        let mut since = 0;
        let mut ja = j0;
        while ja < j1 {
            let jb = (ja + 64).min(j1);
            for (l, line) in at.iter_mut().enumerate().take(cl) {
                line.0 = [0; 64];
                line.0[..jb - ja].copy_from_slice(&rows[l * m + ja..l * m + jb]);
            }
            let mut kc = kb;
            while kc < ke {
                let cw = (ke - kc).min(64);
                pack_b(w, n, ja, jb, kc, cw, &mut bt);
                // SAFETY: `c` points at the four accumulator tiles of this chunk (`cl` rows `sl` lines apart, 4
                // lines each, inside `acc`), `a` at the step's lines, `b` at the four tiles just packed.
                asm!(
                    "tileloadd tmm0, [{c} + {cs}*1]",
                    "tileloadd tmm1, [{c} + {cs}*1 + 64]",
                    "tileloadd tmm2, [{c} + {cs}*1 + 128]",
                    "tileloadd tmm3, [{c} + {cs}*1 + 192]",
                    "tileloadd tmm4, [{a} + {st}*1]",
                    "tileloadd tmm5, [{b} + {st}*1]",
                    "tdpbusd tmm0, tmm4, tmm5",
                    "tileloadd tmm6, [{b} + {st}*1 + 1024]",
                    "tdpbusd tmm1, tmm4, tmm6",
                    "tileloadd tmm5, [{b} + {st}*1 + 2048]",
                    "tdpbusd tmm2, tmm4, tmm5",
                    "tileloadd tmm6, [{b} + {st}*1 + 3072]",
                    "tdpbusd tmm3, tmm4, tmm6",
                    "tilestored [{c} + {cs}*1], tmm0",
                    "tilestored [{c} + {cs}*1 + 64], tmm1",
                    "tilestored [{c} + {cs}*1 + 128], tmm2",
                    "tilestored [{c} + {cs}*1 + 192], tmm3",
                    c = in(reg) (acc.as_mut_ptr() as *mut u8).add(4 * kc),
                    cs = in(reg) 64 * sl,
                    a = in(reg) at.as_ptr(),
                    b = in(reg) bt.as_ptr(),
                    st = in(reg) 64usize,
                    options(nostack),
                );
                kc += cw;
            }
            since += 1;
            if since == MAX_STEPS {
                flush(&mut acc, tot, kb, ke);
                since = 0;
            }
            ja = jb;
        }
        flush(&mut acc, tot, kb, ke);
        kb = ke;
    }
    // SAFETY: AMX available; releases this thread's tile state (the tiles hold partial sums).
    asm!("tilerelease", options(nostack, nomem));
    for l in at.iter_mut() {
        l.0.zeroize();
    }
    for l in acc.iter_mut() {
        l.0.zeroize();
    }
}

/// `out[l][k] = sum_j rows[l][j] w[j][k]` (exact) for `cl <= 16` unsigned byte rows; `threads` split the weight
/// rows.
fn exact_rows(rows: &[u8], cl: usize, w: &[i8], m: usize, n: usize, out: &mut [i64], threads: usize) {
    assert!(rows.len() == cl * m && w.len() == m * n && out.len() == cl * n && (1..=TILE_ROWS).contains(&cl));
    let blocks = m.div_ceil(64);
    // a thread is worth starting for about a millisecond of work (16 MiB of weight)
    let threads = threads.max(1).min(blocks).min(((m * n) >> 24).max(1));
    let per = blocks.div_ceil(threads) * 64;
    let body = |j0: usize, j1: usize| -> Vec<i64> {
        let mut tot = vec![0i64; cl * n];
        // SAFETY: AMX is available and granted (`exact_available`, checked by the caller) and implies AVX-512 F
        // and BW here; the rows are inside the weight.
        unsafe { pass(w, m, n, j0, j1, rows, cl, &mut tot) };
        tot
    };
    let mut parts: Vec<Vec<i64>> = if threads <= 1 {
        vec![body(0, m)]
    } else {
        std::thread::scope(|s| {
            let body = &body;
            let hs: Vec<_> = (0..m).step_by(per).map(|j0| s.spawn(move || body(j0, (j0 + per).min(m)))).collect();
            hs.into_iter().map(|h| h.join().expect("check vector thread")).collect()
        })
    };
    out.fill(0);
    for part in parts.iter_mut() {
        for (o, v) in out.iter_mut().zip(part.iter()) {
            *o += *v;
        }
        part.zeroize();
    }
}

/// `out[c][k] = sum_j x[c][j] w[j][k]` as exact integers for `x` `(c, m)` uint32 and the int8 weight `w` `(m, n)`
/// (`m < 2^23`, so that `2^32 * 128 * m < 2^62`). `Ok(false)` (nothing written) where AMX is not available.
pub fn vecmat_exact32(x: &[u32], c: usize, w: &[i8], m: usize, n: usize, out: &mut [i64], threads: usize)
                      -> Result<bool, super::RingMmError> {
    if x.len() != c * m || w.len() != m * n || out.len() != c * n {
        return Err(super::RingMmError(format!("vecmat_exact32 shapes: x {} != {c} x {m}, w {} != {m} x {n} or out {} \
                                               != {c} x {n}", x.len(), w.len(), out.len())));
    }
    if m >= 1 << 23 {
        return Err(super::RingMmError("vecmat_exact32: too many weight rows for exact int64 sums".into()));
    }
    if !exact_available() {
        return Ok(false);
    }
    out.fill(0);
    if c == 0 || m == 0 || n == 0 {
        return Ok(true);
    }
    // the byte rows in use: (vector, byte) pairs whose byte is not zero everywhere (16-bit limbs have two)
    let mut used: Vec<(usize, usize)> = Vec::with_capacity(4 * c);
    for v in 0..c {
        let or = x[v * m..(v + 1) * m].iter().fold(0u32, |a, &b| a | b);
        for d in 0..4 {
            if (or >> (8 * d)) & 0xFF != 0 {
                used.push((v, d));
            }
        }
    }
    for group in used.chunks(TILE_ROWS) {
        let cl = group.len();
        let mut rows = vec![0u8; cl * m];
        for (l, &(v, d)) in group.iter().enumerate() {
            for (dst, &val) in rows[l * m..(l + 1) * m].iter_mut().zip(&x[v * m..(v + 1) * m]) {
                *dst = (val >> (8 * d)) as u8;
            }
        }
        let mut sums = vec![0i64; cl * n];
        exact_rows(&rows, cl, w, m, n, &mut sums, threads);
        for (l, &(v, d)) in group.iter().enumerate() {
            for (ov, sv) in out[v * n..(v + 1) * n].iter_mut().zip(&sums[l * n..(l + 1) * n]) {
                *ov += *sv << (8 * d);
            }
        }
        rows.zeroize();
        sums.zeroize();
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 16
    }

    fn reference(x: &[u32], c: usize, w: &[i8], m: usize, n: usize) -> Vec<i64> {
        let mut out = vec![0i64; c * n];
        for v in 0..c {
            for j in 0..m {
                let xv = i64::from(x[v * m + j]);
                for k in 0..n {
                    out[v * n + k] += xv * i64::from(w[j * n + k]);
                }
            }
        }
        out
    }

    fn case(c: usize, m: usize, n: usize, extreme: Option<(u32, i8)>, seed: u64, threads: usize) {
        let mut s = seed;
        let x: Vec<u32> = (0..c * m).map(|_| extreme.map_or(lcg(&mut s) as u32, |e| e.0)).collect();
        let w: Vec<i8> = (0..m * n).map(|_| extreme.map_or(lcg(&mut s) as i8, |e| e.1)).collect();
        let mut out = vec![7i64; c * n];
        if !vecmat_exact32(&x, c, &w, m, n, &mut out, threads).unwrap() {
            return; // no AMX on this CPU
        }
        assert_eq!(out, reference(&x, c, &w, m, n), "c {c} m {m} n {n} extreme {extreme:?} threads {threads}");
    }

    #[test]
    fn random_and_odd_shapes() {
        for &(c, m, n) in &[(1, 1, 1), (3, 67, 45), (4, 64, 64), (5, 129, 63), (9, 300, 130), (2, 1000, 17),
                            (1, 257, 200), (3, 70, 9000)] {
            for threads in [1, 3] {
                case(c, m, n, None, 11 + (c * m + n) as u64, threads);
            }
        }
    }

    #[test]
    fn sparse_bytes_and_stripes() {
        // 16-bit limbs (two zero byte rows each), a zero vector, and several column stripes
        if !exact_available() {
            return;
        }
        let (c, m, n) = (6, 150, 300);
        let mut s = 3u64;
        let mut x: Vec<u32> = (0..c * m).map(|_| lcg(&mut s) as u32).collect();
        for j in 0..m {
            x[j] &= 0xFFFF;
            x[m + j] &= 0x7FFF;
            x[2 * m + j] = 0;
            x[3 * m + j] &= 0xFF00_0000;
        }
        let w: Vec<i8> = (0..m * n).map(|_| lcg(&mut s) as i8).collect();
        let want = reference(&x, c, &w, m, n);
        for kb in ["1", "2", "512"] {
            std::env::set_var("PGW_VECMAT_STRIPE_KB", kb);
            let mut out = vec![7i64; c * n];
            assert!(vecmat_exact32(&x, c, &w, m, n, &mut out, 2).unwrap());
            assert_eq!(out, want, "stripe {kb} KiB");
        }
        std::env::remove_var("PGW_VECMAT_STRIPE_KB");
    }

    #[test]
    fn extreme_operands() {
        for &wv in &[-128i8, 127] {
            case(2, 64 * MAX_STEPS + 200, 19, Some((u32::MAX, wv)), 5, 1);
            case(1, 1 << 16, 70, Some((u32::MAX, wv)), 6, 4);
        }
    }
}
