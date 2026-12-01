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
//! A thread walks its weight rows 64 at a time (one step). The step's rows are first copied, row after row, into a
//! contiguous block (the only copy of the weight: a few hundred KiB per thread, in L2): the weight itself is then
//! read strictly sequentially (one stream for the hardware prefetchers, one page at a time for the TLB; reading
//! 64 rows in parallel 64 bytes at a time instead cost 3 to 4 times more on a weight that was not just read). `B`
//! is built from that block: per line `q`, four aligned 64-byte loads (rows `4 q .. 4 q + 4`), two levels of byte /
//! word interleaves and a 4 x 4 transpose of the 128-bit lanes: four tiles (64 columns) at a time.
//! Weights with long rows are taken in column stripes ([`stripe_cols`]) so that the block and the stripe's sums
//! stay in L2. The int32 sums are the product tiles themselves, loaded from and stored back to a per-thread
//! accumulator, and are added to int64 totals every [`MAX_STEPS`] steps (`255 * 128 * 64 * 512 < 2^31`: no wrap),
//! so every result is the exact integer.
//!
//! Threads split the weight rows and add their totals. Everything derived from the vectors (byte tiles, partial
//! sums) is zeroed before it is freed; the tile registers are released.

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
/// Bytes per column stripe of a thread's pass, for the copied block of 64 weight rows and for the stripe's int32
/// sums each: both stay in L2 while the thread's weight rows pass (`PGW_VECMAT_STRIPE_KB` overrides it; any value
/// gives the same result).
const STRIPE_BYTES: usize = 512 << 10;

/// Columns per stripe (a multiple of 64) for `cl` byte rows and `n` columns: the fewest equal stripes whose block
/// (`64` bytes per column) and sums (`4 cl` bytes per column) are at most the stripe bytes each.
fn stripe_cols(cl: usize, n: usize) -> usize {
    let bytes = std::env::var("PGW_VECMAT_STRIPE_KB").ok().and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(STRIPE_BYTES, |kb| kb.max(1) << 10);
    let stripes = (64 * n).div_ceil(bytes).max(1);
    debug_assert!(4 * cl <= 64);
    n.div_ceil(stripes).div_ceil(64).max(1) * 64
}
/// Column chunks whose `B` tiles are built together (`4 GROUP` KiB: in L1).
const GROUP: usize = 8;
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

/// The `B` tiles of one column chunk of 64 weight rows: `dst[tile][q]` = dwords `t` = the bytes of rows
/// `4 q + (0..4)` at column `16 tile + t` of the chunk. Rows `0..32` are read at `lo + r * stride`, rows `32..64`
/// at `hi + (r - 32) * stride`.
///
/// # Safety
/// AVX-512 F and BW; `lo` and `hi` are 64-byte aligned, `stride` is a multiple of 64, and 64 bytes are readable at
/// each of the 32 rows of both.
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_b(lo: *const u8, hi: *const u8, stride: usize, dst: &mut [Line; 64]) {
    let d = dst.as_mut_ptr() as *mut __m512i;
    for q in 0..16 {
        let src = if q < 8 { lo.add(4 * q * stride) } else { hi.add(4 * (q - 8) * stride) };
        let row = |b: usize| -> __m512i { _mm512_load_si512(src.add(b * stride) as *const _) };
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
    let mut bt = vec![ZERO_LINE; 64 * GROUP];
    let stripe = stripe_cols(cl, n);
    // the copied block: 64 rows of the stripe's columns (whole chunks), an odd number of lines apart so that the
    // 64 rows of a chunk fall into different L1 sets
    let bl = (stripe.min(n.div_ceil(64) * 64) / 64) | 1;
    let mut blk = vec![ZERO_LINE; 64 * bl];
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
            // the step's rows of this stripe, one after the other (sequential reads of the weight); rows beyond
            // `jb` and the columns beyond `ke` in the last chunk are zero
            let width = ke - kb;
            for r in 0..64 {
                // SAFETY: row `r` of `blk` is `bl` lines = at least `width` rounded up to whole chunks.
                let dst = std::slice::from_raw_parts_mut(blk.as_mut_ptr().add(r * bl) as *mut i8, bl * 64);
                if ja + r < jb {
                    let src = &w[(ja + r) * n + kb..(ja + r) * n + ke];
                    dst[..width].copy_from_slice(src);
                    dst[width..width.div_ceil(64) * 64].fill(0);
                } else {
                    dst[..width.div_ceil(64) * 64].fill(0);
                }
            }
            // `GROUP` chunks at a time: all their `B` tiles are built before the first is multiplied, so that no
            // tile is loaded from lines that were stored a moment ago (a tile load of lines still in the store
            // buffer waits for every one of them: measured, most of the pass's time)
            let mut kc = kb;
            while kc < ke {
                let chunks = (ke - kc).div_ceil(64).min(GROUP);
                for (c, tiles) in bt.chunks_exact_mut(64).enumerate().take(chunks) {
                    let tiles: &mut [Line; 64] = tiles.try_into().expect("64 lines");
                    let src = (blk.as_ptr() as *const u8).add(kc - kb + 64 * c);
                    pack_b(src, src.add(32 * 64 * bl), 64 * bl, tiles);
                }
                for c in 0..chunks {
                    // SAFETY: `c` points at the four accumulator tiles of this chunk (`cl` rows `sl` lines apart,
                    // 4 lines each, inside `acc`), `a` at the step's lines, `b` at the chunk's four packed tiles.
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
                        c = in(reg) (acc.as_mut_ptr() as *mut u8).add(4 * (kc + 64 * c)),
                        cs = in(reg) 64 * sl,
                        a = in(reg) at.as_ptr(),
                        b = in(reg) bt.as_ptr().add(64 * c),
                        st = in(reg) 64usize,
                        options(nostack),
                    );
                }
                kc += 64 * chunks;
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

/// The byte rows of some uint32 vectors `x` (`c x m`): row `i` holds byte `map[i].1` of vector `map[i].0`; bytes
/// that are zero in a whole vector (16-bit limbs have two) have no row. Zeroed when dropped.
struct ByteRows {
    bytes: Vec<u8>,
    map: Vec<(usize, usize)>,
}

impl ByteRows {
    fn new(x: &[u32], c: usize, m: usize) -> ByteRows {
        let mut map: Vec<(usize, usize)> = Vec::with_capacity(4 * c);
        for v in 0..c {
            let or = x[v * m..(v + 1) * m].iter().fold(0u32, |a, &b| a | b);
            for d in 0..4 {
                if (or >> (8 * d)) & 0xFF != 0 {
                    map.push((v, d));
                }
            }
        }
        let mut bytes = vec![0u8; map.len() * m];
        for (l, &(v, d)) in map.iter().enumerate() {
            for (dst, &val) in bytes[l * m..(l + 1) * m].iter_mut().zip(&x[v * m..(v + 1) * m]) {
                *dst = (val >> (8 * d)) as u8;
            }
        }
        ByteRows { bytes, map }
    }

    fn len(&self) -> usize {
        self.map.len()
    }

    /// `out[v][k] += sums[i][k] << 8 d` (wrapping) for the byte rows `first ..+ count`, `sums` being theirs.
    fn combine(&self, sums: &[i64], first: usize, count: usize, n: usize, out: &mut [i64]) {
        for (l, &(v, d)) in self.map[first..first + count].iter().enumerate() {
            for (ov, sv) in out[v * n..(v + 1) * n].iter_mut().zip(&sums[l * n..(l + 1) * n]) {
                *ov = ov.wrapping_add(sv.wrapping_shl(8 * d as u32));
            }
        }
    }
}

impl Drop for ByteRows {
    fn drop(&mut self) {
        self.bytes.zeroize();
    }
}

/// The check rows of a product's own pass over the weight (`super::amx`): the int32 limb rows `limbs` (`cl x m`)
/// as byte rows of their bit patterns. The sums are right modulo `2^32` for any row and the exact integer for
/// rows with `0 <= limb < 2^31` (the factory's: 16-bit limbs of prime-field vectors).
pub(super) struct Fused {
    rows: ByteRows,
    m: usize,
    cl: usize,
}

/// One thread's state of [`Fused`]: the block's int32 sums (tiles), the totals per byte row, scratch tiles.
pub(super) struct FusedThread {
    acc: Vec<Line>,
    sl: usize,
    at: Vec<Line>,
    bt: [Line; 64],
    zero: [Line; 32],
    tot: Vec<i64>,
    n: usize,
}

impl Fused {
    pub(super) fn new(limbs: &[i32], cl: usize, m: usize) -> Fused {
        assert!(limbs.len() == cl * m);
        let mut x: Vec<u32> = limbs.iter().map(|&v| v as u32).collect();
        let rows = ByteRows::new(&x, cl, m);
        x.zeroize();
        Fused { rows, m, cl }
    }

    /// State for a thread whose blocks have at most `kw` columns (a multiple of 64) of a weight with `n`.
    pub(super) fn thread(&self, n: usize, kw: usize) -> FusedThread {
        let sl = (kw.div_ceil(64) * 4) | 1; // lines per sums row; odd: the 16 rows of a tile in different L1 sets
        let tiles = self.rows.len().div_ceil(TILE_ROWS);
        FusedThread { acc: vec![ZERO_LINE; tiles * TILE_ROWS * sl], sl, at: Vec::new(), bt: [ZERO_LINE; 64],
                      zero: [ZERO_LINE; 32], tot: vec![0i64; self.rows.len() * n], n }
    }
}

impl FusedThread {
    /// The thread's sums per limb row (`cl x n`); the state is zeroed.
    pub(super) fn finish(mut self, f: &Fused) -> Vec<i64> {
        let mut out = vec![0i64; f.cl * self.n];
        f.rows.combine(&self.tot, 0, f.rows.len(), self.n, &mut out);
        self.tot.zeroize();
        for l in self.acc.iter_mut().chain(self.at.iter_mut()) {
            l.0.zeroize();
        }
        out
    }
}

/// The check rows over one weight block of the product kernel, read from the block's packed tiles (in cache: the
/// product is about to use them), not from the weight: `tot[i][k0 + c] += sum_j rows[i][j] w[j][k0 + c]` for the
/// weight rows `j0 ..+ jn` and the columns `k0 ..+ kn`.
///
/// `wp` is the kernel's packed block: tile `(group, step, half)` at line `((group * steps + step) * 2 + half) *
/// 16`, line `i` of it = the 64 bytes of weight row `j0 + 32 group + 16 half + i` at columns `k0 + 64 step`
/// (zero beyond the weight). Rows at or beyond `j0 + jn` may hold other threads' rows: their bytes of the check
/// rows are taken as zero.
///
/// # Safety
/// AMX available, this thread's tiles configured as eight 16 x 64 tiles; AVX-512 F and BW; `wp` holds `groups`
/// groups of `steps` steps as above; `jn <= 32 groups`, `kn <= 64 steps`, `k0 + kn <= n`, `k0` a multiple of 64.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn fused_block(f: &Fused, t: &mut FusedThread, wp: *const u8, groups: usize, steps: usize, j0: usize,
                                 jn: usize, k0: usize, kn: usize) {
    let (nb, m, n) = (f.rows.len(), f.m, t.n);
    if nb == 0 {
        return;
    }
    let pairs = groups.div_ceil(2);
    let tiles = nb.div_ceil(TILE_ROWS);
    assert!(jn <= 32 * groups && j0 + jn <= m && kn <= 64 * steps && k0 + kn <= n && k0.is_multiple_of(64));
    assert!(pairs <= MAX_STEPS && steps * 4 < t.sl && t.tot.len() == nb * n);
    // the byte rows of the block's weight rows as `A` tiles: `[pair][tile]`, 64 weight rows per line
    t.at.clear();
    t.at.resize(pairs * tiles * TILE_ROWS, ZERO_LINE);
    for p in 0..pairs {
        let js = j0 + 64 * p;
        let len = (j0 + jn).saturating_sub(js).min(64);
        for i in 0..nb {
            t.at[p * tiles * TILE_ROWS + i].0[..len].copy_from_slice(&f.rows.bytes[i * m + js..i * m + js + len]);
        }
    }
    let tile = |g: usize, s: usize| wp.add((g * steps + s) * 2 * TILE_ROWS * 64);
    for s in 0..steps {
        for p in 0..pairs {
            let hi = if 2 * p + 1 < groups { tile(2 * p + 1, s) } else { t.zero.as_ptr() as *const u8 };
            pack_b(tile(2 * p, s), hi, 64, &mut t.bt);
            for a in 0..tiles {
                // SAFETY: `c` points at the four sums tiles of this chunk (16 rows `sl` lines apart, 4 lines
                // each, inside `acc`), `a` at the 16 lines of (pair, tile), `b` at the four tiles just packed.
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
                    c = in(reg) (t.acc.as_mut_ptr() as *mut u8).add(a * TILE_ROWS * t.sl * 64 + 256 * s),
                    cs = in(reg) 64 * t.sl,
                    a = in(reg) t.at.as_ptr().add((p * tiles + a) * TILE_ROWS),
                    b = in(reg) t.bt.as_ptr(),
                    st = in(reg) 64usize,
                    options(nostack),
                );
            }
        }
    }
    for i in 0..nb {
        // SAFETY: row `i` of `acc` is `sl` aligned lines = more than `16 * 4 steps >= kn` int32.
        let a = std::slice::from_raw_parts_mut(t.acc.as_mut_ptr().add(i * t.sl) as *mut i32, steps * 64);
        for (tv, v) in t.tot[i * n + k0..i * n + k0 + kn].iter_mut().zip(a.iter()) {
            *tv += i64::from(*v);
        }
        a.fill(0);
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
    let rows = ByteRows::new(x, c, m);
    for g in 0..rows.len().div_ceil(TILE_ROWS) {
        let cl = (rows.len() - g * TILE_ROWS).min(TILE_ROWS);
        let mut sums = vec![0i64; cl * n];
        exact_rows(&rows.bytes[g * TILE_ROWS * m..(g * TILE_ROWS + cl) * m], cl, w, m, n, &mut sums, threads);
        rows.combine(&sums, g * TILE_ROWS, cl, n, out);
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
