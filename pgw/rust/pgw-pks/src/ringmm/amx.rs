//! `W8 r mod 2^32` on AMX-INT8 tiles (Sapphire Rapids and later Xeons), exactly.
//!
//! `r mod 2^32 = sum_d 256^d b_d` with `b_d` the four *unsigned* bytes of `r` (its little-endian bytes: no digit
//! conversion), so `W8 r = sum_d 256^d (W8 b_d) (mod 2^32)`, and each `W8 b_d` is a signed int8 x unsigned int8
//! product summed into wrapping int32 lanes: `tdpbsud` (no saturation: the instruction adds the four byte
//! products of a dword pair into the int32 accumulator modulo `2^32`). The result is the same integers as every
//! other path of [`super::ringmm_wrap32_isa`] (tested against the portable loop and an integer reference).
//!
//! One `tdpbsud` multiplies a 16 x 64 tile of the weight (16 weight rows, 64 inner positions, loaded straight from
//! the row-major weight with the row length as the stride: the weight is never copied or packed) with a 16 x 64
//! tile of one byte plane of `r` (16 groups of four inner positions x 16 rows of `r`) into a 16 x 16 int32 tile:
//! 16384 byte products per instruction against 32 for `vpdpwssd`. The micro kernel keeps two weight tiles and
//! two byte planes in registers (four accumulator tiles, four loads per four products) over one block of the inner
//! dimension and is run twice per (32 weight rows, 16 rows of `r`): planes 0-1, then planes 2-3; the eight product
//! tiles are then combined (`sum_d c_d << 8 d`, AVX-512) into the block's int32 accumulators.
//!
//! Tile loads are the expensive part (measured on Sapphire Rapids: a product takes about 5 ns, a load of 16
//! aligned consecutive lines 3 ns, of 16 lines that straddle cache lines 16 ns), so every tile is read from
//! 64-byte aligned, contiguous memory: `r` is packed once per call into byte-plane tiles, and the weight block
//! being multiplied is copied into tiles (the only copy of the weight: one block of a few hundred KiB per thread).
//!
//! Blocking ([`Blocking`], from the L2 size), outermost first: rows of `r` per pass over the weight (`sc`: more
//! rows than keep a block of byte planes in half of L2 are split into passes); weight rows (`jc`); the inner
//! dimension (`ks` steps of 64: the weight block is packed here; its tiles, the byte planes of all rows for these
//! steps and the accumulators of the block stay in L2); row blocks of `r` (the byte planes of one 16-row block for
//! these steps, `4 ks` KiB, stay in L1); 32-row weight groups (`2 ks` KiB each, read from L2). Threads split the
//! weight rows (whole 32-row groups) and share the packed `r`. The packed `r`, the accumulators and the product
//! tiles (secret) are zeroed before they are freed; the tile registers are released.

use super::{mask_of, RingMmError};
use std::arch::asm;
use std::arch::x86_64::*;
use std::sync::OnceLock;
use zeroize::Zeroize;

/// One cache line (the tiles are loaded and stored 64 bytes per row).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u64; 8]);

const ZERO_LINE: Line = Line([0; 8]);
/// Lines per tile (16 rows of 64 bytes).
const TL: usize = 16;

/// True when the CPU has AMX-TILE, AMX-INT8 and AVX-512 (F, BW), the OS saves the tile state, and Linux granted
/// this process the tile data (`arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)`: asked once).
pub(super) fn available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        if !(std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw")
             && std::arch::is_x86_feature_detected!("xsave")) {
            return false;
        }
        #[allow(unused_unsafe)]
        // SAFETY: CPUID exists on every x86-64 CPU; leaf 7 is below the maximum leaf of any CPU with AVX-512.
        let (l1, l7) = unsafe { (__cpuid(1), __cpuid_count(7, 0)) };
        let osxsave = l1.ecx & (1 << 27) != 0;
        let amx = l7.edx & (1 << 24) != 0 && l7.edx & (1 << 25) != 0; // AMX-TILE, AMX-INT8
        if !(osxsave && amx) {
            return false;
        }
        // SAFETY: OSXSAVE is set, so XGETBV is available.
        let xcr0 = unsafe { xcr0() };
        if xcr0 & (0b11 << 17) != (0b11 << 17) {
            return false; // the OS does not manage XTILECFG / XTILEDATA
        }
        let ret: i64;
        // SAFETY: arch_prctl(ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18): a plain system call with
        // integer arguments; it only changes what this process may use. rcx and r11 are clobbered by `syscall`.
        unsafe {
            asm!("syscall", inlateout("rax") 158i64 => ret, in("rdi") 0x1023i64, in("rsi") 18i64,
                 out("rcx") _, out("r11") _, options(nostack));
        }
        ret == 0
    })
}

#[target_feature(enable = "xsave")]
unsafe fn xcr0() -> u64 {
    _xgetbv(0)
}

/// Block sizes of one call (any positive values give the same result).
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocking {
    /// 64-position steps of the inner dimension per block (one micro kernel run).
    pub(super) ks: usize,
    /// Row blocks of `r` (16 rows each) whose byte planes of one block stay in L1 while the weight groups pass.
    pub(super) sg: usize,
    /// Weight rows per accumulator block (rounded down to a multiple of 32, at least 32).
    pub(super) jc: usize,
    /// Rows of `r` per pass over the weight (rounded up to a multiple of 16).
    pub(super) sc: usize,
}

/// The data cache of `level` (1 or 2) per hardware thread, in bytes: its size divided by the logical processors
/// that share it (CPUID leaf 4), i.e. half of the core's cache with hyper-threading. `fallback` if it cannot be
/// read.
fn cache_bytes(level: u32, fallback: usize) -> usize {
    for sub in 0..8 {
        #[allow(unused_unsafe)]
        // SAFETY: CPUID leaf 4 exists on every CPU with AMX.
        let c = unsafe { __cpuid_count(4, sub) };
        let kind = c.eax & 0x1f;
        if kind == 0 {
            break;
        }
        if (c.eax >> 5) & 7 == level && (kind == 1 || kind == 3) {
            let (ways, parts, line, sets) = (((c.ebx >> 22) & 0x3ff) + 1, ((c.ebx >> 12) & 0x3ff) + 1,
                                             (c.ebx & 0xfff) + 1, c.ecx.wrapping_add(1));
            let bytes = ways as usize * parts as usize * line as usize * sets as usize;
            let share = (((c.eax >> 14) & 0xfff) + 1) as usize;
            if bytes >= (16 << 10) {
                return (bytes / share.clamp(1, 2)).max(16 << 10);
            }
        }
    }
    fallback
}

/// `(L1d, L2)` bytes per hardware thread (cached).
fn caches() -> (usize, usize) {
    static C: OnceLock<(usize, usize)> = OnceLock::new();
    *C.get_or_init(|| (cache_bytes(1, 32 << 10), cache_bytes(2, 1 << 20)))
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok().filter(|&v| v > 0)
}

impl Blocking {
    /// For `rows` rows of `r` (the whole call) and inner dimension `n`, from the L2 size. `PGW_RINGMM_AMX_KS`,
    /// `_SG`, `_JC` and `_SC` override the sizes (tuning only).
    fn pick(rows: usize, n: usize) -> Blocking {
        let (l1, l2) = caches();
        let nks = n.div_ceil(64).max(1);
        // L1: 4 `ks` KiB of byte planes per row block stay, 2 `ks` KiB of weight per group pass, so 6 `ks` KiB of
        // the thread's L1 (half of a 48 KiB L1 when two hyper-threads share it): 8 steps on a core of its own, 4
        // with a sibling. Shorter blocks pay the tile stores and the combine more often. Measured: 8 is 5% faster
        // than 4 on a 4-vCPU Sapphire Rapids without hyper-threading; 4 is 25% faster than 8 at 12 threads and 8%
        // at 24 on a 32-vCPU Granite Rapids (16 cores, two threads each).
        let ks_l1 = match l1 / (6 << 10) {
            0..=3 => 2,
            4..=7 => 4,
            _ => 8,
        };
        let ks = env_usize("PGW_RINGMM_AMX_KS").unwrap_or(ks_l1).min(nks);
        let sg = env_usize("PGW_RINGMM_AMX_SG").unwrap_or(1);
        // rows of r per pass over the weight: the byte planes of one block (`256 ks` bytes per row) in half of L2
        let sc_max = ((l2 / 2) / (ks * 256) / 16 * 16).max(16);
        let sc = env_usize("PGW_RINGMM_AMX_SC").unwrap_or(sc_max);
        let sp = (rows.div_ceil(16).max(1) * 16).min(sc.div_ceil(16) * 16);
        // weight rows per block: the packed weight block (`64 ks` bytes per row) and the accumulators (`4 sp`) in
        // what is left of three quarters of L2
        let jc = env_usize("PGW_RINGMM_AMX_JC")
            .unwrap_or_else(|| ((l2 / 4 * 3).saturating_sub(sp * ks * 256) / (ks * 64 + sp * 4)).clamp(32, 2048));
        Blocking { ks, sg, jc, sc }
    }
}

/// `out[t][j] = sum_i r[t][i] w[j][i] mod 2^k` (shapes checked by the caller; `b, m, n > 0`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64], threads: usize)
                  -> Result<(), RingMmError> {
    run_with(Blocking::pick(b, n), r, b, n, w, m, k, out, threads, None)
}

/// Check vectors multiplied with the weight during the product's own pass over it: `limbs` is `(cl, m)` int32
/// (row-major), `sums` `(cl, n)` receives `sums[l][i] = sum_j limbs[l][j] w[j][i]` as int64. A row of `limbs`
/// is either a ring vector read modulo `2^32` (then `sums` is right modulo `2^32`: the products and partial sums
/// wrap in 32-bit lanes and are added sign-extended) or a limb with `|limb| <= 2^16` (then `sums` is the exact
/// integer: every 32-bit partial sum covers at most 128 weight rows, `128 * 2^16 * 2^7 = 2^30`).
pub(super) struct Checks<'a> {
    pub(super) limbs: &'a [i32],
    pub(super) cl: usize,
    pub(super) sums: &'a mut [i64],
}

/// [`run`] that also computes [`Checks`] (`1 <= cl <= 16`; `b >= 1`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_checks(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64],
                         threads: usize, checks: Checks) -> Result<(), RingMmError> {
    if checks.cl == 0 || checks.cl > 16 || checks.limbs.len() != checks.cl * m || checks.sums.len() != checks.cl * n
        || b == 0 {
        return Err(RingMmError(format!("ringmm checks: need 1..=16 limb rows of {m} and sums of {n}, b >= 1")));
    }
    run_with(Blocking::pick(b, n), r, b, n, w, m, k, out, threads, Some(checks))
}

/// [`run`] with the block sizes given (tests).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_with(blk: Blocking, r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64],
                       threads: usize, mut checks: Option<Checks>) -> Result<(), RingMmError> {
    if !available() {
        return Err(RingMmError("AMX is not available".into()));
    }
    let blk = Blocking { ks: blk.ks.max(1), sg: blk.sg.max(1), jc: (blk.jc / 32).max(1) * 32,
                         sc: blk.sc.max(1).div_ceil(16) * 16 };
    let mut t0 = 0;
    while t0 < b {
        let t1 = (t0 + blk.sc).min(b);
        // the check vectors ride on the first pass over the weight only
        run_rows(&r[t0 * n..t1 * n], t1 - t0, n, w, m, k, &mut out[t0 * m..t1 * m], threads, blk, checks.take());
        t0 = t1;
    }
    Ok(())
}

/// The byte planes of `r` as tiles: `[row block][step][plane]`, each 16 lines; line `q` of a tile holds, for the
/// 16 rows `t` of the block, the bytes `plane` of `r[t][64 step + 4 q + (0..4)]` (zero beyond `b` and `n`).
fn pack(r: &[i64], b: usize, n: usize, threads: usize) -> Vec<Line> {
    let nsb = b.div_ceil(16);
    let nks = n.div_ceil(64);
    let per = nks * 4 * TL;
    let mut out = vec![ZERO_LINE; nsb * per];
    let threads = threads.max(1).min(nsb);
    if threads <= 1 || b * n < (1 << 16) {
        for (sb, dst) in out.chunks_mut(per).enumerate() {
            // SAFETY: `available()` (the caller's ISA) implies AVX-512 F and BW.
            unsafe { pack_block(r, b, n, sb, dst) };
        }
    } else {
        let chunk = nsb.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, part) in out.chunks_mut(chunk * per).enumerate() {
                s.spawn(move || {
                    for (i, dst) in part.chunks_mut(per).enumerate() {
                        // SAFETY: as above.
                        unsafe { pack_block(r, b, n, ci * chunk + i, dst) };
                    }
                });
            }
        });
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_block(r: &[i64], b: usize, n: usize, sb: usize, dst: &mut [Line]) {
    let nks = n.div_ceil(64);
    assert!(dst.len() == nks * 4 * TL && r.len() == b * n);
    // within each 128-bit lane (four ring elements): dword `d` = the bytes `d` of the four elements
    let shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));
    // mb[t][4 q + d]: the dword of plane `d`, position group `q`, row `t`
    let mut mb = [[0u32; 64]; 16];
    let mut tail = [0i64; 64];
    for ks in 0..nks {
        let k0 = ks * 64;
        let kn = (n - k0).min(64);
        for (t, mrow) in mb.iter_mut().enumerate() {
            let row = sb * 16 + t;
            if row >= b {
                *mrow = [0; 64];
                continue;
            }
            let src: *const i64 = if kn == 64 {
                r[row * n + k0..row * n + k0 + 64].as_ptr()
            } else {
                tail = [0; 64];
                tail[..kn].copy_from_slice(&r[row * n + k0..row * n + k0 + kn]);
                tail.as_ptr()
            };
            for j in 0..4 {
                // SAFETY: `src` points at 64 readable i64; `mrow` holds 64 u32.
                let lo = _mm512_cvtepi64_epi32(_mm512_loadu_si512(src.add(16 * j) as *const _));
                let hi = _mm512_cvtepi64_epi32(_mm512_loadu_si512(src.add(16 * j + 8) as *const _));
                let x = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                _mm512_storeu_si512(mrow.as_mut_ptr().add(16 * j) as *mut _, _mm512_shuffle_epi8(x, shuf));
            }
        }
        // SAFETY: the four tiles of this step are 4 * 16 lines = 1024 dwords inside `dst` (asserted above).
        let base = dst.as_mut_ptr().add(ks * 4 * TL) as *mut u32;
        for (t, mrow) in mb.iter().enumerate() {
            for q in 0..16 {
                for d in 0..4 {
                    *base.add(d * 256 + q * 16 + t) = mrow[4 * q + d];
                }
            }
        }
    }
    mb.zeroize();
    tail.zeroize();
}

/// The tile configuration: palette 1, eight tiles of 16 rows x 64 bytes.
#[repr(C, align(64))]
struct TileCfg([u8; 64]);

fn tile_cfg() -> TileCfg {
    let mut c = TileCfg([0; 64]);
    c.0[0] = 1;
    for t in 0..8 {
        c.0[16 + 2 * t] = 64; // colsb (u16)
        c.0[48 + t] = 16; // rows
    }
    c
}

/// Four accumulator tiles over `steps` steps: `c[0] = A0 x B0`, `c[1] = A1 x B0`, `c[2] = A0 x B1`,
/// `c[3] = A1 x B1` (each 16 x 16 int32, `[weight row][row of r]`): `A0`, `A1` the two adjacent weight tiles at `ap`
/// (advanced two tiles per step), `B0`, `B1` the two adjacent plane tiles at `bp` (advanced four tiles per step).
///
/// # Safety
/// AMX is available and the thread's tiles are configured ([`tile_cfg`]); `steps >= 1`; `ap` has `2048 steps`
/// readable bytes, `bp` `4096 steps - 2048`, `c` 4096 writable ones.
#[inline(never)]
unsafe fn micro(ap: *const u8, bp: *const u8, steps: usize, c: *mut u8) {
    asm!(
        "tilezero tmm0",
        "tilezero tmm1",
        "tilezero tmm2",
        "tilezero tmm3",
        "2:",
        "tileloadd tmm4, [{a} + {s}*1]",
        "tileloadd tmm6, [{b} + {s}*1]",
        "tileloadd tmm5, [{a} + {s}*1 + 1024]",
        "tdpbsud tmm0, tmm4, tmm6",
        "tileloadd tmm7, [{b} + {s}*1 + 1024]",
        "tdpbsud tmm1, tmm5, tmm6",
        "tdpbsud tmm2, tmm4, tmm7",
        "tdpbsud tmm3, tmm5, tmm7",
        "add {a}, 2048",
        "add {b}, 4096",
        "dec {n}",
        "jnz 2b",
        "tilestored [{c} + {s}*1], tmm0",
        "tilestored [{c} + {s}*1 + 1024], tmm1",
        "tilestored [{c} + {s}*1 + 2048], tmm2",
        "tilestored [{c} + {s}*1 + 3072], tmm3",
        a = inout(reg) ap => _,
        b = inout(reg) bp => _,
        n = inout(reg) steps => _,
        c = in(reg) c,
        s = in(reg) 64usize,
        options(nostack),
    );
}

/// `acc[32 rows][16] += sum_d c_d << 8 d` for the eight product tiles of one (32 weight rows, 16 rows of `r`)
/// pair: `c` holds the micro kernel's four tiles for planes 0-1, then the four for planes 2-3.
///
/// # Safety
/// AVX-512F; `c` has 8192 readable bytes and `acc` 2048 readable and writable ones, both 64-byte aligned.
#[target_feature(enable = "avx512f")]
unsafe fn combine(c: *const u8, acc: *mut u8) {
    for ti in 0..2 {
        for i in 0..16 {
            let at = |tile: usize| _mm512_load_si512(c.add((tile + ti) * 1024 + i * 64) as *const _);
            let a = acc.add((ti * 16 + i) * 64) as *mut __m512i;
            let lo = _mm512_add_epi32(at(0), _mm512_slli_epi32::<8>(at(2)));
            let hi = _mm512_add_epi32(_mm512_slli_epi32::<16>(at(4)), _mm512_slli_epi32::<24>(at(6)));
            _mm512_store_si512(a, _mm512_add_epi32(_mm512_load_si512(a as *const _), _mm512_add_epi32(lo, hi)));
        }
    }
}

/// The weight block (rows `j0 ..+ 32 groups`, steps `ks0 ..+ steps`) as tiles `[group][step][2]`: line `i` of tile
/// `ti` holds the 64 bytes of row `j0 + 32 group + 16 ti + i` at the step (zero beyond `m` and `n`). Aligned and
/// contiguous: a tile load from the row-major weight itself costs several times more when its rows straddle
/// cache lines, and its 16 rows compete for the same L1 sets.
///
/// # Safety
/// AVX-512 F and BW.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_w(w: &[i8], m: usize, n: usize, j0: usize, groups: usize, ks0: usize, steps: usize,
                 dst: &mut [Line]) {
    let k0 = ks0 * 64;
    assert!(dst.len() >= groups * steps * 2 * TL && k0 < n && w.len() == m * n);
    let kn = (n - k0).min(steps * 64);
    let (full, rem) = (kn / 64, kn % 64);
    let zero = _mm512_setzero_si512();
    let d0 = dst.as_mut_ptr();
    for g in 0..groups {
        for r32 in 0..32 {
            let j = j0 + 32 * g + r32;
            let (ti, i) = (r32 / 16, r32 % 16);
            // SAFETY: line `i` of tile `(g, s, ti)` is inside `dst` (asserted) and 64-byte aligned.
            let line = |s: usize| d0.add(((g * steps + s) * 2 + ti) * TL + i) as *mut __m512i;
            if j >= m {
                for s in 0..steps {
                    _mm512_store_si512(line(s), zero);
                }
                continue;
            }
            if j + AHEAD < m {
                let p = w.as_ptr().wrapping_add((j + AHEAD) * n + k0);
                let mut off = 0;
                while off < kn + 63 {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(off.min(kn - 1)));
                    off += 64;
                }
            }
            // SAFETY: row `j < m`, bytes `k0 ..+ kn` of it are inside `w`; the masked load reads only `rem` bytes.
            let src = w.as_ptr().add(j * n + k0);
            for s in 0..full {
                _mm512_store_si512(line(s), _mm512_loadu_si512(src.add(64 * s) as *const _));
            }
            let mut s = full;
            if rem > 0 {
                _mm512_store_si512(line(s), _mm512_maskz_loadu_epi8((1u64 << rem) - 1, src.add(64 * s)));
                s += 1;
            }
            while s < steps {
                _mm512_store_si512(line(s), zero);
                s += 1;
            }
        }
    }
}

/// Rows ahead whose segment is prefetched by the block passes: a block's row segments are short (`64 steps`
/// bytes) and `n` bytes apart, a pattern the hardware prefetchers do not follow.
const AHEAD: usize = 12;

/// The check vectors over one weight block (rows `j0..j1`, inner positions `k0 ..+ kn`), read from the weight
/// itself (not from the packed tiles the product uses: its own addressing and its own loads), before the block is
/// packed: `tot[l][k0 + i] += sum_j limbs[l][j] w[j][k0 + i]`. `win` (`cl` rows of `kw >= kn` rounded up to 16)
/// holds the 32-bit partial sums of at most 128 rows.
///
/// # Safety
/// AVX-512 F and BW; `j1 <= m`, `k0 + kn <= n`, `w` is `m * n`, `limbs` `cl * m`, `tot` `cl * n`, `win` `cl * kw`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn check_block(w: &[i8], m: usize, n: usize, j0: usize, j1: usize, k0: usize, kn: usize, limbs: &[i32],
                      cl: usize, win: &mut [i32], kw: usize, tot: &mut [i64]) {
    assert!(j1 <= m && k0 + kn <= n && w.len() == m * n && limbs.len() == cl * m && tot.len() == cl * n);
    assert!(cl <= 16 && kn.div_ceil(16) * 16 <= kw && win.len() >= cl * kw);
    let mut mult = [_mm512_setzero_si512(); 16];
    let mut since = 0;
    let mut tail = [0i8; 16];
    for j in j0..j1 {
        if j + AHEAD < m {
            let p = w.as_ptr().wrapping_add((j + AHEAD) * n + k0);
            let mut off = 0;
            while off < kn + 63 {
                _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(off.min(kn - 1)));
                off += 64;
            }
        }
        for (l, mu) in mult.iter_mut().enumerate().take(cl) {
            *mu = _mm512_set1_epi32(limbs[l * m + j]);
        }
        let src = w[j * n + k0..j * n + k0 + kn].as_ptr();
        let mut o = 0;
        while o < kn {
            // SAFETY: 16 bytes at `src + o` are inside the row segment, or the last `kn - o` are copied out.
            let x = if o + 16 <= kn {
                _mm512_cvtepi8_epi32(_mm_loadu_si128(src.add(o) as *const _))
            } else {
                tail = [0; 16];
                std::ptr::copy_nonoverlapping(src.add(o), tail.as_mut_ptr(), kn - o);
                _mm512_cvtepi8_epi32(_mm_loadu_si128(tail.as_ptr() as *const _))
            };
            for (l, mu) in mult.iter().enumerate().take(cl) {
                // SAFETY: `o + 16 <= kw`: inside row `l` of `win` (asserted above).
                let a = win.as_mut_ptr().add(l * kw + o) as *mut __m512i;
                _mm512_storeu_si512(a, _mm512_add_epi32(_mm512_loadu_si512(a as *const _), _mm512_mullo_epi32(x, *mu)));
            }
            o += 16;
        }
        since += 1;
        if since == 128 || j + 1 == j1 {
            for l in 0..cl {
                let (wrow, trow) = (&mut win[l * kw..l * kw + kn], &mut tot[l * n + k0..l * n + k0 + kn]);
                for (t, v) in trow.iter_mut().zip(wrow.iter_mut()) {
                    *t = t.wrapping_add(i64::from(*v));
                    *v = 0;
                }
            }
            since = 0;
        }
    }
    mult.zeroize();
    tail.zeroize();
}

struct OutPtr(*mut i64, usize);
// SAFETY: each thread writes the columns of its own weight rows of every output row only (disjoint ranges).
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}
impl OutPtr {
    /// The output element `i` (bounds checked); written through the raw pointer, never as a shared `&mut`.
    fn at(&self, i: usize) -> *mut i64 {
        assert!(i < self.1);
        // SAFETY: `i < len`: inside the output buffer.
        unsafe { self.0.add(i) }
    }
}

fn wipe(lines: &mut [Line]) {
    for l in lines.iter_mut() {
        l.0.zeroize();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_rows(r: &[i64], b: usize, n: usize, w: &[i8], m: usize, k: u32, out: &mut [i64], threads: usize,
            blk: Blocking, checks: Option<Checks>) {
    let mut rp = pack(r, b, n, threads);
    let nsb = b.div_ceil(16);
    let nks = n.div_ceil(64);
    let mask = mask_of(k);
    let groups = m.div_ceil(32);
    // a thread is worth starting for about half a millisecond of work (2^27 multiply-adds)
    let threads = threads.max(1).min(groups).min(((b * m).saturating_mul(n) >> 27).max(1));
    let per = groups.div_ceil(threads) * 32;
    assert!(out.len() == b * m && w.len() == m * n);
    let op = OutPtr(out.as_mut_ptr(), out.len());
    let rps: &[Line] = &rp;
    let (limbs, cl): (&[i32], usize) = checks.as_ref().map_or((&[], 0), |c| (c.limbs, c.cl));
    let body = |j0: usize, j1: usize| -> Vec<i64> {
        let cfg = tile_cfg();
        // SAFETY: AMX is available and granted (`available()`); the configuration is a valid palette-1 one.
        unsafe { asm!("ldtilecfg [{c}]", c = in(reg) cfg.0.as_ptr(), options(nostack, readonly)) };
        let ks = blk.ks.min(nks);
        let gmax = (blk.jc / 32).min((j1 - j0).div_ceil(32));
        // accumulators `[group][row block]`: 32 lines (32 weight rows x 16 rows of r, int32) each
        let mut acc = vec![ZERO_LINE; gmax * nsb * 32];
        let mut wp = vec![ZERO_LINE; gmax * ks * 2 * TL];
        let mut c = [ZERO_LINE; 8 * TL];
        let kw = ks * 64;
        let mut tot: Vec<i64> = vec![0; cl * n];
        let mut win: Vec<i32> = vec![0; cl * kw];
        let mut jc0 = j0;
        while jc0 < j1 {
            let jcn = (gmax * 32).min(j1 - jc0);
            let ng = jcn.div_ceil(32);
            acc[..ng * nsb * 32].fill(ZERO_LINE);
            let mut ks0 = 0;
            while ks0 < nks {
                let steps = ks.min(nks - ks0);
                // SAFETY: AMX implies AVX-512 F and BW here (`available()`); the block's rows end at `j1 <= m` and
                // its positions inside `n`.
                unsafe {
                    if cl > 0 {
                        let (k0, kn) = (ks0 * 64, (n - ks0 * 64).min(steps * 64));
                        check_block(w, m, n, jc0, jc0 + jcn, k0, kn, limbs, cl, &mut win, kw, &mut tot);
                    }
                    pack_w(w, m, n, jc0, ng, ks0, steps, &mut wp);
                }
                let mut sb0 = 0;
                while sb0 < nsb {
                    let sb1 = (sb0 + blk.sg).min(nsb);
                    for g in 0..ng {
                        let ap = wp[g * steps * 2 * TL..(g + 1) * steps * 2 * TL].as_ptr() as *const u8;
                        for sb in sb0..sb1 {
                            let planes = &rps[(sb * nks + ks0) * 4 * TL..(sb * nks + ks0 + steps) * 4 * TL];
                            let a = acc[(g * nsb + sb) * 32..(g * nsb + sb + 1) * 32].as_mut_ptr() as *mut u8;
                            let cp = c.as_mut_ptr() as *mut u8;
                            // SAFETY: tiles configured above; `ap` is `steps` steps of two weight tiles, `planes`
                            // `steps` steps of four plane tiles (the second pass starts two tiles in and reads
                            // two per step), `c` eight tiles, `a` the 32 accumulator lines of (g, sb).
                            unsafe {
                                let bp = planes.as_ptr() as *const u8;
                                micro(ap, bp, steps, cp);
                                micro(ap, bp.add(2 * 1024), steps, cp.add(4 * 1024));
                                combine(cp, a);
                            }
                        }
                    }
                    sb0 = sb1;
                }
                ks0 += steps;
            }
            let accw = acc.as_ptr() as *const u32;
            for t in 0..b {
                let o = op.at(t * m + jc0 + jcn - 1).wrapping_sub(jcn - 1);
                let (sb, tl) = (t / 16, t % 16);
                for jj in 0..jcn {
                    // SAFETY: the accumulator of (group jj / 32, row block sb) is 512 dwords inside `acc`;
                    // `o .. o + jcn` is inside the output (its last element was bounds checked) and this thread
                    // alone writes the columns [jc0, jc0 + jcn) of every row.
                    unsafe {
                        let v = *accw.add(((jj / 32) * nsb + sb) * 512 + (jj % 32) * 16 + tl);
                        o.add(jj).write(i64::from(v & mask));
                    }
                }
            }
            jc0 += jcn;
        }
        wipe(&mut acc);
        wipe(&mut c);
        win.zeroize();
        // SAFETY: AMX available; releases this thread's tile state (the tiles hold partial products).
        unsafe { asm!("tilerelease", options(nostack, nomem)) };
        tot
    };
    let mut parts: Vec<Vec<i64>> = if threads <= 1 {
        vec![body(0, m)]
    } else {
        std::thread::scope(|s| {
            let body = &body;
            let hs: Vec<_> = (0..m).step_by(per).map(|j0| s.spawn(move || body(j0, (j0 + per).min(m)))).collect();
            hs.into_iter().map(|h| h.join().expect("ringmm thread")).collect()
        })
    };
    if let Some(ch) = checks {
        ch.sums.fill(0);
        for part in parts.iter() {
            for (o, v) in ch.sums.iter_mut().zip(part) {
                *o = o.wrapping_add(*v);
            }
        }
    }
    for part in parts.iter_mut() {
        part.zeroize();
    }
    wipe(&mut rp);
}
