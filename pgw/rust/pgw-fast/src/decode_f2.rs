//! Native fused2 decode driver (`PGW_FUSED2_DECODE_NATIVE`, opt-in; default off): the decoder layers of one
//! fused2 pass of one sequence (a few rows) — `2L + 1` masked provider trips (layer 0's qkv, then per layer the
//! pairs `o + gate_up` and `down + next qkv`, the last layer's `down` single) and the float work between them —
//! in one native call per run with the GIL released. Python (`pgw.engine.fused2_native`) runs once per call.
//!
//! It is the native twin of `pgw.engine.fused2.Fused2Schedule` on the native float ops (`float_ops = "native"`)
//! with `Fused2MaskedBackend` over the lane (`LaneFused2Provider`): the same integers, the same float64
//! roundings in the same order (numpy's pairwise sums are reproduced exactly by [`pairwise_sum`]), the same
//! attention / SiLU kernels (`attn.rs`, `layer.rs`), the same payload bytes and checks, so the outputs are bit
//! for bit those of the Python path (`tests/engine/test_fused2_native.py`).
//!
//! Per trip: quantization with the exact a-priori bounds (most activation bits `<= A` such that every genuine
//! output fits `2^C`), masking with the pass's mask rows (`x_hat = x + r_x`, `R_hat = R + v - hmul * W1 r_x`, all
//! mod `2^K`; taken by Python from the mask source, one slot per token, single use), the payload packed
//! `K/8`-byte little-endian, the duplicate-row fingerprints recorded on the shared [`DupHistory`] *before* the
//! payload leaves (optional), the lane trip on the native [`TripChannel`], native unpack + unmask + centering, the
//! range and `F_p` (`p = 2^61 - 1`) Freivalds checks of both stages (`u1 . (H - R) == (u1 hmul W1) . x`,
//! `u2 . Z == (u2 W2') . H`) before any output is used, then the float work. Sampled trips hand back
//! `(pos, x_hat, xq)` for the noise statistics; Python ends a call at a sampled trip, so its statistics run
//! before the next payload is built. Any failure returns a code at the failing trip and wipes the pass.

#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]

use crate::attn::{auto_threads, rope_attend, Dims, Kv};
use crate::finish::wipe;
use crate::lane::{LaneError, RequestHeader, TripChannel};
use crate::layer::silu_rows;
use crate::noise::DupHistory;
use numpy::{PyArray1, PyArray2, PyArray4, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use std::time::{Duration, Instant};

/// Cumulative ns of the fused2 driver's local work per trip kind (benchmarks; timing only):
/// `[before the lane x3, after the lane x3, trips x3, unmask x3, checks x3, float x3]`, kinds = (first single,
/// pair A: o + gate_up, pair B: down + next qkv; the last single counts as B).
static F2_PHASE_NS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

fn f2_phase_add(i: usize, v: u64) {
    F2_PHASE_NS[i].fetch_add(v, std::sync::atomic::Ordering::Relaxed);
}

/// The fused2 driver's phase counters (see [`F2_PHASE_NS`]); `reset` zeroes them after reading.
#[pyfunction]
#[pyo3(signature = (reset = false))]
fn f2_phase_ns(reset: bool) -> Vec<u64> {
    F2_PHASE_NS
        .iter()
        .map(|a| if reset { a.swap(0, std::sync::atomic::Ordering::Relaxed) } else { a.load(std::sync::atomic::Ordering::Relaxed) })
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Fused2Driver>()?;
    m.add_function(wrap_pyfunction!(f2_pairwise_sum, m)?)?;
    m.add_function(wrap_pyfunction!(f2_quantize, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(f2_phase_ns, m)?)?;
    Ok(())
}

fn verr(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

/// `fused2._SLACK`.
const SLACK: f64 = 1.0 + 1e-9;
const P61: u64 = (1 << 61) - 1;

const F_SAMPLED: u8 = 2;
/// Test hook: hand back the trip's payload (the provider-visible body).
const F_RECORD: u8 = 4;

/// Return codes of [`Fused2Driver::run`].
const DONE: u8 = 0;
const LANE_STATUS: u8 = 2;
const OVERFLOW: u8 = 3;
const DUPLICATE: u8 = 4;
const CHECK_FAILED: u8 = 5;
const LANE_ERROR: u8 = 6;
const NONFINITE: u8 = 7;

/// numpy's pairwise summation of a contiguous float64 reduction (`DOUBLE_pairwise_sum`, `PW_BLOCKSIZE = 128`),
/// started from `-0.0` as numpy does: `np.add.reduce` / `sum(axis=-1)` give exactly this value (and `mean` this
/// value divided by `n`).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 is available (checked at run time).
        return unsafe { pairwise_sum_avx2(a) };
    }
    pairwise_sum_base(a)
}

/// The body of [`pairwise_sum`]: `$rec` is the recursion (the same function, so a feature-specific copy stays
/// in its own code). Lane-wise vector adds of the eight partial sums are the same IEEE additions in the same
/// order, so every copy gives the same bits.
macro_rules! pairwise_body {
    ($a:expr, $rec:ident) => {{
        let a: &[f64] = $a;
        let n = a.len();
        if n < 8 {
            let mut r = -0.0f64;
            for &v in a {
                r += v;
            }
            r
        } else if n <= 128 {
            let mut r = [0f64; 8];
            r.copy_from_slice(&a[..8]);
            let mut i = 8;
            while i < n - (n % 8) {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += a[i];
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            $rec(&a[..n2]) + $rec(&a[n2..])
        }
    }};
}

fn pairwise_sum_base(a: &[f64]) -> f64 {
    pairwise_body!(a, pairwise_sum_base)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pairwise_sum_avx2(a: &[f64]) -> f64 {
    pairwise_body!(a, pairwise_sum_avx2)
}

/// Whether the driver's AVX2 code copies run: the CPU has AVX2 and ``PGW_FUSED2_AVX2`` is not ``0`` (read once).
/// They compute the same bits as the baseline copies (the same IEEE operations in the same order, element-wise
/// vectorized, no FMA contraction; exact integer arithmetic): only the instructions differ.
#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::is_x86_feature_detected!("avx2")
            && std::env::var("PGW_FUSED2_AVX2").map(|v| v.trim() != "0").unwrap_or(true)
    })
}

/// `max_j |x[j]|` folded from 0 (`x.iter().fold(0, |m, v| m.max(v.abs()))`) over eight independent lanes: `max`
/// of non-NaN values is associative and commutative and `f64::max` skips NaN in any grouping, so the value is the
/// same; the lanes only break the dependency chain.
#[inline(always)]
fn amax(x: &[f64]) -> f64 {
    let mut m = [0f64; 8];
    let mut ch = x.chunks_exact(8);
    for c in &mut ch {
        for j in 0..8 {
            m[j] = m[j].max(c[j].abs());
        }
    }
    let mut r = ch.remainder().iter().fold(0f64, |a, v| a.max(v.abs()));
    for v in m {
        r = r.max(v);
    }
    r
}

/// `np.sum(x * x)` of one row (numpy: the product array, then the pairwise reduction).
#[inline(always)]
fn sum_sq(x: &[f64], tmp: &mut Vec<f64>) -> f64 {
    tmp.clear();
    tmp.extend(x.iter().map(|v| v * v));
    pairwise_sum(tmp)
}

/// One row of `fused2._quant_rows`: `(q, s)` with `s = amax / qmax` (1 for a zero row), `q = clip(rint(x / s))`.
#[inline(always)]
fn quant_row(x: &[f64], bits: u32, q: &mut [f64]) -> f64 {
    let qmax = ((1i64 << (bits - 1)) - 1) as f64;
    let amax = amax(x);
    let s = if amax > 0.0 { amax / qmax } else { 1.0 };
    for (o, &v) in q.iter_mut().zip(x) {
        o.clone_from(&(v / s).round_ties_even().clamp(-qmax, qmax));
    }
    s
}

/// Public constants of one fused2 linear (`F2Linear`).
#[derive(Clone)]
struct Lin {
    n: usize,
    m: usize,
    /// Row scales (float64; `normed_output`).
    scale: Vec<f64>,
    bias: Option<Vec<f64>>,
    /// Residual grid `scale / hmul` (a trip's first linear).
    grid: Vec<f64>,
    hmul: Option<Vec<u64>>,
    wnorm: f64,
    sigma: f64,
}

struct Checks {
    u: Vec<u64>,
    uw: Vec<u64>,
}

impl Drop for Checks {
    fn drop(&mut self) {
        wipe(&mut self.u);
        wipe(&mut self.uw);
    }
}

struct DupCfg {
    cols: Vec<i64>,
    shift: u32,
    mult: Vec<u64>,
    groups: usize,
    per: usize,
    limit: usize,
}

#[derive(Default)]
struct TripCfg {
    l1: Option<Lin>,
    l2: Option<Lin>,
    c1: Option<Checks>,
    c2: Option<Checks>,
    item: u16,
    dup: Option<DupCfg>,
}

/// One trip of a hybrid program (`pgw.engine.fused_parallel.HybridWeights`: sequential and converted layers, the
/// stale-attention extra inputs): its widths and the float work after it.
#[derive(Clone, Copy, Default)]
struct Prog {
    n1: usize,
    m1: usize,
    m2: usize,
    /// 0: the trip's second stage (trip 0: its only stage) is layer `layer`'s input stage; 1: trip A of the
    /// sequential layer `layer` (`o` + residual -> `gate_up`); 2: the pass's last trip.
    kind: u8,
    layer: usize,
    /// Row blocks of the input stage: qkv, the parallel layer's gate_up, the next layer's stale qkv (`b == a`: none).
    q: (usize, usize),
    gu: (usize, usize),
    sq: (usize, usize),
    /// The input stage reads `[h | W_o a~]` (a stale-attention layer): its gate_up rows are normalized by
    /// `rms(h + W_o a~)`.
    ext: bool,
    /// The layer is a converted (parallel) layer.
    par: bool,
    /// The next layer is a stale-attention layer: the trip that ends this layer carries its stale output.
    next_stale: bool,
}

/// The pass state between calls (secret: wiped when the pass ends or fails).
#[derive(Default)]
struct Pass {
    t: usize,
    start: usize,
    pos: usize,
    active: bool,
    /// The fixed-point residual stream as float64 (`ex["h"]`), `(t, hidden)`.
    h: Vec<f64>,
    /// The current layer's qkv outputs (float32), `(t, qkv)`.
    qkv: Vec<f32>,
    /// The next trip's activations (attention output or SiLU), float32.
    act: Vec<f32>,
    /// Scratch.
    gu: Vec<f32>,
    xq: Vec<i64>,
    rq: Vec<i64>,
    y: Vec<i64>,
    z: Vec<i64>,
    payload: Vec<u8>,
    reply: Vec<u8>,
    keys: Vec<u64>,
    f64a: Vec<f64>,
    f64b: Vec<f64>,
    /// head_fold: the last trip's logits (float32), `(t, vocab)`.
    logits: Vec<f32>,
    /// Hybrid programs: the next trip's inputs `x` and residual (float64, the trip's `n1` / `m1` per row), the stale
    /// attention output of the next layer (float32, `(t, nq)`) and scratch.
    xin: Vec<f64>,
    hin: Vec<f64>,
    stale: Vec<f32>,
    attn: Vec<f32>,
    hfull: Vec<f64>,
    /// local_qkv0: the int16 inputs and the pooled partial products of the exact local product (scratch).
    x16: Vec<i16>,
    lparts: Vec<i64>,
}

impl Pass {
    fn wipe(&mut self) {
        wipe(&mut self.h);
        wipe(&mut self.qkv);
        wipe(&mut self.act);
        wipe(&mut self.gu);
        wipe(&mut self.xq);
        wipe(&mut self.rq);
        wipe(&mut self.y);
        wipe(&mut self.z);
        wipe(&mut self.payload);
        wipe(&mut self.reply);
        wipe(&mut self.f64a);
        wipe(&mut self.f64b);
        wipe(&mut self.logits);
        wipe(&mut self.xin);
        wipe(&mut self.hin);
        wipe(&mut self.stale);
        wipe(&mut self.attn);
        wipe(&mut self.hfull);
        wipe(&mut self.x16);
        wipe(&mut self.lparts);
        self.active = false;
    }
}

#[derive(Default, Clone, Copy)]
struct Stats {
    trips: u64,
    rows: u64,
    bytes_up: u64,
    bytes_down: u64,
    checks: u64,
    remote_ns: u64,
    local_ns: u64,
    compute_us: u64,
    dup_rows: u64,
    dups: u64,
}

enum Outcome {
    Done,
    Status(u8),
    Overflow(String),
    NonFinite,
    Duplicate(usize),
    Check { stage: u8, code: u8 },
    Lane(&'static str),
}

/// One trip's masks (borrowed from Python's int64 arrays, read without the GIL).
struct MaskIn<'a> {
    r_x: &'a [i64],
    wr_x: &'a [i64],
    v: Option<&'a [i64]>,
    wv: Option<&'a [i64]>,
}

struct LaneIn<'a> {
    ch: &'a TripChannel,
    ring: u8,
    deadline_ms: u32,
    timeout: Duration,
}

struct View<'a> {
    hidden: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    inter: usize,
    attn_scale: f64,
    eps: f64,
    attn_threads: usize,
    attn_block: usize,
    layers: usize,
    cap: usize,
    k: u32,
    a_bits: u32,
    c_bits: u32,
    trips: &'a [TripCfg],
    /// head_fold (item table v2): the last trip is the pair (last down, folded head); logits into `Pass::logits`.
    head_fold: bool,
    /// local_qkv0: layer 0's public folded qkv int8 matrix, transposed (`(n, m)` row-major); trip 0 is computed
    /// here exactly.
    local0: Option<&'a [i8]>,
    /// A hybrid program (one entry per trip) instead of fused2's fixed `2L + 1` trips.
    prog: Option<&'a [Prog]>,
    /// Hybrid: the stale attention writes the real KV cache (`stale_past = "exact"`) instead of the stale one.
    stale_exact: bool,
}

/// `y (t, m) = xq (t, n) @ W8^T` exactly (local_qkv0: the integers the provider would return for trip 0), with
/// `W8` held transposed (`w8t`, `(n, m)` row-major, set by `set_local_qkv0`). The quantizer bounds every input
/// by `|x| <= 2^(A-1) - 1`, so for `A <= 15` the inputs fit int16 and the product is
/// [`crate::local::gemv`]'s (AVX2 `vpmaddwd`, int32 partial sums flushed into int64 before they can overflow,
/// feature blocks on the pool): exact integers, so the result is the same in any order or split. Inputs wider
/// than that (A > 15, or a bound the quantizer did not keep) take the exact int64 loop.
fn local_product_t(w8t: &[i8], xq: &[i64], t: usize, n: usize, m: usize, a_bits: u32, y: &mut [i64],
                   x16: &mut Vec<i16>, parts: &mut Vec<i64>) -> bool {
    let lim = if a_bits <= 15 { 1i64 << (a_bits - 1) } else { 0 };
    let xs = &xq[..t * n];
    let ys = &mut y[..t * m];
    if lim > 0 && xs.iter().all(|&v| v > -lim && v < lim) {
        x16.clear();
        x16.extend(xs.iter().map(|&v| v as i16));
        let ok = crate::local::gemv(x16, t, n, w8t, m, a_bits, ys, 0, parts);
        wipe(x16);
        return ok;
    }
    ys.fill(0);
    for i in 0..n {
        let wr = &w8t[i * m..(i + 1) * m];
        for r in 0..t {
            let xi = xs[r * n + i];
            for (yv, &wv) in ys[r * m..(r + 1) * m].iter_mut().zip(wr) {
                *yv += i64::from(wv) * xi; // |w| <= 127, |x| <= 2^C: fits int64
            }
        }
    }
    true
}

/// The previous formulation of [`local_product_t`] (row-major `W8 (m, n)`, one row): the tests' reference.
#[cfg(test)]
fn local_product(w: &[i8], xq: &[i64], n: usize, m: usize, y: &mut [i64]) -> bool {
    // |x| <= 2^C fits i32 only for small inputs: the quantized embedding row has |x| < 2^(A-1) <= 2^23, but the
    // i32 dot path below needs |x| < 2^15 (i16) with blocks of 2048 terms (|sum| < 127 * 2^15 * 2048 < 2^31);
    // larger inputs take the exact i64 loop.
    let small = xq.iter().all(|&v| (-32768..32768).contains(&v));
    let x16: Vec<i16> = if small { xq.iter().map(|&v| v as i16).collect() } else { Vec::new() };
    let row = |j: usize| -> i64 {
        let wr = &w[j * n..(j + 1) * n];
        if small {
            let mut acc = 0i64;
            for (wc, xc) in wr.chunks(2048).zip(x16.chunks(2048)) {
                let mut a32 = 0i32;
                for (&a, &b) in wc.iter().zip(xc) {
                    a32 += i32::from(a) * i32::from(b); // vectorizes (pmaddwd-style)
                }
                acc += i64::from(a32);
            }
            return acc;
        }
        let mut acc = 0i64;
        for (&a, &b) in wr.iter().zip(xq) {
            acc += i64::from(a) * b;
        }
        acc
    };
    let parts = if m * n >= 1 << 20 { (crate::prepare::pool::global().workers() + 1).clamp(1, 16) } else { 1 };
    if parts < 2 {
        for (j, o) in y.iter_mut().enumerate().take(m) {
            *o = row(j);
        }
        return true;
    }
    let yp = SendPtr(y.as_mut_ptr());
    crate::prepare::pool::global().run(parts, &|i| {
        let (a, b) = range_of(m, parts, i);
        for j in a..b {
            // SAFETY: element j is written by this task only; y outlives the run.
            unsafe { *yp.get().add(j) = row(j) };
        }
    })
}

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// `fused2.quantize_single` of one row: most bits `<= A` with `wnorm ||q|| <= 2^C`.
#[inline(always)]
fn quantize_single_row(x: &[f64], wnorm: f64, a_bits: u32, c_bits: u32, q: &mut [f64], tmp: &mut Vec<f64>) -> Option<f64> {
    let limit = (1u64 << c_bits) as f64;
    for bits in (2..=a_bits).rev() {
        let s = quant_row(x, bits, q);
        let na = sum_sq(q, tmp).sqrt();
        if na * wnorm * SLACK <= limit {
            return Some(s);
        }
    }
    None
}

/// `fused2.quantize_pair` of one row: `(s, bits)` and `q`, `rr` (the residual on `l1`'s grid).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn quantize_pair_row(a: &[f64], h: &[f64], l1: &Lin, l2: Option<&Lin>, a_bits: u32, c_bits: u32, q: &mut [f64],
                     rr: &mut [f64], tmp: &mut Vec<f64>) -> Option<f64> {
    let limit = (1u64 << c_bits) as f64;
    for bits in (2..=a_bits).rev() {
        let sb = quant_row(a, bits, q);
        for ((o, &hv), &g) in rr.iter_mut().zip(h).zip(&l1.grid) {
            *o = (hv / (g * sb)).round_ties_even();
        }
        let na = sum_sq(q, tmp).sqrt();
        let rmax = amax(rr);
        let b_h = rmax + l1.wnorm * na;
        let mut fits = b_h * SLACK <= limit;
        if let Some(l2) = l2 {
            let b_z = l2.wnorm * (sum_sq(rr, tmp).sqrt() + l1.sigma * na);
            fits &= b_z * SLACK <= limit;
        }
        if fits {
            return Some(sb);
        }
    }
    None
}

/// `1 / sqrt(mean(h^2) + eps)` (`fused2.rinv_rows`).
#[inline(always)]
fn rinv_row(h: &[f64], eps: f64, tmp: &mut Vec<f64>) -> f64 {
    1.0 / (sum_sq(h, tmp) / h.len() as f64 + eps).sqrt()
}

/// `fused2.normed_output` of one row (no gateway columns): `((Z * scale) * (s * rinv) + bias) as f32`.
#[inline(always)]
fn normed_row(z: &[i64], lin: &Lin, s: f64, rinv: f64, out: &mut [f32]) {
    let f = s * rinv;
    for (j, (o, &zv)) in out.iter_mut().zip(z).enumerate() {
        let mut v = (zv as f64 * lin.scale[j]) * f;
        if let Some(b) = &lin.bias {
            v += b[j];
        }
        *o = v as f32;
    }
}

/// `fused2.residual_from` of one row: `(H * grid) * s` (float64).
#[inline(always)]
fn residual_row(hq: &[i64], lin: &Lin, s: f64, out: &mut [f64]) {
    for ((o, &v), &g) in out.iter_mut().zip(hq).zip(&lin.grid) {
        *o = (v as f64 * g) * s;
    }
}

/// `PGW_FUSED2_SPLIT` (read once; default 0 = off): split the wide element-wise stages of a one-row pair trip
/// (unmask of `Z`, the stage-2 check's dot products, the normed gate/up and SiLU) into this many fixed element
/// ranges on the persistent pool. Element-wise results are the same bits; the check's sums are exact mod p.
fn split_cfg() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PGW_FUSED2_SPLIT").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0).min(64)
    })
}

/// `PGW_FUSED2_SPLIT_MIN_ELEMS` (read once; default 8192): stages with fewer elements stay serial.
fn split_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PGW_FUSED2_SPLIT_MIN_ELEMS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8192).max(2)
    })
}

/// Ranges for `len` elements (0 = serial: off, or fewer than `split_min()` elements).
fn split_parts(len: usize) -> usize {
    let c = split_cfg();
    if c < 2 || len < split_min() {
        0
    } else {
        c.min(len.div_ceil(64)).max(2)
    }
}

/// `[a, b)` of range `i` of `parts` over `len` (64-element aligned boundaries).
fn range_of(len: usize, parts: usize, i: usize) -> (usize, usize) {
    let per = len.div_ceil(parts).div_ceil(64) * 64;
    ((i * per).min(len), ((i + 1) * per).min(len))
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
// SAFETY: used only for disjoint element ranges written by one task each while the owner waits.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

#[inline(always)]
fn pack_into(vals: impl Iterator<Item = u64>, nb: usize, out: &mut [u8]) {
    // the same bytes as `chunk.copy_from_slice(&v.to_le_bytes()[..nb])` per element, with one 8-byte store per
    // element while 8 bytes fit (the spill into the next element is overwritten by it: elements go in order)
    let cnt = out.len() / nb;
    for (i, v) in vals.take(cnt).enumerate() {
        let o = i * nb;
        if o + 8 <= out.len() {
            out[o..o + 8].copy_from_slice(&v.to_le_bytes());
        } else {
            out[o..o + nb].copy_from_slice(&v.to_le_bytes()[..nb]);
        }
    }
}

#[inline(always)]
fn unpack_at(b: &[u8], nb: usize, i: usize) -> u64 {
    let o = i * nb;
    if o + 8 <= b.len() {
        // one unaligned 8-byte load, the element's nb low bytes kept (same value as the byte copy below)
        let w = u64::from_le_bytes(b[o..o + 8].try_into().expect("8 bytes"));
        return if nb >= 8 { w } else { w & ((1u64 << (8 * nb)) - 1) };
    }
    let mut w = [0u8; 8];
    w[..nb].copy_from_slice(&b[o..o + nb]);
    u64::from_le_bytes(w)
}

#[inline(always)]
fn center(v: u64, k: u32) -> i64 {
    let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
    let v = v & mask;
    if k < 64 && v >= 1u64 << (k - 1) {
        (v as i64) - (1i64 << (k - 1)) - (1i64 << (k - 1))
    } else {
        v as i64
    }
}

/// `out[e] = center(unpack_at(b, nb, off + e) - mask[e], k)` for every `e < out.len()`: the unmask of one
/// reply part. Elements whose 8-byte load stays inside `b` take one unaligned load and a branch-free sign
/// extension of the low `k` bits (the low `k <= 8 nb` bits of a difference depend only on the operands' low `k`
/// bits, so the next element's bytes in the load cannot change them): the same values as the reference loop,
/// which the rest take.
#[inline(always)]
fn unmask_into(b: &[u8], nb: usize, off: usize, mask: &[i64], k: u32, out: &mut [i64]) {
    let len = out.len();
    assert!(mask.len() >= len && (off + len) * nb <= b.len() && (1..=8).contains(&nb) && k <= 8 * nb as u32);
    let fast = if b.len() >= 8 { ((b.len() - 8) / nb + 1).saturating_sub(off).min(len) } else { 0 };
    let sh = 64 - k;
    let base = &b[off * nb..];
    for (e, (o, &mv)) in out[..fast].iter_mut().zip(&mask[..fast]).enumerate() {
        // SAFETY: e < fast, so (off + e) * nb + 8 <= b.len(): the 8 bytes at e * nb of `base` are inside `b`.
        let w = u64::from_le(unsafe { base.as_ptr().add(e * nb).cast::<u64>().read_unaligned() });
        *o = ((w.wrapping_sub(mv as u64) << sh) as i64) >> sh;
    }
    for e in fast..len {
        out[e] = center(unpack_at(b, nb, off + e).wrapping_sub(mask[e] as u64), k);
    }
}

/// Run trips `p.pos .. end` (GIL released): [`run_loop_body`] in its AVX2 copy when [`avx2`] (the same bits),
/// else the baseline one.
#[allow(clippy::too_many_arguments)]
fn run_loop<T: Kv>(
    cfg: &View<'_>,
    p: &mut Pass,
    masks: &[MaskIn<'_>],
    flags: &[u8],
    rids: &[[u8; 16]],
    end: usize,
    lane: &LaneIn<'_>,
    dup_hist: Option<&DupHistory>,
    kc: &mut [T],
    vc: &mut [T],
    skv: Option<(&mut [T], &mut [T])>,
    cos: &[f32],
    sin: &[f32],
    sampled: &mut Vec<(usize, Vec<i64>, Vec<i64>)>,
    recorded: &mut Vec<(usize, Vec<u8>)>,
    st: &mut Stats,
) -> Outcome {
    #[cfg(target_arch = "x86_64")]
    if avx2() {
        // SAFETY: AVX2 is available (checked at run time).
        return unsafe { run_loop_avx2(cfg, p, masks, flags, rids, end, lane, dup_hist, kc, vc, skv, cos, sin, sampled, recorded, st) };
    }
    run_loop_body(cfg, p, masks, flags, rids, end, lane, dup_hist, kc, vc, skv, cos, sin, sampled, recorded, st)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_loop_avx2<T: Kv>(
    cfg: &View<'_>,
    p: &mut Pass,
    masks: &[MaskIn<'_>],
    flags: &[u8],
    rids: &[[u8; 16]],
    end: usize,
    lane: &LaneIn<'_>,
    dup_hist: Option<&DupHistory>,
    kc: &mut [T],
    vc: &mut [T],
    skv: Option<(&mut [T], &mut [T])>,
    cos: &[f32],
    sin: &[f32],
    sampled: &mut Vec<(usize, Vec<i64>, Vec<i64>)>,
    recorded: &mut Vec<(usize, Vec<u8>)>,
    st: &mut Stats,
) -> Outcome {
    run_loop_body(cfg, p, masks, flags, rids, end, lane, dup_hist, kc, vc, skv, cos, sin, sampled, recorded, st)
}

/// The trip loop (see [`run_loop`]); inlined into each copy, with the element-wise helpers it calls.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_loop_body<T: Kv>(
    cfg: &View<'_>,
    p: &mut Pass,
    masks: &[MaskIn<'_>],
    flags: &[u8],
    rids: &[[u8; 16]],
    end: usize,
    lane: &LaneIn<'_>,
    dup_hist: Option<&DupHistory>,
    kc: &mut [T],
    vc: &mut [T],
    mut skv: Option<(&mut [T], &mut [T])>,
    cos: &[f32],
    sin: &[f32],
    sampled: &mut Vec<(usize, Vec<i64>, Vec<i64>)>,
    recorded: &mut Vec<(usize, Vec<u8>)>,
    st: &mut Stats,
) -> Outcome {
    let t = p.t;
    let base = p.pos;
    let k = cfg.k;
    let nb = (k / 8) as usize;
    let kmask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
    let bound = 1i64 << cfg.c_bits;
    let hidden = cfg.hidden;
    let total = cfg.trips.len();
    let mut tmp: Vec<f64> = Vec::new();
    let mut svals = vec![0f64; t];
    while p.pos < end {
        let pos = p.pos;
        let i = pos - base;
        let tc = &cfg.trips[pos];
        let l1 = tc.l1.as_ref().expect("configured");
        let l2 = tc.l2.as_ref();
        let (n1, m1) = (l1.n, l1.m);
        let m2 = l2.map_or(0, |l| l.m);
        let last = pos + 1 == total;
        let local = pos == 0 && cfg.local0.is_some();
        let kind = match cfg.prog {
            Some(pr) => if pos == 0 { 0 } else if pr[pos].kind == 1 { 1 } else { 2 },
            None => if pos == 0 { 0 } else if (pos - 1) % 2 == 0 { 1 } else { 2 },
        };
        let t0 = Instant::now();
        // ---- quantize (the gateway's roundings) ----
        p.xq.resize(t * n1, 0);
        p.f64a.resize(t * n1, 0.0);
        let mut qrow = vec![0f64; n1];
        if pos == 0 {
            if !p.h[..t * hidden].iter().all(|v| v.is_finite()) {
                return Outcome::NonFinite;
            }
            for r in 0..t {
                let x = &p.h[r * hidden..(r + 1) * hidden];
                match quantize_single_row(x, l1.wnorm, cfg.a_bits, cfg.c_bits, &mut qrow, &mut tmp) {
                    Some(s) => svals[r] = s,
                    None => return Outcome::Overflow(format!("fused2: trip {pos} input cannot be bounded by 2^{}", cfg.c_bits)),
                }
                for (o, &v) in p.xq[r * n1..(r + 1) * n1].iter_mut().zip(&qrow) {
                    *o = v as i64;
                }
            }
            p.rq.clear();
        } else if cfg.prog.is_some() {
            // hybrid: the inputs the previous trip's float work left (x and the residual on l1's rows)
            if p.xin.len() != t * n1 || p.hin.len() != t * m1 {
                return Outcome::Overflow(format!("fused2 hybrid: trip {pos} inputs do not match the program"));
            }
            if !p.xin.iter().all(|v| v.is_finite()) || !p.hin.iter().all(|v| v.is_finite()) {
                return Outcome::NonFinite;
            }
            p.rq.resize(t * m1, 0);
            let mut rrow = vec![0f64; m1];
            for r in 0..t {
                let l2q = if last && !cfg.head_fold { None } else { l2 };
                match quantize_pair_row(&p.xin[r * n1..(r + 1) * n1], &p.hin[r * m1..(r + 1) * m1], l1, l2q,
                                        cfg.a_bits, cfg.c_bits, &mut qrow, &mut rrow, &mut tmp) {
                    Some(s) => svals[r] = s,
                    None => return Outcome::Overflow(format!("fused2: trip {pos} cannot be bounded by 2^{}", cfg.c_bits)),
                }
                for (o, &v) in p.xq[r * n1..(r + 1) * n1].iter_mut().zip(&qrow) {
                    *o = v as i64;
                }
                for (o, &v) in p.rq[r * m1..(r + 1) * m1].iter_mut().zip(&rrow) {
                    *o = v as i64;
                }
            }
            wipe(&mut rrow);
        } else {
            if !p.act[..t * n1].iter().all(|v| v.is_finite()) || !p.h[..t * hidden].iter().all(|v| v.is_finite()) {
                return Outcome::NonFinite;
            }
            p.rq.resize(t * m1, 0);
            let mut rrow = vec![0f64; m1];
            let mut arow = vec![0f64; n1];
            for r in 0..t {
                for (o, &v) in arow.iter_mut().zip(&p.act[r * n1..(r + 1) * n1]) {
                    *o = f64::from(v);
                }
                let h = &p.h[r * hidden..(r + 1) * hidden];
                let l2q = if last && !cfg.head_fold { None } else { l2 };
                match quantize_pair_row(&arow, h, l1, l2q, cfg.a_bits, cfg.c_bits, &mut qrow, &mut rrow, &mut tmp) {
                    Some(s) => svals[r] = s,
                    None => return Outcome::Overflow(format!("fused2: trip {pos} cannot be bounded by 2^{}", cfg.c_bits)),
                }
                for (o, &v) in p.xq[r * n1..(r + 1) * n1].iter_mut().zip(&qrow) {
                    *o = v as i64;
                }
                for (o, &v) in p.rq[r * m1..(r + 1) * m1].iter_mut().zip(&rrow) {
                    *o = v as i64;
                }
            }
            wipe(&mut rrow);
            wipe(&mut arow);
        }
        wipe(&mut qrow);
        if p.xq[..t * n1].iter().any(|v| v.unsigned_abs() > bound as u64) {
            return Outcome::Overflow("fused2 input out of range".into());
        }
        let t2: Instant;
        let pair = l2.is_some() && (!last || cfg.head_fold);
        if local {
            // local_qkv0: the exact integers of the provider's product, computed here (no mask, no trip, no check)
            let w = cfg.local0.expect("local");
            p.y.resize(t * m1, 0);
            if !local_product_t(w, &p.xq, t, n1, m1, cfg.a_bits, &mut p.y, &mut p.x16, &mut p.lparts) {
                return Outcome::Overflow("fused2: internal error in a local product task".into());
            }
            t2 = Instant::now();
            st.local_ns += ns(t2 - t0);
            f2_phase_add(kind, ns(t2 - t0));
        } else {
        // ---- mask + pack ----
        let mk = &masks[i];
        let body_len = t * (n1 + if pair { m1 } else { 0 }) * nb;
        p.payload.resize(body_len, 0);
        {
            let xs = &p.xq[..t * n1];
            pack_into(xs.iter().zip(mk.r_x).map(|(&x, &r)| (x as u64).wrapping_add(r as u64) & kmask), nb,
                      &mut p.payload[..t * n1 * nb]);
            if pair {
                let (v, hm) = (mk.v.expect("pair masks"), l1.hmul.as_deref());
                let rq = &p.rq[..t * m1];
                // (row, column) by iteration, not `e % m1` (a division per element)
                let cols = (0..t).flat_map(|_| 0..m1);
                let it = (0..t * m1).zip(cols).map(|(e, j)| {
                    let wr = mk.wr_x[e] as u64;
                    let wr = match hm {
                        Some(h) => wr.wrapping_mul(h[j]) & kmask,
                        None => wr,
                    };
                    let r_r = (v[e] as u64).wrapping_sub(wr) & kmask; // r_R = v - hmul * W1 r_x
                    (rq[e] as u64).wrapping_add(r_r) & kmask
                });
                pack_into(it, nb, &mut p.payload[t * n1 * nb..]);
            }
        }
        // the noise monitor's every-call check, before the payload leaves
        if let (Some(d), Some(hist)) = (tc.dup.as_ref(), dup_hist) {
            p.keys.resize(t * d.groups, 0);
            if let Err(e) = crate::noise::dup_keys(&p.payload[..t * n1 * nb], t, n1, nb, &d.cols, d.shift, &d.mult,
                                                   d.groups, d.per, &mut p.keys) {
                return Outcome::Overflow(e);
            }
            let dups = hist.record_raw(&p.keys[..t * d.groups], t, d.groups, d.limit);
            st.dup_rows += t as u64;
            if dups > 0 {
                st.dups += dups as u64;
                return Outcome::Duplicate(dups);
            }
        }
        if flags[i] & F_SAMPLED != 0 {
            let xh: Vec<i64> = (0..t * n1).map(|e| unpack_at(&p.payload, nb, e) as i64).collect();
            sampled.push((pos, xh, p.xq[..t * n1].to_vec()));
        }
        if flags[i] & F_RECORD != 0 {
            recorded.push((pos, p.payload.clone()));
        }
        // ---- the trip ----
        let mut rid = rids[i];
        rid[6] = (rid[6] & 0x0F) | 0x40;
        rid[8] = (rid[8] & 0x3F) | 0x80;
        let out_m = if pair { m1 + m2 } else { m1 };
        let olen = t * out_m * nb;
        p.reply.resize(olen, 0);
        let hdr = RequestHeader {
            ring: lane.ring,
            linear: tc.item,
            rows: t as u16,
            deadline_ms: lane.deadline_ms,
            body_len: body_len as u32,
            request_id: rid,
        };
        let t1 = Instant::now();
        st.local_ns += ns(t1 - t0);
        f2_phase_add(kind, ns(t1 - t0));
        f2_phase_add(6 + kind, 1);
        if crate::lane::wait_prefetch::enabled() {
            // read right after the reply (timing only): this trip's unmask masks and check vectors, the
            // next trip's input masks
            use crate::lane::wait_prefetch::add_slice;
            add_slice(mk.wr_x);
            if let Some(v) = mk.v {
                add_slice(v);
            }
            if let Some(w) = mk.wv {
                add_slice(w);
            }
            for c in [tc.c1.as_ref(), tc.c2.as_ref()].into_iter().flatten() {
                add_slice(&c.u);
                add_slice(&c.uw);
            }
            if let Some(nx) = masks.get(i + 1) {
                add_slice(nx.r_x);
            }
        }
        let res = lane.ch.trip_raw(&hdr, &p.payload, &mut p.reply, lane.timeout);
        crate::lane::wait_prefetch::clear();
        t2 = Instant::now();
        st.remote_ns += ns(t2 - t1);
        match res {
            Ok((0, cus)) => st.compute_us += u64::from(cus),
            Ok((status, _)) => return Outcome::Status(status),
            Err(e) => {
                return Outcome::Lane(match e {
                    LaneError::Io(_) => "OSError",
                    LaneError::Protocol(_) => "ProtocolError",
                    LaneError::Refused(_) => "Refused",
                    LaneError::Closed => "Closed",
                })
            }
        }
        st.trips += 1;
        st.rows += t as u64;
        st.bytes_up += body_len as u64;
        st.bytes_down += olen as u64;
        let tu = Instant::now();
        // ---- unmask + checks (before any output is used) ----
        p.y.resize(t * m1, 0);
        let rb = &p.reply;
        if pair {
            let v = mk.v.expect("pair masks");
            let wv = mk.wv.expect("pair masks");
            unmask_into(rb, nb, 0, &v[..t * m1], k, &mut p.y[..t * m1]); // reply: pack(H) || pack(Z)
            p.z.resize(t * m2, 0);
            let parts = split_parts(t * m2);
            if parts >= 2 {
                // the same element-wise unmask in fixed element ranges on the pool (PGW_FUSED2_SPLIT)
                let zp = SendPtr(p.z.as_mut_ptr());
                let off = t * m1;
                let ok = crate::prepare::pool::global().run(parts, &|i| {
                    let (a, b) = range_of(t * m2, parts, i);
                    if a < b {
                        // SAFETY: elements [a, b) are written by this task only; p.z outlives the run.
                        let zs = unsafe { std::slice::from_raw_parts_mut(zp.get().add(a), b - a) };
                        unmask_into(rb, nb, off + a, &wv[a..b], k, zs);
                    }
                });
                if !ok {
                    return Outcome::Overflow("fused2: internal error in an unmask task".into());
                }
            } else {
                unmask_into(rb, nb, t * m1, &wv[..t * m2], k, &mut p.z[..t * m2]);
            }
        } else {
            unmask_into(rb, nb, 0, &mk.wr_x[..t * m1], k, &mut p.y[..t * m1]);
        }
        let tc0 = Instant::now();
        f2_phase_add(9 + kind, ns(tc0 - tu));
        let c1 = tc.c1.as_ref().expect("configured");
        // stage 1 (pair: H - R == hmul * W1 x; single: Y == W1 x)
        let off = if pair { Some(&p.rq[..t * m1]) } else { None };
        let s1 = crate::p61::check(&p.y[..t * m1], off, &c1.u, &p.xq[..t * n1], &c1.uw, m1, n1, bound);
        st.checks += 1;
        if s1 != 0 {
            return Outcome::Check { stage: 1, code: s1 };
        }
        if pair {
            let c2 = tc.c2.as_ref().expect("configured");
            let s2 = if t == 1 && split_parts(m2) >= 2 {
                crate::p61::check_split(&p.z[..m2], &c2.u, &p.y[..m1], &c2.uw, m2, m1, bound, split_parts(m2))
            } else {
                crate::p61::check(&p.z[..t * m2], None, &c2.u, &p.y[..t * m1], &c2.uw, m2, m1, bound)
            };
            st.checks += 1;
            if s2 != 0 {
                return Outcome::Check { stage: 2, code: s2 };
            }
        }
        let tfl = Instant::now();
        f2_phase_add(12 + kind, ns(tfl - tc0));
        } // the provider trip (not local)
        let tfl = Instant::now();
        // ---- the float work after the trip ----
        if let (Some(pr), false) = (cfg.prog, last) {
            let next_n1 = cfg.trips[pos + 1].l1.as_ref().map_or(0, |l| l.n);
            let next_m1 = cfg.trips[pos + 1].l1.as_ref().map_or(0, |l| l.m);
            if let Err(o) = hy_post(cfg, p, &pr[pos], pos, l1, l2, &svals, next_n1, next_m1, kc, vc, &mut skv, cos,
                                    sin, &mut tmp) {
                return o;
            }
        } else if pos == 0 {
            let qc = m1;
            p.qkv.resize(t * qc, 0.0);
            for r in 0..t {
                let rinv = rinv_row(&p.h[r * hidden..(r + 1) * hidden], cfg.eps, &mut tmp);
                normed_row(&p.y[r * m1..(r + 1) * m1], l1, svals[r], rinv, &mut p.qkv[r * qc..(r + 1) * qc]);
            }
            attend(cfg, p, 0, kc, vc, cos, sin);
        } else if last && cfg.head_fold {
            // head_fold: the residual from the verified H, then the logits from the folded head's Z
            // (fused2.Fused2Schedule._last_with_head: residual_from, normed_output with rinv of the new residual)
            let hl = l2.expect("head");
            p.logits.resize(t * m2, 0.0);
            p.h.resize(t * hidden, 0.0);
            for r in 0..t {
                residual_row(&p.y[r * m1..(r + 1) * m1], l1, svals[r], &mut p.h[r * hidden..(r + 1) * hidden]);
                let rinv = rinv_row(&p.h[r * hidden..(r + 1) * hidden], cfg.eps, &mut tmp);
                let parts = split_parts(m2);
                if parts >= 2 {
                    // the same element-wise products in fixed ranges on the pool (PGW_FUSED2_SPLIT)
                    let f = svals[r] * rinv;
                    let (zs, lp) = (&p.z[r * m2..(r + 1) * m2], SendPtr(p.logits[r * m2..].as_mut_ptr()));
                    let ok = crate::prepare::pool::global().run(parts, &|i| {
                        let (a, b) = range_of(m2, parts, i);
                        for j in a..b {
                            let mut v = (zs[j] as f64 * hl.scale[j]) * f;
                            if let Some(bb) = &hl.bias {
                                v += bb[j];
                            }
                            // SAFETY: element j is written by this task only; p.logits outlives the run.
                            unsafe { *lp.get().add(j) = v as f32 };
                        }
                    });
                    if !ok {
                        return Outcome::Overflow("fused2: internal error in a head task".into());
                    }
                } else {
                    normed_row(&p.z[r * m2..(r + 1) * m2], hl, svals[r], rinv, &mut p.logits[r * m2..(r + 1) * m2]);
                }
            }
        } else if last {
            p.h.resize(t * hidden, 0.0);
            for r in 0..t {
                let hq: Vec<i64> = (0..m1).map(|j| p.y[r * m1 + j] + p.rq[r * m1 + j]).collect();
                residual_row(&hq, l1, svals[r], &mut p.h[r * hidden..(r + 1) * hidden]);
            }
        } else {
            let l2 = l2.expect("pair");
            for r in 0..t {
                residual_row(&p.y[r * m1..(r + 1) * m1], l1, svals[r], &mut p.h[r * hidden..(r + 1) * hidden]);
            }
            let layer = (pos - 1) / 2;
            if (pos - 1) % 2 == 0 {
                // trip A: gate_up (normed), then SiLU
                p.gu.resize(t * m2, 0.0);
                let inter = cfg.inter;
                p.act.resize(t * inter.max(cfg.nh * cfg.hd), 0.0);
                let parts = split_parts(t * m2);
                if t == 1 && parts >= 2 && m2 == 2 * inter {
                    // the same element-wise float work in fixed ranges on the pool (PGW_FUSED2_SPLIT)
                    let rinv = rinv_row(&p.h[..hidden], cfg.eps, &mut tmp);
                    let f = svals[0] * rinv;
                    let (zs, gp, ap) = (&p.z[..m2], SendPtr(p.gu.as_mut_ptr()), SendPtr(p.act.as_mut_ptr()));
                    let ok = crate::prepare::pool::global().run(parts, &|i| {
                        let (a, b) = range_of(m2, parts, i);
                        for j in a..b {
                            let mut v = (zs[j] as f64 * l2.scale[j]) * f;
                            if let Some(bb) = &l2.bias {
                                v += bb[j];
                            }
                            // SAFETY: element j is written by this task only; p.gu outlives the run.
                            unsafe { *gp.get().add(j) = v as f32 };
                        }
                    });
                    let ok2 = ok && crate::prepare::pool::global().run(parts, &|i| {
                        let (a, b) = range_of(inter, parts, i);
                        if a < b {
                            // SAFETY: the gate/up halves were fully written above (joined); this task
                            // writes act[a..b] only.
                            let gu = unsafe { std::slice::from_raw_parts(gp.get().cast_const(), m2) };
                            let out = unsafe { std::slice::from_raw_parts_mut(ap.get().add(a), b - a) };
                            crate::layer::silu_mul_row(&gu[a..b], &gu[inter + a..inter + b], out);
                        }
                    });
                    if !ok2 {
                        return Outcome::Overflow("fused2: internal error in a float task".into());
                    }
                } else {
                    for r in 0..t {
                        let rinv = rinv_row(&p.h[r * hidden..(r + 1) * hidden], cfg.eps, &mut tmp);
                        normed_row(&p.z[r * m2..(r + 1) * m2], l2, svals[r], rinv, &mut p.gu[r * m2..(r + 1) * m2]);
                    }
                    silu_rows(&p.gu[..t * 2 * inter], &mut p.act[..t * inter], inter);
                }
            } else {
                // trip B: the next layer's qkv (normed), then its attention
                p.qkv.resize(t * m2, 0.0);
                for r in 0..t {
                    let rinv = rinv_row(&p.h[r * hidden..(r + 1) * hidden], cfg.eps, &mut tmp);
                    normed_row(&p.z[r * m2..(r + 1) * m2], l2, svals[r], rinv, &mut p.qkv[r * m2..(r + 1) * m2]);
                }
                attend(cfg, p, layer + 1, kc, vc, cos, sin);
            }
        }
        p.pos = pos + 1;
        let te = Instant::now();
        f2_phase_add(15 + kind, ns(te - tfl));
        f2_phase_add(3 + kind, ns(te - t2));
        st.local_ns += ns(te - t2);
    }
    wipe(&mut tmp);
    Outcome::Done
}

/// `HybridFusedSchedule._outputs` of one row: `(((Z * scale) * s) * mult + bias) as f32` (numpy's order: the
/// row factor `s` first, then the per-block norm factor).
#[inline(always)]
fn hy_row(z: &[i64], lin: &Lin, s: f64, mult: &[f64], out: &mut [f32]) {
    for (j, o) in out.iter_mut().enumerate() {
        let mut v = ((z[j] as f64 * lin.scale[j]) * s) * mult[j];
        if let Some(b) = &lin.bias {
            v += b[j];
        }
        *o = v as f32;
    }
}

/// The float work after a hybrid trip (`pgw.engine.fused_parallel.HybridFusedSchedule.layer`): the residual from
/// the verified `H`, then for an input stage the outputs per block, the layer's attention, the next layer's stale
/// attention and (converted layer) the SiLU; for trip A the normed gate_up and SiLU. Leaves the next trip's
/// `x` / residual in `p.xin` / `p.hin`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn hy_post<T: Kv>(cfg: &View<'_>, p: &mut Pass, pg: &Prog, pos: usize, l1: &Lin, l2: Option<&Lin>, svals: &[f64],
                  next_n1: usize, next_m1: usize, kc: &mut [T], vc: &mut [T], skv: &mut Option<(&mut [T], &mut [T])>,
                  cos: &[f32], sin: &[f32], tmp: &mut Vec<f64>) -> Result<(), Outcome> {
    let t = p.t;
    let d = cfg.hidden;
    let nq = cfg.nh * cfg.hd;
    let inter = cfg.inter;
    let qcols = (cfg.nh + 2 * cfg.kvh) * cfg.hd;
    let bad = || Outcome::Overflow(format!("fused2 hybrid: trip {pos} does not match the program"));
    let m1 = l1.m;
    // the residual (input stage / trip A: from H; trip 0: the embedded rows already in p.h)
    if pos > 0 {
        p.hfull.resize(t * m1, 0.0);
        for r in 0..t {
            residual_row(&p.y[r * m1..(r + 1) * m1], l1, svals[r], &mut p.hfull[r * m1..(r + 1) * m1]);
        }
        let hw = if pg.ext { 2 * d } else { d };
        if m1 != hw {
            return Err(bad());
        }
        p.h.resize(t * d, 0.0);
        for r in 0..t {
            let (a, b) = (r * d, r * m1);
            let src: Vec<f64> = p.hfull[b..b + d].to_vec();
            p.h[a..a + d].copy_from_slice(&src);
        }
    } else {
        p.hfull.clear();
        let src: Vec<f64> = p.h[..t * d].to_vec();
        p.hfull.extend_from_slice(&src);
    }
    let hw = if pos > 0 { m1 } else { d };
    let mut silu_in = std::mem::take(&mut p.gu);
    let mut act = std::mem::take(&mut p.act);
    let res = (|| -> Result<(), Outcome> {
        if pg.kind == 1 {
            // trip A of a sequential layer: gate_up (normed by rms(h1)), SiLU; then the end trip's inputs
            let l2 = l2.ok_or_else(bad)?;
            let m2 = l2.m;
            if m2 != 2 * inter || p.z.len() < t * m2 {
                return Err(bad());
            }
            silu_in.resize(t * m2, 0.0);
            for r in 0..t {
                let rinv = rinv_row(&p.h[r * d..(r + 1) * d], cfg.eps, tmp);
                normed_row(&p.z[r * m2..(r + 1) * m2], l2, svals[r], rinv, &mut silu_in[r * m2..(r + 1) * m2]);
            }
            act.resize(t * inter, 0.0);
            silu_rows(&silu_in[..t * m2], &mut act[..t * inter], inter);
            let ext = if pg.next_stale { nq } else { 0 };
            if next_n1 != inter + ext || next_m1 != d * if pg.next_stale { 2 } else { 1 } {
                return Err(bad());
            }
            p.xin.clear();
            p.hin.clear();
            for r in 0..t {
                p.xin.extend(act[r * inter..(r + 1) * inter].iter().map(|&v| f64::from(v)));
                if pg.next_stale {
                    if p.stale.len() < t * nq {
                        return Err(bad());
                    }
                    p.xin.extend(p.stale[r * nq..(r + 1) * nq].iter().map(|&v| f64::from(v)));
                }
                p.hin.extend_from_slice(&p.h[r * d..(r + 1) * d]);
                if pg.next_stale {
                    p.hin.extend(std::iter::repeat_n(0.0, d));
                }
            }
            return Ok(());
        }
        if pg.kind != 0 {
            return Err(bad());
        }
        // an input stage: Z of the trip's second stage (trip 0: its only stage)
        let (lz, zsrc) = if pos == 0 { (l1, &p.y) } else { (l2.ok_or_else(bad)?, &p.z) };
        let mz = lz.m;
        if zsrc.len() < t * mz || pg.q.1 - pg.q.0 != qcols {
            return Err(bad());
        }
        let mut zf = vec![0f32; t * mz];
        let mut mult = vec![0f64; mz];
        for r in 0..t {
            let hr = &p.hfull[r * hw..(r + 1) * hw];
            let rh = rinv_row(&hr[..d], cfg.eps, tmp);
            mult.iter_mut().for_each(|m| *m = rh);
            if pg.ext && pg.gu.1 > pg.gu.0 {
                let sum: Vec<f64> = (0..d).map(|j| hr[j] + hr[d + j]).collect();
                let re = rinv_row(&sum, cfg.eps, tmp);
                mult[pg.gu.0..pg.gu.1].iter_mut().for_each(|m| *m = re);
            }
            hy_row(&zsrc[r * mz..(r + 1) * mz], lz, svals[r], &mult, &mut zf[r * mz..(r + 1) * mz]);
        }
        // the layer's attention (real KV cache)
        p.qkv.resize(t * qcols, 0.0);
        for r in 0..t {
            p.qkv[r * qcols..(r + 1) * qcols].copy_from_slice(&zf[r * mz + pg.q.0..r * mz + pg.q.1]);
        }
        p.attn.resize(t * nq, 0.0);
        attend_buf(cfg, t, p.start, pg.layer, &p.qkv[..t * qcols], kc, vc, cos, sin, &mut p.attn);
        // the next layer's stale attention (the stale KV cache, or the real one with stale_past = "exact")
        if pg.sq.1 > pg.sq.0 {
            if pg.sq.1 - pg.sq.0 != qcols || pg.layer + 1 >= cfg.layers {
                return Err(bad());
            }
            for r in 0..t {
                p.qkv[r * qcols..(r + 1) * qcols].copy_from_slice(&zf[r * mz + pg.sq.0..r * mz + pg.sq.1]);
            }
            p.stale.resize(t * nq, 0.0);
            if cfg.stale_exact {
                attend_buf(cfg, t, p.start, pg.layer + 1, &p.qkv[..t * qcols], kc, vc, cos, sin, &mut p.stale);
            } else {
                let (sk, sv) = skv.as_mut().ok_or_else(|| Outcome::Overflow("fused2 hybrid: no stale KV cache".into()))?;
                attend_buf(cfg, t, p.start, pg.layer + 1, &p.qkv[..t * qcols], sk, sv, cos, sin, &mut p.stale);
            }
        }
        p.xin.clear();
        p.hin.clear();
        if pg.par {
            if pg.gu.1 - pg.gu.0 != 2 * inter {
                return Err(bad());
            }
            silu_in.resize(t * 2 * inter, 0.0);
            for r in 0..t {
                silu_in[r * 2 * inter..(r + 1) * 2 * inter].copy_from_slice(&zf[r * mz + pg.gu.0..r * mz + pg.gu.1]);
            }
            act.resize(t * inter, 0.0);
            silu_rows(&silu_in[..t * 2 * inter], &mut act[..t * inter], inter);
            let ext = if pg.next_stale { nq } else { 0 };
            if next_n1 != nq + inter + ext || next_m1 != d * if pg.next_stale { 2 } else { 1 } {
                return Err(bad());
            }
            for r in 0..t {
                p.xin.extend(p.attn[r * nq..(r + 1) * nq].iter().map(|&v| f64::from(v)));
                p.xin.extend(act[r * inter..(r + 1) * inter].iter().map(|&v| f64::from(v)));
                if pg.next_stale {
                    p.xin.extend(p.stale[r * nq..(r + 1) * nq].iter().map(|&v| f64::from(v)));
                }
                p.hin.extend_from_slice(&p.h[r * d..(r + 1) * d]);
                if pg.next_stale {
                    p.hin.extend(std::iter::repeat_n(0.0, d));
                }
            }
        } else {
            // sequential: trip A next (o + residual -> gate_up)
            if next_n1 != nq || next_m1 != d {
                return Err(bad());
            }
            for r in 0..t {
                p.xin.extend(p.attn[r * nq..(r + 1) * nq].iter().map(|&v| f64::from(v)));
                p.hin.extend_from_slice(&p.h[r * d..(r + 1) * d]);
            }
        }
        wipe(&mut zf);
        Ok(())
    })();
    p.gu = silu_in;
    p.act = act;
    res
}

/// RoPE + KV-cache write + attention of `layer` from `qkv` into `out` (the native float ops' bits).
#[allow(clippy::too_many_arguments)]
fn attend_buf<T: Kv>(cfg: &View<'_>, t: usize, start: usize, layer: usize, qkv: &[f32], kc: &mut [T], vc: &mut [T],
                     cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let (nh, kvh, hd) = (cfg.nh, cfg.kvh, cfg.hd);
    let lsz = cfg.cap * kvh * hd;
    let kl = &mut kc[layer * lsz..(layer + 1) * lsz];
    let vl = &mut vc[layer * lsz..(layer + 1) * lsz];
    let dm = Dims { nh, kvh, hd, scale: cfg.attn_scale };
    let threads = auto_threads(t, start, cfg.attn_threads);
    rope_attend(qkv, cos, sin, kl, vl, t, start, dm, &mut out[..t * nh * hd], threads, cfg.attn_block);
}

/// RoPE + KV-cache write + attention of `layer` from `p.qkv` into `p.act` (the native float ops' bits).
fn attend<T: Kv>(cfg: &View<'_>, p: &mut Pass, layer: usize, kc: &mut [T], vc: &mut [T], cos: &[f32], sin: &[f32]) {
    let t = p.t;
    let (nh, kvh, hd) = (cfg.nh, cfg.kvh, cfg.hd);
    let lsz = cfg.cap * kvh * hd;
    let kl = &mut kc[layer * lsz..(layer + 1) * lsz];
    let vl = &mut vc[layer * lsz..(layer + 1) * lsz];
    let dm = Dims { nh, kvh, hd, scale: cfg.attn_scale };
    let threads = auto_threads(t, p.start, cfg.attn_threads);
    p.act.resize(t * (nh * hd).max(cfg.inter), 0.0);
    let ycols = (nh + 2 * kvh) * hd;
    rope_attend(&p.qkv[..t * ycols], cos, sin, kl, vl, t, p.start, dm, &mut p.act[..t * nh * hd], threads,
                cfg.attn_block);
}

fn f64_vec(a: &Bound<'_, PyArray1<f64>>, name: &str, len: usize) -> PyResult<Vec<f64>> {
    let ro = a.try_readonly().map_err(|e| verr(format!("{name}: {e}")))?;
    let v = ro.as_slice().map_err(|_| verr(format!("{name} must be contiguous")))?.to_vec();
    if v.len() != len {
        return Err(verr(format!("{name} must have {len} entries")));
    }
    Ok(v)
}

fn p61_vec(a: &Bound<'_, PyArray2<i64>>, name: &str, cols: usize) -> PyResult<Vec<u64>> {
    let ro = a.try_readonly().map_err(|e| verr(format!("{name}: {e}")))?;
    if ro.shape()[1] != cols || ro.shape()[0] == 0 {
        return Err(verr(format!("{name} must be (c, {cols})")));
    }
    let s = ro.as_slice().map_err(|_| verr(format!("{name} must be C-contiguous")))?;
    if s.iter().any(|&v| v < 0 || v as u64 >= P61) {
        return Err(verr(format!("{name}: check vectors must be in [0, p)")));
    }
    Ok(s.iter().map(|&v| v as u64).collect())
}

/// The native fused2 decode driver of one model (see the module docs). One pass at a time.
#[pyclass(module = "pgw_fast")]
pub struct Fused2Driver {
    hidden: usize,
    nh: usize,
    kvh: usize,
    hd: usize,
    inter: usize,
    attn_scale: f64,
    eps: f64,
    attn_threads: usize,
    attn_block: usize,
    kv_bf16: bool,
    layers: usize,
    k: u32,
    a_bits: u32,
    c_bits: u32,
    trips: Vec<TripCfg>,
    pass: Pass,
    /// head_fold: the folded head's rows (vocab); 0 = off.
    head_m: usize,
    /// local_qkv0: layer 0's public folded qkv int8 matrix (row-major `(m, n)`).
    local0: Option<Vec<i8>>,
    /// A hybrid program (:meth:`set_program`), one entry per trip.
    prog: Option<Vec<Prog>>,
    stale_exact: bool,
}

impl Fused2Driver {
    /// `(n1, m1, m2)` of trip `idx` (`m2 = 0`: single).
    fn widths(&self, idx: usize) -> (usize, usize, usize) {
        if let Some(pr) = &self.prog {
            let g = &pr[idx];
            return (g.n1, g.m1, g.m2);
        }
        let (h, q, i2) = (self.hidden, (self.nh + 2 * self.kvh) * self.hd, 2 * self.inter);
        if idx == 0 {
            (h, q, 0)
        } else if (idx - 1) % 2 == 0 {
            (self.nh * self.hd, h, i2)
        } else if idx + 1 == 2 * self.layers + 1 {
            (self.inter, h, self.head_m)
        } else {
            (self.inter, h, q)
        }
    }
}

#[pymethods]
impl Fused2Driver {
    /// ``Fused2Driver(hidden, nh, kvh, hd, inter, attn_scale, eps, attn_threads, attn_block, kv_bf16, layers, k, a, c)``.
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(hidden: usize, nh: usize, kvh: usize, hd: usize, inter: usize, attn_scale: f64, eps: f64,
           attn_threads: usize, attn_block: usize, kv_bf16: bool, layers: usize, k: u32, a: u32, c: u32) -> PyResult<Self> {
        if hidden == 0 || nh == 0 || kvh == 0 || nh % kvh != 0 || hd == 0 || hd % 2 != 0 || inter == 0 || layers == 0 {
            return Err(verr("Fused2Driver: bad dimensions"));
        }
        if k % 8 != 0 || !(8..=64).contains(&k) || !(2..=24).contains(&a) || c == 0 || c + 1 >= 61 || c >= k {
            return Err(verr("Fused2Driver: ring must have K a multiple of 8 <= 64, 2 <= A <= 24, C < K, 2^(C+1) < p"));
        }
        Ok(Fused2Driver {
            hidden, nh, kvh, hd, inter, attn_scale, eps, attn_threads, attn_block, kv_bf16, layers, k,
            a_bits: a, c_bits: c,
            trips: (0..2 * layers + 1).map(|_| TripCfg::default()).collect(),
            pass: Pass::default(),
            head_m: 0,
            local0: None,
            prog: None,
            stale_exact: false,
        })
    }

    /// head_fold (opt-in): the last trip is the pair (last down, folded LM head) with ``vocab`` output rows; every
    /// row of a pass gets logits (:meth:`end` hands them back). Configure the head as stage 2 of the last trip.
    fn set_head_fold(&mut self, vocab: usize) -> PyResult<()> {
        if vocab == 0 {
            return Err(verr("vocab must be > 0"));
        }
        self.head_m = vocab;
        Ok(())
    }

    /// local_qkv0 (opt-in): layer 0's public folded qkv matrix ``w8`` (int8 ``(m, n)``); trip 0 is computed here
    /// exactly (no mask, no provider trip).
    fn set_local_qkv0(&mut self, w8: &Bound<'_, PyArray2<i8>>) -> PyResult<()> {
        let (n, m, _) = self.widths(0);
        let ro = w8.try_readonly().map_err(|e| verr(format!("w8: {e}")))?;
        if ro.shape() != [m, n] {
            return Err(verr("w8 must be (qkv, hidden)"));
        }
        let w = ro.as_slice().map_err(|_| verr("w8 must be C-contiguous"))?;
        let mut wt = vec![0i8; m * n]; // transposed (n, m): the layout of the exact local GEMV kernel
        for j in 0..m {
            for (i, &v) in w[j * n..(j + 1) * n].iter().enumerate() {
                wt[i * m + j] = v;
            }
        }
        self.local0 = Some(wt);
        Ok(())
    }

    /// A hybrid program (opt-in; `pgw.engine.fused_parallel.HybridWeights`): per trip ``(n1, m1, m2, kind, layer,
    /// qa, qb, ga, gb, sa, sb, ext, par, next_stale)`` (see `Prog`); replaces fused2's fixed trip layout. Call
    /// before :meth:`set_head_fold` / :meth:`set_local_qkv0` / :meth:`set_linear`. ``stale_exact``: the stale
    /// attention reads and writes the real KV cache (``stale_past = "exact"``), else the stale cache :meth:`run`
    /// takes as ``skc`` / ``svc``.
    #[allow(clippy::type_complexity)]
    fn set_program(&mut self, prog: Vec<Vec<usize>>, stale_exact: bool) -> PyResult<()> {
        if prog.len() < 2 {
            return Err(verr("a hybrid program has at least two trips"));
        }
        let mut out = Vec::with_capacity(prog.len());
        for (i, e) in prog.iter().enumerate() {
            if e.len() != 14 || e[3] > 2 || e[11] > 1 || e[12] > 1 || e[13] > 1 {
                return Err(verr(format!("hybrid program: trip {i} needs 14 entries")));
            }
            let (n1, m1, m2, kind, layer) = (e[0], e[1], e[2], e[3] as u8, e[4]);
            let (qa, qb, ga, gb, sa, sb) = (e[5], e[6], e[7], e[8], e[9], e[10]);
            let (ext, par, ns) = (e[11] == 1, e[12] == 1, e[13] == 1);
            let last = i + 1 == prog.len();
            if n1 == 0 || m1 == 0 || kind > 2 || layer >= self.layers || qa > qb || ga > gb || sa > sb
                || (last != (kind == 2)) || qb.max(gb).max(sb) > if i == 0 { m1 } else { m2 } {
                return Err(verr(format!("hybrid program: bad trip {i}")));
            }
            out.push(Prog { n1, m1, m2, kind, layer, q: (qa, qb), gu: (ga, gb), sq: (sa, sb), ext, par,
                            next_stale: ns });
        }
        self.trips = (0..out.len()).map(|_| TripCfg::default()).collect();
        self.prog = Some(out);
        self.stale_exact = stale_exact;
        Ok(())
    }

    /// Whether the driver runs the folded head / local qkv0.
    #[getter]
    fn head_fold(&self) -> bool {
        self.head_m > 0
    }

    /// Trips per pass (``2L + 1``).
    #[getter]
    fn trips(&self) -> usize {
        self.trips.len()
    }

    /// The public constants of trip ``idx``'s linear ``stage`` (1: the first, 2: the folded second of a pair):
    /// ``scale`` (float64 ``(m,)``), ``bias`` or None, ``grid`` (``scale / hmul``; stage 1) or None, ``hmul``
    /// (int64) or None, ``wnorm``, ``sigma``; and the trip's lane item index.
    #[pyo3(signature = (idx, stage, n, m, scale, bias, grid, hmul, wnorm, sigma, item))]
    #[allow(clippy::too_many_arguments)]
    fn set_linear(&mut self, idx: usize, stage: u8, n: usize, m: usize, scale: &Bound<'_, PyArray1<f64>>,
                  bias: Option<&Bound<'_, PyArray1<f64>>>, grid: Option<&Bound<'_, PyArray1<f64>>>,
                  hmul: Option<&Bound<'_, PyArray1<i64>>>, wnorm: f64, sigma: f64, item: u16) -> PyResult<()> {
        if idx >= self.trips.len() {
            return Err(verr("trip index out of range"));
        }
        let (n1, m1, m2) = self.widths(idx);
        let ok = match stage {
            1 => n == n1 && m == m1,
            2 => m2 > 0 && n == m1 && m == m2,
            _ => false,
        };
        if !ok {
            return Err(verr(format!("trip {idx} stage {stage}: shape ({m}, {n}) does not match the layer")));
        }
        let scale = f64_vec(scale, "scale", m)?;
        let bias = bias.map(|b| f64_vec(b, "bias", m)).transpose()?;
        let grid = match grid {
            Some(g) => f64_vec(g, "grid", m)?,
            None => scale.clone(),
        };
        let hmul = match hmul {
            Some(h) => {
                let ro = h.try_readonly().map_err(|e| verr(format!("hmul: {e}")))?;
                let s = ro.as_slice()?;
                if s.len() != m || s.iter().any(|&v| v < 1) {
                    return Err(verr("hmul must have m entries >= 1"));
                }
                Some(s.iter().map(|&v| v as u64).collect())
            }
            None => None,
        };
        if !(wnorm.is_finite() && wnorm >= 0.0 && sigma.is_finite() && sigma >= 0.0) {
            return Err(verr("wnorm / sigma must be finite and >= 0"));
        }
        let lin = Lin { n, m, scale, bias, grid, hmul, wnorm, sigma };
        let tc = &mut self.trips[idx];
        tc.item = item;
        if stage == 1 {
            tc.l1 = Some(lin);
        } else {
            tc.l2 = Some(lin);
        }
        Ok(())
    }

    /// The secret check vectors of trip ``idx``'s ``stage``: ``u (c, m)`` and ``uw = u hmul W mod p (c, n)``.
    fn set_checks(&mut self, idx: usize, stage: u8, u: &Bound<'_, PyArray2<i64>>, uw: &Bound<'_, PyArray2<i64>>) -> PyResult<()> {
        if idx >= self.trips.len() {
            return Err(verr("trip index out of range"));
        }
        let (n1, m1, m2) = self.widths(idx);
        let (n, m) = match stage {
            1 => (n1, m1),
            2 if m2 > 0 => (m1, m2),
            _ => return Err(verr("bad stage")),
        };
        let (u, uw) = (p61_vec(u, "u", m)?, p61_vec(uw, "uw", n)?);
        if u.len() / m != uw.len() / n {
            return Err(verr("u and uw must have the same number of check vectors"));
        }
        let c = Checks { u, uw };
        if stage == 1 {
            self.trips[idx].c1 = Some(c);
        } else {
            self.trips[idx].c2 = Some(c);
        }
        Ok(())
    }

    /// The outbound-noise monitor's duplicate-row fingerprint parameters of trip ``idx`` (or None).
    #[pyo3(signature = (idx, dup = None))]
    #[allow(clippy::type_complexity)]
    fn set_dup(&mut self, idx: usize,
               dup: Option<(Bound<'_, PyArray1<i64>>, u32, Bound<'_, PyArray1<u64>>, usize, usize, usize)>) -> PyResult<()> {
        if idx >= self.trips.len() {
            return Err(verr("trip index out of range"));
        }
        let n = self.widths(idx).0;
        self.trips[idx].dup = match dup {
            Some((cols, shift, mult, groups, per, limit)) => {
                let cols = cols.try_readonly().map_err(|e| verr(format!("cols: {e}")))?.as_slice()?.to_vec();
                let mult = mult.try_readonly().map_err(|e| verr(format!("mult: {e}")))?.as_slice()?.to_vec();
                if !crate::tripnative::DupIn::valid(&cols, shift, &mult, groups, per, n) {
                    return Err(verr("bad fingerprint parameters"));
                }
                Some(DupCfg { cols, shift, mult, groups, per, limit })
            }
            None => None,
        };
        Ok(())
    }

    /// Start a pass with the embedded rows ``h (t, hidden)`` (float32) at cache position ``start``.
    fn begin(&mut self, h: &Bound<'_, PyArray2<f32>>, start: usize) -> PyResult<()> {
        self.pass.wipe();
        for (i, tc) in self.trips.iter().enumerate() {
            let (_, _, m2) = self.widths(i);
            let last = i + 1 == self.trips.len();
            let need2 = m2 > 0 && (!last || self.head_m > 0);
            let local = i == 0 && self.local0.is_some();
            if tc.l1.is_none() || (tc.c1.is_none() && !local) || (need2 && (tc.l2.is_none() || tc.c2.is_none())) {
                return Err(verr(format!("trip {i} not configured")));
            }
        }
        let hr = h.try_readonly().map_err(|e| verr(format!("h: {e}")))?;
        if hr.shape()[1] != self.hidden || hr.shape()[0] == 0 || hr.shape()[0] > u16::MAX as usize {
            return Err(verr("h must be (t, hidden)"));
        }
        let t = hr.shape()[0];
        let hs = hr.as_slice().map_err(|_| verr("h must be C-contiguous"))?;
        let p = &mut self.pass;
        p.t = t;
        p.start = start;
        p.pos = 0;
        p.h.clear();
        p.h.extend(hs.iter().map(|&v| f64::from(v)));
        p.active = true;
        Ok(())
    }

    /// The next trip's index.
    #[getter]
    fn pos(&self) -> usize {
        self.pass.pos
    }

    /// Run trips from :attr:`pos` up to (not including) ``end``. ``masks``: per trip from :attr:`pos` a tuple
    /// ``(r_x, wr_x, v, wv)`` of int64 ``(t, .)`` arrays (``v``/``wv`` None for a single trip); ``flags`` bit 1:
    /// hand back the trip's ``(x_hat, xq)`` (noise sample); ``rids`` 16 bytes per trip; ``lane``: ``(channel,
    /// ring index, deadline_ms, timeout_s)``. Returns ``(code, info, stats, sampled, recorded)`` (``recorded``: the
    /// payloads of trips with flag bit 2, a test hook).
    #[pyo3(signature = (end, masks, flags, rids, kc, vc, cos, sin, lane, dup_hist = None, skc = None, svc = None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        end: usize,
        masks: &Bound<'py, PyList>,
        flags: &[u8],
        rids: &[u8],
        kc: &Bound<'py, PyAny>,
        vc: &Bound<'py, PyAny>,
        cos: &Bound<'py, PyArray2<f32>>,
        sin: &Bound<'py, PyArray2<f32>>,
        lane: (Bound<'py, TripChannel>, u8, u32, f64),
        dup_hist: Option<Bound<'py, DupHistory>>,
        skc: Option<Bound<'py, PyAny>>,
        svc: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(u8, PyObject, PyObject, PyObject, PyObject)> {
        if !self.pass.active {
            return Err(verr("no pass in progress (begin first)"));
        }
        let t = self.pass.t;
        let hd = self.hd;
        let first = self.pass.pos;
        if end > self.trips.len() || end <= first {
            return Err(verr("end must be after pos and within the pass"));
        }
        let count = end - first;
        if masks.len() < count || flags.len() < count || rids.len() < 16 * count {
            return Err(verr("masks/flags/rids must cover every trip to end"));
        }
        let cr = cos.try_readonly().map_err(|e| verr(format!("cos: {e}")))?;
        let sr = sin.try_readonly().map_err(|e| verr(format!("sin: {e}")))?;
        if cr.shape() != [t, hd] || sr.shape() != [t, hd] {
            return Err(verr("cos/sin must be (t, head_dim)"));
        }
        let cs = cr.as_slice().map_err(|_| verr("cos must be C-contiguous"))?;
        let ss = sr.as_slice().map_err(|_| verr("sin must be C-contiguous"))?;
        // masks (borrowed read-only; Python wipes them after the call)
        type Ro<'a> = numpy::PyReadonlyArray2<'a, i64>;
        #[allow(clippy::type_complexity)]
        let mut held: Vec<(Option<Ro<'py>>, Option<Ro<'py>>, Option<Ro<'py>>, Option<Ro<'py>>)> =
            Vec::with_capacity(count);
        for i in 0..count {
            let idx = first + i;
            let (n1, m1, m2) = self.widths(idx);
            let pair = m2 > 0 && (idx + 1 != self.trips.len() || self.head_m > 0);
            let tup = masks.get_item(i)?;
            let get = |j: usize, cols: usize, name: &str| -> PyResult<Option<Ro<'py>>> {
                let o = tup.get_item(j)?;
                if o.is_none() {
                    return Ok(None);
                }
                let a = o.downcast_into::<PyArray2<i64>>().map_err(|_| verr(format!("{name} must be int64 2-D")))?;
                let ro = a.try_readonly().map_err(|e| verr(format!("{name}: {e}")))?;
                if ro.shape() != [t, cols] || !ro.is_c_contiguous() {
                    return Err(verr(format!("trip {idx}: {name} must be ({t}, {cols}) C-contiguous")));
                }
                Ok(Some(ro))
            };
            if idx == 0 && self.local0.is_some() {
                held.push((None, None, None, None)); // local_qkv0: no masks for trip 0
                continue;
            }
            let r_x = Some(get(0, n1, "r_x")?.ok_or_else(|| verr("r_x missing"))?);
            let wr_x = Some(get(1, m1, "wr_x")?.ok_or_else(|| verr("wr_x missing"))?);
            let (v, wv) = if pair {
                (Some(get(2, m1, "v")?.ok_or_else(|| verr("v missing"))?),
                 Some(get(3, m2, "wv")?.ok_or_else(|| verr("wv missing"))?))
            } else {
                (None, None)
            };
            held.push((r_x, wr_x, v, wv));
        }
        let mask_in: Vec<MaskIn<'_>> = held
            .iter()
            .map(|(a, b, c, d)| -> PyResult<MaskIn<'_>> {
                Ok(MaskIn {
                    r_x: a.as_ref().map(|x| x.as_slice()).transpose()?.unwrap_or(&[]),
                    wr_x: b.as_ref().map(|x| x.as_slice()).transpose()?.unwrap_or(&[]),
                    v: c.as_ref().map(|x| x.as_slice()).transpose()?,
                    wv: d.as_ref().map(|x| x.as_slice()).transpose()?,
                })
            })
            .collect::<PyResult<_>>()?;
        let rid_v: Vec<[u8; 16]> = (0..count).map(|i| rids[16 * i..16 * i + 16].try_into().expect("16")).collect();
        let (ch_b, ring, deadline_ms, to) = &lane;
        if !(to.is_finite() && *to > 0.0 && *to < 1e7) {
            return Err(verr("timeout_s must be a positive number of seconds"));
        }
        let ch = ch_b.get();
        if t > usize::from(ch.max_rows_raw()) {
            return Err(verr("too many rows for the lane channel"));
        }
        let lane_in = LaneIn { ch, ring: *ring, deadline_ms: *deadline_ms, timeout: Duration::from_secs_f64(*to) };
        let hist = dup_hist.as_ref().map(|h| h.get());
        // the KV cache
        let mut kf = None;
        let mut kb = None;
        let mut skf = None;
        let mut skb = None;
        let shape: Vec<usize>;
        if skc.is_some() != svc.is_some() {
            return Err(verr("skc and svc go together"));
        }
        if let (Some(k), Some(v)) = (skc.as_ref(), svc.as_ref()) {
            if self.kv_bf16 {
                let k = k.downcast::<PyArray4<u16>>().map_err(|_| verr("skc must be a uint16 (bf16) 4-D array"))?;
                let v = v.downcast::<PyArray4<u16>>().map_err(|_| verr("svc must be a uint16 (bf16) 4-D array"))?;
                if v.shape() != k.shape() || !k.is_c_contiguous() || !v.is_c_contiguous() {
                    return Err(verr("skc/svc shapes"));
                }
                skb = Some((k.try_readwrite().map_err(|e| verr(format!("skc: {e}")))?,
                            v.try_readwrite().map_err(|e| verr(format!("svc: {e}")))?));
            } else {
                let k = k.downcast::<PyArray4<f32>>().map_err(|_| verr("skc must be a float32 4-D array"))?;
                let v = v.downcast::<PyArray4<f32>>().map_err(|_| verr("svc must be a float32 4-D array"))?;
                if v.shape() != k.shape() || !k.is_c_contiguous() || !v.is_c_contiguous() {
                    return Err(verr("skc/svc shapes"));
                }
                skf = Some((k.try_readwrite().map_err(|e| verr(format!("skc: {e}")))?,
                            v.try_readwrite().map_err(|e| verr(format!("svc: {e}")))?));
            }
        }
        if self.kv_bf16 {
            let k = kc.downcast::<PyArray4<u16>>().map_err(|_| verr("kc must be a uint16 (bf16) 4-D array"))?;
            let v = vc.downcast::<PyArray4<u16>>().map_err(|_| verr("vc must be a uint16 (bf16) 4-D array"))?;
            shape = k.shape().to_vec();
            if v.shape() != shape.as_slice() || !k.is_c_contiguous() || !v.is_c_contiguous() {
                return Err(verr("kc/vc shapes"));
            }
            kb = Some((k.try_readwrite().map_err(|e| verr(format!("kc: {e}")))?,
                       v.try_readwrite().map_err(|e| verr(format!("vc: {e}")))?));
        } else {
            let k = kc.downcast::<PyArray4<f32>>().map_err(|_| verr("kc must be a float32 4-D array"))?;
            let v = vc.downcast::<PyArray4<f32>>().map_err(|_| verr("vc must be a float32 4-D array"))?;
            shape = k.shape().to_vec();
            if v.shape() != shape.as_slice() || !k.is_c_contiguous() || !v.is_c_contiguous() {
                return Err(verr("kc/vc shapes"));
            }
            kf = Some((k.try_readwrite().map_err(|e| verr(format!("kc: {e}")))?,
                       v.try_readwrite().map_err(|e| verr(format!("vc: {e}")))?));
        }
        if shape[0] != self.layers || shape[2] != self.kvh || shape[3] != hd || self.pass.start + t > shape[1] {
            return Err(verr("kc/vc must be (layers, capacity, kvh, head_dim) with room for the pass"));
        }
        let sshape: Option<Vec<usize>> = skf.as_ref().map(|(k, _)| k.shape().to_vec())
            .or_else(|| skb.as_ref().map(|(k, _)| k.shape().to_vec()));
        if let Some(ss) = &sshape {
            if ss != &shape {
                return Err(verr("skc/svc must have kc's shape"));
            }
        }
        let view = View {
            hidden: self.hidden, nh: self.nh, kvh: self.kvh, hd, inter: self.inter, attn_scale: self.attn_scale,
            eps: self.eps, attn_threads: self.attn_threads, attn_block: self.attn_block, layers: self.layers,
            cap: shape[1], k: self.k, a_bits: self.a_bits, c_bits: self.c_bits, trips: &self.trips,
            head_fold: self.head_m > 0, local0: self.local0.as_deref(), prog: self.prog.as_deref(),
            stale_exact: self.stale_exact,
        };
        let pass = &mut self.pass;
        let mut sampled: Vec<(usize, Vec<i64>, Vec<i64>)> = Vec::new();
        let mut recorded: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut stats = Stats::default();
        // the pool's workers stay warm for this call (PGW_POOL_ACTIVE_SPIN_US; timing only)
        let _warm = crate::prepare::pool::Warm::new();
        let outcome = if let Some((k, v)) = kf.as_mut() {
            let (ks, vs) = (k.as_slice_mut()?, v.as_slice_mut()?);
            let skv = match skf.as_mut() {
                Some((a, b)) => Some((a.as_slice_mut()?, b.as_slice_mut()?)),
                None => None,
            };
            py.allow_threads(|| run_loop::<f32>(&view, pass, &mask_in, flags, &rid_v, end, &lane_in, hist, ks, vs, skv,
                                               cs, ss, &mut sampled, &mut recorded, &mut stats))
        } else if let Some((k, v)) = kb.as_mut() {
            let (ks, vs) = (k.as_slice_mut()?, v.as_slice_mut()?);
            let skv = match skb.as_mut() {
                Some((a, b)) => Some((a.as_slice_mut()?, b.as_slice_mut()?)),
                None => None,
            };
            py.allow_threads(|| run_loop::<u16>(&view, pass, &mask_in, flags, &rid_v, end, &lane_in, hist, ks, vs, skv,
                                               cs, ss, &mut sampled, &mut recorded, &mut stats))
        } else {
            unreachable!()
        };
        drop(mask_in);
        drop(held);
        let st = &stats;
        let stats_t = PyTuple::new(py, [st.trips, st.rows, st.bytes_up, st.bytes_down, st.checks, st.remote_ns,
                                        st.local_ns, st.compute_us, st.dup_rows, st.dups])?;
        let samp = PyList::empty(py);
        for (pos, xh, xq) in sampled {
            let n = self.widths(pos).0;
            let a = PyArray1::from_vec(py, xh).reshape([t, n])?;
            let b = PyArray1::from_vec(py, xq).reshape([t, n])?;
            samp.append((pos, a, b))?;
        }
        let rec = PyList::empty(py);
        for (pos, pl) in recorded {
            rec.append((pos, pyo3::types::PyBytes::new(py, &pl)))?;
        }
        let at = self.pass.pos;
        let (code, info): (u8, PyObject) = match outcome {
            Outcome::Done => (DONE, py.None()),
            Outcome::Status(s) => (LANE_STATUS, (at, s).into_pyobject(py)?.into_any().unbind()),
            Outcome::Overflow(msg) => (OVERFLOW, (at, msg).into_pyobject(py)?.into_any().unbind()),
            Outcome::NonFinite => (NONFINITE, at.into_pyobject(py)?.into_any().unbind()),
            Outcome::Duplicate(d) => (DUPLICATE, (at, d).into_pyobject(py)?.into_any().unbind()),
            Outcome::Check { stage, code } => (CHECK_FAILED, (at, stage, code).into_pyobject(py)?.into_any().unbind()),
            Outcome::Lane(name) => (LANE_ERROR, (at, name).into_pyobject(py)?.into_any().unbind()),
        };
        if code != DONE {
            self.pass.wipe();
        }
        Ok((code, info, stats_t.into_any().unbind(), samp.into_any().unbind(), rec.into_any().unbind()))
    }

    /// End the pass: the residual stream as float32 into ``h_out (t, hidden)`` (``st.hs``) and, with head_fold, the
    /// logits into ``logits_out (t, vocab)``; every pass buffer is zeroed.
    #[pyo3(signature = (h_out, logits_out = None))]
    fn end(&mut self, h_out: &Bound<'_, PyArray2<f32>>, logits_out: Option<&Bound<'_, PyArray2<f32>>>) -> PyResult<()> {
        let p = &mut self.pass;
        if !p.active || p.pos != self.trips.len() {
            p.wipe();
            return Err(verr("no finished pass to end"));
        }
        let n = p.t * self.hidden;
        let res = (|| -> PyResult<()> {
            let mut hw = h_out.try_readwrite().map_err(|e| verr(format!("h_out: {e}")))?;
            let hs = hw.as_slice_mut().map_err(|_| verr("h_out must be C-contiguous"))?;
            if hs.len() != n {
                return Err(verr("h_out must be (t, hidden)"));
            }
            for (o, &v) in hs.iter_mut().zip(&p.h[..n]) {
                *o = v as f32;
            }
            if self.head_m > 0 {
                let lo = logits_out.ok_or_else(|| verr("head_fold: logits_out (t, vocab) is required"))?;
                let mut lw = lo.try_readwrite().map_err(|e| verr(format!("logits_out: {e}")))?;
                let ls = lw.as_slice_mut().map_err(|_| verr("logits_out must be C-contiguous"))?;
                if ls.len() != p.t * self.head_m || p.logits.len() != ls.len() {
                    return Err(verr("logits_out must be (t, vocab)"));
                }
                ls.copy_from_slice(&p.logits);
            }
            Ok(())
        })();
        p.wipe();
        res
    }

    /// Abandon the pass (zero its buffers). Idempotent.
    fn abort(&mut self) {
        self.pass.wipe();
    }
}

/// Test hook: numpy's pairwise sum of a float64 vector ([`pairwise_sum`]).
#[pyfunction]
fn f2_pairwise_sum(a: &Bound<'_, PyArray1<f64>>) -> PyResult<f64> {
    let ro = a.try_readonly().map_err(|e| verr(format!("a: {e}")))?;
    Ok(pairwise_sum(ro.as_slice()?))
}

/// Test hook: one row of ``quantize_pair`` (``h``, ``grid`` given) or ``quantize_single`` (``h`` None):
/// ``(s, q, rr)`` or None when no bit count fits.
#[pyfunction]
#[pyo3(signature = (a, h, grid, wnorm1, sigma1, wnorm2, a_bits, c_bits))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn f2_quantize<'py>(py: Python<'py>, a: &Bound<'py, PyArray1<f64>>, h: Option<&Bound<'py, PyArray1<f64>>>,
                    grid: Option<&Bound<'py, PyArray1<f64>>>, wnorm1: f64, sigma1: f64, wnorm2: Option<f64>,
                    a_bits: u32, c_bits: u32)
                    -> PyResult<Option<(f64, Bound<'py, PyArray1<f64>>, Option<Bound<'py, PyArray1<f64>>>)>> {
    let a = a.try_readonly()?.as_slice()?.to_vec();
    let mut q = vec![0f64; a.len()];
    let mut tmp = Vec::new();
    match (h, grid) {
        (Some(h), Some(g)) => {
            let h = h.try_readonly()?.as_slice()?.to_vec();
            let g = g.try_readonly()?.as_slice()?.to_vec();
            let m = h.len();
            let l1 = Lin { n: a.len(), m, scale: g.clone(), bias: None, grid: g, hmul: None, wnorm: wnorm1, sigma: sigma1 };
            let l2 = wnorm2.map(|w| Lin { n: m, m: 0, scale: vec![], bias: None, grid: vec![], hmul: None, wnorm: w, sigma: 0.0 });
            let mut rr = vec![0f64; m];
            Ok(quantize_pair_row(&a, &h, &l1, l2.as_ref(), a_bits, c_bits, &mut q, &mut rr, &mut tmp)
                .map(|s| (s, PyArray1::from_vec(py, q), Some(PyArray1::from_vec(py, rr)))))
        }
        _ => Ok(quantize_single_row(&a, wnorm1, a_bits, c_bits, &mut q, &mut tmp).map(|s| (s, PyArray1::from_vec(py, q), None))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_copies_and_amax_match_baseline_bits() {
        let mut s = 3u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1e3
        };
        for n in [0usize, 1, 7, 8, 9, 127, 128, 129, 1000, 18944] {
            let mut a: Vec<f64> = (0..n).map(|_| rnd()).collect();
            if n > 3 {
                a[1] = -0.0;
                a[2] = 1e-300;
            }
            let base = pairwise_sum_base(&a);
            assert_eq!(pairwise_sum(&a).to_bits(), base.to_bits(), "n={n}");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked above.
                assert_eq!(unsafe { pairwise_sum_avx2(&a) }.to_bits(), base.to_bits(), "n={n}");
            }
            let fold = a.iter().fold(0f64, |m, v| m.max(v.abs()));
            assert_eq!(amax(&a).to_bits(), fold.to_bits(), "n={n}");
            if n > 9 {
                a[5] = f64::NAN; // f64::max skips NaN in any grouping
                let fold = a.iter().fold(0f64, |m, v| m.max(v.abs()));
                assert_eq!(amax(&a).to_bits(), fold.to_bits(), "n={n} NaN");
            }
        }
    }

    #[test]
    fn unmask_into_matches_reference() {
        let mut s = 99u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        for nb in [4usize, 5, 6, 7, 8] {
            let k = 8 * nb as u32;
            for total in [1usize, 2, 3, 9, 100, 1001] {
                let b: Vec<u8> = (0..total * nb).map(|_| (rnd() >> 24) as u8).collect();
                let mask: Vec<i64> = (0..total).map(|i| if i % 7 == 0 { -1 } else { rnd() as i64 }).collect();
                for off in [0usize, 1, total / 2, total - 1] {
                    if off >= total {
                        continue;
                    }
                    let len = total - off;
                    let want: Vec<i64> =
                        (0..len).map(|e| center(unpack_at(&b, nb, off + e).wrapping_sub(mask[off + e] as u64), k)).collect();
                    let mut got = vec![0i64; len];
                    unmask_into(&b, nb, off, &mask[off..], k, &mut got);
                    assert_eq!(got, want, "nb={nb} total={total} off={off}");
                }
            }
        }
    }

    #[test]
    fn local_product_t_matches_row_major_reference() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s >> 11
        };
        // (t, n, m, a_bits): odd widths, column tails, the pool split (n * m >= 2^18), A = 12 / 15 / 20
        for &(t, n, m, a) in &[(1usize, 37usize, 19usize, 12u32), (1, 896, 1152, 12), (3, 1024, 640, 15),
                               (8, 515, 333, 12), (1, 3584, 600, 12), (2, 300, 77, 20)] {
            let w: Vec<i8> = (0..m * n).map(|e| if e % 97 == 0 { -128 } else { (rnd() % 255) as i64 as i8 }).collect();
            let qmax = (1i64 << (a.min(40) - 1)) - 1;
            let xq: Vec<i64> = (0..t * n)
                .map(|e| match e % 53 { 0 => qmax, 1 => -qmax, _ => (rnd() % (2 * qmax as u64 + 1)) as i64 - qmax })
                .collect();
            let mut want = vec![0i64; t * m];
            for r in 0..t {
                assert!(local_product(&w, &xq[r * n..(r + 1) * n], n, m, &mut want[r * m..(r + 1) * m]));
            }
            let mut wt = vec![0i8; m * n];
            for j in 0..m {
                for i in 0..n {
                    wt[i * m + j] = w[j * n + i];
                }
            }
            let (mut x16, mut parts) = (Vec::new(), Vec::new());
            let mut got = vec![7i64; t * m];
            assert!(local_product_t(&wt, &xq, t, n, m, a, &mut got, &mut x16, &mut parts));
            assert_eq!(got, want, "t={t} n={n} m={m} a={a}");
            assert!(x16.iter().all(|&v| v == 0) && parts.iter().all(|&v| v == 0), "scratch wiped");
        }
    }

    #[test]
    fn pairwise_matches_definition_small() {
        let a: Vec<f64> = (0..300).map(|i| (i as f64) * 0.1 + 1e-3).collect();
        let s = pairwise_sum(&a);
        let exact: f64 = a.iter().sum();
        assert!((s - exact).abs() < 1e-9);
        assert_eq!(pairwise_sum(&a[..5]), (((-0.0 + a[0]) + a[1]) + a[2] + a[3]) + a[4]);
    }

    #[test]
    fn center_and_pack() {
        assert_eq!(center((1u64 << 56) - 1, 56), -1);
        assert_eq!(center(5, 56), 5);
        assert_eq!(center(1u64 << 55, 56), -(1i64 << 55));
        let mut out = [0u8; 14];
        pack_into([0x01020304050607u64, (1u64 << 56) - 1].into_iter(), 7, &mut out);
        assert_eq!(unpack_at(&out, 7, 0), 0x01020304050607);
        assert_eq!(unpack_at(&out, 7, 1), (1u64 << 56) - 1);
        // the 8-byte fast paths give the byte-copy reference's bytes and values (high bits dropped)
        for nb in [5usize, 6, 7, 8] {
            let vals: Vec<u64> = (0..37u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (i << 60)).collect();
            let mut fast = vec![0u8; vals.len() * nb];
            pack_into(vals.iter().copied(), nb, &mut fast);
            let mut slow = vec![0u8; vals.len() * nb];
            for (c, v) in slow.chunks_exact_mut(nb).zip(&vals) {
                c.copy_from_slice(&v.to_le_bytes()[..nb]);
            }
            assert_eq!(fast, slow);
            let keep = if nb == 8 { u64::MAX } else { (1u64 << (8 * nb)) - 1 };
            for (i, v) in vals.iter().enumerate() {
                assert_eq!(unpack_at(&fast, nb, i), v & keep);
            }
        }
    }
}
