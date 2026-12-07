//! The pinned float formulation of a decoder layer (`float_ops = "native"`), copied from
//! `rust/pgw-fast/src/layer.rs` and `attn.rs` (the v1 reference kernels: `exp_f64`, `sum_sq`, `rms_norm_row`,
//! `silu_mul_row`, `dot32`, `attend_row_ref`, `rope_head`). Fixed order of IEEE-754 operations, no FMA, no libm:
//! WebAssembly's f32 / f64 arithmetic is IEEE-754 with round-to-nearest-even and never contracts, so these give
//! the same bits in a browser as on any native CPU. Only `sqrt` (correctly rounded in both) is used from the
//! platform.
//!
//! `torch_rms_norm_row` emulates torch's `rms_norm` of the FINAL norm (which the native client leaves to torch,
//! `pgw.engine.model.rms_norm`): torch's float32 sum order depends on the vector width of the build that the
//! CPU selects, so that one step is a per-CPU reference on the native side too (see the README).

const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
const LOG2E: f64 = std::f64::consts::LOG2_E;

#[inline(always)]
pub fn exp_f64(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    let xc = if x < -745.0 { -745.0 } else if x > 709.0 { 709.0 } else { x };
    let t = xc * LOG2E + MAGIC;
    let k = t - MAGIC;
    let r = (xc - k * LN2_HI) - k * LN2_LO;
    let mut p = 1.0 / 479_001_600.0;
    p = p * r + 1.0 / 39_916_800.0;
    p = p * r + 1.0 / 3_628_800.0;
    p = p * r + 1.0 / 362_880.0;
    p = p * r + 1.0 / 40_320.0;
    p = p * r + 1.0 / 5_040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    let k1 = (k * 0.5 + MAGIC) - MAGIC;
    let k2 = k - k1;
    let f1 = f64::from_bits((k1 + (MAGIC + 1023.0)).to_bits() << 52);
    let f2 = f64::from_bits((k2 + (MAGIC + 1023.0)).to_bits() << 52);
    (p * f1) * f2
}

#[inline(always)]
pub fn sum_sq(x: &[f32]) -> f64 {
    let mut a = [0f64; 8];
    let mut ch = x.chunks_exact(8);
    for c in &mut ch {
        for i in 0..8 {
            let v = c[i] as f64;
            a[i] += v * v;
        }
    }
    for (i, &v) in ch.remainder().iter().enumerate() {
        let v = v as f64;
        a[i] += v * v;
    }
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

pub fn rms_norm_row(x: &[f32], w: &[f32], eps: f64, out: &mut [f32]) {
    let n = x.len();
    let r = (1.0 / (sum_sq(x) / n as f64 + eps).sqrt()) as f32;
    for i in 0..n {
        out[i] = w[i] * (x[i] * r);
    }
}

pub fn silu_mul_row(g: &[f32], u: &[f32], out: &mut [f32]) {
    for i in 0..g.len() {
        let gv = g[i] as f64;
        let s = (gv / (1.0 + exp_f64(-gv))) as f32;
        out[i] = s * u[i];
    }
}

#[inline(always)]
fn dot32(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0f32; 16];
    let n = a.len().min(b.len());
    let n16 = n / 16 * 16;
    for (ca, cb) in a[..n16].chunks_exact(16).zip(b[..n16].chunks_exact(16)) {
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

#[derive(Clone, Copy)]
pub struct Dims {
    pub nh: usize,
    pub kvh: usize,
    pub hd: usize,
    pub scale: f64,
}

/// `attend_row_ref` of attn.rs (v1): one query row over cache positions `0..len`.
pub fn attend_row(q: &[f32], k: &[f32], v: &[f32], len: usize, dm: Dims, out: &mut [f32], s: &mut Vec<f64>,
                  e: &mut Vec<f32>) {
    let Dims { nh, kvh, hd, scale } = dm;
    let groups = nh / kvh;
    let stride = kvh * hd;
    s.resize(len, 0.0);
    e.resize(len, 0.0);
    let mut acc = vec![0f32; hd];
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
            let mut d = 0f64;
            for j in 0..len {
                e[j] = exp_f64(s[j] - m) as f32;
            }
            for &x in e.iter() {
                d += x as f64;
            }
            acc.iter_mut().for_each(|a| *a = 0.0);
            for j in 0..len {
                let vj = &v[j * stride + g * hd..j * stride + (g + 1) * hd];
                let ej = e[j];
                for (a, &vd) in acc.iter_mut().zip(vj) {
                    *a += ej * vd;
                }
            }
            for dd in 0..hd {
                out[hq * hd + dd] = (acc[dd] as f64 / d) as f32;
            }
        }
    }
}

#[inline]
pub fn rope_head(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let h = x.len() / 2;
    for d in 0..h {
        out[d] = x[d] * cos[d] + x[d + h] * -sin[d];
    }
    for d in h..2 * h {
        out[d] = x[d] * cos[d] + x[d - h] * sin[d];
    }
}

/// torch's float32 `sum` of a contiguous row (`aten/src/ATen/native/cpu/SumKernel.cpp`, `cascade_sum` ->
/// `vectorized_inner_sum`): vectors of `vec` lanes summed by four interleaved vector accumulators with cascade
/// levels; then one scalar accumulator takes the elements after the last whole vector, then the lanes, in
/// order. Checked against torch 2.15 (8 lanes, also on a CPU with AVX-512) for lengths 8 to 18944, with and
/// without a remainder (`tools/check_final_norm.py`).
fn torch_sum_f32(x: &[f32], vec: usize) -> f32 {
    fn multi_row<const N: usize>(get: &dyn Fn(usize, usize) -> f32, size: usize) -> [f32; N] {
        let ceil_log2 = |v: usize| -> usize { if v <= 1 { 0 } else { (usize::BITS - (v - 1).leading_zeros()) as usize } };
        let level_power = (ceil_log2(size) / 4).max(4);
        let level_step = 1usize << level_power;
        let level_mask = level_step - 1;
        let mut acc = [[0f32; N]; 4];
        let mut i = 0;
        while i + level_step <= size {
            for _ in 0..level_step {
                for k in 0..N {
                    acc[0][k] += get(i, k);
                }
                i += 1;
            }
            for j in 1..4 {
                for k in 0..N {
                    acc[j][k] += acc[j - 1][k];
                    acc[j - 1][k] = 0.0;
                }
                if (i & (level_mask << (j * level_power))) != 0 {
                    break;
                }
            }
        }
        while i < size {
            for k in 0..N {
                acc[0][k] += get(i, k);
            }
            i += 1;
        }
        for j in 1..4 {
            for k in 0..N {
                acc[0][k] += acc[j][k];
            }
        }
        acc[0]
    }
    let nvec = x.len() / vec;
    // row_sum over vectors: 4 interleaved vector accumulators, per lane
    let mut lanes = vec![0f32; vec];
    let ilp = nvec / 4;
    for l in 0..vec {
        let get = |i: usize, k: usize| x[(i * 4 + k) * vec + l];
        let mut p = multi_row::<4>(&get, ilp);
        for i in ilp * 4..nvec {
            p[0] += x[i * vec + l];
        }
        lanes[l] = ((p[0] + p[1]) + p[2]) + p[3];
    }
    // the scalar accumulator: the elements after the last whole vector first, then the lanes in order
    let mut total = 0f32;
    for &v in &x[nvec * vec..] {
        total += v;
    }
    for &l in &lanes {
        total += l;
    }
    total
}

/// `weight * (x * rsqrt(mean(x^2) + eps))` as torch computes it on one float32 row (`vec`: the float32 lanes
/// of torch's sum kernel, 8 in the builds measured).
pub fn torch_rms_norm_row(x: &[f32], w: &[f32], eps: f64, vec: usize, out: &mut [f32]) {
    let sq: Vec<f32> = x.iter().map(|&v| v * v).collect();
    let var = torch_sum_f32(&sq, vec) / x.len() as f32;
    let r = 1.0f32 / (var + eps as f32).sqrt();
    for i in 0..x.len() {
        out[i] = w[i] * (x[i] * r);
    }
}
