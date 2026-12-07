//! Fewer round trips: linears the page computes itself, and several rows per pass (SPEED.md).
//!
//! **Local linears** (`pgw_set_local`). The page holds the public int8 weights, so it can compute any linear
//! exactly instead of asking the provider: the same per-row capped quantization, the same integer product
//! `W8 xq` (what the masked path gets after unmasking `y_hat - W8 r`), the same range bound and the same
//! float64 dequantization as `trip_finish`. The result has the same bits, so tokens and logits do not change
//! (the engine's reviewed `local_linears` setting, SPEC 9.4a). A local linear takes no mask, no check vectors
//! and no trip, and the provider never sees its input. `trip_prepare` runs every local linear up to the next
//! remote one, so the page's trip loop does not change.
//!
//! Kinds are the position of a linear in its layer: 0 `qkv`, 1 `o`, 2 `gate_up`, 3 `down`. Bit `k` of the
//! mask makes kind `k` local: `0b0011` = attention (48 trips per pass at 0.5B instead of 96), `0b1011` =
//! attention + down (24 trips; the provider computes `gate_up`).
//!
//! **Rows** (`pgw_head_row`, `pgw_pass_keep`). A pass over `[pending, d1, .., d(R-1)]` gives the model's next
//! token after every row. The page accepts `d1` only if it equals the model's own token after `pending`, and so
//! on, then keeps the accepted rows in the KV cache and drops the rest. Drafts decide how many tokens a pass
//! yields, never which. Every row takes its own mask row, used once, accepted or not.

use super::{quantize_capped, st, State, ERR_POISONED, ERR_QUANT, ERR_RANGE, ERR_SHAPE};

pub const KIND_QKV: u32 = 1;
pub const KIND_O: u32 = 2;
pub const KIND_GATE_UP: u32 = 4;
pub const KIND_DOWN: u32 = 8;

/// One row of `W8 xq`: the exact dot product of an int8 weight row and a quantized activation row.
/// `|xq| < 2^15`; the caller's capped quantization bounds the sum over ANY subset of the columns by
/// `2^cap <= 2^27` (Cauchy-Schwarz: `||w_S|| ||xq_S|| <= wnorm ||xq||`), so no 32-bit lane can wrap, in any
/// summation order. Integer arithmetic: every order gives the same value.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub fn dot_i8_i16(w: &[u8], xq: &[i16]) -> i32 {
    use core::arch::wasm32::*;
    let n = w.len().min(xq.len());
    let mut acc = i32x4_splat(0);
    let mut i = 0;
    // SAFETY: every load reads 16 bytes inside `w[i..i + 16]` / `xq[i..i + 16]` (i + 16 <= n).
    unsafe {
        while i + 16 <= n {
            let wv = v128_load(w.as_ptr().add(i) as *const v128);
            let x0 = v128_load(xq.as_ptr().add(i) as *const v128);
            let x1 = v128_load(xq.as_ptr().add(i + 8) as *const v128);
            acc = i32x4_add(acc, i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv), x0));
            acc = i32x4_add(acc, i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv), x1));
            i += 16;
        }
    }
    let mut s = i32x4_extract_lane::<0>(acc) + i32x4_extract_lane::<1>(acc) + i32x4_extract_lane::<2>(acc)
        + i32x4_extract_lane::<3>(acc);
    while i < n {
        s += (w[i] as i8 as i32) * (xq[i] as i32);
        i += 1;
    }
    s
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
pub fn dot_i8_i16(w: &[u8], xq: &[i16]) -> i32 {
    let mut acc = [0i32; 8];
    let mut wc = w.chunks_exact(8);
    let mut xc = xq.chunks_exact(8);
    for (a, b) in (&mut wc).zip(&mut xc) {
        for k in 0..8 {
            acc[k] += (a[k] as i8 as i32) * (b[k] as i32);
        }
    }
    let mut s: i32 = acc.iter().sum();
    for (&a, &b) in wc.remainder().iter().zip(xc.remainder()) {
        s += (a as i8 as i32) * (b as i32);
    }
    s
}

/// `W8 xq` for one row of activations (`m` weight rows of `n` columns).
pub fn w8_xq(w8: &[u8], m: usize, n: usize, xq: &[i16], out: &mut [i32]) {
    for j in 0..m {
        out[j] = dot_i8_i16(&w8[j * n..(j + 1) * n], &xq[..n]);
    }
}

impl State {
    /// Choose the local kinds. Before the linears are added (so before any mask, check value or pass): the
    /// split is fixed for the session, and a local linear gets no mask ring.
    pub fn set_local(&mut self, mask: u32) -> i32 {
        if mask > 15 || self.pos != 0 || !self.lins.is_empty() {
            return ERR_SHAPE;
        }
        self.local = mask;
        0
    }

    pub fn is_local(&self, li: usize) -> bool {
        li < self.lins.len() && self.lins[li].local
    }

    /// One local linear on the pass's rows: quantize, exact product, range check, dequantize, advance.
    pub(crate) fn local_step(&mut self) -> i32 {
        let li = self.stage;
        let rows = self.rows;
        let (a, cap) = (self.cfg.a, self.cfg.cap);
        let (m, n) = (self.lins[li].m, self.lins[li].n);
        let bound = ((self.ring.qmax() as u128 * 127 * n as u128).min(1u128 << cap)) as i64;
        let mut xq = vec![0i32; n];
        let mut xq16 = vec![0i16; n];
        let mut yq = vec![0i32; m];
        let mut yf = vec![0f32; rows * m];
        let mut bad = 0u32;
        for t in 0..rows {
            let lin = &self.lins[li];
            let s = match quantize_capped(&self.x[t * n..(t + 1) * n], a, cap, lin.wnorm, &mut xq) {
                Some((s, bits)) => {
                    self.stat_bits_hist[bits as usize] += 1;
                    s
                }
                None => return ERR_QUANT,
            };
            for (o, &q) in xq16.iter_mut().zip(&xq) {
                *o = q as i16;
            }
            let w8: &[u8] = if lin.w.is_empty() { &self.weights[lin.w_off..lin.w_off + m * n] } else { &lin.w };
            w8_xq(w8, m, n, &xq16, &mut yq);
            let sw = &self.small[lin.scale_off..lin.scale_off + m];
            let bias = lin.bias_off.map(|o| &self.small[o..o + m]);
            for j in 0..m {
                bad |= ((yq[j] as i64).abs() > bound) as u32;
                // the same expression as trip_finish: ((yq * sx) * sw) + bias in float64, then float32
                let mut v = (yq[j] as f64 * s) * sw[j] as f64;
                if let Some(b) = bias {
                    v += b[j] as f64;
                }
                yf[t * m + j] = v as f32;
            }
        }
        xq.iter_mut().for_each(|v| *v = 0);
        xq16.iter_mut().for_each(|v| *v = 0);
        yq.iter_mut().for_each(|v| *v = 0);
        if bad != 0 {
            // cannot happen with the weights the row norm was computed from: a corrupted weight buffer
            self.poisoned = true;
            return ERR_RANGE;
        }
        self.stat_local_rows += rows as u64;
        self.advance(li, yf);
        self.stage += 1;
        0
    }

    /// A local linear whose weights are not in this module (a large model: they are held, split by output rows,
    /// by the page's local-linear workers). Quantizes the pass's rows and leaves them in `out` as int16; the page
    /// has the workers compute `W8 xq` and returns it with `local_finish_ext`. Nothing leaves the page.
    pub(crate) fn local_prepare_ext(&mut self) -> i32 {
        let li = self.stage;
        let rows = self.rows;
        let (a, cap) = (self.cfg.a, self.cfg.cap);
        let (n, wnorm) = (self.lins[li].n, self.lins[li].wnorm);
        let mut xq = vec![0i32; n];
        self.sx.clear();
        self.out.clear();
        self.out.reserve(rows * n * 2);
        for t in 0..rows {
            match quantize_capped(&self.x[t * n..(t + 1) * n], a, cap, wnorm, &mut xq) {
                Some((s, bits)) => {
                    self.sx.push(s);
                    self.stat_bits_hist[bits as usize] += 1;
                }
                None => return ERR_QUANT,
            }
            for &q in &xq {
                self.out.extend_from_slice(&(q as i16).to_le_bytes());
            }
        }
        xq.iter_mut().for_each(|v| *v = 0);
        self.pending_local = true;
        li as i32
    }

    /// `yq = W8 xq` (int32, `rows x m`) from the local-linear workers: the same range check and the same
    /// dequantization as `local_step` / `trip_finish`, then advance.
    pub fn local_finish_ext(&mut self, yq: &[i32]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.pending_local || !self.in_pass {
            return ERR_SHAPE;
        }
        let li = self.stage;
        let rows = self.rows;
        let (m, n) = (self.lins[li].m, self.lins[li].n);
        if yq.len() != rows * m {
            return ERR_SHAPE;
        }
        let bound = ((self.ring.qmax() as u128 * 127 * n as u128).min(1u128 << self.cfg.cap)) as i64;
        let mut yf = vec![0f32; rows * m];
        let mut bad = 0u32;
        {
            let lin = &self.lins[li];
            let sw = &self.small[lin.scale_off..lin.scale_off + m];
            let bias = lin.bias_off.map(|o| &self.small[o..o + m]);
            for t in 0..rows {
                let s = self.sx[t];
                for j in 0..m {
                    let q = yq[t * m + j];
                    bad |= ((q as i64).abs() > bound) as u32;
                    // the same expression as trip_finish: ((yq * sx) * sw) + bias in float64, then float32
                    let mut v = (q as f64 * s) * sw[j] as f64;
                    if let Some(b) = bias {
                        v += b[j] as f64;
                    }
                    yf[t * m + j] = v as f32;
                }
            }
        }
        self.out.iter_mut().for_each(|v| *v = 0);
        self.pending_local = false;
        if bad != 0 {
            self.poisoned = true;
            return ERR_RANGE;
        }
        self.stat_local_rows += rows as u64;
        self.advance(li, yf);
        self.stage += 1;
        0
    }

    /// The model's greedy token after row `t` of the finished pass (the final norm and the exact int8 head on
    /// that row; `logits` then holds that row's logits).
    pub fn head_row(&mut self, t: usize) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.stage != self.lins.len() || t >= self.rows {
            return ERR_SHAPE;
        }
        self.head_of(t)
    }

    /// Keep the first `n` rows of the finished pass in the KV cache and drop the others (drafts the model did
    /// not confirm; `n = 0` drops a dummy pass), and end the pass. The dropped rows' cache entries are
    /// overwritten by the next pass; their mask rows stay used.
    pub fn pass_keep(&mut self, n: usize) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.stage != self.lins.len() || n > self.rows || self.pos != self.start + self.rows {
            return ERR_SHAPE;
        }
        self.pos = self.start + n;
        self.rows = n;
        self.stage += 1; // the pass is over, as after `head` / `pass_end`
        self.in_pass = false;
        0
    }
}

#[no_mangle]
pub extern "C" fn pgw_set_local(mask: u32) -> i32 {
    st().set_local(mask)
}

/// 1 when `pgw_trip_prepare` returned a local linear for the page's local-linear workers (int16 rows in `out`).
#[no_mangle]
pub extern "C" fn pgw_pending_local() -> u32 {
    st().pending_local as u32
}

/// # Safety
/// `yq` points to `len` int32.
#[no_mangle]
pub unsafe extern "C" fn pgw_local_finish(yq: *const i32, len: usize) -> i32 {
    st().local_finish_ext(std::slice::from_raw_parts(yq, len))
}

/// For a local-linear worker: `out[t * m + j] = sum_i W8[j, i] * xq[t, i]` for `rows` rows (`w` holds `m` rows
/// of `n` int8; the worker may hold only a range of a linear's output rows). No state.
/// # Safety
/// `w` points to `m * n` bytes, `xq` to `rows * n` int16, `out` to `rows * m` int32.
#[no_mangle]
pub unsafe extern "C" fn pgw_w8_xq(w: *const u8, m: usize, n: usize, xq: *const i16, rows: usize, out: *mut i32) {
    let w = std::slice::from_raw_parts(w, m * n);
    let xq = std::slice::from_raw_parts(xq, rows * n);
    let out = std::slice::from_raw_parts_mut(out, rows * m);
    for t in 0..rows {
        w8_xq(w, m, n, &xq[t * n..(t + 1) * n], &mut out[t * m..(t + 1) * m]);
    }
}

#[no_mangle]
pub extern "C" fn pgw_head_row(t: u32) -> i32 {
    st().head_row(t as usize)
}

#[no_mangle]
pub extern "C" fn pgw_pass_keep(n: u32) -> i32 {
    st().pass_keep(n as usize)
}

#[no_mangle]
pub extern "C" fn pgw_local_rows() -> u32 {
    st().stat_local_rows as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wr_u32;
    use pgw_core_rs::prng::{Label, SeedExpander};

    /// The local product equals what the masked path yields: `(W8 (xq + r) - W8 r) mod 2^32`, centered.
    #[test]
    fn local_product_equals_unmasked_remote_product() {
        let (m, n) = (41, 67);
        let sx = SeedExpander::new(&[9u8; 32]).unwrap();
        let w: Vec<u8> = sx.random_bytes(m * n, &[Label::from("w")]).unwrap();
        let r: Vec<u32> = sx.ring_uniform(n, 32, &[Label::from("r")]).unwrap().iter().map(|&v| v as u32).collect();
        let xb = sx.random_bytes(2 * n, &[Label::from("x")]).unwrap();
        let xq: Vec<i16> = (0..n).map(|i| (i16::from_le_bytes([xb[2 * i], xb[2 * i + 1]]) % 2048) as i16).collect();
        let xhat: Vec<u32> = xq.iter().zip(&r).map(|(&q, &rr)| (q as i32 as u32).wrapping_add(rr)).collect();
        let (mut y_hat, mut wr) = (vec![0u32; m], vec![0u32; m]);
        wr_u32(&w, m, n, &xhat, 1, &mut y_hat); // what the provider computes
        wr_u32(&w, m, n, &r, 1, &mut wr);
        let mut local = vec![0i32; m];
        w8_xq(&w, m, n, &xq, &mut local);
        for j in 0..m {
            assert_eq!(y_hat[j].wrapping_sub(wr[j]) as i32, local[j]);
        }
    }
}
