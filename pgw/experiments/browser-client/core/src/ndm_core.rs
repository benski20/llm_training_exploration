//! A core that holds no weights: check values and masks come from a remote weight source (`NDM.md`,
//! `pgw-ndm`), and the LM head is one more remote linear (index `4 * layers`, the service's `masked_head`).
//! UNREVIEWED DESIGN, experiment only.
//!
//! Nothing here weakens a rule of `lib.rs`: a mask row masks one vector (consumed before anything leaves the
//! module, wiped after use), a reply is used only after the ring check and the range check, any failure
//! poisons the state. What changes is where `u W8` and `W8 r` come from: the source verified them (check slots
//! against a pinned public hint, and a cross-check of the two against each other) before handing them over.
//!
//! The client's side of the source is re-exported from `pgw-ndm` (`pgw_ndm_*`), so one wasm module serves both.

use crate::{quantize_capped, st, Lin, State, ERR_FREIVALDS, ERR_MASKS, ERR_POISONED, ERR_QUANT, ERR_RANGE, ERR_SHAPE};
use crate::float::torch_rms_norm_row;
use pgw_core_rs::freivalds_check;

pub use pgw_ndm::client_abi as source_abi;

/// The LM head as a remote linear.
#[derive(Default)]
pub struct RemoteHead {
    pub(crate) lin: Option<Lin>,
    /// The row whose masked input is out and awaits its reply: `(row, activation scale, first mask row)`.
    pending: Option<(usize, f64, usize)>,
    xhat: Vec<u32>,
}

impl RemoteHead {
    /// Give up the head call in flight: its mask row stays consumed, its `W8 r` is wiped.
    pub(crate) fn abort(&mut self, mask_cap: usize) {
        if let (Some((_, _, base)), Some(lin)) = (self.pending.take(), self.lin.as_mut()) {
            let m = lin.m;
            let slot = base % mask_cap;
            lin.wr[slot * m..(slot + 1) * m].iter_mut().for_each(|v| *v = 0);
        }
        self.xhat.iter_mut().for_each(|v| *v = 0);
    }
}

impl State {
    /// Linear `li`, or the remote head for `li == 4 * layers`.
    fn lin_or_head(&mut self, li: usize) -> Option<&mut Lin> {
        if li < self.lins.len() {
            Some(&mut self.lins[li])
        } else if li == self.lins.len() {
            self.rh.lin.as_mut()
        } else {
            None
        }
    }

    /// Check values of linear `li` from the remote source: `checks x m` secret vectors `u` and `u W8 mod 2^32`
    /// (`checks x n`). Replaces `make_checks*` for a core without that linear's weights.
    pub fn import_checks(&mut self, li: usize, u: &[u32], uw: &[u32]) -> i32 {
        let c = self.cfg.checks;
        let Some(lin) = self.lin_or_head(li) else { return ERR_SHAPE };
        if u.len() != c * lin.m || uw.len() != c * lin.n || !lin.u.is_empty() {
            return ERR_SHAPE; // set once: check values are not replaced in a running session
        }
        lin.u = u.iter().map(|&v| v as u64).collect();
        lin.uw = uw.iter().map(|&v| v as u64).collect();
        0
    }

    /// The head becomes the remote linear `4 * layers` (`vocab x hidden`): per-row scales at `scale_off` of the
    /// small blob, largest row norm `wnorm` (both public, from the manifest). After the decoder linears.
    pub fn head_remote(&mut self, scale_off: usize, wnorm: f64) -> i32 {
        let (v, h, l) = (self.cfg.vocab, self.cfg.hidden, self.cfg.layers);
        if self.lins.len() != 4 * l || self.rh.lin.is_some() || !(wnorm > 0.0)
            || scale_off.checked_add(v).map_or(true, |e| e > self.small.len()) {
            return ERR_SHAPE;
        }
        let cap = self.mask_cap;
        self.head_wnorm = wnorm;
        self.rh.lin = Some(Lin { m: v, n: h, w_off: 0, scale_off, bias_off: None, wnorm, u: Vec::new(), uw: Vec::new(),
                                 r: vec![0u32; cap * h], wr: vec![0u32; cap * v], made: 0, used: 0 });
        0
    }

    /// Mask rows of the head from the source (as `import_masks`). All or nothing.
    pub fn head_import_masks(&mut self, rows: usize, r: &[u32], wr: &[u32]) -> usize {
        let cap = self.mask_cap;
        let keep_from = self.rh.pending.map(|p| p.2);
        let Some(lin) = self.rh.lin.as_mut() else { return 0 };
        let (m, n) = (lin.m, lin.n);
        let keep_from = keep_from.unwrap_or(lin.used);
        if r.len() != rows * n || wr.len() != rows * m || rows > cap.saturating_sub(lin.made - keep_from) {
            return 0;
        }
        for t in 0..rows {
            let slot = (lin.made + t) % cap;
            lin.r[slot * n..(slot + 1) * n].copy_from_slice(&r[t * n..(t + 1) * n]);
            lin.wr[slot * m..(slot + 1) * m].copy_from_slice(&wr[t * m..(t + 1) * m]);
        }
        lin.made += rows;
        rows
    }

    pub fn head_masks_left(&self) -> usize {
        self.rh.lin.as_ref().map_or(0, |l| l.made - l.used)
    }

    /// Final norm and quantization of row `t` of the finished pass, masked with one head mask row; the bytes
    /// to send (`hidden` uint32) are in `out`. Returns `4 * layers`.
    pub fn head_prepare_row(&mut self, t: usize) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.stage != self.lins.len() || t >= self.rows || self.rh.pending.is_some() {
            return ERR_SHAPE;
        }
        let (h, a, cap, eps, tv) = (self.cfg.hidden, self.cfg.a, self.cfg.cap, self.cfg.eps, self.cfg.torch_vec);
        let mask_cap = self.mask_cap;
        let wnorm = self.head_wnorm;
        let Some(lin) = self.rh.lin.as_mut() else { return ERR_SHAPE };
        if lin.u.is_empty() {
            return ERR_SHAPE; // no check values: a reply could not be checked
        }
        if lin.made - lin.used < 1 {
            return ERR_MASKS;
        }
        let mut hn = vec![0f32; h];
        torch_rms_norm_row(&self.hs[t * h..(t + 1) * h], &self.small[self.final_norm..self.final_norm + h], eps, tv, &mut hn);
        let mut xq = vec![0i32; h];
        let Some((sx, bits)) = quantize_capped(&hn, a, cap, wnorm, &mut xq) else { return ERR_QUANT };
        self.stat_bits_hist[bits as usize] += 1;
        if self.feat_rows.len() != self.rows * h {
            self.feat_rows.iter_mut().for_each(|f| *f = 0.0);
            self.feat_rows = vec![0f32; self.rows * h];
        }
        self.feat_rows[t * h..(t + 1) * h].copy_from_slice(&hn);
        let slot = lin.used % mask_cap;
        let r = &mut lin.r[slot * h..(slot + 1) * h];
        self.rh.xhat.clear();
        self.out.clear();
        for i in 0..h {
            let v = (xq[i] as u32).wrapping_add(r[i]);
            r[i] = 0; // the mask row is gone
            self.rh.xhat.push(v);
            self.out.extend_from_slice(&v.to_le_bytes());
        }
        xq.iter_mut().for_each(|v| *v = 0);
        hn.iter_mut().for_each(|v| *v = 0.0);
        // consumed now, before anything leaves the module
        self.rh.pending = Some((t, sx, lin.used));
        lin.used += 1;
        self.lins.len() as i32
    }

    /// The provider's head product (`vocab` uint32): ring check, range check, then the logits of that row and
    /// its greedy token. Any failure poisons the state.
    pub fn head_finish_row(&mut self, y: &[u8]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let Some((_t, sx, base)) = self.rh.pending else { return ERR_SHAPE };
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        let mask_cap = self.mask_cap;
        if y.len() != v * 4 {
            self.poisoned = true;
            return ERR_SHAPE;
        }
        let lin = self.rh.lin.as_mut().expect("head");
        let y64: Vec<u64> = y.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).collect();
        let x64: Vec<u64> = self.rh.xhat.iter().map(|&x| x as u64).collect();
        match freivalds_check(&x64, &y64, 1, h, v, &lin.u, &lin.uw, self.cfg.checks, &self.ring) {
            Ok(ok) if ok.iter().all(|&b| b) => {}
            _ => {
                self.poisoned = true;
                return ERR_FREIVALDS;
            }
        }
        let bound = ((self.ring.qmax() as u128 * 127 * h as u128).min(1u128 << self.cfg.cap)) as i64;
        let slot = base % mask_cap;
        let wr = &mut lin.wr[slot * v..(slot + 1) * v];
        let mut acc = vec![0i32; v];
        let mut bad = 0u32;
        for j in 0..v {
            let q = (y64[j] as u32).wrapping_sub(wr[j]) as i32;
            wr[j] = 0;
            bad |= ((q as i64).abs() > bound) as u32;
            acc[j] = q;
        }
        if bad != 0 {
            self.poisoned = true;
            return ERR_RANGE;
        }
        self.stat_rows_checked += 1;
        self.rh.pending = None;
        self.rh.xhat.iter_mut().for_each(|x| *x = 0);
        let scale = &self.small[lin.scale_off..lin.scale_off + v];
        self.logits.resize(v, 0.0);
        let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
        for j in 0..v {
            let lg = ((acc[j] as f64 * sx) * scale[j] as f64) as f32;
            self.logits[j] = lg;
            if lg > best {
                best = lg;
                arg = j;
            }
        }
        acc.iter_mut().for_each(|q| *q = 0);
        arg as i32
    }

    /// `head_finish_row`, then the pass is over (as `head`).
    pub fn head_finish(&mut self, y: &[u8]) -> i32 {
        let tok = self.head_finish_row(y);
        if tok >= 0 {
            self.stage += 1;
            self.in_pass = false;
        }
        tok
    }
}

/// # Safety
/// `u` points to `checks * m` and `uw` to `checks * n` uint32 of linear `li` (`4 * layers`: the remote head).
#[no_mangle]
pub unsafe extern "C" fn pgw_import_checks(li: u32, u: *const u32, uw: *const u32) -> i32 {
    let s = st();
    let c = s.cfg.checks;
    let Some((m, n)) = s.lin_or_head(li as usize).map(|l| (l.m, l.n)) else { return ERR_SHAPE };
    s.import_checks(li as usize, std::slice::from_raw_parts(u, c * m), std::slice::from_raw_parts(uw, c * n))
}

#[no_mangle]
pub extern "C" fn pgw_head_remote(scale_off: u32, wnorm: f64) -> i32 {
    st().head_remote(scale_off as usize, wnorm)
}

#[no_mangle]
pub extern "C" fn pgw_head_prepare() -> i32 {
    let s = st();
    let t = s.rows.saturating_sub(1);
    s.head_prepare_row(t)
}

#[no_mangle]
pub extern "C" fn pgw_head_prepare_row(t: u32) -> i32 {
    st().head_prepare_row(t as usize)
}

/// # Safety
/// `y` points to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_finish(y: *const u8, len: usize) -> i32 {
    st().head_finish(std::slice::from_raw_parts(y, len))
}

/// # Safety
/// `y` points to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_finish_row(y: *const u8, len: usize) -> i32 {
    st().head_finish_row(std::slice::from_raw_parts(y, len))
}
