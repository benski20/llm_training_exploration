//! A core that holds no weights (NDM.md). UNREVIEWED DESIGN, experiment only.
//!
//! Check values and masks of the linears come from a remote weight source (`switch.rs`: `set_lin_source`;
//! the source is `pgw-ndm`, whose client half is re-exported below as `pgw_ndm_*`, so one wasm module serves
//! both), and the LM head is one more remote linear, index `4 * layers`.
//!
//! Nothing here weakens a rule of `lib.rs`: a mask row masks one vector (consumed before anything leaves the
//! module, wiped after use), a reply is used only after the ring check and the range check, any failure
//! poisons the state. What changes is where `u W8` and `W8 r` come from: the source verified them (check slots
//! against a pinned public hint, and a cross-check of the two against each other) before handing them over.
//!
//! The LM head as a masked linear `4L` (`<layers>.lm_head`, vocab x hidden) that the provider computes: the
//! final norm of a row, the capped quantization with the head's public row norm, a single-use mask, and on the
//! reply the ring check, the range check, the unmasking and the same dequantization as the local head
//! (`State::head_of`), so the logits have the same bits.

pub use pgw_ndm::client_abi as source_abi;

use super::float::torch_rms_norm_row;
use super::{quantize_capped, st, Lin, State, ERR_FREIVALDS, ERR_MASKS, ERR_POISONED, ERR_QUANT, ERR_RANGE, ERR_SHAPE};
use pgw_core_rs::freivalds_check;

pub struct HeadRemote {
    pub lin: Lin,
    scale_off: usize,
    pending: bool,
    pend_base: usize,
    sx: f64,
    xhat: Vec<u32>,
}

impl HeadRemote {
    /// `scale_off`: the vocab float32 row scales in the small blob; `wnorm`: the head's largest row norm.
    pub fn new(st: &State, scale_off: usize, wnorm: f64) -> Option<HeadRemote> {
        let (v, h) = (st.cfg.vocab, st.cfg.hidden);
        if scale_off.checked_add(v).map_or(true, |e| e > st.small.len()) || !(wnorm > 0.0) {
            return None;
        }
        Some(HeadRemote { lin: Lin::new(v, h, 0, scale_off, None, wnorm, st.mask_cap, false), scale_off,
                          pending: false, pend_base: 0, sx: 0.0, xhat: Vec::new() })
    }

    pub fn import_masks(&mut self, rows: usize, r: &[u32], wr: &[u32]) -> usize {
        let keep = if self.pending { self.pend_base } else { self.lin.used };
        if r.len() != rows * self.lin.n || wr.len() != rows * self.lin.m || rows > self.lin.room(keep) {
            return 0;
        }
        self.lin.push_rows(rows, r, wr);
        rows
    }

    pub fn import_checks(&mut self, checks: usize, u: &[u32], uw: &[u32]) -> i32 {
        if u.len() != checks * self.lin.m || uw.len() != checks * self.lin.n || self.pending {
            return ERR_SHAPE;
        }
        self.lin.u = u.iter().map(|&v| v as u64).collect();
        self.lin.uw = uw.iter().map(|&v| v as u64).collect();
        0
    }

    /// A pending head row whose pass was given up: its mask row stays used, its `W8 r` is wiped.
    pub fn abort(&mut self) {
        if self.pending {
            let m = self.lin.m;
            let slot = self.pend_base % self.lin.cap;
            self.lin.wr[slot * m..(slot + 1) * m].iter_mut().for_each(|v| *v = 0);
            self.xhat.iter_mut().for_each(|v| *v = 0);
            self.pending = false;
        }
    }

    /// Row `t` of the finished pass: final norm, quantization, mask. The masked bytes are in `st.out`.
    pub fn prepare(&mut self, st: &mut State, t: usize) -> i32 {
        if st.poisoned {
            return ERR_POISONED;
        }
        if !st.in_pass || st.stage != st.lins.len() || t >= st.rows || self.pending {
            return ERR_SHAPE;
        }
        let (h, c) = (st.cfg.hidden, st.cfg.checks);
        if self.lin.u.len() != c * self.lin.m || self.lin.uw.len() != c * h {
            return ERR_SHAPE; // no check values: nothing is sent whose reply could not be checked
        }
        if self.lin.left() < 1 {
            return ERR_MASKS;
        }
        let mut hn = vec![0f32; h];
        torch_rms_norm_row(&st.hs[t * h..(t + 1) * h], &st.small[st.final_norm..st.final_norm + h], st.cfg.eps,
                           st.cfg.torch_vec, &mut hn);
        let mut xq = vec![0i32; h];
        let Some((sx, bits)) = quantize_capped(&hn, st.cfg.a, st.cfg.cap, self.lin.wnorm, &mut xq) else {
            return ERR_QUANT;
        };
        st.stat_bits_hist[bits as usize] += 1;
        if st.feat_rows.len() != st.rows * h {
            st.feat_rows.iter_mut().for_each(|f| *f = 0.0);
            st.feat_rows = vec![0f32; st.rows * h];
        }
        st.feat_rows[t * h..(t + 1) * h].copy_from_slice(&hn);
        let slot = self.lin.used % self.lin.cap;
        let r = &mut self.lin.r[slot * h..(slot + 1) * h];
        self.xhat.clear();
        st.out.clear();
        for i in 0..h {
            let v = (xq[i] as u32).wrapping_add(r[i]);
            r[i] = 0; // the mask row is gone
            self.xhat.push(v);
            st.out.extend_from_slice(&v.to_le_bytes());
        }
        xq.iter_mut().for_each(|v| *v = 0);
        hn.iter_mut().for_each(|v| *v = 0.0);
        self.sx = sx;
        self.pend_base = self.lin.used;
        self.lin.used += 1; // consumed before anything leaves the module
        self.pending = true;
        st.lins.len() as i32
    }

    /// The provider's reply for the pending head row: ring check, unmask, range check, then logits and the
    /// greedy token. `end`: the pass is over (as after `head()`).
    pub fn finish(&mut self, st: &mut State, y: &[u8], end: bool) -> i32 {
        if st.poisoned {
            return ERR_POISONED;
        }
        if !self.pending || !st.in_pass || st.stage != st.lins.len() {
            return ERR_SHAPE;
        }
        let (m, n) = (self.lin.m, self.lin.n);
        if y.len() != m * 4 {
            st.poisoned = true;
            return ERR_SHAPE;
        }
        let x64: Vec<u64> = self.xhat.iter().map(|&v| v as u64).collect();
        let y64: Vec<u64> = y.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64).collect();
        match freivalds_check(&x64, &y64, 1, n, m, &self.lin.u, &self.lin.uw, st.cfg.checks, &st.ring) {
            Ok(v) if v.iter().all(|&b| b) => {}
            _ => {
                st.poisoned = true;
                return ERR_FREIVALDS;
            }
        }
        let bound = ((st.ring.qmax() as u128 * 127 * n as u128).min(1u128 << st.cfg.cap)) as i64;
        let slot = self.pend_base % self.lin.cap;
        let wr = &mut self.lin.wr[slot * m..(slot + 1) * m];
        let scale = &st.small[self.scale_off..self.scale_off + m];
        st.logits.resize(m, 0.0);
        let mut bad = 0u32;
        let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
        for j in 0..m {
            let acc = (y64[j] as u32).wrapping_sub(wr[j]) as i32;
            wr[j] = 0;
            bad |= ((acc as i64).abs() > bound) as u32;
            let lg = ((acc as f64 * self.sx) * scale[j] as f64) as f32; // the expression of `head_of`
            st.logits[j] = lg;
            if lg > best {
                best = lg;
                arg = j;
            }
        }
        self.xhat.iter_mut().for_each(|v| *v = 0);
        self.pending = false;
        if bad != 0 {
            st.logits.iter_mut().for_each(|f| *f = 0.0);
            st.poisoned = true;
            return ERR_RANGE;
        }
        st.stat_rows_checked += 1;
        if end {
            st.stage += 1;
            st.in_pass = false;
        }
        arg as i32
    }
}

impl State {
    /// Check values of a remote linear from the remote weight source: `checks` vectors `u` and `u^T W8`.
    pub fn import_checks(&mut self, li: usize, u: &[u32], uw: &[u32]) -> i32 {
        let c = self.cfg.checks;
        if li >= self.lins.len() || !self.lins[li].remote_src || self.lins[li].local
            || (self.pending && self.stage == li)
            || u.len() != c * self.lins[li].m || uw.len() != c * self.lins[li].n {
            return ERR_SHAPE;
        }
        self.lins[li].u = u.iter().map(|&v| v as u64).collect();
        self.lins[li].uw = uw.iter().map(|&v| v as u64).collect();
        0
    }
}

static mut HEAD: Option<HeadRemote> = None;

#[allow(static_mut_refs)]
fn head() -> Option<&'static mut HeadRemote> {
    // SAFETY: one caller at a time (wasm32 without threads; the native harness is single-threaded). The
    // crate's own tests do not use the global.
    unsafe { HEAD.as_mut() }
}

pub(crate) fn on_abort(_st: &mut State) {
    #[cfg(not(test))]
    if let Some(h) = head() {
        h.abort();
    }
}

pub(crate) unsafe fn head_import_masks(rows: u32, r: *const u32, wr: *const u32) -> u32 {
    let Some(h) = head() else { return 0 };
    let (m, n) = (h.lin.m, h.lin.n);
    h.import_masks(rows as usize, std::slice::from_raw_parts(r, rows as usize * n),
                   std::slice::from_raw_parts(wr, rows as usize * m)) as u32
}

pub(crate) fn head_masks_left() -> u32 {
    head().map_or(0, |h| h.lin.left() as u32)
}

/// # Safety
/// `u` points to `checks * m` u32 and `uw` to `checks * n` u32 of linear `li` (`li == linears`: the head).
#[no_mangle]
pub unsafe extern "C" fn pgw_import_checks(li: u32, u: *const u32, uw: *const u32) -> i32 {
    let s = st();
    let c = s.cfg.checks;
    if li as usize == s.lins.len() {
        let Some(h) = head() else { return ERR_SHAPE };
        let (m, n) = (h.lin.m, h.lin.n);
        return h.import_checks(c, std::slice::from_raw_parts(u, c * m), std::slice::from_raw_parts(uw, c * n));
    }
    if li as usize > s.lins.len() {
        return ERR_SHAPE;
    }
    let (m, n) = (s.lins[li as usize].m, s.lins[li as usize].n);
    s.import_checks(li as usize, std::slice::from_raw_parts(u, c * m), std::slice::from_raw_parts(uw, c * n))
}

#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn pgw_head_remote(scale_off: u32, wnorm: f64) -> i32 {
    match HeadRemote::new(st(), scale_off as usize, wnorm) {
        Some(h) => {
            // SAFETY: single-threaded wasm.
            unsafe { HEAD = Some(h) };
            0
        }
        None => ERR_SHAPE,
    }
}

#[no_mangle]
pub extern "C" fn pgw_head_prepare() -> i32 {
    let s = st();
    let t = s.rows.saturating_sub(1);
    head().map_or(ERR_SHAPE, |h| h.prepare(s, t))
}

#[no_mangle]
pub extern "C" fn pgw_head_prepare_row(t: u32) -> i32 {
    head().map_or(ERR_SHAPE, |h| h.prepare(st(), t as usize))
}

/// # Safety
/// `y` points to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_finish(y: *const u8, len: usize) -> i32 {
    head().map_or(ERR_SHAPE, |h| h.finish(st(), std::slice::from_raw_parts(y, len), true))
}

/// # Safety
/// `y` points to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_finish_row(y: *const u8, len: usize) -> i32 {
    head().map_or(ERR_SHAPE, |h| h.finish(st(), std::slice::from_raw_parts(y, len), false))
}
