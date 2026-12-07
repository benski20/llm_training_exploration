//! Feasibility spike: the PGW client for a browser, as one WebAssembly module with a plain C ABI.
//!
//! Everything a client does stays in this module (inside the page): embeddings, norms, RoPE, attention, SiLU,
//! quantization, masking (`x_hat = xq + r mod 2^32`), the Freivalds check and the range check of every reply
//! BEFORE the reply is used, unmasking, the int8 LM head, greedy sampling. The page's JavaScript only moves
//! bytes: it fetches public files, sends `x_hat` over a WebSocket and hands `y_hat` back.
//!
//! Security-relevant arithmetic comes from the audited `pgw-core-rs` (unchanged): `SeedExpander` (HKDF-SHA256 +
//! ChaCha20) derives every mask `r` and check vector `u` from a 32-byte seed the page takes from
//! `crypto.getRandomValues`; `freivalds_precompute` / `freivalds_check` are the ring check. The masks' `W8 r`
//! are computed here from the public int8 weights (the `plain` mask scheme): a stand-in for provider-assisted
//! masks (`pks-v3`), which produce the same values without the weights. The online path does not depend on
//! which scheme made `W8 r`.
//!
//! Rules kept: a mask row is used once (the cursor of a linear advances at the moment its rows mask a vector,
//! before anything is sent; rows are wiped after use; nothing rewinds, not on cancel, not on a new conversation);
//! a reply is used only after both checks pass; after any failed check the state is poisoned and refuses
//! further work.
//!
//! Nothing here is specific to one model size: every dimension comes from `pgw_init` / `pgw_add_linear`.

pub mod draft;
pub mod float;
pub mod local;
pub mod switch;
#[cfg(any(test, feature = "dev-shim"))]
pub mod dev_shim;
#[cfg(test)]
mod flow_tests;
#[cfg(test)]
mod switch_tests;

use float::{attend_row, rms_norm_row, rope_head, silu_mul_row, torch_rms_norm_row, Dims};
use pgw_core_rs::prng::{Label, SeedExpander};
use pgw_core_rs::ring::RingParams;
use pgw_core_rs::{freivalds_check, freivalds_precompute};

pub const ERR_SHAPE: i32 = -3;
pub const ERR_RANGE: i32 = -2;
pub const ERR_FREIVALDS: i32 = -1;
pub const ERR_MASKS: i32 = -4;
pub const ERR_POISONED: i32 = -5;
pub const ERR_QUANT: i32 = -6;

pub struct Lin {
    pub m: usize,
    pub n: usize,
    pub w_off: usize,
    pub scale_off: usize,
    pub bias_off: Option<usize>,
    pub wnorm: f64,
    u: Vec<u64>,
    uw: Vec<u64>,
    // Single-use mask rows. `made` and `used` are absolute row counters that only grow; `made` is also the
    // offset into the seed stream, so a row index is never derived twice. `r` / `wr` are rings of `mask_cap` rows: row `i` lives in slot `i % mask_cap`.
    r: Vec<u32>,
    wr: Vec<u32>,
    made: usize,
    used: usize,
    /// Size of this linear's mask ring in rows (0: none, a linear that started local).
    cap: usize,
    /// This linear's public int8 weights when they were handed over on their own (`switch.rs`: a page that
    /// downloads the model in pieces). Empty: they are in `State::weights` at `w_off`, or not in this module.
    w: Vec<u8>,
    /// The page computes this linear itself (`local.rs`): no mask, no check values, no trip.
    pub(crate) local: bool,
    /// Masks and check values of this linear come from the remote weight source (`switch.rs`), not from
    /// weights held here.
    pub(crate) remote_src: bool,
}

impl Lin {
    pub(crate) fn new(m: usize, n: usize, w_off: usize, scale_off: usize, bias_off: Option<usize>, wnorm: f64,
                      cap: usize, local: bool) -> Lin {
        Lin { m, n, w_off, scale_off, bias_off, wnorm, u: Vec::new(), uw: Vec::new(), r: vec![0u32; cap * n],
              wr: vec![0u32; cap * m], made: 0, used: 0, cap, w: Vec::new(), local, remote_src: false }
    }

    /// Unused rows.
    pub(crate) fn left(&self) -> usize {
        self.made - self.used
    }

    /// Free ring slots when rows `keep_from..made` are live (unused, or awaiting their reply).
    pub(crate) fn room(&self, keep_from: usize) -> usize {
        self.cap.saturating_sub(self.made - keep_from)
    }

    /// Append `rows` verified single-use rows (`r`, `W8 r`); the caller checked the lengths and the room.
    pub(crate) fn push_rows(&mut self, rows: usize, r: &[u32], wr: &[u32]) {
        let (m, n) = (self.m, self.n);
        for t in 0..rows {
            let slot = (self.made + t) % self.cap;
            self.r[slot * n..(slot + 1) * n].copy_from_slice(&r[t * n..(t + 1) * n]);
            self.wr[slot * m..(slot + 1) * m].copy_from_slice(&wr[t * m..(t + 1) * m]);
        }
        self.made += rows;
    }

    /// Wipe and free the mask ring and the check values. The counters only grow: the rows that were left are
    /// counted as used, so no row index can come back.
    pub(crate) fn drop_masks(&mut self) {
        for v in [&mut self.r, &mut self.wr] {
            v.iter_mut().for_each(|x| *x = 0);
            *v = Vec::new();
        }
        for v in [&mut self.u, &mut self.uw] {
            v.iter_mut().for_each(|x| *x = 0);
            *v = Vec::new();
        }
        self.used = self.made;
        self.cap = 0;
    }
}

pub struct Cfg {
    pub layers: usize,
    pub hidden: usize,
    pub inter: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub eps: f64,
    pub a: u32,
    pub cap: u32,
    pub checks: usize,
    pub torch_vec: usize,
}

pub struct State {
    pub cfg: Cfg,
    ring: RingParams,
    seed: SeedExpander,
    small: Vec<f32>,
    final_norm: usize,
    in_norm: Vec<usize>,
    post_norm: Vec<usize>,
    rope_cos: usize,
    rope_sin: usize,
    embed: Vec<u16>,
    weights: Vec<u8>,
    pub lins: Vec<Lin>,
    head_w8: Vec<i8>,
    head_scale: Vec<f32>,
    head_wnorm: f64,
    head_nmax: u64,
    head_rows_done: usize,
    /// The head was handed over as int8 rows (an untied `lm_head`); its scales must be set before `head_end`.
    head_int8: bool,
    head_scale_set: bool,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    pos: usize,
    // pass
    rows: usize,
    start: usize,
    stage: usize,
    hs: Vec<f32>,
    x: Vec<f32>,
    sx: Vec<f64>,
    xhat: Vec<u32>,
    pending: bool,
    pend_base: usize,
    pending_local: bool,
    in_pass: bool,
    mask_cap: usize,
    out: Vec<u8>,
    pub logits: Vec<f32>,
    poisoned: bool,
    /// Bit `k`: the linears of kind `k` (0 qkv, 1 o, 2 gate_up, 3 down) are computed in the page (`local.rs`).
    local: u32,
    /// Draft sources (`draft.rs`): the final-norm features of the rows `head_of` read in the last pass, the
    /// feature the next draft starts from, and the optional draft head. Drafts never decide a token.
    feat_rows: Vec<f32>,
    draft_feat: Vec<f32>,
    draft_head: Option<draft::DraftHead>,
    /// The int8 head is complete in this module (`head_end` succeeded). While it is not, the page asks the
    /// provider's masked head.
    pub(crate) head_ready: bool,
    pub stat_local_rows: u64,
    pub stat_rows_checked: u64,
    pub stat_bits_hist: [u32; 13],
}

fn bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Per-row capped quantization (`pgw.core.ring._quantize_capped`): the most bits `<= A` such that
/// `wnorm * ||xq||_2 * (1 + 1e-9) <= 2^cap`. Returns the bits used, or `None` (non-finite input / no fit).
pub fn quantize_capped(x: &[f32], a: u32, cap: u32, wnorm: f64, xq: &mut [i32]) -> Option<(f64, u32)> {
    let mut amax = 0f64;
    for &v in x {
        if !v.is_finite() {
            return None;
        }
        let f = (v as f64).abs();
        if f > amax {
            amax = f;
        }
    }
    let limit = (1u64 << cap) as f64;
    let mut bits = a;
    while bits > 1 {
        let qmax = ((1u64 << (bits - 1)) - 1) as f64;
        let s = if amax > 0.0 { amax / qmax } else { 1.0 };
        let mut ss = 0f64; // integers below 2^53: every partial sum is exact, the order does not matter
        for (o, &v) in xq.iter_mut().zip(x) {
            let q = (v as f64 / s).round_ties_even().clamp(-qmax, qmax);
            ss += q * q;
            *o = q as i32;
        }
        if ss.sqrt() * wnorm * (1.0 + 1e-9) <= limit {
            return Some((s, bits));
        }
        bits -= 1;
    }
    None
}

/// `W8 r mod 2^32` for `rows` mask rows (the `plain` mask scheme; equals `pgw_core_rs::ringmm_reference`).
pub fn wr_u32(w8: &[u8], m: usize, n: usize, r: &[u32], rows: usize, out: &mut [u32]) {
    for j in 0..m {
        let w = &w8[j * n..(j + 1) * n];
        for t in 0..rows {
            let rt = &r[t * n..(t + 1) * n];
            let mut acc = 0u32;
            for i in 0..n {
                acc = acc.wrapping_add((w[i] as i8 as i32 as u32).wrapping_mul(rt[i]));
            }
            out[t * m + j] = acc;
        }
    }
}

/// `sum_i w[i] * x[i]` in exact int32 arithmetic (|w| <= 127, |x| < 2^11, n < 2^13: no overflow in any order).
#[cfg(target_arch = "wasm32")]
#[inline]
pub fn dot_i8_i16(w: &[i8], x: &[i16]) -> i32 {
    use core::arch::wasm32::*;
    let n = w.len().min(x.len());
    let mut acc = i32x4_splat(0);
    let mut i = 0;
    // SAFETY: every load stays inside the slices (i + 16 <= n); unaligned loads are allowed.
    unsafe {
        while i + 16 <= n {
            let wv = v128_load(w.as_ptr().add(i) as *const v128);
            let x0 = v128_load(x.as_ptr().add(i) as *const v128);
            let x1 = v128_load(x.as_ptr().add(i + 8) as *const v128);
            let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv), x0);
            let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv), x1);
            acc = i32x4_add(acc, i32x4_add(d0, d1));
            i += 16;
        }
    }
    let mut s = i32x4_extract_lane::<0>(acc) + i32x4_extract_lane::<1>(acc) + i32x4_extract_lane::<2>(acc)
        + i32x4_extract_lane::<3>(acc);
    while i < n {
        s += w[i] as i32 * x[i] as i32;
        i += 1;
    }
    s
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub fn dot_i8_i16(w: &[i8], x: &[i16]) -> i32 {
    w.iter().zip(x).map(|(&a, &b)| a as i32 * b as i32).sum()
}

/// A mask maker for a background worker of the page: its own seed (from `crypto.getRandomValues` in that
/// worker), the same derivation as `State::make_masks`, a counter per linear that only grows.
pub struct MaskGen {
    seed: SeedExpander,
    made: Vec<u64>,
}

impl MaskGen {
    pub fn new(seed: &[u8], linears: usize) -> MaskGen {
        MaskGen { seed: SeedExpander::new(seed).expect("seed"), made: vec![0; linears] }
    }

    /// `rows` new mask rows of linear `li` (`m x n` weights `w8`): `r` and `W8 r mod 2^32`.
    pub fn make(&mut self, li: usize, rows: usize, m: usize, n: usize, w8: &[u8], r: &mut [u32], wr: &mut [u32]) -> i32 {
        if li >= self.made.len() || w8.len() != m * n || r.len() != rows * n || wr.len() != rows * m {
            return ERR_SHAPE;
        }
        let mut r64 = self.seed.ring_uniform_rows(n, 32, self.made[li], rows, &[Label::from("web-r"), Label::from(li as i64)])
            .expect("r");
        self.made[li] += rows as u64; // before anything is handed out: a row index is never derived twice
        for (o, &v) in r.iter_mut().zip(r64.iter()) {
            *o = v as u32;
        }
        r64.iter_mut().for_each(|v| *v = 0);
        wr_u32(w8, m, n, r, rows, wr);
        0
    }
}

impl State {
    pub fn new(cfg: Cfg, seed: &[u8]) -> State {
        let ring = RingParams::new(32, cfg.a).expect("ring");
        let l = cfg.layers;
        State { ring, seed: SeedExpander::new(seed).expect("seed"), small: Vec::new(), final_norm: 0,
                in_norm: vec![0; l], post_norm: vec![0; l], rope_cos: 0, rope_sin: 0, embed: Vec::new(),
                weights: Vec::new(), lins: Vec::new(), head_w8: Vec::new(), head_scale: Vec::new(),
                head_wnorm: 0.0, head_nmax: 0, head_rows_done: 0, head_int8: false, head_scale_set: false, kc: Vec::new(), vc: Vec::new(), pos: 0, rows: 0, start: 0, stage: 0,
                hs: Vec::new(), x: Vec::new(), sx: Vec::new(), xhat: Vec::new(), pending: false, pend_base: 0, pending_local: false,
                in_pass: false, mask_cap: 64, out: Vec::new(),
                logits: Vec::new(), poisoned: false, local: 0, feat_rows: Vec::new(), draft_feat: Vec::new(),
                draft_head: None, head_ready: false, stat_local_rows: 0, stat_rows_checked: 0, stat_bits_hist: [0; 13], cfg }
    }

    pub fn set_small(&mut self, small: Vec<f32>, offs: &[u32]) {
        let l = self.cfg.layers;
        self.small = small;
        self.final_norm = offs[0] as usize;
        for i in 0..l {
            self.in_norm[i] = offs[1 + i] as usize;
            self.post_norm[i] = offs[1 + l + i] as usize;
        }
        self.rope_cos = offs[1 + 2 * l] as usize;
        self.rope_sin = offs[2 + 2 * l] as usize;
        let stride = self.cfg.kv_heads * self.cfg.head_dim;
        self.kc = (0..l).map(|_| vec![0f32; self.cfg.max_pos * stride]).collect();
        self.vc = (0..l).map(|_| vec![0f32; self.cfg.max_pos * stride]).collect();
    }

    pub fn add_linear(&mut self, m: usize, n: usize, w_off: usize, scale_off: usize, bias_off: Option<usize>, wnorm: f64) {
        let local = (self.local >> (self.lins.len() % 4)) & 1 == 1;
        let cap = if local { 0 } else { self.mask_cap }; // local: no masks
        self.lins.push(Lin::new(m, n, w_off, scale_off, bias_off, wnorm, cap, local));
    }

    pub fn set_embed(&mut self, e: Vec<u16>) {
        self.embed = e;
    }

    pub fn set_weights(&mut self, w: Vec<u8>) {
        self.weights = w;
    }

    /// The int8 LM head (`pgw.modelpack.masked_head.quantize_head`: `quantize_weight_rows` of the tied
    /// embedding table) and its largest row norm, from the embedding table held in the module.
    /// ONLY for a model whose head is tied to its embeddings (`tie_word_embeddings`); a model with its own
    /// `lm_head` tensor gets the head as int8 rows (`head_rows_i8`, `head_scale_from_small`).
    pub fn derive_head(&mut self) {
        self.head_begin();
        let e = std::mem::take(&mut self.embed);
        self.head_rows(0, &e);
        self.embed = e;
        self.head_end();
    }

    /// The same head built from embedding rows handed over in pieces (a model whose embedding table is not
    /// kept in the module): `head_begin`, `head_rows` for every row once, `head_end`.
    pub fn head_begin(&mut self) {
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        self.head_w8 = vec![0i8; v * h];
        self.head_scale = vec![0f32; v];
        self.head_nmax = 0;
        self.head_rows_done = 0;
        self.head_int8 = false;
        self.head_scale_set = false;
        self.head_ready = false;
    }

    /// Rows `row0..` of the int8 head as exported from the pack (a model whose `lm_head` is not its embedding
    /// table): the engine's own `quantize_head` values. The largest row norm is computed here, not taken on
    /// trust. Every row once, then `head_scale_from_small`, then `head_end`.
    pub fn head_rows_i8(&mut self, row0: usize, w8: &[u8]) -> i32 {
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        let count = w8.len() / h;
        if w8.len() % h != 0 || row0 + count > v || self.head_w8.len() != v * h
            || (self.head_rows_done != 0 && !self.head_int8) {
            return ERR_SHAPE;
        }
        self.head_int8 = true;
        for k in 0..count {
            let mut ns = 0u64;
            for (o, &b) in self.head_w8[(row0 + k) * h..(row0 + k + 1) * h].iter_mut().zip(&w8[k * h..(k + 1) * h]) {
                let q = b as i8;
                ns += (q as i64 * q as i64) as u64;
                *o = q;
            }
            self.head_nmax = self.head_nmax.max(ns);
        }
        self.head_rows_done += count;
        0
    }

    /// The per-row scales of an int8 head handed over with `head_rows_i8`: `vocab` float32 values at `off` of
    /// the small blob (`head_scale` of the manifest's index).
    pub fn head_scale_from_small(&mut self, off: usize) -> i32 {
        let v = self.cfg.vocab;
        if !self.head_int8 || self.head_scale.len() != v || off.checked_add(v).map_or(true, |e| e > self.small.len()) {
            return ERR_SHAPE;
        }
        self.head_scale.copy_from_slice(&self.small[off..off + v]);
        self.head_scale_set = true;
        0
    }

    pub fn head_rows(&mut self, row0: usize, bf: &[u16]) -> i32 {
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        let count = bf.len() / h;
        if bf.len() % h != 0 || row0 + count > v || self.head_w8.len() != v * h || self.head_int8 {
            return ERR_SHAPE;
        }
        for k in 0..count {
            let j = row0 + k;
            let row = &bf[k * h..(k + 1) * h];
            let mut amax = 0f64;
            for &b in row {
                let f = (bf16(b) as f64).abs();
                if f > amax {
                    amax = f;
                }
            }
            let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            self.head_scale[j] = s as f32;
            let mut ns = 0u64;
            for (o, &b) in self.head_w8[j * h..(j + 1) * h].iter_mut().zip(row) {
                let q = (bf16(b) as f64 / s).round_ties_even().clamp(-127.0, 127.0) as i8;
                ns += (q as i64 * q as i64) as u64;
                *o = q;
            }
            self.head_nmax = self.head_nmax.max(ns);
        }
        self.head_rows_done += count;
        0
    }

    pub fn head_end(&mut self) -> i32 {
        if self.head_rows_done != self.cfg.vocab || (self.head_int8 && !self.head_scale_set) {
            return ERR_SHAPE;
        }
        self.head_wnorm = (self.head_nmax as f64).sqrt();
        self.head_ready = true;
        0
    }

    /// Secret Freivalds vectors `u` (`checks` per linear, uniform in `Z_2^32`) and `u^T W8` (needs the public
    /// weights once; a weight-free client would do this while streaming them).
    pub fn make_checks(&mut self, li: usize) {
        if !self.has_w(li) {
            return;
        }
        if !self.lins[li].w.is_empty() {
            let w = std::mem::take(&mut self.lins[li].w);
            self.make_checks_with(li, &w);
            self.lins[li].w = w;
            return;
        }
        let lin = &self.lins[li];
        let (off, len) = (lin.w_off, lin.m * lin.n);
        let w = std::mem::take(&mut self.weights);
        self.make_checks_with(li, &w[off..off + len]);
        self.weights = w;
    }

    /// The same from this linear's weights handed over for the call (a model whose weights are not kept in
    /// the module: each linear is streamed through once).
    pub fn make_checks_with(&mut self, li: usize, w8: &[u8]) -> i32 {
        if self.is_local(li) {
            return 0; // no reply to check
        }
        if self.lins[li].remote_src {
            return ERR_SHAPE; // its check values come from the remote weight source
        }
        let c = self.cfg.checks;
        let lin = &self.lins[li];
        let (m, n) = (lin.m, lin.n);
        if w8.len() != m * n {
            return ERR_SHAPE;
        }
        let u = self.seed.ring_uniform(c * m, 32, &[Label::from("web-u"), Label::from(li as i64)]).expect("u");
        // SAFETY: u8 and i8 have the same layout.
        let w8i: &[i8] = unsafe { std::slice::from_raw_parts(w8.as_ptr() as *const i8, w8.len()) };
        let uw = freivalds_precompute(&u, c, w8i, m, n, &self.ring).expect("uw");
        let lin = &mut self.lins[li];
        lin.u = u;
        lin.uw = uw;
        0
    }

    /// At most this many unused mask rows are kept per linear (bounds memory: `4 * (m + n)` bytes per row).
    /// Call before `add_linear` (ignored once linears exist: the rings are allocated there).
    pub fn set_mask_capacity(&mut self, rows: usize) {
        if self.lins.is_empty() {
            self.mask_cap = rows.max(1);
        }
    }

    /// Up to `rows` more single-use mask rows for linear `li`: `r` from the seed stream at a never-repeated
    /// offset, `W8 r` from the public weights. Used (already wiped) rows are dropped first. Returns the rows made.
    pub fn make_masks(&mut self, li: usize, rows: usize) -> usize {
        if self.is_local(li) || self.lins[li].remote_src || !self.has_w(li) {
            // a local linear (nothing leaves the page), or no weights to make them from: its masks come from
            // `import_masks` (a mask worker of the page, or the remote weight source)
            return 0;
        }
        let pending_here = self.pending && self.stage == li;
        let keep_from = if pending_here { self.pend_base } else { self.lins[li].used };
        let lin = &mut self.lins[li];
        let cap = lin.cap;
        let (m, n) = (lin.m, lin.n);
        // slots of rows `keep_from..made` are live (unused, or awaiting their reply); the rest are free
        let rows = rows.min(lin.room(keep_from));
        if rows == 0 {
            return 0;
        }
        let mut r64 = self.seed.ring_uniform_rows(n, 32, lin.made as u64, rows, &[Label::from("web-r"), Label::from(li as i64)])
            .expect("r");
        let mut r: Vec<u32> = r64.iter().map(|&v| v as u32).collect();
        r64.iter_mut().for_each(|v| *v = 0);
        let mut wr = vec![0u32; rows * m];
        let w8: &[u8] = if lin.w.is_empty() { &self.weights[lin.w_off..lin.w_off + m * n] } else { &lin.w };
        wr_u32(w8, m, n, &r, rows, &mut wr);
        let lin = &mut self.lins[li];
        for t in 0..rows {
            let slot = (lin.made + t) % cap;
            lin.r[slot * n..(slot + 1) * n].copy_from_slice(&r[t * n..(t + 1) * n]);
            lin.wr[slot * m..(slot + 1) * m].copy_from_slice(&wr[t * m..(t + 1) * m]);
        }
        r.iter_mut().for_each(|v| *v = 0);
        wr.iter_mut().for_each(|v| *v = 0);
        lin.made += rows;
        rows
    }

    /// Take `rows` single-use mask rows (`r`, `W8 r`) made by a mask worker of the same page, which derived
    /// them from its own seed (same derivation, `maskgen`). All or nothing; returns the rows taken. The
    /// caller wipes its copies.
    pub fn import_masks(&mut self, li: usize, rows: usize, r: &[u32], wr: &[u32]) -> usize {
        if li >= self.lins.len() || self.is_local(li) {
            return 0;
        }
        let pending_here = self.pending && self.stage == li;
        let keep_from = if pending_here { self.pend_base } else { self.lins[li].used };
        let lin = &mut self.lins[li];
        let (m, n) = (lin.m, lin.n);
        if r.len() != rows * n || wr.len() != rows * m || rows > lin.room(keep_from) {
            return 0;
        }
        lin.push_rows(rows, r, wr);
        rows
    }

    /// Free ring slots of the fullest linear: how many more rows every linear can take.
    pub fn mask_room(&self) -> usize {
        let mut room = self.mask_cap;
        for (li, l) in self.lins.iter().enumerate() {
            if self.is_local(li) {
                continue;
            }
            let keep_from = if self.pending && self.stage == li { self.pend_base } else { l.used };
            room = room.min(l.room(keep_from));
        }
        room
    }

    pub fn masks_left(&self) -> usize {
        (0..self.lins.len()).filter(|&li| !self.is_local(li)).map(|li| self.lins[li].made - self.lins[li].used)
            .min().unwrap_or(usize::MAX)
    }

    /// Unused mask rows of one linear.
    pub fn masks_left_of(&self, li: usize) -> usize {
        if self.is_local(li) {
            return u32::MAX as usize; // a local linear needs none
        }
        self.lins[li].made - self.lins[li].used
    }

    /// Positions of the conversation that are in the key/value cache.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Give up the pass in progress (cancel, lost connection). The rows of the linear whose input was already
    /// masked stay consumed (their `r` was wiped when used, their `W8 r` is wiped here); the cursor never
    /// rewinds, so a retry of the pass uses fresh rows. The cache position is unchanged: the pass can be redone.
    pub fn pass_abort(&mut self) {
        if self.pending {
            let li = self.stage;
            let rows = self.rows;
            let lin = &mut self.lins[li];
            let m = lin.m;
            for t in 0..rows {
                let slot = (self.pend_base + t) % lin.cap;
                lin.wr[slot * m..(slot + 1) * m].iter_mut().for_each(|v| *v = 0);
            }
        }
        #[cfg(any(test, feature = "dev-shim"))]
        dev_shim::on_abort(self);
        if self.in_pass {
            // a pass given up after its last linear has already moved the position: put it back (the rows
            // of an unfinished pass, drafts and filler rows among them, are not part of the conversation)
            self.pos = self.start;
        }
        self.pending = false;
        self.pending_local = false;
        self.in_pass = false;
        self.stage = usize::MAX;
        for v in [&mut self.hs, &mut self.x] {
            v.iter_mut().for_each(|f| *f = 0.0);
            v.clear();
        }
        self.xhat.iter_mut().for_each(|v| *v = 0);
        self.out.iter_mut().for_each(|v| *v = 0);
    }

    /// Forget the conversation: wipe the key/value cache and every intermediate value, position 0. Mask
    /// cursors are not touched (masks are never reused across conversations either).
    pub fn reset_conversation(&mut self) {
        self.pass_abort();
        for c in self.kc.iter_mut().chain(self.vc.iter_mut()) {
            c.iter_mut().for_each(|f| *f = 0.0);
        }
        self.logits.iter_mut().for_each(|f| *f = 0.0);
        for v in [&mut self.feat_rows, &mut self.draft_feat] {
            v.iter_mut().for_each(|f| *f = 0.0);
        }
        self.pos = 0;
    }

    pub fn pass_begin(&mut self, ids: &[u32]) -> i32 {
        self.pass_begin_with(ids, None)
    }

    /// `emb`: the bfloat16 embedding rows of `ids`, in order, when the table is not kept in the module.
    pub fn pass_begin_with(&mut self, ids: &[u32], emb: Option<&[u16]>) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let rows = ids.len();
        let h = self.cfg.hidden;
        let have = match emb {
            Some(e) => e.len() == rows * h,
            None => self.embed.len() == self.cfg.vocab * h,
        };
        if !have {
            return ERR_SHAPE;
        }
        if rows == 0 || self.pos + rows > self.cfg.max_pos || ids.iter().any(|&t| t as usize >= self.cfg.vocab) {
            return ERR_SHAPE;
        }
        if self.masks_left() < rows {
            return ERR_MASKS;
        }
        if self.in_pass {
            self.pass_abort();
        }
        self.in_pass = true;
        self.rows = rows;
        self.start = self.pos;
        self.stage = 0;
        self.hs = vec![0f32; rows * h];
        for (t, &id) in ids.iter().enumerate() {
            let e = match emb {
                Some(e) => &e[t * h..(t + 1) * h],
                None => &self.embed[id as usize * h..(id as usize + 1) * h],
            };
            for (o, &b) in self.hs[t * h..(t + 1) * h].iter_mut().zip(e) {
                *o = bf16(b);
            }
        }
        self.x = vec![0f32; rows * h];
        let w = &self.small[self.in_norm[0]..self.in_norm[0] + h];
        for t in 0..rows {
            rms_norm_row(&self.hs[t * h..(t + 1) * h], w, self.cfg.eps, &mut self.x[t * h..(t + 1) * h]);
        }
        self.pending = false;
        0
    }

    /// Quantize and mask the next linear's input. Returns the linear index (the masked bytes are in `out`), or
    /// `layers * 4` when the pass is finished, or an error.
    pub fn trip_prepare(&mut self) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.pending {
            return ERR_SHAPE;
        }
        if self.pending_local {
            return ERR_SHAPE;
        }
        while self.is_local(self.stage) {
            if !self.has_w(self.stage) {
                // the weights live in the page's local-linear workers: hand out the quantized rows
                return self.local_prepare_ext();
            }
            let rc = self.local_step(); // exact, in the page: no mask, no trip
            if rc != 0 {
                return rc;
            }
        }
        let li = self.stage;
        if li >= self.lins.len() {
            return li as i32;
        }
        let rows = self.rows;
        let (a, cap) = (self.cfg.a, self.cfg.cap);
        let checks = self.cfg.checks;
        let lin = &mut self.lins[li];
        let n = lin.n;
        if lin.u.len() != checks * lin.m || lin.uw.len() != checks * n {
            return ERR_SHAPE; // no check values for this linear: nothing is sent whose reply could not be checked
        }
        if lin.made - lin.used < rows {
            return ERR_MASKS;
        }
        self.sx.clear();
        self.xhat.resize(rows * n, 0);
        let mut xq = vec![0i32; n];
        for t in 0..rows {
            match quantize_capped(&self.x[t * n..(t + 1) * n], a, cap, lin.wnorm, &mut xq) {
                Some((s, bits)) => {
                    self.sx.push(s);
                    self.stat_bits_hist[bits as usize] += 1;
                }
                None => return ERR_QUANT,
            }
            let slot = (lin.used + t) % lin.cap;
            let r = &mut lin.r[slot * n..(slot + 1) * n];
            for i in 0..n {
                self.xhat[t * n + i] = (xq[i] as u32).wrapping_add(r[i]);
                r[i] = 0; // the mask row is gone: it cannot mask a second vector
            }
        }
        xq.iter_mut().for_each(|v| *v = 0);
        self.out.clear();
        self.out.reserve(rows * n * 4);
        for &v in &self.xhat {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
        // The rows are consumed NOW, before anything leaves the module: whatever happens next (reply, error,
        // cancel), these row indices can never mask a second vector.
        let lin = &mut self.lins[li];
        self.pend_base = lin.used;
        lin.used += rows;
        self.pending = true;
        li as i32
    }

    /// Check the provider's reply (Freivalds on the masked product, then the range check on the unmasked one),
    /// and only then use it. Any failure poisons the state.
    pub fn trip_finish(&mut self, y: &[u8]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.pending || !self.in_pass {
            return ERR_SHAPE;
        }
        let li = self.stage;
        let rows = self.rows;
        let (m, n) = (self.lins[li].m, self.lins[li].n);
        if y.len() != rows * m * 4 {
            self.poisoned = true;
            return ERR_SHAPE;
        }
        let yhat: Vec<u32> = y.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // 1. Freivalds over Z_2^32 (pgw-core-rs), every row, every vector
        {
            let lin = &self.lins[li];
            let x64: Vec<u64> = self.xhat.iter().map(|&v| v as u64).collect();
            let y64: Vec<u64> = yhat.iter().map(|&v| v as u64).collect();
            let ok = freivalds_check(&x64, &y64, rows, n, m, &lin.u, &lin.uw, self.cfg.checks, &self.ring);
            match ok {
                Ok(v) if v.iter().all(|&b| b) => {}
                _ => {
                    self.poisoned = true;
                    return ERR_FREIVALDS;
                }
            }
        }
        // 2. unmask, range check (|yq| <= min(qmax * 127 * n, 2^cap)), every element, no early exit
        let bound = ((self.ring.qmax() as u128 * 127 * n as u128).min(1u128 << self.cfg.cap)) as i64;
        let mut yq = vec![0i32; rows * m];
        let mut bad = 0u32;
        {
            let lin = &mut self.lins[li];
            for t in 0..rows {
                let slot = (self.pend_base + t) % lin.cap;
                let wr = &mut lin.wr[slot * m..(slot + 1) * m];
                for j in 0..m {
                    let i = t * m + j;
                    let v = yhat[i].wrapping_sub(wr[j]) as i32; // centered representative in [-2^31, 2^31)
                    wr[j] = 0;
                    bad |= ((v as i64).abs() > bound) as u32;
                    yq[i] = v;
                }
            }
        }
        if bad != 0 {
            self.poisoned = true;
            return ERR_RANGE;
        }
        self.stat_rows_checked += rows as u64;
        self.pending = false;
        // 3. dequantize: ((yq * sx) * sw) + bias in float64, then float32
        let mut yf = vec![0f32; rows * m];
        {
            let lin = &self.lins[li];
            let sw = &self.small[lin.scale_off..lin.scale_off + m];
            let bias = lin.bias_off.map(|o| &self.small[o..o + m]);
            for t in 0..rows {
                let s = self.sx[t];
                for j in 0..m {
                    let mut v = (yq[t * m + j] as f64 * s) * sw[j] as f64;
                    if let Some(b) = bias {
                        v += b[j] as f64;
                    }
                    yf[t * m + j] = v as f32;
                }
            }
        }
        yq.iter_mut().for_each(|v| *v = 0);
        self.advance(li, yf);
        self.stage += 1;
        0
    }

    fn advance(&mut self, li: usize, y: Vec<f32>) {
        let c = &self.cfg;
        let (layer, kind) = (li / 4, li % 4);
        let (rows, h, hd, nh, kvh) = (self.rows, c.hidden, c.head_dim, c.heads, c.kv_heads);
        let eps = c.eps;
        match kind {
            0 => {
                // RoPE on q and k, cache write, attention (attn.rs rope_attend, v1)
                let ycols = (nh + 2 * kvh) * hd;
                let stride = kvh * hd;
                let dm = Dims { nh, kvh, hd, scale: 1.0 / (hd as f64).sqrt() };
                let mut q = vec![0f32; rows * nh * hd];
                let mut kt = vec![0f32; hd];
                let (kl, vl) = (&mut self.kc[layer], &mut self.vc[layer]);
                for t in 0..rows {
                    let p = self.start + t;
                    let yt = &y[t * ycols..(t + 1) * ycols];
                    let cs = &self.small[self.rope_cos + p * hd..self.rope_cos + (p + 1) * hd];
                    let ss = &self.small[self.rope_sin + p * hd..self.rope_sin + (p + 1) * hd];
                    for hh in 0..nh {
                        rope_head(&yt[hh * hd..(hh + 1) * hd], cs, ss, &mut q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd]);
                    }
                    for g in 0..kvh {
                        rope_head(&yt[(nh + g) * hd..(nh + g + 1) * hd], cs, ss, &mut kt);
                        kl[p * stride + g * hd..p * stride + (g + 1) * hd].copy_from_slice(&kt);
                        vl[p * stride + g * hd..p * stride + (g + 1) * hd]
                            .copy_from_slice(&yt[(nh + kvh + g) * hd..(nh + kvh + g + 1) * hd]);
                    }
                }
                let mut out = vec![0f32; rows * nh * hd];
                let (mut s, mut e) = (Vec::new(), Vec::new());
                for t in 0..rows {
                    let len = self.start + t + 1;
                    attend_row(&q[t * nh * hd..(t + 1) * nh * hd], &kl[..len * stride], &vl[..len * stride], len, dm,
                               &mut out[t * nh * hd..(t + 1) * nh * hd], &mut s, &mut e);
                }
                self.x = out;
            }
            1 | 3 => {
                // residual add; then the next norm (post-attention norm, or the next layer's input norm)
                for (hv, &yv) in self.hs.iter_mut().zip(&y) {
                    *hv += yv;
                }
                let norm = if kind == 1 { Some(self.post_norm[layer]) }
                           else if layer + 1 < c.layers { Some(self.in_norm[layer + 1]) } else { None };
                if let Some(off) = norm {
                    let w = &self.small[off..off + h];
                    let mut x = vec![0f32; rows * h];
                    for t in 0..rows {
                        rms_norm_row(&self.hs[t * h..(t + 1) * h], w, eps, &mut x[t * h..(t + 1) * h]);
                    }
                    self.x = x;
                } else {
                    self.x = Vec::new();
                    self.pos += rows;
                }
            }
            _ => {
                let inter = c.inter;
                let mut x = vec![0f32; rows * inter];
                for t in 0..rows {
                    let row = &y[t * 2 * inter..(t + 1) * 2 * inter];
                    silu_mul_row(&row[..inter], &row[inter..], &mut x[t * inter..(t + 1) * inter]);
                }
                self.x = x;
            }
        }
    }

    /// Final norm (torch's formulation) and the exact int8 LM head on the last row; greedy token.
    pub fn head(&mut self) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.stage != self.lins.len() {
            return ERR_SHAPE;
        }
        let tok = self.head_of(self.rows - 1);
        if tok >= 0 {
            self.stage += 1;
            self.in_pass = false;
        }
        tok
    }

    /// The final norm and the int8 head on row `t` of the pass.
    pub(crate) fn head_of(&mut self, t: usize) -> i32 {
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        if !self.head_ready || self.head_w8.len() != v * h {
            return ERR_SHAPE; // the head is not in this module: the page asks the provider's masked head
        }
        let last = &self.hs[t * h..(t + 1) * h];
        let w = &self.small[self.final_norm..self.final_norm + h];
        let mut hn = vec![0f32; h];
        torch_rms_norm_row(last, w, self.cfg.eps, self.cfg.torch_vec, &mut hn);
        let mut xq = vec![0i32; h];
        let Some((sx, _)) = quantize_capped(&hn, self.cfg.a, self.cfg.cap, self.head_wnorm, &mut xq) else {
            return ERR_QUANT;
        };
        let xq16: Vec<i16> = xq.iter().map(|&q| q as i16).collect();
        // what a draft head reads (`draft.rs`); wiped with the conversation
        if self.feat_rows.len() != self.rows * h {
            self.feat_rows.iter_mut().for_each(|f| *f = 0.0);
            self.feat_rows = vec![0f32; self.rows * h];
        }
        self.feat_rows[t * h..(t + 1) * h].copy_from_slice(&hn);
        self.logits.resize(v, 0.0);
        let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
        for j in 0..v {
            let acc = dot_i8_i16(&self.head_w8[j * h..(j + 1) * h], &xq16);
            let lg = ((acc as f64 * sx) * self.head_scale[j] as f64) as f32;
            self.logits[j] = lg;
            if lg > best {
                best = lg;
                arg = j;
            }
        }
        arg as i32
    }

    /// End a pass whose logits are not needed (a prompt fed in several passes): every linear must be done.
    pub fn pass_end(&mut self) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if !self.in_pass || self.stage != self.lins.len() {
            return ERR_SHAPE;
        }
        self.stage += 1;
        self.in_pass = false;
        0
    }

    /// Choose the next token from the logits of the last `head()`: temperature, then top-k (0 = off), then
    /// nucleus (top-p) sampling. `rnd` is 64 fresh random bits from the page (`crypto.getRandomValues`).
    /// `temperature <= 0` is greedy (the arg max, lowest index on ties, as `head()` returns).
    pub fn sample(&self, temperature: f64, top_p: f64, top_k: usize, rnd: u64) -> i32 {
        let lg = &self.logits;
        if lg.is_empty() {
            return ERR_SHAPE;
        }
        let mut order: Vec<u32> = (0..lg.len() as u32).collect();
        let by = |a: &u32, b: &u32| lg[*b as usize].total_cmp(&lg[*a as usize]).then(a.cmp(b));
        if !(temperature > 0.0) {
            return *order.iter().min_by(|a, b| by(a, b)).unwrap() as i32;
        }
        // nothing below the best logit by more than 60 temperatures can matter (e^-60); keeps the sort small
        let top = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        order.retain(|&i| (top - lg[i as usize] as f64) <= 60.0 * temperature);
        order.sort_unstable_by(by);
        if top_k > 0 && order.len() > top_k {
            order.truncate(top_k);
        }
        let p: Vec<f64> = order.iter().map(|&i| float::exp_f64((lg[i as usize] as f64 - top) / temperature)).collect();
        let total: f64 = p.iter().sum();
        let want = if top_p > 0.0 && top_p < 1.0 { top_p * total } else { total };
        let (mut keep, mut mass) = (0usize, 0f64);
        while keep < p.len() {
            mass += p[keep];
            keep += 1;
            if mass >= want {
                break;
            }
        }
        let u = (rnd >> 11) as f64 / (1u64 << 53) as f64 * mass; // uniform in [0, mass)
        let mut acc = 0f64;
        for i in 0..keep {
            acc += p[i];
            if u < acc {
                return order[i] as i32;
            }
        }
        order[keep - 1] as i32
    }
}

// ---------------------------------------------------------------------------------------------------------
// C ABI (one global state; the page is single-threaded)
// ---------------------------------------------------------------------------------------------------------

static mut ST: Option<State> = None;

#[allow(static_mut_refs)]
pub(crate) fn st() -> &'static mut State {
    // SAFETY: wasm32 without threads: one caller at a time.
    unsafe { ST.as_mut().expect("init first") }
}

#[no_mangle]
pub extern "C" fn pgw_alloc(bytes: usize) -> *mut u8 {
    let mut v = Vec::<u64>::with_capacity(bytes.div_ceil(8));
    let p = v.as_mut_ptr() as *mut u8;
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` from `pgw_alloc(bytes)`.
#[no_mangle]
pub unsafe extern "C" fn pgw_free(p: *mut u8, bytes: usize) {
    drop(Vec::from_raw_parts(p as *mut u64, 0, bytes.div_ceil(8)));
}

/// # Safety
/// `seed` points to 32 bytes.
#[no_mangle]
#[allow(clippy::too_many_arguments, static_mut_refs)]
pub unsafe extern "C" fn pgw_init(layers: u32, hidden: u32, inter: u32, heads: u32, kv_heads: u32, head_dim: u32,
                                  vocab: u32, max_pos: u32, eps: f64, a: u32, cap: u32, checks: u32, torch_vec: u32,
                                  seed: *mut u8) {
    let cfg = Cfg { layers: layers as usize, hidden: hidden as usize, inter: inter as usize, heads: heads as usize,
                    kv_heads: kv_heads as usize, head_dim: head_dim as usize, vocab: vocab as usize,
                    max_pos: max_pos as usize, eps, a, cap, checks: checks as usize, torch_vec: torch_vec as usize };
    let s = std::slice::from_raw_parts_mut(seed, 32);
    ST = Some(State::new(cfg, s));
    s.iter_mut().for_each(|b| *b = 0);
}

/// Takes ownership of a `pgw_alloc`ed float32 blob and reads the offsets table (not owned).
/// # Safety
/// Pointers and lengths as described.
#[no_mangle]
pub unsafe extern "C" fn pgw_set_small(p: *mut u8, count: usize, offs: *const u32, noffs: usize) {
    let v = Vec::from_raw_parts(p as *mut f32, count, count);
    st().set_small(v, std::slice::from_raw_parts(offs, noffs));
}

/// # Safety
/// `p` from `pgw_alloc(count * 2)`; ownership moves here.
#[no_mangle]
pub unsafe extern "C" fn pgw_set_embed(p: *mut u8, count: usize) {
    st().set_embed(Vec::from_raw_parts(p as *mut u16, count, count));
}

/// # Safety
/// `p` from `pgw_alloc(bytes)`; ownership moves here.
#[no_mangle]
pub unsafe extern "C" fn pgw_set_weights(p: *mut u8, bytes: usize) {
    st().set_weights(Vec::from_raw_parts(p, bytes, bytes));
}

#[no_mangle]
pub extern "C" fn pgw_add_linear(m: u32, n: u32, w_off: u32, scale_off: u32, bias_off: i32, wnorm: f64) {
    st().add_linear(m as usize, n as usize, w_off as usize, scale_off as usize,
                    if bias_off < 0 { None } else { Some(bias_off as usize) }, wnorm);
}

#[no_mangle]
pub extern "C" fn pgw_derive_head() {
    st().derive_head();
}

#[no_mangle]
pub extern "C" fn pgw_make_checks(li: u32) {
    st().make_checks(li as usize);
}

#[no_mangle]
pub extern "C" fn pgw_make_masks(li: u32, rows: u32) -> u32 {
    st().make_masks(li as usize, rows as usize) as u32
}

#[no_mangle]
pub extern "C" fn pgw_set_mask_capacity(rows: u32) {
    st().set_mask_capacity(rows as usize);
}

#[no_mangle]
pub extern "C" fn pgw_masks_left_of(li: u32) -> u32 {
    #[cfg(any(test, feature = "dev-shim"))]
    if li as usize == st().lins.len() {
        return dev_shim::head_masks_left();
    }
    st().masks_left_of(li as usize) as u32
}

#[no_mangle]
pub extern "C" fn pgw_position() -> u32 {
    st().position() as u32
}

/// # Safety
/// `ids` points to `n` u32, `emb` to `n * hidden` u16 (the embedding rows of `ids`).
#[no_mangle]
pub unsafe extern "C" fn pgw_pass_begin_rows(ids: *const u32, n: usize, emb: *const u16, emb_len: usize) -> i32 {
    st().pass_begin_with(std::slice::from_raw_parts(ids, n), Some(std::slice::from_raw_parts(emb, emb_len)))
}

#[no_mangle]
pub extern "C" fn pgw_head_begin() {
    st().head_begin();
}

/// # Safety
/// `bf` points to `count` u16.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_rows(row0: u32, bf: *const u16, count: usize) -> i32 {
    st().head_rows(row0 as usize, std::slice::from_raw_parts(bf, count))
}

/// # Safety
/// `w` points to `len` bytes: int8 head rows from `row0`.
#[no_mangle]
pub unsafe extern "C" fn pgw_head_rows_i8(row0: u32, w: *const u8, len: usize) -> i32 {
    st().head_rows_i8(row0 as usize, std::slice::from_raw_parts(w, len))
}

#[no_mangle]
pub extern "C" fn pgw_head_scale(small_off: u32) -> i32 {
    st().head_scale_from_small(small_off as usize)
}

#[no_mangle]
pub extern "C" fn pgw_head_end() -> i32 {
    st().head_end()
}

/// # Safety
/// `w` points to `len` bytes: the int8 weights of linear `li`.
#[no_mangle]
pub unsafe extern "C" fn pgw_make_checks_with(li: u32, w: *const u8, len: usize) -> i32 {
    st().make_checks_with(li as usize, std::slice::from_raw_parts(w, len))
}

/// # Safety
/// `r` points to `rows * n` u32 and `wr` to `rows * m` u32 of linear `li`.
#[no_mangle]
pub unsafe extern "C" fn pgw_import_masks(li: u32, rows: u32, r: *const u32, wr: *const u32) -> u32 {
    #[cfg(any(test, feature = "dev-shim"))]
    if li as usize == st().lins.len() {
        return dev_shim::head_import_masks(rows, r, wr);
    }
    let s = st();
    if li as usize >= s.lins.len() {
        return 0;
    }
    let (m, n) = (s.lins[li as usize].m, s.lins[li as usize].n);
    s.import_masks(li as usize, rows as usize, std::slice::from_raw_parts(r, rows as usize * n),
                   std::slice::from_raw_parts(wr, rows as usize * m)) as u32
}

#[no_mangle]
pub extern "C" fn pgw_mask_room() -> u32 {
    st().mask_room() as u32
}

static mut MG: Option<MaskGen> = None;

/// # Safety
/// `seed` points to 32 bytes (wiped here).
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn pgw_maskgen_init(seed: *mut u8, linears: u32) {
    let s = std::slice::from_raw_parts_mut(seed, 32);
    MG = Some(MaskGen::new(s, linears as usize));
    s.iter_mut().for_each(|b| *b = 0);
}

/// # Safety
/// `w` points to `m * n` bytes, `r` to `rows * n` u32, `wr` to `rows * m` u32.
#[no_mangle]
#[allow(static_mut_refs)]
pub unsafe extern "C" fn pgw_maskgen(li: u32, rows: u32, m: u32, n: u32, w: *const u8, r: *mut u32, wr: *mut u32) -> i32 {
    let (rows, m, n) = (rows as usize, m as usize, n as usize);
    MG.as_mut().expect("maskgen init first").make(li as usize, rows, m, n, std::slice::from_raw_parts(w, m * n),
        std::slice::from_raw_parts_mut(r, rows * n), std::slice::from_raw_parts_mut(wr, rows * m))
}

#[no_mangle]
pub extern "C" fn pgw_pass_end() -> i32 {
    st().pass_end()
}

#[no_mangle]
pub extern "C" fn pgw_pass_abort() {
    st().pass_abort();
}

#[no_mangle]
pub extern "C" fn pgw_reset_conversation() {
    st().reset_conversation();
}

/// `rnd_hi:rnd_lo` are 64 random bits from `crypto.getRandomValues`.
#[no_mangle]
pub extern "C" fn pgw_sample(temperature: f64, top_p: f64, top_k: u32, rnd_hi: u32, rnd_lo: u32) -> i32 {
    st().sample(temperature, top_p, top_k as usize, ((rnd_hi as u64) << 32) | rnd_lo as u64)
}

#[no_mangle]
pub extern "C" fn pgw_masks_left() -> u32 {
    st().masks_left() as u32
}

/// # Safety
/// `ids` points to `n` u32.
#[no_mangle]
pub unsafe extern "C" fn pgw_pass_begin(ids: *const u32, n: usize) -> i32 {
    st().pass_begin(std::slice::from_raw_parts(ids, n))
}

#[no_mangle]
pub extern "C" fn pgw_trip_prepare() -> i32 {
    st().trip_prepare()
}

#[no_mangle]
pub extern "C" fn pgw_out_ptr() -> *const u8 {
    st().out.as_ptr()
}

#[no_mangle]
pub extern "C" fn pgw_out_len() -> usize {
    st().out.len()
}

/// # Safety
/// `y` points to `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn pgw_trip_finish(y: *const u8, len: usize) -> i32 {
    st().trip_finish(std::slice::from_raw_parts(y, len))
}

#[no_mangle]
pub extern "C" fn pgw_head() -> i32 {
    st().head()
}

#[no_mangle]
pub extern "C" fn pgw_logits_ptr() -> *const f32 {
    st().logits.as_ptr()
}

#[no_mangle]
pub extern "C" fn pgw_rows_checked() -> u32 {
    st().stat_rows_checked as u32
}

#[no_mangle]
pub extern "C" fn pgw_bits_hist(bits: u32) -> u32 {
    st().stat_bits_hist[bits as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use pgw_core_rs::ringmm::ringmm_reference;

    #[test]
    fn wr_matches_core_reference() {
        let (m, n, rows) = (37, 53, 3);
        let sx = SeedExpander::new(&[7u8; 32]).unwrap();
        let w: Vec<u8> = sx.random_bytes(m * n, &[Label::from("w")]).unwrap();
        let r64 = sx.ring_uniform(rows * n, 32, &[Label::from("r")]).unwrap();
        let r: Vec<u32> = r64.iter().map(|&v| v as u32).collect();
        let mut out = vec![0u32; rows * m];
        wr_u32(&w, m, n, &r, rows, &mut out);
        let w8: Vec<i8> = w.iter().map(|&b| b as i8).collect();
        let reference = ringmm_reference(&r64, rows, n, &w8, m, &RingParams::new(32, 12).unwrap()).unwrap();
        assert!(out.iter().zip(&reference).all(|(&a, &b)| a as u64 == b));
    }
}
