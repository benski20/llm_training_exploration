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

pub mod float;
#[cfg(test)]
mod flow_tests;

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
    in_pass: bool,
    mask_cap: usize,
    out: Vec<u8>,
    pub logits: Vec<f32>,
    poisoned: bool,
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

impl State {
    pub fn new(cfg: Cfg, seed: &[u8]) -> State {
        let ring = RingParams::new(32, cfg.a).expect("ring");
        let l = cfg.layers;
        State { ring, seed: SeedExpander::new(seed).expect("seed"), small: Vec::new(), final_norm: 0,
                in_norm: vec![0; l], post_norm: vec![0; l], rope_cos: 0, rope_sin: 0, embed: Vec::new(),
                weights: Vec::new(), lins: Vec::new(), head_w8: Vec::new(), head_scale: Vec::new(),
                head_wnorm: 0.0, kc: Vec::new(), vc: Vec::new(), pos: 0, rows: 0, start: 0, stage: 0,
                hs: Vec::new(), x: Vec::new(), sx: Vec::new(), xhat: Vec::new(), pending: false, pend_base: 0,
                in_pass: false, mask_cap: 64, out: Vec::new(),
                logits: Vec::new(), poisoned: false, stat_rows_checked: 0, stat_bits_hist: [0; 13], cfg }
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
        let cap = self.mask_cap;
        self.lins.push(Lin { m, n, w_off, scale_off, bias_off, wnorm, u: Vec::new(), uw: Vec::new(),
                             r: vec![0u32; cap * n], wr: vec![0u32; cap * m], made: 0, used: 0 });
    }

    pub fn set_embed(&mut self, e: Vec<u16>) {
        self.embed = e;
    }

    pub fn set_weights(&mut self, w: Vec<u8>) {
        self.weights = w;
    }

    /// The int8 LM head (`pgw.modelpack.masked_head.quantize_head`: `quantize_weight_rows` of the tied
    /// embedding table) and its largest row norm.
    pub fn derive_head(&mut self) {
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        self.head_w8 = vec![0i8; v * h];
        self.head_scale = vec![0f32; v];
        let mut nmax = 0u64;
        for j in 0..v {
            let row = &self.embed[j * h..(j + 1) * h];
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
            nmax = nmax.max(ns);
        }
        self.head_wnorm = (nmax as f64).sqrt();
    }

    /// Secret Freivalds vectors `u` (`checks` per linear, uniform in `Z_2^32`) and `u^T W8` (needs the public
    /// weights once; a weight-free client would do this while streaming them).
    pub fn make_checks(&mut self, li: usize) {
        let c = self.cfg.checks;
        let lin = &self.lins[li];
        let (m, n) = (lin.m, lin.n);
        let u = self.seed.ring_uniform(c * m, 32, &[Label::from("web-u"), Label::from(li as i64)]).expect("u");
        let w8: &[u8] = &self.weights[lin.w_off..lin.w_off + m * n];
        // SAFETY: u8 and i8 have the same layout.
        let w8i: &[i8] = unsafe { std::slice::from_raw_parts(w8.as_ptr() as *const i8, w8.len()) };
        let uw = freivalds_precompute(&u, c, w8i, m, n, &self.ring).expect("uw");
        let lin = &mut self.lins[li];
        lin.u = u;
        lin.uw = uw;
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
        let pending_here = self.pending && self.stage == li;
        let keep_from = if pending_here { self.pend_base } else { self.lins[li].used };
        let cap = self.mask_cap;
        let lin = &mut self.lins[li];
        let (m, n) = (lin.m, lin.n);
        // slots of rows `keep_from..made` are live (unused, or awaiting their reply); the rest are free
        let rows = rows.min(cap.saturating_sub(lin.made - keep_from));
        if rows == 0 {
            return 0;
        }
        let mut r64 = self.seed.ring_uniform_rows(n, 32, lin.made as u64, rows, &[Label::from("web-r"), Label::from(li as i64)])
            .expect("r");
        let mut r: Vec<u32> = r64.iter().map(|&v| v as u32).collect();
        r64.iter_mut().for_each(|v| *v = 0);
        let mut wr = vec![0u32; rows * m];
        wr_u32(&self.weights[lin.w_off..lin.w_off + m * n], m, n, &r, rows, &mut wr);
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

    pub fn masks_left(&self) -> usize {
        self.lins.iter().map(|l| l.made - l.used).min().unwrap_or(0)
    }

    /// Unused mask rows of one linear.
    pub fn masks_left_of(&self, li: usize) -> usize {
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
                let slot = (self.pend_base + t) % self.mask_cap;
                lin.wr[slot * m..(slot + 1) * m].iter_mut().for_each(|v| *v = 0);
            }
        }
        self.pending = false;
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
        self.pos = 0;
    }

    pub fn pass_begin(&mut self, ids: &[u32]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let rows = ids.len();
        let h = self.cfg.hidden;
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
            let e = &self.embed[id as usize * h..(id as usize + 1) * h];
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
        let li = self.stage;
        if li >= self.lins.len() {
            return li as i32;
        }
        let rows = self.rows;
        let (a, cap) = (self.cfg.a, self.cfg.cap);
        let lin = &mut self.lins[li];
        let n = lin.n;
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
            let slot = (lin.used + t) % self.mask_cap;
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
                let slot = (self.pend_base + t) % self.mask_cap;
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
        let (h, v) = (self.cfg.hidden, self.cfg.vocab);
        let last = &self.hs[(self.rows - 1) * h..self.rows * h];
        let w = &self.small[self.final_norm..self.final_norm + h];
        let mut hn = vec![0f32; h];
        torch_rms_norm_row(last, w, self.cfg.eps, self.cfg.torch_vec, &mut hn);
        let mut xq = vec![0i32; h];
        let Some((sx, _)) = quantize_capped(&hn, self.cfg.a, self.cfg.cap, self.head_wnorm, &mut xq) else {
            return ERR_QUANT;
        };
        let xq16: Vec<i16> = xq.iter().map(|&q| q as i16).collect();
        self.logits.resize(v, 0.0);
        let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
        for j in 0..v {
            let wrow = &self.head_w8[j * h..(j + 1) * h];
            let mut acc = 0i32;
            for i in 0..h {
                acc += wrow[i] as i32 * xq16[i] as i32;
            }
            let lg = ((acc as f64 * sx) * self.head_scale[j] as f64) as f32;
            self.logits[j] = lg;
            if lg > best {
                best = lg;
                arg = j;
            }
        }
        self.stage += 1;
        self.in_pass = false;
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
fn st() -> &'static mut State {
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
    st().masks_left_of(li as usize) as u32
}

#[no_mangle]
pub extern "C" fn pgw_position() -> u32 {
    st().position() as u32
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
