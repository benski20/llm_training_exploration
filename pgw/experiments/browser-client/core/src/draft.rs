//! Draft sources for several rows per pass (SPEED.md, "Several tokens per pass").
//!
//! A pass over `[pending, d1, .., d(R-1)]` returns the model's own next token after every row (`local.rs`:
//! `pgw_head_row`, `pgw_pass_keep`). This file only proposes `d1 .. d(R-1)`. A draft never decides a token: the
//! page keeps a drafted row only when the draft equals the token the model itself produced for the row before
//! it. A wrong draft costs speed, nothing else. Nothing here is sent anywhere, and nothing here is cryptography.
//!
//! Two sources, merged per position as the native engine's `LayeredDrafter` does on a chain
//! (`pgw/src/pgw/engine/spec_engine.py`):
//!
//! * **Prompt lookup** (nothing to download): the token that followed the latest earlier occurrence of the
//!   longest suffix of the conversation (1 to 8 tokens). `LookupIndex` there, the same fixed work: every call
//!   reads the whole fixed window, no early exit.
//! * **The draft head** (one public file of a few MB, `tools/export_assets.py`): the native
//!   `FeatureHeadDrafter` (`pgw/src/pgw/engine/generate.py`), int8 kernel. From the model's final-norm feature
//!   `f` of the row that produced the pending token `x`:
//!   `z = W_in [f ; E[x]] + b_in;  z += W_2 silu(W_1 z + b_1) + b_2;  f' = W_out z;  logits_V = U z`,
//!   then again from `f'` and its own pick. `E` is the model's embedding table, `V` a reduced vocabulary.
//!
//! Each source's score becomes an estimated acceptance through the engine's public calibration table; the more
//! likely candidate fills the row. The work of a call is fixed by `k` and the mode: `k` head steps and `k`
//! lookup passes whatever the text (a position without a candidate is evaluated on a filler token).

use super::{bf16, local::dot_i8_i16, st, State, ERR_SHAPE};

/// `pgw.engine.spec_engine.DEFAULT_CALIBRATION` (public constants, measured on public prompts).
const CAL_HEAD: [f32; 10] = [0.04, 0.11, 0.22, 0.27, 0.41, 0.41, 0.46, 0.61, 0.71, 0.90];
const CAL_LOOKUP: [f32; 8] = [0.20, 0.45, 0.70, 0.82, 0.86, 0.90, 0.94, 0.98];

/// The lookup reads this many of the most recent tokens, always (the engine's `LOOKUP_WINDOW`).
pub const LOOKUP_WINDOW: usize = 4096;
const LOOKUP_MAX_N: u8 = 8;

pub const MODE_LOOKUP: u32 = 1;
pub const MODE_HEAD: u32 = 2;

const MAGIC: &[u8; 8] = b"PGWDH1\0\0";

/// One int8 matrix with a float scale per output row.
struct Mat {
    m: usize,
    n: usize,
    w: Vec<u8>,
    scale: Vec<f32>,
}

impl Mat {
    /// `out = dequant(W8 quant(x))`: per-row absmax quantization to 12 bits, an exact integer product
    /// (`127 * 2047 * n < 2^31` for `n <= 8192`), float dequantization. False on a non-finite input.
    fn mul(&self, x: &[f32], out: &mut [f32]) -> bool {
        let mut amax = 0f32;
        let mut finite = true;
        for &v in x {
            finite &= v.is_finite();
            amax = amax.max(v.abs());
        }
        if !finite {
            return false;
        }
        let s = if amax > 0.0 { amax / 2047.0 } else { 1.0 };
        let xq: Vec<i16> = x.iter().map(|&v| (v / s).round().clamp(-2047.0, 2047.0) as i16).collect();
        for j in 0..self.m {
            let acc = dot_i8_i16(&self.w[j * self.n..(j + 1) * self.n], &xq);
            out[j] = (acc as f32 * s) * self.scale[j];
        }
        true
    }
}

/// The draft head of one model (public weights; format written by `tools/export_assets.py`).
pub struct DraftHead {
    hidden: usize,
    d: usize,
    d1: usize,
    vocab: Vec<u32>,
    in_f: Vec<f32>,
    in_e: Vec<f32>,
    b_in: Vec<f32>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    w_in_f: Mat,
    w_in_e: Mat,
    w1: Mat,
    w2: Mat,
    w_out: Mat,
    u: Mat,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(n)?;
        let s = self.b.get(self.at..end)?;
        self.at = end;
        Some(s)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
    }

    fn u32s(&mut self, n: usize) -> Option<Vec<u32>> {
        Some(self.take(n.checked_mul(4)?)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(self.u32s(n)?.into_iter().map(f32::from_bits).collect())
    }

    fn mat(&mut self, m: usize, n: usize, scale: Vec<f32>) -> Option<Mat> {
        let w = self.take(m.checked_mul(n)?)?.to_vec();
        Some(Mat { m, n, w, scale })
    }
}

impl DraftHead {
    /// Parse the file: `PGWDH1`, the sizes `hidden, d, d1, V`, then `vocab` (u32), the float32 arrays
    /// `in_scale_f, in_scale_e, b_in, b1, b2` and the row scales of `w_in_f, w_in_e, w1, w2, w_out, u`, then the
    /// six int8 matrices in that order. `None` unless the sizes fit `hidden` / `vocab_size` and the length is
    /// exact.
    pub fn parse(blob: &[u8], hidden: usize, vocab_size: usize) -> Option<DraftHead> {
        let mut r = Reader { b: blob, at: 0 };
        if r.take(8)? != MAGIC {
            return None;
        }
        let (h, d, d1, v) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
        if h != hidden || d == 0 || d1 == 0 || v == 0 || h > 8192 || d > 8192 || d1 > 8192 || v > vocab_size {
            return None;
        }
        let vocab = r.u32s(v)?;
        if vocab.iter().any(|&t| t as usize >= vocab_size) {
            return None;
        }
        let (in_f, in_e) = (r.f32s(h)?, r.f32s(h)?);
        let (b_in, b1, b2) = (r.f32s(d)?, r.f32s(d1)?, r.f32s(d)?);
        let (s_in_f, s_in_e, s_w1, s_w2, s_out, s_u) = (r.f32s(d)?, r.f32s(d)?, r.f32s(d1)?, r.f32s(d)?, r.f32s(h)?, r.f32s(v)?);
        let w_in_f = r.mat(d, h, s_in_f)?;
        let w_in_e = r.mat(d, h, s_in_e)?;
        let w1 = r.mat(d1, d, s_w1)?;
        let w2 = r.mat(d, d1, s_w2)?;
        let w_out = r.mat(h, d, s_out)?;
        let u = r.mat(v, d, s_u)?;
        if r.at != blob.len() {
            return None;
        }
        Some(DraftHead { hidden: h, d, d1, vocab, in_f, in_e, b_in, b1, b2, w_in_f, w_in_e, w1, w2, w_out, u })
    }

    /// One head step from feature `f` and the embedding row `e` (bfloat16) of the node's token: the head's most
    /// likely next token with its softmax probability, and the predicted feature after it (in `f`). `None` on
    /// a non-finite feature.
    fn step(&self, f: &mut [f32], e: &[u16]) -> Option<(u32, f32)> {
        let (h, d, d1) = (self.hidden, self.d, self.d1);
        let fs: Vec<f32> = f.iter().zip(&self.in_f).map(|(&a, &b)| a * b).collect();
        let es: Vec<f32> = e.iter().zip(&self.in_e).map(|(&a, &b)| bf16(a) * b).collect();
        let (mut za, mut zb) = (vec![0f32; d], vec![0f32; d]);
        let mut ok = self.w_in_f.mul(&fs, &mut za);
        ok &= self.w_in_e.mul(&es, &mut zb);
        let mut z: Vec<f32> = (0..d).map(|i| za[i] + zb[i] + self.b_in[i]).collect();
        let mut hid = vec![0f32; d1];
        ok &= self.w1.mul(&z, &mut hid);
        for (v, &b) in hid.iter_mut().zip(&self.b1) {
            let x = *v + b;
            *v = x / (1.0 + (-x).exp()); // silu
        }
        ok &= self.w2.mul(&hid, &mut za);
        for i in 0..d {
            z[i] += za[i] + self.b2[i];
        }
        let mut fp = vec![0f32; h];
        ok &= self.w_out.mul(&z, &mut fp);
        let mut lv = vec![0f32; self.vocab.len()];
        ok &= self.u.mul(&z, &mut lv);
        let (mut best, mut arg) = (f32::NEG_INFINITY, 0usize);
        for (j, &v) in lv.iter().enumerate() {
            if v > best {
                best = v;
                arg = j;
            }
        }
        let mut total = 0f32;
        for &v in &lv {
            total += (v - best).exp();
        }
        f.copy_from_slice(&fp);
        if !ok || !(total >= 1.0) {
            return None;
        }
        Some((self.vocab[arg], 1.0 / total))
    }
}

/// Longest-suffix lookup over a fixed window (`pgw.engine.spec_engine.LookupIndex`). `m[e]` is the length
/// (capped) of the longest common suffix of `window[..e]` and the context; the candidate is `window[e]` at the
/// longest match, the latest one on ties.
pub struct Lookup {
    arr: Vec<i32>,
    m: Vec<u8>,
}

impl Lookup {
    pub fn root(ctx: &[u32]) -> Lookup {
        let w = LOOKUP_WINDOW;
        let tail = &ctx[ctx.len().saturating_sub(w)..];
        let mut arr = vec![-1i32; w]; // real tokens right-aligned; -1 never equals a token
        for (o, &t) in arr[w - tail.len()..].iter_mut().zip(tail) {
            *o = t as i32;
        }
        let mut m = vec![0u8; w];
        let mut run = vec![1u8; w];
        for j in 0..LOOKUP_MAX_N as usize {
            // every length, every position, always
            let t = arr[w - 1 - j];
            for e in 0..w {
                let prev = if e > j { arr[e - 1 - j] } else { -2 };
                run[e] &= ((prev == t) & (t >= 0)) as u8;
                m[e] += run[e];
            }
        }
        Lookup { arr, m }
    }

    /// The match lengths of the context extended by `tok` (one pass over the window).
    pub fn child(&mut self, tok: i32) {
        let w = self.arr.len();
        for e in (1..w).rev() {
            let hit = (self.arr[e - 1] == tok) as u8;
            self.m[e] = hit * (self.m[e - 1] + 1).min(LOOKUP_MAX_N);
        }
        self.m[0] = 0;
    }

    /// `(match length, token)` of the candidate; `(0, -1)` without one.
    pub fn best(&self) -> (u8, i32) {
        let (mut bn, mut be) = (0u8, 0usize);
        for (e, &n) in self.m.iter().enumerate() {
            let better = n >= bn; // the latest position among the longest matches
            bn = if better { n } else { bn };
            be = if better { e } else { be };
        }
        let tok = self.arr[be];
        if bn >= 1 && tok >= 0 {
            (bn, tok)
        } else {
            (0, -1)
        }
    }
}

impl State {
    /// Load the draft head (optional). The page has verified the file against the manifest's SHA-256.
    pub fn draft_load(&mut self, blob: &[u8]) -> i32 {
        match DraftHead::parse(blob, self.cfg.hidden, self.cfg.vocab) {
            Some(head) => {
                self.draft_head = Some(head);
                0
            }
            None => ERR_SHAPE,
        }
    }

    /// The feature of row `t` of the last pass (read by `head` / `head_row`) becomes the feature the next draft
    /// starts from: call it for the row that produced the newest token of the conversation, before
    /// `pass_keep`.
    pub fn draft_take(&mut self, t: usize) -> i32 {
        let h = self.cfg.hidden;
        if (t + 1) * h > self.feat_rows.len() {
            return ERR_SHAPE;
        }
        self.draft_feat.clear();
        self.draft_feat.extend_from_slice(&self.feat_rows[t * h..(t + 1) * h]);
        0
    }

    /// `k` draft tokens after `ctx` (the conversation's tokens; the last one is the pending token), `-1` from
    /// the first position without a candidate. `mode`: `MODE_LOOKUP | MODE_HEAD` (the head is used when it is
    /// loaded, the embedding table is in the module and a feature was taken).
    pub fn draft(&mut self, ctx: &[u32], k: usize, mode: u32, out: &mut [i32]) -> usize {
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab);
        let head = if mode & MODE_HEAD != 0 && self.embed.len() == vocab * h && self.draft_feat.len() == h {
            self.draft_head.as_ref()
        } else {
            None
        };
        let use_lookup = mode & MODE_LOOKUP != 0;
        let mut look = Lookup::root(if use_lookup { ctx } else { &[] });
        let mut f = self.draft_feat.clone();
        let mut x = ctx.last().copied().unwrap_or(0) as usize % vocab;
        let mut alive = !ctx.is_empty();
        let mut made = 0usize;
        for s in 0..k {
            if s > 0 {
                look.child(if alive { x as i32 } else { -3 });
            }
            let (ln, ltok) = look.best();
            let hc = head.and_then(|hd| hd.step(&mut f, &self.embed[x * h..(x + 1) * h]));
            let mut pick: i32 = -1;
            let mut p = 0f32;
            if use_lookup && ln > 0 && (ltok as usize) < vocab {
                pick = ltok;
                p = CAL_LOOKUP[ln.min(LOOKUP_MAX_N) as usize - 1];
            }
            if let Some((htok, hp)) = hc {
                let hq = CAL_HEAD[((hp * 10.0) as usize).min(9)];
                if htok as i32 == pick {
                    p = 1.0 - (1.0 - p) * (1.0 - hq);
                } else if hq > p {
                    pick = htok as i32;
                    p = hq;
                }
            }
            if alive && pick >= 0 && p > 0.0 {
                out[s] = pick;
                x = pick as usize;
                made += 1;
            } else {
                out[s] = -1;
                alive = false; // the remaining positions are evaluated on a filler token: the same work
                x = 0;
            }
        }
        f.iter_mut().for_each(|v| *v = 0.0);
        made
    }
}

/// # Safety
/// `p` points to `len` bytes (not owned).
#[no_mangle]
pub unsafe extern "C" fn pgw_draft_load(p: *const u8, len: usize) -> i32 {
    st().draft_load(std::slice::from_raw_parts(p, len))
}

#[no_mangle]
pub extern "C" fn pgw_draft_take(row: u32) -> i32 {
    st().draft_take(row as usize)
}

/// # Safety
/// `ctx` points to `n` u32, `out` to `k` i32. Returns the number of drafts (the rest of `out` is -1).
#[no_mangle]
pub unsafe extern "C" fn pgw_draft(ctx: *const u32, n: usize, k: u32, mode: u32, out: *mut i32) -> u32 {
    st().draft(std::slice::from_raw_parts(ctx, n), k as usize, mode, std::slice::from_raw_parts_mut(out, k as usize)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference form: the longest suffix of `ctx` (1..=8 tokens) that occurs earlier, latest occurrence.
    fn naive(ctx: &[u32]) -> (u8, i32) {
        let (mut bn, mut tok) = (0usize, -1i32);
        for e in 0..ctx.len() {
            let mut n = 0;
            while n < 8 && n < e && ctx[e - 1 - n] == ctx[ctx.len() - 1 - n] {
                n += 1;
            }
            if n >= 1 && n >= bn {
                bn = n;
                tok = ctx[e] as i32;
            }
        }
        (bn as u8, tok)
    }

    #[test]
    fn lookup_matches_the_reference_form() {
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) % 5
        };
        for len in [0usize, 1, 2, 7, 40, 200] {
            let ctx: Vec<u32> = (0..len).map(|_| next()).collect();
            let mut look = Lookup::root(&ctx);
            assert_eq!(look.best(), naive(&ctx), "root, len {len}");
            // extend by two tokens: the candidates must be those of the longer context, searched in the old one
            let mut longer = ctx.clone();
            for _ in 0..2 {
                let t = next();
                longer.push(t);
                look.child(t as i32);
                let (mut bn, mut tok) = (0usize, -1i32);
                for e in 0..ctx.len() {
                    let mut n = 0;
                    while n < 8 && n < e && n < longer.len() && ctx[e - 1 - n] == longer[longer.len() - 1 - n] {
                        n += 1;
                    }
                    if n >= 1 && n >= bn {
                        bn = n;
                        tok = ctx[e] as i32;
                    }
                }
                assert_eq!(look.best(), (bn as u8, tok), "child, len {len}");
            }
        }
    }

    #[test]
    fn a_repeated_sentence_is_drafted_by_lookup() {
        let ctx = [5u32, 6, 7, 8, 9, 10, 5, 6, 7];
        let mut look = Lookup::root(&ctx);
        assert_eq!(look.best(), (3, 8));
        look.child(8);
        assert_eq!(look.best(), (4, 9));
    }

    #[test]
    fn a_malformed_head_file_is_refused() {
        assert!(DraftHead::parse(b"PGWDH1\0\0", 16, 20).is_none());
        let mut blob = Vec::from(*MAGIC);
        for v in [16u32, 4, 8, 3] {
            blob.extend_from_slice(&v.to_le_bytes());
        }
        for t in [1u32, 2, 25] {
            blob.extend_from_slice(&t.to_le_bytes()); // 25 is outside a vocabulary of 20
        }
        let floats = 16 + 16 + 4 + 8 + 4 + 4 + 4 + 8 + 4 + 16 + 3;
        blob.extend(std::iter::repeat(0u8).take(floats * 4 + 4 * 16 * 2 + 8 * 4 * 2 + 16 * 4 + 3 * 4));
        assert!(DraftHead::parse(&blob, 16, 20).is_none());
        blob[24 + 8] = 3; // a valid id: now the file parses
        assert!(DraftHead::parse(&blob, 16, 20).is_some());
        blob.push(0);
        assert!(DraftHead::parse(&blob, 16, 20).is_none());
        assert!(DraftHead::parse(&blob[..blob.len() - 2], 16, 20).is_none());
    }
}
