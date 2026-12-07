//! The client as a plain C ABI with one global state (the page's worker instantiates the wasm module for
//! itself; the native harness loads the shared library). The caller only moves bytes: public pinned hints
//! in, request bodies out, replies back in. Secrets never leave except as the verified `(r, W r)` rows that
//! `pgw_ndm_take` hands over once.
//!
//! Order of calls:
//!
//! ```text
//! pgw_ndm_init(fp, d, check_slots)
//! h = pgw_ndm_matrix(id, m, n, hint, sha256)        for every matrix; refuses a hint that is not the pinned one
//! pgw_ndm_pair(h_forward, h_transposed)             optional: masks of h_forward are cross-checked against
//!                                                   check values made on h_transposed
//! pgw_ndm_group_begin(seed)                         out: the reply key (POST /c/ndm/key)
//!   pgw_ndm_request(h, rows)                        out: bodies (POST /c/ndm/masks); once per matrix and group
//!   pgw_ndm_request_short(h, rows)                  the same with 3-byte bodies for the mask rows
//!   pgw_ndm_finish(h, reply)                        decrypt, check slots (and the cross-check) BEFORE anything
//!                                                   is released; a failure poisons the state
//!   pgw_ndm_take(h, r, wr)                          the verified rows, once; or pgw_ndm_lookup_keep(h)
//! pgw_ndm_group_end()
//! ```
//!
//! Embedding lookup (the table is a matrix of bytes; a token's row is part of one column):
//! `pgw_ndm_lookup_init`, masks and check values kept inside with `pgw_ndm_lookup_keep`, then per pass
//! `pgw_ndm_lookup_prepare(ids)` (out: masked one-hot rows, POST /c/ndm/apply) and
//! `pgw_ndm_lookup_finish(reply, dst)` (ring check, then the range of every byte, then the rows).
#![allow(clippy::missing_safety_doc, static_mut_refs)]

use crate::scheme::{sha256, Group, Layout, NdmError, Pending, Public};
use std::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};

pub const ERR_FREIVALDS: i32 = -1;
pub const ERR_RANGE: i32 = -2;
pub const ERR_SHAPE: i32 = -3;
pub const ERR_MASKS: i32 = -4;
pub const ERR_POISONED: i32 = -5;
pub const ERR_CHECK: i32 = -7;
pub const ERR_HINT: i32 = -8;
pub const ERR_REUSE: i32 = -9;

fn wipe<T: Default + Copy>(v: &mut [T]) {
    for x in v.iter_mut() {
        *x = T::default();
    }
    std::hint::black_box(v);
}

struct Matrix {
    id: String,
    m: usize,
    n: usize,
    hint: Vec<u8>,
    pending: Option<Pending>,
    /// Verified rows not yet taken: `(rows, r, wr)`.
    done: Option<(usize, Vec<u32>, Vec<u32>)>,
    /// The transposed matrix whose results are this matrix's check values.
    transposed: Option<usize>,
    /// Check values `(k, u: k x m, uw: k x n)` for the cross-check of later masks.
    cross: Option<(usize, Vec<u32>, Vec<u32>)>,
}

struct Lookup {
    fwd: usize,
    vocab: usize,
    hidden: usize,
    per_col: usize,
    /// Unused mask rows, oldest first.
    r: Vec<u32>,
    wr: Vec<u32>,
    rows: usize,
    /// `(k, u, uw)`.
    checks: Option<(usize, Vec<u32>, Vec<u32>)>,
    /// The pass in flight: ids, masked rows, the mask products of the consumed rows.
    ids: Vec<u32>,
    xhat: Vec<u32>,
    pend_wr: Vec<u32>,
}

pub struct Client {
    pb: Public,
    check_slots: usize,
    mats: Vec<Matrix>,
    group: Option<Group>,
    lookup: Option<Lookup>,
    out: Vec<u8>,
    poisoned: bool,
}

fn code(e: NdmError) -> i32 {
    match e {
        NdmError::Shape => ERR_SHAPE,
        NdmError::Hint => ERR_HINT,
        NdmError::Check => ERR_CHECK,
        NdmError::Reuse => ERR_REUSE,
    }
}

impl Client {
    pub fn new(fp: &str, d: usize, check_slots: usize) -> Option<Client> {
        let lay = Layout::new(d)?;
        if check_slots >= d {
            return None;
        }
        Some(Client { pb: Public::new(fp, lay), check_slots, mats: Vec::new(), group: None, lookup: None, out: Vec::new(),
                      poisoned: false })
    }

    pub fn out(&self) -> &[u8] {
        &self.out
    }

    /// Register a matrix with its pinned hint. The hint is used only if its SHA-256 is `pin`.
    pub fn matrix(&mut self, id: &str, m: usize, n: usize, hint: Vec<u8>, pin: &[u8; 32]) -> i32 {
        if m == 0 || n == 0 || hint.len() != self.pb.lay.hint_bytes(m) || self.mats.iter().any(|x| x.id == id) {
            return ERR_SHAPE;
        }
        let got = sha256(&hint);
        let mut diff = 0u8;
        for (a, b) in got.iter().zip(pin) {
            diff |= a ^ b;
        }
        if diff != 0 {
            return ERR_HINT;
        }
        self.mats.push(Matrix { id: id.to_string(), m, n, hint, pending: None, done: None, transposed: None, cross: None });
        (self.mats.len() - 1) as i32
    }

    pub fn pair(&mut self, fwd: usize, tr: usize) -> i32 {
        if fwd >= self.mats.len() || tr >= self.mats.len() || self.mats[fwd].m != self.mats[tr].n
            || self.mats[fwd].n != self.mats[tr].m {
            return ERR_SHAPE;
        }
        self.mats[fwd].transposed = Some(tr);
        0
    }

    fn poison(&mut self) {
        self.poisoned = true;
        self.group = None;
        for m in self.mats.iter_mut() {
            m.pending = None;
            if let Some((_, mut r, mut wr)) = m.done.take() {
                wipe(&mut r);
                wipe(&mut wr);
            }
            if let Some((_, mut u, mut uw)) = m.cross.take() {
                wipe(&mut u);
                wipe(&mut uw);
            }
        }
        if let Some(mut l) = self.lookup.take() {
            for v in [&mut l.r, &mut l.wr, &mut l.xhat, &mut l.pend_wr, &mut l.ids] {
                wipe(v);
            }
            if let Some((_, mut u, mut uw)) = l.checks.take() {
                wipe(&mut u);
                wipe(&mut uw);
            }
        }
        wipe(&mut self.out);
        self.out.clear();
    }

    /// A new group from 32 fresh random bytes; `out` holds the reply key.
    pub fn group_begin(&mut self, seed: &[u8; 32]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if self.mats.iter().any(|m| m.pending.is_some()) {
            return ERR_SHAPE;
        }
        let (g, key) = Group::keygen(&self.pb, seed);
        self.group = Some(g);
        self.out = key;
        0
    }

    pub fn group_end(&mut self) {
        self.group = None;
        for m in self.mats.iter_mut() {
            m.pending = None;
        }
    }

    /// Encrypt `rows` fresh uniform rows of matrix `h` (plus the check slots); `out` holds the bodies.
    pub fn request(&mut self, h: usize, rows: usize) -> i32 {
        self.request_as(h, rows, false)
    }

    /// The same with short bodies for the mask rows (`Group::request_short`): the rows are derived from the
    /// group's own pads, 3 bytes per value go out instead of 7; the check slots keep whole bodies.
    pub fn request_short(&mut self, h: usize, rows: usize) -> i32 {
        self.request_as(h, rows, true)
    }

    fn request_as(&mut self, h: usize, rows: usize, short: bool) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let Some(g) = self.group.as_mut() else { return ERR_SHAPE };
        let Some(mat) = self.mats.get_mut(h) else { return ERR_SHAPE };
        if mat.pending.is_some() || mat.done.is_some() {
            return ERR_SHAPE;
        }
        let made = if short {
            g.request_short(&self.pb, &mat.id, mat.n, rows, self.check_slots)
        } else {
            g.request(&self.pb, &mat.id, mat.n, rows, self.check_slots)
        };
        match made {
            Ok((p, bodies)) => {
                mat.pending = Some(p);
                self.out = bodies;
                0
            }
            Err(e) => code(e),
        }
    }

    /// The provider's reply for matrix `h`: decrypt with the pinned hint, check slots, cross-check. Nothing is
    /// released on a failure and the state refuses all further work.
    pub fn finish(&mut self, h: usize, reply: &[u8]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let Some(g) = self.group.as_ref() else { return ERR_SHAPE };
        let Some(mat) = self.mats.get_mut(h) else { return ERR_SHAPE };
        let Some(p) = mat.pending.take() else { return ERR_SHAPE };
        let rows = p.real;
        let (m, n) = (mat.m, mat.n);
        let (mut r, mut wr) = match g.finish(&self.pb, p, m, &mat.hint, reply) {
            Ok(v) => v,
            Err(e) => {
                self.poison();
                return code(e);
            }
        };
        // cross-check against this matrix's check values: u . (W r) = (u W) . r mod 2^32, every pair
        let mut bad = 0u32;
        if let Some((k, u, uw)) = mat.cross.as_ref() {
            for t in 0..rows {
                for c in 0..*k {
                    let mut a = 0u32;
                    for (&x, &y) in u[c * m..(c + 1) * m].iter().zip(&wr[t * m..(t + 1) * m]) {
                        a = a.wrapping_add(x.wrapping_mul(y));
                    }
                    let mut b = 0u32;
                    for (&x, &y) in uw[c * n..(c + 1) * n].iter().zip(&r[t * n..(t + 1) * n]) {
                        b = b.wrapping_add(x.wrapping_mul(y));
                    }
                    bad |= a ^ b;
                }
            }
        }
        if bad != 0 {
            wipe(&mut r);
            wipe(&mut wr);
            self.poison();
            return ERR_CHECK;
        }
        mat.done = Some((rows, r, wr));
        0
    }

    /// Hand the verified rows of matrix `h` over, once: `r` gets `rows x n`, `wr` gets `rows x m` values.
    /// Results of a transposed matrix also become the cross-check values of its forward matrix.
    pub fn take(&mut self, h: usize, r_dst: &mut [u32], wr_dst: &mut [u32]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let Some(mat) = self.mats.get_mut(h) else { return ERR_SHAPE };
        let (m, n) = (mat.m, mat.n);
        match mat.done.as_ref() {
            Some((rows, _, _)) if r_dst.len() == rows * n && wr_dst.len() == rows * m => {}
            _ => return ERR_SHAPE,
        }
        let (rows, mut r, mut wr) = mat.done.take().unwrap();
        r_dst.copy_from_slice(&r);
        wr_dst.copy_from_slice(&wr);
        if let Some(f) = self.mats.iter().position(|x| x.transposed == Some(h)) {
            if let Some((_, mut u, mut uw)) = self.mats[f].cross.replace((rows, r, wr)) {
                wipe(&mut u);
                wipe(&mut uw);
            }
        } else {
            wipe(&mut r);
            wipe(&mut wr);
        }
        rows as i32
    }

    pub fn done_rows(&self, h: usize) -> i32 {
        self.mats.get(h).and_then(|m| m.done.as_ref()).map_or(0, |d| d.0 as i32)
    }

    // ---- embedding lookup ---------------------------------------------------------------------------------

    /// The embedding table as the byte matrix `fwd` (`per_col` token rows of `2 * hidden` bytes per column).
    pub fn lookup_init(&mut self, fwd: usize, vocab: usize, hidden: usize, per_col: usize) -> i32 {
        let Some(mat) = self.mats.get(fwd) else { return ERR_SHAPE };
        if per_col == 0 || mat.m != per_col * hidden * 2 || mat.n != vocab.div_ceil(per_col) {
            return ERR_SHAPE;
        }
        self.lookup = Some(Lookup { fwd, vocab, hidden, per_col, r: Vec::new(), wr: Vec::new(), rows: 0, checks: None,
                                    ids: Vec::new(), xhat: Vec::new(), pend_wr: Vec::new() });
        0
    }

    /// Keep the verified rows of `h` inside for the lookup: masks when `h` is the table's matrix, check values
    /// when `h` is its transposed matrix. Returns the rows kept.
    pub fn lookup_keep(&mut self, h: usize) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let Some(fwd) = self.lookup.as_ref().map(|l| l.fwd) else { return ERR_SHAPE };
        let is_t = self.mats[fwd].transposed == Some(h);
        if h != fwd && !is_t {
            return ERR_SHAPE;
        }
        let Some((rows, mut r, mut wr)) = self.mats[h].done.take() else { return ERR_SHAPE };
        let l = self.lookup.as_mut().unwrap();
        if is_t {
            self.mats[fwd].cross = Some((rows, r.clone(), wr.clone()));
            if let Some((_, mut u, mut uw)) = l.checks.replace((rows, r, wr)) {
                wipe(&mut u);
                wipe(&mut uw);
            }
        } else {
            l.r.extend_from_slice(&r);
            l.wr.extend_from_slice(&wr);
            l.rows += rows;
            wipe(&mut r);
            wipe(&mut wr);
        }
        rows as i32
    }

    pub fn lookup_left(&self) -> i32 {
        self.lookup.as_ref().map_or(0, |l| l.rows as i32)
    }

    /// Mask the one-hot rows of `ids`; `out` holds `ids.len() x n_pad` uint32. The mask rows are consumed now.
    pub fn lookup_prepare(&mut self, ids: &[u32]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let lay = self.pb.lay;
        let Some(l) = self.lookup.as_mut() else { return ERR_SHAPE };
        let (m, n) = (self.mats[l.fwd].m, self.mats[l.fwd].n);
        if ids.is_empty() || !l.ids.is_empty() || l.checks.is_none() || ids.iter().any(|&t| t as usize >= l.vocab) {
            return ERR_SHAPE;
        }
        let rows = ids.len();
        if l.rows < rows {
            return ERR_MASKS;
        }
        let np = lay.n_pad(n);
        l.xhat = vec![0u32; rows * np];
        for (t, &id) in ids.iter().enumerate() {
            let col = id as usize / l.per_col;
            for i in 0..n {
                // every entry does the same work: the column must not show in the timing
                let hot = (i == col) as u32;
                l.xhat[t * np + i] = l.r[t * n + i].wrapping_add(hot);
            }
        }
        // consumed before anything leaves: these rows can never mask a second vector
        wipe(&mut l.r[..rows * n]);
        l.r.drain(..rows * n);
        l.pend_wr = l.wr.drain(..rows * m).collect();
        l.rows -= rows;
        l.ids = ids.to_vec();
        self.out.clear();
        for &v in &l.xhat {
            self.out.extend_from_slice(&v.to_le_bytes());
        }
        0
    }

    /// The provider's products (`rows x m_pad` uint32): ring check, then unmask and check every byte's range,
    /// then the bfloat16 rows (`rows x hidden`) into `dst`. A failure poisons the state.
    pub fn lookup_finish(&mut self, y: &[u8], dst: &mut [u16]) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        let lay = self.pb.lay;
        let Some(l) = self.lookup.as_mut() else { return ERR_SHAPE };
        let (m, n) = (self.mats[l.fwd].m, self.mats[l.fwd].n);
        let (mp, np) = (lay.m_pad(m), lay.n_pad(n));
        let rows = l.ids.len();
        if rows == 0 || dst.len() != rows * l.hidden {
            return ERR_SHAPE;
        }
        if y.len() != rows * mp * 4 {
            self.poison();
            return ERR_SHAPE;
        }
        let yh: Vec<u32> = y.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let (k, u, uw) = l.checks.as_ref().unwrap();
        let mut bad = 0u32;
        for t in 0..rows {
            for c in 0..*k {
                let mut a = 0u32;
                for (&x, &v) in u[c * m..(c + 1) * m].iter().zip(&yh[t * mp..t * mp + m]) {
                    a = a.wrapping_add(x.wrapping_mul(v));
                }
                let mut b = 0u32;
                for (&x, &v) in uw[c * n..(c + 1) * n].iter().zip(&l.xhat[t * np..t * np + n]) {
                    b = b.wrapping_add(x.wrapping_mul(v));
                }
                bad |= a ^ b;
            }
            for &v in &yh[t * mp + m..(t + 1) * mp] {
                bad |= v; // rows of zeros
            }
        }
        if bad != 0 {
            self.poison();
            return ERR_FREIVALDS;
        }
        let mut col = vec![0i32; rows * m];
        let mut out_of_range = 0u32;
        for i in 0..rows * m {
            let (t, j) = (i / m, i % m);
            let v = yh[t * mp + j].wrapping_sub(l.pend_wr[i]) as i32;
            out_of_range |= !(-128..=127).contains(&v) as u32;
            col[i] = v;
        }
        if out_of_range != 0 {
            wipe(&mut col);
            self.poison();
            return ERR_RANGE;
        }
        let rb = 2 * l.hidden;
        for (t, &id) in l.ids.iter().enumerate() {
            let c = &col[t * m..(t + 1) * m];
            // read every row of the column; keep the wanted one (no branch on the id inside the column)
            for z in 0..l.hidden {
                let mut acc = 0u16;
                for s in 0..l.per_col {
                    let pick = ((s == id as usize % l.per_col) as u16).wrapping_neg();
                    let lo = c[s * rb + 2 * z] as u8 as u16;
                    let hi = c[s * rb + 2 * z + 1] as u8 as u16;
                    acc |= (lo | hi << 8) & pick;
                }
                dst[t * l.hidden + z] = acc;
            }
        }
        wipe(&mut col);
        wipe(&mut l.pend_wr);
        wipe(&mut l.xhat);
        wipe(&mut l.ids);
        l.ids.clear();
        0
    }
}

// ---- C ABI ---------------------------------------------------------------------------------------------------

static mut CL: Option<Client> = None;

fn cl() -> Option<&'static mut Client> {
    // SAFETY: one caller at a time (a wasm instance without threads; the native harness is single-threaded).
    unsafe { CL.as_mut() }
}

#[no_mangle]
pub extern "C" fn pgw_ndm_alloc(bytes: usize) -> *mut u8 {
    let mut v = Vec::<u64>::with_capacity(bytes.div_ceil(8).max(1));
    let p = v.as_mut_ptr() as *mut u8;
    std::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_free(p: *mut u8, bytes: usize) {
    drop(Vec::from_raw_parts(p as *mut u64, 0, bytes.div_ceil(8).max(1)));
}

/// Layout, public seeds and the public key-switching `a`-parts of the model with fingerprint `fp`.
#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_init(fp: *const u8, fp_len: usize, d: u32, check_slots: u32) -> i32 {
    let Ok(fp) = std::str::from_utf8(sl(fp, fp_len)) else { return ERR_SHAPE };
    match Client::new(fp, d as usize, check_slots as usize) {
        Some(c) => {
            CL = Some(c);
            0
        }
        None => ERR_SHAPE,
    }
}

/// `hint` is copied (the caller frees its buffer). `sha` points to the 32 pinned bytes.
/// Returns the matrix handle, `ERR_HINT` (not the pinned hint: not kept) or `ERR_SHAPE`.
#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_matrix(id: *const u8, id_len: usize, m: u32, n: u32, hint: *const u8, hint_len: usize,
                                        sha: *const u8) -> i32 {
    let hint = sl(hint, hint_len).to_vec();
    let (Some(c), Ok(id)) = (cl(), std::str::from_utf8(sl(id, id_len))) else { return ERR_SHAPE };
    c.matrix(id, m as usize, n as usize, hint, sl(sha, 32).try_into().unwrap())
}

#[no_mangle]
pub extern "C" fn pgw_ndm_pair(fwd: u32, transposed: u32) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.pair(fwd as usize, transposed as usize))
}

/// `seed`: 32 bytes from `crypto.getRandomValues`, wiped here.
#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_group_begin(seed: *mut u8) -> i32 {
    let s = slm(seed, 32);
    let rc = cl().map_or(ERR_SHAPE, |c| c.group_begin((&*s).try_into().unwrap()));
    wipe(s);
    rc
}

#[no_mangle]
pub extern "C" fn pgw_ndm_group_end() {
    if let Some(c) = cl() {
        c.group_end();
    }
}

#[no_mangle]
pub extern "C" fn pgw_ndm_request(h: u32, rows: u32) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.request(h as usize, rows as usize))
}

/// As `pgw_ndm_request`, with short bodies for the mask rows: `out` holds `n_pad x rows` values of 3 bytes,
/// then `n_pad x check_slots` values of 7 bytes (POST /c/ndm/masks with `"short": rows`).
#[no_mangle]
pub extern "C" fn pgw_ndm_request_short(h: u32, rows: u32) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.request_short(h as usize, rows as usize))
}

#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_finish(h: u32, reply: *const u8, len: usize) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.finish(h as usize, sl(reply, len)))
}

/// `r`: `rows * n` uint32, `wr`: `rows * m` uint32 (`rows` = `pgw_ndm_done_rows(h)`).
#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_take(h: u32, r: *mut u32, wr: *mut u32) -> i32 {
    let Some(c) = cl() else { return ERR_SHAPE };
    let Some(mat) = c.mats.get(h as usize) else { return ERR_SHAPE };
    let rows = c.done_rows(h as usize) as usize;
    let (m, n) = (mat.m, mat.n);
    c.take(h as usize, slm(r, rows * n), slm(wr, rows * m))
}

#[no_mangle]
pub extern "C" fn pgw_ndm_done_rows(h: u32) -> i32 {
    cl().map_or(0, |c| c.done_rows(h as usize))
}

#[no_mangle]
pub extern "C" fn pgw_ndm_out_ptr() -> *const u8 {
    cl().map_or(std::ptr::null(), |c| c.out.as_ptr())
}

#[no_mangle]
pub extern "C" fn pgw_ndm_out_len() -> usize {
    cl().map_or(0, |c| c.out.len())
}

#[no_mangle]
pub extern "C" fn pgw_ndm_lookup_init(fwd: u32, vocab: u32, hidden: u32, per_col: u32) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.lookup_init(fwd as usize, vocab as usize, hidden as usize, per_col as usize))
}

#[no_mangle]
pub extern "C" fn pgw_ndm_lookup_keep(h: u32) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.lookup_keep(h as usize))
}

#[no_mangle]
pub extern "C" fn pgw_ndm_lookup_left() -> i32 {
    cl().map_or(0, |c| c.lookup_left())
}

#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_lookup_prepare(ids: *const u32, count: usize) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.lookup_prepare(sl(ids, count)))
}

/// `dst`: `rows * hidden` uint16 (bfloat16 rows of the ids of the last `pgw_ndm_lookup_prepare`).
#[no_mangle]
pub unsafe extern "C" fn pgw_ndm_lookup_finish(y: *const u8, len: usize, dst: *mut u16, dst_len: usize) -> i32 {
    cl().map_or(ERR_SHAPE, |c| c.lookup_finish(sl(y, len), slm(dst, dst_len)))
}

/// Wipe and drop everything.
#[no_mangle]
pub extern "C" fn pgw_ndm_close() {
    if let Some(c) = cl() {
        c.poison();
    }
    unsafe { CL = None };
}
