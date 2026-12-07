//! The scheme's public material and the client side: layout, public seeds, group keys, upload encryption,
//! decryption with the pinned hint, check slots. Nothing here reads weights.
//!
//! Reference: `experiments/no-download-masks/nd_masks.py` (same streams, same values, bit for bit).

use crate::arith::{ctx, round_mul_shift, round_pow2_div_q1_32, Q1M, QP_BITS};
use pgw_core_rs::prng::{Label, SeedExpander};
use sha2::{Digest, Sha256};

pub const NU: usize = 4096;
pub const NR: usize = 8192;
pub const ETA: u32 = 21;
pub const M56: u64 = (1 << 56) - 1;
pub const SEED_DOMAIN: &[u8] = b"pgw/experiments/no-download-masks/v0\x00";
pub const A_LABEL: &str = "pgw/hemask/pks-v3/A";
pub const KS_LABEL: &str = "pgw/hemask/pks-v3/ksk-a";
/// Bytes of one upload body value (56 bits) and bits of one reply value on the wire.
pub const BODY_BYTES: usize = 7;
/// Bytes of a short body: the low 24 bits (the high 32 bits are zero by the choice of the mask row).
pub const SHORT_BYTES: usize = 3;
pub const REPLY_BITS: usize = 36;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum NdmError {
    /// A shape, a length or a call order that cannot be right.
    Shape,
    /// A hint does not have its pinned SHA-256.
    Hint,
    /// A mask reply failed its check slots: nothing of it was released.
    Check,
    /// The group already made a request for this matrix (a mask is never made twice).
    Reuse,
}

/// `d` slots per group; `rank = 4096 / d` module components; `pack = 8192 / d` rows per reply block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub d: usize,
}

impl Layout {
    pub fn new(d: usize) -> Option<Layout> {
        matches!(d, 16 | 32 | 64 | 128 | 256).then_some(Layout { d })
    }
    pub fn rank(&self) -> usize {
        NU / self.d
    }
    pub fn pack(&self) -> usize {
        NR / self.d
    }
    /// Inputs padded to a multiple of the rank, outputs to a multiple of the pack.
    pub fn n_pad(&self, n: usize) -> usize {
        n.div_ceil(self.rank()) * self.rank()
    }
    pub fn m_pad(&self, m: usize) -> usize {
        m.div_ceil(self.pack()) * self.pack()
    }
    pub fn reply_key_bytes(&self) -> usize {
        self.rank() * NR * QP_BITS.iter().sum::<u32>() as usize / 8
    }
    pub fn hint_bytes(&self, m: usize) -> usize {
        self.m_pad(m) / self.pack() * 2 * NR * 3
    }
    pub fn reply_bytes(&self, m: usize, slots: usize) -> usize {
        (self.m_pad(m) * slots * REPLY_BITS).div_ceil(8)
    }
}

/// `(a_seed, ks_seed)`: hashes of the model fingerprint. Derived locally, never accepted from anyone.
pub fn public_seeds(fingerprint: &str) -> ([u8; 32], [u8; 32]) {
    let h = |tag: &[u8]| {
        let mut s = Sha256::new();
        s.update(SEED_DOMAIN);
        s.update(tag);
        s.update(fingerprint.as_bytes());
        let mut o = [0u8; 32];
        o.copy_from_slice(&s.finalize());
        o
    };
    (h(b"a\x00"), h(b"ks\x00"))
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut o = [0u8; 32];
    o.copy_from_slice(&Sha256::digest(data));
    o
}

/// Public upload ring elements `first .. first + count` of one matrix (`count x 4096`, mod 2^56).
pub fn ring_rows(a_seed: &[u8; 32], linear: &str, first: usize, count: usize) -> Vec<u64> {
    let sx = SeedExpander::new(a_seed).expect("seed");
    let raw = sx.stream_bytes((first * NU * 8) as u64, count * NU * 8, &[Label::from(A_LABEL), Label::from(linear)])
        .expect("stream");
    raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) & M56).collect()
}

/// Public key-switching `a`-parts in the NTT domain, `(4, rank, 8192)`, canonical residues.
pub fn ks_a(ks_seed: &[u8; 32], lay: Layout) -> Vec<u32> {
    let c = ctx();
    let sx = SeedExpander::new(ks_seed).expect("seed");
    let per = lay.rank() * NR;
    let mut out = vec![0u32; 4 * per];
    for i in 0..4 {
        let p = c.qp[i].p as u64;
        let two64 = ((1u128 << 64) % p as u128) as u64;
        // in pieces: the stream of one prime is rank * 8192 * 16 bytes (up to 33 MB)
        let mut done = 0usize;
        while done < per {
            let take = (per - done).min(1 << 14);
            let raw = sx.stream_bytes((done * 16) as u64, take * 16, &[Label::from(KS_LABEL), Label::from(i as i64)])
                .expect("stream");
            for (o, ch) in out[i * per + done..i * per + done + take].iter_mut().zip(raw.chunks_exact(16)) {
                let lo = u64::from_le_bytes(ch[..8].try_into().unwrap()) % p;
                let hi = u64::from_le_bytes(ch[8..].try_into().unwrap()) % p;
                *o = ((hi * two64 % p + lo) % p) as u32;
            }
            done += take;
        }
    }
    out
}

fn wipe<T: Default + Copy>(v: &mut [T]) {
    for x in v.iter_mut() {
        *x = T::default();
    }
    std::hint::black_box(v);
}

/// `pgw.hemask.lwe._ternary` for a flat shape.
fn ternary(sx: &SeedExpander, n: usize, label: &str) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    let mut ctr = 0i64;
    while out.len() < n {
        let mut raw = sx.random_bytes(2 * (n - out.len()) + 64, &[Label::from(label), Label::from(ctr)]).expect("stream");
        ctr += 1;
        for &b in raw.iter() {
            if b < 252 && out.len() < n {
                out.push((b % 3) as i8 - 1);
            }
        }
        wipe(&mut raw);
    }
    out
}

/// `pgw.hemask.lwe._cbd` values `start .. start + count` of the stream `label`.
fn cbd(sx: &SeedExpander, start: usize, count: usize, label: &str) -> Vec<i32> {
    let mask = (1u64 << ETA) - 1;
    let mut raw = sx.stream_bytes((start * 8) as u64, count * 8, &[Label::from(label)]).expect("stream");
    let out = raw.chunks_exact(8).map(|c| {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        (w & mask).count_ones() as i32 - ((w >> ETA) & mask).count_ones() as i32
    }).collect();
    wipe(&mut raw);
    out
}

/// Uniform values mod 2^32 of the stream `label` (`nd_masks.uniform_u32`).
pub fn uniform_u32(sx: &SeedExpander, count: usize, label: &str) -> Vec<u32> {
    let mut raw = sx.random_bytes(4 * count, &[Label::from(label)]).expect("stream");
    let out = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    wipe(&mut raw);
    out
}

/// What every party derives from the fingerprint and the layout.
pub struct Public {
    pub lay: Layout,
    pub a_seed: [u8; 32],
    pub ks_seed: [u8; 32],
    /// `(4, rank, 8192)` canonical residues.
    pub k_hat: Vec<u32>,
}

impl Public {
    pub fn new(fingerprint: &str, lay: Layout) -> Public {
        let (a_seed, ks_seed) = public_seeds(fingerprint);
        Public { lay, a_seed, ks_seed, k_hat: ks_a(&ks_seed, lay) }
    }
}

/// One group's secrets. Dropped (and wiped) when the group ends.
pub struct Group {
    sx: SeedExpander,
    /// NTTs of the upload secret modulo the `EP` primes, Montgomery form (`3 x 4096`).
    t_hat: Vec<u32>,
    /// NTTs of the reply secret modulo the `Q1` primes, plain (`2 x 8192`).
    tr_hat: Vec<u32>,
    used: Vec<String>,
}

impl Drop for Group {
    fn drop(&mut self) {
        wipe(&mut self.t_hat);
        wipe(&mut self.tr_hat);
    }
}

/// A request that awaits its reply: the plaintext slots and the secret check combinations.
pub struct Pending {
    pub linear: String,
    pub n: usize,
    pub real: usize,
    pub checks: usize,
    /// `real x n` uniform values (the masks or check vectors).
    pub r: Vec<u32>,
    /// `checks x real`.
    alpha: Vec<u32>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        wipe(&mut self.r);
        wipe(&mut self.alpha);
    }
}

fn pack_bits(vals: impl Iterator<Item = u64>, bits: usize, out: &mut Vec<u8>) {
    let (mut acc, mut have) = (0u128, 0usize);
    for v in vals {
        acc |= (v as u128) << have;
        have += bits;
        while have >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            have -= 8;
        }
    }
    if have > 0 {
        out.push(acc as u8);
    }
}

pub fn unpack_bits(data: &[u8], count: usize, bits: usize) -> Option<Vec<u64>> {
    if data.len() != (count * bits).div_ceil(8) {
        return None;
    }
    let mask = (1u128 << bits) - 1;
    let (mut acc, mut have, mut pos) = (0u128, 0usize, 0usize);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        while have < bits {
            acc |= (data[pos] as u128) << have;
            pos += 1;
            have += 8;
        }
        out.push((acc & mask) as u64);
        acc >>= bits;
        have -= bits;
    }
    Some(out)
}

impl Group {
    /// Fresh `t`, `t'` and the reply key `beta_l = k_l t' + e_l + P iota(t_l)`; the key in its wire form
    /// (per prime of `QP`: `rank x 8192` residues bit-packed at `QP_BITS`). `seed` is the group's whole secret.
    pub fn keygen(pb: &Public, seed: &[u8; 32]) -> (Group, Vec<u8>) {
        let c = ctx();
        let lay = pb.lay;
        let (rank, pack, d) = (lay.rank(), lay.pack(), lay.d);
        let sx = SeedExpander::new(seed).expect("seed");
        let mut t = ternary(&sx, NU, "pks-t");
        let mut tr = ternary(&sx, NR, "pks-t-reply");
        let mut e = cbd(&sx, 0, rank * NR, "pks-e-ksk");
        let mut wire = Vec::with_capacity(lay.reply_key_bytes());
        let mut tr_hat = vec![0u32; 2 * NR];
        let mut buf = vec![0u32; NR];
        let mut trh = vec![0u32; NR];
        for i in 0..4 {
            let pr = &c.qp[i];
            for (o, &v) in trh.iter_mut().zip(tr.iter()) {
                *o = pr.res_i64(v as i64);
            }
            pr.fwd(&mut trh);
            if i < 2 {
                tr_hat[i * NR..(i + 1) * NR].copy_from_slice(&trh);
            }
            let mut beta = vec![0u32; rank * NR];
            for l in 0..rank {
                for (o, &v) in buf.iter_mut().zip(&e[l * NR..(l + 1) * NR]) {
                    *o = pr.res_i64(v as i64);
                }
                for u in 0..d {
                    // iota(t_l): X -> Z^pack, times P
                    let m = pr.mul(pr.res_i64(t[rank * u + l] as i64), c.pmod_qp[i]);
                    buf[pack * u] = pr.add(buf[pack * u], m);
                }
                pr.fwd(&mut buf);
                let k = &pb.k_hat[(i * rank + l) * NR..(i * rank + l + 1) * NR];
                for z in 0..NR {
                    beta[l * NR + z] = pr.add(pr.mul(k[z], trh[z]), buf[z]);
                }
            }
            pack_bits(beta.iter().map(|&v| v as u64), QP_BITS[i] as usize, &mut wire);
        }
        // upload secret in the NTT domain of the exact-pad primes
        let mut t_hat = vec![0u32; 3 * NU];
        for i in 0..3 {
            let pr = &c.ep[i];
            let th = &mut t_hat[i * NU..(i + 1) * NU];
            for (o, &v) in th.iter_mut().zip(t.iter()) {
                *o = pr.res_i64(v as i64);
            }
            pr.fwd(th);
            for v in th.iter_mut() {
                *v = pr.to_mont(*v);
            }
        }
        wipe(&mut t);
        wipe(&mut tr);
        wipe(&mut e);
        wipe(&mut buf);
        wipe(&mut trh);
        (Group { sx, t_hat, tr_hat, used: Vec::new() }, wire)
    }

    /// Encrypt `real` fresh uniform rows of an `n`-wide matrix plus `checks` check slots (secret combinations
    /// of the real rows). Returns the pending plaintext and the bodies (`n_pad x slots` values, 7 bytes each).
    /// A group makes one request per matrix: a second one is refused.
    pub fn request(&mut self, pb: &Public, linear: &str, n: usize, real: usize, checks: usize)
                   -> Result<(Pending, Vec<u8>), NdmError> {
        let lay = pb.lay;
        let slots = real + checks;
        if real == 0 || slots > lay.d || n == 0 {
            return Err(NdmError::Shape);
        }
        if self.used.iter().any(|u| u == linear) {
            return Err(NdmError::Reuse);
        }
        self.used.push(linear.to_string());
        let r = uniform_u32(&self.sx, real * n, &format!("ndm-r/{linear}"));
        let alpha = uniform_u32(&self.sx, checks * real, &format!("ndm-alpha/{linear}"));
        // check slots: sum_u alpha[c, u] r[u] mod 2^32
        let mut comb = vec![0u32; checks * n];
        for cix in 0..checks {
            for u in 0..real {
                let a = alpha[cix * real + u];
                for (o, &x) in comb[cix * n..(cix + 1) * n].iter_mut().zip(&r[u * n..(u + 1) * n]) {
                    *o = o.wrapping_add(a.wrapping_mul(x));
                }
            }
        }
        let bodies = self.encrypt(pb, linear, n, slots, |u, f| if u < real { r[u * n + f] } else { comb[(u - real) * n + f] });
        wipe(&mut comb);
        Ok((Pending { linear: linear.to_string(), n, real, checks, r, alpha }, bodies))
    }

    /// Encrypt `real` mask rows of an `n`-wide matrix plus `checks` check slots, with SHORT bodies for the mask
    /// rows (research note, section 12.3). A mask row is not drawn: it is minus the high 32 bits of the slot's
    /// own pad-plus-noise, `r[u, f] = -((pad + e)[f, u] >> 24) mod 2^32`, so the body `pad + e + 2^24 r` has
    /// zero high bits and only its low 3 bytes are sent. The check slots are the same secret combinations of
    /// the mask rows as in [`Group::request`] and keep whole bodies.
    ///
    /// Wire: `n_pad x real` values of 3 bytes (feature-major), then `n_pad x checks` values of 7 bytes. The
    /// provider's product is that of the whole bodies with zero high bits: the reply, the hint, the check slots
    /// and every later check are those of [`Group::request`].
    pub fn request_short(&mut self, pb: &Public, linear: &str, n: usize, real: usize, checks: usize)
                         -> Result<(Pending, Vec<u8>), NdmError> {
        let lay = pb.lay;
        let slots = real + checks;
        if real == 0 || slots > lay.d || n == 0 {
            return Err(NdmError::Shape);
        }
        if self.used.iter().any(|u| u == linear) {
            return Err(NdmError::Reuse);
        }
        self.used.push(linear.to_string());
        let np = lay.n_pad(n);
        let mut r = vec![0u32; real * n];
        let mut held = vec![0u64; np * checks]; // pad + e of the check slots
        let mut out = Vec::with_capacity(np * (real * SHORT_BYTES + checks * BODY_BYTES));
        self.pads(pb, linear, n, slots, |f, u, s| {
            if u < real {
                if f < n {
                    r[u * n + f] = ((s >> 24) as u32).wrapping_neg();
                }
                out.extend_from_slice(&s.to_le_bytes()[..SHORT_BYTES]);
            } else {
                held[f * checks + (u - real)] = s;
            }
        });
        let alpha = uniform_u32(&self.sx, checks * real, &format!("ndm-alpha/{linear}"));
        let mut comb = vec![0u32; checks * n];
        for cix in 0..checks {
            for u in 0..real {
                let a = alpha[cix * real + u];
                for (o, &x) in comb[cix * n..(cix + 1) * n].iter_mut().zip(&r[u * n..(u + 1) * n]) {
                    *o = o.wrapping_add(a.wrapping_mul(x));
                }
            }
        }
        for f in 0..np {
            for cix in 0..checks {
                let m = if f < n { comb[cix * n + f] as u64 } else { 0 };
                let b = held[f * checks + cix].wrapping_add(m << 24) & M56;
                out.extend_from_slice(&b.to_le_bytes()[..BODY_BYTES]);
            }
        }
        wipe(&mut comb);
        wipe(&mut held);
        Ok((Pending { linear: linear.to_string(), n, real, checks, r, alpha }, out))
    }

    /// Bodies `b[f, u] = pad[f, u] + e[f, u] + 2^24 msg(u, f)` for `u < slots`, features padded with zeros.
    fn encrypt(&self, pb: &Public, linear: &str, n: usize, slots: usize, msg: impl Fn(usize, usize) -> u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(pb.lay.n_pad(n) * slots * BODY_BYTES);
        self.pads(pb, linear, n, slots, |f, u, s| {
            let m = if f < n { msg(u, f) as u64 } else { 0 };
            let b = s.wrapping_add(m << 24) & M56;
            out.extend_from_slice(&b.to_le_bytes()[..BODY_BYTES]);
        });
        out
    }

    /// `(pad + e)[f, u] mod 2^56` for every padded feature `f` and slot `u < slots`, features first: the
    /// ring-LWE sample of each slot before its message is added.
    fn pads(&self, pb: &Public, linear: &str, n: usize, slots: usize, mut each: impl FnMut(usize, usize, u64)) {
        let c = ctx();
        let lay = pb.lay;
        let rank = lay.rank();
        let np = lay.n_pad(n);
        let elabel = format!("pks-e/{linear}");
        let mut res = [vec![0u32; NU], vec![0u32; NU], vec![0u32; NU]];
        let mut pad = vec![0u64; NU];
        for cb in 0..np / rank {
            let a = ring_rows(&pb.a_seed, linear, cb, 1);
            for i in 0..3 {
                let pr = &c.ep[i];
                let th = &self.t_hat[i * NU..(i + 1) * NU];
                for (o, &v) in res[i].iter_mut().zip(&a) {
                    *o = pr.res_u64(v);
                }
                pr.fwd(&mut res[i]);
                for (o, &tv) in res[i].iter_mut().zip(th) {
                    *o = pr.mont(*o, tv);
                }
                pr.inv(&mut res[i]);
            }
            for z in 0..NU {
                pad[z] = c.crt3_mod56(res[0][z], res[1][z], res[2][z]);
            }
            let mut e = cbd(&self.sx, cb * rank * slots, rank * slots, &elabel);
            for k in 0..rank {
                let f = cb * rank + k;
                for u in 0..slots {
                    each(f, u, pad[rank * u + k].wrapping_add(e[k * slots + u] as i64 as u64) & M56);
                }
            }
            wipe(&mut e);
        }
        wipe(&mut pad);
        for r in res.iter_mut() {
            wipe(r);
        }
    }

    /// Decrypt a reply (`m_pad x slots` values of 36 bits) with the pinned hint, then run the check slots.
    /// Returns `(r, W r mod 2^32)` of the real rows (`real x n`, `real x m`), or `Check`: nothing is
    /// released then, and the caller ends the group.
    pub fn finish(&self, pb: &Public, mut pend: Pending, m: usize, hint: &[u8], reply: &[u8])
                  -> Result<(Vec<u32>, Vec<u32>), NdmError> {
        let lay = pb.lay;
        let (real, checks) = (pend.real, pend.checks);
        let slots = real + checks;
        let mp = lay.m_pad(m);
        if hint.len() != lay.hint_bytes(m) {
            return Err(NdmError::Shape);
        }
        let c0r = unpack_bits(reply, mp * slots, REPLY_BITS).ok_or(NdmError::Shape)?;
        let mut masks = self.decrypt(lay, &c0r, mp, slots, hint);
        // check slots, every output row, no early exit
        let mut bad = 0u32;
        let mut want = vec![0u32; mp];
        for cix in 0..checks {
            want.iter_mut().for_each(|v| *v = 0);
            for u in 0..real {
                let a = pend.alpha[cix * real + u];
                for (o, &x) in want.iter_mut().zip(&masks[u * mp..(u + 1) * mp]) {
                    *o = o.wrapping_add(a.wrapping_mul(x));
                }
            }
            for (w, &g) in want.iter().zip(&masks[(real + cix) * mp..(real + cix + 1) * mp]) {
                bad |= w ^ g;
            }
        }
        // padded output rows are rows of zeros: their masks must be zero
        for u in 0..slots {
            for &v in &masks[u * mp + m..(u + 1) * mp] {
                bad |= v;
            }
        }
        wipe(&mut want);
        if bad != 0 {
            wipe(&mut masks);
            return Err(NdmError::Check);
        }
        let mut wr = vec![0u32; real * m];
        for u in 0..real {
            wr[u * m..(u + 1) * m].copy_from_slice(&masks[u * mp..u * mp + m]);
        }
        wipe(&mut masks);
        Ok((std::mem::take(&mut pend.r), wr))
    }

    /// `slots x m_pad` values `round(2^32 (c0 + c1 t') / q1) mod 2^32`.
    fn decrypt(&self, lay: Layout, c0r: &[u64], mp: usize, slots: usize, hint: &[u8]) -> Vec<u32> {
        let c = ctx();
        let (pack, d) = (lay.pack(), lay.d);
        let mut out = vec![0u32; slots * mp];
        let mut body = vec![0u64; NR];
        let mut acc = [vec![0u32; NR], vec![0u32; NR]];
        for b in 0..mp / pack {
            body.iter_mut().for_each(|v| *v = 0);
            for j in 0..pack {
                let row = &c0r[(b * pack + j) * slots..(b * pack + j + 1) * slots];
                for (u, &v) in row.iter().enumerate() {
                    body[pack * u + j] = round_mul_shift(v, Q1M, REPLY_BITS as u32) % Q1M;
                }
            }
            for i in 0..2 {
                let pr = &c.qp[i];
                let h = &hint[(b * 2 + i) * NR * 3..(b * 2 + i + 1) * NR * 3];
                let th = &self.tr_hat[i * NR..(i + 1) * NR];
                for z in 0..NR {
                    let hv = h[3 * z] as u32 | (h[3 * z + 1] as u32) << 8 | (h[3 * z + 2] as u32) << 16;
                    // the stored form is c1_hat N^-1 2^32: one Montgomery product, no final scaling
                    acc[i][z] = pr.mont(hv, th[z]);
                }
                pr.inv_noscale(&mut acc[i]);
            }
            for u in 0..slots.min(d) {
                for j in 0..pack {
                    let z = pack * u + j;
                    let r0 = c.qp[0].add(c.qp[0].res_u64(body[z]), acc[0][z]);
                    let r1 = c.qp[1].add(c.qp[1].res_u64(body[z]), acc[1][z]);
                    out[u * mp + b * pack + j] = round_pow2_div_q1_32(c.crt_q1(r0, r1)) as u32;
                }
            }
        }
        wipe(&mut body);
        for a in acc.iter_mut() {
            wipe(a);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_packing_round_trip() {
        let vals: Vec<u64> = (0..1000u64).map(|i| (i * 0x9E3779B97F4A7C15) & ((1 << 36) - 1)).collect();
        let mut b = Vec::new();
        pack_bits(vals.iter().copied(), 36, &mut b);
        assert_eq!(b.len(), 4500);
        assert_eq!(unpack_bits(&b, 1000, 36).unwrap(), vals);
    }

    #[test]
    fn layouts() {
        let l = Layout::new(64).unwrap();
        assert_eq!((l.rank(), l.pack(), l.reply_key_bytes()), (64, 128, 64 * 110592));
        assert_eq!(l.hint_bytes(9728), 9728 * 64 * 6);
        assert!(Layout::new(48).is_none());
    }
}
