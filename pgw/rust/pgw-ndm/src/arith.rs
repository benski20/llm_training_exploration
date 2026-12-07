//! Primes, Montgomery arithmetic and negacyclic NTTs (portable; same primes, roots and evaluation order as
//! `pgw.hemask.pks.Ntt`, so NTT-domain data (hints, key-switching `a`-parts, reply keys) is interchangeable).

/// Reply modulus `q1 = Q1[0] * Q1[1]` (two 24-bit primes, `= 1 mod 16384`).
pub const Q1: [u32; 2] = [16760833, 16580609];
/// Special modulus `P = PS[0] * PS[1]` of the hybrid key switch.
pub const PS: [u32; 2] = [1073692673, 1073643521];
/// Key-switching RNS basis `q1 P`.
pub const QP: [u32; 4] = [Q1[0], Q1[1], PS[0], PS[1]];
/// Primes for exact upload pads (`= 1 mod 8192`).
pub const EP: [u32; 3] = [2147377153, 2147352577, 2147295233];
pub const Q1M: u64 = Q1[0] as u64 * Q1[1] as u64;
pub const PM: u64 = PS[0] as u64 * PS[1] as u64;
/// Wire width of one residue of a reply key, per prime of `QP`.
pub const QP_BITS: [u32; 4] = [24, 24, 30, 30];

pub fn powmod(mut b: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64;
    b %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % p;
        }
        b = b * b % p;
        e >>= 1;
    }
    r
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut f = 2u64;
    while f * f <= n {
        if n % f == 0 {
            return false;
        }
        f += 1;
    }
    true
}

/// The `count` largest primes below `2^bits` with `p = 1 mod step` (`pks.ntt_primes`).
pub fn ntt_primes(bits: u32, count: usize, step: u64) -> Vec<u32> {
    let mut out = Vec::new();
    let mut c = ((1u64 << bits) - 1) / step * step + 1;
    while out.len() < count {
        if c < (1u64 << bits) && is_prime(c) {
            out.push(c as u32);
        }
        c -= step;
    }
    out
}

fn primitive_root(p: u64) -> u64 {
    let (mut n, mut fac, mut f) = (p - 1, Vec::new(), 2u64);
    while f * f <= n {
        if n % f == 0 {
            fac.push(f);
            while n % f == 0 {
                n /= f;
            }
        }
        f += 1;
    }
    if n > 1 {
        fac.push(n);
    }
    (2..p).find(|&g| fac.iter().all(|&q| powmod(g, (p - 1) / q, p) != 1)).expect("generator")
}

/// One prime below 2^31 with its NTT of length `n`. Values are canonical (`< p`).
pub struct Prime {
    pub p: u32,
    pub n: usize,
    pn: u32, // -p^-1 mod 2^32
    r2: u32, // 2^64 mod p
    z: Vec<u32>,  // psi^brv(k), Montgomery form
    zi: Vec<u32>, // inverses, Montgomery form
    ninv_m: u32,  // n^-1, Montgomery form
}

impl Prime {
    pub fn new(p: u32, n: usize) -> Prime {
        let pp = p as u64;
        let mut inv = 1u32; // p^-1 mod 2^32 by Newton
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inv)));
        }
        let r = (1u64 << 32) % pp;
        let r2 = (r * r % pp) as u32;
        let lg = n.trailing_zeros();
        let psi = powmod(primitive_root(pp), (pp - 1) / (2 * n as u64), pp);
        assert_eq!(powmod(psi, n as u64, pp), pp - 1);
        let mut pr = Prime { p, n, pn: inv.wrapping_neg(), r2, z: vec![0; n], zi: vec![0; n], ninv_m: 0 };
        let mut pw = vec![0u64; n];
        let mut c = 1u64;
        for v in pw.iter_mut() {
            *v = c;
            c = c * psi % pp;
        }
        for k in 0..n {
            let b = if lg == 0 { 0 } else { ((k as u32).reverse_bits() >> (32 - lg)) as usize };
            pr.z[k] = pr.to_mont(pw[b] as u32);
            pr.zi[k] = pr.to_mont(powmod(pw[b], pp - 2, pp) as u32);
        }
        pr.ninv_m = pr.to_mont(powmod(n as u64, pp - 2, pp) as u32);
        pr
    }

    /// `a b 2^-32 mod p` for `a b < p 2^32`.
    #[inline(always)]
    pub fn mont(&self, a: u32, b: u32) -> u32 {
        let x = a as u64 * b as u64;
        let m = (x as u32).wrapping_mul(self.pn);
        let t = ((x + m as u64 * self.p as u64) >> 32) as u32;
        if t >= self.p { t - self.p } else { t }
    }

    #[inline(always)]
    pub fn to_mont(&self, a: u32) -> u32 {
        self.mont(a, self.r2)
    }

    #[inline(always)]
    pub fn mul(&self, a: u32, b: u32) -> u32 {
        self.mont(self.mont(a, b), self.r2)
    }

    #[inline(always)]
    pub fn add(&self, a: u32, b: u32) -> u32 {
        let s = a + b;
        if s >= self.p { s - self.p } else { s }
    }

    #[inline(always)]
    pub fn sub(&self, a: u32, b: u32) -> u32 {
        if a >= b { a - b } else { a + self.p - b }
    }

    #[inline(always)]
    pub fn res_i64(&self, x: i64) -> u32 {
        x.rem_euclid(self.p as i64) as u32
    }

    #[inline(always)]
    pub fn res_u64(&self, x: u64) -> u32 {
        (x % self.p as u64) as u32
    }

    /// Forward NTT in place (Cooley-Tukey, bit-reversed evaluation order).
    pub fn fwd(&self, a: &mut [u32]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        let (mut len, mut k) = (n / 2, 1usize);
        while len >= 1 {
            let nb = n / (2 * len);
            for i in 0..nb {
                let w = self.z[k + i];
                let (lo, hi) = a[i * 2 * len..(i + 1) * 2 * len].split_at_mut(len);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let t = self.mont(*y, w);
                    let u = *x;
                    *x = self.add(u, t);
                    *y = self.sub(u, t);
                }
            }
            k += nb;
            len /= 2;
        }
    }

    /// Inverse NTT without the final `n^-1` (Gentleman-Sande).
    pub fn inv_noscale(&self, a: &mut [u32]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        let mut len = 1usize;
        while len < n {
            let nb = n / (2 * len);
            for i in 0..nb {
                let w = self.zi[nb + i];
                let (lo, hi) = a[i * 2 * len..(i + 1) * 2 * len].split_at_mut(len);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let (u, v) = (*x, *y);
                    *x = self.add(u, v);
                    *y = self.mont(self.sub(u, v), w);
                }
            }
            len *= 2;
        }
    }

    pub fn inv(&self, a: &mut [u32]) {
        self.inv_noscale(a);
        for v in a.iter_mut() {
            *v = self.mont(*v, self.ninv_m);
        }
    }
}

/// `floor((x num + 2^(shift-1)) / 2^shift)` for `x < 2^56`, `num < 2^48`.
#[inline(always)]
pub fn round_mul_shift(x: u64, num: u64, shift: u32) -> u64 {
    ((x as u128 * num as u128 + (1u128 << (shift - 1))) >> shift) as u64
}

/// `floor((x 2^32 + floor(q1 / 2)) / q1)` for `x < q1` (two 16-bit long-division steps, 64-bit only).
#[inline(always)]
pub fn round_pow2_div_q1_32(x: u64) -> u64 {
    let a = x << 16;
    let (q0, r0) = (a / Q1M, a % Q1M);
    let b = (r0 << 16) + Q1M / 2;
    (q0 << 16) + b / Q1M
}

/// `floor((x 2^36 + floor(q1 / 2)) / q1)` for `x < q1`.
#[inline(always)]
pub fn round_pow2_div_q1_36(x: u64) -> u64 {
    let a = x << 16;
    let (q0, r0) = (a / Q1M, a % Q1M);
    let b = r0 << 16;
    let (q1, r1) = (b / Q1M, b % Q1M);
    let c = (r1 << 4) + Q1M / 2;
    (((q0 << 16) + q1) << 4) + c / Q1M
}

pub struct Ctx {
    /// NTTs of length 8192 modulo the primes of `QP`.
    pub qp: [Prime; 4],
    /// NTTs of length 4096 modulo the primes of `EP`.
    pub ep: [Prime; 3],
    pub inv_q0_q1: u64,    // Q1[0]^-1 mod Q1[1]
    pub inv_p0_p1: u64,    // PS[0]^-1 mod PS[1]
    pub pinv_q: [u32; 2],  // P^-1 mod Q1[i]
    pub pmod_qp: [u32; 4], // P mod QP[i]
    pub ep_inv01: u64,
    pub ep_inv012: u64,
}

impl Ctx {
    pub fn new() -> Ctx {
        let e = |a: u64, m: u64| powmod(a % m, m - 2, m);
        Ctx {
            qp: [Prime::new(QP[0], 8192), Prime::new(QP[1], 8192), Prime::new(QP[2], 8192), Prime::new(QP[3], 8192)],
            ep: [Prime::new(EP[0], 4096), Prime::new(EP[1], 4096), Prime::new(EP[2], 4096)],
            inv_q0_q1: e(Q1[0] as u64, Q1[1] as u64),
            inv_p0_p1: e(PS[0] as u64, PS[1] as u64),
            pinv_q: [e(PM % Q1[0] as u64, Q1[0] as u64) as u32, e(PM % Q1[1] as u64, Q1[1] as u64) as u32],
            pmod_qp: [(PM % QP[0] as u64) as u32, (PM % QP[1] as u64) as u32, (PM % QP[2] as u64) as u32,
                      (PM % QP[3] as u64) as u32],
            ep_inv01: e(EP[0] as u64, EP[1] as u64),
            ep_inv012: e(EP[0] as u64 * EP[1] as u64 % EP[2] as u64, EP[2] as u64),
        }
    }

    /// Garner CRT of two residues modulo the `Q1` primes into `[0, q1)`.
    #[inline(always)]
    pub fn crt_q1(&self, r0: u32, r1: u32) -> u64 {
        let p1 = Q1[1] as u64;
        let k = ((r1 as u64 + p1 - r0 as u64 % p1) % p1) * self.inv_q0_q1 % p1;
        r0 as u64 + Q1[0] as u64 * k
    }

    /// RNS ModDown: residues of `C mod q1 P` at one coefficient -> residues mod the `Q1` primes of
    /// `round(C / P) mod q1` (`pks._mod_down`).
    #[inline(always)]
    pub fn mod_down(&self, r: [u32; 4]) -> [u32; 2] {
        let (p3, p4) = (PS[0] as u64, PS[1] as u64);
        let k = ((r[3] as u64 + p4 - r[2] as u64 % p4) % p4) * self.inv_p0_p1 % p4;
        let mut cp = (r[2] as u64 + p3 * k) as i64;
        if cp >= ((PM + 1) / 2) as i64 {
            cp -= PM as i64;
        }
        let mut out = [0u32; 2];
        for i in 0..2 {
            let pr = &self.qp[i];
            out[i] = pr.mul(pr.sub(r[i], pr.res_i64(cp)), self.pinv_q[i]);
        }
        out
    }

    /// Centred Garner CRT of three `EP` residues, reduced mod 2^56 (`pks._crt3_mod2`).
    #[inline(always)]
    pub fn crt3_mod56(&self, r0: u32, r1: u32, r2: u32) -> u64 {
        let (p0, p1, p2) = (EP[0] as u64, EP[1] as u64, EP[2] as u64);
        let (r0, r1, r2) = (r0 as u64, r1 as u64, r2 as u64);
        let k1 = ((r1 + p1 - r0 % p1) % p1) * self.ep_inv01 % p1;
        let base = (r0 % p2 + (p0 % p2) * k1 % p2) % p2;
        let k2 = ((r2 + p2 - base) % p2) * self.ep_inv012 % p2;
        let p01 = p0.wrapping_mul(p1);
        let mut x = r0.wrapping_add(p0.wrapping_mul(k1)).wrapping_add(p01.wrapping_mul(k2));
        if k2 > p2 / 2 {
            x = x.wrapping_sub(p01.wrapping_mul(p2));
        }
        x & ((1u64 << 56) - 1)
    }
}

impl Default for Ctx {
    fn default() -> Self {
        Self::new()
    }
}

pub fn ctx() -> &'static Ctx {
    static C: std::sync::OnceLock<Ctx> = std::sync::OnceLock::new();
    C.get_or_init(Ctx::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primes_are_the_reference_ones() {
        assert_eq!(ntt_primes(24, 2, 16384), Q1);
        assert_eq!(ntt_primes(30, 2, 16384), PS);
        assert_eq!(ntt_primes(31, 3, 8192), EP);
    }

    #[test]
    fn ntt_round_trip_and_product() {
        for pr in [Prime::new(Q1[0], 8192), Prime::new(PS[1], 8192), Prime::new(EP[2], 4096)] {
            let n = pr.n;
            let a: Vec<u32> = (0..n).map(|i| ((i as u64 * 2654435761 + 12345) % pr.p as u64) as u32).collect();
            let mut b = vec![0u32; n];
            b[1] = 1; // multiply by X
            let (mut fa, mut fb) = (a.clone(), b);
            pr.fwd(&mut fa);
            pr.fwd(&mut fb);
            let mut c: Vec<u32> = fa.iter().zip(&fb).map(|(&x, &y)| pr.mul(x, y)).collect();
            pr.inv(&mut c);
            assert_eq!(c[0], pr.sub(0, a[n - 1]));
            assert_eq!(&c[1..], &a[..n - 1]);
            pr.inv(&mut fa);
            assert_eq!(fa, a);
        }
    }

    #[test]
    fn rounding_helpers() {
        for x in [0u64, 1, Q1M / 3, Q1M - 1, 123456789012345 % Q1M] {
            assert_eq!(round_pow2_div_q1_32(x) as u128, (((x as u128) << 32) + (Q1M / 2) as u128) / Q1M as u128);
            assert_eq!(round_pow2_div_q1_36(x) as u128, (((x as u128) << 36) + (Q1M / 2) as u128) / Q1M as u128);
        }
    }
}
