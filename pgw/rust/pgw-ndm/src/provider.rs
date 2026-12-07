//! Provider and publisher kernels (both hold the public int8 weights): the GEMM on ciphertext bodies, the
//! key-switch operand of a block of rows, the hint (publisher) and the key switch (provider).
//!
//! The provider sees bodies and a reply key, never a secret. Reference: `nd_masks.py` (`switched_operand`,
//! `build_hint`, `provider_gemm`, `provider_reply`), bit for bit.

use crate::arith::{ctx, round_mul_shift, round_pow2_div_q1_36, Q1M, QP_BITS};
use crate::scheme::{unpack_bits, Layout, M56, NR, NU};

/// Run `f(block index, block output)` over the equal chunks of `out`, on `threads` threads (1 on wasm).
pub fn par_blocks<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], chunk: usize, threads: usize, f: F) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let n = out.len() / chunk.max(1);
        let threads = threads.clamp(1, n.max(1));
        if threads > 1 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let cells: Vec<std::sync::Mutex<Option<&mut [T]>>> =
                out.chunks_mut(chunk).map(|c| std::sync::Mutex::new(Some(c))).collect();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= cells.len() {
                            break;
                        }
                        let c = cells[i].lock().unwrap().take().unwrap();
                        f(i, c);
                    });
                }
            });
            return;
        }
    }
    let _ = threads;
    for (i, c) in out.chunks_mut(chunk).enumerate() {
        f(i, c);
    }
}

/// `y = W b mod 2^56`: `w` is `m x n` int8, `b` is `n x slots`, `y` is `m x slots`.
pub fn gemm(w: &[i8], m: usize, n: usize, b: &[u64], slots: usize, y: &mut [u64], threads: usize) {
    assert!(w.len() == m * n && b.len() == n * slots && y.len() == m * slots);
    let rows_per = 16usize;
    par_blocks(y, rows_per * slots, threads, |bi, yb| {
        for (jj, yr) in yb.chunks_mut(slots).enumerate() {
            let j = bi * rows_per + jj;
            yr.iter_mut().for_each(|v| *v = 0);
            for (i, &wv) in w[j * n..(j + 1) * n].iter().enumerate() {
                if wv == 0 {
                    continue;
                }
                let wv = wv as i64 as u64;
                for (o, &x) in yr.iter_mut().zip(&b[i * slots..(i + 1) * slots]) {
                    *o = o.wrapping_add(wv.wrapping_mul(x));
                }
            }
            yr.iter_mut().for_each(|v| *v &= M56);
        }
    });
}

/// The switched operand of one output row in the layout the key switch reads:
/// `hs[l * d + u] = round(q1 H[l][u] / 2^56) mod q1`, `H = w A` over the module (`nd_masks.switched_operand`).
///
/// `H[l][u] = g[rank u - l]` (negacyclic) with the correlation `g[p] = sum_C sum_k w[rank C + k] a_C[p + k]`.
fn operand_row(w: &[i8], a_ring: &[u64], lay: Layout, g: &mut [u64], hs: &mut [u64]) {
    let (rank, d) = (lay.rank(), lay.d);
    g.iter_mut().for_each(|v| *v = 0);
    // blocks of 512 coefficients: the block of `g` and the stretch of `a` it reads stay in the first-level cache
    const BLK: usize = 512;
    for (cb, wc) in w.chunks(rank).enumerate() {
        let a = &a_ring[cb * NU..(cb + 1) * NU];
        if wc.iter().all(|&v| v == 0) {
            continue;
        }
        for p0 in (0..NU).step_by(BLK) {
            let gb = &mut g[p0..p0 + BLK];
            for (k, &wv) in wc.iter().enumerate() {
                if wv == 0 {
                    continue;
                }
                let wv = wv as i64 as u64;
                // g[p] += w a[p + k] while p + k < 4096; past the end the ring wraps with a sign
                let split = (NU - k).clamp(p0, p0 + BLK) - p0;
                for (o, &x) in gb[..split].iter_mut().zip(&a[p0 + k..]) {
                    *o = o.wrapping_add(wv.wrapping_mul(x));
                }
                if split < BLK {
                    for (o, &x) in gb[split..].iter_mut().zip(&a[p0 + split + k - NU..]) {
                        *o = o.wrapping_sub(wv.wrapping_mul(x));
                    }
                }
            }
        }
    }
    for l in 0..rank {
        for u in 0..d {
            let v = if rank * u >= l { g[rank * u - l] } else { 0u64.wrapping_sub(g[NU - l]) };
            hs[l * d + u] = round_mul_shift(v & M56, Q1M, 56) % Q1M;
        }
    }
}

/// The key-switch operand of whole blocks of rows, in the NTT domain modulo the four key-switching primes:
/// `out` is `(blocks, 4, rank, 8192)`. `w` is `blocks * pack` rows of `n_pad` int8 (zero-padded), `a_ring`
/// the matrix's `n_pad / rank` public ring elements.
pub fn operand_ntt(w: &[i8], n_pad: usize, a_ring: &[u64], lay: Layout, out: &mut [u32], threads: usize) {
    let c = ctx();
    let (rank, pack, d) = (lay.rank(), lay.pack(), lay.d);
    let per = 4 * rank * NR;
    assert!(n_pad % rank == 0 && a_ring.len() == n_pad / rank * NU && w.len() % (pack * n_pad) == 0);
    assert!(out.len() == w.len() / (pack * n_pad) * per);
    par_blocks(out, per, threads, |b, ob| {
        let mut g = vec![0u64; NU];
        let mut hs = vec![0u64; pack * NU];
        for j in 0..pack {
            let row = &w[(b * pack + j) * n_pad..(b * pack + j + 1) * n_pad];
            operand_row(row, a_ring, lay, &mut g, &mut hs[j * NU..(j + 1) * NU]);
        }
        for l in 0..rank {
            for i in 0..4 {
                let pr = &c.qp[i];
                let dst = &mut ob[(i * rank + l) * NR..(i * rank + l + 1) * NR];
                for u in 0..d {
                    for j in 0..pack {
                        let v = hs[j * NU + l * d + u];
                        // centred lift, then the residue
                        dst[pack * u + j] = if v >= (Q1M + 1) / 2 { pr.res_i64(v as i64 - Q1M as i64) } else { pr.res_u64(v) };
                    }
                }
                pr.fwd(dst);
            }
        }
    });
}

/// `sum_l a_l b_l` then the inverse NTT, for prime `i`: `a` is `(rank, 8192)` plain, `b` Montgomery form.
fn sum_products(i: usize, a: &[u32], b_mont: &[u32], rank: usize, acc: &mut [u32]) {
    let pr = &ctx().qp[i];
    let mut wide = vec![0u64; NR];
    for l in 0..rank {
        for ((o, &x), &y) in wide.iter_mut().zip(&a[l * NR..(l + 1) * NR]).zip(&b_mont[l * NR..(l + 1) * NR]) {
            *o += pr.mont(x, y) as u64;
        }
    }
    for (o, &v) in acc.iter_mut().zip(&wide) {
        *o = pr.res_u64(v);
    }
    pr.inv(acc);
}

/// `(4, rank, 8192)` plain residues -> Montgomery form (what [`hint`] and [`reply`] take as the second factor).
pub fn to_mont(vals: &mut [u32], lay: Layout) {
    let per = lay.rank() * NR;
    for i in 0..4 {
        let pr = &ctx().qp[i];
        for v in vals[i * per..(i + 1) * per].iter_mut() {
            *v = pr.to_mont(*v);
        }
    }
}

/// A reply key from its wire form to `(4, rank, 8192)` residues in Montgomery form. `None`: wrong length or
/// a residue that is not below its prime.
pub fn unpack_key(wire: &[u8], lay: Layout) -> Option<Vec<u32>> {
    let per = lay.rank() * NR;
    if wire.len() != lay.reply_key_bytes() {
        return None;
    }
    let mut out = vec![0u32; 4 * per];
    let mut off = 0usize;
    for i in 0..4 {
        let nb = per * QP_BITS[i] as usize / 8;
        let vals = unpack_bits(&wire[off..off + nb], per, QP_BITS[i] as usize)?;
        off += nb;
        let pr = &ctx().qp[i];
        for (o, &v) in out[i * per..(i + 1) * per].iter_mut().zip(&vals) {
            if v >= pr.p as u64 {
                return None;
            }
            *o = pr.to_mont(v as u32);
        }
    }
    Some(out)
}

/// Publisher: the public hint of whole blocks, `c1 = round(sum_l A~_l k_l / P) mod q1` in pks-v3's stored
/// form (`blocks x 2 x 8192 x 3` bytes). `op` from [`operand_ntt`], `k_mont` the public `a`-parts.
pub fn hint(op: &[u32], k_mont: &[u32], lay: Layout, out: &mut [u8], threads: usize) {
    let c = ctx();
    let rank = lay.rank();
    let per = 4 * rank * NR;
    assert!(op.len() % per == 0 && out.len() == op.len() / per * 2 * NR * 3 && k_mont.len() == per);
    // N^-1 2^32 mod p: the stored (Montgomery, pre-scaled) form
    let scale: Vec<u32> = (0..2).map(|i| {
        let p = c.qp[i].p as u64;
        (crate::arith::powmod(NR as u64, p - 2, p) * ((1u64 << 32) % p) % p) as u32
    }).collect();
    par_blocks(out, 2 * NR * 3, threads, |b, ob| {
        let o = &op[b * per..(b + 1) * per];
        let mut res = [vec![0u32; NR], vec![0u32; NR], vec![0u32; NR], vec![0u32; NR]];
        for i in 0..4 {
            sum_products(i, &o[i * rank * NR..(i + 1) * rank * NR], &k_mont[i * rank * NR..(i + 1) * rank * NR], rank, &mut res[i]);
        }
        let mut c1 = [vec![0u32; NR], vec![0u32; NR]];
        for z in 0..NR {
            let r = c.mod_down([res[0][z], res[1][z], res[2][z], res[3][z]]);
            c1[0][z] = r[0];
            c1[1][z] = r[1];
        }
        for i in 0..2 {
            let pr = &c.qp[i];
            pr.fwd(&mut c1[i]);
            for z in 0..NR {
                let v = pr.mul(c1[i][z], scale[i]);
                ob[(i * NR + z) * 3..(i * NR + z) * 3 + 3].copy_from_slice(&v.to_le_bytes()[..3]);
            }
        }
    });
}

/// Provider: modulus switch, pack, key switch with the client's reply key, round to 36 bits.
/// `y` is `(blocks * pack) x slots` (mod 2^56), `op` the blocks' operand, `beta_mont` from [`unpack_key`];
/// `out` gets `(blocks * pack) x slots` values below 2^36.
pub fn reply(y: &[u64], slots: usize, op: &[u32], beta_mont: &[u32], lay: Layout, out: &mut [u64], threads: usize) {
    let c = ctx();
    let (rank, pack) = (lay.rank(), lay.pack());
    let per = 4 * rank * NR;
    assert!(slots >= 1 && slots <= lay.d && y.len() == out.len() && y.len() % (pack * slots) == 0);
    assert!(op.len() == y.len() / (pack * slots) * per && beta_mont.len() == per);
    par_blocks(out, pack * slots, threads, |b, ob| {
        let o = &op[b * per..(b + 1) * per];
        let mut body = vec![0u64; NR];
        for j in 0..pack {
            for u in 0..slots {
                body[pack * u + j] = round_mul_shift(y[(b * pack + j) * slots + u] & M56, Q1M, 56) % Q1M;
            }
        }
        let mut res = [vec![0u32; NR], vec![0u32; NR], vec![0u32; NR], vec![0u32; NR]];
        for i in 0..4 {
            let pr = &c.qp[i];
            sum_products(i, &o[i * rank * NR..(i + 1) * rank * NR], &beta_mont[i * rank * NR..(i + 1) * rank * NR], rank,
                         &mut res[i]);
            for z in 0..NR {
                res[i][z] = pr.sub(pr.mul(pr.res_u64(body[z]), c.pmod_qp[i]), res[i][z]);
            }
        }
        for u in 0..slots {
            for j in 0..pack {
                let z = pack * u + j;
                let r = c.mod_down([res[0][z], res[1][z], res[2][z], res[3][z]]);
                ob[j * slots + u] = round_pow2_div_q1_36(c.crt_q1(r[0], r[1])) & ((1 << 36) - 1);
            }
        }
    });
}

/// `M x_hat mod 2^32` for `rows` masked rows (the online product of the embedding lookup): `w` is `m x n`
/// int8, `x` is `rows x n`, `y` is `rows x m`.
pub fn apply32(w: &[i8], m: usize, n: usize, x: &[u32], rows: usize, y: &mut [u32], threads: usize) {
    assert!(w.len() == m * n && x.len() == rows * n && y.len() == rows * m);
    // by output row j: y[t, j] = w[j, :] . x[t, :]
    let mut cols = vec![0u32; m * rows];
    par_blocks(&mut cols, rows * 64, threads, |bi, cb| {
        for (jj, c) in cb.chunks_mut(rows).enumerate() {
            let wr = &w[(bi * 64 + jj) * n..(bi * 64 + jj + 1) * n];
            for (t, o) in c.iter_mut().enumerate() {
                let mut acc = 0u32;
                for (&wv, &xv) in wr.iter().zip(&x[t * n..(t + 1) * n]) {
                    acc = acc.wrapping_add((wv as i32 as u32).wrapping_mul(xv));
                }
                *o = acc;
            }
        }
    });
    for j in 0..m {
        for t in 0..rows {
            y[t * m + j] = cols[j * rows + t];
        }
    }
}
