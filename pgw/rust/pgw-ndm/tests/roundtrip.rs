//! Client and provider in one process: the masks a client gets equal `W r mod 2^32`; tampering is refused.

use pgw_ndm::provider;
use pgw_ndm::scheme::{ring_rows, unpack_bits, Group, Layout, NdmError, Public, NR, NU, REPLY_BITS};

struct Mat {
    m: usize,
    n: usize,
    w: Vec<i8>, // m_pad x n_pad, zero-padded
}

fn matrix(m: usize, n: usize, lay: Layout, salt: u64) -> Mat {
    let (mp, np) = (lay.m_pad(m), lay.n_pad(n));
    let mut w = vec![0i8; mp * np];
    let mut s = 0x9E3779B97F4A7C15u64 ^ salt;
    for j in 0..m {
        for i in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            w[j * np + i] = ((s >> 33) % 255) as i64 as i8 - 127 + 0;
        }
    }
    Mat { m, n, w }
}

fn provider_side(pb: &Public, mat: &Mat, linear: &str, bodies: &[u8], slots: usize, key: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let lay = pb.lay;
    let (mp, np) = (lay.m_pad(mat.m), lay.n_pad(mat.n));
    let b: Vec<u64> = bodies.chunks_exact(7).map(|c| {
        let mut x = [0u8; 8];
        x[..7].copy_from_slice(c);
        u64::from_le_bytes(x)
    }).collect();
    let mut y = vec![0u64; mp * slots];
    provider::gemm(&mat.w, mp, np, &b, slots, &mut y, 2);
    let a = ring_rows(&pb.a_seed, linear, 0, np / lay.rank());
    let mut op = vec![0u32; mp / lay.pack() * 4 * lay.rank() * NR];
    provider::operand_ntt(&mat.w, np, &a, lay, &mut op, 2);
    let beta = provider::unpack_key(key, lay).expect("key");
    let mut out = vec![0u64; mp * slots];
    provider::reply(&y, slots, &op, &beta, lay, &mut out, 2);
    let mut wire = vec![0u8; (mp * slots * REPLY_BITS).div_ceil(8)];
    unsafe { pgw_ndm::ffi::ndm_pack_reply(out.as_ptr(), out.len(), wire.as_mut_ptr()) };
    assert_eq!(unpack_bits(&wire, out.len(), REPLY_BITS).unwrap(), out);
    // the publisher's hint
    let mut k = pb.k_hat.clone();
    provider::to_mont(&mut k, lay);
    let mut hint = vec![0u8; lay.hint_bytes(mat.m)];
    provider::hint(&op, &k, lay, &mut hint, 2);
    (wire, hint)
}

fn direct(mat: &Mat, np: usize, r: &[u32], rows: usize) -> Vec<u32> {
    let mut out = vec![0u32; rows * mat.m];
    for t in 0..rows {
        for j in 0..mat.m {
            let mut acc = 0u32;
            for i in 0..mat.n {
                acc = acc.wrapping_add((mat.w[j * np + i] as i32 as u32).wrapping_mul(r[t * mat.n + i]));
            }
            out[t * mat.m + j] = acc;
        }
    }
    out
}

fn run(d: usize, m: usize, n: usize, real: usize, checks: usize) {
    let lay = Layout::new(d).unwrap();
    let pb = Public::new("test-model-fingerprint", lay);
    let mat = matrix(m, n, lay, d as u64);
    let (mut g, key) = Group::keygen(&pb, &[7u8; 32]);
    assert_eq!(key.len(), lay.reply_key_bytes());
    let (pend, bodies) = g.request(&pb, "0.qkv", n, real, checks).unwrap();
    assert_eq!(bodies.len(), lay.n_pad(n) * (real + checks) * 7);
    assert_eq!(g.request(&pb, "0.qkv", n, real, checks).err(), Some(NdmError::Reuse));
    let (reply, hint) = provider_side(&pb, &mat, "0.qkv", &bodies, real + checks, &key);
    let (r, wr) = g.finish(&pb, pend, m, &hint, &reply).unwrap();
    assert_eq!(wr, direct(&mat, lay.n_pad(n), &r, real));

    // an exact shift of one reply value (16 = one unit of the mask) is refused by the check slots
    let (pend, bodies) = g.request(&pb, "0.o", n, real, checks).unwrap();
    let (mut reply, hint) = provider_side(&pb, &mat, "0.o", &bodies, real + checks, &key);
    reply[0] = reply[0].wrapping_add(16);
    assert_eq!(g.finish(&pb, pend, m, &hint, &reply).err(), Some(NdmError::Check));

    // other weights, consistently: noise against the pinned hint
    let (pend, bodies) = g.request(&pb, "1.qkv", n, real, checks).unwrap();
    let (_, pinned) = provider_side(&pb, &mat, "1.qkv", &bodies, real + checks, &key);
    let mut other = Mat { m, n, w: mat.w.clone() };
    other.w[3] = other.w[3].wrapping_add(1);
    let (reply, _) = provider_side(&pb, &other, "1.qkv", &bodies, real + checks, &key);
    assert_eq!(g.finish(&pb, pend, m, &pinned, &reply).err(), Some(NdmError::Check));
    let _ = NU;
}

/// Whole 7-byte bodies from the short wire form: the high 32 bits of a mask row's body are zero.
fn expand(short: &[u8], np: usize, real: usize, checks: usize) -> Vec<u8> {
    assert_eq!(short.len(), np * (real * 3 + checks * 7));
    let (a, b) = short.split_at(np * real * 3);
    let mut out = Vec::with_capacity(np * (real + checks) * 7);
    for f in 0..np {
        for u in 0..real {
            out.extend_from_slice(&a[(f * real + u) * 3..(f * real + u + 1) * 3]);
            out.extend_from_slice(&[0u8; 4]);
        }
        out.extend_from_slice(&b[f * checks * 7..(f + 1) * checks * 7]);
    }
    out
}

fn run_short(d: usize, m: usize, n: usize, real: usize, checks: usize) {
    let lay = Layout::new(d).unwrap();
    let pb = Public::new("test-model-fingerprint", lay);
    let mat = matrix(m, n, lay, 77 + d as u64);
    let np = lay.n_pad(n);
    let (mut g, key) = Group::keygen(&pb, &[9u8; 32]);
    let (pend, short) = g.request_short(&pb, "0.qkv", n, real, checks).unwrap();
    assert_eq!(g.request(&pb, "0.qkv", n, real, checks).err(), Some(NdmError::Reuse));
    let bodies = expand(&short, np, real, checks);
    // the mask rows are minus the high bits of pads the provider never sees: not all equal
    assert!(pend.r.iter().any(|&v| v != pend.r[0]));
    let (reply, hint) = provider_side(&pb, &mat, "0.qkv", &bodies, real + checks, &key);
    let (r, wr) = g.finish(&pb, pend, m, &hint, &reply).unwrap();
    assert_eq!(wr, direct(&mat, np, &r, real));

    // the same group key, whole bodies for another matrix: the two forms mix freely
    let (pend, bodies) = g.request(&pb, "0.o", n, real, checks).unwrap();
    let (reply, hint) = provider_side(&pb, &mat, "0.o", &bodies, real + checks, &key);
    let (r, wr) = g.finish(&pb, pend, m, &hint, &reply).unwrap();
    assert_eq!(wr, direct(&mat, np, &r, real));

    // an exact shift is refused by the check slots, as with whole bodies
    let (pend, short) = g.request_short(&pb, "1.o", n, real, checks).unwrap();
    let (mut reply, hint) = provider_side(&pb, &mat, "1.o", &expand(&short, np, real, checks), real + checks, &key);
    reply[0] = reply[0].wrapping_add(16);
    assert_eq!(g.finish(&pb, pend, m, &hint, &reply).err(), Some(NdmError::Check));

    // a provider that fills the missing high bits with anything but zero: the mask rows it gets are not the
    // client's, and the check slots refuse them
    let (pend, short) = g.request_short(&pb, "2.o", n, real, checks).unwrap();
    let mut bodies = expand(&short, np, real, checks);
    bodies[3] = 1; // high bits of feature 0, slot 0
    let (reply, hint) = provider_side(&pb, &mat, "2.o", &bodies, real + checks, &key);
    assert_eq!(g.finish(&pb, pend, m, &hint, &reply).err(), Some(NdmError::Check));

    // other weights, consistently: noise against the pinned hint
    let (pend, short) = g.request_short(&pb, "1.qkv", n, real, checks).unwrap();
    let bodies = expand(&short, np, real, checks);
    let (_, pinned) = provider_side(&pb, &mat, "1.qkv", &bodies, real + checks, &key);
    let mut other = Mat { m, n, w: mat.w.clone() };
    other.w[3] = other.w[3].wrapping_add(1);
    let (reply, _) = provider_side(&pb, &other, "1.qkv", &bodies, real + checks, &key);
    assert_eq!(g.finish(&pb, pend, m, &pinned, &reply).err(), Some(NdmError::Check));
}

#[test]
fn short_bodies_are_exact_and_checked() {
    run_short(64, 256, 192, 5, 14);
    run_short(16, 300, 500, 2, 14);
    run_short(32, 200, 130, 9, 14);
}

#[test]
fn exact_at_64_slots() {
    run(64, 256, 192, 5, 14);
}

#[test]
fn exact_with_padding_at_16_and_32_slots() {
    run(16, 300, 500, 2, 14);
    run(32, 200, 130, 9, 14);
}
