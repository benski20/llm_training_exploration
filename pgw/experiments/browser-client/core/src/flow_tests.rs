//! The pass state machine on a tiny random model with an honest local "provider" (`W8 x_hat mod 2^32`):
//! single-use masks across cancel / retry / new conversation, bounded mask pool, fail-closed checks, sampling.
use super::*;

fn tiny() -> State {
    tiny_local(0)
}

fn tiny_local(local: u32) -> State {
    let cfg = Cfg { layers: 1, hidden: 16, inter: 32, heads: 2, kv_heads: 1, head_dim: 8, vocab: 20, max_pos: 8,
                    eps: 1e-6, a: 12, cap: 27, checks: 7, torch_vec: 16 };
    let mut st = State::new(cfg, &[9u8; 32]);
    st.set_mask_capacity(5);
    assert_eq!(st.set_local(local), 0);
    let sx = SeedExpander::new(&[3u8; 32]).unwrap();
    let dims = [(32usize, 16usize), (16, 16), (64, 16), (16, 32)];
    let nsmall = 3 * 16 + 2 * 8 * 8 + dims.iter().map(|d| d.0).sum::<usize>();
    let small: Vec<f32> = sx.random_bytes(nsmall, &[Label::from("s")]).unwrap().iter()
        .map(|&b| 0.01 + b as f32 / 512.0).collect();
    st.set_small(small, &[0, 16, 32, 48, 48 + 64]);
    let w: Vec<u8> = sx.random_bytes(dims.iter().map(|d| d.0 * d.1).sum(), &[Label::from("w")]).unwrap();
    st.set_weights(w);
    let (mut wo, mut so) = (0usize, 48 + 128);
    for (m, n) in dims {
        st.add_linear(m, n, wo, so, None, 128.0 * (n as f64).sqrt());
        wo += m * n;
        so += m;
    }
    st.set_embed((0..20 * 16).map(|i| 0x3e00 + (i as u16 * 37) % 0x200).collect());
    st.derive_head();
    for li in 0..4 {
        st.make_checks(li);
    }
    st
}

fn provider(st: &State, li: usize, rows: usize) -> Vec<u8> {
    let lin = &st.lins[li];
    let x: Vec<u32> = st.out.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut y = vec![0u32; rows * lin.m];
    wr_u32(&st.weights[lin.w_off..lin.w_off + lin.m * lin.n], lin.m, lin.n, &x, rows, &mut y);
    y.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn run_pass(st: &mut State, ids: &[u32]) -> i32 {
    assert_eq!(st.pass_begin(ids), 0);
    loop {
        let li = st.trip_prepare();
        assert!(li >= 0, "prepare {li}");
        if li as usize >= st.lins.len() {
            break;
        }
        let y = provider(st, li as usize, ids.len());
        assert_eq!(st.trip_finish(&y), 0);
    }
    st.head()
}

fn make(st: &mut State, rows: usize) {
    for li in 0..4 {
        st.make_masks(li, rows);
    }
}

#[test]
fn pass_abort_redo_and_reset_give_the_same_tokens_with_fresh_masks() {
    let mut a = tiny();
    make(&mut a, 5);
    let t1 = run_pass(&mut a, &[1, 2, 3]);
    let t2 = run_pass(&mut a, &[t1 as u32]);
    // the same conversation with an aborted attempt in the middle and refills between passes
    let mut b = tiny();
    make(&mut b, 3);
    assert_eq!(run_pass(&mut b, &[1, 2, 3]), t1);
    assert_eq!(b.pass_begin(&[t1 as u32]), ERR_MASKS);
    make(&mut b, 2);
    assert_eq!(b.pass_begin(&[t1 as u32]), 0);
    assert_eq!(b.trip_prepare(), 0);
    let sent_first = b.out.clone();
    let used_before = b.lins[0].used;
    b.pass_abort();
    assert_eq!(b.lins[0].used, used_before, "the consumed row stays consumed");
    assert_eq!(b.trip_prepare(), ERR_SHAPE);
    assert_eq!(b.pass_begin(&[t1 as u32]), 0);
    assert_eq!(b.trip_prepare(), 0);
    assert_ne!(b.out, sent_first, "the retry is masked with a different row");
    b.pass_abort();
    assert_eq!(b.masks_left(), 0);
    make(&mut b, 4);
    assert_eq!(run_pass(&mut b, &[t1 as u32]), t2);
    assert_eq!(b.position(), 4);
    // a new conversation: same answers, cursors keep growing
    let used = b.lins[2].used;
    b.reset_conversation();
    assert_eq!(b.position(), 0);
    make(&mut b, 5);
    assert_eq!(run_pass(&mut b, &[1, 2, 3]), t1);
    assert!(b.lins[2].used > used);
    // every used mask row is zero in memory
    for l in &b.lins {
        let live: Vec<usize> = (l.used..l.made).map(|i| i % b.mask_cap).collect();
        for slot in (0..b.mask_cap).filter(|s| !live.contains(s)) {
            assert!(l.r[slot * l.n..(slot + 1) * l.n].iter().all(|&v| v == 0));
            assert!(l.wr[slot * l.m..(slot + 1) * l.m].iter().all(|&v| v == 0));
        }
        assert!(live.iter().any(|&slot| l.r[slot * l.n..(slot + 1) * l.n].iter().any(|&v| v != 0)));
    }
}

#[test]
fn mask_capacity_bounds_the_pool() {
    let mut a = tiny(); // capacity 5
    assert_eq!(a.make_masks(0, 4), 4);
    assert_eq!(a.make_masks(0, 4), 1);
    assert_eq!(a.make_masks(0, 4), 0);
    // rows awaiting their reply still occupy their slots
    for li in 1..4 {
        a.make_masks(li, 5);
    }
    assert_eq!(a.pass_begin(&[1, 2]), 0);
    assert_eq!(a.trip_prepare(), 0);
    assert_eq!(a.make_masks(0, 4), 0);
    let y = provider(&a, 0, 2);
    assert_eq!(a.trip_finish(&y), 0);
    assert_eq!(a.make_masks(0, 4), 2);
}

#[test]
fn a_wrong_reply_is_refused_and_poisons() {
    let mut a = tiny();
    make(&mut a, 4);
    assert_eq!(a.pass_begin(&[5]), 0);
    assert_eq!(a.trip_prepare(), 0);
    let mut y = provider(&a, 0, 1);
    y[5] ^= 1;
    assert_eq!(a.trip_finish(&y), ERR_FREIVALDS);
    assert_eq!(a.trip_prepare(), ERR_POISONED);
    assert_eq!(a.pass_begin(&[5]), ERR_POISONED);
}

#[test]
fn sampling() {
    let mut a = tiny();
    make(&mut a, 4);
    let greedy = run_pass(&mut a, &[1, 2]);
    assert_eq!(a.sample(0.0, 1.0, 0, 12345), greedy);
    assert_eq!(a.sample(1.0, 1.0, 1, u64::MAX), greedy, "top-k 1 is greedy");
    assert_eq!(a.sample(1.0, 1e-9, 0, u64::MAX), greedy, "a tiny nucleus is greedy");
    let mut seen = std::collections::BTreeSet::new();
    for i in 0..2000u64 {
        let t = a.sample(50.0, 1.0, 0, i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        assert!((0..20).contains(&t));
        seen.insert(t);
    }
    assert!(seen.len() > 10, "a hot temperature spreads over the vocabulary");
}

/// The streaming path (weights and embeddings not kept in the module, masks from a mask worker) gives the
/// same tokens as the in-memory path.
#[test]
fn streaming_path_equals_in_memory_path() {
    let mut a = tiny();
    make(&mut a, 5);
    let t1 = run_pass(&mut a, &[1, 2, 3]);
    let t2 = run_pass(&mut a, &[t1 as u32]);

    let mut b = tiny();
    let weights = std::mem::take(&mut b.weights);
    let embed = std::mem::take(&mut b.embed);
    let h = b.cfg.hidden;
    b.head_begin();
    assert_eq!(b.head_end(), ERR_SHAPE, "every row is needed");
    for (k, rows) in embed.chunks(3 * h).enumerate() {
        assert_eq!(b.head_rows(k * 3, rows), 0);
    }
    assert_eq!(b.head_end(), 0);
    assert_eq!(b.head_wnorm, a.head_wnorm);
    assert_eq!(b.make_masks(0, 2), 0, "no weights here");
    let mut gen = MaskGen::new(&[5u8; 32], 4);
    for li in 0..4 {
        let (m, n, off) = (b.lins[li].m, b.lins[li].n, b.lins[li].w_off);
        let w = &weights[off..off + m * n];
        assert_eq!(b.make_checks_with(li, w), 0);
        for rows in [3usize, 1] {
            let (mut r, mut wr) = (vec![0u32; rows * n], vec![0u32; rows * m]);
            assert_eq!(gen.make(li, rows, m, n, w, &mut r, &mut wr), 0);
            assert_eq!(b.import_masks(li, rows, &r, &wr), rows);
        }
        assert_eq!(b.import_masks(li, 2, &vec![0; 2 * n], &vec![0; 2 * m]), 0, "all or nothing when the ring is full");
    }
    assert_eq!(b.mask_room(), 1);
    let rows_of = |ids: &[u32]| -> Vec<u16> { ids.iter().flat_map(|&i| embed[i as usize * h..(i as usize + 1) * h].to_vec()).collect() };
    let pass = |b: &mut State, ids: &[u32]| -> i32 {
        assert_eq!(b.pass_begin(ids), ERR_SHAPE, "no embedding table here");
        assert_eq!(b.pass_begin_with(ids, Some(&rows_of(ids))), 0);
        loop {
            let li = b.trip_prepare();
            if li as usize >= b.lins.len() {
                break;
            }
            let lin = &b.lins[li as usize];
            let x: Vec<u32> = b.out.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut y = vec![0u32; ids.len() * lin.m];
            wr_u32(&weights[lin.w_off..lin.w_off + lin.m * lin.n], lin.m, lin.n, &x, ids.len(), &mut y);
            let y: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(b.trip_finish(&y), 0);
        }
        b.head()
    };
    assert_eq!(pass(&mut b, &[1, 2, 3]), t1);
    assert_eq!(pass(&mut b, &[t1 as u32]), t2);
    assert_eq!(a.logits, b.logits);
}

#[test]
fn mask_workers_never_repeat_a_row() {
    let w = vec![1u8; 4 * 6];
    let mut g = MaskGen::new(&[5u8; 32], 2);
    let (mut r1, mut r2, mut wr) = (vec![0u32; 12], vec![0u32; 12], vec![0u32; 8]);
    assert_eq!(g.make(0, 2, 4, 6, &w, &mut r1, &mut wr), 0);
    assert_eq!(g.make(0, 2, 4, 6, &w, &mut r2, &mut wr), 0);
    assert_ne!(r1, r2);
    assert_ne!(r1[..6], r1[6..]);
    let mut other = MaskGen::new(&[6u8; 32], 2);
    let mut r3 = vec![0u32; 12];
    assert_eq!(other.make(0, 2, 4, 6, &w, &mut r3, &mut wr), 0);
    assert_ne!(r1, r3, "another worker has another seed");
    assert_eq!(wr[0], r3[..6].iter().fold(0u32, |a, &v| a.wrapping_add(v)));
}

/// Local linears (the page computes qkv, o and down itself; the provider only gate_up): same tokens, same
/// logits, a quarter of the trips, masks only for the remote linear.
#[test]
fn local_linears_give_the_same_tokens_with_fewer_trips() {
    let mut a = tiny();
    make(&mut a, 5);
    let t1 = run_pass(&mut a, &[1, 2, 3]);
    let t2 = run_pass(&mut a, &[t1 as u32]);
    let mut b = tiny_local(11);
    assert_eq!(b.set_local(0), ERR_SHAPE, "fixed once the linears exist");
    make(&mut b, 5);
    assert_eq!(b.masks_left(), 5);
    assert!(b.lins[0].r.is_empty() && b.lins[0].u.is_empty() && !b.lins[2].r.is_empty());
    let mut trips = 0;
    assert_eq!(b.pass_begin(&[1, 2, 3]), 0);
    loop {
        let li = b.trip_prepare();
        assert!(li >= 0);
        if li as usize >= b.lins.len() {
            break;
        }
        assert_eq!(li, 2, "only gate_up leaves the page");
        trips += 1;
        let y = provider(&b, 2, 3);
        assert_eq!(b.trip_finish(&y), 0);
    }
    assert_eq!(trips, 1);
    assert_eq!(b.head(), t1);
    assert_eq!(run_pass(&mut b, &[t1 as u32]), t2);
    assert_eq!(a.logits, b.logits);
    // a wrong gate_up reply is still refused
    assert_eq!(b.pass_begin(&[4]), 0);
    assert_eq!(b.trip_prepare(), 2);
    let mut y = provider(&b, 2, 1);
    y[9] ^= 4;
    assert_eq!(b.trip_finish(&y), ERR_FREIVALDS);
    assert_eq!(b.trip_prepare(), ERR_POISONED);
}

/// Local linears with the weights outside the module (large models): the page's local-linear workers compute
/// `W8 xq` on ranges of output rows; the tokens and logits are the same.
#[test]
fn external_local_linears_equal_in_module_ones() {
    let mut a = tiny_local(11);
    make(&mut a, 5);
    let t1 = run_pass(&mut a, &[1, 2, 3]);
    let t2 = run_pass(&mut a, &[t1 as u32]);

    let mut b = tiny_local(11);
    let weights = std::mem::take(&mut b.weights);
    let embed = std::mem::take(&mut b.embed);
    let h = b.cfg.hidden;
    b.head_begin();
    assert_eq!(b.head_rows(0, &embed), 0);
    assert_eq!(b.head_end(), 0);
    let mut gen = MaskGen::new(&[5u8; 32], 4);
    let (m, n, off) = (b.lins[2].m, b.lins[2].n, b.lins[2].w_off);
    assert_eq!(b.make_checks_with(2, &weights[off..off + m * n]), 0);
    let (mut r, mut wr) = (vec![0u32; 5 * n], vec![0u32; 5 * m]);
    assert_eq!(gen.make(2, 5, m, n, &weights[off..off + m * n], &mut r, &mut wr), 0);
    assert_eq!(b.import_masks(2, 5, &r, &wr), 5);
    let pass = |b: &mut State, ids: &[u32]| -> i32 {
        let rows: Vec<u16> = ids.iter().flat_map(|&i| embed[i as usize * h..(i as usize + 1) * h].to_vec()).collect();
        assert_eq!(b.pass_begin_with(ids, Some(&rows)), 0);
        loop {
            let li = b.trip_prepare();
            assert!(li >= 0);
            let li = li as usize;
            if li >= b.lins.len() {
                break;
            }
            let (m, n, off) = (b.lins[li].m, b.lins[li].n, b.lins[li].w_off);
            let w = &weights[off..off + m * n];
            if b.pending_local {
                assert_ne!(li, 2);
                assert_eq!(b.trip_prepare(), ERR_SHAPE, "one step at a time");
                assert_eq!(b.trip_finish(&[]), ERR_SHAPE);
                let xq: Vec<i16> = b.out.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
                // two "workers", each with a range of the output rows
                let cut = m / 3;
                let mut yq = vec![0i32; ids.len() * m];
                for t in 0..ids.len() {
                    local::w8_xq(&w[..cut * n], cut, n, &xq[t * n..(t + 1) * n], &mut yq[t * m..t * m + cut]);
                    local::w8_xq(&w[cut * n..], m - cut, n, &xq[t * n..(t + 1) * n], &mut yq[t * m + cut..(t + 1) * m]);
                }
                assert_eq!(b.local_finish_ext(&yq[1..]), ERR_SHAPE);
                assert_eq!(b.local_finish_ext(&yq), 0);
            } else {
                assert_eq!(li, 2);
                let x: Vec<u32> = b.out.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let mut y = vec![0u32; ids.len() * m];
                wr_u32(w, m, n, &x, ids.len(), &mut y);
                let y: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
                assert_eq!(b.local_finish_ext(&[]), ERR_SHAPE);
                assert_eq!(b.trip_finish(&y), 0);
            }
        }
        b.head()
    };
    assert_eq!(pass(&mut b, &[1, 2, 3]), t1);
    assert_eq!(pass(&mut b, &[t1 as u32]), t2);
    assert_eq!(a.logits, b.logits);
}

/// A model whose LM head is not its embedding table: the head comes as int8 rows with its scales. Handing over
/// the derived head that way changes nothing; a different head gives that head's logits, not the embeddings'.
#[test]
fn an_untied_head_is_used_instead_of_the_embeddings() {
    let mut a = tiny();
    make(&mut a, 5);
    let ta = run_pass(&mut a, &[1, 2, 3]);
    let (v, h) = (a.cfg.vocab, a.cfg.hidden);
    let hand_over = |w8: &[i8], scale: &[f32]| -> State {
        let mut b = tiny();
        make(&mut b, 5);
        let off = b.small.len();
        b.small.extend_from_slice(scale);
        let bytes: Vec<u8> = w8.iter().map(|&q| q as u8).collect();
        b.head_begin();
        assert_eq!(b.head_rows_i8(0, &bytes[..7 * h]), 0);
        assert_eq!(b.head_rows(7, &vec![0u16; h]), ERR_SHAPE, "one kind of head per model");
        assert_eq!(b.head_rows_i8(7, &bytes[7 * h..]), 0);
        assert_eq!(b.head_end(), ERR_SHAPE, "the scales are needed");
        assert_eq!(b.head_scale_from_small(off + 1), ERR_SHAPE);
        assert_eq!(b.head_scale_from_small(off), 0);
        assert_eq!(b.head_end(), 0);
        b
    };
    let mut b = hand_over(&a.head_w8, &a.head_scale);
    assert_eq!(b.head_wnorm, a.head_wnorm);
    assert_eq!(run_pass(&mut b, &[1, 2, 3]), ta);
    assert_eq!(a.logits, b.logits);

    // a head of its own: row j is the embeddings' row v-1-j, with other scales
    let w8: Vec<i8> = (0..v).rev().flat_map(|j| a.head_w8[j * h..(j + 1) * h].to_vec()).collect();
    let scale: Vec<f32> = (0..v).map(|j| 0.5 + j as f32).collect();
    let mut c = hand_over(&w8, &scale);
    run_pass(&mut c, &[1, 2, 3]);
    for j in 0..v {
        let want = (a.logits[v - 1 - j] as f64 / a.head_scale[v - 1 - j] as f64 * scale[j] as f64) as f32;
        assert!((c.logits[j] - want).abs() <= want.abs() * 1e-5, "row {j}: {} vs {want}", c.logits[j]);
    }
    assert_ne!(a.logits, c.logits);
}

/// The final norm against torch itself: `tools/check_final_norm.py` writes rows, weights and torch's
/// `rms_norm` of them (several lengths, with and without a remainder) and runs this test with
/// `PGW_NORM_VECTORS=<file>` and `PGW_NORM_LANES` (default 8). Without the variable there is nothing to check.
#[test]
fn final_norm_equals_torch_on_recorded_rows() {
    let Ok(path) = std::env::var("PGW_NORM_VECTORS") else { return };
    let vec: usize = std::env::var("PGW_NORM_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let b = std::fs::read(&path).expect("vectors file");
    let f = |s: &[u8]| -> Vec<f32> { s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let (mut at, mut rows, mut bad) = (0, 0u32, Vec::new());
    while at < b.len() {
        let n = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
        at += 4;
        let (x, w, y) = (f(&b[at..at + 4 * n]), f(&b[at + 4 * n..at + 8 * n]), f(&b[at + 8 * n..at + 12 * n]));
        at += 12 * n;
        let mut o = vec![0f32; n];
        crate::float::torch_rms_norm_row(&x, &w, 1e-6, vec, &mut o);
        rows += 1;
        if o.iter().zip(&y).any(|(a, b)| a.to_bits() != b.to_bits()) {
            bad.push(n);
        }
    }
    println!("final norm: {rows} rows checked with {vec} lanes, {} differ", bad.len());
    assert!(rows > 0 && bad.is_empty(), "rows of these lengths differ from torch: {bad:?}");
}
