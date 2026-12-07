//! A conversation that starts with every linear, the embedding lookup and the LM head remote (masks and check
//! values from a stand-in for the remote weight source) and moves them into the page between passes must give
//! the tokens and the logits of a client that held everything from the start, bit for bit.
use super::dev_shim::HeadRemote;
use super::*;

const DIMS: [(usize, usize); 4] = [(32, 16), (16, 16), (64, 16), (16, 32)];
const CFG: fn() -> Cfg = || Cfg { layers: 1, hidden: 16, inter: 32, heads: 2, kv_heads: 1, head_dim: 8, vocab: 20,
                                  max_pos: 12, eps: 1e-6, a: 12, cap: 27, checks: 7, torch_vec: 16 };

struct Model {
    small: Vec<f32>,
    w: Vec<Vec<u8>>,
    embed: Vec<u16>,
}

fn model() -> Model {
    let sx = SeedExpander::new(&[3u8; 32]).unwrap();
    let nsmall = 3 * 16 + 2 * 12 * 8 + DIMS.iter().map(|d| d.0).sum::<usize>();
    let small: Vec<f32> = sx.random_bytes(nsmall, &[Label::from("s")]).unwrap().iter()
        .map(|&b| 0.01 + b as f32 / 512.0).collect();
    let all: Vec<u8> = sx.random_bytes(DIMS.iter().map(|d| d.0 * d.1).sum(), &[Label::from("w")]).unwrap();
    let mut w = Vec::new();
    let mut off = 0;
    for (m, n) in DIMS {
        w.push(all[off..off + m * n].to_vec());
        off += m * n;
    }
    Model { small, w, embed: (0..20 * 16).map(|i| 0x3e00 + (i as u16 * 37) % 0x200).collect() }
}

fn base(md: &Model, extra_small: &[f32], local: u32) -> State {
    let mut st = State::new(CFG(), &[9u8; 32]);
    st.set_mask_capacity(6);
    assert_eq!(st.set_local(local), 0);
    let mut small = md.small.clone();
    small.extend_from_slice(extra_small);
    st.set_small(small, &[0, 16, 32, 48, 48 + 96]);
    let (mut wo, mut so) = (0usize, 48 + 192);
    for (m, n) in DIMS {
        st.add_linear(m, n, wo, so, None, 128.0 * (n as f64).sqrt());
        wo += m * n;
        so += m;
    }
    st
}

/// The client of today: everything in the module from the start.
fn full(md: &Model) -> State {
    let mut st = base(md, &[], 0);
    st.set_weights(md.w.concat());
    st.set_embed(md.embed.clone());
    st.derive_head();
    for li in 0..4 {
        st.make_checks(li);
    }
    st
}

/// The stand-in for the remote weight source: it holds the weights and returns what the real source returns
/// after its own verification: `(r, W8 r)` rows and `(u, u^T W8)` check values.
struct Source {
    sx: SeedExpander,
    n: u64,
}

impl Source {
    fn masks(&mut self, w: &[u8], m: usize, n: usize, rows: usize) -> (Vec<u32>, Vec<u32>) {
        self.n += 1;
        let r: Vec<u32> = self.sx.ring_uniform(rows * n, 32, &[Label::from("src-r"), Label::from(self.n as i64)]).unwrap()
            .iter().map(|&v| v as u32).collect();
        let mut wr = vec![0u32; rows * m];
        wr_u32(w, m, n, &r, rows, &mut wr);
        (r, wr)
    }

    fn checks(&mut self, w: &[u8], m: usize, n: usize) -> (Vec<u32>, Vec<u32>) {
        self.n += 1;
        let u = self.sx.ring_uniform(7 * m, 32, &[Label::from("src-u"), Label::from(self.n as i64)]).unwrap();
        let w8: Vec<i8> = w.iter().map(|&b| b as i8).collect();
        let uw = freivalds_precompute(&u, 7, &w8, m, n, &RingParams::new(32, 12).unwrap()).unwrap();
        (u.iter().map(|&v| v as u32).collect(), uw.iter().map(|&v| v as u32).collect())
    }
}

fn product(out: &[u8], w: &[u8], m: usize, n: usize, rows: usize) -> Vec<u8> {
    let x: Vec<u32> = out.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut y = vec![0u32; rows * m];
    wr_u32(w, m, n, &x, rows, &mut y);
    y.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn emb(md: &Model, ids: &[u32]) -> Vec<u16> {
    ids.iter().flat_map(|&t| md.embed[t as usize * 16..(t as usize + 1) * 16].to_vec()).collect()
}

/// One pass. `remote_embed`: the rows come from outside the module. `head`: the remote head, or the local one.
fn pass(st: &mut State, md: &Model, ids: &[u32], remote_embed: bool, head: Option<(&mut HeadRemote, &[u8])>) -> (i32, usize) {
    let rc = if remote_embed { st.pass_begin_with(ids, Some(&emb(md, ids))) } else { st.pass_begin(ids) };
    assert_eq!(rc, 0);
    let mut trips = 0;
    loop {
        let li = st.trip_prepare();
        assert!(li >= 0, "prepare {li}");
        if li as usize >= 4 {
            break;
        }
        let (m, n) = DIMS[li as usize];
        let y = product(&st.out, &md.w[li as usize], m, n, ids.len());
        assert_eq!(st.trip_finish(&y), 0);
        trips += 1;
    }
    let tok = match head {
        Some((h, hw)) => {
            assert_eq!(h.prepare(st, ids.len() - 1), 4);
            let y = product(&st.out, hw, 20, 16, 1);
            trips += 1;
            h.finish(st, &y, true)
        }
        None => st.head(),
    };
    (tok, trips)
}

fn bits(st: &State) -> Vec<u32> {
    st.logits.iter().map(|f| f.to_bits()).collect()
}

fn fill(st: &mut State, src: &mut Source, md: &Model, rows: usize) {
    for li in 0..4 {
        if st.lin_state(li) & 3 == 2 {
            let (m, n) = DIMS[li];
            let (r, wr) = src.masks(&md.w[li], m, n, rows);
            assert_eq!(st.import_masks(li, rows, &r, &wr), rows);
        } else {
            st.make_masks(li, rows);
        }
    }
}

#[test]
fn moving_everything_into_the_page_mid_conversation_keeps_every_bit() {
    let md = model();
    // reference: three passes on one conversation
    let mut a = full(&md);
    let mut want = Vec::new();
    let mut ids: Vec<u32> = vec![1, 2, 3];
    for _ in 0..5 {
        for li in 0..4 {
            a.make_masks(li, ids.len());
        }
        let (t, trips) = pass(&mut a, &md, &ids, false, None);
        assert_eq!(trips, 4);
        want.push((t, bits(&a)));
        ids = vec![t as u32];
    }
    let head_w: Vec<u8> = a.head_w8.iter().map(|&q| q as u8).collect();

    // the page that starts with nothing but the small tables and the head's public row scales
    let mut src = Source { sx: SeedExpander::new(&[5u8; 32]).unwrap(), n: 0 };
    let mut b = base(&md, &a.head_scale, 0);
    let scale_off = md.small.len();
    let mut h = HeadRemote::new(&b, scale_off, a.head_wnorm).unwrap();
    for li in 0..4 {
        assert_eq!(b.set_lin_source(li, true), 0);
    }
    // nothing can be sent for a linear without check values, and no mask row is spent trying
    fill(&mut b, &mut src, &md, 3);
    assert_eq!(b.pass_begin_with(&[1, 2, 3], Some(&emb(&md, &[1, 2, 3]))), 0);
    assert_eq!(b.trip_prepare(), ERR_SHAPE);
    assert_eq!(b.lins[0].used, 0);
    b.pass_abort();
    for li in 0..4 {
        let (m, n) = DIMS[li];
        let (u, uw) = src.checks(&md.w[li], m, n);
        assert_eq!(b.import_checks(li, &u, &uw), 0);
    }
    let (u, uw) = src.checks(&head_w, 20, 16);
    assert_eq!(h.import_checks(7, &u, &uw), 0);
    let (r, wr) = src.masks(&head_w, 20, 16, 5);
    assert_eq!(h.import_masks(5, &r, &wr), 5);
    assert_eq!(b.make_masks(0, 1), 0); // no weights here: the module cannot make masks itself
    assert_eq!(b.head(), ERR_SHAPE); // and has no head

    // pass 1: everything remote (4 linears + the head)
    let (t, trips) = pass(&mut b, &md, &[1, 2, 3], true, Some((&mut h, &head_w)));
    assert_eq!((t, trips), (want[0].0, 5));
    assert_eq!(bits(&b), want[0].1);

    // attention weights arrive. Not during a pass:
    fill(&mut b, &mut src, &md, 1);
    assert_eq!(b.pass_begin_with(&[t as u32], Some(&emb(&md, &[t as u32]))), 0);
    assert_eq!(b.set_lin_weights(0, md.w[0].clone()), 0); // handing weights over changes nothing by itself
    assert_eq!(b.set_lin_local(0, false), ERR_SHAPE);
    assert_eq!(b.set_lin_source(2, false), ERR_SHAPE);
    b.pass_abort();
    assert_eq!(b.set_lin_local(1, false), ERR_SHAPE); // no weights for it yet
    assert_eq!(b.set_lin_weights(1, md.w[1].clone()), 0);
    assert_eq!(b.set_lin_weights(1, md.w[1].clone()), ERR_SHAPE); // once only
    let made_before = (b.lins[0].made, b.lins[1].made);
    assert_eq!(b.set_lin_local(0, false), 0);
    assert_eq!(b.set_lin_local(1, false), 0);
    for li in 0..2 {
        let l = &b.lins[li];
        assert!(l.r.is_empty() && l.wr.is_empty() && l.u.is_empty() && l.uw.is_empty());
        assert_eq!(l.used, l.made); // dropped rows are gone for good
        let (m, n) = DIMS[li];
        let (r, wr) = src.masks(&md.w[li], m, n, 1);
        assert_eq!(b.import_masks(li, 1, &r, &wr), 0); // a local linear takes no masks
    }
    assert_eq!((b.lins[0].made, b.lins[1].made), made_before);
    fill(&mut b, &mut src, &md, 1);
    let (t2, trips) = pass(&mut b, &md, &[t as u32], true, Some((&mut h, &head_w)));
    assert_eq!((t2, trips), (want[1].0, 3));
    assert_eq!(bits(&b), want[1].1);

    // down arrives
    assert_eq!(b.set_lin_weights(3, md.w[3].clone()), 0);
    assert_eq!(b.set_lin_local(3, false), 0);
    fill(&mut b, &mut src, &md, 1);
    let (t3, trips) = pass(&mut b, &md, &[t2 as u32], true, Some((&mut h, &head_w)));
    assert_eq!((t3, trips), (want[2].0, 2));
    assert_eq!(bits(&b), want[2].1);

    // gate_up's weights arrive: the provider still computes it; masks and check values now come from here.
    // A source row that is still in the ring is used first (single use, as any row).
    fill(&mut b, &mut src, &md, 1);
    assert_eq!(b.set_lin_weights(2, md.w[2].clone()), 0);
    assert_eq!(b.set_lin_source(2, false), 0);
    assert_eq!(b.lin_state(2), 4 | 8);
    let (u, uw) = src.checks(&md.w[2], 64, 16);
    assert_eq!(b.import_checks(2, &u, &uw), ERR_SHAPE); // no longer a remote-source linear
    assert_eq!(b.make_masks(2, 2), 2);
    let (t4, trips) = pass(&mut b, &md, &[t3 as u32], true, Some((&mut h, &head_w)));
    assert_eq!((t4, trips), (want[3].0, 2));
    assert_eq!(bits(&b), want[3].1);

    // the embedding table arrives: local lookup, and the head is built in pieces and then used
    b.set_embed(md.embed.clone());
    b.head_begin();
    assert_eq!(b.derive_head_chunk(0, 7), 0);
    assert_eq!(b.head(), ERR_SHAPE); // not complete: not used
    assert_eq!(b.derive_head_chunk(7, 13), 0);
    assert_eq!(b.head_end(), 0);
    assert!(b.head_scale.iter().zip(&a.head_scale).all(|(x, y)| x.to_bits() == y.to_bits()));
    let (t5, trips) = pass(&mut b, &md, &[t4 as u32], false, None);
    assert_eq!((t5, trips), (want[4].0, 1));
    assert_eq!(bits(&b), want[4].1);
    assert_eq!(b.position(), 7);
}

#[test]
fn light_mode_starts_with_attention_and_down_local_and_stays_exact() {
    let md = model();
    let mut a = full(&md);
    for li in 0..4 {
        a.make_masks(li, 4);
    }
    let (t, _) = pass(&mut a, &md, &[4, 5, 6], false, None);
    let want = bits(&a);
    let head_w: Vec<u8> = a.head_w8.iter().map(|&q| q as u8).collect();
    let mut src = Source { sx: SeedExpander::new(&[6u8; 32]).unwrap(), n: 0 };
    let mut b = base(&md, &a.head_scale, 0b1011);
    for li in [0, 1, 3] {
        assert_eq!(b.set_lin_weights(li, md.w[li].clone()), 0);
        assert_eq!(b.set_lin_source(li, true), ERR_SHAPE); // a local linear has no source
    }
    assert_eq!(b.set_lin_source(2, true), 0);
    let (u, uw) = src.checks(&md.w[2], 64, 16);
    assert_eq!(b.import_checks(2, &u, &uw), 0);
    let mut h = HeadRemote::new(&b, md.small.len(), a.head_wnorm).unwrap();
    let (u, uw) = src.checks(&head_w, 20, 16);
    assert_eq!(h.import_checks(7, &u, &uw), 0);
    let (r, wr) = src.masks(&head_w, 20, 16, 2);
    assert_eq!(h.import_masks(2, &r, &wr), 2);
    fill(&mut b, &mut src, &md, 3);
    let (tb, trips) = pass(&mut b, &md, &[4, 5, 6], true, Some((&mut h, &head_w)));
    assert_eq!((tb, trips), (t, 2));
    assert_eq!(bits(&b), want);
}

#[test]
fn a_wrong_reply_or_a_failed_source_stops_the_conversation() {
    let md = model();
    let a = full(&md);
    let head_w: Vec<u8> = a.head_w8.iter().map(|&q| q as u8).collect();
    let mut src = Source { sx: SeedExpander::new(&[7u8; 32]).unwrap(), n: 0 };
    let start = |src: &mut Source| {
        let mut b = base(&md, &a.head_scale, 0);
        for li in 0..4 {
            assert_eq!(b.set_lin_source(li, true), 0);
            let (m, n) = DIMS[li];
            let (u, uw) = src.checks(&md.w[li], m, n);
            assert_eq!(b.import_checks(li, &u, &uw), 0);
        }
        let mut h = HeadRemote::new(&b, md.small.len(), a.head_wnorm).unwrap();
        let (u, uw) = src.checks(&head_w, 20, 16);
        assert_eq!(h.import_checks(7, &u, &uw), 0);
        let (r, wr) = src.masks(&head_w, 20, 16, 2);
        assert_eq!(h.import_masks(2, &r, &wr), 2);
        fill(&mut b, src, &md, 2);
        (b, h)
    };
    // one wrong bit in a reply of a linear whose check values came from the source
    let (mut b, _h) = start(&mut src);
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), 0);
    assert_eq!(b.trip_prepare(), 0);
    let mut y = product(&b.out, &md.w[0], 32, 16, 1);
    y[5] ^= 4;
    assert_eq!(b.trip_finish(&y), ERR_FREIVALDS);
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), ERR_POISONED);
    assert_eq!(b.set_lin_local(0, true), ERR_POISONED);
    // one wrong bit in the head's reply: no token, no logits
    let (mut b, mut h) = start(&mut src);
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), 0);
    for li in 0..4 {
        assert_eq!(b.trip_prepare(), li as i32);
        let (m, n) = DIMS[li];
        let y = product(&b.out, &md.w[li], m, n, 1);
        assert_eq!(b.trip_finish(&y), 0);
    }
    assert_eq!(h.prepare(&mut b, 0), 4);
    assert_eq!(h.prepare(&mut b, 0), ERR_SHAPE); // one row at a time
    let mut y = product(&b.out, &head_w, 20, 16, 1);
    y[9] ^= 1;
    assert_eq!(h.finish(&mut b, &y, true), ERR_FREIVALDS);
    assert_eq!(h.prepare(&mut b, 0), ERR_POISONED);
    assert!(b.logits.iter().all(|&f| f == 0.0));
    // the source reports a failed verification: the page poisons the module
    let (mut b, mut h) = start(&mut src);
    b.poison();
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), ERR_POISONED);
    assert_eq!(h.prepare(&mut b, 0), ERR_POISONED);
    // a head row given up with its pass: the mask row is spent, the next one is used
    let (mut b, mut h) = start(&mut src);
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), 0);
    for li in 0..4 {
        assert_eq!(b.trip_prepare(), li as i32);
        let (m, n) = DIMS[li];
        let y = product(&b.out, &md.w[li], m, n, 1);
        assert_eq!(b.trip_finish(&y), 0);
    }
    assert_eq!(h.prepare(&mut b, 0), 4);
    let sent = b.out.clone();
    b.pass_abort();
    h.abort();
    assert_eq!(h.lin.left(), 1);
    fill(&mut b, &mut src, &md, 1);
    assert_eq!(b.pass_begin_with(&[1], Some(&emb(&md, &[1]))), 0);
    for li in 0..4 {
        assert_eq!(b.trip_prepare(), li as i32);
        let (m, n) = DIMS[li];
        let y = product(&b.out, &md.w[li], m, n, 1);
        assert_eq!(b.trip_finish(&y), 0);
    }
    assert_eq!(h.prepare(&mut b, 0), 4);
    assert_ne!(b.out, sent); // the same row under a fresh mask
    let y = product(&b.out, &head_w, 20, 16, 1);
    assert!(h.finish(&mut b, &y, true) >= 0);
}
