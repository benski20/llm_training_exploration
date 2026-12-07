//! Moving work into the page while a conversation runs (MODES.md).
//!
//! A page that starts without the model's weights asks the provider for every linear and takes the masks and
//! check values of those linears from the **remote weight source** (the no-download-masks client, `NDM.md`).
//! As weights arrive (each piece checked against its SHA-256 by the page before it is handed over), linears
//! change state **between passes**:
//!
//! * `set_lin_weights`: the public int8 weights of one linear, now in this module. Changes nothing by itself.
//! * `set_lin_local`: the page computes the linear from now on (`local.rs`: the same bits as the unmasked reply).
//!   Its unused mask rows and its check values are wiped; its row counters only grow.
//! * `set_lin_source`: where a linear the provider still computes gets its masks and check values from:
//!   the remote weight source, or the weights held here (`make_masks`, `make_checks`).
//!
//! What cannot happen, whatever the page does: a mask row masking two vectors (rows are consumed in
//! `trip_prepare` and wiped; counters never rewind; a switch drops rows, it never restores them); a reply used
//! before its checks (`trip_prepare` refuses a linear without check values, so nothing is even sent); a switch
//! in the middle of a pass (refused: a pass sees one state from its first linear to its last).
//! The key/value cache is not touched by a switch: the conversation goes on.

use super::{st, State, ERR_POISONED, ERR_SHAPE};

impl State {
    /// The public int8 weights of linear `li` are in this module.
    pub fn has_w(&self, li: usize) -> bool {
        let lin = &self.lins[li];
        !lin.w.is_empty() || (lin.m * lin.n > 0 && self.weights.len() >= lin.w_off + lin.m * lin.n)
    }

    fn between_passes(&self) -> bool {
        !self.in_pass && !self.pending && !self.pending_local
    }

    /// Hand over the weights of one linear (`m * n` bytes, verified by the page). Once only: the weights a
    /// linear runs on are never replaced.
    pub fn set_lin_weights(&mut self, li: usize, w: Vec<u8>) -> i32 {
        if li >= self.lins.len() || self.has_w(li) || w.len() != self.lins[li].m * self.lins[li].n {
            return ERR_SHAPE;
        }
        self.lins[li].w = w;
        0
    }

    /// From the next pass on the page computes linear `li` itself. `ext`: its weights are held by the page's
    /// local-linear workers, not here. Refused during a pass.
    pub fn set_lin_local(&mut self, li: usize, ext: bool) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if li >= self.lins.len() || !self.between_passes() || !(ext || self.has_w(li)) {
            return ERR_SHAPE;
        }
        let lin = &mut self.lins[li];
        if lin.local {
            return 0;
        }
        lin.drop_masks(); // unused rows and check values: wiped, never handed back, never used
        lin.local = true;
        lin.remote_src = false;
        0
    }

    /// Where linear `li` (computed by the provider) gets its masks and check values: `remote` = the remote
    /// weight source; otherwise the weights held here, and its check values are made now. Rows already in the
    /// ring stay: they are verified single-use rows whichever source made them. Refused during a pass.
    pub fn set_lin_source(&mut self, li: usize, remote: bool) -> i32 {
        if self.poisoned {
            return ERR_POISONED;
        }
        if li >= self.lins.len() || !self.between_passes() || self.lins[li].local || !(remote || self.has_w(li)) {
            return ERR_SHAPE;
        }
        if self.lins[li].remote_src == remote && (remote || !self.lins[li].u.is_empty()) {
            return 0;
        }
        let lin = &mut self.lins[li];
        for v in [&mut lin.u, &mut lin.uw] {
            v.iter_mut().for_each(|x| *x = 0);
            v.clear();
        }
        lin.remote_src = remote;
        if !remote {
            self.make_checks(li);
        }
        0
    }

    /// Stop for good: the remote weight source reported a failed verification. The same state as after a
    /// failed reply check.
    pub fn poison(&mut self) {
        self.pass_abort();
        self.poisoned = true;
    }

    /// Bit 0: local; bit 1: masks and check values from the remote weight source; bit 2: check values present;
    /// bit 3: weights in this module.
    pub fn lin_state(&self, li: usize) -> u32 {
        if li >= self.lins.len() {
            return 0;
        }
        let l = &self.lins[li];
        l.local as u32 | (l.remote_src as u32) << 1 | (!l.u.is_empty() as u32) << 2 | (self.has_w(li) as u32) << 3
    }

    /// Free ring slots of one linear.
    pub fn mask_room_of(&self, li: usize) -> usize {
        if li >= self.lins.len() || self.is_local(li) {
            return 0;
        }
        let l = &self.lins[li];
        l.room(if self.pending && self.stage == li { self.pend_base } else { l.used })
    }

    /// `count` rows of the int8 head from the embedding table held in the module (`derive_head` in pieces, so
    /// that a page can build the head while it keeps answering): `head_begin`, every row once, `head_end`.
    pub fn derive_head_chunk(&mut self, row0: usize, count: usize) -> i32 {
        let (v, h) = (self.cfg.vocab, self.cfg.hidden);
        if self.embed.len() != v * h || row0 + count > v {
            return ERR_SHAPE;
        }
        let e = std::mem::take(&mut self.embed);
        let rc = self.head_rows(row0, &e[row0 * h..(row0 + count) * h]);
        self.embed = e;
        rc
    }
}

/// # Safety
/// `p` from `pgw_alloc(len)`; ownership moves here.
#[no_mangle]
pub unsafe extern "C" fn pgw_set_lin_weights(li: u32, p: *mut u8, len: usize) -> i32 {
    // the allocation was made as u64 words (`pgw_alloc`): copy into a byte vector and free the original
    let w = std::slice::from_raw_parts(p, len).to_vec();
    super::pgw_free(p, len);
    st().set_lin_weights(li as usize, w)
}

#[no_mangle]
pub extern "C" fn pgw_set_lin_local(li: u32, ext: u32) -> i32 {
    st().set_lin_local(li as usize, ext != 0)
}

#[no_mangle]
pub extern "C" fn pgw_set_lin_source(li: u32, remote: u32) -> i32 {
    st().set_lin_source(li as usize, remote != 0)
}

#[no_mangle]
pub extern "C" fn pgw_poison() {
    st().poison();
}

#[no_mangle]
pub extern "C" fn pgw_lin_state(li: u32) -> u32 {
    st().lin_state(li as usize)
}

#[no_mangle]
pub extern "C" fn pgw_mask_room_of(li: u32) -> u32 {
    st().mask_room_of(li as usize) as u32
}

#[no_mangle]
pub extern "C" fn pgw_derive_head_chunk(row0: u32, count: u32) -> i32 {
    st().derive_head_chunk(row0 as usize, count as usize)
}

/// 1 when the int8 head is complete in this module.
#[no_mangle]
pub extern "C" fn pgw_head_ready() -> u32 {
    st().head_ready as u32
}
