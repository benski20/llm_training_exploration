//! Striping: one lane session over several TLS connections (opt-in on both ends, TCP+TLS only).
//!
//! A path may carry more over several TCP connections than over one (a per-flow rate limit). A striped
//! session is the connection that presented the ticket (the *primary*) plus up to [`MAX_STRIPES`] - 1
//! further TLS connections to the same listener (same server certificate checks, same client certificate).
//! A message body (a `call` or `multi` request body; an OK reply body) of `len` bytes is cut into
//! `count` contiguous parts, one per connection, sent at the same time and written by the receiver
//! straight into the message's place. `count` and the part sizes are a public function of `len` and of
//! the session's settings ([`part_count`], [`part_range`]): nothing about the content.
//!
//! Set-up (after a successful `open` on the primary, only when the service's ticket offered `stripes`):
//!
//! ```text
//! primary ->  `stripe` frame (kind 5): linear = connections wanted (2..=8), deadline_ms = threshold bytes
//!                                      (0 = the service's default), no body
//! primary <-  OK reply with a 40-byte body: 32-byte join secret, u16 connections granted (2..=wanted),
//!             u16 reserved (0), u32 threshold;   or `Fallback` (no striping here: the connection stays as it is)
//! conn i  ->  (new TLS connection, i = 1..granted-1) `join` frame (kind 6): linear = i, body = the join secret
//! conn i  <-  OK reply (no body), or a fatal refusal
//! ```
//!
//! The join secret is random, sent only inside the primary's TLS session, good for this one session and
//! for one connection per index, within the listener's open timeout. A joining connection must present
//! the client certificate the primary presented (or none if it presented none). It never carries a frame
//! of its own: only parts of the primary's messages.
//!
//! Frames of a striped session (requests and OK replies with a body; refusals are unchanged):
//!
//! ```text
//! primary:  the 48-byte request header / 40-byte reply header (unchanged; body_len = the whole body)
//!           part header 0 (32 B), part 0
//! conn i:   part header i (32 B), part i            (i = 1..count-1; count = 1: the primary alone)
//!
//! part header:  0 [u8;4] magic b"PGWP"   4 u8 index   5 u8 count   6 u16 reserved (0)
//!               8 u32 total body length  12 u32 this part's length  16 [u8;16] request id
//! ```
//!
//! The receiver checks every part header against the frame header (request id, total length), the
//! session (count at most its connections) and [`part_range`] (the part's length); anything else, a
//! connection that closes or a stall fails the whole frame and closes every connection of the session,
//! as a dropped single connection does. Trips stay strictly one after the other (one frame in flight per
//! session); every byte is covered by the TLS session of the connection that carried it.

/// Part header magic (`b"PGWP"`).
pub const PART_MAGIC: [u8; 4] = *b"PGWP";
/// Size of a [`PartHeader`] on the wire.
pub const PART_HEADER_LEN: usize = 32;
/// Most connections of one striped session (the primary included).
pub const MAX_STRIPES: u16 = 8;
/// Length of the join secret.
pub const JOIN_SECRET_LEN: usize = 32;
/// Body of an OK reply to a `stripe` frame: secret, u16 granted, u16 reserved, u32 threshold.
pub const STRIPE_REPLY_LEN: usize = JOIN_SECRET_LEN + 8;
/// Default threshold in bytes: a body smaller than this goes on the primary alone (see [`part_count`]).
pub const DEFAULT_THRESHOLD: u32 = 24 << 10;
/// Smallest threshold a session accepts (smaller parts are all header and wake-up).
pub const MIN_THRESHOLD: u32 = 64;

/// The threshold a session uses for a requested one (0 = the default).
pub fn effective_threshold(requested: u32) -> u32 {
    if requested == 0 {
        DEFAULT_THRESHOLD
    } else {
        requested.max(MIN_THRESHOLD)
    }
}

/// Connections a body of `len` bytes is cut over in a session of `conns` connections with `threshold`:
/// one below the threshold, then one per half threshold, at most `conns`
/// (`clamp(floor(2 * len / threshold), 1, conns)`). A public function of the length.
pub fn part_count(len: usize, threshold: u32, conns: usize) -> usize {
    let t = threshold.max(2) as u64;
    ((2 * len as u64 / t) as usize).clamp(1, conns.max(1))
}

/// Byte range `[start, end)` of part `index` of `count` contiguous parts of `len` bytes: equal sizes, the
/// first `len % count` parts one byte longer.
pub fn part_range(len: usize, count: usize, index: usize) -> (usize, usize) {
    let count = count.max(1);
    let (q, r) = (len / count, len % count);
    let start = index * q + index.min(r);
    let end = start + q + usize::from(index < r);
    (start.min(len), end.min(len))
}

/// The header in front of every part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartHeader {
    /// This part's index (0 = the primary's).
    pub index: u8,
    /// Parts of this body.
    pub count: u8,
    /// Length of the whole body.
    pub total_len: u32,
    /// Length of this part.
    pub part_len: u32,
    /// The frame's request id.
    pub request_id: [u8; 16],
}

impl PartHeader {
    /// The header of part `index` of `count` of a body of `total` bytes of request `id`.
    pub fn of(id: [u8; 16], total: usize, count: usize, index: usize) -> PartHeader {
        let (s, e) = part_range(total, count, index);
        PartHeader {
            index: index as u8,
            count: count as u8,
            total_len: total as u32,
            part_len: (e - s) as u32,
            request_id: id,
        }
    }

    /// Encode.
    pub fn encode(&self) -> [u8; PART_HEADER_LEN] {
        let mut b = [0u8; PART_HEADER_LEN];
        b[0..4].copy_from_slice(&PART_MAGIC);
        b[4] = self.index;
        b[5] = self.count;
        b[8..12].copy_from_slice(&self.total_len.to_le_bytes());
        b[12..16].copy_from_slice(&self.part_len.to_le_bytes());
        b[16..32].copy_from_slice(&self.request_id);
        b
    }

    /// Parse (structure only: magic, reserved bytes, index below count, the part's length as
    /// [`part_range`] gives it).
    pub fn parse(b: &[u8; PART_HEADER_LEN]) -> Option<PartHeader> {
        if b[0..4] != PART_MAGIC || b[6] != 0 || b[7] != 0 {
            return None;
        }
        let mut id = [0u8; 16];
        id.copy_from_slice(&b[16..32]);
        let h = PartHeader {
            index: b[4],
            count: b[5],
            total_len: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            part_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            request_id: id,
        };
        // no empty parts: a body shorter than its part count is not something a sender produces
        if h.count == 0 || h.index >= h.count || (h.count > 1 && (h.total_len as usize) < h.count as usize) {
            return None;
        }
        let (s, e) = part_range(h.total_len as usize, h.count as usize, h.index as usize);
        (h.part_len as usize == e - s).then_some(h)
    }

    /// True when this is part `index` of the body of `total` bytes of request `id`, cut into `count`
    /// parts (`count` = 0: any count up to `conns`).
    pub fn answers(&self, id: &[u8; 16], total: usize, index: usize, count: usize, conns: usize) -> bool {
        self.request_id == *id
            && self.total_len as usize == total
            && self.index as usize == index
            && (self.count as usize) <= conns
            && (count == 0 || self.count as usize == count)
    }
}

/// The parts of `bodies` (a body given as consecutive slices) inside `[start, end)` of their concatenation.
pub fn slices_in<'a>(bodies: &[&'a [u8]], start: usize, end: usize) -> Vec<&'a [u8]> {
    let mut out = Vec::with_capacity(bodies.len());
    let mut at = 0usize;
    for b in bodies {
        let (lo, hi) = (start.max(at), end.min(at + b.len()));
        if lo < hi {
            out.push(&b[lo - at..hi - at]);
        }
        at += b.len();
    }
    out
}

/// Cut `buf`, which holds bytes `[pos, pos + buf.len())` of a body of `total` bytes in `count` parts, into
/// the pieces each part delivers: `(part index, piece)`, in order (parts outside the range are absent).
pub fn split_mut(buf: &mut [u8], pos: usize, total: usize, count: usize) -> Vec<(usize, &mut [u8])> {
    let end = pos + buf.len();
    let mut out = Vec::with_capacity(count);
    let mut rest = buf;
    let mut at = pos;
    for i in 0..count {
        let (s, e) = part_range(total, count, i);
        let (lo, hi) = (s.max(at), e.min(end));
        if lo >= hi {
            continue;
        }
        // parts are contiguous and in order, so `lo == at`
        let (piece, tail) = rest.split_at_mut(hi - lo);
        rest = tail;
        at = hi;
        out.push((i, piece));
    }
    out
}

/// A `Write` over a socket that never blocks (`MSG_DONTWAIT`; the socket stays in blocking mode):
/// `WouldBlock` when the kernel takes nothing. For flushing the TLS records of several connections at
/// the same time.
pub struct DontWait(pub std::os::fd::RawFd);

impl std::io::Write for DontWait {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        // SAFETY: a valid socket (the caller owns it for the call), a readable buffer of `buf.len()` bytes.
        let n = unsafe { libc::send(self.0, buf.as_ptr().cast(), buf.len(), libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
        if n < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    fn write_vectored(&mut self, bufs: &[std::io::IoSlice<'_>]) -> std::io::Result<usize> {
        // SAFETY: `IoSlice` is ABI-compatible with `iovec` on Unix; a zeroed msghdr over live slices.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = bufs.as_ptr() as *mut libc::iovec;
        msg.msg_iovlen = bufs.len().min(1024) as _;
        // SAFETY: valid socket and msghdr; never blocks.
        let n = unsafe { libc::sendmsg(self.0, &msg, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
        if n < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Wait until one of `fds` is ready for `events` (`libc::POLLIN` / `libc::POLLOUT`), an error or hang-up
/// shows, or `timeout` passes. Interrupted waits return early (the caller loops).
pub fn wait_any(fds: &[std::os::fd::RawFd], events: libc::c_short, timeout: std::time::Duration) {
    let mut p: Vec<libc::pollfd> = fds.iter().map(|&fd| libc::pollfd { fd, events, revents: 0 }).collect();
    let ms = timeout.as_millis().clamp(1, 60_000) as libc::c_int;
    // SAFETY: a valid array of `p.len()` pollfd.
    unsafe {
        libc::poll(p.as_mut_ptr(), p.len() as libc::nfds_t, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_ranges_cover_the_body_in_order() {
        for len in [0usize, 1, 2, 3, 7, 8, 9, 1023, 14336, 18432, 75776, 151552, 608256, 1_000_003] {
            for count in 1..=MAX_STRIPES as usize {
                let mut at = 0;
                let mut sizes = Vec::new();
                for i in 0..count {
                    let (s, e) = part_range(len, count, i);
                    assert_eq!(s, at, "len {len} count {count} part {i}");
                    assert!(e >= s);
                    sizes.push(e - s);
                    at = e;
                }
                assert_eq!(at, len);
                // equal sizes, the first parts take the remainder
                assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
                assert!(sizes.windows(2).all(|w| w[0] >= w[1]));
            }
        }
    }

    #[test]
    fn part_count_is_a_function_of_the_length() {
        let t = 32 << 10;
        assert_eq!(part_count(0, t, 4), 1);
        assert_eq!(part_count(t as usize - 1, t, 4), 1);
        assert_eq!(part_count(t as usize, t, 4), 2);
        assert_eq!(part_count(48 << 10, t, 4), 3);
        assert_eq!(part_count(64 << 10, t, 4), 4);
        assert_eq!(part_count(600 << 10, t, 4), 4);
        assert_eq!(part_count(600 << 10, t, 2), 2);
        assert_eq!(part_count(600 << 10, t, 1), 1);
        assert_eq!(part_count(600 << 10, t, 0), 1);
        assert_eq!(effective_threshold(0), DEFAULT_THRESHOLD);
        assert_eq!(effective_threshold(1), MIN_THRESHOLD);
        assert_eq!(effective_threshold(1 << 20), 1 << 20);
    }

    #[test]
    fn part_header_roundtrip_and_rejects() {
        let id = [9u8; 16];
        assert_eq!(PartHeader::parse(&PartHeader::of(id, 2, 3, 0).encode()), None);
        for (total, count) in [(10usize, 1usize), (10, 3), (151552, 4), (7, 7), (3, 2)] {
            for index in 0..count {
                let h = PartHeader::of(id, total, count, index);
                let b = h.encode();
                assert_eq!(PartHeader::parse(&b), Some(h));
                assert!(h.answers(&id, total, index, count, 8));
                assert!(h.answers(&id, total, index, 0, count));
                assert!(!h.answers(&id, total, index, 0, count - 1));
                assert!(!h.answers(&[8u8; 16], total, index, count, 8));
                assert!(!h.answers(&id, total + 1, index, count, 8));
                assert!(!h.answers(&id, total, index + 1, count, 8));
                // a wrong magic, reserved bytes, a wrong part length, an index past the count
                for (at, v) in [(0usize, b'X'), (6, 1), (7, 1), (12, b[12].wrapping_add(1)), (4, count as u8)] {
                    let mut bad = b;
                    bad[at] = v;
                    assert_eq!(PartHeader::parse(&bad), None, "byte {at}");
                }
            }
        }
        let mut zero = PartHeader::of(id, 4, 1, 0).encode();
        zero[5] = 0;
        assert_eq!(PartHeader::parse(&zero), None);
    }

    /// Timing only (`cargo test --release -p pgw-lane seal_cost -- --ignored --nocapture`): what sealing or
    /// opening a part costs one thread (AES-256-GCM, the lane's TLS 1.3 suite, 16 KB records), for the
    /// question whether a thread per connection would pay: it could save at most this per part, per end and
    /// direction, and costs a hand-off to that thread (`benchmarks/results/stripe-20261201/README.md`).
    #[test]
    #[ignore = "timing, not a check"]
    fn seal_cost() {
        use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
        let key = LessSafeKey::new(UnboundKey::new(&AES_256_GCM, &[7u8; 32]).unwrap());
        for part in [14_336usize, 18_944, 37_888, 75_776, 151_552] {
            let mut best = f64::MAX;
            for _ in 0..200 {
                let mut records: Vec<Vec<u8>> =
                    (0..part.div_ceil(16_384)).map(|i| vec![i as u8; 16_384.min(part - i * 16_384)]).collect();
                let t0 = std::time::Instant::now();
                for (i, r) in records.iter_mut().enumerate() {
                    let mut n = [0u8; 12];
                    n[..8].copy_from_slice(&(i as u64).to_le_bytes());
                    key.seal_in_place_append_tag(Nonce::assume_unique_for_key(n), Aad::from([23u8, 3, 3, 0, 0]), r)
                        .unwrap();
                }
                best = best.min(t0.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box(&records);
            }
            println!("seal {part:>7} bytes: {best:6.1} us ({:.2} GB/s)", part as f64 / best / 1e3);
        }
    }

    #[test]
    fn split_and_reassembly_are_the_identity() {
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for len in [1usize, 2, 5, 31, 32, 33, 1000, 14336, 75777, 151553] {
            let body: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            // the body as several consecutive slices (a multi frame: table, then the items)
            let cut1 = (next() as usize) % (len + 1);
            let cut2 = cut1 + (next() as usize) % (len - cut1 + 1);
            let bodies: [&[u8]; 3] = [&body[..cut1], &body[cut1..cut2], &body[cut2..]];
            for count in 1..=MAX_STRIPES as usize {
                // sender: each part is the slices inside its range
                let parts: Vec<Vec<u8>> = (0..count)
                    .map(|i| {
                        let (a, b) = part_range(len, count, i);
                        slices_in(&bodies, a, b).concat()
                    })
                    .collect();
                assert_eq!(parts.concat(), body);
                // receiver: the body read in two pieces (a multi frame's table, then the rest), each piece
                // filled from the parts that overlap it
                let mut got = vec![0u8; len];
                let first = cut1.min(len);
                let mut used = vec![0usize; count];
                let (head, tail) = got.split_at_mut(first);
                for (pos, buf) in [(0usize, head), (first, tail)] {
                    for (i, piece) in split_mut(buf, pos, len, count) {
                        let n = piece.len();
                        piece.copy_from_slice(&parts[i][used[i]..used[i] + n]);
                        used[i] += n;
                    }
                }
                assert_eq!(got, body, "len {len} count {count}");
                for i in 0..count {
                    assert_eq!(used[i], parts[i].len());
                }
            }
        }
    }
}
