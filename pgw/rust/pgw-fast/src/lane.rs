//! Trip lane client (chat-speed plan WP-A3): `TripChannel`, one masked round trip per call.
//!
//! The lane carries exactly the bytes of the WebSocket stream channel's one-item compute request
//! (`x_hat` up, `y_hat` down) behind a fixed 36-byte binary header instead of msgpack; the provider
//! learns nothing new. The normative format is the docstring of `pgw.wire.lane` (golden vectors in
//! `pgw/tests/wire/lane_golden.bin`, checked here and in Python):
//!
//! | header | bytes | fields (little-endian) |
//! |---|---|---|
//! | HELLO | 40 | `"PGWH"`, version u16, kind u16 = 1, ticket \[32\] |
//! | REQUEST | 36 | `"PGWT"`, version u16, kind u8 = 2, ring u8, linear u16, rows u16, deadline_ms u32, body_len u32, request_id \[16\] |
//! | REPLY | 36 | `"PGWR"`, version u16, kind u8 (3 hello ack, 4 trip reply), status u8, linear u16, rows u16, compute_us u32, body_len u32, request_id \[16\] |
//!
//! `TripChannel` (Python class `pgw_fast.TripChannel`): a Unix-domain-socket connection, or TCP that is
//! always TLS (rustls, TLS 1.3, server verified against a caller-given CA bundle, ALPN `pgw-lane/1`).
//! `trip` releases the GIL, writes header and body with one `writev` (UDS), waits for the reply with a
//! hybrid wait (non-blocking polls for `spin_us`, then a blocking read bounded by the trip timeout) and
//! reads `y_hat` straight into the caller's buffer. Any I/O or protocol error closes the channel; the
//! caller (`pgw.wire.lane.LaneComputeClient`) then resends the byte-identical request on the regular path.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use zeroize::Zeroize;

/// Lane wire version implemented here.
pub const LANE_VERSION: u16 = 1;
pub const HELLO_MAGIC: [u8; 4] = *b"PGWH";
pub const REQUEST_MAGIC: [u8; 4] = *b"PGWT";
pub const REPLY_MAGIC: [u8; 4] = *b"PGWR";
pub const KIND_HELLO: u16 = 1;
pub const KIND_TRIP: u8 = 2;
pub const KIND_HELLO_ACK: u8 = 3;
pub const KIND_TRIP_REPLY: u8 = 4;
pub const HELLO_LEN: usize = 40;
pub const REQUEST_LEN: usize = 36;
pub const REPLY_LEN: usize = 36;
pub const TICKET_LEN: usize = 32;
pub const ALPN: &[u8] = b"pgw-lane/1";

/// Reply statuses (`pgw.wire.lane.Status`).
/// Cache warm-up while a trip waits on the provider (opt-in, `PGW_LANE_WAIT_PREFETCH=1`; timing only).
///
/// A native driver registers, before a lane call, the memory its next steps read right after the reply
/// (this trip's `W r` rows and check vectors, the next trip's input-half vector); the lane call issues
/// software prefetches for those lines **after** the request has left and before it waits for the reply,
/// so the gateway's per-trip work after the reply runs from cache instead of DRAM. Prefetch instructions
/// never fault and never change memory: no value, check or byte on the wire depends on them.
pub mod wait_prefetch {
    use std::cell::RefCell;
    use std::sync::OnceLock;

    /// At most this many bytes are prefetched per lane call (bounded work while the reply may arrive).
    const MAX_BYTES: usize = 4 << 20;

    thread_local! {
        static REGIONS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
        /// Work the calling thread does itself inside its next lane call's wait ([`set_job`]).
        static JOB: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    /// Register work for the calling thread's next lane call: it runs on this thread **after** the request
    /// has left (after the prefetches) and before the wait for the reply, in time the provider and the
    /// network take anyway. It must be short against the provider's time for the call and must not depend
    /// on the reply. A lane call that fails before its request left never runs it ([`clear`] drops it
    /// unrun). The decode driver derives the next trip's one-time pad here (`decode.rs`); timing only.
    pub fn set_job(job: Box<dyn FnOnce()>) {
        JOB.with(|j| *j.borrow_mut() = Some(job));
    }

    /// `PGW_LANE_WAIT_PREFETCH` (read once; default off).
    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            matches!(std::env::var("PGW_LANE_WAIT_PREFETCH").ok().as_deref().map(str::trim),
                     Some("1" | "true" | "yes" | "on"))
        })
    }

    /// Register `len` bytes at `ptr` for the calling thread's next lane call (no-op when off).
    pub fn add(ptr: *const u8, len: usize) {
        if len == 0 || ptr.is_null() || !enabled() {
            return;
        }
        REGIONS.with(|r| r.borrow_mut().push((ptr as usize, len)));
    }

    /// Register a slice (any element type).
    pub fn add_slice<T>(s: &[T]) {
        add(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s));
    }

    /// Forget the registered regions without prefetching them, and drop a registered job unrun.
    pub fn clear() {
        REGIONS.with(|r| r.borrow_mut().clear());
        drop(JOB.with(|j| j.borrow_mut().take()));
    }

    /// Prefetch the registered regions (at most `MAX_BYTES`) and forget them; then run the registered job.
    pub fn run() {
        prefetch_regions();
        let job = JOB.with(|j| j.borrow_mut().take());
        if let Some(job) = job {
            job();
        }
    }

    fn prefetch_regions() {
        REGIONS.with(|r| {
            let mut v = r.borrow_mut();
            let mut budget = MAX_BYTES;
            for &(a, len) in v.iter() {
                let len = len.min(budget);
                budget -= len;
                let mut off = 0;
                while off < len {
                    prefetch((a + off) as *const u8);
                    off += 64;
                }
                if budget == 0 {
                    break;
                }
            }
            v.clear();
        });
    }

    #[inline(always)]
    fn prefetch(p: *const u8) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch hint never faults and never reads or writes memory architecturally.
        unsafe {
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast::<i8>());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = p;
    }
}

pub mod status {
    pub const OK: u8 = 0;
    pub const BAD_HEADER: u8 = 1;
    pub const BAD_TICKET: u8 = 2;
    pub const UNKNOWN_LINEAR: u8 = 3;
    pub const BAD_RING: u8 = 4;
    pub const TOO_MANY_ROWS: u8 = 5;
    pub const BAD_LENGTH: u8 = 6;
    pub const DEADLINE: u8 = 7;
    pub const BUSY: u8 = 8;
    pub const DRAINING: u8 = 9;
    pub const INTERNAL: u8 = 10;
    /// After these the server closes the connection.
    pub fn closing(s: u8) -> bool {
        matches!(s, BAD_HEADER | BAD_TICKET | DRAINING | INTERNAL)
    }
}

// ---------------------------------------------------------------------------------------------
// header codec (pure; shared with the golden-vector tests)
// ---------------------------------------------------------------------------------------------

/// A trip request header: the complete list of what the provider sees besides `x_hat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestHeader {
    pub ring: u8,
    pub linear: u16,
    pub rows: u16,
    pub deadline_ms: u32,
    pub body_len: u32,
    pub request_id: [u8; 16],
}

impl RequestHeader {
    pub fn encode(&self) -> [u8; REQUEST_LEN] {
        let mut b = [0u8; REQUEST_LEN];
        b[0..4].copy_from_slice(&REQUEST_MAGIC);
        b[4..6].copy_from_slice(&LANE_VERSION.to_le_bytes());
        b[6] = KIND_TRIP;
        b[7] = self.ring;
        b[8..10].copy_from_slice(&self.linear.to_le_bytes());
        b[10..12].copy_from_slice(&self.rows.to_le_bytes());
        b[12..16].copy_from_slice(&self.deadline_ms.to_le_bytes());
        b[16..20].copy_from_slice(&self.body_len.to_le_bytes());
        b[20..36].copy_from_slice(&self.request_id);
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, String> {
        if b.len() != REQUEST_LEN {
            return Err("request header has the wrong size".into());
        }
        if b[0..4] != REQUEST_MAGIC || u16le(b, 4) != LANE_VERSION || b[6] != KIND_TRIP {
            return Err("not a lane v1 trip request".into());
        }
        let h = RequestHeader {
            ring: b[7],
            linear: u16le(b, 8),
            rows: u16le(b, 10),
            deadline_ms: u32le(b, 12),
            body_len: u32le(b, 16),
            request_id: b[20..36].try_into().unwrap(),
        };
        if h.rows == 0 {
            return Err("rows must be >= 1".into());
        }
        Ok(h)
    }
}

/// A reply header (trip reply or hello ack).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplyHeader {
    pub kind: u8,
    pub status: u8,
    pub linear: u16,
    pub rows: u16,
    pub compute_us: u32,
    pub body_len: u32,
    pub request_id: [u8; 16],
}

impl ReplyHeader {
    pub fn encode(&self) -> [u8; REPLY_LEN] {
        let mut b = [0u8; REPLY_LEN];
        b[0..4].copy_from_slice(&REPLY_MAGIC);
        b[4..6].copy_from_slice(&LANE_VERSION.to_le_bytes());
        b[6] = self.kind;
        b[7] = self.status;
        b[8..10].copy_from_slice(&self.linear.to_le_bytes());
        b[10..12].copy_from_slice(&self.rows.to_le_bytes());
        b[12..16].copy_from_slice(&self.compute_us.to_le_bytes());
        b[16..20].copy_from_slice(&self.body_len.to_le_bytes());
        b[20..36].copy_from_slice(&self.request_id);
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, String> {
        if b.len() != REPLY_LEN {
            return Err("reply header has the wrong size".into());
        }
        if b[0..4] != REPLY_MAGIC || u16le(b, 4) != LANE_VERSION || !(b[6] == KIND_HELLO_ACK || b[6] == KIND_TRIP_REPLY)
        {
            return Err("not a lane v1 reply".into());
        }
        let h = ReplyHeader {
            kind: b[6],
            status: b[7],
            linear: u16le(b, 8),
            rows: u16le(b, 10),
            compute_us: u32le(b, 12),
            body_len: u32le(b, 16),
            request_id: b[20..36].try_into().unwrap(),
        };
        if h.kind == KIND_HELLO_ACK
            && (h.linear != 0 || h.compute_us != 0 || h.body_len != 0 || h.request_id != [0; 16])
        {
            return Err("hello ack with non-zero fields".into());
        }
        if h.status != status::OK && h.body_len != 0 {
            return Err("refusal with a body".into());
        }
        Ok(h)
    }
}

pub fn encode_hello(ticket: &[u8; TICKET_LEN]) -> [u8; HELLO_LEN] {
    let mut b = [0u8; HELLO_LEN];
    b[0..4].copy_from_slice(&HELLO_MAGIC);
    b[4..6].copy_from_slice(&LANE_VERSION.to_le_bytes());
    b[6..8].copy_from_slice(&KIND_HELLO.to_le_bytes());
    b[8..40].copy_from_slice(ticket);
    b
}

pub fn decode_hello(b: &[u8]) -> Result<[u8; TICKET_LEN], String> {
    if b.len() != HELLO_LEN || b[0..4] != HELLO_MAGIC || u16le(b, 4) != LANE_VERSION || u16le(b, 6) != KIND_HELLO {
        return Err("not a lane v1 hello".into());
    }
    Ok(b[8..40].try_into().unwrap())
}

fn u16le(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

#[cfg(unix)]
pub use chan::{map_service_status, Channel, Framing, LaneError, TripChannel};
#[cfg(unix)]
pub(crate) use chan::{mux_trip, mux_trip_multi};

/// The connection and the Python class (Unix only: the UDS transport; the TCP+TLS transport is shared).
#[cfg(unix)]
mod chan {
    use super::*;
    use std::io::{self, IoSlice, Read, Write};
    use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use pgw_lane::proto::{
        Kind as SvcKind, ReplyHeader as SvcReply, RequestHeader as SvcRequest, REPLY_HEADER_LEN as SVC_REPLY_LEN,
    };
    use pgw_lane::shm::{self, Region};
    use pgw_lane::stripe::{self, PartHeader, JOIN_SECRET_LEN, MAX_STRIPES, PART_HEADER_LEN, STRIPE_REPLY_LEN};
    use pyo3::exceptions::{PyConnectionRefusedError, PyOSError};
    use rustls::pki_types::pem::PemObject;
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
    use std::os::fd::AsRawFd;
    use std::sync::atomic::Ordering;

    // ---------------------------------------------------------------------------------------------
    // connection
    // ---------------------------------------------------------------------------------------------

    enum Conn {
        Uds(UnixStream),
        Tls(Box<TlsConn>),
    }

    /// Bytes of one batched `recv` of TLS records (a reply of the widest 72B linear is ~240 KB).
    const TLS_RAW_BYTES: usize = 256 << 10;

    /// The TLS client end with batched reads: one `recv` takes everything the socket holds (up to
    /// [`TLS_RAW_BYTES`]) and the records are handed to rustls from memory, instead of rustls' own
    /// reads of at most 4 KiB each (a 150-240 KB reply took 37-60 `recv` calls). The bytes rustls sees,
    /// their order and every check are unchanged; only ciphertext sits in `raw`.
    struct TlsConn {
        conn: rustls::ClientConnection,
        sock: TcpStream,
        raw: Vec<u8>,
        /// `raw[lo..hi]`: received, not yet given to rustls.
        lo: usize,
        hi: usize,
        /// First chunk of a streamed send (`pgw_lane::tls::stream_bytes` when the connection was made; 0 = off).
        stream: usize,
    }

    impl TlsConn {
        fn new(s: rustls::StreamOwned<rustls::ClientConnection, TcpStream>) -> Self {
            let (conn, sock) = s.into_parts();
            let stream = pgw_lane::tls::stream_bytes();
            TlsConn { conn, sock, raw: vec![0u8; TLS_RAW_BYTES], lo: 0, hi: 0, stream }
        }

        /// Seal `parts`, in order, into this connection's outgoing records (no socket write).
        fn seal(&mut self, parts: &[&[u8]]) -> io::Result<()> {
            let mut bufs: Vec<IoSlice<'_>> = parts.iter().map(|p| IoSlice::new(p)).collect();
            let mut slices: &mut [IoSlice<'_>] = &mut bufs;
            while !slices.is_empty() && slices.iter().any(|b| !b.is_empty()) {
                let n = self.conn.writer().write_vectored(slices)?;
                if n == 0 {
                    return Err(io::Error::new(io::ErrorKind::WriteZero, "TLS writer took nothing"));
                }
                IoSlice::advance_slices(&mut slices, n);
            }
            Ok(())
        }

        /// Write every sealed record to the socket (blocking, bounded by the socket's write timeout).
        fn flush(&mut self) -> io::Result<()> {
            while self.conn.wants_write() {
                match self.conn.write_tls(&mut self.sock) {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }

        /// Write sealed records without blocking. `Ok(true)`: none is left; `Ok(false)`: the socket takes
        /// no more for now.
        fn flush_dontwait(&mut self) -> io::Result<bool> {
            let mut w = stripe::DontWait(self.sock.as_raw_fd());
            while self.conn.wants_write() {
                match self.conn.write_tls(&mut w) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(false),
                    Err(e) => return Err(e),
                }
            }
            Ok(true)
        }

        /// Exactly `buf.len()` bytes with blocking reads (set-up frames; bounded by the read timeout).
        fn read_exact_plain(&mut self, buf: &mut [u8]) -> io::Result<()> {
            let mut pos = 0;
            while pos < buf.len() {
                match self.read_plain(&mut buf[pos..], false) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
                    Ok(n) => pos += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "lane connection timed out"))
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(())
        }

        fn shut(&mut self) {
            self.conn.send_close_notify();
            let _ = self.conn.complete_io(&mut self.sock);
            let _ = self.sock.shutdown(std::net::Shutdown::Both);
        }

        /// Plaintext into `buf` (at least one byte, or `Ok(0)` at a clean close). `dontwait`: one
        /// non-blocking `recv` (`MSG_DONTWAIT`; the socket stays in blocking mode), `WouldBlock` if the
        /// socket has nothing; else a blocking `recv` bounded by the socket's read timeout.
        fn read_plain(&mut self, buf: &mut [u8], dontwait: bool) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            // as rustls' own stream: anything rustls has to send (e.g. a key update answer) goes first
            while self.conn.wants_write() {
                match self.conn.write_tls(&mut self.sock) {
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e),
                }
            }
            loop {
                match self.conn.reader().read(buf) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
                if self.lo < self.hi {
                    let mut rd = &self.raw[self.lo..self.hi];
                    let n = self.conn.read_tls(&mut rd)?;
                    self.lo += n;
                    self.conn.process_new_packets().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    continue;
                }
                self.lo = 0;
                self.hi = 0;
                let flags = if dontwait { libc::MSG_DONTWAIT } else { 0 };
                // SAFETY: valid socket, writable buffer of `raw.len()` bytes.
                let n = unsafe {
                    libc::recv(self.sock.as_raw_fd(), self.raw.as_mut_ptr().cast(), self.raw.len(), flags)
                };
                if n < 0 {
                    return Err(io::Error::last_os_error());
                }
                if n == 0 {
                    // end of stream: rustls decides (Ok(0) after close_notify, else UnexpectedEof)
                    self.conn.read_tls(&mut &[][..])?;
                    self.conn.process_new_packets().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    return match self.conn.reader().read(buf) {
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            Err(io::Error::from(io::ErrorKind::UnexpectedEof))
                        }
                        r => r,
                    };
                }
                self.hi = n as usize;
            }
        }
    }

    impl Conn {
        fn set_nonblocking(&self, nb: bool) -> io::Result<()> {
            match self {
                Conn::Uds(s) => s.set_nonblocking(nb),
                Conn::Tls(s) => s.sock.set_nonblocking(nb),
            }
        }

        fn set_read_timeout(&self, d: Option<Duration>) -> io::Result<()> {
            match self {
                Conn::Uds(s) => s.set_read_timeout(d),
                Conn::Tls(s) => s.sock.set_read_timeout(d),
            }
        }

        fn set_write_timeout(&self, d: Option<Duration>) -> io::Result<()> {
            match self {
                Conn::Uds(s) => s.set_write_timeout(d),
                Conn::Tls(s) => s.sock.set_write_timeout(d),
            }
        }

        /// Header and body: one `writev` on a socket; on TLS both are sealed into records straight from the
        /// caller's buffers (no plaintext copy) and the records go out with vectored socket writes.
        fn send(&mut self, hdr: &[u8], body: &[u8], _scratch: &mut Vec<u8>) -> io::Result<()> {
            self.send_parts(&[hdr, body])
        }

        /// [`Conn::send`] of any number of parts (a `multi` frame: header, item table, the items' bodies),
        /// in order, with the same vectored writes.
        fn send_parts(&mut self, parts: &[&[u8]]) -> io::Result<()> {
            match self {
                Conn::Uds(s) => write_all_parts(s, parts),
                Conn::Tls(s) => {
                    let mut chunk = s.stream;
                    if !pgw_lane::tls::stream_wanted(chunk, parts.iter().map(|p| p.len()).sum()) {
                        s.seal(parts)?;
                        return s.flush();
                    }
                    // a long request leaves as it is sealed: its first records are on the wire while the
                    // rest is sealed (the same records as sealing it whole)
                    let mut at = (0, 0);
                    loop {
                        let done = pgw_lane::tls::seal_some(&mut s.conn, parts, &mut at, chunk)?;
                        s.flush()?;
                        if done {
                            return Ok(());
                        }
                        chunk = pgw_lane::tls::stream_next(chunk);
                    }
                }
            }
        }
    }

    impl Read for Conn {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self {
                Conn::Uds(s) => s.read(buf),
                Conn::Tls(t) => t.read_plain(buf, false),
            }
        }
    }

    /// One non-blocking `recv` on a Unix stream socket (`MSG_DONTWAIT`): the socket itself stays in
    /// blocking mode, so a spin-then-block wait costs no `fcntl` calls.
    fn recv_dontwait(s: &UnixStream, buf: &mut [u8]) -> io::Result<usize> {
        // SAFETY: valid socket, writable buffer of `buf.len()` bytes.
        let n = unsafe { libc::recv(s.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len(), libc::MSG_DONTWAIT) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    /// Learned reply time of one (linear, rows) key, for the adaptive spin.
    #[derive(Clone, Copy)]
    struct Est {
        linear: u32,
        rows: u16,
        ns: u64,
    }

    /// Counters of a channel (`TripChannel.stats()`); nothing about payloads.
    #[derive(Clone, Copy, Default)]
    pub struct ChanStats {
        /// OK trips.
        pub trips: u64,
        /// Replies that arrived while spinning (no blocking wait).
        pub spin_hits: u64,
        /// Trips that fell back to a blocking wait (socket read or shm park).
        pub blocked: u64,
        /// Sum of request-sent to reply-header times, nanoseconds.
        pub wait_ns: u64,
        /// Sum of the whole trip (send to body read), nanoseconds.
        pub trip_ns: u64,
        /// Sum of the service's reported device-wait times (`queue_us`, service frames).
        pub queue_us: u64,
        /// Sum of the service's reported compute times (`compute_us`).
        pub compute_us: u64,
        /// Sum of the spin budgets used, nanoseconds.
        pub spin_ns: u64,
        /// Trips whose reply body was not read wholly while spinning (a blocking socket read inside the body).
        pub body_blocked: u64,
        /// Sum of the time to seal and write the request (trip start to the last byte handed to the socket),
        /// nanoseconds (the socket and TLS paths of one connection; striped and shm trips are not split).
        pub send_ns: u64,
        /// Sum of the caller's work inside the wait (`wait_prefetch::run`: cache hints and the next trip's
        /// pad), nanoseconds; `wait_ns` starts after it.
        pub wait_work_ns: u64,
        /// Trips whose request body went over more than one connection (a striped session).
        pub striped_up: u64,
        /// Trips whose reply body came over more than one connection.
        pub striped_down: u64,
    }

    /// What a further connection of a striped session needs: the primary's TLS configuration (the
    /// pinned CA, the client certificate), the verified server name and the address it connected to.
    #[derive(Clone)]
    struct TlsParams {
        cfg: Arc<rustls::ClientConfig>,
        name: ServerName<'static>,
        addr: SocketAddr,
    }

    /// TCP to `addr` and a TLS 1.3 handshake as `name` under `cfg`, within `timeout` (also the socket's
    /// read and write timeouts).
    fn dial(
        cfg: &Arc<rustls::ClientConfig>,
        name: &ServerName<'static>,
        addr: &SocketAddr,
        timeout: Duration,
    ) -> Result<TlsConn, LaneError> {
        let mut tls = rustls::ClientConnection::new(cfg.clone(), name.clone())
            .map_err(|e| LaneError::Protocol(format!("TLS: {e}")))?;
        tls.set_buffer_limit(None); // a whole request is sealed at once and flushed in `send`
        let tcp = TcpStream::connect_timeout(addr, timeout)?;
        tcp.set_nodelay(true)?;
        pgw_lane::tls::tune_wan_socket(&tcp); // keep-alive + user timeout: idle lanes survive NATs over a WAN
        pgw_lane::tls::tune_pacing(&tcp); // opt-in PGW_LANE_PACE_* / PGW_LANE_CC (link settings only)
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))?;
        let mut stream = rustls::StreamOwned::new(tls, tcp);
        while stream.conn.is_handshaking() {
            stream.conn.complete_io(&mut stream.sock)?;
        }
        match stream.conn.alpn_protocol() {
            None => {}
            Some(p) if p == ALPN => {}
            Some(_) => return Err(LaneError::Protocol("the server selected another ALPN protocol".into())),
        }
        Ok(TlsConn::new(stream))
    }

    /// One connection's share of a striped reply body: its part header (further connections), then
    /// its bytes.
    struct PartRead<'b> {
        index: usize,
        hdr: [u8; PART_HEADER_LEN],
        hgot: usize,
        buf: &'b mut [u8],
        got: usize,
    }

    /// Client end of a shm segment ([`pgw_lane::shm`]).
    struct ShmClient {
        reg: Region,
        seq: u64,
    }

    fn write_all_vectored<W: Write>(w: &mut W, a: &[u8], b: &[u8]) -> io::Result<()> {
        write_all_parts(w, &[a, b])
    }

    fn write_all_parts<W: Write>(w: &mut W, parts: &[&[u8]]) -> io::Result<()> {
        let mut bufs: Vec<IoSlice<'_>> = parts.iter().map(|p| IoSlice::new(p)).collect();
        let mut slices: &mut [IoSlice<'_>] = &mut bufs;
        while !slices.is_empty() {
            match w.write_vectored(slices) {
                Ok(0) => return Err(io::Error::new(io::ErrorKind::WriteZero, "lane socket closed while sending")),
                Ok(n) => IoSlice::advance_slices(&mut slices, n),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Errors of a trip (the channel is closed after any of them).
    #[derive(Debug)]
    pub enum LaneError {
        Io(io::Error),
        Protocol(String),
        Refused(u8),
        Closed,
    }

    impl From<io::Error> for LaneError {
        fn from(e: io::Error) -> Self {
            LaneError::Io(e)
        }
    }

    fn to_py(e: LaneError) -> PyErr {
        match e {
            LaneError::Io(e) => PyErr::from(e),
            LaneError::Protocol(m) => PyValueError::new_err(format!("lane protocol error: {m}")),
            LaneError::Refused(s) => PyConnectionRefusedError::new_err(format!("lane hello refused (status {s})")),
            LaneError::Closed => PyOSError::new_err("lane channel is closed"),
        }
    }

    /// Frame format of a connection: this module's (WP-A3 `PGWH`/`PGWT`) or the service lane's
    /// (`rust/pgw-lane`, WP-A1: `PGWL` 48-byte requests, 40-byte `PGWR` replies). Both carry the same public
    /// fields and the same packed `x_hat` / `y_hat` bytes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Framing {
        Lane,
        Service,
    }

    /// A service-lane (A1) status as this client's [`status`] (the mapping of
    /// `pgw.wire.service_lane.map_service_status`): per-call refusals are a non-closing `BUSY` (that call
    /// goes to the stream channel), every status after which the service closes the connection is a
    /// closing status here.
    pub fn map_service_status(code: u16) -> u8 {
        match code {
            0 => status::OK,
            1 | 2 | 3 | 5 => status::BUSY,
            4 => status::DEADLINE,
            16 | 21 => status::BAD_HEADER,
            19 | 20 => status::BAD_TICKET,
            23 => status::DRAINING,
            _ => status::INTERNAL,
        }
    }

    /// The client end of one lane connection (no Python types; `TripChannel` wraps it).
    pub struct Channel {
        conn: Option<Conn>,
        framing: Framing,
        nonblocking: bool,
        read_to: Option<Duration>,
        write_to: Option<Duration>,
        spin: Duration,
        /// Adaptive spin (opt-in, `set_spin_auto`): the cap; zero = the fixed `spin`.
        spin_auto: Duration,
        est: Vec<Est>,
        stats: ChanStats,
        shm: Option<ShmClient>,
        max_rows: u16,
        scratch: Vec<u8>,
        /// TLS: how this connection was made (for the further connections of a striped session).
        tls: Option<TlsParams>,
        /// The further connections of a striped session ([`pgw_lane::stripe`]); empty: one connection.
        extra: Vec<TlsConn>,
        /// `PGW_LANE_STRIPE_THREADS`: the further connections, each owned by its thread (`extra` is then
        /// empty): parts are sealed and written, read and opened at the same time on several cores.
        workers: Vec<stripe::PartWorker>,
        /// How long a worker polls for its reply part, and for its next job, before it sleeps.
        worker_spin: Duration,
        stripe_threshold: u32,
    }

    /// `PGW_LANE_STRIPE_THREADS` (opt-in, default off): a striped session gives each further connection its
    /// own thread ([`pgw_lane::stripe::PartWorker`]). Nothing changes on the wire.
    pub fn stripe_threads_env() -> bool {
        std::env::var("PGW_LANE_STRIPE_THREADS")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
    }

    /// `PGW_LANE_STRIPE_SPIN_US` (default 1000, at most 100000): how long each worker thread of a striped
    /// session polls without sleeping for its reply part and, after a trip, for the next one. While a token
    /// is in flight (trips less than this apart) every worker keeps a core busy; 0: they sleep between
    /// parts (a thread wake-up per part).
    fn stripe_spin_env() -> Duration {
        let us = std::env::var("PGW_LANE_STRIPE_SPIN_US").ok().and_then(|v| v.trim().parse::<u64>().ok());
        Duration::from_micros(us.unwrap_or(1000).min(100_000))
    }

    impl stripe::PartIo for TlsConn {
        fn seal(&mut self, parts: &[&[u8]]) -> io::Result<()> {
            TlsConn::seal(self, parts)
        }

        fn flush_dontwait(&mut self) -> io::Result<bool> {
            TlsConn::flush_dontwait(self)
        }

        fn read_dontwait(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.read_plain(buf, true)
        }

        fn fd(&self) -> std::os::fd::RawFd {
            self.sock.as_raw_fd()
        }

        fn close(&mut self) {
            self.shut();
        }
    }

    impl Channel {
        fn new(conn: Conn, spin: Duration) -> Self {
            Channel {
                conn: Some(conn),
                framing: Framing::Lane,
                nonblocking: false,
                read_to: None,
                write_to: None,
                spin,
                spin_auto: Duration::ZERO,
                est: Vec::new(),
                stats: ChanStats::default(),
                shm: None,
                max_rows: 0,
                scratch: Vec::new(),
                tls: None,
                extra: Vec::new(),
                workers: Vec::new(),
                worker_spin: Duration::ZERO,
                stripe_threshold: stripe::DEFAULT_THRESHOLD,
            }
        }

        /// Connections of this session (1: not striped).
        pub fn stripes(&self) -> usize {
            if self.conn.is_some() {
                1 + self.extra.len() + self.workers.len()
            } else {
                0
            }
        }

        /// Worker threads of this striped session (0: none; one per further connection otherwise).
        pub fn stripe_threads(&self) -> usize {
            self.workers.len()
        }

        /// The threshold of a striped session in bytes (bodies smaller than it use the primary alone).
        pub fn stripe_threshold(&self) -> u32 {
            self.stripe_threshold
        }

        /// Opt-in: carry this session's bodies over `want` TLS connections ([`pgw_lane::stripe`]): ask
        /// the service with a `stripe` frame, then open the further connections it grants to the same
        /// address with the same TLS configuration (pinned CA, server name, client certificate) and join
        /// them with the secret the service sent on this connection. `threshold`: bodies smaller than
        /// this many bytes use this connection alone (0 = the service's default). Returns the session's
        /// connections: 1 when the service does not offer striping (the connection stays as it is) or
        /// this is not a service-lane TLS connection. Call it only when the service's ticket offered
        /// `stripes`: an older service closes the connection on the unknown frame. Errors close the channel.
        pub fn stripe(&mut self, want: u16, threshold: u32, timeout: Duration) -> Result<u16, LaneError> {
            let res = self.stripe_inner(want, threshold, timeout);
            if res.is_err() {
                self.close();
            }
            res
        }

        fn stripe_inner(&mut self, want: u16, threshold: u32, timeout: Duration) -> Result<u16, LaneError> {
            if self.conn.is_none() {
                return Err(LaneError::Closed);
            }
            if !self.extra.is_empty() || !self.workers.is_empty() {
                return Ok(1 + (self.extra.len() + self.workers.len()) as u16);
            }
            let Some(params) = self.tls.clone() else { return Ok(1) };
            if want < 2 || self.framing != Framing::Service || !matches!(self.conn, Some(Conn::Tls(_))) {
                return Ok(1);
            }
            let want = want.min(MAX_STRIPES);
            let hdr = SvcRequest {
                kind: SvcKind::Stripe,
                request_id: [0; 16],
                linear: u32::from(want),
                rows: 0,
                ring: 0,
                deadline_ms: threshold,
                body_len: 0,
            }
            .encode();
            let deadline = Instant::now() + timeout;
            self.set_nb(false)?;
            self.timeouts(Some(timeout), Some(timeout))?;
            let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
            conn.send(&hdr, &[], &mut self.scratch)?;
            let mut rb = [0u8; SVC_REPLY_LEN];
            self.read_hybrid(&mut rb, None, None, deadline)?;
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane stripe reply".into()))?;
            if r.status.code() == pgw_lane::proto::Status::Fallback.code() && r.body_len == 0 {
                return Ok(1);
            }
            if r.status.code() != 0 {
                return Err(LaneError::Refused(map_service_status(r.status.code())));
            }
            if r.body_len as usize != STRIPE_REPLY_LEN {
                return Err(LaneError::Protocol("lane stripe reply has the wrong length".into()));
            }
            let mut body = zeroize::Zeroizing::new([0u8; STRIPE_REPLY_LEN]);
            self.read_hybrid(&mut body[..], None, None, deadline)?;
            let granted = u16le(&body[..], JOIN_SECRET_LEN);
            let thr = u32le(&body[..], JOIN_SECRET_LEN + 4);
            if granted < 2 || granted > want {
                return Err(LaneError::Protocol("lane stripe reply grants a bad connection count".into()));
            }
            for i in 1..granted {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "lane stripe set-up timed out").into());
                }
                let mut c = dial(&params.cfg, &params.name, &params.addr, left)?;
                let jh = SvcRequest {
                    kind: SvcKind::Join,
                    request_id: [0; 16],
                    linear: u32::from(i),
                    rows: 0,
                    ring: 0,
                    deadline_ms: 0,
                    body_len: JOIN_SECRET_LEN as u32,
                }
                .encode();
                c.seal(&[&jh, &body[..JOIN_SECRET_LEN]])?;
                c.flush()?;
                let mut jb = [0u8; SVC_REPLY_LEN];
                c.read_exact_plain(&mut jb)?;
                let jr = SvcReply::parse(&jb).ok_or_else(|| LaneError::Protocol("not a lane join reply".into()))?;
                if jr.status.code() != 0 || jr.body_len != 0 {
                    return Err(LaneError::Refused(map_service_status(jr.status.code().max(1))));
                }
                self.extra.push(c);
            }
            self.stripe_threshold = stripe::effective_threshold(thr);
            if stripe_threads_env() {
                // each further connection to its own thread from here on
                self.worker_spin = stripe_spin_env();
                for c in self.extra.drain(..) {
                    self.workers.push(stripe::PartWorker::spawn(c, self.worker_spin)?);
                }
            }
            Ok(granted)
        }

        /// Adaptive reply spin (opt-in): per (linear, rows) the channel learns the reply time (moving
        /// average of request-sent to reply-header) and busy-polls for 1.25x that + 20 us, at least the
        /// fixed spin and at most `cap` (zero turns it off). Waiting only: the bytes and their order are
        /// unchanged.
        pub fn set_spin_auto(&mut self, cap: Duration) {
            self.spin_auto = cap.min(Duration::from_millis(100));
        }

        /// Counters so far.
        pub fn stats(&self) -> ChanStats {
            self.stats
        }

        /// True for a service-lane (A1 frames) connection.
        pub fn is_service(&self) -> bool {
            self.framing == Framing::Service
        }

        /// `"uds"`, `"shm"` or `"tls"` (`"closed"` once closed).
        pub fn transport(&self) -> &'static str {
            match (&self.conn, &self.shm) {
                (None, _) => "closed",
                (Some(Conn::Uds(_)), Some(_)) => "shm",
                (Some(Conn::Uds(_)), None) => "uds",
                (Some(Conn::Tls(_)), _) => "tls",
            }
        }

        fn spin_for(&self, linear: u32, rows: u16) -> Duration {
            if self.spin_auto.is_zero() {
                return self.spin;
            }
            match self.est.iter().find(|e| e.linear == linear && e.rows == rows) {
                None => self.spin_auto.max(self.spin),
                // A reply expected after the cap (a slow provider: a CPU GEMM, a far link) is not spun
                // for: a spin to the cap would almost never hit and only takes a core from the rest of
                // the process (measured: 400 us of CPU per trip, no hit, against a CPU provider). The
                // estimate keeps learning from blocked waits, so the spin returns when replies speed up.
                Some(e) if e.ns > self.spin_auto.as_nanos() as u64 => Duration::ZERO,
                Some(e) => {
                    let want = Duration::from_nanos(e.ns + e.ns / 4 + 20_000);
                    want.clamp(self.spin.min(self.spin_auto), self.spin_auto.max(self.spin))
                }
            }
        }

        fn learn(&mut self, linear: u32, rows: u16, waited: Duration) {
            if self.spin_auto.is_zero() {
                return;
            }
            // a wait far beyond the cap (a stall, a parked peer) teaches no more than the cap
            let ns = (waited.as_nanos() as u64).min(2 * self.spin_auto.as_nanos() as u64);
            match self.est.iter_mut().find(|e| e.linear == linear && e.rows == rows) {
                Some(e) => e.ns = e.ns - e.ns / 4 + ns / 4,
                None => {
                    if self.est.len() < 4096 {
                        self.est.push(Est { linear, rows, ns });
                    }
                }
            }
        }

        fn account(&mut self, spin: Duration, waited: Duration, total: Duration, blocked: bool, q: u32, c: u32) {
            let st = &mut self.stats;
            st.trips += 1;
            if blocked {
                st.blocked += 1;
            } else {
                st.spin_hits += 1;
            }
            st.wait_ns += waited.as_nanos() as u64;
            st.trip_ns += total.as_nanos() as u64;
            st.spin_ns += spin.as_nanos() as u64;
            st.queue_us += u64::from(q);
            st.compute_us += u64::from(c);
        }

        /// Move this service-lane UDS connection to a shared-memory segment (opt-in; [`pgw_lane::shm`]).
        /// `Ok(false)`: the service does not offer it, the connection stays on the socket. Errors close
        /// the channel.
        pub fn attach_shm(&mut self, timeout: Duration) -> Result<bool, LaneError> {
            if self.shm.is_some() {
                return Ok(true);
            }
            if self.framing != Framing::Service || !matches!(self.conn, Some(Conn::Uds(_))) {
                return Ok(false);
            }
            let res = (|| {
                let hdr = SvcRequest {
                    kind: SvcKind::Shm,
                    request_id: [0; 16],
                    linear: 0,
                    rows: 0,
                    ring: 0,
                    deadline_ms: 0,
                    body_len: 0,
                }
                .encode();
                self.set_nb(false)?;
                self.timeouts(Some(timeout), Some(timeout))?;
                let Some(Conn::Uds(sock)) = self.conn.as_mut() else { return Err(LaneError::Closed) };
                write_all_vectored(sock, &hdr, &[])?;
                let mut rb = [0u8; SVC_REPLY_LEN];
                let fd = shm::recv_with_fd(sock, &mut rb)?;
                let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane shm reply".into()))?;
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("lane shm reply with a body".into()));
                }
                match (r.status.code(), fd) {
                    (0, Some(fd)) => {
                        let reg = Region::attach(&fd).map_err(LaneError::Io)?;
                        drop(fd); // the mapping stays
                        let seq = reg.req_seq().load(Ordering::SeqCst);
                        self.shm = Some(ShmClient { reg, seq });
                        Ok(true)
                    }
                    (0, None) => Err(LaneError::Protocol("lane shm reply without a segment".into())),
                    (c, _) if c == pgw_lane::proto::Status::Fallback.code() => Ok(false),
                    (c, _) => Err(LaneError::Refused(map_service_status(c))),
                }
            })();
            if res.is_err() {
                self.close();
            }
            res
        }

        /// Open over a connected Unix domain socket and run the hello.
        pub fn over_uds(
            sock: UnixStream,
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
        ) -> Result<Self, LaneError> {
            let mut ch = Channel::new(Conn::Uds(sock), spin);
            ch.hello(ticket, timeout)?;
            Ok(ch)
        }

        pub fn connect_uds(
            path: &str,
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
        ) -> Result<Self, LaneError> {
            let sock = UnixStream::connect(path)?;
            Self::over_uds(sock, ticket, timeout, spin)
        }

        /// The service lane (A1 frames) over a connected Unix domain socket; `max_rows` from the ticket.
        pub fn over_uds_service(
            sock: UnixStream,
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
            max_rows: u16,
        ) -> Result<Self, LaneError> {
            let mut ch = Channel::new(Conn::Uds(sock), spin);
            ch.framing = Framing::Service;
            ch.max_rows = max_rows;
            ch.hello(ticket, timeout)?;
            Ok(ch)
        }

        /// TCP + TLS 1.3 (rustls/ring), the server verified against `ca_pem` for `server_name`.
        pub fn connect_tls(
            host: &str,
            port: u16,
            server_name: &str,
            ca_pem: &[u8],
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
        ) -> Result<Self, LaneError> {
            Self::connect_tls_with(host, port, server_name, ca_pem, None, ticket, timeout, spin, Framing::Lane, 0)
        }

        /// The service lane (A1 frames) over TCP + TLS 1.3, optionally presenting a client certificate
        /// (`client` = PEM chain and PEM private key); `max_rows` from the ticket.
        #[allow(clippy::too_many_arguments)]
        pub fn connect_tls_service(
            host: &str,
            port: u16,
            server_name: &str,
            ca_pem: &[u8],
            client: Option<(&[u8], &[u8])>,
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
            max_rows: u16,
        ) -> Result<Self, LaneError> {
            Self::connect_tls_with(
                host,
                port,
                server_name,
                ca_pem,
                client,
                ticket,
                timeout,
                spin,
                Framing::Service,
                max_rows,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn connect_tls_with(
            host: &str,
            port: u16,
            server_name: &str,
            ca_pem: &[u8],
            client: Option<(&[u8], &[u8])>,
            ticket: &[u8; TICKET_LEN],
            timeout: Duration,
            spin: Duration,
            framing: Framing,
            max_rows: u16,
        ) -> Result<Self, LaneError> {
            let mut roots = rustls::RootCertStore::empty();
            for cert in CertificateDer::pem_slice_iter(ca_pem) {
                let cert = cert.map_err(|e| LaneError::Protocol(format!("CA bundle: {e}")))?;
                roots.add(cert).map_err(|e| LaneError::Protocol(format!("CA bundle: {e}")))?;
            }
            if roots.is_empty() {
                return Err(LaneError::Protocol("CA bundle holds no certificate".into()));
            }
            let provider = Arc::new(pgw_lane::tls::crypto_provider());
            let builder = rustls::ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(&[&rustls::version::TLS13])
                .map_err(|e| LaneError::Protocol(format!("TLS config: {e}")))?
                .with_root_certificates(roots);
            let mut cfg = match client {
                None => builder.with_no_client_auth(),
                Some((cert_pem, key_pem)) => {
                    let mut chain = Vec::new();
                    for c in CertificateDer::pem_slice_iter(cert_pem) {
                        chain.push(c.map_err(|e| LaneError::Protocol(format!("client certificate: {e}")))?);
                    }
                    if chain.is_empty() {
                        return Err(LaneError::Protocol("client certificate file holds no certificate".into()));
                    }
                    let key = PrivateKeyDer::from_pem_slice(key_pem)
                        .map_err(|e| LaneError::Protocol(format!("client key: {e}")))?;
                    builder
                        .with_client_auth_cert(chain, key)
                        .map_err(|e| LaneError::Protocol(format!("client certificate/key: {e}")))?
                }
            };
            cfg.alpn_protocols = vec![ALPN.to_vec()];
            let name = ServerName::try_from(server_name.to_string())
                .map_err(|e| LaneError::Protocol(format!("server name: {e}")))?;
            let cfg = Arc::new(cfg);
            let mut last: LaneError = io::Error::new(io::ErrorKind::NotFound, "host resolves to no address").into();
            let mut made = None;
            for addr in (host, port).to_socket_addrs()? {
                match dial(&cfg, &name, &addr, timeout) {
                    Ok(c) => {
                        made = Some((c, addr));
                        break;
                    }
                    // only a failed TCP connect tries the host's next address (as before)
                    Err(LaneError::Io(e)) if e.kind() != io::ErrorKind::InvalidData => last = LaneError::Io(e),
                    Err(e) => return Err(e),
                }
            }
            let Some((tls, addr)) = made else { return Err(last) };
            let mut ch = Channel::new(Conn::Tls(Box::new(tls)), spin);
            ch.tls = Some(TlsParams { cfg, name, addr });
            ch.framing = framing;
            ch.max_rows = max_rows;
            ch.read_to = Some(timeout);
            ch.write_to = Some(timeout);
            ch.hello(ticket, timeout)?;
            Ok(ch)
        }

        fn hello(&mut self, ticket: &[u8; TICKET_LEN], timeout: Duration) -> Result<(), LaneError> {
            if self.framing == Framing::Service {
                return self.hello_service(ticket, timeout);
            }
            let mut hello = encode_hello(ticket);
            let deadline = Instant::now() + timeout;
            let res = (|| {
                self.timeouts(Some(timeout), Some(timeout))?;
                let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
                conn.send(&hello, &[], &mut self.scratch)?;
                let mut hdr = [0u8; REPLY_LEN];
                self.read_hybrid(&mut hdr, None, None, deadline)?;
                let h = ReplyHeader::decode(&hdr).map_err(LaneError::Protocol)?;
                if h.kind != KIND_HELLO_ACK {
                    return Err(LaneError::Protocol("expected a hello ack".into()));
                }
                if h.status != status::OK {
                    return Err(LaneError::Refused(h.status));
                }
                if h.rows == 0 {
                    return Err(LaneError::Protocol("hello ack serves no rows".into()));
                }
                self.max_rows = h.rows;
                Ok(())
            })();
            hello.zeroize();
            self.scratch.zeroize();
            if res.is_err() {
                self.close();
            }
            res
        }

        /// The service lane's `open` frame (48-byte header, kind 1, body = the ticket) and its 40-byte answer.
        fn hello_service(&mut self, ticket: &[u8; TICKET_LEN], timeout: Duration) -> Result<(), LaneError> {
            let hdr = SvcRequest {
                kind: SvcKind::Open,
                request_id: [0; 16],
                linear: 0,
                rows: 0,
                ring: 0,
                deadline_ms: 0,
                body_len: TICKET_LEN as u32,
            }
            .encode();
            let deadline = Instant::now() + timeout;
            let res = (|| {
                if self.max_rows == 0 {
                    return Err(LaneError::Protocol("the ticket serves no rows".into()));
                }
                self.timeouts(Some(timeout), Some(timeout))?;
                let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
                conn.send(&hdr, &ticket[..], &mut self.scratch)?;
                let mut rb = [0u8; SVC_REPLY_LEN];
                let _ = self.read_hybrid(&mut rb, None, None, deadline)?;
                let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane open reply".into()))?;
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("lane open reply with a body".into()));
                }
                if r.status.code() != 0 {
                    return Err(LaneError::Refused(map_service_status(r.status.code())));
                }
                Ok(())
            })();
            if res.is_err() {
                self.close();
            }
            res
        }

        fn timeouts(&mut self, read: Option<Duration>, write: Option<Duration>) -> io::Result<()> {
            let conn = self.conn.as_ref().ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "closed"))?;
            if self.read_to != read {
                conn.set_read_timeout(read)?;
                self.read_to = read;
            }
            if self.write_to != write {
                conn.set_write_timeout(write)?;
                self.write_to = write;
            }
            Ok(())
        }

        fn set_nb(&mut self, nb: bool) -> io::Result<()> {
            if self.nonblocking != nb {
                self.conn
                    .as_ref()
                    .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "closed"))?
                    .set_nonblocking(nb)?;
                self.nonblocking = nb;
            }
            Ok(())
        }

        /// Fill `buf`: non-blocking polls until `spin_until` (if any), then blocking reads; never past
        /// `deadline` by more than one read timeout.
        ///
        /// `extend = (grace, hard)`: while bytes keep arriving the spin goes on, `grace` past the last
        /// byte and never past `hard` (a body that the link delivers over a longer time than the spin
        /// left after its header: a blocking read inside it would pay a scheduler wake-up for its tail).
        fn read_hybrid(
            &mut self,
            buf: &mut [u8],
            spin_until: Option<Instant>,
            extend: Option<(Duration, Instant)>,
            deadline: Instant,
        ) -> Result<bool, LaneError> {
            let mut pos = 0;
            let mut spin = spin_until;
            let mut blocked = false;
            while pos < buf.len() {
                if let Some(until) = spin {
                    // non-blocking polls without switching the socket's mode (no fcntl per trip)
                    self.set_nb(false)?;
                    let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
                    let got = match conn {
                        Conn::Uds(s) => recv_dontwait(s, &mut buf[pos..]),
                        Conn::Tls(t) => t.read_plain(&mut buf[pos..], true),
                    };
                    match got {
                        Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                        Ok(n) => {
                            pos += n;
                            if let Some((grace, hard)) = extend {
                                let more = (Instant::now() + grace).min(hard);
                                if more > until {
                                    spin = Some(more);
                                }
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                            if Instant::now() >= until {
                                spin = None;
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    blocked = true;
                    self.set_nb(false)?;
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
                    }
                    // Re-arm the timeout only when it would otherwise overshoot the deadline by > 10%.
                    let want = match self.read_to {
                        Some(t) if t <= left && t * 10 >= left * 9 => t,
                        _ => left,
                    };
                    let wto = self.write_to;
                    self.timeouts(Some(want), wto)?;
                    let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
                    match conn.read(&mut buf[pos..]) {
                        Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                        Ok(n) => pos += n,
                        Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                            if Instant::now() >= deadline {
                                return Err(io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            Ok(blocked)
        }

        pub fn closed(&self) -> bool {
            self.conn.is_none()
        }

        pub fn max_rows(&self) -> u16 {
            self.max_rows
        }

        pub fn close(&mut self) {
            self.shm = None;
            // a striped session ends as a whole: no connection of it is used again
            for mut c in self.extra.drain(..) {
                c.shut();
            }
            self.workers.clear(); // each thread closes its connection and ends
            if let Some(c) = self.conn.take() {
                match c {
                    Conn::Uds(s) => {
                        let _ = s.shutdown(std::net::Shutdown::Both);
                    }
                    Conn::Tls(mut s) => s.shut(),
                }
            }
        }

        /// One call of a striped session ([`pgw_lane::stripe`]): `hdr` (the 48-byte request header) and
        /// part 0 of the body on the primary, the other parts on the further connections, all sent at the
        /// same time; the reply header on the primary, its body read from the connections at the same
        /// time straight into `out`. `bodies` is the body as consecutive slices; `(key, rows)` the adaptive
        /// spin's key. The same header and body bytes as an unstriped call; every part header is checked
        /// against the request id and the reply's length before a byte of `out` is accepted as an answer
        /// (any mismatch, close or timeout is an error, which closes the whole session).
        #[allow(clippy::too_many_arguments)]
        fn trip_striped(
            &mut self,
            key: u32,
            rows: u16,
            hdr: &[u8],
            id: [u8; 16],
            bodies: &[&[u8]],
            out: &mut [u8],
            start: Instant,
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            if !self.workers.is_empty() {
                return self.trip_striped_par(key, rows, hdr, id, bodies, out, start, timeout);
            }
            let deadline = start + timeout;
            let conns = 1 + self.extra.len();
            let total: usize = bodies.iter().map(|b| b.len()).sum();
            let count = stripe::part_count(total, self.stripe_threshold, conns);
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            {
                let Some(Conn::Tls(primary)) = self.conn.as_mut() else { return Err(LaneError::Closed) };
                for i in 0..count {
                    let (a, b) = stripe::part_range(total, count, i);
                    let ph = PartHeader::of(id, total, count, i).encode();
                    let mut parts: Vec<&[u8]> = Vec::with_capacity(bodies.len() + 2);
                    if i == 0 {
                        parts.push(hdr);
                    }
                    parts.push(&ph);
                    parts.extend(stripe::slices_in(bodies, a, b));
                    let c: &mut TlsConn = if i == 0 { primary } else { &mut self.extra[i - 1] };
                    c.seal(&parts)?;
                }
                if count == 1 {
                    primary.flush()?;
                } else {
                    // every connection's records go out at the same time: non-blocking writes in turn
                    let mut fds = Vec::with_capacity(count);
                    loop {
                        fds.clear();
                        for i in 0..count {
                            let c: &mut TlsConn = if i == 0 { primary } else { &mut self.extra[i - 1] };
                            if !c.flush_dontwait()? {
                                fds.push(c.sock.as_raw_fd());
                            }
                        }
                        if fds.is_empty() {
                            break;
                        }
                        let left = deadline.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            return Err(io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
                        }
                        stripe::wait_any(&fds, libc::POLLOUT, left.min(Duration::from_millis(100)));
                    }
                }
            }
            super::wait_prefetch::run();
            let sent = Instant::now();
            let spin = self.spin_for(key, rows);
            let spin_until = if spin.is_zero() { None } else { Some(sent + spin) };
            let mut rb = [0u8; SVC_REPLY_LEN];
            let blocked = self.read_hybrid(&mut rb, spin_until, None, deadline)?;
            let waited = sent.elapsed();
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
            if r.request_id != id {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status.code() != 0 {
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("refusal with a body".into()));
                }
                return Ok((map_service_status(r.status.code()), r.compute_us));
            }
            if r.body_len as usize != out.len() {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            let mut reply_parts = 1;
            if !out.is_empty() {
                let (spin_left, extend) = self.body_spin(spin_until);
                let mut pb = [0u8; PART_HEADER_LEN];
                let mut body_blocked = self.read_hybrid(&mut pb, spin_left, extend, deadline)?;
                let ph = PartHeader::parse(&pb)
                    .filter(|p| p.answers(&id, out.len(), 0, 0, conns))
                    .ok_or_else(|| LaneError::Protocol("reply part does not answer the request".into()))?;
                reply_parts = ph.count as usize;
                body_blocked |= if reply_parts == 1 {
                    self.read_hybrid(out, spin_left, extend, deadline)?
                } else {
                    self.read_striped(out, reply_parts, &id, spin_left, extend, deadline)?
                };
                if body_blocked {
                    self.stats.body_blocked += 1;
                }
            }
            self.set_nb(false)?;
            self.learn(key, rows, waited);
            self.account(spin, waited, start.elapsed(), blocked, r.queue_us, r.compute_us);
            self.stats.striped_up += u64::from(count > 1);
            self.stats.striped_down += u64::from(reply_parts > 1);
            Ok((status::OK, r.compute_us))
        }

        /// [`Self::trip_striped`] with a thread per further connection (`PGW_LANE_STRIPE_THREADS`): each
        /// seals and writes its part of the request and reads and opens its part of the reply while this
        /// thread does the primary's. The reply's part count is the public function of its length that the
        /// service uses ([`stripe::part_count`]; `out.len()` is the reply's length), so the workers wait for
        /// their parts from the moment the request leaves; the primary's part header must name that count.
        /// The same bytes on the same connections as the one-thread session; the same failure rules (a part
        /// that does not answer, a close or a timeout on any connection is an error, which closes the
        /// session). A refusal has no body: the workers' waits are withdrawn, and a part that arrived
        /// anyway is an error.
        #[allow(clippy::too_many_arguments)]
        fn trip_striped_par(
            &mut self,
            key: u32,
            rows: u16,
            hdr: &[u8],
            id: [u8; 16],
            bodies: &[&[u8]],
            out: &mut [u8],
            start: Instant,
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            let deadline = start + timeout;
            let conns = 1 + self.workers.len();
            let total: usize = bodies.iter().map(|b| b.len()).sum();
            let count = stripe::part_count(total, self.stripe_threshold, conns);
            let out_len = out.len();
            let reply_count = if out_len == 0 { 1 } else { stripe::part_count(out_len, self.stripe_threshold, conns) };
            let posted = count.max(reply_count) - 1;
            let out_ptr = out.as_mut_ptr();
            for i in 1..=posted {
                let send = (i < count).then(|| {
                    let (a, b) = stripe::part_range(total, count, i);
                    stripe::PartSend {
                        header: PartHeader::of(id, total, count, i).encode(),
                        slices: stripe::slices_in(bodies, a, b).iter().map(|s| (s.as_ptr(), s.len())).collect(),
                    }
                });
                let recv = (i < reply_count).then(|| {
                    let (a, b) = stripe::part_range(out_len, reply_count, i);
                    stripe::PartRecv {
                        header: true,
                        id,
                        total: out_len,
                        index: i,
                        count: reply_count,
                        conns,
                        // SAFETY: `a <= out_len`: inside (or one past) `out`.
                        buf: unsafe { out_ptr.add(a) },
                        len: b - a,
                        spin: self.worker_spin,
                    }
                });
                // SAFETY: `bodies` and `out` are borrowed for this whole call; the pieces of `out` are
                // disjoint (this thread only touches part 0 below); every job is finished before returning.
                unsafe { self.workers[i - 1].post(stripe::PartJob { send, recv, deadline }) };
            }
            let mine_len = if out_len == 0 { 0 } else { stripe::part_range(out_len, reply_count, 0).1 };
            // SAFETY: part 0 of `out`, which no worker was given.
            let mine = unsafe { std::slice::from_raw_parts_mut(out_ptr, mine_len) };
            let res = self.trip_par_primary(key, rows, hdr, id, bodies, total, count, mine, out_len, reply_count,
                                            start, deadline, timeout);
            let ok_reply = matches!(res, Ok((status::OK, _)));
            let mut werr: Option<LaneError> = None;
            for (k, w) in self.workers[..posted].iter().enumerate() {
                if !ok_reply {
                    w.cancel_recv();
                }
                let had_recv = k + 1 < reply_count;
                match w.finish() {
                    Ok(true) if ok_reply || !had_recv => {}
                    Ok(false) if !ok_reply => {}
                    Ok(_) => {
                        werr.get_or_insert(LaneError::Protocol("reply part without its reply".into()));
                    }
                    Err(e) => {
                        werr.get_or_insert(e.into());
                    }
                }
            }
            match (res, werr) {
                (Err(e), _) => Err(e),
                (Ok(_), Some(e)) => Err(e),
                (Ok(v), None) => Ok(v),
            }
        }

        /// The primary's share of [`Self::trip_striped_par`]: the request header and part 0 out, the reply
        /// header and part 0 (`mine`) in.
        #[allow(clippy::too_many_arguments)]
        fn trip_par_primary(
            &mut self,
            key: u32,
            rows: u16,
            hdr: &[u8],
            id: [u8; 16],
            bodies: &[&[u8]],
            total: usize,
            count: usize,
            mine: &mut [u8],
            out_len: usize,
            reply_count: usize,
            start: Instant,
            deadline: Instant,
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            let conns = 1 + self.workers.len();
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            {
                let Some(Conn::Tls(primary)) = self.conn.as_mut() else { return Err(LaneError::Closed) };
                let (a, b) = stripe::part_range(total, count, 0);
                let ph = PartHeader::of(id, total, count, 0).encode();
                let mut parts: Vec<&[u8]> = Vec::with_capacity(bodies.len() + 2);
                parts.push(hdr);
                parts.push(&ph);
                parts.extend(stripe::slices_in(bodies, a, b));
                primary.seal(&parts)?;
                primary.flush()?;
            }
            super::wait_prefetch::run();
            let sent = Instant::now();
            let spin = self.spin_for(key, rows);
            let spin_until = if spin.is_zero() { None } else { Some(sent + spin) };
            let mut rb = [0u8; SVC_REPLY_LEN];
            let blocked = self.read_hybrid(&mut rb, spin_until, None, deadline)?;
            let waited = sent.elapsed();
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
            if r.request_id != id {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status.code() != 0 {
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("refusal with a body".into()));
                }
                return Ok((map_service_status(r.status.code()), r.compute_us));
            }
            if r.body_len as usize != out_len {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            if out_len != 0 {
                let (spin_left, extend) = self.body_spin(spin_until);
                let mut pb = [0u8; PART_HEADER_LEN];
                let mut body_blocked = self.read_hybrid(&mut pb, spin_left, extend, deadline)?;
                // the count the workers were told to expect, or the session ends
                PartHeader::parse(&pb)
                    .filter(|p| p.answers(&id, out_len, 0, reply_count, conns))
                    .ok_or_else(|| LaneError::Protocol("reply part does not answer the request".into()))?;
                body_blocked |= self.read_hybrid(mine, spin_left, extend, deadline)?;
                if body_blocked {
                    self.stats.body_blocked += 1;
                }
            }
            self.set_nb(false)?;
            self.learn(key, rows, waited);
            self.account(spin, waited, start.elapsed(), blocked, r.queue_us, r.compute_us);
            self.stats.striped_up += u64::from(count > 1);
            self.stats.striped_down += u64::from(reply_count > 1);
            Ok((status::OK, r.compute_us))
        }

        /// Fill `out` (a striped reply body in `count` parts; the primary's part header is already read)
        /// from the session's connections at the same time: non-blocking reads of each in turn while the
        /// spin lasts (as [`Self::read_hybrid`]: extended while bytes keep arriving), then `poll`. Returns
        /// whether it had to block.
        fn read_striped(
            &mut self,
            out: &mut [u8],
            count: usize,
            id: &[u8; 16],
            spin_until: Option<Instant>,
            extend: Option<(Duration, Instant)>,
            deadline: Instant,
        ) -> Result<bool, LaneError> {
            let total = out.len();
            let conns = 1 + self.extra.len();
            let Some(Conn::Tls(primary)) = self.conn.as_mut() else { return Err(LaneError::Closed) };
            let extra = &mut self.extra;
            let mut parts: Vec<PartRead<'_>> = stripe::split_mut(out, 0, total, count)
                .into_iter()
                .map(|(index, buf)| PartRead {
                    index,
                    hdr: [0u8; PART_HEADER_LEN],
                    hgot: if index == 0 { PART_HEADER_LEN } else { 0 },
                    buf,
                    got: 0,
                })
                .collect();
            let mut spin = spin_until;
            let mut blocked = false;
            let mut fds = Vec::with_capacity(count);
            loop {
                fds.clear();
                let mut progress = false;
                for p in parts.iter_mut() {
                    let c: &mut TlsConn = if p.index == 0 { primary } else { &mut extra[p.index - 1] };
                    loop {
                        let in_hdr = p.hgot < PART_HEADER_LEN;
                        if !in_hdr && p.got == p.buf.len() {
                            break;
                        }
                        let r = if in_hdr {
                            c.read_plain(&mut p.hdr[p.hgot..], true)
                        } else {
                            c.read_plain(&mut p.buf[p.got..], true)
                        };
                        match r {
                            Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                            Ok(n) => {
                                progress = true;
                                if in_hdr {
                                    p.hgot += n;
                                    if p.hgot == PART_HEADER_LEN
                                        && !PartHeader::parse(&p.hdr)
                                            .is_some_and(|h| h.answers(id, total, p.index, count, conns))
                                    {
                                        return Err(LaneError::Protocol(
                                            "reply part does not answer the request".into(),
                                        ));
                                    }
                                } else {
                                    p.got += n;
                                }
                            }
                            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                                fds.push(c.sock.as_raw_fd());
                                break;
                            }
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                if fds.is_empty() {
                    return Ok(blocked);
                }
                let now = Instant::now();
                if progress {
                    if let (Some(until), Some((grace, hard))) = (spin, extend) {
                        let more = (now + grace).min(hard);
                        if more > until {
                            spin = Some(more);
                        }
                    }
                    continue;
                }
                match spin {
                    Some(until) if now < until => {
                        std::hint::spin_loop();
                        continue;
                    }
                    _ => spin = None,
                }
                blocked = true;
                let left = deadline.saturating_duration_since(now);
                if left.is_zero() {
                    return Err(io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
                }
                stripe::wait_any(&fds, libc::POLLIN, left.min(Duration::from_millis(100)));
            }
        }

        /// One trip. Returns `(status, compute_us)`; on OK, `out` holds the reply body (its length must be
        /// exactly `out.len()`). Any error closes the channel.
        pub fn trip(
            &mut self,
            h: &RequestHeader,
            body: &[u8],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            let res = self.trip_inner(h, body, out, timeout);
            match &res {
                Ok((s, _)) if status::closing(*s) => self.close(),
                Err(_) => self.close(),
                _ => {}
            }
            res
        }

        fn trip_inner(
            &mut self,
            h: &RequestHeader,
            body: &[u8],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            if self.conn.is_none() {
                return Err(LaneError::Closed);
            }
            if h.body_len as usize != body.len() || h.rows == 0 {
                return Err(LaneError::Protocol("header does not describe the body".into()));
            }
            if self.framing == Framing::Service {
                return self.trip_service(h, body, out, timeout);
            }
            let start = Instant::now();
            let deadline = start + timeout;
            let hdr = h.encode();
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
            conn.send(&hdr, body, &mut self.scratch)?;
            let written = Instant::now();
            super::wait_prefetch::run();
            let sent = Instant::now();
            self.stats.send_ns += (written - start).as_nanos() as u64;
            self.stats.wait_work_ns += (sent - written).as_nanos() as u64;
            let spin = self.spin_for(u32::from(h.linear), h.rows);
            let spin_until = if spin.is_zero() { None } else { Some(sent + spin) };
            let mut rh = [0u8; REPLY_LEN];
            let blocked = self.read_hybrid(&mut rh, spin_until, None, deadline)?;
            let waited = sent.elapsed();
            let r = ReplyHeader::decode(&rh).map_err(LaneError::Protocol)?;
            if r.kind != KIND_TRIP_REPLY || r.request_id != h.request_id || r.linear != h.linear || r.rows != h.rows {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status != status::OK {
                return Ok((r.status, r.compute_us));
            }
            if r.body_len as usize != out.len() {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            let (spin_left, extend) = self.body_spin(spin_until);
            if self.read_hybrid(out, spin_left, extend, deadline)? {
                self.stats.body_blocked += 1;
            }
            self.set_nb(false)?;
            self.learn(u32::from(h.linear), h.rows, waited);
            self.account(spin, waited, start.elapsed(), blocked, 0, r.compute_us);
            Ok((status::OK, r.compute_us))
        }

        /// Spin deadline for a reply body whose header has arrived (the body follows in the same write):
        /// what is left of the header's spin, and with the adaptive spin at least 50 us more, extended
        /// while the body's bytes keep arriving (`read_hybrid`'s `extend`): a quarter of the cap (50 to
        /// 250 us) past the last byte, at most the cap after the header. A link that delivers the body
        /// over hundreds of microseconds (150 KB at 2 Gbit/s: 600 us) no longer ends the spin inside it.
        fn body_spin(&self, spin_until: Option<Instant>) -> (Option<Instant>, Option<(Duration, Instant)>) {
            let now = Instant::now();
            let left = spin_until.filter(|t| now < *t);
            if self.spin_auto.is_zero() {
                return (left, None);
            }
            let more = now + Duration::from_micros(50);
            let grace = (self.spin_auto / 4).clamp(Duration::from_micros(50), Duration::from_micros(250));
            (Some(left.map_or(more, |t| t.max(more))), Some((grace, now + self.spin_auto)))
        }

        /// One service-lane (A1) call: the same public fields (request id, linear, rows, ring, deadline,
        /// body length) in the 48-byte header, the same body; the status is mapped to this client's codes.
        fn trip_service(
            &mut self,
            h: &RequestHeader,
            body: &[u8],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            let start = Instant::now();
            let deadline = start + timeout;
            let hdr = SvcRequest {
                kind: SvcKind::Call,
                request_id: h.request_id,
                linear: u32::from(h.linear),
                rows: h.rows,
                ring: u16::from(h.ring),
                deadline_ms: h.deadline_ms,
                body_len: h.body_len,
            }
            .encode();
            if self.shm.is_some() {
                return self.trip_shm(h, &hdr, body, out, start, deadline);
            }
            if !self.extra.is_empty() || !self.workers.is_empty() {
                let (key, id) = (u32::from(h.linear), h.request_id);
                return self.trip_striped(key, h.rows, &hdr, id, &[body], out, start, timeout);
            }
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
            conn.send(&hdr, body, &mut self.scratch)?;
            let written = Instant::now();
            super::wait_prefetch::run();
            let sent = Instant::now();
            self.stats.send_ns += (written - start).as_nanos() as u64;
            self.stats.wait_work_ns += (sent - written).as_nanos() as u64;
            let spin = self.spin_for(u32::from(h.linear), h.rows);
            let spin_until = if spin.is_zero() { None } else { Some(sent + spin) };
            let mut rb = [0u8; SVC_REPLY_LEN];
            let blocked = self.read_hybrid(&mut rb, spin_until, None, deadline)?;
            let waited = sent.elapsed();
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
            if r.request_id != h.request_id {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status.code() != 0 {
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("refusal with a body".into()));
                }
                return Ok((map_service_status(r.status.code()), r.compute_us));
            }
            if r.body_len as usize != out.len() {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            let (spin_left, extend) = self.body_spin(spin_until);
            if self.read_hybrid(out, spin_left, extend, deadline)? {
                self.stats.body_blocked += 1;
            }
            self.set_nb(false)?;
            self.learn(u32::from(h.linear), h.rows, waited);
            self.account(spin, waited, start.elapsed(), blocked, r.queue_us, r.compute_us);
            Ok((status::OK, r.compute_us))
        }

        /// One lane-format-2 `multi` call (service framing on a socket, never shm): the items of one batched
        /// trip (an item may have more rows than one `call` serves; all items at most `MAX_MULTI_ROWS`),
        /// `items[i] = (linear index, rows)` with `bodies[i]` its `x_hat`, in one frame (48-byte header
        /// version 2, the 8-byte item table, the bodies in order); `out` receives the items' `y_hat` in
        /// order (its length must be exactly the reply's). Returns `(status, compute_us)`; any error closes
        /// the channel, as does a closing status.
        #[allow(clippy::too_many_arguments)]
        pub fn trip_multi(
            &mut self,
            ring: u16,
            items: &[(u32, u16)],
            request_id: [u8; 16],
            deadline_ms: u32,
            bodies: &[&[u8]],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            let res = self.trip_multi_inner(ring, items, request_id, deadline_ms, bodies, out, timeout);
            match &res {
                Ok((s, _)) if status::closing(*s) => self.close(),
                Err(_) => self.close(),
                _ => {}
            }
            res
        }

        #[allow(clippy::too_many_arguments)]
        fn trip_multi_inner(
            &mut self,
            ring: u16,
            items: &[(u32, u16)],
            request_id: [u8; 16],
            deadline_ms: u32,
            bodies: &[&[u8]],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            if self.conn.is_none() {
                return Err(LaneError::Closed);
            }
            if self.framing != Framing::Service || self.shm.is_some() {
                return Err(LaneError::Protocol("multi calls need a service-lane socket connection".into()));
            }
            let n = items.len();
            if n == 0 || n > usize::from(pgw_lane::proto::MAX_ITEMS) || bodies.len() != n {
                return Err(LaneError::Protocol("multi call: bad item count".into()));
            }
            let mut total: u32 = 0;
            let mut table = Vec::with_capacity(n * pgw_lane::proto::ITEM_LEN);
            let mut its = Vec::with_capacity(n);
            for &(linear, rows) in items {
                if rows == 0 {
                    return Err(LaneError::Protocol("multi call: an item without rows".into()));
                }
                total += u32::from(rows);
                its.push(pgw_lane::proto::Item { linear, rows });
            }
            if total > u32::from(pgw_lane::proto::MAX_MULTI_ROWS) {
                return Err(LaneError::Protocol("multi call: too many rows".into()));
            }
            pgw_lane::proto::encode_items(&its, &mut table);
            let body_len: u64 = table.len() as u64 + bodies.iter().map(|b| b.len() as u64).sum::<u64>();
            let body_len = u32::try_from(body_len).map_err(|_| LaneError::Protocol("multi call too large".into()))?;
            let start = Instant::now();
            let deadline = start + timeout;
            let hdr = SvcRequest {
                kind: SvcKind::Multi,
                request_id,
                linear: n as u32,
                rows: total as u16,
                ring,
                deadline_ms,
                body_len,
            }
            .encode();
            // the adaptive spin learns multi calls under their own key: (first linear | bit 31, total rows)
            let key = items[0].0 | 0x8000_0000;
            let mut parts: Vec<&[u8]> = Vec::with_capacity(n + 2);
            parts.push(&hdr);
            parts.push(&table);
            parts.extend_from_slice(bodies);
            if !self.extra.is_empty() || !self.workers.is_empty() {
                return self.trip_striped(key, total as u16, &hdr, request_id, &parts[1..], out, start, timeout);
            }
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
            conn.send_parts(&parts)?;
            super::wait_prefetch::run();
            let sent = Instant::now();
            let spin = self.spin_for(key, total as u16);
            let spin_until = if spin.is_zero() { None } else { Some(sent + spin) };
            let mut rb = [0u8; SVC_REPLY_LEN];
            let blocked = self.read_hybrid(&mut rb, spin_until, None, deadline)?;
            let waited = sent.elapsed();
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
            if r.request_id != request_id {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status.code() != 0 {
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("refusal with a body".into()));
                }
                return Ok((map_service_status(r.status.code()), r.compute_us));
            }
            if r.body_len as usize != out.len() {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            let (spin_left, extend) = self.body_spin(spin_until);
            if self.read_hybrid(out, spin_left, extend, deadline)? {
                self.stats.body_blocked += 1;
            }
            self.set_nb(false)?;
            self.learn(key, total as u16, waited);
            self.account(spin, waited, start.elapsed(), blocked, r.queue_us, r.compute_us);
            Ok((status::OK, r.compute_us))
        }


        // -----------------------------------------------------------------------------------------
        // several connections driven by one thread (a row split, `crate::rowgroup`)
        // -----------------------------------------------------------------------------------------

        /// True when this connection can take part in a multiplexed call ([`mux_call`]): service frames on
        /// one socket (not shm, not striped).
        pub fn mux_capable(&self) -> bool {
            self.conn.is_some()
                && self.framing == Framing::Service
                && self.shm.is_none()
                && self.extra.is_empty()
                && self.workers.is_empty()
        }

        /// Write one request frame (`parts` in order), blocking, bounded by `timeout`.
        fn mux_send(&mut self, parts: &[&[u8]], timeout: Duration) -> Result<(), LaneError> {
            self.set_nb(false)?;
            let rto = self.read_to;
            let wto = Some(match self.write_to {
                Some(t) if t <= timeout && t * 10 >= timeout * 9 => t,
                _ => timeout.max(Duration::from_millis(1)),
            });
            self.timeouts(rto, wto)?;
            let conn = self.conn.as_mut().ok_or(LaneError::Closed)?;
            conn.send_parts(parts)?;
            Ok(())
        }

        fn read_nb(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            match self.conn.as_mut().ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "closed"))? {
                Conn::Uds(s) => recv_dontwait(s, buf),
                Conn::Tls(t) => t.read_plain(buf, true),
            }
        }

        fn mux_fd(&self) -> Option<std::os::fd::RawFd> {
            match self.conn.as_ref()? {
                Conn::Uds(s) => Some(s.as_raw_fd()),
                Conn::Tls(t) => Some(t.sock.as_raw_fd()),
            }
        }

        /// Read what has arrived of this connection's reply to request `rid`, without blocking. `Ok(None)`:
        /// more to come; `Ok(Some((status, compute_us, queue_us)))`: the reply is complete (`out` holds its
        /// body when the status is OK; a refusal has none). The same checks as [`Channel::trip`]'s: the
        /// request id, no body on a refusal, a body of exactly `out.len()` bytes.
        fn mux_poll(
            &mut self,
            st: &mut MuxRecv,
            rid: &[u8; 16],
            out: &mut [u8],
        ) -> Result<Option<(u8, u32, u32)>, LaneError> {
            loop {
                if st.head.is_none() {
                    match self.read_nb(&mut st.rb[st.hgot..]) {
                        Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                        Ok(n) => {
                            st.hgot += n;
                            st.moved = true;
                            if st.hgot < SVC_REPLY_LEN {
                                continue;
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e.into()),
                    }
                    let r = SvcReply::parse(&st.rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
                    if &r.request_id != rid {
                        return Err(LaneError::Protocol("reply does not answer the request".into()));
                    }
                    if r.status.code() != 0 {
                        if r.body_len != 0 {
                            return Err(LaneError::Protocol("refusal with a body".into()));
                        }
                        return Ok(Some((map_service_status(r.status.code()), r.compute_us, r.queue_us)));
                    }
                    if r.body_len as usize != out.len() {
                        return Err(LaneError::Protocol("reply body has the wrong length".into()));
                    }
                    st.head = Some((r.compute_us, r.queue_us));
                    st.head_at = Some(Instant::now());
                }
                if st.got == out.len() {
                    let (c, q) = st.head.unwrap_or((0, 0));
                    return Ok(Some((status::OK, c, q)));
                }
                match self.read_nb(&mut out[st.got..]) {
                    Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                    Ok(n) => {
                        st.got += n;
                        st.moved = true;
                    }
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(None),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }

        /// One service-lane call through the shm segment: the same header and body bytes as on the
        /// socket, written into the segment; the reply header and body read back from it.
        fn trip_shm(
            &mut self,
            h: &RequestHeader,
            hdr: &[u8],
            body: &[u8],
            out: &mut [u8],
            start: Instant,
            deadline: Instant,
        ) -> Result<(u8, u32), LaneError> {
            let spin = self.spin_for(u32::from(h.linear), h.rows);
            let (Some(Conn::Uds(sock)), Some(sc)) = (self.conn.as_ref(), self.shm.as_mut()) else {
                return Err(LaneError::Closed);
            };
            let reg = &sc.reg;
            if body.len() > reg.req_cap() || out.len() > reg.rep_cap() {
                return Err(LaneError::Protocol("call does not fit the shm segment".into()));
            }
            reg.write(reg.req_body(), body);
            reg.write(shm::OFF_REQ_HDR, hdr);
            sc.seq = sc.seq.wrapping_add(1);
            let seq = sc.seq;
            reg.req_seq().store(seq, Ordering::SeqCst);
            if reg.srv_parked().load(Ordering::SeqCst) != 0 {
                shm::ring(sock)?;
            }
            super::wait_prefetch::run();
            let sent = Instant::now();
            let ready = || reg.rep_seq().load(Ordering::Acquire) == seq;
            let mut blocked = false;
            let spin_until = sent + spin;
            let mut i: u32 = 0;
            while !ready() {
                i = i.wrapping_add(1);
                if i % 32 == 0 && Instant::now() >= spin_until {
                    // park: flag, re-check, block on the doorbell (bounded by the deadline)
                    blocked = true;
                    loop {
                        if shm::park_or_ready(reg.cli_parked(), &ready) {
                            break;
                        }
                        let left = deadline.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            reg.cli_parked().store(0, Ordering::SeqCst);
                            return Err(io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
                        }
                        sock.set_read_timeout(Some(left))?;
                        let w = shm::wait_bell(sock);
                        reg.cli_parked().store(0, Ordering::SeqCst);
                        match w? {
                            shm::Wake::Closed => return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into()),
                            shm::Wake::Rang | shm::Wake::Timeout => {}
                        }
                        if ready() {
                            break;
                        }
                    }
                    break;
                }
                std::hint::spin_loop();
            }
            let waited = sent.elapsed();
            let mut rb = [0u8; SVC_REPLY_LEN];
            reg.read(shm::OFF_REP_HDR, &mut rb);
            let r = SvcReply::parse(&rb).ok_or_else(|| LaneError::Protocol("not a lane reply".into()))?;
            if r.request_id != h.request_id {
                return Err(LaneError::Protocol("reply does not answer the request".into()));
            }
            if r.status.code() != 0 {
                if r.body_len != 0 {
                    return Err(LaneError::Protocol("refusal with a body".into()));
                }
                return Ok((map_service_status(r.status.code()), r.compute_us));
            }
            if r.body_len as usize != out.len() {
                return Err(LaneError::Protocol("reply body has the wrong length".into()));
            }
            reg.read(reg.rep_body(), out);
            // the socket's read timeout was changed while parked: let `timeouts` re-arm it
            if blocked {
                self.read_to = None;
            }
            self.learn(u32::from(h.linear), h.rows, waited);
            self.account(spin, waited, start.elapsed(), blocked, r.queue_us, r.compute_us);
            Ok((status::OK, r.compute_us))
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Python
    // ---------------------------------------------------------------------------------------------


    /// What has arrived of one connection's reply in a multiplexed call.
    struct MuxRecv {
        rb: [u8; SVC_REPLY_LEN],
        hgot: usize,
        got: usize,
        /// `(compute_us, queue_us)` of an OK reply header.
        head: Option<(u32, u32)>,
        head_at: Option<Instant>,
        /// Bytes arrived in the last poll.
        moved: bool,
    }

    /// One call on several connections from one thread (a row split: `crate::rowgroup`): the same frame
    /// (`parts`, starting with the 48-byte header of request `rid`) is written to every connection, then the
    /// replies are read as they arrive, each into its own buffer `outs[i]`, with non-blocking reads on every
    /// connection in turn (a spin as long as the connections' own reply spin for `(key, rows)`, then a `poll`
    /// on the sockets still expected). Every reply gets the single connection's checks.
    ///
    /// Returns one result per connection, `(status, compute_us)` as [`Channel::trip`], and in `ns[i]` the
    /// time from the start of the call to connection `i`'s complete reply. After the first error the call
    /// stops: the connections not finished by then report [`LaneError::Closed`] and must be closed by the
    /// caller (their replies were not read), as must the failed one.
    #[allow(clippy::too_many_arguments)]
    fn mux_call(
        chans: &mut [&mut Channel],
        parts: &[&[u8]],
        rid: [u8; 16],
        key: u32,
        rows: u16,
        outs: &mut [&mut [u8]],
        timeout: Duration,
        ns: &mut [u64],
    ) -> Vec<Result<(u8, u32), LaneError>> {
        let n = chans.len();
        let start = Instant::now();
        let deadline = start + timeout;
        let mut res: Vec<Option<Result<(u8, u32), LaneError>>> = (0..n).map(|_| None).collect();
        let fail = |mut res: Vec<Option<Result<(u8, u32), LaneError>>>, i: usize, e: LaneError| {
            res[i] = Some(Err(e));
            res.into_iter().map(|r| r.unwrap_or(Err(LaneError::Closed))).collect::<Vec<_>>()
        };
        for i in 0..n {
            if let Err(e) = chans[i].mux_send(parts, timeout) {
                return fail(res, i, e);
            }
        }
        super::wait_prefetch::run();
        let sent = Instant::now();
        let spin = chans.iter().map(|c| c.spin_for(key, rows)).max().unwrap_or(Duration::ZERO);
        let auto = chans.iter().map(|c| c.spin_auto).max().unwrap_or(Duration::ZERO);
        let grace = if auto.is_zero() {
            Duration::ZERO
        } else {
            (auto / 4).clamp(Duration::from_micros(50), Duration::from_micros(250))
        };
        let hard = sent + spin + auto;
        let mut spin_until = sent + spin;
        let mut blocked = false;
        let mut st: Vec<MuxRecv> = (0..n)
            .map(|_| MuxRecv { rb: [0u8; SVC_REPLY_LEN], hgot: 0, got: 0, head: None, head_at: None, moved: false })
            .collect();
        loop {
            let mut pending = 0usize;
            let mut moved = false;
            for i in 0..n {
                if res[i].is_some() {
                    continue;
                }
                st[i].moved = false;
                match chans[i].mux_poll(&mut st[i], &rid, outs[i]) {
                    Ok(Some((s, c, q))) => {
                        let total = start.elapsed();
                        ns[i] = total.as_nanos() as u64;
                        if s == status::OK {
                            let waited = st[i].head_at.map_or(total, |t| t.saturating_duration_since(sent));
                            chans[i].learn(key, rows, waited);
                            chans[i].account(spin, waited, total, blocked, q, c);
                        }
                        res[i] = Some(Ok((s, c)));
                    }
                    Ok(None) => pending += 1,
                    Err(e) => return fail(res, i, e),
                }
                moved |= st[i].moved;
            }
            if pending == 0 {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                let i = res.iter().position(Option::is_none).unwrap_or(0);
                return fail(res, i, io::Error::new(io::ErrorKind::TimedOut, "lane trip timed out").into());
            }
            if moved && !grace.is_zero() {
                // bytes keep arriving: keep polling a little past the last of them (as a single
                // connection's body spin does), never past the cap
                spin_until = spin_until.max((now + grace).min(hard));
            }
            if now < spin_until {
                std::hint::spin_loop();
            } else {
                blocked = true;
                let fds: Vec<std::os::fd::RawFd> =
                    (0..n).filter(|&i| res[i].is_none()).filter_map(|i| chans[i].mux_fd()).collect();
                stripe::wait_any(&fds, libc::POLLIN, (deadline - now).min(Duration::from_millis(100)));
            }
        }
        res.into_iter().map(|r| r.unwrap_or(Err(LaneError::Closed))).collect()
    }

    /// One trip on several connections at the same time from one thread ([`mux_call`]): the same header and
    /// body to each, reply `i` into `outs[i]`.
    pub(crate) fn mux_trip(
        chans: &mut [&mut Channel],
        h: &RequestHeader,
        body: &[u8],
        outs: &mut [&mut [u8]],
        timeout: Duration,
        ns: &mut [u64],
    ) -> Vec<Result<(u8, u32), LaneError>> {
        if h.body_len as usize != body.len() || h.rows == 0 {
            return (0..chans.len())
                .map(|_| Err(LaneError::Protocol("header does not describe the body".into())))
                .collect();
        }
        let hdr = SvcRequest {
            kind: SvcKind::Call,
            request_id: h.request_id,
            linear: u32::from(h.linear),
            rows: h.rows,
            ring: u16::from(h.ring),
            deadline_ms: h.deadline_ms,
            body_len: h.body_len,
        }
        .encode();
        mux_call(chans, &[&hdr, body], h.request_id, u32::from(h.linear), h.rows, outs, timeout, ns)
    }

    /// One lane-format-2 `multi` call on several connections at the same time from one thread: the frame of
    /// [`Channel::trip_multi`] (the same checks of the item list) to each, reply `i` into `outs[i]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mux_trip_multi(
        chans: &mut [&mut Channel],
        ring: u16,
        items: &[(u32, u16)],
        request_id: [u8; 16],
        deadline_ms: u32,
        bodies: &[&[u8]],
        outs: &mut [&mut [u8]],
        timeout: Duration,
        ns: &mut [u64],
    ) -> Vec<Result<(u8, u32), LaneError>> {
        let bad = |m: &str| (0..chans.len()).map(|_| Err(LaneError::Protocol(m.into()))).collect::<Vec<_>>();
        let n = items.len();
        if n == 0 || n > usize::from(pgw_lane::proto::MAX_ITEMS) || bodies.len() != n {
            return bad("multi call: bad item count");
        }
        let mut total: u32 = 0;
        let mut its = Vec::with_capacity(n);
        for &(linear, rows) in items {
            if rows == 0 {
                return bad("multi call: an item without rows");
            }
            total += u32::from(rows);
            its.push(pgw_lane::proto::Item { linear, rows });
        }
        if total > u32::from(pgw_lane::proto::MAX_MULTI_ROWS) {
            return bad("multi call: too many rows");
        }
        let mut table = Vec::with_capacity(n * pgw_lane::proto::ITEM_LEN);
        pgw_lane::proto::encode_items(&its, &mut table);
        let body_len: u64 = table.len() as u64 + bodies.iter().map(|b| b.len() as u64).sum::<u64>();
        let Ok(body_len) = u32::try_from(body_len) else {
            return bad("multi call too large");
        };
        let hdr = SvcRequest {
            kind: SvcKind::Multi,
            request_id,
            linear: n as u32,
            rows: total as u16,
            ring,
            deadline_ms,
            body_len,
        }
        .encode();
        let mut parts: Vec<&[u8]> = Vec::with_capacity(n + 2);
        parts.push(&hdr);
        parts.push(&table);
        parts.extend_from_slice(bodies);
        // the adaptive spin learns multi calls under their own key, as `Channel::trip_multi` does
        mux_call(chans, &parts, request_id, items[0].0 | 0x8000_0000, total as u16, outs, timeout, ns)
    }

    fn secs(timeout_s: f64) -> PyResult<Duration> {
        if !(timeout_s.is_finite() && timeout_s > 0.0 && timeout_s < 1e7) {
            return Err(PyValueError::new_err("timeout_s must be a positive number of seconds"));
        }
        Ok(Duration::from_secs_f64(timeout_s))
    }

    /// One lane connection (see the module docs). Thread-safe: one trip at a time (a lock).
    #[pyclass(module = "pgw_fast", name = "TripChannel", frozen)]
    pub struct TripChannel {
        inner: Arc<Mutex<Channel>>,
        max_rows: u16,
        /// A row split (`TripChannel.row_group`): `inner` is shard 0's connection, the group holds the
        /// further shards' ([`crate::rowgroup`]). `None`: one provider, as before.
        group: Option<crate::rowgroup::RowGroup>,
    }

    impl TripChannel {
        fn wrap(ch: Channel) -> Self {
            let max_rows = ch.max_rows();
            TripChannel { inner: Arc::new(Mutex::new(ch)), max_rows, group: None }
        }

        /// One trip for crate callers (the native per-trip driver, `tripnative.rs`): [`Channel::trip`]
        /// under the channel's lock. Call without the GIL. Any error closes the channel.
        pub(crate) fn trip_raw(
            &self,
            h: &RequestHeader,
            body: &[u8],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            if let Some(g) = &self.group {
                return g.trip(&self.inner, h, body, out, timeout);
            }
            self.inner.lock().unwrap_or_else(|p| p.into_inner()).trip(h, body, out, timeout)
        }

        /// Largest rows per trip (crate callers; the hello ack's).
        pub(crate) fn max_rows_raw(&self) -> u16 {
            self.max_rows
        }

        /// One lane-format-2 `multi` call for crate callers (the native decode driver's several-answer
        /// passes, `decode.rs`): [`Channel::trip_multi`] under the channel's lock. Call without the GIL.
        /// Any error closes the channel (as does a closing status).
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn trip_multi_raw(
            &self,
            ring: u16,
            items: &[(u32, u16)],
            request_id: [u8; 16],
            deadline_ms: u32,
            bodies: &[&[u8]],
            out: &mut [u8],
            timeout: Duration,
        ) -> Result<(u8, u32), LaneError> {
            if let Some(g) = &self.group {
                return g.trip_multi(&self.inner, ring, items, request_id, deadline_ms, bodies, out, timeout);
            }
            self.inner.lock().unwrap_or_else(|p| p.into_inner()).trip_multi(ring, items, request_id, deadline_ms,
                                                                             bodies, out, timeout)
        }

        /// True when the connection runs over the shm segment (no multi calls there).
        pub(crate) fn is_shm_raw(&self) -> bool {
            self.inner.lock().unwrap_or_else(|p| p.into_inner()).transport() == "shm"
        }
    }

    #[pymethods]
    impl TripChannel {
        /// Connect to the lane's Unix domain socket at `path` and present `ticket` (32 bytes).
        #[staticmethod]
        #[pyo3(signature = (path, ticket, timeout_s, spin_us = 50))]
        fn connect_uds(
            py: Python<'_>,
            path: String,
            ticket: &Bound<'_, PyAny>,
            timeout_s: f64,
            spin_us: u64,
        ) -> PyResult<Self> {
            let t = ticket_of(ticket)?;
            let to = secs(timeout_s)?;
            let spin = Duration::from_micros(spin_us.min(1_000_000));
            let ch = py.allow_threads(|| {
                let sock = connect_uds_timeout(&path, to)?;
                Channel::over_uds(sock, &t, to, spin)
            });
            Ok(Self::wrap(ch.map_err(to_py)?))
        }

        /// Connect to `host:port` with TLS 1.3, verifying the server as `server_name` against `ca_pem`
        /// (PEM bundle), and present `ticket`. There is no plaintext TCP variant.
        #[staticmethod]
        #[pyo3(signature = (host, port, server_name, ca_pem, ticket, timeout_s, spin_us = 50))]
        #[allow(clippy::too_many_arguments)]
        fn connect_tls(
            py: Python<'_>,
            host: String,
            port: u16,
            server_name: String,
            ca_pem: Vec<u8>,
            ticket: &Bound<'_, PyAny>,
            timeout_s: f64,
            spin_us: u64,
        ) -> PyResult<Self> {
            let t = ticket_of(ticket)?;
            let to = secs(timeout_s)?;
            let spin = Duration::from_micros(spin_us.min(1_000_000));
            let ch = py.allow_threads(|| Channel::connect_tls(&host, port, &server_name, &ca_pem, &t, to, spin));
            Ok(Self::wrap(ch.map_err(to_py)?))
        }

        /// Connect to the **service** lane's Unix domain socket (`rust/pgw-lane` frames, `pgw.service.lane`)
        /// and present `ticket`; `max_rows` is the ticket's.
        #[staticmethod]
        #[pyo3(signature = (path, ticket, timeout_s, max_rows, spin_us = 50))]
        fn connect_service_uds(
            py: Python<'_>,
            path: String,
            ticket: &Bound<'_, PyAny>,
            timeout_s: f64,
            max_rows: u16,
            spin_us: u64,
        ) -> PyResult<Self> {
            let t = ticket_of(ticket)?;
            let to = secs(timeout_s)?;
            let spin = Duration::from_micros(spin_us.min(1_000_000));
            let ch = py.allow_threads(|| {
                let sock = connect_uds_timeout(&path, to)?;
                Channel::over_uds_service(sock, &t, to, spin, max_rows)
            });
            Ok(Self::wrap(ch.map_err(to_py)?))
        }

        /// Connect to the **service** lane on `host:port` with TLS 1.3 (server verified as `server_name`
        /// against `ca_pem`; with `client_cert_pem` / `client_key_pem` it presents that client certificate)
        /// and present `ticket`; `max_rows` is the ticket's. There is no plaintext TCP variant.
        ///
        /// `stripes` >= 2 (opt-in; pass it only when the service's ticket offered `stripes`): carry the
        /// session's bodies over that many TLS connections to the same address, each with the same
        /// certificate checks (`rust/pgw-lane/src/stripe.rs`); bodies smaller than `stripe_threshold`
        /// bytes (0 = the service's default) use the first connection alone. A service that does not
        /// offer it leaves the session on one connection (`stripes` then reads 1).
        #[staticmethod]
        #[pyo3(signature = (host, port, server_name, ca_pem, ticket, timeout_s, max_rows, spin_us = 50,
                            client_cert_pem = None, client_key_pem = None, stripes = 0, stripe_threshold = 0))]
        #[allow(clippy::too_many_arguments)]
        fn connect_service_tls(
            py: Python<'_>,
            host: String,
            port: u16,
            server_name: String,
            ca_pem: Vec<u8>,
            ticket: &Bound<'_, PyAny>,
            timeout_s: f64,
            max_rows: u16,
            spin_us: u64,
            client_cert_pem: Option<Vec<u8>>,
            client_key_pem: Option<Vec<u8>>,
            stripes: u16,
            stripe_threshold: u32,
        ) -> PyResult<Self> {
            let t = ticket_of(ticket)?;
            let to = secs(timeout_s)?;
            let spin = Duration::from_micros(spin_us.min(1_000_000));
            let key = client_key_pem.map(zeroize::Zeroizing::new);
            let client = match (&client_cert_pem, &key) {
                (Some(c), Some(k)) => Some((c.as_slice(), k.as_slice())),
                (None, None) => None,
                _ => return Err(PyValueError::new_err("client_cert_pem and client_key_pem go together")),
            };
            let ch = py.allow_threads(|| {
                let mut ch =
                    Channel::connect_tls_service(&host, port, &server_name, &ca_pem, client, &t, to, spin, max_rows)?;
                if stripes >= 2 {
                    ch.stripe(stripes, stripe_threshold, to)?;
                }
                Ok(ch)
            });
            Ok(Self::wrap(ch.map_err(to_py)?))
        }

        /// One trip: send the header and `body` (`x_hat`), read the reply into `out` (writable, exactly the
        /// reply's size). Returns `(status, compute_us)`. GIL released throughout. Raises `OSError` /
        /// `ValueError` (the channel is then closed).
        #[pyo3(signature = (ring, linear, rows, request_id, deadline_ms, body, out, timeout_s))]
        #[allow(clippy::too_many_arguments)]
        fn trip(
            &self,
            py: Python<'_>,
            ring: u8,
            linear: u16,
            rows: u16,
            request_id: &[u8],
            deadline_ms: u32,
            body: &Bound<'_, PyAny>,
            out: &Bound<'_, PyAny>,
            timeout_s: f64,
        ) -> PyResult<(u8, u32)> {
            let rid = rid_of(request_id)?;
            let to = secs(timeout_s)?;
            let bb = PyBuffer::<u8>::get(body).map_err(|_| PyTypeError::new_err("body must be a bytes-like object"))?;
            let ob = PyBuffer::<u8>::get(out).map_err(|_| PyTypeError::new_err("out must be a writable buffer"))?;
            if !bb.is_c_contiguous() || !ob.is_c_contiguous() {
                return Err(PyValueError::new_err("body and out must be C-contiguous"));
            }
            if ob.readonly() {
                return Err(PyValueError::new_err("out must be writable"));
            }
            let blen = bb.len_bytes();
            let olen = ob.len_bytes();
            if rows == 0 {
                return Err(PyValueError::new_err("rows must be >= 1"));
            }
            let body_len = u32::try_from(blen).map_err(|_| PyValueError::new_err("body too large"))?;
            // `src` and `dst` below must not alias (a `&[u8]` and a `&mut [u8]` over shared bytes is UB).
            let (bp, op) = (bb.buf_ptr() as usize, ob.buf_ptr() as usize);
            if blen > 0 && olen > 0 && bp < op.saturating_add(olen) && op < bp.saturating_add(blen) {
                return Err(PyValueError::new_err("body and out must not overlap"));
            }
            // SAFETY: both buffers are C-contiguous exports held (`bb`, `ob`) until this function returns, so
            // the memory stays valid and the exporter cannot resize it (bytearray / numpy refuse while
            // exported); `out` is writable. Python code may still touch `out` concurrently from another
            // thread, which is the caller's contract (it owns the buffer for the duration of the trip).
            let src: &[u8] = unsafe { std::slice::from_raw_parts(bb.buf_ptr().cast::<u8>(), blen) };
            let dst: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(ob.buf_ptr().cast::<u8>(), olen) };
            let h = RequestHeader { ring, linear, rows, deadline_ms, body_len, request_id: rid };
            let res = py.allow_threads(|| self.trip_raw(&h, src, dst, to));
            drop(bb);
            drop(ob);
            res.map_err(to_py)
        }

        /// Lane format 2 (service framing on a socket): one `multi` call carrying the items of one batched
        /// trip. `linears[i]`, `rows[i]`, `bodies[i]` (bytes-like, `x_hat`) describe item `i`; `out` (writable,
        /// exactly the reply's size) receives the items' `y_hat` in order. Returns `(status, compute_us)`.
        /// GIL released throughout. Raises `OSError` / `ValueError` (the channel is then closed).
        #[pyo3(signature = (ring, linears, rows, request_id, deadline_ms, bodies, out, timeout_s))]
        #[allow(clippy::too_many_arguments)]
        fn trip_multi(
            &self,
            py: Python<'_>,
            ring: u16,
            linears: Vec<u32>,
            rows: Vec<u16>,
            request_id: &[u8],
            deadline_ms: u32,
            bodies: Vec<Bound<'_, PyAny>>,
            out: &Bound<'_, PyAny>,
            timeout_s: f64,
        ) -> PyResult<(u8, u32)> {
            let rid = rid_of(request_id)?;
            let to = secs(timeout_s)?;
            if linears.len() != rows.len() || linears.len() != bodies.len() || linears.is_empty() {
                return Err(PyValueError::new_err("linears, rows and bodies must have the same (non-zero) length"));
            }
            let ob = PyBuffer::<u8>::get(out).map_err(|_| PyTypeError::new_err("out must be a writable buffer"))?;
            if !ob.is_c_contiguous() || ob.readonly() {
                return Err(PyValueError::new_err("out must be a writable C-contiguous buffer"));
            }
            let olen = ob.len_bytes();
            let op = ob.buf_ptr() as usize;
            let mut bufs = Vec::with_capacity(bodies.len());
            for b in &bodies {
                let bb =
                    PyBuffer::<u8>::get(b).map_err(|_| PyTypeError::new_err("bodies must be bytes-like objects"))?;
                if !bb.is_c_contiguous() {
                    return Err(PyValueError::new_err("bodies must be C-contiguous"));
                }
                let (bp, blen) = (bb.buf_ptr() as usize, bb.len_bytes());
                // `src` and `dst` below must not alias (a `&[u8]` and a `&mut [u8]` over shared bytes is UB)
                if blen > 0 && olen > 0 && bp < op.saturating_add(olen) && op < bp.saturating_add(blen) {
                    return Err(PyValueError::new_err("bodies and out must not overlap"));
                }
                bufs.push(bb);
            }
            // SAFETY: as in `trip`: every buffer is a C-contiguous export held until this function returns
            // (`bufs`, `ob`), so the memory stays valid and cannot be resized; `out` is writable and overlaps
            // no body.
            let srcs: Vec<&[u8]> = bufs
                .iter()
                .map(|bb| unsafe { std::slice::from_raw_parts(bb.buf_ptr().cast::<u8>(), bb.len_bytes()) })
                .collect();
            let dst: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(ob.buf_ptr().cast::<u8>(), olen) };
            let items: Vec<(u32, u16)> = linears.into_iter().zip(rows).collect();
            let res = py.allow_threads(|| self.trip_multi_raw(ring, &items, rid, deadline_ms, &srcs, dst, to));
            drop(srcs);
            drop(bufs);
            drop(ob);
            res.map_err(to_py)
        }

        /// Connections of this session: 1, or more for a striped session (0 once closed).
        #[getter]
        fn stripes(&self, py: Python<'_>) -> usize {
            py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).stripes())
        }

        /// Threads that own a further connection of this striped session (`PGW_LANE_STRIPE_THREADS`; 0: this
        /// thread handles every connection). While a token is in flight each keeps a core busy.
        #[getter]
        fn stripe_threads(&self, py: Python<'_>) -> usize {
            py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).stripe_threads())
        }

        /// The striped session's threshold in bytes (bodies smaller than it use one connection).
        #[getter]
        fn stripe_threshold(&self, py: Python<'_>) -> u32 {
            py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).stripe_threshold())
        }

        /// Close the connection (idempotent).
        fn close(&self, py: Python<'_>) {
            py.allow_threads(|| {
                self.inner.lock().unwrap_or_else(|p| p.into_inner()).close();
                if let Some(g) = &self.group {
                    g.close(); // a row split ends as a whole
                }
            });
        }

        #[getter]
        fn closed(&self) -> bool {
            self.inner.try_lock().map(|c| c.closed()).unwrap_or(false)
                || self.group.as_ref().is_some_and(crate::rowgroup::RowGroup::any_closed)
        }

        /// A row split over `channels` (2 to 16 service-lane connections, one per provider, in shard order;
        /// each provider holds a contiguous slice of the output rows of every weight,
        /// `PGW_SERVICE_ROW_SHARD`): one channel whose every trip is sent to all of them at the same time
        /// (the same header and body to each) and whose reply is the shards' replies placed in row order
        /// (`rust/pgw-fast/src/rowgroup.rs`). `out_features[l]` is the full output size of linear index `l`
        /// and `ring_bytes[r]` the bytes per element of ring index `r` (the ticket's tables). The given
        /// channels must not be used on their own afterwards (they share their connections with the group).
        /// Any shard's failure fails the trip and closes every connection.
        #[staticmethod]
        fn row_group(
            py: Python<'_>,
            channels: Vec<PyRef<'_, TripChannel>>,
            out_features: Vec<u32>,
            ring_bytes: Vec<u8>,
        ) -> PyResult<Self> {
            if channels.len() < 2 {
                return Err(PyValueError::new_err("a row split needs at least two channels"));
            }
            let mut inners = Vec::with_capacity(channels.len());
            let mut max_rows = u16::MAX;
            for c in &channels {
                if c.group.is_some() {
                    return Err(PyValueError::new_err("a row split cannot contain another row split"));
                }
                if inners.iter().any(|i| Arc::ptr_eq(i, &c.inner)) {
                    return Err(PyValueError::new_err("a channel appears twice in the row split"));
                }
                let inner = c.inner.clone();
                let ok = py.allow_threads(|| {
                    let ch = inner.lock().unwrap_or_else(|p| p.into_inner());
                    ch.is_service() && matches!(ch.transport(), "uds" | "tls")
                });
                if !ok {
                    return Err(PyValueError::new_err(
                        "a row split needs open service-lane connections on a socket (UDS or TLS, not shm)",
                    ));
                }
                max_rows = max_rows.min(c.max_rows);
                inners.push(inner);
            }
            let primary = inners.remove(0);
            let group = crate::rowgroup::RowGroup::new(inners, &out_features, &ring_bytes)
                .map_err(PyValueError::new_err)?;
            Ok(TripChannel { inner: primary, max_rows, group: Some(group) })
        }

        /// Providers of this channel's row split (1: one provider).
        #[getter]
        fn row_shards(&self) -> usize {
            self.group.as_ref().map_or(1, crate::rowgroup::RowGroup::shards)
        }

        /// Threads that each drive a further connection of this row split (`PGW_ROW_SPLIT_THREADS`; 0: the
        /// calling thread drives every connection).
        #[getter]
        fn row_threads(&self) -> usize {
            self.group.as_ref().map_or(0, crate::rowgroup::RowGroup::threads)
        }

        /// `[(m0, m1), ...]` of every shard for linear index `linear` (a row split; else `[]`).
        fn row_bounds(&self, linear: usize) -> Vec<(usize, usize)> {
            self.group.as_ref().and_then(|g| g.bounds(linear)).map(<[_]>::to_vec).unwrap_or_default()
        }

        /// Per-shard counters of a row split, in shard order (one provider: one entry, the connection's):
        /// `trips`, `trip_us` (this shard's call, request written to reply read; on a further shard it
        /// includes handing the call to its thread), and the connection's own counters as `stats()`.
        fn shard_stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
            let mut chans = vec![self.inner.clone()];
            if let Some(g) = &self.group {
                chans.extend(g.peer_channels().cloned());
            }
            let sts: Vec<ChanStats> = py.allow_threads(|| {
                chans.iter().map(|c| c.lock().unwrap_or_else(|p| p.into_inner()).stats()).collect()
            });
            let mut out = Vec::with_capacity(sts.len());
            for (i, st) in sts.iter().enumerate() {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("shard", i)?;
                let (trips, ns) = match &self.group {
                    Some(g) => {
                        let c = &g.counters()[i];
                        (c.trips.load(Ordering::SeqCst), c.trip_ns.load(Ordering::SeqCst))
                    }
                    None => (st.trips, st.trip_ns),
                };
                d.set_item("trips", trips)?;
                d.set_item("trip_us", ns as f64 / 1e3)?;
                d.set_item("wait_us", st.wait_ns as f64 / 1e3)?;
                d.set_item("chan_trip_us", st.trip_ns as f64 / 1e3)?;
                d.set_item("queue_us", st.queue_us)?;
                d.set_item("compute_us", st.compute_us)?;
                d.set_item("spin_hits", st.spin_hits)?;
                d.set_item("blocked", st.blocked)?;
                d.set_item("body_blocked", st.body_blocked)?;
            d.set_item("send_us", st.send_ns as f64 / 1e3)?;
            d.set_item("wait_work_us", st.wait_work_ns as f64 / 1e3)?;
                out.push(d);
            }
            Ok(out)
        }

        /// Largest rows per trip this connection serves (from the hello ack).
        #[getter]
        fn max_rows(&self) -> u16 {
            self.max_rows
        }

        /// Adaptive reply spin (opt-in): learn each (linear, rows) reply time and busy-poll about that
        /// long, at most `cap_us` (0 = back to the fixed `spin_us`). Waiting only; the bytes are unchanged.
        fn set_spin_auto(&self, py: Python<'_>, cap_us: u64) {
            py.allow_threads(|| {
                self.inner.lock().unwrap_or_else(|p| p.into_inner()).set_spin_auto(Duration::from_micros(cap_us));
                if let Some(g) = &self.group {
                    for c in g.peer_channels() {
                        c.lock().unwrap_or_else(|p| p.into_inner()).set_spin_auto(Duration::from_micros(cap_us));
                    }
                }
            });
        }

        /// Move a service-lane UDS connection to a shared-memory segment the service passes over this
        /// socket (opt-in; same header and body bytes). False: the service does not offer it (the
        /// connection stays on the socket). Raises (and closes the channel) on a protocol or I/O error.
        #[pyo3(signature = (timeout_s = 5.0))]
        fn attach_shm(&self, py: Python<'_>, timeout_s: f64) -> PyResult<bool> {
            let to = secs(timeout_s)?;
            if self.group.is_some() {
                return Ok(false); // a row split stays on its sockets
            }
            py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).attach_shm(to)).map_err(to_py)
        }

        /// `"uds"`, `"shm"`, `"tls"` or `"closed"`.
        #[getter]
        fn transport(&self, py: Python<'_>) -> &'static str {
            py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).transport())
        }

        /// Counters of OK trips: `trips`, `spin_hits`, `blocked`, `wait_us` (request sent to reply header),
        /// `trip_us` (whole trip), `queue_us` / `compute_us` (as the service reported them), `spin_us`
        /// (budgets): sums in microseconds; `body_blocked` (trips with a blocking read inside the reply body).
        fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
            let st = py.allow_threads(|| self.inner.lock().unwrap_or_else(|p| p.into_inner()).stats());
            let d = pyo3::types::PyDict::new(py);
            d.set_item("trips", st.trips)?;
            d.set_item("spin_hits", st.spin_hits)?;
            d.set_item("blocked", st.blocked)?;
            d.set_item("wait_us", st.wait_ns as f64 / 1e3)?;
            d.set_item("trip_us", st.trip_ns as f64 / 1e3)?;
            d.set_item("queue_us", st.queue_us)?;
            d.set_item("compute_us", st.compute_us)?;
            d.set_item("spin_us", st.spin_ns as f64 / 1e3)?;
            d.set_item("body_blocked", st.body_blocked)?;
            d.set_item("send_us", st.send_ns as f64 / 1e3)?;
            d.set_item("wait_work_us", st.wait_work_ns as f64 / 1e3)?;
            d.set_item("striped_up", st.striped_up)?;
            d.set_item("striped_down", st.striped_down)?;
            if let Some(g) = &self.group {
                // a row split: `trips` / `trip_us` of whole trips (every shard answered) and the time spent
                // placing several-row replies; the other counters above are shard 0's connection
                d.set_item("trips", g.trips.load(Ordering::SeqCst))?;
                d.set_item("trip_us", g.trip_ns.load(Ordering::SeqCst) as f64 / 1e3)?;
                d.set_item("row_shards", g.shards())?;
                d.set_item("row_scatter_us", g.scatter_ns.load(Ordering::SeqCst) as f64 / 1e3)?;
            }
            Ok(d)
        }
    }

    fn connect_uds_timeout(path: &str, timeout: Duration) -> io::Result<UnixStream> {
        // `UnixStream::connect` blocks at most until the listener's backlog accepts; a local socket
        // answers at once or fails, so the timeout only bounds the hello that follows.
        let s = UnixStream::connect(path)?;
        s.set_read_timeout(Some(timeout))?;
        s.set_write_timeout(Some(timeout))?;
        Ok(s)
    }

    #[cfg(test)]
    mod spin_tests {
        use super::*;

        #[test]
        fn adaptive_spin_skips_replies_beyond_the_cap() {
            let (a, _b) = UnixStream::pair().unwrap();
            let mut ch = Channel::new(Conn::Uds(a), Duration::from_micros(50));
            ch.set_spin_auto(Duration::from_micros(400));
            // unknown key: the cap
            assert_eq!(ch.spin_for(1, 1), Duration::from_micros(400));
            // a fast reply: 1.25 x + 20 us, at least the fixed spin
            ch.learn(1, 1, Duration::from_micros(100));
            assert_eq!(ch.spin_for(1, 1), Duration::from_micros(145));
            ch.est[0].ns = 10_000;
            assert_eq!(ch.spin_for(1, 1), Duration::from_micros(50));
            // expected just inside the cap: spun up to the cap, as before
            ch.est[0].ns = 380_000;
            assert_eq!(ch.spin_for(1, 1), Duration::from_micros(400));
            // expected after the cap: no spin (blocking wait at once)
            ch.est[0].ns = 401_000;
            assert_eq!(ch.spin_for(1, 1), Duration::ZERO);
            // blocked waits keep teaching the estimate: faster replies bring the spin back
            for _ in 0..16 {
                ch.learn(1, 1, Duration::from_micros(150));
            }
            assert!(ch.spin_for(1, 1) > Duration::ZERO);
            // other keys are independent; the fixed spin (no auto) is unchanged
            assert_eq!(ch.spin_for(2, 1), Duration::from_micros(400));
            ch.set_spin_auto(Duration::ZERO);
            assert_eq!(ch.spin_for(1, 1), Duration::from_micros(50));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Python helpers and header functions
// ---------------------------------------------------------------------------------------------

fn ticket_of(obj: &Bound<'_, PyAny>) -> PyResult<zeroize::Zeroizing<[u8; TICKET_LEN]>> {
    let pb = PyBuffer::<u8>::get(obj).map_err(|_| PyTypeError::new_err("ticket must be bytes-like"))?;
    let v = zeroize::Zeroizing::new(pb.to_vec(obj.py())?);
    if v.len() != TICKET_LEN {
        return Err(PyValueError::new_err(format!("ticket must be {TICKET_LEN} bytes")));
    }
    let mut t = zeroize::Zeroizing::new([0u8; TICKET_LEN]);
    t.copy_from_slice(&v);
    Ok(t)
}

fn rid_of(b: &[u8]) -> PyResult<[u8; 16]> {
    b.try_into().map_err(|_| PyValueError::new_err("request_id must be 16 bytes"))
}

/// The cryptography of lane TLS sessions configured from now on in this process: `"aws-lc"` or `"ring"`
/// (`pgw_lane::tls::crypto_provider`; `PGW_LANE_TLS_CRYPTO=ring` selects ring).
#[cfg(unix)]
#[pyfunction]
fn lane_tls_crypto() -> &'static str {
    pgw_lane::tls::crypto_name()
}

/// `pgw.wire.lane.pack_request` (golden-vector tests).
#[pyfunction]
fn lane_pack_request<'py>(
    py: Python<'py>,
    ring: u8,
    linear: u16,
    rows: u16,
    request_id: &[u8],
    deadline_ms: u32,
    body_len: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    if rows == 0 {
        return Err(PyValueError::new_err("rows must be >= 1"));
    }
    let h = RequestHeader { ring, linear, rows, deadline_ms, body_len, request_id: rid_of(request_id)? };
    Ok(PyBytes::new(py, &h.encode()))
}

/// `pgw.wire.lane.unpack_request` as a tuple in `REQUEST_FIELDS` order without magic/version/kind:
/// `(ring, linear, rows, deadline_ms, body_len, request_id)`.
#[pyfunction]
fn lane_unpack_request<'py>(py: Python<'py>, data: &[u8]) -> PyResult<(u8, u16, u16, u32, u32, Bound<'py, PyBytes>)> {
    let h = RequestHeader::decode(data).map_err(PyValueError::new_err)?;
    Ok((h.ring, h.linear, h.rows, h.deadline_ms, h.body_len, PyBytes::new(py, &h.request_id)))
}

/// `pgw.wire.lane.pack_reply`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lane_pack_reply<'py>(
    py: Python<'py>,
    kind: u8,
    status: u8,
    linear: u16,
    rows: u16,
    compute_us: u32,
    body_len: u32,
    request_id: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    if kind != KIND_HELLO_ACK && kind != KIND_TRIP_REPLY {
        return Err(PyValueError::new_err("reply kind must be HELLO_ACK or TRIP_REPLY"));
    }
    let h = ReplyHeader { kind, status, linear, rows, compute_us, body_len, request_id: rid_of(request_id)? };
    Ok(PyBytes::new(py, &h.encode()))
}

/// `pgw.wire.lane.unpack_reply` as `(kind, status, linear, rows, compute_us, body_len, request_id)`.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn lane_unpack_reply<'py>(py: Python<'py>, data: &[u8]) -> PyResult<(u8, u8, u16, u16, u32, u32, Bound<'py, PyBytes>)> {
    let h = ReplyHeader::decode(data).map_err(PyValueError::new_err)?;
    Ok((h.kind, h.status, h.linear, h.rows, h.compute_us, h.body_len, PyBytes::new(py, &h.request_id)))
}

/// `pgw.wire.lane.pack_hello`.
#[pyfunction]
fn lane_pack_hello<'py>(py: Python<'py>, ticket: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let t = ticket_of(ticket)?;
    let mut b = encode_hello(&t);
    let out = PyBytes::new(py, &b);
    b.zeroize();
    Ok(out)
}

/// The client status for a service-lane (A1) status code (`pgw.wire.service_lane.map_service_status`).
#[cfg(unix)]
#[pyfunction]
fn lane_map_service_status(code: u16) -> u8 {
    chan::map_service_status(code)
}

/// Register this module's functions in `pgw_fast`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(unix)]
    m.add_class::<TripChannel>()?;
    #[cfg(unix)]
    m.add_function(wrap_pyfunction!(lane_map_service_status, m)?)?;
    #[cfg(unix)]
    m.add_function(wrap_pyfunction!(lane_tls_crypto, m)?)?;
    m.add_function(wrap_pyfunction!(lane_pack_request, m)?)?;
    m.add_function(wrap_pyfunction!(lane_unpack_request, m)?)?;
    m.add_function(wrap_pyfunction!(lane_pack_reply, m)?)?;
    m.add_function(wrap_pyfunction!(lane_unpack_reply, m)?)?;
    m.add_function(wrap_pyfunction!(lane_pack_hello, m)?)?;
    m.add("LANE_VERSION", LANE_VERSION)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------------------------
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::{self, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    const GOLDEN: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/wire/lane_golden.bin"));

    fn rid(seed: u8) -> [u8; 16] {
        let mut r = [0u8; 16];
        for (i, b) in r.iter_mut().enumerate() {
            *b = seed.wrapping_mul(31).wrapping_add(i as u8 * 7);
        }
        r
    }

    /// The golden file: `"PGWLGOLD" | version u16 | count u16 | count x (tag u8 | len u8 | bytes)`;
    /// tag 1/2/3 = valid hello/request/reply, tag | 0x80 = invalid (must be rejected).
    fn golden_records() -> Vec<(u8, Vec<u8>)> {
        assert_eq!(&GOLDEN[0..8], b"PGWLGOLD");
        assert_eq!(u16le(GOLDEN, 8), LANE_VERSION);
        let n = u16le(GOLDEN, 10) as usize;
        let mut at = 12;
        let mut out = Vec::new();
        for _ in 0..n {
            let tag = GOLDEN[at];
            let len = GOLDEN[at + 1] as usize;
            out.push((tag, GOLDEN[at + 2..at + 2 + len].to_vec()));
            at += 2 + len;
        }
        assert_eq!(at, GOLDEN.len());
        out
    }

    /// The valid records, field by field (the same values as `tests/wire/test_lane_protocol.py`).
    fn expected() -> (Vec<[u8; TICKET_LEN]>, Vec<RequestHeader>, Vec<ReplyHeader>) {
        let mut ticket = [0u8; TICKET_LEN];
        for (i, b) in ticket.iter_mut().enumerate() {
            *b = i as u8;
        }
        let hellos = vec![ticket, [0xA5; TICKET_LEN]];
        let reqs = vec![
            RequestHeader { ring: 0, linear: 0, rows: 1, deadline_ms: 0, body_len: 14336, request_id: rid(1) },
            RequestHeader { ring: 1, linear: 111, rows: 8, deadline_ms: 30000, body_len: 114688, request_id: rid(2) },
            RequestHeader {
                ring: 255,
                linear: 65535,
                rows: 65535,
                deadline_ms: u32::MAX,
                body_len: u32::MAX,
                request_id: [0xFF; 16],
            },
        ];
        let reps = vec![
            ReplyHeader {
                kind: KIND_HELLO_ACK,
                status: 0,
                linear: 0,
                rows: 8,
                compute_us: 0,
                body_len: 0,
                request_id: [0; 16],
            },
            ReplyHeader {
                kind: KIND_HELLO_ACK,
                status: status::BAD_TICKET,
                linear: 0,
                rows: 0,
                compute_us: 0,
                body_len: 0,
                request_id: [0; 16],
            },
            ReplyHeader {
                kind: KIND_TRIP_REPLY,
                status: 0,
                linear: 0,
                rows: 1,
                compute_us: 287,
                body_len: 18432,
                request_id: rid(1),
            },
            ReplyHeader {
                kind: KIND_TRIP_REPLY,
                status: status::BUSY,
                linear: 111,
                rows: 8,
                compute_us: 0,
                body_len: 0,
                request_id: rid(2),
            },
        ];
        (hellos, reqs, reps)
    }

    #[test]
    fn golden_vectors() {
        let (hellos, reqs, reps) = expected();
        let (mut hi, mut qi, mut ri, mut bad) = (0, 0, 0, 0);
        for (tag, b) in golden_records() {
            match tag {
                1 => {
                    assert_eq!(decode_hello(&b).unwrap(), hellos[hi]);
                    assert_eq!(encode_hello(&hellos[hi]).as_slice(), b.as_slice());
                    hi += 1;
                }
                2 => {
                    assert_eq!(RequestHeader::decode(&b).unwrap(), reqs[qi]);
                    assert_eq!(reqs[qi].encode().as_slice(), b.as_slice());
                    qi += 1;
                }
                3 => {
                    assert_eq!(ReplyHeader::decode(&b).unwrap(), reps[ri]);
                    assert_eq!(reps[ri].encode().as_slice(), b.as_slice());
                    ri += 1;
                }
                0x81 => {
                    assert!(decode_hello(&b).is_err());
                    bad += 1;
                }
                0x82 => {
                    assert!(RequestHeader::decode(&b).is_err());
                    bad += 1;
                }
                0x83 => {
                    assert!(ReplyHeader::decode(&b).is_err());
                    bad += 1;
                }
                t => panic!("unknown golden tag {t}"),
            }
        }
        assert_eq!((hi, qi, ri), (hellos.len(), reqs.len(), reps.len()));
        assert!(bad >= 8);
    }

    /// A minimal lane server on one end of a socket pair: hello ack, then answers each trip with
    /// `y = x` repeated `factor` times, or with `refuse` statuses first.
    fn serve(mut s: UnixStream, factor: usize, mut refuse: Vec<u8>) {
        let mut hello = [0u8; HELLO_LEN];
        s.read_exact(&mut hello).unwrap();
        let t = decode_hello(&hello).unwrap();
        let st = if t == [7u8; 32] { status::OK } else { status::BAD_TICKET };
        let ack = ReplyHeader {
            kind: KIND_HELLO_ACK,
            status: st,
            linear: 0,
            rows: 8,
            compute_us: 0,
            body_len: 0,
            request_id: [0; 16],
        };
        s.write_all(&ack.encode()).unwrap();
        if st != status::OK {
            return;
        }
        loop {
            let mut hdr = [0u8; REQUEST_LEN];
            if s.read_exact(&mut hdr).is_err() {
                return;
            }
            let h = RequestHeader::decode(&hdr).unwrap();
            let mut body = vec![0u8; h.body_len as usize];
            s.read_exact(&mut body).unwrap();
            if !refuse.is_empty() {
                let st = refuse.remove(0);
                let r = ReplyHeader {
                    kind: KIND_TRIP_REPLY,
                    status: st,
                    linear: h.linear,
                    rows: h.rows,
                    compute_us: 0,
                    body_len: 0,
                    request_id: h.request_id,
                };
                s.write_all(&r.encode()).unwrap();
                continue;
            }
            let y: Vec<u8> = body.iter().cycle().take(body.len() * factor).copied().collect();
            let r = ReplyHeader {
                kind: KIND_TRIP_REPLY,
                status: 0,
                linear: h.linear,
                rows: h.rows,
                compute_us: 5,
                body_len: y.len() as u32,
                request_id: h.request_id,
            };
            // the client may hang up after the header (wrong-size test): stop then
            if s.write_all(&r.encode()).and_then(|_| s.write_all(&y)).is_err() {
                return;
            }
        }
    }

    #[test]
    fn trips_over_a_socket_pair() {
        for spin_us in [0u64, 200] {
            let (a, b) = UnixStream::pair().unwrap();
            let srv = std::thread::spawn(move || serve(b, 2, vec![status::BUSY]));
            let mut ch =
                Channel::over_uds(a, &[7u8; 32], Duration::from_secs(5), Duration::from_micros(spin_us)).unwrap();
            assert_eq!(ch.max_rows(), 8);
            let body: Vec<u8> = (0..4096u32).map(|i| (i * 13) as u8).collect();
            let mut out = vec![0u8; body.len() * 2];
            let h = RequestHeader {
                ring: 0,
                linear: 3,
                rows: 2,
                deadline_ms: 0,
                body_len: body.len() as u32,
                request_id: rid(9),
            };
            // a refusal keeps the connection and leaves `out` untouched
            assert_eq!(ch.trip(&h, &body, &mut out, Duration::from_secs(5)).unwrap().0, status::BUSY);
            assert!(out.iter().all(|&v| v == 0));
            assert!(!ch.closed());
            for i in 0..20u8 {
                let h = RequestHeader { request_id: rid(i), ..h };
                let (st, us) = ch.trip(&h, &body, &mut out, Duration::from_secs(5)).unwrap();
                assert_eq!((st, us), (0, 5));
                assert_eq!(&out[..body.len()], body.as_slice());
                assert_eq!(&out[body.len()..], body.as_slice());
            }
            // wrong reply size: protocol error, channel closed
            let mut small = vec![0u8; 10];
            assert!(matches!(ch.trip(&h, &body, &mut small, Duration::from_secs(5)), Err(LaneError::Protocol(_))));
            assert!(ch.closed());
            srv.join().unwrap();
        }
    }

    /// The service-lane (A1) framing: open frame, an OK call, a non-closing refusal, then a reply for
    /// another request id (protocol error: the channel closes).
    #[test]
    fn service_frames_over_a_socket_pair() {
        use pgw_lane::proto::{
            Kind as SK, ReplyHeader as SR, RequestHeader as SQ, Status as SS, REQUEST_HEADER_LEN as SQ_LEN,
        };
        let (a, mut b) = UnixStream::pair().unwrap();
        let srv = std::thread::spawn(move || {
            let mut hb = [0u8; SQ_LEN];
            b.read_exact(&mut hb).unwrap();
            let h = SQ::parse(&hb).unwrap();
            assert_eq!((h.kind, h.rows, h.body_len), (SK::Open, 0, 32));
            let mut tk = [0u8; 32];
            b.read_exact(&mut tk).unwrap();
            assert_eq!(tk, [9u8; 32]);
            b.write_all(&SR::refusal(SS::Ok, [0; 16], 0).encode()).unwrap();
            let mut body = [0u8; 8];
            b.read_exact(&mut hb).unwrap();
            let h = SQ::parse(&hb).unwrap();
            assert_eq!((h.kind, h.linear, h.rows, h.ring, h.deadline_ms, h.body_len), (SK::Call, 3, 2, 1, 250, 8));
            b.read_exact(&mut body).unwrap();
            assert_eq!(body, [5u8; 8]);
            let r = SR {
                status: SS::Ok,
                request_id: h.request_id,
                queue_us: 0,
                compute_us: 7,
                retry_after_ms: 0,
                body_len: 4,
            };
            b.write_all(&r.encode()).unwrap();
            b.write_all(&[1, 2, 3, 4]).unwrap();
            b.read_exact(&mut hb).unwrap();
            let h = SQ::parse(&hb).unwrap();
            b.read_exact(&mut body).unwrap();
            b.write_all(&SR::refusal(SS::Fallback, h.request_id, 0).encode()).unwrap();
            b.read_exact(&mut hb).unwrap();
            b.read_exact(&mut body).unwrap();
            b.write_all(&SR::refusal(SS::Fallback, [0xEE; 16], 0).encode()).unwrap();
        });
        let mut ch =
            Channel::over_uds_service(a, &[9u8; 32], Duration::from_secs(5), Duration::from_micros(20), 4).unwrap();
        assert_eq!(ch.max_rows(), 4);
        let h = RequestHeader { ring: 1, linear: 3, rows: 2, deadline_ms: 250, body_len: 8, request_id: rid(1) };
        let mut out = [0u8; 4];
        assert_eq!(ch.trip(&h, &[5u8; 8], &mut out, Duration::from_secs(5)).unwrap(), (status::OK, 7));
        assert_eq!(out, [1, 2, 3, 4]);
        let h2 = RequestHeader { request_id: rid(2), ..h };
        assert_eq!(ch.trip(&h2, &[5u8; 8], &mut out, Duration::from_secs(5)).unwrap().0, status::BUSY);
        assert!(!ch.closed());
        let h3 = RequestHeader { request_id: rid(3), ..h };
        assert!(matches!(ch.trip(&h3, &[5u8; 8], &mut out, Duration::from_secs(5)), Err(LaneError::Protocol(_))));
        assert!(ch.closed());
        srv.join().unwrap();
        for (code, want) in [(0u16, status::OK), (4, status::DEADLINE), (5, status::BUSY), (19, status::BAD_TICKET)] {
            assert_eq!(map_service_status(code), want);
        }
        for code in [16u16, 17, 18, 19, 20, 21, 22, 23, 99] {
            assert!(status::closing(map_service_status(code)), "{code}");
        }
    }

    #[test]
    fn bad_ticket_is_refused() {
        let (a, b) = UnixStream::pair().unwrap();
        let srv = std::thread::spawn(move || serve(b, 1, vec![]));
        let r = Channel::over_uds(a, &[1u8; 32], Duration::from_secs(5), Duration::ZERO);
        assert!(matches!(r, Err(LaneError::Refused(status::BAD_TICKET))));
        srv.join().unwrap();
    }

    #[test]
    fn timeout_closes_the_channel() {
        let (a, b) = UnixStream::pair().unwrap();
        let srv = std::thread::spawn(move || {
            let mut b = b;
            let mut hello = [0u8; HELLO_LEN];
            b.read_exact(&mut hello).unwrap();
            let ack = ReplyHeader {
                kind: KIND_HELLO_ACK,
                status: 0,
                linear: 0,
                rows: 1,
                compute_us: 0,
                body_len: 0,
                request_id: [0; 16],
            };
            b.write_all(&ack.encode()).unwrap();
            let mut sink = Vec::new();
            let _ = b.read_to_end(&mut sink); // never answers
        });
        let mut ch = Channel::over_uds(a, &[7u8; 32], Duration::from_secs(5), Duration::from_micros(100)).unwrap();
        let body = [1u8; 64];
        let mut out = [0u8; 64];
        let h = RequestHeader { ring: 0, linear: 0, rows: 1, deadline_ms: 0, body_len: 64, request_id: rid(3) };
        let t0 = Instant::now();
        let r = ch.trip(&h, &body, &mut out, Duration::from_millis(80));
        assert!(matches!(r, Err(LaneError::Io(ref e)) if e.kind() == io::ErrorKind::TimedOut), "{r:?}");
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert!(ch.closed());
        srv.join().unwrap();
    }

    #[test]
    fn header_rejects() {
        let h = RequestHeader { ring: 0, linear: 0, rows: 1, deadline_ms: 0, body_len: 4, request_id: [1; 16] };
        let mut b = h.encode();
        b[6] = KIND_HELLO_ACK;
        assert!(RequestHeader::decode(&b).is_err());
        let mut b = h.encode();
        b[10] = 0;
        assert!(RequestHeader::decode(&b).is_err());
        let r = ReplyHeader {
            kind: KIND_TRIP_REPLY,
            status: status::BUSY,
            linear: 0,
            rows: 1,
            compute_us: 0,
            body_len: 4,
            request_id: [1; 16],
        };
        assert!(ReplyHeader::decode(&r.encode()).is_err());
    }
}
