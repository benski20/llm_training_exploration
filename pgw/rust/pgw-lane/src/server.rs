//! The lane listener: a Unix domain socket, or TCP with TLS 1.3 ([`crate::tls`]); one thread per
//! connection (a connection carries one call at a time; a gateway opens one per worker), blocking
//! reads with periodic shutdown checks.
//!
//! Per connection: SO_PEERCRED uid check (UDS) or a completed TLS 1.3 handshake (TCP; client
//! certificate verified when presented), then an `open` frame with a single-use ticket (bound to a
//! tenant and a model, and on TCP optionally to the client certificate that asked for it) whose
//! header and ticket must both arrive within `open_timeout` of the accept (one budget for the
//! handshake and the whole frame), then calls. A connection beyond `max_connections` gets the fatal
//! [`Status::Busy`] (UDS; a TCP connection is closed before the handshake) and is closed. Per call:
//! header parse, table and length checks **before** the body is read, the tenant's revocation
//! generation, shared admission, the executor (with the call's deadline), the reply. Refusals below
//! [`crate::proto::FATAL_MIN`] keep the connection; fatal ones close it after the reply. Both
//! transports carry the same frames.

use std::collections::HashMap;
use std::io::{ErrorKind, IoSlice, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::admission::{Admission, Refusal};
use crate::exec::{Call, Done, Executor, ModelEntry, ReplySink};
use crate::proto::{
    parse_items, Item, Kind, ReplyHeader, RequestHeader, Status, ITEM_LEN, MAX_ITEMS, MAX_ROWS, REQUEST_HEADER_LEN,
    TICKET_LEN,
};
use crate::shm::{self, Region};
use crate::stats::Stats;
use crate::stripe::{self, PartHeader, JOIN_SECRET_LEN, MAX_STRIPES, PART_HEADER_LEN, STRIPE_REPLY_LEN};
use crate::sync::{MutexExt, RwLockExt};
use crate::tls::TlsIo;

/// TCP + TLS listener settings (instead of the Unix domain socket).
#[derive(Clone, Debug)]
pub struct TlsListen {
    /// Address to bind (port 0 = any free port; [`LaneServer::local_addr`] tells which).
    pub addr: SocketAddr,
    /// TLS 1.3 server configuration ([`crate::tls::server_config`]).
    pub config: Arc<rustls::ServerConfig>,
}

/// Listener configuration.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Socket path (created; a stale socket file is replaced, a live one is an error). Unused with `tls`.
    pub path: PathBuf,
    /// Listen on TCP with TLS instead of the Unix domain socket.
    pub tls: Option<TlsListen>,
    /// Allowed peer uids (empty = this process's effective uid only).
    pub peer_uids: Vec<u32>,
    /// Largest rows served (1..=8); calls with more rows (up to 8) get `Fallback`.
    pub max_rows: u16,
    /// Cap and default for a call's deadline, milliseconds.
    pub deadline_cap_ms: u32,
    /// Most concurrent connections.
    pub max_connections: usize,
    /// Time to send the whole `open` frame (header and ticket) after the accept.
    pub open_timeout: Duration,
    /// Longest pause inside a frame (header or body) before the connection is dropped.
    pub stall_timeout: Duration,
    /// Poll interval of blocking reads and `accept` (shutdown latency).
    pub poll: Duration,
    /// Before blocking for the next request of a connection, poll the socket without blocking for
    /// this long (zero = block at once). A decode client sends its next trip a few milliseconds after
    /// the reply; a blocking read then pays a scheduler wake-up (slow under gVisor). Costs one core
    /// per busy connection while it spins; changes nothing on the wire. With a read spin the body of a
    /// request is polled the same way while its bytes keep arriving (at most 250 us past the last one).
    pub read_spin: Duration,
    /// Opt-in: OK replies of a Unix-domain-socket connection are written straight from the executor's
    /// output buffer (CUDA graphs: the pinned `h_out`) with a non-blocking `writev` while the device
    /// lock is held, instead of first being copied into a reply buffer; whatever the socket does not take
    /// at once is copied and sent after the lock is released (a slow peer cannot hold the device). Same
    /// bytes.
    pub zero_copy: bool,
    /// Opt-in: answer a connection's `shm` frame by moving its calls to a sealed shared-memory segment
    /// ([`crate::shm`]); without it the frame gets `Fallback` and the connection stays on the socket.
    pub shm: bool,
    /// Lane format 2: most items per `multi` frame (0 = format 1 only: a `multi` frame is refused with
    /// `Version`, as a format-1 service does). At most [`MAX_ITEMS`]. Same-linear runs of a frame's items
    /// are served by one executor call of at most `max_rows` rows (rows are independent; the coalescer
    /// relies on the same), and the reply is cut back per item.
    pub max_items: u16,
    /// Lane format 2: most rows of one executor call serving a same-linear run of a `multi` frame (0 =
    /// `max_rows`). Above `max_rows` only where the executor serves any row count in one call (the kernel
    /// path; CUDA graphs exist for 1..=8 rows): a merged call the executor answers with `Fallback` is
    /// served again in calls of at most `max_rows` rows.
    pub merge_rows: u16,
    /// Opt-in (TLS only): most connections of one striped session, the primary included ([`crate::stripe`]:
    /// a session's bodies over several connections, for paths that limit each TCP connection). 0 or 1 =
    /// off: a `stripe` frame gets `Fallback` and the connection stays as it is. At most
    /// [`crate::stripe::MAX_STRIPES`]. The further connections count against `max_connections`.
    pub stripes: u16,
    /// Opt-in, with `stripes`: each further connection of a striped session gets its own thread
    /// ([`crate::stripe::PartWorker`]), so a body's parts are read and opened, and a reply's parts sealed
    /// and written, at the same time on several cores instead of in turn on the session's thread. Nothing
    /// changes on the wire. Each such thread polls for its next part for `read_spin` after the last one
    /// (a busy core while a token is in flight) and sleeps after that: a striped session of `n`
    /// connections keeps up to `n - 1` further cores busy here.
    pub stripe_threads: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            path: PathBuf::new(),
            tls: None,
            peer_uids: Vec::new(),
            max_rows: MAX_ROWS,
            deadline_cap_ms: 120_000,
            max_connections: 256,
            open_timeout: Duration::from_secs(10),
            stall_timeout: Duration::from_secs(30),
            poll: Duration::from_millis(100),
            read_spin: Duration::ZERO,
            zero_copy: false,
            shm: false,
            max_items: 0,
            merge_rows: 0,
            stripes: 0,
            stripe_threads: false,
        }
    }
}

struct Ticket {
    key: [u8; TICKET_LEN],
    tenant: String,
    model: u32,
    expires: Instant,
    /// SHA-256 of the client certificate the connection must present (TLS only).
    cert: Option<[u8; 32]>,
}

/// One accepted connection.
enum Io {
    Uds(UnixStream),
    Tls(Box<TlsIo>),
}

impl Io {
    fn set_read_timeout(&self, d: Option<Duration>) -> std::io::Result<()> {
        match self {
            Io::Uds(s) => s.set_read_timeout(d),
            Io::Tls(s) => s.set_read_timeout(d),
        }
    }

    /// Header and body in one `writev` (UDS) or one batch of TLS records.
    fn send(&mut self, hdr: &[u8], body: &[u8]) -> std::io::Result<()> {
        match self {
            Io::Uds(s) => write_all_vectored(s, hdr, body),
            Io::Tls(s) => s.send(hdr, body),
        }
    }

    fn close(&mut self) {
        match self {
            Io::Uds(s) => {
                let _ = s.shutdown(std::net::Shutdown::Both);
            }
            Io::Tls(s) => s.close(),
        }
    }
}

impl Io {
    /// Spin until request bytes are readable, `spin` passes or shutdown (then the regular blocking read
    /// takes over). UDS: non-blocking peeks of the socket. TLS: non-blocking reads into the TLS
    /// session's own buffer (never a peek: rustls may hold part of a record already).
    fn spin_readable(&mut self, spin: Duration, sh: &Shared) {
        let t0 = Instant::now();
        match self {
            Io::Uds(s) => {
                let fd = s.as_raw_fd();
                let mut b = [0u8; 1];
                let mut i: u32 = 0;
                loop {
                    // SAFETY: a valid fd owned by `s`, a 1-byte local buffer; MSG_PEEK leaves the data queued.
                    let n = unsafe {
                        libc::recv(fd, b.as_mut_ptr() as *mut libc::c_void, 1, libc::MSG_PEEK | libc::MSG_DONTWAIT)
                    };
                    if n >= 0 {
                        return; // data (or EOF): the regular read handles it
                    }
                    let e = std::io::Error::last_os_error().kind();
                    if !matches!(e, ErrorKind::WouldBlock | ErrorKind::Interrupted) {
                        return;
                    }
                    i = i.wrapping_add(1);
                    if i % 32 == 0 && (t0.elapsed() >= spin || sh.shutdown.load(Ordering::Relaxed)) {
                        return;
                    }
                    std::hint::spin_loop();
                }
            }
            Io::Tls(s) => s.spin_for_data(spin, || sh.shutdown.load(Ordering::Relaxed)),
        }
    }
}

impl Read for Io {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Io::Uds(s) => s.read(buf),
            Io::Tls(s) => s.read(buf),
        }
    }
}

impl Io {
    /// One read that never blocks (`WouldBlock` when nothing is there); the socket stays in blocking mode.
    fn read_dontwait(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Io::Uds(s) => {
                // SAFETY: a valid fd owned by `s`, a writable buffer of `buf.len()` bytes.
                let n = unsafe {
                    libc::recv(s.as_raw_fd(), buf.as_mut_ptr() as *mut libc::c_void, buf.len(), libc::MSG_DONTWAIT)
                };
                if n < 0 {
                    Err(std::io::Error::last_os_error())
                } else {
                    Ok(n as usize)
                }
            }
            Io::Tls(s) => s.read_plain(buf, true),
        }
    }
}

/// State shared by the listener, the connections and the owner.
pub struct Shared {
    /// Shared admission (also used by the Python path).
    pub admission: Arc<Admission>,
    /// Counters drained by Python.
    pub stats: Arc<Stats>,
    executor: RwLock<Option<Arc<dyn Executor>>>,
    models: RwLock<HashMap<u32, Arc<ModelEntry>>>,
    tickets: Mutex<Vec<Ticket>>,
    generations: Mutex<HashMap<String, u64>>,
    shutdown: AtomicBool,
    connections: AtomicUsize,
    /// Where the listener's own time per OK single call goes (monotonic sums, nanoseconds).
    pub timing: TripTiming,
    /// Striped sessions waiting for their further connections ([`crate::stripe`]).
    stripe_groups: Mutex<Vec<PendingGroup>>,
}

/// A striped session being set up: its primary waits on the other end of `tx` for the joining connections.
struct PendingGroup {
    secret: [u8; JOIN_SECRET_LEN],
    expires: Instant,
    /// The client certificate the primary presented (a joining connection must present the same).
    cert: Option<[u8; 32]>,
    granted: u16,
    tx: mpsc::Sender<Joined>,
}

/// A connection that joined a striped session, handed to the session's primary thread.
struct Joined {
    index: u16,
    io: Io,
    /// Dropped with the session: the joining connection's thread (which holds its connection slot) ends.
    hold: mpsc::Sender<()>,
}

/// Sums over OK single calls (format-1 frames), nanoseconds: the provider's side of a round trip around
/// the executor. `gap`: from the end of a connection's previous call to the next request header (the
/// client's work and the network, as seen here).
#[derive(Default)]
pub struct TripTiming {
    /// Calls counted.
    pub calls: AtomicU64,
    /// Header read to body read.
    pub body_ns: AtomicU64,
    /// Body read to reply ready (admission, executor, counters).
    pub exec_ns: AtomicU64,
    /// Writing the reply.
    pub write_ns: AtomicU64,
    /// After the reply (the executor's `after_reply` hook).
    pub after_ns: AtomicU64,
    /// Idle time before the request (previous call's end to this header), calls after the first.
    pub gap_ns: AtomicU64,
}

impl TripTiming {
    /// `(calls, body_ns, exec_ns, write_ns, after_ns, gap_ns)`.
    pub fn snapshot(&self) -> (u64, u64, u64, u64, u64, u64) {
        let l = |a: &AtomicU64| a.load(Ordering::Relaxed);
        (l(&self.calls), l(&self.body_ns), l(&self.exec_ns), l(&self.write_ns), l(&self.after_ns), l(&self.gap_ns))
    }
}

impl Shared {
    fn generation(&self, tenant: &str) -> u64 {
        self.generations.plock().get(tenant).copied().unwrap_or(0)
    }
}

/// A running lane listener.
pub struct LaneServer {
    shared: Arc<Shared>,
    cfg: ServerConfig,
    local: Option<SocketAddr>,
    listener: Mutex<Option<JoinHandle<()>>>,
    conns: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

fn effective_uid() -> u32 {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() }
}

/// The connecting process's uid (SO_PEERCRED).
#[cfg(target_os = "linux")]
pub fn peer_uid(s: &UnixStream) -> std::io::Result<u32> {
    let mut cred = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: valid fd, out-pointer to a properly sized ucred.
    let rc = unsafe {
        libc::getsockopt(
            s.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(cred.uid)
}

/// The connecting process's uid (getpeereid: macOS and the BSDs).
#[cfg(not(target_os = "linux"))]
pub fn peer_uid(s: &UnixStream) -> std::io::Result<u32> {
    let (mut uid, mut gid): (libc::uid_t, libc::gid_t) = (0, 0);
    // SAFETY: valid fd, out-pointers to local integers.
    if unsafe { libc::getpeereid(s.as_raw_fd(), &mut uid, &mut gid) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(uid)
}

fn bind(path: &Path) -> std::io::Result<UnixListener> {
    if let Ok(md) = std::fs::symlink_metadata(path) {
        if !md.file_type().is_socket() {
            return Err(std::io::Error::new(
                ErrorKind::AlreadyExists,
                format!("{} exists and is not a socket", path.display()),
            ));
        }
        if UnixStream::connect(path).is_ok() {
            return Err(std::io::Error::new(
                ErrorKind::AddrInUse,
                format!("{} is served by another process", path.display()),
            ));
        }
        std::fs::remove_file(path)?;
    }
    let l = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(l)
}

enum ReadErr {
    Closed,
    Stalled,
    Shutdown,
    Io,
}

/// Fill `buf`. While nothing of the frame has arrived and `idle` is set, waits indefinitely
/// (checking shutdown every poll); once a byte arrived, the frame must complete within `stall`.
fn read_full(s: &mut Io, buf: &mut [u8], sh: &Shared, idle: bool, stall: Duration) -> Result<(), ReadErr> {
    read_until(s, buf, sh, idle, stall, None)
}

/// [`read_full`] that also fails once `by` passes, whatever has arrived (the pre-auth budget).
fn read_until(
    s: &mut Io,
    buf: &mut [u8],
    sh: &Shared,
    idle: bool,
    stall: Duration,
    by: Option<Instant>,
) -> Result<(), ReadErr> {
    let mut got = 0;
    let mut since = Instant::now();
    while got < buf.len() {
        if by.is_some_and(|b| Instant::now() >= b) {
            return Err(ReadErr::Stalled);
        }
        match s.read(&mut buf[got..]) {
            Ok(0) => return Err(ReadErr::Closed),
            Ok(n) => {
                if got == 0 {
                    since = Instant::now();
                }
                got += n;
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                if sh.shutdown.load(Ordering::SeqCst) {
                    return Err(ReadErr::Shutdown);
                }
                if (got > 0 || !idle) && since.elapsed() >= stall {
                    return Err(ReadErr::Stalled);
                }
            }
            Err(_) => return Err(ReadErr::Io),
        }
    }
    Ok(())
}

/// How long a frame's body is polled for without blocking after its last byte arrived (with a read spin).
const BODY_SPIN_GRACE: Duration = Duration::from_micros(250);

/// [`read_full`] of a frame's body on a connection with a read spin: while the body's bytes keep
/// arriving the socket is polled without blocking (at most `grace` past the last byte), so the end of a
/// request that the link delivers over a hundred microseconds or more does not wait for a scheduler
/// wake-up; then the regular blocking read (shutdown and stall checks) takes over. Same bytes.
fn read_spinning(s: &mut Io, buf: &mut [u8], sh: &Shared, stall: Duration, grace: Duration) -> Result<(), ReadErr> {
    let mut got = 0;
    let mut last = Instant::now();
    let mut i: u32 = 0;
    while got < buf.len() {
        match s.read_dontwait(&mut buf[got..]) {
            Ok(0) => return Err(ReadErr::Closed),
            Ok(n) => {
                got += n;
                last = Instant::now();
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                i = i.wrapping_add(1);
                if i % 32 == 0 && (last.elapsed() >= grace || sh.shutdown.load(Ordering::Relaxed)) {
                    break;
                }
                std::hint::spin_loop();
            }
            Err(_) => return Err(ReadErr::Io),
        }
    }
    if got < buf.len() {
        return read_full(s, &mut buf[got..], sh, false, stall);
    }
    Ok(())
}

fn write_reply(s: &mut Io, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
    s.send(&h.encode(), body)
}

fn write_all_vectored(s: &mut UnixStream, hb: &[u8], body: &[u8]) -> std::io::Result<()> {
    let mut bufs = [IoSlice::new(hb), IoSlice::new(body)];
    let mut slices: &mut [IoSlice<'_>] = &mut bufs;
    while !slices.is_empty() && slices.iter().any(|b| !b.is_empty()) {
        match s.write_vectored(slices) {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => IoSlice::advance_slices(&mut slices, n),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn refuse(s: &mut Io, status: Status, id: [u8; 16], retry_after_ms: u32) -> std::io::Result<()> {
    write_reply(s, &ReplyHeader::refusal(status, id, retry_after_ms), &[])
}

/// Constant-time equality of two tickets (no early exit on the first differing byte).
fn ticket_eq(a: &[u8; TICKET_LEN], b: &[u8; TICKET_LEN]) -> bool {
    let mut d = 0u8;
    for i in 0..TICKET_LEN {
        d |= a[i] ^ b[i];
    }
    // keep the accumulated difference opaque so the loop is not turned into an early-exit compare
    std::hint::black_box(d) == 0
}

/// Take the live ticket equal to `key` out of `tickets`. Every stored ticket is compared in
/// constant time (the scan never stops early), so timing reveals at most whether one matched.
fn take_ticket(tickets: &mut Vec<Ticket>, key: &[u8; TICKET_LEN], now: Instant) -> Option<Ticket> {
    tickets.retain(|t| t.expires > now);
    let mut found = None;
    for (i, t) in tickets.iter().enumerate() {
        if ticket_eq(&t.key, key) {
            found = Some(i);
        }
    }
    found.map(|i| tickets.swap_remove(i))
}

/// Holds one admitted call in flight; exits the shared admission on drop (also on unwind).
struct Admitted<'a> {
    admission: &'a Admission,
    tenant: &'a str,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        self.admission.exit(self.tenant);
    }
}

/// Counts one open connection; released on drop (also on unwind).
struct ConnSlot(Arc<Shared>);

impl Drop for ConnSlot {
    fn drop(&mut self) {
        self.0.connections.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Conn {
    tenant: String,
    model: Arc<ModelEntry>,
    model_id: u32,
    generation: u64,
    /// TLS: the SHA-256 of the client certificate this connection presented, if any.
    cert: Option<[u8; 32]>,
}

/// What the first frame of a connection made of it.
enum Opened {
    /// Refused (already answered) or failed.
    No,
    /// A session: the ticket was good.
    Session(Conn),
    /// A further connection of a striped session ([`crate::stripe`]): hand it to that session's primary.
    Join { index: u16, id: [u8; 16], tx: mpsc::Sender<Joined> },
}

/// What the transport established about the peer before the `open` frame.
enum Peer {
    /// Unix domain socket: SO_PEERCRED checked against the allowed uids.
    Uds,
    /// TLS: the SHA-256 of the verified client certificate, if one was presented.
    Tls(Option<[u8; 32]>),
}

fn open(s: &mut Io, sh: &Shared, cfg: &ServerConfig, peer: Peer, by: Instant) -> Opened {
    open_inner(s, sh, cfg, peer, by).unwrap_or(Opened::No)
}

/// The `join` frame of a further connection of a striped session: the secret must be a waiting
/// session's (every one is compared in constant time), the connection TLS with the client certificate
/// that session's primary presented, the index one the session was granted.
fn join(s: &mut Io, sh: &Shared, cfg: &ServerConfig, peer: &Peer, h: &RequestHeader, by: Instant) -> Option<Opened> {
    let mut secret = [0u8; JOIN_SECRET_LEN];
    if read_until(s, &mut secret, sh, false, cfg.open_timeout, Some(by)).is_err() {
        return None;
    }
    let now = Instant::now();
    let mut found = None;
    {
        let mut groups = sh.stripe_groups.plock();
        groups.retain(|g| g.expires > now);
        for g in groups.iter() {
            if ticket_eq(&g.secret, &secret) {
                found = Some((g.cert, g.granted, g.tx.clone()));
            }
        }
    }
    secret.fill(0);
    let ok = match (&found, peer) {
        (Some((cert, granted, _)), Peer::Tls(got)) => {
            h.linear < u32::from(*granted)
                && match (cert, got) {
                    (None, None) => true,
                    (Some(a), Some(b)) => ticket_eq(a, b),
                    _ => false,
                }
        }
        _ => false,
    };
    match (ok, found) {
        (true, Some((_, _, tx))) => Some(Opened::Join { index: h.linear as u16, id: h.request_id, tx }),
        _ => {
            let _ = refuse(s, Status::Unauthenticated, h.request_id, 0);
            None
        }
    }
}

fn open_inner(s: &mut Io, sh: &Shared, cfg: &ServerConfig, peer: Peer, by: Instant) -> Option<Opened> {
    if let (Peer::Uds, Io::Uds(u)) = (&peer, &*s) {
        let allowed = match peer_uid(u) {
            Ok(uid) => {
                if cfg.peer_uids.is_empty() {
                    uid == effective_uid()
                } else {
                    cfg.peer_uids.contains(&uid)
                }
            }
            Err(_) => false,
        };
        if !allowed {
            let _ = refuse(s, Status::PeerRefused, [0; 16], 0);
            return None;
        }
    }
    // one budget for the whole open frame (and, on TLS, the handshake), counted from the accept: a
    // slow peer cannot hold a connection slot unauthenticated for longer than `open_timeout`
    let by = Some(by);
    let mut hb = [0u8; REQUEST_HEADER_LEN];
    if read_until(s, &mut hb, sh, false, cfg.open_timeout, by).is_err() {
        return None;
    }
    let h = match RequestHeader::parse(&hb) {
        Ok(h) => h,
        Err((st, id)) => {
            let _ = refuse(s, st, id, 0);
            return None;
        }
    };
    if h.kind == Kind::Join {
        return join(s, sh, cfg, &peer, &h, by.unwrap_or_else(Instant::now));
    }
    if h.kind != Kind::Open {
        let _ = refuse(s, Status::NotOpen, h.request_id, 0);
        return None;
    }
    let mut ticket = [0u8; TICKET_LEN];
    if read_until(s, &mut ticket, sh, false, cfg.open_timeout, by).is_err() {
        return None;
    }
    let entry = take_ticket(&mut sh.tickets.plock(), &ticket, Instant::now());
    ticket.fill(0);
    let entry = match entry {
        Some(t) => t,
        None => {
            let _ = refuse(s, Status::Unauthenticated, h.request_id, 0);
            return None;
        }
    };
    // A ticket issued to a gateway that presented a client certificate on `lane/open` is good only on
    // a TLS connection presenting that same certificate (the ticket is spent either way).
    if let Some(want) = entry.cert {
        let ok = match peer {
            Peer::Tls(Some(got)) => ticket_eq(&want, &got),
            _ => false,
        };
        if !ok {
            let _ = refuse(s, Status::Unauthenticated, h.request_id, 0);
            return None;
        }
    }
    let model = match sh.models.pread().get(&entry.model) {
        Some(m) => m.clone(),
        None => {
            let _ = refuse(s, Status::Unauthenticated, h.request_id, 0);
            return None;
        }
    };
    let generation = sh.generation(&entry.tenant);
    if refuse(s, Status::Ok, h.request_id, 0).is_err() {
        return None;
    }
    let cert = match peer {
        Peer::Tls(d) => d,
        Peer::Uds => None,
    };
    Some(Opened::Session(Conn { tenant: entry.tenant, model, model_id: entry.model, generation, cert }))
}

enum Listener {
    Uds(UnixListener),
    Tcp(TcpListener),
}

impl Listener {
    /// The next connection, in blocking mode (the listener itself is non-blocking).
    fn accept(&self) -> std::io::Result<Accepted> {
        match self {
            Listener::Uds(l) => {
                let (s, _) = l.accept()?;
                s.set_nonblocking(false)?;
                Ok(Accepted::Uds(s))
            }
            Listener::Tcp(l) => {
                let (s, _) = l.accept()?;
                s.set_nonblocking(false)?;
                Ok(Accepted::Tcp(s))
            }
        }
    }
}

/// A freshly accepted connection, before its transport set-up.
enum Accepted {
    Uds(UnixStream),
    Tcp(TcpStream),
}

fn serve(acc: Accepted, sh: Arc<Shared>, cfg: ServerConfig) {
    let by = Instant::now() + cfg.open_timeout;
    let (mut s, peer) = match acc {
        Accepted::Uds(u) => (Io::Uds(u), Peer::Uds),
        Accepted::Tcp(t) => {
            let Some(tl) = cfg.tls.as_ref() else { return };
            let stop = || sh.shutdown.load(Ordering::SeqCst);
            match TlsIo::accept(t, tl.config.clone(), cfg.poll, cfg.open_timeout, cfg.stall_timeout, stop) {
                Ok(io) => {
                    let d = io.peer_cert_digest();
                    (Io::Tls(Box::new(io)), Peer::Tls(d))
                }
                Err(_) => {
                    sh.stats.connection(false);
                    return;
                }
            }
        }
    };
    let _ = s.set_read_timeout(Some(cfg.poll));
    let conn = match open(&mut s, &sh, &cfg, peer, by) {
        Opened::Session(conn) => conn,
        Opened::No => {
            sh.stats.connection(false);
            s.close();
            return;
        }
        Opened::Join { index, id, tx } => {
            // a further connection of a striped session: answer, hand the connection to the session's
            // primary thread and keep this thread (and its connection slot) until the session ends
            let ok = refuse(&mut s, Status::Ok, id, 0).is_ok();
            sh.stats.connection(ok);
            if !ok {
                s.close();
                return;
            }
            let (hold, held) = mpsc::channel::<()>();
            match tx.send(Joined { index, io: s, hold }) {
                Ok(()) => {
                    let _ = held.recv(); // an error: the session dropped its end
                }
                Err(mpsc::SendError(mut j)) => j.io.close(),
            }
            return;
        }
    };
    sh.stats.connection(true);
    serve_calls(&mut s, &sh, &cfg, conn);
    s.close();
}

/// Where a connection's call bodies come from and its replies go: the socket, or (opt-in) a
/// shared-memory segment ([`crate::shm`]). Same headers and bodies either way.
trait Frames {
    /// Read the call's body (`buf.len()` bytes, already checked against the tables).
    fn body(&mut self, buf: &mut [u8], sh: &Shared, cfg: &ServerConfig) -> bool;
    /// Write a reply (blocking).
    fn reply(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()>;
    /// True if [`Frames::reply_direct`] may be used (zero-copy replies from the executor's buffer).
    fn direct(&self) -> bool;
    /// Reply from inside the executor (the device lock may be held): never waits for the peer; what
    /// cannot go out at once is kept for [`Frames::finish`].
    fn reply_direct(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()>;
    /// Complete a [`Frames::reply_direct`] (after the executor returned).
    fn finish(&mut self) -> std::io::Result<()>;
    /// True if `multi` frames are served on this transport (the socket; a shm segment is sized for one
    /// call of at most `MAX_ROWS` rows).
    fn multi(&self) -> bool;
}

/// The socket transport (`zero_copy`: replies are taken straight from the executor's buffer. UDS: a
/// non-blocking `writev`; a remainder the socket does not take at once is copied and sent after. TLS:
/// the reply is encrypted from the executor's buffer into the connection's records, which are written
/// to the socket after the executor returns; the socket is never touched under the device lock).
struct SockFrames<'a> {
    io: &'a mut Io,
    zero_copy: bool,
    pending: Vec<u8>,
    tls_queued: bool,
}

impl Frames for SockFrames<'_> {
    fn body(&mut self, buf: &mut [u8], sh: &Shared, cfg: &ServerConfig) -> bool {
        if cfg.read_spin.is_zero() {
            return read_full(self.io, buf, sh, false, cfg.stall_timeout).is_ok();
        }
        read_spinning(self.io, buf, sh, cfg.stall_timeout, cfg.read_spin.min(BODY_SPIN_GRACE)).is_ok()
    }

    fn reply(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        write_reply(self.io, h, body)
    }

    fn direct(&self) -> bool {
        self.zero_copy
    }

    fn reply_direct(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        let hb = h.encode();
        self.pending.clear();
        let s = match &mut *self.io {
            Io::Uds(s) => s,
            Io::Tls(t) => {
                self.tls_queued = true;
                // records leave as they are sealed, with non-blocking writes (as the Unix socket's reply below)
                return t.queue_streaming(&hb, body);
            }
        };
        let total = hb.len() + body.len();
        let mut sent = 0usize;
        while sent < total {
            let (a, b): (&[u8], &[u8]) =
                if sent < hb.len() { (&hb[sent..], body) } else { (&body[sent - hb.len()..], &[]) };
            let iov = [
                libc::iovec { iov_base: a.as_ptr() as *mut libc::c_void, iov_len: a.len() },
                libc::iovec { iov_base: b.as_ptr() as *mut libc::c_void, iov_len: b.len() },
            ];
            // SAFETY: zeroed msghdr pointing at two iovecs over live slices.
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_iov = iov.as_ptr() as *mut libc::iovec;
            msg.msg_iovlen = if b.is_empty() { 1 } else { 2 };
            // SAFETY: valid socket and msghdr; never blocks (MSG_DONTWAIT).
            let n = unsafe { libc::sendmsg(s.as_raw_fd(), &msg, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
            if n < 0 {
                let e = std::io::Error::last_os_error();
                match e.kind() {
                    ErrorKind::Interrupted => continue,
                    ErrorKind::WouldBlock => break,
                    _ => return Err(e),
                }
            }
            sent += n as usize;
        }
        if sent < hb.len() {
            self.pending.extend_from_slice(&hb[sent..]);
            self.pending.extend_from_slice(body);
        } else if sent < total {
            self.pending.extend_from_slice(&body[sent - hb.len()..]);
        }
        Ok(())
    }

    fn finish(&mut self) -> std::io::Result<()> {
        if self.tls_queued {
            self.tls_queued = false;
            if let Io::Tls(t) = &mut *self.io {
                return t.flush_tls();
            }
        }
        if self.pending.is_empty() {
            return Ok(());
        }
        let r = self.io.send(&self.pending, &[]);
        self.pending.clear();
        r
    }

    fn multi(&self) -> bool {
        true
    }
}

/// The shared-memory transport of one connection (after a `shm` frame).
struct ShmFrames<'a> {
    sock: &'a UnixStream,
    reg: Region,
    /// Sequence number of the request being served (echoed in `rep_seq`).
    seq: u64,
}

impl ShmFrames<'_> {
    fn publish(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        if body.len() > self.reg.rep_cap() {
            return Err(std::io::Error::new(ErrorKind::InvalidData, "reply exceeds the shm segment"));
        }
        self.reg.write(self.reg.rep_body(), body);
        self.reg.write(shm::OFF_REP_HDR, &h.encode());
        self.reg.rep_seq().store(self.seq, Ordering::SeqCst);
        if self.reg.cli_parked().load(Ordering::SeqCst) != 0 {
            shm::ring(self.sock)?;
        }
        Ok(())
    }
}

impl Frames for ShmFrames<'_> {
    fn body(&mut self, buf: &mut [u8], _sh: &Shared, _cfg: &ServerConfig) -> bool {
        if buf.len() > self.reg.req_cap() {
            return false;
        }
        self.reg.read(self.reg.req_body(), buf);
        true
    }

    fn reply(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        self.publish(h, body)
    }

    fn direct(&self) -> bool {
        true
    }

    fn reply_direct(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        self.publish(h, body)
    }

    fn finish(&mut self) -> std::io::Result<()> {
        Ok(())
    }

    fn multi(&self) -> bool {
        false
    }
}

/// Per-connection scratch buffers.
#[derive(Default)]
struct Scratch {
    body: Vec<u8>,
    out: Vec<u8>,
    /// One executor call's reply inside a `multi` frame.
    part: Vec<u8>,
}

/// The zero-copy reply sink handed to the executor: counts the call and replies from its buffer.
struct Direct<'f, 's, F: Frames> {
    f: &'f mut F,
    sh: &'s Shared,
    tenant: &'s str,
    kind: &'s str,
    id: [u8; 16],
    rows: u64,
    want_in: u64,
    out_len: usize,
    received: Instant,
    err: Option<std::io::Error>,
}

impl<F: Frames> ReplySink for Direct<'_, '_, F> {
    fn deliver(&mut self, d: Done, body: &[u8]) {
        if body.len() != self.out_len {
            // cannot happen with a well-formed executor; refuse rather than send a wrong length
            self.sh.stats.request(self.tenant, Status::Internal.name(), self.received.elapsed().as_secs_f64());
            if let Err(e) = self.f.reply_direct(&ReplyHeader::refusal(Status::Internal, self.id, 0), &[]) {
                self.err = Some(e);
            }
            return;
        }
        let rh = ReplyHeader {
            status: Status::Ok,
            request_id: self.id,
            queue_us: d.queue_us,
            compute_us: d.compute_us,
            retry_after_ms: 0,
            body_len: self.out_len as u32,
        };
        // counted before the reply is written: a client that saw the reply sees the counters
        let st = &self.sh.stats;
        st.computed(
            self.tenant,
            self.kind,
            d.backend,
            self.rows,
            self.want_in,
            self.out_len as u64,
            d.compute_us as f64 * 1e-6,
        );
        st.request(self.tenant, Status::Ok.name(), self.received.elapsed().as_secs_f64());
        if let Err(e) = self.f.reply_direct(&rh, body) {
            self.err = Some(e);
        }
    }
}

/// Validate and serve one parsed request header (`h`, read at `received`). False: close the connection.
fn handle_call<F: Frames>(
    f: &mut F,
    sh: &Arc<Shared>,
    cfg: &ServerConfig,
    conn: &Conn,
    h: RequestHeader,
    received: Instant,
    sc: &mut Scratch,
) -> bool {
    let id = h.request_id;
    let fatal = |f: &mut F, st: Status| {
        sh.stats.request(&conn.tenant, st.name(), received.elapsed().as_secs_f64());
        let _ = f.reply(&ReplyHeader::refusal(st, id, 0), &[]);
    };
    if h.kind == Kind::Multi {
        return handle_multi(f, sh, cfg, conn, h, received, sc);
    }
    if h.kind != Kind::Call {
        fatal(f, Status::NotOpen);
        return false;
    }
    if sh.generation(&conn.tenant) != conn.generation {
        fatal(f, Status::Unauthenticated);
        return false;
    }
    let (Some(lin), Some(ring)) = (conn.model.linears.get(h.linear as usize), conn.model.rings.get(h.ring as usize))
    else {
        fatal(f, Status::UnknownLinear);
        return false;
    };
    if h.rows > MAX_ROWS {
        fatal(f, Status::BadHeader);
        return false;
    }
    let bpe = ring.bytes_per_element as u64;
    let want_in = h.rows as u64 * lin.n as u64 * bpe;
    if h.body_len as u64 != want_in {
        fatal(f, Status::BadLength);
        return false;
    }
    sc.body.resize(want_in as usize, 0);
    if !f.body(&mut sc.body, sh, cfg) {
        return false;
    }
    let t_body = Instant::now();
    let out_len = (h.rows as u64 * lin.m as u64 * bpe) as usize;
    let cap = cfg.deadline_cap_ms.max(1);
    let ms = if h.deadline_ms == 0 { cap } else { h.deadline_ms.min(cap) };
    let deadline = received + Duration::from_millis(ms as u64);
    let mut direct_err: Option<std::io::Error> = None;
    let reply = if h.rows > cfg.max_rows {
        Err(Refusal::new(Status::Fallback))
    } else {
        match sh.admission.admit(&conn.tenant, h.rows as u64, true) {
            Err(r) => Err(r),
            Ok(()) => {
                let admitted = Admitted { admission: &sh.admission, tenant: &conn.tenant };
                let call = Call {
                    tenant: &conn.tenant,
                    model: conn.model_id,
                    linear: h.linear,
                    ring: h.ring,
                    rows: h.rows,
                    body: &sc.body,
                    out_len,
                    received,
                    deadline,
                };
                sc.out.clear();
                let ex = sh.executor.pread().clone();
                let r = match &ex {
                    Some(ex) if f.direct() => {
                        let mut sink = Direct {
                            f: &mut *f,
                            sh,
                            tenant: &conn.tenant,
                            kind: &lin.kind,
                            id,
                            rows: h.rows as u64,
                            want_in,
                            out_len,
                            received,
                            err: None,
                        };
                        let r = ex.execute_to(&call, &mut sc.out, &mut sink);
                        direct_err = sink.err.take();
                        r
                    }
                    Some(ex) => ex.execute(&call, &mut sc.out).map(|d| (d, false)),
                    None => Err(Refusal::new(Status::Fallback)),
                };
                drop(admitted);
                match r {
                    Ok((d, true)) => {
                        // replied from the executor's buffer; send what the socket did not take at once
                        let ok = direct_err.is_none() && f.finish().is_ok();
                        if let (true, Some(ex)) = (ok, &ex) {
                            ex.after_reply(&conn.tenant, conn.model_id, h.linear, d.backend);
                        }
                        return ok;
                    }
                    Ok((d, false)) if sc.out.len() == out_len => Ok((d, ex)),
                    Ok(_) => Err(Refusal::new(Status::Internal)),
                    Err(e) => Err(e),
                }
            }
        }
    };
    match reply {
        Ok((d, ex)) => {
            let rh = ReplyHeader {
                status: Status::Ok,
                request_id: id,
                queue_us: d.queue_us,
                compute_us: d.compute_us,
                retry_after_ms: 0,
                body_len: out_len as u32,
            };
            // counted before the reply is written: a client that saw the reply sees the counters
            sh.stats.computed(
                &conn.tenant,
                &lin.kind,
                d.backend,
                h.rows as u64,
                want_in,
                out_len as u64,
                d.compute_us as f64 * 1e-6,
            );
            sh.stats.request(&conn.tenant, Status::Ok.name(), received.elapsed().as_secs_f64());
            let t_ready = Instant::now();
            let ok = f.reply(&rh, &sc.out).is_ok();
            let t_written = Instant::now();
            if let (true, Some(ex)) = (ok, &ex) {
                // after the reply is on its way: the device idles until this session's next trip
                ex.after_reply(&conn.tenant, conn.model_id, h.linear, d.backend);
            }
            let t = &sh.timing;
            let ns = |a: Instant, b: Instant| b.saturating_duration_since(a).as_nanos() as u64;
            t.calls.fetch_add(1, Ordering::Relaxed);
            t.body_ns.fetch_add(ns(received, t_body), Ordering::Relaxed);
            t.exec_ns.fetch_add(ns(t_body, t_ready), Ordering::Relaxed);
            t.write_ns.fetch_add(ns(t_ready, t_written), Ordering::Relaxed);
            t.after_ns.fetch_add(ns(t_written, Instant::now()), Ordering::Relaxed);
            ok
        }
        Err(r) => {
            sh.stats.request(&conn.tenant, r.status.name(), received.elapsed().as_secs_f64());
            f.reply(&ReplyHeader::refusal(r.status, id, r.retry_after_ms), &[]).is_ok() && !r.status.is_fatal()
        }
    }
}

/// Validate and serve one `multi` frame (lane format 2; see [`crate::proto`]): the item table is read
/// and checked against the tables (indices, rows, exact body length) before the items' bodies are read;
/// the frame is admitted once for its total rows; consecutive items of one linear run as one executor
/// call of at most `max_rows` rows, in item order, and the reply is their outputs in item order. One
/// status for the whole frame. False: close the connection.
fn handle_multi<F: Frames>(
    f: &mut F,
    sh: &Arc<Shared>,
    cfg: &ServerConfig,
    conn: &Conn,
    h: RequestHeader,
    received: Instant,
    sc: &mut Scratch,
) -> bool {
    let id = h.request_id;
    let fatal = |f: &mut F, st: Status| {
        sh.stats.request(&conn.tenant, st.name(), received.elapsed().as_secs_f64());
        let _ = f.reply(&ReplyHeader::refusal(st, id, 0), &[]);
    };
    if cfg.max_items == 0 {
        fatal(f, Status::Version); // as a format-1 service answers
        return false;
    }
    if !f.multi() {
        // shm segment: the whole frame is in the segment, nothing to drain; the client resends it
        sh.stats.request(&conn.tenant, Status::Fallback.name(), received.elapsed().as_secs_f64());
        return f.reply(&ReplyHeader::refusal(Status::Fallback, id, 0), &[]).is_ok();
    }
    if sh.generation(&conn.tenant) != conn.generation {
        fatal(f, Status::Unauthenticated);
        return false;
    }
    let count = h.linear as usize;
    if count > cfg.max_items.min(MAX_ITEMS) as usize {
        fatal(f, Status::BadHeader);
        return false;
    }
    let Some(ring) = conn.model.rings.get(h.ring as usize) else {
        fatal(f, Status::UnknownLinear);
        return false;
    };
    let mut table = [0u8; MAX_ITEMS as usize * ITEM_LEN];
    let table = &mut table[..count * ITEM_LEN];
    if !f.body(table, sh, cfg) {
        return false;
    }
    let items = match parse_items(table, count, h.rows) {
        Ok(v) => v,
        Err(st) => {
            fatal(f, st);
            return false;
        }
    };
    let bpe = ring.bytes_per_element as u64;
    let mut want_in = 0u64;
    let mut out_len = 0u64;
    let mut kinds = Vec::with_capacity(count);
    for it in &items {
        let Some(lin) = conn.model.linears.get(it.linear as usize) else {
            fatal(f, Status::UnknownLinear);
            return false;
        };
        want_in += it.rows as u64 * lin.n as u64 * bpe;
        out_len += it.rows as u64 * lin.m as u64 * bpe;
        kinds.push((lin.n as u64 * bpe, lin.m as u64 * bpe, lin.kind.as_str()));
    }
    if h.body_len as u64 != (count * ITEM_LEN) as u64 + want_in || out_len > u32::MAX as u64 {
        fatal(f, Status::BadLength);
        return false;
    }
    sc.body.resize(want_in as usize, 0);
    if !f.body(&mut sc.body, sh, cfg) {
        return false;
    }
    let cap = cfg.deadline_cap_ms.max(1);
    let ms = if h.deadline_ms == 0 { cap } else { h.deadline_ms.min(cap) };
    let deadline = received + Duration::from_millis(ms as u64);
    let reply = match sh.admission.admit(&conn.tenant, h.rows as u64, true) {
        Err(r) => Err(r),
        Ok(()) => {
            let admitted = Admitted { admission: &sh.admission, tenant: &conn.tenant };
            let r = run_multi(sh, cfg, conn, &items, &kinds, h.ring, received, deadline, sc);
            drop(admitted);
            r
        }
    };
    match reply {
        Ok((queue_us, compute_us, backend)) if sc.out.len() as u64 == out_len => {
            let rh = ReplyHeader {
                status: Status::Ok,
                request_id: id,
                queue_us,
                compute_us,
                retry_after_ms: 0,
                body_len: out_len as u32,
            };
            sh.stats.request(&conn.tenant, Status::Ok.name(), received.elapsed().as_secs_f64());
            let ok = f.reply(&rh, &sc.out).is_ok();
            if let (true, Some(last), Some(ex)) = (ok, items.last(), sh.executor.pread().clone()) {
                ex.after_reply(&conn.tenant, conn.model_id, last.linear, backend);
            }
            ok
        }
        Ok(_) => {
            sh.stats.request(&conn.tenant, Status::Internal.name(), received.elapsed().as_secs_f64());
            f.reply(&ReplyHeader::refusal(Status::Internal, id, 0), &[]).is_ok()
        }
        Err(r) => {
            sh.stats.request(&conn.tenant, r.status.name(), received.elapsed().as_secs_f64());
            f.reply(&ReplyHeader::refusal(r.status, id, r.retry_after_ms), &[]).is_ok() && !r.status.is_fatal()
        }
    }
}

/// Linear kind of a fused2 pair item (`pgw.service.fused2_lane.KIND_PAIR`): its body is `pack(x_hat) ||
/// pack(R_hat)` for all its rows, so a multi frame runs each such item as one call.
const PAIR_KIND: &str = "f2pair";

/// The executor calls of an admitted `multi` frame, in row order: maximal runs of consecutive rows of one
/// linear (across item boundaries, and an item longer than a call is cut at row boundaries), each call at
/// most `merge_rows` rows (`max_rows` once the executor answered `Fallback` to a longer one); outputs appended
/// to `sc.out`, so the reply is the items' `y_hat` in order (rows are independent). Returns the summed
/// `(queue_us, compute_us)` and the backend of the last call; the first refusal refuses the whole frame.
#[allow(clippy::too_many_arguments)]
fn run_multi(
    sh: &Arc<Shared>,
    cfg: &ServerConfig,
    conn: &Conn,
    items: &[Item],
    kinds: &[(u64, u64, &str)],
    ring: u16,
    received: Instant,
    deadline: Instant,
    sc: &mut Scratch,
) -> Result<(u32, u32, &'static str), Refusal> {
    let Some(ex) = sh.executor.pread().clone() else { return Err(Refusal::new(Status::Fallback)) };
    sc.out.clear();
    let mut backend = "";
    // the item of every row, in order (at most MAX_MULTI_ROWS)
    let rows_of: Vec<usize> =
        items.iter().enumerate().flat_map(|(i, it)| std::iter::repeat_n(i, it.rows as usize)).collect();
    let (mut queue_us, mut compute_us) = (0u32, 0u32);
    let mut off = 0usize; // into sc.body
    let mut pos = 0usize; // into rows_of
    let mut cap = cfg.merge_rows.max(cfg.max_rows) as usize;
    while pos < rows_of.len() {
        let first = rows_of[pos];
        let lin = items[first].linear;
        let (in_row, out_row, kind) = kinds[first];
        let mut n = 1usize;
        if kind == PAIR_KIND {
            // a fused2 pair item (`x_hat` rows then `R_hat` rows, not row-interleaved): one executor call of the
            // whole item, never merged with a neighbour nor cut at a row boundary (fused2 item table v2)
            n = items[first].rows as usize;
            if n > cfg.max_rows as usize {
                return Err(Refusal::new(Status::Fallback));
            }
        } else {
            while pos + n < rows_of.len() && n < cap && items[rows_of[pos + n]].linear == lin
                && kinds[rows_of[pos + n]].2 != PAIR_KIND {
                n += 1;
            }
        }
        let in_len = n * in_row as usize;
        let out_len = n * out_row as usize;
        let call = Call {
            tenant: &conn.tenant,
            model: conn.model_id,
            linear: lin,
            ring,
            rows: n as u16,
            body: &sc.body[off..off + in_len],
            out_len,
            received,
            deadline,
        };
        sc.part.clear();
        let d = match ex.execute(&call, &mut sc.part) {
            Err(r) if r.status == Status::Fallback && n > cfg.max_rows as usize => {
                // this executor has nothing for so many rows (CUDA graphs: 1..=8): calls of at most max_rows
                cap = cfg.max_rows as usize;
                continue;
            }
            other => other?,
        };
        if sc.part.len() != out_len {
            return Err(Refusal::new(Status::Internal));
        }
        sc.out.extend_from_slice(&sc.part);
        sh.stats.computed(
            &conn.tenant,
            kind,
            d.backend,
            n as u64,
            in_len as u64,
            out_len as u64,
            d.compute_us as f64 * 1e-6,
        );
        queue_us = queue_us.saturating_add(d.queue_us);
        compute_us = compute_us.saturating_add(d.compute_us);
        backend = d.backend;
        off += in_len;
        pos += n;
    }
    Ok((queue_us, compute_us, backend))
}

/// Body capacities of a connection's shm segment: the largest request and reply of its model's tables
/// at [`MAX_ROWS`] rows.
fn shm_caps(model: &ModelEntry) -> Option<(usize, usize)> {
    let bpe = model.rings.iter().map(|r| r.bytes_per_element as u64).max()?;
    let n = model.linears.iter().map(|l| l.n as u64).max()?;
    let m = model.linears.iter().map(|l| l.m as u64).max()?;
    let req = MAX_ROWS as u64 * n * bpe;
    let rep = MAX_ROWS as u64 * m * bpe;
    (req > 0 && rep > 0 && req <= shm::MAX_CAP as u64 && rep <= shm::MAX_CAP as u64)
        .then_some((req as usize, rep as usize))
}

fn serve_calls(s: &mut Io, sh: &Arc<Shared>, cfg: &ServerConfig, conn: Conn) {
    let mut sc = Scratch::default();
    let mut hb = [0u8; REQUEST_HEADER_LEN];
    let mut idle_from: Option<Instant> = None;
    loop {
        if !cfg.read_spin.is_zero() {
            s.spin_readable(cfg.read_spin, sh);
        }
        if read_full(s, &mut hb, sh, true, cfg.stall_timeout).is_err() {
            return;
        }
        let received = Instant::now();
        if let Some(t) = idle_from {
            sh.timing.gap_ns.fetch_add(received.saturating_duration_since(t).as_nanos() as u64, Ordering::Relaxed);
        }
        let h = match RequestHeader::parse(&hb) {
            Ok(h) => h,
            Err((st, id)) => {
                sh.stats.request(&conn.tenant, st.name(), 0.0);
                let _ = refuse(s, st, id, 0);
                return;
            }
        };
        if h.kind == Kind::Shm {
            let attached = match (&*s, cfg.shm, shm_caps(&conn.model)) {
                (Io::Uds(u), true, Some((req, rep))) => match Region::create(req, rep) {
                    Ok((fd, reg)) => {
                        let ok = ReplyHeader::refusal(Status::Ok, h.request_id, 0).encode();
                        if shm::send_with_fd(u, &ok, fd.as_raw_fd()).is_err() {
                            return;
                        }
                        drop(fd); // the peer holds its own descriptor; our mapping stays
                        Some(reg)
                    }
                    Err(_) => None,
                },
                _ => None,
            };
            match attached {
                Some(reg) => {
                    if let Io::Uds(u) = &*s {
                        serve_shm(u, reg, sh, cfg, &conn, &mut sc);
                    }
                    return;
                }
                None => {
                    // not offered here (or not possible): the connection stays on the socket
                    if refuse(s, Status::Fallback, h.request_id, 0).is_err() {
                        return;
                    }
                    continue;
                }
            }
        }
        if h.kind == Kind::Stripe {
            match stripe_setup(s, sh, cfg, &conn, &h) {
                Ok(Some(group)) => {
                    serve_striped(s, group, sh, cfg, &conn, &mut sc);
                    return;
                }
                Ok(None) => continue, // not offered here: the connection stays as it is
                Err(()) => return,
            }
        }
        let mut f = SockFrames { io: &mut *s, zero_copy: cfg.zero_copy, pending: Vec::new(), tls_queued: false };
        if !handle_call(&mut f, sh, cfg, &conn, h, received, &mut sc) {
            return;
        }
        idle_from = Some(Instant::now());
    }
}

// -------------------------------------------------------------------------------------------------
// striped sessions (crate::stripe)
// -------------------------------------------------------------------------------------------------

/// The further connections of a striped session (index 1.. in order); closed with the session.
struct Group {
    extra: Vec<Io>,
    /// `stripe_threads`: the further connections, each owned by its thread (`extra` is then empty).
    workers: Vec<stripe::PartWorker>,
    /// Dropping these ends the joining connections' threads.
    _holds: Vec<mpsc::Sender<()>>,
    threshold: u32,
}

impl Drop for Group {
    fn drop(&mut self) {
        for io in &mut self.extra {
            io.close();
        }
        self.workers.clear(); // each thread closes its connection and ends
    }
}

impl Group {
    /// Connections of the session, the primary included.
    fn conns(&self) -> usize {
        1 + self.extra.len() + self.workers.len()
    }
}

impl stripe::PartIo for Io {
    fn seal(&mut self, parts: &[&[u8]]) -> std::io::Result<()> {
        match self {
            Io::Tls(t) => t.queue_parts(parts),
            Io::Uds(_) => Err(ErrorKind::NotConnected.into()),
        }
    }

    fn flush_dontwait(&mut self) -> std::io::Result<bool> {
        match self {
            Io::Tls(t) => t.flush_dontwait(),
            Io::Uds(_) => Err(ErrorKind::NotConnected.into()),
        }
    }

    fn read_dontwait(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        Io::read_dontwait(self, buf)
    }

    fn fd(&self) -> std::os::fd::RawFd {
        match self {
            Io::Tls(t) => t.raw_fd(),
            Io::Uds(s) => s.as_raw_fd(),
        }
    }

    fn close(&mut self) {
        Io::close(self);
    }
}

/// Answer a `stripe` frame. `Ok(None)`: not offered (answered `Fallback`, the connection stays as it is);
/// `Ok(Some)`: the session's further connections have joined; `Err`: close the connection.
fn stripe_setup(
    s: &mut Io,
    sh: &Arc<Shared>,
    cfg: &ServerConfig,
    conn: &Conn,
    h: &RequestHeader,
) -> Result<Option<Group>, ()> {
    let granted = (h.linear.min(u32::from(cfg.stripes.min(MAX_STRIPES)))) as u16;
    let mut secret = [0u8; JOIN_SECRET_LEN];
    let offered = granted >= 2
        && matches!(s, Io::Tls(_))
        && ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut secret).is_ok();
    if !offered {
        return refuse(s, Status::Fallback, h.request_id, 0).map(|()| None).map_err(|_| ());
    }
    let threshold = stripe::effective_threshold(h.deadline_ms);
    let (tx, rx) = mpsc::channel::<Joined>();
    let by = Instant::now() + cfg.open_timeout;
    sh.stripe_groups.plock().push(PendingGroup { secret, expires: by, cert: conn.cert, granted, tx });
    let mut body = [0u8; STRIPE_REPLY_LEN];
    body[..JOIN_SECRET_LEN].copy_from_slice(&secret);
    body[JOIN_SECRET_LEN..JOIN_SECRET_LEN + 2].copy_from_slice(&granted.to_le_bytes());
    body[JOIN_SECRET_LEN + 4..].copy_from_slice(&threshold.to_le_bytes());
    let rh = ReplyHeader {
        status: Status::Ok,
        request_id: h.request_id,
        queue_us: 0,
        compute_us: 0,
        retry_after_ms: 0,
        body_len: STRIPE_REPLY_LEN as u32,
    };
    let mut slots: Vec<Option<Joined>> = (1..granted).map(|_| None).collect();
    let mut ok = write_reply(s, &rh, &body).is_ok();
    body.fill(0);
    while ok && slots.iter().any(|j| j.is_none()) {
        // a client that gave up (one of its further connections failed) closes the primary: do not hold
        // the session's connection slots until the open timeout
        let gone = match s {
            Io::Tls(t) => t.peer_closed(),
            Io::Uds(_) => false,
        };
        if gone || sh.shutdown.load(Ordering::SeqCst) || Instant::now() >= by {
            ok = false;
            break;
        }
        match rx.recv_timeout(cfg.poll) {
            Ok(j) => {
                // `join` checked the index against the grant; each index joins once
                match slots.get_mut(usize::from(j.index).wrapping_sub(1)) {
                    Some(slot) if slot.is_none() => *slot = Some(j),
                    _ => ok = false,
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => ok = false,
        }
    }
    sh.stripe_groups.plock().retain(|g| !ticket_eq(&g.secret, &secret));
    secret.fill(0);
    let mut group = Group { extra: Vec::new(), workers: Vec::new(), _holds: Vec::new(), threshold };
    for j in slots.into_iter().flatten() {
        let _ = j.io.set_read_timeout(Some(cfg.poll));
        group._holds.push(j.hold);
        if cfg.stripe_threads && ok {
            // the connection's own thread from here on: it reads and opens, seals and writes its parts
            match stripe::PartWorker::spawn(j.io, cfg.read_spin) {
                Ok(w) => group.workers.push(w),
                Err(_) => ok = false,
            }
        } else {
            group.extra.push(j.io);
        }
    }
    if ok {
        Ok(Some(group))
    } else {
        Err(()) // `group` closes what did join
    }
}

/// The calls of a striped session: as [`serve_calls`], bodies over the session's connections.
fn serve_striped(s: &mut Io, mut group: Group, sh: &Arc<Shared>, cfg: &ServerConfig, conn: &Conn, sc: &mut Scratch) {
    let mut hb = [0u8; REQUEST_HEADER_LEN];
    let mut idle_from: Option<Instant> = None;
    loop {
        if !cfg.read_spin.is_zero() {
            s.spin_readable(cfg.read_spin, sh);
        }
        if read_full(s, &mut hb, sh, true, cfg.stall_timeout).is_err() {
            return;
        }
        let received = Instant::now();
        if let Some(t) = idle_from {
            sh.timing.gap_ns.fetch_add(received.saturating_duration_since(t).as_nanos() as u64, Ordering::Relaxed);
        }
        let h = match RequestHeader::parse(&hb) {
            Ok(h) => h,
            Err((st, id)) => {
                sh.stats.request(&conn.tenant, st.name(), 0.0);
                let _ = refuse(s, st, id, 0);
                return;
            }
        };
        if matches!(h.kind, Kind::Shm | Kind::Stripe) {
            // neither is offered inside a striped session
            if refuse(s, Status::Fallback, h.request_id, 0).is_err() {
                return;
            }
            continue;
        }
        let mut f = StripedFrames {
            io: &mut *s,
            g: &mut group,
            zero_copy: cfg.zero_copy,
            id: h.request_id,
            total: h.body_len as usize,
            pos: 0,
            count: 0,
            queued: 0,
            stall: cfg.stall_timeout,
        };
        if !handle_call(&mut f, sh, cfg, conn, h, received, sc) {
            return;
        }
        idle_from = Some(Instant::now());
    }
}

/// The transport of a striped session ([`crate::stripe`]): a frame's header on the primary; its body
/// in parts, one per connection, read and written at the same time (non-blocking reads and writes of
/// every connection from this one thread; `poll` when none is ready).
struct StripedFrames<'a> {
    io: &'a mut Io,
    g: &'a mut Group,
    zero_copy: bool,
    /// The request being read: its id and body length (from the frame header).
    id: [u8; 16],
    total: usize,
    /// Body bytes handed out so far.
    pos: usize,
    /// Parts of the request body (0: the primary's part header is not read yet).
    count: usize,
    /// Connections holding queued reply records (0: none).
    queued: usize,
    stall: Duration,
}

/// One connection's share of a body read: its part header (further connections, once per body), then
/// its bytes.
struct PartRead<'b> {
    index: usize,
    hdr: [u8; PART_HEADER_LEN],
    /// Header bytes read (`PART_HEADER_LEN`: nothing to read).
    hgot: usize,
    buf: &'b mut [u8],
    got: usize,
}

impl StripedFrames<'_> {
    fn conn(&mut self, index: usize) -> Option<&mut Io> {
        if index == 0 {
            Some(&mut *self.io)
        } else {
            self.g.extra.get_mut(index - 1)
        }
    }

    fn tls(&mut self, index: usize) -> std::io::Result<&mut TlsIo> {
        match self.conn(index) {
            Some(Io::Tls(t)) => Ok(&mut **t),
            _ => Err(ErrorKind::NotConnected.into()),
        }
    }

    /// Encrypt a reply into the connections' outgoing records (no socket is touched): the header and
    /// part 0 on the primary, the other parts on their connections.
    fn queue(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        let hb = h.encode();
        if body.is_empty() {
            self.queued = self.queued.max(1);
            return self.tls(0)?.queue(&hb, &[]);
        }
        let count = stripe::part_count(body.len(), self.g.threshold, self.g.conns());
        if count > 1 && !self.g.workers.is_empty() {
            return self.queue_parallel(&hb, h, body, count);
        }
        for i in 0..count {
            let (a, b) = stripe::part_range(body.len(), count, i);
            let ph = PartHeader::of(h.request_id, body.len(), count, i).encode();
            let t = self.tls(i)?;
            if i == 0 {
                t.queue_parts(&[&hb, &ph, &body[a..b]])?;
            } else {
                t.queue_parts(&[&ph, &body[a..b]])?;
            }
        }
        self.queued = self.queued.max(count);
        Ok(())
    }

    /// [`Self::queue`] with a thread per further connection: each seals and writes its part while this
    /// thread seals the header and part 0 (written by [`Self::flush`], as an unstriped reply). Returns
    /// when every further part is on its socket; a part that fails fails the reply.
    fn queue_parallel(&mut self, hb: &[u8], h: &ReplyHeader, body: &[u8], count: usize) -> std::io::Result<()> {
        let deadline = Instant::now() + self.stall;
        for i in 1..count {
            let (a, b) = stripe::part_range(body.len(), count, i);
            let job = stripe::PartJob {
                send: Some(stripe::PartSend {
                    header: PartHeader::of(h.request_id, body.len(), count, i).encode(),
                    slices: vec![(body[a..b].as_ptr(), b - a)],
                }),
                recv: None,
                deadline,
            };
            // SAFETY: `body` is borrowed for this whole call and every posted job is finished below
            // before it returns; the workers only read it.
            unsafe { self.g.workers[i - 1].post(job) };
        }
        let (a, b) = stripe::part_range(body.len(), count, 0);
        let ph = PartHeader::of(h.request_id, body.len(), count, 0).encode();
        let mut res = self.tls(0).and_then(|t| t.queue_parts(&[hb, &ph, &body[a..b]]));
        for w in &self.g.workers[..count - 1] {
            match w.finish() {
                Ok(true) => {}
                Ok(false) => res = res.and(Err(ErrorKind::Interrupted.into())),
                Err(e) => res = res.and(Err(e)),
            }
        }
        self.queued = self.queued.max(1); // only the primary holds records now
        res
    }

    /// [`Self::read_parts`] with a thread per further connection: each reads and opens its piece while
    /// this thread reads the primary's.
    fn read_parts_parallel(&mut self, parts: Vec<PartRead<'_>>, sh: &Shared, cfg: &ServerConfig) -> bool {
        let conns = self.g.conns();
        let (id, total, count) = (self.id, self.total, self.count);
        let deadline = Instant::now() + cfg.stall_timeout;
        let spin = cfg.read_spin.min(BODY_SPIN_GRACE);
        let mut mine: Option<PartRead<'_>> = None;
        let mut posted: Vec<usize> = Vec::with_capacity(parts.len());
        let mut ok = true;
        for p in parts {
            if p.index == 0 {
                mine = Some(p);
                continue;
            }
            let Some(w) = self.g.workers.get(p.index - 1) else {
                ok = false;
                break;
            };
            let job = stripe::PartJob {
                send: None,
                recv: Some(stripe::PartRecv {
                    header: p.hgot < PART_HEADER_LEN,
                    id,
                    total,
                    index: p.index,
                    count,
                    conns,
                    buf: p.buf.as_mut_ptr(),
                    len: p.buf.len(),
                    spin,
                }),
                deadline,
            };
            // SAFETY: the piece is a disjoint part of the caller's buffer, borrowed for this whole call;
            // nothing else touches it and every posted job is finished below before the call returns.
            unsafe { w.post(job) };
            posted.push(p.index - 1);
        }
        if ok {
            if let Some(p) = mine {
                ok = if cfg.read_spin.is_zero() {
                    read_full(self.io, p.buf, sh, false, cfg.stall_timeout).is_ok()
                } else {
                    read_spinning(self.io, p.buf, sh, cfg.stall_timeout, spin).is_ok()
                };
            }
        }
        for &i in &posted {
            if !ok {
                self.g.workers[i].cancel_recv();
            }
            ok &= matches!(self.g.workers[i].finish(), Ok(true));
        }
        ok
    }

    /// Send what [`Self::queue`] encrypted: every connection at the same time.
    fn flush(&mut self) -> std::io::Result<()> {
        let count = std::mem::take(&mut self.queued);
        if count <= 1 {
            return self.tls(0)?.flush_tls();
        }
        let t0 = Instant::now();
        let mut fds = Vec::with_capacity(count);
        loop {
            fds.clear();
            for i in 0..count {
                let t = self.tls(i)?;
                if !t.flush_dontwait()? {
                    fds.push(t.raw_fd());
                }
            }
            if fds.is_empty() {
                return Ok(());
            }
            if t0.elapsed() >= self.stall {
                return Err(ErrorKind::TimedOut.into());
            }
            stripe::wait_any(&fds, libc::POLLOUT, Duration::from_millis(100));
        }
    }

    /// Fill every piece from its connection, all at the same time. False: a connection closed, stalled
    /// or sent something that is not its part of this body.
    fn read_parts(&mut self, mut parts: Vec<PartRead<'_>>, sh: &Shared, cfg: &ServerConfig) -> bool {
        let conns = self.g.conns();
        let grace = cfg.read_spin.min(BODY_SPIN_GRACE);
        let (id, total, count) = (self.id, self.total, self.count);
        let mut last = Instant::now();
        let mut fds = Vec::with_capacity(parts.len());
        loop {
            let mut progress = false;
            fds.clear();
            for p in parts.iter_mut() {
                loop {
                    let in_hdr = p.hgot < PART_HEADER_LEN;
                    if !in_hdr && p.got == p.buf.len() {
                        break;
                    }
                    let Some(io) = self.conn(p.index) else { return false };
                    let r = if in_hdr {
                        io.read_dontwait(&mut p.hdr[p.hgot..])
                    } else {
                        io.read_dontwait(&mut p.buf[p.got..])
                    };
                    match r {
                        Ok(0) => return false,
                        Ok(n) => {
                            progress = true;
                            if in_hdr {
                                p.hgot += n;
                                if p.hgot == PART_HEADER_LEN {
                                    let ok = PartHeader::parse(&p.hdr)
                                        .is_some_and(|h| h.answers(&id, total, p.index, count, conns));
                                    if !ok {
                                        return false;
                                    }
                                }
                            } else {
                                p.got += n;
                            }
                        }
                        Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                            if let Io::Tls(t) = io {
                                fds.push(t.raw_fd());
                            }
                            break;
                        }
                        Err(_) => return false,
                    }
                }
            }
            if fds.is_empty() {
                return true;
            }
            if progress {
                last = Instant::now();
                continue;
            }
            let idle = last.elapsed();
            if idle < grace {
                std::hint::spin_loop();
                continue;
            }
            if sh.shutdown.load(Ordering::SeqCst) || idle >= cfg.stall_timeout {
                return false;
            }
            stripe::wait_any(&fds, libc::POLLIN, cfg.poll);
        }
    }
}

impl Frames for StripedFrames<'_> {
    fn body(&mut self, buf: &mut [u8], sh: &Shared, cfg: &ServerConfig) -> bool {
        if self.count == 0 {
            let mut pb = [0u8; PART_HEADER_LEN];
            if read_full(self.io, &mut pb, sh, false, cfg.stall_timeout).is_err() {
                return false;
            }
            match PartHeader::parse(&pb) {
                Some(p) if p.answers(&self.id, self.total, 0, 0, self.g.conns()) => {
                    self.count = p.count as usize;
                }
                _ => return false,
            }
        }
        if self.pos + buf.len() > self.total {
            return false;
        }
        let (pos, total, count) = (self.pos, self.total, self.count);
        self.pos += buf.len();
        let mut parts: Vec<PartRead<'_>> = stripe::split_mut(buf, pos, total, count)
            .into_iter()
            .map(|(index, buf)| PartRead {
                index,
                hdr: [0u8; PART_HEADER_LEN],
                // a further connection's part header comes in front of the first byte of its part
                hgot: if index > 0 && stripe::part_range(total, count, index).0 >= pos { 0 } else { PART_HEADER_LEN },
                buf,
                got: 0,
            })
            .collect();
        if parts.len() == 1 && parts[0].index == 0 {
            // the primary alone: exactly the unstriped read
            let Some(p) = parts.pop() else { return false };
            if cfg.read_spin.is_zero() {
                return read_full(self.io, p.buf, sh, false, cfg.stall_timeout).is_ok();
            }
            return read_spinning(self.io, p.buf, sh, cfg.stall_timeout, cfg.read_spin.min(BODY_SPIN_GRACE)).is_ok();
        }
        if parts.is_empty() {
            return true;
        }
        if !self.g.workers.is_empty() {
            return self.read_parts_parallel(parts, sh, cfg);
        }
        self.read_parts(parts, sh, cfg)
    }

    fn reply(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        self.queue(h, body)?;
        self.flush()
    }

    fn direct(&self) -> bool {
        self.zero_copy
    }

    fn reply_direct(&mut self, h: &ReplyHeader, body: &[u8]) -> std::io::Result<()> {
        self.queue(h, body)
    }

    fn finish(&mut self) -> std::io::Result<()> {
        if self.queued == 0 {
            return Ok(());
        }
        self.flush()
    }

    fn multi(&self) -> bool {
        true
    }
}

/// Calls of a connection moved to a shm segment: spin on the request sequence for the read spin
/// (500 us when that is 0), then park on the socket until the doorbell, a close or shutdown.
fn serve_shm(sock: &UnixStream, reg: Region, sh: &Arc<Shared>, cfg: &ServerConfig, conn: &Conn, sc: &mut Scratch) {
    let spin = if cfg.read_spin.is_zero() { Duration::from_micros(500) } else { cfg.read_spin };
    let mut f = ShmFrames { sock, reg, seq: 0 };
    // the segment is fresh (all zero): the first request is seq 1, possibly stored before we get here
    let mut last = 0u64;
    loop {
        let t0 = Instant::now();
        let mut i: u32 = 0;
        let cur = loop {
            let c = f.reg.req_seq().load(Ordering::Acquire);
            if c != last {
                break Some(c);
            }
            i = i.wrapping_add(1);
            if i % 64 == 0 && (t0.elapsed() >= spin || sh.shutdown.load(Ordering::Relaxed)) {
                break None;
            }
            std::hint::spin_loop();
        };
        let Some(cur) = cur else {
            if sh.shutdown.load(Ordering::SeqCst) {
                return;
            }
            if shm::park_or_ready(f.reg.srv_parked(), || f.reg.req_seq().load(Ordering::SeqCst) != last) {
                continue;
            }
            let w = shm::wait_bell(sock);
            f.reg.srv_parked().store(0, Ordering::SeqCst);
            match w {
                Ok(shm::Wake::Rang) | Ok(shm::Wake::Timeout) => continue,
                Ok(shm::Wake::Closed) | Err(_) => return,
            }
        };
        last = cur;
        f.seq = cur;
        let mut hb = [0u8; REQUEST_HEADER_LEN];
        f.reg.read(shm::OFF_REQ_HDR, &mut hb); // one private copy, validated below
        let received = Instant::now();
        let h = match RequestHeader::parse(&hb) {
            Ok(h) => h,
            Err((st, id)) => {
                sh.stats.request(&conn.tenant, st.name(), 0.0);
                let _ = f.reply(&ReplyHeader::refusal(st, id, 0), &[]);
                return;
            }
        };
        if !handle_call(&mut f, sh, cfg, conn, h, received, sc) {
            return;
        }
    }
}

impl LaneServer {
    /// Bind the socket and start accepting.
    pub fn start(
        cfg: ServerConfig,
        admission: Arc<Admission>,
        executor: Option<Arc<dyn Executor>>,
    ) -> std::io::Result<LaneServer> {
        if cfg.max_rows == 0 || cfg.max_rows > MAX_ROWS {
            return Err(std::io::Error::new(ErrorKind::InvalidInput, "max_rows must be in 1..=8"));
        }
        let listener = match &cfg.tls {
            None => {
                let l = bind(&cfg.path)?;
                l.set_nonblocking(true)?;
                Listener::Uds(l)
            }
            Some(t) => {
                let l = TcpListener::bind(t.addr)?;
                l.set_nonblocking(true)?;
                Listener::Tcp(l)
            }
        };
        let local = match &listener {
            Listener::Tcp(l) => Some(l.local_addr()?),
            Listener::Uds(_) => None,
        };
        let shared = Arc::new(Shared {
            admission,
            stats: Arc::new(Stats::default()),
            executor: RwLock::new(executor),
            models: RwLock::new(HashMap::new()),
            tickets: Mutex::new(Vec::new()),
            generations: Mutex::new(HashMap::new()),
            shutdown: AtomicBool::new(false),
            connections: AtomicUsize::new(0),
            timing: TripTiming::default(),
            stripe_groups: Mutex::new(Vec::new()),
        });
        let conns: Arc<Mutex<Vec<JoinHandle<()>>>> = Arc::new(Mutex::new(Vec::new()));
        let (sh, c2, cfg2) = (shared.clone(), conns.clone(), cfg.clone());
        let handle = std::thread::Builder::new().name("pgw-lane-accept".into()).spawn(move || {
            while !sh.shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok(acc) => {
                        if sh.connections.load(Ordering::SeqCst) >= cfg2.max_connections {
                            match acc {
                                Accepted::Uds(s) => {
                                    let mut io = Io::Uds(s);
                                    let _ = refuse(&mut io, Status::Busy, [0; 16], 1000);
                                }
                                // no TLS session yet to refuse in: close before the handshake
                                Accepted::Tcp(t) => {
                                    let _ = t.shutdown(std::net::Shutdown::Both);
                                }
                            }
                            continue;
                        }
                        sh.connections.fetch_add(1, Ordering::SeqCst);
                        let slot = ConnSlot(sh.clone());
                        let (sh3, cfg3) = (sh.clone(), cfg2.clone());
                        // a failed spawn drops the closure, and with it the slot
                        let h = std::thread::Builder::new().name("pgw-lane-conn".into()).spawn(move || {
                            let _slot = slot;
                            // a panic ends this connection only: the guards release its admission
                            // and connection counts during unwinding, locks recover from poisoning
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| serve(acc, sh3, cfg3)));
                        });
                        if let Ok(h) = h {
                            let mut v = c2.plock();
                            v.retain(|j| !j.is_finished());
                            v.push(h);
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::Interrupted => {
                        std::thread::sleep(cfg2.poll.min(Duration::from_millis(20)));
                    }
                    Err(_) => std::thread::sleep(cfg2.poll),
                }
            }
        })?;
        Ok(LaneServer { shared, cfg, local, listener: Mutex::new(Some(handle)), conns })
    }

    /// Shared state (admission, stats).
    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// Socket path.
    pub fn path(&self) -> &Path {
        &self.cfg.path
    }

    /// Configuration.
    pub fn config(&self) -> &ServerConfig {
        &self.cfg
    }

    /// Replace the executor (calls in flight finish on the old one).
    pub fn set_executor(&self, ex: Option<Arc<dyn Executor>>) {
        *self.shared.executor.pwrite() = ex;
    }

    /// Publish (or replace) a model under slot `id`.
    pub fn set_model(&self, id: u32, model: ModelEntry) {
        self.shared.models.pwrite().insert(id, Arc::new(model));
    }

    /// Remove a model: tickets for it stop working; open connections keep their table until they
    /// close (the Python side unloads only after draining).
    pub fn remove_model(&self, id: u32) {
        self.shared.models.pwrite().remove(&id);
    }

    /// Accept `ticket` (single use) for `tenant` and model `model` until `ttl` from now.
    pub fn add_ticket(&self, ticket: [u8; TICKET_LEN], tenant: &str, model: u32, ttl: Duration) {
        self.add_bound_ticket(ticket, tenant, model, ttl, None);
    }

    /// [`Self::add_ticket`], and with `cert` (SHA-256 of a DER client certificate, [`crate::tls::cert_digest`])
    /// the ticket opens only a TLS connection that presents that certificate.
    pub fn add_bound_ticket(
        &self,
        ticket: [u8; TICKET_LEN],
        tenant: &str,
        model: u32,
        ttl: Duration,
        cert: Option<[u8; 32]>,
    ) {
        let now = Instant::now();
        let mut t = self.shared.tickets.plock();
        t.retain(|v| v.expires > now);
        t.push(Ticket { key: ticket, tenant: tenant.to_owned(), model, expires: now + ttl, cert });
    }

    /// The bound TCP address (TLS listener), `None` for the Unix domain socket.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local
    }

    /// Unused tickets.
    pub fn pending_tickets(&self) -> usize {
        let now = Instant::now();
        self.shared.tickets.plock().iter().filter(|v| v.expires > now).count()
    }

    /// Close every connection of `tenant` at its next call and drop its unused tickets.
    pub fn revoke_tenant(&self, tenant: &str) {
        *self.shared.generations.plock().entry(tenant.to_owned()).or_default() += 1;
        self.shared.tickets.plock().retain(|v| v.tenant != tenant);
    }

    /// Open connections.
    pub fn connections(&self) -> usize {
        self.shared.connections.load(Ordering::SeqCst)
    }

    /// Stop accepting, close idle connections (within one poll interval; a call in flight finishes
    /// first) and remove the socket file. Waits up to `timeout` for connection threads.
    pub fn stop(&self, timeout: Duration) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.listener.plock().take() {
            let _ = h.join();
        }
        if self.cfg.tls.is_none() {
            let _ = std::fs::remove_file(&self.cfg.path);
        }
        let t0 = Instant::now();
        let handles: Vec<JoinHandle<()>> = std::mem::take(&mut *self.conns.plock());
        for h in handles {
            while !h.is_finished() && t0.elapsed() < timeout {
                std::thread::sleep(Duration::from_millis(5));
            }
            if h.is_finished() {
                let _ = h.join();
            }
        }
    }
}

impl Drop for LaneServer {
    fn drop(&mut self) {
        if !self.shared.shutdown.load(Ordering::SeqCst) {
            self.stop(Duration::from_secs(1));
        }
    }
}
