//! TLS 1.3 for the TCP lane (rustls with the `ring` provider).
//!
//! The TCP listener never speaks plaintext: every accepted connection completes a TLS 1.3 handshake
//! (the service's own certificate and key, the same files as its HTTPS listener) before the lane's
//! `open` frame is read. ALPN `pgw-lane/1` is selected when the client offers it (a client offering
//! only other protocols is refused by rustls). Client certificates are verified against the
//! service's client CA when one is configured (optional, or required with `require_client_cert`),
//! and a ticket issued to a gateway that presented a certificate on `lane/open` is **bound** to the
//! SHA-256 of that certificate: the lane connection must present the same certificate
//! ([`cert_digest`], checked in the server's `open`). Session tickets are off (one connection per
//! worker, opened once), so no resumption state exists.

use std::io::{self, ErrorKind, IoSlice, Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};

/// ALPN protocol of the lane (= `pgw.wire.lane.LANE_ALPN`, pgw-fast `lane::ALPN`).
pub const ALPN: &[u8] = b"pgw-lane/1";

/// Keep-alive idle time of TCP lane sockets in seconds: `PGW_LANE_KEEPALIVE_S` (default 15; 0 = off).
///
/// Over a WAN an idle lane connection (between chats) crosses NATs and stateful firewalls that forget idle TCP
/// flows (carrier-grade NAT and some home routers after 30 s to a few minutes). A forgotten flow turns the next
/// trip into a reset or, worse, a silent drop that waits for the trip timeout. Keep-alive probes (empty ACKs, no
/// payload: the peer learns nothing it does not already know) keep the mapping and detect a dead path; with them
/// `TCP_USER_TIMEOUT` bounds how long unacknowledged data or probes may wait before the socket errors (idle + 3
/// probes 5 s apart), so a dead path fails over in seconds, not at the request timeout.
pub fn keepalive_s() -> u32 {
    std::env::var("PGW_LANE_KEEPALIVE_S").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(15).min(7200)
}

/// TCP options of a lane socket over a WAN (both ends): `SO_KEEPALIVE` with the [`keepalive_s`] idle time,
/// 5 s probe interval, 3 probes, and `TCP_USER_TIMEOUT` = idle + 15 s (Linux; elsewhere the OS's keep-alive
/// timers). Changes no byte of the stream. Best effort: an option the OS refuses is skipped.
pub fn tune_wan_socket(tcp: &TcpStream) {
    use std::os::fd::AsRawFd;
    let idle = keepalive_s();
    if idle == 0 {
        return;
    }
    let fd = tcp.as_raw_fd();
    let set = |level: libc::c_int, opt: libc::c_int, v: libc::c_int| {
        // SAFETY: valid socket fd, a c_int option value of the right size.
        unsafe {
            libc::setsockopt(
                fd,
                level,
                opt,
                (&v as *const libc::c_int).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }
    };
    set(libc::SOL_SOCKET, libc::SO_KEEPALIVE, 1);
    #[cfg(target_os = "linux")]
    {
        set(libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, idle as libc::c_int);
        set(libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, 5);
        set(libc::IPPROTO_TCP, libc::TCP_KEEPCNT, 3);
        set(libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT, ((idle + 15) * 1000) as libc::c_int);
    }
    #[cfg(target_os = "macos")]
    {
        set(libc::IPPROTO_TCP, libc::TCP_KEEPALIVE, idle as libc::c_int);
    }
}

fn env_f64(name: &str, lo: f64, hi: f64) -> Option<f64> {
    let v = std::env::var(name).ok()?.trim().parse::<f64>().ok()?;
    if v.is_nan() || v <= 0.0 {
        return None;
    }
    Some(v.clamp(lo, hi))
}

/// Opt-in pacing of a client lane socket (= `pgw.wire.pacing.apply_pacing`, the same environment variables):
/// `PGW_LANE_PACE_UP_MBIT` x `PGW_LANE_PACE_FRACTION` (default 0.95) as `SO_MAX_PACING_RATE` (kernel pacing),
/// `PGW_LANE_PACE_DOWN_MBIT` + `PGW_LANE_RTT_MS` as `TCP_WINDOW_CLAMP` = 2 x BDP (at least 256 KiB),
/// `PGW_LANE_CC` as `TCP_CONGESTION` (`auto` = prague, else bbr, when the kernel lists them) and
/// `PGW_LANE_NOTSENT_LOWAT` (1 = 128 KiB). Linux only; nothing is set unless configured. The rates come from link
/// settings only, never from data, and no byte of the stream changes. Refused options are skipped.
pub fn tune_pacing(tcp: &TcpStream) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fd = tcp.as_raw_fd();
        let set = |level: libc::c_int, opt: libc::c_int, v: libc::c_int| {
            // SAFETY: valid socket fd, a c_int option value of the right size.
            unsafe {
                libc::setsockopt(
                    fd,
                    level,
                    opt,
                    (&v as *const libc::c_int).cast(),
                    std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                );
            }
        };
        if let Ok(cc) = std::env::var("PGW_LANE_CC") {
            let mut cc = cc.trim().to_ascii_lowercase();
            if cc == "auto" {
                let have = std::fs::read_to_string("/proc/sys/net/ipv4/tcp_available_congestion_control")
                    .unwrap_or_default();
                let names: Vec<&str> = have.split_whitespace().collect();
                cc = if names.contains(&"prague") {
                    "prague".into()
                } else if names.contains(&"bbr") {
                    "bbr".into()
                } else {
                    String::new()
                };
            }
            if !cc.is_empty() && cc.len() <= 15 && cc.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                // SAFETY: valid fd; the option value is the name's bytes and its length.
                unsafe {
                    libc::setsockopt(
                        fd,
                        libc::IPPROTO_TCP,
                        libc::TCP_CONGESTION,
                        cc.as_ptr().cast(),
                        cc.len() as libc::socklen_t,
                    );
                }
            }
        }
        if let Some(l) = env_f64("PGW_LANE_NOTSENT_LOWAT", 1.0, (1u64 << 30) as f64) {
            let l = if l as i64 == 1 { 128 << 10 } else { l as libc::c_int };
            set(libc::IPPROTO_TCP, libc::TCP_NOTSENT_LOWAT, l);
        }
        if let (Some(down), Some(rtt)) =
            (env_f64("PGW_LANE_PACE_DOWN_MBIT", 0.1, 400_000.0), env_f64("PGW_LANE_RTT_MS", 0.05, 2000.0))
        {
            let bdp = down * 1e6 / 8.0 * rtt / 1e3;
            let clamp = (2.0 * bdp).clamp((256u32 << 10) as f64, (1u32 << 30) as f64);
            set(libc::IPPROTO_TCP, libc::TCP_WINDOW_CLAMP, clamp as libc::c_int);
        }
        if let Some(up) = env_f64("PGW_LANE_PACE_UP_MBIT", 0.1, 400_000.0) {
            let frac = env_f64("PGW_LANE_PACE_FRACTION", 0.5, 1.0).unwrap_or(0.95);
            let rate = ((up * frac * 1e6 / 8.0) as u64).clamp(1, 0xFFFF_FFFE) as u32;
            // SAFETY: valid fd, a u32 option value (bytes per second).
            unsafe {
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_MAX_PACING_RATE,
                    (&rate as *const u32).cast(),
                    std::mem::size_of::<u32>() as libc::socklen_t,
                );
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = tcp;
}

/// SHA-256 of a DER certificate (the ticket binding).
pub fn cert_digest(der: &[u8]) -> [u8; 32] {
    let d = ring::digest::digest(&ring::digest::SHA256, der);
    let mut out = [0u8; 32];
    out.copy_from_slice(d.as_ref());
    out
}

/// Environment switch of the lane's TLS cryptography: `ring` selects the `ring` provider (the only one before
/// 2026-12-01); anything else, or unset, AWS-LC where it is built in (Unix).
pub const CRYPTO_ENV: &str = "PGW_LANE_TLS_CRYPTO";

/// True when [`crypto_provider`] gives the `ring` provider (asked for, or the only one in this build).
pub fn crypto_is_ring() -> bool {
    !cfg!(unix) || std::env::var(CRYPTO_ENV).is_ok_and(|v| v.trim().eq_ignore_ascii_case("ring"))
}

/// Name of the provider [`crypto_provider`] gives now: `"aws-lc"` or `"ring"`.
pub fn crypto_name() -> &'static str {
    if crypto_is_ring() {
        "ring"
    } else {
        "aws-lc"
    }
}

/// The cryptography of the lane's TLS sessions (both ends; read when a configuration is built).
///
/// AWS-LC on Unix: the same three TLS 1.3 suites in the same order as `ring`'s provider
/// (AES-256-GCM-SHA384, AES-128-GCM-SHA256, ChaCha20-Poly1305) and the same key-exchange groups in the same
/// order (X25519, P-256, P-384; no post-quantum hybrid, so the handshake offers what it offered before), so a
/// peer on either provider negotiates exactly what two `ring` peers did. What changes is the code that seals
/// and opens the records: AWS-LC runs AES-GCM as one stitched VAES + VPCLMULQDQ pass (AVX-512 or AVX2, picked
/// at run time). `PGW_LANE_TLS_CRYPTO=ring` (or a non-Unix build) keeps `ring`. Certificate verification is
/// rustls-webpki with the chosen provider's signature algorithms (the same set) either way.
pub fn crypto_provider() -> rustls::crypto::CryptoProvider {
    #[cfg(unix)]
    if !crypto_is_ring() {
        use rustls::crypto::aws_lc_rs as lc;
        return rustls::crypto::CryptoProvider {
            cipher_suites: vec![
                lc::cipher_suite::TLS13_AES_256_GCM_SHA384,
                lc::cipher_suite::TLS13_AES_128_GCM_SHA256,
                lc::cipher_suite::TLS13_CHACHA20_POLY1305_SHA256,
            ],
            kx_groups: vec![lc::kx_group::X25519, lc::kx_group::SECP256R1, lc::kx_group::SECP384R1],
            ..lc::default_provider()
        };
    }
    rustls::crypto::ring::default_provider()
}

fn certs(pem: &[u8], what: &str) -> Result<Vec<CertificateDer<'static>>, String> {
    let mut v = Vec::new();
    for c in CertificateDer::pem_slice_iter(pem) {
        v.push(c.map_err(|e| format!("{what}: {e}"))?);
    }
    if v.is_empty() {
        return Err(format!("{what} holds no certificate"));
    }
    Ok(v)
}

/// Server configuration: TLS 1.3 only, `cert_pem` (chain, leaf first) and `key_pem`, ALPN
/// `pgw-lane/1`; with `client_ca_pem`, client certificates are verified against it (and required when
/// `require_client_cert`).
pub fn server_config(
    cert_pem: &[u8],
    key_pem: &[u8],
    client_ca_pem: Option<&[u8]>,
    require_client_cert: bool,
) -> Result<Arc<rustls::ServerConfig>, String> {
    let chain = certs(cert_pem, "server certificate")?;
    let key = PrivateKeyDer::from_pem_slice(key_pem).map_err(|e| format!("server key: {e}"))?;
    let provider = Arc::new(crypto_provider());
    let builder = rustls::ServerConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("TLS config: {e}"))?;
    let builder = match client_ca_pem {
        Some(ca) => {
            let mut roots = rustls::RootCertStore::empty();
            for c in certs(ca, "client CA")? {
                roots.add(c).map_err(|e| format!("client CA: {e}"))?;
            }
            let b = rustls::server::WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider);
            let b = if require_client_cert { b } else { b.allow_unauthenticated() };
            builder.with_client_cert_verifier(b.build().map_err(|e| format!("client verifier: {e}"))?)
        }
        None if require_client_cert => return Err("require_client_cert needs a client CA".into()),
        None => builder.with_no_client_auth(),
    };
    let mut cfg = builder.with_single_cert(chain, key).map_err(|e| format!("server certificate/key: {e}"))?;
    cfg.alpn_protocols = vec![ALPN.to_vec()];
    cfg.send_tls13_tickets = 0;
    Ok(Arc::new(cfg))
}

/// Bytes of one batched `recv` of TLS records (a 1-row request of the widest 72B linear is ~120 KB).
const TLS_RAW_BYTES: usize = 256 << 10;

/// One accepted TLS connection, with batched reads: one `recv` takes everything the socket holds (up to
/// [`TLS_RAW_BYTES`]) and the records are handed to rustls from memory, instead of rustls' own reads of
/// at most 4-16 KiB each (a 30 KB request took 5 `recv` calls). The bytes rustls sees, their order and
/// every check are unchanged; only ciphertext sits in `raw`.
pub struct TlsIo {
    conn: rustls::ServerConnection,
    sock: TcpStream,
    raw: Vec<u8>,
    /// `raw[lo..hi]`: received, not yet given to rustls.
    lo: usize,
    hi: usize,
}

fn tls_err(e: rustls::Error) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, e)
}

impl TlsIo {
    /// Complete the handshake on `tcp` within `budget` (polling `stop` every read timeout).
    /// `stall` bounds every socket write (a peer that stops reading cannot pin the connection thread).
    pub fn accept(
        tcp: TcpStream,
        cfg: Arc<rustls::ServerConfig>,
        poll: Duration,
        budget: Duration,
        stall: Duration,
        stop: impl Fn() -> bool,
    ) -> io::Result<TlsIo> {
        tcp.set_nodelay(true)?;
        tune_wan_socket(&tcp);
        tcp.set_read_timeout(Some(poll))?;
        tcp.set_write_timeout(Some(stall))?;
        let mut conn = rustls::ServerConnection::new(cfg).map_err(|e| io::Error::other(e.to_string()))?;
        // the whole reply of a call is queued at once and flushed below (no 64 KiB cap)
        conn.set_buffer_limit(None);
        let mut sock = tcp;
        let by = Instant::now() + budget;
        while conn.is_handshaking() {
            match conn.complete_io(&mut sock) {
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {}
                Err(e) => return Err(e),
            }
            if conn.is_handshaking() && (Instant::now() >= by || stop()) {
                return Err(ErrorKind::TimedOut.into());
            }
        }
        while conn.wants_write() {
            conn.write_tls(&mut sock)?;
        }
        Ok(TlsIo { conn, sock, raw: vec![0u8; TLS_RAW_BYTES], lo: 0, hi: 0 })
    }

    /// SHA-256 of the verified client certificate (leaf), if the client presented one.
    pub fn peer_cert_digest(&self) -> Option<[u8; 32]> {
        self.conn.peer_certificates().and_then(|c| c.first()).map(|d| cert_digest(d.as_ref()))
    }

    /// Header and body as one batch of TLS records, written with vectored socket writes.
    pub fn send(&mut self, hdr: &[u8], body: &[u8]) -> io::Result<()> {
        self.queue(hdr, body)?;
        self.flush_tls()
    }

    /// Encrypt header and body into the connection's outgoing records without touching the socket
    /// (never blocks on the peer; the buffer has no cap). [`TlsIo::flush_tls`] sends them.
    pub fn queue(&mut self, hdr: &[u8], body: &[u8]) -> io::Result<()> {
        let mut bufs = [IoSlice::new(hdr), IoSlice::new(body)];
        let mut slices: &mut [IoSlice<'_>] = &mut bufs;
        while !slices.is_empty() && slices.iter().any(|b| !b.is_empty()) {
            let n = self.conn.writer().write_vectored(slices)?;
            if n == 0 {
                return Err(ErrorKind::WriteZero.into());
            }
            IoSlice::advance_slices(&mut slices, n);
        }
        Ok(())
    }

    /// [`TlsIo::queue`] of any number of parts, in order.
    pub fn queue_parts(&mut self, parts: &[&[u8]]) -> io::Result<()> {
        let mut bufs: Vec<IoSlice<'_>> = parts.iter().map(|p| IoSlice::new(p)).collect();
        let mut slices: &mut [IoSlice<'_>] = &mut bufs;
        while !slices.is_empty() && slices.iter().any(|b| !b.is_empty()) {
            let n = self.conn.writer().write_vectored(slices)?;
            if n == 0 {
                return Err(ErrorKind::WriteZero.into());
            }
            IoSlice::advance_slices(&mut slices, n);
        }
        Ok(())
    }

    /// Write queued records to the socket without blocking. `Ok(true)`: nothing is left; `Ok(false)`:
    /// the socket takes no more for now (wait for it to become writable).
    pub fn flush_dontwait(&mut self) -> io::Result<bool> {
        use std::os::fd::AsRawFd;
        let mut w = crate::stripe::DontWait(self.sock.as_raw_fd());
        while self.conn.wants_write() {
            match self.conn.write_tls(&mut w) {
                Ok(0) => return Err(ErrorKind::WriteZero.into()),
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }

    /// The socket's descriptor (for `poll`).
    pub fn raw_fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::AsRawFd;
        self.sock.as_raw_fd()
    }

    /// Write every queued record to the socket.
    pub fn flush_tls(&mut self) -> io::Result<()> {
        while self.conn.wants_write() {
            match self.conn.write_tls(&mut self.sock) {
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Hand received records to rustls until decrypted bytes (or the peer's close) wait, or `raw` is
    /// drained. True: something waits for the reader.
    fn feed(&mut self) -> io::Result<bool> {
        loop {
            let st = self.conn.process_new_packets().map_err(tls_err)?;
            if st.plaintext_bytes_to_read() > 0 || st.peer_has_closed() {
                return Ok(true);
            }
            if self.lo >= self.hi {
                return Ok(false);
            }
            let mut rd = &self.raw[self.lo..self.hi];
            let n = self.conn.read_tls(&mut rd)?;
            if n == 0 {
                return Ok(false); // rustls takes no more until its plaintext is read (not reached: none waits)
            }
            self.lo += n;
        }
    }

    /// One `recv` of everything the socket holds into `raw` (which must be drained). `dontwait`:
    /// `MSG_DONTWAIT` (the socket stays in blocking mode), `WouldBlock` if nothing is there; else a
    /// blocking `recv` bounded by the socket's read timeout. `Ok(0)`: end of stream.
    fn pull(&mut self, dontwait: bool) -> io::Result<usize> {
        use std::os::fd::AsRawFd;
        debug_assert!(self.lo == self.hi);
        self.lo = 0;
        self.hi = 0;
        let flags = if dontwait { libc::MSG_DONTWAIT } else { 0 };
        // SAFETY: valid socket, writable buffer of `raw.len()` bytes.
        let n = unsafe { libc::recv(self.sock.as_raw_fd(), self.raw.as_mut_ptr().cast(), self.raw.len(), flags) };
        if n < 0 {
            return Err(io::Error::last_os_error());
        }
        self.hi = n as usize;
        Ok(self.hi)
    }

    /// Plaintext into `buf` (at least one byte, or `Ok(0)` at a clean close). `dontwait`: only
    /// non-blocking socket reads (`WouldBlock` when the socket has nothing more); else blocking reads
    /// bounded by the socket's read timeout.
    pub fn read_plain(&mut self, buf: &mut [u8], dontwait: bool) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        // as rustls' own stream: anything rustls has to send (e.g. a key update answer) goes first
        self.flush_tls()?;
        loop {
            match self.conn.reader().read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(e) => return Err(e),
            }
            if self.lo < self.hi {
                let mut rd = &self.raw[self.lo..self.hi];
                let n = self.conn.read_tls(&mut rd)?;
                self.lo += n;
                self.conn.process_new_packets().map_err(tls_err)?;
                continue;
            }
            if self.pull(dontwait)? == 0 {
                // end of stream: rustls decides (Ok(0) after close_notify, else UnexpectedEof)
                self.conn.read_tls(&mut &[][..])?;
                self.conn.process_new_packets().map_err(tls_err)?;
                return match self.conn.reader().read(buf) {
                    Err(e) if e.kind() == ErrorKind::WouldBlock => Err(ErrorKind::UnexpectedEof.into()),
                    r => r,
                };
            }
        }
    }

    /// Pull TLS records with non-blocking socket reads until decrypted bytes are waiting, `spin`
    /// passes or `stop()`. Any error is left for the regular read to surface (the TLS state keeps it).
    pub fn spin_for_data(&mut self, spin: Duration, stop: impl Fn() -> bool) {
        let t0 = Instant::now();
        let mut i: u32 = 0;
        loop {
            match self.feed() {
                Ok(false) if self.lo >= self.hi => {}
                _ => return, // data, a close or an error: the regular read reports it
            }
            match self.pull(true) {
                Ok(0) => return, // EOF: the regular read reports it
                Ok(_) => continue,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {}
                Err(_) => return,
            }
            i = i.wrapping_add(1);
            if i % 32 == 0 && (t0.elapsed() >= spin || stop()) {
                return;
            }
            std::hint::spin_loop();
        }
    }

    /// True once the peer has closed this connection (its close_notify, the end of the stream or an error
    /// was received). Reads what the socket holds without blocking; decrypted bytes stay queued for the reader.
    pub fn peer_closed(&mut self) -> bool {
        loop {
            match self.feed() {
                Ok(true) => {
                    // decrypted bytes or the peer's close are waiting
                    return self.conn.process_new_packets().map(|st| st.peer_has_closed()).unwrap_or(true);
                }
                Ok(false) => {}
                Err(_) => return true,
            }
            match self.pull(true) {
                Ok(0) => return true,
                Ok(_) => {}
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => return false,
                Err(_) => return true,
            }
        }
    }

    pub fn set_read_timeout(&self, d: Option<Duration>) -> io::Result<()> {
        self.sock.set_read_timeout(d)
    }

    pub fn close(&mut self) {
        self.conn.send_close_notify();
        while self.conn.wants_write() {
            if self.conn.write_tls(&mut self.sock).is_err() {
                break;
            }
        }
        let _ = self.sock.shutdown(std::net::Shutdown::Both);
    }
}

impl Read for TlsIo {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_plain(buf, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    fn opt(tcp: &TcpStream, level: libc::c_int, name: libc::c_int) -> libc::c_int {
        let mut v: libc::c_int = -1;
        let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        // SAFETY: valid fd, out-pointer of the right size.
        let r =
            unsafe { libc::getsockopt(tcp.as_raw_fd(), level, name, (&mut v as *mut libc::c_int).cast(), &mut len) };
        assert_eq!(r, 0);
        v
    }

    #[test]
    fn crypto_provider_keeps_suites_and_groups() {
        // one test mutates the process environment: both settings are checked here, in order
        let names = |p: &rustls::crypto::CryptoProvider| {
            (
                p.cipher_suites.iter().map(|s| s.suite()).collect::<Vec<_>>(),
                p.kx_groups.iter().map(|g| g.name()).collect::<Vec<_>>(),
            )
        };
        std::env::set_var(CRYPTO_ENV, "ring");
        assert!(crypto_is_ring());
        assert_eq!(crypto_name(), "ring");
        let ring = names(&crypto_provider());
        assert_eq!(ring, names(&rustls::crypto::ring::default_provider()));
        std::env::remove_var(CRYPTO_ENV);
        let dflt = names(&crypto_provider());
        // the same TLS 1.3 suites and key-exchange groups, in the same order, whichever code computes them
        let ring13: Vec<_> = ring.0.iter().copied().filter(|s| format!("{s:?}").starts_with("TLS13_")).collect();
        assert_eq!(dflt.0, ring13);
        assert_eq!(dflt.1, ring.1);
        assert_eq!(crypto_name(), if cfg!(unix) { "aws-lc" } else { "ring" });
    }

    /// `cargo test -p pgw-lane --release record_aead -- --ignored --nocapture`: AES-256-GCM over 16 KB records
    /// (the lane's TLS records), one core, `ring` against AWS-LC.
    #[cfg(unix)]
    #[test]
    #[ignore]
    fn bench_record_aead() {
        const REC: usize = 16 << 10;
        const N: usize = 4000;
        let key = [7u8; 32];
        let mut buf = vec![0x5au8; REC + 16];
        let best = |f: &mut dyn FnMut()| {
            (0..5)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        };
        let rk = ring::aead::LessSafeKey::new(ring::aead::UnboundKey::new(&ring::aead::AES_256_GCM, &key).unwrap());
        let r = best(&mut || {
            for i in 0..N {
                let mut n = [0u8; 12];
                n[..8].copy_from_slice(&(i as u64).to_le_bytes());
                let nonce = ring::aead::Nonce::assume_unique_for_key(n);
                let tag = rk.seal_in_place_separate_tag(nonce, ring::aead::Aad::empty(), &mut buf[..REC]).unwrap();
                let _ = std::hint::black_box(tag);
            }
        });
        use aws_lc_rs::aead as lc;
        let lk = lc::LessSafeKey::new(lc::UnboundKey::new(&lc::AES_256_GCM, &key).unwrap());
        let a = best(&mut || {
            for i in 0..N {
                let mut n = [0u8; 12];
                n[..8].copy_from_slice(&(i as u64).to_le_bytes());
                let nonce = lc::Nonce::assume_unique_for_key(n);
                let tag = lk.seal_in_place_separate_tag(nonce, lc::Aad::empty(), &mut buf[..REC]).unwrap();
                let _ = std::hint::black_box(tag);
            }
        });
        let gbs = |s: f64| (N * REC) as f64 / s / 1e9;
        println!("AES-256-GCM seal, 16 KB records: ring {:.2} GB/s, AWS-LC {:.2} GB/s", gbs(r), gbs(a));
    }

    #[test]
    fn wan_socket_options_keepalive_and_user_timeout() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        assert_eq!(opt(&c, libc::SOL_SOCKET, libc::SO_KEEPALIVE), 0);
        tune_wan_socket(&c);
        assert_ne!(opt(&c, libc::SOL_SOCKET, libc::SO_KEEPALIVE), 0);
        #[cfg(target_os = "linux")]
        {
            let idle = keepalive_s() as libc::c_int;
            assert_eq!(opt(&c, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE), idle);
            assert_eq!(opt(&c, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL), 5);
            assert_eq!(opt(&c, libc::IPPROTO_TCP, libc::TCP_KEEPCNT), 3);
            assert_eq!(opt(&c, libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT), (idle + 15) * 1000);
        }
    }
}
