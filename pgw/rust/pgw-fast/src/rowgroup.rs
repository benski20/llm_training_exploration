//! Row split on the client: one trip sent to N providers at the same time, each holding a contiguous slice
//! of the **output rows** of every weight (`PGW_SERVICE_ROW_SHARD="i/n"` on the providers).
//!
//! Provider `i` computes `W8[rows_i] (x + r) mod 2^K` for the same masked input, so every provider receives
//! exactly the header and body the single provider receives (the same request id, linear, rows, ring,
//! deadline and packed `x_hat`), and replies with its slice of the columns of `y_hat`. This module sends the
//! request on every connection, reads the replies as they arrive on all of them at the same time and places
//! them, in shard order, into the buffer the single-provider path fills: `out[row, m0_i..m1_i]` for shard
//! `i` (one row: every reply is read straight into its place). Everything after that (unmasking with
//! `W r`, the integrity check on the whole result, the non-linear steps) runs on the assembled buffer, as
//! with one provider; nothing of a failed or refused trip is used (the caller sees an error or a non-OK
//! status, exactly as with one connection, and never reads `out` then).
//!
//! The boundaries are a function of `(m, n)` alone ([`shard_bounds`], the same function as the provider's
//! `pgw.core.rowsplit.shard_bounds`); a provider with another layout replies with a body of another length,
//! which is a protocol error here (and its ticket is refused before that, `pgw.wire.rowsplit`).
//!
//! How the connections are driven:
//!
//! * by default from the calling thread alone ([`crate::lane::mux_trip`]): the request is written to each
//!   connection in turn (on TLS that seals the body once per provider, a few microseconds at the lane's
//!   message sizes), then every connection is polled in turn with non-blocking reads while the replies arrive
//!   (the connections' own reply spin, then a `poll` on the sockets still expected). No further thread, no
//!   further busy core: the providers work at the same time, which is where the time goes.
//! * with `PGW_ROW_SPLIT_THREADS=1` (or when a connection is striped): shard 0 on the calling thread and each
//!   further shard on its own thread, which seals, writes, reads and opens its connection's bytes. Each such
//!   thread polls for its next job for `PGW_ROW_SPLIT_SPIN_US` (default 2000) after a trip before it sleeps,
//!   so while a token is in flight every one keeps a core busy. For clients with idle cores and replies large
//!   enough that one core's cipher is the limit.

use crate::lane::{status, Channel, LaneError, RequestHeader};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Shard boundaries are multiples of this when every shard can still get rows (`pgw.core.rowsplit`).
pub const SHARD_ALIGN: usize = 16;
/// Most providers of one row split.
pub const MAX_SHARDS: usize = 16;

/// Contiguous `[m0, m1)` output-row ranges of `m` rows over `n` shards, in order: multiples of
/// [`SHARD_ALIGN`] when `m >= n * SHARD_ALIGN`, else plain balanced cuts. `None`: `n == 0` or `m < n`.
pub fn shard_bounds(m: usize, n: usize) -> Option<Vec<(usize, usize)>> {
    if n == 0 || m < n {
        return None;
    }
    let a = if m >= n * SHARD_ALIGN { SHARD_ALIGN } else { 1 };
    let units = m.div_ceil(a);
    let mut cuts: Vec<usize> = (0..n).map(|j| (units * j / n * a).min(m)).collect();
    cuts.push(m);
    let out: Vec<(usize, usize)> = (0..n).map(|j| (cuts[j], cuts[j + 1])).collect();
    if out.iter().any(|&(a, b)| b <= a) {
        return None;
    }
    Some(out)
}

fn plock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn threads_env() -> bool {
    std::env::var("PGW_ROW_SPLIT_THREADS")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn idle_spin_env() -> Duration {
    let us = std::env::var("PGW_ROW_SPLIT_SPIN_US").ok().and_then(|v| v.trim().parse::<u64>().ok());
    Duration::from_micros(us.unwrap_or(2000).min(100_000))
}

type TripResult = Result<(u8, u32), LaneError>;

/// One call for a further shard. The pointers stay valid, and their buffers untouched by anyone else, from
/// `Peer::post` to the end of the matching `Peer::finish` (the group's trip functions guarantee it: they
/// never return between the two).
enum Job {
    Call {
        h: RequestHeader,
        body: (*const u8, usize),
        out: (*mut u8, usize),
        timeout: Duration,
    },
    Multi {
        ring: u16,
        items: Vec<(u32, u16)>,
        rid: [u8; 16],
        deadline_ms: u32,
        bodies: Vec<(*const u8, usize)>,
        out: (*mut u8, usize),
        timeout: Duration,
    },
}

// SAFETY: see `Job`: the buffers outlive the job and only the worker touches `out` while it runs.
unsafe impl Send for Job {}

const W_IDLE: u32 = 0;
const W_POSTED: u32 = 1;
const W_DONE: u32 = 2;

struct Shared {
    state: AtomicU32,
    quit: AtomicBool,
    parked: AtomicBool,
    job: Mutex<Option<(Job, std::thread::Thread)>>,
    result: Mutex<Option<TripResult>>,
}

/// The thread that drives a further shard's connection (`PGW_ROW_SPLIT_THREADS`).
struct Peer {
    sh: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Peer {
    fn spawn(ch: Arc<Mutex<Channel>>, idle_spin: Duration) -> std::io::Result<Peer> {
        let sh = Arc::new(Shared {
            state: AtomicU32::new(W_IDLE),
            quit: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            job: Mutex::new(None),
            result: Mutex::new(None),
        });
        let sh2 = sh.clone();
        let thread =
            std::thread::Builder::new().name("pgw-row-shard".into()).spawn(move || peer_run(&ch, &sh2, idle_spin))?;
        Ok(Peer { sh, thread: Some(thread) })
    }

    /// # Safety
    /// The job's buffers stay alive and untouched by anyone else until the matching `finish` has returned.
    unsafe fn post(&self, job: Job) {
        *plock(&self.sh.job) = Some((job, std::thread::current()));
        self.sh.state.store(W_POSTED, SeqCst);
        if self.sh.parked.load(SeqCst) {
            if let Some(t) = &self.thread {
                t.thread().unpark();
            }
        }
    }

    /// Wait for the posted job (its own timeout bounds the wait).
    fn finish(&self) -> TripResult {
        let t0 = Instant::now();
        let mut i = 0u32;
        while self.sh.state.load(SeqCst) != W_DONE {
            i = i.wrapping_add(1);
            if i % 256 == 0 && t0.elapsed() >= Duration::from_micros(500) {
                std::thread::park_timeout(Duration::from_millis(1)); // the worker unparks this thread
            } else {
                std::hint::spin_loop();
            }
        }
        let res = plock(&self.sh.result).take();
        self.sh.state.store(W_IDLE, SeqCst);
        res.unwrap_or(Err(LaneError::Closed))
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.sh.quit.store(true, SeqCst);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

fn peer_run(ch: &Mutex<Channel>, sh: &Shared, idle_spin: Duration) {
    let mut idle_from = Instant::now();
    loop {
        let mut i = 0u32;
        loop {
            if sh.quit.load(SeqCst) {
                return;
            }
            if sh.state.load(SeqCst) == W_POSTED {
                break;
            }
            i = i.wrapping_add(1);
            if i % 64 == 0 && idle_from.elapsed() >= idle_spin {
                sh.parked.store(true, SeqCst);
                if sh.state.load(SeqCst) != W_POSTED && !sh.quit.load(SeqCst) {
                    std::thread::park_timeout(Duration::from_millis(100));
                }
                sh.parked.store(false, SeqCst);
            } else {
                std::hint::spin_loop();
            }
        }
        let taken = plock(&sh.job).take();
        let (res, waiter) = match taken {
            Some((job, waiter)) => (run_job(ch, job), Some(waiter)),
            None => (Err(LaneError::Closed), None),
        };
        *plock(&sh.result) = Some(res);
        sh.state.store(W_DONE, SeqCst);
        if let Some(w) = waiter {
            w.unpark();
        }
        idle_from = Instant::now();
    }
}

fn run_job(ch: &Mutex<Channel>, job: Job) -> TripResult {
    match job {
        Job::Call { h, body, out, timeout } => {
            // SAFETY: `Peer::post`'s contract.
            let body = unsafe { std::slice::from_raw_parts(body.0, body.1) };
            let out = unsafe { std::slice::from_raw_parts_mut(out.0, out.1) };
            plock(ch).trip(&h, body, out, timeout)
        }
        Job::Multi { ring, items, rid, deadline_ms, bodies, out, timeout } => {
            // SAFETY: `Peer::post`'s contract.
            let bodies: Vec<&[u8]> = bodies.iter().map(|&(p, n)| unsafe { std::slice::from_raw_parts(p, n) }).collect();
            let out = unsafe { std::slice::from_raw_parts_mut(out.0, out.1) };
            plock(ch).trip_multi(ring, &items, rid, deadline_ms, &bodies, out, timeout)
        }
    }
}

/// One call of the group, as every shard gets it.
enum Call<'a> {
    One { h: &'a RequestHeader, body: &'a [u8] },
    Multi { ring: u16, items: &'a [(u32, u16)], rid: [u8; 16], deadline_ms: u32, bodies: &'a [&'a [u8]] },
}

impl Call<'_> {
    fn run(&self, ch: &Mutex<Channel>, out: &mut [u8], timeout: Duration) -> TripResult {
        match self {
            Call::One { h, body } => plock(ch).trip(h, body, out, timeout),
            Call::Multi { ring, items, rid, deadline_ms, bodies } => {
                plock(ch).trip_multi(*ring, items, *rid, *deadline_ms, bodies, out, timeout)
            }
        }
    }
}

/// Per-shard counters (`TripChannel.shard_stats()`): OK trips and the summed time of this shard's own call
/// (request written to reply body read), nanoseconds.
#[derive(Default)]
pub struct ShardCounters {
    pub trips: AtomicU64,
    pub trip_ns: AtomicU64,
}

/// The further shards of a row split and its layout (shard 0 is the `TripChannel`'s own connection).
pub struct RowGroup {
    /// The connections of shards `1..n`.
    chans: Vec<Arc<Mutex<Channel>>>,
    /// One thread per further connection (`PGW_ROW_SPLIT_THREADS`); empty: the calling thread drives all.
    peers: Vec<Peer>,
    /// `bounds[linear][shard] = (m0, m1)`.
    bounds: Vec<Vec<(usize, usize)>>,
    out_features: Vec<usize>,
    ring_bytes: Vec<usize>,
    /// One buffer per shard for calls of several rows and multi calls (a reply's rows are scattered into the
    /// caller's buffer afterwards); also what keeps one group call at a time.
    scratch: Mutex<Vec<Vec<u8>>>,
    counters: Vec<ShardCounters>,
    /// Whole-group counters: OK trips, their summed wall time and the summed time spent placing replies.
    pub trips: AtomicU64,
    pub trip_ns: AtomicU64,
    pub scatter_ns: AtomicU64,
}

impl RowGroup {
    /// `peers`: the connections of shards `1..n`; `out_features[l]`: the full `m` of linear index `l` (the
    /// ticket's table); `ring_bytes[r]`: bytes per element of ring index `r`.
    pub fn new(peers: Vec<Arc<Mutex<Channel>>>, out_features: &[u32], ring_bytes: &[u8]) -> Result<RowGroup, String> {
        let n = peers.len() + 1;
        if !(2..=MAX_SHARDS).contains(&n) {
            return Err(format!("a row split has 2 to {MAX_SHARDS} providers, got {n}"));
        }
        if out_features.is_empty() || ring_bytes.is_empty() || ring_bytes.iter().any(|&b| b == 0 || b > 8) {
            return Err("row split: empty linear table or bad ring element size".into());
        }
        let mut bounds = Vec::with_capacity(out_features.len());
        for &m in out_features {
            bounds.push(
                shard_bounds(m as usize, n)
                    .ok_or_else(|| format!("row split: cannot split {m} output rows over {n} providers"))?,
            );
        }
        let threads = threads_env() || peers.iter().any(|c| !plock(c).mux_capable());
        let mut ps = Vec::new();
        if threads {
            let spin = idle_spin_env();
            for ch in &peers {
                ps.push(
                    Peer::spawn(ch.clone(), spin)
                        .map_err(|e| format!("row split: cannot start a shard thread ({e})"))?,
                );
            }
        }
        Ok(RowGroup {
            chans: peers,
            peers: ps,
            bounds,
            out_features: out_features.iter().map(|&m| m as usize).collect(),
            ring_bytes: ring_bytes.iter().map(|&b| usize::from(b)).collect(),
            scratch: Mutex::new((0..n).map(|_| Vec::new()).collect()),
            counters: (0..n).map(|_| ShardCounters::default()).collect(),
            trips: AtomicU64::new(0),
            trip_ns: AtomicU64::new(0),
            scatter_ns: AtomicU64::new(0),
        })
    }

    /// Providers of the split.
    pub fn shards(&self) -> usize {
        self.chans.len() + 1
    }

    /// Threads driving further connections (0: the calling thread drives every connection).
    pub fn threads(&self) -> usize {
        self.peers.len()
    }

    /// `(m0, m1)` of every shard for linear index `linear`.
    pub fn bounds(&self, linear: usize) -> Option<&[(usize, usize)]> {
        self.bounds.get(linear).map(Vec::as_slice)
    }

    pub fn counters(&self) -> &[ShardCounters] {
        &self.counters
    }

    /// The further shards' connections (shard order).
    pub fn peer_channels(&self) -> impl Iterator<Item = &Arc<Mutex<Channel>>> {
        self.chans.iter()
    }

    /// Close every further connection (the group ends as a whole: no connection of it is used again).
    pub fn close(&self) {
        for c in &self.chans {
            plock(c).close();
        }
    }

    pub fn any_closed(&self) -> bool {
        self.chans.iter().any(|c| c.try_lock().map(|c| c.closed()).unwrap_or(false))
    }

    /// The call on every shard: reply `i` into `dst[i]`, one result per shard, `ns[i]` the time from the
    /// start to shard `i`'s reply.
    ///
    /// # Safety
    /// Every `dst[i]` is valid for writes of its length, the parts are disjoint, and nobody else touches
    /// them (or the call's buffers) until this returns.
    unsafe fn dispatch(
        &self,
        primary: &Mutex<Channel>,
        call: &Call<'_>,
        dst: &[(*mut u8, usize)],
        timeout: Duration,
        ns: &mut [u64],
    ) -> Vec<TripResult> {
        let t0 = Instant::now();
        if self.peers.is_empty() && plock(primary).mux_capable() {
            // one thread: every connection locked (shard order) for the call
            let mut g0 = plock(primary);
            let mut gs: Vec<std::sync::MutexGuard<'_, Channel>> = self.chans.iter().map(|c| plock(c)).collect();
            let mut refs: Vec<&mut Channel> = Vec::with_capacity(dst.len());
            refs.push(&mut g0);
            refs.extend(gs.iter_mut().map(|g| &mut **g));
            // SAFETY: this function's contract.
            let mut outs: Vec<&mut [u8]> =
                dst.iter().map(|&(p, l)| unsafe { std::slice::from_raw_parts_mut(p, l) }).collect();
            return match call {
                Call::One { h, body } => crate::lane::mux_trip(&mut refs, h, body, &mut outs, timeout, ns),
                Call::Multi { ring, items, rid, deadline_ms, bodies } => crate::lane::mux_trip_multi(
                    &mut refs,
                    *ring,
                    items,
                    *rid,
                    *deadline_ms,
                    bodies,
                    &mut outs,
                    timeout,
                    ns,
                ),
            };
        }
        if self.peers.is_empty() {
            // (a primary that cannot be multiplexed, without shard threads: one connection after the other)
            let mut results = Vec::with_capacity(dst.len());
            for (i, ch) in std::iter::once(primary).chain(self.chans.iter().map(|c| &**c)).enumerate() {
                // SAFETY: this function's contract.
                let d = unsafe { std::slice::from_raw_parts_mut(dst[i].0, dst[i].1) };
                results.push(call.run(ch, d, timeout));
                ns[i] = t0.elapsed().as_nanos() as u64;
            }
            return results;
        }
        for (i, p) in self.peers.iter().enumerate() {
            let job = match call {
                Call::One { h, body } => {
                    Job::Call { h: **h, body: (body.as_ptr(), body.len()), out: dst[i + 1], timeout }
                }
                Call::Multi { ring, items, rid, deadline_ms, bodies } => Job::Multi {
                    ring: *ring,
                    items: items.to_vec(),
                    rid: *rid,
                    deadline_ms: *deadline_ms,
                    bodies: bodies.iter().map(|b| (b.as_ptr(), b.len())).collect(),
                    out: dst[i + 1],
                    timeout,
                },
            };
            // SAFETY: this function's contract; every `post` is followed by its `finish` below.
            unsafe { p.post(job) };
        }
        let mut results: Vec<TripResult> = Vec::with_capacity(dst.len());
        {
            // SAFETY: shard 0's part, disjoint from the parts the workers hold.
            let d0 = unsafe { std::slice::from_raw_parts_mut(dst[0].0, dst[0].1) };
            results.push(call.run(primary, d0, timeout));
            ns[0] = t0.elapsed().as_nanos() as u64;
        }
        for (i, p) in self.peers.iter().enumerate() {
            results.push(p.finish());
            ns[i + 1] = t0.elapsed().as_nanos() as u64;
        }
        results
    }

    fn layout(&self, linear: usize, ring: usize) -> Result<(usize, usize, &[(usize, usize)]), LaneError> {
        match (self.out_features.get(linear), self.ring_bytes.get(ring), self.bounds.get(linear)) {
            (Some(&m), Some(&nb), Some(b)) => Ok((m, nb, b.as_slice())),
            _ => Err(LaneError::Protocol("row split: linear or ring outside the ticket's tables".into())),
        }
    }

    /// The results of every shard as one: any error closes every connection and is the trip's error; else
    /// the first non-OK status (the caller treats it as it treats one connection's); else OK with the
    /// largest `compute_us` (the shards ran at the same time).
    fn settle(&self, primary: &Mutex<Channel>, results: Vec<TripResult>, ns: &[u64]) -> TripResult {
        let mut worst: Option<(u8, u32)> = None;
        let mut err: Option<LaneError> = None;
        let mut compute = 0u32;
        for (i, r) in results.into_iter().enumerate() {
            match r {
                Err(e) => {
                    if err.is_none() {
                        err = Some(e);
                    }
                }
                Ok((s, c)) if s != status::OK => {
                    if worst.is_none() {
                        worst = Some((s, c));
                    }
                }
                Ok((_, c)) => {
                    compute = compute.max(c);
                    self.counters[i].trips.fetch_add(1, SeqCst);
                    self.counters[i].trip_ns.fetch_add(ns[i], SeqCst);
                }
            }
        }
        if let Some(e) = err {
            plock(primary).close();
            self.close();
            return Err(e);
        }
        if let Some((s, c)) = worst {
            if status::closing(s) {
                plock(primary).close();
                self.close();
            }
            return Ok((s, c));
        }
        Ok((status::OK, compute))
    }

    /// One trip on every shard at the same time: the same header and body to each; on OK `out` holds the
    /// whole reply (`rows x m` elements, shard `i`'s columns at `m0_i..m1_i` of every row).
    pub fn trip(
        &self,
        primary: &Mutex<Channel>,
        h: &RequestHeader,
        body: &[u8],
        out: &mut [u8],
        timeout: Duration,
    ) -> TripResult {
        let (m, nb, bounds) = self.layout(usize::from(h.linear), usize::from(h.ring))?;
        let rows = usize::from(h.rows);
        if rows == 0 || out.len() != rows * m * nb {
            return Err(LaneError::Protocol("row split: the reply buffer does not match the linear".into()));
        }
        let t0 = Instant::now();
        let n = bounds.len();
        let mut scratch = plock(&self.scratch);
        // one row: every shard's reply is one contiguous, disjoint part of `out`; several rows: each shard
        // reads into its scratch and the rows are placed afterwards
        let direct = rows == 1;
        let base = out.as_mut_ptr();
        let mut dst: Vec<(*mut u8, usize)> = Vec::with_capacity(n);
        for (i, &(m0, m1)) in bounds.iter().enumerate() {
            let len = rows * (m1 - m0) * nb;
            if direct {
                // SAFETY: `m0 * nb + len <= out.len()` (bounds cover `0..m`), and the parts are disjoint.
                dst.push((unsafe { base.add(m0 * nb) }, len));
            } else {
                let s = &mut scratch[i];
                s.resize(len, 0);
                dst.push((s.as_mut_ptr(), len));
            }
        }
        let mut ns = vec![0u64; n];
        // SAFETY: `body`, `out` and `scratch` are borrowed (or locked) by this function until `dispatch`
        // returns; the parts of `out` (or the scratch buffers) are disjoint.
        let results = unsafe { self.dispatch(primary, &Call::One { h, body }, &dst, timeout, &mut ns) };
        let res = self.settle(primary, results, &ns);
        if matches!(res, Ok((s, _)) if s == status::OK) {
            if !direct {
                let t1 = Instant::now();
                for (i, &(m0, m1)) in bounds.iter().enumerate() {
                    let w = (m1 - m0) * nb;
                    for r in 0..rows {
                        out[(r * m + m0) * nb..(r * m + m0) * nb + w].copy_from_slice(&scratch[i][r * w..(r + 1) * w]);
                    }
                }
                self.scatter_ns.fetch_add(t1.elapsed().as_nanos() as u64, SeqCst);
            }
            self.trips.fetch_add(1, SeqCst);
            self.trip_ns.fetch_add(t0.elapsed().as_nanos() as u64, SeqCst);
        }
        res
    }

    /// One lane-format-2 `multi` call on every shard at the same time (the same items and bodies to each);
    /// on OK `out` holds the items' whole `y_hat` in order.
    #[allow(clippy::too_many_arguments)]
    pub fn trip_multi(
        &self,
        primary: &Mutex<Channel>,
        ring: u16,
        items: &[(u32, u16)],
        rid: [u8; 16],
        deadline_ms: u32,
        bodies: &[&[u8]],
        out: &mut [u8],
        timeout: Duration,
    ) -> TripResult {
        let n = self.shards();
        let mut total = 0usize;
        let mut lens = vec![0usize; n];
        let mut lay = Vec::with_capacity(items.len());
        for &(linear, rows) in items {
            let (m, nb, bounds) = self.layout(linear as usize, usize::from(ring))?;
            let rows = usize::from(rows);
            total += rows * m * nb;
            for (i, &(m0, m1)) in bounds.iter().enumerate() {
                lens[i] += rows * (m1 - m0) * nb;
            }
            lay.push((m, nb, bounds, rows));
        }
        if items.is_empty() || out.len() != total {
            return Err(LaneError::Protocol("row split: the reply buffer does not match the items".into()));
        }
        let t0 = Instant::now();
        let mut scratch = plock(&self.scratch);
        let mut dst: Vec<(*mut u8, usize)> = Vec::with_capacity(n);
        for (i, &len) in lens.iter().enumerate() {
            let s = &mut scratch[i];
            s.resize(len, 0);
            dst.push((s.as_mut_ptr(), len));
        }
        let mut ns = vec![0u64; n];
        let call = Call::Multi { ring, items, rid, deadline_ms, bodies };
        // SAFETY: as in `trip`: the scratch buffers are locked by this function and disjoint.
        let results = unsafe { self.dispatch(primary, &call, &dst, timeout, &mut ns) };
        let res = self.settle(primary, results, &ns);
        if matches!(res, Ok((s, _)) if s == status::OK) {
            let t1 = Instant::now();
            let mut off = 0usize;
            let mut soff = vec![0usize; n];
            for &(m, nb, bounds, rows) in &lay {
                for (i, &(m0, m1)) in bounds.iter().enumerate() {
                    let w = (m1 - m0) * nb;
                    for r in 0..rows {
                        let d = off + (r * m + m0) * nb;
                        out[d..d + w].copy_from_slice(&scratch[i][soff[i] + r * w..soff[i] + (r + 1) * w]);
                    }
                    soff[i] += rows * w;
                }
                off += rows * m * nb;
            }
            self.scatter_ns.fetch_add(t1.elapsed().as_nanos() as u64, SeqCst);
            self.trips.fetch_add(1, SeqCst);
            self.trip_ns.fetch_add(t0.elapsed().as_nanos() as u64, SeqCst);
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_cover_in_order_and_align() {
        for &(m, n) in &[(896usize, 2usize), (5120, 2), (27648, 3), (152064, 4), (151936, 3), (7, 2), (33, 2), (4, 4)] {
            let b = shard_bounds(m, n).unwrap();
            assert_eq!(b.len(), n);
            assert_eq!(b[0].0, 0);
            assert_eq!(b[n - 1].1, m);
            for j in 0..n {
                assert!(b[j].1 > b[j].0);
                if j > 0 {
                    assert_eq!(b[j].0, b[j - 1].1);
                    if m >= n * SHARD_ALIGN {
                        assert_eq!(b[j].0 % SHARD_ALIGN, 0);
                    }
                }
            }
        }
        assert_eq!(shard_bounds(5120, 2).unwrap(), vec![(0, 2560), (2560, 5120)]);
        assert_eq!(shard_bounds(33, 2).unwrap(), vec![(0, 16), (16, 33)]);
        assert_eq!(shard_bounds(7, 2).unwrap(), vec![(0, 3), (3, 7)]);
        assert_eq!(shard_bounds(100, 3).unwrap(), vec![(0, 32), (32, 64), (64, 100)]);
        assert!(shard_bounds(1, 2).is_none());
        assert!(shard_bounds(8, 0).is_none());
    }
}
