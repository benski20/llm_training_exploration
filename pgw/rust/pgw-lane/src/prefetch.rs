//! Weight prefetch between trips (opt-in): warm the GPU's cache with the weight the next trip reads.
//!
//! A decode pass calls a model's linears in a fixed, public order, and between two trips of one session
//! the GPU idles for the client's work and the network (hundreds of microseconds). A one-row trip is
//! bound by how fast the int8 weight streams from device memory; on GPUs with a large L2 cache (L40S:
//! a 68 MB weight streams at about 0.6 TB/s cold and 3.6 TB/s from the cache) a weight read during that
//! idle time is served from the cache when the trip comes.
//!
//! The Python service captures one **prefetch graph** per linear (the fused GEMV of the linear's first
//! megabytes on a zero input into a scratch output, on its own stream) and registers it here. After
//! every OK graph trip, once its reply is written, [`Prefetcher::after_trip`] learns "which linear did
//! this tenant call after that one" (per model) and launches the predicted next linear's prefetch
//! graph without waiting for it: on the connection's own thread by default (it has nothing to do until
//! the next request, and no other core is disturbed while the reply is still leaving), or handed to a
//! helper thread ([`Prefetcher::set_threaded`]). The reply is never delayed by the launch. Nothing a trip
//! computes changes: a prefetch reads public weights and writes only its own scratch buffer; the trip
//! graphs, their buffers and their stream are untouched, so replies are the same bytes. What is
//! predicted and prefetched depends only on public header fields the provider sees anyway (tenant,
//! model, linear index).
//!
//! A prefetch is skipped while its device is busy (the device lock is held: another trip or a
//! Python-path call is running, so the GPU is not idle) and when a newer request is already queued.
//! A wrong prediction (interleaved sessions of one tenant) costs one useless read of at most the
//! configured megabytes.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::exec::DeviceLock;
use crate::sync::{MutexExt, RwLockExt};

/// Launches a registered prefetch (the CUDA driver in production; a recorder in tests).
pub trait Launch: Send + Sync {
    /// Start `spec` without waiting for it.
    fn launch(&self, spec: &PrefetchSpec) -> Result<(), String>;
    /// Wait until everything launched for `spec` has finished (before its graph is forgotten).
    fn wait(&self, spec: &PrefetchSpec);
    /// True while something launched for `spec` is still running (statistics only).
    fn running(&self, _spec: &PrefetchSpec) -> bool {
        false
    }
}

/// One registered prefetch graph. The pointers belong to torch objects the Python side keeps alive
/// until [`Prefetcher::clear`] returns.
#[derive(Clone, Debug)]
pub struct PrefetchSpec {
    /// CUDA device ordinal.
    pub device: i32,
    /// `cudaGraphExec_t`.
    pub exec: usize,
    /// The prefetch stream (never the trip stream).
    pub stream: usize,
}

#[derive(Default)]
struct Predictor {
    /// `(tenant hash, model) -> the linear of that tenant's last trip`
    last: HashMap<(u64, u32), u32>,
    /// `(model, linear) -> the linear observed after it`
    succ: HashMap<(u32, u32), u32>,
}

/// Counters (monotonic).
#[derive(Default)]
pub struct PrefetchStats {
    /// Prefetch graphs launched.
    pub launched: AtomicU64,
    /// Requests dropped because the device was busy.
    pub skipped_busy: AtomicU64,
    /// Requests dropped because a newer one was queued behind them.
    pub skipped_stale: AtomicU64,
    /// Trips whose linear was the one predicted after the tenant's previous trip.
    pub predicted: AtomicU64,
    /// Trips seen.
    pub trips: AtomicU64,
    /// Trips that started while the last prefetch was still running on the device.
    pub overlapped: AtomicU64,
    /// Nanoseconds from a request for a prefetch to its launch call returning (summed over launches).
    pub launch_ns: AtomicU64,
}

struct Shared {
    graphs: RwLock<HashMap<(u32, u32), (PrefetchSpec, Arc<DeviceLock>)>>,
    stats: PrefetchStats,
    /// The prefetch launched last (for the overlap statistic).
    last: Mutex<Option<PrefetchSpec>>,
}

/// See the module docs.
pub struct Prefetcher {
    shared: Arc<Shared>,
    pred: Mutex<Predictor>,
    tx: Mutex<Option<Sender<(u32, u32, Instant)>>>,
    launcher: Mutex<Option<Arc<dyn Launch>>>,
    threaded: AtomicBool,
}

impl Default for Prefetcher {
    fn default() -> Self {
        Prefetcher {
            shared: Arc::new(Shared {
                graphs: RwLock::new(HashMap::new()),
                stats: PrefetchStats::default(),
                last: Mutex::new(None),
            }),
            pred: Mutex::new(Predictor::default()),
            tx: Mutex::new(None),
            launcher: Mutex::new(None),
            threaded: AtomicBool::new(false),
        }
    }
}

fn tenant_hash(tenant: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tenant.hash(&mut h);
    h.finish()
}

/// Launch the prefetch of `(model, linear)` unless its device is busy; `asked`: when it was requested.
fn launch_one(shared: &Shared, launcher: &dyn Launch, model: u32, linear: u32, asked: Instant) {
    let graphs = shared.graphs.pread();
    let Some((spec, lock)) = graphs.get(&(model, linear)) else { return };
    if lock.locked() {
        shared.stats.skipped_busy.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if launcher.launch(spec).is_ok() {
        shared.stats.launched.fetch_add(1, Ordering::Relaxed);
        shared.stats.launch_ns.fetch_add(asked.elapsed().as_nanos() as u64, Ordering::Relaxed);
        *shared.last.plock() = Some(spec.clone());
    }
}

fn worker(shared: Arc<Shared>, launcher: Arc<dyn Launch>, rx: Receiver<(u32, u32, Instant)>) {
    while let Ok(mut req) = rx.recv() {
        // only the newest request matters: older ones were for trips that have come and gone
        while let Ok(newer) = rx.try_recv() {
            shared.stats.skipped_stale.fetch_add(1, Ordering::Relaxed);
            req = newer;
        }
        launch_one(&shared, launcher.as_ref(), req.0, req.1, req.2);
    }
}

impl Prefetcher {
    /// Register the prefetch graph of `(model, linear)`; `lock` is its device's lock (a prefetch is
    /// skipped while it is held). The first registration starts the helper thread with `launcher`.
    pub fn register(
        &self,
        model: u32,
        linear: u32,
        spec: PrefetchSpec,
        lock: Arc<DeviceLock>,
        launcher: Arc<dyn Launch>,
    ) -> Result<(), String> {
        if spec.exec == 0 || spec.stream == 0 {
            return Err("null prefetch graph or stream".to_owned());
        }
        let mut tx = self.tx.plock();
        if tx.is_none() {
            let (s, r) = channel();
            let (shared, l) = (self.shared.clone(), launcher.clone());
            std::thread::Builder::new()
                .name("pgw-lane-prefetch".to_owned())
                .spawn(move || worker(shared, l, r))
                .map_err(|e| format!("prefetch thread: {e}"))?;
            *tx = Some(s);
            *self.launcher.plock() = Some(launcher);
        }
        self.shared.graphs.pwrite().insert((model, linear), (spec, lock));
        Ok(())
    }

    /// `true`: prefetches are launched by the helper thread; `false` (default): by the thread that
    /// calls [`Prefetcher::after_trip`].
    pub fn set_threaded(&self, on: bool) {
        self.threaded.store(on, Ordering::Relaxed);
    }

    /// Number of registered prefetch graphs.
    pub fn len(&self) -> usize {
        self.shared.graphs.pread().len()
    }

    /// True if nothing is registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget every prefetch graph; returns after everything launched has finished, so the caller
    /// may free the graphs.
    pub fn clear(&self) {
        let old: Vec<(PrefetchSpec, Arc<DeviceLock>)> = self.shared.graphs.pwrite().drain().map(|(_, v)| v).collect();
        if let Some(l) = self.launcher.plock().as_ref() {
            let mut seen = Vec::new();
            for (spec, _) in &old {
                if !seen.contains(&(spec.device, spec.stream)) {
                    seen.push((spec.device, spec.stream));
                    l.wait(spec);
                }
            }
        }
        *self.pred.plock() = Predictor::default();
        *self.shared.last.plock() = None;
    }

    /// A trip is about to launch: count it if the last prefetch is still running (statistics only; one
    /// stream query).
    pub fn trip_start(&self) {
        if self.tx.plock().is_none() {
            return;
        }
        let last = self.shared.last.plock().clone();
        if let (Some(spec), Some(l)) = (last, self.launcher.plock().as_ref()) {
            if l.running(&spec) {
                self.shared.stats.overlapped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Record that `tenant` called `(model, linear)` and return the linear predicted next (learned:
    /// the one this model's tenants called after `linear` last time), if any.
    pub fn observe(&self, tenant: &str, model: u32, linear: u32) -> Option<u32> {
        let st = &self.shared.stats;
        st.trips.fetch_add(1, Ordering::Relaxed);
        let mut p = self.pred.plock();
        if let Some(prev) = p.last.insert((tenant_hash(tenant), model), linear) {
            if p.succ.insert((model, prev), linear) == Some(linear) {
                st.predicted.fetch_add(1, Ordering::Relaxed);
            }
        }
        p.succ.get(&(model, linear)).copied()
    }

    /// After an OK trip (its reply written): learn, and prefetch the predicted next linear, here or on
    /// the helper thread. Never waits for the device (small locks and one graph launch, or one channel
    /// send).
    pub fn after_trip(&self, tenant: &str, model: u32, linear: u32) {
        let tx = self.tx.plock();
        let Some(tx) = tx.as_ref() else { return }; // nothing registered: no prediction state either
        let Some(next) = self.observe(tenant, model, linear) else { return };
        let asked = Instant::now();
        if self.threaded.load(Ordering::Relaxed) {
            let _ = tx.send((model, next, asked));
            return;
        }
        drop(tx);
        let launcher = self.launcher.plock().clone();
        if let Some(l) = launcher {
            launch_one(&self.shared, l.as_ref(), model, next, asked);
        }
    }

    /// `(launched, skipped_busy, skipped_stale, predicted, trips, overlapped, launch_ns)`.
    pub fn stats(&self) -> (u64, u64, u64, u64, u64, u64, u64) {
        let s = &self.shared.stats;
        (
            s.launched.load(Ordering::Relaxed),
            s.skipped_busy.load(Ordering::Relaxed),
            s.skipped_stale.load(Ordering::Relaxed),
            s.predicted.load(Ordering::Relaxed),
            s.trips.load(Ordering::Relaxed),
            s.overlapped.load(Ordering::Relaxed),
            s.launch_ns.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[derive(Default)]
    struct Rec {
        launched: Mutex<Vec<usize>>,
        waited: Mutex<Vec<usize>>,
    }

    impl Launch for Rec {
        fn launch(&self, spec: &PrefetchSpec) -> Result<(), String> {
            self.launched.plock().push(spec.exec);
            Ok(())
        }
        fn wait(&self, spec: &PrefetchSpec) {
            self.waited.plock().push(spec.stream);
        }
    }

    fn until(f: impl Fn() -> bool) -> bool {
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(5) {
            if f() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        false
    }

    #[test]
    fn learns_the_order_per_tenant_and_model() {
        let p = Prefetcher::default();
        // first pass over linears 0..4: nothing known yet
        for l in 0..4 {
            assert_eq!(p.observe("a", 0, l), None);
        }
        // wrap-around learned at the start of the second pass, then every successor is known
        assert_eq!(p.observe("a", 0, 0), Some(1));
        assert_eq!(p.observe("a", 0, 1), Some(2));
        // another tenant on the same model profits from the learned order and does not disturb "a"
        assert_eq!(p.observe("b", 0, 2), Some(3));
        assert_eq!(p.observe("a", 0, 2), Some(3));
        // another model has its own table
        assert_eq!(p.observe("a", 1, 2), None);
        let (_, _, _, predicted, trips, ..) = p.stats();
        assert_eq!((predicted, trips), (2, 9));
    }

    #[test]
    fn launches_the_predicted_linear_and_skips_a_busy_device() {
        let p = Prefetcher::default();
        let rec = Arc::new(Rec::default());
        let lock = Arc::new(DeviceLock::default());
        p.after_trip("a", 0, 0); // nothing registered: ignored entirely
        assert_eq!(p.stats().4, 0);
        for l in 0..3u32 {
            let spec = PrefetchSpec { device: 0, exec: 100 + l as usize, stream: 7 };
            p.register(0, l, spec, lock.clone(), rec.clone()).unwrap();
        }
        assert!(p.register(0, 9, PrefetchSpec { device: 0, exec: 0, stream: 7 }, lock.clone(), rec.clone()).is_err());
        assert_eq!(p.len(), 3);
        p.set_threaded(true);
        for l in [0, 1, 2, 0] {
            p.after_trip("a", 0, l);
        }
        // after the second "0" the predicted next linear is 1
        assert!(until(|| rec.launched.plock().as_slice() == [101]));
        // busy device: the request is dropped, nothing is launched
        assert!(lock.try_acquire());
        p.after_trip("a", 0, 1);
        assert!(until(|| p.stats().1 == 1));
        lock.release();
        p.after_trip("a", 0, 2);
        assert!(until(|| rec.launched.plock().as_slice() == [101, 100]));
        // clear waits once per stream and forgets graphs and predictions
        p.clear();
        assert_eq!(rec.waited.plock().as_slice(), [7]);
        assert!(p.is_empty());
        p.after_trip("a", 0, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(rec.launched.plock().len(), 2);
    }

    #[test]
    fn launches_on_the_calling_thread_by_default() {
        let p = Prefetcher::default();
        let rec = Arc::new(Rec::default());
        let lock = Arc::new(DeviceLock::default());
        for l in 0..2u32 {
            p.register(0, l, PrefetchSpec { device: 0, exec: 200 + l as usize, stream: 9 }, lock.clone(), rec.clone())
                .unwrap();
        }
        for l in [0, 1, 0] {
            p.after_trip("a", 0, l);
        }
        // launched before after_trip returned: nothing to wait for
        assert_eq!(rec.launched.plock().as_slice(), [201]);
        assert!(lock.try_acquire());
        p.after_trip("a", 0, 1);
        assert_eq!((rec.launched.plock().len(), p.stats().1), (1, 1));
        lock.release();
        p.after_trip("a", 0, 0);
        assert_eq!(rec.launched.plock().as_slice(), [201, 201]);
        assert_eq!(p.stats().0, 2);
    }
}
