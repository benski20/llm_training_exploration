//! What a per-connection thread would cost a striped trip: the time to hand a part to a parked thread and get
//! its answer back, against handing it to a thread that spins. Compare with the bytes a part saves.
//!
//!     rustc -O wake_bench.rs -o wake_bench && ./wake_bench
//!
//! Prints the median and 90th percentile of a ping-pong with (a) a thread parked on a condition variable (what a
//! per-connection worker waiting for its part would be) and (b) a thread polling an atomic (a worker that burns a
//! core per connection).
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

fn pct(v: &mut [u64], p: f64) -> f64 {
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p) as usize] as f64 / 1e3
}

fn main() {
    let n = 20_000;
    // (a) parked worker: request under a mutex + condvar, answer the same way
    let st = Arc::new((Mutex::new((0u64, 0u64)), Condvar::new(), Condvar::new()));
    let s2 = st.clone();
    let worker = std::thread::spawn(move || {
        let (m, req, rep) = &*s2;
        let mut seen = 0;
        loop {
            let mut g = m.lock().unwrap();
            while g.0 == seen {
                g = req.wait(g).unwrap();
            }
            seen = g.0;
            g.1 = seen;
            let stop = seen == u64::MAX;
            drop(g);
            rep.notify_one();
            if stop {
                return;
            }
        }
    });
    let mut lat = Vec::with_capacity(n);
    for i in 1..=n as u64 {
        // the caller works between hand-offs, so the worker really parks (as between two trips)
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(150) {
            std::hint::spin_loop();
        }
        let (m, req, rep) = &*st;
        let t0 = Instant::now();
        m.lock().unwrap().0 = i;
        req.notify_one();
        // the caller spins for the answer (as the lane client spins for a reply)
        loop {
            if m.lock().unwrap().1 == i {
                break;
            }
            std::hint::spin_loop();
        }
        lat.push(t0.elapsed().as_nanos() as u64);
        let _ = rep;
    }
    {
        let (m, req, _) = &*st;
        m.lock().unwrap().0 = u64::MAX;
        req.notify_one();
    }
    worker.join().unwrap();
    println!("parked worker:   median {:.1} us, p90 {:.1} us", pct(&mut lat.clone(), 0.5), pct(&mut lat, 0.9));

    // (b) spinning worker
    let req = Arc::new(AtomicU64::new(0));
    let rep = Arc::new(AtomicU64::new(0));
    let (rq, rp) = (req.clone(), rep.clone());
    let worker = std::thread::spawn(move || {
        let mut seen = 0;
        loop {
            let v = rq.load(Ordering::Acquire);
            if v != seen {
                seen = v;
                rp.store(v, Ordering::Release);
                if v == u64::MAX {
                    return;
                }
            }
            std::hint::spin_loop();
        }
    });
    let mut lat = Vec::with_capacity(n);
    for i in 1..=n as u64 {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(150) {
            std::hint::spin_loop();
        }
        let t0 = Instant::now();
        req.store(i, Ordering::Release);
        while rep.load(Ordering::Acquire) != i {
            std::hint::spin_loop();
        }
        lat.push(t0.elapsed().as_nanos() as u64);
    }
    req.store(u64::MAX, Ordering::Release);
    worker.join().unwrap();
    println!("spinning worker: median {:.2} us, p90 {:.2} us", pct(&mut lat.clone(), 0.5), pct(&mut lat, 0.9));
}
