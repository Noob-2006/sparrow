//! Flash access emulation: positioned reads with an optional device throttle (bandwidth + per-request latency).
//!
//! Throttle model: one shared bandwidth "pipe" (requests are serialized on bandwidth, as on a single UFS/NVMe
//! link) plus a fixed per-request latency that overlaps with other requests (queue depth > 1).
//! A request of `b` bytes issued at `now` completes at `max(now, pipe_free) + b/bw + lat`; the read returns no
//! earlier than that (and no earlier than the real read finishes).
use parking_lot::Mutex;
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Default)]
pub struct Throttle {
    /// bytes per second; 0 = unlimited
    pub bw_bytes_per_s: f64,
    /// per-request latency in seconds
    pub lat_s: f64,
}

impl Throttle {
    pub fn none() -> Self {
        Throttle::default()
    }
    pub fn is_active(&self) -> bool {
        self.bw_bytes_per_s > 0.0 || self.lat_s > 0.0
    }
}

#[derive(Default)]
pub struct FlashStats {
    pub reads: AtomicU64,
    pub bytes: AtomicU64,
    /// total wall time callers spent inside reads (ns)
    pub wait_ns: AtomicU64,
}

pub struct Flash {
    pub throttle: Throttle,
    pipe_free: Mutex<Option<Instant>>,
    pub stats: FlashStats,
}

impl Flash {
    pub fn new(throttle: Throttle) -> Flash {
        Flash { throttle, pipe_free: Mutex::new(None), stats: FlashStats::default() }
    }

    pub fn read_at(&self, f: &File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
        let t0 = Instant::now();
        let deadline = if self.throttle.is_active() {
            let xfer = if self.throttle.bw_bytes_per_s > 0.0 { buf.len() as f64 / self.throttle.bw_bytes_per_s } else { 0.0 };
            let mut pf = self.pipe_free.lock();
            let start = match *pf {
                Some(p) if p > t0 => p,
                _ => t0,
            };
            let done_xfer = start + Duration::from_secs_f64(xfer);
            *pf = Some(done_xfer);
            Some(done_xfer + Duration::from_secs_f64(self.throttle.lat_s))
        } else {
            None
        };
        mob_gguf::gguf::read_exact_at(f, off, buf)?;
        if let Some(d) = deadline {
            wait_until(d);
        }
        self.stats.reads.fetch_add(1, Ordering::Relaxed);
        self.stats.bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.stats.wait_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// Sleep until `t` (coarse sleep, then yield-spin for the last ~1.5 ms; Windows sleep granularity is ~1 ms+).
pub fn wait_until(t: Instant) {
    loop {
        let now = Instant::now();
        if now >= t {
            return;
        }
        let left = t - now;
        if left > Duration::from_micros(2000) {
            std::thread::sleep(left - Duration::from_micros(1500));
        } else {
            std::thread::yield_now();
        }
    }
}
