//! Flash device queue: one aggregate server. A request of b bytes occupies the device for
//! `op_overhead + b / peak` (op_overhead amortises command handling at queue depth), and its data is
//! available `qd1_lat` after it starts plus the transfer time. Demand reads pre-empt queued (not yet started)
//! prefetch reads; started reads are not interrupted.
use crate::device::Flash;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Demand,
    Prefetch,
}

#[derive(Clone, Debug)]
struct Item {
    start: f64,
    end: f64,
    avail: f64,
    tag: u64,
}

pub struct FlashQueue {
    pub peak_bps: f64,
    pub op_s: f64,
    pub lat_s: f64,
    /// started or scheduled prefetch items, ordered by start
    items: Vec<Item>,
    busy_until: f64,
    demand_until: f64,
    pub bytes: u64,
    pub busy_time: f64,
}

impl FlashQueue {
    pub fn new(f: &Flash, factor: f64) -> Self {
        FlashQueue { peak_bps: f.peak_gbps * 1e9 * factor, op_s: f.op_overhead_us * 1e-6, lat_s: f.qd1_lat_us * 1e-6, items: vec![], busy_until: 0.0, demand_until: 0.0, bytes: 0, busy_time: 0.0 }
    }
    fn service(&self, bytes: u64) -> f64 {
        self.op_s + bytes as f64 / self.peak_bps
    }
    /// effective bandwidth for back-to-back requests of this size (for reports)
    pub fn eff_gbps(&self, bytes: u64) -> f64 {
        bytes as f64 / self.service(bytes) / 1e9
    }
    fn gc(&mut self, now: f64) {
        self.items.retain(|i| i.avail > now - 0.002);
    }
    /// enqueue a prefetch at time `now`; returns availability time. `tag` identifies it for later lookup.
    pub fn prefetch(&mut self, now: f64, bytes: u64, tag: u64) -> f64 {
        self.gc(now);
        let start = now.max(self.busy_until);
        let svc = self.service(bytes);
        let end = start + svc;
        let avail = start + self.lat_s + bytes as f64 / self.peak_bps;
        self.busy_until = end;
        self.items.push(Item { start, end, avail: avail.max(end), tag });
        self.bytes += bytes;
        self.busy_time += svc;
        avail.max(end)
    }
    /// demand read at `now`: starts after the in-service item; pushes back unstarted prefetches.
    pub fn demand(&mut self, now: f64, bytes: u64) -> f64 {
        let svc = self.service(bytes);
        // demands are served in order; the prefetch item in service at that time is not interrupted
        let mut start = now.max(self.demand_until);
        for it in &self.items {
            if it.start < start && it.end > start {
                start = start.max(it.end);
            }
        }
        let end = start + svc;
        for it in self.items.iter_mut() {
            if it.start >= start {
                it.start += svc;
                it.end += svc;
                it.avail += svc;
            }
        }
        self.busy_until = if self.busy_until > start { self.busy_until + svc } else { end };
        self.demand_until = end;
        self.bytes += bytes;
        self.busy_time += svc;
        (start + self.lat_s + bytes as f64 / self.peak_bps).max(end)
    }
    /// current availability time of a prefetch (it may have been pushed back by demands)
    pub fn avail_of(&self, tag: u64) -> Option<f64> {
        self.items.iter().rev().find(|i| i.tag == tag).map(|i| i.avail)
    }
    pub fn busy_until(&self) -> f64 {
        self.busy_until
    }
}
