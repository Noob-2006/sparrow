//! Resident-memory accounting by category ("flash is home, RAM holds only what is needed now").
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MemCat {
    /// dense/attention/shared-expert/router/hc weights resident (or currently paged in)
    Dense,
    /// routed-expert RAM cache
    Experts,
    /// engram (n-gram table) row cache
    Engram,
    /// QSA KV hot tier + indexer keys
    Kv,
    /// DeltaNet/conv recurrent state
    State,
    /// embedding/lm_head
    Embed,
    /// activations, staging buffers, misc
    Work,
}
pub const ALL_CATS: [MemCat; 7] =
    [MemCat::Dense, MemCat::Experts, MemCat::Engram, MemCat::Kv, MemCat::State, MemCat::Embed, MemCat::Work];

pub struct MemAccount {
    cur: [AtomicI64; 7],
    peak: [AtomicI64; 7],
    total_peak: AtomicU64,
}

impl Default for MemAccount {
    fn default() -> Self {
        MemAccount {
            cur: std::array::from_fn(|_| AtomicI64::new(0)),
            peak: std::array::from_fn(|_| AtomicI64::new(0)),
            total_peak: AtomicU64::new(0),
        }
    }
}

impl MemAccount {
    fn idx(c: MemCat) -> usize {
        ALL_CATS.iter().position(|&x| x == c).unwrap()
    }
    pub fn add(&self, c: MemCat, bytes: i64) {
        let i = Self::idx(c);
        let v = self.cur[i].fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak[i].fetch_max(v, Ordering::Relaxed);
        let tot: i64 = self.cur.iter().map(|a| a.load(Ordering::Relaxed)).sum();
        self.total_peak.fetch_max(tot.max(0) as u64, Ordering::Relaxed);
    }
    pub fn get(&self, c: MemCat) -> i64 {
        self.cur[Self::idx(c)].load(Ordering::Relaxed)
    }
    pub fn peak(&self, c: MemCat) -> i64 {
        self.peak[Self::idx(c)].load(Ordering::Relaxed)
    }
    pub fn total(&self) -> i64 {
        self.cur.iter().map(|a| a.load(Ordering::Relaxed)).sum()
    }
    pub fn total_peak(&self) -> u64 {
        self.total_peak.load(Ordering::Relaxed)
    }
    pub fn report(&self) -> String {
        let mut s = String::new();
        for c in ALL_CATS {
            s += &format!("{:?}={:.1}MB(peak {:.1}) ", c, self.get(c) as f64 / 1e6, self.peak(c) as f64 / 1e6);
        }
        s += &format!("total={:.1}MB peak={:.1}MB", self.total() as f64 / 1e6, self.total_peak() as f64 / 1e6);
        s
    }
}

/// Process peak / current resident set size in bytes (OS view, includes page-cache-mapped file pages).
pub fn process_rss() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Pmc {
            cb: u32,
            page_fault_count: u32,
            peak_ws: usize,
            ws: usize,
            qpp: usize,
            qp: usize,
            qnpp: usize,
            qnp: usize,
            pagefile: usize,
            peak_pagefile: usize,
        }
        #[link(name = "psapi")]
        unsafe extern "system" {
            fn GetProcessMemoryInfo(h: isize, pmc: *mut Pmc, cb: u32) -> i32;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
        }
        let mut p = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
        unsafe {
            if GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) != 0 {
                return (p.ws as u64, p.peak_ws as u64);
            }
        }
        (0, 0)
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let get = |k: &str| {
            s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 1024
        };
        (get("VmRSS:"), get("VmHWM:"))
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
    {
        (0, 0)
    }
}
