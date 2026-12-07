//! Backend-owned weight copies (coordinator decision, MB round 2): a backend that repacks or copies a weight
//! into its own memory (e.g. MB's SOA layout of the dense weights) reports the ids through
//! [`crate::backend::Backend::owned_weights`]. [`Model::release_backend_copies`] then drops the mmap pages of
//! those weights ("flash is home": the file stays the only other copy) and the model stops counting them twice.
//!
//! Release = madvise(MADV_DONTNEED) on Linux/Android/macOS, VirtualUnlock on Windows (on unlocked pages it
//! removes them from the working set). Only whole pages inside each tensor are released. The host path does
//! not read an owned weight while the backend serves it; if it ever does (a CPU fallback after `Unsupported`,
//! or `--resident` off with host-side prefetch prediction reading a router), the page faults back in from
//! the file: still correct, just costs RAM again. `RunStats::owned_bytes` reports the released total.
use crate::backend::{WeightData, WeightRef};
use crate::model::{Hc, Model};
use std::collections::HashSet;

impl Model {
    /// Every WeightRef of the model except the routed experts and the row-gathered embedding tables.
    pub fn dense_weights(&self) -> Vec<&WeightRef> {
        let mut v: Vec<&WeightRef> = vec![&self.output];
        fn push_hc<'a>(v: &mut Vec<&'a WeightRef>, h: &'a Hc) {
            v.push(&h.down);
            v.push(&h.up);
        }
        push_hc(&mut v, &self.out_hc);
        for l in &self.layers {
            push_hc(&mut v, &l.hc_attn);
            push_hc(&mut v, &l.hc_ffn);
            if let Some(d) = &l.dn {
                v.extend([&d.qkvz, &d.ba, &d.out]);
            }
            if let Some(a) = &l.attn {
                v.extend([&a.q, &a.k, &a.v, &a.o, &a.iq, &a.ik]);
            }
            v.extend([&l.moe.router, &l.moe.sh_gate, &l.moe.sh_up, &l.moe.sh_down]);
            if let Some(p) = &l.ple {
                v.extend([&p.key, &p.value]);
            }
        }
        if let Some(m) = &self.mtp {
            v.push(&m.eh);
            push_hc(&mut v, &m.head);
        }
        if let Some(d) = &self.draft_out {
            v.push(d);
        }
        v
    }

    /// Ask the backend which weights it now owns a copy of and release their mmap pages (idempotent; new ids
    /// only). Called by `set_backend` and after every forward (a backend may repack lazily on first use).
    /// Returns (newly released weights, bytes).
    pub fn release_backend_copies(&self) -> (usize, u64) {
        let Some(b) = &self.backend else { return (0, 0) };
        let owned: HashSet<u64> = b.lock().be.owned_weights().into_iter().collect();
        if owned.is_empty() {
            return (0, 0);
        }
        let mut done = self.released.lock();
        let (mut n, mut bytes) = (0usize, 0u64);
        for w in self.dense_weights() {
            if !owned.contains(&w.id) || done.contains(&w.id) {
                continue;
            }
            if let WeightData::Host(h) = &w.data {
                let s = h.bytes();
                release_pages(s.as_ptr(), s.len());
                n += 1;
                bytes += s.len() as u64;
            }
            done.insert(w.id);
        }
        if n > 0 {
            self.stats.lock().owned_bytes += bytes;
        }
        (n, bytes)
    }
}

/// Drop the resident pages of a read-only file mapping range (whole pages inside [p, p+len) only).
pub fn release_pages(p: *const u8, len: usize) {
    let page = page_size();
    let a = (p as usize).div_ceil(page) * page;
    let e = (p as usize + len) / page * page;
    if e <= a {
        return;
    }
    #[cfg(unix)]
    unsafe {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_DONTNEED: i32 = 4; // same value on Linux, Android, macOS/iOS
        madvise(a as *mut _, e - a, MADV_DONTNEED);
    }
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualUnlock(addr: *mut core::ffi::c_void, size: usize) -> i32;
        }
        // returns 0 (ERROR_NOT_LOCKED) for unlocked pages but still trims them from the working set
        VirtualUnlock(a as *mut _, e - a);
    }
}

fn page_size() -> usize {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn getpagesize() -> i32;
        }
        (unsafe { getpagesize() }).max(4096) as usize
    }
    #[cfg(not(unix))]
    {
        4096
    }
}
