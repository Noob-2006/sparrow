//! Statistics snapshots and memory accounting for reports.
use crate::engine::MoeEngine;
use moe_api::ExpertCache;

#[derive(Debug, Clone, Default)]
pub struct Snap {
    pub hits: u64,
    pub misses: u64,
    pub bytes_h2d: u64,
    pub prefetch_issued: u64,
    pub prefetch_useful: u64,
    pub demand_fetches: u64,
    pub gpu_items: u64,
    pub cpu_items: u64,
    pub gpu_experts: u64,
    pub cpu_experts: u64,
    pub fetched: u64,
    pub cpu_wait_s: f64,
    pub d2h_wait_s: f64,
    pub moe_s_small: f64,
    pub moe_s_large: f64,
    pub predict_s: f64,
    pub moe_calls: u64,
    pub attn_s: f64,
    pub attn_calls: u64,
    pub pf_streamed: u64,
    pub pf_pre: u64,
    pub pf_wasted: u64,
    pub pf_resident: u64,
    pub pf_bytes: u64,
    pub dev_calls: u64,
    pub dev_miss_calls: u64,
    pub dev_book_s: f64,
    pub dev_poll_s: f64,
    pub dev_cpu_s: f64,
}

impl Snap {
    pub fn take(e: &MoeEngine) -> Self {
        let mut s = Snap::default();
        if let Some(c) = &e.cache {
            let x = c.ext_stats();
            s.hits = x.base.hits;
            s.misses = x.base.misses;
            s.bytes_h2d = x.base.bytes_h2d;
            s.prefetch_issued = x.base.prefetch_issued;
            s.prefetch_useful = x.base.prefetch_useful;
            s.demand_fetches = x.demand_fetches;
            let _ = c.stats();
        }
        let p = e.moe_probe.lock().clone();
        s.gpu_items = p.hybrid.gpu_items;
        s.cpu_items = p.hybrid.cpu_items;
        s.gpu_experts = p.hybrid.gpu_experts;
        s.cpu_experts = p.hybrid.cpu_experts;
        s.fetched = p.hybrid.fetched;
        s.cpu_wait_s = p.hybrid.cpu_wait_s;
        s.d2h_wait_s = p.hybrid.d2h_wait_s;
        s.moe_s_small = p.moe_s_small;
        s.moe_s_large = p.moe_s_large;
        s.predict_s = p.predict_s;
        s.moe_calls = p.forwards;
        s.pf_streamed = p.prefill.streamed_experts;
        s.pf_pre = p.prefill.prestaged_experts;
        s.pf_wasted = p.prefill.prestage_wasted;
        s.pf_resident = p.prefill.resident_experts;
        s.pf_bytes = p.prefill.streamed_bytes;
        if let Some(d) = &p.dev {
            s.gpu_experts += d.gpu_experts;
            s.cpu_experts += d.cpu_experts;
            s.cpu_items += d.cpu_items;
            s.cpu_wait_s += d.cpu_s;
            s.dev_calls = d.calls;
            s.dev_miss_calls = d.calls_with_misses;
            s.dev_book_s = d.book_s;
            s.dev_poll_s = d.poll_s;
            s.dev_cpu_s = d.cpu_s;
        }
        let a = e.attn_probe.lock();
        s.attn_s = a.seconds;
        s.attn_calls = a.calls;
        s
    }
    pub fn delta(&self, b: &Snap) -> Snap {
        Snap {
            hits: self.hits - b.hits,
            misses: self.misses - b.misses,
            bytes_h2d: self.bytes_h2d - b.bytes_h2d,
            prefetch_issued: self.prefetch_issued - b.prefetch_issued,
            prefetch_useful: self.prefetch_useful - b.prefetch_useful,
            demand_fetches: self.demand_fetches - b.demand_fetches,
            gpu_items: self.gpu_items - b.gpu_items,
            cpu_items: self.cpu_items - b.cpu_items,
            gpu_experts: self.gpu_experts - b.gpu_experts,
            cpu_experts: self.cpu_experts - b.cpu_experts,
            fetched: self.fetched - b.fetched,
            cpu_wait_s: self.cpu_wait_s - b.cpu_wait_s,
            d2h_wait_s: self.d2h_wait_s - b.d2h_wait_s,
            moe_s_small: self.moe_s_small - b.moe_s_small,
            moe_s_large: self.moe_s_large - b.moe_s_large,
            predict_s: self.predict_s - b.predict_s,
            moe_calls: self.moe_calls - b.moe_calls,
            attn_s: self.attn_s - b.attn_s,
            attn_calls: self.attn_calls - b.attn_calls,
            pf_streamed: self.pf_streamed - b.pf_streamed,
            pf_pre: self.pf_pre - b.pf_pre,
            pf_wasted: self.pf_wasted - b.pf_wasted,
            pf_resident: self.pf_resident - b.pf_resident,
            pf_bytes: self.pf_bytes - b.pf_bytes,
            dev_calls: self.dev_calls - b.dev_calls,
            dev_miss_calls: self.dev_miss_calls - b.dev_miss_calls,
            dev_book_s: self.dev_book_s - b.dev_book_s,
            dev_poll_s: self.dev_poll_s - b.dev_poll_s,
            dev_cpu_s: self.dev_cpu_s - b.dev_cpu_s,
        }
    }
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 { 0.0 } else { self.hits as f64 / n as f64 }
    }
    pub fn cpu_share(&self) -> f64 {
        let n = self.gpu_experts + self.cpu_experts;
        if n == 0 { 0.0 } else { self.cpu_experts as f64 / n as f64 }
    }
    pub fn summary(&self, secs: f64, tokens: usize) -> String {
        format!(
            "cache hit {:.1}% ({} hits / {} misses), CPU-miss share {:.1}% of experts ({:.1}% of items), fetched {}, PCIe {:.2} GB/s ({:.1} MB/token; prefetch issued {} useful {}), \
             time/token: moe {:.2} ms (cpu wait {:.2}, predict {:.2}), attn {:.2} ms{}{}",
            100.0 * self.hit_rate(),
            self.hits,
            self.misses,
            100.0 * self.cpu_share(),
            100.0 * self.cpu_items as f64 / (self.cpu_items + self.gpu_items).max(1) as f64,
            self.fetched,
            self.bytes_h2d as f64 / 1e9 / secs.max(1e-9),
            self.bytes_h2d as f64 / 1e6 / tokens.max(1) as f64,
            self.prefetch_issued,
            self.prefetch_useful,
            1e3 * (self.moe_s_small + self.moe_s_large) / tokens.max(1) as f64,
            1e3 * self.cpu_wait_s / tokens.max(1) as f64,
            1e3 * self.predict_s / tokens.max(1) as f64,
            1e3 * self.attn_s / tokens.max(1) as f64,
            if self.dev_calls > 0 {
                format!(
                    "; device dispatch: {} layer calls, {:.1}% with CPU misses; service ms/token: poll {:.2}, cpu {:.2}, bookkeeping {:.2}",
                    self.dev_calls,
                    100.0 * self.dev_miss_calls as f64 / self.dev_calls as f64,
                    1e3 * self.dev_poll_s / tokens.max(1) as f64,
                    1e3 * self.dev_cpu_s / tokens.max(1) as f64,
                    1e3 * self.dev_book_s / tokens.max(1) as f64
                )
            } else {
                String::new()
            },
            if self.pf_streamed + self.pf_resident + self.pf_pre > 0 {
                format!(
                    "; prefill MoE experts: {} resident / {} pre-staged ({} wasted) / {} on demand, {:.2} GB H2D",
                    self.pf_resident,
                    self.pf_pre,
                    self.pf_wasted,
                    self.pf_streamed,
                    self.pf_bytes as f64 / 1e9
                )
            } else {
                String::new()
            },
        )
    }
}

/// (working set, private commit) of this process in bytes.
pub fn process_memory() -> (usize, usize) {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0 {
            return (c.WorkingSetSize, c.PrivateUsage);
        }
    }
    (0, 0)
}

/// (available, total) physical RAM in bytes.
pub fn system_memory() -> (u64, u64) {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut m) != 0 {
            return (m.ullAvailPhys, m.ullTotalPhys);
        }
    }
    (0, 0)
}

pub fn memory_line(e: &MoeEngine) -> String {
    let (free, total) = moe_api::cuda::mem_info().unwrap_or((0, 0));
    let (ws, private) = process_memory();
    let (avail, tot) = system_memory();
    let pinned = e.store.as_ref().map(|s| s.bytes()).unwrap_or(0);
    format!(
        "VRAM used {:.2} / {:.2} GB (device-wide) | process RAM: working set {:.2} GB, private {:.2} GB (pinned experts {:.2} GB) | system RAM available {:.2} / {:.2} GB",
        (total - free) as f64 / 1e9,
        total as f64 / 1e9,
        ws as f64 / 1e9,
        private as f64 / 1e9,
        pinned as f64 / 1e9,
        avail as f64 / 1e9,
        tot as f64 / 1e9
    )
}

/// P-cores (group, mask) in enumeration order (highest EfficiencyClass = performance cores), same order
/// as M2's thread pool uses for its placement.
#[cfg(windows)]
pub fn p_cores() -> Vec<(u16, usize)> {
    use windows_sys::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX};
    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len) };
    let mut buf = vec![0u8; len as usize];
    if unsafe { GetLogicalProcessorInformationEx(RelationProcessorCore, buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, &mut len) } == 0 {
        return Vec::new();
    }
    let mut cores = Vec::new();
    let mut off = 0usize;
    while off < len as usize {
        let e = unsafe { &*(buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) };
        if e.Relationship == RelationProcessorCore {
            let p = unsafe { &e.Anonymous.Processor };
            if p.GroupCount >= 1 {
                let ga = p.GroupMask[0];
                let bit = ga.Mask.trailing_zeros();
                cores.push((p.EfficiencyClass, ga.Group, 1usize << bit));
            }
        }
        off += e.Size as usize;
    }
    let maxc = cores.iter().map(|c| c.0).max().unwrap_or(0);
    cores.into_iter().filter(|c| c.0 == maxc).map(|c| (c.1, c.2)).collect()
}

/// Pin the calling thread to one core (group, mask). Returns false on failure.
#[cfg(windows)]
pub fn pin_current_thread(core: (u16, usize)) -> bool {
    use windows_sys::Win32::System::SystemInformation::GROUP_AFFINITY;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadGroupAffinity};
    let ga = GROUP_AFFINITY { Mask: core.1, Group: core.0, Reserved: [0; 3] };
    unsafe { SetThreadGroupAffinity(GetCurrentThread(), &ga, std::ptr::null_mut()) != 0 }
}
