//! Core topology + thread pinning.
//!
//! Snapdragon 8 Elite Gen 5 (SM8850): 8 Oryon v3 cores in two clusters, 2 "prime" (~4.6 GHz) + 6 "performance"
//! (~3.6 GHz); no little cores. Discovered at runtime from cpufreq (`cpuinfo_max_freq`) / `cpu_capacity` so the
//! same binary works on other SoCs. Policy used by the engine:
//!   * compute threads (CPU expert-miss matmuls, router, sampling): prime cores first, then performance cores
//!   * IO threads (expert/Engram reads): the last performance cores (they mostly sleep in the kernel)
//!   * the GPU/NPU driver threads are left to the OS.
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub struct Topology {
    /// clusters sorted fastest first: (max_freq_khz, cpu ids)
    pub clusters: Vec<(u64, Vec<usize>)>,
}

impl Topology {
    pub fn detect() -> Topology {
        Self::from_sysfs("/sys/devices/system/cpu").unwrap_or_else(|| {
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            Topology { clusters: vec![(0, (0..n).collect())] }
        })
    }

    /// Parse a sysfs-like tree (also used by tests with a fake tree).
    pub fn from_sysfs(root: &str) -> Option<Topology> {
        let mut by_freq: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        let rd = std::fs::read_dir(root).ok()?;
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(id) = name.strip_prefix("cpu").and_then(|s| s.parse::<usize>().ok()) else { continue };
            let f = std::fs::read_to_string(e.path().join("cpufreq/cpuinfo_max_freq"))
                .or_else(|_| std::fs::read_to_string(e.path().join("cpu_capacity")))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0);
            by_freq.entry(f).or_default().push(id);
        }
        if by_freq.is_empty() {
            return None;
        }
        let mut clusters: Vec<(u64, Vec<usize>)> = by_freq.into_iter().rev().collect();
        for c in &mut clusters {
            c.1.sort();
        }
        Some(Topology { clusters })
    }

    pub fn prime(&self) -> Vec<usize> {
        self.clusters.first().map(|c| c.1.clone()).unwrap_or_default()
    }
    pub fn performance(&self) -> Vec<usize> {
        self.clusters.iter().skip(1).flat_map(|c| c.1.clone()).collect()
    }
    /// (compute cpus, io cpus) for `n_compute` compute threads and `n_io` IO threads.
    pub fn plan(&self, n_compute: usize, n_io: usize) -> (Vec<usize>, Vec<usize>) {
        let mut order = self.prime();
        order.extend(self.performance());
        let n = order.len();
        let io: Vec<usize> = order.iter().rev().take(n_io.min(n.saturating_sub(1))).cloned().collect();
        let compute: Vec<usize> = order.iter().filter(|c| !io.contains(c)).take(n_compute).cloned().collect();
        (compute, io)
    }
    pub fn describe(&self) -> String {
        self.clusters.iter().map(|(f, c)| format!("{:.2}GHz x{} {:?}", *f as f64 / 1e6, c.len(), c)).collect::<Vec<_>>().join(" | ")
    }
}

/// Pin the calling thread to `cpus` (sched_setaffinity on Linux/Android; no-op elsewhere).
pub fn pin_current_thread(cpus: &[usize]) -> Result<(), String> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(format!("sched_setaffinity: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = cpus;
        Ok(())
    }
}

/// CPUs the calling thread may run on (Linux/Android).
pub fn current_affinity() -> Vec<usize> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            return (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect();
        }
        vec![]
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        vec![]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sm8850_like_tree() {
        let d = std::env::temp_dir().join(format!("mob_fake_cpu_{}", std::process::id()));
        for c in 0..8 {
            let p = d.join(format!("cpu{c}/cpufreq"));
            std::fs::create_dir_all(&p).unwrap();
            let f = if c >= 6 { 4_608_000 } else { 3_628_800 };
            std::fs::write(p.join("cpuinfo_max_freq"), format!("{f}\n")).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap(); // non-cpu entry is ignored
        let t = Topology::from_sysfs(d.to_str().unwrap()).unwrap();
        assert_eq!(t.prime(), vec![6, 7]);
        assert_eq!(t.performance(), vec![0, 1, 2, 3, 4, 5]);
        let (comp, io) = t.plan(6, 2);
        assert_eq!(comp, vec![6, 7, 0, 1, 2, 3]);
        assert_eq!(io, vec![5, 4]);
        std::fs::remove_dir_all(&d).ok();
    }
}
