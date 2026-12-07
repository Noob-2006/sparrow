//! Device profiles (numbers are owned by MD / DEVICES.md; these are defaults for emulation only).
use crate::quant::QType;

#[derive(Clone, Debug)]
pub struct DeviceProfile {
    pub name: String,
    /// bytes of RAM the engine may use (weights resident + expert cache + KV hot + engram cache + workspace)
    pub ram_budget: u64,
    /// sustained random-read bandwidth of flash for ~1-3 MB reads, GB/s (1e9 B/s)
    pub flash_read_gbps: f64,
    /// per-request flash latency (queue depth 1), microseconds
    pub flash_iops_lat_us: f64,
    /// achievable DRAM bandwidth, GB/s
    pub mem_bw_gbps: f64,
    /// threads the engine should use on the CPU
    pub cpu_threads: usize,
    /// per-qtype CPU matvec throughput, GB/s of weight bytes (empty = unknown)
    pub cpu_gbps: Vec<(QType, f64)>,
    pub gpu_gbps: Vec<(QType, f64)>,
    pub npu_gbps: Vec<(QType, f64)>,
    pub unified_memory: bool,
    pub ctx_target: usize,
}

const GB: u64 = 1_000_000_000;

impl DeviceProfile {
    /// Galaxy S26 Ultra: ~8 GB usable by one app (12 GB SKU), UFS 4.x. Placeholder numbers, see DEVICES.md (MD).
    pub fn s26u() -> Self {
        DeviceProfile {
            name: "s26u".into(),
            ram_budget: 8 * GB,
            flash_read_gbps: 3.0,
            flash_iops_lat_us: 80.0,
            mem_bw_gbps: 70.0,
            cpu_threads: 8,
            cpu_gbps: vec![],
            gpu_gbps: vec![],
            npu_gbps: vec![],
            unified_memory: true,
            ctx_target: 131072,
        }
    }
    /// MacBook Air M5 16 GB: ~12 GB usable, Apple SSD. Placeholder numbers, see DEVICES.md (MD).
    pub fn mba_m5() -> Self {
        DeviceProfile {
            name: "mba".into(),
            ram_budget: 12 * GB,
            flash_read_gbps: 5.0,
            flash_iops_lat_us: 60.0,
            mem_bw_gbps: 120.0,
            cpu_threads: 10,
            cpu_gbps: vec![],
            gpu_gbps: vec![],
            npu_gbps: vec![],
            unified_memory: true,
            ctx_target: 262144,
        }
    }
    /// This PC, unconstrained.
    pub fn host() -> Self {
        DeviceProfile {
            name: "host".into(),
            ram_budget: u64::MAX,
            flash_read_gbps: 0.0,
            flash_iops_lat_us: 0.0,
            mem_bw_gbps: 60.0,
            cpu_threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8),
            cpu_gbps: vec![],
            gpu_gbps: vec![],
            npu_gbps: vec![],
            unified_memory: false,
            ctx_target: 32768,
        }
    }
    pub fn by_name(n: &str) -> Option<Self> {
        match n {
            "s26u" | "s26" => Some(Self::s26u()),
            "mba" | "mba_m5" | "m5" => Some(Self::mba_m5()),
            "host" | "pc" => Some(Self::host()),
            _ => None,
        }
    }
}
