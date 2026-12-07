//! Device profiles. Values live in `data/devices.json`; every value there is copied from DEVICES.md
//! (with the source id), and the efficiency factors are set by calibration (`calib.rs`, REPORT.md).
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unit {
    /// fraction of peak DRAM bandwidth reached by bandwidth-bound matvec on this unit (calibrated)
    pub bw_eff: f64,
    /// fixed time per transformer layer per forward pass (launch / sync / routing round trip), µs (calibrated)
    pub layer_overhead_us: f64,
    /// extra time per MoE layer (gather, routing, many small matmuls), µs (calibrated)
    pub moe_overhead_us: f64,
    /// effective dense-matmul throughput for prefill / multi-token verify, TFLOPS (calibrated)
    pub tflops_eff: f64,
    /// attention efficiency vs. pure bandwidth at depth (KV reads are scattered / less efficient), multiplies bw_eff
    pub attn_eff: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Flash {
    /// peak large-read bandwidth (sequential 1 MB QD8), GB/s
    pub peak_gbps: f64,
    /// device busy time per request beyond bytes/peak (amortised at queue depth), µs.
    /// Fitted so that 4 KB random at depth and 512 KB random reads match the measured numbers.
    pub op_overhead_us: f64,
    /// queue-depth-1 latency (first byte) of one read, µs
    pub qd1_lat_us: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Device {
    pub name: String,
    pub ram_total_gb: f64,
    /// what one process can keep resident without being killed (Android lmkd) / what Metal can wire (macOS)
    pub ram_usable_gb: f64,
    /// runtime / workspace / staging / code not counted in any model category, GB
    pub runtime_gb: f64,
    pub mem_bw_gbps: f64,
    pub flash: Flash,
    /// unit used for decode ("gpu" | "npu" | "cpu")
    pub decode_unit: String,
    pub prefill_unit: String,
    pub gpu: Option<Unit>,
    pub npu: Option<Unit>,
    pub cpu: Option<Unit>,
    /// sustained/burst factor for compute & bandwidth efficiency after thermal saturation
    pub sustained_factor: f64,
    /// sustained factor for flash bandwidth
    pub sustained_flash_factor: f64,
    pub ctx_target: usize,
    pub sources: Vec<String>,
}

impl Device {
    pub fn unit(&self, n: &str) -> &Unit {
        match n {
            "gpu" => self.gpu.as_ref(),
            "npu" => self.npu.as_ref(),
            _ => self.cpu.as_ref(),
        }
        .or(self.gpu.as_ref())
        .or(self.cpu.as_ref())
        .expect("device has no unit")
    }
    pub fn decode(&self) -> &Unit {
        self.unit(&self.decode_unit)
    }
    pub fn prefill(&self) -> &Unit {
        self.unit(&self.prefill_unit)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceDb {
    pub devices: Vec<Device>,
}

impl DeviceDb {
    pub fn load(path: &str) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        Ok(serde_json::from_str(&s).with_context(|| format!("parse {path}"))?)
    }
    pub fn get(&self, name: &str) -> Result<Device> {
        self.devices.iter().find(|d| d.name == name).cloned().with_context(|| format!("no device {name}"))
    }
}
