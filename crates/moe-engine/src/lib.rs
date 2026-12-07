//! moe-engine: integration of the milestone crates into one engine for Qwen4-35B-A3B-FP8.
//!
//! * [`store`]: pinned FP8 expert store (one copy of all experts in page-locked RAM) + packer.
//! * [`assemble`]: builds `Qwen4Model` from M5 SparseAttention, M2 HybridMoeLayer (M3 cache, M2 CPU
//!   backend, M1 GPU kernels), M3 predictors and M4 EngramStore, with every part switchable.
//! * [`adapters`]: shared cache handle, predictive MoE wrapper (observe/predict/prefetch, trace), probes.
//! * [`engine`]: `MoeEngine` = model + handles, implements `CausalLm` + `moe_serve::SpecLm`.
pub mod adapters;
pub mod batchbench;
pub mod devmoe;
pub mod engine;
pub mod fastmoe;
pub mod prefillmoe;
pub mod report;
pub mod spec;
pub mod store;

pub fn fast_dir() -> String {
    std::env::var("MOE_FAST_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../fast").into())
}
pub fn default_expert_pack() -> String {
    format!(r"{}\experts_fp8.bin", fast_dir())
}
pub fn default_engram() -> String {
    format!(r"{}\ngram.engram", fast_dir())
}
