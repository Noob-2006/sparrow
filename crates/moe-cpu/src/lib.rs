//! moe-cpu (milestone M2): CPU routed experts + hybrid GPU/CPU MoE layer.
//!
//! * [`repack`]: offline FP8 -> INT8 repack (per row x 128-col block scales, VNNI tile layout), one file.
//! * [`backend::CpuBackend`]: `CpuExpertBackend` over C++ kernels (AVX-VNNI `vpdpbusd` / AVX2 fallback,
//!   FP8-direct comparison path), persistent thread pool pinned to P-cores (E-cores optional).
//! * [`hybrid::HybridMoeLayer`]: `MoeLayer` splitting work between VRAM-resident experts and the CPU.
//! * [`mock`]: synthetic experts, f32 reference, mocks of `ExpertStore` / `ExpertCache` / `GpuExpertKernels`.
pub mod backend;
pub mod checkpoint;
pub mod ffi;
pub mod fp8;
pub mod hybrid;
pub mod mock;
pub mod repack;

pub use backend::{CpuBackend, CpuBackendConfig, CpuWeights};
pub use ffi::cpu_info;
pub use hybrid::{HybridConfig, HybridMoeLayer, HybridStats, MissPolicy};
pub use repack::{Int8Experts, Int8Layout, RepackError, RepackReport, repack_store_to_file};
