//! mob-android (agent MB): Snapdragon 8 Elite Gen 5 support for the mobile engine.
//!
//! * [`cl`] — Adreno OpenCL backend implementing `mob_core::Backend` (IQ3_S/IQ3_XXS/IQ4_XS/IQ4_NL/Q4_K/Q5_K/Q6_K/
//!   Q8_0/F16/BF16/F32 matvec + MoE expert batches + the graph's elementwise/attention/DeltaNet ops).
//! * [`qnn`] — Hexagon HTP backend via the QNN API (runtime-loaded; w8a16 / w4a16 repacks for dense work, prefill).
//! * [`io`] — UFS-friendly expert/Engram reads (O_DIRECT, fadvise, io_uring probe, pread thread pool).
//! * [`affinity`] — Oryon prime/performance core discovery and thread pinning.
//! * [`sched`] — heterogeneous placement: GPU/NPU for dense work, CPU big cores for routed-expert misses.
pub mod affinity;
pub mod cl;
pub mod io;
pub mod qnn;
pub mod repack;
pub mod sched;
pub mod tables;
pub mod testdata;
