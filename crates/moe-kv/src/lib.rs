//! moe-kv (M5): tiered KV cache (VRAM hot / pinned RAM warm / NVMe cold, 64-token blocks), Qwen Sparse
//! Attention with the lightning indexer (compressed keys, fused top-k with warm start), partial
//! interleaved MRoPE + YaRN, FP8 KV storage. Implements `moe_api::FullAttention` as `SparseAttention`.
pub mod attn;
pub mod ffi;
pub mod fp8;
pub mod memory;
pub mod mock;
pub mod reference;
pub mod rope;
pub mod tier;
pub mod tq;
pub mod weights;

pub use attn::{KvFormat, KvOptions, KvStats, MemReport, SparseAttention, WarmUpReport};
pub use rope::{RopeParams, Yarn};
