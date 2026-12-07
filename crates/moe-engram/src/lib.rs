//! moe-engram — M4: the PLE n-gram (Engram-like) embedding table on NVMe.
//!
//! * [`hash`]: exact token-history -> row-id hashing of `Qwen4MoeTextNGramEmbedding` (bit-exact vs Python ref).
//! * [`export`] + bin `engram-export`: checkpoint parts -> one row-addressable file ([`format`]).
//! * [`io`]: Windows unbuffered overlapped reads with an IOCP (queue depth >= 32).
//! * [`cache`]: sharded CLOCK RAM row cache.
//! * [`store::EngramStore`]: the `moe_api::NgramStore` implementation.
//! * [`mock::MemNgramStore`]: in-RAM reference store (tests / consumers' mocks).
pub mod cache;
pub mod export;
pub mod format;
pub mod fp8;
pub mod hash;
pub mod io;
pub mod mock;
pub mod safetensors;
#[cfg(windows)]
pub mod store;
pub mod synth;

pub use hash::NgramHashParams;
#[cfg(windows)]
pub use store::{EngramStore, EngramStoreConfig, StoreStats};
