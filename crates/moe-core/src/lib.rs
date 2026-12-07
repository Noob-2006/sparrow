//! moe-core (M1): model core of the Qwen4-35B-A3B (qwen4_moe) inference engine.
//!
//! * [`st::SafeTensorsDir`] — mmap safetensors `WeightSource`
//! * [`experts::CheckpointExpertStore`] — FP8 `ExpertStore` over the checkpoint
//! * [`tokenizer::QwenTokenizer`] — HF `tokenizers` + Qwen4 chat encoding
//! * CUDA kernels in `cuda/` (wrapped by [`gpu`])
//! * [`moe::CudaExpertKernels`] (`GpuExpertKernels`), [`moe::NaiveMoeLayer`] (`MoeLayer`)
//! * [`attention::DenseAttentionBaseline`] (`FullAttention`)
//! * [`ngram`] — n-gram hashing + naive mmap `NgramStore`
//! * [`model::Qwen4Model`] — `CausalLm` (incl. truncate/rollback and MTP draft)
pub mod attention;
pub mod dnchunk;
pub mod experts;
pub mod ffi;
pub mod fp8;
pub mod gpu;
pub mod graph;
pub mod model;
pub mod moe;
pub mod ngram;
pub mod st;
pub mod tokenizer;

pub use attention::DenseAttentionBaseline;
pub use experts::CheckpointExpertStore;
pub use gpu::DenseFormat;
pub use model::{BatchItem, BatchOut, BatchOutMode, MAX_BATCH_ROWS, ModelOptions, Qwen4Model};
pub use moe::{CudaExpertKernels, NaiveMoeLayer};
pub use ngram::{MmapNgramStore, NgramHasher};
pub use st::SafeTensorsDir;
pub use tokenizer::{ChatMessage, QwenTokenizer};
