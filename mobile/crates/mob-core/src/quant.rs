//! Quant types shared by all backends (defined in mob-gguf, re-exported here as the spec's `mob_core::quant`).
pub use mob_gguf::qtype::{QTensorView, QType};
pub use mob_gguf::quants::{
    dequant_block, dequant_row, quantize_row_q8_0, quantize_row_q8k, vec_dot_scalar, BlockQ8K, BlockQ8_0, Isa, QAct,
};
