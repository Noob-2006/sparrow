//! moe-vision: the Qwen4-35B-A3B vision tower for moe-engine.
//!
//! * [`preprocess`]: image decoding + HF-exact `Qwen2VLImageProcessor` / `Qwen3VLVideoProcessor`
//!   preprocessing (smart_resize, torchvision uint8 antialiased bicubic, normalize, patchify).
//! * [`rope`]: HF `get_rope_index` (MRoPE t/h/w positions + delta) and the placeholder token layout.
//! * [`gpu`] (feature `gpu`): BF16 ViT + patch merger on CUDA, `QwenVisionEncoder: moe_api::VisionEncoder`.
pub mod config;
pub mod preprocess;
pub mod rope;
pub mod weights;
#[cfg(feature = "gpu")]
pub mod gpu;

pub use config::{ModelVisionInfo, ProcParams, ProcessorConfig, VisionConfig, VisionTokens};
#[cfg(feature = "gpu")]
pub use gpu::{QwenVisionEncoder, VisionTower};
