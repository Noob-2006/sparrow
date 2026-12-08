//! moe-serve (M6): MTP speculative decoding, sampler, CUDA-graph helper, request scheduler,
//! OpenAI-compatible HTTP server and CLI chat. Consumes only `moe_api::CausalLm`.
//!
//! Integration entry point (M0): wrap the real model as `SpecLm` (`impl SpecLm for M {}` or
//! `PlainLm(m)`), load the tokenizer with `HfCodec::from_model_dir`, then
//! `EngineHandle::start(...)` + `server::serve(...)` — see `setup::serve_blocking`.
pub mod chat_template;
pub mod engine;
pub mod graph;
pub mod metrics;
pub mod mock;
pub mod output;
pub mod sampler;
pub mod server;
pub mod setup;
pub mod spec;
pub mod tokenizer;
pub mod vision;

pub use engine::{EngineConfig, EngineHandle, FinishReason, GenEvent, GenRequest};
pub use sampler::{GenerationConfig, Sampler, SamplingParams};
pub use spec::{ConfGate, Generation, PlainLm, SpecConfig, SpecLm};
pub use tokenizer::{ByteCodec, HfCodec, TextCodec};
