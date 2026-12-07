//! mob-core (agent MA): portable Qwen4-35B-A3B engine for the mobile builds.
//!
//! Design rule: **flash is the home of everything; RAM holds only what is needed right now.**
//! Weights are served from the GGUF files (mmap or positioned reads), experts stream into a bounded LFU+decay
//! cache driven by router/MTP prefetch, Engram rows are read per token with a small cache, cold KV spills to a
//! flash file. [`mem::MemAccount`] tracks resident bytes per category.
//!
//! * [`quant`] — QType / QTensorView (from mob-gguf)
//! * [`backend`] — the shared [`backend::Backend`] trait and buffer/weight/job types
//! * [`profile`] — [`profile::DeviceProfile`]
//! * [`cpu`] — the reference CPU backend
pub mod backend;
pub mod error;
pub mod mem;
pub mod profile;
pub mod quant;

pub use backend::{Backend, BackendCaps, Buf, ExpertJob, MemKind, Op, WeightRef};
pub use error::{MobError, Result};
pub use profile::DeviceProfile;
pub use quant::{QTensorView, QType};
pub mod cli;
pub mod resident;
pub mod release;
pub mod config;
pub mod cpu;
pub mod engram;
pub mod flash;
pub mod generate;
pub mod kv;
pub mod model;
pub mod store;
pub mod tokenizer;
pub mod trace;
