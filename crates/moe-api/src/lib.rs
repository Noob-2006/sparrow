//! moe-api: the FROZEN contract between all milestones (see SPEC.md).
//!
//! Only the integrator (M0 owner) edits this crate. If you need a change,
//! write it in your crate's NOTES.md under "API change requests" and work
//! around it locally (e.g. an extension trait in your own crate).

pub mod config;
pub mod cuda;
pub mod traits;
pub mod types;

pub use config::{ModelConfig, TextConfig};
pub use cuda::{CudaError, DevPtr, DeviceBuffer, Event, PinnedBuffer, Stream};
pub use traits::*;
pub use types::*;
