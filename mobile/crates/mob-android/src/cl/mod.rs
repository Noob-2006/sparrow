//! Adreno OpenCL backend (portable OpenCL 1.2+, Adreno extensions behind fallbacks).
pub mod backend;
pub mod ffi;
pub mod runtime;
pub use backend::{ClBackend, ClStorage, Layout};
