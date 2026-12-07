//! mob-apple (agent MC): Apple backend of the mobile engine for the MacBook Air M5 16 GB target.
//!
//! * [`kernels`] — MSL kernel sources (`msl/*.metal`) + `#[repr(C)]` argument mirrors.
//! * [`backend::MslBackend`] — mob-core `Backend` over the MSL kernels; all dispatch planning is shared.
//! * [`host`] — the MSL compiled as host C++ through `shim/` and run on CPU fibers (Windows/Linux tests).
//! * `metal` (macOS only) — objc2-metal device, zero-copy no-copy buffers over mmap windows, residency sets.
//! * [`mem_plan`] — unified-memory budget per category under the GPU wired limit ("SSD is home" design rule).
//! * [`io`] — SSD expert / Engram reads straight into the cache arena (F_NOCACHE + F_RDADVISE + pread on macOS).
//! * [`arena`] — the expert-cache arena: one page-aligned unified allocation, fixed slots, zero-copy WeightRefs.
//!
//! The MLX path (`mlx/`) and Core ML / ANE path (`coreml/`) are Python tooling next to the crate; see NOTES.md.
pub mod arena;
pub mod backend;
pub mod dispatch;
pub mod io;
pub mod kernels;
pub mod mem_plan;

#[cfg(mob_host_kernels)]
pub mod host;

#[cfg(target_os = "macos")]
pub mod metal;

pub use backend::MslBackend;
pub use dispatch::{Arg, Dispatcher, Launch};
