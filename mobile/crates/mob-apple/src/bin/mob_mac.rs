//! `mob-mac`: the `mob` CLI (mob_core::cli) with the Apple backends registered (agent MC).
//! --backend metal   Metal GPU (macOS; MSL compiled at runtime, or MOB_METALLIB=<file.metallib>)
//!           msl-host the same MSL kernels on the CPU shim (Windows/Linux test hosts; MOB_APPLE_HOST_KERNELS=1 on a Mac)
//!           mlx      not a Rust backend: the MLX path is mlx/qwen4_mlx.py (reports Unsupported here)
//!           coreml   not a full backend: ANE packages for prefill projections only (coreml/build_ane.py)
//!           cpu | cpu-trait  (mob-core built-ins)
use mob_core::backend::Backend;
use mob_core::cli::{builtin_factory, run, BackendCtx};
use mob_core::error::MobError;

fn factory(name: &str, ctx: &BackendCtx) -> Option<mob_core::Result<Box<dyn Backend>>> {
    match name {
        "metal" => Some(metal()),
        "msl-host" => Some(msl_host()),
        "mlx" => Some(Err(MobError::Unsupported(
            "mlx: use crates/mob-apple/mlx/qwen4_mlx.py (MLX cannot load Q6_K/Q5_K GGUF natively; see NOTES.md)".into(),
        ))),
        "coreml" => Some(Err(MobError::Unsupported(
            "coreml: ANE runs only fixed-shape dense prefill projections (coreml/build_ane.py); use --backend metal".into(),
        ))),
        _ => builtin_factory(name, ctx),
    }
}

#[cfg(target_os = "macos")]
fn metal() -> mob_core::Result<Box<dyn Backend>> {
    mob_apple::metal::metal_backend().map(|b| Box::new(b) as Box<dyn Backend>)
}
#[cfg(not(target_os = "macos"))]
fn metal() -> mob_core::Result<Box<dyn Backend>> {
    Err(MobError::Unsupported("metal: macOS only (try --backend msl-host to run the same kernels on the CPU shim)".into()))
}

#[cfg(mob_host_kernels)]
fn msl_host() -> mob_core::Result<Box<dyn Backend>> {
    Ok(Box::new(mob_apple::host::host_backend()))
}
#[cfg(not(mob_host_kernels))]
fn msl_host() -> mob_core::Result<Box<dyn Backend>> {
    Err(MobError::Unsupported("msl-host: built without the CPU shim (cross build or MOB_APPLE_NO_HOST_KERNELS)".into()))
}

fn main() {
    run(std::env::args().skip(1).collect(), &factory);
}
