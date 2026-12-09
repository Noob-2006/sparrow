//! moe-engine: integration of the milestone crates into one engine for Qwen4-35B-A3B-FP8.
//!
//! * [`store`]: pinned FP8 expert store (one copy of all experts in page-locked RAM) + packer.
//! * [`assemble`]: builds `Qwen4Model` from M5 SparseAttention, M2 HybridMoeLayer (M3 cache, M2 CPU
//!   backend, M1 GPU kernels), M3 predictors and M4 EngramStore, with every part switchable.
//! * [`adapters`]: shared cache handle, predictive MoE wrapper (observe/predict/prefetch, trace), probes.
//! * [`engine`]: `MoeEngine` = model + handles, implements `CausalLm` + `moe_serve::SpecLm`.
pub mod adapters;
pub mod batchbench;
pub mod devmoe;
pub mod engine;
pub mod fastmoe;
pub mod prefillmoe;
pub mod report;
pub mod spec;
pub mod store;

pub fn fast_dir() -> String {
    std::env::var("MOE_FAST_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../fast").into())
}
pub fn default_expert_pack() -> String {
    format!(r"{}\experts_fp8.bin", fast_dir())
}
pub fn default_engram() -> String {
    format!(r"{}\ngram.engram", fast_dir())
}

/// Raise the calling thread's scheduling priority once (env `MOE_HOST_PRIO`: Windows priority level, e.g. 1 above
/// normal, 2 highest, 15 time critical; unset/0 = leave it) and opt it out of power throttling. Used for the threads
/// that launch GPU work or answer the GPU (decode launcher, device-dispatch service): when they are descheduled the
/// GPU idles.
pub fn boost_thread(var: &str, default: i32) {
    thread_local!(static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if DONE.with(|d| d.replace(true)) {
        return;
    }
    let lvl = std::env::var(var).ok().and_then(|v| v.parse::<i32>().ok()).unwrap_or(default);
    if lvl == 0 {
        return;
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::*;
        let h = GetCurrentThread();
        SetThreadPriority(h, lvl);
        let mut pt: THREAD_POWER_THROTTLING_STATE = std::mem::zeroed();
        pt.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        pt.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        pt.StateMask = 0;
        SetThreadInformation(h, ThreadPowerThrottling, &pt as *const _ as *const core::ffi::c_void, std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32);
    }
}
