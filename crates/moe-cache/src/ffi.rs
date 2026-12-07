//! extern "C" launchers from cuda/moe_cache_kernels.cu (return a cudaError_t code).
use std::ffi::c_void;
use moe_api::cuda::cudaStream_t;

unsafe extern "C" {
    pub fn moe_cache_hc_norm(x: *const c_void, w: *const c_void, out: *mut f32, t: i32, g: i32, d: i32, eps: f32, s: cudaStream_t) -> i32;
    pub fn moe_cache_gemv_bf16(w: *const c_void, x: *const f32, y: *mut f32, r: i32, c: i32, t: i32, in_scale: f32, act: i32, s: cudaStream_t) -> i32;
    pub fn moe_cache_hc_mix(gate: *const f32, hn: *const f32, out: *mut f32, t: i32, g: i32, d: i32, s: cudaStream_t) -> i32;
    pub fn moe_cache_softmax(x: *mut f32, t: i32, n: i32, s: cudaStream_t) -> i32;
    pub fn moe_cache_bf16_to_f32(x: *const c_void, y: *mut f32, n: usize, s: cudaStream_t) -> i32;
    pub fn moe_cache_test_spin(cycles: i64, s: cudaStream_t) -> i32;
}
