//! Raw FFI to the C++ kernels (cpp/moe_cpu.h) and the CUDA helpers (cuda/moe_cpu_kernels.cu).
#![allow(non_camel_case_types, dead_code)]
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeCpuExpert {
    pub gu: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub gs: *const f32,
    pub us: *const f32,
    pub ds: *const f32,
}

#[repr(C)]
pub struct MoeCpuJob {
    pub mode: i32,
    pub hidden: i32,
    pub inter: i32,
    pub n_tokens: i32,
    pub n_experts: i32,
    pub x: *const f32,
    pub experts: *const MoeCpuExpert,
    pub tok_off: *const i32,
    pub tok_idx: *const i32,
    pub tok_w: *const f32,
    pub out: *mut f32,
    pub flags: i32,
}

pub const FLAG_X_RESIDUAL: i32 = 1;
pub const FLAG_H_RESIDUAL: i32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeCpuInfo {
    pub has_avx2: i32,
    pub has_avx_vnni: i32,
    pub n_pcores: i32,
    pub n_ecores: i32,
    pub n_logical: i32,
    pub hybrid: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeCpuPoolInfo {
    pub n_threads: i32,
    pub n_p_threads: i32,
    pub n_e_threads: i32,
    pub use_vnni: i32,
    pub pinned: i32,
}

pub enum MoeCpuPool {}

unsafe extern "C" {
    pub fn moe_cpu_get_info(info: *mut MoeCpuInfo);
    pub fn moe_cpu_restrict_to_pcores() -> i32;
    pub fn moe_cpu_pool_create(n_p: i32, n_e: i32, spin_us: i32, force_avx2: i32, pin: i32) -> *mut MoeCpuPool;
    pub fn moe_cpu_pool_destroy(p: *mut MoeCpuPool);
    pub fn moe_cpu_pool_get_info(p: *const MoeCpuPool, info: *mut MoeCpuPoolInfo);
    pub fn moe_cpu_run(p: *mut MoeCpuPool, job: *const MoeCpuJob) -> i32;
    pub fn moe_cpu_noop(p: *mut MoeCpuPool) -> i32;

    pub fn moe_cpu_cuda_add_f32(out: *mut f32, src: *const f32, n: usize, s: *mut c_void) -> i32;
    pub fn moe_cpu_cuda_zero_f32(out: *mut f32, n: usize, s: *mut c_void) -> i32;
    pub fn moe_cpu_cuda_ref_experts(
        items: *const c_void,
        n_items: i32,
        x_bf16: *const c_void,
        hidden: i32,
        inter: i32,
        hbuf: *mut f32,
        out: *mut f32,
        s: *mut c_void,
    ) -> i32;
    pub fn moe_cpu_cuda_ref_item_size() -> usize;
}

/// CPU feature / topology summary (CPUID + GetLogicalProcessorInformationEx).
pub fn cpu_info() -> MoeCpuInfo {
    let mut i = MoeCpuInfo::default();
    unsafe { moe_cpu_get_info(&mut i) };
    i
}
