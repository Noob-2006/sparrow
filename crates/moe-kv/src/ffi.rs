//! FFI to the moe_kv_* CUDA launchers (cuda/kv.cu) plus a few cudart entry points moe-api does not wrap.
#![allow(non_snake_case)]
use moe_api::cuda::{cudaEvent_t, cudaStream_t};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SelectWs {
    pub mode: *mut i32,
    pub thr: *mut f32,
    pub cand_cnt: *mut i32,
    pub cand_idx: *mut i32,
    pub cand_sc: *mut f32,
    pub rowstate: *mut c_void,
    pub ghist: *mut u32,
    pub scratch: *mut f32,
    pub gstride: i32,
}

unsafe extern "C" {
    pub fn moe_kv_linear(
        w: *const c_void,
        s: *const f32,
        rows: i32,
        cols: i32,
        fp8: i32,
        x: *const c_void,
        t: i32,
        y: *mut c_void,
        ldy: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_post(
        proj: *const c_void,
        t: i32,
        pos0: i32,
        inv_freq: *const f32,
        mscale: f32,
        qnw: *const c_void,
        knw: *const c_void,
        iqnw: *const c_void,
        eps: f32,
        q_out: *mut c_void,
        gate_out: *mut c_void,
        qidx_out: *mut f32,
        table: *const u64,
        ring: *mut c_void,
        ring_mask: i32,
        rpos: *const i32,
        kfmt: i32,
        vfmt: i32,
        qidx_rot: *mut f32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_compress(
        ring: *const c_void,
        ring_mask: i32,
        g0: i32,
        n: i32,
        inv_freq: *const f32,
        mscale: f32,
        iknw: *const c_void,
        eps: f32,
        keys8: *mut c_void,
        kscale: *mut f32,
        keys16: *mut c_void,
        fp8: i32,
        gpos: *const i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_select(
        qidx: *const f32,
        qrot: *const f32,
        tq: i32,
        rowpos0: i32,
        keys8: *const c_void,
        kscale: *const f32,
        keys16: *const c_void,
        fp8: i32,
        sref: *const i32,
        sref_cnt: *const i32,
        ws: *const SelectWs,
        sel: *mut i32,
        sel_cnt: *mut i32,
        fallback: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_select_chunk(
        qidx: *const f32,
        t: i32,
        rowpos0: i32,
        keys8: *const c_void,
        kscale: *const f32,
        keys16: *const c_void,
        fp8: i32,
        mode: *mut i32,
        thr: *mut f32,
        cand_cnt: *mut i32,
        cand_idx: *mut i32,
        cand_sc: *mut f32,
        dense: *mut f32,
        sel: *mut i32,
        sel_cnt: *mut i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_attention_mma(
        q: *const c_void,
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        pos0: i32,
        table: *const u64,
        scale: f32,
        gate: *const c_void,
        out: *mut c_void,
        glocal: *const u64,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_gstage(
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        table: *const u64,
        ngroups: i32,
        hot_lo: u64,
        hot_hi: u64,
        stage: *mut c_void,
        cap: i32,
        glocal: *mut u64,
        mark: *mut u8,
        count: *mut i32,
        src: *mut u64,
        copy_ctas: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_copy_blocks(jobs: *const u64, n: i32, bytes: i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_sel_save(sel: *const i32, cnt: *const i32, sref: *mut i32, stat: *mut i32, selw: i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_sref_reset(cnt: *mut i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_set_pos(slot: i32, pos: i32, bound: i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_set_bound(slot: i32, bound: i32) -> i32;
    pub fn moe_kv_idx16_to_fp8(k16: *const c_void, g0: i32, n: i32, keys8: *mut c_void, kscale: *mut f32, st: cudaStream_t) -> i32;
    pub fn moe_kv_copy_u64(dst: *mut u64, src: *const u64, n: i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_scatter_u64(dst: *mut u64, pairs: *const u64, n: i32, st: cudaStream_t) -> i32;
    pub fn moe_kv_attention(
        q: *const c_void,
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        pos0: i32,
        table: *const u64,
        scale: f32,
        nsplit: i32,
        gate: *const c_void,
        out: *mut c_void,
        pm: *mut f32,
        pl: *mut f32,
        pacc: *mut f32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_stage(
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        table: *const u64,
        nblocks: i32,
        hot_lo: u64,
        hot_hi: u64,
        stage: *mut c_void,
        cap: i32,
        local: *mut u64,
        mark: *mut u8,
        count: *mut i32,
        src: *mut u64,
        copy_ctas: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_hot_bytes() -> i32;
    // round 3: TurboQuant / mixed K/V formats (kb, vb in {8 = FP8, 3, 4, 5})
    pub fn moe_kv_hot_bytes_fmt(kb: i32, vb: i32) -> i32;
    pub fn moe_kv_attention_fmt(
        q: *const c_void,
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        pos0: i32,
        table: *const u64,
        scale: f32,
        nsplit: i32,
        gate: *const c_void,
        out: *mut c_void,
        pm: *mut f32,
        pl: *mut f32,
        pacc: *mut f32,
        kb: i32,
        vb: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_attention_mma_fmt(
        q: *const c_void,
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        pos0: i32,
        table: *const u64,
        scale: f32,
        gate: *const c_void,
        out: *mut c_void,
        glocal: *const u64,
        kb: i32,
        vb: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_gstage_fmt(
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        table: *const u64,
        ngroups: i32,
        hot_lo: u64,
        hot_hi: u64,
        stage: *mut c_void,
        cap: i32,
        glocal: *mut u64,
        mark: *mut u8,
        count: *mut i32,
        src: *mut u64,
        copy_ctas: i32,
        kb: i32,
        vb: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_stage_fmt(
        sel: *const i32,
        sel_cnt: *const i32,
        t: i32,
        table: *const u64,
        nblocks: i32,
        hot_lo: u64,
        hot_hi: u64,
        stage: *mut c_void,
        cap: i32,
        local: *mut u64,
        mark: *mut u8,
        count: *mut i32,
        src: *mut u64,
        copy_ctas: i32,
        hot: i32,
        st: cudaStream_t,
    ) -> i32;
    pub fn moe_kv_idx16_to_tq4(k16: *const c_void, g0: i32, n: i32, keys8: *mut c_void, kscale: *mut f32, st: cudaStream_t) -> i32;
    pub fn moe_kv_tq_encode_test(x: *const f32, n: i32, dim: i32, bits: i32, codes: *mut u8, gains: *mut f32, st: cudaStream_t) -> i32;
    pub fn moe_kv_cap() -> i32;

    // cudart (statically linked through moe-api)
    pub fn cudaHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> i32;
    pub fn cudaEventCreate(e: *mut cudaEvent_t) -> i32;
    pub fn cudaEventRecord(e: cudaEvent_t, s: cudaStream_t) -> i32;
    pub fn cudaEventSynchronize(e: cudaEvent_t) -> i32;
    pub fn cudaEventElapsedTime(ms: *mut f32, a: cudaEvent_t, b: cudaEvent_t) -> i32;
    pub fn cudaEventDestroy(e: cudaEvent_t) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, n: usize, kind: i32) -> i32;
}

pub fn ck(code: i32, op: &'static str) -> anyhow::Result<()> {
    moe_api::cuda::check(code, op).map_err(|e| anyhow::anyhow!(e))
}

/// Device-usable address of a page-locked host allocation (zero-copy access over PCIe).
pub fn host_dev_ptr(p: *mut u8) -> anyhow::Result<u64> {
    let mut d: *mut c_void = std::ptr::null_mut();
    ck(unsafe { cudaHostGetDevicePointer(&mut d, p as *mut c_void, 0) }, "cudaHostGetDevicePointer")?;
    Ok(d as u64)
}

/// Timing event pair (moe-api events are created with timing disabled).
pub struct GpuTimer {
    a: cudaEvent_t,
    b: cudaEvent_t,
}
impl GpuTimer {
    pub fn new() -> anyhow::Result<Self> {
        let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
        ck(unsafe { cudaEventCreate(&mut a) }, "cudaEventCreate")?;
        ck(unsafe { cudaEventCreate(&mut b) }, "cudaEventCreate")?;
        Ok(Self { a, b })
    }
    pub fn start(&self, s: &moe_api::Stream) {
        unsafe { cudaEventRecord(self.a, s.raw()) };
    }
    pub fn stop_ms(&self, s: &moe_api::Stream) -> f32 {
        let mut ms = 0f32;
        unsafe {
            cudaEventRecord(self.b, s.raw());
            cudaEventSynchronize(self.b);
            cudaEventElapsedTime(&mut ms, self.a, self.b);
        }
        ms
    }
}
impl Drop for GpuTimer {
    fn drop(&mut self) {
        unsafe {
            cudaEventDestroy(self.a);
            cudaEventDestroy(self.b);
        }
    }
}
