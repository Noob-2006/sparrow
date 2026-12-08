//! Raw `extern "C"` launchers from `cuda/*.cu` (all prefixed `moe_core_`).
#![allow(clippy::too_many_arguments)]
use moe_api::cuda::cudaStream_t;
use std::ffi::c_void;

pub const FMT_BF16: i32 = 0;
pub const FMT_FP8: i32 = 1;

/// Mirrors `struct LinW` in common.cuh.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LinW {
    pub w: *const c_void,
    pub s: *const f32,
    pub rows: i32,
    pub cols: i32,
    pub fmt: i32,
}
unsafe impl Send for LinW {}
unsafe impl Sync for LinW {}

/// Mirrors `struct ExpTask` in moe.cu.
pub const EXP_MAXTOK: usize = 8;
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ExpTask {
    pub gate: u64,
    pub gate_s: u64,
    pub up: u64,
    pub up_s: u64,
    pub down: u64,
    pub down_s: u64,
    pub ntok: i32,
    pub tok: [i32; EXP_MAXTOK],
    pub wt: [f32; EXP_MAXTOK],
}

/// Mirrors `struct DdArgs` in moe.cu (device-side expert dispatch, round 2e).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DdArgs {
    pub topk: *const i32,
    pub t: i32,
    pub k: i32,
    pub layer: i32,
    pub e: i32,
    pub table: *const i32,
    pub pool: *const u8,
    pub slot_bytes: i64,
    pub off_gate: i64,
    pub off_gs: i64,
    pub off_up: i64,
    pub off_us: i64,
    pub off_down: i64,
    pub off_ds: i64,
    pub tasks: *mut c_void,
    pub ctl: *mut i32,
    pub mail: *mut c_void,
    pub x: *const Bf,
    pub h: i32,
    pub xpin: *mut Bf,
    pub out: *mut f32,
    pub gctr: *mut i32,
    pub progress: *mut u32,
    pub sh_gate: *const u8,
    pub sh_gs: *const f32,
    pub sh_up: *const u8,
    pub sh_us: *const f32,
    pub sh_down: *const u8,
    pub sh_ds: *const f32,
    pub sh_gw: *const u8,
    pub sh_gws: *const f32,
}
unsafe impl Send for DdArgs {}
unsafe impl Sync for DdArgs {}

/// Mirrors `struct DdMail` in moe.cu.
pub const DD_MAXITEMS: usize = 64;
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DdMail {
    pub ready: u32,
    pub nmiss: u32,
    pub ntok: u32,
    pub k: u32,
    pub ids: [i32; DD_MAXITEMS],
    pub w: [f32; DD_MAXITEMS],
    pub miss: [u8; DD_MAXITEMS],
    pub slot: [i32; DD_MAXITEMS],
}

/// Mirrors `struct G8Set` in gemm8.cu (one expert / weight pair).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct G8Set {
    pub w0: *const u8,
    pub s0: *const f32,
    pub w1: *const u8,
    pub s1: *const f32,
}
unsafe impl Send for G8Set {}
impl Default for G8Set {
    fn default() -> Self {
        Self { w0: std::ptr::null(), s0: std::ptr::null(), w1: std::ptr::null(), s1: std::ptr::null() }
    }
}

/// Mirrors `struct G8Tile` in gemm8.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct G8Tile {
    pub row0: i32,
    pub rows: i32,
    pub set: i32,
    pub pad: i32,
}

pub const G8_F32: i32 = 0;
pub const G8_SILU_Q: i32 = 1;
pub const G8_SCATTER: i32 = 2;

/// Mirrors `struct G8Args` in gemm8.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct G8Args {
    pub a: *const u8,
    pub lda: i32,
    pub sa: *const f32,
    pub ldsa: i32,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub set: G8Set,
    pub sets: *const G8Set,
    pub tiles: *const G8Tile,
    pub mode: i32,
    pub y: *mut f32,
    pub ldy: i32,
    pub accumulate: i32,
    pub hq: *mut u8,
    pub ldh: i32,
    pub hs: *mut f32,
    pub ldhs: i32,
    pub idx: *const i32,
    pub wt: *const f32,
}
impl Default for G8Args {
    fn default() -> Self {
        Self {
            a: std::ptr::null(),
            lda: 0,
            sa: std::ptr::null(),
            ldsa: 0,
            m: 0,
            n: 0,
            k: 0,
            set: G8Set::default(),
            sets: std::ptr::null(),
            tiles: std::ptr::null(),
            mode: 0,
            y: std::ptr::null_mut(),
            ldy: 0,
            accumulate: 0,
            hq: std::ptr::null_mut(),
            ldh: 0,
            hs: std::ptr::null_mut(),
            ldhs: 0,
            idx: std::ptr::null(),
            wt: std::ptr::null(),
        }
    }
}

pub type Bf = c_void; // bf16 device pointer element type (opaque)

unsafe extern "C" {
    pub fn moe_core_linear(w: LinW, x: *const Bf, ldx: i32, y: *mut f32, ldy: i32, t: i32, acc: i32, s: cudaStream_t);
    pub fn moe_core_gemv_rows_fp8(w: LinW, ids: *const i32, n: i32, x: *const Bf, y: *mut f32, s: cudaStream_t) -> i32;
    pub fn moe_core_quant_q4_from_fp8(w: LinW, q: *mut u8, sc: *mut u16, s: cudaStream_t) -> i32;
    pub fn moe_core_dd_check(mail: *const u8, layer: i32, e: i32, pool: *const u8, slot_bytes: i64, ck: *const u32, err4: *mut u32, s: cudaStream_t);
    pub fn moe_core_dd_ck_host(rec: *const u8, nbytes: i64) -> u32;
    pub fn moe_core_gemv_q4(q: *const u8, sc: *const u16, rows: i32, cols: i32, x: *const Bf, y: *mut f32, s: cudaStream_t) -> i32;
    pub fn moe_core_gemv_q4_rows(q: *const u8, sc: *const u16, ids: *const i32, n: i32, cols: i32, x: *const Bf, y: *mut f32, s: cudaStream_t) -> i32;
    pub fn moe_core_linear_mode(
        w: LinW,
        x: *const Bf,
        ldx: i32,
        y: *mut f32,
        ldy: i32,
        t: i32,
        acc: i32,
        mode: i32,
        s: cudaStream_t,
    );
    pub fn moe_core_quantize_fp8_block(inp: *const Bf, rows: i32, cols: i32, out: *mut u8, scale: *mut f32, s: cudaStream_t);

    pub fn moe_core_rmsnorm(
        in_f: *const f32,
        in_b: *const Bf,
        in_stride: i32,
        nrows: i32,
        d: i32,
        w: *const Bf,
        wgroups: i32,
        add_one: i32,
        eps: f32,
        out_f: *mut f32,
        out_stride_f: i32,
        out_b: *mut Bf,
        out_stride_b: i32,
        s: cudaStream_t,
    );
    pub fn moe_core_gated_rmsnorm(x: *const f32, z: *const f32, nrows: i32, d: i32, w: *const Bf, eps: f32, act_sigmoid: i32, out: *mut Bf, s: cudaStream_t);
    pub fn moe_core_gated_norm_warp(x: *const f32, z: *const f32, nrows: i32, d: i32, w: *const Bf, eps: f32, act_sigmoid: i32, out: *mut Bf, s: cudaStream_t);
    pub fn moe_core_silu_mul(g: *const f32, ldg: i32, u: *const f32, ldu: i32, n: i32, t: i32, out: *mut Bf, ldo: i32, s: cudaStream_t);
    pub fn moe_core_f32_to_bf16(inp: *const f32, ldi: i32, n: i32, t: i32, out: *mut Bf, ldo: i32, s: cudaStream_t);
    pub fn moe_core_bf16_to_f32(inp: *const Bf, n: i32, out: *mut f32, s: cudaStream_t);
    pub fn moe_core_embed_streams(e: *const Bf, h: i32, ns: i32, t: i32, x: *mut f32, s: cudaStream_t);
    pub fn moe_core_hc_act(d: *const f32, ldd: i32, r: i32, ns: i32, t: i32, out: *mut Bf, s: cudaStream_t);
    pub fn moe_core_hc_mix(u: *const f32, xn: *const Bf, h: i32, ns: i32, t: i32, mixed: *mut Bf, ldm: i32, s: cudaStream_t);
    pub fn moe_core_hc_inject(
        x: *mut f32,
        y_f: *const f32,
        y_b: *const Bf,
        ldy: i32,
        raw: *const f32,
        ldr: i32,
        h: i32,
        ns: i32,
        t: i32,
        s: cudaStream_t,
    );
    pub fn moe_core_add_streams(x: *mut f32, y: *const f32, h: i32, ns: i32, t: i32, s: cudaStream_t);
    pub fn moe_core_fill_f32(p: *mut f32, v: f32, n: i64, s: cudaStream_t);
    pub fn moe_core_copy(dst: *mut c_void, src: *const c_void, bytes: usize, s: cudaStream_t) -> i32;
    pub fn moe_core_argmax_rows(x: *const f32, n: i32, ld: i32, rows: i32, out: *mut i32, s: cudaStream_t);
    pub fn moe_core_maxprob(x: *const f32, n: i32, out: *mut f32, s: cudaStream_t);
    pub fn moe_core_add2(x: *mut f32, a: *const f32, b: *const f32, n: i32, s: cudaStream_t);
    pub fn moe_core_moe_combine(routed: *mut f32, shared: *const f32, ldsh: i32, sg: *const f32, ldsg: i32, h: i32, t: i32, s: cudaStream_t);
    pub fn moe_core_router_topk(
        logits: *const f32,
        ld: i32,
        t: i32,
        e: i32,
        k: i32,
        norm: i32,
        round_bf16: i32,
        ids: *mut i32,
        wts: *mut f32,
        s: cudaStream_t,
    );
    pub fn moe_core_ple_gate(keyn: *const Bf, qn: *const Bf, value: *const f32, ldv: i32, h: i32, ns: i32, t: i32, gated: *mut f32, s: cudaStream_t);
    pub fn moe_core_conv1d(
        x: *const f32,
        ldx: i32,
        t: i32,
        c: i32,
        w: *const Bf,
        k: i32,
        dil: i32,
        state: *mut f32,
        ring: i32,
        l: i64,
        keep: i32,
        zero_init: i32,
        out: *mut f32,
        ldo: i32,
        act_silu: i32,
        round_in: i32,
        dl: *const i64,
        s: cudaStream_t,
    );
    pub fn moe_core_deltanet_scan(
        x: *const f32,
        ldx: i32,
        key_dim: i32,
        a: *const f32,
        b: *const f32,
        ldab: i32,
        a_log: *const f32,
        dt_bias: *const f32,
        state: *mut f32,
        ring: i32,
        l: i64,
        keep: i32,
        zero_init: i32,
        out: *mut f32,
        ldo: i32,
        t: i32,
        nk: i32,
        nv: i32,
        dk: i32,
        dv: i32,
        dl: *const i64,
        s: cudaStream_t,
    ) -> i32;
    // round 3: multi-sequence decode (BatchSeq descriptors on the device)
    pub fn moe_core_batch_seq_size() -> i32;
    pub fn moe_core_conv1d_batch(x: *const f32, ldx: i32, c: i32, w: *const Bf, k: i32, dil: i32, bd: *const std::ffi::c_void, nseq: i32, layer_off: i64, ring: i32, out: *mut f32, ldo: i32, act_silu: i32, round_in: i32, s: cudaStream_t);
    pub fn moe_core_deltanet_scan_batch(x: *const f32, ldx: i32, key_dim: i32, a: *const f32, b: *const f32, ldab: i32, a_log: *const f32, dt_bias: *const f32, bd: *const std::ffi::c_void, nseq: i32, layer_off: i64, ring: i32, out: *mut f32, ldo: i32, nk: i32, nv: i32, dk: i32, dv: i32, s: cudaStream_t) -> i32;
    pub fn moe_core_attn_prep(
        qg: *const f32,
        ldqg: i32,
        kp: *const f32,
        vp: *const f32,
        ldkv: i32,
        qnw: *const Bf,
        knw: *const Bf,
        eps: f32,
        nh: i32,
        nkv: i32,
        hd: i32,
        rot: i32,
        inv_freq: *const f32,
        pos0: i64,
        bf16_trig: i32,
        t: i32,
        q_out: *mut Bf,
        kcache: *mut Bf,
        vcache: *mut Bf,
        rpos: *const i64,
        sec1: i32,
        sec2: i32,
        s: cudaStream_t,
    );
    pub fn moe_core_attention(
        q: *const Bf,
        kc: *const Bf,
        vc: *const Bf,
        qg: *const f32,
        ldqg: i32,
        nh: i32,
        nkv: i32,
        hd: i32,
        pos0: i64,
        t: i32,
        scale: f32,
        out: *mut Bf,
        s: cudaStream_t,
    ) -> i32;
    pub fn moe_core_expert_task_size() -> i32;
    pub fn moe_core_dd_sizes(mail: *mut i32, args: *mut i32) -> i32;
    pub fn moe_core_dd_dispatch(a: *const DdArgs, i: i32, hbuf: *mut Bf, done: *const u32, res: *const f32, err: *mut u32, part: i32, s: cudaStream_t) -> i32;
    pub fn moe_core_experts(
        tasks: *const c_void,
        ntasks: i32,
        max_tok: i32,
        x: *const Bf,
        ldx: i32,
        h: i32,
        i: i32,
        hbuf: *mut Bf,
        out: *mut f32,
        ldo: i32,
        s: cudaStream_t,
    );
    // fused.cu
    pub fn moe_core_gemv_multi(
        w: *const LinW,
        y: *const *mut c_void,
        ldy: *const i32,
        ybf16: *const i32,
        nseg: i32,
        x: *const Bf,
        ldx: i32,
        t: i32,
        pro: i32,
        pa: *const f32,
        pb: *const f32,
        pld: i32,
        pw: *const Bf,
        pd: i32,
        peps: f32,
        pact_sigmoid: i32,
        s: cudaStream_t,
    ) -> i32;
    pub fn moe_core_hc_up_mix(up: LinW, d: *const f32, ldd: i32, r: i32, xn: *const Bf, h: i32, ns: i32, t: i32, mixed: *mut Bf, ldm: i32, s: cudaStream_t) -> i32;
    pub fn moe_core_hc_inject_norm(
        x: *mut f32,
        y_f: *const f32,
        y_b: *const Bf,
        ldy: i32,
        shared: *const f32,
        ldsh: i32,
        sg: *const f32,
        ldsg: i32,
        raw: *const f32,
        ldr: i32,
        h: i32,
        ns: i32,
        t: i32,
        nw: *const Bf,
        eps: f32,
        xn: *mut Bf,
        s: cudaStream_t,
    );
    pub fn moe_core_gemm8(g: *const G8Args, mtiles: i32, s: cudaStream_t) -> i32;
    pub fn moe_core_g8_bm(mode: i32) -> i32;
    pub fn moe_core_quant_rows(x: *const Bf, ldx: i32, gather: *const i32, m: i32, k: i32, q: *mut u8, ldq: i32, sc: *mut f32, lds: i32, s: cudaStream_t) -> i32;
    pub fn moe_core_deltanet_chunked(
        x: *const f32, ldx: i32, key_dim: i32, a: *const f32, b: *const f32, ldab: i32, a_log: *const f32, dt_bias: *const f32,
        state: *mut f32, ring: i32, l: i64, zero_init: i32, out: *mut f32, ldo: i32, t: i32, nk: i32, nv: i32, dk: i32, dv: i32,
        value: *mut f32, kcd: *mut f32, qg: *mut f32, kd: *mut f32, p: *mut f32, gl: *mut f32, s: cudaStream_t,
    ) -> i32;
}
