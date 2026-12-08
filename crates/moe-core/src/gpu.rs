//! Safe-ish wrappers over the CUDA launchers + device weight containers.
#![allow(clippy::too_many_arguments)]
use crate::ffi::{self, LinW};
use anyhow::{Context, Result, anyhow, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, Stream, last_error};
use moe_api::{DType, WeightSource};

#[inline]
fn p<T>(d: DevPtr) -> *mut T {
    d.as_mut_ptr::<T>()
}
#[inline]
fn cp<T>(d: DevPtr) -> *const T {
    d.as_ptr::<T>()
}
#[inline]
fn opt<T>(d: Option<DevPtr>) -> *mut T {
    d.map(|x| x.as_mut_ptr::<T>()).unwrap_or(std::ptr::null_mut())
}

/// How dense (non-expert) BF16 linear weights are kept on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseFormat {
    Bf16,
    Fp8,
}

/// A linear weight W[rows, cols] resident in VRAM (BF16 or FP8 128x128-block).
pub struct DevLinear {
    pub data: DeviceBuffer,
    pub scale: Option<DeviceBuffer>,
    pub rows: usize,
    pub cols: usize,
}

impl DevLinear {
    pub fn lin(&self) -> LinW {
        LinW {
            w: self.data.ptr().as_ptr(),
            s: self.scale.as_ref().map(|s| s.ptr().as_ptr::<f32>()).unwrap_or(std::ptr::null()),
            rows: self.rows as i32,
            cols: self.cols as i32,
            fmt: if self.scale.is_some() { ffi::FMT_FP8 } else { ffi::FMT_BF16 },
        }
    }
    pub fn is_fp8(&self) -> bool {
        self.scale.is_some()
    }
    pub fn bytes(&self) -> usize {
        self.data.len() + self.scale.as_ref().map(|s| s.len()).unwrap_or(0)
    }

    /// Upload a BF16 matrix (host bytes), optionally converting to FP8 block on the GPU.
    pub fn from_bf16(bytes: &[u8], rows: usize, cols: usize, fmt: DenseFormat, s: &Stream) -> Result<Self> {
        assert_eq!(bytes.len(), rows * cols * 2);
        let tmp = DeviceBuffer::new(bytes.len())?;
        tmp.upload(bytes, s)?;
        if fmt == DenseFormat::Fp8 && cols % 16 == 0 {
            let data = DeviceBuffer::new(rows * cols)?;
            let scale = DeviceBuffer::new(rows.div_ceil(128) * cols.div_ceil(128) * 4)?;
            unsafe { ffi::moe_core_quantize_fp8_block(cp(tmp.ptr()), rows as i32, cols as i32, p(data.ptr()), p(scale.ptr()), s.raw()) };
            last_error("quantize_fp8_block")?;
            s.synchronize()?;
            Ok(Self { data, scale: Some(scale), rows, cols })
        } else {
            s.synchronize()?;
            Ok(Self { data: tmp, scale: None, rows, cols })
        }
    }

    pub fn from_fp8(data: &[u8], scale: &[u8], rows: usize, cols: usize, s: &Stream) -> Result<Self> {
        assert_eq!(data.len(), rows * cols);
        assert_eq!(scale.len(), rows.div_ceil(128) * cols.div_ceil(128) * 4);
        let d = DeviceBuffer::new(data.len())?;
        d.upload(data, s)?;
        let sc = DeviceBuffer::new(scale.len())?;
        sc.upload(scale, s)?;
        s.synchronize()?;
        Ok(Self { data: d, scale: Some(sc), rows, cols })
    }

    /// Load `name` from the checkpoint. FP8 tensors (with `<name>_scale_inv`) stay FP8; BF16 follow `fmt`.
    pub fn load(ws: &dyn WeightSource, name: &str, fmt: DenseFormat, s: &Stream) -> Result<Self> {
        let t = ws.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        if t.shape.len() != 2 {
            bail!("{name}: expected 2-D, got {:?}", t.shape);
        }
        let (rows, cols) = (t.shape[0], t.shape[1]);
        match t.dtype {
            DType::BF16 => Self::from_bf16(t.bytes, rows, cols, fmt, s),
            DType::F32 => {
                let f: &[f32] = bytemuck::cast_slice(t.bytes);
                Self::from_bf16(&crate::fp8::f32_to_bf16_bytes(f), rows, cols, fmt, s)
            }
            DType::F8E4M3 => {
                let sname = format!("{name}_scale_inv");
                let st = ws.tensor(&sname).ok_or_else(|| anyhow!("missing {sname}"))?;
                if st.dtype != DType::F32 {
                    bail!("{sname}: expected F32");
                }
                Self::from_fp8(t.bytes, st.bytes, rows, cols, s).with_context(|| name.to_string())
            }
            d => bail!("{name}: unsupported dtype {d:?}"),
        }
    }
}

/// A small device vector (norm weights etc.), stored BF16 (or F32 where noted).
pub struct DevVec {
    pub buf: DeviceBuffer,
    pub len: usize,
}
impl DevVec {
    pub fn ptr(&self) -> DevPtr {
        self.buf.ptr()
    }
    pub fn from_bytes(b: &[u8], len: usize, s: &Stream) -> Result<Self> {
        let buf = DeviceBuffer::new(b.len())?;
        buf.upload(b, s)?;
        s.synchronize()?;
        Ok(Self { buf, len })
    }
    /// Load a tensor as BF16 (F32 sources are rounded).
    pub fn load_bf16(ws: &dyn WeightSource, name: &str, s: &Stream) -> Result<Self> {
        let t = ws.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
        let n: usize = t.shape.iter().product();
        match t.dtype {
            DType::BF16 => Self::from_bytes(t.bytes, n, s),
            DType::F32 => Self::from_bytes(&crate::fp8::f32_to_bf16_bytes(bytemuck::cast_slice(t.bytes)), n, s),
            d => bail!("{name}: unsupported dtype {d:?} for bf16 vector"),
        }
    }
    /// Load a tensor converted to F32.
    pub fn load_f32(ws: &dyn WeightSource, name: &str, s: &Stream) -> Result<Self> {
        let v = host_f32(ws, name)?;
        Self::from_bytes(bytemuck::cast_slice(&v), v.len(), s)
    }
    pub fn from_f32(v: &[f32], s: &Stream) -> Result<Self> {
        Self::from_bytes(bytemuck::cast_slice(v), v.len(), s)
    }
}

pub fn host_f32(ws: &dyn WeightSource, name: &str) -> Result<Vec<f32>> {
    let t = ws.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    Ok(match t.dtype {
        DType::BF16 => crate::fp8::bf16_bytes_to_f32(t.bytes),
        DType::F32 => bytemuck::cast_slice::<u8, f32>(t.bytes).to_vec(),
        DType::F16 => t.bytes.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        d => bail!("{name}: unsupported dtype {d:?}"),
    })
}

/// Device scratch buffer that grows on demand.
pub struct Scratch {
    buf: Option<DeviceBuffer>,
}
impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}
impl Scratch {
    pub fn new() -> Self {
        Self { buf: None }
    }
    pub fn get(&mut self, bytes: usize) -> Result<DevPtr> {
        if self.buf.as_ref().map(|b| b.len() < bytes).unwrap_or(true) {
            self.buf = None;
            self.buf = Some(DeviceBuffer::new(bytes.max(256))?);
        }
        Ok(self.buf.as_ref().unwrap().ptr())
    }
}

// ------------------------------------------------------------------ kernel wrappers

/// Int4 copy (64-column groups, fp16 scales) of an FP8 weight: q [rows, cols/2] bytes, s [rows, cols/64] fp16.
pub fn quant_q4_from_fp8(w: &LinW, q: DevPtr, sc: DevPtr, s: &Stream) -> Result<()> {
    let rc = unsafe { ffi::moe_core_quant_q4_from_fp8(*w, p(q), p(sc), s.raw()) };
    if rc != 0 {
        bail!("quant_q4_from_fp8 needs an FP8 weight with cols % 64 == 0");
    }
    last_error("quant_q4_from_fp8")?;
    Ok(())
}

/// y[r] = Wq4[r] . x for r < rows (one bf16 row x).
/// y[i] = Wq4[ids[i]] . x for i < n (gathered int4 rows)
#[allow(clippy::too_many_arguments)]
pub fn gemv_q4_rows(q: DevPtr, sc: DevPtr, ids: DevPtr, n: usize, cols: usize, x: DevPtr, y: DevPtr, s: &Stream) -> Result<()> {
    let rc = unsafe { ffi::moe_core_gemv_q4_rows(cp(q), cp(sc), cp(ids), n as i32, cols as i32, cp(x), p(y), s.raw()) };
    if rc != 0 {
        bail!("gemv_q4_rows needs cols % 64 == 0");
    }
    last_error("gemv_q4_rows")?;
    Ok(())
}

pub fn gemv_q4(q: DevPtr, sc: DevPtr, rows: usize, cols: usize, x: DevPtr, y: DevPtr, s: &Stream) -> Result<()> {
    let rc = unsafe { ffi::moe_core_gemv_q4(cp(q), cp(sc), rows as i32, cols as i32, cp(x), p(y), s.raw()) };
    if rc != 0 {
        bail!("gemv_q4 needs cols % 64 == 0");
    }
    last_error("gemv_q4")?;
    Ok(())
}

pub fn linear(w: &LinW, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, t: usize, acc: bool, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_linear(*w, cp(x), ldx as i32, p(y), ldy as i32, t as i32, acc as i32, s.raw()) };
    last_error("linear")?;
    Ok(())
}

/// y[i] = W[ids[i]] . x (FP8 W, one bf16 row x); only the listed rows are read.
pub fn gemv_rows_fp8(w: &LinW, ids: DevPtr, n: usize, x: DevPtr, y: DevPtr, s: &Stream) -> Result<()> {
    let rc = unsafe { ffi::moe_core_gemv_rows_fp8(*w, cp(ids), n as i32, cp(x), p(y), s.raw()) };
    if rc != 0 {
        bail!("gemv_rows_fp8 needs an FP8 weight with cols % 16 == 0");
    }
    last_error("gemv_rows_fp8")?;
    Ok(())
}

pub fn linear_mode(w: &LinW, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, t: usize, acc: bool, mode: i32, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_linear_mode(*w, cp(x), ldx as i32, p(y), ldy as i32, t as i32, acc as i32, mode, s.raw()) };
    last_error("linear_mode")?;
    Ok(())
}

pub struct NormArgs {
    pub in_f: Option<DevPtr>,
    pub in_b: Option<DevPtr>,
    pub in_stride: usize,
    pub nrows: usize,
    pub d: usize,
    pub w: Option<DevPtr>,
    pub wgroups: usize,
    pub add_one: bool,
    pub eps: f32,
    pub out_f: Option<DevPtr>,
    pub out_stride_f: usize,
    pub out_b: Option<DevPtr>,
    pub out_stride_b: usize,
}

pub fn rmsnorm(a: &NormArgs, s: &Stream) -> Result<()> {
    unsafe {
        ffi::moe_core_rmsnorm(
            opt::<f32>(a.in_f),
            opt::<ffi::Bf>(a.in_b),
            a.in_stride as i32,
            a.nrows as i32,
            a.d as i32,
            opt::<ffi::Bf>(a.w),
            a.wgroups as i32,
            a.add_one as i32,
            a.eps,
            opt::<f32>(a.out_f),
            a.out_stride_f as i32,
            opt::<ffi::Bf>(a.out_b),
            a.out_stride_b as i32,
            s.raw(),
        )
    };
    last_error("rmsnorm")?;
    Ok(())
}

/// Grouped (hc) RMSNorm with (1+w): x f32 [t, groups*d] -> bf16 out [t, groups*d]
pub fn group_norm_f32_to_bf16(x: DevPtr, t: usize, groups: usize, d: usize, w: DevPtr, eps: f32, out: DevPtr, s: &Stream) -> Result<()> {
    rmsnorm(
        &NormArgs {
            in_f: Some(x),
            in_b: None,
            in_stride: d,
            nrows: t * groups,
            d,
            w: Some(w),
            wgroups: groups,
            add_one: true,
            eps,
            out_f: None,
            out_stride_f: 0,
            out_b: Some(out),
            out_stride_b: d,
        },
        s,
    )
}

/// `sigmoid_gate`: gate activation (config `output_gate_type` or `hidden_act`): true = sigmoid, false = silu.
/// `gated_rmsnorm` with a warp per row (the arithmetic of gemv_multi's gated-norm prologue, bit-identical to it).
pub fn gated_norm_warp(x: DevPtr, z: DevPtr, nrows: usize, d: usize, w: DevPtr, eps: f32, sigmoid_gate: bool, out: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_gated_norm_warp(cp(x), cp(z), nrows as i32, d as i32, cp(w), eps, sigmoid_gate as i32, p(out), s.raw()) };
    last_error("gated_norm_warp")?;
    Ok(())
}

pub fn gated_rmsnorm(x: DevPtr, z: DevPtr, nrows: usize, d: usize, w: DevPtr, eps: f32, sigmoid_gate: bool, out: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_gated_rmsnorm(cp(x), cp(z), nrows as i32, d as i32, cp(w), eps, sigmoid_gate as i32, p(out), s.raw()) };
    last_error("gated_rmsnorm")?;
    Ok(())
}

pub fn silu_mul(g: DevPtr, ldg: usize, u: DevPtr, ldu: usize, n: usize, t: usize, out: DevPtr, ldo: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_silu_mul(cp(g), ldg as i32, cp(u), ldu as i32, n as i32, t as i32, p(out), ldo as i32, s.raw()) };
    last_error("silu_mul")?;
    Ok(())
}

pub fn f32_to_bf16(x: DevPtr, ldi: usize, n: usize, t: usize, out: DevPtr, ldo: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_f32_to_bf16(cp(x), ldi as i32, n as i32, t as i32, p(out), ldo as i32, s.raw()) };
    last_error("f32_to_bf16")?;
    Ok(())
}

pub fn bf16_to_f32(x: DevPtr, n: usize, out: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_bf16_to_f32(cp(x), n as i32, p(out), s.raw()) };
    last_error("bf16_to_f32")?;
    Ok(())
}

pub fn fill_f32(x: DevPtr, v: f32, n: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_fill_f32(p(x), v, n as i64, s.raw()) };
    last_error("fill_f32")?;
    Ok(())
}

pub fn embed_streams(e: DevPtr, h: usize, ns: usize, t: usize, x: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_embed_streams(cp(e), h as i32, ns as i32, t as i32, p(x), s.raw()) };
    last_error("embed_streams")?;
    Ok(())
}

pub fn hc_act(d: DevPtr, ldd: usize, r: usize, ns: usize, t: usize, out: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_hc_act(cp(d), ldd as i32, r as i32, ns as i32, t as i32, p(out), s.raw()) };
    last_error("hc_act")?;
    Ok(())
}

pub fn hc_mix(u: DevPtr, xn: DevPtr, h: usize, ns: usize, t: usize, mixed: DevPtr, ldm: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_hc_mix(cp(u), cp(xn), h as i32, ns as i32, t as i32, p(mixed), ldm as i32, s.raw()) };
    last_error("hc_mix")?;
    Ok(())
}

pub fn hc_inject(x: DevPtr, y_f: Option<DevPtr>, y_b: Option<DevPtr>, ldy: usize, raw: DevPtr, ldr: usize, h: usize, ns: usize, t: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_hc_inject(p(x), opt::<f32>(y_f), opt::<ffi::Bf>(y_b), ldy as i32, cp(raw), ldr as i32, h as i32, ns as i32, t as i32, s.raw()) };
    last_error("hc_inject")?;
    Ok(())
}

pub fn add_streams(x: DevPtr, y: DevPtr, h: usize, ns: usize, t: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_add_streams(p(x), cp(y), h as i32, ns as i32, t as i32, s.raw()) };
    last_error("add_streams")?;
    Ok(())
}

/// Kernel copy (either side may be pinned host memory, addressed through UVA). 16-byte aligned pointers.
pub fn copy_raw(dst: *mut u8, src: *const u8, bytes: usize, s: &Stream) -> Result<()> {
    let rc = unsafe { ffi::moe_core_copy(dst as *mut std::ffi::c_void, src as *const std::ffi::c_void, bytes, s.raw()) };
    if rc != 0 {
        bail!("copy: misaligned pointers");
    }
    last_error("copy")?;
    Ok(())
}

/// Row-wise argmax of f32 [rows, ld] (first n columns) into `out` (device or pinned host memory, UVA).
pub fn argmax_rows(x: DevPtr, n: usize, ld: usize, rows: usize, out: *mut i32, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_argmax_rows(cp(x), n as i32, ld as i32, rows as i32, out, s.raw()) };
    last_error("argmax_rows")?;
    Ok(())
}

pub fn add2(x: DevPtr, a: DevPtr, b: Option<DevPtr>, n: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_add2(p(x), cp(a), opt::<f32>(b), n as i32, s.raw()) };
    last_error("add2")?;
    Ok(())
}

pub fn moe_combine(routed: DevPtr, shared: DevPtr, ldsh: usize, sg: DevPtr, ldsg: usize, h: usize, t: usize, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_moe_combine(p(routed), cp(shared), ldsh as i32, cp(sg), ldsg as i32, h as i32, t as i32, s.raw()) };
    last_error("moe_combine")?;
    Ok(())
}

pub fn router_topk(logits: DevPtr, ld: usize, t: usize, e: usize, k: usize, norm: bool, round_bf16: bool, ids: DevPtr, wts: DevPtr, s: &Stream) -> Result<()> {
    if e > 1024 || k > 64 {
        bail!("router_topk: unsupported E={e} K={k}");
    }
    unsafe { ffi::moe_core_router_topk(cp(logits), ld as i32, t as i32, e as i32, k as i32, norm as i32, round_bf16 as i32, p(ids), p(wts), s.raw()) };
    last_error("router_topk")?;
    Ok(())
}

pub fn ple_gate(keyn: DevPtr, qn: DevPtr, value: DevPtr, ldv: usize, h: usize, ns: usize, t: usize, gated: DevPtr, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_ple_gate(cp(keyn), cp(qn), cp(value), ldv as i32, h as i32, ns as i32, t as i32, p(gated), s.raw()) };
    last_error("ple_gate")?;
    Ok(())
}

pub struct ConvArgs {
    pub x: DevPtr,
    pub ldx: usize,
    pub t: usize,
    pub c: usize,
    pub w: DevPtr,
    pub k: usize,
    pub dil: usize,
    pub state: DevPtr,
    pub ring: usize,
    pub l: usize,
    pub keep: usize,
    pub zero_init: bool,
    pub out: DevPtr,
    pub ldo: usize,
    pub silu: bool,
    pub round_in: bool,
    /// if Some: device i64 holding `l` (CUDA-graph replay with a per-step position)
    pub dl: Option<DevPtr>,
}

pub fn conv1d(a: &ConvArgs, s: &Stream) -> Result<()> {
    if (a.k - 1) * a.dil > 16 || a.k > 8 {
        bail!("conv1d: state too long");
    }
    unsafe {
        ffi::moe_core_conv1d(
            cp(a.x),
            a.ldx as i32,
            a.t as i32,
            a.c as i32,
            cp(a.w),
            a.k as i32,
            a.dil as i32,
            p(a.state),
            a.ring as i32,
            a.l as i64,
            a.keep as i32,
            a.zero_init as i32,
            p(a.out),
            a.ldo as i32,
            a.silu as i32,
            a.round_in as i32,
            a.dl.map_or(std::ptr::null(), |d| d.as_ptr::<i64>()),
            s.raw(),
        )
    };
    last_error("conv1d")?;
    Ok(())
}

/// Round 3 multi-sequence decode: one sequence of a batched step (mirrors `BatchSeq` in cuda/common.cuh).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BatchSeq {
    /// sequence length before this step (position of the sequence's first row)
    pub l: i64,
    /// device pointer: the sequence's DeltaNet state rings (all linear layers)
    pub dn_state: u64,
    /// device pointer: the sequence's conv state rings (all linear layers)
    pub conv_state: u64,
    pub row0: i32,
    pub t: i32,
    pub keep: i32,
    pub zero: i32,
}

pub fn batch_seq_layout_ok() -> bool {
    unsafe { ffi::moe_core_batch_seq_size() as usize == std::mem::size_of::<BatchSeq>() }
}

/// Causal conv1d over several sequences: `bd` = device [nseq] BatchSeq, state = conv_state + layer_off floats.
pub fn conv1d_batch(x: DevPtr, ldx: usize, c: usize, w: DevPtr, k: usize, dil: usize, bd: DevPtr, nseq: usize, layer_off: usize, ring: usize, out: DevPtr, ldo: usize, silu: bool, round_in: bool, s: &Stream) -> Result<()> {
    if (k - 1) * dil > 16 || k > 8 {
        bail!("conv1d: state too long");
    }
    unsafe { ffi::moe_core_conv1d_batch(cp(x), ldx as i32, c as i32, cp(w), k as i32, dil as i32, cp(bd), nseq as i32, layer_off as i64, ring as i32, p(out), ldo as i32, silu as i32, round_in as i32, s.raw()) };
    last_error("conv1d_batch")?;
    Ok(())
}

/// Gated DeltaNet scan over several sequences (`ScanArgs` fields x/ldx/key_dim/a/b/ldab/a_log/dt_bias/out/ldo/
/// nk/nv/dk/dv are used; per-sequence rows, positions and states come from `bd`, state = dn_state + layer_off).
pub fn deltanet_scan_batch(a: &ScanArgs, bd: DevPtr, nseq: usize, layer_off: usize, s: &Stream) -> Result<()> {
    if a.dv < 32 || a.dv > 1024 || a.nv % a.nk != 0 {
        bail!("deltanet_scan: unsupported dims dv={} nk={} nv={}", a.dv, a.nk, a.nv);
    }
    let r = unsafe { ffi::moe_core_deltanet_scan_batch(cp(a.x), a.ldx as i32, a.key_dim as i32, cp(a.a), cp(a.b), a.ldab as i32, cp(a.a_log), cp(a.dt_bias), cp(bd), nseq as i32, layer_off as i64, a.ring as i32, p(a.out), a.ldo as i32, a.nk as i32, a.nv as i32, a.dk as i32, a.dv as i32, s.raw()) };
    last_error("deltanet_scan_batch")?;
    if r != 0 {
        bail!("deltanet_scan_batch: unsupported dk {}", a.dk);
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub struct ScanArgs {
    pub x: DevPtr,
    pub ldx: usize,
    pub key_dim: usize,
    pub a: DevPtr,
    pub b: DevPtr,
    pub ldab: usize,
    pub a_log: DevPtr,
    pub dt_bias: DevPtr,
    pub state: DevPtr,
    pub ring: usize,
    pub l: usize,
    pub keep: usize,
    pub zero_init: bool,
    pub out: DevPtr,
    pub ldo: usize,
    pub t: usize,
    pub nk: usize,
    pub nv: usize,
    pub dk: usize,
    pub dv: usize,
    /// if Some: device i64 holding `l`
    pub dl: Option<DevPtr>,
}

pub fn deltanet_scan(a: &ScanArgs, s: &Stream) -> Result<()> {
    if a.dv < 32 || a.dv > 1024 || a.nv % a.nk != 0 {
        bail!("deltanet_scan: unsupported dims dv={} nk={} nv={}", a.dv, a.nk, a.nv);
    }
    let r = unsafe {
        ffi::moe_core_deltanet_scan(
            cp(a.x),
            a.ldx as i32,
            a.key_dim as i32,
            cp(a.a),
            cp(a.b),
            a.ldab as i32,
            cp(a.a_log),
            cp(a.dt_bias),
            p(a.state),
            a.ring as i32,
            a.l as i64,
            a.keep as i32,
            a.zero_init as i32,
            p(a.out),
            a.ldo as i32,
            a.t as i32,
            a.nk as i32,
            a.nv as i32,
            a.dk as i32,
            a.dv as i32,
            a.dl.map_or(std::ptr::null(), |d| d.as_ptr::<i64>()),
            s.raw(),
        )
    };
    if r != 0 {
        bail!("deltanet_scan: unsupported key head dim {}", a.dk);
    }
    last_error("deltanet_scan")?;
    Ok(())
}

// ------------------------------------------------------------------ fused decode kernels (fused.cu)

/// One output of a multi-segment GEMV: y[t * ldy + row] (f32, or bf16 when `bf16_out`).
#[derive(Clone, Copy)]
pub struct Seg {
    pub w: LinW,
    pub y: DevPtr,
    pub ldy: usize,
    pub bf16_out: bool,
}

/// Input prologue of `gemv_multi` (computed per block into shared memory).
#[derive(Clone, Copy)]
pub enum Pro {
    None,
    /// x = bf(bf(silu(bf(g))) * bf(u)), g/u f32 with row stride ld
    SiluMul { g: DevPtr, u: DevPtr, ld: usize },
    /// DeltaNet gated RMSNorm per group of d: x = bf(bf(w * bf(bf(core) * rs)) * act(bf(z)))
    GatedNorm { core: DevPtr, z: DevPtr, ld: usize, w: DevPtr, d: usize, eps: f32, sigmoid: bool },
}

/// Several GEMVs sharing the same input (all `cols` equal) in one launch. Returns Ok(false) when the fused
/// kernel does not support the shape (T > 8, smem too large): the caller must fall back.
pub fn gemv_multi(segs: &[Seg], x: Option<DevPtr>, ldx: usize, t: usize, pro: Pro, s: &Stream) -> Result<bool> {
    let w: Vec<LinW> = segs.iter().map(|g| g.w).collect();
    let y: Vec<*mut std::ffi::c_void> = segs.iter().map(|g| p::<std::ffi::c_void>(g.y)).collect();
    let ldy: Vec<i32> = segs.iter().map(|g| g.ldy as i32).collect();
    let yb: Vec<i32> = segs.iter().map(|g| g.bf16_out as i32).collect();
    let xp = x.map(|v| cp::<ffi::Bf>(v)).unwrap_or(std::ptr::null());
    let (pm, pa, pb, pld, pw, pd, peps, psig) = match pro {
        Pro::None => (0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), 0, 0.0, 0),
        Pro::SiluMul { g, u, ld } => (1, cp(g), cp(u), ld as i32, std::ptr::null(), 0, 0.0, 0),
        Pro::GatedNorm { core, z, ld, w, d, eps, sigmoid } => (2, cp(core), cp(z), ld as i32, cp(w), d as i32, eps, sigmoid as i32),
    };
    let rc = unsafe {
        ffi::moe_core_gemv_multi(w.as_ptr(), y.as_ptr(), ldy.as_ptr(), yb.as_ptr(), segs.len() as i32, xp, ldx as i32, t as i32, pm, pa, pb, pld, pw, pd, peps, psig, s.raw())
    };
    last_error("gemv_multi")?;
    Ok(rc == 0)
}

/// Hyper-connection silu(down/S) -> up -> sigmoid gated mean (one launch). Ok(false) = unsupported shape.
pub fn hc_up_mix(up: &LinW, d: DevPtr, ldd: usize, r: usize, xn: DevPtr, h: usize, ns: usize, t: usize, mixed: DevPtr, ldm: usize, s: &Stream) -> Result<bool> {
    let rc = unsafe { ffi::moe_core_hc_up_mix(*up, cp(d), ldd as i32, r as i32, cp(xn), h as i32, ns as i32, t as i32, p(mixed), ldm as i32, s.raw()) };
    last_error("hc_up_mix")?;
    Ok(rc == 0)
}

/// [MoE combine] + hyper-connection inject + optional next grouped RMSNorm (one launch).
pub struct InjectArgs {
    pub x: DevPtr,
    pub y_f: Option<DevPtr>,
    pub y_b: Option<DevPtr>,
    pub ldy: usize,
    /// (shared expert output f32 [T, ldsh], shared gate logit f32 [T, ldsg])
    pub shared: Option<(DevPtr, usize, DevPtr, usize)>,
    pub raw: DevPtr,
    pub ldr: usize,
    pub h: usize,
    pub ns: usize,
    pub t: usize,
    /// (norm weight [ns*h], eps, xn out bf16 [T, ns*h])
    pub norm: Option<(DevPtr, f32, DevPtr)>,
}

pub fn hc_inject_norm(a: &InjectArgs, s: &Stream) -> Result<()> {
    let (sh, ldsh, sg, ldsg) = match a.shared {
        Some((sh, l1, sg, l2)) => (cp(sh), l1 as i32, cp(sg), l2 as i32),
        None => (std::ptr::null(), 0, std::ptr::null(), 0),
    };
    let (nw, eps, xn) = match a.norm {
        Some((w, e, o)) => (cp(w), e, p(o)),
        None => (std::ptr::null(), 0.0, std::ptr::null_mut()),
    };
    unsafe {
        ffi::moe_core_hc_inject_norm(p(a.x), a.y_f.map(cp).unwrap_or(std::ptr::null()), a.y_b.map(cp).unwrap_or(std::ptr::null()), a.ldy as i32, sh, ldsh, sg, ldsg, cp(a.raw), a.ldr as i32, a.h as i32, a.ns as i32, a.t as i32, nw, eps, xn, s.raw())
    };
    last_error("hc_inject_norm")?;
    Ok(())
}

// ------------------------------------------------------------------ FP8 tensor-core GEMM (prefill)

/// Block-quantized activations: fp8 [m, k] (row stride `ldq` bytes) + f32 scales [m, k/128] (row stride `lds`).
#[derive(Clone, Copy, Debug)]
pub struct Q8 {
    pub q: DevPtr,
    pub ldq: usize,
    pub s: DevPtr,
    pub lds: usize,
}

impl Q8 {
    /// Bytes needed for `m` rows of width `k` (data + scales), laid out [data][scales].
    pub fn bytes(m: usize, k: usize) -> usize {
        m * k + m * k.div_ceil(128) * 4 + 256
    }
    /// View over a buffer of at least `bytes(m, k)` bytes.
    pub fn view(buf: DevPtr, m: usize, k: usize) -> Self {
        let data = (m * k).div_ceil(256) * 256;
        Q8 { q: buf, ldq: k, s: buf.offset(data), lds: k / 128 }
    }
    pub fn offset_rows(&self, r: usize) -> Self {
        Q8 { q: self.q.offset(r * self.ldq), ldq: self.ldq, s: self.s.offset(r * self.lds * 4), lds: self.lds }
    }
}

/// True when `w` can run on the FP8 tensor-core path (FP8 block weight, K multiple of 128).
pub fn g8_ok(w: &LinW) -> bool {
    w.fmt == ffi::FMT_FP8 && w.cols % 128 == 0
}

/// x bf16 [m, k] (row stride ldx elements; row r read from gather[r] if given) -> q.
pub fn quant_rows(x: DevPtr, ldx: usize, gather: Option<DevPtr>, m: usize, k: usize, q: &Q8, s: &Stream) -> Result<()> {
    let r = unsafe { ffi::moe_core_quant_rows(cp(x), ldx as i32, opt::<i32>(gather), m as i32, k as i32, p(q.q), q.ldq as i32, p(q.s), q.lds as i32, s.raw()) };
    if r != 0 {
        bail!("quant_rows: unsupported shape k={k} ldx={ldx}");
    }
    last_error("quant_rows")?;
    Ok(())
}

pub fn gemm8(a: &ffi::G8Args, mtiles: usize, s: &Stream) -> Result<()> {
    let r = unsafe { ffi::moe_core_gemm8(a, mtiles as i32, s.raw()) };
    if r != 0 {
        bail!("gemm8: unsupported args (code {r}, mode {}, n {}, k {})", a.mode, a.n, a.k);
    }
    last_error("gemm8")?;
    Ok(())
}

pub fn g8_bm(mode: i32) -> usize {
    unsafe { ffi::moe_core_g8_bm(mode) as usize }
}

fn g8_set(w0: &LinW, w1: Option<&LinW>) -> ffi::G8Set {
    ffi::G8Set { w0: w0.w as *const u8, s0: w0.s, w1: w1.map(|w| w.w as *const u8).unwrap_or(std::ptr::null()), s1: w1.map(|w| w.s).unwrap_or(std::ptr::null()) }
}

/// y f32 [m, w.rows] (+)= dequant(a) . W^T on the FP8 tensor cores.
pub fn gemm8_f32(w: &LinW, a: &Q8, m: usize, y: DevPtr, ldy: usize, acc: bool, s: &Stream) -> Result<()> {
    let g = ffi::G8Args {
        a: cp(a.q),
        lda: a.ldq as i32,
        sa: cp(a.s),
        ldsa: a.lds as i32,
        m: m as i32,
        n: w.rows,
        k: w.cols,
        set: g8_set(w, None),
        mode: ffi::G8_F32,
        y: p(y),
        ldy: ldy as i32,
        accumulate: acc as i32,
        ..Default::default()
    };
    gemm8(&g, m.div_ceil(g8_bm(ffi::G8_F32)), s)
}

/// h = silu(gate . a) * (up . a), quantized into `h` (fp8 [m, gate.rows] + scales).
pub fn gemm8_silu(gate: &LinW, up: &LinW, a: &Q8, m: usize, h: &Q8, s: &Stream) -> Result<()> {
    let g = ffi::G8Args {
        a: cp(a.q),
        lda: a.ldq as i32,
        sa: cp(a.s),
        ldsa: a.lds as i32,
        m: m as i32,
        n: gate.rows,
        k: gate.cols,
        set: g8_set(gate, Some(up)),
        mode: ffi::G8_SILU_Q,
        hq: p(h.q),
        ldh: h.ldq as i32,
        hs: p(h.s),
        ldhs: h.lds as i32,
        ..Default::default()
    };
    gemm8(&g, m.div_ceil(g8_bm(ffi::G8_SILU_Q)), s)
}

/// `linear` for prefill: FP8 tensor-core path when `w` supports it (x quantized into `qbuf`), else `linear`.
pub fn linear_q8(w: &LinW, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, t: usize, acc: bool, qbuf: DevPtr, s: &Stream) -> Result<()> {
    if t > 8 && g8_ok(w) && ldx % 4 == 0 {
        let q = Q8::view(qbuf, t, w.cols as usize);
        quant_rows(x, ldx, None, t, w.cols as usize, &q, s)?;
        gemm8_f32(w, &q, t, y, ldy, acc, s)
    } else {
        linear(w, x, ldx, y, ldy, t, acc, s)
    }
}

/// Top-1 softmax probability of one f32 row (written to `out`, host-visible pinned memory or device).
pub fn maxprob(x: DevPtr, n: usize, out: *mut f32, s: &Stream) -> Result<()> {
    unsafe { ffi::moe_core_maxprob(cp(x), n as i32, out, s.raw()) };
    last_error("maxprob")?;
    Ok(())
}
