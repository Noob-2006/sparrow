//! Loading the full-attention weights of one layer from a `WeightSource`.
//! q_proj [8192,2048] (per head 256 q rows then 256 gate rows), k_proj/v_proj [512,2048],
//! indexer.index_qk_proj [640,2048] are fused row-wise into one [9856,2048] matrix so a decode step needs
//! a single GEMV; o_proj [2048,4096] separate. BF16 checkpoint weights are converted to FP8 128x128-block
//! at load when `dense_fp8` (default), FP8 checkpoint weights (+ weight_scale_inv) are used as-is.
use crate::fp8::{quantize_block, Fp8Mat};
use anyhow::{anyhow, bail, Result};
use half::bf16;
use moe_api::{DType, DevPtr, DeviceBuffer, Stream, WeightSource};

/// Host copy of a linear layer.
#[derive(Clone)]
pub enum HostLinear {
    Bf16 { rows: usize, cols: usize, w: Vec<bf16> },
    Fp8(Fp8Mat),
}
impl HostLinear {
    pub fn rows(&self) -> usize {
        match self {
            HostLinear::Bf16 { rows, .. } => *rows,
            HostLinear::Fp8(m) => m.rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            HostLinear::Bf16 { cols, .. } => *cols,
            HostLinear::Fp8(m) => m.cols,
        }
    }
    /// Dequantised f32 weights.
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            HostLinear::Bf16 { w, .. } => w.iter().map(|v| v.to_f32()).collect(),
            HostLinear::Fp8(m) => m.dequant(),
        }
    }
    fn to_fp8(&self) -> Fp8Mat {
        match self {
            HostLinear::Fp8(m) => m.clone(),
            HostLinear::Bf16 { rows, cols, w } => {
                let f: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
                quantize_block(*rows, *cols, &f)
            }
        }
    }
    /// Row-wise concatenation (all parts must share cols; rows multiple of 128 for FP8).
    pub fn concat(parts: &[HostLinear], fp8: bool) -> HostLinear {
        let cols = parts[0].cols();
        let rows: usize = parts.iter().map(|p| p.rows()).sum();
        if fp8 {
            let mut data = Vec::with_capacity(rows * cols);
            let mut scale = Vec::new();
            for p in parts {
                assert_eq!(p.cols(), cols);
                assert_eq!(p.rows() % 128, 0);
                let m = p.to_fp8();
                data.extend_from_slice(&m.data);
                scale.extend_from_slice(&m.scale);
            }
            HostLinear::Fp8(Fp8Mat { rows, cols, data, scale })
        } else {
            let mut w = Vec::with_capacity(rows * cols);
            for p in parts {
                match p {
                    HostLinear::Bf16 { w: pw, .. } => w.extend_from_slice(pw),
                    HostLinear::Fp8(m) => w.extend(m.dequant().iter().map(|&v| bf16::from_f32(v))),
                }
            }
            HostLinear::Bf16 { rows, cols, w }
        }
    }
}

pub fn read_linear(ws: &dyn WeightSource, name: &str) -> Result<HostLinear> {
    let t = ws.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    if t.shape.len() != 2 {
        bail!("{name}: expected 2-D, got {:?}", t.shape);
    }
    let (rows, cols) = (t.shape[0], t.shape[1]);
    match t.dtype {
        DType::BF16 => Ok(HostLinear::Bf16 { rows, cols, w: pod_vec(t.bytes) }),
        DType::F8E4M3 => {
            let sname = name.strip_suffix("weight").map(|p| format!("{p}weight_scale_inv")).unwrap_or_default();
            let s = ws.tensor(&sname).ok_or_else(|| anyhow!("missing {sname}"))?;
            if s.dtype != DType::F32 {
                bail!("{sname}: expected F32");
            }
            Ok(HostLinear::Fp8(Fp8Mat { rows, cols, data: t.bytes.to_vec(), scale: pod_vec(s.bytes) }))
        }
        d => bail!("{name}: unsupported dtype {d:?}"),
    }
}

pub fn read_vec_bf16(ws: &dyn WeightSource, name: &str) -> Result<Vec<bf16>> {
    let t = ws.tensor(name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
    match t.dtype {
        DType::BF16 => Ok(pod_vec(t.bytes)),
        DType::F32 => Ok(pod_vec::<f32>(t.bytes).iter().map(|&v| bf16::from_f32(v)).collect()),
        d => bail!("{name}: unsupported dtype {d:?}"),
    }
}

/// Host weights of one full-attention layer (fused).
#[derive(Clone)]
pub struct HostAttnWeights {
    pub qkvi: HostLinear,
    pub o: HostLinear,
    pub q_norm: Vec<bf16>,
    pub k_norm: Vec<bf16>,
    pub iq_norm: Vec<bf16>,
    pub ik_norm: Vec<bf16>,
}

pub fn read_layer(ws: &dyn WeightSource, prefix: &str, dense_fp8: bool) -> Result<HostAttnWeights> {
    let q = read_linear(ws, &format!("{prefix}q_proj.weight"))?;
    let k = read_linear(ws, &format!("{prefix}k_proj.weight"))?;
    let v = read_linear(ws, &format!("{prefix}v_proj.weight"))?;
    let i = read_linear(ws, &format!("{prefix}indexer.index_qk_proj.weight"))?;
    let o = read_linear(ws, &format!("{prefix}o_proj.weight"))?;
    let any_fp8 = [&q, &k, &v, &i].iter().any(|l| matches!(l, HostLinear::Fp8(_)));
    let qkvi = HostLinear::concat(&[q, k, v, i], dense_fp8 || any_fp8);
    let o = if dense_fp8 && !matches!(o, HostLinear::Fp8(_)) { HostLinear::Fp8(o.to_fp8()) } else { o };
    if qkvi.rows() != 9856 || qkvi.cols() != 2048 || o.rows() != 2048 || o.cols() != 4096 {
        bail!("unexpected attention geometry under {prefix}");
    }
    Ok(HostAttnWeights {
        qkvi,
        o,
        q_norm: read_vec_bf16(ws, &format!("{prefix}q_norm.weight"))?,
        k_norm: read_vec_bf16(ws, &format!("{prefix}k_norm.weight"))?,
        iq_norm: read_vec_bf16(ws, &format!("{prefix}indexer.q_layernorm.weight"))?,
        ik_norm: read_vec_bf16(ws, &format!("{prefix}indexer.k_layernorm.weight"))?,
    })
}

/// Device copy of a linear layer.
pub struct DevLinear {
    pub data: DeviceBuffer,
    pub scale: Option<DeviceBuffer>,
    pub rows: usize,
    pub cols: usize,
}
impl DevLinear {
    pub fn upload(h: &HostLinear, s: &Stream) -> Result<Self> {
        Ok(match h {
            HostLinear::Bf16 { rows, cols, w } => {
                let d = DeviceBuffer::new(w.len() * 2)?;
                d.upload(bytemuck::cast_slice(w), s)?;
                Self { data: d, scale: None, rows: *rows, cols: *cols }
            }
            HostLinear::Fp8(m) => {
                let d = DeviceBuffer::new(m.data.len())?;
                d.upload(&m.data, s)?;
                let sc = DeviceBuffer::new(m.scale.len() * 4)?;
                sc.upload(bytemuck::cast_slice(&m.scale), s)?;
                Self { data: d, scale: Some(sc), rows: m.rows, cols: m.cols }
            }
        })
    }
    pub fn bytes(&self) -> usize {
        self.data.len() + self.scale.as_ref().map_or(0, |s| s.len())
    }
    /// Y[t*ldy + r] = sum_c W[r][c] X[t][c]  (bf16 in/out, fp32 accumulate)
    pub fn run(&self, x: DevPtr, t: usize, y: DevPtr, ldy: usize, s: &Stream) -> Result<()> {
        let rc = unsafe {
            crate::ffi::moe_kv_linear(
                self.data.ptr().as_ptr(),
                self.scale.as_ref().map_or(std::ptr::null(), |b| b.ptr().as_ptr()),
                self.rows as i32,
                self.cols as i32,
                self.scale.is_some() as i32,
                x.as_ptr(),
                t as i32,
                y.as_mut_ptr(),
                ldy as i32,
                s.raw(),
            )
        };
        crate::ffi::ck(rc, "moe_kv_linear")
    }
}

pub struct DevAttnWeights {
    pub qkvi: DevLinear,
    pub o: DevLinear,
    pub norms: DeviceBuffer, // q_norm[256] k_norm[256] iq_norm[128] ik_norm[128] bf16
}
impl DevAttnWeights {
    pub fn upload(h: &HostAttnWeights, s: &Stream) -> Result<Self> {
        let mut n: Vec<bf16> = Vec::with_capacity(768);
        n.extend_from_slice(&h.q_norm);
        n.extend_from_slice(&h.k_norm);
        n.extend_from_slice(&h.iq_norm);
        n.extend_from_slice(&h.ik_norm);
        let norms = DeviceBuffer::new(n.len() * 2)?;
        norms.upload(bytemuck::cast_slice(&n), s)?;
        let r = Self { qkvi: DevLinear::upload(&h.qkvi, s)?, o: DevLinear::upload(&h.o, s)?, norms };
        s.synchronize()?;
        Ok(r)
    }
    pub fn q_norm(&self) -> DevPtr {
        self.norms.ptr()
    }
    pub fn k_norm(&self) -> DevPtr {
        self.norms.ptr().offset(512)
    }
    pub fn iq_norm(&self) -> DevPtr {
        self.norms.ptr().offset(1024)
    }
    pub fn ik_norm(&self) -> DevPtr {
        self.norms.ptr().offset(1280)
    }
    pub fn bytes(&self) -> usize {
        self.qkvi.bytes() + self.o.bytes() + self.norms.len()
    }
}

/// Copy raw little-endian bytes into a typed vector (no alignment requirement on the source).
pub fn pod_vec<T: bytemuck::Pod>(b: &[u8]) -> Vec<T> {
    let n = b.len() / std::mem::size_of::<T>();
    let mut v = vec![T::zeroed(); n];
    bytemuck::cast_slice_mut::<T, u8>(&mut v).copy_from_slice(&b[..n * std::mem::size_of::<T>()]);
    v
}
