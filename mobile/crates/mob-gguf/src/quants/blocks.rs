//! Block structs (byte-compatible with ggml-common.h) and activation quantizers.
use half::f16;

pub const QK_K: usize = 256;
pub const QK8_0: usize = 32;

#[inline(always)]
pub fn f16_to_f32(b: u16) -> f32 {
    f16::from_bits(b).to_f32()
}
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}
#[inline(always)]
pub fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
#[inline(always)]
pub fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// ggml `block_q8_K`: activation format for K- and IQ-quants.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
}
const _: () = assert!(std::mem::size_of::<BlockQ8K>() == 292);

impl Default for BlockQ8K {
    fn default() -> Self {
        BlockQ8K { d: 0.0, qs: [0; QK_K], bsums: [0; 16] }
    }
}

/// ggml `block_q8_0`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; QK8_0],
}
const _: () = assert!(std::mem::size_of::<BlockQ8_0>() == 34);

/// ggml `nearest_int` (round half to even for |x| < 2^22).
#[inline(always)]
pub fn nearest_int(f: f32) -> i32 {
    let val = f + 12582912.0f32;
    let i = val.to_bits() as i32;
    (i & 0x007fffff) - 0x00400000
}

/// `quantize_row_q8_K_ref` (ggml-quants.c), bit-exact.
pub fn quantize_row_q8k(x: &[f32], y: &mut [BlockQ8K]) {
    assert_eq!(x.len(), y.len() * QK_K);
    for (b, xb) in y.iter_mut().zip(x.chunks_exact(QK_K)) {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            b.d = 0.0;
            b.qs = [0; QK_K];
            b.bsums = [0; 16];
            continue;
        }
        let iscale = -127.0f32 / max;
        for j in 0..QK_K {
            let v = nearest_int(iscale * xb[j]);
            b.qs[j] = v.min(127) as i8;
        }
        for j in 0..QK_K / 16 {
            let mut s = 0i32;
            for k in 0..16 {
                s += b.qs[j * 16 + k] as i32;
            }
            b.bsums[j] = s as i16;
        }
        b.d = 1.0 / iscale;
    }
}

/// `quantize_row_q8_0_ref` (ggml-quants.c), bit-exact (roundf = half away from zero).
pub fn quantize_row_q8_0(x: &[f32], y: &mut [BlockQ8_0]) {
    assert_eq!(x.len(), y.len() * QK8_0);
    for (b, xb) in y.iter_mut().zip(x.chunks_exact(QK8_0)) {
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        b.d = f16::from_f32(d).to_bits();
        for j in 0..QK8_0 {
            b.qs[j] = (xb[j] * id).round() as i8;
        }
    }
}

/// Quantized activations for one row (one token) in the format a weight type's dot product expects.
#[derive(Clone)]
pub enum QAct {
    F32(Vec<f32>),
    Q8K(Vec<BlockQ8K>),
    Q80(Vec<BlockQ8_0>),
}

impl QAct {
    pub fn quantize(vec_dot_type: crate::QType, x: &[f32]) -> QAct {
        match vec_dot_type {
            crate::QType::Q8_K => {
                let mut v = vec![BlockQ8K::default(); x.len() / QK_K];
                quantize_row_q8k(x, &mut v);
                QAct::Q8K(v)
            }
            crate::QType::Q8_0 => {
                let mut v = vec![BlockQ8_0::default(); x.len() / QK8_0];
                quantize_row_q8_0(x, &mut v);
                QAct::Q80(v)
            }
            _ => QAct::F32(x.to_vec()),
        }
    }
    /// Re-quantize into existing storage (no allocation if the variant and size match).
    pub fn requantize(&mut self, vec_dot_type: crate::QType, x: &[f32]) {
        match (vec_dot_type, &mut *self) {
            (crate::QType::Q8_K, QAct::Q8K(v)) if v.len() * QK_K == x.len() => quantize_row_q8k(x, v),
            (crate::QType::Q8_0, QAct::Q80(v)) if v.len() * QK8_0 == x.len() => quantize_row_q8_0(x, v),
            (t, QAct::F32(v)) if t.vec_dot_type_is_f32() && v.len() == x.len() => v.copy_from_slice(x),
            _ => *self = QAct::quantize(vec_dot_type, x),
        }
    }
    pub fn as_ptr(&self) -> *const u8 {
        match self {
            QAct::F32(v) => v.as_ptr() as *const u8,
            QAct::Q8K(v) => v.as_ptr() as *const u8,
            QAct::Q80(v) => v.as_ptr() as *const u8,
        }
    }
}

impl crate::QType {
    fn vec_dot_type_is_f32(self) -> bool {
        !matches!(self, crate::QType::Q8_K | crate::QType::Q8_0)
    }
}
