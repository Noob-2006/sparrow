//! Host-side FP8 E4M3 / BF16 helpers and 128x128 block quantisation of dense weights.
use half::bf16;
use std::sync::OnceLock;

fn table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let s = if i & 0x80 != 0 { -1.0 } else { 1.0 };
            let e = ((i >> 3) & 0xF) as i32;
            let m = (i & 7) as f32;
            *v = if e == 15 && (i & 7) == 7 {
                f32::NAN
            } else if e == 0 {
                s * m / 8.0 * 2f32.powi(-6)
            } else {
                s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
            };
        }
        t
    })
}

#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    table()[b as usize]
}

/// Round-to-nearest-even, saturating to +-448 (matches __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3)).
pub fn f32_to_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a >= 448.0 {
        return sign | 0x7E;
    }
    let t = table();
    // positive finite codes 0..=0x7E are monotonically increasing
    let (mut lo, mut hi) = (0usize, 0x7Eusize);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= a {
            lo = mid
        } else {
            hi = mid
        }
    }
    let (vl, vh) = (t[lo], t[hi]);
    let code = if a - vl < vh - a {
        lo
    } else if a - vl > vh - a {
        hi
    } else if lo & 1 == 0 {
        lo
    } else {
        hi
    };
    sign | code as u8
}

#[inline]
pub fn round_bf16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

/// FP8 block-quantised matrix (row-major [rows, cols], scale_inv[(r/128)*ceil(cols/128)+c/128]).
#[derive(Clone)]
pub struct Fp8Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub scale: Vec<f32>,
}
impl Fp8Mat {
    pub fn get(&self, r: usize, c: usize) -> f32 {
        let ncb = self.cols.div_ceil(128);
        e4m3_to_f32(self.data[r * self.cols + c]) * self.scale[(r / 128) * ncb + c / 128]
    }
    pub fn dequant(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[r * self.cols + c] = self.get(r, c);
            }
        }
        out
    }
}

/// Quantise a BF16 (or f32) matrix to FP8 E4M3 with 128x128 block scales (scale = amax/448).
pub fn quantize_block(rows: usize, cols: usize, w: &[f32]) -> Fp8Mat {
    assert_eq!(w.len(), rows * cols);
    let (nrb, ncb) = (rows.div_ceil(128), cols.div_ceil(128));
    let mut scale = vec![1f32; nrb * ncb];
    for rb in 0..nrb {
        for cb in 0..ncb {
            let mut m = 0f32;
            for r in rb * 128..((rb + 1) * 128).min(rows) {
                for c in cb * 128..((cb + 1) * 128).min(cols) {
                    m = m.max(w[r * cols + c].abs());
                }
            }
            scale[rb * ncb + cb] = if m > 0.0 { m / 448.0 } else { 1.0 };
        }
    }
    let mut data = vec![0u8; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            data[r * cols + c] = f32_to_e4m3(w[r * cols + c] / scale[(r / 128) * ncb + c / 128]);
        }
    }
    Fp8Mat { rows, cols, data, scale }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e4m3_roundtrip() {
        for i in 0..=0x7Eu8 {
            let v = e4m3_to_f32(i);
            assert_eq!(f32_to_e4m3(v), i, "code {i:#x} value {v}");
            assert_eq!(f32_to_e4m3(-v), if i == 0 { 0x80 } else { i | 0x80 });
        }
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f32_to_e4m3(1000.0), 0x7E);
        // midpoint between 1.0 (0x38) and 1.125 (0x39) rounds to even (0x38)
        assert_eq!(f32_to_e4m3(1.0625), 0x38);
        assert_eq!(f32_to_e4m3(1.1875), 0x3A);
    }
}
