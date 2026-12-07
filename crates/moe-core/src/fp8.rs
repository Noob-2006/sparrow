//! Host-side FP8 E4M3 (OCP "fn" variant, max 448, no inf) encode/decode and block quantization.
use std::sync::OnceLock;

fn decode_raw(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0x0f) as i32;
    let m = (b & 0x07) as f32;
    if e == 0x0f && (b & 0x07) == 0x07 {
        return f32::NAN;
    }
    if e == 0 {
        s * m / 8.0 * 2f32.powi(-6)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

pub fn table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = decode_raw(i as u8);
        }
        t
    })
}

#[inline]
pub fn fp8_to_f32(b: u8) -> f32 {
    table()[b as usize]
}

/// Round-to-nearest-even, saturating to +-448 (like `__NV_SATFINITE`).
pub fn f32_to_fp8(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0 };
    let a = v.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    let t = table();
    // positive codes 0x00..=0x7e are monotonically increasing
    let (mut lo, mut hi) = (0usize, 0x7eusize);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (dl, dh) = (a - t[lo], t[hi] - a);
    let code = if dl < dh {
        lo
    } else if dh < dl {
        hi
    } else if lo % 2 == 0 {
        lo
    } else {
        hi
    };
    sign | code as u8
}

/// Quantize a row-major f32 matrix [rows, cols] into FP8 with 128x128 block scales (scale_inv = amax/448).
pub fn quantize_block(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let nbr = rows.div_ceil(128);
    let nbc = cols.div_ceil(128);
    let mut scales = vec![0f32; nbr * nbc];
    let mut q = vec![0u8; rows * cols];
    for br in 0..nbr {
        for bc in 0..nbc {
            let mut amax = 0f32;
            for r in br * 128..((br + 1) * 128).min(rows) {
                for c in bc * 128..((bc + 1) * 128).min(cols) {
                    amax = amax.max(w[r * cols + c].abs());
                }
            }
            let sinv = amax.max(1e-12) / 448.0;
            scales[br * nbc + bc] = sinv;
            for r in br * 128..((br + 1) * 128).min(rows) {
                for c in bc * 128..((bc + 1) * 128).min(cols) {
                    q[r * cols + c] = f32_to_fp8(w[r * cols + c] / sinv);
                }
            }
        }
    }
    (q, scales)
}

/// Dequantize FP8 block matrix to f32 (reference / tests).
pub fn dequantize_block(q: &[u8], s: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let nbc = cols.div_ceil(128);
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = fp8_to_f32(q[r * cols + c]) * s[(r / 128) * nbc + c / 128];
        }
    }
    out
}

pub fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect()
}

pub fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&half::bf16::from_f32(*x).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fp8_roundtrip() {
        for b in 0u8..=255 {
            let v = fp8_to_f32(b);
            if v.is_nan() {
                continue;
            }
            let back = f32_to_fp8(v);
            assert_eq!(fp8_to_f32(back), v, "code {b:#x}");
        }
        assert_eq!(fp8_to_f32(f32_to_fp8(1000.0)), 448.0);
        assert_eq!(fp8_to_f32(f32_to_fp8(-0.3)), -0.3125 + 0.0); // nearest e4m3 to 0.3 is 0.3125? (0.28125/0.3125)
    }
}
