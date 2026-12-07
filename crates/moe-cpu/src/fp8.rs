//! FP8 E4M3 (fn variant: no inf, NaN = 0x7F/0xFF, max 448) helpers.
use std::sync::OnceLock;

/// Exact decode of one E4M3 byte.
pub fn fp8_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 0xF && (b & 7) == 7 {
        return f32::NAN;
    }
    if e == 0 { s * (m / 8.0) * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

pub fn fp8_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            *v = fp8_to_f32(i as u8);
        }
        t
    })
}

/// Round-to-nearest encode (saturating at ±448).
pub fn f32_to_fp8(x: f32) -> u8 {
    let t = fp8_table();
    let a = x.abs().min(448.0);
    // codes 0..=126 are monotonically increasing magnitudes
    let (mut lo, mut hi) = (0usize, 126usize);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= a { lo = mid } else { hi = mid }
    }
    let c = if (a - t[lo]) <= (t[hi] - a) { lo } else { hi };
    let c = c as u8;
    if x.is_sign_negative() && c != 0 { c | 0x80 } else { c }
}

/// Dequantize a whole block-scaled FP8 matrix to f32 (row-major).
///
/// # Safety
/// `m` must describe valid readable memory.
pub unsafe fn dequant_matrix(m: &moe_api::Fp8MatHost) -> Vec<f32> {
    let (rows, cols) = (m.rows as usize, m.cols as usize);
    let nb = cols.div_ceil(moe_api::BLOCK);
    let t = fp8_table();
    let data = unsafe { std::slice::from_raw_parts(m.data, rows * cols) };
    let sc = unsafe { std::slice::from_raw_parts(m.scale_inv, m.scale_count()) };
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let srow = &sc[(r / moe_api::BLOCK) * nb..];
        for c in 0..cols {
            out[r * cols + c] = t[data[r * cols + c] as usize] * srow[c / moe_api::BLOCK];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_all_codes() {
        for b in 0..=255u8 {
            if b & 0x7F == 0x7F {
                continue;
            }
            let v = fp8_to_f32(b);
            let e = f32_to_fp8(v);
            assert_eq!(fp8_to_f32(e), v, "code {b:#x}");
        }
        assert_eq!(fp8_to_f32(0x7E), 448.0);
        assert_eq!(fp8_to_f32(0x01), 2f32.powi(-9));
    }
    /// The bit trick used by the AVX2 FP8-direct kernel and the CUDA reference kernel.
    #[test]
    fn f16_bit_trick_matches() {
        for b in 0..=255u8 {
            if b & 0x7F == 0x7F {
                continue;
            }
            let h = (((b as u16) & 0x80) << 8) | (((b as u16) & 0x7F) << 7);
            let v = half::f16::from_bits(h).to_f32() * 256.0;
            assert_eq!(v, fp8_to_f32(b), "code {b:#x}");
        }
    }
}
