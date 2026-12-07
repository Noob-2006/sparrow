//! FP8 E4M3 (fn variant, as torch.float8_e4m3fn) decoding and the scaled fp8 -> bf16 lookup table.
use half::bf16;

/// Exact value of an E4M3FN byte.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 0x7) as i32;
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    if e == 0 {
        sign * (m as f32 / 8.0) * 2f32.powi(-6)
    } else {
        sign * (1.0 + m as f32 / 8.0) * 2f32.powi(e - 7)
    }
}

/// 256-entry table: byte -> bf16(fp8 * scale). Matches `rows.to(scale.dtype) * scale` of transformers'
/// `FP8Embedding` (the product is computed in f32 and rounded to bf16 RNE; the scale is bf16-exact).
pub fn scaled_lut(scale: f32) -> [bf16; 256] {
    let mut t = [bf16::ZERO; 256];
    for (i, v) in t.iter_mut().enumerate() {
        *v = bf16::from_f32(e4m3_to_f32(i as u8) * scale);
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_values() {
        assert_eq!(e4m3_to_f32(0x00), 0.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0xFE), -448.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        assert!(e4m3_to_f32(0x7F).is_nan());
    }
}
