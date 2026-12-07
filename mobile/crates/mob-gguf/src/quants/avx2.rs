//! AVX2 (+FMA, F16C) dot kernels. Integer partial sums are exact; per-block float scaling follows the scalar
//! reference so results agree with `vec_dot_scalar` to rounding of the final f32 accumulation.
#![allow(clippy::missing_safety_doc)]
use super::blocks::*;
use super::{DotFn, DotMultiFn, QAct};
use crate::grids::*;
use crate::QType;
use std::arch::x86_64::*;

/// byte j = 0xFF if bit j of the index is set else 0x01 (for `_mm256_sign_epi8`)
fn sign_bits_to_mask_u64(bits: u8) -> u64 {
    let mut v = 0u64;
    for j in 0..8 {
        v |= (if bits >> j & 1 != 0 { 0xFFu64 } else { 0x01 }) << (8 * j);
    }
    v
}

static SIGN_MASKS: std::sync::OnceLock<[u64; 256]> = std::sync::OnceLock::new();
fn sign_masks() -> &'static [u64; 256] {
    SIGN_MASKS.get_or_init(|| std::array::from_fn(|i| sign_bits_to_mask_u64(i as u8)))
}

#[inline(always)]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    unsafe {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
        _mm_cvtsi128_si32(s)
    }
}

#[inline(always)]
unsafe fn hsum_ps(v: __m256) -> f32 {
    unsafe {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}

/// Σ x*y for signed bytes, as 8 x i32 (each lane = 4 consecutive products).
#[inline(always)]
unsafe fn mul_sum_i8(x: __m256i, y: __m256i) -> __m256i {
    unsafe {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1))
    }
}

/// unsigned bytes u × signed bytes y, weighted per 16 elements by (s_lo, s_hi): 8 x i32.
#[inline(always)]
unsafe fn mul_u8_scaled(u: __m256i, y: __m256i, s_lo: i16, s_hi: i16) -> __m256i {
    unsafe {
        let d = _mm256_maddubs_epi16(u, y);
        _mm256_madd_epi16(d, _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo)))
    }
}

#[inline(always)]
unsafe fn ld(p: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// expand 32 sign bits (bit e -> element e) into a ±1 byte mask
#[inline(always)]
unsafe fn sign_mask32(bits: u32) -> __m256i {
    unsafe {
        let v = _mm256_set1_epi32(bits as i32);
        let shuf = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
        let b = _mm256_shuffle_epi8(v, shuf);
        let bm = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
        let s = _mm256_cmpeq_epi8(_mm256_and_si256(b, bm), bm);
        _mm256_or_si256(s, _mm256_set1_epi8(1))
    }
}

fn q8k(a: &QAct) -> &[BlockQ8K] {
    match a {
        QAct::Q8K(v) => v,
        _ => panic!("expected Q8_K activations"),
    }
}
fn q80(a: &QAct) -> &[BlockQ8_0] {
    match a {
        QAct::Q80(v) => v,
        _ => panic!("expected Q8_0 activations"),
    }
}
fn f32a(a: &QAct) -> &[f32] {
    match a {
        QAct::F32(v) => v,
        _ => panic!("expected f32 activations"),
    }
}

// ---------------- 32-element block types (Q8_0 activations) ----------------

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q80(a);
    unsafe {
        // vector float accumulation (as ggml): one hsum per row instead of one per block
        let mut acc = _mm256_setzero_ps();
        for b in 0..n / 32 {
            let xb = w.as_ptr().add(b * 34);
            let qx = ld(xb.add(2));
            let qy = ld(y[b].qs.as_ptr() as *const u8);
            let d = _mm256_set1_ps(f16_to_f32(rd16(w, b * 34)) * f16_to_f32(y[b].d));
            acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(mul_sum_i8(qx, qy)), acc);
        }
        hsum_ps(acc)
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q80(a);
    let mut s = 0.0f32;
    unsafe {
        let m4 = _mm_set1_epi8(0xF);
        for b in 0..n / 32 {
            let xb = w.as_ptr().add(b * 18);
            let q = _mm_loadu_si128(xb.add(2) as *const __m128i);
            let lo = _mm_and_si128(q, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(q, 4), m4);
            let qx = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8));
            let qy = ld(y[b].qs.as_ptr() as *const u8);
            let si = hsum_i32(mul_sum_i8(qx, qy));
            s += si as f32 * (f16_to_f32(rd16(w, b * 18)) * f16_to_f32(y[b].d));
        }
    }
    s
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_nl(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q80(a);
    let mut s = 0.0f32;
    unsafe {
        let tbl = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0xF);
        for b in 0..n / 32 {
            let xb = w.as_ptr().add(b * 18);
            let q = _mm_loadu_si128(xb.add(2) as *const __m128i);
            let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            let qx = _mm256_set_m128i(hi, lo);
            let qy = ld(y[b].qs.as_ptr() as *const u8);
            let si = hsum_i32(mul_sum_i8(qx, qy));
            s += si as f32 * (f16_to_f32(rd16(w, b * 18)) * f16_to_f32(y[b].d));
        }
    }
    s
}

// ---------------- K-quants ----------------

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let m3 = _mm256_set1_epi8(3);
        let m30 = _mm256_set1_epi8(0x30);
        for b in 0..n / 256 {
            let x = &w[b * 210..(b + 1) * 210];
            let yb = &y[b];
            let sc = &x[192..208];
            let mut acc = _mm256_setzero_si256();
            for h in 0..2 {
                let ql0 = ld(x.as_ptr().add(h * 64));
                let ql1 = ld(x.as_ptr().add(h * 64 + 32));
                let qh = ld(x.as_ptr().add(128 + h * 32));
                let q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
                let q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
                let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(qh, m30));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
                let yp = yb.qs.as_ptr().add(h * 128) as *const u8;
                let s = |k: usize| sc[h * 8 + k] as i8 as i16;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q0, ld(yp), s(0), s(1)));
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q1, ld(yp.add(32)), s(2), s(3)));
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q2, ld(yp.add(64)), s(4), s(5)));
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q3, ld(yp.add(96)), s(6), s(7)));
            }
            let mut isum = hsum_i32(acc);
            let mut corr = 0i32;
            for g in 0..16 {
                corr += (sc[g] as i8) as i32 * yb.bsums[g] as i32;
            }
            isum -= 32 * corr;
            sumf += (f16_to_f32(rd16(x, 208)) * yb.d) * isum as f32;
        }
    }
    sumf
}

#[inline(always)]
fn k4_scales(sc: &[u8]) -> ([i16; 8], [i32; 8]) {
    let mut s = [0i16; 8];
    let mut m = [0i32; 8];
    for j in 0..8 {
        let (a, b) = if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
        };
        s[j] = a as i16;
        m[j] = b as i32;
    }
    (s, m)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q5_k(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let m10 = _mm256_set1_epi8(0x10);
        for b in 0..n / 256 {
            let x = &w[b * 176..(b + 1) * 176];
            let yb = &y[b];
            let (sc, mn) = k4_scales(&x[4..16]);
            let qh = ld(x.as_ptr().add(16));
            let mut acc = _mm256_setzero_si256();
            for j in 0..4 {
                let ql = ld(x.as_ptr().add(48 + j * 32));
                let b1 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let b2 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), m10);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b2), b2), m10);
                let q1 = _mm256_or_si256(_mm256_and_si256(ql, m4), h1);
                let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m4), h2);
                let yp = yb.qs.as_ptr().add(j * 64) as *const u8;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q1, ld(yp), sc[2 * j], sc[2 * j]));
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q2, ld(yp.add(32)), sc[2 * j + 1], sc[2 * j + 1]));
            }
            let isum = hsum_i32(acc);
            let mut msum = 0i32;
            for s in 0..8 {
                msum += mn[s] * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
            }
            sumf += (f16_to_f32(rd16(x, 0)) * yb.d) * isum as f32 - (f16_to_f32(rd16(x, 2)) * yb.d) * msum as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        for b in 0..n / 256 {
            let x = &w[b * 144..(b + 1) * 144];
            let yb = &y[b];
            let (sc, mn) = k4_scales(&x[4..16]);
            let mut acc = _mm256_setzero_si256();
            for j in 0..4 {
                let q = ld(x.as_ptr().add(16 + j * 32));
                let q1 = _mm256_and_si256(q, m4);
                let q2 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                let yp = yb.qs.as_ptr().add(j * 64) as *const u8;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q1, ld(yp), sc[2 * j], sc[2 * j]));
                acc = _mm256_add_epi32(acc, mul_u8_scaled(q2, ld(yp.add(32)), sc[2 * j + 1], sc[2 * j + 1]));
            }
            let isum = hsum_i32(acc);
            let mut msum = 0i32;
            for s in 0..8 {
                msum += mn[s] * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
            }
            sumf += (f16_to_f32(rd16(x, 0)) * yb.d) * isum as f32 - (f16_to_f32(rd16(x, 2)) * yb.d) * msum as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q3_k(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        let m4b = _mm256_set1_epi8(4);
        for b in 0..n / 256 {
            let x = &w[b * 110..(b + 1) * 110];
            let yb = &y[b];
            let sc = super::scalar::q3k_scales(&x[96..108]);
            let hm = ld(x.as_ptr());
            let mut acc = _mm256_setzero_si256();
            for h in 0..2 {
                let qs = ld(x.as_ptr().add(32 + h * 32));
                for j in 0..4 {
                    let q2 = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let bit = _mm256_set1_epi8((1u8 << (h * 4 + j)) as i8);
                    let hb = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm, bit), bit), m4b);
                    let u = _mm256_or_si256(q2, hb);
                    let yp = yb.qs.as_ptr().add(h * 128 + j * 32) as *const u8;
                    acc = _mm256_add_epi32(acc, mul_u8_scaled(u, ld(yp), sc[h * 8 + 2 * j] as i16, sc[h * 8 + 2 * j + 1] as i16));
                }
            }
            let mut isum = hsum_i32(acc);
            let mut corr = 0i32;
            for g in 0..16 {
                corr += sc[g] as i32 * yb.bsums[g] as i32;
            }
            isum -= 4 * corr;
            sumf += (f16_to_f32(rd16(x, 108)) * yb.d) * isum as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q2_k(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let m3 = _mm256_set1_epi8(3);
        for b in 0..n / 256 {
            let x = &w[b * 84..(b + 1) * 84];
            let yb = &y[b];
            let sc = &x[0..16];
            let mut acc = _mm256_setzero_si256();
            for h in 0..2 {
                let qs = ld(x.as_ptr().add(16 + h * 32));
                for j in 0..4 {
                    let q = _mm256_and_si256(_mm256_srl_epi16(qs, _mm_cvtsi32_si128(2 * j as i32)), m3);
                    let yp = yb.qs.as_ptr().add(h * 128 + j * 32) as *const u8;
                    let g = h * 8 + 2 * j;
                    acc = _mm256_add_epi32(acc, mul_u8_scaled(q, ld(yp), (sc[g] & 0xF) as i16, (sc[g + 1] & 0xF) as i16));
                }
            }
            let isum = hsum_i32(acc);
            let mut msum = 0i32;
            for g in 0..16 {
                msum += (sc[g] >> 4) as i32 * yb.bsums[g] as i32;
            }
            sumf += (f16_to_f32(rd16(x, 80)) * yb.d) * isum as f32 - (f16_to_f32(rd16(x, 82)) * yb.d) * msum as f32;
        }
    }
    sumf
}

// ---------------- IQ types ----------------

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_s(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        for b in 0..n / 256 {
            let x = &w[b * 110..(b + 1) * 110];
            let yb = &y[b];
            let qs = &x[2..66];
            let qh = &x[66..74];
            let signs = &x[74..106];
            let scales = &x[106..110];
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = &qs[ib * 8..ib * 8 + 8];
                let h = qh[ib] as usize;
                let g = |k: usize| IQ3S_GRID[q[k] as usize | (((h >> k) & 1) << 8)] as i32;
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let sb = rd32(signs, ib * 4);
                let ys = _mm256_sign_epi8(ld(yb.qs.as_ptr().add(ib * 32) as *const u8), sign_mask32(sb));
                let s = if ib % 2 == 0 { scales[ib / 2] & 0xF } else { scales[ib / 2] >> 4 };
                let ls = 1 + 2 * s as i16;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(grid, ys, ls, ls));
            }
            sumf += (f16_to_f32(rd16(x, 0)) * yb.d) * hsum_i32(acc) as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq3_xxs(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        for b in 0..n / 256 {
            let x = &w[b * 98..(b + 1) * 98];
            let yb = &y[b];
            let qs = &x[2..66];
            let sas = &x[66..98];
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = &qs[ib * 8..ib * 8 + 8];
                let g = |k: usize| IQ3XXS_GRID[q[k] as usize] as i32;
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let aux = rd32(sas, 4 * ib);
                let sb = (KSIGNS_IQ2XS[(aux & 127) as usize] as u32)
                    | (KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as u32) << 8
                    | (KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as u32) << 16
                    | (KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as u32) << 24;
                let ys = _mm256_sign_epi8(ld(yb.qs.as_ptr().add(ib * 32) as *const u8), sign_mask32(sb));
                let ls = (2 * (aux >> 28) + 1) as i16;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(grid, ys, ls, ls));
            }
            sumf += (0.25f32 * f16_to_f32(rd16(x, 0)) * yb.d) * hsum_i32(acc) as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xxs(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        for b in 0..n / 256 {
            let x = &w[b * 66..(b + 1) * 66];
            let yb = &y[b];
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let a0 = rd32(x, 2 + 8 * ib);
                let a1 = rd32(x, 2 + 8 * ib + 4);
                let a8 = a0.to_le_bytes();
                let grid = _mm256_set_epi64x(
                    IQ2XXS_GRID[a8[3] as usize] as i64,
                    IQ2XXS_GRID[a8[2] as usize] as i64,
                    IQ2XXS_GRID[a8[1] as usize] as i64,
                    IQ2XXS_GRID[a8[0] as usize] as i64,
                );
                let sb = (KSIGNS_IQ2XS[(a1 & 127) as usize] as u32)
                    | (KSIGNS_IQ2XS[((a1 >> 7) & 127) as usize] as u32) << 8
                    | (KSIGNS_IQ2XS[((a1 >> 14) & 127) as usize] as u32) << 16
                    | (KSIGNS_IQ2XS[((a1 >> 21) & 127) as usize] as u32) << 24;
                let ys = _mm256_sign_epi8(ld(yb.qs.as_ptr().add(ib * 32) as *const u8), sign_mask32(sb));
                let ls = (2 * (a1 >> 28) + 1) as i16;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(grid, ys, ls, ls));
            }
            sumf += (0.125f32 * f16_to_f32(rd16(x, 0)) * yb.d) * hsum_i32(acc) as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_xs(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    let sm = sign_masks();
    unsafe {
        for b in 0..n / 256 {
            let x = &w[b * 74..(b + 1) * 74];
            let yb = &y[b];
            let scales = &x[66..74];
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let q = |l: usize| rd16(x, 2 + 2 * (4 * ib + l));
                let grid = _mm256_set_epi64x(
                    IQ2XS_GRID[(q(3) & 511) as usize] as i64,
                    IQ2XS_GRID[(q(2) & 511) as usize] as i64,
                    IQ2XS_GRID[(q(1) & 511) as usize] as i64,
                    IQ2XS_GRID[(q(0) & 511) as usize] as i64,
                );
                let smask = _mm256_set_epi64x(
                    sm[KSIGNS_IQ2XS[(q(3) >> 9) as usize] as usize] as i64,
                    sm[KSIGNS_IQ2XS[(q(2) >> 9) as usize] as usize] as i64,
                    sm[KSIGNS_IQ2XS[(q(1) >> 9) as usize] as usize] as i64,
                    sm[KSIGNS_IQ2XS[(q(0) >> 9) as usize] as usize] as i64,
                );
                let ys = _mm256_sign_epi8(ld(yb.qs.as_ptr().add(ib * 32) as *const u8), smask);
                let lo = 2 * (scales[ib] & 0xF) as i16 + 1;
                let hi = 2 * (scales[ib] >> 4) as i16 + 1;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(grid, ys, lo, hi));
            }
            sumf += (0.125f32 * f16_to_f32(rd16(x, 0)) * yb.d) * hsum_i32(acc) as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq2_s(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    let sm = sign_masks();
    unsafe {
        for b in 0..n / 256 {
            let x = &w[b * 82..(b + 1) * 82];
            let yb = &y[b];
            let qs = &x[2..34];
            let signs = &x[34..66];
            let qh = &x[66..74];
            let scales = &x[74..82];
            let mut acc = _mm256_setzero_si256();
            for ib in 0..8 {
                let idx = |l: usize| qs[ib * 4 + l] as usize | (((qh[ib] as usize) << (8 - 2 * l)) & 0x300);
                let grid = _mm256_set_epi64x(IQ2S_GRID[idx(3)] as i64, IQ2S_GRID[idx(2)] as i64, IQ2S_GRID[idx(1)] as i64, IQ2S_GRID[idx(0)] as i64);
                let smask = _mm256_set_epi64x(
                    sm[signs[ib * 4 + 3] as usize] as i64,
                    sm[signs[ib * 4 + 2] as usize] as i64,
                    sm[signs[ib * 4 + 1] as usize] as i64,
                    sm[signs[ib * 4] as usize] as i64,
                );
                let ys = _mm256_sign_epi8(ld(yb.qs.as_ptr().add(ib * 32) as *const u8), smask);
                let lo = 2 * (scales[ib] & 0xF) as i16 + 1;
                let hi = 2 * (scales[ib] >> 4) as i16 + 1;
                acc = _mm256_add_epi32(acc, mul_u8_scaled(grid, ys, lo, hi));
            }
            sumf += (0.125f32 * f16_to_f32(rd16(x, 0)) * yb.d) * hsum_i32(acc) as f32;
        }
    }
    sumf
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_iq4_xs(n: usize, w: &[u8], a: &QAct) -> f32 {
    let y = q8k(a);
    let mut sumf = 0.0f32;
    unsafe {
        let tbl = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
        let m4 = _mm_set1_epi8(0xF);
        for b in 0..n / 256 {
            let x = &w[b * 136..(b + 1) * 136];
            let yb = &y[b];
            let sh = rd16(x, 2);
            let sl = &x[4..8];
            let mut isum = 0i32;
            for ib in 0..8 {
                let q = _mm_loadu_si128(x.as_ptr().add(8 + ib * 16) as *const __m128i);
                let lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
                let hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                let qx = _mm256_set_m128i(hi, lo);
                let s = hsum_i32(mul_sum_i8(qx, ld(yb.qs.as_ptr().add(ib * 32) as *const u8)));
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                isum += (ls - 32) * s;
            }
            sumf += (f16_to_f32(rd16(x, 0)) * yb.d) * isum as f32;
        }
    }
    sumf
}

// ---------------- float weights ----------------

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    unsafe {
        let wp = w.as_ptr() as *const f32;
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for k in 0..4 {
                acc[k] = _mm256_fmadd_ps(_mm256_loadu_ps(wp.add(i + 8 * k)), _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), acc[k]);
            }
            i += 32;
        }
        let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])));
        while i < n {
            s += std::ptr::read_unaligned(wp.add(i)) * x[i];
            i += 1;
        }
        s
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    unsafe {
        let wp = w.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..2 {
                let h = _mm_loadu_si128(wp.add(2 * (i + 8 * k)) as *const __m128i);
                let f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                acc[k] = _mm256_fmadd_ps(f, _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), acc[k]);
            }
            i += 16;
        }
        let mut s = hsum_ps(_mm256_add_ps(acc[0], acc[1]));
        while i < n {
            s += bf16_to_f32(rd16(w, 2 * i)) * x[i];
            i += 1;
        }
        s
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    unsafe {
        let wp = w.as_ptr();
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..2 {
                let h = _mm_loadu_si128(wp.add(2 * (i + 8 * k)) as *const __m128i);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), acc[k]);
            }
            i += 16;
        }
        let mut s = hsum_ps(_mm256_add_ps(acc[0], acc[1]));
        while i < n {
            s += f16_to_f32(rd16(w, 2 * i)) * x[i];
            i += 1;
        }
        s
    }
}

macro_rules! wrap {
    ($f:ident) => {{
        fn w(n: usize, x: &[u8], a: &QAct) -> f32 {
            // SAFETY: only handed out by `dot_fn` after avx2+fma(+f16c) detection
            unsafe { $f(n, x, a) }
        }
        w as DotFn
    }};
}

pub fn dot_fn(qt: QType) -> Option<DotFn> {
    use QType::*;
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return None;
    }
    Some(match qt {
        Q8_0 => wrap!(dot_q8_0),
        Q4_0 => wrap!(dot_q4_0),
        IQ4_NL => wrap!(dot_iq4_nl),
        Q2_K => wrap!(dot_q2_k),
        Q3_K => wrap!(dot_q3_k),
        Q4_K => wrap!(dot_q4_k),
        Q5_K => wrap!(dot_q5_k),
        Q6_K => wrap!(dot_q6_k),
        IQ2_XXS => wrap!(dot_iq2_xxs),
        IQ2_XS => wrap!(dot_iq2_xs),
        IQ2_S => wrap!(dot_iq2_s),
        IQ3_XXS => wrap!(dot_iq3_xxs),
        IQ3_S => wrap!(dot_iq3_s),
        IQ4_XS => wrap!(dot_iq4_xs),
        F32 => wrap!(dot_f32),
        BF16 => wrap!(dot_bf16),
        F16 if is_x86_feature_detected!("f16c") => wrap!(dot_f16),
        _ => return None,
    })
}

// ---------------- multi-activation kernels (one weight decode, NT activation rows) ----------------
// Per activation row the operation order equals the single-row kernel above, so results are bit-identical.

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_q8_0<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let ys: [&[BlockQ8_0]; NT] = std::array::from_fn(|t| q80(&acts[t]));
    unsafe {
        let mut acc = [_mm256_setzero_ps(); NT];
        for b in 0..n / 32 {
            let xb = w.as_ptr().add(b * 34);
            let qx = ld(xb.add(2));
            let ax = _mm256_sign_epi8(qx, qx);
            let dx = f16_to_f32(rd16(w, b * 34));
            for t in 0..NT {
                let qy = ld(ys[t][b].qs.as_ptr() as *const u8);
                let sy = _mm256_sign_epi8(qy, qx);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
                let d = _mm256_set1_ps(dx * f16_to_f32(ys[t][b].d));
                acc[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for t in 0..NT {
            out[t] = hsum_ps(acc[t]);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_q6_k<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let ys: [&[BlockQ8K]; NT] = std::array::from_fn(|t| q8k(&acts[t]));
    let mut sumf = [0.0f32; NT];
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let m3 = _mm256_set1_epi8(3);
        let m30 = _mm256_set1_epi8(0x30);
        for b in 0..n / 256 {
            let x = &w[b * 210..(b + 1) * 210];
            let sc = &x[192..208];
            let mut acc = [_mm256_setzero_si256(); NT];
            for h in 0..2 {
                let ql0 = ld(x.as_ptr().add(h * 64));
                let ql1 = ld(x.as_ptr().add(h * 64 + 32));
                let qh = ld(x.as_ptr().add(128 + h * 32));
                let q0 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
                let q1 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30));
                let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(qh, m30));
                let q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30));
                let s = |k: usize| sc[h * 8 + k] as i8 as i16;
                for t in 0..NT {
                    let yp = ys[t][b].qs.as_ptr().add(h * 128) as *const u8;
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q0, ld(yp), s(0), s(1)));
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q1, ld(yp.add(32)), s(2), s(3)));
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q2, ld(yp.add(64)), s(4), s(5)));
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q3, ld(yp.add(96)), s(6), s(7)));
                }
            }
            let d = f16_to_f32(rd16(x, 208));
            for t in 0..NT {
                let yb = &ys[t][b];
                let mut isum = hsum_i32(acc[t]);
                let mut corr = 0i32;
                for g in 0..16 {
                    corr += (sc[g] as i8) as i32 * yb.bsums[g] as i32;
                }
                isum -= 32 * corr;
                sumf[t] += (d * yb.d) * isum as f32;
            }
        }
    }
    out[..NT].copy_from_slice(&sumf);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_q5_k<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let ys: [&[BlockQ8K]; NT] = std::array::from_fn(|t| q8k(&acts[t]));
    let mut sumf = [0.0f32; NT];
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        let m10 = _mm256_set1_epi8(0x10);
        for b in 0..n / 256 {
            let x = &w[b * 176..(b + 1) * 176];
            let (sc, mn) = k4_scales(&x[4..16]);
            let qh = ld(x.as_ptr().add(16));
            let mut acc = [_mm256_setzero_si256(); NT];
            for j in 0..4 {
                let ql = ld(x.as_ptr().add(48 + j * 32));
                let b1 = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let b2 = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b1), b1), m10);
                let h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, b2), b2), m10);
                let q1 = _mm256_or_si256(_mm256_and_si256(ql, m4), h1);
                let q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql, 4), m4), h2);
                for t in 0..NT {
                    let yp = ys[t][b].qs.as_ptr().add(j * 64) as *const u8;
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q1, ld(yp), sc[2 * j], sc[2 * j]));
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q2, ld(yp.add(32)), sc[2 * j + 1], sc[2 * j + 1]));
                }
            }
            let (d, dmin) = (f16_to_f32(rd16(x, 0)), f16_to_f32(rd16(x, 2)));
            for t in 0..NT {
                let yb = &ys[t][b];
                let isum = hsum_i32(acc[t]);
                let mut msum = 0i32;
                for s in 0..8 {
                    msum += mn[s] * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
                }
                sumf[t] += (d * yb.d) * isum as f32 - (dmin * yb.d) * msum as f32;
            }
        }
    }
    out[..NT].copy_from_slice(&sumf);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_q4_k<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let ys: [&[BlockQ8K]; NT] = std::array::from_fn(|t| q8k(&acts[t]));
    let mut sumf = [0.0f32; NT];
    unsafe {
        let m4 = _mm256_set1_epi8(0xF);
        for b in 0..n / 256 {
            let x = &w[b * 144..(b + 1) * 144];
            let (sc, mn) = k4_scales(&x[4..16]);
            let mut acc = [_mm256_setzero_si256(); NT];
            for j in 0..4 {
                let q = ld(x.as_ptr().add(16 + j * 32));
                let q1 = _mm256_and_si256(q, m4);
                let q2 = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4);
                for t in 0..NT {
                    let yp = ys[t][b].qs.as_ptr().add(j * 64) as *const u8;
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q1, ld(yp), sc[2 * j], sc[2 * j]));
                    acc[t] = _mm256_add_epi32(acc[t], mul_u8_scaled(q2, ld(yp.add(32)), sc[2 * j + 1], sc[2 * j + 1]));
                }
            }
            let (d, dmin) = (f16_to_f32(rd16(x, 0)), f16_to_f32(rd16(x, 2)));
            for t in 0..NT {
                let yb = &ys[t][b];
                let isum = hsum_i32(acc[t]);
                let mut msum = 0i32;
                for s in 0..8 {
                    msum += mn[s] * (yb.bsums[2 * s] as i32 + yb.bsums[2 * s + 1] as i32);
                }
                sumf[t] += (d * yb.d) * isum as f32 - (dmin * yb.d) * msum as f32;
            }
        }
    }
    out[..NT].copy_from_slice(&sumf);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_f32<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let xs: [&[f32]; NT] = std::array::from_fn(|t| f32a(&acts[t]));
    unsafe {
        let wp = w.as_ptr() as *const f32;
        let mut acc = [[_mm256_setzero_ps(); 4]; NT];
        let mut i = 0;
        while i + 32 <= n {
            for k in 0..4 {
                let wv = _mm256_loadu_ps(wp.add(i + 8 * k));
                for t in 0..NT {
                    acc[t][k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[t].as_ptr().add(i + 8 * k)), acc[t][k]);
                }
            }
            i += 32;
        }
        for t in 0..NT {
            let a = &acc[t];
            let mut s = hsum_ps(_mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3])));
            let mut j = i;
            while j < n {
                s += std::ptr::read_unaligned(wp.add(j)) * xs[t][j];
                j += 1;
            }
            out[t] = s;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn mdot_bf16<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let xs: [&[f32]; NT] = std::array::from_fn(|t| f32a(&acts[t]));
    unsafe {
        let wp = w.as_ptr();
        let mut acc = [[_mm256_setzero_ps(); 2]; NT];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..2 {
                let h = _mm_loadu_si128(wp.add(2 * (i + 8 * k)) as *const __m128i);
                let f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
                for t in 0..NT {
                    acc[t][k] = _mm256_fmadd_ps(f, _mm256_loadu_ps(xs[t].as_ptr().add(i + 8 * k)), acc[t][k]);
                }
            }
            i += 16;
        }
        for t in 0..NT {
            let mut s = hsum_ps(_mm256_add_ps(acc[t][0], acc[t][1]));
            let mut j = i;
            while j < n {
                s += bf16_to_f32(rd16(w, 2 * j)) * xs[t][j];
                j += 1;
            }
            out[t] = s;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mdot_f16<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
    let xs: [&[f32]; NT] = std::array::from_fn(|t| f32a(&acts[t]));
    unsafe {
        let wp = w.as_ptr();
        let mut acc = [[_mm256_setzero_ps(); 2]; NT];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..2 {
                let h = _mm_loadu_si128(wp.add(2 * (i + 8 * k)) as *const __m128i);
                let f = _mm256_cvtph_ps(h);
                for t in 0..NT {
                    acc[t][k] = _mm256_fmadd_ps(f, _mm256_loadu_ps(xs[t].as_ptr().add(i + 8 * k)), acc[t][k]);
                }
            }
            i += 16;
        }
        for t in 0..NT {
            let mut s = hsum_ps(_mm256_add_ps(acc[t][0], acc[t][1]));
            let mut j = i;
            while j < n {
                s += f16_to_f32(rd16(w, 2 * j)) * xs[t][j];
                j += 1;
            }
            out[t] = s;
        }
    }
}

macro_rules! wrapm {
    ($f:ident) => {{
        fn w(n: usize, x: &[u8], a: &[QAct], out: &mut [f32]) {
            // SAFETY: only handed out by `dot_multi_fn` after avx2+fma(+f16c) detection
            let mut i = 0;
            while i < a.len() {
                let r = a.len() - i;
                unsafe {
                    match r {
                        1 => $f::<1>(n, x, &a[i..], &mut out[i..]),
                        2 => $f::<2>(n, x, &a[i..], &mut out[i..]),
                        3 => $f::<3>(n, x, &a[i..], &mut out[i..]),
                        _ => $f::<4>(n, x, &a[i..], &mut out[i..]),
                    }
                }
                i += r.min(4);
            }
        }
        w as DotMultiFn
    }};
}

/// Multi-activation kernels (dense-weight types of the target GGUFs); None = loop the single-row kernel.
pub fn dot_multi_fn(qt: QType) -> Option<DotMultiFn> {
    use QType::*;
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return None;
    }
    Some(match qt {
        Q8_0 => wrapm!(mdot_q8_0),
        Q4_K => wrapm!(mdot_q4_k),
        Q5_K => wrapm!(mdot_q5_k),
        Q6_K => wrapm!(mdot_q6_k),
        F32 => wrapm!(mdot_f32),
        BF16 => wrapm!(mdot_bf16),
        F16 if is_x86_feature_detected!("f16c") => wrapm!(mdot_f16),
        _ => return None,
    })
}
