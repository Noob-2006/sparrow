//! AArch64 NEON kernels (base NEON, +dotprod). Each K/IQ kernel decodes a 256-superblock to i8 with NEON
//! (bit ops / table lookups / sign masks), then does the integer dot with `smull+sadalp` (base) or `sdot`
//! (dotprod) and applies the *same* float formula as the scalar reference, so results are bit-identical to
//! `vec_dot_scalar` (integer sums are exact). 32-blocks (Q8_0/Q4_0/IQ4_NL) likewise.
//! i8mm: `smmla` only pays off for 2 weight rows x 2 activation rows; the row-dot API has one activation
//! row, so `Isa::NeonI8mm` uses the dotprod kernels (documented in NOTES.md).
//! No SIMD kernel (scalar fallback): Q4_1, Q5_0, Q5_1, IQ1_S (none occur in the target GGUFs).
#![allow(unsafe_op_in_unsafe_fn)]
use super::blocks::*;
use super::scalar::{get_scale_min_k4, q3k_scales};
use super::{DotFn, DotMultiFn, Isa};
use crate::grids::*;
use crate::QType;
use std::arch::aarch64::*;
use std::arch::asm;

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

/// Decoded superblock: q (i8, 256), per-16 scales/mins, d, dmin, post (same meaning as scalar `Unpacked`).
#[repr(C, align(16))]
struct Dec {
    q: [i8; 256],
    sc: [i32; 16],
    m: [i32; 16],
    d: f32,
    dmin: f32,
    post: f32,
    has_m: bool,
}
impl Dec {
    #[inline(always)]
    fn new() -> Self {
        Dec { q: [0; 256], sc: [0; 16], m: [0; 16], d: 0.0, dmin: 0.0, post: 1.0, has_m: false }
    }
}

trait Decode {
    const TS: usize;
    unsafe fn decode(x: *const u8, o: &mut Dec);
}

#[inline(always)]
unsafe fn f16p(x: *const u8) -> f32 {
    f16_to_f32(u16::from_le_bytes([*x, *x.add(1)]))
}
#[inline(always)]
unsafe fn st(o: &mut Dec, at: usize, v: int8x16_t) {
    vst1q_s8(o.q.as_mut_ptr().add(at), v);
}
#[inline(always)]
unsafe fn shr_u8(v: uint8x16_t, s: i32) -> uint8x16_t {
    vshlq_u8(v, vdupq_n_s8(-s as i8))
}

struct DQ6K;
impl Decode for DQ6K {
    const TS: usize = 210;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let m4 = vdupq_n_u8(0xF);
        let m3 = vdupq_n_u8(3);
        let k32 = vdupq_n_s8(32);
        for h in 0..2 {
            for c in 0..2 {
                let ql0 = vld1q_u8(x.add(h * 64 + 16 * c));
                let ql1 = vld1q_u8(x.add(h * 64 + 32 + 16 * c));
                let qh = vld1q_u8(x.add(128 + h * 32 + 16 * c));
                let q0 = vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8::<4>(vandq_u8(qh, m3)));
                let q1 = vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh), m3)));
                let q2 = vorrq_u8(vshrq_n_u8::<4>(ql0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh), m3)));
                let q3 = vorrq_u8(vshrq_n_u8::<4>(ql1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh)));
                let b = h * 128 + 16 * c;
                st(o, b, vsubq_s8(vreinterpretq_s8_u8(q0), k32));
                st(o, b + 32, vsubq_s8(vreinterpretq_s8_u8(q1), k32));
                st(o, b + 64, vsubq_s8(vreinterpretq_s8_u8(q2), k32));
                st(o, b + 96, vsubq_s8(vreinterpretq_s8_u8(q3), k32));
            }
        }
        for g in 0..16 {
            o.sc[g] = *(x.add(192 + g) as *const i8) as i32;
        }
        o.d = f16p(x.add(208));
    }
}

#[inline(always)]
unsafe fn k4_scales(x: *const u8, o: &mut Dec) {
    o.d = f16p(x);
    o.dmin = f16p(x.add(2));
    let sc = std::slice::from_raw_parts(x.add(4), 12);
    for s in 0..8 {
        let (a, b) = get_scale_min_k4(s, sc);
        o.sc[2 * s] = a as i32;
        o.sc[2 * s + 1] = a as i32;
        o.m[2 * s] = b as i32;
        o.m[2 * s + 1] = b as i32;
    }
    o.has_m = true;
}

struct DQ4K;
impl Decode for DQ4K {
    const TS: usize = 144;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        k4_scales(x, o);
        let m4 = vdupq_n_u8(0xF);
        for j in 0..4 {
            for c in 0..2 {
                let v = vld1q_u8(x.add(16 + j * 32 + 16 * c));
                st(o, j * 64 + 16 * c, vreinterpretq_s8_u8(vandq_u8(v, m4)));
                st(o, j * 64 + 32 + 16 * c, vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)));
            }
        }
    }
}

struct DQ5K;
impl Decode for DQ5K {
    const TS: usize = 176;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        k4_scales(x, o);
        let m4 = vdupq_n_u8(0xF);
        let k16 = vdupq_n_u8(16);
        for c in 0..2 {
            let h = vld1q_u8(x.add(16 + 16 * c));
            for j in 0..4 {
                let v = vld1q_u8(x.add(48 + j * 32 + 16 * c));
                let h1 = vandq_u8(vtstq_u8(h, vdupq_n_u8(1 << (2 * j))), k16);
                let h2 = vandq_u8(vtstq_u8(h, vdupq_n_u8(1 << (2 * j + 1))), k16);
                st(o, j * 64 + 16 * c, vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, m4), h1)));
                st(o, j * 64 + 32 + 16 * c, vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(v), h2)));
            }
        }
    }
}

struct DQ3K;
impl Decode for DQ3K {
    const TS: usize = 110;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let m3 = vdupq_n_u8(3);
        let k4 = vdupq_n_s8(4);
        for c in 0..2 {
            let hm = vld1q_u8(x.add(16 * c));
            for n in 0..2 {
                let v = vld1q_u8(x.add(32 + n * 32 + 16 * c));
                for j in 0..4 {
                    let bits = vreinterpretq_s8_u8(vandq_u8(shr_u8(v, 2 * j as i32), m3));
                    let has = vreinterpretq_s8_u8(vtstq_u8(hm, vdupq_n_u8(1 << (n * 4 + j))));
                    // bits - 4 + (has ? 4 : 0)
                    let q = vaddq_s8(vsubq_s8(bits, k4), vandq_s8(has, k4));
                    st(o, n * 128 + j * 32 + 16 * c, q);
                }
            }
        }
        let s = q3k_scales(std::slice::from_raw_parts(x.add(96), 12));
        for g in 0..16 {
            o.sc[g] = s[g] as i32;
        }
        o.d = f16p(x.add(108));
    }
}

struct DQ2K;
impl Decode for DQ2K {
    const TS: usize = 84;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let m3 = vdupq_n_u8(3);
        for n in 0..2 {
            for c in 0..2 {
                let v = vld1q_u8(x.add(16 + n * 32 + 16 * c));
                for j in 0..4 {
                    st(o, n * 128 + j * 32 + 16 * c, vreinterpretq_s8_u8(vandq_u8(shr_u8(v, 2 * j as i32), m3)));
                }
            }
        }
        for g in 0..16 {
            let s = *x.add(g);
            o.sc[g] = (s & 0xF) as i32;
            o.m[g] = (s >> 4) as i32;
        }
        o.d = f16p(x.add(80));
        o.dmin = f16p(x.add(82));
        o.has_m = true;
    }
}

struct DIQ4XS;
impl Decode for DIQ4XS {
    const TS: usize = 136;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
        let m4 = vdupq_n_u8(0xF);
        o.d = f16p(x);
        let sh = u16::from_le_bytes([*x.add(2), *x.add(3)]);
        for ib in 0..8 {
            let v = vld1q_u8(x.add(8 + ib * 16));
            st(o, ib * 32, vqtbl1q_s8(tbl, vandq_u8(v, m4)));
            st(o, ib * 32 + 16, vqtbl1q_s8(tbl, vshrq_n_u8::<4>(v)));
            let ls = ((*x.add(4 + ib / 2) >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            o.sc[2 * ib] = ls - 32;
            o.sc[2 * ib + 1] = ls - 32;
        }
    }
}

/// Apply per-8 sign bytes to unsigned grid magnitudes: q = sign ? -v : v.
#[inline(always)]
unsafe fn apply_signs(vals: &[u8; 256], signs: &[u8; 32], o: &mut Dec) {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let bits = vld1q_u8(BITS.as_ptr());
    for c in 0..16 {
        let sv = vcombine_u8(vdup_n_u8(signs[2 * c]), vdup_n_u8(signs[2 * c + 1]));
        let mask = vreinterpretq_s8_u8(vtstq_u8(sv, bits));
        let v = vreinterpretq_s8_u8(vld1q_u8(vals.as_ptr().add(16 * c)));
        st(o, 16 * c, vsubq_s8(veorq_s8(v, mask), mask));
    }
}

#[inline(always)]
unsafe fn rd32p(x: *const u8) -> u32 {
    u32::from_le_bytes([*x, *x.add(1), *x.add(2), *x.add(3)])
}
#[inline(always)]
unsafe fn put8(vals: &mut [u8; 256], at: usize, g: u64) {
    vals[at..at + 8].copy_from_slice(&g.to_le_bytes());
}
#[inline(always)]
unsafe fn put4(vals: &mut [u8; 256], at: usize, g: u32) {
    vals[at..at + 4].copy_from_slice(&g.to_le_bytes());
}

struct DIQ2XXS;
impl Decode for DIQ2XXS {
    const TS: usize = 66;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let mut vals = [0u8; 256];
        let mut signs = [0u8; 32];
        o.d = f16p(x);
        o.post = 0.125;
        for ib in 0..8 {
            let a0 = rd32p(x.add(2 + 8 * ib));
            let a1 = rd32p(x.add(6 + 8 * ib));
            let ls = 2 * (a1 >> 28) as i32 + 1;
            o.sc[2 * ib] = ls;
            o.sc[2 * ib + 1] = ls;
            let b = a0.to_le_bytes();
            for l in 0..4 {
                put8(&mut vals, ib * 32 + l * 8, IQ2XXS_GRID[b[l] as usize]);
                signs[ib * 4 + l] = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            }
        }
        apply_signs(&vals, &signs, o);
    }
}

struct DIQ2XS;
impl Decode for DIQ2XS {
    const TS: usize = 74;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let mut vals = [0u8; 256];
        let mut signs = [0u8; 32];
        o.d = f16p(x);
        o.post = 0.125;
        for ib in 0..8 {
            let s = *x.add(66 + ib);
            o.sc[2 * ib] = 2 * (s & 0xF) as i32 + 1;
            o.sc[2 * ib + 1] = 2 * (s >> 4) as i32 + 1;
            for l in 0..4 {
                let p = x.add(2 + 2 * (4 * ib + l));
                let q = u16::from_le_bytes([*p, *p.add(1)]);
                put8(&mut vals, ib * 32 + l * 8, IQ2XS_GRID[(q & 511) as usize]);
                signs[ib * 4 + l] = KSIGNS_IQ2XS[(q >> 9) as usize];
            }
        }
        apply_signs(&vals, &signs, o);
    }
}

struct DIQ2S;
impl Decode for DIQ2S {
    const TS: usize = 82;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let mut vals = [0u8; 256];
        let mut signs = [0u8; 32];
        o.d = f16p(x);
        o.post = 0.125;
        for ib in 0..8 {
            let s = *x.add(74 + ib);
            o.sc[2 * ib] = 2 * (s & 0xF) as i32 + 1;
            o.sc[2 * ib + 1] = 2 * (s >> 4) as i32 + 1;
            let qh = *x.add(66 + ib) as usize;
            for l in 0..4 {
                let idx = *x.add(2 + ib * 4 + l) as usize | ((qh << (8 - 2 * l)) & 0x300);
                put8(&mut vals, ib * 32 + l * 8, IQ2S_GRID[idx]);
                signs[ib * 4 + l] = *x.add(34 + ib * 4 + l);
            }
        }
        apply_signs(&vals, &signs, o);
    }
}

struct DIQ3XXS;
impl Decode for DIQ3XXS {
    const TS: usize = 98;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let mut vals = [0u8; 256];
        let mut signs = [0u8; 32];
        o.d = f16p(x);
        o.post = 0.25;
        for ib in 0..8 {
            let aux = rd32p(x.add(66 + 4 * ib));
            let ls = 2 * (aux >> 28) as i32 + 1;
            o.sc[2 * ib] = ls;
            o.sc[2 * ib + 1] = ls;
            for l in 0..4 {
                put4(&mut vals, ib * 32 + l * 8, IQ3XXS_GRID[*x.add(2 + ib * 8 + 2 * l) as usize]);
                put4(&mut vals, ib * 32 + l * 8 + 4, IQ3XXS_GRID[*x.add(2 + ib * 8 + 2 * l + 1) as usize]);
                signs[ib * 4 + l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            }
        }
        apply_signs(&vals, &signs, o);
    }
}

struct DIQ3S;
impl Decode for DIQ3S {
    const TS: usize = 110;
    #[inline(always)]
    unsafe fn decode(x: *const u8, o: &mut Dec) {
        let mut vals = [0u8; 256];
        let mut signs = [0u8; 32];
        o.d = f16p(x);
        for ib in 0..8 {
            let sb = *x.add(106 + ib / 2);
            let s = if ib % 2 == 0 { sb & 0xF } else { sb >> 4 };
            o.sc[2 * ib] = 1 + 2 * s as i32;
            o.sc[2 * ib + 1] = 1 + 2 * s as i32;
            let h = *x.add(66 + ib) as usize;
            for l in 0..4 {
                let q0 = *x.add(2 + ib * 8 + 2 * l) as usize;
                let q1 = *x.add(2 + ib * 8 + 2 * l + 1) as usize;
                put4(&mut vals, ib * 32 + l * 8, IQ3S_GRID[q0 | ((h << (8 - 2 * l)) & 256)]);
                put4(&mut vals, ib * 32 + l * 8 + 4, IQ3S_GRID[q1 | ((h << (7 - 2 * l)) & 256)]);
            }
            for l in 0..4 {
                signs[ib * 4 + l] = *x.add(74 + ib * 4 + l);
            }
        }
        apply_signs(&vals, &signs, o);
    }
}

// ---------------- integer dot primitives ----------------

#[inline(always)]
unsafe fn dot_base(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let p1 = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, p0), p1)
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn dot_dp(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    vdotq_s32(acc, a, b)
}

#[inline]
#[target_feature(enable = "fp16")]
unsafe fn cvt_f16x8(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let lo: float32x4_t;
    let hi: float32x4_t;
    asm!("fcvtl {0:v}.4s, {2:v}.4h", "fcvtl2 {1:v}.4s, {2:v}.8h", out(vreg) lo, out(vreg) hi, in(vreg) h, options(pure, nomem, nostack));
    (lo, hi)
}

type MultiK = unsafe fn(usize, &[u8], &[QAct], &mut [f32]);

/// Run a multi-activation kernel over any number of rows in chunks of up to 4.
#[inline(always)]
fn chunked(n: usize, x: &[u8], a: &[QAct], out: &mut [f32], f: [MultiK; 4]) {
    let mut i = 0;
    while i < a.len() {
        let r = (a.len() - i).min(4);
        // SAFETY: the kernels are only reachable through `dot_multi_fn`, selected after feature detection
        unsafe { f[r - 1](n, x, &a[i..], &mut out[i..]) };
        i += r;
    }
}

macro_rules! kernels {
    ($m:ident, $feat:literal, $dot:ident) => {
        pub mod $m {
            use super::*;

            #[target_feature(enable = $feat)]
            unsafe fn kdot<D: Decode>(n: usize, w: &[u8], a: &QAct) -> f32 {
                let y = q8k(a);
                let mut sumf = 0.0f32;
                let mut dec = Dec::new();
                for b in 0..n / 256 {
                    let yb = &y[b];
                    D::decode(w.as_ptr().add(b * D::TS), &mut dec);
                    let mut acc = vdupq_n_s32(0);
                    for g in 0..16 {
                        let v = $dot(vdupq_n_s32(0), vld1q_s8(dec.q.as_ptr().add(16 * g)), vld1q_s8(yb.qs.as_ptr().add(16 * g)));
                        acc = vmlaq_n_s32(acc, v, dec.sc[g]);
                    }
                    let isum = vaddvq_s32(acc);
                    let mut msum = 0i32;
                    if dec.has_m {
                        for g in 0..16 {
                            msum += dec.m[g] * yb.bsums[g] as i32;
                        }
                    }
                    sumf += (dec.post * dec.d * yb.d) * isum as f32 - (dec.dmin * yb.d) * msum as f32;
                }
                sumf
            }

            #[target_feature(enable = $feat)]
            unsafe fn q32<const T: u8>(n: usize, w: &[u8], a: &QAct) -> f32 {
                // T: 0 = Q8_0, 1 = Q4_0, 2 = IQ4_NL
                let y = q80(a);
                let ts = if T == 0 { 34 } else { 18 };
                let m4 = vdupq_n_u8(0xF);
                let k8 = vdupq_n_s8(8);
                let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
                let mut s = 0.0f32;
                for b in 0..n / 32 {
                    let xb = w.as_ptr().add(b * ts);
                    let (x0, x1) = if T == 0 {
                        (vld1q_s8(xb.add(2) as *const i8), vld1q_s8(xb.add(18) as *const i8))
                    } else {
                        let v = vld1q_u8(xb.add(2));
                        let lo = vandq_u8(v, m4);
                        let hi = vshrq_n_u8::<4>(v);
                        if T == 1 {
                            (vsubq_s8(vreinterpretq_s8_u8(lo), k8), vsubq_s8(vreinterpretq_s8_u8(hi), k8))
                        } else {
                            (vqtbl1q_s8(tbl, lo), vqtbl1q_s8(tbl, hi))
                        }
                    };
                    let yq = y[b].qs.as_ptr();
                    let acc = $dot($dot(vdupq_n_s32(0), x0, vld1q_s8(yq)), x1, vld1q_s8(yq.add(16)));
                    let si = vaddvq_s32(acc);
                    s += si as f32 * (f16p(xb) * f16_to_f32(y[b].d));
                }
                s
            }

            /// decode once, dot NT activation rows (same per-row op order as `kdot`: bit-identical)
            #[target_feature(enable = $feat)]
            unsafe fn kdotm<D: Decode, const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
                let ys: [&[BlockQ8K]; NT] = std::array::from_fn(|t| q8k(&acts[t]));
                let mut sumf = [0.0f32; NT];
                let mut dec = Dec::new();
                for b in 0..n / 256 {
                    D::decode(w.as_ptr().add(b * D::TS), &mut dec);
                    for t in 0..NT {
                        let yb = &ys[t][b];
                        let mut acc = vdupq_n_s32(0);
                        for g in 0..16 {
                            let v = $dot(vdupq_n_s32(0), vld1q_s8(dec.q.as_ptr().add(16 * g)), vld1q_s8(yb.qs.as_ptr().add(16 * g)));
                            acc = vmlaq_n_s32(acc, v, dec.sc[g]);
                        }
                        let isum = vaddvq_s32(acc);
                        let mut msum = 0i32;
                        if dec.has_m {
                            for g in 0..16 {
                                msum += dec.m[g] * yb.bsums[g] as i32;
                            }
                        }
                        sumf[t] += (dec.post * dec.d * yb.d) * isum as f32 - (dec.dmin * yb.d) * msum as f32;
                    }
                }
                out[..NT].copy_from_slice(&sumf);
            }

            #[target_feature(enable = $feat)]
            unsafe fn q8_0m<const NT: usize>(n: usize, w: &[u8], acts: &[QAct], out: &mut [f32]) {
                let ys: [&[BlockQ8_0]; NT] = std::array::from_fn(|t| q80(&acts[t]));
                let mut s = [0.0f32; NT];
                for b in 0..n / 32 {
                    let xb = w.as_ptr().add(b * 34);
                    let (x0, x1) = (vld1q_s8(xb.add(2) as *const i8), vld1q_s8(xb.add(18) as *const i8));
                    let dx = f16p(xb);
                    for t in 0..NT {
                        let yq = ys[t][b].qs.as_ptr();
                        let acc = $dot($dot(vdupq_n_s32(0), x0, vld1q_s8(yq)), x1, vld1q_s8(yq.add(16)));
                        let si = vaddvq_s32(acc);
                        s[t] += si as f32 * (dx * f16_to_f32(ys[t][b].d));
                    }
                }
                out[..NT].copy_from_slice(&s);
            }

            macro_rules! wrapk {
                ($name:ident, $d:ty) => {
                    fn $name(n: usize, x: &[u8], a: &[QAct], out: &mut [f32]) {
                        super::chunked(n, x, a, out, [kdotm::<$d, 1>, kdotm::<$d, 2>, kdotm::<$d, 3>, kdotm::<$d, 4>])
                    }
                };
            }
            fn m_q8_0(n: usize, x: &[u8], a: &[QAct], out: &mut [f32]) {
                super::chunked(n, x, a, out, [q8_0m::<1>, q8_0m::<2>, q8_0m::<3>, q8_0m::<4>])
            }
            wrapk!(m_q6_k, DQ6K);
            wrapk!(m_q5_k, DQ5K);
            wrapk!(m_q4_k, DQ4K);
            wrapk!(m_q3_k, DQ3K);
            wrapk!(m_q2_k, DQ2K);
            wrapk!(m_iq4_xs, DIQ4XS);
            wrapk!(m_iq3_s, DIQ3S);
            wrapk!(m_iq3_xxs, DIQ3XXS);
            wrapk!(m_iq2_xxs, DIQ2XXS);
            wrapk!(m_iq2_xs, DIQ2XS);
            wrapk!(m_iq2_s, DIQ2S);

            pub fn dot_multi_fn(qt: QType) -> Option<DotMultiFn> {
                use QType::*;
                Some(match qt {
                    Q6_K => m_q6_k,
                    Q5_K => m_q5_k,
                    Q4_K => m_q4_k,
                    Q3_K => m_q3_k,
                    Q2_K => m_q2_k,
                    IQ4_XS => m_iq4_xs,
                    IQ3_S => m_iq3_s,
                    IQ3_XXS => m_iq3_xxs,
                    IQ2_XXS => m_iq2_xxs,
                    IQ2_XS => m_iq2_xs,
                    IQ2_S => m_iq2_s,
                    Q8_0 => m_q8_0,
                    _ => return None,
                })
            }

            macro_rules! wrap {
                ($name:ident, $body:expr) => {
                    fn $name(n: usize, w: &[u8], a: &QAct) -> f32 {
                        unsafe { $body(n, w, a) }
                    }
                };
            }
            wrap!(q6_k, kdot::<DQ6K>);
            wrap!(q5_k, kdot::<DQ5K>);
            wrap!(q4_k, kdot::<DQ4K>);
            wrap!(q3_k, kdot::<DQ3K>);
            wrap!(q2_k, kdot::<DQ2K>);
            wrap!(iq4_xs, kdot::<DIQ4XS>);
            wrap!(iq3_s, kdot::<DIQ3S>);
            wrap!(iq3_xxs, kdot::<DIQ3XXS>);
            wrap!(iq2_xxs, kdot::<DIQ2XXS>);
            wrap!(iq2_xs, kdot::<DIQ2XS>);
            wrap!(iq2_s, kdot::<DIQ2S>);
            wrap!(q8_0, q32::<0>);
            wrap!(q4_0, q32::<1>);
            wrap!(iq4_nl, q32::<2>);

            pub fn dot_fn(qt: QType) -> Option<DotFn> {
                use QType::*;
                Some(match qt {
                    Q6_K => q6_k,
                    Q5_K => q5_k,
                    Q4_K => q4_k,
                    Q3_K => q3_k,
                    Q2_K => q2_k,
                    IQ4_XS => iq4_xs,
                    IQ3_S => iq3_s,
                    IQ3_XXS => iq3_xxs,
                    IQ2_XXS => iq2_xxs,
                    IQ2_XS => iq2_xs,
                    IQ2_S => iq2_s,
                    Q8_0 => q8_0,
                    Q4_0 => q4_0,
                    IQ4_NL => iq4_nl,
                    F32 => super::dot_f32,
                    BF16 => super::dot_bf16,
                    F16 => super::dot_f16,
                    _ => return None,
                })
            }
        }
    };
}

kernels!(base, "neon", dot_base);
kernels!(dp, "dotprod", dot_dp);

fn dot_f32(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    unsafe {
        let wp = w.as_ptr() as *const f32;
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            for k in 0..4 {
                acc[k] = vfmaq_f32(acc[k], vld1q_f32(wp.add(i + 4 * k)), vld1q_f32(x.as_ptr().add(i + 4 * k)));
            }
            i += 16;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
        while i < n {
            s += std::ptr::read_unaligned(wp.add(i)) * x[i];
            i += 1;
        }
        s
    }
}

fn dot_bf16(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    unsafe {
        let wp = w.as_ptr() as *const u16;
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let h = vld1q_u16(wp.add(i));
            let lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(h)));
            let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(h));
            a0 = vfmaq_f32(a0, lo, vld1q_f32(x.as_ptr().add(i)));
            a1 = vfmaq_f32(a1, hi, vld1q_f32(x.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(a0, a1));
        while i < n {
            s += bf16_to_f32(std::ptr::read_unaligned(wp.add(i))) * x[i];
            i += 1;
        }
        s
    }
}

fn dot_f16(n: usize, w: &[u8], a: &QAct) -> f32 {
    let x = f32a(a);
    if !std::arch::is_aarch64_feature_detected!("fp16") {
        return super::vec_dot_scalar(QType::F16, n, w, a);
    }
    unsafe {
        let wp = w.as_ptr() as *const u16;
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= n {
            let (lo, hi) = cvt_f16x8(vld1q_u16(wp.add(i)));
            a0 = vfmaq_f32(a0, lo, vld1q_f32(x.as_ptr().add(i)));
            a1 = vfmaq_f32(a1, hi, vld1q_f32(x.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(a0, a1));
        while i < n {
            s += f16_to_f32(std::ptr::read_unaligned(wp.add(i))) * x[i];
            i += 1;
        }
        s
    }
}

pub fn dot_fn(qt: QType, isa: Isa) -> Option<DotFn> {
    match isa {
        Isa::NeonDotprod | Isa::NeonI8mm => dp::dot_fn(qt),
        _ => base::dot_fn(qt),
    }
}
