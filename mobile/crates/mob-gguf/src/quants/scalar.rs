//! Scalar reference: ggml-exact dequantization (`dequantize_row_*` in ggml-quants.c, same float op order)
//! and integer-exact dot products against Q8_K / Q8_0 activations.
use super::blocks::*;
use crate::grids::*;
use crate::QType;

pub(crate) const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const IQ1S_DELTA: f32 = 0.125;

#[inline(always)]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

#[inline(always)]
fn grid_byte(g: u64, j: usize) -> u8 {
    (g >> (8 * j)) as u8
}

/// Q3_K 6-bit scales unpack (ggml kmask1/kmask2 dance), returns 16 signed scales (still +32 biased removed).
pub fn q3k_scales(sc12: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x03030303;
    const KMASK2: u32 = 0x0f0f0f0f;
    let mut aux = [rd32(sc12, 0), rd32(sc12, 4), rd32(sc12, 8), 0u32];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut out = [0i8; 16];
    for i in 0..4 {
        let b = aux[i].to_le_bytes();
        for k in 0..4 {
            out[i * 4 + k] = (b[k] as i8).wrapping_sub(32);
        }
    }
    out
}

/// Dequantize one block (`x` = one block's bytes) into `y` (block_size floats). ggml float-op order.
pub fn dequant_block(qt: QType, x: &[u8], y: &mut [f32]) {
    use QType::*;
    match qt {
        F32 => y[0] = f32::from_le_bytes([x[0], x[1], x[2], x[3]]),
        F16 => y[0] = f16_to_f32(rd16(x, 0)),
        BF16 => y[0] = bf16_to_f32(rd16(x, 0)),
        Q8_0 => {
            let d = f16_to_f32(rd16(x, 0));
            for j in 0..32 {
                y[j] = (x[2 + j] as i8) as f32 * d;
            }
        }
        Q4_0 => {
            let d = f16_to_f32(rd16(x, 0));
            for j in 0..16 {
                let q = x[2 + j];
                y[j] = ((q & 0xF) as i32 - 8) as f32 * d;
                y[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
            }
        }
        Q4_1 => {
            let d = f16_to_f32(rd16(x, 0));
            let m = f16_to_f32(rd16(x, 2));
            for j in 0..16 {
                let q = x[4 + j];
                y[j] = (q & 0xF) as f32 * d + m;
                y[j + 16] = (q >> 4) as f32 * d + m;
            }
        }
        Q5_0 => {
            let d = f16_to_f32(rd16(x, 0));
            let qh = rd32(x, 2);
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as u8;
                let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                let q = x[6 + j];
                y[j] = (((q & 0xF) | xh0) as i32 - 16) as f32 * d;
                y[j + 16] = (((q >> 4) | xh1) as i32 - 16) as f32 * d;
            }
        }
        Q5_1 => {
            let d = f16_to_f32(rd16(x, 0));
            let m = f16_to_f32(rd16(x, 2));
            let qh = rd32(x, 4);
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as u8;
                let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                let q = x[8 + j];
                y[j] = ((q & 0xF) | xh0) as f32 * d + m;
                y[j + 16] = ((q >> 4) | xh1) as f32 * d + m;
            }
        }
        Q2_K => {
            let sc = &x[0..16];
            let q = &x[16..80];
            let d = f16_to_f32(rd16(x, 80));
            let min = f16_to_f32(rd16(x, 82));
            let mut is = 0;
            let mut yi = 0;
            for n in 0..2 {
                let qq = &q[n * 32..n * 32 + 32];
                let mut shift = 0;
                for _j in 0..4 {
                    let s = sc[is];
                    is += 1;
                    let dl = d * (s & 0xF) as f32;
                    let ml = min * (s >> 4) as f32;
                    for l in 0..16 {
                        y[yi] = dl * ((qq[l] >> shift) & 3) as i8 as f32 - ml;
                        yi += 1;
                    }
                    let s = sc[is];
                    is += 1;
                    let dl = d * (s & 0xF) as f32;
                    let ml = min * (s >> 4) as f32;
                    for l in 0..16 {
                        y[yi] = dl * ((qq[l + 16] >> shift) & 3) as i8 as f32 - ml;
                        yi += 1;
                    }
                    shift += 2;
                }
            }
        }
        Q3_K => {
            let hm = &x[0..32];
            let q = &x[32..96];
            let scales = q3k_scales(&x[96..108]);
            let d_all = f16_to_f32(rd16(x, 108));
            let mut is = 0;
            let mut m: u8 = 1;
            let mut yi = 0;
            for n in 0..2 {
                let qq = &q[n * 32..n * 32 + 32];
                let mut shift = 0;
                for _j in 0..4 {
                    let dl = d_all * scales[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((qq[l] >> shift) & 3) as i8 - if hm[l] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * v as f32;
                        yi += 1;
                    }
                    let dl = d_all * scales[is] as f32;
                    is += 1;
                    for l in 0..16 {
                        let v = ((qq[l + 16] >> shift) & 3) as i8 - if hm[l + 16] & m != 0 { 0 } else { 4 };
                        y[yi] = dl * v as f32;
                        yi += 1;
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
        Q4_K => {
            let d = f16_to_f32(rd16(x, 0));
            let min = f16_to_f32(rd16(x, 2));
            let sc = &x[4..16];
            let q = &x[16..144];
            let mut is = 0;
            for j in 0..4 {
                let (s, m) = get_scale_min_k4(is, sc);
                let d1 = d * s as f32;
                let m1 = min * m as f32;
                let (s, m) = get_scale_min_k4(is + 1, sc);
                let d2 = d * s as f32;
                let m2 = min * m as f32;
                let qq = &q[j * 32..j * 32 + 32];
                for l in 0..32 {
                    y[j * 64 + l] = d1 * (qq[l] & 0xF) as f32 - m1;
                }
                for l in 0..32 {
                    y[j * 64 + 32 + l] = d2 * (qq[l] >> 4) as f32 - m2;
                }
                is += 2;
            }
        }
        Q5_K => {
            let d = f16_to_f32(rd16(x, 0));
            let min = f16_to_f32(rd16(x, 2));
            let sc = &x[4..16];
            let qh = &x[16..48];
            let ql = &x[48..176];
            let mut is = 0;
            let (mut u1, mut u2) = (1u8, 2u8);
            for j in 0..4 {
                let (s, m) = get_scale_min_k4(is, sc);
                let d1 = d * s as f32;
                let m1 = min * m as f32;
                let (s, m) = get_scale_min_k4(is + 1, sc);
                let d2 = d * s as f32;
                let m2 = min * m as f32;
                let qq = &ql[j * 32..j * 32 + 32];
                for l in 0..32 {
                    y[j * 64 + l] = d1 * ((qq[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32 - m1;
                }
                for l in 0..32 {
                    y[j * 64 + 32 + l] = d2 * ((qq[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32 - m2;
                }
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        Q6_K => {
            let d = f16_to_f32(rd16(x, 208));
            for n in 0..2 {
                let ql = &x[n * 64..n * 64 + 64];
                let qh = &x[128 + n * 32..128 + n * 32 + 32];
                let sc = &x[192 + n * 8..192 + n * 8 + 8];
                let yy = &mut y[n * 128..n * 128 + 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    yy[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    yy[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    yy[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    yy[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
        Q8_K => {
            let d = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
            for j in 0..256 {
                y[j] = d * (x[4 + j] as i8) as f32;
            }
        }
        IQ2_XXS => {
            let d = f16_to_f32(rd16(x, 0));
            for ib32 in 0..8 {
                let a0 = rd32(x, 2 + 8 * ib32);
                let a1 = rd32(x, 2 + 8 * ib32 + 4);
                let aux8 = a0.to_le_bytes();
                let db = d * (0.5f32 + (a1 >> 28) as f32) * 0.25f32;
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[aux8[l] as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let s = if signs & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0 };
                        y[ib32 * 32 + l * 8 + j] = db * grid_byte(grid, j) as f32 * s;
                    }
                }
            }
        }
        IQ2_XS => {
            let d = f16_to_f32(rd16(x, 0));
            let scales = &x[66..74];
            for ib32 in 0..8 {
                let db = [
                    d * (0.5f32 + (scales[ib32] & 0xF) as f32) * 0.25f32,
                    d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32,
                ];
                for l in 0..4 {
                    let q = rd16(x, 2 + 2 * (4 * ib32 + l));
                    let grid = IQ2XS_GRID[(q & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        let s = if signs & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0 };
                        y[ib32 * 32 + l * 8 + j] = db[l / 2] * grid_byte(grid, j) as f32 * s;
                    }
                }
            }
        }
        IQ2_S => {
            let d = f16_to_f32(rd16(x, 0));
            let qs = &x[2..34];
            let signs = &x[34..66];
            let qh = &x[66..74];
            let scales = &x[74..82];
            for ib32 in 0..8 {
                let db = [
                    d * (0.5f32 + (scales[ib32] & 0xF) as f32) * 0.25f32,
                    d * (0.5f32 + (scales[ib32] >> 4) as f32) * 0.25f32,
                ];
                for l in 0..4 {
                    let dl = db[l / 2];
                    let idx = qs[ib32 * 4 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = IQ2S_GRID[idx];
                    let sg = signs[ib32 * 4 + l];
                    for j in 0..8 {
                        let s = if sg & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0 };
                        y[ib32 * 32 + l * 8 + j] = dl * grid_byte(grid, j) as f32 * s;
                    }
                }
            }
        }
        IQ3_XXS => {
            let d = f16_to_f32(rd16(x, 0));
            let qs = &x[2..66];
            let sas = &x[66..98];
            for ib32 in 0..8 {
                let aux32 = rd32(sas, 4 * ib32);
                let db = d * (0.5f32 + (aux32 >> 28) as f32) * 0.5f32;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize] as u64;
                    let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize] as u64;
                    for j in 0..4 {
                        let s1 = if signs & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0 };
                        let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0f32 } else { 1.0 };
                        y[ib32 * 32 + l * 8 + j] = db * grid_byte(g1, j) as f32 * s1;
                        y[ib32 * 32 + l * 8 + j + 4] = db * grid_byte(g2, j) as f32 * s2;
                    }
                }
            }
        }
        IQ3_S => {
            let d = f16_to_f32(rd16(x, 0));
            let qs = &x[2..66];
            let qh = &x[66..74];
            let signs = &x[74..106];
            let scales = &x[106..110];
            let mut yi = 0;
            for ib32 in (0..8).step_by(2) {
                let db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xF) as i32) as f32;
                let db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4) as i32) as f32;
                for (half, db) in [(0usize, db1), (1usize, db2)] {
                    let ib = ib32 + half;
                    let q = &qs[ib * 8..ib * 8 + 8];
                    let h = qh[ib] as usize;
                    let sg = &signs[ib * 4..ib * 4 + 4];
                    for l in 0..4 {
                        let g1 = IQ3S_GRID[q[2 * l] as usize | ((h << (8 - 2 * l)) & 256)] as u64;
                        let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)] as u64;
                        for j in 0..4 {
                            let s1 = if sg[l] & KMASK_IQ2XS[j] != 0 { -1.0f32 } else { 1.0 };
                            let s2 = if sg[l] & KMASK_IQ2XS[j + 4] != 0 { -1.0f32 } else { 1.0 };
                            y[yi + j] = db * grid_byte(g1, j) as f32 * s1;
                            y[yi + j + 4] = db * grid_byte(g2, j) as f32 * s2;
                        }
                        yi += 8;
                    }
                }
            }
        }
        IQ1_S => {
            let d = f16_to_f32(rd16(x, 0));
            let qs = &x[2..34];
            for ib in 0..8 {
                let qh = rd16(x, 34 + 2 * ib);
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
                for l in 0..4 {
                    let g = IQ1S_GRID[qs[ib * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
                    for j in 0..8 {
                        y[ib * 32 + l * 8 + j] = dl * (grid_byte(g, j) as i8 as f32 + delta);
                    }
                }
            }
        }
        IQ4_NL => {
            let d = f16_to_f32(rd16(x, 0));
            for j in 0..16 {
                y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 0xF) as usize] as f32;
                y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
            }
        }
        IQ4_XS => {
            let d = f16_to_f32(rd16(x, 0));
            let sh = rd16(x, 2);
            let sl = &x[4..8];
            let qs = &x[8..136];
            for ib in 0..8 {
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let dl = d * (ls - 32) as f32;
                for j in 0..16 {
                    y[ib * 32 + j] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize] as f32;
                    y[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize] as f32;
                }
            }
        }
        IQ1_M | I8 | I16 | I32 | I64 | F64 => unimplemented!("dequant {qt:?}"),
    }
}

/// Dequantize a row of `y.len()` elements.
pub fn dequant_row(qt: QType, x: &[u8], y: &mut [f32]) {
    let bs = qt.block_size();
    let ts = qt.type_size();
    assert_eq!(x.len(), qt.row_bytes(y.len()));
    for (xb, yb) in x.chunks_exact(ts).zip(y.chunks_exact_mut(bs)) {
        dequant_block(qt, xb, yb);
    }
}

/// Integer view of a 256-element super-block: value_i = post * d * sc[i/16] * q[i] - dmin * m[i/16].
pub struct Unpacked {
    pub q: [i8; 256],
    pub sc: [i32; 16],
    pub m: [i32; 16],
    pub d: f32,
    pub dmin: f32,
    pub post: f32,
}

/// Unpack a K/IQ super-block into integers (used by the scalar dot and by generic SIMD fallbacks).
pub fn unpack_superblock(qt: QType, x: &[u8]) -> Unpacked {
    use QType::*;
    let mut u = Unpacked { q: [0; 256], sc: [0; 16], m: [0; 16], d: 0.0, dmin: 0.0, post: 1.0 };
    match qt {
        Q2_K => {
            let sc = &x[0..16];
            let q = &x[16..80];
            u.d = f16_to_f32(rd16(x, 80));
            u.dmin = f16_to_f32(rd16(x, 82));
            for g in 0..16 {
                u.sc[g] = (sc[g] & 0xF) as i32;
                u.m[g] = (sc[g] >> 4) as i32;
            }
            for i in 0..256 {
                let n = i / 128;
                let j = (i % 128) / 32;
                let r = i % 32;
                u.q[i] = ((q[n * 32 + r] >> (2 * j)) & 3) as i8;
            }
        }
        Q3_K => {
            let hm = &x[0..32];
            let q = &x[32..96];
            let scales = q3k_scales(&x[96..108]);
            u.d = f16_to_f32(rd16(x, 108));
            for g in 0..16 {
                u.sc[g] = scales[g] as i32;
            }
            for i in 0..256 {
                let n = i / 128;
                let j = (i % 128) / 32;
                let r = i % 32;
                let m = 1u8 << (n * 4 + j);
                u.q[i] = ((q[n * 32 + r] >> (2 * j)) & 3) as i8 - if hm[r] & m != 0 { 0 } else { 4 };
            }
        }
        Q4_K | Q5_K => {
            u.d = f16_to_f32(rd16(x, 0));
            u.dmin = f16_to_f32(rd16(x, 2));
            let sc = &x[4..16];
            for s in 0..8 {
                let (a, b) = get_scale_min_k4(s, sc);
                u.sc[2 * s] = a as i32;
                u.sc[2 * s + 1] = a as i32;
                u.m[2 * s] = b as i32;
                u.m[2 * s + 1] = b as i32;
            }
            if qt == Q4_K {
                let q = &x[16..144];
                for j in 0..4 {
                    for l in 0..32 {
                        u.q[j * 64 + l] = (q[j * 32 + l] & 0xF) as i8;
                        u.q[j * 64 + 32 + l] = (q[j * 32 + l] >> 4) as i8;
                    }
                }
            } else {
                let qh = &x[16..48];
                let ql = &x[48..176];
                for j in 0..4 {
                    for l in 0..32 {
                        let h1 = (qh[l] >> (2 * j)) & 1;
                        let h2 = (qh[l] >> (2 * j + 1)) & 1;
                        u.q[j * 64 + l] = ((ql[j * 32 + l] & 0xF) | (h1 << 4)) as i8;
                        u.q[j * 64 + 32 + l] = ((ql[j * 32 + l] >> 4) | (h2 << 4)) as i8;
                    }
                }
            }
        }
        Q6_K => {
            u.d = f16_to_f32(rd16(x, 208));
            for g in 0..16 {
                u.sc[g] = (x[192 + g] as i8) as i32;
            }
            for n in 0..2 {
                let ql = &x[n * 64..n * 64 + 64];
                let qh = &x[128 + n * 32..128 + n * 32 + 32];
                for l in 0..32 {
                    u.q[n * 128 + l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                    u.q[n * 128 + l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    u.q[n * 128 + l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    u.q[n * 128 + l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                }
            }
        }
        IQ2_XXS => {
            u.d = f16_to_f32(rd16(x, 0));
            u.post = 0.125;
            for ib32 in 0..8 {
                let a0 = rd32(x, 2 + 8 * ib32);
                let a1 = rd32(x, 2 + 8 * ib32 + 4);
                let ls = 2 * (a1 >> 28) as i32 + 1;
                u.sc[2 * ib32] = ls;
                u.sc[2 * ib32 + 1] = ls;
                let aux8 = a0.to_le_bytes();
                for l in 0..4 {
                    let grid = IQ2XXS_GRID[aux8[l] as usize];
                    let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
                    for j in 0..8 {
                        let v = grid_byte(grid, j) as i8;
                        u.q[ib32 * 32 + l * 8 + j] = if signs & KMASK_IQ2XS[j] != 0 { -v } else { v };
                    }
                }
            }
        }
        IQ2_XS => {
            u.d = f16_to_f32(rd16(x, 0));
            u.post = 0.125;
            let scales = &x[66..74];
            for ib32 in 0..8 {
                u.sc[2 * ib32] = 2 * (scales[ib32] & 0xF) as i32 + 1;
                u.sc[2 * ib32 + 1] = 2 * (scales[ib32] >> 4) as i32 + 1;
                for l in 0..4 {
                    let q = rd16(x, 2 + 2 * (4 * ib32 + l));
                    let grid = IQ2XS_GRID[(q & 511) as usize];
                    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                    for j in 0..8 {
                        let v = grid_byte(grid, j) as i8;
                        u.q[ib32 * 32 + l * 8 + j] = if signs & KMASK_IQ2XS[j] != 0 { -v } else { v };
                    }
                }
            }
        }
        IQ2_S => {
            u.d = f16_to_f32(rd16(x, 0));
            u.post = 0.125;
            let qs = &x[2..34];
            let signs = &x[34..66];
            let qh = &x[66..74];
            let scales = &x[74..82];
            for ib32 in 0..8 {
                u.sc[2 * ib32] = 2 * (scales[ib32] & 0xF) as i32 + 1;
                u.sc[2 * ib32 + 1] = 2 * (scales[ib32] >> 4) as i32 + 1;
                for l in 0..4 {
                    let idx = qs[ib32 * 4 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let grid = IQ2S_GRID[idx];
                    let sg = signs[ib32 * 4 + l];
                    for j in 0..8 {
                        let v = grid_byte(grid, j) as i8;
                        u.q[ib32 * 32 + l * 8 + j] = if sg & KMASK_IQ2XS[j] != 0 { -v } else { v };
                    }
                }
            }
        }
        IQ3_XXS => {
            u.d = f16_to_f32(rd16(x, 0));
            u.post = 0.25;
            let qs = &x[2..66];
            let sas = &x[66..98];
            for ib32 in 0..8 {
                let aux32 = rd32(sas, 4 * ib32);
                let ls = 2 * (aux32 >> 28) as i32 + 1;
                u.sc[2 * ib32] = ls;
                u.sc[2 * ib32 + 1] = ls;
                for l in 0..4 {
                    let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                    let g1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize] as u64;
                    let g2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize] as u64;
                    for j in 0..4 {
                        let v1 = grid_byte(g1, j) as i8;
                        let v2 = grid_byte(g2, j) as i8;
                        u.q[ib32 * 32 + l * 8 + j] = if signs & KMASK_IQ2XS[j] != 0 { -v1 } else { v1 };
                        u.q[ib32 * 32 + l * 8 + j + 4] = if signs & KMASK_IQ2XS[j + 4] != 0 { -v2 } else { v2 };
                    }
                }
            }
        }
        IQ3_S => {
            u.d = f16_to_f32(rd16(x, 0));
            let qs = &x[2..66];
            let qh = &x[66..74];
            let signs = &x[74..106];
            let scales = &x[106..110];
            for ib in 0..8 {
                let s = if ib % 2 == 0 { scales[ib / 2] & 0xF } else { scales[ib / 2] >> 4 };
                u.sc[2 * ib] = 1 + 2 * s as i32;
                u.sc[2 * ib + 1] = 1 + 2 * s as i32;
                let q = &qs[ib * 8..ib * 8 + 8];
                let h = qh[ib] as usize;
                let sg = &signs[ib * 4..ib * 4 + 4];
                for l in 0..4 {
                    let g1 = IQ3S_GRID[q[2 * l] as usize | ((h << (8 - 2 * l)) & 256)] as u64;
                    let g2 = IQ3S_GRID[q[2 * l + 1] as usize | ((h << (7 - 2 * l)) & 256)] as u64;
                    for j in 0..4 {
                        let v1 = grid_byte(g1, j) as i8;
                        let v2 = grid_byte(g2, j) as i8;
                        u.q[ib * 32 + l * 8 + j] = if sg[l] & KMASK_IQ2XS[j] != 0 { -v1 } else { v1 };
                        u.q[ib * 32 + l * 8 + j + 4] = if sg[l] & KMASK_IQ2XS[j + 4] != 0 { -v2 } else { v2 };
                    }
                }
            }
        }
        IQ4_XS => {
            u.d = f16_to_f32(rd16(x, 0));
            let sh = rd16(x, 2);
            let sl = &x[4..8];
            let qs = &x[8..136];
            for ib in 0..8 {
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                u.sc[2 * ib] = ls - 32;
                u.sc[2 * ib + 1] = ls - 32;
                for j in 0..16 {
                    u.q[ib * 32 + j] = KVALUES_IQ4NL[(qs[ib * 16 + j] & 0xF) as usize];
                    u.q[ib * 32 + j + 16] = KVALUES_IQ4NL[(qs[ib * 16 + j] >> 4) as usize];
                }
            }
        }
        _ => panic!("unpack_superblock: {qt:?} is not a 256-element K/IQ type"),
    }
    u
}

/// Scalar reference dot of one weight row (`n` elements) with quantized activations.
/// K/IQ types: Σ_blocks [ (post·d·y.d) · Σ_g sc_g Σ q·y  −  (dmin·y.d) · Σ_g m_g bsum_g ].
/// 32-blocks with Q8_0: Σ_blocks (d_x·d_y) · Σ q·y (Q4_1/Q5_1: + m·d_y·Σy).
pub fn vec_dot_scalar(qt: QType, n: usize, w: &[u8], act: &QAct) -> f32 {
    use QType::*;
    match (qt, act) {
        (F32 | F16 | BF16, QAct::F32(a)) => {
            let mut s = 0.0f32;
            let mut tmp = [0.0f32];
            for i in 0..n {
                dequant_block(qt, &w[i * qt.type_size()..], &mut tmp);
                s += tmp[0] * a[i];
            }
            s
        }
        (Q8_0 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | IQ4_NL, QAct::Q80(a)) => {
            let ts = qt.type_size();
            let mut sumf = 0.0f32;
            let mut tmpf = [0.0f32; 32];
            for (b, yb) in a.iter().enumerate().take(n / 32) {
                let xb = &w[b * ts..(b + 1) * ts];
                let q: [i32; 32] = match qt {
                    Q8_0 => std::array::from_fn(|j| (xb[2 + j] as i8) as i32),
                    Q4_0 => std::array::from_fn(|j| if j < 16 { (xb[2 + j] & 0xF) as i32 - 8 } else { (xb[2 + j - 16] >> 4) as i32 - 8 }),
                    IQ4_NL => std::array::from_fn(|j| {
                        if j < 16 { KVALUES_IQ4NL[(xb[2 + j] & 0xF) as usize] as i32 } else { KVALUES_IQ4NL[(xb[2 + j - 16] >> 4) as usize] as i32 }
                    }),
                    _ => {
                        // Q4_1/Q5_0/Q5_1: integer part via dequant with d=1 semantics
                        dequant_block(qt, xb, &mut tmpf);
                        let mut s = 0.0f32;
                        for j in 0..32 {
                            s += tmpf[j] * yb.qs[j] as f32;
                        }
                        sumf += s * f16_to_f32(yb.d);
                        continue;
                    }
                };
                let mut sumi = 0i32;
                for j in 0..32 {
                    sumi += q[j] * yb.qs[j] as i32;
                }
                sumf += sumi as f32 * (f16_to_f32(rd16(xb, 0)) * f16_to_f32(yb.d));
            }
            sumf
        }
        (_, QAct::Q8K(a)) => {
            let ts = qt.type_size();
            let mut sumf = 0.0f32;
            for (b, yb) in a.iter().enumerate().take(n / 256) {
                let xb = &w[b * ts..(b + 1) * ts];
                if qt == IQ1_S {
                    sumf += iq1s_block_dot(xb, yb);
                    continue;
                }
                let u = unpack_superblock(qt, xb);
                let mut isum = 0i32;
                let mut msum = 0i32;
                for g in 0..16 {
                    let mut s = 0i32;
                    for k in 0..16 {
                        s += u.q[g * 16 + k] as i32 * yb.qs[g * 16 + k] as i32;
                    }
                    isum += u.sc[g] * s;
                    msum += u.m[g] * yb.bsums[g] as i32;
                }
                sumf += (u.post * u.d * yb.d) * isum as f32 - (u.dmin * yb.d) * msum as f32;
            }
            sumf
        }
        _ => panic!("vec_dot_scalar: {qt:?} with mismatched activation type"),
    }
}

fn iq1s_block_dot(x: &[u8], y: &BlockQ8K) -> f32 {
    let d = f16_to_f32(rd16(x, 0));
    let qs = &x[2..34];
    let mut sumi1 = 0i32;
    let mut sumi2 = 0i32;
    for ib in 0..8 {
        let qh = rd16(x, 34 + 2 * ib);
        let ls = 2 * ((qh >> 12) & 7) as i32 + 1;
        let delta = if qh & 0x8000 != 0 { -1 } else { 1 };
        let mut lsum = 0i32;
        for l in 0..4 {
            let g = IQ1S_GRID[qs[ib * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8)];
            for j in 0..8 {
                lsum += (grid_byte(g, j) as i8) as i32 * y.qs[ib * 32 + l * 8 + j] as i32;
            }
        }
        sumi1 += ls * lsum;
        sumi2 += ls * delta * (y.bsums[2 * ib] as i32 + y.bsums[2 * ib + 1] as i32);
    }
    d * y.d * (sumi1 as f32 + IQ1S_DELTA * sumi2 as f32)
}
