//! Weight repacks done at load time.
//! * BI (block-interleaved) for the Adreno matvec: block-major order so neighbouring rows (work-items) read
//!   neighbouring memory. Same bytes, different order: no quality impact.
//! * HTP repacks (w8 / w4 per-channel symmetric) live in `crate::qnn::repack`.
use mob_core::quant::QType;

/// Bytes per "block" as seen by the OpenCL kernels (F32/F16/BF16 are treated as 32-element blocks).
pub fn cl_block(qt: QType) -> (usize, usize) {
    match qt {
        QType::F32 => (32, 128),
        QType::F16 | QType::BF16 => (32, 64),
        _ => (qt.block_size(), qt.type_size()),
    }
}

/// AOS (GGUF row-major blocks) -> BI: out[(b*rows + r)*ts ..] = in[r*row_bytes + b*ts ..]
pub fn repack_bi(qt: QType, rows: usize, cols: usize, src: &[u8]) -> Vec<u8> {
    let (qk, ts) = cl_block(qt);
    let nb = cols / qk;
    let row_bytes = nb * ts;
    assert!(src.len() >= rows * row_bytes);
    let mut out = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for b in 0..nb {
            let s = r * row_bytes + b * ts;
            let d = (b * rows + r) * ts;
            out[d..d + ts].copy_from_slice(&src[s..s + ts]);
        }
    }
    out
}

/// Inverse of [`repack_bi`] (tests).
pub fn unpack_bi(qt: QType, rows: usize, cols: usize, src: &[u8]) -> Vec<u8> {
    let (qk, ts) = cl_block(qt);
    let nb = cols / qk;
    let row_bytes = nb * ts;
    let mut out = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for b in 0..nb {
            let d = r * row_bytes + b * ts;
            let s = (b * rows + r) * ts;
            out[d..d + ts].copy_from_slice(&src[s..s + ts]);
        }
    }
    out
}

/// Qtypes with an SOA ("split planes") decode layout, see kernels/soa.cl. F32/F16/BF16 use their GGUF rows.
pub fn soa_supported(qt: QType) -> bool {
    matches!(qt, QType::F32 | QType::F16 | QType::BF16 | QType::Q8_0 | QType::Q4_K | QType::Q5_K | QType::Q6_K)
}

fn up64(v: usize) -> usize {
    (v + 63) & !63
}

/// AOS (GGUF) -> SOA planes (same payload bytes + <=64 B padding per plane; no quality impact).
/// Returns None for qtypes without an SOA layout or shapes it cannot express (cols % 256 for K-quants).
pub fn repack_soa(qt: QType, rows: usize, cols: usize, src: &[u8]) -> Option<Vec<u8>> {
    let n = rows * cols;
    match qt {
        QType::F32 | QType::F16 | QType::BF16 => Some(src[..qt.row_bytes(cols) * rows].to_vec()),
        QType::Q8_0 => {
            if cols % 32 != 0 {
                return None;
            }
            let p1 = up64(n);
            let mut out = vec![0u8; p1 + up64(rows * cols / 32 * 2)];
            for (b, blk) in src[..n / 32 * 34].chunks_exact(34).enumerate() {
                out[b * 32..b * 32 + 32].copy_from_slice(&blk[2..34]);
                out[p1 + 2 * b..p1 + 2 * b + 2].copy_from_slice(&blk[0..2]);
            }
            Some(out)
        }
        QType::Q4_K | QType::Q5_K | QType::Q6_K => {
            if cols % 256 != 0 {
                return None;
            }
            let ts = qt.type_size();
            let nb = n / 256;
            let qh_bpw = match qt {
                QType::Q4_K => 0,
                QType::Q5_K => 1,
                _ => 2,
            };
            let pqh = up64(n / 2);
            let after_qh = pqh + if qh_bpw == 0 { 0 } else { up64(n * qh_bpw / 8) };
            let total = match qt {
                QType::Q6_K => after_qh + up64(n / 16) + up64(nb * 2),
                _ => after_qh + up64(nb * 16),
            };
            let mut out = vec![0u8; total];
            // per-block plane slices: QL 128 B, QH 0/32/64 B, (Q6_K) SC 16 B + D 2 B, (Q4/5_K) HDR 16 B
            let qhb = 32 * qh_bpw;
            let (ql, rest) = out.split_at_mut(pqh);
            let (qhp, rest) = rest.split_at_mut(after_qh - pqh);
            let (p3, p4): (&mut [u8], &mut [u8]) = if qt == QType::Q6_K {
                let (a, b) = rest.split_at_mut(up64(n / 16));
                (a, b)
            } else {
                (rest, &mut [][..])
            };
            let src = &src[..nb * ts];
            let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4).min(16).max(1);
            let per = nb.div_ceil(threads).max(1);
            std::thread::scope(|sc| {
                let mut ql = &mut ql[..nb * 128];
                let mut qhp = &mut qhp[..nb * qhb];
                let p3len = if qt == QType::Q6_K { nb * 16 } else { nb * 16 };
                let mut p3 = &mut p3[..p3len];
                let mut p4 = if qt == QType::Q6_K { &mut p4[..nb * 2] } else { &mut p4[..0] };
                let mut b0 = 0;
                while b0 < nb {
                    let cnt = per.min(nb - b0);
                    let (a_ql, r_ql) = std::mem::take(&mut ql).split_at_mut(cnt * 128);
                    ql = r_ql;
                    let (a_qh, r_qh) = std::mem::take(&mut qhp).split_at_mut(cnt * qhb);
                    qhp = r_qh;
                    let (a_3, r_3) = std::mem::take(&mut p3).split_at_mut(cnt * 16);
                    p3 = r_3;
                    let n4 = if qt == QType::Q6_K { cnt * 2 } else { 0 };
                    let (a_4, r_4) = std::mem::take(&mut p4).split_at_mut(n4);
                    p4 = r_4;
                    let sblk = &src[b0 * ts..(b0 + cnt) * ts];
                    sc.spawn(move || soa_kquant_blocks(qt, sblk, a_ql, a_qh, a_3, a_4));
                    b0 += cnt;
                }
            });
            Some(out)
        }
        _ => None,
    }
}

/// Repack `src` (whole K-quant blocks) into the SOA planes of those blocks (see `repack_soa`).
fn soa_kquant_blocks(qt: QType, src: &[u8], ql: &mut [u8], qh: &mut [u8], p3: &mut [u8], p4: &mut [u8]) {
    let ts = qt.type_size();
    for (b, blk) in src.chunks_exact(ts).enumerate() {
        let ql = &mut ql[b * 128..b * 128 + 128];
        match qt {
            QType::Q4_K | QType::Q5_K => {
                let qs = if qt == QType::Q4_K { &blk[16..144] } else { &blk[48..176] };
                // element e: chunk c = e/64, half h = (e%64)/32, l = e%32 -> nibble (qs[32c+l] >> 4h) & 15
                for e in (0..256).step_by(2) {
                    let nib = |e: usize| (qs[32 * (e / 64) + e % 32] >> (4 * ((e % 64) / 32))) & 15;
                    ql[e / 2] = nib(e) | (nib(e + 1) << 4);
                }
                if qt == QType::Q5_K {
                    let qhs = &blk[16..48];
                    let qh = &mut qh[b * 32..b * 32 + 32];
                    for g in 0..32 {
                        let mut v = 0u8;
                        for k in 0..8 {
                            let e = 8 * g + k;
                            v |= ((qhs[e % 32] >> (2 * (e / 64) + (e % 64) / 32)) & 1) << k;
                        }
                        qh[g] = v;
                    }
                }
                p3[b * 16..b * 16 + 16].copy_from_slice(&blk[0..16]);
            }
            _ => {
                let qhd = &mut qh[b * 64..b * 64 + 64];
                let val = |e: usize| {
                    let (nn, rem) = (e / 128, e % 128);
                    let (q4, l) = (rem / 32, rem % 32);
                    ((blk[64 * nn + (q4 & 1) * 32 + l] >> ((q4 >> 1) * 4)) & 15, (blk[128 + 32 * nn + l] >> (2 * q4)) & 3)
                };
                for e in (0..256).step_by(4) {
                    let (a, ha) = val(e);
                    let (b1, hb) = val(e + 1);
                    let (c, hc) = val(e + 2);
                    let (d, hd) = val(e + 3);
                    ql[e / 2] = a | (b1 << 4);
                    ql[e / 2 + 1] = c | (d << 4);
                    qhd[e / 4] = ha | (hb << 2) | (hc << 4) | (hd << 6);
                }
                p3[b * 16..b * 16 + 16].copy_from_slice(&blk[192..208]);
                p4[b * 2..b * 2 + 2].copy_from_slice(&blk[208..210]);
            }
        }
    }
}
