//! FP8 x FP8 tensor-core GEMM (prefill path) against CPU references.
//! Note: sm_89 FP8 mma accumulates with reduced precision inside one instruction chain (~1e-4 relative); the
//! kernel promotes to f32 every 128-wide k block (DeepSeek-V3 scheme), so same-quantization errors are ~1e-4.
mod common;
use common::*;
use moe_core::ffi::{self, G8Args, G8Set, G8Tile};
use moe_core::fp8;
use moe_core::gpu::{self, DenseFormat, DevLinear, Q8};

fn check(name: &str, got: &[f32], want: &[f32], tol: f32) {
    let e = rel_err(got, want);
    println!("{name}: rel_err {e:.3e} (tol {tol:.0e}), max_abs {:.3e}", max_abs(got, want));
    assert!(e <= tol, "{name}: rel err {e} > {tol}");
}

/// Per (row, 128 cols) activation quantization, dequantized (CPU reference of quant_rows).
fn quant_rows_ref(x: &[f32], m: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * k];
    for r in 0..m {
        let (q, s) = fp8::quantize_block(&x[r * k..(r + 1) * k], 1, k);
        out[r * k..(r + 1) * k].copy_from_slice(&fp8::dequantize_block(&q, &s, 1, k));
    }
    out
}

fn deq_q8(q: &Q8, m: usize, k: usize, s: &moe_api::cuda::Stream) -> Vec<f32> {
    let mut qb = vec![0u8; m * k];
    moe_api::cuda::memcpy_d2h(qb.as_mut_ptr(), q.q, m * k, s).unwrap();
    let sc = down_f32(q.s, m * k / 128, s);
    let mut out = vec![0f32; m * k];
    for r in 0..m {
        for c in 0..k {
            out[r * k + c] = fp8::fp8_to_f32(qb[r * k + c]) * sc[r * (k / 128) + c / 128];
        }
    }
    out
}

fn weight(rng: &mut Rng, rows: usize, cols: usize, s: &moe_api::cuda::Stream) -> (DevLinear, Vec<f32>, Vec<f32>) {
    let w = rbf_vec(&rng.vec(rows * cols, 0.05));
    let lin = DevLinear::from_bf16(&to_bf16_bytes(&w), rows, cols, DenseFormat::Fp8, s).unwrap();
    let (q, sc) = fp8::quantize_block(&w, rows, cols);
    (lin, fp8::dequantize_block(&q, &sc, rows, cols), w)
}

#[test]
fn gemm8_dense_f32() {
    let s = setup();
    let mut rng = Rng::new(11);
    for &(m, n, k) in &[(9usize, 256usize, 128usize), (100, 384, 512), (128, 200, 256), (300, 1024, 2048), (513, 128, 4096)] {
        let (lin, wq, wtrue) = weight(&mut rng, n, k, &s);
        let x = rbf_vec(&rng.vec(m * k, 1.0));
        let xd = up_bf16(&x, &s);
        let qb = zeros(Q8::bytes(m, k), &s);
        let q = Q8::view(qb.ptr(), m, k);
        gpu::quant_rows(xd.ptr(), k, None, m, k, &q, &s).unwrap();
        let xq = quant_rows_ref(&x, m, k);
        check(&format!("quant_rows {m}x{k}"), &deq_q8(&q, m, k, &s), &xq, 1e-6);
        let yd = zeros(m * n * 4, &s);
        gpu::gemm8_f32(&lin.lin(), &q, m, yd.ptr(), n, false, &s).unwrap();
        let got = down_f32(yd.ptr(), m * n, &s);
        check(&format!("gemm8 {m}x{n}x{k} vs same-quant ref"), &got, &matmul_ref(&wq, n, k, &xq, m), 5e-4);
        check(&format!("gemm8 {m}x{n}x{k} vs f32 (W8A8 rounding)"), &got, &matmul_ref(&wtrue, n, k, &x, m), 6e-2);
        gpu::gemm8_f32(&lin.lin(), &q, m, yd.ptr(), n, true, &s).unwrap();
        let got2 = down_f32(yd.ptr(), m * n, &s);
        check("accumulate", &got2, &got.iter().map(|v| 2.0 * v).collect::<Vec<_>>(), 1e-6);
        // through linear_q8 with a strided output
        let y2 = zeros(m * (n + 3) * 4, &s);
        let qb2 = zeros(Q8::bytes(m, k), &s);
        gpu::linear_q8(&lin.lin(), xd.ptr(), k, y2.ptr(), n + 3, m, false, qb2.ptr(), &s).unwrap();
        let g3 = down_f32(y2.ptr(), m * (n + 3), &s);
        let g3: Vec<f32> = (0..m).flat_map(|r| g3[r * (n + 3)..r * (n + 3) + n].to_vec()).collect();
        check("linear_q8 odd ldy", &g3, &got, 1e-6);
    }
}

#[test]
fn gemm8_silu_quant() {
    let s = setup();
    let mut rng = Rng::new(12);
    for &(m, n, k) in &[(70usize, 512usize, 256usize), (130, 128, 2048)] {
        let (g, gq, _) = weight(&mut rng, n, k, &s);
        let (u, uq, _) = weight(&mut rng, n, k, &s);
        let x = rbf_vec(&rng.vec(m * k, 1.0));
        let xd = up_bf16(&x, &s);
        let qb = zeros(Q8::bytes(m, k), &s);
        let q = Q8::view(qb.ptr(), m, k);
        gpu::quant_rows(xd.ptr(), k, None, m, k, &q, &s).unwrap();
        let xq = quant_rows_ref(&x, m, k);
        let hb = zeros(Q8::bytes(m, n), &s);
        let h = Q8::view(hb.ptr(), m, n);
        gpu::gemm8_silu(&g.lin(), &u.lin(), &q, m, &h, &s).unwrap();
        let got = deq_q8(&h, m, n, &s);
        let gr = matmul_ref(&gq, n, k, &xq, m);
        let ur = matmul_ref(&uq, n, k, &xq, m);
        let href: Vec<f32> = gr.iter().zip(&ur).map(|(&a, &b)| rbf(rbf(silu(rbf(a))) * rbf(b))).collect();
        // vs the quantized reference h (rare rounding-boundary flips) and vs unquantized h (fp8 rounding)
        check(&format!("silu_q {m}x{n}x{k} vs quantized ref"), &got, &quant_rows_ref(&href, m, n), 1e-2);
        check(&format!("silu_q {m}x{n}x{k} vs bf16 h"), &got, &href, 5e-2);
    }
}

#[test]
fn gemm8_grouped_scatter() {
    let s = setup();
    let mut rng = Rng::new(13);
    let (n, k, tokens) = (256usize, 512usize, 50usize);
    // three "experts", rows sorted by expert; tiles of <= 128 rows
    let counts = [3usize, 140, 61];
    let ws: Vec<_> = (0..3).map(|_| weight(&mut rng, n, k, &s)).collect();
    let m: usize = counts.iter().sum();
    let x = rbf_vec(&rng.vec(m * k, 1.0));
    let idx: Vec<i32> = (0..m).map(|i| ((i * 7 + 3) % tokens) as i32).collect();
    let wt: Vec<f32> = (0..m).map(|i| 0.1 + (i % 5) as f32 * 0.2).collect();
    let xd = up_bf16(&x, &s);
    let qb = zeros(Q8::bytes(m, k), &s);
    let q = Q8::view(qb.ptr(), m, k);
    gpu::quant_rows(xd.ptr(), k, None, m, k, &q, &s).unwrap();
    let xq = quant_rows_ref(&x, m, k);
    let bm = gpu::g8_bm(ffi::G8_SCATTER);
    let mut tiles = Vec::new();
    let mut row = 0;
    for (e, &c) in counts.iter().enumerate() {
        let mut r = 0;
        while r < c {
            let rows = (c - r).min(bm);
            tiles.push(G8Tile { row0: (row + r) as i32, rows: rows as i32, set: e as i32, pad: 0 });
            r += rows;
        }
        row += c;
    }
    let sets: Vec<G8Set> = ws.iter().map(|(l, _, _)| G8Set { w0: l.lin().w as *const u8, s0: l.lin().s, w1: std::ptr::null(), s1: std::ptr::null() }).collect();
    let set_bytes = unsafe { std::slice::from_raw_parts(sets.as_ptr() as *const u8, sets.len() * std::mem::size_of::<G8Set>()) };
    let sd = up_bytes(set_bytes, &s);
    let td = up_bytes(bytemuck::cast_slice(&tiles), &s);
    let idd = up_bytes(bytemuck::cast_slice(&idx), &s);
    let wtd = up_f32(&wt, &s);
    let init = rng.vec(tokens * n, 0.5);
    let yd = up_f32(&init, &s);
    let g = G8Args {
        a: q.q.as_ptr(),
        lda: k as i32,
        sa: q.s.as_ptr(),
        ldsa: (k / 128) as i32,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        sets: sd.ptr().as_ptr(),
        tiles: td.ptr().as_ptr(),
        mode: ffi::G8_SCATTER,
        y: yd.ptr().as_mut_ptr(),
        ldy: n as i32,
        idx: idd.ptr().as_ptr(),
        wt: wtd.ptr().as_ptr(),
        ..Default::default()
    };
    gpu::gemm8(&g, tiles.len(), &s).unwrap();
    let got = down_f32(yd.ptr(), tokens * n, &s);
    let mut want = init.clone();
    let mut row = 0;
    for (e, &c) in counts.iter().enumerate() {
        let y = matmul_ref(&ws[e].1, n, k, &xq[row * k..(row + c) * k], c);
        for i in 0..c {
            let t = idx[row + i] as usize;
            for j in 0..n {
                want[t * n + j] += wt[row + i] * rbf(y[i * n + j]);
            }
        }
        row += c;
    }
    check("grouped scatter", &got, &want, 2e-3);
}

/// Throughput of the FP8 GEMM at prefill shapes (run with --release --ignored --nocapture).
#[test]
#[ignore]
fn gemm8_bench() {
    let s = setup();
    let mut rng = Rng::new(14);
    for &(m, n, k) in &[(512usize, 8192usize, 2048usize), (2048, 8192, 2048), (2048, 2048, 4096), (4096, 1024, 2048), (2048, 256, 8192)] {
        let (lin, _, _) = weight(&mut rng, n, k, &s);
        let x = rbf_vec(&rng.vec(m * k, 1.0));
        let xd = up_bf16(&x, &s);
        let qb = zeros(Q8::bytes(m, k), &s);
        let q = Q8::view(qb.ptr(), m, k);
        let yd = zeros(m * n * 4, &s);
        let wb = DevLinear::from_bf16(&to_bf16_bytes(&rng.vec(n * k, 0.05)), n, k, DenseFormat::Fp8, &s).unwrap();
        let it = 20;
        let time = |f: &dyn Fn()| {
            f();
            s.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..it {
                f();
            }
            s.synchronize().unwrap();
            t0.elapsed().as_secs_f64() / it as f64
        };
        let tq = time(&|| gpu::quant_rows(xd.ptr(), k, None, m, k, &q, &s).unwrap());
        let tg = time(&|| gpu::gemm8_f32(&lin.lin(), &q, m, yd.ptr(), n, false, &s).unwrap());
        let tw = time(&|| gpu::linear(&wb.lin(), xd.ptr(), k, yd.ptr(), n, m, false, &s).unwrap());
        let fl = 2.0 * (m * n * k) as f64;
        println!("{m}x{n}x{k}: quant {:.1} us, gemm8 {:.1} us ({:.1} TFLOP/s), wmma bf16 {:.1} us ({:.1} TFLOP/s)", tq * 1e6, tg * 1e6, fl / tg / 1e12, tw * 1e6, fl / tw / 1e12);
    }
}
