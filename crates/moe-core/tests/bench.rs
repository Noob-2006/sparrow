//! Kernel micro-benchmarks at real model dims (run: cargo test -p moe-core --release --test bench -- --ignored --nocapture).
mod common;
use common::*;
use moe_api::{ExpertSlotLayout, ExpertWork, GpuExpertKernels, Hidden};
use moe_core::gpu::{self, DenseFormat, DevLinear, ScanArgs};
use std::time::Instant;

fn time<F: FnMut()>(s: &moe_api::Stream, iters: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    s.synchronize().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    s.synchronize().unwrap();
    t.elapsed().as_secs_f64() / iters as f64
}

#[test]
#[ignore]
fn bench_kernels() {
    let s = setup();
    let mut rng = Rng::new(9);
    for &(rows, cols) in &[(8192usize, 2048usize), (2048, 4096), (248320, 2048)] {
        let w = rng.vec(rows * cols, 0.02);
        let wb = to_bf16_bytes(&w);
        drop(w);
        for fmt in [DenseFormat::Bf16, DenseFormat::Fp8] {
            if rows == 248320 && fmt == DenseFormat::Bf16 {
                continue; // stay under the 1.5 GB per-test VRAM budget
            }
            let lin = DevLinear::from_bf16(&wb, rows, cols, fmt, &s).unwrap();
            for &t in &[1usize, 4, 64] {
                let x = up_bf16(&rng.vec(t * cols, 1.0), &s);
                let y = zeros(t * rows * 4, &s);
                let dt = time(&s, 20, || gpu::linear(&lin.lin(), x.ptr(), cols, y.ptr(), rows, t, false, &s).unwrap());
                println!(
                    "linear {fmt:?} {rows}x{cols} T={t}: {:.1} us, {:.0} GB/s weights, {:.1} TFLOP/s",
                    dt * 1e6,
                    lin.bytes() as f64 / dt / 1e9,
                    2.0 * (rows * cols * t) as f64 / dt / 1e12
                );
            }
        }
    }
    // experts: 8 experts x 1 token (decode) and 256 tokens x 8 (prefill-ish)
    let (h, inter) = (2048usize, 512usize);
    let layout = ExpertSlotLayout::new(h, inter);
    let ne = 64;
    let pool = zeros(layout.total * ne, &s);
    let k = moe_core::CudaExpertKernels::new(h, inter).unwrap();
    for &t in &[1usize, 4, 64] {
        let x = up_bf16(&rng.vec(t * h, 1.0), &s);
        let out = zeros(t * h * 4, &s);
        let mut items = Vec::new();
        for ti in 0..t {
            for j in 0..8 {
                let e = (ti * 13 + j * 7) % ne;
                items.push((ExpertWork { token: ti as u32, expert: e as u16, weight: 0.1 }, layout.dev_view(pool.ptr().offset(e * layout.total))));
            }
        }
        let distinct = items.iter().map(|i| i.0.expert).collect::<std::collections::HashSet<_>>().len();
        let hid = Hidden { ptr: x.ptr(), n_tokens: t, dim: h };
        let dt = time(&s, 20, || k.run(&hid, out.ptr(), &items, &s).unwrap());
        println!("experts T={t} (8/token, {distinct} distinct): {:.1} us, {:.0} GB/s of distinct expert weights", dt * 1e6, (distinct * 3 * h * inter) as f64 / dt / 1e9);
    }
    // deltanet decode step, 32 v-heads, dk=dv=128
    let (nk, nv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let ld = 2 * nk * dk + nv * dv;
    for &t in &[1usize, 256] {
        let x = up_f32(&rng.vec(t * ld, 1.0), &s);
        let a = up_f32(&rng.vec(t * nv, 1.0), &s);
        let alog = up_f32(&vec![0.5; nv], &s);
        let st = zeros(4 * nv * dk * dv * 4, &s);
        let o = zeros(t * nv * dv * 4, &s);
        let args = ScanArgs { x: x.ptr(), ldx: ld, key_dim: nk * dk, a: a.ptr(), b: a.ptr(), ldab: nv, a_log: alog.ptr(), dt_bias: alog.ptr(), state: st.ptr(), ring: 4, l: 1, keep: 1, zero_init: false, out: o.ptr(), ldo: nv * dv, t, nk, nv, dk, dv, dl: None };
        let dt = time(&s, 20, || gpu::deltanet_scan(&args, &s).unwrap());
        println!("deltanet scan T={t}: {:.1} us ({:.2} us/token)", dt * 1e6, dt * 1e6 / t as f64);
    }
    // dense attention decode at 2048 context, 16 q / 2 kv heads x 256
    let (nh, nkv, hd, ctx) = (16usize, 2usize, 256usize, 2048usize);
    let kc = up_bf16(&rng.vec(ctx * nkv * hd, 1.0), &s);
    let vc = up_bf16(&rng.vec(ctx * nkv * hd, 1.0), &s);
    for &t in &[1usize, 64] {
        let q = up_bf16(&rng.vec(t * nh * hd, 1.0), &s);
        let qg = up_f32(&rng.vec(t * nh * hd * 2, 1.0), &s);
        let o = zeros(t * nh * hd * 2, &s);
        let pos0 = ctx - t;
        let dt = time(&s, 20, || unsafe {
            moe_core::ffi::moe_core_attention(q.ptr().as_ptr(), kc.ptr().as_ptr(), vc.ptr().as_ptr(), qg.ptr().as_ptr(), (nh * hd * 2) as i32, nh as i32, nkv as i32, hd as i32, pos0 as i64, t as i32, 0.0625, o.ptr().as_mut_ptr(), s.raw());
        });
        println!("dense attention ctx={ctx} T={t}: {:.1} us", dt * 1e6);
    }
}
