//! Projection kernels (FP8 block / BF16 GEMV and WMMA GEMM) vs f64 CPU reference.
mod common;
use half::bf16;
use moe_api::{DeviceBuffer, Stream};
use moe_kv::fp8::quantize_block;
use moe_kv::mock::Rng;
use moe_kv::reference::rel_l2;
use moe_kv::weights::{DevLinear, HostLinear};

fn check(rows: usize, cols: usize, t: usize, fp8: bool) -> f64 {
    let mut rng = Rng::new(rows as u64 * 31 + t as u64);
    let w: Vec<f32> = (0..rows * cols).map(|_| moe_kv::fp8::round_bf16(rng.uni() * 0.05)).collect();
    let h = if fp8 {
        HostLinear::Fp8(quantize_block(rows, cols, &w))
    } else {
        HostLinear::Bf16 { rows, cols, w: w.iter().map(|&v| bf16::from_f32(v)).collect() }
    };
    let wf = h.to_f32();
    let x: Vec<bf16> = (0..t * cols).map(|_| bf16::from_f32(rng.uni())).collect();
    let s = Stream::new().unwrap();
    let d = DevLinear::upload(&h, &s).unwrap();
    let xb = DeviceBuffer::new(x.len() * 2).unwrap();
    xb.upload(bytemuck::cast_slice(&x), &s).unwrap();
    let yb = DeviceBuffer::new(t * rows * 2).unwrap();
    d.run(xb.ptr(), t, yb.ptr(), rows, &s).unwrap();
    let mut yo = vec![0u8; t * rows * 2];
    yb.download(&mut yo, &s).unwrap();
    s.synchronize().unwrap();
    let y: Vec<f32> = bytemuck::cast_slice::<u8, bf16>(&yo).iter().map(|v| v.to_f32()).collect();
    let mut yr = vec![0f32; t * rows];
    for ti in 0..t {
        for r in 0..rows {
            let mut a = 0f64;
            for c in 0..cols {
                a += wf[r * cols + c] as f64 * x[ti * cols + c].to_f32() as f64;
            }
            yr[ti * rows + r] = a as f32;
        }
    }
    rel_l2(&y, &yr)
}

#[test]
fn linear_fp8_and_bf16() {
    moe_api::cuda::set_device(0).unwrap();
    for &(rows, cols) in &[(640usize, 2048usize), (256, 4096)] {
        for &t in &[1usize, 3, 8, 37, 130] {
            for fp8 in [true, false] {
                let e = check(rows, cols, t, fp8);
                println!("linear rows={rows} cols={cols} T={t} fp8={fp8}: rel_l2 = {e:.2e}");
                // output is rounded to bf16 (rel 2^-9); tolerance from SPEC (FP8 GEMV vs f32 ref <= 2e-2)
                assert!(e < 5e-3, "rel error {e}");
            }
        }
    }
}

/// TurboQuant encoder kernel (WHT + sign flips + Lloyd-Max codebook + proj gain) vs the CPU emulation: bit-exact.
#[test]
fn tq_encode_bit_exact() {
    for &(dim, bits, salt) in &[(256usize, 3u32, moe_kv::tq::SALT_KV), (256, 4, moe_kv::tq::SALT_KV), (256, 5, moe_kv::tq::SALT_KV), (256, 6, moe_kv::tq::SALT_KV), (128, 4, moe_kv::tq::SALT_IDX)] {
        let n = 777;
        let mut rng = Rng::new(dim as u64 * 7 + bits as u64);
        let mut x: Vec<f32> = (0..n * dim)
            .map(|i| {
                let ch = (i % dim) as f32;
                // outlier channels + heavy tails like real K
                moe_kv::fp8::round_bf16(rng.uni() * if (ch as usize) % 37 == 3 { 20.0 } else { 1.0 })
            })
            .collect();
        for v in &mut x[..dim] {
            *v = 0.0; // zero vector
        }
        for v in &mut x[dim..2 * dim] {
            *v = 1.0; // constant vector (all energy in one rotated bin)
        }
        let vb = dim; // test kernel writes one code byte per dim
        let s = Stream::new().unwrap();
        let xb = DeviceBuffer::new(x.len() * 4).unwrap();
        xb.upload(bytemuck::cast_slice(&x), &s).unwrap();
        let cb = DeviceBuffer::new(n * vb).unwrap();
        let gb = DeviceBuffer::new(n * 4).unwrap();
        let rc = unsafe { moe_kv::ffi::moe_kv_tq_encode_test(xb.ptr().as_mut_ptr(), n as i32, dim as i32, bits as i32, cb.ptr().as_mut_ptr(), gb.ptr().as_mut_ptr(), s.raw()) };
        assert_eq!(rc, 0);
        let mut codes = vec![0u8; n * vb];
        let mut gains = vec![0u8; n * 4];
        cb.download(&mut codes, &s).unwrap();
        gb.download(&mut gains, &s).unwrap();
        s.synchronize().unwrap();
        let gains: &[f32] = bytemuck::cast_slice(&gains);
        let (mut bad_c, mut bad_g) = (0, 0);
        for i in 0..n {
            let (c, g) = moe_kv::tq::encode(&x[i * dim..(i + 1) * dim], bits, salt);
            if c[..] != codes[i * vb..(i + 1) * vb] {
                bad_c += 1;
            }
            if g.to_bits() != gains[i].to_bits() {
                bad_g += 1;
            }
        }
        println!("tq encode dim {dim} bits {bits}: {bad_c} code mismatches, {bad_g} gain mismatches of {n}");
        assert_eq!((bad_c, bad_g), (0, 0));
    }
}
