//! Real-checkpoint check: M1 GPU expert kernels vs M2 CPU FP8-direct vs an f64 reference, on real experts.
//! cargo test -p moe-engine --release --test real_experts -- --ignored --nocapture
use moe_api::cuda::{DeviceBuffer, Stream};
use moe_api::*;
use moe_core::{CheckpointExpertStore, CudaExpertKernels, SafeTensorsDir};
use moe_cpu::{CpuBackend, CpuBackendConfig, CpuWeights};
use std::sync::Arc;

fn fp8(b: u8) -> f64 {
    let s = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f64;
    if e == 0 { s * (m / 8.0) * 2f64.powi(-6) } else { s * (1.0 + m / 8.0) * 2f64.powi(e - 7) }
}

fn deq(m: &Fp8MatHost) -> Vec<f64> {
    let (r, c) = (m.rows as usize, m.cols as usize);
    let cb = c.div_ceil(128);
    let mut out = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            let w = fp8(unsafe { *m.data.add(i * c + j) });
            let s = unsafe { *m.scale_inv.add((i / 128) * cb + j / 128) } as f64;
            out[i * c + j] = w * s;
        }
    }
    out
}

fn reference(e: &ExpertHost, x: &[f64]) -> Vec<f64> {
    let (g, u, d) = (deq(&e.gate), deq(&e.up), deq(&e.down));
    let (i, h) = (e.gate.rows as usize, e.gate.cols as usize);
    let mut hv = vec![0.0; i];
    for r in 0..i {
        let a: f64 = (0..h).map(|k| g[r * h + k] * x[k]).sum();
        let b: f64 = (0..h).map(|k| u[r * h + k] * x[k]).sum();
        hv[r] = a / (1.0 + (-a).exp()) * b;
    }
    (0..h).map(|r| (0..i).map(|k| d[r * i + k] * hv[k]).sum()).collect()
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let n: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let d: f64 = b.iter().map(|y| y * y).sum();
    (n / d).sqrt()
}

#[test]
#[ignore]
fn gpu_vs_cpu_vs_reference_real_experts() {
    let dir = std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into());
    let st: Arc<dyn WeightSource> = Arc::new(SafeTensorsDir::open(&dir).unwrap());
    let store: Arc<dyn ExpertStore> = Arc::new(CheckpointExpertStore::new(st).unwrap());
    let lay = store.layout();
    let h = lay.hidden;
    let s = Stream::new().unwrap();
    let kern = CudaExpertKernels::new(h, lay.inter).unwrap();
    let cpu = CpuBackend::new(CpuWeights::Fp8(store.clone()), &CpuBackendConfig::default()).unwrap();
    let mut seed = 12345u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20000) as f64 / 10000.0 - 1.0
    };
    for &(l, e) in &[(0usize, 0usize), (5, 77), (20, 200), (39, 255), (40, 13)] {
        let id = ExpertId::new(l, e);
        // activation with the scale of a real MoE input (rms ~ 1), rounded to bf16
        let xb: Vec<half::bf16> = (0..h).map(|_| half::bf16::from_f64(rnd() * 1.7)).collect();
        let x: Vec<f64> = xb.iter().map(|v| v.to_f64()).collect();
        let r = reference(&store.expert_host(id), &x);
        // GPU
        let mut rec = vec![0u8; lay.total];
        store.pack_expert(id, &mut rec);
        let dev = DeviceBuffer::new(lay.total).unwrap();
        dev.upload(&rec, &s).unwrap();
        let xd = DeviceBuffer::new(h * 2).unwrap();
        xd.upload(bytemuck::cast_slice(&xb), &s).unwrap();
        let out = DeviceBuffer::new(h * 4).unwrap();
        out.zero(&s).unwrap();
        let w = 0.37f32;
        let items = vec![(ExpertWork { token: 0, expert: e as u16, weight: w }, lay.dev_view(dev.ptr()))];
        kern.run(&Hidden { ptr: xd.ptr(), n_tokens: 1, dim: h }, out.ptr(), &items, &s).unwrap();
        let mut ob = vec![0u8; h * 4];
        out.download(&mut ob, &s).unwrap();
        s.synchronize().unwrap();
        let g: Vec<f64> = bytemuck::cast_slice::<u8, f32>(&ob).iter().map(|&v| v as f64 / w as f64).collect();
        // CPU
        let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let c: Vec<f64> = cpu.run_blocking(l, 1, &xf, &[ExpertWork { token: 0, expert: e as u16, weight: w }]).unwrap().iter().map(|&v| v as f64 / w as f64).collect();
        let (eg, ec, egc) = (rel(&g, &r), rel(&c, &r), rel(&g, &c));
        println!("expert {id:?}: GPU vs ref {eg:.2e}, CPU vs ref {ec:.2e}, GPU vs CPU {egc:.2e}, |ref| rms {:.3e}", (r.iter().map(|v| v * v).sum::<f64>() / h as f64).sqrt());
        assert!(eg < 2e-2 && ec < 2e-2, "expert {id:?} mismatch");
    }
}
