//! CPU matvec bandwidth: `cargo run --release -p mob-core --example bench_matvec -- [threads] [ntok]`
//! Weight bytes streamed per second for the qtypes of the target GGUFs at typical Qwen4 shapes.
use mob_core::cpu::Cpu;
use mob_core::quant::{QTensorView, QType};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or_else(|| std::thread::available_parallelism().unwrap().get());
    let ntok: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    let cpu = Cpu::new(threads);
    println!("threads {threads} isa {:?} ntok {ntok}", cpu.isa);
    // (rows, cols): attn_qkv_gate-like 12288x2048, lm_head slice 32768x2048, ssm_out 2048x4096
    for qt in [QType::Q8_0, QType::Q6_K, QType::Q5_K, QType::Q4_K, QType::IQ4_XS, QType::IQ3_S, QType::IQ3_XXS, QType::IQ2_S, QType::BF16] {
        for (rows, cols) in [(12288usize, 2048usize), (32768, 2048), (2048, 4096)] {
            let rb = qt.row_bytes(cols);
            let mut data = vec![0u8; rows * rb];
            let mut s = 0x1234_5678_9abc_def0u64;
            for b in data.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
            // make block scales small finite f16 (0x2c00 ~ 0.0625) where the format starts with d
            if qt != QType::BF16 {
                let ts = qt.type_size();
                let off = if qt == QType::Q6_K { ts - 2 } else { 0 };
                for blk in data.chunks_exact_mut(ts) {
                    blk[off] = 0x00;
                    blk[off + 1] = 0x2c;
                }
            }
            let w = QTensorView { qtype: qt, shape: [rows, cols], data: &data };
            let x: Vec<f32> = (0..ntok * cols).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let mut y = vec![0.0f32; ntok * rows];
            cpu.matmul(&w, &x, &mut y);
            let iters = (2e9 / data.len() as f64).ceil() as usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                cpu.matmul(&w, &x, &mut y);
            }
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            println!("{:8} {rows:6}x{cols:5} {:7.1} MB  {:7.3} ms  {:6.1} GB/s", format!("{qt:?}"), data.len() as f64 / 1e6, dt * 1e3, data.len() as f64 / dt / 1e9);
        }
    }
}
