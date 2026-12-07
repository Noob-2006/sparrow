//! Decode benchmarks (synthetic KV state via synth_fill): per-layer decode latency at 8K / 128K / 1M
//! context and promoted bytes per step. Run: cargo test -p moe-kv --release --test bench -- --ignored --nocapture
mod common;
use common::*;
use half::bf16;
use moe_api::{DeviceBuffer, FullAttention, Hidden, Stream};
use moe_kv::ffi::GpuTimer;
use moe_kv::mock::{synth_x, Rng};
use moe_kv::KvOptions;

fn bench_ctx(ctx: usize, hot: usize, warm: usize, correlated: bool, idx_fp8: bool) {
    let dir = fast_dir(&format!("bench{ctx}"));
    let _c = CleanDir(dir.clone());
    let hw = host_weights(5, &[LAYER], false, true);
    let mut e = engine(
        &hw,
        &[LAYER],
        KvOptions { max_context: ctx + 4096, hot_blocks: hot, warm_blocks: warm, warm_chunk_blocks: 2048, cold_dir: dir.clone(), idx_fp8, ..Default::default() },
    );
    let s = Stream::new().unwrap();
    let seq = e.create_seq().unwrap();
    let t0 = std::time::Instant::now();
    e.synth_fill(seq, LAYER, ctx, 99).unwrap();
    let fill = t0.elapsed().as_secs_f64();
    let tiers0 = e.tier_counts(seq, LAYER);
    // decode inputs: correlated (slow drift, like real consecutive tokens) or independent random
    let mut rng = Rng::new(3);
    let mut cur: Vec<f32> = synth_x(1, 0, 2048, 1.0).iter().map(|v| v.to_f32()).collect();
    let steps = 96;
    let warmup = 32;
    let xb = DeviceBuffer::new(2048 * 2).unwrap();
    let ob = DeviceBuffer::new(2048 * 2).unwrap();
    let timer = GpuTimer::new().unwrap();
    let mut times = Vec::new();
    let mut wall = Vec::new();
    let st0 = e.stats.clone();
    let mut st_w = e.stats.clone();
    for i in 0..steps {
        if correlated {
            for v in cur.iter_mut() {
                *v = 0.97 * *v + 0.243 * rng.uni();
            }
        } else {
            cur = synth_x(1000 + i as u64, 0, 2048, 1.0).iter().map(|v| v.to_f32()).collect();
        }
        let xh: Vec<bf16> = cur.iter().map(|&v| bf16::from_f32(v)).collect();
        xb.upload(bytemuck::cast_slice(&xh), &s).unwrap();
        s.synchronize().unwrap();
        let w0 = std::time::Instant::now();
        timer.start(&s);
        e.forward(seq, LAYER, &Hidden { ptr: xb.ptr(), n_tokens: 1, dim: 2048 }, ctx + i, ob.ptr(), &s).unwrap();
        let ms = timer.stop_ms(&s);
        let wl = w0.elapsed().as_secs_f64() * 1e3;
        if i == warmup {
            st_w = e.stats.clone();
        }
        if i >= warmup {
            times.push(ms);
            wall.push(wl);
        }
    }
    let n = (steps - warmup) as f64;
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    let mean: f32 = times.iter().sum::<f32>() / times.len() as f32;
    let wmed = wall[wall.len() / 2];
    let st = &e.stats;
    println!(
        "ctx {:>8} {:>10} idx_fp8={}: decode/layer GPU median {:.3} ms mean {:.3} ms p90 {:.3} | wall median {:.3} ms | promoted {:.1} KB/step ({:.2} blocks) | cold loads {:.2} blocks/step | sync selects {:.2}/step | tiers fill {:?} -> end {:?} | fill {:.1}s",
        ctx,
        if correlated { "correlated" } else { "random" },
        idx_fp8,
        med,
        mean,
        times[(times.len() * 9) / 10],
        wmed,
        (st.promoted_bytes - st_w.promoted_bytes) as f64 / n / 1024.0,
        (st.promoted_blocks - st_w.promoted_blocks) as f64 / n,
        (st.cold_loads - st_w.cold_loads) as f64 / n,
        (st.sync_selects - st_w.sync_selects) as f64 / n,
        tiers0,
        e.tier_counts(seq, LAYER),
        fill
    );
    let _ = st0;
}

#[test]
#[ignore = "benchmark"]
fn bench_decode_latency() {
    moe_api::cuda::set_device(0).unwrap();
    // 8K: everything fits in RAM+VRAM
    bench_ctx(8192, 1024, 1024, true, true);
    bench_ctx(8192, 1024, 1024, false, true);
    // 128K: 2048 blocks; VRAM hot 1024, RAM rest
    bench_ctx(131072, 1024, 4096, true, true);
    bench_ctx(131072, 1024, 4096, false, true);
    // 1M: 16384 blocks (1.3 GB payload); VRAM hot 4096 (272 MB), RAM 8192 (680 MB pinned), ~4K blocks on NVMe
    bench_ctx(1 << 20, 4096, 8192, true, true);
    bench_ctx(1 << 20, 4096, 8192, false, true);
    // 1M with all blocks in pinned RAM (1.36 GB) -> no NVMe on the critical path
    bench_ctx(1 << 20, 4096, 16400, true, true);
    bench_ctx(1 << 20, 4096, 16400, false, true);
}
