//! CPU expert benchmarks on real expert dims (hidden 2048, inter 512) with synthetic FP8 weights.
//!   cargo run -p moe-cpu --release --bin moe-cpu-bench -- [--experts 256] [--iters 300] [--quick]
//! Working set: `--experts` x (3.15 MB FP8 + 3.24 MB INT8) -> 256 experts = 1.65 GB (well above the 30 MB L3,
//! so every decode step streams its experts from DRAM).
use moe_api::{ExpertStore, ExpertWork};
use moe_cpu::mock::{Rng, SyntheticExpertStore};
use moe_cpu::*;
use std::sync::Arc;
use std::time::Instant;

const H: usize = 2048;
const I: usize = 512;

struct Stats {
    med: f64,
    p10: f64,
    p90: f64,
    mean: f64,
}
fn stats(mut v: Vec<f64>) -> Stats {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    Stats { med: q(0.5), p10: q(0.1), p90: q(0.9), mean: v.iter().sum::<f64>() / v.len() as f64 }
}

fn pick(rng: &mut Rng, n: usize, of: usize) -> Vec<u16> {
    let mut v: Vec<u16> = Vec::with_capacity(n);
    while v.len() < n {
        let e = (rng.next_u64() % of as u64) as u16;
        if !v.contains(&e) {
            v.push(e);
        }
    }
    v
}

fn decode_work(rng: &mut Rng, k: usize, n_exp: usize) -> Vec<ExpertWork> {
    pick(rng, k, n_exp).into_iter().map(|e| ExpertWork { token: 0, expert: e, weight: 1.0 / k as f32 }).collect()
}

/// STREAM-like read bandwidth with `threads` unpinned Rust threads (roofline reference).
fn read_bw(buf: &[u8], threads: usize) -> f64 {
    let words: &[u64] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u64, buf.len() / 8) };
    let mut best = 0f64;
    for _ in 0..5 {
        let t = Instant::now();
        let s: u64 = std::thread::scope(|sc| {
            let hs: Vec<_> = words
                .chunks(words.len().div_ceil(threads))
                .map(|c| {
                    sc.spawn(move || {
                        let mut acc = [0u64; 8];
                        for ch in c.chunks_exact(8) {
                            for k in 0..8 {
                                acc[k] = acc[k].wrapping_add(ch[k]);
                            }
                        }
                        acc.iter().fold(0u64, |a, b| a.wrapping_add(*b))
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).fold(0, |a: u64, b| a.wrapping_add(b))
        });
        std::hint::black_box(s);
        best = best.max(buf.len() as f64 / t.elapsed().as_secs_f64() / 1e9);
    }
    best
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str, d: usize| {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(d)
    };
    let quick = args.iter().any(|a| a == "--quick");
    let n_exp = arg("--experts", 256);
    let iters = arg("--iters", if quick { 60 } else { 300 });

    if args.iter().any(|a| a == "--small") {
        // decode-shaped device-dispatch miss jobs: T=2 tokens, k experts (half shared by both tokens), FP8 direct
        let store = Arc::new(SyntheticExpertStore::new(1, n_exp, H, I, 1));
        let fp8_bytes = (3 * H * I) as f64;
        let spin = arg("--spin", 20000) as i32;
        let pth = arg("--p", 8) as i32;
        let eth = arg("--e", 0) as i32;
        let pin = args.iter().any(|a| a == "--pin");
        let be = CpuBackend::new(CpuWeights::Fp8(store.clone() as Arc<dyn ExpertStore>), &CpuBackendConfig { p_threads: pth, e_threads: eth, spin_us: spin, pin, ..Default::default() })?;
        println!("pool {:?}", be.pool_info());
        let mut rng = Rng::new(5);
        let x: Vec<f32> = (0..2 * H).map(|_| rng.normal()).collect();
        let mut out = vec![0f32; 2 * H];
        for k in [1usize, 2, 3, 4, 6] {
            let mut lat = Vec::new();
            for it in 0..iters + 10 {
                let ids = pick(&mut rng, k, n_exp);
                let mut w = Vec::new();
                for (j, &e) in ids.iter().enumerate() {
                    if j % 2 == 0 { w.push(ExpertWork { token: 0, expert: e, weight: 0.1 }); w.push(ExpertWork { token: 1, expert: e, weight: 0.1 }); }
                    else { w.push(ExpertWork { token: (j / 2 % 2) as u32, expert: e, weight: 0.1 }); }
                }
                // idle gap like a GPU layer (~400 us) between jobs
                let g = Instant::now();
                while g.elapsed().as_micros() < 400 { std::hint::spin_loop(); }
                let t = Instant::now();
                be.run_into(0, 2, &x, &w, &mut out)?;
                if it >= 10 { lat.push(t.elapsed().as_secs_f64()); }
            }
            let s = stats(lat);
            println!("k={k}: median {:.1} us p10 {:.1} p90 {:.1}  -> {:.1} GB/s", s.med * 1e6, s.p10 * 1e6, s.p90 * 1e6, k as f64 * fp8_bytes / s.med / 1e9);
        }
        let mut v = Vec::new();
        for _ in 0..2000 { let t = Instant::now(); be.noop(); v.push(t.elapsed().as_secs_f64()); }
        let s = stats(v);
        println!("noop round trip median {:.1} us p90 {:.1}", s.med * 1e6, s.p90 * 1e6);
        return Ok(());
    }
    let ci = cpu_info();
    println!("CPU: {ci:?}");
    let t0 = Instant::now();
    let store = Arc::new(SyntheticExpertStore::new(1, n_exp, H, I, 1));
    let int8 = Arc::new(Int8Experts::from_store(store.as_ref(), 0)?);
    let lay = int8.layout;
    let i8_bytes = lay.streamed_bytes() as f64;
    let fp8_bytes = (3 * H * I + 3 * 4 * 16 * 4) as f64;
    println!(
        "setup: {n_exp} experts, FP8 {:.0} MB + INT8 {:.0} MB in {:.1}s; repack rel err {:.5}; INT8 bytes/expert {} (FP8 {})",
        n_exp as f64 * store.layout().total as f64 / 1e6,
        n_exp as f64 * lay.record as f64 / 1e6,
        t0.elapsed().as_secs_f64(),
        int8.error.rel_frobenius(),
        lay.streamed_bytes(),
        fp8_bytes
    );
    // roofline: plain read bandwidth over the INT8 buffer region of all experts
    {
        let all = unsafe { std::slice::from_raw_parts(int8.record(moe_api::ExpertId::new(0, 0)), n_exp * lay.record) };
        for th in [8usize, 20] {
            println!("roofline: plain multi-thread read, {th} threads (unpinned): {:.1} GB/s", read_bw(all, th));
        }
    }

    type Cfg = (String, bool, CpuBackendConfig);
    let base = CpuBackendConfig::default();
    let mut cfgs: Vec<Cfg> = vec![
        ("int8-vnni h-res  P8".to_string(), true, base.clone()),
        ("int8-vnni h-res  P8+E10".to_string(), true, CpuBackendConfig { e_threads: -1, ..base.clone() }),
        ("int8-vnni x+h-res P8".to_string(), true, CpuBackendConfig { x_residual: true, ..base.clone() }),
        ("int8-vnni x+h-res P8+E10".to_string(), true, CpuBackendConfig { x_residual: true, e_threads: -1, ..base.clone() }),
        ("int8-vnni no-res P8".to_string(), true, CpuBackendConfig { h_residual: false, ..base.clone() }),
        ("int8-avx2 h-res  P8".to_string(), true, CpuBackendConfig { force_avx2: true, ..base.clone() }),
        ("int8-avx2 h-res  P8+E10".to_string(), true, CpuBackendConfig { force_avx2: true, e_threads: -1, ..base.clone() }),
        ("fp8-direct       P8".to_string(), false, base.clone()),
        ("fp8-direct       P8+E10".to_string(), false, CpuBackendConfig { e_threads: -1, ..base.clone() }),
    ];
    if !quick {
        for n in [1, 2, 4, 6] {
            cfgs.push((format!("int8-vnni h-res  P{n}"), true, CpuBackendConfig { p_threads: n, ..base.clone() }));
        }
        cfgs.push(("int8-vnni h-res  E10 only".to_string(), true, CpuBackendConfig { p_threads: 0, e_threads: -1, ..base.clone() }));
        cfgs.push(("int8-vnni h-res  P8 unpinned".to_string(), true, CpuBackendConfig { pin: false, ..base.clone() }));
    }

    println!();
    println!("| config | 1x8 median ms | p10 / p90 ms | experts/s | GB/s | 128 misses/token (16x8) ms | GB/s | 1x128 job ms | GB/s |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for (name, is_i8, cfg) in &cfgs {
        let w = if *is_i8 { CpuWeights::Int8(int8.clone()) } else { CpuWeights::Fp8(store.clone() as Arc<dyn ExpertStore>) };
        let bytes = if *is_i8 { i8_bytes } else { fp8_bytes };
        let be = CpuBackend::new(w, cfg)?;
        let mut rng = Rng::new(77);
        let x: Vec<f32> = (0..H).map(|_| rng.normal()).collect();
        let mut out = vec![0f32; H];
        // warm-up
        for _ in 0..10 {
            be.run_into(0, 1, &x, &decode_work(&mut rng, 8, n_exp), &mut out)?;
        }
        // A: 1 token x 8 experts
        let mut lat = Vec::with_capacity(iters);
        for _ in 0..iters {
            let w = decode_work(&mut rng, 8, n_exp);
            let t = Instant::now();
            be.run_into(0, 1, &x, &w, &mut out)?;
            lat.push(t.elapsed().as_secs_f64());
        }
        let a = stats(lat);
        // B: 128 misses per token = 16 sequential layer jobs of 8
        let reps = (iters / 10).max(5);
        let mut tok = Vec::with_capacity(reps);
        for _ in 0..reps {
            let ws: Vec<_> = (0..16).map(|_| decode_work(&mut rng, 8, n_exp)).collect();
            let t = Instant::now();
            for w in &ws {
                be.run_into(0, 1, &x, w, &mut out)?;
            }
            tok.push(t.elapsed().as_secs_f64());
        }
        let b = stats(tok);
        // C: one job with 128 experts (1 token)
        let mut big = Vec::with_capacity(reps);
        for _ in 0..reps {
            let w = decode_work(&mut rng, 128.min(n_exp), n_exp);
            let t = Instant::now();
            be.run_into(0, 1, &x, &w, &mut out)?;
            big.push(t.elapsed().as_secs_f64());
        }
        let c = stats(big);
        let ne_c = 128.min(n_exp) as f64;
        println!(
            "| {name} | {:.3} | {:.3} / {:.3} | {:.0} | {:.1} | {:.2} | {:.1} | {:.2} | {:.1} |",
            a.med * 1e3,
            a.p10 * 1e3,
            a.p90 * 1e3,
            8.0 / a.med,
            8.0 * bytes / a.med / 1e9,
            b.med * 1e3,
            128.0 * bytes / b.med / 1e9,
            c.med * 1e3,
            ne_c * bytes / c.med / 1e9
        );
        let _ = a.mean;
    }

    // pool overhead and async submit overhead
    println!();
    {
        let be = CpuBackend::new(CpuWeights::Int8(int8.clone()), &base)?;
        let mut v = Vec::new();
        for _ in 0..2000 {
            let t = Instant::now();
            be.noop();
            v.push(t.elapsed().as_secs_f64());
        }
        let s = stats(v);
        println!("pool round trip (wake + 3 barriers, 8 P threads, spinning): median {:.1} us, p90 {:.1} us", s.med * 1e6, s.p90 * 1e6);
        // async path via trait (dispatcher thread hop)
        use moe_api::{CpuExpertBackend, CpuMoeJob};
        let mut rng = Rng::new(3);
        let x: Arc<[f32]> = (0..H).map(|_| rng.normal()).collect::<Vec<_>>().into();
        let mut v = Vec::new();
        for _ in 0..iters {
            let w = decode_work(&mut rng, 8, n_exp);
            let t = Instant::now();
            let p = be.submit(CpuMoeJob { layer: 0, n_tokens: 1, x: x.clone(), work: w });
            let _ = p.wait()?;
            v.push(t.elapsed().as_secs_f64());
        }
        let s = stats(v);
        println!("1x8 via CpuExpertBackend::submit + wait: median {:.3} ms, p90 {:.3} ms", s.med * 1e3, s.p90 * 1e3);
    }

    // prefill-like batches (top-8 over all experts)
    println!();
    println!("| batch (P8, int8-vnni h-res) | tokens | work items | experts touched | ms | tokens/s | eff. GB/s |");
    println!("|---|---|---|---|---|---|---|");
    for (label, cfg) in [("P8", base.clone()), ("P8+E10", CpuBackendConfig { e_threads: -1, ..base.clone() })] {
        let be = CpuBackend::new(CpuWeights::Int8(int8.clone()), &cfg)?;
        for t_n in [4usize, 16, 64, 256] {
            let mut rng = Rng::new(t_n as u64);
            let r = moe_cpu::mock::random_routing(&mut rng, t_n, 8, n_exp);
            let work = moe_cpu::mock::routing_to_work(&r);
            let mut touched: Vec<u16> = work.iter().map(|w| w.expert).collect();
            touched.sort();
            touched.dedup();
            let x: Vec<f32> = (0..t_n * H).map(|_| rng.normal()).collect();
            let mut out = vec![0f32; t_n * H];
            be.run_into(0, t_n, &x, &work, &mut out)?;
            let reps = if quick { 3 } else { 10 };
            let mut v = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                be.run_into(0, t_n, &x, &work, &mut out)?;
                v.push(t.elapsed().as_secs_f64());
            }
            let s = stats(v);
            println!(
                "| {label} | {t_n} | {} | {} | {:.2} | {:.0} | {:.1} |",
                work.len(),
                touched.len(),
                s.med * 1e3,
                t_n as f64 / s.med,
                touched.len() as f64 * i8_bytes / s.med / 1e9
            );
        }
    }
    if !args.iter().any(|a| a == "--no-gpu") {
        hybrid_bench(store.clone(), int8.clone(), iters)?;
    }
    Ok(())
}

/// HybridMoeLayer end-to-end latency (1 token, top-8) with the mock cache + reference GPU kernel.
/// Shows the overhead of the CPU-miss path (D2H x, bf16->f32, CPU job, H2D result, add kernel).
fn hybrid_bench(store: Arc<SyntheticExpertStore>, int8: Arc<Int8Experts>, iters: usize) -> anyhow::Result<()> {
    use moe_api::cuda::{DeviceBuffer, Stream, set_device};
    use moe_api::{ExpertId, Hidden, MoeLayer, Routing};
    use moe_cpu::mock::{MockExpertCache, MockGpuExpertKernels};
    set_device(0)?;
    let stream = Stream::new()?;
    let n_exp = store.num_experts();
    let n_res = 64.min(n_exp / 2);
    let mut cache = MockExpertCache::new(store.clone(), n_res);
    let res_ids: Vec<ExpertId> = (0..n_res).map(|e| ExpertId::new(0, e)).collect();
    cache.preload(&res_ids, &stream)?;
    let cpu = Arc::new(CpuBackend::new(CpuWeights::Int8(int8), &CpuBackendConfig::default())?);
    let mut layer = HybridMoeLayer::new(
        Box::new(cache),
        Arc::new(MockGpuExpertKernels::new(H, I)),
        cpu,
        H,
        HybridConfig::default(),
    )?;
    let mut rng = Rng::new(11);
    let xb: Vec<u8> = (0..H).flat_map(|_| half::bf16::from_f32(rng.normal()).to_bits().to_le_bytes()).collect();
    let xd = DeviceBuffer::new(H * 2)?;
    xd.upload(&xb, &stream)?;
    let out = DeviceBuffer::new(H * 4)?;
    let hid = Hidden { ptr: xd.ptr(), n_tokens: 1, dim: H };
    println!();
    println!("| HybridMoeLayer 1 token x 8 (mock cache, reference GPU kernel) | median ms | p90 ms |");
    println!("|---|---|---|");
    for (label, n_gpu) in [("0 resident / 8 CPU", 0usize), ("4 resident / 4 CPU", 4), ("8 resident / 0 CPU", 8)] {
        let mut v = Vec::new();
        for it in 0..iters + 10 {
            let mut ids: Vec<u16> = pick(&mut rng, n_gpu, n_res);
            let cpu_part: Vec<u16> = pick(&mut rng, 8 - n_gpu, n_exp - n_res).into_iter().map(|e| e + n_res as u16).collect();
            ids.extend(cpu_part);
            let r = Routing { n_tokens: 1, top_k: 8, ids, weights: vec![0.125; 8] };
            stream.synchronize()?;
            let t = Instant::now();
            layer.forward(0, &hid, &r, out.ptr(), &stream)?;
            stream.synchronize()?;
            if it >= 10 {
                v.push(t.elapsed().as_secs_f64());
            }
        }
        let s = stats(v);
        println!("| {label} | {:.3} | {:.3} |", s.med * 1e3, s.p90 * 1e3);
    }
    println!("hybrid stats: {:?}", layer.stats);
    Ok(())
}
