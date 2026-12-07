//! moe-cache-bench: measures on this machine
//!  1. raw H2D bandwidth (pinned vs pageable, 3 MB expert-sized chunks, 1 and 2 streams, 64 MB),
//!  2. GpuExpertCache prefetch throughput (pack from RAM -> pinned ring -> VRAM) and demand latency,
//!  3. cross-layer predictor latency.
//! VRAM use < 1 GB, RAM < 1.2 GB.
use half::bf16;
use moe_api::cuda::{memcpy_h2d, set_device};
use moe_api::{DeviceBuffer, ExpertCache, ExpertId, ExpertPredictor, ExpertSlotLayout, Hidden, PinnedBuffer, Routing, Stream};
use moe_cache::mock::SyntheticExpertStore;
use moe_cache::trace::Rng;
use moe_cache::{CacheConfig, CrossLayerConfig, CrossLayerPredictor, CrossLayerWeights, GpuExpertCache};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CHUNK: usize = 3_146_496;

fn gbps(bytes: usize, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e9
}

fn h2d_bench() -> anyhow::Result<()> {
    let n_dst = 64;
    let dev = DeviceBuffer::new(n_dst * CHUNK)?;
    let mut pinned = PinnedBuffer::new(16 * CHUNK)?;
    pinned.as_mut_slice().fill(0x5a);
    let pageable = vec![0x5au8; 16 * CHUNK];
    let s1 = Stream::new()?;
    let s2 = Stream::new()?;
    let iters = 400;
    // warm-up
    for i in 0..16 {
        memcpy_h2d(dev.ptr().offset((i % n_dst) * CHUNK), pinned.as_ptr(), CHUNK, &s1)?;
    }
    s1.synchronize()?;

    let run = |src: *const u8, streams: &[&Stream], chunk: usize, iters: usize| -> anyhow::Result<Duration> {
        let t0 = Instant::now();
        for i in 0..iters {
            let s = streams[i % streams.len()];
            let src_off = (i % 16) * CHUNK;
            let dst_off = (i % (n_dst * CHUNK / chunk)) * chunk;
            memcpy_h2d(dev.ptr().offset(dst_off), unsafe { src.add(src_off % (16 * CHUNK - chunk + 1)) }, chunk, s)?;
        }
        for s in streams {
            s.synchronize()?;
        }
        Ok(t0.elapsed())
    };
    let d = run(pinned.as_ptr(), &[&s1], CHUNK, iters)?;
    println!("H2D pinned   3 MB chunks, 1 stream : {:6.2} GB/s ({} x {} B)", gbps(iters * CHUNK, d), iters, CHUNK);
    let d = run(pinned.as_ptr(), &[&s1, &s2], CHUNK, iters)?;
    println!("H2D pinned   3 MB chunks, 2 streams: {:6.2} GB/s", gbps(iters * CHUNK, d));
    let big = 16 * CHUNK;
    let t0 = Instant::now();
    for i in 0..20 {
        memcpy_h2d(dev.ptr().offset((i % 4) * big), pinned.as_ptr(), big, &s1)?;
    }
    s1.synchronize()?;
    println!("H2D pinned  50 MB chunks, 1 stream : {:6.2} GB/s", gbps(20 * big, t0.elapsed()));
    let d = run(pageable.as_ptr(), &[&s1], CHUNK, 100)?;
    println!("H2D pageable 3 MB chunks, 1 stream : {:6.2} GB/s", gbps(100 * CHUNK, d));
    // single-chunk latency (issue + complete)
    let mut lat = Vec::new();
    for i in 0..50 {
        let t0 = Instant::now();
        memcpy_h2d(dev.ptr().offset((i % n_dst) * CHUNK), pinned.as_ptr(), CHUNK, &s1)?;
        s1.synchronize()?;
        lat.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    lat.sort_by(f64::total_cmp);
    println!("H2D pinned 3 MB single copy latency: median {:.0} us, p90 {:.0} us", lat[25], lat[45]);
    Ok(())
}

fn cache_bench() -> anyhow::Result<()> {
    let layout = ExpertSlotLayout::new(2048, 512);
    let (layers, experts) = (2usize, 128usize);
    let t0 = Instant::now();
    let store = Arc::new(SyntheticExpertStore::new(layout, layers, experts));
    println!("synthetic store: {} experts, {:.0} MB RAM (built in {:?})", layers * experts, (layers * experts * layout.total) as f64 / 1e6, t0.elapsed());
    let cap = 96;
    for staging in [2usize, 4, 8] {
        let mut cfg = CacheConfig::with_capacity(cap);
        cfg.prefetch_staging = staging;
        cfg.prefetch_admission = false;
        let mut cache = GpuExpertCache::new(store.clone(), cfg)?;
        cache.observe(0, &Routing { n_tokens: 1, top_k: 1, ids: vec![0], weights: vec![1.0] });
        // warm the worker thread / context
        cache.prefetch(&[(ExpertId::new(1, 127), 1.0)]);
        cache.wait_idle(Duration::from_secs(10))?;
        let hints: Vec<_> = (0..cap - 1).map(|e| (ExpertId::new(1, e), 0.9)).collect();
        let t0 = Instant::now();
        cache.prefetch(&hints);
        cache.wait_idle(Duration::from_secs(30))?;
        let d = t0.elapsed();
        println!(
            "cache prefetch pipeline (pack RAM->pinned + H2D), staging ring {staging}: {:6.2} GB/s, {:.0} us/expert",
            gbps((cap - 1) * layout.total, d),
            d.as_secs_f64() * 1e6 / (cap - 1) as f64
        );
    }
    // demand: latency of fetch_now + wait, and pipelined throughput
    let mut cache = GpuExpertCache::new(store.clone(), CacheConfig::with_capacity(cap))?;
    let s = Stream::new()?;
    let mut lat = Vec::new();
    for e in 0..64 {
        let t0 = Instant::now();
        let r = cache.fetch_now(ExpertId::new(0, e), &s)?;
        if let Some(ev) = r.ready {
            ev.synchronize()?;
        }
        lat.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    lat.sort_by(f64::total_cmp);
    println!("demand fetch_now -> resident latency: median {:.0} us, p90 {:.0} us", lat[32], lat[57]);
    let t0 = Instant::now();
    let mut last = None;
    for e in 0..90 {
        last = cache.fetch_now(ExpertId::new(1, e), &s)?.ready;
    }
    if let Some(ev) = last {
        ev.synchronize()?;
    }
    let d = t0.elapsed();
    println!("demand fetch_now pipelined (90 experts): {:6.2} GB/s, {:.0} us/expert", gbps(90 * layout.total, d), d.as_secs_f64() * 1e6 / 90.0);
    let st = cache.ext_stats();
    println!("  stats: demand {} evictions {} bytes {:.0} MB", st.demand_fetches, st.evictions, st.base.bytes_h2d as f64 / 1e6);
    Ok(())
}

fn predictor_bench() -> anyhow::Result<()> {
    let (h, hc, lr, e) = (2048usize, 4usize, 256usize, 256usize);
    let s = Stream::new()?;
    let mut rng = Rng::new(3);
    let mk = |n: usize, std: f64, rng: &mut Rng| -> Vec<u8> {
        (0..n).flat_map(|_| bf16::from_f64(rng.normal() * std).to_bits().to_le_bytes()).collect()
    };
    let w: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> =
        (0..3).map(|_| (mk(e * h, 0.05, &mut rng), mk(hc * h, 0.1, &mut rng), mk(lr * hc * h, 0.02, &mut rng), mk(hc * h * lr, 0.1, &mut rng))).collect();
    let up = w.iter().map(|(r, n, d, u)| Some((&r[..], Some((&n[..], &d[..], &u[..]))))).collect();
    let cw = CrossLayerWeights::upload(up, &s)?;
    let cfg = CrossLayerConfig {
        hidden: h,
        num_experts: e,
        top_k: 8,
        hc_count: hc,
        hc_lowrank: lr,
        eps: 1e-6,
        num_main_layers: 3,
        distances: vec![1, 2],
        n_hints: 12,
        conf: vec![0.8, 0.6],
        max_tokens: 16,
        hc_max_distance: usize::MAX,
    };
    let mut p = CrossLayerPredictor::new(cfg, cw)?;
    let x = DeviceBuffer::new(16 * hc * h * 2)?;
    x.upload(&mk(16 * hc * h, 1.0, &mut rng), &s)?;
    s.synchronize()?;
    for (dim, t, hcmax) in [(hc * h, 1usize, usize::MAX), (hc * h, 1, 1), (h, 1, 1), (hc * h, 16, 1)] {
        p.set_hc_max_distance(hcmax);
        let hid = Hidden { ptr: x.ptr(), n_tokens: t, dim };
        for _ in 0..5 {
            p.predict(0, &hid, &s)?;
        }
        let n = 200;
        let t0 = Instant::now();
        for _ in 0..n {
            p.predict(0, &hid, &s)?;
        }
        println!("cross-layer predict (2 target layers, input dim {dim}, T={t}, hc_max_distance {hcmax}): {:.0} us/call incl. sync", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
    }
    Ok(())
}

fn kernel_microbench() -> anyhow::Result<()> {
    use moe_cache::ffi::*;
    let s = Stream::new()?;
    let w = DeviceBuffer::new(8192 * 256 * 2)?;
    w.zero(&s)?;
    let x = DeviceBuffer::new(16 * 8192 * 4)?;
    x.zero(&s)?;
    let y = DeviceBuffer::new(16 * 8192 * 4)?;
    s.synchronize()?;
    let n = 200;
    for (name, r, c) in [("down 256x8192", 256, 8192), ("up 8192x256", 8192, 256), ("router 256x2048", 256, 2048)] {
        let t0 = Instant::now();
        for _ in 0..n {
            unsafe { moe_api::cuda::check(moe_cache_gemv_bf16(w.ptr().as_ptr(), x.ptr().as_ptr(), y.ptr().as_mut_ptr(), r, c, 1, 1.0, 0, s.raw()), "gemv")? };
        }
        s.synchronize()?;
        let d = t0.elapsed() / n;
        println!("  gemv {name}: {:.1} us ({:.0} GB/s)", d.as_secs_f64() * 1e6, gbps(r as usize * c as usize * 2, d));
    }
    let t0 = Instant::now();
    for _ in 0..n {
        unsafe { moe_cache_hc_norm(w.ptr().as_ptr(), w.ptr().as_ptr(), y.ptr().as_mut_ptr(), 1, 4, 2048, 1e-6, s.raw()) };
    }
    s.synchronize()?;
    println!("  hc_norm: {:.1} us", (t0.elapsed() / n).as_secs_f64() * 1e6);
    let t0 = Instant::now();
    for _ in 0..n {
        unsafe { moe_cache_softmax(y.ptr().as_mut_ptr(), 1, 256, s.raw()) };
    }
    s.synchronize()?;
    println!("  softmax: {:.1} us", (t0.elapsed() / n).as_secs_f64() * 1e6);
    let t0 = Instant::now();
    for _ in 0..n {
        s.synchronize()?;
    }
    println!("  empty stream sync: {:.1} us", (t0.elapsed() / n).as_secs_f64() * 1e6);
    Ok(())
}

fn main() -> anyhow::Result<()> {
    if std::env::args().any(|a| a == "--kernels") {
        set_device(0)?;
        return kernel_microbench();
    }
    set_device(0)?;
    let (free, total) = moe_api::cuda::mem_info()?;
    println!("GPU memory: {:.1} GB free / {:.1} GB", free as f64 / 1e9, total as f64 / 1e9);
    h2d_bench()?;
    cache_bench()?;
    predictor_bench()?;
    Ok(())
}
