//! Latency of small CPU expert jobs (decode: 1-2 misses per layer) on synthetic FP8 experts.
//! `cargo test -p moe-engine --release --test cpu_small_jobs -- --ignored --nocapture`
use moe_api::{ExpertStore, ExpertWork};
use moe_cpu::mock::SyntheticExpertStore;
use moe_cpu::{CpuBackend, CpuBackendConfig, CpuWeights};
use std::sync::Arc;
use std::time::Instant;

#[test]
#[ignore]
fn cpu_small_job_latency() {
    let (h, i, ne) = (2048usize, 512usize, 256usize);
    let store: Arc<dyn ExpertStore> = Arc::new(SyntheticExpertStore::new(1, ne, h, i, 1));
    for spin in [1000, 20000] {
        let be = CpuBackend::new(CpuWeights::Fp8(store.clone()), &CpuBackendConfig { spin_us: spin, ..Default::default() }).unwrap();
        let x: Vec<f32> = (0..4 * h).map(|k| ((k * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut out = vec![0f32; 4 * h];
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % ne
        };
        for (t, k) in [(1usize, 1usize), (1, 2), (1, 4), (1, 8), (4, 1), (4, 4), (4, 8)] {
            let mut lat = Vec::new();
            for it in 0..400 {
                let mut w = Vec::new();
                for tok in 0..t {
                    for _ in 0..k {
                        w.push(ExpertWork { token: tok as u32, expert: next() as u16, weight: 0.1 });
                    }
                }
                // emulate the decode cadence: the pool idles a bit between layers
                let t0 = Instant::now();
                while t0.elapsed().as_micros() < 300 {}
                let t1 = Instant::now();
                be.run_into(0, t, &x[..t * h], &w, &mut out[..t * h]).unwrap();
                if it >= 20 {
                    lat.push(t1.elapsed().as_secs_f64() * 1e6);
                }
            }
            lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med = lat[lat.len() / 2];
            println!("spin {spin:5} us: T={t} x {k} experts/token: median {med:7.1} us, p90 {:7.1} us, {:.1} us per (token,expert)", lat[lat.len() * 9 / 10], med / (t * k) as f64);
        }
    }
}
