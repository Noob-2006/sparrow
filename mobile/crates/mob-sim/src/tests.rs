//! Unit tests: flash queue, cache policies, budget split, analytic consistency of the timeline, trace readers.
use crate::budget::{Split, GB};
use crate::cache::{ExpertCache, Policy};
use crate::calib;
use crate::device::{Device, Flash, Unit};
use crate::flash::FlashQueue;
use crate::model::ModelSpec;
use crate::sim::{self, SimCfg};
use crate::trace::{Tok, Trace};

fn dev(bw: f64, eff: f64, flash_gbps: f64) -> Device {
    Device {
        name: "test".into(),
        ram_total_gb: 16.0,
        ram_usable_gb: 8.0,
        runtime_gb: 0.5,
        mem_bw_gbps: bw,
        flash: Flash { peak_gbps: flash_gbps, op_overhead_us: 5.0, qd1_lat_us: 50.0 },
        decode_unit: "gpu".into(),
        prefill_unit: "gpu".into(),
        gpu: Some(Unit { bw_eff: eff, layer_overhead_us: 0.0, moe_overhead_us: 0.0, tflops_eff: 1000.0, attn_eff: 1.0 }),
        npu: None,
        cpu: None,
        sustained_factor: 0.5,
        sustained_flash_factor: 1.0,
        ctx_target: 4096,
        sources: vec![],
    }
}

fn synth_trace(n: usize, layers: usize, experts: usize, k: usize, seed: u64, skew: f64) -> Trace {
    let mut s = seed;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let decode = (0..n)
        .map(|i| {
            let routing = (0..layers)
                .map(|_| {
                    let mut v: Vec<u16> = Vec::new();
                    while v.len() < k {
                        let e = ((rnd().powf(skew)) * experts as f64) as u16 % experts as u16;
                        if !v.contains(&e) {
                            v.push(e);
                        }
                    }
                    v
                })
                .collect();
            Tok { id: i as u32, routing }
        })
        .collect();
    Trace { num_layers: layers, num_experts: experts, top_k: k, decode, multi: vec![], provenance: "synthetic".into() }
}

#[test]
fn flash_demands_serialize_and_preempt_prefetch() {
    let f = Flash { peak_gbps: 1.0, op_overhead_us: 0.0, qd1_lat_us: 0.0 };
    let mut q = FlashQueue::new(&f, 1.0);
    // two 1 MB demands at t=0 must not overlap: second completes at 2 ms
    let a = q.demand(0.0, 1_000_000);
    let b = q.demand(0.0, 1_000_000);
    assert!((a - 1e-3).abs() < 1e-9 && (b - 2e-3).abs() < 1e-9, "{a} {b}");
    // a prefetch queued after them, then a demand: the unstarted prefetch is pushed back
    let p = q.prefetch(0.0, 1_000_000, 7);
    assert!((p - 3e-3).abs() < 1e-9);
    let d = q.demand(0.0, 1_000_000);
    assert!((d - 3e-3).abs() < 1e-9, "demand should pre-empt queued prefetch: {d}");
    assert!((q.avail_of(7).unwrap() - 4e-3).abs() < 1e-9);
}

#[test]
fn flash_overhead_matches_measured_ufs_points() {
    // S26U profile: 4 KB random at depth ≈ 0.5 GB/s, 512 KB ≈ 3.4 GB/s (DEVICES.md S5, PowerInfer-2 UFS 4.0 table)
    let f = Flash { peak_gbps: 3.6, op_overhead_us: 6.85, qd1_lat_us: 68.0 };
    let q = FlashQueue::new(&f, 1.0);
    let g4 = q.eff_gbps(4096);
    let g512 = q.eff_gbps(512 * 1024);
    assert!((g4 - 0.513).abs() < 0.03, "{g4}");
    assert!((g512 - 3.45).abs() < 0.1, "{g512}");
}

#[test]
fn belady_beats_lru_and_lfu() {
    let tr = synth_trace(1500, 4, 64, 4, 3, 2.0);
    let size = vec![1u64; 5];
    let mut hits = Vec::new();
    for pol in [Policy::Lru, Policy::LfuDecay(0.98), Policy::Belady] {
        let mut c = ExpertCache::new(pol, 60, 64, size.clone());
        if pol == Policy::Belady {
            let mut acc = Vec::new();
            for (i, t) in tr.decode.iter().enumerate() {
                for (l, r) in t.routing.iter().enumerate() {
                    for &e in r {
                        acc.push(((i * 5 + l) as u64, c.key(l, e)));
                    }
                }
            }
            c.set_future(&acc);
        }
        let mut h = 0;
        for (i, t) in tr.decode.iter().enumerate() {
            for (l, r) in t.routing.iter().enumerate() {
                c.set_time((i * 5 + l) as u64);
                let keys: Vec<u32> = r.iter().map(|&e| c.key(l, e)).collect();
                for &k in &keys {
                    c.touch(k);
                    if c.contains(k) {
                        h += 1;
                    } else {
                        c.insert(k, &keys);
                    }
                }
            }
            c.tick_token();
            assert!(c.used <= c.cap);
        }
        hits.push(h);
    }
    assert!(hits[2] >= hits[0] && hits[2] >= hits[1], "belady {:?}", hits);
}

#[test]
fn budget_split_stays_within_usable() {
    let m = calib::qwen36_35b_a3b(4.5, "t");
    for ram in [4.0, 6.0, 10.7] {
        let d = dev(100.0, 0.8, 3.0);
        let c = SimCfg { ram_usable_gb: Some(ram), ctx: 131072, ..Default::default() };
        let s = Split::compute(&d, &m, &c);
        assert!(s.total_resident as f64 <= ram * GB + 1.0, "{ram}: {}", s.total_resident);
        let sum = s.runtime + s.state + s.idx_keys + s.kv_hot + s.engram_cache + s.embed_cache + s.mtp_dense + s.dense_resident + s.expert_cache;
        assert_eq!(sum, s.total_resident);
    }
}

#[test]
fn dense_streaming_kicks_in_when_dense_does_not_fit() {
    let m = calib::qwen36_35b_a3b(4.5, "t");
    let d = dev(100.0, 0.8, 3.0);
    let c = SimCfg { ram_usable_gb: Some(1.5), ctx: 4096, min_expert_cache_gb: 0.3, ..Default::default() };
    let s = Split::compute(&d, &m, &c);
    assert!(s.dense_streamed_per_token > 0 && s.total_resident as f64 <= 1.5 * GB + 1.0);
}

#[test]
fn resident_dense_model_matches_bytes_over_bandwidth() {
    // 32 layers, 3.2 GB/token, 100 GB/s × 0.8 → 40 ms/token → 25 tok/s (no overheads, tiny KV)
    let m = calib::simple("d", "q", 32, 0, 0, 0.0, 3.2e9, 0.2e9, vec![], 0, 0, vec![], 4.5, 6e9, 4096);
    let d = dev(100.0, 0.8, 3.0);
    let r = sim::run(&d, &m, None, &SimCfg { all_resident: true, warmup: 10, max_tokens: 100, ..Default::default() }).unwrap();
    assert!((r.tok_s - 25.0).abs() < 0.3, "{}", r.tok_s);
    let rs = sim::run(&d, &m, None, &SimCfg { all_resident: true, warmup: 10, max_tokens: 100, sustained: true, ..Default::default() }).unwrap();
    assert!((rs.tok_s - 12.5).abs() < 0.2, "sustained {}", rs.tok_s);
}

#[test]
fn streaming_is_slower_than_resident_and_flash_bound_when_cache_tiny() {
    let m = calib::qwen36_35b_a3b(4.5, "t");
    let tr = synth_trace(800, 40, 256, 8, 9, 1.5);
    let d = dev(150.0, 0.8, 5.0);
    let base = SimCfg { ctx: 1024, warmup: 200, prefetch_acc: 0.0, ..Default::default() };
    let res = sim::run(&d, &m, Some(&tr), &SimCfg { all_resident: true, ..base.clone() }).unwrap();
    let tiny = sim::run(&d, &m, Some(&tr), &SimCfg { ram_usable_gb: Some(2.2), min_expert_cache_gb: 0.0, ..base.clone() }).unwrap();
    assert!(tiny.tok_s < res.tok_s);
    // flash-bound check: time/token ≥ flash bytes / flash bandwidth
    let flash_s = tiny.flash_gb_per_token / 5.0;
    assert!(tiny.ms_per_token / 1e3 >= flash_s * 0.99, "{} ms vs {} s flash", tiny.ms_per_token, flash_s);
    // MTP and substitution levers do not make things slower than exact here
    let sub = sim::run(&d, &m, Some(&tr), &SimCfg { ram_usable_gb: Some(2.2), min_expert_cache_gb: 0.0, substitute: true, ..base }).unwrap();
    assert!(sub.tok_s >= tiny.tok_s);
}

#[test]
fn moetrc01_and_mob_v1_readers() {
    let dir = std::env::temp_dir().join(format!("mobsim_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // MOETRC01: header + one STEP(1 token) + 2 ROUTING records
    let mut b = Vec::new();
    b.extend_from_slice(b"MOETRC01");
    for v in [1u32, 2, 16, 2] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&0u64.to_le_bytes());
    b.push(1);
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&42u32.to_le_bytes());
    for l in 0..2u16 {
        b.push(2);
        b.extend_from_slice(&l.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(0);
        for e in [3u16 + l, 9] {
            b.extend_from_slice(&e.to_le_bytes());
        }
    }
    let p = dir.join("t.bin");
    std::fs::write(&p, &b).unwrap();
    let t = Trace::load(p.to_str().unwrap()).unwrap();
    assert_eq!(t.decode.len(), 1);
    assert_eq!(t.decode[0].id, 42);
    assert_eq!(t.decode[0].routing[1], vec![4, 9]);
    let p2 = dir.join("t.txt");
    std::fs::write(&p2, "# mob-trace v1\nH model=x\nT 0 5 1 10\nR 0 0 1:0.5 2:0.5\nR 1 0 3:0.5 4:0.5\nT 1 6 1 20\nR 0 0 1:0.5 7:0.5\nR 1 0 3:0.6 5:0.4\n").unwrap();
    let t2 = Trace::load(p2.to_str().unwrap()).unwrap();
    assert_eq!((t2.decode.len(), t2.top_k, t2.num_layers), (2, 2, 2));
    assert_eq!(t2.decode[1].routing[0], vec![1, 7]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn qwen4_layouts_parse_and_match_file_sizes() {
    let d = env!("CARGO_MANIFEST_DIR");
    for (q, file_gb) in [("UD-IQ3_S", 18.289), ("UD-Q6_K", 29.187)] {
        let m = ModelSpec::qwen4_from_layout(&format!("{d}/data/layout_{q}.json")).unwrap();
        let mtp = m.mtp.as_ref().unwrap();
        let total = m.experts_total() + m.dense_total() + m.embed_total_bytes + mtp.dense_bytes + mtp.expert_bytes * 256;
        // tensor bytes must account for the part-1 file size minus header/tokenizer (< 0.2 %)
        let r = total as f64 / (file_gb * 1e9);
        assert!(r > 0.995 && r < 1.0, "{q}: {r}");
    }
}
