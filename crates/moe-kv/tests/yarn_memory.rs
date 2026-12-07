//! YaRN table correctness vs the reference formulas, and memory accounting for the 4M configuration.
use moe_kv::memory::{hot_blocks_for_budget, plan};
use moe_kv::mock::test_config;
use moe_kv::rope::{RopeParams, Yarn};
use moe_kv::KvOptions;

/// Literal f32 transcription of HF `_compute_yarn_parameters` (torch float32 semantics).
fn hf_yarn_f32(base: f32, dim: usize, factor: f32, orig: f32, beta_fast: f32, beta_slow: f32) -> (Vec<f32>, f32) {
    let pi = std::f32::consts::PI;
    let find_dim = |rot: f32| (dim as f32 * (orig / (rot * 2.0 * pi)).ln()) / (2.0 * base.ln());
    let low = find_dim(beta_fast).floor().max(0.0);
    let high = find_dim(beta_slow).ceil().min(dim as f32 - 1.0);
    let high = if low == high { high + 0.001 } else { high };
    let inv: Vec<f32> = (0..dim / 2)
        .map(|i| {
            let pf = base.powf((2 * i) as f32 / dim as f32);
            let extra = 1.0 / pf;
            let inter = 1.0 / (factor * pf);
            let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
            let ef = 1.0 - ramp;
            inter * (1.0 - ef) + extra * ef
        })
        .collect();
    (inv, 0.1 * factor.ln() + 1.0)
}

#[test]
fn yarn_tables_vs_reference_formula() {
    for &factor in &[2.0f64, 4.0, 8.0] {
        let p = RopeParams::new(1e7, 256, 0.25, Some(Yarn::new(factor, 1 << 20)));
        let d = RopeParams::new(1e7, 256, 0.25, None);
        let (hf, att) = hf_yarn_f32(1e7, 64, factor as f32, (1u32 << 20) as f32, 32.0, 1.0);
        let mut worst = 0f64;
        for i in 0..32 {
            worst = worst.max(((p.inv_freq[i] - hf[i]) / hf[i]).abs() as f64);
        }
        println!("factor {factor}: max rel diff vs HF transcription {worst:.2e}, mscale {} (HF {att})", p.attention_scaling);
        assert!(worst < 2e-6);
        assert!((p.attention_scaling - att).abs() < 1e-6);
        // YaRN paper (arXiv 2309.00071) eq. 18-21: r(d) = L / lambda_d, lambda_d = 2*pi/theta_d.
        // r > beta (=32): no interpolation; r < alpha (=1): pure position interpolation theta/s.
        let l = (1u64 << 20) as f64;
        for i in 0..32 {
            let theta = d.inv_freq[i] as f64;
            let r = l * theta / (2.0 * std::f64::consts::PI);
            let got = p.inv_freq[i] as f64;
            if r > 32.0 * 1.5 {
                assert!((got - theta).abs() / theta < 1e-6, "dim {i} r={r} should be extrapolated");
            } else if r < 1.0 / 1.5 {
                assert!((got - theta / factor).abs() / (theta / factor) < 1e-6, "dim {i} r={r} should be interpolated");
            } else {
                assert!(got <= theta * (1.0 + 1e-6) && got >= theta / factor * (1.0 - 1e-6));
            }
        }
        // monotone decreasing frequencies
        assert!(p.inv_freq.windows(2).all(|w| w[1] < w[0]));
    }
    // automatic selection from the model config: 4M context -> factor 4 over the native 1M
    let cfg = test_config();
    let p = RopeParams::from_config(&cfg, 4 << 20, None);
    let y = p.yarn.expect("yarn enabled");
    assert_eq!(y.factor, 4.0);
    assert_eq!(y.original_max_position_embeddings, 1 << 20);
    assert!(RopeParams::from_config(&cfg, 1 << 20, None).yarn.is_none());
    // cos/sin at the far end of 4M: bf16(cos(float32(pos*inv))*mscale)
    let pos = (4 << 20) - 1;
    let (c, s) = p.cos_sin(pos);
    for i in 0..32 {
        let f = (pos as f32) * p.inv_freq[i];
        let ce = (f as f64).cos() * p.attention_scaling as f64;
        let se = (f as f64).sin() * p.attention_scaling as f64;
        assert!((c[i] as f64 - ce).abs() <= 2f64.powi(-8) * ce.abs().max(1e-3) + 1e-6);
        assert!((s[i] as f64 - se).abs() <= 2f64.powi(-8) * se.abs().max(1e-3) + 1e-6);
        assert_eq!(c[i], c[i + 32]);
    }
}

#[test]
fn memory_4m_fits_budget() {
    let gib = 1usize << 30;
    let mut o = KvOptions { max_context: 4 << 20, chunk: 512, idx_fp8: true, warm_blocks: 0, ..Default::default() };
    // 10 full-attention layers + MTP layer (40)
    let layers = 11;
    let budget = 2 * gib + gib / 2;
    o.hot_blocks = hot_blocks_for_budget(layers, 1, &o, budget);
    // RAM warm tier configurable: e.g. 12 GiB of pinned RAM
    o.warm_blocks = 12 * gib / moe_kv::tier::WARM_BYTES;
    let b = plan(layers, 1, &o);
    println!("{b}");
    assert!(b.vram_context() <= budget, "VRAM context {} > budget", b.vram_context());
    assert!(o.hot_blocks >= b.step_working_set_blocks, "hot pool {} smaller than per-step working set {}", o.hot_blocks, b.step_working_set_blocks);
    assert!(b.weights < 400 << 20);
    assert!(b.vram_total() < 3 * gib);
    // without the MTP layer and with BF16 indexer keys it would not fit as comfortably
    let mut o16 = o.clone();
    o16.idx_fp8 = false;
    o16.hot_blocks = 0;
    let b16 = plan(layers, 1, &o16);
    println!("bf16 indexer keys would need {:.2} GiB before any hot blocks", b16.vram_context() as f64 / gib as f64);
    // 1M configuration: everything in RAM
    let o1 = KvOptions { max_context: 1 << 20, hot_blocks: 8192, warm_blocks: (1 << 20) / 64 * layers, ..Default::default() };
    let b1 = plan(layers, 1, &o1);
    println!("{b1}");
    assert_eq!(b1.nvme_cold, 0);
    assert!(b1.vram_context() <= budget);
}

#[test]
fn memory_accounting_matches_allocation() {
    moe_api::cuda::set_device(0).unwrap();
    let dir = std::env::temp_dir();
    let o = KvOptions { max_context: 1 << 16, hot_blocks: 64, warm_blocks: 32, warm_chunk_blocks: 32, cold_dir: dir, ..Default::default() };
    let cfg = test_config();
    let mw = moe_kv::mock::MockWeights::new(cfg.clone(), &[3], 1, false);
    let e = moe_kv::SparseAttention::new(&mw, &[3], o.clone()).unwrap();
    let r = e.memory_report();
    let b = plan(1, 1, &o);
    println!("report {r:?}\nplan weights {} hot {} ws {} warm {}", b.weights, b.hot, b.workspace, b.ram_warm);
    assert_eq!(r.vram_weights - 32 * 4, b.weights);
    assert_eq!(r.vram_hot, b.hot);
    assert_eq!(r.vram_workspace, b.workspace);
    assert_eq!(r.ram_warm, b.ram_warm);
}

/// Round 3: allocation == plan for every K/V format and the TurboQuant indexer-key options.
#[test]
fn memory_accounting_matches_allocation_formats() {
    moe_api::cuda::set_device(0).unwrap();
    let cfg = test_config();
    let mw = moe_kv::mock::MockWeights::new(cfg.clone(), &[3], 1, false);
    for f in moe_kv::KvFormat::ALL {
        for (idx_tq4, copy) in [(false, false), (true, false), (false, true)] {
            let dir = std::env::temp_dir();
            let o = KvOptions {
                max_context: 1 << 16,
                hot_blocks: 64,
                warm_blocks: 32,
                warm_chunk_blocks: 32,
                cold_dir: dir,
                kv_format: f,
                idx_tq4,
                idx_copy_tq4: copy,
                ..Default::default()
            };
            let e = moe_kv::SparseAttention::new(&mw, &[3], o.clone()).unwrap();
            let r = e.memory_report();
            let b = plan(1, 1, &o);
            assert_eq!(r.vram_hot, b.hot, "{f}");
            assert_eq!(r.vram_workspace, b.workspace, "{f}");
            assert_eq!(r.ram_warm, b.ram_warm, "{f}");
            assert_eq!(b.hot, 64 * f.hot_bytes());
        }
    }
}

/// Round 3: KV memory by format at 128K / 1M / 4M (10 main layers + MTP = 11, one sequence) and the hot-pool
/// capacity a fixed VRAM budget buys (input for the expert cache: `hot_blocks_for_budget`).
#[test]
fn kv_format_memory_table() {
    let layers = 11;
    let mb = |b: usize| b as f64 / (1u64 << 20) as f64;
    let gb = |b: usize| b as f64 / 1e9;
    println!("| format | B/token/layer | hot block B | full-context K/V (hot part) 128K / 1M / 4M | hot pool 6144+614 blocks (MB) | tokens/layer in a 400 MB hot pool |");
    println!("|---|---|---|---|---|---|");
    let fp8_pool = (6144 + 614) * moe_kv::KvFormat::Fp8.hot_bytes();
    for f in moe_kv::KvFormat::ALL {
        let kv = |ctx: usize| ctx.div_ceil(64) * layers * f.hot_bytes();
        let pool = (6144 + 614) * f.hot_bytes();
        println!(
            "| {} | {} | {} | {:.2} / {:.2} / {:.1} GB | {:.0} (frees {:.0}) | {} |",
            f.name(),
            f.bytes_per_token(),
            f.hot_bytes(),
            gb(kv(1 << 17)),
            gb(kv(1 << 20)),
            gb(kv(1 << 22)),
            mb(pool),
            mb(fp8_pool - pool),
            (400usize << 20) / f.hot_bytes() * 64 / layers
        );
    }
    // per-sequence cost at 262K (multi-sequence serving): VRAM per sequence (indexer keys + tables/ring/selection,
    // excluding the shared hot pool and workspace) and the RAM tier needed to hold the whole sequence
    let ctx = 1usize << 18;
    println!("| 262K per sequence (11 layers) | VRAM idx keys + tables | RAM (whole K/V in the warm tier) |");
    println!("|---|---|---|");
    for (f, label, idx_fp8, rr, itq, copy) in [
        (moe_kv::KvFormat::Fp8, "fp8 KV, bf16 idx + FP8 rerank copy (default <=1M)", false, true, false, false),
        (moe_kv::KvFormat::Fp8, "fp8 KV, bf16 idx, no rerank", false, false, false, false),
        (moe_kv::KvFormat::Fp8, "fp8 KV, FP8 idx", true, false, false, false),
        (moe_kv::KvFormat::Fp8, "fp8 KV, bf16 idx + tq4 rerank copy", false, true, false, true),
        (moe_kv::KvFormat::Tq4, "tq4 KV, bf16 idx + FP8 rerank copy", false, true, false, false),
        (moe_kv::KvFormat::Tq4, "tq4 KV, tq4 idx", false, false, true, false),
    ] {
        let o = KvOptions { max_context: ctx, idx_fp8, idx_rerank: rr, idx_tq4: itq, idx_copy_tq4: copy, kv_format: f, hot_blocks: 0, ..Default::default() };
        let b1 = plan(layers, 1, &o);
        let b2 = plan(layers, 2, &o);
        let per = (b2.idx_keys + b2.tables_rings) - (b1.idx_keys + b1.tables_rings);
        let ram = ctx / 64 * layers * f.hot_bytes();
        println!("| {label} | {:.1} MB | {:.2} GB |", mb(per), gb(ram));
    }
    // the same 2.5 GiB VRAM context budget as the 4M plan: hot blocks it buys per format
    let gib = 1usize << 30;
    for (ctx, idx_fp8, rr) in [(1usize << 17, false, true), (1 << 20, false, true), (1 << 22, true, false)] {
        for (f, itq) in [(moe_kv::KvFormat::Fp8, false), (moe_kv::KvFormat::Tq4, false), (moe_kv::KvFormat::Tq4, true), (moe_kv::KvFormat::K5V4, false)] {
            let o = KvOptions { max_context: ctx, idx_fp8: idx_fp8 && !itq, idx_tq4: itq, idx_rerank: rr, kv_format: f, ..Default::default() };
            let mut q = o.clone();
            q.hot_blocks = 0;
            let fixed = plan(layers, 1, &q);
            let hb = hot_blocks_for_budget(layers, 1, &o, 2 * gib + gib / 2);
            println!(
                "ctx {ctx:8} {:5} idx_tq4 {itq:5}: indexer keys {:7.1} MB, fixed VRAM ctx {:7.1} MB, hot blocks in 2.5 GiB {hb}",
                f.name(),
                mb(fixed.idx_keys),
                mb(fixed.vram_context())
            );
        }
    }
}
