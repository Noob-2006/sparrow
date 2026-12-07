//! moe-cache-sim: replay a routing trace (recorded with `TraceRecorder`, or synthetic) through the
//! cache policy + PCIe/compute model for several VRAM budgets and prefetch policies.
//!
//! Usage:
//!   moe-cache-sim [--trace FILE] [--save-trace FILE] [--tokens N] [--zipf S] [--temporal R]
//!                 [--affinity A] [--drift-every N] [--drift-frac F] [--seed N]
//!                 [--budgets 3,6,9,12] [--warmup N] [--pcie GBPS] [--dense-ms MS] [--expert-us US]
//!                 [--cpu-gbps GBPS] [--decay D] [--policies all|name,name..] [--miss gpu|cpu|both]
//! Policies: lfu, lfu+hot, temporal, router70, router90, mtp, all3 (temporal+router80+mtp70)
use moe_cache::sim::{ideal_tok_s, simulate, MissPolicy, SimConfig};
use moe_cache::trace::{synth_trace, SynthParams, Trace};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let num = |k: &str, d: f64| get(k).map(|v| v.parse::<f64>().expect(k)).unwrap_or(d);

    let trace = if let Some(p) = get("--trace") {
        Trace::load(&p)?
    } else {
        let sp = SynthParams {
            tokens: num("--tokens", 3000.0) as usize,
            zipf_s: num("--zipf", 0.9),
            temporal: num("--temporal", 0.3),
            token_affinity: num("--affinity", 0.15),
            drift_every: num("--drift-every", 500.0) as usize,
            drift_frac: num("--drift-frac", 0.1),
            seed: num("--seed", 1.0) as u64,
            ..Default::default()
        };
        println!("synthetic trace: {sp:?}");
        synth_trace(&sp)
    };
    if let Some(p) = get("--save-trace") {
        trace.save(&p)?;
        println!("saved trace to {p}");
    }
    let h = trace.header;
    let steps = trace.steps.len();
    let warmup = num("--warmup", (steps / 5) as f64) as usize;
    let budgets: Vec<f64> = get("--budgets").unwrap_or("3,6,9,12".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let base = SimConfig {
        pcie_gbps: num("--pcie", 13.0),
        gpu_dense_ms_per_token: num("--dense-ms", 9.2),
        gpu_expert_us: num("--expert-us", 12.6),
        cpu_gbps: num("--cpu-gbps", 45.0),
        lfu_decay: num("--decay", 0.995),
        warmup_steps: warmup,
        hot_warm_steps: warmup.max(1),
        ..Default::default()
    };
    let all_pol = ["lfu", "lfu+hot", "temporal", "router70", "router90", "mtp", "all3"];
    let pols: Vec<String> = match get("--policies").as_deref() {
        None | Some("all") => all_pol.iter().map(|s| s.to_string()).collect(),
        Some(s) => s.split(',').map(|x| x.to_string()).collect(),
    };
    let misses: Vec<MissPolicy> = match get("--miss").as_deref() {
        Some("gpu") => vec![MissPolicy::GpuFetch],
        Some("cpu") => vec![MissPolicy::CpuCompute],
        _ => vec![MissPolicy::GpuFetch, MissPolicy::CpuCompute],
    };
    println!(
        "trace: {} steps, {} tokens, {} layers x {} experts, top-{}; warm-up {} steps excluded; expert {} B; PCIe {} GB/s",
        steps,
        trace.n_tokens(),
        h.num_layers,
        h.num_experts,
        h.top_k,
        warmup,
        base.expert_bytes,
        base.pcie_gbps
    );
    println!(
        "all-resident bound: {:.1} tok/s (dense {} ms/token + {} us/expert)",
        ideal_tok_s(&base, h.num_layers as usize, h.top_k as usize),
        base.gpu_dense_ms_per_token,
        base.gpu_expert_us
    );
    println!(
        "{:>6} {:>6} {:>9} {:>6} {:>6} {:>6} {:>9} {:>8} {:>8} {:>8}",
        "budget", "slots", "policy", "miss", "hit%", "late%", "PCIe MB/t", "pf prec", "stall ms", "tok/s"
    );
    for &gb in &budgets {
        let slots = ((gb * (1u64 << 30) as f64) / base.expert_bytes as f64) as usize;
        for pol in &pols {
            let mut c = SimConfig { capacity_slots: slots, ..base.clone() };
            match pol.as_str() {
                "lfu" => {}
                "lfu+hot" => c.hot_slots = slots / 2,
                "temporal" => c.use_temporal = true,
                "router70" => c.oracle_accuracy = Some(0.7),
                "router90" => c.oracle_accuracy = Some(0.9),
                "mtp" => c.mtp_accuracy = Some(0.7),
                "all3" => {
                    c.use_temporal = true;
                    c.oracle_accuracy = Some(0.8);
                    c.mtp_accuracy = Some(0.7);
                }
                other => anyhow::bail!("unknown policy {other}"),
            }
            for &m in &misses {
                c.miss_policy = m;
                let r = simulate(&trace, &c);
                println!(
                    "{:>5.0}G {:>6} {:>9} {:>6} {:>6.1} {:>6.1} {:>9.1} {:>8.2} {:>8.2} {:>8.1}",
                    gb,
                    slots,
                    pol,
                    if m == MissPolicy::GpuFetch { "gpu" } else { "cpu" },
                    100.0 * r.hit_rate(),
                    100.0 * r.late_hits as f64 / r.accesses.max(1) as f64,
                    r.pcie_mb_per_token(),
                    r.prefetch_precision(),
                    r.stall_ms / r.tokens.max(1) as f64,
                    r.tok_s()
                );
            }
        }
    }
    Ok(())
}
