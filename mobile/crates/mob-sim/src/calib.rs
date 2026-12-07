//! Calibration: hand-built layouts of published models and the published measurements the simulator must
//! reproduce. Every measurement has its DEVICES.md id (§7 tables) and URL; every layout number its derivation.
use crate::cache::Policy;
use crate::device::DeviceDb;
use crate::model::{AttnSpec, ModelSpec};
use crate::sim::{self, SimCfg};
use crate::trace::Trace;

const MB: f64 = 1e6;
const GBF: f64 = 1e9;

#[allow(clippy::too_many_arguments)]
pub fn simple(
    name: &str, quant: &str, n_layers: usize, n_experts: usize, top_k: usize, expert_b: f64, dense_per_token: f64,
    lm_head: f64, attn_layers: Vec<usize>, kv_elems: usize, state_bytes: u64, state_layers: Vec<usize>, bpw: f64,
    active_params: f64, qdim: usize,
) -> ModelSpec {
    let per_layer = ((dense_per_token - lm_head) / n_layers as f64) as u64;
    ModelSpec {
        name: name.into(),
        quant: quant.into(),
        n_layers,
        n_experts,
        top_k,
        expert_bytes: if n_experts > 0 { vec![expert_b as u64; n_layers] } else { vec![] },
        dense_bytes: vec![per_layer; n_layers],
        lm_head_bytes: lm_head as u64,
        embed_row_bytes: 4096,
        embed_total_bytes: 0,
        attn: AttnSpec { layers: attn_layers, kv_elems_per_token: kv_elems, sparse_budget: None, idx_elems_per_token: 0.0, idx_bytes: 1.0 },
        state_bytes,
        state_layers,
        mtp: None,
        engram: None,
        bpw,
        active_params,
        attn_qdim: qdim,
        provenance: "hand-built calibration layout (calib.rs)".into(),
    }
}

/// LLaMA-7B (llama.cpp bench model): 32 layers, 4096 hidden, 32 kv heads × 128 (KV 2×4096 elems/token/layer),
/// 6.74 B params. Q4_0 file 3.56 GiB = 3.83 GB, Q8_0 6.67 GiB = 7.16 GB (llama.cpp #4167 header).
/// Per-token reads = file − token_embd (32000×4096 at the file's type, gathered not read).
pub fn llama7b(q8: bool) -> ModelSpec {
    let (file, bpw, quant) = if q8 { (7.16 * GBF, 8.5, "Q8_0") } else { (3.83 * GBF, 4.5, "Q4_0") };
    let embd = 32000.0 * 4096.0 * bpw / 8.0;
    let lm = 32000.0 * 4096.0 * if q8 { 8.5 } else { 6.56 } / 8.0; // Q4_0 files keep output.weight in Q6_K
    simple("LLaMA-7B", quant, 32, 0, 0, 0.0, file - embd, lm, (0..32).collect(), 2 * 4096, 0, vec![], bpw, 6.74e9, 4096)
}

/// Llama-3.1-8B w4a16 (Genie): 8.03 B params; 4-bit weights with per-group scales ≈ 4.3 bpw for the 7.0 B
/// non-embedding params, lm_head 128256×4096 kept at 8 bit (QNN default for the head) → 3.76 + 0.53 GB ≈ 4.3 GB.
/// Assumption-level (±10 %): Qualcomm does not publish the per-tensor layout.
pub fn llama31_8b_w4() -> ModelSpec {
    let lm = 128256.0 * 4096.0;
    simple("Llama-3.1-8B", "w4a16", 32, 0, 0, 0.0, 7.0e9 * 4.3 / 8.0 + lm, lm, (0..32).collect(), 2 * 8 * 128, 0, vec![], 4.3, 8.03e9, 4096)
}

/// Llama-3.2-3B w4a16 (Genie): 3.21 B params, tied 128256×3072 embedding used as lm_head (8 bit) →
/// 2.82 B × 4.3/8 + 0.39 GB ≈ 1.91 GB per token. Assumption-level (±10 %).
pub fn llama32_3b_w4() -> ModelSpec {
    let lm = 128256.0 * 3072.0;
    simple("Llama-3.2-3B", "w4a16", 28, 0, 0, 0.0, 2.82e9 * 4.3 / 8.0 + lm, lm, (0..28).collect(), 2 * 8 * 128, 0, vec![], 4.3, 3.21e9, 3072)
}

/// Llama-2-7B pure Q4_0 (3.56 GB file, HF imi2/llama-2-7b-chat-pure-Q4_0-gguf).
pub fn llama2_7b_q4() -> ModelSpec {
    let embd = 32000.0 * 4096.0 * 4.5 / 8.0;
    simple("Llama-2-7B", "pure Q4_0", 32, 0, 0, 0.0, 3.56 * GBF - embd, 32000.0 * 4096.0 * 4.5 / 8.0, (0..32).collect(), 2 * 4096, 0, vec![], 4.5, 6.74e9, 4096)
}

/// Qwen3-30B-A3B: 48 layers, hidden 2048, 128 experts top-8, expert inter 768 (3×2048×768 = 4.72 M params),
/// attention q 32×128, kv 4×128 (KV 2×512 elems/token/layer), untied lm_head 151936×2048.
/// Dense (attn+router) ≈ 19.1 M/layer × 48 = 0.92 B. `bpw` = bits per weight of the quant incl. scales.
pub fn qwen3_30b_a3b(bpw: f64, quant: &str) -> ModelSpec {
    let eb = 4.72e6 * bpw / 8.0;
    let lm = 151936.0 * 2048.0 * bpw / 8.0;
    let dense = 0.92e9 * bpw / 8.0 + lm;
    simple("Qwen3-30B-A3B", quant, 48, 128, 8, eb, dense, lm, (0..48).collect(), 2 * 4 * 128, 0, vec![], bpw, 3.3e9, 32 * 128)
}

/// Qwen3.5/3.6-35B-A3B (same shape family as Qwen4 without hc/PLE): 40 layers (30 DeltaNet + 10 gated attention),
/// 256 experts top-8, expert inter 512 (3.15 M params), dense ≈ 1.9 B incl. shared experts, lm_head 248320×2048,
/// KV 2 kv heads × 256 (1024 elems/token/layer), DeltaNet state ≈ 63 MB. Assumption-level shape (proxy).
pub fn qwen36_35b_a3b(bpw: f64, quant: &str) -> ModelSpec {
    let eb = 3.15e6 * bpw / 8.0;
    let lm = 248320.0 * 2048.0 * bpw / 8.0;
    let dense = 1.9e9 * bpw / 8.0 + lm;
    simple("Qwen3.6-35B-A3B", quant, 40, 256, 8, eb, dense, lm, (0..40).filter(|l| l % 4 == 3).collect(), 1024, 63_000_000, (0..40).filter(|l| l % 4 != 3).collect(), bpw, 3.0e9, 16 * 256)
}

pub struct Point {
    pub id: &'static str,
    pub what: String,
    pub device: &'static str,
    pub measured: f64,
    pub predicted: f64,
    pub kind: &'static str,
    pub source: &'static str,
    pub used_for: &'static str,
}

pub fn run_all(db: &DeviceDb, trace: &Trace) -> anyhow::Result<Vec<Point>> {
    let mut out = Vec::new();
    let res = |ctx| SimCfg { all_resident: true, ctx, warmup: 50, max_tokens: 300, prefetch_acc: 0.0, kv_elem_bytes: 2.0, ..Default::default() };
    let dec = |id, device: &'static str, m: &ModelSpec, cfg: SimCfg, tr: Option<&Trace>, meas: f64, src, used: &'static str| -> anyhow::Result<Point> {
        let d = db.get(device)?;
        let r = sim::run(&d, m, tr, &cfg)?;
        Ok(Point { id, what: if m.n_experts > 0 && !cfg.all_resident { format!("{} {} decode ctx {} (sim hit {:.0}%, {:.2} GB/tok flash)", m.name, m.quant, cfg.ctx, r.hit_rate * 100.0, r.flash_gb_per_token) } else { format!("{} {} decode ctx {}", m.name, m.quant, cfg.ctx) }, device, measured: meas, predicted: r.tok_s, kind: "decode", source: src, used_for: used })
    };
    let q30 = qwen3_30b_a3b(4.5, "MLX 4-bit");
    let tr48 = trace.remap(48, 128, 8);
    // --- resident decode
    out.push(dec("C1", "mba_m5_16", &llama7b(false), res(128), None, 31.88, "llama.cpp #4167 M5 tg128", "fit: M5 gpu bw_eff")?);
    out.push(dec("C2", "mba_m5_16", &llama7b(true), res(128), None, 18.42, "llama.cpp #4167 M5 tg128", "check")?);
    out.push(dec("C3", "m4_10gpu", &llama7b(false), res(128), None, 24.11, "llama.cpp #4167 M4 tg128", "check (M4 profile, same eff)")?);
    out.push(dec("C4", "m4_10gpu", &llama7b(true), res(128), None, 13.54, "llama.cpp #4167 M4 tg128", "check")?);
    out.push(dec("C5", "mba_m5_16", &q30, res(1024), Some(&tr48), 52.6, "omlx.ai/benchmarks/s0ddk75e M5 1k", "fit: gpu moe_overhead_us")?);
    out.push(dec("C6", "mba_m5_16", &q30, res(8192), Some(&tr48), 36.6, "omlx.ai/benchmarks/s0ddk75e M5 8k", "fit: gpu attn_eff")?);
    out.push(dec("C7", "mba_m5_16", &q30, res(32768), Some(&tr48), 16.7, "omlx.ai/benchmarks/s0ddk75e M5 32k", "check (KV at depth)")?);
    out.push(dec("C8", "s26u_12", &llama31_8b_w4(), SimCfg { unit: Some("npu".into()), kv_elem_bytes: 1.0, ..res(4096) }, None, 13.04, "HF qualcomm/Llama-v3.1-8B-Instruct, 8 Elite Gen 5, 4K", "fit: npu bw_eff")?);
    out.push(dec("C9", "s26u_12", &llama32_3b_w4(), SimCfg { unit: Some("npu".into()), kv_elem_bytes: 1.0, ..res(4096) }, None, 28.2, "HF qualcomm/Llama-v3.2-3B-Instruct, 8 Elite Gen 5, 4K", "fit: npu layer_overhead_us")?);
    out.push(dec("C10", "oneplus13_8elite", &llama2_7b_q4(), SimCfg { unit: Some("cpu".into()), ..res(128) }, None, 12.8, "HF imi2/llama-2-7b-chat-pure-Q4_0-gguf, 8 Elite CPU", "fit: cpu bw_eff")?);
    // --- streaming decode (weights exceed RAM)
    let q36 = qwen36_35b_a3b(4.5, "MLX 4-bit");
    // MLX holds ~1.7 GB; experts come through pread + the OS page cache (≈8 GB of free RAM on a 16 GB Air), next-layer prefetch
    let stream_cfg = SimCfg {
        ctx: 1024, kv_elem_bytes: 2.0, policy: Policy::Lru, ram_usable_gb: Some(1.7 + 8.0), engram_cache_mb: 0.0, embed_cache_mb: 0.0,
        prefetch_acc: 0.6, warmup: 300, ..Default::default()
    };
    out.push(dec("C11a", "mba_m5_16", &q36, stream_cfg.clone(), Some(trace), 15.0, "discuss.huggingface.co/t/.../182775 (M5 Air 16 GB, experts on SSD)", "interpretation A: OS page cache ~8 GB acts as expert cache")?);
    // interpretation B: experts read with F_NOCACHE / no page-cache reuse, only a small in-process buffer (~0.5 GB)
    let nocache = SimCfg { ram_usable_gb: Some(1.7 + 0.5), min_expert_cache_gb: 0.0, ..stream_cfg.clone() };
    out.push(dec("C11b", "mba_m5_16", &q36, nocache, Some(trace), 15.0, "same", "interpretation B: no page cache, ~0.5 GB buffer (SSD-bound)")?);
    // flash-moe fork, M4 Mac mini 16 GB, Qwen3.5-35B-A3B 4-bit with K=6 active experts, 11.5 tok/s; SSD-bound per README
    let q35k6 = { let mut m = qwen36_35b_a3b(4.5, "4-bit K=6"); m.name = "Qwen3.5-35B-A3B".into(); m.top_k = 6; m };
    let tr6 = trace.remap(40, 256, 6);
    let fm = SimCfg { ram_usable_gb: Some(1.7 + 0.5), min_expert_cache_gb: 0.0, ..stream_cfg.clone() };
    out.push(dec("C14", "m4mini_16", &q35k6, fm, Some(&tr6), 11.5, "github.com/tayoun/flash-moe (M4 mini 16 GB)", "check (SSD-bound, small buffer)")?);
    // llama.cpp RFC #23324: Qwen3-30B-A3B Q6_K on M3 Pro 36 GB, N expert slots of 128 per layer, on-demand paging (no prefetch)
    let q30q6 = qwen3_30b_a3b(6.5625, "Q6_K");
    for (slots, meas, id) in [(64usize, 27.5, "C12a"), (32, 22.1, "C12b"), (16, 15.7, "C12c"), (8, 12.0, "C12d")] {
        let cache_gb = slots as f64 * 48.0 * 4.72e6 * 6.5625 / 8.0 / GBF;
        let dense = q30q6.dense_total() as f64 / GBF;
        let cfg = SimCfg {
            ctx: 512, kv_elem_bytes: 2.0, policy: Policy::Lru, prefetch_acc: 0.0, engram_cache_mb: 0.0, embed_cache_mb: 0.0, min_expert_cache_gb: 0.0,
            ram_usable_gb: Some(cache_gb + dense + 0.5 + 0.05), warmup: 300, ..Default::default()
        };
        let d = db.get("m3pro_18gpu")?;
        let r = sim::run(&d, &q30q6, Some(&tr48), &cfg)?;
        out.push(Point { id, what: format!("Qwen3-30B-A3B Q6_K, {slots}/128 expert slots ({cache_gb:.1} GB cache; sim hit {:.0}%, {:.2} GB/tok flash)", r.hit_rate * 100.0, r.flash_gb_per_token), device: "m3pro_18gpu", measured: meas, predicted: r.tok_s, kind: "decode", source: "llama.cpp discussion #23324", used_for: "not applicable: 36 GB machine, OS page cache holds all experts (copy-bound, not SSD-bound)" });
    }
    // M1 Pro 16 GB, same model (25 GB GGUF > RAM): 13 tok/s; the page cache + wired slots hold ~10 GB of experts
    let m1 = SimCfg { ctx: 512, kv_elem_bytes: 2.0, policy: Policy::Lru, prefetch_acc: 0.0, engram_cache_mb: 0.0, embed_cache_mb: 0.0, ram_usable_gb: Some(11.0), warmup: 300, ..Default::default() };
    out.push(dec("C12e", "m1pro_16", &q30q6, m1, Some(&tr48), 13.0, "llama.cpp discussion #23324 (M1 Pro 16 GB)", "check (SSD path, cache = wired + page cache ≈ 11 GB)")?);
    out.push(dec("C12v", "m3pro_18gpu", &q30q6, res(512), Some(&tr48), 38.1, "llama.cpp discussion #23324 (vanilla, resident)", "fit: m3pro gpu bw_eff")?);
    // BigMoMo (OnePlus 15, 8 Elite Gen 5 16 GB, UFS 4.1): Qwen3-30B-A3B Q4_0 (4.5 bpw), 11.52 GB available
    let q30q4 = qwen3_30b_a3b(4.5, "Q4_0");
    let bm = SimCfg { ctx: 512, kv_elem_bytes: 2.0, policy: Policy::LfuDecay(0.98), prefetch_acc: 0.6, ram_usable_gb: Some(11.52), engram_cache_mb: 0.0, warmup: 300, unit: Some("npu".into()), ..Default::default() };
    out.push(dec("C13", "oneplus15", &q30q4, bm, Some(&tr48), 1000.0 / 304.4, "arXiv 2609.14643 BigMoMo TPOT 304 ms", "not fitted (implementation-limited, see REPORT)")?);
    // --- prefill
    let pre = |id, device: &'static str, m: &ModelSpec, cfg: SimCfg, len: usize, meas: f64, src, used: &'static str| -> anyhow::Result<Point> {
        let d = db.get(device)?;
        let split = crate::budget::Split::compute(&d, m, &cfg);
        let (tps, ..) = sim::prefill(&d, m, &split, &cfg, len);
        Ok(Point { id, what: format!("{} {} prefill {} tok", m.name, m.quant, len), device, measured: meas, predicted: tps, kind: "prefill", source: src, used_for: used })
    };
    out.push(pre("P1", "mba_m5_16", &llama7b(false), res(512), 512, 722.8, "llama.cpp #4167 M5 pp512", "fit: M5 gpu tflops_eff")?);
    out.push(pre("P2", "m4_10gpu", &llama7b(false), res(512), 512, 221.3, "llama.cpp #4167 M4 pp512", "fit: M4 tflops")?);
    out.push(pre("P3", "mba_m5_16", &q30, res(4096), 4096, 993.0, "omlx.ai s0ddk75e M5 4k", "check")?);
    // EStream: experts streamed from UFS (peak memory 1.5-1.9 GiB → ~no expert cache)
    let es = SimCfg { ram_usable_gb: Some(1.8), min_expert_cache_gb: 0.0, engram_cache_mb: 0.0, embed_cache_mb: 0.0, kv_elem_bytes: 2.0, ..Default::default() };
    out.push(pre("P4", "oneplus15", &q30q4, SimCfg { ctx: 1024, ..es.clone() }, 1024, 1024.0 / 4.84, "arXiv 2609.06551 EStream TTFT 4.84 s @1K", "check (flash-bound prefill)")?);
    out.push(pre("P5", "oneplus15", &q30q4, SimCfg { ctx: 4096, ..es }, 4096, 4096.0 / 6.84, "arXiv 2609.06551 EStream TTFT 6.84 s @4K", "fit: npu tflops_eff")?);
    let _ = MB;
    Ok(out)
}
