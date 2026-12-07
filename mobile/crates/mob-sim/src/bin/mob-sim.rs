//! mob-sim CLI.
//!   mob-sim run    --device D --layout L.json --trace a.bin[,b.bin] [--ctx N] [--mtp K] [--accept a,b,c] [--subst]
//!                  [--policy lfu|lfu:0.95|lru|belady|static] [--pf-acc X] [--pf-depth D] [--kv f16|fp8|int4] [--idx-q4]
//!                  [--state-bf16] [--draft-vocab N] [--ram GB] [--dense-frac F] [--reads-per-expert N] [--sustained]
//!                  [--resident] [--unit npu|gpu|cpu] [--kv-churn X] [--json]
//!   mob-sim calib  [--trace ...]            calibration table (markdown)
//!   mob-sim report [--out file.md]          all REPORT.md tables (both devices, levers, sweeps)
//! Defaults: --devices crates/mob-sim/data/devices.json; traces = data/traces/*.nomtp.bin + fast/trace_silkroad.bin.
use anyhow::{bail, Context, Result};
use mob_sim::budget::GB;
use mob_sim::cache::Policy;
use mob_sim::calib;
use mob_sim::device::{Device, DeviceDb};
use mob_sim::model::ModelSpec;
use mob_sim::sim::{self, SimCfg, SimResult};
use mob_sim::trace::Trace;
use std::fmt::Write as _;

fn crate_dir() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn default_traces() -> Vec<String> {
    let d = format!("{}/data/traces", crate_dir());
    let mut v: Vec<String> = ["p1_essay", "p2_code", "p3_zh", "p4_math"]
        .iter()
        .map(|p| format!("{d}/{p}.nomtp.bin"))
        .filter(|p| std::fs::metadata(p).map(|m| m.len() > 1000).unwrap_or(false))
        .collect();
    let silk = format!("{}/../../../fast/trace_silkroad.bin", crate_dir());
    if std::fs::metadata(&silk).is_ok() {
        v.push(silk);
    }
    v
}

fn load_traces(list: &[String]) -> Result<Trace> {
    Trace::concat(list.iter().map(|p| Trace::load(p)).collect::<Result<Vec<_>>>()?)
}

struct Args {
    v: Vec<String>,
}
impl Args {
    fn get(&self, k: &str) -> Option<String> {
        self.v.iter().position(|a| a == k).and_then(|i| self.v.get(i + 1).cloned())
    }
    fn has(&self, k: &str) -> bool {
        self.v.iter().any(|a| a == k)
    }
}

fn kv_bytes(s: &str) -> Result<f64> {
    Ok(match s {
        "f16" | "bf16" => 2.0,
        "fp8" | "int8" | "q8" => 1.03,
        "int4" | "q4" => 0.53,
        _ => bail!("kv dtype {s}"),
    })
}

fn cfg_from(a: &Args, dev: &Device, m: &ModelSpec) -> Result<SimCfg> {
    let mut c = SimCfg { ctx: dev.ctx_target, ..Default::default() };
    if let Some(v) = a.get("--ctx") {
        c.ctx = v.parse()?;
    }
    if let Some(v) = a.get("--mtp") {
        c.mtp_k = v.parse()?;
    }
    if let Some(v) = a.get("--accept") {
        c.accept = v.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?;
    }
    c.substitute = a.has("--subst");
    if let Some(v) = a.get("--policy") {
        c.policy = Policy::parse(&v).context("policy")?;
    }
    if let Some(v) = a.get("--pf-acc") {
        c.prefetch_acc = v.parse()?;
    }
    if let Some(v) = a.get("--pf-depth") {
        c.prefetch_depth = v.parse()?;
    }
    if let Some(v) = a.get("--kv") {
        c.kv_elem_bytes = kv_bytes(&v)?;
    }
    if a.has("--idx-q4") {
        c.idx_bytes = Some(0.53);
    }
    if a.has("--state-bf16") {
        c.state_scale = 0.5;
    }
    if let Some(v) = a.get("--draft-vocab") {
        let n: f64 = v.parse()?;
        c.draft_head_bytes = Some((m.lm_head_bytes as f64 * n / 248320.0) as u64);
    }
    if let Some(v) = a.get("--ram") {
        c.ram_usable_gb = Some(v.parse()?);
    }
    if let Some(v) = a.get("--dense-frac") {
        c.dense_resident_frac = Some(v.parse()?);
    }
    if let Some(v) = a.get("--reads-per-expert") {
        c.reads_per_expert = v.parse()?;
    }
    if let Some(v) = a.get("--kv-churn") {
        c.kv_churn = v.parse()?;
    }
    if let Some(v) = a.get("--unit") {
        c.unit = Some(v);
    }
    c.sustained = a.has("--sustained");
    c.all_resident = a.has("--resident");
    Ok(c)
}

fn summary(r: &SimResult) -> String {
    let b = &r.breakdown;
    let f = &r.flash_mb;
    let s = &r.split;
    format!(
        "{} | {}: {:.2} tok/s ({:.2} ms/tok, {:.2} tok/pass, {} tok)\n  time/tok ms: dense {:.2} experts {:.2} attn/kv {:.2} state {:.2} lm_head {:.2} ovh {:.2} mtp {:.2} flash-stall {:.2}\n  experts: hit {:.1}% prefetch-hit {:.1}% late {:.1}% miss {:.1}% subst {:.1}% | engram hit {:.1}%\n  flash MB/tok: exp-demand {:.1} exp-prefetch {:.1} dense {:.1} kv {:.2} engram {:.2} embed {:.3} = {:.3} GB/tok, util {:.0}% | RAM read {:.2} GB/tok\n  RAM split GB: dense {:.2} experts {:.2} kv-hot {:.2} (of {:.2}) idx {:.3} state {:.3} engram {:.2} embed {:.2} mtp {:.3} runtime {:.2} = {:.2} / usable {:.2}  {}\n  prefill {:.0} tok/s",
        r.device, r.model, r.tok_s, r.ms_per_token, r.tokens_per_pass, r.tokens,
        b.dense_ms, b.experts_ram_ms, b.attn_kv_ms, b.state_ms, b.lm_head_ms, b.overhead_ms, b.mtp_draft_ms, b.flash_stall_ms,
        r.hit_rate * 100.0, r.prefetch_hit_rate * 100.0, r.late_prefetch_rate * 100.0, r.miss_rate * 100.0, r.substituted_rate * 100.0, r.engram_hit_rate * 100.0,
        f.expert_demand, f.expert_prefetch, f.dense_stream, f.kv_cold, f.engram, f.embed, r.flash_gb_per_token, r.flash_util * 100.0, r.ram_gb_per_token,
        s.dense_resident as f64 / GB, s.expert_cache as f64 / GB, s.kv_hot as f64 / GB, s.kv_total as f64 / GB, s.idx_keys as f64 / GB, s.state as f64 / GB,
        s.engram_cache as f64 / GB, s.embed_cache as f64 / GB, s.mtp_dense as f64 / GB, s.runtime as f64 / GB, s.total_resident as f64 / GB, s.usable as f64 / GB, s.note,
        r.prefill_tok_s
    )
}

fn main() -> Result<()> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let a = Args { v };
    let cmd = a.v.first().cloned().unwrap_or_default();
    let db = DeviceDb::load(&a.get("--devices").unwrap_or(format!("{}/data/devices.json", crate_dir())))?;
    let traces: Vec<String> = a.get("--trace").map(|s| s.split(',').map(String::from).collect()).unwrap_or_else(default_traces);
    match cmd.as_str() {
        "run" => {
            let dev = db.get(&a.get("--device").context("--device")?)?;
            let m = ModelSpec::qwen4_from_layout(&a.get("--layout").context("--layout")?)?;
            let tr = load_traces(&traces)?;
            let c = cfg_from(&a, &dev, &m)?;
            let r = sim::run(&dev, &m, Some(&tr), &c)?;
            if a.has("--json") {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                println!("{}", summary(&r));
            }
        }
        "calib" => {
            let tr = load_traces(&traces)?;
            println!("{}", calib_table(&db, &tr)?);
        }
        "report" => {
            let tr = load_traces(&traces)?;
            let md = report(&db, &tr, &traces)?;
            let out = a.get("--out").unwrap_or(format!("{}/data/report_tables.md", crate_dir()));
            std::fs::write(&out, &md)?;
            println!("wrote {out} ({} bytes)", md.len());
        }
        "emulate" => emulate(&a)?,
        "trace-stats" => {
            let tr = load_traces(&traces)?;
            println!("{} decode tokens, {} multi-token steps, layers {} experts {} k {}", tr.decode.len(), tr.multi.len(), tr.num_layers, tr.num_experts, tr.top_k);
        }
        _ => {
            println!("usage: mob-sim run|calib|report|trace-stats  (see src/bin/mob-sim.rs header)");
        }
    }
    Ok(())
}

fn grab(log: &str, key: &str) -> Option<f64> {
    let i = log.find(key)? + key.len();
    let rest = &log[i..];
    let num: String = rest.chars().skip_while(|c| *c == ' ').take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    num.parse().ok()
}

/// Constrained-emulation comparison: mob (MA's CPU engine) ran on this PC with a device's RAM budget, flash throttle
/// and thread count; compare its measured hit rate / flash traffic / tok/s with the simulator on the same trace.
fn emulate(a: &Args) -> Result<()> {
    let m = ModelSpec::qwen4_from_layout(&a.get("--layout").context("--layout")?)?;
    let tr = Trace::load(&a.get("--trace").context("--trace (mob-trace v1 of the constrained run)")?)?;
    let log = std::fs::read_to_string(a.get("--log").context("--log (stderr of the constrained run)")?)?;
    let base = std::fs::read_to_string(a.get("--baseline-log").context("--baseline-log (unconstrained run)")?)?;
    let bw: f64 = a.get("--flash-bw").context("--flash-bw")?.parse()?;
    let lat: f64 = a.get("--flash-lat").context("--flash-lat")?.parse()?;
    let ctx: usize = a.get("--ctx").unwrap_or("4096".into()).parse()?;
    let base_tps = base.find("decode:").and_then(|j| grab(&base[j..], "s = ")).context("baseline decode tok/s not found")?;
    let i = log.find("decode:").context("decode line")?;
    let run_tps = grab(&log[i..], "s = ").context("run tok/s")?;
    let run_dec_tok = grab(&log[i..], "decode:").unwrap_or(0.0);
    let hits = grab(&log, "hits=").unwrap_or(0.0);
    let misses = grab(&log, "misses=").unwrap_or(0.0);
    let budget_mb = log.find("resident=").and_then(|j| log[j..].find('/').and_then(|k| grab(&log[j + k..], "/"))).unwrap_or(0.0);
    let flash_mb = grab(&log, "flash: reads").and_then(|_| grab(&log, " bytes ")).unwrap_or(0.0);
    let mk = |eff: f64| -> Device {
        Device {
            name: "host-emulation".into(), ram_total_gb: 64.0, ram_usable_gb: 64.0, runtime_gb: 0.0, mem_bw_gbps: 55.0,
            flash: mob_sim::device::Flash { peak_gbps: bw, op_overhead_us: 0.0, qd1_lat_us: lat },
            decode_unit: "cpu".into(), prefill_unit: "cpu".into(), gpu: None, npu: None,
            cpu: Some(mob_sim::device::Unit { bw_eff: eff, layer_overhead_us: 0.0, moe_overhead_us: 0.0, tflops_eff: 1.0, attn_eff: 1.0 }),
            sustained_factor: 1.0, sustained_flash_factor: 1.0, ctx_target: ctx, sources: vec!["this PC (DDR5-4800 ~55 GB/s, SPEC.md §1)".into()],
        }
    };
    let warm = (tr.decode.len() / 5).min(300);
    let cfg0 = SimCfg { ctx, warmup: warm, all_resident: true, prefetch_acc: 0.0, ..Default::default() };
    // fit the host CPU efficiency on the unconstrained baseline (1 parameter, bisection)
    let (mut lo, mut hi) = (0.005, 2.0);
    for _ in 0..40 {
        let mid = (lo + hi) / 2.0;
        let r = sim::run(&mk(mid), &m, Some(&tr), &cfg0)?;
        if r.tok_s < base_tps { lo = mid } else { hi = mid }
    }
    let eff = (lo + hi) / 2.0;
    let cache_gb = a.get("--expert-cache-gb").map(|x| x.parse::<f64>()).transpose()?.unwrap_or(budget_mb / 1e3);
    println!("host CPU efficiency fitted on baseline ({base_tps:.2} tok/s): bw_eff {eff:.3} of 55 GB/s");
    println!("| quantity | mob (measured) | mob-sim (same trace) |
|---|---|---|");
    for acc in [0.0, 0.6] {
        let cfg = SimCfg { ctx, warmup: warm, expert_cache_gb: Some(cache_gb), prefetch_acc: acc, ..Default::default() };
        let r = sim::run(&mk(eff), &m, Some(&tr), &cfg)?;
        println!("| decode tok/s (sim prefetch acc {acc}) | {run_tps:.2} | {:.2} ({:+.0}%) |", r.tok_s, (r.tok_s / run_tps - 1.0) * 100.0);
        println!("| expert hit rate incl. prefetch hits (acc {acc}) | {:.3} | {:.3} |", hits / (hits + misses).max(1.0), r.hit_rate + r.prefetch_hit_rate);
        println!("| flash MB/token (acc {acc}) | {:.1} | {:.1} |", flash_mb / run_dec_tok.max(1.0), r.flash_gb_per_token * 1e3);
    }
    println!("expert cache {cache_gb:.2} GB, flash {bw} GB/s + {lat} us, trace {} decode tokens", tr.decode.len());
    Ok(())
}

pub fn calib_table(db: &DeviceDb, tr: &Trace) -> Result<String> {
    let pts = calib::run_all(db, tr)?;
    let mut s = String::new();
    writeln!(s, "| id | measurement | device | measured | simulated | error | role | source |")?;
    writeln!(s, "|---|---|---|---|---|---|---|---|")?;
    for p in &pts {
        let unit = if p.kind == "prefill" { "tok/s pp" } else { "tok/s" };
        writeln!(s, "| {} | {} | {} | {:.1} {unit} | {:.1} | {:+.0}% | {} | {} |", p.id, p.what, p.device, p.measured, p.predicted, (p.predicted / p.measured - 1.0) * 100.0, p.used_for, p.source)?;
    }
    Ok(s)
}

struct Scn {
    label: String,
    f: Box<dyn Fn(&mut SimCfg)>,
}
fn scn(label: &str, f: impl Fn(&mut SimCfg) + 'static) -> Scn {
    Scn { label: label.into(), f: Box::new(f) }
}

fn row(s: &mut String, label: &str, dev: &Device, m: &ModelSpec, tr: &Trace, base: &SimCfg, f: &dyn Fn(&mut SimCfg), target: f64) -> Result<SimResult> {
    let mut c = base.clone();
    f(&mut c);
    let r = sim::run(dev, m, Some(tr), &c)?;
    let mut cs = c.clone();
    cs.sustained = true;
    let rs = sim::run(dev, m, Some(tr), &cs)?;
    let b = &r.breakdown;
    writeln!(
        s,
        "| {label} | **{:.1}** | {:.1} | {:.0}% | {:.1}/{:.1}/{:.1}% | {:.3} | {:.2} | {:.1} / {:.1} / {:.1} / {:.1} / {:.1} / {:.1} | {:.2} / {:.2} | {:.0} |",
        r.tok_s, rs.tok_s, r.tok_s / target * 100.0,
        r.hit_rate * 100.0, r.prefetch_hit_rate * 100.0, r.substituted_rate * 100.0,
        r.flash_gb_per_token, r.tokens_per_pass,
        b.dense_ms + b.lm_head_ms, b.experts_ram_ms, b.attn_kv_ms + b.state_ms, b.mtp_draft_ms, b.overhead_ms, b.flash_stall_ms,
        r.split.total_resident as f64 / GB, r.split.usable as f64 / GB, r.prefill_tok_s
    )?;
    Ok(r)
}

const HDR: &str = "| scenario | tok/s burst | tok/s sustained | vs target | hit / prefetch-hit / substituted | flash GB/tok | tok/pass | ms/tok: dense+head / experts(RAM) / attn+KV+state / MTP draft / overhead / flash stall | RAM resident / usable GB | prefill tok/s |\n|---|---|---|---|---|---|---|---|---|---|";

fn report(db: &DeviceDb, tr: &Trace, traces: &[String]) -> Result<String> {
    let mut s = String::new();
    writeln!(s, "<!-- generated by `mob-sim report`; traces: {} decode tokens from {} -->\n", tr.decode.len(), traces.join(", "))?;
    writeln!(s, "## Calibration\n\n{}", calib_table(db, tr)?)?;
    let dir = format!("{}/data", crate_dir());
    let acc_meas = vec![0.75, 0.64, 0.62];
    for (devname, alt, layout, target, extra_layouts) in [
        ("s26u_12", "s26u_16", "layout_UD-IQ3_S.json", 40.0, vec!["layout_UD-Q6_K.json"]),
        ("mba_m5_16", "", "layout_UD-Q6_K.json", 60.0, vec!["layout_UD-IQ3_S.json"]),
    ] {
        let dev = db.get(devname)?;
        let m = ModelSpec::qwen4_from_layout(&format!("{dir}/{layout}"))?;
        writeln!(s, "\n## {} — {} {} (target {} tok/s; ctx target {})\n", dev.name, m.name, m.quant, target, dev.ctx_target)?;
        writeln!(s, "Per token from the GGUF header: dense+lm_head {:.2} GB, routed experts {:.3} GB ({:.2}–{:.2} MB each), all experts {:.2} GB.\n",
            m.dense_total() as f64 / GB, m.active_expert_bytes() as f64 / GB,
            *m.expert_bytes.iter().min().unwrap() as f64 / 1e6, *m.expert_bytes.iter().max().unwrap() as f64 / 1e6, m.experts_total() as f64 / GB)?;
        for ctx in [4096usize, 32768, dev.ctx_target] {
            writeln!(s, "\n### ctx {ctx}\n\n{HDR}")?;
            let base = SimCfg { ctx, accept: acc_meas.clone(), ..Default::default() };
            let pruned = (m.lm_head_bytes as f64 * 32768.0 / 248320.0) as u64;
            let mut scns = vec![
                scn("**exact** (no MTP, no substitution, LFU-decay, xlayer prefetch acc 0.6)", |_c| {}),
                scn("+ MTP k=1", |c| c.mtp_k = 1),
                scn("+ MTP k=2", |c| c.mtp_k = 2),
                scn("+ MTP k=3", |c| c.mtp_k = 3),
                scn("+ MTP k=1, pruned draft head (32K vocab)", move |c| {
                    c.mtp_k = 1;
                    c.draft_head_bytes = Some(pruned)
                }),
                scn("+ MTP k=1 + substitution", |c| {
                    c.mtp_k = 1;
                    c.substitute = true
                }),
                scn("+ MTP k=2, pruned draft head (32K vocab)", move |c| {
                    c.mtp_k = 2;
                    c.draft_head_bytes = Some(pruned)
                }),
                scn("+ miss substitution (quality: MA)", |c| c.substitute = true),
                scn("+ MTP k=2 + substitution", |c| {
                    c.mtp_k = 2;
                    c.substitute = true
                }),
                scn("+ q4 indexer keys", |c| c.idx_bytes = Some(0.53)),
                scn("+ bf16 DeltaNet state", |c| c.state_scale = 0.5),
                scn("+ KV int4", |c| c.kv_elem_bytes = 0.53),
                scn("+ KV f16 (worse)", |c| c.kv_elem_bytes = 2.0),
                scn("prefetch acc 0.8", |c| c.prefetch_acc = 0.8),
                scn("prefetch oracle (acc 1.0)", |c| c.prefetch_acc = 1.0),
                scn("no prefetch", |c| c.prefetch_acc = 0.0),
                scn("policy LRU", |c| c.policy = Policy::Lru),
                scn("policy static hot set", |c| c.policy = Policy::Static),
                scn("policy Belady (upper bound)", |c| c.policy = Policy::Belady),
                scn("GGUF layout unrepacked (3 reads/expert)", |c| c.reads_per_expert = 3),
                scn("all levers: MTP k=2 + pruned head + subst + q4 idx + bf16 state + oracle prefetch", move |c| {
                    c.mtp_k = 2;
                    c.draft_head_bytes = Some(pruned);
                    c.substitute = true;
                    c.idx_bytes = Some(0.53);
                    c.state_scale = 0.5;
                    c.prefetch_acc = 1.0
                }),
                scn("all levers, k=1: MTP k=1 + pruned head + subst + q4 idx + bf16 state + oracle prefetch", move |c| {
                    c.mtp_k = 1;
                    c.draft_head_bytes = Some(pruned);
                    c.substitute = true;
                    c.idx_bytes = Some(0.53);
                    c.state_scale = 0.5;
                    c.prefetch_acc = 1.0
                }),
                scn("ceiling: all weights resident (ignores RAM), no MTP", |c| c.all_resident = true),
                scn("ceiling: all resident + MTP k=2 + pruned head", move |c| {
                    c.all_resident = true;
                    c.mtp_k = 2;
                    c.draft_head_bytes = Some(pruned)
                }),
            ];
            if devname == "mba_m5_16" {
                scns.push(scn("RAM: wired limit raised to 12.5 GB (sysctl)", |c| c.ram_usable_gb = Some(12.5)));
            }
            if devname.starts_with("s26u") {
                scns.push(scn("decode on CPU (KleidiAI/QMX path)", |c| c.unit = Some("cpu".into())));
                scns.push(scn("decode on GPU (OpenCL)", |c| c.unit = Some("gpu".into())));
            }
            for sc in &scns {
                row(&mut s, &sc.label, &dev, &m, tr, &base, sc.f.as_ref(), target)?;
            }
            if !alt.is_empty() {
                let d2 = db.get(alt)?;
                row(&mut s, &format!("**{alt} SKU** exact"), &d2, &m, tr, &base, &|_c| {}, target)?;
                row(&mut s, &format!("{alt} SKU + MTP k=2 + pruned head"), &d2, &m, tr, &base, &move |c: &mut SimCfg| {
                    c.mtp_k = 2;
                    c.draft_head_bytes = Some(pruned)
                }, target)?;
                row(&mut s, &format!("{alt} SKU + all levers"), &d2, &m, tr, &base, &move |c: &mut SimCfg| {
                    c.mtp_k = 2;
                    c.draft_head_bytes = Some(pruned);
                    c.substitute = true;
                    c.idx_bytes = Some(0.53);
                    c.state_scale = 0.5;
                    c.prefetch_acc = 1.0
                }, target)?;
            }
        }
        // RAM sweep at target ctx
        writeln!(s, "\n### RAM budget sweep (ctx {}, exact and MTP k=2)\n\n| usable RAM GB | expert cache GB | dense streamed GB/tok | exact tok/s | hit % | MTP k=2 tok/s |\n|---|---|---|---|---|---|", dev.ctx_target)?;
        let rams: Vec<f64> = if devname.starts_with("s26u") { vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 11.0, 13.0] } else { vec![8.0, 9.0, 10.7, 12.0, 12.5, 14.0] };
        for ram in rams {
            let c = SimCfg { ctx: dev.ctx_target, accept: acc_meas.clone(), ram_usable_gb: Some(ram), ..Default::default() };
            let r = sim::run(&dev, &m, Some(tr), &c)?;
            let r2 = sim::run(&dev, &m, Some(tr), &SimCfg { mtp_k: 2, ..c.clone() })?;
            writeln!(s, "| {ram:.1} | {:.2} | {:.2} | {:.1} | {:.1} | {:.1} |", r.split.expert_cache as f64 / GB, r.split.dense_streamed_per_token as f64 / GB, r.tok_s, r.hit_rate * 100.0, r2.tok_s)?;
        }
        // RAM split detail at target ctx
        let c = SimCfg { ctx: dev.ctx_target, accept: acc_meas.clone(), mtp_k: 2, ..Default::default() };
        let r = sim::run(&dev, &m, Some(tr), &c)?;
        let sp = &r.split;
        writeln!(s, "\n### Resident RAM split (ctx {}, MTP k=2)\n\n| category (MemCat) | GB | flash traffic MB/token |\n|---|---|---|", dev.ctx_target)?;
        let f = &r.flash_mb;
        for (n, g, fl) in [
            ("Dense (layers + lm_head, resident)", sp.dense_resident, f.dense_stream),
            ("Experts (RAM cache)", sp.expert_cache, f.expert_demand + f.expert_prefetch),
            ("Kv: hot window", sp.kv_hot, f.kv_cold),
            ("Kv: indexer keys (all ctx)", sp.idx_keys, 0.0),
            ("State (DeltaNet + conv, + MTP rollback snapshot)", sp.state, 0.0),
            ("Engram row cache", sp.engram_cache, f.engram),
            ("Embed row cache", sp.embed_cache, f.embed),
            ("MTP dense", sp.mtp_dense, 0.0),
            ("Work / runtime", sp.runtime, 0.0),
        ] {
            writeln!(s, "| {n} | {:.3} | {:.2} |", g as f64 / GB, fl)?;
        }
        writeln!(s, "| **total resident** | **{:.2}** (usable {:.2}) | **{:.1}** |", sp.total_resident as f64 / GB, sp.usable as f64 / GB, r.flash_gb_per_token * 1e3)?;
        writeln!(s, "\nKV total at ctx {} = {:.2} GB (lives on flash beyond the hot window).", dev.ctx_target, sp.kv_total as f64 / GB)?;
        // extra quants (clearly labelled)
        for el in extra_layouts {
            let m2 = ModelSpec::qwen4_from_layout(&format!("{dir}/{el}"))?;
            writeln!(s, "\n### ADDITIONAL (not the specified quant): {} on {}\n\n{HDR}", m2.quant, dev.name)?;
            let base = SimCfg { ctx: dev.ctx_target, accept: acc_meas.clone(), ..Default::default() };
            row(&mut s, &format!("{} exact", m2.quant), &dev, &m2, tr, &base, &|_c| {}, target)?;
            row(&mut s, &format!("{} + MTP k=2", m2.quant), &dev, &m2, tr, &base, &|c: &mut SimCfg| c.mtp_k = 2, target)?;
        }
    }
    Ok(s)
}
