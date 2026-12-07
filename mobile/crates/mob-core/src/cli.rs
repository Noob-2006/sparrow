//! `mob` CLI, as a library so other crates can build a `mob` binary with their backends:
//! `crate::cli::run(std::env::args().skip(1).collect(), &my_factory)`.
//! The factory maps `--backend NAME` to a `Box<dyn Backend>`; `None` = unknown name. Built in:
//! `cpu` (direct CPU path, default) and `cpu-trait` (CpuBackend through the Backend trait, for validation).
//!
//! mob -m MODEL.gguf [-p TEXT | --chat TEXT | --prompt-ids 1,2,3] [-n N] [--threads N] [--ctx N]
//!     [--ram-budget GB | --profile s26u|mba] [--flash-bw GBps] [--flash-lat US] [--kv-dtype f32|f16|bf16|fp8|int8|int4]
//!     [--mtp] [--trace FILE] [--miss-policy exact|substitute|drop] [--dump-logits FILE] [--score IDS_FILE]
use crate::backend::Backend;
use crate::flash::Throttle;
use crate::generate::{generate, GenOpts};
use crate::kv::{kv_bytes_per_token, KvDtype};
use crate::model::{MissPolicy, Model, ModelOptions};
use crate::profile::DeviceProfile;
use crate::tokenizer::Tokenizer;
use crate::trace::Trace;
use std::io::Write;
use std::sync::Arc;

struct Args(Vec<String>);
impl Args {
    fn val(&self, k: &str) -> Option<String> {
        self.0.iter().position(|a| a == k).and_then(|i| self.0.get(i + 1).cloned())
    }
    fn flag(&self, k: &str) -> bool {
        self.0.iter().any(|a| a == k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str) -> Option<T> {
        self.val(k).and_then(|v| v.parse().ok())
    }
}

const USAGE: &str = "usage: mob -m MODEL-00001-of-0000N.gguf [-p TEXT | --chat TEXT | --prompt-ids a,b,c] [-n MAX_NEW]
  --threads N          CPU threads (default: all)
  --ctx N              context size to provision (KV accounting; default 8192)
  --ram-budget GB      total RAM budget of the engine (dense + experts + KV + engram + work); enables flash streaming of experts
  --profile NAME       s26u | mba | host: sets ram budget, flash bw/lat, threads from the device profile
  --flash-bw GBPS      emulated flash bandwidth (GB/s) for expert / engram / KV reads
  --flash-lat US       emulated flash latency per request (microseconds)
  --kv-dtype T         f32 | f16 | bf16 | fp8 | int8 | int4 (default fp8: e4m3 + one scale per head vector)
  --kv-ram-mb MB       RAM for KV blocks (rest spills to --kv-spill FILE)
  --kv-spill FILE      cold-KV flash file (default: none = all KV in RAM)
  --mtp                MTP speculative decoding (exact greedy)
  --mtp-k K            chained MTP drafts per step (default 1; implies --mtp); reports per-depth acceptance
  --draft-vocab N      MTP drafts use a pruned lm_head = first N vocab rows (verification keeps the full head)
  --no-prefetch        disable router/MTP-driven expert prefetch
  --io-threads N       expert prefetch IO workers (default 4)
  --miss-policy P      exact (default) | substitute | drop   (quality cost reported by --compare-policy)
  --compare-policy N   teacher-forced N-token comparison of --miss-policy against exact (KL, top-1)
  --trace FILE         write a mob-trace v1 file (routing, engram, cache, KV, MTP)
  -f FILE              read the prompt text from FILE (UTF-8)
  --dump-logits FILE   write f32 logits of every generated step (rows of vocab)
  --score FILE         teacher-force the token ids in FILE (comma/space separated): per-position argmax + logits dump
  --effort E           chat reasoning effort (off|low|high|xhigh; default off)
  --backend NAME       cpu (default) | cpu-trait | names provided by the embedding crate (opencl, qnn, hetero, metal...)
  --dump-mtp FILE      with --score: teacher-forced MTP logits (pairs h_t, tok_t+1)
  --exact-acts         exact CPU reference: f32 activations x dequantized weights, f64 accumulation (= MOB_EXACT_ACTS=1)
  --raw                with -p: do not apply the chat template (default for -p)";

/// Context handed to a backend factory.
pub struct BackendCtx {
    pub threads: usize,
    pub model_path: String,
}
pub type BackendFactory = dyn Fn(&str, &BackendCtx) -> Option<crate::Result<Box<dyn Backend>>>;

/// Built-in factory: `cpu-trait` only (`cpu` = no backend object = direct path).
pub fn builtin_factory(name: &str, ctx: &BackendCtx) -> Option<crate::Result<Box<dyn Backend>>> {
    match name {
        "cpu-trait" => Some(Ok(Box::new(crate::cpu::CpuBackend::new(ctx.threads)))),
        _ => None,
    }
}

pub fn run(args: Vec<String>, factory: &BackendFactory) {
    let a = Args(args);
    if a.flag("--exact-acts") {
        unsafe { std::env::set_var("MOB_EXACT_ACTS", "1") };
    }
    if a.flag("-h") || a.flag("--help") || a.val("-m").is_none() {
        eprintln!("{USAGE}");
        std::process::exit(if a.val("-m").is_none() { 2 } else { 0 });
    }
    let model_path = a.val("-m").unwrap();
    let mut prof: Option<DeviceProfile> = a.val("--profile").map(|p| DeviceProfile::by_name(&p).expect("unknown profile"));
    let threads = a.num::<usize>("--threads").or(prof.as_ref().map(|p| p.cpu_threads)).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8));
    let ram_budget: Option<u64> = a.num::<f64>("--ram-budget").map(|g| (g * 1e9) as u64).or(prof.as_ref().filter(|p| p.ram_budget != u64::MAX).map(|p| p.ram_budget));
    let bw = a.num::<f64>("--flash-bw").or(prof.as_ref().map(|p| p.flash_read_gbps)).unwrap_or(0.0);
    let lat = a.num::<f64>("--flash-lat").or(prof.as_ref().map(|p| p.flash_iops_lat_us)).unwrap_or(0.0);
    let ctx = a.num::<usize>("--ctx").or(prof.as_ref().map(|p| p.ctx_target)).unwrap_or(8192);
    let kv_dtype = a.val("--kv-dtype").map(|s| KvDtype::parse(&s).expect("bad --kv-dtype")).unwrap_or(KvDtype::F8);
    let policy = match a.val("--miss-policy").as_deref() {
        None | Some("exact") => MissPolicy::Exact,
        Some("substitute") | Some("sub") => MissPolicy::Substitute,
        Some("drop") => MissPolicy::DropLow,
        Some(x) => panic!("bad --miss-policy {x}"),
    };
    if let Some(p) = prof.as_mut() {
        p.cpu_threads = threads;
    }

    // ---- open header first to size the budget ----
    let hdr = mob_gguf::GgufModel::open(&model_path).expect("open gguf");
    let cfg = crate::config::Config::from_gguf(&hdr).expect("config");
    let quant = std::path::Path::new(&model_path).parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut dense = 0u64;
    for t in &hdr.tensors {
        if !(t.name.contains("_exps.") || t.name == "token_embd.weight" || t.name.starts_with("per_layer_token_embd")) {
            dense += t.nbytes;
        }
    }
    let n_attn = cfg.attn_layers().len();
    let kv_tok = kv_bytes_per_token(kv_dtype, n_attn, cfg.n_kv, cfg.head_dim);
    let kv_full = (kv_tok * ctx) as u64;
    let engram_cache: u64 = a.num::<f64>("--engram-cache-mb").map(|m| (m * 1e6) as u64).unwrap_or(64_000_000);
    let work: u64 = 400_000_000; // activations, state (~70 MB DeltaNet), staging
    let mut kv_ram = kv_full;
    let mut kv_spill = a.val("--kv-spill").map(std::path::PathBuf::from);
    let expert_budget = ram_budget.map(|b| {
        let kv_cap: u64 = a.num::<f64>("--kv-ram-mb").map(|m| (m * 1e6) as u64).unwrap_or_else(|| (b / 8).min(kv_full));
        kv_ram = kv_cap.min(kv_full);
        if kv_ram < kv_full && kv_spill.is_none() {
            kv_spill = Some(std::env::temp_dir().join(format!("mob-kv-{}.bin", std::process::id())));
        }
        let fixed = dense + engram_cache + kv_ram + work;
        if fixed >= b {
            eprintln!("error: RAM budget {:.2} GB is below the resident minimum {:.2} GB (dense {:.2} + KV {:.2} + engram {:.2} + work {:.2}); dense streaming is not implemented", b as f64 / 1e9, fixed as f64 / 1e9, dense as f64 / 1e9, kv_ram as f64 / 1e9, engram_cache as f64 / 1e9, work as f64 / 1e9);
            std::process::exit(3);
        }
        b - fixed
    });
    let blk_bytes = 2 * cfg.n_kv * kv_dtype.vec_bytes(cfg.head_dim) * crate::kv::BLOCK;
    let kv_ram_blocks = if kv_ram >= kv_full { usize::MAX } else { ((kv_ram as usize) / n_attn / blk_bytes).max(40) };
    drop(hdr);

    let trace = a.val("--trace").map(|p| {
        let h = vec![
            ("model".to_string(), model_path.clone()),
            ("quant".into(), quant.clone()),
            ("ctx".into(), ctx.to_string()),
            ("threads".into(), threads.to_string()),
            ("ram_budget".into(), ram_budget.map(|b| b.to_string()).unwrap_or("none".into())),
            ("expert_budget".into(), expert_budget.map(|b| b.to_string()).unwrap_or("mmap".into())),
            ("flash_bw_gbps".into(), bw.to_string()),
            ("flash_lat_us".into(), lat.to_string()),
            ("kv_dtype".into(), format!("{kv_dtype:?}")),
            ("mtp".into(), (a.flag("--mtp") || a.val("--mtp-k").is_some()).to_string()),
            ("mtp_k".into(), a.val("--mtp-k").unwrap_or(if a.flag("--mtp") { "1".into() } else { "0".into() })),
            ("n_layer".into(), cfg.n_layer.to_string()),
            ("n_expert".into(), cfg.n_expert.to_string()),
            ("profile".into(), prof.as_ref().map(|p| p.name.clone()).unwrap_or("none".into())),
        ];
        Arc::new(Trace::create(std::path::Path::new(&p), &h).expect("trace file"))
    });
    let constrained = ram_budget.is_some();
    let opts = ModelOptions {
        threads,
        kv_dtype,
        ctx,
        expert_budget,
        engram_cache_bytes: engram_cache,
        engram_mmap: !constrained,
        kv_ram_blocks,
        kv_hot_window: 4096,
        kv_spill_path: if constrained { kv_spill } else { None },
        throttle: Throttle { bw_bytes_per_s: bw * 1e9, lat_s: lat * 1e-6 },
        io_threads: a.num("--io-threads").unwrap_or(4),
        prefetch: !a.flag("--no-prefetch"),
        prefetch_extra: a.num("--prefetch-extra").unwrap_or(0),
        prefetch_depth: a.num("--prefetch-depth").unwrap_or(1),
        measure_prefetch: a.flag("--measure-prefetch"),
        prefetch_min_p: a.num("--prefetch-min-p").unwrap_or(0.05),
        mtp_resident: a.flag("--mtp-resident"),
        resident: a.flag("--resident"),
        miss_policy: policy,
        drop_thresh: a.num("--drop-thresh").unwrap_or(0.1),
        trace: trace.clone(),
    };
    eprintln!(
        "mob: {} | arch {} | {} layers + {} MTP | threads {} | isa {:?} | ctx {} | KV {:?} {:.1} KB/tok ({:.2} GB at ctx, RAM {:.2} GB) | dense {:.2} GB | expert budget {} | flash {} GB/s {} us",
        model_path,
        cfg.arch,
        cfg.n_layer,
        cfg.n_nextn,
        threads,
        mob_gguf::quants::best_isa(),
        ctx,
        kv_dtype,
        kv_tok as f64 / 1e3,
        kv_full as f64 / 1e9,
        kv_ram as f64 / 1e9,
        dense as f64 / 1e9,
        expert_budget.map(|b| format!("{:.2} GB", b as f64 / 1e9)).unwrap_or("mmap (unlimited)".into()),
        bw,
        lat
    );
    let t_load = std::time::Instant::now();
    let model = Model::load(std::path::Path::new(&model_path), opts).unwrap_or_else(|e| {
        eprintln!("load failed: {e}");
        std::process::exit(1)
    });
    eprintln!("loaded in {:.2}s", t_load.elapsed().as_secs_f64());
    let mut model = model;
    if let Some(b) = a.val("--backend").filter(|b| b != "cpu") {
        let ctx = BackendCtx { threads, model_path: model_path.clone() };
        let be = factory(&b, &ctx).or_else(|| builtin_factory(&b, &ctx)).unwrap_or_else(|| {
            eprintln!("unknown --backend {b} (this binary knows: cpu, cpu-trait)");
            std::process::exit(2)
        });
        match be {
            Ok(be) => model.set_backend(be),
            Err(e) => {
                eprintln!("backend {b} init failed: {e}");
                std::process::exit(1)
            }
        }
        eprintln!("backend: {}", model.backend_name());
        if model.opts.resident {
            let miss = model.resident_missing();
            if miss.is_empty() && model.resident_active() {
                eprintln!("resident forward: on (activations stay in backend buffers)");
            } else {
                eprintln!("resident forward: OFF, using the host path (backend lacks {miss:?}, or --mtp-resident / a miss policy is set)");
            }
        }
    }
    if let Some(n) = a.num::<usize>("--draft-vocab") {
        model.set_draft_vocab(n);
        eprintln!("MTP draft head: first {n} vocab rows ({:.1} MB instead of {:.1} MB)", model.draft_out.as_ref().map(|w| w.nbytes()).unwrap_or(0) as f64 / 1e6, model.output.nbytes() as f64 / 1e6);
    }
    let model = model;
    let tok = Tokenizer::from_gguf(&model.gguf);

    let parse_ids = |s: &str| -> Vec<u32> { s.split(|c: char| c == ',' || c.is_whitespace()).filter(|x| !x.is_empty()).map(|x| x.parse().expect("bad id")).collect() };

    // ---- long-context teacher-forced scoring: chunked forwards, only selected rows kept ----
    //   --score-text FILE (or --score IDS) --score-chunk N --dump-rows A:B[,C:D] --dump-logits OUT [--score-max N]
    if let Some(rows) = a.val("--dump-rows") {
        let ids: Vec<u32> = if let Some(f) = a.val("--score-text") {
            let s = std::fs::read_to_string(&f).expect("score text");
            tok.as_ref().expect("tokenizer").encode(s.trim_start_matches('\u{feff}'), true)
        } else {
            parse_ids(&std::fs::read_to_string(a.val("--score").expect("--dump-rows needs --score or --score-text")).expect("score file"))
        };
        let ids = &ids[..ids.len().min(a.num("--score-max").unwrap_or(usize::MAX))];
        let ranges: Vec<(usize, usize)> = rows
            .split(',')
            .map(|r| {
                let (x, y) = r.split_once(':').expect("--dump-rows A:B");
                (x.parse().unwrap(), y.parse::<usize>().unwrap().min(ids.len()))
            })
            .collect();
        let chunk = a.num("--score-chunk").unwrap_or(256usize);
        let v = model.cfg.vocab;
        let mut st = model.new_state();
        let mut w = a.val("--dump-logits").map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
        let (mut nll, mut nrows) = (0.0f64, 0usize);
        let t0 = std::time::Instant::now();
        for (ci, ch) in ids.chunks(chunk).enumerate() {
            let p0 = ci * chunk;
            let want = ranges.iter().any(|&(x, y)| x < p0 + ch.len() && y > p0);
            let o = model.forward(&mut st, ch, want, false);
            if want {
                for i in 0..ch.len() {
                    let p = p0 + i;
                    if !ranges.iter().any(|&(x, y)| p >= x && p < y) {
                        continue;
                    }
                    let lg = &o.logits[i * v..(i + 1) * v];
                    if let Some(w) = w.as_mut() {
                        for x in lg {
                            w.write_all(&x.to_le_bytes()).unwrap();
                        }
                    }
                    if p + 1 < ids.len() {
                        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let lse = mx as f64 + lg.iter().map(|&x| ((x - mx) as f64).exp()).sum::<f64>().ln();
                        nll += lse - lg[ids[p + 1] as usize] as f64;
                        nrows += 1;
                    }
                }
            }
        }
        println!("scored {} tokens in {:.1}s | dumped-row NLL {:.4} over {} rows (ppl {:.3})", ids.len(), t0.elapsed().as_secs_f64(), nll / nrows.max(1) as f64, nrows, (nll / nrows.max(1) as f64).exp());
        eprintln!("{}", model.mem_report());
        return;
    }

    // ---- teacher-forced scoring (parity) ----
    if let Some(f) = a.val("--score") {
        let ids = parse_ids(&std::fs::read_to_string(&f).expect("score file"));
        let mut st = model.new_state();
        let o = model.forward(&mut st, &ids, true, false);
        let v = model.cfg.vocab;
        let am: Vec<u32> = (0..ids.len()).map(|i| Model::argmax(&o.logits[i * v..(i + 1) * v])).collect();
        println!("argmax {}", am.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        if let Some(p) = a.val("--dump-logits") {
            let mut w = std::io::BufWriter::new(std::fs::File::create(p).unwrap());
            for x in &o.logits {
                w.write_all(&x.to_le_bytes()).unwrap();
            }
        }
        if let (Some(p), true) = (a.val("--dump-mtp"), model.mtp.is_some()) {
            let sh = model.cfg.hc * model.cfg.hidden;
            let n = ids.len() - 1;
            let ml = model.mtp_score(&mut st, &o.hidden[..n * sh], &ids[1..], 0);
            let mut w = std::io::BufWriter::new(std::fs::File::create(&p).unwrap());
            for x in &ml {
                w.write_all(&x.to_le_bytes()).unwrap();
            }
            // chained drafts (2 steps) after the last pair, as in the PC engine's golden `mtp_chain_logits`
            let (mut lg, xs) = model.mtp_forward(&mut st, &o.hidden[..n * sh], &ids[1..], 0);
            let mut h = xs[(n - 1) * sh..].to_vec();
            let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{p}.chain")).unwrap());
            let mut toks = Vec::new();
            for j in 1..=2 {
                let d = Model::argmax(&lg);
                toks.push(d);
                let (l, x) = model.mtp_forward(&mut st, &h, &[d], n - 1 + j);
                for v in &l {
                    w.write_all(&v.to_le_bytes()).unwrap();
                }
                lg = l;
                h = x;
            }
            println!("mtp chain tokens {toks:?}");
        }
        eprintln!("{}", model.mem_report());
        return;
    }

    let prompt: Vec<u32> = if let Some(s) = a.val("--prompt-ids") {
        parse_ids(&s)
    } else if let Some(s) = a.val("--chat") {
        let effort = a.val("--effort").unwrap_or("off".into());
        tok.as_ref().expect("tokenizer").encode(&Tokenizer::chat_prompt(&s, &effort), true)
    } else if let Some(s) = a.val("-p") {
        tok.as_ref().expect("tokenizer").encode(&s, true)
    } else if let Some(f) = a.val("-f") {
        let s = std::fs::read_to_string(&f).unwrap_or_else(|e| panic!("-f {f}: {e}"));
        tok.as_ref().expect("tokenizer").encode(s.trim_start_matches('\u{feff}'), true)
    } else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    eprintln!("prompt: {} tokens: {:?}", prompt.len(), &prompt[..prompt.len().min(64)]);
    let max_new = a.num("-n").unwrap_or(64usize);

    // ---- miss-policy quality comparison (teacher-forced) ----
    if let Some(n) = a.num::<usize>("--compare-policy") {
        compare_policy(&model, &prompt, n, policy);
        return;
    }

    let mut dump = a.val("--dump-logits").map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    let mut st = model.new_state();
    let gopts = GenOpts { max_new, spec: a.flag("--mtp") || a.val("--mtp-k").is_some(), k: if a.val("--mtp-k").as_deref() == Some("auto") { a.num("--mtp-k-max").unwrap_or(3) } else { a.num("--mtp-k").unwrap_or(1) }, adaptive: a.val("--mtp-k").as_deref() == Some("auto"), prefill_chunk: a.num("--prefill-chunk").unwrap_or(64), stop: vec![model.cfg.eos, model.cfg.ple_eos] };
    if dump.is_some() && gopts.spec {
        eprintln!("note: --dump-logits is ignored with --mtp");
    }
    let mut printed = String::new();
    let (out, gs) = if dump.is_some() && !gopts.spec {
        // plain greedy with logits dump
        let t0 = std::time::Instant::now();
        let mut logits = crate::generate::prefill(&model, &mut st, &prompt, gopts.prefill_chunk, false).0;
        let pre = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut out = Vec::new();
        loop {
            let w = dump.as_mut().unwrap();
            for x in &logits {
                w.write_all(&x.to_le_bytes()).unwrap();
            }
            let n = Model::argmax(&logits);
            out.push(n);
            if out.len() >= max_new || gopts.stop.contains(&n) {
                break;
            }
            logits = model.forward(&mut st, &[n], false, false).logits;
        }
        let gs = crate::generate::GenStats { prompt_tokens: prompt.len(), gen_tokens: out.len(), prefill_s: pre, decode_s: t1.elapsed().as_secs_f64(), ..Default::default() };
        (out, gs)
    } else {
        generate(&model, &mut st, &prompt, &gopts, |t| {
            if let Some(tk) = &tok {
                let s = tk.decode(&[t]);
                printed += &s;
                print!("{s}");
                let _ = std::io::stdout().flush();
            }
        })
    };
    println!();
    println!("ids: {}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    let rs = model.stats.lock().clone();
    eprintln!(
        "prefill: {} tok in {:.2}s = {:.2} tok/s | decode: {} tok in {:.2}s = {:.2} tok/s | forwards {}",
        gs.prompt_tokens,
        gs.prefill_s,
        gs.prefill_tps(),
        gs.gen_tokens,
        gs.decode_s,
        gs.decode_tps(),
        gs.forwards
    );
    if gs.drafted > 0 {
        let depth: Vec<String> = (0..gs.depth_accept.len())
            .map(|i| {
                // cond: accepted at depth i given depth i-1 accepted AND depth i drafted (= reached)
                let reached = if i == 0 { gs.depth_drafted[0] } else { gs.depth_accept[i - 1].min(gs.depth_drafted[i]) };
                format!("d{}={:.1}% (cond {:.1}%)", i + 1, 100.0 * gs.depth_accept[i] as f64 / gs.depth_drafted[i].max(1) as f64, 100.0 * gs.depth_accept[i] as f64 / reached.max(1) as f64)
            })
            .collect();
        eprintln!(
            "mtp k={}{}: steps {} drafted {} accepted {} ({:.1}%) | per depth: {} | tokens/verify-forward {:.2}",
            gs.depth_accept.len(),
            if gopts.adaptive { format!(" (adaptive, steps per k {:?})", &gs.k_hist[1..]) } else { String::new() },
            gs.steps,
            gs.drafted,
            gs.accepted,
            100.0 * gs.accepted as f64 / gs.drafted as f64,
            depth.join(" "),
            (gs.gen_tokens - 1) as f64 / gs.steps.max(1) as f64
        );
    }
    eprintln!(
        "time: attn {:.2}s deltanet {:.2}s moe {:.2}s hc {:.2}s head {:.2}s ple {:.2}s | substitutions {} drops {}",
        rs.t_attn, rs.t_dn, rs.t_moe, rs.t_hc, rs.t_head, rs.t_ple, rs.substitutions, rs.drops
    );
    if rs.bk_matvec + rs.bk_moe + rs.bk_fallback > 0 {
        eprintln!(
            "backend {}{}: matvec {} moe {} cpu-fallbacks {} syncs {} ({:.0} per forward) | backend-owned weights {:.2} GB (mmap pages released, counted once in Dense)",
            model.backend_name(),
            if model.resident_active() { " [resident]" } else { "" },
            rs.bk_matvec,
            rs.bk_moe,
            rs.bk_fallback,
            rs.bk_syncs,
            rs.bk_syncs as f64 / gs.forwards.max(1) as f64,
            rs.owned_bytes as f64 / 1e9
        );
    }
    eprintln!("{}", model.store.summary());
    if model.opts.measure_prefetch || (model.opts.prefetch && !model.store.is_mmap()) {
        eprintln!("prefetch accuracy: {}", model.pred.lock().report(model.cfg.n_used));
    }
    if !model.store.is_mmap() {
        let ntok = gs.gen_tokens.max(1) as f64;
        use std::sync::atomic::Ordering::Relaxed;
        let fb = model.flash.stats.bytes.load(Relaxed);
        let (h, m) = (model.store.stats.hits.load(Relaxed) - gs.prefill_hits, model.store.stats.misses.load(Relaxed) - gs.prefill_misses);
        eprintln!("{} | flash per generated token {:.3} GB (incl. prefill + cold-cache fill)", model.store.prefetch_summary(), fb as f64 / 1e9 / ntok);
        eprintln!(
            "decode only (after prefill): flash {:.1} MB per token ({:.2} GB total, prefill {:.2} GB) | expert hit rate {:.3} ({} hits, {} misses)",
            (fb - gs.prefill_flash_bytes) as f64 / 1e6 / (ntok - 1.0).max(1.0),
            (fb - gs.prefill_flash_bytes) as f64 / 1e9,
            gs.prefill_flash_bytes as f64 / 1e9,
            h as f64 / (h + m).max(1) as f64,
            h,
            m
        );
    }
    eprintln!(
        "decode: unique routed experts per emitted token {:.1} (Σ over {} MoE layers incl. MTP; plain decode = {}x{}) | verify cuts {} (drafts dropped {})",
        gs.decode_uniq as f64 / gs.gen_tokens.saturating_sub(1).max(1) as f64,
        model.cfg.n_layer + model.mtp.is_some() as usize,
        model.cfg.n_layer,
        model.cfg.n_used,
        rs.trunc_batches,
        rs.trunc_dropped
    );
    if rs.moe_layer_calls > 0 {
        eprintln!(
            "moe layers with zero misses: {} of {} ({:.1}%, all forwards incl. prefill; bounds device-side routing)",
            rs.moe_layer_zero_miss,
            rs.moe_layer_calls,
            100.0 * rs.moe_layer_zero_miss as f64 / rs.moe_layer_calls as f64
        );
    }
    if let Some(e) = &model.engram {
        eprintln!("{}", e.summary());
    }
    let fs = &model.flash.stats;
    eprintln!(
        "flash: reads {} bytes {:.1} MB wait {:.2}s",
        fs.reads.load(std::sync::atomic::Ordering::Relaxed),
        fs.bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
        fs.wait_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9
    );
    eprintln!("memory: {}", model.mem_report());
    if let Some(tr) = &trace {
        tr.line(&format!(
            "S end {} decode_tps={:.3} prefill_tps={:.3} drafted={} accepted={} peak_engine_bytes={} rss_peak={}",
            tr.us(),
            gs.decode_tps(),
            gs.prefill_tps(),
            gs.drafted,
            gs.accepted,
            model.mem.total_peak(),
            crate::mem::process_rss().1
        ));
        tr.flush();
    }
    model.store.shutdown();
}

pub fn compare_policy(model: &Model, prompt: &[u32], n: usize, policy: MissPolicy) {
    use crate::cpu::softmax_inplace;
    // reference: exact greedy continuation; then teacher-force the same tokens with the policy on
    *model.policy.lock() = MissPolicy::Exact;
    let mut st = model.new_state();
    let t0 = std::time::Instant::now();
    let mut lg = crate::generate::prefill(model, &mut st, prompt, 64, false).0;
    let mut toks = Vec::new();
    let mut ref_logits = Vec::new();
    let t1 = std::time::Instant::now();
    for _ in 0..n {
        let t = Model::argmax(&lg);
        ref_logits.push(lg.clone());
        toks.push(t);
        lg = model.forward(&mut st, &[t], false, false).logits;
    }
    let exact_tps = n as f64 / t1.elapsed().as_secs_f64();
    let _ = t0;
    *model.policy.lock() = policy;
    model.store.clear(); // policy pass starts from a cold cache, like the exact pass did
    let s0 = model.stats.lock().clone();
    let mut st = model.new_state();
    let mut lg = crate::generate::prefill(model, &mut st, prompt, 64, false).0;
    let mut kl = 0.0f64;
    let mut agree = 0;
    let t2 = std::time::Instant::now();
    for i in 0..n {
        let mut p = ref_logits[i].clone();
        let mut q = lg.clone();
        if Model::argmax(&p) == Model::argmax(&q) {
            agree += 1;
        }
        softmax_inplace(&mut p);
        softmax_inplace(&mut q);
        kl += p.iter().zip(&q).map(|(a, b)| if *a > 0.0 { *a as f64 * ((*a as f64).ln() - (b.max(1e-30) as f64).ln()) } else { 0.0 }).sum::<f64>();
        lg = model.forward(&mut st, &[toks[i]], false, false).logits;
    }
    let pol_tps = n as f64 / t2.elapsed().as_secs_f64();
    let s1 = model.stats.lock().clone();
    println!(
        "policy {:?}: top1 agreement {}/{} = {:.3}, mean KL(exact||policy) = {:.5} nats, substitutions {} drops {} | exact {:.2} tok/s vs policy {:.2} tok/s (teacher-forced)",
        policy,
        agree,
        n,
        agree as f64 / n as f64,
        kl / n as f64,
        s1.substitutions - s0.substitutions,
        s1.drops - s0.drops,
        exact_tps,
        pol_tps
    );
    eprintln!("{}", model.store.summary());
}
