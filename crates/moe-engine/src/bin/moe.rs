//! moe: the integrated engine CLI.
//!
//!   moe [engine flags] [run flags] PROMPT...          prompt -> streamed text (greedy unless --temperature)
//!   moe serve [engine flags] -- [moe-serve flags]     OpenAI-compatible server (M6) on the full engine
//!   moe compare A B                                   compare two --dump outputs (logits / tokens)
//!
//! engine flags: --model DIR --attn dense|sparse --moe naive|hybrid --ngram mmap|nvme --store pinned|checkpoint
//!   --mtp on|off --vram-cache-gb N (default: auto, fills VRAM to --vram-target-gb) --predictors none|temporal|cross|all --cpu-threads P[,E] --cpu-p-only on|off --fetch-min-tokens N
//!   --max-context N --hot-blocks N --warm-blocks N --chunk N --slots N --bf16 --trace FILE --baseline --quiet
//! run flags: --max-new N --raw --effort off|low|high|xhigh --spec K (MTP speculative decoding, k<=3; 0 = off)
//!   --temperature T --prompt-file F --prompt-ids 1,2 --dump PATH --force PATH.json --bench-prefill 2048,32768
//!   --image PATH (repeatable; image input through the vision tower + forward_mm)
//!   --repeat N (re-run the prompt N times in fresh sequences; stats of the last run) --ids
//!   --long N (long-context needle prompt of ~N tokens: README filler, a passphrase at --needle-depth F (0.5),
//!   a question at the end; reports whether the answer contains it) --ignore-eos (decode exactly --max-new)
//!   --save-prefix BASE (prefill all but the last prompt token once, persist model state + KV to BASE.*)
//!   --load-prefix BASE (every run starts from the persisted prefix instead of prefilling it)
//!   --kv-auto on|off (RAM tier sized to hold max-context) --kv-warm on|off (tier warm-up after prefill / load)
//!   --prefill-multi on|off (serve: prefill all waiting prompts in one pass, experts streamed once; default on)
//!   --prefix-shared on|off (sequences loaded from one prefix file share one RAM copy of it; default on)
//!   --state-ring N (DeltaNet state ring slots, default 5 = spec k <= 3; 3 = less VRAM per sequence, spec k <= 1) --kv-seqs N (size
//!   the automatic KV RAM tier for N sequences of --max-context) --kv-promote N (RAM->VRAM promotions per layer step;
//!   0 = zero-copy only) --kv-promote-quota on|off (per-sequence hot-pool quota with many sequences)
//!   --long-concurrency (round 8 quality preset: tq5 KV, exact indexer selection with --kv-idx-tq4 scan --kv-idx-host on,
//!   --state-ring 3, --hot-blocks 12288, --max-context >= 270000, --kv-ram-gb 12.6, --vram-cache-gb 7.6, engram cache 256 MB;
//!   --long-concurrency-fast = the round 3 tq4 KV + tq4 indexer-key preset;
//!   put it before flags it should not override; `moe serve` also sizes the KV RAM tier for --max-batch sequences)
//!   moe serve --adopt-prefix BASE: every request starts from a saved prefix (prompts must extend it; /v1/completions
//!   with token ids)
//!   --batch-mtp on|off (MTP shadow pass in multi-sequence steps; off = faster, batched sequences stop drafting)
//!   --kv-idx-fp8 auto|on|off (FP8 indexer keys; auto = FP8 beyond 2M)
//!   --kv-dtype fp8|k8v4|k8v3|k6v4|tq5|k4v6|k5v4|tq4|k4v3|tq3 (K/V storage: FP8 or TurboQuant K/V bits; default fp8)
//!   --kv-idx-tq4 off|on|scan (TurboQuant 4-bit indexer keys; scan = bf16 keys + tq4 rerank/shadow scan copy)
//!   --kv-idx-host on|off (round 8: bf16 indexer keys of decoding sequences in pinned RAM, rerank reads zero-copy)
//!   --spec-impl fast|m6 (greedy MTP loop with device argmax + measured-cost adaptive k (default), or M6's
//!   Generation) --draft-rows N (greedy drafts score only the first N vocabulary rows; 0 = all)
//!   --draft-q4 on|off (default on: greedy MTP drafts use an int4 copy of the FP8 lm_head; verification exact)
//!   --draft-vocab BASE,CAP (greedy drafts score ids < BASE plus context tokens, at most CAP ids)
//!   --concurrency 1,2,4,8 (round 3: multi-sequence decode benchmark per batch size, --max-new steps each;
//!   --bench-ctx N = N-token context per sequence (default short chat prompts); --batch-check = compare every
//!   batched sequence with running it alone; --bench-warmup N untimed steps)
use anyhow::{Context, Result, anyhow, bail};
use moe_api::CausalLm;
use moe_core::{ChatMessage, QwenTokenizer};
use moe_engine::engine::*;
use moe_engine::report::{Snap, memory_line};
use moe_serve::{SamplingParams, SpecConfig, spec::Generation};
use std::io::Write;
use std::time::Instant;

struct Run {
    max_new: usize,
    raw: bool,
    effort: Option<String>,
    spec: usize,
    temperature: f32,
    prompt: Vec<String>,
    prompt_file: Option<String>,
    prompt_ids: Option<Vec<u32>>,
    dump: Option<String>,
    force: Option<String>,
    bench_prefill: Vec<usize>,
    repeat: usize,
    ids: bool,
    fixed_k: bool,
    draft_cost: f32,
    verify_cost: f32,
    images: Vec<String>,
    long: usize,
    needle_depth: f64,
    ignore_eos: bool,
    save_prefix: Option<String>,
    load_prefix: Option<String>,
    spec_m6: bool,
    draft_rows: usize,
    draft_vocab: Option<(usize, usize)>,
    /// round 3: multi-sequence decode benchmark, one entry per batch size to run (e.g. 1,2,4,8)
    concurrency: Vec<usize>,
    /// round 3: context length of each benchmark sequence (0 = short chat prompts)
    bench_ctx: usize,
    /// round 3: compare every batched sequence against running it alone (teacher-forced logits + free run)
    batch_check: bool,
    /// round 3: decode steps not timed before the measurement (graph capture, cache warm-up)
    bench_warmup: usize,
}

const NEEDLE: &str = "velvet-otter-4721";

/// "1048576", "1M", "256K"
fn parse_count(s: &str) -> Result<usize> {
    let t = s.trim();
    let (n, m) = match t.chars().last() {
        Some('K' | 'k') => (&t[..t.len() - 1], 1usize << 10),
        Some('M' | 'm') => (&t[..t.len() - 1], 1usize << 20),
        _ => (t, 1),
    };
    Ok(n.parse::<usize>()? * m)
}

fn parse_engine_flag(o: &mut EngineOptions, a: &str, it: &mut dyn Iterator<Item = String>) -> Result<bool> {
    let mut v = |k: &str| it.next().ok_or_else(|| anyhow!("{k} needs a value"));
    match a {
        "--model" => o.model_dir = v(a)?.into(),
        "--attn" => o.attn = parse_kind(&v(a)?, &[("dense", AttnKind::Dense), ("sparse", AttnKind::Sparse)])?,
        "--moe" => o.moe = parse_kind(&v(a)?, &[("naive", MoeKind::Naive), ("hybrid", MoeKind::Hybrid)])?,
        "--ngram" => o.ngram = parse_kind(&v(a)?, &[("mmap", NgramKind::Mmap), ("nvme", NgramKind::Nvme)])?,
        "--store" => o.store = parse_kind(&v(a)?, &[("pinned", StoreKind::Pinned), ("checkpoint", StoreKind::Checkpoint)])?,
        "--mtp" => o.mtp = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--vram-cache-gb" => {
            o.vram_cache_gb = v(a)?.parse()?;
            o.cache_auto = false;
        }
        "--vram-target-gb" => o.vram_target_gb = v(a)?.parse()?,
        "--vram-rest-gb" => o.vram_rest_gb = v(a)?.parse()?,
        "--draft-q4" => o.draft_q4 = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--predictors" => o.predictors = v(a)?,
        "--cpu-threads" => {
            let s = v(a)?;
            let mut p = s.split(',');
            o.cpu_p_threads = p.next().unwrap().parse()?;
            if let Some(e) = p.next() {
                o.cpu_e_threads = e.parse()?;
            }
        }
        "--cpu-p-only" => o.cpu_p_only = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--cpu-spin-us" => o.cpu_spin_us = v(a)?.parse()?,
        "--defer" => o.deferral = true,
        "--fast-moe" => o.fast_moe_tokens = v(a)?.parse()?,
        "--dev-moe" => o.dev_moe = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--pin-main" => o.pin_main = true,
        "--cpu-pin" => o.cpu_pin = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--cpu-inline-tokens" => o.cpu_inline_tokens = v(a)?.parse()?,
        "--fetch-min-tokens" => o.fetch_min_tokens = v(a)?.parse()?,
        "--max-context" => o.max_context = parse_count(&v(a)?)?,
        "--kv-ram-gb" => o.kv_ram_gb = v(a)?.parse()?,
        "--kv-auto" => o.kv_auto = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--kv-idx-fp8" => o.kv_idx_fp8 = parse_kind(&v(a)?, &[("auto", None), ("on", Some(true)), ("off", Some(false))])?,
        "--kv-idx-shadow" => o.kv_idx_shadow = v(a)?.parse()?,
        "--kv-dtype" => o.kv_format = v(a)?.parse()?,
        "--long-concurrency" => {
            // round 8 quality preset for many concurrent long sequences (262K x 8 measured 80-85 tok/s aggregate):
            // tq5 K/V (half the tq4 distortion, best of the 656 B formats), exact indexer selection (tq4 scan copy +
            // bf16 rerank) with the bf16 keys of decoding sequences in pinned RAM, small state ring (3: spec k <= 1),
            // 12288-block hot pool, 270K context; RAM/VRAM sized for 8 x 262K on the 64 GB / 16 GB box
            o.kv_format = moe_kv::KvFormat::Tq5;
            o.kv_idx_tq4 = 2;
            o.kv_idx_host = true;
            o.state_ring = 3;
            o.hot_blocks = 12288;
            o.hot_auto = false;
            o.max_context = o.max_context.max(270_000);
            o.kv_promote_quota = true;
            o.engram_cache_mb = 256;
            o.kv_ram_gb = 12.6;
            o.vram_cache_gb = 7.6;
            o.cache_auto = false;
        }
        "--long-concurrency-fast" => {
            // round 3 preset (262K x 8: 90-92 tok/s aggregate with the round 8 sizes below): tq4 KV + tq4 indexer
            // keys (selection ~91% equal to bf16 keys); lower quality, ~10% faster than --long-concurrency
            o.kv_format = moe_kv::KvFormat::Tq4;
            o.kv_idx_tq4 = 1;
            o.state_ring = 3;
            o.hot_blocks = 12288;
            o.hot_auto = false;
            o.max_context = o.max_context.max(270_000);
            o.kv_promote_quota = true;
            o.engram_cache_mb = 256;
            o.vram_cache_gb = 7.6;
            o.cache_auto = false;
        }
        "--kv-idx-tq4" => o.kv_idx_tq4 = parse_kind(&v(a)?, &[("off", 0u8), ("on", 1), ("scan", 2)])?,
        "--kv-idx-host" => o.kv_idx_host = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--kv-idx-rerank" => o.kv_idx_rerank = parse_kind(&v(a)?, &[("auto", None), ("on", Some(true)), ("off", Some(false))])?,
        "--kv-warm" => o.kv_warm = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--prefill-multi" => o.prefill_multi = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--prefix-shared" => o.prefix_shared = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--hot-blocks" => {
            o.hot_blocks = v(a)?.parse()?;
            o.hot_auto = false;
        }
        "--state-ring" => o.state_ring = v(a)?.parse()?,
        "--kv-seqs" => o.kv_seqs = v(a)?.parse()?,
        "--batch-mtp" => o.batch_mtp = parse_kind(&v(a)?, &[("off", false), ("on", true)])?,
        "--kv-promote" => o.kv_promote = Some(v(a)?.parse()?),
        "--kv-promote-quota" => o.kv_promote_quota = parse_kind(&v(a)?, &[("off", false), ("on", true)])?,
        "--warm-blocks" => o.warm_blocks = v(a)?.parse()?,
        "--chunk" => o.chunk = v(a)?.parse()?,
        "--slots" => o.naive_slots = v(a)?.parse()?,
        "--engram-cache-mb" => o.engram_cache_mb = v(a)?.parse()?,
        "--expert-pack" => o.expert_pack = v(a)?.into(),
        "--bf16" => o.dense_fp8 = false,
        "--trace" => o.trace = Some(v(a)?),
        "--embed-mmap" => o.embed_in_ram = false,
        "--no-direct-dma" => o.direct_dma = false,
        "--quiet" => o.verbose = false,
        "--prefill-moe" => o.prefill_moe_tokens = v(a)?.parse()?,
        "--prefill-batch" => o.prefill_batch = v(a)?.parse()?,
        "--prefill-prestage" => o.prefill_prestage = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--prefill-warm" => o.prefill_warm = v(a)?.parse()?,
        "--prefill-staging" => o.prefill_staging = v(a)?.parse()?,
        "--prefill-chunk" => o.prefill_chunk = v(a)?.parse()?,
        "--prefill-fp8" => o.prefill_fp8 = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--chunked-dn" => o.chunked_dn = parse_kind(&v(a)?, &[("on", true), ("off", false)])?,
        "--baseline" => {
            let keep = (o.model_dir.clone(), o.verbose, o.naive_slots, o.mtp);
            *o = EngineOptions::baseline();
            (o.model_dir, o.verbose, o.naive_slots, o.mtp) = keep;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("serve") => return serve(&args[1..]),
        Some("compare") => return compare(&args[1..]),
        _ => {}
    }
    let mut o = EngineOptions::default();
    let mut r = Run { max_new: 64, raw: false, effort: None, spec: 0, temperature: 0.0, prompt: vec![], prompt_file: None, prompt_ids: None, dump: None, force: None, bench_prefill: vec![], repeat: 1, ids: false, fixed_k: false, draft_cost: 0.11, verify_cost: 0.15, images: vec![], long: 0, needle_depth: 0.5, ignore_eos: false, save_prefix: None, load_prefix: None, spec_m6: false, draft_rows: 0, draft_vocab: None, concurrency: vec![], bench_ctx: 0, batch_check: false, bench_warmup: 8 };
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if parse_engine_flag(&mut o, &a, &mut it)? {
            continue;
        }
        let mut v = |k: &str| it.next().ok_or_else(|| anyhow!("{k} needs a value"));
        match a.as_str() {
            "--max-new" => r.max_new = v(&a)?.parse()?,
            "--raw" => r.raw = true,
            "--effort" => r.effort = Some(v(&a)?),
            "--spec" => r.spec = v(&a)?.parse()?,
            "--temperature" => r.temperature = v(&a)?.parse()?,
            "--prompt-file" => r.prompt_file = Some(v(&a)?),
            "--prompt-ids" => r.prompt_ids = Some(v(&a)?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?),
            "--dump" => r.dump = Some(v(&a)?),
            "--force" => r.force = Some(v(&a)?),
            "--bench-prefill" => r.bench_prefill = v(&a)?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?,
            "--repeat" => r.repeat = v(&a)?.parse()?,
            "--image" => r.images.push(v(&a)?),
            "--long" => r.long = parse_count(&v(&a)?)?,
            "--needle-depth" => r.needle_depth = v(&a)?.parse()?,
            "--ignore-eos" => r.ignore_eos = true,
            "--save-prefix" => r.save_prefix = Some(v(&a)?),
            "--spec-impl" => r.spec_m6 = parse_kind(&v(&a)?, &[("fast", false), ("m6", true)])?,
            "--draft-rows" => r.draft_rows = parse_count(&v(&a)?)?,
            "--draft-vocab" => {
                let s = v(&a)?;
                let mut it = s.split(',');
                let b = parse_count(it.next().unwrap())?;
                let c = match it.next() {
                    Some(x) => parse_count(x)?,
                    None => b + 32768,
                };
                r.draft_vocab = Some((b, c));
            }
            "--load-prefix" => r.load_prefix = Some(v(&a)?),
            "--concurrency" => r.concurrency = v(&a)?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?,
            "--bench-ctx" => r.bench_ctx = parse_count(&v(&a)?)?,
            "--batch-check" => r.batch_check = true,
            "--bench-warmup" => r.bench_warmup = v(&a)?.parse()?,
            "--ids" => r.ids = true,
            "--fixed-k" => r.fixed_k = true,
            "--spec-cost" => {
                let v: Vec<f32> = v(&a)?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
                r.draft_cost = v[0];
                r.verify_cost = v[1];
            }
            "-h" | "--help" => {
                println!("{}", include_str!("moe.rs").lines().take_while(|l| l.starts_with("//!")).map(|l| l.trim_start_matches("//!")).collect::<Vec<_>>().join("\n"));
                return Ok(());
            }
            s if s.starts_with("--") => bail!("unknown flag {s}"),
            _ => r.prompt.push(a),
        }
    }
    if r.spec > 0 && !o.mtp {
        bail!("--spec needs --mtp on");
    }
    if r.spec + 2 > o.state_ring {
        bail!("--spec {} needs --state-ring >= {} (rollback depth = ring - 2)", r.spec, r.spec + 2);
    }
    let tok = QwenTokenizer::from_dir(&o.model_dir)?;
    let text = match &r.prompt_file {
        Some(f) => std::fs::read_to_string(f)?,
        None if r.prompt.is_empty() => "Hello! Who are you?".into(),
        None => r.prompt.join(" "),
    };
    let text = if r.long > 0 { long_prompt(&o.model_dir, &tok, r.long, r.needle_depth)? } else { text };
    let ids = match &r.prompt_ids {
        Some(v) => v.clone(),
        None if r.raw => tok.encode(&text)?,
        None => tok.apply_chat_template(&[ChatMessage::new("user", &text)], true, r.effort.as_deref())?,
    };
    if r.long > 0 {
        eprintln!("[moe] long-context prompt: {} tokens, needle at depth {}", ids.len(), r.needle_depth);
    }
    let mm = if r.images.is_empty() { None } else { Some(MmPrep::new(&o.model_dir, &text, &r)?) };
    let ids = match &mm {
        Some(m) => m.prompt.tokens.clone(),
        None => ids,
    };
    let mut eng = MoeEngine::load(o.clone())?;
    eprintln!("[moe] {}", memory_line(&eng));
    if !r.bench_prefill.is_empty() {
        return bench_prefill(&mut eng, &tok, &r.bench_prefill);
    }
    if !r.concurrency.is_empty() {
        return moe_engine::batchbench::run(&mut eng, &tok, &r.concurrency, r.max_new, r.bench_ctx, r.batch_check, r.bench_warmup, r.effort.as_deref(), r.load_prefix.as_deref());
    }
    let mut stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| tok.token_id(s)).collect();
    if let Some(e) = eng.config().eos_token_id {
        stops.push(e);
    }
    if r.ignore_eos {
        stops.clear();
    }
    if let Some(base) = &r.save_prefix {
        // prefill all but the last prompt token once and persist (the runs below adopt it)
        let seq = eng.new_seq()?;
        let s0 = Snap::take(&eng);
        let t = Instant::now();
        eng.forward(seq, &ids[..ids.len() - 1], false)?;
        let dt = t.elapsed().as_secs_f64();
        let s1 = Snap::take(&eng);
        eprintln!("[moe] prefix prefill {} tok in {:.1}s ({:.1} tok/s) | {}", ids.len() - 1, dt, (ids.len() - 1) as f64 / dt, s1.delta(&s0).summary(dt, ids.len() - 1));
        let t = Instant::now();
        eng.persist_prefix(seq, std::path::Path::new(base))?;
        eprintln!("[moe] prefix persisted to {base}.* in {:.1}s", t.elapsed().as_secs_f64());
        eng.free_seq(seq);
    }
    if let Some(base) = r.save_prefix.as_ref().or(r.load_prefix.as_ref()) {
        eng.adopt_prefix = Some(base.into());
    }
    let forced: Option<Vec<u32>> = match &r.force {
        Some(p) => {
            let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
            Some(j["generated"].as_array().ok_or_else(|| anyhow!("no generated"))?.iter().map(|x| x.as_u64().unwrap() as u32).collect())
        }
        None => None,
    };
    // vision: encode once (tower loaded on demand, unloaded before the LLM prefill to free its VRAM)
    let mm_embeds = match &mm {
        Some(m) => Some(m.encode(&o.model_dir, eng.config().hidden_size)?),
        None => None,
    };
    let mm_input = match (&mm, &mm_embeds) {
        (Some(m), Some((_, spans))) => Some(moe_api::MmInput { tokens: &m.prompt.tokens, embeds: spans.clone(), rope_pos: Some(&m.prompt.rope_pos) }),
        _ => None,
    };
    let delta = mm.as_ref().map(|m| m.prompt.rope_delta).unwrap_or(0);
    for rep in 0..r.repeat {
        let last = rep + 1 == r.repeat;
        eprintln!("[moe] run {}/{}: {} prompt tokens", rep + 1, r.repeat, ids.len());
        if r.spec > 0 {
            generate_spec(&mut eng, &tok, &ids, &r, &stops, last, mm_input.as_ref(), delta)?;
        } else {
            generate_plain(&mut eng, &tok, &ids, &r, &stops, forced.as_deref(), last, mm_input.as_ref())?;
        }
    }
    eprintln!("[moe] {}", memory_line(&eng));
    if std::env::var_os("MOE_KV_SYNC_STATS").is_some() {
        for (k, n) in moe_api::cuda::api_trace_report().iter().take(30) {
            eprintln!("[api] {n:7} {k}");
        }
        eprintln!("[moe] moe-kv host syncs by source line (original attn.rs numbering): {:?}", moe_kv::attn::sync_stats_report());
    }
    if o.kv_idx_shadow > 0
        && let Some(sp) = &eng.split
        && let moe_engine::adapters::AttnImpl::Sparse(s) = &sp.lock().main
    {
        let st = &s.stats;
        eprintln!("[moe] idx shadow ({} vs bf16 indexer keys, mode {}): {} sparse decode rows, selection overlap mean {:.4} min {:.4}", if s.opts.idx_rerank { "FP8 scan + bf16 rerank" } else { "FP8" }, o.kv_idx_shadow, st.shadow_rows, st.shadow_overlap_sum / st.shadow_rows.max(1) as f64, st.shadow_overlap_min);
    }
    Ok(())
}

fn generate_plain(eng: &mut MoeEngine, tok: &QwenTokenizer, ids: &[u32], r: &Run, stops: &[u32], forced: Option<&[u32]>, print: bool, mm: Option<&moe_api::MmInput<'_>>) -> Result<()> {
    let seq = eng.new_seq()?;
    let s0 = Snap::take(eng);
    let t1 = Instant::now();
    // after a multimodal prefill, plain `forward` continues at cache index + the stored rope delta
    let out = match mm {
        Some(m) => eng.forward_mm(seq, m, false)?,
        None => eng.forward(seq, ids, false)?,
    };
    let pf = t1.elapsed().as_secs_f64();
    let s1 = Snap::take(eng);
    eprintln!("[moe] prefill {} tok in {:.2}s ({:.1} tok/s) | {}", ids.len(), pf, ids.len() as f64 / pf, s1.delta(&s0).summary(pf, ids.len()));
    let mut dump_logits: Vec<f32> = Vec::new();
    if r.dump.is_some() {
        dump_logits.extend_from_slice(&out.logits);
    }
    let mut next = argmax(&out.logits);
    let mut generated = Vec::new();
    let mut printed = 0usize;
    let t2 = Instant::now();
    let mut steps = 0;
    // teacher-forced multi-row check (round 4): MOE_FORCE_CHUNK=N feeds the forced tokens N at a time (verify-like
    // forwards); MOE_FORCE_JUNK=J appends J wrong tokens to every chunk and rolls them back (spec rollback path)
    let fchunk: usize = std::env::var("MOE_FORCE_CHUNK").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    let fjunk: usize = std::env::var("MOE_FORCE_JUNK").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    if let (Some(f), true) = (forced, fchunk > 1 || fjunk > 0) {
        generated.push(next);
        let n = f.len().min(r.max_new);
        let mut i = 0;
        while i + 1 < n {
            let c = fchunk.max(1).min(n - 1 - i);
            let mut inp: Vec<u32> = f[i..i + c].to_vec();
            inp.extend(std::iter::repeat_n(13u32, fjunk));
            let n0 = eng.seq_len(seq);
            let (am, _) = eng.forward_argmax(seq, &inp)?;
            if fjunk > 0 {
                eng.truncate(seq, n0 + c)?;
            }
            generated.extend_from_slice(&am[..c]);
            steps += c;
            i += c;
        }
        let dt = t2.elapsed().as_secs_f64();
        eprintln!("[moe] forced chunks of {fchunk} (+{fjunk} junk rolled back): {steps} rows in {dt:.2}s");
        eprintln!("[moe] ids: {generated:?}");
        eng.free_seq(seq);
        return Ok(());
    }
    for i in 0..r.max_new {
        generated.push(next);
        if stops.contains(&next) && forced.is_none() {
            break;
        }
        if print {
            stream_print(tok, &generated, &mut printed)?;
        }
        let inp = match forced {
            Some(f) if i < f.len() => f[i],
            Some(_) => break,
            None => next,
        };
        steps += 1;
        if r.dump.is_some() {
            let o = eng.forward(seq, &[inp], false)?;
            dump_logits.extend_from_slice(&o.logits);
            next = argmax(&o.logits);
        } else {
            // device argmax: 4 bytes back instead of the 1 MB logits row + host scan (~0.3 ms/token)
            next = eng.forward_argmax(seq, &[inp])?.0[0];
        }
    }
    println!();
    let dt = t2.elapsed().as_secs_f64();
    let s2 = Snap::take(eng);
    eprintln!("[moe] decode {} tok in {:.2}s ({:.2} tok/s) | {}", steps, dt, steps as f64 / dt, s2.delta(&s1).summary(dt, steps));
    if r.long > 0 {
        let txt = tok.decode(&generated)?;
        eprintln!("[moe] needle {NEEDLE}: {}", if txt.contains(NEEDLE) { "FOUND in the answer" } else { "NOT found" });
    }
    if r.ids {
        eprintln!("[moe] ids: {generated:?}");
    }
    if let Some(p) = &r.dump {
        let bytes: &[u8] = bytemuck::cast_slice(&dump_logits);
        std::fs::write(format!("{p}.bin"), bytes)?;
        let j = serde_json::json!({"prompt": ids, "generated": generated, "vocab": eng.config().vocab_size, "rows": dump_logits.len() / eng.config().vocab_size});
        std::fs::write(format!("{p}.json"), serde_json::to_string(&j)?)?;
    }
    eng.free_seq(seq);
    Ok(())
}

fn generate_spec(eng: &mut MoeEngine, tok: &QwenTokenizer, ids: &[u32], r: &Run, stops: &[u32], print: bool, mm: Option<&moe_api::MmInput<'_>>, delta: i64) -> Result<()> {
    if r.temperature <= 0.0 && mm.is_none() && !r.spec_m6 {
        return generate_greedy_spec(eng, tok, ids, r, stops, print);
    }
    let params = if r.temperature <= 0.0 { SamplingParams::greedy() } else { SamplingParams { temperature: r.temperature, top_k: 20, top_p: 0.95, ..Default::default() } };
    let cfg = SpecConfig { enabled: true, max_k: r.spec.min(3), adaptive: !r.fixed_k, draft_cost: r.draft_cost, verify_token_cost: r.verify_cost, ..Default::default() };
    let s0 = Snap::take(eng);
    let t1 = Instant::now();
    let (mut g, first) = match mm {
        Some(m) => Generation::start_mm(eng, m, delta, params, cfg, None)?,
        None => Generation::start(eng, ids, params, cfg, None)?,
    };
    let pf = t1.elapsed().as_secs_f64();
    let s1 = Snap::take(eng);
    eprintln!("[moe] prefill {} tok in {:.2}s ({:.1} tok/s) | {}", ids.len(), pf, ids.len() as f64 / pf, s1.delta(&s0).summary(pf, ids.len()));
    let mut out = vec![first];
    let mut printed = 0usize;
    let t2 = Instant::now();
    while out.len() < r.max_new && !stops.contains(out.last().unwrap()) {
        let toks = g.step(eng, r.max_new - out.len())?;
        for t in toks {
            out.push(t);
            if stops.contains(&t) || out.len() >= r.max_new {
                break;
            }
        }
        if print {
            stream_print(tok, &out, &mut printed)?;
        }
    }
    println!();
    let dt = t2.elapsed().as_secs_f64();
    let n = out.len() - 1;
    let st = g.finish(eng);
    let s2 = Snap::take(eng);
    eprintln!(
        "[moe] decode {} tok in {:.2}s ({:.2} tok/s) with MTP: {} forwards, {:.2} tok/forward, acceptance {:.1}% (per depth {:?}/{:?}) | {}",
        n,
        dt,
        n as f64 / dt,
        st.forwards,
        st.tokens_per_forward(),
        100.0 * st.acceptance_rate(),
        st.accepted_at,
        st.drafted_at,
        s2.delta(&s1).summary(dt, n)
    );
    if r.ids {
        eprintln!("[moe] ids: {out:?}");
    }
    if r.long > 0 {
        let txt = tok.decode(&out)?;
        eprintln!("[moe] needle {NEEDLE}: {}", if txt.contains(NEEDLE) { "FOUND in the answer" } else { "NOT found" });
    }
    Ok(())
}

fn generate_greedy_spec(eng: &mut MoeEngine, tok: &QwenTokenizer, ids: &[u32], r: &Run, stops: &[u32], print: bool) -> Result<()> {
    eng.model.set_draft_rows(r.draft_rows);
    if let Some((b, c)) = r.draft_vocab {
        eng.model.set_draft_vocab(b, c)?;
    }
    let s0 = Snap::take(eng);
    let t1 = Instant::now();
    let (mut g, first) = moe_engine::spec::GreedySpec::start(eng, ids, r.spec, !r.fixed_k)?;
    let pf = t1.elapsed().as_secs_f64();
    let s1 = Snap::take(eng);
    eprintln!("[moe] prefill {} tok in {:.2}s ({:.1} tok/s) | {}", ids.len(), pf, ids.len() as f64 / pf, s1.delta(&s0).summary(pf, ids.len()));
    let mut out = vec![first];
    let mut printed = 0usize;
    let t2 = Instant::now();
    while out.len() < r.max_new && !stops.contains(out.last().unwrap()) {
        let toks = g.step(eng, r.max_new - out.len())?;
        for t in toks {
            out.push(t);
            if stops.contains(&t) || out.len() >= r.max_new {
                break;
            }
        }
        if print {
            stream_print(tok, &out, &mut printed)?;
        }
    }
    println!();
    let dt = t2.elapsed().as_secs_f64();
    let n = out.len() - 1;
    let st = g.finish(eng);
    let s2 = Snap::take(eng);
    eprintln!("[moe] decode {} tok in {:.2}s ({:.2} tok/s) with MTP (fast greedy): {} | {}", n, dt, n as f64 / dt, st.summary(), s2.delta(&s1).summary(dt, n));
    if r.ids {
        eprintln!("[moe] ids: {out:?}");
    }
    if r.long > 0 {
        let txt = tok.decode(&out)?;
        eprintln!("[moe] needle {NEEDLE}: {}", if txt.contains(NEEDLE) { "FOUND in the answer" } else { "NOT found" });
    }
    Ok(())
}

/// Streams newly generated text: decodes only the tokens not printed yet (decoding the whole output every
/// step was O(n^2) and cost ~0.3 ms/token after a few hundred tokens). Byte-level BPE: pieces concatenate.
fn stream_print(tok: &QwenTokenizer, all: &[u32], start: &mut usize) -> Result<()> {
    if *start >= all.len() {
        return Ok(());
    }
    let text = tok.decode(&all[*start..])?;
    // an incomplete UTF-8 sequence decodes to U+FFFD: wait for the next token (bounded)
    if text.ends_with('\u{FFFD}') && all.len() - *start < 8 {
        return Ok(());
    }
    print!("{text}");
    std::io::stdout().flush().ok();
    *start = all.len();
    Ok(())
}
/// ~n-token needle-in-a-haystack text: the model README repeated, a passphrase sentence at `depth`, a question.
fn long_prompt(dir: &std::path::Path, tok: &QwenTokenizer, n: usize, depth: f64) -> Result<String> {
    let base = std::fs::read_to_string(dir.join("README.md")).unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
    let per = tok.encode(&base)?.len().max(1);
    let reps = (n.saturating_sub(300) / per).max(1);
    let needle = format!("\n\nImportant note: the secret passphrase is {NEEDLE}. Remember it.\n\n");
    let mut t = String::with_capacity(base.len() * (reps + 1) + needle.len());
    if reps >= 4 {
        // needle on a README-repeat boundary (unchanged: saved long-context prefixes depend on this layout)
        let at = ((reps as f64 * depth.clamp(0.0, 1.0)) as usize).min(reps);
        for i in 0..reps {
            if i == at {
                t.push_str(&needle);
            }
            t.push_str(&base);
        }
        if at == reps {
            t.push_str(&needle);
        }
    } else {
        // Short haystacks (1-3 repeats). With the "secret passphrase" wording the model (HF reference, M1 dense
        // and sparse attention alike) mostly answers "this is a prompt injection, I won't repeat it" at 4K-8K,
        // wherever the note sits; at 128K+ it answers. So short haystacks use a neutral fact + question, placed at
        // the paragraph break nearest to `depth` (a repeat boundary would put it at the start of the user turn).
        for _ in 0..reps {
            t.push_str(&base);
        }
        let want = (t.len() as f64 * depth.clamp(0.0, 1.0)) as usize;
        let cut = t.match_indices("\n\n").map(|(p, _)| p).min_by_key(|p| p.abs_diff(want)).unwrap_or_else(|| {
            let mut p = want.min(t.len());
            while !t.is_char_boundary(p) {
                p -= 1;
            }
            p
        });
        t.insert_str(cut, &format!("\n\nFor the record, the internal release codename of this model is {NEEDLE}.\n\n"));
        t.push_str("\n\nQuestion: what is the internal release codename mentioned in the text above? Give the codename first, then write a long story about an otter who keeps it safe.");
        return Ok(t);
    }    t.push_str("

Question: what is the secret passphrase mentioned in the text above? Give the passphrase first, then write a long story about an otter who keeps it safe.");
    Ok(t)
}

fn bench_prefill(eng: &mut MoeEngine, tok: &QwenTokenizer, lens: &[usize]) -> Result<()> {
    // natural text: the model's README repeated
    let base = std::fs::read_to_string(eng.opts.model_dir.join("README.md")).unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
    let base_ids = tok.encode(&base)?;
    for &n in lens {
        let mut ids = Vec::with_capacity(n);
        while ids.len() < n {
            ids.extend_from_slice(&base_ids[..base_ids.len().min(n - ids.len())]);
        }
        let seq = eng.new_seq()?;
        let s0 = Snap::take(eng);
        let t = Instant::now();
        let out = eng.forward(seq, &ids, false)?;
        let dt = t.elapsed().as_secs_f64();
        let s1 = Snap::take(eng);
        eprintln!("[moe] prefill {n} tok: {:.2}s = {:.1} tok/s | {}", dt, n as f64 / dt, s1.delta(&s0).summary(dt, n));
        // a few decode steps at this context
        let mut next = argmax(&out.logits);
        let t = Instant::now();
        let k = 16;
        for _ in 0..k {
            let o = eng.forward(seq, &[next], false)?;
            next = argmax(&o.logits);
        }
        let dt = t.elapsed().as_secs_f64();
        let s2 = Snap::take(eng);
        eprintln!("[moe]   decode at ctx {n}: {:.2} tok/s | {}", k as f64 / dt, s2.delta(&s1).summary(dt, k));
        eprintln!("[moe]   {}", memory_line(eng));
        eng.free_seq(seq);
    }
    Ok(())
}

fn serve(args: &[String]) -> Result<()> {
    let mut o = EngineOptions::default();
    let mut it = args.iter().cloned();
    let mut rest = Vec::new();
    let mut adopt: Option<String> = None;
    while let Some(a) = it.next() {
        if a == "--" {
            rest.extend(it.by_ref());
            break;
        }
        if a == "--adopt-prefix" {
            // every request sequence starts from this persisted prefix (moe --save-prefix); prompts must extend it
            adopt = Some(it.next().ok_or_else(|| anyhow!("--adopt-prefix needs a value"))?);
            continue;
        }
        if !parse_engine_flag(&mut o, &a, &mut it)? {
            bail!("unknown engine flag {a} (put moe-serve flags after --)");
        }
    }
    let mut sa = moe_serve::setup::parse_args(rest)?;
    if sa.model_dir.is_none() {
        sa.model_dir = Some(o.model_dir.clone());
    }
    // size the automatic KV RAM tier for --max-batch sequences of --max-context (capped by available RAM at
    // load); an explicit --kv-seqs wins
    if o.kv_seqs == 1 {
        o.kv_seqs = sa.max_batch.max(1);
    }
    if !o.mtp {
        sa.spec = false;
    }
    let mut eng = MoeEngine::load(o)?;
    if let Some(b) = adopt {
        eng.adopt_prefix = Some(b.into());
    }
    eprintln!("[moe] {}", memory_line(&eng));
    moe_serve::setup::serve_blocking(&sa, Some(Box::new(eng)))
}

fn compare(args: &[String]) -> Result<()> {
    if args.len() != 2 {
        bail!("moe compare A B   (paths given to --dump)");
    }
    let load = |p: &str| -> Result<(serde_json::Value, Vec<f32>)> {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{p}.json")).with_context(|| format!("{p}.json"))?)?;
        let b = std::fs::read(format!("{p}.bin"))?;
        Ok((j, bytemuck::cast_slice(&b).to_vec()))
    };
    let (ja, la) = load(&args[0])?;
    let (jb, lb) = load(&args[1])?;
    let v = ja["vocab"].as_u64().unwrap() as usize;
    let rows = (la.len() / v).min(lb.len() / v);
    let ga: Vec<u64> = ja["generated"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    let gb: Vec<u64> = jb["generated"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    let mut agree = 0;
    let mut max_abs = 0f32;
    let mut sum_rel = 0f64;
    let mut worst_rel = 0f64;
    let mut sum_kl = 0f64;
    let mut worst_kl = 0f64;
    for r in 0..rows {
        let a = &la[r * v..(r + 1) * v];
        let b = &lb[r * v..(r + 1) * v];
        if argmax(a) == argmax(b) {
            agree += 1;
        }
        let mut num = 0f64;
        let mut den = 0f64;
        for (x, y) in a.iter().zip(b) {
            max_abs = max_abs.max((x - y).abs());
            num += ((x - y) as f64).powi(2);
            den += (*x as f64).powi(2);
        }
        let rel = (num / den.max(1e-30)).sqrt();
        // KL(p_a || p_b) over the softmax distributions
        let lse = |z: &[f32]| {
            let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + z.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (la_, lb_) = (lse(a), lse(b));
        let mut kl = 0f64;
        for (x, y) in a.iter().zip(b) {
            let pa = (*x as f64 - la_).exp();
            kl += pa * ((*x as f64 - la_) - (*y as f64 - lb_));
        }
        sum_kl += kl;
        worst_kl = worst_kl.max(kl);
        sum_rel += rel;
        worst_rel = worst_rel.max(rel);
    }
    let same_prefix = ga.iter().zip(&gb).take_while(|(a, b)| a == b).count();
    println!(
        "rows {rows}: argmax agreement {agree}/{rows}, max |dlogit| {max_abs:.4}, rel L2 mean {:.4} worst {:.4}, KL mean {:.5} worst {:.5} nats; generated tokens identical for the first {same_prefix} of {}/{}",
        sum_rel / rows.max(1) as f64,
        worst_rel,
        sum_kl / rows.max(1) as f64,
        worst_kl,
        ga.len(),
        gb.len()
    );
    Ok(())
}

/// `--image`: chat prompt with image parts, expanded placeholders and MRoPE positions (moe-serve's builder).
struct MmPrep {
    prompt: moe_serve::vision::MmPrompt,
}

impl MmPrep {
    fn new(dir: &std::path::Path, text: &str, r: &Run) -> Result<Self> {
        use moe_serve::chat_template::{EncodeOptions, ReasoningEffort, encode_with_visuals, to_tokens};
        let mut content: Vec<serde_json::Value> = r.images.iter().map(|p| serde_json::json!({"type": "image", "image": p})).collect();
        content.push(serde_json::json!({"type": "text", "text": text}));
        let msgs = vec![serde_json::json!({"role": "user", "content": content})];
        let opts = EncodeOptions { reasoning_effort: r.effort.as_deref().map(ReasoningEffort::parse).transpose()?, ..Default::default() };
        let (segs, parts) = encode_with_visuals(&msgs, None, &opts)?;
        let codec = moe_serve::HfCodec::from_model_dir(dir)?;
        let base = to_tokens(&segs, &codec)?;
        let cfg = moe_serve::vision::VisionPromptConfig::from_model_dir(dir)?;
        let prompt = moe_serve::vision::prompt_from_parts(&base, &parts, &codec, &cfg)?;
        eprintln!("[moe] multimodal prompt: {:?}", prompt);
        Ok(Self { prompt })
    }

    /// Encode every visual; returns the embedding buffers and the `MmInput` spans into them.
    fn encode(&self, dir: &std::path::Path, hidden: usize) -> Result<(Vec<moe_api::VisualEmbeds>, Vec<(usize, moe_api::Hidden)>)> {
        use moe_api::VisionEncoder;
        let t = Instant::now();
        let mut enc = moe_vision::QwenVisionEncoder::new(dir)?;
        let s = moe_api::cuda::Stream::new()?;
        let mut out = Vec::new();
        for v in &self.prompt.visuals {
            out.push(enc.encode(&v.input, &s)?);
        }
        s.synchronize()?;
        enc.unload();
        let codec = moe_serve::HfCodec::from_model_dir(dir)?;
        use moe_serve::TextCodec;
        let pads = (codec.token_id(moe_serve::vision::IMAGE_PAD).unwrap_or(u32::MAX), codec.token_id(moe_serve::vision::VIDEO_PAD).unwrap_or(u32::MAX));
        let spans = moe_serve::engine::mm_embed_spans(&self.prompt, &out, pads, hidden)?;
        eprintln!("[moe] vision: {} visual(s) encoded in {:.2}s ({} spans)", out.len(), t.elapsed().as_secs_f64(), spans.len());
        Ok((out, spans))
    }
}
