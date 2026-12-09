//! Round 3: multi-sequence (batched) decode benchmark and correctness check (`moe --concurrency 1,2,4,8`).
//!
//! Per batch size B: B different prompts are prefilled one after the other (TTFT per sequence), then every step
//! runs `MoeEngine::forward_batch` over the pending token of all B sequences (greedy, device argmax). Reports the
//! per-sequence and aggregate decode tok/s. `--batch-check` also runs every sequence alone first and compares:
//! (a) teacher-forced: the batch is fed the solo run's tokens and its logits are compared row by row (argmax
//! agreement, KL(solo || batch)); (b) free run: greedy tokens of the batch vs the solo tokens.
use crate::engine::{MoeEngine, argmax};
use crate::report::{Snap, memory_line};
use anyhow::Result;
use moe_api::{CausalLm, SeqId};
use moe_core::{BatchItem, BatchOutMode, ChatMessage, QwenTokenizer};
use std::time::Instant;

const PROMPTS: [&str; 8] = [
    "Write a detailed essay about the history of the printing press and its impact on society.",
    "用繁體中文詳細介紹台灣的夜市文化，包括小吃、歷史和社會意義。",
    "Explain step by step how a CPU executes an instruction, from fetch to write-back, for a beginner.",
    "Write a Python program that implements a red-black tree with insert, delete and search, with comments.",
    "Tell a long story about a lighthouse keeper who discovers a message in a bottle.",
    "Compare the economic policies of three different countries in the 20th century in depth.",
    "請解釋量子糾纏是什麼，並舉出日常生活中的比喻，寫得越詳細越好。",
    "Describe how to plan a two-week trip through Japan, day by day, with food recommendations.",
];

fn prompt_ids(eng: &MoeEngine, tok: &QwenTokenizer, i: usize, ctx: usize, effort: Option<&str>) -> Result<Vec<u32>> {
    let chat = tok.apply_chat_template(&[ChatMessage::new("user", PROMPTS[i % PROMPTS.len()])], true, effort.or(Some("off")))?;
    if ctx == 0 {
        return Ok(chat);
    }
    // long context: the README (rotated per sequence, so every sequence differs) + the chat prompt
    let base = std::fs::read_to_string(eng.opts.model_dir.join("README.md")).unwrap_or_else(|_| "The quick brown fox jumps over the lazy dog. ".repeat(100));
    let b = tok.encode(&base)?;
    let n = ctx.saturating_sub(chat.len());
    let off = (i * 997) % b.len().max(1);
    let mut ids: Vec<u32> = (0..n).map(|k| b[(off + k) % b.len()]).collect();
    ids.extend_from_slice(&chat);
    Ok(ids)
}

struct SoloRun {
    /// generated tokens (first = argmax of the prefill)
    toks: Vec<u32>,
    /// logits of each decode step (row k predicts toks[k + 1])
    logits: Vec<Vec<f32>>,
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    let lse = |z: &[f32]| {
        let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + z.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (la, lb) = (lse(a), lse(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - la).exp() * ((x as f64 - la) - (y as f64 - lb))).sum()
}

/// Per-sequence memory and the largest batch at a few context lengths, from the current free VRAM / available
/// RAM (call with no sequence allocated). KV payload per token = layers x block bytes / 64 tokens; the
/// compressed KV formats of moe-kv (agent Q) shrink the block bytes, shown as a second line.
pub fn memory_plan(eng: &MoeEngine) -> Vec<String> {
    use crate::engine::AttnKind;
    let cfg = eng.model.config();
    let main_layers = (0..cfg.num_hidden_layers).filter(|&l| cfg.is_full_attention(l)).count();
    let layers = main_layers + eng.opts.mtp as usize;
    let state = eng.seq_state_bytes();
    let idx_fp8 = eng.opts.kv_idx_fp8.unwrap_or(eng.opts.max_context > (1 << 21));
    let rerank = !idx_fp8 && eng.opts.kv_idx_rerank.unwrap_or(eng.opts.max_context <= (1 << 20));
    // indexer keys stay in VRAM: one 128-dim key per 4 tokens (bf16 256 B or FP8 128+4 B), + FP8 rerank copy
    // (--kv-idx-tq4 on: 4-bit keys ~68 B; scan: bf16 keys + a 4-bit scan copy; estimate)
    let idx_tok = match eng.opts.kv_idx_tq4 {
        1 => 68.0 / 4.0,
        2 => (256.0 + 68.0) / 4.0,
        _ => (if idx_fp8 { 132.0 } else { 256.0 } + if rerank { 132.0 } else { 0.0 }) / 4.0,
    };
    // round 8 --kv-idx-host: bf16 keys of decoding sequences in pinned RAM
    let idx_ram_tok = if eng.opts.kv_idx_host && !idx_fp8 && rerank && eng.opts.kv_idx_tq4 != 1 { 256.0 / 4.0 } else { 0.0 };
    let idx_tok = idx_tok - idx_ram_tok;
    // fixed per sequence and layer in moe-kv: raw-key ring (4096 x 128 bf16) + block table + selection
    let kv_fixed = layers * (moe_kv::attn::RING * 256 + 1024 * 8 + (moe_kv::attn::SELW + 1) * 4);
    let (free, _) = moe_api::cuda::mem_info().unwrap_or((0, 0));
    let (avail, _) = crate::report::system_memory();
    let vram_room = (free as f64 - 0.4e9).max(0.0);
    // the KV RAM tier is allocated at load: it counts as room for sequences, plus what is still available
    let warm_now = {
        if let Some(sp) = &eng.split {
            sp.lock().refresh();
        }
        let p = eng.attn_probe.lock();
        p.mem.as_ref().map_or(0, |m| m.ram_warm) + p.mtp_mem.as_ref().map_or(0, |m| m.ram_warm)
    };
    let ram_room = warm_now as f64 + (avail as f64 - 2.5e9).max(0.0);
    let mut out = vec![format!(
        "per sequence: model state {:.1} MB VRAM (DeltaNet+conv state rings x{} = rollback depth {}, hidden history), moe-kv fixed {:.1} MB VRAM, indexer keys {:.0} B/token VRAM; KV payload {:.0} B/token ({} layers, {} KV; RAM warm tier, VRAM hot pool shared by all sequences); free VRAM now {:.2} GB, available RAM {:.2} GB (+ KV RAM tier {:.2} GB already allocated)",
        state as f64 / 1e6,
        eng.model.options().state_ring,
        eng.model.options().state_ring - 1,
        kv_fixed as f64 / 1e6,
        idx_tok * layers as f64,
        (eng.opts.kv_format.hot_bytes() * layers) as f64 / moe_kv::tier::BT as f64,
        layers,
        eng.opts.kv_format,
        free as f64 / 1e9,
        avail as f64 / 1e9,
        warm_now as f64 / 1e9
    )];
    if eng.opts.attn != AttnKind::Sparse {
        out.push("(dense attention: KV accounting above does not apply)".into());
    }
    // block bytes of the configured KV format, plus FP8 and moe-kv's 4-bit TurboQuant format for comparison
    let mut fmts = vec![eng.opts.kv_format];
    for f in [moe_kv::KvFormat::Fp8, moe_kv::KvFormat::Tq4] {
        if !fmts.contains(&f) {
            fmts.push(f);
        }
    }
    for (fi, f) in fmts.into_iter().enumerate() {
        let block = f.hot_bytes();
        let name = format!("KV {f} ({block} B/block{})", if fi == 0 { ", configured" } else { ", for comparison" });
        let payload = (block * layers) as f64 / moe_kv::tier::BT as f64;
        let mut row = format!("{name}:");
        for ctx in [2048usize, 32768, 131072] {
            let vram_seq = state as f64 + kv_fixed as f64 + idx_tok * layers as f64 * ctx as f64;
            let ram_seq = (payload + idx_ram_tok * layers as f64) * ctx as f64;
            let bv = (vram_room / vram_seq) as usize;
            let br = (ram_room / ram_seq) as usize;
            row.push_str(&format!(
                "  ctx {}K: {:.2} GB VRAM + {:.2} GB RAM per seq -> max B {} (VRAM {bv}, RAM {br}, engine cap {})",
                ctx / 1024,
                vram_seq / 1e9,
                ram_seq / 1e9,
                bv.min(br).min(moe_core::MAX_BATCH_ROWS),
                moe_core::MAX_BATCH_ROWS
            ));
        }
        out.push(row);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn run(eng: &mut MoeEngine, tok: &QwenTokenizer, sizes: &[usize], steps: usize, ctx: usize, check: bool, warmup: usize, effort: Option<&str>, prefix: Option<&str>) -> Result<()> {
    // `prefix` (--load-prefix BASE): every sequence starts from the persisted long prefix (loaded per sequence,
    // KV referenced in place in the files and warmed into the RAM/VRAM tiers), then gets its own short question
    let open = |eng: &mut MoeEngine, p: &[u32]| -> Result<(SeqId, moe_api::ForwardOut)> {
        let seq = match prefix {
            Some(b) => eng.load_prefix(std::path::Path::new(b))?,
            None => eng.new_seq()?,
        };
        let o = eng.forward(seq, p, false)?;
        Ok((seq, o))
    };
    let maxb = moe_core::MAX_BATCH_ROWS;
    for l in memory_plan(eng) {
        eprintln!("[batch] memory: {l}");
    }
    eprintln!("[batch] {}", memory_line(eng));
    let mut table = Vec::new();
    // with a prefix, --bench-ctx is the total context: each sequence gets its own (rotated README) filler after the
    // shared prefix up to that length, then its question
    let pre_len = match prefix {
        Some(b) => {
            let st = std::fs::read(std::path::Path::new(b).with_extension("state"))?;
            let n = u64::from_le_bytes(st[..8].try_into()?) as usize;
            let h: serde_json::Value = serde_json::from_slice(&st[8..8 + n])?;
            h["tokens"].as_u64().unwrap_or(0) as usize
        }
        None => 0,
    };
    let pctx = if prefix.is_some() && ctx > 0 { ctx.saturating_sub(pre_len) } else { ctx };
    if prefix.is_some() {
        eprintln!("[batch] prefix {} tokens; per-sequence suffix {} tokens (filler + question)", pre_len, pctx);
    }
    for &b in sizes {
        if b == 0 || b > maxb {
            anyhow::bail!("--concurrency: batch size {b} not in 1..={maxb}");
        }
        let prompts: Vec<Vec<u32>> = (0..b).map(|i| prompt_ids(eng, tok, i, pctx, effort)).collect::<Result<_>>()?;
        // optional solo reference runs
        let mut solo: Vec<SoloRun> = Vec::new();
        if check {
            for p in &prompts {
                let (seq, o) = open(eng, p)?;
                let mut toks = vec![argmax(&o.logits)];
                let mut logits = Vec::new();
                for _ in 0..steps {
                    let o = eng.forward(seq, &[*toks.last().unwrap()], false)?;
                    toks.push(argmax(&o.logits));
                    logits.push(o.logits);
                }
                eng.free_seq(seq);
                solo.push(SoloRun { toks, logits });
            }
        }
        if check {
            // noise floor: sequence 0 alone again, teacher-forced on its first solo run (CPU/GPU expert placement
            // and atomics order change between runs)
            let (seq, _) = open(eng, &prompts[0])?;
            let (mut agree, mut kls, mut klm) = (0usize, 0f64, 0f64);
            for k in 0..steps {
                let o = eng.forward(seq, &[solo[0].toks[k]], false)?;
                agree += (argmax(&o.logits) == argmax(&solo[0].logits[k])) as usize;
                let x = kl(&solo[0].logits[k], &o.logits);
                kls += x;
                klm = klm.max(x);
            }
            eng.free_seq(seq);
            eprintln!("[batch] B={b} noise floor (seq 0 solo vs solo): argmax {agree}/{steps}, KL mean {:.5} worst {:.5}", kls / steps.max(1) as f64, klm);
            table.push(format!("B={b} noise floor solo vs solo: argmax {agree}/{steps}, KL mean {:.5} worst {:.5}", kls / steps.max(1) as f64, klm));
        }
        // prefill (TTFT per sequence, one after the other)
        let mut seqs: Vec<SeqId> = Vec::new();
        let mut pending: Vec<u32> = Vec::new();
        let mut ttft = Vec::new();
        let t0 = Instant::now();
        for p in &prompts {
            let t = Instant::now();
            let (seq, o) = open(eng, p)?;
            ttft.push((t.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64()));
            pending.push(argmax(&o.logits));
            seqs.push(seq);
        }
        let ctx_len = seqs.iter().map(|&q| eng.model.seq_len(q)).max().unwrap_or(0);
        let mut outs: Vec<Vec<u32>> = pending.iter().map(|&t| vec![t]).collect();
        // teacher-forced comparison (feeds the solo tokens), before the free run
        if check {
            // own sequences (rollback depth is limited by the DeltaNet state ring)
            let mut tseqs = Vec::new();
            for p in &prompts {
                let (s, _) = open(eng, p)?;
                tseqs.push(s);
            }
            let mut agree = 0usize;
            let mut rows = 0usize;
            let (mut kl_sum, mut kl_max) = (0f64, 0f64);
            for k in 0..steps {
                let items: Vec<BatchItem> = (0..b).map(|i| BatchItem { seq: tseqs[i], tokens: std::slice::from_ref(&solo[i].toks[k]) }).collect();
                let o = eng.forward_batch(&items, BatchOutMode::Logits)?;
                let v = o.logits.len() / o.hidden.n_tokens;
                for i in 0..b {
                    let row = &o.logits[o.rows[i].0 * v..(o.rows[i].0 + 1) * v];
                    let rf = &solo[i].logits[k];
                    agree += (argmax(row) == argmax(rf)) as usize;
                    rows += 1;
                    let x = kl(rf, row);
                    kl_sum += x;
                    kl_max = kl_max.max(x);
                }
            }
            for s in tseqs {
                eng.free_seq(s);
            }
            eprintln!("[batch] B={b} teacher-forced vs solo: argmax agreement {agree}/{rows} ({:.2}%), KL mean {:.5} worst {:.5} nats", 100.0 * agree as f64 / rows.max(1) as f64, kl_sum / rows.max(1) as f64, kl_max);
            table.push(format!("B={b} check: argmax {agree}/{rows}, KL mean {:.5} worst {:.5}", kl_sum / rows.max(1) as f64, kl_max));
        }
        // warm-up steps (graph capture, cache refill after the prefills), then the timed decode
        let step = |eng: &mut MoeEngine, pending: &mut Vec<u32>, outs: &mut Vec<Vec<u32>>| -> Result<()> {
            let items: Vec<BatchItem> = (0..b).map(|i| BatchItem { seq: seqs[i], tokens: std::slice::from_ref(&pending[i]) }).collect();
            let o = eng.forward_batch(&items, BatchOutMode::Argmax)?;
            for i in 0..b {
                pending[i] = o.argmax[o.rows[i].0];
                outs[i].push(pending[i]);
            }
            Ok(())
        };
        let w = if check { 0 } else { warmup };
        for _ in 0..w {
            step(eng, &mut pending, &mut outs)?;
        }
        eng.quiesce();
        let s0 = Snap::take(eng);
        let kv_now = |eng: &MoeEngine| {
            if let Some(sp) = &eng.split {
                sp.lock().refresh();
            }
            eng.attn_probe.lock().kv.clone()
        };
        let kv0 = kv_now(eng);
        let t = Instant::now();
        let n = if check { steps } else { steps };
        for _ in 0..n {
            step(eng, &mut pending, &mut outs)?;
        }
        let dt = t.elapsed().as_secs_f64();
        let s1 = Snap::take(eng);
        if let (Some(a), Some(z)) = (kv0, kv_now(eng)) {
            let ns = n.max(1) as f64;
            eprintln!(
                "[batch]   KV per step (main layers): forwards {:.1}, sync selects {:.1}, cold loads {:.2} ({:.2} MB), promoted blocks {:.1} ({:.2} MB), hot evictions {:.1}, warm evictions {:.1}, spills {:.1}, layer steps with promotion refused (quota) {:.1}",
                (z.forwards - a.forwards) as f64 / ns,
                (z.sync_selects - a.sync_selects) as f64 / ns,
                (z.cold_loads - a.cold_loads) as f64 / ns,
                (z.cold_bytes - a.cold_bytes) as f64 / ns / 1e6,
                (z.promoted_blocks - a.promoted_blocks) as f64 / ns,
                (z.promoted_bytes - a.promoted_bytes) as f64 / ns / 1e6,
                (z.hot_evictions - a.hot_evictions) as f64 / ns,
                (z.warm_evictions - a.warm_evictions) as f64 / ns,
                (z.spills - a.spills) as f64 / ns,
                (z.promo_skipped - a.promo_skipped) as f64 / ns
            );
        }
        let per = n as f64 / dt;
        let ttft_mean = ttft.iter().map(|x| x.0).sum::<f64>() / b as f64;
        let ttft_last = ttft.last().map(|x| x.1).unwrap_or(0.0);
        eprintln!(
            "[batch] B={b} ctx={}: {n} steps in {dt:.2}s: per sequence {per:.2} tok/s, aggregate {:.2} tok/s ({:.2} ms/step); prefill TTFT mean {ttft_mean:.2}s, last sequence's first token after {ttft_last:.2}s | {}",
            ctx_len,
            per * b as f64,
            1000.0 * dt / n as f64,
            s1.delta(&s0).summary(dt, n * b)
        );
        table.push(format!("B={b} ctx={}: per-seq {per:.2} tok/s, aggregate {:.2} tok/s, {:.2} ms/step", ctx_len, per * b as f64, 1000.0 * dt / n as f64));
        if check {
            let mut same = 0;
            let mut tot = 0;
            for i in 0..b {
                let a = &solo[i].toks;
                let g = &outs[i];
                let pre = a.iter().zip(g).take_while(|(x, y)| x == y).count();
                same += pre;
                tot += a.len().min(g.len());
                eprintln!("[batch]   seq {i}: free-run greedy tokens identical to solo for the first {pre} of {}", a.len().min(g.len()));
            }
            table.push(format!("B={b} free run: {same}/{tot} tokens before the first divergence"));
        }
        eprintln!("[batch]   {}", memory_line(eng));
        for s in seqs {
            eng.free_seq(s);
        }
    }
    eprintln!("[batch] summary:");
    for l in &table {
        eprintln!("[batch]   {l}");
    }
    Ok(())
}
