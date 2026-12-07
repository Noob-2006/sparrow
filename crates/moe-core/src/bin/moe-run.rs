//! moe-run: prompt -> greedy text with the M1 baseline engine.
//!
//! usage: moe-run [--model DIR] [--tokenizer FILE] [--raw] [--max-new N] [--bf16] [--effort off|low|high|xhigh]
//!                [--slots N] [--no-mtp] [--ids] [--prompt-ids 1,2,3 (no tokenizer needed)] PROMPT...
use anyhow::{Result, anyhow};
use moe_api::CausalLm;
use moe_core::{ChatMessage, DenseFormat, ModelOptions, Qwen4Model, QwenTokenizer};
use std::io::Write;
use std::time::Instant;

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b as u32
}

fn main() -> Result<()> {
    let mut model_dir = std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into());
    let mut tok_path: Option<String> = None;
    let mut raw = false;
    let mut max_new = 64usize;
    let mut opts = ModelOptions::default();
    let mut effort: Option<String> = None;
    let mut print_ids = false;
    let mut prompt_ids: Option<Vec<u32>> = None;
    let mut prompt_parts = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => model_dir = args.next().ok_or_else(|| anyhow!("--model DIR"))?,
            "--tokenizer" => tok_path = Some(args.next().ok_or_else(|| anyhow!("--tokenizer FILE"))?),
            "--raw" => raw = true,
            "--max-new" => max_new = args.next().ok_or_else(|| anyhow!("--max-new N"))?.parse()?,
            "--bf16" => {
                opts.dense = DenseFormat::Bf16;
                opts.lm_head = DenseFormat::Bf16;
            }
            "--slots" => opts.naive_slots = args.next().ok_or_else(|| anyhow!("--slots N"))?.parse()?,
            "--no-mtp" => opts.mtp = false,
            "--effort" => effort = Some(args.next().ok_or_else(|| anyhow!("--effort LEVEL"))?),
            "--ids" => print_ids = true,
            "--prompt-ids" => {
                let v = args.next().ok_or_else(|| anyhow!("--prompt-ids 1,2,3"))?;
                prompt_ids = Some(v.split(',').map(|x| x.trim().parse::<u32>()).collect::<Result<_, _>>()?);
                print_ids = true;
            }
            "-h" | "--help" => {
                eprintln!("moe-run [--model DIR] [--tokenizer FILE] [--raw] [--max-new N] [--bf16] [--effort L] [--slots N] [--no-mtp] [--ids] [--prompt-ids 1,2,3] PROMPT");
                return Ok(());
            }
            _ => prompt_parts.push(a),
        }
    }
    let prompt = if prompt_parts.is_empty() { "Hello! Who are you?".to_string() } else { prompt_parts.join(" ") };
    let tok = if prompt_ids.is_some() && tok_path.is_none() {
        QwenTokenizer::from_dir(&model_dir).ok()
    } else {
        Some(match tok_path {
            Some(p) => QwenTokenizer::from_file(p)?,
            None => QwenTokenizer::from_dir(&model_dir)?,
        })
    };
    let ids = match (&prompt_ids, &tok) {
        (Some(v), _) => v.clone(),
        (None, Some(tok)) if raw => tok.encode(&prompt)?,
        (None, Some(tok)) => tok.apply_chat_template(&[ChatMessage::new("user", &prompt)], true, effort.as_deref())?,
        (None, None) => unreachable!(),
    };
    eprintln!("[moe-run] {} prompt tokens, loading {model_dir} ...", ids.len());
    let t0 = Instant::now();
    let mut model = Qwen4Model::load(&model_dir, opts)?;
    eprintln!("[moe-run] loaded in {:.1}s (dense weights {:.2} GB VRAM)", t0.elapsed().as_secs_f64(), model.dense_weight_bytes() as f64 / 1e9);
    let mut stops: Vec<u32> = Vec::new();
    if let Some(e) = model.config().eos_token_id {
        stops.push(e);
    }
    if let Some(tok) = &tok {
        for s in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(i) = tok.token_id(s) {
                stops.push(i);
            }
        }
    }
    let seq = model.new_seq()?;
    let t1 = Instant::now();
    let out = model.forward(seq, &ids, false)?;
    let pf = t1.elapsed().as_secs_f64();
    eprintln!("[moe-run] prefill {} tok in {:.2}s ({:.1} tok/s)", ids.len(), pf, ids.len() as f64 / pf);
    let mut next = argmax(&out.logits);
    let mut generated = Vec::new();
    let t2 = Instant::now();
    let mut printed = String::new();
    for _ in 0..max_new {
        generated.push(next);
        if stops.contains(&next) {
            break;
        }
        if let Some(tok) = &tok {
            let text = tok.decode(&generated)?;
            if text.len() > printed.len() && text.starts_with(&printed) {
                print!("{}", &text[printed.len()..]);
                std::io::stdout().flush().ok();
                printed = text;
            }
        }
        let o = model.forward(seq, &[next], false)?;
        next = argmax(&o.logits);
    }
    println!();
    let dt = t2.elapsed().as_secs_f64();
    eprintln!("[moe-run] decode {} tok in {:.2}s ({:.2} tok/s)", generated.len(), dt, generated.len() as f64 / dt);
    if print_ids {
        eprintln!("[moe-run] ids: {generated:?}");
    }
    Ok(())
}
