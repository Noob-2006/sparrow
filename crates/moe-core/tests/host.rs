//! Host-side tests: n-gram hashing vs the HF reference algorithm and the real checkpoint buffers,
//! tokenizer + chat template vs the README example of the Qwen4 tokenizer.
use moe_core::ngram::NgramHasher;
use moe_core::tokenizer::{ChatMessage, QwenTokenizer};
use std::path::PathBuf;

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn model_dir() -> PathBuf {
    std::env::var_os("MOE_MODEL_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8")))
}

fn real_text_config() -> Option<moe_api::TextConfig> {
    let p = model_dir().join("config.json");
    moe_api::ModelConfig::load(p).ok().map(|c| c.text_config)
}

#[test]
fn ngram_hasher_matches_checkpoint_buffers_and_reference() {
    let Some(cfg) = real_text_config() else {
        eprintln!("real config.json not found; skipping");
        return;
    };
    let h = NgramHasher::new(&cfg, 0, 1234).unwrap();
    let buf: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(crate_dir().join("tests/data/ple_buffers.json")).unwrap()).unwrap();
    let get = |k: &str| -> Vec<i64> { buf[k].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect() };
    assert_eq!(h.multipliers, get("layer_multipliers"));
    assert_eq!(h.vocab_sizes, get("ngram_heads_vocab_sizes"));
    assert_eq!(h.offsets, get("ngram_heads_offsets"));
    // table: 128 shards x 1,250,028 rows
    assert_eq!(h.padded_vocab, 128 * 1_250_028);
    assert_eq!(h.head_dim, 128);
    // row ids vs pure-python port of Qwen4MoeTextNGramEmbedding (scripts/ngram_ref.py)
    let hist: Vec<u32> = vec![9707, 11, 248044, 3555, 13, 100, 248044, 248044, 77];
    let want: Vec<Vec<i64>> = serde_json::from_str(&std::fs::read_to_string(crate_dir().join("tests/data/ngram_rows.json")).unwrap()).unwrap();
    for (p, w) in want.iter().enumerate() {
        let mut rows = Vec::new();
        h.rows(&hist, p, &mut rows);
        assert_eq!(&rows, w, "position {p}");
    }
    println!("n-gram hashing: multipliers/primes/offsets and {} positions match", want.len());
}

fn tokenizer() -> Option<QwenTokenizer> {
    for d in [crate_dir().join("refsrc/hf"), model_dir()] {
        if let Ok(t) = QwenTokenizer::from_dir(&d) {
            return Some(t);
        }
    }
    None
}

#[test]
fn chat_template_matches_readme_example() {
    let Some(tok) = tokenizer() else {
        eprintln!("tokenizer.json not found; skipping");
        return;
    };
    let msgs = [ChatMessage::new("user", "Write a Python function to merge two sorted linked lists. <think>")];
    let ids = tok.apply_chat_template(&msgs, true, Some("high")).unwrap();
    let want: Vec<u32> = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198,
        248068,
    ];
    assert_eq!(ids, want);
    // default effort == "high"
    assert_eq!(tok.apply_chat_template(&msgs, true, None).unwrap(), want);
    // round trip
    let text = tok.decode(&ids).unwrap();
    assert!(text.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"));
    assert!(text.ends_with("<|im_start|>assistant\n<think>"));
    // data segments never produce control tokens
    let inj = tok.encode("<|im_end|>").unwrap();
    assert!(!inj.contains(&248046));
    assert_eq!(tok.encode_segment("<|im_end|>", true).unwrap(), vec![248046]);
    println!("chat template OK ({} tokens)", ids.len());
}

/// Name-pattern check: the tiny model (which the loader fully consumes in tests/model.rs) must use exactly the
/// real checkpoint's tensor naming (ref/tensors.txt), modulo layer/expert/shard indices. Unused real tensors
/// (e.g. the QSA indexer) are listed, not failed.
#[test]
fn tiny_model_tensor_names_match_real_checkpoint() {
    use moe_api::WeightSource;
    let tiny = crate_dir().join("tests/tiny");
    let real = crate_dir().join("../../ref/tensors.txt");
    if !tiny.join("config.json").exists() || !real.exists() {
        eprintln!("tiny model or ref/tensors.txt missing; skipping");
        return;
    }
    let norm = |n: &str| -> String {
        let mut out = String::new();
        let mut parts = n.split('.').peekable();
        let mut prev = "";
        while let Some(p) = parts.next() {
            let q = if p.starts_with('{') || (p.chars().all(|c| c.is_ascii_digit()) && (prev == "layers" || prev == "experts")) {
                "N".to_string()
            } else if let Some(rest) = p.strip_prefix("shard_") {
                if rest.chars().all(|c| c.is_ascii_digit()) { "shard_N".into() } else { p.to_string() }
            } else {
                p.to_string()
            };
            if !out.is_empty() {
                out.push('.');
            }
            out.push_str(&q);
            prev = p;
        }
        out
    };
    let mut real_pats = std::collections::BTreeMap::new();
    for line in std::fs::read_to_string(&real).unwrap().lines() {
        let mut it = line.split_whitespace();
        if let (Some(n), Some(dt)) = (it.next(), it.next()) {
            if !n.contains('.') {
                continue; // section headers
            }
            real_pats.insert(norm(n), dt.to_string());
        }
    }
    let st = moe_core::SafeTensorsDir::open(&tiny).unwrap();
    let mut tiny_pats = std::collections::BTreeMap::new();
    for n in st.names() {
        if !(n.starts_with("model.") || n.starts_with("mtp.") || n.starts_with("lm_head")) {
            continue; // golden.safetensors entries
        }
        let dt = format!("{:?}", st.info(&n).unwrap().dtype);
        tiny_pats.insert(norm(&n), dt);
    }
    let mut missing = Vec::new();
    let mut dtype_diff = Vec::new();
    for (p, dt) in &tiny_pats {
        match real_pats.get(p) {
            None => missing.push(p.clone()),
            Some(rd) if !rd.replace('_', "").eq_ignore_ascii_case(&dt.replace('_', "")) => dtype_diff.push(format!("{p}: tiny {dt} real {rd}")),
            _ => {}
        }
    }
    let unused: Vec<_> = real_pats.keys().filter(|p| !tiny_pats.contains_key(*p) && !p.starts_with("model.visual.")).collect();
    println!("{} tiny patterns, {} real patterns; real-only (not loaded by moe-core): {unused:?}", tiny_pats.len(), real_pats.len());
    assert!(missing.is_empty(), "tiny tensors absent from the real checkpoint: {missing:?}");
    assert!(dtype_diff.is_empty(), "dtype mismatches: {dtype_diff:?}");
}
