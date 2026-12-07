//! Bit-exactness of the Rust n-gram hashing vs the Python reference (refsrc/ngram_ref.py, a transcription of
//! transformers' Qwen4MoeTextNGramEmbedding.forward). Golden: testdata/hash_golden.json.
use moe_engram::NgramHashParams;

#[test]
fn hash_matches_python_reference() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/hash_golden.json");
    let g: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let p = NgramHashParams::qwen4_35b();
    let mult: Vec<i64> = g["multipliers"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    let sizes: Vec<u64> = g["head_sizes"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    let offs: Vec<u64> = g["head_offsets"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    assert_eq!(p.multipliers, mult);
    assert_eq!(p.head_sizes, sizes);
    assert_eq!(p.head_offsets, offs);
    assert_eq!(p.padded_rows, g["padded_vocab_size"].as_u64().unwrap());
    let mut n_rows = 0;
    for (ci, c) in g["cases"].as_array().unwrap().iter().enumerate() {
        let toks: Vec<u32> = c["tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let want: Vec<u32> = c["rows"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32))
            .collect();
        // whole sequence at once
        let mut got = Vec::new();
        p.row_ids(&toks, 0, toks.len(), &mut got);
        assert_eq!(got, want, "case {ci} (full)");
        // the same chunking the Python cached path used (prefill chunks / 1-token decode)
        let mut got2 = Vec::new();
        let mut pos = 0;
        for ch in c["chunks"].as_array().unwrap() {
            let ch = ch.as_u64().unwrap() as usize;
            p.row_ids(&toks[..pos + ch], pos, ch, &mut got2);
            pos += ch;
        }
        assert_eq!(got2, want, "case {ci} (chunked)");
        n_rows += want.len();
    }
    assert!(n_rows > 10_000);
    eprintln!("hash golden: {n_rows} row ids bit-exact");
}

#[test]
fn from_text_config_equals_hardcoded() {
    let cfg = r#"{"text_config": {"hidden_size":2048,"num_hidden_layers":40,"layer_types":[],"full_attention_interval":4,
      "vocab_size":248320,"rms_norm_eps":1e-6,"max_position_embeddings":1048576,"num_attention_heads":16,
      "num_key_value_heads":2,"head_dim":256,"partial_rotary_factor":0.25,"rope_parameters":{"rope_theta":1e7},
      "indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"indexer_kv_heads":1,"indexer_n_heads":4,
      "linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,
      "linear_value_head_dim":128,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
      "shared_expert_intermediate_size":512,"hc_count":4,"hc_lowrank":256,"ngram_size":3,"ngram_vocab_size_base":10000000,
      "heads_per_ngram":8,"split_ngram_parts":128,"make_ngram_vocab_size_divisible_by":512,"ple_embed_dim":2048,
      "ple_layer_ids":[2],"ple_conv_kernel_size":4,"mtp":{"num_hidden_layers":1},"mtp_num_hidden_layers":1,
      "bos_token_id":248044,"eos_token_id":248044}}"#;
    let c: moe_api::ModelConfig = serde_json::from_str(cfg).unwrap();
    assert_eq!(NgramHashParams::from_text_config(&c.text_config), NgramHashParams::qwen4_35b());
    // the real config.json, if present
    if let Ok(dir) = std::env::var("MOE_MODEL_DIR") {
        if let Ok(c) = moe_api::ModelConfig::load(std::path::Path::new(&dir).join("config.json")) {
            assert_eq!(NgramHashParams::from_text_config(&c.text_config), NgramHashParams::qwen4_35b());
        }
    }
}
