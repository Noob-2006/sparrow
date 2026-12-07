//! Checks the HF codec + Rust chat template against the token ids printed in the model's
//! README-tokenizer.md (Qwen4 tokenizer, `<think>` inside user data must NOT become a control
//! token). Skips (passes with a note) while the tokenizer files are not downloaded yet.
use moe_serve::chat_template::{self, EncodeOptions, ReasoningEffort};
use moe_serve::tokenizer::{HfCodec, TextCodec};
use serde_json::json;

#[test]
fn readme_token_ids_with_real_tokenizer() {
    let dir = std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into());
    let codec = match HfCodec::from_model_dir(&dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[real tokenizer] SKIPPED: {e:#}");
            return;
        }
    };
    let msgs = vec![json!({"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"})];
    let opts = EncodeOptions { reasoning_effort: Some(ReasoningEffort::High), preserve_thinking: Some(true), ..Default::default() };
    let segs = chat_template::encode(&msgs, Some(&json!([])), &opts).unwrap();
    let ids = chat_template::to_tokens(&segs, &codec).unwrap();
    let want: Vec<u32> = vec![
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310,
        10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ];
    assert_eq!(ids, want);
    assert_eq!(codec.token_id("<|im_end|>"), Some(248046));
    assert_eq!(codec.token_id("</think>").map(|i| i > 248000), Some(true));
    eprintln!("[real tokenizer] README example: {} ids match", ids.len());
}
