//! Rust chat template vs the reference Python encoder (`encoding_qwen4.py`), segment by segment.
//! Fixture: tests/fixtures/qwen4_template.json (scripts/gen_template_fixtures.py).
use moe_serve::chat_template::{self, EncodeOptions, ReasoningEffort};
use serde_json::Value;

#[test]
fn rust_template_matches_python_encoder() {
    let s = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4_template.json")).unwrap();
    let cases: Vec<Value> = serde_json::from_str(&s).unwrap();
    assert!(cases.len() >= 10);
    for c in &cases {
        let name = c["name"].as_str().unwrap();
        let msgs = c["messages"].as_array().unwrap().clone();
        let tools = if c["tools"].is_null() { None } else { Some(&c["tools"]) };
        let o = &c["opts"];
        let opts = EncodeOptions {
            add_generation_prompt: o.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(false),
            enable_thinking: o.get("enable_thinking").and_then(|v| v.as_bool()),
            reasoning_effort: o.get("reasoning_effort").and_then(|v| v.as_str()).map(|s| ReasoningEffort::parse(s).unwrap()),
            preserve_thinking: o.get("preserve_thinking").and_then(|v| v.as_bool()),
        };
        let r = chat_template::encode(&msgs, tools, &opts);
        if c.get("error").is_some() {
            assert!(r.is_err(), "case {name}: python raised {:?}, rust succeeded", c["error"]);
            continue;
        }
        let segs = r.unwrap_or_else(|e| panic!("case {name}: rust failed: {e:#}"));
        let got: Vec<(String, bool)> = segs.iter().map(|s| (s.text.clone(), s.allow_special)).collect();
        let want: Vec<(String, bool)> = c["segments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_str().unwrap().to_string(), p[1].as_bool().unwrap()))
            .collect();
        assert_eq!(chat_template::render_string(&segs), c["string"].as_str().unwrap(), "case {name}: rendered string");
        assert_eq!(got, want, "case {name}: segments");
    }
    eprintln!("[template] {} cases match the Python encoder", cases.len());
}
