//! Tokenizer (HF `tokenizers`, byte-level BPE from `tokenizer.json`) + Qwen4 chat encoding.
//!
//! The chat encoding follows `encoding_qwen4.py` (`Qwen4ChatEncoder`): scaffolding segments recognise control
//! tokens (`allow_special=True`), message data is tokenized with control tokens disabled (anti-injection);
//! a reasoning-effort system turn is inserted first ("Reasoning effort is set to high." by default) and the
//! generation prompt is `<|im_start|>assistant\n<think>` (+ `</think>` when reasoning is off).
use anyhow::{Result, anyhow};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub struct QwenTokenizer {
    full: Tokenizer,
    raw: Tokenizer,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
}
impl ChatMessage {
    pub fn new(role: &str, content: &str) -> Self {
        Self { role: role.to_string(), content: content.to_string(), reasoning: None }
    }
}

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

impl QwenTokenizer {
    /// Find `tokenizer.json` in `dir` or `dir/tokenizer-compat/`.
    pub fn find(dir: impl AsRef<Path>) -> Option<PathBuf> {
        let d = dir.as_ref();
        [d.join("tokenizer.json"), d.join("tokenizer-compat").join("tokenizer.json")].into_iter().find(|p| p.exists())
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let s = std::fs::read_to_string(path.as_ref())?;
        let full = Tokenizer::from_bytes(s.as_bytes()).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let mut v: serde_json::Value = serde_json::from_str(&s)?;
        v["added_tokens"] = serde_json::Value::Array(vec![]);
        let raw = Tokenizer::from_bytes(v.to_string().as_bytes()).map_err(|e| anyhow!("tokenizer(raw): {e}"))?;
        Ok(Self { full, raw })
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let p = Self::find(&dir).ok_or_else(|| anyhow!("no tokenizer.json in {}", dir.as_ref().display()))?;
        Self::from_file(p)
    }

    /// Tokenize one segment. `allow_special` = recognise control tokens.
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(vec![]);
        }
        let t = if allow_special { &self.full } else { &self.raw };
        let e = t.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(e.get_ids().to_vec())
    }

    /// Plain text (no control tokens recognised).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_segment(text, false)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.full.decode(ids, false).map_err(|e| anyhow!("decode: {e}"))
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.full.token_to_id(s)
    }

    pub fn vocab_size(&self) -> usize {
        self.full.get_vocab_size(true)
    }

    /// Render a conversation into token ids. `reasoning_effort`: None => "high" (model default),
    /// Some("off"|"low"|"high"|"xhigh").
    pub fn apply_chat_template(&self, messages: &[ChatMessage], add_generation_prompt: bool, reasoning_effort: Option<&str>) -> Result<Vec<u32>> {
        let segs = render_chat_segments(messages, add_generation_prompt, reasoning_effort)?;
        let mut ids = Vec::new();
        for (text, special) in segs {
            ids.extend(self.encode_segment(&text, special)?);
        }
        Ok(ids)
    }
}

/// Segments (text, allow_special) of a conversation, as `Qwen4ChatEncoder.encode` builds them (text-only, no tools).
pub fn render_chat_segments(messages: &[ChatMessage], add_generation_prompt: bool, reasoning_effort: Option<&str>) -> Result<Vec<(String, bool)>> {
    let effort = reasoning_effort.unwrap_or("high");
    if !["off", "low", "high", "xhigh"].contains(&effort) {
        return Err(anyhow!("unsupported reasoning_effort {effort}"));
    }
    let mut segs: Vec<(String, bool)> = Vec::new();
    let sp = |segs: &mut Vec<(String, bool)>, t: &str| {
        if !t.is_empty() {
            segs.push((t.to_string(), true))
        }
    };
    let dt = |segs: &mut Vec<(String, bool)>, t: &str| {
        if !t.is_empty() {
            segs.push((t.to_string(), false))
        }
    };
    let mut msgs: Vec<ChatMessage> = vec![ChatMessage::new("system", &format!("Reasoning effort is set to {effort}."))];
    for m in messages {
        let mut m = m.clone();
        if m.role == "developer" {
            m.role = "system".into();
        }
        msgs.push(m);
    }
    for m in &msgs {
        match m.role.as_str() {
            "system" | "user" => {
                sp(&mut segs, &format!("{IM_START}{}\n", m.role));
                dt(&mut segs, &m.content);
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            "tool" => {
                sp(&mut segs, &format!("{IM_START}tool\n"));
                dt(&mut segs, &m.content);
                sp(&mut segs, &format!("\n{IM_END}\n"));
            }
            "assistant" => {
                sp(&mut segs, &format!("{IM_START}assistant\n"));
                sp(&mut segs, THINK_O);
                dt(&mut segs, m.reasoning.as_deref().unwrap_or("").trim());
                sp(&mut segs, THINK_C);
                dt(&mut segs, m.content.trim());
                sp(&mut segs, IM_END);
                sp(&mut segs, "\n");
            }
            r => return Err(anyhow!("unsupported role {r}")),
        }
    }
    if add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == "off" {
            sp(&mut segs, THINK_C);
        }
    }
    Ok(segs)
}
