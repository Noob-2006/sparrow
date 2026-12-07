//! Text <-> token ids. `HfCodec` wraps the HF `tokenizers` crate (Qwen4 `tokenizer.json`);
//! `ByteCodec` is a byte-level codec used by the mock model and tests.
use anyhow::{Context, Result, anyhow};
use std::collections::HashMap;
use std::path::Path;

pub trait TextCodec: Send + Sync {
    /// Tokenize one segment. allow_special=false: control-token strings stay plain text.
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32], skip_special: bool) -> String;
    /// Id of a control/added token, e.g. "<|im_end|>".
    fn token_id(&self, token: &str) -> Option<u32>;
    fn is_special(&self, id: u32) -> bool;
    fn vocab_size(&self) -> usize;
}

/// Qwen4 tokenizer via `tokenizers`. Two instances of the same `tokenizer.json`:
/// `full` recognizes every added token (scaffolding segments), `data` has the added-token
/// table removed so control strings inside user data are BPE-encoded as ordinary text,
/// mirroring `tokenize_segment(text, allow_special=False)` of the Python tokenizer.
pub struct HfCodec {
    full: tokenizers::Tokenizer,
    data: tokenizers::Tokenizer,
    added: HashMap<String, u32>,
    special_ids: std::collections::HashSet<u32>,
    vocab: usize,
}

impl HfCodec {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let s = std::fs::read_to_string(path.as_ref()).with_context(|| format!("reading {}", path.as_ref().display()))?;
        Self::from_json(&s)
    }
    /// Look for the tokenizer in a model directory (`tokenizer.json` or `tokenizer-compat/tokenizer.json`).
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let d = dir.as_ref();
        for p in [d.join("tokenizer.json"), d.join("tokenizer-compat").join("tokenizer.json")] {
            if p.exists() {
                return Self::from_file(p);
            }
        }
        Err(anyhow!("no tokenizer.json in {} or its tokenizer-compat/ (download incomplete?)", d.display()))
    }
    pub fn from_json(json: &str) -> Result<Self> {
        let full = tokenizers::Tokenizer::from_str_compat(json)?;
        let mut v: serde_json::Value = serde_json::from_str(json)?;
        let mut added = HashMap::new();
        let mut special_ids = std::collections::HashSet::new();
        if let Some(arr) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for t in arr {
                if let (Some(c), Some(id)) = (t.get("content").and_then(|c| c.as_str()), t.get("id").and_then(|i| i.as_u64())) {
                    added.insert(c.to_string(), id as u32);
                    if t.get("special").and_then(|s| s.as_bool()).unwrap_or(false) {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        v["added_tokens"] = serde_json::Value::Array(vec![]);
        let data = tokenizers::Tokenizer::from_str_compat(&serde_json::to_string(&v)?)?;
        let vocab = full.get_vocab_size(true);
        Ok(Self { full, data, added, special_ids, vocab })
    }
}

trait FromStrCompat: Sized {
    fn from_str_compat(s: &str) -> Result<Self>;
}
impl FromStrCompat for tokenizers::Tokenizer {
    fn from_str_compat(s: &str) -> Result<Self> {
        s.parse::<tokenizers::Tokenizer>().map_err(|e| anyhow!("tokenizer.json: {e}"))
    }
}

impl TextCodec for HfCodec {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(vec![]);
        }
        let tk = if allow_special { &self.full } else { &self.data };
        let enc = tk.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }
    fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.full.decode(ids, skip_special).unwrap_or_default()
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.added.get(token).copied().or_else(|| self.full.token_to_id(token))
    }
    fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
}

/// Byte-level codec: ids 0..256 are bytes, then control tokens.
pub struct ByteCodec {
    specials: Vec<&'static str>,
}

pub const BYTE_SPECIALS: [&str; 8] =
    ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|endoftext|>", "<|pad|>"];

impl Default for ByteCodec {
    fn default() -> Self {
        Self { specials: BYTE_SPECIALS.to_vec() }
    }
}

/// Vision control tokens appended by `ByteCodec::with_vision` (ids 264..268).
pub const BYTE_VISION_SPECIALS: [&str; 4] = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"];

impl ByteCodec {
    pub fn vocab() -> usize {
        256 + BYTE_SPECIALS.len()
    }
    /// Byte codec that also knows the vision placeholders (for multimodal tests with mock models);
    /// `vocab_size()` = `ByteCodec::vocab() + 4`.
    pub fn with_vision() -> Self {
        Self { specials: BYTE_SPECIALS.iter().chain(BYTE_VISION_SPECIALS.iter()).copied().collect() }
    }
}

impl TextCodec for ByteCodec {
    fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        let b = text.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        'outer: while i < b.len() {
            if allow_special && b[i] == b'<' {
                for (k, s) in self.specials.iter().enumerate() {
                    if b[i..].starts_with(s.as_bytes()) {
                        out.push(256 + k as u32);
                        i += s.len();
                        continue 'outer;
                    }
                }
            }
            out.push(b[i] as u32);
            i += 1;
        }
        Ok(out)
    }
    fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = vec![];
        for &id in ids {
            if id < 256 {
                bytes.push(id as u8);
            } else if !skip_special {
                if let Some(s) = self.specials.get(id as usize - 256) {
                    bytes.extend_from_slice(s.as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn token_id(&self, token: &str) -> Option<u32> {
        self.specials.iter().position(|s| *s == token).map(|p| 256 + p as u32)
    }
    fn is_special(&self, id: u32) -> bool {
        id >= 256
    }
    fn vocab_size(&self) -> usize {
        256 + self.specials.len()
    }
}

/// Incremental detokenizer: emits text only once it no longer ends in an incomplete UTF-8
/// sequence (U+FFFD), and handles tokenizers whose decode depends on neighbouring tokens.
#[derive(Default)]
pub struct StreamDecoder {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, codec: &dyn TextCodec, id: u32) -> String {
        self.ids.push(id);
        let prefix_text = codec.decode(&self.ids[self.prefix..self.read], true);
        let new_text = codec.decode(&self.ids[self.prefix..], true);
        if new_text.len() > prefix_text.len() && !new_text.ends_with('\u{FFFD}') {
            let delta = match new_text.get(prefix_text.len()..) {
                Some(d) if new_text.starts_with(&prefix_text) => d.to_string(),
                _ => {
                    // fall back: emit the full suffix after the common char prefix
                    let common = prefix_text.chars().zip(new_text.chars()).take_while(|(a, b)| a == b).map(|(a, _)| a.len_utf8()).sum::<usize>();
                    new_text[common..].to_string()
                }
            };
            self.prefix = self.read;
            self.read = self.ids.len();
            delta
        } else {
            String::new()
        }
    }
    /// Remaining text at end of stream (may contain U+FFFD for truncated sequences).
    pub fn flush(&mut self, codec: &dyn TextCodec) -> String {
        let prefix_text = codec.decode(&self.ids[self.prefix..self.read], true);
        let new_text = codec.decode(&self.ids[self.prefix..], true);
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        new_text.get(prefix_text.len()..).unwrap_or("").to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_codec_special_handling() {
        let c = ByteCodec::default();
        assert_eq!(c.encode("<|im_end|>", true).unwrap(), vec![257]);
        assert_eq!(c.encode("<|im_end|>", false).unwrap().len(), 10);
        assert_eq!(c.decode(&[104, 105, 257], false), "hi<|im_end|>");
        assert_eq!(c.decode(&[104, 105, 257], true), "hi");
    }

    #[test]
    fn stream_decoder_waits_for_complete_utf8() {
        let c = ByteCodec::default();
        let ids = c.encode("aé€😀b", false).unwrap();
        let mut d = StreamDecoder::new();
        let mut out = String::new();
        let mut pieces = 0;
        for id in ids {
            let s = d.push(&c, id);
            assert!(!s.contains('\u{FFFD}'));
            if !s.is_empty() {
                pieces += 1;
            }
            out.push_str(&s);
        }
        out.push_str(&d.flush(&c));
        assert_eq!(out, "aé€😀b");
        assert_eq!(pieces, 5);
    }

    /// Tiny BPE tokenizer.json with added tokens, to check the allow_special split.
    #[test]
    fn hf_codec_data_segments_do_not_match_added_tokens() {
        let vocab: Vec<(String, u32)> = ["<", ">", "t", "h", "i", "n", "k", "a", " ", "th", "ink", "in"]
            .iter()
            .enumerate()
            .map(|(i, s)| (s.to_string(), i as u32))
            .collect();
        let vocab_json: serde_json::Map<String, serde_json::Value> = vocab.iter().map(|(s, i)| (s.clone(), (*i).into())).collect();
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null, "padding": null,
            "added_tokens": [
                {"id": 12, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
                {"id": 13, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                      "vocab": vocab_json, "merges": ["t h", "i n", "in k"]}
        });
        let c = HfCodec::from_json(&json.to_string()).unwrap();
        assert_eq!(c.encode("a<think>", true).unwrap(), vec![7, 12]);
        assert_eq!(c.encode("a<think>", false).unwrap(), vec![7, 0, 9, 10, 1]);
        assert_eq!(c.token_id("<|im_end|>"), Some(13));
        assert!(c.is_special(13) && !c.is_special(12));
    }
}
