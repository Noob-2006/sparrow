//! Byte-level BPE tokenizer built from GGUF metadata (`tokenizer.ggml.tokens/merges`, pre = qwen4).
//! Pre-tokenizer regex and `ignore_merges` behaviour copied from the checkpoint's tokenizer.json.
use mob_gguf::GgufModel;
use std::collections::HashMap;

const PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    pub tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    specials: Vec<(String, u32)>,
    re: fancy_regex::Regex,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(m: &GgufModel) -> Option<Tokenizer> {
        let toks: Vec<String> = m.get("tokenizer.ggml.tokens")?.as_arr()?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect();
        let types: Vec<u64> = m
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_default();
        let merges = m.get("tokenizer.ggml.merges")?.as_arr()?;
        let mut ranks = HashMap::new();
        for (i, mm) in merges.iter().enumerate() {
            if let Some((a, b)) = mm.as_str().and_then(|s| s.split_once(' ')) {
                ranks.insert((a.to_string(), b.to_string()), i);
            }
        }
        let vocab: HashMap<String, u32> = toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        // control / user-defined tokens (type 3 = control, 4 = user defined) are matched verbatim
        let mut specials: Vec<(String, u32)> = toks
            .iter()
            .enumerate()
            .filter(|(i, t)| matches!(types.get(*i), Some(3) | Some(4)) && t.starts_with('<') && t.len() > 2)
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));
        let be = bytes_to_unicode();
        let bd = be.iter().enumerate().map(|(i, c)| (*c, i as u8)).collect();
        Some(Tokenizer { tokens: toks, vocab, ranks, specials, re: fancy_regex::Regex::new(PAT).unwrap(), byte_enc: be, byte_dec: bd })
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.vocab.get(word) {
            out.push(id); // ignore_merges: whole pre-token in vocab
            return;
        }
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map(|b| r < b.0).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
        for p in parts {
            if let Some(&id) = self.vocab.get(&p) {
                out.push(id);
            } else {
                for ch in p.chars() {
                    if let Some(&id) = self.vocab.get(&ch.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.re.find_iter(text) {
            let Ok(m) = m else { continue };
            let s: String = m.as_str().bytes().map(|b| self.byte_enc[b as usize]).collect();
            self.bpe(&s, out);
        }
    }

    /// Encode text; special tokens like `<|im_start|>` are recognised when `special` is true.
    pub fn encode(&self, text: &str, special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if !special {
            self.encode_plain(text, &mut out);
            return out;
        }
        let mut rest = text;
        while !rest.is_empty() {
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.map(|h| p < h.0).unwrap_or(true) {
                        hit = Some((p, s.as_str(), *id));
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &i in ids {
            let t = &self.tokens[i as usize];
            if self.specials.iter().any(|s| s.1 == i) {
                bytes.extend_from_slice(t.as_bytes());
                continue;
            }
            for ch in t.chars() {
                match self.byte_dec.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(ch.to_string().as_bytes()),
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Qwen4 chat prompt for one user turn (reasoning effort `off` => empty think block).
    pub fn chat_prompt(user: &str, effort: &str) -> String {
        let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>");
        if effort == "off" {
            s += "</think>";
        }
        s
    }
}
