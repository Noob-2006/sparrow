//! Token stream -> OpenAI-style deltas: reasoning vs content channel (split at `</think>`),
//! tool-call blocks (`<tool_call>`..`</tool_call>`), stop strings with hold-back.
use crate::chat_template::{ParsedToolCall, THINK_C, TOOL_CALL_C, TOOL_CALL_O, parse_tool_call_body};
use crate::tokenizer::{StreamDecoder, TextCodec};
use std::sync::Arc;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Delta {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl Delta {
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_empty() && self.content.is_empty() && self.tool_calls.is_empty()
    }
    fn append(&mut self, ch: Channel, s: &str) {
        match ch {
            Channel::Reasoning => self.reasoning.push_str(s),
            Channel::Content => self.content.push_str(s),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    Reasoning,
    Content,
}

#[derive(Debug, Clone, Default)]
pub struct OutputConfig {
    /// The prompt ended inside an open `<think>` block (chat with reasoning on).
    pub starts_in_think: bool,
    /// Split reasoning/content and parse tool calls (chat). False = raw text (completions).
    pub chat: bool,
    pub stop: Vec<String>,
}

pub struct OutputProcessor {
    codec: Arc<dyn TextCodec>,
    cfg: OutputConfig,
    think_c: Option<u32>,
    tool_o: Option<u32>,
    tool_c: Option<u32>,
    channel: Channel,
    dec: StreamDecoder,
    in_tool: Option<Vec<u32>>,
    held: String,
    pub stopped: bool,
    pub n_tool_calls: usize,
    pub text_reasoning: String,
    pub text_content: String,
}

impl OutputProcessor {
    pub fn new(codec: Arc<dyn TextCodec>, cfg: OutputConfig) -> Self {
        let (think_c, tool_o, tool_c) = if cfg.chat {
            (codec.token_id(THINK_C), codec.token_id(TOOL_CALL_O), codec.token_id(TOOL_CALL_C))
        } else {
            (None, None, None)
        };
        let channel = if cfg.chat && cfg.starts_in_think && think_c.is_some() { Channel::Reasoning } else { Channel::Content };
        Self {
            codec,
            cfg,
            think_c,
            tool_o,
            tool_c,
            channel,
            dec: StreamDecoder::new(),
            in_tool: None,
            held: String::new(),
            stopped: false,
            n_tool_calls: 0,
            text_reasoning: String::new(),
            text_content: String::new(),
        }
    }

    pub fn channel(&self) -> Channel {
        self.channel
    }

    /// Feed one generated token (not EOS). Returns the text that became final.
    pub fn push(&mut self, id: u32) -> Delta {
        let mut d = Delta::default();
        if self.stopped {
            return d;
        }
        if let Some(buf) = self.in_tool.as_mut() {
            if Some(id) == self.tool_c {
                let inner = self.codec.decode(buf, false);
                self.in_tool = None;
                match parse_tool_call_body(&inner) {
                    Some(tc) => {
                        self.n_tool_calls += 1;
                        d.tool_calls.push(tc);
                    }
                    None => {
                        // malformed: surface as content
                        let raw = format!("{TOOL_CALL_O}{inner}{TOOL_CALL_C}");
                        self.emit_text(&raw, &mut d);
                    }
                }
            } else {
                buf.push(id);
            }
            return d;
        }
        if Some(id) == self.think_c && self.channel == Channel::Reasoning {
            let rest = self.dec.flush(self.codec.as_ref());
            self.emit_text(&rest, &mut d);
            self.flush_held(&mut d);
            self.channel = Channel::Content;
            self.dec = StreamDecoder::new();
            return d;
        }
        if Some(id) == self.tool_o && self.channel == Channel::Content {
            let rest = self.dec.flush(self.codec.as_ref());
            self.emit_text(&rest, &mut d);
            self.flush_held(&mut d);
            self.dec = StreamDecoder::new();
            self.in_tool = Some(vec![]);
            return d;
        }
        let s = self.dec.push(self.codec.as_ref(), id);
        self.emit_text(&s, &mut d);
        d
    }

    /// End of generation: flush remaining text.
    pub fn finish(&mut self) -> Delta {
        let mut d = Delta::default();
        if self.stopped {
            return d;
        }
        if let Some(buf) = self.in_tool.take() {
            // unterminated tool call -> raw content
            let inner = self.codec.decode(&buf, false);
            self.emit_text(&format!("{TOOL_CALL_O}{inner}"), &mut d);
        }
        let rest = self.dec.flush(self.codec.as_ref());
        self.emit_text(&rest, &mut d);
        self.flush_held(&mut d);
        d
    }

    fn flush_held(&mut self, d: &mut Delta) {
        if !self.held.is_empty() && !self.stopped {
            let h = std::mem::take(&mut self.held);
            self.record(&h, d);
        }
    }

    fn record(&mut self, s: &str, d: &mut Delta) {
        if s.is_empty() {
            return;
        }
        d.append(self.channel, s);
        match self.channel {
            Channel::Reasoning => self.text_reasoning.push_str(s),
            Channel::Content => self.text_content.push_str(s),
        }
    }

    fn emit_text(&mut self, s: &str, d: &mut Delta) {
        if s.is_empty() || self.stopped {
            return;
        }
        if self.cfg.stop.is_empty() {
            self.record(s, d);
            return;
        }
        self.held.push_str(s);
        // earliest stop-string occurrence
        let mut first: Option<usize> = None;
        for st in &self.cfg.stop {
            if st.is_empty() {
                continue;
            }
            if let Some(p) = self.held.find(st.as_str()) {
                first = Some(first.map_or(p, |f: usize| f.min(p)));
            }
        }
        if let Some(p) = first {
            let out = self.held[..p].to_string();
            self.held.clear();
            self.record(&out, d);
            self.stopped = true;
            return;
        }
        // hold back the longest suffix that is a proper prefix of some stop string
        let mut hold = 0usize;
        for st in &self.cfg.stop {
            for (k, _) in st.char_indices().skip(1) {
                if k > hold && self.held.ends_with(&st[..k]) {
                    hold = k;
                }
            }
        }
        let cut = self.held.len() - hold;
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        self.record(&out, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::ByteCodec;

    fn run(cfg: OutputConfig, text: &str) -> (Vec<Delta>, OutputProcessor) {
        let codec: Arc<dyn TextCodec> = Arc::new(ByteCodec::default());
        let ids = codec.encode(text, true).unwrap();
        let mut p = OutputProcessor::new(codec, cfg);
        let mut ds: Vec<Delta> = ids.iter().map(|&i| p.push(i)).collect();
        ds.push(p.finish());
        (ds, p)
    }

    #[test]
    fn reasoning_content_and_tool_calls() {
        let cfg = OutputConfig { starts_in_think: true, chat: true, stop: vec![] };
        let (ds, p) = run(
            cfg,
            "let me think</think>Sure.<tool_call>\n<function=f>\n<parameter=x>\n3\n</parameter>\n</function>\n</tool_call>",
        );
        let reasoning: String = ds.iter().map(|d| d.reasoning.as_str()).collect();
        let content: String = ds.iter().map(|d| d.content.as_str()).collect();
        let tcs: Vec<_> = ds.iter().flat_map(|d| d.tool_calls.clone()).collect();
        assert_eq!(reasoning, "let me think");
        assert_eq!(content, "Sure.");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "f");
        assert_eq!(tcs[0].arguments["x"], serde_json::json!(3));
        assert_eq!(p.n_tool_calls, 1);
    }

    #[test]
    fn stop_strings_hold_back_and_cut() {
        let cfg = OutputConfig { starts_in_think: false, chat: false, stop: vec!["STOP".into(), "xyz".into()] };
        let (ds, p) = run(cfg, "abc STxSTOP after");
        let content: String = ds.iter().map(|d| d.content.as_str()).collect();
        assert_eq!(content, "abc STx");
        assert!(p.stopped);
        // a partial match at the very end is released on finish
        let cfg = OutputConfig { starts_in_think: false, chat: false, stop: vec!["STOP".into()] };
        let (ds, p) = run(cfg, "abc ST");
        let content: String = ds.iter().map(|d| d.content.as_str()).collect();
        assert_eq!(content, "abc ST");
        assert!(!p.stopped);
        // never emits text that later turns out to be part of the stop string
        let cfg = OutputConfig { starts_in_think: false, chat: false, stop: vec!["STOP".into()] };
        let (ds, _) = run(cfg, "xxSTOP");
        assert!(ds.iter().all(|d| !d.content.contains('S')));
    }
}
