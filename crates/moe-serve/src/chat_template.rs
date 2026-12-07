//! Rust port of the Qwen4 chat encoder (`encoding_qwen4.py`, `Qwen4ChatEncoder.encode`).
//!
//! Output is the same segment IR: each segment is a chunk of text plus `allow_special`.
//! Scaffolding segments (allow_special = true) may contain control tokens; data segments
//! (allow_special = false) are tokenized as plain text, so user data can never inject
//! control tokens. Verified against the Python encoder by `tests/fixtures/qwen4_template.json`
//! (regenerate with `scripts/gen_template_fixtures.py`).
use crate::tokenizer::TextCodec;
use anyhow::{Result, anyhow, bail};
use serde_json::{Map, Value};

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "xhigh" => Self::XHigh,
            "high" => Self::High,
            "low" => Self::Low,
            "off" => Self::Off,
            _ => bail!("unsupported reasoning_effort value: {s:?}, expected one of xhigh, high, low, off"),
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// None = True (Python default).
    pub preserve_thinking: Option<bool>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self { add_generation_prompt: true, enable_thinking: None, reasoning_effort: None, preserve_thinking: Some(true) }
    }
}

/// THINKING_MAPPING of the Python encoder.
pub fn normalize_thinking_controls(enable: Option<bool>, effort: Option<ReasoningEffort>) -> Result<ReasoningEffort> {
    use ReasoningEffort::*;
    let r = match (enable, effort) {
        (None, None) => Some(High),
        (None, Some(e)) => Some(e),
        (Some(false), None) | (Some(false), Some(Off)) => Some(Off),
        (Some(false), Some(_)) => None,
        (Some(true), None) => Some(High),
        (Some(true), Some(Off)) => None,
        (Some(true), Some(e)) => Some(e),
    };
    r.ok_or_else(|| anyhow!("conflict thinking settings: enable_thinking={enable:?} reasoning_effort={effort:?}"))
}

/// Python `str.isspace` (Rust White_Space plus the ASCII separators \x1c-\x1f).
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// `json.dumps(v, ensure_ascii=False)` with default separators.
pub fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    dump(v, &mut out);
    out
}

fn dump_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let s = format!("{f:?}");
    if let Some((m, e)) = s.split_once('e') {
        let (sign, digits) = if let Some(d) = e.strip_prefix('-') { ('-', d) } else { ('+', e) };
        format!("{m}e{sign}{digits:0>2}")
    } else {
        s
    }
}

fn dump(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                out.push_str(&py_float(n.as_f64().unwrap()))
            } else {
                out.push_str(&n.to_string())
            }
        }
        Value::String(s) => dump_str(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_str(k, out);
                out.push_str(": ");
                dump(x, out);
            }
            out.push('}');
        }
    }
}

/// Python `str(x)` for JSON scalars (used for tool-call id matching).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Null => "None".into(),
        Value::Number(n) if n.is_f64() => py_float(n.as_f64().unwrap()),
        other => other.to_string(),
    }
}

fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => py_json_dumps(other),
    }
}

struct Enc {
    segs: Vec<Segment>,
}

impl Enc {
    fn sp(&mut self, text: &str) {
        if !text.is_empty() {
            self.segs.push(Segment { text: text.to_string(), allow_special: true });
        }
    }
    fn dt(&mut self, text: &str) {
        if !text.is_empty() {
            self.segs.push(Segment { text: text.to_string(), allow_special: false });
        }
    }
}

/// Renders message content; image/video parts emit one placeholder pad each and are appended to `vis`
/// (in emission order, which is the order `Qwen4VLProcessor` expands the pads).
fn render_content(segs: &mut Vec<Segment>, content: Option<&Value>, vis: &mut Vec<Value>) -> Result<()> {
    let mut e = Enc { segs: std::mem::take(segs) };
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => e.dt(s),
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Value::String(s) = part {
                    e.dt(s);
                    continue;
                }
                let ptype = part.get("type").and_then(|t| t.as_str());
                match ptype {
                    Some("text") => e.dt(part.get("text").and_then(|t| t.as_str()).unwrap_or("")),
                    Some("image") | Some("image_url") => {
                        e.sp("<|vision_start|><|image_pad|><|vision_end|>");
                        vis.push(part.clone());
                    }
                    Some("video") | Some("video_url") => {
                        e.sp("<|vision_start|><|video_pad|><|vision_end|>");
                        vis.push(part.clone());
                    }
                    Some("audio") | Some("audio_url") => e.sp("<|audio_start|><|audio_pad|><|audio_end|>"),
                    other => bail!("unsupported content part type: {other:?}"),
                }
            }
        }
        Some(other) => e.dt(&as_text(other)),
    }
    *segs = e.segs;
    Ok(())
}

fn reasoning_to_text(r: Option<&Value>) -> String {
    match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o)
                        if match o.get("type") {
                            None | Some(Value::Null) => true,
                            Some(Value::String(t)) => t == "text",
                            _ => false,
                        } =>
                    {
                        out.push_str(o.get("text").and_then(|t| t.as_str()).unwrap_or(""))
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

fn normalize_arguments(args: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let args = match args {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => {
            let s = py_strip(s);
            if s.is_empty() {
                return Ok(vec![]);
            }
            serde_json::from_str::<Value>(s).map_err(|_| anyhow!("tool arguments not valid JSON: {s:?}"))?
        }
        Some(v) => v.clone(),
    };
    match args {
        Value::Object(m) => Ok(m.into_iter().collect()),
        Value::Array(items) => {
            let mut out = vec![];
            for it in items {
                match it {
                    Value::Object(m) => out.extend(m),
                    other => bail!("list argument element must be dict, got {other}"),
                }
            }
            Ok(out)
        }
        other => bail!("unsupported arguments type: {other}"),
    }
}

fn tool_call_segments(tc: &Value) -> Result<Vec<Segment>> {
    let (name, args) = match tc.get("function") {
        Some(f @ Value::Object(_)) => (f.get("name"), f.get("arguments")),
        _ => (tc.get("name"), tc.get("arguments")),
    };
    let name = name.and_then(|n| n.as_str()).unwrap_or("");
    let pairs = normalize_arguments(args)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    Ok(vec![
        Segment { text: format!("{TOOL_CALL_O}\n"), allow_special: true },
        Segment { text: body, allow_special: false },
        Segment { text: TOOL_CALL_C.into(), allow_special: true },
    ])
}

fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>> {
    let Some(Value::Array(ts)) = tools else { return Ok(vec![]) };
    let mut out = vec![];
    for t in ts {
        let Value::Object(o) = t else { bail!("unsupported tool spec: {t}") };
        if o.get("type").and_then(|x| x.as_str()) == Some("function") && o.contains_key("function") {
            out.push(t.clone());
        } else if let Some(f) = o.get("function") {
            let mut m = Map::new();
            m.insert("type".into(), "function".into());
            m.insert("function".into(), f.clone());
            out.push(Value::Object(m));
        } else {
            let mut m = Map::new();
            m.insert("type".into(), "function".into());
            m.insert("function".into(), t.clone());
            out.push(Value::Object(m));
        }
    }
    Ok(out)
}

fn reorder_tool_results(msgs: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(msgs.len());
    let mut index: Vec<(String, usize)> = vec![];
    let mut i = 0;
    let n = msgs.len();
    while i < n {
        let role = msgs[i].get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "assistant" {
            index.clear();
            if let Some(Value::Array(tcs)) = msgs[i].get("tool_calls") {
                for (pos0, tc) in tcs.iter().enumerate() {
                    let Value::Object(o) = tc else { continue };
                    let Some(id) = o.get("id").filter(|v| !v.is_null()) else { continue };
                    let key = py_str(id);
                    if index.iter().any(|(k, _)| *k == key) {
                        continue;
                    }
                    index.push((key, pos0 + 1));
                }
            }
            out.push(msgs[i].clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(msgs[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(usize, usize, Value)> = vec![];
        let mut unresolved = false;
        let mut off = 0;
        while i < n && msgs[i].get("role").and_then(|r| r.as_str()) == Some("tool") {
            let tm = &msgs[i];
            let cid = match tm.get("tool_call_id") {
                Some(v) => Some(v),
                None => tm.get("id"),
            }
            .filter(|v| !v.is_null());
            let matched = cid.and_then(|c| {
                let k = py_str(c);
                index.iter().find(|(kk, _)| *kk == k).map(|x| x.1)
            });
            match matched {
                None => {
                    unresolved = true;
                    run.push((0, off, tm.clone()));
                }
                Some(p) => run.push((p, off, tm.clone())),
            }
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|t| (t.0, t.1));
        }
        out.extend(run.into_iter().map(|t| t.2));
    }
    out
}

/// `Qwen4ChatEncoder.encode(messages, tools, ...)` -> segments (empty segments dropped).
pub fn encode(messages: &[Value], tools: Option<&Value>, opts: &EncodeOptions) -> Result<Vec<Segment>> {
    Ok(encode_with_visuals(messages, tools, opts)?.0)
}

/// Like `encode`, also returning the image/video content parts in the order their pads were emitted.
pub fn encode_with_visuals(messages: &[Value], tools: Option<&Value>, opts: &EncodeOptions) -> Result<(Vec<Segment>, Vec<Value>)> {
    let mut vis: Vec<Value> = vec![];
    let effort = normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)?;
    let preserve = opts.preserve_thinking.unwrap_or(true);
    let mut msgs: Vec<Value> = Vec::with_capacity(messages.len() + 1);
    for m in messages {
        let Value::Object(o) = m else { bail!("message must be an object") };
        let mut o = o.clone();
        if o.get("role").and_then(|r| r.as_str()) == Some("developer") {
            o.insert("role".into(), "system".into());
        }
        let role = o.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            bail!("unsupported message role: {role:?}, expected system, user, assistant, tool");
        }
        if !o.contains_key("reasoning_content") {
            if let Some(r) = o.remove("reasoning") {
                o.insert("reasoning_content".into(), r);
            }
        }
        msgs.push(Value::Object(o));
    }
    if !preserve {
        let last_user = msgs.iter().rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"));
        if let Some(lu) = last_user {
            for m in msgs.iter_mut().take(lu) {
                if m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                    m.as_object_mut().unwrap().insert("reasoning_content".into(), Value::Array(vec![]));
                }
            }
        }
    }
    let mut msgs = reorder_tool_results(msgs);
    let tools_norm = normalize_tools(tools)?;

    let mut sys = Map::new();
    sys.insert("role".into(), "system".into());
    sys.insert("content".into(), format!("Reasoning effort is set to {}.", effort.as_str()).into());
    msgs.insert(0, Value::Object(sys));
    // tools always target msgs[0], which is now a system turn.

    let mut e = Enc { segs: vec![] };
    for (i, m) in msgs.iter().enumerate() {
        match m.get("role").and_then(|r| r.as_str()).unwrap_or("") {
            "system" => {
                e.sp(&format!("{IM_START}system\n"));
                let mut cs = vec![];
                render_content(&mut cs, m.get("content"), &mut vis)?;
                let any_text = cs.iter().any(|s| !s.text.is_empty());
                e.segs.extend(cs);
                if i == 0 && !tools_norm.is_empty() {
                    if any_text {
                        e.sp("\n\n");
                    }
                    e.sp(
                        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                    );
                    for t in &tools_norm {
                        e.dt(&py_json_dumps(t));
                        e.sp("\n");
                    }
                    e.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
                    e.sp(&format!("{TOOL_CALL_O}\n"));
                    e.dt(
                        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                    );
                    e.sp(TOOL_CALL_C);
                }
                e.sp(&format!("{IM_END}\n"));
            }
            "user" => {
                e.sp(&format!("{IM_START}user\n"));
                render_content(&mut e.segs, m.get("content"), &mut vis)?;
                e.sp(&format!("{IM_END}\n"));
            }
            "tool" => {
                e.sp(&format!("{IM_START}tool\n"));
                render_content(&mut e.segs, m.get("content"), &mut vis)?;
                e.sp(&format!("\n{IM_END}\n"));
            }
            "assistant" => {
                e.sp(&format!("{IM_START}assistant\n"));
                let mut block = vec![];
                render_content(&mut block, m.get("content"), &mut vis)?;
                for s in block.iter_mut() {
                    if s.text.is_empty() {
                        continue;
                    }
                    if s.allow_special {
                        break;
                    }
                    s.text = s.text.trim_start_matches(py_space).to_string();
                    if !s.text.is_empty() {
                        break;
                    }
                }
                for s in block.iter_mut().rev() {
                    if s.text.is_empty() {
                        continue;
                    }
                    if s.allow_special {
                        break;
                    }
                    s.text = s.text.trim_end_matches(py_space).to_string();
                    if !s.text.is_empty() {
                        break;
                    }
                }
                let reasoning = reasoning_to_text(m.get("reasoning_content"));
                e.sp(THINK_O);
                e.dt(py_strip(&reasoning));
                e.sp(THINK_C);
                e.segs.extend(block.into_iter().filter(|s| !s.text.is_empty()));
                if let Some(Value::Array(tcs)) = m.get("tool_calls") {
                    for tc in tcs {
                        e.segs.extend(tool_call_segments(tc)?);
                    }
                }
                e.sp(IM_END);
                e.sp("\n");
            }
            _ => unreachable!(),
        }
    }
    if opts.add_generation_prompt {
        e.sp(&format!("{IM_START}assistant\n"));
        e.sp(THINK_O);
        if effort == ReasoningEffort::Off {
            e.sp(THINK_C);
        }
    }
    Ok((e.segs, vis))
}

pub fn render_string(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect()
}

/// Tokenize segments with their own `allow_special` flags.
pub fn to_tokens(segs: &[Segment], codec: &dyn TextCodec) -> Result<Vec<u32>> {
    let mut ids = vec![];
    for s in segs {
        ids.extend(codec.encode(&s.text, s.allow_special)?);
    }
    Ok(ids)
}

/// Whether a prompt produced with `opts` leaves the model inside an open think block.
pub fn generation_starts_in_think(opts: &EncodeOptions) -> Result<bool> {
    Ok(opts.add_generation_prompt && normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)? != ReasoningEffort::Off)
}

/// Parsed `<tool_call>` body: `<function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function>\n`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    /// Ordered (key, value); values parsed as JSON when possible, else kept as strings.
    pub arguments: Map<String, Value>,
}

/// Parse the text between the `<tool_call>` and `</tool_call>` control tokens.
pub fn parse_tool_call_body(inner: &str) -> Option<ParsedToolCall> {
    let s = inner.strip_prefix("\r\n").or_else(|| inner.strip_prefix('\n')).unwrap_or(inner);
    let s = s.strip_prefix("<function=")?;
    let close = s.find('>')?;
    let name = s[..close].to_string();
    let rest = &s[close + 1..];
    let rest = rest.strip_prefix("\r\n").or_else(|| rest.strip_prefix('\n'))?;
    let fend = rest.rfind("</function>")?;
    let body = &rest[..fend];
    let mut arguments = Map::new();
    let mut cur = body;
    while let Some(p) = cur.find("<parameter=") {
        let after = &cur[p + "<parameter=".len()..];
        let Some(kc) = after.find('>') else { break };
        let key = after[..kc].to_string();
        let v0 = &after[kc + 1..];
        let v0 = v0.strip_prefix("\r\n").or_else(|| v0.strip_prefix('\n')).unwrap_or(v0);
        let Some(ve) = v0.find("</parameter>") else { break };
        let mut val = &v0[..ve];
        val = val.strip_suffix("\r\n").or_else(|| val.strip_suffix('\n')).unwrap_or(val);
        let v = serde_json::from_str::<Value>(val).unwrap_or_else(|_| Value::String(val.to_string()));
        arguments.insert(key, v);
        cur = &v0[ve + "</parameter>".len()..];
    }
    Some(ParsedToolCall { name, arguments })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn readme_example_string() {
        let msgs = vec![json!({"role":"user","content":"Write a Python function to merge two sorted linked lists. <think>"})];
        let opts = EncodeOptions { reasoning_effort: Some(ReasoningEffort::High), ..Default::default() };
        let segs = encode(&msgs, Some(&json!([])), &opts).unwrap();
        assert_eq!(
            render_string(&segs),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think><|im_end|>\n<|im_start|>assistant\n<think>"
        );
        // user content is data: <think> inside it must not be special
        let user = segs.iter().find(|s| s.text.contains("merge")).unwrap();
        assert!(!user.allow_special);
    }

    #[test]
    fn py_json_matches_python_conventions() {
        let v: Value = serde_json::from_str(r#"{"b": 1, "a": [1.0, 1e-5, 2.5e20, "x\"y\n", "é", true, null]}"#).unwrap();
        assert_eq!(py_json_dumps(&v), r#"{"b": 1, "a": [1.0, 1e-05, 2.5e+20, "x\"y\n", "é", true, null]}"#);
    }

    #[test]
    fn tool_call_body_roundtrip() {
        let segs = tool_call_segments(&json!({"function":{"name":"get_weather","arguments":"{\"city\": \"Paris\", \"days\": 3}"}})).unwrap();
        let p = parse_tool_call_body(&format!("\n{}", segs[1].text)).unwrap();
        assert_eq!(p.name, "get_weather");
        assert_eq!(p.arguments["city"], json!("Paris"));
        assert_eq!(p.arguments["days"], json!(3));
    }
}
