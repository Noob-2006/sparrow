//! OpenAI-compatible HTTP server (axum): /v1/models, /v1/chat/completions (SSE + JSON),
//! /v1/completions, /metrics, /health.
use crate::chat_template::{self, EncodeOptions, ReasoningEffort};
use crate::engine::{EngineHandle, Finish, GenEvent, GenRequest, RequestStream, SubmitError};
use crate::output::{Delta, OutputConfig};
use crate::sampler::SamplingParams;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub struct ServerConfig {
    pub model_name: String,
    /// Defaults from generation_config.json (overridden per request).
    pub defaults: SamplingParams,
    /// EOS ids (generation_config.json `eos_token_id`); `<|im_end|>` is added for chat.
    pub eos_token_ids: Vec<u32>,
    pub default_encode: EncodeOptions,
}

pub struct AppState {
    pub engine: EngineHandle,
    pub cfg: ServerConfig,
    created: u64,
    seq: AtomicU64,
}

impl AppState {
    pub fn new(engine: EngineHandle, cfg: ServerConfig) -> Arc<Self> {
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        Arc::new(Self { engine, cfg, created, seq: AtomicU64::new(1) })
    }
    fn next_id(&self, prefix: &str) -> String {
        format!("{prefix}-{:x}{:06x}", self.created, self.seq.fetch_add(1, Relaxed))
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/metrics", get(metrics))
        .route("/health", get(|| async { "ok" }))
        .with_state(state)
}

/// Serve until `shutdown` resolves.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, router(state)).with_graceful_shutdown(shutdown).await
}

fn err(status: StatusCode, msg: impl Into<String>, ty: &str) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": ty, "param": null, "code": null}}))).into_response()
}

async fn models(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": st.cfg.model_name, "object": "model", "created": st.created, "owned_by": "moe-engine"}]}))
}

async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], st.engine.metrics.render(&st.cfg.model_name)).into_response()
}

#[derive(Deserialize, Default)]
#[serde(untagged)]
enum StopSpec {
    #[default]
    None,
    One(String),
    Many(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::None => vec![],
            StopSpec::One(s) => vec![s],
            StopSpec::Many(v) => v,
        }
    }
}

#[derive(Deserialize, Default)]
struct SampReq {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopSpec>,
    #[serde(default)]
    stop_token_ids: Vec<u32>,
    ignore_eos: Option<bool>,
    /// moe-engine extension: force speculative decoding on/off for this request.
    speculative: Option<bool>,
    n: Option<usize>,
}

impl SampReq {
    fn params(&self, d: &SamplingParams) -> Result<SamplingParams, String> {
        let mut p = d.clone();
        if let Some(v) = self.temperature {
            if !(0.0..=10.0).contains(&v) {
                return Err("temperature must be in [0, 10]".into());
            }
            p.temperature = v;
        }
        if let Some(v) = self.top_p {
            if !(v > 0.0 && v <= 1.0) {
                return Err("top_p must be in (0, 1]".into());
            }
            p.top_p = v;
        }
        if let Some(v) = self.top_k {
            p.top_k = if v <= 0 { 0 } else { v as usize };
        }
        if let Some(v) = self.min_p {
            p.min_p = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.repetition_penalty {
            if v <= 0.0 {
                return Err("repetition_penalty must be > 0".into());
            }
            p.repetition_penalty = v;
        }
        if let Some(v) = self.presence_penalty {
            p.presence_penalty = v;
        }
        if let Some(v) = self.frequency_penalty {
            p.frequency_penalty = v;
        }
        p.seed = self.seed;
        if self.n.unwrap_or(1) != 1 {
            return Err("only n = 1 is supported".into());
        }
        Ok(p)
    }
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize, Default)]
struct TemplateKwargs {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct ChatReq {
    #[allow(dead_code)]
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Value>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    reasoning_effort: Option<String>,
    chat_template_kwargs: Option<TemplateKwargs>,
    #[serde(flatten)]
    samp: SampReq,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PromptSpec {
    Text(String),
    Texts(Vec<String>),
    Ids(Vec<u32>),
}

#[derive(Deserialize)]
struct CompletionReq {
    #[allow(dead_code)]
    model: Option<String>,
    prompt: PromptSpec,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<usize>,
    #[serde(default)]
    echo: bool,
    #[serde(flatten)]
    samp: SampReq,
}

fn tool_calls_json(tcs: &[chat_template::ParsedToolCall], base_index: usize, ids: &mut Vec<String>, st: &AppState) -> Vec<Value> {
    tcs.iter()
        .enumerate()
        .map(|(i, tc)| {
            let id = st.next_id("call");
            ids.push(id.clone());
            json!({"index": base_index + i, "id": id, "type": "function",
                   "function": {"name": tc.name, "arguments": serde_json::to_string(&tc.arguments).unwrap_or_default()}})
        })
        .collect()
}

fn usage(f: &Finish) -> Value {
    json!({"prompt_tokens": f.prompt_tokens, "completion_tokens": f.completion_tokens,
           "total_tokens": f.prompt_tokens + f.completion_tokens})
}

fn submit(st: &AppState, req: GenRequest) -> Result<RequestStream, Response> {
    st.engine.submit(req).map_err(|e| match e {
        SubmitError::QueueFull => err(StatusCode::SERVICE_UNAVAILABLE, e.to_string(), "server_overloaded"),
        SubmitError::EngineStopped => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string(), "server_error"),
    })
}

fn sse_response(rx: tokio::sync::mpsc::Receiver<String>) -> Response {
    use futures_util::StreamExt;
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx).map(|s| Ok::<_, Infallible>(Event::default().data(s)));
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

async fn chat_completions(State(st): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let req: ChatReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("invalid request: {e}"), "invalid_request_error"),
    };
    let params = match req.samp.params(&st.cfg.defaults) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };
    let mut opts = st.cfg.default_encode.clone();
    opts.add_generation_prompt = true;
    let kw = req.chat_template_kwargs.unwrap_or_default();
    if kw.enable_thinking.is_some() {
        opts.enable_thinking = kw.enable_thinking;
    }
    if kw.preserve_thinking.is_some() {
        opts.preserve_thinking = kw.preserve_thinking;
    }
    if let Some(e) = kw.reasoning_effort.or(req.reasoning_effort) {
        match ReasoningEffort::parse(&e) {
            Ok(e) => opts.reasoning_effort = Some(e),
            Err(e) => return err(StatusCode::BAD_REQUEST, e.to_string(), "invalid_request_error"),
        }
    }
    let codec = st.engine.codec.clone();
    let (prompt, visual_parts) = match chat_template::encode_with_visuals(&req.messages, req.tools.as_ref(), &opts)
        .and_then(|(segs, vis)| Ok((chat_template::to_tokens(&segs, codec.as_ref())?, vis)))
    {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}"), "invalid_request_error"),
    };
    // images / videos: decode + expand placeholders + MRoPE positions (CPU work, off the async threads)
    let (prompt, mm) = if visual_parts.is_empty() {
        (prompt, None)
    } else {
        let Some(vcfg) = st.engine.vision.clone() else {
            return err(StatusCode::BAD_REQUEST, "this server has no vision encoder: image/video content is not supported", "invalid_request_error");
        };
        let c = codec.clone();
        let r = tokio::task::spawn_blocking(move || crate::vision::prompt_from_parts(&prompt, &visual_parts, c.as_ref(), &vcfg)).await;
        match r {
            Ok(Ok(mm)) => (mm.tokens.clone(), Some(Arc::new(mm))),
            Ok(Err(e)) => return err(StatusCode::BAD_REQUEST, format!("{e:#}"), "invalid_request_error"),
            Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string(), "server_error"),
        }
    };

    let starts_in_think = chat_template::generation_starts_in_think(&opts).unwrap_or(false);
    let mut stop_ids = st.cfg.eos_token_ids.clone();
    if let Some(id) = codec.token_id(chat_template::IM_END) {
        stop_ids.push(id);
    }
    stop_ids.extend(&req.samp.stop_token_ids);
    let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(st.engine.cfg.default_max_tokens);
    let g = GenRequest {
        prompt,
        params,
        max_tokens: max_tokens.max(1),
        stop: req.samp.stop.unwrap_or_default().into_vec(),
        stop_token_ids: stop_ids,
        ignore_eos: req.samp.ignore_eos.unwrap_or(false),
        output: OutputConfig { starts_in_think, chat: true, stop: vec![] },
        speculative: req.samp.speculative,
        mm,
    };
    let mut g = g;
    g.output.stop = g.stop.clone();
    let mut rs = match submit(&st, g) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let id = st.next_id("chatcmpl");
    let model = st.cfg.model_name.clone();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);

    if !req.stream {
        let mut acc = Delta::default();
        let mut fin = None;
        while let Some(ev) = rs.rx.recv().await {
            match ev {
                GenEvent::Delta(d) => {
                    acc.reasoning.push_str(&d.reasoning);
                    acc.content.push_str(&d.content);
                    acc.tool_calls.extend(d.tool_calls);
                }
                GenEvent::Done(f) => {
                    fin = Some(f);
                    break;
                }
                GenEvent::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e, "server_error"),
            }
        }
        let Some(fin) = fin else { return err(StatusCode::INTERNAL_SERVER_ERROR, "engine dropped the request", "server_error") };
        let mut msg = json!({"role": "assistant", "content": if acc.content.is_empty() && !acc.tool_calls.is_empty() { Value::Null } else { Value::String(acc.content) }});
        if starts_in_think || !acc.reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(acc.reasoning);
        }
        if !acc.tool_calls.is_empty() {
            let mut ids = vec![];
            let mut tcs = tool_calls_json(&acc.tool_calls, 0, &mut ids, &st);
            for t in &mut tcs {
                t.as_object_mut().unwrap().remove("index");
            }
            msg["tool_calls"] = Value::Array(tcs);
        }
        return Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": fin.reason.as_str(), "logprobs": null}],
            "usage": usage(&fin),
            "moe_stats": {"ttft_s": fin.ttft_s, "decode_tokens_per_s": fin.decode_tps, "acceptance_rate": fin.acceptance_rate, "forwards": fin.forwards}
        }))
        .into_response();
    }

    let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    let st2 = st.clone();
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Value| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": null}]})
            .to_string()
        };
        if tx.send(chunk(json!({"role": "assistant", "content": ""}), Value::Null)).await.is_err() {
            return; // client gone; dropping rs cancels
        }
        let mut n_tools = 0usize;
        let mut ids = vec![];
        while let Some(ev) = rs.rx.recv().await {
            let msg = match ev {
                GenEvent::Delta(d) => {
                    let mut delta = serde_json::Map::new();
                    if !d.reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), Value::String(d.reasoning));
                    }
                    if !d.content.is_empty() {
                        delta.insert("content".into(), Value::String(d.content));
                    }
                    if !d.tool_calls.is_empty() {
                        delta.insert("tool_calls".into(), Value::Array(tool_calls_json(&d.tool_calls, n_tools, &mut ids, &st2)));
                        n_tools += d.tool_calls.len();
                    }
                    chunk(Value::Object(delta), Value::Null)
                }
                GenEvent::Done(f) => {
                    let _ = tx.send(chunk(json!({}), Value::String(f.reason.as_str().into()))).await;
                    if include_usage {
                        let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                                       "choices": [], "usage": usage(&f)});
                        let _ = tx.send(u.to_string()).await;
                    }
                    break;
                }
                GenEvent::Error(e) => {
                    let _ = tx.send(json!({"error": {"message": e, "type": "server_error"}}).to_string()).await;
                    break;
                }
            };
            if tx.send(msg).await.is_err() {
                return; // client disconnected -> rs dropped -> engine cancels
            }
        }
        let _ = tx.send("[DONE]".into()).await;
    });
    sse_response(rx)
}

async fn completions(State(st): State<Arc<AppState>>, body: axum::body::Bytes) -> Response {
    let req: CompletionReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("invalid request: {e}"), "invalid_request_error"),
    };
    let params = match req.samp.params(&st.cfg.defaults) {
        Ok(p) => p,
        Err(e) => return err(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };
    let codec = st.engine.codec.clone();
    let (prompt, prompt_text) = match req.prompt {
        PromptSpec::Text(s) => (codec.encode(&s, true), s),
        PromptSpec::Texts(v) if v.len() == 1 => (codec.encode(&v[0], true), v[0].clone()),
        PromptSpec::Texts(_) => return err(StatusCode::BAD_REQUEST, "batched prompts are not supported", "invalid_request_error"),
        PromptSpec::Ids(ids) => {
            let t = codec.decode(&ids, false);
            (Ok(ids), t)
        }
    };
    let prompt = match prompt {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return err(StatusCode::BAD_REQUEST, "empty prompt", "invalid_request_error"),
        Err(e) => return err(StatusCode::BAD_REQUEST, format!("{e:#}"), "invalid_request_error"),
    };
    let stop = req.samp.stop.unwrap_or_default().into_vec();
    let mut stop_ids = st.cfg.eos_token_ids.clone();
    stop_ids.extend(&req.samp.stop_token_ids);
    let g = GenRequest {
        prompt,
        params,
        max_tokens: req.max_tokens.unwrap_or(16).max(1),
        stop: stop.clone(),
        stop_token_ids: stop_ids,
        ignore_eos: req.samp.ignore_eos.unwrap_or(false),
        output: OutputConfig { starts_in_think: false, chat: false, stop },
        speculative: req.samp.speculative,
        mm: None,
    };
    let mut rs = match submit(&st, g) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let id = st.next_id("cmpl");
    let model = st.cfg.model_name.clone();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if !req.stream {
        let mut text = if req.echo { prompt_text } else { String::new() };
        let mut fin = None;
        while let Some(ev) = rs.rx.recv().await {
            match ev {
                GenEvent::Delta(d) => text.push_str(&d.content),
                GenEvent::Done(f) => {
                    fin = Some(f);
                    break;
                }
                GenEvent::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e, "server_error"),
            }
        }
        let Some(fin) = fin else { return err(StatusCode::INTERNAL_SERVER_ERROR, "engine dropped the request", "server_error") };
        return Json(json!({
            "id": id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": fin.reason.as_str(), "logprobs": null}],
            "usage": usage(&fin)
        }))
        .into_response();
    }
    let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    tokio::spawn(async move {
        let chunk = |text: &str, finish: Value| {
            json!({"id": id, "object": "text_completion", "created": created, "model": model,
                   "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": null}]})
            .to_string()
        };
        if req.echo && tx.send(chunk(&prompt_text, Value::Null)).await.is_err() {
            return;
        }
        while let Some(ev) = rs.rx.recv().await {
            let msg = match ev {
                GenEvent::Delta(d) => chunk(&d.content, Value::Null),
                GenEvent::Done(f) => {
                    let _ = tx.send(chunk("", Value::String(f.reason.as_str().into()))).await;
                    if include_usage {
                        let u = json!({"id": id, "object": "text_completion", "created": created, "model": model, "choices": [], "usage": usage(&f)});
                        let _ = tx.send(u.to_string()).await;
                    }
                    break;
                }
                GenEvent::Error(e) => {
                    let _ = tx.send(json!({"error": {"message": e, "type": "server_error"}}).to_string()).await;
                    break;
                }
            };
            if tx.send(msg).await.is_err() {
                return;
            }
        }
        let _ = tx.send("[DONE]".into()).await;
    });
    sse_response(rx)
}
