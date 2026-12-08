//! End-to-end: real HTTP server on 127.0.0.1:<ephemeral> over the mock model, real HTTP requests.
use moe_serve::chat_template::EncodeOptions;
use moe_serve::engine::{EngineConfig, EngineHandle};
use moe_serve::metrics::Metrics;
use moe_serve::mock::{LogitFn, MockCost, MockLm};
use moe_serve::sampler::SamplingParams;
use moe_serve::server::{AppState, ServerConfig};
use moe_serve::spec::{SpecConfig, SpecLm};
use moe_serve::tokenizer::{ByteCodec, TextCodec};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct Server {
    addr: SocketAddr,
    _shutdown: tokio::sync::oneshot::Sender<()>,
}

fn start(lm: Box<dyn SpecLm>, max_queue: usize) -> Server {
    start_cfg(lm, EngineConfig { spec: SpecConfig::default(), max_queue, default_max_tokens: 512, hinter: None, ..Default::default() })
}

fn start_cfg(lm: Box<dyn SpecLm>, cfg: EngineConfig) -> Server {
    let codec = ByteCodec::default();
    let eos = vec![codec.token_id("<|im_end|>").unwrap(), codec.token_id("<|endoftext|>").unwrap()];
    let codec: Arc<dyn TextCodec> = Arc::new(codec);
    let engine = EngineHandle::start(lm, codec, cfg, Arc::new(Metrics::default()));
    let scfg = ServerConfig {
        model_name: "mock".into(),
        defaults: SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, ..Default::default() },
        eos_token_ids: eos,
        default_encode: EncodeOptions::default(),
    };
    let state = AppState::new(engine, scfg);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let (atx, arx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async move {
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            atx.send(l.local_addr().unwrap()).unwrap();
            moe_serve::server::serve(l, state, async {
                let _ = rx.await;
            })
            .await
            .unwrap();
        });
    });
    Server { addr: arx.recv().unwrap(), _shutdown: tx }
}

struct Resp {
    status: u16,
    headers: String,
    body: String,
}

fn dechunk(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![];
    let mut i = 0;
    while i < raw.len() {
        let Some(nl) = raw[i..].windows(2).position(|w| w == b"\r\n") else { break };
        let len = usize::from_str_radix(std::str::from_utf8(&raw[i..i + nl]).unwrap().trim(), 16).unwrap_or(0);
        i += nl + 2;
        if len == 0 {
            break;
        }
        out.extend_from_slice(&raw[i..(i + len).min(raw.len())]);
        i += len + 2;
    }
    out
}

fn send(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let b = body.map(|b| b.to_string()).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s
}

fn http(addr: SocketAddr, method: &str, path: &str, body: Option<&Value>) -> Resp {
    let mut s = send(addr, method, path, body);
    let mut raw = vec![];
    s.read_to_end(&mut raw).unwrap();
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").expect("http header end");
    let headers = String::from_utf8_lossy(&raw[..split]).to_string();
    let status: u16 = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut body = raw[split + 4..].to_vec();
    if headers.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        body = dechunk(&body);
    }
    Resp { status, headers, body: String::from_utf8(body).unwrap() }
}

fn post(addr: SocketAddr, path: &str, body: Value) -> (u16, Value) {
    let r = http(addr, "POST", path, Some(&body));
    let v = serde_json::from_str(&r.body).unwrap_or(Value::String(r.body.clone()));
    (r.status, v)
}

fn sse_events(body: &str) -> Vec<String> {
    body.split("\n\n")
        .filter_map(|ev| ev.lines().find_map(|l| l.strip_prefix("data:")).map(|d| d.trim_start().to_string()))
        .collect()
}

fn toy(q: f32) -> Box<dyn SpecLm> {
    Box::new(MockLm::toy_chat(q))
}

fn chat_body(extra: Value) -> Value {
    let mut b = json!({"model": "mock", "messages": [{"role": "user", "content": "Tell me about the engine."}], "temperature": 0});
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

#[test]
fn models_health_metrics() {
    let srv = start(toy(0.8), 8);
    let r = http(srv.addr, "GET", "/v1/models", None);
    assert_eq!(r.status, 200);
    let v: Value = serde_json::from_str(&r.body).unwrap();
    assert_eq!(v["data"][0]["id"], "mock");
    assert_eq!(http(srv.addr, "GET", "/health", None).body, "ok");
    let (st, _) = post(srv.addr, "/v1/chat/completions", chat_body(json!({})));
    assert_eq!(st, 200);
    let m = http(srv.addr, "GET", "/metrics", None);
    assert_eq!(m.status, 200);
    assert!(m.headers.contains("text/plain"));
    for key in ["moe_requests_total", "moe_spec_acceptance_rate", "moe_ttft_seconds_avg", "moe_decode_tokens_per_second", "moe_generated_tokens_total"] {
        assert!(m.body.contains(key), "missing {key} in\n{}", m.body);
    }
    let line = m.body.lines().find(|l| l.starts_with("moe_requests_finished_total")).unwrap();
    assert!(line.ends_with(" 1"), "{line}");
}

#[test]
fn chat_nonstream_stream_and_spec_agree() {
    let srv = start(toy(0.8), 8);
    let (st, v) = post(srv.addr, "/v1/chat/completions", chat_body(json!({})));
    assert_eq!(st, 200, "{v}");
    let msg = &v["choices"][0]["message"];
    let content = msg["content"].as_str().unwrap().to_string();
    let reasoning = msg["reasoning_content"].as_str().unwrap().to_string();
    eprintln!("[e2e] reasoning: {reasoning:?}\n[e2e] content: {content:?}\n[e2e] stats: {}", v["moe_stats"]);
    assert!(!content.is_empty() && !reasoning.is_empty());
    assert!(!content.contains("<|im_end|>") && !reasoning.contains("</think>"));
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let u = &v["usage"];
    assert_eq!(u["total_tokens"].as_u64().unwrap(), u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap());
    assert!(v["moe_stats"]["acceptance_rate"].as_f64().unwrap() > 0.3);

    // same request without speculation: identical greedy output
    let (_, v2) = post(srv.addr, "/v1/chat/completions", chat_body(json!({"speculative": false})));
    assert_eq!(v2["choices"][0]["message"]["content"], content.as_str());
    assert_eq!(v2["choices"][0]["message"]["reasoning_content"], reasoning.as_str());
    assert_eq!(v2["usage"], v["usage"]);

    // streaming
    let r = http(srv.addr, "POST", "/v1/chat/completions", Some(&chat_body(json!({"stream": true, "stream_options": {"include_usage": true}}))));
    assert_eq!(r.status, 200);
    assert!(r.headers.contains("text/event-stream"));
    let evs = sse_events(&r.body);
    assert_eq!(evs.last().unwrap(), "[DONE]");
    let chunks: Vec<Value> = evs[..evs.len() - 1].iter().map(|e| serde_json::from_str(e).unwrap()).collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let (mut sc, mut sr) = (String::new(), String::new());
    let mut finish = None;
    for c in &chunks {
        if let Some(ch) = c["choices"].get(0) {
            sc.push_str(ch["delta"]["content"].as_str().unwrap_or(""));
            sr.push_str(ch["delta"]["reasoning_content"].as_str().unwrap_or(""));
            if !ch["finish_reason"].is_null() {
                finish = Some(ch["finish_reason"].clone());
            }
        }
    }
    assert_eq!(sc, content);
    assert_eq!(sr, reasoning);
    assert_eq!(finish.unwrap(), "stop");
    let last = chunks.last().unwrap();
    assert_eq!(last["usage"], v["usage"]);
    assert!(chunks.len() > 10, "streamed in many chunks");

    // thinking off: no reasoning, content directly
    let (_, v3) = post(srv.addr, "/v1/chat/completions", chat_body(json!({"chat_template_kwargs": {"enable_thinking": false}})));
    let m3 = &v3["choices"][0]["message"];
    assert!(m3.get("reasoning_content").is_none() || m3["reasoning_content"] == "");
    assert!(!m3["content"].as_str().unwrap().is_empty());
}

#[test]
fn completions_stop_strings_and_max_tokens() {
    let srv = start(toy(0.8), 8);
    let (st, v) = post(srv.addr, "/v1/completions", json!({"prompt": "The engine", "max_tokens": 24, "temperature": 0}));
    assert_eq!(st, 200, "{v}");
    let text = v["choices"][0]["text"].as_str().unwrap().to_string();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 24);
    assert_eq!(text.len(), 24); // byte tokens
    // stop string taken from the middle of the greedy continuation
    let stop = text[8..11].to_string();
    let (_, v2) = post(srv.addr, "/v1/completions", json!({"prompt": "The engine", "max_tokens": 24, "temperature": 0, "stop": [stop.clone()]}));
    let t2 = v2["choices"][0]["text"].as_str().unwrap();
    assert_eq!(v2["choices"][0]["finish_reason"], "stop");
    assert_eq!(t2, &text[..text.find(&stop).unwrap()]);
    // streaming completions with the same stop
    let r = http(srv.addr, "POST", "/v1/completions", Some(&json!({"prompt": "The engine", "max_tokens": 24, "temperature": 0, "stop": stop, "stream": true})));
    let evs = sse_events(&r.body);
    let mut s = String::new();
    for e in &evs[..evs.len() - 1] {
        let c: Value = serde_json::from_str(e).unwrap();
        s.push_str(c["choices"][0]["text"].as_str().unwrap());
    }
    assert_eq!(s, t2);
    // seeded sampling is reproducible
    let b = json!({"prompt": "The engine", "max_tokens": 40, "temperature": 1.0, "seed": 1234});
    let (_, a1) = post(srv.addr, "/v1/completions", b.clone());
    let (_, a2) = post(srv.addr, "/v1/completions", b);
    assert_eq!(a1["choices"][0]["text"], a2["choices"][0]["text"]);
}

#[test]
fn bad_requests() {
    let srv = start(toy(0.8), 8);
    let r = http(srv.addr, "POST", "/v1/chat/completions", None);
    assert_eq!(r.status, 400);
    let (st, v) = post(srv.addr, "/v1/chat/completions", json!({"messages": [{"role": "robot", "content": "x"}]}));
    assert_eq!(st, 400);
    assert!(v["error"]["message"].as_str().unwrap().contains("role"));
    let (st, _) = post(srv.addr, "/v1/chat/completions", chat_body(json!({"temperature": -1})));
    assert_eq!(st, 400);
    let (st, _) = post(srv.addr, "/v1/chat/completions", chat_body(json!({"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}})));
    assert_eq!(st, 400);
}

#[test]
fn cancellation_on_disconnect_and_queueing() {
    let mut m = MockLm::toy_chat(0.8);
    m.cost = MockCost { forward: Duration::from_millis(5), per_token: Duration::ZERO, mtp: Duration::ZERO };
    let srv = start(Box::new(m), 8);
    // long streaming request (ignore_eos) -> read a few chunks -> disconnect
    let body = chat_body(json!({"stream": true, "max_tokens": 5000, "ignore_eos": true}));
    let mut s = send(srv.addr, "POST", "/v1/chat/completions", Some(&body));
    let mut buf = vec![0u8; 4096];
    let mut got = 0;
    let t = Instant::now();
    while got < 3 {
        let n = s.read(&mut buf).unwrap();
        assert!(n > 0);
        got += String::from_utf8_lossy(&buf[..n]).matches("data:").count();
    }
    drop(s);
    // the engine must notice and stop well before 5000 tokens (5000 * 5ms / ~2.5 tok per fwd = 10 s)
    let metrics = loop {
        let m = http(srv.addr, "GET", "/metrics", None).body;
        if m.lines().any(|l| l.starts_with("moe_requests_cancelled_total") && !l.ends_with(" 0")) {
            break m;
        }
        assert!(t.elapsed() < Duration::from_secs(8), "request was not cancelled:\n{m}");
        std::thread::sleep(Duration::from_millis(20));
    };
    let gen_line = metrics.lines().find(|l| l.starts_with("moe_generated_tokens_total")).unwrap();
    let ntok: u64 = gen_line.rsplit(' ').next().unwrap().parse().unwrap();
    assert!(ntok < 2000, "generated {ntok} tokens after disconnect");
    eprintln!("[e2e] cancelled after {ntok} tokens, {:.0} ms", t.elapsed().as_secs_f64() * 1e3);

    // 4 concurrent requests are queued and all complete (batch 1, FIFO)
    let addr = srv.addr;
    let hs: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || post(addr, "/v1/completions", json!({"prompt": format!("The {i}"), "max_tokens": 30, "temperature": 0})))
        })
        .collect();
    for h in hs {
        let (st, v) = h.join().unwrap();
        assert_eq!(st, 200, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 30);
    }
}

#[test]
fn queue_full_is_rejected() {
    let mut m = MockLm::toy_chat(0.8);
    m.cost = MockCost { forward: Duration::from_millis(20), per_token: Duration::ZERO, mtp: Duration::ZERO };
    // one live request at a time (max_batch 1), queue of 1: of 4 simultaneous requests some get 503
    let srv = start_cfg(Box::new(m), EngineConfig { max_queue: 1, default_max_tokens: 512, max_batch: 1, ..Default::default() });
    let addr = srv.addr;
    let hs: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(move || post(addr, "/v1/completions", json!({"prompt": "x", "max_tokens": 20, "temperature": 0, "speculative": false}))))
        .collect();
    let codes: Vec<u16> = hs.into_iter().map(|h| h.join().unwrap().0).collect();
    assert!(codes.contains(&200), "{codes:?}");
    assert!(codes.contains(&503), "{codes:?}");
}

/// Scripted model: after the generation prompt's `<think>`, emits a fixed token script.
fn scripted(script: Vec<u32>) -> Box<dyn SpecLm> {
    let vocab = ByteCodec::vocab();
    let f: LogitFn = Arc::new(move |ctx: &[u32]| {
        let mut l = vec![0.0f32; vocab];
        let start = ctx.iter().rposition(|&t| t == 258).map(|p| p + 1).unwrap_or(ctx.len());
        let n = ctx.len() - start;
        let t = script.get(n).copied().unwrap_or(257);
        l[t as usize] = 50.0;
        l
    });
    Box::new(MockLm::new(vocab, f, 0.9))
}

#[test]
fn tool_calls_are_parsed() {
    let c = ByteCodec::default();
    let script = c
        .encode(
            "I should call the tool.</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true,
        )
        .unwrap();
    let srv = start(scripted(script), 4);
    let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
    let (st, v) = post(srv.addr, "/v1/chat/completions", chat_body(json!({"tools": tools})));
    assert_eq!(st, 200, "{v}");
    let ch = &v["choices"][0];
    assert_eq!(ch["finish_reason"], "tool_calls");
    assert_eq!(ch["message"]["reasoning_content"], "I should call the tool.");
    assert_eq!(ch["message"]["content"], "Checking.");
    let tc = &ch["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Paris", "days": 3}));
    // streaming emits a tool_calls delta
    let r = http(srv.addr, "POST", "/v1/chat/completions", Some(&chat_body(json!({"tools": tools, "stream": true}))));
    let evs = sse_events(&r.body);
    assert!(evs.iter().any(|e| e.contains("\"tool_calls\"") && e.contains("get_weather")));
    assert!(evs.iter().any(|e| e.contains("\"finish_reason\":\"tool_calls\"")));
}

/// Round 3: with continuous batching the queue limit still applies to requests that wait for a batch slot.
#[test]
fn queue_full_with_batching() {
    let mut m = MockLm::toy_chat(0.8);
    m.cost = MockCost { forward: Duration::from_millis(20), per_token: Duration::ZERO, mtp: Duration::ZERO };
    let srv = start_cfg(Box::new(m), EngineConfig { max_queue: 1, default_max_tokens: 512, max_batch: 2, ..Default::default() });
    let addr = srv.addr;
    let hs: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(move || post(addr, "/v1/completions", json!({"prompt": "x", "max_tokens": 20, "temperature": 0, "speculative": false}))))
        .collect();
    let codes: Vec<u16> = hs.into_iter().map(|h| h.join().unwrap().0).collect();
    eprintln!("[e2e] 8 requests, max_batch 2, max_queue 1: {codes:?}");
    assert!(codes.iter().filter(|&&c| c == 200).count() >= 2, "{codes:?}");
    assert!(codes.contains(&503), "{codes:?}");
}

/// Round 3: N concurrent requests decode together (continuous batching): every greedy output equals the
/// output of the same request alone, requests join while others decode (staggered starts, chunked prefill),
/// a cancelled stream leaves the others intact, and the batch is much faster than one request at a time.
#[test]
fn continuous_batching_concurrent_requests() {
    let mk = || {
        let mut m = MockLm::toy_chat(0.8);
        m.cost = MockCost { forward: Duration::from_millis(15), per_token: Duration::from_micros(200), mtp: Duration::from_millis(1) };
        Box::new(m) as Box<dyn SpecLm>
    };
    let prompts: Vec<String> = (0..6).map(|i| format!("Request number {i} says hello and {}", "more ".repeat(i * 3))).collect();
    let body = |p: &str| json!({"prompt": p, "max_tokens": 40, "temperature": 0, "ignore_eos": true, "speculative": false});
    // reference: one at a time (max_batch 1)
    let solo = start_cfg(mk(), EngineConfig { max_queue: 16, default_max_tokens: 512, max_batch: 1, ..Default::default() });
    let t = Instant::now();
    let want: Vec<String> = prompts.iter().map(|p| {
        let (st, v) = post(solo.addr, "/v1/completions", body(p));
        assert_eq!(st, 200, "{v}");
        v["choices"][0]["text"].as_str().unwrap().to_string()
    }).collect();
    let t_solo = t.elapsed().as_secs_f64();
    // batched: staggered concurrent requests + one stream that is cancelled early
    let srv = start_cfg(mk(), EngineConfig { max_queue: 16, default_max_tokens: 512, max_batch: 8, prefill_chunk: 64, ..Default::default() });
    let addr = srv.addr;
    let cancel_body = chat_body(json!({"stream": true, "max_tokens": 5000, "ignore_eos": true}));
    let mut cs = send(addr, "POST", "/v1/chat/completions", Some(&cancel_body));
    let t = Instant::now();
    let hs: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let b = body(p);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(30 * i as u64));
                post(addr, "/v1/completions", b)
            })
        })
        .collect();
    let mut buf = vec![0u8; 4096];
    let mut got = 0;
    while got < 3 {
        let n = cs.read(&mut buf).unwrap();
        assert!(n > 0);
        got += String::from_utf8_lossy(&buf[..n]).matches("data:").count();
    }
    drop(cs);
    for (i, h) in hs.into_iter().enumerate() {
        let (st, v) = h.join().unwrap();
        assert_eq!(st, 200, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 40);
        assert_eq!(v["choices"][0]["text"].as_str().unwrap(), want[i], "request {i} differs from its solo output");
    }
    let t_batch = t.elapsed().as_secs_f64();
    let m = http(addr, "GET", "/metrics", None).body;
    let cancelled = m.lines().find(|l| l.starts_with("moe_requests_cancelled_total")).unwrap().to_string();
    eprintln!("[e2e] 6 requests x 40 tokens: one at a time {t_solo:.2}s, continuous batching {t_batch:.2}s; {cancelled}");
    assert!(!cancelled.ends_with(" 0"), "{cancelled}");
    assert!(t_batch < 0.6 * t_solo, "batching gave no speed-up: {t_batch:.2}s vs {t_solo:.2}s");
}

/// Round 3b: prompts that wait together are prefilled in one multi-sequence pass (`SpecLm::forward_prefill_multi`):
/// same outputs as one-at-a-time prefill, and a burst of long prompts gets its first tokens much sooner.
#[test]
fn batched_prefill_of_waiting_prompts() {
    let mk = |rows: usize| {
        let mut m = MockLm::toy_chat(0.8);
        m.cost = MockCost { forward: Duration::from_millis(60), per_token: Duration::from_micros(20), mtp: Duration::from_millis(1) };
        m.prefill_rows = rows;
        Box::new(m) as Box<dyn SpecLm>
    };
    let prompts: Vec<String> = (0..6).map(|i| format!("Prompt {i}: {}", "long context words ".repeat(20 + 7 * i))).collect();
    let body = |p: &str| json!({"prompt": p, "max_tokens": 12, "temperature": 0, "ignore_eos": true, "speculative": false});
    let run = |rows: usize, chunk: usize| {
        let srv = start_cfg(mk(rows), EngineConfig { max_queue: 16, default_max_tokens: 512, max_batch: 8, prefill_chunk: chunk, ..Default::default() });
        let addr = srv.addr;
        let t = Instant::now();
        let hs: Vec<_> = prompts.iter().map(|p| {
            let b = body(p);
            std::thread::spawn(move || post(addr, "/v1/completions", b))
        }).collect();
        let out: Vec<String> = hs.into_iter().map(|h| {
            let (st, v) = h.join().unwrap();
            assert_eq!(st, 200, "{v}");
            assert_eq!(v["usage"]["completion_tokens"], 12);
            v["choices"][0]["text"].as_str().unwrap().to_string()
        }).collect();
        (out, t.elapsed().as_secs_f64())
    };
    let (want, t_one) = run(0, 0);
    let (got, t_multi) = run(8192, 0);
    assert_eq!(got, want, "batched prefill changed the outputs");
    // small pass budget: prompts split over several passes / chunks, still the same outputs
    let (got2, _) = run(300, 128);
    assert_eq!(got2, want, "chunked batched prefill changed the outputs");
    eprintln!("[e2e] 6 long prompts at once: one prefill at a time {t_one:.2}s, batched prefill {t_multi:.2}s");
    assert!(t_multi < 0.75 * t_one, "batched prefill gave no speed-up: {t_multi:.2}s vs {t_one:.2}s");
}
