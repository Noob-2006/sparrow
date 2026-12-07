//! Images/videos through the server.
//! * `layout_matches_hf_processor`: chat template + placeholder expansion + MRoPE positions with the REAL
//!   tokenizer vs HF `Qwen4VLProcessor` + `get_rope_index` (fixture crates/moe-vision/tests/data/rope.json,
//!   written by crates/moe-vision/scripts/hf_reference.py `rope`). Hard-failing.
//! * `server_image_video_e2e`: HTTP request with a data-URL PNG image and a 4-frame video -> mock
//!   VisionEncoder -> recording mock CausalLm; checks the exact `forward_mm` input (tokens, embedding row
//!   placement, rope positions) and the explicit MRoPE positions of every decode / verify forward.
use moe_api::{CausalLm, DevPtr, DeviceBuffer, ExpertId, ForwardOut, Hidden, MmInput, SeqId, Stream, TextConfig, VisionEncoder, VisualEmbeds, VisualInput};
use moe_serve::chat_template::{self, EncodeOptions, ReasoningEffort};
use moe_serve::engine::{EngineConfig, EngineHandle, VisionSetup};
use moe_serve::metrics::Metrics;
use moe_serve::sampler::SamplingParams;
use moe_serve::server::{AppState, ServerConfig};
use moe_serve::spec::{SpecConfig, SpecLm};
use moe_serve::tokenizer::{ByteCodec, HfCodec, TextCodec};
use moe_serve::vision::{self, Visual, VisionPromptConfig};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

fn model_dir() -> String {
    std::env::var("MOE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/Qwen4-35B-A3B-FP8").into())
}

// ───────────────────────────── layout vs HF ─────────────────────────────

#[test]
fn layout_matches_hf_processor() {
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/../moe-vision/tests/data/rope.json");
    let cases: Value = serde_json::from_str(&std::fs::read_to_string(fixture).expect("rope.json fixture")).unwrap();
    let codec = HfCodec::from_model_dir(model_dir()).expect("real tokenizer (tokenizer-compat/tokenizer.json) needed");
    let vcfg = VisionPromptConfig::from_model_dir(model_dir()).expect("model config.json");
    for c in cases.as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let o = &c["opts"];
        let opts = EncodeOptions {
            add_generation_prompt: o["add_generation_prompt"].as_bool().unwrap_or(true),
            enable_thinking: o["enable_thinking"].as_bool(),
            reasoning_effort: o["reasoning_effort"].as_str().map(|s| ReasoningEffort::parse(s).unwrap()),
            preserve_thinking: None,
        };
        let msgs: Vec<Value> = serde_json::from_value(c["messages"].clone()).unwrap();
        let (segs, parts) = chat_template::encode_with_visuals(&msgs, None, &opts).unwrap();
        let base = chat_template::to_tokens(&segs, &codec).unwrap();
        let want_base: Vec<u32> = serde_json::from_value(c["base_ids"].clone()).unwrap();
        assert_eq!(base, want_base, "{name}: chat template ids");
        // visuals of the fixture's sizes (pixel content does not affect the layout)
        let visuals: Vec<Visual> = parts
            .iter()
            .map(|p| {
                let s = p["size"].as_array().unwrap();
                let (w, h) = (s[0].as_u64().unwrap() as u32, s[1].as_u64().unwrap() as u32);
                let n = p.get("video").and_then(Value::as_array).map(|v| v.len()).unwrap_or(1);
                let frames = vec![vec![0u8; (w * h * 3) as usize]; n];
                Visual { input: VisualInput { width: w, height: h, frames }, fps: p["fps"].as_f64().unwrap_or(2.0) }
            })
            .collect();
        let mm = vision::build_mm_prompt(&base, visuals, &codec, &vcfg).unwrap();
        let want_ids: Vec<u32> = serde_json::from_value(c["ids"].clone()).unwrap();
        assert_eq!(mm.tokens.len(), want_ids.len(), "{name}: expanded length");
        assert_eq!(mm.tokens, want_ids, "{name}: expanded ids");
        let want_pos: Vec<Vec<i64>> = serde_json::from_value(c["positions"].clone()).unwrap();
        for (i, p) in mm.rope_pos.iter().enumerate() {
            for a in 0..3 {
                assert_eq!(p[a], want_pos[a][i], "{name}: token {i} axis {a}");
            }
        }
        assert_eq!(mm.rope_delta, c["delta"].as_i64().unwrap(), "{name}: rope delta");
        let grids: Vec<[usize; 3]> = c["visuals"].as_array().unwrap().iter().map(|v| serde_json::from_value(v["grid"].clone()).unwrap()).collect();
        assert_eq!(mm.visuals.iter().map(|v| v.grid).collect::<Vec<_>>(), grids, "{name}: grids");
        println!("{name}: {} -> {} tokens, {} visual(s), delta {}: ids + positions identical to HF", base.len(), mm.tokens.len(), grids.len(), mm.rope_delta);
    }
}

// ───────────────────────────── mocks ─────────────────────────────

const HID: usize = 8;

/// Mock vision encoder: row r of the k-th encoded visual = bf16 words [k, r, w, h, 0...] (raw u16).
struct MockEncoder {
    calls: Arc<Mutex<Vec<(u32, u32, usize)>>>,
    proc: moe_vision::ProcessorConfig,
}

impl VisionEncoder for MockEncoder {
    fn num_tokens(&self, w: u32, h: u32, frames: usize) -> usize {
        let g = moe_vision::preprocess::grid_for(w as usize, h as usize, frames, &self.proc).unwrap();
        g.iter().product::<usize>() / 4
    }
    fn encode(&mut self, input: &VisualInput, stream: &Stream) -> anyhow::Result<VisualEmbeds> {
        let g = moe_vision::preprocess::grid_for(input.width as usize, input.height as usize, input.frames.len(), &self.proc)?;
        let k = {
            let mut c = self.calls.lock();
            c.push((input.width, input.height, input.frames.len()));
            c.len() as u16 - 1
        };
        let n = g.iter().product::<usize>() / 4;
        let mut words = vec![0u16; n * HID];
        for r in 0..n {
            words[r * HID..r * HID + 4].copy_from_slice(&[k, r as u16, input.width as u16, input.height as u16]);
        }
        let buf = DeviceBuffer::new(words.len() * 2)?;
        buf.upload(bytemuck_bytes(&words), stream)?;
        Ok(VisualEmbeds { grid_thw: [g[0] as u32, (g[1] / 2) as u32, (g[2] / 2) as u32], embeds: buf })
    }
}

fn bytemuck_bytes(w: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 2) }
}

#[derive(Debug, Clone)]
struct MmCall {
    cache_index: usize,
    tokens: Vec<u32>,
    /// (token offset, rows as raw bf16 words)
    embeds: Vec<(usize, Vec<Vec<u16>>)>,
    rope_pos: Option<Vec<[i64; 3]>>,
    all_logits: bool,
}

#[derive(Default)]
struct Rec {
    mm: Vec<MmCall>,
    plain: Vec<(usize, Vec<u32>)>,
}

/// Recording CausalLm: answers with a fixed script after the prompt (greedy), MTP drafts are exact.
struct RecLm {
    hid: usize,
    cfg: TextConfig,
    seqs: HashMap<SeqId, (Vec<u32>, usize)>,
    next: SeqId,
    rec: Arc<Mutex<Rec>>,
    reply: Vec<u32>,
    stream: Stream,
}

impl RecLm {
    fn script_logits(&self, seq: &(Vec<u32>, usize), abs_pos: usize) -> Vec<f32> {
        // logits predicting the token at absolute position abs_pos
        let i = abs_pos.saturating_sub(seq.1);
        let t = *self.reply.get(i).unwrap_or(self.reply.last().unwrap());
        let mut l = vec![0f32; self.cfg.vocab_size];
        l[t as usize] = 10.0;
        l
    }
    fn run(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> anyhow::Result<ForwardOut> {
        let s = self.seqs.get_mut(&seq).ok_or_else(|| anyhow::anyhow!("bad seq"))?;
        if s.0.is_empty() {
            s.1 = tokens.len();
        }
        s.0.extend_from_slice(tokens);
        let s = self.seqs[&seq].clone();
        let len = s.0.len();
        let rows: Vec<usize> = if all_logits { (len - tokens.len()..len).collect() } else { vec![len - 1] };
        let mut logits = vec![];
        for &p in &rows {
            logits.extend(self.script_logits(&s, p + 1));
        }
        // fake hidden pointer encodes the position of row 0 (rows are hidden_size*2 bytes apart)
        let ptr = DevPtr((rows[0] * self.hid * 2) as u64 + (1 << 40));
        Ok(ForwardOut { logits, n_out: rows.len(), last_hidden: Hidden { ptr, n_tokens: rows.len(), dim: self.hid } })
    }
}

impl CausalLm for RecLm {
    fn config(&self) -> &TextConfig {
        &self.cfg
    }
    fn new_seq(&mut self) -> anyhow::Result<SeqId> {
        self.next += 1;
        self.seqs.insert(self.next, (vec![], 0));
        Ok(self.next)
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }
    fn forward(&mut self, seq: SeqId, tokens: &[u32], all_logits: bool) -> anyhow::Result<ForwardOut> {
        let ci = self.seq_len(seq);
        self.rec.lock().plain.push((ci, tokens.to_vec()));
        self.run(seq, tokens, all_logits)
    }
    fn forward_mm(&mut self, seq: SeqId, input: &MmInput<'_>, all_logits: bool) -> anyhow::Result<ForwardOut> {
        let mut embeds = vec![];
        for (off, h) in &input.embeds {
            let hid = self.hid;
            assert_eq!(h.dim, hid);
            let mut raw = vec![0u8; h.n_tokens * hid * 2];
            moe_api::cuda::memcpy_d2h(raw.as_mut_ptr(), h.ptr, raw.len(), &self.stream)?;
            self.stream.synchronize()?;
            let w: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            embeds.push((*off, w.chunks_exact(hid).map(|r| r.to_vec()).collect()));
        }
        let call = MmCall {
            cache_index: self.seq_len(seq),
            tokens: input.tokens.to_vec(),
            embeds,
            rope_pos: input.rope_pos.map(|p| p.to_vec()),
            all_logits,
        };
        self.rec.lock().mm.push(call);
        self.run(seq, input.tokens, all_logits)
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> anyhow::Result<()> {
        self.seqs.get_mut(&seq).unwrap().0.truncate(len);
        Ok(())
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map(|s| s.0.len()).unwrap_or(0)
    }
    fn mtp_draft(&mut self, seq: SeqId, hidden: &Hidden, _next: u32) -> anyhow::Result<Vec<f32>> {
        let pos = ((hidden.ptr.0 - (1 << 40)) as usize) / (self.hid * 2);
        let s = self.seqs[&seq].clone();
        Ok(self.script_logits(&s, pos + 2))
    }
    fn hint_experts(&mut self, _h: &[(ExpertId, f32)]) {}
}
impl SpecLm for RecLm {}

// ───────────────────────────── HTTP helpers ─────────────────────────────

struct Server {
    addr: SocketAddr,
    _shutdown: tokio::sync::oneshot::Sender<()>,
}

fn start(lm: Box<dyn SpecLm>, codec: ByteCodec, vision: Option<VisionSetup>) -> Server {
    let eos = vec![codec.token_id("<|im_end|>").unwrap()];
    let codec: Arc<dyn TextCodec> = Arc::new(codec);
    let cfg = EngineConfig { spec: SpecConfig { adaptive: false, ..Default::default() }, max_queue: 8, default_max_tokens: 64, hinter: None, ..Default::default() };
    let engine = EngineHandle::start_with_vision(lm, codec, cfg, Arc::new(Metrics::default()), vision);
    let scfg = ServerConfig {
        model_name: "mock".into(),
        defaults: SamplingParams { temperature: 0.0, ..Default::default() },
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

fn post(addr: SocketAddr, body: &Value) -> (u16, Value) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let b = body.to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = vec![];
    s.read_to_end(&mut raw).unwrap();
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let headers = String::from_utf8_lossy(&raw[..split]).to_string();
    let status: u16 = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = String::from_utf8_lossy(&raw[split + 4..]).to_string();
    (status, serde_json::from_str(&body).unwrap_or(Value::String(body)))
}

/// Shutting the server down lets the detached engine thread free its CUDA objects while the test process
/// may already be exiting; a cudaFree racing the static cudart teardown can crash the process after all
/// tests passed (seen as 0xC0000374). Tests with GPU state therefore keep their server alive until exit.
fn keep_until_exit(srv: Server) {
    std::mem::forget(srv);
}

fn png_data_url(w: u32, h: u32, seed: u8) -> String {
    use base64::Engine;
    let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x as u8).wrapping_add(seed), (y as u8).wrapping_mul(3), seed]));
    let mut bytes = std::io::Cursor::new(vec![]);
    img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes.into_inner()))
}

// ───────────────────────────── e2e ─────────────────────────────

#[test]
fn server_image_video_e2e() {
    moe_api::cuda::set_device(0).unwrap();
    let codec = ByteCodec::with_vision();
    let vocab = codec.vocab_size();
    let rec = Arc::new(Mutex::new(Rec::default()));
    let enc_calls = Arc::new(Mutex::new(vec![]));
    let reply: Vec<u32> = "OK!".bytes().map(u32::from).chain([codec.token_id("<|im_end|>").unwrap()]).collect();
    let lm = RecLm {
        hid: HID,
        cfg: moe_serve::mock::mock_text_config(vocab, HID),
        seqs: HashMap::new(),
        next: 0,
        rec: rec.clone(),
        reply: reply.clone(),
        stream: Stream::new().unwrap(),
    };
    let vcfg = VisionPromptConfig::default();
    let enc = MockEncoder { calls: enc_calls.clone(), proc: vcfg.proc };
    let srv = start(Box::new(lm), ByteCodec::with_vision(), Some(VisionSetup { encoder: Box::new(enc), prompt: vcfg.clone() }));

    let img = png_data_url(100, 80, 1);
    let frames: Vec<String> = (0..4).map(|i| png_data_url(64, 48, 10 + i)).collect();
    let content = json!([
        {"type": "text", "text": "Look:"},
        {"type": "image_url", "image_url": {"url": img}},
        {"type": "text", "text": "and the clip"},
        {"type": "video", "video": frames, "fps": 1.0}
    ]);
    let messages = json!([{"role": "user", "content": content}]);

    // expected layout (independently of the server: template -> base ids -> expansion -> get_rope_index)
    let (segs, parts) = chat_template::encode_with_visuals(messages.as_array().unwrap(), None, &EncodeOptions { enable_thinking: Some(false), ..Default::default() }).unwrap();
    let base = chat_template::to_tokens(&segs, &codec).unwrap();
    let exp = vision::prompt_from_parts(&base, &parts, &codec, &vcfg).unwrap();
    let (img_pad, vid_pad) = (codec.token_id("<|image_pad|>").unwrap(), codec.token_id("<|video_pad|>").unwrap());
    let (vs, ve) = (codec.token_id("<|vision_start|>").unwrap(), codec.token_id("<|vision_end|>").unwrap());
    // image 100x80 -> smart resize (min_pixels 65536) -> grid [1, 16, 18]? computed by moe-vision; check its shape:
    let gi = exp.visuals[0].grid;
    let gv = exp.visuals[1].grid;
    assert_eq!(gv[0], 2, "4 frames -> 2 temporal groups");
    let n_img = gi[1] * gi[2] / 4;
    let n_grp = gv[1] * gv[2] / 4;
    assert_eq!(exp.tokens.iter().filter(|&&t| t == img_pad).count(), n_img);
    assert_eq!(exp.tokens.iter().filter(|&&t| t == vid_pad).count(), 2 * n_grp);
    // video text: "<0.5 seconds>" for frames (0,1) at 1 fps and "<2.5 seconds>" for (2,3)
    let text = codec.decode(&exp.tokens, false);
    assert!(text.contains("<0.5 seconds><|vision_start|>") && text.contains("<2.5 seconds><|vision_start|>"), "{text}");
    assert!(text.contains(&format!("Look:<|vision_start|>{}<|vision_end|>and the clip<|vision_start|><0.5 seconds>", "<|image_pad|>".repeat(n_img))));

    for speculative in [false, true] {
        rec.lock().mm.clear();
        rec.lock().plain.clear();
        let body = json!({"model": "mock", "messages": messages, "temperature": 0, "max_tokens": 16, "speculative": speculative, "chat_template_kwargs": {"enable_thinking": false}});
        let (st, v) = post(srv.addr, &body);
        assert_eq!(st, 200, "{v}");
        assert_eq!(v["choices"][0]["message"]["content"], "OK!", "{v}");
        assert_eq!(v["usage"]["prompt_tokens"], exp.tokens.len());
        let r = rec.lock();
        assert!(r.plain.is_empty(), "after a multimodal prefill every forward must carry explicit MRoPE positions: {:?}", r.plain);
        // 1. prefill
        let pre = &r.mm[0];
        assert_eq!(pre.cache_index, 0);
        assert!(!pre.all_logits);
        assert_eq!(pre.tokens, exp.tokens, "prefill tokens");
        assert_eq!(pre.rope_pos.as_ref().unwrap(), &exp.rope_pos, "prefill rope positions");
        // embeddings: every placeholder gets exactly one row, in order, from the right visual
        let mut covered = vec![None; pre.tokens.len()];
        for (off, rows) in &pre.embeds {
            for (j, kr) in rows.iter().enumerate() {
                assert!(covered[off + j].is_none(), "token {} covered twice", off + j);
                covered[off + j] = Some([kr[0], kr[1]]);
            }
        }
        let (mut ri, mut rv) = (0u16, 0u16);
        let k0 = enc_calls.lock().len() as u16 - 2; // the two encodes of this request
        for (i, &t) in pre.tokens.iter().enumerate() {
            match covered[i] {
                Some([k, row]) if t == img_pad => {
                    assert_eq!((k, row), (k0, ri), "image pad {i}");
                    ri += 1;
                }
                Some([k, row]) if t == vid_pad => {
                    assert_eq!((k, row), (k0 + 1, rv), "video pad {i}");
                    rv += 1;
                }
                Some(_) => panic!("embedding row placed on non-placeholder token {i} ({t})"),
                None => assert!(t != img_pad && t != vid_pad, "placeholder {i} without embedding"),
            }
        }
        assert_eq!((ri as usize, rv as usize), (n_img, 2 * n_grp));
        assert_eq!(pre.embeds.len(), 1 + 2, "one span for the image, one per video frame group");
        // vision_start/end bracket every placeholder run
        for (off, rows) in &pre.embeds {
            assert_eq!(pre.tokens[off - 1], vs);
            assert_eq!(pre.tokens[off + rows.len()], ve);
        }
        // 2. decode / verify steps: no embeddings, positions = cache index + delta on all axes
        assert!(r.mm.len() >= 2);
        for c in &r.mm[1..] {
            assert!(c.embeds.is_empty());
            let p = c.rope_pos.as_ref().expect("decode positions");
            for (j, q) in p.iter().enumerate() {
                let e = (c.cache_index + j) as i64 + exp.rope_delta;
                assert_eq!(*q, [e, e, e], "decode token at cache index {}", c.cache_index + j);
            }
            assert_eq!(c.all_logits, speculative);
        }
        println!(
            "speculative={speculative}: prompt {} tokens (image {n_img}, video 2x{n_grp}), delta {}, {} forward_mm calls, content {:?}",
            exp.tokens.len(),
            exp.rope_delta,
            r.mm.len(),
            v["choices"][0]["message"]["content"]
        );
    }
    let calls = enc_calls.lock().clone();
    assert_eq!(&calls[..2], &[(100, 80, 1), (64, 48, 4)]);

    // malformed visual -> 400, server keeps working
    let bad = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]});
    let (st, v) = post(srv.addr, &bad);
    assert_eq!(st, 400, "{v}");
    let one = json!({"messages": [{"role": "user", "content": [{"type": "video", "video": [png_data_url(32, 32, 0)]}]}]});
    assert_eq!(post(srv.addr, &one).0, 400);
    let mixed = json!({"messages": [{"role": "user", "content": [{"type": "video", "video": [png_data_url(32, 32, 0), png_data_url(40, 32, 0)]}]}]});
    assert_eq!(post(srv.addr, &mixed).0, 400);
    // text-only requests still use the plain path
    rec.lock().plain.clear();
    let (st, v) = post(srv.addr, &json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}));
    assert_eq!(st, 200, "{v}");
    assert!(!rec.lock().plain.is_empty());
    keep_until_exit(srv);
}

#[test]
fn image_without_vision_encoder_is_rejected() {
    let codec = ByteCodec::with_vision();
    let lm = moe_serve::mock::MockLm::hash(codec.vocab_size(), 0.8);
    let srv = start(Box::new(lm), codec, None);
    let body = json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png_data_url(16, 16, 0)}}]}]});
    let (st, v) = post(srv.addr, &body);
    assert_eq!(st, 400);
    assert!(v["error"]["message"].as_str().unwrap().contains("vision"), "{v}");
}

#[test]
fn visual_part_formats() {
    let dir = std::env::temp_dir().join(format!("moe_vis_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.png");
    image::RgbImage::from_pixel(20, 10, image::Rgb([1, 2, 3])).save(&path).unwrap();
    let url = png_data_url(20, 10, 0);
    let p = path.to_string_lossy().to_string();
    for part in [
        json!({"type": "image_url", "image_url": {"url": url}}),
        json!({"type": "image_url", "image_url": url}),
        json!({"type": "image", "image": p}),
        json!({"type": "image", "image": format!("file://{p}")}),
        json!({"type": "image", "path": p}),
    ] {
        let v = vision::parse_visual_part(&part, 2.0).unwrap();
        assert_eq!((v.input.width, v.input.height, v.input.frames.len()), (20, 10, 1), "{part}");
    }
    let v = vision::parse_visual_part(&json!({"type": "image", "image": p}), 2.0).unwrap();
    assert_eq!(&v.input.frames[0][..3], &[1, 2, 3]);
    for part in [
        json!({"type": "video", "video": [url, url, url], "fps": 3.0}),
        json!({"type": "video_url", "video_url": {"frames": [url, url, url], "fps": 3.0}}),
        json!({"type": "video_url", "video_url": {"url": [url, url, url]}, "fps": 3.0}),
    ] {
        let v = vision::parse_visual_part(&part, 2.0).unwrap();
        assert_eq!((v.input.frames.len(), v.fps), (3, 3.0), "{part}");
    }
    assert!(vision::parse_visual_part(&json!({"type": "video_url", "video_url": {"url": "clip.mp4"}}), 2.0).is_err());
    assert!(vision::parse_visual_part(&json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}), 2.0).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Real moe-vision GPU encoder behind the server: the rows `forward_mm` receives for an image and a
/// 2-frame video sent as data URLs equal a direct `QwenVisionEncoder::encode` of the same decoded pixels.
#[cfg(feature = "vision-gpu")]
#[test]
fn real_encoder_e2e() {
    moe_api::cuda::set_device(0).unwrap();
    let dir = model_dir();
    let img_url = png_data_url(150, 110, 5);
    let frames: Vec<String> = (0..2).map(|i| png_data_url(96, 64, 20 + i)).collect();
    // reference: direct encode (then drop the encoder so only one copy of the weights is ever resident)
    let s = Stream::new().unwrap();
    let mut reference: Vec<Vec<u16>> = vec![];
    {
        let mut enc = moe_vision::QwenVisionEncoder::new(&dir).expect("model dir");
        let mut inputs = vec![];
        let (w, h, rgb) = moe_vision::preprocess::load_image_ref(&img_url).unwrap();
        inputs.push(VisualInput { width: w, height: h, frames: vec![rgb] });
        let mut fr = vec![];
        for f in &frames {
            fr.push(moe_vision::preprocess::load_image_ref(f).unwrap().2);
        }
        inputs.push(VisualInput { width: 96, height: 64, frames: fr });
        for inp in &inputs {
            let e = enc.encode(inp, &s).unwrap();
            let n = e.grid_thw.iter().product::<u32>() as usize;
            let mut raw = vec![0u8; n * 2048 * 2];
            e.embeds.download(&mut raw, &s).unwrap();
            s.synchronize().unwrap();
            let w: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            reference.extend(w.chunks_exact(2048).map(|r| r.to_vec()));
        }
    }
    let codec = ByteCodec::with_vision();
    let rec = Arc::new(Mutex::new(Rec::default()));
    let reply: Vec<u32> = "A cat.".bytes().map(u32::from).chain([codec.token_id("<|im_end|>").unwrap()]).collect();
    let lm = RecLm {
        hid: 2048,
        cfg: moe_serve::mock::mock_text_config(codec.vocab_size(), 2048),
        seqs: HashMap::new(),
        next: 0,
        rec: rec.clone(),
        reply,
        stream: Stream::new().unwrap(),
    };
    let args = moe_serve::setup::Args { model_dir: Some(dir.clone().into()), ..Default::default() };
    let vision = moe_serve::setup::default_vision(&args).unwrap().expect("checkpoint has a vision_config");
    let srv = start(Box::new(lm), ByteCodec::with_vision(), Some(vision));
    let body = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": img_url}},
        {"type": "video_url", "video_url": {"frames": frames, "fps": 2.0}},
        {"type": "text", "text": "What is this?"}]}],
        "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": false}});
    let t = std::time::Instant::now();
    let (st, v) = post(srv.addr, &body);
    let dt = t.elapsed().as_secs_f64();
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["choices"][0]["message"]["content"], "A cat.");
    let r = rec.lock();
    let pre = &r.mm[0];
    let rows: Vec<&Vec<u16>> = pre.embeds.iter().flat_map(|(_, rows)| rows.iter()).collect();
    assert_eq!(rows.len(), reference.len(), "embedding rows");
    let mismatched = rows.iter().zip(&reference).filter(|(a, b)| **a != *b).count();
    assert_eq!(mismatched, 0, "rows handed to forward_mm differ from a direct encode");
    println!(
        "real encoder via HTTP: {} placeholder rows (image + 2-frame video) identical to direct encode; prompt {} tokens, delta {}, request {:.2} s (incl. weight load)",
        rows.len(),
        pre.tokens.len(),
        r.mm[0].rope_pos.as_ref().map(|p| p.iter().map(|q| q[0].max(q[1]).max(q[2])).max().unwrap() + 1 - p.len() as i64).unwrap(),
        dt
    );
    drop(r);
    keep_until_exit(srv);
}
