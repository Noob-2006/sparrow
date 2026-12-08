//! Request scheduler: one engine thread owns the model (single GPU). Round 3: continuous batching:
//! up to `max_batch` requests are live at once; every iteration admits queued requests (FIFO),
//! runs one prefill chunk of the oldest prefilling request (whole prompt when nothing is decoding,
//! `prefill_chunk` tokens otherwise, so running decodes are not stalled for a whole long prompt) and
//! one decode step for all decoding requests: a single `SpecLm::forward_batch` over their pending
//! tokens, or (when at most `spec_max_active` requests decode) MTP speculative steps per request.
//! Supports cancellation (explicit or client gone), max tokens, stop strings, stop token ids,
//! speculation per request, queue limit (503).
use crate::metrics::Metrics;
use crate::output::{Delta, OutputConfig, OutputProcessor};
use crate::sampler::SamplingParams;
use crate::spec::{DraftHinter, Generation, SpecConfig, SpecLm, SpecStats};
use crate::tokenizer::TextCodec;
use crate::vision::{MmPrompt, VisionPromptConfig};
use moe_api::{ForwardOut, Hidden, MmInput, Stream, VisionEncoder, VisualEmbeds};
use moe_api::SeqId;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

#[derive(Debug, Clone)]
pub struct GenRequest {
    pub prompt: Vec<u32>,
    pub params: SamplingParams,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub output: OutputConfig,
    /// None = engine default.
    pub speculative: Option<bool>,
    /// Images/videos: expanded prompt (then `prompt` == `mm.tokens`), MRoPE positions and decoded frames.
    /// The engine thread encodes them and prefills through `CausalLm::forward_mm`.
    pub mm: Option<Arc<MmPrompt>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_s: f64,
    pub decode_tps: f64,
    pub acceptance_rate: f64,
    pub forwards: u64,
}

#[derive(Debug, Clone)]
pub enum GenEvent {
    Delta(Delta),
    Done(Finish),
    Error(String),
}

#[derive(Clone)]
pub struct EngineConfig {
    pub spec: SpecConfig,
    pub max_queue: usize,
    pub default_max_tokens: usize,
    /// Factory for a per-request draft -> expert hinter (None = no hints).
    pub hinter: Option<Arc<dyn Fn() -> Box<dyn DraftHinter> + Send + Sync>>,
    /// Round 3: most requests live (prefilling or decoding) at once; 1 = the old one-at-a-time scheduler.
    pub max_batch: usize,
    /// Round 3: prompt tokens per prefill chunk while other requests are decoding (0 = whole prompt).
    pub prefill_chunk: usize,
    /// Round 3: speculative decoding only while at most this many requests decode (else batched plain steps,
    /// which give more aggregate tokens/s than per-sequence speculation once 2+ sequences share the step).
    pub spec_max_active: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { spec: SpecConfig::default(), max_queue: 64, default_max_tokens: 4096, hinter: None, max_batch: 8, prefill_chunk: 512, spec_max_active: 1 }
    }
}

struct Job {
    #[allow(dead_code)]
    id: u64,
    req: GenRequest,
    tx: UnboundedSender<GenEvent>,
    cancel: Arc<AtomicBool>,
}

/// Events of one request. Dropping it cancels the request.
pub struct RequestStream {
    pub id: u64,
    pub rx: UnboundedReceiver<GenEvent>,
    cancel: Arc<AtomicBool>,
}

impl RequestStream {
    pub fn cancel(&self) {
        self.cancel.store(true, Relaxed);
    }
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        self.cancel.store(true, Relaxed);
    }
}

#[derive(Debug)]
pub enum SubmitError {
    QueueFull,
    EngineStopped,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull => write!(f, "request queue is full"),
            Self::EngineStopped => write!(f, "engine thread stopped"),
        }
    }
}

#[derive(Clone)]
pub struct EngineHandle {
    tx: std::sync::mpsc::Sender<Job>,
    pub metrics: Arc<Metrics>,
    pub codec: Arc<dyn TextCodec>,
    pub cfg: EngineConfig,
    pub max_context: usize,
    /// Set when the engine owns a `VisionEncoder` (image/video requests accepted).
    pub vision: Option<Arc<VisionPromptConfig>>,
    next_id: Arc<AtomicU64>,
}

/// Vision encoder handed to the engine thread (it runs on the engine thread, between requests).
pub struct VisionSetup {
    pub encoder: Box<dyn VisionEncoder>,
    pub prompt: VisionPromptConfig,
}

impl EngineHandle {
    /// Spawn the engine thread that owns `lm`.
    pub fn start(lm: Box<dyn SpecLm>, codec: Arc<dyn TextCodec>, cfg: EngineConfig, metrics: Arc<Metrics>) -> Self {
        Self::start_with_vision(lm, codec, cfg, metrics, None)
    }

    /// Like `start`; with `vision` the engine also serves image/video requests.
    pub fn start_with_vision(
        lm: Box<dyn SpecLm>,
        codec: Arc<dyn TextCodec>,
        cfg: EngineConfig,
        metrics: Arc<Metrics>,
        vision: Option<VisionSetup>,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let max_context = lm.config().max_position_embeddings;
        let (m, c, ec) = (metrics.clone(), codec.clone(), cfg.clone());
        let (encoder, vcfg) = match vision {
            Some(v) => (Some(v.encoder), Some(Arc::new(v.prompt))),
            None => (None, None),
        };
        std::thread::Builder::new()
            .name("moe-engine".into())
            .spawn(move || engine_loop(lm, encoder, rx, c, ec, m))
            .expect("spawn engine thread");
        Self { tx, metrics, codec, cfg, max_context, vision: vcfg, next_id: Arc::new(AtomicU64::new(1)) }
    }

    pub fn submit(&self, req: GenRequest) -> Result<RequestStream, SubmitError> {
        let m = &self.metrics;
        m.requests_total.fetch_add(1, Relaxed);
        if m.queue_depth.load(Relaxed) as usize >= self.cfg.max_queue {
            m.requests_rejected.fetch_add(1, Relaxed);
            return Err(SubmitError::QueueFull);
        }
        let id = self.next_id.fetch_add(1, Relaxed);
        let (tx, rx) = unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        m.queue_depth.fetch_add(1, Relaxed);
        if self.tx.send(Job { id, req, tx, cancel: cancel.clone() }).is_err() {
            m.queue_depth.fetch_sub(1, Relaxed);
            return Err(SubmitError::EngineStopped);
        }
        Ok(RequestStream { id, rx, cancel })
    }
}

/// Vision state owned by the engine thread (the CUDA stream is created on first use).
struct VisionRt {
    encoder: Option<Box<dyn VisionEncoder>>,
    stream: Option<Stream>,
}

impl VisionRt {
    /// Encode every visual of `mm` (stream synchronized on return, so the embeddings are ready for any
    /// other stream). Returns one buffer per visual, in order.
    fn encode(&mut self, mm: &MmPrompt) -> anyhow::Result<Vec<VisualEmbeds>> {
        let enc = self.encoder.as_mut().ok_or_else(|| anyhow::anyhow!("this server has no vision encoder; images/videos are not supported"))?;
        if self.stream.is_none() {
            self.stream = Some(Stream::new()?);
        }
        let s = self.stream.as_ref().unwrap();
        let mut out = Vec::with_capacity(mm.visuals.len());
        for (i, v) in mm.visuals.iter().enumerate() {
            let e = enc.encode(&v.input, s)?;
            let n = e.grid_thw.iter().map(|&x| x as usize).product::<usize>();
            if n != v.n_tokens {
                anyhow::bail!("vision encoder produced {n} tokens for visual {i}, the prompt has {} placeholders", v.n_tokens);
            }
            out.push(e);
        }
        s.synchronize()?;
        Ok(out)
    }
}

/// `MmInput::embeds`: one entry per contiguous placeholder run (videos have one run per frame group), each
/// a row-slice of that visual's bf16 [n, hidden] buffer.
pub fn mm_embed_spans(mm: &MmPrompt, embeds: &[VisualEmbeds], pad_ids: (u32, u32), hidden: usize) -> anyhow::Result<Vec<(usize, Hidden)>> {
    let mut spans = vec![];
    for (i, (v, e)) in mm.visuals.iter().zip(embeds).enumerate() {
        if e.embeds.len() < v.n_tokens * hidden * 2 {
            anyhow::bail!("visual {i}: embedding buffer has {} bytes, need {} x {hidden} bf16", e.embeds.len(), v.n_tokens);
        }
        let pad = if v.kind == moe_vision::rope::TokType::Video { pad_ids.1 } else { pad_ids.0 };
        let mut rows = 0;
        for (tok, row, len) in mm.pad_spans(i, pad) {
            spans.push((tok, Hidden { ptr: e.embeds.ptr().offset(row * hidden * 2), n_tokens: len, dim: hidden }));
            rows += len;
        }
        if rows != v.n_tokens {
            anyhow::bail!("visual {i}: found {rows} placeholder tokens, expected {}", v.n_tokens);
        }
    }
    Ok(spans)
}

/// A live request whose prompt is being prefilled (text prompts, possibly in chunks).
struct Pre {
    job: Job,
    seq: SeqId,
    done: usize,
    t0: Instant,
    max_tokens: usize,
    spec: SpecConfig,
}

/// A live request that is decoding.
struct Live {
    job: Job,
    g: Option<Generation>,
    out: OutputProcessor,
    acc: Delta,
    completion: usize,
    max_tokens: usize,
    ttft: f64,
    t_dec: Instant,
    reason: Option<FinishReason>,
    error: Option<String>,
}

impl Live {
    /// Handle one generated token; Some(reason) when the request is finished.
    fn push(&mut self, t: u32) -> Option<FinishReason> {
        let req = &self.job.req;
        self.completion += 1;
        if !req.ignore_eos && req.stop_token_ids.contains(&t) {
            return Some(FinishReason::Stop);
        }
        let d = self.out.push(t);
        self.acc.reasoning.push_str(&d.reasoning);
        self.acc.content.push_str(&d.content);
        self.acc.tool_calls.extend(d.tool_calls);
        if self.out.stopped {
            return Some(FinishReason::Stop);
        }
        if self.completion >= self.max_tokens {
            return Some(FinishReason::Length);
        }
        None
    }
    fn push_all(&mut self, toks: &[u32]) {
        for &t in toks {
            if self.reason.is_some() {
                break;
            }
            self.reason = self.push(t);
        }
        if !self.acc.is_empty() {
            let _ = self.job.tx.send(GenEvent::Delta(std::mem::take(&mut self.acc)));
        }
    }
    fn cancelled(&self) -> bool {
        self.job.cancel.load(Relaxed) || self.job.tx.is_closed()
    }
}

fn panic_msg(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "engine panic".into())
}

/// Run `f`, turning a panic into an error.
fn guarded<T>(f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => Err(anyhow::anyhow!("engine panic: {}", panic_msg(p))),
    }
}

fn engine_loop(
    mut lm: Box<dyn SpecLm>,
    encoder: Option<Box<dyn VisionEncoder>>,
    rx: std::sync::mpsc::Receiver<Job>,
    codec: Arc<dyn TextCodec>,
    cfg: EngineConfig,
    metrics: Arc<Metrics>,
) {
    let mut vis = VisionRt { encoder, stream: None };
    let max_batch = cfg.max_batch.max(1);
    let mut waiting: VecDeque<Job> = VecDeque::new();
    let mut pre: VecDeque<Pre> = VecDeque::new();
    let mut live: Vec<Live> = Vec::new();
    let lm = lm.as_mut();
    // MOE_SERVE_DEBUG=1: every 32 batched steps, print where the loop time goes
    let dbg = std::env::var("MOE_SERVE_DEBUG").is_ok_and(|v| v != "0");
    let (mut d_steps, mut d_rows, mut d_fwd, mut d_apply, mut d_loop) = (0usize, 0usize, 0f64, 0f64, 0f64);
    let mut d_t = std::time::Instant::now();
    loop {
        if dbg && d_steps >= 32 {
            eprintln!(
                "[serve] {d_steps} batched steps, {:.1} rows/step: loop {:.1} ms/step = forward_batch {:.1} + apply rows {:.1} + rest {:.1}",
                d_rows as f64 / d_steps as f64,
                1e3 * d_loop / d_steps as f64,
                1e3 * d_fwd / d_steps as f64,
                1e3 * d_apply / d_steps as f64,
                1e3 * (d_loop - d_fwd - d_apply) / d_steps as f64
            );
            (d_steps, d_rows, d_fwd, d_apply, d_loop) = (0, 0, 0.0, 0.0, 0.0);
        }
        if dbg {
            d_loop += d_t.elapsed().as_secs_f64();
            d_t = std::time::Instant::now();
        }
        // ---- intake
        if waiting.is_empty() && pre.is_empty() && live.is_empty() {
            match rx.recv() {
                Ok(j) => waiting.push_back(j),
                Err(_) => break,
            }
        }
        while let Ok(j) = rx.try_recv() {
            waiting.push_back(j);
        }
        waiting.retain(|j| {
            if j.cancel.load(Relaxed) || j.tx.is_closed() {
                metrics.queue_depth.fetch_sub(1, Relaxed);
                metrics.requests_cancelled.fetch_add(1, Relaxed);
                false
            } else {
                true
            }
        });
        // ---- admission
        while live.len() + pre.len() < max_batch
            && let Some(job) = waiting.pop_front()
        {
            metrics.queue_depth.fetch_sub(1, Relaxed);
            metrics.active.fetch_add(1, Relaxed);
            let ta = Instant::now();
            let ad = guarded(|| admit(lm, &mut vis, job, &codec, &cfg, &metrics));
            if dbg {
                eprintln!("[serve] admit {:.0} ms ({} live, {} prefilling)", 1e3 * ta.elapsed().as_secs_f64(), live.len(), pre.len());
            }
            match ad {
                Ok(Admitted::Pre(p)) => pre.push_back(p),
                Ok(Admitted::Live(l)) => {
                    for o in live.iter_mut() {
                        if let Some(g) = o.g.as_mut() {
                            g.invalidate_hidden();
                        }
                    }
                    live.push(l)
                }
                Ok(Admitted::Failed) => {
                    metrics.active.fetch_sub(1, Relaxed);
                }
                Err(e) => {
                    // admit() reports its own errors; this is a panic
                    metrics.active.fetch_sub(1, Relaxed);
                    metrics.requests_failed.fetch_add(1, Relaxed);
                    eprintln!("[moe-serve] {e:#}");
                }
            }
        }
        // ---- prefill: one chunk of one prompt, or (models with a multi-sequence prefill) one pass over chunks
        // of every waiting prompt, so the expert weights are streamed once for all of them
        pre.retain(|p| {
            if p.job.cancel.load(Relaxed) || p.job.tx.is_closed() {
                lm.free_seq(p.seq);
                metrics.active.fetch_sub(1, Relaxed);
                metrics.requests_cancelled.fetch_add(1, Relaxed);
                false
            } else {
                true
            }
        });
        let mp = lm.max_prefill_rows();
        if mp > 0 && pre.len() >= 2 {
            // per prompt: everything left when nothing decodes, else at most prefill_chunk; the pass <= mp rows
            let per = if live.is_empty() || cfg.prefill_chunk == 0 { usize::MAX } else { cfg.prefill_chunk };
            let mut budget = mp;
            let mut group: Vec<(Pre, usize)> = Vec::new();
            while budget > 0
                && let Some(p) = pre.pop_front()
            {
                let c = (p.job.req.prompt.len() - p.done).min(per).min(budget);
                budget -= c;
                group.push((p, c));
            }
            let tp = Instant::now();
            let r = {
                let items: Vec<(SeqId, &[u32])> = group.iter().map(|(p, c)| (p.seq, &p.job.req.prompt[p.done..p.done + c])).collect();
                guarded(|| lm.forward_prefill_multi(&items))
            };
            if dbg {
                eprintln!(
                    "[serve] prefill pass: {} prompts, {} tokens in {:.0} ms ({} decoding, {} queued)",
                    group.len(),
                    group.iter().map(|g| g.1).sum::<usize>(),
                    1e3 * tp.elapsed().as_secs_f64(),
                    live.len(),
                    pre.len() + waiting.len()
                );
            }
            for o in live.iter_mut() {
                if let Some(g) = o.g.as_mut() {
                    g.invalidate_hidden();
                }
            }
            match r {
                Ok(outs) if outs.len() == group.len() => {
                    // unfinished prompts go back to the front, in order
                    let mut back = Vec::new();
                    for ((mut p, c), out) in group.into_iter().zip(outs) {
                        p.done += c;
                        if p.done < p.job.req.prompt.len() {
                            back.push(p);
                        } else {
                            prefilled(lm, p, &out, &cfg, &codec, &metrics, &mut live);
                        }
                    }
                    for p in back.into_iter().rev() {
                        pre.push_front(p);
                    }
                }
                Ok(outs) => {
                    let m = format!("forward_prefill_multi returned {} outputs for {} prompts", outs.len(), group.len());
                    for (p, _) in group {
                        fail_pre(lm, p, m.clone(), &metrics);
                    }
                }
                Err(e) => {
                    let m = format!("{e:#}");
                    for (p, _) in group {
                        fail_pre(lm, p, m.clone(), &metrics);
                    }
                }
            }
        } else if let Some(mut p) = pre.pop_front() {
            let n = p.job.req.prompt.len();
            let chunk = if live.is_empty() || cfg.prefill_chunk == 0 { n - p.done } else { cfg.prefill_chunk.min(n - p.done) };
            let tp = Instant::now();
            let r = guarded(|| lm.forward(p.seq, &p.job.req.prompt[p.done..p.done + chunk], false));
            if dbg {
                eprintln!("[serve] prefill chunk {chunk} tokens in {:.0} ms ({} decoding, {} queued)", 1e3 * tp.elapsed().as_secs_f64(), live.len(), pre.len() + waiting.len());
            }
            for o in live.iter_mut() {
                if let Some(g) = o.g.as_mut() {
                    g.invalidate_hidden();
                }
            }
            match r {
                Err(e) => fail_pre(lm, p, format!("{e:#}"), &metrics),
                Ok(out) => {
                    p.done += chunk;
                    if p.done < n {
                        pre.push_front(p);
                    } else {
                        prefilled(lm, p, &out, &cfg, &codec, &metrics, &mut live);
                    }
                }
            }
        }
        // ---- one decode step for every decoding request
        for l in live.iter_mut() {
            if l.reason.is_none() && l.cancelled() {
                l.reason = Some(FinishReason::Cancelled);
            }
        }
        let idx: Vec<usize> = (0..live.len()).filter(|&i| live[i].reason.is_none() && live[i].error.is_none()).collect();
        if !idx.is_empty() {
            let spec_ok = idx.len() <= cfg.spec_max_active.max(1);
            let any_spec = spec_ok && idx.iter().any(|&i| live[i].g.as_ref().unwrap().wants_spec(live[i].max_tokens - live[i].completion));
            if idx.len() == 1 || any_spec {
                // per-request steps (speculative where enabled)
                for &i in &idx {
                    let l = &mut live[i];
                    let budget = l.max_tokens - l.completion;
                    let g = l.g.as_mut().unwrap();
                    match guarded(|| g.step(lm, budget)) {
                        Ok(toks) => l.push_all(&toks),
                        Err(e) => l.error = Some(format!("{e:#}")),
                    }
                }
                if idx.len() > 1 {
                    for &i in &idx {
                        if let Some(g) = live[i].g.as_mut() {
                            g.invalidate_hidden();
                        }
                    }
                }
            } else {
                let cap = lm.max_batch_rows().max(1);
                for group in idx.chunks(cap) {
                    let toks: Vec<u32> = group.iter().map(|&i| live[i].g.as_ref().unwrap().pending()).collect();
                    let items: Vec<(SeqId, &[u32])> = group.iter().zip(&toks).map(|(&i, t)| (live[i].g.as_ref().unwrap().seq, std::slice::from_ref(t))).collect();
                    let need_logits = group.iter().any(|&i| !live[i].g.as_ref().unwrap().argmax_only());
                    let tf = std::time::Instant::now();
                    let res = guarded(|| lm.forward_batch(&items, need_logits));
                    if dbg {
                        d_fwd += tf.elapsed().as_secs_f64();
                        d_steps += 1;
                        d_rows += items.len();
                    }
                    let ta = std::time::Instant::now();
                    match res {
                        Err(e) => {
                            let m = format!("{e:#}");
                            for &i in group {
                                live[i].error = Some(m.clone());
                            }
                        }
                        Ok(b) => {
                            let v = if b.rows.is_empty() { 0 } else { b.logits.len() / b.rows.iter().map(|r| r.1).sum::<usize>().max(1) };
                            for (k, &i) in group.iter().enumerate() {
                                let (r0, _) = b.rows[k];
                                let row = (!b.logits.is_empty()).then(|| &b.logits[r0 * v..(r0 + 1) * v]);
                                let am = b.argmax.get(r0).copied();
                                let h = b.hidden.get(k).copied().flatten();
                                let l = &mut live[i];
                                match l.g.as_mut().unwrap().apply_batch_row(row, am, h) {
                                    Ok(t) => l.push_all(&[t]),
                                    Err(e) => l.error = Some(format!("{e:#}")),
                                }
                            }
                        }
                    }
                    if dbg {
                        d_apply += ta.elapsed().as_secs_f64();
                    }
                }
            }
        }
        // ---- finish
        let mut i = 0;
        while i < live.len() {
            if live[i].reason.is_some() || live[i].error.is_some() {
                let l = live.swap_remove(i);
                finish_live(lm, l, &metrics);
            } else {
                i += 1;
            }
        }
    }
}

/// A prompt failed during prefill: free its sequence and report the error.
fn fail_pre(lm: &mut dyn SpecLm, p: Pre, msg: String, metrics: &Metrics) {
    lm.free_seq(p.seq);
    metrics.active.fetch_sub(1, Relaxed);
    metrics.requests_failed.fetch_add(1, Relaxed);
    let _ = p.job.tx.send(GenEvent::Error(msg));
}

/// A prompt is fully prefilled (`out`: the forward of its last chunk): sample the first token and start decoding.
fn prefilled(lm: &mut dyn SpecLm, p: Pre, out: &ForwardOut, cfg: &EngineConfig, codec: &Arc<dyn TextCodec>, metrics: &Metrics, live: &mut Vec<Live>) {
    let hinter = cfg.hinter.as_ref().map(|f| f());
    match Generation::from_prefilled(lm, p.seq, &p.job.req.prompt, out, p.job.req.params.clone(), p.spec.clone(), hinter) {
        Err(e) => fail_pre(lm, p, format!("{e:#}"), metrics),
        Ok((g, first)) => {
            let ttft = p.t0.elapsed().as_secs_f64();
            metrics.record_ttft(ttft, ttft);
            let out = OutputProcessor::new(codec.clone(), p.job.req.output.clone());
            let mut l = Live { job: p.job, g: Some(g), out, acc: Delta::default(), completion: 0, max_tokens: p.max_tokens, ttft, t_dec: Instant::now(), reason: None, error: None };
            l.push_all(&[first]);
            live.push(l);
        }
    }
}

enum Admitted {
    Pre(Pre),
    Live(Live),
    Failed,
}

/// Validate a request and start it: text prompts become a `Pre` (prefilled by the loop), multimodal
/// prompts are encoded and prefilled at once.
fn admit(lm: &mut dyn SpecLm, vis: &mut VisionRt, job: Job, codec: &Arc<dyn TextCodec>, cfg: &EngineConfig, metrics: &Metrics) -> anyhow::Result<Admitted> {
    let req = &job.req;
    let max_ctx = lm.config().max_position_embeddings;
    let fail = |job: &Job, m: String| {
        metrics.requests_failed.fetch_add(1, Relaxed);
        let _ = job.tx.send(GenEvent::Error(m));
    };
    if req.prompt.is_empty() {
        fail(&job, "empty prompt".into());
        return Ok(Admitted::Failed);
    }
    if req.prompt.len() >= max_ctx {
        fail(&job, format!("prompt has {} tokens, context limit is {max_ctx}", req.prompt.len()));
        return Ok(Admitted::Failed);
    }
    let max_tokens = req.max_tokens.min(max_ctx - req.prompt.len()).max(1);
    let mut spec = cfg.spec.clone();
    if let Some(s) = req.speculative {
        spec.enabled = s;
    }
    metrics.prompt_tokens_total.fetch_add(req.prompt.len() as u64, Relaxed);
    let t0 = Instant::now();
    match &req.mm {
        None => match lm.new_seq() {
            Ok(seq) => {
                // a cached prefix (engine --adopt-prefix) is skipped when the prompt extends it
                let done = match lm.take_prefix(seq) {
                    Some(p) if req.prompt.len() > p.len() && req.prompt[..p.len()] == p[..] => p.len(),
                    Some(p) => {
                        lm.free_seq(seq);
                        fail(&job, format!("this server serves prompts that extend its cached {}-token prefix only", p.len()));
                        return Ok(Admitted::Failed);
                    }
                    None => 0,
                };
                Ok(Admitted::Pre(Pre { job, seq, done, t0, max_tokens, spec }))
            }
            Err(e) => {
                fail(&job, format!("{e:#}"));
                Ok(Admitted::Failed)
            }
        },
        Some(mm) => {
            let hinter = cfg.hinter.as_ref().map(|f| f());
            let r: anyhow::Result<(Generation, u32)> = (|| {
                if mm.tokens != req.prompt {
                    anyhow::bail!("GenRequest.prompt must equal mm.tokens");
                }
                let embeds = vis.encode(mm)?;
                let pad_ids = (codec.token_id(crate::vision::IMAGE_PAD).unwrap_or(u32::MAX), codec.token_id(crate::vision::VIDEO_PAD).unwrap_or(u32::MAX));
                let spans = mm_embed_spans(mm, &embeds, pad_ids, lm.config().hidden_size)?;
                let input = MmInput { tokens: &mm.tokens, embeds: spans, rope_pos: Some(&mm.rope_pos) };
                let r = Generation::start_mm(lm, &input, mm.rope_delta, req.params.clone(), spec, hinter)?;
                drop(embeds); // forward_mm has returned (host logits): the device rows are no longer read
                Ok(r)
            })();
            match r {
                Err(e) => {
                    fail(&job, format!("{e:#}"));
                    Ok(Admitted::Failed)
                }
                Ok((g, first)) => {
                    let ttft = t0.elapsed().as_secs_f64();
                    metrics.record_ttft(ttft, ttft);
                    let out = OutputProcessor::new(codec.clone(), req.output.clone());
                    let mut l = Live { job, g: Some(g), out, acc: Delta::default(), completion: 0, max_tokens, ttft, t_dec: Instant::now(), reason: None, error: None };
                    l.push_all(&[first]);
                    Ok(Admitted::Live(l))
                }
            }
        }
    }
}

fn finish_live(lm: &mut dyn SpecLm, mut l: Live, metrics: &Metrics) {
    let decode_s = l.t_dec.elapsed().as_secs_f64();
    let stats: SpecStats = l.g.take().map(|g| g.finish(lm)).unwrap_or_default();
    metrics.active.fetch_sub(1, Relaxed);
    if let Some(e) = l.error.take() {
        metrics.requests_failed.fetch_add(1, Relaxed);
        let _ = l.job.tx.send(GenEvent::Error(e));
        return;
    }
    let mut reason = l.reason.unwrap();
    let d = l.out.finish();
    if !d.is_empty() {
        let _ = l.job.tx.send(GenEvent::Delta(d));
    }
    if reason == FinishReason::Stop && l.out.n_tool_calls > 0 {
        reason = FinishReason::ToolCalls;
    }
    metrics.generated_tokens_total.fetch_add(l.completion as u64, Relaxed);
    metrics.record_finished(decode_s, l.completion.saturating_sub(1) as u64, &stats);
    if reason == FinishReason::Cancelled {
        metrics.requests_cancelled.fetch_add(1, Relaxed);
    } else {
        metrics.requests_finished.fetch_add(1, Relaxed);
    }
    let fin = Finish {
        reason,
        prompt_tokens: l.job.req.prompt.len(),
        completion_tokens: l.completion,
        ttft_s: l.ttft,
        decode_tps: if decode_s > 0.0 { l.completion.saturating_sub(1) as f64 / decode_s } else { 0.0 },
        acceptance_rate: stats.acceptance_rate(),
        forwards: stats.forwards,
    };
    let _ = l.job.tx.send(GenEvent::Done(fin));
}
