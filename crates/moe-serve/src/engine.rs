//! Request scheduler: one engine thread owns the model (single GPU, batch 1), requests are
//! queued FIFO. Supports cancellation (explicit or client gone), max tokens, stop strings,
//! stop token ids, speculative decoding per request.
use crate::metrics::Metrics;
use crate::output::{Delta, OutputConfig, OutputProcessor};
use crate::sampler::SamplingParams;
use crate::spec::{DraftHinter, Generation, SpecConfig, SpecLm};
use crate::tokenizer::TextCodec;
use crate::vision::{MmPrompt, VisionPromptConfig};
use moe_api::{Hidden, MmInput, Stream, VisionEncoder, VisualEmbeds};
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
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self { spec: SpecConfig::default(), max_queue: 64, default_max_tokens: 4096, hinter: None }
    }
}

struct Job {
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

fn engine_loop(
    mut lm: Box<dyn SpecLm>,
    encoder: Option<Box<dyn VisionEncoder>>,
    rx: std::sync::mpsc::Receiver<Job>,
    codec: Arc<dyn TextCodec>,
    cfg: EngineConfig,
    metrics: Arc<Metrics>,
) {
    let mut vis = VisionRt { encoder, stream: None };
    while let Ok(job) = rx.recv() {
        metrics.queue_depth.fetch_sub(1, Relaxed);
        if job.cancel.load(Relaxed) || job.tx.is_closed() {
            metrics.requests_cancelled.fetch_add(1, Relaxed);
            continue;
        }
        metrics.active.fetch_add(1, Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(lm.as_mut(), &mut vis, &job, &codec, &cfg, &metrics)));
        metrics.active.fetch_sub(1, Relaxed);
        match r {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                metrics.requests_failed.fetch_add(1, Relaxed);
                let _ = job.tx.send(GenEvent::Error(format!("{e:#}")));
            }
            Err(_) => {
                metrics.requests_failed.fetch_add(1, Relaxed);
                let _ = job.tx.send(GenEvent::Error(format!("engine panic in request {}", job.id)));
            }
        }
    }
}

fn run_job(lm: &mut dyn SpecLm, vis: &mut VisionRt, job: &Job, codec: &Arc<dyn TextCodec>, cfg: &EngineConfig, metrics: &Metrics) -> anyhow::Result<()> {
    let req = &job.req;
    let max_ctx = lm.config().max_position_embeddings;
    if req.prompt.len() >= max_ctx {
        anyhow::bail!("prompt has {} tokens, context limit is {max_ctx}", req.prompt.len());
    }
    let max_tokens = req.max_tokens.min(max_ctx - req.prompt.len()).max(1);
    let mut spec = cfg.spec.clone();
    if let Some(s) = req.speculative {
        spec.enabled = s;
    }
    let hinter = cfg.hinter.as_ref().map(|f| f());
    metrics.prompt_tokens_total.fetch_add(req.prompt.len() as u64, Relaxed);
    let t0 = Instant::now();
    let (mut g, first) = match &req.mm {
        None => Generation::start(lm, &req.prompt, req.params.clone(), spec, hinter)?,
        Some(mm) => {
            if mm.tokens != req.prompt {
                anyhow::bail!("GenRequest.prompt must equal mm.tokens");
            }
            let embeds = vis.encode(mm)?;
            let pad_ids = (
                codec.token_id(crate::vision::IMAGE_PAD).unwrap_or(u32::MAX),
                codec.token_id(crate::vision::VIDEO_PAD).unwrap_or(u32::MAX),
            );
            let spans = mm_embed_spans(mm, &embeds, pad_ids, lm.config().hidden_size)?;
            let input = MmInput { tokens: &mm.tokens, embeds: spans, rope_pos: Some(&mm.rope_pos) };
            let r = Generation::start_mm(lm, &input, mm.rope_delta, req.params.clone(), spec, hinter)?;
            drop(embeds); // forward_mm has returned (host logits): the device rows are no longer read
            r
        }
    };
    let ttft = t0.elapsed().as_secs_f64();
    metrics.record_ttft(ttft, ttft);
    let t_dec = Instant::now();
    let mut out = OutputProcessor::new(codec.clone(), req.output.clone());
    let mut completion = 0usize;
    let mut reason: Option<FinishReason> = None;

    // deltas of all tokens produced by one (speculative) step are coalesced into one event
    let mut acc = Delta::default();
    let flush = |acc: &mut Delta| {
        if !acc.is_empty() {
            let _ = job.tx.send(GenEvent::Delta(std::mem::take(acc)));
        }
    };
    let handle = |t: u32, completion: &mut usize, out: &mut OutputProcessor, acc: &mut Delta| -> Option<FinishReason> {
        *completion += 1;
        if !req.ignore_eos && req.stop_token_ids.contains(&t) {
            return Some(FinishReason::Stop);
        }
        let d = out.push(t);
        acc.reasoning.push_str(&d.reasoning);
        acc.content.push_str(&d.content);
        acc.tool_calls.extend(d.tool_calls);
        if out.stopped {
            return Some(FinishReason::Stop);
        }
        if *completion >= max_tokens {
            return Some(FinishReason::Length);
        }
        None
    };

    let res: anyhow::Result<()> = (|| {
        reason = handle(first, &mut completion, &mut out, &mut acc);
        flush(&mut acc);
        while reason.is_none() {
            if job.cancel.load(Relaxed) || job.tx.is_closed() {
                reason = Some(FinishReason::Cancelled);
                break;
            }
            let toks = g.step(lm, max_tokens - completion)?;
            for t in toks {
                reason = handle(t, &mut completion, &mut out, &mut acc);
                if reason.is_some() {
                    break;
                }
            }
            flush(&mut acc);
        }
        Ok(())
    })();
    let decode_s = t_dec.elapsed().as_secs_f64();
    let stats = g.finish(lm);
    res?;
    let mut reason = reason.unwrap();
    let d = out.finish();
    if !d.is_empty() {
        let _ = job.tx.send(GenEvent::Delta(d));
    }
    if reason == FinishReason::Stop && out.n_tool_calls > 0 {
        reason = FinishReason::ToolCalls;
    }
    metrics.generated_tokens_total.fetch_add(completion as u64, Relaxed);
    metrics.record_finished(decode_s, completion.saturating_sub(1) as u64, &stats);
    if reason == FinishReason::Cancelled {
        metrics.requests_cancelled.fetch_add(1, Relaxed);
    } else {
        metrics.requests_finished.fetch_add(1, Relaxed);
    }
    let fin = Finish {
        reason,
        prompt_tokens: req.prompt.len(),
        completion_tokens: completion,
        ttft_s: ttft,
        decode_tps: if decode_s > 0.0 { completion.saturating_sub(1) as f64 / decode_s } else { 0.0 },
        acceptance_rate: stats.acceptance_rate(),
        forwards: stats.forwards,
    };
    let _ = job.tx.send(GenEvent::Done(fin));
    Ok(())
}
