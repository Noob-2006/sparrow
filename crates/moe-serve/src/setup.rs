//! Shared wiring for the `moe-serve` / `moe-chat` binaries and for the integrator.
use crate::chat_template::{EncodeOptions, ReasoningEffort};
use crate::engine::{EngineConfig, EngineHandle, VisionSetup};
use crate::metrics::Metrics;
use crate::mock::{MockCost, MockLm};
use crate::sampler::{GenerationConfig, SamplingParams};
use crate::server::{AppState, ServerConfig};
use crate::spec::{SpecConfig, SpecLm};
use crate::tokenizer::{ByteCodec, HfCodec, TextCodec};
use anyhow::{Context, Result, anyhow, bail};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Args {
    pub mock: bool,
    pub model_dir: Option<PathBuf>,
    pub model_name: Option<String>,
    pub host: String,
    pub port: u16,
    pub spec: bool,
    pub max_k: usize,
    pub adaptive_k: bool,
    pub draft_quality: f32,
    /// mock forward cost in ms (fixed, per token), mtp cost in ms
    pub mock_cost: (f32, f32, f32),
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub max_tokens: usize,
    pub max_queue: usize,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub prompt: Option<String>,
    pub seed: Option<u64>,
    /// Do not load the vision encoder (image/video requests get HTTP 400).
    pub no_vision: bool,
    /// Free the vision weights (~0.9 GB VRAM) after every image/video request (reloaded on demand, ~0.5 s).
    pub vision_unload: bool,
    /// Round 3 continuous batching: max live requests, prefill chunk (tokens) while others decode, and the
    /// largest number of decoding requests for which MTP speculation is used (else batched plain steps).
    pub max_batch: usize,
    pub prefill_chunk: usize,
    pub spec_max_active: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            mock: false,
            model_dir: std::env::var_os("MOE_MODEL_DIR").map(PathBuf::from),
            model_name: None,
            host: "127.0.0.1".into(),
            port: 8000,
            spec: true,
            max_k: 3,
            adaptive_k: true,
            draft_quality: 0.8,
            mock_cost: (20.0, 0.5, 1.5),
            temperature: None,
            top_p: None,
            top_k: None,
            max_tokens: 4096,
            max_queue: 64,
            reasoning_effort: None,
            prompt: None,
            seed: None,
            no_vision: false,
            vision_unload: false,
            max_batch: 8,
            prefill_chunk: 512,
            spec_max_active: 1,
        }
    }
}

pub const USAGE: &str = "options:
  --mock                    use the built-in toy model (byte tokenizer) instead of the real model
  --model-dir DIR           model directory (tokenizer.json, generation_config.json) [env MOE_MODEL_DIR]
  --model-name NAME         name reported by /v1/models
  --host H --port P         listen address (server) [127.0.0.1:8000]
  --no-spec                 disable MTP speculative decoding
  --k N                     max draft tokens 1..3 [3];  --fixed-k  disable adaptive k
  --draft-quality Q         mock: probability the MTP draft is exact [0.8]
  --mock-cost F,T,M         mock: ms per forward, per token, per MTP call [20,0.5,1.5]
  --temperature T --top-p P --top-k K --seed S
  --max-tokens N            default max new tokens [4096]
  --max-queue N             max queued requests [64]
  --reasoning-effort E      xhigh|high|low|off
  --prompt TEXT             (moe-chat) one-shot: answer TEXT and exit
  --no-vision               real model: do not load the vision encoder (images/videos rejected)
  --vision-unload           real model: free the vision weights after each image/video request
  --max-batch N             continuous batching: max requests decoding together [8]; 1 = one at a time
  --prefill-chunk N         prompt tokens per prefill chunk while other requests decode [512]; 0 = whole prompt
  --spec-max-active N       MTP speculation only while <= N requests decode, else batched plain steps [1]";

pub fn parse_args(it: impl IntoIterator<Item = String>) -> Result<Args> {
    let mut a = Args::default();
    let mut it = it.into_iter();
    fn val(it: &mut impl Iterator<Item = String>, k: &str) -> Result<String> {
        it.next().ok_or_else(|| anyhow!("{k} needs a value"))
    }
    while let Some(k) = it.next() {
        match k.as_str() {
            "--mock" => a.mock = true,
            "--model-dir" => a.model_dir = Some(val(&mut it, &k)?.into()),
            "--model-name" => a.model_name = Some(val(&mut it, &k)?),
            "--host" => a.host = val(&mut it, &k)?,
            "--port" => a.port = val(&mut it, &k)?.parse()?,
            "--no-spec" => a.spec = false,
            "--k" => a.max_k = val(&mut it, &k)?.parse()?,
            "--fixed-k" => a.adaptive_k = false,
            "--draft-quality" => a.draft_quality = val(&mut it, &k)?.parse()?,
            "--mock-cost" => {
                let v: Vec<f32> = val(&mut it, &k)?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
                if v.len() != 3 {
                    bail!("--mock-cost needs F,T,M");
                }
                a.mock_cost = (v[0], v[1], v[2]);
            }
            "--temperature" => a.temperature = Some(val(&mut it, &k)?.parse()?),
            "--top-p" => a.top_p = Some(val(&mut it, &k)?.parse()?),
            "--top-k" => a.top_k = Some(val(&mut it, &k)?.parse()?),
            "--seed" => a.seed = Some(val(&mut it, &k)?.parse()?),
            "--max-tokens" => a.max_tokens = val(&mut it, &k)?.parse()?,
            "--max-queue" => a.max_queue = val(&mut it, &k)?.parse()?,
            "--reasoning-effort" => a.reasoning_effort = Some(ReasoningEffort::parse(&val(&mut it, &k)?)?),
            "--prompt" => a.prompt = Some(val(&mut it, &k)?),
            "--no-vision" => a.no_vision = true,
            "--vision-unload" => a.vision_unload = true,
            "--max-batch" => a.max_batch = val(&mut it, &k)?.parse()?,
            "--prefill-chunk" => a.prefill_chunk = val(&mut it, &k)?.parse()?,
            "--spec-max-active" => a.spec_max_active = val(&mut it, &k)?.parse()?,
            "-h" | "--help" => bail!("{USAGE}"),
            other => bail!("unknown option {other}\n{USAGE}"),
        }
    }
    if !(1..=3).contains(&a.max_k) {
        bail!("--k must be 1..3");
    }
    Ok(a)
}

pub struct Built {
    pub engine: EngineHandle,
    pub server_cfg: ServerConfig,
}

fn ms(x: f32) -> Duration {
    Duration::from_secs_f64(x as f64 / 1000.0)
}

/// Build engine + server config. `lm` = the real model (integrator); None requires `--mock`.
pub fn build(a: &Args, lm: Option<Box<dyn SpecLm>>) -> Result<Built> {
    let vision = if lm.is_some() { default_vision(a)? } else { None };
    build_with_vision(a, lm, vision)
}

/// The moe-vision GPU encoder for the real model (when the checkpoint has a `vision_config`, the
/// `vision-gpu` feature is on and `--no-vision` is not given). Weights load lazily on the first image.
pub fn default_vision(a: &Args) -> Result<Option<VisionSetup>> {
    let Some(dir) = a.model_dir.as_ref() else { return Ok(None) };
    if a.no_vision || !cfg!(feature = "vision-gpu") {
        return Ok(None);
    }
    let has_vision = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .is_some_and(|v| v.get("vision_config").is_some());
    if !has_vision {
        return Ok(None);
    }
    #[cfg(feature = "vision-gpu")]
    {
        let mut enc = moe_vision::QwenVisionEncoder::new(dir).context("vision config")?;
        enc.keep_loaded = !a.vision_unload;
        let prompt = crate::vision::VisionPromptConfig::from_model_dir(dir)?;
        return Ok(Some(VisionSetup { encoder: Box::new(enc), prompt }));
    }
    #[allow(unreachable_code)]
    Ok(None)
}

/// `build` with an explicit vision encoder (None = text only).
pub fn build_with_vision(a: &Args, lm: Option<Box<dyn SpecLm>>, vision: Option<VisionSetup>) -> Result<Built> {
    let gen_cfg = a
        .model_dir
        .as_ref()
        .map(|d| d.join("generation_config.json"))
        .filter(|p| p.exists())
        .map(GenerationConfig::load)
        .transpose()?;
    let (lm, codec, eos, name): (Box<dyn SpecLm>, Arc<dyn TextCodec>, Vec<u32>, String) = match lm {
        Some(lm) => {
            let dir = a.model_dir.as_ref().ok_or_else(|| anyhow!("--model-dir required for the real model"))?;
            let codec = HfCodec::from_model_dir(dir).context("loading tokenizer")?;
            let mut eos = gen_cfg.as_ref().map(|g| g.eos_token_id.clone()).unwrap_or_default();
            if eos.is_empty() {
                eos.extend(codec.token_id("<|im_end|>"));
                eos.extend(codec.token_id("<|endoftext|>"));
            }
            (lm, Arc::new(codec), eos, a.model_name.clone().unwrap_or_else(|| "Qwen4-35B-A3B-FP8".into()))
        }
        None if a.mock => {
            let mut m = MockLm::toy_chat(a.draft_quality);
            m.cost = MockCost { forward: ms(a.mock_cost.0), per_token: ms(a.mock_cost.1), mtp: ms(a.mock_cost.2) };
            let codec = ByteCodec::default();
            let eos = vec![codec.token_id("<|im_end|>").unwrap(), codec.token_id("<|endoftext|>").unwrap()];
            (Box::new(m), Arc::new(codec), eos, a.model_name.clone().unwrap_or_else(|| "moe-mock-toy".into()))
        }
        None => bail!(
            "this binary has no real model linked (moe-serve depends only on moe-api); run with --mock, \
             or call moe_serve::setup::build(args, Some(Box::new(model))) from the integration binary"
        ),
    };
    let mut defaults = match &gen_cfg {
        Some(g) if !a.mock => g.sampling_defaults(),
        _ => SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.95, ..Default::default() },
    };
    if let Some(t) = a.temperature {
        defaults.temperature = t;
    }
    if let Some(t) = a.top_p {
        defaults.top_p = t;
    }
    if let Some(k) = a.top_k {
        defaults.top_k = k;
    }
    defaults.seed = a.seed;
    let spec = SpecConfig { enabled: a.spec, max_k: a.max_k, adaptive: a.adaptive_k, ..Default::default() };
    let ecfg = EngineConfig { spec, max_queue: a.max_queue, default_max_tokens: a.max_tokens, hinter: None, max_batch: a.max_batch.max(1), prefill_chunk: a.prefill_chunk, spec_max_active: a.spec_max_active };
    let metrics = Arc::new(Metrics::default());
    let engine = EngineHandle::start_with_vision(lm, codec, ecfg, metrics, vision);
    let default_encode = EncodeOptions { reasoning_effort: a.reasoning_effort, ..Default::default() };
    Ok(Built { engine, server_cfg: ServerConfig { model_name: name, defaults, eos_token_ids: eos, default_encode } })
}

/// Run the HTTP server on the current thread until Ctrl-C.
pub fn serve_blocking(a: &Args, lm: Option<Box<dyn SpecLm>>) -> Result<()> {
    let b = build(a, lm)?;
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().worker_threads(4).build()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port)).await?;
        eprintln!("moe-serve: model {} listening on http://{}", b.server_cfg.model_name, listener.local_addr()?);
        let state = AppState::new(b.engine, b.server_cfg);
        crate::server::serve(listener, state, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
        Ok(())
    })
}
