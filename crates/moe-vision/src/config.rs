//! Vision tower + processor configuration (`config.json` `vision_config`, `preprocessor_config.json`,
//! `video_preprocessor_config.json`, top-level special token ids).
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
    #[serde(default = "default_act")]
    pub hidden_act: String,
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
}
fn default_act() -> String {
    "gelu_pytorch_tanh".into()
}
fn default_theta() -> f64 {
    10000.0
}

impl Default for VisionConfig {
    /// Qwen4-35B-A3B values.
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            num_heads: 16,
            in_channels: 3,
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 2048,
            num_position_embeddings: 2304,
            deepstack_visual_indexes: vec![],
            hidden_act: default_act(),
            rope_theta: 10000.0,
        }
    }
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }
    /// Elements of one flattened patch: C * T * P * P (= 1536).
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }
    pub fn merge_unit(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }
}

/// Special token ids (config.json top level).
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct VisionTokens {
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Default for VisionTokens {
    fn default() -> Self {
        Self { image_token_id: 248056, video_token_id: 248057, vision_start_token_id: 248053, vision_end_token_id: 248054 }
    }
}

/// One processor's resize/normalize parameters (HF `size.shortest_edge` = min pixels, `longest_edge` = max pixels).
#[derive(Debug, Clone, Copy)]
pub struct ProcParams {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ProcParams {
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ProcessorConfig {
    pub image: ProcParams,
    pub video: ProcParams,
    /// Frame rate assumed for a video given as a list of frames without `fps` (qwen-vl-utils default 2).
    pub default_video_fps: f32,
}

impl Default for ProcessorConfig {
    /// Values of the shipped preprocessor_config.json / video_preprocessor_config.json.
    fn default() -> Self {
        let base = ProcParams {
            min_pixels: 65536,
            max_pixels: 16777216,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        Self { image: base, video: ProcParams { min_pixels: 4096, max_pixels: 25165824, ..base }, default_video_fps: 2.0 }
    }
}

#[derive(Deserialize)]
struct RawSize {
    longest_edge: usize,
    shortest_edge: usize,
}
#[derive(Deserialize)]
struct RawProc {
    size: RawSize,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    image_mean: [f32; 3],
    image_std: [f32; 3],
}
impl From<RawProc> for ProcParams {
    fn from(r: RawProc) -> Self {
        Self {
            min_pixels: r.size.shortest_edge,
            max_pixels: r.size.longest_edge,
            patch_size: r.patch_size,
            temporal_patch_size: r.temporal_patch_size,
            merge_size: r.merge_size,
            mean: r.image_mean,
            std: r.image_std,
        }
    }
}

#[derive(Deserialize)]
struct RawTop {
    vision_config: VisionConfig,
    #[serde(flatten)]
    tokens: VisionTokens,
}

/// Everything the vision side needs from a model directory.
#[derive(Debug, Clone)]
pub struct ModelVisionInfo {
    pub vision: VisionConfig,
    pub tokens: VisionTokens,
    pub proc: ProcessorConfig,
}

impl ModelVisionInfo {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let d = model_dir.as_ref();
        let top: RawTop = serde_json::from_str(&std::fs::read_to_string(d.join("config.json")).context("config.json")?)?;
        let mut proc = ProcessorConfig::default();
        if let Ok(s) = std::fs::read_to_string(d.join("preprocessor_config.json")) {
            proc.image = serde_json::from_str::<RawProc>(&s).context("preprocessor_config.json")?.into();
        }
        if let Ok(s) = std::fs::read_to_string(d.join("video_preprocessor_config.json")) {
            proc.video = serde_json::from_str::<RawProc>(&s).context("video_preprocessor_config.json")?.into();
        }
        Ok(Self { vision: top.vision_config, tokens: top.tokens, proc })
    }
}

impl Default for ModelVisionInfo {
    fn default() -> Self {
        Self { vision: VisionConfig::default(), tokens: VisionTokens::default(), proc: ProcessorConfig::default() }
    }
}
