//! Images and videos in chat requests: OpenAI-style content parts -> decoded RGB frames -> the
//! expanded multimodal prompt (placeholder runs, MRoPE positions, rope delta) that the engine thread
//! feeds to `VisionEncoder::encode` + `CausalLm::forward_mm`.
//!
//! Accepted content parts (inside `messages[i].content` arrays):
//! * `{"type":"image_url","image_url":{"url":U}}` or `{"type":"image_url","image_url":U}`
//! * `{"type":"image","image":U}` (also `"url"` / `"path"` instead of `"image"`)
//! * `{"type":"video","video":[U0,U1,...],"fps":F}` - a video as a list of frames (same size)
//! * `{"type":"video_url","video_url":{"url":[U0,...] | "frames":[U0,...],"fps":F}}`
//!
//! `U` = `data:image/<png|jpeg|webp|gif|bmp>;base64,...`, `file://path` or a local path (http(s) URLs
//! are rejected). `fps` = rate at which the frames were sampled (default 2.0, as qwen-vl-utils); it only
//! changes the `<t seconds>` timestamps written in front of each frame pair. Encoded video files
//! (mp4, ...) are not decoded: sample frames client-side.
use crate::tokenizer::TextCodec;
use anyhow::{Context, Result, anyhow, bail};
use moe_api::VisualInput;
use moe_vision::preprocess::{grid_for, load_image_ref};
use moe_vision::rope::{self, TokType};
use moe_vision::{ModelVisionInfo, ProcessorConfig};
use serde_json::Value;
use std::path::Path;

pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
/// Upper bound on frames per video (32 frames of 448x448 = 3136 LLM tokens).
pub const MAX_VIDEO_FRAMES: usize = 256;

/// What prompt building needs to know about the vision side (no GPU involved).
#[derive(Debug, Clone)]
pub struct VisionPromptConfig {
    pub proc: ProcessorConfig,
    pub spatial_merge: usize,
    pub temporal_patch: usize,
}

impl Default for VisionPromptConfig {
    fn default() -> Self {
        Self { proc: ProcessorConfig::default(), spatial_merge: 2, temporal_patch: 2 }
    }
}

impl VisionPromptConfig {
    /// config.json + preprocessor_config.json + video_preprocessor_config.json of the checkpoint.
    pub fn from_model_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let info = ModelVisionInfo::load(dir)?;
        Ok(Self { proc: info.proc, spatial_merge: info.vision.spatial_merge_size, temporal_patch: info.vision.temporal_patch_size })
    }
}

/// One decoded image (1 frame) or video (several frames) plus the video frame rate.
pub struct Visual {
    pub input: VisualInput,
    pub fps: f64,
}

impl Visual {
    pub fn is_video(&self) -> bool {
        self.input.frames.len() > 1
    }
}

fn load_rgb(u: &Value) -> Result<(u32, u32, Vec<u8>)> {
    let s = u.as_str().ok_or_else(|| anyhow!("image reference must be a string (data: URL or file path)"))?;
    load_image_ref(s)
}

fn frames_input(list: &[Value]) -> Result<VisualInput> {
    if list.is_empty() {
        bail!("video has no frames");
    }
    if list.len() > MAX_VIDEO_FRAMES {
        bail!("video has {} frames (max {MAX_VIDEO_FRAMES})", list.len());
    }
    let mut frames = Vec::with_capacity(list.len());
    let (mut w0, mut h0) = (0, 0);
    for (i, f) in list.iter().enumerate() {
        let (w, h, rgb) = load_rgb(f).with_context(|| format!("video frame {i}"))?;
        if i == 0 {
            (w0, h0) = (w, h);
        } else if (w, h) != (w0, h0) {
            bail!("video frame {i} is {w}x{h}, frame 0 is {w0}x{h0}: all frames must have the same size");
        }
        frames.push(rgb);
    }
    if frames.len() == 1 {
        bail!("a video needs at least 2 frames; send a single frame as an image part");
    }
    Ok(VisualInput { width: w0, height: h0, frames })
}

/// Decode one image/video content part (see the module docs for the formats).
pub fn parse_visual_part(part: &Value, default_fps: f64) -> Result<Visual> {
    let ty = part.get("type").and_then(Value::as_str).unwrap_or("");
    let fps_of = |v: Option<&Value>| -> Result<f64> {
        match v.and_then(|o| o.get("fps")).or_else(|| part.get("fps")) {
            None | Some(Value::Null) => Ok(default_fps),
            Some(f) => {
                let f = f.as_f64().ok_or_else(|| anyhow!("fps must be a number"))?;
                if !(f > 0.0 && f.is_finite()) {
                    bail!("fps must be > 0");
                }
                Ok(f)
            }
        }
    };
    match ty {
        "image_url" | "image" => {
            let r = match ty {
                "image_url" => match part.get("image_url") {
                    Some(Value::Object(o)) => o.get("url"),
                    other => other,
                },
                _ => part.get("image").or_else(|| part.get("url")).or_else(|| part.get("path")),
            }
            .ok_or_else(|| anyhow!("{ty} part without an image reference"))?;
            let (w, h, rgb) = load_rgb(r)?;
            Ok(Visual { input: VisualInput { width: w, height: h, frames: vec![rgb] }, fps: default_fps })
        }
        "video" | "video_url" => {
            let (holder, list) = match ty {
                "video" => (None, part.get("video")),
                _ => match part.get("video_url") {
                    Some(o @ Value::Object(m)) => (Some(o), m.get("frames").or_else(|| m.get("url"))),
                    other => (None, other),
                },
            };
            let list = list.ok_or_else(|| anyhow!("{ty} part without frames"))?;
            let list = list.as_array().ok_or_else(|| {
                anyhow!("{ty}: send the video as a list of frame images (data: URLs or paths); encoded video files are not supported")
            })?;
            Ok(Visual { input: frames_input(list)?, fps: fps_of(holder)? })
        }
        other => bail!("not a visual content part: {other:?}"),
    }
}

/// One visual of an expanded prompt.
pub struct MmVisual {
    /// Offset of its first placeholder (`<|image_pad|>` / `<|video_pad|>`) in `MmPrompt::tokens`. Video
    /// placeholders are not contiguous (timestamps and vision_start/end between frame groups); the
    /// embedding rows map in order onto the pads at/after this offset, see `pad_spans`.
    pub offset: usize,
    pub kind: TokType,
    /// HF grid_thw before the spatial merge.
    pub grid: [usize; 3],
    /// Number of LLM tokens (= embedding rows) = t*h*w / merge^2.
    pub n_tokens: usize,
    pub input: VisualInput,
}

/// Expanded multimodal prompt.
pub struct MmPrompt {
    pub tokens: Vec<u32>,
    pub rope_pos: Vec<[i64; 3]>,
    pub rope_delta: i64,
    pub visuals: Vec<MmVisual>,
}

impl std::fmt::Debug for MmPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmPrompt")
            .field("tokens", &self.tokens.len())
            .field("rope_delta", &self.rope_delta)
            .field("visuals", &self.visuals.iter().map(|v| (v.offset, v.kind, v.grid)).collect::<Vec<_>>())
            .finish()
    }
}

impl MmPrompt {
    /// Contiguous placeholder runs of visual `i` as (token offset, embedding row offset, len).
    /// An image is one run; a video has one run per temporal frame group.
    pub fn pad_spans(&self, i: usize, pad_id: u32) -> Vec<(usize, usize, usize)> {
        let v = &self.visuals[i];
        let mut spans = vec![];
        let (mut pos, mut row) = (v.offset, 0usize);
        while row < v.n_tokens && pos < self.tokens.len() {
            if self.tokens[pos] != pad_id {
                pos += 1;
                continue;
            }
            let start = pos;
            while pos < self.tokens.len() && self.tokens[pos] == pad_id && row + (pos - start) < v.n_tokens {
                pos += 1;
            }
            spans.push((start, row, pos - start));
            row += pos - start;
        }
        spans
    }
}

/// `base_ids` = chat-template tokens with ONE pad per visual (as `chat_template::encode_with_visuals` +
/// `to_tokens` produce them); `visuals` in the same order as the parts were emitted. Expands the pads like
/// `Qwen4VLProcessor` and computes `get_rope_index`.
pub fn build_mm_prompt(base_ids: &[u32], visuals: Vec<Visual>, codec: &dyn TextCodec, cfg: &VisionPromptConfig) -> Result<MmPrompt> {
    let image_id = codec.token_id(IMAGE_PAD).ok_or_else(|| anyhow!("tokenizer has no {IMAGE_PAD}"))?;
    let video_id = codec.token_id(VIDEO_PAD).ok_or_else(|| anyhow!("tokenizer has no {VIDEO_PAD}"))?;
    let m = cfg.spatial_merge;
    let mut grids = Vec::with_capacity(visuals.len());
    let (mut image_runs, mut video_runs) = (vec![], vec![]);
    let (mut image_grids, mut video_grids) = (vec![], vec![]);
    for (i, v) in visuals.iter().enumerate() {
        let n_frames = v.input.frames.len();
        let px = v.input.width as usize * v.input.height as usize * 3;
        if v.input.frames.iter().any(|f| f.len() != px) {
            bail!("visual {i}: frame size does not match {}x{}", v.input.width, v.input.height);
        }
        let g = grid_for(v.input.width as usize, v.input.height as usize, n_frames, &cfg.proc).with_context(|| format!("visual {i}"))?;
        if v.is_video() {
            let s = rope::video_replacement(g, n_frames, v.fps, cfg.temporal_patch, m);
            video_runs.push(codec.encode(&s, true)?);
            video_grids.push(g);
        } else {
            image_runs.push(vec![image_id; rope::merged_tokens(g, m)]);
            image_grids.push(g);
        }
        grids.push(g);
    }
    let (tokens, placed) = rope::expand_pads(base_ids, image_id, video_id, &image_runs, &video_runs)?;
    let (rope_pos, rope_delta) = rope::get_rope_index(&tokens, image_id, video_id, &image_grids, &video_grids, m)?;
    // `placed` lists visuals in order of appearance, which is the emission order of `visuals`
    let mut out = Vec::with_capacity(visuals.len());
    for ((v, g), (kind, offset)) in visuals.into_iter().zip(grids).zip(placed) {
        let want = if v.is_video() { TokType::Video } else { TokType::Image };
        if kind != want {
            bail!("visual parts and placeholders are out of order");
        }
        out.push(MmVisual { offset, kind, grid: g, n_tokens: rope::merged_tokens(g, m), input: v.input });
    }
    Ok(MmPrompt { tokens, rope_pos, rope_delta, visuals: out })
}

/// Parse all visual parts (emission order) and build the expanded prompt.
pub fn prompt_from_parts(base_ids: &[u32], parts: &[Value], codec: &dyn TextCodec, cfg: &VisionPromptConfig) -> Result<MmPrompt> {
    let fps = cfg.proc.default_video_fps as f64;
    let visuals = parts
        .iter()
        .enumerate()
        .map(|(i, p)| parse_visual_part(p, fps).with_context(|| format!("content part with visual #{i}")))
        .collect::<Result<Vec<_>>>()?;
    build_mm_prompt(base_ids, visuals, codec, cfg)
}
