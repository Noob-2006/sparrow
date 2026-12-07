//! GPU vision tower (BF16 weights, f32 residual stream) and the `VisionEncoder` implementation.
//!
//! Per block: LN1 -> qkv GEMM (+bias, f32) -> 2-D RoPE on q,k + fp16 conversion -> flash attention (fp16 mma,
//! f32 softmax/accumulators) within each segment
//! (one segment per image / per video frame group = HF cu_seqlens) -> proj GEMM (+bias, += residual) ->
//! LN2 -> fc1 GEMM (+bias, gelu_tanh) -> fc2 GEMM (+bias, += residual). Then the merger:
//! LN (per patch) -> view [n/4, 4608] -> fc1 (+bias, exact GELU) -> fc2 (+bias) -> bf16 [n/4, 2048].
use crate::config::{ModelVisionInfo, VisionConfig};
use crate::preprocess::{self, Preprocessed};
use crate::weights::VisionWeights;
use anyhow::{Result, anyhow, bail};
use moe_api::cuda::{self, cudaStream_t};
use moe_api::{DType, DevPtr, DeviceBuffer, Stream, VisionEncoder, VisualEmbeds, VisualInput};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;
use std::time::Instant;

unsafe extern "C" {
    fn moe_vision_gemm_bf16(
        a: *const c_void,
        lda: c_int,
        w: *const c_void,
        ldw: c_int,
        bias: *const c_void,
        c: *mut c_void,
        ldc: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        epi: c_int,
        s: cudaStream_t,
    ) -> c_int;
    fn moe_vision_layernorm(x: *const f32, w: *const c_void, b: *const c_void, y: *mut c_void, rows: c_int, dim: c_int, eps: f32, s: cudaStream_t) -> c_int;
    fn moe_vision_rope(qkv: *const f32, out: *mut c_void, cos: *const f32, sin: *const f32, n: c_int, heads: c_int, hd: c_int, s: cudaStream_t) -> c_int;
    fn moe_vision_pos_add(resid: *mut f32, table: *const c_void, idx: *const i32, wts: *const f32, n: c_int, dim: c_int, s: cudaStream_t) -> c_int;
    fn moe_vision_attention(
        qkv: *const c_void,
        out: *mut c_void,
        tiles: *const i32,
        n_tiles: c_int,
        heads: c_int,
        head_dim: c_int,
        ld: c_int,
        k_off: c_int,
        v_off: c_int,
        ldo: c_int,
        scale: f32,
        s: cudaStream_t,
    ) -> c_int;
    fn moe_vision_tile_q() -> c_int;
}

pub const EPI_BF16: i32 = 0;
pub const EPI_GELU_TANH: i32 = 1;
pub const EPI_GELU_ERF: i32 = 2;
pub const EPI_F32: i32 = 3;
pub const EPI_F32_ADD: i32 = 4;

fn ck(code: c_int, op: &'static str) -> Result<()> {
    if code != 0 {
        bail!("{op}: invalid arguments (code {code})");
    }
    cuda::last_error(op)?;
    Ok(())
}

/// Y[m, n] (+)= X[m, k] · W[n, k]^T + b, epilogue `epi`. Leading dimensions in elements.
#[allow(clippy::too_many_arguments)]
pub fn gemm(x: DevPtr, lda: usize, w: DevPtr, b: DevPtr, y: DevPtr, ldc: usize, m: usize, n: usize, k: usize, epi: i32, s: &Stream) -> Result<()> {
    let bias = if b == DevPtr::NULL { std::ptr::null() } else { b.as_ptr() };
    ck(
        unsafe {
            moe_vision_gemm_bf16(x.as_ptr(), lda as c_int, w.as_ptr(), k as c_int, bias, y.as_mut_ptr(), ldc as c_int, m as c_int, n as c_int, k as c_int, epi, s.raw())
        },
        "moe_vision_gemm_bf16",
    )
}

pub fn layernorm(x: DevPtr, w: DevPtr, b: DevPtr, y: DevPtr, rows: usize, dim: usize, s: &Stream) -> Result<()> {
    ck(unsafe { moe_vision_layernorm(x.as_ptr(), w.as_ptr(), b.as_ptr(), y.as_mut_ptr(), rows as c_int, dim as c_int, 1e-6, s.raw()) }, "moe_vision_layernorm")
}

#[derive(Clone, Copy, Default)]
struct Lin {
    w: DevPtr,
    b: DevPtr,
}
#[derive(Clone, Copy, Default)]
struct Norm {
    w: DevPtr,
    b: DevPtr,
}
#[derive(Clone, Copy, Default)]
struct Block {
    norm1: Norm,
    qkv: Lin,
    proj: Lin,
    norm2: Norm,
    fc1: Lin,
    fc2: Lin,
}

/// Per-stage timings of the last `forward` (milliseconds).
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub preprocess_ms: f64,
    /// f32 -> bf16 pixel conversion on the host.
    pub upload_ms: f64,
    pub gpu_ms: f64,
    pub total_ms: f64,
    pub n_patches: usize,
}

/// The vision tower resident on the GPU.
pub struct VisionTower {
    cfg: VisionConfig,
    weights: DeviceBuffer,
    patch: Lin,
    pos_embed: DevPtr,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_fc1: Lin,
    merger_fc2: Lin,
    ws: Workspace,
}

#[derive(Default)]
struct Workspace {
    cap: usize,
    bufs: Vec<DeviceBuffer>,
    small: Option<DeviceBuffer>,
    small_cap: usize,
}

impl VisionTower {
    /// Upload all `model.visual.*` tensors (BF16) into one device buffer (~0.89 GB).
    pub fn load(cfg: &VisionConfig, w: &VisionWeights, s: &Stream) -> Result<Self> {
        if !cfg.deepstack_visual_indexes.is_empty() {
            bail!("deepstack_visual_indexes {:?} not supported", cfg.deepstack_visual_indexes);
        }
        if cfg.hidden_act != "gelu_pytorch_tanh" {
            bail!("unsupported vision hidden_act {}", cfg.hidden_act);
        }
        let mut names: Vec<(String, Vec<usize>)> = vec![];
        let (hd, inter, mh) = (cfg.hidden_size, cfg.intermediate_size, cfg.hidden_size * cfg.merge_unit());
        let mut want = |n: &str, shape: Vec<usize>| names.push((n.to_string(), shape));
        want("patch_embed.proj.weight", vec![hd, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size]);
        want("patch_embed.proj.bias", vec![hd]);
        want("pos_embed.weight", vec![cfg.num_position_embeddings, hd]);
        for l in 0..cfg.depth {
            for (n, sh) in [
                ("norm1.weight", vec![hd]),
                ("norm1.bias", vec![hd]),
                ("attn.qkv.weight", vec![3 * hd, hd]),
                ("attn.qkv.bias", vec![3 * hd]),
                ("attn.proj.weight", vec![hd, hd]),
                ("attn.proj.bias", vec![hd]),
                ("norm2.weight", vec![hd]),
                ("norm2.bias", vec![hd]),
                ("mlp.linear_fc1.weight", vec![inter, hd]),
                ("mlp.linear_fc1.bias", vec![inter]),
                ("mlp.linear_fc2.weight", vec![hd, inter]),
                ("mlp.linear_fc2.bias", vec![hd]),
            ] {
                want(&format!("blocks.{l}.{n}"), sh);
            }
        }
        want("merger.norm.weight", vec![hd]);
        want("merger.norm.bias", vec![hd]);
        want("merger.linear_fc1.weight", vec![mh, mh]);
        want("merger.linear_fc1.bias", vec![mh]);
        want("merger.linear_fc2.weight", vec![cfg.out_hidden_size, mh]);
        want("merger.linear_fc2.bias", vec![cfg.out_hidden_size]);

        let mut offs = vec![];
        let mut total = 0usize;
        for (n, shape) in &names {
            let (dt, sh, bytes) = w.tensor(n)?;
            if dt != DType::BF16 {
                bail!("{n}: expected BF16, got {dt:?}");
            }
            if &sh != shape {
                bail!("{n}: shape {sh:?}, expected {shape:?}");
            }
            offs.push(total);
            total += bytes.len().div_ceil(256) * 256;
        }
        let buf = DeviceBuffer::new(total)?;
        for ((n, _), &o) in names.iter().zip(&offs) {
            let (_, _, bytes) = w.tensor(n)?;
            cuda::memcpy_h2d(buf.ptr().offset(o), bytes.as_ptr(), bytes.len(), s)?;
        }
        s.synchronize()?;
        let p = |i: usize| buf.ptr().offset(offs[i]);
        let mut i = 0;
        let mut next = || {
            i += 1;
            p(i - 1)
        };
        let patch = Lin { w: next(), b: next() };
        let pos_embed = next();
        let mut blocks = vec![];
        for _ in 0..cfg.depth {
            blocks.push(Block {
                norm1: Norm { w: next(), b: next() },
                qkv: Lin { w: next(), b: next() },
                proj: Lin { w: next(), b: next() },
                norm2: Norm { w: next(), b: next() },
                fc1: Lin { w: next(), b: next() },
                fc2: Lin { w: next(), b: next() },
            });
        }
        let merger_norm = Norm { w: next(), b: next() };
        let merger_fc1 = Lin { w: next(), b: next() };
        let merger_fc2 = Lin { w: next(), b: next() };
        Ok(Self { cfg: cfg.clone(), weights: buf, patch, pos_embed, blocks, merger_norm, merger_fc1, merger_fc2, ws: Workspace::default() })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights.len()
    }
    pub fn workspace_bytes(&self) -> usize {
        self.ws.bufs.iter().map(|b| b.len()).sum::<usize>() + self.ws.small.as_ref().map(|b| b.len()).unwrap_or(0)
    }
    /// Free the activation workspace (weights stay).
    pub fn trim(&mut self) {
        self.ws = Workspace::default();
    }

    fn ensure_ws(&mut self, n: usize, small_bytes: usize) -> Result<()> {
        let c = &self.cfg;
        if n > self.ws.cap {
            let cap = n.next_multiple_of(256);
            self.ws.bufs.clear();
            let hd = c.hidden_size;
            for bytes in [
                cap * hd * 4,                    // 0 resid f32
                cap * hd * 2,                    // 1 ln out bf16 (also pixel input / merger LN)
                cap * 3 * hd * 4,                // 2 qkv f32 (GEMM output)
                cap * hd * 2,                    // 3 attn out bf16
                cap * c.intermediate_size.max(c.patch_dim()) * 2, // 4 mlp hidden bf16 / pixels
                cap * 3 * hd * 2,                // 5 qkv fp16 (after RoPE; attention input)
            ] {
                self.ws.bufs.push(DeviceBuffer::new(bytes)?);
            }
            self.ws.cap = cap;
        }
        if small_bytes > self.ws.small_cap {
            let cap = small_bytes.next_multiple_of(1 << 16);
            self.ws.small = Some(DeviceBuffer::new(cap)?);
            self.ws.small_cap = cap;
        }
        Ok(())
    }

    /// Run the tower on preprocessed pixels (bf16 bits, [n, patch_dim]) with pre-merge grid `grid`.
    /// Returns bf16 [n / merge_unit, out_hidden] in a new device buffer. Asynchronous on `s`.
    pub fn forward(&mut self, pixels_bf16: &[u16], grid: [usize; 3], s: &Stream) -> Result<DeviceBuffer> {
        let c = self.cfg.clone();
        let n = grid[0] * grid[1] * grid[2];
        if pixels_bf16.len() != n * c.patch_dim() {
            bail!("pixel buffer has {} values, expected {} x {}", pixels_bf16.len(), n, c.patch_dim());
        }
        if grid[1] % c.spatial_merge_size != 0 || grid[2] % c.spatial_merge_size != 0 {
            bail!("grid {grid:?} not divisible by the merge size");
        }
        let (hd, heads, hdim) = (c.hidden_size, c.num_heads, c.head_dim());
        let half = hdim / 2;
        let host = HostTables::new(&c, grid);
        let small_bytes = host.bytes();
        self.ensure_ws(n, small_bytes)?;
        let b = |i: usize| self.ws.bufs[i].ptr();
        let (resid, lnb, qkv, attn, mlp, qkv16) = (b(0), b(1), b(2), b(3), b(4), b(5));
        let small = self.ws.small.as_ref().unwrap().ptr();
        // small tables: [idx i32 n*4][wts f32 n*4][cos f32 n*half][sin f32 n*half][tiles i32 4*nt]
        let o_idx = 0;
        let o_wts = o_idx + n * 16;
        let o_cos = o_wts + n * 16;
        let o_sin = o_cos + n * half * 4;
        let o_tiles = o_sin + n * half * 4;
        let up = |off: usize, bytes: &[u8]| cuda::memcpy_h2d(small.offset(off), bytes.as_ptr(), bytes.len(), s);
        up(o_idx, bytemuck::cast_slice(&host.idx))?;
        up(o_wts, bytemuck::cast_slice(&host.wts))?;
        up(o_cos, bytemuck::cast_slice(&host.cos))?;
        up(o_sin, bytemuck::cast_slice(&host.sin))?;
        up(o_tiles, bytemuck::cast_slice(&host.tiles))?;
        // pixels -> mlp buffer (bf16 [n, 1536])
        cuda::memcpy_h2d(mlp, pixels_bf16.as_ptr() as *const u8, pixels_bf16.len() * 2, s)?;

        // patch embed (conv3d with stride = kernel == linear over the flattened patch) -> f32 residual
        gemm(mlp, c.patch_dim(), self.patch.w, self.patch.b, resid, hd, n, hd, c.patch_dim(), EPI_F32, s)?;
        ck(
            unsafe {
                moe_vision_pos_add(resid.as_mut_ptr(), self.pos_embed.as_ptr(), small.offset(o_idx).as_ptr(), small.offset(o_wts).as_ptr(), n as c_int, hd as c_int, s.raw())
            },
            "moe_vision_pos_add",
        )?;
        let scale = 1.0 / (hdim as f32).sqrt();
        let n_tiles = host.tiles.len() / 4;
        for blk in &self.blocks {
            layernorm(resid, blk.norm1.w, blk.norm1.b, lnb, n, hd, s)?;
            gemm(lnb, hd, blk.qkv.w, blk.qkv.b, qkv, 3 * hd, n, 3 * hd, hd, EPI_F32, s)?;
            ck(
                unsafe {
                    moe_vision_rope(qkv.as_ptr(), qkv16.as_mut_ptr(), small.offset(o_cos).as_ptr(), small.offset(o_sin).as_ptr(), n as c_int, heads as c_int, hdim as c_int, s.raw())
                },
                "moe_vision_rope",
            )?;
            ck(
                unsafe {
                    moe_vision_attention(
                        qkv16.as_ptr(),
                        attn.as_mut_ptr(),
                        small.offset(o_tiles).as_ptr(),
                        n_tiles as c_int,
                        heads as c_int,
                        hdim as c_int,
                        (3 * hd) as c_int,
                        hd as c_int,
                        (2 * hd) as c_int,
                        hd as c_int,
                        scale,
                        s.raw(),
                    )
                },
                "moe_vision_attention",
            )?;
            gemm(attn, hd, blk.proj.w, blk.proj.b, resid, hd, n, hd, hd, EPI_F32_ADD, s)?;
            layernorm(resid, blk.norm2.w, blk.norm2.b, lnb, n, hd, s)?;
            gemm(lnb, hd, blk.fc1.w, blk.fc1.b, mlp, c.intermediate_size, n, c.intermediate_size, hd, EPI_GELU_TANH, s)?;
            gemm(mlp, c.intermediate_size, blk.fc2.w, blk.fc2.b, resid, hd, n, hd, c.intermediate_size, EPI_F32_ADD, s)?;
        }
        // merger
        let mu = c.merge_unit();
        let (nm, mh) = (n / mu, hd * mu);
        layernorm(resid, self.merger_norm.w, self.merger_norm.b, lnb, n, hd, s)?;
        gemm(lnb, mh, self.merger_fc1.w, self.merger_fc1.b, mlp, mh, nm, mh, mh, EPI_GELU_ERF, s)?;
        let out = DeviceBuffer::new(nm * c.out_hidden_size * 2)?;
        gemm(mlp, mh, self.merger_fc2.w, self.merger_fc2.b, out.ptr(), c.out_hidden_size, nm, c.out_hidden_size, mh, EPI_BF16, s)?;
        Ok(out)
    }

    /// Debug: residual stream after the patch embedding + position embedding (f32 [n, hidden]).
    pub fn debug_embed(&mut self, pixels_bf16: &[u16], grid: [usize; 3], s: &Stream) -> Result<Vec<f32>> {
        let c = self.cfg.clone();
        let n = grid.iter().product::<usize>();
        let host = HostTables::new(&c, grid);
        self.ensure_ws(n, host.bytes())?;
        let (resid, mlp) = (self.ws.bufs[0].ptr(), self.ws.bufs[4].ptr());
        let small = self.ws.small.as_ref().unwrap().ptr();
        cuda::memcpy_h2d(small, host.idx.as_ptr() as *const u8, n * 16, s)?;
        cuda::memcpy_h2d(small.offset(n * 16), host.wts.as_ptr() as *const u8, n * 16, s)?;
        cuda::memcpy_h2d(mlp, pixels_bf16.as_ptr() as *const u8, pixels_bf16.len() * 2, s)?;
        gemm(mlp, c.patch_dim(), self.patch.w, self.patch.b, resid, c.hidden_size, n, c.hidden_size, c.patch_dim(), EPI_F32, s)?;
        ck(
            unsafe { moe_vision_pos_add(resid.as_mut_ptr(), self.pos_embed.as_ptr(), small.as_ptr(), small.offset(n * 16).as_ptr(), n as c_int, c.hidden_size as c_int, s.raw()) },
            "pos_add",
        )?;
        let mut out = vec![0f32; n * c.hidden_size];
        cuda::memcpy_d2h(out.as_mut_ptr() as *mut u8, resid, out.len() * 4, s)?;
        s.synchronize()?;
        Ok(out)
    }
}

/// Host-side per-patch tables: position-embedding interpolation taps, rotary cos/sin, attention tiles.
pub struct HostTables {
    pub idx: Vec<i32>,
    pub wts: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub tiles: Vec<i32>,
}

impl HostTables {
    pub fn new(c: &VisionConfig, grid: [usize; 3]) -> Self {
        let (t, h, w) = (grid[0], grid[1], grid[2]);
        let m = c.spatial_merge_size;
        let side = (c.num_position_embeddings as f64).sqrt() as usize;
        let hdim = c.head_dim();
        let nf = hdim / 4; // frequencies per axis (18)
        let half = hdim / 2;
        // inv_freq = 1 / theta^(arange(0, dim/2, 2) / (dim/2)) in f32
        let sd = (hdim / 2) as f32;
        let inv: Vec<f32> = (0..nf).map(|j| 1.0f32 / (c.rope_theta as f32).powf((2 * j) as f32 / sd)).collect();
        // per-axis bilinear taps (align_corners=True), f32 like HF
        let taps = |index: usize, size: usize| -> ([usize; 2], [f32; 2]) {
            let src = (index as f32 * (side - 1) as f32) / ((size.max(2) - 1) as f32);
            let fl = src.floor();
            let mut tp = [0usize; 2];
            let mut wt = [0f32; 2];
            for o in 0..2 {
                let raw = fl as i64 + o as i64;
                tp[o] = raw.clamp(0, side as i64 - 1) as usize;
                let dist = (src - fl - o as f32).abs();
                wt[o] = (1.0 - dist).max(0.0);
            }
            (tp, wt)
        };
        let n = t * h * w;
        let (mut idx, mut wts) = (Vec::with_capacity(n * 4), Vec::with_capacity(n * 4));
        let (mut cos, mut sin) = (Vec::with_capacity(n * half), Vec::with_capacity(n * half));
        for _ in 0..t {
            for bh in 0..h / m {
                for bw in 0..w / m {
                    for mh in 0..m {
                        for mw in 0..m {
                            let (row, col) = (bh * m + mh, bw * m + mw);
                            let (ht, hw_) = taps(row, h);
                            let (wt, ww) = taps(col, w);
                            for a in 0..2 {
                                for b in 0..2 {
                                    idx.push((ht[a] * side + wt[b]) as i32);
                                    wts.push(hw_[a] * ww[b]);
                                }
                            }
                            for f in 0..nf {
                                let x = row as f32 * inv[f];
                                cos.push(x.cos());
                                sin.push(x.sin());
                            }
                            for f in 0..nf {
                                let x = col as f32 * inv[f];
                                cos.push(x.cos());
                                sin.push(x.sin());
                            }
                        }
                    }
                }
            }
        }
        // one attention segment per temporal group (HF get_vision_cu_seqlens, merge_temporal=False)
        let tq = unsafe { moe_vision_tile_q() } as usize;
        let mut tiles = vec![];
        for f in 0..t {
            let (s0, s1) = (f * h * w, (f + 1) * h * w);
            let mut q = s0;
            while q < s1 {
                tiles.extend_from_slice(&[q as i32, (q + tq).min(s1) as i32, s0 as i32, s1 as i32]);
                q += tq;
            }
        }
        Self { idx, wts, cos, sin, tiles }
    }
    fn bytes(&self) -> usize {
        (self.idx.len() + self.wts.len() + self.cos.len() + self.sin.len() + self.tiles.len()) * 4
    }
}

// ───────────────────────────── VisionEncoder ─────────────────────────────

/// `moe_api::VisionEncoder` for Qwen4: HF-exact preprocessing on the host + GPU tower.
/// Weights are loaded lazily on the first `encode` (or by `load`) and can be dropped with `unload`.
pub struct QwenVisionEncoder {
    pub info: ModelVisionInfo,
    model_dir: PathBuf,
    tower: Option<VisionTower>,
    /// Keep weights resident between calls (default true). If false, weights are freed after every encode.
    pub keep_loaded: bool,
    pub last: Timings,
}

impl QwenVisionEncoder {
    pub fn new(model_dir: impl Into<PathBuf>) -> Result<Self> {
        let model_dir = model_dir.into();
        let info = ModelVisionInfo::load(&model_dir)?;
        Ok(Self { info, model_dir, tower: None, keep_loaded: true, last: Timings::default() })
    }
    pub fn is_loaded(&self) -> bool {
        self.tower.is_some()
    }
    pub fn load(&mut self, s: &Stream) -> Result<()> {
        if self.tower.is_none() {
            let w = VisionWeights::open(&self.model_dir)?;
            self.tower = Some(VisionTower::load(&self.info.vision, &w, s)?);
        }
        Ok(())
    }
    /// Load from an already-open weight source (e.g. the engine's `WeightSource`).
    pub fn load_from(&mut self, w: &VisionWeights, s: &Stream) -> Result<()> {
        if self.tower.is_none() {
            self.tower = Some(VisionTower::load(&self.info.vision, w, s)?);
        }
        Ok(())
    }
    pub fn unload(&mut self) {
        self.tower = None;
    }
    pub fn tower_mut(&mut self) -> Option<&mut VisionTower> {
        self.tower.as_mut()
    }
    /// Preprocess on the host (exposed for benchmarking/tests).
    pub fn preprocess(&self, input: &VisualInput) -> Result<Preprocessed> {
        preprocess::preprocess(input, &self.info.proc)
    }
    /// Encode an already-preprocessed input.
    pub fn encode_preprocessed(&mut self, pp: &Preprocessed, s: &Stream) -> Result<VisualEmbeds> {
        self.load(s)?;
        let t0 = Instant::now();
        let px = preprocess::f32_to_bf16_bits(&pp.pixels);
        let tower = self.tower.as_mut().ok_or_else(|| anyhow!("vision tower not loaded"))?;
        self.last.upload_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let embeds = tower.forward(&px, pp.grid_thw, s)?;
        s.synchronize()?;
        self.last.gpu_ms = t1.elapsed().as_secs_f64() * 1e3;
        self.last.n_patches = pp.n_patches();
        let m = self.info.vision.spatial_merge_size;
        let g = pp.grid_thw;
        if !self.keep_loaded {
            self.unload();
        }
        Ok(VisualEmbeds { grid_thw: [g[0] as u32, (g[1] / m) as u32, (g[2] / m) as u32], embeds })
    }
}

impl VisionEncoder for QwenVisionEncoder {
    fn num_tokens(&self, width: u32, height: u32, frames: usize) -> usize {
        preprocess::grid_for(width as usize, height as usize, frames, &self.info.proc)
            .map(|g| crate::rope::merged_tokens(g, self.info.vision.spatial_merge_size))
            .unwrap_or(0)
    }
    fn encode(&mut self, input: &VisualInput, stream: &Stream) -> Result<VisualEmbeds> {
        let t0 = Instant::now();
        let pp = self.preprocess(input)?;
        let pre = t0.elapsed().as_secs_f64() * 1e3;
        let out = self.encode_preprocessed(&pp, stream)?;
        self.last.preprocess_ms = pre;
        self.last.total_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }
}
