//! (a) Cross-layer router predictor (GPU).
//!
//! At layer L the forward pass hands us either
//!  * the **hyper-connection state** `H` = the `hyper_input` that layer L's `mlp_hyper_connection`
//!    consumes, bf16 [T, hc_count*hidden] (dim 8192) — preferred, exact model path; or
//!  * the layer-L **MoE input** `x` (= mixed_input), bf16 [T, hidden] (dim 2048) — fallback.
//!
//! For each target layer L+d (d in `distances`, default 1 and 2) we apply, per the HF qwen4_moe
//! modeling code, the *target layer's own* pre-MoE path to the current state:
//!   hn = RMSNorm_grouped(H, group=hidden, eps) * (1 + mlp_hyper_connection.hc_norm.w)
//!   a  = silu(input_mix_weight_down(hn) / hc_count);  g = sigmoid(input_mix_weight_up(a))
//!   x' = mean_s(g_s * hn_s)                       (= what layer L+d's MoE block would see)
//!   p  = softmax(mlp.gate.weight @ x')            (router; top-k with norm_topk_prob)
//! (In the dim-2048 fallback, x' = x, i.e. the target router applied to layer L's MoE input.)
//! The approximation is H_{L+d} ~ H_L (residual streams change slowly). Hint value for expert e of
//! target layer: conf_d * min(1, p_e / p_kth) where conf_d is the measured top-k precision for
//! distance d (calibrated online in `observe`).
use crate::ffi;
use crate::predictor::RoutingObserver;
use anyhow::{anyhow, bail, ensure, Result};
use moe_api::cuda::{check, memcpy_d2h};
use moe_api::{
    DType, DevPtr, DeviceBuffer, ExpertId, ExpertPredictor, Hidden, PinnedBuffer, Routing, Stream, TextConfig,
    WeightSource,
};

/// Device pointers of one target layer's prediction weights (all BF16 row-major, nn.Linear layout).
#[derive(Debug, Clone, Copy)]
pub struct LayerRouterWeights {
    /// `mlp.gate.weight` [num_experts, hidden]
    pub router: DevPtr,
    /// `mlp_hyper_connection.hc_norm.weight` [hc*hidden] (NULL => fallback mode only)
    pub hc_norm: DevPtr,
    /// `mlp_hyper_connection.input_mix_weight_down.weight` [hc_lowrank, hc*hidden]
    pub hc_down: DevPtr,
    /// `mlp_hyper_connection.input_mix_weight_up.weight` [hc*hidden, hc_lowrank]
    pub hc_up: DevPtr,
}
impl LayerRouterWeights {
    pub fn has_hc(&self) -> bool {
        self.hc_norm != DevPtr::NULL && self.hc_down != DevPtr::NULL && self.hc_up != DevPtr::NULL
    }
}

/// Per-layer weights; either borrowed device pointers (shared with M1) or owned uploads.
pub struct CrossLayerWeights {
    pub layers: Vec<Option<LayerRouterWeights>>,
    _owned: Vec<DeviceBuffer>,
}

/// Checkpoint prefix of a MoE layer (layer == num_hidden_layers is the MTP block).
pub fn layer_prefix(layer: usize, num_hidden_layers: usize) -> String {
    if layer >= num_hidden_layers {
        "mtp.layers.0.".to_string()
    } else {
        format!("model.language_model.layers.{layer}.")
    }
}

impl CrossLayerWeights {
    /// Borrow weights M1 already keeps in VRAM (BF16). No copies.
    pub fn from_device(layers: Vec<Option<LayerRouterWeights>>) -> Self {
        Self { layers, _owned: Vec::new() }
    }

    /// Upload own copies from host BF16 bytes: per layer (router, Some((hc_norm, down, up))).
    pub fn upload(layers: Vec<Option<(&[u8], Option<(&[u8], &[u8], &[u8])>)>>, stream: &Stream) -> Result<Self> {
        let mut owned = Vec::new();
        let mut out = Vec::new();
        let up = |b: &[u8], owned: &mut Vec<DeviceBuffer>| -> Result<DevPtr> {
            let d = DeviceBuffer::new(b.len())?;
            d.upload(b, stream)?;
            let p = d.ptr();
            owned.push(d);
            Ok(p)
        };
        for l in layers {
            out.push(match l {
                None => None,
                Some((router, hc)) => {
                    let router = up(router, &mut owned)?;
                    let (hc_norm, hc_down, hc_up) = match hc {
                        Some((n, d, u)) => (up(n, &mut owned)?, up(d, &mut owned)?, up(u, &mut owned)?),
                        None => (DevPtr::NULL, DevPtr::NULL, DevPtr::NULL),
                    };
                    Some(LayerRouterWeights { router, hc_norm, hc_down, hc_up })
                }
            });
        }
        stream.synchronize()?;
        Ok(Self { layers: out, _owned: owned })
    }

    /// Upload routers (+ mlp_hyper_connection weights if `include_hc`) of the main layers
    /// 0..num_hidden_layers from a checkpoint `WeightSource`. VRAM: ~1 MB/layer router-only,
    /// ~9.4 MB/layer with hc weights (~375 MB for 40 layers).
    pub fn from_weight_source(ws: &dyn WeightSource, include_hc: bool, stream: &Stream) -> Result<Self> {
        let cfg = ws.config();
        let n = cfg.num_hidden_layers;
        let get = |name: String| -> Result<&[u8]> {
            let t = ws.tensor(&name).ok_or_else(|| anyhow!("missing tensor {name}"))?;
            ensure!(t.dtype == DType::BF16, "{name}: expected BF16, got {:?}", t.dtype);
            Ok(t.bytes)
        };
        let mut layers = Vec::new();
        for l in 0..n {
            let p = layer_prefix(l, n);
            let router = get(format!("{p}mlp.gate.weight"))?;
            let hc = if include_hc {
                Some((
                    get(format!("{p}mlp_hyper_connection.hc_norm.weight"))?,
                    get(format!("{p}mlp_hyper_connection.input_mix_weight_down.weight"))?,
                    get(format!("{p}mlp_hyper_connection.input_mix_weight_up.weight"))?,
                ))
            } else {
                None
            };
            layers.push(Some((router, hc)));
        }
        Self::upload(layers, stream)
    }
}

#[derive(Debug, Clone)]
pub struct CrossLayerConfig {
    pub hidden: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub eps: f32,
    /// Only main decoder layers are predicted (the MTP block has a different input).
    pub num_main_layers: usize,
    /// Look-ahead distances in layers.
    pub distances: Vec<usize>,
    /// Hints emitted per target layer.
    pub n_hints: usize,
    /// Prior confidence per distance (replaced by the measured precision as routing is observed).
    pub conf: Vec<f32>,
    /// Only the last `max_tokens` rows of x are used (prefill: union over them).
    pub max_tokens: usize,
    /// With a hyper-state input, targets at distance <= this run the target layer's full
    /// hyper-connection path (~9.4 MB of BF16 weights per target); farther targets reuse the nearest
    /// target's MoE-input estimate with their own router only (1 MB). usize::MAX = always full path.
    pub hc_max_distance: usize,
}

impl CrossLayerConfig {
    pub fn from_text_config(c: &TextConfig) -> Self {
        Self {
            hidden: c.hidden_size,
            num_experts: c.num_experts,
            top_k: c.num_experts_per_tok,
            hc_count: c.hc_count,
            hc_lowrank: c.hc_lowrank,
            eps: c.rms_norm_eps as f32,
            num_main_layers: c.num_hidden_layers,
            distances: vec![1, 2],
            n_hints: 12,
            conf: vec![0.8, 0.6],
            max_tokens: 16,
            hc_max_distance: 1,
        }
    }
}

pub struct CrossLayerPredictor {
    cfg: CrossLayerConfig,
    w: CrossLayerWeights,
    hn: DeviceBuffer,
    a: DeviceBuffer,
    g: DeviceBuffer,
    mixed: DeviceBuffer,
    logits: DeviceBuffer,
    host: PinnedBuffer,
    /// (target layer, distance index, predicted top-k of the last token)
    pending: Vec<(usize, usize, Vec<u16>)>,
    /// Measured top-k precision per distance.
    precision: Vec<f32>,
    observed: Vec<u64>,
    /// Probabilities of the last `predict` call: per target (layer, [T, E]).
    last_probs: Vec<(usize, Vec<f32>)>,
}

impl CrossLayerPredictor {
    pub fn new(cfg: CrossLayerConfig, w: CrossLayerWeights) -> Result<Self> {
        let hcd = cfg.hc_count * cfg.hidden;
        let t = cfg.max_tokens.max(1);
        let nd = cfg.distances.len().max(1);
        let f = 4usize;
        Ok(Self {
            hn: DeviceBuffer::new(t * hcd * f)?,
            a: DeviceBuffer::new(t * cfg.hc_lowrank.max(1) * f)?,
            g: DeviceBuffer::new(t * hcd * f)?,
            mixed: DeviceBuffer::new(nd * t * cfg.hidden * f)?,
            logits: DeviceBuffer::new(nd * t * cfg.num_experts * f)?,
            host: PinnedBuffer::new(nd * t * cfg.num_experts * f)?,
            pending: Vec::new(),
            precision: cfg.conf.clone(),
            observed: vec![0; nd],
            last_probs: Vec::new(),
            cfg,
            w,
        })
    }

    pub fn set_hc_max_distance(&mut self, d: usize) {
        self.cfg.hc_max_distance = d;
    }
    pub fn config(&self) -> &CrossLayerConfig {
        &self.cfg
    }
    /// Measured top-k precision for each distance (fraction of predicted top-k actually routed).
    pub fn precision(&self) -> &[f32] {
        &self.precision
    }
    pub fn observed_counts(&self) -> &[u64] {
        &self.observed
    }
    /// Router probabilities computed by the last `predict` (target layer, f32 [T, E]).
    pub fn last_probs(&self) -> &[(usize, Vec<f32>)] {
        &self.last_probs
    }

    /// Run the GPU math for all targets of `layer`; returns (target layer, distance idx, probs [T,E]).
    fn compute(&mut self, layer: usize, x: &Hidden, stream: &Stream) -> Result<Vec<(usize, usize, Vec<f32>)>> {
        let c = &self.cfg;
        let (h, e, hc) = (c.hidden, c.num_experts, c.hc_count);
        let hcd = hc * h;
        ensure!(x.dim == h || x.dim == hcd, "predictor input dim {} (expected {h} or {hcd})", x.dim);
        let t = x.n_tokens.min(c.max_tokens.max(1));
        if t == 0 {
            return Ok(Vec::new());
        }
        let row0 = x.ptr.offset((x.n_tokens - t) * x.dim * 2);
        let s = stream.raw();
        let mut targets = Vec::new();
        // MoE-input estimate already computed for an earlier (nearer) target, reused by later ones
        let mut prev_mixed: Option<DevPtr> = None;
        for (di, &d) in c.distances.iter().enumerate() {
            let tl = layer + d;
            if tl >= c.num_main_layers {
                continue;
            }
            let Some(w) = self.w.layers.get(tl).copied().flatten() else { continue };
            let own = self.mixed.ptr().offset(di * c.max_tokens * h * 4);
            let use_hc = x.dim == hcd && (d <= c.hc_max_distance || prev_mixed.is_none());
            let mixed = unsafe {
                if use_hc {
                    if !w.has_hc() {
                        bail!("layer {tl}: hyper-connection weights not loaded but predictor got dim {hcd}");
                    }
                    let hn = self.hn.ptr().as_mut_ptr::<f32>();
                    check(ffi::moe_cache_hc_norm(row0.as_ptr(), w.hc_norm.as_ptr(), hn, t as i32, hc as i32, h as i32, c.eps, s), "hc_norm")?;
                    check(ffi::moe_cache_gemv_bf16(w.hc_down.as_ptr(), hn, self.a.ptr().as_mut_ptr(), c.hc_lowrank as i32, hcd as i32, t as i32, 1.0 / hc as f32, 1, s), "hc_down")?;
                    check(ffi::moe_cache_gemv_bf16(w.hc_up.as_ptr(), self.a.ptr().as_ptr(), self.g.ptr().as_mut_ptr(), hcd as i32, c.hc_lowrank as i32, t as i32, 1.0, 2, s), "hc_up")?;
                    check(ffi::moe_cache_hc_mix(self.g.ptr().as_ptr(), hn, own.as_mut_ptr(), t as i32, hc as i32, h as i32, s), "hc_mix")?;
                    own
                } else if let Some(p) = prev_mixed {
                    p
                } else {
                    check(ffi::moe_cache_bf16_to_f32(row0.as_ptr(), own.as_mut_ptr(), t * h, s), "bf16_to_f32")?;
                    own
                }
            };
            prev_mixed = Some(mixed);
            unsafe {
                let lg = self.logits.ptr().offset(di * c.max_tokens * e * 4);
                check(ffi::moe_cache_gemv_bf16(w.router.as_ptr(), mixed.as_ptr(), lg.as_mut_ptr(), e as i32, h as i32, t as i32, 1.0, 0, s), "router")?;
                check(ffi::moe_cache_softmax(lg.as_mut_ptr(), t as i32, e as i32, s), "softmax")?;
            }
            targets.push((tl, di));
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let nd = c.distances.len();
        let bytes = nd * c.max_tokens * e * 4;
        memcpy_d2h(self.host.as_ptr(), self.logits.ptr(), bytes, stream)?;
        stream.synchronize()?;
        let all: &[f32] = bytemuck_f32(&self.host.as_slice()[..bytes]);
        Ok(targets
            .into_iter()
            .map(|(tl, di)| {
                let off = di * c.max_tokens * e;
                (tl, di, all[off..off + t * e].to_vec())
            })
            .collect())
    }
}

fn bytemuck_f32(b: &[u8]) -> &[f32] {
    assert!(b.as_ptr() as usize % 4 == 0 && b.len() % 4 == 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

/// Indices of the k largest values (descending).
pub fn top_k_indices(p: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let k = k.min(p.len());
    if k == 0 {
        return Vec::new();
    }
    idx.select_nth_unstable_by(k - 1, |&a, &b| p[b].total_cmp(&p[a]));
    idx.truncate(k);
    idx.sort_unstable_by(|&a, &b| p[b].total_cmp(&p[a]));
    idx
}

impl ExpertPredictor for CrossLayerPredictor {
    fn predict(&mut self, layer: usize, x: &Hidden, stream: &Stream) -> Result<Vec<(ExpertId, f32)>> {
        let res = self.compute(layer, x, stream)?;
        let (e, k, n_hints) = (self.cfg.num_experts, self.cfg.top_k, self.cfg.n_hints);
        let mut out = Vec::new();
        self.last_probs.clear();
        for (tl, di, probs) in res {
            let t = probs.len() / e;
            let conf = self.precision[di];
            let mut val = vec![0f32; e];
            for row in probs.chunks_exact(e) {
                let top = top_k_indices(row, k.max(1));
                let pk = row[*top.last().unwrap()].max(1e-12);
                for (j, &p) in row.iter().enumerate() {
                    val[j] = val[j].max(conf * (p / pk).min(1.0));
                }
            }
            let last = &probs[(t - 1) * e..];
            let topk_last: Vec<u16> = top_k_indices(last, k).into_iter().map(|i| i as u16).collect();
            self.pending.retain(|(l, d, _)| !(*l == tl && *d == di));
            self.pending.push((tl, di, topk_last));
            for j in top_k_indices(&val, n_hints) {
                out.push((ExpertId::new(tl, j), val[j]));
            }
            self.last_probs.push((tl, probs));
        }
        Ok(out)
    }
}

impl RoutingObserver for CrossLayerPredictor {
    fn observe(&mut self, layer: usize, routing: &Routing) {
        let actual: Vec<u16> = if routing.n_tokens > 0 { routing.token(routing.n_tokens - 1).0.to_vec() } else { return };
        let k = self.cfg.top_k.max(1) as f32;
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0 == layer {
                let (_, di, pred) = self.pending.swap_remove(i);
                let hit = pred.iter().filter(|x| actual.contains(x)).count() as f32 / k;
                self.observed[di] += 1;
                let alpha = (1.0 / self.observed[di] as f32).max(0.05);
                self.precision[di] += alpha * (hit - self.precision[di]);
            } else {
                i += 1;
            }
        }
        // drop predictions for layers we have passed without observing them
        self.pending.retain(|(l, _, _)| *l > layer);
    }
}
