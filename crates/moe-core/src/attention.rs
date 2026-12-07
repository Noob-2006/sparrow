//! `DenseAttentionBaseline`: Qwen4 full attention with a dense causal KV cache (bf16).
//!
//! Exact w.r.t. the QSA (indexer) model while every cached token is selected, i.e. while
//! kv_len <= indexer_budget + compress_ratio - 1 (complete groups <= budget/ratio, plus the tail).
//! Beyond that it attends densely (superset of the indexer selection) — M5 provides the sparse version.
use crate::gpu::{self, DenseFormat, DevLinear, DevVec};
use crate::st::Prefixes;
use anyhow::{Result, anyhow, bail};
use moe_api::cuda::{DevPtr, DeviceBuffer, Stream, last_error, memcpy_d2d};
use moe_api::{FullAttention, Hidden, SeqId, TextConfig, WeightSource};
use std::collections::HashMap;

pub struct AttnWeights {
    pub q_proj: DevLinear,
    pub k_proj: DevLinear,
    pub v_proj: DevLinear,
    pub o_proj: DevLinear,
    pub q_norm: DevVec,
    pub k_norm: DevVec,
}

struct LayerKv {
    k: DeviceBuffer,
    v: DeviceBuffer,
    cap: usize,
    len: usize,
}

#[derive(Default)]
struct SeqKv {
    layers: HashMap<usize, LayerKv>,
}

pub struct DenseAttentionBaseline {
    cfg: TextConfig,
    weights: HashMap<usize, AttnWeights>,
    seqs: HashMap<SeqId, SeqKv>,
    next_seq: SeqId,
    inv_freq: DevVec,
    rot: usize,
    pub bf16_trig: bool,
    chunk: usize,
    // scratch [chunk, ...]
    qg: DeviceBuffer,
    kp: DeviceBuffer,
    vp: DeviceBuffer,
    q: DeviceBuffer,
    ao: DeviceBuffer,
    o: DeviceBuffer,
    pub init_cap: usize,
    /// MRoPE (interleaved) sections h / w of `rope_parameters.mrope_section` (t, h, w)
    mrope: (i32, i32),
    /// device i64 [T, 3] rotary positions of the current forward_mrope call
    rpos: crate::gpu::Scratch,
}

impl DenseAttentionBaseline {
    /// Loads q/k/v/o projections and norms of every full-attention layer (and the MTP layer, if present).
    pub fn new(ws: &dyn WeightSource, fmt: DenseFormat, chunk: usize, stream: &Stream) -> Result<Self> {
        let cfg = ws.config().clone();
        let pre = Prefixes::detect(ws)?;
        let mut weights = HashMap::new();
        let nl = cfg.num_hidden_layers;
        let mut layers: Vec<usize> = cfg.full_attention_layers();
        if ws.tensor(&format!("{}self_attn.q_proj.weight", pre.layer(nl, nl))).is_some() {
            layers.push(nl);
        }
        for l in layers {
            let p = format!("{}self_attn.", pre.layer(l, nl));
            weights.insert(
                l,
                AttnWeights {
                    q_proj: DevLinear::load(ws, &format!("{p}q_proj.weight"), fmt, stream)?,
                    k_proj: DevLinear::load(ws, &format!("{p}k_proj.weight"), fmt, stream)?,
                    v_proj: DevLinear::load(ws, &format!("{p}v_proj.weight"), fmt, stream)?,
                    o_proj: DevLinear::load(ws, &format!("{p}o_proj.weight"), fmt, stream)?,
                    q_norm: DevVec::load_bf16(ws, &format!("{p}q_norm.weight"), stream)?,
                    k_norm: DevVec::load_bf16(ws, &format!("{p}k_norm.weight"), stream)?,
                },
            );
        }
        Self::with_weights(cfg, weights, chunk, stream)
    }

    pub fn with_weights(cfg: TextConfig, weights: HashMap<usize, AttnWeights>, chunk: usize, stream: &Stream) -> Result<Self> {
        let hd = cfg.head_dim;
        let prf = cfg.rope_parameters.partial_rotary_factor.unwrap_or(cfg.partial_rotary_factor);
        let rot = (hd as f64 * prf) as usize;
        let theta = cfg.rope_parameters.rope_theta;
        // inv_freq exactly as torch: 1 / (base ** (arange(0, dim, 2).float() / dim)) in fp32
        let inv: Vec<f32> = (0..rot / 2).map(|i| 1.0f32 / (theta as f32).powf((2 * i) as f32 / rot as f32)).collect();
        if cfg.rope_parameters.factor.is_some() {
            eprintln!("[moe-core] warning: YaRN rope factor ignored by DenseAttentionBaseline (M5 implements YaRN)");
        }
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);
        let ch = chunk.max(1);
        let f = 4usize;
        let mrope = cfg.rope_parameters.mrope_section.clone().unwrap_or_default();
        Ok(Self {
            qg: DeviceBuffer::new(ch * nh * hd * 2 * f)?,
            kp: DeviceBuffer::new(ch * nkv * hd * f)?,
            vp: DeviceBuffer::new(ch * nkv * hd * f)?,
            q: DeviceBuffer::new(ch * nh * hd * 2)?,
            ao: DeviceBuffer::new(ch * nh * hd * 2)?,
            o: DeviceBuffer::new(ch * cfg.hidden_size * f)?,
            inv_freq: DevVec::from_f32(&inv, stream)?,
            rot,
            bf16_trig: true,
            chunk: ch,
            cfg,
            weights,
            seqs: HashMap::new(),
            next_seq: 1,
            init_cap: 1024,
            mrope: (mrope.get(1).copied().unwrap_or(0) as i32, mrope.get(2).copied().unwrap_or(0) as i32),
            rpos: crate::gpu::Scratch::new(),
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weights.values().map(|w| w.q_proj.bytes() + w.k_proj.bytes() + w.v_proj.bytes() + w.o_proj.bytes()).sum()
    }

    fn ensure_cap(&mut self, seq: SeqId, layer: usize, need: usize, stream: &Stream) -> Result<()> {
        let row = self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let init = self.init_cap;
        let s = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown attention seq {seq}"))?;
        let lk = match s.layers.get_mut(&layer) {
            Some(l) => l,
            None => {
                let cap = need.max(init);
                s.layers.insert(layer, LayerKv { k: DeviceBuffer::new(cap * row)?, v: DeviceBuffer::new(cap * row)?, cap, len: 0 });
                s.layers.get_mut(&layer).unwrap()
            }
        };
        if need > lk.cap {
            let cap = need.max(lk.cap * 2);
            let k = DeviceBuffer::new(cap * row)?;
            let v = DeviceBuffer::new(cap * row)?;
            if lk.len > 0 {
                memcpy_d2d(k.ptr(), lk.k.ptr(), lk.len * row, stream)?;
                memcpy_d2d(v.ptr(), lk.v.ptr(), lk.len * row, stream)?;
            }
            stream.synchronize()?;
            lk.k = k;
            lk.v = v;
            lk.cap = cap;
        }
        Ok(())
    }

    fn forward_impl(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rpos: Option<DevPtr>, out: DevPtr, stream: &Stream) -> Result<()> {
        let cur = self.seqs.get(&seq).ok_or_else(|| anyhow!("unknown attention seq {seq}"))?.layers.get(&layer).map(|l| l.len).unwrap_or(0);
        if pos0 != cur {
            bail!("DenseAttentionBaseline: layer {layer} has {cur} cached positions, forward at pos0={pos0} (append-only)");
        }
        let h = self.cfg.hidden_size;
        if x.dim != h {
            bail!("attention input dim {} != hidden {h}", x.dim);
        }
        self.ensure_cap(seq, layer, pos0 + x.n_tokens, stream)?;
        let mut done = 0;
        while done < x.n_tokens {
            let t = (x.n_tokens - done).min(self.chunk);
            self.forward_chunk(seq, layer, x.ptr.offset(done * h * 2), t, pos0 + done, rpos.map(|p| p.offset(done * 24)), out.offset(done * h * 2), stream)?;
            done += t;
        }
        self.seqs.get_mut(&seq).unwrap().layers.get_mut(&layer).unwrap().len = pos0 + x.n_tokens;
        Ok(())
    }

    fn forward_chunk(&mut self, seq: SeqId, layer: usize, x: DevPtr, t: usize, pos0: usize, rpos: Option<DevPtr>, out: DevPtr, stream: &Stream) -> Result<()> {
        let c = &self.cfg;
        let (nh, nkv, hd, h) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.hidden_size);
        let eps = c.rms_norm_eps as f32;
        let w = self.weights.get(&layer).ok_or_else(|| anyhow!("no attention weights for layer {layer}"))?;
        gpu::linear(&w.q_proj.lin(), x, h, self.qg.ptr(), nh * hd * 2, t, false, stream)?;
        gpu::linear(&w.k_proj.lin(), x, h, self.kp.ptr(), nkv * hd, t, false, stream)?;
        gpu::linear(&w.v_proj.lin(), x, h, self.vp.ptr(), nkv * hd, t, false, stream)?;
        let lk = &self.seqs[&seq].layers[&layer];
        unsafe {
            crate::ffi::moe_core_attn_prep(
                self.qg.ptr().as_ptr(),
                (nh * hd * 2) as i32,
                self.kp.ptr().as_ptr(),
                self.vp.ptr().as_ptr(),
                (nkv * hd) as i32,
                w.q_norm.ptr().as_ptr(),
                w.k_norm.ptr().as_ptr(),
                eps,
                nh as i32,
                nkv as i32,
                hd as i32,
                self.rot as i32,
                self.inv_freq.ptr().as_ptr(),
                pos0 as i64,
                self.bf16_trig as i32,
                t as i32,
                self.q.ptr().as_mut_ptr(),
                lk.k.ptr().as_mut_ptr(),
                lk.v.ptr().as_mut_ptr(),
                rpos.map(|p| p.as_ptr::<i64>()).unwrap_or(std::ptr::null()),
                self.mrope.0,
                self.mrope.1,
                stream.raw(),
            )
        };
        last_error("attn_prep")?;
        let r = unsafe {
            crate::ffi::moe_core_attention(
                self.q.ptr().as_ptr(),
                lk.k.ptr().as_ptr(),
                lk.v.ptr().as_ptr(),
                self.qg.ptr().as_ptr(),
                (nh * hd * 2) as i32,
                nh as i32,
                nkv as i32,
                hd as i32,
                pos0 as i64,
                t as i32,
                1.0 / (hd as f32).sqrt(),
                self.ao.ptr().as_mut_ptr(),
                stream.raw(),
            )
        };
        if r != 0 {
            bail!("attention kernel: unsupported config (heads {nh}/{nkv}, head_dim {hd})");
        }
        last_error("attention")?;
        gpu::linear(&w.o_proj.lin(), self.ao.ptr(), nh * hd, self.o.ptr(), h, t, false, stream)?;
        gpu::f32_to_bf16(self.o.ptr(), h, h, t, out, h, stream)?;
        Ok(())
    }
}

impl FullAttention for DenseAttentionBaseline {
    fn forward(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, out: DevPtr, stream: &Stream) -> Result<()> {
        self.forward_impl(seq, layer, x, pos0, None, out, stream)
    }
    fn forward_mrope(&mut self, seq: SeqId, layer: usize, x: &Hidden, pos0: usize, rope_pos: &[[i64; 3]], out: DevPtr, stream: &Stream) -> Result<()> {
        if rope_pos.len() != x.n_tokens {
            bail!("rope_pos has {} entries for {} tokens", rope_pos.len(), x.n_tokens);
        }
        let text = rope_pos.iter().enumerate().all(|(i, p)| p.iter().all(|&v| v == (pos0 + i) as i64));
        if text {
            return self.forward_impl(seq, layer, x, pos0, None, out, stream);
        }
        let flat: Vec<i64> = rope_pos.iter().flat_map(|p| p.iter().copied()).collect();
        let d = self.rpos.get(flat.len() * 8)?;
        moe_api::cuda::memcpy_h2d(d, flat.as_ptr() as *const u8, flat.len() * 8, stream)?;
        stream.synchronize()?; // pageable source
        self.forward_impl(seq, layer, x, pos0, Some(d), out, stream)
    }
    fn create_seq(&mut self) -> Result<SeqId> {
        let id = self.next_seq;
        self.next_seq += 1;
        self.seqs.insert(id, SeqKv::default());
        Ok(id)
    }
    fn free_seq(&mut self, seq: SeqId) {
        self.seqs.remove(&seq);
    }
    fn truncate(&mut self, seq: SeqId, len: usize) -> Result<()> {
        let s = self.seqs.get_mut(&seq).ok_or_else(|| anyhow!("unknown attention seq {seq}"))?;
        for l in s.layers.values_mut() {
            l.len = l.len.min(len);
        }
        Ok(())
    }
    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(&seq).map(|s| s.layers.values().map(|l| l.len).max().unwrap_or(0)).unwrap_or(0)
    }
}
