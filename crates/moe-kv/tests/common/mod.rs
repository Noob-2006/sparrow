#![allow(dead_code)]
use half::bf16;
use moe_api::{DeviceBuffer, FullAttention, Hidden, SeqId, Stream};
use moe_kv::mock::{synth_x, test_config, MockWeights};
use moe_kv::reference::{self as rf, RefWeights, TokNorm, TokPost};
use moe_kv::weights::{read_layer, HostAttnWeights};
use moe_kv::{KvFormat, KvOptions, RopeParams, SparseAttention};
use std::path::PathBuf;

pub const LAYER: usize = 3;

thread_local! {
    /// K/V format used by `opts_small` / the tier tests of the current test thread (round 3)
    static KVF: std::cell::Cell<KvFormat> = const { std::cell::Cell::new(KvFormat::Fp8) };
}
pub fn kvf() -> KvFormat {
    KVF.with(|c| c.get())
}
pub fn set_kvf(f: KvFormat) {
    KVF.with(|c| c.set(f))
}

pub fn fast_dir(tag: &str) -> PathBuf {
    let base = std::env::var("MOE_FAST_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../fast").into());
    let d = PathBuf::from(base).join(format!("m5_test_{tag}_{}_{}", kvf().name(), std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub struct CleanDir(pub PathBuf);
impl Drop for CleanDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn host_weights(seed: u64, layers: &[usize], ckpt_fp8: bool, dense_fp8: bool) -> Vec<HostAttnWeights> {
    let cfg = test_config();
    let mw = MockWeights::new(cfg.clone(), layers, seed, ckpt_fp8);
    layers.iter().map(|&l| read_layer(&mw, &moe_kv::mock::attn_prefix(&cfg, l), dense_fp8).unwrap()).collect()
}

pub fn engine(hw: &[HostAttnWeights], layers: &[usize], opts: KvOptions) -> SparseAttention {
    moe_api::cuda::set_device(0).unwrap();
    SparseAttention::from_host(test_config(), layers, hw, opts).unwrap()
}

pub fn xs(seed: u64, t0: usize, n: usize) -> Vec<Vec<bf16>> {
    (t0..t0 + n).map(|t| synth_x(seed, t as u64, 2048, 1.0)).collect()
}

/// Run engine forward for rows `x` at pos0; returns f32 outputs [T*2048].
pub fn run(e: &mut SparseAttention, seq: SeqId, layer: usize, x: &[Vec<bf16>], pos0: usize, s: &Stream) -> Vec<f32> {
    let t = x.len();
    let flat: Vec<bf16> = x.iter().flatten().copied().collect();
    let xb = DeviceBuffer::new(flat.len() * 2).unwrap();
    xb.upload(bytemuck::cast_slice(&flat), s).unwrap();
    let ob = DeviceBuffer::new(t * 2048 * 2).unwrap();
    e.forward(seq, layer, &Hidden { ptr: xb.ptr(), n_tokens: t, dim: 2048 }, pos0, ob.ptr(), s).unwrap();
    let mut o = vec![0u8; t * 2048 * 2];
    ob.download(&mut o, s).unwrap();
    s.synchronize().unwrap();
    bytemuck::cast_slice::<u8, bf16>(&o).iter().map(|v| v.to_f32()).collect()
}

/// CPU reference sequence (full per-token state).
pub struct RefSeq {
    pub w: RefWeights,
    pub rope: RopeParams,
    pub eps: f32,
    pub norms: Vec<TokNorm>,
    pub posts: Vec<TokPost>,
    pub comp: Vec<Vec<f32>>,
    /// engine-identical storage quantisation (FP8 K/V per token-head, FP8 compressed indexer keys)
    pub kv_fp8: bool,
    pub idx_fp8: bool,
    pub kq: Vec<(Vec<f32>, Vec<f32>)>,
    /// model HF eager-bf16 attention roundings (bf16 logits and probabilities)
    pub eager_bf16: bool,
    /// MRoPE (t,h,w) rotary position per token (None: text, position = index)
    pub rope_pos: Option<Vec<[i64; 3]>>,
    /// emulate the engine's 4-bit (g32) compressed indexer keys (takes precedence over idx_fp8)
    pub idx_q4: bool,
    /// K/V storage format emulated by `kq` (the "same math" output); set before `push`
    pub kv_format: KvFormat,
    /// emulate TurboQuant 4-bit compressed indexer keys (takes precedence over idx_q4 / idx_fp8)
    pub idx_tq4: bool,
}
impl RefSeq {
    pub fn new(hw: &HostAttnWeights, rope: RopeParams) -> Self {
        Self {
            w: RefWeights::from_host(hw),
            rope,
            eps: 1e-6,
            norms: vec![],
            posts: vec![],
            comp: vec![],
            kv_fp8: false,
            idx_fp8: false,
            kq: vec![],
            eager_bf16: false,
            rope_pos: None,
            idx_q4: false,
            kv_format: kvf(),
            idx_tq4: false,
        }
    }
    pub fn push(&mut self, x: &[Vec<bf16>]) {
        let xf: Vec<Vec<f32>> = x.iter().map(|r| r.iter().map(|v| v.to_f32()).collect()).collect();
        let proj = rf::project_many(&self.w, &xf);
        for p in proj {
            let n = rf::normalize(&self.w, self.eps, &p);
            let pos = self.posts.len();
            let tp = match &self.rope_pos {
                Some(rp) => rf::at_pos_mrope(&n, &self.rope, rp[pos]),
                None => rf::at_pos(&n, &self.rope, pos),
            };
            let (kb, vb) = self.kv_format.bits();
            self.kq.push((rf::kv_store_heads(&tp.k, kb), rf::kv_store_heads(&tp.v, vb)));
            self.posts.push(tp);
            self.norms.push(n);
            if (pos + 1) % 4 == 0 {
                let g = pos / 4;
                let raw = [&self.posts[4 * g].ikraw[..], &self.posts[4 * g + 1].ikraw[..], &self.posts[4 * g + 2].ikraw[..], &self.posts[4 * g + 3].ikraw[..]];
                let c = match &self.rope_pos {
                    Some(rp) => rf::compress_mrope(&self.w, &self.rope, self.eps, raw, rp[4 * g]),
                    None => rf::compress(&self.w, &self.rope, self.eps, raw, g),
                };
                self.comp.push(c);
            }
        }
    }
    pub fn scores(&self, p: usize) -> Vec<f64> {
        let vis = (p + 1) / 4;
        (0..vis)
            .map(|g| {
                if self.idx_tq4 {
                    rf::index_score_tq4(&self.posts[p].iq, &self.comp[g])
                } else if self.idx_q4 {
                    rf::index_score(&self.posts[p].iq, &rf::q4_qdq(&self.comp[g], 32))
                } else if self.idx_fp8 {
                    rf::index_score(&self.posts[p].iq, &rf::fp8_qdq(&self.comp[g]))
                } else {
                    rf::index_score(&self.posts[p].iq, &self.comp[g])
                }
            })
            .collect()
    }
    pub fn select(&self, p: usize) -> Vec<i32> {
        rf::topk(&self.scores(p), (p + 1) / 4, 512)
    }
    pub fn output(&self, p: usize, sel: &[i32]) -> Vec<f32> {
        let toks = rf::tokens_for(sel, p);
        let a = if self.kv_fp8 {
            let (kb, vb) = self.kv_format.bits();
            rf::attend_fmt(&self.posts[p], &toks, &|t| self.kq[t].clone(), kb, vb)
        } else if self.eager_bf16 {
            rf::attend_eager_bf16(&self.posts[p], &toks, &|t| (self.posts[t].k.clone(), self.posts[t].v.clone()))
        } else {
            rf::attend(&self.posts[p], &toks, &|t| (self.posts[t].k.clone(), self.posts[t].v.clone()))
        };
        rf::o_proj(&self.w, &a)
    }
}

/// Selection quality of engine selection `se` against reference scores: (overlap, worst normalised rank gap).
pub fn sel_quality(scores: &[f64], se: &[i32], sr: &[i32]) -> (f64, f64) {
    let set: std::collections::HashSet<i32> = sr.iter().copied().collect();
    let ov = se.iter().filter(|g| set.contains(g)).count() as f64 / sr.len().max(1) as f64;
    let kth = sr.iter().map(|&g| scores[g as usize]).fold(f64::INFINITY, f64::min);
    let worst = se.iter().map(|&g| scores[g as usize]).fold(f64::INFINITY, f64::min);
    let gap = if kth > 0.0 { (kth - worst).max(0.0) / kth } else { 0.0 };
    (ov, gap)
}

pub fn opts_small(tag_dir: &std::path::Path) -> KvOptions {
    KvOptions {
        max_context: 1 << 16,
        hot_blocks: 1024,
        warm_blocks: 1024,
        warm_chunk_blocks: 512,
        cold_dir: tag_dir.to_path_buf(),
        kv_format: kvf(),
        ..Default::default()
    }
}

#[allow(dead_code)]
pub fn run_mrope(e: &mut moe_kv::SparseAttention, seq: moe_api::SeqId, layer: usize, x: &[Vec<bf16>], pos0: usize, rp: &[[i64; 3]], s: &Stream) -> Vec<f32> {
    use moe_api::{DeviceBuffer, FullAttention, Hidden};
    let t = x.len();
    let flat: Vec<bf16> = x.iter().flatten().copied().collect();
    let xb = DeviceBuffer::new(flat.len() * 2).unwrap();
    xb.upload(bytemuck::cast_slice(&flat), s).unwrap();
    let ob = DeviceBuffer::new(t * 2048 * 2).unwrap();
    e.forward_mrope(seq, layer, &Hidden { ptr: xb.ptr(), n_tokens: t, dim: 2048 }, pos0, rp, ob.ptr(), s).unwrap();
    let mut o = vec![0u8; t * 2048 * 2];
    ob.download(&mut o, s).unwrap();
    s.synchronize().unwrap();
    bytemuck::cast_slice::<u8, bf16>(&o).iter().map(|v| v.to_f32()).collect()
}
